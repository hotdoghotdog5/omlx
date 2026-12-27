# SPDX-License-Identifier: MIT
"""Stream original or converted V4.1 weights; Engram is resident or mmap-backed."""

import atexit
import gc as _gc
import json
import logging
import os
import weakref
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import wired_limit
from transformers import PreTrainedTokenizerFast

from omlx.custom_kernels.quant_matmul import fast as quant_fast

from ...oqh import format as oqh_format
from ...oqh.modules import from_tensors as oqh_module
from ..mlx_lm_mtp import get_mtp_depth
from .a8 import MIN_TOKENS_FLOOR, tag_dense_a8
from .config import ModelConfig
from .convert import iter_source_weights, mxfp8_2d_scale_shape, source_engram_tables
from .dspark import make_stages
from .engram import engram_ram_promote_enabled
from .model import Model
from .processing import Processor
from .quantization import QuantizedProjection
from .storage import (
    DiskEngramEmbedding,
    EngramPrefetch,
    TensorFile,
    decode_array,
    load_safetensors_nocache,
)
from .turbo_kv_codec import resolve_turbo_kv_codec_config

logger = logging.getLogger(__name__)


def _register_v41_gc_atexit_cleanup(m41_engine) -> None:
    """Ensure frozen nanobind handles (Metal41Runtime / IntegratedForwardEngine)
    are closed and unfrozen before Python interpreter shutdown so nanobind
    never reports leaked instances on exit (DEV-09)."""
    eng_ref = weakref.ref(m41_engine) if m41_engine is not None else None

    def _cleanup() -> None:
        if eng_ref is not None:
            eng = eng_ref()
            if eng is not None:
                try:
                    eng.close()
                except Exception:
                    pass
                del eng
        try:
            _gc.unfreeze()
            _gc.collect()
        except Exception:
            pass

    atexit.register(_cleanup)


def _load_shard(path):
    # The model retains a full Metal copy. Use os.open + F_NOCACHE + F_RDAHEAD=0 + libc.pread
    # so macOS 27.2.1 APFS does not spill hundreds of GiB into Pages speculative / File-backed.
    values = load_safetensors_nocache(path)
    mx.eval(values)
    # Establish Metal residency while shards accumulate, before loading another large buffer.
    # Only a bounded slice is reduced; the checkpoint tensors remain unchanged.
    value = next((value for value in values.values() if value.size), None)
    if value is not None:
        mx.eval(mx.sum(value.reshape(-1)[:32].astype(mx.float32)))
        mx.synchronize()
    return values


# A tensor-parallel rank splits these projections: rows hold whole heads,
# output groups or expert neurons, and columns their partial sums. Everything
# else, Engram included, is replicated.
_TENSOR_ROWS = ("attn.wq_b", "attn.wo_a", "experts.w1", "experts.w3")
_TENSOR_COLUMNS = ("attn.wo_b", "experts.w2")


_EXPERT_PROJECTIONS = ("experts.w1", "experts.w2", "experts.w3")


def tensor_slice(key, value, rank, size, split=None):
    """This rank's part of checkpoint tensor ``key``.

    oQh experts split their row scales with the rows of w1 / w3; w2 keeps
    every row scale, and each rank takes whole rotation blocks of its signs.
    ``split`` (a ``TensorSplit``) gives each rank its own share of the
    attention and expert axes instead of an equal one.
    """
    module, _, name = key.rpartition(".")
    if key.endswith("attn.attn_sink"):
        axis = 0
    elif module.endswith(_TENSOR_ROWS):
        if name == "oqh_signs":
            return value
        axis = -1 if name == "rscale" else -2
    elif module.endswith(_TENSOR_COLUMNS):
        if name == "rscale":
            return value
        axis = 0 if name == "oqh_signs" else -1
    else:
        return value
    if split is None:
        return mx.contiguous(mx.split(value, size, axis=axis)[rank])
    kind = "experts" if module.endswith(_EXPERT_PROJECTIONS) else "attention"
    start, end = split.bounds(kind, rank, value.shape[axis])
    view = [slice(None)] * value.ndim
    view[axis] = slice(start, end)
    return mx.contiguous(value[tuple(view)])


def set_module(model, path, module):
    parent = model
    parts = path.split(".")
    for part in parts[:-1]:
        parent = (
            parent[int(part)] if isinstance(parent, list) else getattr(parent, part)
        )
    if isinstance(parent, list):
        parent[int(parts[-1])] = module
    else:
        setattr(parent, parts[-1], module)


def _is_vision_weight_key(key: str) -> bool:
    return key.startswith(("vision.", "aligner.")) or key in (
        "image_start",
        "image_newline",
        "image_end",
    )


def _is_mtp_weight_key(key: str) -> bool:
    return key.startswith(("language_model.mtp.", "mtp."))


def _load_native_mtp_weights(
    model,
    path: Path,
    raw: dict,
    mapping: dict,
    format_spec: dict,
    *,
    source_checkpoint: bool,
) -> dict:
    """Load ONLY language_model.mtp.* DSpark drafter weights into MLX without touching 40L backbone."""
    mtp_mapping = {k: v for k, v in mapping.items() if _is_mtp_weight_key(k)}
    expected_shapes = {
        name: value.shape
        for name, value in tree_flatten(model.parameters())
        if _is_mtp_weight_key(name)
    }
    if not expected_shapes:
        return {"mtp_tensors_loaded": 0, "mtp_shards_read": 0, "mtp_bytes": 0}
    if not mtp_mapping:
        raise ValueError(
            "Model config has preserve_mtp=True, but checkpoint index contains no language_model.mtp.* weights"
        )

    def mtp_batches():
        if source_checkpoint:
            yield from iter_source_weights(
                path, raw, mtp_mapping, preserve_mtp=True
            )
            return
        q_mods = format_spec.get("quantized_modules", {})
        for filename in dict.fromkeys(mtp_mapping.values()):
            shard_keys = [k for k, f in mtp_mapping.items() if f == filename]
            if not shard_keys:
                continue
            reader = TensorFile(path / filename)
            try:
                values = {key: decode_array(*reader.read(key)) for key in shard_keys}
            finally:
                reader.close()
            yield values, {
                name: spec
                for name, spec in q_mods.items()
                if name + ".weight" in values
            }

    oqh = {p for p in oqh_format.oqh_paths(raw) if _is_mtp_weight_key(p)}
    seen, replaced, all_quantized = set(), set(), {}
    loaded_bytes = 0
    shards_read = 0
    with closing(mtp_batches()) as stream:
        for values, quantized in stream:
            shards_read += 1
            if seen.intersection(values):
                raise ValueError("Duplicate V4.1 MTP target tensors")
            all_quantized.update(quantized)
            for name, spec in quantized.items():
                if name + ".weight" in values:
                    if name + ".scales" not in values:
                        raise ValueError(
                            f"Quantized MTP projection must be stored in one shard: {name}"
                        )
                    logical = expected_shapes[name + ".weight"]
                    group_size = spec.get("group_size", 32)
                    packed = (*logical[:-1], logical[-1] * spec["bits"] // 32)
                    scales_1d = (*logical[:-1], logical[-1] // group_size)
                    scales_shape = values[name + ".scales"].shape
                    valid_scales = scales_shape == scales_1d
                    if (
                        not valid_scales
                        and spec["mode"] == "mxfp8"
                        and group_size == 32
                        and len(logical) >= 2
                    ):
                        valid_scales = scales_shape == (
                            *logical[:-2],
                            *mxfp8_2d_scale_shape(logical[-2], logical[-1]),
                        )
                    if values[name + ".weight"].shape != packed or not valid_scales:
                        raise ValueError(f"Invalid packed MTP projection shape: {name}")
                    biases = values.get(name + ".biases")
                    if spec["mode"] == "affine" and (
                        biases is None or biases.shape != scales_1d
                    ):
                        raise ValueError(
                            f"Missing or invalid affine MTP biases: {name}"
                        )
                    if spec["mode"] != "affine" and biases is not None:
                        raise ValueError(f"Unexpected MXFP MTP biases: {name}")
                    set_module(
                        model,
                        name,
                        QuantizedProjection(
                            values[name + ".weight"],
                            values[name + ".scales"],
                            biases=biases,
                            **spec,
                        ),
                    )
                    replaced.add(name)
            for name in oqh:
                if name + ".oqh_signs" in values:
                    set_module(model, name, oqh_module(name, values))
            for key, value in values.items():
                module_name = key.rsplit(".", 1)[0]
                if module_name in oqh:
                    continue
                if module_name not in quantized and (
                    key not in expected_shapes
                    or value.shape != expected_shapes[key]
                ):
                    raise ValueError(f"Unexpected MTP target tensor shape: {key}")
            model.load_weights(list(values.items()), strict=False)
            mx.eval(values)
            seen.update(values)
            loaded_bytes += sum(value.nbytes for value in values.values())

    expected_after = {
        name
        for name, _ in tree_flatten(model.parameters())
        if _is_mtp_weight_key(name)
    }
    if seen != expected_after or replaced != set(all_quantized):
        raise ValueError(
            f"Incomplete V4.1 MTP weights; missing={sorted(expected_after - seen)[:8]}, "
            f"extra={sorted(seen - expected_after)[:8]}"
        )
    mtp_stages = getattr(model.language_model, "mtp", None)
    if mtp_stages is not None:
        mx.eval([stage.parameters() for stage in mtp_stages])
    return {
        "mtp_tensors_loaded": len(seen),
        "mtp_shards_read": shards_read,
        "mtp_bytes": loaded_bytes,
    }


def _load_native_vision_weights(
    model,
    path: Path,
    raw: dict,
    mapping: dict,
    format_spec: dict,
    *,
    source_checkpoint: bool,
) -> dict:
    """Load ONLY vision/aligner/image delimiter weights into MLX without touching language_model.*."""
    vision_mapping = {k: v for k, v in mapping.items() if _is_vision_weight_key(k)}
    expected_shapes = {
        name: value.shape
        for name, value in tree_flatten(model.parameters())
        if _is_vision_weight_key(name)
    }
    if not expected_shapes:
        return {"vision_tensors_loaded": 0, "vision_shards_read": 0, "vision_bytes": 0}
    if not vision_mapping:
        raise ValueError(
            "Model config has vision_enabled=True, but checkpoint index contains no vision/aligner/image_* weights"
        )

    def vision_batches():
        if source_checkpoint:
            yield from iter_source_weights(
                path, raw, vision_mapping, preserve_mtp=False
            )
            return
        q_mods = format_spec.get("quantized_modules", {})
        for filename in dict.fromkeys(vision_mapping.values()):
            shard_keys = [k for k, f in vision_mapping.items() if f == filename]
            if not shard_keys:
                continue
            reader = TensorFile(path / filename)
            try:
                values = {key: decode_array(*reader.read(key)) for key in shard_keys}
            finally:
                reader.close()
            yield values, {
                name: spec
                for name, spec in q_mods.items()
                if name + ".weight" in values
            }

    oqh = {p for p in oqh_format.oqh_paths(raw) if _is_vision_weight_key(p)}
    seen, replaced, all_quantized = set(), set(), {}
    loaded_bytes = 0
    shards_read = 0
    with closing(vision_batches()) as stream:
        for values, quantized in stream:
            shards_read += 1
            if seen.intersection(values):
                raise ValueError("Duplicate V4.1 vision target tensors")
            all_quantized.update(quantized)
            for name, spec in quantized.items():
                if name + ".weight" in values:
                    if name + ".scales" not in values:
                        raise ValueError(
                            f"Quantized vision projection must be stored in one shard: {name}"
                        )
                    logical = expected_shapes[name + ".weight"]
                    group_size = spec.get("group_size", 32)
                    packed = (*logical[:-1], logical[-1] * spec["bits"] // 32)
                    scales_1d = (*logical[:-1], logical[-1] // group_size)
                    scales_shape = values[name + ".scales"].shape
                    valid_scales = scales_shape == scales_1d
                    if (
                        not valid_scales
                        and spec["mode"] == "mxfp8"
                        and group_size == 32
                        and len(logical) >= 2
                    ):
                        valid_scales = scales_shape == (
                            *logical[:-2],
                            *mxfp8_2d_scale_shape(logical[-2], logical[-1]),
                        )
                    if values[name + ".weight"].shape != packed or not valid_scales:
                        raise ValueError(f"Invalid packed vision projection shape: {name}")
                    biases = values.get(name + ".biases")
                    if spec["mode"] == "affine" and (
                        biases is None or biases.shape != scales_1d
                    ):
                        raise ValueError(
                            f"Missing or invalid affine vision biases: {name}"
                        )
                    if spec["mode"] != "affine" and biases is not None:
                        raise ValueError(f"Unexpected MXFP vision biases: {name}")
                    set_module(
                        model,
                        name,
                        QuantizedProjection(
                            values[name + ".weight"],
                            values[name + ".scales"],
                            biases=biases,
                            **spec,
                        ),
                    )
                    replaced.add(name)
            for name in oqh:
                if name + ".oqh_signs" in values:
                    set_module(model, name, oqh_module(name, values))
            for key, value in values.items():
                module_name = key.rsplit(".", 1)[0]
                if module_name in oqh:
                    continue
                if module_name not in quantized and (
                    key not in expected_shapes
                    or value.shape != expected_shapes[key]
                ):
                    raise ValueError(f"Unexpected vision target tensor shape: {key}")
            model.load_weights(list(values.items()), strict=False)
            mx.eval(values)
            seen.update(values)
            loaded_bytes += sum(value.nbytes for value in values.values())

    expected_after = {
        name
        for name, _ in tree_flatten(model.parameters())
        if _is_vision_weight_key(name)
    }
    if seen != expected_after or replaced != set(all_quantized):
        raise ValueError(
            f"Incomplete V4.1 vision weights; missing={sorted(expected_after - seen)[:8]}, "
            f"extra={sorted(seen - expected_after)[:8]}"
        )
    vision_eval_targets = [
        model.vision.parameters(),
        model.aligner.parameters(),
        model.image_start,
        model.image_newline,
        model.image_end,
    ]
    mx.eval(vision_eval_targets)
    return {
        "vision_tensors_loaded": len(seen),
        "vision_shards_read": shards_read,
        "vision_bytes": loaded_bytes,
    }


def load(
    path,
    *,
    engram_ssd_offload=None,
    preserve_mtp=None,
    moe_expert_offload_resident_fraction=None,
    ced_prefill=False,
    lossless_ced_prefill=None,
    ced_tail_mode=None,
    a8_prefill=False,
    a8_prefill_min_tokens=128,
    opt_in_moe_k5_unnorm=None,
    opt_in_moe_k5_specdec=None,
    opt_in_nondet_moe_combine=None,
    opt_in_ane_late_dense=None,
    stage=None,
    tensor=None,
    mtp_head=False,
    tensor_split=None,
    native_metal41_only=None,
):
    """Load a converted or source checkpoint.

    ``engram_ssd_offload`` defaults to ``False`` (canonical RAM ECF4 serving mode per
    ``PREFERENCES_LOCKED_v12/v13``) unless explicit opt-out is passed via
    ``engram_ssd_offload=True`` or ``OMLX_V41_ENGRAM_SSD_OFFLOAD=1`` /
    ``OMLX_V41_ENGRAM_RAM_PROMOTE=0``.
    ``stage`` makes a cluster rank: it is called with the language model to
    keep one pipeline stage, and only that stage's text weights are read.
    ``tensor`` (a distributed group) makes a tensor-parallel rank that reads
    only its slice of the split projections. ``mtp_head`` keeps the DSpark
    stages on the cluster rank that drafts; a tensor-parallel rank holds them
    whole, since drafting runs there alone. ``tensor_split`` (a
    ``TensorSplit``) gives the tensor-parallel ranks uneven shares.
    """
    if engram_ssd_offload is None:
        engram_ssd_offload = not engram_ram_promote_enabled()
    path = Path(path)
    if (path / "conversion.inprogress.json").exists():
        raise ValueError("DeepSeek V4.1 checkpoint conversion is still in progress")
    raw = json.loads((path / "config.json").read_text())
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    format_spec = raw.get("omlx_deepseek_v41")
    if format_spec is not None and format_spec.get("version") not in (1, 2):
        raise ValueError("Unsupported DeepSeek V4.1 converted checkpoint version")
    source_checkpoint = format_spec is None
    if source_checkpoint:
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError("Expected a DeepSeek V4.1 checkpoint")
        format_spec = {"engram_tables": source_engram_tables(mapping, raw)}
    config = ModelConfig.from_dict(raw)
    whole_config = None
    if stage is not None or tensor is not None:
        if source_checkpoint:
            raise ValueError(
                "DeepSeek V4.1 cluster ranks load converted checkpoints only"
            )
        if mtp_head and not config.preserve_mtp:
            raise ValueError("This DeepSeek V4.1 checkpoint has no DSpark stages")
        if mtp_head and tensor is not None:
            whole_config = replace(config, vision_n_layers=0)
        # Only the drafting rank keeps the draft heads.
        config.preserve_mtp = bool(mtp_head and stage is not None)
        config.vision_n_layers = 0
    if tensor is not None:
        config = config.tensor_shard(tensor.size(), tensor.rank(), tensor_split)
    elif tensor_split is not None:
        raise ValueError("A DeepSeek V4.1 tensor split needs a tensor-parallel group")
    if preserve_mtp is None:
        from ..mlx_lm_mtp import is_mtp_active

        if source_checkpoint or not is_mtp_active():
            preserve_mtp = is_mtp_active()
    if preserve_mtp is not None:
        if not source_checkpoint and preserve_mtp and not config.preserve_mtp:
            raise ValueError("Converted checkpoint has no MTP draft stages to preserve")
        config.preserve_mtp = bool(preserve_mtp)
    if moe_expert_offload_resident_fraction is not None:
        from ..mlx_lm_mtp import is_mtp_active

        # Drop unused draft weights to keep the offload memory saving.
        if not is_mtp_active():
            config.preserve_mtp = False
    if ced_prefill:
        if config.ced_layout_supported():
            config.ced_prefill = True
            logger.info("DeepSeek V4.1 CED prefill enabled: decoder tail %d", config.window_size)
        else:
            config.ced_prefill = False
            logger.warning(
                "DeepSeek V4.1 CED prefill requested but layer layout is "
                "unsupported; falling back to full decoder prefill"
            )
    if lossless_ced_prefill or (ced_tail_mode in ("exact", "exact_flat", "exact_wedge")):
        if config.ced_layout_supported():
            config.ced_prefill = False
            config.lossless_ced_prefill = True
            config.ced_tail_mode = ced_tail_mode or "exact"
            logger.info(
                "DeepSeek V4.1 exact lossless CED prefill enabled: mode=%s, T_exact=%d",
                config.ced_tail_mode,
                config.ced_exact_tail_tokens(),
            )
        else:
            config.lossless_ced_prefill = False
            config.ced_tail_mode = "window"
            logger.warning(
                "DeepSeek V4.1 lossless CED prefill requested but layer layout is "
                "unsupported; falling back to full decoder prefill"
            )
    elif lossless_ced_prefill is False:
        config.lossless_ced_prefill = False
    if a8_prefill:
        config.a8_prefill = quant_fast.oq_a8_available()
        config.a8_prefill_min_tokens = max(int(a8_prefill_min_tokens), MIN_TOKENS_FLOOR)
        if config.a8_prefill:
            logger.info("DeepSeek V4.1 A8 prefill enabled")
        else:
            logger.warning(
                "DeepSeek V4.1 A8 prefill requested but this GPU has no INT8 "
                "tensor kernels; keeping the A16 path"
            )
    if opt_in_moe_k5_unnorm is None:
        opt_in_moe_k5_unnorm = os.environ.get("OMLX_OPT_IN_MOE_K5_UNNORM", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    if opt_in_moe_k5_specdec is None:
        opt_in_moe_k5_specdec = os.environ.get("OMLX_OPT_IN_MOE_K5_SPECDEC", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    config.opt_in_moe_k5_unnorm = bool(opt_in_moe_k5_unnorm)
    # Fail-closed: secondary SpecDec opt-in is inert unless master opt-in is active.
    config.opt_in_moe_k5_specdec = bool(config.opt_in_moe_k5_unnorm and opt_in_moe_k5_specdec)
    if config.opt_in_moe_k5_unnorm:
        logger.warning(
            "DeepSeek V4.1 Track B (TB-1) opt-in k=5 unnormalized MoE routing enabled "
            "(specdec_stacking=%s; bounded-KLD, NOT Track A lossless)",
            config.opt_in_moe_k5_specdec,
        )
    from .tb4_opt_in import get_tb4_process_options

    tb4_proc = get_tb4_process_options()
    config.opt_in_nondet_moe_combine = (
        tb4_proc.opt_in_nondet_moe_combine
        if opt_in_nondet_moe_combine is None
        else bool(opt_in_nondet_moe_combine)
    )
    config.opt_in_ane_late_dense = (
        tb4_proc.opt_in_ane_late_dense
        if opt_in_ane_late_dense is None
        else bool(opt_in_ane_late_dense)
    )
    if config.opt_in_ane_late_dense and config.a8_prefill:
        raise ValueError(
            "opt_in_ane_late_dense cannot be combined with rejected a8_prefill"
        )
    if native_metal41_only is None:
        from .metal41_engine import find_extension_binary

        # Production single-rank canonical 40L Metal 4.1 load: load LLM directly into native
        # Option A ResidencyArena (without double-allocating 280 GiB MLX LLM weights) while
        # preserving full 32-layer MLX vision/aligner support! Set OMLX_V41_NATIVE_METAL41=0
        # only if legacy MLX CED/A8 fallback is explicitly desired.
        env_m41 = os.environ.get("OMLX_V41_NATIVE_METAL41", "1").strip().lower()
        allow_m41 = env_m41 not in ("0", "false", "no", "off")
        native_metal41_only = bool(
            allow_m41
            and stage is None
            and tensor is None
            and not source_checkpoint
            and mx.default_device() != mx.cpu
            and config.dim == 5120
            and config.n_heads == 64
            and config.head_dim == 512
            and moe_expert_offload_resident_fraction is None
            and not config.ced_prefill
            and not config.a8_prefill
            and find_extension_binary() is not None
        )
    if (
        native_metal41_only
        and stage is None
        and tensor is None
        and mx.default_device() != mx.cpu
    ):
        from .metal41_engine import DeepSeekV41Metal41Engine, find_extension_binary

        if find_extension_binary() is None:
            raise RuntimeError("native_metal41_only=True requires built _v41_metal41_ext binary")
        # Construct lightweight LLM shell WITHOUT double-allocating 280 GiB of MLX LLM weights
        # OR 7.5 GiB of duplicate MLX MTP weights (NP-11 RT1-D1-24: construct with preserve_mtp=False
        # so language_model.mtp stays None while native Metal 4.1 DSpark MTP owns the 3L drafter,
        # failing closed if dspark_has_native_mtp() is False!).
        want_mtp = bool(config.preserve_mtp)
        config.preserve_mtp = False
        try:
            model = Model(config)
        finally:
            config.preserve_mtp = want_mtp
        vision_load_res = {
            "vision_tensors_loaded": 0,
            "vision_shards_read": 0,
            "vision_bytes": 0,
        }
        if config.vision_enabled:
            vision_load_res = _load_native_vision_weights(
                model,
                path,
                raw,
                mapping,
                format_spec,
                source_checkpoint=source_checkpoint,
            )
            logger.info(
                "DeepSeek V4.1 native Metal 4.1 vision weights loaded "
                "(vision_n_layers=%d, tensors=%d, shards=%d, %.1f MiB)",
                config.vision_n_layers,
                vision_load_res["vision_tensors_loaded"],
                vision_load_res["vision_shards_read"],
                vision_load_res["vision_bytes"] / float(1 << 20),
            )
        mtp_load_res = {
            "mtp_tensors_loaded": 0,
            "mtp_shards_read": 0,
            "mtp_bytes": 0,
            "mtp_mlx_skipped_native_only": bool(want_mtp),
        }
        tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
        from .tool_parser import parse_tool_call, tool_call_end, tool_call_start

        tokenizer.has_tool_calling = True
        tokenizer.tool_call_start = tool_call_start
        tokenizer.tool_call_end = tool_call_end
        tokenizer.tool_parser = parse_tool_call
        processor = Processor(tokenizer, model.config)
        if model.config.engram_layer_ids:
            model.language_model.set_tokenizer(tokenizer)
        m41_engine = DeepSeekV41Metal41Engine(
            engram_posture="disk_stream" if engram_ssd_offload else "ram_ecf4"
        )
        try:
            m41_engine.configure_lossless_ced(
                enabled=bool(config.lossless_ced_prefill),
                tail_mode=config.ced_tail_mode,
            )
            if config.opt_in_moe_k5_unnorm:
                m41_engine.configure_opt_in_moe_k5(
                    enabled=True,
                    allow_specdec=bool(config.opt_in_moe_k5_specdec),
                )
            if config.opt_in_nondet_moe_combine or config.opt_in_ane_late_dense:
                m41_engine.configure_tb4_opt_in(
                    opt_in_nondet_moe_combine=config.opt_in_nondet_moe_combine,
                    opt_in_ane_late_dense=config.opt_in_ane_late_dense,
                )
            tb2_cfg = resolve_turbo_kv_codec_config()
            load_res = m41_engine.load_checkpoint_option_a(
                path,
                promote_engram_to_ram=not bool(engram_ssd_offload),
                max_layers=int(config.n_layers),
                load_dspark_mtp=bool(want_mtp),
                opt_in_kv_codec=tb2_cfg.opt_in_kv_codec,
                opt_in_kv_rot_mode=tb2_cfg.opt_in_kv_rot_mode,
                opt_in_idx_turbo2=tb2_cfg.opt_in_idx_turbo2,
            )
            if want_mtp and not m41_engine.dspark_has_native_mtp():
                raise RuntimeError(
                    "NP-11 FAIL-CLOSED (RT1-D1-24): native_metal41_only skipped duplicate MLX MTP "
                    "weights (self.mtp=None), but m41_engine.dspark_has_native_mtp() returned False!"
                )
            if model.config.engram_layer_ids:
                hasher = getattr(model.language_model, "_hasher", None)
                if hasher is None or not m41_engine.set_engram_hash_tables_from_hasher(hasher):
                    raise RuntimeError(
                        "Failed to upload tokenizer-derived Engram NgramHash tables onto native Metal 4.1 engine"
                    )
            m41_engine.attach_to_model(model)
            # Release unused lazy MLX LLM skeleton parameters (which include a 393 GB
            # unmaterialized Engram table + 280 GB of Block weights) so downstream
            # walkers like `materialize_lazy_state(model)` / `apply_activation_fp16`
            # only touch the real loaded 32-layer Vision + Aligner weights (while native Metal 4.1
            # owns the 3-layer DSpark MTP drafter with self.mtp=None)!
            import mlx.nn as _nn

            class _NativeLayerShell(_nn.Module):
                _tensor_group = None

            model.language_model.layers = [
                _NativeLayerShell() for _ in range(int(config.n_layers))
            ]
            model.language_model.norm = _nn.Module()
            model.language_model.head = _nn.Module()
            model.language_model.mtp = None
            if want_mtp:
                model.language_model.configure_mtp(True, get_mtp_depth())
                # Option 3B v3 (S1-C1): Wire native q4 DSpark MTP drafter directly into live model!
                model.language_model._native_dspark_drafter = m41_engine.get_native_drafter()
                logger.info(
                    "DeepSeek V4.1 native Metal 4.1 q4 DSpark MTP drafter wired "
                    "(Set 12 co-resident, duplicate MLX self.mtp=None skipped, -7.5 GiB RAM)"
                )
            # W13-06: Consult dfly2_model_path() on native_metal41_only early-return path too.
            from .dfly2 import DFly2Model, dfly2_model_path

            _dfly_p = dfly2_model_path()
            if _dfly_p:
                _dfly = DFly2Model.from_pretrained(_dfly_p, model.language_model._config)
                object.__setattr__(model.language_model, "_dfly2", _dfly)
                logger.info(
                    "DeepSeek V4.1 DFly2 drafter loaded on native Metal 4.1 path from %s (block_size=%d)",
                    _dfly_p,
                    _dfly.cfg.block_size,
                )
        except BaseException:
            m41_engine.close()
            raise
        combined_load_res = dict(load_res)
        combined_load_res.update(vision_load_res)
        combined_load_res.update(mtp_load_res)
        setattr(model, "_metal41_load_result", combined_load_res)
        model.eval()
        # NP-1 (RT1-D1-12): Freeze permanent loaded model/tokenizer objects out of Python cyclic GC
        # on the native Metal 4.1 early-return path too (matching lines 999-1003; unfreeze on close()).
        _gc.collect()
        _gc.freeze()
        _gc.set_threshold(50000, 20, 20)
        model._v41_gc_frozen_by_loader = True
        m41_engine._gc_frozen_by_loader = True
        _register_v41_gc_atexit_cleanup(m41_engine)
        logger.info(
            "DeepSeek V4.1 native Metal 4.1 Option A load complete "
            "(layers=%d, vision_layers=%d, mtp_layers=%d, c4=%d, b2=%d, mtp_skipped=%d, sets=%d, resident=%.2f GiB, %.1f ms)",
            load_res["layers_loaded"],
            config.vision_n_layers,
            int(config.n_mtp_layers) if want_mtp else 0,
            load_res["c4_layers"],
            load_res["b2_layers"],
            load_res["mtp_tensors_skipped"],
            load_res["arena_active_sets"],
            load_res["total_resident_bytes"] / float(1 << 30),
            load_res["elapsed_ms"],
        )
        return model, processor

    model = Model(config)
    if whole_config is not None:
        # Draft stages built from the unsharded shapes; Block._tensor_group
        # stays None on them, so they never all-reduce.
        model.language_model.mtp = make_stages(whole_config)
        config.preserve_mtp = True
        model.language_model.configure_mtp(True, get_mtp_depth())
    held = None
    if stage is not None:
        stage(model.language_model)
    if stage is not None or tensor is not None:
        held = {name for name, _ in tree_flatten(model.parameters())}
    if tensor is not None:
        for block in model.language_model.layers:
            block._tensor_group = tensor

    def in_scope(key):
        module, _, name = key.rpartition(".")
        # A packed projection stores scales and biases (oQh: row scales and
        # signs) beside its weight.
        siblings = ("scales", "biases", "rscale", "oqh_signs")
        return (
            held is None
            or key in held
            or (name in siblings and f"{module}.weight" in held)
        )

    if config.engram_layer_ids:
        logger.info(
            "DeepSeek V4.1 Engram mode: %s",
            "SSD offload" if engram_ssd_offload else "host RAM",
        )
    memory_scope = ExitStack()
    offload = None
    try:
        if not engram_ssd_offload and config.engram_layer_ids:
            # Include packed Engram storage in the normal MLX residency budget
            # during loading, before BatchGenerator takes ownership.
            memory_scope.enter_context(wired_limit(model))
        engram_keys = set()
        for module, spec in format_spec.get("engram_tables", {}).items():
            # Converted tables may live in their own file under another key.
            if not in_scope(f"{module}.weight"):
                continue
            for key_field, file_field in (
                ("weight_key", "weight_file"),
                ("scale_key", "scale_file"),
                ("bias_key", "scale_file"),
            ):
                key = spec.get(key_field)
                if key is None:
                    continue
                engram_keys.add(key)
                if format_spec.get("engram_in_index") and mapping.get(key) != (
                    spec.get(file_field) or spec["weight_file"]
                ):
                    raise ValueError(
                        f"Missing or misplaced indexed Engram tensor: {key}"
                    )
            set_module(
                model,
                module,
                DiskEngramEmbedding(
                    path / spec["weight_file"],
                    spec["weight_key"],
                    spec.get("scale_key"),
                    path / spec["scale_file"] if spec.get("scale_file") else None,
                    bias_key=spec.get("bias_key"),
                    bits=spec.get("bits"),
                    group_size=spec.get("group_size", 32),
                ),
            )
        if format_spec.get("engram_tables"):
            # Keep the GPU submission boundaries in both modes. Resident tables
            # are excluded by submit(), so RAM mode schedules no disk reads.
            model.language_model._engram_prefetch = EngramPrefetch()
            model.language_model._engram_next_prefetch = EngramPrefetch()
        expected_shapes = {
            name: value.shape for name, value in tree_flatten(model.parameters())
        }

        if moe_expert_offload_resident_fraction is not None:
            from .moe_offload import ExpertOffloadPlan, OffloadedExpert

            offload = ExpertOffloadPlan(
                path,
                raw,
                mapping,
                config,
                moe_expert_offload_resident_fraction,
                mtp_resident=config.preserve_mtp,
            )
            model._moe_offload_plan = offload
            # The banks the scheduler's sized release/restore hooks act on.
            model._moe_offload_slots = []
            for layer_id, layer in enumerate(model.language_model.layers):
                prefix = f"language_model.layers.{layer_id}.ffn.experts"
                layer.ffn.experts = OffloadedExpert(layer.ffn.experts, offload, prefix)
                model._moe_offload_slots.append(layer.ffn.experts.slots)
            logger.info(
                "DeepSeek V4.1 MoE offload: %d/%d experts resident per layer "
                "(%.2f GiB -> %.2f GiB expert weights)%s",
                offload.capacity,
                offload.count,
                offload.full_bytes / 1024**3,
                offload.resident_bytes / 1024**3,
                ", DSpark draft head resident" if config.preserve_mtp else "",
            )
        offload_keys = set(offload.excluded_keys) if offload is not None else set()
        if not source_checkpoint and not config.preserve_mtp:
            offload_keys.update(
                k for k in mapping if k.startswith("language_model.mtp.")
            )

        def batches():
            if source_checkpoint:
                yield from iter_source_weights(
                    path,
                    raw,
                    {k: v for k, v in mapping.items() if k not in offload_keys},
                    preserve_mtp=config.preserve_mtp,
                )
            else:
                for filename in dict.fromkeys(mapping.values()):
                    keys = {key for key, file in mapping.items() if file == filename}
                    normal_keys = {
                        key
                        for key in keys - engram_keys - offload_keys
                        if in_scope(key)
                    }
                    if not normal_keys:
                        continue
                    if keys - normal_keys:
                        # Shared shards must not pull SSD-offloaded tables onto
                        # the GPU when loading their ordinary projections, nor
                        # another stage's layers onto this rank.
                        reader = TensorFile(path / filename)
                        try:
                            values = {
                                key: decode_array(*reader.read(key))
                                for key in normal_keys
                            }
                        finally:
                            reader.close()
                    else:
                        values = _load_shard(path / filename)
                    if tensor is not None:
                        values = {
                            key: (
                                value
                                if key.startswith("language_model.mtp.")
                                else tensor_slice(
                                    key,
                                    value,
                                    tensor.rank(),
                                    tensor.size(),
                                    tensor_split,
                                )
                            )
                            for key, value in values.items()
                        }
                    for key in values:
                        if mapping.get(key) != filename:
                            raise ValueError(f"Unexpected or misplaced weight: {key}")
                    yield values, {
                        name: spec
                        for name, spec in format_spec.get(
                            "quantized_modules", {}
                        ).items()
                        if name + ".weight" in values
                    }

        oqh = oqh_format.oqh_paths(raw)
        seen, replaced, all_quantized = set(), set(), {}
        loaded_bytes = 0
        with closing(batches()) as stream:
            for number, (values, quantized) in enumerate(stream):
                if seen.intersection(values):
                    raise ValueError("Duplicate V4.1 target tensors")
                all_quantized.update(quantized)
                for name, spec in quantized.items():
                    if name + ".weight" in values:
                        if name + ".scales" not in values:
                            raise ValueError(
                                f"Quantized projection must be stored in one shard: {name}"
                            )
                        logical = expected_shapes[name + ".weight"]
                        group_size = spec.get("group_size", 32)
                        packed = (*logical[:-1], logical[-1] * spec["bits"] // 32)
                        scales_1d = (*logical[:-1], logical[-1] // group_size)
                        scales_shape = values[name + ".scales"].shape
                        valid_scales = scales_shape == scales_1d
                        if (
                            not valid_scales
                            and spec["mode"] == "mxfp8"
                            and group_size == 32
                            and len(logical) >= 2
                        ):
                            valid_scales = scales_shape == (
                                *logical[:-2],
                                *mxfp8_2d_scale_shape(logical[-2], logical[-1]),
                            )
                        if values[name + ".weight"].shape != packed or not valid_scales:
                            raise ValueError(f"Invalid packed projection shape: {name}")
                        biases = values.get(name + ".biases")
                        if spec["mode"] == "affine" and (
                            biases is None or biases.shape != scales_1d
                        ):
                            raise ValueError(
                                f"Missing or invalid affine biases: {name}"
                            )
                        if spec["mode"] != "affine" and biases is not None:
                            raise ValueError(f"Unexpected MXFP biases: {name}")
                        set_module(
                            model,
                            name,
                            QuantizedProjection(
                                values[name + ".weight"],
                                values[name + ".scales"],
                                biases=biases,
                                **spec,
                            ),
                        )
                        replaced.add(name)
                for name in oqh:
                    if name + ".oqh_signs" in values:
                        set_module(model, name, oqh_module(name, values))
                for key, value in values.items():
                    module_name = key.rsplit(".", 1)[0]
                    if module_name in oqh:
                        continue
                    if module_name not in quantized and (
                        key not in expected_shapes
                        or value.shape != expected_shapes[key]
                    ):
                        raise ValueError(f"Unexpected target tensor shape: {key}")
                model.load_weights(list(values.items()), strict=False)
                mx.eval(values)
                if tensor is not None:
                    # Release the whole tensors this rank sliced its part from.
                    mx.clear_cache()
                seen.update(values)
                loaded_bytes += sum(value.nbytes for value in values.values())
                if number % 25 == 0:
                    logger.info(
                        "DeepSeek V4.1 loaded %d tensor groups (%.1f GiB tensors, %.1f GiB active, %.1f GiB cached)",
                        number + 1,
                        loaded_bytes / 1024**3,
                        mx.get_active_memory() / 1024**3,
                        mx.get_cache_memory() / 1024**3,
                    )
        expected = {name for name, _ in tree_flatten(model.parameters())}
        scope_keys = {key for key in mapping if in_scope(key)}
        if (
            seen != expected
            or replaced != set(all_quantized)
            or (
                not source_checkpoint
                and (
                    seen != scope_keys - engram_keys - offload_keys
                    or replaced
                    != {
                        name
                        for name in format_spec.get("quantized_modules", {})
                        if name + ".weight" not in offload_keys
                        and in_scope(name + ".weight")
                    }
                )
            )
        ):
            raise ValueError(
                f"Incomplete V4.1 checkpoint; missing={sorted(expected-seen)[:8]}, extra={sorted(seen-expected)[:8]}"
            )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
        from .tool_parser import parse_tool_call, tool_call_end, tool_call_start

        tokenizer.has_tool_calling = True
        tokenizer.tool_call_start = tool_call_start
        tokenizer.tool_call_end = tool_call_end
        tokenizer.tool_parser = parse_tool_call
        processor = Processor(tokenizer, model.config)
        if model.config.engram_layer_ids:
            model.language_model.set_tokenizer(tokenizer)
        # Load the backbone before reserving RAM for large Engram tables.
        if not engram_ssd_offload:
            for layer in model.language_model.pipeline_layers:
                if "engram" in layer and isinstance(
                    layer.engram.embed, DiskEngramEmbedding
                ):
                    layer.engram.embed.make_resident()
        mx.eval(model.parameters())
        if config.a8_prefill:
            tagged = tag_dense_a8(model.language_model, config.a8_prefill_min_tokens)
            logger.info("DeepSeek V4.1 dense A8 prefill on %d projections", tagged)
        model.eval()
        from .dfly2 import DFly2Model, dfly2_model_path

        _dfly_p = dfly2_model_path()
        if _dfly_p:
            _dfly = DFly2Model.from_pretrained(_dfly_p, model.language_model._config)
            object.__setattr__(model.language_model, "_dfly2", _dfly)
            for _l_idx in _dfly.cfg.target_index_layers:
                if _l_idx < len(model.language_model.layers) and model.language_model.layers[_l_idx] is not None:
                    object.__setattr__(model.language_model.layers[_l_idx].attn, "_dfly_capture_top", True)
            logger.info("DeepSeek V4.1 DFly2 drafter loaded from %s (block_size=%d)", _dfly_p, _dfly.cfg.block_size)
        m41_engine = None
        if mx.default_device() != mx.cpu:
            from .decode_fused import prewarm_m5_ultra_kernels
            from .indexer_bridge import install_w0p1v2_indexer_bridge
            from .metal41_engine import DeepSeekV41Metal41Engine, find_extension_binary
            from .moe_expert_tiled import repack_v41_weights_tiled

            install_w0p1v2_indexer_bridge()
            if not config.a8_prefill:
                repack_v41_weights_tiled(model.language_model)
            prewarm_m5_ultra_kernels(model.language_model._config)
            if find_extension_binary() is not None:
                m41_engine = DeepSeekV41Metal41Engine(
                    engram_posture="disk_stream" if engram_ssd_offload else "ram_ecf4"
                )
                try:
                    m41_engine.configure_lossless_ced(
                        enabled=bool(config.lossless_ced_prefill),
                        tail_mode=config.ced_tail_mode,
                    )
                    if config.opt_in_moe_k5_unnorm:
                        m41_engine.configure_opt_in_moe_k5(
                            enabled=True,
                            allow_specdec=bool(config.opt_in_moe_k5_specdec),
                        )
                    m41_engine.attach_to_model(model)
                except BaseException:
                    m41_engine.close()
                    raise
                logger.info(
                    "DeepSeek V4.1 native Metal 4.1 engine attached (engram_posture=%s)",
                    m41_engine.engram_posture,
                )
        # Wave 26: freeze permanent loaded model/tokenizer objects out of Python cyclic GC
        # to eliminate 55ms Gen-2 GC stop-the-world pauses every ~1.5s during high-B decode!
        _gc.collect()
        _gc.freeze()
        _gc.set_threshold(50000, 20, 20)
        model._v41_gc_frozen_by_loader = True
        if m41_engine is not None:
            m41_engine._gc_frozen_by_loader = True
            _register_v41_gc_atexit_cleanup(m41_engine)
        return model, processor
    except BaseException:
        model.close()
        raise
    finally:
        memory_scope.close()
