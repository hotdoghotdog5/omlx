# SPDX-License-Identifier: MIT
"""Stream the official checkpoint into MLX MXFP shards plus mmap Engram tables.

Usage: python -m omlx.patches.deepseek_v41.convert --hf-path SRC --mlx-path DST
The source stays immutable. Engram files are hardlinked when possible, copied
otherwise. Use --preserve-mtp to retain all embedded DSpark stages.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np

from .sharding import ShardWriter
from .storage import TensorFile, decode_array

_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32"})

# Canonical v3 Pillar 4 BF16-only dense projection scope (NEVER MXFP8, s2d == 0):
#   - compressor.wkv (4L), compressor.wgate (3L: [2,8,14]), indexer.wk (4L), indexer.weights_proj (8L).
#   - All other dense weights (Core-5 + engram.wkv + indexer.wq_b) remain native 2D [ceil(N/32), ceil(K/32)] MXFP8.
V41_BF16_DENSE_PROJECTION_SUFFIXES = frozenset(
    {
        ".attn.compressor.wkv.weight",
        ".attn.compressor.wgate.weight",
        ".attn.indexer.wk.weight",
        ".attn.indexer.weights_proj.weight",
    }
)

# Registry of all 10+ downstream MLX/DSpark callsites impacted by deleting 32x scale repeat
# & BF16 wo_a (verified by RT2-D4 w05.md) so native Metal 4.1 or guarded fallback callers
# validate 2D [ceil(N/32), ceil(K/32)] scales explicitly.
V41_NATIVE_2D_MXFP8_CALLSITE_GUARDS = (
    "loading.py:66-85,394-455",
    "residency.py:130-140",
    "a8.py:55-68",
    "quantization.py:194-277",
    "gemv.py:208,250",
    "moe_expert_tiled.py:3486-3665,7306-7321,7483-7499",
    "decode_fused.py:124-136,1054-1091",
    "language.py:490-495",
    "dspark.py:351,387,392-394",
    "moe_offload.py:407-420",
    "oq.py:618",
)


def mxfp8_2d_scale_shape(out_rows: int, in_cols: int) -> tuple[int, int]:
    """Canonical 2D [ceil(N/32), ceil(K/32)] UE8M0 scale shape for MXFP8 weights."""
    return ((out_rows + 31) // 32, (in_cols + 31) // 32)


def is_mxfp8_2d_scale_tensor(scales, out_rows: int, in_cols: int) -> bool:
    """Return True iff scales has native 2D [ceil(N/32), ceil(K/32)] shape."""
    return tuple(scales.shape) == mxfp8_2d_scale_shape(out_rows, in_cols)


def validate_mxfp8_2d_scales(scale: np.ndarray, out_rows: int, in_cols: int) -> tuple[int, int]:
    """Validate true 2D [ceil(N/32), ceil(K/32)] UE8M0 scales (no 32x bloat, no 0xFF NaN).

    Returns (min_sc, max_sc) so callers can verify the W0-P7 tgbf16 exact domain [10..246].
    """
    expected = mxfp8_2d_scale_shape(out_rows, in_cols)
    if scale.ndim != 2 or tuple(scale.shape) != expected:
        raise ValueError(
            f"Expected true 2D [ceil(N/32), ceil(K/32)] MXFP8 scale shape {expected}, "
            f"got {tuple(scale.shape)} for logical weight ({out_rows}, {in_cols})"
        )
    if np.any(scale == 255):
        raise ValueError("NaN E8M0 scale (0xFF)")
    return int(scale.min()), int(scale.max())


def expand_2d_mxfp8_scales_for_dequant(scale_2d, out_rows: int):
    """Ephemeral 1D row expansion used ONLY for temporary stock-MLX dequantize/qmm calls."""
    if isinstance(scale_2d, mx.array):
        return mx.repeat(scale_2d, 32, axis=0)[:out_rows]
    return np.repeat(scale_2d, 32, axis=0)[:out_rows]


def guard_mxfp8_2d_callsite(scales, out_rows: int, in_cols: int, *, caller: str) -> None:
    """Explicit callsite guard preventing silent 2D-vs-1D scale shape misinterpretation."""
    expected_2d = mxfp8_2d_scale_shape(out_rows, in_cols)
    shape = tuple(scales.shape)
    if shape != expected_2d:
        raise ValueError(
            f"[{caller}] Expected native 2D MXFP8 scale shape {expected_2d}, got {shape}. "
            f"Do not pass 32x-repeated 1D scales to native Pillar 4 2D [32,32] kernels."
        )


def source_quantization_spec(config, path):
    """Resolve affine defaults and per-module overrides; False means dense.

    Callers validate tensor shapes against the logical module dimensions.
    """
    for section in (config.get("quantization"), config.get("quantization_config")):
        if not isinstance(section, dict):
            continue
        spec = {
            key: value
            for key, value in section.items()
            if not isinstance(value, (dict, bool))
        }
        entry = None
        for candidate in (path, "language_model." + path, "model." + path):
            if candidate in section:
                entry = section[candidate]
                break
        if entry is False:
            return None
        if isinstance(entry, dict):
            spec.update(entry)
        bits, mode = spec.get("bits"), spec.get("mode", "affine")
        group_size = spec.get("group_size")
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise ValueError(f"Source quantization declares no bit width: {path}")
        if mode != "affine":
            raise ValueError(f"Unsupported source quantization mode: {path}")
        if not isinstance(group_size, int) or isinstance(group_size, bool):
            raise ValueError(f"Affine source declares no group size: {path}")
        # mlx_lm affine conversions use float activations, without FP8 rounding.
        return {
            "bits": bits,
            "group_size": group_size,
            "mode": mode,
            "quantize_input": False,
        }
    return None


def _repack_affine(raw, scale, scale_dtype, bias, bias_dtype, spec, force_dense):
    """Repack an mlx_lm affine projection: packed U32 plus float metadata."""
    if scale is None or bias is None:
        raise ValueError("Affine weights require both scales and biases")
    if scale_dtype not in _FLOAT_DTYPES or bias_dtype != scale_dtype:
        raise ValueError("Affine scales and biases must share a float dtype")
    bits, group_size = spec["bits"], spec["group_size"]
    if raw.ndim != 2 or raw.dtype != np.dtype("<u4"):
        raise ValueError("Packed affine matrix must be rank two with U32 elements")
    width = raw.shape[-1] * 32 // bits
    if width % group_size:
        raise ValueError("Packed row width is not a multiple of the group size")
    expected = (raw.shape[0], width // group_size)
    if scale.shape != expected or bias.shape != expected:
        raise ValueError("Unexpected affine metadata shape")
    weight = mx.array(raw.view(np.uint8).copy().view("<u4"))
    if force_dense:
        value = mx.dequantize(
            weight,
            decode_array(scale, scale_dtype),
            decode_array(bias, bias_dtype),
            group_size=group_size,
            bits=bits,
            mode="affine",
        )
        return {"weight": value.astype(mx.bfloat16)}, None
    return (
        {
            "weight": weight,
            "scales": decode_array(scale, scale_dtype),
            "biases": decode_array(bias, bias_dtype),
        },
        spec,
    )


def repack_weight(
    raw,
    dtype,
    scale,
    scale_dtype,
    force_dense=False,
    *,
    bias=None,
    bias_dtype=None,
    spec=None,
):
    """Losslessly repack E4M3/E2M1 bytes, E8M0 scales, or affine metadata."""
    if dtype == "U32":
        if spec is None:
            raise ValueError("Packed weight without a declared quantization spec")
        return _repack_affine(
            raw, scale, scale_dtype, bias, bias_dtype, spec, force_dense
        )
    if dtype.startswith("F8_E4M3") or dtype in ("I8", "U8"):
        if scale is None or not scale_dtype.startswith("F8_E8M0"):
            raise ValueError("Quantized weights require published E8M0 scales")
        if np.any(scale == 255):
            raise ValueError("NaN E8M0 scale")
        bits = 8 if dtype.startswith("F8_E4M3") else 4
        if raw.ndim != 2 or raw.shape[-1] % 4:
            raise ValueError("Packed matrix must be rank two with 4-byte-aligned rows")
        width = raw.shape[-1] * (8 // bits)
        if bits == 8:
            # Pillar 4: emit ONLY true native 2D [ceil(N/32), ceil(K/32)] UE8M0 scales!
            # ZERO 32x np.repeat bloat.
            validate_mxfp8_2d_scales(scale, raw.shape[0], width)
            weight = mx.array(raw.view(np.uint8).copy().view("<u4"))
            if force_dense:
                # Ephemeral expansion strictly for dense-only tensors (e.g. biased linear / head / embed).
                dense_scales = mx.array(
                    expand_2d_mxfp8_scales_for_dequant(scale, raw.shape[0])
                )
                value = mx.dequantize(
                    weight, dense_scales, group_size=32, bits=8, mode="mxfp8"
                )
                return {"weight": value.astype(mx.bfloat16)}, None
            scales_2d = mx.array(np.ascontiguousarray(scale))
            values = {"weight": weight, "scales": scales_2d}
            spec = {
                "bits": 8,
                "mode": "mxfp8",
                "scale_block_rows": 32,
                "scale_layout": "2d_32x32",
            }
            return values, spec
        if scale.shape != (raw.shape[0], width // 32):
            raise ValueError("Unexpected block scale shape")
        weight = mx.array(raw.view(np.uint8).copy().view("<u4"))
        values = {"weight": weight, "scales": mx.array(scale)}
        spec = {"bits": bits, "mode": f"mxfp{bits}"}
        if force_dense:
            value = mx.dequantize(weight, values["scales"], group_size=32, **spec)
            return {"weight": value.astype(mx.bfloat16)}, None
        return values, spec
    if scale is not None:
        raise ValueError("Unexpected scale attached to a floating weight")
    return {"weight": decode_array(raw, dtype)}, None


def mapped(key):
    if key.startswith(("vision.", "aligner.", "image_")):
        return key.replace(".mlp.", ".ffn.") if key.startswith("vision.") else key
    return "language_model." + key


def source_engram_tables(mapping, config):
    tables = {}
    for key, filename in mapping.items():
        if ".engram.embed." not in key or not key.endswith(".weight"):
            continue
        prefix = key.rsplit(".", 1)[0]
        scale_key = prefix + ".scale"
        if scale_key not in mapping:
            scale_key = prefix + ".scales"
        bias_key = prefix + ".biases" if prefix + ".biases" in mapping else None
        spec = source_quantization_spec(config, prefix) if bias_key else None
        if bias_key:
            if spec is None:
                raise ValueError(
                    f"Packed Engram table without a declared quantization: {prefix}"
                )
            if mapping[bias_key] != mapping[scale_key]:
                raise ValueError(f"Engram metadata must share one shard: {prefix}")
        tables[mapped(prefix)] = {
            "weight_key": key,
            "weight_file": filename,
            "scale_key": scale_key if scale_key in mapping else None,
            "scale_file": mapping.get(scale_key),
            "bias_key": bias_key,
            "bits": spec["bits"] if spec else None,
            "group_size": spec["group_size"] if spec else None,
        }
    return tables


def strip_draft_config(config):
    """An export without draft weights must not advertise DSpark stages."""
    for values in (config, config.get("text_config", {})):
        for key in ("n_mtp_layers", "num_nextn_predict_layers", "dspark_block_size"):
            if key in values:
                values[key] = 0
        if "dspark_target_layer_ids" in values:
            values["dspark_target_layer_ids"] = []


def iter_source_weights(source, config, mapping, *, preserve_mtp=False):
    """Repack one projection at a time for either direct loading or export."""
    source = Path(source)
    # Sorted mlx_lm indexes put biases before weights.
    # Claim metadata first so only its weight emits it.
    readers, consumed = (
        {},
        {key for key in mapping if key.endswith((".scales", ".biases", ".scale"))},
    )

    engram_skipped = set()
    for table in source_engram_tables(mapping, config).values():
        engram_skipped.add(table["weight_key"])
        if table["scale_key"]:
            engram_skipped.add(table["scale_key"])
        if table["bias_key"]:
            engram_skipped.add(table["bias_key"])
    consumed.update(engram_skipped)

    shard_pending = {}
    for key, filename in mapping.items():
        if key in engram_skipped or (key.startswith("mtp.") and not preserve_mtp):
            continue
        shard_pending.setdefault(filename, set()).add(key)

    def read(key):
        filename = mapping[key]
        if filename not in readers:
            readers[filename] = TensorFile(source / filename)
        result = readers[filename].read(key)
        pending = shard_pending.get(filename)
        if pending is not None:
            pending.discard(key)
        return result

    def release_readers(*, close_all=False):
        # Every tensor read owns its bytes. Drop source shard handles as soon as
        # all keys from that shard are consumed so offline conversion does not
        # keep all 82 shards open in the unified buffer cache.
        if close_all:
            for reader in readers.values():
                reader.close()
            readers.clear()
            return
        done = [filename for filename in readers if not shard_pending.get(filename)]
        for filename in done:
            readers.pop(filename).close()

    def matrix(key, force_dense=False):
        # Affine sources use scales/biases; official MXFP sources use scale.
        prefix = key.removesuffix(".weight")
        fields = {}
        for field in ("weight", "scales", "biases", "scale"):
            sibling = prefix + "." + field
            if sibling in mapping:
                fields[field] = read(sibling)
                consumed.add(sibling)
        consumed.add(key)
        raw, dtype = fields["weight"]
        spec = source_quantization_spec(config, prefix) if dtype == "U32" else None
        scale, scale_dtype = fields.get("scales") or fields.get("scale") or (None, None)
        bias, bias_dtype = fields.get("biases") or (None, None)
        # QuantizedProjection cannot retain a linear bias, so keep that module dense.
        return repack_weight(
            raw,
            dtype,
            scale,
            scale_dtype,
            force_dense or prefix + ".bias" in mapping,
            bias=bias,
            bias_dtype=bias_dtype,
            spec=spec,
        )

    try:
        for key in mapping:
            if key in consumed or (key.startswith("mtp.") and not preserve_mtp):
                continue
            match = re.match(
                r"((?:layers|mtp)\.\d+\.ffn\.experts)\.(\d+)\.(w[123])\.weight$", key
            )
            if match:
                base, _, projection = match.groups()
                text_config = config.get("text_config", config)
                count = text_config["n_routed_experts"]
                if base.startswith("mtp."):
                    count = text_config.get("dspark_n_routed_experts") or count
                values, spec = [], None
                for expert in range(count):
                    parts, current = matrix(f"{base}.{expert}.{projection}.weight")
                    if expert and current != spec:
                        raise ValueError("Mixed expert formats within one projection")
                    spec = current
                    values.append(parts)
                prefix = mapped(f"{base}.{projection}")
                tensors = {
                    prefix + "." + name: mx.stack([v[name] for v in values])
                    for name in values[0]
                }
                del values
                release_readers()
                yield tensors, {prefix: spec} if spec else {}
                del tensors
            elif key.endswith(".weight"):
                # Pillar 4: enforce exact MXFP8 vs BF16 scope:
                #   - compressor.wkv/wgate & indexer.wk/weights_proj MUST stay BF16 (never MXFP8!).
                #   - wo_a stays native 2D [32,32] MXFP8 (drop duplicate 2.50 GiB BF16 wo_a!).
                if any(key.endswith(sfx) for sfx in V41_BF16_DENSE_PROJECTION_SUFFIXES):
                    prefix_chk = key.removesuffix(".weight")
                    if (
                        prefix_chk + ".scale" in mapping
                        or prefix_chk + ".scales" in mapping
                    ):
                        raise ValueError(
                            f"BF16-scoped projection {key} must not carry MXFP8 scales"
                        )
                force_dense = key.endswith(
                    (
                        ".markov_head.embed.weight",
                        ".markov_head.head.weight",
                    )
                ) or key in (
                    "head.weight",
                    "embed.weight",
                )
                values, spec = matrix(key, force_dense)
                prefix = mapped(key.removesuffix(".weight"))
                release_readers()
                yield (
                    {prefix + "." + name: value for name, value in values.items()},
                    {prefix: spec} if spec else {},
                )
                del values
            else:
                raw, dtype = read(key)
                value = decode_array(raw, dtype)
                release_readers()
                yield {mapped(key): value}, {}
                del value
                consumed.add(key)
                del raw
        leftover = (
            set(mapping)
            - consumed
            - {k for k in mapping if k.startswith("mtp.") and not preserve_mtp}
        )
        if leftover:
            raise ValueError(f"Unconverted target tensors: {sorted(leftover)[:10]}")
    finally:
        release_readers(close_all=True)


def convert(source, destination, *, preserve_mtp=False):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Conversion output already exists: {destination}")
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "deepseek_v41":
        raise ValueError("Expected the official deepseek_v41 checkpoint")
    mapping = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    destination.mkdir(parents=True)
    (destination / "engram").mkdir()
    tables = source_engram_tables(mapping, config)
    for table in tables.values():
        for label in ("weight_file", "scale_file"):
            filename = table.get(label)
            if filename is None:
                continue
            target = destination / "engram" / filename
            if not target.exists():
                try:
                    os.link(source / filename, target)
                except OSError:
                    shutil.copyfile(source / filename, target)
            table[label] = str(target.relative_to(destination))
    writer, quantized = ShardWriter(destination), {}
    for values, specs in iter_source_weights(
        source, config, mapping, preserve_mtp=preserve_mtp
    ):
        writer.add(values)
        quantized.update(specs)
    output_map = writer.finish()
    config.pop("quantization_config", None)
    if not preserve_mtp:
        strip_draft_config(config)
    # Strict version=2 for native 2D [32,32] MXFP8 scales (DEV-01): un-updated legacy loaders
    # MUST fail fast instead of silently feeding wrong-layout 2D scales into 1D kernels!
    config["omlx_deepseek_v41"] = {
        "version": 2,
        "mxfp8_scale_layout": "2d_32x32",
        "mxfp8_scale_block_rows": 32,
        "wo_a_mxfp8": True,
        "callsite_guards": list(V41_NATIVE_2D_MXFP8_CALLSITE_GUARDS),
        "quantized_modules": quantized,
        "engram_tables": tables,
        "preserve_mtp": preserve_mtp,
        "excluded_draft_tensors": (
            0 if preserve_mtp else sum(k.startswith("mtp.") for k in mapping)
        ),
    }
    for name in ("tokenizer.json", "tokenizer_config.json", "LICENSE"):
        if (source / name).is_file():
            shutil.copyfile(source / name, destination / name)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (destination / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": output_map}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-path", required=True)
    parser.add_argument("--mlx-path", required=True)
    parser.add_argument("--preserve-mtp", action="store_true")
    args = parser.parse_args()
    convert(args.hf_path, args.mlx_path, preserve_mtp=args.preserve_mtp)
