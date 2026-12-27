# SPDX-License-Identifier: Apache-2.0
"""DSpine drafter loader, reference parity and DeepSeek-V4.1 integration tests.

Run standalone (no pytest needed):

    uv run --no-project --offline --with mlx --with mlx-lm --with mlx-vlm \\
        --with numpy python tests/test_dspine_loader.py

and under pytest, where every ``test_*`` function becomes a case.

The numerical parity cases compare against the pinned Tencent/DSpine reference
``dspine_mlx`` package (commit 75cade7). Its location comes from
``DSPINE_REF_ROOT`` (the directory that *contains* the ``dspine_mlx`` package)
and defaults to this machine's read-only checkout. The checkpoint codec comes
from ``DSPINE_CODEC_DIR``, which holds ``dspine_checkpoint_codec.py``. Both are
required: a parity test that silently skipped would read as a pass.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REF_ROOT = Path(
    os.environ.get(
        "DSPINE_REF_ROOT", "/Users/omlx/dsp41-dspine/.run-dsp41-omlx/dspine-ref/dspine_mlx"
    )
)
CODEC_DIR = Path(
    os.environ.get("DSPINE_CODEC_DIR", "/Users/omlx/dsp41-dspine/scratch-refs")
)
for _path in (str(REPO), str(REF_ROOT), str(CODEC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

# A DeepSeek-V4.1 checkpoint is BF16 end to end and the DSpine bridge asserts
# BF16 activations, so the mock target is built BF16 (see _MockLanguageModel).
# Numpy has no BF16 buffer format, so comparisons widen through _np().
from mlx.utils import tree_flatten  # noqa: E402

import dspine_checkpoint_codec as codec  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402
from omlx.speculative import dspine as dsp  # noqa: E402
from omlx.speculative.dspine import bridge as ds_bridge  # noqa: E402
from omlx.speculative.dspine import config as ds_config  # noqa: E402
from omlx.speculative.dspine import model as ds_model  # noqa: E402
from omlx.speculative.dspine import selection as ds_selection  # noqa: E402

# --- synthetic checkpoint geometry ------------------------------------------
# Small enough to run on a laptop GPU in seconds, shaped exactly like the
# DeepSeek-V4.1 draft contract: 5 layers, 5120/17408-style SiLU MLP, GQA heads,
# a 1024-wide vocabulary (>= 16 chunks, so the chunked top-k path is exercised)
# and a code bridge with code_size 32 > rank 16.
L = 5
H = 64
INTER = 128
V = 1024
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 16
CODE_SIZE = 32
RANK = 16
HEAD_TOPK = 16
BLOCK = 16
TARGET_LAYER_IDS = (1, 10, 19, 28, 37)
NUM_TARGET_LAYERS = 40

_WORKDIR: Path | None = None
_WORLD: dict | None = None


def _as_numpy(tensors: dict) -> dict:
    """The codec is a numpy transform; bfloat16 has no numpy PEP3118 format."""
    out = {}
    for name, tensor in tensors.items():
        if tensor.dtype == mx.int64:
            out[name] = np.asarray(tensor, dtype=np.int64)
        elif tensor.dtype == mx.bool_:
            out[name] = np.asarray(tensor, dtype=np.bool_)
        else:
            out[name] = np.asarray(tensor.astype(mx.float32), dtype=np.float32)
    return out


def _to_mlx(tensors: dict) -> dict:
    out = {}
    for name, tensor in tensors.items():
        array = np.asarray(tensor)
        if array.dtype == np.int64:
            out[name] = mx.array(array, dtype=mx.int64)
        elif array.dtype == np.bool_:
            out[name] = mx.array(array, dtype=mx.bool_)
        else:
            out[name] = mx.array(array, dtype=mx.float32).astype(mx.bfloat16)
    return out


def _workdir() -> Path:
    global _WORKDIR
    if _WORKDIR is None:
        _WORKDIR = Path(tempfile.mkdtemp(prefix="dspine-test-"))
    return _WORKDIR


def _contract():
    return dataclasses.replace(
        codec.DSpineContract(),
        num_hidden_layers=L,
        hidden_size=H,
        intermediate_size=INTER,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=V,
        mask_token_id=V - 1,
        block_size=BLOCK,
        code_size=CODE_SIZE,
        rank=RANK,
        head_topk=HEAD_TOPK,
        target_layer_ids=TARGET_LAYER_IDS,
        num_target_layers=NUM_TARGET_LAYERS,
    )


def _require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _np(t):
    """A numpy view of a tensor, widening BF16 (which numpy cannot hold)."""
    if isinstance(t, mx.array) and t.dtype == mx.bfloat16:
        t = t.astype(mx.float32)
    return np.asarray(t)


def _cos(a, b) -> float:
    x = _np(a).astype(np.float64).ravel()
    y = _np(b).astype(np.float64).ravel()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return 0.0
    return float(x @ y / denom)


def _max_abs(a, b) -> float:
    x = _np(a).astype(np.float64)
    y = _np(b).astype(np.float64)
    return float(np.max(np.abs(x - y))) if x.size else 0.0


# --- the synthetic checkpoint -----------------------------------------------


def _export_checkpoint() -> tuple[Path, dict, dict]:
    """Write a Tencent-format DSpine checkpoint through the SpecForge codec.

    The values come from a freshly initialised draft model, so the round trip
    proves the codec's name map and the loader's 71-tensor contract agree —
    any key the loader expects that the exporter does not emit (or a shape they
    disagree on) fails here.
    """
    mx.random.seed(42)
    contract = _contract()
    config = codec.build_tencent_config(contract)
    _require(config["rope_scaling"] is None, "codec emitted rope_scaling")
    _require(
        config["code_bridge_second_pass"]["first_exact"] == L - 1,
        "codec emitted the wrong serial_table width",
    )
    cfg = ds_config.DraftConfig.from_dict(config)
    source = ds_model.DSpineDraftModel(cfg)
    # A trained checkpoint: independent writes, terminal disabled, versions 1.
    source.selected_prefix_bridge.independent_write_version = mx.array(1, dtype=mx.int64)
    source.selected_prefix_bridge.terminal_disabled_version = mx.array(1, dtype=mx.int64)
    source.selected_prefix_bridge.out.weight = mx.zeros((CODE_SIZE, RANK), dtype=mx.bfloat16)
    # A trained checkpoint is BF16; cast the fresh init before exporting so the
    # round trip is exact rather than lossy.
    from mlx.utils import tree_map

    source.update(
        tree_map(
            lambda t: t.astype(mx.bfloat16) if t.dtype == mx.float32 else t,
            source.parameters(),
        )
    )
    mx.eval(source.parameters())

    original = dict(tree_flatten(source.parameters()))
    specforge = codec.tencent_to_specforge(_as_numpy(original), num_layers=L)
    _require("transfer_ready" in specforge, "codec did not synthesize transfer_ready")
    tencent = _to_mlx(codec.specforge_to_tencent(specforge, num_layers=L))
    _require(len(tencent) == 71, f"export produced {len(tencent)} tensors, expected 71")

    root = _workdir() / "draft-checkpoint"
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config, indent=2))
    mx.save_safetensors(str(root / "model.safetensors"), tencent)
    return root, original, config


def _world() -> dict:
    """Build (once) the checkpoint, the loaded model, the target and the drafter."""
    global _WORLD
    if _WORLD is not None:
        return _WORLD
    path, original, config = _export_checkpoint()
    model, cfg = ds_model.load_dspine_model(path)
    target = _MockTarget()
    model.bind(target)
    mx.eval(model.parameters())
    tail = ds_selection.RefinementTail(model, model.head, *_serial_tables(model))
    reference = _reference_model(model)
    _WORLD = {
        "path": path,
        "original": original,
        "config": config,
        "cfg": cfg,
        "model": model,
        "target": target,
        "tail": tail,
        "reference": reference,
        "reference_cfg": _reference_cfg(path),
    }
    return _WORLD


def _serial_tables(model):
    bridge = model.selected_prefix_bridge
    return ds_bridge.build_serial_tables(
        head_rows=model.head.rows_range,
        vocab_size=model.head.vocab_size,
        norm_w=model.norm.weight,
        write_w=bridge.feature_write_weights[-1],
        pv_w=bridge.packed_weight[bridge.rank :],
        codebook=bridge.codebook,
        chunk=512,
    )


class _MockLanguageModel(nn.Module):
    """The DeepSeek-V4.1 language-model surface a DSpine drafter binds to."""

    def __init__(self, vocab: int, dim: int, n_layers: int, max_verify_rows: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        # BF16, like every DeepSeek-V4.1 checkpoint.
        self.embed.weight = mx.random.normal((vocab, dim)).astype(mx.bfloat16)
        self.head.weight = mx.random.normal((vocab, dim)).astype(mx.bfloat16)
        self.layers = [nn.Linear(1, 1) for _ in range(n_layers)]
        self.supports_capture_layer_ids = True
        self._omlx_mtp_max_verify_rows = max_verify_rows


class _MockTarget(nn.Module):
    """A target model in DeepSeek-V4.1 shape: ``language_model.embed`` / ``.head``."""

    def __init__(self, vocab: int = V, dim: int = H, n_layers: int = NUM_TARGET_LAYERS):
        super().__init__()
        self.language_model = _MockLanguageModel(vocab, dim, n_layers)


def _reference_cfg(path: Path):
    from dspine_mlx.config import load_draft_config as ref_load

    return ref_load(path)


def _reference_model(model):
    """A Tencent reference draft model holding the loaded checkpoint's weights."""
    if not REF_ROOT.is_dir():
        raise RuntimeError(
            f"DSpine reference checkout missing at {REF_ROOT}; parity tests "
            "cannot run (set DSPINE_REF_ROOT)"
        )
    from dspine_mlx.model import DSpineDraftModel as RefModel

    cfg = _reference_cfg(_workdir() / "draft-checkpoint")
    ref = RefModel(cfg)
    ref.load_weights(list(tree_flatten(model.parameters())), strict=True)
    ref.selected_prefix_bridge.prepare()
    mx.eval(ref.parameters())
    return ref


# --- (a) checkpoint detection, strict load and 71-tensor round trip ---------


def test_is_dspine_checkpoint():
    root = _workdir() / "draft-checkpoint"
    _require(dsp.is_dspine_checkpoint(root), "is_dspine_checkpoint rejected a DSpine draft")
    _require(
        dsp.is_dspine_checkpoint(root / "config.json"),
        "is_dspine_checkpoint rejected a direct config.json path",
    )
    # Negative controls: no config, a DFlash checkpoint, an unrelated family.
    _require(not dsp.is_dspine_checkpoint(None), "None must not be a DSpine checkpoint")
    _require(
        not dsp.is_dspine_checkpoint(_workdir() / "does-not-exist"),
        "a missing path must not be a DSpine checkpoint",
    )
    dflash = _workdir() / "dflash-draft"
    dflash.mkdir(exist_ok=True)
    (dflash / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DFlashDraftModel"],
                "num_hidden_layers": 1,
                "dflash_config": {"draft_block_causal": True, "mask_token_id": 1},
            }
        )
    )
    _require(
        not dsp.is_dspine_checkpoint(dflash),
        "a DFlash checkpoint (no code bridge) must stay on the DFlash path",
    )


def test_round_trip_load_matches_export():
    world = _world()
    original = world["original"]
    model = world["model"]
    loaded = dict(tree_flatten(model.parameters()))
    _require(
        set(loaded) == set(original),
        f"parameter names differ after load: {sorted(set(loaded) ^ set(original))}",
    )
    for name, want in original.items():
        _require(
            tuple(loaded[name].shape) == tuple(want.shape),
            f"{name} shape {loaded[name].shape} != {want.shape}",
        )
        diff = _max_abs(loaded[name], want)
        _require(diff == 0.0, f"{name} changed value through the export/load round trip: {diff}")
    # The loader checked the two config-only version scalars.
    _require(
        len(list((world["path"]).glob("*.safetensors"))) == 1,
        "expected exactly one safetensors shard",
    )
    _require(model.head.vocab_size == V, f"head vocab {model.head.vocab_size} != {V}")
    _require(
        model.selected_prefix_bridge.packed_weight is not None,
        "load_dspine_model must leave the bridge prepared",
    )


def test_strict_load_rejects_bad_checkpoints():
    base = _workdir() / "draft-checkpoint"
    weights = mx.load(str(base / "model.safetensors"))
    config = json.loads((base / "config.json").read_text())

    def _write(name: str, tensors: dict, cfg: dict | None = None) -> Path:
        root = _workdir() / name
        root.mkdir(exist_ok=True)
        (root / "config.json").write_text(json.dumps(cfg or config))
        mx.save_safetensors(str(root / "model.safetensors"), tensors)
        return root

    cases = []
    missing = dict(weights)
    del missing["norm.weight"]
    cases.append(("missing-tensor", _write("bad-missing", missing)))

    extra = dict(weights)
    extra["bogus.weight"] = mx.zeros((2, 2), dtype=mx.bfloat16)
    cases.append(("extra-tensor", _write("bad-extra", extra)))

    wrong_version = dict(weights)
    wrong_version["draft_block_causal_version"] = mx.array(2, dtype=mx.int64)
    cases.append(("bad-version", _write("bad-version", wrong_version)))

    nonzero_terminal = dict(weights)
    nonzero_terminal["selected_prefix_bridge.out.weight"] = mx.ones(
        (CODE_SIZE, RANK), dtype=mx.bfloat16
    )
    cases.append(("nonzero-terminal", _write("bad-terminal", nonzero_terminal)))

    for name, root in cases:
        try:
            ds_model.load_dspine_model(root)
        except (ValueError, FileNotFoundError):
            pass
        else:
            raise AssertionError(f"{name} checkpoint loaded instead of failing")

    # A config that asks for a mechanism this port does not implement.
    for key, value in (
        ("selector_rank", 8),
        ("selected_prefix_terminal", True),
        ("selected_prefix_feature_write_mode", "fused"),
        ("draft_block_causal", False),
    ):
        cfg = json.loads(json.dumps(config))
        cfg["dflash_config"][key] = value
        root = _write(f"bad-config-{key}", weights, cfg)
        try:
            ds_config.load_draft_config(root)
        except ValueError:
            pass
        else:
            raise AssertionError(f"config with {key}={value!r} was accepted")
    cfg = json.loads(json.dumps(config))
    cfg["rope_scaling"] = {"type": "linear", "factor": 2.0}
    root = _write("bad-config-rope", weights, cfg)
    try:
        ds_config.load_draft_config(root)
    except ValueError:
        pass
    else:
        raise AssertionError("a nonzero rope_scaling config was accepted")


# --- (b) numerical parity against Tencent/DSpine ----------------------------


def test_bridge_parity():
    world = _world()
    mine = world["model"].selected_prefix_bridge
    ref_model = world["reference"]
    ref = ref_model.selected_prefix_bridge
    from dspine_mlx.model import DSpineDraftModel as RefModel  # noqa: F401

    mx.eval(ref.parameters(), mine.parameters())
    rng = np.random.default_rng(7)
    hidden = mx.array(
        rng.standard_normal((2, BLOCK, H)).astype(np.float16).astype(np.float32)
    ).astype(mx.bfloat16)
    input_ids = mx.array(
        rng.integers(0, V, size=(2, BLOCK)).astype(np.int32), dtype=mx.int32
    )
    next_norm_mine = nn.RMSNorm(H, eps=1e-6)
    next_norm_ref = nn.RMSNorm(H, eps=1e-6)
    next_norm_mine.weight = mx.array(next_norm_mine.weight)
    next_norm_ref.weight = mx.array(next_norm_mine.weight)
    mx.eval(next_norm_mine.parameters(), next_norm_ref.parameters())

    for layer in (0, L // 2, L - 1):
        stash_mine: dict = {}
        stash_ref: dict = {}
        out_mine, raw_mine = mine(
            hidden, None, input_ids, layer, next_norm_mine, stash_mine
        )
        out_ref, raw_ref = ref(hidden, None, input_ids, layer, next_norm_ref, stash_ref)
        mx.eval(out_mine, raw_mine, out_ref, raw_ref)
        _require(
            out_mine.dtype == mx.bfloat16,
            f"bridge layer {layer} returned {out_mine.dtype}, expected bfloat16",
        )
        _require(
            np.array_equal(_np(out_mine), _np(out_ref)),
            f"bridge layer {layer} normed output differs from the reference "
            f"(max |d| = {_max_abs(out_mine, out_ref)})",
        )
        _require(
            np.array_equal(_np(raw_mine), _np(raw_ref)),
            f"bridge layer {layer} raw output differs from the reference",
        )
        for key in ("raw", "rms", "packed"):
            _require(
                np.array_equal(_np(stash_mine[key]), _np(stash_ref[key])),
                f"bridge layer {layer} stash[{key}] differs from the reference",
            )
        _require(
            _cos(out_mine, out_ref) > 0.999999,
            f"bridge layer {layer} cosine {_cos(out_mine, out_ref)} <= 0.999999",
        )


def test_serial_tables_and_tail_parity():
    world = _world()
    model = world["model"]
    tail = world["tail"]
    ref_model = world["reference"]
    from dspine_mlx.bridge import build_serial_tables as ref_build
    from dspine_mlx.propose import RefinementTail as RefTail

    bridge = model.selected_prefix_bridge
    ref_bridge = ref_model.selected_prefix_bridge
    args = dict(
        vocab_size=model.head.vocab_size,
        norm_w=model.norm.weight,
        write_w=bridge.feature_write_weights[-1],
        pv_w=bridge.packed_weight[bridge.rank :],
        codebook=bridge.codebook,
        chunk=512,
    )
    tg, tsv = ds_bridge.build_serial_tables(head_rows=model.head.rows_range, **args)
    ref_tg, ref_tsv = ref_build(head_rows=model.head.rows_range, **args)
    mx.eval(tg, tsv, ref_tg, ref_tsv)
    _require(tuple(tg.shape) == (V, RANK), f"TG shape {tg.shape} != {(V, RANK)}")
    _require(tuple(tsv.shape) == (V, 2 * RANK), f"TSV shape {tsv.shape} != {(V, 2 * RANK)}")
    _require(
        np.array_equal(_np(tg), _np(ref_tg)),
        f"TG differs from the reference (max |d| = {_max_abs(tg, ref_tg)})",
    )
    _require(
        np.array_equal(_np(tsv), _np(ref_tsv)),
        f"TSV differs from the reference (max |d| = {_max_abs(tsv, ref_tsv)})",
    )

    # The reference draft module has no head accessor of its own (the reference
    # wraps it in a TargetAdapter); the weights are identical here, so the
    # loaded model's accessor serves both tails.
    ref_tail = RefTail(ref_model, model.head, ref_tg, ref_tsv)
    block_ids, rows, stash, anchor = _block_round(model, seed=11)

    tokens_mine, cand_mine = tail.greedy(rows, stash, anchor)
    tokens_ref, cand_ref = ref_tail.greedy(rows, stash, anchor)
    mx.eval(tokens_mine, cand_mine, tokens_ref, cand_ref)
    _require(
        np.array_equal(np.asarray(cand_mine), np.asarray(cand_ref)),
        "greedy candidate ids differ from the reference",
    )
    _require(
        np.array_equal(np.asarray(tokens_mine), np.asarray(tokens_ref)),
        "greedy draft chain differs from the reference: "
        f"{np.asarray(tokens_mine).tolist()} vs {np.asarray(tokens_ref).tolist()}",
    )

    uniforms = mx.array(np.linspace(0.01, 0.99, BLOCK - 1).astype(np.float32))
    kw = dict(inv_temp=1.0, top_k=HEAD_TOPK, top_p=0.95, min_p=0.0, uniforms=uniforms)
    tok_m, q_m, cand_m = tail.sampled(rows, stash, anchor, **kw)
    tok_r, q_r, cand_r = ref_tail.sampled(rows, stash, anchor, **kw)
    mx.eval(tok_m, q_m, cand_m, tok_r, q_r, cand_r)
    _require(
        np.array_equal(np.asarray(cand_m), np.asarray(cand_r)),
        "sampled candidate ids differ from the reference",
    )
    _require(
        np.array_equal(np.asarray(tok_m), np.asarray(tok_r)),
        "sampled draft chain differs from the reference",
    )
    _require(_cos(q_m, q_r) > 0.999999, f"sampled q cosine {_cos(q_m, q_r)} <= 0.999999")
    _require(_max_abs(q_m, q_r) < 1e-6, f"sampled q max |d| {_max_abs(q_m, q_r)} >= 1e-6")
    # q is a probability row: it is normalized over the kept candidates.
    row_sums = np.asarray(q_m).astype(np.float64).sum(axis=-1)
    _require(
        np.allclose(row_sums, 1.0, atol=1e-5),
        f"sampled q rows are not normalized: {row_sums.tolist()}",
    )
    # The reference's q is a probability set; the MTP contract needs log q.
    logq = ds_selection.log_candidate_probs(q_m)
    _require(
        np.all(np.asarray(logq) <= 1e-6),
        "log_candidate_probs produced a positive log density",
    )
    _require(
        np.allclose(np.exp(np.asarray(logq)).sum(axis=-1), 1.0, atol=1e-5),
        "log q does not exponentiate back to the normalized candidate row",
    )


def _block_round(model, seed: int):
    """A fresh-ring block forward: (block_ids, rows, stash, anchor)."""
    rng = np.random.default_rng(seed)
    anchor = mx.array([int(rng.integers(0, V))], dtype=mx.int32)
    block = model.mask_token_id
    block_ids = mx.array([[int(anchor[0]), *([block] * (BLOCK - 1))]], dtype=mx.int32)
    ctx = mx.array(
        rng.standard_normal((1, 24, len(model.target_layer_ids) * H))
        .astype(np.float16)
        .astype(np.float32)
    ).astype(mx.bfloat16)
    ctx_proj = model.project_context(ctx)
    normed, stash, rings = model.block_forward(block_ids, ctx_proj=ctx_proj)
    mx.eval(normed, rings[0][0])
    return block_ids, normed[0, 1:], stash, anchor


def test_block_forward_matches_reference_model():
    """The ring forward matches the reference's cached forward on a fresh ring.

    The reference's *no-cache* branch rotates block queries at offset 0 while
    its context sits at 0..S-1, which puts the block on top of the context's
    positions; its generator never takes that branch (``generate.py`` always
    passes ``draft_caches``). The comparison therefore uses a fresh ``KVCache``
    list, where the block starts at offset S — the same absolute layout the
    ring gives a block, and the layout the checkpoint was trained with.
    """
    world = _world()
    model = world["model"]
    ref_model = world["reference"]
    ref_model._embed_tokens = model.embed_tokens
    rng = np.random.default_rng(21)
    anchor_id = int(rng.integers(0, V))
    block_ids = mx.array(
        [[anchor_id, *([model.mask_token_id] * (BLOCK - 1))]], dtype=mx.int32
    )
    ctx = mx.array(
        rng.standard_normal((1, 24, len(model.target_layer_ids) * H))
        .astype(np.float16)
        .astype(np.float32)
    ).astype(mx.bfloat16)
    normed_mine, _stash_mine, _rings = model.block_forward(
        block_ids, ctx_proj=model.project_context(ctx)
    )
    caches = ref_model.make_cache()
    normed_ref, _stash_ref = ref_model(ctx, block_ids, caches)
    mx.eval(normed_mine, normed_ref)
    _require(
        normed_mine.shape == normed_ref.shape,
        f"block forward shape {normed_mine.shape} != {normed_ref.shape}",
    )
    _require(
        _cos(normed_mine[0, 1:], normed_ref[0, 1:]) > 0.999999,
        "block forward deviates from the reference model: cosine "
        f"{_cos(normed_mine[0, 1:], normed_ref[0, 1:])}",
    )
    _require(
        _max_abs(normed_mine[0, 1:], normed_ref[0, 1:]) < 5e-2,
        "block forward deviates from the reference model: max |d| "
        f"{_max_abs(normed_mine[0, 1:], normed_ref[0, 1:])}",
    )


def _set_reference_window(model, window: int) -> None:
    """Give the reference draft the window the ring is serving.

    The reference reads its window off the checkpoint config, so a test that
    serves a smaller window has to say so or the two forwards would legitimately
    disagree about which context rows a block query can see.
    """
    for layer in model.layers:
        layer.self_attn.window = window


def test_ring_wraparound_matches_reference():
    """A wrapped ring is bit-identical to the reference's windowed attention.

    The reference is handed the whole context in one ``append_context`` and left
    to slice it by its own window: its ``start = max(0, q0 - (W-1))`` slice is
    exactly the span a wrapped ring still holds, and both then place the block
    at the same absolute positions. Equality is therefore expected, not
    approximate — the assertion is on the bits.
    """
    world = _world()
    model = world["model"]
    ref_model = world["reference"]
    ref_model._embed_tokens = model.embed_tokens
    window = 8
    ring_slots = window - 1
    capacity = ring_slots + BLOCK
    _set_reference_window(ref_model, window)
    for feed in (capacity + 9, 100):
        rng = np.random.default_rng(31)
        ctx_all = mx.array(
            rng.standard_normal((1, feed, len(model.target_layer_ids) * H))
            .astype(np.float16)
            .astype(np.float32)
        ).astype(mx.bfloat16)
        rings = None
        for i in range(feed):
            _normed, _stash, rings = model.block_forward(
                mx.array(
                    [[int((i * 7) % V), *([V - 1] * (BLOCK - 1))]], dtype=mx.int32
                ),
                ctx_proj=model.project_context(ctx_all[:, i : i + 1]),
                rings=rings,
                base=i,
                capacity=capacity,
                window=window,
            )
        mx.eval(rings[0][0], rings[0][1], rings[0][2])
        pos = np.asarray(rings[0][2])[0]
        live = sorted(int(p) for p in pos if p >= 0)
        _require(
            len(live) == capacity,
            f"ring holds {len(live)} live slots after {feed} writes, expected {capacity}",
        )
        _require(
            live == list(range(feed - capacity, feed)),
            f"ring positions are not the newest contiguous span: {live[:3]}..{live[-3:]}",
        )
        _require(
            int(pos.max()) == feed - 1,
            f"newest ring position {int(pos.max())} != {feed - 1}",
        )

        anchor = mx.array([int(rng.integers(0, V))], dtype=mx.int32)
        block_ids = mx.array(
            [[int(anchor[0]), *([V - 1] * (BLOCK - 1))]], dtype=mx.int32
        )
        normed_ring, _stash, _rings = model.block_forward(
            block_ids, rings=rings, base=feed, capacity=capacity, window=window
        )
        caches = ref_model.make_cache()
        ref_model.append_context(ctx_all, caches)
        normed_ref, _ = ref_model(None, block_ids, caches)
        mx.eval(normed_ring, normed_ref)
        _require(
            _cos(normed_ring[0, 1:], normed_ref[0, 1:]) > 0.999999,
            f"wrapped ring (feed={feed}) deviates from the reference: cosine "
            f"{_cos(normed_ring[0, 1:], normed_ref[0, 1:])}",
        )
        _require(
            _max_abs(normed_ring[0, 1:], normed_ref[0, 1:]) == 0.0,
            f"wrapped ring (feed={feed}) is not bit-exact: max |d| "
            f"{_max_abs(normed_ring[0, 1:], normed_ref[0, 1:])}",
        )


# --- (c) drafter lifecycle on a DeepSeek-V4.1-shaped target -----------------


def _samplers():
    from omlx.utils.sampling import make_sampler

    greedy = make_sampler(temp=0.0)
    sampled = make_sampler(temp=1.0, top_p=0.95, top_k=0, min_p=0.0)
    return greedy, sampled


def _gen_batch(sampler):
    return SimpleNamespace(samplers=[sampler], fallback_sampler=None)


def _captures(width: int, rows: int = 1, concat: bool = False, seed: int = 0):
    """A target capture: K per-layer arrays, or one pre-concatenated array."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((rows, width, H)).astype(np.float16).astype(np.float32)
    layers = [mx.array(base + 0.01 * i) for i in range(len(TARGET_LAYER_IDS))]
    if concat:
        return mx.concatenate(layers, axis=-1)
    return layers


def test_drafter_greedy_lifecycle():
    world = _world()
    drafter = dsp.load_dspine_drafter(str(world["path"]), world["target"], window_size=8)
    _require(drafter.kind == "dspine", f"drafter kind is {drafter.kind!r}")
    _require(drafter.causal is True, "a DSpine block must be causal")
    _require(drafter.block_size == BLOCK, f"block {drafter.block_size} != {BLOCK}")
    _require(drafter.depth == BLOCK - 1, f"depth {drafter.depth} != {BLOCK - 1}")
    _require(drafter.window == 8, f"window {drafter.window} != 8")
    _require(drafter.ring_slots == 7, f"ring_slots {drafter.ring_slots} != 7")
    _require(drafter.capacity == 7 + BLOCK, f"capacity {drafter.capacity} != {7 + BLOCK}")
    _require(
        drafter.concat_size == len(TARGET_LAYER_IDS) * H,
        f"concat_size {drafter.concat_size} != {len(TARGET_LAYER_IDS) * H}",
    )

    greedy, _sampled = _samplers()
    gb = _gen_batch(greedy)
    state = bg._MtpState(uid="row-a")
    drafter.seed_request("req-a", _captures(6, seed=1), position=0)
    drafter.bind_uid("req-a", "row-a")
    drafter.observe(["row-a"], _captures(1, seed=2))
    anchor = mx.array([42], dtype=mx.uint32)
    drafter.draft([(gb, state, _captures(1, seed=3), anchor, None)])
    mx.eval(state.drafts)
    _require(
        tuple(state.drafts.shape) == (BLOCK - 1,),
        f"greedy drafts shape {state.drafts.shape} != {(BLOCK - 1,)}",
    )
    _require(
        state.drafts.dtype == mx.uint32,
        f"drafts dtype {state.drafts.dtype}, expected uint32",
    )
    _require(
        state.draft_accept_lps == [],
        "a greedy row must hand the verifier an empty draft distribution",
    )
    ids = [int(t) for t in state.drafts]
    _require(all(0 <= t < V for t in ids), f"draft ids outside the vocabulary: {ids}")
    # Position 0 of the block is the anchor; drafts start at block position 1.
    _require(state.drafts.shape[0] == BLOCK - 1, "drafts must cover block positions 1..T-1")
    _require(drafter.context_length("row-a") == 8, f"fed {drafter.context_length('row-a')} != 8")

    # A second cycle continues the same ring instead of restarting it.
    drafter.draft([(gb, state, _captures(1, seed=4), mx.array([43], dtype=mx.uint32), None)])
    mx.eval(state.drafts)
    _require(
        drafter.context_length("row-a") == 9,
        f"second cycle fed {drafter.context_length('row-a')} != 9",
    )


def test_drafter_sampled_sparse_q():
    world = _world()
    drafter = dsp.load_dspine_drafter(str(world["path"]), world["target"], window_size=32)
    _greedy, sampled = _samplers()
    gb = _gen_batch(sampled)
    state = bg._MtpState(uid="row-b")
    # A pre-concatenated capture, the DeepSeek-V4.1 return shape.
    drafter.seed_request("req-b", _captures(9, concat=True, seed=5), position=0)
    drafter.bind_uid("req-b", "row-b")
    drafter.draft(
        [
            (
                gb,
                state,
                _captures(1, concat=True, seed=6),
                mx.array([77], dtype=mx.uint32),
                None,
            )
        ]
    )
    q = state.draft_accept_lps
    mx.eval(state.drafts, *q.arrays())
    _require(isinstance(q, bg.SparseDraftQ), f"sampled row handed {type(q).__name__}")
    n = int(state.drafts.shape[0])
    _require(len(q) == n, f"SparseDraftQ holds {len(q)} rows for {n} drafts")
    _require(tuple(q.ids.shape) == (n, HEAD_TOPK), f"ids shape {q.ids.shape}")
    _require(tuple(q.logq.shape) == (n, HEAD_TOPK), f"logq shape {q.logq.shape}")
    _require(q.vocab == V, f"q vocab {q.vocab} != {V}")

    ids = np.asarray(q.ids)
    logq = np.asarray(q.logq)
    drafts = np.asarray(state.drafts).astype(np.int64)
    for row in range(n):
        _require(
            len(set(ids[row].tolist())) == HEAD_TOPK,
            f"row {row} has duplicate candidate ids: {ids[row].tolist()}",
        )
        _require(
            drafts[row] in ids[row].tolist(),
            f"drafted token {drafts[row]} is not among row {row}'s candidates",
        )
        _require(
            np.all(logq[row] <= 1e-6),
            f"row {row} has a positive log density",
        )
        mass = float(np.exp(logq[row]).sum())
        _require(
            0.0 < mass <= 1.0 + 1e-4,
            f"row {row} q mass {mass} is not a partial distribution",
        )
        dense = np.asarray(q[row])
        _require(dense.shape == (V,), f"dense q row shape {dense.shape} != {(V,)}")
        finite = np.isfinite(dense)
        _require(
            finite.sum() <= HEAD_TOPK,
            f"row {row} dense q has {int(finite.sum())} finite entries, "
            f"more than the {HEAD_TOPK} candidates",
        )
        _require(
            bool(finite[drafts[row]]),
            f"row {row} drafted token {drafts[row]} has no dense q mass",
        )

    # The real verifier accepts this packet: 1 + k accepted flags, k drafts,
    # k residual tokens, 1 bonus token.
    support = np.random.default_rng(8).standard_normal((n + 1, V)).astype(np.float32)
    logp = support - np.log(np.exp(support).sum(axis=-1, keepdims=True))
    ids_top = bg_top_k(logp, 256)
    vals = np.take_along_axis(logp, ids_top, axis=-1)
    packet = bg._verify_on_support(
        mx.array(ids_top, dtype=mx.int32).reshape(-1, 256),
        mx.array(vals, dtype=mx.float32).reshape(-1, 256),
        state.drafts,
        q,
    )
    mx.eval(packet)
    flat = np.asarray(packet).reshape(-1)
    # _verify_on_support returns [accept_len, *drafts, *residuals, bonus].
    _require(
        flat.shape[0] == 2 * n + 2,
        f"verify packet has {flat.shape[0]} entries for n={n}, expected {2 * n + 2}",
    )
    _require(
        0 <= int(flat[0]) <= n,
        f"verified accept length {int(flat[0])} is outside 0..{n}",
    )
    _require(
        all(0 <= int(t) < V for t in flat[1 : n + 1]),
        "the verify packet's draft columns are not token ids",
    )


def bg_top_k(logp: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-logp, axis=-1)[:, :k]


def test_drafter_predraft_adopt_and_discard():
    world = _world()
    drafter = dsp.load_dspine_drafter(str(world["path"]), world["target"], window_size=64)
    greedy, sampled = _samplers()
    state = bg._MtpState(uid="row-c")
    drafter.seed_request("req-c", _captures(4, seed=9), position=0)
    drafter.bind_uid("req-c", "row-c")
    gb = _gen_batch(greedy)
    before = drafter.context_length("row-c")
    pending_before = drafter._rows["row-c"].pending_len

    # A predraft writes every verify row but only ``count`` of them commit.
    verify_rows = _captures(BLOCK, rows=1, seed=10)
    ok = drafter.predraft(
        gb, state, verify_rows, mx.array([3], dtype=mx.int32), mx.array([11], dtype=mx.uint32)
    )
    _require(ok, "predraft declined a block that fits the ring")
    drafter.adopt_predraft(state, 4)
    mx.eval(state.drafts)
    after = drafter.context_length("row-c")
    _require(
        after == before + pending_before + 4,
        f"adopt advanced fed to {after}, expected {before + pending_before + 4} "
        f"(pending {pending_before} + 4 committed)",
    )
    row = drafter._rows["row-c"]
    pos = np.asarray(row.rings[0][2])[0]
    _require(
        int(pos.max()) < after,
        f"adopted ring still holds a speculative slot at {int(pos.max())} >= {after}",
    )
    _require(
        tuple(state.drafts.shape) == (BLOCK - 1,),
        f"adopted drafts shape {state.drafts.shape}",
    )

    # A discard leaves the ring untouched.
    snapshot = _np(row.rings[0][0]).copy()
    fed_before = drafter.context_length("row-c")
    ok = drafter.predraft(
        gb, state, _captures(BLOCK, rows=1, seed=11), mx.array([2], dtype=mx.int32),
        mx.array([12], dtype=mx.uint32),
    )
    _require(ok, "second predraft declined")
    drafter.discard_predraft()
    _require(
        drafter.context_length("row-c") == fed_before,
        "discard_predraft changed the fed count",
    )
    _require(
        np.array_equal(_np(row.rings[0][0]), snapshot),
        "discard_predraft changed the stored ring",
    )

    # A context that cannot fit the ring is declined, not silently truncated.
    huge = _captures(drafter.ring_slots + BLOCK, rows=1, seed=12)
    drafter.seed("row-c", _captures(drafter.ring_slots + 1, seed=13))
    _require(
        not drafter.predraft(gb, state, huge, mx.array([1], dtype=mx.int32), mx.array([1])),
        "predraft accepted a context wider than the ring",
    )
    _ = sampled


def test_prefix_cache_hit_and_release():
    world = _world()
    drafter = dsp.load_dspine_drafter(str(world["path"]), world["target"], window_size=16)
    greedy, _ = _samplers()
    gb = _gen_batch(greedy)
    state = bg._MtpState(uid="row-d")
    drafter.seed_request("req-d", _captures(5, seed=14), position=0)
    drafter.bind_uid("req-d", "row-d")
    drafter.draft([(gb, state, _captures(1, seed=15), mx.array([5], dtype=mx.uint32), None)])
    mx.eval(state.drafts)
    fed = drafter.context_length("row-d")
    _require(fed == 6, f"first cycle fed {fed} != 6")
    tokens = list(range(fed))
    drafter.release(["row-d"])
    drafter.release_request("req-d", tokens=tokens)
    _require("row-d" not in drafter._rows, "release must forget the row")
    _require(
        "req-d" not in drafter._released, "release_request must consume the released ring"
    )

    # A different prefix must not be served by that ring.
    _require(
        drafter.prepare_request("req-other", [999] * fed, fed) == 0,
        "prepare_request served a ring to a different prefix",
    )
    # A shorter prefix inside the ring's stored capacity rewinds copy-on-write;
    # a prefix past the stored ring returns 0.
    rewound = drafter.prepare_request("req-rewind", tokens, fed - 1)
    _require(
        rewound == fed - 1,
        f"prepare_request rewound {rewound}, expected {fed - 1}",
    )
    drafter.bind_uid("req-rewind", "row-rewind")
    rw_pos = sorted(int(p) for p in np.asarray(drafter._rows["row-rewind"].rings[0][2])[0] if p >= 0)
    _require(
        rw_pos == list(range(fed - 1)),
        f"rewound ring still held slots >= {fed - 1}: {rw_pos}",
    )
    drafter.release(["row-rewind"])
    drafter.release_request("req-rewind")

    restored = drafter.prepare_request("req-d", tokens, fed)
    _require(restored == fed, f"prepare_request restored {restored} of {fed} tokens")
    drafter.bind_uid("req-d", "row-f")
    _require(
        drafter.context_length("row-f") == fed,
        f"restored row fed {drafter.context_length('row-f')} != {fed}",
    )
    row = drafter._rows["row-f"]
    _require(row.rings is not None, "restored row has no ring")
    live = sorted(int(p) for p in np.asarray(row.rings[0][2])[0] if p >= 0)
    _require(
        live == list(range(fed - len(live), fed)),
        f"restored ring positions are not the fed span: {live}",
    )
    # The restored ring still drafts.
    restored_state = bg._MtpState(uid="row-f")
    drafter.draft(
        [
            (
                gb,
                restored_state,
                _captures(1, seed=18),
                mx.array([6], dtype=mx.uint32),
                None,
            )
        ]
    )
    mx.eval(restored_state.drafts)
    _require(
        drafter.context_length("row-f") == fed + 1,
        f"restored row drafted to fed {drafter.context_length('row-f')}",
    )
    drafter.clear()
    _require(drafter._rows == {} and drafter._kept == {}, "clear must drop every row")


def test_observe_and_release_rows():
    world = _world()
    drafter = dsp.load_dspine_drafter(str(world["path"]), world["target"], window_size=16)
    for uid in ("r1", "r2"):
        drafter.seed_request(uid, _captures(2, seed=16))
        drafter.bind_uid(uid, uid)
    batched = _captures(1, rows=2, seed=17)
    with drafter.decode_scope(("r1", "r2")):
        drafter.observe(("r1", "r2"), batched)
    _require(drafter.scope_uids is None, "decode_scope must restore the previous scope")
    for uid in ("r1", "r2"):
        # seed_request queued 2 rows and observe queued 1; neither is fed to a
        # ring until a block consumes them.
        _require(
            drafter._rows[uid].pending_len == 3,
            f"{uid} queued {drafter._rows[uid].pending_len} != 3",
        )
        _require(
            drafter.context_length(uid) == 0,
            f"{uid} fed {drafter.context_length(uid)} before its first block",
        )
    drafter.reset_rows()
    _require(drafter._rows == {}, "reset_rows must forget rows")
    _require(
        len(drafter._kept) == 0,
        "reset_rows must keep finished requests' contexts out of the row map",
    )
    drafter.clear()


# --- (d) CED prefill safety -------------------------------------------------


def test_ced_prefill_safety():
    world = _world()

    @dataclasses.dataclass(frozen=True)
    class _HostConfig:
        n_layers: int = NUM_TARGET_LAYERS
        ced_prefill: bool = True

    class _Host:
        def __init__(self, ced: bool = True):
            self._config = _HostConfig(ced_prefill=ced)
            self.log: list[str] = []

    class _StubDrafter:
        def __init__(self, ids):
            self.target_layer_ids = list(ids)
            self.depth = BLOCK - 1

        def clear(self):
            pass

    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Collect()
    logger = logging.getLogger("omlx.speculative.dspine")
    logger.addHandler(handler)
    previous_level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        # Encoder-half tap: CED prefill skips the decoder half and can never
        # supply layer 1, so attaching must disable it.
        host = _Host()
        dsp.attach_drafter(host, _StubDrafter((1, 10, 19, 28, 37)))
        _require(
            host._config.ced_prefill is False,
            "CED prefill stayed on with a tap at layer 1 (<= midpoint 20)",
        )
        _require(
            any(
                "CED prefill disabled" in r.getMessage() for r in records
            ),
            f"no CED warning was logged: {[r.getMessage() for r in records]}",
        )
        _require(
            host._omlx_mtp_max_chain_depth == BLOCK - 1,
            "attach must declare the block drafter's chain ceiling",
        )
        _require(host._omlx_mtp_depth == BLOCK - 1, "attach must declare the depth")

        # Decoder-half taps: the tail still runs under CED, so it stays on.
        records.clear()
        host2 = _Host()
        dsp.attach_drafter(host2, _StubDrafter((21, 25, 29, 33, 37)))
        _require(
            host2._config.ced_prefill is True,
            "CED prefill was disabled although every tap is past the midpoint",
        )
        _require(
            not any("CED prefill disabled" in r.getMessage() for r in records),
            "a CED warning was logged for a decoder-half tap list",
        )

        # A model with CED already off is left alone and silent.
        records.clear()
        host3 = _Host(ced=False)
        dsp.attach_drafter(host3, _StubDrafter((1, 10, 19, 28, 37)))
        _require(host3._config.ced_prefill is False, "CED state changed unexpectedly")
        _require(not records, f"unexpected log records: {[r.getMessage() for r in records]}")

        # Detach clears the ceiling so a later attach falls back to the default.
        dsp.detach_drafter(host)
        _require(host._omlx_drafter is None, "detach must clear _omlx_drafter")
        _require(host._omlx_mtp_max_chain_depth == 0, "detach must reset the chain ceiling")
        _require(
            host._omlx_mtp_decode_enabled is False, "detach must disable MTP decode"
        )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    _ = world


def test_block_size_resolution():
    world = _world()
    cfg = world["cfg"]
    _require(
        dsp.resolve_dspine_block_size(cfg, None, 16) == BLOCK,
        "a 16-row verify target must allow the trained 16-token block",
    )
    _require(
        dsp.resolve_dspine_block_size(cfg, None, None) == 9,
        "without a verify-row ceiling the Lightning limit (9) applies",
    )
    _require(
        dsp.resolve_dspine_block_size(cfg, 4, 16) == 4,
        "an explicit smaller block must be kept",
    )
    _require(
        dsp.resolve_dspine_block_size(cfg, 64, 16) == BLOCK,
        "a block larger than the checkpoint was trained for must clamp to 16",
    )
    try:
        dsp.resolve_dspine_block_size(cfg, 1, 16)
    except ValueError:
        pass
    else:
        raise AssertionError("block size 1 was accepted")

    per_row = dsp.context_bytes_per_row(world["config"], window=8192)
    _require(per_row > 0, "context_bytes_per_row must be positive")
    _require(
        dsp.context_bytes_per_row(world["config"], window=16) < per_row,
        "a smaller window must cost less per row",
    )
    _require(dsp.serial_tables_bytes(world["config"]) > 0, "serial tables must cost bytes")


def test_deepseek_v41_capture_contract():
    """The V4.1 forward serves a drafter's own tap list, per layer."""
    from omlx.patches.deepseek_v41 import mtp as v41_mtp

    class _LM:
        def __init__(self, ids, drafter_ids):
            self._config = SimpleNamespace(dspark_target_layer_ids=tuple(ids))
            self._omlx_drafter = (
                SimpleNamespace(target_layer_ids=list(drafter_ids))
                if drafter_ids
                else None
            )

        _capture_targets = None

    # Pull the real resolver off the V4.1 language model class.
    from omlx.patches.deepseek_v41.language import LanguageModel

    resolver = LanguageModel._capture_targets
    lm = _LM((1, 5), None)
    _require(
        resolver(lm) == (1, 5),
        f"without a drafter the embedded DSpark taps must apply, got {resolver(lm)}",
    )
    lm._omlx_drafter = SimpleNamespace(target_layer_ids=[21, 25])
    _require(
        resolver(lm) == (21, 25),
        f"an attached drafter's taps must win, got {resolver(lm)}",
    )

    # The capture is presented as per-layer hidden states for the MTP contract.
    rows, width = 3, len((21, 25)) * H
    hidden = mx.array(np.arange(rows * width, dtype=np.float32)).reshape(1, rows, width)
    out = v41_mtp._layer_capture_output(
        (mx.zeros((1, rows, V)), hidden), [21, 25], (21, 25)
    )
    _require(
        len(out.hidden_states) == 3,
        f"hidden_states has {len(out.hidden_states)} entries, expected taps + 1",
    )
    _require(
        tuple(out.hidden_states[0].shape) == (1, rows, H),
        f"per-layer capture shape {out.hidden_states[0].shape}",
    )
    _require(
        _max_abs(out.hidden_states[0], hidden[..., :H]) == 0.0,
        "the first tap was not sliced from the concatenated capture",
    )
    _require(
        _max_abs(out.hidden_states[1], hidden[..., H:]) == 0.0,
        "the second tap was not sliced from the concatenated capture",
    )
    none_out = v41_mtp._layer_capture_output((mx.zeros((1, 1, V)), None), [21], (21,))
    _require(
        none_out.hidden_states is None,
        "a cache-only chunk must report no hidden states rather than raising",
    )
    try:
        v41_mtp._layer_capture_output((mx.zeros((1, 1, V)), hidden), [1], (21, 25))
    except ValueError:
        pass
    else:
        raise AssertionError("a mismatched capture_layer_ids request was accepted")


def test_predraft_partial_acceptance_matches_draft_bit_exact():
    """Predraft with lazy partial acceptance (count < verify_rows) must match
    draft() given only the committed rows — bit-exact, zero rejected-row leakage."""
    world = _world()
    model = world["model"]
    target = world["target"]
    rng = np.random.default_rng(77)

    # Seed identical initial context (6 tokens) into two independent drafters.
    init_ctx = mx.array(
        rng.standard_normal((1, 6, len(model.target_layer_ids) * H))
        .astype(np.float16)
        .astype(np.float32)
    ).astype(mx.bfloat16)
    verify_ctx = mx.array(
        rng.standard_normal((1, BLOCK, len(model.target_layer_ids) * H))
        .astype(np.float16)
        .astype(np.float32)
    ).astype(mx.bfloat16)
    anchor_tok = mx.array([11], dtype=mx.int32)
    committed_count = 3  # partial acceptance: rows 3..BLOCK-1 are rejected!

    greedy_sampler, _ = _samplers()
    gb = _gen_batch(greedy_sampler)

    d_ref = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="ref", window_size=32)
    st_ref = SimpleNamespace(uid=1, drafts=None, draft_lps=None, draft_accept_lps=None)
    d_ref.seed(1, init_ctx)
    d_ref.draft([(gb, st_ref, verify_ctx[:, :committed_count], anchor_tok, None)])

    d_pre = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="pre", window_size=32)
    st_pre = SimpleNamespace(uid=1, drafts=None, draft_lps=None, draft_accept_lps=None)
    d_pre.seed(1, init_ctx)
    ok = d_pre.predraft(
        gb,
        st_pre,
        verify_ctx,
        mx.array([committed_count], dtype=mx.int32),
        anchor_tok,
    )
    _require(ok, "predraft should succeed within ring_slots")
    d_pre.adopt_predraft(st_pre, committed_count)
    mx.eval(st_ref.drafts, st_pre.drafts)
    _require(
        np.array_equal(np.asarray(st_ref.drafts), np.asarray(st_pre.drafts)),
        f"partial-acceptance predraft diverged from exact draft: "
        f"{np.asarray(st_pre.drafts).tolist()} vs {np.asarray(st_ref.drafts).tolist()}",
    )
    _require(
        d_pre.context_length(1) == d_ref.context_length(1) == 6 + committed_count,
        f"fed length mismatch: {d_pre.context_length(1)} vs {d_ref.context_length(1)}",
    )
    # A follow-up draft must also stay bit-exact (proving rejected ring slots stayed masked/invalidated).
    next_ctx = mx.array(
        rng.standard_normal((1, 2, len(model.target_layer_ids) * H))
        .astype(np.float16)
        .astype(np.float32)
    ).astype(mx.bfloat16)
    next_anchor = mx.array([17], dtype=mx.int32)
    d_ref.draft([(gb, st_ref, next_ctx, next_anchor, None)])
    d_pre.draft([(gb, st_pre, next_ctx, next_anchor, None)])
    mx.eval(st_ref.drafts, st_pre.drafts)
    _require(
        np.array_equal(np.asarray(st_ref.drafts), np.asarray(st_pre.drafts)),
        "follow-up draft after partial predraft diverged (rejected slots leaked)",
    )


def test_draft_attention_attend_and_non_five_layer_load():
    """DraftAttention.attend() uses mask='causal' (not invalid causal= kwarg)
    and load_dspine_model() supports non-5-layer checkpoints while requiring
    both version scalars."""
    world = _world()
    attn = world["model"].layers[0].self_attn
    q = mx.zeros((1, attn.n_heads, 4, attn.head_dim), dtype=mx.bfloat16)
    k = mx.zeros((1, attn.n_kv_heads, 4, attn.head_dim), dtype=mx.bfloat16)
    v = mx.zeros((1, attn.n_kv_heads, 4, attn.head_dim), dtype=mx.bfloat16)
    out = attn.attend(q, k, v)
    mx.eval(out)
    _require(tuple(out.shape) == (1, 4, H), f"unexpected attend output shape {out.shape}")

    # Build and load a 2-layer (38-tensor) DSpine checkpoint without expect_tensors override.
    raw_cfg = json.loads((world["path"] / "config.json").read_text())
    raw_cfg["num_hidden_layers"] = 2
    raw_cfg["layer_types"] = ["sliding_attention", "sliding_attention"]
    raw_cfg["max_window_layers"] = 2
    raw_cfg["code_bridge_second_pass"]["first_exact"] = 1
    raw_cfg["dflash_config"]["selected_prefix_feature_layers"] = [1, 2]
    cfg2 = ds_config.DraftConfig.from_dict(raw_cfg)
    m2 = ds_model.DSpineDraftModel(cfg2)
    tensors2 = dict(tree_flatten(m2.parameters()))
    tensors2["selected_prefix_bridge.out.weight"] = mx.zeros(
        tensors2["selected_prefix_bridge.out.weight"].shape, dtype=mx.bfloat16
    )
    tensors2["selected_prefix_bridge.independent_write_version"] = mx.array(1, dtype=mx.int64)
    tensors2["selected_prefix_bridge.terminal_disabled_version"] = mx.array(1, dtype=mx.int64)
    tensors2["draft_block_causal_version"] = mx.array(1, dtype=mx.int64)
    tensors2["last_write_refine_version"] = mx.array(1, dtype=mx.int64)
    _require(len(tensors2) == 3 + 11 * 2 + 13, f"expected 38 tensors, got {len(tensors2)}")

    d2 = _workdir() / "two_layer_ckpt"
    d2.mkdir(parents=True, exist_ok=True)
    (d2 / "config.json").write_text(json.dumps(raw_cfg, indent=2))
    mx.save_safetensors(str(d2 / "model.safetensors"), tensors2)
    loaded2, _ = ds_model.load_dspine_model(d2)
    _require(len(loaded2.layers) == 2, "2-layer DSpine checkpoint failed to load")

    # Dropping a config-time version scalar must fail even with expect_tensors=None.
    d2_bad = _workdir() / "two_layer_missing_ver"
    d2_bad.mkdir(parents=True, exist_ok=True)
    (d2_bad / "config.json").write_text(json.dumps(raw_cfg, indent=2))
    bad_t = dict(tensors2)
    bad_t.pop("draft_block_causal_version")
    mx.save_safetensors(str(d2_bad / "model.safetensors"), bad_t)
    try:
        ds_model.load_dspine_model(d2_bad)
    except ValueError as exc:
        _require("version scalar" in str(exc), f"unexpected error: {exc}")
    else:
        raise AssertionError("checkpoint missing draft_block_causal_version was accepted")


def test_batched_drafting_matches_single_row_and_prefix_invariance():
    """Batched multi-row DSpine drafting matches independent single-row runs,
    honors concurrency-capped causal prefixes, mixed greedy/sampled cohorts,
    depth-0 context advances, and row churn without cross-row leakage."""
    world = _world()
    model = world["model"]
    target = world["target"]
    greedy, sampled = _samplers()
    gb_greedy = _gen_batch(greedy)
    gb_sampled = _gen_batch(sampled)

    # 4 concurrent rows with heterogeneous initial context lengths (some wrapping
    # window=12), heterogeneous pending counts (including 0), and distinct anchors.
    window = 12
    init_lens = [3, 14, 0, 9]
    step1_lens = [2, 5, 1, 0]
    step2_lens = [1, 3, 2, 4]
    anchors1 = [13, 41, 77, 109]
    anchors2 = [19, 53, 83, 127]

    init_ctxs = [
        _captures(n, concat=True, seed=100 + i) if n else None
        for i, n in enumerate(init_lens)
    ]
    step1_ctxs = [
        _captures(n, concat=True, seed=200 + i) if n else None
        for i, n in enumerate(step1_lens)
    ]
    step2_ctxs = [
        _captures(n, concat=True, seed=300 + i)
        for i, n in enumerate(step2_lens)
    ]

    # Reference: 4 completely independent single-row drafters.
    ref_drafters = [
        dsp.DSpineDrafter(model, block_size=BLOCK, source_path=f"ref-{i}", window_size=window)
        for i in range(4)
    ]
    ref_states = [bg._MtpState(uid=f"u{i}", chain=True, depth=BLOCK - 1) for i in range(4)]
    for i in range(4):
        if init_ctxs[i] is not None:
            ref_drafters[i].seed(f"u{i}", init_ctxs[i])
        ref_drafters[i].draft(
            [(gb_greedy, ref_states[i], step1_ctxs[i], mx.array([anchors1[i]], dtype=mx.uint32), None)]
        )
        mx.eval(ref_states[i].drafts)

    # Batched: 1 drafter handling all 4 rows in a single forward.
    batched = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="batch", window_size=window)
    b_states = [bg._MtpState(uid=f"u{i}", chain=True, depth=BLOCK - 1) for i in range(4)]
    for i in range(4):
        if init_ctxs[i] is not None:
            batched.seed(f"u{i}", init_ctxs[i])
    batched.draft(
        [
            (gb_greedy, b_states[i], step1_ctxs[i], mx.array([anchors1[i]], dtype=mx.uint32), None)
            for i in range(4)
        ]
    )
    mx.eval(*[st.drafts for st in b_states])
    for i in range(4):
        got = np.asarray(b_states[i].drafts)
        want = np.asarray(ref_states[i].drafts)
        _require(
            np.array_equal(got, want),
            f"batched row {i} step1 diverged from single-row: {got.tolist()} vs {want.tolist()}",
        )
        _require(
            batched.context_length(f"u{i}") == ref_drafters[i].context_length(f"u{i}"),
            f"row {i} fed mismatch: {batched.context_length(f'u{i}')} vs {ref_drafters[i].context_length(f'u{i}')}",
        )

    # Prefix invariance at concurrency-capped depths (B=2 -> 7, B=4 -> 3, B=8 -> 1)
    # and heterogeneous per-row depths inside one batch.
    for cap_depths in ([3, 3, 3, 3], [7, 4, 2, 1]):
        cap_drafter = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="cap", window_size=window)
        c_states = [
            bg._MtpState(uid=f"u{i}", chain=True, depth=cap_depths[i]) for i in range(4)
        ]
        for i in range(4):
            if init_ctxs[i] is not None:
                cap_drafter.seed(f"u{i}", init_ctxs[i])
        cap_drafter.draft(
            [
                (gb_greedy, c_states[i], step1_ctxs[i], mx.array([anchors1[i]], dtype=mx.uint32), None)
                for i in range(4)
            ]
        )
        mx.eval(*[st.drafts for st in c_states])
        for i, d in enumerate(cap_depths):
            got = np.asarray(c_states[i].drafts)
            want = np.asarray(ref_states[i].drafts)[:d]
            _require(
                got.shape == (d,) and np.array_equal(got, want),
                f"prefix depth={d} row {i} diverged: {got.tolist()} vs {want.tolist()}",
            )

    # Cohort churn: release row 1, keep rows 0, 2, 3 and advance step 2.
    batched.release(["u1"])
    _require("u1" not in batched._rows, "released row stayed in _rows")
    for i in (0, 2, 3):
        ref_drafters[i].draft(
            [(gb_greedy, ref_states[i], step2_ctxs[i], mx.array([anchors2[i]], dtype=mx.uint32), None)]
        )
        mx.eval(ref_states[i].drafts)
    batched.draft(
        [
            (gb_greedy, b_states[i], step2_ctxs[i], mx.array([anchors2[i]], dtype=mx.uint32), None)
            for i in (0, 2, 3)
        ]
    )
    mx.eval(*[b_states[i].drafts for i in (0, 2, 3)])
    for i in (0, 2, 3):
        got = np.asarray(b_states[i].drafts)
        want = np.asarray(ref_states[i].drafts)
        _require(
            np.array_equal(got, want),
            f"post-churn row {i} step2 diverged: {got.tolist()} vs {want.tolist()}",
        )

    # Mixed batch (2 greedy + 2 sampled) shares one head matmul and produces valid
    # greedy drafts + valid SparseDraftQ packets at depth=4.
    mixed = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="mixed", window_size=window)
    m_states = [bg._MtpState(uid=f"m{i}", chain=True, depth=4) for i in range(4)]
    m_gbs = [gb_greedy, gb_sampled, gb_greedy, gb_sampled]
    mixed.draft(
        [
            (m_gbs[i], m_states[i], step2_ctxs[i], mx.array([anchors2[i]], dtype=mx.uint32), None)
            for i in range(4)
        ]
    )
    for i in range(4):
        mx.eval(m_states[i].drafts)
        _require(
            tuple(m_states[i].drafts.shape) == (4,),
            f"mixed row {i} draft count {m_states[i].drafts.shape} != (4,)",
        )
        if i in (0, 2):
            _require(m_states[i].draft_accept_lps == [], f"greedy row {i} had SparseDraftQ")
        else:
            q = m_states[i].draft_accept_lps
            mx.eval(*q.arrays())
            _require(isinstance(q, bg.SparseDraftQ) and len(q) == 4, f"sampled row {i} bad SparseDraftQ")
            drafts_np = np.asarray(m_states[i].drafts).astype(np.int64)
            ids_np = np.asarray(q.ids)
            for pos in range(4):
                _require(drafts_np[pos] in ids_np[pos].tolist(), f"sampled token not in candidates")

    # Depth-0 escape hatch advances context ring and emits 0 drafts cleanly.
    zero_state = bg._MtpState(uid="z0", chain=True, depth=4)
    zero_state.controller = SimpleNamespace(cur=0)
    mixed.draft([(gb_greedy, zero_state, _captures(3, concat=True, seed=99), mx.array([5], dtype=mx.uint32), None)])
    mx.eval(zero_state.drafts)
    _require(tuple(zero_state.drafts.shape) == (0,), f"depth-0 drafts shape {zero_state.drafts.shape}")
    _require(mixed.context_length("z0") + mixed._row("z0").pending_len == 3, f"depth-0 did not buffer context: {mixed.context_length('z0')} + {mixed._row('z0').pending_len}")
    _ = target


def test_multi_request_attach_and_verify_rows_together():
    """attach_drafter enables multi-request batch MTP, disables competing embedded
    DSpark priming, and fused_batch._verify_rows_together passes per-tap captures
    and dispatches one batched drafter.draft(jobs) call for greedy and sampled rows."""
    from omlx.patches.mlx_lm_mtp import fused_batch

    world = _world()
    model = world["model"]
    target = world["target"]
    drafter = dsp.load_dspine_drafter(
        str(world["path"]), target, window_size=32, verify_mode="adaptive"
    )
    _require(drafter.adaptive is True, "adaptive verify_mode must set drafter.adaptive=True")
    _require(
        dsp.resolve_dspine_verify_mode("dflash") is False
        and dsp.resolve_dspine_verify_mode("off") is False
        and dsp.resolve_dspine_verify_mode(None) is True,
        "resolve_dspine_verify_mode contract mismatch",
    )
    try:
        dsp.resolve_dspine_verify_mode("bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("bogus verify_mode was accepted")

    # Verify attach_drafter / detach_drafter on a DeepSeek-V4.1-shaped host with
    # embedded DSpark initially active.
    @dataclasses.dataclass(frozen=True)
    class _V41Cfg:
        n_layers: int = NUM_TARGET_LAYERS
        ced_prefill: bool = True

    class _V41Host:
        def __init__(self):
            self._config = _V41Cfg()
            self._omlx_dspark_decode_enabled = True
            self.layers = [SimpleNamespace() for _ in range(2)]
            self.draft_calls = []

        def mtp_shared_verify_rows(self):
            return 16

        def mtp_verify_rows_ok(self, caches, width):
            return len(caches) >= 2 and len(caches) * width <= 16

        def mtp_verify_rows(self, inputs, row_caches):
            B, R = inputs.shape
            # Target accepts draft[0] and rejects draft[1] on row 0; accepts all on row 1.
            logits = mx.full((B, R, V), -20.0, dtype=mx.float32)
            d0 = inputs[0, 1:].tolist()
            d1 = inputs[1, 1:].tolist()
            row0_targets = [int(d0[0]), 55 if int(d0[1]) != 55 else 56, 7, 8]
            row1_targets = [int(d1[0]), int(d1[1]), int(d1[2]), 99]
            for pos, tok in enumerate(row0_targets[:R]):
                logits[0, pos, tok] = 20.0
            for pos, tok in enumerate(row1_targets[:R]):
                logits[1, pos, tok] = 20.0
            hidden = mx.ones((B, R, len(TARGET_LAYER_IDS) * H), dtype=mx.bfloat16) * 0.25
            return logits, hidden, row_caches

        def mtp_partial_rollback(self, cache, accepted, num_drafts):
            return True

    host = _V41Host()
    dsp.attach_drafter(host, drafter)
    _require(host._omlx_mtp_multi_request is True, "attach_drafter must enable multi_request")
    _require(host._omlx_mtp_independent_verify is True, "V4.1 host must keep independent_verify")
    _require(host._omlx_dspark_decode_enabled is False, "attach_drafter must suppress embedded DSpark")
    _require(bg._dspark_host(host) is None, "_dspark_host must be None while DSpine is attached")
    _require(bg._model_supports_batch_mtp(host) is True, "host must be batch-MTP eligible")
    _require(all(getattr(l, "_omlx_verify_exact", False) for l in host.layers), "layers must set _omlx_verify_exact")

    # Verify BatchPolicy concurrency capping for width=16.
    for n_reqs, want_depth in ((2, 3), (3, 2), (4, 2), (5, 2), (6, 1), (8, 1)):
        dummy_gb = SimpleNamespace(model=host, uids=list(range(n_reqs)))
        pol = bg._batch_policy_for_next(dummy_gb)
        _require(
            pol.max_depth == want_depth,
            f"BatchPolicy max_depth for B={n_reqs} is {pol.max_depth}, expected {want_depth}",
        )

    # End-to-end _verify_rows_together with B=2 greedy rows at depth=3 (width=4).
    greedy, sampled = _samplers()
    s0 = bg._MtpState(uid=10, chain=True, depth=3)
    s1 = bg._MtpState(uid=11, chain=True, depth=3)
    s0.next_main = mx.array([10], dtype=mx.uint32)
    s1.next_main = mx.array([20], dtype=mx.uint32)
    s0.drafts = mx.array([11, 12, 13], dtype=mx.uint32)
    s1.drafts = mx.array([21, 22, 23], dtype=mx.uint32)
    s0.draft_accept_lps = []
    s1.draft_accept_lps = []

    class _FakeBatch:
        def __init__(self, samplers_list):
            self.model = host
            self.uids = [10, 11]
            self.samplers = samplers_list
            self.fallback_sampler = None
            self.logits_processors = [[], []]
            self.stop_sequences = [[], []]
            self._token_context = [SimpleNamespace(tokens=[]), SimpleNamespace(tokens=[])]
            self.tokens = [[1, 2], [3, 4]]
            self.max_tokens = [64, 64]
            self._num_tokens = [1, 1]
            self._matchers = [
                SimpleNamespace(advance=lambda _tok: False),
                SimpleNamespace(advance=lambda _tok: False),
            ]
            self.prompt_cache = [SimpleNamespace(), SimpleNamespace()]

        def extract_cache(self, idx):
            return [SimpleNamespace(idx=idx)]

    batch = _FakeBatch([greedy, greedy])
    batch_state = bg._MtpBatchState(states={10: s0, 11: s1})
    replacements = {}
    draft_batches = []
    orig_draft = drafter.draft

    def _spy_draft(jobs):
        draft_batches.append(len(jobs))
        return orig_draft(jobs)

    drafter.draft = _spy_draft
    try:
        ok = fused_batch._verify_rows_together(batch, batch_state, host, [0, 1], replacements)
    finally:
        drafter.draft = orig_draft

    _require(ok is True, "_verify_rows_together returned False for DSpine host")
    _require(
        draft_batches == [2],
        f"expected ONE batched drafter.draft call of size 2, got {draft_batches}",
    )
    mx.eval(s0.drafts, s1.drafts)
    # Row 0 accepted 1 draft + 1 verify -> 2 committed rows fed; Row 1 accepted 3 + bonus -> 4 fed.
    _require(drafter.context_length(10) == 2, f"row 0 fed {drafter.context_length(10)} != 2")
    _require(drafter.context_length(11) == 4, f"row 1 fed {drafter.context_length(11)} != 4")
    _require(tuple(s0.drafts.shape) == (3,) and tuple(s1.drafts.shape) == (3,), "next drafts must respect depth=3")

    # End-to-end _verify_rows_together with B=2 STOCHASTIC rows at depth=3.
    drafter_s = dsp.load_dspine_drafter(
        str(world["path"]), target, window_size=32, verify_mode="adaptive"
    )
    dsp.attach_drafter(host, drafter_s)
    st0 = bg._MtpState(uid=10, chain=True, depth=3)
    st1 = bg._MtpState(uid=11, chain=True, depth=3)
    drafter_s.draft(
        [
            (_gen_batch(sampled), st0, _captures(2, concat=True, seed=50), mx.array([10], dtype=mx.uint32), None),
            (_gen_batch(sampled), st1, _captures(2, concat=True, seed=51), mx.array([20], dtype=mx.uint32), None),
        ]
    )
    mx.eval(st0.drafts, st1.drafts, *st0.draft_accept_lps.arrays(), *st1.draft_accept_lps.arrays())
    st0.next_main = mx.array([10], dtype=mx.uint32)
    st1.next_main = mx.array([20], dtype=mx.uint32)
    batch_s = _FakeBatch([sampled, sampled])
    batch_state_s = bg._MtpBatchState(states={10: st0, 11: st1})
    s_draft_batches = []
    orig_s_draft = drafter_s.draft

    def _spy_s_draft(jobs):
        s_draft_batches.append(len(jobs))
        return orig_s_draft(jobs)

    drafter_s.draft = _spy_s_draft
    try:
        ok_s = fused_batch._verify_rows_together(batch_s, batch_state_s, host, [0, 1], {})
    finally:
        drafter_s.draft = orig_s_draft
    _require(ok_s is True, "_verify_rows_together returned False for stochastic DSpine batch")
    _require(
        s_draft_batches == [2],
        f"expected ONE batched stochastic draft of size 2, got {s_draft_batches}",
    )
    _require(
        isinstance(st0.draft_accept_lps, bg.SparseDraftQ)
        and isinstance(st1.draft_accept_lps, bg.SparseDraftQ),
        "stochastic shared verify did not produce SparseDraftQ for both rows",
    )

    # Verify DSparkMixin.__call__ decode_scope observation forwards batched captures
    # to drafter.observe() without triggering embedded DSpark capture_prompt.
    from omlx.patches.deepseek_v41.mtp import DSparkMixin

    class _ObserveHost(DSparkMixin):
        def __init__(self):
            self._config = _V41Cfg(ced_prefill=False)
            self._omlx_drafter = drafter_s
            self._omlx_dspark_decode_enabled = False
            self._omlx_mtp_verify_only = False
            self.saw_return_dspark_hidden = None

        def make_cache(self):
            return [SimpleNamespace()]

        def _forward(self, input_ids, cache=None, **kwargs):
            self.saw_return_dspark_hidden = kwargs.get("return_dspark_hidden")
            B, S = input_ids.shape
            logits = mx.zeros((B, S, V), dtype=mx.float32)
            hidden = mx.ones((B, S, len(TARGET_LAYER_IDS) * H), dtype=mx.bfloat16) * 0.5
            return (logits, hidden) if self.saw_return_dspark_hidden else logits

    obs_host = _ObserveHost()
    before_p0 = drafter_s._rows[10].pending_len
    before_p1 = drafter_s._rows[11].pending_len
    with drafter_s.decode_scope((10, 11)):
        out_logits = obs_host(mx.array([[1], [2]], dtype=mx.int32), cache=[SimpleNamespace()])
    _require(obs_host.saw_return_dspark_hidden is True, "decode_scope did not request hidden capture")
    _require(tuple(out_logits.shape) == (2, 1, V), f"observe returned unexpected logits {out_logits.shape}")
    _require(
        drafter_s._rows[10].pending_len == before_p0 + 1
        and drafter_s._rows[11].pending_len == before_p1 + 1,
        "decode_scope did not queue observed captures for both rows",
    )

    # Detach restores previous embedded DSpark state cleanly.
    dsp.detach_drafter(host)
    _require(host._omlx_dspark_decode_enabled is True, "detach_drafter must restore _omlx_dspark_decode_enabled")
    _ = model


def test_live_parent_fork_ring_inheritance():
    """Forked sub-agents inherit a live parent orchestrator's 8K ring copy-on-write
    (exact or rewound within capacity), producing bit-exact drafts without mutating
    the parent's ring."""
    world = _world()
    model = world["model"]
    greedy, _sampled = _samplers()
    gb = _gen_batch(greedy)

    window = 16
    drafter = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="fork", window_size=window)
    parent_tokens = list(range(100, 108))  # 8 tokens
    parent_ctx = _captures(8, concat=True, seed=401)
    parent_state = bg._MtpState(uid="parent", chain=True, depth=4)
    drafter.register_request_tokens("req-parent", parent_tokens)
    drafter.seed_request("req-parent", parent_ctx[:, :6], position=0)
    drafter.bind_uid("req-parent", "parent")
    drafter.draft([(gb, parent_state, parent_ctx[:, 6:8], mx.array([107], dtype=mx.uint32), None)])
    mx.eval(parent_state.drafts)
    _require(drafter.context_length("parent") == 8, "parent fed != 8")
    parent_k_before = _np(drafter._rows["parent"].rings[0][0]).copy()

    # Fork 1: exact prefix match at cached=8 while parent is STILL LIVE.
    fork1_tokens = parent_tokens + [200, 201]
    hit1 = drafter.prepare_request("req-fork1", fork1_tokens, 8)
    _require(hit1 == 8, f"live-parent exact fork restored {hit1} != 8")
    drafter.bind_uid("req-fork1", "fork1")
    fork1_state = bg._MtpState(uid="fork1", chain=True, depth=4)
    fork1_extra = _captures(2, concat=True, seed=402)
    drafter.draft([(gb, fork1_state, fork1_extra, mx.array([201], dtype=mx.uint32), None)])
    mx.eval(fork1_state.drafts)

    # Compare fork1 against an independent clean drafter that processed parent_ctx + fork1_extra.
    ref1 = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="ref1", window_size=window)
    ref1_state = bg._MtpState(uid="r1", chain=True, depth=4)
    ref1.seed("r1", parent_ctx)
    ref1.draft([(gb, ref1_state, fork1_extra, mx.array([201], dtype=mx.uint32), None)])
    mx.eval(ref1_state.drafts)
    _require(
        np.array_equal(np.asarray(fork1_state.drafts), np.asarray(ref1_state.drafts)),
        "live-parent exact fork diverged from clean reference",
    )

    # Fork 2: rewound fork at cached=6 (parent is at fed=8, delta=2 < capacity).
    fork2_tokens = parent_tokens[:6] + [300]
    hit2 = drafter.prepare_request("req-fork2", fork2_tokens, 6)
    _require(hit2 == 6, f"live-parent rewound fork restored {hit2} != 6")
    drafter.bind_uid("req-fork2", "fork2")
    fork2_state = bg._MtpState(uid="fork2", chain=True, depth=4)
    fork2_extra = _captures(1, concat=True, seed=403)
    drafter.draft([(gb, fork2_state, fork2_extra, mx.array([300], dtype=mx.uint32), None)])
    mx.eval(fork2_state.drafts)

    ref2 = dsp.DSpineDrafter(model, block_size=BLOCK, source_path="ref2", window_size=window)
    ref2_state = bg._MtpState(uid="r2", chain=True, depth=4)
    ref2.seed("r2", parent_ctx[:, :6])
    ref2.draft([(gb, ref2_state, fork2_extra, mx.array([300], dtype=mx.uint32), None)])
    mx.eval(ref2_state.drafts)
    _require(
        np.array_equal(np.asarray(fork2_state.drafts), np.asarray(ref2_state.drafts)),
        "live-parent rewound fork diverged from clean reference",
    )

    # Verify copy-on-write: parent's ring bytes were untouched by both forks!
    _require(
        np.array_equal(_np(drafter._rows["parent"].rings[0][0]), parent_k_before),
        "forked children mutated parent's live ring",
    )


# --- (e) repository hygiene -------------------------------------------------

_MODIFIED = (
    "omlx/speculative/dspine/__init__.py",
    "omlx/speculative/dspine/config.py",
    "omlx/speculative/dspine/bridge.py",
    "omlx/speculative/dspine/model.py",
    "omlx/speculative/dspine/selection.py",
    "omlx/speculative/dspine/drafter.py",
    "omlx/patches/deepseek_v41/language.py",
    "omlx/patches/deepseek_v41/model.py",
    "omlx/patches/deepseek_v41/mtp.py",
    "omlx/patches/mlx_lm_mtp/batch_generator.py",
    "omlx/patches/mlx_lm_mtp/fused_batch.py",
    "omlx/scheduler.py",
    "omlx/utils/model_loading.py",
    "omlx/engine_pool.py",
    "omlx/engine/batched.py",
    "omlx/engine/vlm.py",
    "tests/test_dspine_loader.py",
)


def test_modified_files_compile():
    failures = []
    for rel in _MODIFIED:
        path = REPO / rel
        _require(path.is_file(), f"{rel} is missing")
        try:
            py_compile.compile(str(path), doraise=True, cfile=str(_workdir() / "pyc.tmp"))
        except py_compile.PyCompileError as exc:
            failures.append(f"{rel}: {exc}")
    if failures:
        raise AssertionError("syntax errors:\n" + "\n".join(failures))


def test_git_worktree_is_scoped():
    if shutil.which("git") is None:
        raise AssertionError("git is required for the worktree check")
    status = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    changed = set()
    for line in status.splitlines():
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        changed.add(path)
    unexpected = sorted(changed - set(_MODIFIED))
    _require(
        not unexpected,
        "changes outside the DSpine integration: " + ", ".join(unexpected),
    )
    missing = sorted(set(_MODIFIED) - changed)
    if missing:
        # A clean commit is also acceptable: every file is tracked and clean.
        print(f"  note: {len(missing)} file(s) already committed: {missing}")
    # The reference checkout and the run directory live outside the repository.
    _require(
        not any(p.startswith("..") for p in changed),
        "a change escaped the repository root",
    )


# --- runner -----------------------------------------------------------------


def _main() -> int:
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    failures = []
    for name, fn in tests:
        print(f"[ RUN  ] {name}", flush=True)
        try:
            fn()
        except Exception as exc:
            failures.append((name, exc, traceback.format_exc()))
            print(f"[ FAIL ] {name}: {type(exc).__name__}: {exc}", flush=True)
        else:
            print(f"[  OK  ] {name}", flush=True)
    print()
    print(f"{len(tests) - len(failures)}/{len(tests)} tests passed")
    if failures:
        for name, _exc, tb in failures:
            print(f"\n--- {name} ---\n{tb}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
