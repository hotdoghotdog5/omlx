#!/usr/bin/env python3
"""Forensic 40-Layer Parity & Per-Stage Latency Profiler (DEV-07, DEV-11, DEV-12).

Standalone, `vm_watchdog.py`-compatible verification wheel that:
  Phase 1 (MLX Zero-MTP FP32 Reference Capture -> /tmp/v41_mlx_zero_mtp_ref.npz):
    - Runs MLX FP32-accumulated reference (`native_metal41_only=False`, `preserve_mtp=False`,
      `OMLX_V41_SHORTLIST_HEAD=0`, `OMLX_V41_HEAD_BF16_MIN_NQ=0`, `OMLX_V41_SPLITZIP12_HEAD=0`)
      on `DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` with ZERO MTP tensors loaded.
    - Captures BOTH exact per-layer post-layer hidden states (`L0..L{N-1}` via non-invasive
      forward hooks that accurately materialize deferred `hc_post_ffn` without altering math)
      AND exact zero-MTP full-vocab FP32 golden logits for `B=1 ctx=128 + step_0` (plus 30
      greedy tokens when `N == 40`) and `M=2048` prefill.
    - Re-confirms `W0-ORACLE v2` (`DEV-11`) directly against saved golden `.npy` files.
    - Executes in a clean child subprocess by default so macOS XNU reclaims 100% of MLX's
      wired RAM (`<= 290 GiB` peak) before Phase 2 loads Native Metal 4.1.

  Phase 2 (Native Metal 4.1 Option A Layer-by-Layer Parity + Batched + Per-Stage Profile):
    - Compares native Metal 4.1 Option A against `/tmp/v41_mlx_zero_mtp_ref.npz` across
      configurable layer checkpoints (`--probe-layers 1,2,3,4,8,14,20,40` clipped to `--max-layers`),
      reporting exact `RelL2`, `cosine_sim`, `argmax_match`, `top16_overlap`, `kl_div`, and
      `top1_logprob_diff` for BOTH `B=1 step_0` and `M=2048`.
    - On the full `--max-layers` load, verifies `B=1, 8, 32, 256` batched decode parity,
      `M=2048` prefill parity, and produces an additive per-stage `B=1` / `M=2048` latency
      breakdown (`lm_head_ms`, `disk_engram_ms`, `host_enqueue_ms`, marginal per-layer deltas,
      and full single-CB GPU/wall timings).

Usage (under vm_watchdog.py + exclusive GPU lock):
  python3 formal/silicon/vm_watchdog.py -- \\
    /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python \\
    formal/silicon/verify_40l_layer_parity_and_profile.py

Fast 2-layer smoke test:
  /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python \\
    formal/silicon/verify_40l_layer_parity_and_profile.py --max-layers 2

Reuse captured MLX reference:
  /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python \\
    formal/silicon/verify_40l_layer_parity_and_profile.py --skip-mlx-capture
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

MODEL_PATH = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
ORACLE_ROOT = Path("/Users/omlx/dsp41-dspine/omlx-085/.unbounded-pillars/probes/wave0_gates")
ORACLE_NPY = ORACLE_ROOT / "oracle_npy"
ORACLE_JSON = ORACLE_ROOT / "w0_oracle_and_b256_results.json"
DEFAULT_REF_NPZ = Path("/tmp/v41_mlx_zero_mtp_ref.npz")
DEFAULT_OUT_JSON = Path("/tmp/v41_layer_parity_and_profile.json")
DEFAULT_PROBE_LAYERS = (1, 2, 3, 4, 8, 14, 20, 40)

# Immutable golden 30-token sequences for explicit checkpoint-anchor reconciliation:
#   - BASELINE_LOCKED (OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored, §5)
#   - W0-ORACLE v2 (mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp, DEV-14)
BASELINE_LOCKED_GOLDEN_30 = [
    90012, 294, 5159, 15534, 14510, 9886, 13879, 305, 1951, 37819,
    12361, 5566, 10816, 24169, 295, 17090, 22927, 16, 8787, 223,
    21, 28, 23199, 223, 4287, 3499, 294, 12341, 505, 270,
]
W0_ORACLE_V2_GOLDEN_30 = [
    1320, 18, 63, 28231, 270, 90012, 294, 5159, 15534, 14510,
    9886, 13879, 305, 1951, 37819, 12361, 5566, 10816, 24169, 295,
    17090, 22927, 16, 8787, 223, 21, 28, 23199, 223, 4287,
]


def build_oracle_anchor_reconciliation(live_tokens: list[int] | None = None) -> dict[str, Any]:
    """Reconcile BASELINE_LOCKED (OpenUncensored) vs W0-ORACLE v2 (oQ4e-ngram-mtp) golden tokens."""
    w0_toks = list(W0_ORACLE_V2_GOLDEN_30)
    if ORACLE_JSON.is_file():
        try:
            oracle_obj = json.loads(ORACLE_JSON.read_text())
            loaded = oracle_obj.get("w0_oracle", {}).get("b1_ctx128", {}).get("golden_tokens_30")
            if isinstance(loaded, list) and len(loaded) == 30:
                w0_toks = [int(x) for x in loaded]
        except Exception:
            pass
    bl_toks = list(BASELINE_LOCKED_GOLDEN_30)
    shift = 5
    cont_matches = sum(1 for a, b in zip(w0_toks[shift:], bl_toks[: 30 - shift]) if a == b)
    exact_25 = (w0_toks[shift:] == bl_toks[: 30 - shift])
    rec: dict[str, Any] = {
        "baseline_locked_checkpoint": "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored",
        "w0_oracle_v2_checkpoint": "mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
        "baseline_locked_head": bl_toks[:10],
        "w0_oracle_v2_head": w0_toks[:10],
        "leading_shift_tokens": w0_toks[:shift],
        "token_shift": shift,
        "identical_continuation_len": cont_matches,
        "identical_25_token_continuation": exact_25,
        "explanation": (
            "W0-ORACLE v2 [1320, 18, 63, 28231, 270, 90012, 294, ...] and BASELINE_LOCKED "
            "[90012, 294, ...] share the EXACT same 25-token continuation shifted by 5 leading "
            "tokens solely due to the permanent v4 checkpoint anchor transition "
            "(OpenUncensored -> oQ4e-ngram-mtp, DEV-14)."
        ),
    }
    if live_tokens and len(live_tokens) >= 30:
        rec["live_vs_w0_oracle_v2_matches"] = sum(
            1 for a, b in zip(live_tokens[:30], w0_toks) if a == b
        )
    return rec


def log_oracle_anchor_reconciliation(rec: dict[str, Any]) -> None:
    log(
        "[Oracle Reconciliation] BASELINE_LOCKED (OpenUncensored) "
        f"{rec['baseline_locked_head'][:5]}... vs W0-ORACLE v2 (oQ4e-ngram-mtp) "
        f"{rec['w0_oracle_v2_head'][:7]}...: "
        f"identical_25tok_continuation={rec['identical_25_token_continuation']} "
        f"({rec['identical_continuation_len']}/25 exact match, shifted by +{rec['token_shift']} "
        f"leading tokens {rec['leading_shift_tokens']} due to OpenUncensored vs oQ4e-ngram-mtp anchor)."
    )


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_rss_gib() -> tuple[float, float]:
    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        cur_gib = float(out) / (1024.0 ** 2)
    except Exception:
        cur_gib = peak_gib
    return cur_gib, peak_gib


def build_diverse_prompts(tokenizer: Any, count: int, prompt_len: int = 128) -> list[list[int]]:
    """Exact deterministic prompt generator matching W0-ORACLE v2 (`run_w0_oracle_and_b256.py`)."""
    seeds = [
        "Explain the thermodynamics of black hole Hawking radiation and information paradox resolution via Page curves in quantum gravity.",
        "Write a lock-free multi-producer single-consumer ring buffer in C++23 with acquire-release memory ordering and cache-line padding.",
        "Analyze the fiscal and monetary policy transmission mechanisms during liquidity traps under zero lower bound interest rates.",
        "Describe the biochemistry of ATP synthase rotational catalysis across the inner mitochondrial membrane proton gradient.",
        "Compare the Metal 4.1 SIMD-group matrix instructions on Apple Silicon with NVIDIA Hopper WGMMA warp-group tensor pipelines.",
        "Discuss the historical evolution of maritime navigation from astrolabes and dead reckoning to marine chronometers and sextants.",
        "Derive the Kalman filter optimal gain matrix for linear Gaussian state-space systems with correlated measurement noise.",
        "Design a distributed Raft consensus log compaction algorithm with snapshot streaming and linearizable read-index optimization.",
        "Explain protein folding energy landscapes, Levinthal's paradox, and kinetic trapping in chaperonin-assisted folding pathways.",
        "Formulate the Navier-Stokes equations for compressible turbulent boundary layers and eddy-viscosity Reynolds-averaged closures.",
        "Explore Byzantine fault tolerance bounds in partially synchronous networks comparing PBFT, HotStuff, and Tendermint view changes.",
        "Outline compiler register allocation via Chaitin-Briggs graph coloring versus linear scan allocation for SSA intermediate forms.",
        "Summarize orbital mechanics Hohmann transfer delta-v calculations, bi-elliptic transfers, and Oberth effect periapsis burns.",
        "Explain cryptographic pairing-friendly elliptic curves, BLS12-381 Ate pairings, and zero-knowledge KZG polynomial commitments.",
        "Analyze acoustic impedance matching, standing-wave ratios, and Helmholtz resonator damping in architectural concert halls.",
        "Describe seismic P-wave and S-wave shadow zones and how mantle discontinuities reveal Earth's outer liquid iron-nickel core.",
    ]
    out: list[list[int]] = []
    for i in range(count):
        base = f"[Task #{i:03d} | Seed {(i * 2654435761) & 0xFFFF:04x}] " + seeds[i % len(seeds)]
        body = " ".join(
            f"{base} Section {k}: variant {(i * 31 + k * 17) % 997} analysis of {seeds[(i + k) % len(seeds)]}"
            for k in range(1, 10)
        )
        ids = tokenizer.encode(body, add_special_tokens=True)
        while len(ids) < prompt_len:
            ids = ids + ids[1:]
        out.append(ids[:prompt_len])
    return out


def _log_softmax_f64(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    shifted = x - m
    lse = m + float(np.log(np.sum(np.exp(shifted))))
    return x - lse


def compare_logits_forensic(got_f32: np.ndarray, ref_f32: np.ndarray) -> dict[str, Any]:
    """Compute exact forensic parity metrics (RelL2, cosine_sim, argmax, top16, KL, top1 logprob diff)."""
    g = np.asarray(got_f32, dtype=np.float64).reshape(-1)
    r = np.asarray(ref_f32, dtype=np.float64).reshape(-1)
    got_finite = bool(np.all(np.isfinite(g)))
    ref_finite = bool(np.all(np.isfinite(r)))
    top16_r = [int(x) for x in np.argsort(-r)[:16]]
    if not got_finite or not ref_finite:
        return {
            "got_finite": got_finite,
            "ref_finite": ref_finite,
            "rel_l2": float("inf"),
            "max_abs": float("inf"),
            "cosine_sim": 0.0,
            "got_argmax": -1,
            "ref_argmax": int(top16_r[0]),
            "argmax_match": False,
            "top16_overlap": 0,
            "kl_div_ref_to_got": float("inf"),
            "kl_div_got_to_ref": float("inf"),
            "top1_logprob_abs_diff": float("inf"),
            "top1_logprob_signed_diff": float("nan"),
            "ref_top1_top2_margin": float(r[top16_r[0]] - r[top16_r[1]]) if ref_finite else float("nan"),
        }
    diff = g - r
    rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(r), 1e-12))
    max_abs = float(np.max(np.abs(diff)))
    cos = float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-12))
    top16_g = [int(x) for x in np.argsort(-g)[:16]]
    overlap = len(set(top16_g) & set(top16_r))

    lp_r = _log_softmax_f64(r)
    lp_g = _log_softmax_f64(g)
    p_r = np.exp(lp_r)
    p_g = np.exp(lp_g)
    kl_r_g = float(np.sum(p_r * (lp_r - lp_g)))
    kl_g_r = float(np.sum(p_g * (lp_g - lp_r)))
    ref_top1 = top16_r[0]
    top1_lp_signed = float(lp_g[ref_top1] - lp_r[ref_top1])

    return {
        "got_finite": True,
        "ref_finite": True,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "cosine_sim": cos,
        "got_argmax": int(top16_g[0]),
        "ref_argmax": int(ref_top1),
        "argmax_match": bool(top16_g[0] == ref_top1),
        "top16_overlap": int(overlap),
        "kl_div_ref_to_got": max(0.0, kl_r_g),
        "kl_div_got_to_ref": max(0.0, kl_g_r),
        "top1_logprob_abs_diff": abs(top1_lp_signed),
        "top1_logprob_signed_diff": top1_lp_signed,
        "ref_top1_top2_margin": float(r[top16_r[0]] - r[top16_r[1]]),
        "got_top5_vals": [round(float(g[i]), 4) for i in top16_g[:5]],
        "ref_top5_vals": [round(float(r[i]), 4) for i in top16_r[:5]],
    }


def compare_vectors(got_f32: np.ndarray, ref_f32: np.ndarray) -> dict[str, Any]:
    g = np.asarray(got_f32, dtype=np.float64).reshape(-1)
    r = np.asarray(ref_f32, dtype=np.float64).reshape(-1)
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(r))):
        return {"got_finite": bool(np.all(np.isfinite(g))), "rel_l2": float("inf"), "cosine_sim": 0.0, "max_abs": float("inf")}
    diff = g - r
    return {
        "got_finite": True,
        "rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(r), 1e-12)),
        "max_abs": float(np.max(np.abs(diff))),
        "cosine_sim": float(np.dot(g, r) / max(np.linalg.norm(g) * np.linalg.norm(r), 1e-12)),
    }


def stats_ms(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "min_ms": round(float(np.min(a)), 3),
        "median_ms": round(float(np.median(a)), 3),
        "mean_ms": round(float(np.mean(a)), 3),
        "p90_ms": round(float(np.percentile(a, 90)), 3),
        "max_ms": round(float(np.max(a)), 3),
    }


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _extract_f32_output(res: dict[str, Any], rows: int) -> np.ndarray:
    if "output_array" in res:
        return np.asarray(res["output_array"], dtype=np.float32).reshape(rows, -1)
    return np.frombuffer(res["output_bytes"], dtype=np.float32).reshape(rows, -1)


# ---------------------------------------------------------------------------
# Phase 1: MLX FP32-Accumulated Zero-MTP Reference Capture (L0..L{N-1} + Logits)
# ---------------------------------------------------------------------------
def _load_mlx_partial_for_smoke(model_dir: Path, max_layers: int):
    """Fast partial-layer MLX FP32 reference loader (used when --max-layers < 40)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.deepseek_v41 import loading
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.model import Model as V41Model
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection
    from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding, TensorFile, decode_array

    raw = json.loads((model_dir / "config.json").read_text())
    mapping = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    format_spec = raw["omlx_deepseek_v41"]

    cfg_full = ModelConfig.from_dict(raw)
    cfg_sub = ModelConfig.from_dict(raw)
    cfg_sub.n_layers = int(max_layers)
    cfg_sub.vision_n_layers = 0
    cfg_sub.preserve_mtp = False
    cfg_sub.compress_ratios = list(cfg_full.compress_ratios[:max_layers])
    cfg_sub.kv_source_layers = [x for x in cfg_full.kv_source_layers if x < max_layers]
    cfg_sub.index_source_layers = [x for x in cfg_full.index_source_layers if x < max_layers]
    cfg_sub.engram_layer_ids = [x for x in cfg_full.engram_layer_ids if x < max_layers]
    cfg_sub.engram_num_embeddings = [
        cfg_full.engram_num_embeddings[i]
        for i, lid in enumerate(cfg_full.engram_layer_ids)
        if lid < max_layers
    ]
    if cfg_sub.candidate_source_layer >= max_layers:
        cfg_sub.candidate_source_layer = -1

    model = V41Model(cfg_sub)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
    if cfg_sub.engram_layer_ids:
        model.language_model.set_tokenizer(tokenizer)

    engram_keys: set[str] = set()
    initial_params = {name for name, _ in tree_flatten(model.parameters())}
    for module, spec in format_spec.get("engram_tables", {}).items():
        for k_field in ("weight_key", "scale_key", "bias_key"):
            key = spec.get(k_field)
            if key is not None:
                engram_keys.add(key)
        if f"{module}.weight" in initial_params:
            loading.set_module(
                model,
                module,
                DiskEngramEmbedding(
                    model_dir / spec["weight_file"],
                    spec["weight_key"],
                    spec.get("scale_key"),
                    model_dir / spec["scale_file"] if spec.get("scale_file") else None,
                    bias_key=spec.get("bias_key"),
                    bits=spec.get("bits"),
                    group_size=spec.get("group_size", 32),
                ),
            )

    expected_shapes = {name: value.shape for name, value in tree_flatten(model.parameters())}
    held = set(expected_shapes.keys())
    siblings = ("scales", "biases", "rscale", "oqh_signs")

    def _in_scope(key: str) -> bool:
        if key in engram_keys or key.startswith("language_model.mtp."):
            return False
        if key in held:
            return True
        mod, _, leaf = key.rpartition(".")
        return leaf in siblings and f"{mod}.weight" in held

    shards_to_keys: dict[str, list[str]] = {}
    for key, shard in mapping.items():
        if _in_scope(key):
            shards_to_keys.setdefault(shard, []).append(key)

    quantized_specs = format_spec.get("quantized_modules", {})
    seen: set[str] = set()
    for shard, keys in shards_to_keys.items():
        reader = TensorFile(model_dir / shard)
        try:
            values = {k: decode_array(*reader.read(k)) for k in keys}
        finally:
            reader.close()
        for name, spec in quantized_specs.items():
            if f"{name}.weight" in values:
                loading.set_module(
                    model,
                    name,
                    QuantizedProjection(
                        values[f"{name}.weight"],
                        values[f"{name}.scales"],
                        biases=values.get(f"{name}.biases"),
                        **spec,
                    ),
                )
        model.load_weights(list(values.items()), strict=False)
        mx.eval(values)
        seen.update(values.keys())

    expected_after = {name for name, _ in tree_flatten(model.parameters())}
    missing = sorted(expected_after - seen)
    assert not missing, f"Incomplete {max_layers}L MLX reference load; missing={missing[:8]}"
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer


def run_phase1_mlx_capture(
    *,
    model_path: Path,
    ref_npz: Path,
    max_layers: int,
    probe_layers: list[int],
    m_prefill: int = 2048,
) -> dict[str, Any]:
    """Capture MLX FP32-accumulated zero-MTP per-layer hidden states (L0..L{N-1}) & golden logits."""
    os.environ["MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"] = "1000"
    os.environ["OMLX_V41_SHORTLIST_HEAD"] = "0"
    os.environ["OMLX_V41_HEAD_BF16_MIN_NQ"] = "0"
    os.environ["OMLX_V41_SPLITZIP12_HEAD"] = "0"
    os.environ["OMLX_V41_NATIVE_METAL41"] = "0"

    import mlx.core as mx
    from mlx.utils import tree_flatten

    from omlx.patches.deepseek_v41 import decode_fused
    from omlx.patches.deepseek_v41 import head as dsv_head
    from omlx.patches.deepseek_v41 import language as dsv_lang
    from omlx.patches.deepseek_v41.loading import load

    assert dsv_head.shortlist_head_mode() == "off", f"shortlist must be off, got {dsv_head.shortlist_head_mode()}"
    assert dsv_head._bf16_matmul_min_nq() == 0, f"_bf16_matmul_min_nq must be 0, got {dsv_head._bf16_matmul_min_nq()}"

    dev_info = mx.device_info()
    mx.set_wired_limit(int(dev_info["max_recommended_working_set_size"]))

    cur0, peak0 = get_rss_gib()
    log(
        f"[Phase 1 / MLX Zero-MTP Capture] Loading {max_layers}L FP32 reference from {model_path} "
        f"| RSS cur={cur0:.2f} peak={peak0:.2f} GiB"
    )
    t0 = time.perf_counter()
    model = None
    try:
        if max_layers >= 40:
            model, processor = load(
                str(model_path),
                engram_ssd_offload=True,
                preserve_mtp=False,
                ced_prefill=False,
                a8_prefill=False,
                native_metal41_only=False,
            )
            tokenizer = processor.tokenizer
        else:
            model, tokenizer = _load_mlx_partial_for_smoke(model_path, max_layers=max_layers)

        lm = model.language_model
        # Ensure ZERO native Metal 4.1 execution and ZERO SplitZip-12b head during MLX reference capture.
        attached_eng = getattr(model, "_metal41_engine", None)
        lm.set_native_metal41_engine(None)
        if attached_eng is not None:
            attached_eng.close()
            setattr(model, "_metal41_engine", None)
        lm._splitzip12_head = None

        mtp_params = [k for k, _ in tree_flatten(model.parameters()) if ".mtp." in k or k.startswith("mtp.")]
        assert not mtp_params, f"DEV-11 VIOLATION: zero-MTP MLX capture loaded MTP params: {mtp_params[:5]}"
        assert lm._config.preserve_mtp is False, "preserve_mtp must be False!"

        load_s = time.perf_counter() - t0
        cur1, peak1 = get_rss_gib()
        log(
            f"[Phase 1] MLX {max_layers}L Zero-MTP LOADED in {load_s:.2f}s | mtp_params=0 | "
            f"mlx_active={mx.get_active_memory()/1024**3:.2f} GiB | RSS cur={cur1:.2f} peak={peak1:.2f} GiB"
        )

        n_layers = len(lm.layers)
        assert n_layers == max_layers
        layer_id_by_obj = {id(layer): idx for idx, layer in enumerate(lm.layers)}
        head_w_f32_ready = lm.head.weight

        # Non-invasive per-layer hook collector (captures completed post-layer h, pre, and norm(hc_pre(h, pre)))
        capture_state: dict[str, Any] = {
            "active": False,
            "h_last": {},
            "pre_last": {},
            "x_norm": {},
        }

        def _record_layer_output(layer_idx: int, h_done: mx.array, pre_done: mx.array) -> None:
            h_tok = h_done[:, -1:, :, :]
            p_tok = pre_done[:, -1:, :]
            x_tok = lm.norm(dsv_lang.hc_pre(h_tok, p_tok))
            mx.eval(h_tok, p_tok, x_tok)
            capture_state["h_last"][layer_idx] = np.asarray(h_tok[0, 0].astype(mx.float32)).copy()
            capture_state["pre_last"][layer_idx] = np.asarray(p_tok[0, 0].astype(mx.float32)).copy()
            capture_state["x_norm"][layer_idx] = np.asarray(x_tok[0, 0].astype(mx.float32)).copy()

        orig_block_call = dsv_lang.Block.__call__
        orig_decode_block = decode_fused.decode_block

        def _hooked_block_call(self, *args, **kwargs):
            out = orig_block_call(self, *args, **kwargs)
            if capture_state["active"]:
                lid = layer_id_by_obj.get(id(self))
                if lid is not None:
                    if isinstance(out, tuple) and len(out) == 3:
                        h_cur, pre_cur, prev_hc = out
                        h_done = dsv_lang.hc_post(prev_hc[0], h_cur, prev_hc[1], prev_hc[2])
                        _record_layer_output(lid, h_done, pre_cur)
                    else:
                        h_cur, pre_cur = out
                        _record_layer_output(lid, h_cur, pre_cur)
            return out

        def _hooked_decode_block(blk, *args, **kwargs):
            out = orig_decode_block(blk, *args, **kwargs)
            if capture_state["active"]:
                lid = layer_id_by_obj.get(id(blk))
                if lid is not None:
                    if isinstance(out, tuple) and len(out) == 3:
                        h_cur, pre_cur, prev_hc = out
                        # decode_fused deferred tuple is (f, fo, fc) which at B=1 may be 1D/2D squeezed!
                        b_n, _, hc_m, d_m = h_cur.shape
                        h_done = dsv_lang.hc_post(
                            prev_hc[0].reshape(b_n, 1, d_m),
                            h_cur,
                            prev_hc[1].reshape(b_n, 1, hc_m),
                            prev_hc[2].reshape(b_n, 1, hc_m, hc_m),
                        )
                        _record_layer_output(lid, h_done, pre_cur)
                    else:
                        h_cur, pre_cur = out
                        _record_layer_output(lid, h_cur, pre_cur)
            return out

        def _project_probe_logits(x_norm_map: dict[int, np.ndarray], tag: str) -> dict[str, np.ndarray]:
            out_dict: dict[str, np.ndarray] = {}
            for k in probe_layers:
                if 1 <= k <= n_layers and (k - 1) in x_norm_map:
                    x_mx = mx.array(x_norm_map[k - 1], dtype=mx.bfloat16)[None, None, :]
                    lg = dsv_lang.project_logits(x_mx, head_w_f32_ready)
                    mx.eval(lg)
                    out_dict[f"{tag}_logits_L{k}"] = np.asarray(lg[0, 0].astype(mx.float32)).copy()
            return out_dict

        dsv_lang.Block.__call__ = _hooked_block_call
        decode_fused.decode_block = _hooked_decode_block
        try:
            # 1. B=1 ctx=128 Prefill + step_0 (capturing L0..L{N-1} on step_0!)
            log("[Phase 1] Running MLX B=1 ctx=128 prefill + step_0 per-layer capture...")
            prompt_128 = build_diverse_prompts(tokenizer, 1, 128)[0]
            cache_128 = lm.make_cache()
            capture_state["active"] = False
            out_pf128 = lm(mx.array([prompt_128], dtype=mx.int32), cache=cache_128, last_token_only=True)
            mx.eval(out_pf128)
            b1_pf128_last = np.asarray(out_pf128[0, -1].astype(mx.float32)).copy()
            first_dec_tok = int(np.argmax(b1_pf128_last))

            # Capture L0..L{N-1} on step_0!
            capture_state["h_last"] = {}
            capture_state["pre_last"] = {}
            capture_state["x_norm"] = {}
            capture_state["active"] = True
            out_s0 = lm(mx.array([[first_dec_tok]], dtype=mx.int32), cache=cache_128)
            mx.eval(out_s0)
            capture_state["active"] = False
            b1_step0_logits = np.asarray(out_s0[0, -1].astype(mx.float32)).copy()
            assert len(capture_state["x_norm"]) == n_layers, (
                f"Expected {n_layers} captured layers on B=1 step_0, got {len(capture_state['x_norm'])}"
            )
            b1_h_arr = np.stack([capture_state["h_last"][i] for i in range(n_layers)], axis=0)
            b1_pre_arr = np.stack([capture_state["pre_last"][i] for i in range(n_layers)], axis=0)
            b1_xnorm_arr = np.stack([capture_state["x_norm"][i] for i in range(n_layers)], axis=0)
            b1_probe_logits = _project_probe_logits(capture_state["x_norm"], "b1_step0")

            # Continue greedy rollout to 30 steps for DEV-11 W0-ORACLE v2 re-confirmation when 40L
            b1_golden_tokens = [int(np.argmax(b1_step0_logits))]
            b1_step10_logits = np.zeros((0,), dtype=np.float32)
            b1_step29_logits = np.zeros((0,), dtype=np.float32)
            if max_layers >= 40:
                nt = b1_golden_tokens[0]
                for step in range(1, 30):
                    o_st = lm(mx.array([[nt]], dtype=mx.int32), cache=cache_128)
                    mx.eval(o_st)
                    row = np.asarray(o_st[0, -1].astype(mx.float32)).copy()
                    if step == 10:
                        b1_step10_logits = row
                    elif step == 29:
                        b1_step29_logits = row
                    nt = int(np.argmax(row))
                    b1_golden_tokens.append(nt)
            del cache_128
            gc.collect()
            mx.clear_cache()

            # 2. M=2048 Prefill (capturing L0..L{N-1} on last token!)
            log(f"[Phase 1] Running MLX M={m_prefill} prefill per-layer capture...")
            prompt_2k = build_diverse_prompts(tokenizer, 1, m_prefill)[0]
            c2k = lm.make_cache()
            capture_state["h_last"] = {}
            capture_state["pre_last"] = {}
            capture_state["x_norm"] = {}
            capture_state["active"] = True
            out_2k = lm(mx.array([prompt_2k], dtype=mx.int32), cache=c2k, last_token_only=True)
            mx.eval(out_2k)
            capture_state["active"] = False
            m2k_last_logits = np.asarray(out_2k[0, -1].astype(mx.float32)).copy()
            assert len(capture_state["x_norm"]) == n_layers, (
                f"Expected {n_layers} captured layers on M={m_prefill}, got {len(capture_state['x_norm'])}"
            )
            m2k_h_arr = np.stack([capture_state["h_last"][i] for i in range(n_layers)], axis=0)
            m2k_pre_arr = np.stack([capture_state["pre_last"][i] for i in range(n_layers)], axis=0)
            m2k_xnorm_arr = np.stack([capture_state["x_norm"][i] for i in range(n_layers)], axis=0)
            m2k_probe_logits = _project_probe_logits(capture_state["x_norm"], "m2048_last")
            del c2k
            gc.collect()
            mx.clear_cache()
        finally:
            dsv_lang.Block.__call__ = orig_block_call
            decode_fused.decode_block = orig_decode_block

        # Verify zero-MTP MLX golden logits against saved W0-ORACLE v2 (DEV-11) when 40L
        w0_reconfirm: dict[str, Any] = {}
        if max_layers >= 40 and ORACLE_NPY.is_dir() and ORACLE_JSON.is_file():
            oracle = json.loads(ORACLE_JSON.read_text())
            for label, arr, fname in (
                ("b1_step0", b1_step0_logits, "w0_oracle_b1_step0.npy"),
                ("b1_step10", b1_step10_logits, "w0_oracle_b1_step10.npy"),
                ("b1_step29", b1_step29_logits, "w0_oracle_b1_step29.npy"),
                ("m2048_last", m2k_last_logits, "w0_oracle_m2048_last.npy"),
            ):
                p_npy = ORACLE_NPY / fname
                if p_npy.is_file() and arr.size > 0:
                    w0_reconfirm[label] = compare_logits_forensic(arr, np.load(p_npy))
            ref_toks = oracle["w0_oracle"]["b1_ctx128"]["golden_tokens_30"]
            w0_reconfirm["golden_tokens_30_match"] = sum(
                1 for a, b in zip(b1_golden_tokens, ref_toks) if a == b
            )
            log(
                f"[Phase 1 / DEV-11 W0-ORACLE v2 Re-Confirm] "
                f"30-tok match={w0_reconfirm['golden_tokens_30_match']}/30 | "
                f"step0 RelL2={w0_reconfirm.get('b1_step0', {}).get('rel_l2', -1):.3e} | "
                f"m2048 RelL2={w0_reconfirm.get('m2048_last', {}).get('rel_l2', -1):.3e}"
            )
        anchor_rec = build_oracle_anchor_reconciliation(b1_golden_tokens if len(b1_golden_tokens) >= 30 else None)
        log_oracle_anchor_reconciliation(anchor_rec)

        meta_json = json.dumps(
            {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "model_path": str(model_path),
                "max_layers": n_layers,
                "m_prefill": m_prefill,
                "probe_layers": [k for k in probe_layers if 1 <= k <= n_layers],
                "first_dec_tok": first_dec_tok,
                "b1_golden_tokens": b1_golden_tokens,
                "mlx_load_s": round(load_s, 3),
                "mlx_peak_rss_gib": round(get_rss_gib()[1], 3),
                "mtp_params_loaded": 0,
                "w0_oracle_v2_reconfirm": w0_reconfirm,
                "oracle_anchor_reconciliation": anchor_rec,
            }
        )
        payload: dict[str, Any] = {
            "meta_json": np.array(meta_json),
            "prompt_128": np.asarray(prompt_128, dtype=np.int32),
            "prompt_2048": np.asarray(prompt_2k, dtype=np.int32),
            "b1_pf128_last_logits": b1_pf128_last,
            "b1_step0_logits": b1_step0_logits,
            "b1_step10_logits": b1_step10_logits,
            "b1_step29_logits": b1_step29_logits,
            "b1_step0_h": b1_h_arr,
            "b1_step0_pre": b1_pre_arr,
            "b1_step0_x_norm": b1_xnorm_arr,
            "m2048_last_logits": m2k_last_logits,
            "m2048_last_h": m2k_h_arr,
            "m2048_last_pre": m2k_pre_arr,
            "m2048_last_x_norm": m2k_xnorm_arr,
        }
        payload.update(b1_probe_logits)
        payload.update(m2k_probe_logits)
        ref_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ref_npz, **payload)
        sha = hashlib.sha256(ref_npz.read_bytes()).hexdigest()
        log(
            f"[Phase 1] Saved MLX zero-MTP reference ({n_layers}L) -> {ref_npz} "
            f"({ref_npz.stat().st_size / 1024**2:.2f} MiB, sha256={sha[:16]}...)"
        )
        return json.loads(meta_json)
    finally:
        if model is not None:
            model.close()
            del model
        mx.set_wired_limit(0)
        mx.clear_cache()
        gc.collect()


# ---------------------------------------------------------------------------
# Phase 2: Native Metal 4.1 Option A Per-Layer Parity + Batched + Stage Profile
# ---------------------------------------------------------------------------
def _build_full_hasher(model_path: Path):
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.engram import NgramHash, build_compressed_token_map

    raw = json.loads((model_path / "config.json").read_text())
    cfg_full = ModelConfig.from_dict(raw)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    if cfg_full.engram_layer_ids:
        token_map, _ = build_compressed_token_map(tokenizer)
        hasher = NgramHash(cfg_full, token_map)
    else:
        hasher = None
    return tokenizer, hasher


def _run_native_depth_probe(
    *,
    model_path: Path,
    n_layers: int,
    hasher: Any,
    prompt_128: list[int],
    first_dec_tok: int,
    prompt_2k: list[int],
    ref_b1_logits: np.ndarray | None,
    ref_2k_logits: np.ndarray | None,
    run_full_suite: bool,
    batches: list[int],
    ref_pf128_logits: np.ndarray | None = None,
    b1_golden_tokens_ref: list[int] | None = None,
    ref_b1_step10: np.ndarray | None = None,
    ref_b1_step29: np.ndarray | None = None,
) -> dict[str, Any]:
    import mlx.core as mx

    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    entry: dict[str, Any] = {"max_layers": n_layers}
    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        t_ld0 = time.perf_counter()
        load_res = eng.load_checkpoint_option_a(
            model_path,
            promote_engram_to_ram=False,
            max_layers=n_layers,
            n_kv_pages_cap=65536 if run_full_suite else 1024,
        )
        load_s = time.perf_counter() - t_ld0
        if hasher is not None:
            assert eng.set_engram_hash_tables_from_hasher(hasher) is True
        res_stats = eng.residency_stats()
        entry["load_s"] = round(load_s, 3)
        entry["layers_loaded"] = int(load_res["layers_loaded"])
        entry["mtp_tensors_skipped"] = int(load_res["mtp_tensors_skipped"])
        entry["active_sets_on_queue"] = int(res_stats.get("active_sets_on_queue", 0))
        entry["resident_gib"] = round(res_stats.get("total_allocated_bytes", 0) / (1024.0 ** 3), 3)

        # 1. B=1 ctx=128 Prefill + step_0 Parity & Stage Timing (skip_logits=False vs True -> exact lm_head_ms!)
        sl = eng.allocate_slot()
        try:
            out_pf128 = eng.forward_multiseq_prefill(
                np.asarray(prompt_128, dtype=np.int32),
                {
                    "num_seqs": 1,
                    "total_tokens": len(prompt_128),
                    "seq_lens": [len(prompt_128)],
                    "seq_start_pos": [0],
                    "slot_ids": [sl],
                    "emit_logit_mask": [1],
                },
                skip_logits=False,
                last_token_only=True,
            )
            if ref_pf128_logits is not None and ref_pf128_logits.size > 0:
                got_pf128 = np.asarray(out_pf128[0].astype(mx.float32))
                entry["b1_pf128_parity"] = compare_logits_forensic(got_pf128, ref_pf128_logits)
            t0 = time.perf_counter()
            r_s0 = dict(
                eng._integrated.forward_step(
                    input_ids=[first_dec_tok],
                    is_prefill=False,
                    skip_logits=False,
                    last_token_only=True,
                    active_slots=[sl],
                )
            )
            dt_s0 = (time.perf_counter() - t0) * 1000.0
            assert r_s0.get("ok"), f"L{n_layers} B=1 step_0 failed: {r_s0.get('error')}"
            got_s0 = _extract_f32_output(r_s0, 1)[0]
            entry["b1_step0_timing"] = {
                "wall_ms": round(dt_s0, 3),
                "gpu_ms": round(float(r_s0.get("gpu_ms", 0.0)), 3),
                "disk_engram_ms": round(float(r_s0.get("disk_engram_ms", 0.0)), 4),
                "host_overhead_ms": round(max(0.0, dt_s0 - float(r_s0.get("gpu_ms", 0.0))), 3),
                "dispatches": int(r_s0.get("single_cb_dispatches", 0)),
            }
            if ref_b1_logits is not None:
                entry["b1_step0_parity"] = compare_logits_forensic(got_s0, ref_b1_logits)

            # Warm B=1 steady timing (5 full + 5 skip_logits=True to isolate exact lm_head_ms!)
            nt = int(np.argmax(got_s0))
            got_30 = [nt]
            b1_full_w, b1_full_g, b1_full_e = [], [], []
            b1_step10_cmp = None
            b1_step29_cmp = None
            n_roll = 30 if (run_full_suite and b1_golden_tokens_ref and len(b1_golden_tokens_ref) == 30) else 8
            for step in range(1, n_roll):
                ts = time.perf_counter()
                rs = dict(
                    eng._integrated.forward_step(
                        input_ids=[nt],
                        is_prefill=False,
                        skip_logits=False,
                        last_token_only=True,
                        active_slots=[sl],
                    )
                )
                assert rs.get("ok"), f"L{n_layers} B=1 step_{step} failed: {rs.get('error')}"
                w_ms = (time.perf_counter() - ts) * 1000.0
                if step >= 3:
                    b1_full_w.append(w_ms)
                    b1_full_g.append(float(rs.get("gpu_ms", 0.0)))
                    b1_full_e.append(float(rs.get("disk_engram_ms", 0.0)))
                row = _extract_f32_output(rs, 1)[0]
                if step == 10 and ref_b1_step10 is not None and ref_b1_step10.size > 0:
                    b1_step10_cmp = compare_logits_forensic(row, ref_b1_step10)
                if step == 29 and ref_b1_step29 is not None and ref_b1_step29.size > 0:
                    b1_step29_cmp = compare_logits_forensic(row, ref_b1_step29)
                nt = int(np.argmax(row))
                got_30.append(nt)

            b1_noh_w, b1_noh_g = [], []
            for _ in range(5):
                ts = time.perf_counter()
                rs = dict(
                    eng._integrated.forward_step(
                        input_ids=[nt],
                        is_prefill=False,
                        skip_logits=True,
                        last_token_only=True,
                        active_slots=[sl],
                    )
                )
                assert rs.get("ok"), f"L{n_layers} B=1 skip_logits failed: {rs.get('error')}"
                b1_noh_w.append((time.perf_counter() - ts) * 1000.0)
                b1_noh_g.append(float(rs.get("gpu_ms", 0.0)))

            full_g_med = stats_ms(b1_full_g)["median_ms"]
            noh_g_med = stats_ms(b1_noh_g)["median_ms"]
            full_w_med = stats_ms(b1_full_w)["median_ms"]
            eng_med = stats_ms(b1_full_e)["median_ms"]
            entry["b1_profile"] = {
                "wall_ms": stats_ms(b1_full_w),
                "gpu_ms": stats_ms(b1_full_g),
                "skip_logits_gpu_ms": stats_ms(b1_noh_g),
                "disk_engram_ms": stats_ms(b1_full_e),
                "isolated_lm_head_gpu_ms": round(max(0.0, full_g_med - noh_g_med), 3),
                "host_enqueue_ms": round(max(0.0, full_w_med - full_g_med), 3),
                "backbone_gpu_excl_head_and_engram_ms": round(max(0.0, noh_g_med - eng_med), 3),
            }
            if run_full_suite and b1_golden_tokens_ref and len(b1_golden_tokens_ref) == 30:
                entry["b1_30step_token_matches"] = sum(
                    1 for a, b in zip(got_30[:30], b1_golden_tokens_ref) if a == b
                )
                if b1_step10_cmp is not None:
                    entry["b1_step10_parity"] = b1_step10_cmp
                if b1_step29_cmp is not None:
                    entry["b1_step29_parity"] = b1_step29_cmp
        finally:
            eng.free_slot(sl)

        # 2. M=2048 Prefill Parity & Stage Timing (skip_logits=False vs True -> exact prefill lm_head_ms!)
        sl2 = eng.allocate_slot()
        try:
            t20 = time.perf_counter()
            out_2k = eng.forward_multiseq_prefill(
                np.asarray(prompt_2k, dtype=np.int32),
                {
                    "num_seqs": 1,
                    "total_tokens": len(prompt_2k),
                    "seq_lens": [len(prompt_2k)],
                    "seq_start_pos": [0],
                    "slot_ids": [sl2],
                    "emit_logit_mask": [1],
                },
                skip_logits=False,
                last_token_only=True,
            )
            dt_2k = (time.perf_counter() - t20) * 1000.0
            tel_2k = dict(eng._last_forward_telemetry)
            got_2k = np.asarray(out_2k[0].astype(mx.float32))
            if ref_2k_logits is not None:
                entry["m2048_parity"] = compare_logits_forensic(got_2k, ref_2k_logits)

            # Warm M=2048 with logits + without logits (skip_logits=True)
            eng.reset_slot(sl2)
            t2w = time.perf_counter()
            _ = eng.forward_multiseq_prefill(
                np.asarray(prompt_2k, dtype=np.int32),
                {
                    "num_seqs": 1,
                    "total_tokens": len(prompt_2k),
                    "seq_lens": [len(prompt_2k)],
                    "seq_start_pos": [0],
                    "slot_ids": [sl2],
                    "emit_logit_mask": [1],
                },
                skip_logits=False,
                last_token_only=True,
            )
            dt_2k_w = (time.perf_counter() - t2w) * 1000.0
            tel_2k_w = dict(eng._last_forward_telemetry)

            eng.reset_slot(sl2)
            t2n = time.perf_counter()
            _ = eng.forward_multiseq_prefill(
                np.asarray(prompt_2k, dtype=np.int32),
                {
                    "num_seqs": 1,
                    "total_tokens": len(prompt_2k),
                    "seq_lens": [len(prompt_2k)],
                    "seq_start_pos": [0],
                    "slot_ids": [sl2],
                    "emit_logit_mask": [0],
                },
                skip_logits=True,
                last_token_only=True,
            )
            dt_2k_noh = (time.perf_counter() - t2n) * 1000.0
            tel_2k_noh = dict(eng._last_forward_telemetry)

            g_warm = float(tel_2k_w.get("gpu_ms", 0.0))
            g_noh = float(tel_2k_noh.get("gpu_ms", 0.0))
            e_warm = float(tel_2k_w.get("disk_engram_ms", 0.0))
            entry["m2048_profile"] = {
                "cold_wall_ms": round(dt_2k, 3),
                "cold_gpu_ms": round(float(tel_2k.get("gpu_ms", 0.0)), 3),
                "cold_disk_engram_ms": round(float(tel_2k.get("disk_engram_ms", 0.0)), 3),
                "warm_wall_ms": round(dt_2k_w, 3),
                "warm_gpu_ms": round(g_warm, 3),
                "warm_disk_engram_ms": round(e_warm, 3),
                "skip_logits_wall_ms": round(dt_2k_noh, 3),
                "skip_logits_gpu_ms": round(g_noh, 3),
                "isolated_lm_head_gpu_ms": round(max(0.0, g_warm - g_noh), 3),
                "host_enqueue_ms": round(max(0.0, dt_2k_w - g_warm), 3),
                "backbone_gpu_excl_head_and_engram_ms": round(max(0.0, g_noh - e_warm), 3),
                "dispatches": int(tel_2k_w.get("single_cb_dispatches", 0)),
            }
        finally:
            eng.free_slot(sl2)

        # 3. Full-suite batched decode B=1, 8, 32, 256 parity vs MLX B=1 step_0 reference
        if run_full_suite and ref_b1_logits is not None:
            batched_cmp: dict[str, Any] = {}
            for B in batches:
                if B <= 1:
                    continue
                slots: list[int] = []
                try:
                    for _ in range(B):
                        slots.append(eng.allocate_slot())
                    chunk_seqs = min(B, 32)
                    for s0 in range(0, B, chunk_seqs):
                        s1 = min(s0 + chunk_seqs, B)
                        nb = s1 - s0
                        ids_flat = np.tile(np.asarray(prompt_128, dtype=np.int32), nb)
                        eng.forward_multiseq_prefill(
                            ids_flat,
                            {
                                "num_seqs": nb,
                                "seq_lens": [len(prompt_128)] * nb,
                                "seq_start_pos": [0] * nb,
                                "slot_ids": slots[s0:s1],
                                "emit_logit_mask": [0] * nb,
                            },
                            skip_logits=True,
                            last_token_only=True,
                        )
                    ts = time.perf_counter()
                    rb = dict(
                        eng._integrated.forward_step(
                            input_ids=[first_dec_tok] * B,
                            is_prefill=False,
                            skip_logits=False,
                            last_token_only=True,
                            active_slots=slots,
                        )
                    )
                    dt_b = (time.perf_counter() - ts) * 1000.0
                    assert rb.get("ok"), f"B={B} decode failed: {rb.get('error')}"
                    arr_b = _extract_f32_output(rb, B)
                    row_spread = float(np.max(np.abs(arr_b - arr_b[0:1])))
                    c0 = compare_logits_forensic(arr_b[0], ref_b1_logits)
                    c_last = compare_logits_forensic(arr_b[-1], ref_b1_logits)
                    batched_cmp[f"B{B}"] = {
                        "wall_ms": round(dt_b, 3),
                        "gpu_ms": round(float(rb.get("gpu_ms", 0.0)), 3),
                        "disk_engram_ms": round(float(rb.get("disk_engram_ms", 0.0)), 3),
                        "cross_row_max_abs_spread": row_spread,
                        "row0_parity": c0,
                        "row_last_parity": c_last,
                    }
                    log(
                        f"  [L{n_layers} B={B:3d}] wall={dt_b:.2f}ms gpu={rb.get('gpu_ms', 0):.2f}ms | "
                        f"RelL2={c0['rel_l2']:.5f} cos={c0['cosine_sim']:.6f} argmax_match={c0['argmax_match']} "
                        f"top16={c0['top16_overlap']}/16 kl={c0['kl_div_ref_to_got']:.4e} spread={row_spread:.2e}"
                    )
                finally:
                    for sl_b in slots:
                        eng.free_slot(sl_b)
            entry["batched_decode_parity"] = batched_cmp

    mx.set_wired_limit(0)
    mx.clear_cache()
    gc.collect()
    return entry


def _compute_marginal_stage_breakdown(layer_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Derive marginal per-layer-type latency attribution from cumulative depth probes."""
    depths = sorted(int(k[1:]) for k in layer_results if k.startswith("L") and k[1:].isdigit())
    deltas: list[dict[str, Any]] = []
    for i in range(1, len(depths)):
        d_prev, d_cur = depths[i - 1], depths[i]
        r_prev = layer_results[f"L{d_prev}"]
        r_cur = layer_results[f"L{d_cur}"]
        dl = d_cur - d_prev
        b1_prev = float(r_prev["b1_profile"]["skip_logits_gpu_ms"]["median_ms"])
        b1_cur = float(r_cur["b1_profile"]["skip_logits_gpu_ms"]["median_ms"])
        m2_prev = float(r_prev["m2048_profile"]["skip_logits_gpu_ms"])
        m2_cur = float(r_cur["m2048_profile"]["skip_logits_gpu_ms"])
        deltas.append(
            {
                "span": f"L{d_prev}->L{d_cur}",
                "delta_layers": dl,
                "b1_delta_gpu_ms": round(b1_cur - b1_prev, 3),
                "b1_per_layer_gpu_ms": round((b1_cur - b1_prev) / dl, 4),
                "m2048_delta_gpu_ms": round(m2_cur - m2_prev, 3),
                "m2048_per_layer_gpu_ms": round((m2_cur - m2_prev) / dl, 3),
            }
        )
    return {"cumulative_depths": depths, "marginal_span_deltas": deltas}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Forensic 40L Layer-by-Layer Parity & Per-Stage Latency Profiler"
    )
    ap.add_argument("--model-path", type=Path, default=MODEL_PATH)
    ap.add_argument("--ref-npz", type=Path, default=DEFAULT_REF_NPZ)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--max-layers", type=int, default=40, help="Maximum layers to capture & verify (e.g. 2 for fast smoke)")
    ap.add_argument(
        "--probe-layers",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PROBE_LAYERS),
        help="Comma-separated layer counts to verify natively against MLX reference",
    )
    ap.add_argument("--batches", type=str, default="1,8,32,256", help="Batch sizes for full-depth decode parity")
    ap.add_argument("--m-prefill", type=int, default=2048, help="Prefill sequence length for capture & comparison")
    ap.add_argument("--skip-mlx-capture", action="store_true", help="Reuse existing --ref-npz without running MLX")
    ap.add_argument("--only-mlx-capture", action="store_true", help="Run only Phase 1 MLX capture and exit")
    ap.add_argument("--skip-layer-sweep", action="store_true", help="Verify only full --max-layers (skip intermediate depths)")
    ap.add_argument(
        "--in-process",
        action="store_true",
        help="Run Phase 1 in-process instead of child subprocess (default spawns child so XNU frees 100%% of MLX RAM)",
    )
    ap.add_argument(
        "--allow-intermediate-argmax-diff",
        action="store_true",
        help=(
            "Explicitly allow argmax_match=False on intermediate probe layers (L1..L20, i.e. depth < max_layers) "
            "where lm_head projects un-converged mid-network hidden states. Full-model L40 / L{max_layers} "
            "ALWAYS returns exit code 1 on any got_finite=False or argmax_match=False."
        ),
    )
    args = ap.parse_args()

    max_layers = max(1, min(40, int(args.max_layers)))
    probe_layers = sorted({k for k in _parse_int_csv(args.probe_layers) if 1 <= k <= max_layers} | {max_layers})
    batches = _parse_int_csv(args.batches)

    # Phase 1: MLX FP32 zero-MTP reference capture
    if not args.skip_mlx_capture:
        if args.only_mlx_capture or args.in_process:
            p1_meta = run_phase1_mlx_capture(
                model_path=args.model_path,
                ref_npz=args.ref_npz,
                max_layers=max_layers,
                probe_layers=probe_layers,
                m_prefill=int(args.m_prefill),
            )
            if args.only_mlx_capture:
                print(json.dumps(p1_meta, indent=2))
                return 0
        else:
            log("[Orchestrator] Spawning clean Phase 1 child subprocess for MLX capture (ensures <=290 GiB peak RAM)...")
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--model-path",
                str(args.model_path),
                "--ref-npz",
                str(args.ref_npz),
                "--max-layers",
                str(max_layers),
                "--probe-layers",
                ",".join(str(x) for x in probe_layers),
                "--m-prefill",
                str(int(args.m_prefill)),
                "--only-mlx-capture",
            ]
            subprocess.run(cmd, check=True)
            log("[Orchestrator] Phase 1 child exited cleanly; 100% of MLX wired RAM reclaimed by OS.")

    if not args.ref_npz.is_file():
        raise FileNotFoundError(
            f"MLX reference archive not found at {args.ref_npz}; run without --skip-mlx-capture first."
        )

    # Phase 2: Load MLX reference archive & compare Native Metal 4.1 Option A
    ref_data = np.load(args.ref_npz, allow_pickle=False)
    ref_meta = json.loads(str(ref_data["meta_json"]))
    prompt_128 = [int(x) for x in ref_data["prompt_128"].tolist()]
    prompt_2k = [int(x) for x in ref_data["prompt_2048"].tolist()]
    first_dec_tok = int(ref_meta["first_dec_tok"])
    b1_golden_tokens_ref = [int(x) for x in ref_meta.get("b1_golden_tokens", [])]
    ref_pf128_full = ref_data["b1_pf128_last_logits"] if "b1_pf128_last_logits" in ref_data else None
    ref_b1_step10 = ref_data["b1_step10_logits"] if "b1_step10_logits" in ref_data else None
    ref_b1_step29 = ref_data["b1_step29_logits"] if "b1_step29_logits" in ref_data else None

    _, hasher = _build_full_hasher(args.model_path)

    depths_to_run = [max_layers] if args.skip_layer_sweep else probe_layers
    log(
        f"[Phase 2 / Native Metal 4.1 Parity & Profile] Reference={args.ref_npz} (ref_layers={ref_meta['max_layers']}) | "
        f"Probing depths={depths_to_run} | batches={batches}"
    )

    layer_results: dict[str, dict[str, Any]] = {}
    for depth in depths_to_run:
        b1_key = f"b1_step0_logits_L{depth}"
        m2_key = f"m2048_last_logits_L{depth}"
        ref_b1 = (
            ref_data[b1_key]
            if b1_key in ref_data
            else (ref_data["b1_step0_logits"] if depth == int(ref_meta["max_layers"]) else None)
        )
        ref_2k = (
            ref_data[m2_key]
            if m2_key in ref_data
            else (ref_data["m2048_last_logits"] if depth == int(ref_meta["max_layers"]) else None)
        )
        ref_pf128 = ref_pf128_full if depth == int(ref_meta["max_layers"]) else None
        is_full = depth == max_layers
        log(f"[Phase 2] Running Native Metal 4.1 Option A depth L{depth} (full_suite={is_full})...")
        lres = _run_native_depth_probe(
            model_path=args.model_path,
            n_layers=depth,
            hasher=hasher,
            prompt_128=prompt_128,
            first_dec_tok=first_dec_tok,
            prompt_2k=prompt_2k,
            ref_b1_logits=ref_b1,
            ref_2k_logits=ref_2k,
            run_full_suite=is_full,
            batches=batches,
            ref_pf128_logits=ref_pf128,
            b1_golden_tokens_ref=b1_golden_tokens_ref if is_full else None,
            ref_b1_step10=ref_b1_step10 if is_full else None,
            ref_b1_step29=ref_b1_step29 if is_full else None,
        )
        layer_results[f"L{depth}"] = lres
        p_b1 = lres.get("b1_step0_parity", {})
        p_2k = lres.get("m2048_parity", {})
        p_pf = lres.get("b1_pf128_parity")
        if p_pf is not None:
            log(
                f"  [L{depth:2d}] B=1 pf128: RelL2={p_pf.get('rel_l2', -1):.5f} cos={p_pf.get('cosine_sim', -1):.6f} "
                f"argmax={p_pf.get('argmax_match')} top16={p_pf.get('top16_overlap')}/16 "
                f"kl={p_pf.get('kl_div_ref_to_got', -1):.3e}"
            )
        log(
            f"  [L{depth:2d}] B=1 step0: RelL2={p_b1.get('rel_l2', -1):.5f} cos={p_b1.get('cosine_sim', -1):.6f} "
            f"argmax={p_b1.get('argmax_match')} top16={p_b1.get('top16_overlap')}/16 "
            f"kl={p_b1.get('kl_div_ref_to_got', -1):.3e} top1_lp_diff={p_b1.get('top1_logprob_abs_diff', -1):.4e} "
            f"| gpu={lres['b1_profile']['gpu_ms']['median_ms']:.2f}ms (head={lres['b1_profile']['isolated_lm_head_gpu_ms']:.2f}ms "
            f"eng={lres['b1_profile']['disk_engram_ms']['median_ms']:.3f}ms)"
        )
        log(
            f"  [L{depth:2d}] M={len(prompt_2k)}: RelL2={p_2k.get('rel_l2', -1):.5f} cos={p_2k.get('cosine_sim', -1):.6f} "
            f"argmax={p_2k.get('argmax_match')} top16={p_2k.get('top16_overlap')}/16 "
            f"kl={p_2k.get('kl_div_ref_to_got', -1):.3e} "
            f"| gpu={lres['m2048_profile']['warm_gpu_ms']:.2f}ms (head={lres['m2048_profile']['isolated_lm_head_gpu_ms']:.2f}ms "
            f"eng={lres['m2048_profile']['warm_disk_engram_ms']:.2f}ms)"
        )

    # Check EVERY recorded parity result for non-finite logits AND argmax mismatches
    non_finite_keys: list[str] = []
    full_model_argmax_failures: list[str] = []
    intermediate_argmax_diffs: list[str] = []
    full_layer_key = f"L{max_layers}"

    def _inspect_parity(tag: str, pdict: Any, is_full_depth: bool) -> None:
        if not isinstance(pdict, dict):
            return
        if not (pdict.get("got_finite", False) and pdict.get("ref_finite", False)):
            non_finite_keys.append(tag)
        if not pdict.get("argmax_match", False):
            if is_full_depth:
                full_model_argmax_failures.append(tag)
            else:
                intermediate_argmax_diffs.append(tag)

    for lkey, lres in layer_results.items():
        is_full_depth = (lkey == full_layer_key)
        for pkey in ("b1_pf128_parity", "b1_step0_parity", "b1_step10_parity", "b1_step29_parity", "m2048_parity"):
            _inspect_parity(f"{lkey}.{pkey}", lres.get(pkey), is_full_depth)
        bdict = lres.get("batched_decode_parity")
        if isinstance(bdict, dict):
            for bkey, bent in bdict.items():
                if isinstance(bent, dict):
                    for rkey in ("row0_parity", "row_last_parity"):
                        _inspect_parity(f"{lkey}.batched_decode_parity.{bkey}.{rkey}", bent.get(rkey), is_full_depth)

    anchor_reconciliation = build_oracle_anchor_reconciliation(
        b1_golden_tokens_ref if len(b1_golden_tokens_ref) >= 30 else None
    )
    log_oracle_anchor_reconciliation(anchor_reconciliation)

    stage_breakdown = _compute_marginal_stage_breakdown(layer_results)
    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_path": str(args.model_path),
        "ref_npz": str(args.ref_npz),
        "max_layers": max_layers,
        "mlx_reference_meta": ref_meta,
        "oracle_anchor_reconciliation": anchor_reconciliation,
        "native_layer_probes": layer_results,
        "marginal_stage_breakdown": stage_breakdown,
        "all_parity_finite": len(non_finite_keys) == 0,
        "non_finite_keys": non_finite_keys,
        "full_model_argmax_pass": len(full_model_argmax_failures) == 0,
        "full_model_argmax_failures": full_model_argmax_failures,
        "intermediate_argmax_diffs": intermediate_argmax_diffs,
        "allow_intermediate_argmax_diff": bool(args.allow_intermediate_argmax_diff),
        "phase2_peak_rss_gib": round(get_rss_gib()[1], 3),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    log(f"Forensic parity & stage profile written to {args.out_json}")

    exit_code = 0
    if non_finite_keys:
        log(f"ERROR: Non-finite logits detected in parity results: {non_finite_keys}")
        exit_code = 1
    if full_model_argmax_failures:
        log(
            f"ERROR: Full-model ({full_layer_key}) argmax_match=False detected "
            f"(NEVER overridable): {full_model_argmax_failures}"
        )
        exit_code = 1
    if intermediate_argmax_diffs:
        if args.allow_intermediate_argmax_diff:
            log(
                f"WARNING: Intermediate probe layer argmax diffs explicitly allowed via "
                f"--allow-intermediate-argmax-diff ({full_layer_key} passed): {intermediate_argmax_diffs}"
            )
        else:
            log(
                f"ERROR: Intermediate probe layer argmax_match=False detected: {intermediate_argmax_diffs} "
                f"(pass --allow-intermediate-argmax-diff if intentionally allowing mid-network L1..L20 argmax diffs)"
            )
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
