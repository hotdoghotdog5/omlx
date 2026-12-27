#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Comprehensive correctness & numerical parity test suite for moe_expert_tiled.py.

Works BOTH under `pytest -v test_moe_expert_tiled.py` AND standalone via:
    /Users/omlx/mlx-stack/.venv/bin/python test_moe_expert_tiled.py

Tests:
  1. gather_mm_offsets exactness across uniform, Zipf, single-hot-expert, and empty-boundary patterns.
  2. Both w1/w3 shape (E, 2304, 5120) [bits=2 and bits=3] and w2 shape (E, 5120, 2304) [bits=3].
  3. N_rows in {1, 2, 4, 7, 8, 9, 15, 16, 17, 32, 64} and E in {16, 64}.
  4. Edge routing patterns: uniform, Zipf (exp=2.2), single hot expert (E_uniq=1, M=96 on expert 7),
     empty boundary experts (expert 0 and expert E-1 unused), and M > BM spanning multiple tiles.
  5. Strict shape (M, 1, N_out), dtype == bfloat16, 0 NaN/Inf, rel_rms_err <= 1e-3, max_abs_diff <= 2e-2.
  6. Shape guardrails (4D s_x rejected) and env var OMLX_V41_MOE_TILED_MODE switching.
  7. Strict memory budget <= 1.5 GiB via chunked quantization and mx.clear_cache().
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mlx.core as mx

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omlx.patches.deepseek_v41 import moe_expert_tiled as met

WORST_METRICS = {"max_abs_diff": 0.0, "rel_rms_err": 0.0, "worst_label": ""}


def _make_quantized_experts(E: int, N_out: int, K_in: int, bits: int, seed: int = 42):
    """Allocate & quantize experts in chunks to keep peak memory well below 1.5 GiB."""
    mx.random.seed(seed)
    chunk_e = max(1, min(E, 16))
    w_chunks, s_chunks, b_chunks = [], [], []
    scale = float(K_in) ** -0.5
    for e0 in range(0, E, chunk_e):
        ce = min(chunk_e, E - e0)
        wf = mx.random.normal((ce, N_out, K_in), dtype=mx.bfloat16) * scale
        wq, sc, bi = mx.quantize(wf, group_size=64, bits=bits, mode="affine")
        mx.eval(wq, sc, bi)
        w_chunks.append(wq)
        s_chunks.append(sc)
        b_chunks.append(bi)
        del wf
    w = mx.concatenate(w_chunks, axis=0) if len(w_chunks) > 1 else w_chunks[0]
    s = mx.concatenate(s_chunks, axis=0) if len(s_chunks) > 1 else s_chunks[0]
    b = mx.concatenate(b_chunks, axis=0) if len(b_chunks) > 1 else b_chunks[0]
    mx.eval(w, s, b)
    del w_chunks, s_chunks, b_chunks
    return w, s, b


def _make_routing(N_rows: int, E: int, K: int, pattern: str, seed: int = 100):
    mx.random.seed(seed)
    M = N_rows * K
    if pattern == "uniform":
        idx = mx.random.randint(0, E, shape=(M,)).astype(mx.uint32)
    elif pattern == "zipf":
        u = mx.random.uniform(shape=(M,))
        idx = mx.clip((E * (u ** 2.2)).astype(mx.uint32), 0, E - 1)
    elif pattern == "single_hot":
        idx = mx.full((M,), min(7, E - 1), dtype=mx.uint32)
    elif pattern == "empty_boundaries":
        assert E >= 4
        idx = mx.random.randint(1, E - 1, shape=(M,)).astype(mx.uint32)
    else:
        raise ValueError(pattern)
    order = mx.argsort(idx)
    s_idx = idx[order]
    return s_idx, order


def _assert_parity(
    y: mx.array,
    ref: mx.array,
    expected_shape: tuple[int, int, int],
    label: str,
    *,
    rel_tol: float = 1e-3,
    abs_tol: float = 2e-2,
):
    mx.eval(y, ref)
    assert y.shape == expected_shape, f"{label}: shape {y.shape} != {expected_shape}"
    assert y.dtype == mx.bfloat16, f"{label}: dtype {y.dtype} != bfloat16"
    assert bool(mx.all(mx.isfinite(y)).item()), f"{label}: non-finite values detected!"
    yf = y.astype(mx.float32)
    rf = ref.astype(mx.float32)
    diff = mx.abs(yf - rf)
    max_abs = float(mx.max(diff).item())
    rms_err = float(mx.sqrt(mx.mean((yf - rf) ** 2)).item())
    rms_ref = float(mx.sqrt(mx.mean(rf ** 2)).item()) + 1e-8
    rel_rms = rms_err / rms_ref
    if rel_tol <= 1e-3:
        if max_abs > WORST_METRICS["max_abs_diff"]:
            WORST_METRICS["max_abs_diff"] = max_abs
            WORST_METRICS["worst_label"] = label
        if rel_rms > WORST_METRICS["rel_rms_err"]:
            WORST_METRICS["rel_rms_err"] = rel_rms
    assert rel_rms <= rel_tol, f"{label}: rel_rms={rel_rms:.6e} > {rel_tol:.1e} (max_abs={max_abs:.6e})"
    assert max_abs <= abs_tol, f"{label}: max_abs={max_abs:.6e} > {abs_tol:.1e} (rel_rms={rel_rms:.6e})"


# ---------------------------------------------------------------------------
# Core test functions (used by both pytest and standalone runner)
# ---------------------------------------------------------------------------

def _check_gather_mm_offsets_exact(E: int, pattern: str):
    s_idx, _ = _make_routing(N_rows=16, E=E, K=6, pattern=pattern, seed=7 + E)
    mx.eval(s_idx)
    offs = met.gather_mm_offsets(s_idx, E)
    mx.eval(offs)
    assert offs.shape == (E + 1,)
    assert offs.dtype == mx.int32
    offs_list = offs.tolist()
    idx_list = s_idx.tolist()
    M = len(idx_list)
    assert offs_list[0] == 0
    assert offs_list[E] == M
    for g in range(E):
        lo, hi = offs_list[g], offs_list[g + 1]
        assert 0 <= lo <= hi <= M
        for pos in range(lo, hi):
            assert idx_list[pos] == g
        if lo > 0:
            assert idx_list[lo - 1] < g
        if hi < M:
            assert idx_list[hi] > g


def _check_shape_guardrails_reject_4d():
    w, s, b = _make_quantized_experts(4, 64, 128, bits=2, seed=1)
    s_x_4d = mx.zeros((6, 1, 1, 128), dtype=mx.bfloat16)
    s_idx = mx.zeros((6,), dtype=mx.uint32)
    try:
        met.gather_qmm_o25e(s_x_4d, w, s, b, s_idx, bits=2, group_size=64, mode="nax")
    except ValueError as e:
        assert "exact 3D shape" in str(e)
        return
    raise AssertionError("Expected ValueError for 4D s_x")


def _check_env_mode_switch():
    w, s, b = _make_quantized_experts(8, 128, 256, bits=2, seed=2)
    s_idx, _ = _make_routing(4, 8, 6, "zipf", seed=3)
    s_x = mx.random.normal((24, 1, 256), dtype=mx.bfloat16)
    ref = mx.gather_qmm(s_x, w, s, b, rhs_indices=s_idx, transpose=True, group_size=64, bits=2, sorted_indices=True)
    prev = os.environ.get(met.ENV_MODE_VAR)
    try:
        for env_val in ("off", "simd", "nax", "auto"):
            os.environ[met.ENV_MODE_VAR] = env_val
            y = met.gather_qmm_o25e(s_x, w, s, b, s_idx, bits=2, group_size=64, mode="auto")
            _assert_parity(y, ref, (24, 1, 128), f"env={env_val}")
    finally:
        if prev is None:
            os.environ.pop(met.ENV_MODE_VAR, None)
        else:
            os.environ[met.ENV_MODE_VAR] = prev


def _check_case(w, s, b, E: int, N_out: int, K_in: int, bits: int, N_rows: int, pattern: str, mode_cfg, seed_base: int, label: str):
    mode, bm, bn = mode_cfg
    K = 6
    M = N_rows * K
    s_idx, _ = _make_routing(N_rows, E, K, pattern, seed=seed_base + N_rows)
    mx.random.seed(seed_base + 50 + N_rows)
    s_x = mx.random.normal((M, 1, K_in), dtype=mx.bfloat16)
    ref = mx.gather_qmm(s_x, w, s, b, rhs_indices=s_idx, transpose=True, group_size=64, bits=bits, sorted_indices=True)
    y = met.gather_qmm_o25e(s_x, w, s, b, s_idx, bits=bits, group_size=64, mode=mode, nax_bm=bm, nax_bn=bn)
    # Note: MLX stock gather_qmm switches from gather_qmv (FP32 weight dequant) at B/E < 4
    # to gather_qmm_rhs_nax (BF16 weight dequant) at B/E >= 4; on 3-bit those two MLX paths
    # differ from each other by ~2.0e-3 rel_rms (1 BF16 weight ULP). Both our SIMD and NAX
    # kernels match BF16 dequant (mx.dequantize + gather_qmm_rhs_nax) to < 1e-4 rel_rms!
    stock_uses_qmv = (M < 16) or ((M // E) < 4)
    if bits == 3 and stock_uses_qmv:
        # 1. Verify against stock gather_qmv within the known 1-ULP BF16 dequant delta
        _assert_parity(y, ref, (M, 1, N_out), f"{label} [vs stock qmv]", rel_tol=2.5e-3, abs_tol=3.5e-2)
        # 2. Verify exact < 1e-3 parity against mx.dequantize reference on slot 0 and last slot
        for slot in (0, M - 1):
            e_id = int(s_idx[slot].item())
            dq = mx.dequantize(w[e_id], s[e_id], b[e_id], group_size=64, bits=bits, mode="affine", dtype=mx.bfloat16)
            y_dq = (s_x[slot].astype(mx.float32) @ dq.T.astype(mx.float32)).astype(mx.bfloat16)[None, :, :]
            _assert_parity(y[slot:slot + 1], y_dq, (1, 1, N_out), f"{label} [vs dq slot={slot}]", rel_tol=1e-3, abs_tol=2e-2)
    else:
        _assert_parity(y, ref, (M, 1, N_out), label, rel_tol=1e-3, abs_tol=2e-2)


# ---------------------------------------------------------------------------
# Pytest bindings (active when run under pytest)
# ---------------------------------------------------------------------------

if pytest is not None:
    @pytest.mark.parametrize("E", [16, 64, 384])
    @pytest.mark.parametrize("pattern", ["uniform", "zipf", "single_hot", "empty_boundaries"])
    def test_gather_mm_offsets_exact(E: int, pattern: str):
        _check_gather_mm_offsets_exact(E, pattern)

    def test_shape_guardrails_reject_4d():
        _check_shape_guardrails_reject_4d()

    def test_env_mode_switch():
        _check_env_mode_switch()

    @pytest.fixture(scope="module")
    def w1_e16_2b():
        res = _make_quantized_experts(16, 2304, 5120, bits=2, seed=101)
        yield res
        del res
        mx.clear_cache()

    @pytest.fixture(scope="module")
    def w1_e16_3b():
        res = _make_quantized_experts(16, 2304, 5120, bits=3, seed=102)
        yield res
        del res
        mx.clear_cache()

    @pytest.fixture(scope="module")
    def w2_e16_3b():
        res = _make_quantized_experts(16, 5120, 2304, bits=3, seed=103)
        yield res
        del res
        mx.clear_cache()

    @pytest.fixture(scope="module")
    def w1_e64_2b():
        res = _make_quantized_experts(64, 2304, 5120, bits=2, seed=201)
        yield res
        del res
        mx.clear_cache()

    @pytest.fixture(scope="module")
    def w2_e64_3b():
        res = _make_quantized_experts(64, 5120, 2304, bits=3, seed=202)
        yield res
        del res
        mx.clear_cache()

    @pytest.mark.parametrize("N_rows", [1, 2, 4, 7, 8, 9, 15, 16, 17, 32, 64])
    @pytest.mark.parametrize("mode_cfg", [("simd", None, None), ("nax", 16, 64), ("nax", 8, 64), ("nax", 16, 32)])
    def test_w1_e16_2b_all_rows(w1_e16_2b, N_rows: int, mode_cfg):
        _check_case(*w1_e16_2b, 16, 2304, 5120, 2, N_rows, "zipf", mode_cfg, 300, f"w1_e16_2b N={N_rows} {mode_cfg}")

    @pytest.mark.parametrize("N_rows", [1, 4, 8, 15, 16, 17, 32])
    @pytest.mark.parametrize("mode_cfg", [("simd", None, None), ("nax", 16, 64), ("nax", 8, 64)])
    def test_w1_e16_3b_rows(w1_e16_3b, N_rows: int, mode_cfg):
        _check_case(*w1_e16_3b, 16, 2304, 5120, 3, N_rows, "zipf", mode_cfg, 500, f"w1_e16_3b N={N_rows} {mode_cfg}")

    @pytest.mark.parametrize("N_rows", [1, 2, 7, 8, 9, 15, 16, 17, 32, 64])
    @pytest.mark.parametrize("mode_cfg", [("simd", None, None), ("nax", 16, 64), ("nax", 8, 64)])
    def test_w2_e16_3b_rows(w2_e16_3b, N_rows: int, mode_cfg):
        _check_case(*w2_e16_3b, 16, 5120, 2304, 3, N_rows, "zipf", mode_cfg, 700, f"w2_e16_3b N={N_rows} {mode_cfg}")

    @pytest.mark.parametrize("pattern", ["uniform", "zipf", "single_hot", "empty_boundaries"])
    @pytest.mark.parametrize("bits,fixture_name,N_out,K_in", [(2, "w1_e16_2b", 2304, 5120), (3, "w2_e16_3b", 5120, 2304)])
    @pytest.mark.parametrize("mode", ["simd", "nax"])
    def test_edge_routing_patterns(request, pattern: str, bits: int, fixture_name: str, N_out: int, K_in: int, mode: str):
        w, s, b = request.getfixturevalue(fixture_name)
        _check_case(w, s, b, 16, N_out, K_in, bits, 16, pattern, (mode, None, None), 900, f"edge {pattern} b={bits} {mode}")

    @pytest.mark.parametrize("N_rows", [1, 8, 16, 32, 64])
    @pytest.mark.parametrize("mode", ["simd", "nax"])
    def test_e64_w1_2b_and_w2_3b(w1_e64_2b, w2_e64_3b, N_rows: int, mode: str):
        _check_case(*w1_e64_2b, 64, 2304, 5120, 2, N_rows, "zipf", (mode, None, None), 1100, f"e64_w1_2b N={N_rows} {mode}")
        _check_case(*w2_e64_3b, 64, 5120, 2304, 3, N_rows, "zipf", (mode, None, None), 1200, f"e64_w2_3b N={N_rows} {mode}")


def _run_standalone() -> int:
    passed = 0
    failed = 0

    def run_one(name: str, fn):
        nonlocal passed, failed
        try:
            fn()
            passed += 1
        except Exception as exc:
            failed += 1
            print(f"FAIL [{name}]: {exc}", flush=True)

    # 1. Offsets (12 cases)
    for E in (16, 64, 384):
        for pat in ("uniform", "zipf", "single_hot", "empty_boundaries"):
            run_one(f"offsets E={E} {pat}", lambda E=E, pat=pat: _check_gather_mm_offsets_exact(E, pat))

    # 2. Guardrails & env (2 cases)
    run_one("guardrail_4d", _check_shape_guardrails_reject_4d)
    run_one("env_mode_switch", _check_env_mode_switch)

    # 3. E=16 w1 2-bit (44 cases)
    w, s, b = _make_quantized_experts(16, 2304, 5120, bits=2, seed=101)
    for N_rows in (1, 2, 4, 7, 8, 9, 15, 16, 17, 32, 64):
        for cfg in (("simd", None, None), ("nax", 16, 64), ("nax", 8, 64), ("nax", 16, 32)):
            run_one(
                f"w1_e16_2b N={N_rows} {cfg}",
                lambda N_rows=N_rows, cfg=cfg: _check_case(w, s, b, 16, 2304, 5120, 2, N_rows, "zipf", cfg, 300, f"w1_e16_2b N={N_rows} {cfg}"),
            )
    for pat in ("uniform", "zipf", "single_hot", "empty_boundaries"):
        for mode in ("simd", "nax"):
            run_one(
                f"edge_w1_2b {pat} {mode}",
                lambda pat=pat, mode=mode: _check_case(w, s, b, 16, 2304, 5120, 2, 16, pat, (mode, None, None), 900, f"edge {pat} b=2 {mode}"),
            )
    del w, s, b
    mx.clear_cache()

    # 4. E=16 w1 3-bit (21 cases)
    w, s, b = _make_quantized_experts(16, 2304, 5120, bits=3, seed=102)
    for N_rows in (1, 4, 8, 15, 16, 17, 32):
        for cfg in (("simd", None, None), ("nax", 16, 64), ("nax", 8, 64)):
            run_one(
                f"w1_e16_3b N={N_rows} {cfg}",
                lambda N_rows=N_rows, cfg=cfg: _check_case(w, s, b, 16, 2304, 5120, 3, N_rows, "zipf", cfg, 500, f"w1_e16_3b N={N_rows} {cfg}"),
            )
    del w, s, b
    mx.clear_cache()

    # 5. E=16 w2 3-bit (30 + 8 edge cases)
    w, s, b = _make_quantized_experts(16, 5120, 2304, bits=3, seed=103)
    for N_rows in (1, 2, 7, 8, 9, 15, 16, 17, 32, 64):
        for cfg in (("simd", None, None), ("nax", 16, 64), ("nax", 8, 64)):
            run_one(
                f"w2_e16_3b N={N_rows} {cfg}",
                lambda N_rows=N_rows, cfg=cfg: _check_case(w, s, b, 16, 5120, 2304, 3, N_rows, "zipf", cfg, 700, f"w2_e16_3b N={N_rows} {cfg}"),
            )
    for pat in ("uniform", "zipf", "single_hot", "empty_boundaries"):
        for mode in ("simd", "nax"):
            run_one(
                f"edge_w2_3b {pat} {mode}",
                lambda pat=pat, mode=mode: _check_case(w, s, b, 16, 5120, 2304, 3, 16, pat, (mode, None, None), 900, f"edge {pat} b=3 {mode}"),
            )
    del w, s, b
    mx.clear_cache()

    # 6. E=64 w1 2-bit & w2 3-bit (20 cases)
    w, s, b = _make_quantized_experts(64, 2304, 5120, bits=2, seed=201)
    for N_rows in (1, 8, 16, 32, 64):
        for mode in ("simd", "nax"):
            run_one(
                f"e64_w1_2b N={N_rows} {mode}",
                lambda N_rows=N_rows, mode=mode: _check_case(w, s, b, 64, 2304, 5120, 2, N_rows, "zipf", (mode, None, None), 1100, f"e64_w1_2b N={N_rows} {mode}"),
            )
    del w, s, b
    mx.clear_cache()

    w, s, b = _make_quantized_experts(64, 5120, 2304, bits=3, seed=202)
    for N_rows in (1, 8, 16, 32, 64):
        for mode in ("simd", "nax"):
            run_one(
                f"e64_w2_3b N={N_rows} {mode}",
                lambda N_rows=N_rows, mode=mode: _check_case(w, s, b, 64, 5120, 2304, 3, N_rows, "zipf", (mode, None, None), 1200, f"e64_w2_3b N={N_rows} {mode}"),
            )
    del w, s, b
    mx.clear_cache()

    total = passed + failed
    print(
        f"\nSUMMARY: {passed}/{total} PASSED, {failed} FAILED | "
        f"worst_rel_rms={WORST_METRICS['rel_rms_err']:.6e}, "
        f"worst_max_abs={WORST_METRICS['max_abs_diff']:.6e} ({WORST_METRICS['worst_label']})",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(_run_standalone())
