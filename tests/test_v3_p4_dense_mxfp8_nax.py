# SPDX-License-Identifier: MIT
"""Pillar 4 Verification Suite: Native 2D [32, 32] MXFP8 Dense Suite, Sole Q-RoPE Owner,
and convert.py / decode_layer.py Fixes.

Run serialized on M5 Ultra silicon via:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh p4-test -- \
      /Users/omlx/dsp41-dspine/omlx-venv-085/bin/pytest -v -s tests/test_v3_p4_dense_mxfp8_nax.py
"""

from __future__ import annotations

import ctypes
import json
import math
import re
import struct
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_HEADER = NATIVE_DIR / "include" / "v41_metal41_abi.h"
DISPATCH_HEADER = NATIVE_DIR / "dense" / "dense_mxfp8_dispatch.h"
DISPATCH_MM = NATIVE_DIR / "dense" / "dense_mxfp8_dispatch.mm"
METAL_SHADER = NATIVE_DIR / "shaders" / "p4_dense_mxfp8_nax.metal"


class _DecodeAuditResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("finite_pairs_tested", ctypes.c_uint32),
        ("mismatches_all_0_254", ctypes.c_uint32),
        ("mismatches_tgbf16_10_246", ctypes.c_uint32),
        ("sign_wrap_errors_ge248", ctypes.c_uint32),
        ("zero_inf_nan_errors_ge247", ctypes.c_uint32),
        ("ftz_errors_sc0", ctypes.c_uint32),
        ("subnormal_ref_count_0_9", ctypes.c_uint32),
        ("subnormal_mismatch_count_0_9", ctypes.c_uint32),
    ]


class _CorrectnessReport(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("oob_canary_violations", ctypes.c_uint32),
        ("fp32_accum_rel_l2", ctypes.c_double),
        ("max_rel_l2_generic", ctypes.c_double),
        ("max_rel_l2_wqa_wkv", ctypes.c_double),
        ("max_rel_l2_wqb_rope_l0_10k", ctypes.c_double),
        ("max_rel_l2_wqb_rope_l2_40k", ctypes.c_double),
        ("max_rel_l2_wqb_multiseq", ctypes.c_double),
        ("max_rel_l2_woa_aq", ctypes.c_double),
        ("max_rel_l2_shared_swiglu", ctypes.c_double),
        ("max_rel_l2_b1_gemv", ctypes.c_double),
        ("max_rel_l2_b2_b3_gemv", ctypes.c_double),
        ("max_bf16_ulp_all_ops", ctypes.c_uint32),
        ("woa_m1_oob", ctypes.c_uint32),
        ("woa_m37_oob", ctypes.c_uint32),
        ("woa_m255_oob", ctypes.c_uint32),
        ("woa_m2048_oob", ctypes.c_uint32),
        ("all_ops_gm_matrix_cases_tested", ctypes.c_uint32),
        ("all_ops_gm_matrix_oob", ctypes.c_uint32),
        ("max_rel_l2_gm_overrides", ctypes.c_double),
        ("max_bf16_ulp_gm_overrides", ctypes.c_uint32),
        ("gemv_unaligned_n_cases_tested", ctypes.c_uint32),
        ("gemv_unaligned_n_oob", ctypes.c_uint32),
        ("max_rel_l2_gemv_unaligned_n", ctypes.c_double),
    ]


class _BenchReport(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("b1_core5_causal_ms", ctypes.c_double),
        ("b1_core5_causal_gbps", ctypes.c_double),
        ("b1_core5_0bar_ms", ctypes.c_double),
        ("b1_core5_0bar_gbps", ctypes.c_double),
        ("b256_core5_ms", ctypes.c_double),
        ("b256_core5_tflops", ctypes.c_double),
        ("b256_wqa_wkv_ms", ctypes.c_double),
        ("b256_wqb_rope_ms", ctypes.c_double),
        ("b256_woa_ms", ctypes.c_double),
        ("b256_wob_ms", ctypes.c_double),
        ("b256_shared_w13_ms", ctypes.c_double),
        ("b256_shared_w2_ms", ctypes.c_double),
        ("m4096_core5_ms", ctypes.c_double),
        ("m4096_core5_tflops", ctypes.c_double),
        ("m4096_wqa_wkv_ms", ctypes.c_double),
        ("m4096_wqb_rope_ms", ctypes.c_double),
        ("m4096_woa_ms", ctypes.c_double),
        ("m4096_wob_ms", ctypes.c_double),
        ("m4096_shared_w13_ms", ctypes.c_double),
        ("m4096_shared_w2_ms", ctypes.c_double),
    ]


@pytest.fixture(scope="module")
def p4_dylib(tmp_path_factory):
    """Compile dense_mxfp8_dispatch.mm strictly with -std=c++20 -Wall -Wextra -Werror."""
    out_dir = tmp_path_factory.mktemp("p4_native_build")
    dylib_path = out_dir / "libv41_p4_dense.dylib"
    cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        f"-I{NATIVE_DIR / 'include'}",
        f"-I{NATIVE_DIR / 'dense'}",
        str(DISPATCH_MM),
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        str(dylib_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"C++20/ObjC++ compile failed:\n{res.stderr}\n{res.stdout}"
    lib = ctypes.CDLL(str(dylib_path))
    yield lib
    try:
        mx.clear_cache()
        mx.set_wired_limit(0)
    except Exception:
        pass


def _cpaths():
    return (
        str(ABI_HEADER).encode(),
        str(DISPATCH_HEADER).encode(),
        str(METAL_SHADER).encode(),
    )


def _decode_e4m3_np(raw: np.ndarray) -> np.ndarray:
    b = raw.astype(np.uint32)
    sign = np.where((b & 0x80) != 0, -1.0, 1.0)
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    val = np.where(
        exp == 0,
        mant.astype(np.float64) * (2.0**-9),
        (1.0 + mant.astype(np.float64) / 8.0) * np.ldexp(1.0, exp.astype(np.int32) - 7),
    )
    return (sign * val).astype(np.float32)


def _write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write minimal raw safetensors shard supporting F8_E4M3, F8_E8M0, BF16, I8."""
    header = {}
    chunks = []
    offset = 0
    for name, (arr, dtype_str) in tensors.items():
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        chunks.append(data)
        offset += len(data)
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


# ============================================================================
# 1. LIVE METAL 4.1 COMPILATION & ABI STATIC_ASSERT PARITY
# ============================================================================
def _metal_compiler_cmd() -> list[str]:
    try:
        rc = subprocess.run(["xcodebuild", "-showComponent", "MetalToolchain"], capture_output=True, text=True)
    except FileNotFoundError:
        rc = None
    if rc is not None and rc.returncode == 0:
        for line in rc.stdout.splitlines():
            if "Toolchain Search Path:" in line:
                cand = Path(line.split("Toolchain Search Path:", 1)[1].strip()) / "Metal.xctoolchain" / "usr" / "bin" / "metal"
                if cand.is_file():
                    return [str(cand)]
    return ["xcrun", "metal"]


def test_p4_metal41_live_compile_and_abi_sizeof(p4_dylib):
    # DEV-07: Mandatory offline Metal 4.1 compiler -Wall -Wextra -Werror gate (0 warnings, 0 errors)
    xcrun_cmd = [
        *_metal_compiler_cmd(),
        "-std=metal4.1",
        "-fmetal-math-mode=safe",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{NATIVE_DIR / 'include'}",
        "-fsyntax-only",
        str(METAL_SHADER),
    ]
    xres = subprocess.run(xcrun_cmd, capture_output=True, text=True)
    assert xres.returncode == 0, f"Offline xcrun metal -Werror failed:\n{xres.stderr}\n{xres.stdout}"
    assert xres.stderr.strip() == "", f"Offline xcrun metal emitted warnings:\n{xres.stderr}"

    abi, disp, msl = _cpaths()
    err_buf = ctypes.create_string_buffer(4096)
    rc = p4_dylib.v41_p4_compile_and_verify_metal41(abi, disp, msl, err_buf, len(err_buf))
    assert rc == 0, f"Metal 4.1 compile/ABI verify failed (rc={rc}): {err_buf.value.decode()}"


def test_p4_rope_table_exact_parity_vs_language_py(p4_dylib):
    """Verify build_layer_rope_tables matches language.py::_rope_table on L0 (10K) & L2 (40K YaRN)."""
    from omlx.patches.deepseek_v41.language import _rope_table

    max_pos = 4096
    p4_dylib.v41_p4_build_layer_rope_tables.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    p4_dylib.v41_p4_build_layer_rope_tables.restype = None

    for layer_idx, base, orig_len in [(0, 10000.0, 0), (2, 40000.0, 4096)]:
        cos_cpp = np.zeros((max_pos, 32), dtype=np.float32)
        sin_cpp = np.zeros((max_pos, 32), dtype=np.float32)
        p4_dylib.v41_p4_build_layer_rope_tables(
            layer_idx,
            max_pos,
            cos_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sin_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        cos_py, sin_py = _rope_table(
            (64, base, orig_len, 40.0, 32.0, 1.0), (0, max_pos, 1)
        )
        cos_ref = np.asarray(cos_py)
        sin_ref = np.asarray(sin_py)
        # DEV-09: strict 0-ULP bit-for-bit parity vs language.py::_rope_table
        assert np.array_equal(cos_cpp.view(np.uint32), cos_ref.view(np.uint32)), (
            f"L{layer_idx} cos bit mismatch: max_abs={float(np.max(np.abs(cos_cpp - cos_ref))):.3e}"
        )
        assert np.array_equal(sin_cpp.view(np.uint32), sin_ref.view(np.uint32)), (
            f"L{layer_idx} sin bit mismatch: max_abs={float(np.max(np.abs(sin_cpp - sin_ref))):.3e}"
        )


# ============================================================================
# 2. EXHAUSTIVE 65,536-PAIR (E4M3FN x UE8M0) OVERFLOW/FTZ-SAFE DECODE AUDIT
# ============================================================================
def test_p4_exhaustive_65536_fp8_ue8m0_decode_audit(p4_dylib):
    abi, disp, msl = _cpaths()
    res = _DecodeAuditResult()
    rc = p4_dylib.v41_p4_run_decode_audit(abi, disp, msl, ctypes.byref(res))
    print(
        f"\n[P4 Decode Audit] tested={res.finite_pairs_tested} "
        f"mismatches_all={res.mismatches_all_0_254} "
        f"mismatches_10_246={res.mismatches_tgbf16_10_246} "
        f"sign_wrap={res.sign_wrap_errors_ge248} "
        f"zero_inf_nan={res.zero_inf_nan_errors_ge247} "
        f"ftz_sc0={res.ftz_errors_sc0} "
        f"subnormal_refs={res.subnormal_ref_count_0_9} "
        f"subnormal_mismatches={res.subnormal_mismatch_count_0_9}"
    )
    assert rc == 0 and res.status == 0
    assert res.finite_pairs_tested == 254 * 255
    assert res.mismatches_all_0_254 == 0
    assert res.mismatches_tgbf16_10_246 == 0
    assert res.sign_wrap_errors_ge248 == 0
    assert res.zero_inf_nan_errors_ge247 == 0
    assert res.ftz_errors_sc0 == 0
    assert res.subnormal_mismatch_count_0_9 == 0


# ============================================================================
# 3. FULL CORRECTNESS, OOB CANARIES (M=1,37,255,2048), & RelL2 <= 1e-6 PARITY
# ============================================================================
def test_p4_correctness_oob_canaries_and_rel_l2_parity(p4_dylib):
    abi, disp, msl = _cpaths()
    rep = _CorrectnessReport()
    rc = p4_dylib.v41_p4_run_correctness_and_canary_suite(abi, disp, msl, ctypes.byref(rep))
    print(
        f"\n[P4 Correctness] fp32_accum_rel_l2={rep.fp32_accum_rel_l2:.3e} | "
        f"oob_total={rep.oob_canary_violations} "
        f"(M=1:{rep.woa_m1_oob}, M=37:{rep.woa_m37_oob}, M=255:{rep.woa_m255_oob}, M=2048:{rep.woa_m2048_oob}, "
        f"all_ops_gm={rep.all_ops_gm_matrix_oob}/{rep.all_ops_gm_matrix_cases_tested} "
        f"[gm_rel={rep.max_rel_l2_gm_overrides:.3e}, gm_ulp={rep.max_bf16_ulp_gm_overrides}], "
        f"unaligned_n_gemv={rep.gemv_unaligned_n_oob}/{rep.gemv_unaligned_n_cases_tested} "
        f"[unaligned_rel={rep.max_rel_l2_gemv_unaligned_n:.3e}]) | "
        f"generic={rep.max_rel_l2_generic:.3e} wqa_wkv={rep.max_rel_l2_wqa_wkv:.3e} "
        f"wqb_10k={rep.max_rel_l2_wqb_rope_l0_10k:.3e} wqb_40k={rep.max_rel_l2_wqb_rope_l2_40k:.3e} "
        f"wqb_ms={rep.max_rel_l2_wqb_multiseq:.3e} woa={rep.max_rel_l2_woa_aq:.3e} "
        f"swiglu={rep.max_rel_l2_shared_swiglu:.3e} b1={rep.max_rel_l2_b1_gemv:.3e} "
        f"b23={rep.max_rel_l2_b2_b3_gemv:.3e}"
    )
    assert rc == 0 and rep.status == 0
    assert rep.oob_canary_violations == 0
    assert rep.woa_m1_oob == 0
    assert rep.woa_m37_oob == 0
    assert rep.woa_m255_oob == 0
    assert rep.woa_m2048_oob == 0
    assert rep.all_ops_gm_matrix_cases_tested == 82
    assert rep.all_ops_gm_matrix_oob == 0
    assert rep.max_rel_l2_gm_overrides <= 5e-4
    assert rep.max_bf16_ulp_gm_overrides <= 1
    assert rep.gemv_unaligned_n_cases_tested == 12
    assert rep.gemv_unaligned_n_oob == 0
    assert rep.max_rel_l2_gemv_unaligned_n <= 5e-4
    # FP32 matmul2d(bf16 x bf16 -> float) accumulator RelL2 vs FP64 strictly <= 1e-6!
    assert rep.fp32_accum_rel_l2 <= 1e-6
    # All BF16-rounded production ops exact or <= 1-tie-ULP noise
    assert rep.max_rel_l2_generic <= 1e-6
    assert rep.max_rel_l2_woa_aq <= 1e-6
    assert rep.max_rel_l2_shared_swiglu <= 1e-6
    assert rep.max_rel_l2_b1_gemv <= 1e-6
    assert rep.max_rel_l2_b2_b3_gemv <= 1e-6
    assert rep.max_rel_l2_wqa_wkv <= 5e-4
    assert rep.max_rel_l2_wqb_rope_l0_10k <= 5e-4
    assert rep.max_rel_l2_wqb_rope_l2_40k <= 5e-4
    assert rep.max_rel_l2_wqb_multiseq <= 5e-4


# ============================================================================
# 4. LIVE M5 ULTRA 3-REGIME PERFORMANCE BENCHMARKS
#    - B=1 Dense+Shared (6.487 GB, 240 causal MTL4 barriers): <= 7.3 ms
#    - B=256 Core-5 40L (BM=32/64 + Split-K): <= 35.93 ms
#    - M=4096 Core-5 40L Prefill (BM=64, 16 KB tg_pool bf16): >= 114.1 TF/s
# ============================================================================
def test_p4_live_m5_ultra_3regime_perf_targets(p4_dylib):
    abi, disp, msl = _cpaths()
    br = _BenchReport()
    rc = p4_dylib.v41_p4_run_perf_benchmark(abi, disp, msl, ctypes.byref(br))
    print(
        f"\n[P4 Perf] B=1 causal={br.b1_core5_causal_ms:.3f} ms ({br.b1_core5_causal_gbps:.1f} GB/s), "
        f"0-bar={br.b1_core5_0bar_ms:.3f} ms ({br.b1_core5_0bar_gbps:.1f} GB/s) | "
        f"B=256 Core-5={br.b256_core5_ms:.2f} ms ({br.b256_core5_tflops:.2f} TF/s) "
        f"[wqa={br.b256_wqa_wkv_ms:.2f}, wqb={br.b256_wqb_rope_ms:.2f}, woa={br.b256_woa_ms:.2f}, "
        f"wob={br.b256_wob_ms:.2f}, sw13={br.b256_shared_w13_ms:.2f}, sw2={br.b256_shared_w2_ms:.2f}] | "
        f"M=4096 Core-5={br.m4096_core5_ms:.2f} ms ({br.m4096_core5_tflops:.2f} TF/s)"
    )
    assert rc == 0 and br.status == 0
    assert br.b1_core5_causal_ms <= 7.3, f"B=1 Dense+Shared {br.b1_core5_causal_ms:.3f} ms > 7.3 ms locked v3 gate"
    assert br.b256_core5_ms <= 35.93, f"B=256 Core-5 {br.b256_core5_ms:.2f} ms > 35.93 ms locked v3 RT2 gate"
    assert br.m4096_core5_tflops >= 114.1, f"4K prefill {br.m4096_core5_tflops:.2f} TF/s < 114.1 TF/s locked v3 RT2 gate"


# ============================================================================
# 5. convert.py UNIT TESTS: 2D [32,32] SCALES, NO 32x BLOAT, NO BF16 wo_a,
#    EXACT MXFP8 vs BF16 SCOPE, & 10+ CALLSITE GUARDS
# ============================================================================
def test_convert_repack_weight_true_2d_mxfp8_scales_no_32x_bloat():
    from omlx.patches.deepseek_v41 import convert as conv_mod
    from omlx.patches.deepseek_v41.convert import (
        V41_NATIVE_2D_MXFP8_CALLSITE_GUARDS,
        expand_2d_mxfp8_scales_for_dequant,
        guard_mxfp8_2d_callsite,
        mxfp8_2d_scale_shape,
        repack_weight,
    )

    assert len(V41_NATIVE_2D_MXFP8_CALLSITE_GUARDS) >= 10
    # DEV-01 & DEV-18: NO 1d_mlx_compat bloat mode and NO unused dead symbols!
    assert not hasattr(conv_mod, "V41_VALID_MXFP8_SCALE_LAYOUTS")
    assert not hasattr(conv_mod, "V41_MXFP8_PROJECTION_SUFFIXES")
    assert not hasattr(conv_mod, "adapt_mxfp8_scales_for_callsite")

    N, K = 128, 64
    raw = (np.arange(N * K, dtype=np.uint32) % 120).astype(np.uint8).reshape(N, K)
    scale_2d = np.array([[120, 121], [119, 122], [118, 120], [121, 119]], dtype=np.uint8)
    assert scale_2d.shape == mxfp8_2d_scale_shape(N, K) == (4, 2)

    values, spec = repack_weight(raw, "F8_E4M3", scale_2d, "F8_E8M0")
    assert spec == {"bits": 8, "mode": "mxfp8", "scale_block_rows": 32, "scale_layout": "2d_32x32"}
    assert values["scales"].shape == (4, 2)  # True 2D! NOT (128, 2) 32x bloat!
    assert values["scales"].nbytes == 8  # 32x smaller than 256 B
    np.testing.assert_array_equal(np.asarray(values["scales"]), scale_2d)

    # Guard accepts 2D and rejects 32x-repeated 1D scales
    guard_mxfp8_2d_callsite(values["scales"], N, K, caller="test_p4")
    bloated_1d = np.repeat(scale_2d, 32, axis=0)
    with pytest.raises(ValueError, match="Expected native 2D MXFP8 scale shape"):
        guard_mxfp8_2d_callsite(bloated_1d, N, K, caller="test_p4")
    with pytest.raises(ValueError, match="Expected true 2D"):
        repack_weight(raw, "F8_E4M3", bloated_1d, "F8_E8M0")

    # Reject NaN E8M0 (0xFF)
    bad_scale = scale_2d.copy()
    bad_scale[0, 0] = 255
    with pytest.raises(ValueError, match="NaN E8M0"):
        repack_weight(raw, "F8_E4M3", bad_scale, "F8_E8M0")

    # Ephemeral force_dense=True still dequantizes identically to BF16 without returning bloated scales
    dense_vals, dense_spec = repack_weight(raw, "F8_E4M3", scale_2d, "F8_E8M0", force_dense=True)
    assert dense_spec is None
    assert set(dense_vals.keys()) == {"weight"}
    expanded = expand_2d_mxfp8_scales_for_dequant(scale_2d, N)
    expected_f32 = _decode_e4m3_np(raw) * np.ldexp(1.0, expanded.astype(np.int32) - 127).repeat(32, axis=1)
    expected_bf16 = mx.array(expected_f32).astype(mx.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(dense_vals["weight"].astype(mx.float32)),
        np.asarray(expected_bf16.astype(mx.float32)),
    )

    # MoE FP4 (bits=4) remains untouched (N, K//32)
    raw4 = np.arange(4 * 16, dtype=np.uint8).reshape(4, 16)
    sc4 = np.full((4, 1), 120, dtype=np.uint8)
    v4, s4 = repack_weight(raw4, "I8", sc4, "F8_E8M0")
    assert s4 == {"bits": 4, "mode": "mxfp4"}
    assert v4["scales"].shape == (4, 1)


def test_convert_iter_source_weights_drops_bf16_woa_and_enforces_bf16_scope(tmp_path):
    from omlx.patches.deepseek_v41.convert import convert, iter_source_weights

    src = tmp_path / "src_ckpt"
    src.mkdir()
    shard = src / "model-00001.safetensors"

    # Minimal realistic DeepSeek-V4.1 checkpoint subset:
    #   - wo_a (MXFP8 2D [32,32] -> must stay MXFP8, NOT dequantized to BF16!)
    #   - wq_a (MXFP8 2D [32,32])
    #   - compressor.wkv & indexer.wk (BF16 -> must stay BF16!)
    #   - head.weight (BF16 dense)
    wo_a_raw = np.full((64, 64), 0x38, dtype=np.uint8)
    wo_a_sc = np.full((2, 2), 120, dtype=np.uint8)
    wq_a_raw = np.full((64, 64), 0x38, dtype=np.uint8)
    wq_a_sc = np.full((2, 2), 121, dtype=np.uint8)
    comp_wkv = np.zeros((32, 64), dtype=np.uint16)  # BF16 raw bytes
    idx_wk = np.zeros((32, 64), dtype=np.uint16)
    head_w = np.zeros((32, 64), dtype=np.uint16)

    tensors = {
        "layers.0.attn.wo_a.weight": (wo_a_raw, "F8_E4M3"),
        "layers.0.attn.wo_a.scale": (wo_a_sc, "F8_E8M0"),
        "layers.0.attn.wq_a.weight": (wq_a_raw, "F8_E4M3"),
        "layers.0.attn.wq_a.scale": (wq_a_sc, "F8_E8M0"),
        "layers.2.attn.compressor.wkv.weight": (comp_wkv, "BF16"),
        "layers.2.attn.indexer.wk.weight": (idx_wk, "BF16"),
        "head.weight": (head_w, "BF16"),
    }
    _write_safetensors(shard, tensors)
    weight_map = {k: shard.name for k in tensors}
    config = {"model_type": "deepseek_v41", "n_routed_experts": 1}
    (src / "config.json").write_text(json.dumps(config))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    out_tensors = {}
    out_specs = {}
    for vals, specs in iter_source_weights(src, config, weight_map):
        out_tensors.update(vals)
        out_specs.update(specs)

    # wo_a MUST stay native 2D MXFP8 (no duplicate BF16 wo_a!)
    woa_key = "language_model.layers.0.attn.wo_a"
    assert woa_key in out_specs
    assert out_specs[woa_key]["mode"] == "mxfp8"
    assert out_specs[woa_key]["scale_block_rows"] == 32
    assert out_tensors[woa_key + ".weight"].dtype == mx.uint32
    assert out_tensors[woa_key + ".scales"].shape == (2, 2)

    # compressor.wkv & indexer.wk MUST stay BF16 (not in quantized specs)
    assert "language_model.layers.2.attn.compressor.wkv" not in out_specs
    assert "language_model.layers.2.attn.indexer.wk" not in out_specs
    assert out_tensors["language_model.layers.2.attn.compressor.wkv.weight"].dtype == mx.bfloat16

    # Reject BF16-scoped projection carrying MXFP8 scale
    bad_map = dict(weight_map)
    bad_map["layers.2.attn.compressor.wkv.scale"] = shard.name
    with pytest.raises(ValueError, match="BF16-scoped projection"):
        list(iter_source_weights(src, config, bad_map))

    # End-to-end convert() emits strict version=2 (DEV-01: un-updated v1 loaders fail fast
    # instead of silently misinterpreting native 2D [32,32] scales!) with 2d_32x32 + wo_a_mxfp8.
    dst = tmp_path / "mlx_out"
    convert(src, dst)
    out_cfg = json.loads((dst / "config.json").read_text())["omlx_deepseek_v41"]
    assert out_cfg["version"] == 2
    assert out_cfg["mxfp8_scale_layout"] == "2d_32x32"
    assert out_cfg["mxfp8_scale_block_rows"] == 32
    assert out_cfg["wo_a_mxfp8"] is True
    assert len(out_cfg["callsite_guards"]) >= 10

    # Verify loader rejects unsupported future versions (e.g. version=99) while accepting v1 & v2!
    from omlx.patches.deepseek_v41.loading import load

    bad_cfg = json.loads((dst / "config.json").read_text())
    bad_cfg["omlx_deepseek_v41"]["version"] = 99
    (dst / "config.json").write_text(json.dumps(bad_cfg))
    with pytest.raises(ValueError, match="Unsupported DeepSeek V4.1 converted checkpoint version"):
        load(dst)


# ============================================================================
# 6. decode_layer.py UNIT TESTS: ZERO +8u SIGN-WRAP BUGS & LIVE GPU VERIFY
# ============================================================================
def test_decode_layer_no_unguarded_plus8_sign_wrap_and_live_gpu_read_kv_run():
    from omlx.patches.deepseek_v41 import decode_layer as dl
    from omlx.patches.deepseek_v41.packed_attention import _READ

    src_text = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "decode_layer.py").read_text()
    # Ensure NO unguarded `uint(... + 8) << 23` or `uint(... + 8u) << 23` exists outside fast_sc/sc_u8 guard
    for lineno, line in enumerate(src_text.splitlines(), 1):
        if "<< 23" in line and ("+ 8" in line or "+8" in line):
            assert "sc_u8" in line, f"Unguarded +8 sign-wrap at decode_layer.py:{lineno}: {line}"

    # Compile & execute the ACTUAL _KV_RUN read_kv_run MSL function from decode_layer.py on M5 Ultra GPU!
    # Includes sc == 255 (DEV-18.4: MUST return NAN, NOT Inf!)
    test_scales = [0, 1, 10, 120, 246, 247, 248, 250, 254, 255]
    test_bytes = [0x00, 0x01, 0x08, 0x38, 0x80, 0xB8, 0x40, 0x7E]  # 0, 2^-9, 2^-6, 1.0, -0.0, -1.0, 2.0, 448.0
    n_rows = len(test_scales)
    dim = 128  # dim + dim//32 = 132 B (4-byte aligned, matching real dim=512 -> 528 B!)
    row_bytes = dim + dim // 32
    win_np = np.zeros((n_rows, row_bytes), dtype=np.uint8)
    for r, sc in enumerate(test_scales):
        for i, b in enumerate(test_bytes):
            win_np[r, i] = b
        win_np[r, dim] = sc

    kern = mx.fast.metal_kernel(
        name="test_p4_decode_layer_kv_run_overflow_safe",
        input_names=["window", "pooled"],
        output_names=["out"],
        header=_READ + "\n" + dl._HEADER + dl._KV_RUN,
        source=r"""
            const uint r = thread_position_in_grid.x;
            float vals[8];
            read_kv_run<8>(window, pooled, int(r), 0, 128, false, vals);
            for (int j = 0; j < 8; ++j) out[r * 8u + uint(j)] = vals[j];
        """,
    )
    out = kern(
        inputs=[mx.array(win_np.reshape(-1)), mx.zeros((64,), dtype=mx.uint8)],
        output_shapes=[(n_rows, 8)],
        output_dtypes=[mx.float32],
        grid=(n_rows, 1, 1),
        threadgroup=(1, 1, 1),
    )[0]
    mx.eval(out)
    got = np.asarray(out)

    for r, sc in enumerate(test_scales):
        for j, b in enumerate(test_bytes):
            actual = float(got[r, j])
            if sc == 255:
                assert math.isnan(actual), f"Expected NAN at sc=255, b=0x{b:02X}, got {actual}"
                continue
            ev = float(_decode_e4m3_np(np.array([b], dtype=np.uint8))[0])
            expected = 0.0 if ev == 0.0 else math.ldexp(ev, sc - 127)
            if math.isfinite(expected) and abs(expected) <= 3.4e38:
                assert not math.isnan(actual), f"0*Inf->NaN bug at sc={sc}, b=0x{b:02X}"
                if 0.0 < abs(expected) < 2.0**-126:
                    # True FP32 subnormal (< 2^-126): Apple GPU flushes subnormals to 0 (FTZ)
                    assert actual == 0.0 or actual == pytest.approx(expected, rel=1e-6, abs=0.0)
                else:
                    if expected != 0.0:
                        assert math.copysign(1.0, actual) == math.copysign(1.0, expected), (
                            f"Sign-wrap bug at sc={sc}, b=0x{b:02X}: got={actual} expected={expected}"
                        )
                    assert actual == pytest.approx(expected, rel=1e-6, abs=0.0), (
                        f"Mismatch at sc={sc}, b=0x{b:02X}: got={actual} expected={expected}"
                    )
            else:
                # True FP32 overflow -> +Inf / -Inf with CORRECT sign (never negative wrap!)
                assert math.isinf(actual) and math.copysign(1.0, actual) == math.copysign(1.0, expected), (
                    f"Overflow sign-wrap bug at sc={sc}, b=0x{b:02X}: got={actual} expected={expected}"
                )
