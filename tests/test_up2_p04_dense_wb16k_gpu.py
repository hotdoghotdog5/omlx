# SPDX-License-Identifier: MIT
"""GPU verification suite for UP2-P4 (run strictly via FIFO queue on M5 Ultra)."""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = str(NATIVE_ROOT / "include" / "v41_metal41_abi.h")
DISP_H = str(NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h")
P4_METAL = str(NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal")


def _load_cdll() -> ctypes.CDLL:
    import sys

    build_dir = str(REPO_ROOT / "build")
    if build_dir not in sys.path:
        sys.path.insert(0, build_dir)
    import _v41_metal41_ext as ext  # type: ignore[import-not-found]

    assert ext is not None
    so_path = next((REPO_ROOT / "build").glob("_v41_metal41_ext*.so"))
    return ctypes.CDLL(str(so_path))


class V41P4CorrectnessReport(ctypes.Structure):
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


class V41P4Option3BReport(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("b4_wob_rel_l2", ctypes.c_double),
        ("b4_wob_max_ulp", ctypes.c_uint32),
        ("b4_dual_rel_l2", ctypes.c_double),
        ("b4_dual_max_ulp", ctypes.c_uint32),
        ("shared_w2_sk1_rel_l2", ctypes.c_double),
        ("shared_w2_sk1_dispatches", ctypes.c_uint32),
        ("inline_rope_gemv_b1_rel_l2", ctypes.c_double),
        ("inline_rope_gemv_bn_rel_l2", ctypes.c_double),
        ("inline_rope_nax_sk1_rel_l2", ctypes.c_double),
        ("inline_rope_nax_skn_rel_l2", ctypes.c_double),
        ("inline_rope_max_ulp", ctypes.c_uint32),
        ("oob_violations", ctypes.c_uint32),
    ]


class V41P4Up2VerifyReport(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("oob_violations", ctypes.c_uint32),
        ("done_nonzero_violations", ctypes.c_uint32),
        ("bw1_plain_launches", ctypes.c_uint32),
        ("bw1_plain_q_rel_l2", ctypes.c_double),
        ("bw1_plain_kv_rel_l2", ctypes.c_double),
        ("bw1_bypass_wasted_writes", ctypes.c_uint32),
        ("bw1_ap2_bytes_mismatched", ctypes.c_uint32),
        ("bw1_ap3_bytes_mismatched", ctypes.c_uint32),
        ("bw3_hnew_rel_l2", ctypes.c_double),
        ("bw3_x_rel_l2", ctypes.c_double),
        ("bw5_c256_m3_rel_l2", ctypes.c_double),
        ("bw5_b4_woa_rel_l2", ctypes.c_double),
        ("bw5_b4_swiglu_rel_l2", ctypes.c_double),
        ("bw5_b4_wqb_rel_l2", ctypes.c_double),
        ("wb16k_cases_tested", ctypes.c_uint32),
        ("wb16k_max_rel_l2", ctypes.c_double),
        ("swiglu_m37_tail_rel_l2", ctypes.c_double),
        ("bm24_72_96_max_rel_l2", ctypes.c_double),
        ("red8sg_max_rel_l2", ctypes.c_double),
    ]


def test_p4_gpu_compile_and_11_entry_abi_smoke() -> None:
    lib = _load_cdll()
    fn = lib.v41_p4_compile_and_verify_metal41
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    fn.restype = ctypes.c_int
    err_buf = ctypes.create_string_buffer(2048)
    rc = fn(ABI_H.encode(), DISP_H.encode(), P4_METAL.encode(), err_buf, len(err_buf))
    assert rc == 0, f"v41_p4_compile_and_verify_metal41 failed rc={rc}: {err_buf.value.decode(errors='replace')}"


def test_p4_gpu_exhaustive_fp8_decode_audit() -> None:
    lib = _load_cdll()

    class DecodeAuditResult(ctypes.Structure):
        _fields_ = [
            ("status", ctypes.c_int),
            ("finite_pairs_tested", ctypes.c_uint32),
            ("mismatches_all_0_254", ctypes.c_uint32),
            ("mismatches_tgbf16_10_246", ctypes.c_uint32),
            ("sign_wrap_errors_ge248", ctypes.c_uint32),
            ("zero_inf_nan_errors_ge247", ctypes.c_uint32),
            ("ftz_errors_sc0", ctypes.c_uint32),
            ("subnormal_ref_count_0_9", ctypes.c_uint32),
            ("subnormal_mismatch_count_0_9", ctypes.c_uint32),
        ]

    fn = lib.v41_p4_run_decode_audit
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(DecodeAuditResult)]
    fn.restype = ctypes.c_int
    res = DecodeAuditResult()
    rc = fn(ABI_H.encode(), DISP_H.encode(), P4_METAL.encode(), ctypes.byref(res))
    assert rc == 0 and res.status == 0
    assert res.mismatches_all_0_254 == 0
    assert res.mismatches_tgbf16_10_246 == 0
    assert res.sign_wrap_errors_ge248 == 0
    assert res.zero_inf_nan_errors_ge247 == 0
    assert res.ftz_errors_sc0 == 0


def test_p4_gpu_correctness_and_canary_suite() -> None:
    lib = _load_cdll()
    fn = lib.v41_p4_run_correctness_and_canary_suite
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(V41P4CorrectnessReport)]
    fn.restype = ctypes.c_int
    rep = V41P4CorrectnessReport()
    rc = fn(ABI_H.encode(), DISP_H.encode(), P4_METAL.encode(), ctypes.byref(rep))
    assert rc == 0 and rep.status == 0, f"correctness suite failed rc={rc} status={rep.status}"
    assert rep.oob_canary_violations == 0
    assert rep.all_ops_gm_matrix_oob == 0
    assert rep.gemv_unaligned_n_oob == 0
    assert rep.woa_m1_oob == 0 and rep.woa_m37_oob == 0
    assert rep.woa_m255_oob == 0 and rep.woa_m2048_oob == 0


def test_p4_gpu_option3b_verify() -> None:
    lib = _load_cdll()
    fn = lib.v41_p4_run_option3b_verify
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(V41P4Option3BReport)]
    fn.restype = ctypes.c_int
    rep = V41P4Option3BReport()
    rc = fn(ABI_H.encode(), DISP_H.encode(), P4_METAL.encode(), ctypes.byref(rep))
    assert rc == 0 and rep.status == 0, f"option3b verify failed rc={rc} status={rep.status}"
    assert rep.oob_violations == 0
    assert rep.b4_wob_rel_l2 < 1e-2
    assert rep.b4_dual_rel_l2 < 1e-2
    assert rep.shared_w2_sk1_rel_l2 < 1e-2
    assert rep.inline_rope_gemv_b1_rel_l2 < 1e-2
    assert rep.inline_rope_gemv_bn_rel_l2 < 1e-2
    assert rep.inline_rope_nax_sk1_rel_l2 < 1e-2
    assert rep.inline_rope_nax_skn_rel_l2 < 1e-2


def test_p4_gpu_up2_p04_verify() -> None:
    lib = _load_cdll()
    fn = lib.v41_p4_run_up2_p04_verify
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(V41P4Up2VerifyReport)]
    fn.restype = ctypes.c_int
    rep = V41P4Up2VerifyReport()
    rc = fn(ABI_H.encode(), DISP_H.encode(), P4_METAL.encode(), ctypes.byref(rep))
    assert rc == 0 and rep.status == 0, (
        f"up2_p04 verify failed rc={rc} status={rep.status} "
        f"oob={rep.oob_violations} done_nz={rep.done_nonzero_violations} "
        f"bw1_q={rep.bw1_plain_q_rel_l2:.3e} bw1_kv={rep.bw1_plain_kv_rel_l2:.3e} "
        f"bypass={rep.bw1_bypass_wasted_writes} ap2={rep.bw1_ap2_bytes_mismatched} ap3={rep.bw1_ap3_bytes_mismatched} "
        f"bw3_h={rep.bw3_hnew_rel_l2:.3e} bw3_x={rep.bw3_x_rel_l2:.3e} "
        f"c256={rep.bw5_c256_m3_rel_l2:.3e} woa={rep.bw5_b4_woa_rel_l2:.3e} "
        f"sw={rep.bw5_b4_swiglu_rel_l2:.3e} wqb={rep.bw5_b4_wqb_rel_l2:.3e} "
        f"wb16k={rep.wb16k_cases_tested}:{rep.wb16k_max_rel_l2:.3e} "
        f"m37_tail={rep.swiglu_m37_tail_rel_l2:.3e} bm={rep.bm24_72_96_max_rel_l2:.3e} red8={rep.red8sg_max_rel_l2:.3e}"
    )
    assert rep.oob_violations == 0
    assert rep.done_nonzero_violations == 0
    assert rep.bw1_plain_launches == 3
    assert rep.bw1_plain_q_rel_l2 < 1e-2
    assert rep.bw1_plain_kv_rel_l2 < 2e-2
    assert rep.bw1_bypass_wasted_writes == 0
    assert rep.bw1_ap2_bytes_mismatched == 0
    assert rep.bw1_ap3_bytes_mismatched == 0
    assert rep.bw3_hnew_rel_l2 < 1e-2
    assert rep.bw3_x_rel_l2 < 1e-2
    assert rep.bw5_c256_m3_rel_l2 < 1e-2
    assert rep.bw5_b4_woa_rel_l2 < 1e-2
    assert rep.bw5_b4_swiglu_rel_l2 < 1e-2
    assert rep.bw5_b4_wqb_rel_l2 < 1e-2
    assert rep.wb16k_cases_tested == 9
    assert rep.wb16k_max_rel_l2 < 1e-2
    assert rep.swiglu_m37_tail_rel_l2 < 1e-2
    assert rep.bm24_72_96_max_rel_l2 < 1e-2
    assert rep.red8sg_max_rel_l2 < 1e-2
