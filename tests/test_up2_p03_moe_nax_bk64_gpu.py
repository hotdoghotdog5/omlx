# SPDX-License-Identifier: MIT
"""GPU verification suite for UP2-P3 (strictly FIFO-executed on M5 Ultra).

Covers live MTL4Compiler PSO compilation, parameterized B2 base=120 + 14S2 escapes,
D3_bf2/bf4, splitless W2 BK=64, BM=8 (BK=32/64), BM=32 BK=32, BM64_tail64 NSG=8,
2x(BN=64)@BK=64, scan_scatter_gather_x_32tg + 48 KiB counts_32 zeroing,
fused combine+mhc_post_only, and Track A lossless bfloat x int8_t -> float.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

# Side-channel runtime flags matching moe/moe_c4_b2_pack.h
EXT_ENABLE_BM8 = 1 << 0
EXT_ENABLE_BM64_TAIL64 = 1 << 1
EXT_ENABLE_2BN64 = 1 << 2
EXT_USE_BM32_BK32 = 1 << 3
EXT_USE_D3_BF4 = 1 << 4
EXT_USE_BF16_I8_NAX = 1 << 5
EXT_FORCE_SCAN32 = 1 << 8
EXT_USE_BM8_BK64 = 1 << 9
EXT_USE_BF16_I8_BFSTAGE = 1 << 10


def _bind_up2_lib() -> tuple[ctypes.CDLL, object]:
    from tests.test_v3_p3_moe_c4_b2_nax import build_p3_dylib, load_p3_lib

    build_p3_dylib()
    lib = load_p3_lib()
    lib.v41_p3_select_optimal_b2_base.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8, ctypes.c_uint8,
    ]
    lib.v41_p3_select_optimal_b2_base.restype = ctypes.c_uint8
    lib.v41_p3_pack_w13_b2_sparse_dir_base.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_uint8,
    ]
    lib.v41_p3_pack_w13_b2_sparse_dir_base.restype = ctypes.c_uint64
    lib.v41_p3_pack_w2_b2_sparse_dir_base.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_uint8,
    ]
    lib.v41_p3_pack_w2_b2_sparse_dir_base.restype = ctypes.c_uint64
    lib.v41_p3_unpack_w2_b2_base.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8,
    ]
    lib.v41_p3_run_single_layer_up2.argtypes = [
        ctypes.c_void_p,  # ctx
        ctypes.c_uint32,  # num_experts
        ctypes.c_uint32,  # B
        ctypes.c_uint32,  # topk
        ctypes.c_uint8,   # scale_mode
        ctypes.c_uint8,   # c4_exp_base_w13
        ctypes.c_uint8,   # c4_exp_base_w2
        ctypes.c_uint32,  # ext_flags
        ctypes.c_uint32,  # two_bn64_min_nt_b
        ctypes.c_uint8,   # allow_direct_m16
        ctypes.c_uint8,   # unique_topk_per_tok
        ctypes.c_float,   # swiglu_limit
        ctypes.c_void_p,  # x_bf16
        ctypes.c_void_p,  # topk_ids
        ctypes.c_void_p,  # topk_w
        ctypes.c_void_p, ctypes.c_size_t,  # w13_tiles, bytes
        ctypes.c_void_p, ctypes.c_size_t,  # w13_csr, bytes
        ctypes.c_void_p, ctypes.c_size_t,  # w2_tiles, bytes
        ctypes.c_void_p, ctypes.c_size_t,  # w2_csr, bytes
        ctypes.c_void_p,  # shared_out_bf16
        ctypes.c_void_p,  # mhc_h_old_bf16
        ctypes.c_void_p,  # mhc_post_in
        ctypes.c_void_p,  # mhc_comb_in
        ctypes.c_void_p,  # out_bf16
        ctypes.c_void_p,  # out_mhc_h_new_bf16
        ctypes.c_void_p,  # out_counts32_u32
        ctypes.POINTER(ctypes.c_double),  # out_gpu_ms
    ]
    lib.v41_p3_run_single_layer_up2.restype = ctypes.c_int

    err = ctypes.create_string_buffer(2048)
    ctx = lib.v41_p3_create(str(METAL41_ROOT).encode("utf-8"), err, len(err))
    assert ctx, f"MTL4 compile failed: {err.value.decode()}"
    return lib, ctx


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def _rel_l2(got_u16: np.ndarray, ref_u16: np.ndarray) -> float:
    g = _bf16_u16_to_f32(got_u16).astype(np.float64)
    r = _bf16_u16_to_f32(ref_u16).astype(np.float64)
    denom = max(float(np.linalg.norm(r)), 1e-12)
    return float(np.linalg.norm(g - r) / denom)


def test_up2_p03_live_mtl4_compile_and_b2_base120_parity() -> None:
    """Verify live MTL4 compile, base=120 14S2 round-trip, and GPU parity across ALL UP2-P3 modes."""
    lib, ctx = _bind_up2_lib()
    try:
        assert lib.v41_p3_pso_count(ctx) == 31

        # 1. select_optimal_b2_base picks 120 for L36..L39.W2-shaped scales
        scales_120 = np.array([120, 121, 122, 123, 123, 123], dtype=np.uint8)
        assert int(lib.v41_p3_select_optimal_b2_base(scales_120.ctypes.data, scales_120.size, 119, 120)) == 120

        # 2. Pack small 4-expert B2 layer w/ W13 base=119 and W2 base=120 + extreme 14S2 escapes
        E, D, I, topk = 4, 5120, 2304, 2
        rng = np.random.default_rng(20261225)
        w1 = rng.integers(0, 256, size=(E, I, D // 2), dtype=np.uint8)
        w3 = rng.integers(0, 256, size=(E, I, D // 2), dtype=np.uint8)
        w2 = rng.integers(0, 256, size=(E, D, I // 2), dtype=np.uint8)
        s1 = rng.integers(119, 123, size=(E, I, D // 32), dtype=np.uint8)
        s3 = rng.integers(119, 123, size=(E, I, D // 32), dtype=np.uint8)
        s2 = rng.integers(120, 124, size=(E, D, I // 32), dtype=np.uint8)
        # Inject extreme 14S2 escapes (sc=0, 126, 244, 245) into Experts 0 (BM64_tail64), 2 (BM48), and 3 (BM32)
        s1[0, 0, 0] = 0
        s3[0, 1, 1] = 126
        s2[0, 0, 0] = 0
        s2[0, 1, 1] = 244
        s2[0, 2, 2] = 245
        # Expert 2 (42 rows -> BM48 bucket 3) and Expert 3 (24 rows -> BM32 bucket 2):
        # guarantees bf16_i8_f32 and bf16_i8_bfstage_guard execute Option-A 14S2 delta patching on GPU!
        s1[2, 0, 0] = 0
        s3[2, 1, 1] = 126
        s2[2, 0, 0] = 0
        s2[2, 1, 1] = 126
        s2[2, 2, 2] = 244
        s2[2, 3, 3] = 245
        s1[3, 0, 0] = 244
        s3[3, 1, 1] = 0
        s2[3, 0, 0] = 0
        s2[3, 1, 1] = 126
        s2[3, 2, 2] = 244
        s2[3, 3, 3] = 245

        t13 = np.zeros(E * 72 * 20 * 2080, dtype=np.uint32)
        t2 = np.zeros(E * 80 * 9 * 2080, dtype=np.uint32)
        c13_ptr, c13_sz = ctypes.c_void_p(), ctypes.c_size_t()
        c2_ptr, c2_sz = ctypes.c_void_p(), ctypes.c_size_t()
        esc13 = lib.v41_p3_pack_w13_b2_sparse_dir_base(
            E, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data,
            t13.ctypes.data, ctypes.byref(c13_ptr), ctypes.byref(c13_sz), 119,
        )
        esc2 = lib.v41_p3_pack_w2_b2_sparse_dir_base(
            E, w2.ctypes.data, s2.ctypes.data,
            t2.ctypes.data, ctypes.byref(c2_ptr), ctypes.byref(c2_sz), 120,
        )
        assert esc13 >= 6 and esc2 >= 11

        uw2 = np.zeros_like(w2)
        us2 = np.zeros_like(s2)
        lib.v41_p3_unpack_w2_b2_base(E, t2.ctypes.data, c2_ptr.value, uw2.ctypes.data, us2.ctypes.data, 120)
        assert np.array_equal(uw2, w2) and np.array_equal(us2, s2)

        try:
            # Build B=72 input so experts hit BM8, BM32, BM48, BM64, BM64_tail64 NSG=8, and scan_scatter_32tg!
            B = 72
            x_bf = _f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(B, D)).astype(np.float32))
            # Expert 0 gets >=66 rows (hits BM64_tail64 NSG=8), Expert 1 gets 6 rows (BM8), Expert 2 gets 36 (BM48/32)
            ids = np.zeros((B, topk), dtype=np.uint32)
            for b in range(B):
                if b < 66:
                    ids[b, 0], ids[b, 1] = 0, (1 if b < 6 else (2 if b < 42 else 3))
                else:
                    ids[b, 0], ids[b, 1] = 0, 2
            wts = np.full((B, topk), 0.5, dtype=np.float32)
            sh_out = _f32_to_bf16_u16(rng.normal(0.0, 0.01, size=(B, D)).astype(np.float32))

            def run_mode(flags: int, min_nt_b: int = 1, want_mhc: bool = False):
                out_bf = np.zeros((B, D), dtype=np.uint16)
                c32 = np.full(384 * 32, 0x5A5A5A5A, dtype=np.uint32)
                ms = ctypes.c_double(0.0)
                if want_mhc:
                    h_old = _f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(B, 4, D)).astype(np.float32))
                    post_in = np.full((B, 4), 1.0, dtype=np.float32)
                    comb_in = np.tile(np.eye(4, dtype=np.float32).reshape(16), (B, 1))
                    h_new = np.zeros_like(h_old)
                else:
                    h_old = post_in = comb_in = h_new = None
                rc = lib.v41_p3_run_single_layer_up2(
                    ctx, E, B, topk, 1, 119, 120,
                    flags, min_nt_b, 0, 0, 10.0,
                    x_bf.ctypes.data, ids.ctypes.data, wts.ctypes.data,
                    t13.ctypes.data, t13.nbytes, c13_ptr.value, c13_sz.value,
                    t2.ctypes.data, t2.nbytes, c2_ptr.value, c2_sz.value,
                    sh_out.ctypes.data,
                    h_old.ctypes.data if want_mhc else None,
                    post_in.ctypes.data if want_mhc else None,
                    comb_in.ctypes.data if want_mhc else None,
                    out_bf.ctypes.data,
                    h_new.ctypes.data if want_mhc else None,
                    c32.ctypes.data,
                    ctypes.byref(ms),
                )
                assert rc == 0, f"v41_p3_run_single_layer_up2 failed rc={rc} flags=0x{flags:x}"
                # Single 48 KiB counts_32 MUST be 100% zeroed by combine epilogue!
                assert np.all(c32 == 0), f"counts_32 not fully zeroed for flags=0x{flags:x}"
                return out_bf, h_new

            # Baseline: D3_bf2 + scan_scatter_32tg + BM8 + BM64_tail64 NSG=8
            ref_bf, _ = run_mode(EXT_ENABLE_BM8 | EXT_ENABLE_BM64_TAIL64 | EXT_FORCE_SCAN32)
            assert np.all(np.isfinite(_bf16_u16_to_f32(ref_bf)))

            # Verify D3_bf4, BM8 BK=64, BM32_BK32, 2xBN64@BK=64, bf16xi8 (w/ 14S2 escapes + bfstage fallback!)
            for name, flg in (
                ("d3_bf4", EXT_ENABLE_BM8 | EXT_ENABLE_BM64_TAIL64 | EXT_USE_D3_BF4),
                ("bm8_bk64", EXT_ENABLE_BM8 | EXT_USE_BM8_BK64 | EXT_ENABLE_BM64_TAIL64),
                ("bm32_bk32", EXT_ENABLE_BM8 | EXT_USE_BM32_BK32),
                ("2bn64_bk64", EXT_ENABLE_BM8 | EXT_ENABLE_BM64_TAIL64 | EXT_ENABLE_2BN64),
                ("bf16_i8_f32", EXT_ENABLE_BM8 | EXT_USE_BF16_I8_NAX),
                ("bf16_i8_bfstage_guard", EXT_ENABLE_BM8 | EXT_USE_BF16_I8_NAX | EXT_USE_BF16_I8_BFSTAGE),
            ):
                got_bf, _ = run_mode(flg, min_nt_b=1)
                rl2 = _rel_l2(got_bf, ref_bf)
                assert rl2 < 2e-2, f"{name} parity drift vs D3_bf2 baseline: rel_l2={rl2:.6f}"

            # Verify fused combine + mHC_post_only (identity comb, post=1 => h_new == h_old + out_bf)
            h_old = _f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(B, 4, D)).astype(np.float32))
            post_in = np.full((B, 4), 1.0, dtype=np.float32)
            comb_in = np.tile(np.eye(4, dtype=np.float32).reshape(16), (B, 1))
            h_new = np.zeros_like(h_old)
            out_dummy = np.zeros((B, D), dtype=np.uint16)
            ms = ctypes.c_double(0.0)
            rc = lib.v41_p3_run_single_layer_up2(
                ctx, E, B, topk, 1, 119, 120,
                EXT_ENABLE_BM8 | EXT_ENABLE_BM64_TAIL64 | EXT_FORCE_SCAN32, 1, 0, 0, 10.0,
                x_bf.ctypes.data, ids.ctypes.data, wts.ctypes.data,
                t13.ctypes.data, t13.nbytes, c13_ptr.value, c13_sz.value,
                t2.ctypes.data, t2.nbytes, c2_ptr.value, c2_sz.value,
                sh_out.ctypes.data,
                h_old.ctypes.data, post_in.ctypes.data, comb_in.ctypes.data,
                out_dummy.ctypes.data, h_new.ctypes.data, None, ctypes.byref(ms),
            )
            assert rc == 0
            want_h = _f32_to_bf16_u16(
                _bf16_u16_to_f32(h_old) + _bf16_u16_to_f32(ref_bf)[:, None, :]
            )
            assert _rel_l2(h_new, want_h) < 1e-2

            # Sub-check: BM64 (bucket 4, expert count=60 in [49..64]) + clean [120..123] W2 scales with w2_csr=None
            # (exercises the zero-CSR bfstage fast path BF_STAGE_NO_ESC=true across BM32/BM48/BM64 on GPU!)
            s2_clean = rng.integers(120, 124, size=(E, D, I // 32), dtype=np.uint8)
            t2_clean = np.zeros(E * 80 * 9 * 2080, dtype=np.uint32)
            c2_clean_ptr, c2_clean_sz = ctypes.c_void_p(), ctypes.c_size_t()
            esc2_clean = lib.v41_p3_pack_w2_b2_sparse_dir_base(
                E, w2.ctypes.data, s2_clean.ctypes.data,
                t2_clean.ctypes.data, ctypes.byref(c2_clean_ptr), ctypes.byref(c2_clean_sz), 120,
            )
            try:
                assert esc2_clean == 0
                B_c = 64
                x_c = _f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(B_c, D)).astype(np.float32))
                # Counts: Expert 0=60 (BM64 bucket 4), Expert 1=40 (BM48), Expert 2=24 (BM32), Expert 3=4 (BM8)
                ids_c = np.zeros((B_c, topk), dtype=np.uint32)
                for b in range(B_c):
                    ids_c[b, 0] = 0 if b < 60 else 1
                    ids_c[b, 1] = 1 if b < 36 else (2 if b < 60 else 3)
                wts_c = np.full((B_c, topk), 0.5, dtype=np.float32)
                sh_c = _f32_to_bf16_u16(rng.normal(0.0, 0.01, size=(B_c, D)).astype(np.float32))

                def run_clean_w2(flags: int):
                    out_c = np.zeros((B_c, D), dtype=np.uint16)
                    c32_c = np.full(384 * 32, 0x5A5A5A5A, dtype=np.uint32)
                    ms_c = ctypes.c_double(0.0)
                    rc_c = lib.v41_p3_run_single_layer_up2(
                        ctx, E, B_c, topk, 1, 119, 120,
                        flags, 1, 0, 0, 10.0,
                        x_c.ctypes.data, ids_c.ctypes.data, wts_c.ctypes.data,
                        t13.ctypes.data, t13.nbytes, c13_ptr.value, c13_sz.value,
                        t2_clean.ctypes.data, t2_clean.nbytes, None, 0,
                        sh_c.ctypes.data, None, None, None,
                        out_c.ctypes.data, None, c32_c.ctypes.data, ctypes.byref(ms_c),
                    )
                    assert rc_c == 0, f"clean w2_csr=None failed rc={rc_c} flags=0x{flags:x}"
                    assert np.all(c32_c == 0)
                    return out_c

                ref_c = run_clean_w2(EXT_ENABLE_BM8 | EXT_FORCE_SCAN32)
                f32_c = run_clean_w2(EXT_ENABLE_BM8 | EXT_USE_BF16_I8_NAX)
                bfs_c = run_clean_w2(EXT_ENABLE_BM8 | EXT_USE_BF16_I8_NAX | EXT_USE_BF16_I8_BFSTAGE)
                assert _rel_l2(f32_c, ref_c) < 2e-2
                assert _rel_l2(bfs_c, ref_c) < 2e-2
                assert _rel_l2(bfs_c, f32_c) < 1e-2
            finally:
                lib.v41_p3_free_buf(c2_clean_ptr)
        finally:
            lib.v41_p3_free_buf(c13_ptr)
            lib.v41_p3_free_buf(c2_ptr)
    finally:
        lib.v41_p3_destroy(ctx)
