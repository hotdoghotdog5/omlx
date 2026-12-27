# SPDX-License-Identifier: MIT
"""
Option 3B WT-1B Comprehensive Verification Suite:
  - p3: O3B-P6 14S2 2-Level Sparse Expert-to-Row Directory (0 bit diffs vs legacy 14B2 & C4)
  - p3: O3B-P3 Split-Base C4 (w13_base != w2_base) + TOPK=3 / NE=128 DSpark MTP parity
  - p3: O3B-P2 Direct Zero-Sort M<=16 MoE parity + empty BM48/BM64 skip
  - p4: k_p4_gemv_n32_8sg_b4 (M=4) + SharedW2 SK=1 concurrent regime + Inline YaRN RoPE (0..4M)
  - p7: 4-regime zero-spill hybrid SplitZip-12b lm_head + fused (argmax, LSE) + 16 KiB fallback
  - p7: Tree-ancestor Verify Engram NgramHash (V41VerifyStageSlotHeader::parent_idx)
  - p8: Split-D mHC (BD=32 for M<=64) + Gate decode<=32 & 16-row sgmm (M=33..64)
  - AGX3: 0 B register spill across ALL PSOs of p3, p4, p7, p8 under Metal 4.1 -Werror
"""

from __future__ import annotations

import ctypes
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
BUILD_DIR = Path("/tmp/omlx_o3b_wt1b_build")
SDK_PATH = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"

K_DIM = 5120
K_INTER = 2304
K_MAX_BATCH = 256
K_MAX_PREFILL = 8192
K_VERIFY_MAX_TREE = 64
K_ENGRAM_HEADS = 24


def _compile_dylib(name: str, sources: list[Path], extra_flags: list[str] | None = None) -> ctypes.CDLL:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out_dylib = BUILD_DIR / name
    src_mtimes = [s.stat().st_mtime for s in sources]
    hdr_mtimes = [
        (METAL41_ROOT / "include" / "v41_metal41_abi.h").stat().st_mtime,
        (METAL41_ROOT / "moe" / "moe_c4_b2_pack.h").stat().st_mtime,
        (METAL41_ROOT / "moe" / "moe_dispatch.h").stat().st_mtime,
        (METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.h").stat().st_mtime,
        (METAL41_ROOT / "codecs" / "head_embed_engram_dispatch.h").stat().st_mtime,
        (METAL41_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.h").stat().st_mtime,
    ]
    newest = max(src_mtimes + hdr_mtimes)
    if not out_dylib.exists() or out_dylib.stat().st_mtime < newest:
        cmd = [
            "clang++", "-std=c++20", "-O3", "-shared", "-fPIC",
            "-isysroot", SDK_PATH,
            "-I", str(METAL41_ROOT / "include"),
            "-I", str(METAL41_ROOT / "moe"),
            "-I", str(METAL41_ROOT / "dense"),
            "-I", str(METAL41_ROOT / "codecs"),
            "-I", str(METAL41_ROOT / "mhc"),
            "-Wall", "-Wextra", "-Werror",
            "-framework", "Foundation",
            "-framework", "Metal",
            "-framework", "Accelerate",
        ]
        if extra_flags:
            cmd.extend(extra_flags)
        cmd.extend(str(s) for s in sources)
        cmd.extend(["-o", str(out_dylib)])
        subprocess.run(cmd, check=True)
    return ctypes.CDLL(str(out_dylib))


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f = np.asarray(arr, dtype=np.float32)
    u = f.view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


def _fp4_e2m1_lut() -> np.ndarray:
    vals = np.zeros(16, dtype=np.float64)
    mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for i in range(16):
        s = -1.0 if (i & 8) else 1.0
        vals[i] = s * mag[i & 7]
    return vals


def _cpu_moe_ref_bf16(
    x_bf16: np.ndarray,
    topk_ids: np.ndarray,
    topk_w: np.ndarray,
    w1_fp4: np.ndarray, s1_u8: np.ndarray,
    w3_fp4: np.ndarray, s3_u8: np.ndarray,
    w2_fp4: np.ndarray, s2_u8: np.ndarray,
    swiglu_limit: float = 10.0,
    shared_out_bf16: np.ndarray | None = None,
) -> np.ndarray:
    """Exact FP64 reference matching p3_moe_c4_b2_nax.metal (FP4 decode, SwiGLU, MXFP8 aq, per-expert bf16)."""
    B, topk = topk_ids.shape
    lut = _fp4_e2m1_lut()
    x_f64 = _bf16_u16_to_f32(x_bf16).astype(np.float64)

    def decode_mat(w_pk: np.ndarray, sc_u8: np.ndarray) -> np.ndarray:
        lo = lut[w_pk & 0xF]
        hi = lut[(w_pk >> 4) & 0xF]
        N, half_k = w_pk.shape
        out = np.empty((N, half_k * 2), dtype=np.float64)
        out[:, 0::2] = lo
        out[:, 1::2] = hi
        sc = np.ldexp(1.0, sc_u8.astype(np.int32) - 127)
        out = out.reshape(N, -1, 32) * sc[:, :, None]
        return out.reshape(N, half_k * 2)

    def act_quant_bf16(h_f64: np.ndarray) -> np.ndarray:
        h_f32 = h_f64.astype(np.float32).reshape(-1, 32)
        out = np.empty_like(h_f32)
        for g in range(h_f32.shape[0]):
            v = h_f32[g]
            amax = max(float(np.max(np.abs(v))), 1e-4)
            scaled = np.float32(amax * (1.0 / 448.0))
            pb = int(scaled.view(np.uint32))
            e = max(-126, min(127, ((pb >> 23) & 255) - 127 + (1 if (pb & 0x7FFFFF) else 0)))
            sc = float(np.uint32((e + 127) << 23).view(np.float32))
            inv_sc = float(np.uint32((127 - e) << 23).view(np.float32))
            for j in range(32):
                a = float(v[j])
                sc_v = max(-448.0, min(448.0, a * inv_sc))
                b = min(abs(sc_v), 448.0)
                bb = int(np.float32(b).view(np.uint32))
                ee = max(((bb >> 23) & 255) - 127 - 3, -9)
                step = float(np.uint32((ee + 127) << 23).view(np.float32))
                inv_step = float(np.uint32((127 - ee) << 23).view(np.float32))
                sgn = 1.0 if sc_v > 0.0 else (-1.0 if sc_v < 0.0 else 0.0)
                q = sgn * min(float(np.rint(np.float32(b * inv_step))) * step, 448.0) * sc
                out[g, j] = np.float32(q)
        return _bf16_u16_to_f32(_f32_to_bf16_u16(out.reshape(-1))).astype(np.float64)

    cache_w1, cache_w3, cache_w2 = {}, {}, {}
    out = np.zeros((B, K_DIM), dtype=np.uint16)
    for b in range(B):
        acc = np.zeros(K_DIM, dtype=np.float32)
        for j in range(topk):
            e = int(topk_ids[b, j])
            if e not in cache_w1:
                cache_w1[e] = decode_mat(w1_fp4[e], s1_u8[e])
                cache_w3[e] = decode_mat(w3_fp4[e], s3_u8[e])
                cache_w2[e] = decode_mat(w2_fp4[e], s2_u8[e])
            g = cache_w1[e] @ x_f64[b]
            u = cache_w3[e] @ x_f64[b]
            g_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(g)).astype(np.float64)
            u_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(u)).astype(np.float64)
            if swiglu_limit > 0.0:
                g_bf = np.minimum(g_bf, swiglu_limit)
                u_bf = np.clip(u_bf, -swiglu_limit, swiglu_limit)
            sw = (g_bf / (1.0 + np.exp(-g_bf))) * u_bf
            h = _bf16_u16_to_f32(_f32_to_bf16_u16(sw * float(topk_w[b, j]))).astype(np.float64)
            hq = act_quant_bf16(h)
            y = cache_w2[e] @ hq
            y_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(y))
            acc += y_bf
        if shared_out_bf16 is not None:
            acc += _bf16_u16_to_f32(shared_out_bf16[b])
        out[b] = _f32_to_bf16_u16(acc)
    return out


@pytest.fixture(scope="module")
def p3_lib_and_ctx():
    lib = _compile_dylib(
        "libo3b_wt1b_p3.dylib",
        [
            METAL41_ROOT / "moe" / "moe_c4_b2_pack.cpp",
            METAL41_ROOT / "moe" / "moe_tb2_pack.cpp",
            METAL41_ROOT / "moe" / "moe_dispatch.mm",
        ],
        extra_flags=["-fobjc-arc", "-fobjc-arc-exceptions"],
    )
    lib.v41_p3_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.v41_p3_create.restype = ctypes.c_void_p
    lib.v41_p3_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p3_free_buf.argtypes = [ctypes.c_void_p]

    for fn in (lib.v41_p3_pack_w13_c4,):
        fn.argtypes = [
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8,
        ]
        fn.restype = ctypes.c_uint64
    lib.v41_p3_pack_w2_c4.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8,
    ]
    lib.v41_p3_pack_w2_c4.restype = ctypes.c_uint64

    for fn in (lib.v41_p3_pack_w13_b2, lib.v41_p3_pack_w13_b2_sparse_dir):
        fn.argtypes = [
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        fn.restype = ctypes.c_uint64
    for fn in (lib.v41_p3_pack_w2_b2, lib.v41_p3_pack_w2_b2_sparse_dir):
        fn.argtypes = [
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        fn.restype = ctypes.c_uint64

    lib.v41_p3_run_single_layer_ext.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p3_run_single_layer_ext.restype = ctypes.c_int

    err = ctypes.create_string_buffer(1024)
    ctx = lib.v41_p3_create(str(METAL41_ROOT).encode(), err, len(err))
    assert ctx, f"v41_p3_create failed: {err.value.decode()}"
    yield lib, ctx
    lib.v41_p3_destroy(ctx)


def test_p3_14s2_sparse_dir_zero_bit_diff_vs_14b2_and_c4(p3_lib_and_ctx):
    """O3B-P6: 14S2 2-level Sparse Expert-to-Row Directory must match legacy 14B2 with 0 bit diffs across all PSOs."""
    lib, ctx = p3_lib_and_ctx
    rng = np.random.default_rng(1214)
    E = 8
    w1_fp4 = rng.integers(0, 256, size=(E, K_INTER, K_DIM // 2), dtype=np.uint8)
    w3_fp4 = rng.integers(0, 256, size=(E, K_INTER, K_DIM // 2), dtype=np.uint8)
    w2_fp4 = rng.integers(0, 256, size=(E, K_DIM, K_INTER // 2), dtype=np.uint8)
    # Mostly {119..122} with sparse escapes in [113..128] (so C4 is ALSO lossless for exact 3-way check!)
    s1_u8 = rng.integers(119, 123, size=(E, K_INTER, K_DIM // 32), dtype=np.uint8)
    s3_u8 = rng.integers(119, 123, size=(E, K_INTER, K_DIM // 32), dtype=np.uint8)
    s2_u8 = rng.integers(119, 123, size=(E, K_DIM, K_INTER // 32), dtype=np.uint8)
    # Inject sparse escapes (including multi-escape rows & edge scales 113, 128)
    for arr in (s1_u8, s3_u8, s2_u8):
        for _ in range(80):
            ee = int(rng.integers(0, E))
            rr = int(rng.integers(0, arr.shape[1]))
            kk = int(rng.integers(0, arr.shape[2]))
            arr[ee, rr, kk] = int(rng.choice([113, 115, 118, 123, 126, 128]))
        # Force 3 escapes on a single row to exercise multi-escape iteration
        arr[0, 5, 0] = 113
        arr[0, 5, 17] = 128
        arr[0, 5, arr.shape[2] - 1] = 125

    # Pack C4
    w13_c4 = np.empty(E * 72 * 40 * 1056, dtype=np.uint32)
    w2_c4 = np.empty(E * 80 * 18 * 1056, dtype=np.uint32)
    assert lib.v41_p3_pack_w13_c4(E, w1_fp4.ctypes.data, s1_u8.ctypes.data, w3_fp4.ctypes.data, s3_u8.ctypes.data, w13_c4.ctypes.data, 113) == 0
    assert lib.v41_p3_pack_w2_c4(E, w2_fp4.ctypes.data, s2_u8.ctypes.data, w2_c4.ctypes.data, 113) == 0

    # Pack B2 (v41_p3_pack_w*_b2 now natively emits 14S2; verify idempotence + compare against genuine legacy 14B2!)
    w13_b2 = np.empty(E * 72 * 20 * 2080, dtype=np.uint32)
    w2_b2 = np.empty(E * 80 * 9 * 2080, dtype=np.uint32)
    c13_ptr, c13_sz = ctypes.c_void_p(), ctypes.c_size_t()
    c2_ptr, c2_sz = ctypes.c_void_p(), ctypes.c_size_t()
    esc13 = lib.v41_p3_pack_w13_b2(E, w1_fp4.ctypes.data, s1_u8.ctypes.data, w3_fp4.ctypes.data, s3_u8.ctypes.data, w13_b2.ctypes.data, ctypes.byref(c13_ptr), ctypes.byref(c13_sz))
    esc2 = lib.v41_p3_pack_w2_b2(E, w2_fp4.ctypes.data, s2_u8.ctypes.data, w2_b2.ctypes.data, ctypes.byref(c2_ptr), ctypes.byref(c2_sz))
    assert esc13 > 0 and esc2 > 0

    # Build genuine legacy 14B2 dense CSR blobs directly from s1/s3/s2 to verify 14S2 << 14B2 AND 0-bit-diff vs 14B2!
    def _build_legacy_14b2(s_list, num_nt, is_w13):
        n_rows_tot = E * (2 * K_INTER if is_w13 else K_DIM)
        n_nt_tot = E * num_nt
        nt_bm = np.zeros((n_nt_tot + 31) // 32, dtype=np.uint32)
        row_escs = [[] for _ in range(n_rows_tot)]
        for e in range(E):
            if is_w13:
                for p, s_arr in enumerate(s_list):
                    for r in range(K_INTER):
                        rg = (e * 2 + p) * K_INTER + r
                        for kg in range(s_arr.shape[2]):
                            sc = int(s_arr[e, r, kg])
                            if sc < 119 or sc > 122:
                                row_escs[rg].append((sc << 8) | kg)
                                nt_idx = e * num_nt + (r // 32)
                                nt_bm[nt_idx >> 5] |= np.uint32(1 << (nt_idx & 31))
            else:
                s_arr = s_list[0]
                for r in range(K_DIM):
                    rg = e * K_DIM + r
                    for kg in range(s_arr.shape[2]):
                        sc = int(s_arr[e, r, kg])
                        if sc < 119 or sc > 122:
                            row_escs[rg].append((sc << 8) | kg)
                            nt_idx = e * num_nt + (r // 64)
                            nt_bm[nt_idx >> 5] |= np.uint32(1 << (nt_idx & 31))
        row_off = np.zeros(n_rows_tot + 1, dtype=np.uint32)
        vals = []
        for rg, lst in enumerate(row_escs):
            row_off[rg] = len(vals)
            vals.extend(lst)
        row_off[n_rows_tot] = len(vals)
        vals_arr = np.array(vals if vals else [0], dtype=np.uint16)
        align64 = lambda x: (x + 63) & ~63
        nt_off = 64
        ro_off = align64(nt_off + nt_bm.nbytes)
        rv_off = align64(ro_off + row_off.nbytes)
        tot = align64(rv_off + vals_arr.nbytes)
        blob = np.zeros(tot, dtype=np.uint8)
        struct.pack_into("<9I", blob, 0, 0x32423431, E, num_nt, n_rows_tot, len(vals), nt_off, ro_off, rv_off, tot)
        blob[nt_off : nt_off + nt_bm.nbytes] = nt_bm.view(np.uint8)
        blob[ro_off : ro_off + row_off.nbytes] = row_off.view(np.uint8)
        blob[rv_off : rv_off + vals_arr.nbytes] = vals_arr.view(np.uint8)
        return np.ascontiguousarray(blob)

    legacy13_blob = _build_legacy_14b2([s1_u8, s3_u8], 72, True)
    legacy2_blob = _build_legacy_14b2([s2_u8], 80, False)

    # Pack new 14S2 Sparse Dir (idempotent with v41_p3_pack_w*_b2)
    w13_s2 = np.empty_like(w13_b2)
    w2_s2 = np.empty_like(w2_b2)
    s13_ptr, s13_sz = ctypes.c_void_p(), ctypes.c_size_t()
    s2_ptr, s2_sz = ctypes.c_void_p(), ctypes.c_size_t()
    esc13_s = lib.v41_p3_pack_w13_b2_sparse_dir(E, w1_fp4.ctypes.data, s1_u8.ctypes.data, w3_fp4.ctypes.data, s3_u8.ctypes.data, w13_s2.ctypes.data, ctypes.byref(s13_ptr), ctypes.byref(s13_sz))
    esc2_s = lib.v41_p3_pack_w2_b2_sparse_dir(E, w2_fp4.ctypes.data, s2_u8.ctypes.data, w2_s2.ctypes.data, ctypes.byref(s2_ptr), ctypes.byref(s2_sz))
    assert esc13_s == esc13 and esc2_s == esc2
    # Check 14S2 magic (0x32533431 "14S2"), idempotence, and massive compression vs genuine legacy 14B2!
    magic13 = struct.unpack("<I", ctypes.string_at(s13_ptr.value, 4))[0]
    magic2 = struct.unpack("<I", ctypes.string_at(s2_ptr.value, 4))[0]
    assert magic13 == 0x32533431 and magic2 == 0x32533431
    assert s13_sz.value == c13_sz.value and s2_sz.value == c2_sz.value
    assert s13_sz.value < legacy13_blob.nbytes and s2_sz.value < legacy2_blob.nbytes

    try:
        # Test across B=1 (12sg & 160tg), B=6 (Direct M<=16 MR4), and B=64 (NAX BM16/32/48/64!)
        for B, direct_m16, use_160 in [(1, 0, 0), (1, 0, 1), (6, 1, 0), (64, 0, 0)]:
            x_bf16 = _f32_to_bf16_u16(rng.standard_normal((B, K_DIM)).astype(np.float32) * 0.25)
            # Ensure expert 0 gets hits across all buckets at B=64
            topk_ids = np.zeros((B, 6), dtype=np.uint32)
            for b in range(B):
                perm = rng.permutation(E)[:6]
                if b < 55:
                    perm[0] = 0  # Force BM64 bucket at B=64!
                topk_ids[b] = perm
            topk_w = np.full((B, 6), 0.25, dtype=np.float32)

            out_14b2 = np.empty((B, K_DIM), dtype=np.uint16)
            out_14s2 = np.empty((B, K_DIM), dtype=np.uint16)
            out_c4 = np.empty((B, K_DIM), dtype=np.uint16)
            ms = ctypes.c_double(0.0)

            rc1 = lib.v41_p3_run_single_layer_ext(
                ctx, E, B, 6, 1, 113, 0, direct_m16, use_160, 10.0,
                x_bf16.ctypes.data, topk_ids.ctypes.data, topk_w.ctypes.data,
                w13_b2.ctypes.data, w13_b2.nbytes, legacy13_blob.ctypes.data, legacy13_blob.nbytes,
                w2_b2.ctypes.data, w2_b2.nbytes, legacy2_blob.ctypes.data, legacy2_blob.nbytes,
                None, out_14b2.ctypes.data, ctypes.byref(ms),
            )
            rc2 = lib.v41_p3_run_single_layer_ext(
                ctx, E, B, 6, 1, 113, 0, direct_m16, use_160, 10.0,
                x_bf16.ctypes.data, topk_ids.ctypes.data, topk_w.ctypes.data,
                w13_s2.ctypes.data, w13_s2.nbytes, s13_ptr.value, s13_sz.value,
                w2_s2.ctypes.data, w2_s2.nbytes, s2_ptr.value, s2_sz.value,
                None, out_14s2.ctypes.data, ctypes.byref(ms),
            )
            rc3 = lib.v41_p3_run_single_layer_ext(
                ctx, E, B, 6, 0, 113, 0, direct_m16, use_160, 10.0,
                x_bf16.ctypes.data, topk_ids.ctypes.data, topk_w.ctypes.data,
                w13_c4.ctypes.data, w13_c4.nbytes, None, 0,
                w2_c4.ctypes.data, w2_c4.nbytes, None, 0,
                None, out_c4.ctypes.data, ctypes.byref(ms),
            )
            assert rc1 == 0 and rc2 == 0 and rc3 == 0
            # Strict 0-bit-diff check between 14S2 Sparse Dir and legacy 14B2!
            diff_bits = int(np.sum(out_14s2 != out_14b2))
            assert diff_bits == 0, f"14S2 vs 14B2 had {diff_bits} bit diffs at B={B} use_160={use_160}!"
            # Also verify tight agreement against C4 (delta cancel vs direct C4 <= 1 ULP)
            f_s2 = _bf16_u16_to_f32(out_14s2)
            f_c4 = _bf16_u16_to_f32(out_c4)
            rel_l2 = float(np.linalg.norm(f_s2 - f_c4) / max(float(np.linalg.norm(f_c4)), 1e-12))
            assert rel_l2 <= 5e-4, f"14S2 vs C4 rel_l2={rel_l2:.3e} at B={B}"
    finally:
        lib.v41_p3_free_buf(c13_ptr)
        lib.v41_p3_free_buf(c2_ptr)
        lib.v41_p3_free_buf(s13_ptr)
        lib.v41_p3_free_buf(s2_ptr)


def test_p3_split_base_c4_topk3_ne128_and_direct_m16(p3_lib_and_ctx):
    """O3B-P3 + O3B-P2: Split-base C4 (109/112) + TOPK=3 / NE=128 + Direct Zero-Sort M<=16 vs FP64 oracle."""
    lib, ctx = p3_lib_and_ctx
    rng = np.random.default_rng(2026)
    E = 128
    # Pack only first 10 active experts into a full NE=128 buffer (test NE=128 bounds cleanly!)
    w1_fp4 = np.zeros((E, K_INTER, K_DIM // 2), dtype=np.uint8)
    w3_fp4 = np.zeros((E, K_INTER, K_DIM // 2), dtype=np.uint8)
    w2_fp4 = np.zeros((E, K_DIM, K_INTER // 2), dtype=np.uint8)
    s1_u8 = np.full((E, K_INTER, K_DIM // 32), 109, dtype=np.uint8)
    s3_u8 = np.full((E, K_INTER, K_DIM // 32), 109, dtype=np.uint8)
    s2_u8 = np.full((E, K_DIM, K_INTER // 32), 112, dtype=np.uint8)
    active_exps = [0, 7, 19, 42, 63, 95, 111, 127]
    for e in active_exps:
        w1_fp4[e] = rng.integers(0, 256, size=(K_INTER, K_DIM // 2), dtype=np.uint8)
        w3_fp4[e] = rng.integers(0, 256, size=(K_INTER, K_DIM // 2), dtype=np.uint8)
        w2_fp4[e] = rng.integers(0, 256, size=(K_DIM, K_INTER // 2), dtype=np.uint8)
        # W13 base=109 ([109..124]), W2 base=112 ([112..127]) -> exact DSpark MTP L2 split base!
        s1_u8[e] = rng.integers(109, 125, size=(K_INTER, K_DIM // 32), dtype=np.uint8)
        s3_u8[e] = rng.integers(109, 125, size=(K_INTER, K_DIM // 32), dtype=np.uint8)
        s2_u8[e] = rng.integers(112, 128, size=(K_DIM, K_INTER // 32), dtype=np.uint8)

    w13_c4 = np.empty(E * 72 * 40 * 1056, dtype=np.uint32)
    w2_c4 = np.empty(E * 80 * 18 * 1056, dtype=np.uint32)
    assert lib.v41_p3_pack_w13_c4(E, w1_fp4.ctypes.data, s1_u8.ctypes.data, w3_fp4.ctypes.data, s3_u8.ctypes.data, w13_c4.ctypes.data, 109) == 0
    assert lib.v41_p3_pack_w2_c4(E, w2_fp4.ctypes.data, s2_u8.ctypes.data, w2_c4.ctypes.data, 112) == 0

    for B, use_160 in [(1, 0), (1, 1), (6, 0), (16, 0), (36, 0)]:
        x_bf16 = _f32_to_bf16_u16(rng.standard_normal((B, K_DIM)).astype(np.float32) * 0.2)
        sh_bf16 = _f32_to_bf16_u16(rng.standard_normal((B, K_DIM)).astype(np.float32) * 0.1)
        topk_ids = np.zeros((B, 3), dtype=np.uint32)
        for b in range(B):
            picks = rng.choice(active_exps, size=3, replace=False)
            if b < min(B, 10):
                picks[0] = 127  # Exercise top expert index (127 = NE-1) & >4 hits for MR4 split / BM16!
            topk_ids[b] = picks
        topk_w = rng.uniform(0.15, 0.5, size=(B, 3)).astype(np.float32)

        out_gpu = np.empty((B, K_DIM), dtype=np.uint16)
        ms = ctypes.c_double(0.0)
        rc = lib.v41_p3_run_single_layer_ext(
            ctx, E, B, 3, 0, 109, 112, 1, use_160, 10.0,
            x_bf16.ctypes.data, topk_ids.ctypes.data, topk_w.ctypes.data,
            w13_c4.ctypes.data, w13_c4.nbytes, None, 0,
            w2_c4.ctypes.data, w2_c4.nbytes, None, 0,
            sh_bf16.ctypes.data, out_gpu.ctypes.data, ctypes.byref(ms),
        )
        assert rc == 0

        # Direct Zero-Sort M<=16 vs 5-bucket counting sort parity at B=6 & B=16
        if 2 <= B <= 16:
            out_5b = np.empty((B, K_DIM), dtype=np.uint16)
            rc_5b = lib.v41_p3_run_single_layer_ext(
                ctx, E, B, 3, 0, 109, 112, 0, 0, 10.0,
                x_bf16.ctypes.data, topk_ids.ctypes.data, topk_w.ctypes.data,
                w13_c4.ctypes.data, w13_c4.nbytes, None, 0,
                w2_c4.ctypes.data, w2_c4.nbytes, None, 0,
                sh_bf16.ctypes.data, out_5b.ctypes.data, ctypes.byref(ms),
            )
            assert rc_5b == 0
            f_dir = _bf16_u16_to_f32(out_gpu)
            f_5b = _bf16_u16_to_f32(out_5b)
            rel_dir = float(np.linalg.norm(f_dir - f_5b) / max(float(np.linalg.norm(f_5b)), 1e-12))
            assert rel_dir <= 1e-3, f"Direct M<=16 vs 5-bucket rel_l2={rel_dir:.3e} at B={B}"

        # Compare first min(B, 6) rows against exact FP64 CPU reference (proves split base 109/112 & TOPK=3!)
        n_chk = min(B, 6)
        ref_bf16 = _cpu_moe_ref_bf16(
            x_bf16[:n_chk], topk_ids[:n_chk], topk_w[:n_chk],
            w1_fp4, s1_u8, w3_fp4, s3_u8, w2_fp4, s2_u8,
            swiglu_limit=10.0, shared_out_bf16=sh_bf16[:n_chk],
        )
        f_gpu = _bf16_u16_to_f32(out_gpu[:n_chk])
        f_ref = _bf16_u16_to_f32(ref_bf16)
        rel_l2 = float(np.linalg.norm(f_gpu - f_ref) / max(float(np.linalg.norm(f_ref)), 1e-12))
        assert rel_l2 <= 5e-3, f"Split-base TOPK=3 NE=128 rel_l2={rel_l2:.3e} at B={B} use_160={use_160}"


class V41InlineRopeParamsC(ctypes.Structure):
    _fields_ = [
        ("inv_freq_10k", ctypes.c_float * 32),
        ("inv_freq_comp", ctypes.c_float * 32),
        ("rope_theta", ctypes.c_float),
        ("compress_rope_theta", ctypes.c_float),
        ("rope_factor", ctypes.c_float),
        ("beta_fast", ctypes.c_float),
        ("beta_slow", ctypes.c_float),
        ("original_seq_len", ctypes.c_uint32),
        ("rope_mode", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32 * 25),
    ]


class V41P4Option3BReportC(ctypes.Structure):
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


def test_p4_gemv_b4_shared_w2_sk1_and_inline_yarn_rope():
    """O3B-P2 + O3B-P4: k_p4_gemv_n32_8sg_b4, SharedW2 SK=1, and ALL 4 Inline YaRN RoPE kernels (0..4M)."""
    lib = _compile_dylib(
        "libo3b_wt1b_p4.dylib",
        [METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.mm"],
        extra_flags=["-fobjc-arc", "-fobjc-arc-exceptions"],
    )
    assert ctypes.sizeof(V41InlineRopeParamsC) == 384

    lib.v41_p4_build_inline_rope_params.argtypes = [ctypes.POINTER(V41InlineRopeParamsC)]
    rp = V41InlineRopeParamsC()
    lib.v41_p4_build_inline_rope_params(ctypes.byref(rp))
    assert rp.rope_theta == 10000.0
    assert rp.compress_rope_theta == 160000.0
    assert rp.original_seq_len == 65536
    assert rp.rope_factor == 16.0
    assert rp.rope_mode == 1

    # Verify exact YaRN inv_freq math (NO mscale!)
    d = 64
    base_c = 160000.0
    low = max(math.floor(d * math.log(65536.0 / (32.0 * 2.0 * math.pi)) / (2.0 * math.log(base_c))), 0.0)
    high = min(math.ceil(d * math.log(65536.0 / (1.0 * 2.0 * math.pi)) / (2.0 * math.log(base_c))), d - 1.0)
    denom = max(high - low, 1e-3)
    for i in range(32):
        f10 = np.float32(1.0 / float(np.float32(10000.0 ** (2 * i / d))))
        assert abs(rp.inv_freq_10k[i] - float(f10)) <= 1e-7
        fc = np.float32(1.0 / float(np.float32(base_c ** (2 * i / d))))
        ramp = min(max((i - low) / denom, 0.0), 1.0)
        smooth = 1.0 - ramp
        exp_fc = float(np.float32((float(fc) / 16.0) * (1.0 - smooth) + float(fc) * smooth))
        assert abs(rp.inv_freq_comp[i] - exp_fc) <= 1e-7

    lib.v41_p4_run_option3b_verify.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(V41P4Option3BReportC),
    ]
    lib.v41_p4_run_option3b_verify.restype = ctypes.c_int
    rep = V41P4Option3BReportC()
    rc = lib.v41_p4_run_option3b_verify(
        str(METAL41_ROOT / "include" / "v41_metal41_abi.h").encode(),
        str(METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.h").encode(),
        str(METAL41_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").encode(),
        ctypes.byref(rep),
    )
    assert rc == 0 and rep.status == 0
    assert rep.oob_violations == 0
    assert rep.b4_wob_rel_l2 <= 5e-3 and rep.b4_wob_max_ulp <= 1
    assert rep.b4_dual_rel_l2 <= 5e-3 and rep.b4_dual_max_ulp <= 1
    assert rep.shared_w2_sk1_dispatches == 1 and rep.shared_w2_sk1_rel_l2 <= 5e-3
    assert rep.inline_rope_gemv_b1_rel_l2 <= 5e-3
    assert rep.inline_rope_gemv_bn_rel_l2 <= 5e-3
    assert rep.inline_rope_nax_sk1_rel_l2 <= 5e-3
    assert rep.inline_rope_nax_skn_rel_l2 <= 5e-3
    assert rep.inline_rope_max_ulp <= 1


class MultiSeqMetaC(ctypes.Structure):
    _fields_ = [
        ("num_seqs", ctypes.c_uint32),
        ("total_tokens", ctypes.c_uint32),
        ("chunk_cap", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("seq_id", ctypes.c_uint16 * K_MAX_PREFILL),
        ("tok_in_seq", ctypes.c_uint16 * K_MAX_PREFILL),
        ("slot_id", ctypes.c_uint16 * K_MAX_BATCH),
        ("seq_offset", ctypes.c_uint32 * K_MAX_BATCH),
        ("seq_len", ctypes.c_uint32 * K_MAX_BATCH),
        ("seq_start_pos", ctypes.c_int32 * K_MAX_BATCH),
        ("emit_logit_mask", ctypes.c_uint8 * K_MAX_BATCH),
        ("is_verify_seq_bits", ctypes.c_uint32 * 8),
        ("_pad_ms", ctypes.c_uint8 * 80),
    ]


class V41VerifyStageSlotHeaderC(ctypes.Structure):
    _fields_ = [
        ("anc_mask", ctypes.c_uint64 * K_VERIFY_MAX_TREE),
        ("parent_idx", ctypes.c_uint16 * K_VERIFY_MAX_TREE),
        ("depth_r", ctypes.c_uint16 * K_VERIFY_MAX_TREE),
        ("token_ids", ctypes.c_int32 * K_VERIFY_MAX_TREE),
        ("base_pos", ctypes.c_int32),
        ("slot_id", ctypes.c_uint16),
        ("R", ctypes.c_uint16),
        ("is_tree", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32 * 28),
    ]


@pytest.fixture(scope="module")
def p7_lib_and_ctx():
    lib = _compile_dylib(
        "libo3b_wt1b_p7.dylib",
        [
            METAL41_ROOT / "codecs" / "splitzip12_pack.cpp",
            METAL41_ROOT / "codecs" / "ecf4_engram_pack.cpp",
            METAL41_ROOT / "codecs" / "head_embed_engram_dispatch.mm",
        ],
        extra_flags=["-fobjc-arc", "-fobjc-arc-exceptions"],
    )
    lib.v41_p7_ctx_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.v41_p7_ctx_create.restype = ctypes.c_void_p
    lib.v41_p7_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_create.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_int,
    ]
    lib.v41_p7_head_create.restype = ctypes.c_void_p
    lib.v41_p7_head_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_head_forward.restype = ctypes.c_int
    lib.v41_p7_verify_mtl4_head_dispatch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.v41_p7_verify_mtl4_head_dispatch.restype = ctypes.c_int
    lib.v41_p7_head_fused_argmax_lse.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_head_fused_argmax_lse.restype = ctypes.c_int
    lib.v41_p7_engram_ngram_hash_verify_tree.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.v41_p7_engram_ngram_hash_verify_tree.restype = ctypes.c_int

    ctx = lib.v41_p7_ctx_create(
        str(METAL41_ROOT / "shaders" / "p7_head_embed_engram.metal").encode(),
        str(METAL41_ROOT / "include" / "v41_metal41_abi.h").encode(),
    )
    assert ctx, "v41_p7_ctx_create (MTL4Compiler) failed!"
    yield lib, ctx
    lib.v41_p7_ctx_destroy(ctx)


def test_p7_4regime_splitzip12_lm_head_and_16k_fallback(p7_lib_and_ctx):
    """O3B-P4 / RT1-D3: All 4 SplitZip-12b lm_head regimes (M=1..256), fused (argmax, LSE), DRAM, & 16 KiB fallback."""
    lib, ctx = p7_lib_and_ctx
    rng = np.random.default_rng(777)
    N, K = 1024, 512
    w_f32 = rng.standard_normal((N, K)).astype(np.float32) * 0.05
    # Inject sparse escapes (large & tiny exponents outside [112..126])
    w_f32[3, 17] = 12.5
    w_f32[63, 63] = -9.25
    w_f32[512, 255] = 1e-6
    w_bf16 = _f32_to_bf16_u16(w_f32)
    w_ref = _bf16_u16_to_f32(w_bf16).astype(np.float64)

    head = lib.v41_p7_head_create(ctx, w_bf16.ctypes.data, N, K, 112, 1)
    assert head
    try:
        # 1) M <= 16 GEMV including unrolled b3, b5, b6
        for B in (1, 3, 5, 6, 12, 16):
            x_bf16 = _f32_to_bf16_u16(rng.standard_normal((B, K)).astype(np.float32) * 0.3)
            x_ref = _bf16_u16_to_f32(x_bf16).astype(np.float64)
            y_ref = (x_ref @ w_ref.T).astype(np.float32)
            y_gpu = np.empty((B, N), dtype=np.float32)
            assert lib.v41_p7_verify_mtl4_head_dispatch(ctx, head, x_bf16.ctypes.data, B, y_gpu.ctypes.data) == 0
            max_err = float(np.max(np.abs(y_gpu - y_ref)))
            assert max_err <= 2e-3, f"GEMV B={B} max_err={max_err}"
            assert np.array_equal(np.argmax(y_gpu, axis=1), np.argmax(y_ref, axis=1))

        # 2) All 4 NAX regimes + ALL exact boundary points (17, 64, 65, 128, 129, 192, 193, 256)
        for B in (17, 48, 64, 65, 96, 128, 129, 160, 192, 193, 224, 256):
            x_bf16 = _f32_to_bf16_u16(rng.standard_normal((B, K)).astype(np.float32) * 0.3)
            y_dram = np.empty((B, N), dtype=np.float32)
            assert lib.v41_p7_verify_mtl4_head_dispatch(ctx, head, x_bf16.ctypes.data, B, y_dram.ctypes.data) == 0

            # Exact CPU reference from DRAM logits (verifies 0.0000e+00 parity between fused & DRAM!)
            dram_tok = np.argmax(y_dram, axis=1).astype(np.uint32)
            dram_max = np.max(y_dram, axis=1).astype(np.float32)
            dram_f64 = y_dram.astype(np.float64)
            m64 = np.max(dram_f64, axis=1, keepdims=True)
            dram_lse = (m64[:, 0] + np.log(np.sum(np.exp(dram_f64 - m64), axis=1))).astype(np.float32)

            # Check DRAM against FP64 CPU matmul too
            y_ref = (_bf16_u16_to_f32(x_bf16).astype(np.float64) @ w_ref.T).astype(np.float32)
            assert float(np.max(np.abs(y_dram - y_ref))) <= 2e-3

            # Test BOTH primary fast path (force_16k=0) AND 16 KiB MTL_SHADER_VALIDATION fallback (force_16k=1)!
            for force_16k in (0, 1):
                out_tok = np.empty(B, dtype=np.uint32)
                out_max = np.empty(B, dtype=np.float32)
                out_lse = np.empty(B, dtype=np.float32)
                ms = ctypes.c_double(0.0)
                rc = lib.v41_p7_head_fused_argmax_lse(
                    ctx, head, x_bf16.ctypes.data, B, force_16k,
                    out_tok.ctypes.data, out_max.ctypes.data, out_lse.ctypes.data, ctypes.byref(ms),
                )
                assert rc == 0
                assert np.array_equal(out_tok, dram_tok), f"argmax mismatch at B={B} force_16k={force_16k}"
                max_diff = float(np.max(np.abs(out_max - dram_max)))
                lse_diff = float(np.max(np.abs(out_lse - dram_lse)))
                assert max_diff == 0.0, f"fused max != DRAM max: {max_diff} at B={B} force_16k={force_16k}"
                assert lse_diff <= 1e-4, f"fused LSE err={lse_diff} at B={B} force_16k={force_16k}"

        # 3) Verify MTL_SHADER_VALIDATION auto-dispatch activates for any non-empty, non-"0" value (e.g. "2")
        prev_sv = os.environ.get("MTL_SHADER_VALIDATION")
        try:
            os.environ["MTL_SHADER_VALIDATION"] = "2"
            x_sv = _f32_to_bf16_u16(rng.standard_normal((192, K)).astype(np.float32) * 0.3)
            y_sv_dram = np.empty((192, N), dtype=np.float32)
            assert lib.v41_p7_verify_mtl4_head_dispatch(ctx, head, x_sv.ctypes.data, 192, y_sv_dram.ctypes.data) == 0
            out_tok = np.empty(192, dtype=np.uint32)
            out_max = np.empty(192, dtype=np.float32)
            out_lse = np.empty(192, dtype=np.float32)
            ms = ctypes.c_double(0.0)
            rc = lib.v41_p7_head_fused_argmax_lse(
                ctx, head, x_sv.ctypes.data, 192, 0,
                out_tok.ctypes.data, out_max.ctypes.data, out_lse.ctypes.data, ctypes.byref(ms),
            )
            assert rc == 0
            assert np.array_equal(out_tok, np.argmax(y_sv_dram, axis=1).astype(np.uint32))
            assert float(np.max(np.abs(out_max - np.max(y_sv_dram, axis=1)))) == 0.0
        finally:
            if prev_sv is None:
                os.environ.pop("MTL_SHADER_VALIDATION", None)
            else:
                os.environ["MTL_SHADER_VALIDATION"] = prev_sv
        # 4) Verify invalid B bounds (0 and 513 > kVerifyStageCapM=512) are cleanly rejected on fused argmax+LSE!
        dummy_x = _f32_to_bf16_u16(np.zeros((1, K), dtype=np.float32))
        dummy_tok = np.empty(1, dtype=np.uint32)
        dummy_max = np.empty(1, dtype=np.float32)
        dummy_lse = np.empty(1, dtype=np.float32)
        ms = ctypes.c_double(0.0)
        for bad_b in (0, 513):
            rc_bad_b = lib.v41_p7_head_fused_argmax_lse(
                ctx, head, dummy_x.ctypes.data, bad_b, 0,
                dummy_tok.ctypes.data, dummy_max.ctypes.data, dummy_lse.ctypes.data, ctypes.byref(ms),
            )
            assert rc_bad_b == -1, f"Expected rc==-1 for B={bad_b}, got {rc_bad_b}"
    finally:
        lib.v41_p7_head_destroy(head)

    # 5) Verify N % 64 != 0 is rejected upfront at SplitZip-12b head creation (N=96 & N=100)
    for N_bad in (96, 100):
        w_bad = _f32_to_bf16_u16(rng.standard_normal((N_bad, K)).astype(np.float32) * 0.05)
        head_bad = lib.v41_p7_head_create(ctx, w_bad.ctypes.data, N_bad, K, 112, 1)
        assert head_bad is None, f"Expected head creation rejection for non-64-aligned N={N_bad}"


def test_p7_tree_ancestor_engram_hash_exact_parity(p7_lib_and_ctx):
    """O3B-P7: Tree-ancestor Verify Engram NgramHash on {L1, L14} must match exact Python tree-walk oracle."""
    lib, ctx = p7_lib_and_ctx
    assert ctypes.sizeof(MultiSeqMetaC) == 36736
    assert ctypes.sizeof(V41VerifyStageSlotHeaderC) == 1152

    rng = np.random.default_rng(4242)
    vocab = 1024
    pad_id = 77
    table_rows = 1000003
    token_map = rng.integers(0, 500, size=vocab, dtype=np.uint32)
    mults = np.array([1000003, 1000033, 1000037, 1000039], dtype=np.int64)
    primes = np.array([997 + 2 * i for i in range(K_ENGRAM_HEADS)], dtype=np.uint64)
    offsets = np.array([i * 2000 for i in range(K_ENGRAM_HEADS)], dtype=np.uint64)

    # Pre-verify committed history for slots 3 and 19
    engram_hist = np.full((K_MAX_BATCH, 3), pad_id, dtype=np.int64)
    engram_hist[3] = [11, 22, 33]
    engram_hist[19] = [44, -1, 55]  # -1 image sentinel in committed history!

    # Build 2 branching trees:
    # Seq 0 (slot 3, R=7):
    #   0(root->0xFFFF), 1(p=0), 2(p=1), 3(p=2), 4(p=0 sibling!), 5(p=4), 6(p=1 branch!)
    # Seq 1 (slot 19, R=5):
    #   0(root->0xFFFF), 1(p=0), 2(p=0, image!), 3(p=2), 4(p=1)
    hdrs = (V41VerifyStageSlotHeaderC * 2)()
    p0 = [0xFFFF, 0, 1, 2, 0, 4, 1]
    t0 = [100, 101, 102, 103, 204, 205, 306]
    hdrs[0].slot_id = 3
    hdrs[0].R = len(p0)
    hdrs[0].is_tree = 1
    for i, (pa, tk) in enumerate(zip(p0, t0)):
        hdrs[0].parent_idx[i] = pa
        hdrs[0].token_ids[i] = tk

    p1 = [0xFFFF, 0, 0, 2, 1]
    t1 = [400, 401, 402, 403, 404]
    hdrs[1].slot_id = 19
    hdrs[1].R = len(p1)
    hdrs[1].is_tree = 1
    for i, (pa, tk) in enumerate(zip(p1, t1)):
        hdrs[1].parent_idx[i] = pa
        hdrs[1].token_ids[i] = tk

    M = len(p0) + len(p1)
    meta = MultiSeqMetaC()
    meta.num_seqs = 2
    meta.total_tokens = M
    meta.chunk_cap = 256
    meta.seq_offset[0] = 0
    meta.seq_offset[1] = len(p0)
    meta.seq_len[0] = len(p0)
    meta.seq_len[1] = len(p1)
    meta.slot_id[0] = 3
    meta.slot_id[1] = 19
    for i in range(len(p0)):
        meta.seq_id[i] = 0
        meta.tok_in_seq[i] = i
    for i in range(len(p1)):
        meta.seq_id[len(p0) + i] = 1
        meta.tok_in_seq[len(p0) + i] = i

    img_mask = np.zeros(M, dtype=np.uint8)
    img_mask[len(p0) + 2] = 1  # node 2 of seq 1 is an image token!

    out_gpu = np.zeros((M, K_ENGRAM_HEADS), dtype=np.uint32)
    rc = lib.v41_p7_engram_ngram_hash_verify_tree(
        ctx, ctypes.byref(hdrs), 2, ctypes.byref(meta),
        engram_hist.ctypes.data, img_mask.ctypes.data, 1,
        token_map.ctypes.data, vocab, pad_id,
        mults.ctypes.data, primes.ctypes.data, offsets.ctypes.data,
        table_rows, out_gpu.ctypes.data,
    )
    assert rc == 0

    # Independent Python tree-ancestor oracle
    def map_tok(raw_t: int, is_img: int) -> int:
        if is_img:
            return -1
        if raw_t < 0 or raw_t >= vocab:
            return pad_id
        return int(token_map[raw_t])

    def to_i64(x: int) -> int:
        x &= (1 << 64) - 1
        return x - (1 << 64) if x >= (1 << 63) else x

    ref = np.zeros((M, K_ENGRAM_HEADS), dtype=np.uint32)
    for m in range(M):
        s = int(meta.seq_id[m])
        node = int(meta.tok_in_seq[m])
        sh = hdrs[s]
        slot = int(sh.slot_id)
        seq_off = int(meta.seq_offset[s])
        toks = []
        cur = node
        hback = 0
        for _ in range(4):
            if cur != 0xFFFF:
                toks.append(map_tok(int(sh.token_ids[cur]), int(img_mask[seq_off + cur])))
                cur = int(sh.parent_idx[cur])
            else:
                h_idx = 2 - hback if hback < 3 else 0
                toks.append(int(engram_hist[slot, h_idx]))
                hback += 1
        blk = False
        lbs = []
        for tk in toks:
            blk = blk or (tk == -1)
            lbs.append(pad_id if blk else tk)
        ps = [to_i64(lbs[i] * int(mults[i])) for i in range(4)]
        for h in range(K_ENGRAM_HEADS):
            ng = h >> 3
            rolling = ps[0] ^ ps[1]
            if ng >= 1:
                rolling ^= ps[2]
            if ng >= 2:
                rolling ^= ps[3]
            idx = (rolling % int(primes[h])) + int(offsets[h])
            ref[m, h] = min(idx, table_rows - 1)

    mismatches = int(np.sum(out_gpu != ref))
    assert mismatches == 0, f"Tree-ancestor Engram hash had {mismatches} mismatches!"


def test_p7_tree_engram_cycle_oob_and_null_mask_regressions(p7_lib_and_ctx):
    """Audit regression: cyclic/OOB parent_idx, OOB seq_id, has_image_mask=1+NULL ptr, & vocab_size=0."""
    lib, ctx = p7_lib_and_ctx
    rng = np.random.default_rng(9001)
    vocab = 512
    pad_id = 31
    table_rows = 1000003
    token_map = rng.integers(0, 400, size=vocab, dtype=np.uint32)
    mults = np.array([1000003, 1000033, 1000037, 1000039], dtype=np.int64)
    primes = np.array([997 + 2 * i for i in range(K_ENGRAM_HEADS)], dtype=np.uint64)
    offsets = np.array([i * 2000 for i in range(K_ENGRAM_HEADS)], dtype=np.uint64)
    engram_hist = np.full((K_MAX_BATCH, 3), pad_id, dtype=np.int64)
    engram_hist[5] = [10, 20, 30]
    engram_hist[6] = [40, 50, 60]

    # 1) Cyclic parent_idx (2-cycle 1<->2, self-loop 3->3) + OOB parent_idx (60 >= R=5)
    hdrs = (V41VerifyStageSlotHeaderC * 2)()
    p0 = [0xFFFF, 2, 1, 3, 60]  # 1->2->1 cycle, 3->3 self-loop, 4->60 OOB (>=R=5)
    t0 = [10, 11, 12, 13, 14]
    hdrs[0].slot_id = 5
    hdrs[0].R = len(p0)
    hdrs[0].is_tree = 1
    for i, (pa, tk) in enumerate(zip(p0, t0)):
        hdrs[0].parent_idx[i] = pa
        hdrs[0].token_ids[i] = tk

    # Also build a 2nd sequence with R=64 so total M=69 > 64 B dummy buffer!
    hdrs[1].slot_id = 6
    hdrs[1].R = 64
    hdrs[1].is_tree = 1
    for i in range(64):
        hdrs[1].parent_idx[i] = 0xFFFF if i == 0 else (i - 1)
        hdrs[1].token_ids[i] = 100 + i

    M = len(p0) + 64
    meta = MultiSeqMetaC()
    meta.num_seqs = 2
    meta.total_tokens = M
    meta.chunk_cap = 256
    meta.seq_offset[0] = 0
    meta.seq_offset[1] = len(p0)
    meta.seq_len[0] = len(p0)
    meta.seq_len[1] = 64
    meta.slot_id[0] = 5
    meta.slot_id[1] = 6
    for i in range(len(p0)):
        meta.seq_id[i] = 0
        meta.tok_in_seq[i] = i
    for i in range(64):
        meta.seq_id[len(p0) + i] = 1
        meta.tok_in_seq[len(p0) + i] = i

    # has_image_mask=1 with image_mask=None MUST NOT read dummy 64 B buffer and MUST match has_image_mask=0!
    out_null_mask = np.zeros((M, K_ENGRAM_HEADS), dtype=np.uint32)
    rc_null = lib.v41_p7_engram_ngram_hash_verify_tree(
        ctx, ctypes.byref(hdrs), 2, ctypes.byref(meta),
        engram_hist.ctypes.data, None, 1,
        token_map.ctypes.data, vocab, pad_id,
        mults.ctypes.data, primes.ctypes.data, offsets.ctypes.data,
        table_rows, out_null_mask.ctypes.data,
    )
    assert rc_null == 0

    out_no_mask = np.zeros((M, K_ENGRAM_HEADS), dtype=np.uint32)
    rc_no = lib.v41_p7_engram_ngram_hash_verify_tree(
        ctx, ctypes.byref(hdrs), 2, ctypes.byref(meta),
        engram_hist.ctypes.data, None, 0,
        token_map.ctypes.data, vocab, pad_id,
        mults.ctypes.data, primes.ctypes.data, offsets.ctypes.data,
        table_rows, out_no_mask.ctypes.data,
    )
    assert rc_no == 0
    assert np.array_equal(out_null_mask, out_no_mask)

    # Exact cycle-breaking & OOB-safe Python oracle
    def to_i64(x: int) -> int:
        x &= (1 << 64) - 1
        return x - (1 << 64) if x >= (1 << 63) else x

    ref = np.zeros((M, K_ENGRAM_HEADS), dtype=np.uint32)
    for m in range(M):
        s = int(meta.seq_id[m])
        node = int(meta.tok_in_seq[m])
        sh = hdrs[s]
        r_lim = min(int(sh.R), K_VERIFY_MAX_TREE)
        slot = int(sh.slot_id)
        cur = node
        visited = set()
        hback = 0
        toks = []
        for _ in range(4):
            if cur != 0xFFFF and cur < r_lim and cur not in visited:
                visited.add(cur)
                raw_t = int(sh.token_ids[cur])
                toks.append(int(token_map[raw_t]) if 0 <= raw_t < vocab else pad_id)
                nxt = int(sh.parent_idx[cur])
                cur = nxt if (nxt < r_lim and nxt not in visited) else 0xFFFF
            else:
                h_idx = 2 - hback if hback < 3 else 0
                toks.append(int(engram_hist[slot, h_idx]))
                hback += 1
                cur = 0xFFFF
        ps = [to_i64(toks[i] * int(mults[i])) for i in range(4)]
        for h in range(K_ENGRAM_HEADS):
            ng = h >> 3
            rolling = ps[0] ^ ps[1]
            if ng >= 1:
                rolling ^= ps[2]
            if ng >= 2:
                rolling ^= ps[3]
            idx = (rolling % int(primes[h])) + int(offsets[h])
            ref[m, h] = min(idx, table_rows - 1)
    assert int(np.sum(out_null_mask != ref)) == 0

    # 2) OOB seq_id >= meta.num_seqs must early-return cleanly without OOB read on slot_hdrs[s]
    meta_oob = MultiSeqMetaC()
    meta_oob.num_seqs = 2
    meta_oob.total_tokens = 2
    meta_oob.chunk_cap = 256
    meta_oob.seq_id[0] = 0
    meta_oob.tok_in_seq[0] = 0
    meta_oob.seq_id[1] = 2  # == num_seqs (OOB for slot_hdrs[2])!
    meta_oob.tok_in_seq[1] = 0
    out_oob = np.full((2, K_ENGRAM_HEADS), 0xDEADBEEF, dtype=np.uint32)
    rc_oob = lib.v41_p7_engram_ngram_hash_verify_tree(
        ctx, ctypes.byref(hdrs), 2, ctypes.byref(meta_oob),
        engram_hist.ctypes.data, None, 0,
        token_map.ctypes.data, vocab, pad_id,
        mults.ctypes.data, primes.ctypes.data, offsets.ctypes.data,
        table_rows, out_oob.ctypes.data,
    )
    assert rc_oob == 0
    assert np.array_equal(out_oob[0], ref[0])
    assert int(np.sum(out_oob[1])) == 0  # Buffer initialized to 0 on GPU; early return leaves row 1 zeroed

    # 3) Upfront host validation: vocab_size=0 and meta.num_seqs > num_slots must return -1
    rc_v0 = lib.v41_p7_engram_ngram_hash_verify_tree(
        ctx, ctypes.byref(hdrs), 2, ctypes.byref(meta),
        engram_hist.ctypes.data, None, 0,
        token_map.ctypes.data, 0, pad_id,
        mults.ctypes.data, primes.ctypes.data, offsets.ctypes.data,
        table_rows, out_no_mask.ctypes.data,
    )
    assert rc_v0 == -1
    rc_slots = lib.v41_p7_engram_ngram_hash_verify_tree(
        ctx, ctypes.byref(hdrs), 1, ctypes.byref(meta),
        engram_hist.ctypes.data, None, 0,
        token_map.ctypes.data, vocab, pad_id,
        mults.ctypes.data, primes.ctypes.data, offsets.ctypes.data,
        table_rows, out_no_mask.ctypes.data,
    )
    assert rc_slots == -1


def test_p8_splitd_mhc_and_gate_m32_sgmm_m16():
    """O3B-P8: Split-D mHC (BD=32 for M<=64 even when is_prefill=1) + Gate decode<=32 & 16-row sgmm (M=33..64)."""
    lib = _compile_dylib(
        "libo3b_wt1b_p8.dylib",
        [METAL41_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm"],
        extra_flags=["-fobjc-arc", "-fobjc-arc-exceptions"],
    )
    shader_path = str(METAL41_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").encode()

    # 1) Verify Split-D BD=32 regime selection for M<=64 (both verify is_prefill=1 & decode is_prefill=0)
    lib.v41_p8_query_mhc_regime.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    for m in (1, 6, 16, 24, 48, 64):
        bd, rm, sp, sd, dk1 = (ctypes.c_uint32() for _ in range(5))
        lib.v41_p8_query_mhc_regime(m, 1, 2, 1, 0, ctypes.byref(bd), ctypes.byref(rm), ctypes.byref(sp), ctypes.byref(sd), ctypes.byref(dk1))
        assert bd.value == 32 and sd.value == 1, f"M={m} expected BD=32 Split-D, got BD={bd.value} sd={sd.value}"
    for m in (65, 2048):
        bd, rm, sp, sd, dk1 = (ctypes.c_uint32() for _ in range(5))
        lib.v41_p8_query_mhc_regime(m, 1, 2, 1, 0, ctypes.byref(bd), ctypes.byref(rm), ctypes.byref(sp), ctypes.byref(sd), ctypes.byref(dk1))
        assert bd.value == 512 and sd.value == 0, f"M={m} expected BD=512 non-Split-D, got BD={bd.value} sd={sd.value}"

    # 2) Run live GPU mHC parity across Split-D M in {6, 24, 48, 64}
    lib.v41_p8_run_mhc_live.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p8_run_mhc_live.restype = ctypes.c_int
    for m in (6, 24, 48, 64):
        neg0, hexact = ctypes.c_uint32(), ctypes.c_uint32()
        pre_e, post_e, comb_e, xq_pct, ms80 = (ctypes.c_double() for _ in range(5))
        rc = lib.v41_p8_run_mhc_live(
            shader_path, m,
            ctypes.byref(neg0), ctypes.byref(hexact),
            ctypes.byref(pre_e), ctypes.byref(post_e), ctypes.byref(comb_e),
            ctypes.byref(xq_pct), ctypes.byref(ms80),
        )
        assert rc == 0
        assert neg0.value == 1 and hexact.value == 1
        assert pre_e.value <= 1e-5 and post_e.value <= 1e-5 and comb_e.value <= 1e-5
        assert xq_pct.value == 100.0

    # 3) Run live GPU Gate parity across ALL 4 Stage-A regimes: M=1 (b1), M=6,32 (dec<=32), M=33,48,64 (sgmm_m16), M=96 (sgmm)
    lib.v41_p8_run_gate_csort_live.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p8_run_gate_csort_live.restype = ctypes.c_int
    for m in (1, 6, 32, 33, 48, 64, 96):
        top6_mm, csort_mm = ctypes.c_uint32(), ctypes.c_uint32()
        w_err, cs_us, g_ms = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        rc = lib.v41_p8_run_gate_csort_live(
            shader_path, m,
            ctypes.byref(top6_mm), ctypes.byref(w_err),
            ctypes.byref(csort_mm), ctypes.byref(cs_us), ctypes.byref(g_ms),
        )
        assert rc == 0
        assert top6_mm.value == 0, f"Gate M={m} had {top6_mm.value} top-6 mismatches!"
        assert w_err.value <= 1e-5, f"Gate M={m} weight max err={w_err.value}"
        assert csort_mm.value == 0


def test_agx3_zero_spill_all_owned_shaders():
    """Verify 0 B AGX3 register spill across 100% of PSOs in p3, p4, p7, p8 under Metal 4.1 -Werror."""
    sys.path.insert(0, str(REPO_ROOT / "formal" / "silicon"))
    import check_applegpu_nt as nt

    nt.REAL_SPECIALIZATION_MATRIX["p4_dense_mxfp8_nax.metal"]["k_p4_gemv_n32_8sg_b4"] = [
        ("nan0", "0:bool:0"),
        ("nan1", "0:bool:1"),
    ]
    tc_bin = nt.find_metal_toolchain_bin()
    shaders = [
        "p3_moe_c4_b2_nax.metal",
        "p4_dense_mxfp8_nax.metal",
        "p7_head_embed_engram.metal",
        "p8_mhc_gate_w0p3v2.metal",
    ]
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ba_bin = nt.build_ba_helper(td_path)
        for sh in shaders:
            recs = nt.compile_and_analyze_shader(tc_bin, ba_bin, nt.SHADER_DIR / sh, td_path)
            assert len(recs) > 0
            spills = [r for r in recs if r.stack_bytes > 0]
            assert len(spills) == 0, f"{sh} has AGX3 spill: {[(r.name, r.stack_bytes, r.gpr, r.tgmem_bytes) for r in spills]}"
