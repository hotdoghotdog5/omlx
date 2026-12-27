# SPDX-License-Identifier: MIT
"""GPU parity verification suite for Campaign UP-1 Pillar UP1-P02.

Run via exclusive FIFO GPU queue only (never directly while lock.d is held).
Covers:
  - p7_engram_gate_add (TG=256, bfloat4 xr[5], 100 B TGMem, exact dot==0 & mask parity)
  - p7_head_sz12_bm128_*_fused (16 KiB exact union, deterministic 2^-25 atomic_uint sum_exp,
    BM=128 / asym 192 / 2iter 256, vs FP64 reference & repeated-run bitwise identity)
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from omlx.patches.deepseek_v41 import engram as engram_mod
from omlx.patches.deepseek_v41.head import _get_native_p7

pytestmark = pytest.mark.gpu


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def test_up1_p02_engram_gate_add_tg256_parity() -> None:
    """Verify TG=256 vectorized bfloat4 xr[5] p7_engram_gate_add matches FP64 reference."""
    m, hc, dim = 8, 4, 5120
    eps = 1e-20
    rng = np.random.default_rng(20260201)
    h_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.8, size=(m, hc, dim)).astype(np.float32))
    kv_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.8, size=(m, (hc + 1) * dim)).astype(np.float32))
    qw_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(hc, dim)).astype(np.float32))
    kw_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(hc, dim)).astype(np.float32))
    kv_u16[0, :dim] = 0  # dot == 0 -> sigmoid(0.001)
    img_mask = np.array([0, 1, 0, 0, 1, 0, 0, 1], dtype=np.uint8)

    h_f = _bf16_u16_to_f32(h_u16).astype(np.float64)
    kv_f = _bf16_u16_to_f32(kv_u16).astype(np.float64)
    key_f = kv_f[:, : hc * dim].reshape(m, hc, dim)
    val_f = kv_f[:, hc * dim :]
    w_f = _bf16_u16_to_f32(qw_u16).astype(np.float64) * _bf16_u16_to_f32(kw_u16).astype(np.float64)
    inv = (1.0 / np.sqrt(np.mean(h_f * h_f, axis=-1) + eps)) * (
        1.0 / np.sqrt(np.mean(key_f * key_f, axis=-1) + eps)
    )
    dot = np.sum(h_f * w_f[None, :, :] * key_f, axis=-1) * inv * (dim**-0.5)
    signed_mag = np.where(dot == 0.0, 0.001, np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6)))
    gate = 1.0 / (1.0 + np.exp(-signed_mag))
    gate_masked = np.where(img_mask[:, None] != 0, 0.0, gate)
    ref_unmasked = _bf16_u16_to_f32(
        _f32_to_bf16_u16((h_f + gate[:, :, None] * val_f[:, None, :]).astype(np.float32))
    )
    ref_masked = _bf16_u16_to_f32(
        _f32_to_bf16_u16((h_f + gate_masked[:, :, None] * val_f[:, None, :]).astype(np.float32))
    )

    lib, ctx = _get_native_p7()
    engram_mod._bind_p7_engram_api(lib)
    for use_mask, ref_arr in ((0, ref_unmasked), (1, ref_masked)):
        out_u16 = np.empty_like(h_u16)
        gpu_ms = ctypes.c_double(0.0)
        rc = lib.v41_p7_engram_gate_add(
            ctx,
            h_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            kv_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            qw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            kw_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            img_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            use_mask,
            m,
            hc,
            dim,
            ctypes.c_float(eps),
            out_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(gpu_ms),
        )
        assert rc == 0
        got_f32 = _bf16_u16_to_f32(out_u16)
        max_err = float(np.max(np.abs(got_f32 - ref_arr)))
        assert max_err <= 2e-2, f"p7_engram_gate_add TG=256 mask={use_mask} max_err={max_err}"


def test_up1_p02_p7_sz12_bm128_16k_deterministic_parity() -> None:
    """Verify 16 KiB bm128_{1iter,asym,2iter}_fused argmax & LSE determinism + FP64 parity."""
    lib, ctx = _get_native_p7()
    lib.v41_p7_head_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_int,
    ]
    lib.v41_p7_head_create.restype = ctypes.c_void_p
    lib.v41_p7_head_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_destroy.restype = None
    lib.v41_p7_head_fused_argmax_lse.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.v41_p7_head_fused_argmax_lse.restype = ctypes.c_int

    rng = np.random.default_rng(20260202)
    n, k = 256, 128
    w_f32 = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
    # Inject a few rare large-exponent escape values to exercise esc_m SWAR!
    w_f32[0, 3] = 16.0
    w_f32[63, 65] = -12.0
    w_u16 = _f32_to_bf16_u16(w_f32)
    w_ref = _bf16_u16_to_f32(w_u16).astype(np.float64)

    handle = lib.v41_p7_head_create(
        ctx,
        w_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        n,
        k,
        112,
        1,  # build_tile_index=1
    )
    assert handle
    try:
        for b in (96, 160, 224):  # Exercises 1iter, asym (128+64), 2iter (128+128)!
            x_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(b, k)).astype(np.float32))
            x_ref = _bf16_u16_to_f32(x_u16).astype(np.float64)
            logits = x_ref @ w_ref.T
            ref_tok = np.argmax(logits, axis=-1).astype(np.uint32)
            ref_max = np.max(logits, axis=-1)
            ref_lse = ref_max + np.log(np.sum(np.exp(logits - ref_max[:, None]), axis=-1))

            runs = []
            for _ in range(3):
                out_tok = np.empty(b, dtype=np.uint32)
                out_max = np.empty(b, dtype=np.float32)
                out_lse = np.empty(b, dtype=np.float32)
                gpu_ms = ctypes.c_double(0.0)
                rc = lib.v41_p7_head_fused_argmax_lse(
                    ctx,
                    handle,
                    x_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    b,
                    0,  # Exercises bm128_{1iter,asym,2iter}_fused (now 16 KiB!)
                    out_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_max.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_lse.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.byref(gpu_ms),
                )
                assert rc == 0
                runs.append((out_tok.copy(), out_max.copy(), out_lse.copy()))

            # Bitwise determinism across repeated runs (0 ULP drift!)
            for r in runs[1:]:
                assert np.array_equal(r[0], runs[0][0])
                assert np.array_equal(r[1].view(np.uint32), runs[0][1].view(np.uint32))
                assert np.array_equal(r[2].view(np.uint32), runs[0][2].view(np.uint32))

            assert np.array_equal(runs[0][0], ref_tok)
            assert float(np.max(np.abs(runs[0][1] - ref_max))) <= 1e-4
            assert float(np.max(np.abs(runs[0][2] - ref_lse))) <= 1e-4
    finally:
        lib.v41_p7_head_destroy(handle)
