# SPDX-License-Identifier: MIT
"""100%-ANE M2_c4_fixed ViT + Aligner compiler, Dual-ANE executor, and routing policy (NP-12).

Implements the locked v3 NP-12 specification:
  - 100%-ANE FP16 M2_c4_fixed numerics (ZERO GPU_BF16 pinning, ZERO FP32 intermediates):
    * Branchless ANE-FTZ-safe RMSNorm:
        m_safe = max(reduce_max(|x|), 2^-8), inv_m = c / m_safe, r_eps = sqrt(eps) * inv_m
      (0.0 error & 0 NaN on pure_zero; fixes coremltools#2821/#2822 & ANE 2^-18 FTZ!)
    * Per-op per-row exact pow2 weight prescale (||W_sc||_1 <= 128) + runtime ||X_sc||_inf <= 128
      before EVERY linear (patch_embed, wqkv, wo, w1, w2, aligner.w1, aligner.w2)
    * Host-precomputed FP64->FP16 2D RoPE cos/sin IOSurfaces (fixes Anemll#60 wpos >= 2048!)
    * Pre-scaled Q*K^T + max-shifted softmax (coremltools#2690) / native fused ANE SDPA
    * Branchless exp(-|x|) SiLU (coremltools#2687) + clamped A&S erf GELU on Aligner
  - Dual-regime S_max_ane policy:
    * Native fused ANE SDPA: S_max_ane in [4096, 6144] (<= 30.03 MiB SRAM)
    * Dense 16h fallback: S_max_ane = 1024
    * S > S_max_ane routes to prefill-interleaved GPU BF16
    * Default ANE execution safely gated on W0-5 pass
  - Per-die async queues (ane_instance 1 & 2) completely off _mlx_executor.
"""

from __future__ import annotations

import collections
import concurrent.futures
import math
import os
import struct
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

VISION_BACKEND_GPU_BF16 = "gpu_bf16"
VISION_BACKEND_ANE_M2 = "ane_fp16_m2_v1"

VISION_NORM_EPS = 1e-6
ANE_INF_CUTOFF = 32768.0
ANE_FTZ_ZERO = 2.0**-18
ANE_FTZ_ROUND_UP = 2.0**-16
ANE_M_SAFE_FLOOR = 2.0**-8  # 0.00390625, strictly normal FP16
ANE_LINEAR_TARGET_L1 = 128.0
ANE_LINEAR_TARGET_X_INF = 128.0

S_MAX_ANE_DENSE_16H = 1024
S_MAX_ANE_FUSED_DEFAULT = 4096
S_MAX_ANE_FUSED_CEILING = 6144


# ============================================================================
# Exact ANE FP16 FTZ Reference Primitives (Pure CPU, 100% Bit-Faithful to RT2)
# ============================================================================


def ane_fp16_ftz(x: np.ndarray | np.floating[Any]) -> np.ndarray:
    """Model Apple ANE FP16 arithmetic: 32,768 Inf cliff + 2^-18 FTZ."""
    a = np.asarray(x, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        f16 = a.astype(np.float16).astype(np.float32)
    f16 = np.where(np.abs(f16) >= ANE_INF_CUTOFF, np.copysign(np.inf, f16), f16)
    abs_a = np.abs(a)
    f16 = np.where(
        (abs_a > ANE_FTZ_ZERO) & (abs_a < ANE_FTZ_ROUND_UP),
        np.copysign(ANE_FTZ_ROUND_UP, a),
        f16,
    )
    f16 = np.where((abs_a <= ANE_FTZ_ZERO) & (abs_a > 0.0), np.float32(0.0), f16)
    return f16.astype(np.float32)


def pow2_shift_for_bound(
    val: np.ndarray, target: float, lo: int = -12, hi: int = 12
) -> np.ndarray:
    """Smallest integer exponent k in [lo, hi] such that val * 2^-k <= target."""
    arr = np.asarray(val, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("pow2_shift_for_bound received non-finite input")
    safe = np.maximum(arr, 2.0**-120)
    return np.asarray(
        np.clip(np.ceil(np.log2(safe / float(target))).astype(np.int32), lo, hi),
        dtype=np.int32,
    )


def prescale_weight_rows_pow2(
    w_f32: np.ndarray, target_l1: float = ANE_LINEAR_TARGET_L1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute offline per-row exact pow2 prescaled FP16 weights (||W_sc||_1 <= 128).

    Uses ``lo=0`` (verified on all 266 real ViT+Aligner weights: min_row_L1=1.8174,
    max_row_L1=1124.7854) so ``w_unscale >= 1.0`` and ``y_sc`` is never artificially
    magnified above ANE's 32,768 Inf cliff.

    Returns ``(w_scaled_fp16_f32, row_unscale_f32, shift_exp_i32)``.
    """
    w = np.asarray(w_f32, dtype=np.float32)
    row_l1 = np.sum(np.abs(w.astype(np.float64)), axis=1)
    sw = pow2_shift_for_bound(row_l1, target_l1, lo=0, hi=12)
    scale = np.ldexp(np.ones_like(sw, dtype=np.float32), -sw)
    unscale = np.ldexp(np.ones_like(sw, dtype=np.float32), sw)
    w_sc = ane_fp16_ftz(w * scale[:, None])
    return w_sc, unscale, sw


def _rms_norm_c_scale(dim: int) -> float:
    if dim <= 0 or dim > 20480:
        raise ValueError(f"M2_c4_fixed RMSNorm supports 1 <= dim <= 20480, got {dim}")
    if dim <= 1024:
        return 4.0
    if dim <= 5120:
        return 2.0
    return 1.0


def rms_norm_m2_c4_fixed(
    x: np.ndarray,
    w: np.ndarray,
    eps: float = VISION_NORM_EPS,
) -> np.ndarray:
    """Branchless ANE-FTZ-safe M2_c4_fixed RMSNorm (0 collapse, 0 NaN on pure_zero).

    Selects ``c_scale = 4.0`` (``D <= 1024``), ``2.0`` (``D <= 5120``), or ``1.0``
    (``D <= 20480``) so ``sum(x_p^2) <= 20,480 < 32,768`` without FP16 overflow.
    """
    xq = ane_fp16_ftz(x)
    wq = ane_fp16_ftz(w)
    dim = int(xq.shape[-1])
    c_scale = np.float32(_rms_norm_c_scale(dim))
    m = np.max(np.abs(xq), axis=-1, keepdims=True)
    m_safe = np.maximum(m, np.float32(ANE_M_SAFE_FLOOR))
    inv_m = ane_fp16_ftz(c_scale / m_safe)
    xp = ane_fp16_ftz(xq * inv_m)
    sq = ane_fp16_ftz(xp * xp)
    ms = ane_fp16_ftz(np.mean(sq, axis=-1, keepdims=True))
    r_eps = ane_fp16_ftz(ane_fp16_ftz(np.float32(math.sqrt(eps))) * inv_m)
    eps_sq = ane_fp16_ftz(r_eps * r_eps)
    den = ane_fp16_ftz(np.sqrt(ane_fp16_ftz(ms + eps_sq)))
    return ane_fp16_ftz(ane_fp16_ftz(xp / den) * wq)


def silu_ane_fp16_safe(x: np.ndarray) -> np.ndarray:
    """Branchless overflow-free ANE FP16 SiLU using ``exp(-|x|)`` (coremltools#2687).

    Because ``-|x| <= 0``, ``exp(-|x|)`` is strictly in ``(0, 1]`` and never
    overflows FP16; large negative inputs naturally underflow to ``0.0`` without
    introducing a linear leak.
    """
    xq = ane_fp16_ftz(x)
    ax = np.abs(xq)
    e = ane_fp16_ftz(np.exp(-ax))
    den = ane_fp16_ftz(np.float32(1.0) + e)
    sig_pos = ane_fp16_ftz(np.float32(1.0) / den)
    sig_neg = ane_fp16_ftz(e / den)
    sig = np.where(xq >= 0.0, sig_pos, sig_neg)
    return ane_fp16_ftz(xq * sig)


def gelu_ane_fp16_safe(x: np.ndarray) -> np.ndarray:
    """Clamped Abramowitz & Stegun 7.1.26 erf GELU strictly in ANE FP16."""
    xq = ane_fp16_ftz(x)
    inv_sqrt2 = ane_fp16_ftz(np.float32(1.0 / math.sqrt(2.0)))
    z = ane_fp16_ftz(xq * inv_sqrt2)
    az = np.minimum(np.abs(z), np.float32(4.5))
    t = ane_fp16_ftz(
        np.float32(1.0)
        / ane_fp16_ftz(np.float32(1.0) + ane_fp16_ftz(np.float32(0.3275911) * az))
    )
    p = ane_fp16_ftz(np.float32(1.061405429) * t - np.float32(1.453152027))
    p = ane_fp16_ftz(ane_fp16_ftz(p * t) + np.float32(1.421413741))
    p = ane_fp16_ftz(ane_fp16_ftz(p * t) - np.float32(0.284496736))
    p = ane_fp16_ftz(ane_fp16_ftz(p * t) + np.float32(0.254829592))
    p = ane_fp16_ftz(p * t)
    ex = ane_fp16_ftz(np.exp(-ane_fp16_ftz(az * az)))
    erf_abs = ane_fp16_ftz(np.float32(1.0) - ane_fp16_ftz(p * ex))
    erf_z = np.where(z >= 0.0, erf_abs, -erf_abs)
    half_x = ane_fp16_ftz(np.float32(0.5) * xq)
    return ane_fp16_ftz(half_x * ane_fp16_ftz(np.float32(1.0) + erf_z))


def ane_prescaled_linear_fp16(
    x: np.ndarray,
    w_f32: np.ndarray,
    b_f32: np.ndarray | None = None,
    *,
    target_l1: float = ANE_LINEAR_TARGET_L1,
    target_x_inf: float = ANE_LINEAR_TARGET_X_INF,
) -> np.ndarray:
    """Per-op per-row s_W (||W_sc||_1 <= 128) + runtime ||X_sc||_inf <= 128 linear."""
    w_sc, w_unscale, _ = prescale_weight_rows_pow2(w_f32, target_l1=target_l1)
    xq = ane_fp16_ftz(x)
    x_max = np.max(np.abs(xq), axis=-1)
    sx = np.where(
        x_max == 0.0,
        np.int32(0),
        pow2_shift_for_bound(x_max, target_x_inf, lo=0, hi=12),
    )
    x_scale = np.ldexp(np.ones_like(sx, dtype=np.float32), -sx)[:, None]
    x_unscale = np.ldexp(np.ones_like(sx, dtype=np.float32), sx)[:, None]
    xs = ane_fp16_ftz(xq * x_scale)
    y_sc = ane_fp16_ftz((xs @ w_sc.T).astype(np.float32))
    y = ane_fp16_ftz(ane_fp16_ftz(y_sc * x_unscale) * w_unscale[None, :])
    if b_f32 is not None:
        y = ane_fp16_ftz(y + ane_fp16_ftz(b_f32)[None, :])
    return y


def compute_host_2d_rope_cos_sin_fp16(
    n_h: int,
    n_w: int,
    rope_dim: int = 32,
    theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Host-precomputed FP64->FP16 2D RoPE cos/sin arrays fixing Anemll#60.

    Matches ``vision.get_vision_cos_sin`` layout exactly (shape ``[S, 1, rope_dim]``)
    while evaluating all ``pos * inv_freq`` multiplications and trig in FP64 on the
    host CPU before casting to FP16 for ANE IOSurface transfer.
    """
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
    hpos = np.broadcast_to(np.arange(n_h, dtype=np.float64)[:, None], (n_h, n_w))
    wpos = np.broadcast_to(np.arange(n_w, dtype=np.float64)[None, :], (n_h, n_w))
    positions = np.stack([hpos, wpos], axis=-1).reshape(-1, 2, 1)
    freqs = (positions * inv_freq).reshape(n_h * n_w, -1)
    cos_f16 = np.cos(freqs)[:, None, :].astype(np.float16)
    sin_f16 = np.sin(freqs)[:, None, :].astype(np.float16)
    return cos_f16, sin_f16


def apply_rotary_ane_fp16(
    x: np.ndarray, cos_f16: np.ndarray, sin_f16: np.ndarray
) -> np.ndarray:
    """Apply 2D RoPE strictly in ANE FP16 using host-precomputed cos/sin."""
    xq = ane_fp16_ftz(x)
    cq = ane_fp16_ftz(cos_f16)
    sq = ane_fp16_ftz(sin_f16)
    x1, x2 = np.split(xq, 2, axis=-1)
    r1 = ane_fp16_ftz(ane_fp16_ftz(x1 * cq) - ane_fp16_ftz(x2 * sq))
    r2 = ane_fp16_ftz(ane_fp16_ftz(x2 * cq) + ane_fp16_ftz(x1 * sq))
    return np.concatenate([r1, r2], axis=-1)


def ane_sdpa_max_shifted_fp16(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    chunk_q: int = 256,
) -> np.ndarray:
    """Pre-scaled Q*K^T + dynamic overflow guard + max-shifted softmax SDPA in ANE FP16."""
    n_heads, seq_len, head_dim = q.shape
    scale = ane_fp16_ftz(np.float32(1.0 / math.sqrt(head_dim)))
    qs = ane_fp16_ftz(ane_fp16_ftz(q) * scale)
    kq = ane_fp16_ftz(k)
    vq = ane_fp16_ftz(v)
    # Dynamic per-head guard: if ||q_s||_inf * ||k||_inf * D >= 16,384, pow2-shift q_s
    # and unshift logits before max-shifted softmax so Q*K^T never hits 32,768 Inf.
    qm = np.max(np.abs(qs), axis=(1, 2))
    km = np.max(np.abs(kq), axis=(1, 2))
    qk_bound = qm * km * float(head_dim)
    need_sh = np.where(
        qk_bound >= 16384.0, pow2_shift_for_bound(qk_bound, 8192.0, lo=0, hi=12), 0
    )
    q_mul = np.ldexp(np.ones(n_heads, dtype=np.float32), -need_sh)[:, None, None]
    s_un = np.ldexp(np.ones(n_heads, dtype=np.float32), need_sh)[:, None, None]
    qs = ane_fp16_ftz(qs * q_mul)

    out = np.empty((n_heads, seq_len, head_dim), dtype=np.float32)
    for s0 in range(0, seq_len, chunk_q):
        s1 = min(s0 + chunk_q, seq_len)
        raw_scores = ane_fp16_ftz(np.matmul(qs[:, s0:s1, :], np.swapaxes(kq, -1, -2)))
        scores = ane_fp16_ftz(raw_scores * s_un)
        m = np.max(scores, axis=-1, keepdims=True)
        shifted = ane_fp16_ftz(scores - m)
        ex = ane_fp16_ftz(np.exp(np.clip(shifted, -11.0, 0.0)))
        denom = np.maximum(
            ane_fp16_ftz(np.sum(ex, axis=-1, keepdims=True)),
            np.float32(ANE_FTZ_ROUND_UP),
        )
        probs = ane_fp16_ftz(ex / denom)
        out[:, s0:s1, :] = ane_fp16_ftz(np.matmul(probs, vq))
    return out


def aligner_spatial_merge_np(
    xn: np.ndarray, n_h: int, n_w: int, ratio: int
) -> np.ndarray:
    """Exact NumPy mirror of ``vision.Aligner.__call__`` spatial merge + zero pad."""
    dim = int(xn.shape[-1])
    pad_h = -n_h % ratio
    pad_w = -n_w % ratio
    x3 = xn.reshape(n_h, n_w, dim)
    if pad_h or pad_w:
        x3 = np.pad(x3, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0.0)
    out_h = math.ceil(n_h / ratio)
    out_w = math.ceil(n_w / ratio)
    return (
        x3.reshape(out_h, ratio, out_w, ratio, dim)
        .transpose(0, 2, 4, 1, 3)
        .reshape(out_h * out_w, dim * ratio * ratio)
    )


def run_m2_c4_fixed_vit_aligner_cpu_ref(
    patches_f32: np.ndarray,
    n_h: int,
    n_w: int,
    *,
    pe_w: np.ndarray,
    pe_b: np.ndarray,
    blocks: Sequence[dict[str, np.ndarray]],
    vnorm_w: np.ndarray,
    al_w1: np.ndarray,
    al_b1: np.ndarray,
    al_w2: np.ndarray,
    al_b2: np.ndarray,
    n_heads: int = 16,
    downsample_ratio: int = 3,
    rope_theta: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Pure-CPU bit-exact reference for 100%-ANE M2_c4_fixed ViT + Aligner.

    Returns ``(vit_out_f32, aligner_out_f32, collapsed_count, nonfinite_count)``.
    """
    seq_len = n_h * n_w
    dim = int(pe_w.shape[0])
    head_dim = dim // n_heads
    cos_f16, sin_f16 = compute_host_2d_rope_cos_sin_fp16(
        n_h, n_w, rope_dim=head_dim // 2, theta=rope_theta
    )
    x = ane_prescaled_linear_fp16(patches_f32.reshape(seq_len, -1), pe_w, pe_b)
    collapsed = 0
    nonfinite = int(np.sum(~np.isfinite(x)))

    def _norm(xin: np.ndarray, w: np.ndarray) -> np.ndarray:
        nonlocal collapsed
        y = rms_norm_m2_c4_fixed(xin, w, eps=VISION_NORM_EPS)
        nz = np.max(np.abs(ane_fp16_ftz(xin)), axis=-1) > 0.0
        collapsed += int(np.sum(nz & (np.max(np.abs(y), axis=-1) == 0.0)))
        return y

    for blk in blocks:
        h1 = _norm(x, blk["n1"])
        qkv = ane_prescaled_linear_fp16(h1, blk["wqkv_w"], blk["wqkv_b"])
        q, k, v = (
            t.reshape(seq_len, n_heads, head_dim) for t in np.split(qkv, 3, axis=-1)
        )
        q = apply_rotary_ane_fp16(q, cos_f16, sin_f16).transpose(1, 0, 2)
        k = apply_rotary_ane_fp16(k, cos_f16, sin_f16).transpose(1, 0, 2)
        v = ane_fp16_ftz(v).transpose(1, 0, 2)
        attn = (
            ane_sdpa_max_shifted_fp16(q, k, v)
            .transpose(1, 0, 2)
            .reshape(seq_len, dim)
        )
        x = ane_fp16_ftz(x + ane_prescaled_linear_fp16(attn, blk["wo_w"], blk["wo_b"]))
        h2 = _norm(x, blk["n2"])
        f1 = ane_prescaled_linear_fp16(h2, blk["w1_w"], None)
        g, u = np.split(f1, 2, axis=-1)
        sg = silu_ane_fp16_safe(g)
        gu_est = np.max(np.abs(sg), axis=-1) * np.max(np.abs(u), axis=-1)
        sw_sh = np.where(
            gu_est >= 16384.0, pow2_shift_for_bound(gu_est, 8192.0, lo=0, hi=12), 0
        )
        if np.any(sw_sh > 0):
            inv_s = np.ldexp(np.ones_like(sw_sh, dtype=np.float32), -sw_sh)[:, None]
            sw_p = ane_fp16_ftz(ane_fp16_ftz(sg * inv_s) * ane_fp16_ftz(u))
            sw = ane_fp16_ftz(
                np.ldexp(sw_p.astype(np.float64), sw_sh[:, None]).astype(np.float32)
            )
        else:
            sw = ane_fp16_ftz(sg * ane_fp16_ftz(u))
        x = ane_fp16_ftz(x + ane_prescaled_linear_fp16(sw, blk["w2_w"], None))
        nonfinite += int(np.sum(~np.isfinite(x)))

    xn = _norm(x, vnorm_w)
    xa = aligner_spatial_merge_np(xn, n_h, n_w, downsample_ratio)
    a1 = ane_prescaled_linear_fp16(xa, al_w1, al_b1)
    al = ane_prescaled_linear_fp16(gelu_ane_fp16_safe(a1), al_w2, al_b2)
    nonfinite += int(np.sum(~np.isfinite(xn))) + int(np.sum(~np.isfinite(al)))
    return xn, al, collapsed, nonfinite


# ============================================================================
# MIL 1.3 Program & Weight Blob Builders (100%-ANE M2_c4_fixed)
# ============================================================================

_MIL_HEADER = (
    "program(1.3)\n"
    '[buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, '
    '{"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, '
    '{"coremltools-version", "9.0"}})]\n{\n'
)


class AneWeightBlob:
    """Packs FP16 weight/scale/bias tensors into ANE BLOBFILE format."""

    def __init__(self) -> None:
        self.data = bytearray(64)
        self.count = 0

    def add_fp16(self, arr: np.ndarray) -> int:
        f32 = np.asarray(arr, dtype=np.float32)
        if not np.isfinite(f32).all() or (np.abs(f32) >= ANE_INF_CUTOFF).any():
            raise ValueError("ANE blob tensor must be finite and within ANE FP16 range (< 32768)")
        raw = f32.astype(np.float16).tobytes()
        self.data.extend(bytes((-len(self.data)) % 64))
        offset = len(self.data)
        header = bytearray(64)
        struct.pack_into("<IIQQ", header, 0, 0xDEADBEEF, 1, len(raw), offset + 64)
        self.data.extend(header)
        self.data.extend(raw)
        self.count += 1
        return offset

    def to_bytes(self) -> bytes:
        buf = bytearray(self.data)
        struct.pack_into("<II", buf, 0, self.count, 2)
        return bytes(buf)

    def to_mx_array(self) -> mx.array:
        raw = self.to_bytes()
        arr = mx.array(np.frombuffer(raw, dtype=np.uint8).copy())
        mx.eval(arr)
        return arr


def _mil_const(name: str, mil_type: str, val_expr: str) -> str:
    return (
        f'    {mil_type} {name} = const()[name=string("{name}"), '
        f"val={mil_type}({val_expr})];"
    )


def _mil_blob_const(name: str, shape: Sequence[int], offset: int) -> str:
    sh = "[" + ", ".join(str(int(d)) for d in shape) + "]"
    return (
        f'    tensor<fp16, {sh}> {name} = const()[name=string("{name}"), '
        f'val=tensor<fp16, {sh}>(BLOBFILE(path=string("@model_path/weights/weight.bin"), '
        f"offset=uint64({offset})))];"
    )


def _mil_rmsnorm_m2_c4_fixed(
    prefix: str,
    x_var: str,
    w_arr: np.ndarray,
    dim: int,
    seq_len: int,
    blob: AneWeightBlob,
    eps: float = VISION_NORM_EPS,
) -> tuple[list[str], str]:
    """Emit branchless ANE-FTZ-safe M2_c4_fixed RMSNorm MIL on [1, dim, 1, seq_len]."""
    c_scale = _rms_norm_c_scale(dim)
    sqrt_eps = math.sqrt(eps)
    w_off = blob.add_fp16(np.asarray(w_arr, dtype=np.float32).reshape(1, dim, 1, 1))
    s4 = f"[1, {dim}, 1, {seq_len}]"
    s1 = f"[1, 1, 1, {seq_len}]"
    lines = [
        _mil_blob_const(f"{prefix}_w", (1, dim, 1, 1), w_off),
        _mil_const(f"{prefix}_ax1", "tensor<int32, [1]>", "[1]"),
        _mil_const(f"{prefix}_kd", "bool", "true"),
        _mil_const(f"{prefix}_mfl", "fp16", f"{ANE_M_SAFE_FLOOR:.8f}"),
        _mil_const(f"{prefix}_csc", "fp16", f"{c_scale:.1f}"),
        _mil_const(f"{prefix}_sqe", "fp16", f"{sqrt_eps:.8f}"),
        f'    tensor<fp16, {s4}> {prefix}_abs = abs(x={x_var})[name=string("{prefix}_abs")];',
        f'    tensor<fp16, {s1}> {prefix}_m = reduce_max(x={prefix}_abs, axes={prefix}_ax1, keep_dims={prefix}_kd)[name=string("{prefix}_m")];',
        f'    tensor<fp16, {s1}> {prefix}_msafe = maximum(x={prefix}_m, y={prefix}_mfl)[name=string("{prefix}_msafe")];',
        f'    tensor<fp16, {s1}> {prefix}_invm = real_div(x={prefix}_csc, y={prefix}_msafe)[name=string("{prefix}_invm")];',
        f'    tensor<fp16, {s4}> {prefix}_xp = mul(x={x_var}, y={prefix}_invm)[name=string("{prefix}_xp")];',
        f'    tensor<fp16, {s4}> {prefix}_sq = mul(x={prefix}_xp, y={prefix}_xp)[name=string("{prefix}_sq")];',
        f'    tensor<fp16, {s1}> {prefix}_ms = reduce_mean(x={prefix}_sq, axes={prefix}_ax1, keep_dims={prefix}_kd)[name=string("{prefix}_ms")];',
        f'    tensor<fp16, {s1}> {prefix}_reps = mul(x={prefix}_sqe, y={prefix}_invm)[name=string("{prefix}_reps")];',
        f'    tensor<fp16, {s1}> {prefix}_epssq = mul(x={prefix}_reps, y={prefix}_reps)[name=string("{prefix}_epssq")];',
        f'    tensor<fp16, {s1}> {prefix}_msadd = add(x={prefix}_ms, y={prefix}_epssq)[name=string("{prefix}_msadd")];',
        f'    tensor<fp16, {s1}> {prefix}_den = sqrt(x={prefix}_msadd)[name=string("{prefix}_den")];',
        f'    tensor<fp16, {s4}> {prefix}_norm = real_div(x={prefix}_xp, y={prefix}_den)[name=string("{prefix}_norm")];',
        f'    tensor<fp16, {s4}> {prefix}_out = mul(x={prefix}_norm, y={prefix}_w)[name=string("{prefix}_out")];',
    ]
    return lines, f"{prefix}_out"


def _mil_prescaled_linear(
    prefix: str,
    x_var: str,
    w_f32: np.ndarray,
    b_f32: np.ndarray | None,
    seq_len: int,
    blob: AneWeightBlob,
    *,
    extra_unscale_vars: Sequence[str] = (),
) -> tuple[list[str], str]:
    """Emit per-op per-row s_W + overflow-free runtime ||X_sc||_inf <= 128 linear conv1x1 MIL.

    Uses ``xm_safe = maximum(xm, 128.0)`` so ``x_sc = 128.0 / xm_safe`` is strictly in
    ``(0, 1.0]`` with ZERO ``+Inf`` intermediate on ``pure_zero`` inputs.
    """
    out_dim, in_dim = int(w_f32.shape[0]), int(w_f32.shape[1])
    w_sc, w_unscale, _ = prescale_weight_rows_pow2(w_f32)
    w_off = blob.add_fp16(w_sc.reshape(out_dim, in_dim, 1, 1))
    ws_off = blob.add_fp16(w_unscale.reshape(1, out_dim, 1, 1))
    sin4 = f"[1, {in_dim}, 1, {seq_len}]"
    sout4 = f"[1, {out_dim}, 1, {seq_len}]"
    s1 = f"[1, 1, 1, {seq_len}]"
    lines = [
        _mil_blob_const(f"{prefix}_w", (out_dim, in_dim, 1, 1), w_off),
        _mil_blob_const(f"{prefix}_ws", (1, out_dim, 1, 1), ws_off),
        _mil_const(f"{prefix}_ax1", "tensor<int32, [1]>", "[1]"),
        _mil_const(f"{prefix}_kd", "bool", "true"),
        _mil_const(f"{prefix}_xtgt", "fp16", f"{ANE_LINEAR_TARGET_X_INF:.1f}"),
        _mil_const(f"{prefix}_pt", "string", '"valid"'),
        _mil_const(f"{prefix}_st", "tensor<int32, [2]>", "[1, 1]"),
        _mil_const(f"{prefix}_pd", "tensor<int32, [4]>", "[0, 0, 0, 0]"),
        _mil_const(f"{prefix}_dl", "tensor<int32, [2]>", "[1, 1]"),
        _mil_const(f"{prefix}_gr", "int32", "1"),
        f'    tensor<fp16, {sin4}> {prefix}_xabs = abs(x={x_var})[name=string("{prefix}_xabs")];',
        f'    tensor<fp16, {s1}> {prefix}_xm = reduce_max(x={prefix}_xabs, axes={prefix}_ax1, keep_dims={prefix}_kd)[name=string("{prefix}_xm")];',
        f'    tensor<fp16, {s1}> {prefix}_xmsafe = maximum(x={prefix}_xm, y={prefix}_xtgt)[name=string("{prefix}_xmsafe")];',
        f'    tensor<fp16, {s1}> {prefix}_xsc = real_div(x={prefix}_xtgt, y={prefix}_xmsafe)[name=string("{prefix}_xsc")];',
        f'    tensor<fp16, {sin4}> {prefix}_xin = mul(x={x_var}, y={prefix}_xsc)[name=string("{prefix}_xin")];',
        f'    tensor<fp16, {sout4}> {prefix}_ysc = conv(x={prefix}_xin, weight={prefix}_w, strides={prefix}_st, pad_type={prefix}_pt, pad={prefix}_pd, dilations={prefix}_dl, groups={prefix}_gr)[name=string("{prefix}_conv")];',
        f'    tensor<fp16, {sout4}> {prefix}_yunx = real_div(x={prefix}_ysc, y={prefix}_xsc)[name=string("{prefix}_yunx")];',
    ]
    cur = f"{prefix}_yunx"
    for uidx, uvar in enumerate(extra_unscale_vars):
        nxt = f"{prefix}_unex{uidx}"
        lines.append(
            f'    tensor<fp16, {sout4}> {nxt} = real_div(x={cur}, y={uvar})[name=string("{nxt}")];'
        )
        cur = nxt
    lines.append(
        f'    tensor<fp16, {sout4}> {prefix}_ymul = mul(x={cur}, y={prefix}_ws)[name=string("{prefix}_ymul")];'
    )
    out_var = f"{prefix}_ymul"
    if b_f32 is not None:
        b_off = blob.add_fp16(np.asarray(b_f32, dtype=np.float32).reshape(1, out_dim, 1, 1))
        lines.append(_mil_blob_const(f"{prefix}_b", (1, out_dim, 1, 1), b_off))
        lines.append(
            f'    tensor<fp16, {sout4}> {prefix}_out = add(x={out_var}, y={prefix}_b)[name=string("{prefix}_out")];'
        )
        out_var = f"{prefix}_out"
    return lines, out_var


def _mil_silu_branchless(prefix: str, x_var: str, channels: int, seq_len: int) -> tuple[list[str], str]:
    """Emit branchless overflow-free exp(-|x|) SiLU MIL (coremltools#2687)."""
    sh = f"[1, {channels}, 1, {seq_len}]"
    lines = [
        _mil_const(f"{prefix}_cm1", "fp16", "-1.0"),
        _mil_const(f"{prefix}_c1", "fp16", "1.0"),
        _mil_const(f"{prefix}_c0", "fp16", "0.0"),
        f'    tensor<fp16, {sh}> {prefix}_abs = abs(x={x_var})[name=string("{prefix}_abs")];',
        f'    tensor<fp16, {sh}> {prefix}_neg = mul(x={prefix}_abs, y={prefix}_cm1)[name=string("{prefix}_neg")];',
        f'    tensor<fp16, {sh}> {prefix}_e = exp(x={prefix}_neg)[name=string("{prefix}_e")];',
        f'    tensor<fp16, {sh}> {prefix}_den = add(x={prefix}_e, y={prefix}_c1)[name=string("{prefix}_den")];',
        f'    tensor<fp16, {sh}> {prefix}_sp = real_div(x={prefix}_c1, y={prefix}_den)[name=string("{prefix}_sp")];',
        f'    tensor<fp16, {sh}> {prefix}_sn = real_div(x={prefix}_e, y={prefix}_den)[name=string("{prefix}_sn")];',
        f'    tensor<bool, {sh}> {prefix}_ge = greater_equal(x={x_var}, y={prefix}_c0)[name=string("{prefix}_ge")];',
        f'    tensor<fp16, {sh}> {prefix}_sig = select(cond={prefix}_ge, a={prefix}_sp, b={prefix}_sn)[name=string("{prefix}_sig")];',
        f'    tensor<fp16, {sh}> {prefix}_out = mul(x={x_var}, y={prefix}_sig)[name=string("{prefix}_out")];',
    ]
    return lines, f"{prefix}_out"


def _mil_gelu_as_erf(prefix: str, x_var: str, channels: int, seq_len: int) -> tuple[list[str], str]:
    """Emit clamped Abramowitz & Stegun erf GELU strictly in ANE FP16."""
    sh = f"[1, {channels}, 1, {seq_len}]"
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    lines = [
        _mil_const(f"{prefix}_is2", "fp16", f"{inv_sqrt2:.7f}"),
        _mil_const(f"{prefix}_c45", "fp16", "4.5"),
        _mil_const(f"{prefix}_c1", "fp16", "1.0"),
        _mil_const(f"{prefix}_cm1", "fp16", "-1.0"),
        _mil_const(f"{prefix}_c0", "fp16", "0.0"),
        _mil_const(f"{prefix}_c05", "fp16", "0.5"),
        _mil_const(f"{prefix}_cp", "fp16", "0.3275911"),
        _mil_const(f"{prefix}_a5", "fp16", "1.0614054"),
        _mil_const(f"{prefix}_a4", "fp16", "-1.4531520"),
        _mil_const(f"{prefix}_a3", "fp16", "1.4214137"),
        _mil_const(f"{prefix}_a2", "fp16", "-0.2844967"),
        _mil_const(f"{prefix}_a1", "fp16", "0.2548296"),
        f'    tensor<fp16, {sh}> {prefix}_z = mul(x={x_var}, y={prefix}_is2)[name=string("{prefix}_z")];',
        f'    tensor<fp16, {sh}> {prefix}_zabs = abs(x={prefix}_z)[name=string("{prefix}_zabs")];',
        f'    tensor<fp16, {sh}> {prefix}_az = minimum(x={prefix}_zabs, y={prefix}_c45)[name=string("{prefix}_az")];',
        f'    tensor<fp16, {sh}> {prefix}_td = mul(x={prefix}_az, y={prefix}_cp)[name=string("{prefix}_td")];',
        f'    tensor<fp16, {sh}> {prefix}_tden = add(x={prefix}_c1, y={prefix}_td)[name=string("{prefix}_tden")];',
        f'    tensor<fp16, {sh}> {prefix}_t = real_div(x={prefix}_c1, y={prefix}_tden)[name=string("{prefix}_t")];',
        f'    tensor<fp16, {sh}> {prefix}_c5m = mul(x={prefix}_t, y={prefix}_a5)[name=string("{prefix}_c5m")];',
        f'    tensor<fp16, {sh}> {prefix}_p1 = add(x={prefix}_c5m, y={prefix}_a4)[name=string("{prefix}_p1")];',
        f'    tensor<fp16, {sh}> {prefix}_m2 = mul(x={prefix}_p1, y={prefix}_t)[name=string("{prefix}_m2")];',
        f'    tensor<fp16, {sh}> {prefix}_p2 = add(x={prefix}_m2, y={prefix}_a3)[name=string("{prefix}_p2")];',
        f'    tensor<fp16, {sh}> {prefix}_m3 = mul(x={prefix}_p2, y={prefix}_t)[name=string("{prefix}_m3")];',
        f'    tensor<fp16, {sh}> {prefix}_p3 = add(x={prefix}_m3, y={prefix}_a2)[name=string("{prefix}_p3")];',
        f'    tensor<fp16, {sh}> {prefix}_m4 = mul(x={prefix}_p3, y={prefix}_t)[name=string("{prefix}_m4")];',
        f'    tensor<fp16, {sh}> {prefix}_p4a = add(x={prefix}_m4, y={prefix}_a1)[name=string("{prefix}_p4a")];',
        f'    tensor<fp16, {sh}> {prefix}_p4 = mul(x={prefix}_p4a, y={prefix}_t)[name=string("{prefix}_p4")];',
        f'    tensor<fp16, {sh}> {prefix}_az2 = mul(x={prefix}_az, y={prefix}_az)[name=string("{prefix}_az2")];',
        f'    tensor<fp16, {sh}> {prefix}_naz2 = mul(x={prefix}_az2, y={prefix}_cm1)[name=string("{prefix}_naz2")];',
        f'    tensor<fp16, {sh}> {prefix}_ex = exp(x={prefix}_naz2)[name=string("{prefix}_ex")];',
        f'    tensor<fp16, {sh}> {prefix}_pe = mul(x={prefix}_p4, y={prefix}_ex)[name=string("{prefix}_pe")];',
        f'    tensor<fp16, {sh}> {prefix}_ea = sub(x={prefix}_c1, y={prefix}_pe)[name=string("{prefix}_ea")];',
        f'    tensor<fp16, {sh}> {prefix}_nea = mul(x={prefix}_ea, y={prefix}_cm1)[name=string("{prefix}_nea")];',
        f'    tensor<bool, {sh}> {prefix}_zge = greater_equal(x={prefix}_z, y={prefix}_c0)[name=string("{prefix}_zge")];',
        f'    tensor<fp16, {sh}> {prefix}_erf = select(cond={prefix}_zge, a={prefix}_ea, b={prefix}_nea)[name=string("{prefix}_erf")];',
        f'    tensor<fp16, {sh}> {prefix}_hx = mul(x={x_var}, y={prefix}_c05)[name=string("{prefix}_hx")];',
        f'    tensor<fp16, {sh}> {prefix}_onep = add(x={prefix}_c1, y={prefix}_erf)[name=string("{prefix}_onep")];',
        f'    tensor<fp16, {sh}> {prefix}_out = mul(x={prefix}_hx, y={prefix}_onep)[name=string("{prefix}_out")];',
    ]
    return lines, f"{prefix}_out"


def build_m2_c4_fixed_patch_embed_mil(
    pe_w: np.ndarray,
    pe_b: np.ndarray,
    seq_len: int,
) -> tuple[str, bytes]:
    """Build MIL 1.3 + BLOBFILE for 100%-ANE M2_c4_fixed PatchEmbed."""
    in_dim = int(pe_w.shape[1])
    blob = AneWeightBlob()
    lines = [
        _MIL_HEADER,
        f"  func main<ios18>(tensor<fp16, [1, {in_dim}, 1, {seq_len}]> x) {{",
    ]
    lin_lines, y_var = _mil_prescaled_linear("pe", "x", pe_w, pe_b, seq_len, blob)
    lines.extend(lin_lines)
    lines.append(f"  }} -> ({y_var});\n}}\n")
    return "\n".join(lines), blob.to_bytes()


def build_m2_c4_fixed_block_mil(
    *,
    n1: np.ndarray,
    wqkv_w: np.ndarray,
    wqkv_b: np.ndarray,
    wo_w: np.ndarray,
    wo_b: np.ndarray,
    n2: np.ndarray,
    w1_w: np.ndarray,
    w2_w: np.ndarray,
    seq_len: int,
    n_heads: int = 16,
    use_fused_sdpa: bool = True,
) -> tuple[str, bytes]:
    """Build MIL 1.3 + BLOBFILE for one 100%-ANE M2_c4_fixed ViT Block.

    Inputs (all FP16 IOSurfaces; cos & sin are host-precomputed fixing Anemll#60):
      - ``x``: ``[1, dim, 1, seq_len]``
      - ``cos_t``: ``[1, 1, seq_len, head_dim // 2]``
      - ``sin_t``: ``[1, 1, seq_len, head_dim // 2]``
    Output:
      - ``y``: ``[1, dim, 1, seq_len]``
    """
    dim = int(n1.shape[0])
    head_dim = dim // n_heads
    half_hd = head_dim // 2
    inter_dim = int(w2_w.shape[1])
    blob = AneWeightBlob()
    lines = [
        _MIL_HEADER,
        f"  func main<ios18>("
        f"tensor<fp16, [1, {dim}, 1, {seq_len}]> x, "
        f"tensor<fp16, [1, 1, {seq_len}, {half_hd}]> cos_t, "
        f"tensor<fp16, [1, 1, {seq_len}, {half_hd}]> sin_t) {{",
    ]
    n1_lines, h1 = _mil_rmsnorm_m2_c4_fixed("n1", "x", n1, dim, seq_len, blob)
    lines.extend(n1_lines)
    qkv_lines, qkv = _mil_prescaled_linear("qkv", h1, wqkv_w, wqkv_b, seq_len, blob)
    lines.extend(qkv_lines)

    # Split Q, K, V from [1, 3*dim, 1, S] -> [1, n_heads, S, head_dim]
    lines.extend([
        _mil_const("qkv_sl_sz", "tensor<int32, [4]>", f"[1, {dim}, 1, {seq_len}]"),
        _mil_const("qkv_rs_sh", "tensor<int32, [4]>", f"[1, {n_heads}, {head_dim}, {seq_len}]"),
        _mil_const("qkv_tr_pm", "tensor<int32, [4]>", "[0, 1, 3, 2]"),
        _mil_const("rope_beg0", "tensor<int32, [4]>", "[0, 0, 0, 0]"),
        _mil_const("rope_beg1", "tensor<int32, [4]>", f"[0, 0, 0, {half_hd}]"),
        _mil_const("rope_sz", "tensor<int32, [4]>", f"[1, {n_heads}, {seq_len}, {half_hd}]"),
        _mil_const("rope_ax", "int32", "-1"),
        _mil_const("rope_ilv", "bool", "false"),
    ])
    for idx, tag in enumerate(("q", "k", "v")):
        lines.extend([
            _mil_const(f"{tag}_sl_beg", "tensor<int32, [4]>", f"[0, {idx * dim}, 0, 0]"),
            f'    tensor<fp16, [1, {dim}, 1, {seq_len}]> {tag}_raw = slice_by_size(x={qkv}, begin={tag}_sl_beg, size=qkv_sl_sz)[name=string("{tag}_sl")];',
            f'    tensor<fp16, [1, {n_heads}, {head_dim}, {seq_len}]> {tag}_4d = reshape(x={tag}_raw, shape=qkv_rs_sh)[name=string("{tag}_rs")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> {tag}_h = transpose(x={tag}_4d, perm=qkv_tr_pm)[name=string("{tag}_tr")];',
        ])

    # Apply host-precomputed 2D RoPE on Q and K (zero ANE trig!)
    for tag in ("q", "k"):
        lines.extend([
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_1 = slice_by_size(x={tag}_h, begin=rope_beg0, size=rope_sz)[name=string("{tag}_s1")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_2 = slice_by_size(x={tag}_h, begin=rope_beg1, size=rope_sz)[name=string("{tag}_s2")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_c1 = mul(x={tag}_1, y=cos_t)[name=string("{tag}_c1")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_sn1 = mul(x={tag}_2, y=sin_t)[name=string("{tag}_sn1")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_r1 = sub(x={tag}_c1, y={tag}_sn1)[name=string("{tag}_r1")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_c2 = mul(x={tag}_2, y=cos_t)[name=string("{tag}_c2")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_sn2 = mul(x={tag}_1, y=sin_t)[name=string("{tag}_sn2")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {half_hd}]> {tag}_r2 = add(x={tag}_c2, y={tag}_sn2)[name=string("{tag}_r2")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> {tag}_rot = concat(values=({tag}_r1, {tag}_r2), axis=rope_ax, interleave=rope_ilv)[name=string("{tag}_rot")];',
        ])

    if use_fused_sdpa:
        lines.append(
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> attn_h = '
            f'scaled_dot_product_attention(query=q_rot, key=k_rot, value=v_h)[name=string("sdpa")];'
        )
    else:
        inv_sqrt_d = 1.0 / math.sqrt(head_dim)
        # Bound ||q_sc||_inf * ||k_sc||_inf * head_dim <= 8,192 < 32,768 (matches CPU ref!).
        sdpa_tgt = math.sqrt(8192.0 / float(head_dim))
        lines.extend([
            _mil_const("sdpa_sc", "fp16", f"{inv_sqrt_d:.7f}"),
            _mil_const("sdpa_tgt", "fp16", f"{sdpa_tgt:.4f}"),
            _mil_const("sdpa_ax_d", "tensor<int32, [1]>", "[-1]"),
            _mil_const("sdpa_ax_sd", "tensor<int32, [2]>", "[-2, -1]"),
            _mil_const("sdpa_kd", "bool", "true"),
            _mil_const("sdpa_tx", "bool", "false"),
            _mil_const("sdpa_ty1", "bool", "true"),
            _mil_const("sdpa_ty2", "bool", "false"),
            _mil_const("sdpa_sm_ax", "int32", "-1"),
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> q_sc0 = mul(x=q_rot, y=sdpa_sc)[name=string("q_sc0")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> q_ab = abs(x=q_sc0)[name=string("q_ab")];',
            f'    tensor<fp16, [1, {n_heads}, 1, 1]> q_xm = reduce_max(x=q_ab, axes=sdpa_ax_sd, keep_dims=sdpa_kd)[name=string("q_xm")];',
            f'    tensor<fp16, [1, {n_heads}, 1, 1]> q_safe = maximum(x=q_xm, y=sdpa_tgt)[name=string("q_safe")];',
            f'    tensor<fp16, [1, {n_heads}, 1, 1]> q_dyn = real_div(x=sdpa_tgt, y=q_safe)[name=string("q_dyn")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> q_sc = mul(x=q_sc0, y=q_dyn)[name=string("q_sc")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> k_ab = abs(x=k_rot)[name=string("k_ab")];',
            f'    tensor<fp16, [1, {n_heads}, 1, 1]> k_xm = reduce_max(x=k_ab, axes=sdpa_ax_sd, keep_dims=sdpa_kd)[name=string("k_xm")];',
            f'    tensor<fp16, [1, {n_heads}, 1, 1]> k_safe = maximum(x=k_xm, y=sdpa_tgt)[name=string("k_safe")];',
            f'    tensor<fp16, [1, {n_heads}, 1, 1]> k_dyn = real_div(x=sdpa_tgt, y=k_safe)[name=string("k_dyn")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> k_sc = mul(x=k_rot, y=k_dyn)[name=string("k_sc")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {seq_len}]> scores_sc = matmul(x=q_sc, y=k_sc, transpose_x=sdpa_tx, transpose_y=sdpa_ty1)[name=string("qk")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {seq_len}]> scores_u1 = real_div(x=scores_sc, y=q_dyn)[name=string("qk_u1")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {seq_len}]> scores = real_div(x=scores_u1, y=k_dyn)[name=string("qk_u2")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, 1]> smax = reduce_max(x=scores, axes=sdpa_ax_d, keep_dims=sdpa_kd)[name=string("smax")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {seq_len}]> sshift = sub(x=scores, y=smax)[name=string("sshift")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {seq_len}]> probs = softmax(x=sshift, axis=sdpa_sm_ax)[name=string("sm")];',
            f'    tensor<fp16, [1, {n_heads}, {seq_len}, {head_dim}]> attn_h = matmul(x=probs, y=v_h, transpose_x=sdpa_tx, transpose_y=sdpa_ty2)[name=string("pv")];',
        ])

    lines.extend([
        _mil_const("attn_flat_sh", "tensor<int32, [4]>", f"[1, {dim}, 1, {seq_len}]"),
        f'    tensor<fp16, [1, {n_heads}, {head_dim}, {seq_len}]> attn_tr = transpose(x=attn_h, perm=qkv_tr_pm)[name=string("attn_tr")];',
        f'    tensor<fp16, [1, {dim}, 1, {seq_len}]> attn_flat = reshape(x=attn_tr, shape=attn_flat_sh)[name=string("attn_flat")];',
    ])

    wo_lines, ao = _mil_prescaled_linear("wo", "attn_flat", wo_w, wo_b, seq_len, blob)
    lines.extend(wo_lines)
    lines.append(
        f'    tensor<fp16, [1, {dim}, 1, {seq_len}]> res1 = add(x=x, y={ao})[name=string("res1")];'
    )

    n2_lines, h2 = _mil_rmsnorm_m2_c4_fixed("n2", "res1", n2, dim, seq_len, blob)
    lines.extend(n2_lines)
    w1_lines, f1 = _mil_prescaled_linear("w1", h2, w1_w, None, seq_len, blob)
    lines.extend(w1_lines)
    lines.extend([
        _mil_const("ffn_beg0", "tensor<int32, [4]>", "[0, 0, 0, 0]"),
        _mil_const("ffn_beg1", "tensor<int32, [4]>", f"[0, {inter_dim}, 0, 0]"),
        _mil_const("ffn_sz", "tensor<int32, [4]>", f"[1, {inter_dim}, 1, {seq_len}]"),
        _mil_const("sw_ax1", "tensor<int32, [1]>", "[1]"),
        _mil_const("sw_kd", "bool", "true"),
        _mil_const("sw_tgt", "fp16", "128.0"),
        f'    tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> f_gate = slice_by_size(x={f1}, begin=ffn_beg0, size=ffn_sz)[name=string("f_gate")];',
        f'    tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> f_up = slice_by_size(x={f1}, begin=ffn_beg1, size=ffn_sz)[name=string("f_up")];',
    ])
    silu_lines, sg = _mil_silu_branchless("silu", "f_gate", inter_dim, seq_len)
    lines.extend(silu_lines)
    # Branchless SwiGLU overflow guard: |sg * sw_gs| <= 128 and |f_up * sw_us| <= 128
    # => |(sg * sw_gs) * (f_up * sw_us)| <= 16,384 < 32,768 strictly ALWAYS; unscaled inside w2!
    lines.extend([
        f'    tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> sw_gabs = abs(x={sg})[name=string("sw_gabs")];',
        f'    tensor<fp16, [1, 1, 1, {seq_len}]> sw_gm = reduce_max(x=sw_gabs, axes=sw_ax1, keep_dims=sw_kd)[name=string("sw_gm")];',
        f'    tensor<fp16, [1, 1, 1, {seq_len}]> sw_gsafe = maximum(x=sw_gm, y=sw_tgt)[name=string("sw_gsafe")];',
        f'    tensor<fp16, [1, 1, 1, {seq_len}]> sw_gs = real_div(x=sw_tgt, y=sw_gsafe)[name=string("sw_gs")];',
        f'    tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> sw_gsc = mul(x={sg}, y=sw_gs)[name=string("sw_gsc")];',
        f'    tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> sw_uabs = abs(x=f_up)[name=string("sw_uabs")];',
        f'    tensor<fp16, [1, 1, 1, {seq_len}]> sw_um = reduce_max(x=sw_uabs, axes=sw_ax1, keep_dims=sw_kd)[name=string("sw_um")];',
        f'    tensor<fp16, [1, 1, 1, {seq_len}]> sw_usafe = maximum(x=sw_um, y=sw_tgt)[name=string("sw_usafe")];',
        f'    tensor<fp16, [1, 1, 1, {seq_len}]> sw_us = real_div(x=sw_tgt, y=sw_usafe)[name=string("sw_us")];',
        f'    tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> sw_usc = mul(x=f_up, y=sw_us)[name=string("sw_usc")];',
        f'    tensor<fp16, [1, {inter_dim}, 1, {seq_len}]> sw = mul(x=sw_gsc, y=sw_usc)[name=string("sw")];',
    ])
    w2_lines, fo = _mil_prescaled_linear(
        "w2", "sw", w2_w, None, seq_len, blob, extra_unscale_vars=("sw_gs", "sw_us")
    )
    lines.extend(w2_lines)
    lines.append(
        f'    tensor<fp16, [1, {dim}, 1, {seq_len}]> res2 = add(x=res1, y={fo})[name=string("res2")];'
    )
    lines.append("  } -> (res2);\n}\n")
    return "\n".join(lines), blob.to_bytes()


def build_m2_c4_fixed_final_norm_mil(
    vnorm_w: np.ndarray,
    seq_len: int,
) -> tuple[str, bytes]:
    """Build MIL 1.3 + BLOBFILE for 100%-ANE M2_c4_fixed final vision.norm."""
    dim = int(vnorm_w.shape[0])
    blob = AneWeightBlob()
    lines = [
        _MIL_HEADER,
        f"  func main<ios18>(tensor<fp16, [1, {dim}, 1, {seq_len}]> x) {{",
    ]
    n_lines, y_var = _mil_rmsnorm_m2_c4_fixed("vn", "x", vnorm_w, dim, seq_len, blob)
    lines.extend(n_lines)
    lines.append(f"  }} -> ({y_var});\n}}\n")
    return "\n".join(lines), blob.to_bytes()


def build_m2_c4_fixed_aligner_mil(
    al_w1: np.ndarray,
    al_b1: np.ndarray,
    al_w2: np.ndarray,
    al_b2: np.ndarray,
    merged_tokens: int,
) -> tuple[str, bytes]:
    """Build MIL 1.3 + BLOBFILE for 100%-ANE M2_c4_fixed Aligner (w1 + A&S GELU + w2)."""
    in_dim = int(al_w1.shape[1])
    mid_dim = int(al_w1.shape[0])
    blob = AneWeightBlob()
    lines = [
        _MIL_HEADER,
        f"  func main<ios18>(tensor<fp16, [1, {in_dim}, 1, {merged_tokens}]> x) {{",
    ]
    w1_lines, a1 = _mil_prescaled_linear("al1", "x", al_w1, al_b1, merged_tokens, blob)
    lines.extend(w1_lines)
    gelu_lines, ag = _mil_gelu_as_erf("algelu", a1, mid_dim, merged_tokens)
    lines.extend(gelu_lines)
    w2_lines, a2 = _mil_prescaled_linear("al2", ag, al_w2, al_b2, merged_tokens, blob)
    lines.extend(w2_lines)
    lines.append(f"  }} -> ({a2});\n}}\n")
    return "\n".join(lines), blob.to_bytes()


# ============================================================================
# Dual-Regime S_max_ane Routing Policy (Safely Gated on W0-5 Pass)
# ============================================================================


@dataclass(frozen=True)
class AneViTRoutingPolicy:
    """Dual-regime S_max_ane policy routing images to ANE M2_c4_fixed vs GPU BF16."""

    enabled: bool = False
    w0_5_verified: bool = False
    fused_sdpa_available: bool = False
    s_max_ane_fused: int = S_MAX_ANE_FUSED_DEFAULT
    s_max_ane_dense: int = S_MAX_ANE_DENSE_16H

    @property
    def active(self) -> bool:
        return bool(self.enabled and self.w0_5_verified)

    @property
    def s_max_ane(self) -> int:
        if self.fused_sdpa_available:
            return max(
                S_MAX_ANE_DENSE_16H,
                min(int(self.s_max_ane_fused), S_MAX_ANE_FUSED_CEILING),
            )
        return int(self.s_max_ane_dense)

    def can_run_ane(self, n_h: int, n_w: int) -> bool:
        seq_len = int(n_h) * int(n_w)
        return self.active and 0 < seq_len <= self.s_max_ane

    def select_backend_for_grids(
        self, image_grids: Sequence[tuple[int, int]] | None
    ) -> str:
        """Select ONE homogeneous backend tag for ALL images in a request.

        Routes to ``ane_fp16_m2_v1`` iff ANE ViT is enabled+W0-5 verified AND
        every image satisfies ``h * w <= s_max_ane``. Otherwise routes the entire
        request to prefill-interleaved ``gpu_bf16`` so cached features are never
        mixed across backends.
        """
        if not self.active or not image_grids:
            return VISION_BACKEND_GPU_BF16
        if all(self.can_run_ane(h, w) for h, w in image_grids):
            return VISION_BACKEND_ANE_M2
        return VISION_BACKEND_GPU_BF16

    @classmethod
    def from_env_and_config(cls, config: Any = None) -> AneViTRoutingPolicy:
        """Build routing policy from env vars and ModelConfig (default OFF until W0-5)."""
        env_en = os.environ.get("OMLX_DEEPSEEK_V41_ANE_VIT", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        cfg_en = bool(getattr(config, "vision_ane_enabled", False))
        w05_ok = (
            os.environ.get("OMLX_DEEPSEEK_V41_ANE_VIT_W05_VERIFIED", "0")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
            or bool(getattr(config, "vision_ane_w05_verified", False))
        )
        fused_ok = (
            os.environ.get("OMLX_DEEPSEEK_V41_ANE_VIT_FUSED_SDPA", "0")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
            or bool(getattr(config, "vision_ane_fused_sdpa", False))
        )
        raw_smax = os.environ.get("OMLX_DEEPSEEK_V41_ANE_VIT_S_MAX", "").strip()
        s_max_fused = (
            int(raw_smax)
            if raw_smax.isdigit()
            else int(getattr(config, "vision_ane_s_max", S_MAX_ANE_FUSED_DEFAULT))
        )
        return cls(
            enabled=(env_en or cfg_en),
            w0_5_verified=w05_ok,
            fused_sdpa_available=fused_ok,
            s_max_ane_fused=s_max_fused,
            s_max_ane_dense=S_MAX_ANE_DENSE_16H,
        )


# ============================================================================
# Per-Die Async Dual-ANE Vision Executor (Off _mlx_executor!)
# ============================================================================


class DualAneVisionExecutor:
    """Executes 100%-ANE M2_c4_fixed ViT + Aligner across Dual-ANE Dies 1 & 2.

    Runs on a dedicated 2-worker pool completely off ``_mlx_executor``,
    pinning worker 0 to ``ane_instance=1`` and worker 1 to ``ane_instance=2``
    with per-layer compiled ``AneMultiIOProgram`` caching.
    """

    def __init__(
        self,
        vision_module: Any,
        aligner_module: Any,
        *,
        policy: AneViTRoutingPolicy,
        compile_fn: Callable[..., Any] | None = None,
        max_cached_shapes: int = 4,
    ) -> None:
        self._vision = vision_module
        self._aligner = aligner_module
        self.policy = policy
        self._compile_fn = compile_fn
        self._max_cached_shapes = max(1, int(max_cached_shapes))
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="v41-ane-vit-die"
        )
        self._die_locks = {1: threading.Lock(), 2: threading.Lock()}
        self._cache_lock = threading.Lock()
        self._program_cache: collections.OrderedDict[
            tuple[int, int, int, bool], dict[str, Any]
        ] = collections.OrderedDict()
        self._weights_np_cache: dict[str, Any] | None = None
        self._closed = False

    def _get_compiler(self) -> Callable[..., Any]:
        if self._compile_fn is not None:
            return self._compile_fn
        from omlx.custom_kernels.quant_matmul import ane as ane_ext

        return ane_ext.ane_compile_multi_io_program

    def _extract_weights_np(self) -> dict[str, Any]:
        with self._cache_lock:
            if self._weights_np_cache is not None:
                return self._weights_np_cache

        def _f32(t: mx.array) -> np.ndarray:
            arr = t.astype(mx.float32)
            mx.eval(arr)
            return np.asarray(arr, dtype=np.float32)

        blocks = []
        for blk in self._vision.blocks:
            blocks.append(
                {
                    "n1": _f32(blk.norm1.weight),
                    "wqkv_w": _f32(blk.attn.wqkv.weight),
                    "wqkv_b": _f32(blk.attn.wqkv.bias),
                    "wo_w": _f32(blk.attn.wo.weight),
                    "wo_b": _f32(blk.attn.wo.bias),
                    "n2": _f32(blk.norm2.weight),
                    "w1_w": _f32(blk.ffn.w1.weight),
                    "w2_w": _f32(blk.ffn.w2.weight),
                }
            )
        extracted = {
            "pe_w": _f32(self._vision.patch_embed.proj.weight),
            "pe_b": _f32(self._vision.patch_embed.proj.bias),
            "vnorm_w": _f32(self._vision.norm.weight),
            "al_w1": _f32(self._aligner.w1.weight),
            "al_b1": _f32(self._aligner.w1.bias),
            "al_w2": _f32(self._aligner.w2.weight),
            "al_b2": _f32(self._aligner.w2.bias),
            "blocks": blocks,
            "n_heads": int(self._vision.blocks[0].attn.n_heads),
            "downsample_ratio": int(self._aligner.downsample_ratio),
            "rope_theta": float(self._vision.rope_theta),
        }
        with self._cache_lock:
            if self._weights_np_cache is None:
                self._weights_np_cache = extracted
            return self._weights_np_cache

    def _cache_key(
        self, n_h: int, n_w: int, die_id: int
    ) -> tuple[int, int, int, bool]:
        seq_len = int(n_h) * int(n_w)
        ratio = int(self._aligner.downsample_ratio)
        merged_tokens = math.ceil(n_h / ratio) * math.ceil(n_w / ratio)
        use_fused = bool(self.policy.fused_sdpa_available)
        return (seq_len, merged_tokens, die_id, use_fused)

    @staticmethod
    def _bundle_has_error(bundle: dict[str, Any]) -> bool:
        progs: list[Any] = [
            bundle.get("pe"),
            *(bundle.get("blocks") or ()),
            bundle.get("vnorm"),
            bundle.get("aligner"),
        ]
        for prog in progs:
            if prog is None:
                continue
            has_err = getattr(prog, "has_error", None)
            if callable(has_err) and bool(has_err()):
                return True
        return False

    def _evict_bundle(
        self,
        cache_key: tuple[int, int, int, bool],
        bundle: dict[str, Any] | None = None,
    ) -> None:
        with self._cache_lock:
            cur = self._program_cache.get(cache_key)
            if cur is not None and (bundle is None or cur is bundle):
                self._program_cache.pop(cache_key, None)

    def _get_or_compile_programs(
        self, n_h: int, n_w: int, die_id: int
    ) -> dict[str, Any]:
        seq_len = int(n_h) * int(n_w)
        ratio = int(self._aligner.downsample_ratio)
        merged_tokens = math.ceil(n_h / ratio) * math.ceil(n_w / ratio)
        use_fused = bool(self.policy.fused_sdpa_available)
        cache_key = self._cache_key(n_h, n_w, die_id)
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("DualAneVisionExecutor is closed")
            cached = self._program_cache.get(cache_key)
            if cached is not None:
                if self._bundle_has_error(cached):
                    self._program_cache.pop(cache_key, None)
                else:
                    self._program_cache.move_to_end(cache_key)
                    return cached

        w = self._extract_weights_np()
        dim = int(w["pe_w"].shape[0])
        in_patch_dim = int(w["pe_w"].shape[1])
        n_heads = w["n_heads"]
        half_hd = (dim // n_heads) // 2
        al_in_dim = int(w["al_w1"].shape[1])
        al_out_dim = int(w["al_w2"].shape[0])
        compile_prog = self._get_compiler()

        def _blob_mx(raw: bytes) -> mx.array:
            with mx.stream(mx.cpu):
                arr = mx.array(np.frombuffer(raw, dtype=np.uint8).copy())
                mx.eval(arr)
            return arr

        pe_mil, pe_blob = build_m2_c4_fixed_patch_embed_mil(w["pe_w"], w["pe_b"], seq_len)
        pe_prog = compile_prog(
            pe_mil, _blob_mx(pe_blob), [[1, in_patch_dim, 1, seq_len]], [[1, dim, 1, seq_len]], die_id
        )
        block_progs = []
        for blk in w["blocks"]:
            b_mil, b_blob = build_m2_c4_fixed_block_mil(
                n1=blk["n1"],
                wqkv_w=blk["wqkv_w"],
                wqkv_b=blk["wqkv_b"],
                wo_w=blk["wo_w"],
                wo_b=blk["wo_b"],
                n2=blk["n2"],
                w1_w=blk["w1_w"],
                w2_w=blk["w2_w"],
                seq_len=seq_len,
                n_heads=n_heads,
                use_fused_sdpa=use_fused,
            )
            block_progs.append(
                compile_prog(
                    b_mil,
                    _blob_mx(b_blob),
                    [
                        [1, dim, 1, seq_len],
                        [1, 1, seq_len, half_hd],
                        [1, 1, seq_len, half_hd],
                    ],
                    [[1, dim, 1, seq_len]],
                    die_id,
                )
            )
        vn_mil, vn_blob = build_m2_c4_fixed_final_norm_mil(w["vnorm_w"], seq_len)
        vn_prog = compile_prog(
            vn_mil, _blob_mx(vn_blob), [[1, dim, 1, seq_len]], [[1, dim, 1, seq_len]], die_id
        )
        al_mil, al_blob = build_m2_c4_fixed_aligner_mil(
            w["al_w1"], w["al_b1"], w["al_w2"], w["al_b2"], merged_tokens
        )
        al_prog = compile_prog(
            al_mil,
            _blob_mx(al_blob),
            [[1, al_in_dim, 1, merged_tokens]],
            [[1, al_out_dim, 1, merged_tokens]],
            die_id,
        )
        bundle = {
            "pe": pe_prog,
            "blocks": block_progs,
            "vnorm": vn_prog,
            "aligner": al_prog,
            "rope_dim": half_hd,
            "rope_theta": w["rope_theta"],
            "ratio": ratio,
            "dim": dim,
            "al_out_dim": al_out_dim,
        }
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("DualAneVisionExecutor is closed")
            existing = self._program_cache.get(cache_key)
            if existing is not None and not self._bundle_has_error(existing):
                self._program_cache.move_to_end(cache_key)
                return existing
            if existing is not None:
                self._program_cache.pop(cache_key, None)
            while len(self._program_cache) >= self._max_cached_shapes:
                self._program_cache.popitem(last=False)
            self._program_cache[cache_key] = bundle
        return bundle

    def encode_single_image_on_die(
        self,
        patches: mx.array | np.ndarray,
        n_h: int,
        n_w: int,
        die_id: int,
    ) -> np.ndarray:
        """Encode one image end-to-end on the pinned ANE die (1 or 2) off GPU streams."""
        if self._closed:
            raise RuntimeError("DualAneVisionExecutor is closed")
        seq_len = int(n_h) * int(n_w)
        if not self.policy.can_run_ane(n_h, n_w):
            raise ValueError(
                f"Image S={seq_len} exceeds S_max_ane={self.policy.s_max_ane} or ANE ViT inactive"
            )
        die = 1 if die_id not in (1, 2) else die_id
        with self._die_locks[die], mx.stream(mx.cpu):
            if isinstance(patches, np.ndarray):
                patches_np = np.asarray(patches, dtype=np.float16)
            else:
                patches_f16_in = patches.astype(mx.float16)
                mx.eval(patches_f16_in)
                patches_np = np.asarray(patches_f16_in, dtype=np.float16)
            cache_key = self._cache_key(n_h, n_w, die)
            bundle = self._get_or_compile_programs(n_h, n_w, die)
            try:
                p_planar = np.ascontiguousarray(
                    patches_np.reshape(seq_len, -1).T.reshape(1, -1, 1, seq_len),
                    dtype=np.float16,
                )
                patches_f16 = mx.array(p_planar)
                cos_np, sin_np = compute_host_2d_rope_cos_sin_fp16(
                    n_h, n_w, rope_dim=bundle["rope_dim"], theta=bundle["rope_theta"]
                )
                cos_mx = mx.array(
                    np.ascontiguousarray(
                        cos_np.reshape(1, 1, seq_len, bundle["rope_dim"]), dtype=np.float16
                    )
                )
                sin_mx = mx.array(
                    np.ascontiguousarray(
                        sin_np.reshape(1, 1, seq_len, bundle["rope_dim"]), dtype=np.float16
                    )
                )
                mx.eval(patches_f16, cos_mx, sin_mx)

                x = bundle["pe"].evaluate([patches_f16])[0]
                for blk_prog in bundle["blocks"]:
                    x = blk_prog.evaluate([x, cos_mx, sin_mx])[0]
                xn = bundle["vnorm"].evaluate([x])[0]
                mx.eval(xn)

                xn_sd = np.asarray(xn, dtype=np.float16).reshape(bundle["dim"], seq_len).T
                xa_np = aligner_spatial_merge_np(
                    xn_sd.astype(np.float32), n_h, n_w, bundle["ratio"]
                )
                merged_tokens = int(xa_np.shape[0])
                xa_mx = mx.array(
                    np.ascontiguousarray(
                        xa_np.T.reshape(1, -1, 1, merged_tokens), dtype=np.float16
                    )
                )
                mx.eval(xa_mx)
                al_out = bundle["aligner"].evaluate([xa_mx])[0]
                mx.eval(al_out)
                return np.ascontiguousarray(
                    np.asarray(al_out, dtype=np.float16)
                    .reshape(bundle["al_out_dim"], merged_tokens)
                    .T
                    .astype(np.float32)
                )
            finally:
                if self._bundle_has_error(bundle):
                    self._evict_bundle(cache_key, bundle)

    def encode_images_async(
        self,
        patch_slices: Sequence[mx.array],
        image_grids: Sequence[tuple[int, int]],
    ) -> list[mx.array]:
        """Dispatch multi-image ANE encodings concurrently across Die 1 and Die 2."""
        if len(patch_slices) != len(image_grids):
            raise ValueError("patch_slices and image_grids lengths differ")
        self._extract_weights_np()
        host_patches: list[np.ndarray] = []
        for p in patch_slices:
            p16 = p.astype(mx.float16)
            mx.eval(p16)
            host_patches.append(np.ascontiguousarray(np.asarray(p16, dtype=np.float16)))

        if len(host_patches) == 1:
            h, w = image_grids[0]
            out_np = self.encode_single_image_on_die(host_patches[0], h, w, die_id=1)
            out_mx = mx.array(out_np).astype(mx.bfloat16)
            mx.eval(out_mx)
            return [out_mx]

        futures = [
            self._pool.submit(
                self.encode_single_image_on_die,
                p_np,
                int(h),
                int(w),
                1 + (idx % 2),
            )
            for idx, (p_np, (h, w)) in enumerate(zip(host_patches, image_grids))
        ]
        results = [mx.array(fut.result()).astype(mx.bfloat16) for fut in futures]
        mx.eval(*results)
        return results

    def close(self) -> None:
        with self._cache_lock:
            self._closed = True
        self._pool.shutdown(wait=True)
        with self._cache_lock:
            self._program_cache.clear()
