# SPDX-License-Identifier: MIT
"""Fused single-token MoE for DeepSeek V4.1 decode: 3 dispatches instead of ~30.

Follows DeepSeek-V4.1-Flash-1017 inference/model.py (Gate, Expert, MoE) and kernel.py:
  gate:    scores = sqrt(softplus(linear(x.float(), W.float()) / gate_temp)), softplus with
           torch's threshold 20; top-k of (scores + bias) picks experts, weights are the
           unbiased scores, w / (sum(w) + 1e-20) * route_scale
  expert:  act_quant(x) -> fp4/fp8/affine GEMM -> bf16 gate, up; clamp(up, +-limit),
           min(gate, limit); silu(gate) * up * weight in fp32 -> bf16 -> act_quant ->
           w2 GEMM -> bf16
  combine: fp32 sum of the routed bf16 outputs plus the shared expert's, stored as bf16
Every bf16/fp8 rounding point above is reproduced exactly. Free (unspecified in the
reference): fp32 accumulation order of each GEMM row and of the expert sum, the order of
tied top-k candidates, and the transcendentals (exp, log1p, sqrt). Weight times activation
products are exact in fp32 (fp4 or fp8 times a power-of-two scale times bf16), so each
GEMM row differs from any other fp32 order by at most gamma_K * sum|x_i w_i| before its
bf16 rounding (K = 5120 or 2304, gamma_K = K 2^-24 / (1 - K 2^-24)). Affine weights (oQ
exports) add scale * sum(q x) + bias * sum(x) per group, the order MLX's qdot uses.

Why this differs from upstream oMLX's decode MoE (language.MoE): same math, but gate, top-k,
quantization, the seven expert GEMMs, SwiGLU and the combine run in three kernels with the
selected experts' packed MXFP4 / MXFP8 / affine weights read in place (weight_format).
"""

import os
from functools import cache

import mlx.core as mx

from .activation import quantize_paired_swiglu_activation, quantize_swiglu_activation
from .convert import expand_2d_mxfp8_scales_for_dequant, is_mxfp8_2d_scale_tensor
from .routing import combine_sorted_experts

_HEADER = r"""
#include <metal_simdgroup_matrix>
constant float FP4_VALUES[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float e8m0(uchar s) { return s == 0 ? 0x1p-127f : as_type<float>(uint(s) << 23); }
inline float e4m3(uint code) {
    const uint a = code & 127u, e = a >> 3, m = a & 7u;
    const float v = e == 0 ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (code & 128u) ? -v : v;
}
// act_quant scale for an amax already floored at 1e-4 (kernel.py fast_round_scale).
inline float act_scale(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
// E4M3FN round-to-nearest-even of a value already clamped to [-448, 448].
inline float round_e4m3(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}
// One act_quant(inplace) element: x / s clamped, cast to fp8, times s, cast to bf16.
inline float act_quant_value(float x, float s) {
    return float(bfloat16_t(round_e4m3(clamp(x / s, -448.0f, 448.0f)) * s));
}
// Exact FP8 E4M3 / FP4 E2M1 decode via fp16 bit patterns: shifting the code's exponent and
// mantissa bits into an fp16 encoding gives value * 2^-8 (E4M3) or value * 2^-14 (E2M1) for
// normal and subnormal codes alike. Products with act_quant-ed inputs (<= 4 significant bits,
// magnitude >= 2^-31) are exact in fp32 either way, and multiplying the group partial by 2^8 /
// 2^14 before the e8m0 scale is exact (no overflow or underflow at these magnitudes), so the
// per-group partial equals the reference's partial * scale for the same summation order.
// Codes are decoded two at a time: two codes 16 bits apart in a packed word become the two
// fp16 halves of one half2 with the same 32-bit masks and shifts, half the integer work of
// decoding them one by one (decode issue bounds these GEMVs: B=1..8 decode +4..9%).
// v[j] = E2M1 code j (bits 4j..4j+3) of p, times 2^-14.
inline void fp4_decode8(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
// v[j] = E4M3 code j (bits 8j..8j+7) of p, times 2^-8.
inline void fp8_decode4(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}
// ROWS rows of an MXFP8 matrix ([*, K] bytes as uint32, one e8m0 scale per 32) dotted with an
// fp32 vector; each lane covers 8 contiguous values per step (MLX qmv_fast layout), x is
// loaded once per step and reused for all ROWS rows. fp32 accumulation order is free.
// The last step may cover fewer lanes (a tensor-parallel 1152-wide down projection).
template <int K, int ROWS, bool S2D = false, typename W, typename S, typename X>
inline void fp8_rows(W w, S s, uint row0, X x, uint lane, thread float* acc) {
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 8; k < uint(K); k += 256) {
        float xv[8];
        for (int i = 0; i < 8; ++i) xv[i] = x[k + i];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 4) + k / 4;
            const uint p0 = wr[0], p1 = wr[1];
            float a = 0.0f;
            float wv[8];
            fp8_decode4(p0, wv); fp8_decode4(p1, wv + 4);
            for (int j = 0; j < 8; ++j) a += wv[j] * xv[j];
            const size_t sr = S2D ? size_t((row0 + r) >> 5) : size_t(row0 + r);
            acc[r] += (a * 256.0f) * e8m0(s[sr * (K / 32) + k / 32]);
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// fp8_rows for NB activation vectors (x + b * XS) sharing each weight load: the per-vector
// arithmetic is fp8_rows' (same lane split, same in-group order), so each vector's result
// is the single-vector result. acc[r * NB + b]. The ROWS weight groups are decoded once per
// step and each vector's 8 values are loaded once and applied to all ROWS rows: loading x
// per (row, vector) made the activation loads 4x the needed ones, which bound the kernel
// from NB = 4 up (wo_b at NB = 8: 35 GB/s).
template <int K, int ROWS, int NB, bool S2D = false, typename W, typename S, typename X>
inline void fp8_rows_nb(W w, S s, uint row0, X x, uint XS, uint lane, thread float* acc) {
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = 0.0f;
    for (uint k = lane * 8; k < uint(K); k += 256) {
        float wv[ROWS][8], sc[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 4) + k / 4;
            const uint p0 = wr[0], p1 = wr[1];
            fp8_decode4(p0, wv[r]); fp8_decode4(p1, wv[r] + 4);
            const size_t sr = S2D ? size_t((row0 + r) >> 5) : size_t(row0 + r);
            sc[r] = e8m0(s[sr * (K / 32) + k / 32]);
        }
        for (int b = 0; b < NB; ++b) {
            const auto xb = x + size_t(b) * XS + k;
            float xv[8];
            for (int j = 0; j < 8; ++j) xv[j] = float(xb[j]);
            for (int r = 0; r < ROWS; ++r) {
                float a = 0.0f;
                for (int j = 0; j < 8; ++j) a += wv[r][j] * xv[j];
                acc[r * NB + b] += (a * 256.0f) * sc[r];
            }
        }
    }
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = simd_sum(acc[i]);
}
// fp8_rows_nb on simdgroup matrices, for batches (NB >= 2): rows r0..r0+7 of an MXFP8 matrix
// against NB <= 8 activation vectors (x + b * XS; vectors >= NB read as 0), written to
// tile[row * 8 + vector] in threadgroup memory. Per 32-wide scale group a lane loads 8
// contiguous weight bytes and float4 slices of two vectors feeding 4 MMAs (k-columns
// base + 4c + j); the group sum is scaled by the row's e8m0 scale and accumulated, and the KS
// simdgroups splitting K are summed in order. Why this is correct: every product is the
// same exact fp8 x act_quant product as in fp8_rows; only the fp32 summation order differs,
// which the reference leaves free (tensor-core order). Versus fp8_rows_nb it is not bitwise
// equal: on real 1017 weights both match bf16(exact float64 dot) on >= 99.9% of outputs and
// stay far inside the fp32 accumulation bound K * 2^-24 * sum|w x| (mma_accuracy.py).
// It has threadgroup barriers: every simdgroup of the threadgroup must call it.
template <int K, int KS, int NB, bool S2D = false, typename W, typename S, typename X>
inline void fp8_mma8(W w, S s, uint r0, X x, uint XS, uint lane, uint ks,
                     threadgroup float* red, threadgroup float* tile) {
    constexpr int G = K / 32;
    static_assert(K % 32 == 0 && G % KS == 0, "K split must cover whole scale groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> acc, part, a, b;
    acc.thread_elements()[0] = 0.0f; acc.thread_elements()[1] = 0.0f;
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K / 4));
    const size_t sr = S2D ? size_t((r0 + fm) >> 5) : size_t(r0 + fm);
    const auto srow = s + sr * G;
    const bool v0 = int(fn) < NB, v1 = int(fn + 1) < NB;
    const auto x0 = x + size_t(v0 ? fn : 0) * XS;
    const auto x1 = x + size_t(v1 ? fn + 1 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        const uint base = uint(g) * 32;
        const uint2 wb = *reinterpret_cast<const device uint2*>(wrow + base + 4 * fn);
        const float4 xa = v0 ? float4(x0[base + 4 * fm], x0[base + 4 * fm + 1], x0[base + 4 * fm + 2], x0[base + 4 * fm + 3]) : float4(0.0f);
        const float4 xb = v1 ? float4(x1[base + 4 * fm], x1[base + 4 * fm + 1], x1[base + 4 * fm + 2], x1[base + 4 * fm + 3]) : float4(0.0f);
        part.thread_elements()[0] = 0.0f; part.thread_elements()[1] = 0.0f;
        float wx[4], wy[4];
        fp8_decode4(wb.x, wx); fp8_decode4(wb.y, wy);
        for (int j = 0; j < 4; ++j) {
            a.thread_elements()[0] = wx[j];
            a.thread_elements()[1] = wy[j];
            b.thread_elements()[0] = xa[j];
            b.thread_elements()[1] = xb[j];
            simdgroup_multiply_accumulate(part, a, b, part);
        }
        const float sc = e8m0(srow[g]) * 256.0f;
        acc.thread_elements()[0] += part.thread_elements()[0] * sc;
        acc.thread_elements()[1] += part.thread_elements()[1] * sc;
    }
    red[ks * 64 + fm * 8 + fn] = acc.thread_elements()[0];
    red[ks * 64 + fm * 8 + fn + 1] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 2; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[q * 64 + fm * 8 + fn + e];
            tile[fm * 8 + fn + e] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// Same for MXFP4 (8 values per uint32): 16 contiguous values per lane per step when K allows
// (K % 512 == 0), else 8 (e.g. the 2304-wide expert down projection).
template <int K, int ROWS, typename W, typename S, typename X>
inline void fp4_rows(W w, S s, uint row0, X x, uint lane, thread float* acc) {
    constexpr int NW = (K % 512 == 0) ? 2 : 1;      // uint32 words per lane per step
    static_assert(K % 32 == 0, "K must be a multiple of the 32-wide scale groups");
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 8 * NW; k < uint(K); k += 256 * NW) {
        float xv[8 * NW];
        for (int i = 0; i < 8 * NW; ++i) xv[i] = x[k + i];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = w + size_t(row0 + r) * (K / 8) + k / 8;
            float a = 0.0f;
            for (int q = 0; q < NW; ++q) {
                float wv[8];
                fp4_decode8(wr[q], wv);
                for (int j = 0; j < 8; ++j) a += wv[j] * xv[8 * q + j];
            }
            acc[r] += (a * 16384.0f) * e8m0(s[size_t(row0 + r) * (K / 32) + k / 32]);
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// oQh rows (w = rscale * (q - center), MLX code packing) read as affine rows of one group: the
// row scale, and bias -center * scale.
template <int BITS, typename S>
struct oqh_bias {
    S s;
    float operator[](size_t g) const { return -0.5f * float((1 << BITS) - 1) * float(s[g]); }
};
template <int BITS, typename S>
inline oqh_bias<BITS, S> oqh_biases(S s) { return {s}; }
// Affine weights (MLX layout, as oQ exports store them) at 3 or 5 bits, read like MLX's qdot: x is
// pre-scaled per term so each code is multiplied masked in place; a code that straddles a byte
// gives two terms. A lane covers 16 contiguous values: aff_x16 gives their terms' x and their sum,
// aff_w16 one row's masked codes. Their dot is order-fixed (explicit fma), so the one- and
// multi-vector helpers give a vector the same value.
template <int BITS>
constexpr int aff_terms16() {
    static_assert(BITS == 3 || BITS == 5, "other widths are read by aff8_rows");
    return BITS == 3 ? 20 : 24;
}
template <int BITS, typename X>
inline float aff_x16(X x, thread float* t) {
    float xv[16], sum = 0.0f;
    for (int i = 0; i < 16; ++i) { xv[i] = float(x[i]); sum += xv[i]; }
    if (BITS == 3) {
        for (int i = 0, o = 0; i < 16; i += 8, o += 10) {
            t[o] = xv[i]; t[o + 1] = xv[i + 1] / 8.0f; t[o + 2] = xv[i + 2] / 64.0f; t[o + 3] = xv[i + 2] * 4.0f;
            t[o + 4] = xv[i + 3] / 2.0f; t[o + 5] = xv[i + 4] / 16.0f; t[o + 6] = xv[i + 5] / 128.0f; t[o + 7] = xv[i + 5] * 2.0f;
            t[o + 8] = xv[i + 6] / 4.0f; t[o + 9] = xv[i + 7] / 32.0f;
        }
    } else {
        for (int i = 0, o = 0; i < 16; i += 8, o += 12) {
            t[o] = xv[i]; t[o + 1] = xv[i + 1] / 32.0f; t[o + 2] = xv[i + 1] * 8.0f; t[o + 3] = xv[i + 2] / 4.0f;
            t[o + 4] = xv[i + 3] / 128.0f; t[o + 5] = xv[i + 3] * 2.0f; t[o + 6] = xv[i + 4] / 16.0f; t[o + 7] = xv[i + 4] * 16.0f;
            t[o + 8] = xv[i + 5] / 2.0f; t[o + 9] = xv[i + 6] / 64.0f; t[o + 10] = xv[i + 6] * 4.0f; t[o + 11] = xv[i + 7] / 8.0f;
        }
    }
    return sum;
}
template <int BITS>
inline void aff_w16(const device uchar* p, thread float* m) {
    if (BITS == 3) {
        for (int i = 0; i < 2; ++i) {
            const uint b0 = p[3 * i], b1 = p[3 * i + 1], b2 = p[3 * i + 2];
            thread float* o = m + 10 * i;
            o[0] = float(b0 & 0x07u); o[1] = float(b0 & 0x38u); o[2] = float(b0 & 0xc0u); o[3] = float(b1 & 0x01u);
            o[4] = float(b1 & 0x0eu); o[5] = float(b1 & 0x70u); o[6] = float(b1 & 0x80u); o[7] = float(b2 & 0x03u);
            o[8] = float(b2 & 0x1cu); o[9] = float(b2 & 0xe0u);
        }
    } else {
        for (int i = 0; i < 2; ++i) {
            const device uchar* q = p + 5 * i;
            thread float* o = m + 12 * i;
            o[0] = float(q[0] & 0x1fu); o[1] = float(q[0] & 0xe0u); o[2] = float(q[1] & 0x03u); o[3] = float(q[1] & 0x7cu);
            o[4] = float(q[1] & 0x80u); o[5] = float(q[2] & 0x0fu); o[6] = float(q[2] & 0xf0u); o[7] = float(q[3] & 0x01u);
            o[8] = float(q[3] & 0x3eu); o[9] = float(q[3] & 0xc0u); o[10] = float(q[4] & 0x07u); o[11] = float(q[4] & 0xf8u);
        }
    }
}
// ROWS rows of an affine matrix (MLX layout: K * BITS / 32 uint32 words per row, a scale and
// bias per GS values) dotted with an fp32 vector: scale * sum(q x) + bias * sum(x) per lane slice.
template <int K, int ROWS, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff16_rows(W w, S s, B b, uint row0, X x, uint lane, thread float* acc) {
    static_assert(K % GS == 0 && GS % 16 == 0, "K must be a multiple of whole 16-value groups");
    constexpr int NT = aff_terms16<BITS>();
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * 16; k < uint(K); k += 512) {
        float t[NT];
        const float xs = aff_x16<BITS>(x + k, t);
        for (int r = 0; r < ROWS; ++r) {
            float m[NT];
            aff_w16<BITS>(reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8, m);
            float a = 0.0f;
            for (int i = 0; i < NT; ++i) a = fma(m[i], t[i], a);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            acc[r] = fma(float(s[g]), a, fma(float(b[g]), xs, acc[r]));
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// aff16_rows for NB vectors (x + v * XS) sharing each row's masked codes.
template <int K, int ROWS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff16_rows_nb(W w, S s, B b, uint row0, X x, uint XS, uint lane, thread float* acc) {
    static_assert(K % GS == 0 && GS % 16 == 0, "K must be a multiple of whole 16-value groups");
    constexpr int NT = aff_terms16<BITS>();
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = 0.0f;
    for (uint k = lane * 16; k < uint(K); k += 512) {
        float m[ROWS][NT], sc[ROWS], bi[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            aff_w16<BITS>(reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8, m[r]);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            sc[r] = float(s[g]);
            bi[r] = float(b[g]);
        }
        for (int v = 0; v < NB; ++v) {
            float t[NT];
            const float xs = aff_x16<BITS>(x + size_t(v) * XS + k, t);
            for (int r = 0; r < ROWS; ++r) {
                float a = 0.0f;
                for (int i = 0; i < NT; ++i) a = fma(m[r][i], t[i], a);
                acc[r * NB + v] = fma(sc[r], a, fma(bi[r], xs, acc[r * NB + v]));
            }
        }
    }
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = simd_sum(acc[i]);
}
// Affine weights read with shifts, 8 contiguous values per lane per step (rows at 6 or 8 bits,
// matrix tiles at every width). q[j] = code of value j of the 8 values starting at byte p.
template <int BITS>
inline void affine_codes8(const device uchar* p, thread float* q) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if (BITS == 8) {
        const uint2 v = *reinterpret_cast<const device uint2*>(p);
        for (int j = 0; j < 4; ++j) { q[j] = float((v.x >> (8 * j)) & MASK); q[j + 4] = float((v.y >> (8 * j)) & MASK); }
    } else if (BITS == 4) {
        const uint v = *reinterpret_cast<const device uint*>(p);
        for (int j = 0; j < 8; ++j) q[j] = float((v >> (4 * j)) & MASK);
    } else if (BITS == 2) {
        const uint v = *reinterpret_cast<const device ushort*>(p);
        for (int j = 0; j < 8; ++j) q[j] = float((v >> (2 * j)) & MASK);
    } else if (BITS == 6) {   // 6 bytes
        const device ushort* h = reinterpret_cast<const device ushort*>(p);
        const uint lo = uint(h[0]) | (uint(h[1]) << 16), hi = h[2];
        for (int j = 0; j < 5; ++j) q[j] = float((lo >> (6 * j)) & MASK);
        q[5] = float(((lo >> 30) | (hi << 2)) & MASK);
        q[6] = float((hi >> 4) & MASK);
        q[7] = float((hi >> 10) & MASK);
    } else {   // 3 or 5 bits: 3 or 5 bytes, byte aligned
        uint lo = 0, hi = 0;
        for (int i = 0; i < min(BITS, 4); ++i) lo |= uint(p[i]) << (8 * i);
        if (BITS > 4) hi = p[4];
        for (int j = 0; j < 8; ++j) {
            const int bit = BITS * j;
            const uint v = bit + BITS <= 32 ? lo >> bit : bit >= 32 ? hi >> (bit - 32) : (lo >> bit) | (hi << (32 - bit));
            q[j] = float(v & MASK);
        }
    }
}
// The codes one lane reads per step in aff8_rows / aff8_rows_nb: 16 at 2 bits (one uint32), else 8.
template <int BITS>
constexpr int aff_lane_codes() { return BITS == 2 ? 16 : 8; }
// 2- and 4-bit codes are masked in place, as MLX's qdot does: q[j] = code j * 2^e(j), against x
// pre-scaled by aff_unit<BITS>(j) = 2^-e(j). Power-of-two scaling is exact, so q[j] * x[j] = code * x.
// At 2 bits one half2 takes codes j and j + 8 in its 10-bit mantissas; codes 5..7 are shifted down first.
template <int BITS>
inline int aff_exp(int j) { const int p = j % 8; return BITS == 2 ? 2 * (p < 5 ? p : p - 5) : BITS * j; }
template <int BITS>
inline float aff_unit(int j) { return (BITS == 2 || BITS == 4) ? as_type<float>(uint(127 - aff_exp<BITS>(j)) << 23) : 1.0f; }
template <int BITS>
inline void affine_codes_lane(const device uchar* p, thread float* q) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if (BITS == 2) {
        const uint v = *reinterpret_cast<const device uint*>(p);
        for (int t = 0; t < 8; ++t) {
            const uint src = t < 5 ? v : v >> 10;
            const half2 h = as_type<half2>((src & (0x00030003u << aff_exp<2>(t))) | 0x64006400u) - half2(1024.0h);
            q[t] = float(h.x);
            q[t + 8] = float(h.y);
        }
    } else if (BITS == 4) {
        const uint v = *reinterpret_cast<const device uint*>(p);
        for (int j = 0; j < aff_lane_codes<BITS>(); ++j) q[j] = float(v & (MASK << (BITS * j)));
    } else {
        affine_codes8<BITS>(p, q);
    }
}
template <int K, int ROWS, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff8_rows(W w, S s, B b, uint row0, X x, uint lane, thread float* acc) {
    constexpr int N = aff_lane_codes<BITS>();
    static_assert(K % GS == 0 && GS % N == 0, "K must be a multiple of whole lane steps");
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k = lane * N; k < uint(K); k += 32 * N) {
        float xv[N], xs = 0.0f;
        for (int i = 0; i < N; ++i) { xv[i] = float(x[k + i]); xs += xv[i]; }
        for (int i = 0; i < N; ++i) xv[i] *= aff_unit<BITS>(i);
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8;
            float q[N];
            affine_codes_lane<BITS>(wr, q);
            float a = 0.0f;
            for (int j = 0; j < N; ++j) a = fma(q[j], xv[j], a);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            acc[r] = fma(float(s[g]), a, fma(float(b[g]), xs, acc[r]));
        }
    }
    for (int r = 0; r < ROWS; ++r) acc[r] = simd_sum(acc[r]);
}
// aff8_rows for NB vectors sharing each weight decode; per vector the arithmetic is aff8_rows'.
template <int K, int ROWS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff8_rows_nb(W w, S s, B b, uint row0, X x, uint XS, uint lane, thread float* acc) {
    constexpr int N = aff_lane_codes<BITS>();
    static_assert(K % GS == 0 && GS % N == 0, "K must be a multiple of whole lane steps");
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = 0.0f;
    for (uint k = lane * N; k < uint(K); k += 32 * N) {
        float q[ROWS][N], sc[ROWS], bi[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const auto wr = reinterpret_cast<const device uchar*>(w + size_t(row0 + r) * (K * BITS / 32)) + k * BITS / 8;
            affine_codes_lane<BITS>(wr, q[r]);
            const size_t g = size_t(row0 + r) * (K / GS) + k / GS;
            sc[r] = float(s[g]);
            bi[r] = float(b[g]);
        }
        for (int v = 0; v < NB; ++v) {
            const auto xb = x + size_t(v) * XS + k;
            float xv[N], xs = 0.0f;
            for (int i = 0; i < N; ++i) { xv[i] = float(xb[i]); xs += xv[i]; }
            for (int i = 0; i < N; ++i) xv[i] *= aff_unit<BITS>(i);
            for (int r = 0; r < ROWS; ++r) {
                float a = 0.0f;
                for (int j = 0; j < N; ++j) a = fma(q[r][j], xv[j], a);
                acc[r * NB + v] = fma(sc[r], a, fma(bi[r], xs, acc[r * NB + v]));
            }
        }
    }
    for (int i = 0; i < ROWS * NB; ++i) acc[i] = simd_sum(acc[i]);
}
// fp8_mma8 for affine weights: rows r0..r0+7 against NB <= 8 vectors on simdgroup matrices, with
// fp8_mma8's k mapping (column c of a 32-value sub-block is k = base + 4c + j for MMA j), so a lane
// decodes 8 contiguous codes of its row. Per GS-group: scale * sum(q x) (MMA) + bias * sum(x). A
// vector's result does not depend on NB, so one-token decode and verify blocks agree bitwise.
template <int K, int KS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff_mma8(W w, S s, B b, uint r0, X x, uint XS, uint lane, uint ks,
                     threadgroup float* red, threadgroup float* tile) {
    constexpr int G = K / GS;
    static_assert(GS % 32 == 0 && G % KS == 0, "K split must cover whole groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> part, a, bm;
    float acc0 = 0.0f, acc1 = 0.0f;
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K * BITS / 32));
    const bool v0 = int(fn) < NB, v1 = int(fn + 1) < NB;
    const auto x0 = x + size_t(v0 ? fn : 0) * XS;
    const auto x1 = x + size_t(v1 ? fn + 1 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        part.thread_elements()[0] = 0.0f; part.thread_elements()[1] = 0.0f;
        float xs0 = 0.0f, xs1 = 0.0f;
        for (int sb = 0; sb < GS / 32; ++sb) {
            const uint base = uint(g) * GS + uint(sb) * 32;
            float q[8], xa[4], xb[4];
            affine_codes8<BITS>(wrow + (base + 4 * fn) * BITS / 8, q);
            for (int j = 0; j < 4; ++j) {
                xa[j] = v0 ? float(x0[base + 4 * fm + j]) : 0.0f;
                xb[j] = v1 ? float(x1[base + 4 * fm + j]) : 0.0f;
                xs0 += xa[j]; xs1 += xb[j];
            }
            for (int j = 0; j < 4; ++j) {
                a.thread_elements()[0] = q[j];
                a.thread_elements()[1] = q[j + 4];
                bm.thread_elements()[0] = xa[j];
                bm.thread_elements()[1] = xb[j];
                simdgroup_multiply_accumulate(part, a, bm, part);
            }
        }
        xs0 += simd_shuffle_xor(xs0, 2u); xs0 += simd_shuffle_xor(xs0, 4u); xs0 += simd_shuffle_xor(xs0, 16u);
        xs1 += simd_shuffle_xor(xs1, 2u); xs1 += simd_shuffle_xor(xs1, 4u); xs1 += simd_shuffle_xor(xs1, 16u);
        const size_t gi = size_t(r0 + fm) * G + g;
        const float sc = float(s[gi]), bi = float(b[gi]);
        acc0 = fma(sc, part.thread_elements()[0], fma(bi, xs0, acc0));
        acc1 = fma(sc, part.thread_elements()[1], fma(bi, xs1, acc1));
    }
    red[ks * 64 + fm * 8 + fn] = acc0;
    red[ks * 64 + fm * 8 + fn + 1] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 2; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[q * 64 + fm * 8 + fn + e];
            tile[fm * 8 + fn + e] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// fp8_mma8 / aff_mma8 for 9..16 vectors: each weight fragment is decoded once and multiplied
// into two column tiles (vectors 0..7 -> tile0, 8..15 -> tile1). Each tile keeps the 8-vector
// helper's per-vector arithmetic, so a vector gets the same value as from fp8_mma8 / aff_mma8.
// red holds 2 * KS * 64 floats. Every simdgroup of the threadgroup must call it.
template <int K, int KS, int NB, bool S2D = false, typename W, typename S, typename X>
inline void fp8_mma16(W w, S s, uint r0, X x, uint XS, uint lane, uint ks,
                      threadgroup float* red, threadgroup float* tile0, threadgroup float* tile1) {
    constexpr int G = K / 32;
    static_assert(K % 32 == 0 && G % KS == 0 && NB > 8 && NB <= 16, "K split must cover whole scale groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> part0, part1, a, b0, b1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K / 4));
    const size_t sr = S2D ? size_t((r0 + fm) >> 5) : size_t(r0 + fm);
    const auto srow = s + sr * G;
    const bool v2 = int(fn + 8) < NB, v3 = int(fn + 9) < NB;
    const auto x0 = x + size_t(fn) * XS, x1 = x + size_t(fn + 1) * XS;
    const auto x2 = x + size_t(v2 ? fn + 8 : 0) * XS, x3 = x + size_t(v3 ? fn + 9 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        const uint base = uint(g) * 32;
        const uint2 wb = *reinterpret_cast<const device uint2*>(wrow + base + 4 * fn);
        const uint xo = base + 4 * fm;
        const float4 xa = float4(x0[xo], x0[xo + 1], x0[xo + 2], x0[xo + 3]);
        const float4 xb = float4(x1[xo], x1[xo + 1], x1[xo + 2], x1[xo + 3]);
        const float4 xc = v2 ? float4(x2[xo], x2[xo + 1], x2[xo + 2], x2[xo + 3]) : float4(0.0f);
        const float4 xd = v3 ? float4(x3[xo], x3[xo + 1], x3[xo + 2], x3[xo + 3]) : float4(0.0f);
        part0.thread_elements()[0] = 0.0f; part0.thread_elements()[1] = 0.0f;
        part1.thread_elements()[0] = 0.0f; part1.thread_elements()[1] = 0.0f;
        float wx[4], wy[4];
        fp8_decode4(wb.x, wx); fp8_decode4(wb.y, wy);
        for (int j = 0; j < 4; ++j) {
            a.thread_elements()[0] = wx[j];
            a.thread_elements()[1] = wy[j];
            b0.thread_elements()[0] = xa[j];
            b0.thread_elements()[1] = xb[j];
            b1.thread_elements()[0] = xc[j];
            b1.thread_elements()[1] = xd[j];
            simdgroup_multiply_accumulate(part0, a, b0, part0);
            simdgroup_multiply_accumulate(part1, a, b1, part1);
        }
        const float sc = e8m0(srow[g]) * 256.0f;
        acc[0] += part0.thread_elements()[0] * sc;
        acc[1] += part0.thread_elements()[1] * sc;
        acc[2] += part1.thread_elements()[0] * sc;
        acc[3] += part1.thread_elements()[1] * sc;
    }
    for (int e = 0; e < 4; ++e) red[(e / 2) * (KS * 64) + ks * 64 + fm * 8 + fn + e % 2] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 4; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[(e / 2) * (KS * 64) + q * 64 + fm * 8 + fn + e % 2];
            (e < 2 ? tile0 : tile1)[fm * 8 + fn + e % 2] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template <int K, int KS, int NB, int BITS, int GS, typename W, typename S, typename B, typename X>
inline void aff_mma16(W w, S s, B b, uint r0, X x, uint XS, uint lane, uint ks,
                      threadgroup float* red, threadgroup float* tile0, threadgroup float* tile1) {
    constexpr int G = K / GS;
    static_assert(GS % 32 == 0 && G % KS == 0 && NB > 8 && NB <= 16, "K split must cover whole groups");
    constexpr int GPS = G / KS;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    simdgroup_matrix<float, 8, 8> part0, part1, a, b0, b1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device uchar* wrow = reinterpret_cast<const device uchar*>(w + size_t(r0 + fm) * (K * BITS / 32));
    const bool v2 = int(fn + 8) < NB, v3 = int(fn + 9) < NB;
    const auto x0 = x + size_t(fn) * XS, x1 = x + size_t(fn + 1) * XS;
    const auto x2 = x + size_t(v2 ? fn + 8 : 0) * XS, x3 = x + size_t(v3 ? fn + 9 : 0) * XS;
    for (int g = int(ks) * GPS; g < int(ks + 1) * GPS; ++g) {
        part0.thread_elements()[0] = 0.0f; part0.thread_elements()[1] = 0.0f;
        part1.thread_elements()[0] = 0.0f; part1.thread_elements()[1] = 0.0f;
        float xs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sb = 0; sb < GS / 32; ++sb) {
            const uint base = uint(g) * GS + uint(sb) * 32;
            float q[8], xa[4], xb[4], xc[4], xd[4];
            affine_codes8<BITS>(wrow + (base + 4 * fn) * BITS / 8, q);
            for (int j = 0; j < 4; ++j) {
                xa[j] = float(x0[base + 4 * fm + j]);
                xb[j] = float(x1[base + 4 * fm + j]);
                xc[j] = v2 ? float(x2[base + 4 * fm + j]) : 0.0f;
                xd[j] = v3 ? float(x3[base + 4 * fm + j]) : 0.0f;
                xs[0] += xa[j]; xs[1] += xb[j]; xs[2] += xc[j]; xs[3] += xd[j];
            }
            for (int j = 0; j < 4; ++j) {
                a.thread_elements()[0] = q[j];
                a.thread_elements()[1] = q[j + 4];
                b0.thread_elements()[0] = xa[j];
                b0.thread_elements()[1] = xb[j];
                b1.thread_elements()[0] = xc[j];
                b1.thread_elements()[1] = xd[j];
                simdgroup_multiply_accumulate(part0, a, b0, part0);
                simdgroup_multiply_accumulate(part1, a, b1, part1);
            }
        }
        for (int e = 0; e < 4; ++e) {
            xs[e] += simd_shuffle_xor(xs[e], 2u); xs[e] += simd_shuffle_xor(xs[e], 4u); xs[e] += simd_shuffle_xor(xs[e], 16u);
        }
        const size_t gi = size_t(r0 + fm) * G + g;
        const float sc = float(s[gi]), bi = float(b[gi]);
        acc[0] = fma(sc, part0.thread_elements()[0], fma(bi, xs[0], acc[0]));
        acc[1] = fma(sc, part0.thread_elements()[1], fma(bi, xs[1], acc[1]));
        acc[2] = fma(sc, part1.thread_elements()[0], fma(bi, xs[2], acc[2]));
        acc[3] = fma(sc, part1.thread_elements()[1], fma(bi, xs[3], acc[3]));
    }
    for (int e = 0; e < 4; ++e) red[(e / 2) * (KS * 64) + ks * 64 + fm * 8 + fn + e % 2] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) {
        for (int e = 0; e < 4; ++e) {
            float t = 0.0f;
            for (int q = 0; q < KS; ++q) t += red[(e / 2) * (KS * 64) + q * 64 + fm * 8 + fn + e % 2];
            (e < 2 ? tile0 : tile1)[fm * 8 + fn + e % 2] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// Top-k of scores + bias with ties to the lower index (any tie order is spec-conformant).
template <int NE, int K>
inline void topk_select(const device float* scores, const device float* bias, threadgroup int* chosen, uint tid) {
    // Simdgroup 0 keeps the biased scores in registers (lane l holds experts l + 32 i) and takes
    // the K maxima in turn, ties to the lower index; taken experts read as -inf.
    constexpr int PER = (NE + 31) / 32;
    if (tid < 32) {
        float v[PER];
        for (int i = 0; i < PER; ++i) {
            const uint e = tid + 32 * i;
            v[i] = e < uint(NE) ? scores[e] + bias[e] : -INFINITY;
        }
        for (int k = 0; k < K; ++k) {
            float best = -INFINITY; int bi = 0x7FFFFFFF;
            for (int i = 0; i < PER; ++i) {
                const int e = int(tid) + 32 * i;
                if (e < NE && (v[i] > best || (v[i] == best && e < bi))) { best = v[i]; bi = e; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(best, off); const int oi = simd_shuffle_xor(bi, off);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            if (tid == 0) chosen[k] = bi;
            for (int i = 0; i < PER; ++i) if (int(tid) + 32 * i == bi) v[i] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T>
inline void moe_store_val(device T* p, uint idx, float v) {
    p[idx] = T(v);
}
"""

# M1: gate scores of NB tokens + act_quant(x) shared by all experts. KS simdgroups split one
# expert row (8 consecutive dims per lane and step, one 16-byte weight load for all NB
# tokens); the KS partial dots are added in a fixed order.
_GATE = r"""
    const uint lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup, part = sgi % KS;
    const uint row = threadgroup_position_in_grid.x * (TPG / 32 / KS) + sgi / KS;
    threadgroup float pdot[TPG / 32][NB];
    if (row < uint(NE)) {
        float dot[NB];
        for (int b = 0; b < NB; ++b) dot[b] = 0.0f;
        const device bfloat16_t* wr = w + row * DIM;
        for (uint k = part * (DIM / KS) + lane * 8; k < (part + 1) * (DIM / KS); k += 256) {
            const float4 w0 = float4(*(const device packed_bfloat4*)(wr + k));
            const float4 w1 = float4(*(const device packed_bfloat4*)(wr + k + 4));
            for (int b = 0; b < NB; ++b) {
                const auto xb = x + b * DIM;
                const float4 a0 = float4(*(const device packed_bfloat4*)(xb + k));
                const float4 a1 = float4(*(const device packed_bfloat4*)(xb + k + 4));
                dot[b] += a0.x * w0.x; dot[b] += a0.y * w0.y; dot[b] += a0.z * w0.z; dot[b] += a0.w * w0.w;
                dot[b] += a1.x * w1.x; dot[b] += a1.y * w1.y; dot[b] += a1.z * w1.z; dot[b] += a1.w * w1.w;
            }
        }
        for (int b = 0; b < NB; ++b) {
            const float dp = simd_sum(dot[b]);
            if (lane == 0) pdot[sgi][b] = dp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < uint(NE) && part == 0 && lane == 0) {
        for (int b = 0; b < NB; ++b) {
            float d = 0.0f;
            for (uint p = 0; p < KS; ++p) d += pdot[sgi + p][b];
            const float raw = d / temp[0];
            // torch F.softplus: x above threshold 20, else log1p(exp(x)) (accurate for tiny exp(x)).
            const float y = metal::precise::exp(raw);
            const float sp = raw > 20.0f ? raw
                : (y < 1e-4f ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f))) : metal::precise::log(1.0f + y));
            scores[b * NE + row] = metal::precise::sqrt(sp);
        }
    }
    // act_quant(x) for the expert GEMMs: groups of 32, spread over the gate grid.
    const uint group = threadgroup_position_in_grid.x * (TPG / 32) + sgi;
    for (uint gb = group; gb < uint(NB * (DIM / 32)); gb += NGROUPS_STRIDE) {
        const uint b = gb / (DIM / 32), g = gb % (DIM / 32);
        const float v = float(x[b * DIM + g * 32 + lane]);
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        moe_store_val(xq, b * DIM + g * 32 + lane, act_quant_value(v, s));
    }
"""

# M2: up projections of the K routed experts (MXFP4) + shared expert (MXFP8), SwiGLU,
# routing weight, bf16, and act_quant over each 32-row block (= one threadgroup).
_UP = r"""
    threadgroup int chosen[8];
    threadgroup float hblock[32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    topk_select<NE, TOPK>(scores, bias, chosen, tid);
    const uint slot = threadgroup_position_in_grid.y;           // 0..TOPK-1 routed, TOPK shared
    // routing weights (unbiased scores, normalized, scaled) -- identical in every threadgroup
    float wsum = 0.0f;
    for (int j = 0; j < TOPK; ++j) wsum += scores[chosen[j]];
    const float rw = slot < uint(TOPK) ? scores[chosen[slot]] / (wsum + 1e-20f) * route_scale[0] : 1.0f;
    if (tid == 0 && threadgroup_position_in_grid.x == 0 && slot == 0)
        for (int j = 0; j < TOPK; ++j) {
            out_idx[j] = chosen[j];
            out_w[j] = scores[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
        }
    float g4[4], u4[4];
    const uint row0 = threadgroup_position_in_grid.x * 32 + sg * 4;
    if (slot < uint(TOPK)) {
        const uint e = uint(chosen[slot]);
        R1_ROWS(DIM, 4, w1 + size_t(e) * INTER * R1_WPR(DIM), s1p + size_t(e) * INTER * R1_SPR(DIM), b1p + size_t(e) * INTER * R1_SPR(DIM), row0, R1_X, lane, g4);
        R3_ROWS(DIM, 4, w3 + size_t(e) * INTER * R3_WPR(DIM), s3p + size_t(e) * INTER * R3_SPR(DIM), b3p + size_t(e) * INTER * R3_SPR(DIM), row0, R1_X, lane, u4);
    } else {
        S1_ROWS(DIM, 4, sw1, ss1, sb1, row0, xq, lane, g4);
        S3_ROWS(DIM, 4, sw3, ss3, sb3, row0, xq, lane, u4);
    }
    if (lane < 4) {
        float gate = float(bfloat16_t(g4[lane])), up = float(bfloat16_t(u4[lane]));   // bf16 GEMM outputs
        if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
        float h = gate / (1.0f + metal::precise::exp(-gate)) * up;               // F.silu(gate) * up
        if (slot < uint(TOPK)) h = rw * h;                                       // weights * x
        hblock[sg * 4 + lane] = float(bfloat16_t(h));                            // x.to(dtype)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {   // act_quant over this 32-row block (the w2 input's quantization group)
        const float v = hblock[lane];
        const uint at = slot * INTER + threadgroup_position_in_grid.x * 32 + lane;
#if R2_OQH
        if (slot < uint(TOPK)) hb[at] = bfloat16_t(v);   // oQh w2 reads it rotated, unquantized
        else
#endif
        hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
    }
"""

# M3: down projections of all K+1 experts per output row, bf16 per expert, fp32 sum, bf16.
_DOWN = r"""
    // simdgroup s computes expert slot s (s == TOPK: shared expert) for 4 output rows; the
    // per-expert bf16 outputs are then summed in slot order, as in the serial formulation.
    threadgroup float part[(TOPK + 1) * 4];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 4;
    if (slot <= uint(TOPK)) {
        float acc[4];
        const device float* hrow = hq + slot * INTER;
        if (slot < uint(TOPK)) {
            const uint e = uint(idx[slot]);
            R2_ROWS(INTER, 4, w2 + size_t(e) * DIM * R2_WPR(INTER), s2p + size_t(e) * DIM * R2_SPR(INTER), b2p + size_t(e) * DIM * R2_SPR(INTER), row0, R2_H + slot * INTER, lane, acc);
        } else {
            S2_ROWS(INTER, 4, sw2, ss2, sb2, row0, hrow, lane, acc);
        }
        if (lane < 4) part[slot * 4 + lane] = float(bfloat16_t(acc[lane]));   // each expert's w2 output is bf16
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        float total = 0.0f;
        for (int s = 0; s <= TOPK; ++s) total += part[s * 4 + lane];
        out[row0 + lane] = bfloat16_t(total);
    }
"""


# ---- batched decode MoE (NB tokens) --------------------------------------------------------
# Up: threadgroup (x, y) = (column, 32-row block). Column x < NB * TOPK is (token x / TOPK,
# routed slot x % TOPK) and runs _UP's routed path on that token; the last column runs the
# shared expert for all NB tokens with one weight read (fp8_rows_nb). Columns vary fastest in
# dispatch order, so tokens routed to the same expert read the same 32 rows at about the same
# time and the repeats hit the GPU caches instead of DRAM (real decode at B = 8 routes 48 slots
# to ~34 distinct experts; row-block-major order: B = 8 +9%, B = 4 +4%).
_UP_NB = r"""
    threadgroup int chosen[8];
    threadgroup float hblock[NB][32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ys = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    const uint row0 = rb * 32 + sg * 4;
    if (ys < uint(NB * TOPK)) {
        const uint b = ys / TOPK, slot = ys % TOPK;
        const device float* sc_b = scores + b * NE;
        topk_select<NE, TOPK>(sc_b, bias, chosen, tid);
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) wsum += sc_b[chosen[j]];
        const float rw = sc_b[chosen[slot]] / (wsum + 1e-20f) * route_scale[0];
        if (tid == 0 && rb == 0 && slot == 0)
            for (int j = 0; j < TOPK; ++j) {
                out_idx[b * TOPK + j] = chosen[j];
                out_w[b * TOPK + j] = sc_b[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
            }
        const uint e = uint(chosen[slot]);
        float g4[4], u4[4];
        R1_ROWS(DIM, 4, w1 + size_t(e) * INTER * R1_WPR(DIM), s1p + size_t(e) * INTER * R1_SPR(DIM), b1p + size_t(e) * INTER * R1_SPR(DIM), row0, R1_X + b * DIM, lane, g4);
        R3_ROWS(DIM, 4, w3 + size_t(e) * INTER * R3_WPR(DIM), s3p + size_t(e) * INTER * R3_SPR(DIM), b3p + size_t(e) * INTER * R3_SPR(DIM), row0, R1_X + b * DIM, lane, u4);
        if (lane < 4) {
            float gate = float(bfloat16_t(g4[lane])), up = float(bfloat16_t(u4[lane]));
            if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
            float h = gate / (1.0f + metal::precise::exp(-gate)) * up;
            h = rw * h;
            hblock[0][sg * 4 + lane] = float(bfloat16_t(h));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float v = hblock[0][lane];
            const uint at = (b * TOPK + slot) * INTER + rb * 32 + lane;
#if R2_OQH
            hb[at] = bfloat16_t(v);
#else
            hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
#endif
        }
    } else {
        float g4[4 * NB], u4[4 * NB];
        S1_ROWS_NB(DIM, 4, NB, sw1, ss1, sb1, row0, xq, uint(DIM), lane, g4);
        S3_ROWS_NB(DIM, 4, NB, sw3, ss3, sb3, row0, xq, uint(DIM), lane, u4);
        if (lane < 4)
            for (int b = 0; b < NB; ++b) {
                float gate = float(bfloat16_t(g4[lane * NB + b])), up = float(bfloat16_t(u4[lane * NB + b]));
                if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
                hblock[b][sg * 4 + lane] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = sg; v < uint(NB); v += 8) {
            const float y = hblock[v][lane];
            const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
            hqs[v * INTER + rb * 32 + lane] = act_quant_value(y, s);
        }
    }
"""
# _UP_NB with the shared expert on simdgroup matrices (fp8_mma8); routed path unchanged.
_UP_NB_MMA = r"""
    threadgroup int chosen[8];
    threadgroup float hblock[NB][32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ys = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    const uint row0 = rb * 32 + sg * 4;
    if (ys < uint(NB * TOPK)) {
        const uint b = ys / TOPK, slot = ys % TOPK;
        const device float* sc_b = scores + b * NE;
        topk_select<NE, TOPK>(sc_b, bias, chosen, tid);
        float wsum = 0.0f;
        for (int j = 0; j < TOPK; ++j) wsum += sc_b[chosen[j]];
        const float rw = sc_b[chosen[slot]] / (wsum + 1e-20f) * route_scale[0];
        if (tid == 0 && rb == 0 && slot == 0)
            for (int j = 0; j < TOPK; ++j) {
                out_idx[b * TOPK + j] = chosen[j];
                out_w[b * TOPK + j] = sc_b[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
            }
        const uint e = uint(chosen[slot]);
        float g4[4], u4[4];
        R1_ROWS(DIM, 4, w1 + size_t(e) * INTER * R1_WPR(DIM), s1p + size_t(e) * INTER * R1_SPR(DIM), b1p + size_t(e) * INTER * R1_SPR(DIM), row0, R1_X + b * DIM, lane, g4);
        R3_ROWS(DIM, 4, w3 + size_t(e) * INTER * R3_WPR(DIM), s3p + size_t(e) * INTER * R3_SPR(DIM), b3p + size_t(e) * INTER * R3_SPR(DIM), row0, R1_X + b * DIM, lane, u4);
        if (lane < 4) {
            float gate = float(bfloat16_t(g4[lane])), up = float(bfloat16_t(u4[lane]));
            if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
            float h = gate / (1.0f + metal::precise::exp(-gate)) * up;
            h = rw * h;
            hblock[0][sg * 4 + lane] = float(bfloat16_t(h));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float v = hblock[0][lane];
            const uint at = (b * TOPK + slot) * INTER + rb * 32 + lane;
#if R2_OQH
            hb[at] = bfloat16_t(v);
#else
            hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
#endif
        }
    } else {
        // shared expert, 32 rows x NB tokens: 4 row tiles x 2 K-halves on the 8 simdgroups,
        // one column tile per 8 tokens
        constexpr int CT = (NB + 7) / 8, NB0 = NB < 8 ? NB : 8, NB16 = NB > 8 ? NB : 9;
        threadgroup float red[4][CT * 2 * 64], tg_g[CT][4][64], tg_u[CT][4][64];
        const uint t = sg / 2, ks = sg % 2, r0 = rb * 32 + t * 8;
        if (CT > 1) {
            S1_MMA16(DIM, 2, NB16, sw1, ss1, sb1, r0, xq, uint(DIM), lane, ks, red[t], tg_g[0][t], tg_g[CT - 1][t]);
            S3_MMA16(DIM, 2, NB16, sw3, ss3, sb3, r0, xq, uint(DIM), lane, ks, red[t], tg_u[0][t], tg_u[CT - 1][t]);
        } else {
            S1_MMA8(DIM, 2, NB0, sw1, ss1, sb1, r0, xq, uint(DIM), lane, ks, red[t], tg_g[0][t]);
            S3_MMA8(DIM, 2, NB0, sw3, ss3, sb3, r0, xq, uint(DIM), lane, ks, red[t], tg_u[0][t]);
        }
        for (uint i = tid; i < uint(32 * NB); i += 256) {
            const uint r = i % 32, b = i / 32;
            const uint e = (r % 8) * 8 + b % 8;
            float gate = float(bfloat16_t(tg_g[b / 8][r / 8][e])), up = float(bfloat16_t(tg_u[b / 8][r / 8][e]));
            if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
            hblock[b][r] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = sg; v < uint(NB); v += 8) {
            const float y = hblock[v][lane];
            const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
            hqs[v * INTER + rb * 32 + lane] = act_quant_value(y, s);
        }
    }
"""

# Down, routed: one threadgroup per (token x, 4 output rows y), simdgroup = routed slot; the
# fp32 sum over slots in slot order is kept unrounded for the shared expert's addition.
# Tokens vary fastest in dispatch order (shared experts' rows read together, as in up).
_DOWN_R_NB = r"""
    threadgroup float part[TOPK * 4];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.x, row0 = threadgroup_position_in_grid.y * 4;
    float acc[4];
    const uint e = uint(idx[b * TOPK + slot]);
    R2_ROWS(INTER, 4, w2 + size_t(e) * DIM * R2_WPR(INTER), s2p + size_t(e) * DIM * R2_SPR(INTER),
            b2p + size_t(e) * DIM * R2_SPR(INTER), row0, R2_H + (b * TOPK + slot) * INTER, lane, acc);
    if (lane < 4) part[slot * 4 + lane] = float(bfloat16_t(acc[lane]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        float total = 0.0f;
        for (int s = 0; s < TOPK; ++s) total += part[s * 4 + lane];
        partial[b * DIM + row0 + lane] = total;
    }
"""
# Down, shared: all NB tokens per weight read, then out = bf16(routed partial + bf16(shared)),
# i.e. _DOWN's slot-order sum with the shared expert last.
_DOWN_S_NB = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    float acc[4 * NB];
    S2_ROWS_NB(INTER, 4, NB, sw2, ss2, sb2, row0, hqs, uint(INTER), lane, acc);
    if (lane < 4)
        for (int b = 0; b < NB; ++b)
            out[b * DIM + row0 + lane] = bfloat16_t(partial[b * DIM + row0 + lane] + float(bfloat16_t(acc[lane * NB + b])));
"""

# _DOWN_S_NB on simdgroup matrices: one 8-row tile per threadgroup, K split over 2 simdgroups.
_DOWN_S_NB_MMA = r"""
    constexpr int CT = (NB + 7) / 8, NB0 = NB < 8 ? NB : 8, NB16 = NB > 8 ? NB : 9;
    threadgroup float red[CT * 2 * 64], tile[CT][64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.x * 8;
    if (CT > 1) S2_MMA16(INTER, 2, NB16, sw2, ss2, sb2, r0, hqs, uint(INTER), lane, sg, red, tile[0], tile[CT - 1]);
    else S2_MMA8(INTER, 2, NB0, sw2, ss2, sb2, r0, hqs, uint(INTER), lane, sg, red, tile[0]);
    for (uint i = tid; i < uint(8 * NB); i += 64) {
        const uint r = i % 8, b = i / 8;
        out[b * DIM + r0 + r] = bfloat16_t(partial[b * DIM + r0 + r] + float(bfloat16_t(tile[b / 8][r * 8 + b % 8])));
    }
"""



# Batched FP8 GEMVs run on simdgroup matrices from MMA_MIN_BATCH vectors: a request's result
# then agrees with decoding it alone within fp32 summation rounding (see fp8_mma8), an order
# the reference leaves free. Fewer vectors run the fp8_rows_nb kernels, bit for bit per
# request: below 4 most of each 8-wide matrix tile is padding and they are faster
# (BatchGenerator decode, M3 Ultra, 1017 weights: B=2 -8%, B=4 +4%, B=8 +31% on matrices).
MMA_MIN_BATCH = 4

MXFP8 = ("mxfp8", 8, 32)
MXFP8_2D = ("mxfp8_2d", 8, 32)
MXFP4 = ("mxfp4", 4, 32)


def use_mma(nb):
    return nb >= MMA_MIN_BATCH


def weight_format(p):
    """(mode, bits, group_size) of a projection the fused kernels read, or None: MXFP8 /
    MXFP8_2D / MXFP4 with group 32, or affine (oQ exports) with bf16 / fp16 scales and biases."""
    mode = getattr(p, "mode", None)
    if p is None or not getattr(p, "quantize_input", True):
        return None
    if "rscale" in p and "oqh_signs" in p:
        ok = p.bits in (2, 3, 4, 5, 6, 8) and p.rscale.dtype in (mx.bfloat16, mx.float16)
        return ("oqh", p.bits, 0) if ok else None   # one group per row
    if mode in ("mxfp8", "mxfp4"):
        if p.group_size != 32 or "biases" in p:
            return None
        if mode == "mxfp8":
            return MXFP8_2D if getattr(p, "is_2d_scales", False) else MXFP8
        return MXFP4
    if (
        mode == "affine"
        and p.bits in (2, 3, 4, 5, 6, 8)
        and p.group_size in (32, 64, 128)
        and "biases" in p
        and p.scales.dtype in (mx.bfloat16, mx.float16)
        and p.biases.dtype == p.scales.dtype
    ):
        return ("affine", p.bits, p.group_size)
    return None


def format_macros(roles):
    """Per-role weight access for the kernel sources: <role>_WPR(K) uint32 words and
    <role>_SPR(K) scales per row, <role>_ROWS / <role>_ROWS_NB / <role>_MMA8 the row dot
    products (one vector, NB vectors, NB vectors on simdgroup matrices)."""
    roles, lines = list(roles), []
    for role, (mode, bits, gs) in roles:
        if mode == "affine":
            # Masked terms for 3 and 5 bits (codes straddle bytes), shifts otherwise.
            helper = "aff16" if bits in (3, 5) else "aff8"
            wpr, spr = f"((K_) * {bits} / 32)", f"((K_) / {gs})"
            rows = f"{helper}_rows<K_, R_, {bits}, {gs}>(w_, s_, b_, r0_, x_, l_, acc_)"
            nb = f"{helper}_rows_nb<K_, R_, NB_, {bits}, {gs}>(w_, s_, b_, r0_, x_, xs_, l_, acc_)"
            mma = f"aff_mma8<K_, KS_, NB_, {bits}, {gs}>(w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_)"
            mma16 = f"aff_mma16<K_, KS_, NB_, {bits}, {gs}>(w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_)"
        elif mode in ("mxfp8", "mxfp8_2d"):
            s2d = "true" if mode == "mxfp8_2d" else "false"
            wpr, spr = "((K_) / 4)", "((K_) / 32)"
            rows = f"fp8_rows<K_, R_, {s2d}>(w_, s_, r0_, x_, l_, acc_)"
            nb = f"fp8_rows_nb<K_, R_, NB_, {s2d}>(w_, s_, r0_, x_, xs_, l_, acc_)"
            mma = f"fp8_mma8<K_, KS_, NB_, {s2d}>(w_, s_, r0_, x_, xs_, l_, ks_, red_, tile_)"
            mma16 = f"fp8_mma16<K_, KS_, NB_, {s2d}>(w_, s_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_)"
        elif mode == "oqh":
            helper = "aff16" if bits in (3, 5) else "aff8"
            wpr, spr = f"((K_) * {bits} / 32)", "1"
            rows = f"{helper}_rows<K_, R_, {bits}, K_>(w_, s_, oqh_biases<{bits}>(s_), r0_, x_, l_, acc_)"
            nb = "static_assert(false, \"oQh only as routed experts\")"
            mma = mma16 = nb
        else:
            wpr, spr = "((K_) / 8)", "((K_) / 32)"
            rows = "fp4_rows<K_, R_>(w_, s_, r0_, x_, l_, acc_)"
            nb = "static_assert(false, \"no MXFP4 multi-vector rows\")"
            mma = "static_assert(false, \"no MXFP4 matrix rows\")"
            mma16 = mma
        lines += [
            f"#define {role}_WPR(K_) {wpr}",
            f"#define {role}_SPR(K_) {spr}",
            f"#define {role}_ROWS(K_, R_, w_, s_, b_, r0_, x_, l_, acc_) {rows}",
            f"#define {role}_ROWS_NB(K_, R_, NB_, w_, s_, b_, r0_, x_, xs_, l_, acc_) {nb}",
            f"#define {role}_MMA8(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, tile_) {mma}",
            f"#define {role}_MMA16(K_, KS_, NB_, w_, s_, b_, r0_, x_, xs_, l_, ks_, red_, t0_, t1_) {mma16}",
            f"#define {role}_OQH {int(mode == 'oqh')}",
        ]
    # oQh routed experts read their inputs rotated: xr for w1 / w3, hr for w2.
    oqh = {role: mode == "oqh" for role, (mode, _, _) in roles}
    lines += [
        f"#define R1_X {'xr' if oqh.get('R1') else 'xq'}",
        f"#define R2_H {'hr' if oqh.get('R2') else 'hq'}",
    ]
    return "\n".join(lines) + "\n"


def format_tag(formats):
    return "_".join(f"{'m2d' if m == 'mxfp8_2d' else m[0]}{b}g{g}" for m, b, g in formats)


def _ephemeral_1d_scales(p):
    fn = getattr(p, "ephemeral_1d_scales", None)
    return fn() if callable(fn) else p.scales


def _biases(p):
    return p.biases if "biases" in p else _const((0,) * 8)


def _parts(p):
    """(weight, scales, biases) kernel inputs of a projection; oQh passes its row scales."""
    return p.weight, p.rscale if "rscale" in p else p.scales, _biases(p)


def _formats(moe):
    e, s = moe.experts, moe.shared_experts
    return tuple(weight_format(getattr(m, n, None)) for m in (e, s) for n in ("w1", "w3", "w2"))


_ROLES = ("R1", "R3", "R2", "S1", "S3", "S2")


def _oqh_io(formats):
    """(rotated x, rotated h) flags: oQh routed experts read both in their basis."""
    return formats[0][0] == "oqh", formats[2][0] == "oqh"


_GATE_NAX_HDR = _HEADER + """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_GATE_NAX_SRC = r"""
// Metal 4 NAX BF16 MoE gate + act_quant(x) -> BF16 xq for ANY NB (1..64).
// Grid: ((NE/32) * (KS*32), (NB + 15) / 16, 1), TG: (KS*32, 1, 1).
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tg_n = threadgroup_position_in_grid.x;
const uint tg_m = threadgroup_position_in_grid.y;
const uint m0 = tg_m * 16u;
const uint n0 = tg_n * 32u;
const int nb_val = nb_buf[0];
const int m_rem = min(16, nb_val - int(m0));

const uint k_per_sg = uint(DIM) / uint(KS);
const uint k0 = sg * k_per_sg;

threadgroup bfloat x_tg[KS * 16 * 32];
threadgroup float acc_s[KS * 16 * 32];
threadgroup bfloat* x_sg = x_tg + sg * 512u;

constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                          matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> mm;
auto tX = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 16>, metal::tensor_inline>(
    x_sg, metal::extents<int, 32, 16>());
auto W_full = metal::tensor<device bfloat, metal::extents<int, DIM, NE>, metal::tensor_inline>(
    const_cast<device bfloat*>((const device bfloat*)w), metal::extents<int, DIM, NE>());
auto ct = mm.template get_destination_cooperative_tensor<
    decltype(tX), decltype(W_full.template slice<32, 32>(0, 0)), float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < ct.get_capacity(); ++i) {
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
}

const uint xr = lane >> 3;
const uint xc = (lane & 7u) * 4u;
const device bfloat* xb = (const device bfloat*)x;
for (uint k = k0; k < k0 + k_per_sg; k += 32u) {
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 16u; r4 += 4u) {
        const uint rr = r4 + xr;
        *(threadgroup uint2*)(x_sg + rr * 32u + xc) = (int(rr) < m_rem)
            ? *(const device uint2*)(xb + size_t(m0 + rr) * size_t(DIM) + k + xc)
            : uint2(0u, 0u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto sW = W_full.template slice<32, 32>(int(k), int(n0));
    mm.run(tX, sW, ct);
}

auto tC = metal::tensor<threadgroup float, metal::extents<int, 32, 16>, metal::tensor_inline>(
    acc_s + sg * 512u, metal::extents<int, 32, 16>());
ct.store(tC);
threadgroup_barrier(mem_flags::mem_threadgroup);

const float inv_t = 1.0f / temp[0];
for (uint idx = tid; idx < uint(m_rem * 32); idx += uint(KS * 32)) {
    const uint r = idx >> 5, c = idx & 31u;
    float d = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < uint(KS); ++s) d += acc_s[s * 512u + r * 32u + c];
    const float raw = d * inv_t;
    const float y = metal::precise::exp(raw);
    const float sp = raw > 20.0f ? raw
        : (y < 1e-4f ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f))) : metal::precise::log(1.0f + y));
    scores[(m0 + r) * uint(NE) + (n0 + c)] = metal::precise::sqrt(sp);
}

const uint n_tg_x = uint(NE) / 32u;
const uint total_sgs = n_tg_x * uint(KS);
const uint my_sg = tg_n * uint(KS) + sg;
const uint groups_per_row = uint(DIM) / 32u;
const uint total_groups = uint(m_rem) * groups_per_row;
for (uint gb = my_sg; gb < total_groups; gb += total_sgs) {
    const uint r = gb / groups_per_row;
    const uint g = gb % groups_per_row;
    const uint off = (m0 + r) * uint(DIM) + g * 32u + lane;
    const float v = float(x[off]);
    const float sc = act_scale(max(simd_max(abs(v)), 1e-4f));
    xq[off] = bfloat16_t(act_quant_value(v, sc));
}
"""


@cache
def _gate_nax_bf16_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_moe_gate_nax_bf16_rt",
        input_names=["x", "w", "temp", "nb_buf"],
        output_names=["scores", "xq"],
        header=_GATE_NAX_HDR,
        source=_GATE_NAX_SRC,
    )


# Wave 19: Zero-TG-SRAM Register-Direct BF16 NAX Gate with BN=16 (24 N-tiles for NE=384,
# filling 80-core M5 Ultra GPU with KS=16 for nb<=16 and KS=8 for nb>=17).
# Cuts 40L Gate+Route from 2.00-3.08ms -> 1.05-1.50ms (-0.8 to -1.7ms across ALL nb=6..48).
_GATE_NAX_BN16_HDR = _GATE_NAX_HDR + r"""
inline short2 v41g_nax_coord(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) << 2) | ((lane & 1) << 2));
    return short2(fn, fm);
}
inline void v41g_nax_mma_16x16x16(
    thread vec<float, 8>& acc,
    vec<bfloat, 8> A,
    vec<bfloat, 8> B) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ct_a[i] = A[i];
        ct_b[i] = B[i];
        ct_b[8 + i] = B[i];
        ct_c[i] = acc[i];
        ct_c[8 + i] = 0.0f;
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) acc[i] = ct_c[i];
}
"""

_GATE_NAX_BN16_SRC = r"""
const uint tid  = thread_index_in_threadgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tg_n = threadgroup_position_in_grid.x;
const uint tg_m = threadgroup_position_in_grid.y;
const int  nb_val = nb_buf[0];

const uint m0 = tg_m * 16u;
const uint n0 = tg_n * 16u;
const int  m_rem = min(16, nb_val - int(m0));
if (m_rem <= 0) return;

const short2 coord = v41g_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;

const int n_00 = int(n0) + fm;
const int n_01 = int(n0) + fm + 8;

const uint k_per_sg = uint(DIM) / uint(KS);
const uint k0 = sg * k_per_sg;

const int r0 = min(fm, m_rem - 1);
const int r1 = min(fm + 8, m_rem - 1);
const bool h1 = (m_rem > 8);

const device bfloat* xb = (const device bfloat*)x;
const device bfloat* wb = (const device bfloat*)w;

const device bfloat* x0  = xb + ulong(int(m0) + r0) * ulong(DIM) + ulong(k0 + uint(4 * q4));
const device bfloat* x1  = h1 ? (xb + ulong(int(m0) + r1) * ulong(DIM) + ulong(k0 + uint(4 * q4))) : x0;
const device bfloat* w00 = wb + ulong(n_00) * ulong(DIM) + ulong(k0 + uint(4 * q4));
const device bfloat* w01 = wb + ulong(n_01) * ulong(DIM) + ulong(k0 + uint(4 * q4));

vec<float, 8> acc0 = vec<float, 8>(0.0f);

for (uint k = 0u; k < k_per_sg; k += 16u) {
    vec<bfloat, 8> A0, B0;
    const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(*(const device uint2*)(x0 + k));
    const vec<bfloat, 4> a1 = h1 ? as_type<vec<bfloat, 4>>(*(const device uint2*)(x1 + k)) : vec<bfloat, 4>(bfloat(0.0f));
    A0[0] = a0[0]; A0[1] = a0[1]; A0[2] = a0[2]; A0[3] = a0[3];
    A0[4] = a1[0]; A0[5] = a1[1]; A0[6] = a1[2]; A0[7] = a1[3];

    const vec<bfloat, 4> b00 = as_type<vec<bfloat, 4>>(*(const device uint2*)(w00 + k));
    const vec<bfloat, 4> b01 = as_type<vec<bfloat, 4>>(*(const device uint2*)(w01 + k));
    B0[0] = b00[0]; B0[1] = b00[1]; B0[2] = b00[2]; B0[3] = b00[3];
    B0[4] = b01[0]; B0[5] = b01[1]; B0[6] = b01[2]; B0[7] = b01[3];

    v41g_nax_mma_16x16x16(acc0, A0, B0);
}

threadgroup float red[KS * 16 * 16];
threadgroup float* rp_sg = red + sg * 256u;
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
    const int r = fm + 8 * i;
    if (r < m_rem) {
        threadgroup float* rp = rp_sg + r * 16 + fn;
        rp[0] = acc0[4*i+0]; rp[1] = acc0[4*i+1]; rp[2] = acc0[4*i+2]; rp[3] = acc0[4*i+3];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float inv_t = 1.0f / temp[0];
for (uint idx = tid; idx < uint(m_rem * 16); idx += uint(KS * 32)) {
    const uint r = idx >> 4, c = idx & 15u;
    float d = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < uint(KS); ++s) d += red[s * 256u + r * 16u + c];
    const float raw = d * inv_t;
    const float y = metal::precise::exp(raw);
    const float sp = raw > 20.0f ? raw
        : (y < 1e-4f ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f))) : metal::precise::log(1.0f + y));
    scores[(m0 + r) * uint(NE) + (n0 + c)] = metal::precise::sqrt(sp);
}

const uint n_tg_x = uint(NE) / 16u;
const uint total_sgs = n_tg_x * uint(KS);
const uint my_sg = tg_n * uint(KS) + sg;
const uint groups_per_row = uint(DIM) / 32u;
const uint total_groups = uint(m_rem) * groups_per_row;
for (uint gb = my_sg; gb < total_groups; gb += total_sgs) {
    const uint r = gb / groups_per_row;
    const uint g = gb % groups_per_row;
    const uint off = (m0 + r) * uint(DIM) + g * 32u + lane;
    const float v = float(xb[off]);
    const float sc = act_scale(max(simd_max(abs(v)), 1e-4f));
    xq[off] = bfloat16_t(act_quant_value(v, sc));
}
"""


@cache
def _gate_nax_bn16_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_moe_gate_nax_bn16",
        input_names=["x", "w", "temp", "nb_buf"],
        output_names=["scores", "xq"],
        header=_GATE_NAX_BN16_HDR,
        source=_GATE_NAX_BN16_SRC,
    )


@cache
def _const_i32(val: int):
    a = mx.array([int(val)], dtype=mx.int32)
    mx.eval(a)
    return a


def _nax_gate_enabled() -> bool:
    return _env_flag("OMLX_V41_NAX_MOE_GATE", True)


@cache
def _gate_kernel():
    return mx.fast.metal_kernel(name="v41_decode_moe_gate", input_names=["x", "w", "temp"],
                                output_names=["scores", "xq"], source=_GATE, header=_HEADER)


def _gate(moe, x, config, *, out_bf16: bool = False):
    """Gate scores [NB * n_experts] and act_quant(x) [NB * dim] of x: [NB, dim] bf16."""
    nb, dim, ne = x.shape[0], config.dim, config.n_routed_experts
    if (
        _nax_gate_enabled()
        and mx.default_device() != mx.cpu
        and 9 <= nb <= 128
        and ne % 16 == 0
        and dim % 512 == 0
        and x.dtype == mx.bfloat16
        and moe.gate.weight.dtype == mx.bfloat16
    ):
        # Wave 34: Register-direct BN=16 KS=16 NAX gate beats TG-staged _gate_nax_bf16_kernel
        # across ALL nb=9..128 (40L: 1.91ms -> 0.66-0.82ms, -1.0 to -1.25ms, 0.00e+00 bit-exact!).
        ks = 16
        mt = (nb + 15) // 16
        scores, xq_bf = _gate_nax_bn16_kernel()(
            inputs=[mx.contiguous(x), mx.contiguous(moe.gate.weight), _const((getattr(config, "gate_temp", 1.0),)), _const_i32(nb)],
            template=[("NE", ne), ("DIM", dim), ("KS", ks)],
            grid=((ne // 16) * (ks * 32), mt, 1),
            threadgroup=(ks * 32, 1, 1),
            output_shapes=[(nb * ne,), (nb * dim,)],
            output_dtypes=[mx.float32, mx.bfloat16],
        )
        return scores, (xq_bf if out_bf16 else xq_bf.astype(mx.float32))
    if (
        _nax_gate_enabled()
        and mx.default_device() != mx.cpu
        and 17 <= nb <= 128
        and ne % 32 == 0
        and dim % 256 == 0
        and x.dtype == mx.bfloat16
        and moe.gate.weight.dtype == mx.bfloat16
    ):
        ks = 8
        mt = (nb + 15) // 16
        scores, xq_bf = _gate_nax_bf16_kernel()(
            inputs=[x, moe.gate.weight, _const((getattr(config, "gate_temp", 1.0),)), _const_i32(nb)],
            template=[("NE", ne), ("DIM", dim), ("KS", ks)],
            grid=((ne // 32) * (ks * 32), mt, 1),
            threadgroup=(ks * 32, 1, 1),
            output_shapes=[(nb * ne,), (nb * dim,)],
            output_dtypes=[mx.float32, mx.bfloat16],
        )
        return scores, (xq_bf if out_bf16 else xq_bf.astype(mx.float32))
    if nb > 16:
        from .quantization import quantize_activation
        temp = float(getattr(config, "gate_temp", 1.0))
        raw = (x.astype(mx.float32) @ moe.gate.weight.astype(mx.float32).T) / temp
        sp = mx.where(raw > 20.0, raw, mx.log1p(mx.exp(mx.minimum(raw, 20.0))))
        scores = mx.sqrt(sp).reshape(-1)
        xq = quantize_activation(x, bits=8, group_size=32)
        return scores, (xq.reshape(-1) if out_bf16 else xq.astype(mx.float32).reshape(-1))
    tpg = 256
    ks = next(k for k in (4, 2, 1) if dim % (256 * k) == 0)
    rows = tpg // 32 // ks
    n_tg = (ne + rows - 1) // rows
    xq_dt = mx.bfloat16 if out_bf16 else mx.float32
    return _gate_kernel()(
        inputs=[x, moe.gate.weight, _const((getattr(config, "gate_temp", 1.0),))],
        template=[("NE", ne), ("DIM", dim), ("TPG", tpg), ("KS", ks), ("NGROUPS_STRIDE", n_tg * (tpg // 32)),
                  ("NB", nb)],
        grid=(n_tg * tpg, 1, 1), threadgroup=(tpg, 1, 1),
        output_shapes=[(nb * ne,), (nb * dim,)], output_dtypes=[mx.float32, xq_dt])


@cache
def _kernels_nb(mma, formats):
    header = format_macros(zip(_ROLES, formats)) + _HEADER
    tag = format_tag(formats)
    rot_x, rot_h = _oqh_io(formats)
    up_inputs = ["scores", "bias", "route_scale", "limit", "xq", "w1", "s1p", "b1p", "w3", "s3p", "b3p",
                 "sw1", "ss1", "sb1", "sw3", "ss3", "sb3"] + ["xr"] * rot_x
    up_outputs = ["hq", "hqs", "out_idx", "out_w"] + ["hb"] * rot_h
    up = mx.fast.metal_kernel(
        name=f"v41_decode_moe_up_nb_{tag}", input_names=up_inputs,
        output_names=up_outputs, source=_UP_NB, header=header)
    down_r = mx.fast.metal_kernel(name=f"v41_decode_moe_down_routed_nb_{tag}",
                                  input_names=["hq", "idx", "w2", "s2p", "b2p"] + ["hr"] * rot_h,
                                  output_names=["partial"], source=_DOWN_R_NB, header=header)
    down_s = mx.fast.metal_kernel(name=f"v41_decode_moe_down_shared_nb_{tag}",
                                  input_names=["hqs", "partial", "sw2", "ss2", "sb2"],
                                  output_names=["out"], source=_DOWN_S_NB, header=header)
    if mma:
        up = mx.fast.metal_kernel(
            name=f"v41_decode_moe_up_nb_mma_{tag}", input_names=up_inputs,
            output_names=up_outputs, source=_UP_NB_MMA, header=header)
        down_s = mx.fast.metal_kernel(name=f"v41_decode_moe_down_shared_nb_mma_{tag}",
                                      input_names=["hqs", "partial", "sw2", "ss2", "sb2"],
                                      output_names=["out"], source=_DOWN_S_NB_MMA, header=header)
    return up, down_r, down_s


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _gather_qmm_enabled() -> bool:
    return _env_flag("OMLX_V41_MOE_GATHER_QMM", True)


def _gather_qmm_min_nb() -> int:
    raw = os.environ.get("OMLX_V41_MOE_GATHER_QMM_MIN_NB")
    if raw is None:
        return 6
    try:
        return max(1, int(raw))
    except ValueError:
        return 4


def _moe_tiled_mode() -> str:
    raw = os.environ.get("OMLX_V41_MOE_TILED_MODE", "off").strip().lower()
    return raw if raw in ("off", "simd", "nax", "nax_tg", "auto") else "off"


def _fused_moe_route_enabled() -> bool:
    return _env_flag("OMLX_V41_FUSED_MOE_ROUTE", True)


def _fused_moe_w13_enabled() -> bool:
    return _env_flag("OMLX_V41_FUSED_MOE_W13", True)


def _lean_moe_w2_enabled() -> bool:
    return _env_flag("OMLX_V41_LEAN_MOE_W2", True)


def _qmm_pad6_enabled() -> bool:
    return _env_flag("OMLX_V41_QMM_PAD6", True)


def qmm_pad6(x, w, scales, biases, *, group_size: int, bits: int, mode: str):
    """Surgical zero-pad of 3..5 rows -> 6 rows for large 8-bit affine projections
    (wq_b, wo_b, shared.w13) to hit MLX's Metal 4 NAX qmm fast path instead of slow qmv."""
    n = int(x.shape[0])
    scales_use = scales
    if (
        mode == "mxfp8"
        and scales_use is not None
        and is_mxfp8_2d_scale_tensor(scales_use, int(w.shape[0]), int(x.shape[-1]))
    ):
        scales_use = expand_2d_mxfp8_scales_for_dequant(scales_use, int(w.shape[0]))
    if (
        _qmm_pad6_enabled()
        and mode == "affine"
        and bits == 8
        and 3 <= n <= 5
        and int(x.shape[-1]) >= 1024
        and int(w.shape[0]) * int(x.shape[-1]) >= 20_000_000
        and mx.default_device() != mx.cpu
    ):
        x_pad = mx.pad(x, [(0, 6 - n), (0, 0)])
        return mx.quantized_matmul(
            x_pad, w, scales_use, biases, transpose=True, group_size=group_size, bits=bits, mode=mode
        )[:n]
    return mx.quantized_matmul(
        x, w, scales_use, biases, transpose=True, group_size=group_size, bits=bits, mode=mode
    )


_ROUTE_SORT_TILE_SRC = r"""
const uint nb      = uint(scores_shape[0]);
const int  m_slots = int(nb) * TOPK;
const uint tid     = thread_index_in_threadgroup;
const uint lane    = thread_index_in_simdgroup;
const uint sg      = simdgroup_index_in_threadgroup;

threadgroup int        sel_e[1024];
threadgroup float      sel_w[1024];
threadgroup atomic_int counts[NE];
threadgroup int        off_e[NE];
threadgroup int        sg_c_tot[16];
threadgroup int        sg_t_tot[16];

for (uint e = tid; e < uint(NE); e += 256u) {
    atomic_store_explicit(&counts[e], 0, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint t = sg; t < nb; t += 8u) {
    const device float* sc_row = scores + size_t(t) * size_t(NE);
    constexpr int PER_LANE = (NE + 31) / 32;
    float bval[PER_LANE];
    float sval[PER_LANE];
    #pragma clang loop unroll(full)
    for (int j = 0; j < PER_LANE; ++j) {
        const uint e = lane + uint(j) * 32u;
        if (e < uint(NE)) {
            const float sv = sc_row[e];
            sval[j] = sv;
            bval[j] = sv + float(bias[e]);
        } else {
            sval[j] = 0.0f;
            bval[j] = -INFINITY;
        }
    }

    int   top_e[TOPK];
    float top_s[TOPK];
    float sum_w = 0.0f;

    #pragma clang loop unroll(full)
    for (int k = 0; k < TOPK; ++k) {
        float best_v = -INFINITY;
        int   best_e = NE;
        float best_s = 0.0f;
        int   best_j = -1;
        #pragma clang loop unroll(full)
        for (int j = 0; j < PER_LANE; ++j) {
            const int e = int(lane) + j * 32;
            if (bval[j] > best_v || (bval[j] == best_v && e < best_e)) {
                best_v = bval[j];
                best_e = e;
                best_s = sval[j];
                best_j = j;
            }
        }
        #pragma clang loop unroll(full)
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int   oe = simd_shuffle_xor(best_e, off);
            const float os = simd_shuffle_xor(best_s, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
                best_s = os;
            }
        }
        top_e[k] = best_e;
        top_s[k] = best_s;
        sum_w += best_s;
        if (best_j >= 0 && int(lane) + best_j * 32 == best_e) {
            bval[best_j] = -INFINITY;
        }
    }

    if (lane < uint(TOPK)) {
        const float rscale = route_scale[0];
        const float w_norm = (top_s[lane] / (sum_w + 1e-20f)) * rscale;
        const uint slot = t * uint(TOPK) + lane;
        const int  e_sel = top_e[lane];
        sel_e[slot] = e_sel;
        sel_w[slot] = w_norm;
        flat_idx_out[slot] = e_sel;
        w_2d_out[slot] = w_norm;
        atomic_fetch_add_explicit(&counts[e_sel], 1, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Parallel exclusive prefix sum of counts & tile counts across NE <= 512 using 256 threads
const uint e0 = tid;
const uint e1 = tid + 256u;
const int c0 = (e0 < uint(NE)) ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0;
const int t0 = (c0 + BM - 1) / BM;
const int c1 = (e1 < uint(NE)) ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0;
const int t1 = (c1 + BM - 1) / BM;

const int pc0 = simd_prefix_exclusive_sum(c0);
const int pt0 = simd_prefix_exclusive_sum(t0);
const int pc1 = simd_prefix_exclusive_sum(c1);
const int pt1 = simd_prefix_exclusive_sum(t1);

if (lane == 31u) {
    sg_c_tot[sg]      = pc0 + c0;
    sg_t_tot[sg]      = pt0 + t0;
    sg_c_tot[sg + 8u] = pc1 + c1;
    sg_t_tot[sg + 8u] = pt1 + t1;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    const int vc = (lane < 16u) ? sg_c_tot[lane] : 0;
    const int vt = (lane < 16u) ? sg_t_tot[lane] : 0;
    const int p_vc = simd_prefix_exclusive_sum(vc);
    const int p_vt = simd_prefix_exclusive_sum(vt);
    if (lane < 16u) {
        sg_c_tot[lane] = p_vc;
        sg_t_tot[lane] = p_vt;
    }
    if (lane == 16u) {
        offsets_out[NE] = p_vc;
        tile_table_out[0] = p_vt;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (e0 < uint(NE)) {
    const int o0 = sg_c_tot[sg] + pc0;
    const int to0 = sg_t_tot[sg] + pt0;
    offsets_out[e0] = o0;
    off_e[e0] = o0;
    if (c0 > 0) {
        int rem = c0;
        int y = o0;
        int nt = to0;
        while (rem > 0) {
            const int bm = min(BM, rem);
            tile_table_out[1 + nt * 3 + 0] = int(e0);
            tile_table_out[1 + nt * 3 + 1] = y;
            tile_table_out[1 + nt * 3 + 2] = bm;
            ++nt;
            y += bm;
            rem -= bm;
        }
    }
}
if (e1 < uint(NE)) {
    const int o1 = sg_c_tot[sg + 8u] + pc1;
    const int to1 = sg_t_tot[sg + 8u] + pt1;
    offsets_out[e1] = o1;
    off_e[e1] = o1;
    if (c1 > 0) {
        int rem = c1;
        int y = o1;
        int nt = to1;
        while (rem > 0) {
            const int bm = min(BM, rem);
            tile_table_out[1 + nt * 3 + 0] = int(e1);
            tile_table_out[1 + nt * 3 + 1] = y;
            tile_table_out[1 + nt * 3 + 2] = bm;
            ++nt;
            y += bm;
            rem -= bm;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int i = int(tid); i < m_slots; i += 256) {
    const int e = sel_e[i];
    int rank = 0;
    for (int j = 0; j < i; ++j) {
        rank += (sel_e[j] == e) ? 1 : 0;
    }
    const int pos = off_e[e] + rank;
    rhs_sorted_out[pos] = uint(e);
    tok_idx_out[pos] = i / TOPK;
    inverse_out[i] = pos;
    w_sorted_out[pos] = sel_w[i];
}
"""


@cache
def _route_sort_tile_kernel():
    return mx.fast.metal_kernel(
        name="v41_moe_route_sort_tile",
        input_names=["scores", "bias", "route_scale"],
        output_names=[
            "rhs_sorted_out",
            "tok_idx_out",
            "inverse_out",
            "w_sorted_out",
            "offsets_out",
            "tile_table_out",
            "flat_idx_out",
            "w_2d_out",
        ],
        source=_ROUTE_SORT_TILE_SRC,
    )


# Wave 19: 1024-thread (32-SG) wide route_sort_tile (1 SG per token up to NB=32, max 2/SG at NB=48).
_ROUTE_SORT_TILE_WIDE_SRC = r"""
const uint nb      = uint(scores_shape[0]);
const int  m_slots = int(nb) * TOPK;
const uint tid     = thread_index_in_threadgroup;
const uint lane    = thread_index_in_simdgroup;
const uint sg      = simdgroup_index_in_threadgroup;

threadgroup int        sel_e[1024];
threadgroup float      sel_w[1024];
threadgroup atomic_int counts[NE];
threadgroup int        off_e[NE];
threadgroup int        sg_c_tot[16];
threadgroup int        sg_t_tot[16];

if (tid < uint(NE)) {
    atomic_store_explicit(&counts[tid], 0, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint t = sg; t < nb; t += 32u) {
    const device float* sc_row = scores + size_t(t) * size_t(NE);
    constexpr int PER_LANE = (NE + 31) / 32;
    float bval[PER_LANE];
    float sval[PER_LANE];
    #pragma clang loop unroll(full)
    for (int j = 0; j < PER_LANE; ++j) {
        const uint e = lane + uint(j) * 32u;
        if (e < uint(NE)) {
            const float sv = sc_row[e];
            sval[j] = sv;
            bval[j] = sv + float(bias[e]);
        } else {
            sval[j] = 0.0f;
            bval[j] = -INFINITY;
        }
    }

    int   top_e[TOPK];
    float top_s[TOPK];
    float sum_w = 0.0f;

    #pragma clang loop unroll(full)
    for (int k = 0; k < TOPK; ++k) {
        float best_v = -INFINITY;
        int   best_e = NE;
        float best_s = 0.0f;
        int   best_j = -1;
        #pragma clang loop unroll(full)
        for (int j = 0; j < PER_LANE; ++j) {
            const int e = int(lane) + j * 32;
            if (bval[j] > best_v || (bval[j] == best_v && e < best_e)) {
                best_v = bval[j];
                best_e = e;
                best_s = sval[j];
                best_j = j;
            }
        }
        #pragma clang loop unroll(full)
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int   oe = simd_shuffle_xor(best_e, off);
            const float os = simd_shuffle_xor(best_s, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
                best_s = os;
            }
        }
        top_e[k] = best_e;
        top_s[k] = best_s;
        sum_w += best_s;
        if (best_j >= 0 && int(lane) + best_j * 32 == best_e) {
            bval[best_j] = -INFINITY;
        }
    }

    if (lane < uint(TOPK)) {
        const float rscale = route_scale[0];
        const float w_norm = (top_s[lane] / (sum_w + 1e-20f)) * rscale;
        const uint slot = t * uint(TOPK) + lane;
        const int  e_sel = top_e[lane];
        sel_e[slot] = e_sel;
        sel_w[slot] = w_norm;
        flat_idx_out[slot] = e_sel;
        w_2d_out[slot] = w_norm;
        atomic_fetch_add_explicit(&counts[e_sel], 1, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

int c0 = 0, t0 = 0, pc0 = 0, pt0 = 0;
if (sg < 16u) {
    c0 = (tid < uint(NE)) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0;
    t0 = (c0 + BM - 1) / BM;
    pc0 = simd_prefix_exclusive_sum(c0);
    pt0 = simd_prefix_exclusive_sum(t0);
    if (lane == 31u) {
        sg_c_tot[sg] = pc0 + c0;
        sg_t_tot[sg] = pt0 + t0;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    const int vc = (lane < 16u) ? sg_c_tot[lane] : 0;
    const int vt = (lane < 16u) ? sg_t_tot[lane] : 0;
    const int p_vc = simd_prefix_exclusive_sum(vc);
    const int p_vt = simd_prefix_exclusive_sum(vt);
    if (lane < 16u) {
        sg_c_tot[lane] = p_vc;
        sg_t_tot[lane] = p_vt;
    }
    if (lane == 16u) {
        offsets_out[NE] = p_vc;
        tile_table_out[0] = p_vt;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < uint(NE)) {
    const int o0 = sg_c_tot[sg] + pc0;
    const int to0 = sg_t_tot[sg] + pt0;
    offsets_out[tid] = o0;
    off_e[tid] = o0;
    if (c0 > 0) {
        int rem = c0;
        int y = o0;
        int nt = to0;
        while (rem > 0) {
            const int bm = min(BM, rem);
            tile_table_out[1 + nt * 3 + 0] = int(tid);
            tile_table_out[1 + nt * 3 + 1] = y;
            tile_table_out[1 + nt * 3 + 2] = bm;
            ++nt;
            y += bm;
            rem -= bm;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (int(tid) < m_slots) {
    const int e = sel_e[tid];
    int rank = 0;
    for (int j = 0; j < int(tid); ++j) {
        rank += (sel_e[j] == e) ? 1 : 0;
    }
    const int pos = off_e[e] + rank;
    rhs_sorted_out[pos] = uint(e);
    tok_idx_out[pos] = int(tid) / TOPK;
    inverse_out[tid] = pos;
    w_sorted_out[pos] = sel_w[tid];
}
"""


@cache
def _route_sort_tile_wide_kernel():
    return mx.fast.metal_kernel(
        name="v41_moe_route_sort_tile_wide",
        input_names=["scores", "bias", "route_scale"],
        output_names=[
            "rhs_sorted_out",
            "tok_idx_out",
            "inverse_out",
            "w_sorted_out",
            "offsets_out",
            "tile_table_out",
            "flat_idx_out",
            "w_2d_out",
        ],
        source=_ROUTE_SORT_TILE_WIDE_SRC,
    )


# Wave 36: 1-stage 512-thread O(1) TG-atomic counting-sort route (for 1 <= nb <= 24;
# eliminates O(M^2) serial rank loop & 1024-thread register spill; -0.19..-0.29ms/40L, 0.00e+00 exact).
_ROUTE_1S_CSORT_SRC = r"""
const uint nb      = uint(scores_shape[0]);
const int  m_slots = int(nb) * TOPK;
const uint tid     = thread_index_in_threadgroup;
const uint lane    = thread_index_in_simdgroup;
const uint sg      = simdgroup_index_in_threadgroup;

threadgroup int        sel_e[1024];
threadgroup float      sel_w[1024];
threadgroup atomic_int counts[NE];
threadgroup int        sg_c_tot[16];
threadgroup int        sg_t_tot[16];

if (tid < uint(NE)) {
    atomic_store_explicit(&counts[tid], 0, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint t = sg; t < nb; t += 16u) {
    const device float* sc_row = scores + size_t(t) * size_t(NE);
    constexpr int PER_LANE = (NE + 31) / 32;
    float bval[PER_LANE];
    float sval[PER_LANE];
    #pragma clang loop unroll(full)
    for (int j = 0; j < PER_LANE; ++j) {
        const uint e = lane + uint(j) * 32u;
        if (e < uint(NE)) {
            const float sv = sc_row[e];
            sval[j] = sv;
            bval[j] = sv + float(bias[e]);
        } else {
            sval[j] = 0.0f;
            bval[j] = -INFINITY;
        }
    }

    int   top_e[TOPK];
    float top_s[TOPK];
    float sum_w = 0.0f;

    #pragma clang loop unroll(full)
    for (int k = 0; k < TOPK; ++k) {
        float best_v = -INFINITY;
        int   best_e = NE;
        float best_s = 0.0f;
        int   best_j = -1;
        #pragma clang loop unroll(full)
        for (int j = 0; j < PER_LANE; ++j) {
            const int e = int(lane) + j * 32;
            if (bval[j] > best_v || (bval[j] == best_v && e < best_e)) {
                best_v = bval[j];
                best_e = e;
                best_s = sval[j];
                best_j = j;
            }
        }
        #pragma clang loop unroll(full)
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int   oe = simd_shuffle_xor(best_e, off);
            const float os = simd_shuffle_xor(best_s, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
                best_s = os;
            }
        }
        top_e[k] = best_e;
        top_s[k] = best_s;
        sum_w += best_s;
        if (best_j >= 0 && int(lane) + best_j * 32 == best_e) {
            bval[best_j] = -INFINITY;
        }
    }

    if (lane < uint(TOPK)) {
        const float rscale = route_scale[0];
        const float w_norm = (top_s[lane] / (sum_w + 1e-20f)) * rscale;
        const uint slot = t * uint(TOPK) + lane;
        const int  e_sel = top_e[lane];
        sel_e[slot] = e_sel;
        sel_w[slot] = w_norm;
        flat_idx_out[slot] = e_sel;
        w_2d_out[slot] = w_norm;
        atomic_fetch_add_explicit(&counts[e_sel], 1, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int c0  = (tid < uint(NE)) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0;
const int t0  = (c0 + BM - 1) / BM;
const int pc0 = simd_prefix_exclusive_sum(c0);
const int pt0 = simd_prefix_exclusive_sum(t0);
if (lane == 31u) {
    sg_c_tot[sg] = pc0 + c0;
    sg_t_tot[sg] = pt0 + t0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    const int vc   = (lane < 16u) ? sg_c_tot[lane] : 0;
    const int vt   = (lane < 16u) ? sg_t_tot[lane] : 0;
    const int p_vc = simd_prefix_exclusive_sum(vc);
    const int p_vt = simd_prefix_exclusive_sum(vt);
    if (lane < 16u) {
        sg_c_tot[lane] = p_vc;
        sg_t_tot[lane] = p_vt;
    }
    if (lane == 16u) {
        offsets_out[NE] = p_vc;
        tile_table_out[0] = p_vt;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < uint(NE)) {
    const int o0  = sg_c_tot[sg] + pc0;
    const int to0 = sg_t_tot[sg] + pt0;
    offsets_out[tid] = o0;
    atomic_store_explicit(&counts[tid], o0, memory_order_relaxed);
    if (c0 > 0) {
        int rem = c0;
        int y   = o0;
        int nt  = to0;
        while (rem > 0) {
            const int bm = min(BM, rem);
            tile_table_out[1 + nt * 3 + 0] = int(tid);
            tile_table_out[1 + nt * 3 + 1] = y;
            tile_table_out[1 + nt * 3 + 2] = bm;
            ++nt;
            y += bm;
            rem -= bm;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int slot = int(tid); slot < m_slots; slot += 512) {
    const int e = sel_e[slot];
    const int pos = atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
    rhs_sorted_out[pos] = uint(e);
    tok_idx_out[pos]    = slot / TOPK;
    inverse_out[slot]   = pos;
    w_sorted_out[pos]   = sel_w[slot];
}
"""


# Wave 36: 2-stage parallel TopK (nb TGs x 32T across GPU cores) + 512-thread register-cached
# O(1) TG-atomic counting sort (for nb >= 25; -0.45..-0.78ms/40L at nb=40..64, 0.00e+00 exact).
_ROUTE_S1_TOPK_SRC = r"""
const uint t    = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;

const device float* sc_row = scores + size_t(t) * size_t(NE);
constexpr int PER_LANE = (NE + 31) / 32;
float bval[PER_LANE];
float sval[PER_LANE];
#pragma clang loop unroll(full)
for (int j = 0; j < PER_LANE; ++j) {
    const uint e = lane + uint(j) * 32u;
    if (e < uint(NE)) {
        const float sv = sc_row[e];
        sval[j] = sv;
        bval[j] = sv + float(bias[e]);
    } else {
        sval[j] = 0.0f;
        bval[j] = -INFINITY;
    }
}

int   top_e[TOPK];
float top_s[TOPK];
float sum_w = 0.0f;

#pragma clang loop unroll(full)
for (int k = 0; k < TOPK; ++k) {
    float best_v = -INFINITY;
    int   best_e = NE;
    float best_s = 0.0f;
    int   best_j = -1;
    #pragma clang loop unroll(full)
    for (int j = 0; j < PER_LANE; ++j) {
        const int e = int(lane) + j * 32;
        if (bval[j] > best_v || (bval[j] == best_v && e < best_e)) {
            best_v = bval[j];
            best_e = e;
            best_s = sval[j];
            best_j = j;
        }
    }
    #pragma clang loop unroll(full)
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(best_v, off);
        const int   oe = simd_shuffle_xor(best_e, off);
        const float os = simd_shuffle_xor(best_s, off);
        if (ov > best_v || (ov == best_v && oe < best_e)) {
            best_v = ov;
            best_e = oe;
            best_s = os;
        }
    }
    top_e[k] = best_e;
    top_s[k] = best_s;
    sum_w += best_s;
    if (best_j >= 0 && int(lane) + best_j * 32 == best_e) {
        bval[best_j] = -INFINITY;
    }
}

if (lane < uint(TOPK)) {
    const float rscale = route_scale[0];
    const float w_norm = (top_s[lane] / (sum_w + 1e-20f)) * rscale;
    const uint slot = t * uint(TOPK) + lane;
    flat_idx_out[slot] = top_e[lane];
    w_2d_out[slot] = w_norm;
}
"""


_ROUTE_S2_CSORT_SRC = r"""
const int  m_slots = int(flat_idx_shape[0]);
const uint tid     = thread_index_in_threadgroup;
const uint lane    = thread_index_in_simdgroup;
const uint sg      = simdgroup_index_in_threadgroup;

threadgroup atomic_int counts[NE];
threadgroup int        sg_c_tot[16];
threadgroup int        sg_t_tot[16];

if (tid < uint(NE)) {
    atomic_store_explicit(&counts[tid], 0, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int slot0 = int(tid);
const int slot1 = int(tid) + 512;
int   e0 = -1, e1 = -1;
float w0 = 0.0f, w1 = 0.0f;
if (slot0 < m_slots) {
    e0 = flat_idx[slot0];
    w0 = w_2d[slot0];
    atomic_fetch_add_explicit(&counts[e0], 1, memory_order_relaxed);
}
if (slot1 < m_slots) {
    e1 = flat_idx[slot1];
    w1 = w_2d[slot1];
    atomic_fetch_add_explicit(&counts[e1], 1, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int c0  = (tid < uint(NE)) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0;
const int t0  = (c0 + BM - 1) / BM;
const int pc0 = simd_prefix_exclusive_sum(c0);
const int pt0 = simd_prefix_exclusive_sum(t0);
if (lane == 31u) {
    sg_c_tot[sg] = pc0 + c0;
    sg_t_tot[sg] = pt0 + t0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    const int vc   = (lane < 16u) ? sg_c_tot[lane] : 0;
    const int vt   = (lane < 16u) ? sg_t_tot[lane] : 0;
    const int p_vc = simd_prefix_exclusive_sum(vc);
    const int p_vt = simd_prefix_exclusive_sum(vt);
    if (lane < 16u) {
        sg_c_tot[lane] = p_vc;
        sg_t_tot[lane] = p_vt;
    }
    if (lane == 16u) {
        offsets_out[NE] = p_vc;
        tile_table_out[0] = p_vt;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < uint(NE)) {
    const int o0  = sg_c_tot[sg] + pc0;
    const int to0 = sg_t_tot[sg] + pt0;
    offsets_out[tid] = o0;
    atomic_store_explicit(&counts[tid], o0, memory_order_relaxed);
    if (c0 > 0) {
        int rem = c0;
        int y   = o0;
        int nt  = to0;
        while (rem > 0) {
            const int bm = min(BM, rem);
            tile_table_out[1 + nt * 3 + 0] = int(tid);
            tile_table_out[1 + nt * 3 + 1] = y;
            tile_table_out[1 + nt * 3 + 2] = bm;
            ++nt;
            y += bm;
            rem -= bm;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (slot0 < m_slots) {
    const int pos = atomic_fetch_add_explicit(&counts[e0], 1, memory_order_relaxed);
    rhs_sorted_out[pos] = uint(e0);
    tok_idx_out[pos]    = slot0 / TOPK;
    inverse_out[slot0]  = pos;
    w_sorted_out[pos]   = w0;
}
if (slot1 < m_slots) {
    const int pos = atomic_fetch_add_explicit(&counts[e1], 1, memory_order_relaxed);
    rhs_sorted_out[pos] = uint(e1);
    tok_idx_out[pos]    = slot1 / TOPK;
    inverse_out[slot1]  = pos;
    w_sorted_out[pos]   = w1;
}
"""


@cache
def _route_1s_csort_kernel():
    return mx.fast.metal_kernel(
        name="v41_moe_route_1s_csort",
        input_names=["scores", "bias", "route_scale"],
        output_names=[
            "rhs_sorted_out",
            "tok_idx_out",
            "inverse_out",
            "w_sorted_out",
            "offsets_out",
            "tile_table_out",
            "flat_idx_out",
            "w_2d_out",
        ],
        source=_ROUTE_1S_CSORT_SRC,
    )


@cache
def _route_s1_topk_kernel():
    return mx.fast.metal_kernel(
        name="v41_moe_route_s1_topk",
        input_names=["scores", "bias", "route_scale"],
        output_names=["flat_idx_out", "w_2d_out"],
        source=_ROUTE_S1_TOPK_SRC,
    )


@cache
def _route_s2_csort_kernel():
    return mx.fast.metal_kernel(
        name="v41_moe_route_s2_csort",
        input_names=["flat_idx", "w_2d"],
        output_names=[
            "rhs_sorted_out",
            "tok_idx_out",
            "inverse_out",
            "w_sorted_out",
            "offsets_out",
            "tile_table_out",
        ],
        source=_ROUTE_S2_CSORT_SRC,
    )


_GATE_SPLITK_NAX_SRC = r"""
constexpr int BM_TILE = USE_32 ? 32 : 16;
const uint lane = thread_index_in_simdgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int sk_id = int(threadgroup_position_in_grid.y);
const int nb = nb_buf[0];

{
    const int n_tgs_tot = (NE / 32) * SPLIT_K;
    const int tg_lin = sk_id * (NE / 32) + tile_n;
    const int n_qgrps = nb * (DIM / 32);
    for (int gq = tg_lin; gq < n_qgrps; gq += n_tgs_tot) {
        const ulong off = ulong(gq) * 32ul + ulong(lane);
        const float v = float(x[off]);
        const float sc = v41_act_scale_f(max(simd_max(abs(v)), 1e-4f));
        xq[off] = v41_act_quant_bf16(v, sc);
    }
}

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int n0 = tile_n * 32;

const int k_per = DIM / SPLIT_K;
const int k_start = sk_id * k_per;
const int k_end = k_start + k_per;

const device bfloat* w00 = gw + ulong(n0 + fm) * ulong(DIM) + ulong(4 * q4);
const device bfloat* w01 = gw + ulong(n0 + fm + 8) * ulong(DIM) + ulong(4 * q4);
const device bfloat* w10 = gw + ulong(n0 + 16 + fm) * ulong(DIM) + ulong(4 * q4);
const device bfloat* w11 = gw + ulong(n0 + 16 + fm + 8) * ulong(DIM) + ulong(4 * q4);

const device bfloat* x0 = x + ulong(min(fm, nb - 1)) * ulong(DIM) + ulong(4 * q4);
const device bfloat* x1 = x + ulong(min(fm + 8, nb - 1)) * ulong(DIM) + ulong(4 * q4);
const device bfloat* x2 = USE_32 ? (x + ulong(min(fm + 16, nb - 1)) * ulong(DIM) + ulong(4 * q4)) : x0;
const device bfloat* x3 = USE_32 ? (x + ulong(min(fm + 24, nb - 1)) * ulong(DIM) + ulong(4 * q4)) : x1;
const device bfloat* x4 = HAS_TAIL16 ? (x + ulong(min(32 + fm, nb - 1)) * ulong(DIM) + ulong(4 * q4)) : x0;
const device bfloat* x5 = HAS_TAIL16 ? (x + ulong(min(32 + fm + 8, nb - 1)) * ulong(DIM) + ulong(4 * q4)) : x1;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    BM_TILE, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>,
    float>();
#pragma clang loop unroll(full)
for (short i = 0; i < (USE_32 ? 32 : 16); ++i) ct_c[i] = 0.0f;

constexpr auto desc16 = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc16, metal::execution_simdgroup> op16;
auto ct_a16 = op16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b16 = op16.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c16 = op16.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a16)>,
    metal::remove_addrspace_t<decltype(ct_b16)>,
    float>();
if (HAS_TAIL16) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) ct_c16[i] = 0.0f;
}

for (int k = k_start; k < k_end; k += 16) {
    const packed_bfloat4 b00 = *(const device packed_bfloat4*)(w00 + k);
    const packed_bfloat4 b01 = *(const device packed_bfloat4*)(w01 + k);
    const packed_bfloat4 b10 = *(const device packed_bfloat4*)(w10 + k);
    const packed_bfloat4 b11 = *(const device packed_bfloat4*)(w11 + k);
    ct_b[0] = b00[0]; ct_b[1] = b00[1]; ct_b[2] = b00[2]; ct_b[3] = b00[3];
    ct_b[4] = b01[0]; ct_b[5] = b01[1]; ct_b[6] = b01[2]; ct_b[7] = b01[3];
    ct_b[8] = b10[0]; ct_b[9] = b10[1]; ct_b[10] = b10[2]; ct_b[11] = b10[3];
    ct_b[12] = b11[0]; ct_b[13] = b11[1]; ct_b[14] = b11[2]; ct_b[15] = b11[3];

    const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x0 + k);
    const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x1 + k);
    ct_a[0] = a0[0]; ct_a[1] = a0[1]; ct_a[2] = a0[2]; ct_a[3] = a0[3];
    ct_a[4] = a1[0]; ct_a[5] = a1[1]; ct_a[6] = a1[2]; ct_a[7] = a1[3];
    if (USE_32) {
        const packed_bfloat4 a2 = *(const device packed_bfloat4*)(x2 + k);
        const packed_bfloat4 a3 = *(const device packed_bfloat4*)(x3 + k);
        ct_a[8]  = a2[0]; ct_a[9]  = a2[1]; ct_a[10] = a2[2]; ct_a[11] = a2[3];
        ct_a[12] = a3[0]; ct_a[13] = a3[1]; ct_a[14] = a3[2]; ct_a[15] = a3[3];
    }
    op.run(ct_a, ct_b, ct_c);
    if (HAS_TAIL16) {
        const packed_bfloat4 a4 = *(const device packed_bfloat4*)(x4 + k);
        const packed_bfloat4 a5 = *(const device packed_bfloat4*)(x5 + k);
        ct_a16[0] = a4[0]; ct_a16[1] = a4[1]; ct_a16[2] = a4[2]; ct_a16[3] = a4[3];
        ct_a16[4] = a5[0]; ct_a16[5] = a5[1]; ct_a16[6] = a5[2]; ct_a16[7] = a5[3];
        #pragma clang loop unroll(full)
        for (short bi_i = 0; bi_i < 16; ++bi_i) ct_b16[bi_i] = ct_b[bi_i];
        op16.run(ct_a16, ct_b16, ct_c16);
    }
}

const ulong base_sk = ulong(sk_id) * ulong(nb) * ulong(NE);
if (!USE_32) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = fm + 8 * i;
        if (r < nb) {
            device float* yp = p_scores + base_sk + ulong(r) * ulong(NE) + ulong(n0 + fn);
            yp[0]  = ct_c[4*i+0];   yp[1]  = ct_c[4*i+1];
            yp[2]  = ct_c[4*i+2];   yp[3]  = ct_c[4*i+3];
            yp[16] = ct_c[8+4*i+0]; yp[17] = ct_c[8+4*i+1];
            yp[18] = ct_c[8+4*i+2]; yp[19] = ct_c[8+4*i+3];
        }
    }
} else {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) {
        auto idx = ct_c.get_multidimensional_index(i);
        const int r = int(idx[1]);
        if (r < nb) {
            p_scores[base_sk + ulong(r) * ulong(NE) + ulong(n0 + int(idx[0]))] = ct_c[i];
        }
    }
    if (HAS_TAIL16) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = 32 + fm + 8 * i;
            if (r < nb) {
                device float* yp = p_scores + base_sk + ulong(r) * ulong(NE) + ulong(n0 + fn);
                yp[0]  = ct_c16[4*i+0];   yp[1]  = ct_c16[4*i+1];
                yp[2]  = ct_c16[4*i+2];   yp[3]  = ct_c16[4*i+3];
                yp[16] = ct_c16[8+4*i+0]; yp[17] = ct_c16[8+4*i+1];
                yp[18] = ct_c16[8+4*i+2]; yp[19] = ct_c16[8+4*i+3];
            }
        }
    }
}
"""

_ROUTE_SORT_TILE_SPLITK_SRC = (
    _ROUTE_SORT_TILE_SRC
    .replace("const uint nb      = uint(scores_shape[0]);", "const uint nb      = uint(p_scores_shape[1]);")
    .replace("const device float* sc_row = scores + size_t(t) * size_t(NE);", "const float inv_temp = 1.0f / gate_temp[0];")
    .replace(
        "const float sv = sc_row[e];",
        """float raw = 0.0f;
            #pragma clang loop unroll(full)
            for (int sk = 0; sk < SPLIT_K; ++sk) {
                raw += p_scores[(ulong(sk) * ulong(nb) + ulong(t)) * ulong(NE) + ulong(e)];
            }
            raw *= inv_temp;
            const float sp = (raw > 20.0f) ? raw : log(1.0f + exp(raw));
            const float sv = sqrt(sp);""",
    )
)


@cache
def _gate_splitk_nax_kernel():
    from .moe_expert_tiled import _FUSED_NAX_HDR

    return mx.fast.metal_kernel(
        name="v41_moe_gate_splitk_nax",
        input_names=["x", "gw", "nb_buf"],
        output_names=["p_scores", "xq"],
        header=_FUSED_NAX_HDR,
        source=_GATE_SPLITK_NAX_SRC,
    )


@cache
def _route_sort_tile_splitk_kernel():
    return mx.fast.metal_kernel(
        name="v41_moe_route_sort_tile_splitk",
        input_names=["p_scores", "bias", "route_scale", "gate_temp"],
        output_names=[
            "rhs_sorted_out",
            "tok_idx_out",
            "inverse_out",
            "w_sorted_out",
            "offsets_out",
            "tile_table_out",
            "flat_idx_out",
            "w_2d_out",
        ],
        source=_ROUTE_SORT_TILE_SPLITK_SRC,
    )


def _splitk_gate_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_SPLITK_GATE", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _shared_splitk_nax_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_SHARED_SPLITK_NAX", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _fused_shared_w13_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_FUSED_SHARED_W13", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def fused_shared_nax_enabled() -> bool:
    """Fused register-direct Metal 4 NAX 8-bit shared_experts (w1+w3+SwiGLU+act_quant & w2+combine)."""
    raw = os.environ.get("OMLX_V41_FUSED_SHARED_NAX", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _get_fused_shared_w13(shared_experts):
    """Lazily concatenate shared_experts [w1; w3] for a single mx.quantized_matmul launch."""
    if not _fused_shared_w13_enabled():
        return None
    cached = getattr(shared_experts, "_omlx_fused_w13", None)
    w1, w3 = shared_experts.w1, shared_experts.w3
    if cached is not None:
        if cached[0] is w1.weight and cached[1] is w3.weight:
            return cached[2]
    if (
        w1.bits != w3.bits
        or w1.group_size != w3.group_size
        or w1.mode != w3.mode
        or (w1.get("biases") is None) != (w3.get("biases") is None)
        or getattr(w1, "is_2d_scales", False) != getattr(w3, "is_2d_scales", False)
    ):
        return None
    if getattr(w1, "is_2d_scales", False) and (
        int(w1.weight.shape[0]) % 32 != 0 or int(w3.weight.shape[0]) % 32 != 0
    ):
        return None
    w13 = mx.concatenate([w1.weight, w3.weight], axis=0)
    sc13 = mx.concatenate([w1.scales, w3.scales], axis=0)
    b1, b3 = w1.get("biases"), w3.get("biases")
    bi13 = mx.concatenate([b1, b3], axis=0) if b1 is not None else None
    mx.eval(w13, sc13) if bi13 is None else mx.eval(w13, sc13, bi13)
    res = (w13, sc13, bi13, int(w1.weight.shape[0]))
    object.__setattr__(shared_experts, "_omlx_fused_w13", (w1.weight, w3.weight, res))
    return res


def _can_use_sorted_gather_qmm(nb: int, formats, config) -> bool:
    min_nb = _gather_qmm_min_nb()
    if nb <= 16 and (nb < min_nb or not _gather_qmm_enabled()):
        return False
    if mx.default_device() == mx.cpu:
        return False
    if config.moe_inter_dim % 32 != 0:
        return False
    # Routed experts may be affine (gs in 32/64/128, bits in 2/3/4/6/8) or mxfp4 (gs=32, bits=4);
    # shared experts may be affine or mxfp8.
    return (
        all(f is not None and f[0] in ("affine", "mxfp4") for f in formats[:3])
        and all(f is not None and f[0] in ("affine", "mxfp8") for f in formats[3:])
    )


def _fused_decode_moe_gather_qmm(moe, x, config, *, return_flat_idx=False):
    """Expert-coalesced routed MoE via stock MLX sorted mx.gather_qmm(sorted_indices=True).

    Preserves every DeepSeek-V4.1 rounding point:
      1. Gate + act_quant(x) via _gate() (exact sqrt-softplus scores + group-32 FP8 xq).
      2. Top-k of (scores + bias) with normalized unbiased routing weights * route_scale.
      3. Routed w1/w3 via sorted mx.gather_qmm(sorted_indices=True) -> BF16.
      4. SwiGLU with swiglu_limit + routing-weight multiply BEFORE BF16 cast + group-32
         FP8 activation round-trip via quantize_swiglu_activation().
      5. Routed w2 via sorted mx.gather_qmm(sorted_indices=True) -> BF16.
      6. Shared expert w1/w3/w2 via mx.quantized_matmul + quantize_swiglu_activation().
      7. FP32 sum of routed + shared -> BF16 via combine_sorted_experts().
    """
    nb = x.shape[0]
    dim, inter, ne, topk = (
        config.dim,
        config.moe_inter_dim,
        config.n_routed_experts,
        config.n_activated_experts,
    )
    m_slots = nb * topk
    offsets = None
    tile_table = None
    # Wave 19: Zero-TG-SRAM BN=16 NAX gate + wide route_sort_tile beats splitk_gate across
    # nb=9..48 by -0.71 to -1.73ms; keep nb<=8 on Wave 18C rounding for 10/10 exact greedy SHAs.
    can_bn16_gate = (
        _nax_gate_enabled()
        and mx.default_device() != mx.cpu
        and 9 <= nb <= 128
        and ne % 16 == 0
        and dim % 512 == 0
        and x.dtype == mx.bfloat16
        and moe.gate.weight.dtype == mx.bfloat16
    )
    use_splitk_gate = (
        not can_bn16_gate
        and _splitk_gate_enabled()
        and _fused_moe_route_enabled()
        and mx.default_device() != mx.cpu
        and (nb == 8 or 17 <= nb <= 28)
        and m_slots <= 512
        and 32 <= ne <= 512
        and ne % 32 == 0
        and dim % 256 == 0
        and 1 <= topk <= 8
        and x.dtype == mx.bfloat16
        and moe.gate.weight.dtype == mx.bfloat16
    )
    if use_splitk_gate:
        from .moe_expert_tiled import _nb_i32

        sk_g = 16
        u32_g = 1 if nb >= 17 else 0
        ht16_g = 1 if nb > 32 else 0
        p_scores, xq_bf16 = _gate_splitk_nax_kernel()(
            inputs=[mx.contiguous(x), mx.contiguous(moe.gate.weight), _nb_i32(nb)],
            template=[("NE", ne), ("DIM", dim), ("SPLIT_K", sk_g), ("USE_32", u32_g), ("HAS_TAIL16", ht16_g)],
            grid=((ne // 32) * 32, sk_g, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(sk_g, nb, ne), (nb, dim)],
            output_dtypes=[mx.float32, mx.bfloat16],
        )
        max_tiles = max(1, min(m_slots, (m_slots + ne * 15) // 16))
        (
            rhs_sorted,
            tok_idx,
            inverse,
            w_sorted,
            offsets,
            tile_table,
            flat_idx,
            w_2d_flat,
        ) = _route_sort_tile_splitk_kernel()(
            inputs=[
                p_scores,
                moe.gate.bias,
                _const((config.route_scale,)),
                _const((getattr(config, "gate_temp", 1.0),)),
            ],
            template=[("NE", ne), ("TOPK", topk), ("BM", 16), ("SPLIT_K", sk_g)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (m_slots,), (m_slots,), (m_slots,), (m_slots,),
                (ne + 1,), (1 + max_tiles * 3,), (m_slots,), (m_slots,),
            ],
            output_dtypes=[
                mx.uint32, mx.int32, mx.int32, mx.float32,
                mx.int32, mx.int32, mx.int32, mx.float32,
            ],
        )
        idx_2d = flat_idx.reshape(nb, topk)
        w_2d = w_2d_flat.reshape(nb, topk)
    else:
        scores, xq = _gate(moe, x, config, out_bf16=True)
        xq_bf16 = xq.reshape(nb, dim) if xq.dtype == mx.bfloat16 else xq.reshape(nb, dim).astype(mx.bfloat16)

        if (
            _fused_moe_route_enabled()
            and mx.default_device() != mx.cpu
            and 1 <= nb <= 128
            and m_slots <= 1024
            and 1 <= ne <= 512
            and 1 <= topk <= 8
        ):
            max_tiles = max(1, min(m_slots, (m_slots + ne * 15) // 16))
            if nb >= 25:
                flat_idx, w_2d_flat = _route_s1_topk_kernel()(
                    inputs=[scores.reshape(nb, ne), moe.gate.bias, _const((config.route_scale,))],
                    template=[("NE", ne), ("TOPK", topk)],
                    grid=(nb * 32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(m_slots,), (m_slots,)],
                    output_dtypes=[mx.int32, mx.float32],
                )
                (
                    rhs_sorted,
                    tok_idx,
                    inverse,
                    w_sorted,
                    offsets,
                    tile_table,
                ) = _route_s2_csort_kernel()(
                    inputs=[flat_idx, w_2d_flat],
                    template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
                    grid=(512, 1, 1),
                    threadgroup=(512, 1, 1),
                    output_shapes=[
                        (m_slots,),
                        (m_slots,),
                        (m_slots,),
                        (m_slots,),
                        (ne + 1,),
                        (1 + max_tiles * 3,),
                    ],
                    output_dtypes=[
                        mx.uint32,
                        mx.int32,
                        mx.int32,
                        mx.float32,
                        mx.int32,
                        mx.int32,
                    ],
                )
            else:
                (
                    rhs_sorted,
                    tok_idx,
                    inverse,
                    w_sorted,
                    offsets,
                    tile_table,
                    flat_idx,
                    w_2d_flat,
                ) = _route_1s_csort_kernel()(
                    inputs=[scores.reshape(nb, ne), moe.gate.bias, _const((config.route_scale,))],
                    template=[("NE", ne), ("TOPK", topk), ("BM", 16)],
                    grid=(512, 1, 1),
                    threadgroup=(512, 1, 1),
                    output_shapes=[
                        (m_slots,),
                        (m_slots,),
                        (m_slots,),
                        (m_slots,),
                        (ne + 1,),
                        (1 + max_tiles * 3,),
                        (m_slots,),
                        (m_slots,),
                    ],
                    output_dtypes=[
                        mx.uint32,
                        mx.int32,
                        mx.int32,
                        mx.float32,
                        mx.int32,
                        mx.int32,
                        mx.int32,
                        mx.float32,
                    ],
                )
            idx_2d = flat_idx.reshape(nb, topk)
            w_2d = w_2d_flat.reshape(nb, topk)
        else:
            scores_2d = scores.reshape(nb, ne)
            biased = scores_2d + moe.gate.bias
            idx_2d = mx.argsort(-biased, axis=-1)[:, :topk].astype(mx.int32)
            raw_w = mx.take_along_axis(scores_2d, idx_2d, axis=-1)
            w_2d = (raw_w / (mx.sum(raw_w, axis=-1, keepdims=True) + 1e-20)) * config.route_scale

            flat_idx = idx_2d.reshape(-1)
            order = mx.argsort(flat_idx)
            inverse = mx.argsort(order)
            rhs_sorted = flat_idx[order].astype(mx.uint32)
            tok_idx = (order // topk).astype(mx.int32)
            w_sorted = w_2d.reshape(-1)[order]

    e, s = moe.experts, moe.shared_experts
    tiled_mode = _moe_tiled_mode()
    nax_shape_ok = (
        mx.default_device() != mx.cpu
        and e.w1.mode == "affine"
        and e.w3.mode == "affine"
        and e.w2.mode == "affine"
        and dim % 128 == 0
        and inter % 128 == 0
        and e.w1.group_size == 64
        and e.w3.group_size == 64
        and e.w2.group_size == 64
        and e.w1.scales.dtype == mx.bfloat16
        and e.w2.scales.dtype == mx.bfloat16
        and e.w3.scales.dtype == mx.bfloat16
        and e.w1.biases.dtype == mx.bfloat16
        and e.w2.biases.dtype == mx.bfloat16
        and e.w3.biases.dtype == mx.bfloat16
    )
    use_fused_w13 = (
        tiled_mode in ("off", "auto")
        and _fused_moe_w13_enabled()
        and nax_shape_ok
        and e.w1.bits == e.w3.bits
        and (
            (e.w1.bits == 2 and m_slots >= 36)
            or (e.w1.bits == 3 and m_slots >= 24)
        )
    )
    use_lean_w2 = (
        tiled_mode in ("off", "auto")
        and _lean_moe_w2_enabled()
        and nax_shape_ok
        and e.w2.bits == 3
        and m_slots >= 24
    )
    use_tiled = (
        tiled_mode != "off"
        and e.w1.group_size == 64
        and e.w3.group_size == 64
        and e.w2.group_size == 64
        and e.w1.bits in (2, 3)
        and e.w3.bits in (2, 3)
        and e.w2.bits in (2, 3)
    )
    tiled_w13 = getattr(e, "_omlx_tiled_w13", None)
    tiled_w2 = getattr(e, "_omlx_tiled_w2", None)
    if tiled_w13 is not None and tiled_w2 is not None:
        from .moe_expert_tiled import (
            gather_mm_active_tiles,
            gather_mm_offsets,
            gather_qmm_fused_w13_tiled_nax,
            gather_qmm_w2_tiled_nax,
        )
        if tile_table is None:
            if offsets is None:
                offsets = gather_mm_offsets(rhs_sorted, ne)
            tile_table = gather_mm_active_tiles(offsets, ne, m_slots, bm=16)
        w13_pk, b13, n_inter, n_dim, _ = tiled_w13
        w2_pk, _, _, _, _ = tiled_w2
        h_r = gather_qmm_fused_w13_tiled_nax(
            xq_bf16,
            w13_pk,
            w_sorted,
            tok_idx,
            tile_table,
            n_out=n_inter,
            k_in=n_dim,
            bits=b13,
            swiglu_limit=config.swiglu_limit,
            direct_x=False,
        )
        routed_sorted = gather_qmm_w2_tiled_nax(
            h_r,
            w2_pk,
            tile_table,
            n_out=n_dim,
            k_in=n_inter,
            ks=2,
        )
    elif use_fused_w13 or use_lean_w2:
        from .moe_expert_tiled import (
            gather_mm_active_tiles,
            gather_mm_offsets,
            gather_qmm_fused_w13_nax,
            gather_qmm_w2_lean_nax,
        )
        if tile_table is None:
            if offsets is None:
                offsets = gather_mm_offsets(rhs_sorted, ne)
            tile_table = gather_mm_active_tiles(offsets, ne, m_slots, bm=16)
        if use_fused_w13:
            w13_ks = 1 if e.w1.bits == 2 else 2
            h_r = gather_qmm_fused_w13_nax(
                xq_bf16,
                e.w1.weight,
                e.w1.scales,
                e.w1.biases,
                e.w3.weight,
                e.w3.scales,
                e.w3.biases,
                w_sorted,
                tok_idx,
                tile_table,
                bits=e.w1.bits,
                swiglu_limit=config.swiglu_limit,
                ks=w13_ks,
            )
        else:
            x_sorted = xq_bf16[tok_idx][:, None, :]
            g_r = mx.gather_qmm(
                x_sorted,
                e.w1.weight,
                e.w1.scales,
                e.w1.biases,
                rhs_indices=rhs_sorted,
                transpose=True,
                group_size=e.w1.group_size,
                bits=e.w1.bits,
                mode="affine",
                sorted_indices=True,
            )
            u_r = mx.gather_qmm(
                x_sorted,
                e.w3.weight,
                e.w3.scales,
                e.w3.biases,
                rhs_indices=rhs_sorted,
                transpose=True,
                group_size=e.w3.group_size,
                bits=e.w3.bits,
                mode="affine",
                sorted_indices=True,
            )
            h_r = quantize_swiglu_activation(g_r, u_r, w_sorted, mx.bfloat16, config.swiglu_limit)
        if use_lean_w2:
            routed_sorted = gather_qmm_w2_lean_nax(
                h_r,
                e.w2.weight,
                e.w2.scales,
                e.w2.biases,
                tile_table,
                bits=e.w2.bits,
                bn=32,
                ks=2,
            )
        else:
            routed_sorted = mx.gather_qmm(
                h_r,
                e.w2.weight,
                e.w2.scales,
                e.w2.biases,
                rhs_indices=rhs_sorted,
                transpose=True,
                group_size=e.w2.group_size,
                bits=e.w2.bits,
                mode="affine",
                sorted_indices=True,
            )
    elif use_tiled:
        from .moe_expert_tiled import (
            gather_mm_active_tiles,
            gather_mm_offsets,
            gather_qmm_o25e,
            will_use_tiled,
        )
        x_sorted = xq_bf16[tok_idx][:, None, :]
        need_tiles = (
            will_use_tiled(m_slots, ne, e.w1.bits, tiled_mode)
            or will_use_tiled(m_slots, ne, e.w3.bits, tiled_mode)
            or will_use_tiled(m_slots, ne, e.w2.bits, tiled_mode)
        )
        if need_tiles and tile_table is None:
            if offsets is None:
                offsets = gather_mm_offsets(rhs_sorted, ne)
            tile_table = gather_mm_active_tiles(offsets, ne, m_slots, bm=16)
        elif not need_tiles:
            offsets = None
            tile_table = None
        g_r = gather_qmm_o25e(
            x_sorted, e.w1.weight, e.w1.scales, e.w1.biases, rhs_sorted,
            bits=e.w1.bits, group_size=64, mode=tiled_mode, offsets=offsets, tile_table=tile_table,
        )
        u_r = gather_qmm_o25e(
            x_sorted, e.w3.weight, e.w3.scales, e.w3.biases, rhs_sorted,
            bits=e.w3.bits, group_size=64, mode=tiled_mode, offsets=offsets, tile_table=tile_table,
        )
        h_r = quantize_swiglu_activation(g_r, u_r, w_sorted, mx.bfloat16, config.swiglu_limit)
        routed_sorted = gather_qmm_o25e(
            h_r, e.w2.weight, e.w2.scales, e.w2.biases, rhs_sorted,
            bits=e.w2.bits, group_size=64, mode=tiled_mode, offsets=offsets, tile_table=tile_table,
        )
    else:
        x_sorted = xq_bf16[tok_idx][:, None, :]
        g_r = mx.gather_qmm(
            x_sorted,
            e.w1.weight,
            e.w1.scales,
            e.w1.get("biases"),
            rhs_indices=rhs_sorted,
            transpose=True,
            group_size=e.w1.group_size,
            bits=e.w1.bits,
            mode=e.w1.mode,
            sorted_indices=True,
        )
        u_r = mx.gather_qmm(
            x_sorted,
            e.w3.weight,
            e.w3.scales,
            e.w3.get("biases"),
            rhs_indices=rhs_sorted,
            transpose=True,
            group_size=e.w3.group_size,
            bits=e.w3.bits,
            mode=e.w3.mode,
            sorted_indices=True,
        )
        h_r = quantize_swiglu_activation(g_r, u_r, w_sorted, mx.bfloat16, config.swiglu_limit)
        routed_sorted = mx.gather_qmm(
            h_r,
            e.w2.weight,
            e.w2.scales,
            e.w2.get("biases"),
            rhs_indices=rhs_sorted,
            transpose=True,
            group_size=e.w2.group_size,
            bits=e.w2.bits,
            mode=e.w2.mode,
            sorted_indices=True,
        )

    use_shared_splitk = (
        _shared_splitk_nax_enabled()
        and fused_shared_nax_enabled()
        and mx.default_device() != mx.cpu
        and nb == 8
        and topk == 6
        and s.w1.mode == "affine"
        and s.w3.mode == "affine"
        and s.w2.mode == "affine"
        and s.w1.bits == 8
        and s.w3.bits == 8
        and s.w2.bits == 8
        and s.w1.group_size == 64
        and s.w3.group_size == 64
        and s.w2.group_size == 64
        and s.w1.get("biases") is not None
        and s.w3.get("biases") is not None
        and s.w2.get("biases") is not None
        and dim % 256 == 0
        and inter % 128 == 0
        and routed_sorted.dtype == mx.bfloat16
        and inverse.dtype == mx.uint32
    )
    if use_shared_splitk:
        from .moe_expert_tiled import shared_w13_splitk_nax, shared_w2_combine_splitk_nax

        h_s = shared_w13_splitk_nax(
            xq_bf16,
            s.w1.weight, s.w1.scales, s.w1.biases,
            s.w3.weight, s.w3.scales, s.w3.biases,
            swiglu_limit=config.swiglu_limit,
            split_k=4,
        )
        out = shared_w2_combine_splitk_nax(
            h_s,
            s.w2.weight, s.w2.scales, s.w2.biases,
            routed_sorted,
            inverse,
            split_k=2,
        )
        return out, (flat_idx if return_flat_idx else idx_2d), w_2d

    use_shared_reg_nax = (
        fused_shared_nax_enabled()
        and mx.default_device() != mx.cpu
        and 17 <= nb <= 128
        and topk == 6
        and s.w1.mode == "affine"
        and s.w3.mode == "affine"
        and s.w2.mode == "affine"
        and s.w1.bits == 8
        and s.w3.bits == 8
        and s.w2.bits == 8
        and s.w1.group_size == 64
        and s.w3.group_size == 64
        and s.w2.group_size == 64
        and s.w1.get("biases") is not None
        and s.w3.get("biases") is not None
        and s.w2.get("biases") is not None
        and dim % 128 == 0
        and inter % 128 == 0
        and routed_sorted.dtype == mx.bfloat16
        and inverse.dtype in (mx.int32, mx.uint32)
    )
    if use_shared_reg_nax:
        inv_u32 = inverse if inverse.dtype == mx.uint32 else inverse.view(mx.uint32)
        tiled_sh13 = getattr(s, "_omlx_tiled_w13", None)
        tiled_sh2 = getattr(s, "_omlx_tiled_w2", None)
        if tiled_sh13 is not None and tiled_sh2 is not None:
            from .moe_expert_tiled import shared_w13_tiled_nax, shared_w2_combine_tiled_nax

            sw13_pk, sh_inter, sh_dim = tiled_sh13
            sw2_pk, _, _ = tiled_sh2
            h_s = shared_w13_tiled_nax(
                xq_bf16,
                sw13_pk,
                n_out=sh_inter,
                k_in=sh_dim,
                swiglu_limit=config.swiglu_limit,
                ks=2,
            )
            out = shared_w2_combine_tiled_nax(
                h_s,
                sw2_pk,
                routed_sorted,
                inv_u32,
                n_out=sh_dim,
                k_in=sh_inter,
                ks=2,
            )
            return out, (flat_idx if return_flat_idx else idx_2d), w_2d
        from .moe_expert_tiled import shared_w13_swiglu_nax, shared_w2_combine_nax

        h_s = shared_w13_swiglu_nax(
            xq_bf16,
            s.w1.weight, s.w1.scales, s.w1.biases,
            s.w3.weight, s.w3.scales, s.w3.biases,
            swiglu_limit=config.swiglu_limit,
            ks=2,
        )
        out = shared_w2_combine_nax(
            h_s,
            s.w2.weight, s.w2.scales, s.w2.biases,
            routed_sorted,
            inv_u32,
            ks=2,
        )
        return out, (flat_idx if return_flat_idx else idx_2d), w_2d

    fused_w13 = _get_fused_shared_w13(s)
    if fused_w13 is not None:
        w13, sc13, bi13, n_w1 = fused_w13
        gu_s = qmm_pad6(
            xq_bf16,
            w13,
            sc13,
            bi13,
            group_size=s.w1.group_size,
            bits=s.w1.bits,
            mode=s.w1.mode,
        )
        h_s = quantize_paired_swiglu_activation(gu_s, None, mx.bfloat16, config.swiglu_limit)
    else:
        g_s = qmm_pad6(
            xq_bf16,
            s.w1.weight,
            _ephemeral_1d_scales(s.w1),
            s.w1.get("biases"),
            group_size=s.w1.group_size,
            bits=s.w1.bits,
            mode=s.w1.mode,
        )
        u_s = qmm_pad6(
            xq_bf16,
            s.w3.weight,
            _ephemeral_1d_scales(s.w3),
            s.w3.get("biases"),
            group_size=s.w3.group_size,
            bits=s.w3.bits,
            mode=s.w3.mode,
        )
        h_s = quantize_swiglu_activation(g_s, u_s, None, mx.bfloat16, config.swiglu_limit)

    use_shared_w2_nax = (
        fused_shared_nax_enabled()
        and mx.default_device() != mx.cpu
        and 4 <= nb <= 7
        and topk == 6
        and s.w2.mode == "affine"
        and s.w2.bits == 8
        and s.w2.group_size == 64
        and s.w2.get("biases") is not None
        and dim % 128 == 0
        and inter % 128 == 0
        and routed_sorted.dtype == mx.bfloat16
        and inverse.dtype == mx.uint32
    )
    if use_shared_w2_nax:
        from .moe_expert_tiled import shared_w2_combine_nax

        out = shared_w2_combine_nax(
            h_s,
            s.w2.weight, s.w2.scales, s.w2.biases,
            routed_sorted,
            inverse,
            ks=2,
        )
        return out, (flat_idx if return_flat_idx else idx_2d), w_2d

    shared_out = qmm_pad6(
        h_s,
        s.w2.weight,
        _ephemeral_1d_scales(s.w2),
        s.w2.get("biases"),
        group_size=s.w2.group_size,
        bits=s.w2.bits,
        mode=s.w2.mode,
    )

    combined = combine_sorted_experts(routed_sorted, inverse, shared_out[None])
    if combined is not None:
        out = combined[0]
    else:
        routed = routed_sorted[inverse].reshape(nb, topk, dim)
        out = (
            routed.astype(mx.float32).sum(axis=1) + shared_out.astype(mx.float32)
        ).astype(mx.bfloat16)
    return out, (flat_idx if return_flat_idx else idx_2d), w_2d


def fused_decode_moe_nb(moe, x, config, mma=None, *, return_flat_idx=False):
    """NB tokens at once. x: [NB, dim] bf16 (ffn_norm outputs). Returns [NB, dim] bf16; each
    token's result equals fused_decode_moe on that token alone, bit for bit without matrix
    tiles (mma=False) and within fp32 summation rounding with them (default: use_mma(NB)).
    Matrix tiles (MXFP8 or affine shared experts) give a token the same result for any NB."""
    nb = x.shape[0]
    formats = _formats(moe)
    if (
        getattr(moe.experts, "_omlx_tiled_w13", None) is not None
        or _can_use_sorted_gather_qmm(nb, formats, config)
    ):
        return _fused_decode_moe_gather_qmm(moe, x, config, return_flat_idx=return_flat_idx)
    mma = (use_mma(nb) if mma is None else mma) and all(f[0] in ("mxfp8", "affine") for f in formats[3:])
    up_k, down_r, down_s = _kernels_nb(mma, formats)
    dim, inter, ne, topk = config.dim, config.moe_inter_dim, config.n_routed_experts, config.n_activated_experts
    scores, xq = _gate(moe, x, config)
    e, s = moe.experts, moe.shared_experts
    rot_x, rot_h = _oqh_io(formats)
    hq, hqs, idx, w, *hb = up_k(
        inputs=[scores, moe.gate.bias, _const((config.route_scale,)), _const((config.swiglu_limit,)), xq,
                *_parts(e.w1), *_parts(e.w3), *_parts(s.w1), *_parts(s.w3)] + ([e.w1.rotate(x)] if rot_x else []),
        template=[("NE", ne), ("TOPK", topk), ("DIM", dim), ("INTER", inter), ("NB", nb)],
        grid=((nb * topk + 1) * 256, inter // 32, 1), threadgroup=(256, 1, 1),
        output_shapes=[(nb * topk * inter,), (nb * inter,), (nb * topk,), (nb * topk,)]
        + [(nb * topk * inter,)] * rot_h,
        output_dtypes=[mx.float32, mx.float32, mx.int32, mx.float32] + [mx.bfloat16] * rot_h)
    partial = down_r(
        inputs=[hq, idx, *_parts(e.w2)] + [e.w2.rotate(h.reshape(nb * topk, inter)) for h in hb],
        template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
        grid=(nb * topk * 32, dim // 4, 1), threadgroup=(topk * 32, 1, 1),
        output_shapes=[(nb * dim,)], output_dtypes=[mx.float32])[0]
    out = down_s(
        inputs=[hqs, partial, *_parts(s.w2)],
        template=[("DIM", dim), ("INTER", inter), ("NB", nb)],
        grid=(dim // 8 * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(nb * dim,)], output_dtypes=[mx.bfloat16])[0]
    return out.reshape(nb, dim), (idx if return_flat_idx else idx.reshape(nb, topk)), w.reshape(nb, topk)


@cache
def _const(values):
    """Materialized scalar constant (cached; no per-step array construction)."""
    a = mx.array(list(values), mx.float32)
    mx.eval(a)
    return a


@cache
def _kernels(formats):
    header = format_macros(zip(_ROLES, formats)) + _HEADER
    tag = format_tag(formats)
    rot_x, rot_h = _oqh_io(formats)
    up = mx.fast.metal_kernel(
        name=f"v41_decode_moe_up_{tag}",
        input_names=["scores", "bias", "route_scale", "limit", "xq", "w1", "s1p", "b1p", "w3", "s3p", "b3p",
                     "sw1", "ss1", "sb1", "sw3", "ss3", "sb3"] + ["xr"] * rot_x,
        output_names=["hq", "out_idx", "out_w"] + ["hb"] * rot_h, source=_UP, header=header)
    down = mx.fast.metal_kernel(
        name=f"v41_decode_moe_down_{tag}",
        input_names=["hq", "idx", "w2", "s2p", "b2p", "sw2", "ss2", "sb2"] + ["hr"] * rot_h,
        output_names=["out"], source=_DOWN, header=header)
    return up, down


def supported(moe, x, config):
    # Offloaded experts (OffloadedExpert) hold resident slots, not w1 / w2 / w3.
    formats = _formats(moe)
    return (
        x.size == config.dim
        and x.dtype == mx.bfloat16
        and getattr(config, "score_func", "sqrtsoftplus") == "sqrtsoftplus"
        and all(f is not None for f in formats)
        and formats[3] != MXFP4 and formats[4] != MXFP4 and formats[5] != MXFP4
        # w1 and w3 read one input; shared experts are never oQh.
        and (formats[0][0] == "oqh") == (formats[1][0] == "oqh")
        and all(f[0] != "oqh" for f in formats[3:])
        and config.n_activated_experts <= 31
        and config.dim % 256 == 0
        # The shared down projection splits its groups over two simdgroups.
        and config.moe_inter_dim % (2 * formats[5][2]) == 0
    )


def fused_decode_moe(moe, x, config):
    """x: [1, 1, dim] bf16 (ffn_norm output). Returns ([1, 1, dim] bf16, idx, weights)."""
    if getattr(moe.experts, "_omlx_tiled_w13", None) is not None:
        out, idx, w = _fused_decode_moe_gather_qmm(moe, x.reshape(1, -1), config)
        return out.reshape(x.shape), idx.reshape(config.n_activated_experts), w.reshape(config.n_activated_experts)
    formats = _formats(moe)
    up_k, down_k = _kernels(formats)
    dim, inter, ne, topk = config.dim, config.moe_inter_dim, config.n_routed_experts, config.n_activated_experts
    scores, xq = _gate(moe, x.reshape(1, -1), config)
    e, s = moe.experts, moe.shared_experts
    rot_x, rot_h = _oqh_io(formats)
    hq, idx, w, *hb = up_k(
        inputs=[scores, moe.gate.bias, _const((config.route_scale,)),
                _const((config.swiglu_limit,)), xq,
                *_parts(e.w1), *_parts(e.w3), *_parts(s.w1), *_parts(s.w3)]
        + ([e.w1.rotate(x.reshape(1, -1))] if rot_x else []),
        template=[("NE", ne), ("TOPK", topk), ("DIM", dim), ("INTER", inter)],
        grid=(inter // 32 * 256, topk + 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[((topk + 1) * inter,), (topk,), (topk,)] + [(topk * inter,)] * rot_h,
        output_dtypes=[mx.float32, mx.int32, mx.float32] + [mx.bfloat16] * rot_h)
    out = down_k(
        inputs=[hq, idx, *_parts(e.w2), *_parts(s.w2)] + [e.w2.rotate(h.reshape(topk, inter)) for h in hb],
        template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
        grid=(dim // 4 * (topk + 1) * 32, 1, 1), threadgroup=((topk + 1) * 32, 1, 1),
        output_shapes=[(dim,)], output_dtypes=[mx.bfloat16])[0]
    return out.reshape(x.shape), idx, w
