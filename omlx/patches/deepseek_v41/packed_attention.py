# SPDX-License-Identifier: Apache-2.0
"""Packed attention with live-proven W0-P2v3 Adaptive Flash-CSA2 + SWA-128 & 0-ULP Epilogue.

Pillar 6 (v3 binding architecture):
  - Adaptive Two-Branch Dispatch (BQ=1 Pooled-512, ZERO BQ=4 union, ROPE_Q = 0):
      1. P <= 256K & L0..L1 SWA-128 (V3_SHORT / V3_SHORT+Epi):
         32H/TG, 256 thr, BK=128, 10.03 KiB SRAM (>= 3 TGs/core), 15 barriers/TG,
         ratio == 0 guard, native float c_fp4_tbl[16] + bit-shift c_fp8 -> bfloat16_t.
      2. P > 256K (512K..1M+, V3_64H_PACKED / V3_64H_PACKED+Epi):
         64H/TG, 512 thr, BK=64, 10.52 KiB SRAM, QK_K=32, ZERO _unpack_kernel(),
         explicit end-of-PV threadgroup_barrier preventing AGX TG-hoisting races.
  - Proven 0-ULP Compact Fused Epilogue (emit_epilogue_qtr):
      Register-only simd_shuffle_xor(1u)/(8u) + sign() + inverse-RoPE (448..511)
      + o_groups=8 + group-32 MXFP8 act_quant directly to [1, L, 8, 4096].
  - Official bfloat16_t(p) in PV, exact FP32 attn_sink, strict float accumulators (#4603),
    64-bit ulong SDPA indexing (#5165).
"""

from functools import cache

import mlx.core as mx

from ..deepseek_v4.sparse_attention_nax import MIN_ROWS as NAX_MIN_ROWS
from ..deepseek_v4.sparse_attention_nax import nax_sparse_attention_available

# Canonical Pillar 6 v3 constants (matching v41_metal41_abi.h & csa2_w0p2v3_dispatch.h)
P6_LONG_CONTEXT_THRESHOLD = 262144  # P <= 256K -> V3_SHORT; P > 256K -> V3_64H_PACKED
P6_O_GROUPS = 8
P6_STANDARD_FLOPS_PER_TOK = 3.221225e9

_READ = r"""
#include <metal_stdlib>
using namespace metal;
inline float rounded_fp4(uchar code) {
    const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (code & 8 ? -1.0f : 1.0f) * table[code & 7];
}
inline float rounded_fp8(uchar code) {
    const uint a = code & 127, exponent = a >> 3, mantissa = a & 7;
    const float value = exponent == 0 ? float(mantissa) * 0x1p-9f
        : as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
    return code & 128 ? -value : value;
}
template <typename W, typename P>
inline float read_kv(W window, P pooled,
                     int row, int d, int dim, bool compressed, float pooled_scale, int window_exp, bool reuse) {
    if (compressed) {
        const size_t base = size_t(row) * (dim / 2 + dim / 16);
        const uchar code = (pooled[base + d / 2] >> ((d % 2) * 4)) & 15;
        return rounded_fp4(code) * (reuse ? pooled_scale : rounded_fp8(pooled[base + dim / 2 + d / 16]));
    }
    const size_t base = size_t(row) * (dim + dim / 32);
    return ldexp(rounded_fp8(window[base + d]), reuse ? window_exp : int(window[base + dim + d / 32]) - 127);
}
"""

_FUSED = r"""
    const uint lane = thread_index_in_simdgroup, block = simdgroup_index_in_threadgroup;
    const uint head = threadgroup_position_in_grid.x, query = threadgroup_position_in_grid.y;
    const int H = meta[0], W = meta[1], C = meta[2], NW = meta[3], NC = meta[4];
    threadgroup float scores[NB * CHUNK], maxima[NB], probabilities[NB * CHUNK];
    float qv[D / 32];
    for (int v = 0; v < D / 32; ++v) qv[v] = float(q[(query * H + head) * D + lane * (D / 32) + v]);
    float maximum = -1e30f;
    for (int j = 0; j < CHUNK; ++j) {
        const int slot = int(block) * CHUNK + j;
        const bool compressed = slot >= W;
        const int row = slot >= W + C ? -1 : compressed ? ci[query * C + slot - W] : wi[query * W + slot];
        float score = -INFINITY;
        if (row >= 0 && row < (compressed ? NC : NW)) {
            constexpr bool REUSE = D == 32 || D == 64 || D == 128 || D == 256 || D == 512;
            const int first = lane * (D / 32);
            const size_t row_base = size_t(row) * (compressed ? (D / 2 + D / 16) : (D + D / 32));
            const float pooled_scale = REUSE && compressed ? rounded_fp8(pooled[row_base + D / 2 + first / 16]) : 0.0f;
            const int window_exp = REUSE && !compressed ? int(window[row_base + D + first / 32]) - 127 : 0;
            float dot = 0.0f;
            for (int v = 0; v < D / 32; ++v) dot = fma(qv[v], read_kv(window, pooled, row, first + v, D, compressed, pooled_scale, window_exp, REUSE), dot);
            score = simd_sum(dot) * scalep[0];
        }
        maximum = max(maximum, score);
        if (lane == 0) scores[block * CHUNK + j] = score;
    }
    if (lane == 0) maxima[block] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = -1e30f;
    for (uint b = lane; b <= min(block | uint(64 / CHUNK - 1), uint(NB - 1)); b += 32) maximum = max(maximum, maxima[b]);
    maximum = simd_max(maximum);
    float denominator = 0.0f;
    for (uint j = lane; j < CHUNK; j += 32) {
        const float p = exp(scores[block * CHUNK + j] - maximum);
        denominator += p;
        probabilities[block * CHUNK + j] = float(bfloat16_t(p));
    }
    denominator = simd_sum(denominator);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float acc[D / 32];
    for (int v = 0; v < D / 32; ++v) acc[v] = 0.0f;
    for (int j = 0; j < CHUNK; ++j) {
        const int slot = int(block) * CHUNK + j;
        const bool compressed = slot >= W;
        const int row = slot >= W + C ? -1 : compressed ? ci[query * C + slot - W] : wi[query * W + slot];
        if (row < 0 || row >= (compressed ? NC : NW)) continue;
        constexpr bool REUSE = D == 32 || D == 64 || D == 128 || D == 256 || D == 512;
        const int first = lane * (D / 32);
        const size_t row_base = size_t(row) * (compressed ? (D / 2 + D / 16) : (D + D / 32));
        const float pooled_scale = REUSE && compressed ? rounded_fp8(pooled[row_base + D / 2 + first / 16]) : 0.0f;
        const int window_exp = REUSE && !compressed ? int(window[row_base + D + first / 32]) - 127 : 0;
        const float p = probabilities[block * CHUNK + j];
        for (int v = 0; v < D / 32; ++v) acc[v] = fma(p, read_kv(window, pooled, row, first + v, D, compressed, pooled_scale, window_exp, REUSE), acc[v]);
    }
    const size_t out_base = ((size_t(query) * H + head) * NB + block) * (D + 2);
    for (int v = 0; v < D / 32; ++v) partial[out_base + lane * (D / 32) + v] = acc[v];
    if (lane == 0) { partial[out_base + D] = maximum; partial[out_base + D + 1] = denominator; }
"""

_SCORES = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint head = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint query = threadgroup_position_in_grid.y, block = threadgroup_position_in_grid.z;
    const int H = meta[0], W = meta[1], C = meta[2], NW = meta[3], NC = meta[4], NB = meta[5];
    if (head >= H) return;
    float qv[D / 32];
    for (int v = 0; v < D / 32; ++v)
        qv[v] = float(q[(query * H + head) * D + lane * (D / 32) + v]);
    float maximum = -1e30f;
    const size_t base = (size_t(query) * H + head) * NB + block;
    for (int j = 0; j < 16; ++j) {
        const int slot = int(block) * 16 + j;
        const bool compressed = slot >= W;
        const int row = slot >= W + C ? -1 : compressed
            ? ci[query * C + slot - W] : wi[query * W + slot];
        float score = -INFINITY;
        if (row >= 0 && row < (compressed ? NC : NW)) {

            constexpr bool REUSE = D == 32 || D == 64 || D == 128 || D == 256 || D == 512;
            const int first = lane * (D / 32);
            const size_t row_base = size_t(row) * (compressed ? (D / 2 + D / 16) : (D + D / 32));
            const float pooled_scale = REUSE && compressed ? rounded_fp8(pooled[row_base + D / 2 + first / 16]) : 0.0f;
            const int window_exp = REUSE && !compressed ? int(window[row_base + D + first / 32]) - 127 : 0;
            float dot = 0.0f;
            for (int v = 0; v < D / 32; ++v) {
                const int d = lane * (D / 32) + v;
                const float value = read_kv(window, pooled, row, d, D, compressed, pooled_scale, window_exp, REUSE);
                dot = fma(qv[v], value, dot);
            }
            score = simd_sum(dot) * scalep[0];
        }
        maximum = max(maximum, score);
        if (lane == 0) scores[base * 16 + j] = score;
    }
    if (lane == 0) maxima[base] = maximum;
"""

_VALUES = r"""
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint head = threadgroup_position_in_grid.x * 4 + sg;
    const uint query = threadgroup_position_in_grid.y, block = threadgroup_position_in_grid.z;
    const int H = meta[0], W = meta[1], C = meta[2], NW = meta[3], NC = meta[4], NB = meta[5];
    if (head >= H) return;
    const size_t base = (size_t(query) * H + head) * NB;
    float maximum = -1e30f;
    // Four 16-key subparts share the maximum through their official 64-key tile.
    for (uint b = lane; b <= min(block | 3u, uint(NB - 1)); b += 32) maximum = max(maximum, maxima[base + b]);
    maximum = simd_max(maximum);
    threadgroup float probabilities[4 * 16];
    float denominator = 0.0f;
    for (uint j = lane; j < 16; j += 32) {
        const float p = exp(scores[(base + block) * 16 + j] - maximum);
        denominator += p;
        probabilities[sg * 16 + j] = float(bfloat16_t(p));
    }
    denominator = simd_sum(denominator);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float acc[D / 32];
    for (int v = 0; v < D / 32; ++v) acc[v] = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const int slot = int(block) * 16 + j;
        const bool compressed = slot >= W;
        const int row = slot >= W + C ? -1 : compressed
            ? ci[query * C + slot - W] : wi[query * W + slot];
        if (row < 0 || row >= (compressed ? NC : NW)) continue;

            constexpr bool REUSE = D == 32 || D == 64 || D == 128 || D == 256 || D == 512;
            const int first = lane * (D / 32);
            const size_t row_base = size_t(row) * (compressed ? (D / 2 + D / 16) : (D + D / 32));
            const float pooled_scale = REUSE && compressed ? rounded_fp8(pooled[row_base + D / 2 + first / 16]) : 0.0f;
            const int window_exp = REUSE && !compressed ? int(window[row_base + D + first / 32]) - 127 : 0;
        const float p = probabilities[sg * 16 + j];
        for (int v = 0; v < D / 32; ++v) {
            const int d = lane * (D / 32) + v;
            acc[v] = fma(p, read_kv(window, pooled, row, d, D, compressed, pooled_scale, window_exp, REUSE), acc[v]);
        }
    }
    const size_t out = (base + block) * (D + 2);
    for (int v = 0; v < D / 32; ++v) partial[out + lane * (D / 32) + v] = acc[v];
    if (lane == 0) {
        partial[out + D] = maximum;
        partial[out + D + 1] = denominator;
    }
"""

_MERGE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint part = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint head = part / (D / 32), d = (part % (D / 32)) * 32 + lane;
    const uint query = threadgroup_position_in_grid.y;
    const int H = meta[0], NB = meta[1];
    if (head >= H) return;
    const size_t base = (size_t(query) * H + head) * NB * (D + 2);
    float maximum = -1e30f, denominator = 0.0f, acc = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const size_t pos = base + b * (D + 2);
        const float next_maximum = partial[pos + D];
        const float correction = (b % (64 / CHUNK) == 0) ? exp(maximum - next_maximum) : 1.0f;
        denominator = denominator * correction + partial[pos + D + 1];
        acc = acc * correction + partial[pos + d];
        maximum = next_maximum;
    }
    denominator += exp(float(sink[head]) - maximum);
    out[(query * H + head) * D + d] = T(acc / denominator);
"""

# ======================================================================================
# PILLAR 6 (v3): LIVE-PROVEN W0-P2v3 ADAPTIVE FLASH-CSA2 + SWA-128 + 0-ULP EPILOGUE
# ======================================================================================
_W0P2V3_HEADER = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float c_fp4_tbl[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float c_e8m0(uchar s) {
    return (s == 0u) ? 0.0f : as_type<float>(uint(s) << 23);
}

inline float c_fp8(uchar code) {
    const uint a = code & 127u, ex = a >> 3, mn = a & 7u;
    const float v = (ex == 0u)
        ? float(mn) * 0x1p-9f
        : as_type<float>(((ex + 120u) << 23) | (mn << 20));
    return (code & 128u) ? -v : v;
}

inline vec<bfloat16_t, 4> c_fp4x4_bf(ushort p2, float sc) {
    return vec<bfloat16_t, 4>(
        bfloat16_t(c_fp4_tbl[ p2        & 15u] * sc),
        bfloat16_t(c_fp4_tbl[(p2 >>  4) & 15u] * sc),
        bfloat16_t(c_fp4_tbl[(p2 >>  8) & 15u] * sc),
        bfloat16_t(c_fp4_tbl[ p2 >> 12       ] * sc)
    );
}

inline vec<bfloat16_t, 4> c_fp8x4_bf(uchar4 c4, float sc) {
    return vec<bfloat16_t, 4>(
        bfloat16_t(c_fp8(c4.x) * sc),
        bfloat16_t(c_fp8(c4.y) * sc),
        bfloat16_t(c_fp8(c4.z) * sc),
        bfloat16_t(c_fp8(c4.w) * sc)
    );
}

inline float c_round_fp8(float val, float sc) {
    const float x = clamp(val / sc, -448.0f, 448.0f);
    const float ax = abs(x);
    float q;
    if (ax < 0x1p-6f) {
        q = rint(ax * 512.0f) * 0x1p-9f;
    } else {
        const uint u = as_type<uint>(ax);
        const uint mant = (u >> 20) & 7u;
        const uint rem = u & 0xFFFFFu;
        const uint inc = (rem > 0x80000u || (rem == 0x80000u && (mant & 1u) != 0u)) ? 1u : 0u;
        q = as_type<float>((u & 0xFFF00000u) + (inc << 20));
    }
    return (sign(x) * min(q, 448.0f)) * sc;
}

inline void emit_epilogue_qtr(
    int qi, int head0, int H, short fm, short fn, int d_qtr,
    float inv0, float inv1,
    const thread float* o_vals,
    const device float* cos_r, const device float* sin_r,
    device bfloat16_t* out
) {
    const bool is_rope = (d_qtr >= 448);
    const float invs[2] = {inv0, inv1};
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float inv = invs[i];
        float v[2][4];
        float amax = 0.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) v[tn][j] = float(bfloat16_t(o_vals[tn * 8 + i * 4 + j] * inv));
            if (is_rope) {
                for (short j = 0; j < 4; j += 2) {
                    const int pair_idx = (d_qtr + int(tn) * 16 + int(fn) + int(j) - 448) >> 1;
                    const float cs = cos_r[pair_idx], sn = -sin_r[pair_idx];
                    const float a = v[tn][j], b = v[tn][j + 1];
                    v[tn][j]     = float(bfloat16_t(a * cs - b * sn));
                    v[tn][j + 1] = float(bfloat16_t(a * sn + b * cs));
                }
            }
            for (short j = 0; j < 4; ++j) amax = max(amax, abs(v[tn][j]));
        }
        amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        amax = clamp(amax, 1e-4f, 3.38953139e38f);
        const uint pb_u = as_type<uint>(amax * (1.0f / 448.0f));
        const int ex = clamp(int((pb_u >> 23) & 255u) - 127 + int((pb_u & 0x7FFFFFu) != 0u), -126, 127);
        const float sc_q = as_type<float>(uint(ex + 127) << 23);
        device bfloat16_t* orow = out + (ulong(qi) * ulong(H) + ulong(head)) * 512ul + ulong(d_qtr + int(fn));
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) orow[ulong(tn) * 16ul + ulong(j)] = bfloat16_t(c_round_fp8(v[tn][j], sc_q));
    }
}
"""

# One thread per decoded value: window rows (512 FP8 + 16 exponent bytes) then
# pooled rows (256 FP4 bytes + 32 FP8 scales), using 64-bit ulong indexing (#5165).
_UNPACK = r"""
    const ulong i = ulong(thread_position_in_grid.x);
    const ulong local_n = ulong(meta[0]) * 512ul;
    const ulong pooled_n = ulong(meta[1]) * 512ul;
    if (i < local_n) {
        const ulong row = i / 512ul;
        const uint d = uint(i % 512ul);
        const ulong base = row * 528ul;
        const float sc = c_e8m0(window[base + 512ul + ulong(d >> 5)]);
        local_out[i] = bfloat16_t(c_fp8(window[base + ulong(d)]) * sc);
    } else if (i < local_n + pooled_n) {
        const ulong j = i - local_n;
        const ulong row = j / 512ul;
        const uint d = uint(j % 512ul);
        const ulong base = row * 288ul;
        const uchar code = (pooled[base + ulong(d >> 1)] >> ((d & 1u) * 4u)) & 15u;
        pooled_out[j] = bfloat16_t(c_fp4_tbl[code] * c_fp8(pooled[base + 256ul + ulong(d >> 4)]));
    }
"""

# Branch A (P <= 256K & L0..L1 SWA-128): V3_SHORT (32H/TG, 256 thr, BK=128, 10.03 KiB SRAM, 15 barriers/TG)
_V3_SHORT_SRC = r"""
    constexpr int D = 512;
    constexpr int BK = 128;
    const int offset = params[0];
    const int W = params[1];
    const int ratio = params[2];
    const int NP = params[3];
    const int NS = params[4];
    const int L = params[5];
    const int K = params[6];
    const int H = params[7];
    const int rope_off = params[8];
    const int SLOTS = W + ((ratio == 0 || NP == 0 || K == 0) ? 0 : K);
    const float scale = scalep[0];

    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int head0 = hh * 32 + hg * 16;

    const int p_abs = offset + qi;
    const int base = offset + L - NS;
    const int j0 = max(base, p_abs - W + 1) - base;
    const int n_local = p_abs - base - j0 + 1;
    const int pvis = (ratio == 0 || NP == 0) ? 0 : min((p_abs + 1) / ratio, NP);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    // TOTAL TG SRAM = 10,272 B = 10.03125 KiB (>= 3 TGs/core on 32 KiB SRAM)
    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    threadgroup bfloat16_t p_hi[2][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const device bfloat16_t* qr0 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn);
    const device bfloat16_t* qr1 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm) + 8)) * ulong(D) + ulong(fn);

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) row = (slot < n_local) ? (j0 + slot) : -1;
            else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * ulong(K) + ulong(slot - W)];
                row = (idx < uint(pvis)) ? int(idx) : -1;
            }
            sel[b][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0u) live[b][sg] = any_live ? 1 : 0;
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);
            if (t + 1 < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_slots) {
            const device bfloat16_t* kr[2][2];
            for (short tn = 0; tn < 2; ++tn)
                for (short i = 0; i < 2; ++i) {
                    const int k = j4 * 32 + int(tn) * 16 + int(fm) + int(i) * 8;
                    const int row = max(sel[buf][k], 0);
                    kr[tn][i] = ((t * BK + k < W) ? kv_bf : pooled_bf) + ulong(row) * ulong(D) + ulong(fn);
                }
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) { qa[j] = qr0[kk + j]; qa[4 + j] = qr1[kk + j]; }
                for (short tn = 0; tn < 2; ++tn)
                    for (short i = 0; i < 2; ++i)
                        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
                qk_op.run(qa, kb, sc);
            }
        }
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) ok[tn][j] = (sel[buf][j4 * 32 + int(tn) * 16 + int(fn) + int(j)] >= 0);

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j) m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], m * scale);
            factor[i] = (m_run[i] == -INFINITY) ? 0.0f : exp(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<bfloat16_t, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j] ? exp(float(sc[tn * 8 + i * 4 + j]) * scale - mnew[i]) : 0.0f;
                    h[i * 4 + j] = bfloat16_t(e);
                    rs[i] += e;
                }
            *(threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][j4 * 2 + int(tn)][lane * 8u]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            l_run[i] = l_run[i] * factor[i] + (((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r]);
        }
        const int n_ks = (tile_slots + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<bfloat16_t, 8> h = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            const int k0 = int(ks) * 16 + int(fm), k1 = int(ks) * 16 + int(fm) + 8;
            const device bfloat16_t* v0 = ((t * BK + k0 < W) ? kv_bf : pooled_bf) + ulong(max(sel[buf][k0], 0)) * ulong(D) + ulong(j4 * 128 + int(fn));
            const device bfloat16_t* v1 = ((t * BK + k1 < W) ? kv_bf : pooled_bf) + ulong(max(sel[buf][k1], 0)) * ulong(D) + ulong(j4 * 128 + int(fn));
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn)
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j]     = v0[np * 32 + tn * 16 + j];
                        pb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
                    }
                if (np == 0) pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else pv_op.run(pa, pb, o3);
            }
        }
        if (t + 1 < n_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float invs[2];
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float denom = l_run[i] + exp(sinks[head] - m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }
    if (!FUSE_EPI) {
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat16_t* orow = out + (ulong(head) * ulong(L) + ulong(qi)) * ulong(D) + ulong(j4 * 128 + int(fn));
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    orow[0  + tn * 16 + j] = bfloat16_t(o0[e] * inv);
                    orow[32 + tn * 16 + j] = bfloat16_t(o1[e] * inv);
                    orow[64 + tn * 16 + j] = bfloat16_t(o2[e] * inv);
                    orow[96 + tn * 16 + j] = bfloat16_t(o3[e] * inv);
                }
        }
    } else {
        const device float* cos_r = rope_cos + ulong(rope_off + qi) * 32ul;
        const device float* sin_r = rope_sin + ulong(rope_off + qi) * 32ul;
        float buf_o[16];
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 0,  invs[0], invs[1], buf_o, cos_r, sin_r, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 32, invs[0], invs[1], buf_o, cos_r, sin_r, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o2[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 64, invs[0], invs[1], buf_o, cos_r, sin_r, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o3[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 96, invs[0], invs[1], buf_o, cos_r, sin_r, out);
    }
"""

# Branch B (P > 256K, 512K..1M+): V3_64H_PACKED (64H/TG, 512 thr, BK=64, 10.52 KiB SRAM, QK_K=32, ZERO _unpack_kernel!)
_V3_64H_PACKED_SRC = r"""
    constexpr int D = 512;
    constexpr int BK = 64;
    const int offset = params[0];
    const int W = params[1];
    const int ratio = params[2];
    const int NP = params[3];
    const int NS = params[4];
    const int L = params[5];
    const int K = params[6];
    const int H = params[7];
    const int rope_off = params[8];
    const int SLOTS = W + ((ratio == 0 || NP == 0 || K == 0) ? 0 : K);
    const float scale = scalep[0];

    const int qi = int(threadgroup_position_in_grid.x);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32u + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int head0 = hg * 16;

    const int p_abs = offset + qi;
    const int base = offset + L - NS;
    const int j0 = max(base, p_abs - W + 1) - base;
    const int n_local = p_abs - base - j0 + 1;
    const int pvis = (ratio == 0 || NP == 0) ? 0 : min((p_abs + 1) / ratio, NP);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    const bool row_writer = (lane & 9u) == 0u;

    // TOTAL TG SRAM = 10,768 B = 10.515625 KiB
    threadgroup int sel[2][BK];
    threadgroup int live[2][2];
    threadgroup float red_max[4][4][16];
    threadgroup float red_sum[4][4][16];
    threadgroup bfloat16_t p_hi[4][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const device bfloat16_t* qr0 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn);
    const device bfloat16_t* qr1 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm) + 8)) * ulong(D) + ulong(fn);

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) row = (slot < n_local) ? (j0 + slot) : -1;
            else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * ulong(K) + ulong(slot - W)];
                row = (idx < uint(pvis)) ? int(idx) : -1;
            }
            sel[b][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0u) live[b][sg] = any_live ? 1 : 0;
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        const bool tile_all_win = ((t + 1) * BK <= W);
        const bool tile_all_pool = (t * BK >= W);
        if ((live[buf][0] | live[buf][1]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);
            if (t + 1 < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 8; ++e) sc[e] = 0.0f;

        if (j4 * 16 < tile_slots) {
            const int s0 = j4 * 16 + int(fm);
            const int s1 = s0 + 8;
            const int r0 = max(sel[buf][s0], 0);
            const int r1 = max(sel[buf][s1], 0);
            if (W_ALIGNED_64 ? (t * BK < W) : tile_all_win) {
                const device uchar* kp0 = window + ulong(r0) * 528ul;
                const device uchar* kp1 = window + ulong(r1) * 528ul;
                _Pragma("clang loop unroll_count(2)")
                for (short kk = 0; kk < D; kk += 32) {
                    const float sc0 = c_e8m0(kp0[512 + (kk >> 5)]);
                    const float sc1 = c_e8m0(kp1[512 + (kk >> 5)]);
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        for (short j = 0; j < 4; ++j) { qa[kh * 8 + j] = qr0[kd + j]; qa[kh * 8 + 4 + j] = qr1[kd + j]; }
                        const vec<bfloat16_t, 4> v0 = c_fp8x4_bf(*(const device uchar4*)(kp0 + kd + int(fn)), sc0);
                        const vec<bfloat16_t, 4> v1 = c_fp8x4_bf(*(const device uchar4*)(kp1 + kd + int(fn)), sc1);
                        kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                        kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            } else if (W_ALIGNED_64 || tile_all_pool) {
                const device uchar* kp0 = pooled + ulong(r0) * 288ul;
                const device uchar* kp1 = pooled + ulong(r1) * 288ul;
                _Pragma("clang loop unroll_count(2)")
                for (short kk = 0; kk < D; kk += 32) {
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        for (short j = 0; j < 4; ++j) { qa[kh * 8 + j] = qr0[kd + j]; qa[kh * 8 + 4 + j] = qr1[kd + j]; }
                        const short pg = kd >> 4;
                        const short pb_off = (kd + fn) >> 1;
                        const vec<bfloat16_t, 4> v0 = c_fp4x4_bf(*(const device ushort*)(kp0 + pb_off), c_fp8(kp0[256 + pg]));
                        const vec<bfloat16_t, 4> v1 = c_fp4x4_bf(*(const device ushort*)(kp1 + pb_off), c_fp8(kp1[256 + pg]));
                        kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                        kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            } else {
                const bool w0 = (t * BK + s0 < W);
                const bool w1 = (t * BK + s1 < W);
                const device uchar* kp0 = w0 ? (window + ulong(r0) * 528ul) : (pooled + ulong(r0) * 288ul);
                const device uchar* kp1 = w1 ? (window + ulong(r1) * 528ul) : (pooled + ulong(r1) * 288ul);
                for (short kk = 0; kk < D; kk += 32) {
                    const float wsc0 = w0 ? c_e8m0(kp0[512 + (kk >> 5)]) : 0.0f;
                    const float wsc1 = w1 ? c_e8m0(kp1[512 + (kk >> 5)]) : 0.0f;
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        for (short j = 0; j < 4; ++j) { qa[kh * 8 + j] = qr0[kd + j]; qa[kh * 8 + 4 + j] = qr1[kd + j]; }
                        const short pg = kd >> 4;
                        const short pb_off = (kd + fn) >> 1;
                        const vec<bfloat16_t, 4> v0 = w0
                            ? c_fp8x4_bf(*(const device uchar4*)(kp0 + kd + int(fn)), wsc0)
                            : c_fp4x4_bf(*(const device ushort*)(kp0 + pb_off), c_fp8(kp0[256 + pg]));
                        const vec<bfloat16_t, 4> v1 = w1
                            ? c_fp8x4_bf(*(const device uchar4*)(kp1 + kd + int(fn)), wsc1)
                            : c_fp4x4_bf(*(const device ushort*)(kp1 + pb_off), c_fp8(kp1[256 + pg]));
                        kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                        kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            }
        }

        bool ok[4];
        for (short j = 0; j < 4; ++j) ok[j] = (sel[buf][j4 * 16 + int(fn) + int(j)] >= 0);

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short j = 0; j < 4; ++j) m = ok[j] ? max(m, float(sc[i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], m * scale);
            factor[i] = (m_run[i] == -INFINITY) ? 0.0f : exp(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        vec<bfloat16_t, 8> h;
        for (short i = 0; i < 2; ++i)
            for (short j = 0; j < 4; ++j) {
                const float e = ok[j] ? exp(float(sc[i * 4 + j]) * scale - mnew[i]) : 0.0f;
                h[i * 4 + j] = bfloat16_t(e);
                rs[i] += e;
            }
        *(threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][j4][lane * 8u]) = h;
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            l_run[i] = l_run[i] * factor[i] + (((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r]);
        }

        const int n_ks = (tile_slots + 15) / 16;
        const int d_j4 = j4 * 128;
        if (W_ALIGNED_64 ? (t * BK < W) : tile_all_win) {
            for (short ks = 0; ks < n_ks; ++ks) {
                const vec<bfloat16_t, 8> hp = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
                for (short e = 0; e < 8; ++e) pa[e] = hp[e];
                const device uchar* v0 = window + ulong(max(sel[buf][int(ks) * 16 + int(fm)], 0)) * 528ul;
                const device uchar* v1 = window + ulong(max(sel[buf][int(ks) * 16 + int(fm) + 8], 0)) * 528ul;
                for (short np = 0; np < 4; ++np) {
                    const int db = d_j4 + int(np) * 32;
                    const float sc0 = c_e8m0(v0[512 + (db >> 5)]);
                    const float sc1 = c_e8m0(v1[512 + (db >> 5)]);
                    for (short tn = 0; tn < 2; ++tn) {
                        const int da = db + int(tn) * 16 + int(fn);
                        const vec<bfloat16_t, 4> a0 = c_fp8x4_bf(*(const device uchar4*)(v0 + da), sc0);
                        const vec<bfloat16_t, 4> a1 = c_fp8x4_bf(*(const device uchar4*)(v1 + da), sc1);
                        pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                        pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                    }
                    if (np == 0) pv_op.run(pa, pb, o0);
                    else if (np == 1) pv_op.run(pa, pb, o1);
                    else if (np == 2) pv_op.run(pa, pb, o2);
                    else pv_op.run(pa, pb, o3);
                }
            }
        } else if (W_ALIGNED_64 || tile_all_pool) {
            for (short ks = 0; ks < n_ks; ++ks) {
                const vec<bfloat16_t, 8> hp = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
                for (short e = 0; e < 8; ++e) pa[e] = hp[e];
                const device uchar* v0 = pooled + ulong(max(sel[buf][int(ks) * 16 + int(fm)], 0)) * 288ul;
                const device uchar* v1 = pooled + ulong(max(sel[buf][int(ks) * 16 + int(fm) + 8], 0)) * 288ul;
                for (short np = 0; np < 4; ++np) {
                    const int db = d_j4 + int(np) * 32;
                    for (short tn = 0; tn < 2; ++tn) {
                        const int da = db + int(tn) * 16 + int(fn);
                        const int pg = da >> 4;
                        const int pb_off = da >> 1;
                        const vec<bfloat16_t, 4> a0 = c_fp4x4_bf(*(const device ushort*)(v0 + pb_off), c_fp8(v0[256 + pg]));
                        const vec<bfloat16_t, 4> a1 = c_fp4x4_bf(*(const device ushort*)(v1 + pb_off), c_fp8(v1[256 + pg]));
                        pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                        pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                    }
                    if (np == 0) pv_op.run(pa, pb, o0);
                    else if (np == 1) pv_op.run(pa, pb, o1);
                    else if (np == 2) pv_op.run(pa, pb, o2);
                    else pv_op.run(pa, pb, o3);
                }
            }
        } else {
            for (short ks = 0; ks < n_ks; ++ks) {
                const vec<bfloat16_t, 8> hp = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
                for (short e = 0; e < 8; ++e) pa[e] = hp[e];
                const int s0 = int(ks) * 16 + int(fm);
                const int s1 = s0 + 8;
                const bool w0 = (t * BK + s0 < W);
                const bool w1 = (t * BK + s1 < W);
                const device uchar* v0 = w0 ? (window + ulong(max(sel[buf][s0], 0)) * 528ul)
                                            : (pooled + ulong(max(sel[buf][s0], 0)) * 288ul);
                const device uchar* v1 = w1 ? (window + ulong(max(sel[buf][s1], 0)) * 528ul)
                                            : (pooled + ulong(max(sel[buf][s1], 0)) * 288ul);
                for (short np = 0; np < 4; ++np) {
                    const int db = d_j4 + int(np) * 32;
                    const float wsc0 = w0 ? c_e8m0(v0[512 + (db >> 5)]) : 0.0f;
                    const float wsc1 = w1 ? c_e8m0(v1[512 + (db >> 5)]) : 0.0f;
                    for (short tn = 0; tn < 2; ++tn) {
                        const int da = db + int(tn) * 16 + int(fn);
                        const int pg = da >> 4;
                        const int pb_off = da >> 1;
                        const vec<bfloat16_t, 4> a0 = w0
                            ? c_fp8x4_bf(*(const device uchar4*)(v0 + da), wsc0)
                            : c_fp4x4_bf(*(const device ushort*)(v0 + pb_off), c_fp8(v0[256 + pg]));
                        const vec<bfloat16_t, 4> a1 = w1
                            ? c_fp8x4_bf(*(const device uchar4*)(v1 + da), wsc1)
                            : c_fp4x4_bf(*(const device ushort*)(v1 + pb_off), c_fp8(v1[256 + pg]));
                        pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                        pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                    }
                    if (np == 0) pv_op.run(pa, pb, o0);
                    else if (np == 1) pv_op.run(pa, pb, o1);
                    else if (np == 2) pv_op.run(pa, pb, o2);
                    else pv_op.run(pa, pb, o3);
                }
            }
        }
        // Explicit end-of-PV barrier prevents AGX compiler back-edge TG-hoisting races (0 races!)
        if (t + 1 < n_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float invs[2];
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float denom = l_run[i] + exp(sinks[head] - m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }
    if (!FUSE_EPI) {
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat16_t* orow = out + (ulong(head) * ulong(L) + ulong(qi)) * ulong(D) + ulong(j4 * 128 + int(fn));
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    orow[0  + tn * 16 + j] = bfloat16_t(o0[e] * inv);
                    orow[32 + tn * 16 + j] = bfloat16_t(o1[e] * inv);
                    orow[64 + tn * 16 + j] = bfloat16_t(o2[e] * inv);
                    orow[96 + tn * 16 + j] = bfloat16_t(o3[e] * inv);
                }
        }
    } else {
        const device float* cos_r = rope_cos + ulong(rope_off + qi) * 32ul;
        const device float* sin_r = rope_sin + ulong(rope_off + qi) * 32ul;
        float buf_o[16];
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 0,  invs[0], invs[1], buf_o, cos_r, sin_r, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 32, invs[0], invs[1], buf_o, cos_r, sin_r, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o2[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 64, invs[0], invs[1], buf_o, cos_r, sin_r, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o3[e];
        emit_epilogue_qtr(qi, head0, H, fm, fn, j4 * 128 + 96, invs[0], invs[1], buf_o, cos_r, sin_r, out);
    }
"""


@cache
def _unpack_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_unpack_kv_rows",
        input_names=["window", "pooled", "meta"],
        output_names=["local_out", "pooled_out"],
        source=_UNPACK,
        header=_W0P2V3_HEADER,
    )


@cache
def _w0p2v3_short_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_w0p2v3_short",
        input_names=["q", "kv_bf", "pooled_bf", "topk", "sinks", "rope_cos", "rope_sin", "params", "scalep"],
        output_names=["out"],
        source=_V3_SHORT_SRC,
        header=_W0P2V3_HEADER,
    )


@cache
def _w0p2v3_64h_packed_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_w0p2v3_64h_packed",
        input_names=["q", "window", "pooled", "topk", "sinks", "rope_cos", "rope_sin", "params", "scalep"],
        output_names=["out"],
        source=_V3_64H_PACKED_SRC,
        header=_W0P2V3_HEADER,
    )


@cache
def _dummy_buffers():
    return (
        mx.zeros((1, 1, 288), dtype=mx.uint8),
        mx.zeros((1, 1, 1), dtype=mx.uint32),
        mx.zeros((1, 32), dtype=mx.float32),
    )


def select_w0p2v3_branch(ratio: int, pooled_rows: int, topk_k: int, heads: int = 64) -> str:
    """Adaptive Two-Branch Dispatch selector (v3 Pillar 6 binding contract).

    - P <= 256K or L0..L1 SWA-128 (ratio == 0 / NP == 0 / K == 0): 'V3_SHORT'
    - P > 256K (512K..1M+): 'V3_64H_PACKED' (ZERO _unpack_kernel!)
    """
    if heads == 64 and ratio > 0 and pooled_rows > P6_LONG_CONTEXT_THRESHOLD and topk_k > 0:
        return "V3_64H_PACKED"
    return "V3_SHORT"


def nax_packed_sparse_attention(
    q,
    window,
    pooled,
    ci,
    sink,
    scale,
    start,
    ratio,
    size,
    *,
    rope_cos=None,
    rope_sin=None,
    o_groups: int = P6_O_GROUPS,
    force_branch: str | None = None,
):
    """W0-P2v3 Adaptive Flash-CSA2 + SWA-128 prefill attention on M5 Ultra NAX.

    q: [1, L, H, 512] bf16 (ROPE_Q = 0; Pillar 4 wq_b+RoPE is sole Q-RoPE owner)
    window: [1, S, 528] packed local rows (FP8 + UE8M0)
    pooled: [1, P, 288] packed compressed rows (FP4 + E4M3; P == 0 allowed for ratio == 0 SWA-128)
    ci: [1, L, K] selected pooled rows (K == 0 allowed for ratio == 0 SWA-128)
    sink: [H] attention sink (promoted to exact FP32)
    rope_cos, rope_sin: optional [L, 32] or [>= start + L, 32] fp32 RoPE tables.
      - When provided: executes compact 0-ULP fused epilogue (inverse-RoPE 448..511
        + o_groups=8 + group-32 MXFP8 act_quant) directly to [1, L, o_groups, H*512//o_groups].
      - When omitted: returns [1, H, L, 512] (heads-major) bf16.
    """
    if (
        not nax_sparse_attention_available()
        or q.ndim != 4
        or q.shape[0] != 1
        or q.shape[1] < NAX_MIN_ROWS
        or q.shape[2] % 32 != 0
        or q.shape[3] != 512
        or q.dtype != mx.bfloat16
        or window.ndim != 3
        or window.shape[0] != 1
        or window.shape[1] == 0
        or window.shape[-1] != 528
        or pooled.ndim != 3
        or pooled.shape[0] != 1
        or pooled.shape[-1] != 288
        or ci.ndim != 3
        or ci.shape[0] != 1
        or ci.shape[1] != q.shape[1]
        or sink.shape != (q.shape[2],)
        or size < 1
        or start < 0
        or ratio < 0
        or not scale > 0
    ):
        return None

    length = int(q.shape[1])
    heads = int(q.shape[2])
    rows = int(window.shape[1])
    pooled_rows = 0 if (ratio == 0 or pooled.shape[1] == 0 or ci.shape[-1] == 0) else int(pooled.shape[1])
    topk_k = 0 if pooled_rows == 0 else int(ci.shape[-1])

    fuse_epi = rope_cos is not None and rope_sin is not None
    if fuse_epi:
        if heads % o_groups != 0 or rope_cos.shape[-1] != 32 or rope_sin.shape[-1] != 32:
            return None
        rope_off = 0 if int(rope_cos.shape[0]) == length else int(start)
        if int(rope_cos.shape[0]) < rope_off + length or int(rope_sin.shape[0]) < rope_off + length:
            return None
        cos_in = rope_cos if rope_cos.dtype == mx.float32 else rope_cos.astype(mx.float32)
        sin_in = rope_sin if rope_sin.dtype == mx.float32 else rope_sin.astype(mx.float32)
        out_shape = (1, length, o_groups, (heads // o_groups) * 512)
    else:
        _, _, dummy_rope = _dummy_buffers()
        cos_in = dummy_rope
        sin_in = dummy_rope
        rope_off = 0
        out_shape = (1, heads, length, 512)

    dummy_pooled, dummy_topk, _ = _dummy_buffers()
    q_in = q
    win_in = window
    pool_in = pooled if pooled_rows > 0 else dummy_pooled
    topk_in = (ci if ci.dtype == mx.uint32 else ci.astype(mx.uint32)) if topk_k > 0 else dummy_topk
    sinks_f32 = sink if sink.dtype == mx.float32 else sink.astype(mx.float32)
    params = mx.array(
        [start, size, ratio, pooled_rows, rows, length, topk_k, heads, rope_off],
        dtype=mx.int32,
    )
    scalep = mx.array([scale], dtype=mx.float32)

    if force_branch is not None:
        branch = force_branch
    else:
        branch = select_w0p2v3_branch(ratio, pooled_rows, topk_k, heads=heads)

    if branch == "V3_64H_PACKED" and heads == 64:
        # Branch B (P > 256K): 64H/TG, 512 thr, BK=64, 10.52 KiB SRAM, QK_K=32, ZERO _unpack_kernel()!
        return _w0p2v3_64h_packed_kernel()(
            inputs=[q_in, win_in, pool_in, topk_in, sinks_f32, cos_in, sin_in, params, scalep],
            template=[("FUSE_EPI", fuse_epi), ("W_ALIGNED_64", (size % 64) == 0)],
            grid=(length * 512, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[out_shape],
            output_dtypes=[mx.bfloat16],
        )[0]

    # Branch A (P <= 256K & L0..L1 SWA-128): V3_SHORT (32H/TG, 256 thr, BK=128, 10.03 KiB SRAM, 15 barriers/TG)
    local_bf, pooled_bf = _unpack_kernel()(
        inputs=[win_in, pool_in, mx.array([rows, pooled_rows], mx.int32)],
        grid=((rows + pooled_rows) * 512, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 1, rows, 512), (1, max(1, pooled_rows), 512)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return _w0p2v3_short_kernel()(
        inputs=[q_in, local_bf, pooled_bf, topk_in, sinks_f32, cos_in, sin_in, params, scalep],
        template=[("FUSE_EPI", fuse_epi)],
        grid=(length * 256, heads // 32, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.bfloat16],
    )[0]


def nax_packed_sparse_attention_fused_epilogue(
    q,
    window,
    pooled,
    ci,
    sink,
    scale,
    start,
    ratio,
    size,
    rope_cos,
    rope_sin,
    *,
    o_groups: int = P6_O_GROUPS,
    force_branch: str | None = None,
):
    """Explicit fused-epilogue production entry point returning [1, L, 8, 4096] bf16 directly."""
    return nax_packed_sparse_attention(
        q,
        window,
        pooled,
        ci,
        sink,
        scale,
        start,
        ratio,
        size,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        o_groups=o_groups,
        force_branch=force_branch,
    )


@cache
def _kernel(stage):
    inputs, outputs, source = {
        "fused": (
            ["q", "window", "pooled", "wi", "ci", "meta", "scalep"],
            ["partial"],
            _FUSED,
        ),
        "scores": (
            ["q", "window", "pooled", "wi", "ci", "meta", "scalep"],
            ["scores", "maxima"],
            _SCORES,
        ),
        "values": (
            ["scores", "maxima", "window", "pooled", "wi", "ci", "meta"],
            ["partial"],
            _VALUES,
        ),
        "merge": (["partial", "sink", "meta"], ["out"], _MERGE),
    }[stage]
    return mx.fast.metal_kernel(
        name="deepseek_v41_online_" + stage,
        input_names=inputs,
        output_names=outputs,
        source=source,
        header=_READ,
    )


def rounded_packed_attention(q, window, pooled, wi, ci, sink, scale):
    """Read packed KV directly with the official 64-key BF16 PV boundary.

    Matrix kernels share decoded tiles across heads for large candidate lists.
    Short lists fit QK and PV in one threadgroup per head. Shapes exceeding
    that capacity use separate dispatches with the same prefix maxima.
    """
    _, length, heads, dim = q.shape
    window_slots, pooled_slots = wi.shape[-1], ci.shape[-1]
    from . import fused_attention

    large = heads >= 8 and dim <= 512 and window_slots + pooled_slots >= 512
    if large and fused_attention.supported(q):
        # Matrix kernels in one dispatch (fused_attention.py).
        return fused_attention.fused_mma_attention(q, window, pooled, wi, ci, sink, scale)
    if window_slots + pooled_slots <= 2048:
        return _fused_attention(q, window, pooled, wi, ci, sink, scale)
    blocks = max(1, (wi.shape[-1] + ci.shape[-1] + 15) // 16)
    meta = mx.array(
        [heads, wi.shape[-1], ci.shape[-1], window.shape[1], pooled.shape[1], blocks],
        mx.int32,
    )
    window = window if window.size else mx.zeros((1,), mx.uint8)
    pooled = pooled if pooled.size else mx.zeros((1,), mx.uint8)
    wi = wi.astype(mx.int32) if wi.size else mx.zeros((1,), mx.int32)
    ci = ci.astype(mx.int32) if ci.size else mx.zeros((1,), mx.int32)
    scale = mx.array([scale])
    merge_meta = mx.array([heads, blocks], mx.int32)
    # Share a single contiguous input between the score and value stages.
    window, pooled = mx.contiguous(window), mx.contiguous(pooled)
    wi, ci = mx.contiguous(wi), mx.contiguous(ci)
    grid = ((heads + 3) // 4 * 128, length, blocks)
    scores, maxima = _kernel("scores")(
        inputs=[q, window, pooled, wi, ci, meta, scale],
        template=[("D", dim)],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(1, length, heads, blocks, 16), (1, length, heads, blocks)],
        output_dtypes=[mx.float32, mx.float32],
    )
    partial = _kernel("values")(
        inputs=[scores, maxima, window, pooled, wi, ci, meta],
        template=[("D", dim)],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(1, length, heads, blocks, dim + 2)],
        output_dtypes=[mx.float32],
    )[0]
    result = _kernel("merge")(
        inputs=[partial, sink, merge_meta],
        template=[("D", dim), ("T", q.dtype), ("CHUNK", 16)],
        grid=((heads * (dim // 32) + 3) // 4 * 128, length, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, length, heads, dim)],
        output_dtypes=[q.dtype],
    )[0]

    return result


def _fused_attention(q, window, pooled, wi, ci, sink, scale):
    _, length, heads, dim = q.shape
    window_slots, pooled_slots = wi.shape[-1], ci.shape[-1]
    count = window_slots + pooled_slots
    chunk = 32 if count <= 1024 else 64
    blocks = max(1, (count + chunk - 1) // chunk)
    meta = mx.array(
        [heads, window_slots, pooled_slots, window.shape[1], pooled.shape[1]], mx.int32
    )
    window = window if window.size else mx.zeros((1,), mx.uint8)
    pooled = pooled if pooled.size else mx.zeros((1,), mx.uint8)
    wi = wi.astype(mx.int32) if wi.size else mx.zeros((1,), mx.int32)
    ci = ci.astype(mx.int32) if ci.size else mx.zeros((1,), mx.int32)
    scale = mx.array([scale])
    merge_meta = mx.array([heads, blocks], mx.int32)
    partial = _kernel("fused")(
        inputs=[q, window, pooled, wi, ci, meta, scale],
        template=[("D", dim), ("NB", blocks), ("CHUNK", chunk)],
        grid=(heads * blocks * 32, length, 1),
        threadgroup=(blocks * 32, 1, 1),
        output_shapes=[(1, length, heads, blocks, dim + 2)],
        output_dtypes=[mx.float32],
    )[0]
    result = _kernel("merge")(
        inputs=[partial, sink, merge_meta],
        template=[("D", dim), ("T", q.dtype), ("CHUNK", chunk)],
        grid=((heads * (dim // 32) + 3) // 4 * 128, length, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
    return result
