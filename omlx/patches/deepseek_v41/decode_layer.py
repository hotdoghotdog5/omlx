# SPDX-License-Identifier: MIT
"""Fused single-token decode kernels for DeepSeek V4.1 (hyper-connections + attention).

Each kernel reproduces the DeepSeek-V4.1-Flash-1017 reference (inference/model.py,
kernel.py) at every rounding point it states: fp32 tensors, bf16 tensors, act_quant
(FP8 E4M3, 32-element groups, ue8m0 scales), the packed window row, RoPE in fp32 on bf16
inputs. Free, i.e. unspecified by the reference (tensor-core / reduce_sum / all_reduce
orders and CUDA transcendentals): the fp32 accumulation order of every dot product and
sum, and exp / rsqrt / sigmoid / sqrt. For a K-term fp32 sum the reordering error is at
most gamma_K * sum|terms| (gamma_K = K 2^-24 / (1 - K 2^-24)) before the next rounding
point; products of a bf16 activation with an fp8/fp4 weight times a power-of-two scale
are exact in fp32.

Why this differs from upstream oMLX's decode (the unfused language.Block path): identical
rounding points, but a decoder layer runs in ~15 dispatches instead of ~150. On the M3 Ultra each dependent
dispatch costs a few microseconds of pipeline drain, which was ~20 ms per token.
"""

from functools import cache

import mlx.core as mx

from .decode_moe import _HEADER as _MOE_HEADER
from .decode_moe import format_macros, format_tag

_HEADER = _MOE_HEADER + r"""
// E4M3FN code of a value already on the E4M3 grid (|v| <= 448).
inline uchar e4m3_code(float q) {
    const uint b = as_type<uint>(q);
    const uchar s = uchar((b >> 31) << 7);
    const uint e = (b >> 23) & 255u;
    if (e <= 120u) return uchar(s | uchar(int(rint(abs(q) * 512.0f))));
    return uchar(s | uchar(((e - 120u) << 3) | ((b >> 20) & 7u)));
}
// Reference Block.hc_post: y = post * x + sum_j(comb[j][i] * res_j) as separate torch ops,
// so the product is rounded before the add (no FMA); the sum over j is order free.
template <typename P, typename C, typename X, typename R>
inline bfloat16_t hc_post_value(P post, C comb, X sub, R res, uint i, uint d, uint hc, uint dim) {
    #pragma clang fp contract(off)
    float s = 0.0f;
    for (uint j = 0; j < hc; ++j) s += comb[j * hc + i] * float(res[j * dim + d]);
    const float px = post[i] * float(sub[d]);
    return bfloat16_t(px + s);
}
inline float rsqrt_mean_eps(float sumsq, float n, float eps) {
    return 1.0f / metal::precise::sqrt(sumsq / n + eps);
}
template <typename T>
inline void store_val(device T* p, uint idx, float v) {
    p[idx] = T(v);
}
"""

# K1: hyper-connection mixing GEMV partials and hc_pre. x = flatten(h) as fp32 (HC*DIM
# values); a threadgroup of 64 threads takes dims [64 tg, 64 tg + 64) of all HC streams
# (4 consecutive dims per thread) and writes, column-major over the NPART threadgroups:
# 24 dot partials, the sum of squares of x, and the sum of squares of hc_pre(h, pre_in),
# whose bf16 values go to xpre. With POST, h is first produced from the previous sublayer:
#   h'_i = bf16(post_i * x_sub + sum_j comb[j][i] * res_j)   (reference Block.hc_post)
_MIX_PARTIAL = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
    static_assert(HC == 4, "64 threads = 4 streams x 16 threads");
    const uint i = tid / 16, dl = (tid % 16) * 4, d = tg * 64 + dl, col = i * DIM + d;
    threadgroup float hv[HC][64];
    threadgroup float red[2][MIX + 2];
    float4 v;
    if (POST) {
        // hc_post_value for 4 dims: the product is rounded before the add (no FMA)
        #pragma clang fp contract(off)
        float4 s = 0.0f;
        for (uint j = 0; j < uint(HC); ++j) s += comb[j * HC + i] * float4(*(const device packed_bfloat4*)(res + j * DIM + d));
        const float4 px = post[i] * float4(*(const device packed_bfloat4*)(sub + d));
        const packed_bfloat4 hb = packed_bfloat4(px + s);
        *(device packed_bfloat4*)(hout + col) = hb;
        v = float4(hb);
    } else {
        v = float4(*(const device packed_bfloat4*)(res + col));
    }
    for (uint k = 0; k < 4; ++k) hv[i][dl + k] = v[k];
    float part[MIX];
    for (uint r = 0; r < uint(MIX); ++r) {
        const float4 w = *(const device float4*)(fn + r * HC * DIM + col);
        part[r] = v.x * w.x + v.y * w.y + v.z * w.z + v.w * w.w;
    }
    float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    for (uint r = 0; r < uint(MIX); ++r) part[r] = simd_sum(part[r]);
    sq = simd_sum(sq);
    if (lane == 0) { for (uint r = 0; r < uint(MIX); ++r) red[sg][r] = part[r]; red[sg][MIX] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // hc_pre(h, pre_in) -> bf16 for dim 64 tg + tid
    float y = 0.0f;
    for (uint j = 0; j < uint(HC); ++j) y += pre_in[j] * hv[j][tid];
    const float yb = float(bfloat16_t(y));
    xpre[tg * 64 + tid] = bfloat16_t(yb);
    const float s2 = simd_sum(yb * yb);
    if (lane == 0) red[sg][MIX + 1] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(MIX + 2)) partial[tid * NPART + tg] = red[0][tid] + red[1][tid];
"""

# K2: threadgroup 0 finalizes the mixes -> pre/post/comb (hc_split_sinkhorn); threadgroup
# 1 + t applies RMSNorm and act_quant to dims [TPG t, TPG t + TPG) of hc_pre(h, pre_in).
_MIX_FINAL = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
    threadgroup float mixes[MIX + 1];
    threadgroup float coef[MIX];
    threadgroup float rs[1];
    if (tg == 0) {
        // Load the constants first so their latency overlaps the partial sums.
        const float e0 = eps[0], he = hc_eps[0], sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        const uint l = lane & 15u, j = l >> 2, k = l & 3u;
        const float b0 = base[lane & 3u], b1 = base[HC + (lane & 3u)], b2 = base[2 * HC + l];
        // partial dot products -> mixes: simdgroup r sums column r over the NPART threadgroup
        // partials (fp32, order free: F.linear's accumulation in the reference)
        if (sg <= uint(MIX)) {
            float t = 0.0f;
            for (uint p = lane; p < uint(NPART); p += 32) t += partial[sg * NPART + p];
            t = simd_sum(t);
            if (lane == 0) mixes[sg] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // mixes = F.linear(x, hc_fn) * rsqrt(mean(x^2) + norm_eps)
            const float r = rsqrt_mean_eps(mixes[MIX], float(HC * DIM), e0);
            // kernel.py hc_split_sinkhorn with one lane per comb element (lane & 15 = j * HC + k;
            // lanes 16..31 mirror 0..15). The 4-term row / column sums are T.reduce_sum in the
            // reference (order free); here they are xor-butterfly sums, |error| <= gamma_4 * sum.
            // Every other operation is the reference's, in its order.
            static_assert(HC == 4, "lane layout assumes hc_mult == 4");
            if (lane < uint(HC)) {
                const float z = mixes[lane] * r * sc0 + b0;
                coef[lane] = 1.0f / (1.0f + metal::precise::exp(-z)) + he;
                const float z2 = mixes[lane + HC] * r * sc1 + b1;
                coef[HC + lane] = 2.0f * (1.0f / (1.0f + metal::precise::exp(-z2)));
            }
            float c = mixes[2 * HC + l] * r * sc2 + b2;
            float mrow = max(c, simd_shuffle_xor(c, 1u));
            mrow = max(mrow, simd_shuffle_xor(mrow, 2u));
            c = metal::precise::exp(c - mrow);
            float srow = c + simd_shuffle_xor(c, 1u);
            srow = srow + simd_shuffle_xor(srow, 2u);
            c = c / srow + he;
            float scol = c + simd_shuffle_xor(c, 4u);
            scol = scol + simd_shuffle_xor(scol, 8u);
            c = c / (scol + he);
            for (int it = 0; it < ITERS - 1; ++it) {
                srow = c + simd_shuffle_xor(c, 1u);
                srow = srow + simd_shuffle_xor(srow, 2u);
                c = c / (srow + he);
                scol = c + simd_shuffle_xor(c, 4u);
                scol = scol + simd_shuffle_xor(scol, 8u);
                c = c / (scol + he);
            }
            if (lane < 16u) coef[2 * HC + j * HC + k] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(MIX)) mix_out[tid] = coef[tid];
        return;
    }
    // RMSNorm(norm_w) of hc_pre -> bf16, then act_quant
    const uint d = (tg - 1) * TPG + tid;
    const float e0 = eps[0], w = float(norm_w[d]), yv = float(y[d]);
    if (sg == 0) {
        float t = 0.0f;
        for (uint p = lane; p < uint(NPART); p += 32) t += partial[(MIX + 1) * NPART + p];
        t = simd_sum(t);
        if (lane == 0) rs[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt_mean_eps(rs[0], float(DIM), e0);
    const float xb = float(bfloat16_t(w * (yv * r)));
    xn[d] = bfloat16_t(xb);
    // act_quant groups of 32 = one simdgroup
    const float s = act_scale(max(simd_max(abs(xb)), 1e-4f));
    store_val(xq, d, act_quant_value(xb, s));
"""

# K3/K9: MXFP8 GEMV for one or two matrices sharing an input, one simdgroup per row.
_GEMV_FP8 = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(NA + NB)) return;
    float acc[4];
    if (row0 >= uint(NA)) {
        B_ROWS(K, 4, wb, sb, bb, row0 - NA, x, lane, acc);
        if (lane < 4) yb[row0 - NA + lane] = bfloat16_t(acc[lane]);
    } else {
        A_ROWS(K, 4, wa, sa, ba, row0, x, lane, acc);
        if (lane < 4) ya[row0 + lane] = bfloat16_t(acc[lane]);
    }
"""

# K4: q_norm -> bf16 qr, act_quant(qr); kv_norm -> bf16, RoPE tail (fp32, bf16), act_quant,
# packed window row (fp8 codes + exponent bytes). One threadgroup.
_ATTN_MID = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float red[32];
    threadgroup float kvn[HD];
    // ---- q_norm ----
    float sq = 0.0f;
    for (uint d = tid; d < uint(QR); d += 1024) { const float v = float(qa[d]); sq += v * v; }
    sq = simd_sum(sq);
    if (lane == 0) red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float t = 0.0f; for (uint s = 0; s < 32; ++s) t += red[s]; red[0] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rq = rsqrt_mean_eps(red[0], float(QR), eps[0]);
    for (uint d = tid; d < uint(QR); d += 1024) {
        const float qb = float(bfloat16_t(float(qnw[d]) * (float(qa[d]) * rq)));
        qr[d] = bfloat16_t(qb);
        const float s = act_scale(max(simd_max(abs(qb)), 1e-4f));
        store_val(qrq, d, act_quant_value(qb, s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- kv_norm ----
    float sk = 0.0f;
    for (uint d = tid; d < uint(HD); d += 1024) { const float v = float(kv[d]); sk += v * v; }
    sk = simd_sum(sk);
    if (lane == 0) red[sg] = sk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float t = 0.0f; for (uint s = 0; s < 32; ++s) t += red[s]; red[0] = t; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rk = rsqrt_mean_eps(red[0], float(HD), eps[0]);
    for (uint d = tid; d < uint(HD); d += 1024) kvn[d] = float(bfloat16_t(float(kvnw[d]) * (float(kv[d]) * rk)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- RoPE on the last RD dims (adjacent pairs as complex numbers), bf16 ----
    if (tid < uint(HD)) {
        float v = kvn[tid];
        if (tid >= uint(HD - RD)) {
            const uint p = (tid - (HD - RD)) / 2;
            const float a = kvn[tid & ~1u], b = kvn[tid | 1u];
            const float cs = cosv[p], sn = sinv[p];
            v = float(bfloat16_t((tid & 1u) ? a * sn + b * cs : a * cs - b * sn));
        }
        // ---- act_quant (32-groups) + packed window row ----
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        const float q = round_e4m3(clamp(v / s, -448.0f, 448.0f));
        packed[tid] = e4m3_code(q);
        if (lane == 0) packed[HD + tid / 32] = uchar(int((as_type<uint>(s) >> 23) & 255u));
    }
"""

# K5: wq_b MXFP8 GEMV with the RoPE epilogue: a simdgroup computes rows (2p, 2p+1); the
# GEMM output is bf16, then the tail pairs of each head are rotated in fp32 and stored bf16.
_WQB_ROPE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(N)) return;
    float acc[4];
    W_ROWS(K, 4, w, sc, bi, row0, x, lane, acc);
    if (lane < 2) {
        // rows (row0 + 2*lane, +1) form one RoPE pair; GEMM output is bf16 first
        float a = float(bfloat16_t(acc[2 * lane])), b = float(bfloat16_t(acc[2 * lane + 1]));
        const uint d = (row0 + 2 * lane) % HD;
        if (d >= uint(HD - RD)) {
            const uint p = (d - (HD - RD)) / 2;
            const float cs = cosv[p], sn = sinv[p];
            const float ra = a * cs - b * sn, rb = a * sn + b * cs;
            a = ra; b = rb;
        }
        y[row0 + 2 * lane] = bfloat16_t(a);
        y[row0 + 2 * lane + 1] = bfloat16_t(b);
    }
"""

# K8: wo_a as a grouped MXFP8 GEMV (the bf16 checkpoint tensor is exactly FP8 * 2^k per
# 32-group, so the products are the same exact values), bf16 einsum output, then act_quant
# over each 32-row block (= one threadgroup) as the wo_b input.
_WOA = r"""
    threadgroup float yb[32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 32 + sg * 4;    // 8 simdgroups x 4 rows
    const uint g = row0 / R;
    float acc[4];
    fp8_rows<K, 4, SCALE_2D>(w, sc, row0, x + g * K, lane, acc);
    if (lane < 4) yb[sg * 4 + lane] = float(bfloat16_t(acc[lane]));    // bf16 einsum output
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v = yb[lane];
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        yq[threadgroup_position_in_grid.x * 32 + lane] = act_quant_value(v, s);
    }
"""


_KV_RUN = r"""
// N consecutive decoded values of one packed KV row from dim d0 (d0 % N == 0; N = 2, 4 or a
// multiple of 8): the read_kv values (exact products), read with vector loads and decoded through
// fp16 bit patterns (fp8_decode4 / fp4_decode8 give the code value times 2^-8 / 2^-14).
template <int N, typename W, typename P>
inline void read_kv_run(W window, P pooled, int row, int d0, int dim, bool compressed, thread float* out) {
    if (N < 4) {
        for (int j = 0; j < N; ++j) out[j] = read_kv(window, pooled, row, d0 + j, dim, compressed, 0.0f, 0, false);
    } else if (compressed) {
        const size_t base = size_t(row) * (dim / 2 + dim / 16);
        const device uint* c = (const device uint*)(pooled + base + d0 / 2);
        for (int g = 0; g < N / 8; ++g) {
            const float sc = rounded_fp8(pooled[base + dim / 2 + (d0 + 8 * g) / 16]) * 0x1p14f;
            float v[8];
            fp4_decode8(c[g], v);
            for (int j = 0; j < 8; ++j) out[8 * g + j] = v[j] * sc;
        }
        if (N == 4) {
            const float sc = rounded_fp8(pooled[base + dim / 2 + d0 / 16]) * 0x1p14f;
            float v[8];
            fp4_decode8(uint(*(const device ushort*)(pooled + base + d0 / 2)), v);
            for (int j = 0; j < 4; ++j) out[j] = v[j] * sc;
        }
    } else {
        const size_t base = size_t(row) * (dim + dim / 32);
        const uchar sc_u8 = window[base + dim + d0 / 32];
        const bool fast_sc = (sc_u8 >= 1u && sc_u8 <= 246u);
        const float sc = fast_sc ? as_type<float>(uint(sc_u8 + 8u) << 23) : 0.0f;
        const int exp_val = int(sc_u8) - 127;
        const device uint* c = (const device uint*)(window + base + d0);
        for (int g = 0; g < N / 4; ++g) {
            float v[4];
            fp8_decode4(c[g], v);
            for (int j = 0; j < 4; ++j) {
                out[4 * g + j] = fast_sc ? (v[j] * sc) : ((sc_u8 == 255u) ? NAN : metal::ldexp(v[j] * 256.0f, exp_val));
            }
        }
    }
}
"""


# Split single-query sparse attention (kernel.py sparse_attn). The reference processes the
# selected keys in 64-key blocks per head: s = (q . k) * scale (fp32 accumulator, -inf for
# invalid slots); M_b = max(M_{b-1}, rowmax(s_b)) from M_{-1} = -1e30; p = exp(s - M_b);
# den = den * exp(M_{b-1} - M_b) + sum(p); acc = acc * exp(M_{b-1} - M_b) + bf16(p) @ V_b;
# out = bf16(acc / (den + exp(sink - M_last))). Scores do not depend on the running state and
# M_b is a prefix max of per-block maxima (exact), so the work splits into
#   attn_scores: s and rowmax(s_b) for every (8-head group, block) in parallel,
#   attn_pv:     M_b, p, bf16(p) @ V_b and sum(p) for every (8-head group, block) in parallel,
#   o_merge:     the reference's sequential merge over blocks (in the o epilogue),
# with every rounding point above unchanged (same values, same op sequence per block). Only
# the fp32 accumulation order inside the q.k dot, the PV GEMM and sum(p) differs from
# upstream oMLX's fused kernel (one threadgroup per 8 heads walking the blocks serially, ~8
# of 80 GPU cores busy, ~150 us/layer); those orders are free in the reference (tensor-core
# GEMM, T.reduce_sum), error <= gamma_K * sum|terms| per sum (K = 512 / 64 / 64).
# KV rows are decoded on the fly to the read_kv values (fp8 * 2^e window rows, fp4 * fp8 pooled
# rows, exact in fp32), each thread reading a run of consecutive dims of a row (read_kv_run).
_ATTN_COMMON = r"""
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint hg = threadgroup_position_in_grid.x, b = threadgroup_position_in_grid.y;
    const int W = meta[0], C = meta[1], NW = meta[2], NC = meta[3], NB = meta[4];
    const int count = W + C;
    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    threadgroup int rowidx[64];
    threadgroup uchar iscomp[64];
    if (sg == 0 || sg == 1) {
        const uint t = sg * 32 + lane;
        const int j = int(b) * 64 + int(t);
        const bool compressed = j >= W;
        const int row = j >= count ? -1 : compressed ? ci[j - W] : wi[j];
        const bool ok = row >= 0 && row < (compressed ? NC : NW);
        rowidx[t] = ok ? row : -1;
        iscomp[t] = compressed ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
_ATTN_SCORES = _ATTN_COMMON + r"""
    // S^T = K Q^T on 8x8 tiles. 32 simdgroups: key tile = sg % 8, D quarter = sg / 8. Thread (fm, fn)
    // holds key fm of the tile and the CH = D / 16 consecutive dims of chunk fn / 2 of the quarter
    // (one vector read of the row); MMA step s takes dims 2 s, 2 s + 1 of every chunk.
    constexpr int CH = D / 16;
    threadgroup float dots[4 * 8 * 64];
    threadgroup float sblock[8 * 64];
    threadgroup bfloat16_t qs[8 * D];
    const uint tid = thread_index_in_threadgroup;
    for (uint i = tid * 4; i < 8 * D; i += 4096) *(threadgroup packed_bfloat4*)(qs + i) = *(const device packed_bfloat4*)(q + hg * 8 * D + i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tile = sg % 8, quarter = sg / 8;
    const int r = rowidx[tile * 8 + fm];
    const bool cmp = iscomp[tile * 8 + fm];
    float kv[CH];
    if (r >= 0) read_kv_run<CH>(window, pooled, r, int(quarter * (D / 4) + (fn / 2) * CH), D, cmp, kv);
    else for (int j = 0; j < CH; ++j) kv[j] = 0.0f;
    simdgroup_matrix<float, 8, 8> score, a, bm;
    score.thread_elements()[0] = 0.0f; score.thread_elements()[1] = 0.0f;
    const uint qd = quarter * (D / 4) + (fm / 2) * CH + (fm & 1);
    for (int s = 0; s < CH / 2; ++s) {
        a.thread_elements()[0] = kv[2 * s];
        a.thread_elements()[1] = kv[2 * s + 1];
        bm.thread_elements()[0] = float(qs[fn * D + qd + 2 * s]);
        bm.thread_elements()[1] = float(qs[(fn + 1) * D + qd + 2 * s]);
        simdgroup_multiply_accumulate(score, a, bm, score);
    }
    dots[(quarter * 8 + fn) * 64 + tile * 8 + fm] = score.thread_elements()[0];
    dots[(quarter * 8 + fn + 1) * 64 + tile * 8 + fm] = score.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 512) {   // (head, key): q.k = sum of the 4 quarter partials; * scale; -inf if invalid
        const uint hh = tid / 64, key = tid % 64;
        const float dot = dots[hh * 64 + key] + dots[(8 + hh) * 64 + key] + dots[(16 + hh) * 64 + key] + dots[(24 + hh) * 64 + key];
        const float sv = rowidx[key] >= 0 ? dot * scalep[0] : -INFINITY;
        S[size_t(hg * 8 + hh) * (NB * 64) + b * 64 + key] = sv;
        sblock[hh * 64 + key] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 8) {   // rowmax over the block's 64 keys for head hg*8+sg
        const float m = simd_max(max(sblock[sg * 64 + lane], sblock[sg * 64 + 32 + lane]));
        if (lane == 0) BMAX[(hg * 8 + sg) * NB + b] = m;
    }
"""
_ATTN_PV = _ATTN_COMMON + r"""
    threadgroup float mb[8];
    threadgroup float prob[8 * 64];
    if (sg == 0 && lane < 8) {   // M_b: prefix max of block maxima from -1e30 (exact)
        float m = -1e30f;
        for (uint j = 0; j <= b; ++j) m = max(m, BMAX[(hg * 8 + lane) * NB + j]);
        mb[lane] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 8) {   // head hg*8+sg: p = exp(s - M_b); den_b = sum(p) unrounded; bf16(p) for PV
        const uint head = hg * 8 + sg;
        float psum = 0.0f;
        for (uint t = lane; t < 64; t += 32) {
            const float p = rowidx[t] >= 0 ? exp(S[size_t(head) * (NB * 64) + b * 64 + t] - mb[sg]) : 0.0f;
            psum += p;
            prob[sg * 64 + t] = float(bfloat16_t(p));
        }
        psum = simd_sum(psum);
        if (lane == 0) DEN[head * NB + b] = psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // PV: simdgroup sg takes dims [sg D/32, (sg + 1) D/32), K = 64 keys (8 tiles of 8). In output
    // tile v, MMA column n is dim sg D/32 + (n / 2) 2 TILES + 2 v + (n & 1), so a thread's
    // 2 TILES values of a key row are consecutive (one read per tile).
    constexpr int TILES = D / 256;
    simdgroup_matrix<float, 8, 8> pv[TILES], a, bm;
    for (int v = 0; v < TILES; ++v) { pv[v].thread_elements()[0] = 0.0f; pv[v].thread_elements()[1] = 0.0f; }
    const int d0 = int(sg) * (D / 32) + int(fn / 2) * 2 * TILES;
    for (uint tile = 0; tile < 8; ++tile) {
        a.thread_elements()[0] = prob[fm * 64 + tile * 8 + fn];
        a.thread_elements()[1] = prob[fm * 64 + tile * 8 + fn + 1];
        const int r = rowidx[tile * 8 + fm];
        float vv[2 * TILES];
        if (r >= 0) read_kv_run<2 * TILES>(window, pooled, r, d0, D, iscomp[tile * 8 + fm], vv);
        else for (int j = 0; j < 2 * TILES; ++j) vv[j] = 0.0f;
        for (int v = 0; v < TILES; ++v) {
            bm.thread_elements()[0] = vv[2 * v];
            bm.thread_elements()[1] = vv[2 * v + 1];
            simdgroup_multiply_accumulate(pv[v], a, bm, pv[v]);
        }
    }
    for (int v = 0; v < TILES; ++v) {
        const size_t o = (size_t(hg * 8 + fm) * NB + b) * D + d0 + 2 * v;
        PV[o] = pv[v].thread_elements()[0];
        PV[o + 1] = pv[v].thread_elements()[1];
    }
"""
# o epilogue with the attention merge: one simdgroup per 32 output dims of one head.
_O_MERGE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint grp = threadgroup_position_in_grid.x * (TPG / 32) + simdgroup_index_in_threadgroup;
    if (grp * 32 >= uint(NH * HD)) return;
    const int NB = meta[4];
    const uint idx = grp * 32 + lane, head = idx / HD, d = idx % HD;
    float m = -1e30f, den = 0.0f, acc = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const float mb = max(m, BMAX[head * NB + b]);
        const float corr = exp(m - mb);
        den = den * corr + DEN[head * NB + b];
        acc = acc * corr + PV[(size_t(head) * NB + b) * HD + d];
        m = mb;
    }
    den += exp(float(sink[head]) - m);
    float v = float(bfloat16_t(acc / den));                // attention output o (bf16)
    const float partner = simd_shuffle_xor(v, 1u);
    if (d >= uint(HD - RD)) {
        const uint p = (d - (HD - RD)) / 2;
        const float cs = cosv[p], sn = -sinv[p];          // conj(freqs_cis)
        const float a = (lane & 1u) ? partner : v, b = (lane & 1u) ? v : partner;
        v = float(bfloat16_t((lane & 1u) ? a * sn + b * cs : a * cs - b * sn));
    }
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    oq[idx] = act_quant_value(v, s);
"""

# ---- batched decode (B requests, one token each) ------------------------------------------
# Shared-weight GEMVs: each simdgroup decodes its 4 weight rows once and applies them to all
# NB activation vectors (fp8_rows_nb), so a step reads the weights once instead of B times.
_GEMV_FP8_NB = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(NA + NB_ROWS)) return;
    float acc[4 * NB];
    if (row0 >= uint(NA)) {
        B_ROWS_NB(K, 4, NB, wb, sb, bb, row0 - NA, x, uint(K), lane, acc);
        if (lane < 4) for (int b = 0; b < NB; ++b) yb[b * NB_ROWS + row0 - NA + lane] = bfloat16_t(acc[lane * NB + b]);
    } else {
        A_ROWS_NB(K, 4, NB, wa, sa, ba, row0, x, uint(K), lane, acc);
        if (lane < 4) for (int b = 0; b < NB; ++b) ya[b * NA + row0 + lane] = bfloat16_t(acc[lane * NB + b]);
    }
"""
_WQB_ROPE_NB = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    if (row0 >= uint(N)) return;
    float acc[4 * NB];
    W_ROWS_NB(K, 4, NB, w, sc, bi, row0, x, uint(K), lane, acc);
    if (lane < 2 * NB) {
        const uint b = lane / 2, pr = lane % 2;      // request b, RoPE pair (row0 + 2 pr, +1)
        float a = float(bfloat16_t(acc[(2 * pr) * NB + b])), c = float(bfloat16_t(acc[(2 * pr + 1) * NB + b]));
        const uint d = (row0 + 2 * pr) % HD;
        if (d >= uint(HD - RD)) {
            const uint p = (d - (HD - RD)) / 2;
            const float cs = cosv[b * (RD / 2) + p], sn = sinv[b * (RD / 2) + p];
            const float ra = a * cs - c * sn, rc = a * sn + c * cs;
            a = ra; c = rc;
        }
        y[b * N + row0 + 2 * pr] = bfloat16_t(a);
        y[b * N + row0 + 2 * pr + 1] = bfloat16_t(c);
    }
"""
_WOA_NB = r"""
    threadgroup float yb[NB][32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 32 + sg * 4;    // 8 simdgroups x 4 rows
    const uint g = row0 / R;
    float acc[4 * NB];
    fp8_rows_nb<K, 4, NB, SCALE_2D>(w, sc, row0, x + g * K, uint(G * K), lane, acc);
    if (lane < 4) for (int b = 0; b < NB; ++b) yb[b][sg * 4 + lane] = float(bfloat16_t(acc[lane * NB + b]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = sg; v < uint(NB); v += 8) {
        const float y = yb[v][lane];
        const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
        yq[v * (G * R) + threadgroup_position_in_grid.x * 32 + lane] = act_quant_value(y, s);
    }
"""

# Batched projections on simdgroup matrices (fp8_mma8; used from decode_moe.MMA_MIN_BATCH
# vectors). Epilogues are the fp8_rows_nb kernels' own.
_GEMV_FP8_MMA = r"""
    constexpr int CT = (NB + 7) / 8, NB0 = NB < 8 ? NB : 8, NB16 = NB > 8 ? NB : 9;   // column tiles of <= 8 vectors
    threadgroup float red[CT * KS * 64], tile[CT][64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.x * 8;
    const bool in_b = r0 >= uint(NA);                      // uniform per threadgroup
    if (CT > 1) {   // vectors 8..NB-1 in a second tile from the same weight fragments
        if (in_b) B_MMA16(K, KS, NB16, wb, sb, bb, r0 - NA, x, uint(K), lane, sg, red, tile[0], tile[CT - 1]);
        else A_MMA16(K, KS, NB16, wa, sa, ba, r0, x, uint(K), lane, sg, red, tile[0], tile[CT - 1]);
    } else {
        if (in_b) B_MMA8(K, KS, NB0, wb, sb, bb, r0 - NA, x, uint(K), lane, sg, red, tile[0]);
        else A_MMA8(K, KS, NB0, wa, sa, ba, r0, x, uint(K), lane, sg, red, tile[0]);
    }
    for (uint i = tid; i < uint(8 * NB); i += KS * 32) {
        const uint r = i % 8, b = i / 8;
        const float v = tile[b / 8][r * 8 + b % 8];
        if (in_b) yb[b * NB_ROWS + r0 - NA + r] = bfloat16_t(v);
        else ya[b * NA + r0 + r] = bfloat16_t(v);
    }
"""
_WQB_ROPE_MMA = r"""
    constexpr int CT = (NB + 7) / 8, NB0 = NB < 8 ? NB : 8, NB16 = NB > 8 ? NB : 9;   // column tiles of <= 8 vectors
    threadgroup float red[CT * KS * 64], tile[CT][64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.x * 8;
    if (CT > 1) W_MMA16(K, KS, NB16, w, sc, bi, r0, x, uint(K), lane, sg, red, tile[0], tile[CT - 1]);
    else W_MMA8(K, KS, NB0, w, sc, bi, r0, x, uint(K), lane, sg, red, tile[0]);
    for (uint i = tid; i < uint(4 * NB); i += KS * 32) {
        const uint pr = i % 4, b = i / 4;                 // request b, RoPE pair (r0 + 2 pr, +1)
        const threadgroup float* tb = tile[b / 8];
        float a = float(bfloat16_t(tb[(2 * pr) * 8 + b % 8])), c = float(bfloat16_t(tb[(2 * pr + 1) * 8 + b % 8]));
        const uint d = (r0 + 2 * pr) % HD;
        if (d >= uint(HD - RD)) {
            const uint p = (d - (HD - RD)) / 2;
            const float cs = cosv[b * (RD / 2) + p], sn = sinv[b * (RD / 2) + p];
            const float ra = a * cs - c * sn, rc = a * sn + c * cs;
            a = ra; c = rc;
        }
        y[b * N + r0 + 2 * pr] = bfloat16_t(a);
        y[b * N + r0 + 2 * pr + 1] = bfloat16_t(c);
    }
"""
_WOA_MMA = r"""
    constexpr int CT = (NB + 7) / 8, NB0 = NB < 8 ? NB : 8, NB16 = NB > 8 ? NB : 9;   // column tiles of <= 8 vectors
    // 32 rows (one act_quant group) per threadgroup: 4 row tiles x KS K-splits
    threadgroup float red[4][CT * KS * 64], tl[CT][4][64], yb[NB][32];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint t = sg / KS, ks = sg % KS, row32 = threadgroup_position_in_grid.x * 32;
    const uint g = row32 / R;
    if (CT > 1)
        fp8_mma16<K, KS, NB16, SCALE_2D>(w, sc, row32 + t * 8, x + g * K, uint(G * K), lane, ks, red[t], tl[0][t], tl[CT - 1][t]);
    else
        fp8_mma8<K, KS, NB0, SCALE_2D>(w, sc, row32 + t * 8, x + g * K, uint(G * K), lane, ks, red[t], tl[0][t]);
    for (uint i = tid; i < uint(32 * NB); i += 4 * KS * 32) {
        const uint r = i % 32, b = i / 32;
        yb[b][r] = float(bfloat16_t(tl[b / 8][r / 8][(r % 8) * 8 + b % 8]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = sg; v < uint(NB); v += 4 * KS) {
        const float y = yb[v][lane];
        const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
        yq[v * (G * R) + row32 + lane] = act_quant_value(y, s);
    }
"""

# Standalone hc_post (last step of a layer).
_HC_POST = r"""
    const uint col = thread_position_in_grid.x;
    if (col >= uint(HC * DIM)) return;
    out[col] = hc_post_value(post, comb, sub, res, col / DIM, col % DIM, HC, DIM);
"""


# Batched single-query attention over REQ requests: the request index selects that request's
# window rows (WSTRIDE bytes each), its compressed rows (offset meta[5] into the concatenated
# pooled buffer), its window / compressed index lists and its slice of every output; blocks
# beyond the request's own count exit. The body is the single-request source. The slice
# strides (widest index list meta[6], block count meta[7]) grow with the position, so they
# are runtime data, not template values.
_ATTN_PRELUDE_B = r"""
    const uint REQ = threadgroup_position_in_grid.z;
    const device int* meta = meta_all + REQ * 8;
    if (int(threadgroup_position_in_grid.y) >= meta[4]) return;
    const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);
    auto window = window_all + size_t(REQ) * size_t(WSTRIDE);
    auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
    auto wi = wi_all + size_t(REQ) * size_t(WIS);
    auto ci = ci_all + size_t(REQ) * cmax;
"""
_ATTN_SCORES_B = _ATTN_PRELUDE_B + r"""
    auto q = q_all + size_t(REQ) * size_t(H * D);
    auto S = S_all + size_t(REQ) * size_t(H) * nbmax * 64;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(H) * nbmax;
""" + _ATTN_SCORES
_ATTN_PV_B = _ATTN_PRELUDE_B + r"""
    auto S = S_all + size_t(REQ) * size_t(H) * nbmax * 64;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(H) * nbmax;
    auto PV = PV_all + size_t(REQ) * size_t(H) * nbmax * size_t(D);
    auto DEN = DEN_all + size_t(REQ) * size_t(H) * nbmax;
""" + _ATTN_PV
_O_MERGE_B = r"""
    const uint REQ = threadgroup_position_in_grid.y;
    const device int* meta = meta_all + REQ * 8;
    const size_t nbmax = size_t(meta[7]);
    auto PV = PV_all + size_t(REQ) * size_t(NH) * nbmax * size_t(HD);
    auto DEN = DEN_all + size_t(REQ) * size_t(NH) * nbmax;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(NH) * nbmax;
    auto cosv = cosv_all + REQ * (RD / 2);
    auto sinv = sinv_all + REQ * (RD / 2);
    auto oq = oq_all + size_t(REQ) * size_t(NH * HD);
""" + _O_MERGE


# Gate 2.5 fused MMA Flash-Verify attention (single-pass Q@K^T + online softmax + P@V +
# exact _O_MERGE sink/conjugate-RoPE/32-dim act_quant epilogue). Reads shared [B, W+R-1, WROW]
# windows directly with zero R-way duplication and eliminates S/PV/DEN/BMAX DRAM buffers.
_ATTN_FLASH_VERIFY_BQ = r"""
    constexpr int CH = D / 16;
    constexpr int TILES = D / 256;
    constexpr int W_TOTAL = W + R - 1;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint hg = threadgroup_position_in_grid.x;
    const uint q_idx = threadgroup_position_in_grid.y;
    const uint req = q_idx / uint(R);
    const uint r_off = q_idx % uint(R);

    const int W_LEN = meta_q[q_idx * 5 + 0];
    const int C_LEN = meta_q[q_idx * 5 + 1];
    const int NC    = meta_q[q_idx * 5 + 2];
    const int NB    = meta_q[q_idx * 5 + 3];
    const int POFF  = meta_q[q_idx * 5 + 4];
    const int count = W_LEN + C_LEN;

    const device bfloat16_t* q = q_all + size_t(q_idx) * size_t(H * D);
    const device uchar* window = win_all + (size_t(req) * size_t(W_TOTAL) + size_t(r_off)) * size_t(D + D / 32);
    const device uchar* pooled = pooled_all + size_t(POFF) * size_t(D / 2 + D / 16);
    const device int* ci = ci_all + size_t(q_idx) * size_t(CMAX);

    const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
    const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
    const uint tile = sg % 8, quarter = sg / 8;
    const uint qd = quarter * (D / 4) + (fm / 2) * CH + (fm & 1);
    const int d0 = int(sg) * (D / 32) + int(fn / 2) * 2 * TILES;

    threadgroup bfloat16_t qs[8 * D];
    threadgroup float dots[4 * 8 * 64];
    threadgroup float sblock[8 * 64];
    threadgroup bfloat16_t prob[8 * 64];
    threadgroup int rowidx[64];
    threadgroup uchar iscomp[64];
    threadgroup float m_run[8];
    threadgroup float den_run[8];
    threadgroup float corr_b[8];

    for (uint i = tid * 4; i < 8 * D; i += 4096) {
        *(threadgroup packed_bfloat4*)(qs + i) = *(const device packed_bfloat4*)(q + hg * 8 * D + i);
    }
    if (sg == 0 && lane < 8) {
        m_run[lane] = -1e30f;
        den_run[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> o_acc[TILES];
    for (int v = 0; v < TILES; ++v) {
        o_acc[v].thread_elements()[0] = 0.0f;
        o_acc[v].thread_elements()[1] = 0.0f;
    }

    for (int b = 0; b < NB; ++b) {
        if (sg == 0 || sg == 1) {
            const uint t = sg * 32 + lane;
            const int j = b * 64 + int(t);
            const bool compressed = j >= W_LEN;
            const int row = j >= count ? -1 : compressed ? ci[j - W_LEN] : j;
            const bool ok = row >= 0 && row < (compressed ? NC : W_LEN);
            rowidx[t] = ok ? row : -1;
            iscomp[t] = compressed ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const int r = rowidx[tile * 8 + fm];
            const bool cmp = iscomp[tile * 8 + fm];
            float kv[CH];
            if (r >= 0) read_kv_run<CH>(window, pooled, r, int(quarter * (D / 4) + (fn / 2) * CH), D, cmp, kv);
            else for (int j = 0; j < CH; ++j) kv[j] = 0.0f;
            simdgroup_matrix<float, 8, 8> score, a, bm;
            score.thread_elements()[0] = 0.0f; score.thread_elements()[1] = 0.0f;
            for (int s = 0; s < CH / 2; ++s) {
                a.thread_elements()[0] = kv[2 * s];
                a.thread_elements()[1] = kv[2 * s + 1];
                bm.thread_elements()[0] = float(qs[fn * D + qd + 2 * s]);
                bm.thread_elements()[1] = float(qs[(fn + 1) * D + qd + 2 * s]);
                simdgroup_multiply_accumulate(score, a, bm, score);
            }
            dots[(quarter * 8 + fn) * 64 + tile * 8 + fm] = score.thread_elements()[0];
            dots[(quarter * 8 + fn + 1) * 64 + tile * 8 + fm] = score.thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 512) {
            const uint hh = tid / 64, key = tid % 64;
            const float dot = dots[hh * 64 + key] + dots[(8 + hh) * 64 + key] + dots[(16 + hh) * 64 + key] + dots[(24 + hh) * 64 + key];
            sblock[hh * 64 + key] = rowidx[key] >= 0 ? dot * scalep[0] : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 8) {
            const float bmax = simd_max(max(sblock[sg * 64 + lane], sblock[sg * 64 + 32 + lane]));
            const float m_old = m_run[sg];
            const float nm = max(m_old, bmax);
            const float corr = exp(m_old - nm);
            float psum = 0.0f;
            for (uint t = lane; t < 64; t += 32) {
                const float p = rowidx[t] >= 0 ? exp(sblock[sg * 64 + t] - nm) : 0.0f;
                psum += p;
                prob[sg * 64 + t] = bfloat16_t(p);
            }
            psum = simd_sum(psum);
            if (lane == 0) {
                den_run[sg] = den_run[sg] * corr + psum;
                m_run[sg] = nm;
                corr_b[sg] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const float c_fm = corr_b[fm];
            for (int v = 0; v < TILES; ++v) {
                o_acc[v].thread_elements()[0] *= c_fm;
                o_acc[v].thread_elements()[1] *= c_fm;
            }
            simdgroup_matrix<float, 8, 8> a, bm;
            for (uint kt = 0; kt < 8; ++kt) {
                a.thread_elements()[0] = float(prob[fm * 64 + kt * 8 + fn]);
                a.thread_elements()[1] = float(prob[fm * 64 + kt * 8 + fn + 1]);
                const int r = rowidx[kt * 8 + fm];
                float vv[2 * TILES];
                if (r >= 0) read_kv_run<2 * TILES>(window, pooled, r, d0, D, iscomp[kt * 8 + fm], vv);
                else for (int j = 0; j < 2 * TILES; ++j) vv[j] = 0.0f;
                for (int v = 0; v < TILES; ++v) {
                    bm.thread_elements()[0] = vv[2 * v];
                    bm.thread_elements()[1] = vv[2 * v + 1];
                    simdgroup_multiply_accumulate(o_acc[v], a, bm, o_acc[v]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float d_tot = den_run[fm] + exp(float(sink[hg * 8 + fm]) - m_run[fm]);
    for (int v = 0; v < TILES; ++v) {
        qs[fm * D + d0 + 2 * v]     = bfloat16_t(o_acc[v].thread_elements()[0] / d_tot);
        qs[fm * D + d0 + 2 * v + 1] = bfloat16_t(o_acc[v].thread_elements()[1] / d_tot);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* cosv = cosv_all + size_t(q_idx) * (RD / 2);
    const device float* sinv = sinv_all + size_t(q_idx) * (RD / 2);
    device float* oq = oq_all + size_t(q_idx) * size_t(H * D) + size_t(hg * 8) * D;
    constexpr int TOT_BLKS = 8 * (D / 32);
    for (uint blk = sg; blk < TOT_BLKS; blk += 32) {
        const uint hh = blk / (D / 32);
        const uint d = (blk % (D / 32)) * 32 + lane;
        float v = float(qs[hh * D + d]);
        const float partner = simd_shuffle_xor(v, 1u);
        if (d >= uint(D - RD)) {
            const uint p = (d - (D - RD)) / 2;
            const float cs = cosv[p], sn = -sinv[p];
            const float a = (lane & 1u) ? partner : v, bb = (lane & 1u) ? v : partner;
            v = float(bfloat16_t((lane & 1u) ? a * sn + bb * cs : a * cs - bb * sn));
        }
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        oq[hh * D + d] = act_quant_value(v, s);
    }
"""

# Per-request kernels in a batch: request b = threadgroup_position_in_grid.y reads and writes
# its own slice (stride per buffer) and otherwise runs the single-request source unchanged.
_BATCHED_STRIDES = {
    "mix_partial": {"res": "HC * DIM", "sub": "(POST ? DIM : 0)", "post": "(POST ? HC : 0)", "comb": "(POST ? HC * HC : 0)",
                    "pre_in": "HC", "partial": "NPART * (MIX + 2)", "hout": "(POST ? HC * DIM : 0)", "xpre": "DIM"},
    "mix_final": {"partial": "NPART * (MIX + 2)", "y": "DIM", "mix_out": "MIX", "xn": "DIM", "xq": "DIM"},
    "attn_mid": {"qa": "QR", "kv": "HD", "cosv": "RD / 2", "sinv": "RD / 2",
                 "qr": "QR", "qrq": "QR", "packed": "HD + HD / 32"},
    "hc_post": {"sub": "DIM", "res": "HC * DIM", "post": "HC", "comb": "HC * HC", "out": "HC * DIM"},
}


@cache
def kernel(name, formats=()):
    """The decode kernel ``name``; kernels that read attention projections take their
    weight formats (decode_moe.weight_format) for the roles A, B (gemv pair) or W (wq_b)."""
    specs = {
        "mix_partial": (["res", "fn", "sub", "post", "comb", "pre_in"], ["partial", "hout", "xpre"], _MIX_PARTIAL),
        "mix_final": (["partial", "y", "norm_w", "scale", "base", "eps", "hc_eps"], ["mix_out", "xn", "xq"], _MIX_FINAL),
        "gemv_fp8": (["x", "wa", "sa", "ba", "wb", "sb", "bb"], ["ya", "yb"], _GEMV_FP8),
        "attn_mid": (["qa", "kv", "qnw", "kvnw", "cosv", "sinv", "eps"], ["qr", "qrq", "packed"], _ATTN_MID),
        "wqb_rope": (["x", "w", "sc", "bi", "cosv", "sinv"], ["y"], _WQB_ROPE),
        "woa": (["x", "w", "sc"], ["yq"], _WOA),
        "hc_post": (["sub", "res", "post", "comb"], ["out"], _HC_POST),
        "attn_scores": (["q", "window", "pooled", "wi", "ci", "meta", "scalep"], ["S", "BMAX"], _ATTN_SCORES),
        "attn_pv": (["window", "pooled", "wi", "ci", "meta", "S", "BMAX"], ["PV", "DEN"], _ATTN_PV),
        "o_merge": (["PV", "DEN", "BMAX", "sink", "meta", "cosv", "sinv"], ["oq"], _O_MERGE),
        "gemv_fp8_nb": (["x", "wa", "sa", "ba", "wb", "sb", "bb"], ["ya", "yb"], _GEMV_FP8_NB),
        "wqb_rope_nb": (["x", "w", "sc", "bi", "cosv", "sinv"], ["y"], _WQB_ROPE_NB),
        "woa_nb": (["x", "w", "sc"], ["yq"], _WOA_NB),
        "gemv_fp8_mma": (["x", "wa", "sa", "ba", "wb", "sb", "bb"], ["ya", "yb"], _GEMV_FP8_MMA),
        "wqb_rope_mma": (["x", "w", "sc", "bi", "cosv", "sinv"], ["y"], _WQB_ROPE_MMA),
        "woa_mma": (["x", "w", "sc"], ["yq"], _WOA_MMA),
        "attn_scores_bq": (["q_all", "window_all", "pooled_all", "wi_all", "ci_all", "meta_all", "scalep"],
                           ["S_all", "BMAX_all"], _ATTN_SCORES_B),
        "attn_pv_bq": (["window_all", "pooled_all", "wi_all", "ci_all", "meta_all", "S_all", "BMAX_all"],
                       ["PV_all", "DEN_all"], _ATTN_PV_B),
        "o_merge_bq": (["PV_all", "DEN_all", "BMAX_all", "sink", "meta_all", "cosv_all", "sinv_all"],
                       ["oq_all"], _O_MERGE_B),
        "attn_flash_verify_bq": (["q_all", "win_all", "pooled_all", "ci_all", "meta_q", "sink", "cosv_all", "sinv_all", "scalep"],
                                 ["oq_all"], _ATTN_FLASH_VERIFY_BQ),
    }
    batched = name.endswith("_b") and name[:-2] in _BATCHED_STRIDES
    base = name[:-2] if batched else name
    inputs, outputs, source = specs[base]
    if batched:
        strides = _BATCHED_STRIDES[base]
        prelude = "    const uint BROW = threadgroup_position_in_grid.y;\n" + "".join(
            f"    auto {n} = {n}_all + size_t(BROW) * size_t({strides[n]});\n" for n in inputs + outputs if n in strides)
        inputs = [n + "_all" if n in strides else n for n in inputs]
        outputs = [n + "_all" if n in strides else n for n in outputs]
        source = prelude + source
    header = _HEADER
    if base.startswith("attn_"):
        from .packed_attention import _READ

        header = _READ + "\n#include <metal_simdgroup_matrix>\n" + _HEADER + _KV_RUN
    full = "v41_decode_" + name
    if formats:
        roles = ("W",) if base.startswith("wqb") else ("A", "B")
        header = format_macros(zip(roles, formats)) + header
        full += "_" + format_tag(formats)
    return mx.fast.metal_kernel(name=full, input_names=inputs,
                                output_names=outputs, source=source, header=header)


# ---------------------------------------------------------------------------
# Metal 4 NAX High-Occupancy Kernels:
#   1. woa_bf_nax: 770-788 GB/s MXFP8 wo_a with fused act_quant (N=4..16, bit-exact)
#   2. attn_nax_v4_splitk / attn_nax_v3_splitk + attn_nax_merge:
#      Bit-exact Split-K Shared-KV NAX CSA2 attention supporting both linear
#      win_shared (WIS=0) and PCTree win_idx gather (WIS=1) without window copies.
# ---------------------------------------------------------------------------

_NAX_LAYER_HDR = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline float v41l_act_scale_f(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
inline float v41l_round_e4m3_f(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}
inline float v41l_act_quant_val(float x, float s) {
    return float(bfloat(v41l_round_e4m3_f(clamp(x / s, -448.0f, 448.0f)) * s));
}
inline float v41l_rounded_fp8(uchar code) {
    const uint a = code & 127u, e = a >> 3, m = a & 7u;
    const float v = e == 0 ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (code & 128u) ? -v : v;
}
inline void v41l_fp8_dec4(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}
inline float v41l_scale_fp8_f1(float v, uchar sc_u8) {
    if (__builtin_expect(sc_u8 >= 1u && sc_u8 <= 246u, 1)) {
        return v * as_type<float>(uint(sc_u8 + 8u) << 23);
    }
    return (sc_u8 == 255u) ? NAN : metal::ldexp(v * 256.0f, int(sc_u8) - 127);
}
inline float2 v41l_scale_fp8_f2(float2 v, uchar sc_u8) {
    if (__builtin_expect(sc_u8 >= 1u && sc_u8 <= 246u, 1)) {
        return v * as_type<float>(uint(sc_u8 + 8u) << 23);
    }
    return (sc_u8 == 255u) ? float2(NAN) : metal::ldexp(v * 256.0f, int(sc_u8) - 127);
}
inline void v41l_fp4_dec8(uint p, thread float* v) {
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
inline void v41l_decode_kv_8dims(
    const device uchar* window,
    const device uchar* pooled,
    int row,
    int d_start,
    bool compressed,
    threadgroup bfloat* dst8) {
    if (row < 0) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) dst8[j] = bfloat(0.0f);
        return;
    }
    if (compressed) {
        const size_t base = size_t(row) * 288ul;
        const float sc = v41l_rounded_fp8(pooled[base + 256 + (d_start >> 4)]) * 0x1p14f;
        const uint c = *(const device uint*)(pooled + base + (d_start >> 1));
        float v[8];
        v41l_fp4_dec8(c, v);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) dst8[j] = bfloat(v[j] * sc);
    } else {
        const size_t base = size_t(row) * 528ul;
        const uchar sc_u8 = window[base + 512 + (d_start >> 5)];
        const device uint* cp = (const device uint*)(window + base + d_start);
        float v0[4], v1[4];
        v41l_fp8_dec4(cp[0], v0);
        v41l_fp8_dec4(cp[1], v1);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            dst8[j]     = bfloat(v41l_scale_fp8_f1(v0[j], sc_u8));
            dst8[j + 4] = bfloat(v41l_scale_fp8_f1(v1[j], sc_u8));
        }
    }
}
inline void v41l_decode_kv_8dims_vec(
    const device uchar* window,
    const device uchar* pooled,
    int row,
    int d_start,
    bool compressed,
    threadgroup bfloat* dst8) {
    if (row < 0) {
        *(threadgroup uint4*)(dst8) = uint4(0u);
        return;
    }
    if (compressed) {
        const size_t base = size_t(row) * 288ul;
        const float sc = v41l_rounded_fp8(pooled[base + 256 + (d_start >> 4)]) * 0x1p14f;
        const uint c = *(const device uint*)(pooled + base + (d_start >> 1));
        bfloat out_b[8];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const uint q = c >> (4 * j);
            const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9))) * sc;
            out_b[j]     = bfloat(f.x);
            out_b[j + 4] = bfloat(f.y);
        }
        *(threadgroup packed_bfloat4*)(dst8)     = packed_bfloat4(out_b[0], out_b[1], out_b[2], out_b[3]);
        *(threadgroup packed_bfloat4*)(dst8 + 4) = packed_bfloat4(out_b[4], out_b[5], out_b[6], out_b[7]);
    } else {
        const size_t base = size_t(row) * 528ul;
        const uchar sc_u8 = window[base + 512 + (d_start >> 5)];
        const uint2 c01 = *(const device uint2*)(window + base + d_start);
        const uint p0 = c01.x, p1 = c01.y;
        const float2 f02 = v41l_scale_fp8_f2(float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))), sc_u8);
        const uint q0 = p0 >> 8;
        const float2 f13 = v41l_scale_fp8_f2(float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))), sc_u8);
        const float2 f46 = v41l_scale_fp8_f2(float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))), sc_u8);
        const uint q1 = p1 >> 8;
        const float2 f57 = v41l_scale_fp8_f2(float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))), sc_u8);
        *(threadgroup packed_bfloat4*)(dst8)     = packed_bfloat4(bfloat(f02.x), bfloat(f13.x), bfloat(f02.y), bfloat(f13.y));
        *(threadgroup packed_bfloat4*)(dst8 + 4) = packed_bfloat4(bfloat(f46.x), bfloat(f57.x), bfloat(f46.y), bfloat(f57.y));
    }
}
inline void v41l_decode_cmp_32dims(
    const device uchar* pooled,
    int row,
    int d_start,
    threadgroup bfloat* dst32) {
    if (row < 0) {
        *(threadgroup uint4*)(dst32 + 0)  = uint4(0u);
        *(threadgroup uint4*)(dst32 + 8)  = uint4(0u);
        *(threadgroup uint4*)(dst32 + 16) = uint4(0u);
        *(threadgroup uint4*)(dst32 + 24) = uint4(0u);
        return;
    }
    const size_t base = size_t(row) * 288ul;
    const uint4 c4 = *(const device uint4*)(pooled + base + size_t(d_start >> 1));
    const ushort s2 = *(const device ushort*)(pooled + base + 256ul + size_t(d_start >> 4));
    const float sc0 = v41l_rounded_fp8(uchar(s2 & 0xFFu)) * 0x1p14f;
    const float sc1 = v41l_rounded_fp8(uchar(s2 >> 8))    * 0x1p14f;
    const uint cs[4] = {c4.x, c4.y, c4.z, c4.w};
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        const float sc = (k < 2) ? sc0 : sc1;
        const uint c = cs[k];
        bfloat out_b[8];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const uint q = c >> (4 * j);
            const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9))) * sc;
            out_b[j]     = bfloat(f.x);
            out_b[j + 4] = bfloat(f.y);
        }
        *(threadgroup packed_bfloat4*)(dst32 + k * 8 + 0) = packed_bfloat4(out_b[0], out_b[1], out_b[2], out_b[3]);
        *(threadgroup packed_bfloat4*)(dst32 + k * 8 + 4) = packed_bfloat4(out_b[4], out_b[5], out_b[6], out_b[7]);
    }
}
inline void v41l_decode_win_32dims(
    const device uchar* window,
    int row,
    int d_start,
    threadgroup bfloat* dst32) {
    if (row < 0) {
        *(threadgroup uint4*)(dst32 + 0)  = uint4(0u);
        *(threadgroup uint4*)(dst32 + 8)  = uint4(0u);
        *(threadgroup uint4*)(dst32 + 16) = uint4(0u);
        *(threadgroup uint4*)(dst32 + 24) = uint4(0u);
        return;
    }
    const size_t base = size_t(row) * 528ul;
    const uchar sc_u8 = window[base + 512ul + size_t(d_start >> 5)];
    const uint4 p0 = *(const device uint4*)(window + base + size_t(d_start));
    const uint4 p1 = *(const device uint4*)(window + base + size_t(d_start) + 16ul);
    const uint ps[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    #pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) {
        const uint p = ps[k];
        const float2 f02 = v41l_scale_fp8_f2(float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7))), sc_u8);
        const uint q = p >> 8;
        const float2 f13 = v41l_scale_fp8_f2(float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7))), sc_u8);
        *(threadgroup packed_bfloat4*)(dst32 + k * 4) = packed_bfloat4(bfloat(f02.x), bfloat(f13.x), bfloat(f02.y), bfloat(f13.y));
    }
}
inline void v41l_decode_kv_32dims(
    const device uchar* window,
    const device uchar* pooled,
    int row,
    int d_start,
    bool compressed,
    threadgroup bfloat* dst32) {
    if (compressed) v41l_decode_cmp_32dims(pooled, row, d_start, dst32);
    else            v41l_decode_win_32dims(window, row, d_start, dst32);
}
"""

_WOA_BF_NAX_SRC = r"""
constexpr int NG = K / 32;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint tg   = threadgroup_position_in_grid.x;
const uint row0 = tg * 32u;
const uint grp  = row0 / uint(R);

threadgroup bfloat w_tg[KS * 32 * 32];
threadgroup bfloat x_tg[KS * 16 * 32];

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

threadgroup bfloat* x_sg = x_tg + sg * (16 * 32);
threadgroup bfloat* w_sg = w_tg + sg * (32 * 32);
auto tX = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 16>, metal::tensor_inline>(
    x_sg, metal::extents<int, 32, 16>());
auto tW = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 32>, metal::tensor_inline>(
    w_sg, metal::extents<int, 32, 32>());

auto acc = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
}

const device uint*  w_u32   = w + size_t(row0) * size_t(K / 4);
const device uchar* ws_base = ws + size_t(row0) * size_t(NG);
const uint x_grp_off = grp * uint(K);

const uint g_start = (sg * uint(NG)) / uint(KS);
const uint g_end   = ((sg + 1u) * uint(NG)) / uint(KS);

const uint lr = lane >> 2;
const uint lc = (lane & 3u) * 2u;
const uint xr = lane >> 3;
const uint xc = (lane & 7u) * 4u;

for (uint g = g_start; g < g_end; ++g) {
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 16u; r4 += 4u) {
        const uint rr = r4 + xr;
        *(threadgroup uint2*)(x_sg + rr * 32u + xc) = (rr < uint(NB))
            ? *(const device uint2*)(x_bf16 + size_t(rr) * size_t(G * K) + size_t(x_grp_off + g * 32u + xc))
            : uint2(0u, 0u);
    }
    #pragma clang loop unroll(full)
    for (uint r8 = 0; r8 < 32u; r8 += 8u) {
        const uint rr = r8 + lr;
        const uchar sc_u8 = ws_base[size_t(rr) * size_t(NG) + size_t(g)];
        const device uint* wp = w_u32 + size_t(rr) * size_t(K / 4) + size_t(g * 8u + lc);
        const uint p0 = wp[0];
        const uint p1 = wp[1];
        const float2 f02 = v41l_scale_fp8_f2(float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))), sc_u8);
        const uint q0 = p0 >> 8;
        const float2 f13 = v41l_scale_fp8_f2(float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))), sc_u8);
        const float2 f46 = v41l_scale_fp8_f2(float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))), sc_u8);
        const uint q1 = p1 >> 8;
        const float2 f57 = v41l_scale_fp8_f2(float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))), sc_u8);
        threadgroup bfloat* dst = w_sg + rr * 32u + lc * 4u;
        dst[0] = bfloat(f02.x); dst[1] = bfloat(f13.x); dst[2] = bfloat(f02.y); dst[3] = bfloat(f13.y);
        dst[4] = bfloat(f46.x); dst[5] = bfloat(f57.x); dst[6] = bfloat(f46.y); dst[7] = bfloat(f57.y);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tX, tW, acc);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float* red = reinterpret_cast<threadgroup float*>(w_tg);
threadgroup float* r_sg = red + sg * (16 * 32);
#pragma clang loop unroll(full)
for (uint i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        if (idx[1] < uint(NB)) r_sg[idx[1] * 32u + idx[0]] = acc[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint r = sg; r < uint(NB); r += uint(KS)) {
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < uint(KS); ++s) sum += red[s * (16 * 32) + r * 32u + lane];
    const float y = float(bfloat(sum));
    const float sc = v41l_act_scale_f(max(simd_max(abs(y)), 1e-4f));
    yq[size_t(r) * size_t(G * R) + size_t(row0 + lane)] = v41l_act_quant_val(y, sc);
}
"""

_ATTN_NAX_V4_SPLITK_SRC = r"""
constexpr int BK = 16;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;

const uint xid   = threadgroup_position_in_grid.x;
const uint hg    = xid & 3u;
const uint blk   = xid >> 2;
const uint q_idx = threadgroup_position_in_grid.y;

const int W_LEN = meta_q[q_idx * 7 + 0];
const int C_LEN = meta_q[q_idx * 7 + 1];
const int NC    = meta_q[q_idx * 7 + 2];
const int POFF  = meta_q[q_idx * 7 + 3];
const int W_OFF = meta_q[q_idx * 7 + 4];
const int CMAX  = meta_q[q_idx * 7 + 5];
const int NB    = meta_q[q_idx * 7 + 6];
const int count = W_LEN + C_LEN;

const int split_start = int(blk) * SPLIT_KEYS;
const int split_end   = min(split_start + SPLIT_KEYS, count);

if (split_start >= count) {
    if (sg == 0u && lane < 16u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(hg * 16u + lane)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = -1e30f;
        den_out[idx_hb] = 0.0f;
    }
    return;
}

const device bfloat* q_base = q_all + size_t(q_idx) * size_t(H * 512) + size_t(hg * 16u) * 512;
const device uchar* window = win_all + (WIS ? 0ul : size_t(W_OFF) * 528ul);
const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;
const device int* wi = wi_all + (WIS ? size_t(q_idx) * size_t(W_LEN) : 0ul);
const device int* ci = ci_all + size_t(q_idx) * size_t(CMAX);
const float scale = scalep[0];

threadgroup bfloat kv_tg[8 * BK * 64];
threadgroup float  dots_tg[8 * 16 * 16];
threadgroup bfloat prob_tg[16 * 16];
threadgroup float  m_run[16];
threadgroup float  den_run[16];
threadgroup float  corr_tg[16];
threadgroup int    rowidx[BK];
threadgroup uchar  iscomp[BK];

if (tid < 16u) {
    m_run[tid] = -1e30f;
    den_run[tid] = 0.0f;
}

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    16, 16, 64, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> op_qk;

constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 16, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

auto tQ = metal::tensor<device bfloat, metal::extents<int, 512, 16>, metal::tensor_inline>(
    const_cast<device bfloat*>(q_base + sg * 64u), metal::extents<int, 512, 16>());
auto sQ = tQ.slice<64, 16>(0, 0);

threadgroup bfloat* kv_sg = kv_tg + sg * (BK * 64);
auto tKV = metal::tensor<threadgroup bfloat, metal::extents<int, 64, BK>, metal::tensor_inline>(
    kv_sg, metal::extents<int, 64, BK>());
auto tP = metal::tensor<threadgroup bfloat, metal::extents<int, 16, 16>, metal::tensor_inline>(
    prob_tg, metal::extents<int, 16, 16>());

auto ct_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < ct_o.get_capacity(); ++i) {
    if (ct_o.is_valid_element(i)) ct_o[i] = 0.0f;
}

threadgroup_barrier(mem_flags::mem_threadgroup);

const int d_sg = int(sg) * 64;
const int lane_r = int(lane >> 3);
const int lane_c = int(lane & 7u) * 8;

for (int j0 = split_start; j0 < split_end; j0 += BK) {
    if (tid < uint(BK)) {
        const int j = j0 + int(tid);
        const bool cmp = j >= W_LEN;
        int row = -1;
        if (j < split_end) {
            if (cmp) {
                const int r_c = ci[j - W_LEN];
                row = (r_c >= 0 && r_c < NC) ? r_c : -1;
            } else {
                const int r_w = WIS ? wi[j] : j;
                row = (r_w >= 0) ? r_w : -1;
            }
        }
        rowidx[tid] = row;
        iscomp[tid] = cmp ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int r4 = 0; r4 < BK; r4 += 4) {
        const int r = r4 + lane_r;
        v41l_decode_kv_8dims(window, pooled, rowidx[r], d_sg + lane_c, iscomp[r] != 0, kv_sg + r * 64 + lane_c);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(sQ), decltype(tKV), float>();
    op_qk.run(sQ, tKV, ct_s);

    threadgroup float* d_out = dots_tg + sg * 256;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_s.get_capacity(); ++i) {
        if (ct_s.is_valid_element(i)) {
            auto idx = ct_s.get_multidimensional_index(i);
            d_out[idx[1] * 16 + idx[0]] = ct_s[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint h_loc = sg * 2u + (lane >> 4);
        const uint k_loc = lane & 15u;
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s_i = 0; s_i < 8u; ++s_i) {
            sum += dots_tg[s_i * 256 + h_loc * 16 + k_loc];
        }
        const float sv = (rowidx[k_loc] >= 0) ? (sum * scale) : -INFINITY;
        float bmax = sv;
        bmax = max(bmax, simd_shuffle_xor(bmax, 8u));
        bmax = max(bmax, simd_shuffle_xor(bmax, 4u));
        bmax = max(bmax, simd_shuffle_xor(bmax, 2u));
        bmax = max(bmax, simd_shuffle_xor(bmax, 1u));

        const float m_old = m_run[h_loc];
        const float nm = max(m_old, bmax);
        const float corr = exp(m_old - nm);
        const float p = (rowidx[k_loc] >= 0) ? exp(sv - nm) : 0.0f;
        prob_tg[h_loc * 16 + k_loc] = bfloat(p);

        float psum = p;
        psum += simd_shuffle_xor(psum, 8u);
        psum += simd_shuffle_xor(psum, 4u);
        psum += simd_shuffle_xor(psum, 2u);
        psum += simd_shuffle_xor(psum, 1u);

        if (k_loc == 0u) {
            den_run[h_loc] = den_run[h_loc] * corr + psum;
            m_run[h_loc] = nm;
            corr_tg[h_loc] = corr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            ct_o[i] *= corr_tg[idx[1]];
        }
    }
    op_pv.run(tP, tKV, ct_o);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#pragma clang loop unroll(full)
for (uint i = 0; i < ct_o.get_capacity(); ++i) {
    if (ct_o.is_valid_element(i)) {
        auto idx = ct_o.get_multidimensional_index(i);
        kv_sg[idx[1] * 64 + idx[0]] = bfloat(ct_o[i]);
    }
}
simdgroup_barrier(mem_flags::mem_threadgroup);

const uint sr = lane >> 3;
const uint sc = (lane & 7u) * 8u;
#pragma clang loop unroll(full)
for (uint r4 = 0; r4 < 16u; r4 += 4u) {
    const uint h_loc = r4 + sr;
    const size_t off = ((size_t(q_idx) * size_t(H) + size_t(hg * 16u + h_loc)) * size_t(NB) + size_t(blk)) * 512ul + size_t(d_sg + sc);
    *(device uint4*)(pv_out + off) = *(threadgroup uint4*)(kv_sg + h_loc * 64 + sc);
}
if (sg == 0u && lane < 16u) {
    const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(hg * 16u + lane)) * size_t(NB) + size_t(blk);
    bm_out[idx_hb] = m_run[lane];
    den_out[idx_hb] = den_run[lane];
}
"""

_ATTN_NAX_V3_SPLITK_SRC = r"""
constexpr int BK = 64;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;

const uint blk   = threadgroup_position_in_grid.x;
const uint q_idx = threadgroup_position_in_grid.y;

const int W_LEN = meta_q[q_idx * 7 + 0];
const int C_LEN = meta_q[q_idx * 7 + 1];
const int NC    = meta_q[q_idx * 7 + 2];
const int POFF  = meta_q[q_idx * 7 + 3];
const int W_OFF = meta_q[q_idx * 7 + 4];
const int CMAX  = meta_q[q_idx * 7 + 5];
const int NB    = meta_q[q_idx * 7 + 6];
const int count = W_LEN + C_LEN;
const int base_j = int(blk) * BK;
const uint h0_sg = sg * 16u;

if (base_j >= count) {
    if (lane < 16u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + lane)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = -1e30f;
        den_out[idx_hb] = 0.0f;
    }
    return;
}

const device bfloat* q_sg = q_all + size_t(q_idx) * size_t(H * 512) + size_t(h0_sg) * 512;
const device uchar* window = win_all + (WIS ? 0ul : size_t(W_OFF) * 528ul);
const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;
const device int* wi = wi_all + (WIS ? size_t(q_idx) * size_t(W_LEN) : 0ul);
const device int* ci = ci_all + size_t(q_idx) * size_t(CMAX);
const float scale = scalep[0];

threadgroup bfloat kv_tg[64 * 64];
threadgroup float  s_tg[64 * 64];
threadgroup int    rowidx[64];
threadgroup uchar  iscomp[64];

if (tid < 64u) {
    const int j = base_j + int(tid);
    const bool cmp = j >= W_LEN;
    int row = -1;
    if (j < count) {
        if (cmp) {
            const int r_c = ci[j - W_LEN];
            row = (r_c >= 0 && r_c < NC) ? r_c : -1;
        } else {
            const int r_w = WIS ? wi[j] : j;
            row = (r_w >= 0) ? r_w : -1;
        }
    }
    rowidx[tid] = row;
    iscomp[tid] = cmp ? 1 : 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> op_qk;

auto tQ = metal::tensor<device bfloat, metal::extents<int, 512, 16>, metal::tensor_inline>(
    const_cast<device bfloat*>(q_sg), metal::extents<int, 512, 16>());
auto tKV = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(
    kv_tg, metal::extents<int, 64, 64>());

auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ.slice<64, 16>(0, 0)), decltype(tKV), float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < ct_s.get_capacity(); ++i) {
    if (ct_s.is_valid_element(i)) ct_s[i] = 0.0f;
}

// Wave 34: 2 threads/row (32 dims/thread, uint4 coalesced + specialized all_cmp/all_win, 0.0e+00 bit-exact)
const int t_row = int(tid >> 1);
const int t_col = int(tid & 1u) * 32;
const int  my_row = rowidx[t_row];
const bool my_cmp = (iscomp[t_row] != 0);
const bool all_cmp = (base_j >= W_LEN);
const bool all_win = (base_j + 64 <= W_LEN);

for (int d0 = 0; d0 < 512; d0 += 64) {
    if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row, d0 + t_col, kv_tg + t_row * 64 + t_col);
    else if (all_win) v41l_decode_win_32dims(window, my_row, d0 + t_col, kv_tg + t_row * 64 + t_col);
    else              v41l_decode_kv_32dims(window, pooled, my_row, d0 + t_col, my_cmp, kv_tg + t_row * 64 + t_col);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ROPE_Q && d0 == 448) {
        threadgroup bfloat* q_rope_sg = reinterpret_cast<threadgroup bfloat*>(s_tg + sg * 16 * 64);
        const device float* cosv = cosv_all + size_t(q_idx) * 32ul;
        const device float* sinv = sinv_all + size_t(q_idx) * 32ul;
        const float cs = cosv[lane];
        const float sn = sinv[lane];
        #pragma clang loop unroll(full)
        for (int h_loc = 0; h_loc < 16; ++h_loc) {
            const device bfloat* qp = q_sg + size_t(h_loc) * 512ul + 448ul + size_t(lane) * 2ul;
            const float a = float(qp[0]);
            const float b = float(qp[1]);
            q_rope_sg[h_loc * 64 + int(lane) * 2 + 0] = bfloat(a * cs - b * sn);
            q_rope_sg[h_loc * 64 + int(lane) * 2 + 1] = bfloat(a * sn + b * cs);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto sQ_rope = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
            q_rope_sg, metal::extents<int, 64, 16>());
        op_qk.run(sQ_rope, tKV, ct_s);
    } else {
        auto sQ = tQ.slice<64, 16>(d0, 0);
        op_qk.run(sQ, tKV, ct_s);
    }
    if (d0 < 448) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

threadgroup float*  s_sg = s_tg + sg * 16 * 64;
threadgroup bfloat* p_sg = reinterpret_cast<threadgroup bfloat*>(s_sg);

auto tS_sg = metal::tensor<threadgroup float, metal::extents<int, 64, 16>, metal::tensor_inline>(
    s_sg, metal::extents<int, 64, 16>());
ct_s.store(tS_sg);
simdgroup_barrier(mem_flags::mem_threadgroup);

const bool v0 = (rowidx[lane] >= 0);
const bool v1 = (rowidx[lane + 32] >= 0);
for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
    const float sv0 = v0 ? (s_sg[h_loc * 64 + lane] * scale) : -INFINITY;
    const float sv1 = v1 ? (s_sg[h_loc * 64 + lane + 32] * scale) : -INFINITY;
    const float bm = simd_max(max(sv0, sv1));
    const float e0 = v0 ? exp(sv0 - bm) : 0.0f;
    const float e1 = v1 ? exp(sv1 - bm) : 0.0f;
    const float den = simd_sum(e0 + e1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    p_sg[h_loc * 64 + lane]      = bfloat(e0);
    p_sg[h_loc * 64 + lane + 32] = bfloat(e1);
    if (lane == 0u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = bm;
        den_out[idx_hb] = den;
    }
}
simdgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

auto tP = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
    p_sg, metal::extents<int, 64, 16>());
threadgroup bfloat* o_stage = p_sg + 16 * 64;

for (int d0 = 448; d0 >= 0; d0 -= 64) {
    if (d0 < 448) {
        if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else if (all_win) v41l_decode_win_32dims(window, my_row, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else              v41l_decode_kv_32dims(window, pooled, my_row, d0 + t_col, my_cmp, kv_tg + t_row * 64 + t_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto ct_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    op_pv.run(tP, tKV, ct_o);

    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            o_stage[idx[1] * 64 + idx[0]] = bfloat(ct_o[i]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = lane >> 3;
    const uint sc = (lane & 7u) * 8u;
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 16u; r4 += 4u) {
        const uint h_loc = r4 + sr;
        const size_t off = ((size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk)) * 512ul + size_t(d0 + sc);
        *(device uint4*)(pv_out + off) = *(threadgroup uint4*)(o_stage + h_loc * 64 + sc);
    }
    if (d0 > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_ATTN_NAX_MERGE_SRC = r"""
// Wave 11: Coalesced 1-TG-per-head Merge V2 (uint2 loads, 1x exp per head in w_tg[128],
// in-register inverse RoPE, 8-lane simd_shuffle_xor group-32 act_quant).
// Grid: (H * 128, tn, 1), threadgroup: (128, 1, 1).
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint h     = threadgroup_position_in_grid.x;
const uint q_idx = threadgroup_position_in_grid.y;

const int W_LEN = meta_q[q_idx * 7 + 0];
const int C_LEN = meta_q[q_idx * 7 + 1];
const int NB    = meta_q[q_idx * 7 + 6];
const int nb    = (W_LEN + C_LEN + SPLIT_KEYS - 1) / SPLIT_KEYS;

const size_t hb_base = (size_t(q_idx) * size_t(H) + size_t(h)) * size_t(NB);

threadgroup float w_tg[128];
threadgroup float m_tg;
threadgroup float inv_den_tg;

if (sg == 0u) {
    const float sk_v = float(sink[h]);
    float m_loc = (lane == 0u) ? sk_v : -INFINITY;
    for (int b = int(lane); b < nb; b += 32) {
        m_loc = max(m_loc, bm_in[hb_base + size_t(b)]);
    }
    const float m = simd_max(m_loc);
    float den_loc = (lane == 0u) ? exp(sk_v - m) : 0.0f;
    for (int b = int(lane); b < nb; b += 32) {
        const float w = exp(bm_in[hb_base + size_t(b)] - m);
        if (b < 128) w_tg[b] = w;
        den_loc += den_in[hb_base + size_t(b)] * w;
    }
    const float den = simd_sum(den_loc);
    if (lane == 0u) {
        m_tg = m;
        inv_den_tg = 1.0f / den;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint d0 = tid * 4u;
float4 acc = float4(0.0f);
const device bfloat* pv_base = pv_in + hb_base * 512ul + size_t(d0);
if (nb <= 128) {
    for (int b = 0; b < nb; ++b) {
        const float w = w_tg[b];
        const bfloat4 pv = as_type<bfloat4>(*(const device uint2*)(pv_base + size_t(b) * 512ul));
        acc = fma(float4(pv), float4(w), acc);
    }
} else {
    const float m = m_tg;
    for (int b = 0; b < nb; ++b) {
        const float w = exp(bm_in[hb_base + size_t(b)] - m);
        const bfloat4 pv = as_type<bfloat4>(*(const device uint2*)(pv_base + size_t(b) * 512ul));
        acc = fma(float4(pv), float4(w), acc);
    }
}
const float inv_den = inv_den_tg;
float4 v = float4(bfloat4(acc * inv_den));

if (d0 >= 448u) {
    const uint p0 = (d0 - 448u) >> 1;
    const device float* cosv = cosv_all + size_t(q_idx) * 32ul;
    const device float* sinv = sinv_all + size_t(q_idx) * 32ul;
    const float c0 = cosv[p0],     s0 = -sinv[p0];
    const float c1 = cosv[p0 + 1], s1 = -sinv[p0 + 1];
    const float x0 = v.x, x1 = v.y, x2 = v.z, x3 = v.w;
    v.x = float(bfloat(x0 * c0 - x1 * s0));
    v.y = float(bfloat(x0 * s0 + x1 * c0));
    v.z = float(bfloat(x2 * c1 - x3 * s1));
    v.w = float(bfloat(x2 * s1 + x3 * c1));
}

float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
amax = max(amax, simd_shuffle_xor(amax, 1u));
amax = max(amax, simd_shuffle_xor(amax, 2u));
amax = max(amax, simd_shuffle_xor(amax, 4u));
const float sc_q = v41l_act_scale_f(max(amax, 1e-4f));

const float q0 = v41l_act_quant_val(v.x, sc_q);
const float q1 = v41l_act_quant_val(v.y, sc_q);
const float q2 = v41l_act_quant_val(v.z, sc_q);
const float q3 = v41l_act_quant_val(v.w, sc_q);
const size_t out_off = size_t(q_idx) * size_t(H * 512) + size_t(h) * 512ul + size_t(d0);
*(device float4*)(oq_out + out_off) = float4(q0, q1, q2, q3);
"""


@cache
def woa_bf_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_woa_bf_nax",
        input_names=["x_bf16", "w", "ws"],
        output_names=["yq"],
        header=_NAX_LAYER_HDR,
        source=_WOA_BF_NAX_SRC,
    )


@cache
def woa_bf_nax_bf16_kernel():
    src = _WOA_BF_NAX_SRC.replace(
        "yq[size_t(r) * size_t(G * R) + size_t(row0 + lane)] = v41l_act_quant_val(y, sc);",
        "yq[size_t(r) * size_t(G * R) + size_t(row0 + lane)] = bfloat(v41l_act_quant_val(y, sc));",
    )
    return mx.fast.metal_kernel(
        name="v41_woa_bf_nax_bf16",
        input_names=["x_bf16", "w", "ws"],
        output_names=["yq"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


_WOA_MT_NAX_BF16_SRC = r"""
constexpr int NG = K / 32;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint tg   = threadgroup_position_in_grid.x;
const uint row0 = tg * 32u;
const uint grp  = row0 / uint(R);
const uint nb   = uint(x_bf16_shape[0]);

threadgroup bfloat w_tg[KS * 32 * 32];
threadgroup bfloat x_tg[KS * 16 * 32];

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

threadgroup bfloat* x_sg = x_tg + sg * (16 * 32);
threadgroup bfloat* w_sg = w_tg + sg * (32 * 32);
auto tX = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 16>, metal::tensor_inline>(
    x_sg, metal::extents<int, 32, 16>());
auto tW = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 32>, metal::tensor_inline>(
    w_sg, metal::extents<int, 32, 32>());

auto acc0 = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
auto acc1 = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
auto acc2 = op.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < acc0.get_capacity(); ++i) {
    if (acc0.is_valid_element(i)) {
        acc0[i] = 0.0f;
        if (MT >= 2) acc1[i] = 0.0f;
        if (MT >= 3) acc2[i] = 0.0f;
    }
}

const device uint*  w_u32   = w + size_t(row0) * size_t(K / 4);
const device uchar* ws_base = ws + size_t(row0) * size_t(NG);
const uint x_grp_off = grp * uint(K);

const uint g_start = (sg * uint(NG)) / uint(KS);
const uint g_end   = ((sg + 1u) * uint(NG)) / uint(KS);

const uint lr = lane >> 2;
const uint lc = (lane & 3u) * 2u;
const uint xr = lane >> 3;
const uint xc = (lane & 7u) * 4u;

for (uint g = g_start; g < g_end; ++g) {
    #pragma clang loop unroll(full)
    for (uint r8 = 0; r8 < 32u; r8 += 8u) {
        const uint rr = r8 + lr;
        const uchar sc_u8 = ws_base[size_t(rr) * size_t(NG) + size_t(g)];
        const device uint* wp = w_u32 + size_t(rr) * size_t(K / 4) + size_t(g * 8u + lc);
        const uint p0 = wp[0];
        const uint p1 = wp[1];
        const float2 f02 = v41l_scale_fp8_f2(float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))), sc_u8);
        const uint q0 = p0 >> 8;
        const float2 f13 = v41l_scale_fp8_f2(float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))), sc_u8);
        const float2 f46 = v41l_scale_fp8_f2(float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))), sc_u8);
        const uint q1 = p1 >> 8;
        const float2 f57 = v41l_scale_fp8_f2(float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))), sc_u8);
        threadgroup bfloat* dst = w_sg + rr * 32u + lc * 4u;
        dst[0] = bfloat(f02.x); dst[1] = bfloat(f13.x); dst[2] = bfloat(f02.y); dst[3] = bfloat(f13.y);
        dst[4] = bfloat(f46.x); dst[5] = bfloat(f57.x); dst[6] = bfloat(f46.y); dst[7] = bfloat(f57.y);
    }
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 16u; r4 += 4u) {
        const uint rr = r4 + xr;
        *(threadgroup uint2*)(x_sg + rr * 32u + xc) = (rr < nb)
            ? *(const device uint2*)(x_bf16 + size_t(rr) * size_t(G * K) + size_t(x_grp_off + g * 32u + xc))
            : uint2(0u, 0u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tX, tW, acc0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (MT >= 2) {
        #pragma clang loop unroll(full)
        for (uint r4 = 0; r4 < 16u; r4 += 4u) {
            const uint rr = r4 + xr;
            const uint row_b = 16u + rr;
            *(threadgroup uint2*)(x_sg + rr * 32u + xc) = (row_b < nb)
                ? *(const device uint2*)(x_bf16 + size_t(row_b) * size_t(G * K) + size_t(x_grp_off + g * 32u + xc))
                : uint2(0u, 0u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, acc1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (MT >= 3) {
        #pragma clang loop unroll(full)
        for (uint r4 = 0; r4 < 16u; r4 += 4u) {
            const uint rr = r4 + xr;
            const uint row_b = 32u + rr;
            *(threadgroup uint2*)(x_sg + rr * 32u + xc) = (row_b < nb)
                ? *(const device uint2*)(x_bf16 + size_t(row_b) * size_t(G * K) + size_t(x_grp_off + g * 32u + xc))
                : uint2(0u, 0u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, acc2);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float* red = reinterpret_cast<threadgroup float*>(w_tg);
threadgroup float* r_sg = red + sg * (16 * 32);
for (uint mt = 0; mt < uint(MT); ++mt) {
    const uint row_b0 = mt * 16u;
    const uint nb_loc = (row_b0 < nb) ? min(16u, nb - row_b0) : 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            auto idx = acc0.get_multidimensional_index(i);
            if (idx[1] < nb_loc) {
                r_sg[idx[1] * 32u + idx[0]] = (mt == 0u) ? acc0[i] : ((mt == 1u) ? acc1[i] : acc2[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < nb_loc; r += uint(KS)) {
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < uint(KS); ++s) sum += red[s * (16 * 32) + r * 32u + lane];
        const float y = float(bfloat(sum));
        const float sc = v41l_act_scale_f(max(simd_max(abs(y)), 1e-4f));
        yq[size_t(row_b0 + r) * size_t(G * R) + size_t(row0 + lane)] = bfloat(v41l_act_quant_val(y, sc));
    }
    if (mt + 1u < uint(MT)) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@cache
def woa_mt_nax_bf16_kernel():
    return mx.fast.metal_kernel(
        name="v41_woa_mt_nax_bf16",
        input_names=["x_bf16", "w", "ws"],
        output_names=["yq"],
        header=_NAX_LAYER_HDR,
        source=_WOA_MT_NAX_BF16_SRC,
    )


@cache
def attn_nax_v4_splitk_kernel():
    return mx.fast.metal_kernel(
        name="v41_attn_nax_v4_splitk",
        input_names=["q_all", "win_all", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep"],
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=_ATTN_NAX_V4_SPLITK_SRC,
    )


@cache
def attn_nax_v3_splitk_kernel(win_tail: bool = False):
    src = _ATTN_NAX_V3_SPLITK_SRC
    in_names = ["q_all", "win_all", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = "v41_attn_nax_v3_splitk"
    if win_tail:
        src = _apply_win_tail_overlay(src, "splitk")
        in_names = ["q_all", "win_all", "win_pk", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


_ATTN_NAX_V3_BK32_SRC = r"""
constexpr int BK = 32;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;

const uint blk   = threadgroup_position_in_grid.x;
const uint q_idx = threadgroup_position_in_grid.y;

const int W_LEN = meta_q[q_idx * 7 + 0];
const int C_LEN = meta_q[q_idx * 7 + 1];
const int NC    = meta_q[q_idx * 7 + 2];
const int POFF  = meta_q[q_idx * 7 + 3];
const int W_OFF = meta_q[q_idx * 7 + 4];
const int CMAX  = meta_q[q_idx * 7 + 5];
const int NB    = meta_q[q_idx * 7 + 6];
const int count = W_LEN + C_LEN;
const int base_j = int(blk) * BK;
const uint h0_sg = sg * 16u;

if (base_j >= count) {
    if (lane < 16u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + lane)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = -1e30f;
        den_out[idx_hb] = 0.0f;
    }
    return;
}

const device bfloat* q_sg = q_all + size_t(q_idx) * size_t(H * 512) + size_t(h0_sg) * 512;
const device uchar* window = win_all + (WIS ? 0ul : size_t(W_OFF) * 528ul);
const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;
const size_t wi_base = WIS ? size_t(q_idx) * size_t(W_LEN) : 0ul;
const device int* ci = ci_all + size_t(q_idx) * size_t(CMAX);
const float scale = scalep[0];

threadgroup bfloat kv_tg[32 * 64];
threadgroup float  s_tg[64 * 32];
threadgroup bfloat o_tg[4 * 16 * 64];
threadgroup int    rowidx[32];
threadgroup uchar  iscomp[32];

if (tid < 32u) {
    const int j = base_j + int(tid);
    const bool cmp = j >= W_LEN;
    int row = -1;
    if (j < count) {
        if (cmp) {
            const int r_c = ci[j - W_LEN];
            row = (r_c >= 0 && r_c < NC) ? r_c : -1;
        } else {
            const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;
            row = (r_w >= 0) ? r_w : -1;
        }
    }
    rowidx[tid] = row;
    iscomp[tid] = cmp ? 1 : 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 64, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> op_qk;

auto tQ = metal::tensor<device bfloat, metal::extents<int, 512, 16>, metal::tensor_inline>(
    const_cast<device bfloat*>(q_sg), metal::extents<int, 512, 16>());
auto tKV = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 32>, metal::tensor_inline>(
    kv_tg, metal::extents<int, 64, 32>());

auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ.slice<64, 16>(0, 0)), decltype(tKV), float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < ct_s.get_capacity(); ++i) {
    if (ct_s.is_valid_element(i)) ct_s[i] = 0.0f;
}

const int t_row = int(tid >> 3);
const int t_col = int(tid & 7u) * 8;

for (int d0 = 0; d0 < 512; d0 += 64) {
    #pragma clang loop unroll(full)
    for (int r0 = 0; r0 < 32; r0 += 16) {
        const int r = r0 + t_row;
        v41l_decode_kv_8dims(window, pooled, rowidx[r], d0 + t_col, iscomp[r] != 0, kv_tg + r * 64 + t_col);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sQ = tQ.slice<64, 16>(d0, 0);
    op_qk.run(sQ, tKV, ct_s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup float*  s_sg = s_tg + sg * 16 * 32;
threadgroup bfloat* p_sg = reinterpret_cast<threadgroup bfloat*>(s_sg);

#pragma clang loop unroll(full)
for (uint i = 0; i < ct_s.get_capacity(); ++i) {
    if (ct_s.is_valid_element(i)) {
        auto idx = ct_s.get_multidimensional_index(i);
        s_sg[idx[1] * 32 + idx[0]] = ct_s[i];
    }
}
simdgroup_barrier(mem_flags::mem_threadgroup);

const bool v0 = (rowidx[lane] >= 0);
for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
    const float sv0 = v0 ? (s_sg[h_loc * 32 + lane] * scale) : -INFINITY;
    const float bm = simd_max(sv0);
    const float e0 = v0 ? exp(sv0 - bm) : 0.0f;
    const float den = simd_sum(e0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    p_sg[h_loc * 32 + lane] = bfloat(e0);
    if (lane == 0u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = bm;
        den_out[idx_hb] = den;
    }
}
simdgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 32, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

auto tP = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 16>, metal::tensor_inline>(
    p_sg, metal::extents<int, 32, 16>());
threadgroup bfloat* o_stage = o_tg + sg * 16 * 64;

for (int d0 = 0; d0 < 512; d0 += 64) {
    #pragma clang loop unroll(full)
    for (int r0 = 0; r0 < 32; r0 += 16) {
        const int r = r0 + t_row;
        v41l_decode_kv_8dims(window, pooled, rowidx[r], d0 + t_col, iscomp[r] != 0, kv_tg + r * 64 + t_col);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    op_pv.run(tP, tKV, ct_o);

    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            o_stage[idx[1] * 64 + idx[0]] = bfloat(ct_o[i]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = lane >> 3;
    const uint sc = (lane & 7u) * 8u;
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 16u; r4 += 4u) {
        const uint h_loc = r4 + sr;
        const size_t off = ((size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk)) * 512ul + size_t(d0 + sc);
        *(device uint4*)(pv_out + off) = *(threadgroup uint4*)(o_stage + h_loc * 64 + sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_ATTN_NAX_V3_MULTI_SRC = r"""
constexpr int BK = 64;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;

const uint blk   = threadgroup_position_in_grid.x;
const uint q_idx = threadgroup_position_in_grid.y;

const int W_LEN = meta_q[q_idx * 7 + 0];
const int C_LEN = meta_q[q_idx * 7 + 1];
const int NC    = meta_q[q_idx * 7 + 2];
const int POFF  = meta_q[q_idx * 7 + 3];
const int W_OFF = meta_q[q_idx * 7 + 4];
const int CMAX  = meta_q[q_idx * 7 + 5];
const int NB    = meta_q[q_idx * 7 + 6];
const int count = W_LEN + C_LEN;
const int split_start = int(blk) * SPLIT_KEYS;
const int split_end   = min(split_start + SPLIT_KEYS, count);
const uint h0_sg = sg * 16u;

if (split_start >= count) {
    if (lane < 16u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + lane)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = -1e30f;
        den_out[idx_hb] = 0.0f;
    }
    return;
}

const device bfloat* q_sg = q_all + size_t(q_idx) * size_t(H * 512) + size_t(h0_sg) * 512;
const device uchar* window = win_all + (WIS ? 0ul : size_t(W_OFF) * 528ul);
const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;
const size_t wi_base = WIS ? size_t(q_idx) * size_t(W_LEN) : 0ul;
const device int* ci = ci_all + size_t(q_idx) * size_t(CMAX);
const float scale = scalep[0];

threadgroup bfloat kv_tg[64 * 64];
threadgroup float  s_tg[64 * 64];
threadgroup int    rowidx[64];
threadgroup uchar  iscomp[64];

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> op_qk;

constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> op_pv;

auto tQ = metal::tensor<device bfloat, metal::extents<int, 512, 16>, metal::tensor_inline>(
    const_cast<device bfloat*>(q_sg), metal::extents<int, 512, 16>());
auto tKV = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(
    kv_tg, metal::extents<int, 64, 64>());

threadgroup float*  s_sg = s_tg + sg * 16 * 64;
threadgroup bfloat* p_sg = reinterpret_cast<threadgroup bfloat*>(s_sg);
auto tP = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
    p_sg, metal::extents<int, 64, 16>());
threadgroup bfloat* o_stage = p_sg + 16 * 64;

const int t_row = int(tid >> 3);
const int t_col = int(tid & 7u) * 8;
const uint sr = lane >> 3;
const uint sc_off = (lane & 7u) * 8u;

float m_run[16];
float d_run[16];
#pragma clang loop unroll(full)
for (uint h = 0; h < 16u; ++h) { m_run[h] = -1e30f; d_run[h] = 0.0f; }

bool first_step = true;
for (int base_j = split_start; base_j < split_end; base_j += BK) {
    if (tid < 64u) {
        const int j = base_j + int(tid);
        const bool cmp = j >= W_LEN;
        int row = -1;
        if (j < split_end) {
            if (cmp) {
                const int r_c = ci[j - W_LEN];
                row = (r_c >= 0 && r_c < NC) ? r_c : -1;
            } else {
                const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;
                row = (r_w >= 0) ? r_w : -1;
            }
        }
        rowidx[tid] = row;
        iscomp[tid] = cmp ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_s = op_qk.template get_destination_cooperative_tensor<decltype(tQ.slice<64, 16>(0, 0)), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_s.get_capacity(); ++i) {
        if (ct_s.is_valid_element(i)) ct_s[i] = 0.0f;
    }

    for (int d0 = 0; d0 < 512; d0 += 64) {
        #pragma clang loop unroll(full)
        for (int r0 = 0; r0 < 64; r0 += 16) {
            const int r = r0 + t_row;
            v41l_decode_kv_8dims_vec(window, pooled, rowidx[r], d0 + t_col, iscomp[r] != 0, kv_tg + r * 64 + t_col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ROPE_Q && d0 == 448) {
            threadgroup bfloat* q_rope_sg = reinterpret_cast<threadgroup bfloat*>(s_tg + sg * 16 * 64);
            const device float* cosv = cosv_all + size_t(q_idx) * 32ul;
            const device float* sinv = sinv_all + size_t(q_idx) * 32ul;
            const float cs = cosv[lane];
            const float sn = sinv[lane];
            #pragma clang loop unroll(full)
            for (int h_loc = 0; h_loc < 16; ++h_loc) {
                const device bfloat* qp = q_sg + size_t(h_loc) * 512ul + 448ul + size_t(lane) * 2ul;
                const float a = float(qp[0]);
                const float b = float(qp[1]);
                q_rope_sg[h_loc * 64 + int(lane) * 2 + 0] = bfloat(a * cs - b * sn);
                q_rope_sg[h_loc * 64 + int(lane) * 2 + 1] = bfloat(a * sn + b * cs);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sQ_rope = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
                q_rope_sg, metal::extents<int, 64, 16>());
            op_qk.run(sQ_rope, tKV, ct_s);
        } else {
            auto sQ = tQ.slice<64, 16>(d0, 0);
            op_qk.run(sQ, tKV, ct_s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tS_sg = metal::tensor<threadgroup float, metal::extents<int, 64, 16>, metal::tensor_inline>(
        s_sg, metal::extents<int, 64, 16>());
    ct_s.store(tS_sg);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float corr_h[16];
    const bool v0 = (rowidx[lane] >= 0);
    const bool v1 = (rowidx[lane + 32] >= 0);
    for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
        const float sv0 = v0 ? (s_sg[h_loc * 64 + lane] * scale) : -INFINITY;
        const float sv1 = v1 ? (s_sg[h_loc * 64 + lane + 32] * scale) : -INFINITY;
        const float bm = simd_max(max(sv0, sv1));
        const float nm = max(m_run[h_loc], bm);
        const float c_old = first_step ? 0.0f : exp(m_run[h_loc] - nm);
        const float e0 = v0 ? exp(sv0 - nm) : 0.0f;
        const float e1 = v1 ? exp(sv1 - nm) : 0.0f;
        const float den = simd_sum(e0 + e1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        p_sg[h_loc * 64 + lane]      = bfloat(e0);
        p_sg[h_loc * 64 + lane + 32] = bfloat(e1);
        m_run[h_loc] = nm;
        d_run[h_loc] = d_run[h_loc] * c_old + den;
        corr_h[h_loc] = c_old;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int d0 = 0; d0 < 512; d0 += 64) {
        #pragma clang loop unroll(full)
        for (int r0 = 0; r0 < 64; r0 += 16) {
            const int r = r0 + t_row;
            v41l_decode_kv_8dims_vec(window, pooled, rowidx[r], d0 + t_col, iscomp[r] != 0, kv_tg + r * 64 + t_col);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto ct_o = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
        op_pv.run(tP, tKV, ct_o);

        #pragma clang loop unroll(full)
        for (uint i = 0; i < ct_o.get_capacity(); ++i) {
            if (ct_o.is_valid_element(i)) {
                auto idx = ct_o.get_multidimensional_index(i);
                o_stage[idx[1] * 64 + idx[0]] = bfloat(ct_o[i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r4 = 0; r4 < 16u; r4 += 4u) {
            const uint h_loc = r4 + sr;
            const size_t off = ((size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk)) * 512ul + size_t(d0 + sc_off);
            if (first_step) {
                *(device uint4*)(pv_out + off) = *(threadgroup uint4*)(o_stage + h_loc * 64 + sc_off);
            } else {
                const float c_old = corr_h[h_loc];
                const uint4 d_raw = *(const device uint4*)(pv_out + off);
                const uint4 s_raw = *(const threadgroup uint4*)(o_stage + h_loc * 64 + sc_off);
                const vec<bfloat, 8> dv = as_type<vec<bfloat, 8>>(d_raw);
                const vec<bfloat, 8> sv = as_type<vec<bfloat, 8>>(s_raw);
                vec<bfloat, 8> ov;
                #pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    ov[k] = bfloat(fma(float(dv[k]), c_old, float(sv[k])));
                }
                *(device uint4*)(pv_out + off) = as_type<uint4>(ov);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    first_step = false;
}

if (lane < 16u) {
    const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + lane)) * size_t(NB) + size_t(blk);
    bm_out[idx_hb] = m_run[lane];
    den_out[idx_hb] = d_run[lane];
}
"""


@cache
def attn_nax_v3_bk32_kernel():
    return mx.fast.metal_kernel(
        name="v41_attn_nax_v3_bk32",
        input_names=["q_all", "win_all", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep"],
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=_ATTN_NAX_V3_BK32_SRC,
    )


@cache
def attn_nax_v3_multi_kernel(win_tail: bool = False):
    src = _ATTN_NAX_V3_MULTI_SRC
    in_names = ["q_all", "win_all", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = "v41_attn_nax_v3_multi"
    if win_tail:
        src = _apply_win_tail_overlay(src, "multi")
        in_names = ["q_all", "win_all", "win_pk", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


def _apply_win_tail_overlay(src: str, kind: str) -> str:
    """Wave 42B: Transform a NAX attention kernel to resolve window rows >= W_TOT (win_all_shape[0])
    from `win_pk` at `row - W_TOT` with zero extra inner-loop branches. Composes orthogonally with
    `_apply_kv_tail_overlay` (encoding: 0=old_win, 1=old_cmp, 2=new_cmp, 4=new_win)."""
    win_anchor = "const device uchar* window = win_all + (WIS ? 0ul : size_t(W_OFF) * 528ul);"
    assert win_anchor in src
    src = src.replace(
        win_anchor,
        win_anchor + "\nconst int W_TOT = int(win_all_shape[0]);",
        1,
    )
    if kind in ("bk128", "db_bk128"):
        # Handle BOTH pre-tail and post-tail setup blocks cleanly
        tail_win_setup = (
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "            iscomp[tid] = 0;"
        )
        notail_win_setup = (
            "        } else {\n"
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "        }\n"
            "    }\n"
            "    rowidx[tid] = row;\n"
            "    iscomp[tid] = cmp ? 1 : 0;"
        )
        if tail_win_setup in src:
            src = src.replace(
                tail_win_setup,
                "            const int r_w = WIS ? wi[j] : j;\n"
                "            if (r_w >= W_TOT) { row = r_w - W_TOT; iscomp[tid] = 4; }\n"
                "            else { row = (r_w >= 0) ? r_w : -1; iscomp[tid] = 0; }",
                1,
            )
        else:
            assert notail_win_setup in src
            src = src.replace(
                notail_win_setup,
                "        } else {\n"
                "            const int r_w = WIS ? wi[j] : j;\n"
                "            if (r_w >= W_TOT) { row = r_w - W_TOT; iscomp[tid] = 4; }\n"
                "            else { row = (r_w >= 0) ? r_w : -1; iscomp[tid] = 0; }\n"
                "        }\n"
                "    } else {\n"
                "        iscomp[tid] = cmp ? 1 : 0;\n"
                "    }\n"
                "    if (cmp && j < count) iscomp[tid] = 1;\n"
                "    rowidx[tid] = row;",
                1,
            )
        src = (
            src.replace(
                "const bool my_cmp0 = (iscomp[t_row] != 0);",
                "const bool my_cmp0 = (iscomp[t_row] == 1 || iscomp[t_row] == 2);\n"
                "const device uchar* my_w0 = (iscomp[t_row] == 4) ? win_pk : window;",
                1,
            )
            .replace(
                "const bool my_cmp1 = (iscomp[64 + t_row] != 0);",
                "const bool my_cmp1 = (iscomp[64 + t_row] == 1 || iscomp[64 + t_row] == 2);\n"
                "const device uchar* my_w1 = (iscomp[64 + t_row] == 4) ? win_pk : window;",
                1,
            )
            .replace("v41l_decode_win_32dims(window, my_row0,", "v41l_decode_win_32dims(my_w0, my_row0,")
            .replace("v41l_decode_win_32dims(window, my_row1,", "v41l_decode_win_32dims(my_w1, my_row1,")
            .replace("v41l_decode_kv_32dims(window, my_p0, my_row0,", "v41l_decode_kv_32dims(my_w0, my_p0, my_row0,")
            .replace("v41l_decode_kv_32dims(window, my_p1, my_row1,", "v41l_decode_kv_32dims(my_w1, my_p1, my_row1,")
            .replace("v41l_decode_kv_32dims(window, pooled, my_row0,", "v41l_decode_kv_32dims(my_w0, pooled, my_row0,")
            .replace("v41l_decode_kv_32dims(window, pooled, my_row1,", "v41l_decode_kv_32dims(my_w1, pooled, my_row1,")
        )
    elif kind == "splitk":
        tail_win_setup = (
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "            iscomp[tid] = 0;"
        )
        notail_win_setup = (
            "        } else {\n"
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "        }\n"
            "    }\n"
            "    rowidx[tid] = row;\n"
            "    iscomp[tid] = cmp ? 1 : 0;"
        )
        if tail_win_setup in src:
            src = src.replace(
                tail_win_setup,
                "            const int r_w = WIS ? wi[j] : j;\n"
                "            if (r_w >= W_TOT) { row = r_w - W_TOT; iscomp[tid] = 4; }\n"
                "            else { row = (r_w >= 0) ? r_w : -1; iscomp[tid] = 0; }",
                1,
            )
        else:
            assert notail_win_setup in src
            src = src.replace(
                notail_win_setup,
                "        } else {\n"
                "            const int r_w = WIS ? wi[j] : j;\n"
                "            if (r_w >= W_TOT) { row = r_w - W_TOT; iscomp[tid] = 4; }\n"
                "            else { row = (r_w >= 0) ? r_w : -1; iscomp[tid] = 0; }\n"
                "        }\n"
                "    } else {\n"
                "        iscomp[tid] = cmp ? 1 : 0;\n"
                "    }\n"
                "    if (cmp && j < count) iscomp[tid] = 1;\n"
                "    rowidx[tid] = row;",
                1,
            )
        src = (
            src.replace(
                "const bool my_cmp = (iscomp[t_row] != 0);",
                "const bool my_cmp = (iscomp[t_row] == 1 || iscomp[t_row] == 2);\n"
                "const device uchar* my_w = (iscomp[t_row] == 4) ? win_pk : window;",
                1,
            )
            .replace("v41l_decode_win_32dims(window, my_row,", "v41l_decode_win_32dims(my_w, my_row,")
            .replace("v41l_decode_kv_32dims(window, my_p, my_row,", "v41l_decode_kv_32dims(my_w, my_p, my_row,")
            .replace("v41l_decode_kv_32dims(window, pooled, my_row,", "v41l_decode_kv_32dims(my_w, pooled, my_row,")
        )
    elif kind == "multi":
        tail_win_setup = (
            "                const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;\n"
            "                row = (r_w >= 0) ? r_w : -1;\n"
            "                iscomp[tid] = 0;"
        )
        notail_win_setup = (
            "            } else {\n"
            "                const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;\n"
            "                row = (r_w >= 0) ? r_w : -1;\n"
            "            }\n"
            "        }\n"
            "        rowidx[tid] = row;\n"
            "        iscomp[tid] = cmp ? 1 : 0;"
        )
        if tail_win_setup in src:
            src = src.replace(
                tail_win_setup,
                "                const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;\n"
                "                if (r_w >= W_TOT) { row = r_w - W_TOT; iscomp[tid] = 4; }\n"
                "                else { row = (r_w >= 0) ? r_w : -1; iscomp[tid] = 0; }",
                1,
            )
        else:
            assert notail_win_setup in src
            src = src.replace(
                notail_win_setup,
                "            } else {\n"
                "                const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;\n"
                "                if (r_w >= W_TOT) { row = r_w - W_TOT; iscomp[tid] = 4; }\n"
                "                else { row = (r_w >= 0) ? r_w : -1; iscomp[tid] = 0; }\n"
                "            }\n"
                "        } else {\n"
                "            iscomp[tid] = cmp ? 1 : 0;\n"
                "        }\n"
                "        if (cmp && j < count) iscomp[tid] = 1;\n"
                "        rowidx[tid] = row;",
                1,
            )
        src = (
            src.replace("iscomp[r] != 0", "(iscomp[r] == 1 || iscomp[r] == 2)")
            .replace(
                "v41l_decode_kv_8dims_vec(window,",
                "v41l_decode_kv_8dims_vec((iscomp[r] == 4) ? win_pk : window,",
            )
        )
    return src


def _apply_kv_tail_overlay(src: str, kind: str) -> str:
    """Transform a multi-buffer NAX attention kernel to resolve compressed rows >= BASE_N
    from `kv_tail` at `NEW_OFF + (r_c - BASE_N)` with zero extra inner-loop branches."""
    meta_anchor = "const int NB    = meta_q[q_idx * 7 + 6];"
    assert meta_anchor in src
    src = src.replace(
        meta_anchor,
        meta_anchor
        + "\nconst int BASE_N  = tail_meta[q_idx * 2 + 0];"
        + "\nconst int NEW_OFF = tail_meta[q_idx * 2 + 1];",
        1,
    )
    if kind in ("bk128", "db_bk128"):
        old_setup = (
            "        if (cmp) {\n"
            "            const int r_c = ci[j - W_LEN];\n"
            "            row = (r_c >= 0 && r_c < NC) ? r_c : -1;\n"
            "        } else {\n"
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "        }\n"
            "    }\n"
            "    rowidx[tid] = row;\n"
            "    iscomp[tid] = cmp ? 1 : 0;"
        )
        new_setup = (
            "        if (cmp) {\n"
            "            const int r_c = ci[j - W_LEN];\n"
            "            if (r_c >= 0 && r_c < NC) {\n"
            "                if (r_c >= BASE_N) { row = NEW_OFF + (r_c - BASE_N); iscomp[tid] = 2; }\n"
            "                else { row = r_c; iscomp[tid] = 1; }\n"
            "            } else { iscomp[tid] = 1; }\n"
            "        } else {\n"
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "            iscomp[tid] = 0;\n"
            "        }\n"
            "    } else {\n"
            "        iscomp[tid] = cmp ? 1 : 0;\n"
            "    }\n"
            "    rowidx[tid] = row;"
        )
        assert old_setup in src
        src = src.replace(old_setup, new_setup, 1)
        old_ptr = (
            "const int  my_row0 = rowidx[t_row];\n"
            "const bool my_cmp0 = (iscomp[t_row] != 0);\n"
            "const int  my_row1 = rowidx[64 + t_row];\n"
            "const bool my_cmp1 = (iscomp[64 + t_row] != 0);"
        )
        new_ptr = (
            "const int  my_row0 = rowidx[t_row];\n"
            "const bool my_cmp0 = (iscomp[t_row] != 0);\n"
            "const device uchar* my_p0 = (iscomp[t_row] == 2) ? kv_tail : pooled;\n"
            "const int  my_row1 = rowidx[64 + t_row];\n"
            "const bool my_cmp1 = (iscomp[64 + t_row] != 0);\n"
            "const device uchar* my_p1 = (iscomp[64 + t_row] == 2) ? kv_tail : pooled;"
        )
        assert old_ptr in src
        src = src.replace(old_ptr, new_ptr, 1)
        src = (
            src.replace("v41l_decode_cmp_32dims(pooled, my_row0,", "v41l_decode_cmp_32dims(my_p0, my_row0,")
            .replace("v41l_decode_kv_32dims(window, pooled, my_row0,", "v41l_decode_kv_32dims(window, my_p0, my_row0,")
            .replace("v41l_decode_cmp_32dims(pooled, my_row1,", "v41l_decode_cmp_32dims(my_p1, my_row1,")
            .replace("v41l_decode_kv_32dims(window, pooled, my_row1,", "v41l_decode_kv_32dims(window, my_p1, my_row1,")
        )
    elif kind == "splitk":
        old_setup = (
            "        if (cmp) {\n"
            "            const int r_c = ci[j - W_LEN];\n"
            "            row = (r_c >= 0 && r_c < NC) ? r_c : -1;\n"
            "        } else {\n"
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "        }\n"
            "    }\n"
            "    rowidx[tid] = row;\n"
            "    iscomp[tid] = cmp ? 1 : 0;"
        )
        new_setup = (
            "        if (cmp) {\n"
            "            const int r_c = ci[j - W_LEN];\n"
            "            if (r_c >= 0 && r_c < NC) {\n"
            "                if (r_c >= BASE_N) { row = NEW_OFF + (r_c - BASE_N); iscomp[tid] = 2; }\n"
            "                else { row = r_c; iscomp[tid] = 1; }\n"
            "            } else { iscomp[tid] = 1; }\n"
            "        } else {\n"
            "            const int r_w = WIS ? wi[j] : j;\n"
            "            row = (r_w >= 0) ? r_w : -1;\n"
            "            iscomp[tid] = 0;\n"
            "        }\n"
            "    } else {\n"
            "        iscomp[tid] = cmp ? 1 : 0;\n"
            "    }\n"
            "    rowidx[tid] = row;"
        )
        assert old_setup in src
        src = src.replace(old_setup, new_setup, 1)
        old_ptr = (
            "const int  my_row = rowidx[t_row];\n"
            "const bool my_cmp = (iscomp[t_row] != 0);"
        )
        new_ptr = (
            "const int  my_row = rowidx[t_row];\n"
            "const bool my_cmp = (iscomp[t_row] != 0);\n"
            "const device uchar* my_p = (iscomp[t_row] == 2) ? kv_tail : pooled;"
        )
        assert old_ptr in src
        src = src.replace(old_ptr, new_ptr, 1)
        src = (
            src.replace("v41l_decode_cmp_32dims(pooled, my_row,", "v41l_decode_cmp_32dims(my_p, my_row,")
            .replace("v41l_decode_kv_32dims(window, pooled, my_row,", "v41l_decode_kv_32dims(window, my_p, my_row,")
        )
    elif kind == "multi":
        old_setup = (
            "            if (cmp) {\n"
            "                const int r_c = ci[j - W_LEN];\n"
            "                row = (r_c >= 0 && r_c < NC) ? r_c : -1;\n"
            "            } else {\n"
            "                const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;\n"
            "                row = (r_w >= 0) ? r_w : -1;\n"
            "            }\n"
            "        }\n"
            "        rowidx[tid] = row;\n"
            "        iscomp[tid] = cmp ? 1 : 0;"
        )
        new_setup = (
            "            if (cmp) {\n"
            "                const int r_c = ci[j - W_LEN];\n"
            "                if (r_c >= 0 && r_c < NC) {\n"
            "                    if (r_c >= BASE_N) { row = NEW_OFF + (r_c - BASE_N); iscomp[tid] = 2; }\n"
            "                    else { row = r_c; iscomp[tid] = 1; }\n"
            "                } else { iscomp[tid] = 1; }\n"
            "            } else {\n"
            "                const int r_w = WIS ? wi_all[wi_base + size_t(j)] : j;\n"
            "                row = (r_w >= 0) ? r_w : -1;\n"
            "                iscomp[tid] = 0;\n"
            "            }\n"
            "        } else {\n"
            "            iscomp[tid] = cmp ? 1 : 0;\n"
            "        }\n"
            "        rowidx[tid] = row;"
        )
        assert old_setup in src
        src = src.replace(old_setup, new_setup, 1)
        src = src.replace(
            "v41l_decode_kv_8dims_vec(window, pooled, rowidx[r],",
            "v41l_decode_kv_8dims_vec(window, (iscomp[r] == 2) ? kv_tail : pooled, rowidx[r],",
        )
    return src


@cache
def attn_nax_v3_splitk_mb_kernel(n_bufs: int, tail: bool = False, win_tail: bool = False):
    p_names = [f"pooled{r}" for r in range(n_bufs)]
    chain = " : ".join(f"(POFF == {r}) ? pooled{r}" for r in range(n_bufs - 1))
    ptr_expr = (
        f"const device uchar* pooled = ({chain} : pooled{n_bufs - 1});"
        if n_bufs > 1
        else "const device uchar* pooled = pooled0;"
    )
    src = _ATTN_NAX_V3_SPLITK_SRC.replace(
        "const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;",
        ptr_expr,
    )
    win_ins = ["win_all", "win_pk"] if win_tail else ["win_all"]
    in_names = ["q_all", *win_ins, *p_names, "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = f"v41_attn_nax_v3_splitk_mb{n_bufs}"
    if tail:
        src = _apply_kv_tail_overlay(src, "splitk")
        in_names = ["q_all", *win_ins, *p_names, "kv_tail", "wi_all", "ci_all", "meta_q", "tail_meta", "scalep", "cosv_all", "sinv_all"]
        name = f"v41_attn_nax_v3_splitk_mb_tail{n_bufs}"
    if win_tail:
        src = _apply_win_tail_overlay(src, "splitk")
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


@cache
def attn_nax_v3_multi_mb_kernel(n_bufs: int, tail: bool = False, win_tail: bool = False):
    p_names = [f"pooled{r}" for r in range(n_bufs)]
    chain = " : ".join(f"(POFF == {r}) ? pooled{r}" for r in range(n_bufs - 1))
    ptr_expr = (
        f"const device uchar* pooled = ({chain} : pooled{n_bufs - 1});"
        if n_bufs > 1
        else "const device uchar* pooled = pooled0;"
    )
    src = _ATTN_NAX_V3_MULTI_SRC.replace(
        "const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;",
        ptr_expr,
    )
    win_ins = ["win_all", "win_pk"] if win_tail else ["win_all"]
    in_names = ["q_all", *win_ins, *p_names, "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = f"v41_attn_nax_v3_multi_mb{n_bufs}"
    if tail:
        src = _apply_kv_tail_overlay(src, "multi")
        in_names = ["q_all", *win_ins, *p_names, "kv_tail", "wi_all", "ci_all", "meta_q", "tail_meta", "scalep", "cosv_all", "sinv_all"]
        name = f"v41_attn_nax_v3_multi_mb_tail{n_bufs}"
    if win_tail:
        src = _apply_win_tail_overlay(src, "multi")
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


_ATTN_NAX_V3_BK128_SRC = r"""
// Wave 19: Online-2-half BK=128 (NB_K=5) Metal 4 NAX CSA2 Split-K in exact 24KB TG SRAM.
// Halves pv_out DRAM traffic (31.4MB -> 15.7MB/layer at t_n=48) and halves merge work.
constexpr int BK = 128;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;

const uint blk   = threadgroup_position_in_grid.x;
const uint q_idx = threadgroup_position_in_grid.y;

const int W_LEN = meta_q[q_idx * 7 + 0];
const int C_LEN = meta_q[q_idx * 7 + 1];
const int NC    = meta_q[q_idx * 7 + 2];
const int POFF  = meta_q[q_idx * 7 + 3];
const int W_OFF = meta_q[q_idx * 7 + 4];
const int CMAX  = meta_q[q_idx * 7 + 5];
const int NB    = meta_q[q_idx * 7 + 6];
const int count = W_LEN + C_LEN;
const int base_j = int(blk) * BK;
const uint h0_sg = sg * 16u;

if (base_j >= count) {
    if (lane < 16u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + lane)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = -1e30f;
        den_out[idx_hb] = 0.0f;
    }
    return;
}

const device bfloat* q_sg = q_all + size_t(q_idx) * size_t(H * 512) + size_t(h0_sg) * 512;
const device uchar* window = win_all + (WIS ? 0ul : size_t(W_OFF) * 528ul);
const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;
const device int* wi = wi_all + (WIS ? size_t(q_idx) * size_t(W_LEN) : 0ul);
const device int* ci = ci_all + size_t(q_idx) * size_t(CMAX);
const float scale = scalep[0];

threadgroup bfloat kv_tg[64 * 64];
threadgroup float  s_tg[64 * 64];
threadgroup int    rowidx[128];
threadgroup uchar  iscomp[128];

{
    const int j = base_j + int(tid);
    const bool cmp = j >= W_LEN;
    int row = -1;
    if (j < count) {
        if (cmp) {
            const int r_c = ci[j - W_LEN];
            row = (r_c >= 0 && r_c < NC) ? r_c : -1;
        } else {
            const int r_w = WIS ? wi[j] : j;
            row = (r_w >= 0) ? r_w : -1;
        }
    }
    rowidx[tid] = row;
    iscomp[tid] = cmp ? 1 : 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Wave 34: 2 threads/row (32 dims/thread, uint4 coalesced + specialized all_cmp/all_win, 0.0e+00 bit-exact)
const int t_row = int(tid >> 1);
const int t_col = int(tid & 1u) * 32;
const int  my_row0 = rowidx[t_row];
const bool my_cmp0 = (iscomp[t_row] != 0);
const int  my_row1 = rowidx[64 + t_row];
const bool my_cmp1 = (iscomp[64 + t_row] != 0);
const bool has_h1 = (base_j + 64 < count);
const bool all_cmp = (base_j >= W_LEN);
const bool all_win = (base_j + 128 <= W_LEN);

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> op_qk;

auto tQ = metal::tensor<device bfloat, metal::extents<int, 512, 16>, metal::tensor_inline>(
    const_cast<device bfloat*>(q_sg), metal::extents<int, 512, 16>());
auto tKV = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(
    kv_tg, metal::extents<int, 64, 64>());

threadgroup float*  s_sg  = s_tg + sg * 16 * 64;
threadgroup bfloat* p0_sg = reinterpret_cast<threadgroup bfloat*>(s_sg);
threadgroup bfloat* p1_sg = p0_sg + 16 * 64;

float bm0_arr[16];
float den0_arr[16];

{
    auto ct_s0 = op_qk.template get_destination_cooperative_tensor<decltype(tQ.slice<64, 16>(0, 0)), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_s0.get_capacity(); ++i) {
        if (ct_s0.is_valid_element(i)) ct_s0[i] = 0.0f;
    }
    for (int d0 = 0; d0 < 512; d0 += 64) {
        if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row0, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else if (all_win) v41l_decode_win_32dims(window, my_row0, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else              v41l_decode_kv_32dims(window, pooled, my_row0, d0 + t_col, my_cmp0, kv_tg + t_row * 64 + t_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ROPE_Q && d0 == 448) {
            threadgroup bfloat* q_rope_sg = p1_sg;
            const device float* cosv = cosv_all + size_t(q_idx) * 32ul;
            const device float* sinv = sinv_all + size_t(q_idx) * 32ul;
            const float cs = cosv[lane], sn = sinv[lane];
            #pragma clang loop unroll(full)
            for (int h_loc = 0; h_loc < 16; ++h_loc) {
                const device bfloat* qp = q_sg + size_t(h_loc) * 512ul + 448ul + size_t(lane) * 2ul;
                const float a = float(qp[0]), b = float(qp[1]);
                q_rope_sg[h_loc * 64 + int(lane) * 2 + 0] = bfloat(a * cs - b * sn);
                q_rope_sg[h_loc * 64 + int(lane) * 2 + 1] = bfloat(a * sn + b * cs);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sQ_rope = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
                q_rope_sg, metal::extents<int, 64, 16>());
            op_qk.run(sQ_rope, tKV, ct_s0);
        } else {
            auto sQ = tQ.slice<64, 16>(d0, 0);
            op_qk.run(sQ, tKV, ct_s0);
        }
        if (d0 < 448 || has_h1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tS_sg = metal::tensor<threadgroup float, metal::extents<int, 64, 16>, metal::tensor_inline>(
        s_sg, metal::extents<int, 64, 16>());
    ct_s0.store(tS_sg);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool v0 = (rowidx[lane] >= 0);
    const bool v1 = (rowidx[lane + 32] >= 0);
    for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
        const float sv0 = v0 ? (s_sg[h_loc * 64 + lane] * scale) : -INFINITY;
        const float sv1 = v1 ? (s_sg[h_loc * 64 + lane + 32] * scale) : -INFINITY;
        const float bm = simd_max(max(sv0, sv1));
        const float e0 = v0 ? exp(sv0 - bm) : 0.0f;
        const float e1 = v1 ? exp(sv1 - bm) : 0.0f;
        const float den = simd_sum(e0 + e1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        p0_sg[h_loc * 64 + lane]      = bfloat(e0);
        p0_sg[h_loc * 64 + lane + 32] = bfloat(e1);
        bm0_arr[h_loc]  = bm;
        den0_arr[h_loc] = den;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

if (has_h1) {
    auto ct_s1 = op_qk.template get_destination_cooperative_tensor<decltype(tQ.slice<64, 16>(0, 0)), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_s1.get_capacity(); ++i) {
        if (ct_s1.is_valid_element(i)) ct_s1[i] = 0.0f;
    }
    for (int d0 = 0; d0 < 512; d0 += 64) {
        if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row1, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else if (all_win) v41l_decode_win_32dims(window, my_row1, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else              v41l_decode_kv_32dims(window, pooled, my_row1, d0 + t_col, my_cmp1, kv_tg + t_row * 64 + t_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ROPE_Q && d0 == 448) {
            threadgroup bfloat* q_rope_sg = p1_sg;
            const device float* cosv = cosv_all + size_t(q_idx) * 32ul;
            const device float* sinv = sinv_all + size_t(q_idx) * 32ul;
            const float cs = cosv[lane], sn = sinv[lane];
            #pragma clang loop unroll(full)
            for (int h_loc = 0; h_loc < 16; ++h_loc) {
                const device bfloat* qp = q_sg + size_t(h_loc) * 512ul + 448ul + size_t(lane) * 2ul;
                const float a = float(qp[0]), b = float(qp[1]);
                q_rope_sg[h_loc * 64 + int(lane) * 2 + 0] = bfloat(a * cs - b * sn);
                q_rope_sg[h_loc * 64 + int(lane) * 2 + 1] = bfloat(a * sn + b * cs);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sQ_rope = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
                q_rope_sg, metal::extents<int, 64, 16>());
            op_qk.run(sQ_rope, tKV, ct_s1);
        } else {
            auto sQ = tQ.slice<64, 16>(d0, 0);
            op_qk.run(sQ, tKV, ct_s1);
        }
        if (d0 < 448) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool v0 = (rowidx[64 + lane] >= 0);
    const bool v1 = (rowidx[64 + lane + 32] >= 0);
    threadgroup float* kv_f = reinterpret_cast<threadgroup float*>(kv_tg);
    for (uint wave = 0u; wave < 2u; ++wave) {
        if ((sg >> 1) == wave) {
            threadgroup float* w_sg = kv_f + (sg & 1u) * 16 * 64;
            auto tS1 = metal::tensor<threadgroup float, metal::extents<int, 64, 16>, metal::tensor_inline>(
                w_sg, metal::extents<int, 64, 16>());
            ct_s1.store(tS1);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
                const float sv0 = v0 ? (w_sg[h_loc * 64 + lane] * scale) : -INFINITY;
                const float sv1 = v1 ? (w_sg[h_loc * 64 + lane + 32] * scale) : -INFINITY;
                const float bm1 = simd_max(max(sv0, sv1));
                const float bm0 = bm0_arr[h_loc];
                const float bm  = max(bm0, bm1);
                const float corr0 = exp(bm0 - bm);
                const float e0 = v0 ? exp(sv0 - bm) : 0.0f;
                const float e1 = v1 ? exp(sv1 - bm) : 0.0f;
                const float den = den0_arr[h_loc] * corr0 + simd_sum(e0 + e1);
                if (corr0 != 1.0f) {
                    p0_sg[h_loc * 64 + lane]      = bfloat(float(p0_sg[h_loc * 64 + lane]) * corr0);
                    p0_sg[h_loc * 64 + lane + 32] = bfloat(float(p0_sg[h_loc * 64 + lane + 32]) * corr0);
                }
                p1_sg[h_loc * 64 + lane]      = bfloat(e0);
                p1_sg[h_loc * 64 + lane + 32] = bfloat(e1);
                if (lane == 0u) {
                    const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk);
                    bm_out[idx_hb]  = bm;
                    den_out[idx_hb] = den;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
} else {
    if (lane == 0u) {
        for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
            const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk);
            bm_out[idx_hb]  = bm0_arr[h_loc];
            den_out[idx_hb] = den0_arr[h_loc];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

constexpr auto desc_pv_mul = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
constexpr auto desc_pv_mac = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_pv_mul, metal::execution_simdgroup> op_pv0;
mpp::tensor_ops::matmul2d<desc_pv_mac, metal::execution_simdgroup> op_pv1;

auto tP0 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
    p0_sg, metal::extents<int, 64, 16>());
auto tP1 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
    p1_sg, metal::extents<int, 64, 16>());

for (int d0 = 0; d0 < 512; d0 += 64) {
    if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row0, d0 + t_col, kv_tg + t_row * 64 + t_col);
    else if (all_win) v41l_decode_win_32dims(window, my_row0, d0 + t_col, kv_tg + t_row * 64 + t_col);
    else              v41l_decode_kv_32dims(window, pooled, my_row0, d0 + t_col, my_cmp0, kv_tg + t_row * 64 + t_col);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_o = op_pv0.template get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    op_pv0.run(tP0, tKV, ct_o);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_h1) {
        if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row1, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else if (all_win) v41l_decode_win_32dims(window, my_row1, d0 + t_col, kv_tg + t_row * 64 + t_col);
        else              v41l_decode_kv_32dims(window, pooled, my_row1, d0 + t_col, my_cmp1, kv_tg + t_row * 64 + t_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv1.run(tP1, tKV, ct_o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup bfloat* o_stage = kv_tg + sg * 16 * 64;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            o_stage[idx[1] * 64 + idx[0]] = bfloat(ct_o[i]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = lane >> 3;
    const uint sc = (lane & 7u) * 8u;
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 16u; r4 += 4u) {
        const uint h_loc = r4 + sr;
        const size_t off = ((size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk)) * 512ul + size_t(d0 + sc);
        *(device uint4*)(pv_out + off) = *(threadgroup uint4*)(o_stage + h_loc * 64 + sc);
    }
    if (d0 < 448) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@cache
def attn_nax_v3_bk128_kernel(win_tail: bool = False):
    src = _ATTN_NAX_V3_BK128_SRC
    in_names = ["q_all", "win_all", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = "v41_attn_nax_v3_bk128"
    if win_tail:
        src = _apply_win_tail_overlay(src, "bk128")
        in_names = ["q_all", "win_all", "win_pk", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


@cache
def attn_nax_v3_bk128_mb_kernel(n_bufs: int, tail: bool = False, win_tail: bool = False):
    p_names = [f"pooled{r}" for r in range(n_bufs)]
    chain = " : ".join(f"(POFF == {r}) ? pooled{r}" for r in range(n_bufs - 1))
    ptr_expr = (
        f"const device uchar* pooled = ({chain} : pooled{n_bufs - 1});"
        if n_bufs > 1
        else "const device uchar* pooled = pooled0;"
    )
    src = _ATTN_NAX_V3_BK128_SRC.replace(
        "const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;",
        ptr_expr,
    )
    win_ins = ["win_all", "win_pk"] if win_tail else ["win_all"]
    in_names = ["q_all", *win_ins, *p_names, "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = f"v41_attn_nax_v3_bk128_mb{n_bufs}"
    if tail:
        src = _apply_kv_tail_overlay(src, "bk128")
        in_names = ["q_all", *win_ins, *p_names, "kv_tail", "wi_all", "ci_all", "meta_q", "tail_meta", "scalep", "cosv_all", "sinv_all"]
        name = f"v41_attn_nax_v3_bk128_mb_tail{n_bufs}"
    if win_tail:
        src = _apply_win_tail_overlay(src, "bk128")
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


# Wave 37: Double-buffered kv_tg[2][64*64] BK=128 NAX Split-K (exact 32KB TG SRAM, 1x precomputed
# Q RoPE, 1-wave 4-SG Half-1 softmax, halved QK & PV barriers; -0.15..-0.17ms at tn=16..48, 0.0e+00 exact).
_ATTN_NAX_V3_DB_BK128_SRC = r"""
constexpr int BK = 128;
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;

const uint blk   = threadgroup_position_in_grid.x;
const uint q_idx = threadgroup_position_in_grid.y;

const int W_LEN = meta_q[q_idx * 7 + 0];
const int C_LEN = meta_q[q_idx * 7 + 1];
const int NC    = meta_q[q_idx * 7 + 2];
const int POFF  = meta_q[q_idx * 7 + 3];
const int W_OFF = meta_q[q_idx * 7 + 4];
const int CMAX  = meta_q[q_idx * 7 + 5];
const int NB    = meta_q[q_idx * 7 + 6];
const int count = W_LEN + C_LEN;
const int base_j = int(blk) * BK;
const uint h0_sg = sg * 16u;

if (base_j >= count) {
    if (lane < 16u) {
        const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + lane)) * size_t(NB) + size_t(blk);
        bm_out[idx_hb] = -1e30f;
        den_out[idx_hb] = 0.0f;
    }
    return;
}

const device bfloat* q_sg = q_all + size_t(q_idx) * size_t(H * 512) + size_t(h0_sg) * 512;
const device uchar* window = win_all + (WIS ? 0ul : size_t(W_OFF) * 528ul);
const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;
const device int* wi = wi_all + (WIS ? size_t(q_idx) * size_t(W_LEN) : 0ul);
const device int* ci = ci_all + size_t(q_idx) * size_t(CMAX);
const float scale = scalep[0];

threadgroup bfloat kv_tg[2][64 * 64]; // 16,384 B
threadgroup float  s_tg[64 * 64];     // 16,384 B -> exact 32,768 B

threadgroup int*   rowidx = reinterpret_cast<threadgroup int*>(s_tg);
threadgroup uchar* iscomp = reinterpret_cast<threadgroup uchar*>(rowidx + 128);

{
    const int j = base_j + int(tid);
    const bool cmp = j >= W_LEN;
    int row = -1;
    if (j < count) {
        if (cmp) {
            const int r_c = ci[j - W_LEN];
            row = (r_c >= 0 && r_c < NC) ? r_c : -1;
        } else {
            const int r_w = WIS ? wi[j] : j;
            row = (r_w >= 0) ? r_w : -1;
        }
    }
    rowidx[tid] = row;
    iscomp[tid] = cmp ? 1 : 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int t_row = int(tid >> 1);
const int t_col = int(tid & 1u) * 32;
const int  my_row0 = rowidx[t_row];
const bool my_cmp0 = (iscomp[t_row] != 0);
const int  my_row1 = rowidx[64 + t_row];
const bool my_cmp1 = (iscomp[64 + t_row] != 0);
const bool v0_h0   = (rowidx[lane] >= 0);
const bool v1_h0   = (rowidx[lane + 32] >= 0);
const bool v0_h1   = (rowidx[64 + lane] >= 0);
const bool v1_h1   = (rowidx[64 + lane + 32] >= 0);
const bool has_h1  = (base_j + 64 < count);
const bool all_cmp = (base_j >= W_LEN);
const bool all_win = (base_j + 128 <= W_LEN);

threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> op_qk;

auto tQ = metal::tensor<device bfloat, metal::extents<int, 512, 16>, metal::tensor_inline>(
    const_cast<device bfloat*>(q_sg), metal::extents<int, 512, 16>());
auto tKV0 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(
    kv_tg[0], metal::extents<int, 64, 64>());
auto tKV1 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 64>, metal::tensor_inline>(
    kv_tg[1], metal::extents<int, 64, 64>());

threadgroup float*  s_sg  = s_tg + sg * 16 * 64;
threadgroup bfloat* p0_sg = reinterpret_cast<threadgroup bfloat*>(s_sg);
threadgroup bfloat* p1_sg = p0_sg + 16 * 64;

float bm0_arr[16];
float den0_arr[16];

if (ROPE_Q) {
    const device float* cosv = cosv_all + size_t(q_idx) * 32ul;
    const device float* sinv = sinv_all + size_t(q_idx) * 32ul;
    const float cs = cosv[lane], sn = sinv[lane];
    #pragma clang loop unroll(full)
    for (int h_loc = 0; h_loc < 16; ++h_loc) {
        const device bfloat* qp = q_sg + size_t(h_loc) * 512ul + 448ul + size_t(lane) * 2ul;
        const float a = float(qp[0]), b = float(qp[1]);
        p1_sg[h_loc * 64 + int(lane) * 2 + 0] = bfloat(a * cs - b * sn);
        p1_sg[h_loc * 64 + int(lane) * 2 + 1] = bfloat(a * sn + b * cs);
    }
}
auto sQ_rope = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
    p1_sg, metal::extents<int, 64, 16>());

{
    auto ct_s0 = op_qk.template get_destination_cooperative_tensor<decltype(tQ.slice<64, 16>(0, 0)), decltype(tKV0), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_s0.get_capacity(); ++i) {
        if (ct_s0.is_valid_element(i)) ct_s0[i] = 0.0f;
    }
    int buf = 0;
    for (int d0 = 0; d0 < 512; d0 += 64) {
        if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row0, d0 + t_col, kv_tg[buf] + t_row * 64 + t_col);
        else if (all_win) v41l_decode_win_32dims(window, my_row0, d0 + t_col, kv_tg[buf] + t_row * 64 + t_col);
        else              v41l_decode_kv_32dims(window, pooled, my_row0, d0 + t_col, my_cmp0, kv_tg[buf] + t_row * 64 + t_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ROPE_Q && d0 == 448) {
            if (buf == 0) op_qk.run(sQ_rope, tKV0, ct_s0);
            else          op_qk.run(sQ_rope, tKV1, ct_s0);
        } else {
            auto sQ = tQ.slice<64, 16>(d0, 0);
            if (buf == 0) op_qk.run(sQ, tKV0, ct_s0);
            else          op_qk.run(sQ, tKV1, ct_s0);
        }
        buf ^= 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* s0_kv = reinterpret_cast<threadgroup float*>(kv_tg[0]) + sg * 16 * 64;
    auto tS0 = metal::tensor<threadgroup float, metal::extents<int, 64, 16>, metal::tensor_inline>(
        s0_kv, metal::extents<int, 64, 16>());
    ct_s0.store(tS0);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
        const float sv0 = v0_h0 ? (s0_kv[h_loc * 64 + lane] * scale) : -INFINITY;
        const float sv1 = v1_h0 ? (s0_kv[h_loc * 64 + lane + 32] * scale) : -INFINITY;
        const float bm = simd_max(max(sv0, sv1));
        const float e0 = v0_h0 ? exp(sv0 - bm) : 0.0f;
        const float e1 = v1_h0 ? exp(sv1 - bm) : 0.0f;
        const float den = simd_sum(e0 + e1);
        p0_sg[h_loc * 64 + lane]      = bfloat(e0);
        p0_sg[h_loc * 64 + lane + 32] = bfloat(e1);
        bm0_arr[h_loc]  = bm;
        den0_arr[h_loc] = den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (has_h1) {
    auto ct_s1 = op_qk.template get_destination_cooperative_tensor<decltype(tQ.slice<64, 16>(0, 0)), decltype(tKV0), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_s1.get_capacity(); ++i) {
        if (ct_s1.is_valid_element(i)) ct_s1[i] = 0.0f;
    }
    int buf = 0;
    for (int d0 = 0; d0 < 512; d0 += 64) {
        if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row1, d0 + t_col, kv_tg[buf] + t_row * 64 + t_col);
        else if (all_win) v41l_decode_win_32dims(window, my_row1, d0 + t_col, kv_tg[buf] + t_row * 64 + t_col);
        else              v41l_decode_kv_32dims(window, pooled, my_row1, d0 + t_col, my_cmp1, kv_tg[buf] + t_row * 64 + t_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ROPE_Q && d0 == 448) {
            if (buf == 0) op_qk.run(sQ_rope, tKV0, ct_s1);
            else          op_qk.run(sQ_rope, tKV1, ct_s1);
        } else {
            auto sQ = tQ.slice<64, 16>(d0, 0);
            if (buf == 0) op_qk.run(sQ, tKV0, ct_s1);
            else          op_qk.run(sQ, tKV1, ct_s1);
        }
        buf ^= 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* w_sg = reinterpret_cast<threadgroup float*>(kv_tg[0]) + sg * 16 * 64;
    auto tS1 = metal::tensor<threadgroup float, metal::extents<int, 64, 16>, metal::tensor_inline>(
        w_sg, metal::extents<int, 64, 16>());
    ct_s1.store(tS1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
        const float sv0 = v0_h1 ? (w_sg[h_loc * 64 + lane] * scale) : -INFINITY;
        const float sv1 = v1_h1 ? (w_sg[h_loc * 64 + lane + 32] * scale) : -INFINITY;
        const float bm1 = simd_max(max(sv0, sv1));
        const float bm0 = bm0_arr[h_loc];
        const float bm  = max(bm0, bm1);
        const float corr0 = exp(bm0 - bm);
        const float e0 = v0_h1 ? exp(sv0 - bm) : 0.0f;
        const float e1 = v1_h1 ? exp(sv1 - bm) : 0.0f;
        const float den = den0_arr[h_loc] * corr0 + simd_sum(e0 + e1);
        if (corr0 != 1.0f) {
            p0_sg[h_loc * 64 + lane]      = bfloat(float(p0_sg[h_loc * 64 + lane]) * corr0);
            p0_sg[h_loc * 64 + lane + 32] = bfloat(float(p0_sg[h_loc * 64 + lane + 32]) * corr0);
        }
        p1_sg[h_loc * 64 + lane]      = bfloat(e0);
        p1_sg[h_loc * 64 + lane + 32] = bfloat(e1);
        if (lane == 0u) {
            const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk);
            bm_out[idx_hb]  = bm;
            den_out[idx_hb] = den;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
} else {
    if (lane == 0u) {
        for (uint h_loc = 0; h_loc < 16u; ++h_loc) {
            const size_t idx_hb = (size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk);
            bm_out[idx_hb]  = bm0_arr[h_loc];
            den_out[idx_hb] = den0_arr[h_loc];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

constexpr auto desc_pv_mul = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
constexpr auto desc_pv_mac = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 64, false, false, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_pv_mul, metal::execution_simdgroup> op_pv0;
mpp::tensor_ops::matmul2d<desc_pv_mac, metal::execution_simdgroup> op_pv1;

auto tP0 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
    p0_sg, metal::extents<int, 64, 16>());
auto tP1 = metal::tensor<threadgroup bfloat, metal::extents<int, 64, 16>, metal::tensor_inline>(
    p1_sg, metal::extents<int, 64, 16>());

for (int d0 = 0; d0 < 512; d0 += 64) {
    if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row0, d0 + t_col, kv_tg[0] + t_row * 64 + t_col);
    else if (all_win) v41l_decode_win_32dims(window, my_row0, d0 + t_col, kv_tg[0] + t_row * 64 + t_col);
    else              v41l_decode_kv_32dims(window, pooled, my_row0, d0 + t_col, my_cmp0, kv_tg[0] + t_row * 64 + t_col);
    if (has_h1) {
        if (all_cmp)      v41l_decode_cmp_32dims(pooled, my_row1, d0 + t_col, kv_tg[1] + t_row * 64 + t_col);
        else if (all_win) v41l_decode_win_32dims(window, my_row1, d0 + t_col, kv_tg[1] + t_row * 64 + t_col);
        else              v41l_decode_kv_32dims(window, pooled, my_row1, d0 + t_col, my_cmp1, kv_tg[1] + t_row * 64 + t_col);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ct_o = op_pv0.template get_destination_cooperative_tensor<decltype(tP0), decltype(tKV0), float>();
    op_pv0.run(tP0, tKV0, ct_o);
    if (has_h1) {
        op_pv1.run(tP1, tKV1, ct_o);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat* o_stage = kv_tg[0] + sg * 16 * 64;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < ct_o.get_capacity(); ++i) {
        if (ct_o.is_valid_element(i)) {
            auto idx = ct_o.get_multidimensional_index(i);
            o_stage[idx[1] * 64 + idx[0]] = bfloat(ct_o[i]);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sr = lane >> 3;
    const uint sc = (lane & 7u) * 8u;
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 16u; r4 += 4u) {
        const uint h_loc = r4 + sr;
        const size_t off = ((size_t(q_idx) * size_t(H) + size_t(h0_sg + h_loc)) * size_t(NB) + size_t(blk)) * 512ul + size_t(d0 + sc);
        *(device uint4*)(pv_out + off) = *(threadgroup uint4*)(o_stage + h_loc * 64 + sc);
    }
    if (d0 < 448) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@cache
def attn_nax_v3_db_bk128_kernel(win_tail: bool = False):
    src = _ATTN_NAX_V3_DB_BK128_SRC
    in_names = ["q_all", "win_all", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = "v41_attn_nax_v3_db_bk128"
    if win_tail:
        src = _apply_win_tail_overlay(src, "db_bk128")
        in_names = ["q_all", "win_all", "win_pk", "pooled_all", "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


@cache
def attn_nax_v3_db_bk128_mb_kernel(n_bufs: int, tail: bool = False, win_tail: bool = False):
    p_names = [f"pooled{r}" for r in range(n_bufs)]
    chain = " : ".join(f"(POFF == {r}) ? pooled{r}" for r in range(n_bufs - 1))
    ptr_expr = (
        f"const device uchar* pooled = ({chain} : pooled{n_bufs - 1});"
        if n_bufs > 1
        else "const device uchar* pooled = pooled0;"
    )
    src = _ATTN_NAX_V3_DB_BK128_SRC.replace(
        "const device uchar* pooled = pooled_all + size_t(POFF) * 288ul;",
        ptr_expr,
    )
    win_ins = ["win_all", "win_pk"] if win_tail else ["win_all"]
    in_names = ["q_all", *win_ins, *p_names, "wi_all", "ci_all", "meta_q", "scalep", "cosv_all", "sinv_all"]
    name = f"v41_attn_nax_v3_db_bk128_mb{n_bufs}"
    if tail:
        src = _apply_kv_tail_overlay(src, "db_bk128")
        in_names = ["q_all", *win_ins, *p_names, "kv_tail", "wi_all", "ci_all", "meta_q", "tail_meta", "scalep", "cosv_all", "sinv_all"]
        name = f"v41_attn_nax_v3_db_bk128_mb_tail{n_bufs}"
    if win_tail:
        src = _apply_win_tail_overlay(src, "db_bk128")
        name = f"{name}_wt"
    return mx.fast.metal_kernel(
        name=name,
        input_names=in_names,
        output_names=["pv_out", "den_out", "bm_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


_AFF8_NAX_COAL_SRC = r"""
const uint lane = thread_index_in_simdgroup;
const uint ks   = simdgroup_index_in_threadgroup;
const uint n0   = threadgroup_position_in_grid.x * 32u;
const int M     = int(x_shape[0]);

const short qid = short(lane >> 2);
const short fm  = short((qid & 4) | ((lane >> 1) & 3));
const short fn  = short(((qid & 2) | (lane & 1)) * 4);

constexpr int NG = K / 64;
const int g_start = (int(ks) * NG) / KS;
const int g_end   = ((int(ks) + 1) * NG) / KS;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
auto acc0 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>, float>();
auto acc1 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>, float>();
auto acc2 = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>, float>();
#pragma clang loop unroll(full)
for (short e = 0; e < 16; ++e) {
    acc0[e] = 0.0f;
    if (MT >= 2) acc1[e] = 0.0f;
    if (MT >= 3) acc2[e] = 0.0f;
}

threadgroup uint4 w_tg[KS][32 * 4];
threadgroup float s_tg[KS][32];
threadgroup float b_tg[KS][32];

const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w);
const uint ld_r0 = lane >> 2;
const uint ld_c  = lane & 3u;
constexpr size_t W_U4_STRIDE = size_t(K) / 16ul;

for (int g = g_start; g < g_end; ++g) {
    const size_t g_u4 = size_t(g) * 4ul + size_t(ld_c);
    #pragma clang loop unroll(full)
    for (uint rr = 0; rr < 32u; rr += 8u) {
        const size_t row = size_t(n0) + size_t(rr + ld_r0);
        w_tg[ks][(rr + ld_r0) * 4u + ld_c] = w_u4[row * W_U4_STRIDE + g_u4];
    }
    const size_t s_row = size_t(n0) + size_t(lane);
    s_tg[ks][lane] = float(scales[s_row * size_t(NG) + size_t(g)]);
    b_tg[ks][lane] = float(biases[s_row * size_t(NG) + size_t(g)]);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float sc[2][2], bi[2][2];
    const threadgroup uchar* wp[2][2];
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const uint lr = uint(tn) * 16u + uint(fm) + uint(i) * 8u;
            sc[tn][i] = s_tg[ks][lr];
            bi[tn][i] = b_tg[ks][lr];
            wp[tn][i] = reinterpret_cast<const threadgroup uchar*>(&w_tg[ks][lr * 4u]);
        }
    }

    const int k_base = g * 64;
    #pragma clang loop unroll(full)
    for (int kk = 0; kk < 64; kk += 16) {
        const int local_k = kk + int(fn);
        const int k_off = k_base + local_k;
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint u = *reinterpret_cast<const threadgroup uint*>(wp[tn][i] + local_k);
                const float s_v = sc[tn][i], b_v = bi[tn][i];
                ct_b[tn * 8 + i * 4 + 0] = bfloat16_t(fma(float(u & 0xFFu), s_v, b_v));
                ct_b[tn * 8 + i * 4 + 1] = bfloat16_t(fma(float((u >> 8) & 0xFFu), s_v, b_v));
                ct_b[tn * 8 + i * 4 + 2] = bfloat16_t(fma(float((u >> 16) & 0xFFu), s_v, b_v));
                ct_b[tn * 8 + i * 4 + 3] = bfloat16_t(fma(float(u >> 24), s_v, b_v));
            }
        }
        {
            const int r0 = int(fm), r1 = int(fm) + 8;
            const device bfloat16_t* x0 = (r0 < M) ? (x + size_t(r0) * K + k_off) : nullptr;
            const device bfloat16_t* x1 = (r1 < M) ? (x + size_t(r1) * K + k_off) : nullptr;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                ct_a[j]     = x0 ? x0[j] : bfloat16_t(0.0f);
                ct_a[4 + j] = x1 ? x1[j] : bfloat16_t(0.0f);
            }
            op.run(ct_a, ct_b, acc0);
        }
        if (MT >= 2) {
            const int r0 = 16 + int(fm), r1 = 24 + int(fm);
            const device bfloat16_t* x0 = (r0 < M) ? (x + size_t(r0) * K + k_off) : nullptr;
            const device bfloat16_t* x1 = (r1 < M) ? (x + size_t(r1) * K + k_off) : nullptr;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                ct_a[j]     = x0 ? x0[j] : bfloat16_t(0.0f);
                ct_a[4 + j] = x1 ? x1[j] : bfloat16_t(0.0f);
            }
            op.run(ct_a, ct_b, acc1);
        }
        if (MT >= 3) {
            const int r0 = 32 + int(fm), r1 = 40 + int(fm);
            const device bfloat16_t* x0 = (r0 < M) ? (x + size_t(r0) * K + k_off) : nullptr;
            const device bfloat16_t* x1 = (r1 < M) ? (x + size_t(r1) * K + k_off) : nullptr;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                ct_a[j]     = x0 ? x0[j] : bfloat16_t(0.0f);
                ct_a[4 + j] = x1 ? x1[j] : bfloat16_t(0.0f);
            }
            op.run(ct_a, ct_b, acc2);
        }
    }
}

threadgroup float red[KS][16 * 32];
for (int mt = 0; mt < MT; ++mt) {
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int lr = int(fm) + int(i) * 8;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                const float val = (mt == 0) ? acc0[e] : ((mt == 1) ? acc1[e] : acc2[e]);
                red[ks][lr * 32 + int(tn) * 16 + int(fn) + int(j)] = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = thread_index_in_threadgroup;
    for (uint idx = tid; idx < 16u * 32u; idx += uint(KS * 32)) {
        const int row = mt * 16 + int(idx >> 5);
        const uint col = idx & 31u;
        if (row < M) {
            float tot = 0.0f;
            #pragma clang loop unroll(full)
            for (int s = 0; s < KS; ++s) tot += red[s][idx];
            y[size_t(row) * size_t(N) + size_t(n0) + size_t(col)] = bfloat16_t(tot);
        }
    }
    if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@cache
def aff8_nax_coal_kernel():
    return mx.fast.metal_kernel(
        name="v41_aff8_nax_coal",
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=_NAX_LAYER_HDR,
        source=_AFF8_NAX_COAL_SRC,
    )


@cache
def attn_nax_merge_kernel():
    return mx.fast.metal_kernel(
        name="v41_attn_nax_merge",
        input_names=["pv_in", "den_in", "bm_in", "sink", "meta_q", "cosv_all", "sinv_all"],
        output_names=["oq_out"],
        header=_NAX_LAYER_HDR,
        source=_ATTN_NAX_MERGE_SRC,
    )


_WOA_32_NAX_BF16_SRC = r"""
// Metal 4 NAX 32x32 single-accumulator-tile wo_a + fused act_quant -> BF16 (17 <= NB <= 31).
// Grid: ((G*R/32) * (KS*32), (NB + 31) / 32, 1), TG: (KS*32, 1, 1) with KS=4.
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tg_n = threadgroup_position_in_grid.x;
const uint tg_m = threadgroup_position_in_grid.y;

const uint g = tg_n / uint(R / 32);
const uint r0 = (tg_n % uint(R / 32)) * 32u;
const uint row0 = g * uint(R) + r0;
const uint m0 = tg_m * 32u;
const int m_rem = min(32, nb_buf[0] - int(m0));

const uint NG = uint(K) / 32u;
const uint g_start = (sg * NG) / uint(KS);
const uint g_end   = ((sg + 1u) * NG) / uint(KS);

threadgroup bfloat w_tg[KS * 32 * 32];
threadgroup bfloat x_tg[KS * 32 * 32];
threadgroup bfloat* w_sg = w_tg + sg * 1024u;
threadgroup bfloat* x_sg = x_tg + sg * 1024u;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 32, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
auto tX = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 32>, metal::tensor_inline>(
    x_sg, metal::extents<int, 32, 32>());
auto tW = metal::tensor<threadgroup bfloat, metal::extents<int, 32, 32>, metal::tensor_inline>(
    w_sg, metal::extents<int, 32, 32>());
auto ct = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
#pragma clang loop unroll(full)
for (uint i = 0; i < ct.get_capacity(); ++i) {
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
}

const device uint* w_u32 = w + size_t(row0) * size_t(K / 4);
const device uchar* ws_base = ws + size_t(row0) * size_t(NG);
const device bfloat* xb = (const device bfloat*)x_bf16;
const uint x_grp_off = g * uint(K);

const uint lr = lane >> 2;
const uint lc = (lane & 3u) * 2u;
const uint xr = lane >> 3;
const uint xc = (lane & 7u) * 4u;

for (uint grp = g_start; grp < g_end; ++grp) {
    #pragma clang loop unroll(full)
    for (uint r4 = 0; r4 < 32u; r4 += 4u) {
        const uint rr = r4 + xr;
        *(threadgroup uint2*)(x_sg + rr * 32u + xc) = (int(rr) < m_rem)
            ? *(const device uint2*)(xb + size_t(m0 + rr) * size_t(G * K) + x_grp_off + grp * 32u + xc)
            : uint2(0u, 0u);
    }
    #pragma clang loop unroll(full)
    for (uint r8 = 0; r8 < 32u; r8 += 8u) {
        const uint rr = r8 + lr;
        const uchar sc_u8 = ws_base[size_t(rr) * size_t(NG) + grp];
        const device uint* wp = w_u32 + size_t(rr) * size_t(K / 4) + grp * 8u + lc;
        const uint p0 = wp[0];
        const uint p1 = wp[1];
        const float2 f02 = v41l_scale_fp8_f2(float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))), sc_u8);
        const uint q0 = p0 >> 8;
        const float2 f13 = v41l_scale_fp8_f2(float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))), sc_u8);
        const float2 f46 = v41l_scale_fp8_f2(float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))), sc_u8);
        const uint q1 = p1 >> 8;
        const float2 f57 = v41l_scale_fp8_f2(float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))), sc_u8);
        threadgroup bfloat* dst = w_sg + rr * 32u + lc * 4u;
        dst[0] = bfloat(f02.x); dst[1] = bfloat(f13.x); dst[2] = bfloat(f02.y); dst[3] = bfloat(f13.y);
        dst[4] = bfloat(f46.x); dst[5] = bfloat(f57.x); dst[6] = bfloat(f46.y); dst[7] = bfloat(f57.y);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    mm.run(tX, tW, ct);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float* acc_w = reinterpret_cast<threadgroup float*>(w_tg);
threadgroup float* acc_x = reinterpret_cast<threadgroup float*>(x_tg);
auto tC0 = metal::tensor<threadgroup float, metal::extents<int, 32, 32>, metal::tensor_inline>(
    (sg < uint(KS / 2)) ? (acc_w + sg * 1024u) : (acc_x + (sg - uint(KS / 2)) * 1024u),
    metal::extents<int, 32, 32>());
ct.store(tC0);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint r = sg; r < uint(m_rem); r += uint(KS)) {
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint s = 0; s < uint(KS / 2); ++s) {
        sum += acc_w[s * 1024u + r * 32u + lane];
        sum += acc_x[s * 1024u + r * 32u + lane];
    }
    const float y = float(bfloat(sum));
    const float sc = v41l_act_scale_f(max(simd_max(abs(y)), 1e-4f));
    yq[size_t(m0 + r) * size_t(G * R) + size_t(row0 + lane)] = bfloat(v41l_act_quant_val(y, sc));
}
"""


@cache
def woa_32_nax_bf16_kernel():
    return mx.fast.metal_kernel(
        name="v41_woa_32_nax_bf16_rt",
        input_names=["x_bf16", "w", "ws", "nb_buf"],
        output_names=["yq"],
        header=_NAX_LAYER_HDR,
        source=_WOA_32_NAX_BF16_SRC,
    )


@cache
def batch_tree_win_pack_kernel(padded_nb: int):
    """Single-launch bit-exact coalesced uint4 window packer for B=2..16 batched PCTree.
    Replaces 2x mx.concatenate (80 launches/step -> 40 launches/step, half DRAM copy).
    """
    sel = " : ".join(f"(req == {i}u) ? o{i}" for i in range(padded_nb - 1))
    ptr = (
        f"const device uint4* src_old = (const device uint4*)({sel} : o{padded_nb - 1});"
        if padded_nb > 1
        else "const device uint4* src_old = (const device uint4*)o0;"
    )
    src = f"""
    const uint req = threadgroup_position_in_grid.y;
    const uint tid = threadgroup_position_in_grid.x * 128u + thread_index_in_threadgroup;
    const uint W_U4 = uint(W) * uint(WROW / 16);
    const uint R_U4 = uint(R) * uint(WROW / 16);
    const uint TOT_U4 = W_U4 + R_U4;
    {ptr}
    const device uint4* src_pk = (const device uint4*)packed + size_t(req) * size_t(R_U4);
    device uint4* dst = (device uint4*)out + size_t(req) * size_t(TOT_U4);
    for (uint i = tid; i < TOT_U4; i += 1024u) {{
        dst[i] = (i < W_U4) ? src_old[i] : src_pk[i - W_U4];
    }}
    """
    return mx.fast.metal_kernel(
        name=f"v41_batch_tree_win_pack_{padded_nb}",
        input_names=[f"o{i}" for i in range(padded_nb)] + ["packed"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
    )


@cache
def batch_tree_win_pack_var_kernel(padded_nb: int):
    """Wave 37: Coalesced uint4 window packer for heterogeneous per-request tree budgets r_ns.
    Packs `[B, W + MAX_R, WROW]` using `r_meta[req*2 + 0] = r_off`, `r_meta[req*2 + 1] = r_cnt`.
    """
    sel = " : ".join(f"(req == {i}u) ? o{i}" for i in range(padded_nb - 1))
    ptr = (
        f"const device uint4* src_old = (const device uint4*)({sel} : o{padded_nb - 1});"
        if padded_nb > 1
        else "const device uint4* src_old = (const device uint4*)o0;"
    )
    src = f"""
    const uint req = threadgroup_position_in_grid.y;
    const uint tid = threadgroup_position_in_grid.x * 128u + thread_index_in_threadgroup;
    const uint ROW_U4 = uint(WROW / 16);
    const uint W_U4 = uint(W) * ROW_U4;
    const uint r_off = uint(r_meta[req * 2u + 0u]);
    const uint r_cnt = uint(r_meta[req * 2u + 1u]);
    const uint TOT_U4 = W_U4 + r_cnt * ROW_U4;
    const uint STRIDE_U4 = (uint(W) + uint(MAX_R)) * ROW_U4;
    {ptr}
    const device uint4* src_pk = (const device uint4*)packed + size_t(r_off) * size_t(ROW_U4);
    device uint4* dst = (device uint4*)out + size_t(req) * size_t(STRIDE_U4);
    for (uint i = tid; i < TOT_U4; i += 1024u) {{
        dst[i] = (i < W_U4) ? src_old[i] : src_pk[i - W_U4];
    }}
    """
    return mx.fast.metal_kernel(
        name=f"v41_batch_tree_win_pack_var_{padded_nb}",
        input_names=[f"o{i}" for i in range(padded_nb)] + ["packed", "r_meta"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
    )


@cache
def attn_nax_merge_bf16_kernel():
    src = _ATTN_NAX_MERGE_SRC.replace(
        "*(device float4*)(oq_out + out_off) = float4(q0, q1, q2, q3);",
        "*(device uint2*)(oq_out + out_off) = as_type<uint2>(bfloat4(bfloat(q0), bfloat(q1), bfloat(q2), bfloat(q3)));",
    )
    return mx.fast.metal_kernel(
        name="v41_attn_nax_merge_bf16",
        input_names=["pv_in", "den_in", "bm_in", "sink", "meta_q", "cosv_all", "sinv_all"],
        output_names=["oq_out"],
        header=_NAX_LAYER_HDR,
        source=src,
    )


# ---------------------------------------------------------------------------
# Wave 13: Shared-weight mix_partial_shared_b (bit-exact to mix_partial_b).
# Streams hc_fn [24, 20480] FP32 ONCE per BT=16 token tile instead of B times.
# ---------------------------------------------------------------------------
_MIX_PARTIAL_SHARED_SRC = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
    const uint b_tile = threadgroup_position_in_grid.y;
    const uint b0 = b_tile * uint(BT);
    const uint nb_tot = uint(nb_buf[0]);
    const uint b_cnt = min(uint(BT), nb_tot - b0);
    static_assert(HC == 4, "64 threads = 4 streams x 16 threads");
    const uint i = tid / 16u, dl = (tid % 16u) * 4u, d = tg * 64u + dl, col = i * uint(DIM) + d;

    threadgroup packed_bfloat4 v_tg[BT][64];
    threadgroup float red[2][BT];

    for (uint b = 0u; b < b_cnt; ++b) {
        const uint bg = b0 + b;
        float4 v;
        if (POST) {
            #pragma clang fp contract(off)
            const device float* cb = comb + size_t(bg) * uint(HC * HC);
            const device float* po = post + size_t(bg) * uint(HC);
            const device bfloat16_t* r_b = res + size_t(bg) * uint(HC * DIM);
            const device bfloat16_t* s_b = reinterpret_cast<const device bfloat16_t*>(sub) + size_t(bg) * uint(DIM);
            float4 s = 0.0f;
            for (uint j = 0u; j < uint(HC); ++j)
                s += cb[j * uint(HC) + i] * float4(*(const device packed_bfloat4*)(r_b + j * uint(DIM) + d));
            const float4 px = po[i] * float4(*(const device packed_bfloat4*)(s_b + d));
            const packed_bfloat4 hb = packed_bfloat4(px + s);
            *(device packed_bfloat4*)(hout + size_t(bg) * uint(HC * DIM) + col) = hb;
            v = float4(hb);
            v_tg[b][tid] = hb;
        } else {
            const packed_bfloat4 hb = *(const device packed_bfloat4*)(res + size_t(bg) * uint(HC * DIM) + col);
            v = float4(hb);
            v_tg[b][tid] = hb;
        }
        const float sq = simd_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        if (lane == 0u) red[sg][b] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < b_cnt) {
        const uint bg = b0 + tid;
        partial[size_t(bg) * uint(NPART * (MIX + 2)) + uint(MIX) * uint(NPART) + tg] = red[0][tid] + red[1][tid];
    }

    const uint d_grp = tid >> 2;
    const uint d_el  = tid & 3u;
    for (uint b = 0u; b < b_cnt; ++b) {
        const uint bg = b0 + b;
        const device float* pr = pre_in + size_t(bg) * uint(HC);
        float y = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(HC); ++j) {
            const float4 vj = float4(v_tg[b][j * 16u + d_grp]);
            y += pr[j] * vj[d_el];
        }
        const float yb = float(bfloat16_t(y));
        xpre[size_t(bg) * uint(DIM) + tg * 64u + tid] = bfloat16_t(yb);
        const float s2 = simd_sum(yb * yb);
        if (lane == 0u) red[sg][b] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < b_cnt) {
        const uint bg = b0 + tid;
        partial[size_t(bg) * uint(NPART * (MIX + 2)) + uint(MIX + 1) * uint(NPART) + tg] = red[0][tid] + red[1][tid];
    }

    for (uint r = 0u; r < uint(MIX); ++r) {
        const float4 w = *(const device float4*)(fn + size_t(r) * uint(HC * DIM) + col);
        for (uint b = 0u; b < b_cnt; ++b) {
            const float4 vb = float4(v_tg[b][tid]);
            const float dot = simd_sum(vb.x * w.x + vb.y * w.y + vb.z * w.z + vb.w * w.w);
            if (lane == 0u) red[sg][b] = dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < b_cnt) {
            const uint bg = b0 + tid;
            partial[size_t(bg) * uint(NPART * (MIX + 2)) + r * uint(NPART) + tg] = red[0][tid] + red[1][tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


@cache
def mix_partial_shared_kernel():
    return mx.fast.metal_kernel(
        name="v41_mix_partial_shared_b",
        input_names=["res", "fn", "sub", "post", "comb", "pre_in", "nb_buf"],
        output_names=["partial", "hout", "xpre"],
        header=_HEADER,
        source=_MIX_PARTIAL_SHARED_SRC,
    )


# Wave 31: Barrier-free BT-shared mix_partial_fast_b (2 barriers total instead of 48,
# 0.000000 bit-exact to mix_partial_b, -0.4 to -1.6ms across 80 calls at tn=16..64).
_MIX_PARTIAL_FAST_SRC = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
    const uint b_tile = threadgroup_position_in_grid.y;
    const uint b0 = b_tile * uint(BT);
    const uint nb_tot = uint(nb_buf[0]);
    const uint b_cnt = min(uint(BT), nb_tot - b0);
    static_assert(HC == 4, "64 threads = 4 streams x 16 threads");
    const uint i = tid / 16u, dl = (tid % 16u) * 4u, d = tg * 64u + dl, col = i * uint(DIM) + d;

    threadgroup packed_bfloat4 v_tg[BT][64];
    threadgroup float red[2][26 * BT];

    for (uint b = 0u; b < b_cnt; ++b) {
        const uint bg = b0 + b;
        float4 v;
        if (POST) {
            #pragma clang fp contract(off)
            const device float* cb = comb + size_t(bg) * uint(HC * HC);
            const device float* po = post + size_t(bg) * uint(HC);
            const device bfloat16_t* r_b = res + size_t(bg) * uint(HC * DIM);
            const device bfloat16_t* s_b = reinterpret_cast<const device bfloat16_t*>(sub) + size_t(bg) * uint(DIM);
            float4 s = 0.0f;
            for (uint j = 0u; j < uint(HC); ++j)
                s += cb[j * uint(HC) + i] * float4(*(const device packed_bfloat4*)(r_b + j * uint(DIM) + d));
            const float4 px = po[i] * float4(*(const device packed_bfloat4*)(s_b + d));
            const packed_bfloat4 hb = packed_bfloat4(px + s);
            *(device packed_bfloat4*)(hout + size_t(bg) * uint(HC * DIM) + col) = hb;
            v = float4(hb);
            v_tg[b][tid] = hb;
        } else {
            const packed_bfloat4 hb = *(const device packed_bfloat4*)(res + size_t(bg) * uint(HC * DIM) + col);
            v = float4(hb);
            v_tg[b][tid] = hb;
        }
        const float sq = simd_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        if (lane == 0u) red[sg][uint(MIX) * uint(BT) + b] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d_grp = tid >> 2;
    const uint d_el  = tid & 3u;
    for (uint b = 0u; b < b_cnt; ++b) {
        const uint bg = b0 + b;
        const device float* pr = pre_in + size_t(bg) * uint(HC);
        float y = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(HC); ++j) {
            const float4 vj = float4(v_tg[b][j * 16u + d_grp]);
            y += pr[j] * vj[d_el];
        }
        const float yb = float(bfloat16_t(y));
        xpre[size_t(bg) * uint(DIM) + tg * 64u + tid] = bfloat16_t(yb);
        const float s2 = simd_sum(yb * yb);
        if (lane == 0u) red[sg][uint(MIX + 1) * uint(BT) + b] = s2;
    }

    float4 v_reg[BT];
    for (uint b = 0u; b < b_cnt; ++b) {
        v_reg[b] = float4(v_tg[b][tid]);
    }
    for (uint r = 0u; r < uint(MIX); ++r) {
        const float4 w = *(const device float4*)(fn + size_t(r) * uint(HC * DIM) + col);
        for (uint b = 0u; b < b_cnt; ++b) {
            const float4 vb = v_reg[b];
            const float dot = simd_sum(vb.x * w.x + vb.y * w.y + vb.z * w.z + vb.w * w.w);
            if (lane == 0u) red[sg][r * uint(BT) + b] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_out = uint(MIX + 2) * b_cnt;
    for (uint idx = tid; idx < total_out; idx += 64u) {
        const uint r = idx / b_cnt;
        const uint b = idx - r * b_cnt;
        const uint bg = b0 + b;
        partial[size_t(bg) * uint(NPART * (MIX + 2)) + r * uint(NPART) + tg] =
            red[0][r * uint(BT) + b] + red[1][r * uint(BT) + b];
    }
"""


_MIX_PARTIAL_V2_SRC = r"""
// Wave 33C: 256-thread (4x64) cooperative mix_partial_v2 (0.00e+00 bit-exact to mix_partial_fast):
//   - POST=true reads `res` ONCE into TG SRAM instead of 4x from DRAM (4x less res traffic)
//   - Cooperatively loads 4 rows of `fn` into TG SRAM shared by all 4 batch groups (4x less fn traffic)
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint grp = tid >> 6;
const uint ltid = tid & 63u;
const uint lsg = ltid >> 5;
const uint tg = threadgroup_position_in_grid.x;
const uint b_tile = threadgroup_position_in_grid.y;
const uint nb_tot = uint(nb_buf[0]);
const uint b_start = (b_tile * 4u + grp) * uint(BT_G);
const uint b_cnt = (b_start < nb_tot) ? min(uint(BT_G), nb_tot - b_start) : 0u;

static_assert(HC == 4, "64 threads per group = 4 streams x 16 threads");
const uint i = ltid >> 4;
const uint d_chunk = ltid & 15u;
const uint dl = d_chunk * 4u;
const uint d = tg * 64u + dl;
const uint col = i * uint(DIM) + d;

threadgroup packed_bfloat4 v_tg[4][BT_G][64];
threadgroup float red[4][2][26 * BT_G];
threadgroup float4 w_tile[4][64];

packed_bfloat4 hb_reg[BT_G];
for (uint b = 0u; b < b_cnt; ++b) {
    const uint bg = b_start + b;
    const packed_bfloat4 raw = *(const device packed_bfloat4*)(res + size_t(bg) * uint(HC * DIM) + col);
    v_tg[grp][b][ltid] = raw;
    hb_reg[b] = raw;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (POST) {
    for (uint b = 0u; b < b_cnt; ++b) {
        #pragma clang fp contract(off)
        const uint bg = b_start + b;
        const device float* cb = comb + size_t(bg) * uint(HC * HC);
        const device float* po = post + size_t(bg) * uint(HC);
        const device bfloat16_t* s_b = reinterpret_cast<const device bfloat16_t*>(sub) + size_t(bg) * uint(DIM);
        float4 s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(HC); ++j) {
            s += cb[j * uint(HC) + i] * float4(v_tg[grp][b][j * 16u + d_chunk]);
        }
        const float4 px = po[i] * float4(*(const device packed_bfloat4*)(s_b + d));
        hb_reg[b] = packed_bfloat4(px + s);
        *(device packed_bfloat4*)(hout + size_t(bg) * uint(HC * DIM) + col) = hb_reg[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0u; b < b_cnt; ++b) {
        v_tg[grp][b][ltid] = hb_reg[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint b = 0u; b < b_cnt; ++b) {
    const float4 v = float4(hb_reg[b]);
    const float sq = simd_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (lane == 0u) red[grp][lsg][uint(MIX) * uint(BT_G) + b] = sq;
}

const uint d_grp = ltid >> 2;
const uint d_el  = ltid & 3u;
for (uint b = 0u; b < b_cnt; ++b) {
    const uint bg = b_start + b;
    const device float* pr = pre_in + size_t(bg) * uint(HC);
    float y = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < uint(HC); ++j) {
        const float4 vj = float4(v_tg[grp][b][j * 16u + d_grp]);
        y += pr[j] * vj[d_el];
    }
    const float yb = float(bfloat16_t(y));
    xpre[size_t(bg) * uint(DIM) + tg * 64u + ltid] = bfloat16_t(yb);
    const float s2 = simd_sum(yb * yb);
    if (lane == 0u) red[grp][lsg][uint(MIX + 1) * uint(BT_G) + b] = s2;
}

for (uint r0 = 0u; r0 < uint(MIX); r0 += 4u) {
    w_tile[grp][ltid] = *(const device float4*)(fn + size_t(r0 + grp) * uint(HC * DIM) + col);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint dr = 0u; dr < 4u; ++dr) {
        const float4 w = w_tile[dr][ltid];
        const uint r = r0 + dr;
        for (uint b = 0u; b < b_cnt; ++b) {
            const float4 vb = float4(hb_reg[b]);
            const float dot = simd_sum(vb.x * w.x + vb.y * w.y + vb.z * w.z + vb.w * w.w);
            if (lane == 0u) red[grp][lsg][r * uint(BT_G) + b] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

const uint total_out = uint(MIX + 2) * b_cnt;
for (uint idx = ltid; idx < total_out; idx += 64u) {
    const uint r = idx / b_cnt;
    const uint b = idx - r * b_cnt;
    const uint bg = b_start + b;
    partial[size_t(bg) * uint(NPART * (MIX + 2)) + r * uint(NPART) + tg] =
        red[grp][0][r * uint(BT_G) + b] + red[grp][1][r * uint(BT_G) + b];
}
"""


@cache
def mix_partial_v2_kernel():
    return mx.fast.metal_kernel(
        name="v41_mix_partial_v2_b",
        input_names=["res", "fn", "sub", "post", "comb", "pre_in", "nb_buf"],
        output_names=["partial", "hout", "xpre"],
        header=_HEADER,
        source=_MIX_PARTIAL_V2_SRC,
    )


# Wave 35: Ultra-low-SRAM (6.5KB vs 15.3KB) mix_partial_v4 with unconditional barriers
# (0.00e+00 bit-exact to mix_partial_v2; -0.43 to -0.67ms/80L across nb=32..64).
_MIX_PARTIAL_V4_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint grp = tid >> 6;
const uint ltid = tid & 63u;
const uint lsg = ltid >> 5;
const uint tg = threadgroup_position_in_grid.x;
const uint b_tile = threadgroup_position_in_grid.y;
const uint nb_tot = uint(nb_buf[0]);
const uint b_start = (b_tile * 4u + grp) * uint(BT_G);
const uint b_cnt = (b_start < nb_tot) ? min(uint(BT_G), nb_tot - b_start) : 0u;

static_assert(HC == 4, "64 threads per group = 4 streams x 16 threads");
const uint i = ltid >> 4;
const uint d_chunk = ltid & 15u;
const uint dl = d_chunk * 4u;
const uint d = tg * 64u + dl;
const uint col = i * uint(DIM) + d;

threadgroup packed_bfloat4 v_tg[4][64];
threadgroup float4 w_tile[4][64];
threadgroup float red_s[4][2][4 * BT_G];

packed_bfloat4 hb_reg[BT_G];
const uint d_grp = ltid >> 2;
const uint d_el  = ltid & 3u;

for (uint b = 0u; b < uint(BT_G); ++b) {
    const bool valid = (b < b_cnt);
    const uint bg = b_start + b;
    packed_bfloat4 hb = packed_bfloat4(bfloat16_t(0.0f));
    if (valid) {
        hb = *(const device packed_bfloat4*)(res + size_t(bg) * uint(HC * DIM) + col);
        v_tg[grp][ltid] = hb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (POST) {
        if (valid) {
            #pragma clang fp contract(off)
            const device float* cb = comb + size_t(bg) * uint(HC * HC);
            const device float* po = post + size_t(bg) * uint(HC);
            const device bfloat16_t* s_b = reinterpret_cast<const device bfloat16_t*>(sub) + size_t(bg) * uint(DIM);
            float4 s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < uint(HC); ++j) {
                s += cb[j * uint(HC) + i] * float4(v_tg[grp][j * 16u + d_chunk]);
            }
            const float4 px = po[i] * float4(*(const device packed_bfloat4*)(s_b + d));
            hb = packed_bfloat4(px + s);
            *(device packed_bfloat4*)(hout + size_t(bg) * uint(HC * DIM) + col) = hb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) v_tg[grp][ltid] = hb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    hb_reg[b] = hb;
    const float4 v = float4(hb);
    const float sq = simd_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (valid && lane == 0u) red_s[grp][lsg][b] = sq;

    float yb = 0.0f;
    if (valid) {
        const device float* pr = pre_in + size_t(bg) * uint(HC);
        float y = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(HC); ++j) {
            const float4 vj = float4(v_tg[grp][j * 16u + d_grp]);
            y += pr[j] * vj[d_el];
        }
        yb = float(bfloat16_t(y));
        xpre[size_t(bg) * uint(DIM) + tg * 64u + ltid] = bfloat16_t(yb);
    }
    const float s2 = simd_sum(yb * yb);
    if (valid && lane == 0u) red_s[grp][lsg][uint(BT_G) + b] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (ltid < 2u * b_cnt) {
    const uint kind = (ltid < b_cnt) ? 0u : 1u;
    const uint b = (kind == 0u) ? ltid : (ltid - b_cnt);
    const uint bg = b_start + b;
    const uint r = (kind == 0u) ? uint(MIX) : uint(MIX + 1);
    partial[size_t(bg) * uint(NPART * (MIX + 2)) + r * uint(NPART) + tg] =
        red_s[grp][0][kind * uint(BT_G) + b] + red_s[grp][1][kind * uint(BT_G) + b];
}

for (uint r0 = 0u; r0 < uint(MIX); r0 += 4u) {
    w_tile[grp][ltid] = *(const device float4*)(fn + size_t(r0 + grp) * uint(HC * DIM) + col);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint dr = 0u; dr < 4u; ++dr) {
        const float4 w = w_tile[dr][ltid];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < uint(BT_G); ++b) {
            const float4 vb = float4(hb_reg[b]);
            const float dot = simd_sum(vb.x * w.x + vb.y * w.y + vb.z * w.z + vb.w * w.w);
            if (b < b_cnt && lane == 0u) red_s[grp][lsg][dr * uint(BT_G) + b] = dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_n = 4u * b_cnt;
    if (ltid < out_n) {
        const uint dr = ltid / b_cnt;
        const uint b = ltid - dr * b_cnt;
        const uint bg = b_start + b;
        partial[size_t(bg) * uint(NPART * (MIX + 2)) + (r0 + dr) * uint(NPART) + tg] =
            red_s[grp][0][dr * uint(BT_G) + b] + red_s[grp][1][dr * uint(BT_G) + b];
    }
}
"""


@cache
def mix_partial_v4_kernel():
    return mx.fast.metal_kernel(
        name="v41_mix_partial_v4_b",
        input_names=["res", "fn", "sub", "post", "comb", "pre_in", "nb_buf"],
        output_names=["partial", "hout", "xpre"],
        header=_HEADER,
        source=_MIX_PARTIAL_V4_SRC,
    )


@cache
def mix_partial_fast_kernel():
    return mx.fast.metal_kernel(
        name="v41_mix_partial_fast_b",
        input_names=["res", "fn", "sub", "post", "comb", "pre_in", "nb_buf"],
        output_names=["partial", "hout", "xpre"],
        header=_HEADER,
        source=_MIX_PARTIAL_FAST_SRC,
    )


# Wave 31: 256-thread mix_final_fast_b with optional NEED_XN / NEED_XQ elision
# (0.000000 bit-exact to mix_final_b; skips unused xn/xq writes on 78/86 calls/step).
_MIX_FINAL_FAST_SRC = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const device float* p_b = partial + size_t(b) * uint(NPART * (MIX + 2));
    threadgroup float mixes[MIX + 1];
    threadgroup float coef[MIX];
    threadgroup float rs[1];
    if (tg == 0u) {
        const float e0 = eps[0], he = hc_eps[0], sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        const uint l = lane & 15u, j = l >> 2, k = l & 3u;
        const float b0 = base[lane & 3u], b1 = base[HC + (lane & 3u)], b2 = base[2 * HC + l];
        for (uint c_idx = sg; c_idx <= uint(MIX); c_idx += 8u) {
            float t = 0.0f;
            for (uint p = lane; p < uint(NPART); p += 32u) t += p_b[c_idx * uint(NPART) + p];
            t = simd_sum(t);
            if (lane == 0u) mixes[c_idx] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float r = rsqrt_mean_eps(mixes[MIX], float(HC * DIM), e0);
            static_assert(HC == 4, "lane layout assumes hc_mult == 4");
            if (lane < uint(HC)) {
                const float z = mixes[lane] * r * sc0 + b0;
                coef[lane] = 1.0f / (1.0f + metal::precise::exp(-z)) + he;
                const float z2 = mixes[lane + HC] * r * sc1 + b1;
                coef[HC + lane] = 2.0f * (1.0f / (1.0f + metal::precise::exp(-z2)));
            }
            float c = mixes[2 * HC + l] * r * sc2 + b2;
            float mrow = max(c, simd_shuffle_xor(c, 1u));
            mrow = max(mrow, simd_shuffle_xor(mrow, 2u));
            c = metal::precise::exp(c - mrow);
            float srow = c + simd_shuffle_xor(c, 1u);
            srow = srow + simd_shuffle_xor(srow, 2u);
            c = c / srow + he;
            float scol = c + simd_shuffle_xor(c, 4u);
            scol = scol + simd_shuffle_xor(scol, 8u);
            c = c / (scol + he);
            for (int it = 0; it < ITERS - 1; ++it) {
                srow = c + simd_shuffle_xor(c, 1u);
                srow = srow + simd_shuffle_xor(srow, 2u);
                c = c / (srow + he);
                scol = c + simd_shuffle_xor(c, 4u);
                scol = scol + simd_shuffle_xor(scol, 8u);
                c = c / (scol + he);
            }
            if (lane < 16u) coef[2 * HC + j * HC + k] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(MIX)) mix_out[size_t(b) * uint(MIX) + tid] = coef[tid];
        return;
    }
    const float e0 = eps[0];
    if (sg == 0u) {
        float t = 0.0f;
        for (uint p = lane; p < uint(NPART); p += 32u) t += p_b[uint(MIX + 1) * uint(NPART) + p];
        t = simd_sum(t);
        if (lane == 0u) rs[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = rsqrt_mean_eps(rs[0], float(DIM), e0);
    const device bfloat16_t* y_b = y + size_t(b) * uint(DIM);
    device bfloat16_t* xn_b = xn + (NEED_XN ? size_t(b) * uint(DIM) : 0ul);
    const uint n_chunks = uint(DIM) / 256u;
    const uint chunks_per_tg = (n_chunks + uint(N_NORM_TG) - 1u) / uint(N_NORM_TG);
    const uint c_start = (tg - 1u) * chunks_per_tg;
    const uint c_end = min(n_chunks, c_start + chunks_per_tg);
    for (uint ch = c_start; ch < c_end; ++ch) {
        const uint d = ch * 256u + tid;
        const float w = float(norm_w[d]), yv = float(y_b[d]);
        const float xb = float(bfloat16_t(w * (yv * r)));
        if (NEED_XN) xn_b[d] = bfloat16_t(xb);
        if (NEED_XQ) {
            const float s = act_scale(max(simd_max(abs(xb)), 1e-4f));
            store_val(xq, size_t(b) * uint(DIM) + d, act_quant_value(xb, s));
        }
    }
"""


@cache
def mix_final_fast_kernel():
    return mx.fast.metal_kernel(
        name="v41_mix_final_fast_b",
        input_names=["partial", "y", "norm_w", "scale", "base", "eps", "hc_eps"],
        output_names=["mix_out", "xn", "xq"],
        header=_HEADER,
        source=_MIX_FINAL_FAST_SRC,
    )


# ---------------------------------------------------------------------------
# Wave 7: Metal 4 NAX DSparkAttention (BF16 Q/KV -> FP32 NAX scores + FP32 sink
# softmax -> FP32 NAX P@V + fused in-register inverse RoPE + group-32 act_quant).
# Replaces FP32 SDPA + transpose + inverse RoPE + quantize_activation across 3 layers.
# Note: params and mask_starts must be >= 8 elements (device address space).
# ---------------------------------------------------------------------------
_DSPARK_ATTN_NAX_SRC = r"""
constexpr int BM = 16;
constexpr int BN = 32;
constexpr int BK = 64;
constexpr int D = 512;
constexpr int RD = 64;
constexpr int MAX_S = 192;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int h_tile = int(threadgroup_position_in_grid.x);
const int tok_idx = int(threadgroup_position_in_grid.y);
const int h0 = h_tile * BM;
const int L = int(params[0]);
const int S = int(params[1]);
const int b_stride = int(params[2]);
const int b = tok_idx / L;
const int mask_start = (HAS_MASK) ? int(mask_starts[b]) : 0;
const int mask_end   = (b_stride > 0) ? int(mask_starts[b_stride + b]) : S;
const float scale = 1.0f / sqrt(float(D));

threadgroup float scores_tg[BM * MAX_S];
threadgroup bfloat p_tg[BM * MAX_S];

device bfloat* q_ptr = const_cast<device bfloat*>(q_in) + ulong(tok_idx) * ulong(64 * D) + ulong(h0) * ulong(D);
device bfloat* kv_ptr = const_cast<device bfloat*>(kv_in) + ulong(b) * ulong(S * D);

constexpr auto score_desc = mpp::tensor_ops::matmul2d_descriptor(
    BM, BN, BK, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
);
mpp::tensor_ops::matmul2d<score_desc, metal::execution_simdgroup> mm_score;

for (int s0 = int(sg) * BN; s0 < S; s0 += 4 * BN) {
    auto c_acc = mm_score.get_destination_cooperative_tensor<
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>,
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>,
        float
    >();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_acc.get_capacity(); ++i) {
        if (c_acc.is_valid_element(i)) c_acc[i] = 0.0f;
    }
    const int rem_s = min(BN, S - s0);
    for (int k0 = 0; k0 < D; k0 += BK) {
        auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            q_ptr + k0, metal::dextents<int32_t, 2>(D, BM)
        );
        auto tK = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            kv_ptr + ulong(s0) * ulong(D) + k0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_score.run(tQ, tK, c_acc);
    }
    auto tOut = metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        scores_tg + s0, metal::dextents<int32_t, 2>(MAX_S, BM)
    );
    c_acc.store(tOut);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const int s_pad = ((S + 31) / 32) * 32;
for (int r = int(sg); r < BM; r += 4) {
    const float sink_val = float(attn_sink[h0 + r]);
    float m = sink_val;
    for (int s = int(lane); s < S; s += 32) {
        if (s >= mask_start && s < mask_end) {
            m = max(m, scores_tg[r * MAX_S + s] * scale);
        }
    }
    m = simd_max(m);
    float local_sum = (lane == 0u) ? exp(sink_val - m) : 0.0f;
    for (int s = int(lane); s < S; s += 32) {
        if (s >= mask_start && s < mask_end) {
            const float e = exp(scores_tg[r * MAX_S + s] * scale - m);
            scores_tg[r * MAX_S + s] = e;
            local_sum += e;
        } else {
            scores_tg[r * MAX_S + s] = 0.0f;
        }
    }
    const float inv_sum = 1.0f / simd_sum(local_sum);
    for (int s = int(lane); s < s_pad; s += 32) {
        p_tg[r * MAX_S + s] = (s < mask_end && s >= mask_start)
            ? bfloat(scores_tg[r * MAX_S + s] * inv_sum)
            : bfloat(0.0f);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto out_desc = mpp::tensor_ops::matmul2d_descriptor(
    BM, BN, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
);
mpp::tensor_ops::matmul2d<out_desc, metal::execution_simdgroup> mm_out;

threadgroup float* sg_out = scores_tg + sg * (BM * BN);
device bfloat* oq_base = oq_out + ulong(tok_idx) * ulong(64 * D) + ulong(h0) * ulong(D);
const device float* cos_row = cos_in + ulong(tok_idx) * ulong(RD / 2);
const device float* sin_row = sin_in + ulong(tok_idx) * ulong(RD / 2);

for (int t = 0; t < 4; ++t) {
    const int d0 = int(sg) * 128 + t * BN;
    auto c_out = mm_out.get_destination_cooperative_tensor<
        metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>,
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>,
        float
    >();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_out.get_capacity(); ++i) {
        if (c_out.is_valid_element(i)) c_out[i] = 0.0f;
    }
    for (int s0 = 0; s0 < S; s0 += 32) {
        const int rem_s = min(32, S - s0);
        auto tP = metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            p_tg + s0, metal::dextents<int32_t, 2>(MAX_S, BM)
        );
        auto tV = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            kv_ptr + ulong(s0) * ulong(D) + d0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_out.run(tP, tV, c_out);
    }
    auto tStore = metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        sg_out, metal::dextents<int32_t, 2>(BN, BM)
    );
    c_out.store(tStore);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_rope = (d0 >= (D - RD));
    const int rp = (d0 - (D - RD) + int(lane)) >> 1;
    const float cs = is_rope ? cos_row[rp] : 1.0f;
    const float sn = is_rope ? -sin_row[rp] : 0.0f;
    const bool is_odd = (lane & 1u) != 0u;

    for (int r = 0; r < BM; ++r) {
        float v = float(bfloat(sg_out[r * BN + int(lane)]));
        if (is_rope) {
            const float partner = simd_shuffle_xor(v, 1u);
            const float a = is_odd ? partner : v;
            const float b_v = is_odd ? v : partner;
            v = float(bfloat(is_odd ? (a * sn + b_v * cs) : (a * cs - b_v * sn)));
        }
        const float qscale = v41l_act_scale_f(max(simd_max(abs(v)), 1e-4f));
        oq_base[ulong(r) * ulong(D) + ulong(d0 + int(lane))] = bfloat(v41l_act_quant_val(v, qscale));
    }
}
"""


@cache
def dspark_attn_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_attn_nax",
        input_names=["q_in", "kv_in", "attn_sink", "cos_in", "sin_in", "mask_starts", "params"],
        output_names=["oq_out"],
        header=_NAX_LAYER_HDR,
        source=_DSPARK_ATTN_NAX_SRC,
    )


_DSPARK_ATTN_NAX_ROPEQ_SRC = (
    _DSPARK_ATTN_NAX_SRC.replace(
        "threadgroup bfloat p_tg[BM * MAX_S];",
        "threadgroup bfloat p_tg[BM * MAX_S];\nthreadgroup bfloat q_rope_tg[BM * RD];",
    )
    .replace(
        "for (int s0 = int(sg) * BN; s0 < S; s0 += 4 * BN) {",
        """{
    const device float* cos_r = cos_in + ulong(tok_idx) * ulong(RD / 2);
    const device float* sin_r = sin_in + ulong(tok_idx) * ulong(RD / 2);
    const float cs = cos_r[lane], sn = sin_r[lane];
    for (int r = int(sg); r < BM; r += 4) {
        const device bfloat* qp = q_ptr + ulong(r) * ulong(D) + ulong(D - RD) + ulong(lane) * 2ul;
        const float a = float(qp[0]), b_v = float(qp[1]);
        q_rope_tg[r * RD + int(lane) * 2 + 0] = bfloat(a * cs - b_v * sn);
        q_rope_tg[r * RD + int(lane) * 2 + 1] = bfloat(a * sn + b_v * cs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (int s0 = int(sg) * BN; s0 < S; s0 += 4 * BN) {""",
    )
    .replace(
        """    for (int k0 = 0; k0 < D; k0 += BK) {
        auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            q_ptr + k0, metal::dextents<int32_t, 2>(D, BM)
        );
        auto tK = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            kv_ptr + ulong(s0) * ulong(D) + k0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_score.run(tQ, tK, c_acc);
    }""",
        """    for (int k0 = 0; k0 < D; k0 += BK) {
        auto tK = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            kv_ptr + ulong(s0) * ulong(D) + k0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        if (k0 == (D - RD)) {
            auto tQr = metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                q_rope_tg, metal::dextents<int32_t, 2>(RD, BM)
            );
            mm_score.run(tQr, tK, c_acc);
        } else {
            auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                q_ptr + k0, metal::dextents<int32_t, 2>(D, BM)
            );
            mm_score.run(tQ, tK, c_acc);
        }
    }""",
    )
)


@cache
def dspark_attn_nax_ropeq_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_attn_nax_ropeq",
        input_names=["q_in", "kv_in", "attn_sink", "cos_in", "sin_in", "mask_starts", "params"],
        output_names=["oq_out"],
        header=_NAX_LAYER_HDR,
        source=_DSPARK_ATTN_NAX_ROPEQ_SRC,
    )


# Wave 31C: Split-KV DSpark NAX attention (rings_in [B, TOP, 512] + draft_in [B, L, 512], TOP % 32 == 0).
# Eliminates 3x mx.concatenate([rings, draft_kv], axis=1) copies per step (0.000000 bit-exact).
_DSPARK_ATTN_NAX_SPLIT_SRC = (
    _DSPARK_ATTN_NAX_SRC.replace(
        "const int b_stride = int(params[2]);",
        "const int b_stride = int(params[2]);\nconst int TOP = int(params[3]);",
    )
    .replace(
        "device bfloat* kv_ptr = const_cast<device bfloat*>(kv_in) + ulong(b) * ulong(S * D);",
        "device bfloat* ring_ptr = const_cast<device bfloat*>(rings_in) + ulong(b) * ulong(TOP * D);\n"
        "device bfloat* draft_ptr = const_cast<device bfloat*>(draft_in) + ulong(b) * ulong(L * D);",
    )
    .replace(
        """    const int rem_s = min(BN, S - s0);
    for (int k0 = 0; k0 < D; k0 += BK) {
        auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            q_ptr + k0, metal::dextents<int32_t, 2>(D, BM)
        );
        auto tK = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            kv_ptr + ulong(s0) * ulong(D) + k0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_score.run(tQ, tK, c_acc);
    }""",
        """    const int rem_s = (s0 < TOP) ? min(BN, TOP - s0) : min(BN, S - s0);
    device bfloat* k_blk = (s0 < TOP)
        ? (ring_ptr + ulong(s0) * ulong(D))
        : (draft_ptr + ulong(s0 - TOP) * ulong(D));
    for (int k0 = 0; k0 < D; k0 += BK) {
        auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            q_ptr + k0, metal::dextents<int32_t, 2>(D, BM)
        );
        auto tK = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            k_blk + k0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_score.run(tQ, tK, c_acc);
    }""",
    )
    .replace(
        """    for (int s0 = 0; s0 < S; s0 += 32) {
        const int rem_s = min(32, S - s0);
        auto tP = metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            p_tg + s0, metal::dextents<int32_t, 2>(MAX_S, BM)
        );
        auto tV = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            kv_ptr + ulong(s0) * ulong(D) + d0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_out.run(tP, tV, c_out);
    }""",
        """    for (int s0 = 0; s0 < S; s0 += 32) {
        const int rem_s = (s0 < TOP) ? min(32, TOP - s0) : min(32, S - s0);
        device bfloat* v_blk = (s0 < TOP)
            ? (ring_ptr + ulong(s0) * ulong(D))
            : (draft_ptr + ulong(s0 - TOP) * ulong(D));
        auto tP = metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            p_tg + s0, metal::dextents<int32_t, 2>(MAX_S, BM)
        );
        auto tV = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            v_blk + d0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_out.run(tP, tV, c_out);
    }""",
    )
)

_DSPARK_ATTN_NAX_ROPEQ_SPLIT_SRC = (
    _DSPARK_ATTN_NAX_SPLIT_SRC.replace(
        "threadgroup bfloat p_tg[BM * MAX_S];",
        "threadgroup bfloat p_tg[BM * MAX_S];\nthreadgroup bfloat q_rope_tg[BM * RD];",
    )
    .replace(
        "for (int s0 = int(sg) * BN; s0 < S; s0 += 4 * BN) {",
        """{
    const device float* cos_r = cos_in + ulong(tok_idx) * ulong(RD / 2);
    const device float* sin_r = sin_in + ulong(tok_idx) * ulong(RD / 2);
    const float cs = cos_r[lane], sn = sin_r[lane];
    for (int r = int(sg); r < BM; r += 4) {
        const device bfloat* qp = q_ptr + ulong(r) * ulong(D) + ulong(D - RD) + ulong(lane) * 2ul;
        const float a = float(qp[0]), b_v = float(qp[1]);
        q_rope_tg[r * RD + int(lane) * 2 + 0] = bfloat(a * cs - b_v * sn);
        q_rope_tg[r * RD + int(lane) * 2 + 1] = bfloat(a * sn + b_v * cs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (int s0 = int(sg) * BN; s0 < S; s0 += 4 * BN) {""",
    )
    .replace(
        """    for (int k0 = 0; k0 < D; k0 += BK) {
        auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            q_ptr + k0, metal::dextents<int32_t, 2>(D, BM)
        );
        auto tK = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            k_blk + k0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        mm_score.run(tQ, tK, c_acc);
    }""",
        """    for (int k0 = 0; k0 < D; k0 += BK) {
        auto tK = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            k_blk + k0, metal::dextents<int32_t, 2>(D, rem_s)
        );
        if (k0 == (D - RD)) {
            auto tQr = metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                q_rope_tg, metal::dextents<int32_t, 2>(RD, BM)
            );
            mm_score.run(tQr, tK, c_acc);
        } else {
            auto tQ = metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                q_ptr + k0, metal::dextents<int32_t, 2>(D, BM)
            );
            mm_score.run(tQ, tK, c_acc);
        }
    }""",
    )
)


@cache
def dspark_attn_nax_split_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_attn_nax_split",
        input_names=["q_in", "rings_in", "draft_in", "attn_sink", "cos_in", "sin_in", "mask_starts", "params"],
        output_names=["oq_out"],
        header=_NAX_LAYER_HDR,
        source=_DSPARK_ATTN_NAX_SPLIT_SRC,
    )


@cache
def dspark_attn_nax_ropeq_split_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_attn_nax_ropeq_split",
        input_names=["q_in", "rings_in", "draft_in", "attn_sink", "cos_in", "sin_in", "mask_starts", "params"],
        output_names=["oq_out"],
        header=_NAX_LAYER_HDR,
        source=_DSPARK_ATTN_NAX_ROPEQ_SPLIT_SRC,
    )


# Wave 31C: Batched physical-ring scatter kernel (replaces 3*B per-request mx.concatenate launches).
# Copies 1 row of D=512 bf16 (1024 bytes = 64 uint4) per threadgroup of 64 threads.
_DSPARK_RING_UPDATE_BATCH_SRC = r"""
const uint row_id = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint W = uint(old_rings_shape[1]);
const uint b = row_id / W;
const uint w = row_id - b * W;
const uint slot = uint(meta[b * 3u + 0u]);
const uint len  = uint(meta[b * 3u + 1u]);
const uint src  = uint(meta[b * 3u + 2u]);
const uint delta = (w >= slot) ? (w - slot) : (w + W - slot);

const device uint4* src_p = (delta < len)
    ? ((const device uint4*)(new_kv) + ulong(src + delta) * 64ul)
    : ((const device uint4*)(old_rings) + ulong(row_id) * 64ul);
device uint4* dst_p = (device uint4*)(out_rings) + ulong(row_id) * 64ul;
dst_p[tid] = src_p[tid];
"""


@cache
def dspark_ring_update_batch_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_ring_update_batch",
        input_names=["old_rings", "new_kv", "meta"],
        output_names=["out_rings"],
        source=_DSPARK_RING_UPDATE_BATCH_SRC,
    )


# Wave 40B: 8-layer coalesced uint4 batch tree window commit kernel.
# Replaces N_nonlin * 40 separate `mx.take(full_r, win_idx, axis=1)` launches (240..400 launches)
# with 5 coalesced uint4 launches across all 40 layers (-0.7 to -1.1ms GPU + -1.0ms CPU at B=16!).
_BATCH_TREE_WIN_COMMIT_8L_SRC = r"""
const uint tid = thread_index_in_threadgroup; // 0..127
const uint k_idx = threadgroup_position_in_grid.x; // 0..N_NONLIN-1
const uint layer_slot = threadgroup_position_in_grid.y; // 0..N_LAYERS-1 (<= 7)
const uint stride_rows = uint(meta[0]); // W + MAX_R
const uint wrow_u4 = uint(meta[1]);     // WROW / 16
const uint W = uint(meta[2]);           // window_size (128)
const uint req_idx = uint(req_map[k_idx]);

const device uint4* src_base = nullptr;
device uint4* dst_base = nullptr;
switch (layer_slot) {
    case 0: src_base = (const device uint4*)f0; dst_base = (device uint4*)o0; break;
    case 1: src_base = (const device uint4*)f1; dst_base = (device uint4*)o1; break;
    case 2: src_base = (const device uint4*)f2; dst_base = (device uint4*)o2; break;
    case 3: src_base = (const device uint4*)f3; dst_base = (device uint4*)o3; break;
    case 4: src_base = (const device uint4*)f4; dst_base = (device uint4*)o4; break;
    case 5: src_base = (const device uint4*)f5; dst_base = (device uint4*)o5; break;
    case 6: src_base = (const device uint4*)f6; dst_base = (device uint4*)o6; break;
    case 7: src_base = (const device uint4*)f7; dst_base = (device uint4*)o7; break;
}
const device int* widx = win_idx + size_t(k_idx) * W;
const device uint4* req_src = src_base + size_t(req_idx) * stride_rows * wrow_u4;
device uint4* req_dst = dst_base + size_t(k_idx) * W * wrow_u4;

// 4 simdgroups x 32 lanes: each simdgroup copies rows strided by 4 with coalesced 16B loads/stores.
const uint sg = tid >> 5;
const uint lane = tid & 31;
for (uint r_blk = sg; r_blk < W; r_blk += 4) {
    const uint src_r = uint(widx[r_blk]);
    const device uint4* sr = req_src + size_t(src_r) * wrow_u4;
    device uint4* dr = req_dst + size_t(r_blk) * wrow_u4;
    for (uint c = lane; c < wrow_u4; c += 32) {
        dr[c] = sr[c];
    }
}
"""


@cache
def batch_tree_win_commit_8l_kernel():
    return mx.fast.metal_kernel(
        name="v41_batch_tree_win_commit_8l",
        input_names=["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "win_idx", "req_map", "meta"],
        output_names=["o0", "o1", "o2", "o3", "o4", "o5", "o6", "o7"],
        source=_BATCH_TREE_WIN_COMMIT_8L_SRC,
    )


# Wave 42B: 4-layer split-buffer coalesced uint4 window commit (old [B, W, WROW] + pk [T_N, WROW] -> new [B, W, WROW]).
# Pairs with win_tail=True NAX attention to eliminate all 40x batch_tree_win_pack_var launches (89MB/step!).
_BATCH_TREE_WIN_COMMIT_SPLIT_4L_SRC = r"""
const uint tid = thread_index_in_threadgroup; // 0..127
const uint req_idx = threadgroup_position_in_grid.x; // 0..B-1
const uint layer_slot = threadgroup_position_in_grid.y; // 0..3
const uint w_tot = uint(meta[0]);   // B * W
const uint wrow_u4 = uint(meta[1]); // WROW / 16
const uint W = uint(meta[2]);       // window_size (128)

const device uint4* old_base = nullptr;
const device uint4* pk_base = nullptr;
device uint4* dst_base = nullptr;
switch (layer_slot) {
    case 0: old_base = (const device uint4*)old0; pk_base = (const device uint4*)pk0; dst_base = (device uint4*)o0; break;
    case 1: old_base = (const device uint4*)old1; pk_base = (const device uint4*)pk1; dst_base = (device uint4*)o1; break;
    case 2: old_base = (const device uint4*)old2; pk_base = (const device uint4*)pk2; dst_base = (device uint4*)o2; break;
    case 3: old_base = (const device uint4*)old3; pk_base = (const device uint4*)pk3; dst_base = (device uint4*)o3; break;
}
const device int* widx = win_idx + size_t(req_idx) * W;
device uint4* req_dst = dst_base + size_t(req_idx) * W * wrow_u4;

const uint sg = tid >> 5;
const uint lane = tid & 31;
for (uint r_blk = sg; r_blk < W; r_blk += 4) {
    const uint src_r = uint(widx[r_blk]);
    const device uint4* sr = (src_r >= w_tot)
        ? (pk_base + size_t(src_r - w_tot) * wrow_u4)
        : (old_base + size_t(src_r) * wrow_u4);
    device uint4* dr = req_dst + size_t(r_blk) * wrow_u4;
    for (uint c = lane; c < wrow_u4; c += 32) {
        dr[c] = sr[c];
    }
}
"""


@cache
def batch_tree_win_commit_split_4l_kernel():
    return mx.fast.metal_kernel(
        name="v41_batch_tree_win_commit_split_4l",
        input_names=["old0", "old1", "old2", "old3", "pk0", "pk1", "pk2", "pk3", "win_idx", "meta"],
        output_names=["o0", "o1", "o2", "o3"],
        source=_BATCH_TREE_WIN_COMMIT_SPLIT_4L_SRC,
    )


# Wave 42C: Fused 3-layer DSpark append (kv_norm + RoPE + group-32 act_quant across all 3 stages in 1 launch!)
_DSPARK_APPEND_NRAQ_3L_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint stg = threadgroup_position_in_grid.y;
    const uint n_rows = uint(kv3_shape[0]);
    const device bfloat16_t* src = kv3 + (size_t(row) * 3ul + size_t(stg)) * 512ul;
    const device bfloat16_t* nw = (stg == 0u) ? nw0 : ((stg == 1u) ? nw1 : nw2);
    const device float* cos_r = cosv + size_t(row) * 32ul;
    const device float* sin_r = sinv + size_t(row) * 32ul;
    device bfloat16_t* dst = out3 + (size_t(stg) * size_t(n_rows) + size_t(row)) * 512ul;

    threadgroup float red[4];
    threadgroup float kvn[512];

    float sk = 0.0f;
    #pragma clang loop unroll(full)
    for (uint d = tid; d < 512u; d += 128u) {
        const float v = float(src[d]);
        sk += v * v;
    }
    sk = simd_sum(sk);
    if (lane == 0u) red[sg] = sk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rk = rsqrt_mean_eps(red[0] + red[1] + red[2] + red[3], 512.0f, eps[0]);

    #pragma clang loop unroll(full)
    for (uint d = tid; d < 512u; d += 128u) {
        kvn[d] = float(bfloat16_t(float(nw[d]) * (float(src[d]) * rk)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint d = tid; d < 512u; d += 128u) {
        float v = kvn[d];
        if (d >= 448u) {
            const uint p = (d - 448u) >> 1;
            const float a = kvn[d & ~1u], bv = kvn[d | 1u];
            const float cs = cos_r[p], sn = sin_r[p];
            v = float(bfloat16_t((d & 1u) ? (a * sn + bv * cs) : (a * cs - bv * sn)));
        }
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        dst[d] = bfloat16_t(act_quant_value(v, s));
    }
"""


@cache
def dspark_append_nraq_3l_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_append_nraq_3l",
        input_names=["kv3", "nw0", "nw1", "nw2", "cosv", "sinv", "eps"],
        output_names=["out3"],
        header=_HEADER,
        source=_DSPARK_APPEND_NRAQ_3L_SRC,
    )


# Wave 42C: Fused 3-layer DSpark ring scatter (1 launch updates all 3 rings [B, W, 512]).
_DSPARK_RING_UPD_3L_SRC = r"""
    const uint row_id = threadgroup_position_in_grid.x;
    const uint stg = threadgroup_position_in_grid.y;
    const uint tid = thread_index_in_threadgroup;
    const uint W = uint(old0_shape[1]);
    const uint n_rows = uint(new3_shape[1]);
    const uint b = row_id / W;
    const uint w = row_id - b * W;
    const uint slot = uint(meta[b * 3u + 0u]);
    const uint len  = uint(meta[b * 3u + 1u]);
    const uint src  = uint(meta[b * 3u + 2u]);
    const uint delta = (w >= slot) ? (w - slot) : (w + W - slot);

    const device uint4* old_p = (const device uint4*)((stg == 0u) ? old0 : ((stg == 1u) ? old1 : old2));
    const device uint4* new_p = (const device uint4*)new3 + size_t(stg) * size_t(n_rows) * 64ul;
    device uint4* dst_p = (device uint4*)((stg == 0u) ? out0 : ((stg == 1u) ? out1 : out2)) + ulong(row_id) * 64ul;
    const device uint4* src_p = (delta < len)
        ? (new_p + ulong(src + delta) * 64ul)
        : (old_p + ulong(row_id) * 64ul);
    dst_p[tid] = src_p[tid];
"""


@cache
def dspark_ring_upd_3l_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_ring_upd_3l",
        input_names=["old0", "old1", "old2", "new3", "meta"],
        output_names=["out0", "out1", "out2"],
        source=_DSPARK_RING_UPD_3L_SRC,
    )


# Wave 42C: Fused DSpark attn_mid (q_norm + kv_norm + RoPE + group-32 BF16 act_quant in 1 launch).
_DSPARK_ATTN_MID_SRC = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.y;
    const device bfloat16_t* qa_b = qa + size_t(b) * uint(QR);
    const device bfloat16_t* kv_b = kv + size_t(b) * 512ul;
    const device float* cos_b = cosv + size_t(b) * 32ul;
    const device float* sin_b = sinv + size_t(b) * 32ul;
    device bfloat16_t* qr_b = qr + size_t(b) * uint(QR);
    device bfloat16_t* dkv_b = dkv + size_t(b) * 512ul;

    threadgroup float red_q[4];
    threadgroup float red_k[4];
    threadgroup float kvn[512];

    float sq = 0.0f;
    for (uint d = tid; d < uint(QR); d += 128u) { const float v = float(qa_b[d]); sq += v * v; }
    sq = simd_sum(sq);
    float sk = 0.0f;
    #pragma clang loop unroll(full)
    for (uint d = tid; d < 512u; d += 128u) { const float v = float(kv_b[d]); sk += v * v; }
    sk = simd_sum(sk);
    if (lane == 0u) { red_q[sg] = sq; red_k[sg] = sk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rq = rsqrt_mean_eps(red_q[0] + red_q[1] + red_q[2] + red_q[3], float(QR), eps[0]);
    const float rk = rsqrt_mean_eps(red_k[0] + red_k[1] + red_k[2] + red_k[3], 512.0f, eps[0]);

    for (uint d = tid; d < uint(QR); d += 128u) {
        const float v = float(bfloat16_t(float(qnw[d]) * (float(qa_b[d]) * rq)));
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        qr_b[d] = bfloat16_t(act_quant_value(v, s));
    }
    #pragma clang loop unroll(full)
    for (uint d = tid; d < 512u; d += 128u) {
        kvn[d] = float(bfloat16_t(float(kvnw[d]) * (float(kv_b[d]) * rk)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint d = tid; d < 512u; d += 128u) {
        float v = kvn[d];
        if (d >= 448u) {
            const uint p = (d - 448u) >> 1;
            const float a = kvn[d & ~1u], bv = kvn[d | 1u];
            const float cs = cos_b[p], sn = sin_b[p];
            v = float(bfloat16_t((d & 1u) ? (a * sn + bv * cs) : (a * cs - bv * sn)));
        }
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        dkv_b[d] = bfloat16_t(act_quant_value(v, s));
    }
"""


@cache
def dspark_attn_mid_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_attn_mid",
        input_names=["qa", "kv", "qnw", "kvnw", "cosv", "sinv", "eps"],
        output_names=["qr", "dkv"],
        header=_HEADER,
        source=_DSPARK_ATTN_MID_SRC,
    )
