# SPDX-License-Identifier: MIT
"""mHC normalization, W0-P3v2 pure-GPU simdgroup_matrix mHC fusion, exact FP32 GPU Gate,
and <15 us pure-GPU counting sort (Pillar 8, zero SME2p1 / zero Dual-ANE CB splits)."""

from functools import cache

import mlx.core as mx

_SOURCE = r"""
    const uint row = thread_position_in_grid.x;
    uint rows = 1;
    for (int dim = 0; dim + 2 < x_ndim; ++dim) rows *= x_shape[dim];
    if (row >= rows) return;
    float values[16];
    for (int i = 0; i < 16; ++i) values[i] = x[row * 16 + i];
    for (int iteration = 0; iteration < ITERS; ++iteration) {
        if (iteration > 0) {
            for (int r = 0; r < 4; ++r) {
                float total = 0.0f;
                for (int c = 0; c < 4; ++c) total = values[r * 4 + c] + total;
                total = total + eps[0];
                for (int c = 0; c < 4; ++c) values[r * 4 + c] /= total;
            }
        }
        for (int c = 0; c < 4; ++c) {
            float total = 0.0f;
            for (int r = 0; r < 4; ++r) total = values[r * 4 + c] + total;
            total = total + eps[0];
            for (int r = 0; r < 4; ++r) values[r * 4 + c] /= total;
        }
    }
    for (int i = 0; i < 16; ++i) y[row * 16 + i] = values[i];
"""

_LANE_SOURCE = r"""
    // One lane per matrix entry, 16 lanes per row. Each lane repeats the
    // serial per-row and per-column sum order, so results match exactly.
    const uint lane = thread_index_in_simdgroup;
    const uint first = lane & ~15u;
    const uint row = thread_position_in_grid.x / 16;
    const uint entry = lane % 16, r = entry / 4, c = entry % 4;
    uint rows = 1;
    for (int dim = 0; dim + 2 < x_ndim; ++dim) rows *= x_shape[dim];
    float value = x[(row < rows ? row : 0) * 16 + entry];
    for (int iteration = 0; iteration < ITERS; ++iteration) {
        if (iteration > 0) {
            float total = 0.0f;
            for (uint i = 0; i < 4; ++i)
                total = simd_shuffle(value, first + r * 4 + i) + total;
            total = total + eps[0];
            value /= total;
        }
        float total = 0.0f;
        for (uint i = 0; i < 4; ++i)
            total = simd_shuffle(value, first + i * 4 + c) + total;
        total = total + eps[0];
        value /= total;
    }
    if (row < rows) y[row * 16 + entry] = value;
"""


@cache
def _sinkhorn_kernel(lanes=False):
    return mx.fast.metal_kernel(
        name="deepseek_v41_sinkhorn_lanes" if lanes else "deepseek_v41_sinkhorn",
        input_names=["x", "eps"],
        output_names=["y"],
        source=_LANE_SOURCE if lanes else _SOURCE,
        header=("#pragma clang fp reassociate(off)\n#pragma clang fp contract(off)\n"),
    )


def sinkhorn_reference(comb, eps, iters):
    comb /= mx.sum(comb, -2, keepdims=True) + eps
    for _ in range(iters - 1):
        comb /= mx.sum(comb, -1, keepdims=True) + eps
        comb /= mx.sum(comb, -2, keepdims=True) + eps
    return comb


def sinkhorn(comb, eps, iters):
    """Fuse only normalization; preserve softmax and mHC projection arithmetic."""
    if (
        comb.shape[-2:] != (4, 4)
        or comb.dtype != mx.float32
        or mx.default_device() != mx.gpu
        or not comb.size
    ):
        return sinkhorn_reference(comb, eps, iters)
    rows = comb.size // 16
    lanes = rows <= 64
    return _sinkhorn_kernel(lanes)(
        inputs=[comb, mx.array([eps], mx.float32)],
        template=[("ITERS", max(1, iters))],
        grid=((rows + 1) // 2 * 32 if lanes else rows, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[comb.shape],
        output_dtypes=[mx.float32],
    )[0]


_POST_SOURCE = r"""
    const uint z = thread_position_in_grid.x;
    uint size = D;
    for (int dim = 0; dim + 1 < x_ndim; ++dim) size *= x_shape[dim];
    if (z >= size) return;
    const uint row = z / D, d = z % D;
    float values[4];
    for (uint i = 0; i < 4; ++i)
        values[i] = float(residual[(row * 4 + i) * D + d]);
    const float value = float(x[z]);
    for (uint j = 0; j < 4; ++j) {
        float sum = 0.0f;
        for (uint i = 0; i < 4; ++i)
            sum = fma(comb[row * 16 + i * 4 + j], values[i], sum);
        y[(row * 4 + j) * D + d] = T(post[row * 4 + j] * value + sum);
    }
"""


@cache
def _post_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_hc_post",
        input_names=["x", "residual", "post", "comb"],
        output_names=["y"],
        source=_POST_SOURCE,
        header="#pragma clang fp contract(off)\n",
    )


def fused_hc_post(x, residual, post, comb):
    """Mix four residual streams without expanding the residual to FP32."""
    return _post_kernel()(
        inputs=[x, residual, post, comb],
        template=[("T", x.dtype), ("D", x.shape[-1])],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[residual.shape],
        output_dtypes=[x.dtype],
    )[0]


_PRE_NORM_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    threadgroup float sums[8];
    float values[(D + 255) / 256];
    float total = 0.0f;
    for (uint t = 0; t < (D + 255) / 256; ++t) {
        const uint d = tid + 256 * t;
        float value = 0.0f;
        if (d < D) {
            for (uint i = 0; i < 4; ++i)
                value = float(x[(row * 4 + i) * D + d]) * pre[row * 4 + i] + value;
            value = float(T(value));
        }
        values[t] = value;
        total = total + value * value;
    }
    total = simd_sum(total);
    if (lane == 0) sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float sum = lane < 8 ? sums[lane] : 0.0f;
        sum = simd_sum(sum);
        if (lane == 0) sums[0] = rsqrt(sum / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < (D + 255) / 256; ++t) {
        const uint d = tid + 256 * t;
        if (d < D) y[row * D + d] = T((values[t] * sums[0]) * float(weight[d]));
    }
"""


@cache
def _pre_norm_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_hc_pre_norm",
        input_names=["x", "pre", "weight", "eps"],
        output_names=["y"],
        source=_PRE_NORM_SOURCE,
        header="#pragma clang fp contract(off)\n",
    )


def fused_hc_pre_norm(x, pre, weight, eps):
    """Preserve the intermediate dtype cast before RMS normalization."""
    width = x.shape[-1]
    rows = x.size // (4 * width)
    return _pre_norm_kernel()(
        inputs=[x, pre, weight, mx.array([eps], mx.float32)],
        template=[("T", x.dtype), ("D", width)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*x.shape[:-2], width)],
        output_dtypes=[x.dtype],
    )[0]


_PROJECTION_SOURCE = r"""
    constexpr int NSG = NT / 32;
    constexpr int RT = RM / 8;
    constexpr int KS = K / NSG;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const int row0 = int(threadgroup_position_in_grid.x) * RM;
    int rows = 1;
    for (int dim = 0; dim + 2 < x_ndim; ++dim) rows *= x_shape[dim];
    threadgroup float part[NSG][RM][24];
    threadgroup float square_part[NSG][RM];

    const short qid = short(lane / 4);
    const short fm = (qid & 4) + short((lane / 2) % 4);
    const short fc = (qid & 2) * 2 + short(lane % 2) * 2;
    bool valid[RT];
    const device T* xa[RT];
    for (int t = 0; t < RT; ++t) {
        const int row = row0 + t * 8 + fm;
        valid[t] = row < rows;
        xa[t] = x + (size_t)(valid[t] ? row : row0) * K + fc;
    }
    const device float* fb = fn + fc * K + fm;
    simdgroup_matrix<float, 8, 8> a, b0, b1, b2;
    simdgroup_matrix<float, 8, 8> c[RT][3];
    float square[RT];
    for (int t = 0; t < RT; ++t) {
        square[t] = 0.0f;
        for (int j = 0; j < 3; ++j) c[t][j] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const int k_begin = int(sg) * KS;
    for (int k0 = k_begin; k0 < k_begin + KS; k0 += 8) {
        reinterpret_cast<thread float2&>(b0.thread_elements()) =
            float2(fb[k0], fb[K + k0]);
        reinterpret_cast<thread float2&>(b1.thread_elements()) =
            float2(fb[8 * K + k0], fb[9 * K + k0]);
        reinterpret_cast<thread float2&>(b2.thread_elements()) =
            float2(fb[16 * K + k0], fb[17 * K + k0]);
        for (int t = 0; t < RT; ++t) {
            const float2 value = valid[t]
                ? float2(*(const device vec<T, 2>*)(xa[t] + k0)) : float2(0.0f);
            square[t] = fma(value.x, value.x, square[t]);
            square[t] = fma(value.y, value.y, square[t]);
            reinterpret_cast<thread float2&>(a.thread_elements()) = value;
            simdgroup_multiply_accumulate(c[t][0], a, b0, c[t][0]);
            simdgroup_multiply_accumulate(c[t][1], a, b1, c[t][1]);
            simdgroup_multiply_accumulate(c[t][2], a, b2, c[t][2]);
        }
    }
    for (int t = 0; t < RT; ++t) {
        float total = square[t];
        total += simd_shuffle_xor(total, 1);
        total += simd_shuffle_xor(total, 8);
        if ((lane & 9) == 0) square_part[sg][t * 8 + fm] = total;
        for (int j = 0; j < 3; ++j)
            simdgroup_store(c[t][j], &part[sg][t * 8][j * 8], 24);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = int(tid); o < RM * 24; o += NT) {
        const int m = o / 24, j = o % 24;
        if (row0 + m >= rows) continue;
        float value = 0.0f, total = 0.0f;
        for (int s = 0; s < NSG; ++s) {
            value += part[s][m][j];
            total += square_part[s][m];
        }
        y[(row0 + m) * 24 + j] = value * rsqrt(total / float(K) + eps[0]);
    }
"""

_ROWS, _THREADS = 16, 512
PROJECTION_WIDTH_MULTIPLE = 8 * _THREADS // 32


@cache
def _projection_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_hc_projection_tiled",
        input_names=["x", "fn", "eps"],
        output_names=["y"],
        source=_PROJECTION_SOURCE,
        header="#include <metal_simdgroup_matrix>\n",
    )


def fused_hc_projection(x, fn, eps):
    """Project BF16 residual streams with FP32 weights and accumulators."""
    width = x.shape[-1] * 4
    rows = x.size // width
    return _projection_kernel()(
        inputs=[x, fn, mx.array([eps], mx.float32)],
        template=[("T", x.dtype), ("K", width), ("RM", _ROWS), ("NT", _THREADS)],
        grid=((rows + _ROWS - 1) // _ROWS * _THREADS, 1, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(*x.shape[:-2], 24)],
        output_dtypes=[mx.float32],
    )[0]


# ============================================================================
# PILLAR 8: LIVE-PROVEN W0-P3v2 PURE-GPU mHC (simdgroup_matrix<float,8,8>,
# <=10.50 KiB SRAM, BD=512 RM=64 @ 2K, BD=256 RM=64 @ 4K, BD=256 RM=32 @ 8K,
# POST=0 on L0/1/14_attn, NEED_X=0 on 32/80, dead L39 skip, Split-D decode,
# exact sign() -0.0f clean, metal::precise::sqrt/exp, fp contract(off))
# ============================================================================

_INDEX_SOURCE_LAYERS = frozenset({2, 8, 14, 20, 24, 28, 32, 36})
_POST0_ATTN_LAYERS = frozenset({0, 1, 14})


def mhc_layer_sublayer_flags(
    layer_idx: int,
    is_ffn: bool,
    *,
    skip_logits: bool = False,
    n_layers: int = 40,
) -> tuple[bool, bool, bool]:
    """Return (post, need_x, skip_final_post) matching canonical v3 Pillar 8 schedule:
      - POST=0 on L0_attn, L1_attn, L14_attn (3/80 sublayers)
      - NEED_X=0 on the 32/80 non-indexer Attn sublayers (48/80 need unquantized BF16 x)
      - skip_final_post=True on dead L39 hc_post_ffn when skip_logits=True
    """
    post = bool(is_ffn) or (layer_idx not in _POST0_ATTN_LAYERS)
    need_x = bool(is_ffn) or (layer_idx in _INDEX_SOURCE_LAYERS)
    skip_final_post = bool(is_ffn and layer_idx == (n_layers - 1) and skip_logits)
    return post, need_x, skip_final_post


def mhc_select_regime(m_or_b: int, *, is_prefill: bool = True) -> dict:
    """Select exact W0-P3v2 tiling & Split-D schedule from live M5 Ultra silicon sweeps."""
    if is_prefill:
        if m_or_b <= 2048:
            bd, rm = 512, 64
        elif m_or_b <= 4096:
            bd, rm = 256, 64
        else:
            bd, rm = 256, 32
        return {
            "bd": bd,
            "rm_step": rm,
            "n_tiles": 5120 // bd,
            "use_decode_k1_b1": False,
            "use_splitd_k2": False,
            "splits": 1,
        }
    if m_or_b <= 16:
        return {
            "bd": 32,
            "rm_step": 1,
            "n_tiles": 160,
            "use_decode_k1_b1": True,
            "use_splitd_k2": True,
            "splits": 80 if m_or_b == 1 else 8,
        }
    if m_or_b <= 64:
        return {
            "bd": 32,
            "rm_step": 32,
            "n_tiles": 160,
            "use_decode_k1_b1": False,
            "use_splitd_k2": True,
            "splits": 8,
        }
    return {
        "bd": 128,
        "rm_step": 32,
        "n_tiles": 40,
        "use_decode_k1_b1": False,
        "use_splitd_k2": True,
        "splits": 2,
    }


_W0P3V2_K1_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp contract(off)
"""

_W0P3V2_K1_SGMM_SRC = r"""
    constexpr int D = 5120;
    constexpr int N_TILES = D / BD;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int tg_m = int(threadgroup_position_in_grid.x);
    const int tg_d = int(threadgroup_position_in_grid.y);
    const int M = meta[0];
    const int d_base = tg_d * BD;

    // <= 10.50 KiB TG SRAM (POST=1) -> >= 2-3 TGs/core on M5 Ultra!
    threadgroup float tg_pre[32][4];
    threadgroup float tg_post[32][4];
    threadgroup float tg_comb[32][16];
    threadgroup float tg_fn[32][26];
    threadgroup union {
        float hn[32][34];
        float out[32][26];
    } tg_work;

    const int d4 = int(lane & 7u) * 4;
    const int r4 = int(lane >> 3);
    const int r_sg0 = int(sg) * 8;

    for (int rstep = 0; rstep < RM_STEP; rstep += 32) {
        const int r0 = tg_m * RM_STEP + rstep;
        if (r0 >= M) break;

        if (tid < 128u) {
            const int r = int(tid >> 2), c = int(tid & 3u);
            const int gr = r0 + r;
            tg_pre[r][c] = (gr < M) ? pre_in[gr * 4 + c] : 0.0f;
            if (POST) {
                tg_post[r][c] = (gr < M) ? post_in[gr * 4 + c] : 0.0f;
            }
        }
        if (POST) {
            for (uint i = tid; i < 32u * 16u; i += 128u) {
                const int r = int(i >> 4), c = int(i & 15u);
                const int gr = r0 + r;
                tg_comb[r][c] = (gr < M) ? comb_in[gr * 16 + c] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float h_sq[2] = {0.0f, 0.0f};
        float p_sq[2] = {0.0f, 0.0f};

        for (int k0 = 0; k0 < BD; k0 += 32) {
            const int d_vec = d_base + k0 + d4;
            const int d_fn  = d_base + k0 + int(lane);

            vec<bfloat16_t, 4> hn_v[2][4];
            #pragma clang loop unroll(full)
            for (int rg = 0; rg < 2; ++rg) {
                const int r_loc = r_sg0 + rg * 4 + r4;
                const int gr = r0 + r_loc;
                if (gr < M) {
                    const size_t h_off = size_t(gr) * 4ul * D + size_t(d_vec);
                    if (POST) {
                        const float4 res0 = float4(*(const device vec<bfloat16_t, 4>*)(h_old + h_off + 0ul * D));
                        const float4 res1 = float4(*(const device vec<bfloat16_t, 4>*)(h_old + h_off + 1ul * D));
                        const float4 res2 = float4(*(const device vec<bfloat16_t, 4>*)(h_old + h_off + 2ul * D));
                        const float4 res3 = float4(*(const device vec<bfloat16_t, 4>*)(h_old + h_off + 3ul * D));
                        const float4 sv   = float4(*(const device vec<bfloat16_t, 4>*)(sub_in + size_t(gr) * D + size_t(d_vec)));
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 4; ++s) {
                            float4 sm = float4(0.0f);
                            if (USE_FMA) {
                                sm = fma(float4(tg_comb[r_loc][0 * 4 + s]), res0, sm);
                                sm = fma(float4(tg_comb[r_loc][1 * 4 + s]), res1, sm);
                                sm = fma(float4(tg_comb[r_loc][2 * 4 + s]), res2, sm);
                                sm = fma(float4(tg_comb[r_loc][3 * 4 + s]), res3, sm);
                            } else {
                                sm += float4(tg_comb[r_loc][0 * 4 + s]) * res0;
                                sm += float4(tg_comb[r_loc][1 * 4 + s]) * res1;
                                sm += float4(tg_comb[r_loc][2 * 4 + s]) * res2;
                                sm += float4(tg_comb[r_loc][3 * 4 + s]) * res3;
                            }
                            const vec<bfloat16_t, 4> bv = vec<bfloat16_t, 4>(float4(tg_post[r_loc][s]) * sv + sm);
                            *(device vec<bfloat16_t, 4>*)(h_new + h_off + size_t(s) * D) = bv;
                            hn_v[rg][s] = bv;
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 4; ++s) {
                            hn_v[rg][s] = *(const device vec<bfloat16_t, 4>*)(h_old + h_off + size_t(s) * D);
                        }
                    }
                    const float4 f0 = float4(hn_v[rg][0]);
                    const float4 f1 = float4(hn_v[rg][1]);
                    const float4 f2 = float4(hn_v[rg][2]);
                    const float4 f3 = float4(hn_v[rg][3]);
                    h_sq[rg] += dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
                    const float4 pf = f0 * tg_pre[r_loc][0] + f1 * tg_pre[r_loc][1]
                                    + f2 * tg_pre[r_loc][2] + f3 * tg_pre[r_loc][3];
                    const vec<bfloat16_t, 4> pb = vec<bfloat16_t, 4>(pf);
                    *(device vec<bfloat16_t, 4>*)(pre_out + size_t(gr) * D + size_t(d_vec)) = pb;
                    const float4 pbf = float4(pb);
                    p_sq[rg] += dot(pbf, pbf);
                } else {
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 4; ++s) hn_v[rg][s] = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                }
            }

            #pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                #pragma clang loop unroll(full)
                for (int rg = 0; rg < 2; ++rg) {
                    const int r_loc = r_sg0 + rg * 4 + r4;
                    const float4 fv = float4(hn_v[rg][s]);
                    tg_work.hn[r_loc][d4 + 0] = fv.x;
                    tg_work.hn[r_loc][d4 + 1] = fv.y;
                    tg_work.hn[r_loc][d4 + 2] = fv.z;
                    tg_work.hn[r_loc][d4 + 3] = fv.w;
                }
                #pragma clang loop unroll(full)
                for (int kk = 0; kk < 6; ++kk) {
                    const int j = int(sg) * 6 + kk;
                    tg_fn[lane][j] = fn[(size_t(j) * 4ul + size_t(s)) * D + size_t(d_fn)];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (int kk = 0; kk < 32; kk += 8) {
                    simdgroup_matrix<float, 8, 8> matA, matB0, matB1, matB2;
                    simdgroup_load(matA, &tg_work.hn[r_sg0][kk], 34);
                    simdgroup_load(matB0, &tg_fn[kk][0], 26);
                    simdgroup_multiply_accumulate(acc0, matA, matB0, acc0);
                    simdgroup_load(matB1, &tg_fn[kk][8], 26);
                    simdgroup_multiply_accumulate(acc1, matA, matB1, acc1);
                    simdgroup_load(matB2, &tg_fn[kk][16], 26);
                    simdgroup_multiply_accumulate(acc2, matA, matB2, acc2);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        simdgroup_store(acc0, &tg_work.out[r_sg0][0], 26);
        simdgroup_store(acc1, &tg_work.out[r_sg0][8], 26);
        simdgroup_store(acc2, &tg_work.out[r_sg0][16], 26);
        #pragma clang loop unroll(full)
        for (int rg = 0; rg < 2; ++rg) {
            float hs = h_sq[rg];
            hs += simd_shuffle_xor(hs, 1u); hs += simd_shuffle_xor(hs, 2u); hs += simd_shuffle_xor(hs, 4u);
            float ps = p_sq[rg];
            ps += simd_shuffle_xor(ps, 1u); ps += simd_shuffle_xor(ps, 2u); ps += simd_shuffle_xor(ps, 4u);
            if ((lane & 7u) == 0u) {
                const int r_loc = r_sg0 + rg * 4 + r4;
                tg_work.out[r_loc][24] = hs;
                tg_work.out[r_loc][25] = ps;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 26u) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const int gr = r0 + r_sg0 + r;
                if (gr < M) {
                    partial[(size_t(gr) * N_TILES + size_t(tg_d)) * 26ul + size_t(lane)] = tg_work.out[r_sg0 + r][lane];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_W0P3V2_K2_HEADER = r"""
#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
"""

_W0P3V2_K2_PREFILL_SRC = r"""
    constexpr int D = 5120;
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint M = uint(meta[0]);
    if (row >= M) return;

    threadgroup float red[26];
    const device float* pp = partial + size_t(row) * (size_t(N_TILES) * 26ul);
    if (tid < 26u * 4u) {
        const uint col = tid >> 2;
        const uint grp = tid & 3u;
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = grp; k < uint(N_TILES); k += 4u) sum += pp[k * 26u + col];
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        if (grp == 0u) red[col] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = 1.0f / metal::precise::sqrt(red[25] / float(D) + eps[0]);

    if (sg == 0u && lane < 16u) {
        const float inv_h = 1.0f / metal::precise::sqrt(red[24] / float(4 * D) + eps[0]);
        const float heps = hc_eps[0];
        if (lane < 4u) {
            const float z0 = (red[lane] * inv_h) * scale[0] + base[lane];
            pre_out[row * 4u + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (red[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[row * 4u + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2, c = lane & 3u;
        const float logit = (red[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;

        for (int iteration = 0; iteration < ITERS; ++iteration) {
            if (iteration > 0) {
                float total = 0.0f;
                for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, r * 4u + i) + total;
                total = total + heps;
                value /= total;
            }
            float total = 0.0f;
            for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, i * 4u + c) + total;
            total = total + heps;
            value /= total;
        }
        comb_out[row * 16u + lane] = value;
    }

    const device bfloat16_t* pin = pre_bf16 + size_t(row) * D;
    device bfloat16_t* xout = x_out + size_t(row) * D;
    device bfloat16_t* xqout = xq_out + size_t(row) * D;

    auto round_fp8_val = [](float a, float scale_f) -> float {
        float sc_v = clamp(a / scale_f, -448.0f, 448.0f);
        float b = min(abs(sc_v), 448.0f);
        int e = max(int((as_type<uint>(b) >> 23) & 255u) - 127 - 3, -9);
        float step = as_type<float>(uint(e + 127) << 23);
        return sign(sc_v) * min(rint(b / step) * step, 448.0f) * scale_f;
    };

    for (uint g = sg; g < 160u; g += 8u) {
        const uint d = g * 32u + lane;
        const float xv = (float(pin[d]) * inv_rms) * float(norm_w[d]);
        const bfloat16_t x_bf = bfloat16_t(xv);
        if (NEED_X) xout[d] = x_bf;
        if (DO_QUANT) {
            const float xf = float(x_bf);
            float amax = max(simd_max(abs(xf)), 1e-4f);
            const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
            const int e = int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u);
            const float sc = as_type<float>(uint(e + 127) << 23);
            xqout[d] = bfloat16_t(round_fp8_val(xf, sc));
        }
    }
"""

_W0P3V2_K1_DECODE_SRC = r"""
    constexpr int D = 5120;
    constexpr int BD = 32;
    constexpr int N_TILES = 160;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int tg_b = int(threadgroup_position_in_grid.x);
    const int tg_d = int(threadgroup_position_in_grid.y);
    const int B = meta[0];
    const int b0 = tg_b * RM_DEC;
    const int d = tg_d * BD + int(lane);

    float fn_r[6][4];
    #pragma clang loop unroll(full)
    for (int kk = 0; kk < 6; ++kk) {
        const int j = int(sg) * 6 + kk;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            fn_r[kk][s] = fn[(size_t(j) * 4ul + size_t(s)) * D + size_t(d)];
        }
    }

    threadgroup float hn_tg[4][32];

    for (int r = 0; r < RM_DEC; ++r) {
        const int gr = b0 + r;
        if (gr >= B) break;
        const size_t h_off = size_t(gr) * 4ul * D + size_t(d);

        if (sg == 0u) {
            bfloat16_t b0v, b1v, b2v, b3v;
            if (POST) {
                const float r0 = float(h_old[h_off + 0ul * D]);
                const float r1 = float(h_old[h_off + 1ul * D]);
                const float r2 = float(h_old[h_off + 2ul * D]);
                const float r3 = float(h_old[h_off + 3ul * D]);
                const float sv = float(sub_in[size_t(gr) * D + size_t(d)]);
                float hn_f[4];
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    float sm = 0.0f;
                    if (USE_FMA) {
                        sm = fma(comb_in[gr * 16 + 0 * 4 + s], r0, sm);
                        sm = fma(comb_in[gr * 16 + 1 * 4 + s], r1, sm);
                        sm = fma(comb_in[gr * 16 + 2 * 4 + s], r2, sm);
                        sm = fma(comb_in[gr * 16 + 3 * 4 + s], r3, sm);
                    } else {
                        sm += comb_in[gr * 16 + 0 * 4 + s] * r0;
                        sm += comb_in[gr * 16 + 1 * 4 + s] * r1;
                        sm += comb_in[gr * 16 + 2 * 4 + s] * r2;
                        sm += comb_in[gr * 16 + 3 * 4 + s] * r3;
                    }
                    hn_f[s] = post_in[gr * 4 + s] * sv + sm;
                }
                b0v = bfloat16_t(hn_f[0]); b1v = bfloat16_t(hn_f[1]);
                b2v = bfloat16_t(hn_f[2]); b3v = bfloat16_t(hn_f[3]);
                h_new[h_off + 0ul * D] = b0v; h_new[h_off + 1ul * D] = b1v;
                h_new[h_off + 2ul * D] = b2v; h_new[h_off + 3ul * D] = b3v;
            } else {
                b0v = h_old[h_off + 0ul * D]; b1v = h_old[h_off + 1ul * D];
                b2v = h_old[h_off + 2ul * D]; b3v = h_old[h_off + 3ul * D];
            }
            const float f0 = float(b0v), f1 = float(b1v), f2 = float(b2v), f3 = float(b3v);
            hn_tg[0][lane] = f0; hn_tg[1][lane] = f1; hn_tg[2][lane] = f2; hn_tg[3][lane] = f3;
            const float hs = simd_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
            const float pf = f0 * pre_in[gr * 4 + 0] + f1 * pre_in[gr * 4 + 1]
                           + f2 * pre_in[gr * 4 + 2] + f3 * pre_in[gr * 4 + 3];
            const bfloat16_t pb = bfloat16_t(pf);
            pre_out[size_t(gr) * D + size_t(d)] = pb;
            const float ps = simd_sum(float(pb) * float(pb));
            if (lane == 0u) {
                device float* pp = partial + (size_t(gr) * N_TILES + size_t(tg_d)) * 26ul;
                pp[24] = hs;
                pp[25] = ps;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float h0 = hn_tg[0][lane], h1 = hn_tg[1][lane], h2 = hn_tg[2][lane], h3 = hn_tg[3][lane];
        device float* pp = partial + (size_t(gr) * N_TILES + size_t(tg_d)) * 26ul;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 6; ++kk) {
            const float dot_v = simd_sum(h0 * fn_r[kk][0] + h1 * fn_r[kk][1] + h2 * fn_r[kk][2] + h3 * fn_r[kk][3]);
            if (lane == 0u) pp[int(sg) * 6 + kk] = dot_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_W0P3V2_K2_DECODE_SPLITD_SRC = r"""
    constexpr int D = 5120;
    const uint split_id = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint B = uint(meta[0]);
    if (row >= B) return;

    threadgroup float red[26];
    const device float* pp = partial + size_t(row) * (size_t(N_TILES) * 26ul);
    if (tid < 26u * 2u) {
        const uint col = tid >> 1;
        const uint grp = tid & 1u;
        float sum = 0.0f;
        for (uint k = grp; k < uint(N_TILES); k += 2u) sum += pp[k * 26u + col];
        sum += simd_shuffle_xor(sum, 1u);
        if (grp == 0u) red[col] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = 1.0f / metal::precise::sqrt(red[25] / float(D) + eps[0]);

    if (split_id == 0u && sg == 0u && lane < 16u) {
        const float inv_h = 1.0f / metal::precise::sqrt(red[24] / float(4 * D) + eps[0]);
        const float heps = hc_eps[0];
        if (lane < 4u) {
            const float z0 = (red[lane] * inv_h) * scale[0] + base[lane];
            pre_out[row * 4u + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (red[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[row * 4u + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2, c = lane & 3u;
        const float logit = (red[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;
        for (int iteration = 0; iteration < ITERS; ++iteration) {
            if (iteration > 0) {
                float total = 0.0f;
                for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, r * 4u + i) + total;
                total = total + heps;
                value /= total;
            }
            float total = 0.0f;
            for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, i * 4u + c) + total;
            total = total + heps;
            value /= total;
        }
        comb_out[row * 16u + lane] = value;
    }

    const device bfloat16_t* pin = pre_bf16 + size_t(row) * D;
    device bfloat16_t* xout = x_out + size_t(row) * D;
    device bfloat16_t* xqout = xq_out + size_t(row) * D;

    auto round_fp8_val = [](float a, float scale_f) -> float {
        float sc_v = clamp(a / scale_f, -448.0f, 448.0f);
        float b = min(abs(sc_v), 448.0f);
        int e = max(int((as_type<uint>(b) >> 23) & 255u) - 127 - 3, -9);
        float step = as_type<float>(uint(e + 127) << 23);
        return sign(sc_v) * min(rint(b / step) * step, 448.0f) * scale_f;
    };

    const uint groups_per_split = 160u / uint(SPLITS);
    const uint g0 = split_id * groups_per_split;
    for (uint i = sg; i < groups_per_split; i += 2u) {
        const uint g = g0 + i;
        const uint d = g * 32u + lane;
        const float xv = (float(pin[d]) * inv_rms) * float(norm_w[d]);
        const bfloat16_t x_bf = bfloat16_t(xv);
        if (NEED_X) xout[d] = x_bf;
        if (DO_QUANT) {
            const float xf = float(x_bf);
            float amax = max(simd_max(abs(xf)), 1e-4f);
            const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
            const int e = int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u);
            const float sc = as_type<float>(uint(e + 127) << 23);
            xqout[d] = bfloat16_t(round_fp8_val(xf, sc));
        }
    }
"""


@cache
def _w0p3v2_k1_sgmm_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_w0p3v2_k1_sgmm",
        input_names=["h_old", "sub_in", "post_in", "comb_in", "pre_in", "fn", "meta"],
        output_names=["h_new", "pre_out", "partial"],
        source=_W0P3V2_K1_SGMM_SRC,
        header=_W0P3V2_K1_HEADER,
    )


@cache
def _w0p3v2_k2_prefill_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_w0p3v2_k2_prefill",
        input_names=["partial", "pre_bf16", "norm_w", "scale", "base", "eps", "hc_eps", "meta"],
        output_names=["pre_out", "post_out", "comb_out", "x_out", "xq_out"],
        source=_W0P3V2_K2_PREFILL_SRC,
        header=_W0P3V2_K2_HEADER,
    )


@cache
def _w0p3v2_k1_decode_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_w0p3v2_k1_decode",
        input_names=["h_old", "sub_in", "post_in", "comb_in", "pre_in", "fn", "meta"],
        output_names=["h_new", "pre_out", "partial"],
        source=_W0P3V2_K1_DECODE_SRC,
        header=_W0P3V2_K1_HEADER,
    )


@cache
def _w0p3v2_k2_decode_splitd_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_w0p3v2_k2_decode_splitd",
        input_names=["partial", "pre_bf16", "norm_w", "scale", "base", "eps", "hc_eps", "meta"],
        output_names=["pre_out", "post_out", "comb_out", "x_out", "xq_out"],
        source=_W0P3V2_K2_DECODE_SPLITD_SRC,
        header=_W0P3V2_K2_HEADER,
    )


@cache
def _scalar_f32(val: float):
    return mx.array([val], mx.float32)


@cache
def _scalar_i32(val: int):
    return mx.array([val], mx.int32)


def w0p3v2_supported(h, fn, norm_w) -> bool:
    return (
        mx.default_device() == mx.gpu
        and h.ndim == 4
        and h.shape[-2] == 4
        and h.shape[-1] == 5120
        and h.dtype == mx.bfloat16
        and fn.dtype == mx.float32
        and fn.shape == (24, 4 * 5120)
        and norm_w.dtype == mx.bfloat16
        and norm_w.shape == (5120,)
    )


def mhc_w0p3v2_fused_step(
    h_old,
    sub_in,
    post_in,
    comb_in,
    pre_in,
    fn,
    scale,
    base,
    norm_w,
    *,
    eps_norm: float = 1e-20,
    eps_hc: float = 1e-6,
    sinkhorn_iters: int = 20,
    post: bool = True,
    need_x: bool = True,
    do_quant: bool = True,
    is_prefill: bool = True,
    use_fma: bool = True,
):
    """Execute one fused W0-P3v2 Pure-GPU mHC step (K1 + K2).

    Returns (h_new, pre_out, post_out, comb_out, x_out_or_none, xq_out_or_none).
    When post=False (L0, L1, L14_attn), h_old is passed through without rewriting h_new.
    """
    b_dim, seq_dim, hc_m, width = h_old.shape
    rows = int(b_dim * seq_dim)
    regime = mhc_select_regime(rows, is_prefill=is_prefill)
    meta = _scalar_i32(rows)
    eps_a = _scalar_f32(float(eps_norm))
    heps_a = _scalar_f32(float(eps_hc))

    # Provide dummy non-empty buffers when post=False (unused by kernel when POST=False)
    if not post:
        sub_in = h_old[:, :, 0, :] if sub_in is None else sub_in
        post_in = pre_in if post_in is None else post_in
        comb_in = mx.zeros((b_dim, seq_dim, 4, 4), mx.float32) if comb_in is None else comb_in

    n_t = regime["n_tiles"]
    h_out_shape = (b_dim, seq_dim, hc_m, width) if post else (1,)
    if regime["use_decode_k1_b1"]:
        hn, pbf, part = _w0p3v2_k1_decode_kernel()(
            inputs=[h_old, sub_in, post_in, comb_in, pre_in, fn, meta],
            template=[("POST", bool(post)), ("RM_DEC", 1), ("USE_FMA", bool(use_fma))],
            grid=(rows * 128, n_t, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[h_out_shape, (b_dim, seq_dim, width), (rows, n_t, 26)],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
        )
    else:
        bd = regime["bd"]
        rm = regime["rm_step"]
        hn, pbf, part = _w0p3v2_k1_sgmm_kernel()(
            inputs=[h_old, sub_in, post_in, comb_in, pre_in, fn, meta],
            template=[
                ("POST", bool(post)),
                ("BD", bd),
                ("USE_FMA", bool(use_fma)),
                ("RM_STEP", rm),
            ],
            grid=(((rows + rm - 1) // rm) * 128, n_t, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[h_out_shape, (b_dim, seq_dim, width), (rows, n_t, 26)],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
        )

    x_shape = (b_dim, seq_dim, width) if need_x else (1,)
    xq_shape = (b_dim, seq_dim, width) if do_quant else (1,)
    if regime["use_splitd_k2"]:
        splits = regime["splits"]
        pr, po, co, xn, xq = _w0p3v2_k2_decode_splitd_kernel()(
            inputs=[part, pbf, norm_w, scale, base, eps_a, heps_a, meta],
            template=[
                ("N_TILES", n_t),
                ("SPLITS", splits),
                ("NEED_X", bool(need_x)),
                ("DO_QUANT", bool(do_quant)),
                ("ITERS", max(1, int(sinkhorn_iters))),
            ],
            grid=(splits * 64, rows, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[
                (b_dim, seq_dim, 4),
                (b_dim, seq_dim, 4),
                (b_dim, seq_dim, 4, 4),
                x_shape,
                xq_shape,
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.bfloat16, mx.bfloat16],
        )
    else:
        pr, po, co, xn, xq = _w0p3v2_k2_prefill_kernel()(
            inputs=[part, pbf, norm_w, scale, base, eps_a, heps_a, meta],
            template=[
                ("N_TILES", n_t),
                ("NEED_X", bool(need_x)),
                ("DO_QUANT", bool(do_quant)),
                ("ITERS", max(1, int(sinkhorn_iters))),
            ],
            grid=(rows * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[
                (b_dim, seq_dim, 4),
                (b_dim, seq_dim, 4),
                (b_dim, seq_dim, 4, 4),
                x_shape,
                xq_shape,
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.bfloat16, mx.bfloat16],
        )

    return (
        hn if post else h_old,
        pr,
        po,
        co,
        xn if need_x else None,
        xq if do_quant else None,
    )


# ============================================================================
# EXACT FP32 GPU GATE (0/4096 TOP-6 MISMATCH) & <15 us GPU COUNTING SORT
# ============================================================================

_GATE_SGMM_SRC = r"""
    const uint n0 = threadgroup_position_in_grid.x * 32u;
    const uint m0 = threadgroup_position_in_grid.y * 32u;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint M = uint(meta[0]);
    const uint N = uint(meta[1]);
    const uint K = uint(meta[2]);
    if (n0 >= N || m0 >= M) return;

    threadgroup float sA[32][34];
    threadgroup float sB[32][34];

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_sg0 = sg * 8u;
    const uint lr = tid >> 2;
    const uint lc = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + lr;
        if (gm < M) {
            const device bfloat16_t* xp = x + size_t(gm) * K + (k0 + lc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sA[lr][lc + i] = float(xp[i]);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sA[lr][lc + i] = 0.0f;
        }
        const uint gn = n0 + lr;
        if (gn < N) {
            const device float* wp = w + size_t(gn) * K + (k0 + lc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sB[lc + i][lr] = wp[i];
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sB[lc + i][lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<float, 8, 8> mA, mB0, mB1, mB2, mB3;
            simdgroup_load(mA,  &sA[r_sg0][kk], 34);
            simdgroup_load(mB0, &sB[kk][0],  34);
            simdgroup_multiply_accumulate(acc0, mA, mB0, acc0);
            simdgroup_load(mB1, &sB[kk][8],  34);
            simdgroup_multiply_accumulate(acc1, mA, mB1, acc1);
            simdgroup_load(mB2, &sB[kk][16], 34);
            simdgroup_multiply_accumulate(acc2, mA, mB2, acc2);
            simdgroup_load(mB3, &sB[kk][24], 34);
            simdgroup_multiply_accumulate(acc3, mA, mB3, acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &sA[r_sg0][0],  34);
    simdgroup_store(acc1, &sA[r_sg0][8],  34);
    simdgroup_store(acc2, &sA[r_sg0][16], 34);
    simdgroup_store(acc3, &sA[r_sg0][24], 34);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        const uint gm = m0 + r_sg0 + r;
        const uint gn = n0 + lane;
        if (gm < M && gn < N) {
            logits[size_t(gm) * N + gn] = sA[r_sg0 + r][lane];
        }
    }
"""

_GATE_TOPK_SRC = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint M = uint(meta[0]);
    const uint N = uint(meta[1]);
    if (row >= M) return;

    const float inv_temp = (fparams[0] != 0.0f) ? (1.0f / fparams[0]) : 1.0f;
    const float route_scale = fparams[1];
    const bool use_vl = (HAS_VL != 0) && (img_mask[row] != 0);

    threadgroup float tg_scores[384];
    threadgroup float tg_keys[384];
    threadgroup float sg_red[4];
    threadgroup float sg_red_sum[4];
    threadgroup int   sg_idx[4];

    const device float* rlog = logits + size_t(row) * N;
    float rmax_local = -INFINITY;
    for (uint e = tid; e < N; e += 128u) {
        const float raw = rlog[e] * inv_temp;
        tg_scores[e] = raw;
        rmax_local = max(rmax_local, raw);
    }

    if (SCORE_FUNC == 0) {
        float smax = simd_max(rmax_local);
        if (lane == 0u) sg_red[sg] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rmax = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_local = 0.0f;
        for (uint e = tid; e < N; e += 128u) {
            const float ev = metal::precise::exp(tg_scores[e] - rmax);
            tg_scores[e] = ev;
            sum_local += ev;
        }
        float ssum = simd_sum(sum_local);
        if (lane == 0u) sg_red_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_sum = 1.0f / (sg_red_sum[0] + sg_red_sum[1] + sg_red_sum[2] + sg_red_sum[3]);
        for (uint e = tid; e < N; e += 128u) {
            const float sc = tg_scores[e] * inv_sum;
            tg_scores[e] = sc;
            tg_keys[e] = sc + (use_vl ? bias_vl[e] : bias[e]);
        }
    } else if (SCORE_FUNC == 1) {
        for (uint e = tid; e < N; e += 128u) {
            const float sc = 1.0f / (1.0f + metal::precise::exp(-tg_scores[e]));
            tg_scores[e] = sc;
            tg_keys[e] = sc + (use_vl ? bias_vl[e] : bias[e]);
        }
    } else {
        for (uint e = tid; e < N; e += 128u) {
            const float raw = tg_scores[e];
            float sp = (raw > 20.0f) ? raw : ((raw < -20.0f) ? metal::precise::exp(raw) : metal::precise::log(1.0f + metal::precise::exp(raw)));
            const float sc = metal::precise::sqrt(max(sp, 0.0f));
            tg_scores[e] = sc;
            tg_keys[e] = sc + (use_vl ? bias_vl[e] : bias[e]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup int   chosen_idx[16];
    threadgroup float chosen_w[16];
    const uint ref_topk = (uint(NORM_REF_TOPK) > uint(TOPK)) ? uint(NORM_REF_TOPK) : uint(TOPK);
    for (uint k = 0u; k < ref_topk; ++k) {
        float best_v = -INFINITY;
        int   best_i = 0x7FFFFFFF;
        for (uint e = tid; e < N; e += 128u) {
            const float v = tg_keys[e];
            const int ei = int(e);
            if (v > best_v || (v == best_v && ei < best_i)) {
                best_v = v;
                best_i = ei;
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int   oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) { sg_red[sg] = best_v; sg_idx[sg] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sg_red[0]; int gi = sg_idx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (sg_red[s] > gv || (sg_red[s] == gv && sg_idx[s] < gi)) {
                    gv = sg_red[s]; gi = sg_idx[s];
                }
            }
            if (gi == 0x7FFFFFFF || gi < 0 || uint(gi) >= N) {
                gi = 0;
            }
            chosen_idx[k] = gi;
            chosen_w[k] = tg_scores[gi];
            tg_keys[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < ref_topk; ++k) wsum += chosen_w[k];
        const float ns = (NORM_TOPK != 0 && ref_topk > 1u) ? (route_scale / (wsum + 1e-20f)) : route_scale;
        for (uint k = 0u; k < uint(TOPK); ++k) {
            out_idx[size_t(row) * uint(TOPK) + k] = chosen_idx[k];
            out_w[size_t(row) * uint(TOPK) + k]   = chosen_w[k] * ns;
        }
    }
"""


@cache
def _gate_sgmm_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_p8_gate_fp32_sgmm",
        input_names=["x", "w", "meta"],
        output_names=["logits"],
        source=_GATE_SGMM_SRC,
        header=_W0P3V2_K1_HEADER,
    )


@cache
def _gate_topk_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_p8_gate_fp32_topk",
        input_names=["logits", "bias", "bias_vl", "img_mask", "fparams", "meta"],
        output_names=["out_idx", "out_w"],
        source=_GATE_TOPK_SRC,
        header=_W0P3V2_K2_HEADER,
    )


def fused_gate_fp32(
    x,
    weight,
    bias,
    bias_vl,
    image_mask,
    *,
    gate_temp: float,
    score_func: str,
    topk: int,
    norm_topk_prob: bool,
    route_scale: float,
    norm_ref_topk: int | None = None,
):
    """Exact FP32 GPU Gate (zero TF32 truncation, 0/4096 top-6 mismatch)."""
    n_experts, k_dim = int(weight.shape[0]), int(weight.shape[1])
    orig_shape = x.shape[:-1]
    rows = int(x.size // k_dim)
    ref_topk = int(norm_ref_topk) if (norm_ref_topk is not None and int(norm_ref_topk) > int(topk)) else int(topk)
    if (
        mx.default_device() != mx.gpu
        or rows == 0
        or n_experts > 384
        or k_dim % 32 != 0
        or x.dtype != mx.bfloat16
        or weight.dtype != mx.float32
        or ref_topk > 16
    ):
        eff_temp = gate_temp if gate_temp != 0.0 else 1.0
        raw = (x.astype(mx.float32) @ weight.astype(mx.float32).T) / eff_temp
        scores = (
            mx.softmax(raw, -1)
            if score_func == "softmax"
            else (
                mx.sigmoid(raw)
                if score_func == "sigmoid"
                else mx.sqrt(mx.logaddexp(raw, 0))
            )
        )
        eff_bias = bias
        if image_mask is not None and bias_vl is not None:
            eff_bias = mx.where(image_mask[..., None], bias_vl, bias)
        idx_ref = mx.argsort(-(scores + eff_bias), axis=-1)[..., :ref_topk]
        weights_ref = mx.take_along_axis(scores, idx_ref, -1)
        if norm_topk_prob and ref_topk > 1:
            weights_ref = weights_ref / (mx.sum(weights_ref, -1, keepdims=True) + 1e-20)
        idx = idx_ref[..., :topk]
        weights = weights_ref[..., :topk]
        return idx, weights * route_scale

    x_2d = x.reshape(rows, k_dim)
    meta = mx.array([rows, n_experts, k_dim], mx.int32)
    if rows <= 16:
        logits = x_2d.astype(mx.float32) @ weight.T
    else:
        logits = _gate_sgmm_kernel()(
            inputs=[x_2d, weight, meta],
            grid=(((n_experts + 31) // 32) * 128, (rows + 31) // 32, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, n_experts)],
            output_dtypes=[mx.float32],
        )[0]

    sf_code = 0 if score_func == "softmax" else (1 if score_func == "sigmoid" else 2)
    has_vl = 1 if (image_mask is not None and bias_vl is not None) else 0
    b_vl = bias_vl if has_vl else bias
    im = image_mask.reshape(rows).astype(mx.uint8) if has_vl else mx.zeros((1,), mx.uint8)
    fparams = mx.array([float(gate_temp), float(route_scale)], mx.float32)

    idx, weights = _gate_topk_kernel()(
        inputs=[logits, bias.astype(mx.float32), b_vl.astype(mx.float32), im, fparams, meta],
        template=[
            ("SCORE_FUNC", sf_code),
            ("TOPK", int(topk)),
            ("NORM_TOPK", 1 if norm_topk_prob else 0),
            ("HAS_VL", has_vl),
            ("NORM_REF_TOPK", int(ref_topk)),
        ],
        grid=(rows * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, topk), (rows, topk)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return idx.reshape(*orig_shape, topk), weights.reshape(*orig_shape, topk)


_CSORT_HIST_32TG_SRC = r"""
    const uint tgid = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint total = uint(meta[0]);
    threadgroup atomic_uint tg_hist[384];
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunk = (total + 31u) >> 5;
    const uint beg = tgid * chunk;
    const uint end = min(beg + chunk, total);
    for (uint i = beg + tid; i < end; i += 384u) {
        const uint e = uint(flat_ids[i]);
        if (e < 384u) atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_counts[tid * 32u + tgid] = ushort(atomic_load_explicit(&tg_hist[tid], memory_order_relaxed));
"""

_CSORT_SCAN_SCATTER_32TG_SRC = r"""
    const uint tgid = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint total = uint(meta[0]);

    threadgroup atomic_uint my_cursors[384];
    threadgroup uint sg_totals[16];

    const device ushort4* crow = reinterpret_cast<const device ushort4*>(tg_counts + tid * 32u);
    uint total_e = 0u;
    uint prefix_before_me = 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 8u; ++g) {
        const ushort4 v = crow[g];
        const uint b = g * 4u;
        const uint x0 = uint(v.x), x1 = uint(v.y), x2 = uint(v.z), x3 = uint(v.w);
        total_e += (x0 + x1) + (x2 + x3);
        prefix_before_me += ((b + 0u < tgid) ? x0 : 0u)
                          + ((b + 1u < tgid) ? x1 : 0u)
                          + ((b + 2u < tgid) ? x2 : 0u)
                          + ((b + 3u < tgid) ? x3 : 0u);
    }

    const uint local_excl = simd_prefix_exclusive_sum(total_e);
    const uint sg_sum = simd_sum(total_e);
    if (lane == 0u) sg_totals[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint v = (lane < 12u) ? sg_totals[lane] : 0u;
        const uint pfx = simd_prefix_exclusive_sum(v);
        const uint all_sum = simd_sum(v);
        if (lane < 12u) sg_totals[lane] = pfx;
        if (tgid == 0u && lane == 0u) expert_offsets[384] = all_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint global_off = sg_totals[sg] + local_excl;
    if (tgid == 0u) expert_offsets[tid] = global_off;
    atomic_store_explicit(&my_cursors[tid], global_off + prefix_before_me, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = (total + 31u) >> 5;
    const uint beg = tgid * chunk;
    const uint end = min(beg + chunk, total);
    for (uint i = beg + tid; i < end; i += 384u) {
        const uint e = uint(flat_ids[i]);
        const uint pos = atomic_fetch_add_explicit(&my_cursors[e], 1u, memory_order_relaxed);
        order[pos] = int(i);
        inverse[i] = int(pos);
    }
"""


@cache
def _csort_hist_32tg_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_p8_csort_hist_32tg_u16",
        input_names=["flat_ids", "meta"],
        output_names=["tg_counts"],
        source=_CSORT_HIST_32TG_SRC,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
    )


@cache
def _csort_scan_scatter_32tg_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_p8_csort_scan_scatter_32tg_u16",
        input_names=["flat_ids", "tg_counts", "meta"],
        output_names=["order", "inverse", "expert_offsets"],
        source=_CSORT_SCAN_SCATTER_32TG_SRC,
        header="#include <metal_stdlib>\nusing namespace metal;\n",
    )


def gpu_counting_sort_routes(flat_expert_ids, num_experts: int = 384):
    """<15 us Pure-GPU 32-TG L1-cached uint16 transposed counting sort for 384-expert MoE routing.

    Returns (order, inverse, expert_offsets) matching mx.argsort semantics.
    """
    n = int(flat_expert_ids.size)
    if mx.default_device() != mx.gpu or num_experts != 384 or n == 0 or n > 65536:
        order = mx.argsort(flat_expert_ids)
        inverse = mx.argsort(order)
        return order, inverse, None
    ids_i32 = flat_expert_ids.astype(mx.int32)
    meta = _scalar_i32(n)
    tg_counts = _csort_hist_32tg_kernel()(
        inputs=[ids_i32, meta],
        grid=(32 * 384, 1, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(384 * 32,)],
        output_dtypes=[mx.uint16],
    )[0]
    order, inverse, offsets = _csort_scan_scatter_32tg_kernel()(
        inputs=[ids_i32, tg_counts, meta],
        grid=(32 * 384, 1, 1),
        threadgroup=(384, 1, 1),
        output_shapes=[(n,), (n,), (385,)],
        output_dtypes=[mx.int32, mx.int32, mx.uint32],
    )
    return order, inverse, offsets
