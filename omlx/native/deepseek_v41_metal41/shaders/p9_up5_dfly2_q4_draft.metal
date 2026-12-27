// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P1: Native Metal 4.1 q4 Single-CB Fused DFlash2/DFly2 Draft Shader
//
// Strict Compliance:
//   - Metal 4.1 (MTLLanguageVersion4_1), MTLMathModeSafe (-fmetal-math-mode=safe)
//   - ZERO native bfloat / bfloat16_t arithmetic (mlx#4603): all math in FP32 via pure
//     integer bit-pack helpers (up5_bf16_bits_to_f32 / up5_f32_to_bf16_rne_bits);
//     threadgroup bfloat is strictly storage-only for matmul2d operand reads.
//   - Static TGMem <= 16,384 B on EVERY kernel (MTL_SHADER_VALIDATION=1 safe).
//   - ZERO AGX3 register/stack spill (0 B) verified across all kernels.
//   - D-split ONLY for block_attn / acorr_attn_fused (NO Split-K in-split acorr fold!).
//   - ZERO edits to frozen v41_metal41_abi.h, p5, or p8.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "../include/v41_up5_dfly2_abi.h"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// 1. PURE-INTEGER BF16 BIT HELPERS (ZERO NATIVE BFLOAT ARITHMETIC — mlx#4603)
// ============================================================================

// up5_bf16_bits_to_f32 and up5_f32_to_bf16_rne_bits are provided by v41_up5_dfly2_abi.h.

static inline bfloat up5_f32_to_bf16_storage(float x) {
    return as_type<bfloat>(up5_f32_to_bf16_rne_bits(x));
}

static inline float up5_round_f32_via_bf16(float x) {
    return up5_bf16_bits_to_f32(up5_f32_to_bf16_rne_bits(x));
}

static inline float up5_aff8_dequant(uchar q_u8, ushort s_bits, ushort b_bits) {
    const float s = up5_bf16_bits_to_f32(s_bits);
    const float b = up5_bf16_bits_to_f32(b_bits);
    return fma(float(q_u8), s, b);
}

static inline void up5_load_rope_160k_cs(
    uint pos,
    uint pair_idx,
    const device V41InlineRopeParams* rp,
    thread float& out_c,
    thread float& out_s)
{
    #pragma clang fp contract(off)
    const float freq = rp->inv_freq_comp[pair_idx];
    const float angle = float(pos) * freq;
    float c_val = 1.0f;
    out_s = metal::sincos(angle, c_val);
    out_c = c_val;
}

static inline void up5_safe_logadd_pair(
    float score,
    thread float& m_acc,
    thread float& l_acc,
    thread float& alpha_out,
    thread float& w_out)
{
    if (isnan(score)) {
        alpha_out = 1.0f;
        w_out = 0.0f;
        return;
    }
    if (!isfinite(m_acc)) {
        if (m_acc < 0.0f) {
            if (!isfinite(score) && score < 0.0f) {
                alpha_out = 1.0f;
                w_out = 0.0f;
            } else {
                m_acc = score;
                l_acc = 1.0f;
                alpha_out = 0.0f;
                w_out = 1.0f;
            }
        } else {
            // m_acc == +INFINITY
            alpha_out = 1.0f;
            if (!isfinite(score) && score > 0.0f) {
                l_acc += 1.0f;
                w_out = 1.0f;
            } else {
                w_out = 0.0f;
            }
        }
        return;
    }
    if (!isfinite(score)) {
        if (score > 0.0f) {
            m_acc = score;
            l_acc = 1.0f;
            alpha_out = 0.0f;
            w_out = 1.0f;
        } else {
            alpha_out = 1.0f;
            w_out = 0.0f;
        }
        return;
    }
    if (score > m_acc) {
        const float al = metal::exp(m_acc - score);
        l_acc = l_acc * al + 1.0f;
        m_acc = score;
        alpha_out = al;
        w_out = 1.0f;
    } else {
        const float w = metal::exp(score - m_acc);
        l_acc += w;
        alpha_out = 1.0f;
        w_out = w;
    }
}

// ============================================================================
// 2. VERIFIED V2 THREADGROUP MEMORY STRUCTS (EXACT SIZES, <= 16,384 B)
// ============================================================================

struct P9Up5BlockAttnTgMemBM32V2 {
    union {
        float  s_tg[32 * 64];     // 8,192 B
        bfloat kv_bf[64 * 64];    // 8,192 B (storage-only; read via matmul2d / cast)
    };
    bfloat   p_tg[32 * 64];       // 4,096 B (storage-only; avoids FP8 P-collapse!)
    float    m_sh[32];            //   128 B
    float    l_sh[32];            //   128 B
    float    al_sh[32];           //   128 B
    float    rope_cs[32];         //   128 B
    float    rope_sn[32];         //   128 B
    uint64_t row_ptr_tg[64];      //   512 B
    uint32_t tg_u[4];             //    16 B
    uint32_t any_rescale_tg;      //     4 B
    uint32_t _pad[3];             //    12 B
};
static_assert(sizeof(P9Up5BlockAttnTgMemBM32V2) == 13472u, "BM32 V2 exact TGMem");
static_assert(sizeof(P9Up5BlockAttnTgMemBM32V2) <= 16384u, "MTL_SHADER_VALIDATION=1");

struct P9Up5BlockAttnTgMemBM16V2_Ds64 {
    union {
        float  s_tg[16 * 64];     // 4,096 B
        bfloat kv_bf[64 * 64];    // 8,192 B (explicit union eliminates RT1 +4,096 B OOB!)
    };
    bfloat   p_tg[16 * 64];       // 2,048 B
    float    m_sh[16];            //    64 B
    float    l_sh[16];            //    64 B
    float    al_sh[16];           //    64 B
    float    rope_cs[32];         //   128 B
    float    rope_sn[32];         //   128 B
    uint64_t row_ptr_tg[64];      //   512 B
    uint32_t tg_u[4];             //    16 B
    uint32_t any_rescale_tg;      //     4 B
    uint32_t _pad[3];             //    12 B
};
static_assert(sizeof(P9Up5BlockAttnTgMemBM16V2_Ds64) == 11232u, "BM16 ds=64 V2 exact TGMem");
static_assert(sizeof(P9Up5BlockAttnTgMemBM16V2_Ds64) <= 16384u, "MTL_SHADER_VALIDATION=1");

struct P9Up5BlockAttnTgMemBM16V2_Ds32 {
    union {
        float  s_tg[16 * 64];     // 4,096 B
        bfloat kv_bf[64 * 32];    // 4,096 B (4 TGs / 32K core)
    };
    bfloat   p_tg[16 * 64];       // 2,048 B
    float    m_sh[16];            //    64 B
    float    l_sh[16];            //    64 B
    float    al_sh[16];           //    64 B
    float    rope_cs[32];         //   128 B
    float    rope_sn[32];         //   128 B
    uint64_t row_ptr_tg[64];      //   512 B
    uint32_t tg_u[4];             //    16 B
    uint32_t any_rescale_tg;      //     4 B
    uint32_t _pad[3];             //    12 B
};
static_assert(sizeof(P9Up5BlockAttnTgMemBM16V2_Ds32) == 7136u, "BM16 ds=32 V2 exact TGMem");
static_assert(sizeof(P9Up5BlockAttnTgMemBM16V2_Ds32) <= 16384u, "MTL_SHADER_VALIDATION=1");

struct P9Up5AcorrTgMemBM16V2_Ds64 {
    P9Up5BlockAttnTgMemBM16V2_Ds64 base; // 11,232 B
    float blk_gate[16];                  //     64 B
    float blk_sink[16];                  //     64 B
};
static_assert(sizeof(P9Up5AcorrTgMemBM16V2_Ds64) == 11360u, "Acorr BM16 ds=64 exact TGMem");
static_assert(sizeof(P9Up5AcorrTgMemBM16V2_Ds64) <= 16384u, "MTL_SHADER_VALIDATION=1");

struct P9Up5AcorrTgMemBM16V2_Ds32 {
    P9Up5BlockAttnTgMemBM16V2_Ds32 base; // 7,136 B
    float blk_gate[16];                  //    64 B
    float blk_sink[16];                  //    64 B
};
static_assert(sizeof(P9Up5AcorrTgMemBM16V2_Ds32) == 7264u, "Acorr BM16 ds=32 exact TGMem");
static_assert(sizeof(P9Up5AcorrTgMemBM16V2_Ds32) <= 16384u, "MTL_SHADER_VALIDATION=1");

// ============================================================================
// 3. ABI SMOKE KERNEL
// ============================================================================

kernel void p9_up5_dfly2_abi_smoke(
    device uint32_t* out_sizes [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        out_sizes[0]  = uint32_t(sizeof(Up5Dfly2WeightPtrsV2));
        out_sizes[1]  = uint32_t(alignof(Up5Dfly2WeightPtrsV2));
        out_sizes[2]  = uint32_t(sizeof(Up5Dfly2StepScratch));
        out_sizes[3]  = uint32_t(alignof(Up5Dfly2StepScratch));
        out_sizes[4]  = uint32_t(sizeof(Up5TargetEntropyOut));
        out_sizes[5]  = uint32_t(sizeof(P9Up5BlockAttnTgMemBM32V2));
        out_sizes[6]  = uint32_t(sizeof(P9Up5BlockAttnTgMemBM16V2_Ds64));
        out_sizes[7]  = uint32_t(sizeof(P9Up5BlockAttnTgMemBM16V2_Ds32));
        out_sizes[8]  = uint32_t(sizeof(P9Up5AcorrTgMemBM16V2_Ds64));
        out_sizes[9]  = uint32_t(sizeof(P9Up5AcorrTgMemBM16V2_Ds32));
        out_sizes[10] = kUp5P8FlagSkipFinalPost;
        out_sizes[11] = kUp5ConfLogitsMaxK;
    }
}

// ============================================================================
// 4. DEDICATED BF16 [64, 10240] BLOCK GATE + BIAS + TANH KERNEL
//    Grid: (num_heads, B_wave, 1), TG: (256, 1, 1), 32 B TGMem, 0 B spill
// ============================================================================

kernel void p9_up5_dfly2_block_gate_tanh(
    constant Up5BlockGateParams& P [[buffer(0)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint2 gid  [[threadgroup_position_in_grid]])
{
    const uint h = gid.x;
    const uint b = gid.y;
    if (h >= P.num_heads || b >= P.B_wave) return;

    const device ushort* x_row = reinterpret_cast<const device ushort*>(P.x_bf16_ptr)
                               + ulong(b) * ulong(P.K);
    const device ushort* w_row = reinterpret_cast<const device ushort*>(P.w_bf16_ptr)
                               + ulong(h) * ulong(P.K);
    float acc = 0.0f;
    for (uint k = tid; k < P.K; k += 256u) {
        acc = fma(up5_bf16_bits_to_f32(x_row[k]), up5_bf16_bits_to_f32(w_row[k]), acc);
    }
    const float sg_sum = simd_sum(acc);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                    + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
        if (P.bias_f32_ptr != 0ULL) {
            total += reinterpret_cast<const device float*>(P.bias_f32_ptr)[h];
        }
        const float z = metal::clamp(total, -20.0f, 20.0f);
        reinterpret_cast<device float*>(P.out_f32_ptr)[ulong(b) * ulong(P.num_heads) + ulong(h)] = metal::tanh(z);
    }
}

// ============================================================================
// 5. GENERIC W8A16 AFFINE-8 (group_size=64, ZERO act_quant) DENSE NAX SUITE
//    - Identical dv_bf16 x tg_bf16 -> f32 matmul2d path as p4 (0.0% NAX penalty!)
//    - Serves Wave 1 33/33 DFly2-B6 PTQ AND Wave 2 fallback!
//    - Zero native bfloat arithmetic (pure integer RNE bit-pack into threadgroup bfloat).
// ============================================================================

kernel void p9_up5_dense_aff8_g64(
    constant Up5Aff8GemmParams& P [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    // 16,384 B exact TGMem (double-buffered bfloat Ws0/Ws1 aliased with float epilogue y_tg)
    threadgroup float tg_pool[4096];
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (m0 >= P.M || n0 >= P.N) return;
    if ((P.K & 63u) != 0u) return;

    const uint k_groups = P.K >> 6;
    const bool full_m = (m0 + uint(BM) <= P.M);
    const bool full_n = (n0 + uint(BN) <= P.N);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.x_ptr);
    const device uchar*  W_dev = reinterpret_cast<const device uchar*>(P.w_u8_ptr);
    const device ushort* S_dev = reinterpret_cast<const device ushort*>(P.s_bf16_ptr);
    const device ushort* B_dev = reinterpret_cast<const device ushort*>(P.b_bf16_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    // 128 threads load 64 rows x 64 cols = 4,096 weights (32 weights / thread, 1 single g64 scale+bias!)
    const uint r_loc  = tid >> 1;          // 0..63
    const uint half_c = (tid & 1u) * 32u;  // 0 or 32
    const uint n_glob = n0 + r_loc;
    const bool n_ok   = (n_glob < P.N);

    auto load_w = [&](uint k, threadgroup bfloat* Wdst) {
        const uint g_idx = k >> 6;
        threadgroup bfloat* dst = Wdst + r_loc * 64u + half_c;
        if (n_ok) {
            const float sc = up5_bf16_bits_to_f32(S_dev[size_t(n_glob) * size_t(k_groups) + size_t(g_idx)]);
            const float bi = up5_bf16_bits_to_f32(B_dev[size_t(n_glob) * size_t(k_groups) + size_t(g_idx)]);
            const device uchar* wp = W_dev + size_t(n_glob) * size_t(P.K) + size_t(k + half_c);
            for (uint c = 0u; c < 32u; ++c) {
                dst[c] = up5_f32_to_bf16_storage(fma(float(wp[c]), sc, bi));
            }
        } else {
            const bfloat z = up5_f32_to_bf16_storage(0.0f);
            for (uint c = 0u; c < 32u; ++c) dst[c] = z;
        }
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (full_m && full_n) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };

    load_w(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k = 0u;
    for (; k + 2u * uint(BK) < P.K; k += 2u * uint(BK)) {
        run_step(int(k), tB0);
        load_w(k + uint(BK), Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(int(k + uint(BK)), tB1);
        load_w(k + 2u * uint(BK), Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + uint(BK) < P.K) {
        run_step(int(k), tB0);
        load_w(k + uint(BK), Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(int(k + uint(BK)), tB1);
    } else if (k < P.K) {
        run_step(int(k), tB0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool add_res = ((P.flags & 1u) != 0u) && (P.residual_ptr != 0ULL);
    const bool do_swiglu = ((P.flags & 4u) != 0u);
    device ushort* Y_out = reinterpret_cast<device ushort*>(P.y_ptr);
    const device ushort* R_in = reinterpret_cast<const device ushort*>(P.residual_ptr);

    if (do_swiglu) {
        // Expects interleaved [g0..g31, u0..u31] pairs inside each 64-col tile -> writes N/2 cols
        const uint n_half = P.N >> 1;
        const uint out_n0 = n0 >> 1;
        const float lim = P.swiglu_limit;
        for (uint r = sg; r < uint(BM); r += 4u) {
            if (m0 + r >= P.M) continue;
            const uint col = out_n0 + lane;
            if (col >= n_half) continue;
            float g = up5_round_f32_via_bf16(tg_pool[r * 64u + lane]);
            float u = up5_round_f32_via_bf16(tg_pool[r * 64u + 32u + lane]);
            if (lim > 0.0f) {
                g = metal::min(g, lim);
                u = metal::clamp(u, -lim, lim);
            }
            const float h = (g / (1.0f + metal::precise::exp(-g))) * u;
            Y_out[size_t(m0 + r) * size_t(n_half) + size_t(col)] = up5_f32_to_bf16_rne_bits(h);
        }
    } else {
        for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
            const uint r = idx >> 6;
            const uint c = idx & 63u;
            const uint gr = m0 + r;
            const uint gc = n0 + c;
            if (gr < P.M && gc < P.N) {
                float v = tg_pool[idx];
                if (add_res) {
                    v += up5_bf16_bits_to_f32(R_in[size_t(gr) * size_t(P.N) + size_t(gc)]);
                }
                Y_out[size_t(gr) * size_t(P.N) + size_t(gc)] = up5_f32_to_bf16_rne_bits(v);
            }
        }
    }
}

// Fast decode / low-M W8A16 Aff8 g64 GEMV (M <= 8, 8 simdgroups, ZERO act_quant, 1,024 B TGMem)
kernel void p9_up5_dense_aff8_g64_gemv(
    constant Up5Aff8GemmParams& P [[buffer(0)]],
    uint2 gid  [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n = gid.x;
    const uint m = gid.y;
    if (n >= P.N || m >= P.M || (P.K & 63u) != 0u) return;

    const uint k_groups = P.K >> 6;
    const device ushort* X_row = reinterpret_cast<const device ushort*>(P.x_ptr) + size_t(m) * size_t(P.K);
    const device uchar*  W_row = reinterpret_cast<const device uchar*>(P.w_u8_ptr) + size_t(n) * size_t(P.K);
    const device ushort* S_row = reinterpret_cast<const device ushort*>(P.s_bf16_ptr) + size_t(n) * size_t(k_groups);
    const device ushort* B_row = reinterpret_cast<const device ushort*>(P.b_bf16_ptr) + size_t(n) * size_t(k_groups);

    float acc = 0.0f;
    for (uint g = sg; g < k_groups; g += 8u) {
        const float sc = up5_bf16_bits_to_f32(S_row[g]);
        const float bi = up5_bf16_bits_to_f32(B_row[g]);
        const uint k0 = g << 6;
        const float x0 = up5_bf16_bits_to_f32(X_row[k0 + lane]);
        const float x1 = up5_bf16_bits_to_f32(X_row[k0 + lane + 32u]);
        const float w0 = fma(float(W_row[k0 + lane]), sc, bi);
        const float w1 = fma(float(W_row[k0 + lane + 32u]), sc, bi);
        acc = fma(w0, x0, acc);
        acc = fma(w1, x1, acc);
    }
    const float sg_sum = simd_sum(acc);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float y = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]
                + tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];
        if (((P.flags & 1u) != 0u) && (P.residual_ptr != 0ULL)) {
            y += up5_bf16_bits_to_f32(reinterpret_cast<const device ushort*>(P.residual_ptr)[size_t(m) * size_t(P.N) + size_t(n)]);
        }
        reinterpret_cast<device ushort*>(P.y_ptr)[size_t(m) * size_t(P.N) + size_t(n)] = up5_f32_to_bf16_rne_bits(y);
    }
}

// ============================================================================
// 6. BLOCK ATTENTION & FUSED ATTENTIVE CORRECTION (V2 TGMEM, D-SPLIT ONLY!)
//    Grid: (num_heads, d_splits, B_wave), TG: (128, 1, 1) (4 simdgroups)
//    - NO Split-K in-split acorr fold (RT2-D3-06: D-split exact err = 1.49e-8!)
//    - In-place O_ctx + (w_b * blk_gate[h]) * O_blk
//    - Guards mo == -INF, attn_sink == -INF, block_sink == -INF
//    - Rounds O_final to BF16 before conjugate RoPE
// ============================================================================

template <int BM, int DS, bool IS_ACORR, typename TgMemT>
static inline void up5_run_block_attn_v2(
    constant Up5BlockAttnParams& P,
    threadgroup TgMemT& tg,
    uint3 gid,
    uint  tid,
    uint  sg,
    uint  lane)
{
    const uint h = gid.x;
    const uint ds_idx = gid.y;
    const uint b = gid.z;
    if (h >= P.num_heads || ds_idx >= P.d_splits || b >= P.B_wave) return;
    if (P.d_splits == 0u || P.d_splits > 4u || (P.head_dim % P.d_splits) != 0u) return;

    const uint d_per_split = P.head_dim / P.d_splits;
    const uint d_start = ds_idx * d_per_split;
    const uint d_end = min(P.head_dim, d_start + d_per_split);

    const uint s_ctx = (P.seq_ctx_lens_ptr != 0ULL)
        ? min(reinterpret_cast<const device uint*>(P.seq_ctx_lens_ptr)[b], P.s_ctx_max)
        : P.s_ctx_max;
    const uint s_blk = (P.seq_blk_lens_ptr != 0ULL)
        ? min(reinterpret_cast<const device uint*>(P.seq_blk_lens_ptr)[b], P.max_block_slots)
        : P.max_block_slots;
    const uint pos_base = (P.seq_pos_base_ptr != 0ULL)
        ? reinterpret_cast<const device uint*>(P.seq_pos_base_ptr)[b]
        : 0u;
    const bool apply_rope = ((P.flags & 4u) != 0u) && (P.rope_params_ptr != 0ULL);
    const bool conj_rope  = ((P.flags & 8u) != 0u) && (P.rope_params_ptr != 0ULL);
    const bool causal_blk = ((P.flags & 2u) != 0u);
    const device V41InlineRopeParams* rp = reinterpret_cast<const device V41InlineRopeParams*>(P.rope_params_ptr);

    if (tid < uint(BM)) {
        tg.m_sh[tid] = -INFINITY;
        tg.l_sh[tid] = 0.0f;
        tg.al_sh[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nq = min(P.n_q, uint(BM));
    const device ushort* q_base = reinterpret_cast<const device ushort*>(P.q_bf16_ptr)
                                + (ulong(b) * ulong(P.n_q) * ulong(P.num_heads) + ulong(h)) * ulong(P.head_dim);
    const ulong q_row_stride = ulong(P.num_heads) * ulong(P.head_dim);
    const device ushort* kv_ctx_base = reinterpret_cast<const device ushort*>(P.kv_ctx_bf16_ptr)
                                     + ulong(b) * ulong(P.kv_ctx_stride_rows) * ulong(P.head_dim);
    const device ushort* kv_blk_base = reinterpret_cast<const device ushort*>(P.kv_blk_bf16_ptr)
                                     + ulong(b) * ulong(P.max_block_slots) * ulong(P.head_dim);
    device ushort* o_base = reinterpret_cast<device ushort*>(P.o_bf16_ptr)
                          + (ulong(b) * ulong(P.n_q) * ulong(P.num_heads) + ulong(h)) * ulong(P.head_dim);

    // Helper: load Q[d] for row r, applying interleaved 160K YaRN forward RoPE on last 64 channels
    // (448+2*p, 448+2*p+1) to match dfly2.py:_apply_rope_flat bit-for-bit!
    auto load_q_dot = [&](const device ushort* q_row, uint d, float qc0, float qs0, float qc1, float qs1) -> float {
        const float qv = up5_bf16_bits_to_f32(q_row[d]);
        if (!apply_rope || d < 448u) return qv;
        const float partner = simd_shuffle_xor(qv, 1u);
        const bool is_lo = (d & 1u) == 0u;
        const float c_v = (d < 480u) ? qc0 : qc1;
        const float s_v = (d < 480u) ? qs0 : qs1;
        return is_lo ? fma(qv, c_v, -partner * s_v) : fma(partner, s_v, qv * c_v);
    };

    // Each simdgroup handles rows r = sg, sg+4, ... (< nq); outputs written per d_sub chunk of size DS (32 or 64)
    // Register footprint strictly bounded -> 0 B AGX3 spill!
    for (uint d0 = d_start; d0 < d_end; d0 += uint(DS)) {
        const uint d_len = min(uint(DS), d_end - d0);
        // First compute exact online-softmax stats & O_ctx over context tokens
        for (uint r = sg; r < nq; r += 4u) {
            const device ushort* q_row = q_base + ulong(r) * q_row_stride;
            float qc0 = 1.0f, qs0 = 0.0f, qc1 = 1.0f, qs1 = 0.0f;
            if (apply_rope || conj_rope) {
                // Interleaved pairs: d=448+lane -> pairs 0..15; d=480+lane -> pairs 16..31
                up5_load_rope_160k_cs(pos_base + r, lane >> 1u, rp, qc0, qs0);
                up5_load_rope_160k_cs(pos_base + r, 16u + (lane >> 1u), rp, qc1, qs1);
            }
            float m_cur = -INFINITY;
            float l_cur = 0.0f;
            float o_acc0 = 0.0f;
            float o_acc1 = 0.0f;
            const uint my_d0 = d0 + lane;
            const uint my_d1 = d0 + lane + 32u;
            const bool ok0 = (lane < d_len);
            const bool ok1 = (DS == 64) && ((lane + 32u) < d_len);

            // Context KV loop
            for (uint s = 0u; s < s_ctx; ++s) {
                const device ushort* k_row = kv_ctx_base + ulong(s) * ulong(P.head_dim);
                float dot = 0.0f;
                for (uint d = lane; d < P.head_dim; d += 32u) {
                    const float qv = load_q_dot(q_row, d, qc0, qs0, qc1, qs1);
                    dot = fma(qv, up5_bf16_bits_to_f32(k_row[d]), dot);
                }
                const float sc = simd_sum(dot) * P.inv_sqrt_d;
                float al = 1.0f, w = 0.0f;
                up5_safe_logadd_pair(sc, m_cur, l_cur, al, w);
                o_acc0 = o_acc0 * al;
                o_acc1 = o_acc1 * al;
                if (w != 0.0f) {
                    if (ok0) o_acc0 = fma(w, up5_bf16_bits_to_f32(k_row[my_d0]), o_acc0);
                    if (ok1) o_acc1 = fma(w, up5_bf16_bits_to_f32(k_row[my_d1]), o_acc1);
                }
            }

            // Context attention sink (guarded against -INFINITY!)
            if (P.attn_sink_f32_ptr != 0ULL) {
                const float sink = reinterpret_cast<const device float*>(P.attn_sink_f32_ptr)[h];
                if (isfinite(sink) || sink > 0.0f) {
                    float al = 1.0f, w = 0.0f;
                    up5_safe_logadd_pair(sink, m_cur, l_cur, al, w);
                    o_acc0 *= al;
                    o_acc1 *= al;
                }
            }

            if (l_cur > 0.0f && isfinite(l_cur)) {
                const float inv_l = 1.0f / l_cur;
                o_acc0 *= inv_l;
                o_acc1 *= inv_l;
            } else {
                o_acc0 = 0.0f;
                o_acc1 = 0.0f;
            }

            if (IS_ACORR && s_blk > 0u) {
                // Re-read L1-hot Q for block-slot loop (exact D-split in-place fold!)
                float m_b = -INFINITY;
                float l_b = 0.0f;
                float ob0 = 0.0f;
                float ob1 = 0.0f;
                const device float* rel_row = (P.blk_rel_bias_f32_ptr != 0ULL)
                    ? (reinterpret_cast<const device float*>(P.blk_rel_bias_f32_ptr) + ulong(h) * ulong(P.max_block_slots))
                    : nullptr;
                for (uint j = 0u; j < s_blk; ++j) {
                    if (causal_blk && j > r) continue;
                    const device ushort* bk_row = kv_blk_base + ulong(j) * ulong(P.head_dim);
                    float dot = 0.0f;
                    for (uint d = lane; d < P.head_dim; d += 32u) {
                        const float qv = load_q_dot(q_row, d, qc0, qs0, qc1, qs1);
                        dot = fma(qv, up5_bf16_bits_to_f32(bk_row[d]), dot);
                    }
                    float sc = simd_sum(dot) * P.inv_sqrt_d;
                    if (rel_row != nullptr) sc += rel_row[j];
                    float al = 1.0f, w = 0.0f;
                    up5_safe_logadd_pair(sc, m_b, l_b, al, w);
                    ob0 *= al;
                    ob1 *= al;
                    if (w != 0.0f) {
                        if (ok0) ob0 = fma(w, up5_bf16_bits_to_f32(bk_row[my_d0]), ob0);
                        if (ok1) ob1 = fma(w, up5_bf16_bits_to_f32(bk_row[my_d1]), ob1);
                    }
                }
                if (P.block_sink_f32_ptr != 0ULL) {
                    const float bsink = reinterpret_cast<const device float*>(P.block_sink_f32_ptr)[h];
                    if (isfinite(bsink) || bsink > 0.0f) {
                        float al = 1.0f, w = 0.0f;
                        up5_safe_logadd_pair(bsink, m_b, l_b, al, w);
                        ob0 *= al;
                        ob1 *= al;
                    }
                }
                const float g_h = (P.blk_gate_f32_ptr != 0ULL)
                    ? reinterpret_cast<const device float*>(P.blk_gate_f32_ptr)[ulong(b) * ulong(P.num_heads) + ulong(h)]
                    : 1.0f;
                if (l_b > 0.0f && isfinite(l_b)) {
                    const float w_scale = g_h / l_b;
                    o_acc0 = fma(ob0, w_scale, o_acc0);
                    o_acc1 = fma(ob1, w_scale, o_acc1);
                }
            }

            // Round O_final to BF16 before optional interleaved conjugate RoPE (dfly2.py:158-163!)
            // Pairing is interleaved (448+2*p, 448+2*p+1): with sn=-sin,
            //   even lane -> r0*c + r1*s, odd lane -> r1*c - r0*s.
            o_acc0 = up5_round_f32_via_bf16(o_acc0);
            o_acc1 = up5_round_f32_via_bf16(o_acc1);

            device ushort* o_row = o_base + ulong(r) * q_row_stride;
            if (conj_rope && my_d0 >= 448u && my_d0 < 512u && ok0) {
                const float p0 = simd_shuffle_xor(o_acc0, 1u);
                const bool is_lo0 = (my_d0 & 1u) == 0u;
                const float c0 = (my_d0 < 480u) ? qc0 : qc1;
                const float s0 = (my_d0 < 480u) ? qs0 : qs1;
                const float r0 = is_lo0 ? fma(o_acc0, c0, p0 * s0) : fma(o_acc0, c0, -p0 * s0);
                o_row[my_d0] = up5_f32_to_bf16_rne_bits(r0);
            } else if (ok0) {
                o_row[my_d0] = up5_f32_to_bf16_rne_bits(o_acc0);
            }
            if (DS == 64 && ok1) {
                if (conj_rope && my_d1 >= 448u && my_d1 < 512u) {
                    const float p1 = simd_shuffle_xor(o_acc1, 1u);
                    const bool is_lo1 = (my_d1 & 1u) == 0u;
                    const float c1 = (my_d1 < 480u) ? qc0 : qc1;
                    const float s1 = (my_d1 < 480u) ? qs0 : qs1;
                    const float r1 = is_lo1 ? fma(o_acc1, c1, p1 * s1) : fma(o_acc1, c1, -p1 * s1);
                    o_row[my_d1] = up5_f32_to_bf16_rne_bits(r1);
                } else {
                    o_row[my_d1] = up5_f32_to_bf16_rne_bits(o_acc1);
                }
            }
        }
    }
    if (tid == 0u) {
        tg.m_sh[0] = 0.0f;
    }
}

kernel void p9_up5_dfly2_block_attn_bm32_v2(
    constant Up5BlockAttnParams& P [[buffer(0)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup P9Up5BlockAttnTgMemBM32V2 tg;
    up5_run_block_attn_v2<32, 64, false>(P, tg, gid, tid, sg, lane);
}

kernel void p9_up5_dfly2_block_attn_bm16_v2_ds64(
    constant Up5BlockAttnParams& P [[buffer(0)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup P9Up5BlockAttnTgMemBM16V2_Ds64 tg;
    up5_run_block_attn_v2<16, 64, false>(P, tg, gid, tid, sg, lane);
}

kernel void p9_up5_dfly2_block_attn_bm16_v2_ds32(
    constant Up5BlockAttnParams& P [[buffer(0)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup P9Up5BlockAttnTgMemBM16V2_Ds32 tg;
    up5_run_block_attn_v2<16, 32, false>(P, tg, gid, tid, sg, lane);
}

kernel void p9_up5_dfly2_acorr_bm16_v2_ds64(
    constant Up5BlockAttnParams& P [[buffer(0)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup P9Up5AcorrTgMemBM16V2_Ds64 tg;
    if (tid < 16u) {
        const bool ok_hb = (gid.x < P.num_heads && gid.z < P.B_wave);
        tg.blk_gate[tid] = (ok_hb && P.blk_gate_f32_ptr != 0ULL)
            ? reinterpret_cast<const device float*>(P.blk_gate_f32_ptr)[ulong(gid.z) * ulong(P.num_heads) + ulong(gid.x)]
            : 1.0f;
        tg.blk_sink[tid] = (ok_hb && P.block_sink_f32_ptr != 0ULL)
            ? reinterpret_cast<const device float*>(P.block_sink_f32_ptr)[gid.x]
            : -INFINITY;
    }
    up5_run_block_attn_v2<16, 64, true>(P, tg.base, gid, tid, sg, lane);
}

kernel void p9_up5_dfly2_acorr_bm16_v2_ds32(
    constant Up5BlockAttnParams& P [[buffer(0)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup P9Up5AcorrTgMemBM16V2_Ds32 tg;
    if (tid < 16u) {
        const bool ok_hb = (gid.x < P.num_heads && gid.z < P.B_wave);
        tg.blk_gate[tid] = (ok_hb && P.blk_gate_f32_ptr != 0ULL)
            ? reinterpret_cast<const device float*>(P.blk_gate_f32_ptr)[ulong(gid.z) * ulong(P.num_heads) + ulong(gid.x)]
            : 1.0f;
        tg.blk_sink[tid] = (ok_hb && P.block_sink_f32_ptr != 0ULL)
            ? reinterpret_cast<const device float*>(P.block_sink_f32_ptr)[gid.x]
            : -INFINITY;
    }
    up5_run_block_attn_v2<16, 32, true>(P, tg.base, gid, tid, sg, lane);
}

// ============================================================================
// 7. RMSNORM & PRE-FUSION UNFUSED SLOT-0 ANC_EMB SNAPSHOT KERNELS
// ============================================================================

kernel void p9_up5_dfly2_rmsnorm_bf16(
    constant Up5RmsNormParams& P [[buffer(0)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint row   [[threadgroup_position_in_grid]])
{
    if (row >= P.M || P.D == 0u) return;
    const device ushort* x = reinterpret_cast<const device ushort*>(P.in_bf16_ptr) + ulong(row) * ulong(P.D);
    const device ushort* w = reinterpret_cast<const device ushort*>(P.w_bf16_ptr);
    device ushort* y = reinterpret_cast<device ushort*>(P.out_bf16_ptr) + ulong(row) * ulong(P.D);

    float ss = 0.0f;
    for (uint d = tid; d < P.D; d += 256u) {
        const float v = up5_bf16_bits_to_f32(x[d]);
        ss = fma(v, v, ss);
    }
    const float sg_ss = simd_sum(ss);
    threadgroup float tg_ss[8];
    if (lane == 0u) tg_ss[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float sum = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]
                        + tg_ss[4] + tg_ss[5] + tg_ss[6] + tg_ss[7];
        tg_ss[0] = rsqrt(sum / float(P.D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_ss[0];
    for (uint d = tid; d < P.D; d += 256u) {
        const float v = up5_bf16_bits_to_f32(x[d]) * inv_rms;
        const float wt = up5_bf16_bits_to_f32(w[d]);
        y[d] = up5_f32_to_bf16_rne_bits(v * wt);
    }
}

kernel void p9_up5_dfly2_save_anc_and_fuse_bf16(
    constant Up5Dfly2MtpFuseParams& P [[buffer(0)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint row   [[threadgroup_position_in_grid]])
{
    if (row >= P.M || P.D == 0u) return;
    const device ushort* emb = reinterpret_cast<const device ushort*>(P.emb_bf16_ptr) + ulong(row) * ulong(P.D);
    const device ushort* hid = reinterpret_cast<const device ushort*>(P.h_bf16_ptr) + ulong(row) * ulong(P.D);
    const device ushort* ew  = reinterpret_cast<const device ushort*>(P.enorm_w_ptr);
    const device ushort* hw  = reinterpret_cast<const device ushort*>(P.hnorm_w_ptr);
    device ushort* out_f     = reinterpret_cast<device ushort*>(P.fused_out_ptr) + ulong(row) * ulong(P.D);

    // Save unfused slot-0 anc_emb BEFORE mtp_fusion!
    const bool is_slot0 = (P.block_size > 0u) && ((row % P.block_size) == 0u);
    const uint blk_idx = (P.block_size > 0u) ? (row / P.block_size) : 0u;
    if (is_slot0 && blk_idx < P.B_wave && P.anc_emb_out_ptr != 0ULL) {
        device ushort* anc_dst = reinterpret_cast<device ushort*>(P.anc_emb_out_ptr) + ulong(blk_idx) * ulong(P.D);
        for (uint d = tid; d < P.D; d += 256u) {
            anc_dst[d] = emb[d];
        }
    }

    float sse = 0.0f, ssh = 0.0f;
    for (uint d = tid; d < P.D; d += 256u) {
        const float ve = up5_bf16_bits_to_f32(emb[d]);
        const float vh = up5_bf16_bits_to_f32(hid[d]);
        sse = fma(ve, ve, sse);
        ssh = fma(vh, vh, ssh);
    }
    const float sg_e = simd_sum(sse);
    const float sg_h = simd_sum(ssh);
    threadgroup float tg_e[8], tg_h[8];
    if (lane == 0u) {
        tg_e[sg] = sg_e;
        tg_h[sg] = sg_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float se = tg_e[0] + tg_e[1] + tg_e[2] + tg_e[3] + tg_e[4] + tg_e[5] + tg_e[6] + tg_e[7];
        const float sh = tg_h[0] + tg_h[1] + tg_h[2] + tg_h[3] + tg_h[4] + tg_h[5] + tg_h[6] + tg_h[7];
        tg_e[0] = rsqrt(se / float(P.D) + P.eps);
        tg_h[0] = rsqrt(sh / float(P.D) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float re = tg_e[0], rh = tg_h[0];
    for (uint d = tid; d < P.D; d += 256u) {
        const float en = up5_bf16_bits_to_f32(emb[d]) * re * up5_bf16_bits_to_f32(ew[d]);
        const float hn = up5_bf16_bits_to_f32(hid[d]) * rh * up5_bf16_bits_to_f32(hw[d]);
        out_f[d] = up5_f32_to_bf16_rne_bits(en + hn);
    }
}

// ============================================================================
// 8. MODE 1C POST-HEAD: c3* / DFly2.1 / LiLiCorr E_lowrank & FUSED DBLAST K=4
// ============================================================================

kernel void p9_up5_dfly2_post_head_c3star_lc(
    constant Up5PostHeadParams& P [[buffer(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]])
{
    const uint m = gid.y;
    const uint col_blk = gid.x;
    const uint col = col_blk * 256u + tid;
    if (m >= P.M || col >= P.rank) return;
    if (P.e_low_u8_ptr == 0ULL || P.e_low_s_ptr == 0ULL || P.token_ids_ptr == 0ULL) return;

    const int32_t tok = reinterpret_cast<const device int32_t*>(P.token_ids_ptr)[m];
    if (tok < 0 || uint(tok) >= P.V) {
        reinterpret_cast<device ushort*>(P.out_buf_ptr)[ulong(m) * ulong(P.rank) + ulong(col)] = 0u;
        return;
    }
    const uint g_cnt = max(1u, P.rank >> 6);
    const uint g_idx = col >> 6;
    const uchar q = reinterpret_cast<const device uchar*>(P.e_low_u8_ptr)[ulong(tok) * ulong(P.rank) + ulong(col)];
    const ushort s = reinterpret_cast<const device ushort*>(P.e_low_s_ptr)[ulong(tok) * ulong(g_cnt) + ulong(g_idx)];
    const ushort b = (P.e_low_b_ptr != 0ULL)
        ? reinterpret_cast<const device ushort*>(P.e_low_b_ptr)[ulong(tok) * ulong(g_cnt) + ulong(g_idx)]
        : ushort(0u);
    float val = up5_aff8_dequant(q, s, b);
    if (P.mix_w_ptr != 0ULL) {
        val += up5_bf16_bits_to_f32(reinterpret_cast<const device ushort*>(P.mix_w_ptr)[ulong(m) * ulong(P.rank) + ulong(col)]);
    }
    reinterpret_cast<device ushort*>(P.out_buf_ptr)[ulong(m) * ulong(P.rank) + ulong(col)] = up5_f32_to_bf16_rne_bits(val);
}

// Fused online-LSE full-vocab DBLAST K=4 (0 B logit write; first-finite & isnan guarded!)
kernel void p9_up5_dfly2_dblast_k4_online_lse(
    constant Up5PostHeadParams& P [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]])
{
    if (m >= P.M || P.V == 0u || P.rank == 0u || P.k_mix == 0u) return;
    if (P.u_w_ptr == 0ULL || P.mix_w_ptr == 0ULL || P.out_buf_ptr == 0ULL) return;
    // Enforce RT2-D1-07 DBLAST-SL gate when Shortlist mode is selected
    if (P.mode == kUp5Dfly2Mode1CPostHeadDblastShortlist && P.inv_temp > 0.0f && P.alpha_eff < 1.30f) return;

    const device ushort* u_mat = reinterpret_cast<const device ushort*>(P.u_w_ptr);
    const device float*  mix_r = reinterpret_cast<const device float*>(P.mix_w_ptr)
                               + ulong(m) * ulong(P.k_mix) * ulong(P.rank);
    const uint k_eff = min(P.k_mix, 4u);

    float lmax = -INFINITY;
    float lsum = 0.0f;
    float lsum_u = 0.0f;

    for (uint v = tid; v < P.V; v += 256u) {
        const device ushort* uv = u_mat + ulong(v) * ulong(P.rank);
        float z_best = -INFINITY;
        float z_sum = 0.0f;
        for (uint g = 0u; g < k_eff; ++g) {
            const device float* mg = mix_r + ulong(g) * ulong(P.rank);
            float dot = 0.0f;
            for (uint r = 0u; r < P.rank; ++r) {
                dot = fma(up5_bf16_bits_to_f32(uv[r]), mg[r], dot);
            }
            const float zg = dot * P.inv_temp;
            if (isnan(zg)) continue;
            if (zg > z_best) {
                z_sum = isfinite(z_best) ? (z_sum * metal::exp(z_best - zg) + 1.0f) : 1.0f;
                z_best = zg;
            } else if (isfinite(zg) && isfinite(z_best)) {
                z_sum += metal::exp(zg - z_best);
            }
        }
        const float z = (z_sum > 0.0f && isfinite(z_best)) ? (z_best + metal::log(z_sum)) : z_best;
        if (isnan(z)) continue;
        if (z > lmax) {
            if (isfinite(z) && isfinite(lmax)) {
                const float dl = lmax - z;
                const float sc = metal::exp(dl);
                lsum_u = (sc > 0.0f && isfinite(dl)) ? (lsum_u * sc + lsum * sc * dl) : 0.0f;
                lsum = lsum * sc + 1.0f;
            } else if (isinf(z) && z > 0.0f) {
                if (isinf(lmax) && lmax > 0.0f) { lsum += 1.0f; }
                else { lsum = 1.0f; lsum_u = 0.0f; }
            } else {
                // First finite element (lmax == -INFINITY)
                lsum = 1.0f;
                lsum_u = 0.0f;
            }
            lmax = z;
        } else if (isfinite(z) && isfinite(lmax)) {
            const float dv = z - lmax;
            const float e = metal::exp(dv);
            lsum += e;
            if (e > 0.0f && isfinite(dv)) lsum_u += dv * e;
        } else if (isinf(z) && z > 0.0f && isinf(lmax) && lmax > 0.0f) {
            lsum += 1.0f;
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_s[8];
    threadgroup float tg_su[8];
    const float sg_m_v = simd_max(lmax);
    const float w_l = (isfinite(lmax) && isfinite(sg_m_v))
        ? metal::exp(lmax - sg_m_v)
        : ((isinf(lmax) && lmax > 0.0f && isinf(sg_m_v) && sg_m_v > 0.0f) ? 1.0f : 0.0f);
    const float dm = (isfinite(lmax) && isfinite(sg_m_v)) ? (lmax - sg_m_v) : 0.0f;
    const float sg_s_v  = simd_sum(lsum * w_l);
    const float sg_su_v = simd_sum((w_l > 0.0f && isfinite(dm)) ? (lsum_u * w_l + lsum * w_l * dm) : 0.0f);
    if (lane == 0u) {
        tg_m[sg]  = sg_m_v;
        tg_s[sg]  = sg_s_v;
        tg_su[sg] = sg_su_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = -INFINITY, gs = 0.0f, gsu = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            if (tg_m[i] > gm) {
                if (isfinite(tg_m[i]) && isfinite(gm)) {
                    const float dg = gm - tg_m[i];
                    const float sc = metal::exp(dg);
                    gsu = ((sc > 0.0f && isfinite(dg)) ? (gsu * sc + gs * sc * dg) : 0.0f) + tg_su[i];
                    gs = gs * sc + tg_s[i];
                } else {
                    gs = tg_s[i];
                    gsu = tg_su[i];
                }
                gm = tg_m[i];
            } else if (isfinite(tg_m[i]) && isfinite(gm)) {
                const float d = tg_m[i] - gm;
                const float sc = metal::exp(d);
                gs += tg_s[i] * sc;
                if (sc > 0.0f && isfinite(d)) gsu += tg_su[i] * sc + tg_s[i] * sc * d;
            } else if (isinf(tg_m[i]) && tg_m[i] > 0.0f && isinf(gm) && gm > 0.0f) {
                gs += tg_s[i];
            }
        }
        Up5TargetEntropyOut out_e;
        out_e.target_max = gm;
        out_e.target_lse = (gs > 0.0f && isfinite(gm)) ? (gm + metal::log(gs)) : gm;
        out_e.target_H1  = (gs > 0.0f && isfinite(gm)) ? (metal::log(gs) - gsu / gs) : 0.0f;
        out_e.flags = 0u;
        reinterpret_cast<device Up5TargetEntropyOut*>(P.out_buf_ptr)[m] = out_e;
    }
}
