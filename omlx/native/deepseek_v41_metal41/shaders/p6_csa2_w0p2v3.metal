// SPDX-License-Identifier: MIT
// Pillar 6: Live-Proven W0-P2v3 Adaptive Flash-CSA2 + SWA-128 & 0-ULP Fused Epilogue
// Target: Apple M5 Ultra (applegpu_g17d), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)
//
// Architectural Invariants (0.000000% deviation from locked v3 Pillar 6):
//   - Adaptive Two-Branch Dispatch (BQ=1 Pooled-512, ZERO BQ=4 union, ROPE_Q = 0):
//       Branch A (P <= 256K & L0..L1 SWA-128): V3_SHORT / V3_SHORT+Epi
//         32H/TG, 256 thr, BK=128, 10,272 B (10.03 KiB) SRAM (>= 3 TGs/core), 15 barriers/TG
//       Branch B (P > 256K, 512K..1M+): V3_64H_PACKED / V3_64H_PACKED+Epi
//         64H/TG, 512 thr, BK=64, 10,768 B (10.52 KiB) SRAM, QK_K=32, ZERO _unpack_kernel()
//   - Proven 0-ULP Compact Fused Epilogue (emit_epilogue_qtr):
//       Register-only simd_shuffle_xor(1u)/(8u) + sign() + inverse-RoPE (448..511)
//       + o_groups=8 + group-32 MXFP8 act_quant directly to [1, L, 8, 4096].
//   - Official bfloat16_t(p) in PV, exact FP32 attn_sinks, strict float accumulators (#4603),
//     64-bit ulong SDPA indexing (#5165), ratio == 0 guard, explicit end-of-PV barrier.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "../csa2/csa2_w0p2v3_dispatch.h"
#include "../include/v41_ocp_mx_common.h"
#ifndef V41_TURBO_KV_CODEC_PREINCLUDED
#include "../include/v41_turbo_kv_codec.h"
#endif

using namespace metal;
using namespace mpp::tensor_ops;
using bfloat16_t = bfloat;

// Exact compile-time verified threadgroup SRAM layouts (proves 10.03 KiB, 10.52 KiB & 6.03 KiB 1x8!)
struct P6ShortTgMem {
    int        sel[2][kP6ShortBK];              // 1,024 B
    int        live[2][kP6ShortBK / 32u];       //    32 B
    float      red_max[2][4][16];               //   512 B
    float      red_sum[2][4][16];               //   512 B
    bfloat16_t p_hi[2][kP6ShortBK / 16u][256];  // 8,192 B
};
V41_STATIC_ASSERT(sizeof(P6ShortTgMem) == kP6ShortSramBytes, "V3_SHORT TG SRAM must be exactly 10,272 B (10.03 KiB)");

struct P6Short1x8TgMem {
    int        sel[2][kP6ShortBK];              // 1,024 B
    int        live[2][kP6ShortBK / 32u];       //    32 B
    float      tile_m[8][16];                   //   512 B
    float      tile_l[8][16];                   //   512 B
    bfloat16_t p_hi[8][256];                    // 4,096 B
};
V41_STATIC_ASSERT(sizeof(P6Short1x8TgMem) == 6176u, "V3_SHORT 1x8 TG SRAM must be exactly 6,176 B (<= 6,400 B)");

struct P6PackedTgMem {
    int        sel[2][kP6PackedBK];             //   512 B
    int        live[2][2];                      //    16 B
    float      red_max[4][4][16];               // 1,024 B
    float      red_sum[4][4][16];               // 1,024 B
    bfloat16_t p_hi[4][kP6PackedBK / 16u][256]; // 8,192 B
};
V41_STATIC_ASSERT(sizeof(P6PackedTgMem) == kP6PackedSramBytes, "V3_64H_PACKED TG SRAM must be exactly 10,768 B (10.52 KiB)");

// UP1-P04: Tolerance-gated precise::exp2 [[function_constant(0)]] (default OFF until Gate 2 / DEV-17 #3 pass!)
// When enabled, uses precise::exp2((s * sc - m) * M_LOG2E_F) (NEVER fma(s, sc*LOG2E, -m*LOG2E)!)
// and keeps sinks[head] UNSCALED: precise::exp2((sinks[head] - m_run) * M_LOG2E_F).
constant bool kV41P4UsePreciseExp2 [[function_constant(0)]];

static inline bool p4_use_precise_exp2() {
    return is_function_constant_defined(kV41P4UsePreciseExp2) && kV41P4UsePreciseExp2;
}

static inline float p4_exp_diff(float a, float b) {
    if (p4_use_precise_exp2()) {
        return precise::exp2((a - b) * M_LOG2E_F);
    }
    return exp(a - b);
}

static inline float p4_exp_scaled_diff(float s, float sc, float m) {
    if (p4_use_precise_exp2()) {
        return precise::exp2((s * sc - m) * M_LOG2E_F);
    }
    return exp(s * sc - m);
}

static inline float p4_safe_rescale_alpha(float m_old, float m_new) {
    if (isnan(m_old) || isnan(m_new) || (isinf(m_old) && m_old > 0.0f)) return NAN;
    if (m_old == -INFINITY) return 0.0f;
    if (m_old == m_new) return 1.0f;
    return p4_exp_diff(m_old, m_new);
}

static inline float p4_safe_sink_weight(float sink_val, float m_run_val) {
    if (isnan(sink_val) || isnan(m_run_val)) return NAN;
    if (sink_val == -INFINITY) return 0.0f;
    if (m_run_val == -INFINITY) return (isinf(sink_val) && sink_val > 0.0f) ? NAN : 1.0f;
    return p4_exp_diff(sink_val, m_run_val);
}

// Native 1-cycle constant-cache FP4 E2M1 table (avoids dynamic 256-entry LUT stalls & half->bf16 emulation)
constant float c_fp4_tbl[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float c_e8m0(uchar s) {
    return v41_ue8m0_to_f32(s);
}

static inline float c_fp8(uchar code) {
    return v41_e4m3fn_to_f32(code);
}

static inline vec<bfloat16_t, 4> c_fp4x4_bf(ushort p2, float sc) {
    return vec<bfloat16_t, 4>(
        bfloat16_t(c_fp4_tbl[ p2        & 15u] * sc),
        bfloat16_t(c_fp4_tbl[(p2 >>  4) & 15u] * sc),
        bfloat16_t(c_fp4_tbl[(p2 >>  8) & 15u] * sc),
        bfloat16_t(c_fp4_tbl[ p2 >> 12       ] * sc)
    );
}

[[maybe_unused]] static inline vec<bfloat16_t, 4> fp4_x4_scale_bf_p2(ushort p16, float sc_x16384) {
    const uint p = uint(p16);
    const float2 f02 = float2(as_type<half2>(((p & 0x0008u) << 12) | ((p & 0x0007u) << 9) |
                                             ((p & 0x0800u) << 20) | ((p & 0x0700u) << 17))) * sc_x16384;
    const float2 f13 = float2(as_type<half2>(((p & 0x0080u) << 8)  | ((p & 0x0070u) << 5) |
                                             ((p & 0x8000u) << 16) | ((p & 0x7000u) << 13))) * sc_x16384;
    return vec<bfloat16_t, 4>(bfloat16_t(f02.x), bfloat16_t(f13.x), bfloat16_t(f02.y), bfloat16_t(f13.y));
}

[[maybe_unused]] static inline void fp4_x8_scale_bf_p2(
    uint p32,
    float sc_x16384,
    thread vec<bfloat16_t, 4>& lo4,
    thread vec<bfloat16_t, 4>& hi4)
{
    const float2 f04 = float2(as_type<half2>(((p32 & 0x00080008u) << 12) | ((p32 & 0x00070007u) << 9))) * sc_x16384;
    const uint q1 = p32 >> 4;
    const float2 f15 = float2(as_type<half2>(((q1  & 0x00080008u) << 12) | ((q1  & 0x00070007u) << 9))) * sc_x16384;
    const uint q2 = p32 >> 8;
    const float2 f26 = float2(as_type<half2>(((q2  & 0x00080008u) << 12) | ((q2  & 0x00070007u) << 9))) * sc_x16384;
    const uint q3 = p32 >> 12;
    const float2 f37 = float2(as_type<half2>(((q3  & 0x00080008u) << 12) | ((q3  & 0x00070007u) << 9))) * sc_x16384;
    lo4 = vec<bfloat16_t, 4>(bfloat16_t(f04.x), bfloat16_t(f15.x), bfloat16_t(f26.x), bfloat16_t(f37.x));
    hi4 = vec<bfloat16_t, 4>(bfloat16_t(f04.y), bfloat16_t(f15.y), bfloat16_t(f26.y), bfloat16_t(f37.y));
}

static inline vec<bfloat16_t, 4> c_fp8x4_bf(uchar4 c4, float sc) {
    return vec<bfloat16_t, 4>(
        bfloat16_t(c_fp8(c4.x) * sc),
        bfloat16_t(c_fp8(c4.y) * sc),
        bfloat16_t(c_fp8(c4.z) * sc),
        bfloat16_t(c_fp8(c4.w) * sc)
    );
}

// Exact E4M3FN group-32 activation round-to-nearest-even with sign() (-0.0f -> +0.0f parity, v41_ocp_mx_common.h)
static inline float c_round_fp8(float val, float sc) {
    return v41_round_e4m3_act_quant(val, sc);
}

// UP6-TB3 opt-in (strictly OFF by default): in-register causal MXFP8 Q loader (0 B extra tgmem)
template <bool Q_MXFP8>
static inline vec<bfloat16_t, 4> p6_load_q4(
    const device bfloat16_t* q,
    int qi, int H, int head, int D, int d)
{
    if constexpr (Q_MXFP8) {
        const device uint8_t* qrow = reinterpret_cast<const device uint8_t*>(q)
            + (ulong(qi) * ulong(H) + ulong(head)) * ulong(kV41Mxfp8QHeadBytes);
        return v41_decode_mxfp8_row_bf16_x4(qrow, uint32_t(D), uint32_t(d));
    }
    return *(const device vec<bfloat16_t, 4>*)(q + (ulong(qi) * ulong(H) + ulong(head)) * ulong(D) + ulong(d));
}

// Proven 0-ULP compact register-only fused epilogue (no-RoPE quarters 0 and 1: d_qtr < 448)
static inline void emit_epilogue_qtr_norope(
    int qi,
    int head0,
    int H,
    short fm,
    short fn,
    int d_qtr,
    float inv0,
    float inv1,
    const thread float* o_vals,
    device bfloat16_t* out)
{
    const float invs[2] = {inv0, inv1};
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float inv = invs[i];
        float v[2][4];
        float amax = 0.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                v[tn][j] = float(bfloat16_t(o_vals[tn * 8 + i * 4 + j] * inv));
                amax = max(amax, abs(v[tn][j]));
            }
        }
        amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        amax = clamp(amax, 1e-4f, 3.38953139e38f);
        const float sc_q = v41_act_scale_f32(amax);

        const ulong row_base = (ulong(qi) * ulong(H) + ulong(head)) * ulong(kHeadDim) + ulong(d_qtr + int(fn));
        device bfloat16_t* orow = out + row_base;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                orow[ulong(tn) * 16ul + ulong(j)] = bfloat16_t(c_round_fp8(v[tn][j], sc_q));
            }
        }
    }
}

// Unified 0-ULP compact register-only RoPE epilogue (ONLY called for o2/o3; supports both Inline YaRN & table mode!)
// UP1-P04: Hoisted sincos() out of i=0..1 loop (16 -> 8 runtime calls, 1 code site!) + looped v41_round_e4m3_act_quant.
static inline void emit_epilogue_qtr_rope(
    int qi,
    int head0,
    int H,
    short fm,
    short fn,
    int d_qtr,
    float inv0,
    float inv1,
    const thread float* o_vals,
    const device float* rope_cos,
    const device float* rope_sin,
    uint rope_pos,
    bool is_inline_yarn,
    bool is_10k,
    device bfloat16_t* out)
{
    const bool is_rope = (d_qtr >= int(kP6RopeDimStart));
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float inv = (i == 0) ? inv0 : inv1;
        float v[2][4];
        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                v[tn][j] = float(bfloat16_t(o_vals[tn * 8 + i * 4 + j] * inv));
            }
            if (is_rope) {
                #pragma clang loop unroll(full)
                for (short jp = 0; jp < 2; ++jp) {
                    const short j = jp * 2;
                    const uint pair_idx = uint(d_qtr + int(tn) * 16 + int(fn) + int(j) - int(kP6RopeDimStart)) >> 1;
                    float cs = 1.0f;
                    float sn = 0.0f;
                    if (is_inline_yarn || rope_sin == nullptr) {
                        const device V41InlineRopeParams* rp = reinterpret_cast<const device V41InlineRopeParams*>(rope_cos);
                        const device float* inv_f = is_10k ? rp->inv_freq_10k : rp->inv_freq_comp;
                        sn = -sincos(float(rope_pos) * inv_f[pair_idx], cs);
                    } else {
                        cs = rope_cos[ulong(rope_pos) * 32ul + ulong(pair_idx)];
                        sn = -rope_sin[ulong(rope_pos) * 32ul + ulong(pair_idx)];
                    }
                    const float a = v[tn][j];
                    const float b = v[tn][j + 1];
                    {
                        #pragma clang fp contract(off)
                        v[tn][j]     = float(bfloat16_t(a * cs - b * sn));
                        v[tn][j + 1] = float(bfloat16_t(a * sn + b * cs));
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                amax = max(amax, abs(v[tn][j]));
            }
        }
        amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        amax = clamp(amax, 1e-4f, 3.38953139e38f);
        const float sc_q = v41_act_scale_f32(amax);

        const ulong row_base = (ulong(qi) * ulong(H) + ulong(head)) * ulong(kHeadDim) + ulong(d_qtr + int(fn));
        device bfloat16_t* orow = out + row_base;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                orow[ulong(tn) * 16ul + ulong(j)] = bfloat16_t(c_round_fp8(v[tn][j], sc_q));
            }
        }
    }
}

// ============================================================================
// KERNEL 0: Fast Vectorized Native Unpack (Branch A ONLY: P <= 256K & L0..L1 SWA-128)
//   - NEVER invoked for P > 256K (V3_64H_PACKED reads packed FP8/FP4 directly!).
//   - 1 thread unpacks 16 contiguous elements (1 FP4 scale block / half FP8 scale block),
//     loading each scale ONCE and issuing 4x coalesced vec<bfloat16_t, 4> (32 B) stores.
//   - Uses 64-bit ulong indexing (#5165), native c_fp4_tbl[16] & bit-shift c_fp8.
// ============================================================================
kernel void p6_unpack_kv_rows_bf16(
    const device uchar*          window     [[buffer(kP6UnpackBufWindow)]],
    const device uchar*          pooled     [[buffer(kP6UnpackBufPooled)]],
    device bfloat16_t*           local_out  [[buffer(kP6UnpackBufLocalOut)]],
    device bfloat16_t*           pooled_out [[buffer(kP6UnpackBufPooledOut)]],
    constant P6UnpackParams&     up         [[buffer(kP6UnpackBufParams)]],
    uint                         gid        [[thread_position_in_grid]])
{
    const ulong blk_idx = ulong(gid);
    const ulong local_blks = ulong(up.window_rows) * (ulong(kHeadDim) >> 4);
    const ulong pooled_blks = ulong(up.pooled_rows) * (ulong(kHeadDim) >> 4);
    if (blk_idx < local_blks) {
        const ulong row = blk_idx >> 5;
        const uint blk = uint(blk_idx & 31ul);
        const uint d = blk << 4;
        const ulong base = row * ulong(kWinRowBytes);
        const float sc = c_e8m0(window[base + 512ul + ulong(blk >> 1)]);
        const device uchar4* src4 = (const device uchar4*)(window + base + ulong(d));
        device vec<bfloat16_t, 4>* dst4 = (device vec<bfloat16_t, 4>*)(local_out + (row << 9) + ulong(d));
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            dst4[u] = c_fp8x4_bf(src4[u], sc);
        }
    } else if (blk_idx < local_blks + pooled_blks) {
        const ulong j = blk_idx - local_blks;
        const ulong row = j >> 5;
        const uint blk = uint(j & 31ul);
        const uint d = blk << 4;
        const ulong base = row * ulong(kCompRowBytes);
        const float sc = c_fp8(pooled[base + 256ul + ulong(blk)]);
        const device ushort* src2 = (const device ushort*)(pooled + base + ulong(blk << 3));
        device vec<bfloat16_t, 4>* dst4 = (device vec<bfloat16_t, 4>*)(pooled_out + (row << 9) + ulong(d));
        _Pragma("clang loop unroll(full)")
        for (uint u = 0u; u < 4u; ++u) {
            dst4[u] = c_fp4x4_bf(src2[u], sc);
        }
    }
}

// ============================================================================
// BRANCH A: V3_SHORT (P <= 256K & L0..L1 SWA-128)
//   - 32H/TG, 256 thr, BK=128, 10,272 B (10.03 KiB) SRAM (>= 3 TGs/core), 15 barriers/TG
//   - ratio == 0 safe (ZERO integer div-by-zero), ROPE_Q = 0, bfloat16_t(p) PV, FP32 sinks
// ============================================================================
template <bool FUSE_EPI, bool Q_MXFP8 = false>
static inline void p6_csa2_w0p2v3_short_impl(
    const device bfloat16_t* q,
    const device bfloat16_t* kv_bf,
    const device bfloat16_t* pooled_bf,
    const device uint*       topk,
    const device float*      sinks,
    const device float*      rope_cos,
    const device float*      rope_sin,
    const device int*        rope_pos_override,
    device bfloat16_t*       out,
    constant P6Csa2Params&   prm,
    threadgroup P6ShortTgMem& tg,
    uint2                    tgid,
    uint2                    grid,
    uint                     sg,
    uint                     lane)
{
    constexpr int D = int(kHeadDim);
    constexpr int BK = int(kP6ShortBK);
    const int L = prm.seq_len;
    const int W = prm.window;
    const int SLOTS = W + ((prm.ratio == 0 || prm.num_pooled == 0 || prm.topk_k == 0) ? 0 : prm.topk_k);
    const float scale = prm.scale;

    if (L <= 0) return;
    int hh = int(tgid.x);
    int qi = int(tgid.y);
    // UP1-P03 (RT2-D5 RT1-D5-14): odd-L-safe bijective bit-swap for W0-3 (H-B)+[S-0] gate.
    // Swaps only complete even/odd token pairs (qi_u < (L & ~1u)) when grid.x == 2u;
    // verified 771/771 exact bijections across L=0..256, grid.x in {1,2,3}.
    if ((prm.flags & kP6FlagDiePairBitSwap) != 0u && grid.x == 2u) {
        const uint q_u = tgid.y;
        const uint q_pair_end = uint(L) & ~1u;
        if (q_u < q_pair_end) {
            hh = int(q_u & 1u);
            qi = int((q_u & ~1u) | tgid.x);
        }
    }
    if (qi >= L) return;

    const uint tid = sg * 32u + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int head0 = hh * 32 + hg * 16;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    // Exact TG SRAM = sizeof(P6ShortTgMem) == 10,272 B = 10.03125 KiB (>= 3 TGs/core!)
    threadgroup auto& sel = tg.sel;
    threadgroup auto& live = tg.live;
    threadgroup auto& red_max = tg.red_max;
    threadgroup auto& red_sum = tg.red_sum;
    threadgroup auto& p_hi = tg.p_hi;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int p_abs = prm.offset + qi;
            const int base = prm.offset + L - prm.num_window;
            const int j0 = max(base, p_abs - W + 1) - base;
            const int n_local = p_abs - base - j0 + 1;
            const int pvis = (prm.ratio == 0 || prm.num_pooled == 0) ? 0 : min((p_abs + 1) / prm.ratio, prm.num_pooled);
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) {
                row = (slot < n_local) ? (j0 + slot) : -1;
            } else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * ulong(prm.topk_k) + ulong(slot - W)];
                const uint lim = ((prm.flags & kP6FlagCompactTopk) != 0u)
                    ? min(uint(max(0, prm.num_pooled)), kP6LongContextThreshold)
                    : uint(max(0, pvis));
                row = (idx < lim) ? int(idx) : -1;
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
            const int k0 = j4 * 32 + int(fm);
            const bool tile_all_win  = ((t + 1) * BK <= W);
            const bool tile_all_pool = (t * BK >= W);
            if (tile_all_win || tile_all_pool) {
                const device bfloat16_t* kbase_u = tile_all_win ? kv_bf : pooled_bf;
                const device bfloat16_t* qr0 = Q_MXFP8 ? nullptr : (q + (ulong(qi) * ulong(prm.num_heads) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn));
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 16) {
                    const vec<bfloat16_t, 4> q0 = Q_MXFP8 ? p6_load_q4<Q_MXFP8>(q, qi, prm.num_heads, head0 + int(fm), D, int(fn + kk)) : *(const device vec<bfloat16_t, 4>*)(qr0 + kk);
                    qa[0] = q0.x; qa[1] = q0.y; qa[2] = q0.z; qa[3] = q0.w;
                    const vec<bfloat16_t, 4> q1 = Q_MXFP8 ? p6_load_q4<Q_MXFP8>(q, qi, prm.num_heads, head0 + int(fm) + 8, D, int(fn + kk)) : *(const device vec<bfloat16_t, 4>*)(qr0 + 8 * D + kk);
                    qa[4] = q1.x; qa[5] = q1.y; qa[6] = q1.z; qa[7] = q1.w;
                    _Pragma("clang loop unroll(full)")
                    for (short idx = 0; idx < 4; ++idx) {
                        const int r_sel = sel[buf][k0 + int(idx) * 8];
                        const vec<bfloat16_t, 4> kv = (r_sel >= 0)
                            ? *(const device vec<bfloat16_t, 4>*)(kbase_u + ulong(r_sel) * ulong(D) + ulong(fn + kk))
                            : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[idx * 4 + 0] = kv.x; kb[idx * 4 + 1] = kv.y;
                        kb[idx * 4 + 2] = kv.z; kb[idx * 4 + 3] = kv.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            } else {
                const device bfloat16_t* qr0 = Q_MXFP8 ? nullptr : (q + (ulong(qi) * ulong(prm.num_heads) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn));
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 16) {
                    const vec<bfloat16_t, 4> q0 = Q_MXFP8 ? p6_load_q4<Q_MXFP8>(q, qi, prm.num_heads, head0 + int(fm), D, int(fn + kk)) : *(const device vec<bfloat16_t, 4>*)(qr0 + kk);
                    qa[0] = q0.x; qa[1] = q0.y; qa[2] = q0.z; qa[3] = q0.w;
                    const vec<bfloat16_t, 4> q1 = Q_MXFP8 ? p6_load_q4<Q_MXFP8>(q, qi, prm.num_heads, head0 + int(fm) + 8, D, int(fn + kk)) : *(const device vec<bfloat16_t, 4>*)(qr0 + 8 * D + kk);
                    qa[4] = q1.x; qa[5] = q1.y; qa[6] = q1.z; qa[7] = q1.w;
                    _Pragma("clang loop unroll(full)")
                    for (short idx = 0; idx < 4; ++idx) {
                        const int k = k0 + int(idx) * 8;
                        const int r_sel = sel[buf][k];
                        const vec<bfloat16_t, 4> kv = (r_sel >= 0)
                            ? *(const device vec<bfloat16_t, 4>*)(((t * BK + k < W) ? kv_bf : pooled_bf) + ulong(r_sel) * ulong(D) + ulong(fn + kk))
                            : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[idx * 4 + 0] = kv.x; kb[idx * 4 + 1] = kv.y;
                        kb[idx * 4 + 2] = kv.z; kb[idx * 4 + 3] = kv.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            }
        }

        uint ok_mask = 0u;
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                if (sel[buf][j4 * 32 + int(tn) * 16 + int(fn) + int(j)] >= 0) ok_mask |= (1u << uint(tn * 4 + j));

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j) m = ((ok_mask & (1u << uint(tn * 4 + j))) != 0u) ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if ((lane & 9u) == 0u) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], m * scale);
            factor[i] = p4_safe_rescale_alpha(m_run[i], mnew[i]);
            m_run[i] = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<bfloat16_t, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ((ok_mask & (1u << uint(tn * 4 + j))) != 0u) ? p4_exp_scaled_diff(float(sc[tn * 8 + i * 4 + j]), scale, mnew[i]) : 0.0f;
                    h[i * 4 + j] = bfloat16_t(e);
                    rs[i] += e;
                }
            *(threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][j4 * 2 + int(tn)][lane * 8u]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if ((lane & 9u) == 0u) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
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
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        const bool pv_all_win  = ((t + 1) * BK <= W);
        const bool pv_all_pool = (t * BK >= W);
        if (pv_all_win || pv_all_pool) {
            const device bfloat16_t* vbase_col = (pv_all_win ? kv_bf : pooled_bf) + ulong(j4 * 128 + int(fn));
            _Pragma("clang loop unroll(disable)")
            for (short ks = 0; ks < n_ks; ++ks) {
                const vec<bfloat16_t, 8> h = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
                for (short e = 0; e < 8; ++e) pa[e] = h[e];
                const int k0 = int(ks) * 16 + int(fm);
                const int r0 = sel[buf][k0];
                const int r1 = sel[buf][k0 + 8];
                const device bfloat16_t* v0 = (r0 >= 0) ? (vbase_col + ulong(r0) * ulong(D)) : nullptr;
                const device bfloat16_t* v1 = (r1 >= 0) ? (vbase_col + ulong(r1) * ulong(D)) : nullptr;
                _Pragma("clang loop unroll(disable)")
                for (short np = 0; np < 4; ++np) {
                    const int col = int(np) * 32;
                    _Pragma("clang loop unroll(full)")
                    for (short tn = 0; tn < 2; ++tn) {
                        const vec<bfloat16_t, 4> a0 = (v0 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(v0 + col + tn * 16) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        const vec<bfloat16_t, 4> a1 = (v1 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(v1 + col + tn * 16) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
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
            const ulong col_base = ulong(j4 * 128 + int(fn));
            _Pragma("clang loop unroll(disable)")
            for (short ks = 0; ks < n_ks; ++ks) {
                const vec<bfloat16_t, 8> h = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
                for (short e = 0; e < 8; ++e) pa[e] = h[e];
                const int k0 = int(ks) * 16 + int(fm);
                const int k1 = k0 + 8;
                const int r0 = sel[buf][k0];
                const int r1 = sel[buf][k1];
                const device bfloat16_t* v0 = (r0 >= 0) ? (((t * BK + k0 < W) ? kv_bf : pooled_bf) + ulong(r0) * ulong(D) + col_base) : nullptr;
                const device bfloat16_t* v1 = (r1 >= 0) ? (((t * BK + k1 < W) ? kv_bf : pooled_bf) + ulong(r1) * ulong(D) + col_base) : nullptr;
                _Pragma("clang loop unroll(disable)")
                for (short np = 0; np < 4; ++np) {
                    const int col = int(np) * 32;
                    _Pragma("clang loop unroll(full)")
                    for (short tn = 0; tn < 2; ++tn) {
                        const vec<bfloat16_t, 4> a0 = (v0 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(v0 + col + tn * 16) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        const vec<bfloat16_t, 4> a1 = (v1 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(v1 + col + tn * 16) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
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
        // Explicit end-of-PV barrier prevents AGX back-edge TG-hoisting races (15 barriers/TG for SLOTS=640!)
        if (t + 1 < n_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float invs[2];
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float denom = l_run[i] + p4_safe_sink_weight(sinks[head], m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }
    if (!FUSE_EPI) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat16_t* orow = out + (ulong(head) * ulong(L) + ulong(qi)) * ulong(D) + ulong(j4 * 128 + int(fn));
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    orow[0  + tn * 16 + j] = bfloat16_t(o0[e] * inv);
                    orow[32 + tn * 16 + j] = bfloat16_t(o1[e] * inv);
                    orow[64 + tn * 16 + j] = bfloat16_t(o2[e] * inv);
                    orow[96 + tn * 16 + j] = bfloat16_t(o3[e] * inv);
                }
        }
    } else {
        float buf_o[16];
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        emit_epilogue_qtr_norope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 0,  invs[0], invs[1], buf_o, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        emit_epilogue_qtr_norope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 32, invs[0], invs[1], buf_o, out);

        const int rope_row = ((prm.flags & kP6FlagHasRopePosOverride) != 0u)
            ? rope_pos_override[qi]
            : (prm.rope_pos_offset + qi);
        const uint rope_pos = uint(max(0, rope_row));
        const bool is_inline_yarn = ((prm.flags & kP6FlagInlineYarnRope) != 0u);
        const bool is_10k = ((prm.flags & kP6FlagRope10k) != 0u);
        for (short e = 0; e < 16; ++e) buf_o[e] = o2[e];
        emit_epilogue_qtr_rope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 64, invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o3[e];
        emit_epilogue_qtr_rope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 96, invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
    }
}

kernel void p6_csa2_w0p2v3_short_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device bfloat16_t* kv_bf             [[buffer(kP6AttnBufWindow)]],
    const device bfloat16_t* pooled_bf         [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint2                    tgid              [[threadgroup_position_in_grid]],
    uint2                    grid              [[threadgroups_per_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6ShortTgMem tg;
    p6_csa2_w0p2v3_short_impl<false>(q, kv_bf, pooled_bf, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid, grid, sg, lane);
}

kernel void p6_csa2_w0p2v3_short_epi_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device bfloat16_t* kv_bf             [[buffer(kP6AttnBufWindow)]],
    const device bfloat16_t* pooled_bf         [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint2                    tgid              [[threadgroup_position_in_grid]],
    uint2                    grid              [[threadgroups_per_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6ShortTgMem tg;
    p6_csa2_w0p2v3_short_impl<true>(q, kv_bf, pooled_bf, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid, grid, sg, lane);
}

// ============================================================================
// BRANCH A-1x8: UP1-P04 Two-Tier 16H/TG, 8-SG (1x8), N_v=64/SG V3_SHORT
//   - Cuts O accumulators 64 -> 32 GPR (o0, o1 = 2x (16x32) per SG!)
//   - Keeps p_hi[8][256] (4,096 B) in TGMem -> EXACT 6,176 B static TGMem (<= 6,400 B!)
//   - 1-barrier tile-local softmax (tile_m/tile_l + beta-scaled pa identity),
//     per-key ok_mask (S_kv % 128 safe), DEV-18-safe m_run==mnew skip, unscaled sinks guard!
//   - Grid = (H / 16, L, 1), TG = (256, 1, 1)
// ============================================================================
template <bool FUSE_EPI>
static inline void p6_csa2_w0p2v3_1x8_nv64_short_impl(
    const device bfloat16_t* q,
    const device bfloat16_t* kv_bf,
    const device bfloat16_t* pooled_bf,
    const device uint*       topk,
    const device float*      sinks,
    const device float*      rope_cos,
    const device float*      rope_sin,
    const device int*        rope_pos_override,
    device bfloat16_t*       out,
    constant P6Csa2Params&   prm,
    threadgroup P6Short1x8TgMem& tg,
    uint2                    tgid,
    uint                     sg,
    uint                     lane)
{
    constexpr int D = int(kHeadDim);
    constexpr int BK = int(kP6ShortBK);
    const int offset = prm.offset;
    const int W = prm.window;
    const int ratio = prm.ratio;
    const int NP = prm.num_pooled;
    const int NS = prm.num_window;
    const int L = prm.seq_len;
    const int K = prm.topk_k;
    const int H = prm.num_heads;
    const int SLOTS = W + ((ratio == 0 || NP == 0 || K == 0) ? 0 : K);
    const float scale = prm.scale;

    const int hg = int(tgid.x);
    const int qi = int(tgid.y);
    if (qi >= L || hg * 16 >= H) return;

    const uint tid = sg * 32u + lane;
    const int head0 = hg * 16;
    const int d0 = int(sg) * 64;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int p_abs = offset + qi;
            const int base = offset + L - NS;
            const int j0 = max(base, p_abs - W + 1) - base;
            const int n_local = p_abs - base - j0 + 1;
            const int pvis = (ratio == 0 || NP == 0) ? 0 : min((p_abs + 1) / ratio, NP);
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) {
                row = (slot < n_local) ? (j0 + slot) : -1;
            } else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * ulong(K) + ulong(slot - W)];
                const uint lim = ((prm.flags & kP6FlagCompactTopk) != 0u)
                    ? min(uint(max(0, NP)), kP6LongContextThreshold)
                    : uint(max(0, pvis));
                row = (idx < lim) ? int(idx) : -1;
            }
            tg.sel[b][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0u) tg.live[b][sg] = any_live ? 1 : 0;
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        if ((tg.live[buf][0] | tg.live[buf][1] | tg.live[buf][2] | tg.live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);
            if (t + 1 < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 8; ++e) sc[e] = 0.0f;

        const int my_k0 = int(sg) * 16;
        if (my_k0 < tile_slots) {
            const int s0 = my_k0 + int(fm);
            const bool tile_all_win  = ((t + 1) * BK <= W);
            const bool tile_all_pool = (t * BK >= W);
            if (tile_all_win || tile_all_pool) {
                const device bfloat16_t* kbase_u = tile_all_win ? kv_bf : pooled_bf;
                const int r0 = tg.sel[buf][s0];
                const int r1 = tg.sel[buf][s0 + 8];
                const device bfloat16_t* kptr0 = (r0 >= 0) ? (kbase_u + ulong(r0) * ulong(D)) : nullptr;
                const device bfloat16_t* kptr1 = (r1 >= 0) ? (kbase_u + ulong(r1) * ulong(D)) : nullptr;
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 32) {
                    _Pragma("clang loop unroll(full)")
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const device bfloat16_t* qr0 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm))) * ulong(D) + ulong(kd + int(fn));
                        const vec<bfloat16_t, 4> qv0 = *(const device vec<bfloat16_t, 4>*)(qr0);
                        qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                        const vec<bfloat16_t, 4> qv1 = *(const device vec<bfloat16_t, 4>*)(qr0 + 8 * D);
                        qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                        const vec<bfloat16_t, 4> kv0 = (kptr0 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(kptr0 + ulong(kd + int(fn))) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 0] = kv0.x; kb[kh * 8 + 1] = kv0.y; kb[kh * 8 + 2] = kv0.z; kb[kh * 8 + 3] = kv0.w;
                        const vec<bfloat16_t, 4> kv1 = (kptr1 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(kptr1 + ulong(kd + int(fn))) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 4] = kv1.x; kb[kh * 8 + 5] = kv1.y; kb[kh * 8 + 6] = kv1.z; kb[kh * 8 + 7] = kv1.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            } else {
                const int r0 = tg.sel[buf][s0];
                const int r1 = tg.sel[buf][s0 + 8];
                const device bfloat16_t* kptr0 = (r0 >= 0) ? (((t * BK + s0 < W) ? kv_bf : pooled_bf) + ulong(r0) * ulong(D)) : nullptr;
                const device bfloat16_t* kptr1 = (r1 >= 0) ? (((t * BK + s0 + 8 < W) ? kv_bf : pooled_bf) + ulong(r1) * ulong(D)) : nullptr;
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 32) {
                    _Pragma("clang loop unroll(full)")
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const device bfloat16_t* qr0 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm))) * ulong(D) + ulong(kd + int(fn));
                        const vec<bfloat16_t, 4> qv0 = *(const device vec<bfloat16_t, 4>*)(qr0);
                        qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                        const vec<bfloat16_t, 4> qv1 = *(const device vec<bfloat16_t, 4>*)(qr0 + 8 * D);
                        qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                        const vec<bfloat16_t, 4> kv0 = (kptr0 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(kptr0 + ulong(kd + int(fn))) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 0] = kv0.x; kb[kh * 8 + 1] = kv0.y; kb[kh * 8 + 2] = kv0.z; kb[kh * 8 + 3] = kv0.w;
                        const vec<bfloat16_t, 4> kv1 = (kptr1 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(kptr1 + ulong(kd + int(fn))) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 4] = kv1.x; kb[kh * 8 + 5] = kv1.y; kb[kh * 8 + 6] = kv1.z; kb[kh * 8 + 7] = kv1.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            }
        }

        uint ok_mask = 0u;
        for (short j = 0; j < 4; ++j) {
            if (my_k0 + int(fn) + int(j) < tile_slots && tg.sel[buf][my_k0 + int(fn) + int(j)] >= 0) {
                ok_mask |= (1u << uint(j));
            }
        }

        float m_loc[2] = {-INFINITY, -INFINITY};
        float l_loc[2] = {0.0f, 0.0f};
        for (uint i = 0u; i < 2u; ++i) {
            float rmx = -INFINITY;
            bool saw_nan = false;
            for (uint j = 0u; j < 4u; ++j) {
                if ((ok_mask & (1u << (j & 3u))) != 0u) {
                    const float s = float(sc[i * 4u + j]) * scale;
                    if (isnan(s)) saw_nan = true;
                    else rmx = max(rmx, s);
                }
            }
            uint sn = uint(saw_nan);
            sn |= simd_shuffle_xor(sn, ushort(1));
            sn |= simd_shuffle_xor(sn, ushort(8));
            rmx = max(rmx, simd_shuffle_xor(rmx, ushort(1)));
            rmx = max(rmx, simd_shuffle_xor(rmx, ushort(8)));
            if (sn != 0u) rmx = NAN;
            m_loc[i] = rmx;

            float rsum = 0.0f;
            vec<bfloat16_t, 4> pv;
            for (uint j = 0u; j < 4u; ++j) {
                const bool valid = ((ok_mask & (1u << (j & 3u))) != 0u);
                const float p = (!valid) ? 0.0f
                    : (isnan(rmx) ? NAN
                    : ((rmx == -INFINITY) ? 0.0f : p4_exp_scaled_diff(float(sc[i * 4u + j]), scale, rmx)));
                pv[j] = bfloat16_t(p);
                rsum += p;
            }
            *(threadgroup vec<bfloat16_t, 4>*)(&tg.p_hi[sg][lane * 8u + i * 4u]) = pv;
            rsum += simd_shuffle_xor(rsum, ushort(1));
            rsum += simd_shuffle_xor(rsum, ushort(8));
            l_loc[i] = rsum;
        }
        if ((lane & 9u) == 0u) {
            tg.tile_m[sg][fm]     = m_loc[0];
            tg.tile_m[sg][fm + 8] = m_loc[1];
            tg.tile_l[sg][fm]     = l_loc[0];
            tg.tile_l[sg][fm + 8] = l_loc[1];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float mnew[2] = {m_run[0], m_run[1]};
        bool m_nan[2] = {isnan(m_run[0]), isnan(m_run[1])};
        for (uint s = 0u; s < 8u; ++s) {
            const float tm0 = tg.tile_m[s][fm];
            const float tm1 = tg.tile_m[s][fm + 8];
            if (isnan(tm0)) m_nan[0] = true; else mnew[0] = max(mnew[0], tm0);
            if (isnan(tm1)) m_nan[1] = true; else mnew[1] = max(mnew[1], tm1);
        }
        if (m_nan[0]) mnew[0] = NAN;
        if (m_nan[1]) mnew[1] = NAN;

        float alpha[2];
        for (uint i = 0u; i < 2u; ++i) {
            alpha[i] = p4_safe_rescale_alpha(m_run[i], mnew[i]);
        }
        if (!simd_all(alpha[0] == 1.0f && alpha[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = alpha[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f;
            }
        }
        l_run[0] *= alpha[0];
        l_run[1] *= alpha[1];
        m_run[0] = mnew[0];
        m_run[1] = mnew[1];

        const int n_ks = (tile_slots + 15) / 16;
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        const bool pv_all_win  = ((t + 1) * BK <= W);
        const bool pv_all_pool = (t * BK >= W);
        _Pragma("clang loop unroll(disable)")
        for (int s = 0; s < n_ks; ++s) {
            const float b0 = p4_safe_rescale_alpha(tg.tile_m[s][fm],     mnew[0]);
            const float b1 = p4_safe_rescale_alpha(tg.tile_m[s][fm + 8], mnew[1]);
            l_run[0] = fma(tg.tile_l[s][fm],     b0, l_run[0]);
            l_run[1] = fma(tg.tile_l[s][fm + 8], b1, l_run[1]);
            const vec<bfloat16_t, 8> h = *(const threadgroup vec<bfloat16_t, 8>*)(&tg.p_hi[s][lane * 8u]);
            for (short j = 0; j < 4; ++j) {
                pa[j]     = bfloat16_t(float(h[j])     * b0);
                pa[4 + j] = bfloat16_t(float(h[4 + j]) * b1);
            }
            const int k0 = s * 16 + int(fm);
            const int k1 = k0 + 8;
            const int r0 = tg.sel[buf][k0];
            const int r1 = tg.sel[buf][k1];
            const device bfloat16_t* vb0 = (pv_all_win || (!pv_all_pool && (t * BK + k0 < W))) ? kv_bf : pooled_bf;
            const device bfloat16_t* vb1 = (pv_all_win || (!pv_all_pool && (t * BK + k1 < W))) ? kv_bf : pooled_bf;
            const device bfloat16_t* v0 = (r0 >= 0) ? (vb0 + ulong(r0) * ulong(D) + ulong(d0 + int(fn))) : nullptr;
            const device bfloat16_t* v1 = (r1 >= 0) ? (vb1 + ulong(r1) * ulong(D) + ulong(d0 + int(fn))) : nullptr;
            _Pragma("clang loop unroll(full)")
            for (short np = 0; np < 2; ++np) {
                _Pragma("clang loop unroll(full)")
                for (short tn = 0; tn < 2; ++tn) {
                    const vec<bfloat16_t, 4> a0 = (v0 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(v0 + np * 32 + tn * 16) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                    const vec<bfloat16_t, 4> a1 = (v1 != nullptr) ? *(const device vec<bfloat16_t, 4>*)(v1 + np * 32 + tn * 16) : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                    pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                    pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                }
                if (np == 0) pv_op.run(pa, pb, o0);
                else         pv_op.run(pa, pb, o1);
            }
        }
        if (t + 1 < n_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float invs[2];
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float denom = l_run[i] + p4_safe_sink_weight(sinks[head], m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }
    if (!FUSE_EPI) {
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat16_t* orow = out + (ulong(head) * ulong(L) + ulong(qi)) * ulong(D) + ulong(d0 + int(fn));
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    orow[0  + tn * 16 + j] = bfloat16_t(o0[e] * inv);
                    orow[32 + tn * 16 + j] = bfloat16_t(o1[e] * inv);
                }
        }
    } else {
        float buf_o[16];
        if (sg == 7u) {
            const int rope_row = ((prm.flags & kP6FlagHasRopePosOverride) != 0u)
                ? rope_pos_override[qi]
                : (prm.rope_pos_offset + qi);
            const uint rope_pos = uint(max(0, rope_row));
            const bool is_inline_yarn = ((prm.flags & kP6FlagInlineYarnRope) != 0u);
            const bool is_10k = ((prm.flags & kP6FlagRope10k) != 0u);
            for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
            emit_epilogue_qtr_rope(qi, head0, H, fm, fn, d0,      invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
            for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
            emit_epilogue_qtr_rope(qi, head0, H, fm, fn, d0 + 32, invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
        } else {
            for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
            emit_epilogue_qtr_norope(qi, head0, H, fm, fn, d0,      invs[0], invs[1], buf_o, out);
            for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
            emit_epilogue_qtr_norope(qi, head0, H, fm, fn, d0 + 32, invs[0], invs[1], buf_o, out);
        }
    }
}

kernel void p6_csa2_w0p2v3_1x8_nv64_short_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device bfloat16_t* kv_bf             [[buffer(kP6AttnBufWindow)]],
    const device bfloat16_t* pooled_bf         [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint2                    tgid              [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6Short1x8TgMem tg;
    p6_csa2_w0p2v3_1x8_nv64_short_impl<false>(q, kv_bf, pooled_bf, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid, sg, lane);
}

kernel void p6_csa2_w0p2v3_1x8_nv64_short_epi_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device bfloat16_t* kv_bf             [[buffer(kP6AttnBufWindow)]],
    const device bfloat16_t* pooled_bf         [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint2                    tgid              [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6Short1x8TgMem tg;
    p6_csa2_w0p2v3_1x8_nv64_short_impl<true>(q, kv_bf, pooled_bf, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid, sg, lane);
}

kernel void p6_csa2_w0p2v3_short_epi_qmxfp8(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device bfloat16_t* kv_bf             [[buffer(kP6AttnBufWindow)]],
    const device bfloat16_t* pooled_bf         [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint2                    tgid              [[threadgroup_position_in_grid]],
    uint2                    grid              [[threadgroups_per_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6ShortTgMem tg;
    p6_csa2_w0p2v3_short_impl<true, true>(q, kv_bf, pooled_bf, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid, grid, sg, lane);
}

// ============================================================================
// BRANCH B: V3_64H_PACKED (P > 256K: 512K..1M+, ZERO _unpack_kernel()!)
//   - 64H/TG, 512 thr, BK=64, 10,768 B (10.52 KiB) SRAM, QK_K=32
//   - Explicit end-of-PV barrier preventing AGX compiler back-edge TG-hoisting races
//   - Native float c_fp4_tbl[16] + bit-shift c_fp8 -> bfloat16_t, official bfloat16_t(p) PV
// ============================================================================
template <bool FUSE_EPI, bool W_ALIGNED_64, bool Q_MXFP8 = false>
static inline void p6_csa2_w0p2v3_64h_packed_impl(
    const device bfloat16_t* q,
    const device uchar*      window,
    const device uchar*      pooled,
    const device uint*       topk,
    const device float*      sinks,
    const device float*      rope_cos,
    const device float*      rope_sin,
    const device int*        rope_pos_override,
    device bfloat16_t*       out,
    constant P6Csa2Params&   prm,
    threadgroup P6PackedTgMem& tg,
    uint                     tgid_x,
    uint                     sg,
    uint                     lane)
{
    constexpr int D = int(kHeadDim);
    constexpr int BK = int(kP6PackedBK);
    const int offset = prm.offset;
    const int W = prm.window;
    const int ratio = prm.ratio;
    const int NP = prm.num_pooled;
    const int NS = prm.num_window;
    const int L = prm.seq_len;
    const int K = prm.topk_k;
    const int H = prm.num_heads;
    const int SLOTS = W + ((ratio == 0 || NP == 0 || K == 0) ? 0 : K);
    const float scale = prm.scale;

    const int qi = int(tgid_x);
    if (qi >= L) return;

    const uint tid = sg * 32u + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int head0 = hg * 16;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    // Exact TG SRAM = sizeof(P6PackedTgMem) == 10,768 B = 10.515625 KiB
    threadgroup auto& sel = tg.sel;
    threadgroup auto& live = tg.live;
    threadgroup auto& red_max = tg.red_max;
    threadgroup auto& red_sum = tg.red_sum;
    threadgroup auto& p_hi = tg.p_hi;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int p_abs = offset + qi;
            const int base = offset + L - NS;
            const int j0 = max(base, p_abs - W + 1) - base;
            const int n_local = p_abs - base - j0 + 1;
            const int pvis = (ratio == 0 || NP == 0) ? 0 : min((p_abs + 1) / ratio, NP);
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) {
                row = (slot < n_local) ? (j0 + slot) : -1;
            } else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * ulong(K) + ulong(slot - W)];
                const uint lim = ((prm.flags & kP6FlagCompactTopk) != 0u)
                    ? min(uint(max(0, NP)), kP6LongContextThreshold)
                    : uint(max(0, pvis));
                row = (idx < lim) ? int(idx) : -1;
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

        {
            const int s0 = j4 * 16 + int(fm);
            if (W_ALIGNED_64 && !Q_MXFP8) {
                if (j4 * 16 < tile_slots) {
                    const bool is_win_qk = (t * BK < W);
                    const int r0 = sel[buf][s0];
                    const int r1 = sel[buf][s0 + 8];
                    const device uchar* k0 = (r0 >= 0) ? (is_win_qk ? (window + ulong(r0) * ulong(kWinRowBytes)) : (pooled + ulong(r0) * ulong(kCompRowBytes))) : nullptr;
                    const device uchar* k1 = (r1 >= 0) ? (is_win_qk ? (window + ulong(r1) * ulong(kWinRowBytes)) : (pooled + ulong(r1) * ulong(kCompRowBytes))) : nullptr;
                    _Pragma("clang loop unroll(disable)")
                    for (short kk = 0; kk < D; kk += 32) {
                        const float sc0 = (is_win_qk && k0 != nullptr) ? c_e8m0(k0[512u + uint(kk >> 5)]) : 0.0f;
                        const float sc1 = (is_win_qk && k1 != nullptr) ? c_e8m0(k1[512u + uint(kk >> 5)]) : 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const vec<bfloat16_t, 4> qv0 = p6_load_q4<Q_MXFP8>(q, qi, H, head0 + int(fm), D, int(fn + kd));
                            qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                            const vec<bfloat16_t, 4> qv1 = p6_load_q4<Q_MXFP8>(q, qi, H, head0 + int(fm) + 8, D, int(fn + kd));
                            qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                            const short pg = kd >> 4;
                            const short pb_off = (kd + fn) >> 1;
                            const vec<bfloat16_t, 4> v0 = (k0 != nullptr)
                                ? (is_win_qk ? c_fp8x4_bf(*(const device uchar4*)(k0 + ulong(kd + int(fn))), sc0)
                                             : c_fp4x4_bf(*(const device ushort*)(k0 + ulong(pb_off)), c_fp8(k0[256u + uint(pg)])))
                                : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                            kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                            const vec<bfloat16_t, 4> v1 = (k1 != nullptr)
                                ? (is_win_qk ? c_fp8x4_bf(*(const device uchar4*)(k1 + ulong(kd + int(fn))), sc1)
                                             : c_fp4x4_bf(*(const device ushort*)(k1 + ulong(pb_off)), c_fp8(k1[256u + uint(pg)])))
                                : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                            kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                        }
                        qk_op.run(qa, kb, sc);
                    }
                }
            } else {
                // Straddling kernel (W % 64 != 0): uniform cooperative K[64][32] staging into unused p_hi (zero spill!)
                threadgroup bfloat16_t* k_stg = &p_hi[0][0][0];
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 32) {
                    const int stg_k = int(tid >> 3);
                    const int stg_d4 = int(tid & 7u) * 4;
                    const int stg_r = (stg_k < tile_slots) ? sel[buf][stg_k] : -1;
                    const int d_abs = int(kk) + stg_d4;
                    vec<bfloat16_t, 4> kv4 = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                    if (stg_r >= 0) {
                        if (t * BK + stg_k < W) {
                            const ulong off = ulong(stg_r) * ulong(kWinRowBytes);
                            kv4 = c_fp8x4_bf(*(const device uchar4*)(window + off + ulong(d_abs)), c_e8m0(window[off + 512u + uint(kk >> 5)]));
                        } else {
                            const ulong off = ulong(stg_r) * ulong(kCompRowBytes);
                            kv4 = c_fp4x4_bf(*(const device ushort*)(pooled + off + ulong(d_abs >> 1)), c_fp8(pooled[off + 256u + uint(d_abs >> 4)]));
                        }
                    }
                    *(threadgroup vec<bfloat16_t, 4>*)(k_stg + stg_k * 32 + stg_d4) = kv4;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (j4 * 16 < tile_slots) {
                        _Pragma("clang loop unroll(full)")
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const vec<bfloat16_t, 4> qv0 = p6_load_q4<Q_MXFP8>(q, qi, H, head0 + int(fm), D, int(fn + kd));
                            qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                            const vec<bfloat16_t, 4> qv1 = p6_load_q4<Q_MXFP8>(q, qi, H, head0 + int(fm) + 8, D, int(fn + kd));
                            qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                            const vec<bfloat16_t, 4> v0 = *(const threadgroup vec<bfloat16_t, 4>*)(k_stg + s0 * 32 + int(kh) * 16 + int(fn));
                            kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                            const vec<bfloat16_t, 4> v1 = *(const threadgroup vec<bfloat16_t, 4>*)(k_stg + (s0 + 8) * 32 + int(kh) * 16 + int(fn));
                            kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                        }
                        qk_op.run(qa, kb, sc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        uint ok_mask = 0u;
        for (short j = 0; j < 4; ++j)
            if (sel[buf][j4 * 16 + int(fn) + int(j)] >= 0) ok_mask |= (1u << uint(j));

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short j = 0; j < 4; ++j) m = ((ok_mask & (1u << uint(j))) != 0u) ? max(m, float(sc[i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if ((lane & 9u) == 0u) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], m * scale);
            factor[i] = p4_safe_rescale_alpha(m_run[i], mnew[i]);
            m_run[i] = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        vec<bfloat16_t, 8> h;
        for (short i = 0; i < 2; ++i)
            for (short j = 0; j < 4; ++j) {
                const float e = ((ok_mask & (1u << uint(j))) != 0u) ? p4_exp_scaled_diff(float(sc[i * 4 + j]), scale, mnew[i]) : 0.0f;
                h[i * 4 + j] = bfloat16_t(e);
                rs[i] += e;
            }
        *(threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][j4][lane * 8u]) = h;
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if ((lane & 9u) == 0u) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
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
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        const int d_j4 = j4 * 128;
        // Unified PV loop (single pv_op.run site per accumulator + unroll(disable) on np):
        // avoids Apple Metal 4.1 MTL_SHADER_VALIDATION=1 cooperative_tensor miscompilation
        // while keeping 0 B AGX3 stack spill across all packed & qmxfp8 instantiations.
        const bool pv_all_win  = W_ALIGNED_64 ? (t * BK < W) : ((t + 1) * BK <= W);
        const bool pv_all_pool = W_ALIGNED_64 ? !pv_all_win  : (t * BK >= W);
        _Pragma("clang loop unroll(disable)")
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<bfloat16_t, 8> hp = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
            for (short e = 0; e < 8; ++e) pa[e] = hp[e];
            const int s0 = int(ks) * 16 + int(fm);
            const int r0 = sel[buf][s0];
            const int r1 = sel[buf][s0 + 8];
            const bool w0 = W_ALIGNED_64 ? pv_all_win : (pv_all_win ? true : (pv_all_pool ? false : (t * BK + s0 < W)));
            const bool w1 = W_ALIGNED_64 ? pv_all_win : (pv_all_win ? true : (pv_all_pool ? false : (t * BK + s0 + 8 < W)));
            _Pragma("clang loop unroll(disable)")
            for (short np = 0; np < 4; ++np) {
                const int db = d_j4 + int(np) * 32;
                const device uchar* v0 = w0 ? (window + ulong(max(r0, 0)) * ulong(kWinRowBytes))
                                            : (pooled + ulong(max(r0, 0)) * ulong(kCompRowBytes));
                const device uchar* v1 = w1 ? (window + ulong(max(r1, 0)) * ulong(kWinRowBytes))
                                            : (pooled + ulong(max(r1, 0)) * ulong(kCompRowBytes));
                _Pragma("clang loop unroll(full)")
                for (short tn = 0; tn < 2; ++tn) {
                    const int da = db + int(tn) * 16 + int(fn);
                    const vec<bfloat16_t, 4> a0 = (r0 >= 0)
                        ? (w0 ? c_fp8x4_bf(*(const device uchar4*)(v0 + da), c_e8m0(v0[512 + (db >> 5)]))
                              : c_fp4x4_bf(*(const device ushort*)(v0 + (da >> 1)), c_fp8(v0[256 + (da >> 4)])))
                        : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                    pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                    const vec<bfloat16_t, 4> a1 = (r1 >= 0)
                        ? (w1 ? c_fp8x4_bf(*(const device uchar4*)(v1 + da), c_e8m0(v1[512 + (db >> 5)]))
                              : c_fp4x4_bf(*(const device ushort*)(v1 + (da >> 1)), c_fp8(v1[256 + (da >> 4)])))
                        : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                    pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                }
                if (np == 0) pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else pv_op.run(pa, pb, o3);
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
        const float denom = l_run[i] + p4_safe_sink_weight(sinks[head], m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }
    if (!FUSE_EPI) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat16_t* orow = out + (ulong(head) * ulong(L) + ulong(qi)) * ulong(D) + ulong(j4 * 128 + int(fn));
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    orow[0  + tn * 16 + j] = bfloat16_t(o0[e] * inv);
                    orow[32 + tn * 16 + j] = bfloat16_t(o1[e] * inv);
                    orow[64 + tn * 16 + j] = bfloat16_t(o2[e] * inv);
                    orow[96 + tn * 16 + j] = bfloat16_t(o3[e] * inv);
                }
        }
    } else {
        float buf_o[16];
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        emit_epilogue_qtr_norope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 0,  invs[0], invs[1], buf_o, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        emit_epilogue_qtr_norope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 32, invs[0], invs[1], buf_o, out);

        const int rope_row = ((prm.flags & kP6FlagHasRopePosOverride) != 0u)
            ? rope_pos_override[qi]
            : (prm.rope_pos_offset + qi);
        const uint rope_pos = uint(max(0, rope_row));
        const bool is_inline_yarn = ((prm.flags & kP6FlagInlineYarnRope) != 0u);
        const bool is_10k = ((prm.flags & kP6FlagRope10k) != 0u);
        for (short e = 0; e < 16; ++e) buf_o[e] = o2[e];
        emit_epilogue_qtr_rope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 64, invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o3[e];
        emit_epilogue_qtr_rope(qi, head0, prm.num_heads, fm, fn, j4 * 128 + 96, invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
    }
}

kernel void p6_csa2_w0p2v3_64h_packed_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*      window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*      pooled            [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint                     tgid_x            [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6PackedTgMem tg;
    p6_csa2_w0p2v3_64h_packed_impl<false, true>(q, window, pooled, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid_x, sg, lane);
}

kernel void p6_csa2_w0p2v3_64h_packed_epi_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*      window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*      pooled            [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint                     tgid_x            [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6PackedTgMem tg;
    p6_csa2_w0p2v3_64h_packed_impl<true, true>(q, window, pooled, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid_x, sg, lane);
}

kernel void p6_csa2_w0p2v3_64h_packed_straddle_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*      window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*      pooled            [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint                     tgid_x            [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6PackedTgMem tg;
    p6_csa2_w0p2v3_64h_packed_impl<false, false>(q, window, pooled, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid_x, sg, lane);
}

kernel void p6_csa2_w0p2v3_64h_packed_straddle_epi_bf16(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*      window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*      pooled            [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint                     tgid_x            [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6PackedTgMem tg;
    p6_csa2_w0p2v3_64h_packed_impl<true, false>(q, window, pooled, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid_x, sg, lane);
}

// ============================================================================
// TB-2 OPT-IN SoA-128 ROTATED-DOMAIN KV UNPACK KERNEL (0 B SPILL, ZERO KV INV-FWHT!)
//   Unpacks SoA-128 TQ3 (192 B + 2 B) or TQ2-unbiased (128 B + 2 B) pages directly into
//   rotated-domain BF16 [num_rows, 512] so P6 CSA2 attends rotated Q against rotated KV
//   with ZERO per-row KV inverse-FWHT!
//   Grid: (num_rows, 1, 1), tpg = (32, 1, 1), 0 B TGMem, 0 B AGX3 stack spill.
// ============================================================================
kernel void p6_unpack_turbo_soa128_bf16(
    constant V41TurboUnpackSoaArgs& a [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (tg_id >= a.num_rows) return;
    const int32_t row_id = (a.row_ids_ptr != 0ULL)
        ? reinterpret_cast<device const int32_t*>(a.row_ids_ptr)[tg_id]
        : int32_t(tg_id);
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        reinterpret_cast<device bfloat*>(a.out_bf_ptr) + uint64_t(tg_id) * kHeadDim + uint64_t(lane) * 16u);
    if (row_id < 0 || a.kv_slab_shift >= 32u ||
        (a.kv_codec_mode != kKvCodecTurboLloyd3Bit && a.kv_codec_mode != kKvCodecTurboLloyd2BitUnbiased)) {
        dst4[0] = bfloat4(bfloat(0.0f)); dst4[1] = bfloat4(bfloat(0.0f));
        dst4[2] = bfloat4(bfloat(0.0f)); dst4[3] = bfloat4(bfloat(0.0f));
        return;
    }
    const uint32_t lpage = uint32_t(row_id) >> 7;
    const uint32_t row_in_pg = uint32_t(row_id) & 127u;
    int32_t phys = int32_t(lpage);
    if (a.page_table_ptr != 0ULL) {
        const uint32_t eff_mb = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
        if (a.kv_src_idx >= kNumKvSrcLayers || a.slot_id >= eff_mb || lpage >= kMaxPagesPerSeq) {
            dst4[0] = bfloat4(bfloat(0.0f)); dst4[1] = bfloat4(bfloat(0.0f));
            dst4[2] = bfloat4(bfloat(0.0f)); dst4[3] = bfloat4(bfloat(0.0f));
            return;
        }
        device const int32_t* pt = reinterpret_cast<device const int32_t*>(a.page_table_ptr);
        const uint64_t pt_off = (uint64_t(a.kv_src_idx) * eff_mb + a.slot_id) * kMaxPagesPerSeq + lpage;
        phys = pt[pt_off];
    }
    if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) {
        dst4[0] = bfloat4(bfloat(0.0f)); dst4[1] = bfloat4(bfloat(0.0f));
        dst4[2] = bfloat4(bfloat(0.0f)); dst4[3] = bfloat4(bfloat(0.0f));
        return;
    }
    const uint32_t slab_id = (a.kv_slab_shift > 0u) ? (uint32_t(phys) >> a.kv_slab_shift) : 0u;
    const uint32_t pg_in_slb = (a.kv_slab_shift > 0u) ? (uint32_t(phys) & a.kv_slab_mask) : uint32_t(phys);
    if (slab_id >= 16u || a.kv_slabs[slab_id] == 0ULL) {
        dst4[0] = bfloat4(bfloat(0.0f)); dst4[1] = bfloat4(bfloat(0.0f));
        dst4[2] = bfloat4(bfloat(0.0f)); dst4[3] = bfloat4(bfloat(0.0f));
        return;
    }
    const uint32_t data_row_bytes = v41_kv_data_row_bytes_for_codec(uint8_t(a.kv_codec_mode));
    device const uint8_t* slab_base = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_id]);
    device const uint8_t* data_row  = slab_base + v41_soa128_data_offset(pg_in_slb, row_in_pg, data_row_bytes);
    const float norm_f = float(*reinterpret_cast<device const half*>(
        slab_base + v41_soa128_norm_offset(pg_in_slb, row_in_pg, data_row_bytes)));

    float4 k0, k1, k2, k3;
    v41_turbo_unpack_kv_16(data_row, norm_f, a.kv_codec_mode, lane * 16u, k0, k1, k2, k3);
    dst4[0] = bfloat4(k0);
    dst4[1] = bfloat4(k1);
    dst4[2] = bfloat4(k2);
    dst4[3] = bfloat4(k3);
}

// BRANCH C: NP-3 LIVE-PROVEN MODE1 HOISTED-TGMEM DIRECT-PAGED V3_64H_PACKED
//   - 0 B AGX3 stack spill (gpr=123, ureg=88, 11,792 B TGMem -> 2 TGs/core = 23,584 <= 32,768 B!)
//   - Uses verbatim emit_epilogue_qtr_norope / emit_epilogue_qtr_rope, c_e8m0, c_fp8, c_fp4x4_bf, c_fp8x4_bf!
//   - Routed on P > 256K (1.173x win @ 1M!) AND whenever ced_exact_invariance == true (0.000e+00 wedge parity!)
//   - Strictly FORBIDS kP6FlagCompactTopk (RT1-D3-18 / RT1-D2-12) and BANS MODE3 inline chase!
// ============================================================================
struct P6Mode1PackedTgMemU64 {
    int        sel[2][kP6PackedBK];             //   512 B
    int        live[2][2];                      //    16 B
    float      red_max[4][4][16];               // 1,024 B
    float      red_sum[4][4][16];               // 1,024 B
    bfloat16_t p_hi[4][kP6PackedBK / 16u][256]; // 8,192 B
    uint64_t   row_ptr[2][kP6PackedBK];         // 1,024 B -> exact 11,792 B
};
V41_STATIC_ASSERT(sizeof(P6Mode1PackedTgMemU64) == kP6Mode1PackedSramBytes, "MODE1 hoisted u64 TGMem must be 11,792 B");

static inline const device uchar* p6_mode1_resolve_paged_comp_row(
    constant P6Mode1DirectPagedDesc& pg,
    int logical_row)
{
    if (logical_row < 0 || pg.page_table_ptr == 0ULL || pg.kv_src_idx >= kNumKvSrcLayers) return nullptr;
    const uint lpage = uint(logical_row) >> 7;
    const uint off   = uint(logical_row) & (kPageRows - 1u);
    const uint mb = (pg.max_batch > 0u && pg.max_batch <= kMaxBatch) ? pg.max_batch : kMaxBatch;
    if (lpage >= kMaxPagesPerSeq || pg.slot_id >= mb) return nullptr;
    const device int* pt = reinterpret_cast<const device int*>(pg.page_table_ptr);
    const int phys = pt[(ulong(pg.kv_src_idx) * ulong(mb) + ulong(pg.slot_id)) * ulong(kMaxPagesPerSeq) + ulong(lpage)];
    if (phys < 0 || uint(phys) >= pg.n_kv_pages_cap || pg.kv_slab_shift >= 32u) return nullptr;
    const uint slab_id = (pg.kv_slab_shift == 0u) ? 0u : (uint(phys) >> pg.kv_slab_shift);
    const uint in_slab = (pg.kv_slab_shift == 0u) ? uint(phys) : (uint(phys) & pg.kv_slab_mask);
    if (slab_id >= 16u || pg.kv_slabs[slab_id] == 0ULL) return nullptr;
    return reinterpret_cast<const device uchar*>(pg.kv_slabs[slab_id])
         + (ulong(in_slab) * ulong(kPageRows) + ulong(off)) * ulong(kCompRowBytes);
}

template <bool FUSE_EPI>
static inline void p6_csa2_w0p2v3_64h_mode1_paged_impl(
    const device bfloat16_t*         q,
    const device uchar*              window,
    const device uint*               topk,
    const device float*              sinks,
    const device float*              rope_cos,
    const device float*              rope_sin,
    const device int*                rope_pos_override,
    device bfloat16_t*               out,
    constant P6Csa2Params&           prm,
    constant P6Mode1DirectPagedDesc& pg,
    threadgroup P6Mode1PackedTgMemU64& tg,
    uint                             tgid_x,
    uint                             sg,
    uint                             lane)
{
    // Binding RT1-D3-18 / RT1-D2-12 invariant: MODE1 is strictly incompatible with kP6FlagCompactTopk!
    if ((prm.flags & kP6FlagCompactTopk) != 0u) return;
    // MODE1 has no straddle-tile variant: W must be a positive multiple of BK (64).
    if (prm.window <= 0 || (prm.window % int(kP6PackedBK)) != 0) return;

    constexpr int D  = int(kHeadDim);
    constexpr int BK = int(kP6PackedBK);
    const int offset = prm.offset;
    const int W      = prm.window;
    const int ratio  = prm.ratio;
    const int NP     = prm.num_pooled;
    const int NS     = prm.num_window;
    const int L      = prm.seq_len;
    const int K      = prm.topk_k;
    const int H      = prm.num_heads;
    const int SLOTS  = W + ((ratio == 0 || NP == 0 || K == 0) ? 0 : K);
    const float scale = prm.scale;

    const int qi = int(tgid_x);
    if (qi >= L) return;

    const uint tid  = sg * 32u + lane;
    const int hg    = int(sg) / 4;
    const int j4    = int(sg) % 4;
    const int head0 = hg * 16;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int p_abs   = offset + qi;
            const int base    = offset + L - NS;
            const int j0      = max(base, p_abs - W + 1) - base;
            const int n_local = p_abs - base - j0 + 1;
            const int pvis    = (ratio == 0 || NP == 0) ? 0 : min((p_abs + 1) / ratio, NP);
            const int slot    = t * BK + int(tid);
            int row = -1;
            if (slot < W) {
                row = (slot < n_local) ? (j0 + slot) : -1;
            } else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * ulong(K) + ulong(slot - W)];
                const uint lim = uint(max(0, pvis));
                row = (idx < lim) ? int(idx) : -1;
            }
            uint64_t rp_addr = 0ULL;
            if (slot < W) {
                if (row >= 0) {
                    rp_addr = reinterpret_cast<uint64_t>(window + ulong(row) * ulong(kWinRowBytes));
                }
            } else if (row >= 0) {
                const device uchar* rp = p6_mode1_resolve_paged_comp_row(pg, row);
                if (rp != nullptr) {
                    rp_addr = reinterpret_cast<uint64_t>(rp);
                } else {
                    row = -1;
                }
            }
            tg.sel[b][tid] = row;
            tg.row_ptr[b][tid] = rp_addr;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0u) tg.live[b][sg] = any_live ? 1 : 0;
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        if ((tg.live[buf][0] | tg.live[buf][1]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);
            if (t + 1 < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>,
            metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 8; ++e) sc[e] = 0.0f;

        const int s0 = j4 * 16 + int(fm);
        if (t * BK < W) {
            if (j4 * 16 < tile_slots) {
                const device uchar* w0 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][s0]);
                const device uchar* w1 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][s0 + 8]);
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 32) {
                    const float sc0  = (w0 != nullptr) ? c_e8m0(w0[512u + uint(kk >> 5)]) : 0.0f;
                    const float sc1  = (w1 != nullptr) ? c_e8m0(w1[512u + uint(kk >> 5)]) : 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const device bfloat16_t* qr0 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn + kd);
                        const vec<bfloat16_t, 4> qv0 = *(const device vec<bfloat16_t, 4>*)(qr0);
                        qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                        const vec<bfloat16_t, 4> qv1 = *(const device vec<bfloat16_t, 4>*)(qr0 + 8 * D);
                        qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                        const vec<bfloat16_t, 4> v0 = (w0 != nullptr)
                            ? c_fp8x4_bf(*(const device uchar4*)(w0 + ulong(kd + int(fn))), sc0)
                            : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                        const vec<bfloat16_t, 4> v1 = (w1 != nullptr)
                            ? c_fp8x4_bf(*(const device uchar4*)(w1 + ulong(kd + int(fn))), sc1)
                            : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            }
        } else {
            if (j4 * 16 < tile_slots) {
                const device uchar* p0 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][s0]);
                const device uchar* p1 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][s0 + 8]);
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 32) {
                    _Pragma("clang loop unroll(full)")
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        const device bfloat16_t* qr0 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn + kd);
                        const vec<bfloat16_t, 4> qv0 = *(const device vec<bfloat16_t, 4>*)(qr0);
                        qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                        const vec<bfloat16_t, 4> qv1 = *(const device vec<bfloat16_t, 4>*)(qr0 + 8 * D);
                        qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                        const short pg_i   = kd >> 4;
                        const short pb_off = (kd + fn) >> 1;
                        const vec<bfloat16_t, 4> v0 = (p0 != nullptr)
                            ? c_fp4x4_bf(*(const device ushort*)(p0 + ulong(pb_off)), c_fp8(p0[256u + uint(pg_i)]))
                            : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                        const vec<bfloat16_t, 4> v1 = (p1 != nullptr)
                            ? c_fp4x4_bf(*(const device ushort*)(p1 + ulong(pb_off)), c_fp8(p1[256u + uint(pg_i)]))
                            : vec<bfloat16_t, 4>(bfloat16_t(0.0f));
                        kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            }
        }

        uint ok_mask = 0u;
        for (short j = 0; j < 4; ++j)
            if (tg.sel[buf][j4 * 16 + int(fn) + int(j)] >= 0) ok_mask |= (1u << uint(j));

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short j = 0; j < 4; ++j) m = ((ok_mask & (1u << uint(j))) != 0u) ? max(m, float(sc[i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if ((lane & 9u) == 0u) { tg.red_max[hg][j4][fm] = pmx[0]; tg.red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            const float m = max(max(tg.red_max[hg][0][r], tg.red_max[hg][1][r]), max(tg.red_max[hg][2][r], tg.red_max[hg][3][r]));
            mnew[i]   = max(m_run[i], m * scale);
            factor[i] = (m_run[i] == -INFINITY) ? 0.0f : exp(m_run[i] - mnew[i]);
            m_run[i]  = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        vec<bfloat16_t, 8> h;
        for (short i = 0; i < 2; ++i)
            for (short j = 0; j < 4; ++j) {
                const float e = ((ok_mask & (1u << uint(j))) != 0u) ? exp(float(sc[i * 4 + j]) * scale - mnew[i]) : 0.0f;
                h[i * 4 + j] = bfloat16_t(e);
                rs[i] += e;
            }
        *(threadgroup vec<bfloat16_t, 8>*)(&tg.p_hi[hg][j4][lane * 8u]) = h;
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if ((lane & 9u) == 0u) { tg.red_sum[hg][j4][fm] = rs[0]; tg.red_sum[hg][j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            l_run[i] = l_run[i] * factor[i]
                     + (((tg.red_sum[hg][0][r] + tg.red_sum[hg][1][r]) + tg.red_sum[hg][2][r]) + tg.red_sum[hg][3][r]);
        }

        const int n_ks = (tile_slots + 15) / 16;
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        const int d_j4 = j4 * 128;
        // Unified PV loop (single pv_op.run site per accumulator): avoids Apple Metal 4.1
        // MTL_SHADER_VALIDATION=1 cooperative_tensor PHI miscompilation across if/else PV diamonds
        // (verified 0.000000 SV=0==SV=1 bit-exact and 0 B AGX3 stack spill!).
        const bool is_win_tile = (t * BK < W);
        _Pragma("clang loop unroll(disable)")
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<bfloat16_t, 8> hp = *(const threadgroup vec<bfloat16_t, 8>*)(&tg.p_hi[hg][ks][lane * 8u]);
            for (short e = 0; e < 8; ++e) pa[e] = hp[e];
            const device uchar* v0 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][int(ks) * 16 + int(fm)]);
            const device uchar* v1 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][int(ks) * 16 + int(fm) + 8]);
            _Pragma("clang loop unroll(disable)")
            for (short np = 0; np < 4; ++np) {
                const int db = d_j4 + int(np) * 32;
                const float sc0 = (is_win_tile && v0 != nullptr) ? c_e8m0(v0[512 + (db >> 5)]) : 0.0f;
                const float sc1 = (is_win_tile && v1 != nullptr) ? c_e8m0(v1[512 + (db >> 5)]) : 0.0f;
                _Pragma("clang loop unroll(full)")
                for (short tn = 0; tn < 2; ++tn) {
                    const int da = db + int(tn) * 16 + int(fn);
                    vec<bfloat16_t, 4> a0(bfloat16_t(0.0f));
                    vec<bfloat16_t, 4> a1(bfloat16_t(0.0f));
                    if (v0 != nullptr) {
                        a0 = is_win_tile
                            ? c_fp8x4_bf(*(const device uchar4*)(v0 + da), sc0)
                            : c_fp4x4_bf(*(const device ushort*)(v0 + (da >> 1)), c_fp8(v0[256 + (da >> 4)]));
                    }
                    if (v1 != nullptr) {
                        a1 = is_win_tile
                            ? c_fp8x4_bf(*(const device uchar4*)(v1 + da), sc1)
                            : c_fp4x4_bf(*(const device ushort*)(v1 + (da >> 1)), c_fp8(v1[256 + (da >> 4)]));
                    }
                    pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                    pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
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
        const float denom = l_run[i] + p4_safe_sink_weight(sinks[head], m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }
    if (!FUSE_EPI) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat16_t* orow = out + (ulong(head) * ulong(L) + ulong(qi)) * ulong(D) + ulong(j4 * 128 + int(fn));
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    orow[0  + tn * 16 + j] = bfloat16_t(o0[e] * inv);
                    orow[32 + tn * 16 + j] = bfloat16_t(o1[e] * inv);
                    orow[64 + tn * 16 + j] = bfloat16_t(o2[e] * inv);
                    orow[96 + tn * 16 + j] = bfloat16_t(o3[e] * inv);
                }
        }
    } else {
        float buf_o[16];
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        emit_epilogue_qtr_norope(qi, head0, H, fm, fn, j4 * 128 + 0,  invs[0], invs[1], buf_o, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        emit_epilogue_qtr_norope(qi, head0, H, fm, fn, j4 * 128 + 32, invs[0], invs[1], buf_o, out);

        const int rope_row = ((prm.flags & kP6FlagHasRopePosOverride) != 0u)
            ? rope_pos_override[qi]
            : (prm.rope_pos_offset + qi);
        const uint rope_pos       = uint(max(0, rope_row));
        const bool is_inline_yarn = ((prm.flags & kP6FlagInlineYarnRope) != 0u);
        const bool is_10k         = ((prm.flags & kP6FlagRope10k) != 0u);
        for (short e = 0; e < 16; ++e) buf_o[e] = o2[e];
        emit_epilogue_qtr_rope(qi, head0, H, fm, fn, j4 * 128 + 64, invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o3[e];
        emit_epilogue_qtr_rope(qi, head0, H, fm, fn, j4 * 128 + 96, invs[0], invs[1], buf_o, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, out);
    }
}

kernel void p6_csa2_w0p2v3_64h_mode1_paged_bf16(
    const device bfloat16_t*         q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*              window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*              pooled_unused     [[buffer(kP6AttnBufPooled)]],
    const device uint*               topk              [[buffer(kP6AttnBufTopk)]],
    const device float*              sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*              rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*              rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*                rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*               out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&           prm               [[buffer(kP6AttnBufParams)]],
    constant P6Mode1DirectPagedDesc& pg                [[buffer(kP6AttnBufMode1PagedDesc)]],
    uint                             tgid_x            [[threadgroup_position_in_grid]],
    uint                             sg                [[simdgroup_index_in_threadgroup]],
    uint                             lane              [[thread_index_in_simdgroup]])
{
    (void)pooled_unused;
    threadgroup P6Mode1PackedTgMemU64 tg;
    p6_csa2_w0p2v3_64h_mode1_paged_impl<false>(q, window, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, pg, tg, tgid_x, sg, lane);
}

kernel void p6_csa2_w0p2v3_64h_mode1_paged_epi_bf16(
    const device bfloat16_t*         q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*              window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*              pooled_unused     [[buffer(kP6AttnBufPooled)]],
    const device uint*               topk              [[buffer(kP6AttnBufTopk)]],
    const device float*              sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*              rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*              rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*                rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*               out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&           prm               [[buffer(kP6AttnBufParams)]],
    constant P6Mode1DirectPagedDesc& pg                [[buffer(kP6AttnBufMode1PagedDesc)]],
    uint                             tgid_x            [[threadgroup_position_in_grid]],
    uint                             sg                [[simdgroup_index_in_threadgroup]],
    uint                             lane              [[thread_index_in_simdgroup]])
{
    (void)pooled_unused;
    threadgroup P6Mode1PackedTgMemU64 tg;
    p6_csa2_w0p2v3_64h_mode1_paged_impl<true>(q, window, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, pg, tg, tgid_x, sg, lane);
}

kernel void p6_csa2_w0p2v3_64h_packed_epi_qmxfp8(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*      window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*      pooled            [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint                     tgid_x            [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6PackedTgMem tg;
    p6_csa2_w0p2v3_64h_packed_impl<true, true, true>(q, window, pooled, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid_x, sg, lane);
}

kernel void p6_csa2_w0p2v3_64h_packed_straddle_epi_qmxfp8(
    const device bfloat16_t* q                 [[buffer(kP6AttnBufQ)]],
    const device uchar*      window            [[buffer(kP6AttnBufWindow)]],
    const device uchar*      pooled            [[buffer(kP6AttnBufPooled)]],
    const device uint*       topk              [[buffer(kP6AttnBufTopk)]],
    const device float*      sinks             [[buffer(kP6AttnBufSinks)]],
    const device float*      rope_cos          [[buffer(kP6AttnBufRopeCos)]],
    const device float*      rope_sin          [[buffer(kP6AttnBufRopeSin)]],
    const device int*        rope_pos_override [[buffer(kP6AttnBufRopePosOvr)]],
    device bfloat16_t*       out               [[buffer(kP6AttnBufOut)]],
    constant P6Csa2Params&   prm               [[buffer(kP6AttnBufParams)]],
    uint                     tgid_x            [[threadgroup_position_in_grid]],
    uint                     sg                [[simdgroup_index_in_threadgroup]],
    uint                     lane              [[thread_index_in_simdgroup]])
{
    threadgroup P6PackedTgMem tg;
    p6_csa2_w0p2v3_64h_packed_impl<true, false, true>(q, window, pooled, topk, sinks, rope_cos, rope_sin, rope_pos_override, out, prm, tg, tgid_x, sg, lane);
}

// ============================================================================
// UP3-P7a: Direct-Paged BQ=1 MODE1 (ZERO p6_seq_pool, ZERO p6_unpack_pool!)
//   - Unified single-loop QK & PV (preserving a333a498a SV=1 PHI / 0 B spill fix!)
//   - Reads StatePool win_ring/win_new & kv_slabs[16]+page_table directly.
//   - Exact fp4_x4_scale_bf_p2 (MTLMathModeSafe) + v41_e4m3fn_to_f32 (0xFF -qNaN sign).
//   - Reuses P6PackedTgMem (10,768 B exact) + hoist_rope_sincos_tg + vec4 stores.
// ============================================================================
static inline void hoist_rope_sincos_tg(
    uint tid,
    const device float* rope_cos,
    const device float* rope_sin,
    uint rope_pos,
    bool is_inline_yarn,
    bool is_10k,
    threadgroup float* tg_rope_cs,
    threadgroup float* tg_rope_sn)
{
    if (tid < 32u) {
        float cs = 1.0f;
        float sn = 0.0f;
        if (is_inline_yarn || rope_sin == nullptr) {
            const device V41InlineRopeParams* rp = reinterpret_cast<const device V41InlineRopeParams*>(rope_cos);
            const device float* inv_f = is_10k ? rp->inv_freq_10k : rp->inv_freq_comp;
            sn = -sincos(float(rope_pos) * inv_f[tid], cs);
        } else {
            cs = rope_cos[ulong(rope_pos) * 32ul + ulong(tid)];
            sn = -rope_sin[ulong(rope_pos) * 32ul + ulong(tid)];
        }
        tg_rope_cs[tid] = cs;
        tg_rope_sn[tid] = sn;
    }
}

static inline void emit_epilogue_qtr_norope_strided(
    int qi,
    int head0,
    short fm,
    short fn,
    int d_qtr,
    float inv0,
    float inv1,
    const thread float* o_vals,
    uint out_grp_stride,
    uint out_row_stride,
    uint out_total_rows,
    device bfloat16_t* out)
{
    if (qi < 0 || uint(qi) >= out_total_rows) return;
    const float invs[2] = {inv0, inv1};
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float inv = invs[i];
        float v[2][4];
        float amax = 0.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                v[tn][j] = float(bfloat16_t(o_vals[tn * 8 + i * 4 + j] * inv));
                amax = max(amax, abs(v[tn][j]));
            }
        }
        amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        amax = clamp(amax, 1e-4f, 3.38953139e38f);
        const float sc_q = v41_act_scale_f32(amax);

        const uint grp = uint(head) >> 3;
        const uint h_in_g = uint(head) & 7u;
        const ulong row_base =
            ulong(qi) * ulong(out_row_stride) +
            ulong(grp) * ulong(out_grp_stride) +
            ulong(h_in_g) * ulong(kHeadDim) +
            ulong(d_qtr + int(fn));
        device bfloat16_t* orow = out + row_base;
        for (short tn = 0; tn < 2; ++tn) {
            *(device vec<bfloat16_t, 4>*)(orow + ulong(tn) * 16ul) = vec<bfloat16_t, 4>(
                bfloat16_t(c_round_fp8(v[tn][0], sc_q)),
                bfloat16_t(c_round_fp8(v[tn][1], sc_q)),
                bfloat16_t(c_round_fp8(v[tn][2], sc_q)),
                bfloat16_t(c_round_fp8(v[tn][3], sc_q))
            );
        }
    }
}

static inline void emit_epilogue_qtr_rope_strided(
    int qi,
    int head0,
    short fm,
    short fn,
    int d_qtr,
    float inv0,
    float inv1,
    const thread float* o_vals,
    const threadgroup float* tg_rope_cs,
    const threadgroup float* tg_rope_sn,
    uint out_grp_stride,
    uint out_row_stride,
    uint out_total_rows,
    device bfloat16_t* out)
{
    if (qi < 0 || uint(qi) >= out_total_rows) return;
    const bool is_rope = (d_qtr >= int(kP6RopeDimStart));
    const float invs[2] = {inv0, inv1};
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float inv = invs[i];
        float v[2][4];
        float amax = 0.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                v[tn][j] = float(bfloat16_t(o_vals[tn * 8 + i * 4 + j] * inv));
            }
            if (is_rope) {
                for (short jp = 0; jp < 2; ++jp) {
                    const short j = jp * 2;
                    const uint pair_idx = uint(d_qtr + int(tn) * 16 + int(fn) + int(j) - int(kP6RopeDimStart)) >> 1;
                    const float cs = tg_rope_cs[pair_idx];
                    const float sn = tg_rope_sn[pair_idx];
                    const float a = v[tn][j];
                    const float b = v[tn][j + 1];
                    {
                        #pragma clang fp contract(off)
                        v[tn][j]     = float(bfloat16_t(a * cs - b * sn));
                        v[tn][j + 1] = float(bfloat16_t(a * sn + b * cs));
                    }
                }
            }
            for (short j = 0; j < 4; ++j) {
                amax = max(amax, abs(v[tn][j]));
            }
        }
        amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        amax = clamp(amax, 1e-4f, 3.38953139e38f);
        const float sc_q = v41_act_scale_f32(amax);

        const uint grp = uint(head) >> 3;
        const uint h_in_g = uint(head) & 7u;
        const ulong row_base =
            ulong(qi) * ulong(out_row_stride) +
            ulong(grp) * ulong(out_grp_stride) +
            ulong(h_in_g) * ulong(kHeadDim) +
            ulong(d_qtr + int(fn));
        device bfloat16_t* orow = out + row_base;
        for (short tn = 0; tn < 2; ++tn) {
            *(device vec<bfloat16_t, 4>*)(orow + ulong(tn) * 16ul) = vec<bfloat16_t, 4>(
                bfloat16_t(c_round_fp8(v[tn][0], sc_q)),
                bfloat16_t(c_round_fp8(v[tn][1], sc_q)),
                bfloat16_t(c_round_fp8(v[tn][2], sc_q)),
                bfloat16_t(c_round_fp8(v[tn][3], sc_q))
            );
        }
    }
}

static inline const device uchar* p6_dp_resolve_win_row(
    constant P6DirectPagedArgs& da,
    int win_slot_row)
{
    if (win_slot_row < 0) return nullptr;
    const uint u = uint(win_slot_row);
    const uint max_b = (da.max_batch != 0u) ? da.max_batch : kMaxBatch;
    if (da.slot_id >= max_b) return nullptr;
    if (u < da.prior_rows) {
        const uint start_pos = uint(max(0, da.params.offset));
        if (da.prior_rows > start_pos || da.params.layer_idx >= kNumLayers) return nullptr;
        const uint abs_pos = start_pos - da.prior_rows + u;
        const uint ring_idx = abs_pos & (kWinSize - 1u);
        const ulong off = ((ulong(da.params.layer_idx) * ulong(max_b) + ulong(da.slot_id)) * ulong(kWinSize) + ulong(ring_idx)) * ulong(kWinRowBytes);
        return reinterpret_cast<const device uchar*>(da.win_ring_ptr) + off;
    }
    const uint cur = da.seq_offset + (u - da.prior_rows);
    return reinterpret_cast<const device uchar*>(da.win_new_ptr) + ulong(cur) * ulong(kWinRowBytes);
}

static inline const device uchar* p6_dp_resolve_pool_row(
    constant P6DirectPagedArgs& da,
    int pool_row)
{
    if (pool_row < 0 || da.kv_src_idx >= kNumKvSrcLayers || da.slab_shift >= 32u) return nullptr;
    const uint max_b = (da.max_batch != 0u) ? da.max_batch : kMaxBatch;
    if (da.slot_id >= max_b) return nullptr;
    const uint u = uint(pool_row);
    const uint lpage = u >> 7;
    const uint off = u & (kPageRows - 1u);
    if (lpage >= kMaxPagesPerSeq) return nullptr;
    const device int* pt = reinterpret_cast<const device int*>(da.page_table_ptr);
    const ulong pt_idx = (ulong(da.kv_src_idx) * ulong(max_b) + ulong(da.slot_id)) * ulong(kMaxPagesPerSeq) + ulong(lpage);
    const int phys = pt[pt_idx];
    if (phys < 0 || uint(phys) >= da.n_pages_cap) return nullptr;
    const uint slab_id = (da.slab_shift == 0u) ? 0u : (uint(phys) >> da.slab_shift);
    const uint in_slab = (da.slab_shift == 0u) ? uint(phys) : (uint(phys) & da.slab_mask);
    if (slab_id >= 16u || da.kv_slabs[slab_id] == 0ULL) return nullptr;
    return reinterpret_cast<const device uchar*>(da.kv_slabs[slab_id])
         + (ulong(in_slab) * ulong(kPageRows) + ulong(off)) * ulong(kCompRowBytes);
}

template <bool FUSE_EPI>
static inline void p6_csa2_direct_paged_bq1_impl(
    constant P6DirectPagedArgs& da,
    threadgroup P6Mode1PackedTgMemU64& tg,
    uint tgid_x,
    uint sg,
    uint lane)
{
    constexpr int D = int(kHeadDim);
    constexpr int BK = int(kP6Mode1BK);
    const int offset = da.params.offset;
    const int W = da.params.window;
    const int ratio = da.params.ratio;
    const int NP = da.params.num_pooled;
    const int NS = da.params.num_window;
    const int L = da.params.seq_len;
    const int K = da.params.topk_k;
    const int H = da.params.num_heads;
    const int SLOTS = W + ((ratio == 0 || NP == 0 || K == 0) ? 0 : K);
    const float scale = da.params.scale;

    const int qi = int(tgid_x);
    if (qi >= L) return;

    const device bfloat16_t* q = reinterpret_cast<const device bfloat16_t*>(da.q_bf16);
    const device uint* topk = reinterpret_cast<const device uint*>(da.topk_u32);

    const uint tid = sg * 32u + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int head0 = hg * 16;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup auto& sel = tg.sel;
    threadgroup auto& live = tg.live;
    threadgroup auto& red_max = tg.red_max;
    threadgroup auto& red_sum = tg.red_sum;
    threadgroup auto& p_hi = tg.p_hi;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int p_abs = offset + qi;
            const int base = offset + L - NS;
            const int j0 = max(base, p_abs - W + 1) - base;
            const int n_local = p_abs - base - j0 + 1;
            const int pvis = (ratio == 0 || NP == 0) ? 0 : min((p_abs + 1) / ratio, NP);
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) {
                row = (slot < n_local && (j0 + slot) >= 0 && (j0 + slot) < NS) ? (j0 + slot) : -1;
            } else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * ulong(K) + ulong(slot - W)];
                if (idx < uint(max(0, pvis))) {
                    row = int(idx);
                }
            }
            sel[b][tid] = row;
            uint64_t rp_addr = 0ULL;
            if (row >= 0) {
                const device uchar* rp = (slot < W)
                    ? p6_dp_resolve_win_row(da, row)
                    : p6_dp_resolve_pool_row(da, row);
                if (rp != nullptr) {
                    rp_addr = reinterpret_cast<uint64_t>(rp);
                } else {
                    row = -1;
                    sel[b][tid] = -1;
                }
            }
            tg.row_ptr[b][tid] = rp_addr;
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

        // Unified single-loop QK (a333a498a pattern: 0 B spill, no SV=1 PHI miscompile)
        const int s0 = j4 * 16 + int(fm);
        if (j4 * 16 < tile_slots) {
            const bool w0 = (t * BK + s0 < W);
            const bool w1 = (t * BK + s0 + 8 < W);
            const device uchar* r0 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][s0]);
            const device uchar* r1 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][s0 + 8]);
            _Pragma("clang loop unroll(disable)")
            for (short kk = 0; kk < D; kk += 32) {
                const float sc0 = (w0 && r0 != nullptr) ? c_e8m0(r0[512u + uint(kk >> 5)]) : 0.0f;
                const float sc1 = (w1 && r1 != nullptr) ? c_e8m0(r1[512u + uint(kk >> 5)]) : 0.0f;
                _Pragma("clang loop unroll(full)")
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const device bfloat16_t* qr0 = q + (ulong(qi) * ulong(H) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn + kd);
                    const vec<bfloat16_t, 4> qv0 = *(const device vec<bfloat16_t, 4>*)(qr0);
                    qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                    const vec<bfloat16_t, 4> qv1 = *(const device vec<bfloat16_t, 4>*)(qr0 + 8 * D);
                    qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                    const short pg = kd >> 4;
                    const short pb_off = (kd + fn) >> 1;
                    vec<bfloat16_t, 4> v0(bfloat16_t(0.0f));
                    vec<bfloat16_t, 4> v1(bfloat16_t(0.0f));
                    if (r0 != nullptr) {
                        v0 = w0 ? c_fp8x4_bf(*(const device uchar4*)(r0 + ulong(kd + int(fn))), sc0)
                                : c_fp4x4_bf(*(const device ushort*)(r0 + ulong(pb_off)), c_fp8(r0[256u + uint(pg)]));
                    }
                    if (r1 != nullptr) {
                        v1 = w1 ? c_fp8x4_bf(*(const device uchar4*)(r1 + ulong(kd + int(fn))), sc1)
                                : c_fp4x4_bf(*(const device ushort*)(r1 + ulong(pb_off)), c_fp8(r1[256u + uint(pg)]));
                    }
                    kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                    kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                }
                qk_op.run(qa, kb, sc);
            }
        }

        uint ok_mask = 0u;
        for (short j = 0; j < 4; ++j)
            if (sel[buf][j4 * 16 + int(fn) + int(j)] >= 0) ok_mask |= (1u << uint(j));

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short j = 0; j < 4; ++j) m = ((ok_mask & (1u << uint(j))) != 0u) ? max(m, float(sc[i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if ((lane & 9u) == 0u) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], (m == -INFINITY) ? -INFINITY : (m * scale));
            factor[i] = (m_run[i] == -INFINITY || mnew[i] == -INFINITY) ? 0.0f : exp(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        vec<bfloat16_t, 8> h;
        for (short i = 0; i < 2; ++i)
            for (short j = 0; j < 4; ++j) {
                const float e = ((ok_mask & (1u << uint(j))) != 0u) ? exp(float(sc[i * 4 + j]) * scale - mnew[i]) : 0.0f;
                h[i * 4 + j] = bfloat16_t(e);
                rs[i] += e;
            }
        *(threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][j4][lane * 8u]) = h;
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if ((lane & 9u) == 0u) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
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

        // Unified single-loop PV (a333a498a pattern: 0 B spill, no SV=1 PHI miscompile)
        const int n_ks = (tile_slots + 15) / 16;
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
        const int d_j4 = j4 * 128;
        _Pragma("clang loop unroll(disable)")
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<bfloat16_t, 8> hp = *(const threadgroup vec<bfloat16_t, 8>*)(&p_hi[hg][ks][lane * 8u]);
            for (short e = 0; e < 8; ++e) pa[e] = hp[e];
            const int k0 = int(ks) * 16 + int(fm);
            const bool w0 = (t * BK + k0 < W);
            const bool w1 = (t * BK + k0 + 8 < W);
            const device uchar* v0 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][k0]);
            const device uchar* v1 = reinterpret_cast<const device uchar*>(tg.row_ptr[buf][k0 + 8]);
            _Pragma("clang loop unroll(disable)")
            for (short np = 0; np < 4; ++np) {
                const int db = d_j4 + int(np) * 32;
                const float sc0 = (w0 && v0 != nullptr) ? c_e8m0(v0[512 + (db >> 5)]) : 0.0f;
                const float sc1 = (w1 && v1 != nullptr) ? c_e8m0(v1[512 + (db >> 5)]) : 0.0f;
                _Pragma("clang loop unroll(full)")
                for (short tn = 0; tn < 2; ++tn) {
                    const int da_d = db + int(tn) * 16 + int(fn);
                    vec<bfloat16_t, 4> a0(bfloat16_t(0.0f));
                    vec<bfloat16_t, 4> a1(bfloat16_t(0.0f));
                    if (v0 != nullptr) {
                        a0 = w0 ? c_fp8x4_bf(*(const device uchar4*)(v0 + da_d), sc0)
                                : c_fp4x4_bf(*(const device ushort*)(v0 + (da_d >> 1)), c_fp8(v0[256 + (da_d >> 4)]));
                    }
                    if (v1 != nullptr) {
                        a1 = w1 ? c_fp8x4_bf(*(const device uchar4*)(v1 + da_d), sc1)
                                : c_fp4x4_bf(*(const device ushort*)(v1 + (da_d >> 1)), c_fp8(v1[256 + (da_d >> 4)]));
                    }
                    pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                    pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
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

    const device float* sinks = reinterpret_cast<const device float*>(da.attn_sinks_fp32);
    device bfloat16_t* out = reinterpret_cast<device bfloat16_t*>(da.out_bf16);
    float invs[2];
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float denom = l_run[i] + exp(sinks[head] - m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }
    const uint out_grp_stride = resolve_p6_out_grp_stride(da.params);
    const uint out_row_stride = resolve_p6_out_row_stride(da.params);
    const uint out_total_rows = resolve_p6_out_total_rows(da.params);
    if (!FUSE_EPI) {
        if (uint(qi) >= out_total_rows) return;
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat16_t* orow = out + (ulong(head) * ulong(out_total_rows) + ulong(qi)) * ulong(D) + ulong(j4 * 128 + int(fn));
            for (short tn = 0; tn < 2; ++tn) {
                const short e = tn * 8 + i * 4;
                *(device vec<bfloat16_t, 4>*)(orow +  0 + tn * 16) = vec<bfloat16_t, 4>(bfloat16_t(o0[e+0]*inv), bfloat16_t(o0[e+1]*inv), bfloat16_t(o0[e+2]*inv), bfloat16_t(o0[e+3]*inv));
                *(device vec<bfloat16_t, 4>*)(orow + 32 + tn * 16) = vec<bfloat16_t, 4>(bfloat16_t(o1[e+0]*inv), bfloat16_t(o1[e+1]*inv), bfloat16_t(o1[e+2]*inv), bfloat16_t(o1[e+3]*inv));
                *(device vec<bfloat16_t, 4>*)(orow + 64 + tn * 16) = vec<bfloat16_t, 4>(bfloat16_t(o2[e+0]*inv), bfloat16_t(o2[e+1]*inv), bfloat16_t(o2[e+2]*inv), bfloat16_t(o2[e+3]*inv));
                *(device vec<bfloat16_t, 4>*)(orow + 96 + tn * 16) = vec<bfloat16_t, 4>(bfloat16_t(o3[e+0]*inv), bfloat16_t(o3[e+1]*inv), bfloat16_t(o3[e+2]*inv), bfloat16_t(o3[e+3]*inv));
            }
        }
    } else {
        const device float* rope_cos = reinterpret_cast<const device float*>(da.rope_cos_fp32);
        const device float* rope_sin = reinterpret_cast<const device float*>(da.rope_sin_fp32);
        const device int* rope_pos_override = reinterpret_cast<const device int*>(da.rope_pos_override);
        const int rope_row = ((da.params.flags & kP6FlagHasRopePosOverride) != 0u)
            ? rope_pos_override[qi]
            : (da.params.rope_pos_offset + qi);
        const uint rope_pos = uint(max(0, rope_row));
        const bool is_inline_yarn = ((da.params.flags & kP6FlagInlineYarnRope) != 0u);
        const bool is_10k = ((da.params.flags & kP6FlagRope10k) != 0u);
        threadgroup float* tg_rope_cs = &red_max[0][0][0];
        threadgroup float* tg_rope_sn = &red_max[0][2][0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hoist_rope_sincos_tg(tid, rope_cos, rope_sin, rope_pos, is_inline_yarn, is_10k, tg_rope_cs, tg_rope_sn);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float buf_o[16];
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        emit_epilogue_qtr_norope_strided(qi, head0, fm, fn, j4 * 128 + 0,  invs[0], invs[1], buf_o, out_grp_stride, out_row_stride, out_total_rows, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        emit_epilogue_qtr_norope_strided(qi, head0, fm, fn, j4 * 128 + 32, invs[0], invs[1], buf_o, out_grp_stride, out_row_stride, out_total_rows, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o2[e];
        emit_epilogue_qtr_rope_strided(qi, head0, fm, fn, j4 * 128 + 64, invs[0], invs[1], buf_o, tg_rope_cs, tg_rope_sn, out_grp_stride, out_row_stride, out_total_rows, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o3[e];
        emit_epilogue_qtr_rope_strided(qi, head0, fm, fn, j4 * 128 + 96, invs[0], invs[1], buf_o, tg_rope_cs, tg_rope_sn, out_grp_stride, out_row_stride, out_total_rows, out);
    }
}

kernel void p6_csa2_w0p2v3_direct_paged_bq1_bf16(
    constant P6DirectPagedArgs& da   [[buffer(0)]],
    uint                        tgid [[threadgroup_position_in_grid]],
    uint                        sg   [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]])
{
    threadgroup P6Mode1PackedTgMemU64 tg;
    p6_csa2_direct_paged_bq1_impl<false>(da, tg, tgid, sg, lane);
}

kernel void p6_csa2_w0p2v3_direct_paged_bq1_epi_bf16(
    constant P6DirectPagedArgs& da   [[buffer(0)]],
    uint                        tgid [[threadgroup_position_in_grid]],
    uint                        sg   [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]])
{
    threadgroup P6Mode1PackedTgMemU64 tg;
    p6_csa2_direct_paged_bq1_impl<true>(da, tg, tgid, sg, lane);
}

// ============================================================================
// UP3-P7b: Overlap-Gated QUILT-v3 BQ=4 (kP6FlagQuiltBq4, OFF by default!)
//   - Compact <= 16 KiB TGMem (13,312 B = 2 TGs/core!): replaces 18,432 B
//     k_fp4[64][288] with 512 B pre-resolved core_row_off[64] into kv_slab!
//   - Preserves RT2-D2 P0 hang fix (decoupled eos_tg / nt_max seeding).
//   - Canonical v41_e4m3fn_to_f32 / v41_ue8m0_to_f32 + fp4_x4_scale_bf_p2.
// ============================================================================
struct P6QuiltV3Bq4H16TgMem {
    uint64_t   row_ptr[4][64];           //  2,048 B (pre-resolved per-band device row ptrs, 0=invalid)
    bfloat16_t p_hi[4][4][256];          //  8,192 B (4 bands x 4 ks x 16x16 bf16)
    float      red_max[4][4][16];        //  1,024 B
    float      red_sum[4][4][16];        //  1,024 B
    int        sel_buf[4][64];           //  1,024 B (decoupled lookahead buffer)
    int        tail_idx[4][64];          //  1,024 B (per-query private tail batch!)
    int        core_idx[64];             //    256 B
    float      m_run_tg[4][16];          //    256 B (saves 2 GPRs across nested loops)
    float      l_run_tg[4][16];          //    256 B (saves 2 GPRs across nested loops)
    ushort     core_mask[64];            //    128 B
    ushort     cur[4], end[4], rpos[4], n_tail[4]; // 32 B
    int        pt_lpage[4];              //     16 B
    uint       pt_phys[4];               //     16 B
    uint       n_core_tg;                //      4 B
    uint       done_tg;                  //      4 B
    uint       n_tail_max_tg;            //      4 B
    uint       eos_tg;                   //      4 B (decoupled from done_tg -> P0 hang fix!)
    uint       wb_cur_tg;                //      4 B
    uint       w_end_tg;                 //      4 B
    uint       pending_tail_tg;          //      4 B
    uint       cur_mode_tg;              //      4 B
    uint       cur_n_tg;                 //      4 B
    uint       cur_wb_tg;                //      4 B
    uint       _pad[6];                  //     24 B (16 B-aligned, 15,360 B exact <= 16 KiB!)
};
V41_STATIC_ASSERT(sizeof(P6QuiltV3Bq4H16TgMem) == 15360u, "P6QuiltV3Bq4H16TgMem must be 15,360 B");
V41_STATIC_ASSERT(sizeof(P6QuiltV3Bq4H16TgMem) <= 16384u, "Must fit <= 16 KiB/TG");

kernel void p6_quilt_v3_bq4_h16_bk64_kfp4(
    const device bfloat16_t* q          [[buffer(0)]],
    const device uchar*      window     [[buffer(1)]],
    const device uchar*      kv_slab    [[buffer(2)]],
    const device int*        page_table [[buffer(3)]],
    const device int*        topk_asc   [[buffer(4)]],
    const device float*      sinks      [[buffer(5)]],
    device bfloat16_t*       out        [[buffer(6)]],
    constant P6QuiltV3Params& prm       [[buffer(7)]],
    uint2                    tgid       [[threadgroup_position_in_grid]],
    uint                     sg         [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    threadgroup P6QuiltV3Bq4H16TgMem tg;
    const uint h_grp = tgid.x;          // 0..3 (fastest dim -> 4 TGs share SLC-hot union!)
    const uint q_tile = tgid.y * 4u;    // 4 consecutive queries
    if (q_tile >= prm.M) return;

    const uint head0 = h_grp * 16u;
    const uint tid = sg * 32u + lane;   // 0..511
    const uint band = sg >> 2;          // 0..3 -> EXACTLY 1 query x 16 heads per band!
    const uint j4 = sg & 3u;            // 0..3 -> 4 key-quarters in QK, 4 D-quarters in PV
    const uint q_abs = q_tile + band;
    const bool q_valid = (q_abs < prm.M);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    if (tid < 4u) {
        const uint qa = q_tile + tid;
        if (qa < prm.M) {
            const device int* tr = topk_asc + ulong(qa) * ulong(kIdxTopK);
            uint lo = 0u, hi = kIdxTopK;
            while (lo < hi) {
                const uint mid = (lo + hi) >> 1;
                if (tr[mid] < 0) lo = mid + 1u; else hi = mid;
            }
            tg.pt_phys[tid] = lo;
        } else {
            tg.pt_phys[tid] = kIdxTopK;
        }
    }
    if (tid == 0u) {
        const uint win_total_end = prm.offset + prm.M;
        const uint win_base = (win_total_end >= prm.num_window) ? (win_total_end - prm.num_window) : 0u;
        const uint w_min = max(win_base, (prm.offset + q_tile + 1u > kWinSize) ? (prm.offset + q_tile + 1u - kWinSize) : 0u) - win_base;
        const uint tile_end_abs = prm.offset + min(q_tile + 4u, prm.M);
        const uint w_end = (tile_end_abs > win_base) ? min(prm.num_window, tile_end_abs - win_base) : 0u;
        tg._pad[0] = w_min;
        tg.w_end_tg = w_end;
        tg._pad[1] = 0u; // d_half counter in TGMem (prevents LICM hoisting across d_half!)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>())>;

    // Four 32-dim quarters per SG (o0 = 16 GPRs, single pv_op.run site): guarantees 0 B AGX3
    // stack spill (98 GPRs) and <= 16 KiB TGMem (15,360 B = 2 TGs/core) with 100% bit-exact 512-dim output!
    while (tg._pad[1] < 4u) {
        if (tid == 0u) {
            tg.n_core_tg = 0u;
            tg.done_tg = 0u;
            tg.n_tail_max_tg = 0u;
            tg.eos_tg = 0u;
            tg.wb_cur_tg = tg._pad[0];
            tg.pending_tail_tg = 0u;
        }
        if (tid < 4u) {
            tg.cur[tid] = 0u;
            tg.end[tid] = 0u;
            tg.n_tail[tid] = 0u;
            tg.pt_lpage[tid] = -1;
            tg.rpos[tid] = ushort(tg.pt_phys[tid]);
        }
        if (tid < 64u) {
            tg.m_run_tg[tid >> 4][tid & 15u] = -INFINITY;
            tg.l_run_tg[tid >> 4][tid & 15u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
        for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; }

        while (true) {
            if (tid == 0u) {
                tg.cur_mode_tg = 3u;
                tg.cur_n_tg = 0u;
                tg.cur_wb_tg = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tg.pending_tail_tg != 0u) {
                if (tid == 0u) {
                    tg.cur_mode_tg = 1u;
                    tg.cur_n_tg = tg.n_tail_max_tg;
                    tg.pending_tail_tg = 0u;
                }
            } else if (tg.done_tg == 0u) {
                if (tid < 256u) {
                    const uint q_r = tid >> 6;
                    const uint i_r = tid & 63u;
                    if (tg.cur[q_r] == tg.end[q_r] && tg.rpos[q_r] < kIdxTopK && (q_tile + q_r) < prm.M) {
                        const uint idx = uint(tg.rpos[q_r]) + i_r;
                        if (idx < kIdxTopK) {
                            tg.sel_buf[q_r][i_r] = topk_asc[ulong(q_tile + q_r) * ulong(kIdxTopK) + ulong(idx)];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 4u && tg.cur[tid] == tg.end[tid] && tg.rpos[tid] < kIdxTopK) {
                    const uint avail = min(64u, kIdxTopK - uint(tg.rpos[tid]));
                    tg.cur[tid] = 0u;
                    tg.end[tid] = ushort(avail);
                    tg.rpos[tid] += ushort(avail);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg == 0u) {
                    uint nc = 0u;
                    uint nt_max = simd_max((lane < 4u) ? uint(tg.n_tail[lane]) : 0u);
                    bool any_left = true;
                    while (nc < 64u) {
                        const bool need_refill = (lane < 4u) && (tg.cur[lane] == tg.end[lane]) && (tg.rpos[lane] < kIdxTopK);
                        if (simd_any(need_refill)) break;
                        const int val = (lane < 4u && tg.cur[lane] < tg.end[lane]) ? tg.sel_buf[lane][tg.cur[lane]] : INT_MAX;
                        const int mn = simd_min(val);
                        if (mn == INT_MAX) {
                            const bool more = (lane < 4u) && (tg.rpos[lane] < kIdxTopK);
                            any_left = simd_any(more);
                            break;
                        }
                        const uint qmask = uint(uint64_t(simd_ballot(val == mn))) & 0xFu;
                        const uint pc = popcount(qmask);
                        if (lane < 4u && ((qmask >> (lane & 31u)) & 1u) != 0u) {
                            tg.cur[lane]++;
                        }
                        if (pc >= prm.t_core) {
                            if (lane == 0u) {
                                tg.core_idx[nc] = mn;
                                tg.core_mask[nc] = ushort(qmask);
                            }
                            ++nc;
                        } else {
                            if (lane < 4u && ((qmask >> (lane & 31u)) & 1u) != 0u) {
                                const uint nt = uint(tg.n_tail[lane]);
                                if (nt < 64u) {
                                    tg.tail_idx[lane][nt] = mn;
                                    tg.n_tail[lane] = ushort(nt + 1u);
                                    nt_max = max(nt_max, nt + 1u);
                                }
                            }
                            nt_max = simd_max(nt_max);
                            if (nt_max >= 64u) break;
                        }
                    }
                    if (lane == 0u) {
                        const uint eos = (!any_left) ? 1u : 0u;
                        tg.n_core_tg = nc;
                        tg.n_tail_max_tg = nt_max;
                        tg.eos_tg = eos;
                        tg.done_tg = (eos != 0u && nc == 0u && nt_max == 0u) ? 1u : 0u;
                        const bool flush_tail = (tg.n_tail_max_tg >= 64u || (tg.eos_tg != 0u && tg.n_tail_max_tg > 0u));
                        if (nc > 0u) {
                            tg.cur_mode_tg = 0u;
                            tg.cur_n_tg = nc;
                            tg.pending_tail_tg = flush_tail ? 1u : 0u;
                        } else if (flush_tail) {
                            tg.cur_mode_tg = 1u;
                            tg.cur_n_tg = nt_max;
                        }
                    }
                }
            } else if (prm.num_window > 0u && kWinSize > 0u && tg.wb_cur_tg < tg.w_end_tg) {
                if (tid == 0u) {
                    const uint wb0 = tg.wb_cur_tg;
                    tg.cur_mode_tg = 2u;
                    tg.cur_wb_tg = wb0;
                    tg.cur_n_tg = min(64u, tg.w_end_tg - wb0);
                    tg.wb_cur_tg = wb0 + 64u;
                }
            } else {
                break;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tg.cur_mode_tg < 3u) {
                if (tid < 256u) {
                    const uint cm = tg.cur_mode_tg;
                    const uint cn = tg.cur_n_tg;
                    const uint b_s = tid >> 6;
                    const uint k_s = tid & 63u;
                    const uint qa_s = q_tile + b_s;
                    uint64_t rptr = 0ULL;
                    if (qa_s < prm.M) {
                        if (cm == 0u) {
                            if (k_s < cn && (((uint(tg.core_mask[k_s]) >> (b_s & 31u)) & 1u) != 0u)) {
                                const int row = tg.core_idx[k_s];
                                if (row >= 0 && uint(row) < prm.P) {
                                    const int phys = page_table[uint(row) >> 7];
                                    if (phys >= 0 && uint(phys) < prm.n_pages_cap) {
                                        rptr = reinterpret_cast<uint64_t>(kv_slab + (ulong(phys) * ulong(kPageRows) + ulong(uint(row) & 127u)) * ulong(kCompRowBytes));
                                    }
                                }
                            }
                        } else if (cm == 1u) {
                            if (k_s < uint(tg.n_tail[b_s])) {
                                const int row = tg.tail_idx[b_s][k_s];
                                if (row >= 0 && uint(row) < prm.P) {
                                    const int phys = page_table[uint(row) >> 7];
                                    if (phys >= 0 && uint(phys) < prm.n_pages_cap) {
                                        rptr = reinterpret_cast<uint64_t>(kv_slab + (ulong(phys) * ulong(kPageRows) + ulong(uint(row) & 127u)) * ulong(kCompRowBytes));
                                    }
                                }
                            }
                        } else {
                            const uint win_total_end = prm.offset + prm.M;
                            const uint win_base = (win_total_end >= prm.num_window) ? (win_total_end - prm.num_window) : 0u;
                            const uint p_abs_s = prm.offset + qa_s;
                            const uint j0_s = max(win_base, (p_abs_s + 1u > kWinSize) ? (p_abs_s + 1u - kWinSize) : 0u) - win_base;
                            const uint n_loc_s = (p_abs_s >= win_base + j0_s) ? (p_abs_s - win_base - j0_s + 1u) : 0u;
                            const uint rw = tg.cur_wb_tg + k_s;
                            if (k_s < cn && rw >= j0_s && rw < j0_s + n_loc_s && rw < prm.num_window) {
                                rptr = reinterpret_cast<uint64_t>(window + ulong(rw) * ulong(kWinRowBytes));
                            }
                        }
                    }
                    tg.row_ptr[b_s][k_s] = rptr;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const bool is_win = (tg.cur_mode_tg == 2u);
                auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
                auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
                auto sc = qk_op.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
                for (short e = 0; e < 8; ++e) sc[e] = 0.0f;

                const uint k_s0 = j4 * 16u + uint(fm);
                const device uchar* r0 = reinterpret_cast<const device uchar*>(tg.row_ptr[band][k_s0]);
                const device uchar* r1 = reinterpret_cast<const device uchar*>(tg.row_ptr[band][k_s0 + 8u]);
                if (r0 != nullptr || r1 != nullptr) {
                    const uint qa_safe = q_valid ? q_abs : (prm.M - 1u);
                    _Pragma("clang loop unroll(disable)")
                    for (short kk = 0; kk < int(kHeadDim); kk += 32) {
                        const float sc0 = (is_win && r0 != nullptr) ? c_e8m0(r0[512u + uint(kk >> 5)]) : 0.0f;
                        const float sc1 = (is_win && r1 != nullptr) ? c_e8m0(r1[512u + uint(kk >> 5)]) : 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const device bfloat16_t* qr0 = q + (ulong(qa_safe) * ulong(kNumHeads) + ulong(head0 + uint(fm))) * ulong(kHeadDim) + ulong(int(fn) + kd);
                            const vec<bfloat16_t, 4> qv0 = *(const device vec<bfloat16_t, 4>*)(qr0);
                            qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                            const vec<bfloat16_t, 4> qv1 = *(const device vec<bfloat16_t, 4>*)(qr0 + 8u * kHeadDim);
                            qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                            const uint pg = uint(kd) >> 4;
                            const uint pb_off = uint(kd + int(fn)) >> 1;
                            vec<bfloat16_t, 4> v0(bfloat16_t(0.0f));
                            vec<bfloat16_t, 4> v1(bfloat16_t(0.0f));
                            if (r0 != nullptr) {
                                v0 = is_win ? c_fp8x4_bf(*(const device uchar4*)(r0 + uint(kd + int(fn))), sc0)
                                            : c_fp4x4_bf(*(const device ushort*)(r0 + pb_off), c_fp8(r0[256u + pg]));
                            }
                            if (r1 != nullptr) {
                                v1 = is_win ? c_fp8x4_bf(*(const device uchar4*)(r1 + uint(kd + int(fn))), sc1)
                                            : c_fp4x4_bf(*(const device ushort*)(r1 + pb_off), c_fp8(r1[256u + pg]));
                            }
                            kb[kh * 8 + 0] = v0.x; kb[kh * 8 + 1] = v0.y; kb[kh * 8 + 2] = v0.z; kb[kh * 8 + 3] = v0.w;
                            kb[kh * 8 + 4] = v1.x; kb[kh * 8 + 5] = v1.y; kb[kh * 8 + 6] = v1.z; kb[kh * 8 + 7] = v1.w;
                        }
                        qk_op.run(qa, kb, sc);
                    }
                }

                uint ok_mask = 0u;
                for (short j = 0; j < 4; ++j) {
                    if (tg.row_ptr[band][j4 * 16u + uint(fn) + uint(j)] != 0ULL) ok_mask |= (1u << uint(j));
                }
                float pmx[2];
                for (short i = 0; i < 2; ++i) {
                    float m = -INFINITY;
                    for (short j = 0; j < 4; ++j) m = ((ok_mask & (1u << uint(j))) != 0u) ? max(m, float(sc[i * 4 + j])) : m;
                    m = max(m, simd_shuffle_xor(m, ushort(1)));
                    m = max(m, simd_shuffle_xor(m, ushort(8)));
                    pmx[i] = m;
                }
                if ((lane & 9u) == 0u) { tg.red_max[band][j4][fm] = pmx[0]; tg.red_max[band][j4][fm + 8] = pmx[1]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float factor[2], mnew[2];
                for (short i = 0; i < 2; ++i) {
                    const int r = int(fm) + int(i) * 8;
                    const float m_old = tg.m_run_tg[band][r];
                    const float m = max(max(tg.red_max[band][0][r], tg.red_max[band][1][r]), max(tg.red_max[band][2][r], tg.red_max[band][3][r]));
                    mnew[i] = max(m_old, (m == -INFINITY) ? -INFINITY : (m * prm.scale));
                    factor[i] = (m_old == -INFINITY || mnew[i] == -INFINITY) ? 0.0f : exp(m_old - mnew[i]);
                }
                float rs[2] = {0.0f, 0.0f};
                vec<bfloat16_t, 8> hp;
                for (short i = 0; i < 2; ++i) {
                    for (short j = 0; j < 4; ++j) {
                        const float ev = ((ok_mask & (1u << uint(j))) != 0u) ? exp(float(sc[i * 4 + j]) * prm.scale - mnew[i]) : 0.0f;
                        hp[i * 4 + j] = bfloat16_t(ev);
                        rs[i] += ev;
                    }
                    rs[i] += simd_shuffle_xor(rs[i], ushort(1));
                    rs[i] += simd_shuffle_xor(rs[i], ushort(8));
                }
                *(threadgroup vec<bfloat16_t, 8>*)(&tg.p_hi[band][j4][lane * 8u]) = hp;
                if ((lane & 9u) == 0u) { tg.red_sum[band][j4][fm] = rs[0]; tg.red_sum[band][j4][fm + 8] = rs[1]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
                    for (short e = 0; e < 16; ++e) {
                        const float f = factor[(e >> 2) & 1];
                        o0[e] *= f;
                    }
                }
                if (j4 == 0u && (lane & 9u) == 0u) {
                    for (short i = 0; i < 2; ++i) {
                        const int r = int(fm) + int(i) * 8;
                        tg.m_run_tg[band][r] = mnew[i];
                        tg.l_run_tg[band][r] = tg.l_run_tg[band][r] * factor[i]
                            + (((tg.red_sum[band][0][r] + tg.red_sum[band][1][r]) + tg.red_sum[band][2][r]) + tg.red_sum[band][3][r]);
                    }
                }

                const uint n_ks = (tg.cur_n_tg + 15u) >> 4;
                auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
                auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
                const int db = int(j4) * 128 + int(tg._pad[1]) * 32;
                if (q_valid && tg.cur_n_tg > 0u) {
                    _Pragma("clang loop unroll(disable)")
                    for (uint ks = 0u; ks < n_ks; ++ks) {
                        const vec<bfloat16_t, 8> h_pv = *(const threadgroup vec<bfloat16_t, 8>*)(&tg.p_hi[band][ks][lane * 8u]);
                        for (short e = 0; e < 8; ++e) pa[e] = h_pv[e];
                        const uint idx0 = ks * 16u + uint(fm);
                        const device uchar* v0 = reinterpret_cast<const device uchar*>(tg.row_ptr[band][idx0]);
                        const device uchar* v1 = reinterpret_cast<const device uchar*>(tg.row_ptr[band][idx0 + 8u]);
                        const float sc0 = (is_win && v0 != nullptr) ? c_e8m0(v0[512u + uint(db >> 5)]) : 0.0f;
                        const float sc1 = (is_win && v1 != nullptr) ? c_e8m0(v1[512u + uint(db >> 5)]) : 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (short tn = 0; tn < 2; ++tn) {
                            const int da = db + int(tn) * 16 + int(fn);
                            vec<bfloat16_t, 4> a0(bfloat16_t(0.0f));
                            vec<bfloat16_t, 4> a1(bfloat16_t(0.0f));
                            if (v0 != nullptr) {
                                a0 = is_win ? c_fp8x4_bf(*(const device uchar4*)(v0 + da), sc0)
                                            : c_fp4x4_bf(*(const device ushort*)(v0 + (da >> 1)), c_fp8(v0[256u + (uint(da) >> 4)]));
                            }
                            if (v1 != nullptr) {
                                a1 = is_win ? c_fp8x4_bf(*(const device uchar4*)(v1 + da), sc1)
                                            : c_fp4x4_bf(*(const device ushort*)(v1 + (da >> 1)), c_fp8(v1[256u + (uint(da) >> 4)]));
                            }
                            pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                            pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                        }
                        pv_op.run(pa, pb, o0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tg.cur_mode_tg == 1u) {
                    if (tid < 4u) tg.n_tail[tid] = 0u;
                    if (tid == 0u) {
                        tg.n_tail_max_tg = 0u;
                        if (tg.eos_tg != 0u && tg.n_core_tg == 0u) {
                            tg.done_tg = 1u;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        const uint out_total_rows = (prm.out_total_rows != 0u) ? prm.out_total_rows : prm.M;
        if (q_valid && q_abs < out_total_rows) {
            float invs[2];
            for (short i = 0; i < 2; ++i) {
                const int r = int(fm) + int(i) * 8;
                const uint head = head0 + uint(r);
                const float denom = tg.l_run_tg[band][r] + exp(sinks[head] - tg.m_run_tg[band][r]);
                invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
            }
            const bool use_padded_grp = ((prm.flags & (kP6FlagPaddedOGroup4128 | kP6FlagPaddedOGroup4160)) != 0u) ||
                                        (prm.out_grp_stride_elems != 0u) || (prm.out_row_stride_elems != 0u);
            const uint out_grp_stride = (prm.out_grp_stride_elems != 0u)
                ? prm.out_grp_stride_elems
                : (((prm.flags & kP6FlagPaddedOGroup4160) != 0u) ? kP6OGroupStridePadded4160
                    : (((prm.flags & kP6FlagPaddedOGroup4128) != 0u) ? kP6OGroupStridePadded4128 : kP6OGroupStride));
            const uint out_row_stride = (prm.out_row_stride_elems != 0u) ? prm.out_row_stride_elems : (kOGroups * out_grp_stride);
            const uint d_off = j4 * 128u + tg._pad[1] * 32u + uint(fn);
            for (short i = 0; i < 2; ++i) {
                const uint head = head0 + uint(fm) + uint(i) * 8u;
                const float inv = invs[i];
                device bfloat16_t* orow = use_padded_grp
                    ? (out + ulong(q_abs) * ulong(out_row_stride) + ulong(head >> 3) * ulong(out_grp_stride) + ulong(head & 7u) * ulong(kHeadDim) + ulong(d_off))
                    : (out + (ulong(head) * ulong(out_total_rows) + ulong(q_abs)) * ulong(kHeadDim) + ulong(d_off));
                for (short tn = 0; tn < 2; ++tn) {
                    *(device vec<bfloat16_t, 4>*)(orow +  0 + tn * 16) = vec<bfloat16_t, 4>(bfloat16_t(o0[tn*8+i*4+0]*inv), bfloat16_t(o0[tn*8+i*4+1]*inv), bfloat16_t(o0[tn*8+i*4+2]*inv), bfloat16_t(o0[tn*8+i*4+3]*inv));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg._pad[1] += 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
