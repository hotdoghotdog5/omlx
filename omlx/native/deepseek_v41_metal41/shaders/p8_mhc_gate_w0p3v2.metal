// SPDX-License-Identifier: MIT
// Pillar 8 Pure-GPU Metal 4.1 Shader Suite (Zero SME2p1 / Zero Dual-ANE CB Splits):
//   1. W0-P3v2 Pure-GPU mHC (simdgroup_matrix<float,8,8> K1 <=10.50 KiB SRAM,
//      BD=512 RM=64 @ 2K, BD=256 RM=64 @ 4K, BD=256 RM=32 @ 8K, POST=0 on L0/1/14_attn,
//      NEED_X=0 on 32/80, dead L39 hc_post_ffn skip, exact sign() -0.0f clean,
//      metal::precise::sqrt/exp, #pragma clang fp contract(off), Split-D decode)
//   2. Exact FP32 GPU Gate (0/4096 top-6 mismatch) + <15 us GPU Counting Sort & TileDesc emission
//   3. Native MultiSeqMeta Boundary-Isolated Prefill (NgramHash + image_mask reset + hist carry,
//      per-seq FP32 Compressor ratio=2 odd-token flush, SWA-128 + local_t+128>=seq_len win_ring guard,
//      emit_logit_mask compaction)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "../mhc/mhc_gate_multiseq_dispatch.h"
#include "../moe/moe_c4_b2_pack.h"
#include "../include/v41_ocp_mx_common.h"

using namespace metal;
using namespace mpp::tensor_ops;

#pragma clang fp contract(off)

// ============================================================================
// FUNCTION CONSTANTS FOR ZERO-OVERHEAD PSO SPECIALIZATION
// ============================================================================
constant bool kMhcPost    [[function_constant(0)]];
constant int  kMhcBd      [[function_constant(1)]];
constant int  kMhcRmStep  [[function_constant(2)]];
constant bool kMhcUseFma  [[function_constant(3)]];
constant bool kMhcNeedX   [[function_constant(4)]];
constant bool kMhcDoQuant [[function_constant(5)]];
constant int  kMhcSplits  [[function_constant(6)]];
constant int  kMhcRmDec   [[function_constant(7)]];
constant int  kGateRmDec  [[function_constant(8)]];

// Exact DeepSeek-V4.1 MXFP8 E4M3FN activation rounding helper (activation.py:27 sign(): -0.0f -> +0.0f)
static inline float p8_round_fp8_val_exp(float a, int sc_e, float scale_f) {
    return v41_round_e4m3_act_quant_exp(a, sc_e, scale_f);
}

static inline float p8_fp8_e4m3fn_to_float(uint8_t bits) {
    return v41_e4m3fn_to_f32(bits);
}

static inline uint8_t p8_float_to_fp8_e4m3fn(float a, int sc_e) {
    return v41_f32_to_fp8_e4m3fn(a, sc_e);
}

// ============================================================================
// 1. W0-P3v2 PURE-GPU mHC PREFILL & BATCHED-DECODE K1 (simdgroup_matrix<float,8,8>)
//    TG SRAM = 10.50 KiB exact (POST=1):
//      tg_pre[32][4] (512 B) + tg_post[32][4] (512 B) + tg_comb[32][16] (2048 B)
//      + tg_fn[32][26] (3328 B) + tg_work (4352 B) = 10,752 B = 10.50 KiB!
// ============================================================================
kernel void p8_mhc_k1_sgmm(
    device bfloat*         h_io     [[buffer(0)]],
    const device bfloat*   sub_in   [[buffer(1)]],
    const device float*    post_in  [[buffer(2)]],
    const device float*    comb_in  [[buffer(3)]],
    const device float*    pre_in   [[buffer(4)]],
    const device float*    fn       [[buffer(5)]],
    device bfloat*         pre_out  [[buffer(6)]],
    device float*          partial  [[buffer(7)]],
    constant P8MhcParams&  P        [[buffer(8)]],
    uint2                  tgid     [[threadgroup_position_in_grid]],
    uint                   tid      [[thread_index_in_threadgroup]],
    uint                   sg       [[simdgroup_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]])
{
    constexpr int D = int(kDim); // 5120
    const int M = int(P.m_rows);
    const int BD = kMhcBd;
    const int RM_STEP = kMhcRmStep;
    const int N_TILES = int(P.n_tiles);
    const int tg_m = int(tgid.x);
    const int tg_d = int(tgid.y);
    const int d_base = tg_d * BD;

    threadgroup float tg_pre[32][4];     //   512 B
    threadgroup float tg_post[32][4];    //   512 B
    threadgroup float tg_comb[32][16];   // 2,048 B
    threadgroup float tg_fn[32][26];     // 3,328 B (+2 col pad: bank-conflict free!)
    threadgroup union {
        float hn[32][34];                // 4,352 B (+2 col pad: bank-conflict free!)
        float out[32][26];               // 3,328 B (aliased for coalesced epilogue!)
    } tg_work;                           // Total = 10,752 B = 10.50 KiB!

    const int d4 = int(lane & 7u) * 4;
    const int r4 = int(lane >> 3);       // 0..3
    const int r_sg0 = int(sg) * 8;

    // P.flags & 8u (skip_final_post): hoisted early-exit fast path so the 79/80 hot W0-P3v2 loop
    // has ZERO inner-loop branches and ZERO VGPR/occupancy regression!
    if ((P.flags & 8u) != 0u) {
        for (int rstep = 0; rstep < RM_STEP; rstep += 32) {
            const int r0 = tg_m * RM_STEP + rstep;
            if (r0 >= M) break;
            if (tid < 128u) {
                const int r = int(tid >> 2);
                const int c = int(tid & 3u);
                const int gr = r0 + r;
                tg_pre[r][c] = (gr < M) ? pre_in[gr * 4 + c] : 0.0f;
                if (kMhcPost) {
                    tg_post[r][c] = (gr < M) ? post_in[gr * 4 + c] : 0.0f;
                }
            }
            if (kMhcPost) {
                for (uint i = tid; i < 32u * 16u; i += 128u) {
                    const int r = int(i >> 4);
                    const int c = int(i & 15u);
                    const int gr = r0 + r;
                    tg_comb[r][c] = (gr < M) ? comb_in[gr * 16 + c] : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float p_sq[2] = {0.0f, 0.0f};
            for (int k0 = 0; k0 < BD; k0 += 32) {
                const int d_vec = d_base + k0 + d4;
                #pragma clang loop unroll(full)
                for (int rg = 0; rg < 2; ++rg) {
                    const int r_loc = r_sg0 + rg * 4 + r4;
                    const int gr = r0 + r_loc;
                    if (gr < M) {
                        const size_t h_off = size_t(gr) * 4ul * size_t(D) + size_t(d_vec);
                        vec<bfloat, 4> hv[4];
                        if (kMhcPost) {
                            const float4 res0 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 0ul * size_t(D)));
                            const float4 res1 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 1ul * size_t(D)));
                            const float4 res2 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 2ul * size_t(D)));
                            const float4 res3 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 3ul * size_t(D)));
                            const float4 sv   = float4(*(const device vec<bfloat, 4>*)(sub_in + size_t(gr) * size_t(D) + size_t(d_vec)));
                            #pragma clang loop unroll(full)
                            for (int s = 0; s < 4; ++s) {
                                float4 sm = float4(0.0f);
                                if (kMhcUseFma) {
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
                                hv[s] = vec<bfloat, 4>(float4(tg_post[r_loc][s]) * sv + sm);
                                *(device vec<bfloat, 4>*)(h_io + h_off + size_t(s) * size_t(D)) = hv[s];
                            }
                        } else {
                            #pragma clang loop unroll(full)
                            for (int s = 0; s < 4; ++s) {
                                hv[s] = *(const device vec<bfloat, 4>*)(h_io + h_off + size_t(s) * size_t(D));
                            }
                        }
                        const float4 pf = float4(hv[0]) * tg_pre[r_loc][0] + float4(hv[1]) * tg_pre[r_loc][1]
                                        + float4(hv[2]) * tg_pre[r_loc][2] + float4(hv[3]) * tg_pre[r_loc][3];
                        const vec<bfloat, 4> pb = vec<bfloat, 4>(pf);
                        *(device vec<bfloat, 4>*)(pre_out + size_t(gr) * size_t(D) + size_t(d_vec)) = pb;
                        const float4 pbf = float4(pb);
                        p_sq[rg] += dot(pbf, pbf);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int rg = 0; rg < 2; ++rg) {
                float ps = p_sq[rg];
                ps += simd_shuffle_xor(ps, 1u);
                ps += simd_shuffle_xor(ps, 2u);
                ps += simd_shuffle_xor(ps, 4u);
                if ((lane & 7u) == 0u) {
                    const int gr = r0 + r_sg0 + rg * 4 + r4;
                    if (gr < M) {
                        partial[(size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul + 25ul] = ps;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    for (int rstep = 0; rstep < RM_STEP; rstep += 32) {
        const int r0 = tg_m * RM_STEP + rstep;
        if (r0 >= M) break;

        if (tid < 128u) {
            const int r = int(tid >> 2);
            const int c = int(tid & 3u);
            const int gr = r0 + r;
            tg_pre[r][c] = (gr < M) ? pre_in[gr * 4 + c] : 0.0f;
            if (kMhcPost) {
                tg_post[r][c] = (gr < M) ? post_in[gr * 4 + c] : 0.0f;
            }
        }
        if (kMhcPost) {
            for (uint i = tid; i < 32u * 16u; i += 128u) {
                const int r = int(i >> 4);
                const int c = int(i & 15u);
                const int gr = r0 + r;
                tg_comb[r][c] = (gr < M) ? comb_in[gr * 16 + c] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float h_sq0 = 0.0f, h_sq1 = 0.0f;
        float p_sq0 = 0.0f, p_sq1 = 0.0f;

        for (int k0 = 0; k0 < BD; k0 += 32) {
            const int d_vec = d_base + k0 + d4;
            const int d_fn  = d_base + k0 + int(lane);

            vec<bfloat, 4> hn_v[2][4];
            #pragma clang loop unroll(full)
            for (int rg = 0; rg < 2; ++rg) {
                const int r_loc = r_sg0 + rg * 4 + r4;
                const int gr = r0 + r_loc;
                if (gr < M) {
                    const size_t h_off = size_t(gr) * 4ul * size_t(D) + size_t(d_vec);
                    if (kMhcPost) {
                        const float4 res0 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 0ul * size_t(D)));
                        const float4 res1 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 1ul * size_t(D)));
                        const float4 res2 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 2ul * size_t(D)));
                        const float4 res3 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 3ul * size_t(D)));
                        const float4 sv   = float4(*(const device vec<bfloat, 4>*)(sub_in + size_t(gr) * size_t(D) + size_t(d_vec)));
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 4; ++s) {
                            float4 sm = float4(0.0f);
                            if (kMhcUseFma) {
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
                            const vec<bfloat, 4> bv = vec<bfloat, 4>(float4(tg_post[r_loc][s]) * sv + sm);
                            *(device vec<bfloat, 4>*)(h_io + h_off + size_t(s) * size_t(D)) = bv;
                            hn_v[rg][s] = bv;
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 4; ++s) {
                            hn_v[rg][s] = *(const device vec<bfloat, 4>*)(h_io + h_off + size_t(s) * size_t(D));
                        }
                    }
                    const float4 f0 = float4(hn_v[rg][0]);
                    const float4 f1 = float4(hn_v[rg][1]);
                    const float4 f2 = float4(hn_v[rg][2]);
                    const float4 f3 = float4(hn_v[rg][3]);
                    const float hs_inc = dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
                    const float4 pf = f0 * tg_pre[r_loc][0] + f1 * tg_pre[r_loc][1]
                                    + f2 * tg_pre[r_loc][2] + f3 * tg_pre[r_loc][3];
                    const vec<bfloat, 4> pb = vec<bfloat, 4>(pf);
                    *(device vec<bfloat, 4>*)(pre_out + size_t(gr) * size_t(D) + size_t(d_vec)) = pb;
                    const float4 pbf = float4(pb);
                    const float ps_inc = dot(pbf, pbf);
                    if (rg == 0) { h_sq0 += hs_inc; p_sq0 += ps_inc; }
                    else         { h_sq1 += hs_inc; p_sq1 += ps_inc; }
                } else {
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 4; ++s) hn_v[rg][s] = vec<bfloat, 4>(bfloat(0.0f));
                }
            }

            // Stream s=0..3 through hardware FP32 simdgroup_matrix<float, 8, 8>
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
                    tg_fn[lane][j] = fn[(size_t(j) * 4ul + size_t(s)) * size_t(D) + size_t(d_fn)];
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

        // Coalesced 26-float partial epilogue reusing tg_work.out[32][26]
        simdgroup_store(acc0, &tg_work.out[r_sg0][0], 26);
        simdgroup_store(acc1, &tg_work.out[r_sg0][8], 26);
        simdgroup_store(acc2, &tg_work.out[r_sg0][16], 26);
        #pragma clang loop unroll(full)
        for (int rg = 0; rg < 2; ++rg) {
            float hs = (rg == 0) ? h_sq0 : h_sq1;
            hs += simd_shuffle_xor(hs, 1u);
            hs += simd_shuffle_xor(hs, 2u);
            hs += simd_shuffle_xor(hs, 4u);
            float ps = (rg == 0) ? p_sq0 : p_sq1;
            ps += simd_shuffle_xor(ps, 1u);
            ps += simd_shuffle_xor(ps, 2u);
            ps += simd_shuffle_xor(ps, 4u);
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
                    partial[(size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul + size_t(lane)] =
                        tg_work.out[r_sg0 + r][lane];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 2. W0-P3v2 PURE-GPU mHC PREFILL K2 (Sinkhorn + Pre-Norm + MXFP8 sign() Quant)
// ============================================================================
kernel void p8_mhc_k2_prefill(
    const device float*    partial  [[buffer(0)]],
    const device bfloat*   pre_bf16 [[buffer(1)]],
    const device bfloat*   norm_w   [[buffer(2)]],
    const device float*    scale    [[buffer(3)]],
    const device float*    base     [[buffer(4)]],
    device float*          pre_out  [[buffer(5)]],
    device float*          post_out [[buffer(6)]],
    device float*          comb_out [[buffer(7)]],
    device bfloat*         x_out    [[buffer(8)]],
    device bfloat*         xq_out   [[buffer(9)]],
    constant P8MhcParams&  P        [[buffer(10)]],
    uint                   row      [[threadgroup_position_in_grid]],
    uint                   tid      [[thread_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]],
    uint                   sg       [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    const uint N_TILES = kDim / uint(kMhcBd);
    if (row >= P.m_rows) return;
    const bool skip_final = (P.flags & 8u) != 0u;

    threadgroup float red[26];
    const device float* pp = partial + size_t(row) * (size_t(N_TILES) * 26ul);
    if (skip_final) {
        if (tid < 4u) {
            float sum = 0.0f, comp = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = tid; k < N_TILES; k += 4u) {
                const float v = pp[k * 26u + 25u];
                const float t = sum + v;
                comp += (abs(sum) >= abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
                sum = t;
            }
            float tot = sum + comp;
            tot += simd_shuffle_xor(tot, 1u);
            tot += simd_shuffle_xor(tot, 2u);
            if (tid == 0u) red[25] = tot;
        }
    } else if (tid < 26u * 4u) {
        const uint col = tid >> 2;  // 0..25
        const uint grp = tid & 3u;  // 0..3
        float sum = 0.0f, comp = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = grp; k < N_TILES; k += 4u) {
            const float v = pp[k * 26u + col];
            const float t = sum + v;
            comp += (abs(sum) >= abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
            sum = t;
        }
        float tot = sum + comp;
        tot += simd_shuffle_xor(tot, 1u);
        tot += simd_shuffle_xor(tot, 2u);
        if (grp == 0u) red[col] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = 1.0f / metal::precise::sqrt(red[25] / float(D) + P.norm_eps);

    if (!skip_final && sg == 0u && lane < 16u) {
        const float inv_h = 1.0f / metal::precise::sqrt(red[24] / float(4u * D) + P.norm_eps);
        const float heps = P.hc_eps;
        if (lane < 4u) {
            const float z0 = (red[lane] * inv_h) * scale[0] + base[lane];
            pre_out[row * 4u + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (red[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[row * 4u + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2;
        const uint c = lane & 3u;
        const float logit = (red[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        const float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;

        const uint iters = P.sinkhorn_iters;
        for (uint iteration = 0u; iteration < iters; ++iteration) {
            if (iteration > 0u) {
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

    const device bfloat* pin = pre_bf16 + size_t(row) * size_t(D);
    device bfloat* xout = x_out + size_t(row) * size_t(D);
    device bfloat* xqout = xq_out + size_t(row) * size_t(D);

    for (uint g = sg; g < 160u; g += 8u) {
        const uint d = g * 32u + lane;
        const float xv = (float(pin[d]) * inv_rms) * float(norm_w[d]);
        const bfloat x_bf = bfloat(xv);
        if (kMhcNeedX) xout[d] = x_bf;
        if (kMhcDoQuant) {
            const float xf = float(x_bf);
            const float amax = max(simd_max(abs(xf)), 1e-4f);
            const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc = as_type<float>(uint(e + 127) << 23);
            xqout[d] = bfloat(p8_round_fp8_val_exp(xf, e, sc));
        }
    }
}

// ============================================================================
// 3. HIGH-OCCUPANCY DECODE K1 (BD=32, 160 TGs @ B=1, 512 B hn_tg)
// ============================================================================
kernel void p8_mhc_k1_decode_b1(
    device bfloat*         h_io     [[buffer(0)]],
    const device bfloat*   sub_in   [[buffer(1)]],
    const device float*    post_in  [[buffer(2)]],
    const device float*    comb_in  [[buffer(3)]],
    const device float*    pre_in   [[buffer(4)]],
    const device float*    fn       [[buffer(5)]],
    device bfloat*         pre_out  [[buffer(6)]],
    device float*          partial  [[buffer(7)]],
    constant P8MhcParams&  P        [[buffer(8)]],
    uint2                  tgid     [[threadgroup_position_in_grid]],
    uint                   sg       [[simdgroup_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]])
{
    constexpr int D = int(kDim);
    constexpr int BD = 32;
    constexpr int N_TILES = 160;
    const int tg_b = int(tgid.x);
    const int tg_d = int(tgid.y);
    const int B = int(P.m_rows);
    const int b0 = tg_b * kMhcRmDec;
    const int d = tg_d * BD + int(lane);
    const bool skip_final = (P.flags & 8u) != 0u;

    float fn_r[6][4];
    if (!skip_final) {
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 6; ++kk) {
            const int j = int(sg) * 6 + kk;
            #pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                fn_r[kk][s] = fn[(size_t(j) * 4ul + size_t(s)) * size_t(D) + size_t(d)];
            }
        }
    }

    threadgroup float hn_tg[4][32]; // 512 B!

    for (int r = 0; r < kMhcRmDec; ++r) {
        const int gr = b0 + r;
        if (gr >= B) break;
        const size_t h_off = size_t(gr) * 4ul * size_t(D) + size_t(d);

        if (sg == 0u) {
            bfloat b0v, b1v, b2v, b3v;
            if (kMhcPost) {
                const float r0 = float(h_io[h_off + 0ul * size_t(D)]);
                const float r1 = float(h_io[h_off + 1ul * size_t(D)]);
                const float r2 = float(h_io[h_off + 2ul * size_t(D)]);
                const float r3 = float(h_io[h_off + 3ul * size_t(D)]);
                const float sv = float(sub_in[size_t(gr) * size_t(D) + size_t(d)]);
                float hn_f[4];
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    float sm = 0.0f;
                    if (kMhcUseFma) {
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
                b0v = bfloat(hn_f[0]); b1v = bfloat(hn_f[1]);
                b2v = bfloat(hn_f[2]); b3v = bfloat(hn_f[3]);
                h_io[h_off + 0ul * size_t(D)] = b0v;
                h_io[h_off + 1ul * size_t(D)] = b1v;
                h_io[h_off + 2ul * size_t(D)] = b2v;
                h_io[h_off + 3ul * size_t(D)] = b3v;
            } else {
                b0v = h_io[h_off + 0ul * size_t(D)];
                b1v = h_io[h_off + 1ul * size_t(D)];
                b2v = h_io[h_off + 2ul * size_t(D)];
                b3v = h_io[h_off + 3ul * size_t(D)];
            }
            const float f0 = float(b0v), f1 = float(b1v), f2 = float(b2v), f3 = float(b3v);
            if (!skip_final) {
                hn_tg[0][lane] = f0; hn_tg[1][lane] = f1; hn_tg[2][lane] = f2; hn_tg[3][lane] = f3;
            }
            const float hs = skip_final ? 0.0f : simd_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
            const float pf = f0 * pre_in[gr * 4 + 0] + f1 * pre_in[gr * 4 + 1]
                           + f2 * pre_in[gr * 4 + 2] + f3 * pre_in[gr * 4 + 3];
            const bfloat pb = bfloat(pf);
            pre_out[size_t(gr) * size_t(D) + size_t(d)] = pb;
            const float ps = simd_sum(float(pb) * float(pb));
            if (lane == 0u) {
                device float* pp = partial + (size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul;
                if (!skip_final) pp[24] = hs;
                pp[25] = ps;
            }
        }
        if (!skip_final) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float h0 = hn_tg[0][lane], h1 = hn_tg[1][lane], h2 = hn_tg[2][lane], h3 = hn_tg[3][lane];
            device float* pp = partial + (size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 6; ++kk) {
                const float dot_v = simd_sum(h0 * fn_r[kk][0] + h1 * fn_r[kk][1] + h2 * fn_r[kk][2] + h3 * fn_r[kk][3]);
                if (lane == 0u) pp[int(sg) * 6 + kk] = dot_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 4. HIGH-OCCUPANCY SPLIT-D DECODE K2 (SPLITS = 80 @ B=1, 8 @ B=32, 2 @ B=256)
// ============================================================================
kernel void p8_mhc_k2_decode_splitd(
    const device float*    partial  [[buffer(0)]],
    const device bfloat*   pre_bf16 [[buffer(1)]],
    const device bfloat*   norm_w   [[buffer(2)]],
    const device float*    scale    [[buffer(3)]],
    const device float*    base     [[buffer(4)]],
    device float*          pre_out  [[buffer(5)]],
    device float*          post_out [[buffer(6)]],
    device float*          comb_out [[buffer(7)]],
    device bfloat*         x_out    [[buffer(8)]],
    device bfloat*         xq_out   [[buffer(9)]],
    constant P8MhcParams&  P        [[buffer(10)]],
    uint2                  tgid     [[threadgroup_position_in_grid]],
    uint                   tid      [[thread_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]],
    uint                   sg       [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    const uint split_id = tgid.x;
    const uint row = tgid.y;
    if (row >= P.m_rows) return;
    const uint n_tiles = P.n_tiles;
    const bool skip_final = (P.flags & 8u) != 0u;

    threadgroup float red[26];
    const device float* pp = partial + size_t(row) * (size_t(n_tiles) * 26ul);
    if (skip_final || split_id != 0u) {
        if (tid < 2u) {
            float sum = 0.0f, comp = 0.0f;
            for (uint k = tid; k < n_tiles; k += 2u) {
                const float v = pp[k * 26u + 25u];
                const float t = sum + v;
                comp += (abs(sum) >= abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
                sum = t;
            }
            float tot = sum + comp;
            tot += simd_shuffle_xor(tot, 1u);
            if (tid == 0u) red[25] = tot;
        }
    } else if (tid < 26u * 2u) {
        const uint col = tid >> 1;
        const uint grp = tid & 1u;
        float sum = 0.0f, comp = 0.0f;
        for (uint k = grp; k < n_tiles; k += 2u) {
            const float v = pp[k * 26u + col];
            const float t = sum + v;
            comp += (abs(sum) >= abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
            sum = t;
        }
        float tot = sum + comp;
        tot += simd_shuffle_xor(tot, 1u);
        if (grp == 0u) red[col] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = 1.0f / metal::precise::sqrt(red[25] / float(D) + P.norm_eps);

    if (!skip_final && split_id == 0u && sg == 0u && lane < 16u) {
        const float inv_h = 1.0f / metal::precise::sqrt(red[24] / float(4u * D) + P.norm_eps);
        const float heps = P.hc_eps;
        if (lane < 4u) {
            const float z0 = (red[lane] * inv_h) * scale[0] + base[lane];
            pre_out[row * 4u + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (red[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[row * 4u + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2;
        const uint c = lane & 3u;
        const float logit = (red[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        const float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;
        const uint iters = P.sinkhorn_iters;
        for (uint iteration = 0u; iteration < iters; ++iteration) {
            if (iteration > 0u) {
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

    const device bfloat* pin = pre_bf16 + size_t(row) * size_t(D);
    device bfloat* xout = x_out + size_t(row) * size_t(D);
    device bfloat* xqout = xq_out + size_t(row) * size_t(D);

    const uint groups_per_split = 160u / uint(kMhcSplits);
    const uint g0 = split_id * groups_per_split;
    for (uint i = sg; i < groups_per_split; i += 2u) {
        const uint g = g0 + i;
        const uint d = g * 32u + lane;
        const float xv = (float(pin[d]) * inv_rms) * float(norm_w[d]);
        const bfloat x_bf = bfloat(xv);
        if (kMhcNeedX) xout[d] = x_bf;
        if (kMhcDoQuant) {
            const float xf = float(x_bf);
            const float amax = max(simd_max(abs(xf)), 1e-4f);
            const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc = as_type<float>(uint(e + 127) << 23);
            xqout[d] = bfloat(p8_round_fp8_val_exp(xf, e, sc));
        }
    }
}

// ============================================================================
// 4B. SPLIT-OVERLAP B=1 mHC (20-TG Norm + Zero-Atomic 96-TG fn GEMV + 1-TG Sinkhorn!)
// ============================================================================
// Single-die 20-TG (256-thr, 8-SG) B=1 mHC norm_only (4x fewer atomic increments than 80-TG!)
kernel void p8_mhc_b1_norm_20tg(
    device bfloat*                 h_io     [[buffer(0)]],
    const device bfloat*           sub_in   [[buffer(1)]],
    const device float*            post_in  [[buffer(2)]],
    const device float*            comb_in  [[buffer(3)]],
    const device float*            pre_in   [[buffer(4)]],
    const device bfloat*           norm_w   [[buffer(5)]],
    device coherent(device) float* partial  [[buffer(6)]],
    device bfloat*                 x_out    [[buffer(7)]],
    device bfloat*                 xq_out   [[buffer(8)]],
    constant P8MhcParams&          P        [[buffer(9)]],
    uint                           tg_id    [[threadgroup_position_in_grid]],
    uint                           tid      [[thread_index_in_threadgroup]],
    uint                           sg       [[simdgroup_index_in_threadgroup]],
    uint                           lane     [[thread_index_in_simdgroup]])
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    constexpr uint N_TILES = 20u;
    if (tg_id >= N_TILES) return;
    const uint d = tg_id * 256u + tid;

    bfloat b0v, b1v, b2v, b3v;
    if (kMhcPost) {
        const float r0 = float(h_io[0ul * size_t(D) + size_t(d)]);
        const float r1 = float(h_io[1ul * size_t(D) + size_t(d)]);
        const float r2 = float(h_io[2ul * size_t(D) + size_t(d)]);
        const float r3 = float(h_io[3ul * size_t(D) + size_t(d)]);
        const float sv = float(sub_in[size_t(d)]);
        float hn_f[4];
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            float sm = 0.0f;
            if (kMhcUseFma) {
                sm = fma(comb_in[0 * 4 + s], r0, sm);
                sm = fma(comb_in[1 * 4 + s], r1, sm);
                sm = fma(comb_in[2 * 4 + s], r2, sm);
                sm = fma(comb_in[3 * 4 + s], r3, sm);
            } else {
                sm += comb_in[0 * 4 + s] * r0;
                sm += comb_in[1 * 4 + s] * r1;
                sm += comb_in[2 * 4 + s] * r2;
                sm += comb_in[3 * 4 + s] * r3;
            }
            hn_f[s] = post_in[s] * sv + sm;
        }
        b0v = bfloat(hn_f[0]); b1v = bfloat(hn_f[1]);
        b2v = bfloat(hn_f[2]); b3v = bfloat(hn_f[3]);
        h_io[0ul * size_t(D) + size_t(d)] = b0v;
        h_io[1ul * size_t(D) + size_t(d)] = b1v;
        h_io[2ul * size_t(D) + size_t(d)] = b2v;
        h_io[3ul * size_t(D) + size_t(d)] = b3v;
    } else {
        b0v = h_io[0ul * size_t(D) + size_t(d)];
        b1v = h_io[1ul * size_t(D) + size_t(d)];
        b2v = h_io[2ul * size_t(D) + size_t(d)];
        b3v = h_io[3ul * size_t(D) + size_t(d)];
    }

    const float f0 = float(b0v), f1 = float(b1v), f2 = float(b2v), f3 = float(b3v);
    const float hs_sg = simd_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
    const float pf    = f0 * pre_in[0] + f1 * pre_in[1] + f2 * pre_in[2] + f3 * pre_in[3];
    const float pbf   = float(bfloat(pf));
    const float ps_sg = simd_sum(pbf * pbf);

    threadgroup float tg_red[16];
    if (lane == 0u) {
        tg_red[sg]      = hs_sg;
        tg_red[8u + sg] = ps_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        partial[tg_id * 32u]      = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3])
                                  + (tg_red[4] + tg_red[5]) + (tg_red[6] + tg_red[7]);
        partial[tg_id * 32u + 1u] = (tg_red[8] + tg_red[9]) + (tg_red[10] + tg_red[11])
                                  + (tg_red[12] + tg_red[13]) + (tg_red[14] + tg_red[15]);
    }

    const uint gen = P.flags >> 8u;
    const uint target = gen * N_TILES;
    device coherent(device) atomic_uint* bar_ps =
        reinterpret_cast<device coherent(device) atomic_uint*>(partial + 640u);
    threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);
    if (tid == 0u) {
        atomic_fetch_add_explicit(bar_ps, 1u, memory_order_acq_rel, mem_flags::mem_device);
        while (atomic_load_explicit(bar_ps, memory_order_acquire, mem_flags::mem_device) < target) {
        }
    }
    threadgroup_barrier(mem_flags::mem_device, memory_order_acquire, thread_scope_device);

    if (sg == 0u) {
        const float pv = (lane < N_TILES) ? partial[lane * 32u + 1u] : 0.0f;
        const float psum = simd_sum(pv);
        if (lane == 0u) tg_red[0] = 1.0f / metal::precise::sqrt(psum / float(D) + P.norm_eps);
    } else if (sg == 1u && tg_id == 0u) {
        const float hv = (lane < N_TILES) ? partial[lane * 32u] : 0.0f;
        const float hsum = simd_sum(hv);
        if (lane == 0u) partial[672u] = 1.0f / metal::precise::sqrt(hsum / float(4u * D) + P.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_red[0];
    const float xv = (pbf * inv_rms) * float(norm_w[d]);
    const bfloat x_bf = bfloat(xv);
    if (kMhcNeedX) x_out[d] = x_bf;
    if (kMhcDoQuant) {
        const float xf = float(x_bf);
        const float amax = max(simd_max(abs(xf)), 1e-4f);
        const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
        const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
        const float sc = as_type<float>(uint(e + 127) << 23);
        xq_out[d] = bfloat(p8_round_fp8_val_exp(xf, e, sc));
    }
}

// 1-thread GPU prologue reset for B=1 fused mHC barrier counter (CL 20 = partial[640]).
// Eliminates the CPU .contents write race under pipelined CBs and StorageModePrivate!
kernel void p8_mhc_b1_reset_bar_ps(
    device uint* partial [[buffer(0)]],
    uint         tid     [[thread_position_in_grid]])
{
    if (tid == 0u) {
        partial[640u] = 0u;
    }
}

// Zero-atomic, zero-spin 96-TG (4 K-splits x 24 rows, 128 thr) B=1 mHC fn GEMV:
//   - Grid = (96, 1, 1), TG = 128 thr (4 SGs), 20 KB/TG (4x shorter than 24-TG, 0 coherent(device) atomics!)
//   - Writes plain device partial[704..799] (CL 22..24) and EXITS immediately; overlaps cleanly with ALU-bound P2 / J2!
kernel void p8_mhc_b1_fn_gemv_96tg(
    const device bfloat*   h_in     [[buffer(0)]],
    const device float*    fn       [[buffer(1)]],
    device float*          partial  [[buffer(2)]],
    uint                   tg_id    [[threadgroup_position_in_grid]],
    uint                   tid      [[thread_index_in_threadgroup]],
    uint                   sg       [[simdgroup_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]])
{
    if (tg_id >= 96u) return;
    const uint row = tg_id >> 2;
    const uint ks  = tg_id & 3u;
    const uint k0  = ks * 5120u;
    const uint k1  = k0 + 5120u;
    const device float* fn_row = fn + size_t(row) * 20480ul;

    float acc = 0.0f;
    for (uint k = k0 + tid * 4u; k < k1; k += 512u) {
        const float4 hv = float4(*(const device vec<bfloat, 4>*)(h_in + k));
        const float4 wv = *(const device float4*)(fn_row + k);
        acc += dot(hv, wv);
    }
    acc = simd_sum(acc);
    threadgroup float sg_red[4];
    if (lane == 0u) sg_red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        partial[704u + tg_id] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    }
}

// Tiny 1-TG (32-thr) Sinkhorn finish: sums 4 K-splits in partial[704..799] (CL 22..24) & reads inv_h at partial[672] (CL 21)!
// Runs 100% hidden CONCURRENT with wo_b (attn) or J3 W2_160tg (ffn) -> 0.000 ms critical path!
kernel void p8_mhc_b1_sinkhorn_only(
    const device float*    scale    [[buffer(0)]],
    const device float*    base     [[buffer(1)]],
    const device float*    partial  [[buffer(2)]],
    device float*          pre_out  [[buffer(3)]],
    device float*          post_out [[buffer(4)]],
    device float*          comb_out [[buffer(5)]],
    constant P8MhcParams&  P        [[buffer(6)]],
    uint                   lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_col[24];
    if (lane < 24u) {
        const uint b4 = 704u + lane * 4u;
        tg_col[lane] = (partial[b4] + partial[b4 + 1u]) + (partial[b4 + 2u] + partial[b4 + 3u]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16u) {
        const float inv_h = partial[672u];
        const float heps = P.hc_eps;
        if (lane < 4u) {
            const float z0 = (tg_col[lane] * inv_h) * scale[0] + base[lane];
            pre_out[lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (tg_col[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2;
        const uint c = lane & 3u;
        const float logit = (tg_col[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        const float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;
        const uint iters = P.sinkhorn_iters;
        for (uint iteration = 0u; iteration < iters; ++iteration) {
            if (iteration > 0u) {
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
        comb_out[lane] = value;
    }
}

// ============================================================================
// 5. STANDALONE hc_post (L0_ffn / L13_ffn Engram Boundaries; Skipped on L39 skip_logits)
// ============================================================================
kernel void p8_mhc_post_only(
    device bfloat*         h_io    [[buffer(0)]],
    const device bfloat*   sub_in  [[buffer(1)]],
    const device float*    post_in [[buffer(2)]],
    const device float*    comb_in [[buffer(3)]],
    constant P8MhcParams&  P       [[buffer(4)]],
    uint                   gid     [[thread_position_in_grid]])
{
    if ((P.flags & 8u) != 0u) return;
    constexpr uint D = kDim;
    constexpr uint D_VEC4 = D >> 2; // 1280 (NOT power-of-2; must use %!)
    const uint total_vec4 = P.m_rows * D_VEC4;
    if (gid >= total_vec4) return;
    const uint row = gid / D_VEC4;
    const uint d_vec = (gid - row * D_VEC4) << 2;
    const size_t h_off = size_t(row) * 4ul * size_t(D) + size_t(d_vec);

    const float4 res0 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 0ul * size_t(D)));
    const float4 res1 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 1ul * size_t(D)));
    const float4 res2 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 2ul * size_t(D)));
    const float4 res3 = float4(*(const device vec<bfloat, 4>*)(h_io + h_off + 3ul * size_t(D)));
    const float4 sv   = float4(*(const device vec<bfloat, 4>*)(sub_in + size_t(row) * size_t(D) + size_t(d_vec)));

    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        float4 sm = float4(0.0f);
        sm = fma(float4(comb_in[row * 16u + 0u * 4u + s]), res0, sm);
        sm = fma(float4(comb_in[row * 16u + 1u * 4u + s]), res1, sm);
        sm = fma(float4(comb_in[row * 16u + 2u * 4u + s]), res2, sm);
        sm = fma(float4(comb_in[row * 16u + 3u * 4u + s]), res3, sm);
        *(device vec<bfloat, 4>*)(h_io + h_off + size_t(s) * size_t(D)) =
            vec<bfloat, 4>(float4(post_in[row * 4u + s]) * sv + sm);
    }
}

// ============================================================================
// 6. EXACT FP32 GPU GATE (Zero TF32 Truncation, 0/4096 Top-6 Mismatch!)
//    Stage A (M > 64):          simdgroup_matrix<float,8,8> BM=32 BN=32 [M, 5120] @ [384, 5120]^T
//    Stage A (M = 33..64):      high-occupancy 16-row sgmm BM=16 BN=16 (72..96 TGs, 0 B spill!)
//    Stage A (Decode M <= 32):  high-occupancy FP32 GEMV [M, 5120] @ [384, 5120]^T (B=1: 384 TGs)
//    Stage B: Exact score_func (softmax/sigmoid/sqrt_softplus) + bias/bias_vl + Top-K + norm
// ============================================================================
kernel void p8_gate_fp32_logits_sgmm_m16(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device float*     w_fp32  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    // Tile: BM=16, BN=16, BK=32; 4 SGs -> 2x2 grid of 8x8 accs (1 acc/SG, 0 B spill, 4,480 B SRAM!)
    // At M=33..48 (B=6..8 R=6): Grid = (24, 3) = 72 TGs; at M=49..64: Grid = (24, 4) = 96 TGs!
    const uint n0 = tgid.x * 16u;
    const uint m0 = tgid.y * 16u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (n0 >= N || m0 >= M) return;

    threadgroup float sA[16][34];
    threadgroup float sB[32][18]; // stored as sB[k_loc][n_loc]

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_sg0 = (sg >> 1) * 8u;
    const uint c_sg0 = (sg & 1u) * 8u;
    // 128 threads load 16x32 floats = 4 floats/thread
    const uint lr = tid >> 3;         // 0..15
    const uint lc = (tid & 7u) * 4u;  // 0, 4, 8, ..., 28

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + lr;
        if (gm < M) {
            const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc)));
            sA[lr][lc + 0u] = xv.x;
            sA[lr][lc + 1u] = xv.y;
            sA[lr][lc + 2u] = xv.z;
            sA[lr][lc + 3u] = xv.w;
        } else {
            sA[lr][lc + 0u] = 0.0f;
            sA[lr][lc + 1u] = 0.0f;
            sA[lr][lc + 2u] = 0.0f;
            sA[lr][lc + 3u] = 0.0f;
        }

        const uint gn = n0 + lr;
        if (gn < N) {
            const float4 wv = *(const device float4*)(w_fp32 + size_t(gn) * size_t(K) + size_t(k0 + lc));
            sB[lc + 0u][lr] = wv.x;
            sB[lc + 1u][lr] = wv.y;
            sB[lc + 2u][lr] = wv.z;
            sB[lc + 3u][lr] = wv.w;
        } else {
            sB[lc + 0u][lr] = 0.0f;
            sB[lc + 1u][lr] = 0.0f;
            sB[lc + 2u][lr] = 0.0f;
            sB[lc + 3u][lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<float, 8, 8> mA, mB;
            simdgroup_load(mA, &sA[r_sg0][kk], 34);
            simdgroup_load(mB, &sB[kk][c_sg0], 18);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via sA (reused as staging [16][34])
    simdgroup_store(acc, &sA[r_sg0][c_sg0], 34);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs x 32 lanes = 128 threads -> 2 elements/thread cover all 16x16 = 256 outputs
    if (lane < 16u) {
        const uint gn = n0 + lane;
        if (gn < N) {
            for (uint r = sg; r < 16u; r += 4u) {
                const uint gm = m0 + r;
                if (gm < M) {
                    logits[size_t(gm) * size_t(N) + size_t(gn)] = sA[r][lane];
                }
            }
        }
    }
}

kernel void p8_gate_fp32_logits_sgmm(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device float*     w_fp32  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    // Tile: BM=32, BN=32, BK=32; 4 SGs -> each SG owns 8 rows x 32 cols (4 x 8x8 accs)
    // TG SRAM: sA[32][34] (4352 B) + sB[32][34] (4352 B) = 8,704 B = 8.50 KiB -> >=3 TGs/core!
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (n0 >= N || m0 >= M) return;

    threadgroup float sA[32][34];
    threadgroup float sB[32][34]; // stored as sB[k_loc][n_loc]

    simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_sg0 = sg * 8u;
    // 128 threads load 32x32 floats = 8 floats/thread (2 float4s or 8 scalars)
    const uint lr = tid >> 2;         // 0..31 (row/col)
    const uint lc = (tid & 3u) * 8u;  // 0, 8, 16, 24

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + lr;
        if (gm < M) {
            const device bfloat* xp = x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc);
            const float4 xv0 = float4(*(const device vec<bfloat, 4>*)(xp));
            const float4 xv1 = float4(*(const device vec<bfloat, 4>*)(xp + 4u));
            sA[lr][lc + 0u] = xv0.x; sA[lr][lc + 1u] = xv0.y; sA[lr][lc + 2u] = xv0.z; sA[lr][lc + 3u] = xv0.w;
            sA[lr][lc + 4u] = xv1.x; sA[lr][lc + 5u] = xv1.y; sA[lr][lc + 6u] = xv1.z; sA[lr][lc + 7u] = xv1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sA[lr][lc + i] = 0.0f;
        }

        const uint gn = n0 + lr;
        if (gn < N) {
            const device float* wp = w_fp32 + size_t(gn) * size_t(K) + size_t(k0 + lc);
            const float4 wv0 = *(const device float4*)(wp);
            const float4 wv1 = *(const device float4*)(wp + 4u);
            sB[lc + 0u][lr] = wv0.x; sB[lc + 1u][lr] = wv0.y; sB[lc + 2u][lr] = wv0.z; sB[lc + 3u][lr] = wv0.w;
            sB[lc + 4u][lr] = wv1.x; sB[lc + 5u][lr] = wv1.y; sB[lc + 6u][lr] = wv1.z; sB[lc + 7u][lr] = wv1.w;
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

    // Store via sA (reused as staging [32][34])
    simdgroup_store(acc0, &sA[r_sg0][0],  34);
    simdgroup_store(acc1, &sA[r_sg0][8],  34);
    simdgroup_store(acc2, &sA[r_sg0][16], 34);
    simdgroup_store(acc3, &sA[r_sg0][24], 34);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        const uint gm = m0 + r_sg0 + r;
        const uint gn = n0 + lane;
        if (gm < M && gn < N) {
            logits[size_t(gm) * size_t(N) + size_t(gn)] = sA[r_sg0 + r][lane];
        }
    }
}

kernel void p8_gate_fp32_logits_decode(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device float*     w_fp32  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    // 1 TG = 4 SGs = 128 threads -> 4 experts per TG (96 TGs per decode row!)
    const uint e = tgid.x * 4u + sg;
    const uint row = tgid.y;
    if (row >= P.m_rows || e >= P.n_experts) return;

    const uint K = P.d_dim;
    const device bfloat* xp = x_bf16 + size_t(row) * size_t(K);
    const device float*  wp = w_fp32 + size_t(e) * size_t(K);

    float acc = 0.0f;
    for (uint k = lane * 4u; k < K; k += 128u) {
        const float4 xv = float4(*(const device vec<bfloat, 4>*)(xp + k));
        const float4 wv = *(const device float4*)(wp + k);
        acc += dot(xv, wv);
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
        logits[size_t(row) * size_t(P.n_experts) + size_t(e)] = total;
    }
}

// High-occupancy B=1 FP32 Gate logits: 1 expert/TG (384 TGs!), 4 SGs (128 thr) coalesced float4 bursts!
// Eliminates the 96-TG 1.2-wave starvation (80% idle on wave 2) and saturates M5 Ultra DRAM!
kernel void p8_gate_fp32_logits_decode_b1(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device float*     w_fp32  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint                    e       [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    if (e >= P.n_experts) return;
    const uint K = P.d_dim;
    const device float* wp = w_fp32 + size_t(e) * size_t(K);

    float acc = 0.0f;
    for (uint k = tid * 4u; k < K; k += 512u) {
        const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + k));
        const float4 wv = *(const device float4*)(wp + k);
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    threadgroup float sg_red[4];
    if (lane == 0u) sg_red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        logits[e] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    }
}

// ============================================================================
// 6b. UP6-P12 EXACT BF16 STAGE-A GATE KERNELS (40L + 3 MTP, -161.22 MB, 0 bit diffs!)
//     Aligned uint4 (8-BF16) loads widened bit-exactly to FP32 (<< 16), FP32 accumulation!
// ============================================================================
static inline float4 p8_bf16x4_to_f32(uint2 v) {
    return float4(
        as_type<float>((v.x & 0xFFFFu) << 16),
        as_type<float>(v.x & 0xFFFF0000u),
        as_type<float>((v.y & 0xFFFFu) << 16),
        as_type<float>(v.y & 0xFFFF0000u));
}

kernel void p8_gate_bf16_logits_sgmm_m16(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_bf16  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 16u;
    const uint m0 = tgid.y * 16u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (n0 >= N || m0 >= M) return;

    threadgroup float sA[16][34];
    threadgroup float sB[32][18];

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_sg0 = (sg >> 1) * 8u;
    const uint c_sg0 = (sg & 1u) * 8u;
    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) * 4u;
    // 64 threads load 16x32 BF16 weights via aligned uint4 (8 BF16s/thread).
    const uint br = tid & 15u;
    const uint bc = ((tid >> 4) & 3u) * 8u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + lr;
        if (gm < M) {
            const device bfloat* xp = x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) sA[lr][lc + i] = float(xp[i]);
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) sA[lr][lc + i] = 0.0f;
        }

        if (tid < 64u) {
            const uint gn = n0 + br;
            if (gn < N) {
                const uint4 wb = *reinterpret_cast<const device uint4*>(
                    w_bf16 + size_t(gn) * size_t(K) + size_t(k0 + bc));
                const float4 wf0 = p8_bf16x4_to_f32(wb.xy);
                const float4 wf1 = p8_bf16x4_to_f32(wb.zw);
                sB[bc + 0u][br] = wf0.x; sB[bc + 1u][br] = wf0.y;
                sB[bc + 2u][br] = wf0.z; sB[bc + 3u][br] = wf0.w;
                sB[bc + 4u][br] = wf1.x; sB[bc + 5u][br] = wf1.y;
                sB[bc + 6u][br] = wf1.z; sB[bc + 7u][br] = wf1.w;
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) sB[bc + i][br] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<float, 8, 8> mA, mB;
            simdgroup_load(mA, &sA[r_sg0][kk], 34);
            simdgroup_load(mB, &sB[kk][c_sg0], 18);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sA[r_sg0][c_sg0], 34);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16u) {
        const uint gn = n0 + lane;
        if (gn < N) {
            for (uint r = sg; r < 16u; r += 4u) {
                const uint gm = m0 + r;
                if (gm < M) {
                    logits[size_t(gm) * size_t(N) + size_t(gn)] = sA[r][lane];
                }
            }
        }
    }
}

kernel void p8_gate_bf16_logits_sgmm(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_bf16  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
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
            const uint4 xb = *reinterpret_cast<const device uint4*>(
                x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc));
            const float4 xf0 = p8_bf16x4_to_f32(xb.xy);
            const float4 xf1 = p8_bf16x4_to_f32(xb.zw);
            sA[lr][lc + 0u] = xf0.x; sA[lr][lc + 1u] = xf0.y;
            sA[lr][lc + 2u] = xf0.z; sA[lr][lc + 3u] = xf0.w;
            sA[lr][lc + 4u] = xf1.x; sA[lr][lc + 5u] = xf1.y;
            sA[lr][lc + 6u] = xf1.z; sA[lr][lc + 7u] = xf1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sA[lr][lc + i] = 0.0f;
        }

        const uint gn = n0 + lr;
        if (gn < N) {
            const uint4 wb = *reinterpret_cast<const device uint4*>(
                w_bf16 + size_t(gn) * size_t(K) + size_t(k0 + lc));
            const float4 wf0 = p8_bf16x4_to_f32(wb.xy);
            const float4 wf1 = p8_bf16x4_to_f32(wb.zw);
            sB[lc + 0u][lr] = wf0.x; sB[lc + 1u][lr] = wf0.y;
            sB[lc + 2u][lr] = wf0.z; sB[lc + 3u][lr] = wf0.w;
            sB[lc + 4u][lr] = wf1.x; sB[lc + 5u][lr] = wf1.y;
            sB[lc + 6u][lr] = wf1.z; sB[lc + 7u][lr] = wf1.w;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        const uint gm = m0 + r_sg0 + r;
        const uint gn = n0 + lane;
        if (gm < M && gn < N) {
            logits[size_t(gm) * size_t(N) + size_t(gn)] = sA[r_sg0 + r][lane];
        }
    }
}

kernel void p8_gate_bf16_logits_decode(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_bf16  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    const uint e = tgid.x * 4u + sg;
    const uint row = tgid.y;
    if (row >= P.m_rows || e >= P.n_experts) return;

    const uint K = P.d_dim;
    const device bfloat* xp = x_bf16 + size_t(row) * size_t(K);
    const device bfloat* wp = w_bf16 + size_t(e) * size_t(K);

    float acc = 0.0f;
    for (uint k = lane * 8u; k < K; k += 256u) {
        const uint4 xb = *reinterpret_cast<const device uint4*>(xp + k);
        const uint4 wb = *reinterpret_cast<const device uint4*>(wp + k);
        acc += dot(p8_bf16x4_to_f32(xb.xy), p8_bf16x4_to_f32(wb.xy));
        acc += dot(p8_bf16x4_to_f32(xb.zw), p8_bf16x4_to_f32(wb.zw));
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
        logits[size_t(row) * size_t(P.n_experts) + size_t(e)] = total;
    }
}

kernel void p8_gate_bf16_logits_decode_b1(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_bf16  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint                    e       [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    if (e >= P.n_experts) return;
    const uint K = P.d_dim;
    const device bfloat* wp = w_bf16 + size_t(e) * size_t(K);

    float acc = 0.0f;
    for (uint k = tid * 8u; k < K; k += 1024u) {
        const uint4 xb = *reinterpret_cast<const device uint4*>(x_bf16 + k);
        const uint4 wb = *reinterpret_cast<const device uint4*>(wp + k);
        acc += dot(p8_bf16x4_to_f32(xb.xy), p8_bf16x4_to_f32(wb.xy));
        acc += dot(p8_bf16x4_to_f32(xb.zw), p8_bf16x4_to_f32(wb.zw));
    }
    acc = simd_sum(acc);
    threadgroup float sg_red[4];
    if (lane == 0u) sg_red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        logits[e] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    }
}

kernel void p8_gate_fp32_topk(
    const device float*     logits     [[buffer(0)]],
    const device float*     bias       [[buffer(1)]],
    const device float*     bias_vl    [[buffer(2)]],
    const device uint8_t*   image_mask [[buffer(3)]],
    device int32_t*         out_idx    [[buffer(4)]],
    device float*           out_w      [[buffer(5)]],
    constant P8GateParams&  P          [[buffer(6)]],
    uint                    row        [[threadgroup_position_in_grid]],
    uint                    tid        [[thread_index_in_threadgroup]],
    uint                    sg         [[simdgroup_index_in_threadgroup]],
    uint                    lane       [[thread_index_in_simdgroup]])
{
    if (row >= P.m_rows) return;
    const uint N = P.n_experts; // 384 (<= 384)
    const uint topk = min(P.topk, 16u);   // 6 default (Track A), 5 when TB-1 active
    const uint ref_topk = min((P.norm_ref_topk > topk) ? P.norm_ref_topk : topk, 16u);
    const float inv_temp = (P.gate_temp != 0.0f) ? (1.0f / P.gate_temp) : 1.0f;
    const bool use_vl = (P.has_vl_bias != 0u) && (image_mask[row] != 0u);

    threadgroup float tg_scores[384];
    threadgroup float tg_keys[384];
    threadgroup float sg_red[4];
    threadgroup float sg_red_sum[4];
    threadgroup int   sg_idx[4];

    const device float* row_logits = logits + size_t(row) * size_t(N);

    // Load 3 elements per thread across 128 threads = 384 experts
    float rmax_local = -INFINITY;
    for (uint e = tid; e < N; e += 128u) {
        const float raw = row_logits[e] * inv_temp;
        tg_scores[e] = raw;
        rmax_local = max(rmax_local, raw);
    }

    if (P.score_func == kGateScoreSoftmax) {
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
    } else if (P.score_func == kGateScoreSigmoid) {
        for (uint e = tid; e < N; e += 128u) {
            const float raw = tg_scores[e];
            const float sc = 1.0f / (1.0f + metal::precise::exp(-raw));
            tg_scores[e] = sc;
            tg_keys[e] = sc + (use_vl ? bias_vl[e] : bias[e]);
        }
    } else {
        // kGateScoreSqrtSoftplus: sqrt(logaddexp(raw, 0))
        for (uint e = tid; e < N; e += 128u) {
            const float raw = tg_scores[e];
            float sp;
            if (raw > 20.0f) {
                sp = raw;
            } else if (raw < -20.0f) {
                sp = metal::precise::exp(raw);
            } else {
                sp = metal::precise::log(1.0f + metal::precise::exp(raw));
            }
            const float sc = metal::precise::sqrt(max(sp, 0.0f));
            tg_scores[e] = sc;
            tg_keys[e] = sc + (use_vl ? bias_vl[e] : bias[e]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic top-K extraction (exact tie-break: lower expert index wins).
    // When TB-1 is active (topk=5, norm_ref_topk=6), extract ref_topk=6 so wsum
    // preserves the exact k=6 normalization denominator before emitting top-5 unnormalized!
    threadgroup int32_t chosen_idx[16];
    threadgroup float   chosen_w[16];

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
        // SIMD reduction preserving deterministic lower-index tie-break
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int   oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_red[sg] = best_v;
            sg_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sg_red[0];
            int   gi = sg_idx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (sg_red[s] > gv || (sg_red[s] == gv && sg_idx[s] < gi)) {
                    gv = sg_red[s];
                    gi = sg_idx[s];
                }
            }
            if (gi == 0x7FFFFFFF || gi < 0 || uint(gi) >= N) {
                gi = 0;
            }
            chosen_idx[k] = int32_t(gi);
            chosen_w[k]   = tg_scores[gi];
            tg_keys[gi]   = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < ref_topk; ++k) wsum += chosen_w[k];
        const float norm_scale = (P.norm_topk_prob != 0u && ref_topk > 1u)
                                     ? (P.route_scale / (wsum + P.norm_eps))
                                     : P.route_scale;
        for (uint k = 0u; k < topk; ++k) {
            out_idx[size_t(row) * size_t(topk) + size_t(k)] = chosen_idx[k];
            out_w[size_t(row) * size_t(topk) + size_t(k)]   = chosen_w[k] * norm_scale;
        }
    }
}

// ============================================================================
// 6B. NP-5 LOCK-FREE PARALLEL F2b GATE A+B FUSION (-40b/40L paired w/ ShW13!)
//     Zero spin-wait (deadlock-free for any grid > 160 TGs), 0 B AGX3 stack spill,
//     <= 8.50 KiB TGMem, 0 bfloat += (mlx#4603 safe), deterministic lowest-index tie-break!
//       - 1row  (M=2..32):   float4 GEMV (4 experts/TG) + 4-SG register butterfly top-6 (~35 cyc)
//       - 16row (M=33..256): BM=16 BN=16 float4 SGMM + 1-SG/row (32x12) register top-6 (0 bar)
//       - 32row (M=257..4K): BM=32 BN=32 float4 SGMM + 1-SG/row (32x12) register top-6 (0 bar)
// ============================================================================
static inline void p8_f2b_sg_argmax_lowest_idx(thread float& best_v, thread int& best_i) {
    #pragma clang loop unroll(full)
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, off);
        const int   oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
}

static inline void p8_f2b_sg_topk_row(
    const device coherent(device) float* row_logits,
    const device float*                  bias,
    const device float*                  bias_vl,
    const bool                           use_vl,
    device int32_t*                      out_idx,
    device float*                        out_w,
    constant P8GateParams&               P,
    uint                                 row,
    uint                                 lane)
{
    const uint N = P.n_experts;
    const uint eff_topk = min(P.topk, 6u);
    const uint sel_k = min(max(P.topk, P.norm_ref_topk), 6u);
    const float inv_temp = (P.gate_temp != 0.0f) ? (1.0f / P.gate_temp) : 1.0f;

    float reg_sc[12];
    float reg_key[12];
    float lmax = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 12u; ++j) {
        const uint e = lane + j * 32u;
        if (e < N) {
            const float raw = row_logits[e] * inv_temp;
            reg_sc[j] = raw;
            lmax = max(lmax, raw);
        } else {
            reg_sc[j] = -INFINITY;
        }
    }

    if (P.score_func == kGateScoreSoftmax) {
        const float rmax = simd_max(lmax);
        float lsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 12u; ++j) {
            const uint e = lane + j * 32u;
            if (e < N) {
                const float ev = metal::precise::exp(reg_sc[j] - rmax);
                reg_sc[j] = ev;
                lsum += ev;
            } else {
                reg_sc[j] = 0.0f;
            }
        }
        const float inv_sum = 1.0f / simd_sum(lsum);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 12u; ++j) {
            const uint e = lane + j * 32u;
            if (e < N) {
                const float sc = reg_sc[j] * inv_sum;
                reg_sc[j] = sc;
                reg_key[j] = sc + (use_vl ? bias_vl[e] : bias[e]);
            } else {
                reg_key[j] = -INFINITY;
            }
        }
    } else if (P.score_func == kGateScoreSigmoid) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 12u; ++j) {
            const uint e = lane + j * 32u;
            if (e < N) {
                const float sc = 1.0f / (1.0f + metal::precise::exp(-reg_sc[j]));
                reg_sc[j] = sc;
                reg_key[j] = sc + (use_vl ? bias_vl[e] : bias[e]);
            } else {
                reg_key[j] = -INFINITY;
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 12u; ++j) {
            const uint e = lane + j * 32u;
            if (e < N) {
                const float raw = reg_sc[j];
                const float sp = (raw > 20.0f) ? raw
                               : ((raw < -20.0f) ? metal::precise::exp(raw)
                                                 : metal::precise::log(1.0f + metal::precise::exp(raw)));
                const float sc = metal::precise::sqrt(max(sp, 0.0f));
                reg_sc[j] = sc;
                reg_key[j] = sc + (use_vl ? bias_vl[e] : bias[e]);
            } else {
                reg_key[j] = -INFINITY;
            }
        }
    }

    int32_t c_idx[6];
    float   c_w[6];
    for (uint k = 0u; k < sel_k; ++k) {
        float bv = -INFINITY;
        int   bi = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 12u; ++j) {
            const int ei = int(lane + j * 32u);
            if (reg_key[j] > bv || (reg_key[j] == bv && ei < bi)) {
                bv = reg_key[j];
                bi = ei;
            }
        }
        p8_f2b_sg_argmax_lowest_idx(bv, bi);
        const int gi = (bi == 0x7FFFFFFF || bi < 0 || uint(bi) >= N) ? 0 : bi;
        c_idx[k] = int32_t(gi);
        float win_sc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 12u; ++j) {
            if (int(lane + j * 32u) == gi) {
                win_sc = reg_sc[j];
                reg_key[j] = -INFINITY;
            }
        }
        c_w[k] = simd_sum(win_sc);
    }

    if (lane == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < sel_k; ++k) wsum += c_w[k];
        const float norm_scale = (P.norm_topk_prob != 0u && sel_k > 1u)
                                     ? (P.route_scale / (wsum + P.norm_eps))
                                     : P.route_scale;
        for (uint k = 0u; k < eff_topk; ++k) {
            out_idx[size_t(row) * size_t(P.topk) + size_t(k)] = c_idx[k];
            out_w[size_t(row) * size_t(P.topk) + size_t(k)]   = c_w[k] * norm_scale;
        }
    }
}

kernel void p8_gate_f2b_a_plus_b_1row(
    const device bfloat*                 x_bf16     [[buffer(0)]],
    const device float*                  w_fp32     [[buffer(1)]],
    const device float*                  bias       [[buffer(2)]],
    const device float*                  bias_vl    [[buffer(3)]],
    const device uint8_t*                image_mask [[buffer(4)]],
    device coherent(device) float*       logits     [[buffer(5)]],
    device coherent(device) atomic_uint* done       [[buffer(6)]],
    device int32_t*                      out_idx    [[buffer(7)]],
    device float*                        out_w      [[buffer(8)]],
    constant P8GateParams&               P          [[buffer(9)]],
    uint2                                tgid       [[threadgroup_position_in_grid]],
    uint                                 tid        [[thread_index_in_threadgroup]],
    uint                                 sg         [[simdgroup_index_in_threadgroup]],
    uint                                 lane       [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y;
    const uint tgs_per_row = (P.n_experts + 3u) >> 2;
    if (row >= P.m_rows || tgid.x >= tgs_per_row) return;

    // Stage A: Exact float4 GEMV (4 experts/TG, 1 SG/expert — matches p8_gate_fp32_logits_decode!)
    const uint e_gemv = tgid.x * 4u + sg;
    const uint K = P.d_dim;
    const uint N = P.n_experts;
    if (e_gemv < N) {
        const device bfloat* xp = x_bf16 + size_t(row) * size_t(K);
        const device float*  wp = w_fp32 + size_t(e_gemv) * size_t(K);
        float acc = 0.0f;
        for (uint k = lane * 4u; k < K; k += 128u) {
            const float4 xv = float4(*(const device vec<bfloat, 4>*)(xp + k));
            const float4 wv = *(const device float4*)(wp + k);
            acc += dot(xv, wv);
        }
        const float total = simd_sum(acc);
        if (lane == 0u) {
            logits[size_t(row) * size_t(N) + size_t(e_gemv)] = total;
        }
    }

    // Lock-free coherent atomic last-arriver (ZERO spin-wait -> deadlock-free for any grid!)
    // Explicit thread_scope_device required by MSL 4.1 (metal_compute:65-69 defaults to thread_scope_threadgroup).
    threadgroup uint is_last_arr[1];
    threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&done[row], 1u, memory_order_acq_rel, mem_flags::mem_device);
        is_last_arr[0] = (prev + 1u == tgs_per_row) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_acquire, thread_scope_device);
    if (is_last_arr[0] == 0u) return;

    // Stage B: 128-thread (4-SG) register-resident parallel exact top-6 (~35 cycles!)
    const float inv_temp = (P.gate_temp != 0.0f) ? (1.0f / P.gate_temp) : 1.0f;
    const bool use_vl = (P.has_vl_bias != 0u) && (image_mask[row] != 0u);
    const device coherent(device) float* row_logits = logits + size_t(row) * size_t(N);

    float reg_sc[3];
    float reg_key[3];
    float local_max = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 3u; ++j) {
        const uint e = tid + j * 128u;
        if (e < N) {
            const float raw = row_logits[e] * inv_temp;
            reg_sc[j] = raw;
            local_max = max(local_max, raw);
        } else {
            reg_sc[j] = -INFINITY;
        }
    }

    threadgroup float sg_val[4];
    threadgroup float sg_sum[4];
    threadgroup int   sg_idx[4];
    if (P.score_func == kGateScoreSoftmax) {
        const float smax = simd_max(local_max);
        if (lane == 0u) sg_val[sg] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rmax = max(max(sg_val[0], sg_val[1]), max(sg_val[2], sg_val[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float local_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 3u; ++j) {
            const uint e = tid + j * 128u;
            if (e < N) {
                const float ev = metal::precise::exp(reg_sc[j] - rmax);
                reg_sc[j] = ev;
                local_sum += ev;
            } else {
                reg_sc[j] = 0.0f;
            }
        }
        const float ssum = simd_sum(local_sum);
        if (lane == 0u) sg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_sum = 1.0f / ((sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3]));
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 3u; ++j) {
            const uint e = tid + j * 128u;
            if (e < N) {
                const float sc = reg_sc[j] * inv_sum;
                reg_sc[j] = sc;
                reg_key[j] = sc + (use_vl ? bias_vl[e] : bias[e]);
            } else {
                reg_key[j] = -INFINITY;
            }
        }
    } else if (P.score_func == kGateScoreSigmoid) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 3u; ++j) {
            const uint e = tid + j * 128u;
            if (e < N) {
                const float sc = 1.0f / (1.0f + metal::precise::exp(-reg_sc[j]));
                reg_sc[j] = sc;
                reg_key[j] = sc + (use_vl ? bias_vl[e] : bias[e]);
            } else {
                reg_key[j] = -INFINITY;
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 3u; ++j) {
            const uint e = tid + j * 128u;
            if (e < N) {
                const float raw = reg_sc[j];
                const float sp = (raw > 20.0f) ? raw
                               : ((raw < -20.0f) ? metal::precise::exp(raw)
                                                 : metal::precise::log(1.0f + metal::precise::exp(raw)));
                const float sc = metal::precise::sqrt(max(sp, 0.0f));
                reg_sc[j] = sc;
                reg_key[j] = sc + (use_vl ? bias_vl[e] : bias[e]);
            } else {
                reg_key[j] = -INFINITY;
            }
        }
    }

    threadgroup int32_t chosen_idx[6];
    threadgroup float   chosen_w[6];
    threadgroup int     tg_win[1];
    const uint eff_topk = min(P.topk, 6u);
    const uint sel_k = min(max(P.topk, P.norm_ref_topk), 6u);
    for (uint k = 0u; k < sel_k; ++k) {
        float best_v = -INFINITY;
        int   best_i = 0x7FFFFFFF;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 3u; ++j) {
            const int ei = int(tid + j * 128u);
            if (reg_key[j] > best_v || (reg_key[j] == best_v && ei < best_i)) {
                best_v = reg_key[j];
                best_i = ei;
            }
        }
        p8_f2b_sg_argmax_lowest_idx(best_v, best_i);
        if (lane == 0u) {
            sg_val[sg] = best_v;
            sg_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sg_val[0];
            int   gi = sg_idx[0];
            #pragma clang loop unroll(full)
            for (uint s = 1u; s < 4u; ++s) {
                if (sg_val[s] > gv || (sg_val[s] == gv && sg_idx[s] < gi)) {
                    gv = sg_val[s];
                    gi = sg_idx[s];
                }
            }
            if (gi == 0x7FFFFFFF || gi < 0 || uint(gi) >= N) gi = 0;
            tg_win[0] = gi;
            chosen_idx[k] = int32_t(gi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int gi = tg_win[0];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 3u; ++j) {
            if (int(tid + j * 128u) == gi) {
                chosen_w[k] = reg_sc[j];
                reg_key[j] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < sel_k; ++k) wsum += chosen_w[k];
        const float norm_scale = (P.norm_topk_prob != 0u && sel_k > 1u)
                                     ? (P.route_scale / (wsum + P.norm_eps))
                                     : P.route_scale;
        for (uint k = 0u; k < eff_topk; ++k) {
            out_idx[size_t(row) * size_t(P.topk) + size_t(k)] = chosen_idx[k];
            out_w[size_t(row) * size_t(P.topk) + size_t(k)]   = chosen_w[k] * norm_scale;
        }
        atomic_store_explicit(&done[row], 0u, memory_order_relaxed, mem_flags::mem_device);
    }
}

kernel void p8_gate_f2b_a_plus_b_16row(
    const device bfloat*                 x_bf16     [[buffer(0)]],
    const device float*                  w_fp32     [[buffer(1)]],
    const device float*                  bias       [[buffer(2)]],
    const device float*                  bias_vl    [[buffer(3)]],
    const device uint8_t*                image_mask [[buffer(4)]],
    device coherent(device) float*       logits     [[buffer(5)]],
    device coherent(device) atomic_uint* done       [[buffer(6)]],
    device int32_t*                      out_idx    [[buffer(7)]],
    device float*                        out_w      [[buffer(8)]],
    constant P8GateParams&               P          [[buffer(9)]],
    uint2                                tgid       [[threadgroup_position_in_grid]],
    uint                                 tid        [[thread_index_in_threadgroup]],
    uint                                 sg         [[simdgroup_index_in_threadgroup]],
    uint                                 lane       [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 16u;
    const uint m0 = tgid.y * 16u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    const uint tgs_per_tile = (N + 15u) >> 4;
    if (n0 >= N || m0 >= M) return;

    // Stage A: Exact widened BM=16, BN=16, BK=32 float4 SGMM (4,480 B TGMem, 0 B spill!)
    threadgroup float sA[16][34];
    threadgroup float sB[32][18];
    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_sg0 = (sg >> 1) * 8u;
    const uint c_sg0 = (sg & 1u) * 8u;
    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) * 4u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + lr;
        if (gm < M) {
            const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc)));
            sA[lr][lc + 0u] = xv.x; sA[lr][lc + 1u] = xv.y; sA[lr][lc + 2u] = xv.z; sA[lr][lc + 3u] = xv.w;
        } else {
            sA[lr][lc + 0u] = 0.0f; sA[lr][lc + 1u] = 0.0f; sA[lr][lc + 2u] = 0.0f; sA[lr][lc + 3u] = 0.0f;
        }

        const uint gn = n0 + lr;
        if (gn < N) {
            const float4 wv = *(const device float4*)(w_fp32 + size_t(gn) * size_t(K) + size_t(k0 + lc));
            sB[lc + 0u][lr] = wv.x; sB[lc + 1u][lr] = wv.y; sB[lc + 2u][lr] = wv.z; sB[lc + 3u][lr] = wv.w;
        } else {
            sB[lc + 0u][lr] = 0.0f; sB[lc + 1u][lr] = 0.0f; sB[lc + 2u][lr] = 0.0f; sB[lc + 3u][lr] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_matrix<float, 8, 8> mA, mB;
            simdgroup_load(mA, &sA[r_sg0][kk], 34);
            simdgroup_load(mB, &sB[kk][c_sg0], 18);
            simdgroup_multiply_accumulate(acc, mA, mB, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sA[r_sg0][c_sg0], 34);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16u) {
        const uint gn = n0 + lane;
        if (gn < N) {
            for (uint r = sg; r < 16u; r += 4u) {
                const uint gm = m0 + r;
                if (gm < M) {
                    logits[size_t(gm) * size_t(N) + size_t(gn)] = sA[r][lane];
                }
            }
        }
    }

    threadgroup uint is_last_arr[1];
    threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&done[tgid.y], 1u, memory_order_acq_rel, mem_flags::mem_device);
        is_last_arr[0] = (prev + 1u == tgs_per_tile) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_acquire, thread_scope_device);
    if (is_last_arr[0] == 0u) return;

    const uint r_end = min(m0 + 16u, M);
    for (uint row = m0 + sg; row < r_end; row += 4u) {
        const bool use_vl = (P.has_vl_bias != 0u) && (image_mask[row] != 0u);
        p8_f2b_sg_topk_row(logits + size_t(row) * size_t(N), bias, bias_vl, use_vl, out_idx, out_w, P, row, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&done[tgid.y], 0u, memory_order_relaxed, mem_flags::mem_device);
    }
}

kernel void p8_gate_f2b_a_plus_b_32row(
    const device bfloat*                 x_bf16     [[buffer(0)]],
    const device float*                  w_fp32     [[buffer(1)]],
    const device float*                  bias       [[buffer(2)]],
    const device float*                  bias_vl    [[buffer(3)]],
    const device uint8_t*                image_mask [[buffer(4)]],
    device coherent(device) float*       logits     [[buffer(5)]],
    device coherent(device) atomic_uint* done       [[buffer(6)]],
    device int32_t*                      out_idx    [[buffer(7)]],
    device float*                        out_w      [[buffer(8)]],
    constant P8GateParams&               P          [[buffer(9)]],
    uint2                                tgid       [[threadgroup_position_in_grid]],
    uint                                 tid        [[thread_index_in_threadgroup]],
    uint                                 sg         [[simdgroup_index_in_threadgroup]],
    uint                                 lane       [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    const uint tgs_per_tile = (N + 31u) >> 5;
    if (n0 >= N || m0 >= M) return;

    // Stage A: Exact BM=32, BN=32, BK=32 float4 SGMM (8,704 B TGMem, 0 B spill!)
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
            const device bfloat* xp = x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc);
            const float4 xv0 = float4(*(const device vec<bfloat, 4>*)(xp));
            const float4 xv1 = float4(*(const device vec<bfloat, 4>*)(xp + 4u));
            sA[lr][lc + 0u] = xv0.x; sA[lr][lc + 1u] = xv0.y; sA[lr][lc + 2u] = xv0.z; sA[lr][lc + 3u] = xv0.w;
            sA[lr][lc + 4u] = xv1.x; sA[lr][lc + 5u] = xv1.y; sA[lr][lc + 6u] = xv1.z; sA[lr][lc + 7u] = xv1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sA[lr][lc + i] = 0.0f;
        }

        const uint gn = n0 + lr;
        if (gn < N) {
            const device float* wp = w_fp32 + size_t(gn) * size_t(K) + size_t(k0 + lc);
            const float4 wv0 = *(const device float4*)(wp);
            const float4 wv1 = *(const device float4*)(wp + 4u);
            sB[lc + 0u][lr] = wv0.x; sB[lc + 1u][lr] = wv0.y; sB[lc + 2u][lr] = wv0.z; sB[lc + 3u][lr] = wv0.w;
            sB[lc + 4u][lr] = wv1.x; sB[lc + 5u][lr] = wv1.y; sB[lc + 6u][lr] = wv1.z; sB[lc + 7u][lr] = wv1.w;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        const uint gm = m0 + r_sg0 + r;
        const uint gn = n0 + lane;
        if (gm < M && gn < N) {
            logits[size_t(gm) * size_t(N) + size_t(gn)] = sA[r_sg0 + r][lane];
        }
    }

    threadgroup uint is_last_arr[1];
    threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&done[tgid.y], 1u, memory_order_acq_rel, mem_flags::mem_device);
        is_last_arr[0] = (prev + 1u == tgs_per_tile) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_acquire, thread_scope_device);
    if (is_last_arr[0] == 0u) return;

    const uint r_end = min(m0 + 32u, M);
    for (uint row = m0 + sg; row < r_end; row += 4u) {
        const bool use_vl = (P.has_vl_bias != 0u) && (image_mask[row] != 0u);
        p8_f2b_sg_topk_row(logits + size_t(row) * size_t(N), bias, bias_vl, use_vl, out_idx, out_w, P, row, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_store_explicit(&done[tgid.y], 0u, memory_order_relaxed, mem_flags::mem_device);
    }
}

// ============================================================================
// 7. <15 us PURE-GPU COUNTING SORT + TileDesc EMISSION (384 Experts)
//    Zero CPU sync; emits MR4/BM16/BM32/BM48/BM64 TileDesc (reg8 pruned!)
// ============================================================================
kernel void p8_csort_zero_counts(
    device atomic_uint*         expert_counts [[buffer(0)]],
    device atomic_uint*         tile_count    [[buffer(1)]],
    constant P8CountingSortParams& P          [[buffer(2)]],
    uint                        gid           [[thread_position_in_grid]])
{
    if (gid < P.num_experts) {
        atomic_store_explicit(&expert_counts[gid], 0u, memory_order_relaxed);
    }
    if (gid == 0u) {
        atomic_store_explicit(&tile_count[0], 0u, memory_order_relaxed);
    }
}

kernel void p8_csort_histogram(
    const device int32_t*       flat_expert_ids [[buffer(0)]],
    device atomic_uint*         expert_counts   [[buffer(1)]],
    constant P8CountingSortParams& P            [[buffer(2)]],
    uint                        tgid            [[threadgroup_position_in_grid]],
    uint                        n_tgs           [[threadgroups_per_grid]],
    uint                        tid             [[thread_index_in_threadgroup]])
{
    // TG-local 384-bin histogram (1.5 KiB) -> single global atomic merge per bin!
    threadgroup atomic_uint tg_hist[384];
    for (uint e = tid; e < 384u; e += 256u) {
        atomic_store_explicit(&tg_hist[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = P.num_routes;
    const uint stride = n_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < total; i += stride) {
        const uint e = uint(flat_expert_ids[i]);
        if (e < P.num_experts) {
            atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < P.num_experts; e += 256u) {
        const uint c = atomic_load_explicit(&tg_hist[e], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&expert_counts[e], c, memory_order_relaxed);
        }
    }
}

kernel void p8_csort_prefix_scan_and_tiles(
    const device uint32_t*      expert_counts  [[buffer(0)]],
    device uint32_t*            expert_offsets [[buffer(1)]],
    device atomic_uint*         expert_cursors [[buffer(2)]],
    device TileDesc*            tile_descs     [[buffer(3)]],
    device atomic_uint*         tile_count     [[buffer(4)]],
    constant P8CountingSortParams& P           [[buffer(5)]],
    uint                        tid            [[thread_index_in_threadgroup]],
    uint                        sg             [[simdgroup_index_in_threadgroup]],
    uint                        lane           [[thread_index_in_simdgroup]])
{
    // 1 TG of 384 threads (12 SGs) -> exact exclusive scan of 384 bins in < 2 us!
    threadgroup uint sg_totals[16];
    const uint c = (tid < P.num_experts) ? expert_counts[tid] : 0u;
    const uint local_excl = simd_prefix_exclusive_sum(c);
    const uint sg_sum = simd_sum(c);
    if (lane == 0u) sg_totals[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint v = (lane < 12u) ? sg_totals[lane] : 0u;
        const uint prefix = simd_prefix_exclusive_sum(v);
        const uint total_sum = simd_sum(v);
        if (lane < 12u) sg_totals[lane] = prefix;
        if (lane == 0u) {
            expert_offsets[P.num_experts] = total_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < P.num_experts) {
        const uint off = sg_totals[sg] + local_excl;
        expert_offsets[tid] = off;
        atomic_store_explicit(&expert_cursors[tid], off, memory_order_relaxed);

        // Emit specialized TileDesc buckets (MR4/BM16/BM32/BM48/BM64; reg8 pruned!)
        if (c > 0u) {
            uint16_t bm_mode;
            uint32_t bm_rows;
            if (c <= 4u) {
                bm_mode = 0u; bm_rows = 4u;
            } else if (c <= 16u) {
                bm_mode = 1u; bm_rows = 16u;
            } else if (c <= 32u) {
                bm_mode = 2u; bm_rows = 32u;
            } else if (c <= 48u) {
                bm_mode = 3u; bm_rows = 48u;
            } else {
                bm_mode = 4u; bm_rows = 64u;
            }
            const uint n_m_tiles = (c + bm_rows - 1u) / bm_rows;
            const uint base_tile = atomic_fetch_add_explicit(&tile_count[0], n_m_tiles, memory_order_relaxed);
            for (uint mt = 0u; mt < n_m_tiles; ++mt) {
                const uint dst = base_tile + mt;
                if (dst < P.max_tiles) {
                    const uint r_start = mt * bm_rows;
                    const uint r_len = min(bm_rows, c - r_start);
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = uint16_t(r_len);
                    td.nt_idx    = uint16_t(mt);
                    td.bm_mode   = bm_mode;
                    td.row_start = off + r_start;
                    td._pad      = 0u;
                    tile_descs[dst] = td;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint tc = atomic_load_explicit(&tile_count[0], memory_order_relaxed);
        if (tc > P.max_tiles) {
            atomic_store_explicit(&tile_count[0], P.max_tiles, memory_order_relaxed);
        }
    }
}

kernel void p8_csort_scatter(
    const device int32_t*       flat_expert_ids   [[buffer(0)]],
    const device float*         flat_weights      [[buffer(1)]],
    device atomic_uint*         expert_cursors    [[buffer(2)]],
    device int32_t*             sorted_order      [[buffer(3)]],
    device int32_t*             inverse_order     [[buffer(4)]],
    device int32_t*             sorted_expert_ids [[buffer(5)]],
    device int32_t*             sorted_tok_ids    [[buffer(6)]],
    device float*               sorted_weights    [[buffer(7)]],
    constant P8CountingSortParams& P              [[buffer(8)]],
    uint                        gid               [[thread_position_in_grid]])
{
    if (gid >= P.num_routes) return;
    const int32_t e = flat_expert_ids[gid];
    if (e < 0 || uint(e) >= P.num_experts) return;
    const uint pos = atomic_fetch_add_explicit(&expert_cursors[uint(e)], 1u, memory_order_relaxed);
    sorted_order[pos]      = int32_t(gid);
    inverse_order[gid]     = int32_t(pos);
    sorted_expert_ids[pos] = e;
    sorted_tok_ids[pos]    = int32_t(gid / P.topk);
    sorted_weights[pos]    = flat_weights[gid];
}

// 2-Kernel L1-Cached Transposed uint16 32-TG Zero-Global-Atomic Counting Sort + TileDesc (< 15 us!)
//   - tg_counts_u16[384][32] (24 KiB, L1/L2 cached, 1 single 64-byte cacheline per expert!)
//   - Pass 1 (32 TGs x 384 thr): 0-loop init, 2 routes/thr @ 4K, 1 store/thr.
//   - Pass 2 (32 TGs x 384 thr): 1 L1-cached 64B load (ushort4 x 8), 12-SG SIMD scan,
//                                TG 0 writes offsets+TileDesc, all 32 TGs scatter with TG-local cursors!
kernel void p8_csort_hist_32tg_u16(
    const device int32_t*          flat_expert_ids [[buffer(0)]],
    device ushort*                 tg_counts_u16   [[buffer(1)]], // [384 * 32] transposed!
    device atomic_uint*            tile_count      [[buffer(2)]],
    constant P8CountingSortParams& P               [[buffer(3)]],
    uint                           tgid            [[threadgroup_position_in_grid]],
    uint                           tid             [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[384];
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    if (tgid == 0u && tid == 0u) {
        atomic_store_explicit(&tile_count[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = (P.num_routes + 31u) >> 5;
    const uint beg = tgid * chunk;
    const uint end = min(beg + chunk, P.num_routes);
    for (uint i = beg + tid; i < end; i += 384u) {
        const uint e = uint(flat_expert_ids[i]);
        if (e < 384u) {
            atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tg_counts_u16[tid * 32u + tgid] = ushort(atomic_load_explicit(&tg_hist[tid], memory_order_relaxed));
}

kernel void p8_csort_scan_scatter_32tg_u16(
    const device int32_t*          flat_expert_ids   [[buffer(0)]],
    const device float*            flat_weights      [[buffer(1)]],
    const device ushort*           tg_counts_u16     [[buffer(2)]], // [384 * 32] transposed!
    device uint32_t*               expert_offsets    [[buffer(3)]], // [385]
    device int32_t*                sorted_order      [[buffer(4)]],
    device int32_t*                inverse_order     [[buffer(5)]],
    device int32_t*                sorted_expert_ids [[buffer(6)]],
    device int32_t*                sorted_tok_ids    [[buffer(7)]],
    device float*                  sorted_weights    [[buffer(8)]],
    device TileDesc*               tile_descs        [[buffer(9)]],
    device atomic_uint*            tile_count        [[buffer(10)]],
    constant P8CountingSortParams& P                 [[buffer(11)]],
    uint                           tgid              [[threadgroup_position_in_grid]],
    uint                           tid               [[thread_index_in_threadgroup]],
    uint                           sg                [[simdgroup_index_in_threadgroup]],
    uint                           lane              [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint my_cursors[384];
    threadgroup uint        sg_totals[16];

    // ONE single L1-cached 64-byte cacheline load (ushort4 x 8 = 32 uint16s)!
    const device ushort4* crow = reinterpret_cast<const device ushort4*>(tg_counts_u16 + tid * 32u);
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
        if (tgid == 0u && lane == 0u) expert_offsets[384u] = all_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint global_off = sg_totals[sg] + local_excl;
    atomic_store_explicit(&my_cursors[tid], global_off + prefix_before_me, memory_order_relaxed);

    if (tgid == 0u) {
        expert_offsets[tid] = global_off;
        if (total_e > 0u) {
            uint16_t bm_mode;
            uint32_t bm_rows;
            if (total_e <= 4u)       { bm_mode = 0u; bm_rows = 4u;  }
            else if (total_e <= 16u) { bm_mode = 1u; bm_rows = 16u; }
            else if (total_e <= 32u) { bm_mode = 2u; bm_rows = 32u; }
            else if (total_e <= 48u) { bm_mode = 3u; bm_rows = 48u; }
            else                     { bm_mode = 4u; bm_rows = 64u; }
            const uint n_m_tiles = (total_e + bm_rows - 1u) / bm_rows;
            const uint base_tile = atomic_fetch_add_explicit(&tile_count[0], n_m_tiles, memory_order_relaxed);
            for (uint mt = 0u; mt < n_m_tiles; ++mt) {
                const uint dst = base_tile + mt;
                if (dst < P.max_tiles) {
                    const uint r_start = mt * bm_rows;
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = uint16_t(min(bm_rows, total_e - r_start));
                    td.nt_idx    = uint16_t(mt);
                    td.bm_mode   = bm_mode;
                    td.row_start = global_off + r_start;
                    td._pad      = 0u;
                    tile_descs[dst] = td;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tgid == 0u && tid == 0u) {
        const uint tc = atomic_load_explicit(&tile_count[0], memory_order_relaxed);
        if (tc > P.max_tiles) {
            atomic_store_explicit(&tile_count[0], P.max_tiles, memory_order_relaxed);
        }
    }

    const uint chunk = (P.num_routes + 31u) >> 5;
    const uint beg = tgid * chunk;
    const uint end = min(beg + chunk, P.num_routes);
    for (uint i = beg + tid; i < end; i += 384u) {
        const int32_t e = flat_expert_ids[i];
        if (e < 0 || uint(e) >= P.num_experts || uint(e) >= 384u) continue;
        const uint pos = atomic_fetch_add_explicit(&my_cursors[uint(e)], 1u, memory_order_relaxed);
        sorted_order[pos]      = int32_t(i);
        inverse_order[i]       = int32_t(pos);
        sorted_expert_ids[pos] = e;
        sorted_tok_ids[pos]    = int32_t(i / P.topk);
        sorted_weights[pos]    = flat_weights[i];
    }
}

// ============================================================================
// 8. NATIVE MultiSeqMeta BOUNDARY-ISOLATED PREFILL KERNELS (Replaces packed.py)
//    Directly consumes canonical v41_metal41_abi.h::MultiSeqMeta (36,736 B)!
// ============================================================================

// 8A: Boundary-Isolated GPU NgramHash (2-gram, 3-gram, 4-gram; 24 heads/layer)
//     Strict per-seq isolation, private engram_hist[slot][3], & image_mask resets!
kernel void p8_multiseq_ngram_hash(
    const device int32_t*          tok_ids     [[buffer(0)]],
    const device uint8_t*          img_mask    [[buffer(1)]],
    const device MultiSeqMeta&     meta        [[buffer(2)]],
    const device int64_t*          engram_hist [[buffer(3)]], // [256 * 3]
    const device uint32_t*         token_map   [[buffer(4)]], // [vocab_size]
    const device uint64_t*         head_mults  [[buffer(5)]], // [4] when mults_stride==0 (canonical engram.py), or [24 * 4] when mults_stride==4
    const device uint32_t*         head_mods   [[buffer(6)]], // [24]
    const device uint32_t*         head_offs   [[buffer(7)]], // [24]
    device uint32_t*               out_hashes  [[buffer(8)]], // [M * 24]
    constant P8MultiSeqNgramParams& P          [[buffer(9)]],
    uint2                          gid         [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint i = gid.y;
    if (h >= P.n_heads_total || i >= meta.total_tokens) return;

    const uint s = uint(meta.seq_id[i]);
    const uint local_t = uint(meta.tok_in_seq[i]);
    const uint slot = uint(meta.slot_id[s]);
    const int32_t start_pos = meta.seq_start_pos[s];
    const uint ngram_n = 2u + (h / 8u); // 0..7: 2-gram, 8..15: 3-gram, 16..23: 4-gram

    uint64_t vals[4];
    bool broken = false;
    for (uint d = 0u; d < ngram_n; ++d) {
        if (broken) {
            vals[d] = uint64_t(P.pad_id);
            continue;
        }
        if (d <= local_t) {
            const uint idx = i - d;
            if (P.has_image_mask != 0u && img_mask[idx] != 0u) {
                vals[d] = uint64_t(P.pad_id);
                broken = true;
            } else {
                const int32_t raw = tok_ids[idx];
                const uint32_t clamped = (raw < 0 || uint32_t(raw) >= P.vocab_size)
                                             ? P.pad_id
                                             : uint32_t(raw);
                vals[d] = uint64_t(token_map[clamped]);
            }
        } else {
            const uint back = d - local_t; // 1, 2, or 3
            if (back <= kEngramHistoryDepth && start_pos >= int32_t(back)) {
                const int64_t hv = engram_hist[slot * kEngramHistoryDepth + (kEngramHistoryDepth - back)];
                if (hv < 0) {
                    vals[d] = uint64_t(P.pad_id);
                    broken = true;
                } else {
                    vals[d] = uint64_t(hv);
                }
            } else {
                vals[d] = uint64_t(P.pad_id);
                broken = true;
            }
        }
    }

    // Exact signed int64 wrapping multiply-XOR + Python/NumPy floor-mod matching engram.py!
    // P.mults_stride == 0 -> shared mults[4] (canonical engram.py); 4 -> per-head head_mults[24*4].
    const uint mult_base = h * P.mults_stride;
    uint64_t acc_u = 0ULL;
    for (uint d = 0u; d < ngram_n; ++d) {
        acc_u ^= (vals[d] * head_mults[mult_base + d]);
    }
    const int64_t s_acc = as_type<int64_t>(acc_u);
    const uint32_t mod_u = head_mods[h];
    if (mod_u == 0u) {
        out_hashes[size_t(i) * size_t(P.n_heads_total) + size_t(h)] = head_offs[h];
        return;
    }
    const int64_t s_mod = int64_t(mod_u);
    int64_t rem = s_acc % s_mod;
    if (rem < 0LL) rem += s_mod;
    uint32_t out_row = head_offs[h] + uint32_t(rem);
    if (P._pad0 > 0u) {
        out_row = min(out_row, P._pad0 - 1u);
    }
    out_hashes[size_t(i) * size_t(P.n_heads_total) + size_t(h)] = out_row;
}

// 8B: Boundary-Isolated Private Layer-0 Slot-6 engram_hist[slot][3] Carry Update
kernel void p8_multiseq_update_engram_hist(
    const device int32_t*           tok_ids     [[buffer(0)]],
    const device uint8_t*           img_mask    [[buffer(1)]],
    const device MultiSeqMeta&      meta        [[buffer(2)]],
    const device uint32_t*          token_map   [[buffer(3)]],
    device int64_t*                 engram_hist [[buffer(4)]], // [256 * 3]
    constant P8MultiSeqNgramParams& P           [[buffer(5)]],
    uint                            s           [[thread_position_in_grid]])
{
    if (s >= meta.num_seqs || s >= kMaxBatch) return;
    const uint slot = uint(meta.slot_id[s]);
    const uint mb_eh = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
    if (slot >= mb_eh) return;
    const uint base = meta.seq_offset[s];
    const uint len  = meta.seq_len[s];
    if (len == 0u) return;

    int64_t prev[3];
    prev[0] = engram_hist[slot * 3u + 0u];
    prev[1] = engram_hist[slot * 3u + 1u];
    prev[2] = engram_hist[slot * 3u + 2u];

    int64_t next_h[3];
    // For k = 0,1,2 -> slot index k corresponds to offset (len - 3 + k)
    for (uint k = 0u; k < 3u; ++k) {
        const uint back = 3u - k; // 3, 2, 1 tokens back from end of chunk
        if (back <= len) {
            const uint idx = base + len - back;
            if (P.has_image_mask != 0u && img_mask[idx] != 0u) {
                next_h[k] = -1LL;
            } else {
                const int32_t raw = tok_ids[idx];
                const uint32_t clamped = (raw < 0 || uint32_t(raw) >= P.vocab_size)
                                             ? P.pad_id
                                             : uint32_t(raw);
                next_h[k] = int64_t(token_map[clamped]);
            }
        } else {
            const uint from_prev = 3u - (back - len);
            next_h[k] = prev[from_prev];
        }
    }
    engram_hist[slot * 3u + 0u] = next_h[0];
    engram_hist[slot * 3u + 1u] = next_h[1];
    engram_hist[slot * 3u + 2u] = next_h[2];
}

// 8C: Boundary-Isolated Per-Sequence FP32 Compressor (ratio=2, Private Odd-Token Flush)
kernel void p8_multiseq_compressor_r2(
    const device float*            kv_in        [[buffer(0)]],
    const device float*            gate_in      [[buffer(1)]],
    const device MultiSeqMeta&     meta         [[buffer(2)]],
    device float*                  partial_kv   [[buffer(3)]], // [256, head_dim]
    device float*                  partial_gate [[buffer(4)]], // [256, head_dim]
    device float*                  comp_kv_out  [[buffer(5)]], // [256, max_comp_rows, head_dim]
    constant P8MultiSeqCompParams& P            [[buffer(6)]],
    uint2                          gid          [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= P.head_dim || s >= meta.num_seqs || s >= kMaxBatch) return;

    const uint slot      = uint(meta.slot_id[s]);
    const uint base      = meta.seq_offset[s];
    const uint len       = meta.seq_len[s];
    const int32_t sp_raw = meta.seq_start_pos[s];
    const uint kv_src_val = P.kv_src_idx & 0xFFFFu;
    const uint mb_cp = ((P.kv_src_idx >> 16) != 0u && (P.kv_src_idx >> 16) <= kMaxBatch) ? (P.kv_src_idx >> 16) : kMaxBatch;
    if (slot >= mb_cp || sp_raw < 0) return;
    const uint start_pos = uint(sp_raw);
    const uint HD        = P.head_dim;

    const bool use_statepool_layout = ((P.ratio & (1u << 16)) != 0u);
    const bool chunk_relative_out   = ((P.ratio & (1u << 17)) != 0u);
    if (use_statepool_layout && kv_src_val >= kNumRatio2SrcLayers) return;
    const size_t part_off = use_statepool_layout
        ? ((size_t(slot) * size_t(kNumRatio2SrcLayers) + size_t(kv_src_val)) * size_t(HD) + size_t(d))
        : (size_t(slot) * size_t(HD) + size_t(d));

    bool has_prev = ((start_pos & 1u) != 0u);
    float prev_kv = has_prev ? partial_kv[part_off] : 0.0f;
    float prev_g  = has_prev ? partial_gate[part_off] : 0.0f;

    uint out_row = chunk_relative_out ? 0u : (start_pos >> 1);
    for (uint t = 0u; t < len; ++t) {
        const float cur_kv = kv_in[size_t(base + t) * size_t(HD) + size_t(d)];
        const float cur_g  = gate_in[size_t(base + t) * size_t(HD) + size_t(d)];
        if (!has_prev) {
            prev_kv = cur_kv;
            prev_g  = cur_g;
            has_prev = true;
        } else {
            const float m = max(prev_g, cur_g);
            const float w0 = metal::precise::exp(prev_g - m);
            const float w1 = metal::precise::exp(cur_g - m);
            const float inv = 1.0f / (w0 + w1);
            const size_t dst_row = chunk_relative_out
                ? (size_t(base) + size_t(out_row))
                : (size_t(slot) * size_t(P.max_comp_rows) + size_t(out_row));
            comp_kv_out[dst_row * size_t(HD) + size_t(d)] =
                (w0 * prev_kv + w1 * cur_kv) * inv;
            out_row++;
            has_prev = false;
        }
    }
    if (has_prev) {
        partial_kv[part_off]   = prev_kv;
        partial_gate[part_off] = prev_g;
    }
}

// 8D-1: Boundary-Isolated SWA-128 Attention with Prior-Chunk win_ring Reads (READ-ONLY on win_ring!)
//       Supports BOTH canonical win_ring[40][256][128][528 B] (FP8 E4M3FN + UE8M0, P.win_ring_fp8 != 0)
//       AND BF16 [256][128][HD] (P.win_ring_fp8 == 0).
//       Zero read-write hazard: win_ring updates run in p8_multiseq_write_winring AFTER this kernel!
static inline float p8_swa_load_kv(
    const device bfloat*   KV,
    const device uint8_t*  win_ring,
    uint                   abs_k,
    uint                   start_pos,
    uint                   base,
    uint                   slot,
    uint                   d,
    constant P8MultiSeqSwaParams& P)
{
    const uint HD = P.head_dim;
    if (abs_k >= start_pos) {
        return float(KV[size_t(base + (abs_k - start_pos)) * size_t(HD) + size_t(d)]);
    }
    const uint ring_slot = abs_k & (kWinSize - 1u);
    const uint mb_swa = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
    if (P.win_ring_fp8 != 0u) {
        const uint mb = (P.max_batch > 0u && P.max_batch <= kMaxBatch) ? P.max_batch : kMaxBatch;
        if (slot >= mb) return 0.0f;
        const size_t row_byte =
            ((size_t(P.layer_idx) * size_t(mb_swa) + size_t(slot)) * size_t(kWinSize) + size_t(ring_slot))
            * size_t(kWinRowBytes);
        const uint8_t fp8_b = win_ring[row_byte + size_t(d)];
        const uint8_t sc_b  = win_ring[row_byte + size_t(kHeadDim) + size_t(d >> 5)];
        return float(bfloat(p8_fp8_e4m3fn_to_float(fp8_b) * v41_ue8m0_to_f32(sc_b)));
    } else {
        const device bfloat* wr_bf = reinterpret_cast<const device bfloat*>(win_ring);
        return float(wr_bf[(size_t(slot) * size_t(kWinSize) + size_t(ring_slot)) * size_t(HD) + size_t(d)]);
    }
}

kernel void p8_multiseq_swa128_winring(
    const device bfloat*          Q        [[buffer(0)]],
    const device bfloat*          KV       [[buffer(1)]],
    const device MultiSeqMeta&    meta     [[buffer(2)]],
    device bfloat*                O        [[buffer(3)]],
    const device uint8_t*         win_ring [[buffer(4)]], // canonical [40][256][128][528 B] or BF16 [256][128][HD]
    constant P8MultiSeqSwaParams& P        [[buffer(5)]],
    uint2                         gid      [[thread_position_in_grid]],
    uint                          tid      [[thread_index_in_threadgroup]],
    uint2                         tpg      [[threads_per_threadgroup]])
{
    // Bank-conflict-free 16,384 B TGMem score cache (<= 16 KiB, 0 B stack spill, 1x QK pass!).
    // Each SIMDgroup of 32 heads executes in a uniform phase so tpg.x up to 64+ stays <= 16 KiB!
    threadgroup float scores_tg[kWinSize][32];

    const uint h = gid.x;
    const uint i = gid.y;
    bool active = false;
    uint local_t = 0u, slot = 0u, start_pos = 0u, base = 0u;
    if (h < P.n_heads && i < meta.total_tokens && i < kMaxPrefillChunk &&
        P.window_size > 0u && P.window_size <= kWinSize) {
        const uint s = uint(meta.seq_id[i]);
        if (s < kMaxBatch) {
            const uint sl = uint(meta.slot_id[s]);
            const int32_t sp_raw = meta.seq_start_pos[s];
            const uint mb_s1 = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
            if (sl < mb_s1 && sp_raw >= 0) {
                local_t   = uint(meta.tok_in_seq[i]);
                slot      = sl;
                start_pos = uint(sp_raw);
                base      = meta.seq_offset[s];
                active    = true;
            }
        }
    }

    const uint HD    = P.head_dim;
    const uint n_sgs = (tpg.x * tpg.y + 31u) >> 5;
    const uint my_sg = tid >> 5;
    const uint lane  = tid & 31u;

    for (uint sg_phase = 0u; sg_phase < n_sgs; ++sg_phase) {
        if (active && my_sg == sg_phase) {
            // Full causal sliding window across prior-chunk win_ring + current chunk!
            const uint abs_pos = start_pos + local_t;
            const uint abs_win_start = (abs_pos >= (P.window_size - 1u)) ? (abs_pos - (P.window_size - 1u)) : 0u;
            const uint n_win = abs_pos - abs_win_start + 1u;

            const device bfloat* q_ptr = Q + (size_t(i) * size_t(P.n_heads) + size_t(h)) * size_t(HD);
            device bfloat* o_ptr = O + (size_t(i) * size_t(P.n_heads) + size_t(h)) * size_t(HD);

            // Pass 1 (single 1x QK pass!): exact QK dot products cached in bank-conflict-free scores_tg[j][lane]
            float m_max = -1e30f;
            for (uint j = 0u; j < n_win; ++j) {
                const uint abs_k = abs_win_start + j;
                float dp = 0.0f;
                for (uint d = 0u; d < HD; ++d) {
                    const float kv_v = p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d, P);
                    dp = fma(float(q_ptr[d]), kv_v, dp);
                }
                const float sc = dp * P.scale;
                scores_tg[j][lane] = sc;
                m_max = max(m_max, sc);
            }

            // Pass 1b (single 1x exp pass!): exact bfloat(exp(sc - m_max)) probabilities & denom
            float denom = 0.0f;
            for (uint j = 0u; j < n_win; ++j) {
                const float p = float(bfloat(metal::precise::exp(scores_tg[j][lane] - m_max)));
                scores_tg[j][lane] = p;
                denom += p;
            }
            const float inv_d = 1.0f / denom;

            // Pass 2: 16-dim register-tiled PV accumulation using cached p (0 QK recomputation, 0 B spill!)
            for (uint d0 = 0u; d0 < HD; d0 += 16u) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;
                for (uint j = 0u; j < n_win; ++j) {
                    const uint abs_k = abs_win_start + j;
                    const float p = scores_tg[j][lane];
                    if (d0 +  0u < HD) a0  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  0u, P), a0);
                    if (d0 +  1u < HD) a1  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  1u, P), a1);
                    if (d0 +  2u < HD) a2  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  2u, P), a2);
                    if (d0 +  3u < HD) a3  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  3u, P), a3);
                    if (d0 +  4u < HD) a4  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  4u, P), a4);
                    if (d0 +  5u < HD) a5  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  5u, P), a5);
                    if (d0 +  6u < HD) a6  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  6u, P), a6);
                    if (d0 +  7u < HD) a7  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  7u, P), a7);
                    if (d0 +  8u < HD) a8  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  8u, P), a8);
                    if (d0 +  9u < HD) a9  = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 +  9u, P), a9);
                    if (d0 + 10u < HD) a10 = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 + 10u, P), a10);
                    if (d0 + 11u < HD) a11 = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 + 11u, P), a11);
                    if (d0 + 12u < HD) a12 = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 + 12u, P), a12);
                    if (d0 + 13u < HD) a13 = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 + 13u, P), a13);
                    if (d0 + 14u < HD) a14 = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 + 14u, P), a14);
                    if (d0 + 15u < HD) a15 = fma(p, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d0 + 15u, P), a15);
                }
                if (d0 +  0u < HD) o_ptr[d0 +  0u] = bfloat(a0  * inv_d);
                if (d0 +  1u < HD) o_ptr[d0 +  1u] = bfloat(a1  * inv_d);
                if (d0 +  2u < HD) o_ptr[d0 +  2u] = bfloat(a2  * inv_d);
                if (d0 +  3u < HD) o_ptr[d0 +  3u] = bfloat(a3  * inv_d);
                if (d0 +  4u < HD) o_ptr[d0 +  4u] = bfloat(a4  * inv_d);
                if (d0 +  5u < HD) o_ptr[d0 +  5u] = bfloat(a5  * inv_d);
                if (d0 +  6u < HD) o_ptr[d0 +  6u] = bfloat(a6  * inv_d);
                if (d0 +  7u < HD) o_ptr[d0 +  7u] = bfloat(a7  * inv_d);
                if (d0 +  8u < HD) o_ptr[d0 +  8u] = bfloat(a8  * inv_d);
                if (d0 +  9u < HD) o_ptr[d0 +  9u] = bfloat(a9  * inv_d);
                if (d0 + 10u < HD) o_ptr[d0 + 10u] = bfloat(a10 * inv_d);
                if (d0 + 11u < HD) o_ptr[d0 + 11u] = bfloat(a11 * inv_d);
                if (d0 + 12u < HD) o_ptr[d0 + 12u] = bfloat(a12 * inv_d);
                if (d0 + 13u < HD) o_ptr[d0 + 13u] = bfloat(a13 * inv_d);
                if (d0 + 14u < HD) o_ptr[d0 + 14u] = bfloat(a14 * inv_d);
                if (d0 + 15u < HD) o_ptr[d0 + 15u] = bfloat(a15 * inv_d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 8D-2: Circular win_ring Write Pass (Dispatched AFTER p8_multiseq_swa128_winring -> ZERO hazard!)
//       MANDATORY RACE GUARD (RT2-5): only final min(seq_len, 128) tokens write circular win_ring!
kernel void p8_multiseq_write_winring(
    const device bfloat*          KV       [[buffer(0)]],
    const device MultiSeqMeta&    meta     [[buffer(1)]],
    device uint8_t*               win_ring [[buffer(2)]], // canonical [40][256][128][528 B] or BF16 [256][128][HD]
    constant P8MultiSeqSwaParams& P        [[buffer(3)]],
    uint                          i        [[thread_position_in_grid]])
{
    if (i >= meta.total_tokens || i >= kMaxPrefillChunk) return;
    const uint s = uint(meta.seq_id[i]);
    if (s >= kMaxBatch) return;
    const uint local_t = uint(meta.tok_in_seq[i]);
    const uint seq_len = meta.seq_len[s];
    // MANDATORY RACE GUARD: prevents >128-tok parallel prefill threads from colliding on ring_slot!
    if (local_t + kWinSize < seq_len) return;

    const uint slot = uint(meta.slot_id[s]);
    const int32_t sp_raw = meta.seq_start_pos[s];
    const uint mb_wr = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
    if (slot >= mb_wr || sp_raw < 0) return;
    const uint start_pos = uint(sp_raw);
    const uint ring_slot = (start_pos + local_t) & (kWinSize - 1u);
    const uint HD = P.head_dim;
    const device bfloat* kv_row = KV + size_t(i) * size_t(HD);

    if (P.win_ring_fp8 != 0u) {
        const size_t row_byte =
            ((size_t(P.layer_idx) * size_t(mb_wr) + size_t(slot)) * size_t(kWinSize) + size_t(ring_slot))
            * size_t(kWinRowBytes);
        device uint8_t* dst_fp8 = win_ring + row_byte;
        device uint8_t* dst_sc  = win_ring + row_byte + size_t(kHeadDim);
        const uint n_groups = HD >> 5; // 16 groups of 32 for HD=512
        for (uint g = 0u; g < n_groups; ++g) {
            const uint base_d = g << 5;
            float amax = 1e-4f;
            for (uint k = 0u; k < 32u; ++k) {
                amax = max(amax, abs(float(kv_row[base_d + k])));
            }
            const int e = v41_act_scale_exp(amax);
            dst_sc[g] = uint8_t(e + 127);
            for (uint k = 0u; k < 32u; ++k) {
                dst_fp8[base_d + k] = p8_float_to_fp8_e4m3fn(float(kv_row[base_d + k]), e);
            }
        }
    } else {
        device bfloat* wr_bf = reinterpret_cast<device bfloat*>(win_ring);
        device bfloat* dst = wr_bf + (size_t(slot) * size_t(kWinSize) + size_t(ring_slot)) * size_t(HD);
        for (uint d = 0u; d < HD; ++d) {
            dst[d] = kv_row[d];
        }
    }
}

// 8E: Compact Last-Token Hidden States for Sequences with emit_logit_mask[s] != 0
kernel void p8_multiseq_emit_last_tokens(
    const device bfloat*       h_in        [[buffer(0)]], // [M, dim]
    const device MultiSeqMeta& meta        [[buffer(1)]],
    device bfloat*             h_out       [[buffer(2)]], // [num_emit, dim]
    const device uint32_t*     emit_pos    [[buffer(3)]], // [num_seqs] compact output row index (0xFFFFFFFF if skipped)
    constant uint32_t&         dim         [[buffer(4)]],
    uint2                      gid         [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= dim || s >= meta.num_seqs) return;
    if (meta.emit_logit_mask[s] == 0u) return;
    const uint out_r = emit_pos[s];
    if (out_r == 0xFFFFFFFFu) return;
    const uint len = meta.seq_len[s];
    if (len == 0u) return;
    const uint src_tok = meta.seq_offset[s] + len - 1u;
    h_out[size_t(out_r) * size_t(dim) + size_t(d)] = h_in[size_t(src_tok) * size_t(dim) + size_t(d)];
}

kernel void p8_gate_ab_bf16_fused(
    const device bfloat*                 x_bf16     [[buffer(0)]],
    const device bfloat*                 w_bf16     [[buffer(1)]],
    device coherent(device) float*       logits     [[buffer(2)]],
    device coherent(device) atomic_uint* done_cnt   [[buffer(3)]],
    const device float*                  bias       [[buffer(4)]],
    const device float*                  bias_vl    [[buffer(5)]],
    const device uint8_t*                image_mask [[buffer(6)]],
    device int32_t*                      out_idx    [[buffer(7)]],
    device float*                        out_w      [[buffer(8)]],
    constant P8GateParams&               P          [[buffer(9)]],
    uint                                 e          [[threadgroup_position_in_grid]],
    uint                                 tid        [[thread_index_in_threadgroup]],
    uint                                 sg         [[simdgroup_index_in_threadgroup]],
    uint                                 lane       [[thread_index_in_simdgroup]])
{
    const uint N = P.n_experts; // 384 (target) or 128 (MTP), <= 384
    if (e >= N) return;
    const uint K = P.d_dim;
    const device bfloat* wp = w_bf16 + size_t(e) * size_t(K);

    // Stage A: exact in-register BF16->FP32 widen (0 ULP), contract(off) + acc += dot()
    float acc = 0.0f;
    for (uint k = tid * 4u; k < K; k += 512u) {
        const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + k));
        const float4 wv = float4(*(const device vec<bfloat, 4>*)(wp + k));
        acc += dot(xv, wv);
    }
    acc = simd_sum(acc);
    threadgroup float sg_red[4];
    if (lane == 0u) sg_red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        logits[e] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    }
    // Uniform device barrier BEFORE release atomic increment (UP2-P1 / RT1-D4-16).
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup uint is_winner[1];
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(
            done_cnt, 1u, memory_order_acq_rel, mem_flags::mem_device);
        is_winner[0] = ((prev + 1u) == N) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_winner[0] == 0u) return;

    // Uniform device+threadgroup barrier AFTER acquire before reading all N logits.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        // Winning-TG resets per-layer 128B-isolated done_cnt[l] = 0 for next step.
        atomic_store_explicit(done_cnt, 0u, memory_order_relaxed, mem_flags::mem_device);
    }

    // Stage B: 100% parity with p8_gate_fp32_topk (p8:1176-1295, including norm_ref_topk)
    const uint topk = min(P.topk, 16u);
    const uint ref_topk = min(max(P.norm_ref_topk, topk), 16u);
    const float inv_temp = (P.gate_temp != 0.0f) ? (1.0f / P.gate_temp) : 1.0f;
    const bool use_vl = (P.has_vl_bias != 0u) && (image_mask[0] != 0u);

    threadgroup float tg_scores[384];
    threadgroup float tg_keys[384];
    threadgroup float sg_red_sum[4];
    threadgroup int   sg_idx[4];

    float rmax_local = -INFINITY;
    for (uint ex = tid; ex < N; ex += 128u) {
        const float raw = logits[ex] * inv_temp;
        tg_scores[ex] = raw;
        rmax_local = max(rmax_local, raw);
    }

    if (P.score_func == kGateScoreSoftmax) {
        float smax = simd_max(rmax_local);
        if (lane == 0u) sg_red[sg] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rmax = max(max(sg_red[0], sg_red[1]), max(sg_red[2], sg_red[3]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_local = 0.0f;
        for (uint ex = tid; ex < N; ex += 128u) {
            const float ev = metal::precise::exp(tg_scores[ex] - rmax);
            tg_scores[ex] = ev;
            sum_local += ev;
        }
        float ssum = simd_sum(sum_local);
        if (lane == 0u) sg_red_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_sum = 1.0f / (sg_red_sum[0] + sg_red_sum[1] + sg_red_sum[2] + sg_red_sum[3]);
        for (uint ex = tid; ex < N; ex += 128u) {
            const float sc = tg_scores[ex] * inv_sum;
            tg_scores[ex] = sc;
            tg_keys[ex] = sc + (use_vl ? bias_vl[ex] : bias[ex]);
        }
    } else if (P.score_func == kGateScoreSigmoid) {
        for (uint ex = tid; ex < N; ex += 128u) {
            const float raw = tg_scores[ex];
            const float sc = 1.0f / (1.0f + metal::precise::exp(-raw));
            tg_scores[ex] = sc;
            tg_keys[ex] = sc + (use_vl ? bias_vl[ex] : bias[ex]);
        }
    } else {
        // kGateScoreSqrtSoftplus: sqrt(logaddexp(raw, 0))
        for (uint ex = tid; ex < N; ex += 128u) {
            const float raw = tg_scores[ex];
            float sp;
            if (raw > 20.0f) {
                sp = raw;
            } else if (raw < -20.0f) {
                sp = metal::precise::exp(raw);
            } else {
                sp = metal::precise::log(1.0f + metal::precise::exp(raw));
            }
            const float sc = metal::precise::sqrt(max(sp, 0.0f));
            tg_scores[ex] = sc;
            tg_keys[ex] = sc + (use_vl ? bias_vl[ex] : bias[ex]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup int32_t chosen_idx[16];
    threadgroup float   chosen_w[16];

    for (uint k = 0u; k < ref_topk; ++k) {
        float best_v = -INFINITY;
        int   best_i = 0x7FFFFFFF;
        for (uint ex = tid; ex < N; ex += 128u) {
            const float v = tg_keys[ex];
            const int ei = int(ex);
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
        if (lane == 0u) {
            sg_red[sg] = best_v;
            sg_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sg_red[0];
            int   gi = sg_idx[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (sg_red[s] > gv || (sg_red[s] == gv && sg_idx[s] < gi)) {
                    gv = sg_red[s];
                    gi = sg_idx[s];
                }
            }
            if (gi == 0x7FFFFFFF || gi < 0 || uint(gi) >= N) {
                gi = 0;
            }
            chosen_idx[k] = int32_t(gi);
            chosen_w[k]   = tg_scores[gi];
            tg_keys[gi]   = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (uint k = 0u; k < ref_topk; ++k) wsum += chosen_w[k];
        const float norm_scale = (P.norm_topk_prob != 0u && ref_topk > 1u)
                                     ? (P.route_scale / (wsum + P.norm_eps))
                                     : P.route_scale;
        for (uint k = 0u; k < topk; ++k) {
            out_idx[k] = chosen_idx[k];
            out_w[k]   = chosen_w[k] * norm_scale;
        }
    }
}

// ============================================================================
// RESTORED UP1..UP3 KERNELS (DEV-01B: 26 kernels, 0 spill, <= 16 KiB TGMem)
// ============================================================================

// 1. UP1-P09: 3-Slice Ozaki mHC K1 (b16xb16 -> f32 NAX, 7.00 KiB TGMem)
kernel void p8_mhc_k1_nax_oz3(
    const device bfloat*   h_old    [[buffer(0)]],
    const device bfloat*   sub_in   [[buffer(1)]],
    const device float*    post_in  [[buffer(2)]],
    const device float*    comb_in  [[buffer(3)]],
    const device float*    pre_in   [[buffer(4)]],
    const device bfloat*   fn_oz3   [[buffer(5)]],
    device bfloat*         h_new    [[buffer(6)]],
    device bfloat*         pre_out  [[buffer(7)]],
    device float*          partial  [[buffer(8)]],
    constant P8MhcParams&  P        [[buffer(9)]],
    uint2                  tgid     [[threadgroup_position_in_grid]],
    uint                   tid      [[thread_index_in_threadgroup]],
    uint                   sg       [[simdgroup_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]])
{
    constexpr int D = int(kDim);
    constexpr size_t kFnPlaneElems = 24ul * 4ul * size_t(D);
    const int M = int(P.m_rows);
    const int BD = kMhcBd;
    const int RM_STEP = kMhcRmStep;
    const int N_TILES = int(P.n_tiles);
    const int tg_m = int(tgid.x);
    const int tg_d = int(tgid.y);
    const int d_base = tg_d * BD;

    threadgroup float tg_pre[32][4];
    threadgroup float tg_post[32][4];
    threadgroup float tg_comb[32][16];
    threadgroup bfloat tg_hn4[4][32][32]; // 8,192 B (eliminates hn_v[2][4] register spill!)
    threadgroup union {
        bfloat fn[32][32];                // 2,048 B
        float  out[32][32];               // 4,096 B
    } tg_work;                            // Total = 15,360 B <= 16,384 B!

    const int d4 = int(lane & 7u) * 4;
    const int r4 = int(lane >> 3);
    const int r_sg0 = int(sg) * 8;

    if ((P.flags & 8u) != 0u) {
        for (int rstep = 0; rstep < RM_STEP; rstep += 32) {
            const int r0 = tg_m * RM_STEP + rstep;
            if (r0 >= M) break;
            if (tid < 128u) {
                const int r = int(tid >> 2);
                const int c = int(tid & 3u);
                const int gr = r0 + r;
                tg_pre[r][c] = (gr < M) ? pre_in[gr * 4 + c] : 0.0f;
                if (kMhcPost) tg_post[r][c] = (gr < M) ? post_in[gr * 4 + c] : 0.0f;
            }
            if (kMhcPost) {
                for (uint i = tid; i < 32u * 16u; i += 128u) {
                    const int r = int(i >> 4);
                    const int c = int(i & 15u);
                    const int gr = r0 + r;
                    tg_comb[r][c] = (gr < M) ? comb_in[gr * 16 + c] : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float p_sq[2] = {0.0f, 0.0f};
            for (int k0 = 0; k0 < BD; k0 += 32) {
                const int d_vec = d_base + k0 + d4;
                #pragma clang loop unroll(full)
                for (int rg = 0; rg < 2; ++rg) {
                    const int r_loc = r_sg0 + rg * 4 + r4;
                    const int gr = r0 + r_loc;
                    if (gr < M) {
                        const size_t h_off = size_t(gr) * 4ul * size_t(D) + size_t(d_vec);
                        vec<bfloat, 4> hv[4];
                        if (kMhcPost) {
                            const float4 res0 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 0ul * size_t(D)));
                            const float4 res1 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 1ul * size_t(D)));
                            const float4 res2 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 2ul * size_t(D)));
                            const float4 res3 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 3ul * size_t(D)));
                            const float4 sv   = float4(*(const device vec<bfloat, 4>*)(sub_in + size_t(gr) * size_t(D) + size_t(d_vec)));
                            #pragma clang loop unroll(full)
                            for (int s = 0; s < 4; ++s) {
                                float4 sm = float4(0.0f);
                                if (kMhcUseFma) {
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
                                hv[s] = vec<bfloat, 4>(float4(tg_post[r_loc][s]) * sv + sm);
                                *(device vec<bfloat, 4>*)(h_new + h_off + size_t(s) * size_t(D)) = hv[s];
                            }
                        } else {
                            #pragma clang loop unroll(full)
                            for (int s = 0; s < 4; ++s) {
                                hv[s] = *(const device vec<bfloat, 4>*)(h_old + h_off + size_t(s) * size_t(D));
                            }
                        }
                        const float4 pf = float4(hv[0]) * tg_pre[r_loc][0] + float4(hv[1]) * tg_pre[r_loc][1]
                                        + float4(hv[2]) * tg_pre[r_loc][2] + float4(hv[3]) * tg_pre[r_loc][3];
                        const vec<bfloat, 4> pb = vec<bfloat, 4>(pf);
                        *(device vec<bfloat, 4>*)(pre_out + size_t(gr) * size_t(D) + size_t(d_vec)) = pb;
                        const float4 pbf = float4(pb);
                        p_sq[rg] += dot(pbf, pbf);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int rg = 0; rg < 2; ++rg) {
                float ps = p_sq[rg];
                ps += simd_shuffle_xor(ps, 1u);
                ps += simd_shuffle_xor(ps, 2u);
                ps += simd_shuffle_xor(ps, 4u);
                if ((lane & 7u) == 0u) {
                    const int gr = r0 + r_sg0 + rg * 4 + r4;
                    if (gr < M) {
                        partial[(size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul + 25ul] = ps;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    constexpr auto mm_desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> mm_op;
    auto tB = tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline>(&tg_work.fn[0][0], extents<int, 32, 32>());

    for (int rstep = 0; rstep < RM_STEP; rstep += 32) {
        const int r0 = tg_m * RM_STEP + rstep;
        if (r0 >= M) break;

        if (tid < 128u) {
            const int r = int(tid >> 2);
            const int c = int(tid & 3u);
            const int gr = r0 + r;
            tg_pre[r][c] = (gr < M) ? pre_in[gr * 4 + c] : 0.0f;
            if (kMhcPost) tg_post[r][c] = (gr < M) ? post_in[gr * 4 + c] : 0.0f;
        }
        if (kMhcPost) {
            for (uint i = tid; i < 32u * 16u; i += 128u) {
                const int r = int(i >> 4);
                const int c = int(i & 15u);
                const int gr = r0 + r;
                tg_comb[r][c] = (gr < M) ? comb_in[gr * 16 + c] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA0 = tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline>(&tg_hn4[0][0][0], extents<int, 32, 32>());
        auto cT = mm_op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        float h_sq0 = 0.0f, h_sq1 = 0.0f;
        float p_sq0 = 0.0f, p_sq1 = 0.0f;

        for (int k0 = 0; k0 < BD; k0 += 32) {
            const int d_vec = d_base + k0 + d4;
            const int d_fn  = d_base + k0 + int(lane);

            #pragma clang loop unroll(disable)
            for (int rg = 0; rg < 2; ++rg) {
                const int r_loc = r_sg0 + rg * 4 + r4;
                const int gr = r0 + r_loc;
                if (gr < M) {
                    const size_t h_off = size_t(gr) * 4ul * size_t(D) + size_t(d_vec);
                    vec<bfloat, 4> bv0, bv1, bv2, bv3;
                    if (kMhcPost) {
                        const float4 res0 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 0ul * size_t(D)));
                        const float4 res1 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 1ul * size_t(D)));
                        const float4 res2 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 2ul * size_t(D)));
                        const float4 res3 = float4(*(const device vec<bfloat, 4>*)(h_old + h_off + 3ul * size_t(D)));
                        const float4 sv   = float4(*(const device vec<bfloat, 4>*)(sub_in + size_t(gr) * size_t(D) + size_t(d_vec)));
                        auto comp_stream = [&](int s) -> vec<bfloat, 4> {
                            float4 sm = float4(0.0f);
                            if (kMhcUseFma) {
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
                            const vec<bfloat, 4> bv = vec<bfloat, 4>(float4(tg_post[r_loc][s]) * sv + sm);
                            *(device vec<bfloat, 4>*)(h_new + h_off + size_t(s) * size_t(D)) = bv;
                            return bv;
                        };
                        bv0 = comp_stream(0);
                        bv1 = comp_stream(1);
                        bv2 = comp_stream(2);
                        bv3 = comp_stream(3);
                    } else {
                        bv0 = *(const device vec<bfloat, 4>*)(h_old + h_off + 0ul * size_t(D));
                        bv1 = *(const device vec<bfloat, 4>*)(h_old + h_off + 1ul * size_t(D));
                        bv2 = *(const device vec<bfloat, 4>*)(h_old + h_off + 2ul * size_t(D));
                        bv3 = *(const device vec<bfloat, 4>*)(h_old + h_off + 3ul * size_t(D));
                    }
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[0][r_loc][d4]) = bv0;
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[1][r_loc][d4]) = bv1;
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[2][r_loc][d4]) = bv2;
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[3][r_loc][d4]) = bv3;
                    const float4 f0 = float4(bv0);
                    const float4 f1 = float4(bv1);
                    const float4 f2 = float4(bv2);
                    const float4 f3 = float4(bv3);
                    const float hs_inc = dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
                    const float4 pf = f0 * tg_pre[r_loc][0] + f1 * tg_pre[r_loc][1]
                                    + f2 * tg_pre[r_loc][2] + f3 * tg_pre[r_loc][3];
                    const vec<bfloat, 4> pb = vec<bfloat, 4>(pf);
                    *(device vec<bfloat, 4>*)(pre_out + size_t(gr) * size_t(D) + size_t(d_vec)) = pb;
                    const float4 pbf = float4(pb);
                    const float ps_inc = dot(pbf, pbf);
                    if (rg == 0) { h_sq0 += hs_inc; p_sq0 += ps_inc; }
                    else         { h_sq1 += hs_inc; p_sq1 += ps_inc; }
                } else {
                    const vec<bfloat, 4> z4 = vec<bfloat, 4>(bfloat(0.0f));
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[0][r_loc][d4]) = z4;
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[1][r_loc][d4]) = z4;
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[2][r_loc][d4]) = z4;
                    *(threadgroup vec<bfloat, 4>*)(&tg_hn4[3][r_loc][d4]) = z4;
                }
            }

            #pragma clang loop unroll(disable)
            for (int s = 0; s < 4; ++s) {
                auto tAs = tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline>(&tg_hn4[s][0][0], extents<int, 32, 32>());
                #pragma clang loop unroll(disable)
                for (int sl = 2; sl >= 0; --sl) {
                    const device bfloat* fn_sl = fn_oz3 + size_t(sl) * kFnPlaneElems;
                    #pragma clang loop unroll(full)
                    for (int kk = 0; kk < 8; ++kk) {
                        const int j = int(sg) * 8 + kk;
                        tg_work.fn[j][lane] = (j < 24)
                            ? fn_sl[(size_t(j) * 4ul + size_t(s)) * size_t(D) + size_t(d_fn)]
                            : bfloat(0.0f);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    mm_op.run(tAs, tB, cT);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        auto tY = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(&tg_work.out[0][0], extents<int, 32, 32>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int rg = 0; rg < 2; ++rg) {
            float hs = (rg == 0) ? h_sq0 : h_sq1;
            hs += simd_shuffle_xor(hs, 1u);
            hs += simd_shuffle_xor(hs, 2u);
            hs += simd_shuffle_xor(hs, 4u);
            float ps = (rg == 0) ? p_sq0 : p_sq1;
            ps += simd_shuffle_xor(ps, 1u);
            ps += simd_shuffle_xor(ps, 2u);
            ps += simd_shuffle_xor(ps, 4u);
            if ((lane & 7u) == 0u) {
                const int r_loc = r_sg0 + rg * 4 + r4;
                tg_work.out[r_loc][24] = hs;
                tg_work.out[r_loc][25] = ps;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 26u) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const int gr = r0 + r_sg0 + r;
                if (gr < M) {
                    partial[(size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul + size_t(lane)] =
                        tg_work.out[r_sg0 + r][lane];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2. UP1-P09: On-the-fly 3-slice Ozaki decode K1
kernel void p8_mhc_k1_decode_b1_oz3(
    const device bfloat*   h_old    [[buffer(0)]],
    const device bfloat*   sub_in   [[buffer(1)]],
    const device float*    post_in  [[buffer(2)]],
    const device float*    comb_in  [[buffer(3)]],
    const device float*    pre_in   [[buffer(4)]],
    const device bfloat*   fn_oz3   [[buffer(5)]],
    device bfloat*         h_new    [[buffer(6)]],
    device bfloat*         pre_out  [[buffer(7)]],
    device float*          partial  [[buffer(8)]],
    constant P8MhcParams&  P        [[buffer(9)]],
    uint2                  tgid     [[threadgroup_position_in_grid]],
    uint                   sg       [[simdgroup_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]])
{
    constexpr int D = int(kDim);
    constexpr int BD = 32;
    constexpr int N_TILES = 160;
    constexpr size_t kFnPlaneElems = 24ul * 4ul * size_t(D);
    const int tg_b = int(tgid.x);
    const int tg_d = int(tgid.y);
    const int B = int(P.m_rows);
    const int b0 = tg_b * kMhcRmDec;
    const int d = tg_d * BD + int(lane);
    const bool skip_final = (P.flags & 8u) != 0u;

    float fn_r[6][4];
    if (!skip_final) {
        const device bfloat* fn0 = fn_oz3;
        const device bfloat* fn1 = fn_oz3 + kFnPlaneElems;
        const device bfloat* fn2 = fn_oz3 + 2ul * kFnPlaneElems;
        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 6; ++kk) {
            const int j = int(sg) * 6 + kk;
            #pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                const size_t idx = (size_t(j) * 4ul + size_t(s)) * size_t(D) + size_t(d);
                fn_r[kk][s] = (float(fn2[idx]) + float(fn1[idx])) + float(fn0[idx]);
            }
        }
    }

    threadgroup float hn_tg[4][32];

    for (int r = 0; r < kMhcRmDec; ++r) {
        const int gr = b0 + r;
        if (gr >= B) break;
        const size_t h_off = size_t(gr) * 4ul * size_t(D) + size_t(d);

        if (sg == 0u) {
            bfloat b0v, b1v, b2v, b3v;
            if (kMhcPost) {
                const float r0 = float(h_old[h_off + 0ul * size_t(D)]);
                const float r1 = float(h_old[h_off + 1ul * size_t(D)]);
                const float r2 = float(h_old[h_off + 2ul * size_t(D)]);
                const float r3 = float(h_old[h_off + 3ul * size_t(D)]);
                const float sv = float(sub_in[size_t(gr) * size_t(D) + size_t(d)]);
                float hn_f[4];
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    float sm = 0.0f;
                    if (kMhcUseFma) {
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
                b0v = bfloat(hn_f[0]); b1v = bfloat(hn_f[1]);
                b2v = bfloat(hn_f[2]); b3v = bfloat(hn_f[3]);
                h_new[h_off + 0ul * size_t(D)] = b0v;
                h_new[h_off + 1ul * size_t(D)] = b1v;
                h_new[h_off + 2ul * size_t(D)] = b2v;
                h_new[h_off + 3ul * size_t(D)] = b3v;
            } else {
                b0v = h_old[h_off + 0ul * size_t(D)];
                b1v = h_old[h_off + 1ul * size_t(D)];
                b2v = h_old[h_off + 2ul * size_t(D)];
                b3v = h_old[h_off + 3ul * size_t(D)];
            }
            const float f0 = float(b0v), f1 = float(b1v), f2 = float(b2v), f3 = float(b3v);
            if (!skip_final) {
                hn_tg[0][lane] = f0; hn_tg[1][lane] = f1; hn_tg[2][lane] = f2; hn_tg[3][lane] = f3;
            }
            const float hs = skip_final ? 0.0f : simd_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
            const float pf = f0 * pre_in[gr * 4 + 0] + f1 * pre_in[gr * 4 + 1]
                           + f2 * pre_in[gr * 4 + 2] + f3 * pre_in[gr * 4 + 3];
            const bfloat pb = bfloat(pf);
            pre_out[size_t(gr) * size_t(D) + size_t(d)] = pb;
            const float ps = simd_sum(float(pb) * float(pb));
            if (lane == 0u) {
                device float* pp = partial + (size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul;
                if (!skip_final) pp[24] = hs;
                pp[25] = ps;
            }
        }
        if (!skip_final) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float h0 = hn_tg[0][lane], h1 = hn_tg[1][lane], h2 = hn_tg[2][lane], h3 = hn_tg[3][lane];
            device float* pp = partial + (size_t(gr) * size_t(N_TILES) + size_t(tg_d)) * 26ul;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 6; ++kk) {
                const float dot_v = simd_sum(h0 * fn_r[kk][0] + h1 * fn_r[kk][1] + h2 * fn_r[kk][2] + h3 * fn_r[kk][3]);
                if (lane == 0u) pp[int(sg) * 6 + kk] = dot_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 3..6. UP1-P09: Ozaki-3 FP32 Gate logits (nax_m16, nax, decode, decode_b1)
kernel void p8_gate_fp32_logits_nax_m16_oz3(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_oz3   [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 16u;
    const uint m0 = tgid.y * 16u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (n0 >= N || m0 >= M) return;
    const size_t kWPlaneElems = size_t(N) * size_t(K);

    threadgroup bfloat sA[16][32];
    threadgroup union {
        bfloat b[16][32];
        float  out[16][16];
    } sBO;

    constexpr auto mm_desc = matmul2d_descriptor(
        16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> mm_op;
    auto tA = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>(&sA[0][0], extents<int, 32, 16>());
    auto tB = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>(&sBO.b[0][0], extents<int, 32, 16>());
    auto cT = mm_op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint lr = tid >> 3;
    const uint lc = (tid & 7u) * 4u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + lr;
        if (gm < M) {
            *(threadgroup vec<bfloat, 4>*)(&sA[lr][lc]) =
                *(const device vec<bfloat, 4>*)(x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc));
        } else {
            *(threadgroup vec<bfloat, 4>*)(&sA[lr][lc]) = vec<bfloat, 4>(bfloat(0.0f));
        }
        #pragma clang loop unroll(full)
        for (int sl = 2; sl >= 0; --sl) {
            const device bfloat* w_sl = w_oz3 + size_t(sl) * kWPlaneElems;
            const uint gn = n0 + lr;
            if (gn < N) {
                *(threadgroup vec<bfloat, 4>*)(&sBO.b[lr][lc]) =
                    *(const device vec<bfloat, 4>*)(w_sl + size_t(gn) * size_t(K) + size_t(k0 + lc));
            } else {
                *(threadgroup vec<bfloat, 4>*)(&sBO.b[lr][lc]) = vec<bfloat, 4>(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm_op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto tOut = tensor<threadgroup float, extents<int, 16, 16>, tensor_inline>(&sBO.out[0][0], extents<int, 16, 16>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16u) {
        const uint gn = n0 + lane;
        if (gn < N) {
            for (uint r = sg; r < 16u; r += 4u) {
                const uint gm = m0 + r;
                if (gm < M) {
                    logits[size_t(gm) * size_t(N) + size_t(gn)] = sBO.out[r][lane];
                }
            }
        }
    }
}

kernel void p8_gate_fp32_logits_nax_oz3(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_oz3   [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 32u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (n0 >= N || m0 >= M) return;
    const size_t kWPlaneElems = size_t(N) * size_t(K);

    if (m0 + 32u <= M && n0 + 32u <= N && (K & 63u) == 0u && (N & 31u) == 0u) {
        auto tX  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(x_bf16), dextents<int, 2>(int(K), int(M)));
        auto tW0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(w_oz3 + 0ul * kWPlaneElems), dextents<int, 2>(int(K), int(N)));
        auto tW1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(w_oz3 + 1ul * kWPlaneElems), dextents<int, 2>(int(K), int(N)));
        auto tW2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(w_oz3 + 2ul * kWPlaneElems), dextents<int, 2>(int(K), int(N)));
        auto tY  = tensor<device float, dextents<int, 2>, tensor_inline>(
            logits, dextents<int, 2>(int(N), int(M)));

        constexpr auto desc_mul = matmul2d_descriptor(
            32, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_mac = matmul2d_descriptor(
            32, 32, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_mul, execution_simdgroups<4>> mm_mul;
        matmul2d<desc_mac, execution_simdgroups<4>> mm_mac;

        auto sX  = tX.slice(0, int(m0));
        auto sW2 = tW2.slice(0, int(n0));
        auto sW1 = tW1.slice(0, int(n0));
        auto sW0 = tW0.slice(0, int(n0));
        auto sY  = tY.slice<32, 32>(int(n0), int(m0));
        auto cT  = mm_mul.get_destination_cooperative_tensor<decltype(sX), decltype(sW2), float>();
        mm_mul.run(sX, sW2, cT);
        mm_mac.run(sX, sW1, cT);
        mm_mac.run(sX, sW0, cT);
        cT.store(sY);
        return;
    }

    threadgroup bfloat sA[32][32];
    threadgroup union {
        bfloat b[32][32];
        float  out[32][32];
    } sBO;

    constexpr auto mm_desc = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, execution_simdgroups<4>> mm_op;
    auto tA = tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline>(&sA[0][0], extents<int, 32, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int, 32, 32>, tensor_inline>(&sBO.b[0][0], extents<int, 32, 32>());
    auto cT = mm_op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint lr = tid >> 2;
    const uint lc = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + lr;
        if (gm < M) {
            const device bfloat* xp = x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + lc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sA[lr][lc + i] = xp[i];
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) sA[lr][lc + i] = bfloat(0.0f);
        }
        #pragma clang loop unroll(full)
        for (int sl = 2; sl >= 0; --sl) {
            const device bfloat* w_sl = w_oz3 + size_t(sl) * kWPlaneElems;
            const uint gn = n0 + lr;
            if (gn < N) {
                const device bfloat* wp = w_sl + size_t(gn) * size_t(K) + size_t(k0 + lc);
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) sBO.b[lr][lc + i] = wp[i];
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) sBO.b[lr][lc + i] = bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm_op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto tOut = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(&sBO.out[0][0], extents<int, 32, 32>());
    cT.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_sg0 = sg * 8u;
    for (uint r = 0u; r < 8u; ++r) {
        const uint gm = m0 + r_sg0 + r;
        const uint gn = n0 + lane;
        if (gm < M && gn < N) {
            logits[size_t(gm) * size_t(N) + size_t(gn)] = sBO.out[r_sg0 + r][lane];
        }
    }
}

template <int RM_GATE, bool USE_OZ3>
static inline void p8_gate_decode_tiled_impl(
    const device bfloat*    x_bf16,
    const device float*     w_fp32,
    const device bfloat*    w_oz3,
    device float*           logits,
    constant P8GateParams&  P,
    uint2                   tgid,
    uint                    sg,
    uint                    lane)
{
    const uint e  = tgid.x * 4u + sg;
    const uint m0 = tgid.y * uint(RM_GATE);
    const uint M  = P.m_rows;
    const uint N  = P.n_experts;
    const uint K  = P.d_dim;
    if (m0 >= M || e >= N) return;

    const size_t kWPlaneElems = size_t(N) * size_t(K);
    float acc[RM_GATE];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RM_GATE; ++r) acc[r] = 0.0f;

    for (uint k = lane * 4u; k < K; k += 128u) {
        float4 wv;
        if constexpr (USE_OZ3) {
            const size_t row_off = size_t(e) * size_t(K) + size_t(k);
            const float4 v0 = float4(*(const device vec<bfloat, 4>*)(w_oz3 + 0ul * kWPlaneElems + row_off));
            const float4 v1 = float4(*(const device vec<bfloat, 4>*)(w_oz3 + 1ul * kWPlaneElems + row_off));
            const float4 v2 = float4(*(const device vec<bfloat, 4>*)(w_oz3 + 2ul * kWPlaneElems + row_off));
            wv = (v2 + v1) + v0;
        } else {
            (void)kWPlaneElems;
            wv = *(const device float4*)(w_fp32 + size_t(e) * size_t(K) + size_t(k));
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < RM_GATE; ++r) {
            const uint gr = m0 + uint(r);
            if (gr < M) {
                const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + size_t(gr) * size_t(K) + size_t(k)));
                acc[r] += dot(xv, wv);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < RM_GATE; ++r) {
        const uint gr = m0 + uint(r);
        if (gr < M) {
            const float total = simd_sum(acc[r]);
            if (lane == 0u) {
                logits[size_t(gr) * size_t(N) + size_t(e)] = total;
            }
        }
    }
}

kernel void p8_gate_fp32_logits_decode_oz3(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_oz3   [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    if (kGateRmDec == 8) {
        p8_gate_decode_tiled_impl<8, true>(x_bf16, nullptr, w_oz3, logits, P, tgid, sg, lane);
    } else if (kGateRmDec == 16) {
        p8_gate_decode_tiled_impl<16, true>(x_bf16, nullptr, w_oz3, logits, P, tgid, sg, lane);
    } else {
        p8_gate_decode_tiled_impl<4, true>(x_bf16, nullptr, w_oz3, logits, P, tgid, sg, lane);
    }
}

kernel void p8_gate_fp32_logits_decode_b1_oz3(
    const device bfloat*    x_bf16  [[buffer(0)]],
    const device bfloat*    w_oz3   [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint                    e       [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    if (e >= P.n_experts) return;
    const uint K = P.d_dim;
    const size_t kWPlaneElems = size_t(P.n_experts) * size_t(K);
    const device bfloat* w0 = w_oz3 + 0ul * kWPlaneElems + size_t(e) * size_t(K);
    const device bfloat* w1 = w_oz3 + 1ul * kWPlaneElems + size_t(e) * size_t(K);
    const device bfloat* w2 = w_oz3 + 2ul * kWPlaneElems + size_t(e) * size_t(K);

    float acc = 0.0f;
    for (uint k = tid * 4u; k < K; k += 512u) {
        const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + k));
        const float4 v0 = float4(*(const device vec<bfloat, 4>*)(w0 + k));
        const float4 v1 = float4(*(const device vec<bfloat, 4>*)(w1 + k));
        const float4 v2 = float4(*(const device vec<bfloat, 4>*)(w2 + k));
        acc += dot(xv, (v2 + v1) + v0);
    }
    acc = simd_sum(acc);
    threadgroup float sg_red[4];
    if (lane == 0u) sg_red[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        logits[e] = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
    }
}

// 7. UP1-P09 Wheel B: Parallel 1 SG/head SWA-128 online softmax
kernel void p8_multiseq_swa128_winring_b(
    const device bfloat*          Q        [[buffer(0)]],
    const device bfloat*          KV       [[buffer(1)]],
    const device MultiSeqMeta&    meta     [[buffer(2)]],
    device bfloat*                O        [[buffer(3)]],
    const device uint8_t*         win_ring [[buffer(4)]],
    constant P8MultiSeqSwaParams& P        [[buffer(5)]],
    uint2                         tgid     [[threadgroup_position_in_grid]],
    uint                          lane     [[thread_index_in_simdgroup]])
{
    threadgroup float p_tg[32];

    const uint h = tgid.x;
    const uint i = tgid.y;
    if (h >= P.n_heads || i >= meta.total_tokens || i >= kMaxPrefillChunk ||
        P.window_size == 0u || P.window_size > kWinSize) {
        return;
    }
    const uint s = uint(meta.seq_id[i]);
    if (s >= kMaxBatch) return;
    const uint sl = uint(meta.slot_id[s]);
    const int32_t sp_raw = meta.seq_start_pos[s];
    if (sl >= kMaxBatch || sp_raw < 0) return;

    const uint local_t   = uint(meta.tok_in_seq[i]);
    const uint slot      = sl;
    const uint start_pos = uint(sp_raw);
    const uint base      = meta.seq_offset[s];
    const uint HD        = P.head_dim;

    const uint abs_pos = start_pos + local_t;
    const uint abs_win_start = (abs_pos >= (P.window_size - 1u)) ? (abs_pos - (P.window_size - 1u)) : 0u;
    const uint n_win = abs_pos - abs_win_start + 1u;

    const device bfloat* q_ptr = Q + (size_t(i) * size_t(P.n_heads) + size_t(h)) * size_t(HD);
    device bfloat* o_ptr = O + (size_t(i) * size_t(P.n_heads) + size_t(h)) * size_t(HD);

    for (uint d_blk = 0u; d_blk < HD; d_blk += 512u) {
        float mr = -INFINITY;
        float lr = 0.0f;
        float o[16];
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 16u; ++c) o[c] = 0.0f;

        for (uint j0 = 0u; j0 < n_win; j0 += 32u) {
            const uint tile_n = min(32u, n_win - j0);
            float sv = -INFINITY;
            if (lane < tile_n) {
                const uint abs_k = abs_win_start + j0 + lane;
                float dp = 0.0f;
                for (uint d = 0u; d < HD; ++d) {
                    const float kv_v = p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d, P);
                    dp = fma(float(q_ptr[d]), kv_v, dp);
                }
                sv = dp * P.scale;
            }
            const float ml = simd_max(sv);
            const float mn = max(mr, ml);
            const float alpha = (mr == -INFINITY) ? 0.0f
                              : ((mr == mn) ? 1.0f : metal::precise::exp(mr - mn));
            lr *= alpha;
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 16u; ++c) o[c] *= alpha;

            if (lane < tile_n) {
                p_tg[lane] = float(bfloat(metal::precise::exp(sv - mn)));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint t = 0u; t < tile_n; ++t) {
                const float pv = p_tg[t];
                lr += pv;
                const uint abs_k = abs_win_start + j0 + t;
                #pragma clang loop unroll(full)
                for (uint c = 0u; c < 16u; ++c) {
                    const uint d = d_blk + lane + c * 32u;
                    if (d < HD) {
                        o[c] = fma(pv, p8_swa_load_kv(KV, win_ring, abs_k, start_pos, base, slot, d, P), o[c]);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            mr = mn;
        }
        const float inv_d = 1.0f / lr;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 16u; ++c) {
            const uint d = d_blk + lane + c * 32u;
            if (d < HD) o_ptr[d] = bfloat(o[c] * inv_d);
        }
    }
}

// 8..11. UP2-P01: Native BF16 Gate batched (rm4, rm8) & NAX (bm16, bm32)
template <uint RM>
static inline void p8_exec_gate_bf16_batched_rm(
    const device bfloat*   x_bf16,
    const device bfloat*   w_bf16,
    device float*          logits,
    constant P8GateParams& P,
    uint2                  tgid,
    uint                   sg,
    uint                   lane)
{
    const uint e = tgid.x * 4u + sg;
    const uint row0 = tgid.y * RM;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (e >= N || row0 >= M) return;

    const device bfloat* wp = w_bf16 + size_t(e) * size_t(K);
    float acc[RM];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < RM; ++r) acc[r] = 0.0f;

    const uint valid_m = min(RM, M - row0);
    if (valid_m == RM) {
        for (uint k = lane * 4u; k < K; k += 128u) {
            const float4 wv = float4(*(const device vec<bfloat, 4>*)(wp + k));
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < RM; ++r) {
                const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + size_t(row0 + r) * size_t(K) + size_t(k)));
                acc[r] += dot(xv, wv);
            }
        }
    } else {
        for (uint k = lane * 4u; k < K; k += 128u) {
            const float4 wv = float4(*(const device vec<bfloat, 4>*)(wp + k));
            for (uint r = 0u; r < valid_m; ++r) {
                const float4 xv = float4(*(const device vec<bfloat, 4>*)(x_bf16 + size_t(row0 + r) * size_t(K) + size_t(k)));
                acc[r] += dot(xv, wv);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0u; r < RM; ++r) {
        const float total = simd_sum(acc[r]);
        if (lane == 0u && (row0 + r) < M) {
            logits[size_t(row0 + r) * size_t(N) + size_t(e)] = total;
        }
    }
}

kernel void p8_gate_bf16_batched_rm4(
    const device bfloat*    x_bf16 [[buffer(0)]],
    const device bfloat*    w_bf16 [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant P8GateParams&  P      [[buffer(3)]],
    uint2                   tgid   [[threadgroup_position_in_grid]],
    uint                    sg     [[simdgroup_index_in_threadgroup]],
    uint                    lane   [[thread_index_in_simdgroup]])
{
    p8_exec_gate_bf16_batched_rm<4u>(x_bf16, w_bf16, logits, P, tgid, sg, lane);
}

kernel void p8_gate_bf16_batched_rm8(
    const device bfloat*    x_bf16 [[buffer(0)]],
    const device bfloat*    w_bf16 [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant P8GateParams&  P      [[buffer(3)]],
    uint2                   tgid   [[threadgroup_position_in_grid]],
    uint                    sg     [[simdgroup_index_in_threadgroup]],
    uint                    lane   [[thread_index_in_simdgroup]])
{
    p8_exec_gate_bf16_batched_rm<8u>(x_bf16, w_bf16, logits, P, tgid, sg, lane);
}

template <int BM, int BN, int BK>
static inline void p8_exec_gate_bf16_nax(
    device bfloat*          x_bf16,
    device bfloat*          w_bf16,
    device float*           logits,
    constant P8GateParams&  P,
    uint2                   tgid,
    uint                    tid,
    threadgroup float*      sC)
{
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (m0 >= M || n0 >= N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_bf16, dextents<int, 2>(int(K), int(M)));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        w_bf16, dextents<int, 2>(int(K), int(N)));
    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
        sC, extents<int, BN, BM>());

    const bool full_m = (m0 + uint(BM) <= M);
    const bool full_n = (n0 + uint(BN) <= N);
    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto sB0 = tB.slice<BK, BN>(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0.0f;
    }

    if (full_m && full_n && ((K % uint(BK)) == 0u)) {
        for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
            auto sA = tA.slice<BK, BM>(int(k0), int(m0));
            auto sB = tB.slice<BK, BN>(int(k0), int(n0));
            op.run(sA, sB, cT);
        }
    } else {
        for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
            auto sA = tA.slice(int(k0), int(m0));
            auto sB = tB.slice(int(k0), int(n0));
            op.run(sA, sB, cT);
        }
    }

    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TOTAL = uint(BM * BN);
    for (uint i = tid; i < TOTAL; i += 128u) {
        const uint r = i / uint(BN);
        const uint c = i - r * uint(BN);
        const uint gm = m0 + r;
        const uint gn = n0 + c;
        if (gm < M && gn < N) {
            logits[size_t(gm) * size_t(N) + size_t(gn)] = sC[i];
        }
    }
}

kernel void p8_gate_bf16_nax_bm16(
    device bfloat*          x_bf16 [[buffer(0)]],
    device bfloat*          w_bf16 [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant P8GateParams&  P      [[buffer(3)]],
    uint2                   tgid   [[threadgroup_position_in_grid]],
    uint                    tid    [[thread_index_in_threadgroup]])
{
    threadgroup float sC[16 * 32];
    p8_exec_gate_bf16_nax<16, 32, 64>(x_bf16, w_bf16, logits, P, tgid, tid, sC);
}

kernel void p8_gate_bf16_nax(
    device bfloat*          x_bf16 [[buffer(0)]],
    device bfloat*          w_bf16 [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant P8GateParams&  P      [[buffer(3)]],
    uint2                   tgid   [[threadgroup_position_in_grid]],
    uint                    tid    [[thread_index_in_threadgroup]])
{
    threadgroup float sC[32 * 32];
    p8_exec_gate_bf16_nax<32, 32, 64>(x_bf16, w_bf16, logits, P, tgid, tid, sC);
}

// 12..14. UP2-P10: E=128 BF16 SK=1 Gate (bm16 x bn{4,8,16})
template <uint BN>
static inline void p8_gate_bf16_sk1_bm16_impl(
    const device bfloat*    x_bf16,
    const device bfloat*    w_bf16,
    device float*           logits,
    constant P8GateParams&  P,
    uint2                   tgid,
    uint                    tid,
    uint                    sg,
    uint                    lane,
    threadgroup bfloat*     sX)
{
    constexpr uint kEps = BN / 4u;
    const uint n0 = tgid.x * BN;
    const uint m0 = tgid.y * 16u;
    const uint M = P.m_rows;
    const uint N = P.n_experts;
    const uint K = P.d_dim;
    if (n0 >= N || m0 >= M) return;

    float acc[kEps][16];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < kEps; ++j) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 16u; ++r) acc[j][r] = 0.0f;
    }

    const uint xr = tid >> 3;
    const uint xc = (tid & 7u) * 4u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gm = m0 + xr;
        if (gm < M) {
            const uint4 pk = uint4(*(const device vec<ushort, 4>*)(x_bf16 + size_t(gm) * size_t(K) + size_t(k0 + xc)));
            sX[xr * 32u + xc + 0u] = as_type<bfloat>(ushort(pk.x));
            sX[xr * 32u + xc + 1u] = as_type<bfloat>(ushort(pk.y));
            sX[xr * 32u + xc + 2u] = as_type<bfloat>(ushort(pk.z));
            sX[xr * 32u + xc + 3u] = as_type<bfloat>(ushort(pk.w));
        } else {
            sX[xr * 32u + xc + 0u] = bfloat(0.0f);
            sX[xr * 32u + xc + 1u] = bfloat(0.0f);
            sX[xr * 32u + xc + 2u] = bfloat(0.0f);
            sX[xr * 32u + xc + 3u] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < kEps; ++j) {
            const uint gn = n0 + sg * kEps + j;
            if (gn < N) {
                const float wv = float(w_bf16[size_t(gn) * size_t(K) + size_t(k0 + lane)]);
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 16u; ++r) {
                    acc[j][r] = fma(float(sX[r * 32u + lane]), wv, acc[j][r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < kEps; ++j) {
        const uint gn = n0 + sg * kEps + j;
        if (gn < N) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 16u; ++r) {
                const float tot = simd_sum(acc[j][r]);
                if (lane == 0u && (m0 + r) < M) {
                    logits[size_t(m0 + r) * size_t(N) + size_t(gn)] = tot;
                }
            }
        }
    }
}

kernel void p8_gate_bf16_sk1_bm16_bn4(
    device bfloat*          x_bf16  [[buffer(0)]],
    device bfloat*          w_bf16  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sX[16 * 32];
    p8_gate_bf16_sk1_bm16_impl<4u>(x_bf16, w_bf16, logits, P, tgid, tid, sg, lane, sX);
}

kernel void p8_gate_bf16_sk1_bm16_bn8(
    device bfloat*          x_bf16  [[buffer(0)]],
    device bfloat*          w_bf16  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sX[16 * 32];
    p8_gate_bf16_sk1_bm16_impl<8u>(x_bf16, w_bf16, logits, P, tgid, tid, sg, lane, sX);
}

kernel void p8_gate_bf16_sk1_bm16_bn16(
    device bfloat*          x_bf16  [[buffer(0)]],
    device bfloat*          w_bf16  [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant P8GateParams&  P       [[buffer(3)]],
    uint2                   tgid    [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    sg      [[simdgroup_index_in_threadgroup]],
    uint                    lane    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat sX[16 * 32];
    p8_gate_bf16_sk1_bm16_impl<16u>(x_bf16, w_bf16, logits, P, tgid, tid, sg, lane, sX);
}

// 15 & 16. UP2-P02: 1-SG/row Fused GateB + direct_m16_build (target 384 & MTP 128)
template <uint MAX_E>
struct GateBDirectTg {
    atomic_uint tg_counts[MAX_E];
    atomic_uint tg_cursor[MAX_E];
    uint2       tg_sg_sums[16];
    uint2       tg_sg_offs[16];
    uint        tg_sg_maxc[16];
    uint        tg_meta[4];
    uint16_t    tg_c_idx[96];
    float       tg_c_w[96];
    uint8_t     tg_gather_pos[96];
    uint8_t     tg_gather_tok[96];
    atomic_uint tg_gather_n;
    uint16_t    tg_bucket_totals[kP3NumBuckets];
    uint16_t    tg_bucket_base_off[kP3NumBuckets];
};

template <uint MAX_E, uint MAX_TOPK, uint J_PER_BUCKET>
static inline void p8_gateb_direct_m16_1sg_impl(
    constant P3MoeDispatchArgs&   A,
    constant P3MoeGateBFusedArgs& G,
    threadgroup GateBDirectTg<MAX_E>& tg,
    uint                          tid,
    uint                          sg,
    uint                          lane)
{
    if ((A.flags & kP3FlagForceNaxNoMr4) != 0u) return;

    threadgroup atomic_uint* tg_counts          = tg.tg_counts;
    threadgroup atomic_uint* tg_cursor          = tg.tg_cursor;
    threadgroup uint2*       tg_sg_sums         = tg.tg_sg_sums;
    threadgroup uint2*       tg_sg_offs         = tg.tg_sg_offs;
    threadgroup uint*        tg_sg_maxc         = tg.tg_sg_maxc;
    threadgroup uint*        tg_meta            = tg.tg_meta;
    threadgroup uint16_t*    tg_c_idx           = tg.tg_c_idx;
    threadgroup float*       tg_c_w             = tg.tg_c_w;
    threadgroup uint8_t*     tg_gather_pos      = tg.tg_gather_pos;
    threadgroup uint8_t*     tg_gather_tok      = tg.tg_gather_tok;
    threadgroup atomic_uint& tg_gather_n        = tg.tg_gather_n;
    threadgroup uint16_t*    tg_bucket_totals   = tg.tg_bucket_totals;
    threadgroup uint16_t*    tg_bucket_base_off = tg.tg_bucket_base_off;

    for (uint e = tid; e < MAX_E; e += 512u) {
        atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        atomic_store_explicit(&tg_gather_n, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint N = min(A.num_experts, MAX_E);
    const uint topk = min(v41_unpack_moe_topk(A.c4_exp_base), MAX_TOPK);
    const float inv_temp = (G.gate_temp != 0.0f) ? (1.0f / G.gate_temp) : 1.0f;
    const device float* logits     = reinterpret_cast<const device float*>(G.logits_ptr);
    const device float* bias       = reinterpret_cast<const device float*>(G.bias_ptr);
    const device float* bias_vl    = reinterpret_cast<const device float*>(G.bias_vl_ptr);
    const device uchar* image_mask = reinterpret_cast<const device uchar*>(G.image_mask_ptr);
    device int32_t* out_idx        = reinterpret_cast<device int32_t*>(A.topk_ids_ptr);
    device float*   out_w          = reinterpret_cast<device float*>(A.topk_weights_ptr);

    const bool disable_mr12 = (A.flags & kP3FlagDisableMr1Mr2) != 0u;
    const bool is_b2 = (A.w13_b2_csr_ptr != 0ull) || ((A.flags & kP3FlagB2SparseDir) != 0u);
    const uint bm16_fast_thresh = is_b2 ? kP3B1FastTileThreshB2 : kP3B1FastTileThreshC4;

    constexpr uint kElems = 4u * J_PER_BUCKET;
    for (uint row = sg; row < A.B; row += 16u) {
        const bool use_vl = (G.has_vl_bias != 0u) && (image_mask[row] != 0u);
        const device float* row_logits = logits + size_t(row) * size_t(N);
        float sc[kElems];
        float ky[kElems];

        float rmax_local = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 4u; ++b) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < J_PER_BUCKET; ++j) {
                const uint idx = b * J_PER_BUCKET + j;
                const uint e = b * 32u + lane + j * 128u;
                const float raw = (e < N) ? (row_logits[e] * inv_temp) : -INFINITY;
                sc[idx] = raw;
                if (e < N) rmax_local = max(rmax_local, raw);
            }
        }

        if (G.score_func == kGateScoreSoftmax) {
            const float rmax = simd_max(rmax_local);
            float bsum[4];
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                float s_loc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < J_PER_BUCKET; ++j) {
                    const uint idx = b * J_PER_BUCKET + j;
                    const uint e = b * 32u + lane + j * 128u;
                    if (e < N) {
                        const float ev = metal::precise::exp(sc[idx] - rmax);
                        sc[idx] = ev;
                        s_loc += ev;
                    }
                }
                bsum[b] = simd_sum(s_loc);
            }
            const float inv_sum = 1.0f / (((bsum[0] + bsum[1]) + bsum[2]) + bsum[3]);
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < J_PER_BUCKET; ++j) {
                    const uint idx = b * J_PER_BUCKET + j;
                    const uint e = b * 32u + lane + j * 128u;
                    if (e < N) {
                        const float v = sc[idx] * inv_sum;
                        sc[idx] = v;
                        ky[idx] = v + (use_vl ? bias_vl[e] : bias[e]);
                    } else {
                        ky[idx] = -INFINITY;
                    }
                }
            }
        } else if (G.score_func == kGateScoreSigmoid) {
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < J_PER_BUCKET; ++j) {
                    const uint idx = b * J_PER_BUCKET + j;
                    const uint e = b * 32u + lane + j * 128u;
                    if (e < N) {
                        const float v = 1.0f / (1.0f + metal::precise::exp(-sc[idx]));
                        sc[idx] = v;
                        ky[idx] = v + (use_vl ? bias_vl[e] : bias[e]);
                    } else {
                        ky[idx] = -INFINITY;
                    }
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < J_PER_BUCKET; ++j) {
                    const uint idx = b * J_PER_BUCKET + j;
                    const uint e = b * 32u + lane + j * 128u;
                    if (e < N) {
                        const float raw = sc[idx];
                        float sp;
                        if (raw > 20.0f) {
                            sp = raw;
                        } else if (raw < -20.0f) {
                            sp = metal::precise::exp(raw);
                        } else {
                            sp = metal::precise::log(1.0f + metal::precise::exp(raw));
                        }
                        const float v = metal::precise::sqrt(max(sp, 0.0f));
                        sc[idx] = v;
                        ky[idx] = v + (use_vl ? bias_vl[e] : bias[e]);
                    } else {
                        ky[idx] = -INFINITY;
                    }
                }
            }
        }

        uint  chosen_i[MAX_TOPK];
        float chosen_v[MAX_TOPK];
        for (uint k = 0u; k < topk; ++k) {
            float best_v = -INFINITY;
            int   best_i = 0x7FFFFFFF;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < J_PER_BUCKET; ++j) {
                    const uint idx = b * J_PER_BUCKET + j;
                    const uint e = b * 32u + lane + j * 128u;
                    if (e < N) {
                        const float v = ky[idx];
                        const int ei = int(e);
                        if (v > best_v || (v == best_v && ei < best_i)) {
                            best_v = v;
                            best_i = ei;
                        }
                    }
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
            int gi = best_i;
            if (gi == 0x7FFFFFFF || gi < 0 || uint(gi) >= N) gi = 0;

            float win_sc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < J_PER_BUCKET; ++j) {
                    const uint idx = b * J_PER_BUCKET + j;
                    const uint e = b * 32u + lane + j * 128u;
                    if (e == uint(gi)) {
                        win_sc = sc[idx];
                        ky[idx] = -INFINITY;
                    }
                }
            }
            win_sc = simd_shuffle(win_sc, uint(gi) & 31u);
            chosen_i[k] = uint(gi);
            chosen_v[k] = win_sc;
        }

        if (lane == 0u) {
            float wsum = 0.0f;
            for (uint k = 0u; k < topk; ++k) wsum += chosen_v[k];
            const float norm_scale = (G.norm_topk_prob != 0u && topk > 1u)
                                         ? (G.route_scale / (wsum + G.norm_eps))
                                         : G.route_scale;
            for (uint k = 0u; k < topk; ++k) {
                const uint slot = row * topk + k;
                const uint ei = chosen_i[k];
                const float wi = chosen_v[k] * norm_scale;
                out_idx[slot] = int32_t(ei);
                out_w[slot]   = wi;
                if (slot < 96u) {
                    tg_c_idx[slot] = uint16_t(ei);
                    tg_c_w[slot]   = wi;
                }
                atomic_fetch_add_explicit(&tg_counts[ei], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = (tid < N) ? atomic_load_explicit(&tg_counts[tid], memory_order_relaxed) : 0u;
    const uint is_mr1  = (c == 1u && !disable_mr12) ? 1u : 0u;
    const uint is_mr4  = ((c >= 2u && c <= 4u) || (disable_mr12 && c == 1u)) ? 1u : 0u;
    const uint n_bm16  = (c >= 5u) ? ((c + 15u) >> 4u) : 0u;
    const uint pack0   = c | (is_mr1 << 8u) | (is_mr4 << 16u);
    const uint pack1   = n_bm16;

    const uint sp0 = simd_prefix_exclusive_sum(pack0);
    const uint sp1 = simd_prefix_exclusive_sum(pack1);
    const uint mc_s = simd_max(c);
    if (lane == 31u) {
        tg_sg_sums[sg] = uint2(sp0 + pack0, sp1 + pack1);
        tg_sg_maxc[sg] = mc_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint2 v = (lane < 16u) ? tg_sg_sums[lane] : uint2(0u, 0u);
        const uint p0 = simd_prefix_exclusive_sum(v.x);
        const uint p1 = simd_prefix_exclusive_sum(v.y);
        const uint mc_tot = simd_max((lane < 16u) ? tg_sg_maxc[lane] : 0u);
        if (lane < 16u) {
            tg_sg_offs[lane] = uint2(p0, p1);
        }
        if (lane == 15u) {
            const uint tot0 = p0 + v.x;
            const uint tot1 = p1 + v.y;
            const uint use_fast = (tot1 > 0u && tot1 <= bm16_fast_thresh) ? 1u : 0u;
            tg_meta[0] = use_fast;
            tg_meta[1] = mc_tot;
            tg_meta[2] = tot0;
            tg_meta[3] = tot1;
            const uint n_mr1_tot = (tot0 >> 8u) & 0xFFu;
            const uint n_mr4_tot = (tot0 >> 16u) & 0xFFu;
            const uint bm16_b = (use_fast != 0u) ? kP3BucketBm16Fast : kP3BucketBm16Std;
            for (uint b = 0u; b < kP3NumBuckets; ++b) tg_bucket_totals[b] = 0u;
            tg_bucket_totals[kP3BucketMr1] = uint16_t(n_mr1_tot);
            tg_bucket_totals[kP3BucketMr4] = uint16_t(n_mr4_tot);
            tg_bucket_totals[bm16_b]       = uint16_t(tot1);
            uint acc = 0u;
            for (uint b = 0u; b < kP3NumBuckets; ++b) {
                tg_bucket_base_off[b] = uint16_t(acc);
                acc += uint(tg_bucket_totals[b]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pref0 = tg_sg_offs[sg].x + sp0;
    const uint pref1 = tg_sg_offs[sg].y + sp1;
    const uint row_off = pref0 & 0xFFu;
    const uint bm16_bucket = (tg_meta[0] != 0u) ? kP3BucketBm16Fast : kP3BucketBm16Std;

    if (tid < N) {
        atomic_store_explicit(&tg_cursor[tid], row_off, memory_order_relaxed);
        reinterpret_cast<device uint*>(A.expert_counts_ptr)[tid]  = c;
        reinterpret_cast<device uint*>(A.expert_offsets_ptr)[tid] = row_off;
        reinterpret_cast<device uint*>(A.expert_cursor_ptr)[tid]  = row_off;

        device TileDesc* tiles_base = reinterpret_cast<device TileDesc*>(A.tiles_bucket_ptr);
        auto emit_tile = [&](uint b_idx, uint local_idx, uint rows_t, uint p_start) {
            const uint gidx = uint(tg_bucket_base_off[b_idx]) + local_idx;
            if (gidx < A.bucket_tile_stride) {
                TileDesc td;
                td.expert_id = uint16_t(tid);
                td.rows      = uint16_t(rows_t);
                td.nt_idx    = 0u;
                td.bm_mode   = uint16_t(b_idx);
                td.row_start = p_start;
                td._pad      = 0u;
                tiles_base[gidx] = td;
            }
        };
        if (c > 0u) {
            if (is_mr1 != 0u) {
                emit_tile(kP3BucketMr1, (pref0 >> 8u) & 0xFFu, 1u, row_off);
            } else if (is_mr4 != 0u) {
                emit_tile(kP3BucketMr4, (pref0 >> 16u) & 0xFFu, c, row_off);
            } else {
                uint rem = c;
                uint p = row_off;
                uint cur = pref1;
                while (rem > 0u) {
                    const uint tk = min(rem, 16u);
                    emit_tile(bm16_bucket, cur++, tk, p);
                    p += tk;
                    rem -= tk;
                }
            }
        }
    }

    if (tid == 0u) {
        device uint* ind = reinterpret_cast<device uint*>(A.indirect_args_ptr);
        for (uint i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) ind[i] = 0u;
        device uint* bo = reinterpret_cast<device uint*>(A.indirect_args_ptr + kP3BucketOffByteOff);
        for (uint i = 0u; i < kP3BucketOffCount; ++i) bo[i] = 0u;

        uint total_tiles = 0u;
        for (uint b = 0u; b < kP3NumBuckets; ++b) {
            const uint nt_b = min(uint(tg_bucket_totals[b]), A.bucket_tile_stride);
            bo[b] = min(uint(tg_bucket_base_off[b]), A.bucket_tile_stride);
            total_tiles += nt_b;
            ind[b * 3u + 0u] = (nt_b > 0u) ? kC4W13Nt : 0u;
            ind[b * 3u + 1u] = nt_b;
            ind[b * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
            ind[(kP3W2IndBase + b) * 3u + 0u] = (nt_b > 0u) ? kC4W2_64Nt : 0u;
            ind[(kP3W2IndBase + b) * 3u + 1u] = nt_b;
            ind[(kP3W2IndBase + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
        }
        const uint max_c = tg_meta[1];
        const uint n_c1 = uint(tg_bucket_totals[kP3BucketMr1]);
        const uint n_c4 = n_c1 + uint(tg_bucket_totals[kP3BucketMr4]);
        const uint n_c8 = n_c4 + uint(tg_bucket_totals[kP3BucketBm16Std]) + uint(tg_bucket_totals[kP3BucketBm16Fast]);
        uint persist_kind = kP3PersistKindOff;
        uint persist_tiles = 0u;
        if (((A.flags & kP3FlagEnablePersist) != 0u) && total_tiles > 0u) {
            if (max_c == 1u && !disable_mr12 && A.M_slots <= 96u && n_c1 == total_tiles) {
                persist_kind = kP3PersistKindMr1Only;
                persist_tiles = n_c1;
            } else if (max_c <= 4u && A.M_slots <= 48u && n_c4 == total_tiles) {
                persist_kind = kP3PersistKindMixedC4;
                persist_tiles = n_c4;
            } else if (max_c <= 8u && A.M_slots <= 96u && (A.flags & kP3FlagEnablePersistMixedC8) != 0u && n_c8 == total_tiles) {
                persist_kind = kP3PersistKindMixedC8;
                persist_tiles = n_c8;
            }
        }
        bo[kP3BucketOffPersistNTilesIdx] = persist_tiles;
        bo[kP3BucketOffPersistKindIdx]   = persist_kind;
        if (persist_kind != kP3PersistKindOff) {
            for (uint b = 0u; b < kP3NumBuckets; ++b) {
                ind[(kP3W2IndBase + b) * 3u + 0u] = 0u;
                ind[(kP3W2IndBase + b) * 3u + 1u] = 0u;
                ind[(kP3W2IndBase + b) * 3u + 2u] = 0u;
            }
            ind[kP3W2PersistIndSlot * 3u + 0u] = kMaxPersistentTGs;
            ind[kP3W2PersistIndSlot * 3u + 1u] = 1u;
            ind[kP3W2PersistIndSlot * 3u + 2u] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint*  tok_sorted = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
    device float* rw_sorted  = reinterpret_cast<device float*>(A.rw_sorted_ptr);
    device uint*  inv_order  = reinterpret_cast<device uint*>(A.inv_order_ptr);
    if (tid < A.M_slots && tid < 96u) {
        const uint e = uint(tg_c_idx[tid]);
        if (e >= N) {
            inv_order[tid] = ~0u;
        } else {
            const uint pos = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
            const uint tok = tid / topk;
            tok_sorted[pos] = tok;
            rw_sorted[pos]  = tg_c_w[tid];
            inv_order[tid]  = pos;
            if (atomic_load_explicit(&tg_counts[e], memory_order_relaxed) >= 5u) {
                const uint gi = atomic_fetch_add_explicit(&tg_gather_n, 1u, memory_order_relaxed);
                if (gi < 96u) {
                    tg_gather_pos[gi] = uint8_t(pos);
                    tg_gather_tok[gi] = uint8_t(tok);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_gather = min(atomic_load_explicit(&tg_gather_n, memory_order_relaxed), 96u);
    if (n_gather > 0u) {
        const device uint4* x_src = reinterpret_cast<const device uint4*>(A.x_ptr);
        device uint4*       x_dst = reinterpret_cast<device uint4*>(A.x_sorted_ptr);
        for (uint g = 0u; g < n_gather; ++g) {
            const uint pos = uint(tg_gather_pos[g]);
            const uint tok = uint(tg_gather_tok[g]);
            if (tok < A.B) {
                const device uint4* sr = x_src + size_t(tok) * 640u;
                device uint4*       dr = x_dst + size_t(pos) * 640u;
                for (uint i = tid; i < 640u; i += 512u) dr[i] = sr[i];
            }
        }
    }
}

kernel void p8_gateb_direct_m16_1sg_target_512(
    constant P3MoeDispatchArgs&   A    [[buffer(0)]],
    constant P3MoeGateBFusedArgs& G    [[buffer(1)]],
    uint                          tid  [[thread_index_in_threadgroup]],
    uint                          sg   [[simdgroup_index_in_threadgroup]],
    uint                          lane [[thread_index_in_simdgroup]])
{
    threadgroup GateBDirectTg<384u> tg;
    static_assert(sizeof(tg) <= 4768u, "target 1-SG/row GateB TGMem must stay <= 4,768 B");
    p8_gateb_direct_m16_1sg_impl<384u, 6u, 3u>(A, G, tg, tid, sg, lane);
}

kernel void p8_gateb_direct_m16_1sg_mtp_512(
    constant P3MoeDispatchArgs&   A    [[buffer(0)]],
    constant P3MoeGateBFusedArgs& G    [[buffer(1)]],
    uint                          tid  [[thread_index_in_threadgroup]],
    uint                          sg   [[simdgroup_index_in_threadgroup]],
    uint                          lane [[thread_index_in_simdgroup]])
{
    threadgroup GateBDirectTg<128u> tg;
    static_assert(sizeof(tg) <= 4768u, "MTP 1-SG/row GateB TGMem must stay <= 4,768 B");
    p8_gateb_direct_m16_1sg_impl<128u, 3u, 1u>(A, G, tg, tid, sg, lane);
}

// 17. UP2-P05: Atomic-Free 1-TG 1024-Thread B=1 mHC Norm+AQ
kernel void p8_mhc_b1_norm_1tg_1024(
    const device bfloat*           h_old    [[buffer(0)]],
    const device bfloat*           sub_in   [[buffer(1)]],
    const device float*            post_in  [[buffer(2)]],
    const device float*            comb_in  [[buffer(3)]],
    const device float*            pre_in   [[buffer(4)]],
    const device bfloat*           norm_w   [[buffer(5)]],
    device bfloat*                 h_new    [[buffer(6)]],
    device float*                  partial  [[buffer(7)]],
    device bfloat*                 x_out    [[buffer(8)]],
    device bfloat*                 xq_out   [[buffer(9)]],
    constant P8MhcParams&          P        [[buffer(10)]],
    constant P8MhcCaptureArgs&     cap      [[buffer(11)]],
    uint                           tid      [[thread_index_in_threadgroup]],
    uint                           sg       [[simdgroup_index_in_threadgroup]],
    uint                           lane     [[thread_index_in_simdgroup]])
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    const bool do_cap = (cap.dst_ptr != 0ULL && cap.num_rows > 0u);
    float p_sq_thr = 0.0f;
    float h_sq_thr = 0.0f;
    float pbf_r[5];
    const float pr0 = pre_in[0], pr1 = pre_in[1], pr2 = pre_in[2], pr3 = pre_in[3];
    const float po0 = post_in[0], po1 = post_in[1], po2 = post_in[2], po3 = post_in[3];
    float cm[16];
    if (kMhcPost) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; ++i) cm[i] = comb_in[i];
    }

    #pragma clang loop unroll(full)
    for (int it = 0; it < 5; ++it) {
        const uint d = uint(it) * 1024u + tid;
        bfloat b0v, b1v, b2v, b3v;
        if (kMhcPost) {
            const float r0 = float(h_old[0ul * size_t(D) + size_t(d)]);
            const float r1 = float(h_old[1ul * size_t(D) + size_t(d)]);
            const float r2 = float(h_old[2ul * size_t(D) + size_t(d)]);
            const float r3 = float(h_old[3ul * size_t(D) + size_t(d)]);
            const float sv = float(sub_in[size_t(d)]);
            float hn_f[4];
            #pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                float sm = 0.0f;
                if (kMhcUseFma) {
                    sm = fma(cm[0 * 4 + s], r0, sm);
                    sm = fma(cm[1 * 4 + s], r1, sm);
                    sm = fma(cm[2 * 4 + s], r2, sm);
                    sm = fma(cm[3 * 4 + s], r3, sm);
                } else {
                    sm += cm[0 * 4 + s] * r0;
                    sm += cm[1 * 4 + s] * r1;
                    sm += cm[2 * 4 + s] * r2;
                    sm += cm[3 * 4 + s] * r3;
                }
                const float po = (s == 0) ? po0 : ((s == 1) ? po1 : ((s == 2) ? po2 : po3));
                hn_f[s] = po * sv + sm;
            }
            b0v = bfloat(hn_f[0]); b1v = bfloat(hn_f[1]);
            b2v = bfloat(hn_f[2]); b3v = bfloat(hn_f[3]);
            h_new[0ul * size_t(D) + size_t(d)] = b0v;
            h_new[1ul * size_t(D) + size_t(d)] = b1v;
            h_new[2ul * size_t(D) + size_t(d)] = b2v;
            h_new[3ul * size_t(D) + size_t(d)] = b3v;
        } else {
            b0v = h_old[0ul * size_t(D) + size_t(d)];
            b1v = h_old[1ul * size_t(D) + size_t(d)];
            b2v = h_old[2ul * size_t(D) + size_t(d)];
            b3v = h_old[3ul * size_t(D) + size_t(d)];
        }
        const float f0 = float(b0v), f1 = float(b1v), f2 = float(b2v), f3 = float(b3v);
        if (do_cap && 0u >= cap.row_offset && 0u < cap.row_offset + cap.num_rows) {
            const uint r_cap = 0u - cap.row_offset;
            const uint64_t cap_off = (uint64_t(r_cap) * uint64_t(cap.num_taps) + uint64_t(cap.tap_idx)) * uint64_t(D) + uint64_t(d);
            reinterpret_cast<device bfloat*>(cap.dst_ptr)[cap_off] = bfloat(0.25f * (((f0 + f1) + f2) + f3));
        }
        h_sq_thr += (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
        const float pf = (f0 * pr0 + f1 * pr1) + (f2 * pr2 + f3 * pr3);
        const float pbf = float(bfloat(pf));
        pbf_r[it] = pbf;
        p_sq_thr += pbf * pbf;
    }

    const float hs_sg = simd_sum(h_sq_thr);
    const float ps_sg = simd_sum(p_sq_thr);
    threadgroup float tg_h[32], tg_p[32], tg_inv_p[1];
    if (lane == 0u) {
        tg_h[sg] = hs_sg;
        tg_p[sg] = ps_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float h_tot = simd_sum(tg_h[lane]);
        if (lane == 0u) partial[kMhcB1InvHFloatOff] = 1.0f / metal::precise::sqrt(h_tot / float(4u * D) + P.norm_eps);
    } else if (sg == 1u) {
        const float p_tot = simd_sum(tg_p[lane]);
        if (lane == 0u) tg_inv_p[0] = 1.0f / metal::precise::sqrt(p_tot / float(D) + P.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_inv_p[0];

    #pragma clang loop unroll(full)
    for (int it = 0; it < 5; ++it) {
        const uint d = uint(it) * 1024u + tid;
        const bfloat x_bf = bfloat((pbf_r[it] * inv_rms) * float(norm_w[d]));
        if (kMhcNeedX) x_out[d] = x_bf;
        if (kMhcDoQuant) {
            const float xf = float(x_bf);
            const float amax = max(simd_max(abs(xf)), 1e-4f);
            const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc = as_type<float>(uint(e + 127) << 23);
            xq_out[d] = bfloat(p8_round_fp8_val_exp(xf, e, sc));
        }
    }
}

// 18 & 19. UP2-P05: 1-Pass Persistent mHC (A2a 80-TG BD=64 & A2b 160-TG BD=32)
template <int BD, int N_TILES>
static inline void p8_mhc_1pass_a2_impl(
    constant P8Mhc1PassArgs&             A,
    constant P8MhcCaptureArgs&           cap,
    device coherent(device) atomic_uint* bar_buf,
    threadgroup bfloat*                  tg_pre_bf,
    threadgroup float*                   tg_h_tile,
    threadgroup float*                   tg_col,
    threadgroup float*                   tg_red,
    threadgroup float*                   tg_hsq,
    threadgroup float*                   tg_psq,
    threadgroup uint*                    tg_sense,
    uint                                 tg_id,
    uint                                 tid,
    uint                                 sg,
    uint                                 lane)
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    const uint M = A.m_rows;
    if (M == 0u || M > 64u || tg_id >= uint(N_TILES)) return;
    const bool do_cap = (cap.dst_ptr != 0ULL && cap.num_rows > 0u);

    const device bfloat* h_old   = reinterpret_cast<const device bfloat*>(A.h_old_ptr);
    const device bfloat* sub_in  = reinterpret_cast<const device bfloat*>(A.sub_in_ptr);
    const device float*  pre_in  = reinterpret_cast<const device float*>(A.pre_in_ptr);
    const device float*  post_in = reinterpret_cast<const device float*>(A.post_in_ptr);
    const device float*  comb_in = reinterpret_cast<const device float*>(A.comb_in_ptr);
    const device float*  fn_w    = reinterpret_cast<const device float*>(A.fn_ptr);
    const device float*  scale_w = reinterpret_cast<const device float*>(A.scale_ptr);
    const device float*  base_w  = reinterpret_cast<const device float*>(A.base_ptr);
    const device bfloat* norm_w  = reinterpret_cast<const device bfloat*>(A.norm_w_ptr);
    device bfloat*       h_new   = reinterpret_cast<device bfloat*>(A.h_new_ptr);
    device bfloat*       x_out   = reinterpret_cast<device bfloat*>(A.x_out_ptr);
    device bfloat*       xq_out  = reinterpret_cast<device bfloat*>(A.xq_out_ptr);
    device float*        pre_out = reinterpret_cast<device float*>(A.pre_out_ptr);
    device float*        post_out= reinterpret_cast<device float*>(A.post_out_ptr);
    device float*        comb_out= reinterpret_cast<device float*>(A.comb_out_ptr);
    device coherent(device) float* partial = reinterpret_cast<device coherent(device) float*>(A.partial_ptr);

    device coherent(device) float* p_sq_buf   = partial;
    device coherent(device) float* fn_hsq_buf = partial + kMhcA2FnHsqFloatOff;
    device coherent(device) atomic_uint* bar_cnt   = bar_buf;
    device coherent(device) atomic_uint* bar_sense = bar_buf + 32u;

    const bool skip_final_post = ((A.flags & 8u) != 0u);
    const uint d_base = tg_id * uint(BD);

    if (tid == 0u) {
        tg_sense[0] = atomic_load_explicit(bar_sense, memory_order_acquire, mem_flags::mem_device);
    }

    for (uint m = 0u; m < M; ++m) {
        const float pr0 = pre_in[m * 4u + 0u];
        const float pr1 = pre_in[m * 4u + 1u];
        const float pr2 = pre_in[m * 4u + 2u];
        const float pr3 = pre_in[m * 4u + 3u];
        const float po0 = post_in[m * 4u + 0u];
        const float po1 = post_in[m * 4u + 1u];
        const float po2 = post_in[m * 4u + 2u];
        const float po3 = post_in[m * 4u + 3u];
        float cm[16];
        if (kMhcPost) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) cm[i] = comb_in[m * 16u + uint(i)];
        }

        float hs_loc = 0.0f, ps_loc = 0.0f;
        float h_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (tid < uint(BD)) {
            const uint d = d_base + tid;
            const size_t h_off = size_t(m) * 4ul * size_t(D) + size_t(d);
            bfloat b0v, b1v, b2v, b3v;
            if (kMhcPost) {
                const float r0 = float(h_old[h_off + 0ul * size_t(D)]);
                const float r1 = float(h_old[h_off + 1ul * size_t(D)]);
                const float r2 = float(h_old[h_off + 2ul * size_t(D)]);
                const float r3 = float(h_old[h_off + 3ul * size_t(D)]);
                const float sv = float(sub_in[size_t(m) * size_t(D) + size_t(d)]);
                float hn_f[4];
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    float sm = 0.0f;
                    if (kMhcUseFma) {
                        sm = fma(cm[0 * 4 + s], r0, sm);
                        sm = fma(cm[1 * 4 + s], r1, sm);
                        sm = fma(cm[2 * 4 + s], r2, sm);
                        sm = fma(cm[3 * 4 + s], r3, sm);
                    } else {
                        sm += cm[0 * 4 + s] * r0;
                        sm += cm[1 * 4 + s] * r1;
                        sm += cm[2 * 4 + s] * r2;
                        sm += cm[3 * 4 + s] * r3;
                    }
                    const float po = (s == 0) ? po0 : ((s == 1) ? po1 : ((s == 2) ? po2 : po3));
                    hn_f[s] = po * sv + sm;
                }
                b0v = bfloat(hn_f[0]); b1v = bfloat(hn_f[1]);
                b2v = bfloat(hn_f[2]); b3v = bfloat(hn_f[3]);
                h_new[h_off + 0ul * size_t(D)] = b0v;
                h_new[h_off + 1ul * size_t(D)] = b1v;
                h_new[h_off + 2ul * size_t(D)] = b2v;
                h_new[h_off + 3ul * size_t(D)] = b3v;
            } else {
                b0v = h_old[h_off + 0ul * size_t(D)];
                b1v = h_old[h_off + 1ul * size_t(D)];
                b2v = h_old[h_off + 2ul * size_t(D)];
                b3v = h_old[h_off + 3ul * size_t(D)];
            }
            const float f0 = float(b0v), f1 = float(b1v), f2 = float(b2v), f3 = float(b3v);
            h_vals[0] = f0; h_vals[1] = f1; h_vals[2] = f2; h_vals[3] = f3;
            if (do_cap && m >= cap.row_offset && m < cap.row_offset + cap.num_rows) {
                const uint r_cap = m - cap.row_offset;
                const uint64_t cap_off = (uint64_t(r_cap) * uint64_t(cap.num_taps) + uint64_t(cap.tap_idx)) * uint64_t(D) + uint64_t(d);
                reinterpret_cast<device bfloat*>(cap.dst_ptr)[cap_off] = bfloat(0.25f * (((f0 + f1) + f2) + f3));
            }
            hs_loc = (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
            const float pf = (f0 * pr0 + f1 * pr1) + (f2 * pr2 + f3 * pr3);
            const bfloat pbf_b = bfloat(pf);
            tg_pre_bf[m * uint(BD) + tid] = pbf_b;
            const float pbf = float(pbf_b);
            ps_loc = pbf * pbf;
        }
        const float hs_sg = simd_sum(hs_loc);
        const float ps_sg = simd_sum(ps_loc);
        if (lane == 0u) {
            tg_hsq[sg] = hs_sg;
            tg_psq[sg] = ps_sg;
        }

        if (!skip_final_post) {
            if (tid < uint(BD)) {
                tg_h_tile[0 * BD + int(tid)] = h_vals[0];
                tg_h_tile[1 * BD + int(tid)] = h_vals[1];
                tg_h_tile[2 * BD + int(tid)] = h_vals[2];
                tg_h_tile[3 * BD + int(tid)] = h_vals[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int r_i = 0; r_i < 6; ++r_i) {
                const uint j = sg * 6u + uint(r_i);
                float sum = 0.0f;
                float comp = 0.0f;
                for (uint d_loc = lane; d_loc < uint(BD); d_loc += 32u) {
                    const uint gd = d_base + d_loc;
                    #pragma clang loop unroll(full)
                    for (uint s = 0u; s < 4u; ++s) {
                        const float prod = tg_h_tile[int(s) * BD + int(d_loc)] * fn_w[(size_t(j) * 4ul + size_t(s)) * size_t(D) + size_t(gd)];
                        const float y = prod - comp;
                        const float t = sum + y;
                        comp = (t - sum) - y;
                        sum = t;
                    }
                }
                const float row_sum = simd_sum(sum);
                if (lane == 0u) {
                    fn_hsq_buf[(size_t(m) * uint(N_TILES) + tg_id) * 25ul + j] = row_sum;
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            const float h_tot = (tg_hsq[0] + tg_hsq[1]) + (tg_hsq[2] + tg_hsq[3]);
            const float p_tot = (tg_psq[0] + tg_psq[1]) + (tg_psq[2] + tg_psq[3]);
            p_sq_buf[size_t(m) * uint(N_TILES) + tg_id] = p_tot;
            fn_hsq_buf[(size_t(m) * uint(N_TILES) + tg_id) * 25ul + 24ul] = h_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint prev_sense = tg_sense[0];
        const uint prev = atomic_fetch_add_explicit(bar_cnt, 1u, memory_order_acq_rel, mem_flags::mem_device);
        if (prev == uint(N_TILES - 1)) {
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed, mem_flags::mem_device);
            atomic_store_explicit(bar_sense, prev_sense ^ 1u, memory_order_release, mem_flags::mem_device);
        } else {
            while (atomic_load_explicit(bar_sense, memory_order_acquire, mem_flags::mem_device) == prev_sense) {
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (kMhcNeedX || kMhcDoQuant) {
        for (uint m = 0u; m < M; ++m) {
            float p_part = 0.0f;
            for (uint t = lane; t < uint(N_TILES); t += 32u) {
                p_part += p_sq_buf[size_t(m) * uint(N_TILES) + t];
            }
            const float p_tot = simd_sum(p_part);
            if (lane == 0u) tg_red[sg] = p_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = 1.0f / metal::precise::sqrt(tg_red[0] / float(D) + A.norm_eps);
            constexpr uint N_GRPS = uint(BD / 32);
            if (sg < N_GRPS) {
                const uint d_loc = sg * 32u + lane;
                const uint gd = d_base + d_loc;
                const bfloat x_bf = bfloat((float(tg_pre_bf[m * uint(BD) + d_loc]) * inv_rms) * float(norm_w[gd]));
                if (kMhcNeedX) x_out[size_t(m) * size_t(D) + size_t(gd)] = x_bf;
                if (kMhcDoQuant) {
                    const float xf = float(x_bf);
                    const float amax = max(simd_max(abs(xf)), 1e-4f);
                    const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
                    const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
                    const float sc = as_type<float>(uint(e + 127) << 23);
                    xq_out[size_t(m) * size_t(D) + size_t(gd)] = bfloat(p8_round_fp8_val_exp(xf, e, sc));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!skip_final_post && tg_id < M && sg == 0u) {
        const uint m = tg_id;
        float h_part = 0.0f;
        for (uint t = lane; t < uint(N_TILES); t += 32u) {
            h_part += fn_hsq_buf[(size_t(m) * uint(N_TILES) + t) * 25ul + 24ul];
        }
        const float h_tot = simd_sum(h_part);
        const float inv_h = 1.0f / metal::precise::sqrt(h_tot / float(4u * D) + A.norm_eps);

        float fn_val = 0.0f;
        if (lane < 24u) {
            float fs = 0.0f;
            for (uint t = 0u; t < uint(N_TILES); ++t) {
                fs += fn_hsq_buf[(size_t(m) * uint(N_TILES) + t) * 25ul + lane];
            }
            fn_val = fs;
        }
        if (lane < 24u) tg_col[lane] = fn_val;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 16u) {
            const float heps = A.hc_eps;
            if (lane < 4u) {
                const float z0 = (tg_col[lane] * inv_h) * scale_w[0] + base_w[lane];
                pre_out[size_t(m) * 4ul + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
                const float z1 = (tg_col[4u + lane] * inv_h) * scale_w[1] + base_w[4u + lane];
                post_out[size_t(m) * 4ul + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
            }
            const uint r = lane >> 2;
            const uint c = lane & 3u;
            const float logit = (tg_col[8u + lane] * inv_h) * scale_w[2] + base_w[8u + lane];
            float rmax = logit;
            rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
            const float ev = metal::precise::exp(logit - rmax);
            float esum = ev;
            esum += simd_shuffle_xor(esum, 1u);
            esum += simd_shuffle_xor(esum, 2u);
            float value = (ev / esum) + heps;
            for (uint it = 0u; it < A.sinkhorn_iters; ++it) {
                if (it > 0u) {
                    float total = 0.0f;
                    for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, r * 4u + i) + total;
                    value /= (total + heps);
                }
                float total = 0.0f;
                for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, i * 4u + c) + total;
                value /= (total + heps);
            }
            comb_out[size_t(m) * 16ul + lane] = value;
        }
    }
}

kernel void p8_mhc_1pass_a2a_80tg(
    constant P8Mhc1PassArgs&             A       [[buffer(0)]],
    constant P8MhcCaptureArgs&           cap     [[buffer(1)]],
    device coherent(device) atomic_uint* bar_buf [[buffer(2)]],
    uint                                 tg_id   [[threadgroup_position_in_grid]],
    uint                                 tid     [[thread_index_in_threadgroup]],
    uint                                 sg      [[simdgroup_index_in_threadgroup]],
    uint                                 lane    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat tg_pre_bf[64 * 64];
    threadgroup float  tg_h_tile[4 * 64];
    threadgroup float  tg_col[24];
    threadgroup float  tg_red[4];
    threadgroup float  tg_hsq[4];
    threadgroup float  tg_psq[4];
    threadgroup uint   tg_sense[1];
    p8_mhc_1pass_a2_impl<64, 80>(A, cap, bar_buf, tg_pre_bf, tg_h_tile, tg_col, tg_red, tg_hsq, tg_psq, tg_sense, tg_id, tid, sg, lane);
}

kernel void p8_mhc_1pass_a2b_160tg(
    constant P8Mhc1PassArgs&             A       [[buffer(0)]],
    constant P8MhcCaptureArgs&           cap     [[buffer(1)]],
    device coherent(device) atomic_uint* bar_buf [[buffer(2)]],
    uint                                 tg_id   [[threadgroup_position_in_grid]],
    uint                                 tid     [[thread_index_in_threadgroup]],
    uint                                 sg      [[simdgroup_index_in_threadgroup]],
    uint                                 lane    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat tg_pre_bf[64 * 32];
    threadgroup float  tg_h_tile[4 * 32];
    threadgroup float  tg_col[24];
    threadgroup float  tg_red[4];
    threadgroup float  tg_hsq[4];
    threadgroup float  tg_psq[4];
    threadgroup uint   tg_sense[1];
    p8_mhc_1pass_a2_impl<32, 160>(A, cap, bar_buf, tg_pre_bf, tg_h_tile, tg_col, tg_red, tg_hsq, tg_psq, tg_sense, tg_id, tid, sg, lane);
}

// 20..22. UP2-P05 D4-P3: Split-Overlap Batched mHC (norm_only, fn_gemm, sinkhorn)
kernel void p8_mhc_d4p3_norm_only_batched(
    const device bfloat*       h_old    [[buffer(0)]],
    const device bfloat*       sub_in   [[buffer(1)]],
    const device float*        post_in  [[buffer(2)]],
    const device float*        comb_in  [[buffer(3)]],
    const device float*        pre_in   [[buffer(4)]],
    const device bfloat*       norm_w   [[buffer(5)]],
    device bfloat*             h_new    [[buffer(6)]],
    device float*              partial  [[buffer(7)]],
    device bfloat*             x_out    [[buffer(8)]],
    device bfloat*             xq_out   [[buffer(9)]],
    constant P8MhcParams&      P        [[buffer(10)]],
    constant P8MhcCaptureArgs& cap      [[buffer(11)]],
    uint                       m        [[threadgroup_position_in_grid]],
    uint                       tid      [[thread_index_in_threadgroup]],
    uint                       sg       [[simdgroup_index_in_threadgroup]],
    uint                       lane     [[thread_index_in_simdgroup]])
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    if (m >= P.m_rows) return;
    const bool do_cap = (cap.dst_ptr != 0ULL && cap.num_rows > 0u);
    const float pr0 = pre_in[m * 4u + 0u], pr1 = pre_in[m * 4u + 1u], pr2 = pre_in[m * 4u + 2u], pr3 = pre_in[m * 4u + 3u];
    const float po0 = post_in[m * 4u + 0u], po1 = post_in[m * 4u + 1u], po2 = post_in[m * 4u + 2u], po3 = post_in[m * 4u + 3u];
    float cm[16];
    if (kMhcPost) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; ++i) cm[i] = comb_in[m * 16u + uint(i)];
    }

    float pbf_r[20];
    float h_sq_thr = 0.0f;
    float p_sq_thr = 0.0f;
    for (uint g = 0u; g < 20u; ++g) {
        const uint d = (g * 8u + sg) * 32u + lane;
        const size_t h_off = size_t(m) * 4ul * size_t(D) + size_t(d);
        bfloat b0v, b1v, b2v, b3v;
        if (kMhcPost) {
            const float r0 = float(h_old[h_off + 0ul * size_t(D)]);
            const float r1 = float(h_old[h_off + 1ul * size_t(D)]);
            const float r2 = float(h_old[h_off + 2ul * size_t(D)]);
            const float r3 = float(h_old[h_off + 3ul * size_t(D)]);
            const float sv = float(sub_in[size_t(m) * size_t(D) + size_t(d)]);
            float hn_f[4];
            #pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                float sm = 0.0f;
                if (kMhcUseFma) {
                    sm = fma(cm[0 * 4 + s], r0, sm);
                    sm = fma(cm[1 * 4 + s], r1, sm);
                    sm = fma(cm[2 * 4 + s], r2, sm);
                    sm = fma(cm[3 * 4 + s], r3, sm);
                } else {
                    sm += cm[0 * 4 + s] * r0;
                    sm += cm[1 * 4 + s] * r1;
                    sm += cm[2 * 4 + s] * r2;
                    sm += cm[3 * 4 + s] * r3;
                }
                const float po = (s == 0) ? po0 : ((s == 1) ? po1 : ((s == 2) ? po2 : po3));
                hn_f[s] = po * sv + sm;
            }
            b0v = bfloat(hn_f[0]); b1v = bfloat(hn_f[1]);
            b2v = bfloat(hn_f[2]); b3v = bfloat(hn_f[3]);
            h_new[h_off + 0ul * size_t(D)] = b0v;
            h_new[h_off + 1ul * size_t(D)] = b1v;
            h_new[h_off + 2ul * size_t(D)] = b2v;
            h_new[h_off + 3ul * size_t(D)] = b3v;
        } else {
            b0v = h_old[h_off + 0ul * size_t(D)];
            b1v = h_old[h_off + 1ul * size_t(D)];
            b2v = h_old[h_off + 2ul * size_t(D)];
            b3v = h_old[h_off + 3ul * size_t(D)];
        }
        const float f0 = float(b0v), f1 = float(b1v), f2 = float(b2v), f3 = float(b3v);
        if (do_cap && m >= cap.row_offset && m < cap.row_offset + cap.num_rows) {
            const uint r_cap = m - cap.row_offset;
            const uint64_t cap_off = (uint64_t(r_cap) * uint64_t(cap.num_taps) + uint64_t(cap.tap_idx)) * uint64_t(D) + uint64_t(d);
            reinterpret_cast<device bfloat*>(cap.dst_ptr)[cap_off] = bfloat(0.25f * (((f0 + f1) + f2) + f3));
        }
        h_sq_thr += (f0 * f0 + f1 * f1) + (f2 * f2 + f3 * f3);
        const float pf = (f0 * pr0 + f1 * pr1) + (f2 * pr2 + f3 * pr3);
        const float pbf = float(bfloat(pf));
        pbf_r[g] = pbf;
        p_sq_thr += pbf * pbf;
    }

    const float hs_sg = simd_sum(h_sq_thr);
    const float ps_sg = simd_sum(p_sq_thr);
    threadgroup float tg_h[8], tg_p[8], tg_inv_p[1];
    if (lane == 0u) { tg_h[sg] = hs_sg; tg_p[sg] = ps_sg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float h_tot = simd_sum((lane < 8u) ? tg_h[lane] : 0.0f);
        if (lane == 0u && m < 256u) partial[m] = 1.0f / metal::precise::sqrt(h_tot / float(4u * D) + P.norm_eps);
    } else if (sg == 1u) {
        const float p_tot = simd_sum((lane < 8u) ? tg_p[lane] : 0.0f);
        if (lane == 0u) tg_inv_p[0] = 1.0f / metal::precise::sqrt(p_tot / float(D) + P.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_inv_p[0];
    (void)tid;

    for (uint g = 0u; g < 20u; ++g) {
        const uint d = (g * 8u + sg) * 32u + lane;
        const bfloat x_bf = bfloat((pbf_r[g] * inv_rms) * float(norm_w[d]));
        if (kMhcNeedX) x_out[size_t(m) * size_t(D) + size_t(d)] = x_bf;
        if (kMhcDoQuant) {
            const float xf = float(x_bf);
            const float amax = max(simd_max(abs(xf)), 1e-4f);
            const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc = as_type<float>(uint(e + 127) << 23);
            xq_out[size_t(m) * size_t(D) + size_t(d)] = bfloat(p8_round_fp8_val_exp(xf, e, sc));
        }
    }
}

kernel void p8_mhc_d4p3_fn_gemm_batched(
    const device bfloat*  h_in    [[buffer(0)]],
    const device float*   fn      [[buffer(1)]],
    device float*         partial [[buffer(2)]],
    constant P8MhcParams& P       [[buffer(3)]],
    uint                  tg_id   [[threadgroup_position_in_grid]],
    uint                  tid     [[thread_index_in_threadgroup]],
    uint                  sg      [[simdgroup_index_in_threadgroup]],
    uint                  lane    [[thread_index_in_simdgroup]])
{
    if (tg_id >= 96u || P.m_rows == 0u || P.m_rows > 256u) return;
    const uint row = tg_id >> 2;
    const uint ks  = tg_id & 3u;
    const uint k0  = ks * 5120u;
    const uint k1  = k0 + 5120u;
    const device float* fn_row = fn + size_t(row) * 20480ul;
    threadgroup float sg_red[4];

    for (uint m = 0u; m < P.m_rows; ++m) {
        const device bfloat* hm = h_in + size_t(m) * 20480ul;
        float acc = 0.0f;
        for (uint k = k0 + tid * 4u; k < k1; k += 512u) {
            const float4 hv = float4(*reinterpret_cast<const device vec<bfloat, 4>*>(hm + k));
            const float4 wv = *reinterpret_cast<const device float4*>(fn_row + k);
            acc += dot(hv, wv);
        }
        acc = simd_sum(acc);
        if (lane == 0u) sg_red[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            partial[kMhcD4P3FnFloatOff + (size_t(m) * 24ul + row) * 4ul + ks] =
                (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void p8_mhc_d4p3_sinkhorn_batched(
    const device float*   scale    [[buffer(0)]],
    const device float*   base     [[buffer(1)]],
    const device float*   partial  [[buffer(2)]],
    device float*         pre_out  [[buffer(3)]],
    device float*         post_out [[buffer(4)]],
    device float*         comb_out [[buffer(5)]],
    constant P8MhcParams& P        [[buffer(6)]],
    uint                  m        [[threadgroup_position_in_grid]],
    uint                  lane     [[thread_index_in_simdgroup]])
{
    if (m >= P.m_rows || m >= 256u) return;
    threadgroup float tg_col[24];
    if (lane < 24u) {
        const uint b4 = kMhcD4P3FnFloatOff + (m * 24u + lane) * 4u;
        tg_col[lane] = (partial[b4] + partial[b4 + 1u]) + (partial[b4 + 2u] + partial[b4 + 3u]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 16u) {
        const float inv_h = partial[m];
        const float heps = P.hc_eps;
        if (lane < 4u) {
            const float z0 = (tg_col[lane] * inv_h) * scale[0] + base[lane];
            pre_out[size_t(m) * 4ul + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (tg_col[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[size_t(m) * 4ul + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2;
        const uint c = lane & 3u;
        const float logit = (tg_col[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        const float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;
        const uint iters = P.sinkhorn_iters;
        for (uint iteration = 0u; iteration < iters; ++iteration) {
            if (iteration > 0u) {
                float total = 0.0f;
                for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, r * 4u + i) + total;
                value /= (total + heps);
            }
            float total = 0.0f;
            for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, i * 4u + c) + total;
            value /= (total + heps);
        }
        comb_out[size_t(m) * 16ul + lane] = value;
    }
}

// 23. UP3-P08 Mode B: p8_mhc_k2_prefill_g64bf16 (Sinkhorn + RMSNorm + fused g64+BF16 INT8 Stage A)
kernel void p8_mhc_k2_prefill_g64bf16(
    const device float*    partial  [[buffer(0)]],
    const device bfloat*   pre_bf16 [[buffer(1)]],
    const device bfloat*   norm_w   [[buffer(2)]],
    const device float*    scale    [[buffer(3)]],
    const device float*    base     [[buffer(4)]],
    device float*          pre_out  [[buffer(5)]],
    device float*          post_out [[buffer(6)]],
    device float*          comb_out [[buffer(7)]],
    device bfloat*         x_out    [[buffer(8)]],
    device bfloat*         xq_out   [[buffer(9)]],
    constant P8MhcParams&  P        [[buffer(10)]],
    device int8_t*         x_i8_out [[buffer(11)]],
    device bfloat*         x_sc_out [[buffer(12)]],
    uint                   row      [[threadgroup_position_in_grid]],
    uint                   tid      [[thread_index_in_threadgroup]],
    uint                   lane     [[thread_index_in_simdgroup]],
    uint                   sg       [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    const uint bd_eff = (kMhcBd > 0) ? uint(kMhcBd) : 256u;
    const uint N_TILES = kDim / bd_eff;
    if (row >= P.m_rows) return;
    const bool skip_final = (P.flags & 8u) != 0u;
    const bool emit_i8    = (P.flags & 16u) != 0u;

    threadgroup float red[26];
    const device float* pp = partial + size_t(row) * (size_t(N_TILES) * 26ul);
    if (skip_final) {
        if (tid < 4u) {
            float sum = 0.0f, comp = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = tid; k < N_TILES; k += 4u) {
                const float v = pp[k * 26u + 25u];
                const float t = sum + v;
                comp += (abs(sum) >= abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
                sum = t;
            }
            float tot = sum + comp;
            tot += simd_shuffle_xor(tot, 1u);
            tot += simd_shuffle_xor(tot, 2u);
            if (tid == 0u) red[25] = tot;
        }
    } else if (tid < 26u * 4u) {
        const uint col = tid >> 2;
        const uint grp = tid & 3u;
        float sum = 0.0f, comp = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = grp; k < N_TILES; k += 4u) {
            const float v = pp[k * 26u + col];
            const float t = sum + v;
            comp += (abs(sum) >= abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
            sum = t;
        }
        float tot = sum + comp;
        tot += simd_shuffle_xor(tot, 1u);
        tot += simd_shuffle_xor(tot, 2u);
        if (grp == 0u) red[col] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = 1.0f / metal::precise::sqrt(red[25] / float(D) + P.norm_eps);

    if (!skip_final && sg == 0u && lane < 16u) {
        const float inv_h = 1.0f / metal::precise::sqrt(red[24] / float(4u * D) + P.norm_eps);
        const float heps = P.hc_eps;
        if (lane < 4u) {
            const float z0 = (red[lane] * inv_h) * scale[0] + base[lane];
            pre_out[row * 4u + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (red[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[row * 4u + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2;
        const uint c = lane & 3u;
        const float logit = (red[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        const float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;
        const uint iters = P.sinkhorn_iters;
        for (uint iteration = 0u; iteration < iters; ++iteration) {
            if (iteration > 0u) {
                float total = 0.0f;
                for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, r * 4u + i) + total;
                value /= (total + heps);
            }
            float total = 0.0f;
            for (uint i = 0u; i < 4u; ++i) total = simd_shuffle(value, i * 4u + c) + total;
            value /= (total + heps);
        }
        comb_out[row * 16u + lane] = value;
    }

    const device bfloat* pin = pre_bf16 + size_t(row) * size_t(D);
    device bfloat* xout = x_out + size_t(row) * size_t(D);
    device bfloat* xqout = xq_out + size_t(row) * size_t(D);
    device int8_t* xi8 = x_i8_out + size_t(row) * size_t(D);
    device bfloat* xsc = x_sc_out + size_t(row) * size_t(D >> 6u);

    for (uint g64 = sg; g64 < (D >> 6u); g64 += 8u) {
        const uint d0 = g64 * 64u + lane;
        const uint d1 = d0 + 32u;
        const bfloat xb0 = bfloat((float(pin[d0]) * inv_rms) * float(norm_w[d0]));
        const bfloat xb1 = bfloat((float(pin[d1]) * inv_rms) * float(norm_w[d1]));
        if (kMhcNeedX) {
            xout[d0] = xb0;
            xout[d1] = xb1;
        }
        if (kMhcDoQuant) {
            const float f0 = float(xb0);
            const float amax0 = max(simd_max(abs(f0)), 1e-4f);
            const uint pb0 = as_type<uint>(amax0 * (1.0f / 448.0f));
            const int e0 = clamp(int((pb0 >> 23) & 255u) - 127 + int((pb0 & 0x7FFFFFu) != 0u), -126, 127);
            xqout[d0] = bfloat(p8_round_fp8_val_exp(f0, e0, as_type<float>(uint(e0 + 127) << 23)));

            const float f1 = float(xb1);
            const float amax1 = max(simd_max(abs(f1)), 1e-4f);
            const uint pb1 = as_type<uint>(amax1 * (1.0f / 448.0f));
            const int e1 = clamp(int((pb1 >> 23) & 255u) - 127 + int((pb1 & 0x7FFFFFu) != 0u), -126, 127);
            xqout[d1] = bfloat(p8_round_fp8_val_exp(f1, e1, as_type<float>(uint(e1 + 127) << 23)));
        }
        if (emit_i8) {
            const float v0 = float(xb0);
            const float v1 = float(xb1);
            const float amax = simd_max(max(metal::abs(v0), metal::abs(v1)));
            const bfloat sc_b = (amax > 0.0f) ? bfloat(amax * (1.0f / 127.0f)) : bfloat(0.0f);
            const float sc_f = float(sc_b);
            const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            xi8[d0] = int8_t(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f));
            xi8[d1] = int8_t(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f));
            if (lane == 0u) xsc[g64] = sc_b;
        }
    }
}

// 24..26. UP3-P09: P-A1-slim (16 KiB static TGMem) + 20/80-bin Kahan consumer
static inline uint p8_pa1_has_e4m3_nan_x4(uint p) {
    return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

static inline ushort p8_pa1_scale_low_to_bf16_u16_exact(float f, uchar sc) {
    const float f_hi = f * as_type<float>(uint(sc + 32u) << 23);
    const uint u = as_type<uint>(f_hi);
    const uint sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) return ushort(sign16);
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return ushort(sign16 | (uint(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp;
    if (shift >= 9) return ushort(sign16);
    const uint sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint q = sig8 >> uint(shift);
    const uint rem = sig8 & ((1u << uint(shift)) - 1u);
    const uint half_bit = 1u << uint(shift - 1);
    const uint inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return ushort(sign16 | (q + inc));
}

static inline void p8_pa1_decode_fp8_x4_edge(uint p, uchar sc_u8, thread bfloat* out) {
    if (sc_u8 == 255u) {
        const bfloat qnan = as_type<bfloat>(ushort(0x7FC0u));
        out[0] = qnan; out[1] = qnan; out[2] = qnan; out[3] = qnan;
        return;
    }
    if (sc_u8 < 10u) {
        const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
        const uint q = p >> 8;
        const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
        out[0] = as_type<bfloat>(((p & 0x7Fu) == 0x7Fu)         ? ushort(0x7FC0u) : p8_pa1_scale_low_to_bf16_u16_exact(f02.x, sc_u8));
        out[1] = as_type<bfloat>((((p >> 8) & 0x7Fu) == 0x7Fu)  ? ushort(0x7FC0u) : p8_pa1_scale_low_to_bf16_u16_exact(f13.x, sc_u8));
        out[2] = as_type<bfloat>((((p >> 16) & 0x7Fu) == 0x7Fu) ? ushort(0x7FC0u) : p8_pa1_scale_low_to_bf16_u16_exact(f02.y, sc_u8));
        out[3] = as_type<bfloat>((((p >> 24) & 0x7Fu) == 0x7Fu) ? ushort(0x7FC0u) : p8_pa1_scale_low_to_bf16_u16_exact(f13.y, sc_u8));
        return;
    }
    const float sc_exact = v41_ue8m0_to_f32(sc_u8);
    const uint8_t b0 = uint8_t(p & 0xFFu);
    const uint8_t b1 = uint8_t((p >> 8) & 0xFFu);
    const uint8_t b2 = uint8_t((p >> 16) & 0xFFu);
    const uint8_t b3 = uint8_t((p >> 24) & 0xFFu);
    out[0] = ((b0 & 0x7Fu) == 0x7Fu) ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(v41_e4m3fn_to_f32(b0) * sc_exact);
    out[1] = ((b1 & 0x7Fu) == 0x7Fu) ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(v41_e4m3fn_to_f32(b1) * sc_exact);
    out[2] = ((b2 & 0x7Fu) == 0x7Fu) ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(v41_e4m3fn_to_f32(b2) * sc_exact);
    out[3] = ((b3 & 0x7Fu) == 0x7Fu) ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(v41_e4m3fn_to_f32(b3) * sc_exact);
}

static inline void p8_pa1_decode_fp8_32_to_tg(uint4 w0, uint4 w1, uchar sc_u8, threadgroup bfloat* dst) {
    const uint nan_any = p8_pa1_has_e4m3_nan_x4(w0.x) | p8_pa1_has_e4m3_nan_x4(w0.y)
                       | p8_pa1_has_e4m3_nan_x4(w0.z) | p8_pa1_has_e4m3_nan_x4(w0.w)
                       | p8_pa1_has_e4m3_nan_x4(w1.x) | p8_pa1_has_e4m3_nan_x4(w1.y)
                       | p8_pa1_has_e4m3_nan_x4(w1.z) | p8_pa1_has_e4m3_nan_x4(w1.w);
    const bool fast_ok = (sc_u8 >= 10u && sc_u8 <= 246u && nan_any == 0u);
    if (__builtin_expect(fast_ok, 1)) {
        const float scale = as_type<float>(uint(sc_u8 + 8u) << 23);
        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(dst);
        auto pack_pair = [&](uint p0, uint p1) -> uint4 {
            const float2 a02 = float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))) * scale;
            const uint q0 = p0 >> 8;
            const float2 a13 = float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))) * scale;
            const float2 b02 = float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))) * scale;
            const uint q1 = p1 >> 8;
            const float2 b13 = float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))) * scale;
            return uint4(
                as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
                as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))),
                as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
                as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
        };
        dst_u4[0] = pack_pair(w0.x, w0.y);
        dst_u4[1] = pack_pair(w0.z, w0.w);
        dst_u4[2] = pack_pair(w1.x, w1.y);
        dst_u4[3] = pack_pair(w1.z, w1.w);
    } else {
        threadgroup packed_bfloat4* dst4 = reinterpret_cast<threadgroup packed_bfloat4*>(dst);
        bfloat tmp[4];
        p8_pa1_decode_fp8_x4_edge(w0.x, sc_u8, tmp); dst4[0] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p8_pa1_decode_fp8_x4_edge(w0.y, sc_u8, tmp); dst4[1] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p8_pa1_decode_fp8_x4_edge(w0.z, sc_u8, tmp); dst4[2] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p8_pa1_decode_fp8_x4_edge(w0.w, sc_u8, tmp); dst4[3] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p8_pa1_decode_fp8_x4_edge(w1.x, sc_u8, tmp); dst4[4] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p8_pa1_decode_fp8_x4_edge(w1.y, sc_u8, tmp); dst4[5] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p8_pa1_decode_fp8_x4_edge(w1.z, sc_u8, tmp); dst4[6] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p8_pa1_decode_fp8_x4_edge(w1.w, sc_u8, tmp); dst4[7] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
    }
}

static inline void p8_pa1_mhc_k1_step_from_ybf_l1(
    threadgroup const bfloat* y_bf,
    const device bfloat*      h_old,
    const device float*       post_in,
    const device float*       comb_in,
    const device float*       pre_in,
    const device float*       fn,
    device bfloat*            h_new,
    device bfloat*            pre_out,
    threadgroup float*        tg_fn,
    threadgroup float*        tg_hn,
    thread simdgroup_matrix<float, 8, 8>& acc0,
    thread simdgroup_matrix<float, 8, 8>& acc1,
    thread simdgroup_matrix<float, 8, 8>& acc2,
    thread float&             h_sq0,
    thread float&             h_sq1,
    thread float&             p_sq0,
    thread float&             p_sq1,
    uint m0, uint d_base_nt, uint M, uint sg, uint lane,
    uint r_half)
{
    constexpr uint D = kDim;
    const uint d4 = (lane & 7u) * 4u;
    const uint r4 = lane >> 3u;
    const uint r_sg0 = sg * 8u;
    const uint r0 = m0 + r_half;

    #pragma clang loop unroll(disable)
    for (uint k0 = 0u; k0 < 64u; k0 += 32u) {
        const uint d_vec = d_base_nt + k0 + d4;
        const uint d_fn  = d_base_nt + k0 + lane;

        #pragma clang loop unroll(disable)
        for (uint rg = 0u; rg < 2u; ++rg) {
            const uint r_loc = r_sg0 + rg * 4u + r4;
            const uint gr = r0 + r_loc;
            if (gr < M) {
                const size_t h_off = size_t(gr) * 4ul * size_t(D) + size_t(d_vec);
                const float4 res0 = float4(*reinterpret_cast<const device vec<bfloat, 4>*>(h_old + h_off + 0ul * D));
                const float4 res1 = float4(*reinterpret_cast<const device vec<bfloat, 4>*>(h_old + h_off + 1ul * D));
                const float4 res2 = float4(*reinterpret_cast<const device vec<bfloat, 4>*>(h_old + h_off + 2ul * D));
                const float4 res3 = float4(*reinterpret_cast<const device vec<bfloat, 4>*>(h_old + h_off + 3ul * D));
                const float4 sv   = float4(*reinterpret_cast<const threadgroup vec<bfloat, 4>*>(y_bf + (r_half + r_loc) * 64u + k0 + d4));
                const float pr0 = pre_in[gr * 4u + 0u];
                const float pr1 = pre_in[gr * 4u + 1u];
                const float pr2 = pre_in[gr * 4u + 2u];
                const float pr3 = pre_in[gr * 4u + 3u];
                float4 pf = float4(0.0f);
                float hs_add = 0.0f;
                #pragma clang loop unroll(disable)
                for (uint s = 0u; s < 4u; ++s) {
                    float4 sm4 = float4(0.0f);
                    sm4 = fma(float4(comb_in[gr * 16u + 0u * 4u + s]), res0, sm4);
                    sm4 = fma(float4(comb_in[gr * 16u + 1u * 4u + s]), res1, sm4);
                    sm4 = fma(float4(comb_in[gr * 16u + 2u * 4u + s]), res2, sm4);
                    sm4 = fma(float4(comb_in[gr * 16u + 3u * 4u + s]), res3, sm4);
                    const vec<bfloat, 4> bv = vec<bfloat, 4>(float4(post_in[gr * 4u + s]) * sv + sm4);
                    *reinterpret_cast<device vec<bfloat, 4>*>(h_new + h_off + size_t(s) * D) = bv;
                    const float4 fs = float4(bv);
                    hs_add += dot(fs, fs);
                    const float pr_s = (s == 0u) ? pr0 : ((s == 1u) ? pr1 : ((s == 2u) ? pr2 : pr3));
                    pf += fs * pr_s;
                }
                const vec<bfloat, 4> pb = vec<bfloat, 4>(pf);
                *reinterpret_cast<device vec<bfloat, 4>*>(pre_out + size_t(gr) * D + size_t(d_vec)) = pb;
                const float4 pbf = float4(pb);
                const float ps_add = dot(pbf, pbf);
                if (rg == 0u) { h_sq0 += hs_add; p_sq0 += ps_add; }
                else          { h_sq1 += hs_add; p_sq1 += ps_add; }
            }
        }

        #pragma clang loop unroll(disable)
        for (uint s = 0u; s < 4u; ++s) {
            #pragma clang loop unroll(disable)
            for (uint rg = 0u; rg < 2u; ++rg) {
                const uint r_loc = r_sg0 + rg * 4u + r4;
                const uint gr = r0 + r_loc;
                const float4 fv = (gr < M)
                    ? float4(*reinterpret_cast<const device vec<bfloat, 4>*>(h_new + (size_t(gr) * 4ul + size_t(s)) * size_t(D) + size_t(d_vec)))
                    : float4(0.0f);
                tg_hn[r_loc * 34u + d4 + 0u] = fv.x;
                tg_hn[r_loc * 34u + d4 + 1u] = fv.y;
                tg_hn[r_loc * 34u + d4 + 2u] = fv.z;
                tg_hn[r_loc * 34u + d4 + 3u] = fv.w;
            }
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 6u; ++kk) {
                const uint j = sg * 6u + kk;
                tg_fn[lane * 26u + j] = fn[(size_t(j) * 4ul + s) * D + d_fn];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<float, 8, 8> matA, matB0, matB1, matB2;
                simdgroup_load(matA,  tg_hn + r_sg0 * 34u + kk, 34);
                simdgroup_load(matB0, tg_fn + kk * 26u + 0u, 26);
                simdgroup_multiply_accumulate(acc0, matA, matB0, acc0);
                simdgroup_load(matB1, tg_fn + kk * 26u + 8u, 26);
                simdgroup_multiply_accumulate(acc1, matA, matB1, acc1);
                simdgroup_load(matB2, tg_fn + kk * 26u + 16u, 26);
                simdgroup_multiply_accumulate(acc2, matA, matB2, acc2);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_pa1_slim_union_16k_20bin(
    const device bfloat* A_woa    [[buffer(0)]],
    const device uint*   W_wob    [[buffer(1)]],
    const device uchar*  S_wob    [[buffer(2)]],
    const device bfloat* h_old    [[buffer(3)]],
    const device float*  post_in  [[buffer(4)]],
    const device float*  comb_in  [[buffer(5)]],
    const device float*  pre_in   [[buffer(6)]],
    const device float*  fn       [[buffer(7)]],
    device bfloat*       h_new    [[buffer(8)]],
    device bfloat*       pre_out  [[buffer(9)]],
    device float*        partial  [[buffer(10)]],
    constant PA1Params&  P        [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    threadgroup uint tg_raw[4096];

    threadgroup bfloat* Ws0   = reinterpret_cast<threadgroup bfloat*>(tg_raw);
    threadgroup bfloat* Ws1   = Ws0 + 4096;
    threadgroup bfloat* y_bf  = reinterpret_cast<threadgroup bfloat*>(tg_raw);
    threadgroup float*  tg_fn = reinterpret_cast<threadgroup float*>(tg_raw + 2048);
    threadgroup float*  tg_hn = tg_fn + 32 * 26;

    const uint m0    = tgid.x * 64u;
    const uint bin_d = tgid.y;
    const uint M     = P.m_rows;
    const int  K     = int(P.k_dim);
    if (m0 >= M || bin_d >= 20u) return;
    const bool full_m = (m0 + uint(BM) <= M);
    const uint r_loc = tid >> 1;
    const uint h_k   = tid & 1u;
    const uint stride = P.partial_stride;
    const uint r_sg0 = sg * 8u;
    const uint r4 = lane >> 3u;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(A_woa), dextents<int, 2>(K, int(M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    constexpr auto desc_acc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

    #pragma clang loop unroll(disable)
    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint n0 = (bin_d * 4u + sub) * 64u;
        const uint n_glob = n0 + r_loc;
        const uint nb_glob = n_glob >> 5;
        auto load_w = [&](int k, threadgroup bfloat* Wdst) {
            const uchar sc = S_wob[size_t(nb_glob) * size_t(K >> 5) + size_t(k >> 5) + h_k];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                W_wob + size_t(n_glob) * size_t(K >> 2) + size_t(k >> 2) + size_t(h_k * 8u));
            p8_pa1_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        };

        {
            auto sA_init = tA.slice<BK, BM>(0, int(m0));
            auto cT = op_acc.template get_destination_cooperative_tensor<decltype(sA_init), decltype(tB0), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

            load_w(0, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int buf = 0;
            for (int k = 0; k < K; k += BK) {
                if (k + BK < K) load_w(k + BK, (buf == 0) ? Ws1 : Ws0);
                if (full_m) {
                    auto sA = tA.slice<BK, BM>(k, int(m0));
                    if (buf == 0) op_acc.run(sA, tB0, cT); else op_acc.run(sA, tB1, cT);
                } else {
                    auto sA = tA.slice(k, int(m0));
                    if (buf == 0) op_acc.run(sA, tB0, cT); else op_acc.run(sA, tB1, cT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
            auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(reinterpret_cast<threadgroup float*>(tg_raw), extents<int, BN, BM>());
            cT.store(tY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        {
            threadgroup const float4* tf = reinterpret_cast<threadgroup const float4*>(tg_raw);
            uint2 saved[8];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const float4 v = tf[tid + i * 128u];
                saved[i] = uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
                                 as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup uint2* y2 = reinterpret_cast<threadgroup uint2*>(y_bf);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) y2[tid + i * 128u] = saved[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(disable)
        for (uint r_half = 0u; r_half < 64u; r_half += 32u) {
            simdgroup_matrix<float, 8, 8> a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> a2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float hsq0 = 0.0f, hsq1 = 0.0f, psq0 = 0.0f, psq1 = 0.0f;
            p8_pa1_mhc_k1_step_from_ybf_l1(y_bf, h_old, post_in, comb_in, pre_in, fn, h_new, pre_out,
                                           tg_fn, tg_hn, a0, a1, a2, hsq0, hsq1, psq0, psq1, m0, n0, M, sg, lane, r_half);
            simdgroup_store(a0, tg_hn + r_sg0 * 26u + 0u, 26);
            simdgroup_store(a1, tg_hn + r_sg0 * 26u + 8u, 26);
            simdgroup_store(a2, tg_hn + r_sg0 * 26u + 16u, 26);
            #pragma clang loop unroll(full)
            for (uint rg = 0u; rg < 2u; ++rg) {
                float hs = (rg == 0u) ? hsq0 : hsq1; hs += simd_shuffle_xor(hs, 1u); hs += simd_shuffle_xor(hs, 2u); hs += simd_shuffle_xor(hs, 4u);
                float ps = (rg == 0u) ? psq0 : psq1; ps += simd_shuffle_xor(ps, 1u); ps += simd_shuffle_xor(ps, 2u); ps += simd_shuffle_xor(ps, 4u);
                if ((lane & 7u) == 0u) {
                    tg_hn[(r_sg0 + rg * 4u + r4) * 26u + 24u] = hs;
                    tg_hn[(r_sg0 + rg * 4u + r4) * 26u + 25u] = ps;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 26u) {
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 8u; ++r) {
                    const uint gr = m0 + r_half + r_sg0 + r;
                    if (gr < M) {
                        const size_t pidx = (size_t(gr) * 20ul + bin_d) * size_t(stride) + lane;
                        const float v = tg_hn[(r_sg0 + r) * 26u + lane];
                        partial[pidx] = (sub == 0u) ? v : (partial[pidx] + v);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_pa1_slim_80bin_16k(
    const device bfloat* A_woa    [[buffer(0)]],
    const device uint*   W_wob    [[buffer(1)]],
    const device uchar*  S_wob    [[buffer(2)]],
    const device bfloat* h_old    [[buffer(3)]],
    const device float*  post_in  [[buffer(4)]],
    const device float*  comb_in  [[buffer(5)]],
    const device float*  pre_in   [[buffer(6)]],
    const device float*  fn       [[buffer(7)]],
    device bfloat*       h_new    [[buffer(8)]],
    device bfloat*       pre_out  [[buffer(9)]],
    device float*        partial  [[buffer(10)]],
    constant PA1Params&  P        [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 64;
    threadgroup uint tg_raw[4096];
    threadgroup bfloat* Ws0   = reinterpret_cast<threadgroup bfloat*>(tg_raw);
    threadgroup bfloat* Ws1   = Ws0 + 4096;
    threadgroup bfloat* y_bf  = reinterpret_cast<threadgroup bfloat*>(tg_raw);
    threadgroup float*  tg_fn = reinterpret_cast<threadgroup float*>(tg_raw + 2048);
    threadgroup float*  tg_hn = tg_fn + 32 * 26;

    const uint m0 = tgid.x * 64u;
    const uint nt = tgid.y;
    const uint n0 = nt * 64u;
    const uint M  = P.m_rows;
    const int  K  = int(P.k_dim);
    if (m0 >= M || nt >= 80u) return;
    const bool full_m = (m0 + uint(BM) <= M);
    const uint r_loc = tid >> 1;
    const uint h_k   = tid & 1u;
    const uint n_glob = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uchar sc = S_wob[size_t(nb_glob) * size_t(K >> 5) + size_t(k >> 5) + h_k];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            W_wob + size_t(n_glob) * size_t(K >> 2) + size_t(k >> 2) + size_t(h_k * 8u));
        p8_pa1_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(const_cast<device bfloat*>(A_woa), dextents<int, 2>(K, int(M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    constexpr auto desc_acc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_acc, execution_simdgroups<4>> op_acc;

    {
        auto sA_init = tA.slice<BK, BM>(0, int(m0));
        auto cT = op_acc.template get_destination_cooperative_tensor<decltype(sA_init), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        load_w(0, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = 0;
        for (int k = 0; k < K; k += BK) {
            if (k + BK < K) load_w(k + BK, (buf == 0) ? Ws1 : Ws0);
            if (full_m) {
                auto sA = tA.slice<BK, BM>(k, int(m0));
                if (buf == 0) op_acc.run(sA, tB0, cT); else op_acc.run(sA, tB1, cT);
            } else {
                auto sA = tA.slice(k, int(m0));
                if (buf == 0) op_acc.run(sA, tB0, cT); else op_acc.run(sA, tB1, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(reinterpret_cast<threadgroup float*>(tg_raw), extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        threadgroup const float4* tf = reinterpret_cast<threadgroup const float4*>(tg_raw);
        uint2 saved[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const float4 v = tf[tid + i * 128u];
            saved[i] = uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
                             as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup uint2* y2 = reinterpret_cast<threadgroup uint2*>(y_bf);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) y2[tid + i * 128u] = saved[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint stride = P.partial_stride;
    const uint r_sg0 = sg * 8u;
    const uint r4 = lane >> 3u;
    #pragma clang loop unroll(disable)
    for (uint r_half = 0u; r_half < 64u; r_half += 32u) {
        simdgroup_matrix<float, 8, 8> a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> a2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float hsq0 = 0.0f, hsq1 = 0.0f, psq0 = 0.0f, psq1 = 0.0f;
        p8_pa1_mhc_k1_step_from_ybf_l1(y_bf, h_old, post_in, comb_in, pre_in, fn, h_new, pre_out,
                                       tg_fn, tg_hn, a0, a1, a2, hsq0, hsq1, psq0, psq1, m0, n0, M, sg, lane, r_half);
        simdgroup_store(a0, tg_hn + r_sg0 * 26u + 0u, 26);
        simdgroup_store(a1, tg_hn + r_sg0 * 26u + 8u, 26);
        simdgroup_store(a2, tg_hn + r_sg0 * 26u + 16u, 26);
        #pragma clang loop unroll(full)
        for (uint rg = 0u; rg < 2u; ++rg) {
            float hs = (rg == 0u) ? hsq0 : hsq1; hs += simd_shuffle_xor(hs, 1u); hs += simd_shuffle_xor(hs, 2u); hs += simd_shuffle_xor(hs, 4u);
            float ps = (rg == 0u) ? psq0 : psq1; ps += simd_shuffle_xor(ps, 1u); ps += simd_shuffle_xor(ps, 2u); ps += simd_shuffle_xor(ps, 4u);
            if ((lane & 7u) == 0u) {
                tg_hn[(r_sg0 + rg * 4u + r4) * 26u + 24u] = hs;
                tg_hn[(r_sg0 + rg * 4u + r4) * 26u + 25u] = ps;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 26u) {
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
                const uint gr = m0 + r_half + r_sg0 + r;
                if (gr < M) partial[(size_t(gr) * 80ul + nt) * size_t(stride) + lane] = tg_hn[(r_sg0 + r) * 26u + lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void p8_mhc_k2_prefill_nbins(
    const device float*  partial  [[buffer(0)]],
    const device bfloat* pre_bf16 [[buffer(1)]],
    const device bfloat* norm_w   [[buffer(2)]],
    const device float*  scale    [[buffer(3)]],
    const device float*  base     [[buffer(4)]],
    device float*        pre_out  [[buffer(5)]],
    device float*        post_out [[buffer(6)]],
    device float*        comb_out [[buffer(7)]],
    device bfloat*       x_out    [[buffer(8)]],
    device bfloat*       xq_out   [[buffer(9)]],
    constant PA1Params&  P        [[buffer(10)]],
    uint                 row      [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]],
    uint                 sg       [[simdgroup_index_in_threadgroup]])
{
    #pragma clang fp reassociate(off)
    constexpr uint D = kDim;
    if (row >= P.m_rows) return;
    const uint n_bins = P.n_bins;
    const uint stride = P.partial_stride;
    const bool need_x = (P.flags & 2u) != 0u;
    const bool do_quant = (P.flags & 4u) != 0u;

    threadgroup float red[26];
    const device float* pp = partial + size_t(row) * size_t(n_bins) * size_t(stride);
    if (tid < 26u * 4u) {
        const uint col = tid >> 2;
        const uint grp = tid & 3u;
        float sum = 0.0f, comp = 0.0f;
        for (uint k = grp; k < n_bins; k += 4u) {
            const float v = pp[size_t(k) * size_t(stride) + col];
            const float t = sum + v;
            comp += (abs(sum) >= abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
            sum = t;
        }
        float tot = sum + comp;
        tot += simd_shuffle_xor(tot, 1u);
        tot += simd_shuffle_xor(tot, 2u);
        if (grp == 0u) red[col] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = 1.0f / metal::precise::sqrt(red[25] / float(D) + P.norm_eps);
    if (sg == 0u && lane < 16u) {
        const float inv_h = 1.0f / metal::precise::sqrt(red[24] / float(4u * D) + P.norm_eps);
        const float heps = P.hc_eps;
        if (lane < 4u) {
            const float z0 = (red[lane] * inv_h) * scale[0] + base[lane];
            pre_out[row * 4u + lane] = (1.0f / (1.0f + metal::precise::exp(-z0))) + heps;
            const float z1 = (red[4u + lane] * inv_h) * scale[1] + base[4u + lane];
            post_out[row * 4u + lane] = 2.0f / (1.0f + metal::precise::exp(-z1));
        }
        const uint r = lane >> 2;
        const uint c = lane & 3u;
        const float logit = (red[8u + lane] * inv_h) * scale[2] + base[8u + lane];
        float rmax = logit;
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2u));
        const float ev = metal::precise::exp(logit - rmax);
        float esum = ev;
        esum += simd_shuffle_xor(esum, 1u);
        esum += simd_shuffle_xor(esum, 2u);
        float value = (ev / esum) + heps;
        const uint iters = P.sinkhorn_iters;
        for (uint iteration = 0u; iteration < iters; ++iteration) {
            if (iteration > 0u) {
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

    const device bfloat* pin = pre_bf16 + size_t(row) * size_t(D);
    device bfloat* xout = x_out + size_t(row) * size_t(D);
    device bfloat* xqout = xq_out + size_t(row) * size_t(D);
    for (uint g = sg; g < 160u; g += 8u) {
        const uint d = g * 32u + lane;
        const float xv = (float(pin[d]) * inv_rms) * float(norm_w[d]);
        const bfloat x_bf = bfloat(xv);
        if (need_x) xout[d] = x_bf;
        if (do_quant) {
            const float xf = float(x_bf);
            const float amax = max(simd_max(abs(xf)), 1e-4f);
            const uint pb = as_type<uint>(amax * (1.0f / 448.0f));
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc = as_type<float>(uint(e + 127) << 23);
            xqout[d] = bfloat(p8_round_fp8_val_exp(xf, e, sc));
        }
    }
}
