// SPDX-License-Identifier: MIT
// Pillar 7 Metal 4.1 Shaders:
//   1. Unified 0.927 GiB SplitZip-12b lm_head (B=1..16 GEMV + B=17..256 Inline-tgmem NAX, 0.00e+00 parity, FP32 output)
//   2. SplitZip-12b random-row embed.weight gather (0.926 GiB, 0 bit mismatches)
//   3. GPU NgramHash (517 KiB map, OOB/negative clamp, image_mask -1->pad_id, Layer-0 Slot 6 engram_hist)
//   4. ECF4_BitPack (4-stream u32 10+11+11b) & ECF8_Opt Engram gather + LIVE Format-A 1-bit {120,119} scales + sb64/64 + u15
//   5. 1-TG/stream (1024 thr) _engram_gate_add (exact sign(dot)*sqrt(max(|dot|, 1e-6f)), optional image_mask)
//
// Compiled live under MTLLanguageVersion4_1 + MTLMathModeSafe.
// Uses canonical ../include/v41_metal41_abi.h directly (zero hand-mirrored structs).

#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "../include/v41_metal41_abi.h"
#include "../include/v41_ocp_mx_common.h"
#include "../include/v41_up5_dfly2_abi.h"
#include "../include/v41_up5_controller_abi.h"
#include "../codecs/tb3_engram_codecs.h"

#include "../codecs/engram_designb_pack.h"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// PARAMETER STRUCTS (POD, 16-byte aligned, matched in head_embed_engram_dispatch.h)
// ============================================================================
constant uint kP7FlagGuardM           = (1u << 0);
__attribute__((unused)) constant uint kP7FlagEmitSparseTopK   = (1u << 1);
constant uint kP7FlagEmitBitmaskApply = (1u << 2);
constant uint kP7FlagSkipSumExp       = (1u << 3);
constant uint kP7FlagEmitInvalidTok   = (1u << 4);
__attribute__((unused)) constant uint kP7FlagUse128x32EscIdx  = (1u << 5);

struct P7HeadParams {
    uint B;        // True active batch rows (1..256)
    uint B_pad;    // Padded batch rows for NAX tensor extent (multiple of BM)
    uint N;        // Vocab size (129280)
    uint K;        // Hidden dim (5120)
    uint exp_base; // SplitZip-12b exponent base (112)
    uint n_blocks; // N / 64 blocks for fused argmax+LSE reduction (2020 for 129280)
    uint flags;    // offset 24: kP7Flag*
    uint top_k;    // offset 28: 0 = full logits, 1..256 = fused sparse top-K
};

struct P7EmbedParams {
    uint M;        // Number of tokens to gather
    uint N;        // Vocab size (129280)
    uint K;        // Hidden dim (5120)
    uint exp_base; // SplitZip-12b exponent base (112)
};

struct P7EngramHashParams {
    uint B_or_M;         // Decode: active batch B (<=256); Prefill: total_tokens M (<=8192)
    uint vocab_size;     // 129280
    uint pad_id;         // token_map[config.engram_pad_id]
    uint has_image_mask; // 1 if image_mask buffer is active
    uint update_history; // 1 to update Layer-0 Slot 6 engram_hist[slot][0..2]
    uint table_rows;     // Table row count guard (e.g. 384006168 / 384016682)
    uint max_slots;      // NP-10 runtime max_slots (0 => kMaxBatch; default 32u)
    uint _pad1;
};

struct P7Tans2sParams {
    uint n_total_rows;   // M * 24
    uint esc_sym;        // >= 150 active raw-15b escape symbol
    uint _p0;
    uint _p1;
};

struct P7Tans2sMultiSlabDesc {
    ulong sign_slabs[7];
    ulong stream_slabs[7];
    ulong sb128_slabs[7];
    ulong u16_slabs[7];
    uint  row_bounds[8]; // 7 superblock-128-aligned slabs
    uint  n_total_rows;
    uint  num_slabs;
    uint  esc_sym;
    uint  _p0;
};

struct P7Huff8EmbedParams {
    uint M;
    uint N;
    uint _p0;
    uint _p1;
};

struct P7Fp6NzParams {
    uint n_total_rows;   // M * 24
    uint _p0;
    uint _p1;
    uint _p2;
};

struct P7Fp6NzMultiSlabDesc {
    ulong pk6_slabs[7];
    ulong sc2b_slabs[7];
    uint  row_bounds[8];
    uint  n_total_rows;
    uint  num_slabs;
    uint  _p0;
    uint  _p1;
};

struct P7EngramGatherParams {
    uint n_total_rows; // M * 24
    uint table_idx;    // 0 = L1, 1 = L14
    uint scale_lo;     // 119
    uint scale_hi;     // 120
};

struct P7Ecf4MultiSlabDesc {
    ulong sm4_slabs[7];
    ulong huff_slabs[7];
    ulong sb64_slabs[7];
    ulong u15_slabs[7];
    ulong scales_1bit_slabs[7];
    uint  row_bounds[8]; // 7 superblock-64-aligned slabs: [row_bounds[s], row_bounds[s+1])
    uint  n_total_rows;
    uint  num_slabs;
    uint  scale_lo;
    uint  scale_hi;
};

struct P7EngramGateParams {
    uint M;              // Number of tokens
    uint hc_mult;        // 4
    uint dim;            // 5120
    uint has_image_mask; // 1 if image_mask buffer is active
    float eps;           // 1e-20f
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// ============================================================================
// 1A. UNIFIED SPLITZIP-12B LM_HEAD — B=1..16 BATCHED GEMV (FP32 ACC & OUTPUT)
// ============================================================================
template <int BATCH>
inline void p7_sz12_gemv_fixed_impl(
    const device bfloat* X,
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint* row_esc_off,
    const device ushort* esc_pos,
    const device bfloat* esc_bf,
    device float* Y,
    constant P7HeadParams& P,
    uint lane,
    uint sg,
    uint tgid)
{
    const uint r0 = (tgid * 8u + sg) * 2u;
    if (r0 >= P.N) return;
    const uint r1 = min(r0 + 1u, P.N - 1u);
    const uint exp_base = P.exp_base;

    const device uchar* smp0 = sm_u8 + ulong(r0) * ulong(P.K);
    const device uchar* smp1 = sm_u8 + ulong(r1) * ulong(P.K);
    const device uchar* e4p0 = exp4_pk + ulong(r0) * ulong(P.K >> 1);
    const device uchar* e4p1 = exp4_pk + ulong(r1) * ulong(P.K >> 1);

    float acc0[BATCH];
    float acc1[BATCH];
    #pragma clang loop unroll(full)
    for (int b = 0; b < BATCH; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    for (uint k = lane * 16u; k < P.K; k += 512u) {
        const uint4 sm0 = *(const device uint4*)(smp0 + k);
        const uint2 ep0 = *(const device uint2*)(e4p0 + (k >> 1));
        const uint4 sm1 = *(const device uint4*)(smp1 + k);
        const uint2 ep1 = *(const device uint2*)(e4p1 + (k >> 1));

        uint s0a[4] = {sm0.x, sm0.y, sm0.z, sm0.w};
        uint e0a[2] = {ep0.x, ep0.y};
        uint s1a[4] = {sm1.x, sm1.y, sm1.z, sm1.w};
        uint e1a[2] = {ep1.x, ep1.y};

        float w0[16], w1[16];
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            {
                const uint sm4 = s0a[g];
                const uint e4  = (e0a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint c = (e4 >> (j * 4)) & 0xFu;
                    const uint s = (sm4 >> (j * 8)) & 0xFFu;
                    const ushort bf = (c == 15u)
                        ? ushort(0)
                        : ushort(((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu));
                    w0[g * 4 + j] = float(as_type<bfloat>(bf));
                }
            }
            {
                const uint sm4 = s1a[g];
                const uint e4  = (e1a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint c = (e4 >> (j * 4)) & 0xFu;
                    const uint s = (sm4 >> (j * 8)) & 0xFFu;
                    const ushort bf = (c == 15u)
                        ? ushort(0)
                        : ushort(((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu));
                    w1[g * 4 + j] = float(as_type<bfloat>(bf));
                }
            }
        }

        #pragma clang loop unroll(full)
        for (int b = 0; b < BATCH; ++b) {
            const device bfloat* xp = X + ulong(b) * ulong(P.K) + k;
            const uint4 x0 = *(const device uint4*)(xp);
            const uint4 x1 = *(const device uint4*)(xp + 8u);
            uint xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const bfloat2 xv = as_type<bfloat2>(xa[g]);
                const float fx0 = float(xv.x);
                const float fx1 = float(xv.y);
                acc0[b] = fma(fx0, w0[g * 2],     acc0[b]);
                acc0[b] = fma(fx1, w0[g * 2 + 1], acc0[b]);
                acc1[b] = fma(fx0, w1[g * 2],     acc1[b]);
                acc1[b] = fma(fx1, w1[g * 2 + 1], acc1[b]);
            }
        }
    }

    // Exact sparse escape patch for rows r0 and r1
    {
        const uint es = row_esc_off[r0];
        const uint ee = row_esc_off[r0 + 1u];
        for (uint e = es + lane; e < ee; e += 32u) {
            const uint pos = uint(esc_pos[e]);
            const float ew = float(esc_bf[e]);
            #pragma clang loop unroll(full)
            for (int b = 0; b < BATCH; ++b) {
                acc0[b] = fma(float(X[ulong(b) * ulong(P.K) + pos]), ew, acc0[b]);
            }
        }
    }
    if (r0 + 1u < P.N) {
        const uint es = row_esc_off[r1];
        const uint ee = row_esc_off[r1 + 1u];
        for (uint e = es + lane; e < ee; e += 32u) {
            const uint pos = uint(esc_pos[e]);
            const float ew = float(esc_bf[e]);
            #pragma clang loop unroll(full)
            for (int b = 0; b < BATCH; ++b) {
                acc1[b] = fma(float(X[ulong(b) * ulong(P.K) + pos]), ew, acc1[b]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int b = 0; b < BATCH; ++b) {
        acc0[b] = simd_sum(acc0[b]);
        acc1[b] = simd_sum(acc1[b]);
        if (lane == 0u) {
            Y[ulong(b) * ulong(P.N) + r0] = acc0[b];
            if (r0 + 1u < P.N) Y[ulong(b) * ulong(P.N) + r1] = acc1[b];
        }
    }
}

#define P7_DEF_SZ12_GEMV(BVAL) \
kernel void p7_head_sz12_gemv_b##BVAL( \
    const device bfloat* X [[buffer(0)]], \
    const device uchar* sm_u8 [[buffer(1)]], \
    const device uchar* exp4_pk [[buffer(2)]], \
    const device uint* row_esc_off [[buffer(3)]], \
    const device ushort* esc_pos [[buffer(4)]], \
    const device bfloat* esc_bf [[buffer(5)]], \
    device float* Y [[buffer(6)]], \
    constant P7HeadParams& P [[buffer(7)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint tgid [[threadgroup_position_in_grid]]) { \
    p7_sz12_gemv_fixed_impl<BVAL>(X, sm_u8, exp4_pk, row_esc_off, esc_pos, esc_bf, Y, P, lane, sg, tgid); \
}

P7_DEF_SZ12_GEMV(1)
P7_DEF_SZ12_GEMV(2)
P7_DEF_SZ12_GEMV(3)
P7_DEF_SZ12_GEMV(4)
P7_DEF_SZ12_GEMV(5)
P7_DEF_SZ12_GEMV(6)
P7_DEF_SZ12_GEMV(8)
P7_DEF_SZ12_GEMV(16)

// General variable-batch SplitZip-12b GEMV for non-power-of-two 1 <= B <= 16 (e.g., B=3,5,6,7,9..15)
kernel void p7_head_sz12_gemv_var(
    const device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* row_esc_off [[buffer(3)]],
    const device ushort* esc_pos [[buffer(4)]],
    const device bfloat* esc_bf [[buffer(5)]],
    device float* Y [[buffer(6)]],
    constant P7HeadParams& P [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint r0 = (tgid * 8u + sg) * 2u;
    if (r0 >= P.N) return;
    const uint r1 = min(r0 + 1u, P.N - 1u);
    const uint B = min(P.B, 16u);
    const uint exp_base = P.exp_base;

    const device uchar* smp0 = sm_u8 + ulong(r0) * ulong(P.K);
    const device uchar* smp1 = sm_u8 + ulong(r1) * ulong(P.K);
    const device uchar* e4p0 = exp4_pk + ulong(r0) * ulong(P.K >> 1);
    const device uchar* e4p1 = exp4_pk + ulong(r1) * ulong(P.K >> 1);

    float acc0[16];
    float acc1[16];
    for (uint b = 0u; b < B; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    for (uint k = lane * 16u; k < P.K; k += 512u) {
        const uint4 sm0 = *(const device uint4*)(smp0 + k);
        const uint2 ep0 = *(const device uint2*)(e4p0 + (k >> 1));
        const uint4 sm1 = *(const device uint4*)(smp1 + k);
        const uint2 ep1 = *(const device uint2*)(e4p1 + (k >> 1));

        uint s0a[4] = {sm0.x, sm0.y, sm0.z, sm0.w};
        uint e0a[2] = {ep0.x, ep0.y};
        uint s1a[4] = {sm1.x, sm1.y, sm1.z, sm1.w};
        uint e1a[2] = {ep1.x, ep1.y};

        float w0[16], w1[16];
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            {
                const uint sm4 = s0a[g];
                const uint e4  = (e0a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint c = (e4 >> (j * 4)) & 0xFu;
                    const uint s = (sm4 >> (j * 8)) & 0xFFu;
                    const ushort bf = (c == 15u)
                        ? ushort(0)
                        : ushort(((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu));
                    w0[g * 4 + j] = float(as_type<bfloat>(bf));
                }
            }
            {
                const uint sm4 = s1a[g];
                const uint e4  = (e1a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint c = (e4 >> (j * 4)) & 0xFu;
                    const uint s = (sm4 >> (j * 8)) & 0xFFu;
                    const ushort bf = (c == 15u)
                        ? ushort(0)
                        : ushort(((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu));
                    w1[g * 4 + j] = float(as_type<bfloat>(bf));
                }
            }
        }

        for (uint b = 0u; b < B; ++b) {
            const device bfloat* xp = X + ulong(b) * ulong(P.K) + k;
            const uint4 x0 = *(const device uint4*)(xp);
            const uint4 x1 = *(const device uint4*)(xp + 8u);
            uint xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const bfloat2 xv = as_type<bfloat2>(xa[g]);
                const float fx0 = float(xv.x);
                const float fx1 = float(xv.y);
                acc0[b] = fma(fx0, w0[g * 2],     acc0[b]);
                acc0[b] = fma(fx1, w0[g * 2 + 1], acc0[b]);
                acc1[b] = fma(fx0, w1[g * 2],     acc1[b]);
                acc1[b] = fma(fx1, w1[g * 2 + 1], acc1[b]);
            }
        }
    }

    {
        const uint es = row_esc_off[r0];
        const uint ee = row_esc_off[r0 + 1u];
        for (uint e = es + lane; e < ee; e += 32u) {
            const uint pos = uint(esc_pos[e]);
            const float ew = float(esc_bf[e]);
            for (uint b = 0u; b < B; ++b) {
                acc0[b] = fma(float(X[ulong(b) * ulong(P.K) + pos]), ew, acc0[b]);
            }
        }
    }
    if (r0 + 1u < P.N) {
        const uint es = row_esc_off[r1];
        const uint ee = row_esc_off[r1 + 1u];
        for (uint e = es + lane; e < ee; e += 32u) {
            const uint pos = uint(esc_pos[e]);
            const float ew = float(esc_bf[e]);
            for (uint b = 0u; b < B; ++b) {
                acc1[b] = fma(float(X[ulong(b) * ulong(P.K) + pos]), ew, acc1[b]);
            }
        }
    }

    for (uint b = 0u; b < B; ++b) {
        acc0[b] = simd_sum(acc0[b]);
        acc1[b] = simd_sum(acc1[b]);
        if (lane == 0u) {
            Y[ulong(b) * ulong(P.N) + r0] = acc0[b];
            if (r0 + 1u < P.N) Y[ulong(b) * ulong(P.N) + r1] = acc1[b];
        }
    }
}

// ============================================================================
// 1B. UNIFIED SPLITZIP-12B LM_HEAD — B=17..256 ZERO-EXTRA-BARRIER INLINE TGMEM
//     ESCAPE PATCHING BEFORE MATMUL2D (0.00e+00 BIT-EXACT PARITY VS RAW NAX!)
//     - tile_esc_off[(N/64)*(K/64)+1] = 161,601 entries (0.65 MB)
//     - tile_esc_val[e] = (uint32(bf16) << 16) | ((r_loc << 6) | k_loc)
//     - Disjoint write skipping c==15 -> ZERO extra threadgroup_barrier!
//     - Native FP32 cooperative accumulator & output (zero BF16 truncation!)
// ============================================================================
template <int BM, int NSG>
inline void p7_sz12_nax_inline_tg_impl(
    device bfloat* X,                  // non-const per MPPTensorOpsMatMul2dImpl.h:4385
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint* tile_esc_off,   // [161601]
    const device uint* tile_esc_val,   // packed (bf16 << 16) | ((r_loc << 6) | k_loc)
    device float* Y,
    constant P7HeadParams& P,
    threadgroup bfloat* Ws0,
    threadgroup bfloat* Ws1,
    uint2 tgid,
    uint tid)
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr uint N_THR = NSG * 32u;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tC  = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), int(P.B_pad)));

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= int(P.B) || n0 >= int(P.N)) return;
    const uint n_ktiles = P.K >> 6;
    const uint tile_row_base = tgid.x * n_ktiles;
    const uint exp_base = P.exp_base;

    auto sA0 = tA.slice<BK, BM>(0, m0);
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0.0f;
    }

    auto decode_and_patch_tile = [&](int k_off, threadgroup bfloat* dst_base) {
        const uint tidx = tile_row_base + uint(k_off >> 6);
        const uint te_s = tile_esc_off[tidx];
        const uint te_e = tile_esc_off[tidx + 1u];
        const bool tile_has_esc = (te_s < te_e);

        if constexpr (NSG == 8) {
            const uint r_loc = tid >> 2;
            const uint q_k   = tid & 3u;
            const ulong ng   = ulong(n0 + int(r_loc));
            const uint k_pos = uint(k_off) + q_k * 16u;
            const uint4 sm   = *(const device uint4*)(sm_u8 + ng * ulong(P.K) + k_pos);
            const uint2 ep   = *(const device uint2*)(exp4_pk + ng * ulong(P.K >> 1) + (k_pos >> 1));
            uint sa[4] = {sm.x, sm.y, sm.z, sm.w};
            uint ea[2] = {ep.x, ep.y};
            threadgroup bfloat* dst = dst_base + r_loc * BK + q_k * 16u;
            if (!tile_has_esc) {
                // TG-uniform zero-escape fast path: zero esc_m checks + vectorized uint2 (bfloat4) TGEM stores!
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint sm4 = sa[g];
                    const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                    const uint s0 = sm4 & 0xFFu;
                    const uint s1 = (sm4 >> 8) & 0xFFu;
                    const uint s2 = (sm4 >> 16) & 0xFFu;
                    const uint s3 = (sm4 >> 24) & 0xFFu;
                    const uint b0 = ((s0 & 0x80u) << 8) | ((exp_base + (e4 & 0xFu)) << 7) | (s0 & 0x7Fu);
                    const uint b1 = ((s1 & 0x80u) << 8) | ((exp_base + ((e4 >> 4) & 0xFu)) << 7) | (s1 & 0x7Fu);
                    const uint b2 = ((s2 & 0x80u) << 8) | ((exp_base + ((e4 >> 8) & 0xFu)) << 7) | (s2 & 0x7Fu);
                    const uint b3 = ((s3 & 0x80u) << 8) | ((exp_base + ((e4 >> 12) & 0xFu)) << 7) | (s3 & 0x7Fu);
                    *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                }
            } else {
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint sm4 = sa[g];
                    const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                    uint esc_m = (e4 & (e4 >> 1));
                    esc_m = (esc_m & (esc_m >> 2)) & 0x1111u;
                    if (esc_m == 0u) {
                        const uint s0 = sm4 & 0xFFu;
                        const uint s1 = (sm4 >> 8) & 0xFFu;
                        const uint s2 = (sm4 >> 16) & 0xFFu;
                        const uint s3 = (sm4 >> 24) & 0xFFu;
                        const uint b0 = ((s0 & 0x80u) << 8) | ((exp_base + (e4 & 0xFu)) << 7) | (s0 & 0x7Fu);
                        const uint b1 = ((s1 & 0x80u) << 8) | ((exp_base + ((e4 >> 4) & 0xFu)) << 7) | (s1 & 0x7Fu);
                        const uint b2 = ((s2 & 0x80u) << 8) | ((exp_base + ((e4 >> 8) & 0xFu)) << 7) | (s2 & 0x7Fu);
                        const uint b3 = ((s3 & 0x80u) << 8) | ((exp_base + ((e4 >> 12) & 0xFu)) << 7) | (s3 & 0x7Fu);
                        *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                    } else {
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            const uint c = (e4 >> (j * 4)) & 0xFu;
                            if (c != 15u) {
                                const uint s = (sm4 >> (j * 8)) & 0xFFu;
                                dst[g * 4 + j] = as_type<bfloat>(ushort(((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu)));
                            }
                        }
                    }
                }
                for (uint e = te_s + tid; e < te_e; e += N_THR) {
                    const uint pv = tile_esc_val[e];
                    dst_base[pv & 0xFFFu] = as_type<bfloat>(ushort(pv >> 16));
                }
            }
        } else {
            const uint r_loc = tid >> 1;
            const uint h_k   = tid & 1u;
            const ulong ng   = ulong(n0 + int(r_loc));
            const uint k_pos = uint(k_off) + h_k * 32u;
            const uint4 sm0  = *(const device uint4*)(sm_u8 + ng * ulong(P.K) + k_pos);
            const uint4 sm1  = *(const device uint4*)(sm_u8 + ng * ulong(P.K) + k_pos + 16u);
            const uint4 ep   = *(const device uint4*)(exp4_pk + ng * ulong(P.K >> 1) + (k_pos >> 1));
            uint sa[8] = {sm0.x, sm0.y, sm0.z, sm0.w, sm1.x, sm1.y, sm1.z, sm1.w};
            uint ea[4] = {ep.x, ep.y, ep.z, ep.w};
            threadgroup bfloat* dst = dst_base + r_loc * BK + h_k * 32u;
            if (!tile_has_esc) {
                // TG-uniform zero-escape fast path: zero esc_m checks + vectorized uint2 (bfloat4) TGEM stores!
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    const uint sm4 = sa[g];
                    const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                    const uint s0 = sm4 & 0xFFu;
                    const uint s1 = (sm4 >> 8) & 0xFFu;
                    const uint s2 = (sm4 >> 16) & 0xFFu;
                    const uint s3 = (sm4 >> 24) & 0xFFu;
                    const uint b0 = ((s0 & 0x80u) << 8) | ((exp_base + (e4 & 0xFu)) << 7) | (s0 & 0x7Fu);
                    const uint b1 = ((s1 & 0x80u) << 8) | ((exp_base + ((e4 >> 4) & 0xFu)) << 7) | (s1 & 0x7Fu);
                    const uint b2 = ((s2 & 0x80u) << 8) | ((exp_base + ((e4 >> 8) & 0xFu)) << 7) | (s2 & 0x7Fu);
                    const uint b3 = ((s3 & 0x80u) << 8) | ((exp_base + ((e4 >> 12) & 0xFu)) << 7) | (s3 & 0x7Fu);
                    *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                }
            } else {
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    const uint sm4 = sa[g];
                    const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
                    uint esc_m = (e4 & (e4 >> 1));
                    esc_m = (esc_m & (esc_m >> 2)) & 0x1111u;
                    if (esc_m == 0u) {
                        const uint s0 = sm4 & 0xFFu;
                        const uint s1 = (sm4 >> 8) & 0xFFu;
                        const uint s2 = (sm4 >> 16) & 0xFFu;
                        const uint s3 = (sm4 >> 24) & 0xFFu;
                        const uint b0 = ((s0 & 0x80u) << 8) | ((exp_base + (e4 & 0xFu)) << 7) | (s0 & 0x7Fu);
                        const uint b1 = ((s1 & 0x80u) << 8) | ((exp_base + ((e4 >> 4) & 0xFu)) << 7) | (s1 & 0x7Fu);
                        const uint b2 = ((s2 & 0x80u) << 8) | ((exp_base + ((e4 >> 8) & 0xFu)) << 7) | (s2 & 0x7Fu);
                        const uint b3 = ((s3 & 0x80u) << 8) | ((exp_base + ((e4 >> 12) & 0xFu)) << 7) | (s3 & 0x7Fu);
                        *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
                    } else {
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            const uint c = (e4 >> (j * 4)) & 0xFu;
                            if (c != 15u) {
                                const uint s = (sm4 >> (j * 8)) & 0xFFu;
                                dst[g * 4 + j] = as_type<bfloat>(ushort(((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu)));
                            }
                        }
                    }
                }
                for (uint e = te_s + tid; e < te_e; e += N_THR) {
                    const uint pv = tile_esc_val[e];
                    dst_base[pv & 0xFFFu] = as_type<bfloat>(ushort(pv >> 16));
                }
            }
        }
    };

    decode_and_patch_tile(0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < int(P.K); k += BK) {
        const int kn = k + BK;
        if (kn < int(P.K)) {
            decode_and_patch_tile(kn, (buf == 0) ? Ws1 : Ws0);
        }
        auto sA = tA.slice<BK, BM>(k, m0);
        if (buf == 0) op.run(sA, tB0, cT);
        else          op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto sC = tC.slice<BN, BM>(n0, m0);
    cT.store(sC);
}

kernel void p7_head_sz12_nax_inline_32x64(
    device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]],
    device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    p7_sz12_nax_inline_tg_impl<32, 4>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y, P, Ws0, Ws1, tgid, tid);
}

kernel void p7_head_sz12_nax_inline_64x64(
    device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]],
    device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    p7_sz12_nax_inline_tg_impl<64, 8>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y, P, Ws0, Ws1, tgid, tid);
}

// NP-6: 2-dispatch Wx=2 tail kernel for M=257..320 (rows 256..min(320, B_pad)-1; 0 B spill, 0-ULP parity!)
// Paired with p7_head_sz12_bm128_8sg_2iter_dram (rows 0..255) using the exact same P7HeadParams!
kernel void p7_head_sz12_nax_inline_64x64_tail256(
    device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]],
    device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    p7_sz12_nax_inline_tg_impl<64, 8>(
        X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y, P, Ws0, Ws1,
        uint2(tgid.x, tgid.y + 4u), tid);
}

kernel void p7_head_sz12_nax_inline_128x64(
    device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]],
    device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64];
    p7_sz12_nax_inline_tg_impl<128, 8>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y, P, Ws0, Ws1, tgid, tid);
}

// ============================================================================
// 1C. O3B-P4 / RT1-D3 4-REGIME ZERO-SPILL HYBRID SPLITZIP-12B LM_HEAD
//     + FUSED (ARGMAX, LSE) & 1-PASS DRAM FULL-LOGITS (0 B AGX3 SPILL!)
// ============================================================================
union P7TgMem32K {
    struct {
        bfloat Ws0[64 * 64];
        bfloat Ws1[64 * 64];
    } w;
    float Ys[128 * 64]; // 32,768 B exact (hardware max; used when MTL_SHADER_VALIDATION!=1)
};

union P7TgMem16K {
    struct {
        bfloat Ws0[64 * 64];
        bfloat Ws1[64 * 64];
    } w;
    float Ys[64 * 64]; // 16,384 B exact (100% MTL_SHADER_VALIDATION=1 clean!)
};

static inline void p7_decode_sz12_tile_8sg(
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint* tile_esc_off,
    const device uint* tile_esc_val,
    threadgroup bfloat* dst_base,
    int n0,
    int k_off,
    uint tile_row_base,
    uint K,
    uint exp_base,
    uint tid)
{
    const uint tidx = tile_row_base + uint(k_off >> 6);
    const uint te_s = tile_esc_off[tidx];
    const uint te_e = tile_esc_off[tidx + 1u];
    const bool has_esc = (te_s < te_e);

    const uint r_loc = tid >> 2;
    const uint q_k   = tid & 3u;
    const ulong ng   = ulong(n0 + int(r_loc));
    const uint k_pos = uint(k_off) + q_k * 16u;
    const uint4 sm   = *(const device uint4*)(sm_u8 + ng * ulong(K) + k_pos);
    const uint2 ep   = *(const device uint2*)(exp4_pk + ng * ulong(K >> 1) + (k_pos >> 1));
    uint sa[4] = {sm.x, sm.y, sm.z, sm.w};
    uint ea[2] = {ep.x, ep.y};
    threadgroup bfloat* dst = dst_base + r_loc * 64u + q_k * 16u;
    if (!has_esc) {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const uint sm4 = sa[g];
            const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
            const uint s0 = sm4 & 0xFFu, s1 = (sm4 >> 8) & 0xFFu, s2 = (sm4 >> 16) & 0xFFu, s3 = (sm4 >> 24) & 0xFFu;
            const uint b0 = ((s0 & 0x80u) << 8) | ((exp_base + (e4 & 0xFu)) << 7) | (s0 & 0x7Fu);
            const uint b1 = ((s1 & 0x80u) << 8) | ((exp_base + ((e4 >> 4) & 0xFu)) << 7) | (s1 & 0x7Fu);
            const uint b2 = ((s2 & 0x80u) << 8) | ((exp_base + ((e4 >> 8) & 0xFu)) << 7) | (s2 & 0x7Fu);
            const uint b3 = ((s3 & 0x80u) << 8) | ((exp_base + ((e4 >> 12) & 0xFu)) << 7) | (s3 & 0x7Fu);
            *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    } else {
        // WAW-SAFETY INVARIANT: NEVER emit an unconditional uint2 store covering a c == 15u
        // nibble without inserting threadgroup_barrier(mem_flags::mem_threadgroup) before the
        // tile_esc_val patch loop below. Keeping `if (esc_m == 0u)` separate from `else if (c != 15u)`
        // guarantees 100% disjoint write sets across all 256 threads with ZERO extra barrier.
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const uint sm4 = sa[g];
            const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
            uint esc_m = (e4 & (e4 >> 1));
            esc_m = (esc_m & (esc_m >> 2)) & 0x1111u;
            if (esc_m == 0u) {
                const uint s0 = sm4 & 0xFFu, s1 = (sm4 >> 8) & 0xFFu, s2 = (sm4 >> 16) & 0xFFu, s3 = (sm4 >> 24) & 0xFFu;
                const uint b0 = ((s0 & 0x80u) << 8) | ((exp_base + (e4 & 0xFu)) << 7) | (s0 & 0x7Fu);
                const uint b1 = ((s1 & 0x80u) << 8) | ((exp_base + ((e4 >> 4) & 0xFu)) << 7) | (s1 & 0x7Fu);
                const uint b2 = ((s2 & 0x80u) << 8) | ((exp_base + ((e4 >> 8) & 0xFu)) << 7) | (s2 & 0x7Fu);
                const uint b3 = ((s3 & 0x80u) << 8) | ((exp_base + ((e4 >> 12) & 0xFu)) << 7) | (s3 & 0x7Fu);
                *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
            } else {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint c = (e4 >> (j * 4)) & 0xFu;
                    if (c != 15u) {
                        const uint s = (sm4 >> (j * 8)) & 0xFFu;
                        const uint b = ((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu);
                        dst[g * 4 + j] = as_type<bfloat>(ushort(b));
                    }
                }
            }
        }
        for (uint e = te_s + tid; e < te_e; e += 256u) {
            const uint pv = tile_esc_val[e];
            dst_base[pv & 0xFFFu] = as_type<bfloat>(ushort(pv >> 16));
        }
    }
}

__attribute__((unused)) static inline void p7_reduce_128x64_8sg_argmax_lse(
    const threadgroup float* Ys,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    int m_base,
    int n0,
    uint tgid_x,
    uint tid,
    constant P7HeadParams& P)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_loc = tid >> 1;   // 0..127
    const uint half_c  = tid & 1u;   // 0..1
    const uint row_g   = uint(m_base) + row_loc;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    if (row_g < P.B) {
        const threadgroup float* rp = Ys + row_loc * 64u + half_c * 32u;
        for (uint c = 0u; c < 32u; ++c) {
            const uint idx = uint(n0) + half_c * 32u + c;
            if (idx < P.N) {
                const float v = rp[c];
                if (!isnan(v) && (bi == 0xFFFFFFFFu || v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
            }
        }
    }
    // Hoisted outside row_g < P.B for MTL_SHADER_VALIDATION=1 uniform simdgroup collectives!
    const float ov = simd_shuffle_xor(bv, 1u);
    const uint  oi = simd_shuffle_xor(bi, 1u);
    if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }

    float se = 0.0f;
    if (row_g < P.B && isfinite(bv)) {
        const threadgroup float* rp = Ys + row_loc * 64u + half_c * 32u;
        for (uint c = 0u; c < 32u; ++c) {
            const uint idx = uint(n0) + half_c * 32u + c;
            if (idx < P.N) {
                const float v = rp[c];
                if (!isnan(v)) se += exp(v - bv);
            }
        }
    }
    se += simd_shuffle_xor(se, 1u);

    if (row_g < P.B && half_c == 0u) {
        const ulong out_off = ulong(row_g) * ulong(P.n_blocks) + ulong(tgid_x);
        out_max_val[out_off] = bv;
        out_max_idx[out_off] = (bi == 0xFFFFFFFFu) ? 0u : bi;
        out_sum_exp[out_off] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline bool p7_grammar_token_allowed(
    const device uint* grammar_bitmask,
    uint row_g,
    uint token_idx,
    uint words_per_row)
{
    const uint word_idx = token_idx >> 5;
    if (words_per_row == 0u || word_idx >= words_per_row) {
        return false;
    }
    const uint word = grammar_bitmask[ulong(row_g) * ulong(words_per_row) + ulong(word_idx)];
    return (word & (1u << (token_idx & 31u))) != 0u;
}

template <bool USE_GRAMMAR_MASK = false>
static inline void p7_reduce_64x64_8sg_argmax_lse(
    const threadgroup float* Ys,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    const device uint* grammar_bitmask,
    int m_base,
    int n0,
    uint tgid_x,
    uint tid,
    constant P7HeadParams& P)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_loc = tid >> 2;   // 0..63
    const uint q_c     = tid & 3u;   // 0..3
    const uint row_g   = uint(m_base) + row_loc;
    const uint words_per_row = (P.N + 31u) >> 5;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    if (row_g < P.B) {
        const threadgroup float* rp = Ys + row_loc * 64u + q_c * 16u;
        for (uint c = 0u; c < 16u; ++c) {
            const uint idx = uint(n0) + q_c * 16u + c;
            if (idx < P.N) {
                const bool allowed = (!USE_GRAMMAR_MASK) ||
                    p7_grammar_token_allowed(grammar_bitmask, row_g, idx, words_per_row);
                const float v = allowed ? rp[c] : -INFINITY;
                if (!isnan(v) && (bi == 0xFFFFFFFFu || v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
            }
        }
    }
    // Hoisted outside row_g < P.B for MTL_SHADER_VALIDATION=1 uniform simdgroup collectives!
    float ov = simd_shuffle_xor(bv, 1u);
    uint  oi = simd_shuffle_xor(bi, 1u);
    if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    ov = simd_shuffle_xor(bv, 2u);
    oi = simd_shuffle_xor(bi, 2u);
    if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }

    float se = 0.0f;
    if (row_g < P.B && isfinite(bv)) {
        const threadgroup float* rp = Ys + row_loc * 64u + q_c * 16u;
        for (uint c = 0u; c < 16u; ++c) {
            const uint idx = uint(n0) + q_c * 16u + c;
            if (idx < P.N) {
                const bool allowed = (!USE_GRAMMAR_MASK) ||
                    p7_grammar_token_allowed(grammar_bitmask, row_g, idx, words_per_row);
                const float v = allowed ? rp[c] : -INFINITY;
                if (isfinite(v)) se += exp(v - bv);
            }
        }
    }
    se += simd_shuffle_xor(se, 1u);
    se += simd_shuffle_xor(se, 2u);

    if (row_g < P.B && q_c == 0u) {
        const ulong out_off = ulong(row_g) * ulong(P.n_blocks) + ulong(tgid_x);
        out_max_val[out_off] = bv;
        out_max_idx[out_off] = bi;
        out_sum_exp[out_off] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void p7_reduce_64x64_8sg_argmax_lse(
    const threadgroup float* Ys,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    int m_base,
    int n0,
    uint tgid_x,
    uint tid,
    constant P7HeadParams& P)
{
    p7_reduce_64x64_8sg_argmax_lse<false>(Ys, out_max_val, out_max_idx, out_sum_exp, nullptr, m_base, n0, tgid_x, tid, P);
}

static inline void p7_reduce_64x64_8sg_argmax_lse_h1(
    const threadgroup float* Ys,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    device float* out_sum_u,
    int m_base,
    int n0,
    uint tgid_x,
    uint tid,
    constant P7HeadParams& P)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_loc = tid >> 2;   // 0..63
    const uint q_c     = tid & 3u;   // 0..3
    const uint row_g   = uint(m_base) + row_loc;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    if (row_g < P.B) {
        const threadgroup float* rp = Ys + row_loc * 64u + q_c * 16u;
        for (uint c = 0u; c < 16u; ++c) {
            const uint idx = uint(n0) + q_c * 16u + c;
            if (idx < P.N) {
                const float v = rp[c];
                if (!isnan(v) && (bi == 0xFFFFFFFFu || v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
            }
        }
    }
    // Hoisted outside row_g < P.B for MTL_SHADER_VALIDATION=1 uniform simdgroup collectives!
    float ov = simd_shuffle_xor(bv, 1u);
    uint  oi = simd_shuffle_xor(bi, 1u);
    if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    ov = simd_shuffle_xor(bv, 2u);
    oi = simd_shuffle_xor(bi, 2u);
    if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }

    float se = 0.0f;
    float su = 0.0f;
    if (row_g < P.B && isfinite(bv)) {
        const threadgroup float* rp = Ys + row_loc * 64u + q_c * 16u;
        for (uint c = 0u; c < 16u; ++c) {
            const uint idx = uint(n0) + q_c * 16u + c;
            if (idx < P.N) {
                const float v = rp[c];
                if (isfinite(v)) {
                    const float d = v - bv;
                    const float e = exp(d);
                    se += e;
                    su += d * e;
                }
            }
        }
    }
    se += simd_shuffle_xor(se, 1u);
    se += simd_shuffle_xor(se, 2u);
    su += simd_shuffle_xor(su, 1u);
    su += simd_shuffle_xor(su, 2u);

    if (row_g < P.B && q_c == 0u) {
        const ulong out_off = ulong(row_g) * ulong(P.n_blocks) + ulong(tgid_x);
        out_max_val[out_off] = bv;
        out_max_idx[out_off] = (bi == 0xFFFFFFFFu) ? 0u : bi;
        out_sum_exp[out_off] = se;
        out_sum_u[out_off]   = su;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Regime 2a (M=17..64, 1.68 ms, 16 KiB) & 16 KiB-safe MTL_SHADER_VALIDATION=1 fallback (MTILES=1..4)
template <int MTILES, bool USE_GRAMMAR_MASK = false>
static inline void p7_sz12_bm64_8sg_fused_impl(
    device bfloat* X,
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint* tile_esc_off,
    const device uint* tile_esc_val,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    const device uint* grammar_bitmask,
    constant P7HeadParams& P,
    threadgroup P7TgMem16K& smem,
    uint tgid_x,
    uint tid)
{
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.Ys, extents<int, BN, BM>());

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;
    const uint tile_row_base = tgid_x * n_ktiles;

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        c0[i] = 0.0f;
        if constexpr (MTILES > 1) c1[i] = 0.0f;
        if constexpr (MTILES > 2) c2[i] = 0.0f;
        if constexpr (MTILES > 3) c3[i] = 0.0f;
    }

    p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, 0, tile_row_base, P.K, P.exp_base, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws1, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            auto a0 = tA.slice<BK, BM>(k_cur, 0); op.run(a0, tB0, c0);
            if constexpr (MTILES > 1) { auto a1 = tA.slice<BK, BM>(k_cur, 64);  op.run(a1, tB0, c1); }
            if constexpr (MTILES > 2) { auto a2 = tA.slice<BK, BM>(k_cur, 128); op.run(a2, tB0, c2); }
            if constexpr (MTILES > 3) { auto a3 = tA.slice<BK, BM>(k_cur, 192); op.run(a3, tB0, c3); }
        } else {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            auto a0 = tA.slice<BK, BM>(k_cur, 0); op.run(a0, tB1, c0);
            if constexpr (MTILES > 1) { auto a1 = tA.slice<BK, BM>(k_cur, 64);  op.run(a1, tB1, c1); }
            if constexpr (MTILES > 2) { auto a2 = tA.slice<BK, BM>(k_cur, 128); op.run(a2, tB1, c2); }
            if constexpr (MTILES > 3) { auto a3 = tA.slice<BK, BM>(k_cur, 192); op.run(a3, tB1, c3); }
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    c0.store(tCs); p7_reduce_64x64_8sg_argmax_lse<USE_GRAMMAR_MASK>(smem.Ys, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, 0, n0, tgid_x, tid, P);
    if constexpr (MTILES > 1) { c1.store(tCs); p7_reduce_64x64_8sg_argmax_lse<USE_GRAMMAR_MASK>(smem.Ys, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, 64, n0, tgid_x, tid, P); }
    if constexpr (MTILES > 2) { c2.store(tCs); p7_reduce_64x64_8sg_argmax_lse<USE_GRAMMAR_MASK>(smem.Ys, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, 128, n0, tgid_x, tid, P); }
    if constexpr (MTILES > 3) { c3.store(tCs); p7_reduce_64x64_8sg_argmax_lse<USE_GRAMMAR_MASK>(smem.Ys, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, 192, n0, tgid_x, tid, P); }
}

template <int MTILES>
static inline void p7_sz12_bm64_8sg_fused_h1_impl(
    device bfloat* X,
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint* tile_esc_off,
    const device uint* tile_esc_val,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    device float* out_sum_u,
    constant P7HeadParams& P,
    threadgroup P7TgMem16K& smem,
    uint tgid_x,
    uint tid)
{
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.Ys, extents<int, BN, BM>());

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;
    const uint tile_row_base = tgid_x * n_ktiles;

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        c0[i] = 0.0f;
        if constexpr (MTILES > 1) c1[i] = 0.0f;
        if constexpr (MTILES > 2) c2[i] = 0.0f;
        if constexpr (MTILES > 3) c3[i] = 0.0f;
    }

    p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, 0, tile_row_base, P.K, P.exp_base, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws1, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            auto a0 = tA.slice<BK, BM>(k_cur, 0); op.run(a0, tB0, c0);
            if constexpr (MTILES > 1) { auto a1 = tA.slice<BK, BM>(k_cur, 64);  op.run(a1, tB0, c1); }
            if constexpr (MTILES > 2) { auto a2 = tA.slice<BK, BM>(k_cur, 128); op.run(a2, tB0, c2); }
            if constexpr (MTILES > 3) { auto a3 = tA.slice<BK, BM>(k_cur, 192); op.run(a3, tB0, c3); }
        } else {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            auto a0 = tA.slice<BK, BM>(k_cur, 0); op.run(a0, tB1, c0);
            if constexpr (MTILES > 1) { auto a1 = tA.slice<BK, BM>(k_cur, 64);  op.run(a1, tB1, c1); }
            if constexpr (MTILES > 2) { auto a2 = tA.slice<BK, BM>(k_cur, 128); op.run(a2, tB1, c2); }
            if constexpr (MTILES > 3) { auto a3 = tA.slice<BK, BM>(k_cur, 192); op.run(a3, tB1, c3); }
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    c0.store(tCs); p7_reduce_64x64_8sg_argmax_lse_h1(smem.Ys, out_max_val, out_max_idx, out_sum_exp, out_sum_u, 0, n0, tgid_x, tid, P);
    if constexpr (MTILES > 1) { c1.store(tCs); p7_reduce_64x64_8sg_argmax_lse_h1(smem.Ys, out_max_val, out_max_idx, out_sum_exp, out_sum_u, 64, n0, tgid_x, tid, P); }
    if constexpr (MTILES > 2) { c2.store(tCs); p7_reduce_64x64_8sg_argmax_lse_h1(smem.Ys, out_max_val, out_max_idx, out_sum_exp, out_sum_u, 128, n0, tgid_x, tid, P); }
    if constexpr (MTILES > 3) { c3.store(tCs); p7_reduce_64x64_8sg_argmax_lse_h1(smem.Ys, out_max_val, out_max_idx, out_sum_exp, out_sum_u, 192, n0, tgid_x, tid, P); }
}

#define P7_DEF_BM64_8SG_FUSED(MT) \
kernel void p7_head_sz12_bm64_8sg_mt##MT##_fused( \
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]], \
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]], \
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]], \
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]], \
    constant P7HeadParams& P [[buffer(8)]], \
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup P7TgMem16K smem; \
    p7_sz12_bm64_8sg_fused_impl<MT, false>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, nullptr, P, smem, tgid_x, tid); \
} \
kernel void p7_head_sz12_bm64_8sg_mt##MT##_fused_masked( \
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]], \
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]], \
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]], \
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]], \
    constant P7HeadParams& P [[buffer(8)]], const device uint* grammar_bitmask [[buffer(9)]], \
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup P7TgMem16K smem; \
    p7_sz12_bm64_8sg_fused_impl<MT, true>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, P, smem, tgid_x, tid); \
}

#define P7_DEF_BM64_8SG_FUSED_H1(MT) \
kernel void p7_head_sz12_bm64_8sg_mt##MT##_fused_h1( \
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]], \
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]], \
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]], \
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]], \
    device float* out_sum_u [[buffer(8)]], constant P7HeadParams& P [[buffer(9)]], \
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup P7TgMem16K smem; \
    p7_sz12_bm64_8sg_fused_h1_impl<MT>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, out_sum_u, P, smem, tgid_x, tid); \
}

P7_DEF_BM64_8SG_FUSED(1)
P7_DEF_BM64_8SG_FUSED(2)
P7_DEF_BM64_8SG_FUSED(3)
P7_DEF_BM64_8SG_FUSED(4)

P7_DEF_BM64_8SG_FUSED_H1(1)
P7_DEF_BM64_8SG_FUSED_H1(2)
P7_DEF_BM64_8SG_FUSED_H1(3)
P7_DEF_BM64_8SG_FUSED_H1(4)

// Regime 2b (M=65..128, 0 B spill, 16 KiB P7TgMem16K exact via 2x64 strips)
kernel void p7_head_sz12_bm128_8sg_1iter_fused(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    constant P7HeadParams& P [[buffer(8)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_impl<2, false>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, nullptr, P, smem, tgid_x, tid);
}

kernel void p7_head_sz12_bm128_8sg_1iter_fused_masked(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    constant P7HeadParams& P [[buffer(8)]], const device uint* grammar_bitmask [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_impl<2, true>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, P, smem, tgid_x, tid);
}

kernel void p7_head_sz12_bm128_8sg_1iter_fused_h1(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    device float* out_sum_u [[buffer(8)]], constant P7HeadParams& P [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_h1_impl<2>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, out_sum_u, P, smem, tgid_x, tid);
}

// Regime 3 (M=129..192, 0 B spill, 16 KiB P7TgMem16K exact via 3x64 strips)
kernel void p7_head_sz12_bm128_64_asym_8sg_fused(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    constant P7HeadParams& P [[buffer(8)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_impl<3, false>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, nullptr, P, smem, tgid_x, tid);
}

kernel void p7_head_sz12_bm128_64_asym_8sg_fused_masked(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    constant P7HeadParams& P [[buffer(8)]], const device uint* grammar_bitmask [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_impl<3, true>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, P, smem, tgid_x, tid);
}

kernel void p7_head_sz12_bm128_64_asym_8sg_fused_h1(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    device float* out_sum_u [[buffer(8)]], constant P7HeadParams& P [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_h1_impl<3>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, out_sum_u, P, smem, tgid_x, tid);
}

// Regime 4 (M=193..256, 0 B spill, 16 KiB P7TgMem16K exact via 4x64 strips)
kernel void p7_head_sz12_bm128_8sg_2iter_fused(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    constant P7HeadParams& P [[buffer(8)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_impl<4, false>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, nullptr, P, smem, tgid_x, tid);
}

kernel void p7_head_sz12_bm128_8sg_2iter_fused_masked(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    constant P7HeadParams& P [[buffer(8)]], const device uint* grammar_bitmask [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_impl<4, true>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, grammar_bitmask, P, smem, tgid_x, tid);
}

kernel void p7_head_sz12_bm128_8sg_2iter_fused_h1(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* out_max_val [[buffer(5)]],
    device uint* out_max_idx [[buffer(6)]], device float* out_sum_exp [[buffer(7)]],
    device float* out_sum_u [[buffer(8)]], constant P7HeadParams& P [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_fused_h1_impl<4>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, out_max_val, out_max_idx, out_sum_exp, out_sum_u, P, smem, tgid_x, tid);
}

// Final Argmax + Exact LSE + Streaming H_1 = log(S) - U/S across N/64 blocks (NaN-safe, zero cancellation!)
kernel void p7_head_sz12_argmax_lse_h1_final(
    const device float* blk_max_val [[buffer(0)]],
    const device uint*  blk_max_idx [[buffer(1)]],
    const device float* blk_sum_exp [[buffer(2)]],
    const device float* blk_sum_u   [[buffer(3)]],
    device uint*  out_tok [[buffer(4)]],
    device float* out_max [[buffer(5)]],
    device float* out_lse [[buffer(6)]],
    device float* out_h1  [[buffer(7)]],
    device Up5TargetEntropyOut* out_entropy [[buffer(8)]],
    constant P7HeadParams& P [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid_x;
    if (b >= P.B) return;
    const uint n_blocks = P.n_blocks;
    const ulong base = ulong(b) * ulong(n_blocks);

    float bv = -INFINITY;
    uint  bi = 0u;
    for (uint i = tid; i < n_blocks; i += 256u) {
        const float v = blk_max_val[base + i];
        const uint idx = blk_max_idx[base + i];
        if (!isnan(v) && (v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup float sg_se[8];
    threadgroup float sg_su[8];
    if (lane == 0u) { sg_v[sg_id] = bv; sg_i[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sg_i[lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(v, off);
            const uint  oi = simd_shuffle_xor(i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            sg_v[0] = v;
            out_tok[b] = i;
            out_max[b] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = sg_v[0];
    if (!isfinite(gmax)) {
        if (tid == 0u) {
            out_lse[b] = gmax;
            out_h1[b]  = 0.0f;
            Up5TargetEntropyOut eo;
            eo.target_lse = gmax;
            eo.target_max = gmax;
            eo.target_H1  = 0.0f;
            eo.flags      = kUp5EntropyFlagNonFinite;
            out_entropy[b] = eo;
        }
        return;
    }

    float se = 0.0f;
    float su = 0.0f;
    for (uint i = tid; i < n_blocks; i += 256u) {
        const float mj = blk_max_val[base + i];
        const float sj = blk_sum_exp[base + i];
        const float uj = blk_sum_u[base + i];
        if (sj > 0.0f && isfinite(mj) && isfinite(uj)) {
            const float dj = mj - gmax;
            const float wj = exp(dj);
            if (wj > 0.0f) {
                se += sj * wj;
                su += (uj + sj * dj) * wj;
            }
        }
    }
    se = simd_sum(se);
    su = simd_sum(su);
    if (lane == 0u) { sg_se[sg_id] = se; sg_su[sg_id] = su; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float s = simd_sum((lane < 8u) ? sg_se[lane] : 0.0f);
        const float u = simd_sum((lane < 8u) ? sg_su[lane] : 0.0f);
        if (lane == 0u) {
            if (s > 0.0f && isfinite(s) && isfinite(u)) {
                const float lse_v = gmax + log(max(s, 1e-38f));
                const float h1_v  = up5_entropy_h1_from_su(s, u);
                out_lse[b] = lse_v;
                out_h1[b]  = h1_v;
                Up5TargetEntropyOut eo;
                eo.target_lse = lse_v;
                eo.target_max = gmax;
                eo.target_H1  = h1_v;
                eo.flags      = kUp5EntropyFlagValid;
                out_entropy[b] = eo;
            } else {
                out_lse[b] = gmax;
                out_h1[b]  = 0.0f;
                Up5TargetEntropyOut eo;
                eo.target_lse = gmax;
                eo.target_max = gmax;
                eo.target_H1  = 0.0f;
                eo.flags      = kUp5EntropyFlagNonFinite;
                out_entropy[b] = eo;
            }
        }
    }
}

// T>0 Full-Logits DRAM single-weight-pass kernels (16 KiB TGMem, 0 B spill, 100% shader-val clean!)
kernel void p7_head_sz12_bm128_64_asym_8sg_dram(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BN = 64, BK = 64, NSG = 8;
    threadgroup bfloat Ws0[BK * BN];
    threadgroup bfloat Ws1[BK * BN];

    constexpr auto desc128 = matmul2d_descriptor(
        128, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc64 = matmul2d_descriptor(
        64, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc128, execution_simdgroups<NSG>> op128;
    matmul2d<desc64,  execution_simdgroups<NSG>> op64;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tC  = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), int(P.B_pad)));

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;
    const uint tile_row_base = tgid_x * n_ktiles;

    auto sA0 = tA.slice<BK, 128>(0, 0);
    auto sA1 = tA.slice<BK, 64>(0, 128);
    auto c0 = op128.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op64.template  get_destination_cooperative_tensor<decltype(sA1), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;

    p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws0, n0, 0, tile_row_base, P.K, P.exp_base, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, 128>(k_cur, 0);
        auto a1 = tA.slice<BK, 64>(k_cur, 128);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws1, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            op128.run(a0, tB0, c0);
            op64.run(a1, tB0, c1);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws0, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            op128.run(a0, tB1, c0);
            op64.run(a1, tB1, c1);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto sC0 = tC.slice<BN, 128>(n0, 0);
    auto sC1 = tC.slice<BN, 64>(n0, 128);
    c0.store(sC0);
    c1.store(sC1);
}

kernel void p7_head_sz12_bm128_8sg_2iter_dram(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 128, BN = 64, BK = 64, NSG = 8;
    threadgroup bfloat Ws0[BK * BN];
    threadgroup bfloat Ws1[BK * BN];

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tC  = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), int(P.B_pad)));

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;
    const uint tile_row_base = tgid_x * n_ktiles;

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws0, n0, 0, tile_row_base, P.K, P.exp_base, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, BM>(k_cur, 0);
        auto a1 = tA.slice<BK, BM>(k_cur, 128);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws1, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            op.run(a0, tB0, c0);
            op.run(a1, tB0, c1);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws0, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            op.run(a0, tB1, c0);
            op.run(a1, tB1, c1);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto sC0 = tC.slice<BN, BM>(n0, 0);
    auto sC1 = tC.slice<BN, BM>(n0, 128);
    c0.store(sC0);
    c1.store(sC1);
}

// Final Argmax + Exact LSE reduction across P.n_blocks blocks (1 TG = 256 thr per row; WAR-free sg_se!)
// NP-6 FIX (p7:1226): fail-closed !isfinite(gmax) check prevents exp(-INF - (-INF)) = NaN!

struct p7_df64 {
    float hi;
    float lo;
};

static inline p7_df64 p7_df64_twosum(float a, float b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const float s = a + b;
        const float v = s - a;
        const float e = (a - (s - v)) + (b - v);
        return {s, e};
    }
}

static inline p7_df64 p7_df64_add(p7_df64 a, float b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const p7_df64 s = p7_df64_twosum(a.hi, b);
        const float t = a.lo + s.lo;
        return p7_df64_twosum(s.hi, t);
    }
}

static inline p7_df64 p7_df64_scale(p7_df64 a, float s) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const float p  = a.hi * s;
        const float pe = fma(a.hi, s, -p);
        const float t  = fma(a.lo, s, pe);
        return p7_df64_twosum(p, t);
    }
}


// --- Recovered UP2-P7 required kernels ---
template <int BM0, int BM1>
static inline void p7_head_sz12_asym_8sg_dram_impl(
    device bfloat* X,
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint* tile_esc_off,
    const device uint* tile_esc_val,
    device float* Y,
    constant P7HeadParams& P,
    threadgroup bfloat* Ws0,
    threadgroup bfloat* Ws1,
    uint tgid_x,
    uint tid)
{
    constexpr int BN = 64, BK = 64, NSG = 8;
    constexpr auto desc0 = matmul2d_descriptor(
        BM0, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc1 = matmul2d_descriptor(
        BM1, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc0, execution_simdgroups<NSG>> op0;
    matmul2d<desc1, execution_simdgroups<NSG>> op1;

    const bool guard_m = ((P.flags & kP7FlagGuardM) != 0u) && (P.B < P.B_pad);
    const int x_rows = int(guard_m ? P.B : P.B_pad);
    const int y_rows = int(guard_m ? P.B : P.B_pad);
    const bool has_c1 = (!guard_m) || (P.B > uint(BM0));
    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), x_rows));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tC  = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), y_rows));

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;
    const uint tile_row_base = tgid_x * n_ktiles;

    auto sA0 = tA.slice<BK, BM0>(0, 0);
    auto sA1 = tA.slice<BK, BM1>(0, BM0);
    auto c0 = op0.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op1.template get_destination_cooperative_tensor<decltype(sA1), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;

    p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws0, n0, 0, tile_row_base, P.K, P.exp_base, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, BM0>(k_cur, 0);
        auto a1 = tA.slice<BK, BM1>(k_cur, BM0);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws1, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            op0.run(a0, tB0, c0);
            if (has_c1) op1.run(a1, tB0, c1);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Ws0, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
            op0.run(a0, tB1, c0);
            if (has_c1) op1.run(a1, tB1, c1);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!guard_m || P.B >= uint(BM0)) {
        auto sC0 = tC.slice<BN, BM0>(n0, 0);
        c0.store(sC0);
    } else if (P.B > 0u) {
        auto sC0 = tC.slice(n0, 0);
        c0.store(sC0);
    }
    if (has_c1) {
        if (!guard_m || P.B >= uint(BM0 + BM1)) {
            auto sC1 = tC.slice<BN, BM1>(n0, BM0);
            c1.store(sC1);
        } else {
            auto sC1 = tC.slice(n0, BM0);
            c1.store(sC1);
        }
    }
}

kernel void p7_head_sz12_bm64_32_asym_8sg_dram(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64];
    threadgroup bfloat Ws1[64 * 64];
    p7_head_sz12_asym_8sg_dram_impl<64, 32>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y, P, Ws0, Ws1, tgid_x, tid);
}

kernel void p7_head_sz12_bm128_32_asym_8sg_dram(
    device bfloat* X [[buffer(0)]], const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]], const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]], device float* Y [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64];
    threadgroup bfloat Ws1[64 * 64];
    p7_head_sz12_asym_8sg_dram_impl<128, 32>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y, P, Ws0, Ws1, tgid_x, tid);
}


struct P7ReduceEpi16K {
    atomic_uint rmax_ord[128]; // 512 B (Pass 1 ordered-u32 max across 8 SGs)
    atomic_uint rarg[128];     // 512 B (Pass 2 lowest-col tie-break min across 8 SGs)
    atomic_uint rse_fx[128];   // 512 B (2^-25 fixed-point sum_exp, deterministic uint32!)
}; // 1,536 B exact
static_assert(sizeof(P7ReduceEpi16K) == 1536u, "P7ReduceEpi16K must be exactly 1,536 B");

static inline uint p7_f32_to_ordered_u32(float f) {
    // UP1-P02: Canonical ordered u32 preserving +INFINITY and propagating NaN strictly above +INFINITY:
    //   -INFINITY -> 0x007FFFFFu, -0.0f/+0.0f -> 0x80000000u, +INFINITY -> 0xFF800000u, NaN -> 0xFFFFFFFFu.
    if (isnan(f)) return 0xFFFFFFFFu;
    const float fn = (f == 0.0f) ? 0.0f : f;
    const uint u = as_type<uint>(fn);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

__attribute__((unused)) static inline float p7_ordered_u32_to_f32(uint k) {
    const uint u = ((k & 0x80000000u) != 0u) ? (k ^ 0x80000000u) : (~k);
    return as_type<float>(u);
}

template <int BM, int BN, typename CtT>
__attribute__((unused)) static inline void p7_reduce_ct_bmx64_8sg_argmax_lse(
    thread CtT& c_reg,
    threadgroup P7ReduceEpi16K& epi,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    int m_base,
    int n0,
    uint tgid_x,
    uint tid,
    constant P7HeadParams& P)
{
    static_assert(BN <= 64, "2^-25 fixed-point uint32 sum_exp requires BN <= 64");
    static_assert(BM <= 128, "P7ReduceEpi16K supports BM <= 128");
    constexpr float kFxScale = 33554432.0f;         // 2^25
    constexpr float kFxInv   = 1.0f / 33554432.0f;  // 2^-25

    if (tid < uint(BM)) {
        atomic_store_explicit(&epi.rmax_ord[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&epi.rarg[tid], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&epi.rse_fx[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint16_t cap = c_reg.get_capacity();
    for (uint16_t i = 0u; i < cap; ++i) {
        if (c_reg.is_valid_element(i)) {
            const auto coord = c_reg.get_multidimensional_index(i);
            const uint lr = uint(coord[1]);
            const uint lc = uint(coord[0]);
            if (uint(m_base) + lr < P.B && uint(n0) + lc < P.N) {
                const uint ord = p7_f32_to_ordered_u32(c_reg[i]);
                atomic_fetch_max_explicit(&epi.rmax_ord[lr], ord, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint prev_lr = 0xFFFFFFFFu;
    uint acc_fx  = 0u;
    for (uint16_t i = 0u; i < cap; ++i) {
        if (c_reg.is_valid_element(i)) {
            const auto coord = c_reg.get_multidimensional_index(i);
            const uint lr = uint(coord[1]);
            const uint lc = uint(coord[0]);
            const uint col_g = uint(n0) + lc;
            if (uint(m_base) + lr < P.B && col_g < P.N) {
                const uint m_ord = atomic_load_explicit(&epi.rmax_ord[lr], memory_order_relaxed);
                if (m_ord == 0xFFFFFFFFu) {
                    continue;
                }
                const float v = c_reg[i];
                const uint v_ord = p7_f32_to_ordered_u32(v);
                if (v_ord == m_ord) {
                    atomic_fetch_min_explicit(&epi.rarg[lr], col_g, memory_order_relaxed);
                }
                const float rmax = p7_ordered_u32_to_f32(m_ord);
                if (rmax > -INFINITY) {
                    const float e = (rmax == INFINITY)
                        ? ((v == INFINITY) ? 1.0f : 0.0f)
                        : (isfinite(v) ? clamp(exp(((v == 0.0f) ? 0.0f : v) - rmax), 0.0f, 1.0f) : 0.0f);
                    const uint q = uint(rint(e * kFxScale));
                    if (lr == prev_lr) {
                        acc_fx += q;
                    } else {
                        if (prev_lr != 0xFFFFFFFFu && acc_fx != 0u) {
                            atomic_fetch_add_explicit(&epi.rse_fx[prev_lr], acc_fx, memory_order_relaxed);
                        }
                        prev_lr = lr;
                        acc_fx = q;
                    }
                }
            }
        }
    }
    if (prev_lr != 0xFFFFFFFFu && acc_fx != 0u) {
        atomic_fetch_add_explicit(&epi.rse_fx[prev_lr], acc_fx, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(BM)) {
        const uint row_g = uint(m_base) + tid;
        if (row_g < P.B) {
            const uint m_ord = atomic_load_explicit(&epi.rmax_ord[tid], memory_order_relaxed);
            const bool row_nan = (m_ord == 0xFFFFFFFFu);
            const float rmax = row_nan ? NAN : ((m_ord == 0u) ? -INFINITY : p7_ordered_u32_to_f32(m_ord));
            const uint arg_raw = atomic_load_explicit(&epi.rarg[tid], memory_order_relaxed);
            const uint arg_out = (row_nan || arg_raw == 0xFFFFFFFFu || rmax == -INFINITY) ? 0u : arg_raw;
            const uint se_raw = atomic_load_explicit(&epi.rse_fx[tid], memory_order_relaxed);
            const ulong out_off = ulong(row_g) * ulong(P.n_blocks) + ulong(tgid_x);
            out_max_val[out_off] = rmax;
            out_max_idx[out_off] = arg_out;
            out_sum_exp[out_off] = row_nan ? NAN : ((rmax == -INFINITY) ? 0.0f : (float(se_raw) * kFxInv));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline bool p7_rank_better(uint kA, uint idA, uint kB, uint idB) {
    return (kA > kB) || (kA == kB && idA < idB);
}

// Persistent per-(tg, row, quarter) top-K candidate buffer lives in SLC-hot device memory:
//   dev_topk_keys: [grid_x, B_pad, 4, K] uint32 (disjoint per thread -> 0 TGMem, 0 atomics!)
//   dev_topk_ids:  [grid_x, B_pad, 4, K] uint32
//   dev_row_state: [grid_x, B_pad, 4] float4    (m, se_hi, se_lo, as_type<float>(cur_cnt))
// Static TGMem == EXACT 16,384 B (static_assert verified, 0 B spill of local_topk into TGMem!).
kernel void p7_head_sz12_bm64_bn64_fused_topk(
    device bfloat* X                      [[buffer(0)]],
    const device uchar* sm_u8             [[buffer(1)]],
    const device uchar* exp4_pk           [[buffer(2)]],
    const device uint* tile_esc_off       [[buffer(3)]],
    const device uint* tile_esc_val       [[buffer(4)]],
    device uint* dev_topk_keys            [[buffer(5)]],
    device uint* dev_topk_ids             [[buffer(6)]],
    device float4* dev_row_state          [[buffer(7)]],
    const device uint* grammar_bitmask    [[buffer(8)]],
    constant P7HeadParams& P              [[buffer(9)]],
    uint tgid_x                           [[threadgroup_position_in_grid]],
    uint grid_x                           [[threadgroups_per_grid]],
    uint tid                              [[thread_index_in_threadgroup]])
{
    if (P.B == 0u || P.B > 256u) return;
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    threadgroup P7TgMem16K smem;
    static_assert(sizeof(P7TgMem16K) == 16384u, "P7TgMem16K must be EXACT 16,384 B");

    const uint K_cap = min(max(P.top_k, 1u), 256u);
    const uint n_ktiles = P.K >> 6;
    const uint n_ntiles = P.N >> 6;
    const bool apply_mask = (P.flags & kP7FlagEmitBitmaskApply) != 0u;
    const bool skip_se = (P.flags & kP7FlagSkipSumExp) != 0u;
    const uint mask_words = (P.N + 31u) >> 5;
    const uint m_tiles = (P.B + 63u) >> 6;

    // 4 threads/row x 64 rows = 256 threads; register state <= 20 regs/thr across MTILES<=4.
    const uint row_in_tile = tid >> 2;  // 0..63
    const uint quarter     = tid & 3u;  // 0..3 (16 cols per thread per tile)

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const bool guard_m = ((P.flags & kP7FlagGuardM) != 0u);
    (void)guard_m;
    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tYs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.Ys, extents<int, BN, BM>());

    // Outer loop over BM=64 strips keeps exactly ONE cooperative_tensor accumulator
    // and 6 scalar state registers live -> 0 B AGX3 stack spill, exact 16,384 B TGMem!
    const uint n_mt = min(m_tiles, 4u);
    for (uint mt = 0u; mt < n_mt; ++mt) {
        const uint m0 = mt * 64u;
        const uint row_g = m0 + row_in_tile;
        float r_m       = -INFINITY;
        float r_se_hi   = 0.0f;
        float r_se_lo   = 0.0f;
        uint  r_kth_key = 0x007FFFFFu;
        uint  r_kth_id  = 0xFFFFFFFFu;
        uint  r_cnt     = 0u;

        for (uint nt = tgid_x; nt < n_ntiles; nt += grid_x) {
            const int n0 = int(nt) * BN;
            const uint tile_row_base = nt * n_ktiles;

            auto sA_init = tA.slice<BK, BM>(0, int(m0));
            auto c0 = op.template get_destination_cooperative_tensor<decltype(sA_init), decltype(tB0), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;

            p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, 0, tile_row_base, P.K, P.exp_base, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kt = 0u; kt < n_ktiles; ++kt) {
                const int k_cur = int(kt << 6);
                const int k_nxt = int((kt + 1u) << 6);
                auto a0 = tA.slice<BK, BM>(k_cur, int(m0));
                if ((kt & 1u) == 0u) {
                    if (kt + 1u < n_ktiles) {
                        p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws1, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
                    }
                    op.run(a0, tB0, c0);
                } else {
                    if (kt + 1u < n_ktiles) {
                        p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
                    }
                    op.run(a0, tB1, c0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            c0.store(tYs);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_g < P.B) {
                const uint col0 = uint(n0) + quarter * 16u;
                const uint ybase = row_in_tile * 64u + quarter * 16u;
                float tmax = -INFINITY;
                for (uint c = 0u; c < 16u; ++c) {
                    float z = smem.Ys[ybase + c];
                    const uint vid = col0 + c;
                    if (apply_mask) {
                        const uint word = grammar_bitmask[ulong(row_g) * ulong(mask_words) + (vid >> 5)];
                        if ((word & (1u << (vid & 31u))) == 0u) z = -INFINITY;
                        smem.Ys[ybase + c] = z;
                    }
                    if (isfinite(z) && z > tmax) tmax = z;
                }

                // Mandatory full-V df64 sum_exp whenever !skip_se (NEVER skip sum_exp!)
                if (!skip_se && isfinite(tmax)) {
                    p7_df64 se = {r_se_hi, r_se_lo};
                    float cur_m = r_m;
                    if (tmax > cur_m) {
                        const float sc = isfinite(cur_m) ? exp(cur_m - tmax) : 0.0f;
                        se = p7_df64_scale(se, sc);
                        cur_m = tmax;
                    }
                    for (uint c = 0u; c < 16u; ++c) {
                        const float z = smem.Ys[ybase + c];
                        if (isfinite(z)) {
                            se = p7_df64_add(se, exp(z - cur_m));
                        }
                    }
                    r_m = cur_m;
                    r_se_hi = se.hi;
                    r_se_lo = se.lo;
                }

                // Skip top-K heap insert ONLY on strict tmax < cur_kth (when cnt >= K_cap)!
                const uint tmax_key = p7_f32_to_ordered_u32(tmax);
                if (isfinite(tmax) && (r_cnt < K_cap || tmax_key >= r_kth_key)) {
                    const ulong base_q = ((ulong(tgid_x) * ulong(P.B_pad) + ulong(row_g)) * 4ul + ulong(quarter)) * ulong(K_cap);
                    device uint* k_buf = dev_topk_keys + base_q;
                    device uint* i_buf = dev_topk_ids + base_q;
                    uint cnt = r_cnt;
                    uint kth_k = r_kth_key;
                    uint kth_i = r_kth_id;
                    for (uint c = 0u; c < 16u; ++c) {
                        const float z = smem.Ys[ybase + c];
                        if (!isfinite(z)) continue;
                        const uint vid = col0 + c;
                        const uint ck = p7_f32_to_ordered_u32(z);
                        if (cnt < K_cap) {
                            uint pos = cnt;
                            while (pos > 0u && p7_rank_better(ck, vid, k_buf[pos - 1u], i_buf[pos - 1u])) {
                                k_buf[pos] = k_buf[pos - 1u];
                                i_buf[pos] = i_buf[pos - 1u];
                                --pos;
                            }
                            k_buf[pos] = ck;
                            i_buf[pos] = vid;
                            ++cnt;
                            kth_k = k_buf[cnt - 1u];
                            kth_i = i_buf[cnt - 1u];
                        } else if (p7_rank_better(ck, vid, kth_k, kth_i)) {
                            uint pos = K_cap - 1u;
                            while (pos > 0u && p7_rank_better(ck, vid, k_buf[pos - 1u], i_buf[pos - 1u])) {
                                k_buf[pos] = k_buf[pos - 1u];
                                i_buf[pos] = i_buf[pos - 1u];
                                --pos;
                            }
                            k_buf[pos] = ck;
                            i_buf[pos] = vid;
                            kth_k = k_buf[K_cap - 1u];
                            kth_i = i_buf[K_cap - 1u];
                        }
                    }
                    r_cnt = cnt;
                    r_kth_key = kth_k;
                    r_kth_id = kth_i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (row_g < P.B) {
            const ulong s_idx = (ulong(tgid_x) * ulong(P.B_pad) + ulong(row_g)) * 4ul + ulong(quarter);
            dev_row_state[s_idx] = float4(r_m, r_se_hi, r_se_lo, as_type<float>(r_cnt));
        }
    }
}

// FIXABLE-8: Cross-tgid_x merge kernel reducing [n_slots, B_pad, 4, K] -> [B, K]
// plus exact global df64 (argmax, max, LSE) matching p7_head_sz12_bm64_bn64_fused_topk!
// Grid: (B, 1, 1), TG: (32, 1, 1).
kernel void p7_head_sz12_fused_topk_merge(
    const device uint* dev_topk_keys    [[buffer(0)]], // [n_slots, B_pad, 4, K]
    const device uint* dev_topk_ids     [[buffer(1)]], // [n_slots, B_pad, 4, K]
    const device float4* dev_row_state  [[buffer(2)]], // [n_slots, B_pad, 4] (m, se_hi, se_lo, cnt_bits)
    device uint* out_topk_keys          [[buffer(3)]], // [B, K]
    device uint* out_topk_ids           [[buffer(4)]], // [B, K]
    device uint* out_tok                [[buffer(5)]], // [B]
    device float* out_max               [[buffer(6)]], // [B]
    device float* out_lse               [[buffer(7)]], // [B]
    constant P7HeadParams& P            [[buffer(8)]], // n_blocks carries n_slots (<= 80)
    uint tgid_x                         [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    const uint row_g = tgid_x;
    if (row_g >= P.B || tid != 0u) return;

    const uint n_slots = min(max(P.n_blocks, 1u), 80u);
    const uint K_cap = min(max(P.top_k, 1u), 256u);
    const uint n_streams = n_slots * 4u; // <= 320
    const bool skip_se = (P.flags & kP7FlagSkipSumExp) != 0u;

    // 1. Global max & exact df64 sum_exp across all (tgid_x, quarter) streams
    float gm = -INFINITY;
    for (uint t = 0u; t < n_slots; ++t) {
        const ulong base_s = (ulong(t) * ulong(P.B_pad) + ulong(row_g)) * 4ul;
        for (uint q = 0u; q < 4u; ++q) {
            const float sm = dev_row_state[base_s + q].x;
            if (isfinite(sm) && sm > gm) gm = sm;
        }
    }
    p7_df64 tot_se = {0.0f, 0.0f};
    if (!skip_se && isfinite(gm)) {
        for (uint t = 0u; t < n_slots; ++t) {
            const ulong base_s = (ulong(t) * ulong(P.B_pad) + ulong(row_g)) * 4ul;
            for (uint q = 0u; q < 4u; ++q) {
                const float4 st = dev_row_state[base_s + q];
                if (isfinite(st.x)) {
                    const p7_df64 sc_se = p7_df64_scale({st.y, st.z}, exp(st.x - gm));
                    const p7_df64 s1 = p7_df64_add(tot_se, sc_se.hi);
                    tot_se = p7_df64_add(s1, sc_se.lo);
                }
            }
        }
    }

    // 2. K-way exact descending merge into out_topk_keys/out_topk_ids [B, K]
    //    (cursors kept in threadgroup memory: 320 * 4 = 1,280 B + counts 1,280 B = 2,560 B << 16 KiB!)
    threadgroup uint cur_pos[320];
    threadgroup uint cur_cnt[320];
    for (uint si = 0u; si < n_streams; ++si) {
        const uint t = si >> 2;
        const uint q = si & 3u;
        const ulong s_idx = (ulong(t) * ulong(P.B_pad) + ulong(row_g)) * 4ul + ulong(q);
        cur_pos[si] = 0u;
        cur_cnt[si] = min(as_type<uint>(dev_row_state[s_idx].w), K_cap);
    }

    const ulong out_base = ulong(row_g) * ulong(K_cap);
    uint n_emitted = 0u;
    for (uint o = 0u; o < K_cap; ++o) {
        uint best_si = 0xFFFFFFFFu;
        uint best_k = 0x007FFFFFu;
        uint best_i = 0xFFFFFFFFu;
        for (uint si = 0u; si < n_streams; ++si) {
            const uint cp = cur_pos[si];
            if (cp < cur_cnt[si]) {
                const uint t = si >> 2;
                const uint q = si & 3u;
                const ulong q_base = ((ulong(t) * ulong(P.B_pad) + ulong(row_g)) * 4ul + ulong(q)) * ulong(K_cap);
                const uint ck = dev_topk_keys[q_base + cp];
                const uint ci = dev_topk_ids[q_base + cp];
                if (p7_rank_better(ck, ci, best_k, best_i)) {
                    best_k = ck;
                    best_i = ci;
                    best_si = si;
                }
            }
        }
        if (best_si == 0xFFFFFFFFu) {
            out_topk_keys[out_base + o] = 0x007FFFFFu;
            out_topk_ids[out_base + o]  = 0xFFFFFFFFu;
        } else {
            out_topk_keys[out_base + o] = best_k;
            out_topk_ids[out_base + o]  = best_i;
            cur_pos[best_si] += 1u;
            ++n_emitted;
        }
    }

    if (n_emitted == 0u || !isfinite(gm)) {
        out_tok[row_g] = ((P.flags & kP7FlagEmitInvalidTok) != 0u) ? uint(kP9InvalidTokenSentinel) : 0u;
        out_max[row_g] = -INFINITY;
        out_lse[row_g] = -INFINITY;
    } else {
        out_tok[row_g] = out_topk_ids[out_base];
        out_max[row_g] = gm;
        out_lse[row_g] = skip_se ? gm : (gm + log(max(tot_se.hi + tot_se.lo, 1e-30f)));
    }
}

kernel void p7_head_sz12_argmax_lse_final(
    const device float* blk_max_val [[buffer(0)]],
    const device uint*  blk_max_idx [[buffer(1)]],
    const device float* blk_sum_exp [[buffer(2)]],
    device uint*  out_tok [[buffer(3)]],
    device float* out_max [[buffer(4)]],
    device float* out_lse [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid_x;
    if (b >= P.B) return;
    const uint n_blocks = P.n_blocks;
    const ulong base = ulong(b) * ulong(n_blocks);

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < n_blocks; i += 256u) {
        const float v = blk_max_val[base + i];
        const uint idx = blk_max_idx[base + i];
        if (!isnan(v) && (bi == 0xFFFFFFFFu || v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup float sg_se[8];
    if (lane == 0u) { sg_v[sg_id] = bv; sg_i[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(v, off);
            const uint  oi = simd_shuffle_xor(i, off);
            if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            sg_v[0] = v;
            out_tok[b] = i;
            out_max[b] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = sg_v[0];

    // FAIL-CLOSED FIX (p7:1226 / NP-6): prevent exp(-INF - (-INF)) = NaN!
    if (!isfinite(gmax)) {
        if (tid == 0u) out_lse[b] = gmax;
        return;
    }

    float se = 0.0f;
    for (uint i = tid; i < n_blocks; i += 256u) {
        const float mv = blk_max_val[base + i];
        if (isfinite(mv)) {
            se += blk_sum_exp[base + i] * exp(mv - gmax);
        }
    }
    se = simd_sum(se);
    if (lane == 0u) sg_se[sg_id] = se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float s = simd_sum((lane < 8u) ? sg_se[lane] : 0.0f);
        if (lane == 0u) out_lse[b] = gmax + log(max(s, 1e-38f));
    }
}

// ============================================================================
// 1D. NP-6 EXACT 0.000-NAT STREAMING p7_head_sz12_gemv_b{1..12}_argmax_lse
//     - M=1..8:  ROWS_PER_SG=2 (n_blocks = N/16 = 8,080; 0 B AGX3 spill, 1.15-1.66x vs bm64!)
//     - M=9..12: ROWS_PER_SG=1 (n_blocks = N/8  = 16,160; 0 B AGX3 spill, 1.10x vs bm64!)
//     - b16 PERMANENTLY PRUNED (spilled 64 B & regressed 0.695x on live M5 Ultra silicon!)
// ============================================================================
static inline float4 p7_sz12_decode4(uint sm4, uint e4, uint exp_base) {
    const uint s0 = sm4 & 0xFFu;
    const uint s1 = (sm4 >> 8) & 0xFFu;
    const uint s2 = (sm4 >> 16) & 0xFFu;
    const uint s3 = (sm4 >> 24) & 0xFFu;
    const uint c0 = e4 & 0xFu;
    const uint c1 = (e4 >> 4) & 0xFu;
    const uint c2 = (e4 >> 8) & 0xFu;
    const uint c3 = (e4 >> 12) & 0xFu;
    const ushort b0 = (c0 == 15u) ? ushort(0) : ushort(((s0 & 0x80u) << 8) | ((exp_base + c0) << 7) | (s0 & 0x7Fu));
    const ushort b1 = (c1 == 15u) ? ushort(0) : ushort(((s1 & 0x80u) << 8) | ((exp_base + c1) << 7) | (s1 & 0x7Fu));
    const ushort b2 = (c2 == 15u) ? ushort(0) : ushort(((s2 & 0x80u) << 8) | ((exp_base + c2) << 7) | (s2 & 0x7Fu));
    const ushort b3 = (c3 == 15u) ? ushort(0) : ushort(((s3 & 0x80u) << 8) | ((exp_base + c3) << 7) | (s3 & 0x7Fu));
    return float4(float(as_type<bfloat>(b0)), float(as_type<bfloat>(b1)),
                  float(as_type<bfloat>(b2)), float(as_type<bfloat>(b3)));
}

template <int BATCH, int ROWS_PER_SG>
static inline void p7_sz12_gemv_argmax_lse_impl(
    const device bfloat* X,
    const device uchar*  sm_u8,
    const device uchar*  exp4_pk,
    const device uint*   row_esc_off,
    const device ushort* esc_pos,
    const device bfloat* esc_bf,
    device float* blk_max_val,
    device uint*  blk_max_idx,
    device float* blk_sum_exp,
    constant P7HeadParams& P,
    threadgroup float* tg_logits,
    uint lane,
    uint sg,
    uint tgid)
{
    constexpr uint TG_ROWS = uint(8 * ROWS_PER_SG);
    const uint r0 = (tgid * 8u + sg) * uint(ROWS_PER_SG);
    if (r0 < P.N) {
        const uint r1 = (ROWS_PER_SG == 2) ? min(r0 + 1u, P.N - 1u) : r0;
        const uint eb = P.exp_base;

        const device uchar* smp0 = sm_u8 + ulong(r0) * ulong(P.K);
        const device uchar* e4p0 = exp4_pk + ulong(r0) * ulong(P.K >> 1);
        const device uchar* smp1 = sm_u8 + ulong(r1) * ulong(P.K);
        const device uchar* e4p1 = exp4_pk + ulong(r1) * ulong(P.K >> 1);

        float acc0[BATCH];
        float acc1[BATCH];
        #pragma clang loop unroll(full)
        for (int b = 0; b < BATCH; ++b) {
            acc0[b] = 0.0f;
            if constexpr (ROWS_PER_SG == 2) acc1[b] = 0.0f;
        }

        for (uint k = lane * 16u; k < P.K; k += 512u) {
            const uint4 sm0 = *reinterpret_cast<const device uint4*>(smp0 + k);
            const uint2 ep0 = *reinterpret_cast<const device uint2*>(e4p0 + (k >> 1));
            uint4 sm1 = uint4(0u);
            uint2 ep1 = uint2(0u);
            if constexpr (ROWS_PER_SG == 2) {
                sm1 = *reinterpret_cast<const device uint4*>(smp1 + k);
                ep1 = *reinterpret_cast<const device uint2*>(e4p1 + (k >> 1));
            }
            const uint s0a[4] = {sm0.x, sm0.y, sm0.z, sm0.w};
            const uint e0a[2] = {ep0.x, ep0.y};
            const uint s1a[4] = {sm1.x, sm1.y, sm1.z, sm1.w};
            const uint e1a[2] = {ep1.x, ep1.y};

            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const float4 w0 = p7_sz12_decode4(s0a[g], (e0a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu, eb);
                float4 w1 = float4(0.0f);
                if constexpr (ROWS_PER_SG == 2) {
                    w1 = p7_sz12_decode4(s1a[g], (e1a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu, eb);
                }
                const uint k_off = k + uint(g * 4);
                #pragma clang loop unroll(full)
                for (int b = 0; b < BATCH; ++b) {
                    const uint2 xp = *reinterpret_cast<const device uint2*>(X + ulong(b) * ulong(P.K) + k_off);
                    const bfloat2 xv0 = as_type<bfloat2>(xp.x);
                    const bfloat2 xv1 = as_type<bfloat2>(xp.y);
                    const float4 fx = float4(float(xv0.x), float(xv0.y), float(xv1.x), float(xv1.y));
                    acc0[b] = fma(fx.x, w0.x, fma(fx.y, w0.y, fma(fx.z, w0.z, fma(fx.w, w0.w, acc0[b]))));
                    if constexpr (ROWS_PER_SG == 2) {
                        acc1[b] = fma(fx.x, w1.x, fma(fx.y, w1.y, fma(fx.z, w1.z, fma(fx.w, w1.w, acc1[b]))));
                    }
                }
            }
        }

        for (uint e = row_esc_off[r0] + lane; e < row_esc_off[r0 + 1u]; e += 32u) {
            const uint pos = uint(esc_pos[e]);
            const float ew = float(esc_bf[e]);
            #pragma clang loop unroll(full)
            for (int b = 0; b < BATCH; ++b) {
                acc0[b] = fma(float(X[ulong(b) * ulong(P.K) + pos]), ew, acc0[b]);
            }
        }
        if constexpr (ROWS_PER_SG == 2) {
            if (r0 + 1u < P.N) {
                for (uint e = row_esc_off[r1] + lane; e < row_esc_off[r1 + 1u]; e += 32u) {
                    const uint pos = uint(esc_pos[e]);
                    const float ew = float(esc_bf[e]);
                    #pragma clang loop unroll(full)
                    for (int b = 0; b < BATCH; ++b) {
                        acc1[b] = fma(float(X[ulong(b) * ulong(P.K) + pos]), ew, acc1[b]);
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (int b = 0; b < BATCH; ++b) {
            const float s0 = simd_sum(acc0[b]);
            if (lane == 0u) tg_logits[uint(b) * TG_ROWS + sg * uint(ROWS_PER_SG)] = s0;
            if constexpr (ROWS_PER_SG == 2) {
                const float s1 = simd_sum(acc1[b]);
                if (lane == 0u) tg_logits[uint(b) * TG_ROWS + sg * 2u + 1u] = s1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = tgid * TG_ROWS;
    for (uint b = sg; b < uint(BATCH); b += 8u) {
        if (b < P.B) {
            const uint col = n0 + lane;
            const bool valid = (lane < TG_ROWS) && (col < P.N);
            const float raw_v = valid ? tg_logits[b * TG_ROWS + lane] : -INFINITY;
            const bool ok_v = valid && !isnan(raw_v);
            const float v = ok_v ? raw_v : -INFINITY;
            const float row_max = simd_max(v);
            const uint  win_i = simd_min((ok_v && v == row_max) ? col : 0xFFFFFFFFu);
            const float se = simd_sum((ok_v && isfinite(row_max)) ? exp(v - row_max) : 0.0f);
            if (lane == 0u) {
                const ulong o = ulong(b) * ulong(P.n_blocks) + ulong(tgid);
                blk_max_val[o] = row_max;
                blk_max_idx[o] = win_i;
                blk_sum_exp[o] = se;
            }
        }
    }
}

#define P7_DEF_GEMV_AL(BVAL, RPSG) \
kernel void p7_head_sz12_gemv_b##BVAL##_argmax_lse( \
    const device bfloat* X [[buffer(0)]], \
    const device uchar*  sm_u8 [[buffer(1)]], \
    const device uchar*  exp4_pk [[buffer(2)]], \
    const device uint*   row_esc_off [[buffer(3)]], \
    const device ushort* esc_pos [[buffer(4)]], \
    const device bfloat* esc_bf [[buffer(5)]], \
    device float* blk_max_val [[buffer(6)]], \
    device uint*  blk_max_idx [[buffer(7)]], \
    device float* blk_sum_exp [[buffer(8)]], \
    constant P7HeadParams& P [[buffer(9)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint tgid [[threadgroup_position_in_grid]]) \
{ \
    threadgroup float tg_logits[(BVAL) * 8 * (RPSG)]; \
    p7_sz12_gemv_argmax_lse_impl<(BVAL), (RPSG)>( \
        X, sm_u8, exp4_pk, row_esc_off, esc_pos, esc_bf, \
        blk_max_val, blk_max_idx, blk_sum_exp, P, tg_logits, lane, sg, tgid); \
}

P7_DEF_GEMV_AL(1,  2)
P7_DEF_GEMV_AL(2,  2)
P7_DEF_GEMV_AL(3,  2)
P7_DEF_GEMV_AL(4,  2)
P7_DEF_GEMV_AL(5,  2)
P7_DEF_GEMV_AL(6,  2)
P7_DEF_GEMV_AL(7,  2)
P7_DEF_GEMV_AL(8,  2)
P7_DEF_GEMV_AL(9,  1)
P7_DEF_GEMV_AL(10, 1)
P7_DEF_GEMV_AL(11, 1)
P7_DEF_GEMV_AL(12, 1)

// ============================================================================
// 1E. NP-6 T=0 GREEDY K=32 ZERO-Z_TAIL56 256/256-THR TOP-4 NAX SHORTLIST
//     + tau=2.0 MARGIN CERT + INDIRECT FAIL-CLOSED EXACT SZ12 FALLBACK!
//     - Hard-guarded strictly to T=0 greedy (zero T>0/filter/grammar/prompt_logprobs!)
//     - 0 B AGX3 stack spill & <= 16,384 B TGMem across ALL kernels!
//     - g32 strictly capped to M <= 64 (g32 mc2/mc3 permanently PRUNED!)
// ============================================================================
struct P7T0ShortlistParams {
    uint  M;        // Active batch rows (1..256)
    uint  M_pad;    // Padded batch rows for NAX tensor extent
    uint  N;        // Vocab size (129280)
    uint  K;        // Hidden dim (5120)
    uint  exp_base; // SplitZip-12b exponent base (112)
    uint  n_blocks; // N / BN
    uint  K_cand;   // 32
    float tau;      // Margin cert threshold (default 2.0f)
};

template <uint GS, uint N_G, uint G_PAD, bool WRITE_I8>
static inline void p7_t0_prep_act_impl(
    const device bfloat* X,
    device int8_t* qa,
    device float*  sa_kmaj,
    device half*   sx_rmaj,
    constant P7T0ShortlistParams& P,
    threadgroup float* sh_max,
    threadgroup float* sh_sum,
    uint2 tgid,
    uint tid)
{
    const uint g = tgid.x;
    const uint m = tgid.y;
    if (g >= G_PAD || m >= P.M_pad) return;

    if (g >= N_G) {
        if (tid == 0u) {
            sx_rmaj[ulong(m) * ulong(G_PAD) + ulong(g)] = half(0.0f);
        }
        return;
    }

    const bool active = (m < P.M);
    float amax = 0.0f;
    float ssum = 0.0f;
    float vals[4];
    constexpr uint ELEMS_PER_THR = (GS == 128u) ? 2u : 1u;
    constexpr uint TG_THR = (GS == 32u) ? 32u : 64u;

    #pragma clang loop unroll(full)
    for (uint e = 0u; e < ELEMS_PER_THR; ++e) {
        const uint k = g * GS + e * TG_THR + tid;
        const float v = (active && k < P.K) ? float(X[ulong(m) * ulong(P.K) + ulong(k)]) : 0.0f;
        vals[e] = v;
        amax = max(amax, fabs(v));
        ssum += v;
    }

    amax = simd_max(amax);
    ssum = simd_sum(ssum);
    if constexpr (TG_THR == 64u) {
        const uint sg = tid >> 5;
        const uint lane = tid & 31u;
        if (lane == 0u) {
            sh_max[sg] = amax;
            sh_sum[sg] = ssum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        amax = max(sh_max[0], sh_max[1]);
        ssum = sh_sum[0] + sh_sum[1];
    }

    if constexpr (WRITE_I8) {
        const float sc = (active && amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (active && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < ELEMS_PER_THR; ++e) {
            const uint k = g * GS + e * TG_THR + tid;
            if (k < P.K) {
                qa[ulong(m) * ulong(P.K) + ulong(k)] =
                    active ? int8_t(clamp(int(rint(vals[e] * inv_sc)), -127, 127)) : int8_t(0);
            }
        }
        if (tid == 0u) {
            sa_kmaj[ulong(g) * ulong(P.M_pad) + ulong(m)] = sc;
        }
    }
    if (tid == 0u) {
        sx_rmaj[ulong(m) * ulong(G_PAD) + ulong(g)] = half(active ? ssum : 0.0f);
    }
}

#define P7_DEF_T0_PREP_I8(NAME, GS, NG, GPAD) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], \
    device int8_t* qa [[buffer(1)]], \
    device float*  sa_kmaj [[buffer(2)]], \
    device half*   sx_rmaj [[buffer(3)]], \
    constant P7T0ShortlistParams& P [[buffer(4)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float sh_max[2]; \
    threadgroup float sh_sum[2]; \
    p7_t0_prep_act_impl<(GS), (NG), (GPAD), true>(X, qa, sa_kmaj, sx_rmaj, P, sh_max, sh_sum, tgid, tid); \
}

#define P7_DEF_T0_PREP_SX(NAME, GS, NG, GPAD) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], \
    device half* sx_rmaj [[buffer(1)]], \
    constant P7T0ShortlistParams& P [[buffer(2)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float sh_max[2]; \
    threadgroup float sh_sum[2]; \
    p7_t0_prep_act_impl<(GS), (NG), (GPAD), false>(X, nullptr, nullptr, sx_rmaj, P, sh_max, sh_sum, tgid, tid); \
}

P7_DEF_T0_PREP_I8(p7_t0_quant_act_i8_g32,  32u,  160u, 192u)
P7_DEF_T0_PREP_I8(p7_t0_quant_act_i8_g64,  64u,   80u, 128u)
P7_DEF_T0_PREP_I8(p7_t0_quant_act_i8_g128, 128u,  40u,  64u)
P7_DEF_T0_PREP_SX(p7_t0_sum_act_fp16_g32,  32u,  160u, 192u)
P7_DEF_T0_PREP_SX(p7_t0_sum_act_fp16_g64,  64u,   80u, 128u)
P7_DEF_T0_PREP_SX(p7_t0_sum_act_fp16_g128, 128u,  40u,  64u)

static inline float p7_t0_max_nan_prop(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : max(a, b);
}

static inline void p7_t0_insert_top4_v5(
    thread float (&tv)[4],
    thread uint  (&ti)[4],
    thread float& v5,
    float v,
    uint id)
{
    if (id == 0xFFFFFFFFu) return;
    if (isnan(v)) {
        v5 = v;
        return;
    }
    if (v > tv[0] || (v == tv[0] && id < ti[0])) {
        v5 = p7_t0_max_nan_prop(v5, tv[3]);
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = tv[0]; ti[1] = ti[0];
        tv[0] = v;     ti[0] = id;
    } else if (v > tv[1] || (v == tv[1] && id < ti[1])) {
        v5 = p7_t0_max_nan_prop(v5, tv[3]);
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = v;     ti[1] = id;
    } else if (v > tv[2] || (v == tv[2] && id < ti[2])) {
        v5 = p7_t0_max_nan_prop(v5, tv[3]);
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = v;     ti[2] = id;
    } else if (v > tv[3] || (v == tv[3] && id < ti[3])) {
        v5 = p7_t0_max_nan_prop(v5, tv[3]);
        tv[3] = v;     ti[3] = id;
    } else {
        v5 = p7_t0_max_nan_prop(v5, v);
    }
}

static inline void p7_t0_merge_top4_pair_v5(
    thread float (&tv)[4],
    thread uint  (&ti)[4],
    thread float& v5,
    uint xor_mask)
{
    const float pv0 = simd_shuffle_xor(tv[0], xor_mask);
    const uint  pi0 = simd_shuffle_xor(ti[0], xor_mask);
    const float pv1 = simd_shuffle_xor(tv[1], xor_mask);
    const uint  pi1 = simd_shuffle_xor(ti[1], xor_mask);
    const float pv2 = simd_shuffle_xor(tv[2], xor_mask);
    const uint  pi2 = simd_shuffle_xor(ti[2], xor_mask);
    const float pv3 = simd_shuffle_xor(tv[3], xor_mask);
    const uint  pi3 = simd_shuffle_xor(ti[3], xor_mask);
    const float pv5 = simd_shuffle_xor(v5, xor_mask);
    v5 = p7_t0_max_nan_prop(v5, pv5);
    p7_t0_insert_top4_v5(tv, ti, v5, pv0, pi0);
    p7_t0_insert_top4_v5(tv, ti, v5, pv1, pi1);
    p7_t0_insert_top4_v5(tv, ti, v5, pv2, pi2);
    p7_t0_insert_top4_v5(tv, ti, v5, pv3, pi3);
}

static inline void p7_t0_top4_merge_4thr_per_row(
    thread float (&tv)[4],
    thread uint  (&ti)[4],
    thread float& v5,
    uint q_c,
    uint row_g,
    uint blk_id,
    device float* out_top_val,
    device uint*  out_top_idx,
    constant P7T0ShortlistParams& P)
{
    // Exact associative (top-4, max-dropped v5) tree reduction across 4 disjoint lane slices
    p7_t0_merge_top4_pair_v5(tv, ti, v5, 1u);
    p7_t0_merge_top4_pair_v5(tv, ti, v5, 2u);
    if (q_c == 0u && row_g < P.M) {
        const ulong o = (ulong(row_g) * ulong(P.n_blocks) + ulong(blk_id)) * 4ul;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            out_top_val[o + j] = tv[j];
            out_top_idx[o + j] = ti[j];
        }
        const ulong v5_off = ulong(P.M) * ulong(P.n_blocks) * 4ul
                           + ulong(row_g) * ulong(P.n_blocks) + ulong(blk_id);
        out_top_val[v5_off] = v5;
    }
}

static inline void p7_t0_parallel_top4_64x64(
    const threadgroup float* Ys,
    device float* out_top_val,
    device uint*  out_top_idx,
    int m_base,
    int n0,
    uint blk_id,
    uint tid,
    constant P7T0ShortlistParams& P)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_loc = tid >> 2;
    const uint q_c   = tid & 3u;
    const uint row_g = uint(m_base) + r_loc;
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint  ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float v5 = -INFINITY;
    if (row_g < P.M) {
        const threadgroup float* rp = Ys + r_loc * 64u + q_c * 16u;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 16u; ++c) {
            const uint id = uint(n0) + q_c * 16u + c;
            if (id < P.N) {
                p7_t0_insert_top4_v5(tv, ti, v5, rp[c], id);
            }
        }
    }
    p7_t0_top4_merge_4thr_per_row(tv, ti, v5, q_c, row_g, blk_id, out_top_val, out_top_idx, P);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void p7_t0_parallel_top4_32x64(
    const threadgroup float* Ys,
    device float* out_top_val,
    device uint*  out_top_idx,
    int m_base,
    int n0,
    uint blk_id,
    uint tid,
    constant P7T0ShortlistParams& P)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_loc = tid >> 3;
    const uint c_grp = tid & 7u;
    const uint row_g = uint(m_base) + r_loc;
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint  ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float v5 = -INFINITY;
    if (row_g < P.M) {
        const threadgroup float* rp = Ys + r_loc * 64u + c_grp * 8u;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 8u; ++c) {
            const uint id = uint(n0) + c_grp * 8u + c;
            if (id < P.N) {
                p7_t0_insert_top4_v5(tv, ti, v5, rp[c], id);
            }
        }
    }
    p7_t0_merge_top4_pair_v5(tv, ti, v5, 4u);
    p7_t0_top4_merge_4thr_per_row(tv, ti, v5, c_grp, row_g, blk_id, out_top_val, out_top_idx, P);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void p7_t0_parallel_top4_16x128(
    const threadgroup float* Ys,
    device float* out_top_val,
    device uint*  out_top_idx,
    int m_base,
    int n0,
    uint blk_id,
    uint tid,
    constant P7T0ShortlistParams& P)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r_loc = tid >> 4;
    const uint c_grp = tid & 15u;
    const uint row_g = uint(m_base) + r_loc;
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint  ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    float v5 = -INFINITY;
    if (row_g < P.M) {
        const threadgroup float* rp = Ys + r_loc * 128u + c_grp * 8u;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 8u; ++c) {
            const uint id = uint(n0) + c_grp * 8u + c;
            if (id < P.N) {
                p7_t0_insert_top4_v5(tv, ti, v5, rp[c], id);
            }
        }
    }
    p7_t0_merge_top4_pair_v5(tv, ti, v5, 8u);
    p7_t0_merge_top4_pair_v5(tv, ti, v5, 4u);
    p7_t0_top4_merge_4thr_per_row(tv, ti, v5, c_grp, row_g, blk_id, out_top_val, out_top_idx, P);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint GS>
static inline void p7_t0_q4_gemv_b1_impl(
    const device bfloat* X,
    const device uchar*  w_int4b,
    const device half*   sw_kmaj,
    const device half*   bw_kmaj,
    device float*        out_top_val,
    device uint*         out_top_idx,
    constant P7T0ShortlistParams& P,
    threadgroup float*   tg_ys,
    uint tgid_x,
    uint sg,
    uint lane)
{
    const uint n_g = P.K / GS;
    const uint n0 = tgid_x * 64u;
    if (n0 >= P.N) return;

    for (uint pair = 0u; pair < 4u; ++pair) {
        const uint r0 = n0 + sg * 8u + pair * 2u;
        const uint r1 = min(r0 + 1u, P.N - 1u);
        const device uchar* w0 = w_int4b + ulong(r0) * ulong(P.K >> 1);
        const device uchar* w1 = w_int4b + ulong(r1) * ulong(P.K >> 1);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if constexpr (GS == 32u) {
            for (uint g = 0u; g < n_g; ++g) {
                const uint k = g * 32u + lane;
                const float xv = float(X[k]);
                const uint byte_idx = g * 16u + (lane >> 1);
                const uchar b0 = w0[byte_idx];
                const uchar b1 = w1[byte_idx];
                const int q0 = ((lane & 1u) == 0u) ? int(char(b0 << 4) >> 4) : int(char(b0) >> 4);
                const int q1 = ((lane & 1u) == 0u) ? int(char(b1 << 4) >> 4) : int(char(b1) >> 4);
                const float s0 = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(r0)]);
                const float o0 = float(bw_kmaj[ulong(g) * ulong(P.N) + ulong(r0)]);
                const float s1 = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(r1)]);
                const float o1 = float(bw_kmaj[ulong(g) * ulong(P.N) + ulong(r1)]);
                acc0 = fma(xv, fma(float(q0), s0, o0), acc0);
                acc1 = fma(xv, fma(float(q1), s1, o1), acc1);
            }
        } else if constexpr (GS == 64u) {
            for (uint g = 0u; g < n_g; ++g) {
                const uint k = g * 64u + lane * 2u;
                const bfloat2 xv = *reinterpret_cast<const device bfloat2*>(X + k);
                const uchar b0 = w0[g * 32u + lane];
                const uchar b1 = w1[g * 32u + lane];
                const float q0a = float(int(char(b0 << 4) >> 4));
                const float q0b = float(int(char(b0) >> 4));
                const float q1a = float(int(char(b1 << 4) >> 4));
                const float q1b = float(int(char(b1) >> 4));
                const float s0 = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(r0)]);
                const float o0 = float(bw_kmaj[ulong(g) * ulong(P.N) + ulong(r0)]);
                const float s1 = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(r1)]);
                const float o1 = float(bw_kmaj[ulong(g) * ulong(P.N) + ulong(r1)]);
                acc0 = fma(float(xv.x), fma(q0a, s0, o0), fma(float(xv.y), fma(q0b, s0, o0), acc0));
                acc1 = fma(float(xv.x), fma(q1a, s1, o1), fma(float(xv.y), fma(q1b, s1, o1), acc1));
            }
        } else {
            for (uint g = 0u; g < n_g; ++g) {
                const uint k = g * 128u + lane * 4u;
                const uint2 xp = *reinterpret_cast<const device uint2*>(X + k);
                const bfloat2 xa = as_type<bfloat2>(xp.x);
                const bfloat2 xb = as_type<bfloat2>(xp.y);
                const ushort p0 = *reinterpret_cast<const device ushort*>(w0 + g * 64u + lane * 2u);
                const ushort p1 = *reinterpret_cast<const device ushort*>(w1 + g * 64u + lane * 2u);
                const float s0 = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(r0)]);
                const float o0 = float(bw_kmaj[ulong(g) * ulong(P.N) + ulong(r0)]);
                const float s1 = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(r1)]);
                const float o1 = float(bw_kmaj[ulong(g) * ulong(P.N) + ulong(r1)]);
                const float q00 = float(int(char((p0 & 0xFFu) << 4) >> 4));
                const float q01 = float(int(char(p0 & 0xFFu) >> 4));
                const float q02 = float(int(char((p0 >> 8) << 4) >> 4));
                const float q03 = float(int(char(p0 >> 8) >> 4));
                const float q10 = float(int(char((p1 & 0xFFu) << 4) >> 4));
                const float q11 = float(int(char(p1 & 0xFFu) >> 4));
                const float q12 = float(int(char((p1 >> 8) << 4) >> 4));
                const float q13 = float(int(char(p1 >> 8) >> 4));
                acc0 = fma(float(xa.x), fma(q00, s0, o0), fma(float(xa.y), fma(q01, s0, o0), acc0));
                acc0 = fma(float(xb.x), fma(q02, s0, o0), fma(float(xb.y), fma(q03, s0, o0), acc0));
                acc1 = fma(float(xa.x), fma(q10, s1, o1), fma(float(xa.y), fma(q11, s1, o1), acc1));
                acc1 = fma(float(xb.x), fma(q12, s1, o1), fma(float(xb.y), fma(q13, s1, o1), acc1));
            }
        }

        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            tg_ys[sg * 8u + pair * 2u]      = acc0;
            tg_ys[sg * 8u + pair * 2u + 1u] = acc1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint q_c = lane & 3u;
        float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint  ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        float v5 = -INFINITY;
        if (lane < 4u) {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 16u; ++c) {
                const uint id = n0 + lane * 16u + c;
                if (id < P.N) {
                    p7_t0_insert_top4_v5(tv, ti, v5, tg_ys[lane * 16u + c], id);
                }
            }
        }
        p7_t0_top4_merge_4thr_per_row(tv, ti, v5, q_c, (lane < 4u) ? 0u : P.M, tgid_x, out_top_val, out_top_idx, P);
    }
}

#define P7_DEF_T0_GEMV_B1(NAME, GS) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], \
    const device uchar*  w_int4b [[buffer(1)]], \
    const device half*   sw_kmaj [[buffer(2)]], \
    const device half*   bw_kmaj [[buffer(3)]], \
    device float*        out_top_val [[buffer(4)]], \
    device uint*         out_top_idx [[buffer(5)]], \
    constant P7T0ShortlistParams& P [[buffer(6)]], \
    uint tgid_x [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_ys[64]; \
    p7_t0_q4_gemv_b1_impl<(GS)>(X, w_int4b, sw_kmaj, bw_kmaj, out_top_val, out_top_idx, P, tg_ys, tgid_x, sg, lane); \
}

P7_DEF_T0_GEMV_B1(p7_t0_q4_gemv_b1_g32,  32u)
P7_DEF_T0_GEMV_B1(p7_t0_q4_gemv_b1_g64,  64u)
P7_DEF_T0_GEMV_B1(p7_t0_q4_gemv_b1_g128, 128u)

template <int BK, uint N_GROUPS, int GS_MULT, int G_PAD>
static inline void p7_t0_bf16_i4b_bm16_bn128_impl(
    const device bfloat* X,
    const device half*   sx_rmaj,
    const device uchar*  w_int4b,
    const device half*   sw_kmaj,
    const device half*   bw_rmaj,
    device float*        out_top_val,
    device uint*         out_top_idx,
    constant P7T0ShortlistParams& P,
    threadgroup float*   tg_pool,
    uint2 tgid,
    uint tid)
{
    constexpr int BM = 16, BN = 128, NSG = 8;
    constexpr int ELEMS = (BM * BN) / (NSG * 32);
    const int n0 = int(tgid.x) * BN;
    if (n0 >= int(P.N)) return;

    threadgroup float* sh_sw0 = tg_pool;

    constexpr auto desc_mul = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<NSG>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<NSG>> op_acc;

    using A_t = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using B_t = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
    auto tA = A_t(const_cast<device bfloat*>(X), dextents<int32_t, 2>(int32_t(P.K), int32_t(P.M_pad)));
    auto tB = B_t(const_cast<device uchar*>(w_int4b), dextents<int32_t, 2>(int32_t(P.K), int32_t(P.N)));

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto sB0 = tB.slice<BK, BN>(0, n0);
    auto ct = op_mul.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(sA0)>, remove_addrspace_t<decltype(sB0)>, float>();

    uchar n_loc[ELEMS];
    uchar m_loc[ELEMS];
    float acc[ELEMS];
    #pragma clang loop unroll(full)
    for (int i = 0; i < ELEMS; ++i) {
        auto idx = ct.get_multidimensional_index(ushort(i));
        n_loc[i] = uchar(idx[0]);
        m_loc[i] = uchar(idx[1]);
        acc[i] = 0.0f;
    }

    auto stage_sw = [&](uint g, uint bi) {
        if (tid < uint(BN)) {
            sh_sw0[bi * uint(BN) + tid] = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(n0) + ulong(tid)]);
        }
    };
    stage_sw(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < N_GROUPS; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        if (g + 1u < N_GROUPS) stage_sw(g + 1u, nxt);

        const int k0 = int(g * uint(BK * GS_MULT));
        auto sA = tA.slice<BK, BM>(k0, 0);
        auto sB = tB.slice<BK, BN>(k0, n0);
        op_mul.run(sA, sB, ct);
        if constexpr (GS_MULT == 2) {
            auto sA_hi = tA.slice<BK, BM>(k0 + BK, 0);
            auto sB_hi = tB.slice<BK, BN>(k0 + BK, n0);
            op_acc.run(sA_hi, sB_hi, ct);
        }
        const uint coff = cur * uint(BN);
        #pragma clang loop unroll(full)
        for (int i = 0; i < ELEMS; ++i) {
            acc[i] = fma(ct[i], sh_sw0[coff + n_loc[i]], acc[i]);
        }
        if (g + 1u < N_GROUPS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (int i = 0; i < ELEMS; ++i) {
        tg_pool[uint(m_loc[i]) * uint(BN) + uint(n_loc[i])] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        constexpr auto desc_b = matmul2d_descriptor(
            BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_b, execution_simdgroups<NSG>> op_b;
        using Sx_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
        using Bw_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
        auto tSx = Sx_t(const_cast<device half*>(sx_rmaj), dextents<int32_t, 2>(G_PAD, int32_t(P.M_pad)));
        auto tBw = Bw_t(const_cast<device half*>(bw_rmaj), dextents<int32_t, 2>(G_PAD, int32_t(P.N)));
        auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        auto sSx0 = tSx.slice<64, BM>(0, 0);
        auto sBw0 = tBw.slice<64, BN>(0, n0);
        auto ct_b = op_b.template get_destination_cooperative_tensor<
            remove_addrspace_t<decltype(sSx0)>, remove_addrspace_t<decltype(sBw0)>, float>();
        ct_b.load(tCs);
        #pragma clang loop unroll(full)
        for (int gk = 0; gk < G_PAD; gk += 64) {
            auto sSx = tSx.slice<64, BM>(gk, 0);
            auto sBw = tBw.slice<64, BN>(gk, n0);
            op_b.run(sSx, sBw, ct_b);
        }
        ct_b.store(tCs);
    }

    p7_t0_parallel_top4_16x128(tg_pool, out_top_val, out_top_idx, 0, n0, tgid.x, tid, P);
}

#define P7_DEF_T0_BM16(NAME, BK, NGRP, GSM, GPAD) \
kernel void NAME( \
    const device bfloat* X [[buffer(0)]], \
    const device half*   sx_rmaj [[buffer(1)]], \
    const device uchar*  w_int4b [[buffer(2)]], \
    const device half*   sw_kmaj [[buffer(3)]], \
    const device half*   bw_rmaj [[buffer(4)]], \
    device float*        out_top_val [[buffer(5)]], \
    device uint*         out_top_idx [[buffer(6)]], \
    constant P7T0ShortlistParams& P [[buffer(7)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float tg_pool[16 * 128]; \
    p7_t0_bf16_i4b_bm16_bn128_impl<(BK), (NGRP), (GSM), (GPAD)>( \
        X, sx_rmaj, w_int4b, sw_kmaj, bw_rmaj, out_top_val, out_top_idx, P, tg_pool, tgid, tid); \
}

P7_DEF_T0_BM16(p7_t0_bf16_i4b_bm16_bn128_g32,  32, 160u, 1, 192)
P7_DEF_T0_BM16(p7_t0_bf16_i4b_bm16_bn128_g64,  64,  80u, 1, 128)
P7_DEF_T0_BM16(p7_t0_bf16_i4b_bm16_bn128_g128, 64,  40u, 2,  64)

template <int BM, int BN, int BK, uint N_GROUPS, int GS_MULT, int G_PAD, int MC>
static inline void p7_t0_fast_i8_i4b_nax_impl(
    const device int8_t* qa,
    const device float*  sa_kmaj,
    const device half*   sx_rmaj,
    const device uchar*  w_int4b,
    const device half*   sw_kmaj,
    const device half*   bw_rmaj,
    device float*        out_top_val,
    device uint*         out_top_idx,
    constant P7T0ShortlistParams& P,
    threadgroup float*   tg_pool,
    uint2 tgid,
    uint tid)
{
    constexpr int NSG = 8;
    constexpr int ELEMS = (BM * BN) / (NSG * 32);
    constexpr int M_TOT = BM * MC;
    constexpr uint STRIDE_BUF = uint(M_TOT + BN);

    const int n0 = int(tgid.x) * BN;
    const int m_base = int(tgid.y) * M_TOT;
    if (n0 >= int(P.N) || m_base >= int(P.M)) return;

    threadgroup float* sh_sa0 = tg_pool;
    threadgroup float* sh_sw0 = sh_sa0 + M_TOT;

    constexpr auto desc_mul = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<NSG>> op_mul;
    matmul2d<desc_acc, execution_simdgroups<NSG>> op_acc;

    using A_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    using B_t = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
    auto tA = A_t(const_cast<device int8_t*>(qa), dextents<int32_t, 2>(int32_t(P.K), int32_t(P.M_pad)));
    auto tB = B_t(const_cast<device uchar*>(w_int4b), dextents<int32_t, 2>(int32_t(P.K), int32_t(P.N)));

    auto sA0 = tA.slice<BK, BM>(0, m_base);
    auto sB0 = tB.slice<BK, BN>(0, n0);
    auto ct0 = op_mul.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(sA0)>, remove_addrspace_t<decltype(sB0)>, int32_t>();

    uchar n_loc[ELEMS];
    uchar m_loc[ELEMS];
    float acc0[ELEMS];
    float acc1[ELEMS];
    float acc2[ELEMS];
    #pragma clang loop unroll(full)
    for (int i = 0; i < ELEMS; ++i) {
        auto idx = ct0.get_multidimensional_index(ushort(i));
        n_loc[i] = uchar(idx[0]);
        m_loc[i] = uchar(idx[1]);
        acc0[i] = 0.0f;
        if constexpr (MC > 1) acc1[i] = 0.0f;
        if constexpr (MC > 2) acc2[i] = 0.0f;
    }

    auto stage_sa_sw = [&](uint g, uint bi) {
        const uint boff = bi * STRIDE_BUF;
        if (tid < uint(M_TOT)) sh_sa0[boff + tid] = sa_kmaj[ulong(g) * ulong(P.M_pad) + ulong(m_base) + ulong(tid)];
        if (tid < uint(BN))    sh_sw0[boff + tid] = float(sw_kmaj[ulong(g) * ulong(P.N) + ulong(n0) + ulong(tid)]);
    };

    stage_sa_sw(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < N_GROUPS; ++g) {
        const uint cur = g & 1u;
        const uint nxt = cur ^ 1u;
        if (g + 1u < N_GROUPS) stage_sa_sw(g + 1u, nxt);

        const uint coff = cur * STRIDE_BUF;
        const int k0 = int(g * uint(BK * GS_MULT));
        auto sB = tB.slice<BK, BN>(k0, n0);

        {
            auto sA = tA.slice<BK, BM>(k0, m_base);
            op_mul.run(sA, sB, ct0);
            if constexpr (GS_MULT == 2) {
                auto sA_hi = tA.slice<BK, BM>(k0 + BK, m_base);
                auto sB_hi = tB.slice<BK, BN>(k0 + BK, n0);
                op_acc.run(sA_hi, sB_hi, ct0);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < ELEMS; ++i) {
                const float sa_sw = sh_sa0[coff + m_loc[i]] * sh_sw0[coff + n_loc[i]];
                acc0[i] = fma(float(ct0[i]), sa_sw, acc0[i]);
            }
        }
        if constexpr (MC > 1) {
            auto sA = tA.slice<BK, BM>(k0, m_base + BM);
            op_mul.run(sA, sB, ct0);
            if constexpr (GS_MULT == 2) {
                auto sA_hi = tA.slice<BK, BM>(k0 + BK, m_base + BM);
                auto sB_hi = tB.slice<BK, BN>(k0 + BK, n0);
                op_acc.run(sA_hi, sB_hi, ct0);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < ELEMS; ++i) {
                const float sa_sw = sh_sa0[coff + m_loc[i] + uint(BM)] * sh_sw0[coff + n_loc[i]];
                acc1[i] = fma(float(ct0[i]), sa_sw, acc1[i]);
            }
        }
        if constexpr (MC > 2) {
            auto sA = tA.slice<BK, BM>(k0, m_base + 2 * BM);
            op_mul.run(sA, sB, ct0);
            if constexpr (GS_MULT == 2) {
                auto sA_hi = tA.slice<BK, BM>(k0 + BK, m_base + 2 * BM);
                auto sB_hi = tB.slice<BK, BN>(k0 + BK, n0);
                op_acc.run(sA_hi, sB_hi, ct0);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < ELEMS; ++i) {
                const float sa_sw = sh_sa0[coff + m_loc[i] + uint(2 * BM)] * sh_sw0[coff + n_loc[i]];
                acc2[i] = fma(float(ct0[i]), sa_sw, acc2[i]);
            }
        }
        if (g + 1u < N_GROUPS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_b = matmul2d_descriptor(
        BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_b, execution_simdgroups<NSG>> op_b;
    using Sx_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using Bw_t = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto tSx = Sx_t(const_cast<device half*>(sx_rmaj), dextents<int32_t, 2>(G_PAD, int32_t(P.M_pad)));
    auto tBw = Bw_t(const_cast<device half*>(bw_rmaj), dextents<int32_t, 2>(G_PAD, int32_t(P.N)));
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());

    auto emit_chunk = [&](const thread float (&acc)[ELEMS], int m_off) {
        if (m_off >= int(P.M)) return;
        #pragma clang loop unroll(full)
        for (int i = 0; i < ELEMS; ++i) {
            tg_pool[uint(m_loc[i]) * uint(BN) + uint(n_loc[i])] = acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            auto sSx0 = tSx.slice<64, BM>(0, m_off);
            auto sBw0 = tBw.slice<64, BN>(0, n0);
            auto ct_b = op_b.template get_destination_cooperative_tensor<
                remove_addrspace_t<decltype(sSx0)>, remove_addrspace_t<decltype(sBw0)>, float>();
            ct_b.load(tCs);
            #pragma clang loop unroll(full)
            for (int gk = 0; gk < G_PAD; gk += 64) {
                auto sSx = tSx.slice<64, BM>(gk, m_off);
                auto sBw = tBw.slice<64, BN>(gk, n0);
                op_b.run(sSx, sBw, ct_b);
            }
            ct_b.store(tCs);
        }
        if constexpr (BM == 64 && BN == 64) {
            p7_t0_parallel_top4_64x64(tg_pool, out_top_val, out_top_idx, m_off, n0, tgid.x, tid, P);
        } else {
            p7_t0_parallel_top4_32x64(tg_pool, out_top_val, out_top_idx, m_off, n0, tgid.x, tid, P);
        }
    };

    emit_chunk(acc0, m_base);
    if constexpr (MC > 1) emit_chunk(acc1, m_base + BM);
    if constexpr (MC > 2) emit_chunk(acc2, m_base + 2 * BM);
}

#define P7_DEF_T0_NAX(NAME, BM, BN, BK, NGRP, GSM, GPAD, MC) \
kernel void NAME( \
    const device int8_t* qa [[buffer(0)]], \
    const device float*  sa_kmaj [[buffer(1)]], \
    const device half*   sx_rmaj [[buffer(2)]], \
    const device uchar*  w_int4b [[buffer(3)]], \
    const device half*   sw_kmaj [[buffer(4)]], \
    const device half*   bw_rmaj [[buffer(5)]], \
    device float*        out_top_val [[buffer(6)]], \
    device uint*         out_top_idx [[buffer(7)]], \
    constant P7T0ShortlistParams& P [[buffer(8)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) \
{ \
    constexpr uint kPool = ((BM) * (BN) > 2 * ((BM) * (MC) + (BN))) \
                         ? uint((BM) * (BN)) : uint(2 * ((BM) * (MC) + (BN))); \
    threadgroup float tg_pool[kPool]; \
    p7_t0_fast_i8_i4b_nax_impl<(BM), (BN), (BK), (NGRP), (GSM), (GPAD), (MC)>( \
        qa, sa_kmaj, sx_rmaj, w_int4b, sw_kmaj, bw_rmaj, out_top_val, out_top_idx, P, tg_pool, tgid, tid); \
}

// g32 strictly capped to M <= 64 (mc1 ONLY; g32 mc2/mc3 permanently PRUNED — spilled 48/128 B!)
P7_DEF_T0_NAX(p7_t0_bm32_g32_mc1,      32, 64, 32, 160u, 1, 192, 1)
P7_DEF_T0_NAX(p7_t0_bm64_g32_mc1,      64, 64, 32, 160u, 1, 192, 1)

// g64 (ALL 0 B spill across M=1..256!)
P7_DEF_T0_NAX(p7_t0_bm32_g64_mc1,      32, 64, 64,  80u, 1, 128, 1)
P7_DEF_T0_NAX(p7_t0_bm64_g64_mc1,      64, 64, 64,  80u, 1, 128, 1)
P7_DEF_T0_NAX(p7_t0_bm64_g64_mc2_seq,  64, 64, 64,  80u, 1, 128, 2)
P7_DEF_T0_NAX(p7_t0_bm64_g64_mc3_seq,  64, 64, 64,  80u, 1, 128, 3)

// g128 (ALL 0 B spill across M=1..256!)
P7_DEF_T0_NAX(p7_t0_bm32_g128_mc1,     32, 64, 64,  40u, 2,  64, 1)
P7_DEF_T0_NAX(p7_t0_bm64_g128_mc1,     64, 64, 64,  40u, 2,  64, 1)
P7_DEF_T0_NAX(p7_t0_bm64_g128_mc2_seq, 64, 64, 64,  40u, 2,  64, 2)
P7_DEF_T0_NAX(p7_t0_bm64_g128_mc3_seq, 64, 64, 64,  40u, 2,  64, 3)

// Exact tie-safe global top-32 merge + tau=2.0 margin certificate (0 exp, 0 cutoff race)
kernel void p7_t0_global_top32_merge(
    const device float* tile_top_val [[buffer(0)]],
    const device uint*  tile_top_idx [[buffer(1)]],
    device uint*        out_cand_ids [[buffer(2)]],
    device float*       out_margin [[buffer(3)]],
    device uint*        out_margin_fail [[buffer(4)]],
    constant P7T0ShortlistParams& P [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (m >= P.M) return;
    const uint total_cands = P.n_blocks * 4u;
    const device float* vals = tile_top_val + ulong(m) * ulong(total_cands);
    const device uint*  idxs = tile_top_idx + ulong(m) * ulong(total_cands);

    float gmax = -INFINITY;
    bool saw_nan = false;
    for (uint i = tid; i < total_cands; i += 256u) {
        const float v = vals[i];
        if (isnan(v)) saw_nan = true;
        else gmax = max(gmax, v);
    }
    // Soundness certificate: incorporate every block's exact max-dropped logit (block_v5),
    // stored in tile_top_val after the [M, n_blocks * 4] top-4 plane.
    // Note: Stage-1 int4b logits are approximate (not bit-exact with SZ12); P.tau (default 2.0)
    // is calibrated under Track A Gate 2 Option A KLD to bound 2 * eps Stage-1 logit error.
    float v5_local = saw_nan ? NAN : -INFINITY;
    const device float* block_v5s =
        tile_top_val + ulong(P.M) * ulong(total_cands) + ulong(m) * ulong(P.n_blocks);
    for (uint b = tid; b < P.n_blocks; b += 256u) {
        v5_local = p7_t0_max_nan_prop(v5_local, block_v5s[b]);
    }
    threadgroup float sh_f[8];
    threadgroup float sh_v5[8];
    threadgroup uint  sh_nan[8];
    const uint sg_nan = simd_any(isnan(v5_local)) ? 1u : 0u;
    gmax = simd_max(gmax);
    v5_local = simd_max(isnan(v5_local) ? -INFINITY : v5_local);
    if (lane == 0u) {
        sh_f[sg] = gmax;
        sh_v5[sg] = v5_local;
        sh_nan[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float vm = (lane < 8u) ? sh_f[lane] : -INFINITY;
        const float gm = simd_max(vm);
        const float v5m = (lane < 8u) ? sh_v5[lane] : -INFINITY;
        const float mv5 = simd_max(v5m);
        const bool any_nan = simd_any(lane < 8u && sh_nan[lane] != 0u);
        if (lane == 0u) {
            sh_f[0] = gm;
            sh_v5[0] = any_nan ? NAN : mv5;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gmax = sh_f[0];
    const float max_block_v5 = sh_v5[0];

    threadgroup atomic_uint hist[256];
    threadgroup atomic_uint cnt_lt;
    threadgroup atomic_uint cnt_eq;
    threadgroup atomic_uint cb_shared;
    threadgroup float sel_v[32];
    threadgroup uint  sel_i[32];
    threadgroup float eq_v[256];
    threadgroup uint  eq_i[256];

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
        atomic_store_explicit(&cnt_lt, 0u, memory_order_relaxed);
        atomic_store_explicit(&cnt_eq, 0u, memory_order_relaxed);
        atomic_store_explicit(&cb_shared, 255u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_cands; i += 256u) {
        const float v = vals[i];
        const float d = gmax - v;
        const uint bin = !isfinite(d) ? 255u : uint(clamp(d * 8.0f, 0.0f, 255.0f));
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint cb = 255u;
        for (uint b = 0u; b < 256u; ++b) {
            acc += atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc >= 32u) { cb = b; break; }
        }
        atomic_store_explicit(&cb_shared, cb, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cb = atomic_load_explicit(&cb_shared, memory_order_relaxed);

    for (uint i = tid; i < total_cands; i += 256u) {
        const float v = vals[i];
        const float d = gmax - v;
        const uint bin = !isfinite(d) ? 255u : uint(clamp(d * 8.0f, 0.0f, 255.0f));
        if (bin < cb) {
            const uint pos = atomic_fetch_add_explicit(&cnt_lt, 1u, memory_order_relaxed);
            if (pos < 32u) {
                sel_v[pos] = v;
                sel_i[pos] = idxs[i];
            }
        } else if (bin == cb) {
            const uint pos = atomic_fetch_add_explicit(&cnt_eq, 1u, memory_order_relaxed);
            if (pos < 256u) {
                eq_v[pos] = v;
                eq_i[pos] = idxs[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint n_lt_raw = atomic_load_explicit(&cnt_lt, memory_order_relaxed);
        const uint n_eq_raw = atomic_load_explicit(&cnt_eq, memory_order_relaxed);
        const uint n_lt = min(n_lt_raw, 32u);
        const uint n_eq = min(n_eq_raw, 256u);
        const bool eq_overflow = (n_eq_raw > 256u);

        const uint need = 32u - n_lt;
        for (uint j = 0u; j < need && j < n_eq; ++j) {
            float bv = eq_v[j];
            uint  bi = eq_i[j];
            uint  bp = j;
            for (uint s = j + 1u; s < n_eq; ++s) {
                if (eq_v[s] > bv || (eq_v[s] == bv && eq_i[s] < bi)) {
                    bv = eq_v[s]; bi = eq_i[s]; bp = s;
                }
            }
            eq_v[bp] = eq_v[j];
            eq_i[bp] = eq_i[j];
            sel_v[n_lt + j] = bv;
            sel_i[n_lt + j] = bi;
        }
        const uint filled = min(32u, n_lt + n_eq);
        for (uint j = filled; j < 32u; ++j) {
            sel_v[j] = -INFINITY;
            sel_i[j] = 0xFFFFFFFFu;
        }
        for (uint a = 0u; a < 32u; ++a) {
            uint bp = a;
            for (uint b = a + 1u; b < 32u; ++b) {
                if (sel_v[b] > sel_v[bp] || (sel_v[b] == sel_v[bp] && sel_i[b] < sel_i[bp])) {
                    bp = b;
                }
            }
            if (bp != a) {
                const float tf = sel_v[a]; sel_v[a] = sel_v[bp]; sel_v[bp] = tf;
                const uint  tu = sel_i[a]; sel_i[a] = sel_i[bp]; sel_i[bp] = tu;
            }
        }
        device uint* dst = out_cand_ids + ulong(m) * 32ul;
        for (uint j = 0u; j < 32u; ++j) dst[j] = sel_i[j];
        const bool v5_nan = isnan(max_block_v5);
        const bool v5_pos_inf = (max_block_v5 == INFINITY);
        const bool v5_fail = v5_nan || v5_pos_inf ||
            (max_block_v5 > -INFINITY && max_block_v5 >= sel_v[0] - P.tau);
        const float eff_bound = (v5_nan || v5_pos_inf) ? max_block_v5 : max(sel_v[31], max_block_v5);
        const float margin = sel_v[0] - eff_bound;
        out_margin[m] = margin;
        out_margin_fail[m] =
            (eq_overflow || v5_fail || !isfinite(gmax) || !isfinite(margin) || !isfinite(P.tau) || P.tau < 0.0f || margin < P.tau)
                ? 1u : 0u;
    }
}

// Stage-2 exact SZ12 sparse rescore of the K=32 shortlist candidates (grid=(4, M, 1), tpg=256)
kernel void p7_t0_stage2_sz12_rescore32(
    const device bfloat* X [[buffer(0)]],
    const device uchar*  sm_u8 [[buffer(1)]],
    const device uchar*  exp4_pk [[buffer(2)]],
    const device uint*   row_esc_off [[buffer(3)]],
    const device ushort* esc_pos [[buffer(4)]],
    const device bfloat* esc_bf [[buffer(5)]],
    const device uint*   cand_ids [[buffer(6)]],
    device float*        cand_logits [[buffer(7)]],
    constant P7T0ShortlistParams& P [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint c = tgid.x * 8u + sg;
    if (m >= P.M || c >= 32u) return;

    const uint row = cand_ids[ulong(m) * 32ul + ulong(c)];
    if (row >= P.N) {
        if (lane == 0u) cand_logits[ulong(m) * 32ul + ulong(c)] = -INFINITY;
        return;
    }

    const device bfloat* xr = X + ulong(m) * ulong(P.K);
    const device uchar* smp = sm_u8 + ulong(row) * ulong(P.K);
    const device uchar* e4p = exp4_pk + ulong(row) * ulong(P.K >> 1);
    const uint eb = P.exp_base;

    float acc = 0.0f;
    for (uint k = lane * 16u; k < P.K; k += 512u) {
        const uint4 sm = *reinterpret_cast<const device uint4*>(smp + k);
        const uint2 ep = *reinterpret_cast<const device uint2*>(e4p + (k >> 1));
        const uint sa[4] = {sm.x, sm.y, sm.z, sm.w};
        const uint ea[2] = {ep.x, ep.y};
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const float4 w = p7_sz12_decode4(sa[g], (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu, eb);
            const uint2 xp = *reinterpret_cast<const device uint2*>(xr + k + uint(g * 4));
            const bfloat2 xv0 = as_type<bfloat2>(xp.x);
            const bfloat2 xv1 = as_type<bfloat2>(xp.y);
            acc = fma(float(xv0.x), w.x, fma(float(xv0.y), w.y, fma(float(xv1.x), w.z, fma(float(xv1.y), w.w, acc))));
        }
    }

    const uint es = row_esc_off[row];
    const uint ee = row_esc_off[row + 1u];
    for (uint e = es + lane; e < ee; e += 32u) {
        acc = fma(float(xr[esc_pos[e]]), float(esc_bf[e]), acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        cand_logits[ulong(m) * 32ul + ulong(c)] = acc;
    }
}

// Stage-2 argmax over K=32 + zero-overhead indirect fail-closed SZ12 dispatch builder!
// Grid: (ceil(M/8), 1, 1), tpg: (256, 1, 1).
kernel void p7_t0_cand32_argmax(
    const device uint*  cand_ids [[buffer(0)]],
    const device float* cand_logits [[buffer(1)]],
    const device uint*  margin_fail [[buffer(2)]],
    device uint*        out_tok [[buffer(3)]],
    device float*       out_max [[buffer(4)]],
    device float*       out_lse [[buffer(5)]],
    device uint*        fail_row_ids [[buffer(6)]],
    device uint*        fail_ind_args [[buffer(7)]], // [6] uint: [0..2]=scan_ind, [3..5]=red_ind
    constant P7T0ShortlistParams& P [[buffer(8)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint m = tgid_x * 8u + sg;
    if (m < P.M) {
        const float raw_v = cand_logits[ulong(m) * 32ul + ulong(lane)];
        const uint  id = cand_ids[ulong(m) * 32ul + ulong(lane)];
        const bool ok_v = (id < P.N) && !isnan(raw_v);
        const float v = ok_v ? raw_v : -INFINITY;
        const float gm = simd_max(v);
        const uint  gi = simd_min((ok_v && v == gm) ? id : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_tok[m] = gi;
            out_max[m] = gm;
            out_lse[m] = gm; // T=0 greedy path never uses LSE (kept finite/consistent with max)
        }
    }
    if (tgid_x == 0u && sg == 0u && lane == 0u) {
        uint n_fail = 0u;
        for (uint r = 0u; r < P.M; ++r) {
            if (margin_fail[r] != 0u) {
                fail_row_ids[n_fail++] = r;
            }
        }
        const uint n_blks_64 = (P.N + 63u) >> 6;
        fail_ind_args[0] = (n_fail > 0u) ? n_blks_64 : 0u;
        fail_ind_args[1] = n_fail;
        fail_ind_args[2] = 1u;
        fail_ind_args[3] = n_fail;
        fail_ind_args[4] = 1u;
        fail_ind_args[5] = 1u;
    }
}

// Fail-closed indirect exact full-vocab SZ12 block-max ONLY for rows with margin_fail[m] != 0!
// Indirect grid: (ceil(N/64), n_fail, 1), tpg: (256, 1, 1) -> 0 TGs when n_fail == 0!
kernel void p7_t0_margin_fail_sz12_block_max(
    const device bfloat* X [[buffer(0)]],
    const device uchar*  sm_u8 [[buffer(1)]],
    const device uchar*  exp4_pk [[buffer(2)]],
    const device uint*   row_esc_off [[buffer(3)]],
    const device ushort* esc_pos [[buffer(4)]],
    const device bfloat* esc_bf [[buffer(5)]],
    const device uint*   fail_row_ids [[buffer(6)]],
    device float*        blk_max_val [[buffer(7)]],
    device uint*         blk_max_idx [[buffer(8)]],
    constant P7T0ShortlistParams& P [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint fi = tgid.y;
    const uint m  = fail_row_ids[fi];
    const uint n0 = tgid.x * 64u;
    if (m >= P.M || n0 >= P.N) return;

    const device bfloat* xr = X + ulong(m) * ulong(P.K);
    const uint eb = P.exp_base;
    threadgroup float tg_ys[64];

    for (uint pair = 0u; pair < 4u; ++pair) {
        const uint r0 = n0 + sg * 8u + pair * 2u;
        const uint r1 = min(r0 + 1u, P.N - 1u);
        const device uchar* smp0 = sm_u8 + ulong(r0) * ulong(P.K);
        const device uchar* e4p0 = exp4_pk + ulong(r0) * ulong(P.K >> 1);
        const device uchar* smp1 = sm_u8 + ulong(r1) * ulong(P.K);
        const device uchar* e4p1 = exp4_pk + ulong(r1) * ulong(P.K >> 1);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint k = lane * 16u; k < P.K; k += 512u) {
            const uint4 sm0 = *reinterpret_cast<const device uint4*>(smp0 + k);
            const uint2 ep0 = *reinterpret_cast<const device uint2*>(e4p0 + (k >> 1));
            const uint4 sm1 = *reinterpret_cast<const device uint4*>(smp1 + k);
            const uint2 ep1 = *reinterpret_cast<const device uint2*>(e4p1 + (k >> 1));
            const uint s0a[4] = {sm0.x, sm0.y, sm0.z, sm0.w};
            const uint e0a[2] = {ep0.x, ep0.y};
            const uint s1a[4] = {sm1.x, sm1.y, sm1.z, sm1.w};
            const uint e1a[2] = {ep1.x, ep1.y};
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const float4 w0 = p7_sz12_decode4(s0a[g], (e0a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu, eb);
                const float4 w1 = p7_sz12_decode4(s1a[g], (e1a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu, eb);
                const uint2 xp = *reinterpret_cast<const device uint2*>(xr + k + uint(g * 4));
                const bfloat2 xv0 = as_type<bfloat2>(xp.x);
                const bfloat2 xv1 = as_type<bfloat2>(xp.y);
                const float4 fx = float4(float(xv0.x), float(xv0.y), float(xv1.x), float(xv1.y));
                acc0 = fma(fx.x, w0.x, fma(fx.y, w0.y, fma(fx.z, w0.z, fma(fx.w, w0.w, acc0))));
                acc1 = fma(fx.x, w1.x, fma(fx.y, w1.y, fma(fx.z, w1.z, fma(fx.w, w1.w, acc1))));
            }
        }
        for (uint e = row_esc_off[r0] + lane; e < row_esc_off[r0 + 1u]; e += 32u) {
            acc0 = fma(float(xr[esc_pos[e]]), float(esc_bf[e]), acc0);
        }
        if (r0 + 1u < P.N) {
            for (uint e = row_esc_off[r1] + lane; e < row_esc_off[r1 + 1u]; e += 32u) {
                acc1 = fma(float(xr[esc_pos[e]]), float(esc_bf[e]), acc1);
            }
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            tg_ys[sg * 8u + pair * 2u]      = (r0 < P.N) ? acc0 : -INFINITY;
            tg_ys[sg * 8u + pair * 2u + 1u] = (r0 + 1u < P.N) ? acc1 : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint id0 = n0 + lane;
        const uint id1 = n0 + lane + 32u;
        const float raw0 = (id0 < P.N) ? tg_ys[lane] : -INFINITY;
        const float raw1 = (id1 < P.N) ? tg_ys[lane + 32u] : -INFINITY;
        const bool ok0 = (id0 < P.N) && !isnan(raw0);
        const bool ok1 = (id1 < P.N) && !isnan(raw1);
        float bv = ok0 ? raw0 : -INFINITY;
        uint  bi = ok0 ? id0 : 0xFFFFFFFFu;
        if (ok1 && (bi == 0xFFFFFFFFu || raw1 > bv || (raw1 == bv && id1 < bi))) { bv = raw1; bi = id1; }
        const float gm = simd_max(bv);
        const uint  gi = simd_min((bi != 0xFFFFFFFFu && bv == gm) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            const uint n_blks_64 = (P.N + 63u) >> 6;
            const ulong o = ulong(fi) * ulong(n_blks_64) + ulong(tgid.x);
            blk_max_val[o] = gm;
            blk_max_idx[o] = gi;
        }
    }
}

// Indirect grid: (n_fail, 1, 1), tpg: (256, 1, 1) -> overwrites out_tok[m], out_max[m] with exact SZ12 argmax!
kernel void p7_t0_margin_fail_sz12_row_reduce(
    const device float* blk_max_val [[buffer(0)]],
    const device uint*  blk_max_idx [[buffer(1)]],
    const device uint*  fail_row_ids [[buffer(2)]],
    device uint*        out_tok [[buffer(3)]],
    device float*       out_max [[buffer(4)]],
    device float*       out_lse [[buffer(5)]],
    constant P7T0ShortlistParams& P [[buffer(6)]],
    uint fi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint m = fail_row_ids[fi];
    if (m >= P.M) return;
    const uint n_blks_64 = (P.N + 63u) >> 6;
    const ulong base = ulong(fi) * ulong(n_blks_64);

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < n_blks_64; i += 256u) {
        const float v = blk_max_val[base + i];
        const uint idx = blk_max_idx[base + i];
        if (!isnan(v) && (bi == 0xFFFFFFFFu || v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
    }
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (lane == 0u) { sg_v[sg_id] = bv; sg_i[sg_id] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(v, off);
            const uint  oi = simd_shuffle_xor(i, off);
            if (oi != 0xFFFFFFFFu && (i == 0xFFFFFFFFu || ov > v || (ov == v && oi < i))) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            out_tok[m] = i;
            out_max[m] = v;
            // Contract: T=0 greedy shortlist/fallback NEVER computes LSE; stores max_logit (v) strictly
            // as a consistent placeholder (exact LSE always uses encode_p7_lm_head_fused_argmax_lse_mtl4).
            out_lse[m] = v;
        }
    }
}

// ============================================================================
// 1D. UP6-P10: ESCAPE-FREE INT8 T>0 LM_HEAD
//     - MODE=1: Q8_0 (INT8 g32 FP16, 703,283,200 B, 8.50 b/wt) — PRIMARY
//     - MODE=2: INT8 g64 FP16        (682,598,400 B, 8.25 b/wt) — CO-CANDIDATE
//     - MODE=3: INT8-per-row FP32    (662,430,720 B, 8.00625 b/wt) — CO-BENCHMARK
//
//     TGMEM INVARIANT:
//       - GEMV (M=1..16): 0 B TGMem (scales loaded directly from device L1 into regs)
//       - NAX DRAM (M=17..256): 16,384 B TGMem EXACT (Ws0[64*64] + Ws1[64*64]).
//         ZERO threadgroup scale array! half/FP32 scales load directly from device
//         L1/SLC into thread registers.
// ============================================================================
template <int MODE>
inline float p7_int8_load_group_scale(
    const device uchar* scales_raw,
    ulong row,
    uint k_pos,
    uint K)
{
    if constexpr (MODE == 1) {
        const device half* sc_h = (const device half*)scales_raw;
        return float(sc_h[row * ulong(K >> 5) + ulong(k_pos >> 5)]);
    } else if constexpr (MODE == 2) {
        const device half* sc_h = (const device half*)scales_raw;
        return float(sc_h[row * ulong(K >> 6) + ulong(k_pos >> 6)]);
    } else {
        (void)scales_raw; (void)row; (void)k_pos; (void)K;
        return 1.0f;
    }
}

template <int MODE>
inline float p7_int8_load_row_scale(
    const device uchar* scales_raw,
    ulong row)
{
    if constexpr (MODE == 3) {
        const device float* sc_f = (const device float*)scales_raw;
        return sc_f[row];
    } else {
        (void)scales_raw; (void)row;
        return 1.0f;
    }
}

template <int BATCH, int MODE>
inline void p7_int8_gemv_fixed_impl(
    const device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* Y,
    constant P7HeadParams& P,
    uint lane,
    uint sg,
    uint tgid)
{
    const uint r0 = (tgid * 8u + sg) * 2u;
    if (r0 >= P.N) return;
    const uint r1 = min(r0 + 1u, P.N - 1u);

    const device char* qp0 = q_i8 + ulong(r0) * ulong(P.K);
    const device char* qp1 = q_i8 + ulong(r1) * ulong(P.K);

    float acc0[BATCH];
    float acc1[BATCH];
    #pragma clang loop unroll(full)
    for (int b = 0; b < BATCH; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    for (uint k = lane * 16u; k < P.K; k += 512u) {
        const uint4 q0 = *(const device uint4*)(qp0 + k);
        const uint4 q1 = *(const device uint4*)(qp1 + k);
        const uint qa0[4] = {q0.x, q0.y, q0.z, q0.w};
        const uint qa1[4] = {q1.x, q1.y, q1.z, q1.w};

        float w0[16], w1[16];
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const char4 c0 = as_type<char4>(qa0[g]);
            const char4 c1 = as_type<char4>(qa1[g]);
            w0[g * 4 + 0] = float(c0.x); w0[g * 4 + 1] = float(c0.y);
            w0[g * 4 + 2] = float(c0.z); w0[g * 4 + 3] = float(c0.w);
            w1[g * 4 + 0] = float(c1.x); w1[g * 4 + 1] = float(c1.y);
            w1[g * 4 + 2] = float(c1.z); w1[g * 4 + 3] = float(c1.w);
        }

        const float sc0 = p7_int8_load_group_scale<MODE>(scales_raw, ulong(r0), k, P.K);
        const float sc1 = p7_int8_load_group_scale<MODE>(scales_raw, ulong(r1), k, P.K);

        #pragma clang loop unroll(full)
        for (int b = 0; b < BATCH; ++b) {
            const device bfloat* xp = X + ulong(b) * ulong(P.K) + k;
            const uint4 x0 = *(const device uint4*)(xp);
            const uint4 x1 = *(const device uint4*)(xp + 8u);
            const uint xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float d0 = 0.0f;
            float d1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const bfloat2 xv = as_type<bfloat2>(xa[g]);
                const float fx0 = float(xv.x);
                const float fx1 = float(xv.y);
                d0 = fma(fx0, w0[g * 2],     d0);
                d0 = fma(fx1, w0[g * 2 + 1], d0);
                d1 = fma(fx0, w1[g * 2],     d1);
                d1 = fma(fx1, w1[g * 2 + 1], d1);
            }
            if constexpr (MODE == 3) {
                acc0[b] += d0;
                acc1[b] += d1;
            } else {
                acc0[b] = fma(d0, sc0, acc0[b]);
                acc1[b] = fma(d1, sc1, acc1[b]);
            }
        }
    }

    const float rs0 = p7_int8_load_row_scale<MODE>(scales_raw, ulong(r0));
    const float rs1 = p7_int8_load_row_scale<MODE>(scales_raw, ulong(r1));
    #pragma clang loop unroll(full)
    for (int b = 0; b < BATCH; ++b) {
        acc0[b] = simd_sum(acc0[b]);
        acc1[b] = simd_sum(acc1[b]);
        if (lane == 0u) {
            Y[ulong(b) * ulong(P.N) + r0] = (MODE == 3) ? (acc0[b] * rs0) : acc0[b];
            if (r0 + 1u < P.N) {
                Y[ulong(b) * ulong(P.N) + r1] = (MODE == 3) ? (acc1[b] * rs1) : acc1[b];
            }
        }
    }
}

template <int MODE>
inline void p7_int8_gemv_var_impl(
    const device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* Y,
    constant P7HeadParams& P,
    uint lane,
    uint sg,
    uint tgid)
{
    const uint r0 = (tgid * 8u + sg) * 2u;
    if (r0 >= P.N) return;
    const uint r1 = min(r0 + 1u, P.N - 1u);
    const uint B = min(P.B, 16u);

    const device char* qp0 = q_i8 + ulong(r0) * ulong(P.K);
    const device char* qp1 = q_i8 + ulong(r1) * ulong(P.K);

    float acc0[16];
    float acc1[16];
    for (uint b = 0u; b < B; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (uint k = lane * 16u; k < P.K; k += 512u) {
        const uint4 q0 = *(const device uint4*)(qp0 + k);
        const uint4 q1 = *(const device uint4*)(qp1 + k);
        const uint qa0[4] = {q0.x, q0.y, q0.z, q0.w};
        const uint qa1[4] = {q1.x, q1.y, q1.z, q1.w};

        float w0[16], w1[16];
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const char4 c0 = as_type<char4>(qa0[g]);
            const char4 c1 = as_type<char4>(qa1[g]);
            w0[g * 4 + 0] = float(c0.x); w0[g * 4 + 1] = float(c0.y);
            w0[g * 4 + 2] = float(c0.z); w0[g * 4 + 3] = float(c0.w);
            w1[g * 4 + 0] = float(c1.x); w1[g * 4 + 1] = float(c1.y);
            w1[g * 4 + 2] = float(c1.z); w1[g * 4 + 3] = float(c1.w);
        }

        const float sc0 = p7_int8_load_group_scale<MODE>(scales_raw, ulong(r0), k, P.K);
        const float sc1 = p7_int8_load_group_scale<MODE>(scales_raw, ulong(r1), k, P.K);

        for (uint b = 0u; b < B; ++b) {
            const device bfloat* xp = X + ulong(b) * ulong(P.K) + k;
            const uint4 x0 = *(const device uint4*)(xp);
            const uint4 x1 = *(const device uint4*)(xp + 8u);
            const uint xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float d0 = 0.0f;
            float d1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const bfloat2 xv = as_type<bfloat2>(xa[g]);
                const float fx0 = float(xv.x);
                const float fx1 = float(xv.y);
                d0 = fma(fx0, w0[g * 2],     d0);
                d0 = fma(fx1, w0[g * 2 + 1], d0);
                d1 = fma(fx0, w1[g * 2],     d1);
                d1 = fma(fx1, w1[g * 2 + 1], d1);
            }
            if constexpr (MODE == 3) {
                acc0[b] += d0;
                acc1[b] += d1;
            } else {
                acc0[b] = fma(d0, sc0, acc0[b]);
                acc1[b] = fma(d1, sc1, acc1[b]);
            }
        }
    }

    const float rs0 = p7_int8_load_row_scale<MODE>(scales_raw, ulong(r0));
    const float rs1 = p7_int8_load_row_scale<MODE>(scales_raw, ulong(r1));
    for (uint b = 0u; b < B; ++b) {
        acc0[b] = simd_sum(acc0[b]);
        acc1[b] = simd_sum(acc1[b]);
        if (lane == 0u) {
            Y[ulong(b) * ulong(P.N) + r0] = (MODE == 3) ? (acc0[b] * rs0) : acc0[b];
            if (r0 + 1u < P.N) {
                Y[ulong(b) * ulong(P.N) + r1] = (MODE == 3) ? (acc1[b] * rs1) : acc1[b];
            }
        }
    }
}

// Escape-free INT8 tile decoder (BN=64, BK=64) loading scales straight from device L1 into registers.
// ZERO threadgroup scale array! Caller TGMem stays strictly 16,384 B exact on DRAM kernels.
template <int MODE, int NSG>
static inline void p7_decode_int8_tile(
    const device char* q_i8,
    const device uchar* scales_raw,
    threadgroup bfloat* dst_base,
    int n0,
    int k_off,
    uint K,
    uint tid)
{
    constexpr uint BK = 64u;
    if constexpr (NSG == 8) {
        const uint r_loc = tid >> 2;        // 0..63
        const uint q_k   = tid & 3u;        // 0..3
        const ulong ng   = ulong(n0 + int(r_loc));
        const uint k_pos = uint(k_off) + q_k * 16u;
        const uint4 qp   = *(const device uint4*)(q_i8 + ng * ulong(K) + k_pos);
        const uint qa[4] = {qp.x, qp.y, qp.z, qp.w};
        const float sc   = p7_int8_load_group_scale<MODE>(scales_raw, ng, k_pos, K);
        threadgroup bfloat* dst = dst_base + r_loc * BK + q_k * 16u;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const char4 c = as_type<char4>(qa[g]);
            uint b0, b1, b2, b3;
            if constexpr (MODE == 3) {
                b0 = uint(as_type<ushort>(bfloat(float(c.x))));
                b1 = uint(as_type<ushort>(bfloat(float(c.y))));
                b2 = uint(as_type<ushort>(bfloat(float(c.z))));
                b3 = uint(as_type<ushort>(bfloat(float(c.w))));
            } else {
                b0 = uint(as_type<ushort>(bfloat(float(c.x) * sc)));
                b1 = uint(as_type<ushort>(bfloat(float(c.y) * sc)));
                b2 = uint(as_type<ushort>(bfloat(float(c.z) * sc)));
                b3 = uint(as_type<ushort>(bfloat(float(c.w) * sc)));
            }
            *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    } else {
        const uint r_loc = tid >> 1;        // 0..63
        const uint h_k   = tid & 1u;        // 0..1
        const ulong ng   = ulong(n0 + int(r_loc));
        const uint k_pos = uint(k_off) + h_k * 32u;
        const uint4 q0   = *(const device uint4*)(q_i8 + ng * ulong(K) + k_pos);
        const uint4 q1   = *(const device uint4*)(q_i8 + ng * ulong(K) + k_pos + 16u);
        const uint qa[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const float sc   = p7_int8_load_group_scale<MODE>(scales_raw, ng, k_pos, K);
        threadgroup bfloat* dst = dst_base + r_loc * BK + h_k * 32u;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 8; ++g) {
            const char4 c = as_type<char4>(qa[g]);
            uint b0, b1, b2, b3;
            if constexpr (MODE == 3) {
                b0 = uint(as_type<ushort>(bfloat(float(c.x))));
                b1 = uint(as_type<ushort>(bfloat(float(c.y))));
                b2 = uint(as_type<ushort>(bfloat(float(c.z))));
                b3 = uint(as_type<ushort>(bfloat(float(c.w))));
            } else {
                b0 = uint(as_type<ushort>(bfloat(float(c.x) * sc)));
                b1 = uint(as_type<ushort>(bfloat(float(c.y) * sc)));
                b2 = uint(as_type<ushort>(bfloat(float(c.z) * sc)));
                b3 = uint(as_type<ushort>(bfloat(float(c.w) * sc)));
            }
            *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    }
}

template <int MODE, typename CoopTensor>
static inline void p7_int8_apply_row_scales_inplace(
    thread CoopTensor& cT,
    const device uchar* scales_raw,
    int n0,
    uint N)
{
    if constexpr (MODE == 3) {
        const device float* sc_f = (const device float*)scales_raw;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            const uint n_loc = uint(cT.get_multidimensional_index(i)[0]);
            const ulong ng = min(ulong(n0) + ulong(n_loc), ulong(N - 1u));
            cT[i] *= sc_f[ng];
        }
    } else {
        (void)cT; (void)scales_raw; (void)n0; (void)N;
    }
}

template <int MODE, int BM, int NSG>
inline void p7_int8_nax_dram_impl(
    device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* Y,
    constant P7HeadParams& P,
    threadgroup bfloat* Ws0,
    threadgroup bfloat* Ws1,
    uint2 tgid,
    uint tid)
{
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tC  = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), int(P.B_pad)));

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;

    auto sA0 = tA.slice<BK, BM>(0, m0);
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, Ws0, n0, 0, P.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < int(P.K); k += BK) {
        const int kn = k + BK;
        if (kn < int(P.K)) {
            p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, (buf == 0) ? Ws1 : Ws0, n0, kn, P.K, tid);
        }
        auto sA = tA.slice<BK, BM>(k, m0);
        if (buf == 0) op.run(sA, tB0, cT);
        else          op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    p7_int8_apply_row_scales_inplace<MODE>(cT, scales_raw, n0, P.N);
    auto sC = tC.slice<BN, BM>(n0, m0);
    cT.store(sC);
}

template <int MODE>
inline void p7_int8_bm128_64_asym_8sg_dram_impl(
    device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* Y,
    constant P7HeadParams& P,
    threadgroup bfloat* Ws0,
    threadgroup bfloat* Ws1,
    uint tgid_x,
    uint tid)
{
    constexpr int BN = 64, BK = 64, NSG = 8;
    constexpr auto desc128 = matmul2d_descriptor(
        128, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc64 = matmul2d_descriptor(
        64, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc128, execution_simdgroups<NSG>> op128;
    matmul2d<desc64,  execution_simdgroups<NSG>> op64;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tC  = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), int(P.B_pad)));

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;

    auto sA0 = tA.slice<BK, 128>(0, 0);
    auto sA1 = tA.slice<BK, 64>(0, 128);
    auto c0 = op128.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op64.template  get_destination_cooperative_tensor<decltype(sA1), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;

    p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, Ws0, n0, 0, P.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, 128>(k_cur, 0);
        auto a1 = tA.slice<BK, 64>(k_cur, 128);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, Ws1, n0, k_nxt, P.K, tid);
            op128.run(a0, tB0, c0);
            op64.run(a1, tB0, c1);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, Ws0, n0, k_nxt, P.K, tid);
            op128.run(a0, tB1, c0);
            op64.run(a1, tB1, c1);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    p7_int8_apply_row_scales_inplace<MODE>(c0, scales_raw, n0, P.N);
    p7_int8_apply_row_scales_inplace<MODE>(c1, scales_raw, n0, P.N);
    auto sC0 = tC.slice<BN, 128>(n0, 0);
    auto sC1 = tC.slice<BN, 64>(n0, 128);
    c0.store(sC0);
    c1.store(sC1);
}

template <int MODE>
inline void p7_int8_bm128_8sg_2iter_dram_impl(
    device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* Y,
    constant P7HeadParams& P,
    threadgroup bfloat* Ws0,
    threadgroup bfloat* Ws1,
    uint tgid_x,
    uint tid)
{
    constexpr int BM = 128, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tC  = tensor<device float, dextents<int, 2>, tensor_inline>(Y, dextents<int, 2>(int(P.N), int(P.B_pad)));

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, Ws0, n0, 0, P.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, BM>(k_cur, 0);
        auto a1 = tA.slice<BK, BM>(k_cur, 128);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, Ws1, n0, k_nxt, P.K, tid);
            op.run(a0, tB0, c0);
            op.run(a1, tB0, c1);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, Ws0, n0, k_nxt, P.K, tid);
            op.run(a0, tB1, c0);
            op.run(a1, tB1, c1);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    p7_int8_apply_row_scales_inplace<MODE>(c0, scales_raw, n0, P.N);
    p7_int8_apply_row_scales_inplace<MODE>(c1, scales_raw, n0, P.N);
    auto sC0 = tC.slice<BN, BM>(n0, 0);
    auto sC1 = tC.slice<BN, BM>(n0, 128);
    c0.store(sC0);
    c1.store(sC1);
}

template <int MODE, int MTILES>
inline void p7_int8_bm64_8sg_fused_impl(
    device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    constant P7HeadParams& P,
    threadgroup P7TgMem16K& smem,
    uint tgid_x,
    uint tid)
{
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.Ys, extents<int, BN, BM>());

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c3 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        c0[i] = 0.0f;
        if constexpr (MTILES > 1) c1[i] = 0.0f;
        if constexpr (MTILES > 2) c2[i] = 0.0f;
        if constexpr (MTILES > 3) c3[i] = 0.0f;
    }

    p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, 0, P.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws1, n0, k_nxt, P.K, tid);
            auto a0 = tA.slice<BK, BM>(k_cur, 0); op.run(a0, tB0, c0);
            if constexpr (MTILES > 1) { auto a1 = tA.slice<BK, BM>(k_cur, 64);  op.run(a1, tB0, c1); }
            if constexpr (MTILES > 2) { auto a2 = tA.slice<BK, BM>(k_cur, 128); op.run(a2, tB0, c2); }
            if constexpr (MTILES > 3) { auto a3 = tA.slice<BK, BM>(k_cur, 192); op.run(a3, tB0, c3); }
        } else {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, k_nxt, P.K, tid);
            auto a0 = tA.slice<BK, BM>(k_cur, 0); op.run(a0, tB1, c0);
            if constexpr (MTILES > 1) { auto a1 = tA.slice<BK, BM>(k_cur, 64);  op.run(a1, tB1, c1); }
            if constexpr (MTILES > 2) { auto a2 = tA.slice<BK, BM>(k_cur, 128); op.run(a2, tB1, c2); }
            if constexpr (MTILES > 3) { auto a3 = tA.slice<BK, BM>(k_cur, 192); op.run(a3, tB1, c3); }
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    p7_int8_apply_row_scales_inplace<MODE>(c0, scales_raw, n0, P.N);
    if constexpr (MTILES > 1) p7_int8_apply_row_scales_inplace<MODE>(c1, scales_raw, n0, P.N);
    if constexpr (MTILES > 2) p7_int8_apply_row_scales_inplace<MODE>(c2, scales_raw, n0, P.N);
    if constexpr (MTILES > 3) p7_int8_apply_row_scales_inplace<MODE>(c3, scales_raw, n0, P.N);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    c0.store(tCs); p7_reduce_64x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 0, n0, tgid_x, tid, P);
    if constexpr (MTILES > 1) { c1.store(tCs); p7_reduce_64x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 64, n0, tgid_x, tid, P); }
    if constexpr (MTILES > 2) { c2.store(tCs); p7_reduce_64x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 128, n0, tgid_x, tid, P); }
    if constexpr (MTILES > 3) { c3.store(tCs); p7_reduce_64x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 192, n0, tgid_x, tid, P); }
}

template <int MODE>
inline void p7_int8_bm128_8sg_1iter_fused_impl(
    device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    constant P7HeadParams& P,
    threadgroup P7TgMem32K& smem,
    uint tgid_x,
    uint tid)
{
    constexpr int BM = 128, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.Ys, extents<int, BN, BM>());

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;

    p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, 0, P.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, BM>(k_cur, 0);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws1, n0, k_nxt, P.K, tid);
            op.run(a0, tB0, c0);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, k_nxt, P.K, tid);
            op.run(a0, tB1, c0);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    p7_int8_apply_row_scales_inplace<MODE>(c0, scales_raw, n0, P.N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c0.store(tCs);
    p7_reduce_128x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 0, n0, tgid_x, tid, P);
}

template <int MODE>
inline void p7_int8_bm128_64_asym_8sg_fused_impl(
    device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    constant P7HeadParams& P,
    threadgroup P7TgMem32K& smem,
    uint tgid_x,
    uint tid)
{
    constexpr int BN = 64, BK = 64, NSG = 8;
    constexpr auto desc128 = matmul2d_descriptor(
        128, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc64 = matmul2d_descriptor(
        64, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc128, execution_simdgroups<NSG>> op128;
    matmul2d<desc64,  execution_simdgroups<NSG>> op64;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tCs128 = tensor<threadgroup float, extents<int, BN, 128>, tensor_inline>(smem.Ys, extents<int, BN, 128>());
    auto tCs64  = tensor<threadgroup float, extents<int, BN, 64>,  tensor_inline>(smem.Ys, extents<int, BN, 64>());

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;

    auto sA0 = tA.slice<BK, 128>(0, 0);
    auto sA1 = tA.slice<BK, 64>(0, 128);
    auto c0 = op128.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op64.template  get_destination_cooperative_tensor<decltype(sA1), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c1.get_capacity(); ++i) c1[i] = 0.0f;

    p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, 0, P.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, 128>(k_cur, 0);
        auto a1 = tA.slice<BK, 64>(k_cur, 128);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws1, n0, k_nxt, P.K, tid);
            op128.run(a0, tB0, c0);
            op64.run(a1, tB0, c1);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, k_nxt, P.K, tid);
            op128.run(a0, tB1, c0);
            op64.run(a1, tB1, c1);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    p7_int8_apply_row_scales_inplace<MODE>(c0, scales_raw, n0, P.N);
    p7_int8_apply_row_scales_inplace<MODE>(c1, scales_raw, n0, P.N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c0.store(tCs128);
    p7_reduce_128x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 0, n0, tgid_x, tid, P);
    c1.store(tCs64);
    p7_reduce_64x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 128, n0, tgid_x, tid, P);
}

template <int MODE>
inline void p7_int8_bm128_8sg_2iter_fused_impl(
    device bfloat* X,
    const device char* q_i8,
    const device uchar* scales_raw,
    device float* out_max_val,
    device uint*  out_max_idx,
    device float* out_sum_exp,
    constant P7HeadParams& P,
    threadgroup P7TgMem32K& smem,
    uint tgid_x,
    uint tid)
{
    constexpr int BM = 128, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.Ys, extents<int, BN, BM>());

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;

    auto sA0 = tA.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }

    p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, 0, P.K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_ktiles; ++kt) {
        const int k_cur = int(kt << 6);
        const int k_nxt = int((kt + 1u) << 6);
        auto a0 = tA.slice<BK, BM>(k_cur, 0);
        auto a1 = tA.slice<BK, BM>(k_cur, 128);
        if ((kt & 1u) == 0u) {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws1, n0, k_nxt, P.K, tid);
            op.run(a0, tB0, c0);
            op.run(a1, tB0, c1);
        } else {
            if (kt + 1u < n_ktiles) p7_decode_int8_tile<MODE, NSG>(q_i8, scales_raw, smem.w.Ws0, n0, k_nxt, P.K, tid);
            op.run(a0, tB1, c0);
            op.run(a1, tB1, c1);
        }
        if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    p7_int8_apply_row_scales_inplace<MODE>(c0, scales_raw, n0, P.N);
    p7_int8_apply_row_scales_inplace<MODE>(c1, scales_raw, n0, P.N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    c0.store(tCs);
    p7_reduce_128x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 0, n0, tgid_x, tid, P);
    c1.store(tCs);
    p7_reduce_128x64_8sg_argmax_lse(smem.Ys, out_max_val, out_max_idx, out_sum_exp, 128, n0, tgid_x, tid, P);
}

#define P7_DEF_INT8_MODE_KERNELS(SUFFIX, MVAL) \
kernel void p7_head_##SUFFIX##_gemv_b1(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<1, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_b2(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<2, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_b3(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<3, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_b4(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<4, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_b5(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<5, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_b6(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<6, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_b8(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<8, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_b16(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_fixed_impl<16, MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_gemv_var(const device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) { p7_int8_gemv_var_impl<MVAL>(X, Q, S, Y, P, lane, sg, tgid); } \
kernel void p7_head_##SUFFIX##_nax_32x64_dram(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64]; p7_int8_nax_dram_impl<MVAL, 32, 4>(X, Q, S, Y, P, Ws0, Ws1, tgid, tid); } \
kernel void p7_head_##SUFFIX##_nax_64x64_dram(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64]; p7_int8_nax_dram_impl<MVAL, 64, 8>(X, Q, S, Y, P, Ws0, Ws1, tgid, tid); } \
kernel void p7_head_##SUFFIX##_nax_128x64_dram(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64]; p7_int8_nax_dram_impl<MVAL, 128, 8>(X, Q, S, Y, P, Ws0, Ws1, tgid, tid); } \
kernel void p7_head_##SUFFIX##_bm128_64_asym_8sg_dram(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64]; p7_int8_bm128_64_asym_8sg_dram_impl<MVAL>(X, Q, S, Y, P, Ws0, Ws1, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm128_8sg_2iter_dram(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* Y [[buffer(3)]], constant P7HeadParams& P [[buffer(4)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup bfloat Ws0[64 * 64], Ws1[64 * 64]; p7_int8_bm128_8sg_2iter_dram_impl<MVAL>(X, Q, S, Y, P, Ws0, Ws1, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm64_8sg_mt1_fused(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* out_max_val [[buffer(3)]], device uint* out_max_idx [[buffer(4)]], device float* out_sum_exp [[buffer(5)]], constant P7HeadParams& P [[buffer(6)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup P7TgMem16K smem; p7_int8_bm64_8sg_fused_impl<MVAL, 1>(X, Q, S, out_max_val, out_max_idx, out_sum_exp, P, smem, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm64_8sg_mt2_fused(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* out_max_val [[buffer(3)]], device uint* out_max_idx [[buffer(4)]], device float* out_sum_exp [[buffer(5)]], constant P7HeadParams& P [[buffer(6)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup P7TgMem16K smem; p7_int8_bm64_8sg_fused_impl<MVAL, 2>(X, Q, S, out_max_val, out_max_idx, out_sum_exp, P, smem, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm64_8sg_mt3_fused(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* out_max_val [[buffer(3)]], device uint* out_max_idx [[buffer(4)]], device float* out_sum_exp [[buffer(5)]], constant P7HeadParams& P [[buffer(6)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup P7TgMem16K smem; p7_int8_bm64_8sg_fused_impl<MVAL, 3>(X, Q, S, out_max_val, out_max_idx, out_sum_exp, P, smem, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm64_8sg_mt4_fused(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* out_max_val [[buffer(3)]], device uint* out_max_idx [[buffer(4)]], device float* out_sum_exp [[buffer(5)]], constant P7HeadParams& P [[buffer(6)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup P7TgMem16K smem; p7_int8_bm64_8sg_fused_impl<MVAL, 4>(X, Q, S, out_max_val, out_max_idx, out_sum_exp, P, smem, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm128_8sg_1iter_fused(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* out_max_val [[buffer(3)]], device uint* out_max_idx [[buffer(4)]], device float* out_sum_exp [[buffer(5)]], constant P7HeadParams& P [[buffer(6)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup P7TgMem16K smem; p7_int8_bm64_8sg_fused_impl<MVAL, 2>(X, Q, S, out_max_val, out_max_idx, out_sum_exp, P, smem, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm128_64_asym_8sg_fused(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* out_max_val [[buffer(3)]], device uint* out_max_idx [[buffer(4)]], device float* out_sum_exp [[buffer(5)]], constant P7HeadParams& P [[buffer(6)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup P7TgMem16K smem; p7_int8_bm64_8sg_fused_impl<MVAL, 3>(X, Q, S, out_max_val, out_max_idx, out_sum_exp, P, smem, tgid_x, tid); } \
kernel void p7_head_##SUFFIX##_bm128_8sg_2iter_fused(device bfloat* X [[buffer(0)]], const device char* Q [[buffer(1)]], const device uchar* S [[buffer(2)]], device float* out_max_val [[buffer(3)]], device uint* out_max_idx [[buffer(4)]], device float* out_sum_exp [[buffer(5)]], constant P7HeadParams& P [[buffer(6)]], uint tgid_x [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { threadgroup P7TgMem16K smem; p7_int8_bm64_8sg_fused_impl<MVAL, 4>(X, Q, S, out_max_val, out_max_idx, out_sum_exp, P, smem, tgid_x, tid); }

P7_DEF_INT8_MODE_KERNELS(q80, 1)
P7_DEF_INT8_MODE_KERNELS(int8_g64, 2)
P7_DEF_INT8_MODE_KERNELS(int8_row, 3)

// ============================================================================
// 2. SPLITZIP-12B RANDOM-ROW EMBED.WEIGHT GATHER (0.926 GiB, 0 BIT MISMATCHES)
//    1 TG of 256 threads per token row; zero mem_device barrier via disjoint c==15 skip!
// ============================================================================
kernel void p7_embed_gather_sz12(
    const device int* token_ids [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* row_esc_off [[buffer(3)]],
    const device ushort* esc_pos [[buffer(4)]],
    const device bfloat* esc_bf [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant P7EmbedParams& P [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    if (tgid >= P.M) return;
    const int raw = token_ids[tgid];
    const uint row = (raw >= 0 && uint(raw) < P.N) ? uint(raw) : 0u;
    const uint exp_base = P.exp_base;

    const device uchar* sm_row = sm_u8 + ulong(row) * ulong(P.K);
    const device uchar* ep_row = exp4_pk + ulong(row) * ulong(P.K >> 1);
    device bfloat* dst = out + ulong(tgid) * ulong(P.K);

    if (P.K == kDim) {
        // Optimal coalesced 16+4 pass for K=5120 (0.0068ms B=1, 1.233x faster than raw at M=4096)
        {
            const uint k = tid * 16u;
            const uint4 sm = *(const device uint4*)(sm_row + k);
            const uint2 ep = *(const device uint2*)(ep_row + (k >> 1));
            uint sa[4] = {sm.x, sm.y, sm.z, sm.w};
            uint ea[2] = {ep.x, ep.y};
            #pragma clang loop unroll(full)
            for (int half_i = 0; half_i < 2; ++half_i) {
                const uint e8 = ea[half_i];
                uint esc_m = (e8 & (e8 >> 1));
                esc_m = (esc_m & (esc_m >> 2)) & 0x11111111u;
                if (esc_m == 0u) {
                    ushort bf[8];
                    #pragma clang loop unroll(full)
                    for (int g = 0; g < 2; ++g) {
                        const uint sm4 = sa[half_i * 2 + g];
                        const uint e4  = (e8 >> (g * 16)) & 0xFFFFu;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            const uint cd = (e4 >> (j * 4)) & 0xFu;
                            const uint s  = (sm4 >> (j * 8)) & 0xFFu;
                            bf[g * 4 + j] = ushort(((s & 0x80u) << 8) | ((exp_base + cd) << 7) | (s & 0x7Fu));
                        }
                    }
                    *(device uint4*)(dst + k + half_i * 8u) = uint4(
                        uint(bf[0]) | (uint(bf[1]) << 16),
                        uint(bf[2]) | (uint(bf[3]) << 16),
                        uint(bf[4]) | (uint(bf[5]) << 16),
                        uint(bf[6]) | (uint(bf[7]) << 16));
                } else {
                    #pragma clang loop unroll(full)
                    for (int g = 0; g < 2; ++g) {
                        const uint sm4 = sa[half_i * 2 + g];
                        const uint e4  = (e8 >> (g * 16)) & 0xFFFFu;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            const uint cd = (e4 >> (j * 4)) & 0xFu;
                            if (cd != 15u) {
                                const uint s = (sm4 >> (j * 8)) & 0xFFu;
                                dst[k + half_i * 8u + g * 4u + j] =
                                    as_type<bfloat>(ushort(((s & 0x80u) << 8) | ((exp_base + cd) << 7) | (s & 0x7Fu)));
                            }
                        }
                    }
                }
            }
        }
        {
            const uint k = 4096u + tid * 4u;
            const uint sm4 = *(const device uint*)(sm_row + k);
            const uint e4  = uint(*(const device ushort*)(ep_row + (k >> 1)));
            uint esc_m = (e4 & (e4 >> 1));
            esc_m = (esc_m & (esc_m >> 2)) & 0x1111u;
            if (esc_m == 0u) {
                ushort bf[4];
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint cd = (e4 >> (j * 4)) & 0xFu;
                    const uint s  = (sm4 >> (j * 8)) & 0xFFu;
                    bf[j] = ushort(((s & 0x80u) << 8) | ((exp_base + cd) << 7) | (s & 0x7Fu));
                }
                *(device uint2*)(dst + k) = uint2(
                    uint(bf[0]) | (uint(bf[1]) << 16),
                    uint(bf[2]) | (uint(bf[3]) << 16));
            } else {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    const uint cd = (e4 >> (j * 4)) & 0xFu;
                    if (cd != 15u) {
                        const uint s = (sm4 >> (j * 8)) & 0xFFu;
                        dst[k + j] = as_type<bfloat>(ushort(((s & 0x80u) << 8) | ((exp_base + cd) << 7) | (s & 0x7Fu)));
                    }
                }
            }
        }
    } else {
        // General K (K % 4 == 0)
        for (uint k = tid * 4u; k < P.K; k += 1024u) {
            const uint sm4 = *(const device uint*)(sm_row + k);
            const uint e4  = uint(*(const device ushort*)(ep_row + (k >> 1)));
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint cd = (e4 >> (j * 4)) & 0xFu;
                if (cd != 15u) {
                    const uint s = (sm4 >> (j * 8)) & 0xFFu;
                    dst[k + j] = as_type<bfloat>(ushort(((s & 0x80u) << 8) | ((exp_base + cd) << 7) | (s & 0x7Fu)));
                }
            }
        }
    }

    // Disjoint parallel escape overwrite (zero mem_device barrier!)
    const uint es = row_esc_off[row];
    const uint ee = row_esc_off[row + 1u];
    for (uint e = es + tid; e < ee; e += 256u) {
        dst[uint(esc_pos[e])] = esc_bf[e];
    }
}

// ============================================================================
// 3. GPU NgramHash (100% BIT-EXACT TO engram.py:NgramHash.__call__)
//    - 517 KiB token_map (uint32[vocab_size])
//    - OOB / negative token clamp
//    - image_mask != 0 -> -1 sentinel -> blocks lookback to pad_id
//    - Layer-0 Slot 6 engram_hist[256][3] (int64) read & update
// ============================================================================
static inline long p7_map_token(
    int raw_tok,
    uchar is_img,
    const device uint* token_map,
    uint vocab_size,
    uint pad_id)
{
    if (is_img != 0u) return -1l;
    if (raw_tok < 0 || uint(raw_tok) >= vocab_size) return long(pad_id);
    return long(token_map[uint(raw_tok)]);
}

// Exact signed int64 floor-modulo matching Python/NumPy `np.int64(val) % np.int64(prime)`
// even when bit 63 of `val` is set (negative signed int64). Guards prime_u == 0 or >= 2^63.
static inline ulong p7_signed_floor_mod(long val, ulong prime_u) {
    if (prime_u == 0ul || (prime_u >> 63) != 0ul) return 0ul;
    const long p = long(prime_u);
    long rem = val % p;
    if (rem < 0l) rem += p;
    return ulong(rem);
}

// Decode GPU NgramHash: 1 thread per (b, h) across B * 24; updates Layer-0 Slot 6 engram_hist when update_history==1.
// To avoid intra-slot read-after-write races across the 24 heads of slot b, launch 1 TG of 24 (or 32) threads per b!
kernel void p7_engram_ngram_hash_decode(
    const device int* input_ids [[buffer(0)]],      // [B]
    const device ushort* active_slots [[buffer(1)]],// [B] -> StatePool slot [0..255]
    device long* engram_hist [[buffer(2)]],         // [256, 3] Layer-0 Slot 6 (int64)
    const device uchar* image_mask [[buffer(3)]],   // [B] (unused when has_image_mask==0)
    const device uint* token_map [[buffer(4)]],     // [vocab_size] 517 KiB canonical map
    const device long* mults [[buffer(5)]],         // [4] RNG odd multipliers for this table
    const device ulong* primes [[buffer(6)]],       // [24] head primes
    const device ulong* offsets [[buffer(7)]],      // [24] head base offsets
    device uint* out_row_ids [[buffer(8)]],         // [B * 24]
    constant P7EngramHashParams& P [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],       // 0..31 (lanes 0..23 active)
    uint tgid [[threadgroup_position_in_grid]])     // b in [0..B)
{
    if (tgid >= P.B_or_M || P.table_rows == 0u) return;
    const uint b = tgid;
    const uint slot = uint(active_slots[b]);
    const uint mb = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
    if (slot >= mb) return;
    const uchar is_img = (P.has_image_mask != 0u) ? image_mask[b] : uchar(0u);
    const long t0 = p7_map_token(input_ids[b], is_img, token_map, P.vocab_size, P.pad_id);
    const long h0 = engram_hist[ulong(slot) * 3ul + 0ul]; // oldest (shift=3)
    const long h1 = engram_hist[ulong(slot) * 3ul + 1ul]; // middle (shift=2)
    const long h2 = engram_hist[ulong(slot) * 3ul + 2ul]; // most recent (shift=1)

    if (tid < kEngramTotalHeads) {
        const long pad = long(P.pad_id);
        bool blk = (t0 == -1l);
        const long lb0 = blk ? pad : t0;
        blk = blk || (h2 == -1l);
        const long lb1 = blk ? pad : h2;
        blk = blk || (h1 == -1l);
        const long lb2 = blk ? pad : h1;
        blk = blk || (h0 == -1l);
        const long lb3 = blk ? pad : h0;

        const long p0 = long(ulong(lb0) * ulong(mults[0]));
        const long p1 = long(ulong(lb1) * ulong(mults[1]));
        const long p2 = long(ulong(lb2) * ulong(mults[2]));
        const long p3 = long(ulong(lb3) * ulong(mults[3]));

        const uint ngram = tid >> 3; // 0: 2-gram, 1: 3-gram, 2: 4-gram
        long rolling = p0 ^ p1;
        if (ngram >= 1u) rolling ^= p2;
        if (ngram >= 2u) rolling ^= p3;

        const ulong idx = p7_signed_floor_mod(rolling, primes[tid]) + offsets[tid];
        out_row_ids[ulong(b) * ulong(kEngramTotalHeads) + ulong(tid)] =
            uint(min(idx, ulong(P.table_rows - 1u)));
    }

    // Barrier within TG (all 24 lanes have read h0/h1/h2) before updating Slot 6 engram_hist!
    simdgroup_barrier(mem_flags::mem_device);
    if (tid == 0u && P.update_history != 0u) {
        engram_hist[ulong(slot) * 3ul + 0ul] = h1;
        engram_hist[ulong(slot) * 3ul + 1ul] = h2;
        engram_hist[ulong(slot) * 3ul + 2ul] = t0;
    }
}

// Multi-Seq Prefill GPU NgramHash (boundary-isolated via MultiSeqMeta, zero cross-seq bleed!):
// Launch 1 TG of 32 threads per token m in [0..total_tokens).
// Note: updates engram_hist on a separate commit kernel or final token after all tokens read old history.
kernel void p7_engram_ngram_hash_prefill(
    const device int* input_ids [[buffer(0)]],      // [M]
    const device MultiSeqMeta* meta [[buffer(1)]],  // Boundary-isolated multi-seq metadata
    const device long* engram_hist [[buffer(2)]],   // [256, 3] read-only during hash
    const device uchar* image_mask [[buffer(3)]],   // [M] (unused when has_image_mask==0)
    const device uint* token_map [[buffer(4)]],     // [vocab_size]
    const device long* mults [[buffer(5)]],         // [4]
    const device ulong* primes [[buffer(6)]],       // [24]
    const device ulong* offsets [[buffer(7)]],      // [24]
    device uint* out_row_ids [[buffer(8)]],         // [M * 24]
    constant P7EngramHashParams& P [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    if (tgid >= P.B_or_M || tid >= kEngramTotalHeads || P.table_rows == 0u) return;
    const uint m = tgid;
    if (m >= kMaxPrefillChunk) return;
    const uint s = uint(meta->seq_id[m]);
    if (s >= kMaxBatch) return;
    const uint local_t = uint(meta->tok_in_seq[m]);
    const uint slot = uint(meta->slot_id[s]);
    const uint mb = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
    if (slot >= mb) return;
    const uint seq_off = meta->seq_offset[s];

    auto get_shifted = [&](uint shift) -> long {
        if (local_t >= shift) {
            const uint pos = seq_off + (local_t - shift);
            const uchar is_img = (P.has_image_mask != 0u) ? image_mask[pos] : uchar(0u);
            return p7_map_token(input_ids[pos], is_img, token_map, P.vocab_size, P.pad_id);
        } else {
            // shift > local_t: pull from pre-chunk engram_hist[slot][3 - (shift - local_t)]
            // UP3-P4 (B21b): Guard against dirty slot history when seq_start_pos < (shift - local_t).
            const int32_t seq_sp = meta->seq_start_pos[s];
            const uint need_hist = shift - local_t;
            if (seq_sp < 0 || uint(seq_sp) < need_hist) {
                return -1l;
            }
            const uint h_idx = 3u - need_hist;
            return engram_hist[ulong(slot) * 3ul + ulong(h_idx)];
        }
    };

    const long t0 = get_shifted(0u);
    const long t1 = get_shifted(1u);
    const long t2 = get_shifted(2u);
    const long t3 = get_shifted(3u);

    const long pad = long(P.pad_id);
    bool blk = (t0 == -1l);
    const long lb0 = blk ? pad : t0;
    blk = blk || (t1 == -1l);
    const long lb1 = blk ? pad : t1;
    blk = blk || (t2 == -1l);
    const long lb2 = blk ? pad : t2;
    blk = blk || (t3 == -1l);
    const long lb3 = blk ? pad : t3;

    const long p0 = long(ulong(lb0) * ulong(mults[0]));
    const long p1 = long(ulong(lb1) * ulong(mults[1]));
    const long p2 = long(ulong(lb2) * ulong(mults[2]));
    const long p3 = long(ulong(lb3) * ulong(mults[3]));

    const uint ngram = tid >> 3;
    long rolling = p0 ^ p1;
    if (ngram >= 1u) rolling ^= p2;
    if (ngram >= 2u) rolling ^= p3;

    const ulong idx = p7_signed_floor_mod(rolling, primes[tid]) + offsets[tid];
    out_row_ids[ulong(m) * ulong(kEngramTotalHeads) + ulong(tid)] =
        uint(min(idx, ulong(P.table_rows - 1u)));
}

// Option 3B Tree-Ancestor Verify GPU NgramHash on {L1, L14} Engram:
// Walks V41VerifyStageSlotHeader::parent_idx[node] up to root (0xFFFFu), then pulls remaining
// lookback from pre-verify committed Layer-0 Slot 6 engram_hist[slot][2, 1, 0] (read-only!).
kernel void p7_engram_ngram_hash_verify_tree(
    const device V41VerifyStageSlotHeader* slot_hdrs [[buffer(0)]], // [num_verify_seqs]
    const device MultiSeqMeta* meta [[buffer(1)]],                  // UnifiedStepMeta::base at offset 0
    const device long* engram_hist [[buffer(2)]],                   // [256, 3] read-only committed history
    const device uchar* image_mask [[buffer(3)]],                   // [M] (unused when has_image_mask==0)
    const device uint* token_map [[buffer(4)]],                     // [vocab_size]
    const device long* mults [[buffer(5)]],                         // [4]
    const device ulong* primes [[buffer(6)]],                       // [24]
    const device ulong* offsets [[buffer(7)]],                      // [24]
    device uint* out_row_ids [[buffer(8)]],                         // [M * 24]
    constant P7EngramHashParams& P [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    if (tgid >= P.B_or_M || tid >= kEngramTotalHeads || P.table_rows == 0u) return;
    const uint m = tgid;
    if (m >= P.B_or_M || m >= kMaxPrefillChunk) return;
    const uint s = uint(meta->seq_id[m]);
    if (s >= meta->num_seqs || s >= kMaxBatch) return;
    const uint node = uint(meta->tok_in_seq[m]);
    const device V41VerifyStageSlotHeader& sh = slot_hdrs[s];
    const uint slot = uint(sh.slot_id);
    const uint r_lim = min(uint(sh.R), kVerifyMaxTreeNodes);
    const uint mb = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
    if (slot >= mb || node >= r_lim) return;
    const uint seq_off = meta->seq_offset[s];

    long toks[4];
    ushort cur = ushort(node);
    ulong visited = 0ul;
    uint hist_back = 0u;
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 4u; ++step) {
        if (cur != 0xFFFFu && uint(cur) < r_lim &&
            ((visited >> uint(cur)) & 1ul) == 0ul) {
            const uint pos = seq_off + uint(cur);
            if (pos < P.B_or_M) {
                visited |= (1ul << uint(cur));
                const uchar is_img = (P.has_image_mask != 0u) ? image_mask[pos] : uchar(0u);
                toks[step] = p7_map_token(sh.token_ids[cur], is_img, token_map, P.vocab_size, P.pad_id);
                const ushort next_p = sh.parent_idx[cur];
                cur = (uint(next_p) < r_lim && ((visited >> uint(next_p)) & 1ul) == 0ul)
                    ? next_p : ushort(0xFFFFu);
            } else {
                const uint h_idx = (hist_back < 3u) ? (2u - hist_back) : 0u;
                toks[step] = engram_hist[ulong(slot) * 3ul + ulong(h_idx)];
                hist_back++;
                cur = 0xFFFFu;
            }
        } else {
            const uint h_idx = (hist_back < 3u) ? (2u - hist_back) : 0u;
            toks[step] = engram_hist[ulong(slot) * 3ul + ulong(h_idx)];
            hist_back++;
            cur = 0xFFFFu;
        }
    }

    const long pad = long(P.pad_id);
    bool blk = (toks[0] == -1l);
    const long lb0 = blk ? pad : toks[0];
    blk = blk || (toks[1] == -1l);
    const long lb1 = blk ? pad : toks[1];
    blk = blk || (toks[2] == -1l);
    const long lb2 = blk ? pad : toks[2];
    blk = blk || (toks[3] == -1l);
    const long lb3 = blk ? pad : toks[3];

    const long p0 = long(ulong(lb0) * ulong(mults[0]));
    const long p1 = long(ulong(lb1) * ulong(mults[1]));
    const long p2 = long(ulong(lb2) * ulong(mults[2]));
    const long p3 = long(ulong(lb3) * ulong(mults[3]));

    const uint ngram = tid >> 3;
    long rolling = p0 ^ p1;
    if (ngram >= 1u) rolling ^= p2;
    if (ngram >= 2u) rolling ^= p3;

    const ulong idx = p7_signed_floor_mod(rolling, primes[tid]) + offsets[tid];
    out_row_ids[ulong(m) * ulong(kEngramTotalHeads) + ulong(tid)] =
        uint(min(idx, ulong(P.table_rows - 1u)));
}

// Commit updated Layer-0 Slot 6 engram_hist[slot][0..2] after Multi-Seq Prefill chunk completes hashing.
kernel void p7_engram_hist_commit_prefill(
    const device int* input_ids [[buffer(0)]],
    const device MultiSeqMeta* meta [[buffer(1)]],
    device long* engram_hist [[buffer(2)]],
    const device uchar* image_mask [[buffer(3)]],
    const device uint* token_map [[buffer(4)]],
    constant P7EngramHashParams& P [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= meta->num_seqs || gid >= kMaxBatch) return;
    const uint s = gid;
    const uint slen = meta->seq_len[s];
    if (slen == 0u) return;
    const uint slot = uint(meta->slot_id[s]);
    const uint mb = (P.max_slots > 0u && P.max_slots <= kMaxBatch) ? P.max_slots : kMaxBatch;
    if (slot >= mb) return;
    const uint seq_off = meta->seq_offset[s];

    long old_h[3] = {
        engram_hist[ulong(slot) * 3ul + 0ul],
        engram_hist[ulong(slot) * 3ul + 1ul],
        engram_hist[ulong(slot) * 3ul + 2ul]
    };

    auto get_tail = [&](uint back_from_end) -> long {
        // back_from_end = 0 -> last token, 1 -> second-to-last, 2 -> third-to-last
        if (back_from_end < slen) {
            const uint pos = seq_off + (slen - 1u - back_from_end);
            const uchar is_img = (P.has_image_mask != 0u) ? image_mask[pos] : uchar(0u);
            return p7_map_token(input_ids[pos], is_img, token_map, P.vocab_size, P.pad_id);
        }
        const uint prev_back = back_from_end - slen; // 0 -> old_h[2], 1 -> old_h[1], 2 -> old_h[0]
        return old_h[2u - prev_back];
    };

    const long new_h2 = get_tail(0u);
    const long new_h1 = get_tail(1u);
    const long new_h0 = get_tail(2u);
    engram_hist[ulong(slot) * 3ul + 0ul] = new_h0;
    engram_hist[ulong(slot) * 3ul + 1ul] = new_h1;
    engram_hist[ulong(slot) * 3ul + 2ul] = new_h2;
}

// ============================================================================
// 4. ECF4_BitPack (158.213 GiB, 7 Sets) & ECF8_Opt ENGRAM GATHER
//    - 4-stream bit-packed uint32 (10+11+11b) + LIVE Format-A 1-bit {120,119} scales
//    - u15_deltas bit 15 (0x8000) fast-skip flag (0 extra reads on 92.74% of rows!)
//    - sb64/64 + u15 superblock indexing + Optimal L<=8 HuffLut (512 B)
// ============================================================================
static inline float p7_fp8_e4m3_to_f32(uchar b) {
    return v41_e4m3fn_to_f32(b);
}

static inline float p7_e8m0_to_f32(uchar sc) {
    return v41_ue8m0_to_f32(sc);
}

static inline float p7_decode_scale_1b_fmta(
    uchar s1,
    bool has_esc,
    const device uchar* row_ptr,
    uint blk,
    uchar scale_lo,
    uchar scale_hi)
{
    uchar sc_u8 = ((s1 >> blk) & 1u) ? scale_lo : scale_hi;
    if (has_esc) {
        const uint emask = uint(row_ptr[0]);
        if ((emask & (1u << blk)) != 0u) {
            const uint rank = popcount(emask & ((1u << blk) - 1u));
            sc_u8 = row_ptr[1u + rank];
        }
    }
    return p7_e8m0_to_f32(sc_u8);
}

kernel void p7_engram_gather_ecf4_bitpack(
    const device uint* ids [[buffer(0)]],
    const device uchar* sm4_table [[buffer(1)]],
    const device uchar* huff_stream [[buffer(2)]],
    const device ulong* sb64_off [[buffer(3)]],
    const device ushort* u15_deltas [[buffer(4)]],
    const device uchar* scales_1bit [[buffer(5)]],
    constant HuffLut& hlut [[buffer(6)]],
    device bfloat* out_bf16 [[buffer(7)]],
    constant P7EngramGatherParams& P [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]])
{
    const uint rows_per_tg = tpg >> 2;
    const uint row_in_tg   = tid >> 2;
    const uint s_idx       = tid & 3u;
    const uint idx_flat    = tgid * rows_per_tg + row_in_tg;
    if (idx_flat >= P.n_total_rows) return;

    const uint row_id = ids[idx_flat];
    const uint rd     = uint(u15_deltas[row_id]);
    const bool has_esc = (rd & 0x8000u) != 0u;
    const ulong row_base = sb64_off[row_id >> 6] + ulong(rd & 0x7FFFu);
    const device uchar* row_ptr = huff_stream + row_base;

    const uchar s1 = scales_1bit[row_id];
    const uint esc_bytes = has_esc ? (1u + popcount(uint(row_ptr[0]))) : 0u;
    const device uchar* hdr_ptr = row_ptr + esc_bytes;

    // Unaligned-safe little-endian uint32 header (10 + 11 + 11 bits)
    const uint h32 = uint(hdr_ptr[0]) | (uint(hdr_ptr[1]) << 8)
                   | (uint(hdr_ptr[2]) << 16) | (uint(hdr_ptr[3]) << 24);
    uint bit_off = 0u;
    if (s_idx == 1u)      bit_off = h32 & 0x3FFu;
    else if (s_idx == 2u) bit_off = (h32 >> 10) & 0x7FFu;
    else if (s_idx == 3u) bit_off = (h32 >> 21) & 0x7FFu;

    const device uchar* bs = hdr_ptr + 4u + (bit_off >> 3);
    const uint start_bit   = bit_off & 7u;

    const uint elem_start = s_idx * 64u;
    const device uchar* sm = sm4_table + ulong(row_id) * 128ul + ulong(elem_start >> 1);
    device bfloat* dst = out_bf16 + ulong(idx_flat) * 256ul + ulong(elem_start);

    const uint blk0 = s_idx * 2u;
    const uchar slo = uchar(P.scale_lo);
    const uchar shi = uchar(P.scale_hi);
    const float sc0 = p7_decode_scale_1b_fmta(s1, has_esc, row_ptr, blk0,      slo, shi);
    const float sc1 = p7_decode_scale_1b_fmta(s1, has_esc, row_ptr, blk0 + 1u, slo, shi);

    uint bitbuf = (uint(bs[0]) << 24) | (uint(bs[1]) << 16) | (uint(bs[2]) << 8) | uint(bs[3]);
    bitbuf <<= start_bit;
    uint bpos = 4u;
    int bits_avail = 32 - int(start_bit);

    for (uint i = 0u; i < 64u; i += 2u) {
        const uchar sm_pair = sm[i >> 1];
        const float sc = (i < 32u) ? sc0 : sc1;

        if (bits_avail < 16) {
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
        }
        {
            const uint peek = bitbuf >> 24;
            const uint exp4 = uint(hlut.sym[peek]);
            const uint clen = uint(hlut.len[peek]);
            bitbuf <<= clen;
            bits_avail -= int(clen);
            const uint n0 = uint(sm_pair) & 0xFu;
            const uchar w8 = uchar(((n0 & 8u) << 4) | (exp4 << 3) | (n0 & 7u));
            dst[i] = (w8 == 0x80u) ? bfloat(0.0f) : bfloat(p7_fp8_e4m3_to_f32(w8) * sc);
        }
        if (bits_avail < 16) {
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
        }
        {
            const uint peek = bitbuf >> 24;
            const uint exp4 = uint(hlut.sym[peek]);
            const uint clen = uint(hlut.len[peek]);
            bitbuf <<= clen;
            bits_avail -= int(clen);
            const uint n1 = uint(sm_pair) >> 4;
            const uchar w8 = uchar(((n1 & 8u) << 4) | (exp4 << 3) | (n1 & 7u));
            dst[i + 1u] = (w8 == 0x80u) ? bfloat(0.0f) : bfloat(p7_fp8_e4m3_to_f32(w8) * sc);
        }
    }
}

// Optional ultra-low-latency 8-Stream ECF8_Opt toggle (7B hdr, sub_off[0] omitted)
kernel void p7_engram_gather_ecf8_opt(
    const device uint* ids [[buffer(0)]],
    const device uchar* sm4_table [[buffer(1)]],
    const device uchar* huff_stream [[buffer(2)]],
    const device ulong* sb64_off [[buffer(3)]],
    const device ushort* u15_deltas [[buffer(4)]],
    const device uchar* scales_1bit [[buffer(5)]],
    constant HuffLut& hlut [[buffer(6)]],
    device bfloat* out_bf16 [[buffer(7)]],
    constant P7EngramGatherParams& P [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]])
{
    const uint rows_per_tg = tpg >> 3;
    const uint row_in_tg   = tid >> 3;
    const uint s_idx       = tid & 7u;
    const uint idx_flat    = tgid * rows_per_tg + row_in_tg;
    if (idx_flat >= P.n_total_rows) return;

    const uint row_id = ids[idx_flat];
    const uint rd     = uint(u15_deltas[row_id]);
    const bool has_esc = (rd & 0x8000u) != 0u;
    const ulong row_base = sb64_off[row_id >> 6] + ulong(rd & 0x7FFFu);
    const device uchar* row_ptr = huff_stream + row_base;

    const uchar s1 = scales_1bit[row_id];
    const uint esc_bytes = has_esc ? (1u + popcount(uint(row_ptr[0]))) : 0u;
    const device uchar* hdr_ptr = row_ptr + esc_bytes;
    const uint sub_off = (s_idx == 0u) ? 0u : uint(hdr_ptr[s_idx - 1u]);
    const device uchar* bs = hdr_ptr + 7u + sub_off;

    const uint elem_start = s_idx * 32u;
    const device uchar* sm = sm4_table + ulong(row_id) * 128ul + ulong(elem_start >> 1);
    device bfloat* dst = out_bf16 + ulong(idx_flat) * 256ul + ulong(elem_start);

    const float sc = p7_decode_scale_1b_fmta(
        s1, has_esc, row_ptr, s_idx, uchar(P.scale_lo), uchar(P.scale_hi));

    uint bitbuf = (uint(bs[0]) << 24) | (uint(bs[1]) << 16) | (uint(bs[2]) << 8) | uint(bs[3]);
    uint bpos = 4u;
    int bits_avail = 32;

    for (uint i = 0u; i < 32u; i += 2u) {
        const uchar sm_pair = sm[i >> 1];
        if (bits_avail < 16) {
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
        }
        {
            const uint peek = bitbuf >> 24;
            const uint exp4 = uint(hlut.sym[peek]);
            const uint clen = uint(hlut.len[peek]);
            bitbuf <<= clen;
            bits_avail -= int(clen);
            const uint n0 = uint(sm_pair) & 0xFu;
            const uchar w8 = uchar(((n0 & 8u) << 4) | (exp4 << 3) | (n0 & 7u));
            dst[i] = (w8 == 0x80u) ? bfloat(0.0f) : bfloat(p7_fp8_e4m3_to_f32(w8) * sc);
        }
        if (bits_avail < 16) {
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
        }
        {
            const uint peek = bitbuf >> 24;
            const uint exp4 = uint(hlut.sym[peek]);
            const uint clen = uint(hlut.len[peek]);
            bitbuf <<= clen;
            bits_avail -= int(clen);
            const uint n1 = uint(sm_pair) >> 4;
            const uchar w8 = uchar(((n1 & 8u) << 4) | (exp4 << 3) | (n1 & 7u));
            dst[i + 1u] = (w8 == 0x80u) ? bfloat(0.0f) : bfloat(p7_fp8_e4m3_to_f32(w8) * sc);
        }
    }
}

// Multi-slab ECF4_BitPack gather across 7 x <= 11.30 GiB/table chunked slabs (<= 22.60 GiB/set < 23 GiB #4211)
kernel void p7_engram_gather_ecf4_multislab(
    const device uint* ids [[buffer(0)]],
    constant HuffLut& hlut [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    constant P7Ecf4MultiSlabDesc& D [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]])
{
    const uint rows_per_tg = tpg >> 2;
    const uint row_in_tg   = tid >> 2;
    const uint s_idx       = tid & 3u;
    const uint idx_flat    = tgid * rows_per_tg + row_in_tg;
    if (idx_flat >= D.n_total_rows || D.num_slabs == 0u || D.num_slabs > 7u) return;

    const uint elem_start = s_idx * 64u;
    device bfloat* dst = out_bf16 + ulong(idx_flat) * 256ul + ulong(elem_start);

    const uint row_id = ids[idx_flat];
    if (row_id >= D.row_bounds[D.num_slabs]) {
        for (uint i = 0u; i < 64u; ++i) dst[i] = bfloat(0.0f);
        return;
    }
    uint slab = D.num_slabs - 1u;
    for (uint k = 0u; k < D.num_slabs; ++k) {
        if (row_id < D.row_bounds[k + 1u]) {
            slab = k;
            break;
        }
    }
    if (row_id < D.row_bounds[slab]) {
        for (uint i = 0u; i < 64u; ++i) dst[i] = bfloat(0.0f);
        return;
    }
    const uint local_row = row_id - D.row_bounds[slab];

    const device uchar* sm4_table   = reinterpret_cast<const device uchar*>(D.sm4_slabs[slab]);
    const device uchar* huff_stream = reinterpret_cast<const device uchar*>(D.huff_slabs[slab]);
    const device ulong* sb64_off    = reinterpret_cast<const device ulong*>(D.sb64_slabs[slab]);
    const device ushort* u15_deltas = reinterpret_cast<const device ushort*>(D.u15_slabs[slab]);
    const device uchar* scales_1bit = reinterpret_cast<const device uchar*>(D.scales_1bit_slabs[slab]);

    const uint rd        = uint(u15_deltas[local_row]);
    const bool has_esc   = (rd & 0x8000u) != 0u;
    const ulong row_base = sb64_off[local_row >> 6] + ulong(rd & 0x7FFFu);
    const device uchar* row_ptr = huff_stream + row_base;

    const uchar s1 = scales_1bit[local_row];
    const uint esc_bytes = has_esc ? (1u + popcount(uint(row_ptr[0]))) : 0u;
    const device uchar* hdr_ptr = row_ptr + esc_bytes;

    const uint h32 = uint(hdr_ptr[0]) | (uint(hdr_ptr[1]) << 8)
                   | (uint(hdr_ptr[2]) << 16) | (uint(hdr_ptr[3]) << 24);
    uint bit_off = 0u;
    if (s_idx == 1u)      bit_off = h32 & 0x3FFu;
    else if (s_idx == 2u) bit_off = (h32 >> 10) & 0x7FFu;
    else if (s_idx == 3u) bit_off = (h32 >> 21) & 0x7FFu;

    const device uchar* bs = hdr_ptr + 4u + (bit_off >> 3);
    const uint start_bit   = bit_off & 7u;

    const device uchar* sm = sm4_table + ulong(local_row) * 128ul + ulong(elem_start >> 1);

    const uint blk0 = s_idx * 2u;
    const uchar slo = uchar(D.scale_lo);
    const uchar shi = uchar(D.scale_hi);
    const float sc0 = p7_decode_scale_1b_fmta(s1, has_esc, row_ptr, blk0,      slo, shi);
    const float sc1 = p7_decode_scale_1b_fmta(s1, has_esc, row_ptr, blk0 + 1u, slo, shi);

    uint bitbuf = (uint(bs[0]) << 24) | (uint(bs[1]) << 16) | (uint(bs[2]) << 8) | uint(bs[3]);
    bitbuf <<= start_bit;
    uint bpos = 4u;
    int bits_avail = 32 - int(start_bit);

    for (uint i = 0u; i < 64u; i += 2u) {
        const uchar sm_pair = sm[i >> 1];
        const float sc = (i < 32u) ? sc0 : sc1;

        if (bits_avail < 16) {
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
        }
        {
            const uint peek = bitbuf >> 24;
            const uint exp4 = uint(hlut.sym[peek]);
            const uint clen = uint(hlut.len[peek]);
            bitbuf <<= clen;
            bits_avail -= int(clen);
            const uint n0 = uint(sm_pair) & 0xFu;
            const uchar w8 = uchar(((n0 & 8u) << 4) | (exp4 << 3) | (n0 & 7u));
            dst[i] = (w8 == 0x80u) ? bfloat(0.0f) : bfloat(p7_fp8_e4m3_to_f32(w8) * sc);
        }
        if (bits_avail < 16) {
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
            bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
            bits_avail += 8; bpos++;
        }
        {
            const uint peek = bitbuf >> 24;
            const uint exp4 = uint(hlut.sym[peek]);
            const uint clen = uint(hlut.len[peek]);
            bitbuf <<= clen;
            bits_avail -= int(clen);
            const uint n1 = uint(sm_pair) >> 4;
            const uchar w8 = uchar(((n1 & 8u) << 4) | (exp4 << 3) | (n1 & 7u));
            dst[i + 1u] = (w8 == 0x80u) ? bfloat(0.0f) : bfloat(p7_fp8_e4m3_to_f32(w8) * sc);
        }
    }
}

// Multi-slab ECF4_BitPack gather + fused group-32 MXFP8 act_quant (eliminates 2 barriers at L1/L14!)
// Reuses canonical v41_round_e4m3_act_quant_exp from ../include/v41_ocp_mx_common.h so ce==127 FTZ fixes propagate cleanly.
kernel void p7_engram_gather_ecf4_multislab_aq(
    const device uint* ids [[buffer(0)]],
    constant HuffLut& hlut [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    constant P7Ecf4MultiSlabDesc& D [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]])
{
    const uint rows_per_tg = tpg >> 2;
    const uint row_in_tg   = tid >> 2;
    const uint s_idx       = tid & 3u;
    const uint idx_flat    = tgid * rows_per_tg + row_in_tg;
    if (idx_flat >= D.n_total_rows || D.num_slabs == 0u || D.num_slabs > 7u) return;

    const uint elem_start = s_idx * 64u;
    device bfloat* dst = out_bf16 + ulong(idx_flat) * 256ul + ulong(elem_start);

    const uint row_id = ids[idx_flat];
    if (row_id >= D.row_bounds[D.num_slabs]) {
        for (uint i = 0u; i < 64u; ++i) dst[i] = bfloat(0.0f);
        return;
    }
    uint slab = D.num_slabs - 1u;
    for (uint k = 0u; k < D.num_slabs; ++k) {
        if (row_id < D.row_bounds[k + 1u]) {
            slab = k;
            break;
        }
    }
    if (row_id < D.row_bounds[slab]) {
        for (uint i = 0u; i < 64u; ++i) dst[i] = bfloat(0.0f);
        return;
    }
    const uint local_row = row_id - D.row_bounds[slab];

    const device uchar* sm4_table   = reinterpret_cast<const device uchar*>(D.sm4_slabs[slab]);
    const device uchar* huff_stream = reinterpret_cast<const device uchar*>(D.huff_slabs[slab]);
    const device ulong* sb64_off    = reinterpret_cast<const device ulong*>(D.sb64_slabs[slab]);
    const device ushort* u15_deltas = reinterpret_cast<const device ushort*>(D.u15_slabs[slab]);
    const device uchar* scales_1bit = reinterpret_cast<const device uchar*>(D.scales_1bit_slabs[slab]);

    const uint rd        = uint(u15_deltas[local_row]);
    const bool has_esc   = (rd & 0x8000u) != 0u;
    const ulong row_base = sb64_off[local_row >> 6] + ulong(rd & 0x7FFFu);
    const device uchar* row_ptr = huff_stream + row_base;

    const uchar s1 = scales_1bit[local_row];
    const uint esc_bytes = has_esc ? (1u + popcount(uint(row_ptr[0]))) : 0u;
    const device uchar* hdr_ptr = row_ptr + esc_bytes;

    const uint h32 = uint(hdr_ptr[0]) | (uint(hdr_ptr[1]) << 8)
                   | (uint(hdr_ptr[2]) << 16) | (uint(hdr_ptr[3]) << 24);
    uint bit_off = 0u;
    if (s_idx == 1u)      bit_off = h32 & 0x3FFu;
    else if (s_idx == 2u) bit_off = (h32 >> 10) & 0x7FFu;
    else if (s_idx == 3u) bit_off = (h32 >> 21) & 0x7FFu;

    const device uchar* bs = hdr_ptr + 4u + (bit_off >> 3);
    const uint start_bit   = bit_off & 7u;

    const device uchar* sm = sm4_table + ulong(local_row) * 128ul + ulong(elem_start >> 1);

    const uint blk0 = s_idx * 2u;
    const uchar slo = uchar(D.scale_lo);
    const uchar shi = uchar(D.scale_hi);
    const float sc0 = p7_decode_scale_1b_fmta(s1, has_esc, row_ptr, blk0,      slo, shi);
    const float sc1 = p7_decode_scale_1b_fmta(s1, has_esc, row_ptr, blk0 + 1u, slo, shi);

    uint bitbuf = (uint(bs[0]) << 24) | (uint(bs[1]) << 16) | (uint(bs[2]) << 8) | uint(bs[3]);
    bitbuf <<= start_bit;
    uint bpos = 4u;
    int bits_avail = 32 - int(start_bit);

    // Each thread owns 2 exact contiguous 32-element MXFP8 groups (0..31 with sc0, 32..63 with sc1).
    for (uint g = 0u; g < 2u; ++g) {
        const float sc = (g == 0u) ? sc0 : sc1;
        float vals[32];
        float amax = 1e-4f;
        for (uint k = 0u; k < 32u; k += 2u) {
            const uchar sm_pair = sm[(g * 32u + k) >> 1];
            if (bits_avail < 16) {
                bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
                bits_avail += 8; bpos++;
                bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
                bits_avail += 8; bpos++;
            }
            {
                const uint peek = bitbuf >> 24;
                const uint exp4 = uint(hlut.sym[peek]);
                const uint clen = uint(hlut.len[peek]);
                bitbuf <<= clen;
                bits_avail -= int(clen);
                const uint n0 = uint(sm_pair) & 0xFu;
                const uchar w8 = uchar(((n0 & 8u) << 4) | (exp4 << 3) | (n0 & 7u));
                const float v0 = float(bfloat(p7_fp8_e4m3_to_f32(w8) * sc));
                vals[k] = v0;
                amax = metal::max(amax, metal::fabs(v0));
            }
            if (bits_avail < 16) {
                bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
                bits_avail += 8; bpos++;
                bitbuf |= (uint(bs[bpos]) << (24 - bits_avail));
                bits_avail += 8; bpos++;
            }
            {
                const uint peek = bitbuf >> 24;
                const uint exp4 = uint(hlut.sym[peek]);
                const uint clen = uint(hlut.len[peek]);
                bitbuf <<= clen;
                bits_avail -= int(clen);
                const uint n1 = uint(sm_pair) >> 4;
                const uchar w8 = uchar(((n1 & 8u) << 4) | (exp4 << 3) | (n1 & 7u));
                const float v1 = float(bfloat(p7_fp8_e4m3_to_f32(w8) * sc));
                vals[k + 1u] = v1;
                amax = metal::max(amax, metal::fabs(v1));
            }
        }
        const float scaled = amax * (1.0f / 448.0f);
        const uint pb = as_type<uint>(scaled);
        const int e = metal::clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
        const float sc_f = as_type<float>(uint(e + 127) << 23);
        for (uint k = 0u; k < 32u; ++k) {
            dst[g * 32u + k] = bfloat(v41_round_e4m3_act_quant_exp(vals[k], e, sc_f));
        }
    }
}

struct P7DesignBMultiSlabDesc {
    ulong blocks_slabs[7];      // 7 K-row-aligned primary 16 KiB-block slab buffers per layer (14 total across L1+L14)
    ulong ovf_offsets_buf;      // uint64_t[num_ovf_blocks] byte offsets into ovf_pool_buf (0 if none)
    ulong ovf_pool_buf;         // Spilled variable-length blocks: uint32_t row_off[K+1] + payload + 64 B tail
    ulong lut_buf;              // Per-layer DesignBTansLut (L1 or L14)
    uint  row_bounds[8];        // K-row aligned slab bounds: [row_bounds[s], row_bounds[s+1])
    uint  n_total_rows;
    uint  num_slabs;
    uint  k_rows;               // 74, 75, or 76
    uint  mulhi_magic;          // {74:1857283156u, 75:1832519380u, 76:1808407283u}
};

// ============================================================================
// 4b. UP6-P12 DESIGN B (16 KiB Self-Indexed SB-AoS, Per-Layer LUT, 8 B Hdr)
//     Forward-read interleaved 2-stream Canon-Mag-tANS12_2s with esc_sym decode,
//     per-block uint8_t base_stride + int8_t dev[K], verified u32 mulhi, ovf pool!
// ============================================================================
inline uint p7_designb_dec_one_u32(
    thread uint& st,
    thread uint& dbb,
    thread uint& dnb,
    thread uint& dbp,
    const device uchar* bs,
    const device DesignBTansLut& lut,
    uint esc_sym)
{
    if (dnb <= 16u) {
        const uint lo = uint(bs[dbp]);
        const uint hi = uint(bs[dbp + 1u]);
        dbp += 2u;
        dbb |= ((lo | (hi << 8)) << (dnb & 31u));
        dnb += 16u;
    }
    const uint e = lut.dec_lut[st];
    const uint sym = e & 0xFFu;
    const uint nbits = (e >> 8) & 0xFu;
    const uint mask = (nbits == 0u) ? 0u : ((1u << (nbits & 31u)) - 1u);
    const uint bits = dbb & mask;
    dbb >>= (nbits & 31u);
    dnb -= nbits;
    st = ((e >> 16) & 0xFFFu) + bits;
    if (sym == esc_sym) {
        if (dnb <= 16u) {
            const uint lo = uint(bs[dbp]);
            const uint hi = uint(bs[dbp + 1u]);
            dbp += 2u;
            dbb |= ((lo | (hi << 8)) << (dnb & 31u));
            dnb += 16u;
        }
        const uint raw = dbb & 0x7FFFu;
        dbb >>= 15;
        dnb -= 15u;
        return raw;
    }
    return uint(lut.mag_bf16[sym]);
}

kernel void p7_engram_gather_designb_tans12_2s(
    const device uint* row_ids [[buffer(0)]],
    device bfloat* out_bf16 [[buffer(1)]],
    constant P7DesignBMultiSlabDesc& D [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= D.n_total_rows) return;
    const uint r = row_ids[tid];
    device bfloat* dst = out_bf16 + ulong(tid) * 256ul;

    uint slab = 0u;
    for (uint s = 0u; s < D.num_slabs; ++s) {
        if (r >= D.row_bounds[s + 1u]) {
            slab = s + 1u;
        }
    }
    if (slab >= D.num_slabs) {
        for (uint i = 0u; i < 256u; ++i) dst[i] = bfloat(0.0f);
        return;
    }
    const uint local_row = r - D.row_bounds[slab];
    const uint K = D.k_rows;
    const uint blk = mulhi(local_row, D.mulhi_magic) >> 5;
    const uint j = local_row - blk * K;

    const device uchar* blk_ptr =
        reinterpret_cast<const device uchar*>(D.blocks_slabs[slab]) + ulong(blk) * ulong(kDesignBBlockBytes);
    const device DesignBBlockHeader* hdr = reinterpret_cast<const device DesignBBlockHeader*>(blk_ptr);

    const device uchar* row_ptr = nullptr;
    if ((hdr->blk_flags & kDesignBBlkOverflow) == 0u) {
        const device char* devs = reinterpret_cast<const device char*>(blk_ptr + kDesignBHeaderBytes);
        const int rel0 = int(j) * int(hdr->base_stride) + int(devs[j]);
        row_ptr = blk_ptr + kDesignBPayloadOffset + rel0;
    } else {
        const device ulong* ovf_offs = reinterpret_cast<const device ulong*>(D.ovf_offsets_buf);
        const device uchar* ovf_pool = reinterpret_cast<const device uchar*>(D.ovf_pool_buf);
        const device uchar* op = ovf_pool + ovf_offs[hdr->ovf_idx];
        const device uchar* offp = op + ulong(j) * 4ul;
        const uint off0 = uint(offp[0]) | (uint(offp[1]) << 8) | (uint(offp[2]) << 16) | (uint(offp[3]) << 24);
        row_ptr = op + ulong(K + 1u) * 4ul + off0;
    }

    const device uchar* signs = row_ptr;
    const device uchar* h24p = row_ptr + kDesignBRowSignBytes;
    const uint h24 = uint(h24p[0]) | (uint(h24p[1]) << 8) | (uint(h24p[2]) << 16);
    uint st0 = h24 & 0xFFFu;
    uint st1 = (h24 >> 12) & 0xFFFu;

    const device uchar* bs = row_ptr + kDesignBRowMetaBytes;
    uint dbb = uint(bs[0]) | (uint(bs[1]) << 8) | (uint(bs[2]) << 16) | (uint(bs[3]) << 24);
    uint dnb = 32u;
    uint dbp = 4u;

    const device DesignBTansLut& lut = *reinterpret_cast<const device DesignBTansLut*>(D.lut_buf);
    const uint esc_sym = lut.esc_sym;

    for (uint pair = 0u; pair < 128u; ++pair) {
        const uint m0 = p7_designb_dec_one_u32(st0, dbb, dnb, dbp, bs, lut, esc_sym);
        const uint m1 = p7_designb_dec_one_u32(st1, dbb, dnb, dbp, bs, lut, esc_sym);
        const uint i0 = pair * 2u;
        const uint i1 = i0 + 1u;
        const ushort s0 = ((signs[i0 >> 3] >> (i0 & 7u)) & 1u) ? ushort(0x8000u) : ushort(0u);
        const ushort s1 = ((signs[i1 >> 3] >> (i1 & 7u)) & 1u) ? ushort(0x8000u) : ushort(0u);
        dst[i0] = as_type<bfloat>(ushort(s0 | ushort(m0)));
        dst[i1] = as_type<bfloat>(ushort(s1 | ushort(m1)));
    }
}

// ============================================================================
// 5. 1-TG/STREAM (1024 THR) _engram_gate_add
//    Matches engram.py:24-88 & :380-396 exact FP32 RMSNorm + signed_sqrt(max(|dot|, 1e-6f)):
//      kv layout = [M, (HC + 1) * DIM] = [key_0..key_{HC-1}, value] (bfloat16)
//      Grid: (1, M * HC, 1), TG: (1024, 1, 1)
// ============================================================================
kernel void p7_engram_gate_add(
    const device bfloat* h [[buffer(0)]],         // [M, HC, DIM]
    const device bfloat* kv [[buffer(1)]],        // [M, (HC + 1) * DIM]
    const device bfloat* qw [[buffer(2)]],        // [HC, DIM]
    const device bfloat* kw [[buffer(3)]],        // [HC, DIM]
    const device uchar* image_mask [[buffer(4)]], // [M] (unused when (has_image_mask & 1) == 0)
    device bfloat* out [[buffer(5)]],             // [M, HC, DIM] (safe IN-PLACE when out == h!)
    constant P7EngramGateParams& P [[buffer(6)]],
    const device uint* text_idx [[buffer(7)]],    // [M] optional compact kv remap when (has_image_mask & 2) != 0
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint row_hc = tgid.y;
    if (row_hc >= P.M * P.hc_mult) return;
    const uint row = row_hc / P.hc_mult;
    const uint hc  = row_hc % P.hc_mult;
    const uint D   = P.dim;
    const float inv_dim = 1.0f / float(D);
    const float rsqrt_dim = rsqrt(float(D));

    const device bfloat* hp  = h  + ulong(row_hc) * ulong(D);
    device bfloat* op        = out + ulong(row_hc) * ulong(D);
    const bool masked = ((P.has_image_mask & 1u) != 0u) && (image_mask[row] != 0u);
    // UP3-P1 / RT2-D1-16: Early exit on masked image tokens prevents 0.0f * NaN/Inf = NaN
    // when Step A compacts engram_kv, and allows safe 0 B copy IN-PLACE execution (out == h)!
    if (masked) {
        if (out != h) {
            for (uint d = tid; d < D; d += 1024u) {
                op[d] = hp[d];
            }
        }
        return;
    }

    const uint kv_row = ((P.has_image_mask & 2u) != 0u) ? text_idx[row] : row;
    if (kv_row == 0xFFFFFFFFu) {
        if (out != h) {
            for (uint d = tid; d < D; d += 1024u) {
                op[d] = hp[d];
            }
        }
        return;
    }
    const device bfloat* kp  = kv + ulong(kv_row) * ulong((P.hc_mult + 1u) * D) + ulong(hc) * ulong(D);
    const device bfloat* vp  = kv + ulong(kv_row) * ulong((P.hc_mult + 1u) * D) + ulong(P.hc_mult) * ulong(D);
    const device bfloat* qwp = qw + ulong(hc) * ulong(D);
    const device bfloat* kwp = kw + ulong(hc) * ulong(D);

    float s_xx = 0.0f;
    float s_kk = 0.0f;
    float s_dot = 0.0f;

    if (D == kDim) {
        // Fast unrolled path: 5 elements/thread (5120 / 1024 = 5) kept in registers!
        float xr[5];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 5; ++i) {
            const uint d = uint(i) * 1024u + tid;
            const float xv = float(hp[d]);
            const float kv_v = float(kp[d]);
            const float wv = float(qwp[d]) * float(kwp[d]);
            xr[i] = xv;
            s_xx = fma(xv, xv, s_xx);
            s_kk = fma(kv_v, kv_v, s_kk);
            s_dot = fma(xv * wv, kv_v, s_dot);
        }

        threadgroup float tg_xx[32], tg_kk[32], tg_dot[32];
        const float sx = simd_sum(s_xx);
        const float sk = simd_sum(s_kk);
        const float sd = simd_sum(s_dot);
        if (lane == 0u) {
            tg_xx[sg] = sx;
            tg_kk[sg] = sk;
            tg_dot[sg] = sd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float tg_gate[1];
        if (sg == 0u) {
            const float xx = simd_sum(tg_xx[lane]);
            const float kk = simd_sum(tg_kk[lane]);
            const float dd = simd_sum(tg_dot[lane]);
            if (lane == 0u) {
                const float inv = rsqrt(xx * inv_dim + P.eps) * rsqrt(kk * inv_dim + P.eps);
                const float dot = dd * inv * rsqrt_dim;
                // Official reference copysign(sqrt(max(|dot|, 1e-6f)), +0.0f) == +0.001f -> sigmoid(0.001f).
                // Matches both engram.py:_ENGRAM_GATE_ADD_SRC and engram.py MLX fallback (Engram.__call__).
                float g;
                if (dot == 0.0f) {
                    g = 1.0f / (1.0f + exp(-0.001f));
                } else {
                    const float mag = sqrt(max(abs(dot), 1e-6f));
                    const float signed_mag = (dot > 0.0f) ? mag : -mag;
                    g = 1.0f / (1.0f + exp(-signed_mag));
                }
                tg_gate[0] = g;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float gate = tg_gate[0];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 5; ++i) {
            const uint d = uint(i) * 1024u + tid;
            op[d] = bfloat(fma(gate, float(vp[d]), xr[i]));
        }
    } else {
        for (uint d = tid; d < D; d += 1024u) {
            const float xv = float(hp[d]);
            const float kv_v = float(kp[d]);
            const float wv = float(qwp[d]) * float(kwp[d]);
            s_xx = fma(xv, xv, s_xx);
            s_kk = fma(kv_v, kv_v, s_kk);
            s_dot = fma(xv * wv, kv_v, s_dot);
        }

        threadgroup float tg_xx[32], tg_kk[32], tg_dot[32];
        const float sx = simd_sum(s_xx);
        const float sk = simd_sum(s_kk);
        const float sd = simd_sum(s_dot);
        if (lane == 0u) {
            tg_xx[sg] = sx;
            tg_kk[sg] = sk;
            tg_dot[sg] = sd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float tg_gate[1];
        if (sg == 0u) {
            const float xx = simd_sum(tg_xx[lane]);
            const float kk = simd_sum(tg_kk[lane]);
            const float dd = simd_sum(tg_dot[lane]);
            if (lane == 0u) {
                const float inv = rsqrt(xx * inv_dim + P.eps) * rsqrt(kk * inv_dim + P.eps);
                const float dot = dd * inv * rsqrt_dim;
                // Official reference copysign(sqrt(max(|dot|, 1e-6f)), +0.0f) == +0.001f -> sigmoid(0.001f).
                // Matches both engram.py:_ENGRAM_GATE_ADD_SRC and engram.py MLX fallback (Engram.__call__).
                float g;
                if (dot == 0.0f) {
                    g = 1.0f / (1.0f + exp(-0.001f));
                } else {
                    const float mag = sqrt(max(abs(dot), 1e-6f));
                    const float signed_mag = (dot > 0.0f) ? mag : -mag;
                    g = 1.0f / (1.0f + exp(-signed_mag));
                }
                tg_gate[0] = g;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float gate = tg_gate[0];
        for (uint d = tid; d < D; d += 1024u) {
            op[d] = bfloat(fma(gate, float(vp[d]), float(hp[d])));
        }
    }
}

// ============================================================================
// 6. TRACK B (TB-3) STRICTLY OPT-IN ENGRAM UNPACK KERNELS (0 B AGX3 SPILL)
//    Strictly OFF by default; invoked ONLY when --opt-in-engram-codec != none.
// ============================================================================

template <bool NONZERO_FLOOR>
static inline float p7_tb3_decode_fp6_e2m3_f32(uint c6) {
    const uint s = (c6 & 0x20u) << 26u;
    const uint e = (c6 >> 3u) & 3u;
    const uint m = c6 & 7u;
    if (e == 0u) {
        const float v = (NONZERO_FLOOR && m == 0u) ? kTb3Fp6NzFloor : (float(m) * 0.125f);
        return (s != 0u) ? -v : v;
    }
    return as_type<float>(s | ((e + 126u) << 23u) | (m << 20u));
}

template <bool NONZERO_FLOOR>
static inline void p7_tb3_unpack_16x6b_to_bf4(
    uint w0, uint w1, uint w2, float fsc, device bfloat4* dst4)
{
    dst4[0] = bfloat4(
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w0 >> 0u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w0 >> 6u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w0 >> 12u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w0 >> 18u) & 0x3Fu) * fsc));
    dst4[1] = bfloat4(
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w0 >> 24u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>(((w0 >> 30u) | ((w1 & 0xFu) << 2u)) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w1 >> 4u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w1 >> 10u) & 0x3Fu) * fsc));
    dst4[2] = bfloat4(
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w1 >> 16u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w1 >> 22u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>(((w1 >> 28u) | ((w2 & 0x3u) << 4u)) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w2 >> 2u) & 0x3Fu) * fsc));
    dst4[3] = bfloat4(
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w2 >> 8u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w2 >> 14u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w2 >> 20u) & 0x3Fu) * fsc),
        bfloat(p7_tb3_decode_fp6_e2m3_f32<NONZERO_FLOOR>((w2 >> 26u) & 0x3Fu) * fsc));
}

// 1. Upgraded FP6_E2M3_nz_03125_g256_s2 (pos[0]=0.03125f, 0.000% exact-zero underflow, 6 sets / 137.513 GiB)
//    Also serves L14 in L1(lossless)+L14(FP6_nz) hybrid mode. 8 threads/row (32 elems/thr = 6 u32/thr).
kernel void p7_tb3_engram_gather_fp6_e2m3_nz(
    const device uint* row_ids [[buffer(0)]],
    const device uint* fp6_pk [[buffer(1)]],
    const device uchar* row_sc2 [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant P7Tb3EngramGatherParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= P.n_total_rows) return;

    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    if (rid >= P.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }

    const uint sc_idx = (uint(row_sc2[ulong(rid) >> 2ul]) >> ((rid & 3u) * 2u)) & 3u;
    const float fsc = as_type<float>((P.scale_base_exp + sc_idx) << 23u);
    const device uint* src = fp6_pk + ulong(rid) * ulong(kTb3Fp6RowU32s) + ulong(lane8) * 6ul;

    p7_tb3_unpack_16x6b_to_bf4<true>(src[0], src[1], src[2], fsc, dst4);
    p7_tb3_unpack_16x6b_to_bf4<true>(src[3], src[4], src[5], fsc, dst4 + 4u);
}

// 2. Fixed-Scale FP6_E2M3_sc127 (scale=1.0, zero scale-array read, 192 B/row, 8 threads/row)
kernel void p7_tb3_engram_gather_fp6_sc127(
    const device uint* row_ids [[buffer(0)]],
    const device uint* fp6_pk [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    constant P7Tb3EngramGatherParams& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= P.n_total_rows) return;

    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    if (rid >= P.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }

    const device uint* src = fp6_pk + ulong(rid) * ulong(kTb3Fp6RowU32s) + ulong(lane8) * 6ul;
    p7_tb3_unpack_16x6b_to_bf4<false>(src[0], src[1], src[2], 1.0f, dst4);
    p7_tb3_unpack_16x6b_to_bf4<false>(src[3], src[4], src[5], 1.0f, dst4 + 4u);
}

static inline uint p7_tb3_extract_5b(uint w0, uint w1, uint w2, uint w3, uint w4, uint idx) {
    const uint bit_pos = idx * 5u;
    const uint wi = bit_pos >> 5u;
    const uint bo = bit_pos & 31u;
    const uint lo_w = (wi == 0u) ? w0 : ((wi == 1u) ? w1 : ((wi == 2u) ? w2 : ((wi == 3u) ? w3 : w4)));
    uint v = lo_w >> bo;
    if (bo > 27u) {
        const uint hi_w = (wi == 0u) ? w1 : ((wi == 1u) ? w2 : ((wi == 2u) ? w3 : w4));
        const uint sh = (32u - bo) & 31u;
        v |= (hi_w << sh);
    }
    return v & 0x1Fu;
}

// 3. AffineQ5_g256 (164 B/row, 117.306 GiB, 8 threads/row -> 32 elems/thr = 5 u32/thr)
kernel void p7_tb3_engram_gather_q5_g256(
    const device uint* row_ids [[buffer(0)]],
    const device uint* q5_pk [[buffer(1)]],
    const device bfloat* sb_bf16 [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant P7Tb3EngramGatherParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= P.n_total_rows) return;

    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    if (rid >= P.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }

    const float sc = float(sb_bf16[ulong(rid) * 2ul + 0ul]);
    const float bi = float(sb_bf16[ulong(rid) * 2ul + 1ul]);
    const device uint* src = q5_pk + ulong(rid) * ulong(kTb3Q5G256CodeU32s) + ulong(lane8) * 5ul;
    const uint w0 = src[0], w1 = src[1], w2 = src[2], w3 = src[3], w4 = src[4];

    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 8u; ++q) {
        const uint b = q * 4u;
        dst4[q] = bfloat4(
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 0u)), sc, bi)),
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 1u)), sc, bi)),
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 2u)), sc, bi)),
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 3u)), sc, bi)));
    }
}

// 4. AffineQ4_g64 (144 B/row, 103.000 GiB, 8 threads/row -> 32 elems/thr = 4 u32/thr, 1 group/thr!)
kernel void p7_tb3_engram_gather_q4_g64(
    const device uint* row_ids [[buffer(0)]],
    const device uint* q4_pk [[buffer(1)]],
    const device bfloat* sb_bf16 [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant P7Tb3EngramGatherParams& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= P.n_total_rows) return;

    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    if (rid >= P.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }

    const uint grp = lane8 >> 1u; // 0..3 (each group covers 64 elems = 2 lanes)
    const float sc = float(sb_bf16[ulong(rid) * 8ul + ulong(grp) * 2ul + 0ul]);
    const float bi = float(sb_bf16[ulong(rid) * 8ul + ulong(grp) * 2ul + 1ul]);
    const device uint* src = q4_pk + ulong(rid) * ulong(kTb3Q4G64CodeU32s) + ulong(lane8) * 4ul;

    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        const uint word = src[w];
        dst4[w * 2u + 0u] = bfloat4(
            bfloat(fma(float((word >> 0u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 4u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 8u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 12u) & 0xFu), sc, bi)));
        dst4[w * 2u + 1u] = bfloat4(
            bfloat(fma(float((word >> 16u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 20u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 24u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 28u) & 0xFu), sc, bi)));
    }
}

// 5. M5ENG Product Quantization / 2-Stage RVQ-PQ (8/16/24 B/row, 8 threads/row -> 32 elems/thr)
kernel void p7_tb3_engram_gather_m5eng_pq(
    const device uint* row_ids [[buffer(0)]],
    const device uchar* pq_codes [[buffer(1)]],
    const device bfloat* cb0_bf16 [[buffer(2)]],
    const device bfloat* cb1_bf16 [[buffer(3)]],
    device bfloat* out_bf16 [[buffer(4)]],
    constant P7Tb3EngramGatherParams& P [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= P.n_total_rows) return;

    device bfloat* dst = out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul;
    const uint rid = row_ids[out_row];
    if (rid >= P.num_rows_tbl || (P.pq_stage0_nsub != 8u && P.pq_stage0_nsub != 16u)) {
        for (uint i = 0u; i < 32u; ++i) dst[i] = bfloat(0.0f);
        return;
    }

    const device uchar* cr = pq_codes + ulong(rid) * ulong(P.pq_code_bytes);
    const uint elem0 = lane8 * 32u;
    const uint d0 = kTb3EngramRowDim / P.pq_stage0_nsub; // 32 (for 8 sub) or 16 (for 16 sub)
    const bool has_s1 = (P.pq_stage1_nsub > 0u && cb1_bf16 != nullptr);
    const uint c1 = has_s1 ? uint(cr[P.pq_stage0_nsub + lane8]) : 0u;
    const device bfloat* p1 = has_s1
        ? (cb1_bf16 + (ulong(lane8) * ulong(kTb3PqCentroids) + ulong(c1)) * 32ul)
        : nullptr;

    if (d0 == 32u) {
        const uint c0 = uint(cr[lane8]);
        const device bfloat* p0 = cb0_bf16 + (ulong(lane8) * ulong(kTb3PqCentroids) + ulong(c0)) * 32ul;
        for (uint i = 0u; i < 32u; ++i) {
            float v = float(p0[i]);
            if (has_s1) v += float(p1[i]);
            dst[i] = bfloat(v);
        }
    } else {
        // d0 == 16u: two stage-0 subspaces per lane8 (s0a = lane8*2, s0b = lane8*2+1)
        const uint s0a = elem0 >> 4u;
        const uint s0b = s0a + 1u;
        const uint ca = uint(cr[s0a]);
        const uint cb = uint(cr[s0b]);
        const device bfloat* pa = cb0_bf16 + (ulong(s0a) * ulong(kTb3PqCentroids) + ulong(ca)) * 16ul;
        const device bfloat* pb = cb0_bf16 + (ulong(s0b) * ulong(kTb3PqCentroids) + ulong(cb)) * 16ul;
        for (uint i = 0u; i < 16u; ++i) {
            float va = float(pa[i]);
            float vb = float(pb[i]);
            if (has_s1) {
                va += float(p1[i]);
                vb += float(p1[16u + i]);
            }
            dst[i]       = bfloat(va);
            dst[16u + i] = bfloat(vb);
        }
    }
}

// 6. NP-10 BIT-EXACT Canon-Mag-tANS12_2s / 2s_Par (ZERO alu64, bfloat2 store,
//    >=150 mags + active raw-15b esc_sym), Huff8 32-stream embed_tokens
//    (native simd_prefix_exclusive_sum + u64 bit-63 wide_hdr escape),
//    and W0-D4-4 GATED FP6_E2M3_nz_03125 / nz_0625_MSE (2-CL 192.25 B/row)!
// ============================================================================
static inline uint p7_np10_read_u32(const device uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

static inline ushort p7_tans12_dec_one_u32(
    const device uint* tans_lut,
    constant ushort*   mag_bf16,
    uint               esc_sym,
    const device uchar* bs,
    thread uint&       st,
    thread uint&       bb,
    thread uint&       nb,
    thread uint&       bp)
{
    if (nb <= 16u) {
        const uint lo = uint(bs[bp]);
        const uint hi = uint(bs[bp + 1u]);
        bp += 2u;
        bb |= ((lo | (hi << 8)) << (nb & 31u));
        nb += 16u;
    }
    const uint e = tans_lut[st];
    const uint sym = e & 0xFFu;
    const uint nbits = (e >> 8) & 0xFu;
    const uint bits = bb & ((1u << (nbits & 15u)) - 1u);
    bb >>= (nbits & 31u);
    nb -= nbits;
    st = ((e >> 16) & 0xFFFu) + bits;
    if (sym == esc_sym) {
        if (nb <= 16u) {
            const uint lo = uint(bs[bp]);
            const uint hi = uint(bs[bp + 1u]);
            bp += 2u;
            bb |= ((lo | (hi << 8)) << (nb & 31u));
            nb += 16u;
        }
        const ushort raw = ushort(bb & 0x7FFFu);
        bb >>= 15;
        nb -= 15u;
        return raw;
    }
    return mag_bf16[sym];
}

kernel void p7_engram_gather_tans12_2s_single(
    const device uint*   row_ids [[buffer(0)]],
    const device uint*   sign_u32 [[buffer(1)]],
    const device uchar*  tans_stream [[buffer(2)]],
    const device ulong*  sb128_off [[buffer(3)]],
    const device ushort* u16_delta [[buffer(4)]],
    const device uint*   tans_lut [[buffer(5)]],
    constant ushort*     mag_bf16 [[buffer(6)]],
    device uint*         out_bf2 [[buffer(7)]],
    constant P7Tans2sParams& P [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= P.n_total_rows) return;
    const uint rid = row_ids[tid];
    const device uchar* p = tans_stream + sb128_off[rid >> 7] + ulong(u16_delta[rid]);
    const uint h24 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    uint st0 = h24 & 0xFFFu;
    uint st1 = (h24 >> 12) & 0xFFFu;
    const device uchar* bs = p + 3u;
    uint bb = p7_np10_read_u32(bs);
    uint nb = 32u, bp = 4u;
    const device uint* sptr = sign_u32 + ulong(rid) * 8ul;
    device uint* dst = out_bf2 + ulong(tid) * 128ul;

    for (uint w = 0u; w < 8u; ++w) {
        const uint sbits = sptr[w];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint m0 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, P.esc_sym, bs, st0, bb, nb, bp));
            const uint m1 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, P.esc_sym, bs, st1, bb, nb, bp));
            const uint sg0 = ((sbits >> (k * 2u)) & 1u) << 15;
            const uint sg1 = ((sbits >> (k * 2u + 1u)) & 1u) << 15;
            dst[w * 16u + k] = (m0 | sg0) | ((m1 | sg1) << 16);
        }
    }
}

kernel void p7_engram_gather_tans12_2s_multislab(
    const device uint*   row_ids [[buffer(0)]],
    const device uint*   tans_lut [[buffer(1)]],
    constant ushort*     mag_bf16 [[buffer(2)]],
    device uint*         out_bf2 [[buffer(3)]],
    constant P7Tans2sMultiSlabDesc& D [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= D.n_total_rows || D.num_slabs == 0u || D.num_slabs > 7u) return;
    const uint row_id = row_ids[tid];
    device uint* dst = out_bf2 + ulong(tid) * 128ul;
    if (row_id >= D.row_bounds[D.num_slabs]) {
        for (uint i = 0u; i < 128u; ++i) dst[i] = 0u;
        return;
    }
    uint slab = D.num_slabs - 1u;
    for (uint k = 0u; k < D.num_slabs; ++k) {
        if (row_id < D.row_bounds[k + 1u]) { slab = k; break; }
    }
    if (row_id < D.row_bounds[slab]) {
        for (uint i = 0u; i < 128u; ++i) dst[i] = 0u;
        return;
    }
    const uint rid = row_id - D.row_bounds[slab];
    const device uint*   sign_u32    = reinterpret_cast<const device uint*>(D.sign_slabs[slab]);
    const device uchar*  tans_stream = reinterpret_cast<const device uchar*>(D.stream_slabs[slab]);
    const device ulong*  sb128_off   = reinterpret_cast<const device ulong*>(D.sb128_slabs[slab]);
    const device ushort* u16_delta   = reinterpret_cast<const device ushort*>(D.u16_slabs[slab]);

    const device uchar* p = tans_stream + sb128_off[rid >> 7] + ulong(u16_delta[rid]);
    const uint h24 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    uint st0 = h24 & 0xFFFu;
    uint st1 = (h24 >> 12) & 0xFFFu;
    const device uchar* bs = p + 3u;
    uint bb = p7_np10_read_u32(bs);
    uint nb = 32u, bp = 4u;
    const device uint* sptr = sign_u32 + ulong(rid) * 8ul;

    for (uint w = 0u; w < 8u; ++w) {
        const uint sbits = sptr[w];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint m0 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, D.esc_sym, bs, st0, bb, nb, bp));
            const uint m1 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, D.esc_sym, bs, st1, bb, nb, bp));
            const uint sg0 = ((sbits >> (k * 2u)) & 1u) << 15;
            const uint sg1 = ((sbits >> (k * 2u + 1u)) & 1u) << 15;
            dst[w * 16u + k] = (m0 | sg0) | ((m1 | sg1) << 16);
        }
    }
}

kernel void p7_engram_gather_tans12_2s_par_single(
    const device uint*   row_ids [[buffer(0)]],
    const device uint*   sign_u32 [[buffer(1)]],
    const device uchar*  tans_stream [[buffer(2)]],
    const device ulong*  sb128_off [[buffer(3)]],
    const device ushort* u16_delta [[buffer(4)]],
    const device uint*   tans_lut [[buffer(5)]],
    constant ushort*     mag_bf16 [[buffer(6)]],
    device uint*         out_bf2 [[buffer(7)]],
    constant P7Tans2sParams& P [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 1;
    const uint s_idx = gid & 1u;
    if (out_row >= P.n_total_rows) return;
    const uint rid = row_ids[out_row];
    const device uchar* p = tans_stream + sb128_off[rid >> 7] + ulong(u16_delta[rid]);
    const uint h24 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    uint st = (s_idx == 0u) ? (h24 & 0xFFFu) : ((h24 >> 12) & 0xFFFu);
    const uint boff1 = uint(p[3]) | (uint(p[4]) << 8);
    const uint bit_off = (s_idx == 0u) ? 0u : boff1;
    const device uchar* bs = p + 5u + (bit_off >> 3);
    const uint sb = bit_off & 7u;
    const uint sb_sh = sb & 31u;
    uint bb = p7_np10_read_u32(bs) >> sb_sh;
    uint nb = 32u - sb, bp = 4u;
    const device uint* sptr = sign_u32 + ulong(rid) * 8ul + ulong(s_idx) * 4ul;
    device uint* dst = out_bf2 + ulong(out_row) * 128ul + ulong(s_idx) * 64ul;

    for (uint w = 0u; w < 4u; ++w) {
        const uint sbits = sptr[w];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint m0 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, P.esc_sym, bs, st, bb, nb, bp));
            const uint m1 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, P.esc_sym, bs, st, bb, nb, bp));
            const uint sg0 = ((sbits >> (k * 2u)) & 1u) << 15;
            const uint sg1 = ((sbits >> (k * 2u + 1u)) & 1u) << 15;
            dst[w * 16u + k] = (m0 | sg0) | ((m1 | sg1) << 16);
        }
    }
}

// 6. Multi-slab TB-3 Engram gather kernels (full 384M-row tables split across <= 23 GiB slabs!)
static inline uint p7_tb3_find_slab(constant P7Tb3EngramSlabDesc& D, uint rid, thread uint& out_local_rid) {
    for (uint s = 0u; s < D.num_slabs && s < kTb3MaxEngramSlabs; ++s) {
        if (rid >= D.slab_row_start[s] && rid < D.slab_row_end[s]) {
            out_local_rid = rid - D.slab_row_start[s];
            return s;
        }
    }
    out_local_rid = 0u;
    return kTb3MaxEngramSlabs;
}

kernel void p7_tb3_engram_gather_fp6_e2m3_nz_slabs(
    const device uint* row_ids [[buffer(0)]],
    device bfloat* out_bf16 [[buffer(1)]],
    constant P7Tb3EngramSlabDesc& D [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= D.n_total_rows) return;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    uint lrid = 0u;
    const uint s = p7_tb3_find_slab(D, rid, lrid);
    if (s >= kTb3MaxEngramSlabs || rid >= D.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }
    const device uint* fp6_pk = reinterpret_cast<const device uint*>(D.slab_data0[s]);
    const device uchar* row_sc2 = reinterpret_cast<const device uchar*>(D.slab_data1[s]);
    const uint sc_idx = (uint(row_sc2[ulong(lrid) >> 2ul]) >> ((lrid & 3u) * 2u)) & 3u;
    const float fsc = as_type<float>((D.scale_base_exp + sc_idx) << 23u);
    const device uint* src = fp6_pk + ulong(lrid) * ulong(kTb3Fp6RowU32s) + ulong(lane8) * 6ul;
    p7_tb3_unpack_16x6b_to_bf4<true>(src[0], src[1], src[2], fsc, dst4);
    p7_tb3_unpack_16x6b_to_bf4<true>(src[3], src[4], src[5], fsc, dst4 + 4u);
}

kernel void p7_tb3_engram_gather_fp6_sc127_slabs(
    const device uint* row_ids [[buffer(0)]],
    device bfloat* out_bf16 [[buffer(1)]],
    constant P7Tb3EngramSlabDesc& D [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= D.n_total_rows) return;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    uint lrid = 0u;
    const uint s = p7_tb3_find_slab(D, rid, lrid);
    if (s >= kTb3MaxEngramSlabs || rid >= D.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }
    const device uint* fp6_pk = reinterpret_cast<const device uint*>(D.slab_data0[s]);
    const device uint* src = fp6_pk + ulong(lrid) * ulong(kTb3Fp6RowU32s) + ulong(lane8) * 6ul;
    p7_tb3_unpack_16x6b_to_bf4<false>(src[0], src[1], src[2], 1.0f, dst4);
    p7_tb3_unpack_16x6b_to_bf4<false>(src[3], src[4], src[5], 1.0f, dst4 + 4u);
}

kernel void p7_tb3_engram_gather_q5_g256_slabs(
    const device uint* row_ids [[buffer(0)]],
    device bfloat* out_bf16 [[buffer(1)]],
    constant P7Tb3EngramSlabDesc& D [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= D.n_total_rows) return;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    uint lrid = 0u;
    const uint s = p7_tb3_find_slab(D, rid, lrid);
    if (s >= kTb3MaxEngramSlabs || rid >= D.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }
    const device uint* q5_pk = reinterpret_cast<const device uint*>(D.slab_data0[s]);
    const device bfloat* sb_bf16 = reinterpret_cast<const device bfloat*>(D.slab_data1[s]);
    const float sc = float(sb_bf16[ulong(lrid) * 2ul + 0ul]);
    const float bi = float(sb_bf16[ulong(lrid) * 2ul + 1ul]);
    const device uint* src = q5_pk + ulong(lrid) * ulong(kTb3Q5G256CodeU32s) + ulong(lane8) * 5ul;
    const uint w0 = src[0], w1 = src[1], w2 = src[2], w3 = src[3], w4 = src[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 8u; ++q) {
        const uint b = q * 4u;
        dst4[q] = bfloat4(
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 0u)), sc, bi)),
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 1u)), sc, bi)),
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 2u)), sc, bi)),
            bfloat(fma(float(p7_tb3_extract_5b(w0, w1, w2, w3, w4, b + 3u)), sc, bi)));
    }
}

kernel void p7_tb3_engram_gather_q4_g64_slabs(
    const device uint* row_ids [[buffer(0)]],
    device bfloat* out_bf16 [[buffer(1)]],
    constant P7Tb3EngramSlabDesc& D [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= D.n_total_rows) return;
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul);
    const uint rid = row_ids[out_row];
    uint lrid = 0u;
    const uint s = p7_tb3_find_slab(D, rid, lrid);
    if (s >= kTb3MaxEngramSlabs || rid >= D.num_rows_tbl) {
        #pragma clang loop unroll(full)
        for (uint q = 0u; q < 8u; ++q) dst4[q] = bfloat4(bfloat(0.0f));
        return;
    }
    const device uint* q4_pk = reinterpret_cast<const device uint*>(D.slab_data0[s]);
    const device bfloat* sb_bf16 = reinterpret_cast<const device bfloat*>(D.slab_data1[s]);
    const uint grp = lane8 >> 1u;
    const float sc = float(sb_bf16[ulong(lrid) * 8ul + ulong(grp) * 2ul + 0ul]);
    const float bi = float(sb_bf16[ulong(lrid) * 8ul + ulong(grp) * 2ul + 1ul]);
    const device uint* src = q4_pk + ulong(lrid) * ulong(kTb3Q4G64CodeU32s) + ulong(lane8) * 4ul;
    #pragma clang loop unroll(full)
    for (uint w = 0u; w < 4u; ++w) {
        const uint word = src[w];
        dst4[w * 2u + 0u] = bfloat4(
            bfloat(fma(float((word >> 0u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 4u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 8u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 12u) & 0xFu), sc, bi)));
        dst4[w * 2u + 1u] = bfloat4(
            bfloat(fma(float((word >> 16u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 20u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 24u) & 0xFu), sc, bi)),
            bfloat(fma(float((word >> 28u) & 0xFu), sc, bi)));
    }
}

kernel void p7_tb3_engram_gather_m5eng_pq_slabs(
    const device uint* row_ids [[buffer(0)]],
    device bfloat* out_bf16 [[buffer(1)]],
    constant P7Tb3EngramSlabDesc& D [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 3u;
    const uint lane8   = gid & 7u;
    if (out_row >= D.n_total_rows) return;
    device bfloat* dst = out_bf16 + ulong(out_row) * 256ul + ulong(lane8) * 32ul;
    const uint rid = row_ids[out_row];
    uint lrid = 0u;
    const uint s = p7_tb3_find_slab(D, rid, lrid);
    if (s >= kTb3MaxEngramSlabs || rid >= D.num_rows_tbl ||
        (D.pq_stage0_nsub != 8u && D.pq_stage0_nsub != 16u)) {
        for (uint i = 0u; i < 32u; ++i) dst[i] = bfloat(0.0f);
        return;
    }
    const device uchar* pq_codes = reinterpret_cast<const device uchar*>(D.slab_data0[s]);
    const device bfloat* cb0_bf16 = reinterpret_cast<const device bfloat*>(D.slab_data1[s]);
    const device bfloat* cb1_bf16 = (D.slab_cb1 != 0ull)
        ? reinterpret_cast<const device bfloat*>(D.slab_cb1)
        : nullptr;
    const device uchar* cr = pq_codes + ulong(lrid) * ulong(D.pq_code_bytes);
    const uint d0 = kTb3EngramRowDim / D.pq_stage0_nsub;
    const bool has_s1 = (D.pq_stage1_nsub > 0u && cb1_bf16 != nullptr);
    const uint c1 = has_s1 ? uint(cr[D.pq_stage0_nsub + lane8]) : 0u;
    const device bfloat* p1 = has_s1
        ? (cb1_bf16 + (ulong(lane8) * ulong(kTb3PqCentroids) + ulong(c1)) * 32ul)
        : nullptr;
    if (d0 == 32u) {
        const uint c0 = uint(cr[lane8]);
        const device bfloat* p0 = cb0_bf16 + (ulong(lane8) * ulong(kTb3PqCentroids) + ulong(c0)) * 32ul;
        for (uint i = 0u; i < 32u; ++i) {
            float v = float(p0[i]);
            if (has_s1) v += float(p1[i]);
            dst[i] = bfloat(v);
        }
    } else {
        const uint s0a = (lane8 * 32u) >> 4u;
        const uint s0b = s0a + 1u;
        const uint ca = uint(cr[s0a]);
        const uint cb = uint(cr[s0b]);
        const device bfloat* pa = cb0_bf16 + (ulong(s0a) * ulong(kTb3PqCentroids) + ulong(ca)) * 16ul;
        const device bfloat* pb = cb0_bf16 + (ulong(s0b) * ulong(kTb3PqCentroids) + ulong(cb)) * 16ul;
        for (uint i = 0u; i < 16u; ++i) {
            float va = float(pa[i]);
            float vb = float(pb[i]);
            if (has_s1) {
                va += float(p1[i]);
                vb += float(p1[16u + i]);
            }
            dst[i]       = bfloat(va);
            dst[16u + i] = bfloat(vb);
        }
    }
}

kernel void p7_engram_gather_tans12_2s_par_multislab(
    const device uint*   row_ids [[buffer(0)]],
    const device uint*   tans_lut [[buffer(1)]],
    constant ushort*     mag_bf16 [[buffer(2)]],
    device uint*         out_bf2 [[buffer(3)]],
    constant P7Tans2sMultiSlabDesc& D [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 1;
    const uint s_idx = gid & 1u;
    if (out_row >= D.n_total_rows || D.num_slabs == 0u || D.num_slabs > 7u) return;
    const uint row_id = row_ids[out_row];
    device uint* dst = out_bf2 + ulong(out_row) * 128ul + ulong(s_idx) * 64ul;
    if (row_id >= D.row_bounds[D.num_slabs]) {
        for (uint i = 0u; i < 64u; ++i) dst[i] = 0u;
        return;
    }
    uint slab = D.num_slabs - 1u;
    for (uint k = 0u; k < D.num_slabs; ++k) {
        if (row_id < D.row_bounds[k + 1u]) { slab = k; break; }
    }
    if (row_id < D.row_bounds[slab]) {
        for (uint i = 0u; i < 64u; ++i) dst[i] = 0u;
        return;
    }
    const uint rid = row_id - D.row_bounds[slab];
    const device uint*   sign_u32    = reinterpret_cast<const device uint*>(D.sign_slabs[slab]);
    const device uchar*  tans_stream = reinterpret_cast<const device uchar*>(D.stream_slabs[slab]);
    const device ulong*  sb128_off   = reinterpret_cast<const device ulong*>(D.sb128_slabs[slab]);
    const device ushort* u16_delta   = reinterpret_cast<const device ushort*>(D.u16_slabs[slab]);

    const device uchar* p = tans_stream + sb128_off[rid >> 7] + ulong(u16_delta[rid]);
    const uint h24 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    uint st = (s_idx == 0u) ? (h24 & 0xFFFu) : ((h24 >> 12) & 0xFFFu);
    const uint boff1 = uint(p[3]) | (uint(p[4]) << 8);
    const uint bit_off = (s_idx == 0u) ? 0u : boff1;
    const device uchar* bs = p + 5u + (bit_off >> 3);
    const uint sb = bit_off & 7u;
    const uint sb_sh = sb & 31u;
    uint bb = p7_np10_read_u32(bs) >> sb_sh;
    uint nb = 32u - sb, bp = 4u;
    const device uint* sptr = sign_u32 + ulong(rid) * 8ul + ulong(s_idx) * 4ul;

    for (uint w = 0u; w < 4u; ++w) {
        const uint sbits = sptr[w];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 16u; ++k) {
            const uint m0 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, D.esc_sym, bs, st, bb, nb, bp));
            const uint m1 = uint(p7_tans12_dec_one_u32(tans_lut, mag_bf16, D.esc_sym, bs, st, bb, nb, bp));
            const uint sg0 = ((sbits >> (k * 2u)) & 1u) << 15;
            const uint sg1 = ((sbits >> (k * 2u + 1u)) & 1u) << 15;
            dst[w * 16u + k] = (m0 | sg0) | ((m1 | sg1) << 16);
        }
    }
}

// 32-stream Huff8 embed_tokens decoder: 31x u8 lengths + native simd_prefix_exclusive_sum
// + u64 row_off_f bit-63 wide_hdr (31x u16) fail-safe escape (ZERO TG barriers, ZERO alloca!)
kernel void p7_embed_gather_huff8_u8len(
    const device int* token_ids [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* huff_stream [[buffer(2)]],
    const device ulong* row_off_f [[buffer(3)]],
    constant ushort* huff_lut [[buffer(4)]],
    device bfloat* out_bf [[buffer(5)]],
    constant P7Huff8EmbedParams& P [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    if (tgid >= P.M) return;
    const int raw = token_ids[tgid];
    const uint row = (raw >= 0 && uint(raw) < P.N) ? uint(raw) : 0u;
    const ulong rof = row_off_f[row];
    const bool wide_hdr = (rof >> 63) != 0ul;
    const device uchar* rp = huff_stream + (rof & 0x7FFFFFFFFFFFFFFFul);

    uint my_len = 0u;
    const device uchar* payload = rp + (wide_hdr ? 62u : 31u);
    if (lane < 31u) {
        my_len = wide_hdr
            ? (uint(rp[lane * 2u]) | (uint(rp[lane * 2u + 1u]) << 8))
            : uint(rp[lane]);
    }
    const uint my_off = simd_prefix_exclusive_sum(my_len);
    const device uchar* bs = payload + my_off;

    uint bb = (uint(bs[0]) << 24) | (uint(bs[1]) << 16) | (uint(bs[2]) << 8) | uint(bs[3]);
    uint bp = 4u;
    int avail = 32;

    const uint c0 = lane * 160u;
    const device uchar* sm = sm_u8 + ulong(row) * 5120ul + ulong(c0);
    device bfloat* dst = out_bf + ulong(tgid) * 5120ul + ulong(c0);

    for (uint i = 0u; i < 160u; ++i) {
        if (avail < 16) {
            bb |= (uint(bs[bp++]) << uint(24 - avail));
            avail += 8;
            bb |= (uint(bs[bp++]) << uint(24 - avail));
            avail += 8;
        }
        const uint peek = bb >> 24;
        const uint entry = uint(huff_lut[peek]);
        const uint clen = (entry >> 8) & 0xFu;
        bb <<= (clen & 15u);
        avail -= int(clen);
        uint exp8 = entry & 0xFFu;
        if ((entry & 0x1000u) != 0u) {
            if (avail < 8) {
                bb |= (uint(bs[bp++]) << uint(24 - avail));
                avail += 8;
            }
            exp8 = bb >> 24;
            bb <<= 8;
            avail -= 8;
        }
        const uint s = uint(sm[i]);
        const ushort bf = ushort(((s & 0x80u) << 8) | (exp8 << 7) | (s & 0x7Fu));
        dst[i] = as_type<bfloat>(bf);
    }
}

// W0-D4-4 GATED FP6_E2M3_nz_03125 / nz_0625_MSE (192.25 B/row, 2-CL, 4T/row, bfloat2 store!)
kernel void p7_engram_gather_fp6_e2m3_nz_single(
    const device uint*  row_ids [[buffer(0)]],
    const device uchar* pk6 [[buffer(1)]],
    const device uchar* sc2b [[buffer(2)]],
    constant ushort*    mag_bf16_lut128 [[buffer(3)]], // [4 * 32] exact BF16 magnitudes (bit15==0)
    device uint*        out_bf2 [[buffer(4)]],
    constant P7Fp6NzParams& P [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 2;
    const uint s_idx = gid & 3u;
    if (out_row >= P.n_total_rows) return;
    const uint rid = row_ids[out_row];
    const uint s2 = (uint(sc2b[rid >> 2]) >> ((rid & 3u) * 2u)) & 3u;
    const constant ushort* lut = mag_bf16_lut128 + s2 * 32u;
    const device uchar* p = pk6 + ulong(rid) * 192ul + ulong(s_idx) * 48ul;
    device uint* dst = out_bf2 + ulong(out_row) * 128ul + ulong(s_idx) * 32ul;

    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 16u; ++g) {
        const uint b0 = uint(p[g * 3u + 0u]);
        const uint b1 = uint(p[g * 3u + 1u]);
        const uint b2 = uint(p[g * 3u + 2u]);
        const uint c0 = b0 & 0x3Fu;
        const uint c1 = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
        const uint c2 = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
        const uint c3 = (b2 >> 2) & 0x3Fu;
        const uint w0 = uint(lut[c0 & 31u]) | ((c0 & 32u) << 10);
        const uint w1 = uint(lut[c1 & 31u]) | ((c1 & 32u) << 10);
        const uint w2 = uint(lut[c2 & 31u]) | ((c2 & 32u) << 10);
        const uint w3 = uint(lut[c3 & 31u]) | ((c3 & 32u) << 10);
        dst[g * 2u + 0u] = w0 | (w1 << 16);
        dst[g * 2u + 1u] = w2 | (w3 << 16);
    }
}

kernel void p7_engram_gather_fp6_e2m3_nz_multislab(
    const device uint* row_ids [[buffer(0)]],
    constant ushort*   mag_bf16_lut128 [[buffer(1)]],
    device uint*       out_bf2 [[buffer(2)]],
    constant P7Fp6NzMultiSlabDesc& D [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint out_row = gid >> 2;
    const uint s_idx = gid & 3u;
    if (out_row >= D.n_total_rows || D.num_slabs == 0u || D.num_slabs > 7u) return;
    const uint row_id = row_ids[out_row];
    device uint* dst = out_bf2 + ulong(out_row) * 128ul + ulong(s_idx) * 32ul;
    if (row_id >= D.row_bounds[D.num_slabs]) {
        for (uint i = 0u; i < 32u; ++i) dst[i] = 0u;
        return;
    }
    uint slab = D.num_slabs - 1u;
    for (uint k = 0u; k < D.num_slabs; ++k) {
        if (row_id < D.row_bounds[k + 1u]) { slab = k; break; }
    }
    if (row_id < D.row_bounds[slab]) {
        for (uint i = 0u; i < 32u; ++i) dst[i] = 0u;
        return;
    }
    const uint rid = row_id - D.row_bounds[slab];
    const device uchar* pk6  = reinterpret_cast<const device uchar*>(D.pk6_slabs[slab]);
    const device uchar* sc2b = reinterpret_cast<const device uchar*>(D.sc2b_slabs[slab]);
    const uint s2 = (uint(sc2b[rid >> 2]) >> ((rid & 3u) * 2u)) & 3u;
    const constant ushort* lut = mag_bf16_lut128 + s2 * 32u;
    const device uchar* p = pk6 + ulong(rid) * 192ul + ulong(s_idx) * 48ul;

    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 16u; ++g) {
        const uint b0 = uint(p[g * 3u + 0u]);
        const uint b1 = uint(p[g * 3u + 1u]);
        const uint b2 = uint(p[g * 3u + 2u]);
        const uint c0 = b0 & 0x3Fu;
        const uint c1 = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
        const uint c2 = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
        const uint c3 = (b2 >> 2) & 0x3Fu;
        const uint w0 = uint(lut[c0 & 31u]) | ((c0 & 32u) << 10);
        const uint w1 = uint(lut[c1 & 31u]) | ((c1 & 32u) << 10);
        const uint w2 = uint(lut[c2 & 31u]) | ((c2 & 32u) << 10);
        const uint w3 = uint(lut[c3 & 31u]) | ((c3 & 32u) << 10);
        dst[g * 2u + 0u] = w0 | (w1 << 16);
        dst[g * 2u + 1u] = w2 | (w3 << 16);
    }
}

// 5B. UP1-P02 / UP2-P5 W4: Vectorized 256-thr bfloat4 _engram_gate_add (D == 5120)
//     - Exact 32-SG canonical FP32 reduction tree (0-ULP bit-exact with 1024-thr p7_engram_gate_add!)
//     - vec<bfloat, 4> xr[5] register cache (half GPR pressure vs float4 xr[5])
//     - Factored inv_x * inv_k hoisted outside loop (0 redundant muls)
//     - Exact live NaN sign parity ((dot > 0.0f) ? mag : -mag -> -0.001f on NaN)
//     - Strict D == 5120 guard (caller falls back to p7_engram_gate_add otherwise)
// ============================================================================
static inline float p7_reduce_canon_sg32_from_f4(float4 v) {
    // Exact bottom-up 32-lane Apple Silicon (AGX3) simd_sum tree across 8 threads x 4 lanes:
    //   (v.x + v.y) + (v.z + v.w) == canonical xor 1 + xor 2
    //   shuffle_xor(1, 2, 4)      == canonical xor 4 + xor 8 + xor 16
    float s = (v.x + v.y) + (v.z + v.w);
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    return s;
}

kernel void p7_engram_gate_add_256t_vec4(
    const device bfloat* h [[buffer(0)]],         // [M, HC, 5120]
    const device bfloat* kv [[buffer(1)]],        // [M, (HC + 1) * 5120]
    const device bfloat* qw [[buffer(2)]],        // [HC, 5120]
    const device bfloat* kw [[buffer(3)]],        // [HC, 5120]
    const device uchar* image_mask [[buffer(4)]], // [M]
    device bfloat* out [[buffer(5)]],             // [M, HC, 5120]
    constant P7EngramGateParams& P [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    if (P.dim != kDim) return;
    const uint row_hc = tgid.y;
    if (row_hc >= P.M * P.hc_mult) return;
    const uint row = row_hc / P.hc_mult;
    const uint hc  = row_hc % P.hc_mult;
    constexpr uint D = kDim;
    const float inv_dim = 1.0f / float(P.dim);
    const float rsqrt_dim = rsqrt(float(P.dim));

    const device vec<bfloat, 4>* hp4  = reinterpret_cast<const device vec<bfloat, 4>*>(h  + ulong(row_hc) * ulong(D));
    const device vec<bfloat, 4>* kp4  = reinterpret_cast<const device vec<bfloat, 4>*>(kv + ulong(row) * ulong((P.hc_mult + 1u) * D) + ulong(hc) * ulong(D));
    const device vec<bfloat, 4>* vp4  = reinterpret_cast<const device vec<bfloat, 4>*>(kv + ulong(row) * ulong((P.hc_mult + 1u) * D) + ulong(P.hc_mult) * ulong(D));
    const device vec<bfloat, 4>* qwp4 = reinterpret_cast<const device vec<bfloat, 4>*>(qw + ulong(hc) * ulong(D));
    const device vec<bfloat, 4>* kwp4 = reinterpret_cast<const device vec<bfloat, 4>*>(kw + ulong(hc) * ulong(D));
    device vec<bfloat, 4>* op4        = reinterpret_cast<device vec<bfloat, 4>*>(out + ulong(row_hc) * ulong(D));
    const bool is_masked = ((P.has_image_mask & 1u) != 0u) && (image_mask[row] != 0u);
    if (is_masked) {
        if (out != h) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 5; ++i) {
                const uint dv = uint(i) * 256u + tid;
                op4[dv] = hp4[dv];
            }
        }
        return;
    }

    // Thread tid owns 4 consecutive canonical threads {4*tid + 0..3} across all 5 passes
    // (dv = i * 256 + tid => scalar indices i * 1024 + 4*tid + {0..3}).
    // Keeping 4 independent FP32 lanes in float4 reproduces each canonical thread's
    // 5-term sequential FMA sum bit-for-bit.
    vec<bfloat, 4> xr[5];
    float4 s_xx  = float4(0.0f);
    float4 s_kk  = float4(0.0f);
    float4 s_dot = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 5; ++i) {
        const uint dv = uint(i) * 256u + tid;
        const vec<bfloat, 4> xbf = hp4[dv];
        const float4 xv  = float4(xbf);
        const float4 kvv = float4(kp4[dv]);
        const float4 wv  = float4(qwp4[dv]) * float4(kwp4[dv]);
        xr[i] = xbf;
        s_xx  = fma(xv, xv, s_xx);
        s_kk  = fma(kvv, kvv, s_kk);
        s_dot = fma(xv * wv, kvv, s_dot);
    }

    // Each 32-lane SG covers 4 canonical SGs (8 threads x 4 lanes = 32 canonical lanes per group):
    //   canon_sg = sg * 4 + (lane >> 3), reduced in exact canonical bottom-up tree order.
    threadgroup float tg_xx[32], tg_kk[32], tg_dot[32], tg_gate[1];
    const float sx = p7_reduce_canon_sg32_from_f4(s_xx);
    const float sk = p7_reduce_canon_sg32_from_f4(s_kk);
    const float sd = p7_reduce_canon_sg32_from_f4(s_dot);
    if ((lane & 7u) == 0u) {
        const uint canon_sg = sg * 4u + (lane >> 3u);
        tg_xx[canon_sg]  = sx;
        tg_kk[canon_sg]  = sk;
        tg_dot[canon_sg] = sd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float xx = simd_sum(tg_xx[lane]);
        const float kk = simd_sum(tg_kk[lane]);
        const float dd = simd_sum(tg_dot[lane]);
        if (lane == 0u) {
            const float inv_x = rsqrt(xx * inv_dim + P.eps);
            const float inv_k = rsqrt(kk * inv_dim + P.eps);
            const float dot = dd * (inv_x * inv_k) * rsqrt_dim;
            float g;
            if (dot == 0.0f) {
                g = 1.0f / (1.0f + exp(-0.001f));
            } else {
                const float mag = sqrt(max(abs(dot), 1e-6f));
                const float signed_mag = (dot > 0.0f) ? mag : -mag;
                g = 1.0f / (1.0f + exp(-signed_mag));
            }
            tg_gate[0] = g;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = tg_gate[0];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 5; ++i) {
        const uint dv = uint(i) * 256u + tid;
        const float4 xv = float4(xr[i]);
        const float4 vv = float4(vp4[dv]);
        op4[dv] = vec<bfloat, 4>(
            bfloat(fma(gate, vv.x, xv.x)),
            bfloat(fma(gate, vv.y, xv.y)),
            bfloat(fma(gate, vv.z, xv.z)),
            bfloat(fma(gate, vv.w, xv.w)));
    }
}

// ============================================================================
// 5C. UP2-P5 W4: Split-D=4 (16..128 TGs <= 160 persistent cap!) for M <= 8, D == 5120
//     Per-row_hc coherent scratch stride = 96 floats (384 B = 3 x 128 B CLs):
//       CL 0 [0..15]:  4 x float4 partial (xx, kk, dd, 0)
//       CL 1 [32]:     atomic_uint arrive_cnt
//       CL 2 [64]:     atomic_uint bar_sense (entry-loaded local_sense — wrap-safe!)
// ============================================================================
kernel void p7_engram_gate_add_256t_vec4_splitd(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* kv [[buffer(1)]],
    const device bfloat* qw [[buffer(2)]],
    const device bfloat* kw [[buffer(3)]],
    const device uchar* image_mask [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant P7EngramGateParams& P [[buffer(6)]],
    device coherent(device) float* scratch [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr uint SPLIT_D = 4u;
    constexpr uint D = kDim;
    constexpr uint CHUNK_V4 = (D >> 2) / SPLIT_D; // 320 bfloat4 per split
    constexpr float inv_dim = 1.0f / float(D);
    if (P.dim != D || P.M > 8u || tgid.x >= SPLIT_D) return;
    const uint row_hc = tgid.y;
    if (row_hc >= P.M * P.hc_mult) return;
    const uint split_id = tgid.x;
    const uint row = row_hc / P.hc_mult;
    const uint hc  = row_hc % P.hc_mult;
    const float rsqrt_dim = rsqrt(float(D));

    const device vec<bfloat, 4>* hp4  = reinterpret_cast<const device vec<bfloat, 4>*>(h  + ulong(row_hc) * ulong(D));
    const device vec<bfloat, 4>* kp4  = reinterpret_cast<const device vec<bfloat, 4>*>(kv + ulong(row) * ulong((P.hc_mult + 1u) * D) + ulong(hc) * ulong(D));
    const device vec<bfloat, 4>* vp4  = reinterpret_cast<const device vec<bfloat, 4>*>(kv + ulong(row) * ulong((P.hc_mult + 1u) * D) + ulong(P.hc_mult) * ulong(D));
    const device vec<bfloat, 4>* qwp4 = reinterpret_cast<const device vec<bfloat, 4>*>(qw + ulong(hc) * ulong(D));
    const device vec<bfloat, 4>* kwp4 = reinterpret_cast<const device vec<bfloat, 4>*>(kw + ulong(hc) * ulong(D));
    device vec<bfloat, 4>* op4        = reinterpret_cast<device vec<bfloat, 4>*>(out + ulong(row_hc) * ulong(D));
    const bool is_masked = (P.has_image_mask != 0u) && (image_mask[row] != 0u);
    const uint base_v4 = split_id * CHUNK_V4;
    const uint dv0 = base_v4 + tid;
    const bool has_1 = (tid < (CHUNK_V4 - 256u)); // 64 threads handle 2nd bfloat4
    const uint dv1 = base_v4 + 256u + tid;
    if (is_masked) {
        if (out != h) {
            op4[dv0] = hp4[dv0];
            if (has_1) op4[dv1] = hp4[dv1];
        }
        return;
    }

    device coherent(device) float* row_sc = scratch + ulong(row_hc) * 96ul;
    device coherent(device) atomic_uint* cnt_ptr =
        reinterpret_cast<device coherent(device) atomic_uint*>(row_sc + 32u);
    device coherent(device) atomic_uint* sense_ptr =
        reinterpret_cast<device coherent(device) atomic_uint*>(row_sc + 64u);

    threadgroup float tg_xx[8], tg_kk[8], tg_dot[8], tg_gate[1];
    threadgroup uint tg_sense[1];
    if (tid == 0u) {
        tg_sense[0] = atomic_load_explicit(sense_ptr, memory_order_acquire, mem_flags::mem_device);
    }

    float4 xr0 = float4(hp4[dv0]);
    float4 kv0 = float4(kp4[dv0]);
    float4 w0  = float4(qwp4[dv0]) * float4(kwp4[dv0]);
    float4 xw0 = xr0 * w0;
    float s_xx  = fma(xr0.x, xr0.x, fma(xr0.y, xr0.y, fma(xr0.z, xr0.z, xr0.w * xr0.w)));
    float s_kk  = fma(kv0.x, kv0.x, fma(kv0.y, kv0.y, fma(kv0.z, kv0.z, kv0.w * kv0.w)));
    float s_dot = fma(xw0.x, kv0.x, fma(xw0.y, kv0.y, fma(xw0.z, kv0.z, xw0.w * kv0.w)));

    float4 xr1 = float4(0.0f);
    if (has_1) {
        xr1 = float4(hp4[dv1]);
        const float4 kv1 = float4(kp4[dv1]);
        const float4 w1  = float4(qwp4[dv1]) * float4(kwp4[dv1]);
        const float4 xw1 = xr1 * w1;
        s_xx  = fma(xr1.x, xr1.x, fma(xr1.y, xr1.y, fma(xr1.z, xr1.z, fma(xr1.w, xr1.w, s_xx))));
        s_kk  = fma(kv1.x, kv1.x, fma(kv1.y, kv1.y, fma(kv1.z, kv1.z, fma(kv1.w, kv1.w, s_kk))));
        s_dot = fma(xw1.x, kv1.x, fma(xw1.y, kv1.y, fma(xw1.z, kv1.z, fma(xw1.w, kv1.w, s_dot))));
    }

    const float sx = simd_sum(s_xx);
    const float sk = simd_sum(s_kk);
    const float sd = simd_sum(s_dot);
    if (lane == 0u) {
        tg_xx[sg] = sx; tg_kk[sg] = sk; tg_dot[sg] = sd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float xx_l = simd_sum((lane < 8u) ? tg_xx[lane] : 0.0f);
        const float kk_l = simd_sum((lane < 8u) ? tg_kk[lane] : 0.0f);
        const float dd_l = simd_sum((lane < 8u) ? tg_dot[lane] : 0.0f);
        if (lane == 0u) {
            row_sc[split_id * 4u + 0u] = xx_l;
            row_sc[split_id * 4u + 1u] = kk_l;
            row_sc[split_id * 4u + 2u] = dd_l;
        }
    }
    // Release partial writes to device scope before sense-flipping grid barrier
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint prev_sense = tg_sense[0];
        const uint prev = atomic_fetch_add_explicit(cnt_ptr, 1u, memory_order_acq_rel, mem_flags::mem_device);
        if (prev == (SPLIT_D - 1u)) {
            atomic_store_explicit(cnt_ptr, 0u, memory_order_relaxed, mem_flags::mem_device);
            atomic_store_explicit(sense_ptr, prev_sense ^ 1u, memory_order_release, mem_flags::mem_device);
        } else {
            while (atomic_load_explicit(sense_ptr, memory_order_acquire, mem_flags::mem_device) == prev_sense) {
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float xx = (row_sc[0] + row_sc[4]) + (row_sc[8] + row_sc[12]);
        const float kk = (row_sc[1] + row_sc[5]) + (row_sc[9] + row_sc[13]);
        const float dd = (row_sc[2] + row_sc[6]) + (row_sc[10] + row_sc[14]);
        const float inv_x = rsqrt(xx * inv_dim + P.eps);
        const float inv_k = rsqrt(kk * inv_dim + P.eps);
        const float dot = dd * (inv_x * inv_k) * rsqrt_dim;
        float g;
        if (dot == 0.0f) {
            g = 1.0f / (1.0f + exp(-0.001f));
        } else {
            const float mag = sqrt(max(abs(dot), 1e-6f));
            const float signed_mag = (dot > 0.0f) ? mag : -mag;
            g = 1.0f / (1.0f + exp(-signed_mag));
        }
        tg_gate[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = tg_gate[0];
    const float4 vv0 = float4(vp4[dv0]);
    op4[dv0] = vec<bfloat, 4>(
        bfloat(fma(gate, vv0.x, xr0.x)),
        bfloat(fma(gate, vv0.y, xr0.y)),
        bfloat(fma(gate, vv0.z, xr0.z)),
        bfloat(fma(gate, vv0.w, xr0.w)));
    if (has_1) {
        const float4 vv1 = float4(vp4[dv1]);
        op4[dv1] = vec<bfloat, 4>(
            bfloat(fma(gate, vv1.x, xr1.x)),
            bfloat(fma(gate, vv1.y, xr1.y)),
            bfloat(fma(gate, vv1.z, xr1.z)),
            bfloat(fma(gate, vv1.w, xr1.w)));
    }
}

// ============================================================================
// UP5-P2: PURE-INTEGER RNE _dram_bf16 TWINS FOR WAVE 33E (0 native bfloat arith, mlx#4603!)
//   All math executes strictly in FP32 float; outputs pack via integer RNE up5_f32_to_bf16_rne_bits().
//   Saves 2x DRAM write bandwidth & aliases live Set 24 logits_fp32 (0.00 MiB extra RAM @ M=512!).
// ============================================================================

kernel void p7_head_sz12_gemv_var_dram_bf16(
    const device uint16_t* X_bits [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* row_esc_off [[buffer(3)]],
    const device ushort* esc_pos [[buffer(4)]],
    const device uint16_t* esc_bf_bits [[buffer(5)]],
    device uint16_t* Y_bf16_bits [[buffer(6)]],
    constant P7HeadParams& P [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    const uint r0 = (tgid * 8u + sg) * 2u;
    if (r0 >= P.N) return;
    const uint r1 = min(r0 + 1u, P.N - 1u);
    const uint B = min(P.B, 16u);
    const uint exp_base = P.exp_base;

    const device uchar* smp0 = sm_u8 + ulong(r0) * ulong(P.K);
    const device uchar* smp1 = sm_u8 + ulong(r1) * ulong(P.K);
    const device uchar* e4p0 = exp4_pk + ulong(r0) * ulong(P.K >> 1);
    const device uchar* e4p1 = exp4_pk + ulong(r1) * ulong(P.K >> 1);

    float acc0[16];
    float acc1[16];
    for (uint b = 0u; b < B; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    for (uint k = lane * 16u; k < P.K; k += 512u) {
        const uint4 sm0 = *(const device uint4*)(smp0 + k);
        const uint2 ep0 = *(const device uint2*)(e4p0 + (k >> 1));
        const uint4 sm1 = *(const device uint4*)(smp1 + k);
        const uint2 ep1 = *(const device uint2*)(e4p1 + (k >> 1));

        uint s0a[4] = {sm0.x, sm0.y, sm0.z, sm0.w};
        uint e0a[2] = {ep0.x, ep0.y};
        uint s1a[4] = {sm1.x, sm1.y, sm1.z, sm1.w};
        uint e1a[2] = {ep1.x, ep1.y};

        float w0[16], w1[16];
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const uint sm4_0 = s0a[g];
            const uint e4_0  = (e0a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
            const uint sm4_1 = s1a[g];
            const uint e4_1  = (e1a[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint c0 = (e4_0 >> (j * 4)) & 0xFu;
                const uint s0 = (sm4_0 >> (j * 8)) & 0xFFu;
                const uint16_t b0 = (c0 == 15u)
                    ? uint16_t(0u)
                    : uint16_t(((s0 & 0x80u) << 8) | ((exp_base + c0) << 7) | (s0 & 0x7Fu));
                w0[g * 4 + j] = up5_bf16_bits_to_f32(b0);

                const uint c1 = (e4_1 >> (j * 4)) & 0xFu;
                const uint s1 = (sm4_1 >> (j * 8)) & 0xFFu;
                const uint16_t b1 = (c1 == 15u)
                    ? uint16_t(0u)
                    : uint16_t(((s1 & 0x80u) << 8) | ((exp_base + c1) << 7) | (s1 & 0x7Fu));
                w1[g * 4 + j] = up5_bf16_bits_to_f32(b1);
            }
        }

        for (uint b = 0u; b < B; ++b) {
            const device uint16_t* xp = X_bits + ulong(b) * ulong(P.K) + k;
            const uint4 x0 = *(const device uint4*)(xp);
            const uint4 x1 = *(const device uint4*)(xp + 8u);
            const uint xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                const float fx0 = up5_bf16_bits_to_f32(uint16_t(xa[g] & 0xFFFFu));
                const float fx1 = up5_bf16_bits_to_f32(uint16_t(xa[g] >> 16));
                acc0[b] = fma(fx0, w0[g * 2],     acc0[b]);
                acc0[b] = fma(fx1, w0[g * 2 + 1], acc0[b]);
                acc1[b] = fma(fx0, w1[g * 2],     acc1[b]);
                acc1[b] = fma(fx1, w1[g * 2 + 1], acc1[b]);
            }
        }
    }

    // Exact sparse escape patch (pure integer bit-to-FP32 widen, zero bfloat arithmetic)
    {
        const uint es = row_esc_off[r0];
        const uint ee = row_esc_off[r0 + 1u];
        for (uint e = es + lane; e < ee; e += 32u) {
            const uint pos = uint(esc_pos[e]);
            const float ew = up5_bf16_bits_to_f32(esc_bf_bits[e]);
            for (uint b = 0u; b < B; ++b) {
                acc0[b] = fma(up5_bf16_bits_to_f32(X_bits[ulong(b) * ulong(P.K) + pos]), ew, acc0[b]);
            }
        }
    }
    if (r0 + 1u < P.N) {
        const uint es = row_esc_off[r1];
        const uint ee = row_esc_off[r1 + 1u];
        for (uint e = es + lane; e < ee; e += 32u) {
            const uint pos = uint(esc_pos[e]);
            const float ew = up5_bf16_bits_to_f32(esc_bf_bits[e]);
            for (uint b = 0u; b < B; ++b) {
                acc1[b] = fma(up5_bf16_bits_to_f32(X_bits[ulong(b) * ulong(P.K) + pos]), ew, acc1[b]);
            }
        }
    }

    for (uint b = 0u; b < B; ++b) {
        acc0[b] = simd_sum(acc0[b]);
        acc1[b] = simd_sum(acc1[b]);
        if (lane == 0u) {
            Y_bf16_bits[ulong(b) * ulong(P.N) + r0] = up5_f32_to_bf16_rne_bits(acc0[b]);
            if (r0 + 1u < P.N) {
                Y_bf16_bits[ulong(b) * ulong(P.N) + r1] = up5_f32_to_bf16_rne_bits(acc1[b]);
            }
        }
    }
}

static inline void p7_store_64x64_bf16_rne(
    const threadgroup float* Ys,
    device uint16_t* Y_bf16_bits,
    int m_base,
    int n0,
    uint tid,
    constant P7HeadParams& P)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 256 threads x 16 elems = 4096 elems = 64 x 64
    for (uint i = tid; i < 64u * 64u; i += 256u) {
        const uint r_loc = i >> 6;
        const uint c_loc = i & 63u;
        const uint r_g = uint(m_base) + r_loc;
        const uint c_g = uint(n0) + c_loc;
        if (r_g < P.B && c_g < P.N) {
            Y_bf16_bits[ulong(r_g) * ulong(P.N) + ulong(c_g)] = up5_f32_to_bf16_rne_bits(Ys[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 16 KiB exact TGMem BM64x64 MT=4 (handles up to 256 rows/pass, 2x DRAM write cut, RNE BF16 bits!)
template <int ITERS>
static inline void p7_sz12_bm64_8sg_dram_bf16_impl(
    device bfloat* X,
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint* tile_esc_off,
    const device uint* tile_esc_val,
    device uint16_t* Y_bf16_bits,
    constant P7HeadParams& P,
    threadgroup P7TgMem16K& smem,
    uint tgid_x,
    uint tid)
{
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.w.Ws1, extents<int, BK, BN>());
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.Ys, extents<int, BN, BM>());

    const int n0 = int(tgid_x) * BN;
    const uint n_ktiles = P.K >> 6;
    const uint tile_row_base = tgid_x * n_ktiles;

    for (int it = 0; it < ITERS; ++it) {
        const int row_base = it * 256;
        if (uint(row_base) >= P.B) break;

        auto sA0 = tA.slice<BK, BM>(0, row_base);
        auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
        auto c1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
        auto c2 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
        auto c3 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
            c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; c3[i] = 0.0f;
        }

        p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, 0, tile_row_base, P.K, P.exp_base, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kt = 0u; kt < n_ktiles; ++kt) {
            const int k_cur = int(kt << 6);
            const int k_nxt = int((kt + 1u) << 6);
            if ((kt & 1u) == 0u) {
                if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws1, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
                auto a0 = tA.slice<BK, BM>(k_cur, row_base);       op.run(a0, tB0, c0);
                if (uint(row_base + 64) < P.B)  { auto a1 = tA.slice<BK, BM>(k_cur, row_base + 64);  op.run(a1, tB0, c1); }
                if (uint(row_base + 128) < P.B) { auto a2 = tA.slice<BK, BM>(k_cur, row_base + 128); op.run(a2, tB0, c2); }
                if (uint(row_base + 192) < P.B) { auto a3 = tA.slice<BK, BM>(k_cur, row_base + 192); op.run(a3, tB0, c3); }
            } else {
                if (kt + 1u < n_ktiles) p7_decode_sz12_tile_8sg(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.w.Ws0, n0, k_nxt, tile_row_base, P.K, P.exp_base, tid);
                auto a0 = tA.slice<BK, BM>(k_cur, row_base);       op.run(a0, tB1, c0);
                if (uint(row_base + 64) < P.B)  { auto a1 = tA.slice<BK, BM>(k_cur, row_base + 64);  op.run(a1, tB1, c1); }
                if (uint(row_base + 128) < P.B) { auto a2 = tA.slice<BK, BM>(k_cur, row_base + 128); op.run(a2, tB1, c2); }
                if (uint(row_base + 192) < P.B) { auto a3 = tA.slice<BK, BM>(k_cur, row_base + 192); op.run(a3, tB1, c3); }
            }
            if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0.store(tCs); p7_store_64x64_bf16_rne(smem.Ys, Y_bf16_bits, row_base, n0, tid, P);
        if (uint(row_base + 64) < P.B)  { c1.store(tCs); p7_store_64x64_bf16_rne(smem.Ys, Y_bf16_bits, row_base + 64, n0, tid, P); }
        if (uint(row_base + 128) < P.B) { c2.store(tCs); p7_store_64x64_bf16_rne(smem.Ys, Y_bf16_bits, row_base + 128, n0, tid, P); }
        if (uint(row_base + 192) < P.B) { c3.store(tCs); p7_store_64x64_bf16_rne(smem.Ys, Y_bf16_bits, row_base + 192, n0, tid, P); }
    }
}

kernel void p7_head_sz12_bm64_8sg_mt4_dram_bf16(
    device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]],
    device uint16_t* Y_bf16_bits [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_dram_bf16_impl<1>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y_bf16_bits, P, smem, tgid_x, tid);
}

// 2-iter DRAM BF16 twin (M=321..512, 16,384 B exact TGMem, 0 native bfloat arith!)
kernel void p7_head_sz12_bm64_8sg_2iter_dram_bf16(
    device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint* tile_esc_off [[buffer(3)]],
    const device uint* tile_esc_val [[buffer(4)]],
    device uint16_t* Y_bf16_bits [[buffer(5)]],
    constant P7HeadParams& P [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P7TgMem16K smem;
    p7_sz12_bm64_8sg_dram_bf16_impl<2>(X, sm_u8, exp4_pk, tile_esc_off, tile_esc_val, Y_bf16_bits, P, smem, tgid_x, tid);
}
