// SPDX-License-Identifier: MIT
// Pillar 4: Native 2D [32, 32] MXFP8 Dense Suite, Sole Q-RoPE Owner, & 3-Regime Dispatcher
// Single-Source-of-Truth Header (Dual-Compiled in C++20 Host AND Metal 4.1 MSL Device)
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)

#pragma once

#ifndef V41_ABI_PRELOADED
#include "../include/v41_metal41_abi.h"
#endif

// ============================================================================
// 1. PILLAR 4 SHARED KERNEL ENUMS & PARAMETER STRUCTS (C++20 + MSL 4.1)
// ============================================================================
enum P4RopePosMode : uint32_t {
    kP4RopePosLinear      = 0u, // cos[m * 32 + p] directly (single-seq or pre-indexed [M, 32])
    kP4RopePosMultiSeq    = 1u, // pos = ms->seq_start_pos[ms->seq_id[m]] + ms->tok_in_seq[m]
    kP4RopePosSlotPool    = 2u, // pos = slot_pos[step_hdr->active_slots[m]] (batched decode)
    kP4RopePosDirectArray = 3u, // pos = reinterpret_cast<const device uint32_t*>(pos_meta_ptr)[m]
};

enum P4SwizzleMode : uint32_t {
    kP4SwizzleNone = 0u,
    kP4SwizzleG4   = 4u,     // Optimal 4-wide L2 group width for B=4..256 compute-bound NAX (K < 8192; RT2-D2 w01)
    kP4SwizzleG8   = 8u,     // Legacy 8-wide L2/SLC group width for M>=512 prefill NAX and K>=8192 (wo_b)
    kP4SwizzleG20  = 20u,    // UP6-P12 default dual-die cliff-proof wo_b swizzle (flat 168-296 MiB/L down to 16 MiB/die)
    kP4SwizzleG32  = 32u,    // UP6-P12 tunable wo_b swizzle for P-C4 A/B (16.02 MiB W-strip)
    kP4SwizzleG40  = 40u,    // UP6-P12 die-half wo_b swizzle for P-C4 A/B (104-168 MiB/L @ 24 MiB/die; NEVER 1D G=1 or (40,32)!)
};

// 192 B (3 x 64 B cachelines) NAX BM=32/64 + Split-K kernel argument block ([[buffer(0)]])
struct V41_ALIGNAS(64) P4DenseGemmArgs {
    uint64_t a_ptr;          // [M, K] bfloat (or [M, 32768] strided for wo_a)
    uint64_t b_ptr;          // [N1 or N, K/4] uint32 packed FP8 (wq_a_w / shared_w1_w / weight)
    uint64_t bs2d_ptr;       // [ceil(N1/32), K/32] uint8 UE8M0 true 2D scales
    uint64_t b2_ptr;         // Optional 2nd weight (wkv_w / shared_w3_w), 0 if single matrix
    uint64_t bs2d_2_ptr;     // Optional 2nd 2D scale (wkv_s2d / shared_w3_s2d), 0 if single matrix
    uint64_t c_ptr;          // Primary output [M, N] or [M, N1] bfloat (Q for wq_b+RoPE, Yq for wo_a)
    uint64_t c2_ptr;         // Optional 2nd output ([M, N-N1] bfloat for split wq_a/wkv output)
    uint64_t part_ptr;       // Split-K FP32 partials [SK, M, N] float (when SK > 1)
    uint64_t cos_ptr;        // Layer-specific RoPE cos table (10K L0..1 / 40K YaRN L2..39)
    uint64_t sin_ptr;        // Layer-specific RoPE sin table
    uint64_t pos_meta_ptr;   // MultiSeqMeta* (mode=1) or StepHeader* (mode=2) or 0 (mode=0)
    uint64_t slot_pos_ptr;   // BatchedV41StatePool::slot_pos_ptr (mode=2) or 0
    uint32_t M;              // Runtime token/batch count (guarded for ANY M >= 1, 0 OOB!)
    uint32_t N;              // Total output rows (e.g. 1792 wq_a+wkv, 32768 wq_b, 8192 wo_a)
    uint32_t N1;             // Split boundary for dual-matrix ops (1280 wq_a, 2304 shared_w1, else N)
    uint32_t K;              // Inner dimension (multiple of 32; K_chunk multiple of 64 when SK>1)
    uint32_t SK;             // Split-K factor (1, 2, or 4)
    uint32_t K_chunk;        // K / SK (multiple of 64)
    uint32_t layer_idx;      // 0..39 (L0..1 -> 10K RoPE, L2..39 -> 40K YaRN RoPE)
    uint32_t rope_pos_mode;  // enum P4RopePosMode
    uint32_t swizzle_g;      // 0 (wo_a), 4 (B=4..256 K<8192 NAX), or 8 (M>=512 prefill / K>=8192 wo_b)
    float    swiglu_limit;   // 10.0f for shared_w13_swiglu_aq
    uint32_t rope_mode;      // enum V41RopeMode (0=table, 1=inline YaRN via cos_ptr->V41InlineRopeParams*)
    uint32_t combine_topk;          // UP6-P6: top-K count for fused kSharedW2 + Combine (0 = standalone)
    uint64_t combine_y_sorted_ptr;  // UP6-P6: MoE y_sorted [M_slots, N] bfloat (fused kSharedW2 + Combine)
    uint64_t combine_inv_order_ptr; // UP6-P6: MoE inv_order [M, topk] uint32 (fused kSharedW2 + Combine)
    uint32_t q_mxfp8_out;           // offset 160: UP6-TB3 opt-in (default 0): 1 = emit causal per-32 MXFP8 q_buf
    uint32_t a_sc_ptr_lo;           // offset 164: UP1-P10 explicit SoA ue8m0 scale plane ptr low32
    uint32_t a_sc_ptr_hi;           // offset 168: UP1-P10 explicit SoA ue8m0 scale plane ptr high32
    uint32_t a_flags;               // offset 172: UP1-P10 bit0 = kP4FlagSoaMxfp8Act
    uint32_t splitk_mode;           // offset 176: UP1-P07: 0=2-pass 8-SG, 1=Last-Arriver, 2=Stream-K
    uint32_t streamk_tgs;           // offset 180: UP1-P07: static Stream-K grid size (160)
    uint32_t streamk_k_tiles;       // offset 184: UP1-P07: K / 64
    uint32_t splitk_cnt_lo;         // offset 188: UP1-P07: low 32 bits of atomic counter buffer
    uint32_t splitk_cnt_hi;         // offset 192: UP1-P07: high 32 bits of atomic counter buffer
    uint32_t streamk_p_tiles;       // offset 196: UP1-P07: output tile count P = grid_x * grid_y
    uint32_t swizzle_flags;         // offset 200: UP1-P03: enum P4SwizzleFlags (0 = serpentine)
    uint32_t a_layout_flags;        // offset 204: UP3-P9 (0=legacy [M,8,4096]; bit0=explicit strides, bit1=m-indexed rope)
    uint64_t a_row_stride_elems;    // offset 208: UP3-P9 BF16 elements/row
    uint64_t a_grp_stride_elems;    // offset 216: UP3-P9 BF16 elements/group
    uint64_t done_ptr;              // offset 224: UP2-P4 WbTg16K 128 B/tile slab
    uint32_t _pad_l4[6];            // offset 232..255 (exact 256 B = 4x64 B cachelines!)
};
V41_STATIC_ASSERT(sizeof(P4DenseGemmArgs) == 256, "P4DenseGemmArgs L4 union must be 256 B (4x64 B)");
V41_HOST_STATIC_ASSERT(alignof(P4DenseGemmArgs) == 64, "P4DenseGemmArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P4DenseGemmArgs>, "P4DenseGemmArgs standard-layout");
V41_HOST_STATIC_ASSERT(offsetof(P4DenseGemmArgs, combine_topk) == 140, "combine_topk offset 140");
V41_HOST_STATIC_ASSERT(offsetof(P4DenseGemmArgs, combine_y_sorted_ptr) == 144, "combine_y_sorted_ptr offset 144");
V41_HOST_STATIC_ASSERT(offsetof(P4DenseGemmArgs, combine_inv_order_ptr) == 152, "combine_inv_order_ptr offset 152");

// 128 B (2 x 64 B cachelines) B=1..3 Decode GEMV argument block (ZERO 16KB Xs tgmem!)
struct V41_ALIGNAS(64) P4DenseGemvArgs {
    uint64_t x_ptr;          // [B, K] bfloat (or [B, 32768] for wo_a)
    uint64_t w_ptr;          // [N1 or N, K/4] uint32 packed FP8
    uint64_t s2d_ptr;        // [ceil(N1/32), K/32] uint8 UE8M0 true 2D scales
    uint64_t w2_ptr;         // Optional 2nd weight (wkv_w / shared_w3_w), 0 if single matrix
    uint64_t s2d_2_ptr;      // Optional 2nd 2D scale (wkv_s2d / shared_w3_s2d), 0 if single matrix
    uint64_t y_ptr;          // Primary output [B, N] or [B, N1] bfloat
    uint64_t y2_ptr;         // Optional 2nd output ([B, N-N1] bfloat for split wq_a/wkv output)
    uint64_t cos_ptr;        // Layer-specific RoPE cos table (10K L0..1 / 40K YaRN L2..39)
    uint64_t sin_ptr;        // Layer-specific RoPE sin table
    uint64_t pos_meta_ptr;   // StepHeader* (mode=2) or 0 (mode=0)
    uint64_t slot_pos_ptr;   // BatchedV41StatePool::slot_pos_ptr (mode=2) or 0
    uint32_t B;              // Batch size 1..3
    uint32_t N;              // Total output rows
    uint32_t N1;             // Split boundary for dual-matrix (1280 wq_a, 2304 shared_w1, else N)
    uint32_t K;              // Inner dimension (multiple of 32)
    uint32_t K_u4;           // K / 16 (uint4 stride per row)
    uint32_t K32;            // K / 32 (scale groups per row)
    uint32_t layer_idx;      // 0..39
    uint32_t rope_pos_mode;  // enum P4RopePosMode
    float    swiglu_limit;   // 10.0f
    uint32_t rope_mode;      // enum V41RopeMode (0=table, 1=inline YaRN via cos_ptr->V41InlineRopeParams*)
};
V41_STATIC_ASSERT(sizeof(P4DenseGemvArgs) == 128, "P4DenseGemvArgs must be 128 B (2x64 B)");
V41_HOST_STATIC_ASSERT(alignof(P4DenseGemvArgs) == 64, "P4DenseGemvArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P4DenseGemvArgs>, "P4DenseGemvArgs standard-layout");

// UP6-TB1 (Track B Opt-In, STRICTLY OFF by default):
// Single-slab 128 B-aligned byte offsets for MXFP6 E2M3_H2_zero (primary) / E2M3_H1 / nz_03125.
// Pure function of (N, K, is_h2) -> 0 B growth to P4DenseGemvArgs (128 B) & P4DenseGemmArgs (192 B)!
enum P4WeightFormat : uint32_t {
    kP4FmtE4M3Fn        = 0u, // Track A default: native 2D [32, 32] MXFP8 E4M3FN
    kP4FmtE2M3H2Zero    = 1u, // UP6-TB1 primary: MXFP6 E2M3 SoA H2_lo16/hi16, exact zeros
    kP4FmtE2M3H1Zero    = 2u, // UP6-TB1 ablation: MXFP6 E2M3 H1, exact zeros
    kP4FmtE2M3H2Nz03125 = 3u, // UP6-TB1 A/B: MXFP6 E2M3 SoA H2, code 0 -> +-0.03125
    kP4FmtE2M3H1Nz03125 = 4u, // UP6-TB1 A/B: MXFP6 E2M3 H1, code 0 -> +-0.03125
};

struct P4E2M3SlabOffsets {
    uint64_t lo4_off;       // [N, K/2] bytes: pre-permuted [k, k+16] lo4={s, m3}
    uint64_t hi2_off;       // [N, K/4] bytes: pre-permuted [k, k+16] hi2={e1, e0}
    uint64_t s2d_off;       // [ceil(N/32), K/32] bytes: UE8M0 2D tile scales
    uint64_t delta_lo_off;  // [ceil(N/32), K/32] uint32: H2_lo16 (rows 0..15) or H1 (rows 0..31)
    uint64_t delta_hi_off;  // [ceil(N/32), K/32] uint32: H2_hi16 (rows 16..31); 0 bytes for H1
    uint64_t total_bytes;
};

static inline uint64_t p4_e2m3_align128(uint64_t v) {
    return (v + 127ULL) & ~127ULL;
}

static inline P4E2M3SlabOffsets p4_compute_e2m3_slab_offsets(uint32_t N, uint32_t K, bool is_h2) {
    P4E2M3SlabOffsets o;
    const uint64_t nb = (uint64_t(N) + 31ULL) / 32ULL;
    const uint64_t k32 = uint64_t(K) / 32ULL;
    o.lo4_off = 0ULL;
    const uint64_t lo4_b = uint64_t(N) * (uint64_t(K) / 2ULL);
    o.hi2_off = p4_e2m3_align128(o.lo4_off + lo4_b);
    const uint64_t hi2_b = uint64_t(N) * (uint64_t(K) / 4ULL);
    o.s2d_off = p4_e2m3_align128(o.hi2_off + hi2_b);
    const uint64_t s2d_b = nb * k32;
    o.delta_lo_off = p4_e2m3_align128(o.s2d_off + s2d_b);
    const uint64_t dlo_b = nb * k32 * 4ULL;
    o.delta_hi_off = p4_e2m3_align128(o.delta_lo_off + dlo_b);
    const uint64_t dhi_b = is_h2 ? (nb * k32 * 4ULL) : 0ULL;
    o.total_bytes = is_h2 ? p4_e2m3_align128(o.delta_hi_off + dhi_b)
                          : p4_e2m3_align128(o.delta_lo_off + dlo_b);
    return o;
}

// ============================================================================
// 2. C++20 HOST DISPATCHER INTERFACE & C-ABI PRODUCTION / TEST EXPORTS
// ============================================================================

struct V41_ALIGNAS(16) P4ChunkRopePrecomputeArgs {
    uint64_t inline_rope_params_ptr; // const device V41InlineRopeParams*
    uint64_t table_fp32_ptr;         // device float* [2 (band) * 2 (cos/sin) * M * 32]
    uint64_t pos_meta_ptr;           // MultiSeqMeta* or direct int32_t* pos array
    uint64_t slot_pos_ptr;           // optional slot_pos_ptr for kP4RopePosSlotPool
    uint32_t M;                      // chunk tokens (<= cap_m)
    uint32_t rope_pos_mode;          // enum P4RopePosMode
    uint32_t _pad[2];
};
V41_STATIC_ASSERT(sizeof(P4ChunkRopePrecomputeArgs) == 48, "P4ChunkRopePrecomputeArgs must be 48 B");


struct V41_ALIGNAS(64) P4SuperOpAttnArgs {
    uint64_t x_ptr;               // [5120] BF16 (xq_cur)
    uint64_t wqa_w_ptr;           // [1280, 5120] FP8
    uint64_t wqa_s_ptr;           // [40, 160] UE8M0
    uint64_t wkv_w_ptr;           // [512, 5120] FP8
    uint64_t wkv_s_ptr;           // [16, 160] UE8M0
    uint64_t wqb_w_ptr;           // [32768, 1280] FP8
    uint64_t wqb_s_ptr;           // [1024, 40] UE8M0
    uint64_t q_nw_ptr;            // [1280] BF16
    uint64_t kv_nw_ptr;           // [512] BF16
    uint64_t qr_raw_ptr;          // [1280] BF16 scratch
    uint64_t kv_raw_ptr;          // [512] BF16 scratch
    uint64_t q_out_ptr;           // [32768] BF16
    uint64_t kv_pack_ptr;         // [528] uint8 packed FP8+UE8M0
    uint64_t superop_scratch_ptr; // Dedicated 2,048 B sc.b1_superop_scratch
    uint64_t cos_ptr;             // V41InlineRopeParams* (inline YaRN) or cos table
    uint64_t sin_ptr;             // 0 (inline YaRN) or sin table
    uint64_t win_ring_ptr;        // [40, max_slots, win_size, 528] uint8 (mandatory for P2 DecodeAttn!)
    uint64_t active_slots_ptr;    // [M] uint16
    uint64_t qr_aq_ptr;           // Optional [1280] BF16 output (0 to skip)
    uint64_t pos_meta_ptr;        // StepHeader* / MultiSeqMeta* / uint32_t*
    uint64_t slot_pos_ptr;        // BatchedV41StatePool::slot_pos_ptr (int32*)
    // Wave 2a / 2b Option 1b folded fields (used when fold_flags != 0)
    uint64_t x_cur_ptr;           // [5120] BF16 (comp_wkv/wgate & idx_weights_proj input)
    uint64_t state_pool_ptr;      // const BatchedV41StatePool* (Wave 2b kv+idx layers)
    uint64_t comp_wkv_w_ptr;      // [512, 5120] BF16
    uint64_t comp_wgate_w_ptr;    // [512, 5120] BF16
    uint64_t comp_norm_w_ptr;     // [512] BF16
    uint64_t comp_kv_f32_ptr;     // [512] FP32
    uint64_t comp_gate_f32_ptr;   // [512] FP32
    uint64_t comp_pooled_f32_ptr; // [512] FP32
    uint64_t comp_latent_bf_ptr;  // [512] BF16
    uint64_t comp_packed_288_ptr; // [288] uint8
    uint64_t idx_wqb_w_ptr;       // [4096, 1280] FP8
    uint64_t idx_wqb_s_ptr;       // [128, 40] UE8M0
    uint64_t idx_wk_w_ptr;        // [128, 512] BF16
    uint64_t idx_k_norm_w_ptr;    // [128] BF16
    uint64_t idx_wp_w_ptr;        // [32, 5120] BF16
    uint64_t idx_q_ptr;           // [32, 128] BF16
    uint64_t idx_w_f32_ptr;       // [32] FP32
    uint64_t idx_k_raw_ptr;       // [128] BF16
    uint64_t idx_k_packed_68_ptr; // [68] uint8
    uint64_t idx_topk_ptr;        // [512] int32
    uint64_t idx_blocks_ptr;      // [2048] int32
    uint32_t layer_idx;
    uint32_t rope_pos_mode;
    uint32_t rope_mode;
    uint32_t max_slots;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t fold_flags;          // P4SuperOpFoldFlags
    float    norm_eps;
    float    idx_w_scale;
    uint32_t win_size;
    uint32_t c_len_hint;
    uint32_t _pad_tail;
};
V41_STATIC_ASSERT(sizeof(P4SuperOpAttnArgs) == 384, "P4SuperOpAttnArgs must be 384 B (6x64 B)");
V41_HOST_STATIC_ASSERT(alignof(P4SuperOpAttnArgs) == 64, "P4SuperOpAttnArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P4SuperOpAttnArgs>, "P4SuperOpAttnArgs standard-layout");

// 128 B (2 x 64 B cachelines) BW-3 wo_b + fused hc_post_attn + deterministic partial_hsq[320]
struct V41_ALIGNAS(64) P4WoBHcPostArgs {
    uint64_t x_ptr;           // [K] BF16 (wo_a_out quantized)
    uint64_t w_ptr;           // [N, K] FP8
    uint64_t s2d_ptr;         // [N/32, K/32] UE8M0
    uint64_t h_old_ptr;       // [4, N] BF16
    uint64_t post_ptr;        // [4] float
    uint64_t comb_ptr;        // [16] float
    uint64_t pre_ptr;         // [4] float
    uint64_t h_new_ptr;       // [4, N] BF16
    uint64_t pre_bf_ptr;      // [N] BF16
    uint64_t mhc_partial_ptr; // sc.mhc_partial (writes partial_hsq[320] at float offset +640, CL 20..29)
    uint32_t N;               // 5120
    uint32_t K;               // 8192
    uint32_t K32;             // 256
    uint32_t K_u2;            // 1024
    uint32_t _pad_tail[8];
};
V41_STATIC_ASSERT(sizeof(P4WoBHcPostArgs) == 128, "P4WoBHcPostArgs must be 128 B (2x64 B)");
V41_HOST_STATIC_ASSERT(alignof(P4WoBHcPostArgs) == 64, "P4WoBHcPostArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P4WoBHcPostArgs>, "P4WoBHcPostArgs standard-layout");

// 64 B BW-3 Step I norm_20tg reading sc.mhc_pre_bf + deterministic partial_hsq[320] (skips h_new re-read!)
struct V41_ALIGNAS(64) P4MhcNormPreHsqArgs {
    uint64_t pre_bf_ptr;      // [D] BF16
    uint64_t norm_w_ptr;      // [D] BF16
    uint64_t mhc_partial_ptr; // sc.mhc_partial (bar_ps@256, inv_h@257, partial_hsq[320]@640)
    uint64_t x_out_ptr;       // [D] BF16
    uint64_t xq_out_ptr;      // [D] BF16
    uint32_t d_dim;           // 5120
    uint32_t n_hsq;           // 320 (ceil(N/16))
    uint32_t gen;             // monotonic bar_ps generation
    float    norm_eps;
    uint32_t _pad_tail[2];
};
V41_STATIC_ASSERT(sizeof(P4MhcNormPreHsqArgs) == 64, "P4MhcNormPreHsqArgs must be 64 B");
V41_HOST_STATIC_ASSERT(alignof(P4MhcNormPreHsqArgs) == 64, "P4MhcNormPreHsqArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P4MhcNormPreHsqArgs>, "P4MhcNormPreHsqArgs standard-layout");



enum P4SwizzleFlags : uint32_t {
    kP4SwizzleFlagSerpentine = 0u,
    kP4SwizzleFlagNoSerpentine = 1u,
};
V41_CONSTEXPR uint32_t kP4FlagSoaMxfp8Act        = (1u << 0); // UP1-P10: explicit SoA ue8m0 scale plane in a_sc_ptr_{lo,hi}
V41_CONSTEXPR uint32_t kP4SoaMxfp8MinM           = 512u;      // UP1-P10 trigger floor (prefill, !o3b, !dspark, M>=512)
V41_CONSTEXPR uint32_t kP4SplitKModeFallback2Pass = 0u;
V41_CONSTEXPR uint32_t kP4SplitKModeLastArriver   = 1u;
V41_CONSTEXPR uint32_t kP4SplitKModeStreamK160    = 2u;
V41_CONSTEXPR uint32_t kP4StreamKStaticTGs        = 160u;
V41_CONSTEXPR uint32_t kP4SplitKMaxNForSK5        = 4608u;    // Mandatory guard: wq_b M=128 SK=5 = 80 MiB > 64 MiB!
V41_CONSTEXPR uint32_t kP4SplitKCntBytes          = 65536u;   // 16,384 uint32 counters
V41_CONSTEXPR uint32_t kP4DoneTileStrideU32       = 32u;      // 128 B/tile (0 false sharing)
V41_CONSTEXPR uint64_t kP4B1SuperOpScratchBytes   = 2048ULL;  // part_sq[160]@0, bar_cnt@1024, bar_sense@1152
V41_CONSTEXPR uint64_t kP4B1SuperOpBarCntOff      = 1024ULL;
V41_CONSTEXPR uint64_t kP4B1SuperOpBarSenseOff    = 1152ULL;
V41_CONSTEXPR uint32_t kP4B1SuperOpNumTgs         = 160u;
V41_CONSTEXPR uint64_t kP4Bw3PartialHsqOffF32     = 640ULL;   // bytes [2560..3839], CL 20..29 (320 floats)

// Canonical UP-2 v3 unified 64.0000 MiB sc.p4_splitk map (0 B extra RAM, 0 collisions M in [1..8192]):
V41_CONSTEXPR uint64_t kP4SplitkTotalBytes          = 64ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkCoreOffset          = 0ULL;
V41_CONSTEXPR uint64_t kP4SplitkCoreBytes           = 36ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkCompWkvOffset       = 36ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkCompWkvBytes        = 4ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkCompWgateOffset     = 40ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkCompWgateBytes      = 4ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkIdxWkOffset         = 44ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkIdxWkBytes          = 1ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkIdxWpOffset         = 45ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkIdxWpBytes          = 1572864ULL; // 1.50 MiB
V41_CONSTEXPR uint64_t kP4DoneBankOffset            = 48758784ULL; // 46.50 MiB
V41_CONSTEXPR uint64_t kP4DoneBankBytes             = 1572864ULL;  // 1.50 MiB (6 x 256 KiB)
V41_CONSTEXPR uint64_t kP4DoneSlabBytes             = 262144ULL;   // 256 KiB (2,048 tiles x 128 B)
V41_CONSTEXPR uint32_t kP4DoneMaxTiles              = 2048u;
V41_CONSTEXPR uint64_t kP4DoneCoreOffset            = kP4DoneBankOffset + 0ULL * kP4DoneSlabBytes;
V41_CONSTEXPR uint64_t kP4DoneWoaOffset             = kP4DoneBankOffset + 1ULL * kP4DoneSlabBytes;
V41_CONSTEXPR uint64_t kP4DoneWobOffset             = kP4DoneBankOffset + 2ULL * kP4DoneSlabBytes;
V41_CONSTEXPR uint64_t kP4DoneShw13Offset           = kP4DoneBankOffset + 3ULL * kP4DoneSlabBytes;
V41_CONSTEXPR uint64_t kP4DoneShw2Offset            = kP4DoneBankOffset + 4ULL * kP4DoneSlabBytes;
V41_CONSTEXPR uint64_t kP4DoneIdxOffset             = kP4DoneBankOffset + 5ULL * kP4DoneSlabBytes;
V41_CONSTEXPR uint64_t kP4SplitkIdxWqbOffset        = 48ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitkIdxWqbBytes         = 16ULL << 20;

V41_CONSTEXPR uint64_t kP4SplitKTotalBytes          = 64ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKCoreOff             = 0ULL;
V41_CONSTEXPR uint64_t kP4SplitKCoreBytes           = 36ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKDsparkWkvStrideBytes = 4ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKCompWkvOff          = 36ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKCompWkvBytes        = 4ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKCompWgateOff        = 40ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKCompWgateBytes      = 4ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKIdxWkOff            = 44ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKIdxWkBytes          = 1ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKIdxWpOff            = 45ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKIdxWpBytes          = 1536ULL << 10;
V41_CONSTEXPR uint64_t kP4SplitKDoneBankOff         = 47616ULL << 10;
V41_CONSTEXPR uint64_t kP4SplitKDoneBankBytes       = 1536ULL << 10;
V41_CONSTEXPR uint64_t kP4SplitKDoneSlabBytes       = 256ULL << 10;
V41_CONSTEXPR uint64_t kP4SplitKDoneTileStrideBytes = 128ULL;
V41_CONSTEXPR uint32_t kP4SplitKDoneSlabCount       = 6u;
V41_CONSTEXPR uint64_t kP4SplitKIdxWqbOff           = 48ULL << 20;
V41_CONSTEXPR uint64_t kP4SplitKIdxWqbBytes         = 16ULL << 20;

V41_STATIC_ASSERT(kP4SplitkCoreBytes + kP4SplitkCompWkvBytes + kP4SplitkCompWgateBytes +
                  kP4SplitkIdxWkBytes + kP4SplitkIdxWpBytes + kP4DoneBankBytes +
                  kP4SplitkIdxWqbBytes == kP4SplitkTotalBytes,
                  "Canonical 64.0000 MiB sc.p4_splitk map must sum exactly");
V41_STATIC_ASSERT(kP4DoneBankOffset + kP4DoneBankBytes == kP4SplitkIdxWqbOffset,
                  "done bank must end exactly at NP-5 48 MiB offset");
V41_STATIC_ASSERT(kP4SplitKDoneBankOff + kP4SplitKDoneBankBytes == kP4SplitKIdxWqbOff,
                  "p4_splitk done_bank->idx_wqb");
V41_STATIC_ASSERT(kP4SplitKIdxWqbOff + kP4SplitKIdxWqbBytes == kP4SplitKTotalBytes,
                  "p4_splitk exact 64.0000 MiB");

enum P4DoneBankSlab : uint32_t {
    kP4DoneCore  = 0u, // [46.50 .. 46.75 MiB)
    kP4DoneWoA   = 1u, // [46.75 .. 47.00 MiB)
    kP4DoneWoB   = 2u, // [47.00 .. 47.25 MiB)
    kP4DoneShW13 = 3u, // [47.25 .. 47.50 MiB)
    kP4DoneShW2  = 4u, // [47.50 .. 47.75 MiB)
    kP4DoneIdx   = 5u, // [47.75 .. 48.00 MiB)
};

#ifndef __METAL_VERSION__
inline void p4_set_done_ptr(P4DenseGemmArgs& gm, uint64_t done_gpu_addr) noexcept {
    gm.done_ptr = done_gpu_addr;
}

inline uint64_t p4_get_done_ptr(const P4DenseGemmArgs& gm) noexcept {
    return gm.done_ptr;
}
#endif

#ifdef __METAL_VERSION__
static inline uint64_t p4_get_a_sc_ptr(constant P4DenseGemmArgs& P) {
    return uint64_t(P.a_sc_ptr_lo) | (uint64_t(P.a_sc_ptr_hi) << 32u);
}
#else
static inline void p4_set_a_sc_ptr(P4DenseGemmArgs& P, uint64_t sc_addr) noexcept {
    P.a_sc_ptr_lo = static_cast<uint32_t>(sc_addr & 0xFFFFFFFFull);
    P.a_sc_ptr_hi = static_cast<uint32_t>(sc_addr >> 32u);
}
static inline uint64_t p4_get_a_sc_ptr(const P4DenseGemmArgs& P) noexcept {
    return static_cast<uint64_t>(P.a_sc_ptr_lo) | (static_cast<uint64_t>(P.a_sc_ptr_hi) << 32u);
}
static inline void p4_set_splitk_cnt_ptr(P4DenseGemmArgs& P, uint64_t cnt_addr) noexcept {
    P.splitk_cnt_lo = static_cast<uint32_t>(cnt_addr & 0xFFFFFFFFull);
    P.splitk_cnt_hi = static_cast<uint32_t>(cnt_addr >> 32u);
}
static inline bool p4_should_use_soa_mxfp8(
    bool env_enabled,
    bool is_prefill,
    bool use_o3b_fast_verify,
    bool in_dspark,
    uint32_t M) noexcept
{
    return env_enabled && is_prefill && !use_o3b_fast_verify && !in_dspark && (M >= kP4SoaMxfp8MinM);
}
inline constexpr uint32_t p4_gcd_u32(uint32_t a, uint32_t b) noexcept {
    while (b != 0u) { uint32_t t = a % b; a = b; b = t; }
    return a;
}
inline constexpr uint32_t p4_streamk_exact_segments(uint32_t P, uint32_t T = kP4StreamKStaticTGs) noexcept {
    return (P == 0u || T == 0u) ? 0u : (P + T - p4_gcd_u32(P, T));
}
inline constexpr bool p4_streamk_is_exact_dense(uint32_t P, uint32_t K_tiles, uint32_t T = kP4StreamKStaticTGs) noexcept {
    if (P == 0u || K_tiles == 0u || T == 0u) return false;
    const uint32_t g = p4_gcd_u32(P, T);
    const uint32_t Tg = T / g;
    return (Tg <= K_tiles) && (((uint64_t(P) * uint64_t(K_tiles)) % uint64_t(T)) == 0ULL);
}
inline constexpr uint64_t p4_streamk_partial_bytes(uint32_t bm, uint32_t bn, uint32_t P, uint32_t T = kP4StreamKStaticTGs) noexcept {
    return uint64_t(p4_streamk_exact_segments(P, T)) * uint64_t(bm) * uint64_t(bn) * sizeof(float);
}
#endif
enum P4FoldFlags : uint32_t {
    kP4FoldHasIdx    = 1u << 0, // L2,8,14,20,24,28,32,36: fold idx_weights_proj (+ idx_wq_b or bypass)
    kP4FoldHasKv     = 1u << 1, // L2,8,14,20: fold comp_wkv (+ comp_wgate if ratio>1) + pack + ap2
    kP4FoldHasWgate  = 1u << 2, // L2,8,14: ratio=2 compressor has wgate
    kP4FoldBypassIdx = 1u << 3, // c_len <= kIdxTopK: fill_identity_topk instead of idx_wq_b
    kP4FoldIsCandSrc = 1u << 4, // L20: emit idx_blocks in fill_identity_topk
    kP4FoldHasIdxWk  = 1u << 5, // L2,8,14,20: fold idx_wk -> idx_k_pack_68 -> ap3
    kP4FoldCompEmit  = 1u << 6, // ratio==1 or odd pos on ratio==2: emit compressed row this step
};

#ifndef __METAL_VERSION__

#include <string>

#ifdef __OBJC__
@protocol MTLDevice;
@protocol MTL4CommandQueue;
@protocol MTL4ComputeCommandEncoder;
@protocol MTL4ArgumentTable;
@protocol MTLBuffer;
#endif

namespace omlx::v41::p4 {

// Exact 8 MXFP8 dense projection families (v3 Pillar 4 0-byte conservation scope):
//   Core-5: wq_a+wkv [1792,5120], wq_b [32768,1280], wo_a 8x[1024,4096], wo_b [5120,8192],
//           shared_w1/w3 [2x2304,5120] + shared_w2 [5120,2304]
//   Sparse: engram.wkv [25600,6144] (L1,L14), indexer.wq_b [4096,1280] (8L)
//   NOT MXFP8 (stay BF16, s2d==0): compressor.wkv/wgate (3L/4L), indexer.wk/weights_proj!
enum class DenseOpKind : uint32_t {
    kWqAWkv          = 0u, // [1792, 5120] = wq_a [1280,5120] + wkv [512,5120]
    kWqBRope         = 1u, // [32768, 1280] + sole Q-RoPE (10K L0..1 / 40K YaRN L2..39)
    kWoAActQuant     = 2u, // 8x[1024, 4096] strided + bf16 round + group-32 act_quant
    kWoB             = 3u, // [5120, 8192]
    kSharedW13       = 4u, // [4608, 5120] raw dual output (or [2304,5120] x 2)
    kSharedW13SwiGLU = 5u, // [2304, 5120] x 2 + fused SwiGLU (upper-only gate<=10, up in [-10,10]) + aq
    kSharedW2        = 6u, // [5120, 2304]
    kEngramWkv       = 7u, // [25600, 6144] (L1, L14 only)
    kIndexerWqB      = 8u, // [4096, 1280] ({2,8,14,20,24,28,32,36})
    kGenericDense    = 9u, // Arbitrary [N, K] MXFP8 2D [32,32]
};

enum class DenseRegime : uint32_t {
    kDecodeGemvB1to3    = 0u, // B = 1..3: N4_4SG_Coalesced256B (wo_b hybrid N32_8SG), ZERO 16KB Xs tgmem
    kComputeNaxB4to256  = 1u, // B = 4..256: BM=32/64 + Split-K (SK=1,2,4) NAX
    kPrefillNaxM512Plus = 2u, // M >= 512: BM=64, SK=1, 16KB tg_pool coalesced bf16 epilogue
};

inline bool is_gemv_regime(DenseRegime r) noexcept {
    return r == DenseRegime::kDecodeGemvB1to3;
}

inline uint64_t select_p4_part_offset(DenseOpKind op) noexcept {
    return (op == DenseOpKind::kIndexerWqB) ? kP4SplitkIdxWqbOffset : kP4SplitkCoreOffset;
}

inline uint64_t select_p4_part_cap(DenseOpKind op) noexcept {
    return (op == DenseOpKind::kIndexerWqB) ? kP4SplitkIdxWqbBytes : kP4SplitkCoreBytes;
}

inline uint64_t select_p4_done_offset(DenseOpKind op) noexcept {
    switch (op) {
        case DenseOpKind::kWoAActQuant:     return kP4DoneWoaOffset;
        case DenseOpKind::kWoB:             return kP4DoneWobOffset;
        case DenseOpKind::kSharedW13:
        case DenseOpKind::kSharedW13SwiGLU: return kP4DoneShw13Offset;
        case DenseOpKind::kSharedW2:        return kP4DoneShw2Offset;
        case DenseOpKind::kIndexerWqB:      return kP4DoneIdxOffset;
        default:                            return kP4DoneCoreOffset;
    }
}

inline constexpr uint64_t p4_splitk_slice_offset(DenseOpKind op) noexcept {
    return (op == DenseOpKind::kIndexerWqB) ? kP4SplitKIdxWqbOff : kP4SplitKCoreOff;
}

inline constexpr uint64_t p4_splitk_dspark_wkv_offset(uint32_t dspark_layer_idx) noexcept {
    return kP4SplitKCoreOff + uint64_t(dspark_layer_idx % 3u) * kP4SplitKDsparkWkvStrideBytes;
}

inline constexpr uint64_t p4_splitk_done_offset(DenseOpKind op) noexcept {
    uint32_t slab = uint32_t(kP4DoneCore);
    switch (op) {
        case DenseOpKind::kWoAActQuant:     slab = uint32_t(kP4DoneWoA);   break;
        case DenseOpKind::kWoB:             slab = uint32_t(kP4DoneWoB);   break;
        case DenseOpKind::kSharedW13:
        case DenseOpKind::kSharedW13SwiGLU: slab = uint32_t(kP4DoneShW13); break;
        case DenseOpKind::kSharedW2:        slab = uint32_t(kP4DoneShW2);  break;
        case DenseOpKind::kIndexerWqB:      slab = uint32_t(kP4DoneIdx);   break;
        default:                            slab = uint32_t(kP4DoneCore);  break;
    }
    return kP4SplitKDoneBankOff + uint64_t(slab) * kP4SplitKDoneSlabBytes;
}

// Campaign UP-6 Pillar UP6-P2: per-tensor weight encoding format for P4 dispatcher.
// Zero ABI struct growth: P4DenseGemmArgs stays 192 B, P4DenseGemvArgs stays 128 B!
enum class P4WeightFormat : uint32_t {
    kE4M3FnRaw    = 0u, // Default raw OCP MXFP8 E4M3FN
    kE3m3Tile64   = 1u, // UP6-P2 offline-permuted 7xu32 [N/64, K/64] 3-subarray (16 KiB TGMem, 28.0 sectors/SG)
    kE3m3RmBk256  = 2u, // UP6-P2 offline-permuted 7xu32 RM coop-TG BK_stage=256 (30 KiB TGMem, 28.0 sectors/SG)
};

enum class P4E3m3UnpackMode : uint32_t {
    kHalf2ToF32 = 0u, // Default: sc in [6..242], edge pre=4096.0f / sc+36u
    kBf2Fma     = 1u, // P-D1-2 A/B: direct bfloat2 fma on sc in [4..250]
    kHalf2Hmul  = 2u, // P-D1-2 A/B: direct half2 hmul on sc in [108..130] (non-FTZ FP16!)
};

struct DenseRegimePlan {
    DenseRegime regime;
    uint32_t    bm;         // 0 for GEMV, or 16 / 24 / 32 / 48 / 64 / 72 / 96 / 128 for NAX
    uint32_t    sk;         // 1, 2, or 4 (always 1 for GEMV, M>=512 prefill, & ced_exact_invariance)
    uint32_t    rows_per_tg;// GEMV: 4 (N4_4SG) or 16 or 32 (N32_8SG); NAX: 32 (SwiGLU) or 64
    uint32_t    tg_threads; // GEMV: 128, 256, or 1024; NAX: 128 (NSG=4) or 256 (BM>=72 NSG=8)
    uint32_t    swizzle_g;  // 0 (GEMV/wo_a), 4 (B=4..256 K<8192 NAX), or 8 (M>=512 prefill / K>=8192 wo_b)
    bool        use_n32_hybrid; // true for wo_b at B=1..3
    bool        use_n4_4sg_b4;  // NP-4: true for wq_a+wkv at M=2..4 (gemv_n4_4sg_b4)
    bool        load_first;     // NP-4: BM=128 NSG=8 SK=2 load-first vs register-first selector
    bool        use_loadfirst;  // NP-7 (RT1-D2-19): strictly true ONLY for {wq_b, sh_w2} at M >= 4096, BM=64, SK=1!
    bool        use_wb_16k = false; // UP2-P04: true for SK==2 WbTg16K spin-free last-arriver epilogue
};

// Pure C++20 env-selectable Gate-2-tolerance toggles (UP1-P07; default OFF)
bool p4_enable_sk5_env() noexcept;
bool p4_enable_streamk_env() noexcept;

// Pure helper enforcing the binding v3 NP-7 / RT1-D2-19 p4 loadfirst whitelist:
// strictly {kWqBRope, kSharedW2} at M >= 4096 (RUN_FIRST on all other dense ops!).
inline constexpr bool p4_loadfirst_whitelisted(DenseOpKind op, uint32_t M) noexcept {
    return (M >= 4096u) && (op == DenseOpKind::kWqBRope || op == DenseOpKind::kSharedW2);
}

// Pure deterministic 3-regime policy matching v3 Pillar 4 & RT2-D2 live silicon winners:
//   - B=1..3: N4_4SG_Coalesced256B (ZERO 16KB Xs tgmem), wo_b hybrid N32_8SG, wq_b KS=1 + RoPE
//   - B=4..256: BM=32/64 + Split-K NAX:
//       B=256: wq_a+wkv BM=32 SK=4, wo_b BM=64 SK=2, wq_b/wo_a/shared BM=64 SK=1
//       B=128: wq_a+wkv BM=32 SK=4, wo_b/shared_w13/shared_w2/idx_wqb BM=32 SK=2, wq_b/wo_a/engram BM=32 SK=1
//       B=4..64: BM=32 SK=4 (wq_a+wkv, wo_b, shared_w13), SK=2 (wo_a, shared_w2, idx_wqb, engram), SK=1 (wq_b)
//   - M>=512: BM=64, SK=1, mandatory 16KB tg_pool coalesced bf16 epilogue
//   - NP-5 ced_exact_invariance==true: overrides ALL M>=1 (incl. L35_post..L39 & straddling chunks)
//     to BM=64, SK=1, G=8 (G=0 for wo_a) for 0.000000e+00 <=1M CED wedge invariance!
// UP6-P12 runtime-tunable dual-die wo_b swizzle_g in {8, 20, 32, 40} (default 20; env V41_P4_WOB_SWIZZLE_G).
// Rejects 1D G=1 and any value outside {8, 20, 32, 40}.
uint32_t wob_swizzle_g() noexcept;
bool set_wob_swizzle_g(uint32_t g) noexcept;

DenseRegimePlan select_dense_regime(
    DenseOpKind op, uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance = false);

// O3B-P2: Forced SK=1 regime for SharedW2 running concurrently with routed W13 (0 extra barriers, 0 B p4_splitk).
DenseRegimePlan select_shared_w2_concurrent_regime(
    uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance = false);

// NP-4 / O3B-P2 Zero-Barrier Pipelined SharedW2 regime (Phase A: Part || W13, Phase B: reduce || W2, 0 B extra RAM!):
// Uses select_dense_regime(kSharedW2, M, N, K, ced_exact_invariance) -> BM=16 SK=4 (M=5..16), BM=32 SK=2 (M=96),
// BM=64 SK=2 (M=64/128), BM=48 SK=2 RF (M=144), BM=128 NSG=8 SK=2 LF (M in [208..320]), SK=1 under ced_exact_invariance.
DenseRegimePlan select_shared_w2_pipelined_regime(
    uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance = false);

// UP6-P1: Deterministic Dual-View vs Raw 2D MXFP8 NAX router.
// Returns true iff this op MUST execute on raw 2D MXFP8 NAX:
//   - codec == 0 (Raw / Dual-View detached), OR
//   - M > m_crossover, OR
//   - (ced_exact_invariance && is_prefill && is_l35_post_or_later).
// Note: Decode (!is_prefill) is NOT forced to raw BM=64 NAX under CED_EXACT_INVARIANCE,
// recovering 0.0995 ms (103.48 MB, 11.193% Core-5) @ 1,040 GB/s!
bool dv_is_l35_post_or_later(uint32_t layer_idx, DenseOpKind op) noexcept;
bool dv_should_use_raw_nax(
    uint32_t codec,
    uint32_t M,
    uint32_t m_crossover,
    bool ced_exact_invariance,
    bool is_prefill,
    uint32_t layer_idx,
    DenseOpKind op) noexcept;
// UP6-P6: Strictly forbids fused kSharedW2 + Combine for any M < 512 OR SK != 1 (preserving NP-4 O3B-P2 SK=2!).
bool can_fuse_shared_w2_combine(
    uint32_t M,
    uint32_t N,
    uint32_t K,
    const DenseRegimePlan& sh_w2_plan,
    uint32_t topk) noexcept;

// O3B-P4: Builds 384 B V41InlineRopeParams (0 B dynamic RAM, compress_rope_theta=160000.0f, NO mscale).
void build_inline_rope_params(
    V41InlineRopeParams& out,
    float rope_theta = 10000.0f,
    float compress_rope_theta = 160000.0f,
    uint32_t original_seq_len = 65536u,
    float rope_factor = 16.0f,
    float beta_fast = 32.0f,
    float beta_slow = 1.0f);

// Validates that LayerWeightPtrs conforms strictly to v3 Pillar 4 MXFP8 vs BF16 scope:
//   - Core-5 + engram.wkv (L1/L14) + indexer.wq_b (8L) have non-zero 2D scale pointers
//   - compressor.wkv/wgate and indexer.wk/weights_proj MUST stay BF16 (s2d == 0)
bool validate_layer_mxfp8_scope(const LayerWeightPtrs& lwp, std::string* err_out = nullptr);

// Validates UE8M0 2D scale tensor values against W0-P7 tgbf16 exact domain [10..246] (and no 0xFF NaN).
struct ScaleDomainReport {
    uint8_t  min_sc;
    uint8_t  max_sc;
    uint64_t count_nan_255;
    uint64_t count_outside_tgbf16_10_246;
    bool     all_in_tgbf16_exact_domain;
};
ScaleDomainReport audit_mxfp8_2d_scales(const uint8_t* scales, size_t count);

// Builds exact DeepSeek-V4.1 layer-specific RoPE cos/sin tables [max_pos, 32] in FP32:
//   - layer_idx < 2  (compress_ratio == 0): 10K standard RoPE (theta=10000, original_seq_len=0)
//   - layer_idx >= 2 (compress_ratio > 0):  40K YaRN RoPE (theta=40000, original_seq_len, factor, beta_fast, beta_slow)
void build_layer_rope_tables(
    uint32_t layer_idx,
    uint32_t max_pos,
    float* cos_out,
    float* sin_out,
    float rope_theta = 10000.0f,
    float compress_rope_theta = 40000.0f,
    uint32_t original_seq_len = 4096u,
    float rope_factor = 40.0f,
    float beta_fast = 32.0f,
    float beta_slow = 1.0f);

#ifdef __OBJC__

// Production Metal 4.1 Pillar 4 Native 2D MXFP8 Dense Suite Dispatcher
// Encodes directly into Pillar 1's single MTL4ComputeCommandEncoder + MTL4ArgumentTable.
class DenseMxfp8Dispatcher {
public:
    DenseMxfp8Dispatcher() = default;
    ~DenseMxfp8Dispatcher();

    DenseMxfp8Dispatcher(const DenseMxfp8Dispatcher&) = delete;
    DenseMxfp8Dispatcher& operator=(const DenseMxfp8Dispatcher&) = delete;

    // Compiles p4_dense_mxfp8_nax.metal (with canonical v41_metal41_abi.h + dense_mxfp8_dispatch.h)
    // live under MTLLanguageVersion4_1 + MTLMathModeSafe via MTL4Compiler (and verifies all PSOs).
    bool initialize(
        id<MTLDevice> device,
        const std::string& abi_header_path,
        const std::string& dispatch_header_path,
        const std::string& metal_shader_path,
        std::string* err_out = nullptr);

    bool is_ready() const;
    bool has_soa_woa() const;
    bool e3m3_psos_ready() const;
    P4E3m3UnpackMode e3m3_unpack_mode() const;

    // Direct MTL4 encoder dispatch helpers (arg_buf_gpu_addr points to pre-populated P4DenseGemmArgs / P4DenseGemvArgs).
    // Returns number of dispatches encoded (1 for SK==1 / GEMV, 2 for SK>1 with Split-K reduction).
    // Trailing wfmt/e2m3_reuse_s_orig default to kP4FmtE4M3Fn/false (Track A unchanged; UP6-TB1 strictly opt-in!).
    uint32_t encode_gemv_b1to3(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t B,
        uint32_t N,
        uint32_t K,
        uint64_t gemv_args_gpu_addr,
        uint32_t wfmt = kP4FmtE4M3Fn,
        bool e2m3_reuse_s_orig = false) const;

    // UP6-P5: Strictly B=1..4 register-decode FP8-activation GEMV (0 B extra TGMem).
    // Returns 0 without dispatching if B == 0, B > 4, or x_scales_gpu_addr == 0.
    uint32_t encode_gemv_b4_fp8act(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint32_t B,
        uint32_t N,
        uint64_t gemv_args_gpu_addr,
        uint64_t x_scales_gpu_addr) const;

    uint32_t encode_nax_gemm(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override = nullptr,
        bool skip_reduce = false,
        uint32_t wfmt = kP4FmtE4M3Fn,
        bool e2m3_reuse_s_orig = false) const;

    // UP6-P1: Configure Dual-View decode codec (0=Raw, 1=PAIR-5b-256/1024+shift_r, 2=Geo-4T u32+shift_r)
    // and M_crossover (B <= M_crossover routes to Dual-View decode; M > M_crossover stays on raw NAX).
    void set_dualview_config(uint32_t codec, uint32_t m_crossover);
    uint32_t dualview_codec() const;
    uint32_t dualview_m_crossover() const;

    // UP6-P1: Direct MTL4 Dual-View decode dispatch (P4DenseGemvArgs w_ptr/w2_ptr hold DvMatrixHeader*).
    // Automatically picks PAIR-5b-256 (8-lane, reg Q-RoPE) vs PAIR-5b-1024 (32-lane) vs Geo-4T u32 (TGMem X-stage).
    uint32_t encode_dualview_gemv(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t B,
        uint32_t N,
        uint32_t K,
        uint64_t gemv_args_gpu_addr,
        uint32_t codec_override = 0u) const;

    // NP-4 / O3B-P2 Zero-Barrier Pipelined Split-K helpers (Phase A: Part || W13, Phase B: reduce || W2):
    // When plan.sk == 1 (or GEMV), encode_nax_gemm_part_only emits the full SK=1 op (1 dispatch)
    // and encode_nax_splitk_reduce_only is a 0-dispatch no-op.
    uint32_t encode_nax_gemm_part_only(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override,
        uint64_t gemv_args_gpu_addr) const;

    uint32_t encode_nax_splitk_reduce_only(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override = nullptr) const;

    // Unified regime-dispatching entry point for any M in [1..8192]:
    // Automatically picks B=1..6 GEMV vs B=4..320 BM16/32/48/64/128+SK NAX vs M>=512 BM64 16KB tg_pool NAX.
    uint32_t encode_dense_op(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemv_args_gpu_addr,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override = nullptr,
        bool skip_reduce = false,
        uint32_t wfmt = kP4FmtE4M3Fn,
        bool e2m3_reuse_s_orig = false) const;

    // Pre-compile / validate UP6-TB1 E2M3 PSO suite for the requested (is_h2, use_nz, reuse_s_orig) specialization.
    bool ensure_e2m3_psos(uint32_t wfmt, bool e2m3_reuse_s_orig, std::string* err_out = nullptr) const;

    // UP6-P2 extended dispatcher supporting raw E4M3FN and MXFP7 E3M3 7xuint32 (Tile64 & RM BK_stage=256).
    // dual_e3m3_mask: bit0=primary weight is E3M3, bit1=secondary weight is E3M3 (0 = raw E4M3FN).
    // part_out_gpu_addr: optional scratch for Tile64 B=1 K-split reduction (pass 0 for single-shot K_split=1).
    uint32_t encode_dense_op_ex(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemv_args_gpu_addr,
        uint64_t gemm_args_gpu_addr,
        uint32_t dual_e3m3_mask,
        P4WeightFormat fmt,
        uint64_t part_out_gpu_addr = 0ULL,
        const DenseRegimePlan* plan_override = nullptr) const;

    // UP6-P6: Fused kSharedW2 + p3_moe_combine_top6_vec (strictly M >= 512 && SK == 1 && BM == 64).
    // Uses NSG=4 (128 thr), exact 16,384 B tg_pool (zero tg_inv), half-warp simd_shuffle inv_order,
    // bfloat4(v) pre-add rounding for 0-ULP parity, and NP-7 loadfirst strictly @ M >= 4096.
    // Returns 1u on success, 0u (loud error) if precondition is violated.
    uint32_t encode_shared_w2_combine(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint32_t topk,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override = nullptr) const;

    // ------------------------------------------------------------------------
    // Restored UP1-P06,P07,P10,P11 / UP2-P04,P10 / UP3-P9 fast-path encoders
    // ------------------------------------------------------------------------

    // UP1-P10: BF16 [M, K] -> SoA MXFP8 (fp8 plane at c_ptr, ue8m0 plane at a_sc_ptr_{lo,hi}).
    uint32_t encode_woa_soa_quant(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint32_t M,
        uint32_t K,
        uint64_t gemm_args_gpu_addr) const;

    // UP1-P07: Split-phase NAX GEMM compute/reduce (Stream-K 160-TG, Last-Arriver, 8-SG reducers, 8K BK=32, SoA wo_a).
    bool encode_nax_gemm_compute_only(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan& plan,
        uint32_t splitk_mode = kP4SplitKModeFallback2Pass,
        uint64_t splitk_cnt_addr = 0ull,
        bool use_soa_mxfp8_act = false) const;

    uint32_t encode_nax_gemm_reduce_only(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan& plan,
        uint32_t splitk_mode = kP4SplitKModeFallback2Pass) const;

    // UP1-P11 D4-7 A4-idxq: Fused kIndexerWqB + 40K YaRN RoPE(64..127) + FTZ-safe FP4 g32 act_quant.
    uint32_t encode_idx_wqb_rope_fp4_aq(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override = nullptr) const;

    // UP2-P04: Dedicated M=4 fused GEMV, BW-1 160-TG Super-Op, BW-3 wo_b+hc_post+norm_from_pre_hsq.
    uint32_t encode_gemv_b4(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t N,
        uint32_t K,
        uint64_t gemv_args_gpu_addr,
        bool fast_sc_10_246 = false) const;

    uint32_t encode_superop_attn_b1(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t superop_args_gpu_addr,
        bool folded,
        bool fast_sc_10_246 = false) const;

    uint32_t encode_wob_hcpost_b1(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint32_t N,
        uint64_t wob_hcpost_args_gpu_addr,
        bool fast_sc_10_246 = false) const;

    uint32_t encode_mhc_b1_norm_from_pre_hsq(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t norm_args_gpu_addr) const;

    // UP2-P10: Split stage-1 partial / stage-2 reduce entry points (batched 3x dspark_wkv SK=4).
    uint32_t encode_nax_gemm_partial(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override = nullptr) const;

    uint32_t encode_nax_gemm_reduce(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        DenseOpKind op,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint64_t gemm_args_gpu_addr,
        const DenseRegimePlan* plan_override = nullptr) const;

    // UP3-P9 (RT2-D3-14): Precompute FP32 [2, 2, M, 32] chunk-local m-indexed RoPE table once per chunk.
    uint32_t encode_precompute_chunk_rope_tables(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint32_t M,
        uint64_t rope_precompute_args_gpu_addr) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

#endif // __OBJC__

} // namespace omlx::v41::p4

// ============================================================================
// 3. C-ABI EXPORTS (For Python ctypes / nanobind & Pillar 1 Runtime Wiring)
// ============================================================================
extern "C" {

// Compile p4_dense_mxfp8_nax.metal live under MTLLanguageVersion4_1 + MTLMathModeSafe,
// verify all ABI static_asserts on GPU, and return 0 on PASS (non-zero on error).
int v41_p4_compile_and_verify_metal41(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    char* err_buf,
    size_t err_buf_len);

// Exhaustive 65,536 (E4M3FN x UE8M0) GPU decode verification:
// verifies overflow-safe *256-first / *128-at-sc0 decoder produces 0 mismatches across
// ALL 254*255 finite pairs in sc in [0..254] (ZERO subnormal filtering! 0 sign-wrap at
// sc>=248, 0 0*Inf=NaN at sc>=247, 0 FTZ at sc==0, and 100.000% exact BF16 across [10..246]).
struct V41P4DecodeAuditResult {
    int32_t  status;
    uint32_t finite_pairs_tested;
    uint32_t mismatches_all_0_254;
    uint32_t mismatches_tgbf16_10_246;
    uint32_t sign_wrap_errors_ge248;
    uint32_t zero_inf_nan_errors_ge247;
    uint32_t ftz_errors_sc0;
    uint32_t subnormal_ref_count_0_9;
    uint32_t subnormal_mismatch_count_0_9;
};
int v41_p4_run_decode_audit(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4DecodeAuditResult* out_result);

// UP6-P2 exhaustive 65,536 (code7, sc) E3M3 GPU decode audit across all sc in [0..255].
int v41_p4_run_e3m3_decode_audit(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    uint32_t unpack_mode,
    uint16_t* out_bf16_65536);

// Full runtime correctness + OOB canary + RelL2 parity suite across:
//   - M in {1, 2, 3, 37, 64, 128, 255, 256, 2048}
//   - All Core-5 + engram.wkv + indexer.wq_b ops
//   - wq_b+RoPE pre-RoPE bf16 rounding + layer-specific 10K (L0..1) vs 40K YaRN (L2..39) + MultiSeqMeta
//   - wo_a runtime-M-guarded strided 8x[1024,4096] + fused act_quant with 512 KiB canary buffer
//   - shared_w13_swiglu_aq upper-only gate<=10, up in [-10,10] + group-32 act_quant
struct V41P4CorrectnessReport {
    int32_t  status;
    uint32_t oob_canary_violations;
    double   fp32_accum_rel_l2;
    double   max_rel_l2_generic;
    double   max_rel_l2_wqa_wkv;
    double   max_rel_l2_wqb_rope_l0_10k;
    double   max_rel_l2_wqb_rope_l2_40k;
    double   max_rel_l2_wqb_multiseq;
    double   max_rel_l2_woa_aq;
    double   max_rel_l2_shared_swiglu;
    double   max_rel_l2_b1_gemv;
    double   max_rel_l2_b2_b3_gemv;
    uint32_t max_bf16_ulp_all_ops;
    uint32_t woa_m1_oob;
    uint32_t woa_m37_oob;
    uint32_t woa_m255_oob;
    uint32_t woa_m2048_oob;
    uint32_t all_ops_gm_matrix_cases_tested;
    uint32_t all_ops_gm_matrix_oob;
    double   max_rel_l2_gm_overrides;
    uint32_t max_bf16_ulp_gm_overrides;
    uint32_t gemv_unaligned_n_cases_tested;
    uint32_t gemv_unaligned_n_oob;
    double   max_rel_l2_gemv_unaligned_n;
};
int v41_p4_run_correctness_and_canary_suite(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4CorrectnessReport* out_report);

// Live M5 Ultra 3-regime performance benchmark suite (turbo-locked):
//   - B=1 Cold-40L Dense+Shared (6.487 GB >> SLC, 240 causal MTL4 barriers): target <= 7.5 ms
//   - B=256 Core-5 40L (BM=32/64 + Split-K): target <= 37.0 ms
//   - M=4096 Core-5 40L Prefill (BM=64, 16 KB tg_pool coalesced bf16): target >= 112.0 TF/s
struct V41P4BenchReport {
    int32_t status;
    double  b1_core5_causal_ms;
    double  b1_core5_causal_gbps;
    double  b1_core5_0bar_ms;
    double  b1_core5_0bar_gbps;
    double  b256_core5_ms;
    double  b256_core5_tflops;
    double  b256_wqa_wkv_ms;
    double  b256_wqb_rope_ms;
    double  b256_woa_ms;
    double  b256_wob_ms;
    double  b256_shared_w13_ms;
    double  b256_shared_w2_ms;
    double  m4096_core5_ms;
    double  m4096_core5_tflops;
    double  m4096_wqa_wkv_ms;
    double  m4096_wqb_rope_ms;
    double  m4096_woa_ms;
    double  m4096_wob_ms;
    double  m4096_shared_w13_ms;
    double  m4096_shared_w2_ms;
};
int v41_p4_run_perf_benchmark(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4BenchReport* out_report);

// C-ABI wrapper for build_layer_rope_tables so tests verify exact parity vs language.py::_rope_table.
void v41_p4_build_layer_rope_tables(
    uint32_t layer_idx,
    uint32_t max_pos,
    float* cos_out,
    float* sin_out);

// C-ABI wrapper for build_inline_rope_params (compress_rope_theta=160000.0f, orig=65536, factor=16.0f, NO mscale).
void v41_p4_build_inline_rope_params(V41InlineRopeParams* out_params);

// Option 3B WT-1B verification suite: tests k_p4_gemv_n32_8sg_b4 (M=4 wo_b & dual wq_a+wkv),
// select_shared_w2_concurrent_regime (SK=1), and all 4 Inline YaRN RoPE kernels across pos 0..4,000,000!
struct V41P4Option3BReport {
    int32_t  status;
    double   b4_wob_rel_l2;
    uint32_t b4_wob_max_ulp;
    double   b4_dual_rel_l2;
    uint32_t b4_dual_max_ulp;
    double   shared_w2_sk1_rel_l2;
    uint32_t shared_w2_sk1_dispatches;
    double   inline_rope_gemv_b1_rel_l2;
    double   inline_rope_gemv_bn_rel_l2;
    double   inline_rope_nax_sk1_rel_l2;
    double   inline_rope_nax_skn_rel_l2;
    uint32_t inline_rope_max_ulp;
    uint32_t oob_violations;
};
int v41_p4_run_option3b_verify(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4Option3BReport* out_report);

// UP-2 v3 Pillar 4 GPU verification suite (strictly run via FIFO queue on M5 Ultra):
// Verifies BW-1 (plain + folded, 3 consecutive launches, ap2/ap3, bypass_idx),
// BW-3 (wo_b+hc_post_attn+partial_hsq[320]+norm_from_pre_hsq), BW-5 (M=2..4 fused),
// WbTg16K (BM=32/48/64/72/96/128, RF & LF, non-multiple M, done_ptr==0 post-check),
// BM={24,72,96}, kSharedW13SwiGLU M=37 (rows 32..36!), and all 4 8-SG reducers.
struct V41P4Up2VerifyReport {
    int32_t  status;
    uint32_t oob_violations;
    uint32_t done_nonzero_violations;
    uint32_t bw1_plain_launches;
    double   bw1_plain_q_rel_l2;
    double   bw1_plain_kv_rel_l2;
    uint32_t bw1_bypass_wasted_writes;
    uint32_t bw1_ap2_bytes_mismatched;
    uint32_t bw1_ap3_bytes_mismatched;
    double   bw3_hnew_rel_l2;
    double   bw3_x_rel_l2;
    double   bw5_c256_m3_rel_l2;
    double   bw5_b4_woa_rel_l2;
    double   bw5_b4_swiglu_rel_l2;
    double   bw5_b4_wqb_rel_l2;
    uint32_t wb16k_cases_tested;
    double   wb16k_max_rel_l2;
    double   swiglu_m37_tail_rel_l2;
    double   bm24_72_96_max_rel_l2;
    double   red8sg_max_rel_l2;
};
int v41_p4_run_up2_p04_verify(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4Up2VerifyReport* out_report);

// UP6-TB1: Exhaustive 16,384-pair E2M3 (code[0..63] x sc_raw[0..255]) GPU decode audit
// (both reuse_s_orig=false and reuse_s_orig=true -> 32,768 total checks per variant)
// verifying half2 direct scale [113..128], float [6..240], edge pre=16384.0f [241..254],
// sc_raw==255 -> 0x7FC0 qNaN, sc_eff [0..5] bit-exact RNE BF16, 0 spurious +Inf/sign-wrap,
// and optional nz_03125 half2 fmax.
struct V41P4E2M3DecodeAuditResult {
    int32_t  status;
    uint32_t pairs_tested;
    uint32_t zero_mismatches_all_0_254;
    uint32_t zero_mismatches_h2_113_128;
    uint32_t nz_mismatches_all_0_254;
    uint32_t nz_mismatches_h2_113_128;
    uint32_t inf_or_sign_wrap_errors;
    uint32_t ftz_errors_sc0;
};
int v41_p4_run_e2m3_decode_audit(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4E2M3DecodeAuditResult* out_result);

} // extern "C"

#endif // !__METAL_VERSION__
