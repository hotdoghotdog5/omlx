// SPDX-License-Identifier: MIT
// Pillar 2: Live-Proven W0-P2-NAX-BK64 Regime-Adaptive Decode Attention & StatePool GPU Kernels
// Shared C++20 Host + MSL 4.1 Device ABI (ZERO hand-mirrored structs, canonical v41_metal41_abi.h)
// Binding Spec: PILLARS_LOCKED_20261219T161420Z_deepseek-v41-1214-lossless_v3.md (Pillar 2)

#pragma once

#ifndef V41_ABI_PREINCLUDED
#include "../include/v41_metal41_abi.h"
#endif
#ifndef V41_UP5_ABI_PREINCLUDED
#include "../include/v41_up5_dfly2_abi.h"
#endif

#ifdef __METAL_VERSION__
  #define V41_DEV_PTR(T)       device T*
  #define V41_DEV_CONST_PTR(T) device const T*
#else
  #define V41_DEV_PTR(T)       uint64_t
  #define V41_DEV_CONST_PTR(T) uint64_t
#endif

// ============================================================================
// 1. SHARED C++20 / MSL 4.1 KERNEL ARGUMENT STRUCTS
//    All pointers come directly from canonical BatchedV41StatePool & runtime buffers.
//    NOTE: Q is non-const device bfloat* per MPPTensorOpsMatMul2dImpl.h:4385!
// ============================================================================

struct V41_ALIGNAS(128) V41DecodeAttnArgs {
    V41_DEV_PTR(bfloat)        Q;                // [B, 64, 512] non-const per :4385! (ROPE_Q = 0!)
    V41_DEV_CONST_PTR(uint8_t) win_ring;         // [40, 256, 128, 528] circular ring (660 MiB)
    V41_DEV_CONST_PTR(uint8_t) kv_slabs[16];     // Multi-slab [N_slab_pages, 128, 288] (from BatchedV41StatePool)
    V41_DEV_CONST_PTR(int32_t) page_table;       // [4, 256, 16384] LAYER-MAJOR (64 MiB)!
    V41_DEV_CONST_PTR(int32_t) topk_idx;         // [B, 512] compressed row indices (-1 = masked)
    V41_DEV_CONST_PTR(int32_t) slot_pos;         // [256] StatePool slot_pos
    V41_DEV_CONST_PTR(uint16_t) active_slots;    // [B] batch->StatePool slot mapping (nullptr -> identity b)
    V41_DEV_CONST_PTR(float)   attn_sink;        // [64] FP32 attention sinks (unified ONCE)
    V41_DEV_CONST_PTR(float)   rope_cos;         // [B, 32] FP32 cos for conjugate-RoPE(448..511)
    V41_DEV_CONST_PTR(float)   rope_sin;         // [B, 32] FP32 sin for conjugate-RoPE(448..511)
    V41_DEV_PTR(float)         part_o;           // [B, SK, 64, 512] FP32 Split-K partial O
    V41_DEV_PTR(float)         part_m;           // [B, SK, 64] FP32 Split-K partial max
    V41_DEV_PTR(float)         part_l;           // [B, SK, 64] FP32 Split-K partial denom
    V41_DEV_PTR(bfloat)        out_bf;           // [B, 64, 512] BF16 output (raw or fused epilogue)
    uint32_t B;
    uint32_t layer_idx;
    uint32_t kv_src_idx;       // 0..3 for {L2..7, L8..13, L14..19, L20..39}, 0xFF for L0..1
    uint32_t ratio;            // 0 (L0..1), 2 (L2..19), 1 (L20..39)
    uint32_t SK;               // Split-K factor (>= 1)
    uint32_t do_epilogue;      // 1 = fused conj-RoPE(448..511) + group-32 E4M3 act_quant, 0 = raw BF16
    uint32_t kv_slab_shift;    // From BatchedV41StatePool::kv_slab_shift (0 = single slab[0])
    uint32_t kv_slab_mask;     // From BatchedV41StatePool::kv_slab_mask
    uint32_t n_kv_pages_cap;   // Upper bound check against OOB physical page indices
    uint32_t rope_mode;        // enum V41RopeMode (0=Table, 1=InlineYarn; also active if rope_sin==0)
    uint32_t force_yarn_rope;  // 1 = force 160K YaRN RoPE (layer static ratio>0 even when eff_ratio==0)
    uint32_t max_batch;        // NP-10/UP-6 PR-ABI-UP6: sp->max_batch stride (0 => kMaxBatch)
    uint32_t tb3_flags;        // UP6-TB3 opt-in (default 0): bit0=Q_MXFP8 (528 B/h), bit1=PART_O_BF16 (norm bf16)
};
enum V41P2Tb3Flags : uint32_t {
    kP2Tb3FlagNone      = 0u,
    kP2Tb3FlagQMxfp8    = (1u << 0), // Causal per-32 MXFP8 Q [B, 64, 528]
    kP2Tb3FlagPartOBf16 = (1u << 1), // Normalized BF16 Split-K part_o [B, SK, 64, 512]
};
V41_STATIC_ASSERT(sizeof(V41DecodeAttnArgs) == 384, "V41DecodeAttnArgs must be 384 B (3x128 B)");
V41_HOST_STATIC_ASSERT(alignof(V41DecodeAttnArgs) == 128, "V41DecodeAttnArgs align 128");

// ============================================================================
// 1B. O3B-P1 VERIFY ATTENTION PIPELINE STRUCTS (0 B AGX3 SPILL, R <= 64 TREES)
//     - rt1_union_pairwise_merge_tree (0 B spill, uint64_t masks)
//     - rt2_remap_topk_to_union       (0 B spill)
//     - rt2_fused_paged_dedup_unpack_bf16 (0 B spill, 8-grp dedup & B<=2 direct)
//     - rt2_batched_v3_short_verify   (10,272 B SRAM, 0 B spill, Inline YaRN RoPE)
//     - v41_p2_commit_verify_accepted (transactional VerifyStageBuffer + FreedRing)
// ============================================================================

enum V41VerifyUnionFlags : uint32_t {
    kVerifyUnionNone        = 0u,
    kVerifyUnionPartitioned = (1u << 0), // NP-3 H5 partitioned union: committed [0, committed_pooled) + post-rt1 -(r_cand+2)
};

enum V41VerifyUnpackFlags : uint32_t {
    kVerifyUnpackWin          = (1u << 0), // Unpack (prior_rows + R_b) window rows to BF16
    kVerifyUnpackPool         = (1u << 1), // Unpack U pooled rows to BF16 (8 indexer layers!)
    kVerifyUnpackDirectBLe2   = (1u << 2), // B<=2 skip-union direct 1-pass unpack + compact topk
    kVerifyUnpackWinStage40L  = (1u << 3), // win_new_ptr layout is [M, num_layers, 528] VerifyStageBuffer
    kVerifyUnpackPartitioned  = (1u << 4), // NP-3 H5 partitioned union sentinel -(r_cand+2) in [U_comm..U)
    kVerifyUnpackIdentityRange = (1u << 5), // UP2-P6 (relocated from bit4)
};

// UP2-P6 Part C: Runtime selector for real NAX MODE1 64H cold-SLC A/B vs ZKC-C 64H BF16
enum V41Mode1Variant : uint32_t {
    kMode1Off              = 0u, // Existing ZKC-C / V3_SHORT BF16 path (default)
    kMode1OptionD_Bk64     = 1u, // BK=64, 12,816 B TGMem, 2x KV read, ced_exact-safe
    kMode1OptionC_Bk16D256 = 2u, // BK=16 D_chunk=256, 12,424 B TGMem, 1.5x KV read, ced_exact=false
};

struct V41_ALIGNAS(128) V41Mode1AttnArgs {
    V41_DEV_PTR(bfloat)         Q;                // [M, 64, 512] bfloat (ROPE_Q = 0)
    V41_DEV_CONST_PTR(uint8_t)  win_ring;         // [40, 256, 128, 528] uint8
    V41_DEV_CONST_PTR(uint8_t)  win_new;          // [M, 528] or [M, num_layers, 528] uint8
    V41_DEV_CONST_PTR(uint8_t)  kv_slabs[16];     // Multi-slab [N_slab_pages, 128, 288]
    V41_DEV_CONST_PTR(uint8_t)  comp_new_stage;   // Optional [M_stage, 288] staged candidate pooled rows
    V41_DEV_CONST_PTR(int32_t)  page_table;       // [4, 256, 16384] layer-major
    V41_DEV_CONST_PTR(int32_t)  topk_idx;         // [M, 512] int32 (optional when ratio==0)
    V41_DEV_CONST_PTR(int32_t)  slot_pos;         // [256] int32
    V41_DEV_CONST_PTR(uint16_t) active_slots;     // [B] uint16
    V41_DEV_CONST_PTR(uint32_t) seq_offsets;      // [B+1] uint32
    V41_DEV_CONST_PTR(uint32_t) seq_lens;         // [B] uint32
    V41_DEV_CONST_PTR(uint16_t) tree_depth;       // Optional [M] uint16
    V41_DEV_CONST_PTR(uint64_t) tree_anc_mask;    // Optional [M] uint64
    V41_DEV_CONST_PTR(float)    attn_sink;        // [64] FP32
    V41_DEV_PTR(bfloat)         out_bf;           // [M, 64, 512] bfloat
    uint32_t B;
    uint32_t R_uniform;
    uint32_t total_q;
    uint32_t layer_idx;
    uint32_t num_layers;
    uint32_t kv_src_idx;
    uint32_t ratio;
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t flags;             // bit 0: win_stage_40l, bit 1: ced_exact_invariance
    float    scale;
    V41_DEV_CONST_PTR(float)    inline_rope_ptr;  // UP2-P6 FIXABLE-3: V41InlineRopeParams* for conjugate inv-RoPE(448..511)
    uint32_t do_epilogue;       // 1 = fused conj inv-RoPE(448..511) + group-32 E4M3FN act_quant
    uint32_t use_10k_rope;      // 1 = L0..L1 10K, 0 = L2..L39 160K YaRN
    uint32_t max_batch;         // 0 -> kMaxBatch (256)
    uint32_t _pad_m1[19];
};
V41_STATIC_ASSERT(sizeof(V41Mode1AttnArgs) == 384, "V41Mode1AttnArgs must be 384 B (3x128 B)");
V41_HOST_STATIC_ASSERT(alignof(V41Mode1AttnArgs) == 128, "V41Mode1AttnArgs align 128");
V41_STATIC_ASSERT(V41_OFFSETOF(V41Mode1AttnArgs, inline_rope_ptr) == 288, "V41Mode1AttnArgs::inline_rope_ptr offset 288");

// UP2-P6 Part C: Opt-in BQ_R=2 same-branch pair descriptor & GPU pair_union args (8x hoisted!)
struct V41_ALIGNAS(64) V41Mode1BqR2PairUnionArgs {
    V41_DEV_CONST_PTR(int32_t)  topk_raw_ptr;     // [M, 512] sorted ascending (leading -1 ok)
    V41_DEV_CONST_PTR(uint64_t) tree_anc_mask_ptr;// [M] ancestor bitmasks (required for same-branch!)
    V41_DEV_CONST_PTR(uint32_t) seq_offsets_ptr;  // [B+1] ragged offsets (0 -> b * R_uniform)
    V41_DEV_CONST_PTR(uint32_t) seq_lens_ptr;     // [B] ragged R_b (0 -> R_uniform)
    V41_DEV_PTR(int32_t)        pair_union_idx;   // [max_pairs, 1024] merged sorted unique ids
    V41_DEV_PTR(uint32_t)       pair_union_cnt;   // [max_pairs] unique count U_pair
    V41_DEV_PTR(uint32_t)       pair_rows;        // [max_pairs, 2] (row_a, row_b; row_b==0xFFFFFFFFu for odd/R==1)
    uint32_t B;
    uint32_t R_uniform;
    uint32_t max_pairs;
    uint32_t _pad_pu;
};
V41_STATIC_ASSERT(sizeof(V41Mode1BqR2PairUnionArgs) == 128, "V41Mode1BqR2PairUnionArgs must be 128 B");

enum V41VerifyCommitFlags : uint32_t {
    kVerifyCommitNone              = 0u,
    kVerifyCommitUseStagedEngram   = (1u << 0), // Copy pre-staged engram_hist_stage[b][0..2]
    kVerifyCommitPartialByNode     = (1u << 1), // Standardized VerifyStageBuffer per-node layout: [max_rows_m, 3, 512] fp32 (required for R_b > 2 / trees)
    kVerifyCommitReleaseSpecPages  = (1u << 2), // Release speculative pages > new_last_lpage into FreedPagesRing
};

struct V41_ALIGNAS(128) V41VerifyUnionArgs {
    V41_DEV_CONST_PTR(int32_t)  topk_raw_ptr;      // [M_total, 512] sorted ascending (leading -1 ok)
    V41_DEV_PTR(int32_t)        union_idx_ptr;     // [B, max_u] ascending committed + post-rt1 -(r_cand+2) staged
    V41_DEV_PTR(uint64_t)       union_qmask_ptr;   // [B, max_u] uint64_t bitmask (R <= 64)
    V41_DEV_PTR(uint32_t)       union_cnt_ptr;     // [2*B]: [0..B)=U_total, [B..2*B)=U_comm (when partitioned)
    V41_DEV_PTR(int32_t)        scratch_k_ptr;     // [B, 2, scratch_stride] int32_t ping-pong keys
    V41_DEV_PTR(uint64_t)       scratch_m_ptr;     // [B, 2, scratch_stride] uint64_t ping-pong masks
    V41_DEV_CONST_PTR(uint32_t) seq_offsets_ptr;   // Optional [B+1] ragged offsets (0 -> b * R_uniform)
    V41_DEV_CONST_PTR(uint32_t) seq_lens_ptr;      // Optional [B] ragged R_b (0 -> R_uniform)
    uint32_t B;
    uint32_t R_uniform;                            // 1..64
    uint32_t max_u;                                // Output stride per seq in union_idx_ptr (<= R_max * 512)
    uint32_t scratch_stride;                       // Ping-pong stride per half (>= R_max * 512)
    uint32_t flags;                                // enum V41VerifyUnionFlags
    uint32_t ratio;                                // 0, 1, or 2 (used when kVerifyUnionPartitioned)
    uint32_t start_pos_uniform;                    // Fallback when slot_pos_ptr == 0
    uint32_t num_pooled_uniform;                   // Fallback when slot_pos_ptr == 0
    V41_DEV_CONST_PTR(int32_t)  slot_pos_ptr;      // Optional [256] pre-verify last pos
    V41_DEV_CONST_PTR(uint16_t) active_slots_ptr;  // Optional [B] slot mapping
    V41_DEV_CONST_PTR(uint64_t) tree_anc_mask_ptr; // Optional [M] tree ancestor bitmasks
    V41_DEV_CONST_PTR(uint16_t) tree_depth_ptr;    // Optional [M] tree depth_r
};
V41_STATIC_ASSERT(sizeof(V41VerifyUnionArgs) == 128, "V41VerifyUnionArgs must be 128 B");

V41_CONSTEXPR uint32_t kVerifyZkcMaxMicrobatches = 4u;
V41_CONSTEXPR uint32_t kVerifyZkcBaseStride      = 33u; // kVerifyMaxB (32) + 1
V41_CONSTEXPR uint32_t kVerifyZkcIndFastUnpack   = 0u;
V41_CONSTEXPR uint32_t kVerifyZkcIndFastAttn     = 1u;
V41_CONSTEXPR uint32_t kVerifyZkcIndMbUnpackBase = 2u;  // [2..5]
V41_CONSTEXPR uint32_t kVerifyZkcIndMbAttnBase   = 6u;  // [6..9]
V41_CONSTEXPR uint32_t kVerifyZkcIndSlots        = 10u; // 10 * 3 * 4 B = 120 B (alloc >= 256 B)

struct V41_ALIGNAS(128) V41VerifyUnionBaseArgs {
    V41_DEV_CONST_PTR(uint32_t) union_cnt_ptr;   // [2*B_total] U_b counts in [0..B_total)
    V41_DEV_PTR(uint32_t)       union_base_ptr;  // [(num_mb+1) * kVerifyZkcBaseStride] exclusive prefix sums
    V41_DEV_PTR(uint32_t)       ind_args_ptr;    // Optional [10 * 3] indirect dispatch triples
    uint32_t B_total;                            // Full batch size (<= 32)
    uint32_t total_q;                            // Full verify query count M
    uint32_t pool_bf_cap_rows;                   // verify_pool_bf capacity in rows (e.g. 65536 for 64 MiB)
    uint32_t max_u_per_seq;                      // Per-seq cap (union_idx_stride)
    uint32_t num_mb;                             // Microbatch count in [1..4]
    uint32_t zkc_c_enabled;                      // 1 => enable fast_all_fit single-pass + cross-layer persistence; 0 => force multi-MB when num_mb>0
    uint32_t mb_b_starts[kVerifyZkcMaxMicrobatches]; // Start seq index of each microbatch
    uint32_t mb_b_lens[kVerifyZkcMaxMicrobatches];   // Seq count of each microbatch
    uint32_t mb_total_q[kVerifyZkcMaxMicrobatches];  // Query count M_g of each microbatch
    uint32_t _pad_ub[8];
};
V41_STATIC_ASSERT(sizeof(V41VerifyUnionBaseArgs) == 128, "V41VerifyUnionBaseArgs must be 128 B");

struct V41_ALIGNAS(128) V41VerifyFusedUnpackArgs {
    V41_DEV_CONST_PTR(uint8_t)  win_ring_ptr;       // [40, 256, 128, 528] committed prior window
    V41_DEV_CONST_PTR(uint8_t)  win_new_ptr;        // [M, 528] or [M, 40, 528] candidate window rows
    V41_DEV_CONST_PTR(uint8_t)  kv_slabs[16];       // Multi-slab [N_slab_pages, 128, 288] (kv_slab_shift=17)
    V41_DEV_CONST_PTR(uint8_t)  comp_new_stage_ptr; // Optional [M_stage, 288] staged candidate pooled rows
    V41_DEV_CONST_PTR(int32_t)  page_table_ptr;     // [4, 256, 16384] layer-major
    V41_DEV_CONST_PTR(int32_t)  union_idx_ptr;      // [B_total, union_idx_stride] sorted int32
    V41_DEV_CONST_PTR(uint32_t) union_cnt_ptr;      // [2 * B_total] uint32 ([0..B_tot)=U, [B_tot..2*B_tot)=U_comm)
    V41_DEV_CONST_PTR(int32_t)  topk_in_ptr;        // [M, 512] int32
    V41_DEV_PTR(bfloat)         out_win_bf_ptr;     // [B, win_stride, 512] bfloat
    V41_DEV_PTR(bfloat)         out_pool_bf_ptr;    // Packed [pool_bf_cap_rows, 512] or [B, max_u, 512] bfloat
    V41_DEV_PTR(uint32_t)       out_topk_ptr;       // [M, 512] uint32 compact [0..U-1] or 0xFFFFFFFFu
    V41_DEV_CONST_PTR(int32_t)  slot_pos_ptr;       // Optional [256] pre-verify last pos (0 -> start_pos_uniform-1)
    V41_DEV_CONST_PTR(uint16_t) active_slots_ptr;   // Optional [B] slot mapping (0 -> b)
    V41_DEV_CONST_PTR(uint32_t) seq_offsets_ptr;    // Optional [B+1] ragged offsets (0 -> b * R_uniform)
    V41_DEV_CONST_PTR(uint32_t) seq_lens_ptr;       // Optional [B] ragged R_b (0 -> R_uniform)
    V41_DEV_CONST_PTR(uint16_t) tree_depth_ptr;     // Optional [M] tree depth_r (0 -> linear r)
    uint32_t B;
    uint32_t R_uniform;
    uint32_t max_u;              // Max per-seq pooled rows (used when union_base_ptr == 0 or direct)
    uint32_t win_stride;         // Stride per seq in out_win_bf_ptr (>= 128 + R_max)
    uint32_t layer_idx;
    uint32_t start_pos_uniform;  // Used when slot_pos_ptr == 0
    uint32_t prior_rows_uniform; // Used when slot_pos_ptr == 0 (<= 128)
    uint32_t kv_src_idx;
    uint32_t num_pooled_uniform; // Used when slot_pos_ptr == 0
    uint32_t ratio;              // 0, 1, or 2
    uint32_t slab_shift;         // 17u (0 = single slab[0])
    uint32_t slab_mask;          // 0x1FFFFu
    uint32_t n_pages_cap;
    uint32_t flags;              // enum V41VerifyUnpackFlags
    uint32_t num_layers;         // 40u
    uint32_t _pad_align_fu;      // explicit 8-byte alignment for tree_anc_mask_ptr
    V41_DEV_CONST_PTR(uint64_t) tree_anc_mask_ptr; // Optional [M] tree ancestor bitmasks (0 -> linear)
    V41_DEV_CONST_PTR(uint32_t) union_base_ptr;    // Optional [B] base row offset into out_pool_bf_ptr (0 -> b * max_u)
    uint32_t union_idx_stride;                     // Stride per seq in union_idx_ptr (0 -> max_u)
    uint32_t pool_bf_cap_rows;                     // Cap in rows of out_pool_bf_ptr (0 -> B * max_u)
    uint32_t mb_b_start;                           // Sequence offset into unshrunk union_idx_ptr / union_cnt_ptr
    uint32_t mb_b_total;                           // Full batch size B_total (0 -> B) for union_cnt_ptr[B_total + b]
    uint32_t max_batch;                            // NP-10/UP-6 PR-ABI-UP6: sp->max_batch stride (0 => kMaxBatch)
    uint32_t _pad_fu_up5_align;                    // explicit 8-byte alignment for union_offsets_ptr
    V41_DEV_CONST_PTR(uint32_t) union_offsets_ptr;       // UP5-P2: Optional [B+1] ragged offsets (0 -> union_base_ptr / equal-stride)
    V41_DEV_PTR(uint32_t)       union_overflow_ptr;      // UP5-P2: Optional [1] atomic overflow count
    V41_DEV_PTR(uint32_t)       union_overflow_flag_ptr; // UP5-P2: Optional [1] 0=fits pool_cap, 1=overflow
    uint32_t pool_cap_rows;                              // UP5-P2: Ragged pool capacity (0 -> pool_bf_cap_rows)
    uint32_t _pad_fu;
};
V41_STATIC_ASSERT(sizeof(V41VerifyFusedUnpackArgs) == 384, "V41VerifyFusedUnpackArgs must be 384 B (3x128 B)");

struct V41_ALIGNAS(128) V41VerifyV3ShortParams {
    V41_DEV_CONST_PTR(uint32_t) seq_offsets_ptr; // Optional [B+1] ragged offsets (0 -> b * R_uniform)
    V41_DEV_CONST_PTR(uint32_t) seq_lens_ptr;    // Optional [B] ragged R_b (0 -> R_uniform)
    V41_DEV_CONST_PTR(int32_t)  slot_pos_ptr;    // Optional [256] pre-verify last pos (0 -> start_pos_uniform-1)
    V41_DEV_CONST_PTR(uint16_t) active_slots_ptr;// Optional [B] slot mapping (0 -> b)
    V41_DEV_CONST_PTR(uint16_t) tree_depth_ptr;  // Optional [M_total] tree depth_r (0 -> popcount(tmask)-1 or qi)
    uint32_t B;
    uint32_t R_uniform;          // Used when seq_offsets_ptr == 0
    uint32_t total_q;            // Total verify query rows M = sum(R_b)
    uint32_t max_u;              // Stride per seq in pool_bf (when union_base_ptr == 0) & idx bound
    uint32_t win_stride;         // Stride per seq in win_bf
    uint32_t prior_rows_uniform; // Used when slot_pos_ptr == 0
    uint32_t start_pos_uniform;  // Used when slot_pos_ptr == 0
    uint32_t ratio;              // 0, 1, or 2
    uint32_t topk_k;             // 512 or 0
    uint32_t is_tree;            // 1 = arbitrary R<=64 tree via tmask_sh[64], 0 = linear causal
    uint32_t fuse_epi;           // 1 = fused inv-RoPE + MXFP8 act_quant epilogue
    uint32_t rope_mode;          // enum V41RopeMode (1 = InlineYarn, 0 = Table)
    uint32_t use_10k_rope;       // 1 = L0..L1 10K, 0 = L2..L39 160K YaRN
    uint32_t win_size;           // kWinSize = 128u
    float    scale;              // 1.0f / sqrt(512.0f)
    uint32_t _pad_v3s_align;     // explicit 8-byte alignment for union_base_ptr
    V41_DEV_CONST_PTR(uint32_t) union_base_ptr;  // Optional [B] base row offset into pool_bf (0 -> b * max_u)
    uint32_t pool_bf_cap_rows;   // Hard upper bound in pool_bf rows (0 = legacy unbounded b*max_u+max_u)
    uint32_t max_batch;          // NP-10 runtime max_slots
    uint32_t _pad_v3s[2];
};
V41_STATIC_ASSERT(sizeof(V41VerifyV3ShortParams) == 128, "V41VerifyV3ShortParams must be 128 B");

// NP-3 Live-Silicon-Proven 0 B-Spill bf16_sd2_unpack_sk (M=2..40 verify; SK-P permanently pruned!)
struct V41_ALIGNAS(128) V41VerifyV3ShortSkParams {
    V41_DEV_CONST_PTR(uint32_t) seq_offsets_ptr; // Optional [B+1] ragged offsets (0 -> b * R_uniform)
    V41_DEV_CONST_PTR(uint32_t) seq_lens_ptr;    // Optional [B] ragged R_b (0 -> R_uniform)
    V41_DEV_CONST_PTR(int32_t)  slot_pos_ptr;    // Optional [256] pre-verify last pos (0 -> start_pos_uniform-1)
    V41_DEV_CONST_PTR(uint16_t) active_slots_ptr;// Optional [B] slot mapping (0 -> b)
    V41_DEV_CONST_PTR(uint16_t) tree_depth_ptr;  // Optional [M_total] tree depth_r (0 -> popcount(tmask)-1 or qi)
    V41_DEV_CONST_PTR(uint32_t) union_base_ptr;  // Optional [B] base row offset into pool_bf (0 -> b * max_u)
    uint32_t B;
    uint32_t R_uniform;
    uint32_t total_q;
    uint32_t max_u;
    uint32_t win_stride;
    uint32_t prior_rows_uniform;
    uint32_t start_pos_uniform;
    uint32_t ratio;
    uint32_t topk_k;
    uint32_t is_tree;
    uint32_t SK;                 // Split-K stride (guaranteed total_q * SK <= 128!)
    uint32_t win_size;           // kWinSize = 128u
    uint32_t use_10k_rope;       // 1 = L0..L1 10K, 0 = L2..L39 160K YaRN
    uint32_t fuse_epi;           // 1 = inv-RoPE + group-32 E4M3FN act_quant
    float    scale;              // 1.0f / sqrt(512.0f)
    uint32_t num_pooled_uniform; // Fallback visibility cap iff slot_pos_ptr == 0 && union_cnt_ptr == 0
    uint32_t pool_bf_cap_rows;   // Hard upper bound in pool_bf rows (0 = legacy unbounded b*max_u+max_u)
    uint32_t _pad_v3sk_align;    // explicit 8-byte alignment for union_cnt_ptr (offset 120)
    V41_DEV_CONST_PTR(uint32_t) union_cnt_ptr; // Optional [2*B] union counts for slot_pos_ptr==0 bound
};
V41_STATIC_ASSERT(sizeof(V41VerifyV3ShortSkParams) == 128, "V41VerifyV3ShortSkParams must be 128 B");

struct V41_ALIGNAS(128) V41VerifyCommitArgs {
    V41_DEV_CONST_PTR(V41VerifyStageBufferDesc) stage_desc_ptr;
    V41_DEV_PTR(BatchedV41StatePool)            state_pool_ptr;
    V41_DEV_CONST_PTR(uint32_t)                 seq_row_offsets_ptr; // Optional [B+1] (0 -> b * R_uniform)
    uint32_t B;
    uint32_t R_uniform;          // Used when seq_row_offsets_ptr == 0
    uint32_t num_layers;         // 40u
    uint32_t flags;              // enum V41VerifyCommitFlags
    uint32_t reserve_ahead_tokens; // NP-1: reserve >= R_{t+1} tokens ahead of GPU speculative page release
    uint32_t _pad_vc_align;        // offset 44..47: explicit 8 B alignment for token_map_ptr
    uint64_t token_map_ptr;        // offset 48..55: UP3-P2 mapped token_map for verify-commit engram_hist (0 B growth!)
    uint32_t token_map_len;        // offset 56..59: length of token_map_ptr table
    uint32_t comp_pad_id;          // offset 60..63: fallback pad ID for OOB raw token IDs
    uint32_t _pad_vc[16];          // offset 64..127 (64 B spare)
};
V41_STATIC_ASSERT(sizeof(V41VerifyCommitArgs) == 128, "V41VerifyCommitArgs must be 128 B");
V41_STATIC_ASSERT(alignof(V41VerifyCommitArgs) == 128, "V41VerifyCommitArgs align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41VerifyCommitArgs>, "V41VerifyCommitArgs standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyCommitArgs, flags) == 36, "V41VerifyCommitArgs::flags offset 36");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyCommitArgs, reserve_ahead_tokens) == 40, "V41VerifyCommitArgs::reserve_ahead_tokens offset 40");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyCommitArgs, token_map_ptr) == 48, "V41VerifyCommitArgs::token_map_ptr offset 48");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyCommitArgs, token_map_len) == 56, "V41VerifyCommitArgs::token_map_len offset 56");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyCommitArgs, comp_pad_id) == 60, "V41VerifyCommitArgs::comp_pad_id offset 60");

// Decode circular win_ring write: win_ring[layer_idx][slot_id][pos & 127] <- packed_in[b] (528 B)
struct V41_ALIGNAS(64) V41WinRingWriteArgs {
    V41_DEV_CONST_PTR(uint8_t)  packed_in;     // [B, 528] newly quantized window KV rows
    V41_DEV_PTR(uint8_t)        win_ring;      // [40, 256, 128, 528]
    V41_DEV_CONST_PTR(int32_t)  slot_pos;      // [256]
    V41_DEV_CONST_PTR(uint16_t) active_slots;  // [B] (nullptr -> identity b)
    uint32_t B;
    uint32_t layer_idx;
    uint32_t max_batch;        // NP-10/UP-6 PR-ABI-UP6: sp->max_batch stride (0 => kMaxBatch)
    uint32_t _pad_wr[5];
};
V41_STATIC_ASSERT(sizeof(V41WinRingWriteArgs) == 64, "V41WinRingWriteArgs must be 64 B");

// Parallel prefill race-guarded circular win_ring write:
//   MANDATORY RACE GUARD: if (local_t + 128u >= seq_len) write to (start_pos + local_t) & 127!
struct V41_ALIGNAS(64) V41PrefillWinWriteArgs {
    V41_DEV_CONST_PTR(uint8_t)      packed_in;  // [M, 528] packed prefill window rows
    V41_DEV_PTR(uint8_t)            win_ring;   // [40, max_batch, 128, 528]
    V41_DEV_CONST_PTR(MultiSeqMeta) meta;       // Canonical MultiSeqMeta from v41_metal41_abi.h
    uint32_t layer_idx;
    uint32_t total_tokens;
    uint32_t max_batch;        // NP-10/UP-6 PR-ABI-UP6: sp->max_batch stride (0 => kMaxBatch)
    uint32_t _pad_pw[7];
};
V41_STATIC_ASSERT(sizeof(V41PrefillWinWriteArgs) == 64, "V41PrefillWinWriteArgs must be 64 B");

// Exact FP32 ratio=2 Compressor decode step (Slots 4/5: partial_kv_fp32 / partial_gate_fp32)
struct V41_ALIGNAS(64) V41CompressorArgs {
    V41_DEV_CONST_PTR(float)    kv_in;         // [B, 512] FP32
    V41_DEV_CONST_PTR(float)    gate_in;       // [B, 512] FP32
    V41_DEV_PTR(float)          partial_kv;    // [256, 3, 1, 512] FP32 (1.5 MiB, UP6-P8 row-1 trim)
    V41_DEV_PTR(float)          partial_gate;  // [256, 3, 1, 512] FP32 (1.5 MiB, UP6-P8 row-1 trim)
    V41_DEV_PTR(float)          pooled_out;    // [B, 512] FP32 (valid iff (pos & 1) == 1)
    V41_DEV_CONST_PTR(int32_t)  slot_pos;      // [256]
    V41_DEV_CONST_PTR(uint16_t) active_slots;  // [B]
    uint32_t B;
    uint16_t ratio2_idx;                       // 0=L2, 1=L8, 2=L14
    uint16_t max_batch;                        // 0=legacy kMaxBatch (256), else runtime max_slots (32..256)
};
V41_STATIC_ASSERT(sizeof(V41CompressorArgs) == 64, "V41CompressorArgs must be 64 B");

// Layer-0 Slot 6 engram_hist[max_batch][3] int64 update (-1 sentinel)
struct V41_ALIGNAS(64) V41EngramHistArgs {
    V41_DEV_PTR(int64_t)        engram_hist;   // [max_batch, 3] int64
    V41_DEV_CONST_PTR(int64_t)  new_token_ids; // [B] int64
    V41_DEV_CONST_PTR(uint16_t) active_slots;  // [B]
    uint32_t B;
    uint32_t max_batch;                        // 0=legacy kMaxBatch (256), else runtime max_slots (32..256)
    uint32_t _pad_eh[8];
};
V41_STATIC_ASSERT(sizeof(V41EngramHistArgs) == 64, "V41EngramHistArgs must be 64 B");

// Layer-major page_table append for Slot 2 (pooled_pages, 288 B) or Slot 3 (index_k_pages, 68 B Split-SoA)
struct V41_ALIGNAS(128) V41PageAppendArgs {
    V41_DEV_CONST_PTR(uint8_t)  row_in;        // [B, row_bytes] (288 B or 68 B AoS)
    V41_DEV_PTR(uint8_t)        slabs[16];     // KV slabs (16) or Idx slabs (8: lo[4] + hi[4])
    V41_DEV_CONST_PTR(int32_t)  page_table;    // [4, max_batch, 16384] LAYER-MAJOR!
    V41_DEV_CONST_PTR(int32_t)  slot_pos;      // [max_batch]
    V41_DEV_CONST_PTR(uint16_t) active_slots;  // [B]
    uint32_t B;
    uint32_t kv_src_idx;                       // 0..3
    uint32_t ratio;                            // 2 (L2/L8/L14) or 1 (L20)
    uint32_t row_bytes;                        // 288 (Slot 2) or 68 (Slot 3)
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t max_batch;        // NP-10/UP-6 PR-ABI-UP6: sp->max_batch stride (0 => kMaxBatch)
    uint32_t _pad_pa[16];
};
V41_STATIC_ASSERT(sizeof(V41PageAppendArgs) == 256, "V41PageAppendArgs must be 256 B");

// UP7-P10 Wave 3 (W0-P10 gated): rt3_global_dedup_ttas args (8L ZKC-C global dedup)
// Zero edits to v41_metal41_abi.h (R8); 4-bit epoch [31:28] + 28-bit phys_key [27:0] (16 slabs / TB-2)!
struct V41_ALIGNAS(64) V41VerifyGlobalDedupArgs {
    V41_DEV_CONST_PTR(int32_t)  topk_in_ptr;        // [total_q * 512]
    V41_DEV_CONST_PTR(int32_t)  page_table_ptr;     // [4, max_batch, kMaxPagesPerSeq]
    V41_DEV_CONST_PTR(int32_t)  slot_pos_ptr;       // [max_batch]
    V41_DEV_CONST_PTR(uint16_t) active_slots_ptr;   // [B]
    V41_DEV_CONST_PTR(uint32_t) seq_offsets_ptr;    // [B + 1] or null
    V41_DEV_CONST_PTR(uint32_t) seq_lens_ptr;       // [B] or null
    V41_DEV_CONST_PTR(uint16_t) tree_depth_ptr;     // [total_q] or null
    V41_DEV_CONST_PTR(uint64_t) tree_anc_mask_ptr;  // [total_q] or null
    V41_DEV_CONST_PTR(uint8_t)  comp_new_stage_ptr; // [total_q, 288] or null
    V41_DEV_CONST_PTR(uint8_t)  kv_slabs[16];       // paged KV slabs
    V41_DEV_PTR(uint32_t)       ht_key_ptr;         // [262144] (1.00 MiB, 4b epoch [31:28])
    V41_DEV_PTR(uint32_t)       ht_val_ptr;         // [262144] (1.00 MiB)
    V41_DEV_PTR(uint32_t)       union_phys_key_ptr; // [comm_cap] (uint32_t global phys keys)
    V41_DEV_PTR(uint32_t)       global_cnt_ptr;     // [8] (zeroed ONCE on CPU before CB!)
    V41_DEV_PTR(uint32_t)       ovf_flag_ptr;       // [8] (zeroed ONCE on CPU before CB!)
    V41_DEV_PTR(uint32_t)       out_topk_ptr;       // [total_q * 512]
    V41_DEV_PTR(bfloat)         out_pool_bf_ptr;    // [staged_head + comm_cap, 512]
    uint32_t B;
    uint32_t R_uniform;
    uint32_t total_q;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t n_pages_cap;
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t start_pos_uniform;
    uint32_t num_pooled_uniform;
    uint32_t ht_mask;                               // 262143u
    uint32_t comm_cap;
    uint32_t staged_head;                           // 0u or M (H5 head-staged offset)
    uint32_t idx_ord;                               // 0..7
    uint32_t epoch;                                 // 1u..15u (4-bit epoch in [31:28])
    uint32_t max_batch;                             // runtime R16 stride
};
V41_STATIC_ASSERT(sizeof(V41VerifyGlobalDedupArgs) == 320, "V41VerifyGlobalDedupArgs must be 320 B");

#ifndef __METAL_VERSION__
// Fail-closed CPU-side tenant isolation check (vllm#61160 & SafeKV):
// returns true iff every referenced shared phys_page has popcount(owner_tenant_mask) == 1.
inline bool rt3_tenant_isolation_ok(uint64_t owner_tenant_mask) noexcept {
    return owner_tenant_mask != 0ULL && (owner_tenant_mask & (owner_tenant_mask - 1ULL)) == 0ULL;
}
inline uint32_t rt3_next_epoch(uint32_t cur_epoch, bool& need_ht_clear) noexcept {
    if (cur_epoch == 0u || cur_epoch >= 15u) {
        need_ht_clear = true;
        return 1u;
    }
    need_ht_clear = false;
    return cur_epoch + 1u;
}
#endif

#ifndef __METAL_VERSION__

#include <cstdint>
#include <string>

#include "state_pool.h"

#ifdef __OBJC__
@protocol MTL4CommandQueue;
@protocol MTL4ComputeCommandEncoder;
@protocol MTL4ArgumentTable;
@protocol MTLBuffer;
#endif

namespace omlx::v41 {

// Live-proven W0-P2-NAX-BK64 + UP2-P6 Part B adaptive decode attention regimes
enum class DecodeAttnRegime : uint32_t {
    kAuto          = 0u, // Select optimal regime from (B, ratio, max_pos, all_c_len_zero)
    kRegAluSk      = 1u, // B=1..4: 8.22 KiB, 512 TGs at B=1 SK=8, 1-pass decode-once + fp32 merge
    kBk16Hg4Swa    = 2u, // L0..L1 / C_LEN==0 at B<=8: BK=16, HG=4 (32 TGs at B=1)
    kNaxH64Bk64       = 3u, // B=8 (SK=10) & B=16..48 (B=32 SK=4): 32 heads/TG (hg=2) sharing decoded KV
    kBk128VecSk1      = 4u, // B=64: 8-SG, BK=128, vectorized bfloat4 TG stores, 1-dispatch SK=1
    kA1Bk64Sk1        = 5u, // B=128..256: 12.64 KiB, 2 TGs/core, 1-dispatch SK=1 online softmax
    kNaxH64Bk16_16sg  = 6u, // UP6-P9 opt-in A/B: BK=16, hg=1, 16-SG (512 thr), 27,564 B in-place 4x->1x decode-once
    kB1ShortT2Scalar = 7u, // UP2-P6: B=1 pos<=127 named-scalar pk0..3 T=2 kernel
    kB1Htg4SkFused   = 8u, // UP2-P6: B=1 ctx>=512 H_TG=4, SK in {5,8,10}
    kNaxVariantB     = 9u, // UP2-P6: B=8..32 NAX Variant B (<16,16,32> QK + <16,32,16> PV)
};

// UP2-P6 Part C: Strict 6-gate admission check for opt-in BQ_R=2 x 64H
inline constexpr bool can_enable_mode1_bqr2(
    bool opt_in_bqr2,
    bool ced_exact_invariance,
    uint32_t M,
    uint32_t R_b,
    uint32_t est_u_pair,
    bool same_branch_verified) noexcept {
    if (!opt_in_bqr2 || ced_exact_invariance || !same_branch_verified) return false;
    if (M < 160u || R_b < 2u) return false;
    if (M == 192u && est_u_pair > 558u) return false;
    if (est_u_pair > 640u) return false;
    return true;
}

// UP2-TB3: Strict safety gate for --opt-in-p2-fast-exp2 (NEVER MTLMathModeFast / fast::exp2!)
inline constexpr bool can_enable_p2_fast_exp2(
    bool opt_in_p2_fast_exp2,
    bool ced_exact_invariance) noexcept {
    return opt_in_p2_fast_exp2 && !ced_exact_invariance;
}

struct DecodeAttnSelection {
    DecodeAttnRegime regime = DecodeAttnRegime::kA1Bk64Sk1;
    uint32_t         sk     = 1u;
    uint32_t         hg     = 2u; // Number of head-group grid slices (1, 2, 4, or 64)
};

// Default B=1 SK=1 8-SG max_pos threshold (UP1-P04: lifted from 63 -> 127 to eliminate 54.00 MB
// coherent(device) part_o + 114 mem_device barrier sites / 14,592 dynamic barriers at ctx<=128!).
// Configurable at runtime via OMLX_V41_P2_B1_SK1_MAX_POS clamped to [63, 255] for silicon A/B.
inline constexpr int32_t kP2B1Sk1MinMaxPos     = 63;
inline constexpr int32_t kP2B1Sk1DefaultMaxPos = 127;
inline constexpr int32_t kP2B1Sk1MaxPosCap     = 255;

inline constexpr int32_t clamp_b1_sk1_max_pos(int32_t v) noexcept {
    return (v < kP2B1Sk1MinMaxPos) ? kP2B1Sk1MinMaxPos
         : ((v > kP2B1Sk1MaxPosCap) ? kP2B1Sk1MaxPosCap : v);
}

// Exact v3 Pillar 2 regime selector (guaranteed B * SK <= 128 for ALL B in [1..256]!):
//   - L0..L1 / C_LEN==0 at B<=8 -> kBk16Hg4Swa (BK=16, HG=4, SK=min(8, ceil(80/(4*B))))
//   - B=1..4                    -> UP2-P6 kB1ShortT2Scalar (pos<=127) / kB1Htg4SkFused (pos>=512) & UP1-P04 b1_sk1_max_pos
//   - B=5..8                    -> kNaxH64Bk64 (B=8: SK=10 -> 80 slices <= 128)
//   - B=9..48                   -> kNaxH64Bk64 (SK = clamp(128 / B, 2, 10) -> B=16: SK=8, B=32: SK=4, ALL B*SK <= 128!)
//   - B=49..96                  -> kBk128VecSk1 (B=64: SK=1)
//   - B=97..256                 -> kA1Bk64Sk1  (B=128..256: SK=1)
inline constexpr DecodeAttnSelection select_decode_attn_regime(
    uint32_t B,
    uint32_t ratio,
    int32_t  max_pos,
    bool     all_c_len_zero,
    DecodeAttnRegime override_regime = DecodeAttnRegime::kAuto,
    uint32_t override_sk = 0u,
    int32_t  b1_sk1_max_pos = kP2B1Sk1DefaultMaxPos) noexcept
{
    DecodeAttnSelection sel{};
    const bool c_len_zero = (ratio == 0u) || all_c_len_zero || (compute_c_len(max_pos, ratio) == 0u);

    if (override_regime != DecodeAttnRegime::kAuto) {
        sel.regime = override_regime;
        switch (override_regime) {
            case DecodeAttnRegime::kRegAluSk:
                sel.hg = 64u;
                sel.sk = (override_sk > 0u) ? override_sk : ((B == 1u && max_pos <= clamp_b1_sk1_max_pos(b1_sk1_max_pos)) ? 4u : (B == 1u ? 8u : 4u));
                break;
            case DecodeAttnRegime::kBk16Hg4Swa:
                sel.hg = 4u;
                sel.sk = (override_sk > 0u) ? override_sk : ((80u + 4u * B - 1u) / (4u * B));
                if (sel.sk > 8u) sel.sk = 8u;
                if (sel.sk < 1u) sel.sk = 1u;
                break;
            case DecodeAttnRegime::kNaxH64Bk64:
                sel.hg = 2u;
                sel.sk = (override_sk > 0u) ? override_sk : (B <= 8u ? 10u : (128u / B < 2u ? 2u : (128u / B > 10u ? 10u : 128u / B)));
                break;
            case DecodeAttnRegime::kNaxH64Bk16_16sg:
                sel.hg = 1u;
                sel.sk = (override_sk > 0u) ? override_sk : (B <= 8u ? 10u : (B <= 48u ? (128u / B < 2u ? 2u : (128u / B > 10u ? 10u : 128u / B)) : 1u));
                break;
            case DecodeAttnRegime::kBk128VecSk1:
                sel.hg = 2u;
                sel.sk = 1u;
                break;
            case DecodeAttnRegime::kNaxVariantB:
                sel.hg = 4u;
                sel.sk = (override_sk > 0u) ? override_sk : (B <= 8u ? 5u : (B <= 12u ? 3u : (B <= 16u ? 2u : 1u)));
                break;
            case DecodeAttnRegime::kB1ShortT2Scalar:
                sel.hg = 64u;
                sel.sk = (override_sk > 0u) ? override_sk : ((max_pos <= 63) ? 1u : 2u);
                break;
            case DecodeAttnRegime::kB1Htg4SkFused:
                sel.hg = 16u;
                sel.sk = (override_sk > 0u) ? override_sk : 10u;
                break;
            case DecodeAttnRegime::kA1Bk64Sk1:
            default:
                sel.hg = 2u;
                sel.sk = (override_sk > 0u) ? override_sk : 1u;
                break;
        }
        return sel;
    }

    if (c_len_zero && B <= 8u) {
        // PILLARS_LOCKED_v3 Pillar 2: L0..L1 / C_LEN==0 uses BK=16, HG=4 (matches bfloat(p_f) PV across B=1..8 & MLX!)
        sel.regime = DecodeAttnRegime::kBk16Hg4Swa;
        sel.hg = 4u;
        uint32_t sk = (80u + 4u * B - 1u) / (4u * B);
        if (sk > 8u) sk = 8u;
        if (sk < 1u) sk = 1u;
        // For very short single-token window (pos < 16), 1 split avoids empty splits
        if (max_pos < 16) sk = 1u;
        sel.sk = sk;
        return sel;
    }
    if (B == 1u) {
        const int32_t sk1_thr = clamp_b1_sk1_max_pos(b1_sk1_max_pos);
        if (max_pos <= 127) {
            sel.regime = DecodeAttnRegime::kB1ShortT2Scalar;
            sel.hg = 64u;
            sel.sk = (max_pos <= 63) ? 1u : 2u;
            return sel;
        }
        if (max_pos <= sk1_thr) {
            sel.regime = DecodeAttnRegime::kRegAluSk;
            sel.hg = 64u;
            sel.sk = 1u;
            return sel;
        }
        if (max_pos >= 512) {
            // UP2-P6 Part B: H_TG=4, SK in {5, 8, 10} (default SK=10 -> 160 TGs = 2.000 exact waves!)
            sel.regime = DecodeAttnRegime::kB1Htg4SkFused;
            sel.hg = 16u;
            sel.sk = (override_sk == 5u || override_sk == 8u || override_sk == 10u) ? override_sk : 10u;
            return sel;
        }
        sel.regime = DecodeAttnRegime::kRegAluSk;
        sel.hg = 64u;
        sel.sk = 5u;
        return sel;
    }
    if (B <= 4u) {
        sel.regime = DecodeAttnRegime::kRegAluSk;
        sel.hg = 64u;
        sel.sk = (B == 2u) ? 4u : 2u;
        return sel;
    }
    if (B <= 8u) {
        sel.regime = DecodeAttnRegime::kNaxH64Bk64;
        sel.hg = 2u;
        sel.sk = 10u;
        return sel;
    }
    if (B <= 48u) {
        sel.regime = DecodeAttnRegime::kNaxH64Bk64;
        sel.hg = 2u;
        uint32_t sk = 128u / B; // Floor division guarantees B * sk <= 128 for EVERY B in [9..48]!
        if (sk < 2u) sk = 2u;
        if (sk > 10u) sk = 10u;
        sel.sk = sk;
        return sel;
    }
    if (B <= 96u) {
        sel.regime = DecodeAttnRegime::kBk128VecSk1;
        sel.hg = 2u;
        sel.sk = 1u;
        return sel;
    }
    sel.regime = DecodeAttnRegime::kA1Bk64Sk1;
    sel.hg = 2u;
    sel.sk = 1u;
    return sel;
}

// Compile-time exhaustive proof over ALL B in [1..256] x ALL ratios {0, 1, 2} x ALL pos regimes (DEV-04 guard!)
inline constexpr bool verify_all_batch_splitk_bounds() noexcept {
    constexpr uint32_t ratios[3] = {0u, 1u, 2u};
    constexpr int32_t  positions[5] = {0, 17, 127, 255, 1048576};
    constexpr int32_t  sk1_thrs[3]  = {63, 127, 255};
    for (int32_t thr : sk1_thrs) {
        for (uint32_t B = 1u; B <= kMaxBatch; ++B) {
            for (uint32_t r : ratios) {
                for (int32_t pos : positions) {
                    const bool cz = (compute_c_len(pos, r) == 0u);
                    const DecodeAttnSelection sel = select_decode_attn_regime(B, r, pos, cz, DecodeAttnRegime::kAuto, 0u, thr);
                    if (sel.sk > 1u && B * sel.sk > 128u) return false;
                }
            }
        }
    }
    return true;
}
static_assert(verify_all_batch_splitk_bounds(), "DEV-04 invariant: B * SK must be <= 128 for all B in [1..256]");

// NP-3 Live-Silicon-Proven Verify Attention Router (RT1-D3-13..16; SK-P permanently pruned!):
//   - M in [2..40]: bf16_sd2_unpack_sk (rt2_v3s_bf16_sk_sd2 + rt2_v3s_splitk_merge_epi, 0 B spill)
//     with SK = min(n_tiles, 128 / M) -> guarantees M * SK <= 128 (0 B extra partial RAM!)
//   - M == 1 or M >= 41: rt2_batched_v3_short_verify (SK = 1, single-dispatch)
inline constexpr uint32_t select_verify_v3_short_sk(
    uint32_t total_q,
    uint32_t ratio,
    uint32_t topk_k) noexcept
{
    if (total_q < 2u || total_q > 40u) return 1u;
    const uint32_t slots = kWinSize + ((ratio > 0u && topk_k > 0u) ? topk_k : 0u);
    const uint32_t n_tiles = (slots + 63u) >> 6; // 2 on L0..L1 (SWA-128), 10 on L2..L39 (640 slots)
    const uint32_t max_sk_mem = 128u / total_q;  // >= 3 for all total_q in [2..40]
    uint32_t sk = (n_tiles < max_sk_mem) ? n_tiles : max_sk_mem;
    if (sk < 1u) sk = 1u;
    return sk;
}

inline constexpr bool verify_all_verify_sk_bounds() noexcept {
    constexpr uint32_t ratios[3] = {0u, 1u, 2u};
    for (uint32_t m = 1u; m <= kVerifyStageCapM; ++m) {
        for (uint32_t r : ratios) {
            const uint32_t tk = (r > 0u) ? kIdxTopK : 0u;
            const uint32_t sk = select_verify_v3_short_sk(m, r, tk);
            if (m >= 2u && m <= 40u) {
                if (sk < 2u || m * sk > 128u) return false;
            } else {
                if (sk != 1u) return false;
            }
        }
    }
    return true;
}
static_assert(verify_all_verify_sk_bounds(), "NP-3 invariant: M=2..40 verify SK >= 2 and M * SK <= 128");

struct DecodeAttnPsoInfo {
    uint32_t reg_alu_sk_tgmem_bytes     = 0;
    uint32_t bk16_hg4_swa_tgmem_bytes   = 0;
    uint32_t nax_h64_bk64_tgmem_bytes      = 0;
    uint32_t nax_h64_bk16_16sg_tgmem_bytes = 0;
    uint32_t bk128_vec_sk1_tgmem_bytes  = 0;
    uint32_t a1_bk64_8sg_tgmem_bytes    = 0;
    uint32_t splitk_merge_tgmem_bytes   = 0;
    bool     compiled_msl41_math_safe   = false;
    int32_t  b1_sk1_max_pos             = kP2B1Sk1DefaultMaxPos;
};

struct DecodeAttnBenchResult {
    bool     ok = false;
    double   gpu_40l_med_ms = 0.0;
    double   gpu_40l_min_ms = 0.0;
    double   gpu_per_layer_us = 0.0;
    uint32_t regime_l0 = 0;
    uint32_t regime_l2 = 0;
    uint32_t sk_l0 = 0;
    uint32_t sk_l2 = 0;
    std::string error;
};

class DecodeAttnDispatcher {
public:
    DecodeAttnDispatcher();
    ~DecodeAttnDispatcher();

    DecodeAttnDispatcher(const DecodeAttnDispatcher&) = delete;
    DecodeAttnDispatcher& operator=(const DecodeAttnDispatcher&) = delete;

    // Compiles p2_decode_attn_bk64.metal + v41_metal41_abi.h + decode_attn_dispatch.h
    // LIVE via MTL4Compiler with MTLLanguageVersion4_1 & MTLMathModeSafe!
    bool init(StatePoolManager* pool, const std::string& shader_dir, std::string* err_out = nullptr);
    void shutdown();
    bool is_initialized() const noexcept;
    bool uses_shared_queue() const noexcept;
    bool uses_shared_compiler() const noexcept;
    DecodeAttnPsoInfo pso_info() const noexcept;
    bool is_p2_fast_exp2_enabled() const noexcept;

#ifdef __OBJC__
    // Shared-runtime injection overload (DEV-09 / Pillar 1 integration): reuses Pillar 1's
    // MTLDevice, MTL4CommandQueue, and MTL4Compiler without creating duplicate private queues/compilers!
    bool init_with_shared_runtime(
        StatePoolManager* pool,
        const std::string& shader_dir,
        id<MTLDevice> shared_device,
        id<MTL4CommandQueue> shared_queue,
        id<MTL4Compiler> shared_compiler,
        std::string* err_out = nullptr,
        bool opt_in_p2_fast_exp2 = false,
        bool ced_exact_invariance = true);

    // UP2-P6 Part C: Real NAX MODE1 64H dispatcher (Option D BK=64 / Option C BK=16 D=256)
    bool encode_mode1_64h_attn(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t mode1_args_gpu_addr,
        uint32_t total_q,
        V41Mode1Variant variant);

    // UP2-P6 Part C: Opt-in BQ_R=2 same-branch pair_union GPU helper (8x hoisted!)
    bool encode_mode1_bqr2_pair_union(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t pair_union_args_gpu_addr,
        uint32_t num_pairs);

    // Pillar 1 single-CB Metal 4.1 encoder entry points (zero CPU sync, zero new CBs!)
    bool encode_decode_attention(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu_addr,
        const V41DecodeAttnArgs& host_args,
        int32_t max_pos,
        bool all_c_len_zero,
        DecodeAttnRegime override_regime = DecodeAttnRegime::kAuto,
        uint32_t override_sk = 0u,
        std::string* err_out = nullptr);

    void encode_decode_write_win_ring(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu_addr,
        uint32_t B);

    void encode_prefill_write_win_ring_guarded(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu_addr,
        uint32_t total_tokens);

    void encode_compressor_ratio2_fp32(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu_addr,
        uint32_t B);

    void encode_update_engram_hist_l0(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu_addr,
        uint32_t B);

    void encode_append_page_row(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t args_gpu_addr,
        uint32_t B,
        uint32_t row_bytes);

    // O3B-P1 / NP-3 Verify Attention Pipeline (0 B AGX3 spill, H5 partitioned union + bf16_sd2_unpack_sk M=2..40 + V3_SHORT M>=41)
    void encode_verify_union_remap(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t union_args_gpu_addr,
        uint64_t unpack_args_gpu_addr,
        uint32_t B,
        uint32_t total_q,
        bool skip_union_if_b_le_2 = true);

    void encode_verify_compute_union_base(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t union_base_args_gpu_addr);

    void encode_verify_bf16_sk_sd2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t q_gpu_addr,
        uint64_t win_bf_gpu_addr,
        uint64_t pool_bf_gpu_addr,
        uint64_t topk_gpu_addr,
        uint64_t tree_mask_u64_gpu_addr,
        uint64_t part_o_gpu_addr,
        uint64_t part_m_gpu_addr,
        uint64_t part_l_gpu_addr,
        uint64_t sinks_gpu_addr,
        uint64_t inline_rope_gpu_addr,
        uint64_t out_bf_gpu_addr,
        uint64_t params_gpu_addr,
        uint32_t total_q,
        uint32_t eff_sk,
        bool q_mxfp8 = false);

    void encode_verify_fused_dedup_unpack(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t unpack_args_gpu_addr,
        uint32_t B,
        uint32_t max_rows_per_seq);

    // Indirect grid X is (max_u + 3u) >> 2 (pooled rows only); rejects kVerifyUnpackWin fail-closed!
    bool encode_verify_fused_dedup_unpack_indirect(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t unpack_args_gpu_addr,
        uint64_t indirect_triple_gpu_addr,
        uint32_t flags);

    void encode_verify_batched_tree_v3_short_epi_indirect(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t q_gpu_addr,
        uint64_t win_bf_gpu_addr,
        uint64_t pool_bf_gpu_addr,
        uint64_t topk_gpu_addr,
        uint64_t sinks_gpu_addr,
        uint64_t rope_cos_or_params_gpu_addr,
        uint64_t rope_sin_opt_gpu_addr,
        uint64_t tree_mask_u64_gpu_addr,
        uint64_t out_bf_gpu_addr,
        uint64_t params_gpu_addr,
        uint64_t indirect_triple_gpu_addr,
        bool fuse_epi = true,
        bool q_mxfp8 = false);

    void encode_verify_batched_tree_v3_short_epi(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t q_gpu_addr,
        uint64_t win_bf_gpu_addr,
        uint64_t pool_bf_gpu_addr,
        uint64_t topk_gpu_addr,
        uint64_t sinks_gpu_addr,
        uint64_t rope_cos_or_params_gpu_addr,
        uint64_t rope_sin_opt_gpu_addr,
        uint64_t tree_mask_u64_gpu_addr,
        uint64_t out_bf_gpu_addr,
        uint64_t params_gpu_addr,
        uint32_t total_q,
        bool fuse_epi = true,
        bool q_mxfp8 = false);

    void encode_verify_commit_accepted(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t commit_args_gpu_addr,
        uint32_t B);

    // UP5-P2 Ragged U4 prefix-sum plan, scatter & 1D flat indirect pool unpack
    void encode_verify_ragged_union_plan_and_remap(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t union_args_gpu_addr,
        uint64_t plan_args_gpu_addr,
        uint64_t unpack_args_gpu_addr,
        uint32_t B,
        uint32_t total_q);

    void encode_verify_pool_unpack_flat1d_indirect(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t unpack_args_gpu_addr,
        uint64_t indirect_args_gpu_addr);

    static inline uint32_t select_verify_r_tile(uint32_t verify_r_max) noexcept {
        return (verify_r_max >= 32u) ? 32u : 16u;
    }

    // UP7-P10 Wave 3 (W0-P10 gated): rt3_global_dedup_ttas 2-wave concurrent pipeline
    bool encode_verify_rt3_global_dedup_wave1(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t rt3_args_gpu_addr,
        uint32_t B,
        uint64_t owner_tenant_mask,
        std::string* err_out = nullptr);

    void encode_verify_rt3_global_dedup_wave2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t rt3_args_gpu_addr,
        uint32_t total_q,
        uint32_t persistent_tgs = 320u);

    void encode_rt3_zero_u32(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t dst_gpu_addr,
        uint64_t count_param_gpu_addr,
        uint32_t count_u32);

    // Track B TB-2 Opt-In Rotated-Domain Decode Attention (B1 Q+O Split-Softmax / B2 wo_a-absorbed)
    void encode_turbo_rotated_decode_attention(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t turbo_args_gpu_addr,
        uint32_t B);

    // Track B TB-2 Opt-In Rotated-Domain Multi-Token / Tree Verify Attention (B1 & B2)
    void encode_turbo_rotated_verify_attention(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> arg_table,
        uint64_t turbo_verify_args_gpu_addr,
        uint32_t total_q);
#endif

    // Standalone synchronous GPU execution helpers (used by statepool_bridge.py & tests)
    bool run_decode_attention_sync(
        const uint16_t* q_bf16,          // [B, 64, 512]
        const float*    attn_sink,       // [64]
        const float*    rope_cos,        // [B, 32]
        const float*    rope_sin,        // [B, 32]
        const uint16_t* active_slots,    // [B] (nullable -> 0..B-1)
        uint32_t        B,
        uint32_t        layer_idx,
        bool            do_epilogue,
        uint16_t*       out_bf16,        // [B, 64, 512]
        DecodeAttnRegime override_regime = DecodeAttnRegime::kAuto,
        uint32_t        override_sk = 0u,
        std::string*    err_out = nullptr);

    bool run_prefill_win_ring_guarded_sync(
        const uint8_t*      packed_in,   // [total_tokens, 528]
        const MultiSeqMeta& meta,
        uint32_t            layer_idx,
        std::string*        err_out = nullptr);

    bool run_decode_win_ring_write_sync(
        const uint8_t*  packed_in,       // [B, 528]
        const uint16_t* active_slots,    // [B]
        uint32_t        B,
        uint32_t        layer_idx,
        std::string*    err_out = nullptr);

    bool run_compressor_ratio2_sync(
        const float*    kv_in,           // [B, 512]
        const float*    gate_in,         // [B, 512]
        const uint16_t* active_slots,    // [B]
        uint32_t        B,
        uint32_t        ratio2_idx,
        float*          pooled_out,      // [B, 512]
        std::string*    err_out = nullptr);

    bool run_engram_hist_update_sync(
        const int64_t*  new_token_ids,   // [B]
        const uint16_t* active_slots,    // [B]
        uint32_t        B,
        std::string*    err_out = nullptr);

    // 40-layer GPU-timed benchmark matching W0-P2-NAX-BK64 methodology (all 40 layers in 1 MTL4 CB!)
    DecodeAttnBenchResult benchmark_40l_decode_attn(
        const uint16_t* q_bf16,          // [B, 64, 512]
        const float*    attn_sink,       // [64]
        const float*    rope_cos,        // [B, 32]
        const float*    rope_sin,        // [B, 32]
        const uint16_t* active_slots,    // [B]
        uint32_t        B,
        bool            do_epilogue,
        int             warmup_iters,
        int             bench_iters,
        DecodeAttnRegime override_regime = DecodeAttnRegime::kAuto,
        uint32_t        override_sk = 0u);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace omlx::v41

// ============================================================================
// 2. EXTERN "C" ABI FOR statepool_bridge.py (ctypes zero-overhead binding)
// ============================================================================
extern "C" {

typedef struct V41P2Handle V41P2Handle;

V41P2Handle* v41_p2_create(const char* shader_dir, uint32_t n_kv_pages_cap, uint32_t n_idx_pages_cap,
                           char* err_buf, size_t err_buf_len);
V41P2Handle* v41_p2_create_ex(const char* shader_dir, uint32_t n_kv_pages_cap, uint32_t n_idx_pages_cap,
                              uint32_t kv_slab_shift, uint32_t idx_slab_shift,
                              char* err_buf, size_t err_buf_len);
void         v41_p2_destroy(V41P2Handle* h);
int          v41_p2_get_slab_residency_counts(const V41P2Handle* h, uint32_t* kv_sets, uint32_t* idx_sets);
int          v41_p2_verify_shared_runtime_injection(const char* shader_dir, char* err_buf, size_t err_buf_len);

// Metrics & PSO inspection
int v41_p2_get_metrics(const V41P2Handle* h,
                       uint64_t* state_pool_set_bytes,
                       uint64_t* kv_pool_bytes,
                       uint64_t* idx_pool_bytes,
                       uint64_t* scratch_set_bytes,
                       uint32_t* active_slots,
                       uint32_t* allocated_kv_pages,
                       uint32_t* cow_clones);

int v41_p2_get_pso_info(const V41P2Handle* h,
                        uint32_t* reg_alu_sk_tgmem,
                        uint32_t* bk16_hg4_tgmem,
                        uint32_t* nax_h64_tgmem,
                        uint32_t* bk128_vec_tgmem,
                        uint32_t* a1_bk64_tgmem,
                        uint32_t* merge_tgmem,
                        uint32_t* compiled_msl41_safe);

// Slot & COW page management
uint32_t v41_p2_max_slots(const V41P2Handle* h);
int      v41_p2_resize_max_slots(V41P2Handle* h, uint32_t target_slots, char* err_buf, size_t err_buf_len);
int32_t  v41_p2_allocate_slot(V41P2Handle* h);
int      v41_p2_free_slot(V41P2Handle* h, uint16_t slot_id);
int      v41_p2_reset_slot(V41P2Handle* h, uint16_t slot_id);
int32_t  v41_p2_alloc_kv_page(V41P2Handle* h);
uint32_t v41_p2_kv_page_refcount(const V41P2Handle* h, int32_t phys_page);
int      v41_p2_set_page_table_entry(V41P2Handle* h, uint32_t kv_src_idx, uint16_t slot_id,
                                     uint32_t logical_page, int32_t phys_page);
int32_t  v41_p2_get_page_table_entry(const V41P2Handle* h, uint32_t kv_src_idx, uint16_t slot_id,
                                     uint32_t logical_page);
int      v41_p2_fork_slot_cow(V41P2Handle* h, uint16_t src_slot, uint16_t dst_slot, uint32_t seq_len,
                              uint32_t* out_shared_pages, uint32_t* out_cloned_pages,
                              uint32_t* out_restored_odd, char* err_buf, size_t err_buf_len);

// Direct pointers to unified shared memory buffers (for zero-copy numpy views in Python!)
int32_t*  v41_p2_slot_pos_ptr(V41P2Handle* h);
int64_t*  v41_p2_engram_hist_ptr(V41P2Handle* h);
uint8_t*  v41_p2_win_ring_ptr(V41P2Handle* h);
int32_t*  v41_p2_page_table_ptr(V41P2Handle* h);
float*    v41_p2_partial_kv_ptr(V41P2Handle* h);
float*    v41_p2_partial_gate_ptr(V41P2Handle* h);
int32_t*  v41_p2_topk_idx_ptr(V41P2Handle* h);
uint8_t*  v41_p2_kv_page_ptr(V41P2Handle* h, int32_t phys_page);
uint8_t*  v41_p2_idx_page_ptr(V41P2Handle* h, int32_t phys_page);

// Strict stage ordering verifier: Comp(1) -> UpdK(2) -> Idx(3) -> Pool(4) -> Attn(5)
void v41_p2_reset_layer_stages(V41P2Handle* h);
int  v41_p2_begin_layer_stage(V41P2Handle* h, uint32_t layer_idx, uint8_t next_stage,
                              char* err_buf, size_t err_buf_len);

// GPU kernel execution
int v41_p2_run_decode_attn(V41P2Handle* h,
                           const uint16_t* q_bf16,
                           const float* attn_sink,
                           const float* rope_cos,
                           const float* rope_sin,
                           const uint16_t* active_slots,
                           uint32_t B,
                           uint32_t layer_idx,
                           uint32_t do_epilogue,
                           uint32_t override_regime,
                           uint32_t override_sk,
                           uint16_t* out_bf16,
                           char* err_buf, size_t err_buf_len);

int v41_p2_run_prefill_win_ring_guarded(V41P2Handle* h,
                                        const uint8_t* packed_in,
                                        const MultiSeqMeta* meta,
                                        uint32_t layer_idx,
                                        char* err_buf, size_t err_buf_len);

int v41_p2_run_decode_win_ring_write(V41P2Handle* h,
                                     const uint8_t* packed_in,
                                     const uint16_t* active_slots,
                                     uint32_t B,
                                     uint32_t layer_idx,
                                     char* err_buf, size_t err_buf_len);

int v41_p2_run_compressor_ratio2(V41P2Handle* h,
                                 const float* kv_in,
                                 const float* gate_in,
                                 const uint16_t* active_slots,
                                 uint32_t B,
                                 uint32_t ratio2_idx,
                                 float* pooled_out,
                                 char* err_buf, size_t err_buf_len);

int v41_p2_run_engram_hist_update(V41P2Handle* h,
                                  const int64_t* new_token_ids,
                                  const uint16_t* active_slots,
                                  uint32_t B,
                                  char* err_buf, size_t err_buf_len);

int v41_p2_benchmark_40l(V41P2Handle* h,
                         const uint16_t* q_bf16,
                         const float* attn_sink,
                         const float* rope_cos,
                         const float* rope_sin,
                         const uint16_t* active_slots,
                         uint32_t B,
                         uint32_t do_epilogue,
                         int warmup_iters,
                         int bench_iters,
                         uint32_t override_regime,
                         uint32_t override_sk,
                         double* out_med_ms,
                         double* out_min_ms,
                         double* out_per_layer_us,
                         uint32_t* out_regime_l0,
                         uint32_t* out_regime_l2,
                         char* err_buf, size_t err_buf_len);

} // extern "C"

#endif // !__METAL_VERSION__
