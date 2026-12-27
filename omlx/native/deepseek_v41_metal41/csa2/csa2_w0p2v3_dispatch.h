// SPDX-License-Identifier: MIT
// Pillar 6: Live-Proven W0-P2v3 Adaptive Flash-CSA2 + SWA-128 & 0-ULP Fused Epilogue
// Single-Source-of-Truth Host C++20 & Metal 4.1 Shared Dispatch Contract
// Uses canonical ../include/v41_metal41_abi.h directly (ZERO hand-mirrored structs).

#pragma once

#include "../include/v41_metal41_abi.h"

// ============================================================================
// 1. PILLAR 6 SHARED CONSTANTS, FLAGS & PARAMETER STRUCTS (C++20 + MSL 4.1)
// ============================================================================
V41_CONSTEXPR uint32_t kP6LongContextThreshold   = 262144u;  // P <= 256K -> V3_SHORT; P > 256K -> V3_64H_PACKED
V41_CONSTEXPR uint32_t kP6ShortHeadsPerTG        = 32u;      // 32H/TG, 256 thr, BK=128
V41_CONSTEXPR uint32_t kP6ShortThreadsPerTG      = 256u;
V41_CONSTEXPR uint32_t kP6ShortBK                = 128u;
V41_CONSTEXPR uint32_t kP6ShortSramBytes         = 10272u;   // 10.03125 KiB (>= 3 TGs/core on 32 KiB)
V41_CONSTEXPR uint32_t kP6ShortBarriers640       = 15u;      // 1 init + 5*2 max/sum + 4 end-of-PV

V41_CONSTEXPR uint32_t kP6Short1x8HeadsPerTG     = 16u;      // UP1-P04: 16H/TG, 8-SG (1x8), N_v=64/SG
V41_CONSTEXPR uint32_t kP6Short1x8ThreadsPerTG   = 256u;
V41_CONSTEXPR uint32_t kP6Short1x8SramBytes      = 6176u;    // 6.03125 KiB (<= 6,400 B gate!)

V41_CONSTEXPR uint32_t kP6PackedHeadsPerTG       = 64u;      // 64H/TG, 512 thr, BK=64, QK_K=32, ZERO unpack
V41_CONSTEXPR uint32_t kP6PackedThreadsPerTG     = 512u;
V41_CONSTEXPR uint32_t kP6PackedBK               = 64u;
V41_CONSTEXPR uint32_t kP6PackedQkK              = 32u;
V41_CONSTEXPR uint32_t kP6PackedSramBytes        = 10768u;   // 10.515625 KiB
V41_CONSTEXPR uint32_t kP6Mode1PackedSramBytes   = 11792u;   // 11.515625 KiB (2 TGs/core = 23,584 <= 32,768 B, 0 B spill!)
V41_CONSTEXPR uint32_t kP6PackedBarriers640      = 30u;      // 1 init + 10*2 max/sum + 9 end-of-PV

// UP3-P7a MODE1 Direct-Paged BQ=1 & UP3-P7b Gated QUILT-v3 BQ=4 constants
V41_CONSTEXPR uint32_t kP6Mode1HeadsPerTG        = 64u;      // 64H/TG, 512 thr, BK=64, direct StatePool paged
V41_CONSTEXPR uint32_t kP6Mode1ThreadsPerTG      = 512u;
V41_CONSTEXPR uint32_t kP6Mode1BK                = 64u;
V41_CONSTEXPR uint32_t kP6Mode1SramBytes         = 10768u;   // Reuses P6PackedTgMem (0 B growth)
V41_CONSTEXPR uint32_t kP6QuiltBq4HeadsPerTG     = 16u;      // BQ=4, H_tg=16, BK=64
V41_CONSTEXPR uint32_t kP6QuiltBq4ThreadsPerTG   = 512u;
V41_CONSTEXPR uint32_t kP6QuiltBq4SramBytes      = 31232u;   // Ceiling constant (compact layout fits <= 16 KiB!)
V41_CONSTEXPR uint32_t kP6QuiltBq4CompactSramBytes = 13312u; // Direct-paged core_row_off[64] (<= 16 KiB, 2 TGs/core!)

V41_CONSTEXPR uint32_t kP6UnpackThreadsPerTG     = 256u;
V41_CONSTEXPR uint32_t kP6RopeDimStart           = kHeadDim - kRopeHeadDim; // 448..511
V41_CONSTEXPR uint32_t kP6OGroupStride           = (kNumHeads / kOGroups) * kHeadDim; // 8 * 512 = 4096

enum P6Csa2Branch : uint32_t {
    kP6BranchShortUnpacked = 0u, // P <= 256K & L0..L1 SWA-128 (V3_SHORT / V3_SHORT+Epi)
    kP6Branch64HPacked     = 1u, // P > 256K (512K..1M+, V3_64H_PACKED / V3_64H_PACKED+Epi, ZERO unpack)
};

enum P6Csa2Flags : uint32_t {
    kP6FlagNone                = 0u,
    kP6FlagFuseEpilogue        = (1u << 0), // Register-only inv-RoPE (448..511) + o_groups=8 + MXFP8 act_quant
    kP6FlagHasRopePosOverride  = (1u << 1), // Use per-token rope_pos_override[qi] (MultiSeqMeta / M-RoPE)
    kP6FlagRope10k             = (1u << 2), // Layer uses 10K RoPE (L0..L1, ratio==0); unset => 160K/40K YaRN (L2..L39)
    kP6FlagInlineYarnRope      = (1u << 3), // rope_cos points to V41InlineRopeParams (0 B dynamic RoPE tables!)
    kP6FlagCompactTopk         = (1u << 4), // topk indexes compacted [seq_len * topk_k <= 262K] pool (1M wave-262K safe!)
    kP6FlagPaddedOGroup4128    = (1u << 5), // UP3-P9: [M, 8, 4128] padded o_group output
    kP6FlagPaddedOGroup4160    = (1u << 6), // UP3-P9: [M, 8, 4160] 128B-aligned padded o_group output
    kP6FlagQuiltBq4            = (1u << 7), // UP3-P7b: QUILT BQ=4 shared-query execution
    kP6FlagDirectPagedMode1    = (1u << 8), // NP-3 MODE1 hoisted-TGMem direct-paged V3_64H_PACKED (relocated from 5)
    kP6FlagQMxfp8              = (1u << 9),  // UP6-TB3 opt-in (OFF by default): causal per-32 MXFP8 q_buf (relocated from 6)
    kP6FlagDiePairBitSwap      = (1u << 10), // UP1-P03: odd-L-safe bijective (hh, qi) bit-swap (relocated from 5)
};

enum P6RopeThetaKind : uint32_t {
    kP6RopeTheta10k     = 0u, // L0..L1 (compress_ratio == 0)
    kP6RopeTheta40kYarn = 1u, // L2..L39 (compress_ratio > 0)
};

struct V41_ALIGNAS(16) P6UnpackParams {
    uint32_t window_rows;
    uint32_t pooled_rows;
    uint32_t _pad0;
    uint32_t _pad1;
};
V41_STATIC_ASSERT(sizeof(P6UnpackParams) == 16, "P6UnpackParams must be 16 B");

struct V41_ALIGNAS(64) P6Csa2Params {
    int32_t  offset;          // Starting absolute position of query chunk
    int32_t  window;          // Sliding window width (kWinSize = 128; arbitrary W incl. W % 64 != 0 supported)
    int32_t  ratio;           // Compression ratio: 0 (L0..L1 SWA-128), 2 (L2..L19), 1 (L20..L39)
    int32_t  num_pooled;      // Pooled compressed row count (NP)
    int32_t  num_window;      // Local window buffer row count (NS); row 0 = offset + seq_len - NS
    int32_t  seq_len;         // Query chunk length (L)
    int32_t  topk_k;          // Selected pooled rows per query (K = kIdxTopK = 512, or 0 for SWA-128)
    int32_t  num_heads;       // Query head count (H = kNumHeads = 64)
    int32_t  rope_pos_offset; // Base row index added to qi for rope_cos/rope_sin (offset for global, 0 for local)
    uint32_t flags;           // enum P6Csa2Flags
    float    scale;           // 1.0f / sqrt(float(kHeadDim))
    uint32_t layer_idx;       // 0..39 (L0..L1 => 10K RoPE; L2..L39 => 40K YaRN RoPE)
    uint32_t rope_theta_kind;      // offset 48: enum P6RopeThetaKind (0 = 10K, 1 = 40K YaRN)
    uint32_t out_grp_stride_elems; // offset 52: UP3-P9 BF16 elements/group (0-default => 4096u; 4128u or 4160u)
    uint32_t out_row_stride_elems; // offset 56: UP3-P9 BF16 elements/row (0-default => 32768u; 33024u or 33280u)
    uint32_t out_total_rows;       // offset 60: UP3-P9 optional total rows override (0-default => seq_len)
};
V41_STATIC_ASSERT(sizeof(P6Csa2Params) == 64, "P6Csa2Params must be 64 B");
V41_STATIC_ASSERT(V41_OFFSETOF(P6Csa2Params, out_grp_stride_elems) == 52, "P6Csa2Params::out_grp_stride_elems offset 52");
V41_STATIC_ASSERT(V41_OFFSETOF(P6Csa2Params, out_row_stride_elems) == 56, "P6Csa2Params::out_row_stride_elems offset 56");
V41_STATIC_ASSERT(V41_OFFSETOF(P6Csa2Params, out_total_rows) == 60, "P6Csa2Params::out_total_rows offset 60");
V41_STATIC_ASSERT(kP6RopeDimStart == 448u, "Inverse-RoPE tail must start at 448");
V41_STATIC_ASSERT(kP6OGroupStride == 4096u, "o_groups=8 fused epilogue group stride must be 4096");
V41_STATIC_ASSERT(kP6ShortSramBytes <= 16384u && kP6PackedSramBytes <= 16384u && kP6Mode1PackedSramBytes <= 16384u, "SRAM must stay <= 16 KiB");

// NP-3 Live-Silicon-Proven MODE1 Hoisted-TGMem Direct-Paged Descriptor (208 B, 0 B AGX3 spill; MODE3 banned!)
struct V41_ALIGNAS(16) P6Mode1DirectPagedDesc {
    uint64_t kv_slabs[16];     // 128 B (StatePool::kv_page_slab_ptrs[0..15])
    uint64_t page_table_ptr;   //   8 B (StatePool::page_table_ptr [4, 256, 16384])
    uint64_t win_ring_ptr;     //   8 B (reserved for ABI parity)
    uint64_t win_new_ptr;      //   8 B
    uint64_t comp_stage_ptr;   //   8 B
    uint64_t slot_pos_ptr;     //   8 B
    uint64_t active_slots_ptr; //   8 B
    uint32_t kv_src_idx;       //   4 B (0..3)
    uint32_t slot_id;          //   4 B (0..255)
    uint32_t kv_slab_shift;    //   4 B (17u in production)
    uint32_t kv_slab_mask;     //   4 B (0x1FFFFu in production)
    uint32_t n_kv_pages_cap;   //   4 B
    uint32_t layer_idx;        //   4 B
    uint32_t max_batch;        //   4 B (runtime StatePool max_batch stride; 0 -> kMaxBatch)
    uint32_t _pad1;            //   4 B
};
V41_STATIC_ASSERT(sizeof(P6Mode1DirectPagedDesc) == 208u, "P6Mode1DirectPagedDesc must be 208 B");

V41_STATIC_ASSERT(kP6ShortSramBytes <= 16384u && kP6PackedSramBytes <= 16384u, "SRAM must stay <= 16 KiB");
V41_STATIC_ASSERT(kP6Mode1SramBytes <= 16384u && kP6QuiltBq4SramBytes <= 32768u, "MODE1 <= 16 KiB, QUILT-BQ4 <= 32 KiB");

// Shared C++20 / MSL 4.1 0-defaulted stride resolvers (UP3-P7a <-> UP3-P9 [M, 8, 4128/4160] interlock)
#ifdef __METAL_VERSION__
#define V41_P6_FN_QUAL static inline
#define V41_P6_PRM_REF constant P6Csa2Params&
#else
#define V41_P6_FN_QUAL inline constexpr
#define V41_P6_PRM_REF const P6Csa2Params&
#endif

V41_P6_FN_QUAL uint32_t resolve_p6_out_grp_stride(V41_P6_PRM_REF prm) {
    if (prm.out_grp_stride_elems != 0u) return prm.out_grp_stride_elems;
    if ((prm.flags & kP6FlagPaddedOGroup4160) != 0u) return kP6OGroupStridePadded4160;
    if ((prm.flags & kP6FlagPaddedOGroup4128) != 0u) return kP6OGroupStridePadded4128;
    return kP6OGroupStride;
}

V41_P6_FN_QUAL uint32_t resolve_p6_out_row_stride(V41_P6_PRM_REF prm) {
    if (prm.out_row_stride_elems != 0u) return prm.out_row_stride_elems;
    return kOGroups * resolve_p6_out_grp_stride(prm);
}

V41_P6_FN_QUAL uint32_t resolve_p6_out_total_rows(V41_P6_PRM_REF prm) {
    if (prm.out_total_rows != 0u) return prm.out_total_rows;
    return (prm.seq_len > 0) ? uint32_t(prm.seq_len) : 0u;
}

#undef V41_P6_FN_QUAL
#undef V41_P6_PRM_REF

// UP3-P7a MODE1 Direct-Paged BQ=1 argument struct (zero p6_seq_pool / zero p6_unpack_pool!)
struct V41_ALIGNAS(128) P6DirectPagedArgs {
    uint64_t q_bf16;            // offset 0:   [1, L, H, 512] bfloat16_t
    uint64_t win_ring_ptr;      // offset 8:   [40, 256, 128, 528] uint8_t circular ring
    uint64_t win_new_ptr;       // offset 16:  [M_chunk, 528] uint8_t newly packed window rows
    uint64_t kv_slabs[16];      // offset 24:  StatePool Slot 2 slabs [N_slab_pages, 128, 288]
    uint64_t page_table_ptr;    // offset 152: [4, max_batch, 16384] int32_t layer-major page table
    uint64_t topk_u32;          // offset 160: [L, K] uint32_t (ascending, leading -1 ok)
    uint64_t attn_sinks_fp32;   // offset 168: [H] float32
    uint64_t rope_cos_fp32;     // offset 176: V41InlineRopeParams* or [*, 32] float32
    uint64_t rope_sin_fp32;     // offset 184: [*, 32] float32 (0 in inline YaRN mode)
    uint64_t rope_pos_override; // offset 192: optional [L] int32_t
    uint64_t out_bf16;          // offset 200: [H, L_out, 512] or [1, L_out, 8, grp_stride] bf16
    uint32_t slot_id;           // offset 208: StatePool slot (0..max_batch-1)
    uint32_t kv_src_idx;        // offset 212: 0..3 (or 0xFF for ratio==0)
    uint32_t seq_offset;        // offset 216: starting row inside win_new_ptr
    uint32_t prior_rows;        // offset 220: prior window rows read from win_ring_ptr
    uint32_t slab_shift;        // offset 224: StatePool::kv_slab_shift
    uint32_t slab_mask;         // offset 228: StatePool::kv_slab_mask
    uint32_t n_pages_cap;       // offset 232: StatePool::n_kv_pages_cap
    uint32_t max_batch;         // offset 236: 0-default => kMaxBatch (256u)
    uint32_t _pad_dp[4];        // offset 240..255: align params to 64 B
    P6Csa2Params params;        // offset 256..319: 64 B canonical params
    uint32_t _pad_dp_tail[16];  // offset 320..383: pad to 384 B (3x128 B)
};
V41_STATIC_ASSERT(sizeof(P6DirectPagedArgs) == 384, "P6DirectPagedArgs must be 384 B");
V41_STATIC_ASSERT(V41_OFFSETOF(P6DirectPagedArgs, params) == 256, "P6DirectPagedArgs::params offset 256");

// UP3-P7b Gated QUILT-v3 BQ=4 parameters (48 B, alignas(16))
struct V41_ALIGNAS(16) P6QuiltV3Params {
    uint32_t M;                    // offset 0:  Prefill chunk length (arbitrary M, incl. M % 4 != 0)
    uint32_t P;                    // offset 4:  Logical pooled KV rows
    uint32_t ratio;                // offset 8:  1 (L20..39) or 2 (L2..19) or 0 (SWA-only)
    uint32_t offset;               // offset 12: Absolute chunk start pos
    uint32_t t_core;               // offset 16: Core threshold (BQ4: {2,3,4})
    uint32_t n_pages_cap;          // offset 20: Total physical pages
    uint32_t num_window;           // offset 24: SWA window rows in window_buf (0 to skip SWA)
    float    scale;                // offset 28: 1.0f / sqrt(512.0f)
    uint32_t out_grp_stride_elems; // offset 32: 0-default => 4096u (4128u or 4160u)
    uint32_t out_row_stride_elems; // offset 36: 0-default => 32768u (33024u or 33280u)
    uint32_t out_total_rows;       // offset 40: 0-default => M
    uint32_t flags;                // offset 44: enum P6Csa2Flags (kP6FlagQuiltBq4, etc.)
};
V41_STATIC_ASSERT(sizeof(P6QuiltV3Params) == 48, "P6QuiltV3Params must be 48 B");

// Buffer binding slots for p6_csa2_w0p2v3.metal (shared by MTL4ArgumentTable & MTLComputeCommandEncoder)
enum P6BufferIndex : uint32_t {
    // Unpack kernel bindings
    kP6UnpackBufWindow      = 0u,
    kP6UnpackBufPooled      = 1u,
    kP6UnpackBufLocalOut    = 2u,
    kP6UnpackBufPooledOut   = 3u,
    kP6UnpackBufParams      = 4u,

    // CSA2 attention kernel bindings (both V3_SHORT and V3_64H_PACKED)
    kP6AttnBufQ             = 0u, // [1, L, H, 512] bfloat16_t (ROPE_Q = 0; Pillar 4 sole Q-RoPE owner)
    kP6AttnBufWindow        = 1u, // V3_SHORT: local_bf [NS, 512] bf16 | V3_64H_PACKED: packed [NS, 528] uint8
    kP6AttnBufPooled        = 2u, // V3_SHORT: pooled_bf [NP, 512] bf16 | V3_64H_PACKED: packed [NP, 288] uint8
    kP6AttnBufTopk          = 3u, // [L, K] uint32_t
    kP6AttnBufSinks         = 4u, // [H] float32 (exact FP32 attn_sinks!)
    kP6AttnBufRopeCos       = 5u, // [*, 32] float32 (YaRN / 10K cos)
    kP6AttnBufRopeSin       = 6u, // [*, 32] float32 (YaRN / 10K sin)
    kP6AttnBufRopePosOvr    = 7u, // Optional [L] int32_t per-token position override (MultiSeqMeta / M-RoPE)
    kP6AttnBufOut           = 8u, // FUSE_EPI=0: [H, L, 512] bf16 | FUSE_EPI=1: [1, L, 8, 4096] bf16
    kP6AttnBufParams        = 9u, // P6Csa2Params (64 B)
    kP6AttnBufMode1PagedDesc = 10u, // P6Mode1DirectPagedDesc (208 B; bound when kP6FlagDirectPagedMode1 is set)
};

#ifndef __METAL_VERSION__

#include <string>

V41_HOST_STATIC_ASSERT(alignof(P6UnpackParams) == 16, "P6UnpackParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P6UnpackParams>, "P6UnpackParams standard-layout");
V41_HOST_STATIC_ASSERT(alignof(P6Csa2Params) == 64, "P6Csa2Params align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P6Csa2Params>, "P6Csa2Params standard-layout");
V41_HOST_STATIC_ASSERT(alignof(P6Mode1DirectPagedDesc) == 16, "P6Mode1DirectPagedDesc align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P6Mode1DirectPagedDesc>, "P6Mode1DirectPagedDesc standard-layout");
V41_HOST_STATIC_ASSERT(alignof(P6DirectPagedArgs) == 128, "P6DirectPagedArgs align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P6DirectPagedArgs>, "P6DirectPagedArgs standard-layout");
V41_HOST_STATIC_ASSERT(alignof(P6QuiltV3Params) == 16, "P6QuiltV3Params align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P6QuiltV3Params>, "P6QuiltV3Params standard-layout");

#ifdef __OBJC__
@protocol MTLDevice;
@protocol MTLBuffer;
@protocol MTLComputeCommandEncoder;
@protocol MTL4ComputeCommandEncoder;
@protocol MTL4ArgumentTable;
#endif

namespace omlx::v41::csa2 {

// Standardized Pillar 6 FLOP accounting (3.221225 GFLOP/tok for 64H x 512D x 640 slots x 40L / 38L)
inline constexpr double kStandardFlopsPerTok = 3.221225e9;

// Adaptive Two-Branch Dispatch Rule (v3 Pillar 6 + v25 NP-3 Approved Live-Silicon Crossover):
//   - P > 256K (512K..1M+) OR ced_exact_invariance == true -> kP6Branch64HPacked (MODE1 direct-paged, 0 B spill!)
//   - Normal P <= 256K & L0..L1 SWA-128 -> kP6BranchShortUnpacked (faster V3_SHORT with post-prefill HWM pool shrink)
inline constexpr P6Csa2Branch select_csa2_branch_v25(
    int32_t ratio,
    int32_t num_pooled,
    int32_t topk_k,
    bool    ced_exact_invariance) noexcept {
    if (ratio > 0 && num_pooled > 0 && topk_k > 0 &&
        (num_pooled > static_cast<int32_t>(kP6LongContextThreshold) || ced_exact_invariance)) {
        return kP6Branch64HPacked;
    }
    return kP6BranchShortUnpacked;
}

inline constexpr P6Csa2Branch select_csa2_branch(int32_t ratio, int32_t num_pooled, int32_t topk_k) noexcept {
    return select_csa2_branch_v25(ratio, num_pooled, topk_k, false);
}

// Binding RT1-D3-18 / RT1-D2-12 cross-pillar invariant:
// MODE1 / V3_64H_PACKED is strictly incompatible with kP6FlagCompactTopk!
inline constexpr bool p6_compact_topk_invariant_holds(P6Csa2Branch branch, bool use_compact_topk) noexcept {
    return !(branch == kP6Branch64HPacked && use_compact_topk);
}

// UP1-P03 (RT2-D5 RT1-D5-14): env gate OMLX_V41_P6_DIE_PAIR_BITSWAP (default OFF pending W0-3 (H-B)+[S-0]).
bool p6_die_pair_bitswap_enabled() noexcept;

// 1M wave-262K bounds guard for use_compact_topk:
// Compact top-K is ONLY safe when seq_len * topk_k fits strictly within kP6LongContextThreshold (262,144)
// AND every query in the wave has at least seq_len * topk_k visible compressed rows.
inline constexpr bool p6_can_use_compact_topk(
    uint32_t ratio,
    uint32_t num_pooled,
    uint32_t start_pos,
    uint32_t seq_len,
    uint32_t topk_k) noexcept {
    if (ratio == 0u || seq_len == 0u || topk_k == 0u) return false;
    const uint64_t compact_rows = static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(topk_k);
    if (compact_rows > static_cast<uint64_t>(kP6LongContextThreshold)) return false;
    return (static_cast<uint64_t>(num_pooled) > compact_rows) &&
           (((static_cast<uint64_t>(start_pos) + 1ULL) / static_cast<uint64_t>(ratio)) >= compact_rows);
}

// UP3-P7a / RT2-D2-13: Pin L20's full-pool p6_seq_pool across L20..L39 when L20 itself
// is non-compact and p_full > kP6LongContextThreshold (cuts 1M L20..L39 gather 4.675 GiB -> 288 MiB,
// 16.62x, and drops L36..L39 unpack_pool 254.5 MiB -> 0.0 MiB!).
// Leaves B=32x256 compact gather strictly untouched (L20 has ced_a_len <= 512 / is_compact==true).
inline constexpr bool p6_should_pin_full_pool(
    bool enable_full_pool_pin,
    bool ced_active_l,
    uint32_t layer_idx,
    uint32_t ced_mid_len,
    uint32_t p_full) noexcept {
    return enable_full_pool_pin && ced_active_l && (layer_idx >= 20u) &&
           (ced_mid_len > 512u) && (p_full > kP6LongContextThreshold);
}

inline constexpr uint64_t required_unpack_scratch_bytes(
    int32_t ratio,
    int32_t num_window,
    int32_t num_pooled,
    int32_t topk_k) noexcept {
    if (select_csa2_branch(ratio, num_pooled, topk_k) == kP6Branch64HPacked) {
        return 0ULL; // ZERO _unpack_kernel() on P > 256K!
    }
    const uint64_t w_rows = num_window > 0 ? static_cast<uint64_t>(num_window) : 1ULL;
    const uint64_t p_rows = (ratio > 0 && num_pooled > 0 && topk_k > 0)
        ? static_cast<uint64_t>(num_pooled)
        : 1ULL;
    return (w_rows + p_rows) * static_cast<uint64_t>(kHeadDim) * sizeof(uint16_t);
}

struct Csa2RopeTables {
    uint64_t cos_addr;
    uint64_t sin_addr;
    P6RopeThetaKind kind;
    bool valid;
    bool inline_yarn;
};

// Selects layer-specific RoPE cos/sin pointers (or V41InlineRopeParams* in inline YaRN mode):
//   - Inline YaRN mode (global_weights.rope_cos_ptr != 0 && global_weights.rope_sin_ptr == 0):
//       BOTH L0..L1 (inv_freq_10k) and L2..L39 (inv_freq_comp) read the single 256 B V41InlineRopeParams!
//   - Legacy table mode:
//       L0..L1 (compress_ratio == 0): REQUIRES explicit 10K RoPE tables (NEVER falls back to 40K YaRN!)
//       L2..L39 (compress_ratio > 0): ModelGlobalWeightPtrs::rope_cos_ptr/sin_ptr
// Callers MUST check `.valid`; encode_layer_mtl4() aborts loudly if `!valid`.
inline constexpr Csa2RopeTables select_layer_rope_tables(
    const LayerWeightPtrs& layer_weights,
    const ModelGlobalWeightPtrs& global_weights,
    uint64_t rope_10k_cos_addr = 0ULL,
    uint64_t rope_10k_sin_addr = 0ULL) noexcept {
    const P6RopeThetaKind kind = (layer_weights.compress_ratio == 0u)
        ? kP6RopeTheta10k
        : kP6RopeTheta40kYarn;
    if (global_weights.rope_cos_ptr != 0ULL && global_weights.rope_sin_ptr == 0ULL) {
        return Csa2RopeTables{
            global_weights.rope_cos_ptr,
            0ULL,
            kind,
            true,
            true,
        };
    }
    if (layer_weights.compress_ratio == 0u) {
        const bool ok = (rope_10k_cos_addr != 0ULL && rope_10k_sin_addr != 0ULL);
        return Csa2RopeTables{
            ok ? rope_10k_cos_addr : 0ULL,
            ok ? rope_10k_sin_addr : 0ULL,
            kP6RopeTheta10k,
            ok,
            false,
        };
    }
    const bool ok = (global_weights.rope_cos_ptr != 0ULL && global_weights.rope_sin_ptr != 0ULL);
    return Csa2RopeTables{
        ok ? global_weights.rope_cos_ptr : 0ULL,
        ok ? global_weights.rope_sin_ptr : 0ULL,
        kP6RopeTheta40kYarn,
        ok,
        false,
    };
}

// Helper to populate layer-specific RoPE metadata on P6Csa2Params.
inline constexpr void configure_layer_rope_params(
    P6Csa2Params& params,
    const LayerWeightPtrs& layer_weights,
    bool inline_yarn = false) noexcept {
    params.layer_idx = layer_weights.layer_idx;
    if (layer_weights.compress_ratio == 0u) {
        params.rope_theta_kind = kP6RopeTheta10k;
        params.flags |= kP6FlagRope10k;
    } else {
        params.rope_theta_kind = kP6RopeTheta40kYarn;
        params.flags &= ~kP6FlagRope10k;
    }
    if (inline_yarn) {
        params.flags |= kP6FlagInlineYarnRope;
    } else {
        params.flags &= ~kP6FlagInlineYarnRope;
    }
}

struct Csa2GpuAddresses {
    uint64_t q_bf16;            // [1, L, H, 512] bfloat16_t (ROPE_Q = 0)
    uint64_t window_packed;     // [NS, 528] uint8_t
    uint64_t pooled_packed;     // [NP, 288] uint8_t (may point to dummy 288 B row if ratio==0)
    uint64_t topk_u32;          // [L, K] uint32_t (may point to dummy 4 B if ratio==0)
    uint64_t attn_sinks_fp32;   // [H] float32 (from LayerWeightPtrs::attn_sinks)
    uint64_t rope_cos_fp32;     // [*, 32] float32 (from ModelGlobalWeightPtrs::rope_cos_ptr)
    uint64_t rope_sin_fp32;     // [*, 32] float32 (from ModelGlobalWeightPtrs::rope_sin_ptr)
    uint64_t rope_pos_override; // Optional [L] int32_t (from StepHeader::rope_pos_gpu_ptr)
    uint64_t out_bf16;          // [H, L, 512] or [1, L, 8, 4096] bfloat16_t
    uint64_t scratch_local_bf;  // [NS, 512] bfloat16_t (only used for V3_SHORT; 0 for V3_64H_PACKED)
    uint64_t scratch_pooled_bf; // [max(1,NP), 512] bfloat16_t (only used for V3_SHORT; 0 for V3_64H_PACKED)
    uint64_t params_gpu;        // 64 B device buffer holding P6Csa2Params
    uint64_t unpack_params_gpu; // 16 B device buffer holding P6UnpackParams (only for V3_SHORT)
    uint64_t mode1_paged_desc_gpu = 0ULL; // 208 B P6Mode1DirectPagedDesc when kP6FlagDirectPagedMode1 is set
};

struct Csa2CompileReport {
    bool     ok = false;
    bool     used_mtl4_compiler = false;
    uint32_t short_max_threads_per_tg = 0;
    uint32_t short_epi_max_threads_per_tg = 0;
    uint32_t short_1x8_max_threads_per_tg = 0;
    uint32_t short_1x8_epi_max_threads_per_tg = 0;
    uint32_t packed_max_threads_per_tg = 0;
    uint32_t packed_epi_max_threads_per_tg = 0;
    uint32_t unpack_max_threads_per_tg = 0;
    uint32_t mode1_max_threads_per_tg = 0;
    uint32_t mode1_epi_max_threads_per_tg = 0;
    uint32_t quilt_bq4_max_threads_per_tg = 0;
    uint32_t short_static_tg_mem_bytes = 0;
    uint32_t short_1x8_static_tg_mem_bytes = 0;
    uint32_t packed_static_tg_mem_bytes = 0;
    uint32_t mode1_static_tg_mem_bytes = 0;
    uint32_t quilt_bq4_static_tg_mem_bytes = 0;
    bool     use_precise_exp2 = false;
    std::string error;
};

class Csa2W0P2v3Dispatcher {
public:
    Csa2W0P2v3Dispatcher();
    ~Csa2W0P2v3Dispatcher();
    Csa2W0P2v3Dispatcher(const Csa2W0P2v3Dispatcher&) = delete;
    Csa2W0P2v3Dispatcher& operator=(const Csa2W0P2v3Dispatcher&) = delete;

#ifdef __OBJC__
    // Compiles p6_csa2_w0p2v3.metal live under MTLLanguageVersion4_1 + MTLMathModeSafe
    // (resolving #include "../include/v41_metal41_abi.h" & "../csa2/csa2_w0p2v3_dispatch.h" from disk).
    Csa2CompileReport initialize(id<MTLDevice> device, const std::string& shader_path);

    // Encodes adaptive W0-P2v3 into a Metal 4.1 MTL4ComputeCommandEncoder + MTL4ArgumentTable.
    // Returns the selected branch (kP6BranchShortUnpacked or kP6Branch64HPacked).
    P6Csa2Branch encode_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6Csa2Params& params,
        const Csa2GpuAddresses& addrs,
        bool emit_unpack_barrier = true) const;

    // Split concurrent multi-sequence helpers: encode all sequences' unpacks with ZERO per-seq
    // barriers, emit ONE device barrier, then encode all sequences' CSA2 kernels concurrently!
    bool encode_unpack_only_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6Csa2Params& params,
        const Csa2GpuAddresses& addrs,
        bool skip_pooled_unpack = false) const;

    // Track B TB-2 Opt-In SoA-128 rotated-domain unpack & forced V3_SHORT attention (default OFF)
    bool encode_unpack_turbo_soa128_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        uint64_t turbo_unpack_args_gpu_addr,
        uint32_t num_rows) const;

    void encode_short_bf16_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6Csa2Params& params,
        const Csa2GpuAddresses& addrs) const;

    P6Csa2Branch encode_attn_only_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6Csa2Params& params,
        const Csa2GpuAddresses& addrs) const;

    P6Csa2Branch encode_attn_only_indirect_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6Csa2Params& params,
        const Csa2GpuAddresses& addrs,
        uint64_t indirect_tgs_gpu_addr) const;

    // UP2-P9: Batched non-verify P6 prefill helpers — bind arg_table once & cache PSO across all sequences!
    uint32_t encode_unpack_batch_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6Csa2Params* params_arr,
        const Csa2GpuAddresses* addrs_arr,
        uint32_t count) const;

    uint32_t encode_attn_batch_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6Csa2Params* params_arr,
        const Csa2GpuAddresses* addrs_arr,
        uint32_t count) const;

    // UP3-P7a: Direct-Paged BQ=1 MODE1 Metal 4.1 encoder (zero p6_seq_pool / zero p6_unpack_pool!)
    void encode_direct_paged_bq1_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6DirectPagedArgs& args,
        uint64_t args_gpu_addr) const;

    // UP3-P7b: Overlap-gated QUILT-v3 BQ=4 Metal 4.1 encoder (gated OFF by default;
    // requires kP6FlagQuiltBq4 AND M >= 4 && (M % 8 == 0 || M % 8 >= 4), else returns false!).
    bool encode_quilt_bq4_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const P6QuiltV3Params& params,
        uint64_t q_bf16_addr,
        uint64_t window_packed_addr,
        uint64_t kv_slab_addr,
        uint64_t page_table_addr,
        uint64_t topk_asc_addr,
        uint64_t sinks_fp32_addr,
        uint64_t out_bf16_addr,
        uint64_t params_gpu_addr) const;

    // Convenience ABI-integrated Metal 4.1 encoder reading LayerWeightPtrs & ModelGlobalWeightPtrs directly.
    // Selects 10K RoPE pointers on L0..L1 (compress_ratio == 0) and 40K YaRN pointers on L2..L39.
    P6Csa2Branch encode_layer_mtl4(
        id<MTL4ComputeCommandEncoder> encoder,
        id<MTL4ArgumentTable> arg_table,
        const LayerWeightPtrs& layer_weights,
        const ModelGlobalWeightPtrs& global_weights,
        const StepHeader& step_header,
        const P6Csa2Params& params,
        uint64_t q_bf16_addr,
        uint64_t window_packed_addr,
        uint64_t pooled_packed_addr,
        uint64_t topk_u32_addr,
        uint64_t out_bf16_addr,
        uint64_t scratch_local_bf_addr,
        uint64_t scratch_pooled_bf_addr,
        uint64_t params_gpu_addr,
        uint64_t unpack_params_gpu_addr,
        uint64_t rope_10k_cos_addr = 0ULL,
        uint64_t rope_10k_sin_addr = 0ULL) const;

    // Encodes adaptive W0-P2v3 into a Metal 3 MTLComputeCommandEncoder (for standalone A/B & tests).
    P6Csa2Branch encode_mtl3(
        id<MTLComputeCommandEncoder> encoder,
        const P6Csa2Params& params,
        id<MTLBuffer> q_buf,
        id<MTLBuffer> window_buf,
        id<MTLBuffer> pooled_buf,
        id<MTLBuffer> topk_buf,
        id<MTLBuffer> sinks_buf,
        id<MTLBuffer> rope_cos_buf,
        id<MTLBuffer> rope_sin_buf,
        id<MTLBuffer> rope_pos_ovr_buf,
        id<MTLBuffer> out_buf,
        id<MTLBuffer> scratch_local_buf,
        id<MTLBuffer> scratch_pooled_buf) const;
#endif

    bool is_ready() const noexcept;

private:
    struct Impl;
    Impl* impl_;
};

} // namespace omlx::v41::csa2

extern "C" {
// C entry point to verify live MSL 4.1 compilation & run a self-contained GPU smoke test
// (0 = PASS, non-zero = error; writes JSON summary into out_buf if non-null).
int p6_csa2_verify_metal41_live(const char* shader_path, char* out_json, size_t out_json_cap);
}

#endif // !__METAL_VERSION__
