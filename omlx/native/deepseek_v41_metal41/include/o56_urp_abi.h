// SPDX-License-Identifier: MIT
// UP1-P05 Track O: Union-Ranked Pool (URP) shared host C++20 / Metal 4.1 ABI.
//
// URP builds ONE order-preserving compact BF16 pool per distinct (kv_src, top-512 set) group and remaps the
// group's top-K indices into it. The attention kernels are unchanged: they consume the pool with
// kP6FlagCompactTopk set and any P6Csa2Params.num_pooled in [n_unique, kO56CapRows].
//
// Pipeline: clear -> mark -> rank (+ indirect args) -> { remap, decode }.

#pragma once

#include "v41_metal41_abi.h"

// ============================================================================
// 1. CONSTANTS & BINDINGS
// ============================================================================
V41_CONSTEXPR uint32_t kO56MaxKvSlabs       = 16u;
V41_CONSTEXPR uint32_t kO56WordsPerPage     = kPageRows / 32u;                  // 4: one page == one uint4 of bitmap
V41_CONSTEXPR uint32_t kO56MaxPages         = kMaxPagesPerSeq;                  // 16,384 pages = 2,097,152 rows
V41_CONSTEXPR uint32_t kO56MaxWorkWords     = kO56MaxPages * kO56WordsPerPage;  // 65,536 (256 KiB of uint32)
V41_CONSTEXPR uint32_t kO56InvalidRow       = 0xFFFFFFFFu;                      // int32 -1: rejected by attention
V41_CONSTEXPR uint32_t kO56CapRows          = 262144u;                          // hard pool cap (== P6 long-ctx threshold)
V41_CONSTEXPR uint32_t kO56PoolRowBytes     = kHeadDim * 2u;                    // 1,024 B BF16 row

V41_CONSTEXPR uint32_t kO56SimdWidth        = 32u;
V41_CONSTEXPR uint32_t kO56ClearThreads     = 256u;                             // 1 page (16 B) per thread
V41_CONSTEXPR uint32_t kO56RankThreads      = 256u;                             // 1 page per thread, 256 pages per tile
V41_CONSTEXPR uint32_t kO56RankSimdgroups   = kO56RankThreads / kO56SimdWidth;  // 8
V41_CONSTEXPR uint32_t kO56RankTgMemMax     = 288u;                             // threadgroup-memory budget (bytes)
V41_CONSTEXPR uint32_t kO56RowThreads       = kIdxTopK / 4u;                    // 128: mark/remap, 1 int4 per thread
V41_CONSTEXPR uint32_t kO56DecodeWordsPerTG = 4u;                               // 1 SG per nonempty 32-row word
V41_CONSTEXPR uint32_t kO56DecodeThreads    = kO56DecodeWordsPerTG * kO56SimdWidth; // 128

// Everything not listed here is bindless through O56UrpArgs.
enum O56UrpBuffer : uint32_t {
    kO56BufArgs        = 0u, // constant O56UrpArgs&
    kO56BufWorkWords   = 1u, // device uint* [kO56MaxWorkWords], entry = (page << 2) | word
    kO56BufClearTarget = 2u, // device uint4* [kO56MaxPages], o56_urp_clear_bitmap only
    kO56BufCount       = 3u,
};

// ============================================================================
// 2. GPU ARGUMENTS (EXACTLY 256 B, ZERO PADDING)
// ============================================================================
struct V41_ALIGNAS(16) O56UrpArgs {
    uint64_t topk_ptr;                 //   0: [M, K] int32, -1 = empty; row 0 is the group's first query (q_off applied)
    uint64_t bitmap_ptr;               //   8: [kO56MaxPages] uint4, zero before mark
    uint64_t rank_ptr;                 //  16: [n_pages + 1] uint32 exclusive row rank per page; [n_pages] = n_unique
    uint64_t remap_ptr;                //  24: [M, K] uint32 compact row or kO56InvalidRow (MUST != topk_ptr)
    uint64_t pool_bf_ptr;              //  32: [cap_rows, 512] bfloat
    uint64_t status_ptr;               //  40: O56UrpStatus
    uint64_t page_table_ptr;           //  48: [kNumKvSrcLayers, kMaxBatch, kMaxPagesPerSeq] int32 page ids
    uint64_t kv_slabs[16];             //  56: StatePool KV slabs, [N, 128, 288] uint8; 0 = absent
    uint32_t M;                        // 184: query rows in the group
    uint32_t K;                        // 188: kIdxTopK
    uint32_t num_pooled;               // 192: visible pooled rows
    uint32_t ratio;                    // 196: 1 or 2
    uint32_t start_pos;                // 200: absolute position of query row 0; query q sees (start_pos + q + 1) / ratio rows
    uint32_t kv_src_idx;               // 204: 0..3, page-table layer (NOT the index-source ordinal)
    uint32_t slot_id;                  // 208
    uint32_t cap_rows;                 // 212: <= kO56CapRows
    uint32_t slab_shift;               // 216
    uint32_t slab_mask;                // 220
    uint32_t n_pages_cap;              // 224: exclusive bound on physical page ids (StatePool n_kv_pages_cap)
    uint32_t n_pages;                  // 228: ceil(num_pooled / 128)
    uint32_t attn_short_tgs[3];        // 232: compact-pool attention grid (overflow == 0)
    uint32_t attn_packed_tgs[3];       // 244: packed fallback attention grid (overflow == 1)
};

// ============================================================================
// 3. GPU STATUS + INDIRECT DISPATCH ARGUMENTS (EXACTLY 80 B)
// ============================================================================
// Every uint32_t[3] is an MTLDispatchThreadgroupsIndirectArguments.
struct V41_ALIGNAS(16) O56UrpStatus {
    uint32_t n_unique;                 //  0: rows in the union (valid even on overflow)
    uint32_t overflow;                 //  4: 1 -> pool and remap NOT written, attention takes the packed fallback
    uint32_t bad_pages;                //  8: marked pages without a valid mapping; rows remap to -1 as live (must be 0)
    uint32_t nonempty_words;           // 12: valid entries in work_words
    uint32_t decode_tgs[3];            // 16
    uint32_t _pad0;                    // 28
    uint32_t attn_short_tgs[3];        // 32
    uint32_t _pad1;                    // 44
    uint32_t attn_packed_tgs[3];       // 48
    uint32_t _pad2;                    // 60
    uint32_t remap_tgs[3];             // 64: {0, 0, 0} on overflow
    uint32_t _pad3;                    // 76
};

V41_STATIC_ASSERT(sizeof(O56UrpArgs) == 256u, "O56UrpArgs must be exactly 256 B");
V41_STATIC_ASSERT(alignof(O56UrpArgs) == 16u, "O56UrpArgs align 16");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, topk_ptr) == 0u, "O56UrpArgs.topk_ptr");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, bitmap_ptr) == 8u, "O56UrpArgs.bitmap_ptr");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, rank_ptr) == 16u, "O56UrpArgs.rank_ptr");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, remap_ptr) == 24u, "O56UrpArgs.remap_ptr");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, pool_bf_ptr) == 32u, "O56UrpArgs.pool_bf_ptr");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, status_ptr) == 40u, "O56UrpArgs.status_ptr");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, page_table_ptr) == 48u, "O56UrpArgs.page_table_ptr");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, kv_slabs) == 56u, "O56UrpArgs.kv_slabs");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, M) == 184u, "O56UrpArgs.M");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, num_pooled) == 192u, "O56UrpArgs.num_pooled");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, kv_src_idx) == 204u, "O56UrpArgs.kv_src_idx");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, cap_rows) == 212u, "O56UrpArgs.cap_rows");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, slab_shift) == 216u, "O56UrpArgs.slab_shift");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, n_pages) == 228u, "O56UrpArgs.n_pages");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, attn_short_tgs) == 232u, "O56UrpArgs.attn_short_tgs");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpArgs, attn_packed_tgs) == 244u, "O56UrpArgs.attn_packed_tgs");

V41_STATIC_ASSERT(sizeof(O56UrpStatus) == 80u, "O56UrpStatus must be exactly 80 B");
V41_STATIC_ASSERT(alignof(O56UrpStatus) == 16u, "O56UrpStatus align 16");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, n_unique) == 0u, "O56UrpStatus.n_unique");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, overflow) == 4u, "O56UrpStatus.overflow");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, bad_pages) == 8u, "O56UrpStatus.bad_pages");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, nonempty_words) == 12u, "O56UrpStatus.nonempty_words");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, decode_tgs) == 16u, "O56UrpStatus.decode_tgs");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, attn_short_tgs) == 32u, "O56UrpStatus.attn_short_tgs");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, attn_packed_tgs) == 48u, "O56UrpStatus.attn_packed_tgs");
V41_STATIC_ASSERT(V41_OFFSETOF(O56UrpStatus, remap_tgs) == 64u, "O56UrpStatus.remap_tgs");

V41_STATIC_ASSERT(kO56MaxKvSlabs == 16u, "kv_slabs[16] and kO56MaxKvSlabs must agree");
V41_STATIC_ASSERT(kO56WordsPerPage == 4u, "one page must be exactly one uint4 of bitmap");
V41_STATIC_ASSERT(kIdxTopK == 512u && kO56RowThreads == 128u, "mark/remap read one int4 per thread");
V41_STATIC_ASSERT(kCompRowBytes == 288u && kHeadDim == 512u, "KV row = 256 B FP4 + 32 B E4M3 -> 512 BF16");

// ============================================================================
// 4. HOST-ONLY: LAYER -> SOURCE MAPPING & KSDH REUSE KEY
// ============================================================================
#ifndef __METAL_VERSION__

V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<O56UrpArgs>, "O56UrpArgs standard-layout");
V41_HOST_STATIC_ASSERT(std::is_trivially_copyable_v<O56UrpArgs>, "O56UrpArgs trivially copyable");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<O56UrpStatus>, "O56UrpStatus standard-layout");
V41_HOST_STATIC_ASSERT(std::is_trivially_copyable_v<O56UrpStatus>, "O56UrpStatus trivially copyable");

namespace omlx::v41::urp {

// Ordinal into the index sources {2, 8, 14, 20, 24, 28, 32, 36}, for layer < kNumLayers. L0 and L1 have no index source
// and give 0 rather than wrapping.
inline constexpr uint32_t idx_src_idx_for_layer(uint32_t layer) noexcept {
    if (layer < 2u) {
        return 0u;
    }
    return layer < 20u ? (layer - 2u) / 6u : 3u + (layer - 20u) / 4u;
}

// Ordinal into the KV sources {2, 8, 14, 20}. L24..L36 own their top-K but still read L20's KV, so the page
// table must be indexed with this value and never with the index-source ordinal.
inline constexpr uint32_t kv_src_idx_for_idx_src(uint32_t idx_src_idx) noexcept {
    return idx_src_idx < kNumKvSrcLayers ? idx_src_idx : kNumKvSrcLayers - 1u;
}

V41_HOST_STATIC_ASSERT(idx_src_idx_for_layer(0u) == 0u && idx_src_idx_for_layer(1u) == 0u, "L0, L1");
V41_HOST_STATIC_ASSERT(idx_src_idx_for_layer(2u) == 0u && idx_src_idx_for_layer(7u) == 0u, "L2..L7");
V41_HOST_STATIC_ASSERT(idx_src_idx_for_layer(8u) == 1u && idx_src_idx_for_layer(19u) == 2u, "L8..L19");
V41_HOST_STATIC_ASSERT(idx_src_idx_for_layer(20u) == 3u && idx_src_idx_for_layer(24u) == 4u, "L20, L24");
V41_HOST_STATIC_ASSERT(idx_src_idx_for_layer(36u) == 7u && idx_src_idx_for_layer(39u) == kNumIdxSrcLayers - 1u, "L36..L39");
V41_HOST_STATIC_ASSERT(kv_src_idx_for_idx_src(2u) == 2u && kv_src_idx_for_idx_src(7u) == 3u, "KV source of L14, L36");

// Exact identity of a decoded pool. A layer may reuse the previous layer's pool only when all 8 fields match.
struct KsdhLayerKey {
    uint32_t kv_src_idx;
    uint32_t idx_src_idx;
    uint32_t slot_id;
    uint32_t num_pooled;
    uint32_t pool_row_offset;
    uint32_t start_pos;
    uint32_t len;
    uint32_t compact_flag;

    friend constexpr bool operator==(const KsdhLayerKey&, const KsdhLayerKey&) noexcept = default;
};
V41_HOST_STATIC_ASSERT(sizeof(KsdhLayerKey) == 8u * sizeof(uint32_t), "KsdhLayerKey must be exactly 8 fields");

} // namespace omlx::v41::urp

#endif // !__METAL_VERSION__
