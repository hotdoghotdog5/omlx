// SPDX-License-Identifier: MIT
// Pillar 5: Live-Proven W0-P1v2 Metal 4.1 NAX Streaming Sparse Indexer — C++20 / ObjC++ Dispatcher
// Canonical ABI: ../include/v41_metal41_abi.h (read-only single source of truth)

#pragma once

#include "../include/v41_metal41_abi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#ifdef __OBJC__
  #import <Metal/Metal.h>
#endif

namespace omlx::v41::p5 {

// ============================================================================
// Exact Parameter Structs Matching shaders/p5_indexer_w0p1v2.metal
// ============================================================================
struct alignas(16) P5PrefillParams {
    int32_t  S;
    int32_t  P;
    int32_t  before;
    int32_t  ratio;
    int32_t  n_strata;
    int32_t  n_p1_splits;
    int32_t  S_K;
    int32_t  gt_cap;
    int32_t  eq_cap;
    int32_t  K_val;
    int32_t  K_blk;
    int32_t  bgt_cap;
    int32_t  beq_cap;
    int32_t  force_latest;
    uint32_t kv_src_idx;
    uint32_t slot_id;
    int32_t  q_tile_off;
    int32_t  tgid_y_off;
    uint32_t _pad0;
    uint32_t q_mx4_sc_off_u32;
};
static_assert(sizeof(P5PrefillParams) == 80, "P5PrefillParams must be 80 B");
static_assert(std::is_standard_layout_v<P5PrefillParams>, "P5PrefillParams standard layout");

struct alignas(16) P5TauParams {
    uint32_t S;
    uint32_t N;
    uint32_t K_rank;
    uint32_t P_max;
    int32_t  ratio;
    int32_t  q_tile_off;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(P5TauParams) == 32, "P5TauParams must be 32 B");
static_assert(std::is_standard_layout_v<P5TauParams>, "P5TauParams standard layout");

struct alignas(16) P5MergeParams {
    uint32_t S;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t eq_cap;
    uint32_t K_val;
    uint32_t sort_out;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(P5MergeParams) == 32, "P5MergeParams must be 32 B");

struct alignas(16) P5PostCandParams {
    int32_t  S;
    int32_t  P;
    int32_t  n_blks;
    int32_t  before;
    int32_t  ratio;
    int32_t  K_val;
    uint32_t kv_src_idx;
    uint32_t slot_id;
    uint32_t q_base_off;
    uint32_t q_mx4_sc_off_u32;
    uint32_t _pad[2];
};
static_assert(sizeof(P5PostCandParams) == 48, "P5PostCandParams must be 48 B");

struct alignas(16) P5Select512Params {
    uint32_t S;
    uint32_t n_blks;
    uint32_t K_val;
    uint32_t _pad;
};
static_assert(sizeof(P5Select512Params) == 16, "P5Select512Params must be 16 B");

struct alignas(16) P5DecodeParams {
    int32_t  B;
    int32_t  P_stride;
    int32_t  ratio;
    int32_t  S_K;
    int32_t  K_val;
    int32_t  K_blk;
    int32_t  force_latest;
    int32_t  m_tgs;
    uint32_t kv_src_idx;
    uint32_t shared_kv;
    uint32_t _pad0;
    uint32_t q_base_off;
    uint32_t q_mx4_sc_off_u32;
    uint32_t _pad_dec[3];
};
static_assert(sizeof(P5DecodeParams) == 64, "P5DecodeParams must be 64 B");

struct alignas(16) P5DecMergeParams {
    uint32_t B;
    uint32_t stride;
    uint32_t S_K;
    uint32_t K_val;
    uint32_t is_block;
    uint32_t q_base_off;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(P5DecMergeParams) == 32, "P5DecMergeParams must be 32 B");

struct alignas(16) P5VerifyIndexerParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t P_stride;
    uint32_t ratio;
    uint32_t S_K;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t force_latest;
    uint32_t kv_src_idx;
    uint32_t max_q_tiles_per_seq;
    uint32_t flags;
    uint32_t q_base_off;
    uint32_t _pad0;
    uint32_t q_mx4_sc_off_u32;
    uint32_t _pad2;
};
static_assert(sizeof(P5VerifyIndexerParams) == 64, "P5VerifyIndexerParams must be 64 B");
static_assert(std::is_standard_layout_v<P5VerifyIndexerParams>, "P5VerifyIndexerParams standard layout");

struct alignas(16) P5VerifyPostCandParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t n_blks;
    uint32_t kv_src_idx;
    uint32_t max_q_tiles_per_seq;
    uint32_t flags;
    uint32_t P_max;
    uint32_t q_mx4_sc_off_u32;
    uint32_t _pad[3];
};
static_assert(sizeof(P5VerifyPostCandParams) == 48, "P5VerifyPostCandParams must be 48 B");
static_assert(std::is_standard_layout_v<P5VerifyPostCandParams>, "P5VerifyPostCandParams standard layout");

// ============================================================================
// NP-2 Parameter Structs (Prof-K Streaming Verify + Zero-Sync Indirect + qmask)
// ============================================================================
struct alignas(16) P5StreamVerifyParams {
    uint32_t B;
    uint32_t total_q_chunk;
    uint32_t R_uniform;
    uint32_t q_base_off;
    uint32_t P_max;
    uint32_t n_strata;
    uint32_t n_p1_splits;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t eq_cap;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t bgt_cap;
    uint32_t beq_cap;
    uint32_t force_latest;
    uint32_t kv_src_idx;
    uint32_t flags;        // bit0=has_ragged, bit1=has_active_slots, bit2=use_bijective_hash
    uint32_t hash_seed;
    uint32_t fb_sk;
    uint32_t seq_base_off;
};
static_assert(sizeof(P5StreamVerifyParams) == 80, "P5StreamVerifyParams must be 80 B");
static_assert(std::is_standard_layout_v<P5StreamVerifyParams>, "P5StreamVerifyParams standard layout");

struct alignas(16) P5TauV3Params {
    uint32_t S;
    uint32_t N;
    uint32_t P_max;
    uint32_t q_base_off;
    uint32_t flags;        // bit0=is_block, bit1=reset_ovf
    uint32_t _pad[3];
};
static_assert(sizeof(P5TauV3Params) == 32, "P5TauV3Params must be 32 B");
static_assert(std::is_standard_layout_v<P5TauV3Params>, "P5TauV3Params standard layout");

struct alignas(16) P5MergeV3Params {
    uint32_t S;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t eq_cap;
    uint32_t K_val;
    uint32_t sort_out;
    uint32_t q_base_off;
    uint32_t _pad0;
};
static_assert(sizeof(P5MergeV3Params) == 32, "P5MergeV3Params must be 32 B");
static_assert(std::is_standard_layout_v<P5MergeV3Params>, "P5MergeV3Params standard layout");

struct alignas(16) P5OvfIndirectConfig {
    uint32_t score_gx;
    uint32_t score_gy;
    uint32_t score_gz;
    uint32_t m1_gx;
    uint32_t m1_gy;
    uint32_t m2_gx;
    uint32_t m2_gy;
    uint32_t sort_gx;
    uint32_t do_blocks;
    uint32_t _pad[3];
};
static_assert(sizeof(P5OvfIndirectConfig) == 48, "P5OvfIndirectConfig must be 48 B");
static_assert(std::is_standard_layout_v<P5OvfIndirectConfig>, "P5OvfIndirectConfig standard layout");

struct alignas(16) P5QmaskGroupDesc {
    uint32_t q_start_loc;
    uint32_t q_count;
    uint32_t slot_id;
    uint32_t P_seq;
};
static_assert(sizeof(P5QmaskGroupDesc) == 16, "P5QmaskGroupDesc must be 16 B");
static_assert(std::is_standard_layout_v<P5QmaskGroupDesc>, "P5QmaskGroupDesc standard layout");

struct alignas(16) P5UnionParams {
    uint32_t B;
    uint32_t R_uniform;
    uint32_t S;
    uint32_t P;
    uint32_t n_blks;
    uint32_t max_u_blks;
    uint32_t num_groups;
    uint32_t group_size;
    uint32_t u_thresh;
    uint32_t kv_src_idx;
    uint32_t q_base_off;
    uint32_t flags;        // bit0=use_grp_desc, bit1=shared_blocks_per_grp
};
static_assert(sizeof(P5UnionParams) == 48, "P5UnionParams must be 48 B");
static_assert(std::is_standard_layout_v<P5UnionParams>, "P5UnionParams standard layout");

struct alignas(16) P5Select512V3Params {
    uint32_t S;
    uint32_t n_blks;
    uint32_t K_val;
    uint32_t q_base_off;
    uint32_t flags;        // bit0=has_q_blk_ctr, bit1=emit_topk_sc, bit2=shared_blocks
    uint32_t R_uniform;
    uint32_t block_q_base_off;
    uint32_t _pad0;
};
static_assert(sizeof(P5Select512V3Params) == 32, "P5Select512V3Params must be 32 B");
static_assert(std::is_standard_layout_v<P5Select512V3Params>, "P5Select512V3Params standard layout");

// Binding v3 Option 3B / NP-3 verify scratch ceilings (canonical constant in v41_metal41_abi.h):
inline constexpr uint64_t kP5VerifyScoresMaxBytes    = ::kP5VerifyScoresMaxBytes; // <= 128 MiB idx_scores_u16
inline constexpr uint64_t kP5VerifySplitHistMaxBytes = 1ULL << 20;   // == 1.0 MiB idx_split_hist (1024 * 256 * 4 B)
static_assert(kP5VerifyScoresMaxBytes == (128ULL << 20), "kP5VerifyScoresMaxBytes must equal 128 MiB");

inline uint32_t p5_verify_select_sk(uint32_t total_q, uint32_t B, uint32_t max_q_tiles) noexcept {
    // Cap total_q * S_K <= 1024 so idx_split_hist fits strictly inside 1.0 MiB!
    const uint32_t q_eff = (total_q > 0u) ? total_q : 1u;
    const uint32_t sk_cap = (1024u / q_eff > 0u) ? (1024u / q_eff) : 1u;
    const uint32_t active_tgs = (B > 0u ? B : 1u) * (max_q_tiles > 0u ? max_q_tiles : 1u);
    const uint32_t sk_want = (160u + active_tgs - 1u) / active_tgs;
    uint32_t sk = (sk_want < sk_cap) ? sk_want : sk_cap;
    if (sk < 1u) sk = 1u;
    if (sk > 160u) sk = 160u;
    return sk;
}

// ============================================================================
// Live-Proven W0-P1v2 & NP-2 SLC-Optimal Scheduling & Bounded-Scratch Constants
// ============================================================================
inline constexpr uint32_t kP5PrefillStrata       = 256u;   // 1/64 uniform-stratified sample @ 1M
inline constexpr uint32_t kP5PrefillP1Splits     = 16u;
inline constexpr uint32_t kP5PrefillSK           = 20u;    // UP1-P07 rescued S_K=20: 4*20=80 TGs (0.0% idle!), 20*1152=23,040 global gt cap
inline constexpr uint32_t kP5B3aMaxSK            = 160u;   // UP4-P1 B3A-DynamicSK upper cap (2.00 waves on 80 cores!)
inline constexpr uint32_t kP5B3aMinSK            = 15u;    // UP4-P1 B3A-DynamicSK lower cap
inline constexpr uint32_t kP5PostCandTileMax     = 4096u;  // UP4-P1 RT1-D1-06: cap idx_scores_u16 <= 128 MiB @ M=8192
inline constexpr uint32_t kP5PrefillGtCap        = 1152u;  // Inverse-S_K scaled per split (20*1152 == 15*1536 == 23,040 global!)
inline constexpr uint32_t kP5PrefillEqCap        = 576u;   // Pigeonhole exact: >= 512 + 64 - 1
inline constexpr uint32_t kP5PrefillBgtCap       = 1152u;  // L20 block gt_ring per split (20*1152 == 23,040 global!)
inline constexpr uint32_t kP5PrefillBeqCap       = 2112u;  // Pigeonhole exact: >= 2048 + 8 - 1 (unconditional!)
inline constexpr uint32_t kP5PrefillTileNoBlocks = 4096u;  // Full M=4096 in ONE 1280-TG (8.00-wave) launch, 720.695 MiB <= 900 MiB!
inline constexpr uint32_t kP5PrefillTileBlocks   = 1536u;  // L20 tile cap (24 q_blks x 20 = 480 TGs = 3.00 exact waves!) -> 720.600 MiB <= 940 MiB, ring(256)=120.204 MiB <= 128 MiB!
inline constexpr uint32_t kP5DecodeB1SK          = 320u;   // B=1 1M SK=320 (8.50 KiB, 4 TGs/core)
inline constexpr uint32_t kP5DecodeB1MergeTGs    = 80u;    // 80-TG deterministic tie-prefix radix merge
inline constexpr uint32_t kP5VerifyStreamMinB    = 8u;     // v25 live-silicon gate: Prof-K streaming at B>=8, prod_p5 at B<8!
inline constexpr uint32_t kP5VerifyStreamL20WaveCapQ = 256u; // NP-2: 2x <=256 wave-chunking on L20 M=512 (<= 176 MiB <= 214 MiB!)
inline constexpr uint32_t kP5QmaskMaxGroupsPerChunk  = 32u;  // <= 16.0 MiB qm_pair_slc + <= 12.0 MiB u_blk/qm

// UP4-P1 B3A-DynamicSK: runtime S_K = min(160u, max(15u, ceil(160u / n_qblks)))
inline constexpr uint32_t p5_b3a_dynamic_sk(uint32_t n_qblks) noexcept {
    const uint32_t qb  = (n_qblks > 0u) ? n_qblks : 1u;
    const uint32_t raw = (kP5B3aMaxSK + qb - 1u) / qb;
    return (raw < kP5B3aMinSK) ? kP5B3aMinSK : ((raw > kP5B3aMaxSK) ? kP5B3aMaxSK : raw);
}
static_assert(p5_b3a_dynamic_sk(1u) == 160u, "B3A-DynamicSK(1) == 160");
static_assert(p5_b3a_dynamic_sk(4u) == 40u,  "B3A-DynamicSK(4) == 40");
static_assert(p5_b3a_dynamic_sk(8u) == 20u,  "B3A-DynamicSK(8) == 20");
static_assert(p5_b3a_dynamic_sk(16u) == 15u, "B3A-DynamicSK(16) == 15");

// Compute exact peak ring scratch bytes for a query tile of `s_tile` rows
// (samp_scores aliases gt_ring_i since Pass 1 and Pass 2 are non-overlapping!).
inline constexpr uint64_t p5_prefill_scratch_bytes(uint32_t s_tile, bool do_blocks) noexcept {
    const uint64_t st = uint64_t(s_tile);
    const uint64_t key_rings =
        st * kP5PrefillSK * kP5PrefillGtCap * (sizeof(uint16_t) + sizeof(int32_t)) +
        st * kP5PrefillSK * kP5PrefillEqCap * sizeof(int32_t) +
        st * kP5PrefillSK * 2u * sizeof(uint32_t) +
        st * sizeof(uint16_t) + 65536ULL;
    if (!do_blocks) return key_rings;
    const uint64_t blk_rings =
        st * kP5PrefillSK * kP5PrefillBgtCap * (sizeof(uint16_t) + sizeof(int32_t)) +
        st * kP5PrefillSK * kP5PrefillBeqCap * sizeof(int32_t) +
        st * kP5PrefillSK * 2u * sizeof(uint32_t) +
        st * sizeof(uint16_t) + 65536ULL;
    return key_rings + blk_rings;
}

inline constexpr uint64_t kP5PrefillRingDefaultBytes = p5_prefill_scratch_bytes(kP5PrefillTileBlocks, true);

// Enforce UP1-P07 / v3 §5.2 native scratch ceiling & Pass 3 S_K <= 256 at compile time!
static_assert(kP5PrefillSK <= 256u, "Pass 3 merge TG sp_g[256] requires S_K <= 256!");
static_assert(p5_prefill_scratch_bytes(kP5PrefillTileNoBlocks, false) <= (900ULL << 20),
              "Non-L20 prefill ring scratch must fit inside v3 §5.2 0.947 GiB budget at full M=4096!");
static_assert(p5_prefill_scratch_bytes(kP5PrefillTileBlocks, true) <= (940ULL << 20),
              "L20 prefill ring scratch must fit inside v3 §5.2 0.947 GiB budget!");

// Runtime s_tile_cap resolver (default: 1024 L2/8/14, 512 L20; clean override via
// OMLX_V41_P5_PREFILL_S_TILE_CAP / _NB / _L20 in {256, 512, 1024, 2048, 4096} for SD-02 FIFO sweep!)
inline uint32_t p5_clamp_prefill_s_tile_cap(uint32_t raw_cap, bool do_blocks) noexcept {
    if (raw_cap == 0u) return do_blocks ? kP5PrefillTileBlocks : kP5PrefillTileNoBlocks;
    // Accept exact power-of-two sweep points {256, 512, 1024, 2048, 4096} (or round down to nearest 64, clamp [64, 4096])
    uint32_t v = (raw_cap < 64u) ? 64u : ((raw_cap > 4096u) ? 4096u : raw_cap);
    v = (v & ~63u);
    if (do_blocks && v > 2048u) v = 2048u; // L20 2048 already fits v3 §5.2 0.835 GiB ceiling
    return v;
}

uint32_t resolve_prefill_s_tile_cap(bool do_blocks, uint32_t max_M = 4096u) noexcept;

// NP-2 Prof-K Streaming Verify split-K selector & exact ring footprint helper
inline constexpr uint32_t p5_verify_stream_select_sk(uint32_t B_chunk, uint32_t P_max) noexcept {
    const uint32_t b_eff = (B_chunk > 0u) ? B_chunk : 1u;
    const uint32_t n_tiles = (P_max + 63u) >> 6;
    const uint32_t n_chunks = (n_tiles + 3u) >> 2;
    uint32_t sk = 160u / b_eff;
    if (sk > 16u) sk = 16u;
    if (sk < 4u) sk = 4u;
    if (n_chunks > 0u && sk > n_chunks) sk = n_chunks;
    if (sk < 1u) sk = 1u;
    return sk;
}

inline constexpr uint64_t p5_verify_stream_ring_bytes(uint32_t total_q_chunk, uint32_t S_K, bool do_blocks) noexcept {
    const uint64_t q   = uint64_t(total_q_chunk > 0u ? total_q_chunk : 1u);
    const uint64_t sk  = uint64_t(S_K > 0u ? S_K : 1u);
    const uint64_t gt_cap  = (12288u + sk - 1u) / sk > 1536u ? ((12288u + sk - 1u) / sk) : 1536u;
    const uint64_t eq_cap  = 576u;
    const uint64_t bgt_cap = (12288u + sk - 1u) / sk > 1536u ? ((12288u + sk - 1u) / sk) : 1536u;
    const uint64_t beq_cap = 2112u;
    // Account for samp_scores aliasing max(samp_sc, gt_ring_i) and samp_bmax aliasing max(samp_bm, bgt_ring_i),
    // plus fused hi-8 histograms, tau arrays, ovf_flag, ovf_indirect_args[7], and optional sc scratch!
    const uint64_t samp_sc_bytes = q * 256ULL * 64ULL * 2ULL;
    const uint64_t gt_i_bytes    = q * sk * gt_cap * 4ULL;
    const uint64_t gt_k_bytes    = q * sk * gt_cap * 2ULL;
    const uint64_t eq_i_bytes    = q * sk * eq_cap * 4ULL;
    uint64_t bytes = ((gt_k_bytes + 255ULL) & ~255ULL)
                   + (((samp_sc_bytes > gt_i_bytes ? samp_sc_bytes : gt_i_bytes) + 255ULL) & ~255ULL)
                   + ((eq_i_bytes + 255ULL) & ~255ULL)
                   + ((q * sk * 8ULL + 255ULL) & ~255ULL)
                   + ((q * 256ULL * 4ULL + 255ULL) & ~255ULL)
                   + ((q * 2ULL + 255ULL) & ~255ULL)
                   + 4096ULL; // ovf_flag + ovf_indirect_args + alignment headroom
    if (do_blocks) {
        const uint64_t samp_bm_bytes = q * 256ULL * 8ULL * 2ULL;
        const uint64_t bgt_i_bytes   = q * sk * bgt_cap * 4ULL;
        const uint64_t bgt_k_bytes   = q * sk * bgt_cap * 2ULL;
        const uint64_t beq_i_bytes   = q * sk * beq_cap * 4ULL;
        bytes += ((bgt_k_bytes + 255ULL) & ~255ULL)
               + (((samp_bm_bytes > bgt_i_bytes ? samp_bm_bytes : bgt_i_bytes) + 255ULL) & ~255ULL)
               + ((beq_i_bytes + 255ULL) & ~255ULL)
               + ((q * sk * 8ULL + 255ULL) & ~255ULL)
               + ((q * 256ULL * 4ULL + 255ULL) & ~255ULL)
               + ((q * 2ULL + 255ULL) & ~255ULL)
               + 4096ULL;
    }
    return bytes;
}

// Exact Shared-KV BQ=32 (B=16..32) / BQ=64 (B=33..256) scheduling & arena sizing helper
inline constexpr uint32_t p5_shared_kv_sk(uint32_t B) noexcept {
    const uint32_t n_qblks = (B <= 32u) ? ((B + 31u) / 32u) : ((B + 63u) / 64u);
    const uint32_t target  = 160u / (n_qblks > 0u ? n_qblks : 1u);
    // At B=256 (n_qblks=4), S_K=80 launches 320 TGs = 2.00 exact waves (26.4 ms vs 37.40 ms v3!)
    const uint32_t sk_min  = (B > 32u) ? 80u : 16u;
    const uint32_t sk_v    = (target < sk_min) ? sk_min : target;
    return (sk_v > 160u) ? 160u : sk_v;
}

inline constexpr uint32_t p5_shared_kv_pigeonhole_beq_cap(uint32_t P, uint32_t S_K) noexcept {
    // UP6-P8 Pigeonhole exactness: each split owns at most ceil(ceil(P/256) / S_K) chunks x 32 blocks!
    const uint32_t n_chunks = (P + 255u) / 256u;
    const uint32_t max_c_per_s = (S_K > 0u) ? ((n_chunks + S_K - 1u) / S_K) : n_chunks;
    const uint32_t cap = max_c_per_s * 32u;
    if (cap < 32u) return 32u;
    return (cap > 2112u) ? 2112u : cap;
}

inline constexpr uint64_t p5_shared_kv_arena_bytes(uint32_t B, bool do_blocks) noexcept {
    const uint32_t S_K     = p5_shared_kv_sk(B);
    const uint32_t gt_raw  = (131072u + S_K - 1u) / S_K;
    const uint32_t gt_cap  = (gt_raw > 768u) ? gt_raw : 768u;
    const uint32_t eq_cap  = 576u;
    const uint32_t bgt_raw = (65536u + S_K - 1u) / S_K;
    const uint32_t bgt_cap = (bgt_raw > 512u) ? bgt_raw : 512u;
    // RT1-D3-04 binding fix: unconditional beq_cap = 2112 (Pigeonhole exact: >= 2048 + 8 - 1)!
    const uint32_t beq_cap = 2112u;
    uint64_t total = uint64_t(B) * S_K * (uint64_t(gt_cap) * 6ULL + uint64_t(eq_cap) * 4ULL)
                   + uint64_t(S_K) * B * 8ULL + uint64_t(B) * 2ULL + uint64_t(S_K) * 16ULL + (2ULL << 20);
    if (do_blocks) {
        total += uint64_t(B) * S_K * (uint64_t(bgt_cap) * 6ULL + uint64_t(beq_cap) * 4ULL)
               + uint64_t(S_K) * B * 8ULL + uint64_t(B) * 2ULL + (2ULL << 20);
    }
    return total;
}

// Compute exact qmask union scratch bytes for up to `max_groups` groups (default <= 32 groups, <= 32 MiB)
inline constexpr uint64_t p5_qmask_union_scratch_bytes(uint32_t max_groups, uint32_t P_max, uint32_t max_u_blks = 32768u) noexcept {
    const uint64_t mg      = uint64_t(max_groups > 0u ? max_groups : 1u);
    const uint64_t mblks   = ((uint64_t(P_max) + 7ULL) >> 3) < 131072ULL ? ((uint64_t(P_max) + 7ULL) >> 3) : 131072ULL;
    const uint64_t n_pairs = (mblks + 1ULL) >> 1;
    const uint64_t mu      = uint64_t(max_u_blks > 0u ? max_u_blks : 1u);
    return mg * n_pairs * 4ULL           // qm_pair_slc
         + mg * mu * (4ULL + 2ULL) * 2ULL // u_blk_tmp, u_qm_tmp, u_blk_ids, u_qmask
         + mg * (4ULL + 4ULL + 4ULL + 16ULL) // u_cnt, distinct_mask_cnt, group_mode, grp_desc
         + 65536ULL;
}


// UP6-P8 BW1 KV-Tile-Outer Verify Shared-Prefix Parameter Structs & Budget Helper
struct alignas(16) P5Bw1Params {
    uint32_t M;
    uint32_t P_beg;
    uint32_t P_end;
    uint32_t ratio;
    uint32_t n_strata;
    uint32_t n_p1_splits;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t eq_cap;
    uint32_t bgt_cap;
    uint32_t beq_cap;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t kv_src_idx;
    uint32_t shared_slot;
    uint32_t flags;
};
static_assert(sizeof(P5Bw1Params) == 64, "P5Bw1Params must be 64 B");

struct alignas(16) P5MergePairParams {
    uint32_t M;
    uint32_t K_val;
    uint32_t is_block;
    uint32_t sort_out;
    uint32_t emit_scores;
    uint32_t P_shared_elem;
    uint32_t flags;
    uint32_t _pad0;
};
static_assert(sizeof(P5MergePairParams) == 32, "P5MergePairParams must be 32 B");

inline constexpr uint32_t kP5Bw1SK      = 160u;
inline constexpr uint32_t kP5Bw1GtCap   = 16384u;
inline constexpr uint32_t kP5Bw1EqCap   = 576u;
inline constexpr uint32_t kP5Bw1BgtCap  = 16384u;
inline constexpr uint32_t kP5Bw1BeqCap  = 2112u;

inline constexpr uint64_t p5_bw1_align128(uint64_t v) noexcept {
    return (v + 127ULL) & ~127ULL;
}

// Total sc.idx_prefill_ring footprint for BW1 + 2-half merge + topk_sc_u16 + ovf metadata.
// At M=192, L20: ~44.26 MiB <= 128 MiB (+0 B extra Set 24 RAM!).
inline constexpr uint64_t p5_bw1_ring_plus_merge_bytes(uint32_t M, bool do_blocks) noexcept {
    const uint64_t m = uint64_t(M);
    uint64_t sz = 0ULL;
    sz = p5_bw1_align128(sz + m * kP5Bw1GtCap * 4ULL);   // gt_ring_i (aliases samp_scores)
    sz = p5_bw1_align128(sz + m * kP5Bw1GtCap * 2ULL);   // gt_ring_k
    sz = p5_bw1_align128(sz + m * kP5Bw1EqCap * 4ULL);   // eq_ring_i
    sz = p5_bw1_align128(sz + m * 32ULL * 4ULL);         // gt_cnt (128 B padded)
    sz = p5_bw1_align128(sz + m * 32ULL * 4ULL);         // eq_cnt
    sz = p5_bw1_align128(sz + m * 256ULL * 4ULL);        // eq_idx_hist
    sz = p5_bw1_align128(sz + m * 2ULL);                 // tau_in
    sz = p5_bw1_align128(sz + m * 4ULL);                 // ovf_per_q
    sz = p5_bw1_align128(sz + m * 16ULL);                // ovf_desc (uint4)
    sz = p5_bw1_align128(sz + 128ULL);                   // indirect args
    if (do_blocks) {
        sz = p5_bw1_align128(sz + m * kP5Bw1BgtCap * 4ULL); // bgt_ring_i (aliases samp_bmax)
        sz = p5_bw1_align128(sz + m * kP5Bw1BgtCap * 2ULL); // bgt_ring_k
        sz = p5_bw1_align128(sz + m * kP5Bw1BeqCap * 4ULL); // beq_ring_i
        sz = p5_bw1_align128(sz + m * 32ULL * 4ULL);        // bgt_cnt
        sz = p5_bw1_align128(sz + m * 32ULL * 4ULL);        // beq_cnt
        sz = p5_bw1_align128(sz + m * 256ULL * 4ULL);       // beq_idx_hist
        sz = p5_bw1_align128(sz + m * 2ULL);                // tau_blk_in
    }
    // 2-half SoA merge scratch (keys: 512 * 6 B * 2 = 6 KiB/q; blocks: 2048 * 6 B * 2 = 24 KiB/q)
    sz = p5_bw1_align128(sz + m * kIdxTopK * 4ULL);      // sh_k_idx
    sz = p5_bw1_align128(sz + m * kIdxTopK * 2ULL);      // sh_k_sc
    sz = p5_bw1_align128(sz + m * kIdxTopK * 4ULL);      // sf_k_idx
    sz = p5_bw1_align128(sz + m * kIdxTopK * 2ULL);      // sf_k_sc
    sz = p5_bw1_align128(sz + m * kIdxTopK * 2ULL);      // topk_sc_u16
    if (do_blocks) {
        sz = p5_bw1_align128(sz + m * kCandTopKBlocks * 4ULL); // sh_b_idx
        sz = p5_bw1_align128(sz + m * kCandTopKBlocks * 2ULL); // sh_b_sc
        sz = p5_bw1_align128(sz + m * kCandTopKBlocks * 4ULL); // sf_b_idx
        sz = p5_bw1_align128(sz + m * kCandTopKBlocks * 2ULL); // sf_b_sc
        sz = p5_bw1_align128(sz + m * kCandTopKBlocks * 2ULL); // out_b_sc
        sz = p5_bw1_align128(sz + m * 4ULL);                   // latest_blk_per_q
    }
    return sz;
}
static_assert(p5_bw1_ring_plus_merge_bytes(192u, true) <= (128ULL << 20),
              "BW1 M=192 L20 ring + merge must fit inside existing 128 MiB idx_prefill_ring!");

inline uint32_t select_decode_sk(uint32_t batch_size) noexcept {
    if (batch_size <= 1u) return kP5DecodeB1SK;
    const uint32_t sk = 160u / batch_size;
    return (sk > 0u) ? sk : 1u;
}

inline uint32_t select_decode_merge_tgs(uint32_t batch_size) noexcept {
    if (batch_size <= 1u) return kP5DecodeB1MergeTGs;
    if (batch_size >= 128u) return 1u;
    const uint32_t mt = 128u / batch_size;
    return (mt > 0u) ? mt : 1u;
}

inline bool is_post_candidate_layer(uint32_t layer_idx) noexcept {
    return layer_idx > kCandSrcLayer; // L24, L28, L32, L36
}

inline bool is_candidate_source_layer(uint32_t layer_idx) noexcept {
    return layer_idx == kCandSrcLayer; // L20
}

inline uint32_t compute_prefill_key_sample_rank(uint32_t P, uint32_t samp_len, uint32_t k_val) noexcept {
    if (samp_len == 0u || P == 0u || k_val == 0u) return 1u;
    if (P <= samp_len) return (k_val < samp_len) ? k_val : samp_len;
    // Target ~8,192 global > tau candidates (~546/split << gt_cap=1536, 42-sigma above K=512 -> 0 overflow, 0 mismatch!)
    const uint64_t scaled = (8192ULL * uint64_t(samp_len) + uint64_t(P) - 1ULL) / uint64_t(P);
    uint32_t rank = (scaled < 64ULL) ? 64u : static_cast<uint32_t>(scaled);
    if (rank > k_val) rank = k_val;
    if (rank > samp_len) rank = samp_len;
    return rank;
}

inline uint32_t compute_l20_block_sample_rank(uint32_t total_blocks, uint32_t samp_blocks, uint32_t k_blk) noexcept {
    if (samp_blocks == 0u || total_blocks == 0u || k_blk == 0u) return 1u;
    if (samp_blocks >= total_blocks) return (k_blk < samp_blocks) ? k_blk : samp_blocks;
    const uint64_t scaled = (uint64_t(k_blk) * uint64_t(samp_blocks) * 5ULL + (2ULL * uint64_t(total_blocks) - 1ULL))
                          / (2ULL * uint64_t(total_blocks));
    uint32_t rank = (scaled < 96ULL) ? 96u : static_cast<uint32_t>(scaled);
    if (rank > samp_blocks) rank = samp_blocks;
    return rank;
}

// ============================================================================
// GPU Scratch & Dispatch Descriptor Structs (Zero CPU Sync inside Metal 4.1 CB)
// ============================================================================
struct P5PrefillSourceArgs {
    uint64_t q_gpu_addr;          // [S, 32, 128] bfloat16
    uint64_t keys_gpu_addr;       // [P, 68] uint8 (when !paged)
    uint64_t w_gpu_addr;          // [S, 32] float32
    uint64_t state_pool_gpu_addr; // BatchedV41StatePool* (when paged)
    uint64_t multiseq_gpu_addr;   // MultiSeqMeta* (when has_multiseq)
    const MultiSeqMeta* multiseq_cpu_ptr; // CPU view of MultiSeqMeta for exact per-seq tile grid count
    // Pre-allocated bounded scratch GPU addresses (sized for s_tile <= 2048 non-L20 / <= 1024 L20 -> <= 0.77 GiB!):
    uint64_t samp_scores_addr;    // [s_tile, n_strata * 64] uint16 (if 0, aliases gt_ring_i_addr!)
    uint64_t samp_bmax_addr;      // [s_tile, n_strata * 8] uint16 (if 0, aliases bgt_ring_i_addr!)
    uint64_t tau_addr;            // [s_tile] uint16
    uint64_t tau_blk_addr;        // [s_tile] uint16 (L20)
    uint64_t gt_ring_k_addr;      // [s_tile, S_K, gt_cap] uint16
    uint64_t gt_ring_i_addr;      // [s_tile, S_K, gt_cap] int32
    uint64_t eq_ring_i_addr;      // [s_tile, S_K, eq_cap] int32
    uint64_t gt_cnt_addr;         // [S_K, s_tile] uint32
    uint64_t eq_cnt_addr;         // [S_K, s_tile] uint32
    uint64_t ovf_flag_addr;       // [S_K * max_qblks] uint32
    uint64_t bgt_ring_k_addr;     // [s_tile, S_K, bgt_cap] uint16 (L20)
    uint64_t bgt_ring_i_addr;     // [s_tile, S_K, bgt_cap] int32 (L20)
    uint64_t beq_ring_i_addr;     // [s_tile, S_K, beq_cap] int32 (L20)
    uint64_t bgt_cnt_addr;        // [S_K, s_tile] uint32 (L20)
    uint64_t beq_cnt_addr;        // [S_K, s_tile] uint32 (L20)
    // Outputs:
    uint64_t out_idx_addr;        // [S, 512] int32 (chronological ascending, leading -1)
    uint64_t out_blocks_addr;     // [S, 2048] int32 (L20 only)
    // Constant parameter scratch slice (256 B per tile, >= 256 * ceil(S/s_tile) B):
    uint64_t param_buf_gpu_addr;
    void*    param_buf_cpu_ptr;
    // Layer & geometry config:
    uint32_t layer_idx;
    int32_t  S;
    int32_t  P;
    int32_t  before;
    int32_t  ratio;
    int32_t  s_tile_cap;          // 0 -> auto (2048 non-L20 / 1024 L20 -> <= 0.77 GiB!)
    uint32_t kv_src_idx;
    uint32_t slot_id;
    bool     paged;
    bool     has_multiseq;
    uint64_t q_sc_gpu_addr = 0ULL; // UP6-P5: split-plane MXFP4 UE8M0 plane (0 => BF16 q)
};

struct P5PostCandArgs {
    uint64_t q_gpu_addr;          // [S, 32, 128] bfloat16
    uint64_t keys_gpu_addr;       // [P, 68] uint8 (when !paged)
    uint64_t w_gpu_addr;          // [S, 32] float32
    uint64_t block_idx_addr;      // [S, n_blks] int32 (<= 2048, ZERO candidate_rows!)
    uint64_t starts_opt_addr;     // optional [S] int32 (0 -> before + s)
    uint64_t slots_opt_addr;      // optional [S] uint16 (0 -> slot_id)
    uint64_t state_pool_gpu_addr; // BatchedV41StatePool* (when paged)
    uint64_t multiseq_gpu_addr;   // MultiSeqMeta* (when has_multiseq)
    uint64_t scores_u16_addr;     // scratch [S_chunk, n_blks * 8] uint16 (<= scores_u16_cap_bytes!)
    uint64_t out_idx_addr;        // [S, 512] int32
    uint64_t topk_sc_u16_addr;    // optional [S, 512] uint16 (0 -> omit)
    uint64_t scores_u16_cap_bytes;// 0 -> default kP5VerifyScoresMaxBytes (128 MiB) -> auto-chunks S!
    uint64_t param_buf_gpu_addr;  // >= 256 B * n_chunks
    void*    param_buf_cpu_ptr;
    int32_t  S;
    int32_t  P;
    int32_t  n_blks;
    int32_t  before;
    int32_t  ratio;
    uint32_t kv_src_idx;
    uint32_t slot_id;
    bool     paged;
    bool     has_multiseq;
    uint64_t q_sc_gpu_addr = 0ULL; // UP6-P5: split-plane MXFP4 UE8M0 plane (0 => BF16 q)
};

struct P5DecodeArgs {
    uint64_t q_gpu_addr;          // [B, 32, 128] bfloat16
    uint64_t keys_gpu_addr;       // linear keys (when !paged)
    uint64_t w_gpu_addr;          // [B, 32] float32
    uint64_t vis_per_req_addr;    // [B] int32 (per-req visible count; 0 -> skip!)
    uint64_t slots_opt_addr;      // [B] uint16 StatePool slots (when paged)
    uint64_t state_pool_gpu_addr; // BatchedV41StatePool* (when paged)
    // Scratch buffers (indep-KV path, chunked strictly <= scores_u16_cap_bytes via q_base_off!):
    uint64_t scores_u16_addr;     // [B_chunk, P_stride] uint16
    uint64_t scores_u16_cap_bytes;// 0 -> kP5VerifyScoresMaxBytes (128 MiB)
    uint64_t bmax_u16_addr;       // [B_chunk, (P_stride+7)/8] uint16 (L20)
    uint64_t split_hist_addr;     // [B_chunk, S_K, 256] uint32
    uint64_t split_bhist_addr;    // [B_chunk, S_K, 256] uint32 (L20)
    uint64_t lo_hists_addr;       // [B_chunk, m_tgs, 256] uint32
    uint64_t meta_addr;           // [B_chunk, 4] uint32
    uint64_t lo_bhists_addr;      // [B_chunk, m_tgs, 256] uint32 (L20)
    uint64_t bmeta_addr;          // [B_chunk, 4] uint32 (L20)
    // Scratch arena for native Shared-KV BQ=32 / BQ=64 path (when shared_kv && B >= 16 && P_stride >= 16384):
    uint64_t shared_kv_arena_addr;
    uint64_t shared_kv_ovf_addr;  // optional 4-byte sticky atomic overflow flag (0 -> uses internal arena slot)
    // Outputs:
    uint64_t out_idx_addr;          // [B, 512] int32
    uint64_t out_blocks_addr;       // [B, 2048] int32 (L20)
    uint64_t out_scores_addr;       // UP6-P8: optional [B, 512] uint16 aligned with out_idx
    uint64_t out_bmax_addr;         // UP6-P8: optional [B, 2048] uint16 aligned with out_blocks
    uint64_t param_buf_gpu_addr;    // >= 256 B * n_chunks
    void*    param_buf_cpu_ptr;
    uint32_t layer_idx;
    int32_t  B;
    int32_t  P_stride;
    int32_t  ratio;
    uint32_t kv_src_idx;
    uint32_t shared_slot_id;        // Slot ID when paged && shared_kv
    int32_t  P_beg;                 // UP6-P8: start compressed row (0 = full)
    bool     shared_kv;
    bool     paged;
    uint64_t q_sc_gpu_addr = 0ULL; // UP6-P5: split-plane MXFP4 UE8M0 plane (0 => BF16 q)
    uint8_t  force_latest_override; // UP6-P8: 0 = force off, 1 = force on, 2 = auto (default)
    uint8_t  _pad_dec;
};

struct P5Bw1SharedArgs {
    uint64_t q_gpu_addr;
    uint64_t keys_gpu_addr;
    uint64_t w_gpu_addr;
    uint64_t vis_per_q_addr;
    uint64_t state_pool_gpu_addr;
    uint64_t arena_base_addr;       // sc.idx_prefill_ring (128 MiB)
    uint64_t out_sh_idx_addr;       // [M, 512] int32
    uint64_t out_sh_sc_addr;        // [M, 512] uint16
    uint64_t out_sh_bidx_addr;      // [M, 2048] int32 (L20)
    uint64_t out_sh_bsc_addr;       // [M, 2048] uint16 (L20)
    uint64_t param_buf_gpu_addr;    // >= 512 B
    void*    param_buf_cpu_ptr;
    uint32_t M;
    uint32_t P_beg;
    uint32_t P_end;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t shared_slot_id;
    bool     do_blocks;
    bool     force_latest;
};

struct P5MergePairArgs {
    uint64_t idx_a_addr;
    uint64_t sc_a_addr;
    uint64_t idx_b_addr;
    uint64_t sc_b_addr;
    uint64_t latest_blk_addr;       // optional [M] int32 (L20 pin)
    uint64_t out_idx_addr;
    uint64_t out_sc_addr;
    uint64_t param_buf_gpu_addr;    // >= 64 B
    void*    param_buf_cpu_ptr;
    uint32_t M;
    uint32_t K_val;
    uint32_t P_shared_elem;
    bool     is_block;
    bool     sort_out;
    bool     emit_scores;
};

struct P5VerifyIndexerArgs {
    uint64_t q_gpu_addr;          // [total_q, 32, 128] bf16
    uint64_t keys_gpu_addr;       // linear [B, P_stride, 68] when !paged (0 allowed when paged)
    uint64_t w_gpu_addr;          // [total_q, 32] fp32
    uint64_t vis_per_q_addr;      // [total_q] int32 visible compressed key count per query
    uint64_t seq_offsets_addr;    // optional [B] uint32 (0 -> uniform R_uniform)
    uint64_t seq_lens_addr;       // optional [B] uint32 (0 -> uniform R_uniform)
    uint64_t active_slots_addr;   // optional [B] uint16 StatePool slot_id (0 -> 0..B-1)
    uint64_t state_pool_gpu_addr; // BatchedV41StatePool* (when paged)
    // Optional CPU views of seq_offsets / seq_lens / active_slots when ragged (used for exact chunk/wave slicing):
    const uint32_t* seq_offsets_cpu;
    const uint32_t* seq_lens_cpu;
    const uint16_t* active_slots_cpu;
    // Scratch buffers (enforced <= 128 MiB idx_scores_u16, == 1.0 MiB idx_split_hist):
    uint64_t scores_u16_addr;     // [q_chunk, P_stride] uint16 (<= scores_u16_cap_bytes <= 128 MiB)
    uint64_t scores_u16_cap_bytes;// 0 -> kP5VerifyScoresMaxBytes (128 MiB)
    uint64_t bmax_u16_addr;       // [q_chunk, (P_stride+7)/8] uint16 (L20)
    uint64_t split_hist_addr;     // [q_chunk, S_K, 256] uint32 (<= 1.0 MiB)
    uint64_t split_bhist_addr;    // [q_chunk, S_K, 256] uint32 (L20, <= 1.0 MiB)
    uint64_t lo_hists_addr;       // [q_chunk, m_tgs, 256] uint32
    uint64_t meta_addr;           // [q_chunk, 4] uint32
    uint64_t lo_bhists_addr;      // [q_chunk, m_tgs, 256] uint32 (L20)
    uint64_t bmeta_addr;          // [q_chunk, 4] uint32 (L20)
    // NP-2 Streaming Verify ring scratch (214 MiB idx_prefill_ring) + optional GPU-indirect ovf args buffer:
    uint64_t stream_ring_addr;    // Base of idx_prefill_ring (0 -> fallback to bq16)
    uint64_t stream_ring_bytes;   // Capacity of stream_ring_addr in bytes
    uint64_t ovf_flag_out_addr;   // Optional 4B GPU address to inspect ovf_flag[0] (0 -> ring internal)
    // Outputs:
    uint64_t out_idx_addr;        // [total_q, 512] int32 (chronological ascending, leading -1)
    uint64_t topk_sc_u16_addr;    // optional [total_q, 512] uint16 (emitted for 0-rescore P1 merge!)
    uint64_t out_blocks_addr;     // [total_q, 2048] int32 (L20)
    uint64_t blocks_sc_u16_addr;  // optional [total_q, 2048] uint16 (L20, emitted for P1 eviction fix!)
    // Constant param scratch (>= 512 B * n_waves + vgroup arrays):
    uint64_t param_buf_gpu_addr;
    void*    param_buf_cpu_ptr;
    uint64_t param_buf_bytes;
    uint32_t layer_idx;
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t R_max;
    uint32_t P_stride;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t override_sk;         // 0 -> auto
    bool     paged;
    bool     use_streaming_profk; // true at B>=8 (v25 live-silicon routing); false at B<8 (prod_p5!)
    uint64_t q_sc_gpu_addr = 0ULL; // UP6-P5: split-plane MXFP4 UE8M0 plane (0 => BF16 q)
};

struct P5VerifyPostCandArgs {
    uint64_t q_gpu_addr;          // [total_q, 32, 128] bf16
    uint64_t keys_gpu_addr;       // linear [B, P_max, 68] when !paged
    uint64_t w_gpu_addr;          // [total_q, 32] fp32
    uint64_t block_idx_addr;      // [B, n_blks] int32 if shared_blocks else [total_q, n_blks] int32
    uint64_t vis_per_q_addr;      // [total_q] int32 (capped to c_len_prior!)
    uint64_t seq_offsets_addr;    // optional [B] uint32
    uint64_t seq_lens_addr;       // optional [B] uint32
    uint64_t active_slots_addr;   // optional [B] uint16
    uint64_t state_pool_gpu_addr; // BatchedV41StatePool* (when paged)
    // Optional CPU views for qmask group descriptor packing (ragged/multi-slot):
    const uint32_t* seq_offsets_cpu;
    const uint32_t* seq_lens_cpu;
    const uint16_t* active_slots_cpu;
    // Scratch:
    uint64_t scores_u16_addr;     // scratch [q_chunk, n_blks * 8] uint16
    uint64_t scores_u16_cap_bytes;// 0 -> kP5VerifyScoresMaxBytes (128 MiB)
    uint64_t union_scratch_addr;  // NP-2 qmask union scratch inside idx_prefill_ring (0 -> fallback nax)
    uint64_t union_scratch_bytes; // Capacity in bytes
    // Outputs:
    uint64_t out_idx_addr;        // [total_q, 512] int32
    uint64_t topk_sc_u16_addr;    // optional [total_q, 512] uint16 (emitted by blkid_det!)
    uint64_t param_buf_gpu_addr;  // >= 1024 B * n_chunks (qmask) or >= 256 B (unchunked)
    void*    param_buf_cpu_ptr;
    uint64_t param_buf_bytes;
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t R_max;
    uint32_t n_blks;
    uint32_t P_max;
    uint32_t kv_src_idx;          // 3 (L20 keys)
    bool     shared_blocks;       // true -> [B, n_blks] shared across BQ=16; false -> [total_q, n_blks]
    bool     paged;
    bool     use_qmask_clustered; // NP-2: true everywhere when union_scratch_addr != 0 && P_max <= 1048576!
    uint64_t q_sc_gpu_addr = 0ULL; // UP6-P5: split-plane MXFP4 UE8M0 plane (0 => BF16 q)
};

// UP-6 P5 Verify shared-prefix BW1 host dispatch descriptor (enters exec.mm:5300-5406)
struct P5VerifySharedArgs {
    uint64_t q_gpu_addr;              // [total_q, 32, 128] bf16
    uint64_t keys_gpu_addr;           // linear [B, P_stride, 68] when !paged (0 allowed when paged)
    uint64_t w_gpu_addr;              // [total_q, 32] fp32
    uint64_t vis_per_q_addr;          // [total_q] int32
    uint64_t suffix_start_per_q_addr; // [total_q] int32 = P_shared_rows
    uint64_t latest_blk_per_q_addr;   // [total_q] int32 = (v_scan[g] > 0) ? ((v_scan[g]-1)>>3) : -1
    uint64_t seq_offsets_addr;        // optional [B] uint32
    uint64_t seq_lens_addr;           // optional [B] uint32
    uint64_t active_slots_addr;       // optional [B] uint16
    uint64_t state_pool_gpu_addr;     // BatchedV41StatePool* (when paged)
    uint64_t arena_ring_addr;         // sc.idx_prefill_ring (128 MiB: 38.44M BW1 + 5.625M merge + ovf/sc)
    uint64_t scores_u16_addr;         // sc.idx_scores_u16 (128 MiB: suffix + indirect fallback)
    uint64_t out_idx_addr;            // sc.idx_topk [total_q, 512] int32
    uint64_t out_topk_sc_addr;        // [total_q, 512] uint16
    uint64_t out_blocks_addr;         // sc.idx_blocks [total_q, 2048] int32 (L20)
    uint64_t param_buf_gpu_addr;      // >= 1024 B (64 B-aligned)
    void*    param_buf_cpu_ptr;
    uint32_t layer_idx;
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t R_max;
    uint32_t P_shared_rows;
    uint32_t P_suffix_max;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t shared_slot_id;
    bool     paged;
};

// ============================================================================
// DEV-01D Restored Parameter Structs & Helpers (UP1-P08, UP2-P8, UP3-P5, UP7-P10)
// ============================================================================

// UP1-P08 W0-2 Sub-Byte / INT8 NAX Prefill Pass 2 mode selector (OMLX_V41_P5_MODE)
enum class P5KernelMode : uint8_t {
    kBf16     = 0u,
    kKi8      = 1u,
    kFp4TgMem = 2u,
};

inline constexpr P5KernelMode select_p5_kernel_mode(uint32_t layer_idx, P5KernelMode requested) noexcept {
    if (requested == P5KernelMode::kKi8 && layer_idx == 14u) {
        return P5KernelMode::kBf16;
    }
    return requested;
}

// UP2-P8 v3 Crown-Jewel Parameter Structs & Hybrid Exact Policy
struct alignas(16) P5V3VerifyHqParams {
    uint32_t B;
    uint32_t R_uniform;
    uint32_t r_chunk_base;
    uint32_t r_chunk_len;
    uint32_t P_stride;
    uint32_t S_K;
    uint32_t kv_src_idx;
    uint32_t flags;
    uint32_t force_latest;
    uint32_t scores_cap_rows;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(P5V3VerifyHqParams) == 48, "P5V3VerifyHqParams must be 48 B");
static_assert(std::is_standard_layout_v<P5V3VerifyHqParams>, "P5V3VerifyHqParams standard layout");

struct alignas(16) P5V3PostCandSoa4tgParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t n_blks;
    uint32_t n_blks_max;
    uint32_t kv_src_idx;
    uint32_t flags;
    uint32_t P_max;
    uint32_t max_pages;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(P5V3PostCandSoa4tgParams) == 48, "P5V3PostCandSoa4tgParams must be 48 B");
static_assert(std::is_standard_layout_v<P5V3PostCandSoa4tgParams>, "P5V3PostCandSoa4tgParams standard layout");

struct alignas(16) P5V3WalkfirstParams {
    uint32_t total_q;
    uint32_t P_stride;
    uint32_t K_val;
    uint32_t max_vis_cap;
    uint32_t _pad[4];
};
static_assert(sizeof(P5V3WalkfirstParams) == 32, "P5V3WalkfirstParams must be 32 B");
static_assert(std::is_standard_layout_v<P5V3WalkfirstParams>, "P5V3WalkfirstParams standard layout");

enum class P5HybridMode : uint8_t {
    kOptionBWalkfirst = 0u,
    kOptionBChunked   = 1u,
    kOptionAStreaming = 2u,
};

inline constexpr P5HybridMode p5_select_hybrid_policy(
    uint32_t total_q,
    uint32_t P_stride,
    uint32_t R_max,
    bool do_blocks = false) noexcept
{
    const uint64_t scores_bytes = static_cast<uint64_t>(total_q) * static_cast<uint64_t>(P_stride) * 2ULL;
    if (P_stride >= kP5HybridStreamMinCtx || scores_bytes > ::kP5VerifyScoresMaxBytes) {
        return P5HybridMode::kOptionAStreaming;
    }
    if (!do_blocks && R_max >= 2u && P_stride <= kP5WalkfirstMaxVis) {
        return P5HybridMode::kOptionBWalkfirst;
    }
    return P5HybridMode::kOptionBChunked;
}

inline uint32_t p5_v3_dbuf32_select_sk(uint32_t total_q, uint32_t B, uint32_t P_stride) noexcept {
    const uint32_t q_eff = (total_q > 0u) ? total_q : 1u;
    const uint32_t b_eff = (B > 0u) ? B : 1u;
    const uint32_t n_tiles = (P_stride > 0u) ? ((P_stride + 31u) / 32u) : 1u;
    const uint32_t sk_cap = (1024u / q_eff > 0u) ? (1024u / q_eff) : 1u;
    const uint32_t sk_want = (160u + b_eff - 1u) / b_eff;
    uint32_t sk = (sk_want < sk_cap) ? sk_want : sk_cap;
    if (sk > n_tiles) sk = n_tiles;
    if (sk < 1u) sk = 1u;
    if (sk > 160u) sk = 160u;
    return sk;
}

struct P5V3VerifyHqArgs {
    uint64_t q_gpu_addr;
    uint64_t keys_gpu_addr;
    uint64_t w_gpu_addr;
    uint64_t vis_per_q_addr;
    uint64_t seq_offsets_addr;
    uint64_t seq_lens_addr;
    uint64_t active_slots_addr;
    uint64_t state_pool_gpu_addr;
    uint64_t scores_u16_addr;
    uint64_t bmax_u16_addr;
    uint64_t split_hist_addr;
    uint64_t split_bhist_addr;
    uint64_t lo_hists_addr;
    uint64_t meta_addr;
    uint64_t lo_bhists_addr;
    uint64_t bmeta_addr;
    uint64_t out_idx_addr;
    uint64_t out_blocks_addr;
    uint64_t ovf_out_addr;        // optional [total_q] uint32 for walkfirst
    uint64_t ovf_any_addr;        // optional 4 B atomic flag for zero-sync indirect fallback
    uint64_t ovf_indirect_addr;   // optional [7] P5IndirectArgs (>= 84 B)
    uint64_t param_buf_gpu_addr;  // >= 256 B per R_CHUNK + 256 B merge/indirect
    void*    param_buf_cpu_ptr;
    uint32_t layer_idx;
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t R_max;
    uint32_t P_stride;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t override_sk;
    uint32_t scores_cap_rows;     // 0 -> auto (128 MiB / (P_stride*2))
    bool     use_walkfirst;       // true when !do_blocks && P_stride <= 16384
    bool     paged;
};

struct P5V3VerifyPostCandSoa4tgArgs {
    uint64_t q_gpu_addr;
    uint64_t keys_gpu_addr;
    uint64_t w_gpu_addr;
    uint64_t cblks_addr;
    uint64_t vis_per_q_addr;
    uint64_t seq_offsets_addr;
    uint64_t seq_lens_addr;
    uint64_t active_slots_addr;
    uint64_t state_pool_gpu_addr;
    uint64_t scores_u16_addr;
    uint64_t out_idx_addr;
    uint64_t param_buf_gpu_addr;
    void*    param_buf_cpu_ptr;
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t R_max;
    uint32_t n_blks;
    uint32_t n_blks_max;
    uint32_t max_pages;
    uint32_t P_max;
    uint32_t kv_src_idx;
    uint32_t n_tgs_per_q;         // default 4u
    bool     shared_blocks;
    bool     paged;
};

// UP3-P5 / UP3-P6 Parameter Structs & Flags
inline constexpr uint32_t kP5OvfGt        = 1u << 0;
inline constexpr uint32_t kP5OvfEq        = 1u << 1;
inline constexpr uint32_t kP5OvfBgt       = 1u << 2;
inline constexpr uint32_t kP5OvfBeq       = 1u << 3;
inline constexpr uint32_t kP5OvfUnderflow = 1u << 4;
inline constexpr uint32_t kP5OvfMaskAll   = 0x1Fu;

inline constexpr uint32_t kP5DsFlagEmitP5   = 1u << 0;
inline constexpr uint32_t kP5DsFlagEmitBlk  = 1u << 1;
inline constexpr uint32_t kP5DsFlagEmitDiag = 1u << 2;
inline constexpr uint32_t kP5DsFlagEmitOvf  = 1u << 3;
inline constexpr uint32_t kP5DsFlagOutSum   = 1u << 4;

struct alignas(16) DualShiftV3Params {
    uint32_t M;
    uint32_t P;
    uint32_t flags;
    uint32_t S_K;
    uint32_t n_tiles;
    uint32_t q_emax_min;
    uint32_t q_emax_max;
    uint32_t max_k_lo_cap;
};
static_assert(sizeof(DualShiftV3Params) == 32, "DualShiftV3Params must be 32 B");
static_assert(std::is_standard_layout_v<DualShiftV3Params>, "DualShiftV3Params standard layout");

struct alignas(16) LoGroupPatch {
    uint32_t row_or_key;
    uint32_t grp;
    int32_t  dg;
    uint32_t _pad;
    int8_t   vec_i8[32];
};
static_assert(sizeof(LoGroupPatch) == 48, "LoGroupPatch must be 48 B");
static_assert(std::is_standard_layout_v<LoGroupPatch>, "LoGroupPatch standard layout");

struct alignas(16) P5TopkCheckParams {
    uint32_t rows;
    uint32_t k_val;
    uint32_t max_valid_exclusive;
    uint32_t _pad;
};
static_assert(sizeof(P5TopkCheckParams) == 16, "P5TopkCheckParams must be 16 B");

struct alignas(16) P5TauPubParams {
    uint32_t n_items;
    uint32_t idx_shift;
    uint32_t slot_mask;
    uint32_t _pad;
};
static_assert(sizeof(P5TauPubParams) == 16, "P5TauPubParams must be 16 B");

struct alignas(16) P5SpecDiagCounters {
    uint32_t de_k_hist[16];
    uint32_t de_q_hist[16];
    uint32_t qlo_klo_patch_macs;
    uint32_t total_mac_groups;
    uint32_t pos_only_h_act[3];
    uint32_t bound1_bm32_pruned;
    uint32_t bound1_bm32_total;
    uint32_t _pad;
};
static_assert(sizeof(P5SpecDiagCounters) == 160, "P5SpecDiagCounters must be 160 B");

struct alignas(16) P5ShortCtxSelectParams {
    uint32_t S;
    uint32_t samp_len;
    uint32_t K_val;
    uint32_t _pad;
};
static_assert(sizeof(P5ShortCtxSelectParams) == 16, "P5ShortCtxSelectParams must be 16 B");

struct alignas(16) P5FillBlocksParams {
    int32_t  S;
    int32_t  P;
    int32_t  before;
    int32_t  ratio;
    int32_t  q_tile_off;
    uint32_t K_blk;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(P5FillBlocksParams) == 32, "P5FillBlocksParams must be 32 B");

// UP7-P10 Path A / Path B / Hierarchical Pass 3 / Wave-3 K-outer Prefix-Grouped
struct alignas(16) P5VerifyCsrPathAParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t ratio;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t force_latest;
    uint32_t kv_src_idx;
    uint32_t max_q_tiles_per_seq;
    uint32_t flags;
    uint32_t P_max;
    uint32_t _pad[6];
};
static_assert(sizeof(P5VerifyCsrPathAParams) == 64, "P5VerifyCsrPathAParams must be 64 B");

struct alignas(16) P5VerifyPathBStreamParams {
    uint32_t B;
    uint32_t total_q;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t bgt_cap;
    uint32_t n_tiles32;
    uint32_t n_blk_words;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t force_latest;
    uint32_t chunk_tiles;
    uint32_t seed;
    uint32_t flags;
    uint32_t P_max;
    uint32_t start_t32;
    uint32_t _pad[3];
};
static_assert(sizeof(P5VerifyPathBStreamParams) == 80, "P5VerifyPathBStreamParams must be 80 B");

struct alignas(16) P5HierPass3Params {
    uint32_t S;
    uint32_t S_K;
    uint32_t G_groups;
    uint32_t gt_cap;
    uint32_t K_val;
    uint32_t n_bmp_words;
    uint32_t force_latest;
    uint32_t is_block;
    uint32_t group_id;
    uint32_t _pad[3];
};
static_assert(sizeof(P5HierPass3Params) == 48, "P5HierPass3Params must be 48 B");

struct alignas(16) P5VerifyPrefixGroupedParams {
    uint32_t P_shared;
    uint32_t M_grp;
    uint32_t S_K_sh;
    uint32_t gt_cap;
    uint32_t bgt_cap;
    uint32_t n_tiles32;
    uint32_t n_blk_words;
    uint32_t max_batch;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t K_val;
    uint32_t K_blk;
    uint32_t leader_slot;
    uint32_t force_latest;
    uint32_t flags;
    uint32_t pathb_sk;
};
static_assert(sizeof(P5VerifyPrefixGroupedParams) == 64, "P5VerifyPrefixGroupedParams must be 64 B");

inline bool p5_verify_path_a_fits(const uint32_t* r_per_seq,
                                  const uint32_t* p_per_seq,
                                  uint32_t B) noexcept {
    if (B == 0u || r_per_seq == nullptr || p_per_seq == nullptr) return false;
    uint64_t total_bytes = 0ULL;
    for (uint32_t b = 0u; b < B; ++b) {
        total_bytes += uint64_t(r_per_seq[b]) * uint64_t(p_per_seq[b]) * sizeof(uint16_t);
        if (total_bytes > kP5VerifyScoresMaxBytes) return false;
    }
    return true;
}

inline void p5_verify_convex_allocate_sk(const uint32_t* vis_per_seq,
                                         const uint32_t* r_per_seq,
                                         uint32_t B,
                                         uint32_t total_tgs,
                                         uint32_t* out_sk,
                                         uint32_t min_vis_per_split = 5120u) noexcept {
    if (B == 0u || out_sk == nullptr || vis_per_seq == nullptr || r_per_seq == nullptr) return;
    uint32_t used = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        out_sk[b] = 1u;
        const uint32_t qt = (r_per_seq[b] + 15u) >> 4;
        used += (qt > 0u) ? qt : 1u;
    }
    while (used < total_tgs) {
        int32_t best_b = -1;
        double best_gain = 0.0;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t sk = out_sk[b];
            const uint32_t vis = vis_per_seq[b];
            const uint32_t qt = (r_per_seq[b] + 15u) >> 4;
            const uint32_t q_eff = (qt > 0u) ? qt : 1u;
            if (used + q_eff > total_tgs) continue;
            if (vis < (sk + 1u) * min_vis_per_split) continue;
            const double r_eff = double(r_per_seq[b] > 0u ? r_per_seq[b] : 1u);
            const double gain = double(vis) / (r_eff * double(sk) * double(sk + 1u));
            if (gain > best_gain) {
                best_gain = gain;
                best_b = int32_t(b);
            }
        }
        if (best_b < 0) break;
        const uint32_t qt = (r_per_seq[best_b] + 15u) >> 4;
        out_sk[best_b] += 1u;
        used += (qt > 0u) ? qt : 1u;
    }
}

inline constexpr uint32_t p5_verify_select_chunk_tiles(uint32_t S_K) noexcept {
    return (S_K > 64u) ? 1u : 4u;
}

inline bool p5_verify_prefix_group_eligible(uint32_t p_shared,
                                            uint64_t owner_tenant_mask,
                                            const int32_t* vis_per_q,
                                            uint32_t m_grp,
                                            const int32_t* leader_phys_pages,
                                            const int32_t* member_phys_pages,
                                            uint32_t n_shared_pages) noexcept {
    if (p_shared == 0u || (p_shared & 127u) != 0u || m_grp == 0u) return false;
    if (owner_tenant_mask == 0ULL || (owner_tenant_mask & (owner_tenant_mask - 1ULL)) != 0ULL) {
        return false;
    }
    if (vis_per_q == nullptr || leader_phys_pages == nullptr || member_phys_pages == nullptr) {
        return false;
    }
    const uint32_t need_pages = p_shared >> 7;
    if (n_shared_pages < need_pages) return false;
    for (uint32_t q = 0u; q < m_grp; ++q) {
        if (vis_per_q[q] < int32_t(p_shared)) return false;
    }
    for (uint32_t p = 0u; p < need_pages; ++p) {
        if (leader_phys_pages[p] < 0 || leader_phys_pages[p] != member_phys_pages[p]) {
            return false;
        }
    }
    return true;
}

struct P5VerifyCsrPathAArgs {
    uint64_t q_gpu_addr;
    uint64_t keys_gpu_addr;
    uint64_t w_gpu_addr;
    uint64_t vis_per_q_addr;
    uint64_t seq_offsets_addr;
    uint64_t seq_lens_addr;
    uint64_t active_slots_addr;
    uint64_t score_row_base_addr;
    uint64_t bmax_row_base_addr;
    uint64_t seq_p_stride_addr;
    uint64_t seq_sk_addr;
    uint64_t q_row_base_addr;
    uint64_t q_row_stride_addr;
    uint64_t q_brow_base_addr;
    uint64_t q_brow_stride_addr;
    uint64_t state_pool_gpu_addr;
    uint64_t scores_u16_addr;
    uint64_t bmax_u16_addr;
    uint64_t hist_tot_addr;
    uint64_t bhist_tot_addr;
    uint64_t lo_hists_addr;
    uint64_t meta_addr;
    uint64_t lo_bhists_addr;
    uint64_t bmeta_addr;
    uint64_t out_idx_addr;
    uint64_t out_blocks_addr;
    uint64_t param_buf_gpu_addr;
    void*    param_buf_cpu_ptr;
    uint32_t layer_idx;
    uint32_t B;
    uint32_t total_q;
    uint32_t max_q_tiles_per_seq;
    uint32_t max_sk;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t P_max;
    uint64_t scores_total_bytes;
    bool     paged;
};

struct P5VerifyPathBStreamArgs {
    uint64_t q_gpu_addr;
    uint64_t keys_gpu_addr;
    uint64_t w_gpu_addr;
    uint64_t vis_per_q_addr;
    uint64_t tau_u16_addr;
    uint64_t tau_blk_u16_addr;
    uint64_t seq_offsets_addr;
    uint64_t seq_lens_addr;
    uint64_t active_slots_addr;
    uint64_t gt_k_addr;
    uint64_t gt_i_addr;
    uint64_t gt_cnt_addr;
    uint64_t eq_bmp_addr;
    uint64_t bgt_k_addr;
    uint64_t bgt_i_addr;
    uint64_t bgt_cnt_addr;
    uint64_t beq_bmp_addr;
    uint64_t ovf_flag_addr;
    uint64_t grp_k_addr;
    uint64_t grp_i_addr;
    uint64_t grp_cnt_addr;
    uint64_t bgrp_k_addr;
    uint64_t bgrp_i_addr;
    uint64_t bgrp_cnt_addr;
    uint64_t out_idx_addr;
    uint64_t out_blocks_addr;
    uint64_t state_pool_gpu_addr;
    uint64_t param_buf_gpu_addr;
    void*    param_buf_cpu_ptr;
    uint32_t layer_idx;
    uint32_t B;
    uint32_t total_q;
    uint32_t S_K;
    uint32_t gt_cap;
    uint32_t bgt_cap;
    uint32_t n_tiles32;
    uint32_t n_blk_words;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t seed;
    uint32_t P_max;
    uint32_t start_t32;
    bool     paged;
};

struct P5VerifyPrefixGroupedArgs {
    uint64_t q_grp_addr;
    uint64_t k_shared_addr;
    uint64_t w_grp_addr;
    uint64_t vis_per_q_addr;
    uint64_t tau_u16_addr;
    uint64_t tau_blk_addr;
    uint64_t gt_k_addr;
    uint64_t gt_i_addr;
    uint64_t gt_cnt_addr;
    uint64_t eq_bmp_addr;
    uint64_t bgt_k_addr;
    uint64_t bgt_i_addr;
    uint64_t bgt_cnt_addr;
    uint64_t beq_bmp_addr;
    uint64_t ovf_flag_addr;
    uint64_t state_pool_gpu_addr;
    uint64_t param_buf_gpu_addr;
    void*    param_buf_cpu_ptr;
    uint32_t layer_idx;
    uint32_t P_shared;
    uint32_t M_grp;
    uint32_t S_K_sh;
    uint32_t gt_cap;
    uint32_t bgt_cap;
    uint32_t n_tiles32;
    uint32_t n_blk_words;
    uint32_t max_batch;
    uint32_t ratio;
    uint32_t kv_src_idx;
    uint32_t leader_slot;
    uint64_t owner_tenant_mask;
    uint32_t pathb_sk;
    bool     paged;
};

#ifdef __OBJC__
class Metal41P5IndexerDispatcher {
public:
    Metal41P5IndexerDispatcher() = default;
    ~Metal41P5IndexerDispatcher() = default;

    // Compiles p5_indexer_w0p1v2.metal with MTLLanguageVersion4_1 + MTLMathModeSafe
    // via MTL4Compiler (resolving recursive local #include directives including v41_metal41_abi.h).
    bool initialize(id<MTLDevice> device,
                    const std::string& shader_path,
                    std::string* err_out = nullptr);

    bool is_initialized() const noexcept { return initialized_; }
    uint32_t compiled_pso_count() const noexcept { return pso_count_; }

    // Encodes Prefill Source Layer (L2, L8, L14, L20) onto an active MTL4ComputeCommandEncoder
    // with automatic bounded-scratch query-tile chunking (<= 0.77 GiB << 0.947 GiB v3 §5.2!).
    // Returns exact number of GPU dispatches encoded across all chunks (4u or 6u per chunk).
    uint32_t encode_prefill_source(id<MTL4ComputeCommandEncoder> enc,
                                   id<MTL4ArgumentTable> arg_table,
                                   const P5PrefillSourceArgs& args) const;

    // Encodes Prefill/Decode Post-Candidate Layer (L24, L28, L32, L36) directly from [S, 2048] block_idx
    void encode_post_candidate(id<MTL4ComputeCommandEncoder> enc,
                               id<MTL4ArgumentTable> arg_table,
                               const P5PostCandArgs& args) const;

    // Encodes Decode Layer (B=1..256, ctx=0..1M+), including native Shared-KV BQ=32 / BQ=64 dispatch!
    void encode_decode(id<MTL4ComputeCommandEncoder> enc,
                       id<MTL4ArgumentTable> arg_table,
                       const P5DecodeArgs& args,
                       uint32_t* dispatches_out = nullptr) const;

    // Encodes Option 3B Verify Source Layer (L2/L8/L14/L20) via p5_verify_indexer_bq16 (B < 8)
    // OR NP-2 Prof-K Streaming Verify with 2x<=256 L20 wave-chunking + zero-CPU-sync GPU-indirect
    // ovf_flag fallback (B >= 8 per v25 live-silicon gate!).
    // Emits topk_sc_u16[M, 512] & blocks_sc_u16[M, 2048] when non-null.
    bool encode_verify_indexer_bq16(id<MTL4ComputeCommandEncoder> enc,
                                    id<MTL4ArgumentTable> arg_table,
                                    const P5VerifyIndexerArgs& args,
                                    std::string* err_out = nullptr,
                                    uint32_t* dispatches_out = nullptr) const;

    // NP-2 Prof-K Streaming Verify Source Layer (B >= 8) with zero-CPU-sync GPU-indirect fallback
    bool encode_verify_source_streaming(id<MTL4ComputeCommandEncoder> enc,
                                        id<MTL4ArgumentTable> arg_table,
                                        const P5VerifyIndexerArgs& args,
                                        std::string* err_out = nullptr,
                                        uint32_t* dispatches_out = nullptr) const;

    // NP-2 verification helper: identical to encode_verify_source_streaming with optional forced gt_cap
    // to exercise live GPU-indirect p5_write_ovf_indirect_args fallback when force_gt_cap > 0.
    bool encode_verify_source_streaming_with_gt_cap(id<MTL4ComputeCommandEncoder> enc,
                                                    id<MTL4ArgumentTable> arg_table,
                                                    const P5VerifyIndexerArgs& args,
                                                    uint32_t force_gt_cap,
                                                    std::string* err_out = nullptr,
                                                    uint32_t* dispatches_out = nullptr) const;

    // Encodes Option 3B / NP-2 Verify Post-Candidate Layer (L24/L28/L32/L36):
    // Routes to qmask-clustered head-tiled matmul2d<16,32,32> (+ 16x16x32 fallback if >400 masks)
    // + order-invariant blk_id-keyed rt2_p5_index_select_rows_bf16_512_blkid_det everywhere!
    bool encode_verify_postcand_nax(id<MTL4ComputeCommandEncoder> enc,
                                    id<MTL4ArgumentTable> arg_table,
                                    const P5VerifyPostCandArgs& args,
                                    std::string* err_out = nullptr,
                                    uint32_t* dispatches_out = nullptr) const;

    bool encode_verify_postcand_qmask_clustered(id<MTL4ComputeCommandEncoder> enc,
                                                id<MTL4ArgumentTable> arg_table,
                                                const P5VerifyPostCandArgs& args,
                                                std::string* err_out = nullptr,
                                                uint32_t* dispatches_out = nullptr) const;

    // Track B TB-2 Opt-In --opt-in-idx-turbo2 (SoA-128, all 8 slabs lo[4]+hi[4], Lyapunov gated!)
    bool encode_turbo2_source(id<MTL4ComputeCommandEncoder> enc,
                              id<MTL4ArgumentTable> arg_table,
                              uint64_t turbo_args_gpu_addr,
                              void* turbo_args_cpu_ptr,
                              uint64_t merge_param_gpu_addr,
                              void* merge_param_cpu_ptr,
                              uint64_t vis_per_req_addr,
                              uint64_t scores_u16_addr,
                              uint64_t bmax_u16_addr,
                              uint64_t split_hist_addr,
                              uint64_t split_bhist_addr,
                              uint64_t lo_hists_addr,
                              uint64_t meta_addr,
                              uint64_t lo_bhists_addr,
                              uint64_t bmeta_addr,
                              uint64_t out_idx_addr,
                              uint64_t out_blocks_addr,
                              uint32_t B,
                              uint32_t P,
                              uint32_t P_stride,
                              bool do_blocks,
                              std::string* err_out = nullptr) const;

    bool encode_turbo2_post_candidate(id<MTL4ComputeCommandEncoder> enc,
                                      id<MTL4ArgumentTable> arg_table,
                                      uint64_t turbo_args_gpu_addr,
                                      uint64_t select_param_gpu_addr,
                                      void* select_param_cpu_ptr,
                                      uint64_t scores_u16_addr,
                                      uint64_t block_idx_addr,
                                      uint64_t out_idx_addr,
                                      uint32_t B,
                                      uint32_t n_blks,
                                      std::string* err_out = nullptr) const;

    // UP6-P8: Encodes BW1 KV-Tile-Outer Verify shared-prefix scan (1.000x DRAM read, +0 B Set 24!)
    bool encode_bw1_shared_prefix(id<MTL4ComputeCommandEncoder> enc,
                                  id<MTL4ArgumentTable> arg_table,
                                  const P5Bw1SharedArgs& args,
                                  std::string* err_out = nullptr) const;

    // UP6-P8: Encodes associative deterministic disjoint top-K pair merge (A < P_shared <= B)
    bool encode_merge_topk_pair(id<MTL4ComputeCommandEncoder> enc,
                                id<MTL4ArgumentTable> arg_table,
                                const P5MergePairArgs& args,
                                std::string* err_out = nullptr) const;

    // UP2-P8 v3 Crown-Jewel Verify Dispatchers
    bool encode_verify_indexer_dbuf32(id<MTL4ComputeCommandEncoder> enc,
                                      id<MTL4ArgumentTable> arg_table,
                                      const P5V3VerifyHqArgs& args,
                                      std::string* err_out = nullptr) const;

    bool encode_verify_postcand_soa_4tg(id<MTL4ComputeCommandEncoder> enc,
                                        id<MTL4ArgumentTable> arg_table,
                                        const P5V3VerifyPostCandSoa4tgArgs& args,
                                        std::string* err_out = nullptr) const;

    // UP3-P5b / P6 Dispatchers
    void encode_validate_topk_asc(id<MTL4ComputeCommandEncoder> enc,
                                  id<MTL4ArgumentTable> arg_table,
                                  uint64_t topk_addr,
                                  uint64_t prm_gpu_addr,
                                  uint64_t err_cnt_addr,
                                  uint32_t rows) const;

    void encode_dual_shift_v3_exact(id<MTL4ComputeCommandEncoder> enc,
                                    id<MTL4ArgumentTable> arg_table,
                                    uint64_t q_i8_t_addr,
                                    uint64_t q_ok_t_addr,
                                    uint64_t k_raw_addr,
                                    uint64_t w_eff_t_addr,
                                    uint64_t q_lo_off_addr,
                                    uint64_t q_lo_cnt_addr,
                                    uint64_t q_lo_buf_addr,
                                    uint64_t fb_tiles_addr,
                                    uint64_t out_sum_addr,
                                    uint64_t prm_gpu_addr,
                                    const DualShiftV3Params& prm,
                                    uint64_t tau_in_addr = 0ULL,
                                    uint64_t tau_blk_in_addr = 0ULL,
                                    uint64_t gt_ring_k_addr = 0ULL,
                                    uint64_t gt_ring_i_addr = 0ULL,
                                    uint64_t eq_ring_i_addr = 0ULL,
                                    uint64_t gt_cnt_addr = 0ULL,
                                    uint64_t eq_cnt_addr = 0ULL,
                                    uint64_t ovf_flag_addr = 0ULL,
                                    uint64_t bgt_ring_k_addr = 0ULL,
                                    uint64_t bgt_ring_i_addr = 0ULL,
                                    uint64_t beq_ring_i_addr = 0ULL,
                                    uint64_t bgt_cnt_addr = 0ULL,
                                    uint64_t beq_cnt_addr = 0ULL,
                                    uint64_t blk_max_scratch_addr = 0ULL,
                                    uint64_t p5_prm_gpu_addr = 0ULL,
                                    uint64_t diag_out_addr = 0ULL) const;

    // UP7-P10 Path A / Path B / Hierarchical Pass 3 / Prefix-Grouped Dispatchers
    void encode_zero_u32(id<MTL4ComputeCommandEncoder> enc,
                         id<MTL4ArgumentTable> arg_table,
                         uint64_t dst_gpu_addr,
                         uint64_t count_param_gpu_addr,
                         uint32_t count_u32) const;

    bool encode_verify_indexer_csr_path_a(id<MTL4ComputeCommandEncoder> enc,
                                          id<MTL4ArgumentTable> arg_table,
                                          const P5VerifyCsrPathAArgs& args,
                                          std::string* err_out = nullptr) const;

    bool encode_verify_pathb_sample_tau(id<MTL4ComputeCommandEncoder> enc,
                                        id<MTL4ArgumentTable> arg_table,
                                        const P5VerifyPathBStreamArgs& args,
                                        std::string* err_out = nullptr) const;

    bool encode_verify_pathb_stream_bmp(id<MTL4ComputeCommandEncoder> enc,
                                        id<MTL4ArgumentTable> arg_table,
                                        const P5VerifyPathBStreamArgs& args,
                                        std::string* err_out = nullptr) const;

    bool encode_verify_prefix_grouped_kouter(id<MTL4ComputeCommandEncoder> enc,
                                             id<MTL4ArgumentTable> arg_table,
                                             const P5VerifyPrefixGroupedArgs& args,
                                             std::string* err_out = nullptr) const;

    // Verification & restored PSO accessors
    id<MTLComputePipelineState> pso_verify_bf16_ordered_exact() const noexcept {
        return pso_verify_key_;
    }
    id<MTLComputePipelineState> pso_prefill_pass3_merge() const noexcept {
        return pso_p3_merge_;
    }
    id<MTLComputePipelineState> pso_v3_walkfirst() const noexcept {
        return pso_v3_walkfirst_;
    }
    id<MTLComputePipelineState> pso_write_ovf_indirect() const noexcept {
        return pso_ovf_indirect_;
    }
    id<MTLComputePipelineState> pso_short_ctx_select_sort_512() const noexcept {
        return pso_short_ctx_select_sort_512_;
    }
    id<MTLComputePipelineState> pso_fill_identity_blocks() const noexcept {
        return pso_fill_id_blks_;
    }
    id<MTLComputePipelineState> pso_tau_tile_pub_u32() const noexcept {
        return pso_tau_tile_pub_u32_;
    }
    id<MTLComputePipelineState> pso_validate_topk_asc() const noexcept {
        return pso_topk_check_;
    }
    id<MTLComputePipelineState> pso_dual_shift_v3_exact() const noexcept {
        return pso_dual_shift_v3_;
    }
    id<MTLComputePipelineState> pso_spec_diag_sample() const noexcept {
        return pso_spec_diag_;
    }
    P5KernelMode kernel_mode() const noexcept { return kernel_mode_; }
    void set_kernel_mode(P5KernelMode m) noexcept { kernel_mode_ = m; }
    bool fp4_pad128() const noexcept { return fp4_pad128_; }
    void set_fp4_pad128(bool pad128) noexcept { fp4_pad128_ = pad128; }
    id<MTLLibrary> library() const noexcept {
        return library_;
    }

private:
    bool initialized_ = false;
    uint32_t pso_count_ = 0;

    id<MTLDevice> device_ = nil;
    id<MTLLibrary> library_ = nil;

    // Prefill Source PSOs indexed by [do_blocks][paged][has_multiseq] (kHasVisArr = false -> zero VGPR overhead!)
    id<MTLComputePipelineState> pso_p1_sample_[2][2][2] = {};
    id<MTLComputePipelineState> pso_p1_tau_ = nil;
    id<MTLComputePipelineState> pso_p2_stream_[2][2][2] = {};
    // Shared-KV BQ=64 with per-request vis_per_req_opt[s] (kHasVisArr = true) indexed by [do_blocks][paged]
    id<MTLComputePipelineState> pso_p2_stream_vis_[2][2] = {};
    id<MTLComputePipelineState> pso_p3_merge_ = nil;

    // Shared-KV BQ=32 PSOs (B=16..32, 100% active SGs) indexed by [do_blocks][paged]
    id<MTLComputePipelineState> pso_sh_p1_bq32_[2][2] = {};
    id<MTLComputePipelineState> pso_sh_p2_bq32_[2][2] = {};

    // Post-Candidate PSOs indexed by [paged][has_multiseq]
    id<MTLComputePipelineState> pso_postcand_score_[2][2] = {};
    id<MTLComputePipelineState> pso_select_512_ = nil;

    // Decode PSOs indexed by [k32][do_blocks][paged]
    id<MTLComputePipelineState> pso_dec_nax_[2][2][2] = {};
    id<MTLComputePipelineState> pso_dec_m1_ = nil;
    id<MTLComputePipelineState> pso_dec_m2_ = nil;
    id<MTLComputePipelineState> pso_dec_m2_sc_ = nil;
    id<MTLComputePipelineState> pso_sort_chron_ = nil;
    id<MTLComputePipelineState> pso_sort_chron_sc_ = nil;

    // Option 3B Verify Indexer PSOs: [do_blocks][paged] & [paged]
    id<MTLComputePipelineState> pso_verify_bq16_[2][2] = {};
    id<MTLComputePipelineState> pso_verify_postcand_[2] = {};
    // Track B TB-2 Opt-In --opt-in-idx-turbo2 PSOs (default OFF)
    id<MTLComputePipelineState> pso_turbo2_score_    = nil;
    id<MTLComputePipelineState> pso_turbo2_hist_     = nil;
    id<MTLComputePipelineState> pso_turbo2_postcand_ = nil;

    // NP-2 Streaming Verify (Prof-K) + Zero-Sync Indirect + qmask-Clustered Post-Cand PSOs
    id<MTLComputePipelineState> pso_vstream_p1_sample_[2][2] = {}; // [do_blocks][paged] (kFuseHist=true)
    id<MTLComputePipelineState> pso_vstream_p1_tau_ = nil;         // kFuseHist=true
    id<MTLComputePipelineState> pso_vstream_p2_[2][2] = {};        // [do_blocks][paged]
    id<MTLComputePipelineState> pso_vstream_p3_keys_ = nil;
    id<MTLComputePipelineState> pso_vstream_p3_blocks_ = nil;
    id<MTLComputePipelineState> pso_ovf_indirect_ = nil;
    id<MTLComputePipelineState> pso_vstream_fb_score_[2][2] = {};  // [do_blocks][paged] (kFuseHist=true)
    id<MTLComputePipelineState> pso_qmask_build_ = nil;
    id<MTLComputePipelineState> pso_qmask_n32_[2] = {};            // [paged]
    id<MTLComputePipelineState> pso_qmask_4blk_n16_[2] = {};       // [paged]
    id<MTLComputePipelineState> pso_select_512_blkid_det_ = nil;

    // UP6-P8 Split-Prefix Shared-KV BW1 & Merge Pair PSOs
    id<MTLComputePipelineState> pso_p3_merge_scores_ = nil;
    id<MTLComputePipelineState> pso_write_ovf_ind_ = nil;
    id<MTLComputePipelineState> pso_bw1_p1_[2] = {};
    id<MTLComputePipelineState> pso_bw1_p2_[2] = {};
    id<MTLComputePipelineState> pso_bw1_p3_ = nil;
    id<MTLComputePipelineState> pso_bw1_zero_ = nil;
    id<MTLComputePipelineState> pso_bw1_write_ovf_ = nil;
    id<MTLComputePipelineState> pso_bw1_eq_fb_ = nil;
    id<MTLComputePipelineState> pso_bw1_gt_fb_ = nil;
    id<MTLComputePipelineState> pso_merge_pair_ = nil;

    // Verification PSO
    id<MTLComputePipelineState> pso_verify_key_ = nil;

    // DEV-01D Restored PSOs (UP1-P08, UP2-P8, UP3-P1/P5/P6, UP7-P10)
    P5KernelMode kernel_mode_ = P5KernelMode::kBf16;
    bool fp4_pad128_ = false;
    id<MTLComputePipelineState> pso_p2_ki8_[2][2][2] = {};
    id<MTLComputePipelineState> pso_p2_fp4_tgmem_[2][2][2][2] = {};
    id<MTLComputePipelineState> pso_v3_verify_dbuf32_[2][2] = {};
    id<MTLComputePipelineState> pso_v3_verify_postcand_soa_4tg_[2] = {};
    id<MTLComputePipelineState> pso_v3_walkfirst_ = nil;
    id<MTLComputePipelineState> pso_short_ctx_select_sort_512_ = nil;
    id<MTLComputePipelineState> pso_fill_id_blks_ = nil;
    id<MTLComputePipelineState> pso_tau_tile_pub_u32_ = nil;
    id<MTLComputePipelineState> pso_topk_check_ = nil;
    id<MTLComputePipelineState> pso_dual_shift_v3_ = nil;
    id<MTLComputePipelineState> pso_spec_diag_ = nil;
    id<MTLComputePipelineState> pso_verify_csr_path_a_[2][2] = {};
    id<MTLComputePipelineState> pso_dec_m1_csr_ = nil;
    id<MTLComputePipelineState> pso_dec_m2_csr_ = nil;
    id<MTLComputePipelineState> pso_verify_pathb_sample_tau_[2][2] = {};
    id<MTLComputePipelineState> pso_verify_pathb_bmp_[2][2] = {};
    id<MTLComputePipelineState> pso_pass3_hier_3a_ = nil;
    id<MTLComputePipelineState> pso_pass3_hier_3b_ = nil;
    id<MTLComputePipelineState> pso_verify_prefix_kouter_[2][2] = {};
    id<MTLComputePipelineState> pso_zero_u32_ = nil;
};
#endif // __OBJC__

} // namespace omlx::v41::p5

// ============================================================================
// C ABI Exports for Direct Native .metal Execution & Verification
// ============================================================================
extern "C" {

// Compiles p5_indexer_w0p1v2.metal live under MTLLanguageVersion4_1 + MTLMathModeSafe
// via MTL4Compiler, returning PSO count (43) or -1 on error.
int32_t v41_p5_compile_verify(const char* shader_path, char* err_buf, size_t err_buf_len);

// Runs p5_verify_bf16_ordered_exact on live M5 Ultra Metal 4.1 hardware.
int32_t v41_p5_gpu_bf16_ordered_exact(const char* shader_path,
                                      const uint16_t* raw_u16,
                                      uint16_t* out_u16,
                                      uint32_t count,
                                      char* err_buf,
                                      size_t err_buf_len);

// Runs end-to-end paged BatchedV41StatePool layer-major page_table[4][256][16384]
// Metal 4.1 decode indexer verification (B=1..256, kv_src_idx=0..3) directly on MTL4CommandQueue.
int32_t v41_p5_gpu_verify_paged_decode(const char* shader_path,
                                       const uint16_t* q_bf16,
                                       const uint8_t* linear_keys,
                                       const float* w_f32,
                                       const int32_t* vis_per_req,
                                       int32_t B,
                                       int32_t P,
                                       int32_t kv_src_idx,
                                       int32_t layer_idx,
                                       int32_t* out_idx,
                                       int32_t* out_blocks,
                                       double* elapsed_ms_out,
                                       char* err_buf,
                                       size_t err_buf_len);

// Runs end-to-end Metal 4.1 post-candidate direct [S, n_blks] block_idx (544 B bursts)
// + _index_select_rows_bf16_512 directly on MTL4CommandQueue (paged or linear).
int32_t v41_p5_gpu_verify_postcand(const char* shader_path,
                                   const uint16_t* q_bf16,
                                   const uint8_t* linear_keys,
                                   const float* w_f32,
                                   const int32_t* block_idx,
                                   const int32_t* starts,
                                   int32_t S,
                                   int32_t P,
                                   int32_t n_blks,
                                   int32_t ratio,
                                   int32_t paged,
                                   int32_t* out_idx,
                                   double* elapsed_ms_out,
                                   char* err_buf,
                                   size_t err_buf_len);

// DEV-03 & DEV-10: Runs native p5_indexer_w0p1v2.metal prefill source directly on MTL4CommandQueue
// with bounded <= 0.77 GiB chunked scratch (for M=4096 @ 1M benchmarks & parity!).
int32_t v41_p5_gpu_verify_prefill_source(const char* shader_path,
                                         const uint16_t* q_bf16,
                                         const uint8_t* linear_keys,
                                         const float* w_f32,
                                         int32_t S,
                                         int32_t P,
                                         int32_t before,
                                         int32_t ratio,
                                         int32_t layer_idx,
                                         int32_t warmup_iters,
                                         int32_t bench_iters,
                                         int32_t* out_idx,
                                         int32_t* out_blocks,
                                         uint32_t* ovf_out,
                                         uint64_t* scratch_bytes_out,
                                         double* median_ms_out,
                                         char* err_buf,
                                         size_t err_buf_len);

// DEV-03: Runs native p5_indexer_w0p1v2.metal with kHasMultiSeq=true + kPaged=true across
// N heterogeneous sequences spanning unaligned 64-token tile boundaries inside BatchedV41StatePool!
int32_t v41_p5_gpu_verify_multiseq_prefill(const char* shader_path,
                                           const uint16_t* q_bf16,
                                           const uint8_t* per_seq_keys, // [num_seqs, max_P_seq, 68]
                                           const float* w_f32,
                                           const int32_t* seq_lens,
                                           const int32_t* seq_start_pos,
                                           const uint16_t* slot_ids,
                                           int32_t num_seqs,
                                           int32_t max_P_seq,
                                           int32_t ratio,
                                           int32_t layer_idx,
                                           int32_t* out_idx,
                                           int32_t* out_blocks,
                                           uint32_t* ovf_out,
                                           uint64_t* scratch_bytes_out,
                                           char* err_buf,
                                           size_t err_buf_len);

// DEV-10: Executes a REAL 8-LAYER (L2, L8, L14, L20, L24, L28, L32, L36) B=1 @ 1M decode
// directly on native p5_indexer_w0p1v2.metal inside ONE MTL4CommandBuffer (ZERO formula projection!).
int32_t v41_p5_gpu_bench_decode_8l_1m(const char* shader_path,
                                      const uint16_t* q_8l_bf16,     // [8, 32, 128]
                                      const uint8_t* keys_r2_3l,     // [3, 524288, 68] (L2, L8, L14)
                                      const uint8_t* keys_l20,       // [1048576, 68]   (L20..L36)
                                      const float* w_8l_f32,         // [8, 32]
                                      int32_t warmup_iters,
                                      int32_t bench_iters,
                                      int32_t* out_idx_8l,           // [8, 512]
                                      int32_t* out_blocks_l20,       // [2048]
                                      double* median_8l_ms_out,
                                      double* min_8l_ms_out,
                                      char* err_buf,
                                      size_t err_buf_len);

// DEV-12: Executes a REAL 8-LAYER (L2, L8, L14 ratio=2 + L20+2048blks ratio=1 + L24, L28, L32, L36)
// M=4096 @ 1M prefill directly on native p5_indexer_w0p1v2.metal inside ONE MTL4CommandBuffer (ZERO formula extrapolation!).
int32_t v41_p5_gpu_bench_prefill_8l_4k_1m(const char* shader_path,
                                          const uint16_t* q_src_bf16,      // [4096, 32, 128] (reused per layer or distinct)
                                          const uint8_t* keys_r2_3l,       // [3, 524288, 68] (L2, L8, L14)
                                          const uint8_t* keys_l20,         // [1048576, 68]   (L20..L36)
                                          const float* w_src_f32,          // [4096, 32]
                                          int32_t S,
                                          int32_t P_r2,
                                          int32_t P_l20,
                                          int32_t before_r2,
                                          int32_t before_l20,
                                          int32_t warmup_iters,
                                          int32_t bench_iters,
                                          int32_t* out_idx_8l,             // [8, S, 512]
                                          int32_t* out_blocks_l20,         // [S, 2048]
                                          uint32_t* ovf_out,
                                          uint64_t* scratch_bytes_out,
                                          double* median_8l_ms_out,
                                          double* min_8l_ms_out,
                                          char* err_buf,
                                          size_t err_buf_len);

// DEV-04, DEV-09 & DEV-14: Runs native Shared-KV BQ=32 (B=16..32) / BQ=64 (B=33..256) directly on MTL4CommandQueue
// with optional per-request causal vis_per_req[B] and sticky ovf_out!
int32_t v41_p5_gpu_verify_shared_kv_decode(const char* shader_path,
                                           const uint16_t* q_bf16,
                                           const uint8_t* shared_keys,
                                           const float* w_f32,
                                           const int32_t* vis_per_req, // optional [B] (NULL -> all P visible)
                                           int32_t B,
                                           int32_t P,
                                           int32_t layer_idx,
                                           int32_t warmup_iters,
                                           int32_t bench_iters,
                                           int32_t* out_idx,
                                           int32_t* out_blocks,
                                           uint32_t* ovf_out,
                                           double* median_ms_out,
                                           double* min_ms_out,
                                           char* err_buf,
                                           size_t err_buf_len);

// DEV-12: Direct native Metal 4.1 verification of p5_decode_coalesced_nax_k16 (Indep-KV, B >= 16, shared_kv=false)!
int32_t v41_p5_gpu_verify_indep_kv_decode(const char* shader_path,
                                          const uint16_t* q_bf16,
                                          const uint8_t* indep_keys,  // [B, P, 68] distinct per-request keys
                                          const float* w_f32,
                                          const int32_t* vis_per_req, // [B]
                                          int32_t B,
                                          int32_t P,
                                          int32_t layer_idx,
                                          int32_t* out_idx,
                                          int32_t* out_blocks,
                                          double* elapsed_ms_out,
                                          char* err_buf,
                                          size_t err_buf_len);

// DEV-17 #5 & DEV-12: Directly verifies deterministic tie-breaking in p5_prefill_pass3_merge when >2,048 ties exist
// including indices >= 2^21 (3-pass full 32-bit radix)!
int32_t v41_p5_gpu_verify_tie_overflow(const char* shader_path,
                                       int32_t n_ties_total,
                                       int32_t K_val,
                                       int32_t* out_idx,
                                       char* err_buf,
                                       size_t err_buf_len);

// NP-2: Live Metal 4.1 verification of Prof-K Streaming Verify (B>=8) & prod_p5 score-emit (B<8)
// with q_base_off wave-chunking, topk_sc_u16/blocks_sc_u16 output, optional forced overflow test
// (force_gt_cap > 0 triggers GPU-indirect p5_write_ovf_indirect_args fallback with ZERO CPU sync!).
int32_t v41_p5_gpu_verify_np2_source(const char* shader_path,
                                     const uint16_t* q_bf16,
                                     const uint8_t* per_seq_keys, // [B, P_max, 68]
                                     const float* w_f32,
                                     const int32_t* vis_per_q,    // [B * R]
                                     int32_t B,
                                     int32_t R,
                                     int32_t P_max,
                                     int32_t ratio,
                                     int32_t layer_idx,
                                     int32_t use_streaming_profk, // 1=Prof-K streaming, 0=prod_p5 bq16
                                     int32_t force_gt_cap,        // 0=auto, >0 forces overflow test
                                     int32_t q_base_pad,          // >0 prepends dummy queries to test q_base_off != 0
                                     int32_t warmup_iters,
                                     int32_t bench_iters,
                                     int32_t* out_idx,            // [B*R, 512]
                                     uint16_t* out_topk_sc,       // [B*R, 512]
                                     int32_t* out_blocks,         // [B*R, 2048] (L20)
                                     uint16_t* out_blocks_sc,     // [B*R, 2048] (L20)
                                     uint32_t* ovf_out,
                                     double* median_ms_out,
                                     char* err_buf,
                                     size_t err_buf_len);

// NP-2: Live Metal 4.1 verification of qmask-clustered post-cand (16x32x32 + 16x16x32 4blk_skip)
// + order-invariant blk_id-keyed select_512 + topk_sc_u16 emission!
int32_t v41_p5_gpu_verify_np2_postcand(const char* shader_path,
                                       const uint16_t* q_bf16,
                                       const uint8_t* per_seq_keys, // [B, P_max, 68]
                                       const float* w_f32,
                                       const int32_t* block_idx,    // [B*R, n_blks]
                                       const int32_t* vis_per_q,    // [B*R]
                                       int32_t B,
                                       int32_t R,
                                       int32_t P_max,
                                       int32_t n_blks,
                                       int32_t use_qmask,           // 1=qmask-clustered, 0=legacy nax+blkid_det
                                       int32_t warmup_iters,
                                       int32_t bench_iters,
                                       int32_t* out_idx,            // [B*R, 512]
                                       uint16_t* out_topk_sc,       // [B*R, 512]
                                       double* median_ms_out,
                                       char* err_buf,
                                       size_t err_buf_len);

// NP-2: Live Metal 4.1 compile/dispatch metadata (resolve_prefill_s_tile_cap & scratch byte queries).
uint32_t v41_p5_resolve_prefill_s_tile_cap(int32_t do_blocks, uint32_t max_M);
uint64_t v41_p5_prefill_ring_bytes(uint32_t s_tile, int32_t do_blocks);
uint64_t v41_p5_verify_stream_ring_bytes_c(uint32_t total_q_chunk, uint32_t S_K, int32_t do_blocks);
// NP-2: Serialize MTLBinaryArchive .bin files for real AGX3 __GPU_METADATA (stack_bytes == 0) audit!
int32_t v41_p5_export_agx3_archives(const char* shader_path,
                                    const char* out_dir,
                                    char* err_buf,
                                    size_t err_buf_len);

// UP1-P08 W0-2 A/B Silicon Race entrypoint: mode = 0 (bf16), 1 (ki8, L14->bf16), 2 (fp4_tgmem tight), 3 (fp4_tgmem pad128)
int32_t v41_p5_gpu_verify_prefill_source_mode(const char* shader_path,
                                              int32_t mode,
                                              const uint16_t* q_bf16,
                                              const uint8_t* linear_keys,
                                              const float* w_f32,
                                              int32_t S,
                                              int32_t P,
                                              int32_t before,
                                              int32_t ratio,
                                              int32_t layer_idx,
                                              int32_t warmup_iters,
                                              int32_t bench_iters,
                                              int32_t* out_idx,
                                              int32_t* out_blocks,
                                              uint32_t* ovf_out,
                                              uint64_t* scratch_bytes_out,
                                              double* median_ms_out,
                                              char* err_buf,
                                              size_t err_buf_len);

// UP2-P8 GPU Verification Exports (called strictly via FIFO GPU test suite!)
int32_t v41_p5_gpu_verify_dbuf32_soa(const char* shader_path,
                                     const uint16_t* q_bf16,       // [total_q, 32, 128]
                                     const uint8_t* linear_keys,   // [B, P_stride, 68] AoS (packed to Split-SoA when paged)
                                     const float* w_f32,           // [total_q, 32]
                                     const int32_t* vis_per_q,     // [total_q]
                                     const uint32_t* seq_offsets,  // optional [B]
                                     const uint32_t* seq_lens,     // optional [B]
                                     const uint16_t* active_slots, // optional [B]
                                     uint32_t B,
                                     uint32_t total_q,
                                     uint32_t R_uniform,
                                     uint32_t R_max,
                                     uint32_t P_stride,
                                     uint32_t kv_src_idx,
                                     uint32_t layer_idx,
                                     uint32_t sp_max_batch,
                                     int32_t use_hi_slab,
                                     int32_t use_walkfirst,
                                     int32_t* out_idx,             // [total_q, 512]
                                     int32_t* out_blocks,          // optional [total_q, 2048]
                                     uint32_t* ovf_out,            // optional [total_q]
                                     char* err_buf,
                                     size_t err_buf_len);

int32_t v41_p5_gpu_verify_walkfirst_noalloca(const char* shader_path,
                                             const uint16_t* scores_u16, // [total_q, P_stride]
                                             const int32_t* vis_per_q,   // [total_q]
                                             uint32_t total_q,
                                             uint32_t P_stride,
                                             uint32_t max_vis_cap,
                                             int32_t* out_idx,           // [total_q, 512]
                                             uint32_t* ovf_out,          // [total_q]
                                             uint32_t* ovf_any_out,      // [1]
                                             char* err_buf,
                                             size_t err_buf_len);

int32_t v41_p5_gpu_verify_postcand_soa_4tg(const char* shader_path,
                                           const uint16_t* q_bf16,       // [total_q, 32, 128]
                                           const uint8_t* linear_keys,   // [B, P_max, 68] AoS -> Split-SoA
                                           const float* w_f32,           // [total_q, 32]
                                           const int32_t* cblks,         // [B or total_q, n_blks]
                                           const int32_t* vis_per_q,     // [total_q]
                                           uint32_t B,
                                           uint32_t total_q,
                                           uint32_t R_uniform,
                                           uint32_t n_blks,
                                           uint32_t P_max,
                                           uint32_t kv_src_idx,
                                           int32_t shared_blocks,
                                           uint16_t* out_scores_u16,     // optional [total_q, n_blks*8]
                                           int32_t* out_idx,             // [total_q, 512]
                                           char* err_buf,
                                           size_t err_buf_len);

} // extern "C"
