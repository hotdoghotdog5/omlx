// SPDX-License-Identifier: MIT
// UP7-P11: Pure-C++20 ForwardScratchArena sizing, dual-site o3b_fast_verify gate,
// lazy P6PoolSubArena (<= 2.0 GiB capped, 1.25x / +262,144 step, sequential chunking > 1.5M rows),
// and P5 decode/verify row-tiling policy inside 128 MiB idx_scores_u16.
// Zero ObjC / Metal dependencies so unit tests compile & run cleanly on pure CPU.

#pragma once

#include "../include/v41_metal41_abi.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace v41 {

inline constexpr uint64_t kP6PoolSubArenaMaxBytes = 2ULL << 30; // Hard cap: 2.0 GiB
inline constexpr uint64_t kP6PoolBytesPerRow =
    static_cast<uint64_t>(kCompRowBytes) + static_cast<uint64_t>(kHeadDim) * 2ULL; // 288 + 1024 = 1,312 B
inline constexpr uint32_t kP6PoolMaxRows =
    static_cast<uint32_t>(kP6PoolSubArenaMaxBytes / kP6PoolBytesPerRow); // 1,636,725 rows <= 2.0 GiB
inline constexpr uint32_t kP6PoolMaxChunkRows = 1500000u; // Sequential chunking threshold (> 1.5M rows)
inline constexpr uint32_t kP6PoolLinearGrowStep = 262144u; // min(align_up(1.25x, 256), cur + 262,144)
inline constexpr uint32_t kP6PoolMinRows = 512u;
inline constexpr uint64_t kIdxScoresStaticBytes = kP5VerifyScoresMaxBytes; // 128 MiB static decode/verify cap

inline constexpr uint32_t scratch_align_up_u32(uint32_t v, uint32_t a) noexcept {
    return (a == 0u) ? v : ((v + a - 1u) & ~(a - 1u));
}

inline constexpr uint64_t scratch_align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (a == 0ULL) ? v : ((v + a - 1ULL) & ~(a - 1ULL));
}

// Single authoritative predicate shared by BOTH run_forward_step_locked (exec.mm:3459)
// AND step_speculative_verify_and_draft (exec.mm:8585) BEFORE ensure_forward_scratch_impl().
inline constexpr bool will_use_o3b_fast_verify(
    bool is_prefill,
    bool is_verify_req,
    uint32_t verify_B,
    uint32_t total_M,
    uint32_t verify_R_max,
    bool verify_all_r_le_64,
    uint32_t verify_max_b,
    uint32_t verify_total_pool_rows,
    uint32_t verify_max_u_fallback) noexcept {
    if (!is_prefill || !is_verify_req) {
        return false;
    }
    if (verify_B < 1u || verify_B > verify_max_b) {
        return false;
    }
    if (total_M > kVerifyMetaCapM || !verify_all_r_le_64) {
        return false;
    }
    const uint32_t verify_max_u_for_b = (verify_B >= 1u)
        ? (verify_total_pool_rows / verify_B)
        : verify_max_u_fallback;
    return (uint64_t(verify_R_max) * uint64_t(kIdxTopK)) <= uint64_t(verify_max_u_for_b);
}

// Exact pool rows requested for P6PoolSubArena:
// Strictly 0u whenever !is_prefill || use_o3b_fast_verify (cures live k=5 564,736-tok 23 GiB crash!).
inline constexpr uint32_t compute_effective_p6_pool_need(
    bool is_prefill,
    bool use_o3b_fast_verify,
    uint32_t raw_p6_pool_sum) noexcept {
    if (!is_prefill || use_o3b_fast_verify) {
        return 0u;
    }
    return raw_p6_pool_sum;
}

// Growth rule for lazy P6PoolSubArena (NEVER POT 2x, NEVER exceeds 2.0 GiB):
//   next = min(align_up(1.25 * target, 256), cur + 262,144), clamped to [need, kP6PoolMaxRows].
// Note: if `need` > cur + 262,144 (e.g. cold jump on genuine fallback), bump to aligned `need`
// clamped to kP6PoolMaxRows so we satisfy the wave (and chunk sequentially if raw_sum > 1.5M).
inline uint32_t compute_p6_pool_next_cap(uint32_t cur_cap, uint32_t need_rows) noexcept {
    if (need_rows == 0u) {
        return cur_cap;
    }
    if (need_rows <= cur_cap) {
        return cur_cap;
    }
    const uint32_t bounded_need = std::min<uint32_t>(need_rows, kP6PoolMaxRows);
    const uint64_t grown_125 = (uint64_t(bounded_need) * 5ULL + 3ULL) / 4ULL;
    const uint32_t aligned_125 = scratch_align_up_u32(
        static_cast<uint32_t>(std::min<uint64_t>(grown_125, kP6PoolMaxRows)),
        256u);
    uint32_t next = aligned_125;
    if (cur_cap > 0u) {
        const uint64_t cur_plus_step = uint64_t(cur_cap) + uint64_t(kP6PoolLinearGrowStep);
        const uint32_t capped_step = static_cast<uint32_t>(std::min<uint64_t>(cur_plus_step, kP6PoolMaxRows));
        next = std::min<uint32_t>(aligned_125, capped_step);
        if (next < bounded_need) {
            next = scratch_align_up_u32(bounded_need, 256u);
        }
    } else if (next < kP6PoolMinRows) {
        next = kP6PoolMinRows;
    }
    if (next > kP6PoolMaxRows) {
        next = kP6PoolMaxRows;
    }
    return next;
}

struct ScratchSeqWave {
    uint32_t seq_begin = 0u;
    uint32_t seq_end = 0u;
    uint32_t total_pool_rows = 0u;
};

// Partition concurrent P6 prefill sequences into sequential waves each <= max_wave_rows
// (<= min(cap_rows, kP6PoolMaxChunkRows)). Returns false if a single sequence exceeds max_wave_rows.
inline bool compute_p6_prefill_waves(
    const std::vector<uint32_t>& seq_pool_allocs,
    uint32_t max_wave_rows,
    std::vector<ScratchSeqWave>& waves_out) {
    waves_out.clear();
    if (seq_pool_allocs.empty()) {
        return true;
    }
    const uint32_t limit = std::min<uint32_t>(max_wave_rows, kP6PoolMaxChunkRows);
    if (limit == 0u) {
        return false;
    }
    uint32_t wave_start = 0u;
    uint32_t wave_rows = 0u;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(seq_pool_allocs.size()); ++i) {
        const uint32_t rows = std::max<uint32_t>(seq_pool_allocs[i], 1u);
        if (rows > limit) {
            waves_out.clear();
            return false;
        }
        if (i > wave_start && (uint64_t(wave_rows) + uint64_t(rows) > uint64_t(limit))) {
            waves_out.push_back(ScratchSeqWave{wave_start, i, wave_rows});
            wave_start = i;
            wave_rows = rows;
        } else {
            wave_rows += rows;
        }
    }
    waves_out.push_back(ScratchSeqWave{wave_start, static_cast<uint32_t>(seq_pool_allocs.size()), wave_rows});
    return true;
}

// Compute max single-wave pool row demand for lazy P6PoolSubArena sizing (capped at kP6PoolMaxRows).
inline uint32_t compute_p6_pool_wave_target(
    const std::vector<uint32_t>& seq_pool_allocs) noexcept {
    uint64_t total = 0ULL;
    uint32_t max_single = 0u;
    for (uint32_t r : seq_pool_allocs) {
        const uint32_t rr = std::max<uint32_t>(r, 1u);
        total += uint64_t(rr);
        if (rr > max_single) {
            max_single = rr;
        }
    }
    if (total <= uint64_t(kP6PoolMaxChunkRows)) {
        return static_cast<uint32_t>(total);
    }
    return std::max<uint32_t>(max_single, kP6PoolMaxChunkRows);
}

// Row-tile count for P5 decode inside static 128 MiB idx_scores_u16:
//   M_tile = min(M, scores_cap_bytes / (p_st * 2)). Returns 0 if a single row exceeds scores_cap_bytes.
inline constexpr uint32_t compute_p5_row_tile(
    uint32_t M,
    uint32_t p_st,
    uint64_t scores_cap_bytes = kIdxScoresStaticBytes) noexcept {
    if (M == 0u || p_st == 0u) {
        return 0u;
    }
    const uint64_t bytes_per_row = uint64_t(p_st) * 2ULL;
    if (bytes_per_row > scores_cap_bytes) {
        return 0u;
    }
    const uint64_t max_rows = scores_cap_bytes / bytes_per_row;
    return static_cast<uint32_t>(std::min<uint64_t>(uint64_t(M), max_rows));
}

struct P5VerifySeqTile {
    uint32_t b_begin = 0u;
    uint32_t b_end = 0u;
    uint32_t row_begin = 0u;
    uint32_t row_count = 0u;
};

// Group contiguous verify sequences into tiles fitting inside idx_scores_u16 (128 MiB)
// so B=32, R=6 @ P=1M runs cleanly in 3 tiles of <= 64 rows each (0 overflow, 0 resize!).
inline bool compute_p5_verify_seq_tiles(
    const uint32_t* seq_offsets,
    const uint32_t* seq_lens,
    uint32_t B,
    uint32_t p_st,
    uint64_t scores_cap_bytes,
    std::vector<P5VerifySeqTile>& tiles_out) {
    tiles_out.clear();
    if (B == 0u || seq_offsets == nullptr || seq_lens == nullptr || p_st == 0u) {
        return B == 0u;
    }
    const uint64_t max_rows_u64 = scores_cap_bytes / (uint64_t(p_st) * 2ULL);
    if (max_rows_u64 == 0ULL) {
        return false;
    }
    uint32_t b_start = 0u;
    uint32_t r_start = seq_offsets[0];
    uint32_t r_acc = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t r_len = seq_lens[b];
        if (uint64_t(r_len) > max_rows_u64) {
            tiles_out.clear();
            return false;
        }
        if (b > b_start && (uint64_t(r_acc) + uint64_t(r_len) > max_rows_u64)) {
            tiles_out.push_back(P5VerifySeqTile{b_start, b, r_start, r_acc});
            b_start = b;
            r_start = seq_offsets[b];
            r_acc = r_len;
        } else {
            r_acc += r_len;
        }
    }
    tiles_out.push_back(P5VerifySeqTile{b_start, B, r_start, r_acc});
    return true;
}

} // namespace v41
