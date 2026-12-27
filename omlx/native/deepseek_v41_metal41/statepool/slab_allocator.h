// SPDX-License-Identifier: MIT
// Campaign UP-7 Pillar UP7-P7 (v3 Binding):
//   - LSF 32-page (order=5) Dual-16 KiB Extent Allocator (KV=72x16K, Idx=17x16K; L20 = 2x order=5)
//   - decode_arena_segregated (MIGRATE_MOVABLE pure order=0 decode blocks)
//   - Lyapunov min_block_first intra-slab order=5 defragmentation planner
//   - alignas(64) packed [draining:1 | pins:31] 3-domain atomic slab pin counters
//   - v3 inter-slab compaction trigger (EMPTY fast path, >= 32,768/24,576 margin, PRESSURE override,
//     exponential backoff 30s->60s->120s->300s)
//   - Pure C++20 (zero Metal/Obj-C dependencies) so state_pool.mm and CPU/TSan tests execute the
//     exact same production code.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace omlx::v41 {

inline constexpr uint32_t kOrder5Shift = 5u;
inline constexpr uint32_t kOrder5Pages = 1u << kOrder5Shift; // 32 paired pages/extent
inline constexpr uint32_t kMaxBuddyOrder = 9u;               // 512 pages max coalesced block
inline constexpr uint32_t kMaxTrackedSlabs = 8u;             // lo[4] + hi[4] Idx/KV slab ceiling
inline constexpr uint32_t kDefaultProductionSlabShift = 17u; // 131,072 pages/slab = 4,096 order=5 blocks
inline constexpr uint32_t kDefaultProductionSlabPages = 1u << kDefaultProductionSlabShift;
inline constexpr uint32_t kDefaultProductionIdxSlabShift = 17u; // UP7-P7 runtime shift=17 (lo[4]+hi[4] = up to 8 slabs)
inline constexpr uint32_t kDefaultProductionIdxSlabMask = (1u << kDefaultProductionIdxSlabShift) - 1u;
inline constexpr uint32_t kExtentPageRows = 128u;
inline constexpr uint32_t kExtentCompRowBytes = 288u;
inline constexpr uint32_t kExtentIdxRowBytes = 68u;
inline constexpr uint64_t kExtentAlignBytes = 16384ULL;
inline constexpr uint64_t kOrder5KvExtentBytes =
    uint64_t(kOrder5Pages) * uint64_t(kExtentPageRows) * uint64_t(kExtentCompRowBytes); // 1,179,648 B = 72 x 16 KiB
inline constexpr uint64_t kOrder5IdxExtentBytes =
    uint64_t(kOrder5Pages) * uint64_t(kExtentPageRows) * uint64_t(kExtentIdxRowBytes);  // 278,528 B   = 17 x 16 KiB
inline constexpr size_t kMaxSlabControlMetadataBytes = 165120u; // 161.25 KiB per-slab control ceiling

static_assert(kOrder5KvExtentBytes == 72ULL * kExtentAlignBytes,
              "order=5 KV extent must equal exact 72 x 16 KiB");
static_assert(kOrder5IdxExtentBytes == 17ULL * kExtentAlignBytes,
              "order=5 Idx extent must equal exact 17 x 16 KiB");

// Host-side sglang#61539 alias validation: delete/refresh delayed alias strictly when (phys_page, page_gen) matches.
inline constexpr bool alias_gen_matches(uint32_t cur_phys_gen, uint32_t expected_gen) noexcept {
    return cur_phys_gen == expected_gen;
}

// Tail-row hygiene (RT2-D4-12): zero rows [valid_rows .. 127] for one KV/Idx paired page.
// Returns total bytes zeroed (max 127 * (288 + 68) = 45,212 B/page; 180,848 B across 4 kv_src).
inline size_t tail_zero_partial_page_bytes(
    uint8_t* kv_page_ptr,
    uint8_t* idx_page_ptr,
    uint32_t valid_rows) noexcept
{
    const uint32_t vr = (valid_rows > kExtentPageRows) ? kExtentPageRows : valid_rows;
    if (vr >= kExtentPageRows) return 0u;
    const size_t tail_rows = size_t(kExtentPageRows - vr);
    size_t zeroed = 0u;
    if (kv_page_ptr != nullptr) {
        const size_t kv_off = size_t(vr) * size_t(kExtentCompRowBytes);
        const size_t kv_len = tail_rows * size_t(kExtentCompRowBytes);
        std::fill_n(kv_page_ptr + kv_off, kv_len, uint8_t{0});
        zeroed += kv_len;
    }
    if (idx_page_ptr != nullptr) {
        const size_t idx_off = size_t(vr) * size_t(kExtentIdxRowBytes);
        const size_t idx_len = tail_rows * size_t(kExtentIdxRowBytes);
        std::fill_n(idx_page_ptr + idx_off, idx_len, uint8_t{0});
        zeroed += idx_len;
    }
    return zeroed;
}

// Non-transactional speculative R=6 rollback hygiene: zero rejected draft suffix
// [valid_rows .. min(128, valid_rows + rejected_rows)) inside a still-mapped trailing partial page.
inline size_t zero_rejected_speculative_suffix(
    uint8_t* kv_page_ptr,
    uint8_t* idx_page_ptr,
    uint32_t valid_rows,
    uint32_t rejected_rows) noexcept
{
    const uint32_t vr = (valid_rows > kExtentPageRows) ? kExtentPageRows : valid_rows;
    if (vr >= kExtentPageRows || rejected_rows == 0u) return 0u;
    const uint32_t end_row = std::min<uint32_t>(kExtentPageRows, vr + rejected_rows);
    const size_t n_rows = size_t(end_row - vr);
    size_t zeroed = 0u;
    if (kv_page_ptr != nullptr) {
        const size_t kv_off = size_t(vr) * size_t(kExtentCompRowBytes);
        const size_t kv_len = n_rows * size_t(kExtentCompRowBytes);
        std::fill_n(kv_page_ptr + kv_off, kv_len, uint8_t{0});
        zeroed += kv_len;
    }
    if (idx_page_ptr != nullptr) {
        const size_t idx_off = size_t(vr) * size_t(kExtentIdxRowBytes);
        const size_t idx_len = n_rows * size_t(kExtentIdxRowBytes);
        std::fill_n(idx_page_ptr + idx_off, idx_len, uint8_t{0});
        zeroed += idx_len;
    }
    return zeroed;
}

// Host-side per-block state (block_state[8][4096] = 32 KiB max at shift=17).
enum class BlockState : uint8_t {
    kBlkFree = 0u,
    kBlkActive = 1u,
    kBlkDecode = 2u,
    kBlkDraining = 3u,
};

// Host-side per-slab lifecycle state.
enum class SlabState : uint8_t {
    kSlabDetached = 0u,
    kSlabActive = 1u,
    kSlabDraining = 2u,
    kSlabQuarantined = 3u, // Fail-closed on GPU wait timeout: NEVER unmap or reuse!
};

// Host-side per-page flags (page_flags[655360] = 0.625 MiB).
inline constexpr uint8_t kPageCowCloning     = (1u << 0);
inline constexpr uint8_t kPagePinnedIo       = (1u << 1);
inline constexpr uint8_t kPageInQuarantine   = (1u << 2);
inline constexpr uint8_t kPageDrainingFree   = (1u << 3);
inline constexpr uint8_t kPageDefragReserved = (1u << 4);

// Packed [draining:1 | pins:31] masks for TOCTOU-free CAS acquire/seal.
inline constexpr uint32_t kSlabDrainingBit = (1u << 31);
inline constexpr uint32_t kSlabPinMask     = 0x7FFFFFFFu;

// Cache-line-isolated per-slab 3-domain pin counters (8 * 64 B = 512 B total).
struct alignas(64) SlabPinCounters {
    std::atomic<uint32_t> io_state{0u};       // [draining:1 | io_pread_pins:31]
    std::atomic<uint32_t> commit_state{0u};   // [draining:1 | async_commit_pins:31]
    std::atomic<uint32_t> quarantine_cnt{0u}; // Pending QuarantineRing pages belonging to this slab
    uint8_t _pad[64 - 3 * sizeof(std::atomic<uint32_t>)]{};

    // Acquire one IO pin iff draining bit is clear. Total modification order on io_state -> zero TOCTOU.
    bool try_acquire_io_pin() noexcept {
        uint32_t cur = io_state.load(std::memory_order_acquire);
        for (;;) {
            if ((cur & kSlabDrainingBit) != 0u) return false;
            if ((cur & kSlabPinMask) == kSlabPinMask) return false;
            if (io_state.compare_exchange_weak(
                    cur, cur + 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return true;
            }
        }
    }

    void release_io_pin() noexcept {
        io_state.fetch_sub(1u, std::memory_order_acq_rel);
    }

    bool try_acquire_commit_pin() noexcept {
        uint32_t cur = commit_state.load(std::memory_order_acquire);
        for (;;) {
            if ((cur & kSlabDrainingBit) != 0u) return false;
            if ((cur & kSlabPinMask) == kSlabPinMask) return false;
            if (commit_state.compare_exchange_weak(
                    cur, cur + 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return true;
            }
        }
    }

    void release_commit_pin() noexcept {
        commit_state.fetch_sub(1u, std::memory_order_acq_rel);
    }

    void seal_draining() noexcept {
        io_state.fetch_or(kSlabDrainingBit, std::memory_order_acq_rel);
        commit_state.fetch_or(kSlabDrainingBit, std::memory_order_acq_rel);
    }

    void unseal_draining() noexcept {
        io_state.fetch_and(~kSlabDrainingBit, std::memory_order_acq_rel);
        commit_state.fetch_and(~kSlabDrainingBit, std::memory_order_acq_rel);
    }

    uint32_t io_pin_count() const noexcept {
        return io_state.load(std::memory_order_acquire) & kSlabPinMask;
    }

    uint32_t commit_pin_count() const noexcept {
        return commit_state.load(std::memory_order_acquire) & kSlabPinMask;
    }

    bool is_draining() const noexcept {
        return (io_state.load(std::memory_order_acquire) & kSlabDrainingBit) != 0u ||
               (commit_state.load(std::memory_order_acquire) & kSlabDrainingBit) != 0u;
    }
};

static_assert(alignof(SlabPinCounters) == 64, "SlabPinCounters must be 64 B aligned");
static_assert(sizeof(SlabPinCounters) == 64, "SlabPinCounters must occupy exactly one 64 B cache line");
static_assert(kMaxTrackedSlabs * sizeof(SlabPinCounters) == 512, "8 slabs * 64 B = 512 B");

// Epoch-tagged queue4 completion fence token (model reload increments runtime_epoch).
struct Q4FenceToken {
    uint64_t runtime_epoch = 0ULL;
    uint64_t cb_seq = 0ULL;
};

// Compaction trigger classification (UP7-P7 v3).
enum class CompactionTriggerMode : uint8_t {
    kNone = 0u,
    kEmptyFastPath = 1u,
    kNormal = 2u,
    kPressure = 3u,
};

struct CompactionTriggerConfig {
    uint32_t slab_pages = kDefaultProductionSlabPages;
    uint32_t min_margin_pages = 32768u;        // max(32_768, 2 * p_p90_req_pages)
    uint32_t floor_margin_pages = 24576u;      // Hard minimum >= 24,576 when using production slab size
    uint32_t pressure_margin_pages = 4096u;    // UP7-P12 YELLOW/RED override margin
    double   normal_busy_ratio = 0.35;         // live_u <= 0.35 * P_SLAB allowed when busy
    double   normal_idle_ratio = 0.85;         // live_u <= 0.85 * P_SLAB allowed when idle >= 500 ms
    double   pressure_max_ratio = 0.90;        // live_u <= 0.90 * P_SLAB under YELLOW/RED
    uint64_t idle_threshold_ms = 500ULL;
    uint64_t regrow_window_ms = 120000ULL;     // 120 s re-grow detection window
    uint64_t stable_reset_ms = 600000ULL;      // 600 s stable resets backoff to 30 s
};

struct CompactionBackoffState {
    static constexpr std::array<uint64_t, 4> kScheduleMs = {30000ULL, 60000ULL, 120000ULL, 300000ULL};
    uint32_t level = 0u;
    uint64_t last_detach_ms = 0ULL;
    uint64_t last_attempt_ms = 0ULL;
    bool has_detached = false;
    bool has_attempted = false;

    uint64_t current_cooldown_ms() const noexcept {
        const size_t idx = std::min<size_t>(level, kScheduleMs.size() - 1u);
        return kScheduleMs[idx];
    }

    void record_detach(uint64_t now_ms) noexcept {
        last_detach_ms = now_ms;
        last_attempt_ms = now_ms;
        has_detached = true;
        has_attempted = true;
    }

    void record_abort(uint64_t now_ms) noexcept {
        last_attempt_ms = now_ms;
        has_attempted = true;
        if (level + 1u < kScheduleMs.size()) {
            level += 1u;
        }
    }

    void record_regrow(uint64_t now_ms, uint64_t regrow_window_ms = 120000ULL) noexcept {
        if (has_detached && now_ms >= last_detach_ms && (now_ms - last_detach_ms) <= regrow_window_ms) {
            if (level + 1u < kScheduleMs.size()) {
                level += 1u;
            }
        }
    }

    void maybe_reset_stable(uint64_t now_ms, uint64_t stable_reset_ms = 600000ULL) noexcept {
        if (has_detached && now_ms >= last_detach_ms && (now_ms - last_detach_ms) >= stable_reset_ms) {
            level = 0u;
        }
    }
};

inline CompactionTriggerMode evaluate_compaction_trigger(
    uint32_t live_u,
    uint32_t free_lower,
    uint64_t idle_window_ms,
    uint32_t p_p90_req_pages,
    bool pressure_yellow_or_red,
    uint64_t now_ms,
    const CompactionBackoffState& backoff,
    const CompactionTriggerConfig& cfg = CompactionTriggerConfig{}) noexcept
{
    if (live_u == 0u) {
        return CompactionTriggerMode::kEmptyFastPath;
    }
    const uint64_t p_slab = uint64_t(cfg.slab_pages);
    if (p_slab == 0ULL) {
        return CompactionTriggerMode::kNone;
    }

    // PRESSURE override (UP7-P12 YELLOW/RED): clears 0.40 busy dead zone & ignores cooldown.
    if (pressure_yellow_or_red) {
        const uint64_t max_live = static_cast<uint64_t>(double(p_slab) * cfg.pressure_max_ratio);
        const uint64_t need = uint64_t(live_u) + uint64_t(cfg.pressure_margin_pages);
        if (uint64_t(live_u) <= max_live && uint64_t(free_lower) >= need) {
            return CompactionTriggerMode::kPressure;
        }
        return CompactionTriggerMode::kNone;
    }

    // NORMAL mode with exponential backoff 30s -> 60s -> 120s -> 300s.
    if (backoff.has_attempted && now_ms >= backoff.last_attempt_ms) {
        if ((now_ms - backoff.last_attempt_ms) < backoff.current_cooldown_ms()) {
            return CompactionTriggerMode::kNone;
        }
    }

    const uint64_t two_p90 = uint64_t(p_p90_req_pages) * 2ULL;
    const uint64_t base_margin = std::max<uint64_t>(cfg.min_margin_pages, cfg.floor_margin_pages);
    const uint64_t margin = std::max<uint64_t>(base_margin, two_p90);
    if (uint64_t(free_lower) < uint64_t(live_u) + margin) {
        return CompactionTriggerMode::kNone;
    }

    const uint64_t busy_cap = static_cast<uint64_t>(double(p_slab) * cfg.normal_busy_ratio);
    const uint64_t idle_cap = static_cast<uint64_t>(double(p_slab) * cfg.normal_idle_ratio);
    if (uint64_t(live_u) <= busy_cap ||
        (idle_window_ms >= cfg.idle_threshold_ms && uint64_t(live_u) <= idle_cap)) {
        return CompactionTriggerMode::kNormal;
    }
    return CompactionTriggerMode::kNone;
}

// Hierarchical 2-level bitmap with O(1) lowest-bit discovery via std::countr_zero.
class HierarchicalBitmap {
public:
    HierarchicalBitmap() = default;

    explicit HierarchicalBitmap(uint32_t num_bits) {
        reset(num_bits);
    }

    void reset(uint32_t num_bits) {
        n_bits_ = num_bits;
        const size_t n_l0 = (size_t(num_bits) + 63u) / 64u;
        const size_t n_l1 = (n_l0 + 63u) / 64u;
        l0_.assign(n_l0, 0ULL);
        l1_.assign(n_l1, 0ULL);
        set_count_ = 0u;
    }

    void clear_all() noexcept {
        std::fill(l0_.begin(), l0_.end(), 0ULL);
        std::fill(l1_.begin(), l1_.end(), 0ULL);
        set_count_ = 0u;
    }

    bool test(uint32_t idx) const noexcept {
        if (idx >= n_bits_) return false;
        return ((l0_[idx >> 6] >> (idx & 63u)) & 1ULL) != 0ULL;
    }

    bool set(uint32_t idx) noexcept {
        if (idx >= n_bits_) return false;
        const size_t w = idx >> 6;
        const uint64_t bit = 1ULL << (idx & 63u);
        if ((l0_[w] & bit) != 0ULL) return false;
        l0_[w] |= bit;
        l1_[w >> 6] |= (1ULL << (w & 63u));
        ++set_count_;
        return true;
    }

    bool clear(uint32_t idx) noexcept {
        if (idx >= n_bits_) return false;
        const size_t w = idx >> 6;
        const uint64_t bit = 1ULL << (idx & 63u);
        if ((l0_[w] & bit) == 0ULL) return false;
        l0_[w] &= ~bit;
        if (l0_[w] == 0ULL) {
            l1_[w >> 6] &= ~(1ULL << (w & 63u));
        }
        --set_count_;
        return true;
    }

    int32_t find_first_set() const noexcept {
        for (size_t i = 0; i < l1_.size(); ++i) {
            const uint64_t m1 = l1_[i];
            if (m1 == 0ULL) continue;
            const size_t w = (i << 6) + static_cast<size_t>(std::countr_zero(m1));
            const uint64_t m0 = l0_[w];
            if (m0 != 0ULL) {
                return static_cast<int32_t>((w << 6) + static_cast<size_t>(std::countr_zero(m0)));
            }
        }
        return -1;
    }

    int32_t pop_first_set() noexcept {
        const int32_t idx = find_first_set();
        if (idx >= 0) {
            (void)clear(static_cast<uint32_t>(idx));
        }
        return idx;
    }

    uint32_t count() const noexcept { return set_count_; }
    uint32_t size() const noexcept { return n_bits_; }
    bool empty() const noexcept { return set_count_ == 0u; }
    size_t heap_bytes() const noexcept {
        return (l0_.size() + l1_.size()) * sizeof(uint64_t);
    }

    template <typename Fn>
    void for_each_set(Fn&& fn) const {
        for (size_t i = 0; i < l1_.size(); ++i) {
            uint64_t m1 = l1_[i];
            while (m1 != 0ULL) {
                const uint32_t b1 = static_cast<uint32_t>(std::countr_zero(m1));
                m1 &= (m1 - 1ULL);
                const size_t w = (i << 6) + b1;
                uint64_t m0 = l0_[w];
                while (m0 != 0ULL) {
                    const uint32_t b0 = static_cast<uint32_t>(std::countr_zero(m0));
                    m0 &= (m0 - 1ULL);
                    fn(static_cast<uint32_t>((w << 6) + b0));
                }
            }
        }
    }

private:
    uint32_t n_bits_ = 0u;
    uint32_t set_count_ = 0u;
    std::vector<uint64_t> l0_;
    std::vector<uint64_t> l1_;
};

// Defragmentation evacuation plan produced under L4 (pool_mu) for one order=5 victim block.
struct DefragBlockPlan {
    bool valid = false;
    uint32_t slab_idx = 0u;
    uint32_t victim_blk = 0u;          // Local order=5 block index inside slab (0..num_blk5-1)
    BlockState prev_victim_state = BlockState::kBlkActive;
    std::vector<int32_t> src_local;    // Local live pages inside victim_blk to move
    std::vector<int32_t> dst_local;    // Pre-reserved local free pages inside partial donor blocks
    std::vector<uint32_t> donor_blks;  // Unique partial donor block indices
    uint64_t phi_before = 0ULL;
    uint32_t victim_live_before = 0u;
    int32_t  min_donor_live_before = 0;
};

struct DefragStats {
    uint32_t blocks_evacuated = 0u;
    uint32_t pages_moved = 0u;
    uint32_t partial_blocks_before = 0u;
    uint32_t partial_blocks_after = 0u;
    uint64_t phi_before = 0ULL;
    uint64_t phi_after = 0ULL;
    uint32_t phi_violations = 0u;
    uint32_t skipped_pinned_blocks = 0u;
    uint32_t max_victim_live = 0u;
};

// Per-slab buddy + decode_arena_segregated allocator (all indices are LOCAL 0..slab_pages-1).
// At shift=17 (131,072 pg = 4,096 order=5 blocks):
//   - free_bm[0..9]: ~32.7 KiB + summary ~0.5 KiB
//   - live_bm + decode_free_bm + draining_free_bm: ~48.8 KiB
//   - blk_live[4096] (uint8_t): 4 KiB
//   - block_state[4096] (BlockState): 4 KiB
// Total control metadata << 161.25 KiB per slab, 0 B GPU Set 24!
class SlabBuddyAllocator {
public:
    SlabBuddyAllocator() = default;

    SlabBuddyAllocator(uint32_t slab_pages, bool segregate_decode = true) {
        init(slab_pages, segregate_decode);
    }

    void init(uint32_t slab_pages, bool segregate_decode = true) {
        slab_pages_ = slab_pages;
        segregate_ = segregate_decode;
        order5_supported_ = (slab_pages >= kOrder5Pages && (slab_pages % kOrder5Pages) == 0u);
        max_order_ = 0u;
        while (max_order_ < kMaxBuddyOrder && (1u << (max_order_ + 1u)) <= slab_pages_) {
            ++max_order_;
        }
        // Keep max_order_ dividing slab_pages_ cleanly so initial population covers every page.
        while (max_order_ > 0u && (slab_pages_ % (1u << max_order_)) != 0u) {
            --max_order_;
        }

        num_blk5_ = order5_supported_ ? (slab_pages_ / kOrder5Pages) : 0u;
        for (uint32_t o = 0u; o <= kMaxBuddyOrder; ++o) {
            if (o <= max_order_) {
                free_bm_[o].reset(slab_pages_ >> o);
            } else {
                free_bm_[o].reset(0u);
            }
        }
        live_bm_.reset(slab_pages_);
        decode_free_bm_.reset(slab_pages_);
        draining_free_bm_.reset(slab_pages_);
        blk_live_.assign(num_blk5_, 0u);
        blk_state_.assign(num_blk5_, BlockState::kBlkFree);
        free_pages_ = slab_pages_;
        live_pages_ = 0u;
        draining_free_pages_ = 0u;

        // Populate top-level buddy blocks so all slab_pages_ are free in maximal aligned chunks.
        const uint32_t step = 1u << max_order_;
        for (uint32_t off = 0u; off < slab_pages_; off += step) {
            free_bm_[max_order_].set(off >> max_order_);
        }
    }

    bool initialized() const noexcept { return slab_pages_ > 0u; }
    uint32_t slab_pages() const noexcept { return slab_pages_; }
    uint32_t max_order() const noexcept { return max_order_; }
    uint32_t num_blk5() const noexcept { return num_blk5_; }
    bool segregate_decode() const noexcept { return segregate_; }
    uint32_t free_pages() const noexcept { return free_pages_; }
    uint32_t live_pages() const noexcept { return live_pages_; }
    uint32_t draining_free_pages() const noexcept { return draining_free_pages_; }
    size_t control_metadata_bytes() const noexcept {
        size_t bytes = live_bm_.heap_bytes() + decode_free_bm_.heap_bytes() + draining_free_bm_.heap_bytes();
        for (const auto& bm : free_bm_) {
            bytes += bm.heap_bytes();
        }
        bytes += blk_live_.size() * sizeof(uint8_t);
        bytes += blk_state_.size() * sizeof(BlockState);
        return bytes;
    }

    bool is_live(uint32_t local_p) const noexcept { return live_bm_.test(local_p); }
    bool is_draining_free(uint32_t local_p) const noexcept { return draining_free_bm_.test(local_p); }

    BlockState block_state(uint32_t blk5) const noexcept {
        return (blk5 < num_blk5_) ? blk_state_[blk5] : BlockState::kBlkFree;
    }

    void set_block_state(uint32_t blk5, BlockState st) noexcept {
        if (blk5 < num_blk5_) blk_state_[blk5] = st;
    }

    uint8_t block_live(uint32_t blk5) const noexcept {
        return (blk5 < num_blk5_) ? blk_live_[blk5] : 0u;
    }

    int32_t alloc_order(uint32_t order) noexcept {
        if (order > max_order_) return -1;
        for (uint32_t o = order; o <= max_order_; ++o) {
            const int32_t b = free_bm_[o].pop_first_set();
            if (b < 0) continue;
            uint32_t cur = static_cast<uint32_t>(b);
            uint32_t co = o;
            while (co > order) {
                --co;
                cur <<= 1;
                free_bm_[co].set(cur + 1u); // push upper half buddy
            }
            const uint32_t sz = 1u << order;
            free_pages_ -= sz;
            return static_cast<int32_t>(cur << order);
        }
        return -1;
    }

    void free_order(uint32_t local_off, uint32_t order) noexcept {
        const uint32_t sz = 1u << order;
        free_pages_ += sz;
        uint32_t idx = local_off >> order;
        uint32_t o = order;
        while (o < max_order_) {
            const uint32_t buddy = idx ^ 1u;
            if (!free_bm_[o].test(buddy)) break;
            free_bm_[o].clear(buddy);
            idx >>= 1;
            ++o;
        }
        free_bm_[o].set(idx);
    }

    // Allocate an intact 32-page (order=5) extent aligned for dual-16 KiB KV/Idx DMA.
    int32_t alloc_extent_order5() noexcept {
        if (!order5_supported_) return -1;
        const int32_t base = alloc_order(kOrder5Shift);
        if (base < 0) return -1;
        const uint32_t b = static_cast<uint32_t>(base);
        const uint32_t blk5 = b >> kOrder5Shift;
        blk_state_[blk5] = BlockState::kBlkActive;
        blk_live_[blk5] = static_cast<uint8_t>(kOrder5Pages);
        for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
            live_bm_.set(b + i);
        }
        live_pages_ += kOrder5Pages;
        return base;
    }

    // Attempt intact order=5 extent allocation; if exhausted (e.g. permanently pinned blocks),
    // signal `used_bounce_fallback_out = true` so UP7-P8 routes to the 2 MiB bounce / bm8 scatter path.
    int32_t alloc_extent_order5_or_fallback(bool& used_bounce_fallback_out) noexcept {
        const int32_t base = alloc_extent_order5();
        used_bounce_fallback_out = (base < 0);
        return base;
    }

    // Allocate L20 (64 pages) strictly as 2 x order=5 extents (NEVER order=6!).
    bool alloc_l20_2x_order5(int32_t& base0_out, int32_t& base1_out) noexcept {
        base0_out = -1;
        base1_out = -1;
        const int32_t b0 = alloc_extent_order5();
        if (b0 < 0) return false;
        const int32_t b1 = alloc_extent_order5();
        if (b1 < 0) {
            // Release b0 cleanly back to buddy allocator.
            for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                free_page(static_cast<uint32_t>(b0) + i, /*route_to_draining=*/false);
            }
            return false;
        }
        base0_out = b0;
        base1_out = b1;
        return true;
    }

    // Allocate one order=0 decode page with decode_arena_segregated (MIGRATE_MOVABLE).
    int32_t alloc_decode_page() noexcept {
        int32_t p = -1;
        if (segregate_ && order5_supported_) {
            p = decode_free_bm_.pop_first_set();
            if (p >= 0) {
                free_pages_ -= 1u;
            } else {
                const int32_t b = alloc_order(kOrder5Shift);
                if (b >= 0) {
                    const uint32_t blk5 = static_cast<uint32_t>(b) >> kOrder5Shift;
                    blk_state_[blk5] = BlockState::kBlkDecode;
                    free_pages_ += kOrder5Pages;
                    for (uint32_t i = 1u; i < kOrder5Pages; ++i) {
                        decode_free_bm_.set(static_cast<uint32_t>(b) + i);
                    }
                    p = b;
                    free_pages_ -= 1u;
                } else {
                    // Fallback when zero intact order=5 blocks remain: use any free order=0 hole
                    // (excluding kBlkDraining blocks).
                    p = alloc_order0_skip_draining();
                }
            }
        } else {
            p = alloc_order0_skip_draining();
        }
        if (p >= 0) {
            const uint32_t up = static_cast<uint32_t>(p);
            live_bm_.set(up);
            live_pages_ += 1u;
            if (order5_supported_) {
                const uint32_t blk5 = up >> kOrder5Shift;
                blk_live_[blk5] = static_cast<uint8_t>(blk_live_[blk5] + 1u);
                if (blk_state_[blk5] == BlockState::kBlkFree) {
                    blk_state_[blk5] = BlockState::kBlkActive;
                }
            }
        }
        return p;
    }

    // Free one live page. If route_to_draining==true (slab kSlabDraining), parks page in
    // draining_free_bitmap so concurrent allocators never reuse pages in a draining slab!
    bool free_page(uint32_t local_p, bool route_to_draining = false) noexcept {
        if (local_p >= slab_pages_ || !live_bm_.test(local_p)) return false;
        live_bm_.clear(local_p);
        live_pages_ -= 1u;

        if (order5_supported_) {
            const uint32_t blk5 = local_p >> kOrder5Shift;
            if (blk_live_[blk5] > 0u) {
                blk_live_[blk5] = static_cast<uint8_t>(blk_live_[blk5] - 1u);
            }
            if (route_to_draining) {
                draining_free_bm_.set(local_p);
                draining_free_pages_ += 1u;
                return true;
            }
            const BlockState st = blk_state_[blk5];
            if (st == BlockState::kBlkDraining) {
                // Keep page parked in draining_free_bm_ until evacuation finishes/aborts.
                draining_free_bm_.set(local_p);
                draining_free_pages_ += 1u;
                return true;
            }
            if (segregate_ && st == BlockState::kBlkDecode) {
                decode_free_bm_.set(local_p);
                free_pages_ += 1u;
                if (blk_live_[blk5] == 0u) {
                    const uint32_t base = blk5 << kOrder5Shift;
                    for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                        decode_free_bm_.clear(base + i);
                    }
                    free_pages_ -= kOrder5Pages;
                    blk_state_[blk5] = BlockState::kBlkFree;
                    free_order(base, kOrder5Shift);
                }
                return true;
            }
            if (blk_live_[blk5] == 0u && st == BlockState::kBlkActive) {
                blk_state_[blk5] = BlockState::kBlkFree;
            }
        } else if (route_to_draining) {
            draining_free_bm_.set(local_p);
            draining_free_pages_ += 1u;
            return true;
        }
        free_order(local_p, 0u);
        return true;
    }

    // Remove a specific free page `local_p` from decode_free or buddy free lists (for defrag donor reserve).
    bool claim_specific_free_page(uint32_t local_p) noexcept {
        if (local_p >= slab_pages_ || live_bm_.test(local_p) || draining_free_bm_.test(local_p)) {
            return false;
        }
        if (order5_supported_) {
            const uint32_t blk5 = local_p >> kOrder5Shift;
            if (blk_state_[blk5] == BlockState::kBlkDraining) return false;
            if (segregate_ && blk_state_[blk5] == BlockState::kBlkDecode) {
                if (!decode_free_bm_.clear(local_p)) return false;
                free_pages_ -= 1u;
                live_bm_.set(local_p);
                live_pages_ += 1u;
                blk_live_[blk5] = static_cast<uint8_t>(blk_live_[blk5] + 1u);
                return true;
            }
        }
        // Locate containing free buddy block at lowest covering order, split down to order 0, remove local_p.
        for (uint32_t o = 0u; o <= max_order_; ++o) {
            const uint32_t b = local_p >> o;
            if (free_bm_[o].test(b)) {
                free_bm_[o].clear(b);
                uint32_t cur = b;
                uint32_t co = o;
                while (co > 0u) {
                    --co;
                    const uint32_t left = cur << 1;
                    const uint32_t right = left + 1u;
                    if (((local_p >> co) & 1u) == 0u) {
                        free_bm_[co].set(right);
                        cur = left;
                    } else {
                        free_bm_[co].set(left);
                        cur = right;
                    }
                }
                free_pages_ -= 1u;
                live_bm_.set(local_p);
                live_pages_ += 1u;
                if (order5_supported_) {
                    const uint32_t blk5 = local_p >> kOrder5Shift;
                    blk_live_[blk5] = static_cast<uint8_t>(blk_live_[blk5] + 1u);
                    if (blk_state_[blk5] == BlockState::kBlkFree) {
                        blk_state_[blk5] = BlockState::kBlkActive;
                    }
                }
                return true;
            }
        }
        return false;
    }

    // Move all pages parked in draining_free_bitmap back into live buddy/decode pools (on abort).
    uint32_t reclaim_draining_free_bitmap() noexcept {
        if (draining_free_bm_.empty()) return 0u;
        std::vector<uint32_t> pages;
        pages.reserve(draining_free_bm_.count());
        draining_free_bm_.for_each_set([&](uint32_t p) { pages.push_back(p); });
        draining_free_bm_.clear_all();
        draining_free_pages_ = 0u;
        for (uint32_t p : pages) {
            if (order5_supported_) {
                const uint32_t blk5 = p >> kOrder5Shift;
                if (segregate_ && blk_state_[blk5] == BlockState::kBlkDecode) {
                    decode_free_bm_.set(p);
                    free_pages_ += 1u;
                    if (blk_live_[blk5] == 0u) {
                        const uint32_t base = blk5 << kOrder5Shift;
                        for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                            decode_free_bm_.clear(base + i);
                        }
                        free_pages_ -= kOrder5Pages;
                        blk_state_[blk5] = BlockState::kBlkFree;
                        free_order(base, kOrder5Shift);
                    }
                    continue;
                }
                if (blk_live_[blk5] == 0u && blk_state_[blk5] != BlockState::kBlkFree) {
                    blk_state_[blk5] = BlockState::kBlkFree;
                }
            }
            free_order(p, 0u);
        }
        return static_cast<uint32_t>(pages.size());
    }

    void clear_draining_free_bitmap() noexcept {
        draining_free_bm_.clear_all();
        draining_free_pages_ = 0u;
    }

    uint32_t intact_order5() const noexcept {
        if (!order5_supported_) return 0u;
        uint32_t total = 0u;
        for (uint32_t o = kOrder5Shift; o <= max_order_; ++o) {
            total += free_bm_[o].count() * (1u << (o - kOrder5Shift));
        }
        return total;
    }

    uint32_t partial_block_count() const noexcept {
        if (!order5_supported_) return 0u;
        uint32_t c = 0u;
        for (uint32_t b = 0u; b < num_blk5_; ++b) {
            if (blk_live_[b] > 0u && blk_live_[b] < kOrder5Pages) ++c;
        }
        return c;
    }

    // Lyapunov potential Phi = sum_b l(b)^2 (strictly increases by >= 2*l(s) >= 2 on every evacuation!).
    uint64_t lyapunov_potential() const noexcept {
        uint64_t phi = 0ULL;
        for (uint8_t l : blk_live_) {
            phi += uint64_t(l) * uint64_t(l);
        }
        return phi;
    }

    bool should_defrag_order5() const noexcept {
        if (!order5_supported_ || num_blk5_ == 0u) return false;
        const uint32_t max_theo = std::max<uint32_t>(free_pages_ / kOrder5Pages, 1u);
        const uint32_t intact = intact_order5();
        const bool shattered_gt_15 = (uint64_t(intact) * 100ULL < uint64_t(max_theo) * 85ULL);
        const bool low_free_o5 = (uint64_t(intact) * 100ULL < uint64_t(num_blk5_) * 15ULL);
        return shattered_gt_15 || low_free_o5;
    }

    // Plan and atomically reserve one Lyapunov min_block_first evacuation (all-or-nothing donor reserve!).
    // `is_page_immovable(local_p)` must return true for any page with kPagePinnedIo / kPageCowCloning /
    // kPageInQuarantine / kPageDefragReserved.
    template <typename ImmovableFn>
    DefragBlockPlan reserve_min_block_first_defrag(
        uint32_t slab_idx,
        uint32_t k_cap,
        bool include_decode_blocks,
        ImmovableFn&& is_page_immovable,
        uint32_t* skipped_pinned_out = nullptr) noexcept
    {
        DefragBlockPlan plan{};
        if (!order5_supported_) return plan;

        // Collect all eligible partial blocks sorted ascending by occupancy (min_block_first).
        struct Cand {
            uint32_t blk;
            uint8_t live;
            BlockState st;
        };
        std::vector<Cand> victims;
        std::vector<Cand> donors;
        victims.reserve(num_blk5_);
        donors.reserve(num_blk5_);

        for (uint32_t b = 0u; b < num_blk5_; ++b) {
            const uint8_t lv = blk_live_[b];
            const BlockState st = blk_state_[b];
            if (lv == 0u || lv >= kOrder5Pages) continue;
            if (st == BlockState::kBlkDraining) continue;
            if (!include_decode_blocks && st == BlockState::kBlkDecode) continue;

            donors.push_back(Cand{b, lv, st});

            bool pinned = false;
            const uint32_t base = b << kOrder5Shift;
            for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                const uint32_t lp = base + i;
                if (live_bm_.test(lp) && is_page_immovable(lp)) {
                    pinned = true;
                    break;
                }
            }
            if (pinned) {
                if (skipped_pinned_out) *skipped_pinned_out += 1u;
                continue;
            }
            if (lv <= k_cap) {
                victims.push_back(Cand{b, lv, st});
            }
        }
        if (victims.empty() || donors.size() < 2u) return plan;

        std::sort(victims.begin(), victims.end(), [](const Cand& a, const Cand& b) {
            if (a.live != b.live) return a.live < b.live;
            return a.blk < b.blk;
        });
        // Sort donors descending by occupancy (pack into most-full partial donors first!).
        std::sort(donors.begin(), donors.end(), [](const Cand& a, const Cand& b) {
            if (a.live != b.live) return a.live > b.live;
            return a.blk < b.blk;
        });

        // Pick sparsest eligible victim s where partial donors d != s satisfy l(d) >= l(s)
        // and sum(32 - l(d)) >= l(s) (all-or-nothing donor reserve!).
        for (const Cand& vc : victims) {
            uint32_t avail_slots = 0u;
            std::vector<int32_t> chosen_dst;
            std::vector<uint32_t> chosen_donors;
            chosen_dst.reserve(vc.live);
            for (const Cand& dc : donors) {
                if (dc.blk == vc.blk) continue;
                if (dc.live < vc.live) break; // donors sorted descending
                const uint32_t base_d = dc.blk << kOrder5Shift;
                bool used_donor = false;
                for (uint32_t j = 0u; j < kOrder5Pages && chosen_dst.size() < vc.live; ++j) {
                    const uint32_t qp = base_d + j;
                    if (!live_bm_.test(qp) && !draining_free_bm_.test(qp)) {
                        chosen_dst.push_back(static_cast<int32_t>(qp));
                        used_donor = true;
                        avail_slots += 1u;
                    }
                }
                if (used_donor) chosen_donors.push_back(dc.blk);
                if (avail_slots >= vc.live) break;
            }
            if (avail_slots < vc.live) continue;

            // Collect live source pages in vc.blk
            std::vector<int32_t> src_pages;
            src_pages.reserve(vc.live);
            const uint32_t base_v = vc.blk << kOrder5Shift;
            for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                if (live_bm_.test(base_v + i)) {
                    src_pages.push_back(static_cast<int32_t>(base_v + i));
                }
            }
            if (src_pages.size() != vc.live) continue;

            // Capture pre-claim min donor occupancy & Lyapunov potential BEFORE claim_specific_free_page mutates blk_live_.
            const uint64_t pre_phi = lyapunov_potential();
            int32_t pre_min_donor_live = 0;
            for (uint32_t dblk : chosen_donors) {
                const int32_t dlv = static_cast<int32_t>(blk_live_[dblk]);
                if (pre_min_donor_live == 0 || dlv < pre_min_donor_live) {
                    pre_min_donor_live = dlv;
                }
            }

            // All-or-nothing commit: claim every destination page q first!
            std::vector<uint32_t> claimed;
            claimed.reserve(chosen_dst.size());
            bool all_ok = true;
            for (int32_t q : chosen_dst) {
                if (!claim_specific_free_page(static_cast<uint32_t>(q))) {
                    all_ok = false;
                    break;
                }
                claimed.push_back(static_cast<uint32_t>(q));
            }
            if (!all_ok) {
                for (uint32_t q : claimed) {
                    (void)free_page(q, /*route_to_draining=*/false);
                }
                continue;
            }

            // Seal victim block kBlkDraining (park any remaining free pages of victim in draining_free_bm_
            // so no concurrent alloc_order(0)/decode_alloc lands in victim during D1..D2!).
            plan.valid = true;
            plan.slab_idx = slab_idx;
            plan.victim_blk = vc.blk;
            plan.prev_victim_state = vc.st;
            plan.phi_before = pre_phi;
            plan.victim_live_before = vc.live;
            plan.min_donor_live_before = pre_min_donor_live;
            plan.src_local = std::move(src_pages);
            plan.dst_local = std::move(chosen_dst);
            plan.donor_blks = std::move(chosen_donors);

            for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                const uint32_t vp = base_v + i;
                if (!live_bm_.test(vp) && !draining_free_bm_.test(vp)) {
                    if (claim_specific_free_page(vp)) {
                        live_bm_.clear(vp);
                        live_pages_ -= 1u;
                        blk_live_[vc.blk] = static_cast<uint8_t>(blk_live_[vc.blk] - 1u);
                        draining_free_bm_.set(vp);
                        draining_free_pages_ += 1u;
                    }
                }
            }
            blk_state_[vc.blk] = BlockState::kBlkDraining;
            return plan;
        }
        return plan;
    }

    // Complete victim block teardown (D3_Coalesce): returns all 32 victim pages to free_bm[5].
    void finish_victim_coalesce(const DefragBlockPlan& plan) noexcept {
        if (!plan.valid || !order5_supported_ || plan.victim_blk >= num_blk5_) return;
        const uint32_t base_v = plan.victim_blk << kOrder5Shift;
        for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
            const uint32_t vp = base_v + i;
            if (draining_free_bm_.clear(vp)) {
                draining_free_pages_ -= 1u;
            }
            decode_free_bm_.clear(vp);
            if (live_bm_.clear(vp)) {
                live_pages_ -= 1u;
            }
        }
        blk_live_[plan.victim_blk] = 0u;
        blk_state_[plan.victim_blk] = BlockState::kBlkFree;
        free_order(base_v, kOrder5Shift);
    }

    // Abort a reserved defrag plan: restore victim block state and reclaim parked free pages.
    void abort_victim_plan(const DefragBlockPlan& plan) noexcept {
        if (!plan.valid || !order5_supported_ || plan.victim_blk >= num_blk5_) return;
        const uint32_t base_v = plan.victim_blk << kOrder5Shift;
        blk_state_[plan.victim_blk] = plan.prev_victim_state;
        for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
            const uint32_t vp = base_v + i;
            if (!draining_free_bm_.clear(vp)) continue;
            draining_free_pages_ -= 1u;
            if (segregate_ && plan.prev_victim_state == BlockState::kBlkDecode) {
                decode_free_bm_.set(vp);
                free_pages_ += 1u;
            } else {
                free_order(vp, 0u);
            }
        }
        if (blk_live_[plan.victim_blk] == 0u) {
            if (segregate_ && plan.prev_victim_state == BlockState::kBlkDecode) {
                for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                    decode_free_bm_.clear(base_v + i);
                }
                free_pages_ -= kOrder5Pages;
                free_order(base_v, kOrder5Shift);
            }
            blk_state_[plan.victim_blk] = BlockState::kBlkFree;
        }
    }

private:
    int32_t alloc_order0_skip_draining() noexcept {
        // Fast path: pick lowest-order buddy block that does not reside in a draining order=5 block.
        for (uint32_t o = 0u; o <= max_order_; ++o) {
            const int32_t b = free_bm_[o].find_first_set();
            if (b < 0) continue;
            if (o >= kOrder5Shift) {
                free_bm_[o].clear(static_cast<uint32_t>(b));
                uint32_t cur = static_cast<uint32_t>(b);
                uint32_t co = o;
                while (co > 0u) {
                    --co;
                    cur <<= 1;
                    free_bm_[co].set(cur + 1u);
                }
                free_pages_ -= 1u;
                return static_cast<int32_t>(cur);
            }
            // o < 5: scan free_bm_[o] skipping any kBlkDraining block.
            int32_t found = -1;
            free_bm_[o].for_each_set([&](uint32_t idx) {
                if (found >= 0) return;
                const uint32_t local_off = idx << o;
                if (!order5_supported_ || blk_state_[local_off >> kOrder5Shift] != BlockState::kBlkDraining) {
                    found = static_cast<int32_t>(idx);
                }
            });
            if (found < 0) continue;
            free_bm_[o].clear(static_cast<uint32_t>(found));
            uint32_t cur = static_cast<uint32_t>(found);
            uint32_t co = o;
            while (co > 0u) {
                --co;
                cur <<= 1;
                free_bm_[co].set(cur + 1u);
            }
            free_pages_ -= 1u;
            return static_cast<int32_t>(cur);
        }
        return -1;
    }

    uint32_t slab_pages_ = 0u;
    uint32_t max_order_ = 0u;
    uint32_t num_blk5_ = 0u;
    bool segregate_ = true;
    bool order5_supported_ = false;
    std::array<HierarchicalBitmap, kMaxBuddyOrder + 1u> free_bm_{};
    HierarchicalBitmap live_bm_;
    HierarchicalBitmap decode_free_bm_;
    HierarchicalBitmap draining_free_bm_;
    std::vector<uint8_t> blk_live_;
    std::vector<BlockState> blk_state_;
    uint32_t free_pages_ = 0u;
    uint32_t live_pages_ = 0u;
    uint32_t draining_free_pages_ = 0u;
};

} // namespace omlx::v41
