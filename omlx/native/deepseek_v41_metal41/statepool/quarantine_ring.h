// SPDX-License-Identifier: MIT
// Campaign UP-7 Pillar UP7-P5 (v3 Binding):
//   - Unified Host-Only SoA QuarantineRing (+7.500 MiB delta / 10.000 MiB total w/ bPageRefcount)
//   - ShadowSlotFsm (max_slots=64 Option A: B_active=32, S_frozen=16, S_prestage=8, S_drain=8)
//   - Paired-page P_pin_max(avail_clean) + Reader TTL / Pressure Escape Hatch (zero pmax=0 livelock)
//   - PRE_STAGING -> READY_TO_ADMIT FSM + Read-Before-Write Gate + CPU host-wait fence (vllm#59768)
//   - 24,672 B Hybrid GPU Stop Table (16,160 B EOS bitset + 8,192 B [64][32] + 64 B cnt + 256 B rem)
//   - Pure-POSIX UMA Persist Worker Pool (ZERO mx.* / Python / Metal dependencies)
//
// Zero-diff against v41_metal41_abi.h (R8 clean).

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace omlx::v41 {

// ============================================================================
// 1. Constants (UP7-P5 v3 Binding)
// ============================================================================
inline constexpr uint32_t kDefaultRuntimeMaxSlots = 64u;
inline constexpr uint32_t kDefaultActiveMaxB      = 32u;
inline constexpr uint32_t kDefaultFrozenMax       = 16u;
inline constexpr uint32_t kDefaultPrestageMax     = 8u;
inline constexpr uint32_t kDefaultDrainReserve    = 8u;
static_assert(kDefaultActiveMaxB + kDefaultFrozenMax + kDefaultPrestageMax + kDefaultDrainReserve ==
              kDefaultRuntimeMaxSlots,
              "UP7-P5 slot partition: 32 + 16 + 8 + 8 == 64");

inline constexpr uint32_t kPinMaxHighAvailPages = 65536u; // >= 32.0 GiB avail_clean (2.781 GiB)
inline constexpr uint32_t kPinMaxMidAvailPages  = 20480u; // [20.0, 32.0) GiB avail_clean (0.869 GiB)
inline constexpr uint32_t kPinMaxLowAvailPages  = 0u;     // < 20.0 GiB avail_clean (auto-fallback to DRAINING_TO_FREE)
inline constexpr uint32_t kDefaultReaderMaxTtl  = 16u;    // Bounded Case-C reader TTL (steps)
inline constexpr uint32_t kDefaultReaderPageCap = 20480u; // Hard cap on reader-pinned pages under pressure
inline constexpr uint32_t kQuarantineMaxSlabs   = 8u;     // Covers 1..8 slabs (lo[4]+hi[4])
inline constexpr uint32_t kQuarantineFifoCap    = 24576u; // 3 * 8,192 (matches depth-3 freed_pages_ring)

inline constexpr uint32_t kStopTableVocabWords   = (129280u + 31u) / 32u; // 4,040 words = 16,160 B
inline constexpr uint32_t kStopTableSlots        = 64u;
inline constexpr uint32_t kStopTablePerSlotCap   = 32u;
inline constexpr uint8_t  kStopCountMask         = 0x3Fu;
inline constexpr uint8_t  kStopFlagHostOnly      = 0x80u; // >32 custom stops -> Case-2 CPU stop + NP-1 delta restore

// Slot lifecycle states (mirrors formal/tla/V41EngineSafety.tla v3)
enum class SlotLifecycleState : uint8_t {
    kFree             = 0,
    kPreStaging       = 1,
    kReadyToAdmit     = 2,
    kActive           = 3,
    kFrozenCommitting = 4,
    kDrainingToFree   = 5,
};

// Paired-page P_pin_max(avail_clean_gib) per UP7-P5 v3 (RT2-D3-01).
// Note: FP6_nz @ SAM=2.0 GiB sits at 31.982 GiB (< 32.0 GiB) -> automatically picks 20,480 pg!
inline constexpr uint32_t compute_p_pin_max_pages(double avail_clean_gib) noexcept {
    if (avail_clean_gib >= 32.0) return kPinMaxHighAvailPages;
    if (avail_clean_gib >= 20.0) return kPinMaxMidAvailPages;
    return kPinMaxLowAvailPages;
}

// ============================================================================
// 2. Hybrid GPU Stop Table (Exact 24,672 B, O(1) EOS + O(log 32) Custom + max_tokens)
// ============================================================================
struct HybridGpuStopTable {
    uint32_t global_eos_bitset[kStopTableVocabWords];                // 16,160 B
    uint32_t per_slot_stop_sorted[kStopTableSlots][kStopTablePerSlotCap]; // 8,192 B
    uint8_t  per_slot_stop_count[kStopTableSlots];                   //     64 B
    int32_t  remaining_max_tokens[kStopTableSlots];                  //    256 B

    void clear() noexcept {
        std::memset(global_eos_bitset, 0, sizeof(global_eos_bitset));
        std::memset(per_slot_stop_sorted, 0, sizeof(per_slot_stop_sorted));
        std::memset(per_slot_stop_count, 0, sizeof(per_slot_stop_count));
        for (uint32_t s = 0u; s < kStopTableSlots; ++s) {
            remaining_max_tokens[s] = -1; // -1 = unlimited
        }
    }

    void add_global_eos(uint32_t token_id) noexcept {
        if (token_id < kStopTableVocabWords * 32u) {
            global_eos_bitset[token_id >> 5] |= (1u << (token_id & 31u));
        }
    }

    // Configures custom stop tokens for a slot; sets kStopFlagHostOnly when count > 32
    // so DRAINING_TO_FREE(fence=t+1) knows to run Case-2b NP-1 delta restore.
    bool set_slot_stops(uint32_t slot, const uint32_t* toks, uint32_t count, int32_t rem_max_tokens) noexcept {
        if (slot >= kStopTableSlots) return false;
        remaining_max_tokens[slot] = rem_max_tokens;
        if (count > kStopTablePerSlotCap) {
            per_slot_stop_count[slot] = kStopFlagHostOnly;
            std::memset(per_slot_stop_sorted[slot], 0, sizeof(per_slot_stop_sorted[slot]));
            return false; // Overflow -> host-only stop handling (Case 2)
        }
        std::array<uint32_t, kStopTablePerSlotCap> tmp{};
        for (uint32_t i = 0u; i < count; ++i) {
            tmp[i] = toks[i];
        }
        std::sort(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(count));
        uint32_t unique_n = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            if (unique_n == 0u || tmp[i] != tmp[unique_n - 1u]) {
                per_slot_stop_sorted[slot][unique_n++] = tmp[i];
            }
        }
        per_slot_stop_count[slot] = static_cast<uint8_t>(unique_n);
        return true;
    }

    bool is_host_only_stop(uint32_t slot) const noexcept {
        if (slot >= kStopTableSlots) return true;
        return (per_slot_stop_count[slot] & kStopFlagHostOnly) != 0u;
    }

    bool is_stop_token(uint32_t slot, uint32_t token_id) const noexcept {
        if (token_id < kStopTableVocabWords * 32u) {
            if ((global_eos_bitset[token_id >> 5] & (1u << (token_id & 31u))) != 0u) {
                return true;
            }
        }
        if (slot >= kStopTableSlots) return false;
        const uint32_t n = per_slot_stop_count[slot] & kStopCountMask;
        int32_t lo = 0;
        int32_t hi = static_cast<int32_t>(n) - 1;
        while (lo <= hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            const uint32_t v = per_slot_stop_sorted[slot][mid];
            if (v == token_id) return true;
            if (v < token_id) {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return false;
    }

    // Consume 1 emitted token against remaining_max_tokens[slot].
    // Returns true if max_tokens limit is now reached (0 overshoot).
    bool consume_token_check_limit(uint32_t slot) noexcept {
        if (slot >= kStopTableSlots) return false;
        int32_t rem = remaining_max_tokens[slot];
        if (rem < 0) return false;
        if (rem <= 1) {
            remaining_max_tokens[slot] = 0;
            return true;
        }
        remaining_max_tokens[slot] = rem - 1;
        return false;
    }
};

static_assert(sizeof(HybridGpuStopTable) == 24672u,
              "UP7-P5 HybridGpuStopTable must be exactly 24,672 B");
static_assert(std::is_standard_layout_v<HybridGpuStopTable>,
              "HybridGpuStopTable must be standard-layout for Metal shared buffers");

// ============================================================================
// 3. Unified Host-Only SoA QuarantineRing (+7.500 MiB delta @ 655,360 pages)
//    NO DirtyFreeList — hands fenced zero-pin pages to UP7-P7 unified allocator.
// ============================================================================
struct QuarantineFifoEntry {
    uint32_t phys_page = 0u;
    uint64_t retire_cb_seq = 0u;
};

class QuarantineRing {
public:
    QuarantineRing() = default;

    // Allocates host-only SoA arrays for `n_pages` (655,360 -> 7,864,320 B = +7.500 MiB exact!).
    bool init(uint32_t n_pages, uint32_t slab_shift = 17u) {
        if (n_pages == 0u || slab_shift >= 32u) return false;
        std::lock_guard<std::mutex> lk(fifo_mu_);
        n_pages_ = n_pages;
        slab_shift_ = slab_shift;
        async_commit_pin_ = std::make_unique<std::atomic<uint16_t>[]>(n_pages);
        io_pread_pin_     = std::make_unique<std::atomic<uint16_t>[]>(n_pages);
        retire_cb_seq_    = std::make_unique<std::atomic<uint64_t>[]>(n_pages);
        for (uint32_t p = 0u; p < n_pages; ++p) {
            async_commit_pin_[p].store(0u, std::memory_order_relaxed);
            io_pread_pin_[p].store(0u, std::memory_order_relaxed);
            retire_cb_seq_[p].store(0u, std::memory_order_relaxed);
        }
        for (uint32_t s = 0u; s < kQuarantineMaxSlabs; ++s) {
            slab_commit_pin_[s].store(0u, std::memory_order_relaxed);
            slab_io_inflight_[s].store(0u, std::memory_order_relaxed);
        }
        fifo_.assign(kQuarantineFifoCap, QuarantineFifoEntry{});
        fifo_head_ = 0u;
        fifo_tail_ = 0u;
        fifo_count_ = 0u;
        overflow_q_.clear();
        active_preads_.store(0u, std::memory_order_relaxed);
        pinned_commit_pages_.store(0u, std::memory_order_relaxed);
        pinned_io_pages_.store(0u, std::memory_order_relaxed);
        initialized_ = true;
        return true;
    }

    uint32_t page_count() const noexcept { return n_pages_; }
    uint64_t delta_bytes() const noexcept {
        return static_cast<uint64_t>(n_pages_) *
               (sizeof(uint16_t) + sizeof(uint16_t) + sizeof(uint64_t));
    }

    uint32_t slab_of(uint32_t phys_page) const noexcept {
        if (slab_shift_ == 0u) return 0u;
        const uint32_t s = phys_page >> slab_shift_;
        return (s < kQuarantineMaxSlabs) ? s : (kQuarantineMaxSlabs - 1u);
    }

    // Checked increment preventing uint16_t wraparound (fails closed at 0xFFFFu).
    bool pin_async_commit(uint32_t phys_page) noexcept {
        if (!initialized_ || phys_page >= n_pages_) return false;
        auto& cell = async_commit_pin_[phys_page];
        uint16_t cur = cell.load(std::memory_order_relaxed);
        while (true) {
            if (cur == std::numeric_limits<uint16_t>::max()) return false;
            if (cell.compare_exchange_weak(
                    cur, static_cast<uint16_t>(cur + 1u),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                if (cur == 0u) {
                    pinned_commit_pages_.fetch_add(1u, std::memory_order_acq_rel);
                }
                slab_commit_pin_[slab_of(phys_page)].fetch_add(1u, std::memory_order_acq_rel);
                return true;
            }
        }
    }

    bool unpin_async_commit(uint32_t phys_page) noexcept {
        if (!initialized_ || phys_page >= n_pages_) return false;
        auto& cell = async_commit_pin_[phys_page];
        uint16_t cur = cell.load(std::memory_order_relaxed);
        while (true) {
            if (cur == 0u) return false;
            if (cell.compare_exchange_weak(
                    cur, static_cast<uint16_t>(cur - 1u),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                slab_commit_pin_[slab_of(phys_page)].fetch_sub(1u, std::memory_order_acq_rel);
                if (cur == 1u) {
                    pinned_commit_pages_.fetch_sub(1u, std::memory_order_acq_rel);
                }
                return true;
            }
        }
    }

    bool pin_io_pread(uint32_t phys_page) noexcept {
        if (!initialized_ || phys_page >= n_pages_) return false;
        auto& cell = io_pread_pin_[phys_page];
        uint16_t cur = cell.load(std::memory_order_relaxed);
        while (true) {
            if (cur == std::numeric_limits<uint16_t>::max()) return false;
            if (cell.compare_exchange_weak(
                    cur, static_cast<uint16_t>(cur + 1u),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                if (cur == 0u) {
                    pinned_io_pages_.fetch_add(1u, std::memory_order_acq_rel);
                }
                slab_io_inflight_[slab_of(phys_page)].fetch_add(1u, std::memory_order_acq_rel);
                active_preads_.fetch_add(1u, std::memory_order_acq_rel);
                return true;
            }
        }
    }

    bool unpin_io_pread(uint32_t phys_page) noexcept {
        if (!initialized_ || phys_page >= n_pages_) return false;
        auto& cell = io_pread_pin_[phys_page];
        uint16_t cur = cell.load(std::memory_order_relaxed);
        while (true) {
            if (cur == 0u) return false;
            if (cell.compare_exchange_weak(
                    cur, static_cast<uint16_t>(cur - 1u),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                active_preads_.fetch_sub(1u, std::memory_order_acq_rel);
                slab_io_inflight_[slab_of(phys_page)].fetch_sub(1u, std::memory_order_acq_rel);
                if (cur == 1u) {
                    pinned_io_pages_.fetch_sub(1u, std::memory_order_acq_rel);
                }
                return true;
            }
        }
    }

    // C++20 UB-free atomic monotonic max(old, cb_seq) using compare_exchange_weak (acq_rel).
    void record_retire_cb_seq(uint32_t phys_page, uint64_t cb_seq) noexcept {
        if (!initialized_ || phys_page >= n_pages_) return;
        auto& cell = retire_cb_seq_[phys_page];
        uint64_t cur = cell.load(std::memory_order_acquire);
        while (cur < cb_seq) {
            if (cell.compare_exchange_weak(
                    cur, cb_seq,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        }
    }

    uint64_t get_retire_cb_seq(uint32_t phys_page) const noexcept {
        if (!initialized_ || phys_page >= n_pages_) return 0u;
        return retire_cb_seq_[phys_page].load(std::memory_order_acquire);
    }

    uint16_t get_async_commit_pin(uint32_t phys_page) const noexcept {
        if (!initialized_ || phys_page >= n_pages_) return 0u;
        return async_commit_pin_[phys_page].load(std::memory_order_acquire);
    }

    uint16_t get_io_pread_pin(uint32_t phys_page) const noexcept {
        if (!initialized_ || phys_page >= n_pages_) return 0u;
        return io_pread_pin_[phys_page].load(std::memory_order_acquire);
    }

    uint64_t slab_commit_pin(uint32_t slab_id) const noexcept {
        return (slab_id < kQuarantineMaxSlabs) ? slab_commit_pin_[slab_id].load(std::memory_order_acquire) : 0u;
    }

    uint64_t slab_io_inflight(uint32_t slab_id) const noexcept {
        return (slab_id < kQuarantineMaxSlabs) ? slab_io_inflight_[slab_id].load(std::memory_order_acquire) : 0u;
    }

    uint64_t active_preads() const noexcept {
        return active_preads_.load(std::memory_order_acquire);
    }

    // Read-Before-Write NVMe gate: background GC/compaction writers yield while any demand pread is active.
    bool writers_must_yield() const noexcept {
        return active_preads_.load(std::memory_order_acquire) > 0u;
    }

    uint64_t pinned_pages_total() const noexcept {
        return pinned_commit_pages_.load(std::memory_order_acquire) +
               pinned_io_pages_.load(std::memory_order_acquire);
    }

    uint64_t pinned_commit_pages() const noexcept {
        return pinned_commit_pages_.load(std::memory_order_acquire);
    }

    uint64_t pinned_io_pages() const noexcept {
        return pinned_io_pages_.load(std::memory_order_acquire);
    }

    // Unified can-free predicate matching formal/lean/V41Formal/StatePoolBounds.lean:
    //   live_rc == 0 && async_commit_pin == 0 && io_pread_pin == 0 && alloc_ev_seq >= retire_cb_seq[p]
    bool can_reclaim_page(uint32_t phys_page, uint32_t live_rc, uint64_t alloc_ev_seq) const noexcept {
        if (!initialized_ || phys_page >= n_pages_) return false;
        if (live_rc != 0u) return false;
        if (async_commit_pin_[phys_page].load(std::memory_order_acquire) != 0u) return false;
        if (io_pread_pin_[phys_page].load(std::memory_order_acquire) != 0u) return false;
        return alloc_ev_seq >= retire_cb_seq_[phys_page].load(std::memory_order_acquire);
    }

    // Enqueue a page whose live_rc just dropped to 0 into quarantine FIFO (never frees immediately!).
    void enqueue_retired(uint32_t phys_page, uint64_t cb_seq) {
        if (!initialized_ || phys_page >= n_pages_) return;
        record_retire_cb_seq(phys_page, cb_seq);
        const uint64_t eff_seq = get_retire_cb_seq(phys_page);
        std::lock_guard<std::mutex> lk(fifo_mu_);
        if (fifo_count_ < kQuarantineFifoCap) {
            fifo_[fifo_head_] = QuarantineFifoEntry{phys_page, eff_seq};
            fifo_head_ = (fifo_head_ + 1u) % kQuarantineFifoCap;
            ++fifo_count_;
        } else {
            overflow_q_.push_back(QuarantineFifoEntry{phys_page, eff_seq});
        }
    }

    // Drain all fenced & unpinned retired pages into `reclaimed_out` (for handoff to UP7-P7 allocator).
    // Pages that are still pinned or behind `alloc_ev_seq` stay quarantined.
    template <typename LiveRefFn>
    uint32_t drain_reclaimable(uint64_t alloc_ev_seq,
                               LiveRefFn&& get_live_rc,
                               std::vector<uint32_t>& reclaimed_out) {
        if (!initialized_) return 0u;
        uint32_t drained = 0u;
        std::lock_guard<std::mutex> lk(fifo_mu_);
        const uint32_t scan_n = fifo_count_;
        for (uint32_t i = 0u; i < scan_n; ++i) {
            const QuarantineFifoEntry ent = fifo_[fifo_tail_];
            fifo_tail_ = (fifo_tail_ + 1u) % kQuarantineFifoCap;
            --fifo_count_;
            if (can_reclaim_page(ent.phys_page, get_live_rc(ent.phys_page), alloc_ev_seq)) {
                reclaimed_out.push_back(ent.phys_page);
                ++drained;
            } else if (get_live_rc(ent.phys_page) == 0u) {
                // Keep quarantined until fence/pins clear
                fifo_[fifo_head_] = ent;
                fifo_head_ = (fifo_head_ + 1u) % kQuarantineFifoCap;
                ++fifo_count_;
            }
        }
        if (!overflow_q_.empty()) {
            const size_t ovf_n = overflow_q_.size();
            for (size_t i = 0u; i < ovf_n; ++i) {
                const QuarantineFifoEntry ent = overflow_q_.front();
                overflow_q_.pop_front();
                if (can_reclaim_page(ent.phys_page, get_live_rc(ent.phys_page), alloc_ev_seq)) {
                    reclaimed_out.push_back(ent.phys_page);
                    ++drained;
                } else if (get_live_rc(ent.phys_page) == 0u) {
                    if (fifo_count_ < kQuarantineFifoCap) {
                        fifo_[fifo_head_] = ent;
                        fifo_head_ = (fifo_head_ + 1u) % kQuarantineFifoCap;
                        ++fifo_count_;
                    } else {
                        overflow_q_.push_back(ent);
                    }
                }
            }
        }
        return drained;
    }

    size_t queued_count() const {
        std::lock_guard<std::mutex> lk(fifo_mu_);
        return static_cast<size_t>(fifo_count_) + overflow_q_.size();
    }

    // Mandatory CPU host-wait before POSIX pread() into UMA slabs (vllm#59768 guard, ZERO mx.*!).
    // Uses atomic fast-path first; falls back to caller-supplied listener waiter if behind target.
    template <typename WaitFn>
    bool wait_host_fence_before_pread(const std::vector<uint32_t>& phys_pages,
                                      std::atomic<uint64_t>& cached_alloc_ev,
                                      WaitFn&& event_listener_wait,
                                      uint64_t* target_out = nullptr) const {
        uint64_t target = 0u;
        for (uint32_t p : phys_pages) {
            target = std::max(target, get_retire_cb_seq(p));
        }
        if (target_out) *target_out = target;
        if (cached_alloc_ev.load(std::memory_order_acquire) >= target) {
            return true;
        }
        if (!event_listener_wait(target)) {
            return false;
        }
        uint64_t prev = cached_alloc_ev.load(std::memory_order_acquire);
        while (prev < target) {
            if (cached_alloc_ev.compare_exchange_weak(
                    prev, target, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        }
        return true;
    }

private:
    bool initialized_ = false;
    uint32_t n_pages_ = 0u;
    uint32_t slab_shift_ = 17u;

    // Host-only SoA arrays (+7.500 MiB delta @ 655,360 pages; 0 B GPU Set 24 growth!)
    std::unique_ptr<std::atomic<uint16_t>[]> async_commit_pin_;
    std::unique_ptr<std::atomic<uint16_t>[]> io_pread_pin_;
    std::unique_ptr<std::atomic<uint64_t>[]> retire_cb_seq_;

    // Cacheline-separated per-slab atomics (exact 128 B for 8 slabs!)
    alignas(64) std::array<std::atomic<uint64_t>, kQuarantineMaxSlabs> slab_commit_pin_{};
    alignas(64) std::array<std::atomic<uint64_t>, kQuarantineMaxSlabs> slab_io_inflight_{};
    std::atomic<uint64_t> active_preads_{0u};
    std::atomic<uint64_t> pinned_commit_pages_{0u};
    std::atomic<uint64_t> pinned_io_pages_{0u};

    mutable std::mutex fifo_mu_;
    std::vector<QuarantineFifoEntry> fifo_;
    uint32_t fifo_head_ = 0u;
    uint32_t fifo_tail_ = 0u;
    uint32_t fifo_count_ = 0u;
    std::deque<QuarantineFifoEntry> overflow_q_;
};

// ============================================================================
// 4. ShadowSlotFsm: O(1) Swap-and-Pop Detach, Partitioned 64-Slot Pool,
//    Case-C alloc_ev >= frozen_cb Gate, Reader TTL/Pressure Escape Hatch &
//    PRE_STAGING -> READY_TO_ADMIT FSM
// ============================================================================
struct ShadowSlotEntry {
    SlotLifecycleState state = SlotLifecycleState::kFree;
    uint64_t gen = 1u;
    uint64_t fence_cb_seq = 0u;
    uint64_t frozen_cb_seq = 0u;
    uint32_t reader_refs = 0u;
    uint64_t reader_ttl_step = 0u;
    uint32_t active_idx = UINT32_MAX; // Index into active_slots_ for O(1) swap-and-pop detach!
    bool     reader_cancel_requested = false; // Cooperative cancel flag (zero reader UAF!)
    bool     needs_delta_rollback = false; // Case 2b CPU-only stop_strings/prefix save
    std::vector<uint32_t> pages; // Unique deduplicated physical pages owned/pinned by this shadow slot
};

class ShadowSlotFsm {
public:
    ShadowSlotFsm(uint32_t max_slots = kDefaultRuntimeMaxSlots,
                  uint32_t b_active_max = kDefaultActiveMaxB,
                  uint32_t s_frozen_max = kDefaultFrozenMax,
                  uint32_t s_prestage_max = kDefaultPrestageMax,
                  uint32_t s_drain_reserve = kDefaultDrainReserve)
        : max_slots_(max_slots),
          b_active_max_(b_active_max),
          s_frozen_max_(s_frozen_max),
          s_prestage_max_(s_prestage_max),
          s_drain_reserve_(s_drain_reserve),
          slots_(max_slots) {
        free_list_.reserve(max_slots);
        for (uint32_t i = 0u; i < max_slots; ++i) {
            free_list_.push_back(max_slots - 1u - i);
        }
        active_list_.reserve(b_active_max);
    }

    uint32_t max_slots() const noexcept { return max_slots_; }
    uint32_t active_count() const noexcept { return static_cast<uint32_t>(active_list_.size()); }
    uint32_t frozen_count() const noexcept { return frozen_count_; }
    uint32_t prestage_count() const noexcept { return prestage_count_; }
    uint32_t ready_count() const noexcept { return ready_count_; }
    uint32_t drain_count() const noexcept { return drain_count_; }
    uint32_t free_count() const noexcept { return static_cast<uint32_t>(free_list_.size()); }
    uint32_t s_frozen_max() const noexcept { return s_frozen_max_; }
    uint32_t s_prestage_max() const noexcept { return s_prestage_max_; }
    uint32_t s_drain_reserve() const noexcept { return s_drain_reserve_; }

    const ShadowSlotEntry& slot(uint32_t id) const { return slots_.at(id); }

    int32_t acquire_active() {
        if (active_list_.size() >= b_active_max_ || free_list_.empty()) return -1;
        const uint32_t id = free_list_.back();
        free_list_.pop_back();
        ShadowSlotEntry& e = slots_[id];
        e.state = SlotLifecycleState::kActive;
        e.gen++;
        e.fence_cb_seq = 0u;
        e.frozen_cb_seq = 0u;
        e.reader_refs = 0u;
        e.reader_ttl_step = 0u;
        e.reader_cancel_requested = false;
        e.needs_delta_rollback = false;
        e.pages.clear();
        e.active_idx = static_cast<uint32_t>(active_list_.size());
        active_list_.push_back(id);
        return static_cast<int32_t>(id);
    }

    // FIXABLE-02: Single-source-of-truth sync helpers for StatePoolManager::allocate_slot / free_slot / ensure_slot_active
    bool claim_active_slot(uint32_t id) {
        if (id >= max_slots_ || slots_[id].state != SlotLifecycleState::kFree) return false;
        if (active_list_.size() >= b_active_max_) return false;
        auto it = std::find(free_list_.begin(), free_list_.end(), id);
        if (it == free_list_.end()) return false;
        *it = free_list_.back();
        free_list_.pop_back();
        ShadowSlotEntry& e = slots_[id];
        e.state = SlotLifecycleState::kActive;
        e.gen++;
        e.fence_cb_seq = 0u;
        e.frozen_cb_seq = 0u;
        e.reader_refs = 0u;
        e.reader_ttl_step = 0u;
        e.reader_cancel_requested = false;
        e.needs_delta_rollback = false;
        e.pages.clear();
        e.active_idx = static_cast<uint32_t>(active_list_.size());
        active_list_.push_back(id);
        return true;
    }

    bool release_active_to_free(uint32_t id) noexcept {
        if (id >= max_slots_ || slots_[id].state != SlotLifecycleState::kActive) return false;
        ShadowSlotEntry& e = slots_[id];
        const uint32_t idx = e.active_idx;
        if (idx < active_list_.size()) {
            const uint32_t last_id = active_list_.back();
            active_list_.pop_back();
            if (idx < active_list_.size()) {
                active_list_[idx] = last_id;
                slots_[last_id].active_idx = idx;
            }
        }
        e.active_idx = UINT32_MAX;
        e.state = SlotLifecycleState::kFree;
        e.gen++;
        e.fence_cb_seq = 0u;
        e.frozen_cb_seq = 0u;
        e.reader_refs = 0u;
        e.reader_ttl_step = 0u;
        e.reader_cancel_requested = false;
        e.needs_delta_rollback = false;
        e.pages.clear();
        free_list_.push_back(id);
        return true;
    }

    // O(1) swap-and-pop removal from active_list_ -> FROZEN_COMMITTING (or DRAINING_TO_FREE if pmax==0 or cap hit).
    // Returns resulting lifecycle state (kFree on invalid slot).
    SlotLifecycleState detach_active_swap_pop(uint32_t id,
                                              uint64_t current_cb_seq,
                                              bool wants_async_persist,
                                              bool needs_delta_rollback,
                                              double avail_clean_gib,
                                              uint64_t current_pinned_pages,
                                              std::vector<uint32_t> unique_pages,
                                              QuarantineRing* qring) {
        if (id >= max_slots_ || slots_[id].state != SlotLifecycleState::kActive) {
            return SlotLifecycleState::kFree;
        }
        ShadowSlotEntry& e = slots_[id];
        // O(1) swap-and-pop from active_list_
        const uint32_t idx = e.active_idx;
        const uint32_t last_id = active_list_.back();
        active_list_.pop_back();
        if (idx < active_list_.size()) {
            active_list_[idx] = last_id;
            slots_[last_id].active_idx = idx;
        }
        e.active_idx = UINT32_MAX;
        e.needs_delta_rollback = needs_delta_rollback;
        e.frozen_cb_seq = current_cb_seq;
        e.fence_cb_seq = current_cb_seq;
        e.pages = std::move(unique_pages);

        const uint32_t p_pin_max = compute_p_pin_max_pages(avail_clean_gib);
        const bool can_freeze = wants_async_persist &&
                                !needs_delta_rollback &&
                                (frozen_count_ < s_frozen_max_) &&
                                (p_pin_max > 0u) &&
                                (current_pinned_pages + e.pages.size() <= p_pin_max);
        if (can_freeze) {
            bool all_pinned = true;
            if (qring) {
                for (size_t i = 0u; i < e.pages.size(); ++i) {
                    if (!qring->pin_async_commit(e.pages[i])) {
                        for (size_t j = 0u; j < i; ++j) {
                            (void)qring->unpin_async_commit(e.pages[j]);
                        }
                        all_pinned = false;
                        break;
                    }
                }
            }
            if (all_pinned) {
                e.state = SlotLifecycleState::kFrozenCommitting;
                ++frozen_count_;
                return e.state;
            }
        }
        // Fallback: DRAINING_TO_FREE(fence = current_cb_seq) — zero UAF, zero livelock!
        e.state = SlotLifecycleState::kDrainingToFree;
        ++drain_count_;
        return e.state;
    }

    // Case-C reader attach gate: strictly requires alloc_ev_seq >= frozen_cb_seq (zero torn reads!).
    bool attach_case_c_reader(uint32_t id,
                              uint64_t alloc_ev_seq,
                              uint64_t cur_step,
                              uint32_t ttl_steps = kDefaultReaderMaxTtl) noexcept {
        if (id >= max_slots_) return false;
        ShadowSlotEntry& e = slots_[id];
        if (e.state != SlotLifecycleState::kFrozenCommitting) return false;
        if (e.reader_cancel_requested) return false;
        if (alloc_ev_seq < e.frozen_cb_seq) return false;
        if (e.reader_refs == std::numeric_limits<uint32_t>::max()) return false;
        e.reader_refs++;
        e.reader_ttl_step = cur_step + static_cast<uint64_t>(ttl_steps);
        return true;
    }

    bool detach_case_c_reader(uint32_t id) noexcept {
        if (id >= max_slots_) return false;
        ShadowSlotEntry& e = slots_[id];
        if (e.reader_refs == 0u) return false;
        e.reader_refs--;
        if (e.reader_refs == 0u) {
            e.reader_ttl_step = 0u;
            e.reader_cancel_requested = false;
        }
        return true;
    }

    bool is_reader_cancel_requested(uint32_t id) const noexcept {
        if (id >= max_slots_) return false;
        return slots_[id].reader_cancel_requested;
    }

    // FIXABLE-06: Cooperative Reader TTL / memory-pressure cancel flag (ZERO UAF!).
    // Never zeroes reader_refs out from under an active reader; blocks NEW attaches and
    // marks reader_cancel_requested=true so active readers ack via detach_case_c_reader().
    uint32_t expire_readers_for_pressure_or_ttl(uint64_t cur_step, double avail_clean_gib) noexcept {
        const bool low_pressure = (compute_p_pin_max_pages(avail_clean_gib) == 0u);
        uint32_t flagged = 0u;
        for (uint32_t i = 0u; i < max_slots_; ++i) {
            ShadowSlotEntry& e = slots_[i];
            if (e.state == SlotLifecycleState::kFrozenCommitting && e.reader_refs > 0u) {
                if ((low_pressure || cur_step >= e.reader_ttl_step) && !e.reader_cancel_requested) {
                    e.reader_cancel_requested = true;
                    ++flagged;
                }
            }
        }
        return flagged;
    }

    // Transition FROZEN_COMMITTING -> DRAINING_TO_FREE when worker completes or pressure forces drop.
    bool release_frozen_to_draining(uint32_t id, uint64_t cur_cb_seq, QuarantineRing* qring) {
        if (id >= max_slots_) return false;
        ShadowSlotEntry& e = slots_[id];
        if (e.state != SlotLifecycleState::kFrozenCommitting || e.reader_refs > 0u) {
            return false;
        }
        if (qring) {
            for (uint32_t p : e.pages) {
                (void)qring->unpin_async_commit(p);
                qring->record_retire_cb_seq(p, std::max(cur_cb_seq, e.frozen_cb_seq));
            }
        }
        --frozen_count_;
        e.state = SlotLifecycleState::kDrainingToFree;
        e.fence_cb_seq = std::max(cur_cb_seq, e.frozen_cb_seq);
        ++drain_count_;
        return true;
    }

    // Reserve shadow slot in PRE_STAGING (bounded by s_prestage_max_) & pin pages with io_pread_pin.
    int32_t begin_pre_staging(const std::vector<uint32_t>& target_pages, QuarantineRing* qring) {
        if (prestage_count_ >= s_prestage_max_ || free_list_.empty()) return -1;
        if (qring) {
            for (size_t i = 0u; i < target_pages.size(); ++i) {
                if (!qring->pin_io_pread(target_pages[i])) {
                    for (size_t j = 0u; j < i; ++j) {
                        (void)qring->unpin_io_pread(target_pages[j]);
                    }
                    return -1;
                }
            }
        }
        const uint32_t id = free_list_.back();
        free_list_.pop_back();
        ShadowSlotEntry& e = slots_[id];
        e.state = SlotLifecycleState::kPreStaging;
        e.gen++;
        e.pages = target_pages;
        e.reader_refs = 0u;
        e.needs_delta_rollback = false;
        ++prestage_count_;
        return static_cast<int32_t>(id);
    }

    // PRE_STAGING -> READY_TO_ADMIT (unpins io_pread_pin ONLY after CPU host-wait + pread + CRC32CX complete).
    bool mark_ready_to_admit(uint32_t id, QuarantineRing* qring) noexcept {
        if (id >= max_slots_ || slots_[id].state != SlotLifecycleState::kPreStaging) return false;
        ShadowSlotEntry& e = slots_[id];
        if (qring) {
            for (uint32_t p : e.pages) {
                (void)qring->unpin_io_pread(p);
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
        --prestage_count_;
        e.state = SlotLifecycleState::kReadyToAdmit;
        ++ready_count_;
        return true;
    }

    // READY_TO_ADMIT -> ACTIVE (GPU control thread pops bundle for next uncommitted CB).
    bool promote_ready_to_active(uint32_t id) {
        if (id >= max_slots_ || slots_[id].state != SlotLifecycleState::kReadyToAdmit) return false;
        if (active_list_.size() >= b_active_max_) return false;
        ShadowSlotEntry& e = slots_[id];
        --ready_count_;
        e.state = SlotLifecycleState::kActive;
        e.active_idx = static_cast<uint32_t>(active_list_.size());
        active_list_.push_back(id);
        return true;
    }

    // Abort PRE_STAGING on fence timeout / CRC mismatch (fails closed to kFree!).
    bool abort_pre_staging(uint32_t id, QuarantineRing* qring) {
        if (id >= max_slots_ || slots_[id].state != SlotLifecycleState::kPreStaging) return false;
        ShadowSlotEntry& e = slots_[id];
        if (qring) {
            for (uint32_t p : e.pages) {
                (void)qring->unpin_io_pread(p);
            }
        }
        --prestage_count_;
        e.state = SlotLifecycleState::kFree;
        e.gen++;
        e.pages.clear();
        free_list_.push_back(id);
        return true;
    }

    // Complete DRAINING_TO_FREE strictly once alloc_ev_seq >= fence_cb_seq!
    uint32_t reclaim_drained_slots(uint64_t alloc_ev_seq, std::vector<uint32_t>* completed_ids_out = nullptr) {
        uint32_t reclaimed = 0u;
        for (uint32_t i = 0u; i < max_slots_; ++i) {
            ShadowSlotEntry& e = slots_[i];
            if (e.state == SlotLifecycleState::kDrainingToFree && alloc_ev_seq >= e.fence_cb_seq) {
                e.state = SlotLifecycleState::kFree;
                e.gen++;
                e.fence_cb_seq = 0u;
                e.frozen_cb_seq = 0u;
                e.needs_delta_rollback = false;
                e.pages.clear();
                --drain_count_;
                free_list_.push_back(i);
                if (completed_ids_out) completed_ids_out->push_back(i);
                ++reclaimed;
            }
        }
        return reclaimed;
    }

    bool conservation_ok() const noexcept {
        return (active_count() + frozen_count_ + prestage_count_ + ready_count_ + drain_count_ + free_count()) ==
               max_slots_;
    }

private:
    uint32_t max_slots_;
    uint32_t b_active_max_;
    uint32_t s_frozen_max_;
    uint32_t s_prestage_max_;
    uint32_t s_drain_reserve_;
    uint32_t frozen_count_ = 0u;
    uint32_t prestage_count_ = 0u;
    uint32_t ready_count_ = 0u;
    uint32_t drain_count_ = 0u;
    std::vector<ShadowSlotEntry> slots_;
    std::vector<uint32_t> free_list_;
    std::vector<uint32_t> active_list_;
};

// ============================================================================
// 5. Pure-POSIX UMA Persist Worker Pool (ZERO mx.* / ZERO GIL / ZERO Metal calls!)
//    Executes detached FROZEN_COMMITTING snapshot writes & callbacks off the engine thread.
// ============================================================================
class PosixUmaPersistPool {
public:
    using TaskFn = std::function<void()>;

    PosixUmaPersistPool() = default;
    ~PosixUmaPersistPool() { stop(); }

    PosixUmaPersistPool(const PosixUmaPersistPool&) = delete;
    PosixUmaPersistPool& operator=(const PosixUmaPersistPool&) = delete;

    void start(size_t num_workers = 2u) {
        std::lock_guard<std::mutex> lk(mu_);
        if (running_) return;
        running_ = true;
        stopping_ = false;
        const size_t n = std::max<size_t>(1u, std::min<size_t>(num_workers, 8u));
        workers_.reserve(n);
        for (size_t i = 0u; i < n; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) return;
            stopping_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        std::lock_guard<std::mutex> lk(mu_);
        running_ = false;
        stopping_ = false;
    }

    bool submit(TaskFn fn) {
        if (!fn) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_ || stopping_) return false;
            tasks_.push(std::move(fn));
        }
        cv_.notify_one();
        return true;
    }

    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        idle_cv_.wait(lk, [this]() { return tasks_.empty() && inflight_ == 0u; });
    }

    uint64_t completed_tasks() const noexcept {
        return completed_.load(std::memory_order_acquire);
    }

private:
    void worker_loop() {
        while (true) {
            TaskFn task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stopping_ || !tasks_.empty(); });
                if (stopping_ && tasks_.empty()) {
                    return;
                }
                task = std::move(tasks_.front());
                tasks_.pop();
                ++inflight_;
            }
            task();
            completed_.fetch_add(1u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu_);
                --inflight_;
                if (tasks_.empty() && inflight_ == 0u) {
                    idle_cv_.notify_all();
                }
            }
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::queue<TaskFn> tasks_;
    std::vector<std::thread> workers_;
    size_t inflight_ = 0u;
    bool running_ = false;
    bool stopping_ = false;
    std::atomic<uint64_t> completed_{0u};
};

} // namespace omlx::v41
