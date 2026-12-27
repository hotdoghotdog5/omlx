// SPDX-License-Identifier: MIT
// Pillar 2: Canonical BatchedV41StatePool Manager Implementation
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 + C++20/ObjC++ (-Wall -Wextra -Werror)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "state_pool.h"
#include "admission_limit.hpp"
#include "quarantine_ring.h"
#include "slab_allocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace omlx::v41 {

namespace {

// Process-lifetime quarantine for GPU buffers/sets when q4 drain times out during shutdown,
// preventing mid-flight munmap / IOGPUMetal4CommandQueue.mm:360 aborts.
std::mutex& statepool_quarantine_mu() {
    static auto* m = new std::mutex();
    return *m;
}
std::vector<id>& statepool_quarantine_objs() {
    static auto* objs = new std::vector<id>();
    return *objs;
}
void quarantine_metal_obj(id obj) {
    if (!obj) return;
    std::lock_guard<std::mutex> lk(statepool_quarantine_mu());
    statepool_quarantine_objs().push_back(obj);
}

void teardown_residency_set(id<MTLResidencySet> rs) {
    if (!rs) return;
    [rs endResidency];
    [rs removeAllAllocations];
    [rs commit];
}

} // namespace

struct StatePoolManager::Impl {
    id<MTLDevice> device = nil;

    // Set 23: Fixed BatchedV41StatePool Residency Set (STRICTLY <= 0.725 GiB, constant even at 4M+ Hybrid pages!)
    id<MTLBuffer> bAbi          = nil;
    id<MTLBuffer> bSlotPos      = nil;
    id<MTLBuffer> bSlotFlags    = nil;
    id<MTLBuffer> bEngramHist   = nil;
    id<MTLBuffer> bWinRing      = nil;
    id<MTLBuffer> bPageTable    = nil;
    id<MTLBuffer> bPartialKv    = nil;
    id<MTLBuffer> bPartialGate  = nil;
    id<MTLBuffer> bPrevTop512   = nil; // UP3-P5/P2: [4][256][512] int32 = 2.000 MiB inside Set 23!
    id<MTLResidencySet> rsStatePool = nil;

    // Set 20..21+: Multi-slab KV Page Pool (STRICTLY 1 MTLResidencySet per slab <= 23 GiB/set #4211!)
    std::vector<id<MTLBuffer>>       kvSlabs;
    std::vector<id<MTLResidencySet>> rsKvSlabs;

    // Set 22+: Multi-slab Idx Page Pool (STRICTLY 1 MTLResidencySet per slab <= 23 GiB/set #4211, paired 1:1 with KV!)
    std::vector<id<MTLBuffer>>       idxSlabs;
    std::vector<id<MTLResidencySet>> rsIdxSlabs;

    // UP4-P6: Off-queue pre-wired SpareKvSlab (0 q4 slots until promoted; capped at active + has_spare < 5u!)
    id<MTLBuffer>                    spareKvSlab = nil;
    id<MTLBuffer>                    spareIdxSlab = nil;
    bool                             has_spare_slab = false;
    bool                             growing_kv_slab = false;
    uint64_t                         lazy_freed_pages = 0ULL;
    std::array<int32_t, kMaxBatch>   cpu_slot_pos_mirror{};

    // Set 24: Decode Scratch + Dynamic Page Refcount (scales safely to 4M+ Hybrid SSD pages without breaching Set 23!)
    id<MTLBuffer> bPageRefcount = nil;
    id<MTLBuffer> bTopkIdx      = nil;
    id<MTLBuffer> bCandidates   = nil;
    id<MTLBuffer> bPartO        = nil;
    id<MTLBuffer> bPartM        = nil;
    id<MTLBuffer> bPartL        = nil;
    id<MTLResidencySet> rsScratch = nil;

    BatchedV41StatePool abi{};
    StatePoolConfig     cfg{};
    StatePoolMetrics    metrics{};

    mutable std::mutex                     mu;
    // UP3-P2 (RT2-D5-07): Explicit slab_grow_mu_ (shared for snapshot capture, unique for slab growth/teardown;
    // NEVER held across pwrite/fsync!).
    mutable std::shared_mutex              slab_grow_mu_;
    uint64_t                               idx_slab_gen_ = 0ULL;
    std::array<bool, kMaxBatch>            slot_active{};
    std::array<uint64_t, kMaxBatch>        slot_gen{};
    std::array<bool, kMaxBatch>            slot_draining{};
    // NP-7 (RT1-D5-17): Hardened FlowPrefill Layered Prefill state per slot
    std::array<uint8_t, kMaxBatch>         in_flight_layer_cursor{};
    std::array<uint8_t, kMaxBatch>         slot_is_layered_dirty{};
    std::atomic<uint32_t>                  paused_layered_count{0u};
    std::array<LayerKvStage, kNumLayers>   layer_stages{};
    // UP3-P2: 4-state FSM (LIVE / DIRTY_FREE / ZEROING / CLEAN_FREE) + freed_ev_val[p]
    std::vector<int32_t>                   kv_free_list;    // CLEAN_FREE list (zeroed)
    std::vector<int32_t>                   dirty_free_list; // DIRTY_FREE list (unzeroed, ready for DMA nozero)
    std::vector<int32_t>                   free_pos_idx;    // O(1) index into kv_free_list or dirty_free_list (-1 if not free)
    std::vector<KvPageFsmState>            page_fsm;
    std::vector<uint64_t>                  freed_ev_val;
    uint64_t                               last_submitted_q4_ev_val = 0ULL;
    std::function<uint64_t()>              signaled_q4_ev_query;

    // UP3-P2: Elastic Movable-Boundary Two-Zone metadata
    std::array<uint8_t, kTwoZoneMaxSlots>      slot_occ_cnt{};
    std::array<uint8_t, kTwoZoneMaxSlots>      slot_zone{};
    std::array<uint64_t, kTwoZoneBitsetWords>  free_32pg_bitset{};
    uint32_t                                   tail_borrowed_pages = 0u;
    uint32_t                                   bg_pinned_pages = 0u;
    uint32_t                                   evictable_cache_pages = 0u;
    std::vector<uint32_t>                      saver_pin_counts;
    std::function<uint32_t(uint32_t, bool)>    lru_evict_cb;

    GpuDrainCallback                       gpu_drain_cb;
    bool initialized = false;

    // ReservationFCFS + 90% watermark + Easy Backfill state
    std::deque<KvReservationEntry>         reservation_queue;
    std::unordered_map<uint64_t, uint32_t> active_reservations;
    uint32_t                               reserved_pages_total = 0u;
    uint32_t                               backfills_ahead_of_head = 0u;
    bool                                   in_hysteresis_pause = false;

    // Per-CB-slot SPSC GPU -> CPU async freed-pages rings [3] x 8192 (NP-1, placed in Set 24 persistent_step)
    std::array<V41GpuFreedPagesRingHeader*, kFreedPagesRingSlots> freed_ring_hdrs{};
    std::array<V41FreedPageEntry*, kFreedPagesRingSlots>          freed_ring_entries{};
    std::array<uint64_t, kFreedPagesRingSlots>                    freed_ring_gpu_addrs{};
    std::array<uint64_t, kFreedPagesRingSlots>                    freed_ring_signal_seq{};
    uint32_t                                                      freed_ring_count = 0u;
    uint64_t                                                      pin_wait_timeout_ms = 10000ULL;

    // UP7-P5: Unified host-only SoA QuarantineRing, ShadowSlotFsm, 24,672 B HybridGpuStopTable,
    // and Pure-POSIX UMA persist pool.
    QuarantineRing      qring;
    ShadowSlotFsm       slot_fsm;
    HybridGpuStopTable  stop_table_storage{};
    PosixUmaPersistPool persist_pool_storage;
    std::atomic<uint64_t> submitted_cb_seq{0u};
    std::atomic<uint64_t> cached_alloc_ev_seq{0u};
    double              avail_clean_gib = 32.0;

    // UP7-P7: Host-side per-slab 3-domain pin counters, order=5 buddy allocators, and per-page metadata.
    using Q4FenceCaptureCallback = std::function<Q4FenceToken()>;
    using Q4FenceWaitCallback    = std::function<bool(const Q4FenceToken&, uint64_t, std::string&)>;
    Q4FenceCaptureCallback                                       q4_fence_capture_cb;
    Q4FenceWaitCallback                                          q4_fence_wait_cb;
    bool                                                         tail_zero_on_release = true;
    uint64_t                                                     compaction_epoch_val = 0ULL;
    std::array<SlabPinCounters, kMaxTrackedSlabs>                slab_pins{};
    std::array<SlabState, kMaxTrackedSlabs>                      slab_states{};
    std::array<CompactionBackoffState, kMaxTrackedSlabs>         compaction_backoff{};
    std::vector<SlabBuddyAllocator>                              slab_allocators;
    uint32_t                                                     total_free_pages = 0u;
    std::vector<uint32_t>                                        page_gen_vec;
    std::vector<uint8_t>                                         page_flags_vec;
    std::array<std::array<uint32_t, kMaxBatch>, kNumKvSrcLayers> max_lp{};

    static constexpr uint32_t kSlotFlagStopped_          = (1u << 3);
    static constexpr uint32_t kSlotFlagPreStaging_       = (1u << 4);
    static constexpr uint32_t kSlotFlagFrozenCommitting_ = (1u << 5);
    static constexpr uint32_t kSlotFlagDrainingToFree_   = (1u << 6);
    static constexpr uint32_t kSlotFlagReadyToAdmit_     = (1u << 7);

    // UP6-P8: Atomic reclaimable GPU pin counter (breaks Level 4 -> Level 1 deadlock!)
    std::atomic<uint32_t>                  reclaimable_gpu_pin_pages{0u};
    std::shared_ptr<std::atomic<bool>>     alive_flag = std::make_shared<std::atomic<bool>>(true);

    // UP6-P8: Async v41_p1_zero_freed_pages queue & signal timeline
    bool                                   async_zero_enabled = false;
    std::atomic<uint64_t>                  last_submitted_q4_signal_val{0ULL};
    std::atomic<uint64_t>                  completed_q4_signal_val{0ULL};
    std::deque<PendingZeroPage>            pending_zero_pages;
    struct InFlightZeroBatch {
        uint64_t signal_val = 0ULL;
        std::vector<uint32_t> phys_pages;
    };
    std::deque<InFlightZeroBatch>          zero_in_flight_batches;
    uint64_t                               zero_in_flight_pages_count = 0ULL;

    bool drain_in_flight_gpu(std::string* err_out = nullptr) const {
        GpuDrainCallback cb;
        {
            std::lock_guard<std::mutex> lk(mu);
            cb = gpu_drain_cb;
        }
        if (!cb) return true;
        std::string local_err;
        if (!cb(local_err)) {
            if (err_out) *err_out = local_err;
            return false;
        }
        return true;
    }

    // Release `mu` across the blocking GPU drain callback so callbacks never deadlock,
    // with an RAII relock guard guaranteeing `mu` is re-acquired even if `cb` throws!
    bool drain_in_flight_gpu_unlocked(std::unique_lock<std::mutex>& lk, std::string* err_out = nullptr) {
        GpuDrainCallback cb = gpu_drain_cb;
        const uint64_t sub_before = last_submitted_q4_signal_val.load(std::memory_order_acquire);
        if (!cb) {
            uint64_t cur_done = completed_q4_signal_val.load(std::memory_order_acquire);
            while (sub_before > cur_done &&
                   !completed_q4_signal_val.compare_exchange_weak(
                       cur_done, sub_before, std::memory_order_acq_rel, std::memory_order_acquire)) {}
            return true;
        }
        struct RelockGuard {
            std::unique_lock<std::mutex>& lock;
            ~RelockGuard() {
                if (!lock.owns_lock()) lock.lock();
            }
        } relock{lk};
        lk.unlock();
        std::string local_err;
        const bool ok = cb(local_err);
        lk.lock();
        if (ok) {
            // S-0232#3: Advance completed_q4_signal_val after a full GPU drain so retired
            // pending_zero_pages & in-flight zero batches can be reclaimed immediately!
            uint64_t cur_done = completed_q4_signal_val.load(std::memory_order_acquire);
            while (sub_before > cur_done &&
                   !completed_q4_signal_val.compare_exchange_weak(
                       cur_done, sub_before, std::memory_order_acq_rel, std::memory_order_acquire)) {}
        }
        if (!ok && err_out) *err_out = local_err;
        return ok;
    }

    int32_t*  slot_pos_locked() const noexcept       { return static_cast<int32_t*>(bSlotPos.contents); }
    uint32_t* slot_flags_locked() const noexcept     { return static_cast<uint32_t*>(bSlotFlags.contents); }
    int64_t*  engram_hist_locked() const noexcept    { return static_cast<int64_t*>(bEngramHist.contents); }
    uint8_t*  win_ring_locked() const noexcept       { return static_cast<uint8_t*>(bWinRing.contents); }
    int32_t*  page_table_locked() const noexcept     { return static_cast<int32_t*>(bPageTable.contents); }
    float*    partial_kv_locked() const noexcept     { return static_cast<float*>(bPartialKv.contents); }
    float*    partial_gate_locked() const noexcept   { return static_cast<float*>(bPartialGate.contents); }
    uint32_t* page_refcount_locked() const noexcept  { return static_cast<uint32_t*>(bPageRefcount.contents); }

    uint8_t* kv_page_ptr_locked(int32_t phys_page) const noexcept {
        if (!initialized || phys_page < 0 || static_cast<uint32_t>(phys_page) >= abi.n_kv_pages_cap) return nullptr;
        const uint32_t p = static_cast<uint32_t>(phys_page);
        const uint32_t slab_idx = (abi.kv_slab_shift > 0u) ? (p >> abi.kv_slab_shift) : 0u;
        const uint32_t pg_in_slb = (abi.kv_slab_shift > 0u) ? (p & abi.kv_slab_mask) : p;
        if (slab_idx >= kvSlabs.size()) return nullptr;
        return static_cast<uint8_t*>(kvSlabs[slab_idx].contents) +
               static_cast<size_t>(pg_in_slb) * kPageRows * abi.comp_row_bytes;
    }

    uint8_t* idx_page_ptr_locked(int32_t phys_page) const noexcept {
        if (!initialized || phys_page < 0 || static_cast<uint32_t>(phys_page) >= abi.n_idx_pages_cap) return nullptr;
        const uint32_t p = static_cast<uint32_t>(phys_page);
        const uint32_t slab_idx = (abi.idx_slab_shift > 0u) ? (p >> abi.idx_slab_shift) : 0u;
        const uint32_t pg_in_slb = (abi.idx_slab_shift > 0u) ? (p & abi.idx_slab_mask) : p;
        if (slab_idx >= idxSlabs.size()) return nullptr;
        return static_cast<uint8_t*>(idxSlabs[slab_idx].contents) +
               static_cast<size_t>(pg_in_slb) * kPageRows * abi.idx_row_bytes;
    }

    uint32_t kv_page_refcount_locked(int32_t phys_page) const noexcept {
        if (!initialized || phys_page < 0 || static_cast<uint32_t>(phys_page) >= abi.n_max_ref_pages) return 0u;
        return page_refcount_locked()[phys_page];
    }

    uint64_t current_signaled_ev_locked() const noexcept {
        return signaled_q4_ev_query ? signaled_q4_ev_query() : UINT64_MAX;
    }

    size_t total_free_pages_locked() const noexcept {
        return kv_free_list.size() + dirty_free_list.size();
    }

    uint32_t eff_max_batch() const noexcept {
        return effective_max_batch(abi.max_batch);
    }

    void recompute_total_free_pages_locked() noexcept {
        uint32_t sum = 0u;
        for (uint32_t s = 0u; s < static_cast<uint32_t>(slab_allocators.size()); ++s) {
            if (s < kMaxTrackedSlabs && slab_states[s] != SlabState::kSlabActive) continue;
            sum += slab_allocators[s].free_pages();
        }
        total_free_pages = sum;
    }

    uint32_t slab_index_for_page_locked(int32_t phys_page) const noexcept {
        if (phys_page < 0) return UINT32_MAX;
        const uint32_t p = static_cast<uint32_t>(phys_page);
        return (abi.kv_slab_shift > 0u) ? (p >> abi.kv_slab_shift) : 0u;
    }

    uint32_t local_page_for_slab_locked(int32_t phys_page) const noexcept {
        const uint32_t p = static_cast<uint32_t>(phys_page);
        return (abi.kv_slab_shift > 0u) ? (p & abi.kv_slab_mask) : p;
    }

    int32_t global_page_for_slab_locked(uint32_t slab_idx, uint32_t local_p) const noexcept {
        if (abi.kv_slab_shift > 0u) {
            return static_cast<int32_t>((slab_idx << abi.kv_slab_shift) + local_p);
        }
        return static_cast<int32_t>(local_p);
    }

    uint32_t slab_free_pages_locked(uint32_t slab_idx) const noexcept {
        if (slab_idx >= slab_allocators.size()) return 0u;
        return slab_allocators[slab_idx].free_pages();
    }

    void bump_page_gen_locked(int32_t phys_page) noexcept {
        if (phys_page >= 0 && static_cast<size_t>(phys_page) < page_gen_vec.size()) {
            page_gen_vec[static_cast<size_t>(phys_page)] += 1u;
        }
    }

    void update_max_lp_locked(uint32_t kv_src_idx, uint16_t slot_id, uint32_t lp, int32_t phys_page) noexcept {
        if (kv_src_idx >= kNumKvSrcLayers || slot_id >= kMaxBatch) return;
        uint32_t& cur = max_lp[kv_src_idx][slot_id];
        if (phys_page >= 0) {
            if (lp + 1u > cur) cur = lp + 1u;
        } else if (lp + 1u == cur) {
            const int32_t* row = page_table_locked() + page_table_offset(kv_src_idx, slot_id, 0u, eff_max_batch());
            uint32_t nc = cur;
            while (nc > 0u && row[nc - 1u] < 0) --nc;
            cur = nc;
        }
    }

    int32_t alloc_page_in_slab_range_locked(uint32_t slab_limit_exclusive) {
        if (!initialized) return -1;
        const uint32_t n = std::min<uint32_t>(slab_limit_exclusive, static_cast<uint32_t>(slab_allocators.size()));
        for (uint32_t s = 0u; s < n; ++s) {
            if (s < kMaxTrackedSlabs && slab_states[s] != SlabState::kSlabActive) continue;
            if (slab_allocators[s].free_pages() == 0u) continue;
            const int32_t local_p = slab_allocators[s].alloc_decode_page();
            if (local_p < 0) continue;
            const int32_t phys = global_page_for_slab_locked(s, static_cast<uint32_t>(local_p));
            page_refcount_locked()[phys] = 1u;
            bump_page_gen_locked(phys);
            if (static_cast<size_t>(phys) < page_flags_vec.size()) {
                page_flags_vec[static_cast<size_t>(phys)] = 0u;
            }
            if (total_free_pages > 0u) total_free_pages--;
            metrics.allocated_kv_pages++;
            metrics.allocated_idx_pages = metrics.allocated_kv_pages;
            return phys;
        }
        return -1;
    }

    // UP4-P6 / UP7-P5 / UP7-P7 helper methods on StatePoolManager::Impl
    bool has_spare_kv_slab() const noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return has_spare_slab;
    }

    void discard_spare_kv_slab() {
        std::lock_guard<std::mutex> lk(mu);
        if (growing_kv_slab) return;
        spareKvSlab = nil;
        spareIdxSlab = nil;
        has_spare_slab = false;
    }

    void mirror_slot_pos_cpu(uint16_t slot_id, int32_t pos) noexcept {
        if (slot_id >= kMaxBatch) return;
        std::lock_guard<std::mutex> lk(mu);
        cpu_slot_pos_mirror[slot_id] = pos;
    }

    void note_freed_ring_signal(uint32_t cb_slot, uint64_t cb_seq) {
        std::lock_guard<std::mutex> lk(mu);
        const uint32_t slot = cb_slot % kFreedPagesRingSlots;
        if (cb_seq > freed_ring_signal_seq[slot]) {
            freed_ring_signal_seq[slot] = cb_seq;
        }
    }

    void set_cb_fence_state(uint64_t sub_seq, uint64_t alloc_ev_seq) {
        uint64_t cur_sub = submitted_cb_seq.load(std::memory_order_acquire);
        while (cur_sub < sub_seq) {
            if (submitted_cb_seq.compare_exchange_weak(
                    cur_sub, sub_seq, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        }
        (void)record_cb_fence_complete(alloc_ev_seq);
    }

    uint32_t reclaim_quarantined_locked(uint64_t alloc_ev_seq) {
        std::vector<uint32_t> reclaimed;
        const uint32_t n = qring.drain_reclaimable(
            alloc_ev_seq,
            [this](uint32_t p) -> uint32_t {
                return (p < abi.n_max_ref_pages) ? page_refcount_locked()[p] : 1u;
            },
            reclaimed);
        for (uint32_t p : reclaimed) {
            const int32_t phys = static_cast<int32_t>(p);
            if (tail_zero_on_release) {
                if (uint8_t* kp = kv_page_ptr_locked(phys)) {
                    std::memset(kp, 0, static_cast<size_t>(kPageRows) * kCompRowBytes);
                }
                if (uint8_t* ip = idx_page_ptr_locked(phys)) {
                    std::memset(ip, 0, static_cast<size_t>(kPageRows) * kIdxRowBytes);
                }
            }
            bump_page_gen_locked(phys);
            const uint32_t s = slab_index_for_page_locked(phys);
            const uint32_t lp = local_page_for_slab_locked(phys);
            const bool draining = (s < kMaxTrackedSlabs && slab_states[s] == SlabState::kSlabDraining);
            if (s < slab_allocators.size()) {
                (void)slab_allocators[s].free_page(lp, draining);
            }
            if (static_cast<size_t>(phys) < page_flags_vec.size()) {
                page_flags_vec[static_cast<size_t>(phys)] = draining ? kPageDrainingFree : uint8_t{0};
            }
            if (!draining) {
                total_free_pages++;
            }
            if (metrics.allocated_kv_pages > 0) metrics.allocated_kv_pages--;
            metrics.allocated_idx_pages = metrics.allocated_kv_pages;
        }
        return n;
    }

    uint32_t record_cb_fence_complete(uint64_t alloc_ev_seq) {
        uint64_t cur = cached_alloc_ev_seq.load(std::memory_order_acquire);
        while (cur < alloc_ev_seq) {
            if (cached_alloc_ev_seq.compare_exchange_weak(
                    cur, alloc_ev_seq, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized) return 0u;
        const uint32_t reclaimed_pages = reclaim_quarantined_locked(alloc_ev_seq);
        std::vector<uint32_t> done_slots;
        (void)slot_fsm.reclaim_drained_slots(alloc_ev_seq, &done_slots);
        for (uint32_t sid : done_slots) {
            if (sid < eff_max_batch()) {
                slot_active[sid] = false;
                slot_flags_locked()[sid] = 0u;
            }
        }
        return reclaimed_pages;
    }

    void set_avail_clean_gib(double gib) {
        std::lock_guard<std::mutex> lk(mu);
        avail_clean_gib = gib;
        (void)slot_fsm.expire_readers_for_pressure_or_ttl(
            submitted_cb_seq.load(std::memory_order_acquire), avail_clean_gib);
    }

    bool attach_case_c_reader(uint16_t slot_id, uint64_t alloc_ev_seq, uint64_t cur_step) {
        std::lock_guard<std::mutex> lk(mu);
        return initialized && slot_fsm.attach_case_c_reader(slot_id, alloc_ev_seq, cur_step);
    }

    bool detach_case_c_reader(uint16_t slot_id) {
        std::lock_guard<std::mutex> lk(mu);
        return initialized && slot_fsm.detach_case_c_reader(slot_id);
    }

    bool release_frozen_slot(uint16_t slot_id, uint64_t cur_cb_seq) {
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized || slot_id >= eff_max_batch()) return false;
        const bool ok = slot_fsm.release_frozen_to_draining(slot_id, cur_cb_seq, &qring);
        if (ok) {
            slot_flags_locked()[slot_id] =
                (slot_flags_locked()[slot_id] & ~kSlotFlagFrozenCommitting_) | kSlotFlagDrainingToFree_;
        }
        return ok;
    }

    int32_t begin_pre_staging(const std::vector<uint32_t>& target_pages) {
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized) return -1;
        const int32_t sid = slot_fsm.begin_pre_staging(target_pages, &qring);
        if (sid >= 0 && static_cast<uint32_t>(sid) < eff_max_batch()) {
            slot_flags_locked()[sid] = kSlotFlagPreStaging_;
        }
        return sid;
    }

    bool mark_ready_to_admit(uint16_t slot_id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized || slot_id >= eff_max_batch()) return false;
        const bool ok = slot_fsm.mark_ready_to_admit(slot_id, &qring);
        if (ok) {
            slot_flags_locked()[slot_id] = kSlotFlagReadyToAdmit_;
        }
        return ok;
    }

    bool promote_ready_to_active(uint16_t slot_id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized || slot_id >= eff_max_batch()) return false;
        const bool ok = slot_fsm.promote_ready_to_active(slot_id);
        if (ok) {
            slot_active[slot_id] = true;
            slot_gen[slot_id]++;
            slot_flags_locked()[slot_id] = kSlotFlagActive;
            metrics.active_slots++;
        }
        return ok;
    }

    bool abort_pre_staging(uint16_t slot_id) {
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized || slot_id >= eff_max_batch()) return false;
        const bool ok = slot_fsm.abort_pre_staging(slot_id, &qring);
        if (ok) {
            slot_flags_locked()[slot_id] = 0u;
        }
        return ok;
    }

    QuarantineRing* quarantine_ring() noexcept { return &qring; }
    HybridGpuStopTable* stop_table() noexcept { return &stop_table_storage; }
    PosixUmaPersistPool* persist_pool() noexcept { return &persist_pool_storage; }

    uint64_t lazy_freed_pages_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return lazy_freed_pages;
    }

    void set_q4_fence_callbacks(Q4FenceCaptureCallback capture_cb, Q4FenceWaitCallback wait_cb) {
        std::lock_guard<std::mutex> lk(mu);
        q4_fence_capture_cb = std::move(capture_cb);
        q4_fence_wait_cb = std::move(wait_cb);
    }

    void set_tail_zero_on_release(bool enable) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        tail_zero_on_release = enable;
    }

    SlabState slab_state(uint32_t slab_idx) const noexcept {
        if (slab_idx >= kMaxTrackedSlabs) return SlabState::kSlabDetached;
        std::lock_guard<std::mutex> lk(mu);
        return slab_states[slab_idx];
    }

    uint32_t page_gen(int32_t phys_page) const noexcept {
        if (phys_page < 0) return 0u;
        std::lock_guard<std::mutex> lk(mu);
        return (static_cast<size_t>(phys_page) < page_gen_vec.size())
            ? page_gen_vec[static_cast<size_t>(phys_page)] : 0u;
    }

    uint8_t page_flags(int32_t phys_page) const noexcept {
        if (phys_page < 0) return 0u;
        std::lock_guard<std::mutex> lk(mu);
        return (static_cast<size_t>(phys_page) < page_flags_vec.size())
            ? page_flags_vec[static_cast<size_t>(phys_page)] : 0u;
    }

    uint64_t compaction_epoch() const noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return compaction_epoch_val;
    }

    uint32_t max_live_lp(uint32_t kv_src_idx, uint16_t slot_id) const noexcept {
        if (kv_src_idx >= kNumKvSrcLayers || slot_id >= kMaxBatch) return 0u;
        std::lock_guard<std::mutex> lk(mu);
        return max_lp[kv_src_idx][slot_id];
    }

    bool try_acquire_slab_io_pin(uint32_t slab_idx, int32_t phys_page) noexcept {
        if (slab_idx >= kMaxTrackedSlabs) return false;
        if (!slab_pins[slab_idx].try_acquire_io_pin()) return false;
        if (phys_page >= 0) {
            std::lock_guard<std::mutex> lk(mu);
            if (static_cast<size_t>(phys_page) < page_flags_vec.size()) {
                page_flags_vec[static_cast<size_t>(phys_page)] |= kPagePinnedIo;
            }
        }
        return true;
    }

    void release_slab_io_pin(uint32_t slab_idx, int32_t phys_page) noexcept {
        if (slab_idx >= kMaxTrackedSlabs) return;
        if (phys_page >= 0) {
            std::lock_guard<std::mutex> lk(mu);
            if (static_cast<size_t>(phys_page) < page_flags_vec.size()) {
                page_flags_vec[static_cast<size_t>(phys_page)] &= static_cast<uint8_t>(~kPagePinnedIo);
            }
            bump_page_gen_locked(phys_page);
        }
        slab_pins[slab_idx].release_io_pin();
    }

    bool try_acquire_slab_commit_pin(uint32_t slab_idx) noexcept {
        if (slab_idx >= kMaxTrackedSlabs) return false;
        return slab_pins[slab_idx].try_acquire_commit_pin();
    }

    void release_slab_commit_pin(uint32_t slab_idx) noexcept {
        if (slab_idx >= kMaxTrackedSlabs) return;
        slab_pins[slab_idx].release_commit_pin();
    }

    uint32_t slab_io_pin_count(uint32_t slab_idx) const noexcept {
        return (slab_idx < kMaxTrackedSlabs) ? slab_pins[slab_idx].io_pin_count() : 0u;
    }

    uint32_t slab_commit_pin_count(uint32_t slab_idx) const noexcept {
        return (slab_idx < kMaxTrackedSlabs) ? slab_pins[slab_idx].commit_pin_count() : 0u;
    }

    uint32_t slab_quarantine_count(uint32_t slab_idx) const noexcept {
        return (slab_idx < kMaxTrackedSlabs)
            ? slab_pins[slab_idx].quarantine_cnt.load(std::memory_order_acquire) : 0u;
    }

    int32_t alloc_extent_order5(uint32_t* slab_idx_out = nullptr, bool* used_bounce_fallback_out = nullptr) {
        if (used_bounce_fallback_out) *used_bounce_fallback_out = false;
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized) return -1;
        for (uint32_t s = 0u; s < static_cast<uint32_t>(slab_allocators.size()); ++s) {
            if (s < kMaxTrackedSlabs && slab_states[s] != SlabState::kSlabActive) continue;
            bool fb = false;
            const int32_t local_base = slab_allocators[s].alloc_extent_order5_or_fallback(fb);
            if (local_base < 0) continue;
            const int32_t phys_base = global_page_for_slab_locked(s, static_cast<uint32_t>(local_base));
            for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                const int32_t p = phys_base + static_cast<int32_t>(i);
                page_refcount_locked()[p] = 1u;
                bump_page_gen_locked(p);
                if (static_cast<size_t>(p) < page_flags_vec.size()) {
                    page_flags_vec[static_cast<size_t>(p)] = 0u;
                }
            }
            total_free_pages = (total_free_pages >= kOrder5Pages) ? (total_free_pages - kOrder5Pages) : 0u;
            metrics.allocated_kv_pages += kOrder5Pages;
            metrics.allocated_idx_pages = metrics.allocated_kv_pages;
            if (slab_idx_out) *slab_idx_out = s;
            return phys_base;
        }
        if (used_bounce_fallback_out) *used_bounce_fallback_out = true;
        return -1;
    }

    bool alloc_l20_2x_order5(int32_t& phys0_out, int32_t& phys1_out) {
        phys0_out = -1;
        phys1_out = -1;
        const int32_t b0 = alloc_extent_order5();
        if (b0 < 0) return false;
        const int32_t b1 = alloc_extent_order5();
        if (b1 < 0) {
            std::lock_guard<std::mutex> lk(mu);
            for (uint32_t i = 0u; i < kOrder5Pages; ++i) {
                (void)release_kv_page_locked(b0 + static_cast<int32_t>(i));
            }
            return false;
        }
        phys0_out = b0;
        phys1_out = b1;
        return true;
    }

    int32_t alloc_decode_page() {
        std::lock_guard<std::mutex> lk(mu);
        return alloc_page_in_slab_range_locked(static_cast<uint32_t>(slab_allocators.size()));
    }

    bool should_defrag_slab_order5(uint32_t slab_idx) const noexcept {
        if (slab_idx >= kMaxTrackedSlabs) return false;
        std::lock_guard<std::mutex> lk(mu);
        if (!initialized || slab_idx >= slab_allocators.size()) return false;
        return slab_allocators[slab_idx].should_defrag_order5();
    }

    void set_pin_wait_timeout_ms(uint64_t timeout_ms) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        pin_wait_timeout_ms = timeout_ms;
    }

    bool drain_all_freed_pages_rings_locked(uint32_t* drained_out, std::string* err_out) {
        if (drained_out) *drained_out = 0u;
        if (!initialized) return true;
        uint32_t total_drained = 0u;
        const uint32_t ring_limit = std::max<uint32_t>(freed_ring_count, kFreedPagesRingSlots);
        for (uint32_t r = 0u; r < std::min<uint32_t>(ring_limit, kFreedPagesRingSlots); ++r) {
            auto* hdr = freed_ring_hdrs[r];
            auto* entries = freed_ring_entries[r];
            if (!hdr || !entries) continue;
            std::atomic_ref<uint32_t> head_ref(hdr->gpu_write_head);
            std::atomic_ref<uint32_t> tail_ref(hdr->cpu_read_tail);
            std::atomic_ref<uint32_t> ovf_ref(hdr->overflow_count);
            const uint32_t ovf = ovf_ref.load(std::memory_order_acquire);
            const uint32_t head = head_ref.load(std::memory_order_acquire);
            uint32_t tail = tail_ref.load(std::memory_order_relaxed);
            const uint32_t pending = static_cast<uint32_t>(head - tail);
            if (ovf != 0u || pending > hdr->capacity) {
                if (err_out) {
                    *err_out = "FATAL V41GpuFreedPagesRingHeader[" + std::to_string(r) +
                               "] overflow (overflow_count=" + std::to_string(ovf) +
                               ", pending=" + std::to_string(pending) +
                               ", capacity=" + std::to_string(hdr->capacity) + ")";
                }
                if (total_drained > 0u) metrics.gpu_freed_pages_drained += total_drained;
                if (drained_out) *drained_out = total_drained;
                return false;
            }
            const uint32_t mask = hdr->mask;
            while (tail != head) {
                const V41FreedPageEntry ent = entries[tail & mask];
                if (ent.phys_page >= 0) {
                    const uint32_t s = slab_index_for_page_locked(ent.phys_page);
                    if (static_cast<size_t>(ent.phys_page) < page_flags_vec.size() &&
                        (page_flags_vec[static_cast<size_t>(ent.phys_page)] & kPageInQuarantine) != 0u) {
                        page_flags_vec[static_cast<size_t>(ent.phys_page)] &= static_cast<uint8_t>(~kPageInQuarantine);
                        if (s < kMaxTrackedSlabs &&
                            slab_pins[s].quarantine_cnt.load(std::memory_order_acquire) > 0u) {
                            slab_pins[s].quarantine_cnt.fetch_sub(1u, std::memory_order_acq_rel);
                        }
                    }
                    if (release_kv_page_locked(ent.phys_page)) {
                        ++total_drained;
                    }
                }
                ++tail;
            }
            if (pending > 0u) {
                tail_ref.store(tail, std::memory_order_release);
            }
        }
        if (total_drained > 0u) metrics.gpu_freed_pages_drained += total_drained;
        if (drained_out) *drained_out = total_drained;
        return true;
    }

    void two_zone_mark_page_alloc_locked(uint32_t p, TwoZoneSlotTag preferred_zone) noexcept {
        const uint32_t slot = p / kTwoZoneSuperRunPages;
        if (slot >= kTwoZoneMaxSlots) return;
        const bool was_empty = (slot_occ_cnt[slot] == 0u);
        if (slot_occ_cnt[slot] < kTwoZoneSuperRunPages) {
            slot_occ_cnt[slot]++;
        }
        if (was_empty) {
            free_32pg_bitset[slot >> 6] &= ~(1ULL << (slot & 63u));
            slot_zone[slot] = static_cast<uint8_t>(preferred_zone);
            if (preferred_zone == TwoZoneSlotTag::kTailBorrowed) {
                tail_borrowed_pages += kTwoZoneSuperRunPages;
            }
        }
    }

    void two_zone_mark_page_free_locked(uint32_t p) noexcept {
        const uint32_t slot = p / kTwoZoneSuperRunPages;
        if (slot >= kTwoZoneMaxSlots) return;
        if (slot_occ_cnt[slot] > 0u) {
            slot_occ_cnt[slot]--;
        }
        if (slot_occ_cnt[slot] == 0u) {
            if (slot_zone[slot] == static_cast<uint8_t>(TwoZoneSlotTag::kTailBorrowed)) {
                tail_borrowed_pages = (tail_borrowed_pages >= kTwoZoneSuperRunPages)
                    ? (tail_borrowed_pages - kTwoZoneSuperRunPages) : 0u;
            }
            slot_zone[slot] = static_cast<uint8_t>(TwoZoneSlotTag::kFree);
            free_32pg_bitset[slot >> 6] |= (1ULL << (slot & 63u));
        }
    }

    void refresh_two_zone_metrics_locked() noexcept {
        const uint32_t num_slots = std::min<uint32_t>(
            abi.n_kv_pages_cap / kTwoZoneSuperRunPages, kTwoZoneMaxSlots);
        uint32_t cur_run = 0u;
        uint32_t best_32 = 0u;
        for (uint32_t s = 0u; s < num_slots; ++s) {
            const bool is_free = ((free_32pg_bitset[s >> 6] >> (s & 63u)) & 1ULL) != 0ULL;
            if (is_free) {
                ++cur_run;
                if (cur_run > best_32) best_32 = cur_run;
            } else {
                cur_run = 0u;
            }
        }
        metrics.largest_free_32pg_run = best_32;
        metrics.largest_free_64pg_run = best_32 / 2u;
        metrics.tail_borrowed_pages = tail_borrowed_pages;
        metrics.bg_pinned_pages = bg_pinned_pages;
        metrics.evictable_cache_pages = evictable_cache_pages;
        const uint32_t non_active = bg_pinned_pages + evictable_cache_pages;
        metrics.active_pages = (metrics.allocated_kv_pages >= non_active)
            ? (metrics.allocated_kv_pages - non_active) : 0u;
    }

    void push_free_page_locked(std::vector<int32_t>& list, int32_t p) {
        if (p < 0 || static_cast<uint32_t>(p) >= free_pos_idx.size()) return;
        free_pos_idx[p] = static_cast<int32_t>(list.size());
        list.push_back(p);
    }

    int32_t pop_ready_page_locked(std::vector<int32_t>& list, KvPageFsmState expect_state) {
        const uint64_t sig = current_signaled_ev_locked();
        for (size_t i = list.size(); i > 0u; --i) {
            const int32_t p = list[i - 1u];
            if (p < 0 || static_cast<uint32_t>(p) >= page_fsm.size()) continue;
            if (page_fsm[p] != expect_state) continue;
            if (freed_ev_val[p] > sig) continue;
            const int32_t last = list.back();
            list[i - 1u] = last;
            list.pop_back();
            if (static_cast<uint32_t>(p) < free_pos_idx.size()) free_pos_idx[p] = -1;
            if (last != p && last >= 0 && static_cast<uint32_t>(last) < free_pos_idx.size()) {
                free_pos_idx[last] = static_cast<int32_t>(i - 1u);
            }
            return p;
        }
        return -1;
    }

    int32_t pop_ready_page_low_locked(std::vector<int32_t>& list, KvPageFsmState expect_state) {
        const uint64_t sig = current_signaled_ev_locked();
        const uint32_t dma_limit_page = kTwoZoneSoftDmaSlots * kTwoZoneSuperRunPages;
        for (size_t i = 0u; i < list.size(); ++i) {
            const int32_t p = list[i];
            if (p < 0 || static_cast<uint32_t>(p) >= page_fsm.size()) continue;
            if (static_cast<uint32_t>(p) >= dma_limit_page) continue;
            if (page_fsm[p] != expect_state) continue;
            if (freed_ev_val[p] > sig) continue;
            const int32_t last = list.back();
            list[i] = last;
            list.pop_back();
            if (static_cast<uint32_t>(p) < free_pos_idx.size()) free_pos_idx[p] = -1;
            if (last != p && last >= 0 && static_cast<uint32_t>(last) < free_pos_idx.size()) {
                free_pos_idx[last] = static_cast<int32_t>(i);
            }
            return p;
        }
        return pop_ready_page_locked(list, expect_state);
    }

    void remove_specific_page_from_free_lists_locked(int32_t phys) {
        if (phys < 0 || static_cast<uint32_t>(phys) >= page_fsm.size() ||
            static_cast<uint32_t>(phys) >= free_pos_idx.size()) return;
        const int32_t idx = free_pos_idx[phys];
        if (idx < 0) return;
        std::vector<int32_t>& lst = (page_fsm[phys] == KvPageFsmState::DIRTY_FREE)
            ? dirty_free_list : kv_free_list;
        const size_t pos = static_cast<size_t>(idx);
        if (pos < lst.size() && lst[pos] == phys) {
            const int32_t last = lst.back();
            lst[pos] = last;
            lst.pop_back();
            if (last != phys && last >= 0 && static_cast<uint32_t>(last) < free_pos_idx.size()) {
                free_pos_idx[last] = idx;
            }
        }
        free_pos_idx[phys] = -1;
    }

    void zero_page_cpu_locked(int32_t phys_page) const noexcept {
        const size_t kv_bytes  = static_cast<size_t>(kPageRows) * (abi.comp_row_bytes ? abi.comp_row_bytes : kCompRowBytes);
        const size_t idx_bytes = static_cast<size_t>(kPageRows) * (abi.idx_row_bytes  ? abi.idx_row_bytes  : kIdxRowBytes);
        if (uint8_t* kp = kv_page_ptr_locked(phys_page)) {
            std::memset(kp, 0, kv_bytes);
        }
        if (uint8_t* ip = idx_page_ptr_locked(phys_page)) {
            std::memset(ip, 0, idx_bytes);
        }
    }

    void reclaim_retired_zero_pages_locked(size_t min_needed) {
        if (kv_free_list.size() + dirty_free_list.size() >= min_needed) return;
        const uint64_t done_val = completed_q4_signal_val.load(std::memory_order_acquire);
        if (!zero_in_flight_batches.empty()) {
            reap_completed_zero_batches_locked(done_val);
        }
        while (kv_free_list.size() + dirty_free_list.size() < min_needed && !pending_zero_pages.empty() &&
               pending_zero_pages.front().retire_signal_val <= done_val) {
            const int32_t p = pending_zero_pages.front().phys_page;
            pending_zero_pages.pop_front();
            zero_page_cpu_locked(p);
            if (p >= 0 && static_cast<uint32_t>(p) < page_fsm.size()) {
                page_fsm[p] = KvPageFsmState::CLEAN_FREE;
                freed_ev_val[p] = 0ULL;
                two_zone_mark_page_free_locked(static_cast<uint32_t>(p));
            }
            push_free_page_locked(kv_free_list, p);
            if (metrics.allocated_kv_pages > 0) metrics.allocated_kv_pages--;
            metrics.allocated_idx_pages = metrics.allocated_kv_pages;
        }
        metrics.pending_zero_pages =
            static_cast<uint32_t>(pending_zero_pages.size() + zero_in_flight_pages_count);
    }

    uint32_t reap_completed_zero_batches_locked(uint64_t completed_signal_val) {
        uint32_t reaped = 0u;
        while (!zero_in_flight_batches.empty() &&
               zero_in_flight_batches.front().signal_val <= completed_signal_val) {
            auto batch = std::move(zero_in_flight_batches.front());
            zero_in_flight_batches.pop_front();
            if (zero_in_flight_pages_count >= batch.phys_pages.size()) {
                zero_in_flight_pages_count -= batch.phys_pages.size();
            } else {
                zero_in_flight_pages_count = 0ULL;
            }
            for (uint32_t p : batch.phys_pages) {
                const int32_t pi = static_cast<int32_t>(p);
                if (p < page_fsm.size()) {
                    page_fsm[p] = KvPageFsmState::CLEAN_FREE;
                    freed_ev_val[p] = 0ULL;
                    two_zone_mark_page_free_locked(p);
                }
                push_free_page_locked(kv_free_list, pi);
                if (metrics.allocated_kv_pages > 0) metrics.allocated_kv_pages--;
                metrics.allocated_idx_pages = metrics.allocated_kv_pages;
                ++reaped;
            }
        }
        metrics.pending_zero_pages =
            static_cast<uint32_t>(pending_zero_pages.size() + zero_in_flight_pages_count);
        return reaped;
    }

    int32_t alloc_kv_page_nozero_locked() {
        if (!initialized) return -1;
        if (dirty_free_list.empty() && kv_free_list.empty()) {
            reclaim_retired_zero_pages_locked(1u);
        }
        int32_t phys = pop_ready_page_locked(dirty_free_list, KvPageFsmState::DIRTY_FREE);
        if (phys < 0) {
            phys = pop_ready_page_low_locked(kv_free_list, KvPageFsmState::CLEAN_FREE);
        }
        if (phys < 0) return -1;
        page_fsm[phys] = KvPageFsmState::LIVE;
        page_refcount_locked()[phys] = 1u;
        two_zone_mark_page_alloc_locked(static_cast<uint32_t>(phys), TwoZoneSlotTag::kDma);
        metrics.allocated_kv_pages++;
        metrics.allocated_idx_pages = metrics.allocated_kv_pages;
        return phys;
    }

    int32_t alloc_kv_page_locked() {
        if (!initialized) return -1;
        if (kv_free_list.empty() && dirty_free_list.empty()) {
            reclaim_retired_zero_pages_locked(64u);
        }
        int32_t phys = pop_ready_page_locked(kv_free_list, KvPageFsmState::CLEAN_FREE);
        if (phys >= 0) {
            page_fsm[phys] = KvPageFsmState::LIVE;
            page_refcount_locked()[phys] = 1u;
            const uint32_t slot = static_cast<uint32_t>(phys) / kTwoZoneSuperRunPages;
            const TwoZoneSlotTag tag = (slot >= kTwoZoneSoftDmaSlots)
                ? TwoZoneSlotTag::kTail : TwoZoneSlotTag::kTailBorrowed;
            two_zone_mark_page_alloc_locked(static_cast<uint32_t>(phys), tag);
            metrics.allocated_kv_pages++;
            metrics.allocated_idx_pages = metrics.allocated_kv_pages;
            return phys;
        }
        phys = pop_ready_page_locked(dirty_free_list, KvPageFsmState::DIRTY_FREE);
        if (phys < 0) return -1;
        page_fsm[phys] = KvPageFsmState::ZEROING;
        zero_page_cpu_locked(phys);
        page_fsm[phys] = KvPageFsmState::LIVE;
        page_refcount_locked()[phys] = 1u;
        const uint32_t slot = static_cast<uint32_t>(phys) / kTwoZoneSuperRunPages;
        const TwoZoneSlotTag tag = (slot >= kTwoZoneSoftDmaSlots)
            ? TwoZoneSlotTag::kTail : TwoZoneSlotTag::kTailBorrowed;
        two_zone_mark_page_alloc_locked(static_cast<uint32_t>(phys), tag);
        metrics.allocated_kv_pages++;
        metrics.allocated_idx_pages = metrics.allocated_kv_pages;
        return phys;
    }

    int32_t alloc_kv_page_zeroed_unlocked(std::unique_lock<std::mutex>& lk) {
        if (!initialized) return -1;
        if (kv_free_list.empty() && dirty_free_list.empty()) {
            reclaim_retired_zero_pages_locked(64u);
        }
        int32_t phys = pop_ready_page_locked(kv_free_list, KvPageFsmState::CLEAN_FREE);
        if (phys >= 0) {
            page_fsm[phys] = KvPageFsmState::LIVE;
            page_refcount_locked()[phys] = 1u;
            const uint32_t slot = static_cast<uint32_t>(phys) / kTwoZoneSuperRunPages;
            const TwoZoneSlotTag tag = (slot >= kTwoZoneSoftDmaSlots)
                ? TwoZoneSlotTag::kTail : TwoZoneSlotTag::kTailBorrowed;
            two_zone_mark_page_alloc_locked(static_cast<uint32_t>(phys), tag);
            metrics.allocated_kv_pages++;
            metrics.allocated_idx_pages = metrics.allocated_kv_pages;
            return phys;
        }
        std::vector<int32_t> batch;
        batch.reserve(64u);
        std::vector<std::pair<uint8_t*, uint8_t*>> ptrs;
        ptrs.reserve(64u);
        std::vector<id<MTLBuffer>> retained_bufs;
        retained_bufs.reserve(kvSlabs.size() + idxSlabs.size());
        std::vector<bool> kv_seen(kvSlabs.size(), false);
        std::vector<bool> idx_seen(idxSlabs.size(), false);
        const size_t kv_bytes  = static_cast<size_t>(kPageRows) * (abi.comp_row_bytes ? abi.comp_row_bytes : kCompRowBytes);
        const size_t idx_bytes = static_cast<size_t>(kPageRows) * (abi.idx_row_bytes  ? abi.idx_row_bytes  : kIdxRowBytes);
        for (uint32_t k = 0u; k < 64u; ++k) {
            const int32_t dp = pop_ready_page_locked(dirty_free_list, KvPageFsmState::DIRTY_FREE);
            if (dp < 0) break;
            page_fsm[dp] = KvPageFsmState::ZEROING;
            batch.push_back(dp);
            const uint32_t p = static_cast<uint32_t>(dp);
            const uint32_t kv_s = (abi.kv_slab_shift > 0u) ? (p >> abi.kv_slab_shift) : 0u;
            const uint32_t ix_s = (abi.idx_slab_shift > 0u) ? (p >> abi.idx_slab_shift) : 0u;
            if (kv_s < kvSlabs.size() && !kv_seen[kv_s]) {
                kv_seen[kv_s] = true;
                retained_bufs.push_back(kvSlabs[kv_s]);
            }
            if (ix_s < idxSlabs.size() && !idx_seen[ix_s]) {
                idx_seen[ix_s] = true;
                retained_bufs.push_back(idxSlabs[ix_s]);
            }
            ptrs.emplace_back(kv_page_ptr_locked(dp), idx_page_ptr_locked(dp));
        }
        if (batch.empty()) return -1;
        lk.unlock();
        {
            std::shared_lock<std::shared_mutex> slk(slab_grow_mu_);
            for (const auto& pp : ptrs) {
                if (pp.first)  std::memset(pp.first, 0, kv_bytes);
                if (pp.second) std::memset(pp.second, 0, idx_bytes);
            }
        }
        lk.lock();
        if (!initialized) return -1;
        const int32_t ret = batch[0];
        page_fsm[ret] = KvPageFsmState::LIVE;
        page_refcount_locked()[ret] = 1u;
        {
            const uint32_t slot = static_cast<uint32_t>(ret) / kTwoZoneSuperRunPages;
            const TwoZoneSlotTag tag = (slot >= kTwoZoneSoftDmaSlots)
                ? TwoZoneSlotTag::kTail : TwoZoneSlotTag::kTailBorrowed;
            two_zone_mark_page_alloc_locked(static_cast<uint32_t>(ret), tag);
        }
        metrics.allocated_kv_pages++;
        metrics.allocated_idx_pages = metrics.allocated_kv_pages;
        for (size_t i = 1u; i < batch.size(); ++i) {
            const int32_t bp = batch[i];
            page_fsm[bp] = KvPageFsmState::CLEAN_FREE;
            freed_ev_val[bp] = 0ULL;
            push_free_page_locked(kv_free_list, bp);
        }
        return ret;
    }

    bool retain_kv_page_locked(int32_t phys_page) {
        if (!initialized || phys_page < 0 || static_cast<uint32_t>(phys_page) >= abi.n_max_ref_pages) return false;
        uint32_t& rc = page_refcount_locked()[phys_page];
        if (rc == 0u || rc == UINT32_MAX) return false;
        rc++;
        return true;
    }

    bool release_kv_page_locked(int32_t phys_page, uint64_t retire_signal_val = UINT64_MAX) {
        if (!initialized || phys_page < 0 || static_cast<uint32_t>(phys_page) >= abi.n_max_ref_pages) return false;
        uint32_t& rc = page_refcount_locked()[phys_page];
        if (rc == 0u) return false;
        rc--;
        if (rc == 0u) {
            if (async_zero_enabled) {
                const uint64_t sig = (retire_signal_val == UINT64_MAX)
                    ? last_submitted_q4_signal_val.load(std::memory_order_acquire)
                    : retire_signal_val;
                if (static_cast<uint32_t>(phys_page) < page_fsm.size()) {
                    page_fsm[phys_page] = KvPageFsmState::DIRTY_FREE;
                    freed_ev_val[phys_page] = sig;
                }
                // S-0232#3: Keep pending_zero_pages non-decreasing in retire_signal_val so
                // already-retired pages are NEVER head-of-line blocked behind unretired entries!
                if (pending_zero_pages.empty() || sig >= pending_zero_pages.back().retire_signal_val) {
                    pending_zero_pages.push_back(PendingZeroPage{phys_page, sig});
                } else if (sig <= pending_zero_pages.front().retire_signal_val) {
                    pending_zero_pages.push_front(PendingZeroPage{phys_page, sig});
                } else {
                    auto it = std::upper_bound(
                        pending_zero_pages.begin(), pending_zero_pages.end(), sig,
                        [](uint64_t s, const PendingZeroPage& e) { return s < e.retire_signal_val; });
                    pending_zero_pages.insert(it, PendingZeroPage{phys_page, sig});
                }
                metrics.pending_zero_pages = static_cast<uint32_t>(pending_zero_pages.size() + zero_in_flight_pages_count);
            } else {
                if (static_cast<uint32_t>(phys_page) < page_fsm.size()) {
                    page_fsm[phys_page] = KvPageFsmState::DIRTY_FREE;
                    freed_ev_val[phys_page] = (retire_signal_val == UINT64_MAX)
                        ? last_submitted_q4_ev_val
                        : retire_signal_val;
                    two_zone_mark_page_free_locked(static_cast<uint32_t>(phys_page));
                }
                push_free_page_locked(dirty_free_list, phys_page);
                if (metrics.allocated_kv_pages > 0) metrics.allocated_kv_pages--;
                metrics.allocated_idx_pages = metrics.allocated_kv_pages;
            }
        }
        return true;
    }

    bool has_bound_pages_in_shrink_tail_locked(
        uint32_t target_slots, uint32_t cur_ms, std::string* err_out) const {
        const int32_t* pos = slot_pos_locked();
        const int32_t* pt = page_table_locked();
        for (uint32_t s = target_slots; s < cur_ms; ++s) {
            if (slot_active[s] || slot_draining[s] || pos[s] >= 0) {
                if (err_out) {
                    *err_out = "resize_max_slots shrink rejected: slot " + std::to_string(s) +
                               " is active, draining, or populated";
                }
                return true;
            }
            for (uint32_t src = 0u; src < kNumKvSrcLayers; ++src) {
                const int32_t* row = pt + page_table_offset(src, s, 0u, cur_ms);
                for (uint32_t lp = 0u; lp < kMaxPagesPerSeq; ++lp) {
                    if (row[lp] >= 0) {
                        if (err_out) {
                            *err_out = "resize_max_slots shrink rejected: slot " + std::to_string(s) +
                                       " still holds bound KV page";
                        }
                        return true;
                    }
                }
            }
        }
        return false;
    }

    uint32_t max_slots_locked() const noexcept {
        return (abi.max_batch > 0u && abi.max_batch <= kMaxBatch) ? abi.max_batch : kMaxBatch;
    }
    size_t pt_off(uint32_t kv_src_idx, uint32_t slot_id, uint32_t logical_page) const noexcept {
        return page_table_offset(kv_src_idx, slot_id, logical_page, max_slots_locked());
    }
    size_t wr_off(uint32_t layer_idx, uint32_t slot_id, uint32_t ring_slot) const noexcept {
        return win_ring_byte_offset(layer_idx, slot_id, ring_slot, max_slots_locked());
    }

    int32_t get_page_table_entry_locked(uint32_t kv_src_idx, uint16_t slot_id, uint32_t logical_page) const noexcept {
        if (!initialized || kv_src_idx >= kNumKvSrcLayers || slot_id >= max_slots_locked() ||
            logical_page >= kMaxPagesPerSeq) {
            return -1;
        }
        return page_table_locked()[pt_off(kv_src_idx, slot_id, logical_page)];
    }

    bool set_page_table_entry_locked(uint32_t kv_src_idx, uint16_t slot_id, uint32_t logical_page, int32_t phys_page) {
        if (!initialized || kv_src_idx >= kNumKvSrcLayers || slot_id >= max_slots_locked() ||
            logical_page >= kMaxPagesPerSeq) {
            return false;
        }
        int32_t& entry = page_table_locked()[pt_off(kv_src_idx, slot_id, logical_page)];
        if (entry == phys_page) return true;
        if (phys_page >= 0) {
            if (static_cast<uint32_t>(phys_page) >= abi.n_kv_pages_cap) return false;
            if (kv_page_refcount_locked(phys_page) == 0u) return false;
        }
        if (entry >= 0) {
            (void)release_kv_page_locked(
                entry, last_submitted_q4_signal_val.load(std::memory_order_acquire));
        }
        entry = phys_page;
        return true;
    }

    int32_t ensure_writable_page_locked(std::unique_lock<std::mutex>& lk,
                                        uint32_t kv_src_idx, uint16_t slot_id,
                                        uint32_t logical_page, uint32_t valid_rows,
                                        bool* already_drained_io = nullptr) {
        int32_t old_phys = get_page_table_entry_locked(kv_src_idx, slot_id, logical_page);
        if (old_phys < 0) return -1;
        if (kv_page_refcount_locked(old_phys) <= 1u) return old_phys;

        // NP-1 (RT1-D1-09): Mandatory full q4 drain BEFORE COW memcpy + page_table overwrite +
        // release_kv_page_locked so in-flight 2-deep CBs can never race CPU memcpy or memset(0)!
        if ((already_drained_io == nullptr || !(*already_drained_io)) && gpu_drain_cb) {
            if (slot_draining[slot_id]) return -1;
            const uint64_t gen0 = slot_gen[slot_id];
            SlotDrainGuard dg(this, slot_id);
            std::string drain_err;
            const bool ok = drain_in_flight_gpu_unlocked(lk, &drain_err);
            dg.release();
            if (!ok || !initialized || slot_gen[slot_id] != gen0) {
                return -1;
            }
            if (already_drained_io != nullptr) {
                *already_drained_io = true;
            }
            // Re-read after unlock/relock in case another thread updated the page table
            old_phys = get_page_table_entry_locked(kv_src_idx, slot_id, logical_page);
            if (old_phys < 0) return -1;
            if (kv_page_refcount_locked(old_phys) <= 1u) return old_phys;
        }

        const int32_t new_phys = alloc_kv_page_locked();
        if (new_phys < 0) return -1;

        const uint32_t rows = std::min(valid_rows, kPageRows);
        uint8_t* src_kv  = kv_page_ptr_locked(old_phys);
        uint8_t* dst_kv  = kv_page_ptr_locked(new_phys);
        uint8_t* src_idx = idx_page_ptr_locked(old_phys);
        uint8_t* dst_idx = idx_page_ptr_locked(new_phys);
        if (!src_kv || !dst_kv || !src_idx || !dst_idx) {
            (void)release_kv_page_locked(
                new_phys, completed_q4_signal_val.load(std::memory_order_acquire));
            return -1;
        }
        if (rows > 0u) {
            if (cfg.kv_codec_mode == kKvCodecNativeFp4) {
                std::memcpy(dst_kv, src_kv, static_cast<size_t>(rows) * abi.comp_row_bytes);
            } else {
                const uint32_t d_bytes = v41_kv_data_row_bytes_for_codec(cfg.kv_codec_mode);
                std::memcpy(dst_kv, src_kv, static_cast<size_t>(rows) * d_bytes);
                std::memcpy(dst_kv + static_cast<size_t>(kPageRows) * d_bytes,
                            src_kv + static_cast<size_t>(kPageRows) * d_bytes,
                            static_cast<size_t>(rows) * 2u);
            }
            if (cfg.idx_codec_mode == kIdxCodecNativeFp4) {
                std::memcpy(dst_idx, src_idx, static_cast<size_t>(rows) * abi.idx_row_bytes);
            } else {
                const uint32_t id_bytes = v41_idx_data_row_bytes_for_codec(cfg.idx_codec_mode);
                std::memcpy(dst_idx, src_idx, static_cast<size_t>(rows) * id_bytes);
                std::memcpy(dst_idx + static_cast<size_t>(kPageRows) * id_bytes,
                            src_idx + static_cast<size_t>(kPageRows) * id_bytes,
                            static_cast<size_t>(rows) * 2u);
            }
        }
        page_table_locked()[pt_off(kv_src_idx, slot_id, logical_page)] = new_phys;
        (void)release_kv_page_locked(old_phys, last_submitted_q4_signal_val.load(std::memory_order_acquire));
        metrics.cow_clones_performed++;
        return new_phys;
    }

    bool ensure_slot_pages_range_locked(std::unique_lock<std::mutex>& lk,
                                        uint32_t kv_src_idx, uint16_t slot_id,
                                        uint32_t c_start, uint32_t c_end,
                                        std::vector<uint32_t>* newly_allocated_lps_out,
                                        bool* already_drained_io = nullptr) {
        if (!initialized || kv_src_idx >= kNumKvSrcLayers || slot_id >= max_slots_locked()) {
            return false;
        }
        // RT2-D4-04 EXACT ZERO-CLONE GUARD: when c_start >= c_end (e.g. ratio=2 even pos after
        // 256-tok aligned fork), ZERO KV/Idx rows are written -> perform 0 allocations & 0 COW clones!
        if (c_start >= c_end) {
            return true;
        }
        const uint32_t lp_start = c_start >> 7;
        const uint32_t lp_end   = (c_end - 1u) >> 7;
        if (lp_end >= kMaxPagesPerSeq) {
            return false;
        }
        std::vector<uint32_t> newly_alloc_local;
        const uint64_t done_sig = completed_q4_signal_val.load(std::memory_order_acquire);
        auto rollback_local = [&]() {
            int32_t* pt = page_table_locked();
            for (uint32_t rlp : newly_alloc_local) {
                int32_t& ent = pt[pt_off(kv_src_idx, slot_id, rlp)];
                if (ent >= 0) {
                    (void)release_kv_page_locked(ent, done_sig);
                    ent = -1;
                }
            }
        };
        for (uint32_t lp = lp_start; lp <= lp_end; ++lp) {
            const int32_t cur = get_page_table_entry_locked(kv_src_idx, slot_id, lp);
            if (cur < 0) {
                const int32_t phys = alloc_kv_page_locked();
                if (phys < 0) {
                    rollback_local();
                    return false;
                }
                if (!set_page_table_entry_locked(kv_src_idx, slot_id, lp, phys)) {
                    (void)release_kv_page_locked(phys, done_sig);
                    rollback_local();
                    return false;
                }
                newly_alloc_local.push_back(lp);
            } else {
                const uint32_t valid_rows = (lp == lp_start) ? (c_start & (kPageRows - 1u)) : 0u;
                if (ensure_writable_page_locked(lk, kv_src_idx, slot_id, lp, valid_rows, already_drained_io) < 0) {
                    rollback_local();
                    return false;
                }
            }
        }
        if (newly_allocated_lps_out) {
            newly_allocated_lps_out->insert(
                newly_allocated_lps_out->end(), newly_alloc_local.begin(), newly_alloc_local.end());
        }
        return true;
    }

    struct SlotDrainGuard {
        Impl* self;
        uint16_t slot;
        uint64_t gen;
        bool active = false;
        SlotDrainGuard(Impl* s, uint16_t id)
            : self(s), slot(id), gen(s->slot_gen[id]), active(true) {
            self->slot_draining[slot] = true;
        }
        ~SlotDrainGuard() {
            release();
        }
        void release() {
            if (active) {
                if (self->slot_gen[slot] == gen) {
                    self->slot_draining[slot] = false;
                }
                active = false;
            }
        }
    };

    bool reset_slot_locked(std::unique_lock<std::mutex>& lk, uint16_t slot_id,
                           uint32_t* pages_freed_out = nullptr, bool skip_drain = false) {
        if (pages_freed_out) *pages_freed_out = 0u;
        if (!initialized || slot_id >= max_slots_locked()) return false;
        if (!skip_drain && slot_draining[slot_id]) return false;

        bool has_bound_pages = false;
        if (!skip_drain) {
            const int32_t* pt_chk = page_table_locked();
            for (uint32_t src = 0; src < kNumKvSrcLayers && !has_bound_pages; ++src) {
                const int32_t* row = pt_chk + pt_off(src, slot_id, 0u);
                for (uint32_t lp = 0; lp < kMaxPagesPerSeq; ++lp) {
                    if (row[lp] >= 0) {
                        has_bound_pages = true;
                        break;
                    }
                }
            }
        }
        const bool may_be_in_use =
            !skip_drain && (slot_active[slot_id] || (slot_pos_locked()[slot_id] >= 0) || has_bound_pages);
        if (may_be_in_use) {
            const uint64_t gen0 = slot_gen[slot_id];
            SlotDrainGuard dg(this, slot_id);
            std::string drain_err;
            const bool ok = drain_in_flight_gpu_unlocked(lk, &drain_err);
            dg.release();
            if (!ok) {
                std::fprintf(stderr,
                             "[StatePoolManager] reset_slot(%u) aborted (GPU still in flight): %s\n",
                             static_cast<unsigned>(slot_id), drain_err.c_str());
                return false;
            }
            if (!initialized || slot_gen[slot_id] != gen0) return false;
        }

        slot_pos_locked()[slot_id] = -1;
        slot_flags_locked()[slot_id] = slot_active[slot_id] ? kSlotFlagActive : 0u;
        int64_t* eh = engram_hist_locked() + static_cast<size_t>(slot_id) * kEngramHistoryDepth;
        eh[0] = -1LL; eh[1] = -1LL; eh[2] = -1LL;

        const uint64_t retire_sig = completed_q4_signal_val.load(std::memory_order_acquire);
        const size_t free_before_release = kv_free_list.size() + dirty_free_list.size() + pending_zero_pages.size();
        int32_t* pt = page_table_locked();
        for (uint32_t src = 0; src < kNumKvSrcLayers; ++src) {
            int32_t* row = pt + pt_off(src, slot_id, 0u);
            for (uint32_t lp = 0; lp < kMaxPagesPerSeq; ++lp) {
                if (row[lp] >= 0) {
                    (void)release_kv_page_locked(row[lp], retire_sig);
                    row[lp] = -1;
                }
            }
        }
        const size_t free_after_release = kv_free_list.size() + dirty_free_list.size() + pending_zero_pages.size();
        if (pages_freed_out && free_after_release >= free_before_release) {
            *pages_freed_out = static_cast<uint32_t>(free_after_release - free_before_release);
        }
        const size_t part_floats = static_cast<size_t>(kNumRatio2SrcLayers) * kHeadDim;
        std::memset(partial_kv_locked() + partial_fp32_offset(slot_id, 0u, 0u), 0, part_floats * sizeof(float));
        std::memset(partial_gate_locked() + partial_fp32_offset(slot_id, 0u, 0u), 0, part_floats * sizeof(float));
        if (slot_is_layered_dirty[slot_id] != 0u) {
            slot_is_layered_dirty[slot_id] = 0u;
            const uint32_t prev = paused_layered_count.load(std::memory_order_acquire);
            if (prev > 0u) paused_layered_count.fetch_sub(1u, std::memory_order_acq_rel);
        }
        in_flight_layer_cursor[slot_id] = 0u;
        slot_gen[slot_id]++;
        return true;
    }

    uint32_t admission_page_limit_locked() const noexcept {
        if (!initialized) return 0u;
        return omlx::statepool::compute_admission_page_limit(
            abi.n_kv_pages_cap, cfg.admission_watermark_pct);
    }

    uint32_t available_admission_pages_locked() const noexcept {
        if (!initialized) return 0u;
        // UP6-P8: Count pending_zero_pages + zero_in_flight_pages as logically free so a
        // 1M teardown (20,480 pages > 13,107 2% hysteresis floor) never causes false pauses!
        const uint64_t pending_z = uint64_t(pending_zero_pages.size()) + zero_in_flight_pages_count;
        const uint64_t effective_allocated =
            (uint64_t(metrics.allocated_kv_pages) > pending_z)
                ? (uint64_t(metrics.allocated_kv_pages) - pending_z) : 0ULL;
        const uint64_t limit = admission_page_limit_locked();
        const uint64_t committed = effective_allocated + uint64_t(reserved_pages_total);
        const uint64_t wm_avail = (limit > committed) ? (limit - committed) : 0ULL;
        const uint64_t free_pg = uint64_t(kv_free_list.size()) + uint64_t(dirty_free_list.size()) + pending_z;
        const uint64_t phys_avail = (free_pg > reserved_pages_total) ? (free_pg - reserved_pages_total) : 0ULL;
        return static_cast<uint32_t>(std::min(wm_avail, phys_avail));
    }

    void release_all(bool quarantine_live_gpu_objs = false) {
        std::unique_lock<std::shared_mutex> slk(slab_grow_mu_);
        if (quarantine_live_gpu_objs) {
            quarantine_metal_obj(rsScratch);
            for (id<MTLResidencySet> rs : rsIdxSlabs) quarantine_metal_obj(rs);
            for (id<MTLResidencySet> rs : rsKvSlabs)  quarantine_metal_obj(rs);
            quarantine_metal_obj(rsStatePool);
            quarantine_metal_obj(bAbi);
            quarantine_metal_obj(bSlotPos);
            quarantine_metal_obj(bSlotFlags);
            quarantine_metal_obj(bEngramHist);
            quarantine_metal_obj(bWinRing);
            quarantine_metal_obj(bPageTable);
            quarantine_metal_obj(bPartialKv);
            quarantine_metal_obj(bPartialGate);
            quarantine_metal_obj(bPrevTop512);
            quarantine_metal_obj(bPageRefcount);
            quarantine_metal_obj(bTopkIdx);
            quarantine_metal_obj(bCandidates);
            quarantine_metal_obj(bPartO);
            quarantine_metal_obj(bPartM);
            quarantine_metal_obj(bPartL);
            for (id<MTLBuffer> b : kvSlabs)  quarantine_metal_obj(b);
            for (id<MTLBuffer> b : idxSlabs) quarantine_metal_obj(b);
            quarantine_metal_obj(spareKvSlab);
            quarantine_metal_obj(spareIdxSlab);
            rsScratch = nil;
            rsIdxSlabs.clear();
            rsKvSlabs.clear();
            rsStatePool = nil;
        } else {
            teardown_residency_set(rsScratch);
            rsScratch = nil;
            for (id<MTLResidencySet> rs : rsIdxSlabs) teardown_residency_set(rs);
            rsIdxSlabs.clear();
            for (id<MTLResidencySet> rs : rsKvSlabs)  teardown_residency_set(rs);
            rsKvSlabs.clear();
            teardown_residency_set(rsStatePool);
            rsStatePool = nil;
        }

        bAbi = nil; bSlotPos = nil; bSlotFlags = nil; bEngramHist = nil;
        bWinRing = nil; bPageTable = nil; bPartialKv = nil; bPartialGate = nil;
        bPrevTop512 = nil;
        bPageRefcount = nil;
        bTopkIdx = nil; bCandidates = nil; bPartO = nil; bPartM = nil; bPartL = nil;
        kvSlabs.clear();
        idxSlabs.clear();
        kv_free_list.clear();
        dirty_free_list.clear();
        free_pos_idx.clear();
        page_fsm.clear();
        freed_ev_val.clear();
        last_submitted_q4_ev_val = 0ULL;
        slot_occ_cnt.fill(0u);
        slot_zone.fill(0u);
        free_32pg_bitset.fill(0ULL);
        tail_borrowed_pages = 0u;
        bg_pinned_pages = 0u;
        evictable_cache_pages = 0u;
        saver_pin_counts.clear();
        reservation_queue.clear();
        active_reservations.clear();
        reserved_pages_total = 0u;
        backfills_ahead_of_head = 0u;
        in_hysteresis_pause = false;
        freed_ring_hdrs.fill(nullptr);
        freed_ring_entries.fill(nullptr);
        freed_ring_gpu_addrs.fill(0ULL);
        freed_ring_signal_seq.fill(0ULL);
        freed_ring_count = 0u;
        spareKvSlab = nil;
        spareIdxSlab = nil;
        has_spare_slab = false;
        growing_kv_slab = false;
        lazy_freed_pages = 0ULL;
        cpu_slot_pos_mirror.fill(-1);
        slab_allocators.clear();
        slab_states.fill(SlabState::kSlabDetached);
        for (auto& sp : slab_pins) {
            sp.io_state.store(0u, std::memory_order_relaxed);
            sp.commit_state.store(0u, std::memory_order_relaxed);
            sp.quarantine_cnt.store(0u, std::memory_order_relaxed);
        }
        page_gen_vec.clear();
        page_flags_vec.clear();
        for (auto& row : max_lp) row.fill(0u);
        total_free_pages = 0u;
        persist_pool_storage.stop();
        submitted_cb_seq.store(0u, std::memory_order_relaxed);
        cached_alloc_ev_seq.store(0u, std::memory_order_relaxed);
        slot_active.fill(false);
        slot_draining.fill(false);
        in_flight_layer_cursor.fill(0u);
        slot_is_layered_dirty.fill(0u);
        paused_layered_count.store(0u, std::memory_order_release);
        pending_zero_pages.clear();
        zero_in_flight_batches.clear();
        zero_in_flight_pages_count = 0ULL;
        last_submitted_q4_signal_val.store(0ULL, std::memory_order_release);
        completed_q4_signal_val.store(0ULL, std::memory_order_release);
        reclaimable_gpu_pin_pages.store(0u, std::memory_order_release);
        for (uint64_t& g : slot_gen) ++g;
        layer_stages.fill(LayerKvStage::kIdle);
        std::memset(&abi, 0, sizeof(abi));
        metrics = StatePoolMetrics{};
        initialized = false;
    }

    // Build Design B grouped residency sets (Set 20: KV slabs 0..2 <= 13.50 GiB,
    // Set 21: KV slabs 3..4 <= 9.00 GiB, Set 22: all Idx slabs <= 5.3125 GiB).
    // Commits & calls requestResidency on NEW sets BEFORE tearing down old sets.
    bool rebuild_design_b_private_sets(std::string* err_out);
};

StatePoolManager::StatePoolManager() : impl_(new Impl()) {}

StatePoolManager::~StatePoolManager() {
    if (impl_ && impl_->alive_flag) {
        impl_->alive_flag->store(false, std::memory_order_release);
    }
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

void StatePoolManager::set_gpu_drain_callback(GpuDrainCallback cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->gpu_drain_cb = std::move(cb);
}

static id<MTLBuffer> alloc_shared_untracked(id<MTLDevice> dev, uint64_t bytes, std::string* err_out, const char* name) {
    constexpr MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> buf = [dev newBufferWithLength:static_cast<NSUInteger>(bytes) options:opts];
    if (!buf && err_out) {
        std::ostringstream oss;
        oss << "Failed to allocate Metal buffer '" << name << "' (" << bytes << " bytes)";
        *err_out = oss.str();
    }
    return buf;
}

static id<MTLResidencySet> make_residency_set(id<MTLDevice> dev, const std::vector<id<MTLBuffer>>& bufs,
                                              std::string* err_out, const char* name) {
    MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
    desc.initialCapacity = static_cast<NSUInteger>(std::max<size_t>(bufs.size(), 4));
    NSError* err = nil;
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:desc error:&err];
    if (!rs) {
        if (err_out) {
            *err_out = std::string("Failed to create MTLResidencySet '") + name + "': " +
                       (err ? err.localizedDescription.UTF8String : "unknown");
        }
        return nil;
    }
    for (id<MTLBuffer> b : bufs) {
        if (b) [rs addAllocation:b];
    }
    [rs commit];
    [rs requestResidency];
    return rs;
}

bool StatePoolManager::Impl::rebuild_design_b_private_sets(std::string* err_out) {
    if (!cfg.create_private_residency_sets) return true;

    // Design B KV grouping: matches kv_slab_group0_buffers() / kv_slab_group1_buffers()
    // via v41_kv_group0_slab_count() so Track A (<= 5 slabs @ 4.5 GiB -> 3+2) and
    // TB-2 11-slab configs (TQ3 -> 7+4, TQ2 -> 11+0) both stay in Set20/Set21 (<= 23 GiB)
    // with zero collision into Set22_DesignB_IdxGroup_0 / Set23.
    std::vector<std::vector<id<MTLBuffer>>> kv_groups;
    {
        const uint64_t slab0_bytes = kvSlabs.empty() ? 0ULL : static_cast<uint64_t>(kvSlabs[0].length);
        const uint32_t grp0_max = v41_kv_group0_slab_count(static_cast<uint32_t>(kvSlabs.size()), slab0_bytes);
        std::vector<id<MTLBuffer>> cur;
        uint64_t cur_bytes = 0ULL;
        for (size_t s = 0; s < kvSlabs.size(); ++s) {
            const uint64_t b_len = static_cast<uint64_t>(kvSlabs[s].length);
            const bool split_at_grp0 = (kv_groups.empty() && s == static_cast<size_t>(grp0_max));
            const bool group_full =
                (!cur.empty()) &&
                (split_at_grp0 || (cur_bytes + b_len > kMaxSetBytes));
            if (group_full) {
                kv_groups.push_back(std::move(cur));
                cur.clear();
                cur_bytes = 0ULL;
            }
            cur.push_back(kvSlabs[s]);
            cur_bytes += b_len;
        }
        if (!cur.empty()) kv_groups.push_back(std::move(cur));
    }

    // Design B Idx grouping: Set 22 holds ALL idx slabs (<= 5.3125 GiB << 23 GiB).
    std::vector<std::vector<id<MTLBuffer>>> idx_groups;
    {
        std::vector<id<MTLBuffer>> cur;
        uint64_t cur_bytes = 0ULL;
        for (size_t s = 0; s < idxSlabs.size(); ++s) {
            const uint64_t b_len = static_cast<uint64_t>(idxSlabs[s].length);
            if (!cur.empty() && cur_bytes + b_len > kMaxSetBytes) {
                idx_groups.push_back(std::move(cur));
                cur.clear();
                cur_bytes = 0ULL;
            }
            cur.push_back(idxSlabs[s]);
            cur_bytes += b_len;
        }
        if (!cur.empty()) idx_groups.push_back(std::move(cur));
    }

    std::vector<id<MTLResidencySet>> new_kv_sets;
    new_kv_sets.reserve(kv_groups.size());
    for (size_t g = 0; g < kv_groups.size(); ++g) {
        std::string nm = "Set" + std::to_string(20u + g) + "_DesignB_KvGroup_" + std::to_string(g);
        id<MTLResidencySet> rs = make_residency_set(device, kv_groups[g], err_out, nm.c_str());
        if (!rs) {
            for (id<MTLResidencySet> r : new_kv_sets) teardown_residency_set(r);
            return false;
        }
        new_kv_sets.push_back(rs);
    }

    std::vector<id<MTLResidencySet>> new_idx_sets;
    new_idx_sets.reserve(idx_groups.size());
    for (size_t g = 0; g < idx_groups.size(); ++g) {
        std::string nm = "Set22_DesignB_IdxGroup_" + std::to_string(g);
        id<MTLResidencySet> rs = make_residency_set(device, idx_groups[g], err_out, nm.c_str());
        if (!rs) {
            for (id<MTLResidencySet> r : new_idx_sets) teardown_residency_set(r);
            for (id<MTLResidencySet> r : new_kv_sets)  teardown_residency_set(r);
            return false;
        }
        new_idx_sets.push_back(rs);
    }

    // All new sets are committed & requested resident — now tear down replaced sets cleanly!
    for (id<MTLResidencySet> old_rs : rsKvSlabs)  teardown_residency_set(old_rs);
    for (id<MTLResidencySet> old_rs : rsIdxSlabs) teardown_residency_set(old_rs);
    rsKvSlabs  = std::move(new_kv_sets);
    rsIdxSlabs = std::move(new_idx_sets);
    return true;
}

uint64_t StatePoolManager::query_recommended_max_working_set_bytes(id<MTLDevice> dev) noexcept {
    constexpr uint64_t kFallback480GiB = (480ULL << 30);
    id<MTLDevice> d = dev ? dev : MTLCreateSystemDefaultDevice();
    if (d != nil) {
        const uint64_t live_ws = static_cast<uint64_t>(d.recommendedMaxWorkingSetSize);
        if (live_ws > 0ULL) return live_ws;
    }
    return kFallback480GiB;
}

uint64_t StatePoolManager::recommended_max_working_set_bytes() const noexcept {
    return query_recommended_max_working_set_bytes(impl_ ? impl_->device : nil);
}

bool StatePoolManager::init(const StatePoolConfig& cfg, std::string* err_out) {
    return init_with_device(cfg, nil, err_out);
}

bool StatePoolManager::init_with_device(const StatePoolConfig& cfg, id<MTLDevice> shared_device, std::string* err_out) {
    @autoreleasepool {
        shutdown();

        id<MTLDevice> dev = shared_device ? shared_device : MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err_out) *err_out = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        impl_->device = dev;
        impl_->cfg = cfg;

        // Hard shift-UB guard (BUG-07) + Design B POT boundary guard (idx_slab_shift >= kv_slab_shift):
        if (cfg.kv_slab_shift >= 32u || cfg.idx_slab_shift >= 32u) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Invalid slab shift config: kv_slab_shift=" << cfg.kv_slab_shift
                    << ", idx_slab_shift=" << cfg.idx_slab_shift << " (must be < 32)";
                *err_out = oss.str();
            }
            return false;
        }
        if (cfg.idx_slab_shift > 0u && cfg.kv_slab_shift > 0u && cfg.idx_slab_shift < cfg.kv_slab_shift) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Invalid slab shift config: idx_slab_shift (" << cfg.idx_slab_shift
                    << ") must be >= kv_slab_shift (" << cfg.kv_slab_shift
                    << ") so lazy KV slab growth never crosses multiple Idx slab boundaries";
                *err_out = oss.str();
            }
            return false;
        }

        // Hard paired-page invariant (DEV-17 #7): KV & Idx pools share physical page IDs via page_table[4][256][16384].
        if (cfg.n_kv_pages_cap == 0u || cfg.n_idx_pages_cap != cfg.n_kv_pages_cap) {
            if (err_out) {
                std::ostringstream oss;
                oss << "Invalid page pool config: n_idx_pages_cap (" << cfg.n_idx_pages_cap
                    << ") must equal n_kv_pages_cap (" << cfg.n_kv_pages_cap
                    << ") > 0 for paired KV/Idx physical page IDs";
                *err_out = oss.str();
            }
            return false;
        }

        // D-0027#3: Reconcile max_slots and legacy max_batch (0u = unset sentinel; fail closed on conflict!)
        uint32_t ms = cfg.max_slots;
        if (cfg.max_batch != 0u) {
            if (cfg.max_slots != 32u && cfg.max_slots != cfg.max_batch) {
                if (err_out) {
                    *err_out = "Conflicting StatePoolConfig::max_slots (" + std::to_string(cfg.max_slots) +
                               ") and max_batch (" + std::to_string(cfg.max_batch) + ")";
                }
                return false;
            }
            ms = cfg.max_batch;
        }
        if (ms == 0u || ms > kMaxBatch) {
            if (err_out) {
                *err_out = "Invalid StatePoolConfig::max_slots (must be in [1..kMaxBatch])";
            }
            return false;
        }
        impl_->cfg.max_slots = ms;
        impl_->cfg.max_batch = ms;

        // AST-23: Validate TB-2 kv_rot_attn_mode fail-closed!
        if (cfg.kv_rot_attn_mode > kKvRotAttnB2WoaAbsorbed) {
            if (err_out) {
                *err_out = "Invalid StatePoolConfig::kv_rot_attn_mode (must be in [0..1])";
            }
            return false;
        }
        if (cfg.kv_codec_mode == kKvCodecNativeFp4 && cfg.kv_rot_attn_mode == kKvRotAttnB2WoaAbsorbed) {
            if (err_out) {
                *err_out = "StatePoolConfig::kv_rot_attn_mode=kKvRotAttnB2WoaAbsorbed requires active TB-2 kv_codec_mode (TQ3/TQ2)";
            }
            return false;
        }

        // Core BatchedV41StatePool fixed buffers (Set 22' merged w/ Idx: ~0.091G @ 32, <= 0.725G @ 256!)
        const uint64_t sz_abi          = 4096ULL;
        const uint64_t sz_slot_pos     = static_cast<uint64_t>(ms) * sizeof(int32_t);
        const uint64_t sz_slot_flags   = static_cast<uint64_t>(ms) * sizeof(uint32_t);
        const uint64_t sz_engram_hist  = static_cast<uint64_t>(ms) * kEngramHistoryDepth * sizeof(int64_t);
        const uint64_t sz_win_ring     = static_cast<uint64_t>(kNumLayers) * ms * kWinSize * kWinRowBytes;
        const uint64_t sz_page_table   = static_cast<uint64_t>(kNumKvSrcLayers) * ms * kMaxPagesPerSeq * sizeof(int32_t);
        const uint64_t sz_partial_kv   = static_cast<uint64_t>(ms) * kNumRatio2SrcLayers * kHeadDim * sizeof(float);
        const uint64_t sz_partial_gate = sz_partial_kv;                                                  // 1.5 MiB (3.0 MiB pair at 256!)
        const uint64_t sz_prev_top512  = static_cast<uint64_t>(kPrevTop512Bytes);                        // 2.0 MiB (UP3-P5/P2 in Set 23!)
        const uint32_t kv_row_bytes  = v41_kv_row_bytes_for_codec(cfg.kv_codec_mode);
        const uint32_t idx_row_bytes = v41_idx_row_bytes_for_codec(cfg.idx_codec_mode);
        // Upfront 655,360 refcounts = 2.50 MiB static (Track A default), scaling to 1,441,792 (>=1.37M)
        // when TB-2 opt-in KV codec is active so 38..60 x 1Mi never overflows refcount table!
        const uint32_t min_ref_for_codec = v41_max_ref_pages_for_codec(cfg.kv_codec_mode);
        const uint32_t n_max_ref_pages = std::max(cfg.n_kv_pages_cap, std::max(cfg.max_ref_pages, min_ref_for_codec));
        const uint64_t sz_refcount     = static_cast<uint64_t>(n_max_ref_pages) * sizeof(uint32_t);

        const uint64_t state_pool_set_bytes =
            sz_abi + sz_slot_pos + sz_slot_flags + sz_engram_hist + sz_win_ring +
            sz_page_table + sz_partial_kv + sz_partial_gate + sz_prev_top512;

        if (state_pool_set_bytes > kStatePoolResidencyCapBytes) {
            if (err_out) {
                std::ostringstream oss;
                oss << "StatePool residency set size (" << state_pool_set_bytes
                    << " B) exceeds v3 0.725 GiB cap (" << kStatePoolResidencyCapBytes << " B)";
                *err_out = oss.str();
            }
            return false;
        }

        impl_->bAbi          = alloc_shared_untracked(dev, sz_abi, err_out, "abi");
        impl_->bSlotPos      = alloc_shared_untracked(dev, sz_slot_pos, err_out, "slot_pos");
        impl_->bSlotFlags    = alloc_shared_untracked(dev, sz_slot_flags, err_out, "slot_flags");
        impl_->bEngramHist   = alloc_shared_untracked(dev, sz_engram_hist, err_out, "engram_hist");
        impl_->bWinRing      = alloc_shared_untracked(dev, sz_win_ring, err_out, "win_ring");
        impl_->bPageTable    = alloc_shared_untracked(dev, sz_page_table, err_out, "page_table");
        impl_->bPartialKv    = alloc_shared_untracked(dev, sz_partial_kv, err_out, "partial_kv_fp32");
        impl_->bPartialGate  = alloc_shared_untracked(dev, sz_partial_gate, err_out, "partial_gate_fp32");
        impl_->bPrevTop512   = alloc_shared_untracked(dev, sz_prev_top512, err_out, "prev_top512");
        impl_->bPageRefcount = alloc_shared_untracked(dev, sz_refcount, err_out, "page_refcount");

        if (!impl_->bAbi || !impl_->bSlotPos || !impl_->bSlotFlags || !impl_->bEngramHist ||
            !impl_->bWinRing || !impl_->bPageTable || !impl_->bPartialKv || !impl_->bPartialGate ||
            !impl_->bPrevTop512 || !impl_->bPageRefcount) {
            impl_->release_all();
            return false;
        }

        // Initialize canonical sentinel values
        auto* sp_pos = static_cast<int32_t*>(impl_->bSlotPos.contents);
        for (uint32_t s = 0; s < ms; ++s) sp_pos[s] = -1;
        std::memset(impl_->bSlotFlags.contents, 0, sz_slot_flags);

        auto* eh = static_cast<int64_t*>(impl_->bEngramHist.contents);
        for (uint32_t i = 0; i < ms * kEngramHistoryDepth; ++i) eh[i] = -1LL;

        auto* pt = static_cast<int32_t*>(impl_->bPageTable.contents);
        const size_t pt_elems = static_cast<size_t>(kNumKvSrcLayers) * ms * kMaxPagesPerSeq;
        for (size_t i = 0; i < pt_elems; ++i) pt[i] = -1;

        std::memset(impl_->bPartialKv.contents, 0, sz_partial_kv);
        std::memset(impl_->bPartialGate.contents, 0, sz_partial_gate);
        std::memset(impl_->bPrevTop512.contents, 0xFF, sz_prev_top512); // -1 int32 sentinel
        std::memset(impl_->bPageRefcount.contents, 0, sz_refcount);

        if (cfg.create_private_residency_sets) {
            impl_->rsStatePool = make_residency_set(
                dev,
                {impl_->bAbi, impl_->bSlotPos, impl_->bSlotFlags, impl_->bEngramHist, impl_->bWinRing,
                 impl_->bPageTable, impl_->bPartialKv, impl_->bPartialGate, impl_->bPrevTop512},
                err_out, "Set23_BatchedV41StatePool");
            if (!impl_->rsStatePool) {
                impl_->release_all();
                return false;
            }
        }

        // Allocate multi-slab KV page pool (Design B grouped residency sets <= 23 GiB/set #4211!)
        const uint32_t kv_pages_per_slab = (cfg.kv_slab_shift > 0u) ? (1u << cfg.kv_slab_shift) : cfg.n_kv_pages_cap;
        const uint32_t n_kv_slabs = std::max(1u, (cfg.n_kv_pages_cap + kv_pages_per_slab - 1u) / kv_pages_per_slab);
        if (n_kv_slabs > 16u) {
            if (err_out) *err_out = "KV page pool exceeds 16 slabs in BatchedV41StatePool";
            impl_->release_all();
            return false;
        }
        uint64_t total_kv_bytes = 0;
        uint32_t rem_kv = cfg.n_kv_pages_cap;
        for (uint32_t s = 0; s < n_kv_slabs; ++s) {
            const uint32_t pages_in_slab = std::min(rem_kv, kv_pages_per_slab);
            const uint64_t bytes = static_cast<uint64_t>(pages_in_slab) * kPageRows * kv_row_bytes;
            if (bytes > kMaxSetBytes) {
                if (err_out) *err_out = "KV slab exceeds 23 GiB residency set limit (#4211)";
                impl_->release_all();
                return false;
            }
            id<MTLBuffer> slab = alloc_shared_untracked(dev, bytes, err_out, "kv_page_slab");
            if (!slab) { impl_->release_all(); return false; }
            impl_->kvSlabs.push_back(slab);
            total_kv_bytes += bytes;
            rem_kv -= pages_in_slab;
        }

        // Allocate multi-slab Idx page pool (supports 1..4 in idx_page_slab_ptrs + 4..7 in idx_page_slab_ptrs_hi!)
        const uint32_t idx_pages_per_slab = (cfg.idx_slab_shift > 0u) ? (1u << cfg.idx_slab_shift) : cfg.n_idx_pages_cap;
        const uint32_t n_idx_slabs = std::max(1u, (cfg.n_idx_pages_cap + idx_pages_per_slab - 1u) / idx_pages_per_slab);
        if (n_idx_slabs > 8u) {
            if (err_out) *err_out = "Idx page pool exceeds 8 slabs (lo[4]+hi[4]) in BatchedV41StatePool";
            impl_->release_all();
            return false;
        }
        uint64_t total_idx_bytes = 0;
        uint32_t rem_idx = cfg.n_idx_pages_cap;
        for (uint32_t s = 0; s < n_idx_slabs; ++s) {
            const uint32_t pages_in_slab = std::min(rem_idx, idx_pages_per_slab);
            const uint64_t bytes = static_cast<uint64_t>(pages_in_slab) * kPageRows * idx_row_bytes;
            if (bytes > kMaxSetBytes) {
                if (err_out) *err_out = "Idx slab exceeds 23 GiB residency set limit (#4211)";
                impl_->release_all();
                return false;
            }
            id<MTLBuffer> slab = alloc_shared_untracked(dev, bytes, err_out, "idx_page_slab");
            if (!slab) { impl_->release_all(); return false; }
            impl_->idxSlabs.push_back(slab);
            total_idx_bytes += bytes;
            rem_idx -= pages_in_slab;
        }

        // Build Design B grouped KV (Sets 20..21) and Idx (Set 22) residency sets
        if (!impl_->rebuild_design_b_private_sets(err_out)) {
            impl_->release_all();
            return false;
        }

        // Allocate Set 24 decode scratch buffers (topk_idx, candidates, FP32 Split-K partials)
        if (cfg.splitk_max_slices != 128u) {
            if (err_out) {
                *err_out = "splitk_max_slices must equal 128u to match B=1 Last-Arriver counter tail at part_m + 8192";
            }
            impl_->release_all();
            return false;
        }
        const uint32_t max_slices = 128u;
        const uint64_t sz_topk    = static_cast<uint64_t>(ms) * kIdxTopK * sizeof(int32_t);
        const uint64_t sz_cand    = static_cast<uint64_t>(ms) * kCandTopKBlocks * sizeof(int32_t);
        const uint64_t sz_part_o  = static_cast<uint64_t>(max_slices) * kNumHeads * kHeadDim * sizeof(float);
        const uint64_t sz_part_ml = static_cast<uint64_t>(max_slices) * kNumHeads * sizeof(float);

        impl_->bTopkIdx    = alloc_shared_untracked(dev, sz_topk, err_out, "topk_idx");
        impl_->bCandidates = alloc_shared_untracked(dev, sz_cand, err_out, "candidates");
        impl_->bPartO      = alloc_shared_untracked(dev, sz_part_o, err_out, "splitk_part_o");
        // +32768 B tail for B=1..128 (B*SK<=128) per-(b,h) self-resetting Last-Arriver counters (part_m + max_slices*64)
        impl_->bPartM      = alloc_shared_untracked(dev, sz_part_ml + 32768u, err_out, "splitk_part_m");
        impl_->bPartL      = alloc_shared_untracked(dev, sz_part_ml, err_out, "splitk_part_l");
        if (!impl_->bTopkIdx || !impl_->bCandidates || !impl_->bPartO || !impl_->bPartM || !impl_->bPartL) {
            impl_->release_all();
            return false;
        }
        std::memset(impl_->bPartM.contents, 0, sz_part_ml + 32768u);
        auto* tk = static_cast<int32_t*>(impl_->bTopkIdx.contents);
        for (size_t i = 0; i < static_cast<size_t>(ms) * kIdxTopK; ++i) tk[i] = -1;
        auto* cd = static_cast<int32_t*>(impl_->bCandidates.contents);
        for (size_t i = 0; i < static_cast<size_t>(ms) * kCandTopKBlocks; ++i) cd[i] = -1;

        if (cfg.create_private_residency_sets) {
            impl_->rsScratch = make_residency_set(
                dev,
                {impl_->bPageRefcount, impl_->bTopkIdx, impl_->bCandidates, impl_->bPartO, impl_->bPartM, impl_->bPartL},
                err_out, "Set24_P2Scratch");
            if (!impl_->rsScratch) { impl_->release_all(); return false; }
        }

        // Populate canonical BatchedV41StatePool ABI struct (100% single source of truth!)
        BatchedV41StatePool& a = impl_->abi;
        std::memset(&a, 0, sizeof(a));
        a.slot_pos_ptr          = impl_->bSlotPos.gpuAddress;
        a.slot_flags_ptr        = impl_->bSlotFlags.gpuAddress;
        a.engram_hist_ptr       = impl_->bEngramHist.gpuAddress;
        a.win_ring_ptr          = impl_->bWinRing.gpuAddress;
        a.page_table_ptr        = impl_->bPageTable.gpuAddress;
        a.partial_kv_fp32_ptr   = impl_->bPartialKv.gpuAddress;
        a.partial_gate_fp32_ptr = impl_->bPartialGate.gpuAddress;
        a.prev_top512_ptr       = impl_->bPrevTop512.gpuAddress;
        a.kv_page_pool_ptr      = impl_->kvSlabs[0].gpuAddress;
        a.idx_page_pool_ptr     = impl_->idxSlabs[0].gpuAddress;
        a.page_refcount_ptr     = impl_->bPageRefcount.gpuAddress;
        for (size_t s = 0; s < impl_->kvSlabs.size(); ++s) {
            a.kv_page_slab_ptrs[s] = impl_->kvSlabs[s].gpuAddress;
        }
        for (size_t s = 0; s < impl_->idxSlabs.size(); ++s) {
            if (s < 4u) {
                a.idx_page_slab_ptrs[s] = impl_->idxSlabs[s].gpuAddress;
            } else if (s < 8u) {
                a.idx_page_slab_ptrs_hi[s - 4u] = impl_->idxSlabs[s].gpuAddress;
            }
        }
        a.splitk_part_o_ptr     = impl_->bPartO.gpuAddress;
        a.splitk_part_m_ptr     = impl_->bPartM.gpuAddress;
        a.splitk_part_l_ptr     = impl_->bPartL.gpuAddress;
        a.max_batch             = ms;
        a.max_pages_per_seq     = kMaxPagesPerSeq;
        a.page_rows             = kPageRows;
        a.win_size              = kWinSize;
        a.win_row_bytes         = kWinRowBytes;
        a.comp_row_bytes        = kv_row_bytes;
        a.idx_row_bytes         = idx_row_bytes;
        // RT1-D4-05 / RT2-D4-03 Bug B FIX: ALWAYS bake POT slab shift/mask from slab 0 so lazy
        // growth 1 -> 5 slabs NEVER invalidates shader bitshift indexing!
        a.kv_slab_shift         = cfg.kv_slab_shift;
        a.kv_slab_mask          = (a.kv_slab_shift > 0u) ? ((1u << a.kv_slab_shift) - 1u) : 0xFFFFFFFFu;
        a.idx_slab_shift        = cfg.idx_slab_shift;
        a.idx_slab_mask         = (a.idx_slab_shift > 0u) ? ((1u << a.idx_slab_shift) - 1u) : 0xFFFFFFFFu;
        a.n_kv_pages_cap        = cfg.n_kv_pages_cap;
        a.n_idx_pages_cap       = cfg.n_idx_pages_cap;
        a.n_max_ref_pages       = n_max_ref_pages;
        a.splitk_max_sk         = max_slices;
        a.active_kv_slabs       = static_cast<uint32_t>(impl_->kvSlabs.size());
        a.freed_pages_ring_ptr  = impl_->freed_ring_gpu_addrs[0];
        std::memcpy(impl_->bAbi.contents, &a, sizeof(a));

        // Populate LIFO paired physical page free list + UP3-P2 4-state FSM & Two-Zone bitset!
        impl_->kv_free_list.clear();
        impl_->kv_free_list.reserve(cfg.n_kv_pages_cap);
        impl_->dirty_free_list.clear();
        impl_->free_pos_idx.assign(cfg.n_kv_pages_cap, -1);
        impl_->page_fsm.assign(cfg.n_kv_pages_cap, KvPageFsmState::CLEAN_FREE);
        impl_->freed_ev_val.assign(cfg.n_kv_pages_cap, 0ULL);
        impl_->saver_pin_counts.assign(cfg.n_kv_pages_cap, 0u);
        impl_->slot_occ_cnt.fill(0u);
        impl_->slot_zone.fill(static_cast<uint8_t>(TwoZoneSlotTag::kFree));
        impl_->free_32pg_bitset.fill(0ULL);
        impl_->tail_borrowed_pages = 0u;
        impl_->bg_pinned_pages = 0u;
        impl_->evictable_cache_pages = 0u;
        const uint32_t init_slots = std::min<uint32_t>(
            cfg.n_kv_pages_cap / kTwoZoneSuperRunPages, kTwoZoneMaxSlots);
        for (uint32_t s = 0u; s < init_slots; ++s) {
            impl_->free_32pg_bitset[s >> 6] |= (1ULL << (s & 63u));
        }
        // Push [0 .. cap-1] so top-of-stack pops high tail pages first, leaving low bottom-up
        // slots free for contiguous 32-pg/64-pg DMA runs!
        for (uint32_t i = 0; i < cfg.n_kv_pages_cap; ++i) {
            impl_->push_free_page_locked(impl_->kv_free_list, static_cast<int32_t>(i));
        }
        impl_->refresh_two_zone_metrics_locked();

        // Initialize UP7-P7 per-slab order=5 allocators + page_gen/page_flags + UP7-P5 QuarantineRing & ShadowSlotFsm
        impl_->slab_allocators.clear();
        impl_->slab_allocators.resize(impl_->kvSlabs.size());
        impl_->slab_states.fill(SlabState::kSlabDetached);
        impl_->total_free_pages = 0u;
        uint32_t rem_slab_pages = cfg.n_kv_pages_cap;
        const uint32_t per_slab_pg = (cfg.kv_slab_shift > 0u) ? (1u << cfg.kv_slab_shift) : cfg.n_kv_pages_cap;
        for (uint32_t s = 0u; s < static_cast<uint32_t>(impl_->kvSlabs.size()); ++s) {
            const uint32_t pages_in_slab = std::min(rem_slab_pages, per_slab_pg);
            impl_->slab_allocators[s].init(pages_in_slab, true);
            if (s < kMaxTrackedSlabs) {
                impl_->slab_states[s] = SlabState::kSlabActive;
                impl_->slab_pins[s].io_state.store(0u, std::memory_order_relaxed);
                impl_->slab_pins[s].commit_state.store(0u, std::memory_order_relaxed);
                impl_->slab_pins[s].quarantine_cnt.store(0u, std::memory_order_relaxed);
                impl_->compaction_backoff[s] = CompactionBackoffState{};
            }
            impl_->total_free_pages += pages_in_slab;
            rem_slab_pages -= pages_in_slab;
        }
        impl_->page_gen_vec.assign(n_max_ref_pages, 1u);
        impl_->page_flags_vec.assign(n_max_ref_pages, 0u);
        for (auto& row : impl_->max_lp) row.fill(0u);
        impl_->compaction_epoch_val = 0ULL;
        (void)impl_->qring.init(n_max_ref_pages, cfg.kv_slab_shift);
        impl_->stop_table_storage.clear();
        impl_->cpu_slot_pos_mirror.fill(-1);

        impl_->metrics.state_pool_set_bytes    = state_pool_set_bytes;
        impl_->metrics.kv_pool_bytes           = total_kv_bytes;
        impl_->metrics.idx_pool_bytes          = total_idx_bytes;
        impl_->metrics.scratch_set_bytes       = sz_refcount + sz_topk + sz_cand + sz_part_o + 2ULL * sz_part_ml + 4096ULL;
        impl_->metrics.recommended_max_working_set_bytes = query_recommended_max_working_set_bytes(dev);
        impl_->metrics.gpu_freed_pages_drained = 0ULL;
        impl_->metrics.active_slots            = 0;
        impl_->metrics.allocated_kv_pages      = 0;
        impl_->metrics.allocated_idx_pages     = 0;
        impl_->metrics.cow_clones_performed    = 0;
        impl_->metrics.kv_residency_set_count  = static_cast<uint32_t>(impl_->rsKvSlabs.size());
        impl_->metrics.idx_residency_set_count = static_cast<uint32_t>(impl_->rsIdxSlabs.size());
        impl_->metrics.active_kv_slabs         = static_cast<uint32_t>(impl_->kvSlabs.size());
        impl_->metrics.active_idx_slabs        = static_cast<uint32_t>(impl_->idxSlabs.size());
        impl_->metrics.reserved_pages          = 0u;
        impl_->metrics.queued_reservations     = 0u;
        impl_->metrics.preemptions_performed   = 0u;

        impl_->slot_active.fill(false);
        impl_->layer_stages.fill(LayerKvStage::kIdle);
        impl_->initialized = true;
        return true;
    }
}

void StatePoolManager::shutdown() {
    @autoreleasepool {
        if (impl_) {
            std::unique_lock<std::mutex> lk(impl_->mu);
            bool timed_out = false;
            if (impl_->initialized) {
                std::string drain_err;
                if (!impl_->drain_in_flight_gpu_unlocked(lk, &drain_err)) {
                    timed_out = true;
                    std::fprintf(stderr,
                                 "[StatePoolManager] shutdown(): in-flight GPU drain timed out (quarantining buffers): %s\n",
                                 drain_err.c_str());
                }
            }
            impl_->release_all(/*quarantine_live_gpu_objs=*/timed_out);
        }
    }
}

bool StatePoolManager::grow_lazy_kv_slab(std::string* err_out) {
    return grow_lazy_kv_slab_with_external_residency({}, err_out);
}

bool StatePoolManager::grow_lazy_kv_slab_with_external_residency(
    const ExternalKvSlabCommitCallback& commit_cb,
    std::string* err_out)
{
    @autoreleasepool {
        if (!impl_) {
            if (err_out) *err_out = "StatePoolManager not initialized";
            return false;
        }
        std::unique_lock<std::mutex> lk(impl_->mu);
        if (!impl_->initialized) {
            if (err_out) *err_out = "StatePoolManager not initialized";
            return false;
        }
        const uint32_t kv_shift = impl_->abi.kv_slab_shift;
        if (kv_shift == 0u || kv_shift >= 32u) {
            if (err_out) *err_out = "grow_lazy_kv_slab requires non-zero POT kv_slab_shift";
            return false;
        }
        const uint32_t idx_shift = impl_->abi.idx_slab_shift;
        if (idx_shift > 0u && idx_shift < kv_shift) {
            if (err_out) {
                *err_out = "grow_lazy_kv_slab requires idx_slab_shift >= kv_slab_shift";
            }
            return false;
        }
        const uint32_t kv_pages_per_slab = 1u << kv_shift;
        const uint32_t cur_slabs = static_cast<uint32_t>(impl_->kvSlabs.size());
        const uint32_t codec_max_slabs = v41_max_kv_slabs_for_codec(impl_->cfg.kv_codec_mode);
        const uint32_t max_slabs = std::min<uint32_t>(std::max(impl_->cfg.max_kv_slabs, codec_max_slabs), 16u);
        if (cur_slabs >= max_slabs) {
            if (err_out) {
                *err_out = "KV pool already at max_kv_slabs (" + std::to_string(max_slabs) + ")";
            }
            return false;
        }
        const uint32_t old_cap = impl_->abi.n_kv_pages_cap;
        if (old_cap != cur_slabs * kv_pages_per_slab) {
            if (err_out) {
                *err_out = "grow_lazy_kv_slab requires existing slabs to be full POT multiples of (1 << kv_slab_shift)";
            }
            return false;
        }
        const uint32_t new_cap = old_cap + kv_pages_per_slab;
        if (new_cap > impl_->abi.n_max_ref_pages) {
            if (err_out) {
                *err_out = "grow_lazy_kv_slab would exceed static n_max_ref_pages (" +
                           std::to_string(impl_->abi.n_max_ref_pages) + ")";
            }
            return false;
        }

        const uint64_t new_kv_bytes = static_cast<uint64_t>(kv_pages_per_slab) * kPageRows * impl_->abi.comp_row_bytes;
        if (new_kv_bytes > kMaxSetBytes) {
            if (err_out) *err_out = "New KV slab exceeds kMaxSetBytes (23 GiB #4211)";
            return false;
        }

        // Drain in-flight GPU work BEFORE mutating GPU-visible bAbi, rebuilding Design B private
        // residency sets, or copying an expanding trailing Idx slab!
        if (!impl_->drain_in_flight_gpu_unlocked(lk, err_out)) {
            return false;
        }
        if (!impl_->initialized || impl_->kvSlabs.size() != cur_slabs || impl_->abi.n_kv_pages_cap != old_cap) {
            if (err_out) *err_out = "StatePoolManager state changed concurrently during grow_lazy_kv_slab GPU drain";
            return false;
        }

        id<MTLBuffer> new_kv_slab = alloc_shared_untracked(impl_->device, new_kv_bytes, err_out, "lazy_kv_slab");
        if (!new_kv_slab) return false;

        // Grow paired Idx storage while preserving POT idx_slab_shift indexing!
        const uint32_t idx_pages_per_slab = (idx_shift > 0u) ? (1u << idx_shift) : new_cap;
        const uint32_t target_idx_slabs = (new_cap + idx_pages_per_slab - 1u) / idx_pages_per_slab;
        if (target_idx_slabs > 8u) {
            if (err_out) *err_out = "Lazy Idx growth exceeds 8 slabs (lo[4]+hi[4])";
            return false;
        }

        std::vector<id<MTLBuffer>> next_idx_slabs = impl_->idxSlabs;
        uint64_t added_idx_bytes = 0ULL;
        const uint64_t pair_idx_bytes = static_cast<uint64_t>(kv_pages_per_slab) * kPageRows * impl_->abi.idx_row_bytes;
        if (target_idx_slabs > next_idx_slabs.size()) {
            // Crossing a new idx_slab_shift boundary: append brand-new Idx slab (zero copy!).
            if (pair_idx_bytes > kMaxSetBytes) {
                if (err_out) *err_out = "New Idx slab exceeds kMaxSetBytes (23 GiB)";
                return false;
            }
            id<MTLBuffer> new_idx = alloc_shared_untracked(impl_->device, pair_idx_bytes, err_out, "lazy_idx_slab");
            if (!new_idx) return false;
            next_idx_slabs.push_back(new_idx);
            added_idx_bytes = pair_idx_bytes;
        } else {
            // Expanding the trailing partial Idx slab (e.g., idx_slab_shift=18 growing 131K -> 262K pg).
            const size_t tail_idx = next_idx_slabs.size() - 1u;
            id<MTLBuffer> old_tail = next_idx_slabs[tail_idx];
            const uint64_t old_bytes = static_cast<uint64_t>(old_tail.length);
            const uint64_t grown_bytes = old_bytes + pair_idx_bytes;
            if (grown_bytes > kMaxSetBytes) {
                if (err_out) *err_out = "Grown Idx slab exceeds kMaxSetBytes (23 GiB)";
                return false;
            }
            id<MTLBuffer> grown_idx = alloc_shared_untracked(impl_->device, grown_bytes, err_out, "lazy_idx_slab_grow");
            if (!grown_idx) return false;
            std::memcpy(grown_idx.contents, old_tail.contents, static_cast<size_t>(old_bytes));
            next_idx_slabs[tail_idx] = grown_idx;
            added_idx_bytes = pair_idx_bytes;
        }

        // Commit KV + Idx slab vectors under unique slab_grow_mu_ (strict mu -> slab_grow_mu_ order!)
        // and invoke external ResidencyArena commit_cb BEFORE rebuilding private sets.
        auto saved_idx_slabs = impl_->idxSlabs;
        {
            std::unique_lock<std::shared_mutex> slk(impl_->slab_grow_mu_);
            impl_->kvSlabs.push_back(new_kv_slab);
            impl_->idxSlabs = std::move(next_idx_slabs);
            impl_->idx_slab_gen_++;
        }
        if (commit_cb) {
            std::string reg_err;
            if (!commit_cb(impl_->kvSlabs, impl_->idxSlabs, reg_err)) {
                std::unique_lock<std::shared_mutex> slk(impl_->slab_grow_mu_);
                impl_->kvSlabs.pop_back();
                impl_->idxSlabs = std::move(saved_idx_slabs);
                if (err_out) *err_out = reg_err.empty() ? "External residency commit failed" : reg_err;
                return false;
            }
        }
        if (!impl_->rebuild_design_b_private_sets(err_out)) {
            {
                std::unique_lock<std::shared_mutex> slk(impl_->slab_grow_mu_);
                impl_->kvSlabs.pop_back();
                impl_->idxSlabs = std::move(saved_idx_slabs);
            }
            if (commit_cb) {
                std::string rb_err;
                (void)commit_cb(impl_->kvSlabs, impl_->idxSlabs, rb_err);
            }
            return false;
        }

        // Update canonical BatchedV41StatePool ABI struct (single source of truth)
        BatchedV41StatePool& a = impl_->abi;
        for (size_t s = 0; s < impl_->kvSlabs.size(); ++s) {
            a.kv_page_slab_ptrs[s] = impl_->kvSlabs[s].gpuAddress;
        }
        for (size_t s = 0; s < impl_->idxSlabs.size(); ++s) {
            if (s < 4u) {
                a.idx_page_slab_ptrs[s] = impl_->idxSlabs[s].gpuAddress;
            } else if (s < 8u) {
                a.idx_page_slab_ptrs_hi[s - 4u] = impl_->idxSlabs[s].gpuAddress;
            }
        }
        a.idx_page_pool_ptr = impl_->idxSlabs[0].gpuAddress;
        a.n_kv_pages_cap    = new_cap;
        a.n_idx_pages_cap   = new_cap;
        a.active_kv_slabs   = static_cast<uint32_t>(impl_->kvSlabs.size());
        std::memcpy(impl_->bAbi.contents, &a, sizeof(a));

        // Append newly available physical pages [old_cap .. new_cap - 1] to FSM, Two-Zone bitset, and CLEAN_FREE list
        impl_->free_pos_idx.resize(new_cap, -1);
        impl_->page_fsm.resize(new_cap, KvPageFsmState::CLEAN_FREE);
        impl_->freed_ev_val.resize(new_cap, 0ULL);
        impl_->saver_pin_counts.resize(new_cap, 0u);
        const uint32_t old_slots = std::min<uint32_t>(old_cap / kTwoZoneSuperRunPages, kTwoZoneMaxSlots);
        const uint32_t new_slots = std::min<uint32_t>(new_cap / kTwoZoneSuperRunPages, kTwoZoneMaxSlots);
        for (uint32_t s = old_slots; s < new_slots; ++s) {
            impl_->slot_occ_cnt[s] = 0u;
            impl_->slot_zone[s] = static_cast<uint8_t>(TwoZoneSlotTag::kFree);
            impl_->free_32pg_bitset[s >> 6] |= (1ULL << (s & 63u));
        }
        impl_->kv_free_list.reserve(impl_->kv_free_list.size() + kv_pages_per_slab);
        for (uint32_t i = 0; i < kv_pages_per_slab; ++i) {
            impl_->push_free_page_locked(impl_->kv_free_list, static_cast<int32_t>(old_cap + i));
        }
        impl_->refresh_two_zone_metrics_locked();

        impl_->metrics.kv_pool_bytes           += new_kv_bytes;
        impl_->metrics.idx_pool_bytes          += added_idx_bytes;
        impl_->metrics.kv_residency_set_count  = static_cast<uint32_t>(impl_->rsKvSlabs.size());
        impl_->metrics.idx_residency_set_count = static_cast<uint32_t>(impl_->rsIdxSlabs.size());
        impl_->metrics.active_kv_slabs         = static_cast<uint32_t>(impl_->kvSlabs.size());
        impl_->metrics.active_idx_slabs        = static_cast<uint32_t>(impl_->idxSlabs.size());
        return true;
    }
}

uint32_t StatePoolManager::active_kv_slab_count() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->initialized ? static_cast<uint32_t>(impl_->kvSlabs.size()) : 0u;
}

uint32_t StatePoolManager::max_kv_slab_count() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return 0u;
    const uint32_t codec_max = v41_max_kv_slabs_for_codec(impl_->cfg.kv_codec_mode);
    return std::min<uint32_t>(std::max(impl_->cfg.max_kv_slabs, codec_max), 16u);
}

bool StatePoolManager::is_initialized() const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->initialized;
}

const BatchedV41StatePool& StatePoolManager::abi() const noexcept {
    return impl_->abi;
}

StatePoolMetrics StatePoolManager::metrics() const noexcept {
    if (!impl_) return StatePoolMetrics{};
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->metrics;
}

uint32_t StatePoolManager::max_slots() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->max_slots_locked();
}

bool StatePoolManager::resize_max_slots(uint32_t target_slots, std::string* err_out) {
    return resize_max_slots_with_external_residency(target_slots, nullptr, err_out);
}

bool StatePoolManager::resize_max_slots_with_external_residency(
    uint32_t target_slots,
    const ExternalStateResizeCommitCallback& commit_cb,
    std::string* err_out) {
    if (!impl_) {
        if (err_out) *err_out = "resize_max_slots: not initialized";
        return false;
    }
    if (target_slots == 0u || target_slots > kMaxBatch) {
        if (err_out) *err_out = "resize_max_slots: target_slots must be in [1..kMaxBatch]";
        return false;
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) {
        if (err_out) *err_out = "resize_max_slots: StatePoolManager not initialized";
        return false;
    }
    const uint32_t cur_ms = impl_->max_slots_locked();
    if (target_slots == cur_ms) return true;

    // Reject shrink loudly if any slot >= target_slots is active, draining, has tokens, or holds pages!
    if (target_slots < cur_ms && impl_->has_bound_pages_in_shrink_tail_locked(target_slots, cur_ms, err_out)) {
        return false;
    }

    // Drain in-flight GPU work WITHOUT holding `mu` (strict lock hierarchy!).
    if (!impl_->drain_in_flight_gpu_unlocked(lk, err_out)) {
        return false;
    }
    if (!impl_->initialized || impl_->max_slots_locked() != cur_ms) {
        if (err_out) *err_out = "resize_max_slots: state changed during GPU drain";
        return false;
    }
    if (target_slots < cur_ms && impl_->has_bound_pages_in_shrink_tail_locked(target_slots, cur_ms, err_out)) {
        return false;
    }

    id<MTLDevice> dev = impl_->device;
    const uint64_t sz_slot_pos     = static_cast<uint64_t>(target_slots) * sizeof(int32_t);
    const uint64_t sz_slot_flags   = static_cast<uint64_t>(target_slots) * sizeof(uint32_t);
    const uint64_t sz_engram_hist  = static_cast<uint64_t>(target_slots) * kEngramHistoryDepth * sizeof(int64_t);
    const uint64_t sz_win_ring     = static_cast<uint64_t>(kNumLayers) * target_slots * kWinSize * kWinRowBytes;
    const uint64_t sz_page_table   = static_cast<uint64_t>(kNumKvSrcLayers) * target_slots * kMaxPagesPerSeq * sizeof(int32_t);
    const uint64_t sz_partial_kv   = static_cast<uint64_t>(target_slots) * kNumRatio2SrcLayers * kHeadDim * sizeof(float);
    const uint64_t sz_topk         = static_cast<uint64_t>(target_slots) * kIdxTopK * sizeof(int32_t);
    const uint64_t sz_cand         = static_cast<uint64_t>(target_slots) * kCandTopKBlocks * sizeof(int32_t);

    id<MTLBuffer> nSlotPos     = alloc_shared_untracked(dev, sz_slot_pos, err_out, "slot_pos");
    id<MTLBuffer> nSlotFlags   = alloc_shared_untracked(dev, sz_slot_flags, err_out, "slot_flags");
    id<MTLBuffer> nEngramHist  = alloc_shared_untracked(dev, sz_engram_hist, err_out, "engram_hist");
    id<MTLBuffer> nWinRing     = alloc_shared_untracked(dev, sz_win_ring, err_out, "win_ring");
    id<MTLBuffer> nPageTable   = alloc_shared_untracked(dev, sz_page_table, err_out, "page_table");
    id<MTLBuffer> nPartialKv   = alloc_shared_untracked(dev, sz_partial_kv, err_out, "partial_kv_fp32");
    id<MTLBuffer> nPartialGate = alloc_shared_untracked(dev, sz_partial_kv, err_out, "partial_gate_fp32");
    id<MTLBuffer> nTopkIdx     = alloc_shared_untracked(dev, sz_topk, err_out, "topk_idx");
    id<MTLBuffer> nCandidates  = alloc_shared_untracked(dev, sz_cand, err_out, "candidates");
    if (!nSlotPos || !nSlotFlags || !nEngramHist || !nWinRing || !nPageTable ||
        !nPartialKv || !nPartialGate || !nTopkIdx || !nCandidates) {
        return false;
    }

    const uint32_t copy_slots = std::min(cur_ms, target_slots);
    // Sentinel-fill new allocations, then repack live [0..copy_slots-1] rows per stride!
    auto* np = static_cast<int32_t*>(nSlotPos.contents);
    for (uint32_t s = 0u; s < target_slots; ++s) np[s] = -1;
    std::memcpy(np, impl_->bSlotPos.contents, size_t(copy_slots) * sizeof(int32_t));

    std::memset(nSlotFlags.contents, 0, sz_slot_flags);
    std::memcpy(nSlotFlags.contents, impl_->bSlotFlags.contents, size_t(copy_slots) * sizeof(uint32_t));

    auto* neh = static_cast<int64_t*>(nEngramHist.contents);
    for (uint32_t i = 0u; i < target_slots * kEngramHistoryDepth; ++i) neh[i] = -1LL;
    std::memcpy(neh, impl_->bEngramHist.contents, size_t(copy_slots) * kEngramHistoryDepth * sizeof(int64_t));

    std::memset(nWinRing.contents, 0, sz_win_ring);
    const uint8_t* old_wr = static_cast<const uint8_t*>(impl_->bWinRing.contents);
    uint8_t* new_wr = static_cast<uint8_t*>(nWinRing.contents);
    const size_t wr_slot_bytes = size_t(kWinSize) * kWinRowBytes;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        std::memcpy(new_wr + size_t(l) * target_slots * wr_slot_bytes,
                    old_wr + size_t(l) * cur_ms * wr_slot_bytes,
                    size_t(copy_slots) * wr_slot_bytes);
    }

    auto* npt = static_cast<int32_t*>(nPageTable.contents);
    const size_t npt_elems = size_t(kNumKvSrcLayers) * target_slots * kMaxPagesPerSeq;
    for (size_t i = 0u; i < npt_elems; ++i) npt[i] = -1;
    const int32_t* opt = static_cast<const int32_t*>(impl_->bPageTable.contents);
    const size_t pt_slot_elems = size_t(kMaxPagesPerSeq);
    for (uint32_t src = 0u; src < kNumKvSrcLayers; ++src) {
        std::memcpy(npt + size_t(src) * target_slots * pt_slot_elems,
                    opt + size_t(src) * cur_ms * pt_slot_elems,
                    size_t(copy_slots) * pt_slot_elems * sizeof(int32_t));
    }

    std::memset(nPartialKv.contents, 0, sz_partial_kv);
    std::memset(nPartialGate.contents, 0, sz_partial_kv);
    const size_t copy_part_bytes = size_t(copy_slots) * kNumRatio2SrcLayers * kHeadDim * sizeof(float);
    std::memcpy(nPartialKv.contents, impl_->bPartialKv.contents, copy_part_bytes);
    std::memcpy(nPartialGate.contents, impl_->bPartialGate.contents, copy_part_bytes);

    auto* ntk = static_cast<int32_t*>(nTopkIdx.contents);
    for (size_t i = 0u; i < size_t(target_slots) * kIdxTopK; ++i) ntk[i] = -1;
    std::memcpy(ntk, impl_->bTopkIdx.contents, size_t(copy_slots) * kIdxTopK * sizeof(int32_t));

    auto* ncd = static_cast<int32_t*>(nCandidates.contents);
    for (size_t i = 0u; i < size_t(target_slots) * kCandTopKBlocks; ++i) ncd[i] = -1;
    std::memcpy(ncd, impl_->bCandidates.contents, size_t(copy_slots) * kCandTopKBlocks * sizeof(int32_t));

    // Register new Set 22' & Set 24 buffers externally BEFORE dropping old buffers (zero UAF!).
    if (commit_cb) {
        std::vector<id<MTLBuffer>> new_sp_bufs = {
            impl_->bAbi, nSlotPos, nSlotFlags, nEngramHist, nWinRing, nPageTable,
            nPartialKv, nPartialGate, impl_->bPrevTop512
        };
        std::vector<id<MTLBuffer>> new_sc_bufs = {
            impl_->bPageRefcount, nTopkIdx, nCandidates, impl_->bPartO, impl_->bPartM, impl_->bPartL
        };
        std::string cb_err;
        if (!commit_cb(new_sp_bufs, new_sc_bufs, cb_err)) {
            if (err_out) *err_out = "resize_max_slots external residency commit failed: " + cb_err;
            return false;
        }
    }

    // Keep internal private residency sets synchronized when owned by StatePoolManager.
    if (impl_->cfg.create_private_residency_sets) {
        if (impl_->rsStatePool != nil) {
            const id<MTLBuffer> old_sp[] = {
                impl_->bSlotPos, impl_->bSlotFlags, impl_->bEngramHist, impl_->bWinRing,
                impl_->bPageTable, impl_->bPartialKv, impl_->bPartialGate
            };
            const id<MTLBuffer> new_sp[] = {
                nSlotPos, nSlotFlags, nEngramHist, nWinRing, nPageTable, nPartialKv, nPartialGate
            };
            for (id<MTLBuffer> b : new_sp) {
                if (b) [impl_->rsStatePool addAllocation:b];
            }
            for (id<MTLBuffer> b : old_sp) {
                if (b) [impl_->rsStatePool removeAllocation:b];
            }
            [impl_->rsStatePool commit];
            [impl_->rsStatePool requestResidency];
        }
        if (impl_->rsScratch != nil) {
            const id<MTLBuffer> old_sc[] = {impl_->bTopkIdx, impl_->bCandidates};
            const id<MTLBuffer> new_sc[] = {nTopkIdx, nCandidates};
            for (id<MTLBuffer> b : new_sc) {
                if (b) [impl_->rsScratch addAllocation:b];
            }
            for (id<MTLBuffer> b : old_sc) {
                if (b) [impl_->rsScratch removeAllocation:b];
            }
            [impl_->rsScratch commit];
            [impl_->rsScratch requestResidency];
        }
    }

    impl_->bSlotPos = nSlotPos;
    impl_->bSlotFlags = nSlotFlags;
    impl_->bEngramHist = nEngramHist;
    impl_->bWinRing = nWinRing;
    impl_->bPageTable = nPageTable;
    impl_->bPartialKv = nPartialKv;
    impl_->bPartialGate = nPartialGate;
    impl_->bTopkIdx = nTopkIdx;
    impl_->bCandidates = nCandidates;

    impl_->cfg.max_slots = target_slots;
    BatchedV41StatePool& a = impl_->abi;
    a.slot_pos_ptr          = impl_->bSlotPos.gpuAddress;
    a.slot_flags_ptr        = impl_->bSlotFlags.gpuAddress;
    a.engram_hist_ptr       = impl_->bEngramHist.gpuAddress;
    a.win_ring_ptr          = impl_->bWinRing.gpuAddress;
    a.page_table_ptr        = impl_->bPageTable.gpuAddress;
    a.partial_kv_fp32_ptr   = impl_->bPartialKv.gpuAddress;
    a.partial_gate_fp32_ptr = impl_->bPartialGate.gpuAddress;
    a.max_batch             = target_slots;
    std::memcpy(impl_->bAbi.contents, &a, sizeof(a));

    const uint64_t sz_abi = 4096ULL;
    impl_->metrics.state_pool_set_bytes =
        sz_abi + sz_slot_pos + sz_slot_flags + sz_engram_hist + sz_win_ring +
        sz_page_table + sz_partial_kv * 2ULL;
    const uint64_t sz_ref = static_cast<uint64_t>(a.n_max_ref_pages) * sizeof(uint32_t);
    const uint64_t sz_part_o = static_cast<uint64_t>(a.splitk_max_sk) * kNumHeads * kHeadDim * sizeof(float);
    const uint64_t sz_part_ml = static_cast<uint64_t>(a.splitk_max_sk) * kNumHeads * sizeof(float);
    impl_->metrics.scratch_set_bytes = sz_ref + sz_topk + sz_cand + sz_part_o + (sz_part_ml + 4096ULL) + sz_part_ml;
    return true;
}

bool StatePoolManager::dedup_shared_prefix_pages_256(uint32_t* deduped_pages_out, std::string* err_out) {
    if (deduped_pages_out) *deduped_pages_out = 0u;
    if (!impl_) {
        if (err_out) *err_out = "dedup_shared_prefix_pages_256: not initialized";
        return false;
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) {
        if (err_out) *err_out = "dedup_shared_prefix_pages_256: not initialized";
        return false;
    }
    if (!impl_->drain_in_flight_gpu_unlocked(lk, err_out)) {
        return false;
    }
    if (!impl_->initialized) {
        if (err_out) *err_out = "dedup_shared_prefix_pages_256: shut down during drain";
        return false;
    }

    const uint32_t ms = impl_->max_slots_locked();
    const int32_t* pos = impl_->slot_pos_locked();
    int32_t* pt = impl_->page_table_locked();
    const size_t kKvPageBytes = size_t(kPageRows) * (impl_->abi.comp_row_bytes ? impl_->abi.comp_row_bytes : kCompRowBytes);
    const size_t kIdxPageBytes = size_t(kPageRows) * (impl_->abi.idx_row_bytes ? impl_->abi.idx_row_bytes : kIdxRowBytes);
    constexpr uint32_t kSrcRatios[kNumKvSrcLayers] = {2u, 2u, 2u, 1u};

    auto hash_page = [&](int32_t phys) -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        const uint8_t* kp = impl_->kv_page_ptr_locked(phys);
        const uint8_t* ip = impl_->idx_page_ptr_locked(phys);
        if (!kp || !ip) return 0ULL;
        for (size_t i = 0u; i + 8u <= kKvPageBytes; i += 8u) {
            uint64_t v = 0ULL;
            std::memcpy(&v, kp + i, 8u);
            h = (h ^ v) * 1099511628211ULL;
        }
        for (size_t i = 0u; i + 8u <= kIdxPageBytes; i += 8u) {
            uint64_t v = 0ULL;
            std::memcpy(&v, ip + i, 8u);
            h = (h ^ v) * 1099511628211ULL;
        }
        return h;
    };
    auto pages_equal = [&](int32_t a, int32_t b) -> bool {
        if (a == b) return true;
        const uint8_t* ka = impl_->kv_page_ptr_locked(a);
        const uint8_t* kb = impl_->kv_page_ptr_locked(b);
        const uint8_t* ia = impl_->idx_page_ptr_locked(a);
        const uint8_t* ib = impl_->idx_page_ptr_locked(b);
        if (!ka || !kb || !ia || !ib) return false;
        return std::memcmp(ka, kb, kKvPageBytes) == 0 && std::memcmp(ia, ib, kIdxPageBytes) == 0;
    };

    std::unordered_map<uint64_t, std::vector<int32_t>> canonical_by_hash;
    uint32_t deduped = 0u;

    for (uint32_t src = 0u; src < kNumKvSrcLayers; ++src) {
        canonical_by_hash.clear();
        const uint32_t ratio = kSrcRatios[src];
        const uint32_t pages_per_256 = (ratio == 2u) ? 1u : 2u;
        for (uint32_t s = 0u; s < ms; ++s) {
            if (!impl_->slot_active[s] || impl_->slot_draining[s] || pos[s] < 255) continue;
            // Strictly immutable full 256-token blocks only (excludes active tail!).
            const uint32_t full_tokens = (static_cast<uint32_t>(pos[s]) + 1u) & ~255u;
            const uint32_t num_blocks = full_tokens / 256u;
            for (uint32_t blk = 0u; blk < num_blocks; ++blk) {
                for (uint32_t sub = 0u; sub < pages_per_256; ++sub) {
                    const uint32_t lp = blk * pages_per_256 + sub;
                    if (lp >= kMaxPagesPerSeq) continue;
                    const size_t off = impl_->pt_off(src, s, lp);
                    const int32_t phys = pt[off];
                    if (phys < 0) continue;
                    const uint64_t h = hash_page(phys);
                    auto& bucket = canonical_by_hash[h];
                    int32_t match = -1;
                    for (int32_t cand : bucket) {
                        if (pages_equal(phys, cand)) {
                            match = cand;
                            break;
                        }
                    }
                    if (match < 0) {
                        bucket.push_back(phys);
                    } else if (match != phys) {
                        if (impl_->retain_kv_page_locked(match)) {
                            pt[off] = match;
                            const bool freed_last = (impl_->kv_page_refcount_locked(phys) == 1u);
                            (void)impl_->release_kv_page_locked(phys);
                            if (freed_last) deduped += 1u;
                        }
                    }
                }
            }
        }
    }
    if (deduped_pages_out) *deduped_pages_out = deduped;
    return true;
}

int32_t StatePoolManager::allocate_slot() {
    if (!impl_) return -1;
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return -1;
    const uint32_t ms = impl_->max_slots_locked();
    for (uint32_t s = 0; s < ms; ++s) {
        if (!impl_->slot_active[s] && !impl_->slot_draining[s]) {
            if (!impl_->reset_slot_locked(lk, static_cast<uint16_t>(s))) {
                if (!impl_->initialized) return -1;
                continue;
            }
            if (!impl_->initialized) return -1;
            if (impl_->slot_active[s] || impl_->slot_draining[s]) continue;
            impl_->slot_active[s] = true;
            impl_->slot_gen[s]++;
            impl_->metrics.active_slots++;
            impl_->slot_flags_locked()[s] = kSlotFlagActive;
            return static_cast<int32_t>(s);
        }
    }
    return -1;
}

bool StatePoolManager::reset_slot(uint16_t slot_id) {
    if (!impl_) return false;
    std::unique_lock<std::mutex> lk(impl_->mu);
    return impl_->reset_slot_locked(lk, slot_id);
}

bool StatePoolManager::free_slot(uint16_t slot_id) {
    if (!impl_) return false;
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || slot_id >= impl_->max_slots_locked() ||
        !impl_->slot_active[slot_id] || impl_->slot_draining[slot_id]) return false;
    if (!impl_->reset_slot_locked(lk, slot_id)) {
        return false;
    }
    if (!impl_->initialized || !impl_->slot_active[slot_id] || impl_->slot_draining[slot_id]) return false;
    impl_->slot_active[slot_id] = false;
    impl_->slot_gen[slot_id]++;
    impl_->slot_flags_locked()[slot_id] = 0u;
    if (impl_->metrics.active_slots > 0) impl_->metrics.active_slots--;
    return true;
}

bool StatePoolManager::ensure_slot_active(uint16_t slot_id) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || slot_id >= impl_->max_slots_locked() || impl_->slot_draining[slot_id]) return false;
    if (!impl_->slot_active[slot_id]) {
        impl_->slot_active[slot_id] = true;
        impl_->slot_gen[slot_id]++;
        impl_->metrics.active_slots++;
        impl_->slot_flags_locked()[slot_id] |= kSlotFlagActive;
    }
    return true;
}

bool StatePoolManager::is_slot_active(uint16_t slot_id) const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->initialized && slot_id < impl_->max_slots_locked() && impl_->slot_active[slot_id];
}

int32_t*  StatePoolManager::slot_pos_data() noexcept       { return static_cast<int32_t*>(impl_->bSlotPos.contents); }
uint32_t* StatePoolManager::slot_flags_data() noexcept     { return static_cast<uint32_t*>(impl_->bSlotFlags.contents); }
int64_t*  StatePoolManager::engram_hist_data() noexcept    { return static_cast<int64_t*>(impl_->bEngramHist.contents); }
uint8_t*  StatePoolManager::win_ring_data() noexcept       { return static_cast<uint8_t*>(impl_->bWinRing.contents); }
int32_t*  StatePoolManager::page_table_data() noexcept     { return static_cast<int32_t*>(impl_->bPageTable.contents); }
float*    StatePoolManager::partial_kv_fp32_data() noexcept{ return static_cast<float*>(impl_->bPartialKv.contents); }
float*    StatePoolManager::partial_gate_fp32_data() noexcept{ return static_cast<float*>(impl_->bPartialGate.contents); }
uint32_t* StatePoolManager::page_refcount_data() noexcept  { return static_cast<uint32_t*>(impl_->bPageRefcount.contents); }
int32_t*  StatePoolManager::topk_idx_data() noexcept       { return static_cast<int32_t*>(impl_->bTopkIdx.contents); }
int32_t*  StatePoolManager::candidates_data() noexcept     { return static_cast<int32_t*>(impl_->bCandidates.contents); }
int32_t*  StatePoolManager::prev_top512_data() noexcept    { return (impl_ && impl_->bPrevTop512) ? static_cast<int32_t*>(impl_->bPrevTop512.contents) : nullptr; }

uint8_t* StatePoolManager::kv_page_ptr(int32_t phys_page) noexcept {
    if (!impl_) return nullptr;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->kv_page_ptr_locked(phys_page);
}

uint8_t* StatePoolManager::idx_page_ptr(int32_t phys_page) noexcept {
    if (!impl_) return nullptr;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->idx_page_ptr_locked(phys_page);
}

int32_t StatePoolManager::alloc_kv_page() {
    if (!impl_) return -1;
    std::unique_lock<std::mutex> lk(impl_->mu);
    return impl_->alloc_kv_page_zeroed_unlocked(lk);
}

int32_t StatePoolManager::alloc_kv_page_nozero() {
    if (!impl_) return -1;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->alloc_kv_page_nozero_locked();
}

bool StatePoolManager::alloc_kv_run_32pg(uint32_t num_32pg_runs, std::vector<int32_t>& out_pages) {
    out_pages.clear();
    if (!impl_ || num_32pg_runs == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return false;
    impl_->reclaim_retired_zero_pages_locked(static_cast<size_t>(num_32pg_runs) * kTwoZoneSuperRunPages);
    const uint32_t num_slots = std::min<uint32_t>(
        impl_->abi.n_kv_pages_cap / kTwoZoneSuperRunPages, kTwoZoneMaxSlots);
    const uint64_t sig = impl_->current_signaled_ev_locked();

    auto slot_all_ready = [&](uint32_t s) -> bool {
        if (((impl_->free_32pg_bitset[s >> 6] >> (s & 63u)) & 1ULL) == 0ULL) return false;
        const uint32_t base_p = s * kTwoZoneSuperRunPages;
        for (uint32_t j = 0u; j < kTwoZoneSuperRunPages; ++j) {
            const uint32_t p = base_p + j;
            if (p >= impl_->page_fsm.size()) return false;
            if (impl_->page_fsm[p] != KvPageFsmState::DIRTY_FREE &&
                impl_->page_fsm[p] != KvPageFsmState::CLEAN_FREE) return false;
            if (impl_->freed_ev_val[p] > sig) return false;
        }
        return true;
    };

    uint32_t start_slot = UINT32_MAX;
    uint32_t run = 0u;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        if (slot_all_ready(s)) {
            if (++run == num_32pg_runs) {
                start_slot = s + 1u - num_32pg_runs;
                break;
            }
        } else {
            run = 0u;
        }
    }
    if (start_slot == UINT32_MAX) return false;

    out_pages.reserve(static_cast<size_t>(num_32pg_runs) * kTwoZoneSuperRunPages);
    for (uint32_t k = 0u; k < num_32pg_runs; ++k) {
        const uint32_t base_p = (start_slot + k) * kTwoZoneSuperRunPages;
        for (uint32_t j = 0u; j < kTwoZoneSuperRunPages; ++j) {
            const int32_t p = static_cast<int32_t>(base_p + j);
            impl_->remove_specific_page_from_free_lists_locked(p);
            impl_->page_fsm[p] = KvPageFsmState::LIVE;
            impl_->page_refcount_locked()[p] = 1u;
            impl_->two_zone_mark_page_alloc_locked(static_cast<uint32_t>(p), TwoZoneSlotTag::kDma);
            impl_->metrics.allocated_kv_pages++;
            impl_->metrics.allocated_idx_pages = impl_->metrics.allocated_kv_pages;
            out_pages.push_back(p);
        }
    }
    return true;
}

bool StatePoolManager::alloc_l20_paired_64pg_as_2x32(std::vector<int32_t>& out_pages) {
    if (alloc_kv_run_32pg(2u, out_pages)) return true;
    std::vector<int32_t> a, b;
    if (!alloc_kv_run_32pg(1u, a)) return false;
    if (!alloc_kv_run_32pg(1u, b)) {
        for (int32_t p : a) (void)release_kv_page(p);
        return false;
    }
    out_pages.clear();
    out_pages.reserve(64u);
    out_pages.insert(out_pages.end(), a.begin(), a.end());
    out_pages.insert(out_pages.end(), b.begin(), b.end());
    return true;
}

KvPageFsmState StatePoolManager::kv_page_fsm_state(int32_t phys_page) const noexcept {
    if (!impl_ || phys_page < 0) return KvPageFsmState::LIVE;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || static_cast<uint32_t>(phys_page) >= impl_->page_fsm.size()) {
        return KvPageFsmState::LIVE;
    }
    return impl_->page_fsm[phys_page];
}

void StatePoolManager::record_last_q4_ev_val(uint64_t ev_val) noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (ev_val > impl_->last_submitted_q4_ev_val) {
        impl_->last_submitted_q4_ev_val = ev_val;
    }
}

void StatePoolManager::set_signaled_q4_ev_val_query(std::function<uint64_t()> cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->signaled_q4_ev_query = std::move(cb);
}

bool StatePoolManager::pin_pages_for_saver(const std::vector<int32_t>& phys_pages, std::string* err_out) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return false;
    uint32_t newly_pinned = 0u;
    for (int32_t p : phys_pages) {
        if (p < 0 || static_cast<uint32_t>(p) >= impl_->saver_pin_counts.size()) {
            if (err_out) *err_out = "pin_pages_for_saver: invalid physical page ID";
            return false;
        }
        if (impl_->saver_pin_counts[p] == 0u) ++newly_pinned;
    }
    if (uint64_t(impl_->bg_pinned_pages) + uint64_t(newly_pinned) > uint64_t(kSaverPinCapPages)) {
        if (err_out) {
            *err_out = "pin_pages_for_saver: saver_pin_cap (" + std::to_string(kSaverPinCapPages) + ") exceeded";
        }
        return false;
    }
    for (size_t i = 0u; i < phys_pages.size(); ++i) {
        const int32_t p = phys_pages[i];
        if (!impl_->retain_kv_page_locked(p)) {
            for (size_t j = 0u; j < i; ++j) {
                const int32_t rp = phys_pages[j];
                if (impl_->saver_pin_counts[rp] > 0u) {
                    if (--impl_->saver_pin_counts[rp] == 0u && impl_->bg_pinned_pages > 0u) {
                        impl_->bg_pinned_pages--;
                    }
                }
                (void)impl_->release_kv_page_locked(rp);
            }
            if (err_out) *err_out = "pin_pages_for_saver: retain failed";
            return false;
        }
        if (impl_->saver_pin_counts[p]++ == 0u) {
            impl_->bg_pinned_pages++;
        }
    }
    return true;
}

void StatePoolManager::unpin_pages_for_saver(const std::vector<int32_t>& phys_pages) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return;
    for (int32_t p : phys_pages) {
        if (p < 0 || static_cast<uint32_t>(p) >= impl_->saver_pin_counts.size()) continue;
        if (impl_->saver_pin_counts[p] > 0u) {
            if (--impl_->saver_pin_counts[p] == 0u && impl_->bg_pinned_pages > 0u) {
                impl_->bg_pinned_pages--;
            }
            (void)impl_->release_kv_page_locked(p);
        }
    }
}

void StatePoolManager::set_lru_evict_callback(std::function<uint32_t(uint32_t need_pages, bool prefer_tail_zone)> cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->lru_evict_cb = std::move(cb);
}

void StatePoolManager::set_evictable_cache_pages(uint32_t pages) noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->evictable_cache_pages = pages;
    impl_->refresh_two_zone_metrics_locked();
}

uint32_t StatePoolManager::evict_lru_blocks_for_alloc(uint32_t need_pages, bool prefer_tail_zone) {
    if (!impl_ || need_pages == 0u) return 0u;
    std::function<uint32_t(uint32_t, bool)> cb;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->initialized) return 0u;
        cb = impl_->lru_evict_cb;
    }
    if (!cb) return 0u;
    return cb(need_pages, prefer_tail_zone);
}

SlabSnapshot StatePoolManager::capture_slab_snapshot() const {
    SlabSnapshot snap{};
    if (!impl_) return snap;
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::shared_lock<std::shared_mutex> slk(impl_->slab_grow_mu_);
    if (!impl_->initialized) return snap;
    snap.n_kv_slabs = static_cast<uint32_t>(std::min<size_t>(impl_->kvSlabs.size(), snap.kv_ptrs.size()));
    snap.n_idx_slabs = static_cast<uint32_t>(std::min<size_t>(impl_->idxSlabs.size(), snap.idx_ptrs.size()));
    snap.kv_slab_shift = impl_->abi.kv_slab_shift;
    snap.idx_slab_shift = impl_->abi.idx_slab_shift;
    snap.n_pages_cap = impl_->abi.n_kv_pages_cap;
    auto retained = std::make_shared<std::vector<id<MTLBuffer>>>();
    retained->reserve(snap.n_kv_slabs + snap.n_idx_slabs);
    for (uint32_t i = 0u; i < snap.n_kv_slabs; ++i) {
        snap.kv_ptrs[i] = static_cast<uint8_t*>(impl_->kvSlabs[i].contents);
        retained->push_back(impl_->kvSlabs[i]);
    }
    for (uint32_t i = 0u; i < snap.n_idx_slabs; ++i) {
        snap.idx_ptrs[i] = static_cast<uint8_t*>(impl_->idxSlabs[i].contents);
        retained->push_back(impl_->idxSlabs[i]);
    }
    snap.retained_owner = std::move(retained);
    return snap;
}

int32_t StatePoolManager::alloc_idx_page() {
    // Paired physical page pool: KV and Idx pages share identical phys_page IDs via page_table[4][256][16384].
    return alloc_kv_page();
}

bool StatePoolManager::retain_kv_page(int32_t phys_page) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->retain_kv_page_locked(phys_page);
}

bool StatePoolManager::release_kv_page(int32_t phys_page) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->release_kv_page_locked(phys_page);
}

uint32_t StatePoolManager::kv_page_refcount(int32_t phys_page) const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->kv_page_refcount_locked(phys_page);
}

bool StatePoolManager::set_page_table_entry(uint32_t kv_src_idx, uint16_t slot_id,
                                            uint32_t logical_page, int32_t phys_page) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->set_page_table_entry_locked(kv_src_idx, slot_id, logical_page, phys_page);
}

int32_t StatePoolManager::get_page_table_entry(uint32_t kv_src_idx, uint16_t slot_id,
                                               uint32_t logical_page) const noexcept {
    if (!impl_) return -1;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->get_page_table_entry_locked(kv_src_idx, slot_id, logical_page);
}

int32_t StatePoolManager::ensure_writable_page(uint32_t kv_src_idx, uint16_t slot_id,
                                               uint32_t logical_page, uint32_t valid_rows) {
    if (!impl_) return -1;
    std::unique_lock<std::mutex> lk(impl_->mu);
    return impl_->ensure_writable_page_locked(lk, kv_src_idx, slot_id, logical_page, valid_rows);
}

bool StatePoolManager::ensure_slot_pages_range(uint32_t kv_src_idx, uint16_t slot_id,
                                               uint32_t c_start, uint32_t c_end,
                                               std::vector<uint32_t>* newly_allocated_lps_out) {
    if (!impl_) return false;
    std::unique_lock<std::mutex> lk(impl_->mu);
    bool drained = false;
    return impl_->ensure_slot_pages_range_locked(lk, kv_src_idx, slot_id, c_start, c_end, newly_allocated_lps_out, &drained);
}

bool StatePoolManager::ensure_slot_tokens_range(uint16_t slot_id, uint32_t start_tok, uint32_t end_tok,
                                                uint32_t* max_pooled_rows_out,
                                                std::vector<std::pair<uint32_t, uint32_t>>* newly_allocated_out) {
    if (!impl_ || start_tok > end_tok) return false;
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || slot_id >= impl_->max_slots_locked()) return false;
    constexpr uint32_t kSrcRatios[kNumKvSrcLayers] = {2u, 2u, 2u, 1u};
    uint32_t max_rows = max_pooled_rows_out ? *max_pooled_rows_out : 0u;
    bool drained_for_cow = false;
    // S-0236#3 / W8-12: Always track newly allocated (src, lp) across ALL 4 sources so mid-range
    // exhaustion rolls back EVERY newly allocated page transactionally!
    std::vector<std::pair<uint32_t, uint32_t>> txn_newly_alloc;
    const uint64_t done_sig = impl_->completed_q4_signal_val.load(std::memory_order_acquire);
    for (uint32_t src = 0u; src < kNumKvSrcLayers; ++src) {
        const uint32_t r_l     = kSrcRatios[src];
        const uint32_t c_start = start_tok / r_l;
        const uint32_t c_end   = end_tok / r_l;
        // MUST stay outside `if (c_start < c_end)` per RT2-D4-04!
        if (c_end > max_rows) max_rows = c_end;
        std::vector<uint32_t> new_lps;
        if (!impl_->ensure_slot_pages_range_locked(lk, src, slot_id, c_start, c_end, &new_lps, &drained_for_cow)) {
            int32_t* pt = impl_->page_table_locked();
            for (const auto& pr : txn_newly_alloc) {
                int32_t& ent = pt[impl_->pt_off(pr.first, slot_id, pr.second)];
                if (ent >= 0) {
                    (void)impl_->release_kv_page_locked(ent, done_sig);
                    ent = -1;
                }
            }
            if (max_pooled_rows_out) *max_pooled_rows_out = max_rows;
            return false;
        }
        for (uint32_t lp : new_lps) txn_newly_alloc.emplace_back(src, lp);
    }
    if (newly_allocated_out) {
        newly_allocated_out->insert(
            newly_allocated_out->end(), txn_newly_alloc.begin(), txn_newly_alloc.end());
    }
    if (max_pooled_rows_out) *max_pooled_rows_out = max_rows;
    return true;
}

CowForkResult StatePoolManager::fork_slot_cow(uint16_t src_slot, uint16_t dst_slot, uint32_t seq_len) {
    CowForkResult res{};
    if (!impl_) {
        res.error = "StatePoolManager not initialized";
        return res;
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) {
        res.error = "StatePoolManager not initialized";
        return res;
    }
    if (src_slot >= impl_->max_slots_locked() || dst_slot >= impl_->max_slots_locked() || src_slot == dst_slot) {
        res.error = "Invalid src_slot or dst_slot";
        return res;
    }
    if (!impl_->slot_active[src_slot] || !impl_->slot_active[dst_slot] ||
        impl_->slot_draining[src_slot] || impl_->slot_draining[dst_slot]) {
        res.error = "Both src_slot and dst_slot must be active and not draining";
        return res;
    }
    // NP-7 (RT1-D5-17): Fail closed on torn FlowPrefill Layered Prefill state!
    if (impl_->slot_is_layered_dirty[src_slot] != 0u || impl_->in_flight_layer_cursor[src_slot] != 0u) {
        res.error = "fork_slot_cow: src_slot has paused FlowPrefill layered prefill (in_flight_layer_cursor=" +
                    std::to_string(impl_->in_flight_layer_cursor[src_slot]) + ", slot_is_layered_dirty=1)";
        return res;
    }
    if (impl_->slot_is_layered_dirty[dst_slot] != 0u || impl_->in_flight_layer_cursor[dst_slot] != 0u) {
        res.error = "fork_slot_cow: dst_slot has paused FlowPrefill layered prefill (in_flight_layer_cursor=" +
                    std::to_string(impl_->in_flight_layer_cursor[dst_slot]) + ", slot_is_layered_dirty=1)";
        return res;
    }
    if (seq_len > static_cast<uint32_t>(INT32_MAX)) {
        res.error = "seq_len exceeds INT32_MAX";
        return res;
    }

    // Drain in-flight q4 GPU work WITHOUT holding `mu` BEFORE reading src_slot or mutating dst_slot,
    // holding SlotDrainGuard on BOTH slots so neither can be wiped/ABA-recycled across the drain!
    {
        const uint64_t src_gen0 = impl_->slot_gen[src_slot];
        const uint64_t dst_gen0 = impl_->slot_gen[dst_slot];
        Impl::SlotDrainGuard dg_src(impl_, src_slot);
        Impl::SlotDrainGuard dg_dst(impl_, dst_slot);
        std::string drain_err;
        const bool ok = impl_->drain_in_flight_gpu_unlocked(lk, &drain_err);
        dg_dst.release();
        dg_src.release();
        if (!ok) {
            res.error = "Failed to drain in-flight GPU before COW fork: " + drain_err;
            return res;
        }
        if (!impl_->initialized || !impl_->slot_active[src_slot] || !impl_->slot_active[dst_slot] ||
            impl_->slot_gen[src_slot] != src_gen0 || impl_->slot_gen[dst_slot] != dst_gen0 ||
            impl_->slot_is_layered_dirty[src_slot] != 0u || impl_->in_flight_layer_cursor[src_slot] != 0u ||
            impl_->slot_is_layered_dirty[dst_slot] != 0u || impl_->in_flight_layer_cursor[dst_slot] != 0u) {
            res.error = "Slot state changed (or became layered-dirty) during COW drain";
            return res;
        }
    }

    // RT2-D4-04 (COW-5) EXACTNESS GUARD: 64-bit arithmetic avoids int32 overflow when src_pos == INT32_MAX.
    const int32_t src_pos = impl_->slot_pos_locked()[src_slot];
    if (static_cast<int64_t>(src_pos) + 1LL != static_cast<int64_t>(seq_len)) {
        std::ostringstream oss;
        oss << "COW fork seq_len mismatch: src_slot=" << src_slot
            << " has slot_pos+1=" << (static_cast<int64_t>(src_pos) + 1LL)
            << " != requested seq_len=" << seq_len;
        res.error = oss.str();
        return res;
    }

    // Up-front transactional validation BEFORE mutating dst_slot!
    constexpr uint32_t kSrcRatios[kNumKvSrcLayers] = {2u, 2u, 2u, 1u};
    uint32_t needed_clones = 0u;
    for (uint32_t src = 0; src < kNumKvSrcLayers; ++src) {
        const uint32_t ratio = kSrcRatios[src];
        const uint32_t comp_rows = seq_len / ratio;
        if (comp_rows == 0u) continue;
        const uint32_t num_pages = (comp_rows + kPageRows - 1u) / kPageRows;
        if (num_pages > kMaxPagesPerSeq) {
            res.error = "seq_len exceeds kMaxPagesPerSeq";
            return res;
        }
        const uint32_t tail_rows = comp_rows & (kPageRows - 1u);
        for (uint32_t lp = 0; lp < num_pages; ++lp) {
            const int32_t phys = impl_->get_page_table_entry_locked(src, src_slot, lp);
            if (phys < 0) continue;
            if (impl_->kv_page_refcount_locked(phys) == 0u) {
                res.error = "Source slot references unallocated KV page (refcount == 0)";
                return res;
            }
            if ((lp + 1u == num_pages) && (tail_rows != 0u)) {
                needed_clones++;
            }
        }
    }

    // Already drained above under uninterrupted mu; skip_drain=true prevents a second unlock!
    if (!impl_->reset_slot_locked(lk, dst_slot, nullptr, /*skip_drain=*/true)) {
        res.error = "Failed to reset dst_slot";
        return res;
    }
    impl_->reclaim_retired_zero_pages_locked(needed_clones);
    if (impl_->kv_free_list.size() < needed_clones) {
        res.error = "Out of physical KV pages for COW trailing partial-page clones";
        return res;
    }

    auto rollback_dst = [&]() {
        (void)impl_->reset_slot_locked(lk, dst_slot, nullptr, /*skip_drain=*/true);
        res.shared_pages = 0;
        res.cloned_trailing_pages = 0;
        res.restored_odd_partials = false;
    };

    const int32_t pos = (seq_len > 0u) ? static_cast<int32_t>(seq_len - 1u) : -1;
    impl_->slot_pos_locked()[dst_slot] = pos;
    impl_->slot_flags_locked()[dst_slot] =
        kSlotFlagActive | kSlotFlagCowRestored | ((seq_len & 1u) ? kSlotFlagHasOddPartial : 0u);

    // 1. Copy private Layer-0 Slot 6 engram_hist[3] (-1 sentinel preserved; kept {-1,-1,-1} when seq_len == 0)
    if (seq_len > 0u) {
        const int64_t* src_eh = impl_->engram_hist_locked() + static_cast<size_t>(src_slot) * kEngramHistoryDepth;
        int64_t*       dst_eh = impl_->engram_hist_locked() + static_cast<size_t>(dst_slot) * kEngramHistoryDepth;
        std::memcpy(dst_eh, src_eh, kEngramHistoryDepth * sizeof(int64_t));
    }

    // 2. Copy private circular win_ring[0..39] trailing min(seq_len, 128) rows
    if (seq_len > 0u) {
        const uint32_t wlen = compute_win_len(pos);
        uint8_t* wr = impl_->win_ring_locked();
        for (uint32_t layer = 0; layer < kNumLayers; ++layer) {
            for (uint32_t j = 0; j < wlen; ++j) {
                const uint32_t rslot = compute_win_slot(pos, j);
                const size_t src_off = impl_->wr_off(layer, src_slot, rslot);
                const size_t dst_off = impl_->wr_off(layer, dst_slot, rslot);
                std::memcpy(wr + dst_off, wr + src_off, kWinRowBytes);
            }
        }
    }

    // 3. Copy private float32 partial_kv / partial_gate (Slots 4/5) for odd-token restore
    res.restored_odd_partials = ((seq_len & 1u) != 0u);
    if (res.restored_odd_partials) {
        const size_t part_bytes = static_cast<size_t>(kNumRatio2SrcLayers) * kHeadDim * sizeof(float);
        std::memcpy(impl_->partial_kv_locked() + partial_fp32_offset(dst_slot, 0u, 0u),
                    impl_->partial_kv_locked() + partial_fp32_offset(src_slot, 0u, 0u),
                    part_bytes);
        std::memcpy(impl_->partial_gate_locked() + partial_fp32_offset(dst_slot, 0u, 0u),
                    impl_->partial_gate_locked() + partial_fp32_offset(src_slot, 0u, 0u),
                    part_bytes);
    }

    // 4. Share full physical pages in layer-major page_table[4][256][16384] &
    //    COW-clone trailing partial page whenever (seq_len / ratio) & 127 != 0 && ref > 1
    for (uint32_t src = 0; src < kNumKvSrcLayers; ++src) {
        const uint32_t ratio = kSrcRatios[src];
        const uint32_t comp_rows = seq_len / ratio;
        if (comp_rows == 0u) continue;
        const uint32_t num_pages = (comp_rows + kPageRows - 1u) / kPageRows;
        const uint32_t tail_rows = comp_rows & (kPageRows - 1u);

        for (uint32_t lp = 0; lp < num_pages; ++lp) {
            const int32_t phys = impl_->get_page_table_entry_locked(src, src_slot, lp);
            if (phys < 0) continue;
            // RT2-D4-07: Guard kPageCowCloning across retain + page_table bind + optional partial clone.
            struct CowFlagGuard {
                std::vector<uint8_t>& flags;
                int32_t p;
                bool set = false;
                CowFlagGuard(std::vector<uint8_t>& f, int32_t phys_p) : flags(f), p(phys_p) {
                    if (p >= 0 && static_cast<size_t>(p) < flags.size()) {
                        flags[static_cast<size_t>(p)] |= kPageCowCloning;
                        set = true;
                    }
                }
                ~CowFlagGuard() {
                    if (set) {
                        flags[static_cast<size_t>(p)] &= static_cast<uint8_t>(~kPageCowCloning);
                    }
                }
            } cow_guard(impl_->page_flags_vec, phys);

            if (!impl_->retain_kv_page_locked(phys)) {
                rollback_dst();
                res.error = "Failed to retain shared KV page during COW fork";
                return res;
            }
            impl_->page_table_locked()[impl_->pt_off(src, dst_slot, lp)] = phys;
            impl_->update_max_lp_locked(src, dst_slot, lp, phys);

            const bool is_trailing_partial = (lp + 1u == num_pages) && (tail_rows != 0u);
            if (is_trailing_partial && impl_->kv_page_refcount_locked(phys) > 1u) {
                // Already drained above under uninterrupted mu; pass &already_drained_cow (true) so no 2nd unlock!
                bool already_drained_cow = true;
                const int32_t cloned = impl_->ensure_writable_page_locked(
                    lk, src, dst_slot, lp, tail_rows, &already_drained_cow);
                if (cloned < 0) {
                    rollback_dst();
                    res.error = "Out of physical KV pages during COW trailing partial-page clone";
                    return res;
                }
                res.cloned_trailing_pages++;
            } else {
                res.shared_pages++;
            }
        }
    }

    impl_->slot_gen[dst_slot]++;
    res.ok = true;
    return res;
}

// ============================================================================
// ReservationFCFS + 90% Watermark + 40-pg Decode Lease + Preemption / Swap-Out
// ============================================================================
uint32_t StatePoolManager::admission_page_limit() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->admission_page_limit_locked();
}

uint32_t StatePoolManager::free_kv_pages_count() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return 0u;
    const uint64_t total =
        uint64_t(impl_->kv_free_list.size()) +
        uint64_t(impl_->dirty_free_list.size()) +
        uint64_t(impl_->pending_zero_pages.size()) +
        impl_->zero_in_flight_pages_count;
    return static_cast<uint32_t>(std::min<uint64_t>(total, uint64_t(UINT32_MAX)));
}

uint32_t StatePoolManager::available_admission_pages() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->available_admission_pages_locked();
}

bool StatePoolManager::enqueue_reservation(uint64_t req_id, uint32_t prompt_pages, uint32_t decode_lease_pages) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return false;
    if (impl_->active_reservations.count(req_id) > 0u) return false;
    for (const auto& e : impl_->reservation_queue) {
        if (e.req_id == req_id) return false;
    }
    KvReservationEntry entry{};
    entry.req_id = req_id;
    entry.prompt_pages = prompt_pages;
    entry.decode_lease_pages = decode_lease_pages;
    entry.admitted = false;
    impl_->reservation_queue.push_back(entry);
    impl_->metrics.queued_reservations = static_cast<uint32_t>(impl_->reservation_queue.size());
    return true;
}

bool StatePoolManager::try_admit_next(uint64_t& admitted_req_id_out, bool allow_easy_backfill) {
    admitted_req_id_out = 0ULL;
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || impl_->reservation_queue.empty()) return false;

    const uint64_t avail = impl_->available_admission_pages_locked();
    const uint64_t cap = impl_->abi.n_kv_pages_cap;
    const auto& head = impl_->reservation_queue.front();
    const uint64_t head_need = uint64_t(head.prompt_pages) + uint64_t(head.decode_lease_pages);

    // UP4-P8: Q_s-bypass (non-borrowable 2,400 pg reserve outside in_hysteresis_pause;
    // eff_qs_reserve = 0 for tiny test pools < 4,800 pg) + latch-deadlock-free hysteresis.
    constexpr uint64_t kQsReservePages = 2400ULL;
    constexpr uint64_t kQsMaxPromptPages = 200ULL;
    const uint64_t eff_qs_reserve = (cap >= 2ULL * kQsReservePages) ? kQsReservePages : 0ULL;
    const uint64_t pause_floor = (cap * 2ULL) / 100ULL;
    const uint64_t raw_resume = std::min<uint64_t>(
        (cap * 15ULL) / 100ULL,
        (cap * 4ULL) / 100ULL + 2ULL * head_need);
    const uint64_t resume_ceil = (head_need > pause_floor + 1ULL)
        ? std::min<uint64_t>(raw_resume, head_need - 1ULL)
        : std::max<uint64_t>(pause_floor, raw_resume);
    if (avail < pause_floor) {
        impl_->in_hysteresis_pause = true;
    } else if (impl_->in_hysteresis_pause && avail >= resume_ceil) {
        impl_->in_hysteresis_pause = false;
    }

    // 1. Strict FCFS head admission always has top priority
    if (head_need <= avail) {
        const uint32_t need32 = static_cast<uint32_t>(head_need);
        admitted_req_id_out = head.req_id;
        impl_->active_reservations[head.req_id] += need32;
        impl_->reserved_pages_total += need32;
        impl_->reservation_queue.pop_front();
        impl_->backfills_ahead_of_head = 0u;
        impl_->metrics.reserved_pages = impl_->reserved_pages_total;
        impl_->metrics.queued_reservations = static_cast<uint32_t>(impl_->reservation_queue.size());
        return true;
    }

    // 2. Easy Backfill (bounded so FCFS head can never starve) + Q_s-bypass using non-borrowable reserve.
    constexpr uint32_t kMaxBackfillsAheadOfHead = 4u;
    if (!allow_easy_backfill) {
        return false;
    }
    const bool non_qs_backfill_allowed =
        !impl_->in_hysteresis_pause && (impl_->backfills_ahead_of_head < kMaxBackfillsAheadOfHead);
    for (auto it = impl_->reservation_queue.begin() + 1; it != impl_->reservation_queue.end(); ++it) {
        const uint64_t need = uint64_t(it->prompt_pages) + uint64_t(it->decode_lease_pages);
        const bool is_qs_short = (eff_qs_reserve > 0ULL) && (need <= kQsMaxPromptPages) && (need <= eff_qs_reserve);
        if (!is_qs_short && (!non_qs_backfill_allowed || need + eff_qs_reserve > avail)) {
            continue;
        }
        if (need <= avail) {
            const uint32_t need32 = static_cast<uint32_t>(need);
            admitted_req_id_out = it->req_id;
            impl_->active_reservations[it->req_id] += need32;
            impl_->reserved_pages_total += need32;
            impl_->reservation_queue.erase(it);
            if (!is_qs_short) {
                impl_->backfills_ahead_of_head++;
            }
            impl_->metrics.reserved_pages = impl_->reserved_pages_total;
            impl_->metrics.queued_reservations = static_cast<uint32_t>(impl_->reservation_queue.size());
            return true;
        }
    }
    return false;
}

bool StatePoolManager::reserve_decode_lease(uint64_t req_id, uint32_t lease_pages) {
    if (!impl_ || lease_pages == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return false;
    for (const auto& q : impl_->reservation_queue) {
        if (q.req_id == req_id) return false;
    }
    if (lease_pages > impl_->available_admission_pages_locked()) return false;
    impl_->active_reservations[req_id] += lease_pages;
    impl_->reserved_pages_total += lease_pages;
    impl_->metrics.reserved_pages = impl_->reserved_pages_total;
    return true;
}

bool StatePoolManager::consume_reservation_pages(uint64_t req_id, uint32_t pages_allocated) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return false;
    auto it = impl_->active_reservations.find(req_id);
    if (it == impl_->active_reservations.end()) return false;
    const uint32_t dec = std::min(it->second, pages_allocated);
    it->second -= dec;
    impl_->reserved_pages_total =
        (impl_->reserved_pages_total >= dec) ? (impl_->reserved_pages_total - dec) : 0u;
    impl_->metrics.reserved_pages = impl_->reserved_pages_total;
    return true;
}

bool StatePoolManager::release_reservation(uint64_t req_id) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return false;
    auto it = impl_->active_reservations.find(req_id);
    if (it != impl_->active_reservations.end()) {
        if (impl_->reserved_pages_total >= it->second) {
            impl_->reserved_pages_total -= it->second;
        } else {
            impl_->reserved_pages_total = 0u;
        }
        impl_->active_reservations.erase(it);
        impl_->metrics.reserved_pages = impl_->reserved_pages_total;
        return true;
    }
    for (auto qit = impl_->reservation_queue.begin(); qit != impl_->reservation_queue.end(); ++qit) {
        if (qit->req_id == req_id) {
            const bool was_head = (qit == impl_->reservation_queue.begin());
            impl_->reservation_queue.erase(qit);
            if (was_head) {
                impl_->backfills_ahead_of_head = 0u;
            }
            impl_->metrics.queued_reservations = static_cast<uint32_t>(impl_->reservation_queue.size());
            return true;
        }
    }
    return false;
}

bool StatePoolManager::preempt_slot_to_host(uint16_t slot_id, PreemptedSlotSnapshot& out, std::string* err_out) {
    out = PreemptedSlotSnapshot{};
    if (!impl_) {
        if (err_out) *err_out = "preempt_slot_to_host: not initialized";
        return false;
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || slot_id >= impl_->max_slots_locked() ||
        !impl_->slot_active[slot_id] || impl_->slot_draining[slot_id]) {
        if (err_out) *err_out = "preempt_slot_to_host: invalid, inactive, or draining slot";
        return false;
    }
    // NP-7 (RT1-D5-17): Fail closed on torn FlowPrefill Layered Prefill state!
    if (impl_->slot_is_layered_dirty[slot_id] != 0u || impl_->in_flight_layer_cursor[slot_id] != 0u) {
        if (err_out) {
            *err_out = "preempt_slot_to_host: slot has paused FlowPrefill layered prefill (in_flight_layer_cursor=" +
                       std::to_string(impl_->in_flight_layer_cursor[slot_id]) + ", slot_is_layered_dirty=1)";
        }
        return false;
    }
    {
        const uint64_t gen0 = impl_->slot_gen[slot_id];
        Impl::SlotDrainGuard dg(impl_, slot_id);
        const bool ok = impl_->drain_in_flight_gpu_unlocked(lk, err_out);
        dg.release();
        if (!ok) return false;
        if (!impl_->initialized || !impl_->slot_active[slot_id] || impl_->slot_gen[slot_id] != gen0 ||
            impl_->slot_is_layered_dirty[slot_id] != 0u || impl_->in_flight_layer_cursor[slot_id] != 0u) {
            if (err_out) *err_out = "preempt_slot_to_host: slot state changed (or became layered-dirty) during GPU drain";
            return false;
        }
    }

    out.orig_slot_id = slot_id;
    out.slot_pos = impl_->slot_pos_locked()[slot_id];
    out.slot_flags = impl_->slot_flags_locked()[slot_id];
    const int64_t* eh = impl_->engram_hist_locked() + static_cast<size_t>(slot_id) * kEngramHistoryDepth;
    std::memcpy(out.engram_hist[0], eh, kEngramHistoryDepth * sizeof(int64_t));
    std::memcpy(out.engram_hist[1], eh, kEngramHistoryDepth * sizeof(int64_t));

    if (out.slot_pos >= 0) {
        const uint32_t wlen = compute_win_len(out.slot_pos);
        out.win_ring_rows.resize(static_cast<size_t>(kNumLayers) * wlen * kWinRowBytes);
        const uint8_t* wr = impl_->win_ring_locked();
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t j = 0u; j < wlen; ++j) {
                const uint32_t rslot = compute_win_slot(out.slot_pos, j);
                const size_t src_off = impl_->wr_off(l, slot_id, rslot);
                const size_t dst_off = (static_cast<size_t>(l) * wlen + j) * kWinRowBytes;
                std::memcpy(out.win_ring_rows.data() + dst_off, wr + src_off, kWinRowBytes);
            }
        }
    }

    const size_t part_floats = static_cast<size_t>(kNumRatio2SrcLayers) * kHeadDim;
    out.partial_kv_fp32.resize(part_floats);
    out.partial_gate_fp32.resize(part_floats);
    std::memcpy(out.partial_kv_fp32.data(),
                impl_->partial_kv_locked() + partial_fp32_offset(slot_id, 0u, 0u),
                part_floats * sizeof(float));
    std::memcpy(out.partial_gate_fp32.data(),
                impl_->partial_gate_locked() + partial_fp32_offset(slot_id, 0u, 0u),
                part_floats * sizeof(float));

    const int32_t* pt = impl_->page_table_locked();
    for (uint32_t src = 0u; src < kNumKvSrcLayers; ++src) {
        const int32_t* row = pt + impl_->pt_off(src, slot_id, 0u);
        for (uint32_t lp = 0u; lp < kMaxPagesPerSeq; ++lp) {
            const int32_t phys = row[lp];
            if (phys < 0) continue;
            PreemptedPageBlob blob{};
            blob.kv_src_idx = src;
            blob.logical_page = lp;
            blob.kv_bytes.resize(static_cast<size_t>(kPageRows) * impl_->abi.comp_row_bytes);
            blob.idx_bytes.resize(static_cast<size_t>(kPageRows) * impl_->abi.idx_row_bytes);
            const uint8_t* kp = impl_->kv_page_ptr_locked(phys);
            const uint8_t* ip = impl_->idx_page_ptr_locked(phys);
            if (!kp || !ip) {
                if (err_out) *err_out = "preempt_slot_to_host: corrupt physical page pointer";
                out = PreemptedSlotSnapshot{};
                return false;
            }
            std::memcpy(blob.kv_bytes.data(), kp, blob.kv_bytes.size());
            std::memcpy(blob.idx_bytes.data(), ip, blob.idx_bytes.size());
            out.pages.push_back(std::move(blob));
        }
    }

    // Already drained above under uninterrupted mu; skip_drain=true avoids any second unlock!
    uint32_t freed_cnt = 0u;
    if (!impl_->reset_slot_locked(lk, slot_id, &freed_cnt, /*skip_drain=*/true)) {
        if (err_out) *err_out = "preempt_slot_to_host: reset_slot failed";
        out = PreemptedSlotSnapshot{};
        return false;
    }
    impl_->slot_gen[slot_id]++;
    out.pages_freed = freed_cnt;
    out.valid = true;
    impl_->metrics.preemptions_performed++;
    return true;
}

bool StatePoolManager::restore_preempted_slot(uint16_t dst_slot, const PreemptedSlotSnapshot& snap, std::string* err_out) {
    if (!impl_) {
        if (err_out) *err_out = "restore_preempted_slot: not initialized";
        return false;
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || !snap.valid || dst_slot >= impl_->max_slots_locked() ||
        !impl_->slot_active[dst_slot] || impl_->slot_draining[dst_slot]) {
        if (err_out) *err_out = "restore_preempted_slot: invalid snapshot or inactive/draining dst_slot";
        return false;
    }
    // S-0236#1: Fail closed on torn FlowPrefill Layered Prefill state on dst_slot!
    if (impl_->slot_is_layered_dirty[dst_slot] != 0u || impl_->in_flight_layer_cursor[dst_slot] != 0u) {
        if (err_out) {
            *err_out = "restore_preempted_slot: dst_slot has paused FlowPrefill layered prefill (in_flight_layer_cursor=" +
                       std::to_string(impl_->in_flight_layer_cursor[dst_slot]) + ", slot_is_layered_dirty=1)";
        }
        return false;
    }

    // S-0236#2 & #4: Complete up-front snapshot validation BEFORE mutating or resetting dst_slot!
    if (snap.slot_pos < -1) {
        if (err_out) *err_out = "restore_preempted_slot: invalid snap.slot_pos < -1";
        return false;
    }
    if (snap.slot_pos >= 0 && !snap.win_ring_rows.empty()) {
        const size_t expected_win_bytes =
            static_cast<size_t>(kNumLayers) * compute_win_len(snap.slot_pos) * kWinRowBytes;
        if (snap.win_ring_rows.size() != expected_win_bytes) {
            if (err_out) {
                *err_out = "restore_preempted_slot: win_ring_rows byte length mismatch (" +
                           std::to_string(snap.win_ring_rows.size()) + " != " +
                           std::to_string(expected_win_bytes) + ")";
            }
            return false;
        }
    }
    const size_t part_floats = static_cast<size_t>(kNumRatio2SrcLayers) * kHeadDim;
    if ((!snap.partial_kv_fp32.empty() && snap.partial_kv_fp32.size() != part_floats) ||
        (!snap.partial_gate_fp32.empty() && snap.partial_gate_fp32.size() != part_floats)) {
        if (err_out) *err_out = "restore_preempted_slot: partial_kv/gate_fp32 length mismatch";
        return false;
    }
    const size_t expected_kv_page_bytes = static_cast<size_t>(kPageRows) * impl_->abi.comp_row_bytes;
    const size_t expected_idx_page_bytes = static_cast<size_t>(kPageRows) * impl_->abi.idx_row_bytes;
    {
        std::unordered_set<uint64_t> seen_entries;
        if (!snap.pinned_pages.empty()) {
            seen_entries.reserve(snap.pinned_pages.size());
            for (const auto& ref : snap.pinned_pages) {
                if (ref.kv_src_idx >= kNumKvSrcLayers || ref.logical_page >= kMaxPagesPerSeq ||
                    ref.phys_page < 0 || static_cast<uint32_t>(ref.phys_page) >= impl_->abi.n_kv_pages_cap ||
                    impl_->kv_page_refcount_locked(ref.phys_page) == 0u) {
                    if (err_out) *err_out = "restore_preempted_slot: invalid or unallocated COW-pinned page";
                    return false;
                }
                const uint64_t key = (uint64_t(ref.kv_src_idx) << 32) | uint64_t(ref.logical_page);
                if (!seen_entries.insert(key).second) {
                    if (err_out) *err_out = "restore_preempted_slot: duplicate (kv_src_idx, logical_page) in pinned_pages";
                    return false;
                }
            }
        } else {
            seen_entries.reserve(snap.pages.size());
            for (const auto& blob : snap.pages) {
                if (blob.kv_src_idx >= kNumKvSrcLayers || blob.logical_page >= kMaxPagesPerSeq) {
                    if (err_out) *err_out = "restore_preempted_slot: out-of-range page blob index";
                    return false;
                }
                if (blob.kv_bytes.size() != expected_kv_page_bytes ||
                    blob.idx_bytes.size() != expected_idx_page_bytes) {
                    if (err_out) {
                        *err_out = "restore_preempted_slot: cross-codec or truncated page blob size (kv=" +
                                   std::to_string(blob.kv_bytes.size()) + " vs " + std::to_string(expected_kv_page_bytes) +
                                   ", idx=" + std::to_string(blob.idx_bytes.size()) + " vs " + std::to_string(expected_idx_page_bytes) + ")";
                    }
                    return false;
                }
                const uint64_t key = (uint64_t(blob.kv_src_idx) << 32) | uint64_t(blob.logical_page);
                if (!seen_entries.insert(key).second) {
                    if (err_out) *err_out = "restore_preempted_slot: duplicate (kv_src_idx, logical_page) in pages";
                    return false;
                }
            }
        }
    }

    const size_t needed_pages = snap.pinned_pages.empty() ? snap.pages.size() : 0u;
    impl_->reclaim_retired_zero_pages_locked(needed_pages);
    if (impl_->kv_free_list.size() + impl_->dirty_free_list.size() < needed_pages) {
        if (err_out) *err_out = "restore_preempted_slot: insufficient free KV pages";
        return false;
    }
    if (!impl_->reset_slot_locked(lk, dst_slot)) {
        if (err_out) *err_out = "restore_preempted_slot: reset_slot failed";
        return false;
    }
    if (!impl_->initialized || !impl_->slot_active[dst_slot] || impl_->slot_draining[dst_slot] ||
        impl_->slot_is_layered_dirty[dst_slot] != 0u || impl_->in_flight_layer_cursor[dst_slot] != 0u) {
        if (err_out) *err_out = "restore_preempted_slot: dst_slot deactivated, layered-dirty, or shutdown during reset";
        return false;
    }
    impl_->reclaim_retired_zero_pages_locked(needed_pages);
    if (impl_->kv_free_list.size() + impl_->dirty_free_list.size() < needed_pages) {
        if (err_out) *err_out = "restore_preempted_slot: insufficient free KV pages after reset";
        return false;
    }

    const uint64_t done_sig = impl_->completed_q4_signal_val.load(std::memory_order_acquire);
    if (!snap.pinned_pages.empty()) {
        // UP6-P8 COW-preserving restore: retain pinned physical page IDs directly (0 byte copies!)
        for (const auto& ref : snap.pinned_pages) {
            if (ref.phys_page < 0 || !impl_->retain_kv_page_locked(ref.phys_page)) {
                (void)impl_->reset_slot_locked(lk, dst_slot, nullptr, /*skip_drain=*/true);
                if (err_out) *err_out = "restore_preempted_slot: failed retaining COW-pinned page";
                return false;
            }
            if (!impl_->set_page_table_entry_locked(ref.kv_src_idx, dst_slot, ref.logical_page, ref.phys_page)) {
                (void)impl_->release_kv_page_locked(ref.phys_page, done_sig);
                (void)impl_->reset_slot_locked(lk, dst_slot, nullptr, /*skip_drain=*/true);
                if (err_out) *err_out = "restore_preempted_slot: failed binding COW-pinned page";
                return false;
            }
        }
    } else {
        for (const auto& blob : snap.pages) {
            const int32_t phys = impl_->alloc_kv_page_locked();
            if (phys < 0 || !impl_->set_page_table_entry_locked(blob.kv_src_idx, dst_slot, blob.logical_page, phys)) {
                if (phys >= 0) (void)impl_->release_kv_page_locked(phys, done_sig);
                (void)impl_->reset_slot_locked(lk, dst_slot, nullptr, /*skip_drain=*/true);
                if (err_out) *err_out = "restore_preempted_slot: failed allocating/binding physical page";
                return false;
            }
            std::memcpy(impl_->kv_page_ptr_locked(phys), blob.kv_bytes.data(), blob.kv_bytes.size());
            std::memcpy(impl_->idx_page_ptr_locked(phys), blob.idx_bytes.data(), blob.idx_bytes.size());
        }
    }

    impl_->slot_pos_locked()[dst_slot] = snap.slot_pos;
    impl_->slot_flags_locked()[dst_slot] = snap.slot_flags | kSlotFlagActive;
    impl_->slot_gen[dst_slot]++;
    std::memcpy(impl_->engram_hist_locked() + static_cast<size_t>(dst_slot) * kEngramHistoryDepth,
                snap.engram_hist[0], kEngramHistoryDepth * sizeof(int64_t));

    if (snap.slot_pos >= 0 && !snap.win_ring_rows.empty()) {
        const uint32_t wlen = compute_win_len(snap.slot_pos);
        uint8_t* wr = impl_->win_ring_locked();
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t j = 0u; j < wlen; ++j) {
                const uint32_t rslot = compute_win_slot(snap.slot_pos, j);
                const size_t src_off = (static_cast<size_t>(l) * wlen + j) * kWinRowBytes;
                const size_t dst_off = impl_->wr_off(l, dst_slot, rslot);
                std::memcpy(wr + dst_off, snap.win_ring_rows.data() + src_off, kWinRowBytes);
            }
        }
    }

    if (snap.partial_kv_fp32.size() == part_floats && snap.partial_gate_fp32.size() == part_floats) {
        std::memcpy(impl_->partial_kv_locked() + partial_fp32_offset(dst_slot, 0u, 0u),
                    snap.partial_kv_fp32.data(), part_floats * sizeof(float));
        std::memcpy(impl_->partial_gate_locked() + partial_fp32_offset(dst_slot, 0u, 0u),
                    snap.partial_gate_fp32.data(), part_floats * sizeof(float));
    }
    return true;
}

// ============================================================================
// V41GpuFreedPagesRingHeader Per-CB-Slot SPSC [3] x 8192 CPU Drain (NP-1)
// ============================================================================
bool StatePoolManager::bind_freed_pages_ring_slot(uint32_t slot,
                                                  V41GpuFreedPagesRingHeader* header,
                                                  uint64_t header_gpu_addr,
                                                  V41FreedPageEntry* entries) {
    if (!impl_ || slot >= kFreedPagesRingSlots || !header || !entries || header->capacity == 0u ||
        (header->capacity & (header->capacity - 1u)) != 0u ||
        header->mask != header->capacity - 1u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized) return false;
    impl_->freed_ring_hdrs[slot] = header;
    impl_->freed_ring_entries[slot] = entries;
    impl_->freed_ring_gpu_addrs[slot] = header_gpu_addr;
    if (slot == 0u) {
        impl_->abi.freed_pages_ring_ptr = header_gpu_addr;
        std::memcpy(impl_->bAbi.contents, &impl_->abi, sizeof(impl_->abi));
    }
    return true;
}

bool StatePoolManager::bind_freed_pages_ring(V41GpuFreedPagesRingHeader* header,
                                             uint64_t header_gpu_addr,
                                             V41FreedPageEntry* entries) {
    return bind_freed_pages_ring_slot(0u, header, header_gpu_addr, entries);
}

uint32_t StatePoolManager::drain_gpu_freed_pages_ring_slot(uint32_t slot, std::string* err_out) {
    if (!impl_ || slot >= kFreedPagesRingSlots) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || !impl_->freed_ring_hdrs[slot] || !impl_->freed_ring_entries[slot]) {
        return 0u;
    }
    auto* hdr = impl_->freed_ring_hdrs[slot];
    auto* entries = impl_->freed_ring_entries[slot];
    std::atomic_ref<uint32_t> head_ref(hdr->gpu_write_head);
    std::atomic_ref<uint32_t> tail_ref(hdr->cpu_read_tail);
    std::atomic_ref<uint32_t> ovf_ref(hdr->overflow_count);

    const uint32_t ovf = ovf_ref.load(std::memory_order_acquire);
    const uint32_t head = head_ref.load(std::memory_order_acquire);
    uint32_t tail = tail_ref.load(std::memory_order_relaxed);
    const uint32_t pending = static_cast<uint32_t>(head - tail);

    // Fatal ring overflow / wrap guard: NEVER free wrapped or corrupted ring slots!
    if (ovf != 0u || pending > hdr->capacity) {
        if (err_out) {
            *err_out = "FATAL V41GpuFreedPagesRingHeader[" + std::to_string(slot) +
                       "] overflow (overflow_count=" + std::to_string(ovf) +
                       ", pending=" + std::to_string(pending) +
                       ", capacity=" + std::to_string(hdr->capacity) + "); refusing to free wrapped slots";
        }
        return 0u;
    }

    const uint32_t mask = hdr->mask;
    const uint64_t retire_sig = impl_->completed_q4_signal_val.load(std::memory_order_acquire);
    uint32_t drained = 0u;
    while (tail != head) {
        const V41FreedPageEntry ent = entries[tail & mask];
        if (ent.phys_page >= 0 && impl_->release_kv_page_locked(ent.phys_page, retire_sig)) {
            ++drained;
        }
        ++tail;
    }
    if (pending > 0u) {
        tail_ref.store(tail, std::memory_order_release);
    }
    if (drained > 0u) {
        impl_->metrics.gpu_freed_pages_drained += drained;
    }
    return drained;
}

void StatePoolManager::set_slot_layered_state(uint16_t slot_id, uint8_t layer_cursor, bool dirty) noexcept {
    if (!impl_ || slot_id >= kMaxBatch) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const bool was_dirty = (impl_->slot_is_layered_dirty[slot_id] != 0u);
    const bool now_dirty = dirty || (layer_cursor > 0u);
    impl_->in_flight_layer_cursor[slot_id] = layer_cursor;
    impl_->slot_is_layered_dirty[slot_id] = now_dirty ? 1u : 0u;
    // S-0236#5: Bump slot_gen so any in-flight drain guard detects concurrent layered-state transitions!
    impl_->slot_gen[slot_id]++;
    if (!was_dirty && now_dirty) {
        impl_->paused_layered_count.fetch_add(1u, std::memory_order_acq_rel);
    } else if (was_dirty && !now_dirty) {
        const uint32_t prev = impl_->paused_layered_count.load(std::memory_order_acquire);
        if (prev > 0u) impl_->paused_layered_count.fetch_sub(1u, std::memory_order_acq_rel);
    }
}

void StatePoolManager::clear_slot_layered_state(uint16_t slot_id) noexcept {
    set_slot_layered_state(slot_id, 0u, false);
}

uint8_t StatePoolManager::slot_in_flight_layer_cursor(uint16_t slot_id) const noexcept {
    if (!impl_ || slot_id >= kMaxBatch) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->in_flight_layer_cursor[slot_id];
}

bool StatePoolManager::is_slot_layered_dirty(uint16_t slot_id) const noexcept {
    if (!impl_ || slot_id >= kMaxBatch) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->slot_is_layered_dirty[slot_id] != 0u;
}

bool StatePoolManager::any_paused_layered_prefill() const noexcept {
    if (!impl_) return false;
    return impl_->paused_layered_count.load(std::memory_order_acquire) > 0u;
}

uint32_t StatePoolManager::paused_layered_prefill_count() const noexcept {
    if (!impl_) return 0u;
    return impl_->paused_layered_count.load(std::memory_order_acquire);
}

uint32_t StatePoolManager::truncate_slot_pages(uint16_t slot_id, uint32_t rollback_to_pos) noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->initialized || slot_id >= impl_->max_slots_locked()) return 0u;
    static constexpr uint32_t kSrcRatios[kNumKvSrcLayers] = {2u, 2u, 2u, 1u};
    uint32_t released = 0u;
    for (uint32_t src = 0u; src < kNumKvSrcLayers; ++src) {
        const uint32_t ratio = kSrcRatios[src];
        const uint32_t c_keep = rollback_to_pos / ratio;
        const uint32_t keep_pages = (c_keep + kPageRows - 1u) / kPageRows;
        int32_t* row = impl_->page_table_locked() + impl_->pt_off(src, slot_id, 0u);
        for (uint32_t lp = keep_pages; lp < kMaxPagesPerSeq; ++lp) {
            const int32_t old_phys = row[lp];
            if (old_phys >= 0) {
                row[lp] = -1;
                (void)impl_->release_kv_page_locked(old_phys);
                released += 1u;
            }
        }
    }
    impl_->slot_pos_locked()[slot_id] =
        (rollback_to_pos > 0u) ? static_cast<int32_t>(rollback_to_pos - 1u) : -1;
    return released;
}

uint32_t StatePoolManager::drain_gpu_freed_pages_ring(std::string* err_out) {
    uint32_t total = 0u;
    for (uint32_t s = 0u; s < kFreedPagesRingSlots; ++s) {
        std::string slot_err;
        total += drain_gpu_freed_pages_ring_slot(s, err_out ? &slot_err : nullptr);
        if (!slot_err.empty() && err_out && err_out->empty()) {
            *err_out = slot_err;
        }
    }
    return total;
}

// ============================================================================
// UP6-P8: Reclaimable GPU Pin Counter & Async v41_p1_zero_freed_pages Queue
// ============================================================================
void StatePoolManager::set_reclaimable_gpu_pin_pages(uint32_t n) noexcept {
    if (impl_) impl_->reclaimable_gpu_pin_pages.store(n, std::memory_order_release);
}

uint32_t StatePoolManager::reclaimable_gpu_pin_pages() const noexcept {
    return impl_ ? impl_->reclaimable_gpu_pin_pages.load(std::memory_order_acquire) : 0u;
}

uint32_t StatePoolManager::retain_sealed_pages(const std::vector<int32_t>& phys_pages) {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    uint32_t retained = 0u;
    for (int32_t p : phys_pages) {
        if (impl_->retain_kv_page_locked(p)) ++retained;
    }
    return retained;
}

uint32_t StatePoolManager::release_sealed_pages(const std::vector<int32_t>& phys_pages) {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint64_t sig = impl_->last_submitted_q4_signal_val.load(std::memory_order_acquire);
    uint32_t released = 0u;
    for (int32_t p : phys_pages) {
        if (impl_->release_kv_page_locked(p, sig)) ++released;
    }
    return released;
}

void StatePoolManager::set_async_zero_enabled(bool enabled) noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->async_zero_enabled = enabled;
}

void StatePoolManager::set_q4_signal_timeline(uint64_t last_submitted, uint64_t completed) noexcept {
    if (!impl_) return;
    impl_->last_submitted_q4_signal_val.store(last_submitted, std::memory_order_release);
    impl_->completed_q4_signal_val.store(completed, std::memory_order_release);
}

uint32_t StatePoolManager::pending_zero_page_count() const noexcept {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return static_cast<uint32_t>(impl_->pending_zero_pages.size() + impl_->zero_in_flight_pages_count);
}

uint32_t StatePoolManager::take_pending_zero_pages_batch(uint32_t max_n, uint64_t ready_signal_val,
                                                         std::vector<uint32_t>& out_ids) {
    out_ids.clear();
    if (!impl_ || max_n == 0u) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    out_ids.reserve(std::min<size_t>(max_n, impl_->pending_zero_pages.size()));
    while (!impl_->pending_zero_pages.empty() && out_ids.size() < max_n) {
        const auto& front = impl_->pending_zero_pages.front();
        if (front.retire_signal_val > ready_signal_val) break;
        if (front.phys_page >= 0) {
            out_ids.push_back(static_cast<uint32_t>(front.phys_page));
        }
        impl_->pending_zero_pages.pop_front();
    }
    impl_->metrics.pending_zero_pages =
        static_cast<uint32_t>(impl_->pending_zero_pages.size() + impl_->zero_in_flight_pages_count);
    return static_cast<uint32_t>(out_ids.size());
}

void StatePoolManager::mark_zero_batch_in_flight(const std::vector<uint32_t>& ids, uint64_t signal_val) {
    if (!impl_ || ids.empty()) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->zero_in_flight_pages_count += ids.size();
    impl_->zero_in_flight_batches.push_back(Impl::InFlightZeroBatch{signal_val, ids});
    impl_->metrics.pending_zero_pages =
        static_cast<uint32_t>(impl_->pending_zero_pages.size() + impl_->zero_in_flight_pages_count);
}

void StatePoolManager::requeue_pending_zero_pages(const std::vector<uint32_t>& ids, uint64_t retire_signal_val) {
    if (!impl_ || ids.empty()) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (auto it = ids.rbegin(); it != ids.rend(); ++it) {
        impl_->pending_zero_pages.push_front(PendingZeroPage{static_cast<int32_t>(*it), retire_signal_val});
    }
    impl_->metrics.pending_zero_pages =
        static_cast<uint32_t>(impl_->pending_zero_pages.size() + impl_->zero_in_flight_pages_count);
}

uint32_t StatePoolManager::reap_completed_zero_batches(uint64_t completed_signal_val) {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->reap_completed_zero_batches_locked(completed_signal_val);
}

bool StatePoolManager::has_spare_kv_slab() const noexcept {
    return impl_ ? impl_->has_spare_kv_slab() : false;
}

void StatePoolManager::discard_spare_kv_slab() {
    if (impl_) impl_->discard_spare_kv_slab();
}

void StatePoolManager::mirror_slot_pos_cpu(uint16_t slot_id, int32_t pos) noexcept {
    if (impl_) impl_->mirror_slot_pos_cpu(slot_id, pos);
}

uint64_t StatePoolManager::lazy_freed_pages_count() const noexcept {
    return impl_ ? impl_->lazy_freed_pages_count() : 0ULL;
}

void StatePoolManager::note_freed_ring_signal(uint32_t cb_slot, uint64_t cb_seq) {
    if (impl_) impl_->note_freed_ring_signal(cb_slot, cb_seq);
}

void StatePoolManager::set_cb_fence_state(uint64_t submitted_cb_seq, uint64_t alloc_ev_seq) {
    if (impl_) impl_->set_cb_fence_state(submitted_cb_seq, alloc_ev_seq);
}

uint32_t StatePoolManager::record_cb_fence_complete(uint64_t alloc_ev_seq) {
    return impl_ ? impl_->record_cb_fence_complete(alloc_ev_seq) : 0u;
}

void StatePoolManager::set_avail_clean_gib(double avail_clean_gib) {
    if (impl_) impl_->set_avail_clean_gib(avail_clean_gib);
}

bool StatePoolManager::attach_case_c_reader(uint16_t slot_id, uint64_t alloc_ev_seq, uint64_t cur_step) {
    return impl_ ? impl_->attach_case_c_reader(slot_id, alloc_ev_seq, cur_step) : false;
}

bool StatePoolManager::detach_case_c_reader(uint16_t slot_id) {
    return impl_ ? impl_->detach_case_c_reader(slot_id) : false;
}

bool StatePoolManager::release_frozen_slot(uint16_t slot_id, uint64_t cur_cb_seq) {
    return impl_ ? impl_->release_frozen_slot(slot_id, cur_cb_seq) : false;
}

int32_t StatePoolManager::begin_pre_staging(const std::vector<uint32_t>& target_pages) {
    return impl_ ? impl_->begin_pre_staging(target_pages) : -1;
}

bool StatePoolManager::mark_ready_to_admit(uint16_t slot_id) {
    return impl_ ? impl_->mark_ready_to_admit(slot_id) : false;
}

bool StatePoolManager::promote_ready_to_active(uint16_t slot_id) {
    return impl_ ? impl_->promote_ready_to_active(slot_id) : false;
}

bool StatePoolManager::abort_pre_staging(uint16_t slot_id) {
    return impl_ ? impl_->abort_pre_staging(slot_id) : false;
}

QuarantineRing* StatePoolManager::quarantine_ring() noexcept {
    return impl_ ? impl_->quarantine_ring() : nullptr;
}

HybridGpuStopTable* StatePoolManager::stop_table() noexcept {
    return impl_ ? impl_->stop_table() : nullptr;
}

PosixUmaPersistPool* StatePoolManager::persist_pool() noexcept {
    return impl_ ? impl_->persist_pool() : nullptr;
}

void StatePoolManager::set_q4_fence_callbacks(Q4FenceCaptureCallback capture_cb, Q4FenceWaitCallback wait_cb) {
    if (impl_) impl_->set_q4_fence_callbacks(std::move(capture_cb), std::move(wait_cb));
}

void StatePoolManager::set_tail_zero_on_release(bool enable) noexcept {
    if (impl_) impl_->set_tail_zero_on_release(enable);
}

void StatePoolManager::reset_layer_stages() {
    if (impl_) impl_->layer_stages.fill(LayerKvStage::kIdle);
}

LayerKvStage StatePoolManager::current_layer_stage(uint32_t layer_idx) const noexcept {
    if (!impl_ || layer_idx >= kNumLayers) return LayerKvStage::kIdle;
    return impl_->layer_stages[layer_idx];
}

bool StatePoolManager::begin_layer_stage(uint32_t layer_idx, LayerKvStage next_stage, std::string* err_out) {
    if (!is_initialized() || layer_idx >= kNumLayers) {
        if (err_out) *err_out = "Invalid layer_idx or uninitialized StatePoolManager";
        return false;
    }

    const LayerKvStage cur = impl_->layer_stages[layer_idx];
    const uint32_t ratio = layer_compress_ratio(layer_idx);
    const bool is_src = is_kv_source_layer(layer_idx);
    const bool is_post_cand_idx = (layer_idx == 24u || layer_idx == 28u || layer_idx == 32u || layer_idx == 36u);

    bool valid = false;
    if (ratio == 0u) {
        // L0..L1: SWA-only (no compressor/indexer/pool!)
        valid = (cur == LayerKvStage::kIdle && next_stage == LayerKvStage::kAttnDone);
    } else if (is_src) {
        // Strict v3 Pillar 2 ordering on KV-source layers {L2, L8, L14, L20}:
        //   Comp(FP32) -> UpdK(Slot 3) -> Idx -> Pool(Slot 2) -> Attn
        if (cur == LayerKvStage::kIdle && next_stage == LayerKvStage::kCompDone) valid = true;
        else if (cur == LayerKvStage::kCompDone && next_stage == LayerKvStage::kUpdKDone) valid = true;
        else if (cur == LayerKvStage::kUpdKDone && next_stage == LayerKvStage::kIdxDone) valid = true;
        else if (cur == LayerKvStage::kIdxDone && next_stage == LayerKvStage::kPoolDone) valid = true;
        else if (cur == LayerKvStage::kPoolDone && next_stage == LayerKvStage::kAttnDone) valid = true;
    } else if (is_post_cand_idx) {
        // Post-candidate indexer layers {L24, L28, L32, L36}: Idx -> Attn
        if (cur == LayerKvStage::kIdle && next_stage == LayerKvStage::kIdxDone) valid = true;
        else if (cur == LayerKvStage::kIdxDone && next_stage == LayerKvStage::kAttnDone) valid = true;
    } else {
        // Consumer layers sharing upstream KV & topk_idx: Idle -> Attn
        valid = (cur == LayerKvStage::kIdle && next_stage == LayerKvStage::kAttnDone);
    }

    if (!valid) {
        if (err_out) {
            std::ostringstream oss;
            oss << "Layer " << layer_idx << " stage ordering violation: cannot transition from stage "
                << static_cast<int>(cur) << " to " << static_cast<int>(next_stage)
                << " (strict v3 order: Comp(1)->UpdK(2)->Idx(3)->Pool(4)->Attn(5))";
            *err_out = oss.str();
        }
        return false;
    }

    impl_->layer_stages[layer_idx] = next_stage;
    return true;
}

id<MTLDevice>       StatePoolManager::device() const noexcept                  { return impl_->device; }
id<MTLBuffer>       StatePoolManager::abi_buffer() const noexcept              { return impl_->bAbi; }
id<MTLBuffer>       StatePoolManager::win_ring_buffer() const noexcept         { return impl_->bWinRing; }
id<MTLBuffer>       StatePoolManager::page_table_buffer() const noexcept       { return impl_->bPageTable; }
id<MTLBuffer>       StatePoolManager::slot_pos_buffer() const noexcept         { return impl_->bSlotPos; }
id<MTLBuffer>       StatePoolManager::engram_hist_buffer() const noexcept      { return impl_->bEngramHist; }
id<MTLBuffer>       StatePoolManager::partial_kv_buffer() const noexcept       { return impl_->bPartialKv; }
id<MTLBuffer>       StatePoolManager::partial_gate_buffer() const noexcept     { return impl_->bPartialGate; }
id<MTLBuffer>       StatePoolManager::topk_idx_buffer() const noexcept         { return impl_->bTopkIdx; }
id<MTLBuffer>       StatePoolManager::part_o_buffer() const noexcept           { return impl_->bPartO; }
id<MTLBuffer>       StatePoolManager::part_m_buffer() const noexcept           { return impl_->bPartM; }

void StatePoolManager::reset_splitk_head_done_tail() noexcept {
    if (!impl_ || impl_->bPartM == nil || impl_->bPartM.contents == nullptr) return;
    constexpr size_t kPartMBaseBytes = 128u * kNumHeads * sizeof(float); // 32,768 B
    constexpr size_t kHeadDoneBytes  = 32768u; // Full 32 KiB tail matching bPartM allocation (B*SK<=128, W6-11!)
    if (impl_->bPartM.length >= kPartMBaseBytes + kHeadDoneBytes) {
        std::memset(static_cast<uint8_t*>(impl_->bPartM.contents) + kPartMBaseBytes, 0, kHeadDoneBytes);
    }
}

id<MTLBuffer>       StatePoolManager::part_l_buffer() const noexcept           { return impl_->bPartL; }
id<MTLResidencySet> StatePoolManager::state_pool_residency_set() const noexcept{ return impl_->rsStatePool; }
id<MTLResidencySet> StatePoolManager::kv_pool_residency_set() const noexcept   { return impl_->rsKvSlabs.empty() ? nil : impl_->rsKvSlabs[0]; }
id<MTLResidencySet> StatePoolManager::idx_pool_residency_set() const noexcept  { return impl_->rsIdxSlabs.empty() ? nil : impl_->rsIdxSlabs[0]; }
id<MTLResidencySet> StatePoolManager::scratch_residency_set() const noexcept   { return impl_->rsScratch; }
std::vector<id<MTLResidencySet>> StatePoolManager::kv_slab_residency_sets() const  { return impl_->rsKvSlabs; }
std::vector<id<MTLResidencySet>> StatePoolManager::idx_slab_residency_sets() const { return impl_->rsIdxSlabs; }

std::vector<id<MTLBuffer>> StatePoolManager::state_pool_buffers() const {
    return {impl_->bAbi, impl_->bSlotPos, impl_->bSlotFlags, impl_->bEngramHist, impl_->bWinRing,
            impl_->bPageTable, impl_->bPartialKv, impl_->bPartialGate, impl_->bPrevTop512};
}
std::vector<id<MTLBuffer>> StatePoolManager::kv_slab_buffers() const  { return impl_->kvSlabs; }
std::vector<id<MTLBuffer>> StatePoolManager::kv_slab_group0_buffers() const {
    std::vector<id<MTLBuffer>> out;
    if (impl_->kvSlabs.empty()) return out;
    const uint64_t slab0_bytes = (impl_->kvSlabs[0] != nil) ? static_cast<uint64_t>(impl_->kvSlabs[0].length) : 0ULL;
    const size_t n = static_cast<size_t>(
        v41_kv_group0_slab_count(static_cast<uint32_t>(impl_->kvSlabs.size()), slab0_bytes));
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.push_back(impl_->kvSlabs[i]);
    return out;
}
std::vector<id<MTLBuffer>> StatePoolManager::kv_slab_group1_buffers() const {
    std::vector<id<MTLBuffer>> out;
    if (impl_->kvSlabs.empty()) return out;
    const uint64_t slab0_bytes = (impl_->kvSlabs[0] != nil) ? static_cast<uint64_t>(impl_->kvSlabs[0].length) : 0ULL;
    const size_t n0 = static_cast<size_t>(
        v41_kv_group0_slab_count(static_cast<uint32_t>(impl_->kvSlabs.size()), slab0_bytes));
    for (size_t i = n0; i < impl_->kvSlabs.size(); ++i) out.push_back(impl_->kvSlabs[i]);
    return out;
}
std::vector<id<MTLBuffer>> StatePoolManager::idx_slab_buffers() const { return impl_->idxSlabs; }
std::vector<id<MTLBuffer>> StatePoolManager::scratch_buffers() const {
    return {impl_->bPageRefcount, impl_->bTopkIdx, impl_->bCandidates, impl_->bPartO, impl_->bPartM, impl_->bPartL};
}

bool StatePoolManager::attach_to_queue(id<MTL4CommandQueue> queue, std::string* err_out) {
    if (!is_initialized() || !queue) {
        if (err_out) *err_out = "StatePoolManager not initialized or queue is nil";
        return false;
    }
    std::vector<id<MTLResidencySet>> all_sets;
    all_sets.reserve(2 + impl_->rsKvSlabs.size() + impl_->rsIdxSlabs.size());
    if (impl_->rsStatePool) all_sets.push_back(impl_->rsStatePool);
    for (id<MTLResidencySet> rs : impl_->rsKvSlabs)  if (rs) all_sets.push_back(rs);
    for (id<MTLResidencySet> rs : impl_->rsIdxSlabs) if (rs) all_sets.push_back(rs);
    if (impl_->rsScratch) all_sets.push_back(impl_->rsScratch);
    if (all_sets.size() > kMaxResidencySets) {
        if (err_out) *err_out = "StatePoolManager::attach_to_queue exceeds kMaxResidencySets (32)";
        return false;
    }
    if (!all_sets.empty()) {
        [queue addResidencySets:all_sets.data() count:static_cast<NSUInteger>(all_sets.size())];
    }
    return true;
}

void StatePoolManager::detach_from_queue(id<MTL4CommandQueue> queue) {
    if (!is_initialized() || !queue) return;
    std::vector<id<MTLResidencySet>> all_sets;
    all_sets.reserve(2 + impl_->rsKvSlabs.size() + impl_->rsIdxSlabs.size());
    if (impl_->rsStatePool) all_sets.push_back(impl_->rsStatePool);
    for (id<MTLResidencySet> rs : impl_->rsKvSlabs)  if (rs) all_sets.push_back(rs);
    for (id<MTLResidencySet> rs : impl_->rsIdxSlabs) if (rs) all_sets.push_back(rs);
    if (impl_->rsScratch) all_sets.push_back(impl_->rsScratch);
    if (!all_sets.empty()) {
        [queue removeResidencySets:all_sets.data() count:static_cast<NSUInteger>(all_sets.size())];
    }
}

void StatePoolManager::encode_chunked_copy_m4(id<MTL4ComputeCommandEncoder> enc,
                                              id<MTLBuffer> src, uint64_t src_off,
                                              id<MTLBuffer> dst, uint64_t dst_off,
                                              uint64_t total_bytes) {
    // Hard macOS 27.2.1 driver invariant: chunk strictly <= 2 GiB (kMaxBlitChunkBytes)
    uint64_t done = 0;
    while (done < total_bytes) {
        const uint64_t chunk = std::min(kMaxBlitChunkBytes, total_bytes - done);
        [enc copyFromBuffer:src
               sourceOffset:static_cast<NSUInteger>(src_off + done)
                   toBuffer:dst
          destinationOffset:static_cast<NSUInteger>(dst_off + done)
                       size:static_cast<NSUInteger>(chunk)];
        done += chunk;
    }
}

void StatePoolManager::encode_chunked_fill_m3(id<MTLBlitCommandEncoder> blit,
                                              id<MTLBuffer> dst, uint64_t dst_off,
                                              uint64_t total_bytes, uint8_t value) {
    // Hard macOS 27.2.1 driver invariant: chunk strictly <= 2 GiB (kMaxBlitChunkBytes)
    uint64_t done = 0;
    while (done < total_bytes) {
        const uint64_t chunk = std::min(kMaxBlitChunkBytes, total_bytes - done);
        [blit fillBuffer:dst
                   range:NSMakeRange(static_cast<NSUInteger>(dst_off + done), static_cast<NSUInteger>(chunk))
                   value:value];
        done += chunk;
    }
}

// ============================================================================
// UP3-P2: PrefixBlockIndex COW Implementation (128 B PrefixProvenanceKey)
// ============================================================================
namespace {
inline uint64_t fnv1a_bytes(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}
} // namespace

size_t PrefixBlockIndex::KeyHash::operator()(const PrefixProvenanceKey& k) const noexcept {
    return static_cast<size_t>(fnv1a_bytes(&k, sizeof(PrefixProvenanceKey)));
}

bool PrefixBlockIndex::KeyEqual::operator()(
    const PrefixProvenanceKey& a, const PrefixProvenanceKey& b) const noexcept {
    return std::memcmp(&a, &b, sizeof(PrefixProvenanceKey)) == 0;
}

bool PrefixBlockIndex::insert_or_update(const PrefixBlockEntry& entry) {
    // Reject any padded win_ring (e.g. forbidden 81,920 B/layer stride): MUST be 0 or exact 2,703,360 B!
    if (!entry.packed_win_ring.empty() && entry.packed_win_ring.size() != kV41WinRingSlotBytes) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    PrefixBlockEntry copy = entry;
    copy.last_access_tick = tick_++;
    entries_[copy.key] = std::move(copy);
    return true;
}

bool PrefixBlockIndex::lookup(const PrefixProvenanceKey& key, PrefixBlockEntry& out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it == entries_.end()) return false;
    it->second.last_access_tick = tick_++;
    it->second.hit_count++;
    out = it->second;
    return true;
}

std::vector<int32_t> PrefixBlockIndex::evict_lru_pages(
    uint32_t need_pages, bool prefer_tail_zone, bool allow_evict_hot_tier) {
    std::vector<int32_t> evicted;
    if (need_pages == 0u) return evicted;
    std::lock_guard<std::mutex> lk(mu_);

    uint64_t hot_tier_pages = 0ULL;
    std::vector<decltype(entries_)::iterator> cands;
    cands.reserve(entries_.size());
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->second.is_hot_tier_16k) {
            hot_tier_pages += it->second.kv_phys_pages.size();
        }
        if (it->second.saver_pins == 0u) {
            cands.push_back(it);
        }
    }
    std::sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
        const bool a_hot = a->second.is_hot_tier_16k;
        const bool b_hot = b->second.is_hot_tier_16k;
        if (a_hot != b_hot) return !a_hot;
        if (a->second.prefers_tail_zone != b->second.prefers_tail_zone) {
            return prefer_tail_zone ? a->second.prefers_tail_zone : !a->second.prefers_tail_zone;
        }
        return a->second.last_access_tick < b->second.last_access_tick;
    });

    std::vector<PrefixProvenanceKey> to_erase;
    for (auto it : cands) {
        if (evicted.size() >= need_pages) break;
        const bool is_hot = it->second.is_hot_tier_16k;
        const size_t n_pg = it->second.kv_phys_pages.size();
        if (is_hot && !allow_evict_hot_tier && hot_tier_pages <= hot_tier_guard_pages_) {
            continue;
        }
        evicted.insert(evicted.end(), it->second.kv_phys_pages.begin(), it->second.kv_phys_pages.end());
        if (is_hot) {
            hot_tier_pages = (hot_tier_pages >= n_pg) ? (hot_tier_pages - n_pg) : 0ULL;
        }
        to_erase.push_back(it->first);
    }
    for (const auto& k : to_erase) {
        entries_.erase(k);
    }
    return evicted;
}

size_t PrefixBlockIndex::entry_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

uint64_t PrefixBlockIndex::tracked_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t tot = 0ULL;
    for (const auto& kv : entries_) {
        tot += kv.second.kv_phys_pages.size();
    }
    return tot;
}

} // namespace omlx::v41
