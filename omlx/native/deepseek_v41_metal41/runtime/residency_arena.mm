// SPDX-License-Identifier: MIT
// Option 3B v3 Pillar O3B-P6:
//   - Design B Grouped Lazy POT KV Sets (Set 20: KV slabs 0..2, Set 21: KV slabs 3..4, Set 22: Idx;
//     24/32 for 1..3 slabs, 25/32 for 4..5 slabs; Set 12 DSpark co-residency <= 23 GiB; Slot 31 protected!)
//   - 3-Line Set 13 Fix (transition_to_full_ram_locked covers Sets 13..19!)
//   - Safe Teardown ([rs endResidency]; [rs removeAllAllocations]; [rs commit]; + timeout-quarantine in close())
//   - 0.031 ms C++ 1.0 s [rs requestResidency] mlx#5138 Heartbeat under Strict 6-Level Lock Hierarchy
//     (lifecycle_mu -> [forward_mu] -> transition_mu -> set_mu[0..31] asc -> external_sets_mu -> [runtime_mu])
//     with try_to_lock(set_mu[i]), NO dirty-skip, & DISPATCH_SOURCE_TYPE_MEMORYPRESSURE critical skip gate!

#import "residency_arena.h"
#include "residency_lock_core.h"
#include "../include/v41_turbo_kv_codec.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unordered_set>

namespace v41 {

namespace {

uint64_t steady_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

uint64_t query_device_working_set_bytes(id<MTLDevice> dev) {
    constexpr uint64_t kFallback480GiB = (480ULL << 30);
    id<MTLDevice> d = dev ? dev : MTLCreateSystemDefaultDevice();
    if (d != nil) {
        const uint64_t live = static_cast<uint64_t>(d.recommendedMaxWorkingSetSize);
        if (live > 0ULL) return live;
    }
    return kFallback480GiB;
}

void teardown_residency_set_full(id<MTLResidencySet> rs) {
    if (rs == nil) return;
    [rs endResidency];
    [rs removeAllAllocations];
    [rs commit];
}

// Process-lifetime quarantine when GPU drain times out in close() — prevents mid-flight
// munmap / IOGPUMetal4CommandQueue.mm:360 crashes.
// D-0060#3: Immortal heap-allocated statics so __cxa_atexit NEVER destroys quarantined GPU objects!
std::mutex& arena_quarantine_mu() {
    static auto* m = new std::mutex();
    return *m;
}
std::vector<id>& arena_quarantine_objs() {
    static auto* objs = new std::vector<id>();
    return *objs;
}
void quarantine_obj(id obj) {
    if (obj == nil) return;
    std::lock_guard<std::mutex> lk(arena_quarantine_mu());
    arena_quarantine_objs().push_back(obj);
}

enum class ArenaLifecycleState : uint32_t {
    kRunning = 0u,
    kDraining = 1u,
    kClosed = 2u,
    kQuarantined = 3u,
};

} // namespace

struct SlabSlot {
    id<MTLResidencySet> residency_set = nil;
    std::vector<id<MTLBuffer>> buffers;
    id<MTLHeap> extra_heap = nil;
    ResidencySlabEntry entry{};
    int32_t paired_slab_index = -1; // >=0 for immutable paired KV+Idx slabs (0..4)
    bool is_hybrid_overflow = false;
    bool allocated = false;
    bool attached = false;
};

struct ParkedEngramEntry {
    id<MTLResidencySet> residency_set = nil;
    std::vector<id<MTLBuffer>> buffers;
    ResidencySlabEntry entry{};
    uint32_t home_slot_id = 0u;
    bool valid = false;
};

struct ExternalSetEntry {
    id<MTLResidencySet> residency_set = nil;
    uint64_t total_bytes = 0;
    bool pending_attach = false;
};

struct ResidencyArena::Impl {
    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> queue4 = nil;
    id<MTL4CommandQueue> mirror_queue4 = nil;
    uint32_t mirror_set_mask = 0u;
    std::vector<id<MTLBuffer>> merged_idx_bufs;
    std::vector<id<MTLBuffer>> merged_state_pool_bufs;

    bool should_mirror_slot(uint32_t slab_id) const noexcept {
        return mirror_queue4 != nil && slab_id < kMaxResidencySets &&
               ((mirror_set_mask >> slab_id) & 1u) != 0u;
    }

    // Strict 6-level lock hierarchy (NEVER inverted!):
    //   1. lifecycle_mu
    //   2. (caller forward_mu)
    //   3. transition_mu
    //   4. set_mu[0..31] (always ascending index order; NEVER held across drain_in_flight_gpu!)
    //   5. external_sets_mu
    //   6. (lower-level runtime_mu)
    mutable std::mutex lifecycle_mu;
    mutable std::mutex transition_mu;
    mutable std::array<std::mutex, kMaxResidencySets> set_mu;
    mutable std::mutex external_sets_mu;

    // Leaf lock solely for copying gpu_drain_cb out before invoking it unlocked.
    mutable std::mutex drain_cb_mu;
    GpuDrainCallback gpu_drain_cb;
    Q4CommitLockFn q4_commit_lock_fn;
    PrefillCbWaitCallback prefill_cb_wait_cb;
    std::atomic<uint64_t> last_prefill_cb_sig{0ULL};
    DvShadowDetachCallback dv_shadow_detach_cb;
    DvShadowPostDetachSyncCallback dv_shadow_post_sync_cb;

    // Lock-free byte mirror per slot for slot_total_bytes()
    std::array<std::atomic<uint64_t>, kMaxResidencySets> slot_bytes_atomic{};

    // UP4-P5: Decoupled Set 24b (kUp4ScratchPrefillSetId = 23u) arena handles.
    id<MTLBuffer> set24b_transient_prefill = nil;
    id<MTLBuffer> set24b_resume_arena = nil;
    bool set24b_transient_attached = false;
    bool set24b_resume_attached = false;

    std::atomic<uint32_t> lifecycle_state{static_cast<uint32_t>(ArenaLifecycleState::kRunning)};
    bool quarantined_on_close = false;

    std::array<SlabSlot, kMaxResidencySets> slots{};
    std::array<ParkedEngramEntry, kHybridKvSetCount> parked_engram_rs{};
    std::vector<ExternalSetEntry> external_sets;
    ResidencySlabPlan plan{};

    uint32_t active_sets_on_queue = 0;
    uint32_t peak_active_sets = 0;
    uint32_t min_active_during_transition = kDefaultResidencySets;
    uint64_t live_slab_rewire_bytes = 0ULL;
    uint64_t runtime_commit_count = 0;
    bool detach_preceded_grow = true;
    int test_fail_hybrid_idx = -1;
    int test_fail_full_ram_idx = -1;
    std::atomic<uint64_t> last_gpu_activity_ns{0};

    // Native C++ 1.0 s mlx#5138 Heartbeat + RefreshFenceCore (leaf-locked) + Calm WARN backoff
    std::mutex hb_mu;
    std::condition_variable hb_cv;
    std::thread hb_thread;
    double hb_interval_s = 1.0;
    bool hb_stop_requested = false;
    std::atomic<bool> hb_running{false};
    RefreshFenceCore refresh_fence;
    WarnBackoffPolicy warn_backoff;

    // Separate wire fence for reserve_external_set_slot Phase 2 unlocked attach
    std::mutex wire_mu;
    std::condition_variable wire_cv;
    uint32_t in_flight_wire_count = 0u;

    // UP4-P5: Pinned Set 24a buffers (e.g. StepDispatcher cpu_staging_buf & unified_buf)
    // preserved across kScratchSetId re-registrations.
    mutable std::mutex pinned_scratch_mu;
    std::vector<id<MTLBuffer>> pinned_scratch_buffers;

    dispatch_source_t mem_pressure_src = nil;
    dispatch_semaphore_t mem_pressure_cancel_sem = nil;
    std::shared_ptr<std::atomic<int>> os_memory_pressure_level =
        std::make_shared<std::atomic<int>>(kVmPressureNormal);
    std::shared_ptr<std::atomic<bool>> os_memory_pressure_critical =
        std::make_shared<std::atomic<bool>>(false);
    std::atomic<bool> test_memory_pressure_warn_override{false};
    std::atomic<bool> test_memory_pressure_warn_value{false};
    std::atomic<bool> test_memory_pressure_override{false};
    std::atomic<bool> test_memory_pressure_value{false};

    std::atomic<uint64_t> idle_refresh_count{0};
    std::atomic<uint64_t> heartbeat_refresh_count{0};
    std::atomic<uint64_t> heartbeat_skipped_busy_sets{0};
    std::atomic<uint64_t> heartbeat_skipped_pressure_count{0};
    std::atomic<uint64_t> last_heartbeat_duration_ns{0};

    int current_pressure_level() const noexcept {
        if (test_memory_pressure_override.load(std::memory_order_acquire)) {
            if (test_memory_pressure_value.load(std::memory_order_acquire)) {
                return kVmPressureCritical;
            }
            if (test_memory_pressure_warn_override.load(std::memory_order_acquire) &&
                test_memory_pressure_warn_value.load(std::memory_order_acquire)) {
                return kVmPressureWarn;
            }
            return kVmPressureNormal;
        }
        if (test_memory_pressure_warn_override.load(std::memory_order_acquire)) {
            return test_memory_pressure_warn_value.load(std::memory_order_acquire)
                ? kVmPressureWarn
                : kVmPressureNormal;
        }
        return os_memory_pressure_level
            ? os_memory_pressure_level->load(std::memory_order_acquire)
            : kVmPressureNormal;
    }

    bool is_memory_pressure_critical() const noexcept {
        if (test_memory_pressure_override.load(std::memory_order_acquire)) {
            return test_memory_pressure_value.load(std::memory_order_acquire);
        }
        return os_memory_pressure_critical &&
               os_memory_pressure_critical->load(std::memory_order_acquire);
    }

    bool check_running_locked(std::string& error_out) const {
        if (lifecycle_state.load(std::memory_order_acquire) !=
            static_cast<uint32_t>(ArenaLifecycleState::kRunning)) {
            error_out = "ResidencyArena is not running (draining, closed, or quarantined)";
            return false;
        }
        return true;
    }

    // Execute a queue4 add/removeResidencySet mutation under optional Leaf-5.5 q4_commit_mu.
    void with_q4_commit_lock(const std::function<void()>& body) {
        Q4CommitLockFn lock_fn;
        {
            std::lock_guard<std::mutex> lk(drain_cb_mu);
            lock_fn = q4_commit_lock_fn;
        }
        if (lock_fn) {
            lock_fn(body);
        } else {
            body();
        }
    }

    // Drain in-flight GPU work WITHOUT holding any set_mu[i] or external_sets_mu!
    bool drain_in_flight_gpu_unlocked(std::string& error_out) {
        GpuDrainCallback cb;
        {
            std::lock_guard<std::mutex> lk(drain_cb_mu);
            cb = gpu_drain_cb;
        }
        if (!cb) {
            return true;
        }
        return cb(error_out);
    }

    void setup_memory_pressure_source() {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
        mem_pressure_src = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,
            0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            q);
        if (mem_pressure_src != nil) {
            mem_pressure_cancel_sem = dispatch_semaphore_create(0);
            std::shared_ptr<std::atomic<bool>> flag_sp = os_memory_pressure_critical;
            std::shared_ptr<std::atomic<int>> lvl_sp = os_memory_pressure_level;
            __weak dispatch_source_t weak_src = mem_pressure_src;
            dispatch_semaphore_t cancel_sem = mem_pressure_cancel_sem;
            dispatch_source_set_event_handler(mem_pressure_src, ^{
                dispatch_source_t strong_src = weak_src;
                if (strong_src == nil) return;
                // D-0060#1 (UP7-P11): coalesce-proof read via kern.memorystatus_vm_pressure_level
                int kernel_lvl = 0;
                size_t sz = sizeof(kernel_lvl);
                if (sysctlbyname("kern.memorystatus_vm_pressure_level", &kernel_lvl, &sz, nullptr, 0) == 0 &&
                    kernel_lvl != 0) {
                    lvl_sp->store(kernel_lvl, std::memory_order_release);
                    flag_sp->store(kernel_lvl >= kVmPressureCritical, std::memory_order_release);
                } else {
                    const uintptr_t data = dispatch_source_get_data(strong_src);
                    const bool crit = (data & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0u &&
                                      (data & DISPATCH_MEMORYPRESSURE_NORMAL) == 0u;
                    const int fallback_lvl = crit
                        ? kVmPressureCritical
                        : ((data & DISPATCH_MEMORYPRESSURE_WARN) != 0u ? kVmPressureWarn : kVmPressureNormal);
                    lvl_sp->store(fallback_lvl, std::memory_order_release);
                    flag_sp->store(crit, std::memory_order_release);
                }
            });
            dispatch_source_set_cancel_handler(mem_pressure_src, ^{
                if (cancel_sem != nil) {
                    dispatch_semaphore_signal(cancel_sem);
                }
            });
            dispatch_resume(mem_pressure_src);
        }
    }

    void teardown_memory_pressure_source() {
        if (mem_pressure_src != nil) {
            dispatch_source_t src = mem_pressure_src;
            dispatch_semaphore_t sem = mem_pressure_cancel_sem;
            mem_pressure_src = nil;
            mem_pressure_cancel_sem = nil;
            dispatch_source_cancel(src);
            if (sem != nil) {
                dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC));
            }
        }
    }

    Impl(id<MTLDevice> dev, id<MTL4CommandQueue> q4) : device(dev), queue4(q4) {
        const uint64_t live_ws = query_device_working_set_bytes(dev);
        plan = ResidencyArena::make_canonical_v3_plan(false, false, 1u, live_ws);
        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            slots[i].entry = plan.entries[i];
            slots[i].entry.active_on_queue = 0u;
            slot_bytes_atomic[i].store(0ULL, std::memory_order_release);
        }
        last_gpu_activity_ns.store(steady_now_ns(), std::memory_order_release);
        setup_memory_pressure_source();
    }

    ~Impl() {
        teardown_memory_pressure_source();
    }

    // Caller holds transition_mu (level 3). Returns bitmask of free non-drafter slots
    // (bit i == 1 iff slot i < 31 is unallocated and not attached; ghost Slot 31 is ALWAYS 0!).
    uint32_t compute_free_slot_bitmap_locked() const noexcept {
        uint32_t mask = 0u;
        for (uint32_t i = 0u; i < kDrafterSetId; ++i) {
            if (!slots[i].allocated && !slots[i].attached) {
                mask |= (1u << i);
            }
        }
        return mask;
    }

    uint32_t count_parked_engram_locked() const noexcept {
        uint32_t cnt = 0u;
        for (const auto& pe : parked_engram_rs) {
            if (pe.valid && pe.residency_set != nil) ++cnt;
        }
        return cnt;
    }

    uint32_t count_paired_kv_idx_active_locked() const noexcept {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < kDrafterSetId; ++i) {
            if (slots[i].attached && slots[i].paired_slab_index >= 0) ++cnt;
        }
        return cnt;
    }

    // Wait strictly on last_prefill_cb_sig outside transition_mu, acquire transition_mu,
    // and verify last_prefill_cb_sig did not advance while unlocked (bounded retry closes TOCTOU).
    bool wait_prefill_cb_and_lock_transition(
        std::unique_lock<std::mutex>& tlk_out,
        std::string& error_out) {
        constexpr uint32_t kMaxRetries = 64u;
        for (uint32_t attempt = 0u; attempt < kMaxRetries; ++attempt) {
            const uint64_t observed_sig = last_prefill_cb_sig.load(std::memory_order_acquire);
            if (observed_sig > 0ULL) {
                PrefillCbWaitCallback wait_cb;
                {
                    std::lock_guard<std::mutex> lk(drain_cb_mu);
                    wait_cb = prefill_cb_wait_cb;
                }
                if (wait_cb && !wait_cb(observed_sig, error_out)) {
                    return false;
                }
            }
            tlk_out = std::unique_lock<std::mutex>(transition_mu);
            const uint64_t current_sig = last_prefill_cb_sig.load(std::memory_order_acquire);
            if (current_sig == observed_sig) {
                return true;
            }
            tlk_out.unlock();
        }
        error_out = "UP4-P5 Set 24b: last_prefill_cb_sig advanced across bounded wait retries";
        return false;
    }

    // Caller holds transition_mu (level 3). Acquires external_sets_mu (level 5) internally if requested.
    uint32_t count_role_active_locked(V41SlabRole role) const {
        uint32_t cnt = 0;
        for (const auto& s : slots) {
            if (s.attached && s.entry.role == static_cast<uint32_t>(role)) {
                ++cnt;
            }
        }
        return cnt;
    }

    // Caller holds transition_mu (and NOT external_sets_mu).
    void sync_plan_under_transition() {
        std::lock_guard<std::mutex> elk(external_sets_mu);
        sync_plan_under_transition_and_ext();
    }

    // Caller holds transition_mu AND external_sets_mu.
    void sync_plan_under_transition_and_ext() {
        uint32_t active = 0;
        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            plan.entries[i] = slots[i].entry;
            plan.entries[i].active_on_queue = slots[i].attached ? 1u : 0u;
            slot_bytes_atomic[i].store(
                slots[i].attached ? slots[i].entry.total_bytes : 0ULL,
                std::memory_order_release);
            if (slots[i].attached) {
                ++active;
            }
        }
        active += static_cast<uint32_t>(external_sets.size());
        active_sets_on_queue = active;
        plan.num_sets = active;
        if (active > peak_active_sets) {
            peak_active_sets = active;
        }
    }

    // Caller holds transition_mu (level 3) and does NOT hold set_mu[slab_id] or external_sets_mu.
    bool attach_slot_under_transition(
        uint32_t slab_id,
        std::string& error_out,
        bool already_requested_residency = false) {
        if (slab_id >= kMaxResidencySets) {
            error_out = "slab_id exceeds kMaxResidencySets (32)";
            return false;
        }
        {
            std::lock_guard<std::mutex> slk(set_mu[slab_id]);
            auto& s = slots[slab_id];
            if (!s.allocated || s.residency_set == nil) {
                error_out = "cannot attach unallocated residency slab " + std::to_string(slab_id);
                return false;
            }
            if (s.attached) {
                return true;
            }
            if (active_sets_on_queue >= kMaxResidencySets) {
                error_out =
                    "HARD GUARD: attaching slab " + std::to_string(slab_id) +
                    " would exceed Metal 4.1 32-set MTLResidencySet SIGABRT cap!";
                return false;
            }
            id<MTLResidencySet> add_rs = s.residency_set;
            with_q4_commit_lock([&]() {
                [queue4 addResidencySet:add_rs];
            });
            if (should_mirror_slot(slab_id)) {
                [mirror_queue4 addResidencySet:s.residency_set];
            }
            if (!already_requested_residency) {
                [s.residency_set requestResidency];
            }
            s.attached = true;
        }
        sync_plan_under_transition();
        return true;
    }

    // Caller holds transition_mu (level 3) and does NOT hold set_mu[slab_id]!
    // Drains GPU BEFORE acquiring set_mu[slab_id] (strict 6-level lock hierarchy).
    bool detach_slot_under_transition(uint32_t slab_id, bool release_buffers, std::string* error_out = nullptr) {
        if (slab_id >= kMaxResidencySets) {
            return true;
        }
        bool needs_drain = false;
        {
            std::lock_guard<std::mutex> slk(set_mu[slab_id]);
            needs_drain = slots[slab_id].attached && (slots[slab_id].residency_set != nil);
        }
        if (needs_drain) {
            std::string drain_err;
            if (!drain_in_flight_gpu_unlocked(drain_err)) {
                if (error_out) {
                    *error_out = "ResidencyArena::detach_slot_locked: in-flight GPU drain failed: " + drain_err;
                } else {
                    std::fprintf(stderr, "[ResidencyArena] detach_slot_locked(%u) skipped: %s\n",
                                 slab_id, drain_err.c_str());
                }
                return false;
            }
        }
        {
            std::lock_guard<std::mutex> slk(set_mu[slab_id]);
            auto& s = slots[slab_id];
            if (s.attached && s.residency_set != nil) {
                id<MTLResidencySet> rm_rs = s.residency_set;
                with_q4_commit_lock([&]() {
                    [queue4 removeResidencySet:rm_rs];
                });
                if (should_mirror_slot(slab_id)) {
                    [mirror_queue4 removeResidencySet:s.residency_set];
                }
                if (release_buffers) {
                    teardown_residency_set_full(s.residency_set);
                } else {
                    [s.residency_set endResidency];
                }
                s.attached = false;
            } else if (release_buffers && s.residency_set != nil) {
                teardown_residency_set_full(s.residency_set);
            }
            if (release_buffers) {
                s.residency_set = nil;
                s.buffers.clear();
                s.extra_heap = nil;
                s.allocated = false;
                s.entry.total_bytes = 0;
                s.entry.buf_bytes[0] = 0;
                s.entry.buf_bytes[1] = 0;
                s.entry.num_buffers = 0;
            }
        }
        sync_plan_under_transition();
        return true;
    }

    // Core mlx#5138 per-set heartbeat tick (~0.031 ms across 24..25 sets).
    // Leaf-locked RefreshFenceCore eliminates ARM64 SB race & hb_pause_depth TOCTOU!
    // Acquires ONLY set_mu[i] via try_to_lock (0..31 asc) and external_sets_mu via try_to_lock.
    // NEVER acquires lifecycle_mu or transition_mu! NO dirty-skip (mlx#5138)!
    bool execute_heartbeat_tick_once() {
        if (lifecycle_state.load(std::memory_order_acquire) != static_cast<uint32_t>(ArenaLifecycleState::kRunning)) {
            return false;
        }
        RefreshFenceCore::TickGuard tick_guard(refresh_fence);
        if (!tick_guard) {
            return false;
        }
        if (lifecycle_state.load(std::memory_order_acquire) != static_cast<uint32_t>(ArenaLifecycleState::kRunning)) {
            return false;
        }

        // OS critical memory-pressure skip gate (avoids fighting XNU jetsam; NEVER dirty-skips!)
        if (is_memory_pressure_critical()) {
            heartbeat_skipped_pressure_count.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const uint64_t t0_ns = steady_now_ns();
        uint64_t busy_skipped = 0u;

        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            std::unique_lock<std::mutex> slk(set_mu[i], std::try_to_lock);
            if (!slk.owns_lock()) {
                ++busy_skipped;
                continue;
            }
            const auto& s = slots[i];
            if (s.attached && s.residency_set != nil) {
                [s.residency_set requestResidency];
            }
        }
        {
            std::unique_lock<std::mutex> elk(external_sets_mu, std::try_to_lock);
            if (elk.owns_lock()) {
                for (const auto& e : external_sets) {
                    if (e.residency_set != nil && !e.pending_attach) {
                        [e.residency_set requestResidency];
                    }
                }
            } else {
                ++busy_skipped;
            }
        }

        const uint64_t dt_ns = steady_now_ns() - t0_ns;
        last_heartbeat_duration_ns.store(dt_ns, std::memory_order_release);
        (void)warn_backoff.record_tick(current_pressure_level(), dt_ns);
        if (busy_skipped > 0u) {
            heartbeat_skipped_busy_sets.fetch_add(busy_skipped, std::memory_order_relaxed);
        }
        heartbeat_refresh_count.fetch_add(1u, std::memory_order_relaxed);
        idle_refresh_count.fetch_add(1u, std::memory_order_relaxed);
        last_gpu_activity_ns.store(steady_now_ns(), std::memory_order_release);
        return true;
    }

    void stop_heartbeat_locked() {
        // Caller holds lifecycle_mu (level 1).
        {
            std::lock_guard<std::mutex> hlk(hb_mu);
            hb_stop_requested = true;
        }
        hb_cv.notify_all();
        if (hb_thread.joinable()) {
            hb_thread.join();
        }
        hb_running.store(false, std::memory_order_release);
    }

    bool register_slab_buffers_under_transition(
        uint32_t slab_id,
        V41SlabRole role,
        V41StorageModeFlags storage_mode,
        uint32_t layer_lo,
        uint32_t layer_hi,
        const std::vector<id<MTLBuffer>>& buffers,
        bool attach_immediately,
        std::string& error_out);

    bool transition_to_hybrid_ssd_locked(
        const std::vector<uint64_t>& extra_kv_slab_bytes,
        std::string& error_out);

    bool transition_to_full_ram_locked(std::string& error_out);
};

ResidencyArena::ResidencyArena(id<MTLDevice> device, id<MTL4CommandQueue> queue4)
    : impl_(std::make_unique<Impl>(device, queue4)) {}

ResidencyArena::~ResidencyArena() {
    close();
}

void ResidencyArena::set_gpu_drain_callback(GpuDrainCallback cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->drain_cb_mu);
    impl_->gpu_drain_cb = std::move(cb);
}

void ResidencyArena::set_mirror_queue(id<MTL4CommandQueue> mirror_q, uint32_t set_mask) {
    if (!impl_) return;
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    std::string run_err;
    if (!impl_->check_running_locked(run_err)) return;
    if (impl_->mirror_queue4 != nil && impl_->mirror_queue4 != mirror_q) {
        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            if (((impl_->mirror_set_mask >> i) & 1u) != 0u) {
                std::lock_guard<std::mutex> slk(impl_->set_mu[i]);
                if (impl_->slots[i].attached && impl_->slots[i].residency_set != nil) {
                    [impl_->mirror_queue4 removeResidencySet:impl_->slots[i].residency_set];
                }
            }
        }
    }
    impl_->mirror_queue4 = mirror_q;
    impl_->mirror_set_mask = (mirror_q != nil) ? set_mask : 0u;
    if (mirror_q != nil) {
        for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
            if (((set_mask >> i) & 1u) != 0u) {
                std::lock_guard<std::mutex> slk(impl_->set_mu[i]);
                if (impl_->slots[i].attached && impl_->slots[i].residency_set != nil) {
                    [mirror_q addResidencySet:impl_->slots[i].residency_set];
                }
            }
        }
    }
}

void ResidencyArena::quarantine_mirror_queue() {
    if (!impl_) return;
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    quarantine_obj(impl_->mirror_queue4);
    impl_->mirror_queue4 = nil;
    impl_->mirror_set_mask = 0u;
}

std::mutex& ResidencyArena::set_mutex(uint32_t slab_id) {
    return impl_->set_mu[slab_id < kMaxResidencySets ? slab_id : kDenseSetId];
}

void ResidencyArena::set_dv_shadow_detach_callback(DvShadowDetachCallback cb, DvShadowPostDetachSyncCallback sync_cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->drain_cb_mu);
    impl_->dv_shadow_detach_cb = std::move(cb);
    impl_->dv_shadow_post_sync_cb = std::move(sync_cb);
}

bool ResidencyArena::remove_buffers_from_set(
    uint32_t slab_id,
    const std::vector<id<MTLBuffer>>& to_remove,
    uint64_t* out_removed_bytes,
    uint64_t* out_new_total_bytes,
    std::string& error_out)
{
    if (out_removed_bytes) *out_removed_bytes = 0ULL;
    if (out_new_total_bytes) *out_new_total_bytes = 0ULL;
    if (!impl_ || slab_id >= kMaxResidencySets) {
        error_out = "remove_buffers_from_set: invalid slab_id";
        return false;
    }
    if (to_remove.empty()) {
        std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
        if (out_new_total_bytes) *out_new_total_bytes = impl_->slots[slab_id].entry.total_bytes;
        return true;
    }
    uint64_t removed_bytes = 0ULL;
    uint64_t new_total = 0ULL;
    const bool ok = mutate_set_under_lock(
        slab_id,
        /*drain_gpu_before_lock=*/true,
        /*count_commit=*/false,
        [&](id<MTLResidencySet> rs, std::vector<id<MTLBuffer>>& bufs, uint64_t& total_bytes, std::string&) -> bool {
            std::unordered_set<const void*> drop_set;
            drop_set.reserve(to_remove.size());
            for (id<MTLBuffer> b : to_remove) {
                if (b != nil) drop_set.insert((__bridge const void*)b);
            }
            bool any_removed = false;
            for (auto it = bufs.begin(); it != bufs.end(); ) {
                id<MTLBuffer> b = *it;
                if (b != nil && drop_set.count((__bridge const void*)b) != 0u) {
                    if (rs != nil) [rs removeAllocation:b];
                    removed_bytes += static_cast<uint64_t>(b.length);
                    any_removed = true;
                    it = bufs.erase(it);
                } else {
                    ++it;
                }
            }
            if (any_removed && rs != nil) {
                [rs commit];
                [rs requestResidency];
            }
            uint64_t sum = 0ULL;
            for (id<MTLBuffer> b : bufs) {
                if (b != nil) sum += static_cast<uint64_t>(b.length);
            }
            if (impl_->slots[slab_id].extra_heap != nil) {
                sum += static_cast<uint64_t>(impl_->slots[slab_id].extra_heap.size);
            }
            total_bytes = sum;
            new_total = sum;
            return true;
        },
        error_out);
    if (!ok) return false;
    if (out_removed_bytes) *out_removed_bytes = removed_bytes;
    if (out_new_total_bytes) *out_new_total_bytes = new_total;
    return true;
}

uint64_t ResidencyArena::recommended_max_working_set_bytes() const noexcept {
    return query_device_working_set_bytes(impl_ ? impl_->device : nil);
}

ResidencySlabPlan ResidencyArena::make_canonical_v3_plan(
    bool high_kv_b2_mode,
    bool disk_stream_engram,
    uint32_t active_kv_slabs,
    uint64_t max_working_set_bytes,
    uint8_t kv_codec_mode,
    uint64_t kv_slab_bytes) {
    ResidencySlabPlan p{};
    std::memset(&p, 0, sizeof(p));

    constexpr uint64_t kGiB = (1ULL << 30);
    const uint64_t live_ws = (max_working_set_bytes > 0ULL)
        ? max_working_set_bytes
        : query_device_working_set_bytes(nil);

    // Match register_design_b_kv_slabs and Lean tb2_set20_set21_byte_packing_safe exactly:
    // derive slab bytes from active kv_codec_mode (or live kv_slab_bytes override), never slab count.
    const uint32_t max_slabs = (kv_codec_mode == kKvCodecNativeFp4 &&
                                kv_slab_bytes > 0ULL &&
                                kv_slab_bytes < (4ULL << 30))
        ? kMaxKvSlabsTurbo
        : v41_max_kv_slabs_for_codec(kv_codec_mode);
    const uint32_t clamped_kv_slabs = std::max<uint32_t>(1u, std::min<uint32_t>(active_kv_slabs, max_slabs));
    const uint64_t est_kv_slab_bytes = (kv_slab_bytes > 0ULL)
        ? kv_slab_bytes
        : (uint64_t(1u << kDefaultKvSlabShift) * uint64_t(v41_kv_page_bytes_for_codec(kv_codec_mode)));
    const uint32_t s0_cnt_plan = v41_kv_group0_slab_count(clamped_kv_slabs, est_kv_slab_bytes);
    const bool use_kv_set1 = (clamped_kv_slabs > s0_cnt_plan);

    // NP-10 24/32 active-set map (8 spare sets):
    //   12 MoE + Set 12 (Dense+DSpark) + 7 Engram + Set 20 (3x4.5G) + Set 21 (2x4.5G)
    //   + Set 22' (Idx+State32) + Set 24 (Scratch separate); Set 23 inactive/free!
    //   (23/32 active for 1..3 KV slabs when Set 21 detached; 24/32 for disk_stream_engram!)
    p.num_sets = use_kv_set1 ? kV3ResidencyActiveSets : (kV3ResidencyActiveSets - 1u);

    // mode_flags: bits[1:0]=V41EngramMode, bit2=drafter_in_set12, bit3=hybrid_b2_36l
    p.mode_flags = (disk_stream_engram ? uint32_t(kEngramHybridSsd) : uint32_t(kEngramEcf4BitPackRam))
                 | (1u << 2u)
                 | (high_kv_b2_mode ? (1u << 3u) : 0u);
    p.max_set_bytes_limit = kMaxSetBytes;
    p.max_blit_chunk_limit = kMaxBlitChunkBytes;
    p.unmap_before_grow_state = disk_stream_engram ? 2u : 0u;
    p.max_working_set_bytes = live_ws;

    // Dynamic thresholds anchored to live recommendedMaxWorkingSetSize (486.40 GiB / 480.0 GiB fallback).
    // Hybrid-SSD eviction/revert triggers MUST always reflect RAM ECF4 headroom so transitioning
    // between RAM ECF4 and Hybrid SSD uses the real RAM OOM margin (~42.1 GiB C4 / ~46.1 GiB B2)!
    const uint64_t ram_wired_excl_kv_bytes = high_kv_b2_mode
        ? static_cast<uint64_t>(428.33 * static_cast<double>(kGiB))
        : static_cast<uint64_t>(432.28 * static_cast<double>(kGiB));
    if (disk_stream_engram) {
        p.total_wired_excl_kv_bytes = high_kv_b2_mode
                                          ? static_cast<uint64_t>(278.32 * static_cast<double>(kGiB))
                                          : static_cast<uint64_t>(282.27 * static_cast<double>(kGiB));
    } else {
        p.total_wired_excl_kv_bytes = ram_wired_excl_kv_bytes;
    }
    p.free_kv_headroom_bytes = (live_ws > p.total_wired_excl_kv_bytes)
        ? (live_ws - p.total_wired_excl_kv_bytes)
        : 0ULL;
    const uint64_t ram_free_kv_headroom_bytes = (live_ws > ram_wired_excl_kv_bytes)
        ? (live_ws - ram_wired_excl_kv_bytes)
        : 0ULL;
    // Trigger Hybrid SSD if KV grows within 12 GiB of live working set in RAM ECF4 mode
    const uint64_t reserve_guard = 12ULL * kGiB;
    p.dynamic_hybrid_trigger_bytes = (ram_free_kv_headroom_bytes > reserve_guard)
        ? (ram_free_kv_headroom_bytes - reserve_guard)
        : (uint64_t(kHybridEngramKvTriggerGiB) * kGiB);
    p.dynamic_hybrid_revert_bytes = (p.dynamic_hybrid_trigger_bytes > 6ULL * kGiB)
        ? (p.dynamic_hybrid_trigger_bytes - 6ULL * kGiB)
        : (uint64_t(kHybridEngramKvRevertGiB) * kGiB);
    p.dynamic_m8192_throttle_bytes = (p.dynamic_hybrid_trigger_bytes > 2ULL * kGiB)
        ? (p.dynamic_hybrid_trigger_bytes - 2ULL * kGiB)
        : (uint64_t(kAdaptiveM8192KvThrottleGiB) * kGiB);

    const uint64_t moe_set_bytes = high_kv_b2_mode
                                       ? static_cast<uint64_t>(21.423 * static_cast<double>(kGiB))
                                       : static_cast<uint64_t>(21.753 * static_cast<double>(kGiB));
    for (uint32_t i = 0; i < kMoeSetCount; ++i) {
        auto& e = p.entries[kMoeSetStart + i];
        e.slab_id = kMoeSetStart + i;
        e.role = kSlabRoleMoeC4;
        e.num_buffers = 2u;
        e.buf_bytes[0] = moe_set_bytes / 2u;
        e.buf_bytes[1] = moe_set_bytes - e.buf_bytes[0];
        e.total_bytes = moe_set_bytes;
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageSharedUntracked;
        e.layer_lo = (i * kNumLayers) / kMoeSetCount;
        e.layer_hi = ((i + 1u) * kNumLayers) / kMoeSetCount;
        e.active_on_queue = 1u;
    }

    // Set 12: Dense + SplitZip-12b + 1214-native DSpark MTP co-residency (15.98 / 16.31 / 16.365 GiB live; 16.11 GiB nominal <= 23.0 GiB!)
    {
        auto& e = p.entries[kDenseSetId];
        e.slab_id = kDenseSetId;
        e.role = kSlabRoleDenseHeadEmb;
        e.num_buffers = 2u;
        e.total_bytes = static_cast<uint64_t>(16.11 * static_cast<double>(kGiB));
        e.buf_bytes[0] = static_cast<uint64_t>(8.70 * static_cast<double>(kGiB));
        e.buf_bytes[1] = e.total_bytes - e.buf_bytes[0];
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageSharedUntracked;
        e.layer_lo = 0u;
        e.layer_hi = kNumLayers;
        e.active_on_queue = 1u;
    }

    const uint64_t engram_set_bytes = static_cast<uint64_t>(22.601 * static_cast<double>(kGiB));
    for (uint32_t i = 0; i < kEngramSetCount; ++i) {
        auto& e = p.entries[kEngramSetStart + i];
        e.slab_id = kEngramSetStart + i;
        e.role = kSlabRoleEngramEcf4;
        const bool is_pinned = (kEngramSetStart + i == kEngramPinnedSetId);
        e.num_buffers = (disk_stream_engram && !is_pinned) ? 0u : 2u;
        e.total_bytes = (disk_stream_engram && is_pinned)
                            ? static_cast<uint64_t>(8.20 * static_cast<double>(kGiB))
                            : ((disk_stream_engram && !is_pinned) ? 0ULL : engram_set_bytes);
        e.buf_bytes[0] = e.total_bytes / 2u;
        e.buf_bytes[1] = e.total_bytes - e.buf_bytes[0];
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageMapAnonNoCopy;
        e.layer_lo = (i < 4u) ? 1u : 14u;
        e.layer_hi = e.layer_lo;
        e.active_on_queue = (disk_stream_engram && !is_pinned) ? 0u : 1u;
    }

    // Design B Grouped KV Sets: Track A (<= 5 slabs @ 4.5 GiB) -> Set 20: 0..2, Set 21: 3..4;
    // TB-2 SoA-128 (up to 11 slabs) -> dynamically byte-packed <= 23 GiB each (TQ3: 7+4, TQ2: 11+0)!
    {
        auto& e0 = p.entries[kLazyKvSet0Id];
        const uint32_t s0_cnt = s0_cnt_plan;
        e0.slab_id = kLazyKvSet0Id;
        e0.role = kSlabRoleKvPool;
        e0.num_buffers = s0_cnt;
        e0.total_bytes = uint64_t(s0_cnt) * est_kv_slab_bytes;
        e0.buf_bytes[0] = est_kv_slab_bytes;
        e0.buf_bytes[1] = (s0_cnt > 1u) ? est_kv_slab_bytes : 0ULL;
        e0.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e0.storage_mode = kStorageSharedUntracked;
        e0.layer_lo = 0u;
        e0.layer_hi = kNumLayers;
        e0.active_on_queue = 1u;

        auto& e1 = p.entries[kLazyKvSet1Id];
        const uint32_t s1_cnt = (clamped_kv_slabs > s0_cnt) ? (clamped_kv_slabs - s0_cnt) : 0u;
        e1.slab_id = kLazyKvSet1Id;
        e1.role = kSlabRoleKvPool;
        e1.num_buffers = s1_cnt;
        e1.total_bytes = uint64_t(s1_cnt) * est_kv_slab_bytes;
        e1.buf_bytes[0] = (s1_cnt >= 1u) ? est_kv_slab_bytes : 0ULL;
        e1.buf_bytes[1] = (s1_cnt >= 2u) ? est_kv_slab_bytes : 0ULL;
        e1.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e1.storage_mode = kStorageSharedUntracked;
        e1.layer_lo = 0u;
        e1.layer_hi = kNumLayers;
        e1.active_on_queue = (s1_cnt > 0u) ? 1u : 0u;
    }

    // Set 22': Idx slabs + State32 merged (5.3125 GiB + 0.091 GiB = 5.4035 GiB <= 23 GiB)
    {
        constexpr uint64_t kIdxPerSlabBytes = static_cast<uint64_t>(1.0625 * double(1ULL << 30));
        constexpr uint64_t kState32Bytes = static_cast<uint64_t>(0.091 * double(1ULL << 30));
        auto& e = p.entries[kIdxStateMergedSetId];
        e.slab_id = kIdxStateMergedSetId;
        e.role = kSlabRoleIdxPool;
        e.num_buffers = std::max<uint32_t>(1u, (clamped_kv_slabs + 1u) / 2u) + 1u;
        e.buf_bytes[0] = uint64_t(clamped_kv_slabs) * kIdxPerSlabBytes;
        e.buf_bytes[1] = kState32Bytes;
        e.total_bytes = e.buf_bytes[0] + e.buf_bytes[1];
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageSharedUntracked;
        e.layer_lo = 0u;
        e.layer_hi = kNumLayers;
        e.active_on_queue = 1u;
    }

    // Set 23: Free/inactive slot in NP-10 24/32 active-set map (merged into Set 22'!)
    {
        auto& e = p.entries[kStatePoolSetId];
        e.slab_id = kStatePoolSetId;
        e.role = kSlabRoleStatePool;
        e.num_buffers = 0u;
        e.total_bytes = 0ULL;
        e.buf_bytes[0] = 0ULL;
        e.buf_bytes[1] = 0ULL;
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageSharedUntracked;
        e.layer_lo = 0u;
        e.layer_hi = kNumLayers;
        e.active_on_queue = 0u;
    }

    // Set 24: Graph-colored scratch (1.305 GiB @ 4K)
    {
        auto& e = p.entries[kScratchSetId];
        e.slab_id = kScratchSetId;
        e.role = kSlabRoleRuntimeScratch;
        e.num_buffers = 1u;
        e.total_bytes = static_cast<uint64_t>(1.305 * static_cast<double>(kGiB));
        e.buf_bytes[0] = e.total_bytes;
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageSharedUntracked;
        e.layer_lo = 0u;
        e.layer_hi = kNumLayers;
        e.active_on_queue = 1u;
    }

    // Sets 25..30: Hybrid SSD KV overflow (ZERO collision with Design B Sets 20..22!)
    for (uint32_t i = 0; i < kHybridKvSetCount; ++i) {
        auto& e = p.entries[kHybridKvSetStart + i];
        e.slab_id = kHybridKvSetStart + i;
        e.role = kSlabRoleKvPool;
        e.num_buffers = disk_stream_engram ? 1u : 0u;
        e.total_bytes = disk_stream_engram ? (16ULL * kGiB) : 0ULL;
        e.buf_bytes[0] = e.total_bytes;
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageSharedUntracked;
        e.layer_lo = 0u;
        e.layer_hi = kNumLayers;
        e.active_on_queue = disk_stream_engram ? 1u : 0u;
    }

    // Slot 31: Optional isolated hot-swap drafter set (0 when co-resident in Set 12)
    {
        auto& e = p.entries[kDrafterSetId];
        e.slab_id = kDrafterSetId;
        e.role = kSlabRoleDrafter;
        e.num_buffers = 0u;
        e.total_bytes = 0ULL;
        e.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        e.storage_mode = kStorageSharedUntracked;
        e.active_on_queue = 0u;
    }

    return p;
}

bool ResidencyArena::reserve_external_set_slot(
    id<MTLResidencySet> rs,
    uint64_t total_bytes,
    bool count_commit,
    std::string& error_out) {
    if (rs == nil) {
        error_out = "reserve_external_set_slot: null MTLResidencySet";
        return false;
    }
    if (total_bytes > kMaxSetBytes) {
        error_out = "HARD GUARD (#4211): external residency set exceeds kMaxSetBytes (23 GiB)";
        return false;
    }
    // Phase 1 (locked, strict order: transition_mu (3) -> external_sets_mu (5) -> refresh_mu):
    // Reject duplicates, reserve slot index and commit counter, and enter the refresh/wire fence
    // so concurrent close() waits for in-flight external set wiring before tearing down.
    id<MTL4CommandQueue> q4 = nil;
    {
        std::lock_guard<std::mutex> tlk(impl_->transition_mu);
        if (!impl_->check_running_locked(error_out)) {
            return false;
        }
        std::lock_guard<std::mutex> elk(impl_->external_sets_mu);
        for (const auto& e : impl_->external_sets) {
            if (e.residency_set == rs) {
                error_out = "reserve_external_set_slot: duplicate MTLResidencySet already registered";
                return false;
            }
        }
        if (impl_->active_sets_on_queue >= kMaxResidencySets) {
            error_out =
                "HARD GUARD (DEV-06): attaching external MTLResidencySet would exceed Metal 4.1 32-set "
                "SIGABRT cap (currently " +
                std::to_string(impl_->active_sets_on_queue) + "/32 active sets on q4)!";
            return false;
        }
        {
            std::lock_guard<std::mutex> wlk(impl_->wire_mu);
            if (impl_->lifecycle_state.load(std::memory_order_acquire) !=
                static_cast<uint32_t>(ArenaLifecycleState::kRunning)) {
                error_out = "reserve_external_set_slot: ResidencyArena is not running";
                return false;
            }
            impl_->in_flight_wire_count += 1u;
        }
        if (count_commit) {
            impl_->runtime_commit_count += 1u;
        }
        q4 = impl_->queue4;
        impl_->external_sets.push_back({rs, total_bytes, /*pending_attach=*/true});
        impl_->sync_plan_under_transition_and_ext();
    }

    struct WireFenceGuard {
        ResidencyArena::Impl* self;
        ~WireFenceGuard() {
            std::lock_guard<std::mutex> wlk(self->wire_mu);
            if (self->in_flight_wire_count > 0u) {
                self->in_flight_wire_count -= 1u;
            }
            if (self->in_flight_wire_count == 0u) {
                self->wire_cv.notify_all();
            }
        }
    } wire_fence{impl_.get()};

    // Phase 2 (UNLOCKED): addResidencySet: BEFORE requestResidency (RT2-D4-11 reorder!).
    bool wire_ok = true;
    @try {
        if (q4 != nil) {
            impl_->with_q4_commit_lock([&]() {
                [q4 addResidencySet:rs];
            });
        }
        [rs requestResidency];
    } @catch (NSException* exc) {
        wire_ok = false;
        error_out = std::string("reserve_external_set_slot wire failed: ") +
                    (exc.reason ? exc.reason.UTF8String : "NSException");
    }

    // Phase 3 (locked): finalize reservation or roll back on error / concurrent close.
    bool still_valid = false;
    {
        std::lock_guard<std::mutex> tlk(impl_->transition_mu);
        std::string run_err;
        const bool running = wire_ok && impl_->check_running_locked(run_err);
        std::lock_guard<std::mutex> elk(impl_->external_sets_mu);
        auto it = std::find_if(
            impl_->external_sets.begin(), impl_->external_sets.end(),
            [rs](const ExternalSetEntry& e) { return e.residency_set == rs; });
        if (running && it != impl_->external_sets.end()) {
            it->pending_attach = false;
            still_valid = true;
        } else {
            if (it != impl_->external_sets.end()) {
                impl_->external_sets.erase(it);
                if (count_commit && impl_->runtime_commit_count > 0u) {
                    impl_->runtime_commit_count -= 1u;
                }
                impl_->sync_plan_under_transition_and_ext();
            }
            if (wire_ok) {
                error_out = running
                    ? "reserve_external_set_slot: slot removed concurrently during Phase 2 attach"
                    : run_err;
            }
        }
    }
    if (!still_valid) {
        if (q4 != nil) {
            impl_->with_q4_commit_lock([&]() {
                [q4 removeResidencySet:rs];
            });
        }
        teardown_residency_set_full(rs);
        return false;
    }
    return true;
}

bool ResidencyArena::release_external_set_slot(id<MTLResidencySet> rs, uint64_t total_bytes) {
    (void)total_bytes;
    if (rs == nil || !impl_) {
        return false;
    }
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    bool present = false;
    {
        std::lock_guard<std::mutex> elk(impl_->external_sets_mu);
        for (const auto& e : impl_->external_sets) {
            if (e.residency_set == rs) {
                present = true;
                break;
            }
        }
    }
    if (!present) {
        return false;
    }
    // Drain GPU WITHOUT holding external_sets_mu or set_mu!
    std::string drain_err;
    if (!impl_->drain_in_flight_gpu_unlocked(drain_err)) {
        std::fprintf(stderr,
                     "[ResidencyArena] release_external_set_slot aborted (GPU still in flight): %s\n",
                     drain_err.c_str());
        return false;
    }
    std::lock_guard<std::mutex> elk(impl_->external_sets_mu);
    auto it = std::find_if(
        impl_->external_sets.begin(), impl_->external_sets.end(),
        [rs](const ExternalSetEntry& e) { return e.residency_set == rs; });
    if (it != impl_->external_sets.end()) {
        if (impl_->queue4 != nil) {
            impl_->with_q4_commit_lock([&]() {
                [impl_->queue4 removeResidencySet:rs];
            });
        }
        teardown_residency_set_full(rs);
        impl_->external_sets.erase(it);
        impl_->sync_plan_under_transition_and_ext();
        return true;
    }
    return false;
}

bool ResidencyArena::release_slab(uint32_t slab_id) {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        return false;
    }
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    std::string err;
    if (!impl_->check_running_locked(err)) {
        return false;
    }
    const bool ok = impl_->detach_slot_under_transition(slab_id, /*release_buffers=*/true, &err);
    impl_->sync_plan_under_transition();
    return ok;
}

bool ResidencyArena::Impl::register_slab_buffers_under_transition(
    uint32_t slab_id,
    V41SlabRole role,
    V41StorageModeFlags storage_mode,
    uint32_t layer_lo,
    uint32_t layer_hi,
    const std::vector<id<MTLBuffer>>& buffers,
    bool attach_immediately,
    std::string& error_out) {
    if (!check_running_locked(error_out)) {
        return false;
    }
    if (slab_id >= kMaxResidencySets) {
        error_out = "slab_id " + std::to_string(slab_id) + " >= kMaxResidencySets (32)";
        return false;
    }
    if (buffers.empty()) {
        error_out = "each residency slab must contain at least 1 buffer";
        return false;
    }

    std::vector<id<MTLBuffer>> merged_buffers;
    const std::vector<id<MTLBuffer>>* effective_buffers = &buffers;
    if (slab_id == kScratchSetId) {
        std::lock_guard<std::mutex> plk(pinned_scratch_mu);
        if (!pinned_scratch_buffers.empty()) {
            merged_buffers = buffers;
            for (id<MTLBuffer> pb : pinned_scratch_buffers) {
                if (pb == nil) continue;
                bool found = false;
                for (id<MTLBuffer> eb : merged_buffers) {
                    if (eb == pb) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    merged_buffers.push_back(pb);
                }
            }
            effective_buffers = &merged_buffers;
        }
    }

    uint64_t total_bytes = 0;
    for (id<MTLBuffer> b : *effective_buffers) {
        if (b == nil) {
            error_out = "null MTLBuffer passed to register_slab_buffers";
            return false;
        }
        total_bytes += static_cast<uint64_t>(b.length);
    }
    if (total_bytes > kMaxSetBytes) {
        error_out =
            "HARD GUARD (#4211): residency set " + std::to_string(slab_id) + " size " +
            std::to_string(total_bytes) + " exceeds kMaxSetBytes (23 GiB < 24 GiB limit)!";
        return false;
    }

    const bool had_old = slots[slab_id].attached || slots[slab_id].allocated;
    const bool was_attached = slots[slab_id].attached;
    const uint32_t projected_active =
        active_sets_on_queue + ((attach_immediately && !was_attached) ? 1u : 0u);
    if (projected_active > kMaxResidencySets) {
        error_out =
            "HARD GUARD: cannot attach slab " + std::to_string(slab_id) +
            " — already at 32/32 MTLResidencySets on q4 (SIGABRT prevention)!";
        return false;
    }

    // Transactional order (BUG-11 + RT2-D4-03): build, commit, AND pre-request residency on
    // the NEW MTLResidencySet BEFORE detaching/tearing down the old slot!
    NSError* err = nil;
    MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
    desc.label = [NSString stringWithFormat:@"v41_slab_%u_role_%u", slab_id, static_cast<uint32_t>(role)];
    desc.initialCapacity = static_cast<NSUInteger>(effective_buffers->size());
    id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:desc error:&err];
    if (rs == nil) {
        error_out = err ? err.localizedDescription.UTF8String : "newResidencySetWithDescriptor failed";
        return false;
    }
    for (id<MTLBuffer> b : *effective_buffers) {
        [rs addAllocation:b];
    }
    [rs commit];
    const bool pre_requested = attach_immediately && had_old;
    if (pre_requested) {
        // Pre-wire new set BEFORE detaching old set so shared buffers stay resident across swap!
        [rs requestResidency];
    }

    if (had_old) {
        if (!detach_slot_under_transition(slab_id, true, &error_out)) {
            if (pre_requested) {
                teardown_residency_set_full(rs);
            }
            return false;
        }
    }
    runtime_commit_count += 1u;

    {
        std::lock_guard<std::mutex> slk(set_mu[slab_id]);
        auto& s = slots[slab_id];
        s.residency_set = rs;
        s.buffers = *effective_buffers;
        s.allocated = true;
        s.attached = false;
        s.entry.slab_id = slab_id;
        s.entry.role = static_cast<uint32_t>(role);
        s.entry.num_buffers = static_cast<uint32_t>(effective_buffers->size());
        s.entry.total_bytes = total_bytes;
        s.entry.buf_bytes[0] = static_cast<uint64_t>((*effective_buffers)[0].length);
        s.entry.buf_bytes[1] =
            (effective_buffers->size() > 1u) ? static_cast<uint64_t>((*effective_buffers)[1].length) : 0ULL;
        s.entry.max_blit_chunk_bytes = kMaxBlitChunkBytes;
        s.entry.storage_mode = static_cast<uint32_t>(storage_mode);
        s.entry.layer_lo = layer_lo;
        s.entry.layer_hi = layer_hi;
        s.entry.active_on_queue = 0u;
    }

    if (attach_immediately) {
        if (!attach_slot_under_transition(slab_id, error_out, /*already_requested_residency=*/pre_requested)) {
            (void)detach_slot_under_transition(slab_id, true);
            return false;
        }
    } else {
        sync_plan_under_transition();
    }
    return true;
}

bool ResidencyArena::register_slab_buffers(
    uint32_t slab_id,
    V41SlabRole role,
    V41StorageModeFlags storage_mode,
    uint32_t layer_lo,
    uint32_t layer_hi,
    const std::vector<id<MTLBuffer>>& buffers,
    bool attach_immediately,
    std::string& error_out) {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    return impl_->register_slab_buffers_under_transition(
        slab_id, role, storage_mode, layer_lo, layer_hi, buffers, attach_immediately, error_out);
}

bool ResidencyArena::attach_heap_to_slab(
    uint32_t slab_id,
    id<MTLHeap> heap,
    std::string& error_out) {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        error_out = "attach_heap_to_slab: invalid arena or slab_id";
        return false;
    }
    if (heap == nil) {
        return true;
    }
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }
    std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
    auto& s = impl_->slots[slab_id];
    if (s.residency_set == nil) {
        error_out = "attach_heap_to_slab: slab residency set not initialized";
        return false;
    }
    const uint64_t heap_bytes = static_cast<uint64_t>(heap.size);
    if (s.entry.total_bytes + heap_bytes > kMaxSetBytes) {
        error_out = "HARD GUARD (#4211): heap consolidation exceeds kMaxSetBytes (23 GiB)";
        return false;
    }
    if (s.extra_heap != nil) {
        [s.residency_set removeAllocation:s.extra_heap];
        if (s.entry.total_bytes >= static_cast<uint64_t>(s.extra_heap.size)) {
            s.entry.total_bytes -= static_cast<uint64_t>(s.extra_heap.size);
        }
    }
    s.extra_heap = heap;
    s.entry.total_bytes += heap_bytes;
    [s.residency_set addAllocation:heap];
    [s.residency_set commit];
    [s.residency_set requestResidency];
    impl_->runtime_commit_count += 1u;
    impl_->sync_plan_under_transition();
    return true;
}

bool ResidencyArena::register_design_b_kv_slabs(
    const std::vector<id<MTLBuffer>>& kv_slabs,
    const std::vector<id<MTLBuffer>>& idx_slabs,
    std::string& error_out) {
    std::vector<id<MTLBuffer>> existing_sp;
    {
        std::lock_guard<std::mutex> tlk(impl_->transition_mu);
        existing_sp = impl_->merged_state_pool_bufs;
    }
    return register_design_b_kv_slabs(kv_slabs, idx_slabs, existing_sp, error_out);
}

bool ResidencyArena::register_state_pool_in_set22(
    const std::vector<id<MTLBuffer>>& state_pool_bufs,
    std::string& error_out) {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }
    std::vector<id<MTLBuffer>> combined = impl_->merged_idx_bufs;
    for (id<MTLBuffer> b : state_pool_bufs) {
        if (b == nil) {
            error_out = "register_state_pool_in_set22: null MTLBuffer";
            return false;
        }
        combined.push_back(b);
    }
    if (combined.empty()) {
        error_out = "register_state_pool_in_set22: empty buffer list";
        return false;
    }
    if (!impl_->register_slab_buffers_under_transition(
            kIdxStateMergedSetId, kSlabRoleIdxPool, kStorageSharedUntracked,
            0u, kNumLayers, combined, /*attach_immediately=*/true, error_out)) {
        return false;
    }
    impl_->merged_state_pool_bufs = state_pool_bufs;
    return true;
}

bool ResidencyArena::register_design_b_kv_slabs(
    const std::vector<id<MTLBuffer>>& kv_slabs,
    const std::vector<id<MTLBuffer>>& idx_slabs,
    const std::vector<id<MTLBuffer>>& state_pool_bufs,
    std::string& error_out) {
    if (kv_slabs.empty() || idx_slabs.empty()) {
        error_out = "register_design_b_kv_slabs requires non-empty kv_slabs and idx_slabs";
        return false;
    }
    if (kv_slabs.size() > kMaxKvSlabsTurbo) {
        error_out = "Design B grouped KV sets support up to 11 lazy POT slabs (Set 20 + Set 21, each <= 23 GiB)";
        return false;
    }

    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }

    // Dynamic byte-packing against kMaxSetBytes (23 GiB, mlx#4211) shared with StatePoolManager:
    // Track A native FP4 (<= 5 slabs @ 4.5 GiB) -> Set 20: 0..2, Set 21: 3..4;
    // TB-2 SoA-128 TQ3 (3.03125 GiB) -> 7+4, TQ2 (2.03125 GiB) -> 11+0.
    const uint64_t first_len = (kv_slabs[0] != nil) ? static_cast<uint64_t>(kv_slabs[0].length) : 0ULL;
    const size_t n0 = static_cast<size_t>(
        v41_kv_group0_slab_count(static_cast<uint32_t>(kv_slabs.size()), first_len));
    std::vector<id<MTLBuffer>> kv_g0(
        kv_slabs.begin(), kv_slabs.begin() + static_cast<ptrdiff_t>(n0));
    const bool use_g1 = (kv_slabs.size() > n0);
    std::vector<id<MTLBuffer>> kv_g1;
    if (use_g1) {
        kv_g1.assign(kv_slabs.begin() + static_cast<ptrdiff_t>(n0), kv_slabs.end());
    }
    // Set 22': Idx slabs + StatePool buffers merged (<= 6.04 GiB @ 256 / 5.40 GiB @ 32 <= 23 GiB)
    std::vector<id<MTLBuffer>> set22_bufs = idx_slabs;
    set22_bufs.insert(set22_bufs.end(), state_pool_bufs.begin(), state_pool_bufs.end());

    // Validate ALL three groups upfront BEFORE mutating Set 20!
    auto validate_group = [&](const std::vector<id<MTLBuffer>>& bufs, uint32_t sid) -> bool {
        uint64_t sum = 0ULL;
        for (id<MTLBuffer> b : bufs) {
            if (b == nil) {
                error_out = "register_design_b_kv_slabs: null MTLBuffer in set " + std::to_string(sid);
                return false;
            }
            const uint64_t blen = static_cast<uint64_t>(b.length);
            if (blen > kMaxSetBytes || sum > kMaxSetBytes - blen) {
                error_out = "HARD GUARD (#4211): Design B set " + std::to_string(sid) +
                            " exceeds kMaxSetBytes (23 GiB)";
                return false;
            }
            sum += blen;
        }
        return true;
    };
    if (!validate_group(kv_g0, kLazyKvSet0Id)) return false;
    if (use_g1 && !validate_group(kv_g1, kLazyKvSet1Id)) return false;
    if (!validate_group(set22_bufs, kIdxStateMergedSetId)) return false;

    // Pre-check 32-set cap across all 3 slots atomically!
    int32_t delta_sets = 0;
    if (!impl_->slots[kLazyKvSet0Id].attached) delta_sets += 1;
    if (use_g1 && !impl_->slots[kLazyKvSet1Id].attached) delta_sets += 1;
    if (!use_g1 && impl_->slots[kLazyKvSet1Id].attached) delta_sets -= 1;
    if (!impl_->slots[kIdxStateMergedSetId].attached) delta_sets += 1;
    if (static_cast<int32_t>(impl_->active_sets_on_queue) + delta_sets > static_cast<int32_t>(kMaxResidencySets)) {
        error_out = "HARD GUARD: Design B grouped KV sets would exceed Metal 4.1 32-set cap";
        return false;
    }

    // LOW-1 FIX: Snapshot prior Set 20 & Set 21 state so any Set 21/22 failure rolls back cleanly!
    const bool prev20_valid = impl_->slots[kLazyKvSet0Id].allocated;
    const bool prev20_att = impl_->slots[kLazyKvSet0Id].attached;
    const auto prev20_bufs = impl_->slots[kLazyKvSet0Id].buffers;
    const bool prev21_valid = impl_->slots[kLazyKvSet1Id].allocated;
    const bool prev21_att = impl_->slots[kLazyKvSet1Id].attached;
    const auto prev21_bufs = impl_->slots[kLazyKvSet1Id].buffers;
    const bool prev22_valid = impl_->slots[kIdxStateMergedSetId].allocated;
    const bool prev22_att = impl_->slots[kIdxStateMergedSetId].attached;
    const auto prev22_bufs = impl_->slots[kIdxStateMergedSetId].buffers;

    auto rollback_kv_sets = [&]() {
        std::string rb_err;
        if (prev20_valid && !prev20_bufs.empty()) {
            if (!(prev20_att && impl_->slots[kLazyKvSet0Id].attached && impl_->slots[kLazyKvSet0Id].buffers == prev20_bufs)) {
                (void)impl_->register_slab_buffers_under_transition(
                    kLazyKvSet0Id, kSlabRoleKvPool, kStorageSharedUntracked,
                    0u, kNumLayers, prev20_bufs, prev20_att, rb_err);
            }
        } else if (impl_->slots[kLazyKvSet0Id].attached || impl_->slots[kLazyKvSet0Id].allocated) {
            (void)impl_->detach_slot_under_transition(kLazyKvSet0Id, /*release_buffers=*/true, &rb_err);
        }
        if (prev21_valid && !prev21_bufs.empty()) {
            if (!(prev21_att && impl_->slots[kLazyKvSet1Id].attached && impl_->slots[kLazyKvSet1Id].buffers == prev21_bufs)) {
                (void)impl_->register_slab_buffers_under_transition(
                    kLazyKvSet1Id, kSlabRoleKvPool, kStorageSharedUntracked,
                    0u, kNumLayers, prev21_bufs, prev21_att, rb_err);
            }
        } else if (impl_->slots[kLazyKvSet1Id].attached || impl_->slots[kLazyKvSet1Id].allocated) {
            (void)impl_->detach_slot_under_transition(kLazyKvSet1Id, /*release_buffers=*/true, &rb_err);
        }
    };

    // NP-10 3-line dirty-skip (residency_arena.mm:1005): NEVER re-wire unchanged Set 20 (3x4.5G)
    // when growing from slab 3->4 or 4->5 (2.50x smaller mlx#4211 blast radius)!
    if (!(prev20_att && prev20_valid && prev20_bufs == kv_g0)) {
        if (!impl_->register_slab_buffers_under_transition(
                kLazyKvSet0Id, kSlabRoleKvPool, kStorageSharedUntracked,
                0u, kNumLayers, kv_g0, /*attach_immediately=*/true, error_out)) {
            return false;
        }
    }

    if (use_g1) {
        // UP6-P1: Auto-detach Dual-View shadow cleanly at >= 4 KV slabs BEFORE attaching Set 21
        // so peak RAM drops before Set 21 commits:
        //   1. Drain GPU WITHOUT holding set_mu[12].
        //   2. Under set_mu[12], invoke detach_cb returning detached MTLBuffers, erase them from
        //      slots[12].buffers, and subtract their lengths from entry.total_bytes / plan.entries[12].
        //   3. AFTER releasing set_mu[12], drop strong refs (~5.6 GiB freed!) and run post_sync_cb.
        DvShadowDetachCallback detach_cb;
        DvShadowPostDetachSyncCallback sync_cb;
        {
            std::lock_guard<std::mutex> lk(impl_->drain_cb_mu);
            detach_cb = impl_->dv_shadow_detach_cb;
            sync_cb = impl_->dv_shadow_post_sync_cb;
        }
        if (detach_cb) {
            std::string drain_err;
            if (!impl_->drain_in_flight_gpu_unlocked(drain_err)) {
                error_out = "UP6-P1 Dual-View shadow auto-detach GPU drain failed: " + drain_err;
                rollback_kv_sets();
                return false;
            }
            std::vector<id<MTLBuffer>> detached_bufs;
            uint64_t removed_bytes = 0ULL;
            uint64_t new_total = 0ULL;
            {
                std::lock_guard<std::mutex> slk(impl_->set_mu[kDenseSetId]);
                auto& slot = impl_->slots[kDenseSetId];
                detached_bufs = detach_cb(slot.residency_set);
                if (!detached_bufs.empty()) {
                    std::unordered_set<const void*> drop_set;
                    drop_set.reserve(detached_bufs.size());
                    for (id<MTLBuffer> b : detached_bufs) {
                        if (b != nil) drop_set.insert((__bridge const void*)b);
                    }
                    auto& bufs = slot.buffers;
                    for (auto it = bufs.begin(); it != bufs.end(); ) {
                        id<MTLBuffer> b = *it;
                        if (b != nil && drop_set.count((__bridge const void*)b) != 0u) {
                            removed_bytes += static_cast<uint64_t>(b.length);
                            it = bufs.erase(it);
                        } else {
                            ++it;
                        }
                    }
                    for (id<MTLBuffer> b : bufs) {
                        if (b != nil) new_total += static_cast<uint64_t>(b.length);
                    }
                    if (slot.extra_heap != nil) {
                        new_total += static_cast<uint64_t>(slot.extra_heap.size);
                    }
                    slot.entry.total_bytes = new_total;
                    slot.entry.num_buffers = static_cast<uint32_t>(bufs.size());
                    slot.entry.buf_bytes[0] = (bufs.size() >= 1u && bufs[0] != nil) ? static_cast<uint64_t>(bufs[0].length) : 0ULL;
                    slot.entry.buf_bytes[1] = (bufs.size() >= 2u && bufs[1] != nil) ? static_cast<uint64_t>(bufs[1].length) : 0ULL;
                    impl_->plan.entries[kDenseSetId] = slot.entry;
                } else {
                    new_total = slot.entry.total_bytes;
                }
            }
            detached_bufs.clear(); // Drop final strong refs outside set_mu[12] immediately!
            if (sync_cb && removed_bytes > 0ULL) {
                sync_cb(removed_bytes, new_total);
            }
        }
        if (!(prev21_att && prev21_valid && prev21_bufs == kv_g1)) {
            if (!impl_->register_slab_buffers_under_transition(
                    kLazyKvSet1Id, kSlabRoleKvPool, kStorageSharedUntracked,
                    0u, kNumLayers, kv_g1, /*attach_immediately=*/true, error_out)) {
                rollback_kv_sets();
                return false;
            }
        }
    } else if (impl_->slots[kLazyKvSet1Id].attached || impl_->slots[kLazyKvSet1Id].allocated) {
        // 1..3 KV slabs -> Set 21 detached (23/32 active sets total, ZERO Sets 25..30 collision!)
        if (!impl_->detach_slot_under_transition(kLazyKvSet1Id, /*release_buffers=*/true, &error_out)) {
            rollback_kv_sets();
            return false;
        }
    }

    if (!(prev22_att && prev22_valid && prev22_bufs == set22_bufs)) {
        if (!impl_->register_slab_buffers_under_transition(
                kIdxStateMergedSetId, kSlabRoleIdxPool, kStorageSharedUntracked,
                0u, kNumLayers, set22_bufs, /*attach_immediately=*/true, error_out)) {
            rollback_kv_sets();
            return false;
        }
    }
    impl_->merged_idx_bufs = idx_slabs;
    impl_->merged_state_pool_bufs = state_pool_bufs;
    return true;
}

bool ResidencyArena::mutate_set_under_lock(
    uint32_t slab_id,
    bool drain_gpu_before_lock,
    bool count_commit,
    const std::function<bool(id<MTLResidencySet>, std::vector<id<MTLBuffer>>&, uint64_t&, std::string&)>& mutator,
    std::string& error_out) {
    if (!impl_ || !mutator || slab_id >= kMaxResidencySets) {
        error_out = "mutate_set_under_lock: invalid arguments";
        return false;
    }
    // Strict lock hierarchy: L0 HeartbeatPauseGuard (RefreshFenceCore) -> transition_mu (3) -> GPU drain -> set_mu[slab_id] (4)
    struct HeartbeatPauseGuard {
        ResidencyArena* arena;
        explicit HeartbeatPauseGuard(ResidencyArena* a) : arena(a) { arena->pause_heartbeat_ticks(); }
        ~HeartbeatPauseGuard() { arena->resume_heartbeat_ticks(); }
    } hb_guard(this);

    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }

    if (drain_gpu_before_lock) {
        if (!impl_->drain_in_flight_gpu_unlocked(error_out)) {
            error_out = "mutate_set_under_lock: GPU drain failed: " + error_out;
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
        auto& s = impl_->slots[slab_id];
        if (!s.allocated || s.residency_set == nil) {
            error_out = "mutate_set_under_lock: slab " + std::to_string(slab_id) + " not allocated";
            return false;
        }
        uint64_t new_total = s.entry.total_bytes;
        if (!mutator(s.residency_set, s.buffers, new_total, error_out)) {
            return false;
        }
        if (new_total > kMaxSetBytes) {
            error_out = "HARD GUARD (#4211): mutated set " + std::to_string(slab_id) +
                        " exceeds kMaxSetBytes (23 GiB)";
            return false;
        }
        s.entry.total_bytes = new_total;
        s.entry.num_buffers = static_cast<uint32_t>(s.buffers.size());
        if (count_commit) {
            impl_->runtime_commit_count += 1u;
        }
    }
    impl_->sync_plan_under_transition();
    return true;
}

bool ResidencyArena::detach_buffers_from_set_safe(
    uint32_t slab_id,
    const std::vector<id<MTLBuffer>>& buffers_to_remove,
    std::string& error_out) {
    if (buffers_to_remove.empty()) {
        return true;
    }
    return mutate_set_under_lock(
        slab_id,
        /*drain_gpu_before_lock=*/true,
        /*count_commit=*/true,
        [&](id<MTLResidencySet> rs, std::vector<id<MTLBuffer>>& bufs, uint64_t& total_bytes, std::string&) -> bool {
            for (id<MTLBuffer> target : buffers_to_remove) {
                if (target == nil) continue;
                [rs removeAllocation:target];
                auto it = std::find(bufs.begin(), bufs.end(), target);
                if (it != bufs.end()) {
                    bufs.erase(it);
                }
            }
            [rs commit];
            if (!bufs.empty()) {
                [rs requestResidency];
            }
            uint64_t sum = 0ULL;
            for (id<MTLBuffer> b : bufs) {
                if (b != nil) sum += static_cast<uint64_t>(b.length);
            }
            if (impl_->slots[slab_id].extra_heap != nil) {
                sum += static_cast<uint64_t>(impl_->slots[slab_id].extra_heap.size);
            }
            total_bytes = sum;
            return true;
        },
        error_out);
}

bool ResidencyArena::attach_25_set_arena(
    const std::vector<SlabBufferSpec>& specs,
    std::string& error_out) {
    {
        std::lock_guard<std::mutex> tlk(impl_->transition_mu);
        if (!impl_->check_running_locked(error_out)) {
            return false;
        }
    }
    if (specs.empty()) {
        error_out =
            "attach_25_set_arena requires explicit real slab specifications (placeholder buffers forbidden in production)";
        return false;
    }
    if (specs.size() > kMaxResidencySets) {
        error_out = "requested " + std::to_string(specs.size()) + " sets > kMaxResidencySets (32)";
        return false;
    }

    const MTLResourceOptions opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    for (const auto& sp : specs) {
        uint64_t sum = 0;
        if (sp.buffer_sizes.empty() || sp.buffer_sizes.size() > 3u) {
            error_out = "slab " + std::to_string(sp.slab_id) + " must have 1..3 buffers";
            return false;
        }
        for (uint64_t sz : sp.buffer_sizes) {
            if (sz == 0) {
                error_out = "zero-byte buffer in slab " + std::to_string(sp.slab_id);
                return false;
            }
            sum += sz;
        }
        if (sum > kMaxSetBytes) {
            error_out = "HARD GUARD (#4211): slab " + std::to_string(sp.slab_id) +
                        " total bytes exceed 23 GiB limit";
            return false;
        }
        std::vector<id<MTLBuffer>> bufs;
        bufs.reserve(sp.buffer_sizes.size());
        for (uint64_t sz : sp.buffer_sizes) {
            id<MTLBuffer> b = [impl_->device newBufferWithLength:static_cast<NSUInteger>(sz)
                                                         options:opts];
            if (b == nil) {
                error_out = "Metal buffer allocation failed for slab " + std::to_string(sp.slab_id);
                return false;
            }
            bufs.push_back(b);
        }
        if (!register_slab_buffers(
                sp.slab_id, sp.role, sp.storage_mode, sp.layer_lo, sp.layer_hi, bufs, true,
                error_out)) {
            return false;
        }
    }

    {
        std::lock_guard<std::mutex> tlk(impl_->transition_mu);
        if (!impl_->check_running_locked(error_out)) {
            return false;
        }
        const uint32_t engram_cnt = impl_->count_role_active_locked(kSlabRoleEngramEcf4);
        if (engram_cnt == kEngramSetCount) {
            impl_->plan.unmap_before_grow_state = 0u;
            impl_->plan.mode_flags = (impl_->plan.mode_flags & ~0x3u) | uint32_t(kEngramEcf4BitPackRam);
        } else {
            impl_->plan.unmap_before_grow_state = 2u;
            impl_->plan.mode_flags = (impl_->plan.mode_flags & ~0x3u) | uint32_t(kEngramHybridSsd);
        }
        impl_->last_gpu_activity_ns.store(steady_now_ns(), std::memory_order_release);
    }
    return true;
}

bool ResidencyArena::test_attach_synthetic_25_set_arena(
    uint64_t bytes_per_buffer,
    std::string& error_out) {
    if (bytes_per_buffer == 0 || bytes_per_buffer * 3ULL > kMaxSetBytes) {
        error_out = "invalid synthetic bytes_per_buffer";
        return false;
    }
    // Detach leftover Hybrid KV expansion slots (25..30 ONLY — strictly preserve Slot 31 kDrafterSetId!)
    {
        std::lock_guard<std::mutex> tlk(impl_->transition_mu);
        for (uint32_t id = kHybridKvSetStart; id < kDrafterSetId; ++id) {
            if (impl_->slots[id].attached || impl_->slots[id].allocated) {
                (void)impl_->detach_slot_under_transition(id, true);
            }
        }
    }
    const ResidencySlabPlan canonical = make_canonical_v3_plan(false, false, 5u);
    std::vector<SlabBufferSpec> specs;
    specs.reserve(kV3ResidencyActiveSets);
    for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
        const auto& e = canonical.entries[i];
        if (e.active_on_queue == 0u || e.num_buffers == 0u) {
            continue;
        }
        SlabBufferSpec sp;
        sp.slab_id = e.slab_id;
        sp.role = static_cast<V41SlabRole>(e.role);
        sp.layer_lo = e.layer_lo;
        sp.layer_hi = e.layer_hi;
        sp.storage_mode = static_cast<V41StorageModeFlags>(e.storage_mode);
        const uint32_t nbuf = std::max<uint32_t>(1u, std::min<uint32_t>(e.num_buffers, 2u));
        for (uint32_t b = 0; b < nbuf; ++b) {
            sp.buffer_sizes.push_back(bytes_per_buffer);
        }
        specs.push_back(std::move(sp));
    }
    return attach_25_set_arena(specs, error_out);
}

bool ResidencyArena::transition_to_hybrid_ssd(
    const std::vector<uint64_t>& extra_kv_slab_bytes,
    std::string& error_out) {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    return impl_->transition_to_hybrid_ssd_locked(extra_kv_slab_bytes, error_out);
}

bool ResidencyArena::Impl::transition_to_hybrid_ssd_locked(
    const std::vector<uint64_t>& extra_kv_slab_bytes,
    std::string& error_out) {
    if (!check_running_locked(error_out)) {
        return false;
    }
    if (plan.unmap_before_grow_state == 2u) {
        return true;
    }
    if (extra_kv_slab_bytes.size() > kHybridKvSetCount) {
        error_out = "extra_kv_slab_bytes must specify 0..6 KV expansion slabs";
        return false;
    }
    for (size_t i = 0; i < extra_kv_slab_bytes.size(); ++i) {
        const uint64_t sz = extra_kv_slab_bytes[i];
        if (sz == 0 || sz > kMaxSetBytes) {
            error_out = "HARD GUARD (#4211): Hybrid KV slab size invalid or > 23 GiB";
            return false;
        }
        const uint32_t slab_id = kHybridKvSetStart + static_cast<uint32_t>(i);
        if (slots[slab_id].attached) {
            error_out = "HARD GUARD (BUG-11): Hybrid KV target slot " + std::to_string(slab_id) +
                        " is already attached on q4; refusing to overwrite without detach";
            return false;
        }
    }

    // Drain GPU WITHOUT holding set_mu[0..31]!
    if (!drain_in_flight_gpu_unlocked(error_out)) {
        error_out = "transition_to_hybrid_ssd: in-flight GPU drain failed: " + error_out;
        return false;
    }

    std::vector<uint32_t> detached_engram_ids;
    std::vector<id<MTLResidencySet>> to_detach;
    detached_engram_ids.reserve(kHybridKvSetCount);
    to_detach.reserve(kHybridKvSetCount);

    // Phase 1: Un-map-Before-Grow — detach Engram sets 14..19 BEFORE allocating KV sets 25..30!
    plan.unmap_before_grow_state = 1u;
    for (uint32_t id = kEngramPinnedSetId + 1u; id < kEngramSetStart + kEngramSetCount; ++id) {
        std::lock_guard<std::mutex> slk(set_mu[id]);
        auto& s = slots[id];
        if (s.attached && s.residency_set != nil) {
            [queue4 removeResidencySet:s.residency_set];
            if (should_mirror_slot(id)) {
                [mirror_queue4 removeResidencySet:s.residency_set];
            }
            [s.residency_set endResidency];
            s.attached = false;
            detached_engram_ids.push_back(id);
            to_detach.push_back(s.residency_set);
        }
    }
    if (!to_detach.empty()) {
        sync_plan_under_transition();
    }

    const uint32_t active_after_detach = active_sets_on_queue;
    min_active_during_transition = active_after_detach;
    const uint32_t engram_after_detach = count_role_active_locked(kSlabRoleEngramEcf4);
    detach_preceded_grow =
        (engram_after_detach <= 1u) &&
        (active_after_detach + extra_kv_slab_bytes.size() <= kMaxResidencySets);

    std::vector<uint32_t> created_kv_ids;
    created_kv_ids.reserve(extra_kv_slab_bytes.size());

    auto rollback_to_full_ram_locked = [&]() {
        bool detach_ok = true;
        std::string rb_err;
        for (uint32_t kv_id : created_kv_ids) {
            if (!detach_slot_under_transition(kv_id, true, &rb_err)) {
                detach_ok = false;
                std::fprintf(stderr, "[ResidencyArena] rollback_to_full_ram detach kv slot %u failed: %s\n",
                             kv_id, rb_err.c_str());
            }
        }
        if (!detach_ok) {
            plan.unmap_before_grow_state = 1u;
            sync_plan_under_transition();
            return;
        }
        std::string ignored_err;
        for (uint32_t eng_id : detached_engram_ids) {
            (void)attach_slot_under_transition(eng_id, ignored_err);
        }
        plan.unmap_before_grow_state = 0u;
        plan.mode_flags = (plan.mode_flags & ~0x3u) | uint32_t(kEngramEcf4BitPackRam);
        sync_plan_under_transition();
    };

    if (active_after_detach + extra_kv_slab_bytes.size() > kMaxResidencySets) {
        rollback_to_full_ram_locked();
        error_out = "HARD GUARD: even after detaching Engram sets, growing KV would exceed 32 sets";
        return false;
    }

    // Phase 2: Grow KV expansion sets (25..30) with full rollback on failure
    const MTLResourceOptions opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    const int fail_idx = test_fail_hybrid_idx;
    test_fail_hybrid_idx = -1;

    for (size_t i = 0; i < extra_kv_slab_bytes.size(); ++i) {
        const uint32_t slab_id = kHybridKvSetStart + static_cast<uint32_t>(i);
        const uint64_t sz = extra_kv_slab_bytes[i];

        if (fail_idx == static_cast<int>(i)) {
            rollback_to_full_ram_locked();
            error_out = "injected mid-loop Hybrid KV failure at index " + std::to_string(i);
            return false;
        }

        if (slots[slab_id].attached) {
            rollback_to_full_ram_locked();
            error_out = "HARD GUARD (BUG-11): slot " + std::to_string(slab_id) + " unexpectedly attached";
            return false;
        }

        id<MTLBuffer> kv_buf = [device newBufferWithLength:static_cast<NSUInteger>(sz)
                                                   options:opts];
        if (kv_buf == nil) {
            rollback_to_full_ram_locked();
            error_out = "failed to allocate Hybrid KV expansion buffer for slab " + std::to_string(slab_id);
            return false;
        }
        NSError* err = nil;
        MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
        desc.label = [NSString stringWithFormat:@"v41_hybrid_kv_%u", slab_id];
        desc.initialCapacity = 1;
        id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:desc error:&err];
        if (rs == nil) {
            rollback_to_full_ram_locked();
            error_out = err ? err.localizedDescription.UTF8String : "Hybrid KV residency set creation failed";
            return false;
        }
        [rs addAllocation:kv_buf];
        [rs commit];
        runtime_commit_count += 1u;

        {
            std::lock_guard<std::mutex> slk(set_mu[slab_id]);
            auto& s = slots[slab_id];
            s.residency_set = rs;
            s.buffers = {kv_buf};
            s.allocated = true;
            s.attached = false;
            s.entry.slab_id = slab_id;
            s.entry.role = kSlabRoleKvPool;
            s.entry.num_buffers = 1u;
            s.entry.total_bytes = sz;
            s.entry.buf_bytes[0] = sz;
            s.entry.buf_bytes[1] = 0ULL;
            s.entry.max_blit_chunk_bytes = kMaxBlitChunkBytes;
            s.entry.storage_mode = kStorageSharedUntracked;
            s.entry.layer_lo = 0u;
            s.entry.layer_hi = kNumLayers;
        }
        created_kv_ids.push_back(slab_id);

        if (!attach_slot_under_transition(slab_id, error_out)) {
            rollback_to_full_ram_locked();
            return false;
        }
    }

    plan.unmap_before_grow_state = 2u;
    plan.mode_flags = (plan.mode_flags & ~0x3u) | uint32_t(kEngramHybridSsd);
    sync_plan_under_transition();
    return true;
}

bool ResidencyArena::transition_to_full_ram(std::string& error_out) {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    return impl_->transition_to_full_ram_locked(error_out);
}

bool ResidencyArena::Impl::transition_to_full_ram_locked(std::string& error_out) {
    if (!check_running_locked(error_out)) {
        return false;
    }
    // RT2-D4-05 3-LINE SET 13 FIX (Line 1/3): check ALL 7 Engram sets 13..19 (kEngramSetStart)!
    for (uint32_t id = kEngramSetStart; id < kEngramSetStart + kEngramSetCount; ++id) {
        const auto& s = slots[id];
        if (!s.allocated || s.residency_set == nil) {
            error_out =
                "DEV-06 GUARD: cannot transition to full RAM ECF4 — Engram residency set " +
                std::to_string(id) +
                " (slots 13..19) is not allocated; load ECF4 Engram slabs before promoting from disk_stream";
            return false;
        }
    }

    bool any_hybrid_present = false;
    for (uint32_t i = 0; i < kHybridKvSetCount; ++i) {
        const auto& hs = slots[kHybridKvSetStart + i];
        if (hs.attached || hs.allocated || hs.residency_set != nil) {
            any_hybrid_present = true;
            break;
        }
    }

    if (plan.unmap_before_grow_state == 0u && !any_hybrid_present) {
        // RT2-D4-05 3-LINE SET 13 FIX (Line 2/3): verify ALL 7 Engram sets 13..19 are attached!
        bool all_attached = true;
        for (uint32_t id = kEngramSetStart; id < kEngramSetStart + kEngramSetCount; ++id) {
            if (!slots[id].attached) {
                all_attached = false;
                break;
            }
        }
        if (all_attached) {
            return true;
        }
    }

    // Pre-check 32-set budget BEFORE Phase 1 detach
    uint32_t engram_to_attach = 0u;
    for (uint32_t id = kEngramSetStart; id < kEngramSetStart + kEngramSetCount; ++id) {
        if (!slots[id].attached) ++engram_to_attach;
    }
    uint32_t hybrid_attached = 0u;
    for (uint32_t i = 0; i < kHybridKvSetCount; ++i) {
        if (slots[kHybridKvSetStart + i].attached) ++hybrid_attached;
    }
    if ((active_sets_on_queue - hybrid_attached) + engram_to_attach > kMaxResidencySets) {
        error_out = "HARD GUARD: promoting Engram sets 13..19 would exceed Metal 4.1 32-set cap";
        return false;
    }

    // Drain GPU WITHOUT holding set_mu[0..31]!
    if (!drain_in_flight_gpu_unlocked(error_out)) {
        error_out = "transition_to_full_ram: in-flight GPU drain failed: " + error_out;
        return false;
    }

    // Phase 1: Detach extra Hybrid KV sets (25..30) from q4 FIRST, keeping them alive in-place
    // until Phase 2 succeeds so any mid-loop Phase 2 failure can roll back cleanly!
    std::vector<uint32_t> detached_kv_ids;
    for (uint32_t i = 0; i < kHybridKvSetCount; ++i) {
        const uint32_t kv_id = kHybridKvSetStart + i;
        std::lock_guard<std::mutex> slk(set_mu[kv_id]);
        auto& s = slots[kv_id];
        if (s.attached && s.residency_set != nil) {
            [queue4 removeResidencySet:s.residency_set];
            if (should_mirror_slot(kv_id)) {
                [mirror_queue4 removeResidencySet:s.residency_set];
            }
            [s.residency_set endResidency];
            s.attached = false;
            detached_kv_ids.push_back(kv_id);
        }
    }
    sync_plan_under_transition();
    min_active_during_transition = active_sets_on_queue;

    // Phase 2: Re-attach Engram sets 13..19 with transactional rollback on mid-loop failure!
    std::vector<uint32_t> newly_attached_engram_ids;
    newly_attached_engram_ids.reserve(kEngramSetCount);

    auto rollback_to_hybrid_locked = [&]() {
        bool detach_ok = true;
        std::string rb_err;
        for (uint32_t eng_id : newly_attached_engram_ids) {
            if (!detach_slot_under_transition(eng_id, false, &rb_err)) {
                detach_ok = false;
                std::fprintf(stderr, "[ResidencyArena] rollback_to_hybrid detach engram slot %u failed: %s\n",
                             eng_id, rb_err.c_str());
            }
        }
        if (!detach_ok) {
            plan.unmap_before_grow_state = 1u;
            sync_plan_under_transition();
            return;
        }
        std::string ignored_err;
        for (uint32_t kv_id : detached_kv_ids) {
            (void)attach_slot_under_transition(kv_id, ignored_err);
        }
        plan.unmap_before_grow_state = 2u;
        plan.mode_flags = (plan.mode_flags & ~0x3u) | uint32_t(kEngramHybridSsd);
        sync_plan_under_transition();
    };

    const int fail_idx = test_fail_full_ram_idx;
    test_fail_full_ram_idx = -1;

    // RT2-D4-05 3-LINE SET 13 FIX (Line 3/3): iterate ALL 7 Engram sets 13..19 (kEngramSetStart)!
    uint32_t step_i = 0;
    for (uint32_t id = kEngramSetStart; id < kEngramSetStart + kEngramSetCount; ++id) {
        if (!slots[id].attached) {
            if (fail_idx == static_cast<int>(step_i)) {
                rollback_to_hybrid_locked();
                error_out = "injected mid-loop Full-RAM Engram attach failure at index " + std::to_string(step_i);
                return false;
            }
            if (!attach_slot_under_transition(id, error_out)) {
                rollback_to_hybrid_locked();
                return false;
            }
            newly_attached_engram_ids.push_back(id);
            ++step_i;
        }
    }

    // Phase 2 succeeded: permanently tear down and release the detached Hybrid KV expansion sets.
    for (uint32_t i = 0; i < kHybridKvSetCount; ++i) {
        const uint32_t kv_id = kHybridKvSetStart + i;
        std::lock_guard<std::mutex> slk(set_mu[kv_id]);
        auto& s = slots[kv_id];
        if (s.residency_set != nil) {
            teardown_residency_set_full(s.residency_set);
            s.residency_set = nil;
        }
        s.attached = false;
        s.buffers.clear();
        s.extra_heap = nil;
        s.allocated = false;
        s.entry.total_bytes = 0;
        s.entry.buf_bytes[0] = 0;
        s.entry.buf_bytes[1] = 0;
        s.entry.num_buffers = 0;
    }

    plan.unmap_before_grow_state = 0u;
    plan.mode_flags = (plan.mode_flags & ~0x3u) | uint32_t(kEngramEcf4BitPackRam);
    sync_plan_under_transition();
    return true;
}

void ResidencyArena::set_engram_mode(V41EngramMode mode) {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    impl_->plan.mode_flags =
        (impl_->plan.mode_flags & ~0x3u) | (static_cast<uint32_t>(mode) & 0x3u);
    if (mode == kEngramHybridSsd) {
        impl_->plan.unmap_before_grow_state = 2u;
    } else if (mode == kEngramEcf4BitPackRam || mode == kEngramEcf8OptRam) {
        // W8-26: Preserve unmap_before_grow_state while Hybrid KV expansion sets 25..30 are
        // still attached/allocated so transition_to_full_ram_locked cannot skip draining them.
        bool any_hybrid = false;
        for (uint32_t i = 0; i < kHybridKvSetCount; ++i) {
            const auto& hs = impl_->slots[kHybridKvSetStart + i];
            if (hs.attached || hs.allocated || hs.residency_set != nil) {
                any_hybrid = true;
                break;
            }
        }
        if (!any_hybrid) {
            impl_->plan.unmap_before_grow_state = 0u;
        }
    }
}

bool ResidencyArena::evaluate_kv_pressure(
    uint64_t active_kv_bytes,
    uint64_t default_extra_kv_slab_bytes,
    std::string& error_out) {
    constexpr uint64_t kGiB = (1ULL << 30);
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }
    const uint64_t trigger_bytes = (impl_->plan.dynamic_hybrid_trigger_bytes > 0ULL)
        ? impl_->plan.dynamic_hybrid_trigger_bytes
        : (uint64_t(kHybridEngramKvTriggerGiB) * kGiB);
    const uint64_t revert_bytes = (impl_->plan.dynamic_hybrid_revert_bytes > 0ULL)
        ? impl_->plan.dynamic_hybrid_revert_bytes
        : (uint64_t(kHybridEngramKvRevertGiB) * kGiB);
    const uint32_t cur_state = impl_->plan.unmap_before_grow_state;

    if (cur_state == 0u && active_kv_bytes > trigger_bytes) {
        if (default_extra_kv_slab_bytes == 0) {
            error_out = "default_extra_kv_slab_bytes must be > 0";
            return false;
        }
        std::vector<uint64_t> extra(kHybridKvSetCount, default_extra_kv_slab_bytes);
        return impl_->transition_to_hybrid_ssd_locked(extra, error_out);
    }
    if (cur_state == 2u && active_kv_bytes <= revert_bytes) {
        return impl_->transition_to_full_ram_locked(error_out);
    }
    return false;
}

void ResidencyArena::note_gpu_activity() {
    impl_->last_gpu_activity_ns.store(steady_now_ns(), std::memory_order_release);
}

bool ResidencyArena::maybe_refresh_residency_if_idle(double idle_threshold_s) {
    const uint64_t now = steady_now_ns();
    const uint64_t last = impl_->last_gpu_activity_ns.load(std::memory_order_acquire);
    const double elapsed_s = (now > last) ? (static_cast<double>(now - last) * 1e-9) : 0.0;
    if (elapsed_s < idle_threshold_s) {
        return false;
    }
    return impl_->execute_heartbeat_tick_once();
}

bool ResidencyArena::start_heartbeat(double interval_s) {
    if (!impl_) return false;
    std::lock_guard<std::mutex> llk(impl_->lifecycle_mu);
    if (impl_->lifecycle_state.load(std::memory_order_acquire) !=
        static_cast<uint32_t>(ArenaLifecycleState::kRunning)) {
        return false;
    }
    if (impl_->hb_thread.joinable()) {
        return true;
    }
    const double eff_interval = std::max(0.01, interval_s);
    {
        std::lock_guard<std::mutex> hlk(impl_->hb_mu);
        impl_->hb_interval_s = eff_interval;
        impl_->hb_stop_requested = false;
    }
    impl_->hb_running.store(true, std::memory_order_release);
    Impl* self = impl_.get();
    impl_->hb_thread = std::thread([self, eff_interval]() {
        for (;;) {
            const double cur_interval = self->warn_backoff.effective_interval_s(eff_interval);
            const auto wait_dur = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::duration<double>(std::max(0.01, cur_interval)));
            {
                std::unique_lock<std::mutex> hlk(self->hb_mu);
                self->hb_cv.wait_for(hlk, wait_dur, [self]() { return self->hb_stop_requested; });
                if (self->hb_stop_requested) {
                    break;
                }
            }
            @autoreleasepool {
                (void)self->execute_heartbeat_tick_once();
            }
        }
        self->hb_running.store(false, std::memory_order_release);
    });
    return true;
}

void ResidencyArena::stop_heartbeat() {
    if (!impl_) return;
    std::lock_guard<std::mutex> llk(impl_->lifecycle_mu);
    impl_->stop_heartbeat_locked();
}

bool ResidencyArena::is_heartbeat_running() const {
    return impl_ && impl_->hb_running.load(std::memory_order_acquire);
}

bool ResidencyArena::run_heartbeat_tick_once() {
    return impl_ && impl_->execute_heartbeat_tick_once();
}

void ResidencyArena::pause_heartbeat_ticks() noexcept {
    if (impl_) {
        impl_->refresh_fence.pause_and_wait();
    }
}

void ResidencyArena::resume_heartbeat_ticks() noexcept {
    if (impl_) {
        impl_->refresh_fence.resume();
    }
}

uint32_t ResidencyArena::warn_backoff_seconds() const noexcept {
    return impl_ ? impl_->warn_backoff.current_backoff_s() : 0u;
}

void ResidencyArena::set_q4_commit_lock_callback(Q4CommitLockFn fn) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lock(impl_->drain_cb_mu);
    impl_->q4_commit_lock_fn = std::move(fn);
}

bool ResidencyArena::register_paired_kv_idx_slabs(
    const std::vector<id<MTLBuffer>>& kv_slabs,
    const std::vector<id<MTLBuffer>>& idx_slabs,
    std::string& error_out) {
    return register_design_b_kv_slabs(kv_slabs, idx_slabs, error_out);
}

uint32_t ResidencyArena::paired_kv_idx_set_count() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    return impl_->count_paired_kv_idx_active_locked();
}

uint32_t ResidencyArena::parked_engram_count() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    return impl_->count_parked_engram_locked();
}

uint32_t ResidencyArena::free_slot_bitmap() const {
    if (!impl_) return 0u;
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    return impl_->compute_free_slot_bitmap_locked();
}

bool ResidencyArena::add_allocation_to_slot(
    uint32_t slab_id,
    id<MTLAllocation> alloc,
    uint64_t bytes,
    std::string& error_out) {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        error_out = "add_allocation_to_slot: invalid slab_id";
        return false;
    }
    if (alloc == nil) {
        error_out = "add_allocation_to_slot: nil MTLAllocation";
        return false;
    }
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
        auto& s = impl_->slots[slab_id];
        if (!s.allocated || s.residency_set == nil) {
            error_out = "add_allocation_to_slot: slab " + std::to_string(slab_id) + " not allocated";
            return false;
        }
        if (bytes > kMaxSetBytes || s.entry.total_bytes > kMaxSetBytes - bytes) {
            error_out = "HARD GUARD (#4211): add_allocation_to_slot exceeds kMaxSetBytes (23 GiB) on slab " +
                        std::to_string(slab_id);
            return false;
        }
        [s.residency_set addAllocation:alloc];
        [s.residency_set commit];
        [s.residency_set requestResidency];
        s.entry.total_bytes += bytes;
        s.entry.num_buffers += 1u;
        impl_->slot_bytes_atomic[slab_id].store(
            s.attached ? s.entry.total_bytes : 0ULL, std::memory_order_release);
    }
    impl_->runtime_commit_count += 1u;
    return true;
}

uint64_t ResidencyArena::slot_total_bytes(uint32_t slab_id) const noexcept {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        return 0ULL;
    }
    return impl_->slot_bytes_atomic[slab_id].load(std::memory_order_acquire);
}

void ResidencyArena::set_prefill_cb_wait_callback(PrefillCbWaitCallback cb) {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->drain_cb_mu);
    impl_->prefill_cb_wait_cb = std::move(cb);
}

void ResidencyArena::set_last_prefill_cb_sig(uint64_t sig) noexcept {
    if (!impl_) return;
    uint64_t cur = impl_->last_prefill_cb_sig.load(std::memory_order_acquire);
    while (sig > cur &&
           !impl_->last_prefill_cb_sig.compare_exchange_weak(
               cur, sig, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

uint64_t ResidencyArena::last_prefill_cb_sig() const noexcept {
    return impl_ ? impl_->last_prefill_cb_sig.load(std::memory_order_acquire) : 0ULL;
}

bool ResidencyArena::attach_set24b_prefill_arenas(
    id<MTLBuffer> transient_prefill_buf,
    id<MTLBuffer> resume_arena_buf,
    std::string& error_out) {
    if (!impl_) {
        error_out = "ResidencyArena not initialized";
        return false;
    }
    std::unique_lock<std::mutex> tlk;
    if (!impl_->wait_prefill_cb_and_lock_transition(tlk, error_out)) {
        return false;
    }
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> slk(impl_->set_mu[kUp4ScratchPrefillSetId]);
        const auto& s = impl_->slots[kUp4ScratchPrefillSetId];
        if ((s.attached || s.allocated) && s.entry.role == static_cast<uint32_t>(kSlabRoleStatePool)) {
            error_out = "UP4-P5 Set 24b guard: Slot 23 still holds StatePool (requires UP4-P6 migration 23 -> 22)";
            return false;
        }
    }
    std::vector<id<MTLBuffer>> bufs;
    if (transient_prefill_buf != nil) bufs.push_back(transient_prefill_buf);
    if (resume_arena_buf != nil && resume_arena_buf != transient_prefill_buf) bufs.push_back(resume_arena_buf);
    if (bufs.empty()) {
        if (!impl_->detach_slot_under_transition(kUp4ScratchPrefillSetId, true, &error_out)) {
            return false;
        }
        impl_->set24b_transient_prefill = nil;
        impl_->set24b_resume_arena = nil;
        impl_->set24b_transient_attached = false;
        impl_->set24b_resume_attached = false;
        return true;
    }
    if (!impl_->register_slab_buffers_under_transition(
            kUp4ScratchPrefillSetId,
            kSlabRoleRuntimeScratch,
            kStorageSharedUntracked,
            0u, kNumLayers,
            bufs,
            /*attach_immediately=*/true,
            error_out)) {
        return false;
    }
    impl_->set24b_transient_prefill = transient_prefill_buf;
    impl_->set24b_resume_arena = resume_arena_buf;
    impl_->set24b_transient_attached = (transient_prefill_buf != nil);
    impl_->set24b_resume_attached = (resume_arena_buf != nil);
    return true;
}

bool ResidencyArena::evict_set24b_transient_on_warn(std::string& error_out) {
    if (!impl_) {
        error_out = "ResidencyArena not initialized";
        return false;
    }
    std::unique_lock<std::mutex> tlk;
    if (!impl_->wait_prefill_cb_and_lock_transition(tlk, error_out)) {
        return false;
    }
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> slk(impl_->set_mu[kUp4ScratchPrefillSetId]);
        const auto& s = impl_->slots[kUp4ScratchPrefillSetId];
        if ((s.attached || s.allocated) && s.entry.role == static_cast<uint32_t>(kSlabRoleStatePool)) {
            error_out = "UP4-P5 Set 24b WARN evict refused: Slot 23 still holds StatePool (requires UP4-P6)";
            return false;
        }
    }
    if (!impl_->set24b_transient_attached) {
        return true;
    }
    if (impl_->set24b_resume_attached && impl_->set24b_resume_arena != nil) {
        std::vector<id<MTLBuffer>> keep = {impl_->set24b_resume_arena};
        if (!impl_->register_slab_buffers_under_transition(
                kUp4ScratchPrefillSetId,
                kSlabRoleRuntimeScratch,
                kStorageSharedUntracked,
                0u, kNumLayers,
                keep,
                /*attach_immediately=*/true,
                error_out)) {
            return false;
        }
    } else {
        if (!impl_->detach_slot_under_transition(kUp4ScratchPrefillSetId, true, &error_out)) {
            return false;
        }
    }
    impl_->set24b_transient_prefill = nil;
    impl_->set24b_transient_attached = false;
    return true;
}

bool ResidencyArena::evict_set24b_resume_on_critical(std::string& error_out) {
    if (!impl_) {
        error_out = "ResidencyArena not initialized";
        return false;
    }
    std::unique_lock<std::mutex> tlk;
    if (!impl_->wait_prefill_cb_and_lock_transition(tlk, error_out)) {
        return false;
    }
    if (!impl_->check_running_locked(error_out)) {
        return false;
    }
    {
        std::lock_guard<std::mutex> slk(impl_->set_mu[kUp4ScratchPrefillSetId]);
        const auto& s = impl_->slots[kUp4ScratchPrefillSetId];
        if ((s.attached || s.allocated) && s.entry.role == static_cast<uint32_t>(kSlabRoleStatePool)) {
            error_out = "UP4-P5 Set 24b CRITICAL evict refused: Slot 23 still holds StatePool (requires UP4-P6)";
            return false;
        }
    }
    if (!impl_->detach_slot_under_transition(kUp4ScratchPrefillSetId, true, &error_out)) {
        return false;
    }
    impl_->set24b_transient_prefill = nil;
    impl_->set24b_resume_arena = nil;
    impl_->set24b_transient_attached = false;
    impl_->set24b_resume_attached = false;
    return true;
}

bool ResidencyArena::is_slot_role(uint32_t slab_id, V41SlabRole role) const noexcept {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        return false;
    }
    std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
    const auto& s = impl_->slots[slab_id];
    return (s.attached || s.allocated) && (s.entry.role == static_cast<uint32_t>(role));
}

void ResidencyArena::test_set_memory_pressure_warn(bool warn) {
    if (!impl_) return;
    impl_->test_memory_pressure_warn_value.store(warn, std::memory_order_release);
    impl_->test_memory_pressure_warn_override.store(true, std::memory_order_release);
}

void ResidencyArena::test_rewind_last_activity_seconds(double seconds) {
    const uint64_t now = steady_now_ns();
    const uint64_t delta = static_cast<uint64_t>(std::max(0.0, seconds) * 1e9);
    impl_->last_gpu_activity_ns.store((now > delta) ? (now - delta) : 0ULL, std::memory_order_release);
}

void ResidencyArena::test_inject_hybrid_kv_failure_at_index(int fail_idx) {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    impl_->test_fail_hybrid_idx = fail_idx;
}

void ResidencyArena::test_inject_full_ram_failure_at_index(int fail_idx) {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    impl_->test_fail_full_ram_idx = fail_idx;
}

void ResidencyArena::test_set_memory_pressure_critical(bool critical) {
    if (!impl_) return;
    impl_->test_memory_pressure_value.store(critical, std::memory_order_release);
    impl_->test_memory_pressure_override.store(true, std::memory_order_release);
}

bool ResidencyArena::is_slab_attached(uint32_t slab_id) const {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        return false;
    }
    std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
    return impl_->slots[slab_id].attached;
}

id<MTLBuffer> ResidencyArena::get_buffer(uint32_t slab_id, uint32_t buf_index) const {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        return nil;
    }
    std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
    const auto& bufs = impl_->slots[slab_id].buffers;
    if (buf_index >= bufs.size()) {
        return nil;
    }
    return bufs[buf_index];
}

id<MTLResidencySet> ResidencyArena::get_residency_set(uint32_t slab_id) const {
    if (!impl_ || slab_id >= kMaxResidencySets) {
        return nil;
    }
    std::lock_guard<std::mutex> slk(impl_->set_mu[slab_id]);
    return impl_->slots[slab_id].residency_set;
}

uint64_t ResidencyArena::get_gpu_address(uint32_t slab_id, uint32_t buf_index) const {
    id<MTLBuffer> b = get_buffer(slab_id, buf_index);
    return (b != nil) ? static_cast<uint64_t>(b.gpuAddress) : 0ULL;
}

uint64_t ResidencyArena::get_buffer_length(uint32_t slab_id, uint32_t buf_index) const {
    id<MTLBuffer> b = get_buffer(slab_id, buf_index);
    return (b != nil) ? static_cast<uint64_t>(b.length) : 0ULL;
}

ResidencyStats ResidencyArena::stats() const {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    std::lock_guard<std::mutex> elk(impl_->external_sets_mu);
    ResidencyStats st{};
    st.max_residency_sets = kMaxResidencySets;
    st.active_sets_on_queue = impl_->active_sets_on_queue;
    st.external_active_sets = static_cast<uint32_t>(impl_->external_sets.size());
    st.unmap_before_grow_state = impl_->plan.unmap_before_grow_state;
    st.engram_mode = impl_->plan.mode_flags & 3u;
    st.peak_active_sets_observed = impl_->peak_active_sets;
    st.min_active_sets_during_last_transition = impl_->min_active_during_transition;
    st.paired_kv_idx_active_sets = impl_->count_paired_kv_idx_active_locked();
    st.parked_engram_count = impl_->count_parked_engram_locked();
    st.free_slot_bitmap = impl_->compute_free_slot_bitmap_locked();
    st.live_slab_rewire_bytes = impl_->live_slab_rewire_bytes;
    st.recommended_max_working_set_bytes = query_device_working_set_bytes(impl_->device);
    st.idle_refresh_count = impl_->idle_refresh_count.load(std::memory_order_acquire);
    st.heartbeat_refresh_count = impl_->heartbeat_refresh_count.load(std::memory_order_acquire);
    st.heartbeat_skipped_busy_sets = impl_->heartbeat_skipped_busy_sets.load(std::memory_order_acquire);
    st.heartbeat_skipped_pressure_count = impl_->heartbeat_skipped_pressure_count.load(std::memory_order_acquire);
    st.last_heartbeat_duration_us =
        static_cast<double>(impl_->last_heartbeat_duration_ns.load(std::memory_order_acquire)) * 1e-3;
    st.runtime_commit_count = impl_->runtime_commit_count;
    st.detach_preceded_grow = impl_->detach_preceded_grow;
    st.heartbeat_running = impl_->hb_running.load(std::memory_order_acquire);
    st.memory_pressure_warn = (impl_->current_pressure_level() >= kVmPressureWarn);
    st.memory_pressure_critical = impl_->is_memory_pressure_critical();
    st.set24b_transient_attached = impl_->set24b_transient_attached;
    st.set24b_resume_attached = impl_->set24b_resume_attached;
    st.quarantined_on_close = impl_->quarantined_on_close;

    for (const auto& s : impl_->slots) {
        if (s.allocated) {
            st.total_sets_configured += 1u;
        }
        if (s.attached) {
            st.total_allocated_bytes += s.entry.total_bytes;
            if (s.entry.total_bytes > st.max_single_set_bytes) {
                st.max_single_set_bytes = s.entry.total_bytes;
            }
            switch (static_cast<V41SlabRole>(s.entry.role)) {
                case kSlabRoleMoeC4: st.moe_active_sets += 1u; break;
                case kSlabRoleDenseHeadEmb: st.dense_active_sets += 1u; break;
                case kSlabRoleEngramEcf4: st.engram_active_sets += 1u; break;
                case kSlabRoleKvPool:
                case kSlabRoleIdxPool: st.kv_idx_active_sets += 1u; break;
                case kSlabRoleStatePool: st.state_pool_active_sets += 1u; break;
                case kSlabRoleRuntimeScratch: st.scratch_active_sets += 1u; break;
                case kSlabRoleDrafter: st.drafter_active_sets += 1u; break;
            }
        }
    }
    for (const auto& e : impl_->external_sets) {
        st.total_allocated_bytes += e.total_bytes;
        if (e.total_bytes > st.max_single_set_bytes) {
            st.max_single_set_bytes = e.total_bytes;
        }
    }
    return st;
}

ResidencySlabPlan ResidencyArena::plan() const {
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    return impl_->plan;
}

void ResidencyArena::close() {
    if (!impl_) {
        return;
    }
    // Level 1: lifecycle_mu
    std::lock_guard<std::mutex> llk(impl_->lifecycle_mu);
    const uint32_t cur_lc = impl_->lifecycle_state.load(std::memory_order_acquire);
    if (cur_lc == static_cast<uint32_t>(ArenaLifecycleState::kClosed) ||
        cur_lc == static_cast<uint32_t>(ArenaLifecycleState::kQuarantined)) {
        return;
    }
    // Atomically transition to kDraining via RefreshFenceCore + wire_mu so no concurrent
    // heartbeat tick or Phase-2 external attach can slip past the lifecycle_state check!
    impl_->lifecycle_state.store(static_cast<uint32_t>(ArenaLifecycleState::kDraining), std::memory_order_release);
    impl_->refresh_fence.begin_drain_and_wait();
    {
        std::unique_lock<std::mutex> wlk(impl_->wire_mu);
        impl_->wire_cv.wait(wlk, [&]() { return impl_->in_flight_wire_count == 0u; });
    }

    // 1. Stop & join C++ heartbeat (< 1 ms wakeup) and synchronously cancel GCD pressure source!
    impl_->stop_heartbeat_locked();
    impl_->teardown_memory_pressure_source();

    // Level 3: transition_mu
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);

    // 2. Drain in-flight GPU work WITHOUT holding set_mu[0..31] or external_sets_mu!
    std::string drain_err;
    const bool drained_ok = impl_->drain_in_flight_gpu_unlocked(drain_err);
    if (!drained_ok) {
        std::fprintf(stderr,
                     "[ResidencyArena] close(): in-flight GPU drain timed out — QUARANTINING live sets & buffers "
                     "(refusing mid-flight endResidency/munmap): %s\n",
                     drain_err.c_str());
    }

    // Level 4 (0..31 ascending) -> Level 5 (external_sets_mu)
    std::vector<std::unique_lock<std::mutex>> set_locks;
    set_locks.reserve(kMaxResidencySets);
    for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
        set_locks.emplace_back(impl_->set_mu[i]);
    }
    std::lock_guard<std::mutex> elk(impl_->external_sets_mu);

    if (!drained_ok) {
        // Timeout-quarantine (RT2-D4-05 Bug A / D-0060#4 / D-0069#1,#3): retain ALL live GPU objects & queues safely!
        for (auto& s : impl_->slots) {
            quarantine_obj(s.residency_set);
            quarantine_obj(s.extra_heap);
            for (id<MTLBuffer> b : s.buffers) quarantine_obj(b);
            s.residency_set = nil;
            s.extra_heap = nil;
            s.buffers.clear();
            s.attached = false;
            s.allocated = false;
            s.entry.total_bytes = 0;
            s.entry.buf_bytes[0] = 0;
            s.entry.buf_bytes[1] = 0;
            s.entry.num_buffers = 0;
            s.entry.active_on_queue = 0u;
        }
        for (auto& e : impl_->external_sets) {
            quarantine_obj(e.residency_set);
            e.residency_set = nil;
        }
        for (id<MTLBuffer> b : impl_->merged_idx_bufs) quarantine_obj(b);
        for (id<MTLBuffer> b : impl_->merged_state_pool_bufs) quarantine_obj(b);
        impl_->merged_idx_bufs.clear();
        impl_->merged_state_pool_bufs.clear();
        {
            std::lock_guard<std::mutex> plk(impl_->pinned_scratch_mu);
            for (id<MTLBuffer> b : impl_->pinned_scratch_buffers) quarantine_obj(b);
            impl_->pinned_scratch_buffers.clear();
        }
        quarantine_obj(impl_->mirror_queue4);
        impl_->mirror_queue4 = nil;
        impl_->mirror_set_mask = 0u;
        quarantine_obj(impl_->queue4);
        impl_->queue4 = nil;
        impl_->external_sets.clear();
        impl_->sync_plan_under_transition_and_ext();
        impl_->quarantined_on_close = true;
        impl_->lifecycle_state.store(static_cast<uint32_t>(ArenaLifecycleState::kQuarantined), std::memory_order_release);
        return;
    }

    std::vector<id<MTLResidencySet>> attached_sets;
    std::vector<id<MTLResidencySet>> mirrored_sets;
    for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
        auto& s = impl_->slots[i];
        if (s.attached && s.residency_set != nil) {
            attached_sets.push_back(s.residency_set);
            if (impl_->should_mirror_slot(i)) {
                mirrored_sets.push_back(s.residency_set);
            }
        }
    }
    for (auto& e : impl_->external_sets) {
        if (e.residency_set != nil) {
            attached_sets.push_back(e.residency_set);
        }
    }
    if (!mirrored_sets.empty() && impl_->mirror_queue4 != nil) {
        [impl_->mirror_queue4 removeResidencySets:mirrored_sets.data()
                                            count:static_cast<NSUInteger>(mirrored_sets.size())];
    }
    impl_->mirror_queue4 = nil;
    impl_->mirror_set_mask = 0u;
    impl_->merged_idx_bufs.clear();
    impl_->merged_state_pool_bufs.clear();
    {
        std::lock_guard<std::mutex> plk(impl_->pinned_scratch_mu);
        impl_->pinned_scratch_buffers.clear();
    }
    if (!attached_sets.empty() && impl_->queue4 != nil) {
        impl_->with_q4_commit_lock([&]() {
            [impl_->queue4 removeResidencySets:attached_sets.data()
                                         count:static_cast<NSUInteger>(attached_sets.size())];
        });
    }
    for (auto& s : impl_->slots) {
        if (s.residency_set != nil) {
            teardown_residency_set_full(s.residency_set);
            s.residency_set = nil;
        }
        s.extra_heap = nil;
        s.buffers.clear();
        s.attached = false;
        s.allocated = false;
        s.entry.total_bytes = 0;
        s.entry.buf_bytes[0] = 0;
        s.entry.buf_bytes[1] = 0;
        s.entry.num_buffers = 0;
        s.entry.active_on_queue = 0u;
    }
    for (auto& e : impl_->external_sets) {
        if (e.residency_set != nil) {
            teardown_residency_set_full(e.residency_set);
            e.residency_set = nil;
        }
    }
    impl_->external_sets.clear();
    impl_->sync_plan_under_transition_and_ext();
    impl_->lifecycle_state.store(static_cast<uint32_t>(ArenaLifecycleState::kClosed), std::memory_order_release);
}

void ResidencyArena::quarantine_without_drain() {
    if (!impl_) {
        return;
    }
    std::lock_guard<std::mutex> llk(impl_->lifecycle_mu);
    const uint32_t cur_lc = impl_->lifecycle_state.load(std::memory_order_acquire);
    if (cur_lc == static_cast<uint32_t>(ArenaLifecycleState::kClosed) ||
        cur_lc == static_cast<uint32_t>(ArenaLifecycleState::kQuarantined)) {
        return;
    }
    impl_->lifecycle_state.store(static_cast<uint32_t>(ArenaLifecycleState::kQuarantined), std::memory_order_release);
    impl_->refresh_fence.begin_drain_and_wait();
    {
        std::unique_lock<std::mutex> wlk(impl_->wire_mu);
        impl_->wire_cv.wait(wlk, [&]() { return impl_->in_flight_wire_count == 0u; });
    }
    impl_->stop_heartbeat_locked();
    impl_->teardown_memory_pressure_source();
    {
        std::lock_guard<std::mutex> dlk(impl_->drain_cb_mu);
        impl_->gpu_drain_cb = nullptr;
    }
    std::lock_guard<std::mutex> tlk(impl_->transition_mu);
    std::vector<std::unique_lock<std::mutex>> set_locks;
    set_locks.reserve(kMaxResidencySets);
    for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
        set_locks.emplace_back(impl_->set_mu[i]);
    }
    std::lock_guard<std::mutex> elk(impl_->external_sets_mu);
    for (auto& s : impl_->slots) {
        quarantine_obj(s.residency_set);
        quarantine_obj(s.extra_heap);
        for (id<MTLBuffer> b : s.buffers) quarantine_obj(b);
        s.residency_set = nil;
        s.extra_heap = nil;
        s.buffers.clear();
        s.attached = false;
        s.allocated = false;
        s.entry.total_bytes = 0;
        s.entry.buf_bytes[0] = 0;
        s.entry.buf_bytes[1] = 0;
        s.entry.num_buffers = 0;
        s.entry.active_on_queue = 0u;
    }
    for (auto& e : impl_->external_sets) {
        quarantine_obj(e.residency_set);
        e.residency_set = nil;
    }
    for (id<MTLBuffer> b : impl_->merged_idx_bufs) quarantine_obj(b);
    for (id<MTLBuffer> b : impl_->merged_state_pool_bufs) quarantine_obj(b);
    impl_->merged_idx_bufs.clear();
    impl_->merged_state_pool_bufs.clear();
    {
        std::lock_guard<std::mutex> plk(impl_->pinned_scratch_mu);
        for (id<MTLBuffer> b : impl_->pinned_scratch_buffers) quarantine_obj(b);
        impl_->pinned_scratch_buffers.clear();
    }
    quarantine_obj(impl_->mirror_queue4);
    impl_->mirror_queue4 = nil;
    impl_->mirror_set_mask = 0u;
    quarantine_obj(impl_->queue4);
    impl_->queue4 = nil;
    impl_->external_sets.clear();
    impl_->sync_plan_under_transition_and_ext();
    impl_->quarantined_on_close = true;
}

void ResidencyArena::register_pinned_scratch_buffer(id<MTLBuffer> buf) {
    if (!impl_ || buf == nil) return;
    std::lock_guard<std::mutex> plk(impl_->pinned_scratch_mu);
    for (id<MTLBuffer> eb : impl_->pinned_scratch_buffers) {
        if (eb == buf) return;
    }
    impl_->pinned_scratch_buffers.push_back(buf);
}

void ResidencyArena::unregister_pinned_scratch_buffer(id<MTLBuffer> buf) {
    if (!impl_ || buf == nil) return;
    std::lock_guard<std::mutex> plk(impl_->pinned_scratch_mu);
    auto& v = impl_->pinned_scratch_buffers;
    v.erase(std::remove(v.begin(), v.end(), buf), v.end());
}

} // namespace v41
