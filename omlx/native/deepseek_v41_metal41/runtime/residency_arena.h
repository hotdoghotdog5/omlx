// SPDX-License-Identifier: MIT
// Pillar 1: 25 <= 32 Multi-Buffer MTLResidencySet Arena with Un-map-Before-Grow,
//           External Set Accounting (DEV-06), & Bidirectional Transactional Rollback.
// Canonical ABI: ../include/v41_metal41_abi.h (single source of truth).

#pragma once

#include "../include/v41_metal41_abi.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace v41 {

// UP3-P1 Set24ScratchPlan S13 exact 24-phase lifetime-colored scratch slot taxonomy.
enum class Set24ScratchSlot : uint32_t {
    kAttnGrouped    = 0u,
    kWqbRopeChunk   = 1u,
    kIdxScoresU16   = 2u,
    kIdxPrefillRing = 3u,
    kMoeYSorted     = 4u,
    kMoeTgCountsU16 = 5u,
    kMhcPartial     = 6u,
    kH4AttnLive     = 7u,
    kH4FfnLive      = 8u,
    kVerifyPoolBf   = 9u,
    kEngramRowsBf   = 10u,
    kSubOut         = 11u,
    kCount          = 12u,
};

struct ResidencyStats {
    uint32_t total_sets_configured = 0;
    uint32_t active_sets_on_queue = 0; // Includes both arena slots (0..31) AND external sets!
    uint32_t external_active_sets = 0; // Standalone LoadedChunkHandle sets counted against <= 32 cap
    uint32_t max_residency_sets = kMaxResidencySets;
    uint32_t moe_active_sets = 0;
    uint32_t dense_active_sets = 0;
    uint32_t engram_active_sets = 0;
    uint32_t kv_idx_active_sets = 0;
    uint32_t state_pool_active_sets = 0;
    uint32_t scratch_active_sets = 0;
    uint32_t drafter_active_sets = 0;
    uint32_t unmap_before_grow_state = 0; // 0=full_ram_25, 1=detaching_engram_6, 2=hybrid_ssd_25
    uint32_t engram_mode = kEngramEcf4BitPackRam;
    uint32_t peak_active_sets_observed = 0;
    uint32_t min_active_sets_during_last_transition = 0;
    uint32_t paired_kv_idx_active_sets = 0;
    uint32_t parked_engram_count = 0;
    uint32_t free_slot_bitmap = 0;     // Bit i=1 iff slot i is free for dynamic allocation (Slot 31 always 0!)
    uint64_t live_slab_rewire_bytes = 0; // MUST remain 0 on paired KV+Idx slab grow (zero-rewire guarantee)
    uint64_t total_allocated_bytes = 0;
    uint64_t max_single_set_bytes = 0;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t idle_refresh_count = 0;
    uint64_t heartbeat_refresh_count = 0;
    uint64_t heartbeat_skipped_busy_sets = 0;
    uint64_t heartbeat_skipped_pressure_count = 0;
    double   last_heartbeat_duration_us = 0.0;
    uint64_t runtime_commit_count = 0; // Incremented on EVERY [rs commit] (arena + external sets!)
    bool detach_preceded_grow = true;
    bool heartbeat_running = false;
    bool memory_pressure_warn = false;
    bool memory_pressure_critical = false;
    bool set24b_transient_attached = false;
    bool set24b_resume_attached = false;
    bool quarantined_on_close = false;
};

struct SlabBufferSpec {
    uint32_t slab_id = 0;
    V41SlabRole role = kSlabRoleMoeC4;
    uint32_t layer_lo = 0;
    uint32_t layer_hi = 0;
    V41StorageModeFlags storage_mode = kStorageSharedUntracked;
    std::vector<uint64_t> buffer_sizes; // 1 or 2 buffers, sum <= kMaxSetBytes (23 GiB)
};

class ResidencyArena {
public:
    static constexpr uint32_t kMoeSetStart = 0u;
    static constexpr uint32_t kMoeSetCount = 12u;       // Sets 0..11
    static constexpr uint32_t kDenseSetId = 12u;        // Set 12
    static constexpr uint32_t kEngramSetStart = 13u;    // Sets 13..19 (7 sets)
    static constexpr uint32_t kEngramSetCount = 7u;
    static constexpr uint32_t kEngramPinnedSetId = 13u; // 5%-pinned RAM hot set kept in Hybrid/Disk-Stream
    static constexpr uint32_t kKvBaseSetStart = 20u;    // Sets 20..21 (Set 20: KV 0..2, Set 21: KV 3..4)
    static constexpr uint32_t kPairedKvIdxSetCount = 5u;
    static constexpr uint32_t kPairedKvIdxSlots[kPairedKvIdxSetCount] = {20u, 21u, 25u, 26u, 27u};
    static constexpr uint32_t kIdxStateMergedSetId = ::kIdxStateMergedSetId; // NP-10 Set 22' (Idx + State32 merged; 24/32 active map)
    static constexpr uint32_t kIdxSetId = ::kIdxStateMergedSetId;            // Legacy alias for Set 22' (Idx pool)
    static constexpr uint32_t kStatePoolSetId = 23u;     // Spare Set 23 in NP-10 24/32 map (legacy Design B separate StatePool)
    static constexpr uint32_t kScratchPrefillSetId = kUp4ScratchPrefillSetId; // Set 24b transient prefill arena (Slot 23)
    static constexpr uint32_t kScratchSetId = ::kRuntimeScratchSetId;        // Set 24 (Scratch)
    static constexpr uint32_t kSsdRingSetId = kUp4SsdRingSetId;              // Slot 28 Direct-DMA SSD staging ring
    static constexpr uint32_t kHybridKvSetStart = 25u;  // Sets 25..30 (6 extra KV sets -> 9 KV/Idx)
    static constexpr uint32_t kHybridKvSetCount = 6u;
    static constexpr uint32_t kMaxActiveSteadySets = kUp4MaxActiveResidencySets;
    static constexpr uint32_t kMaxKvSlabsCap = 5u;
    static constexpr uint32_t kDrafterSetId = 31u;      // Slot 31: optional hot-swap drafter (protected from clear loops!)
    // Pure-CPU typed residency helpers (safe for unit tests without Metal device)
    static constexpr uint32_t kDrafterExcludedMask = ~(1u << kDrafterSetId);
    static uint32_t pick_free_slot_from_bitmap(uint32_t free_bitmap) noexcept {
        const uint32_t eligible = free_bitmap & kDrafterExcludedMask;
        if (eligible == 0u) return kMaxResidencySets;
        return static_cast<uint32_t>(__builtin_ctz(eligible));
    }
    static bool is_preferred_paired_kv_idx_slot(uint32_t slot_id) noexcept {
        for (uint32_t i = 0u; i < kPairedKvIdxSetCount; ++i) {
            if (kPairedKvIdxSlots[i] == slot_id) return true;
        }
        return false;
    }
    // Coherent 2-step floor(active_s + has_spare_slab) headroom threshold in GiB.
    static constexpr double dynamic_free_ram_floor_gib(uint32_t active_kv_slabs, bool has_spare_slab) noexcept {
        const uint32_t wired = active_kv_slabs + (has_spare_slab ? 1u : 0u);
        if (wired <= 2u) return 32.0;
        if (wired == 3u) return 24.0;
        return 14.0;
    }
    // Strict < 5u SpareKvSlab pre-wire guard: active_kv_slabs + has_spare_slab must be < 5u.
    static constexpr bool can_prewire_spare_kv_slab(
        uint32_t active_kv_slabs,
        bool has_spare_slab,
        uint32_t max_batch) noexcept {
        return (active_kv_slabs + (has_spare_slab ? 1u : 0u) < kMaxKvSlabsCap) &&
               (max_batch <= 32u);
    }

    using GpuDrainCallback = std::function<bool(std::string& error_out)>;
    // Cross-lane RT1-UP4-D3-05 hook: optional Leaf-5.5 q4_commit_mu wrapper around every
    // [queue4 addResidencySet:/removeResidencySet:/removeResidencySets:] mutation.
    using Q4CommitLockFn = std::function<void(const std::function<void()>&)>;
    using PrefillCbWaitCallback = std::function<bool(uint64_t sig, std::string& error_out)>;

#ifdef __OBJC__
    ResidencyArena(id<MTLDevice> device, id<MTL4CommandQueue> queue4);
#endif
    ~ResidencyArena();

    ResidencyArena(const ResidencyArena&) = delete;
    ResidencyArena& operator=(const ResidencyArena&) = delete;

    // Register an in-flight q4 GPU drain callback invoked before any removeResidencySets/endResidency.
    void set_gpu_drain_callback(GpuDrainCallback cb);
    // Register optional Leaf-5.5 q4_commit_mu wrapper invoked around every q4 residency-set mutation.
    void set_q4_commit_lock_callback(Q4CommitLockFn fn);

    // UP6-P1: Expose set_mu[slab_id] so DsparkQ4Dispatcher::attach_locked() routes Order A
    // Set 12 commits through set_mu[12] instead of bypassing the arena mutex hierarchy.
    std::mutex& set_mutex(uint32_t slab_id);

    // UP6-P1: Optional callback to auto-detach Dual-View shadow slab cleanly at >= 4 KV slabs
    // (invoked after draining in-flight GPU work; returns detached MTLBuffers so arena removes
    // them from slots[12].buffers and subtracts their lengths from entry.total_bytes under set_mu[12]).
#ifdef __OBJC__
    using DvShadowDetachCallback = std::function<std::vector<id<MTLBuffer>>(id<MTLResidencySet> set12_rs)>;
    using DvShadowPostDetachSyncCallback = std::function<void(uint64_t removed_bytes, uint64_t new_set_total_bytes)>;
    void set_dv_shadow_detach_callback(DvShadowDetachCallback cb, DvShadowPostDetachSyncCallback sync_cb = nullptr);
    // Removes explicit allocations from slab_id under set_mu[slab_id] (erasing from slots[slab_id].buffers
    // and updating entry.total_bytes / num_buffers / buf_bytes[] and plan().entries[slab_id]).
    // Invokes gpu_drain_cb BEFORE acquiring set_mu[slab_id] so it is safe to call from Order B detach paths.
    bool remove_buffers_from_set(
        uint32_t slab_id,
        const std::vector<id<MTLBuffer>>& to_remove,
        uint64_t* out_removed_bytes,
        uint64_t* out_new_total_bytes,
        std::string& error_out);
#endif

    // Build canonical v3 Design B plan (reads live recommendedMaxWorkingSetSize / 480 GiB fallback).
    // Uses exact codec slab bytes (0=native FP4 4.5 GiB, 1=TQ3 3.03125 GiB, 2=TQ2 2.03125 GiB)
    // or caller-supplied kv_slab_bytes override, matching register_design_b_kv_slabs and Lean.
    // NP-10: Optional secondary MTL4CommandQueue (q_eng) mirroring residency sets matching set_mask
    // (default: Sets 13..19 Engram + Set 24 Scratch = 8 sets <= 32).
    static constexpr uint32_t kDefaultEngramMirrorMask =
        (((1u << kEngramSetCount) - 1u) << kEngramSetStart) | (1u << kScratchSetId);
#ifdef __OBJC__
    void set_mirror_queue(id<MTL4CommandQueue> mirror_q, uint32_t set_mask = kDefaultEngramMirrorMask);
    // D-0069 #2: Non-destructive quarantine of mirror_queue4 when GPU drain timed out (NEVER calls removeResidencySet: mid-flight).
    void quarantine_mirror_queue();
#endif

    // Build canonical v3 NP-10 24/32 plan (reads live recommendedMaxWorkingSetSize / 480 GiB fallback).
    // Set 20 = KV slabs 0..2 (<=13.5G), Set 21 = KV slabs 3..4 (<=9.0G), Set 22' = Idx+State32 (5.40G),
    // Set 23 inactive (free slot), Set 24 = Scratch separate (23/32 @ 1..3 KV, 24/32 @ 4..5 KV).
    static ResidencySlabPlan make_canonical_v3_plan(
        bool high_kv_b2_mode = false,
        bool disk_stream_engram = false,
        uint32_t active_kv_slabs = 5u,
        uint64_t max_working_set_bytes = 0ULL,
        uint8_t kv_codec_mode = 0u,
        uint64_t kv_slab_bytes = 0ULL);

    // Dynamic working set bytes from Metal device (486.40 GiB live on M5 Ultra / 480.0 GiB fallback).
    uint64_t recommended_max_working_set_bytes() const noexcept;

    // Production initializer: allocates & attaches explicit caller-supplied slab specifications.
    bool attach_25_set_arena(const std::vector<SlabBufferSpec>& specs, std::string& error_out);

    // Test-only helper: allocates uniform synthetic slabs across canonical 25-set layout.
    bool test_attach_synthetic_25_set_arena(uint64_t bytes_per_buffer, std::string& error_out);

#ifdef __OBJC__
    bool register_slab_buffers(
        uint32_t slab_id,
        V41SlabRole role,
        V41StorageModeFlags storage_mode,
        uint32_t layer_lo,
        uint32_t layer_hi,
        const std::vector<id<MTLBuffer>>& buffers,
        bool attach_immediately,
        std::string& error_out);

    // UP6-P12: Attach a consolidated tiny-buffer MTLHeap to an existing slab residency set
    // (1 residency entry instead of ~500 individual norm/bias/scale MTLBuffers!).
    bool attach_heap_to_slab(
        uint32_t slab_id,
        id<MTLHeap> heap,
        std::string& error_out);

    // DEV-06 & DEV-18: Mutex-protected external MTLResidencySet slot accounting on q4.
    // Atomically checks active_sets_on_queue < 32, increments runtime_commit_count if count_commit,
    // calls [rs requestResidency] + [queue4 addResidencySet:rs] under lock, and tracks external set.

    // DEV-06 & DEV-18: Mutex-protected 2-phase unlocked external MTLResidencySet slot accounting on q4.
    // Phase 1 reserves the slot under lock (active_sets_on_queue < 32), rejects duplicates, and enters WireFenceGuard;
    // Phase 2 (unlocked) calls [queue4 addResidencySet:rs] BEFORE [rs requestResidency] (RT2-D4-11 reorder);
    // rolls back cleanly on exception/failure.
    bool reserve_external_set_slot(
        id<MTLResidencySet> rs,
        uint64_t total_bytes,
        bool count_commit,
        std::string& error_out);

    // Atomically detaches an external set from q4, calls [rs endResidency], and releases its slot.
    // Returns true iff the owned slot was detached and released; false if null, unowned, or GPU drain failed (slot stays tracked).
    [[nodiscard]] bool release_external_set_slot(id<MTLResidencySet> rs, uint64_t total_bytes);

    // Design B / NP-10 Grouped Lazy POT KV/Idx + State32 registration:
    //   Set 20 = KV slabs 0..2 (<= 13.50 GiB; 3-line dirty-skip avoids mlx#4211 re-wire on 3->4/4->5 growth!)
    //   Set 21 = KV slabs 3..4 (<=  9.00 GiB; detached when <= 3 slabs -> 23/32 vs 24/32 sets!)
    //   Set 22' = all Idx slabs + merged StatePool buffers (<= 6.04 GiB @ 256 / 5.40 GiB @ 32)
    //   Set 23 remains inactive (free slot in 24/32 map); Set 24 Scratch stays separate.
    bool register_design_b_kv_slabs(
        const std::vector<id<MTLBuffer>>& kv_slabs,
        const std::vector<id<MTLBuffer>>& idx_slabs,
        std::string& error_out);

    bool register_design_b_kv_slabs(
        const std::vector<id<MTLBuffer>>& kv_slabs,
        const std::vector<id<MTLBuffer>>& idx_slabs,
        const std::vector<id<MTLBuffer>>& state_pool_bufs,
        std::string& error_out);

    // NP-10: Update the StatePool buffers merged into Set 22' (Idx + StatePool) while keeping
    // any currently registered Idx slabs intact.
    bool register_state_pool_in_set22(
        const std::vector<id<MTLBuffer>>& state_pool_bufs,
        std::string& error_out);

    // UP4-P6 compatibility wrapper forwarding to Design B / paired KV+Idx registration.
    bool register_paired_kv_idx_slabs(
        const std::vector<id<MTLBuffer>>& kv_slabs,
        const std::vector<id<MTLBuffer>>& idx_slabs,
        std::string& error_out);

    // UP4-P5: Pin persistent Set 24a buffers (e.g., StepDispatcher cpu_staging_buf & unified_buf)
    // so re-registration of kScratchSetId (24) never evicts them!
    void register_pinned_scratch_buffer(id<MTLBuffer> buf);
    void unregister_pinned_scratch_buffer(id<MTLBuffer> buf);

    // UP4-P5: Set 24b (kUp4ScratchPrefillSetId = 23u) split into decoupled:
    //   - buf_transient_prefill (evicted cleanly on WARN pressure)
    //   - buf_resume_arena (pinned on WARN, evicted on CRITICAL)
    void set_prefill_cb_wait_callback(PrefillCbWaitCallback cb);
    void set_last_prefill_cb_sig(uint64_t sig) noexcept;
    uint64_t last_prefill_cb_sig() const noexcept;
    bool attach_set24b_prefill_arenas(
        id<MTLBuffer> transient_prefill_buf,
        id<MTLBuffer> resume_arena_buf,
        std::string& error_out);
    bool evict_set24b_transient_on_warn(std::string& error_out);
    bool evict_set24b_resume_on_critical(std::string& error_out);
    bool is_slot_role(uint32_t slab_id, V41SlabRole role) const noexcept;

    uint32_t paired_kv_idx_set_count() const;
    uint32_t parked_engram_count() const;
    uint32_t free_slot_bitmap() const;

    // UP7-P11 (L3.5 -> L4): Append an allocation to an existing residency slot (e.g. Set 12 DSpark)
    // while strictly holding set_mu[slab_id] across addAllocation/commit/requestResidency.
    bool add_allocation_to_slot(
        uint32_t slab_id,
        id<MTLAllocation> alloc,
        uint64_t bytes,
        std::string& error_out);

    // Lock-free byte total for a single residency slot (e.g. Set 24 scratch_set_bytes).
    uint64_t slot_total_bytes(uint32_t slab_id) const noexcept;

    // NP-10: Execute a residency-set mutation under strict lock order:
    //   transition_mu (3) -> HeartbeatPauseGuard -> optional GPU drain (no set_mu held!) -> set_mu[slab_id] (4).
    // If mutator returns true and count_commit is true, increments runtime_commit_count.
    bool mutate_set_under_lock(
        uint32_t slab_id,
        bool drain_gpu_before_lock,
        bool count_commit,
        const std::function<bool(id<MTLResidencySet>, std::vector<id<MTLBuffer>>&, uint64_t&, std::string&)>& mutator,
        std::string& error_out);

    // NP-10: Safe SZ7 shadow detach from Set 12 (strict drain -> set_mu[12] -> removeAllocation -> commit).
    bool detach_buffers_from_set_safe(
        uint32_t slab_id,
        const std::vector<id<MTLBuffer>>& buffers_to_remove,
        std::string& error_out);

    // Atomically detaches and releases all buffers held by slab_id (returns false iff GPU drain failed!).
    bool release_slab(uint32_t slab_id);

    id<MTLBuffer> get_buffer(uint32_t slab_id, uint32_t buf_index = 0u) const;
    id<MTLResidencySet> get_residency_set(uint32_t slab_id) const;
#endif

    bool is_slab_attached(uint32_t slab_id) const;
    uint64_t get_gpu_address(uint32_t slab_id, uint32_t buf_index = 0u) const;
    uint64_t get_buffer_length(uint32_t slab_id, uint32_t buf_index = 0u) const;

    // Mandatory Un-map-Before-Grow transition WITH full mid-loop failure rollback.
    bool transition_to_hybrid_ssd(
        const std::vector<uint64_t>& extra_kv_slab_bytes,
        std::string& error_out);

    // Symmetric Un-map-Before-Grow revert / RAM promotion WITH strict allocation pre-check
    // (fails loudly unless Engram slots 14..19 are actually allocated!) AND mid-loop Phase 2 rollback.
    bool transition_to_full_ram(std::string& error_out);

    // Synchronize arena Engram mode flags (and unmap_before_grow_state) when caller explicitly
    // configures SSD opt-out (`kEngramHybridSsd`) or RAM ECF4 (`kEngramEcf4BitPackRam`).
    void set_engram_mode(V41EngramMode mode);

    bool evaluate_kv_pressure(
        uint64_t active_kv_bytes,
        uint64_t default_extra_kv_slab_bytes,
        std::string& error_out);

    void note_gpu_activity();
    bool maybe_refresh_residency_if_idle(double idle_threshold_s = 1.0);

    // Native C++ 1.0 s [rs requestResidency] mlx#5138 Heartbeat (0.031 ms CPU):
    // Strict 6-level lock hierarchy (lifecycle_mu -> forward_mu -> transition_mu ->
    // set_mu[0..31] asc -> external_sets_mu -> runtime_mu), try_to_lock(set_mu[i]),
    // NO dirty-skip (mlx#5138), DISPATCH_SOURCE_TYPE_MEMORYPRESSURE critical skip gate!
    bool start_heartbeat(double interval_s = 1.0);
    void stop_heartbeat();
    bool is_heartbeat_running() const;
    bool run_heartbeat_tick_once();
    // Lock-free reentrant pause gate for bulk model/MTP/Engram weight loading so the
    // 1.0 s heartbeat never hammers [rs requestResidency] concurrently with 16T/36T packing.
    void pause_heartbeat_ticks() noexcept;
    void resume_heartbeat_ticks() noexcept;
    uint32_t warn_backoff_seconds() const noexcept;

    // Test-only hooks for deterministic idle-refresh, memory-pressure gate, and rollback testing.
    void test_rewind_last_activity_seconds(double seconds);
    void test_inject_hybrid_kv_failure_at_index(int fail_idx);
    void test_inject_full_ram_failure_at_index(int fail_idx);
    void test_set_memory_pressure_warn(bool warn);
    void test_set_memory_pressure_critical(bool critical);

    ResidencyStats stats() const;
    ResidencySlabPlan plan() const;

    void close();
    // D-0087#2/#3: Non-destructive quarantine when caller's GPU queue timed out in close():
    // drains in-flight heartbeat ticks, stops hb_thread, cancels memory pressure source,
    // leaks live GPU objects into immortal quarantine, and transitions to kQuarantined in-place!
    void quarantine_without_drain();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// UP3-P10 RAII guard for external MTLResidencySet slots (e.g. Dual-ANE IOSurface sets).
// Never hardcode kAneIosurfaceSetId = 25 (collides with kHybridKvSetStart = 25u..30u!).
class ExternalSetLease {
public:
    ExternalSetLease() = default;
#ifdef __OBJC__
    ExternalSetLease(ResidencyArena* arena, id<MTLResidencySet> rs, uint64_t total_bytes) noexcept
        : arena_(arena), rs_(rs), total_bytes_(total_bytes) {}
#endif
    ~ExternalSetLease() {
        if (!reset()) {
            // Drain failed while destructor ran; logged by release_external_set_slot/reset().
        }
    }

    ExternalSetLease(const ExternalSetLease&) = delete;
    ExternalSetLease& operator=(const ExternalSetLease&) = delete;

    ExternalSetLease(ExternalSetLease&& other) noexcept
        : arena_(other.arena_),
#ifdef __OBJC__
          rs_(other.rs_),
#endif
          total_bytes_(other.total_bytes_) {
        other.arena_ = nullptr;
#ifdef __OBJC__
        other.rs_ = nil;
#endif
        other.total_bytes_ = 0ULL;
    }

    ExternalSetLease& operator=(ExternalSetLease&& other) noexcept {
        if (this != &other) {
            if (!reset()) {
                // Logged by release_external_set_slot/reset(); proceed to transfer ownership.
            }
            arena_ = other.arena_;
#ifdef __OBJC__
            rs_ = other.rs_;
#endif
            total_bytes_ = other.total_bytes_;
            other.arena_ = nullptr;
#ifdef __OBJC__
            other.rs_ = nil;
#endif
            other.total_bytes_ = 0ULL;
        }
        return *this;
    }

    [[nodiscard]] bool reset() noexcept {
        bool ok = true;
#ifdef __OBJC__
        if (arena_ != nullptr && rs_ != nil) {
            ok = arena_->release_external_set_slot(rs_, total_bytes_);
            if (!ok) {
                std::fprintf(stderr, "[ExternalSetLease] release_external_set_slot failed\n");
                return false;
            }
        }
        rs_ = nil;
#endif
        arena_ = nullptr;
        total_bytes_ = 0ULL;
        return ok;
    }

    void release() noexcept {
        arena_ = nullptr;
#ifdef __OBJC__
        rs_ = nil;
#endif
        total_bytes_ = 0ULL;
    }

    bool valid() const noexcept {
#ifdef __OBJC__
        return arena_ != nullptr && rs_ != nil;
#else
        return arena_ != nullptr;
#endif
    }

private:
    ResidencyArena* arena_ = nullptr;
#ifdef __OBJC__
    id<MTLResidencySet> rs_ = nil;
#endif
    uint64_t total_bytes_ = 0ULL;
};

} // namespace v41
