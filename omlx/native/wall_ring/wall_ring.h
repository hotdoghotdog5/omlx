// SPDX-License-Identifier: MIT
// Campaign UP-7 Pillar UP7-P12: Separated 72 B Atomic-Word Seqlock WallRing
//   - C++20 [atomics.fences]/3 & ARM64 verified (dmb ish / str / stlr / ldapr / dmb ishld)
//   - Queue-owned ProducerRing* for retained serial feedbackQueue (immune to GCD tid hops!)
//   - Process-lifetime fixed ring pool (kMaxPoolRings = 32) with CAS / RAII TLS leases
//   - 128 B atomic generation-tagged RequestAttrSlot[4096] (0 ABA)
//   - Boot-relative 128-bit (ticks * tb.numer) / tb.denom (125/3 on Mac17,15, zero t0_ticks!)
//   - Hindsight retroactive .omlxtrace binary dumper + Darwin 0-tick MEMORYPRESSURE listener

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace omlx::wall_ring {

static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "WallRing requires lock-free 64-bit atomics");

inline constexpr std::size_t kHotRingCount = 4u;       // 0: event_loop, 1: mlx_executor, 2: feedbackQueue, 3: mempressure
inline constexpr std::size_t kDefaultAuxRings = 12u;   // 4..15 default aux pool (16 total rings = 7.88 MiB)
inline constexpr std::size_t kMaxPoolRings = 32u;      // Hard process-lifetime pool ceiling (12.38 MiB max)
inline constexpr std::size_t kHotRingCap = 16384u;     // 1.125 MiB per hot ring @ 72 B/slot
inline constexpr std::size_t kAuxRingCap = 4096u;      // 0.28125 MiB per aux ring @ 72 B/slot
inline constexpr std::size_t kAttrSlotCount = 4096u;   // 0.50 MiB total @ 128 B/slot
inline constexpr std::size_t kHotRingEventLoop = 0u;
inline constexpr std::size_t kHotRingMlxExecutor = 1u;
inline constexpr std::size_t kHotRingFeedbackQueue = 2u;
inline constexpr std::size_t kHotRingMemPressure = 3u;

// Maximum memory budget enforced for ring pool + attr slots (<= 16 MiB @ 72 B/slot).
inline constexpr std::size_t kMaxRingSlotBytes = 72u;

enum class StageId : uint8_t {
    kTcpRx = 0,
    kHttpParse = 1,
    kTokenize = 2,
    kAdmit = 3,
    kSchedQueue = 4,
    kPrefillSubmit = 5,
    kGpuSubmit = 6,
    kGpuFeedback = 7,
    kDecodeSample = 8,
    kSseTx = 9,
    kGcEvent = 10,
    kLockWait = 11,
    kResidency = 12,
    kMemPressure = 13,
};

struct alignas(64) StageEventRaw {
    uint64_t ts_ns;
    uint64_t req_id;
    uint64_t step_seq;
    uint32_t span_ns;
    uint32_t aux0;
    uint32_t aux1;
    uint16_t batch_size;
    uint16_t width_r;
    uint8_t stage_id;
    uint8_t producer_id;
    uint8_t flags;
    uint8_t reserved0;
    uint32_t aux2;
    uint64_t extra_ns;
    uint64_t seq_tag;
};
static_assert(sizeof(StageEventRaw) == 64u, "StageEventRaw must be 64 bytes");

struct RequestAttrSnapshot {
    uint64_t req_handle;
    uint64_t first_ts_ns;
    uint64_t last_ts_ns;
    uint32_t prompt_tokens;
    uint32_t cached_tokens;
    uint32_t emitted_tokens;
    uint32_t flags;
    uint64_t model_tag_hash;
    uint64_t generation;
};

// Separated 72 B/slot atomic-word seqlock ring:
//   - slot_gen[Cap] (8 B/slot) separated from words[Cap][8] (64 B/slot)
//   - Exact C++20 [atomics.fences]/3 producer protocol (mandatory release fence before words!)
//   - Exact C++20 [atomics.fences]/3 consumer protocol (acquire load, relaxed words, acquire fence, relaxed re-load)
struct alignas(128) SeparatedAtomicRing {
    const std::size_t cap;
    const uint64_t mask;
    const uint8_t producer_id;
    alignas(128) std::atomic<uint64_t> head{0};
    alignas(128) std::atomic<bool> in_use{false};
    alignas(128) std::atomic<uint64_t> owner_epoch{0};
    std::unique_ptr<std::atomic<uint64_t>[]> slot_gen;
    std::unique_ptr<std::array<std::atomic<uint64_t>, 8>[]> words;

    SeparatedAtomicRing(std::size_t capacity, uint8_t prod_id);
    SeparatedAtomicRing(const SeparatedAtomicRing&) = delete;
    SeparatedAtomicRing& operator=(const SeparatedAtomicRing&) = delete;

    // Single-owner push (safe across GCD serial-queue OS thread hops).
    void push(const StageEventRaw& ev) noexcept;

    // Tear-free single-slot read verifying both seqlock generation and embedded seq_tag.
    bool try_read(uint64_t seq, StageEventRaw& out) const noexcept;

    // Drain events in [cursor, head), reporting wrap drops and torn skips accurately.
    std::size_t drain_since(
        uint64_t& cursor,
        std::vector<StageEventRaw>& out,
        uint64_t& torn_skips,
        uint64_t& wrap_drops,
        std::size_t max_events = 0u) const;

    void reset() noexcept;
    std::size_t storage_bytes() const noexcept { return cap * kMaxRingSlotBytes; }
};

// 128 B atomic generation-tagged RequestAttrSlot (0 ABA, 0 false sharing).
struct alignas(128) RequestAttrSlot {
    std::atomic<uint64_t> gen_and_state{0};   // bit 0 = active, bits [63:1] = generation
    std::atomic<uint64_t> req_handle{0};      // (generation << 12) | slot_idx
    std::atomic<uint64_t> first_ts_ns{0};
    std::atomic<uint64_t> last_ts_ns{0};
    std::atomic<uint64_t> prompt_and_cached{0};
    std::atomic<uint64_t> emitted_and_flags{0};
    std::atomic<uint64_t> model_tag_hash{0};
    std::array<std::atomic<uint64_t>, 9> pad{};

    RequestAttrSlot() noexcept;
};
static_assert(sizeof(RequestAttrSlot) == 128u, "RequestAttrSlot must be 128 bytes");

struct TimebaseInfo {
    uint32_t numer = 1u;
    uint32_t denom = 1u;
};

struct WallRingMemoryStats {
    std::size_t hot_ring_count = 0u;
    std::size_t aux_ring_count = 0u;
    std::size_t max_pool_rings = 0u;
    std::size_t hot_ring_cap = 0u;
    std::size_t aux_ring_cap = 0u;
    std::size_t slot_bytes = kMaxRingSlotBytes;
    std::size_t ring_storage_bytes = 0u;
    std::size_t attr_storage_bytes = 0u;
    std::size_t total_storage_bytes = 0u;
    uint64_t overflow_pool_leases = 0u;
    uint64_t total_events_recorded = 0u;
};

struct SnapshotResult {
    std::vector<StageEventRaw> events;
    std::vector<RequestAttrSnapshot> attrs;
    uint64_t torn_skips = 0u;
    uint64_t wrap_drops = 0u;
};

struct DumpResult {
    bool ok = false;
    std::string error;
    std::string path;
    uint64_t events_written = 0u;
    uint64_t attrs_written = 0u;
    uint64_t wrap_drops = 0u;
    uint64_t torn_skips = 0u;
    uint64_t bytes_written = 0u;
};

// RAII lease for one process-lifetime pool ring (never frees ring memory on release).
class PoolRingLease {
public:
    PoolRingLease() noexcept = default;
    PoolRingLease(class WallRingRegistry* owner, int ring_idx) noexcept;
    ~PoolRingLease();

    PoolRingLease(const PoolRingLease&) = delete;
    PoolRingLease& operator=(const PoolRingLease&) = delete;
    PoolRingLease(PoolRingLease&& other) noexcept;
    PoolRingLease& operator=(PoolRingLease&& other) noexcept;

    int index() const noexcept { return ring_idx_; }
    bool valid() const noexcept { return owner_ != nullptr && ring_idx_ >= 0; }
    void release() noexcept;

private:
    WallRingRegistry* owner_ = nullptr;
    int ring_idx_ = -1;
};

class WallRingRegistry {
public:
    static WallRingRegistry& global();

    WallRingRegistry(
        std::size_t hot_count = kHotRingCount,
        std::size_t aux_count = kDefaultAuxRings,
        std::size_t hot_cap = kHotRingCap,
        std::size_t aux_cap = kAuxRingCap);
    ~WallRingRegistry();

    WallRingRegistry(const WallRingRegistry&) = delete;
    WallRingRegistry& operator=(const WallRingRegistry&) = delete;

    // Boot-relative 128-bit (ticks * tb.numer) / tb.denom (zero t0_ticks offset!).
    TimebaseInfo timebase_info() const noexcept { return tb_; }
    uint64_t ticks_to_ns(uint64_t ticks) const noexcept;
    uint64_t now_ns() const noexcept;

    // Dedicated queue-owned ring for retained serial Metal4 feedbackQueue (immune to GCD tid hops).
    SeparatedAtomicRing* feedback_queue_ring() noexcept;
    SeparatedAtomicRing* ring_at(std::size_t idx) noexcept;
    const SeparatedAtomicRing* ring_at(std::size_t idx) const noexcept;
    std::size_t ring_count() const noexcept { return rings_.size(); }

    // CAS freelist lease over aux pool rings (4..kMaxPoolRings-1).
    int acquire_pool_ring(std::size_t preferred_idx = kHotRingCount) noexcept;
    void release_pool_ring(int ring_idx) noexcept;
    PoolRingLease lease_thread_ring();

    // Hot-path recording APIs.
    bool record_event(
        int ring_idx,
        StageId stage,
        uint64_t req_id,
        uint64_t step_seq,
        uint32_t span_ns,
        uint32_t aux0 = 0u,
        uint32_t aux1 = 0u,
        uint16_t batch_size = 0u,
        uint16_t width_r = 0u,
        uint8_t flags = 0u,
        uint32_t aux2 = 0u,
        uint64_t extra_ns = 0u,
        uint64_t explicit_ts_ns = 0u) noexcept;

    bool record_gpu_feedback(
        uint64_t req_id,
        uint64_t step_seq,
        double gpu_start_s,
        double gpu_end_s,
        uint32_t commit_flags = 0u) noexcept;

    // Generation-tagged RequestAttrSlot[4096] CRUD (returns 64-bit handle (gen << 12) | slot_idx).
    uint64_t set_request_attr(
        std::size_t slot_idx,
        uint64_t first_ts_ns,
        uint64_t last_ts_ns,
        uint32_t prompt_tokens,
        uint32_t cached_tokens,
        uint32_t emitted_tokens,
        uint32_t flags,
        uint64_t model_tag_hash) noexcept;
    bool read_request_attr(uint64_t req_handle, RequestAttrSnapshot& out) const noexcept;
    bool release_request_attr(uint64_t req_handle) noexcept;

    // Snapshot & Hindsight retroactive .omlxtrace dumper.
    SnapshotResult snapshot_events(uint64_t since_ns = 0u, std::size_t max_per_ring = 0u) const;
    DumpResult dump_omlxtrace(
        const std::string& output_path,
        uint64_t since_ns = 0u,
        uint32_t trigger_code = 0u) const;

    // Memory pressure 0-tick listener (Darwin DISPATCH_SOURCE_TYPE_MEMORYPRESSURE).
    bool start_memory_pressure_monitor(std::function<void(uint32_t)> callback);
    void stop_memory_pressure_monitor();
    void dispatch_memory_pressure_callback() noexcept;
    bool memory_pressure_monitor_active() const noexcept;

    WallRingMemoryStats memory_stats() const noexcept;
    void reset_for_test() noexcept;

private:
    std::size_t hot_count_;
    std::size_t aux_count_;
    std::size_t hot_cap_;
    std::size_t aux_cap_;
    TimebaseInfo tb_{};
    std::vector<std::unique_ptr<SeparatedAtomicRing>> rings_;
    std::unique_ptr<RequestAttrSlot[]> attrs_;
    std::atomic<uint64_t> overflow_leases_{0};
    std::atomic<uint64_t> total_recorded_{0};

    // Guarded memory-pressure source lifecycle.
    mutable std::mutex mp_mu_;
    std::function<void(uint32_t)> mp_cb_;
    std::atomic<bool> mp_active_{false};
    void* mp_queue_ = nullptr;
    void* mp_source_ = nullptr;
};

}  // namespace omlx::wall_ring
