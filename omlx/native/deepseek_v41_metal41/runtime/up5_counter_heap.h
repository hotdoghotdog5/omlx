// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P6: Live Metal 4.1 MTL4Counters.h Timestamp Wrapper.
//
// Allocates 4 x 8 B timestamps/slot x 3 descriptor slots = 96 B (queried dynamically via
// sizeOfCounterHeapEntry: + queryTimestampFrequency).
// Supports:
//   - GPU resolve inside Strict 1-CB via id<MTLFence> (MTLStageDispatch -> MTLStageBlit)
//   - CPU resolve via @autoreleasepool-wrapped resolveCounterRange: (zero NSData* leak!)
// Separates verify_us vs draft_us with ZERO added host syncs.

#pragma once

#include <cstdint>
#include <limits>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <Metal/MTL4Counters.h>
#endif

namespace omlx::v41::up5 {

inline constexpr uint32_t kUp5CounterHeapSlots        = 3u;
inline constexpr uint32_t kUp5TimestampsPerSlot       = 4u;
inline constexpr uint32_t kUp5CounterHeapTotalEntries = kUp5CounterHeapSlots * kUp5TimestampsPerSlot; // 12
inline constexpr uint32_t kUp5TsVerifyStart           = 0u;
inline constexpr uint32_t kUp5TsVerifyEnd             = 1u;
inline constexpr uint32_t kUp5TsDraftStart            = 2u;
inline constexpr uint32_t kUp5TsDraftEnd              = 3u;

struct Up5CounterSlotTiming {
    uint64_t verify_start_ticks = 0ULL;
    uint64_t verify_end_ticks   = 0ULL;
    uint64_t draft_start_ticks  = 0ULL;
    uint64_t draft_end_ticks    = 0ULL;
    uint32_t verify_us          = 0u;
    uint32_t draft_us           = 0u;
    uint8_t  valid_mask         = 0u; // bit i = timestamp i recorded in slot
    uint8_t  timing_src         = 0u; // kUp5TimingSrcMtl4CounterGpu or Cpu
    uint8_t  _pad0[6]{};
};

// Pure C++20 saturating tick-delta to microseconds helper (unit-testable without Metal).
inline uint32_t up5_ticks_to_us_u32(uint64_t t_start, uint64_t t_end, uint64_t freq_hz) noexcept {
    if (freq_hz == 0ULL || t_end <= t_start) {
        return 0u;
    }
    const uint64_t delta = t_end - t_start;
    const __uint128_t num = static_cast<__uint128_t>(delta) * 1000000ULL + (freq_hz / 2ULL);
    const __uint128_t us = num / static_cast<__uint128_t>(freq_hz);
    if (us > static_cast<__uint128_t>(std::numeric_limits<uint32_t>::max())) {
        return std::numeric_limits<uint32_t>::max();
    }
    return static_cast<uint32_t>(us);
}

class Up5CounterHeap {
public:
    Up5CounterHeap() = default;
    ~Up5CounterHeap() { close(); }

    Up5CounterHeap(const Up5CounterHeap&) = delete;
    Up5CounterHeap& operator=(const Up5CounterHeap&) = delete;

#ifdef __OBJC__
    bool init(id<MTLDevice> device, bool prefer_gpu_resolve, std::string& error_out);
    id<MTLBuffer> resolve_buffer() const noexcept { return resolve_buf_; }

    void record_timestamp(
        id<MTL4ComputeCommandEncoder> enc,
        uint32_t slot,
        uint32_t idx_in_slot) noexcept;

    // Strict 1-CB GPU resolve pair (called around [handle.enc endEncoding]):
    //   1) encode_update_fence(enc, slot) BEFORE [enc endEncoding]
    //   2) encode_resolve_slot(cb, slot)  BETWEEN [enc endEncoding] and [cb endCommandBuffer]
    void encode_update_fence(id<MTL4ComputeCommandEncoder> enc, uint32_t slot) noexcept;
    void encode_resolve_slot(id<MTL4CommandBuffer> cb, uint32_t slot) noexcept;
#endif

    // Called strictly AFTER shared_event wait succeeds for `slot` (0 added host syncs).
    bool read_slot_timing(uint32_t slot, Up5CounterSlotTiming& out) noexcept;

    // Clears recorded mask when a CB is aborted prior to commit (never on timeout quarantine).
    void reset_slot_mask(uint32_t slot) noexcept;

    // Pin live Metal objects on GPU wait timeout instead of freeing in-flight storage.
    void quarantine_on_timeout() noexcept { quarantined_ = true; }
    // Fail closed to @autoreleasepool CPU resolveCounterRange: if Set 24 residency attachment fails.
    void disable_gpu_resolve() noexcept;
    void set_precise_granularity(bool precise) noexcept { precise_granularity_ = precise; }
    void close() noexcept;

    bool     is_ready() const noexcept { return ready_; }
    bool     gpu_resolve_active() const noexcept { return gpu_resolve_active_; }
    bool     is_quarantined() const noexcept { return quarantined_; }
    uint64_t timestamp_frequency_hz() const noexcept { return ticks_per_sec_; }
    uint64_t entry_bytes() const noexcept { return entry_bytes_; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }

private:
#ifdef __OBJC__
    id<MTL4CounterHeap> heap_ = nil;
    id<MTLFence>        resolve_fence_ = nil;
    id<MTLBuffer>       resolve_buf_ = nil;
#endif
    uint64_t ticks_per_sec_ = 0ULL;
    uint64_t entry_bytes_   = 0ULL;
    uint64_t slot_bytes_    = 0ULL;
    uint64_t total_bytes_   = 0ULL;
    uint8_t  slot_written_mask_[kUp5CounterHeapSlots]{};
    bool     ready_               = false;
    bool     gpu_resolve_active_  = false;
    bool     precise_granularity_ = false;
    bool     quarantined_         = false;
    [[maybe_unused]] uint8_t _pad0[1]{};
};

} // namespace omlx::v41::up5
