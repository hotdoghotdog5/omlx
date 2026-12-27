// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P6: Live Metal 4.1 MTL4Counters.h Implementation.
//
// Uses <Metal/MTL4Counters.h>, <Metal/MTL4CommandBuffer.h>, <Metal/MTL4CommandEncoder.h>,
// <Metal/MTL4ComputeCommandEncoder.h>, and <Metal/MTL4BufferRange.h>.
// Synchronizes GPU resolve strictly via id<MTLFence> (MTLStageDispatch -> MTLStageBlit)
// so Strict 1-CB remains intact (0 extra CBs, 0 extra CPU waits, 0 NSData allocations).
// When GPU resolve is disabled, wraps resolveCounterRange: inside @autoreleasepool to
// prevent per-cycle NSData leaks.

#import "up5_counter_heap.h"
#include "../spec/up5_spsc_telemetry.h"

#import <Foundation/Foundation.h>
#import <Metal/MTL4BufferRange.h>
#import <Metal/MTL4CommandBuffer.h>
#import <Metal/MTL4CommandEncoder.h>
#import <Metal/MTL4ComputeCommandEncoder.h>
#import <Metal/MTL4Counters.h>

#include <cstring>

namespace omlx::v41::up5 {

bool Up5CounterHeap::init(id<MTLDevice> device, bool prefer_gpu_resolve, std::string& error_out) {
    close();
    if (device == nil) {
        error_out = "Up5CounterHeap::init: device is nil";
        return false;
    }
    if (@available(macOS 26.0, *)) {
        const NSUInteger entry_sz = [device sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp];
        const uint64_t freq = [device queryTimestampFrequency];
        if (entry_sz < sizeof(MTL4TimestampHeapEntry) || entry_sz > 64u) {
            error_out = "Up5CounterHeap::init: unexpected sizeOfCounterHeapEntry=" +
                        std::to_string(static_cast<unsigned long long>(entry_sz));
            return false;
        }
        if (freq == 0ULL) {
            error_out = "Up5CounterHeap::init: queryTimestampFrequency returned 0";
            return false;
        }

        MTL4CounterHeapDescriptor* desc = [[MTL4CounterHeapDescriptor alloc] init];
        desc.type = MTL4CounterHeapTypeTimestamp;
        desc.count = kUp5CounterHeapTotalEntries;
        NSError* ns_err = nil;
        id<MTL4CounterHeap> heap = [device newCounterHeapWithDescriptor:desc error:&ns_err];
        if (heap == nil) {
            error_out = "Up5CounterHeap::init: newCounterHeapWithDescriptor failed";
            if (ns_err != nil && ns_err.localizedDescription != nil) {
                error_out += std::string(": ") + [ns_err.localizedDescription UTF8String];
            }
            return false;
        }
        heap.label = @"up5_p6_timestamp_heap";

        const uint64_t eb = static_cast<uint64_t>(entry_sz);
        const uint64_t sb = eb * static_cast<uint64_t>(kUp5TimestampsPerSlot);
        const uint64_t tb = sb * static_cast<uint64_t>(kUp5CounterHeapSlots);

        id<MTLFence> fence = nil;
        id<MTLBuffer> rbuf = nil;
        bool use_gpu = false;
        if (prefer_gpu_resolve) {
            fence = [device newFence];
            rbuf = [device newBufferWithLength:static_cast<NSUInteger>(tb)
                                       options:MTLResourceStorageModeShared |
                                               MTLResourceHazardTrackingModeUntracked];
            if (fence != nil && rbuf != nil) {
                fence.label = @"up5_p6_counter_resolve_fence";
                rbuf.label = @"up5_p6_counter_resolve_buf";
                if (rbuf.contents != nullptr) {
                    std::memset(rbuf.contents, 0, static_cast<size_t>(tb));
                }
                use_gpu = true;
            }
        }

        heap_ = heap;
        resolve_fence_ = fence;
        resolve_buf_ = rbuf;
        ticks_per_sec_ = freq;
        entry_bytes_ = eb;
        slot_bytes_ = sb;
        total_bytes_ = tb;
        gpu_resolve_active_ = use_gpu;
        quarantined_ = false;
        for (uint32_t s = 0u; s < kUp5CounterHeapSlots; ++s) {
            slot_written_mask_[s] = 0u;
        }
        ready_ = true;
        return true;
    }
    error_out = "Up5CounterHeap::init: Metal 4.1 MTL4CounterHeap requires macOS 26.0+";
    return false;
}

void Up5CounterHeap::record_timestamp(
    id<MTL4ComputeCommandEncoder> enc,
    uint32_t slot,
    uint32_t idx_in_slot) noexcept
{
    if (!ready_ || quarantined_ || enc == nil ||
        slot >= kUp5CounterHeapSlots || idx_in_slot >= kUp5TimestampsPerSlot) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        const MTL4TimestampGranularity gran = precise_granularity_
            ? MTL4TimestampGranularityPrecise
            : MTL4TimestampGranularityRelaxed;
        const NSUInteger heap_idx = static_cast<NSUInteger>(slot * kUp5TimestampsPerSlot + idx_in_slot);
        [enc writeTimestampWithGranularity:gran intoHeap:heap_ atIndex:heap_idx];
        slot_written_mask_[slot] |= static_cast<uint8_t>(1u << idx_in_slot);
    }
}

void Up5CounterHeap::encode_update_fence(
    id<MTL4ComputeCommandEncoder> enc,
    uint32_t slot) noexcept
{
    if (!ready_ || quarantined_ || !gpu_resolve_active_ || enc == nil ||
        slot >= kUp5CounterHeapSlots || slot_written_mask_[slot] == 0u) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        [enc updateFence:resolve_fence_ afterEncoderStages:MTLStageDispatch];
    }
}

void Up5CounterHeap::encode_resolve_slot(
    id<MTL4CommandBuffer> cb,
    uint32_t slot) noexcept
{
    if (!ready_ || quarantined_ || !gpu_resolve_active_ || cb == nil ||
        slot >= kUp5CounterHeapSlots || slot_written_mask_[slot] == 0u) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        const NSUInteger start_idx = static_cast<NSUInteger>(slot * kUp5TimestampsPerSlot);
        const uint64_t dst_off = static_cast<uint64_t>(slot) * slot_bytes_;
        const MTL4BufferRange dst_range =
            MTL4BufferRangeMake(static_cast<MTLGPUAddress>(resolve_buf_.gpuAddress + dst_off),
                                slot_bytes_);
        [cb resolveCounterHeap:heap_
                     withRange:NSMakeRange(start_idx, kUp5TimestampsPerSlot)
                    intoBuffer:dst_range
                     waitFence:resolve_fence_
                   updateFence:nil];
    }
}

bool Up5CounterHeap::read_slot_timing(uint32_t slot, Up5CounterSlotTiming& out) noexcept {
    out = Up5CounterSlotTiming{};
    if (!ready_ || quarantined_ || slot >= kUp5CounterHeapSlots) {
        return false;
    }
    const uint8_t mask = slot_written_mask_[slot];
    if (mask == 0u) {
        return false;
    }
    if (@available(macOS 26.0, *)) {
        uint64_t raw_ticks[kUp5TimestampsPerSlot]{};
        bool copied = false;
        if (gpu_resolve_active_ && resolve_buf_ != nil && resolve_buf_.contents != nullptr) {
            const uint8_t* src = static_cast<const uint8_t*>(resolve_buf_.contents) +
                                 static_cast<size_t>(slot) * static_cast<size_t>(slot_bytes_);
            for (uint32_t i = 0u; i < kUp5TimestampsPerSlot; ++i) {
                std::memcpy(&raw_ticks[i], src + size_t(i) * size_t(entry_bytes_), sizeof(uint64_t));
            }
            out.timing_src = kUp5TimingSrcMtl4CounterGpu;
            copied = true;
        } else {
            @autoreleasepool {
                const NSUInteger start_idx = static_cast<NSUInteger>(slot * kUp5TimestampsPerSlot);
                NSData* data = [heap_ resolveCounterRange:NSMakeRange(start_idx, kUp5TimestampsPerSlot)];
                const NSUInteger need = static_cast<NSUInteger>(kUp5TimestampsPerSlot * sizeof(MTL4TimestampHeapEntry));
                if (data != nil && data.length >= need && data.bytes != nullptr) {
                    const auto* entries = static_cast<const MTL4TimestampHeapEntry*>(data.bytes);
                    for (uint32_t i = 0u; i < kUp5TimestampsPerSlot; ++i) {
                        raw_ticks[i] = entries[i].timestamp;
                    }
                    out.timing_src = kUp5TimingSrcMtl4CounterCpu;
                    copied = true;
                }
            }
        }
        // Safe on CPU timeline strictly after shared_event wait returned for this slot.
        [heap_ invalidateCounterRange:NSMakeRange(static_cast<NSUInteger>(slot * kUp5TimestampsPerSlot),
                                                  kUp5TimestampsPerSlot)];
        slot_written_mask_[slot] = 0u;
        if (!copied) {
            return false;
        }
        out.verify_start_ticks = raw_ticks[kUp5TsVerifyStart];
        out.verify_end_ticks   = raw_ticks[kUp5TsVerifyEnd];
        out.draft_start_ticks  = raw_ticks[kUp5TsDraftStart];
        out.draft_end_ticks    = raw_ticks[kUp5TsDraftEnd];
        out.valid_mask = mask;
        if ((mask & ((1u << kUp5TsVerifyStart) | (1u << kUp5TsVerifyEnd))) ==
            ((1u << kUp5TsVerifyStart) | (1u << kUp5TsVerifyEnd))) {
            out.verify_us = up5_ticks_to_us_u32(out.verify_start_ticks, out.verify_end_ticks, ticks_per_sec_);
        }
        if ((mask & ((1u << kUp5TsDraftStart) | (1u << kUp5TsDraftEnd))) ==
            ((1u << kUp5TsDraftStart) | (1u << kUp5TsDraftEnd))) {
            out.draft_us = up5_ticks_to_us_u32(out.draft_start_ticks, out.draft_end_ticks, ticks_per_sec_);
        }
        return true;
    }
    return false;
}

void Up5CounterHeap::reset_slot_mask(uint32_t slot) noexcept {
    if (slot < kUp5CounterHeapSlots && !quarantined_) {
        slot_written_mask_[slot] = 0u;
    }
}

void Up5CounterHeap::disable_gpu_resolve() noexcept {
    gpu_resolve_active_ = false;
    if (!quarantined_) {
        // Safe to release fence & resolve buffer when not quarantined; keep heap_
        // alive so read_slot_timing() falls back to @autoreleasepool resolveCounterRange:.
        resolve_fence_ = nil;
        resolve_buf_ = nil;
    }
}

void Up5CounterHeap::close() noexcept {
    if (quarantined_) {
        // Keep Metal objects alive if a timed-out GPU CB may still reference them.
        ready_ = false;
        return;
    }
    heap_ = nil;
    resolve_fence_ = nil;
    resolve_buf_ = nil;
    ticks_per_sec_ = 0ULL;
    entry_bytes_ = 0ULL;
    slot_bytes_ = 0ULL;
    total_bytes_ = 0ULL;
    for (uint32_t s = 0u; s < kUp5CounterHeapSlots; ++s) {
        slot_written_mask_[s] = 0u;
    }
    ready_ = false;
    gpu_resolve_active_ = false;
}

} // namespace omlx::v41::up5
