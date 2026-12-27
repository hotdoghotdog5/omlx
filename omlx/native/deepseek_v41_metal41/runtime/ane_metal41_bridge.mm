// SPDX-License-Identifier: MIT
// Campaign UP-1 (UP1-P14 / UP1-D2-SYNC):
// Zero-CPU-Sync Metal 4.1 <-> Dual-ANE 4-slot shared planar IOSurface ring bridge.
// Compiled strictly with -std=c++20 -O3 -fobjc-arc -fobjc-arc-exceptions -Wall -Wextra -Werror.

#import "ane_metal41_bridge.h"

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

// Typed Objective-C category declarations for private ANE/IOSurface selectors so ARC
// has exact ownership semantics (ZERO raw objc_msgSend alloc+init UB!).
@interface NSObject (V41AnePrivateBridge)
- (id)IOSurfaceSharedEvent;
- (mach_port_t)eventPort;
- (instancetype)initWithMachPort:(mach_port_t)port;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)eventType;
+ (id)signalEventWithValue:(uint64_t)value
               symbolIndex:(uint32_t)symbolIndex
                 eventType:(uint64_t)eventType
               sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray*)signals waitEvents:(NSArray*)waits;
+ (id)requestWithInputs:(NSArray*)inputs
           inputIndices:(NSArray*)inputIndices
                outputs:(NSArray*)outputs
          outputIndices:(NSArray*)outputIndices
          weightsBuffer:(id)weightsBuffer
              perfStats:(id)perfStats
         procedureIndex:(NSNumber*)procedureIndex;
+ (id)requestWithInputs:(NSArray*)inputs
           inputIndices:(NSArray*)inputIndices
                outputs:(NSArray*)outputs
          outputIndices:(NSArray*)outputIndices
          weightsBuffer:(id)weightsBuffer
              perfStats:(id)perfStats
         procedureIndex:(NSNumber*)procedureIndex
           sharedEvents:(id)sharedEvents
      transactionHandle:(NSNumber*)transactionHandle;
- (void)setCompletionHandler:(void (^)(BOOL success, NSError* error))handler;
- (BOOL)mapIOSurfacesWithModel:(id)model
                       request:(id)request
                cacheInference:(BOOL)cacheInference
                         error:(NSError**)error;
- (void)unmapIOSurfacesWithModel:(id)model request:(id)request;
- (BOOL)doEvaluateDirectWithModel:(id)model
                          options:(NSDictionary*)options
                          request:(id)request
                              qos:(unsigned int)qos
                            error:(NSError**)error;
@end

namespace v41::ane {

AneRamAdmissionResult check_ane_ram_admission(const AneRamAdmissionInput& in) {
    AneRamAdmissionResult res{};
    if (!std::isfinite(in.base_wired_gib) || !std::isfinite(in.sam_reserve_gib) ||
        !std::isfinite(in.ring_gib) || !std::isfinite(in.extra_ane_gib) ||
        !std::isfinite(in.vit_aned_fp16_gib)) {
        res.admitted = false;
        res.reason = "Non-finite RAM admission input";
        return res;
    }
    if (in.base_wired_gib < 0.0 || in.ring_gib < 0.0 ||
        in.extra_ane_gib < 0.0 || in.vit_aned_fp16_gib < 0.0) {
        res.admitted = false;
        res.reason = "Negative RAM charge rejected (base_wired/ring/extra_ane/vit_aned_fp16 must be >= 0)";
        return res;
    }
    if (in.sam_reserve_gib < kSamReserveGiB) {
        std::ostringstream oss;
        oss << "sam_reserve_gib " << in.sam_reserve_gib << " GiB < " << kSamReserveGiB << " GiB hard floor";
        res.admitted = false;
        res.reason = oss.str();
        return res;
    }
    if (!in.np3_mode1_active) {
        const double no_mode1_wired = in.base_wired_gib + kNoMode1Set24DeltaGiB + in.ring_gib +
                                      in.extra_ane_gib + in.vit_aned_fp16_gib;
        res.total_wired_gib = no_mode1_wired;
        res.avail_plus_vis_gib = kBudgetAfterVisGiB - in.sam_reserve_gib - no_mode1_wired;
        res.admitted = false;
        res.reason = "NP-3 MODE1 must be active on all P>=1 before ANE admission (otherwise Set 24 grows +5.1244 GiB)";
        return res;
    }
    if (in.extra_residency_sets != 0u) {
        res.admitted = false;
        res.reason = "UP1-D2-SYNC requires +0 new MTLResidencySets (must reuse Set 24 within kV3ResidencyActiveSets=24)";
        return res;
    }
    if (in.dma_map_slots > kMaxDmaMapSlotsTotal) {
        res.admitted = false;
        res.reason = "ANE DMA map slots exceed <= 8/24 safety cap";
        return res;
    }
    const double total = in.base_wired_gib + in.ring_gib + in.extra_ane_gib + in.vit_aned_fp16_gib;
    const double avail = kBudgetAfterVisGiB - in.sam_reserve_gib - total;
    res.total_wired_gib = total;
    res.avail_plus_vis_gib = avail;
    if (!std::isfinite(total) || !std::isfinite(avail)) {
        res.admitted = false;
        res.reason = "Non-finite RAM admission input";
        return res;
    }
    if (total > kIogpuWiredLimitGiB) {
        res.admitted = false;
        res.reason = "Total wired RAM exceeds iogpu.wired_limit_mb (486.3994 GiB)";
        return res;
    }
    if (avail < kMinAvailPlusVisGiB) {
        std::ostringstream oss;
        oss << "avail_+vis " << avail << " GiB < " << kMinAvailPlusVisGiB << " GiB hard floor";
        res.admitted = false;
        res.reason = oss.str();
        return res;
    }
    res.admitted = true;
    res.reason = "OK";
    return res;
}

namespace {

struct AneSymbols {
    void* handle = nullptr;
    Class cls_req = nil;
    Class cls_surf_obj = nil;
    Class cls_shared_events = nil;
    Class cls_wait_ev = nil;
    Class cls_sig_ev = nil;
    Class cls_iosurf_ev = nil;
    NSString* kDisableIOFences = nil;
    NSString* kEnableFWToFW = nil;
    NSString* kEnableLateLatch = nil;
    NSString* kSkipPrepare = nil;

    bool init() {
        if (!handle) {
            handle = dlopen(
                "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/Versions/A/AppleNeuralEngine",
                RTLD_NOW | RTLD_LOCAL);
            if (!handle) {
                handle = dlopen(
                    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
                    RTLD_NOW | RTLD_LOCAL);
            }
        }
        if (!handle) return false;
        cls_req = NSClassFromString(@"_ANERequest");
        cls_surf_obj = NSClassFromString(@"_ANEIOSurfaceObject");
        cls_shared_events = NSClassFromString(@"_ANESharedEvents");
        cls_wait_ev = NSClassFromString(@"_ANESharedWaitEvent");
        cls_sig_ev = NSClassFromString(@"_ANESharedSignalEvent");
        cls_iosurf_ev = NSClassFromString(@"IOSurfaceSharedEvent");
        auto load_str = [&](const char* sym) -> NSString* {
            void* p = dlsym(handle, sym);
            return p ? *reinterpret_cast<NSString* __unsafe_unretained*>(p) : nil;
        };
        kDisableIOFences = load_str("kANEFDisableIOFencesUseSharedEventsKey");
        kEnableFWToFW = load_str("kANEFEnableFWToFWSignal");
        kEnableLateLatch = load_str("kANEFEnableLateLatchKey");
        kSkipPrepare = load_str("kANEFSkipPreparePhaseKey");
        return cls_req != nil && cls_surf_obj != nil;
    }
};

IOSurfaceRef create_planar_fp16_surface(uint32_t channels, uint32_t seq_len) {
    const size_t row_bytes = ((static_cast<size_t>(seq_len) * 2u + 63u) & ~static_cast<size_t>(63u));
    const size_t raw_bytes = static_cast<size_t>(channels) * row_bytes;
    const size_t alloc_bytes = std::max<size_t>(16384u, (raw_bytes + 16383u) & ~static_cast<size_t>(16383u));
    NSDictionary* props = @{
        (__bridge id)kIOSurfaceWidth : @(seq_len),
        (__bridge id)kIOSurfaceHeight : @(channels),
        (__bridge id)kIOSurfaceBytesPerElement : @2,
        (__bridge id)kIOSurfaceBytesPerRow : @(row_bytes),
        (__bridge id)kIOSurfaceAllocSize : @(alloc_bytes),
        (__bridge id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

id<MTLBuffer> wrap_surface_public(id<MTLDevice> dev, IOSurfaceRef surf) {
    if (dev == nil || surf == nullptr) return nil;
    void* base = IOSurfaceGetBaseAddress(surf);
    const size_t len = IOSurfaceGetAllocSize(surf);
    if (base == nullptr || len == 0u) return nil;
    const MTLResourceOptions opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    return [dev newBufferWithBytesNoCopy:base length:len options:opts deallocator:nil];
}

id bridge_event_arc(const AneSymbols& sym,
                    id<MTLSharedEvent> mtl_ev,
                    MTLSharedEventHandle* __strong* retained_handle) {
    if (retained_handle) *retained_handle = nil;
    if (mtl_ev == nil || sym.cls_iosurf_ev == nil) return nil;
    if ([mtl_ev respondsToSelector:@selector(IOSurfaceSharedEvent)]) {
        id mtl_obj = mtl_ev;
        id direct = [mtl_obj IOSurfaceSharedEvent];
        if (direct != nil && [direct isKindOfClass:sym.cls_iosurf_ev]) {
            return direct;
        }
    }
    MTLSharedEventHandle* h = [mtl_ev newSharedEventHandle];
    if (h != nil && [h respondsToSelector:@selector(eventPort)]) {
        mach_port_t port = [h eventPort];
        id bridged = [[sym.cls_iosurf_ev alloc] initWithMachPort:port];
        if (bridged != nil) {
            if (retained_handle) *retained_handle = h;
            return bridged;
        }
    }
    return nil;
}

struct RingSlot {
    IOSurfaceRef in_surf = nullptr;
    id in_obj = nil;
    id<MTLBuffer> in_buf = nil;

    IOSurfaceRef out_surf[2] = {nullptr, nullptr};
    id out_obj[2] = {nil, nil};
    id<MTLBuffer> out_buf[2] = {nil, nil};

    id<MTLSharedEvent> ev_g2a = nil;
    id<MTLSharedEvent> ev_a2g = nil;
    id ios_g2a = nil;
    id ios_a2g = nil;
    MTLSharedEventHandle* h_g2a = nil;
    MTLSharedEventHandle* h_a2g = nil;

    id mapped_client[2] = {nil, nil};
    id mapped_model[2] = {nil, nil};
    id mapped_req[2] = {nil, nil};
    bool dma_mapped[2] = {false, false};
    uint64_t bytes = 0ULL;
};

} // namespace

struct AneMetal41Bridge::Impl {
    AneSymbols sym{};
    AneRingConfig cfg{};
    std::vector<RingSlot> slots;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<uint64_t> in_flight{0};
    std::atomic<bool> quarantined{false};
    std::atomic<bool> cpu_wait_fallback{false};
    std::atomic<uint32_t> mapped_slots{0};
    uint64_t total_bytes = 0ULL;
    bool initialized = false;

    NSDictionary* build_opts(uint32_t die_idx, bool include_hw_sync) const {
        const int inst = (die_idx == 0u) ? 1 : 2;
        NSMutableDictionary* d = [NSMutableDictionary dictionaryWithDictionary:@{
            @"kANEFProcedureVariantHint" : @1,
            @"kANEFAneInstanceHint" : @(inst),
        }];
        if (include_hw_sync) {
            if (sym.kDisableIOFences != nil) {
                d[sym.kDisableIOFences] = @(cfg.sync_opts.disable_io_fences_use_shared_events);
            }
            if (sym.kEnableFWToFW != nil) {
                d[sym.kEnableFWToFW] = @(cfg.sync_opts.enable_fw_to_fw_signal);
            }
            if (sym.kEnableLateLatch != nil) {
                d[sym.kEnableLateLatch] = @(cfg.sync_opts.enable_late_latch);
            }
            if (sym.kSkipPrepare != nil && cfg.sync_opts.skip_prepare_phase) {
                d[sym.kSkipPrepare] = @YES;
            }
        }
        return d;
    }

    void release_slot_resources(RingSlot& s) {
        for (int d = 0; d < 2; ++d) {
            if (s.dma_mapped[d] && s.mapped_client[d] != nil &&
                s.mapped_model[d] != nil && s.mapped_req[d] != nil) {
                if ([s.mapped_client[d] respondsToSelector:@selector(unmapIOSurfacesWithModel:request:)]) {
                    [s.mapped_client[d] unmapIOSurfacesWithModel:s.mapped_model[d] request:s.mapped_req[d]];
                }
                mapped_slots.fetch_sub(1u, std::memory_order_acq_rel);
                s.dma_mapped[d] = false;
            }
            s.mapped_req[d] = nil;
            s.mapped_model[d] = nil;
            s.mapped_client[d] = nil;
        }
        s.in_buf = nil;
        s.in_obj = nil;
        if (s.in_surf != nullptr) {
            IOSurfaceDecrementUseCount(s.in_surf);
            CFRelease(s.in_surf);
            s.in_surf = nullptr;
        }
        for (int d = 0; d < 2; ++d) {
            s.out_buf[d] = nil;
            s.out_obj[d] = nil;
            if (s.out_surf[d] != nullptr) {
                IOSurfaceDecrementUseCount(s.out_surf[d]);
                CFRelease(s.out_surf[d]);
                s.out_surf[d] = nullptr;
            }
        }
        s.ios_g2a = nil;
        s.ios_a2g = nil;
        s.h_g2a = nil;
        s.h_a2g = nil;
        s.ev_g2a = nil;
        s.ev_a2g = nil;
    }

    void cleanup_all_unlocked() {
        for (auto& s : slots) {
            release_slot_resources(s);
        }
        slots.clear();
        total_bytes = 0ULL;
        initialized = false;
    }
};

AneMetal41Bridge::AneMetal41Bridge() : impl_(std::make_unique<Impl>()) {}

AneMetal41Bridge::~AneMetal41Bridge() {
    shutdown();
}

bool AneMetal41Bridge::init(id<MTLDevice> device, const AneRingConfig& cfg, std::string& error_out) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->initialized) {
        error_out = "AneMetal41Bridge already initialized";
        return false;
    }
    if (device == nil) {
        error_out = "MTLDevice is nil";
        return false;
    }
    if (cfg.num_slots == 0u || cfg.num_slots > kDefaultRingSlots) {
        error_out = "num_slots must be in [1..4]";
        return false;
    }
    if (cfg.in_channels == 0u || cfg.out_channels == 0u ||
        cfg.seq_len < 32u || (cfg.seq_len % 32u) != 0u) {
        error_out = "seq_len must be >= 32 and a multiple of 32 (ANE 0x1D law)";
        return false;
    }
    const auto ram_res = check_ane_ram_admission(cfg.ram_input);
    if (!ram_res.admitted) {
        error_out = "ANE RAM admission rejected: " + ram_res.reason;
        return false;
    }
    if (!impl_->sym.init()) {
        error_out = "Failed to resolve private AppleNeuralEngine.framework classes";
        return false;
    }

    impl_->cfg = cfg;
    impl_->slots.reserve(cfg.num_slots);
    const int n_dies = cfg.dual_die ? 2 : 1;

    for (uint32_t i = 0u; i < cfg.num_slots; ++i) {
        RingSlot s{};
        s.in_surf = create_planar_fp16_surface(cfg.in_channels, cfg.seq_len);
        if (s.in_surf == nullptr) {
            impl_->cleanup_all_unlocked();
            error_out = "Failed to create shared input planar IOSurface";
            return false;
        }
        IOSurfaceIncrementUseCount(s.in_surf);
        s.in_obj = [impl_->sym.cls_surf_obj objectWithIOSurface:s.in_surf];
        s.in_buf = wrap_surface_public(device, s.in_surf);
        if (s.in_obj == nil || s.in_buf == nil || s.in_buf.gpuAddress == 0ULL) {
            impl_->release_slot_resources(s);
            impl_->cleanup_all_unlocked();
            error_out = "Failed to wrap shared input IOSurface via public newBufferWithBytesNoCopy:";
            return false;
        }
        s.bytes += static_cast<uint64_t>(s.in_buf.length);

        for (int d = 0; d < n_dies; ++d) {
            s.out_surf[d] = create_planar_fp16_surface(cfg.out_channels, cfg.seq_len);
            if (s.out_surf[d] == nullptr) {
                impl_->release_slot_resources(s);
                impl_->cleanup_all_unlocked();
                error_out = "Failed to create output planar IOSurface";
                return false;
            }
            IOSurfaceIncrementUseCount(s.out_surf[d]);
            s.out_obj[d] = [impl_->sym.cls_surf_obj objectWithIOSurface:s.out_surf[d]];
            s.out_buf[d] = wrap_surface_public(device, s.out_surf[d]);
            if (s.out_obj[d] == nil || s.out_buf[d] == nil || s.out_buf[d].gpuAddress == 0ULL) {
                impl_->release_slot_resources(s);
                impl_->cleanup_all_unlocked();
                error_out = "Failed to wrap output IOSurface via public newBufferWithBytesNoCopy:";
                return false;
            }
            s.bytes += static_cast<uint64_t>(s.out_buf[d].length);
        }

        s.ev_g2a = [device newSharedEvent];
        s.ev_a2g = [device newSharedEvent];
        if (s.ev_g2a == nil || s.ev_a2g == nil) {
            impl_->release_slot_resources(s);
            impl_->cleanup_all_unlocked();
            error_out = "Failed to allocate MTLSharedEvent pair for ANE ring slot";
            return false;
        }
        MTLSharedEventHandle* hg = nil;
        MTLSharedEventHandle* ha = nil;
        s.ios_g2a = bridge_event_arc(impl_->sym, s.ev_g2a, &hg);
        s.ios_a2g = bridge_event_arc(impl_->sym, s.ev_a2g, &ha);
        s.h_g2a = hg;
        s.h_a2g = ha;
        if (s.ios_g2a == nil || s.ios_a2g == nil) {
            impl_->release_slot_resources(s);
            impl_->cleanup_all_unlocked();
            error_out = "Failed to bridge MTLSharedEvent to IOSurfaceSharedEvent for ANE ring slot";
            return false;
        }

        impl_->total_bytes += s.bytes;
        impl_->slots.push_back(std::move(s));
    }

    impl_->initialized = true;
    return true;
}

std::vector<id<MTLBuffer>> AneMetal41Bridge::ring_buffers() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<id<MTLBuffer>> out;
    out.reserve(impl_->slots.size() * 3u);
    for (const auto& s : impl_->slots) {
        if (s.in_buf != nil) out.push_back(s.in_buf);
        if (s.out_buf[0] != nil) out.push_back(s.out_buf[0]);
        if (s.out_buf[1] != nil) out.push_back(s.out_buf[1]);
    }
    return out;
}

id<MTLBuffer> AneMetal41Bridge::slot_input_buffer(uint32_t slot) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return (slot < impl_->slots.size()) ? impl_->slots[slot].in_buf : nil;
}

id<MTLBuffer> AneMetal41Bridge::slot_output_buffer(uint32_t slot, uint32_t die_idx) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (slot >= impl_->slots.size() || die_idx >= 2u) return nil;
    return impl_->slots[slot].out_buf[die_idx];
}

id<MTLSharedEvent> AneMetal41Bridge::slot_g2a_event(uint32_t slot) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return (slot < impl_->slots.size()) ? impl_->slots[slot].ev_g2a : nil;
}

id<MTLSharedEvent> AneMetal41Bridge::slot_a2g_event(uint32_t slot) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return (slot < impl_->slots.size()) ? impl_->slots[slot].ev_a2g : nil;
}

bool AneMetal41Bridge::submit_slot(
    uint32_t slot,
    uint32_t die_idx,
    id raw_model,
    id ane_client,
    uint64_t wait_val,
    uint64_t signal_val,
    bool use_shared_events,
    std::string& error_out) {
    if (impl_->quarantined.load(std::memory_order_acquire)) {
        error_out = "AneMetal41Bridge is quarantined after prior DMA timeout";
        return false;
    }
    if (raw_model == nil || ane_client == nil) {
        error_out = "raw_model or ane_client is nil";
        return false;
    }

    id in_obj = nil;
    id out_obj = nil;
    id ios_g2a = nil;
    id ios_a2g = nil;
    id<MTLSharedEvent> ev_g2a = nil;
    id<MTLSharedEvent> ev_a2g = nil;
    id reused_mapped_req = nil;
    NSDictionary* opts = nil;
    bool can_hw_sync = false;
    uint32_t timeout_ms = kDefaultWatchdogMs;

    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (!impl_->initialized) {
            error_out = "AneMetal41Bridge not initialized";
            return false;
        }
        if (impl_->quarantined.load(std::memory_order_acquire)) {
            error_out = "AneMetal41Bridge is quarantined after prior DMA timeout";
            return false;
        }
        if (slot >= impl_->slots.size() || die_idx >= (impl_->cfg.dual_die ? 2u : 1u)) {
            error_out = "Invalid ring slot or die index";
            return false;
        }

        RingSlot& s = impl_->slots[slot];
        if (s.in_obj == nil || s.out_obj[die_idx] == nil) {
            error_out = "Ring slot IOSurface object is nil";
            return false;
        }

        in_obj = s.in_obj;
        out_obj = s.out_obj[die_idx];
        ios_g2a = s.ios_g2a;
        ios_a2g = s.ios_a2g;
        ev_g2a = s.ev_g2a;
        ev_a2g = s.ev_a2g;

        can_hw_sync =
            use_shared_events && !impl_->cpu_wait_fallback.load(std::memory_order_acquire) &&
            impl_->sym.cls_shared_events != nil && impl_->sym.cls_wait_ev != nil &&
            impl_->sym.cls_sig_ev != nil && ios_g2a != nil && ios_a2g != nil;

        // Optionally pre-map per-die DMA surfaces bounded to <= 8/24 daemon slots.
        if (!s.dma_mapped[die_idx] &&
            [ane_client respondsToSelector:@selector(mapIOSurfacesWithModel:request:cacheInference:error:)]) {
            uint32_t cur = impl_->mapped_slots.load(std::memory_order_relaxed);
            if (cur < kMaxDmaMapSlotsTotal &&
                impl_->mapped_slots.compare_exchange_strong(cur, cur + 1u, std::memory_order_acq_rel)) {
                id plain_req = [impl_->sym.cls_req requestWithInputs:@[in_obj]
                                                       inputIndices:@[@0]
                                                            outputs:@[out_obj]
                                                      outputIndices:@[@0]
                                                      weightsBuffer:nil
                                                          perfStats:nil
                                                     procedureIndex:@0];
                NSError* map_err = nil;
                if (plain_req != nil &&
                    [ane_client mapIOSurfacesWithModel:raw_model request:plain_req cacheInference:YES error:&map_err]) {
                    s.dma_mapped[die_idx] = true;
                    s.mapped_client[die_idx] = ane_client;
                    s.mapped_model[die_idx] = raw_model;
                    s.mapped_req[die_idx] = plain_req;
                } else {
                    impl_->mapped_slots.fetch_sub(1u, std::memory_order_acq_rel);
                }
            }
        }

        // Reuse the pre-mapped per-die request when it matches the active model/client.
        if (s.dma_mapped[die_idx] && s.mapped_model[die_idx] == raw_model &&
            s.mapped_client[die_idx] == ane_client) {
            reused_mapped_req = s.mapped_req[die_idx];
        }
        opts = impl_->build_opts(die_idx, can_hw_sync);
        timeout_ms = std::max<uint32_t>(1u, impl_->cfg.sync_opts.watchdog_timeout_ms);
        // Reserve in_flight BEFORE releasing impl_->mu so drain_ane_dma() /
        // shutdown() can never unmap IOSurfaces while submit_slot() builds
        // _ANERequest or waits on ev_g2a (closes TOCTOU UAF race).
        impl_->in_flight.fetch_add(1ULL, std::memory_order_acq_rel);
    }

    struct InFlightGuard {
        Impl* impl;
        bool active = true;
        ~InFlightGuard() {
            if (active && impl != nullptr) {
                impl->in_flight.fetch_sub(1ULL, std::memory_order_acq_rel);
                impl->cv.notify_all();
            }
        }
    } in_flight_guard{impl_.get(), true};

    id req = nil;
    // Mandatory retained completionHandler on _ANESharedEvents requests (macOS 26.6.2+ fix).
    void (^retained_cb)(BOOL, NSError*) = ^(BOOL ok_cb, NSError* err_cb) {
        (void)ok_cb;
        (void)err_cb;
    };

    if (can_hw_sync) {
        id wait_ev = [impl_->sym.cls_wait_ev waitEventWithValue:wait_val sharedEvent:ios_g2a eventType:0ULL];
        id sig_ev = [impl_->sym.cls_sig_ev signalEventWithValue:signal_val
                                                    symbolIndex:0u
                                                      eventType:0ULL
                                                    sharedEvent:ios_a2g];
        id se = (wait_ev != nil && sig_ev != nil)
                    ? [impl_->sym.cls_shared_events sharedEventsWithSignalEvents:@[sig_ev] waitEvents:@[wait_ev]]
                    : nil;
        if (se != nil) {
            req = [impl_->sym.cls_req requestWithInputs:@[in_obj]
                                           inputIndices:@[@0]
                                                outputs:@[out_obj]
                                          outputIndices:@[@0]
                                          weightsBuffer:nil
                                              perfStats:nil
                                         procedureIndex:@0
                                           sharedEvents:se
                                      transactionHandle:@(signal_val)];
            if (req != nil && [req respondsToSelector:@selector(setCompletionHandler:)]) {
                [req setCompletionHandler:retained_cb];
            }
        }
    }

    if (req == nil) {
        if (reused_mapped_req != nil) {
            req = reused_mapped_req;
        } else {
            req = [impl_->sym.cls_req requestWithInputs:@[in_obj]
                                           inputIndices:@[@0]
                                                outputs:@[out_obj]
                                          outputIndices:@[@0]
                                          weightsBuffer:nil
                                              perfStats:nil
                                         procedureIndex:@0];
        }
    }
    if (req == nil) {
        error_out = "Failed to construct _ANERequest";
        return false;
    }

    if (![ane_client respondsToSelector:@selector(doEvaluateDirectWithModel:options:request:qos:error:)]) {
        error_out = "doEvaluateDirectWithModel:options:request:qos:error: unavailable";
        return false;
    }

    if (!can_hw_sync) {
        // CPU-wait fallback path: wait for GPU producer signal before ANE dispatch.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (ev_g2a.signaledValue < wait_val) {
            if (std::chrono::steady_clock::now() >= deadline) {
                error_out = "CPU-wait fallback timed out waiting for ev_g2a";
                return false;
            }
            std::this_thread::yield();
        }
    }

    NSError* eval_err = nil;
    BOOL ok = [ane_client doEvaluateDirectWithModel:raw_model
                                            options:opts
                                            request:req
                                                qos:21
                                              error:&eval_err];
    if (!ok) {
        if (can_hw_sync) {
            impl_->cpu_wait_fallback.store(true, std::memory_order_release);
        }
        const char* desc = (eval_err != nil && eval_err.localizedDescription != nil)
                               ? eval_err.localizedDescription.UTF8String
                               : nullptr;
        error_out = desc ? std::string(desc) : "doEvaluateDirectWithModel failed";
        return false;
    }

    if (can_hw_sync) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (ev_a2g.signaledValue < signal_val) {
            if (std::chrono::steady_clock::now() >= deadline) {
                impl_->quarantined.store(true, std::memory_order_release);
                impl_->cpu_wait_fallback.store(true, std::memory_order_release);
                // Keep in_flight elevated: ANE DMA may still touch slot IOSurfaces.
                in_flight_guard.active = false;
                error_out = "ANE shared-event wait hit watchdog; quarantining slot resources";
                return false;
            }
            std::this_thread::yield();
        }
    } else {
        ev_a2g.signaledValue = signal_val;
    }

    return true;
}

bool AneMetal41Bridge::drain_ane_dma(uint64_t timeout_ms, std::string& error_out) {
    std::unique_lock<std::mutex> lock(impl_->mu);
    if (!impl_->initialized) {
        return true;
    }
    if (impl_->quarantined.load(std::memory_order_acquire)) {
        error_out = "ANE DMA bridge is quarantined after timeout";
        return false;
    }
    const bool settled = impl_->cv.wait_for(
        lock, std::chrono::milliseconds(timeout_ms),
        [this] { return impl_->in_flight.load(std::memory_order_acquire) == 0ULL; });
    if (!settled) {
        impl_->quarantined.store(true, std::memory_order_release);
        error_out = "ANE DMA drain timed out; refusing destructive Set 24 teardown";
    }
    return settled;
}

bool AneMetal41Bridge::is_initialized() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->initialized;
}
bool AneMetal41Bridge::is_quarantined() const { return impl_->quarantined.load(std::memory_order_acquire); }
bool AneMetal41Bridge::fallback_to_cpu_wait() const { return impl_->cpu_wait_fallback.load(std::memory_order_acquire); }
uint32_t AneMetal41Bridge::num_slots() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return static_cast<uint32_t>(impl_->slots.size());
}
uint32_t AneMetal41Bridge::mapped_dma_slots() const { return impl_->mapped_slots.load(std::memory_order_relaxed); }
uint64_t AneMetal41Bridge::total_ring_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->total_bytes;
}
uint64_t AneMetal41Bridge::in_flight_count() const { return impl_->in_flight.load(std::memory_order_acquire); }
AneSyncOptions AneMetal41Bridge::sync_options() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cfg.sync_opts;
}
void AneMetal41Bridge::set_sync_options(const AneSyncOptions& opts) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->cfg.sync_opts = opts;
}

void AneMetal41Bridge::shutdown() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->initialized) return;
    if (impl_->quarantined.load(std::memory_order_acquire) ||
        impl_->in_flight.load(std::memory_order_acquire) != 0ULL) {
        // NEVER CFRelease / unmap IOSurfaces while ANE DMA may still be active.
        impl_->quarantined.store(true, std::memory_order_release);
        return;
    }
    impl_->cleanup_all_unlocked();
}

} // namespace v41::ane
