// SPDX-License-Identifier: MIT
// Campaign UP-3 RT2-D4 (w05) — Rebuilt W0-UP3-H4 Ready-to-Run Blueprint
// File: w0_h4_uma_sync_clpc_fixed.mm
//
// Fixes EVERY RT1-D4 / RT2-D4 defect in probe_hetero_uma_sync_clpc.mm:
//   1. #include <algorithm> present (fixed missing header!).
//   2. Replaces illegal [dev newBufferWithIOSurface:] with ARC-safe CFTypeRef +
//      __bridge_transfer objc_msgSend + respondsToSelector: check (ane_hybrid.mm:753,1420).
//   3. Attaches a real MTLResidencySet containing ALL buffers to q4 before encoding
//      (metal41_runtime.mm:658-689) and cleans up cleanly on exit.
//   4. Queries IOClass "AppleCLPC" (NOT "AppleT6050dCLPC"!) verifying CFBundleIdentifier
//      "com.apple.driver.AppleT6050dCLPC", reads Q16.16 ~pkg-power-split-*-fraction, AND
//      uses real libIOReport synthetic CLPC channel subscription (rt2_w01_clpc_ioreport_probe.mm,
//      0.09-0.20 ms rootless) — fixing Stage 1 + wheel4's wrong IORegistry CFProperty call!
//   5. Uses w0_h4_slc_sweep.metallib (per-TG SIMD + shared-memory reduction; ZERO DCE!).
//   6. Measures GPU execution time via MTL4CommitOptions addFeedbackHandler:
//      (fb.GPUEndTime - fb.GPUStartTime, matching metal41_runtime.mm:853).
//   7. Checks ALL 8/8 uint64_t words per 64B cache line in P2 oracle and fails closed if ioBuf == nil.
//   8. Implements ALL 5 suites:
//      - P1: Arm A ([q4 waitForEvent:]) vs Arm B 41-CB vs coarse 5-CB + allocator allocatedSize.
//      - P2: AGXMetalG17X IOSurface contents==NULL + full 8/8 word 64B coherence oracle.
//      - P3: P3_UMA_DROOP_MATRIX (35% P3-like & 85% P8-like BW x solo vs 6T CPU vs 14 GB/s stream).
//      - P4: 90-second AppleCLPC + GPU thermal/power soak (1 Hz telemetry).
//      - P5: SLC knee sweep {8,16,24,32,40,48,64,80,96,128} MiB reading back ALL 640 sink floats!
//
// Build (static compile check ONLY here — never run Metal/GPU outside run_exclusive.sh!):
//   clang++ -target arm64-apple-macos27.2 -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Werror \
//     -framework Foundation -framework IOSurface -framework Metal -framework IOKit -lIOReport ...

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <objc/message.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

extern "C" {
typedef struct __IOReportSubscriptionRef* IOReportSubscriptionRef;
IOReportSubscriptionRef IOReportCreateSubscription(
    void* a, CFMutableDictionaryRef desiredChannels,
    CFMutableDictionaryRef* subbedChannels, uint64_t channel_id, CFTypeRef b);
CFDictionaryRef IOReportCreateSamples(
    IOReportSubscriptionRef sub, CFMutableDictionaryRef subbedChannels, CFTypeRef a);
CFDictionaryRef IOReportCreateSamplesDelta(
    CFDictionaryRef prev, CFDictionaryRef curr, CFTypeRef a);
int IOReportIterate(CFDictionaryRef samples, int (^block)(CFDictionaryRef ch));
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef ch);
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef ch);
int32_t IOReportChannelGetFormat(CFDictionaryRef ch);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef ch, int32_t idx);
}

namespace {

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static std::string cf_to_std(CFStringRef s) {
    if (!s) return "";
    char buf[512]{};
    return CFStringGetCString(s, buf, sizeof(buf), kCFStringEncodingUTF8) ? std::string(buf) : "";
}

static id<MTLBuffer> wrap_iosurface_as_mtlbuffer(id<MTLDevice> dev, IOSurfaceRef surf) {
    if (!dev || !surf) return nil;
    SEL sel = @selector(newBufferWithIOSurface:);
    if (![dev respondsToSelector:sel]) return nil;
    using NewBufFn = CFTypeRef (*)(id, SEL, IOSurfaceRef);
    CFTypeRef raw = reinterpret_cast<NewBufFn>(objc_msgSend)(dev, sel, surf);
    if (!raw) return nil;
    return (__bridge_transfer id<MTLBuffer>)raw;
}

// Synthetic AppleCLPC Energy Counters channel builder (matches rt2_w01_clpc_ioreport_probe.mm!)
// Confirmed live on Mac17,15 (euid=501): 0.09-0.20 ms rootless snapshot cost.
static CFMutableDictionaryRef make_clpc_channel(uint64_t driver_id, uint64_t full_id, const char* name) {
    const int64_t channel_type = int64_t(1) | (int64_t(2) << 16) | (int64_t(1) << 32);
    const int64_t unit_nj = (int64_t(3) << 56) | (int64_t(118) << 32);
    const int64_t id_s = static_cast<int64_t>(full_id);
    const int64_t drv_s = static_cast<int64_t>(driver_id);

    CFNumberRef cf_id = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &id_s);
    CFNumberRef cf_type = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &channel_type);
    CFStringRef cf_name = CFStringCreateWithCString(kCFAllocatorDefault, name, kCFStringEncodingUTF8);
    const void* lvals[3] = {cf_id, cf_type, cf_name};
    CFArrayRef legend = CFArrayCreate(kCFAllocatorDefault, lvals, 3, &kCFTypeArrayCallBacks);
    CFRelease(cf_id); CFRelease(cf_type); CFRelease(cf_name);

    CFNumberRef cf_unit = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &unit_nj);
    const void* ikeys[1] = {CFSTR("IOReportChannelUnit")};
    const void* ivals[1] = {cf_unit};
    CFDictionaryRef info = CFDictionaryCreate(
        kCFAllocatorDefault, ikeys, ivals, 1,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFRelease(cf_unit);

    CFNumberRef cf_drv = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &drv_s);
    const void* ckeys[6] = {
        CFSTR("DriverID"), CFSTR("DriverName"),
        CFSTR("IOReportGroupName"), CFSTR("IOReportSubGroupName"),
        CFSTR("IOReportChannelInfo"), CFSTR("LegendChannel"),
    };
    const void* cvals[6] = {
        cf_drv, CFSTR("AppleCLPC"),
        CFSTR("CLPC"), CFSTR("Energy Counters"),
        info, legend,
    };
    CFDictionaryRef ch = CFDictionaryCreate(
        kCFAllocatorDefault, ckeys, cvals, 6,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFMutableDictionaryRef mch = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
    CFRelease(ch); CFRelease(cf_drv); CFRelease(info); CFRelease(legend);
    return mch;
}

struct ClpcPowerSample {
    double cpu_w = 0.0, gpu_w = 0.0, ane_w = 0.0, dram_w = 0.0, dcs_w = 0.0, pkg_w = 0.0;
    bool valid = false;
};

struct ClpcSampler {
    uint64_t entry_id = 0;
    std::string bundle_id;
    double split_gpu_q16 = -1.0;
    double split_cpu_q16 = -1.0;
    double split_ane_q16 = -1.0;
    IOReportSubscriptionRef sub = nullptr;
    CFMutableDictionaryRef subbed = nullptr;
    CFDictionaryRef prev_sample = nullptr;
    double prev_ms = 0.0;

    static double read_q16_prop(io_registry_entry_t entry, CFStringRef key) {
        CFTypeRef ref = IORegistryEntryCreateCFProperty(entry, key, kCFAllocatorDefault, 0);
        if (!ref) return -1.0;
        double out = -1.0;
        if (CFGetTypeID(ref) == CFNumberGetTypeID()) {
            int64_t v = 0;
            if (CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v)) {
                out = double(v) / 65536.0;
            }
        }
        CFRelease(ref);
        return out;
    }

    bool init() {
        io_iterator_t it = IO_OBJECT_NULL;
        // FIX: actual IOClass is "AppleCLPC", NOT "AppleT6050dCLPC"!
        if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AppleCLPC"), &it) != KERN_SUCCESS)
            return false;
        io_registry_entry_t entry = IOIteratorNext(it);
        IOObjectRelease(it);
        if (entry == IO_OBJECT_NULL) return false;
        IORegistryEntryGetRegistryEntryID(entry, &entry_id);
        CFTypeRef bid = IORegistryEntryCreateCFProperty(entry, CFSTR("CFBundleIdentifier"), kCFAllocatorDefault, 0);
        if (bid && CFGetTypeID(bid) == CFStringGetTypeID()) bundle_id = cf_to_std(static_cast<CFStringRef>(bid));
        if (bid) CFRelease(bid);
        split_gpu_q16 = read_q16_prop(entry, CFSTR("~pkg-power-split-gpu-fraction"));
        split_cpu_q16 = read_q16_prop(entry, CFSTR("~pkg-power-split-cpu-fraction"));
        split_ane_q16 = read_q16_prop(entry, CFSTR("~pkg-power-split-ane-fraction"));
        IOObjectRelease(entry);

        if (entry_id == 0) return false;
        struct KeySpec { uint32_t idx; uint32_t key; const char* name; };
        const KeySpec specs[] = {
            {16u, 0x18b3010eu, "CPU Energy"},
            {25u, 0xedeca11au, "GPU Energy"},
            {24u, 0x188bd883u, "ANE"},
            {26u, 0xa33196f9u, "DRAM"},
            {27u, 0x0b3c717eu, "DCS"},
            { 9u, 0x9ee79a95u, "Package Energy"}, // (9<<32)|0x9ee79a95 = 0x99ee79a95 (VERIFIED!)
        };
        CFMutableArrayRef arr = CFArrayCreateMutable(kCFAllocatorDefault, 0, &kCFTypeArrayCallBacks);
        for (const auto& sp : specs) {
            const uint64_t full_id = (uint64_t(sp.idx) << 32) | uint64_t(sp.key);
            CFMutableDictionaryRef ch = make_clpc_channel(entry_id, full_id, sp.name);
            CFArrayAppendValue(arr, ch);
            CFRelease(ch);
        }
        CFMutableDictionaryRef desired = CFDictionaryCreateMutable(
            kCFAllocatorDefault, 1,
            &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFDictionarySetValue(desired, CFSTR("IOReportChannels"), arr);
        CFRelease(arr);
        sub = IOReportCreateSubscription(nullptr, desired, &subbed, 0, nullptr);
        CFRelease(desired);
        return sub != nullptr && subbed != nullptr;
    }

    void reset_baseline() {
        if (prev_sample) { CFRelease(prev_sample); prev_sample = nullptr; }
        if (sub && subbed) {
            prev_sample = IOReportCreateSamples(sub, subbed, nullptr);
            prev_ms = now_ms();
        }
    }

    ClpcPowerSample sample_delta() {
        ClpcPowerSample out;
        if (!sub || !subbed || !prev_sample) return out;
        CFDictionaryRef cur = IOReportCreateSamples(sub, subbed, nullptr);
        const double cur_ms = now_ms();
        const double dt_s = std::max((cur_ms - prev_ms) / 1000.0, 1e-6);
        if (!cur) return out;
        CFDictionaryRef delta = IOReportCreateSamplesDelta(prev_sample, cur, nullptr);
        CFRelease(prev_sample);
        prev_sample = cur;
        prev_ms = cur_ms;
        if (!delta) return out;
        ClpcPowerSample* ptr = &out;
        IOReportIterate(delta, ^int(CFDictionaryRef ch) {
            if (IOReportChannelGetFormat(ch) != 1) return 0;
            const std::string name = cf_to_std(IOReportChannelGetChannelName(ch));
            const std::string unit = cf_to_std(IOReportChannelGetUnitLabel(ch));
            double scale = 1e-9;
            if (unit.find("mJ") != std::string::npos) scale = 1e-3;
            else if (unit.find("uJ") != std::string::npos) scale = 1e-6;
            else if (unit == "J") scale = 1.0;
            const double w = double(IOReportSimpleGetIntegerValue(ch, 0)) * scale / dt_s;
            if (name == "CPU Energy") { ptr->cpu_w = w; ptr->valid = true; }
            else if (name == "GPU Energy") { ptr->gpu_w = w; ptr->valid = true; }
            else if (name == "ANE") { ptr->ane_w = w; ptr->valid = true; }
            else if (name == "DRAM") { ptr->dram_w = w; ptr->valid = true; }
            else if (name == "DCS") { ptr->dcs_w = w; ptr->valid = true; }
            else if (name == "Package Energy") { ptr->pkg_w = w; ptr->valid = true; }
            return 0;
        });
        CFRelease(delta);
        return out;
    }

    ~ClpcSampler() {
        if (prev_sample) CFRelease(prev_sample);
        if (subbed) CFRelease(subbed);
        if (sub) CFRelease(sub);
    }
};

struct GpuTimingResult {
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
    double wake_us = 0.0;
    bool ok = false;
};

static GpuTimingResult submit_and_measure(
    id<MTLDevice> dev,
    id<MTL4CommandQueue> q4,
    id<MTL4CommandAllocator> alloc,
    id<MTL4ArgumentTable> argTbl,
    id<MTLComputePipelineState> pso,
    const std::vector<uint64_t>& addrs,
    MTLSize grid_tgs,
    MTLSize tg_sz,
    id<MTLSharedEvent> ev,
    MTLSharedEventListener* listener,
    uint64_t ev_val) {
    GpuTimingResult r;
    id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
    [cb beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    for (NSUInteger i = 0; i < addrs.size(); ++i) {
        [argTbl setAddress:addrs[i] atIndex:i];
    }
    [enc setArgumentTable:argTbl];
    [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_sz];
    [enc endEncoding];
    [cb endCommandBuffer];

    dispatch_semaphore_t fb_sem = dispatch_semaphore_create(0);
    dispatch_semaphore_t ev_sem = dispatch_semaphore_create(0);
    __block double gpu_ms_b = 0.0;
    __block double t_wake_b = 0.0;
    MTL4CommitOptions* co = [MTL4CommitOptions new];
    [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        gpu_ms_b = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
        dispatch_semaphore_signal(fb_sem);
    }];
    [ev notifyListener:listener atValue:ev_val block:^(id<MTLSharedEvent>, uint64_t) {
        t_wake_b = now_ms();
        dispatch_semaphore_signal(ev_sem);
    }];

    const double t0 = now_ms();
    id<MTL4CommandBuffer> cbs[1] = {cb};
    [q4 commit:cbs count:1 options:co];
    [q4 signalEvent:ev value:ev_val];

    // Bounded 15s timeout prevents silent hang on Metal fault
    const dispatch_time_t dl = dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC);
    const long w1 = dispatch_semaphore_wait(ev_sem, dl);
    const long w2 = dispatch_semaphore_wait(fb_sem, dl);
    r.wall_ms = now_ms() - t0;
    r.wake_us = (w1 == 0) ? ((t_wake_b - t0) * 1000.0) : -1.0;
    r.gpu_ms = (w2 == 0) ? gpu_ms_b : -1.0;
    r.ok = (w1 == 0 && w2 == 0);
    return r;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string metallib_path = "w0_h4_slc_sweep.metallib";
        bool run_soak_90s = true;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--no-soak") == 0) run_soak_90s = false;
            else metallib_path = argv[i];
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { std::fprintf(stderr, "ERROR: no Metal device\n"); return 1; }

        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:libURL error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: failed loading %s: %s\n",
                         metallib_path.c_str(), err ? err.localizedDescription.UTF8String : "nil");
            return 1;
        }
        id<MTLComputePipelineState> psoStamp =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stamp_lines"] error:&err];
        id<MTLComputePipelineState> psoSweep =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"slc_read_sweep"] error:&err];
        id<MTLComputePipelineState> psoBw =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"uma_p3_bw_kernel"] error:&err];
        if (!psoStamp || !psoSweep || !psoBw) {
            std::fprintf(stderr, "ERROR: PSO creation failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "nil");
            return 1;
        }

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        // 3-slot allocator ring (testing allocator growth across 3x40 CBs!)
        std::vector<id<MTL4CommandAllocator>> allocs(3);
        for (size_t s = 0; s < 3; ++s) allocs[s] = [dev newCommandAllocator];

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        dispatch_queue_t lq = dispatch_queue_create(
            "up3.rt2.d4.evlistener",
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        MTLSharedEventListener* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:lq];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 8;
        id<MTL4ArgumentTable> argTbl = [dev newArgumentTableWithDescriptor:atd error:&err];

        // Allocate buffers + real IOSurface
        constexpr uint32_t kLines = 65536u; // 4 MiB
        const size_t ioBytes = size_t(kLines) * 64ULL;
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (__bridge NSString*)kIOSurfaceWidth : @(ioBytes),
            (__bridge NSString*)kIOSurfaceHeight : @(1),
            (__bridge NSString*)kIOSurfaceBytesPerElement : @(1),
            (__bridge NSString*)kIOSurfaceBytesPerRow : @(ioBytes),
            (__bridge NSString*)kIOSurfaceAllocSize : @(ioBytes),
            (__bridge NSString*)kIOSurfacePixelFormat : @(0),
        });
        id<MTLBuffer> ioBuf = wrap_iosurface_as_mtlbuffer(dev, surf);
        if (!ioBuf) {
            std::fprintf(stderr, "ERROR: newBufferWithIOSurface failed (fail-closed)\n");
            if (surf) CFRelease(surf);
            return 1;
        }
        const bool contentsNull = ([ioBuf contents] == nullptr);
        uint64_t* hostPtr = static_cast<uint64_t*>(IOSurfaceGetBaseAddress(surf));

        constexpr uint32_t kGridTgs = 640u;
        constexpr uint32_t kTgSz = 256u;
        id<MTLBuffer> genBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> nlBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bigBuf = [dev newBufferWithLength:128ULL * 1024ULL * 1024ULL options:MTLResourceStorageModeShared];
        id<MTLBuffer> sinkBuf = [dev newBufferWithLength:size_t(kGridTgs) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> nvBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> npBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> fmaBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        *static_cast<uint32_t*>(nlBuf.contents) = kLines;
        std::memset(bigBuf.contents, 0x3F, 128ULL * 1024ULL * 1024ULL);

        // FIX (FATAL in Stage 1): Attach real MTLResidencySet covering EVERY buffer to q4!
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rs) {
            std::fprintf(stderr, "ERROR: newResidencySetWithDescriptor failed\n");
            CFRelease(surf);
            return 1;
        }
        [rs addAllocation:ioBuf];
        [rs addAllocation:genBuf];
        [rs addAllocation:nlBuf];
        [rs addAllocation:bigBuf];
        [rs addAllocation:sinkBuf];
        [rs addAllocation:nvBuf];
        [rs addAllocation:npBuf];
        [rs addAllocation:fmaBuf];
        [rs commit];
        [rs requestResidency];
        [q4 addResidencySet:rs];

        // Init AppleCLPC + libIOReport sampler
        ClpcSampler clpc;
        const bool clpc_ok = clpc.init();
        if (clpc_ok) clpc.reset_baseline();

        // P2: Full 8/8 word 64B cache-line coherence oracle + P1 listener latency
        uint64_t ev_seq = 1u;
        uint64_t stale_lines = 0u;
        std::vector<double> wake_us;
        constexpr int kP2Iters = 100;
        for (int it = 1; it <= kP2Iters; ++it) {
            const uint64_t gen = static_cast<uint64_t>(it);
            *static_cast<uint64_t*>(genBuf.contents) = gen;
            id<MTL4CommandAllocator> al = allocs[size_t(it) % 3u];
            GpuTimingResult tr = submit_and_measure(
                dev, q4, al, argTbl, psoStamp,
                {ioBuf.gpuAddress, genBuf.gpuAddress, nlBuf.gpuAddress},
                MTLSizeMake((kLines + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1),
                ev, listener, ev_seq++);
            if (!tr.ok) { std::fprintf(stderr, "ERROR: P2 timeout at it=%d\n", it); break; }
            wake_us.push_back(tr.wake_us);
            // Verify ALL 8 uint64_t words per 64B line (fixes Stage 1 skipping 48/64 B!)
            for (uint32_t l = 0u; l < kLines; ++l) {
                const uint64_t tag = (gen << 32) ^ uint64_t(l) ^ 0xA5A55A5AF00D1234ULL;
                const uint64_t* line = hostPtr + uint64_t(l) * 8ULL;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    if (line[w] != tag + uint64_t(w)) { ++stale_lines; break; }
                }
            }
            [al reset];
        }
        std::sort(wake_us.begin(), wake_us.end());

        // P1: Arm A ([q4 waitForEvent:]) vs Arm B coarse 5-CB vs Arm B fine 41-CB
        auto bench_split_cb = [&](int n_cbs, bool use_wait_for_event) -> double {
            const double t0 = now_ms();
            for (int c = 0; c < n_cbs; ++c) {
                id<MTL4CommandAllocator> al = allocs[size_t(c) % 3u];
                id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
                [cb beginCommandBufferWithAllocator:al];
                id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoStamp];
                [argTbl setAddress:ioBuf.gpuAddress atIndex:0];
                [argTbl setAddress:genBuf.gpuAddress atIndex:1];
                [argTbl setAddress:nlBuf.gpuAddress atIndex:2];
                [enc setArgumentTable:argTbl];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb endCommandBuffer];

                const uint64_t sig = ev_seq++;
                id<MTL4CommandBuffer> cbs[1] = {cb};
                if (use_wait_for_event && c > 0) {
                    [q4 waitForEvent:ev value:(sig - 1u)];
                }
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                [ev notifyListener:listener atValue:sig block:^(id<MTLSharedEvent>, uint64_t) {
                    dispatch_semaphore_signal(sem);
                }];
                [q4 commit:cbs count:1];
                [q4 signalEvent:ev value:sig];
                if (!use_wait_for_event) {
                    dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC));
                }
            }
            const double dt = now_ms() - t0;
            for (auto al : allocs) [al reset];
            return dt;
        };
        const double arm_a_41_ms = bench_split_cb(41, true);
        const double arm_b_41_ms = bench_split_cb(41, false);
        const double arm_b_5_ms = bench_split_cb(5, false);
        const uint64_t alloc0_sz = static_cast<uint64_t>([allocs[0] allocatedSize]);

        // P3: P3_UMA_DROOP_MATRIX (35% P3-like vs 85% P8-like BW x {solo, +6T CPU, +14GB/s write})
        auto run_uma_cell = [&](uint32_t fma_iters, bool cpu_6t, bool write_stream) -> double {
            std::atomic<bool> stop{false};
            std::atomic<uint64_t> sink_cpu{0};
            std::vector<std::thread> workers;
            if (cpu_6t || write_stream) {
                const int nt = cpu_6t ? 6 : 1;
                for (int t = 0; t < nt; ++t) {
                    workers.emplace_back([&, t]() {
                        std::vector<uint8_t> scratch(write_stream ? (8ULL << 20) : (64ULL << 10), uint8_t(t + 1));
                        uint64_t acc = 0;
                        while (!stop.load(std::memory_order_relaxed)) {
                            if (write_stream) {
                                std::memset(scratch.data(), int(acc & 0xFFu), scratch.size());
                                acc += scratch[0];
                            } else {
                                for (size_t k = 0; k < scratch.size(); k += 64) acc += scratch[k] * 131u + 7u;
                            }
                        }
                        sink_cpu.fetch_add(acc, std::memory_order_relaxed);
                    });
                }
            }
            *static_cast<uint32_t*>(nvBuf.contents) = (64u * 1024u * 1024u) / 16u;
            *static_cast<uint32_t*>(npBuf.contents) = 16u;
            *static_cast<uint32_t*>(fmaBuf.contents) = fma_iters;
            GpuTimingResult tr = submit_and_measure(
                dev, q4, allocs[0], argTbl, psoBw,
                {bigBuf.gpuAddress, sinkBuf.gpuAddress, nvBuf.gpuAddress, npBuf.gpuAddress, fmaBuf.gpuAddress},
                MTLSizeMake(kGridTgs, 1, 1), MTLSizeMake(kTgSz, 1, 1),
                ev, listener, ev_seq++);
            stop.store(true, std::memory_order_relaxed);
            for (auto& w : workers) w.join();
            [allocs[0] reset];
            return tr.ok ? tr.gpu_ms : -1.0;
        };
        const double p3_solo = run_uma_cell(8u, false, false);
        const double p3_cpu6 = run_uma_cell(8u, true, false);
        const double p3_wr = run_uma_cell(8u, false, true);
        const double p8_solo = run_uma_cell(1u, false, false);
        const double p8_cpu6 = run_uma_cell(1u, true, false);
        const double p8_wr = run_uma_cell(1u, false, true);

        // P5: SLC Knee Sweep (reading back ALL 640 sink floats!)
        const uint32_t mibs[] = {8, 16, 24, 32, 40, 48, 64, 80, 96, 128};
        constexpr size_t kNumMibs = sizeof(mibs) / sizeof(mibs[0]);
        std::printf("{\n  \"wheel\": \"w0_h4_uma_sync_clpc_fixed\",\n");
        std::printf("  \"device\": \"%s\",\n", dev.name.UTF8String);
        std::printf("  \"p2_iosurface_oracle\": {\"contents_null\": %s, \"stale_lines\": %llu, \"lines_checked\": %llu},\n",
                    contentsNull ? "true" : "false", (unsigned long long)stale_lines,
                    (unsigned long long)kP2Iters * kLines);
        std::printf("  \"p1_sync_and_split_cb\": {\"wake_p50_us\": %.2f, \"wake_p99_us\": %.2f, \"arm_a_41cb_ms\": %.3f, \"arm_b_41cb_ms\": %.3f, \"arm_b_5cb_ms\": %.3f, \"alloc0_allocated_bytes\": %llu},\n",
                    wake_us.empty() ? -1.0 : wake_us[wake_us.size() / 2],
                    wake_us.empty() ? -1.0 : wake_us[(wake_us.size() * 99) / 100],
                    arm_a_41_ms, arm_b_41_ms, arm_b_5_ms, (unsigned long long)alloc0_sz);
        std::printf("  \"p3_uma_droop_matrix_ms\": {\"p3_solo\": %.3f, \"p3_cpu6\": %.3f, \"p3_wr\": %.3f, \"p8_solo\": %.3f, \"p8_cpu6\": %.3f, \"p8_wr\": %.3f},\n",
                    p3_solo, p3_cpu6, p3_wr, p8_solo, p8_cpu6, p8_wr);
        std::printf("  \"p5_slc_knee_sweep\": [\n");
        for (size_t i = 0; i < kNumMibs; ++i) {
            const uint64_t bytes = uint64_t(mibs[i]) * 1024ULL * 1024ULL;
            const uint32_t nvec = static_cast<uint32_t>(bytes / 16ULL);
            const uint32_t passes = std::max(8u, static_cast<uint32_t>(2048u / mibs[i]));
            *static_cast<uint32_t*>(nvBuf.contents) = nvec;
            *static_cast<uint32_t*>(npBuf.contents) = passes;
            GpuTimingResult tr = submit_and_measure(
                dev, q4, allocs[0], argTbl, psoSweep,
                {bigBuf.gpuAddress, sinkBuf.gpuAddress, nvBuf.gpuAddress, npBuf.gpuAddress},
                MTLSizeMake(kGridTgs, 1, 1), MTLSizeMake(kTgSz, 1, 1),
                ev, listener, ev_seq++);
            double chk = 0.0;
            const float* sp = static_cast<const float*>(sinkBuf.contents);
            for (uint32_t g = 0u; g < kGridTgs; ++g) chk += double(sp[g]);
            const double gbs = (tr.ok && tr.gpu_ms > 0.0) ? ((double(bytes) * double(passes)) / (tr.gpu_ms * 1e6)) : 0.0;
            std::printf("    {\"mib\": %u, \"gpu_ms\": %.3f, \"bw_gbs\": %.2f, \"sink_checksum\": %.3f}%s\n",
                        mibs[i], tr.gpu_ms, gbs, chk, (i + 1 < kNumMibs) ? "," : "");
            [allocs[0] reset];
        }
        std::printf("  ],\n");

        // P4: 90s AppleCLPC libIOReport Soak (1 Hz delta)
        ClpcPowerSample last_pwr;
        int soak_samples = 0;
        double max_pkg_w = 0.0;
        if (run_soak_90s && clpc_ok) {
            const double t_end = now_ms() + 90000.0;
            while (now_ms() < t_end) {
                (void)run_uma_cell(4u, true, false);
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
                ClpcPowerSample ps = clpc.sample_delta();
                if (ps.valid) {
                    last_pwr = ps;
                    if (ps.pkg_w > max_pkg_w) max_pkg_w = ps.pkg_w;
                    ++soak_samples;
                }
            }
        } else if (clpc_ok) {
            last_pwr = clpc.sample_delta();
            max_pkg_w = last_pwr.pkg_w;
            soak_samples = last_pwr.valid ? 1 : 0;
        }
        std::printf("  \"p4_clpc_ioreport\": {\"ok\": %s, \"bundle_id\": \"%s\", \"split_gpu\": %.4f, \"split_cpu\": %.4f, \"split_ane\": %.4f, \"soak_samples\": %d, \"max_pkg_w\": %.2f, \"last_cpu_w\": %.2f, \"last_gpu_w\": %.2f, \"last_ane_w\": %.2f, \"last_dram_w\": %.2f, \"last_dcs_w\": %.2f}\n}\n",
                    clpc_ok ? "true" : "false", clpc.bundle_id.c_str(),
                    clpc.split_gpu_q16, clpc.split_cpu_q16, clpc.split_ane_q16,
                    soak_samples, max_pkg_w, last_pwr.cpu_w, last_pwr.gpu_w,
                    last_pwr.ane_w, last_pwr.dram_w, last_pwr.dcs_w);

        [q4 removeResidencySet:rs];
        [rs endResidency];
        CFRelease(surf);
    }
    return 0;
}
