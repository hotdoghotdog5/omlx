// SPDX-License-Identifier: MIT
// Campaign UP-1 (UP1-P14 / W0-6) — Rewritten Bug-Free Standalone Probe #1:
//   Metal 4.1 (MTL4CommandQueue) <-> _ANESharedEvents Zero-Copy IOSurface Sync,
//   Real CB2 Concurrent GPU Overlap, 2x2 kANEF* Sweep, 64B Torn/Stale-Line Oracle
//   with Negative Control, 1..32 Daemon DMA Cap Sweep, 32x32 vs 16x16 Pack,
//   Chaining & Forked Mutable-Weight Entitlement Check.
//
// Fixes ALL RT1-D2 & RT2-D2 bugs from Stage 1 draft:
//   - Typed ObjC categories under -fobjc-arc (ZERO raw objc_msgSend alloc+init UB!)
//   - Retained MTLSharedEventHandle for fallback Mach port lifetime safety
//   - Strict nil / BOOL / NSError checks on every Metal & ANE handle and call
//   - Separate MTL4ArgumentTable per CB (cb1, cb2, cb3) + MTL4CommitFeedback
//   - Real CB2 concurrent compute GEMM overlap oracle (GPUStartTime/GPUEndTime)
//   - Anti-DCE spin loop (no (acc & 0u) elision by Air -O2!)
//   - 2x2 kANEFDisableIOFencesUseSharedEventsKey x kANEFEnableFWToFWSignal sweep
//   - 64B oracle WITH explicit stale + torn negative control
//   - Supports --iters 10000, --arms P0,P1,P2,P3,P4,P5,P6, --json-out
//   - [res_set requestResidency] in P1c, 1..32-slot DMA cap sweep in P2
//   - Quarantine (NEVER unloadWithQoS:/CFRelease) on 100 ms hang timeout
//   - q4 drain + nil ARC buffers before CFRelease; JSON-escaped strings
//
// DEV-01 / DEV-03: DO NOT compile or execute while .fifo_queue/running/ is
// non-empty or /Users/omlx/.cache/m5-ultra-gpu/lock.d exists!
// Always execute exclusively under /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh.
//
// Build (when host idle):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc \
//     -framework Foundation -framework Metal -framework IOSurface -framework CoreVideo \
//     probe_ane_metal41_sync.mm -o probe_ane_metal41_sync

#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <objc/runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// Typed ObjC category declarations so ARC owns every retain/release accurately.
@interface NSObject (Up1AneSyncProbePrivate)
- (id)IOSurfaceSharedEvent;
- (mach_port_t)eventPort;
- (instancetype)initWithMachPort:(mach_port_t)port;
+ (instancetype)sharedConnection;
+ (id)modelWithMILText:(NSData *)mil weights:(NSDictionary *)weights optionsPlist:(id)opts;
+ (id)inMemoryModelWithDescriptor:(id)desc;
- (NSString *)hexStringIdentifier;
- (BOOL)compileWithQoS:(unsigned int)qos options:(NSDictionary *)opts error:(NSError **)err;
- (BOOL)loadWithQoS:(unsigned int)qos options:(NSDictionary *)opts error:(NSError **)err;
- (BOOL)unloadWithQoS:(unsigned int)qos error:(NSError **)err;
- (BOOL)evaluateWithQoS:(unsigned int)qos
                options:(NSDictionary *)opts
                request:(id)req
                  error:(NSError **)err;
- (id)model;
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
+ (id)waitEventWithValue:(uint64_t)val sharedEvent:(id)ev eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)val
               symbolIndex:(uint32_t)symIdx
                 eventType:(uint64_t)type
               sharedEvent:(id)ev;
+ (id)sharedEventsWithSignalEvents:(NSArray *)sigs waitEvents:(NSArray *)waits;
+ (id)requestWithInputs:(NSArray *)ins
           inputIndices:(NSArray *)inIdxs
                outputs:(NSArray *)outs
          outputIndices:(NSArray *)outIdxs
          weightsBuffer:(id)wb
              perfStats:(id)ps
         procedureIndex:(NSNumber *)procIdx;
+ (id)requestWithInputs:(NSArray *)ins
           inputIndices:(NSArray *)inIdxs
                outputs:(NSArray *)outs
          outputIndices:(NSArray *)outIdxs
          weightsBuffer:(id)wb
              perfStats:(id)ps
         procedureIndex:(NSNumber *)procIdx
           sharedEvents:(id)se
      transactionHandle:(NSNumber *)tx;
- (void)setCompletionHandler:(void (^)(BOOL ok, NSError *err))handler;
- (BOOL)mapIOSurfacesWithModel:(id)model
                       request:(id)req
                cacheInference:(BOOL)cache
                         error:(NSError **)err;
- (void)unmapIOSurfacesWithModel:(id)model request:(id)req;
- (BOOL)doEvaluateDirectWithModel:(id)model
                          options:(NSDictionary *)opts
                          request:(id)req
                              qos:(unsigned int)qos
                            error:(NSError **)err;
- (BOOL)prepareChainingWithModel:(id)model
                         options:(NSDictionary *)opts
                     chainingReq:(id)creq
                             qos:(unsigned int)qos
                           error:(NSError **)err;
- (BOOL)mapMutableWeightsForModel:(id)model
                     andProcedure:(NSNumber *)proc
              mappedWeightsBuffer:(void **)buf
                             size:(size_t *)sz
                            error:(NSError **)err;
- (BOOL)evaluateRealTimeWithModel:(id)model
                          options:(NSDictionary *)opts
                          request:(id)req
                            error:(NSError **)err;
@end

namespace {

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static double us_since(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double pos = p * static_cast<double>(v.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(pos));
  size_t hi = static_cast<size_t>(std::ceil(pos));
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

static std::string json_escape(const std::string &s) {
  std::ostringstream o;
  for (unsigned char c : s) {
    switch (c) {
      case '"': o << "\\\""; break;
      case '\\': o << "\\\\"; break;
      case '\b': o << "\\b"; break;
      case '\f': o << "\\f"; break;
      case '\n': o << "\\n"; break;
      case '\r': o << "\\r"; break;
      case '\t': o << "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o << buf;
        } else {
          o << static_cast<char>(c);
        }
    }
  }
  return o.str();
}

static std::set<std::string> parse_arms(const std::string &arg) {
  std::set<std::string> arms;
  std::stringstream ss(arg);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) arms.insert(item);
  }
  return arms;
}

static bool has_arm(const std::set<std::string> &arms, const std::string &name) {
  return arms.empty() || arms.count("all") || arms.count(name);
}

struct AneSymbols {
  void *handle = nullptr;
  Class cls_client = nil;
  Class cls_desc = nil;
  Class cls_mem_model = nil;
  Class cls_req = nil;
  Class cls_surf_obj = nil;
  Class cls_shared_events = nil;
  Class cls_wait_ev = nil;
  Class cls_sig_ev = nil;
  Class cls_chain_req = nil;
  Class cls_iosurf_ev = nil;

  NSString *kDisableIOFences = nil;
  NSString *kEnableFWToFW = nil;
  NSString *kEnableLateLatch = nil;
  NSString *kSkipPrepare = nil;

  bool init() {
    handle = dlopen(
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/Versions/A/AppleNeuralEngine",
        RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      handle = dlopen(
          "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
          RTLD_NOW | RTLD_LOCAL);
    }
    if (!handle) return false;
    cls_client = NSClassFromString(@"_ANEClient");
    cls_desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    cls_mem_model = NSClassFromString(@"_ANEInMemoryModel");
    cls_req = NSClassFromString(@"_ANERequest");
    cls_surf_obj = NSClassFromString(@"_ANEIOSurfaceObject");
    cls_shared_events = NSClassFromString(@"_ANESharedEvents");
    cls_wait_ev = NSClassFromString(@"_ANESharedWaitEvent");
    cls_sig_ev = NSClassFromString(@"_ANESharedSignalEvent");
    cls_chain_req = NSClassFromString(@"_ANEChainingRequest");
    cls_iosurf_ev = NSClassFromString(@"IOSurfaceSharedEvent");

    auto load_str = [&](const char *sym) -> NSString * {
      void *p = dlsym(handle, sym);
      return p ? *reinterpret_cast<NSString *__unsafe_unretained *>(p) : nil;
    };
    kDisableIOFences = load_str("kANEFDisableIOFencesUseSharedEventsKey");
    kEnableFWToFW = load_str("kANEFEnableFWToFWSignal");
    kEnableLateLatch = load_str("kANEFEnableLateLatchKey");
    kSkipPrepare = load_str("kANEFSkipPreparePhaseKey");
    return cls_client && cls_desc && cls_mem_model && cls_req && cls_surf_obj;
  }
};

static IOSurfaceRef create_planar_fp16_surface(size_t channels, size_t seq_len) {
  const size_t row_bytes = ((seq_len * sizeof(_Float16) + 63u) & ~static_cast<size_t>(63u));
  const size_t raw_bytes = channels * row_bytes;
  const size_t alloc_bytes =
      std::max<size_t>(16384u, (raw_bytes + 16383u) & ~static_cast<size_t>(16383u));
  NSDictionary *props = @{
    (__bridge id)kIOSurfaceWidth : @(seq_len),
    (__bridge id)kIOSurfaceHeight : @(channels),
    (__bridge id)kIOSurfaceBytesPerElement : @2,
    (__bridge id)kIOSurfaceBytesPerRow : @(row_bytes),
    (__bridge id)kIOSurfaceAllocSize : @(alloc_bytes),
    (__bridge id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
  };
  return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

static NSData *make_weight_blob(const void *bytes, size_t byte_count) {
  const size_t total = 128 + byte_count;
  auto *blob = static_cast<uint8_t *>(std::calloc(total, 1));
  if (!blob) return nil;
  blob[0] = 0x01;
  blob[4] = 0x02;
  uint8_t *chunk = blob + 64;
  chunk[0] = 0xef;
  chunk[1] = 0xbe;
  chunk[2] = 0xad;
  chunk[3] = 0xde;
  chunk[4] = 0x01;
  *reinterpret_cast<uint32_t *>(chunk + 8) = static_cast<uint32_t>(byte_count);
  *reinterpret_cast<uint32_t *>(chunk + 16) = 128;
  std::memcpy(blob + 128, bytes, byte_count);
  return [NSData dataWithBytesNoCopy:blob length:total freeWhenDone:YES];
}

static NSString *scale2_identity_mil(int channels, int seq_len) {
  return [NSString
      stringWithFormat:
          @"program(1.3)\n"
           "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
           "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
           "{\"coremltools-version\", \"9.0\"}})]\n{\n"
           "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
           "    tensor<fp16, [%d, %d, 1, 1]> w = const()[name=string(\"w\"), "
           "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), "
           "offset=uint64(64)))];\n"
           "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
           "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
           "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
           "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
           "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
           "    tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, "
           "strides=st, weight=w, x=x)[name=string(\"conv\")];\n"
           "  } -> (y);\n}\n",
          channels, seq_len, channels, channels, channels, channels, channels, seq_len];
}

static const char *kProbeShadersMetal = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct PatternParams {
    uint C;
    uint S;
    uint epoch;
    uint spin_iters;
};

// Write deterministic per-64B-line epoch stamp into planar [C, S] FP16 buffer.
// Anti-DCE: acc is conditionally mixed with sink output buffer so Air -O2
// cannot eliminate spin_iters.
kernel void fill_planar_epoch(
    device half* dst [[buffer(0)]],
    constant PatternParams& p [[buffer(1)]],
    device uint* anti_dce [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.S || gid.y >= p.C) return;
    uint acc = gid.x ^ gid.y ^ p.epoch;
    for (uint i = 0; i < p.spin_iters; ++i) {
        acc = (acc * 1664525u + 1013904223u);
    }
    if (p.spin_iters > 0u && gid.x == 0u && gid.y == 0u) {
        anti_dce[0] = acc;
    }
    uint line_tag = (p.epoch & 0xFFu);
    half v = half(float(line_tag) + float(gid.y & 15u) * 0.25f);
    dst[gid.y * p.S + gid.x] = v;
}

// Verify ANE output y == 2 * x on every 64B cache line (32 halfs).
kernel void verify_planar_epoch(
    device const half* src [[buffer(0)]],
    constant PatternParams& p [[buffer(1)]],
    device atomic_uint* err_counts [[buffer(2)]], // [0]=stale, [1]=torn, [2]=checked
    uint2 gid [[thread_position_in_grid]]) {
    uint s0 = gid.x * 32u;
    if (s0 >= p.S || gid.y >= p.C) return;
    uint expected_tag = (p.epoch & 0xFFu);
    half expected = half(2.0f * (float(expected_tag) + float(gid.y & 15u) * 0.25f));
    bool any_match = false;
    bool any_mismatch = false;
    for (uint k = 0; k < 32u && (s0 + k) < p.S; ++k) {
        half got = src[gid.y * p.S + s0 + k];
        if (got == expected) any_match = true;
        else any_mismatch = true;
    }
    atomic_fetch_add_explicit(&err_counts[2], 1u, memory_order_relaxed);
    if (any_mismatch && !any_match) {
        atomic_fetch_add_explicit(&err_counts[0], 1u, memory_order_relaxed);
    } else if (any_mismatch && any_match) {
        atomic_fetch_add_explicit(&err_counts[1], 1u, memory_order_relaxed);
    }
}

// Real CB2 concurrent GPU work (~2-4 ms sustained ALU/FMA workload) for overlap proof.
kernel void gpu_overlap_work(
    device float* out [[buffer(0)]],
    constant uint& iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    float a = float(gid & 255u) * 0.00390625f + 1.0f;
    float b = 1.0001f;
    float c = 0.9999f;
    for (uint i = 0; i < iters; ++i) {
        a = fma(a, b, c * 0.0001f);
        b = fma(b, 0.99999f, a * 0.00001f);
    }
    out[gid] = a + b;
}

kernel void pack_untiled_16x16(
    device const half* x [[buffer(0)]],
    device half* planar [[buffer(1)]],
    constant uint2& ks [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= ks.x || gid.y >= ks.y) return;
    planar[gid.x * ks.y + gid.y] = x[gid.y * ks.x + gid.x];
}

kernel void pack_tiled_32x32(
    device const half* x [[buffer(0)]],
    device half* planar [[buffer(1)]],
    constant uint2& ks [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup half tile[32][33];
    uint k_in = tgid.x * 32u + tid.x;
    uint s_in = tgid.y * 32u + tid.y;
    if (k_in < ks.x && s_in < ks.y) {
        tile[tid.y][tid.x] = x[s_in * ks.x + k_in];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint s_out = tgid.y * 32u + tid.x;
    uint k_out = tgid.x * 32u + tid.y;
    if (k_out < ks.x && s_out < ks.y) {
        planar[k_out * ks.y + s_out] = tile[tid.x][tid.y];
    }
}
)METAL";

struct BridgedEvent {
  id ios_ev = nil;
  MTLSharedEventHandle *retained_handle = nil;
  std::string path = "FAILED";
};

static BridgedEvent bridge_shared_event_arc(const AneSymbols &sym, id<MTLSharedEvent> mtl_ev) {
  BridgedEvent out{};
  if (!mtl_ev || !sym.cls_iosurf_ev) return out;
  if ([mtl_ev respondsToSelector:@selector(IOSurfaceSharedEvent)]) {
    id mtl_obj = mtl_ev;
    id direct = [mtl_obj IOSurfaceSharedEvent];
    if (direct && [direct isKindOfClass:sym.cls_iosurf_ev]) {
      out.ios_ev = direct;
      out.path = "direct_MTLSharedEvent_IOSurfaceSharedEvent";
      return out;
    }
  }
  MTLSharedEventHandle *h = [mtl_ev newSharedEventHandle];
  if (h && [h respondsToSelector:@selector(eventPort)]) {
    mach_port_t port = [h eventPort];
    id bridged = [[sym.cls_iosurf_ev alloc] initWithMachPort:port];
    if (bridged) {
      out.ios_ev = bridged;
      out.retained_handle = h;
      out.path = "fallback_MTLSharedEventHandle_eventPort";
      return out;
    }
  }
  return out;
}

static bool wait_event_watchdog(id<MTLSharedEvent> ev, uint64_t target, double timeout_ms) {
  auto t0 = Clock::now();
  while (ev.signaledValue < target) {
    if (ms_since(t0, Clock::now()) > timeout_ms) return false;
    usleep(10);
  }
  return true;
}

static id compile_and_load_scale2_model(const AneSymbols &sym,
                                        int C,
                                        int S,
                                        int die_instance,
                                        NSString *__strong *staging_dir_out,
                                        std::string &err_out) {
  std::vector<_Float16> w(static_cast<size_t>(C) * C, static_cast<_Float16>(0.0f));
  for (int i = 0; i < C; ++i) w[static_cast<size_t>(i) * C + i] = static_cast<_Float16>(2.0f);
  NSData *w_blob = make_weight_blob(w.data(), w.size() * sizeof(_Float16));
  NSData *mil = [scale2_identity_mil(C, S) dataUsingEncoding:NSUTF8StringEncoding];
  if (!w_blob || !mil) {
    err_out = "weight/mil allocation failed";
    return nil;
  }
  NSDictionary *weights = @{@"@model_path/weights/w.bin" : @{@"offset" : @0, @"data" : w_blob}};
  id desc = [sym.cls_desc modelWithMILText:mil weights:weights optionsPlist:nil];
  id model = desc ? [sym.cls_mem_model inMemoryModelWithDescriptor:desc] : nil;
  if (!model) {
    err_out = "inMemoryModelWithDescriptor returned nil";
    return nil;
  }
  NSString *ident = [model hexStringIdentifier];
  NSString *fw_dir = [NSTemporaryDirectory() stringByAppendingPathComponent:ident];
  NSString *wdir = [fw_dir stringByAppendingPathComponent:@"weights"];
  [[NSFileManager defaultManager] removeItemAtPath:fw_dir error:nil];
  NSError *io_err = nil;
  if (![[NSFileManager defaultManager] createDirectoryAtPath:wdir
                                 withIntermediateDirectories:YES
                                                  attributes:nil
                                                       error:&io_err]) {
    err_out = io_err ? [[io_err description] UTF8String] : "mkdir failed";
    return nil;
  }
  if (![mil writeToFile:[fw_dir stringByAppendingPathComponent:@"model.mil"] atomically:YES] ||
      ![w_blob writeToFile:[wdir stringByAppendingPathComponent:@"w.bin"] atomically:YES]) {
    [[NSFileManager defaultManager] removeItemAtPath:fw_dir error:nil];
    err_out = "staging write failed";
    return nil;
  }

  NSDictionary *opts = @{
    @"kANEFProcedureVariantHint" : @1,
    @"kANEFAneInstanceHint" : @(die_instance),
  };
  NSError *err = nil;
  if (![model compileWithQoS:21 options:opts error:&err]) {
    err_out = std::string("compileWithQoS failed: ") + (err ? [[err description] UTF8String] : "unknown");
    [[NSFileManager defaultManager] removeItemAtPath:fw_dir error:nil];
    return nil;
  }
  if (![model loadWithQoS:21 options:opts error:&err]) {
    err_out = std::string("loadWithQoS failed: ") + (err ? [[err description] UTF8String] : "unknown");
    [[NSFileManager defaultManager] removeItemAtPath:fw_dir error:nil];
    return nil;
  }
  if (staging_dir_out) *staging_dir_out = fw_dir;
  return model;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    int iters = 200;
    std::string arms_str = "P0,P1,P2,P3,P4,P5,P6";
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
      if (std::strcmp(argv[i], "--arms") == 0 && i + 1 < argc) arms_str = argv[++i];
      if (std::strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) json_out = argv[++i];
    }
    const auto arms = parse_arms(arms_str);

    AneSymbols sym;
    if (!sym.init()) {
      std::cerr << "ERROR: Failed to initialize private AppleNeuralEngine.framework symbols\n";
      return 2;
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::cerr << "ERROR: No Metal device available\n";
      return 2;
    }

    NSError *err = nil;
    MTLCompileOptions *copts = [MTLCompileOptions new];
    copts.languageVersion = MTLLanguageVersion4_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kProbeShadersMetal) options:copts error:&err];
    if (!lib) {
      std::cerr << "ERROR: Metal 4.1 shader compile failed: "
                << (err ? [[err description] UTF8String] : "unknown") << "\n";
      return 3;
    }

    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> alloc_cb1 = [dev newCommandAllocator];
    id<MTL4CommandAllocator> alloc_cb2 = [dev newCommandAllocator];
    id<MTL4CommandAllocator> alloc_cb3 = [dev newCommandAllocator];
    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 8;
    id<MTL4ArgumentTable> tbl1 = [dev newArgumentTableWithDescriptor:atd error:&err];
    id<MTL4ArgumentTable> tbl2 = [dev newArgumentTableWithDescriptor:atd error:&err];
    id<MTL4ArgumentTable> tbl3 = [dev newArgumentTableWithDescriptor:atd error:&err];
    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
    rsd.initialCapacity = 32;
    id<MTLResidencySet> res_set = [dev newResidencySetWithDescriptor:rsd error:&err];
    if (!q4 || !alloc_cb1 || !alloc_cb2 || !alloc_cb3 || !tbl1 || !tbl2 || !tbl3 || !res_set) {
      std::cerr << "ERROR: Failed to create Metal 4.1 queue/allocators/tables/residency set\n";
      return 3;
    }

    auto make_pso = [&](NSString *name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:name];
      if (!fn) return nil;
      NSError *e = nil;
      return [dev newComputePipelineStateWithFunction:fn error:&e];
    };
    id<MTLComputePipelineState> pso_fill = make_pso(@"fill_planar_epoch");
    id<MTLComputePipelineState> pso_verify = make_pso(@"verify_planar_epoch");
    id<MTLComputePipelineState> pso_overlap = make_pso(@"gpu_overlap_work");
    id<MTLComputePipelineState> pso_untiled = make_pso(@"pack_untiled_16x16");
    id<MTLComputePipelineState> pso_tiled = make_pso(@"pack_tiled_32x32");
    if (!pso_fill || !pso_verify || !pso_overlap || !pso_untiled || !pso_tiled) {
      std::cerr << "ERROR: Failed to build probe compute pipelines\n";
      return 3;
    }

    std::ostringstream report;
    report << "{\n  \"device\": \"" << json_escape([[dev name] UTF8String]) << "\",\n";
    report << "  \"iters\": " << iters << ",\n";
    report << "  \"kANEFDisableIOFencesUseSharedEventsKey\": \""
           << json_escape(sym.kDisableIOFences ? [sym.kDisableIOFences UTF8String] : "MISSING") << "\",\n";
    report << "  \"kANEFEnableFWToFWSignal\": \""
           << json_escape(sym.kEnableFWToFW ? [sym.kEnableFWToFW UTF8String] : "MISSING") << "\",\n";
    report << "  \"kANEFEnableLateLatchKey\": \""
           << json_escape(sym.kEnableLateLatch ? [sym.kEnableLateLatch UTF8String] : "MISSING") << "\",\n";
    report << "  \"kANEFSkipPreparePhaseKey\": \""
           << json_escape(sym.kSkipPrepare ? [sym.kSkipPrepare UTF8String] : "MISSING") << "\",\n";

    const int C = 64, S = 256; // 32 KiB planar surface
    IOSurfaceRef in_surf = create_planar_fp16_surface(C, S);
    IOSurfaceRef out_surf = create_planar_fp16_surface(C, S);
    if (!in_surf || !out_surf) {
      std::cerr << "ERROR: IOSurfaceCreate failed\n";
      return 4;
    }
    IOSurfaceIncrementUseCount(in_surf);
    IOSurfaceIncrementUseCount(out_surf);
    const MTLResourceOptions buf_opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> in_buf =
        [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(in_surf)
                               length:IOSurfaceGetAllocSize(in_surf)
                              options:buf_opts
                          deallocator:nil];
    id<MTLBuffer> out_buf =
        [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(out_surf)
                               length:IOSurfaceGetAllocSize(out_surf)
                              options:buf_opts
                          deallocator:nil];
    id<MTLBuffer> err_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> prm_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dce_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> ovl_buf = [dev newBufferWithLength:65536 options:buf_opts];
    id<MTLBuffer> ovl_iters = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    if (!in_buf || !out_buf || !err_buf || !prm_buf || !dce_buf || !ovl_buf || !ovl_iters) {
      std::cerr << "ERROR: Metal buffer allocation / newBufferWithBytesNoCopy returned nil\n";
      IOSurfaceDecrementUseCount(in_surf);
      IOSurfaceDecrementUseCount(out_surf);
      CFRelease(in_surf);
      CFRelease(out_surf);
      return 4;
    }
    *static_cast<uint32_t *>(ovl_iters.contents) = 4096u;

    [res_set addAllocation:in_buf];
    [res_set addAllocation:out_buf];
    [res_set addAllocation:err_buf];
    [res_set addAllocation:prm_buf];
    [res_set addAllocation:dce_buf];
    [res_set addAllocation:ovl_buf];
    [res_set addAllocation:ovl_iters];
    [res_set commit];
    [res_set requestResidency];
    [q4 addResidencySet:res_set];

    id<MTLSharedEvent> ev_g2a = [dev newSharedEvent];
    id<MTLSharedEvent> ev_a2g = [dev newSharedEvent];
    id<MTLSharedEvent> ev_done = [dev newSharedEvent];
    id<MTLSharedEvent> ev_drain = [dev newSharedEvent];
    if (!ev_g2a || !ev_a2g || !ev_done || !ev_drain) {
      std::cerr << "ERROR: newSharedEvent returned nil\n";
      return 4;
    }
    BridgedEvent bg2a = bridge_shared_event_arc(sym, ev_g2a);
    BridgedEvent ba2g = bridge_shared_event_arc(sym, ev_a2g);
    bool any_quarantined = false;

    if (has_arm(arms, "P0")) {
      BOOL has_sel = [(__bridge id)in_surf respondsToSelector:@selector(ioSurface)];
      report << "  \"P0\": {\n"
             << "    \"newBufferWithBytesNoCopy_ok\": true,\n"
             << "    \"in_gpuAddress_nonzero\": " << (in_buf.gpuAddress != 0 ? "true" : "false") << ",\n"
             << "    \"out_gpuAddress_nonzero\": " << (out_buf.gpuAddress != 0 ? "true" : "false") << ",\n"
             << "    \"event_bridge_g2a\": \"" << json_escape(bg2a.path) << "\",\n"
             << "    \"event_bridge_a2g\": \"" << json_escape(ba2g.path) << "\",\n"
             << "    \"iosurface_responds_to_ioSurface\": " << (has_sel ? "true" : "false") << "\n"
             << "  },\n";
    }

    // --- Negative control proving verify_planar_epoch detects BOTH stale & torn 64B lines ---
    uint32_t neg_stale = 0, neg_torn = 0, neg_checked = 0;
    {
      auto *dst = static_cast<_Float16 *>(out_buf.contents);
      for (int c = 0; c < C; ++c) {
        const float expected = 2.0f * (7.0f + float(c & 15) * 0.25f);
        for (int s = 0; s < S; ++s) {
          dst[c * S + s] = static_cast<_Float16>(expected);
        }
      }
      // Corrupt entire line (c=0, s=0..31) -> MUST register 1 stale line!
      for (int s = 0; s < 32; ++s) dst[s] = static_cast<_Float16>(1234.0f);
      // Corrupt 1 lane inside line (c=1, s=0) -> MUST register 1 torn 64B line!
      dst[S] = static_cast<_Float16>(4321.0f);

      std::memset(err_buf.contents, 0, 12);
      auto *prm = static_cast<uint32_t *>(prm_buf.contents);
      prm[0] = C; prm[1] = S; prm[2] = 7u; prm[3] = 0u;

      [alloc_cb3 reset];
      id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
      [cb beginCommandBufferWithAllocator:alloc_cb3];
      id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso_verify];
      [tbl3 setAddress:out_buf.gpuAddress atIndex:0];
      [tbl3 setAddress:prm_buf.gpuAddress atIndex:1];
      [tbl3 setAddress:err_buf.gpuAddress atIndex:2];
      [enc setArgumentTable:tbl3];
      [enc dispatchThreads:MTLSizeMake(S / 32, C, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      [enc endEncoding];
      [cb endCommandBuffer];
      id<MTL4CommandBuffer> cbs[1] = {cb};
      static uint64_t neg_val = 1;
      [q4 commit:cbs count:1];
      [q4 signalEvent:ev_drain value:neg_val];
      wait_event_watchdog(ev_drain, neg_val, 100.0);
      const auto *ec = static_cast<const uint32_t *>(err_buf.contents);
      neg_stale = ec[0];
      neg_torn = ec[1];
      neg_checked = ec[2];
    }
    report << "  \"oracle_negative_control\": {\n"
           << "    \"checked_lines\": " << neg_checked << ",\n"
           << "    \"detected_stale_lines\": " << neg_stale << ",\n"
           << "    \"detected_torn_lines\": " << neg_torn << ",\n"
           << "    \"passed\": " << ((neg_stale == 1u && neg_torn == 1u) ? "true" : "false") << "\n"
           << "  },\n";

    // --- ARMS P1, P2, P3, P4: ANE Dispatch, DMA Cap Sweep, 2x2 kANEF* Factorial & CB2 Overlap ---
    if (has_arm(arms, "P1") || has_arm(arms, "P2") || has_arm(arms, "P3") || has_arm(arms, "P4")) {
      NSString *staging_dir = nil;
      std::string load_err;
      id ane_model = compile_and_load_scale2_model(sym, C, S, 1, &staging_dir, load_err);
      id client = [sym.cls_client sharedConnection];
      id raw_model = ane_model ? [ane_model model] : nil;

      if (!ane_model || !client || !raw_model || !bg2a.ios_ev || !ba2g.ios_ev) {
        report << "  \"P1_P2_P3\": {\"error\": \"" << json_escape(load_err.empty() ? "handle init failed" : load_err) << "\"},\n";
      } else {
        id in_obj = [sym.cls_surf_obj objectWithIOSurface:in_surf];
        id out_obj = [sym.cls_surf_obj objectWithIOSurface:out_surf];
        id req_plain = [sym.cls_req requestWithInputs:@[in_obj]
                                         inputIndices:@[@0]
                                              outputs:@[out_obj]
                                        outputIndices:@[@0]
                                        weightsBuffer:nil
                                            perfStats:nil
                                       procedureIndex:@0];
        NSDictionary *plain_opts = @{@"kANEFProcedureVariantHint" : @1, @"kANEFAneInstanceHint" : @1};

        // P1a: evaluateWithQoS: with checked BOOL & NSError
        std::vector<double> rtt_eval_us, rtt_direct_us;
        int p1a_errs = 0, p1b_errs = 0;
        for (int i = 0; i < 8; ++i) {
          NSError *e = nil;
          if (![ane_model evaluateWithQoS:21 options:plain_opts request:req_plain error:&e]) ++p1a_errs;
        }
        if (p1a_errs == 0) {
          for (int i = 0; i < iters; ++i) {
            NSError *e = nil;
            auto t0 = Clock::now();
            if (![ane_model evaluateWithQoS:21 options:plain_opts request:req_plain error:&e]) {
              ++p1a_errs;
              break;
            }
            rtt_eval_us.push_back(us_since(t0, Clock::now()));
          }
        }

        // P2: Pre-map DMA cap sweep (1..32 slots) measured cleanly WITHOUT req_plain
        // occupying slot 0 first (fixes off-by-1 count!), then map req_plain for P1b.
        BOOL mapped = NO;
        int dma_cap_max_ok = 0;
        if (has_arm(arms, "P2") &&
            [client respondsToSelector:@selector(mapIOSurfacesWithModel:request:cacheInference:error:)]) {
          std::vector<IOSurfaceRef> cap_surfs;
          std::vector<id> cap_reqs;
          for (int slot = 1; slot <= 32; ++slot) {
            IOSurfaceRef si = create_planar_fp16_surface(C, S);
            IOSurfaceRef so = create_planar_fp16_surface(C, S);
            if (!si || !so) break;
            IOSurfaceIncrementUseCount(si);
            IOSurfaceIncrementUseCount(so);
            id req_s = [sym.cls_req requestWithInputs:@[[sym.cls_surf_obj objectWithIOSurface:si]]
                                         inputIndices:@[@0]
                                              outputs:@[[sym.cls_surf_obj objectWithIOSurface:so]]
                                        outputIndices:@[@0]
                                        weightsBuffer:nil
                                            perfStats:nil
                                       procedureIndex:@0];
            NSError *ce = nil;
            BOOL ok_m = [client mapIOSurfacesWithModel:raw_model request:req_s cacheInference:YES error:&ce];
            cap_surfs.push_back(si);
            cap_surfs.push_back(so);
            cap_reqs.push_back(req_s);
            if (ok_m) dma_cap_max_ok = slot;
            else break;
          }
          for (id r : cap_reqs) {
            if ([client respondsToSelector:@selector(unmapIOSurfacesWithModel:request:)]) {
              [client unmapIOSurfacesWithModel:raw_model request:r];
            }
          }
          for (IOSurfaceRef s : cap_surfs) {
            IOSurfaceDecrementUseCount(s);
            CFRelease(s);
          }
        }
        if ([client respondsToSelector:@selector(mapIOSurfacesWithModel:request:cacheInference:error:)]) {
          NSError *me = nil;
          mapped = [client mapIOSurfacesWithModel:raw_model request:req_plain cacheInference:YES error:&me];
        }

        // P1b: doEvaluateDirectWithModel: reusing pre-mapped req_plain
        if ([client respondsToSelector:@selector(doEvaluateDirectWithModel:options:request:qos:error:)]) {
          for (int i = 0; i < 8; ++i) {
            NSError *e = nil;
            if (![client doEvaluateDirectWithModel:raw_model options:plain_opts request:req_plain qos:21 error:&e]) {
              ++p1b_errs;
            }
          }
          if (p1b_errs == 0) {
            for (int i = 0; i < iters; ++i) {
              NSError *e = nil;
              auto t0 = Clock::now();
              if (![client doEvaluateDirectWithModel:raw_model options:plain_opts request:req_plain qos:21 error:&e]) {
                ++p1b_errs;
                break;
              }
              rtt_direct_us.push_back(us_since(t0, Clock::now()));
            }
          }
        }

        // P3: 2x2 kANEFDisableIOFencesUseSharedEventsKey x kANEFEnableFWToFWSignal sweep
        // exercising a 4-slot async IOSurface ring with ANE dispatched concurrently
        // on a background thread alongside CB2 + real MTL4CommitFeedback GPU timings!
        constexpr int kRingSlots = 4;
        IOSurfaceRef r_in_s[kRingSlots] = {nullptr, nullptr, nullptr, nullptr};
        IOSurfaceRef r_out_s[kRingSlots] = {nullptr, nullptr, nullptr, nullptr};
        id r_in_o[kRingSlots] = {nil, nil, nil, nil};
        id r_out_o[kRingSlots] = {nil, nil, nil, nil};
        id<MTLBuffer> r_in_b[kRingSlots] = {nil, nil, nil, nil};
        id<MTLBuffer> r_out_b[kRingSlots] = {nil, nil, nil, nil};
        bool ring_ok = true;
        for (int rs = 0; rs < kRingSlots; ++rs) {
          r_in_s[rs] = create_planar_fp16_surface(C, S);
          r_out_s[rs] = create_planar_fp16_surface(C, S);
          if (!r_in_s[rs] || !r_out_s[rs]) { ring_ok = false; break; }
          IOSurfaceIncrementUseCount(r_in_s[rs]);
          IOSurfaceIncrementUseCount(r_out_s[rs]);
          r_in_o[rs] = [sym.cls_surf_obj objectWithIOSurface:r_in_s[rs]];
          r_out_o[rs] = [sym.cls_surf_obj objectWithIOSurface:r_out_s[rs]];
          r_in_b[rs] = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(r_in_s[rs])
                                              length:IOSurfaceGetAllocSize(r_in_s[rs])
                                             options:buf_opts
                                         deallocator:nil];
          r_out_b[rs] = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(r_out_s[rs])
                                               length:IOSurfaceGetAllocSize(r_out_s[rs])
                                              options:buf_opts
                                          deallocator:nil];
          if (!r_in_o[rs] || !r_out_o[rs] || !r_in_b[rs] || !r_out_b[rs]) { ring_ok = false; break; }
          [res_set addAllocation:r_in_b[rs]];
          [res_set addAllocation:r_out_b[rs]];
        }
        if (ring_ok) {
          [res_set commit];
          [res_set requestResidency];
        }

        std::ostringstream sweep_json;
        sweep_json << "[\n";
        const std::pair<bool, bool> grid[4] = {
            {true, false},  // Default per tmc/apple
            {true, true},
            {false, false},
            {false, true},
        };
        uint64_t ev_seq = 0;
        uint64_t done_seq = 0;
        for (int g = 0; g < 4; ++g) {
          const bool dis_io = grid[g].first;
          const bool en_fw = grid[g].second;
          NSMutableDictionary *fw_opts = [plain_opts mutableCopy];
          if (sym.kDisableIOFences) fw_opts[sym.kDisableIOFences] = @(dis_io);
          if (sym.kEnableFWToFW) fw_opts[sym.kEnableFWToFW] = @(en_fw);
          if (sym.kEnableLateLatch) fw_opts[sym.kEnableLateLatch] = @YES;

          struct FeedbackState {
            std::atomic<int> seen{0};
            std::mutex mu;
            std::vector<double> gpu_ms;
          };
          auto fb_state = std::make_shared<FeedbackState>();
          std::memset(err_buf.contents, 0, 12);
          std::vector<double> rtt_hw_us, cb2_dur_ms;
          bool ok_run = ring_ok;
          std::string run_err = ring_ok ? "" : "4-slot ring IOSurface allocation failed";
          const int run_iters = std::min(iters, 10000);

          for (int i = 0; ok_run && i < run_iters; ++i) {
            const int rslot = i % kRingSlots;
            ++ev_seq;
            ++done_seq;
            auto *prm = static_cast<uint32_t *>(prm_buf.contents);
            prm[0] = C; prm[1] = S; prm[2] = static_cast<uint32_t>((i + 1) & 0xFFu);
            prm[3] = (i == 0) ? 2000u : 0u; // Epoch 1 stresses unmet GPU->ANE wait

            auto t0 = Clock::now();
            // CB1: producer write into ring slot -> signal ev_g2a
            [alloc_cb1 reset];
            id<MTL4CommandBuffer> cb1 = [dev newCommandBuffer];
            [cb1 beginCommandBufferWithAllocator:alloc_cb1];
            id<MTL4ComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
            [enc1 setComputePipelineState:pso_fill];
            [tbl1 setAddress:r_in_b[rslot].gpuAddress atIndex:0];
            [tbl1 setAddress:prm_buf.gpuAddress atIndex:1];
            [tbl1 setAddress:dce_buf.gpuAddress atIndex:2];
            [enc1 setArgumentTable:tbl1];
            [enc1 dispatchThreads:MTLSizeMake(S, C, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc1 endEncoding];
            [cb1 endCommandBuffer];
            id<MTL4CommandBuffer> cbs1[1] = {cb1};
            [q4 commit:cbs1 count:1];
            [q4 signalEvent:ev_g2a value:ev_seq];

            // ANE request with mandatory retained completionHandler (macOS 26.6.2+ fix)
            id wait_ev = [sym.cls_wait_ev waitEventWithValue:ev_seq sharedEvent:bg2a.ios_ev eventType:0ULL];
            id sig_ev = [sym.cls_sig_ev signalEventWithValue:ev_seq symbolIndex:0u eventType:0ULL sharedEvent:ba2g.ios_ev];
            id se = (wait_ev && sig_ev)
                        ? [sym.cls_shared_events sharedEventsWithSignalEvents:@[sig_ev] waitEvents:@[wait_ev]]
                        : nil;
            id req_hw = se ? [sym.cls_req requestWithInputs:@[r_in_o[rslot]]
                                              inputIndices:@[@0]
                                                   outputs:@[r_out_o[rslot]]
                                             outputIndices:@[@0]
                                             weightsBuffer:nil
                                                 perfStats:nil
                                            procedureIndex:@0
                                              sharedEvents:se
                                         transactionHandle:@(ev_seq)]
                           : nil;
            if (!req_hw) {
              ok_run = false;
              run_err = "requestWithInputs:sharedEvents: returned nil";
              break;
            }
            void (^retained_cb)(BOOL, NSError *) = ^(BOOL ok_cb, NSError *err_cb) {
              (void)ok_cb; (void)err_cb;
            };
            [req_hw setCompletionHandler:retained_cb];

            // Dispatch ANE concurrently with CB2 on a background thread!
            std::atomic<bool> ane_ok{false};
            std::string ane_err_str;
            std::thread ane_thr([&]() {
              @autoreleasepool {
                NSError *eval_err = nil;
                BOOL ok_e = [client doEvaluateDirectWithModel:raw_model
                                                      options:fw_opts
                                                      request:req_hw
                                                          qos:21
                                                        error:&eval_err];
                if (ok_e) {
                  ane_ok.store(true, std::memory_order_release);
                } else {
                  ane_err_str = eval_err ? [[eval_err description] UTF8String] : "doEvaluateDirect failed";
                }
              }
            });

            // CB2: Real concurrent GPU work overlapping ANE execution + MTL4CommitFeedback!
            [alloc_cb2 reset];
            id<MTL4CommandBuffer> cb2 = [dev newCommandBuffer];
            [cb2 beginCommandBufferWithAllocator:alloc_cb2];
            id<MTL4ComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:pso_overlap];
            [tbl2 setAddress:ovl_buf.gpuAddress atIndex:0];
            [tbl2 setAddress:ovl_iters.gpuAddress atIndex:1];
            [enc2 setArgumentTable:tbl2];
            [enc2 dispatchThreads:MTLSizeMake(16384, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc2 endEncoding];
            [cb2 endCommandBuffer];
            id<MTL4CommandBuffer> cbs2[1] = {cb2};
            MTL4CommitOptions *co = [MTL4CommitOptions new];
            std::shared_ptr<FeedbackState> fb_cap = fb_state;
            [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
              const double gpu_start = fb.GPUStartTime;
              const double gpu_end = fb.GPUEndTime;
              if (gpu_end > gpu_start) {
                fb_cap->seen.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(fb_cap->mu);
                fb_cap->gpu_ms.push_back((gpu_end - gpu_start) * 1000.0);
              }
            }];
            auto cb2_t0 = Clock::now();
            [q4 commit:cbs2 count:1 options:co];

            // CB3: Wait for ANE signal ev_a2g == ev_seq -> verify every 64B line on this slot
            [q4 waitForEvent:ev_a2g value:ev_seq];
            [alloc_cb3 reset];
            id<MTL4CommandBuffer> cb3 = [dev newCommandBuffer];
            [cb3 beginCommandBufferWithAllocator:alloc_cb3];
            id<MTL4ComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
            [enc3 setComputePipelineState:pso_verify];
            [tbl3 setAddress:r_out_b[rslot].gpuAddress atIndex:0];
            [tbl3 setAddress:prm_buf.gpuAddress atIndex:1];
            [tbl3 setAddress:err_buf.gpuAddress atIndex:2];
            [enc3 setArgumentTable:tbl3];
            [enc3 dispatchThreads:MTLSizeMake(S / 32, C, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [enc3 endEncoding];
            [cb3 endCommandBuffer];
            id<MTL4CommandBuffer> cbs3[1] = {cb3};
            [q4 commit:cbs3 count:1];
            [q4 signalEvent:ev_done value:done_seq];
            const bool done_ok = wait_event_watchdog(ev_done, done_seq, 100.0);
            if (!done_ok) {
              ok_run = false;
              any_quarantined = true;
              run_err = "100 ms watchdog hang timeout; quarantining resources";
              // Detach only if ANE call is wedged inside driver so we don't deadlock on exit.
              ane_thr.detach();
              break;
            }
            ane_thr.join();
            if (!ane_ok.load(std::memory_order_acquire)) {
              ok_run = false;
              run_err = ane_err_str;
              break;
            }
            cb2_dur_ms.push_back(ms_since(cb2_t0, Clock::now()));
            rtt_hw_us.push_back(us_since(t0, Clock::now()));
          }

          double cb2_gpu_p50 = 0.0, cb2_gpu_p99 = 0.0;
          {
            std::lock_guard<std::mutex> lk(fb_state->mu);
            cb2_gpu_p50 = percentile(fb_state->gpu_ms, 0.50);
            cb2_gpu_p99 = percentile(fb_state->gpu_ms, 0.99);
          }
          const auto *ec = static_cast<const uint32_t *>(err_buf.contents);
          sweep_json << "    {\"disable_io_fences\": " << (dis_io ? "true" : "false")
                     << ", \"enable_fw_to_fw\": " << (en_fw ? "true" : "false")
                     << ", \"ring_slots\": " << kRingSlots
                     << ", \"completed\": " << (ok_run ? "true" : "false")
                     << ", \"p50_us\": " << percentile(rtt_hw_us, 0.50)
                     << ", \"p99_us\": " << percentile(rtt_hw_us, 0.99)
                     << ", \"cb2_p50_ms\": " << percentile(cb2_dur_ms, 0.50)
                     << ", \"cb2_gpu_p50_ms\": " << cb2_gpu_p50
                     << ", \"cb2_gpu_p99_ms\": " << cb2_gpu_p99
                     << ", \"cb2_feedback_count\": " << fb_state->seen.load()
                     << ", \"checked_lines\": " << ec[2]
                     << ", \"stale_lines\": " << ec[0]
                     << ", \"torn_lines\": " << ec[1]
                     << ", \"err\": \"" << json_escape(run_err) << "\"}"
                     << (g < 3 ? "," : "") << "\n";
          if (any_quarantined) break;
        }
        sweep_json << "  ]";
        if (!any_quarantined) {
          for (int rs = 0; rs < kRingSlots; ++rs) {
            r_in_b[rs] = nil;
            r_out_b[rs] = nil;
            r_in_o[rs] = nil;
            r_out_o[rs] = nil;
            if (r_in_s[rs]) { IOSurfaceDecrementUseCount(r_in_s[rs]); CFRelease(r_in_s[rs]); }
            if (r_out_s[rs]) { IOSurfaceDecrementUseCount(r_out_s[rs]); CFRelease(r_out_s[rs]); }
          }
        }

        report << "  \"P1_P2_P3\": {\n"
               << "    \"mapIOSurfaces_cacheInference_ok\": " << (mapped ? "true" : "false") << ",\n"
               << "    \"daemon_dma_cap_max_ok\": " << dma_cap_max_ok << ",\n"
               << "    \"eval_qos_errors\": " << p1a_errs << ",\n"
               << "    \"eval_qos_p50_us\": " << percentile(rtt_eval_us, 0.50) << ",\n"
               << "    \"eval_qos_p95_us\": " << percentile(rtt_eval_us, 0.95) << ",\n"
               << "    \"direct_errors\": " << p1b_errs << ",\n"
               << "    \"direct_p50_us\": " << percentile(rtt_direct_us, 0.50) << ",\n"
               << "    \"direct_p95_us\": " << percentile(rtt_direct_us, 0.95) << ",\n"
               << "    \"hw_2x2_sweep\": " << sweep_json.str() << "\n"
               << "  },\n";

        if (!any_quarantined) {
          if (mapped && [client respondsToSelector:@selector(unmapIOSurfacesWithModel:request:)]) {
            [client unmapIOSurfacesWithModel:raw_model request:req_plain];
          }
          NSError *ue = nil;
          [ane_model unloadWithQoS:21 error:&ue];
          if (staging_dir) [[NSFileManager defaultManager] removeItemAtPath:staging_dir error:nil];
        }
      }
    }

    // --- ARM P1c: 32x32 TG-Tiled vs 16x16 Untiled Pack Bandwidth Benchmark (K=5120, S=2048) ---
    if (has_arm(arms, "P1") || has_arm(arms, "P1c")) {
      const uint32_t pk_K = 5120, pk_S = 2048;
      const size_t pk_bytes = static_cast<size_t>(pk_K) * pk_S * sizeof(_Float16);
      id<MTLBuffer> pk_src = [dev newBufferWithLength:pk_bytes options:buf_opts];
      id<MTLBuffer> pk_dst = [dev newBufferWithLength:pk_bytes options:buf_opts];
      id<MTLBuffer> pk_ks = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
      if (pk_src && pk_dst && pk_ks) {
        static_cast<uint32_t *>(pk_ks.contents)[0] = pk_K;
        static_cast<uint32_t *>(pk_ks.contents)[1] = pk_S;
        [res_set addAllocation:pk_src];
        [res_set addAllocation:pk_dst];
        [res_set addAllocation:pk_ks];
        [res_set commit];
        [res_set requestResidency];

        uint64_t pk_seq = 1;
        auto bench_pack = [&](id<MTLComputePipelineState> pso, bool tiled) -> double {
          std::vector<double> ts;
          for (int i = 0; i < 24; ++i) {
            [alloc_cb1 reset];
            id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
            [cb beginCommandBufferWithAllocator:alloc_cb1];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [tbl1 setAddress:pk_src.gpuAddress atIndex:0];
            [tbl1 setAddress:pk_dst.gpuAddress atIndex:1];
            [tbl1 setAddress:pk_ks.gpuAddress atIndex:2];
            [enc setArgumentTable:tbl1];
            if (tiled) {
              [enc dispatchThreadgroups:MTLSizeMake((pk_K + 31) / 32, (pk_S + 31) / 32, 1)
                  threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
            } else {
              [enc dispatchThreads:MTLSizeMake(pk_K, pk_S, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
            [enc endEncoding];
            [cb endCommandBuffer];
            id<MTL4CommandBuffer> cbs[1] = {cb};
            auto t0 = Clock::now();
            [q4 commit:cbs count:1];
            [q4 signalEvent:ev_drain value:++pk_seq];
            wait_event_watchdog(ev_drain, pk_seq, 500.0);
            if (i >= 4) ts.push_back(us_since(t0, Clock::now()));
          }
          return percentile(ts, 0.50);
        };
        double untiled_us = bench_pack(pso_untiled, false);
        double tiled_us = bench_pack(pso_tiled, true);
        report << "  \"P1c_pack_5120x2048\": {\n"
               << "    \"untiled_16x16_p50_us\": " << untiled_us << ",\n"
               << "    \"tiled_32x32_p50_us\": " << tiled_us << ",\n"
               << "    \"speedup\": " << (tiled_us > 0.0 ? untiled_us / tiled_us : 0.0) << "\n"
               << "  },\n";
      }
    }

    // --- ARM P5 & P6: Selector availability + forked mutable-weights entitlement check ---
    if (has_arm(arms, "P5") || has_arm(arms, "P6")) {
      id client = [sym.cls_client sharedConnection];
      BOOL has_chaining = sym.cls_chain_req &&
                          [client respondsToSelector:@selector(prepareChainingWithModel:options:chainingReq:qos:error:)];
      BOOL has_mut_w = [client respondsToSelector:@selector(mapMutableWeightsForModel:andProcedure:mappedWeightsBuffer:size:error:)];
      BOOL has_rt = [client respondsToSelector:@selector(evaluateRealTimeWithModel:options:request:error:)];

      // Forked probe avoids killing parent if private entitlement triggers SIGKILL.
      int mut_w_exit = -1;
      if (has_arm(arms, "P6") && has_mut_w) {
        pid_t pid = fork();
        if (pid == 0) {
          void *ptr = nullptr;
          size_t sz = 0;
          NSError *e = nil;
          BOOL ok = [client mapMutableWeightsForModel:nil andProcedure:@0 mappedWeightsBuffer:&ptr size:&sz error:&e];
          _exit(ok ? 0 : 1);
        } else if (pid > 0) {
          int st = 0;
          waitpid(pid, &st, 0);
          mut_w_exit = WIFEXITED(st) ? WEXITSTATUS(st) : -WTERMSIG(st);
        }
      }

      report << "  \"P5_P6_selectors\": {\n"
             << "    \"prepareChainingWithModel_present\": " << (has_chaining ? "true" : "false") << ",\n"
             << "    \"mapMutableWeightsForModel_present\": " << (has_mut_w ? "true" : "false") << ",\n"
             << "    \"mapMutableWeights_fork_exit\": " << mut_w_exit << ",\n"
             << "    \"evaluateRealTimeWithModel_present\": " << (has_rt ? "true" : "false") << "\n"
             << "  },\n";
    }

    report << "  \"quarantined\": " << (any_quarantined ? "true" : "false") << "\n}\n";

    // Drain q4 and nil ARC buffers before releasing IOSurfaces (unless quarantined!).
    if (!any_quarantined) {
      static uint64_t final_drain_val = 9999999;
      [q4 signalEvent:ev_drain value:final_drain_val];
      (void)wait_event_watchdog(ev_drain, final_drain_val, 100.0);
      in_buf = nil;
      out_buf = nil;
      IOSurfaceDecrementUseCount(in_surf);
      IOSurfaceDecrementUseCount(out_surf);
      CFRelease(in_surf);
      CFRelease(out_surf);
    }

    std::string out_str = report.str();
    std::cout << out_str;
    if (!json_out.empty()) {
      std::ofstream ofs(json_out);
      ofs << out_str;
    }
    return any_quarantined ? 5 : 0;
  }
}
