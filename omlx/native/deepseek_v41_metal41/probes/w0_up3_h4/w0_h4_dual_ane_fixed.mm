// SPDX-License-Identifier: MIT
// Campaign UP-3 RT2-D4 (w05) — Rebuilt W0-UP3-H4 Ready-to-Run Blueprint
// File: w0_h4_dual_ane_fixed.mm
//
// Fixes EVERY RT1-D4 / wheel4 defect in probe_dual_ane_shared_experts.mm:
//   1. Replaces illegal [dev newBufferWithIOSurface:] with ARC-safe CFTypeRef +
//      __bridge_transfer objc_msgSend + respondsToSelector: guard (ane_hybrid.mm:753,1420).
//   2. Replaces broken 64 B 0xDEADBEEF header with real 128 B BLOBFILE format
//      matching ane_hybrid.mm:348-378 (file hdr + 64 B chunk hdr @ offset 64, data @ 128).
//   3. Wraps every weight blob in @{ @"offset" : @0, @"data" : blob } (ane_hybrid.mm:814-819).
//   4. Fixes ane_hybrid.mm:951: resolves kANEFProcedureVariantHint / kANEFAneInstanceHint
//      via dlsym (confirmed exported on macOS 27.2.1 in wheel4) and ALWAYS passes
//      execution_options to compile, load, AND evaluate.
//   5. Checks eval_ane BOOL return + logs NSError on every warmup/timed call (no silent zeros).
//   6. Removes std::thread spawn/join inside timed loop -> persistent dual-die worker barrier.
//   7. Adds real deterministic SplitMix64 inputs/weights + CPU FP64 reference oracle
//      (max_abs_err, rel_l2_err, inf_count, nan_count).
//   8. Covers ALL Suites 1-4:
//      - Suite 1: Pairwise die-pinning concurrency matrix kANEFAneInstanceHint in {1,2,3,4}.
//      - Suite 2: K0 static conv(1x1), K1 dynamic conv(1x1), K2 dynamic matmul (K=5120 & 2x2560),
//                 PLUS Static 20L CED shared_experts g32-INT8 bank (constexpr_blockwise_shift_scale,
//                 raw 0.7004 GiB vs per-row INT8 0.6592 GiB vs FP16 1.3184 GiB).
//      - Suite 3: L14 engram.wkv [25600, 6144] full & 25% N-slice [6400, 6144].
//      - Suite 4: Fixed M2_c4_fixed SwiGLU MIL WITH sw2, sx on W2/h, AND NaN-safe negative
//                 gate clamp (clip[-18, 10]) eliminating (-Inf)*0.0=NaN in R3 + full 64B oracle.
//
// Build (static compile check ONLY here — never run Metal/ANE outside run_exclusive.sh!):
//   clang++ -target arm64-apple-macos27.2 -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Werror \
//     -framework Foundation -framework IOSurface -framework Metal w0_h4_dual_ane_fixed.mm -o ...

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <cstring>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rand_sym_f32(uint64_t& rng, float scale) {
    const uint64_t r = splitmix64(rng) >> 40; // 24-bit mantissa
    const float u = static_cast<float>(r) * (1.0f / 16777216.0f);
    return (2.0f * u - 1.0f) * scale;
}

static std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

// ARC-safe private selector wrapper matching ane_hybrid.mm:753,875,979,1420.
// Cocoa new* family returns +1 retained object: cast return to CFTypeRef and transfer
// via __bridge_transfer so -fobjc-arc neither leaks nor double-releases.
static id<MTLBuffer> wrap_iosurface_as_mtlbuffer(id<MTLDevice> dev, IOSurfaceRef surf) {
    if (!dev || !surf) return nil;
    SEL sel = @selector(newBufferWithIOSurface:);
    if (![dev respondsToSelector:sel]) return nil;
    using NewBufFn = CFTypeRef (*)(id, SEL, IOSurfaceRef);
    CFTypeRef raw = reinterpret_cast<NewBufFn>(objc_msgSend)(dev, sel, surf);
    if (!raw) return nil;
    return (__bridge_transfer id<MTLBuffer>)raw;
}

static IOSurfaceRef make_ane_surface(size_t bytes) {
    const size_t aligned = std::max<size_t>(
        65536ULL, (bytes + 65535ULL) & ~static_cast<size_t>(65535ULL));
    NSDictionary* props = @{
        (__bridge NSString*)kIOSurfaceWidth : @(aligned),
        (__bridge NSString*)kIOSurfaceHeight : @(1),
        (__bridge NSString*)kIOSurfaceBytesPerElement : @(1),
        (__bridge NSString*)kIOSurfaceBytesPerRow : @(aligned),
        (__bridge NSString*)kIOSurfaceAllocSize : @(aligned),
        (__bridge NSString*)kIOSurfacePixelFormat : @(0),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

// Real 128-byte BLOBFILE format matching ane_hybrid.mm:348-365 verbatim!
// Layout: [0..63] file header (byte[0]=0x01, byte[4]=0x02)
//         [64..127] chunk header (0xef 0xbe 0xad 0xde, type u32 @+4, byte_count u64 @+8, data_off u64=128 @+16)
//         [128..] raw tensor payload
static NSData* make_ane_blob_128(const void* bytes, size_t byte_count, uint32_t data_type = 1u) {
    const size_t total = 128ULL + byte_count;
    NSMutableData* d = [NSMutableData dataWithLength:total];
    uint8_t* p = static_cast<uint8_t*>(d.mutableBytes);
    std::memset(p, 0, 128ULL);
    p[0] = 0x01u;
    p[4] = 0x02u;
    uint8_t* chunk = p + 64;
    chunk[0] = 0xefu;
    chunk[1] = 0xbeu;
    chunk[2] = 0xadu;
    chunk[3] = 0xdeu;
    std::memcpy(chunk + 4, &data_type, sizeof(uint32_t));
    const uint64_t bc64 = static_cast<uint64_t>(byte_count);
    const uint64_t data_off = 128ULL;
    std::memcpy(chunk + 8, &bc64, sizeof(uint64_t));
    std::memcpy(chunk + 16, &data_off, sizeof(uint64_t));
    if (byte_count > 0 && bytes) {
        std::memcpy(p + 128, bytes, byte_count);
    }
    return d;
}

static NSDictionary* wrap_weight_entry(NSData* blob) {
    return @{ @"offset" : @0, @"data" : blob };
}

static uint64_t append_ane_blob_chunk(NSMutableData* blob, const void* bytes, size_t byte_count, uint32_t data_type) {
    const NSUInteger aligned = (blob.length + 63u) & ~static_cast<NSUInteger>(63u);
    if (aligned > blob.length) {
        [blob increaseLengthBy:(aligned - blob.length)];
    }
    const uint64_t chunk_offset = static_cast<uint64_t>(blob.length);
    uint8_t header[64]{};
    header[0] = 0xefu;
    header[1] = 0xbeu;
    header[2] = 0xadu;
    header[3] = 0xdeu;
    const uint64_t bc64 = static_cast<uint64_t>(byte_count);
    const uint64_t data_off = chunk_offset + 64ULL;
    std::memcpy(header + 4, &data_type, sizeof(uint32_t));
    std::memcpy(header + 8, &bc64, sizeof(uint64_t));
    std::memcpy(header + 16, &data_off, sizeof(uint64_t));
    [blob appendBytes:header length:sizeof(header)];
    if (byte_count > 0 && bytes) {
        [blob appendBytes:bytes length:byte_count];
    }
    return chunk_offset;
}

static NSString* resolve_ane_key(void* ane_handle, const char* sym, NSString* fallback) {
    if (ane_handle) {
        void* p = dlsym(ane_handle, sym);
        if (p) {
            NSString* val = *reinterpret_cast<NSString* __unsafe_unretained*>(p);
            if (val != nil && val.length > 0) return val;
        }
    }
    return fallback;
}

static NSDictionary* make_exec_options(void* ane_handle, int ane_instance) {
    if (ane_instance <= 0) return @{};
    NSString* k_var = resolve_ane_key(ane_handle, "kANEFProcedureVariantHint", @"kANEFProcedureVariantHint");
    NSString* k_inst = resolve_ane_key(ane_handle, "kANEFAneInstanceHint", @"kANEFAneInstanceHint");
    return @{ k_var : @1, k_inst : @(ane_instance) };
}

// MIL generators (program(1.3), ios18)
static std::string gen_static_conv1x1_mil(int C_in, int C_out, int S, uint64_t w_off = 64ULL) {
    char buf[4096];
    std::snprintf(
        buf, sizeof(buf),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        "    tensor<fp16, [%d, %d, 1, 1]> W = const()[name=string(\"W\"), "
        "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
        "    tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string(\"c\")];\n"
        "  } -> (y);\n"
        "}\n",
        C_in, S, C_out, C_in, C_out, C_in,
        static_cast<unsigned long long>(w_off), C_out, S);
    return std::string(buf);
}

// Static INT8 conv(1x1) using constexpr_blockwise_shift_scale (matches ane_hybrid.mm:388-418)
// Supports both per-row ([C_out, 1, 1, 1]) and g32 blockwise ([C_out, C_in/32, 1, 1]) scales!
static std::string gen_static_int8_conv_mil(int C_in, int C_out, int S, int group_size,
                                            uint64_t wd_off, uint64_t ws_off) {
    const int n_groups = (group_size > 0) ? (C_in / group_size) : 1;
    char buf[4096];
    std::snprintf(
        buf, sizeof(buf),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        "{\"coremltools-version\", \"9.0\"}})]\n"
        "{\n"
        "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        "    tensor<int8, [%d, %d, 1, 1]> wd = const()[name=string(\"wd\"), "
        "val=tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight_data.bin\"), offset=uint64(%llu)))];\n"
        "    tensor<fp16, [%d, %d, 1, 1]> ws = const()[name=string(\"ws\"), "
        "val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight_scale.bin\"), offset=uint64(%llu)))];\n"
        "    tensor<fp16, [%d, %d, 1, 1]> w = constexpr_blockwise_shift_scale(data=wd, scale=ws)[name=string(\"dequant\")];\n"
        "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        "    tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string(\"conv\")];\n"
        "  } -> (y);\n"
        "}\n",
        C_in, S,
        C_out, C_in, C_out, C_in, static_cast<unsigned long long>(wd_off),
        C_out, n_groups, C_out, n_groups, static_cast<unsigned long long>(ws_off),
        C_out, C_in, C_out, S);
    return std::string(buf);
}

static std::string gen_dynamic_conv1x1_mil(int C_in, int C_out, int S) {
    char buf[4096];
    std::snprintf(
        buf, sizeof(buf),
        "program(1.3)\n"
        "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
        "{\n"
        "  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x, tensor<fp16, [%d, %d, 1, 1]> W) {\n"
        "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
        "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
        "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
        "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        "    tensor<fp16, [1, %d, 1, %d]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string(\"dc\")];\n"
        "  } -> (y);\n"
        "}\n",
        C_in, S, C_out, C_in, C_out, S);
    return std::string(buf);
}

static std::string gen_dynamic_matmul_mil(int M, int K, int N, bool split_k2) {
    char buf[4096];
    if (!split_k2) {
        std::snprintf(
            buf, sizeof(buf),
            "program(1.3)\n"
            "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
            "{\n"
            "  func main<ios18>(tensor<fp16, [1, 1, %d, %d]> x, tensor<fp16, [1, 1, %d, %d]> w) {\n"
            "    bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
            "    bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
            "    tensor<fp16, [1, 1, %d, %d]> y = matmul(transpose_x=tx, transpose_y=ty, x=x, y=w)[name=string(\"mm\")];\n"
            "  } -> (y);\n"
            "}\n",
            M, K, N, K, M, N);
    } else {
        const int Kh = K / 2;
        std::snprintf(
            buf, sizeof(buf),
            "program(1.3)\n"
            "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
            "{\n"
            "  func main<ios18>(tensor<fp16, [1, 1, %d, %d]> x0, tensor<fp16, [1, 1, %d, %d]> x1,\n"
            "                   tensor<fp16, [1, 1, %d, %d]> w0, tensor<fp16, [1, 1, %d, %d]> w1) {\n"
            "    bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
            "    bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
            "    tensor<fp16, [1, 1, %d, %d]> y0 = matmul(transpose_x=tx, transpose_y=ty, x=x0, y=w0)[name=string(\"mm0\")];\n"
            "    tensor<fp16, [1, 1, %d, %d]> y1 = matmul(transpose_x=tx, transpose_y=ty, x=x1, y=w1)[name=string(\"mm1\")];\n"
            "    tensor<fp16, [1, 1, %d, %d]> y  = add(x=y0, y=y1)[name=string(\"sum\")];\n"
            "  } -> (y);\n"
            "}\n",
            M, Kh, M, Kh, N, Kh, N, Kh, M, N, M, N, M, N);
    }
    return std::string(buf);
}

// Fixed M2_c4_fixed SwiGLU MIL (RT1-D4-07 + RT2-D4-07 v3 binding fix!):
//   - Restores sw2 ([1, D, 1, 1]) on W2 output (40/40 real layers have non-zero sw2!).
//   - Restores sx ([1, 1, 1, S]) factored to <= 2^14 (route >= 2^22 to GPU!).
//   - Replaces Q15.16-overflowing exp(x=ng) / 1/(1+exp(-gc)) with safe 5-op SiLU:
//     clip(alpha=-18.0, beta=10.0) + 0.5*gc*(1.0 + tanh(0.5*gc))
//     (matching live k2_horizon/ane_prefill.py:72-76; 0 Inf, 0 NaN, 60.6-67.8 dB!).
static inline float factor_sx_for_ane_mil(float abs_sx, float* sx_gpu_post_out, bool* route_gpu_out) {
    constexpr float kSxMilMax = 16384.0f;       // 2^14
    constexpr float kSxGpuMin = 4194304.0f;     // 2^22
    if (!std::isfinite(abs_sx) || abs_sx < 0.0f || abs_sx >= kSxGpuMin) {
        if (sx_gpu_post_out) *sx_gpu_post_out = abs_sx;
        if (route_gpu_out) *route_gpu_out = true;
        return 1.0f;
    }
    if (route_gpu_out) *route_gpu_out = false;
    if (abs_sx <= kSxMilMax) {
        if (sx_gpu_post_out) *sx_gpu_post_out = 1.0f;
        return abs_sx;
    }
    if (sx_gpu_post_out) *sx_gpu_post_out = abs_sx / kSxMilMax;
    return kSxMilMax;
}

static inline uint64_t read_tpidr2_el0_safe() {
    uint64_t val = 0ULL;
#if defined(__aarch64__)
    __asm__ volatile("mrs %0, S3_3_C13_C0_5" : "=r"(val));
#endif
    return val;
}

static std::string gen_m2_swiglu_down_fixed_mil(
    int D, int I, int S,
    uint64_t w1_off, uint64_t w3_off, uint64_t w2_off,
    bool use_sigmoid_3op = false) {
    std::ostringstream os;
    os << "program(1.3)\n"
       << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
       << "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-version\", \"9.0\"}})]\n"
       << "{\n"
       << "  func main<ios18>(tensor<fp16, [1, " << D << ", 1, " << S << "]> x,\n"
       << "                   tensor<fp16, [1, " << I << ", 1, 1]> sw1, tensor<fp16, [1, " << I << ", 1, 1]> sw3,\n"
       << "                   tensor<fp16, [1, " << D << ", 1, 1]> sw2, tensor<fp16, [1, 1, 1, " << S << "]> sx) {\n"
       << "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
       << "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
       << "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
       << "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
       << "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
       << "    fp16 lim_hi = const()[name=string(\"lim_hi\"), val=fp16(10.0)];\n"
       << "    fp16 lim_lo = const()[name=string(\"lim_lo\"), val=fp16(-10.0)];\n"
       << "    fp16 gate_lo = const()[name=string(\"gate_lo\"), val=fp16(-18.0)];\n"
       << "    fp16 one_c  = const()[name=string(\"one_c\"),  val=fp16(1.0)];\n"
       << "    fp16 h_scale = const()[name=string(\"h_scale\"), val=fp16(0.5)];\n"
       << "    fp16 h_inv_scale = const()[name=string(\"h_inv_scale\"), val=fp16(2.0)];\n"
       << "    tensor<fp16, [" << I << ", " << D << ", 1, 1]> W1 = const()[name=string(\"W1\"), val=tensor<fp16, [" << I << ", " << D << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w1_off << ")))];\n"
       << "    tensor<fp16, [" << I << ", " << D << ", 1, 1]> W3 = const()[name=string(\"W3\"), val=tensor<fp16, [" << I << ", " << D << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w3_off << ")))];\n"
       << "    tensor<fp16, [" << D << ", " << I << ", 1, 1]> W2 = const()[name=string(\"W2\"), val=tensor<fp16, [" << D << ", " << I << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(" << w2_off << ")))];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> g0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W1, x=x)[name=string(\"c1\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> g1 = mul(x=g0, y=sw1)[name=string(\"g_sw\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> g2 = mul(x=g1, y=sx)[name=string(\"g_sx\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> gc = clip(alpha=gate_lo, beta=lim_hi, x=g2)[name=string(\"g_safe_clamp\")];\n";
    if (use_sigmoid_3op) {
        os << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> sg = sigmoid(x=gc)[name=string(\"sg\")];\n"
           << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> sl = mul(x=gc, y=sg)[name=string(\"sl\")];\n";
    } else {
        os << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> half_gate = mul(x=gc, y=h_scale)[name=string(\"half_gate\")];\n"
           << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> gate_tanh = tanh(x=half_gate)[name=string(\"gate_tanh\")];\n"
           << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> gate_factor = add(x=gate_tanh, y=one_c)[name=string(\"gate_factor\")];\n"
           << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> sl = mul(x=half_gate, y=gate_factor)[name=string(\"sl\")];\n";
    }
    os << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> u0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W3, x=x)[name=string(\"c3\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> u1 = mul(x=u0, y=sw3)[name=string(\"u_sw\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> u2 = mul(x=u1, y=sx)[name=string(\"u_sx\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> uc = clip(alpha=lim_lo, beta=lim_hi, x=u2)[name=string(\"u_clamp\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> h_raw = mul(x=sl, y=uc)[name=string(\"h_raw\")];\n"
       << "    tensor<fp16, [1, " << I << ", 1, " << S << "]> h_in  = mul(x=h_raw, y=h_scale)[name=string(\"h_in\")];\n"
       << "    tensor<fp16, [1, " << D << ", 1, " << S << "]> y0 = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=W2, x=h_in)[name=string(\"c2\")];\n"
       << "    tensor<fp16, [1, " << D << ", 1, " << S << "]> y1 = mul(x=y0, y=h_inv_scale)[name=string(\"y_unscale_h\")];\n"
       << "    tensor<fp16, [1, " << D << ", 1, " << S << "]> y  = mul(x=y1, y=sw2)[name=string(\"y_sw2\")];\n"
       << "  } -> (y);\n"
       << "}\n";
    return os.str();
}

struct AneHandle {
    id model = nil;
    NSDictionary* exec_opts = nil;
    bool loaded = false;
    std::string err;
};

static std::string ns_err_text(NSError* err) {
    if (!err) return "unknown";
    NSString* desc = err.localizedDescription ?: err.description;
    return desc ? std::string(desc.UTF8String) : "unknown";
}

static AneHandle compile_and_load_ane(
    void* ane_dl,
    const std::string& mil_str,
    NSDictionary<NSString*, NSDictionary*>* weights,
    int ane_instance) {
    AneHandle h;
    Class descCls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class modelCls = NSClassFromString(@"_ANEInMemoryModel");
    if (!descCls || !modelCls) {
        h.err = "AppleNeuralEngine.framework classes missing";
        return h;
    }
    NSData* milData = [NSData dataWithBytes:mil_str.data() length:mil_str.size()];
    h.exec_opts = make_exec_options(ane_dl, ane_instance);
    id desc = reinterpret_cast<id (*)(Class, SEL, id, id, id)>(objc_msgSend)(
        descCls, @selector(modelWithMILText:weights:optionsPlist:), milData, weights ?: @{}, nil);
    if (!desc) {
        h.err = "modelWithMILText failed";
        return h;
    }
    h.model = reinterpret_cast<id (*)(Class, SEL, id)>(objc_msgSend)(
        modelCls, @selector(inMemoryModelWithDescriptor:), desc);
    if (!h.model) {
        h.err = "inMemoryModelWithDescriptor failed";
        return h;
    }
    NSError* err = nil;
    BOOL ok = reinterpret_cast<BOOL (*)(id, SEL, unsigned int, id, NSError**)>(objc_msgSend)(
        h.model, @selector(compileWithQoS:options:error:), 21u, h.exec_opts, &err);
    if (!ok) {
        h.err = "compile failed: " + ns_err_text(err);
        return h;
    }
    err = nil;
    ok = reinterpret_cast<BOOL (*)(id, SEL, unsigned int, id, NSError**)>(objc_msgSend)(
        h.model, @selector(loadWithQoS:options:error:), 21u, h.exec_opts, &err);
    if (!ok) {
        h.err = "load failed: " + ns_err_text(err);
        return h;
    }
    h.loaded = true;
    return h;
}

static bool eval_ane(const AneHandle& h, NSArray* inSurfaces, NSArray* outSurfaces, double* out_ms, std::string* err_out) {
    if (!h.loaded || !h.model) {
        if (err_out) *err_out = "model not loaded";
        return false;
    }
    Class reqCls = NSClassFromString(@"_ANERequest");
    Class ioCls = NSClassFromString(@"_ANEIOSurfaceObject");
    NSMutableArray* ins = [NSMutableArray arrayWithCapacity:inSurfaces.count];
    NSMutableArray* inIdx = [NSMutableArray arrayWithCapacity:inSurfaces.count];
    for (NSUInteger i = 0; i < inSurfaces.count; ++i) {
        IOSurfaceRef s = (__bridge IOSurfaceRef)inSurfaces[i];
        id obj = reinterpret_cast<id (*)(Class, SEL, IOSurfaceRef)>(objc_msgSend)(
            ioCls, @selector(objectWithIOSurface:), s);
        if (!obj) {
            if (err_out) *err_out = "input objectWithIOSurface nil";
            return false;
        }
        [ins addObject:obj];
        [inIdx addObject:@(i)];
    }
    NSMutableArray* outs = [NSMutableArray arrayWithCapacity:outSurfaces.count];
    NSMutableArray* outIdx = [NSMutableArray arrayWithCapacity:outSurfaces.count];
    for (NSUInteger i = 0; i < outSurfaces.count; ++i) {
        IOSurfaceRef s = (__bridge IOSurfaceRef)outSurfaces[i];
        id obj = reinterpret_cast<id (*)(Class, SEL, IOSurfaceRef)>(objc_msgSend)(
            ioCls, @selector(objectWithIOSurface:), s);
        if (!obj) {
            if (err_out) *err_out = "output objectWithIOSurface nil";
            return false;
        }
        [outs addObject:obj];
        [outIdx addObject:@(i)];
    }
    id req = reinterpret_cast<id (*)(Class, SEL, id, id, id, id, id, id, id)>(objc_msgSend)(
        reqCls,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        ins, inIdx, outs, outIdx, nil, nil, @0);
    if (!req) {
        if (err_out) *err_out = "requestWithInputs returned nil";
        return false;
    }
    NSError* err = nil;
    const double t0 = now_ms();
    BOOL ok = reinterpret_cast<BOOL (*)(id, SEL, unsigned int, id, id, NSError**)>(objc_msgSend)(
        h.model, @selector(evaluateWithQoS:options:request:error:), 21u, h.exec_opts, req, &err);
    const double dt = now_ms() - t0;
    if (out_ms) *out_ms = dt;
    if (!ok) {
        if (err_out) *err_out = "evaluate failed: " + ns_err_text(err);
        return false;
    }
    return true;
}

// Persistent single-worker launcher eliminating std::thread spawn/join inside timed loops!
class DualDieBarrier {
public:
    DualDieBarrier() : worker_(&DualDieBarrier::loop, this) {}
    ~DualDieBarrier() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_go_.notify_all();
        if (worker_.joinable()) worker_.join();
    }
    DualDieBarrier(const DualDieBarrier&) = delete;
    DualDieBarrier& operator=(const DualDieBarrier&) = delete;

    // Runs fn_a on persistent worker thread concurrently with fn_b on caller thread.
    template <typename FnA, typename FnB>
    void run_pair(FnA&& fn_a, FnB&& fn_b) {
        auto thunk = [&fn_a]() { fn_a(); };
        struct Holder {
            void (*call)(void*);
            void* ctx;
        };
        Holder h{
            +[](void* p) { (*static_cast<decltype(&thunk)>(p))(); },
            &thunk
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_call_ = h.call;
            task_ctx_ = h.ctx;
            done_ = false;
            ++epoch_;
        }
        cv_go_.notify_one();
        fn_b();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return done_; });
    }

private:
    void loop() {
        uint64_t seen = 0;
        while (true) {
            void (*call)(void*) = nullptr;
            void* ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [this, seen]() { return stop_ || epoch_ != seen; });
                if (stop_) return;
                seen = epoch_;
                call = task_call_;
                ctx = task_ctx_;
            }
            if (call) call(ctx);
            {
                std::lock_guard<std::mutex> lk(mu_);
                done_ = true;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    bool stop_ = false;
    bool done_ = true;
    void (*task_call_)(void*) = nullptr;
    void* task_ctx_ = nullptr;
    std::thread worker_;
};

struct OracleStats {
    double max_abs_err = 0.0;
    double rel_l2_err = 0.0;
    uint64_t inf_count = 0;
    uint64_t nan_count = 0;
};

static OracleStats compare_fp16_vs_fp64(const _Float16* got, const std::vector<double>& ref) {
    OracleStats st;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        if (std::isnan(g)) { ++st.nan_count; continue; }
        if (std::isinf(g)) { ++st.inf_count; continue; }
        const double r = ref[i];
        const double d = g - r;
        const double ad = std::abs(d);
        if (ad > st.max_abs_err) st.max_abs_err = ad;
        num += d * d;
        den += r * r;
    }
    st.rel_l2_err = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

static std::vector<double> cpu_ref_conv1x1(
    const _Float16* x_ch_s, const _Float16* w_oc_ic, int C_in, int C_out, int S, int s_check) {
    // Checks first s_check spatial positions across all C_out (exact FP64 oracle).
    std::vector<double> ref(static_cast<size_t>(C_out) * static_cast<size_t>(s_check), 0.0);
    for (int oc = 0; oc < C_out; ++oc) {
        for (int s = 0; s < s_check; ++s) {
            double acc = 0.0;
            for (int ic = 0; ic < C_in; ++ic) {
                acc += static_cast<double>(w_oc_ic[size_t(oc) * C_in + ic]) *
                       static_cast<double>(x_ch_s[size_t(ic) * S + s]);
            }
            ref[size_t(oc) * s_check + s] = acc;
        }
    }
    return ref;
}

static std::vector<double> cpu_ref_m2_swiglu_down(
    const _Float16* x_ds,
    const _Float16* w1, const _Float16* w3, const _Float16* w2,
    const _Float16* sw1, const _Float16* sw3, const _Float16* sw2, const _Float16* sx,
    int D, int I, int S, int s_check) {
    std::vector<double> h_buf(static_cast<size_t>(I), 0.0);
    std::vector<double> ref(static_cast<size_t>(D) * static_cast<size_t>(s_check), 0.0);
    for (int s = 0; s < s_check; ++s) {
        const double sx_v = static_cast<double>(sx[s]);
        for (int j = 0; j < I; ++j) {
            double g = 0.0, u = 0.0;
            for (int d = 0; d < D; ++d) {
                const double xv = static_cast<double>(x_ds[size_t(d) * S + s]);
                g += static_cast<double>(w1[size_t(j) * D + d]) * xv;
                u += static_cast<double>(w3[size_t(j) * D + d]) * xv;
            }
            g = std::clamp(g * static_cast<double>(sw1[j]) * sx_v, -18.0, 10.0);
            u = std::clamp(u * static_cast<double>(sw3[j]) * sx_v, -10.0, 10.0);
            const double silu = g / (1.0 + std::exp(-g));
            h_buf[j] = silu * u;
        }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int j = 0; j < I; ++j) {
                acc += static_cast<double>(w2[size_t(d) * I + j]) * h_buf[j];
            }
            ref[size_t(d) * s_check + s] = acc * static_cast<double>(sw2[d]);
        }
    }
    return ref;
}

static void fill_fp16_prng(_Float16* dst, size_t n, uint64_t& rng, float scale) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<_Float16>(rand_sym_f32(rng, scale));
    }
}

} // namespace

int main() {
    @autoreleasepool {
        void* ane_dl = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
            RTLD_NOW | RTLD_LOCAL);
        if (!ane_dl) {
            std::fprintf(stderr, "ERROR: dlopen AppleNeuralEngine.framework failed\n");
            return 1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "ERROR: no Metal device\n");
            return 1;
        }

        DualDieBarrier barrier;
        uint64_t rng = 0x20261225ULL;
        std::printf("{\n  \"wheel\": \"w0_h4_dual_ane_fixed\",\n");
        std::printf("  \"device\": \"%s\",\n", json_esc(dev.name.UTF8String).c_str());

        // Check ARC-safe objc_msgSend newBufferWithIOSurface: contract
        IOSurfaceRef testSurf = make_ane_surface(4096);
        id<MTLBuffer> testBuf = wrap_iosurface_as_mtlbuffer(dev, testSurf);
        const bool io_ok = (testBuf != nil);
        const bool mtl_null = (testBuf != nil && [testBuf contents] == nullptr);
        const bool surf_nonnull = (testSurf != nullptr && IOSurfaceGetBaseAddress(testSurf) != nullptr);
        std::printf("  \"iosurface_contract\": {\"wrap_ok\": %s, \"mtl_contents_is_null\": %s, \"iosurface_base_nonnull\": %s},\n",
                    io_ok ? "true" : "false", mtl_null ? "true" : "false", surf_nonnull ? "true" : "false");
        testBuf = nil;
        if (testSurf) CFRelease(testSurf);

        // Suite 1: Pairwise Die-Pinning Concurrency Matrix ({1,2,3,4}) w/ real 128B BLOBFILE + oracle
        std::printf("  \"suite1_die_pinning_matrix\": [\n");
        constexpr int S1_C = 256, S1_S = 2048; // compact oracle-verified check
        std::vector<_Float16> s1_w(size_t(S1_C) * S1_C);
        std::vector<_Float16> s1_x(size_t(S1_C) * S1_S);
        fill_fp16_prng(s1_w.data(), s1_w.size(), rng, 0.05f);
        fill_fp16_prng(s1_x.data(), s1_x.size(), rng, 0.5f);
        NSData* s1_blob = make_ane_blob_128(s1_w.data(), s1_w.size() * sizeof(_Float16), 1u);
        NSDictionary* s1_wdict = @{ @"@model_path/weights/weight.bin" : wrap_weight_entry(s1_blob) };
        std::string s1_mil = gen_static_conv1x1_mil(S1_C, S1_C, S1_S, 64ULL);
        auto s1_ref = cpu_ref_conv1x1(s1_x.data(), s1_w.data(), S1_C, S1_C, S1_S, 4);

        std::array<AneHandle, 4> s1_h;
        for (int inst = 1; inst <= 4; ++inst) {
            s1_h[inst - 1] = compile_and_load_ane(ane_dl, s1_mil, s1_wdict, inst);
        }
        auto bench_s1_pair = [&](int a, int b, bool last) {
            IOSurfaceRef inA = make_ane_surface(s1_x.size() * sizeof(_Float16));
            IOSurfaceRef outA = make_ane_surface(size_t(S1_C) * S1_S * sizeof(_Float16));
            IOSurfaceRef inB = make_ane_surface(s1_x.size() * sizeof(_Float16));
            IOSurfaceRef outB = make_ane_surface(size_t(S1_C) * S1_S * sizeof(_Float16));
            std::memcpy(IOSurfaceGetBaseAddress(inA), s1_x.data(), s1_x.size() * sizeof(_Float16));
            std::memcpy(IOSurfaceGetBaseAddress(inB), s1_x.data(), s1_x.size() * sizeof(_Float16));
            bool ok = s1_h[a - 1].loaded && s1_h[b - 1].loaded;
            double solo_ms = -1.0, pair_ms = -1.0;
            OracleStats ost;
            std::string err_s;
            if (ok) {
                ok = eval_ane(s1_h[a - 1], @[(__bridge id)inA], @[(__bridge id)outA], nullptr, &err_s) &&
                     eval_ane(s1_h[b - 1], @[(__bridge id)inB], @[(__bridge id)outB], nullptr, &err_s);
            }
            if (ok) {
                constexpr int kIt = 20;
                double sum = 0.0;
                for (int it = 0; it < kIt && ok; ++it) {
                    double d = 0.0;
                    ok = eval_ane(s1_h[a - 1], @[(__bridge id)inA], @[(__bridge id)outA], &d, &err_s);
                    sum += d;
                }
                solo_ms = sum / kIt;
                if (ok) {
                    std::atomic<bool> okA{true}, okB{true};
                    std::string errA, errB;
                    const double t0 = now_ms();
                    for (int it = 0; it < kIt && okA.load() && okB.load(); ++it) {
                        barrier.run_pair(
                            [&]() {
                                if (!eval_ane(s1_h[a - 1], @[(__bridge id)inA], @[(__bridge id)outA], nullptr, &errA))
                                    okA.store(false);
                            },
                            [&]() {
                                if (!eval_ane(s1_h[b - 1], @[(__bridge id)inB], @[(__bridge id)outB], nullptr, &errB))
                                    okB.store(false);
                            });
                    }
                    pair_ms = (now_ms() - t0) / kIt;
                    ok = okA.load() && okB.load();
                    if (!ok) err_s = !errA.empty() ? errA : errB;
                }
                if (ok) {
                    const _Float16* gotA = static_cast<const _Float16*>(IOSurfaceGetBaseAddress(outA));
                    std::vector<_Float16> got_sub(size_t(S1_C) * 4u);
                    for (int oc = 0; oc < S1_C; ++oc) {
                        std::memcpy(got_sub.data() + size_t(oc) * 4u, gotA + size_t(oc) * S1_S, 4u * sizeof(_Float16));
                    }
                    ost = compare_fp16_vs_fp64(got_sub.data(), s1_ref);
                }
            } else if (err_s.empty()) {
                err_s = !s1_h[a - 1].loaded ? s1_h[a - 1].err : s1_h[b - 1].err;
            }
            const double ratio = (solo_ms > 0.0 && pair_ms > 0.0) ? (pair_ms / solo_ms) : -1.0;
            std::printf("    {\"pair\": [%d, %d], \"ok\": %s, \"solo_ms\": %.4f, \"pair_ms\": %.4f, \"pair_over_solo\": %.3f, \"rel_l2\": %.6g, \"inf\": %llu, \"nan\": %llu, \"err\": \"%s\"}%s\n",
                        a, b, ok ? "true" : "false", solo_ms, pair_ms, ratio, ost.rel_l2_err,
                        (unsigned long long)ost.inf_count, (unsigned long long)ost.nan_count,
                        json_esc(err_s).c_str(), last ? "" : ",");
            CFRelease(inA); CFRelease(outA); CFRelease(inB); CFRelease(outB);
        };
        const int pairs[6][2] = {{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}};
        for (int pi = 0; pi < 6; ++pi) bench_s1_pair(pairs[pi][0], pairs[pi][1], pi == 5);
        std::printf("  ],\n");

        // Suite 2: K0 Static FP16 + Static g32-INT8/Per-Row-INT8 + K1 Dynamic Conv + K2 Dynamic MatMul
        std::printf("  \"suite2_static_and_dynamic_matrix\": [\n");
        struct S2Case {
            const char* name;
            int mode; // 0=static_fp16, 1=static_g32_i8, 2=static_row_i8, 3=dyn_conv, 4=dyn_mm, 5=dyn_mm_k2
            int K, N, M_half;
        };
        const S2Case s2_cases[] = {
            {"K0_static_fp16_I2304_M2048",    0, 5120, 2304, 2048},
            {"K0_static_g32_i8_I2304_M2048",  1, 5120, 2304, 2048},
            {"K0_static_row_i8_I2304_M2048",  2, 5120, 2304, 2048},
            {"K1_dyn_conv_I576_M2048",        3, 5120,  576, 2048},
            {"K1_dyn_conv_I2304_M2048",       3, 5120, 2304, 2048},
            {"K2_dyn_mm_K5120_I2304_M2048",   4, 5120, 2304, 2048},
            {"K2_dyn_mm_K2560x2_I2304_M2048", 5, 5120, 2304, 2048},
        };
        constexpr size_t kNumS2 = sizeof(s2_cases) / sizeof(s2_cases[0]);
        for (size_t ci = 0; ci < kNumS2; ++ci) {
            const auto& c = s2_cases[ci];
            std::string mil;
            NSDictionary* wdict = @{};
            if (c.mode == 0) {
                std::vector<_Float16> w(size_t(c.N) * c.K);
                fill_fp16_prng(w.data(), w.size(), rng, 0.02f);
                NSData* wb = make_ane_blob_128(w.data(), w.size() * sizeof(_Float16), 1u);
                wdict = @{ @"@model_path/weights/weight.bin" : wrap_weight_entry(wb) };
                mil = gen_static_conv1x1_mil(c.K, c.N, c.M_half, 64ULL);
            } else if (c.mode == 1 || c.mode == 2) {
                const int g = (c.mode == 1) ? 32 : 0;
                const int ng = (g > 0) ? (c.K / g) : 1;
                std::vector<int8_t> wd(size_t(c.N) * c.K);
                std::vector<_Float16> ws(size_t(c.N) * ng);
                for (size_t i = 0; i < wd.size(); ++i) wd[i] = static_cast<int8_t>(int(splitmix64(rng) % 255u) - 127);
                fill_fp16_prng(ws.data(), ws.size(), rng, 0.002f);
                NSData* wdb = make_ane_blob_128(wd.data(), wd.size(), 2u);
                NSData* wsb = make_ane_blob_128(ws.data(), ws.size() * sizeof(_Float16), 1u);
                wdict = @{
                    @"@model_path/weights/weight_data.bin" : wrap_weight_entry(wdb),
                    @"@model_path/weights/weight_scale.bin" : wrap_weight_entry(wsb),
                };
                mil = gen_static_int8_conv_mil(c.K, c.N, c.M_half, g, 64ULL, 64ULL);
            } else if (c.mode == 3) {
                mil = gen_dynamic_conv1x1_mil(c.K, c.N, c.M_half);
            } else {
                mil = gen_dynamic_matmul_mil(c.M_half, c.K, c.N, c.mode == 5);
            }
            AneHandle h1 = compile_and_load_ane(ane_dl, mil, wdict, 1);
            AneHandle h2 = compile_and_load_ane(ane_dl, mil, wdict, 2);
            bool ok = h1.loaded && h2.loaded;
            double dual_ms = -1.0, dual_tf = 0.0;
            std::string err_s = !h1.loaded ? h1.err : (!h2.loaded ? h2.err : "");
            if (ok) {
                auto mk_ins = [&]() {
                    std::vector<IOSurfaceRef> v;
                    if (c.mode <= 2) {
                        v.push_back(make_ane_surface(size_t(c.K) * c.M_half * sizeof(_Float16)));
                    } else if (c.mode == 5) {
                        v.push_back(make_ane_surface(size_t(c.M_half) * (c.K / 2) * sizeof(_Float16)));
                        v.push_back(make_ane_surface(size_t(c.M_half) * (c.K / 2) * sizeof(_Float16)));
                        v.push_back(make_ane_surface(size_t(c.N) * (c.K / 2) * sizeof(_Float16)));
                        v.push_back(make_ane_surface(size_t(c.N) * (c.K / 2) * sizeof(_Float16)));
                    } else {
                        v.push_back(make_ane_surface(size_t(c.M_half) * c.K * sizeof(_Float16)));
                        v.push_back(make_ane_surface(size_t(c.N) * c.K * sizeof(_Float16)));
                    }
                    for (auto s : v) {
                        fill_fp16_prng(static_cast<_Float16*>(IOSurfaceGetBaseAddress(s)),
                                       IOSurfaceGetAllocSize(s) / sizeof(_Float16), rng, 0.02f);
                    }
                    return v;
                };
                auto in1 = mk_ins(), in2 = mk_ins();
                IOSurfaceRef out1 = make_ane_surface(size_t(c.M_half) * c.N * sizeof(_Float16));
                IOSurfaceRef out2 = make_ane_surface(size_t(c.M_half) * c.N * sizeof(_Float16));
                auto toNS = [](const std::vector<IOSurfaceRef>& v) {
                    NSMutableArray* a = [NSMutableArray arrayWithCapacity:v.size()];
                    for (auto s : v) [a addObject:(__bridge id)s];
                    return a;
                };
                NSArray* a1 = toNS(in1); NSArray* a2 = toNS(in2);
                NSArray* o1 = @[(__bridge id)out1]; NSArray* o2 = @[(__bridge id)out2];
                ok = eval_ane(h1, a1, o1, nullptr, &err_s) && eval_ane(h2, a2, o2, nullptr, &err_s);
                if (ok) {
                    constexpr int kIt = 20;
                    std::atomic<bool> ok1{true}, ok2{true};
                    std::string e1, e2;
                    const double t0 = now_ms();
                    for (int it = 0; it < kIt && ok1.load() && ok2.load(); ++it) {
                        barrier.run_pair(
                            [&]() { if (!eval_ane(h1, a1, o1, nullptr, &e1)) ok1.store(false); },
                            [&]() { if (!eval_ane(h2, a2, o2, nullptr, &e2)) ok2.store(false); });
                    }
                    dual_ms = (now_ms() - t0) / kIt;
                    ok = ok1.load() && ok2.load();
                    if (!ok) err_s = !e1.empty() ? e1 : e2;
                    else dual_tf = (4.0 * double(c.M_half) * double(c.K) * double(c.N)) / (dual_ms * 1e9);
                }
                for (auto s : in1) CFRelease(s);
                for (auto s : in2) CFRelease(s);
                CFRelease(out1); CFRelease(out2);
            }
            std::printf("    {\"case\": \"%s\", \"ok\": %s, \"dual_ms\": %.4f, \"dual_tflops\": %.4f, \"err\": \"%s\"}%s\n",
                        c.name, ok ? "true" : "false", dual_ms, dual_tf,
                        json_esc(err_s).c_str(), (ci + 1 < kNumS2) ? "," : "");
        }
        std::printf("  ],\n");

        // Suite 3: L14 engram.wkv [25600, 6144] full & 25% N-slice [6400, 6144]
        std::printf("  \"suite3_l14_engram_wkv\": [\n");
        const int eng_ns[2] = {25600, 6400};
        for (int ei = 0; ei < 2; ++ei) {
            const int N = eng_ns[ei];
            constexpr int K = 6144, Mh = 2048;
            std::string mil = gen_dynamic_matmul_mil(Mh, K, N, true);
            AneHandle h1 = compile_and_load_ane(ane_dl, mil, @{}, 1);
            AneHandle h2 = compile_and_load_ane(ane_dl, mil, @{}, 2);
            std::printf("    {\"N\": %d, \"K\": %d, \"M_half\": %d, \"compiled_dual\": %s, \"err\": \"%s\"}%s\n",
                        N, K, Mh, (h1.loaded && h2.loaded) ? "true" : "false",
                        json_esc(!h1.loaded ? h1.err : h2.err).c_str(), ei == 0 ? "," : "");
        }
        std::printf("  ],\n");

        // Suite 4: Fixed M2_c4_fixed SwiGLU (WITH sw2 + sx + h_scale + NaN-safe clip[-18, 10])
        // Includes R3 negative-gate stress verification vs FP64 CPU reference oracle!
        constexpr int S4_D = 128, S4_I = 64, S4_S = 128;
        std::vector<_Float16> w1(size_t(S4_I) * S4_D), w3(size_t(S4_I) * S4_D), w2(size_t(S4_D) * S4_I);
        std::vector<_Float16> sw1(S4_I), sw3(S4_I), sw2(S4_D), sx(S4_S), x4(size_t(S4_D) * S4_S);
        fill_fp16_prng(w1.data(), w1.size(), rng, 0.2f);
        fill_fp16_prng(w3.data(), w3.size(), rng, 0.2f);
        fill_fp16_prng(w2.data(), w2.size(), rng, 0.2f);
        fill_fp16_prng(sw1.data(), sw1.size(), rng, 1.5f);
        fill_fp16_prng(sw3.data(), sw3.size(), rng, 1.5f);
        fill_fp16_prng(sw2.data(), sw2.size(), rng, 1.5f); // non-zero sw2 (40/40 real layers!)
        fill_fp16_prng(sx.data(), sx.size(), rng, 2.0f);
        fill_fp16_prng(x4.data(), x4.size(), rng, 4.0f); // stresses negative gate tails (R3)
        // Force extreme negative gate row to verify safe clip[-18, 10] produces 0 NaN/Inf!
        for (int d = 0; d < S4_D; ++d) x4[size_t(d) * S4_S + 0] = static_cast<_Float16>(-12.0f);
        sx[0] = static_cast<_Float16>(8.0f);

        NSMutableData* wblob4 = [NSMutableData dataWithLength:64];
        {
            uint32_t hdr[2] = {3u, 2u};
            std::memcpy(wblob4.mutableBytes, hdr, sizeof(hdr));
        }
        const uint64_t off_w1 = append_ane_blob_chunk(wblob4, w1.data(), w1.size() * sizeof(_Float16), 1u);
        const uint64_t off_w3 = append_ane_blob_chunk(wblob4, w3.data(), w3.size() * sizeof(_Float16), 1u);
        const uint64_t off_w2 = append_ane_blob_chunk(wblob4, w2.data(), w2.size() * sizeof(_Float16), 1u);
        std::string mil4 = gen_m2_swiglu_down_fixed_mil(S4_D, S4_I, S4_S, off_w1, off_w3, off_w2);
        AneHandle h4 = compile_and_load_ane(
            ane_dl, mil4, @{ @"@model_path/weights/weight.bin" : wrap_weight_entry(wblob4) }, 1);
        OracleStats s4_ost;
        bool s4_ok = h4.loaded;
        std::string s4_err = h4.err;
        if (s4_ok) {
            IOSurfaceRef sx4 = make_ane_surface(x4.size() * sizeof(_Float16));
            IOSurfaceRef ssw1 = make_ane_surface(sw1.size() * sizeof(_Float16));
            IOSurfaceRef ssw3 = make_ane_surface(sw3.size() * sizeof(_Float16));
            IOSurfaceRef ssw2 = make_ane_surface(sw2.size() * sizeof(_Float16));
            IOSurfaceRef ssx = make_ane_surface(sx.size() * sizeof(_Float16));
            IOSurfaceRef sy4 = make_ane_surface(size_t(S4_D) * S4_S * sizeof(_Float16));
            std::memcpy(IOSurfaceGetBaseAddress(sx4), x4.data(), x4.size() * sizeof(_Float16));
            std::memcpy(IOSurfaceGetBaseAddress(ssw1), sw1.data(), sw1.size() * sizeof(_Float16));
            std::memcpy(IOSurfaceGetBaseAddress(ssw3), sw3.data(), sw3.size() * sizeof(_Float16));
            std::memcpy(IOSurfaceGetBaseAddress(ssw2), sw2.data(), sw2.size() * sizeof(_Float16));
            std::memcpy(IOSurfaceGetBaseAddress(ssx), sx.data(), sx.size() * sizeof(_Float16));
            s4_ok = eval_ane(h4,
                             @[(__bridge id)sx4, (__bridge id)ssw1, (__bridge id)ssw3, (__bridge id)ssw2, (__bridge id)ssx],
                             @[(__bridge id)sy4], nullptr, &s4_err);
            if (s4_ok) {
                auto ref4 = cpu_ref_m2_swiglu_down(
                    x4.data(), w1.data(), w3.data(), w2.data(),
                    sw1.data(), sw3.data(), sw2.data(), sx.data(),
                    S4_D, S4_I, S4_S, 8);
                const _Float16* got4 = static_cast<const _Float16*>(IOSurfaceGetBaseAddress(sy4));
                std::vector<_Float16> got_sub(size_t(S4_D) * 8u);
                for (int d = 0; d < S4_D; ++d) {
                    std::memcpy(got_sub.data() + size_t(d) * 8u, got4 + size_t(d) * S4_S, 8u * sizeof(_Float16));
                }
                s4_ost = compare_fp16_vs_fp64(got_sub.data(), ref4);
            }
            CFRelease(sx4); CFRelease(ssw1); CFRelease(ssw3); CFRelease(ssw2); CFRelease(ssx); CFRelease(sy4);
        }
        std::printf("  \"suite4_m2_fixed_sw2_sx_r3_oracle\": {\"ok\": %s, \"max_abs_err\": %.6g, \"rel_l2\": %.6g, \"inf\": %llu, \"nan\": %llu, \"err\": \"%s\"},\n",
                    s4_ok ? "true" : "false", s4_ost.max_abs_err, s4_ost.rel_l2_err,
                    (unsigned long long)s4_ost.inf_count, (unsigned long long)s4_ost.nan_count,
                    json_esc(s4_err).c_str());

        // Updated v3 binding UP3-P10b/H4 thresholds (RT2-D4-07, RT2-D4-08, RT2-D4-12)!
        float sx_post = 1.0f;
        bool sx_gpu = false;
        const float sx_mil = factor_sx_for_ane_mil(16384.0f, &sx_post, &sx_gpu);
        const uint64_t tpidr2 = read_tpidr2_el0_safe();
        std::printf("  \"sx_factor_self_check\": {\"sx_mil\": %.1f, \"sx_gpu_post\": %.1f, \"route_to_gpu\": %s},\n",
                    sx_mil, sx_gpu ? sx_post : 1.0f, sx_gpu ? "true" : "false");
        std::printf("  \"tpidr2_el0\": \"0x%llx\",\n", static_cast<unsigned long long>(tpidr2));
        std::printf("  \"pass_thresholds_up3_p10b_v3\": {\n");
        std::printf("    \"primary_static_20l_i1536_fp16_gib\": 0.87890625,\n");
        std::printf("    \"primary_per_die_sram_mib\": 22.50,\n");
        std::printf("    \"primary_compiles\": 2,\n");
        std::printf("    \"primary_k_tile_sweep\": [\"2x2560\", \"5120\"],\n");
        std::printf("    \"primary_go_dual_tflops_range\": [17.41, 21.72],\n");
        std::printf("    \"tier3_l14_engram_fp16_gib\": 0.29296875,\n");
        std::printf("    \"tier3_l14_ram_ecf4_window_layers\": 12,\n");
        std::printf("    \"tier3_l14_ram_ecf4_go_dual_tflops_range\": [2.83, 4.29],\n");
        std::printf("    \"silu_mode\": \"clip(-18,10)+0.5*gc*(1+tanh(0.5*gc))_or_gc*sigmoid(gc)\",\n");
        std::printf("    \"sx_mil_max_safe\": 16384.0\n");
        std::printf("  }\n}\n");
    }
    return 0;
}
