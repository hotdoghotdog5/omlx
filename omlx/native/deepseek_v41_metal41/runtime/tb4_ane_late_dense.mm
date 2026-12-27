// SPDX-License-Identifier: MIT
// Segregated Track B TB-4: Real Native Dual-ANE T4 (L20..L39) Late-Dense Engine
// Compiles & executes real B_scaled_fp16_tok_ch FP16 1x1 conv MIL models pinned
// to physical ANE dies 1 and 2 via AppleNeuralEngine.framework + IOSurface.

#import "tb4_ane_late_dense.h"
#include "tb4_ane_late_dense_math.h"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <objc/message.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace v41::tb4 {

namespace {

inline std::string ns_exception_text(const char* ctx, NSException* ex) noexcept {
    @try {
        NSString* name = ex ? [ex name] : @"NSException";
        NSString* reason = ex ? [ex reason] : @"unknown";
        NSString* full = [NSString stringWithFormat:@"%s: %@ (%@)",
            ctx, name ?: @"NSException", reason ?: @"unknown"];
        const char* utf8 = [full UTF8String];
        return utf8 ? std::string(utf8) : std::string(ctx);
    } @catch (...) {
        return std::string(ctx) + ": NSException";
    }
}

inline uint64_t fnv1a_sample_bytes(uint64_t h, const uint8_t* data, size_t nbytes) noexcept {
    constexpr uint64_t kPrime = 1099511628211ULL;
    h ^= static_cast<uint64_t>(nbytes);
    h *= kPrime;
    if (!data || nbytes == 0u) return h;
    if (nbytes <= 32768u) {
        for (size_t i = 0u; i < nbytes; ++i) {
            h ^= static_cast<uint64_t>(data[i]);
            h *= kPrime;
        }
        return h;
    }
    constexpr size_t kSamples = 4096u;
    const size_t max_off = nbytes - 8u;
    for (size_t i = 0u; i < kSamples; ++i) {
        const size_t off = (i * max_off) / (kSamples - 1u);
        uint64_t word = 0ULL;
        std::memcpy(&word, data + off, sizeof(word));
        h ^= word;
        h *= kPrime;
    }
    return h;
}

inline uint64_t compute_weight_digest(
    const uint8_t* w_fp8,
    const uint8_t* w_s2d,
    uint32_t N,
    uint32_t K) noexcept
{
    uint64_t h = 14695981039346656037ULL;
    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t s_bytes = static_cast<size_t>((N + 31u) >> 5u) * static_cast<size_t>(K >> 5u);
    h = fnv1a_sample_bytes(h, w_fp8, w_bytes);
    h = fnv1a_sample_bytes(h, w_s2d, s_bytes);
    return h;
}

inline bool is_safe_ane_identifier(id ident) noexcept {
    if (ident == nil || ![ident isKindOfClass:[NSString class]]) return false;
    NSString* s = static_cast<NSString*>(ident);
    if ([s length] == 0u) return false;
    if ([s isEqualToString:@"."] || [s isEqualToString:@".."]) return false;
    if ([s rangeOfString:@"/"].location != NSNotFound) return false;
    if ([s rangeOfString:@"\\"].location != NSNotFound) return false;
    return true;
}

inline double now_ms() noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline bool load_ane_framework_once(std::string& err_out) {
    static std::mutex mu;
    static bool initialized = false;
    static bool ok = false;
    static std::string cached_err;
    std::lock_guard<std::mutex> lk(mu);
    if (initialized) {
        if (!ok) err_out = cached_err;
        return ok;
    }
    initialized = true;
    @try {
        void* handle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
            RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            cached_err = "AppleNeuralEngine.framework dlopen failed";
            err_out = cached_err;
            return false;
        }
        Class desc_cls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        Class model_cls = NSClassFromString(@"_ANEInMemoryModel");
        Class req_cls = NSClassFromString(@"_ANERequest");
        Class surf_cls = NSClassFromString(@"_ANEIOSurfaceObject");
        if (!desc_cls || !model_cls || !req_cls || !surf_cls) {
            cached_err = "Required private ANE classes unavailable";
            err_out = cached_err;
            return false;
        }
        ok = true;
        return true;
    } @catch (NSException* ex) {
        cached_err = ns_exception_text("AppleNeuralEngine load", ex);
        err_out = cached_err;
        return false;
    }
}

inline std::string ns_err_text(NSString* prefix, NSError* error) {
    NSString* full = error
        ? [NSString stringWithFormat:@"%@: %@", prefix, error]
        : prefix;
    const char* utf8 = [full UTF8String];
    return utf8 ? std::string(utf8) : "ANE error";
}

inline IOSurfaceRef make_ane_iosurface(size_t byte_count) {
    const size_t alloc_bytes = std::max<size_t>(byte_count, 64u);
    NSDictionary* props = @{
        (__bridge NSString*)kIOSurfaceWidth : @(alloc_bytes),
        (__bridge NSString*)kIOSurfaceHeight : @1,
        (__bridge NSString*)kIOSurfaceBytesPerElement : @1,
        (__bridge NSString*)kIOSurfaceBytesPerRow : @(alloc_bytes),
        (__bridge NSString*)kIOSurfaceAllocSize : @(alloc_bytes),
        (__bridge NSString*)kIOSurfacePixelFormat : @0,
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

inline NSData* make_weight_blob_fp16(const _Float16* data, size_t elem_count) {
    const size_t raw_bytes = elem_count * sizeof(_Float16);
    const size_t total_bytes = 128u + raw_bytes;
    auto* buf = static_cast<uint8_t*>(std::calloc(total_bytes, 1u));
    if (!buf) return nil;
    buf[0] = 0x01u;
    buf[4] = 0x02u;
    auto* chunk = buf + 64u;
    chunk[0] = 0xEFu;
    chunk[1] = 0xBEu;
    chunk[2] = 0xADu;
    chunk[3] = 0xDEu;
    chunk[4] = 0x01u;
    const uint64_t raw64 = static_cast<uint64_t>(raw_bytes);
    const uint64_t off64 = 128ULL;
    std::memcpy(chunk + 8u, &raw64, sizeof(raw64));
    std::memcpy(chunk + 16u, &off64, sizeof(off64));
    std::memcpy(buf + 128u, data, raw_bytes);
    return [NSData dataWithBytesNoCopy:buf length:total_bytes freeWhenDone:YES];
}

inline NSString* make_fp16_conv_mil(uint32_t in_dim, uint32_t out_dim, uint32_t seq_len) {
    return [NSString
        stringWithFormat:
            @"program(1.3)\n"
             "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", "
             "\"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, "
             "{\"coremltools-component-milinternal\", \"\"}, "
             "{\"coremltools-version\", \"9.0\"}})]\n{\n"
             "  func main<ios18>(tensor<fp16, [1, %u, 1, %u]> x) {\n"
             "    tensor<fp16, [%u, %u, 1, 1]> w = const()[name=string(\"w\"), "
             "val=tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path=string("
             "\"@model_path/weights/weight_data.bin\"), offset=uint64(64)))];\n"
             "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
             "    tensor<int32, [2]> st = const()[name=string(\"st\"), "
             "val=tensor<int32, [2]>([1,1])];\n"
             "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), "
             "val=tensor<int32, [4]>([0,0,0,0])];\n"
             "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), "
             "val=tensor<int32, [2]>([1,1])];\n"
             "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
             "    tensor<fp16, [1, %u, 1, %u]> y = conv(dilations=dl, groups=gr, "
             "pad=pd, pad_type=pt, strides=st, weight=w, x=x)"
             "[name=string(\"conv\")];\n"
             "  } -> (y);\n}\n",
            in_dim, seq_len,
            out_dim, in_dim, out_dim, in_dim,
            out_dim, seq_len];
}

inline NSDictionary* ane_instance_options(int ane_instance) {
    if (ane_instance <= 0) return @{};
    return @{
        @"kANEFProcedureVariantHint" : @1,
        @"kANEFAneInstanceHint" : @(ane_instance),
    };
}

struct SingleDieAneModel {
    id model = nil;
    bool model_loaded = false;
    id request = nil;
    id input_obj = nil;
    id output_obj = nil;
    NSDictionary* exec_options = nil;
    NSString* staging_dir = nil;
    IOSurfaceRef input_surface = nullptr;
    IOSurfaceRef output_surface = nullptr;
    uint32_t in_dim = 0u;
    uint32_t out_dim = 0u;
    uint32_t seq_len = 0u;
    int ane_instance = 0;
    float max_w_row_l1 = 1.0f;
    std::vector<float> inv_w_scale; // [out_dim]

    ~SingleDieAneModel() {
        release();
    }

    SingleDieAneModel() = default;
    SingleDieAneModel(const SingleDieAneModel&) = delete;
    SingleDieAneModel& operator=(const SingleDieAneModel&) = delete;

    void release() noexcept {
        @autoreleasepool {
            @try {
                if (model != nil && model_loaded) {
                    NSError* err = nil;
                    using UnloadFn = BOOL (*)(id, SEL, unsigned int, NSError**);
                    reinterpret_cast<UnloadFn>(objc_msgSend)(
                        model, @selector(unloadWithQoS:error:), 21u, &err);
                    model_loaded = false;
                }
                if (staging_dir != nil) {
                    [[NSFileManager defaultManager] removeItemAtPath:staging_dir error:nil];
                    staging_dir = nil;
                }
            } @catch (NSException*) {
                model_loaded = false;
                staging_dir = nil;
            }
            request = nil;
            input_obj = nil;
            output_obj = nil;
            exec_options = nil;
            model = nil;
            if (input_surface != nullptr) {
                CFRelease(input_surface);
                input_surface = nullptr;
            }
            if (output_surface != nullptr) {
                CFRelease(output_surface);
                output_surface = nullptr;
            }
        }
    }

    bool compile_and_load(
        const float* w_rows_f32,
        uint32_t in_d,
        uint32_t out_d,
        uint32_t seq_l,
        int instance_hint,
        std::string& err_out)
    {
        @autoreleasepool {
            @try {
                in_dim = in_d;
                out_dim = out_d;
                seq_len = seq_l;
                ane_instance = instance_hint;
                exec_options = ane_instance_options(instance_hint);

                // Per-channel weight scaling into FP16-safe range (B_scaled_fp16_tok_ch)
                const size_t total_w = static_cast<size_t>(out_d) * static_cast<size_t>(in_d);
                std::vector<_Float16> w_fp16(total_w);
                inv_w_scale.assign(out_d, 1.0f);
                float worst_l1 = 1.0f;
                for (uint32_t r = 0u; r < out_d; ++r) {
                    const float* row = w_rows_f32 + static_cast<size_t>(r) * in_d;
                    float amax = 0.0f;
                    for (uint32_t c = 0u; c < in_d; ++c) {
                        const float a = std::fabs(row[c]);
                        if (a > amax) amax = a;
                    }
                    float ws = (amax > 1e-6f) ? (1.0f / amax) : 1.0f;
                    ws = std::clamp(ws, 1.0f / kFp16Max, 16384.0f);
                    inv_w_scale[r] = 1.0f / ws;
                    _Float16* dst = w_fp16.data() + static_cast<size_t>(r) * in_d;
                    double row_l1 = 0.0;
                    for (uint32_t c = 0u; c < in_d; ++c) {
                        const float scaled = std::clamp(row[c] * ws, -kFp16Max, kFp16Max);
                        const _Float16 h = static_cast<_Float16>(scaled);
                        dst[c] = h;
                        row_l1 += std::fabs(static_cast<double>(static_cast<float>(h)));
                    }
                    if (static_cast<float>(row_l1) > worst_l1) {
                        worst_l1 = static_cast<float>(row_l1);
                    }
                }
                max_w_row_l1 = worst_l1;

                NSData* data_blob = make_weight_blob_fp16(w_fp16.data(), total_w);
                if (!data_blob) {
                    err_out = "Failed allocating ANE FP16 weight blob";
                    return false;
                }
                NSData* mil = [make_fp16_conv_mil(in_d, out_d, seq_l)
                    dataUsingEncoding:NSUTF8StringEncoding];
                NSDictionary* weights = @{
                    @"@model_path/weights/weight_data.bin" : @{
                        @"offset" : @0,
                        @"data" : data_blob,
                    },
                };

                Class desc_cls = NSClassFromString(@"_ANEInMemoryModelDescriptor");
                Class model_cls = NSClassFromString(@"_ANEInMemoryModel");
                Class req_cls = NSClassFromString(@"_ANERequest");
                Class surf_cls = NSClassFromString(@"_ANEIOSurfaceObject");
                if (!desc_cls || !model_cls || !req_cls || !surf_cls) {
                    err_out = "Required private ANE classes unavailable";
                    return false;
                }

                using MakeDescFn = id (*)(Class, SEL, id, id, id);
                using MakeModelFn = id (*)(Class, SEL, id);
                using IdentFn = id (*)(id, SEL);
                using CompileFn = BOOL (*)(id, SEL, unsigned int, id, NSError**);
                using LoadFn = BOOL (*)(id, SEL, unsigned int, id, NSError**);
                using WrapSurfFn = id (*)(Class, SEL, IOSurfaceRef);
                using MakeReqFn = id (*)(Class, SEL, id, id, id, id, id, id, id);

                id desc = reinterpret_cast<MakeDescFn>(objc_msgSend)(
                    desc_cls, @selector(modelWithMILText:weights:optionsPlist:),
                    mil, weights, nil);
                if (!desc) {
                    err_out = "ANE descriptor creation failed";
                    return false;
                }
                id m = reinterpret_cast<MakeModelFn>(objc_msgSend)(
                    model_cls, @selector(inMemoryModelWithDescriptor:), desc);
                if (!m) {
                    err_out = "ANE in-memory model creation failed";
                    return false;
                }
                id ident = reinterpret_cast<IdentFn>(objc_msgSend)(
                    m, @selector(hexStringIdentifier));
                if (!is_safe_ane_identifier(ident)) {
                    err_out = "ANE model returned nil/invalid hexStringIdentifier";
                    return false;
                }
                NSString* dir = [NSTemporaryDirectory()
                    stringByAppendingPathComponent:static_cast<NSString*>(ident)];
                NSString* wdir = [dir stringByAppendingPathComponent:@"weights"];
                [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
                NSError* fs_err = nil;
                if (![[NSFileManager defaultManager] createDirectoryAtPath:wdir
                                               withIntermediateDirectories:YES
                                                                attributes:nil
                                                                     error:&fs_err]) {
                    err_out = ns_err_text(@"ANE staging dir creation failed", fs_err);
                    return false;
                }
                if (![mil writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES] ||
                    ![data_blob writeToFile:[wdir stringByAppendingPathComponent:@"weight_data.bin"] atomically:YES]) {
                    [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
                    err_out = "ANE staging file write failed";
                    return false;
                }
                staging_dir = dir;

                NSError* err = nil;
                if (!reinterpret_cast<CompileFn>(objc_msgSend)(
                        m, @selector(compileWithQoS:options:error:), 21u, exec_options, &err)) {
                    err_out = ns_err_text(@"ANE compile failed", err);
                    release();
                    return false;
                }
                err = nil;
                if (!reinterpret_cast<LoadFn>(objc_msgSend)(
                        m, @selector(loadWithQoS:options:error:), 21u, exec_options, &err)) {
                    err_out = ns_err_text(@"ANE load failed", err);
                    release();
                    return false;
                }
                model = m;
                model_loaded = true;

                input_surface = make_ane_iosurface(static_cast<size_t>(in_d) * seq_l * sizeof(_Float16));
                output_surface = make_ane_iosurface(static_cast<size_t>(out_d) * seq_l * sizeof(_Float16));
                if (!input_surface || !output_surface) {
                    err_out = "ANE IOSurface allocation failed";
                    release();
                    return false;
                }
                input_obj = reinterpret_cast<WrapSurfFn>(objc_msgSend)(
                    surf_cls, @selector(objectWithIOSurface:), input_surface);
                output_obj = reinterpret_cast<WrapSurfFn>(objc_msgSend)(
                    surf_cls, @selector(objectWithIOSurface:), output_surface);
                if (!input_obj || !output_obj) {
                    err_out = "ANE IOSurfaceObject creation failed";
                    release();
                    return false;
                }
                request = reinterpret_cast<MakeReqFn>(objc_msgSend)(
                    req_cls,
                    @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
                    @[ input_obj ], @[ @0 ], @[ output_obj ], @[ @0 ], nil, nil, @0);
                if (!request) {
                    err_out = "ANE request creation failed";
                    release();
                    return false;
                }
                return true;
            } @catch (NSException* ex) {
                err_out = ns_exception_text("ANE compile_and_load", ex);
                release();
                return false;
            }
        }
    }

    bool write_input_planar(const _Float16* planar_k_s, std::string& err_out) const noexcept {
        if (!input_surface || !planar_k_s) {
            err_out = "ANE input IOSurface is null";
            return false;
        }
        const kern_return_t kr = IOSurfaceLock(input_surface, 0, nullptr);
        if (kr != kIOReturnSuccess) {
            err_out = "ANE IOSurfaceLock(input) failed with kern_return=" + std::to_string(kr);
            return false;
        }
        void* base = IOSurfaceGetBaseAddress(input_surface);
        if (!base) {
            IOSurfaceUnlock(input_surface, 0, nullptr);
            err_out = "ANE IOSurfaceGetBaseAddress(input) returned null";
            return false;
        }
        std::memcpy(base, planar_k_s, static_cast<size_t>(in_dim) * seq_len * sizeof(_Float16));
        const kern_return_t ur = IOSurfaceUnlock(input_surface, 0, nullptr);
        if (ur != kIOReturnSuccess) {
            err_out = "ANE IOSurfaceUnlock(input) failed with kern_return=" + std::to_string(ur);
            return false;
        }
        return true;
    }

    bool eval(std::string& err_out, double* out_eval_ms, double* out_t0 = nullptr, double* out_t1 = nullptr) const {
        @autoreleasepool {
            @try {
                const double t0 = now_ms();
                NSError* err = nil;
                using EvalFn = BOOL (*)(id, SEL, unsigned int, id, id, NSError**);
                const BOOL ok = reinterpret_cast<EvalFn>(objc_msgSend)(
                    model, @selector(evaluateWithQoS:options:request:error:),
                    21u, exec_options, request, &err);
                const double t1 = now_ms();
                if (out_t0) *out_t0 = t0;
                if (out_t1) *out_t1 = t1;
                if (out_eval_ms) *out_eval_ms = t1 - t0;
                if (!ok) {
                    err_out = ns_err_text(@"ANE eval failed", err);
                    return false;
                }
                return true;
            } @catch (NSException* ex) {
                err_out = ns_exception_text("ANE eval", ex);
                return false;
            }
        }
    }

    bool read_and_unscale_to_bf16(
        const float* inv_x_scale,
        uint32_t valid_m,
        uint32_t out_row_offset,
        uint32_t full_n,
        uint16_t* out_bf16,
        std::string& err_out) const noexcept
    {
        if (!output_surface || !inv_x_scale || !out_bf16) {
            err_out = "ANE output IOSurface or destination buffer is null";
            return false;
        }
        const kern_return_t kr = IOSurfaceLock(output_surface, kIOSurfaceLockReadOnly, nullptr);
        if (kr != kIOReturnSuccess) {
            err_out = "ANE IOSurfaceLock(output) failed with kern_return=" + std::to_string(kr);
            return false;
        }
        const auto* base = static_cast<const _Float16*>(IOSurfaceGetBaseAddress(output_surface));
        if (!base) {
            IOSurfaceUnlock(output_surface, kIOSurfaceLockReadOnly, nullptr);
            err_out = "ANE IOSurfaceGetBaseAddress(output) returned null";
            return false;
        }
        for (uint32_t r = 0u; r < out_dim; ++r) {
            const float iw = inv_w_scale[r];
            const _Float16* src_row = base + static_cast<size_t>(r) * seq_len;
            const uint32_t col = out_row_offset + r;
            for (uint32_t m = 0u; m < valid_m; ++m) {
                const float y = static_cast<float>(src_row[m]) * inv_x_scale[m] * iw;
                out_bf16[static_cast<size_t>(m) * full_n + col] = f32_to_bf16_rne(y);
            }
        }
        const kern_return_t ur = IOSurfaceUnlock(output_surface, kIOSurfaceLockReadOnly, nullptr);
        if (ur != kIOReturnSuccess) {
            err_out = "ANE IOSurfaceUnlock(output) failed with kern_return=" + std::to_string(ur);
            return false;
        }
        return true;
    }
};

struct DualAnePair {
    uint32_t in_dim = 0u;
    uint32_t out_dim = 0u;
    uint32_t n0 = 0u;
    uint32_t n1 = 0u;
    uint32_t seq_len = 0u;
    float safe_act_peak = 4.0f;
    const uint8_t* w_fp8_ptr = nullptr;
    const uint8_t* w_s2d_ptr = nullptr;
    uint64_t w_digest = 0ULL;
    SingleDieAneModel die0; // physical ane_instance=1
    SingleDieAneModel die1; // physical ane_instance=2

    bool compile(
        const float* w_f32,
        uint32_t N,
        uint32_t K,
        uint32_t seq_l,
        const uint8_t* src_w_fp8,
        const uint8_t* src_w_s2d,
        uint64_t src_digest,
        std::string& err_out,
        double* out_compile_ms = nullptr)
    {
        const double t0 = now_ms();
        in_dim = K;
        out_dim = N;
        seq_len = seq_l;
        n0 = N / 2u;
        n1 = N - n0;
        w_fp8_ptr = src_w_fp8;
        w_s2d_ptr = src_w_s2d;
        w_digest = src_digest;
        if (n0 == 0u || n1 == 0u) {
            err_out = "Dual-ANE requires N >= 2";
            return false;
        }
        std::string e0, e1;
        bool ok0 = false, ok1 = false;
        std::thread th0([&]() {
            try {
                ok0 = die0.compile_and_load(w_f32, K, n0, seq_l, 1, e0);
            } catch (const std::exception& ex) {
                e0 = std::string("std::exception: ") + ex.what();
                ok0 = false;
            } catch (...) {
                e0 = "unknown exception in die0 compile thread";
                ok0 = false;
            }
        });
        std::thread th1([&]() {
            try {
                ok1 = die1.compile_and_load(w_f32 + static_cast<size_t>(n0) * K, K, n1, seq_l, 2, e1);
            } catch (const std::exception& ex) {
                e1 = std::string("std::exception: ") + ex.what();
                ok1 = false;
            } catch (...) {
                e1 = "unknown exception in die1 compile thread";
                ok1 = false;
            }
        });
        th0.join();
        th1.join();
        if (out_compile_ms) *out_compile_ms = now_ms() - t0;
        if (!ok0 || !ok1) {
            err_out = (!ok0 ? ("die0: " + e0) : "") + ((!ok0 && !ok1) ? "; " : "") + (!ok1 ? ("die1: " + e1) : "");
            die0.release();
            die1.release();
            return false;
        }
        const float max_l1 = std::max(die0.max_w_row_l1, die1.max_w_row_l1);
        safe_act_peak = safe_target_act_peak(K, max_l1);
        return true;
    }

    bool eval_chunk(
        const uint16_t* x_bf16,
        uint32_t valid_m,
        uint16_t* out_bf16,
        std::string& err_out,
        double* out_ane0_ms = nullptr,
        double* out_ane1_ms = nullptr,
        double* out_overlap_ms = nullptr,
        bool* out_dual_die_overlap = nullptr) const
    {
        // Per-token scaling into provably ANE-safe FP16 range (<= 24,576 < 32,768 cliff) + planar [K, S] pack
        std::vector<float> inv_x_scale(valid_m, 1.0f);
        std::vector<_Float16> planar(static_cast<size_t>(in_dim) * seq_len, static_cast<_Float16>(0.0f));
        for (uint32_t m = 0u; m < valid_m; ++m) {
            const uint16_t* xrow = x_bf16 + static_cast<size_t>(m) * in_dim;
            float amax = 0.0f;
            for (uint32_t k = 0u; k < in_dim; ++k) {
                const float a = std::fabs(bf16_to_f32(xrow[k]));
                if (a > amax) amax = a;
            }
            float xs = (amax > 1e-6f) ? (safe_act_peak / amax) : 1.0f;
            xs = std::clamp(xs, kMinSafeScale, 16384.0f);
            inv_x_scale[m] = 1.0f / xs;
            for (uint32_t k = 0u; k < in_dim; ++k) {
                const float scaled = std::clamp(bf16_to_f32(xrow[k]) * xs, -kFp16Max, kFp16Max);
                planar[static_cast<size_t>(k) * seq_len + m] = static_cast<_Float16>(scaled);
            }
        }
        if (!die0.write_input_planar(planar.data(), err_out)) return false;
        if (!die1.write_input_planar(planar.data(), err_out)) return false;

        std::string e0, e1;
        bool ok0 = false, ok1 = false;
        double ms0 = 0.0, ms1 = 0.0;
        double t0_s = 0.0, t0_e = 0.0, t1_s = 0.0, t1_e = 0.0;
        const double tw0 = now_ms();
        std::thread th0([&]() {
            try {
                ok0 = die0.eval(e0, &ms0, &t0_s, &t0_e);
            } catch (const std::exception& ex) {
                e0 = std::string("std::exception: ") + ex.what();
                ok0 = false;
            } catch (...) {
                e0 = "unknown exception in die0 eval thread";
                ok0 = false;
            }
        });
        std::thread th1([&]() {
            try {
                ok1 = die1.eval(e1, &ms1, &t1_s, &t1_e);
            } catch (const std::exception& ex) {
                e1 = std::string("std::exception: ") + ex.what();
                ok1 = false;
            } catch (...) {
                e1 = "unknown exception in die1 eval thread";
                ok1 = false;
            }
        });
        th0.join();
        th1.join();
        const double tw1 = now_ms();
        const double overlap_ms = (ok0 && ok1)
            ? std::max(0.0, std::min(t0_e, t1_e) - std::max(t0_s, t1_s))
            : 0.0;
        const double wall_ms = tw1 - tw0;
        const bool overlapped = (ok0 && ok1 && overlap_ms > 0.0 && wall_ms < 0.90 * (ms0 + ms1));
        if (out_ane0_ms) *out_ane0_ms = ms0;
        if (out_ane1_ms) *out_ane1_ms = ms1;
        if (out_overlap_ms) *out_overlap_ms = overlap_ms;
        if (out_dual_die_overlap) *out_dual_die_overlap = overlapped;
        if (!ok0 || !ok1) {
            err_out = (!ok0 ? ("die0: " + e0) : "") + ((!ok0 && !ok1) ? "; " : "") + (!ok1 ? ("die1: " + e1) : "");
            return false;
        }
        if (!die0.read_and_unscale_to_bf16(inv_x_scale.data(), valid_m, 0u, out_dim, out_bf16, err_out)) {
            return false;
        }
        if (!die1.read_and_unscale_to_bf16(inv_x_scale.data(), valid_m, n0, out_dim, out_bf16, err_out)) {
            return false;
        }
        return true;
    }
};

using PairKey = std::tuple<uint32_t, uint32_t, uint32_t>; // (layer_idx, op_id, seq_bucket)

} // namespace

struct DualAneT4Engine::Impl {
    std::mutex mu;
    bool runtime_checked = false;
    bool runtime_ok = false;
    std::string runtime_err;
    std::map<PairKey, std::unique_ptr<DualAnePair>> pairs;
    uint64_t eval_pairs_total = 0ULL;

    DualAnePair* get_or_compile(
        uint32_t layer_idx,
        uint32_t op_id,
        const uint8_t* w_fp8,
        const uint8_t* w_s2d,
        uint32_t N,
        uint32_t K,
        uint32_t seq_bucket,
        std::string& err_out,
        double* out_compile_ms = nullptr)
    {
        const uint64_t digest = compute_weight_digest(w_fp8, w_s2d, N, K);
        const PairKey key{layer_idx, op_id, seq_bucket};
        auto it = pairs.find(key);
        if (it != pairs.end()) {
            DualAnePair* cached = it->second.get();
            if (cached->in_dim == K &&
                cached->out_dim == N &&
                cached->w_fp8_ptr == w_fp8 &&
                cached->w_s2d_ptr == w_s2d &&
                cached->w_digest == digest) {
                if (out_compile_ms) *out_compile_ms = 0.0;
                return cached;
            }
            pairs.erase(it);
        }
        std::vector<float> w_f32(static_cast<size_t>(N) * K);
        dequant_mxfp8_to_f32(w_fp8, w_s2d, N, K, /*scales_is_2d=*/true, w_f32.data());
        auto pair = std::make_unique<DualAnePair>();
        if (!pair->compile(w_f32.data(), N, K, seq_bucket, w_fp8, w_s2d, digest, err_out, out_compile_ms)) {
            return nullptr;
        }
        DualAnePair* raw = pair.get();
        pairs.emplace(key, std::move(pair));
        return raw;
    }
};

DualAneT4Engine::DualAneT4Engine() : impl_(new Impl()) {}

DualAneT4Engine::~DualAneT4Engine() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool DualAneT4Engine::ensure_runtime_ready(std::string& err_out) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->runtime_checked) {
        impl_->runtime_checked = true;
        impl_->runtime_ok = load_ane_framework_once(impl_->runtime_err);
    }
    if (!impl_->runtime_ok) {
        err_out = impl_->runtime_err;
        return false;
    }
    return true;
}

bool DualAneT4Engine::run_linear_bf16(
    uint32_t layer_idx,
    uint32_t op_id,
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_s2d,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint16_t* out_bf16,
    std::string& err_out,
    double* out_ane0_ms,
    double* out_ane1_ms,
    double* out_overlap_ms,
    bool* out_dual_die_overlap)
{
    if (!x_bf16 || !w_fp8 || !w_s2d || !out_bf16 || M == 0u || N < 2u || (K % 32u) != 0u) {
        err_out = "Invalid arguments to DualAneT4Engine::run_linear_bf16";
        return false;
    }
    if (!ensure_runtime_ready(err_out)) return false;

    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint32_t seq_bucket = select_ane_seq_bucket(M);
    DualAnePair* pair = impl_->get_or_compile(
        layer_idx, op_id, w_fp8, w_s2d, N, K, seq_bucket, err_out);
    if (!pair) return false;

    double sum_a0 = 0.0, sum_a1 = 0.0, sum_ov = 0.0;
    uint32_t chunks = 0u, ov_chunks = 0u;
    for (uint32_t off = 0u; off < M; off += seq_bucket) {
        const uint32_t valid_m = std::min<uint32_t>(seq_bucket, M - off);
        double ms0 = 0.0, ms1 = 0.0, ov = 0.0;
        bool overlapped = false;
        if (!pair->eval_chunk(
                x_bf16 + static_cast<size_t>(off) * K,
                valid_m,
                out_bf16 + static_cast<size_t>(off) * N,
                err_out,
                &ms0,
                &ms1,
                &ov,
                &overlapped)) {
            return false;
        }
        sum_a0 += ms0;
        sum_a1 += ms1;
        sum_ov += ov;
        chunks += 1u;
        if (overlapped) ov_chunks += 1u;
        impl_->eval_pairs_total += 1ULL;
    }
    if (out_ane0_ms) *out_ane0_ms = sum_a0;
    if (out_ane1_ms) *out_ane1_ms = sum_a1;
    if (out_overlap_ms) *out_overlap_ms = sum_ov;
    if (out_dual_die_overlap) *out_dual_die_overlap = (chunks > 0u && ov_chunks * 2u >= chunks);
    return true;
}

bool DualAneT4Engine::run_swiglu_pair_bf16(
    uint32_t layer_idx,
    const uint16_t* x_bf16,
    const uint8_t* w1_fp8,
    const uint8_t* w1_s2d,
    const uint8_t* w3_fp8,
    const uint8_t* w3_s2d,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float swiglu_limit,
    uint16_t* out_mid_bf16,
    std::string& err_out)
{
    if (!x_bf16 || !w1_fp8 || !w1_s2d || !w3_fp8 || !w3_s2d || !out_mid_bf16 || M == 0u || N < 32u || (N % 32u) != 0u) {
        err_out = "Invalid arguments to DualAneT4Engine::run_swiglu_pair_bf16";
        return false;
    }
    std::vector<uint16_t> gate_bf(static_cast<size_t>(M) * N);
    std::vector<uint16_t> up_bf(static_cast<size_t>(M) * N);
    if (!run_linear_bf16(layer_idx, 101u, x_bf16, w1_fp8, w1_s2d, M, N, K, gate_bf.data(), err_out)) {
        return false;
    }
    if (!run_linear_bf16(layer_idx, 102u, x_bf16, w3_fp8, w3_s2d, M, N, K, up_bf.data(), err_out)) {
        return false;
    }
    swiglu_act_quant_bf16_host(gate_bf.data(), up_bf.data(), M, N, swiglu_limit, out_mid_bf16);
    return true;
}

bool DualAneT4Engine::run_linear_mtl_shared(
    uint32_t layer_idx,
    uint32_t op_id,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> s2d_buf,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    id<MTLBuffer> out_buf,
    std::string& err_out)
{
    @try {
        if (!x_buf || !w_buf || !s2d_buf || !out_buf) {
            err_out = "Nil Metal buffer passed to DualAneT4Engine";
            return false;
        }
        if (x_buf.storageMode != MTLStorageModeShared ||
            w_buf.storageMode != MTLStorageModeShared ||
            s2d_buf.storageMode != MTLStorageModeShared ||
            out_buf.storageMode != MTLStorageModeShared) {
            err_out = "DualAneT4Engine requires MTLStorageModeShared buffers";
            return false;
        }
        return run_linear_bf16(
            layer_idx,
            op_id,
            static_cast<const uint16_t*>(x_buf.contents),
            static_cast<const uint8_t*>(w_buf.contents),
            static_cast<const uint8_t*>(s2d_buf.contents),
            M, N, K,
            static_cast<uint16_t*>(out_buf.contents),
            err_out);
    } @catch (NSException* ex) {
        err_out = ns_exception_text("DualAneT4Engine::run_linear_mtl_shared", ex);
        return false;
    }
}

bool DualAneT4Engine::run_swiglu_pair_mtl_shared(
    uint32_t layer_idx,
    id<MTLBuffer> x_buf,
    id<MTLBuffer> w1_buf,
    id<MTLBuffer> s1_buf,
    id<MTLBuffer> w3_buf,
    id<MTLBuffer> s3_buf,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float swiglu_limit,
    id<MTLBuffer> out_mid_buf,
    std::string& err_out)
{
    @try {
        if (!x_buf || !w1_buf || !s1_buf || !w3_buf || !s3_buf || !out_mid_buf) {
            err_out = "Nil Metal buffer passed to DualAneT4Engine::run_swiglu_pair_mtl_shared";
            return false;
        }
        if (x_buf.storageMode != MTLStorageModeShared ||
            w1_buf.storageMode != MTLStorageModeShared ||
            s1_buf.storageMode != MTLStorageModeShared ||
            w3_buf.storageMode != MTLStorageModeShared ||
            s3_buf.storageMode != MTLStorageModeShared ||
            out_mid_buf.storageMode != MTLStorageModeShared) {
            err_out = "DualAneT4Engine requires MTLStorageModeShared buffers";
            return false;
        }
        return run_swiglu_pair_bf16(
            layer_idx,
            static_cast<const uint16_t*>(x_buf.contents),
            static_cast<const uint8_t*>(w1_buf.contents),
            static_cast<const uint8_t*>(s1_buf.contents),
            static_cast<const uint8_t*>(w3_buf.contents),
            static_cast<const uint8_t*>(s3_buf.contents),
            M, N, K, swiglu_limit,
            static_cast<uint16_t*>(out_mid_buf.contents),
            err_out);
    } @catch (NSException* ex) {
        err_out = ns_exception_text("DualAneT4Engine::run_swiglu_pair_mtl_shared", ex);
        return false;
    }
}

void DualAneT4Engine::shutdown() noexcept {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->pairs.clear();
}

uint64_t DualAneT4Engine::compiled_pair_count() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return static_cast<uint64_t>(impl_->pairs.size());
}

uint64_t DualAneT4Engine::total_eval_pairs() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->eval_pairs_total;
}

} // namespace v41::tb4

extern "C" {

int v41_tb4_ane_available(void) {
    std::string err;
    return v41::tb4::load_ane_framework_once(err) ? 1 : 0;
}

void v41_tb4_dequant_mxfp8_to_f32(
    const uint8_t* w_fp8,
    const uint8_t* scales_u8,
    uint32_t N,
    uint32_t K,
    uint8_t scales_is_2d,
    float* out_f32)
{
    if (!w_fp8 || !scales_u8 || !out_f32) return;
    v41::tb4::dequant_mxfp8_to_f32(w_fp8, scales_u8, N, K, scales_is_2d != 0u, out_f32);
}

float v41_tb4_round_e4m3_act_quant_host(float a, float sc_f) {
    return v41::tb4::round_e4m3_act_quant_host(a, sc_f);
}

float v41_tb4_safe_target_act_peak(uint32_t K, float max_w_row_l1) {
    return v41::tb4::safe_target_act_peak(K, max_w_row_l1);
}

void v41_tb4_swiglu_quant_host(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    uint32_t M,
    uint32_t N,
    float swiglu_limit,
    uint16_t* out_mid_bf16)
{
    if (!gate_bf16 || !up_bf16 || !out_mid_bf16 || M == 0u || (N % 32u) != 0u) return;
    v41::tb4::swiglu_act_quant_bf16_host(gate_bf16, up_bf16, M, N, swiglu_limit, out_mid_bf16);
}

int v41_tb4_ane_t4_bench_linear(
    const uint16_t* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_s2d,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    struct V41Tb4AneBenchResultC* out_res,
    char* err_buf,
    size_t err_buf_cap)
{
    auto set_err = [&](const std::string& msg) {
        if (err_buf && err_buf_cap > 0u) {
            const size_t n = std::min<size_t>(msg.size(), err_buf_cap - 1u);
            std::memcpy(err_buf, msg.data(), n);
            err_buf[n] = '\0';
        }
    };
    if (!x_bf16 || !w_fp8 || !w_s2d || !out_res || M == 0u || N < 2u || (K % 32u) != 0u) {
        set_err("Invalid arguments to v41_tb4_ane_t4_bench_linear");
        return -1;
    }
    std::memset(out_res, 0, sizeof(*out_res));
    std::string err;
    if (!v41::tb4::load_ane_framework_once(err)) {
        out_res->status = 2u;
        set_err(err);
        return -2;
    }

    const uint32_t seq_bucket = v41::tb4::select_ane_seq_bucket(M);
    std::vector<float> w_f32(static_cast<size_t>(N) * K);
    v41::tb4::dequant_mxfp8_to_f32(w_fp8, w_s2d, N, K, /*scales_is_2d=*/true, w_f32.data());

    v41::tb4::DualAnePair pair;
    double compile_ms = 0.0;
    const uint64_t digest = v41::tb4::compute_weight_digest(w_fp8, w_s2d, N, K);
    if (!pair.compile(w_f32.data(), N, K, seq_bucket, w_fp8, w_s2d, digest, err, &compile_ms)) {
        out_res->status = 3u;
        set_err(err);
        return -3;
    }

    std::vector<uint16_t> out_bf16(static_cast<size_t>(M) * N, 0u);
    const uint32_t wu = std::max<uint32_t>(1u, warmup_iters);
    const uint32_t it = std::max<uint32_t>(3u, bench_iters);

    for (uint32_t w = 0u; w < wu; ++w) {
        for (uint32_t off = 0u; off < M; off += seq_bucket) {
            const uint32_t valid_m = std::min<uint32_t>(seq_bucket, M - off);
            if (!pair.eval_chunk(
                    x_bf16 + static_cast<size_t>(off) * K,
                    valid_m,
                    out_bf16.data() + static_cast<size_t>(off) * N,
                    err)) {
                out_res->status = 4u;
                set_err(err);
                return -4;
            }
        }
    }

    std::vector<double> samples;
    samples.reserve(it);
    double sum_a0 = 0.0, sum_a1 = 0.0, sum_ov = 0.0;
    uint32_t ov_chunks = 0u, total_chunks = 0u;
    for (uint32_t k = 0u; k < it; ++k) {
        const double t0 = v41::tb4::now_ms();
        double a0_sum = 0.0, a1_sum = 0.0, ov_sum = 0.0;
        for (uint32_t off = 0u; off < M; off += seq_bucket) {
            const uint32_t valid_m = std::min<uint32_t>(seq_bucket, M - off);
            double a0 = 0.0, a1 = 0.0, ov = 0.0;
            bool overlapped = false;
            if (!pair.eval_chunk(
                    x_bf16 + static_cast<size_t>(off) * K,
                    valid_m,
                    out_bf16.data() + static_cast<size_t>(off) * N,
                    err, &a0, &a1, &ov, &overlapped)) {
                out_res->status = 5u;
                set_err(err);
                return -5;
            }
            a0_sum += a0;
            a1_sum += a1;
            ov_sum += ov;
            total_chunks += 1u;
            if (overlapped) ov_chunks += 1u;
        }
        samples.push_back(v41::tb4::now_ms() - t0);
        sum_a0 += a0_sum;
        sum_a1 += a1_sum;
        sum_ov += ov_sum;
    }

    // Exact FP32 reference check over sampled rows + full M*N non-finite scan
    uint32_t non_fin = 0u;
    const size_t total_out = static_cast<size_t>(M) * N;
    for (size_t i = 0u; i < total_out; ++i) {
        if (!std::isfinite(v41::tb4::bf16_to_f32(out_bf16[i]))) {
            non_fin++;
        }
    }
    const uint32_t check_rows = std::min<uint32_t>(M, 64u);
    double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
    for (uint32_t i = 0u; i < check_rows; ++i) {
        const uint32_t m = (check_rows == M) ? i : static_cast<uint32_t>((uint64_t(i) * (M - 1u)) / (check_rows - 1u));
        const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const float* wr = w_f32.data() + static_cast<size_t>(n) * K;
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(v41::tb4::bf16_to_f32(xr[k])) * static_cast<double>(wr[k]);
            }
            const float got = v41::tb4::bf16_to_f32(out_bf16[static_cast<size_t>(m) * N + n]);
            if (!std::isfinite(got)) {
                continue;
            }
            const double d = std::fabs(static_cast<double>(got) - acc);
            sq_err += d * d;
            sq_ref += acc * acc;
            if (d > max_abs) max_abs = d;
        }
    }

    std::sort(samples.begin(), samples.end());
    out_res->status = 0u;
    out_res->seq_bucket = seq_bucket;
    out_res->non_finite_count = non_fin;
    out_res->dies_used = (total_chunks > 0u && ov_chunks * 2u >= total_chunks) ? 2u : 1u;
    out_res->compile_ms = compile_ms;
    out_res->eval_min_ms = samples.front();
    out_res->eval_median_ms = samples[samples.size() / 2u];
    out_res->ane0_eval_ms = sum_a0 / static_cast<double>(it);
    out_res->ane1_eval_ms = sum_a1 / static_cast<double>(it);
    out_res->eval_overlap_ms = sum_ov / static_cast<double>(it);
    out_res->rmse_vs_f32 = std::sqrt(sq_err / static_cast<double>(static_cast<size_t>(check_rows) * N));
    out_res->max_abs_vs_f32 = max_abs;
    out_res->rel_l2_vs_f32 = std::sqrt(sq_err) / std::sqrt(std::max(sq_ref, 1e-30));
    return 0;
}

int v41_tb4_ane_t4_bench_swiglu_pair(
    const uint16_t* x_bf16,
    const uint8_t* w1_fp8,
    const uint8_t* w1_s2d,
    const uint8_t* w3_fp8,
    const uint8_t* w3_s2d,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float swiglu_limit,
    struct V41Tb4AneBenchResultC* out_res,
    char* err_buf,
    size_t err_buf_cap)
{
    auto set_err = [&](const std::string& msg) {
        if (err_buf && err_buf_cap > 0u) {
            const size_t n = std::min<size_t>(msg.size(), err_buf_cap - 1u);
            std::memcpy(err_buf, msg.data(), n);
            err_buf[n] = '\0';
        }
    };
    if (!x_bf16 || !w1_fp8 || !w1_s2d || !w3_fp8 || !w3_s2d || !out_res || M == 0u || N < 32u || (N % 32u) != 0u || (K % 32u) != 0u) {
        set_err("Invalid arguments to v41_tb4_ane_t4_bench_swiglu_pair");
        return -1;
    }
    std::memset(out_res, 0, sizeof(*out_res));
    v41::tb4::DualAneT4Engine eng;
    std::string err;
    std::vector<uint16_t> out_mid(static_cast<size_t>(M) * N, 0u);
    const double t0 = v41::tb4::now_ms();
    if (!eng.run_swiglu_pair_bf16(20u, x_bf16, w1_fp8, w1_s2d, w3_fp8, w3_s2d, M, N, K, swiglu_limit, out_mid.data(), err)) {
        out_res->status = 3u;
        set_err(err);
        return -3;
    }
    const double compile_plus_first_ms = v41::tb4::now_ms() - t0;
    const double t1 = v41::tb4::now_ms();
    if (!eng.run_swiglu_pair_bf16(20u, x_bf16, w1_fp8, w1_s2d, w3_fp8, w3_s2d, M, N, K, swiglu_limit, out_mid.data(), err)) {
        out_res->status = 4u;
        set_err(err);
        return -4;
    }
    const double eval_ms = v41::tb4::now_ms() - t1;

    uint32_t non_fin = 0u;
    for (uint16_t h : out_mid) {
        if (!std::isfinite(v41::tb4::bf16_to_f32(h))) non_fin++;
    }
    std::vector<float> w1_f32(static_cast<size_t>(N) * K);
    std::vector<float> w3_f32(static_cast<size_t>(N) * K);
    v41::tb4::dequant_mxfp8_to_f32(w1_fp8, w1_s2d, N, K, /*scales_is_2d=*/true, w1_f32.data());
    v41::tb4::dequant_mxfp8_to_f32(w3_fp8, w3_s2d, N, K, /*scales_is_2d=*/true, w3_f32.data());
    const uint32_t check_rows = std::min<uint32_t>(M, 32u);
    std::vector<uint16_t> ref_g(static_cast<size_t>(check_rows) * N);
    std::vector<uint16_t> ref_u(static_cast<size_t>(check_rows) * N);
    std::vector<uint16_t> ref_mid(static_cast<size_t>(check_rows) * N);
    std::vector<uint32_t> row_idx(check_rows);
    for (uint32_t i = 0u; i < check_rows; ++i) {
        const uint32_t m = (check_rows == M) ? i : static_cast<uint32_t>((uint64_t(i) * (M - 1u)) / (check_rows - 1u));
        row_idx[i] = m;
        const uint16_t* xr = x_bf16 + static_cast<size_t>(m) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const float* w1r = w1_f32.data() + static_cast<size_t>(n) * K;
            const float* w3r = w3_f32.data() + static_cast<size_t>(n) * K;
            double gacc = 0.0, uacc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                const double xv = static_cast<double>(v41::tb4::bf16_to_f32(xr[k]));
                gacc += xv * static_cast<double>(w1r[k]);
                uacc += xv * static_cast<double>(w3r[k]);
            }
            ref_g[static_cast<size_t>(i) * N + n] = v41::tb4::f32_to_bf16_rne(static_cast<float>(gacc));
            ref_u[static_cast<size_t>(i) * N + n] = v41::tb4::f32_to_bf16_rne(static_cast<float>(uacc));
        }
    }
    v41::tb4::swiglu_act_quant_bf16_host(ref_g.data(), ref_u.data(), check_rows, N, swiglu_limit, ref_mid.data());
    double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
    for (uint32_t i = 0u; i < check_rows; ++i) {
        const uint32_t m = row_idx[i];
        for (uint32_t n = 0u; n < N; ++n) {
            const float got = v41::tb4::bf16_to_f32(out_mid[static_cast<size_t>(m) * N + n]);
            const float ref = v41::tb4::bf16_to_f32(ref_mid[static_cast<size_t>(i) * N + n]);
            if (!std::isfinite(got) || !std::isfinite(ref)) continue;
            const double d = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
            sq_err += d * d;
            sq_ref += static_cast<double>(ref) * static_cast<double>(ref);
            if (d > max_abs) max_abs = d;
        }
    }
    out_res->status = 0u;
    out_res->seq_bucket = v41::tb4::select_ane_seq_bucket(M);
    out_res->non_finite_count = non_fin;
    out_res->dies_used = 0u; // Combined w1+w3+SwiGLU path reports wall timing truthfully without guessing die overlap
    out_res->compile_ms = std::max(0.0, compile_plus_first_ms - eval_ms);
    out_res->eval_min_ms = eval_ms;
    out_res->eval_median_ms = eval_ms;
    out_res->rmse_vs_f32 = std::sqrt(sq_err / static_cast<double>(static_cast<size_t>(check_rows) * N));
    out_res->max_abs_vs_f32 = max_abs;
    out_res->rel_l2_vs_f32 = std::sqrt(sq_err) / std::sqrt(std::max(sq_ref, 1e-30));
    return 0;
}

} // extern "C"
