// SPDX-License-Identifier: MIT
// Campaign UP-3 Rebuilt Wave 0 Probe Wheel Host Driver: W0-UP3-H1 (p3_int8_nax_bench_v2.mm)
// Strict FIFO-only hardware benchmark driver — DO NOT invoke directly outside .fifo_queue/run_exclusive.sh!
// Offline-compiled with:
//   clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Werror -isysroot <MacOSX27.2.sdk> -c

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

struct H1BenchParamsHost {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t b2_base;
    uint32_t num_experts;
    uint32_t expert_idx;
    uint32_t escape_mode;
    uint32_t _pad;
};

static double percentile_sorted(std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * double(v.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1u, v.size() - 1u);
    const double frac = idx - double(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static uint16_t f32_to_bf16_rne(float x) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t lsb = (bits >> 16u) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16u);
}

static uint16_t f32_to_fp16_bits(float x) {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float decode_e4m3_byte(uint8_t b) {
    const float s = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t e = (b >> 3u) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) return s * (static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, -6);
    return s * (1.0f + static_cast<float>(m) * 0.125f) * std::ldexp(1.0f, int(e) - 7);
}

static bool build_h1_pso(
    id<MTL4Compiler> compiler,
    id<MTLLibrary> lib,
    id<MTLBinaryArchive> bin_archive,
    const char* name,
    uint32_t expected_tg_threads,
    id<MTLComputePipelineState> __strong& out_pso,
    std::string& err_out)
{
    MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
    fd.library = lib;
    fd.name = [NSString stringWithUTF8String:name];
    MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fd;
    pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    NSError* err = nil;
    out_pso = [compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
    if (!out_pso) {
        err_out = std::string("H1 PSO failed for ") + name + ": "
                + (err ? std::string([[err localizedDescription] UTF8String]) : "unknown");
        return false;
    }
    if (out_pso.maxTotalThreadsPerThreadgroup < expected_tg_threads ||
        out_pso.threadExecutionWidth != 32u ||
        out_pso.staticThreadgroupMemoryLength > 32768u) {
        err_out = std::string("H1 PSO invariants failed for ") + name
                + " (maxTG=" + std::to_string(out_pso.maxTotalThreadsPerThreadgroup)
                + ", simd=" + std::to_string(out_pso.threadExecutionWidth)
                + ", staticTGMem=" + std::to_string(out_pso.staticThreadgroupMemoryLength) + ")";
        return false;
    }
    if (bin_archive) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            err_out = std::string("H1 MTLFunction lookup failed for ") + name;
            return false;
        }
        MTLComputePipelineDescriptor* bpd = [MTLComputePipelineDescriptor new];
        bpd.computeFunction = fn;
        bpd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        NSError* aerr = nil;
        if (![bin_archive addComputePipelineFunctionsWithDescriptor:bpd error:&aerr]) {
            err_out = std::string("H1 MTLBinaryArchive add failed for ") + name + ": "
                    + (aerr ? std::string([[aerr localizedDescription] UTF8String]) : "unknown");
            return false;
        }
    }
    return true;
}

extern "C" int v41_up3_run_w0_h1_bench(
    const char* metal_path,
    uint32_t num_experts,
    uint32_t M,
    uint32_t reps,
    double* out_v2_bf16_tflops,
    double* out_v6a_g64bf16_tflops,
    double* out_v6b_bk32_tga_tflops,
    double* out_v6c_mreuse2_tflops,
    double* out_p4_speedup_vs_bf16,
    char* err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        if (!metal_path || num_experts < 24u || M < 128u || (M % 128u) != 0u || reps < 11u) {
            if (err_buf && err_buf_len > 0u) {
                std::snprintf(err_buf, err_buf_len,
                    "W0-UP3-H1 requires metal_path, num_experts>=24, M>=128 (mult of 128), reps>=11");
            }
            return -1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -2;

        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) return -3;

        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) return -4;

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source = src;
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            if (err_buf && err_buf_len > 0u) {
                std::snprintf(err_buf, err_buf_len, "MTL4 compile error: %s",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            return -5;
        }

        MTLBinaryArchiveDescriptor* badesc = [MTLBinaryArchiveDescriptor new];
        id<MTLBinaryArchive> bin_archive = [dev newBinaryArchiveWithDescriptor:badesc error:&err];
        if (!bin_archive) {
            if (err_buf && err_buf_len > 0u) {
                std::snprintf(err_buf, err_buf_len, "MTLBinaryArchive create error: %s",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            return -5;
        }

        const char* kNames[] = {
            "k_h1_v0_i8_i8_bk64_nsg8",
            "k_h1_v2_base_tgbf16_b2",
            "k_h1_v5_g32_ue8m0_nsg4",
            "k_h1_v6a_g64_bf16_bk64_nsg8",
            "k_h1_v6b_g64_bf16_bk32_tga_nsg8",
            "k_h1_v6c_g64_bf16_mreuse2_bm128_nsg8",
            "k_h1_v6d_g64_fp16_bk64_nsg8",
            "k_h1_v7_g128_bf16_bk64_nsg8",
            "k_h1_v9_stage_a_g64_bf16",
            "k_h1_v9_stage_a_g64_fp16",
            "k_h1_v9_stage_a_g32_ue8m0",
            "k_p4_bf16_unrolled_bk64",
            "k_p4_otf_e4m3_i8_1dg64_lut_bk64",
            "k_p4_otf_e4m3_i8_1dg64_hwrint_bk64",
        };
        const uint32_t kTgThreads[] = {
            256u, 128u, 128u, 256u, 256u, 256u, 256u, 256u,
            256u, 256u, 256u, 128u, 128u, 128u,
        };
        std::vector<id<MTLComputePipelineState>> psos(sizeof(kNames) / sizeof(kNames[0]));
        std::string perr;
        for (size_t i = 0u; i < psos.size(); ++i) {
            if (!build_h1_pso(compiler, lib, bin_archive, kNames[i], kTgThreads[i], psos[i], perr)) {
                if (err_buf && err_buf_len > 0u) std::snprintf(err_buf, err_buf_len, "%s", perr.c_str());
                return -6;
            }
            std::printf("[W0-UP3-H1-PSO] %-38s maxTG=%lu staticTGMem=%lu B\n",
                kNames[i],
                static_cast<unsigned long>(psos[i].maxTotalThreadsPerThreadgroup),
                static_cast<unsigned long>(psos[i].staticThreadgroupMemoryLength));
        }
        // Serialize MTLBinaryArchive to verify binary compilation & archive integrity (clean up immediately)
        NSString* tmp_arch = [NSTemporaryDirectory()
            stringByAppendingPathComponent:[NSString stringWithFormat:@"w0_h1_%u.metallibarchive", getpid()]];
        NSURL* arch_url = [NSURL fileURLWithPath:tmp_arch];
        if (![bin_archive serializeToURL:arch_url error:&err]) {
            if (err_buf && err_buf_len > 0u) {
                std::snprintf(err_buf, err_buf_len, "MTLBinaryArchive serialize error: %s",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            }
            return -6;
        }
        [[NSFileManager defaultManager] removeItemAtURL:arch_url error:nil];

        // Real W2 geometry across >=24 distinct experts (cold-SLC rotation!)
        const uint32_t N = 5120u;
        const uint32_t K = 2304u;
        const uint64_t w_bytes = uint64_t(num_experts) * (N >> 6u) * (K >> 8u) * 2080ULL * 4ULL;
        const uint64_t x_bf_bytes = uint64_t(M) * K * 2ULL;
        const uint64_t x_i8_bytes = uint64_t(M) * K;
        const uint64_t b_i8_bytes = uint64_t(N) * K; // Dedicated [N, K] B buffer for V0 (zero OOB!)
        const uint64_t sc_g64_bytes = uint64_t(M) * (K >> 6u) * 2ULL;
        const uint64_t sc_g32_bytes = uint64_t(M) * (K >> 5u);
        const uint64_t lut_bytes = 20ULL * 256ULL;
        const uint64_t tok_bytes = uint64_t(M) * 4ULL;
        const uint64_t y_bytes = uint64_t(M) * N * 4ULL; // Full int32_t[M, N] for V0 (also holds BF16 for V2..V7)!

        id<MTLBuffer> buf_w        = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x_bf     = [dev newBufferWithLength:x_bf_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x_i8     = [dev newBufferWithLength:x_i8_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b_i8     = [dev newBufferWithLength:b_i8_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sc_64    = [dev newBufferWithLength:sc_g64_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sc_64_h  = [dev newBufferWithLength:sc_g64_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sc_32    = [dev newBufferWithLength:sc_g32_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_p4_lut   = [dev newBufferWithLength:lut_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_tok      = [dev newBufferWithLength:tok_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y        = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_params   = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        if (!buf_w || !buf_x_bf || !buf_x_i8 || !buf_b_i8 || !buf_sc_64 || !buf_sc_64_h ||
            !buf_sc_32 || !buf_p4_lut || !buf_tok || !buf_y || !buf_params) {
            return -7;
        }

        // Seed deterministic non-trivial values into EVERY buffer and the ENTIRE buf_w!
        uint32_t rng = 0x9E3779B9u;
        auto next_u32 = [&rng]() -> uint32_t {
            rng ^= rng << 13u;
            rng ^= rng >> 17u;
            rng ^= rng << 5u;
            return rng;
        };
        uint32_t* tok_p = reinterpret_cast<uint32_t*>(buf_tok.contents);
        for (uint32_t i = 0u; i < M; ++i) tok_p[i] = (i * 131u) % M;

        uint32_t* w_p = reinterpret_cast<uint32_t*>(buf_w.contents);
        const uint64_t w_words = w_bytes / 4ULL;
        for (uint64_t i = 0u; i < w_words; ++i) {
            uint32_t word = next_u32();
            // Avoid E4M3 NaN encodings (0x7F / 0xFF) in the 4 KiB window read by P4 kernels
            if (i < 1024ULL) {
                uint8_t b[4];
                std::memcpy(b, &word, 4u);
                for (int j = 0; j < 4; ++j) {
                    if ((b[j] & 0x7Fu) == 0x7Fu) b[j] &= 0xFEu;
                }
                std::memcpy(&word, b, 4u);
            }
            w_p[i] = word;
        }
        uint16_t* xbf_p = reinterpret_cast<uint16_t*>(buf_x_bf.contents);
        for (uint64_t i = 0u; i < uint64_t(M) * K; ++i) {
            const float v = (float(int(next_u32() & 255u) - 128)) * 0.015625f;
            xbf_p[i] = f32_to_bf16_rne(v);
        }
        int8_t* xi8_p = reinterpret_cast<int8_t*>(buf_x_i8.contents);
        for (uint64_t i = 0u; i < x_i8_bytes; ++i) {
            xi8_p[i] = static_cast<int8_t>((int(next_u32() % 255u)) - 127);
        }
        int8_t* bi8_p = reinterpret_cast<int8_t*>(buf_b_i8.contents);
        for (uint64_t i = 0u; i < b_i8_bytes; ++i) {
            bi8_p[i] = static_cast<int8_t>((int(next_u32() % 255u)) - 127);
        }
        uint16_t* sc64_bf_p = reinterpret_cast<uint16_t*>(buf_sc_64.contents);
        uint16_t* sc64_h_p  = reinterpret_cast<uint16_t*>(buf_sc_64_h.contents);
        for (uint64_t i = 0u; i < uint64_t(M) * (K >> 6u); ++i) {
            const float sc = 0.0078125f * float(1u + (next_u32() & 15u));
            sc64_bf_p[i] = f32_to_bf16_rne(sc);
            sc64_h_p[i]  = f32_to_fp16_bits(sc);
        }
        uint8_t* sc32_p = reinterpret_cast<uint8_t*>(buf_sc_32.contents);
        for (uint64_t i = 0u; i < sc_g32_bytes; ++i) {
            // Keep adjacent E8M0 delta <= 4 so P4 emax_rel stays strictly within [1..20]
            sc32_p[i] = static_cast<uint8_t>(124u + (next_u32() % 5u));
        }
        // Exact 20x256 Method D E4M3 -> INT8 LUT (sh = 148 - 127 - 8 - emax_rel = 13 - emax_rel)
        int8_t* lut_p = reinterpret_cast<int8_t*>(buf_p4_lut.contents);
        for (int em = 1; em <= 20; ++em) {
            const float scale = std::ldexp(1.0f, 13 - em);
            for (int b = 0; b < 256; ++b) {
                const float v = decode_e4m3_byte(static_cast<uint8_t>(b));
                const float q = std::clamp(std::rint(v * scale), -127.0f, 127.0f);
                lut_p[(em - 1) * 256 + b] = static_cast<int8_t>(q);
            }
        }
        std::memset(buf_y.contents, 0, static_cast<size_t>(y_bytes));

        // MTL4 command queue & single-pass residency set (zero Metal 3 barriers)
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
        rdesc.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&err];
        if (!q4 || !rset) return -8;
        [rset addAllocation:buf_w];
        [rset addAllocation:buf_x_bf];
        [rset addAllocation:buf_x_i8];
        [rset addAllocation:buf_b_i8];
        [rset addAllocation:buf_sc_64];
        [rset addAllocation:buf_sc_64_h];
        [rset addAllocation:buf_sc_32];
        [rset addAllocation:buf_p4_lut];
        [rset addAllocation:buf_tok];
        [rset addAllocation:buf_y];
        [rset addAllocation:buf_params];
        [rset commit];
        [q4 addResidencySet:rset];

        MTL4ArgumentTableDescriptor* atdesc = [MTL4ArgumentTableDescriptor new];
        atdesc.maxBufferBindCount = 8;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atdesc error:&err];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (!at || !alloc || !cb || !ev) return -9;
        uint64_t ev_val = 0ull;

        const double total_flops = 2.0 * double(M) * double(N) * double(K);
        auto time_kernel = [&](size_t pso_idx, MTLSize grid, MTLSize tg, uint32_t stage_a_mode) -> double {
            std::vector<double> samples;
            samples.reserve(reps);
            for (uint32_t rep = 0u; rep < reps; ++rep) {
                H1BenchParamsHost hp{M, N, K, 120u, num_experts, rep % num_experts, 0u, 0u};
                std::memcpy(buf_params.contents, &hp, sizeof(hp));
                [alloc reset];
                [cb beginCommandBufferWithAllocator:alloc];
                id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psos[pso_idx]];
                if (stage_a_mode == 1u) {
                    [at setAddress:buf_x_bf.gpuAddress atIndex:0];
                    [at setAddress:buf_x_i8.gpuAddress atIndex:1];
                    [at setAddress:(pso_idx == 9u ? buf_sc_64_h.gpuAddress : buf_sc_64.gpuAddress) atIndex:2];
                    [at setAddress:buf_params.gpuAddress atIndex:3];
                } else if (stage_a_mode == 2u) {
                    [at setAddress:buf_x_bf.gpuAddress atIndex:0];
                    [at setAddress:buf_x_i8.gpuAddress atIndex:1];
                    [at setAddress:buf_sc_32.gpuAddress atIndex:2];
                    [at setAddress:buf_params.gpuAddress atIndex:3];
                } else if (pso_idx == 0u) {
                    [at setAddress:buf_x_i8.gpuAddress atIndex:0];
                    [at setAddress:buf_b_i8.gpuAddress atIndex:1];
                    [at setAddress:buf_y.gpuAddress atIndex:2];
                    [at setAddress:buf_params.gpuAddress atIndex:3];
                } else if (pso_idx == 1u) {
                    [at setAddress:buf_x_bf.gpuAddress atIndex:0];
                    [at setAddress:buf_w.gpuAddress atIndex:1];
                    [at setAddress:buf_y.gpuAddress atIndex:2];
                    [at setAddress:buf_params.gpuAddress atIndex:3];
                } else if (pso_idx == 11u || pso_idx == 13u) {
                    [at setAddress:buf_w.gpuAddress atIndex:0];
                    [at setAddress:buf_sc_32.gpuAddress atIndex:1];
                    [at setAddress:buf_y.gpuAddress atIndex:2];
                } else if (pso_idx == 12u) {
                    [at setAddress:buf_w.gpuAddress atIndex:0];
                    [at setAddress:buf_sc_32.gpuAddress atIndex:1];
                    [at setAddress:buf_p4_lut.gpuAddress atIndex:2];
                    [at setAddress:buf_y.gpuAddress atIndex:3];
                } else {
                    const uint64_t sc_addr = (pso_idx == 2u) ? buf_sc_32.gpuAddress
                                           : (pso_idx == 6u) ? buf_sc_64_h.gpuAddress
                                                             : buf_sc_64.gpuAddress;
                    [at setAddress:buf_x_i8.gpuAddress atIndex:0];
                    [at setAddress:sc_addr atIndex:1];
                    [at setAddress:buf_tok.gpuAddress atIndex:2];
                    [at setAddress:buf_w.gpuAddress atIndex:3];
                    [at setAddress:buf_y.gpuAddress atIndex:4];
                    [at setAddress:buf_params.gpuAddress atIndex:5];
                }
                [enc setArgumentTable:at];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
                [cb endCommandBuffer];
                const double t0 = CFAbsoluteTimeGetCurrent();
                [q4 commit:&cb count:1];
                ev_val += 1ull;
                [q4 signalEvent:ev value:ev_val];
                (void)[ev waitUntilSignaledValue:ev_val timeoutMS:60000ull];
                const double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
                samples.push_back(ms);
            }
            const double p50 = percentile_sorted(samples, 0.50);
            const double p10 = percentile_sorted(samples, 0.10);
            const double p90 = percentile_sorted(samples, 0.90);
            std::printf("[W0-UP3-H1] %-38s p10=%.3f p50=%.3f p90=%.3f ms (%.2f TF/s)\n",
                kNames[pso_idx], p10, p50, p90,
                (p50 > 0.0) ? (total_flops / (p50 * 1.0e9)) : 0.0);
            return p50;
        };

        // Dispatch ALL V9 Stage A kernels (zero un-dispatched dead kernels!)
        (void)time_kernel(8u,  MTLSizeMake((M * (K >> 6u) + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1), 1u);
        (void)time_kernel(9u,  MTLSizeMake((M * (K >> 6u) + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1), 1u);
        (void)time_kernel(10u, MTLSizeMake((M * (K >> 5u) + 7u) / 8u, 1, 1), MTLSizeMake(256, 1, 1), 2u);

        // V0 parity check: exact CPU int32_t matmul readback (0 acc_i32 diffs!)
        (void)time_kernel(0u, MTLSizeMake(N / 64u, M / 64u, 1), MTLSizeMake(256, 1, 1), 0u);
        {
            const int32_t* y_i32 = reinterpret_cast<const int32_t*>(buf_y.contents);
            const uint32_t check_rows[] = {0u, 1u, 7u, 31u, 63u, 64u, M - 1u};
            const uint32_t check_cols[] = {0u, 1u, 7u, 31u, 63u, 64u, 127u, N - 1u};
            uint64_t diffs = 0ull;
            for (uint32_t r : check_rows) {
                for (uint32_t c : check_cols) {
                    int32_t ref = 0;
                    const int8_t* ar = xi8_p + uint64_t(r) * K;
                    const int8_t* br = bi8_p + uint64_t(c) * K;
                    for (uint32_t k = 0u; k < K; ++k) {
                        ref += int32_t(ar[k]) * int32_t(br[k]);
                    }
                    const int32_t got = y_i32[uint64_t(r) * N + c];
                    if (got != ref) ++diffs;
                }
            }
            std::printf("[W0-UP3-H1-PARITY] V0 int32_t acc_i32 diffs=%llu\n",
                static_cast<unsigned long long>(diffs));
            if (diffs != 0ull) {
                if (err_buf && err_buf_len > 0u) {
                    std::snprintf(err_buf, err_buf_len,
                        "V0 acc_i32 CPU parity failed: %llu diffs",
                        static_cast<unsigned long long>(diffs));
                }
                [q4 removeResidencySet:rset];
                return -10;
            }
        }

        // V2 / V5 / V6a / V6b / V6c / V6d / V7 sweep
        const double v2_ms  = time_kernel(1u, MTLSizeMake(N / 64u, M / 64u, 1), MTLSizeMake(128, 1, 1), 0u);
        (void)time_kernel(2u, MTLSizeMake(N / 64u, M / 64u, 1), MTLSizeMake(128, 1, 1), 0u);
        const double v6a_ms = time_kernel(3u, MTLSizeMake(N / 64u, M / 64u, 1), MTLSizeMake(256, 1, 1), 0u);
        const double v6b_ms = time_kernel(4u, MTLSizeMake(N / 64u, M / 64u, 1), MTLSizeMake(256, 1, 1), 0u);
        const double v6c_ms = time_kernel(5u, MTLSizeMake(N / 64u, M / 128u, 1), MTLSizeMake(256, 1, 1), 0u);
        (void)time_kernel(6u, MTLSizeMake(N / 64u, M / 64u, 1), MTLSizeMake(256, 1, 1), 0u);
        (void)time_kernel(7u, MTLSizeMake(N / 64u, M / 64u, 1), MTLSizeMake(256, 1, 1), 0u);

        // P4 OTF E4M3 -> INT8 1D g64 trio vs unrolled BF16 baseline (zero ps[8] alloca!) + LUT vs hwrint parity
        const double p4_bf16_ms = time_kernel(11u, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1), 0u);
        (void)time_kernel(12u, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1), 0u);
        std::vector<int32_t> p4_lut_out(128, 0);
        std::memcpy(p4_lut_out.data(), buf_y.contents, 128u * sizeof(int32_t));
        const double p4_hwr_ms  = time_kernel(13u, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1), 0u);
        uint32_t p4_diffs = 0u;
        const int32_t* p4_hwr_out = reinterpret_cast<const int32_t*>(buf_y.contents);
        for (uint32_t i = 0u; i < 128u; ++i) {
            if (p4_lut_out[i] != p4_hwr_out[i]) ++p4_diffs;
        }
        std::printf("[W0-UP3-H1-PARITY] P4 OTF LUT vs hwrint diffs=%u/128\n", p4_diffs);
        if (p4_diffs != 0u) {
            if (err_buf && err_buf_len > 0u) {
                std::snprintf(err_buf, err_buf_len,
                    "P4 OTF LUT vs hwrint parity failed: %u/128 diffs", p4_diffs);
            }
            [q4 removeResidencySet:rset];
            return -11;
        }

        const double v2_tf  = (v2_ms  > 0.0) ? (total_flops / (v2_ms  * 1.0e9)) : 0.0;
        const double v6a_tf = (v6a_ms > 0.0) ? (total_flops / (v6a_ms * 1.0e9)) : 0.0;
        const double v6b_tf = (v6b_ms > 0.0) ? (total_flops / (v6b_ms * 1.0e9)) : 0.0;
        const double v6c_tf = (v6c_ms > 0.0) ? (total_flops / (v6c_ms * 1.0e9)) : 0.0;
        const double p4_ratio = (p4_hwr_ms > 0.0 && p4_bf16_ms > 0.0) ? (p4_bf16_ms / p4_hwr_ms) : 0.0;

        if (out_v2_bf16_tflops)      *out_v2_bf16_tflops      = v2_tf;
        if (out_v6a_g64bf16_tflops)  *out_v6a_g64bf16_tflops  = v6a_tf;
        if (out_v6b_bk32_tga_tflops) *out_v6b_bk32_tga_tflops = v6b_tf;
        if (out_v6c_mreuse2_tflops)  *out_v6c_mreuse2_tflops  = v6c_tf;
        if (out_p4_speedup_vs_bf16)  *out_p4_speedup_vs_bf16  = p4_ratio;

        [q4 removeResidencySet:rset];
        return 0;
    }
}
