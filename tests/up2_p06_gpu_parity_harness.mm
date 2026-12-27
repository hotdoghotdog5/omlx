// SPDX-License-Identifier: MIT
// UP2-P6 + UP2-TB3 standalone Metal 4.1 GPU numerical parity harness (FIXABLE-5).
// Compiled & executed STRICTLY via the global FIFO queue (NEVER directly by workers!).
// Uses MTLResidencySet + MTL4Compiler (MTLMathModeSafe) + dispatch_semaphore_t feedback sync.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "v41_metal41_abi.h"
#include "decode_attn_dispatch.h"

namespace {

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    return uint16_t(b >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t b = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline float fp4_val(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

inline float e4m3fn_to_f32(uint8_t b) {
    uint32_t mag = b & 0x7Fu;
    uint32_t sgn = uint32_t(b & 0x80u) << 24;
    if (mag == 0x7Fu) {
        uint32_t bits = sgn | 0x7FC00000u;
        float out; std::memcpy(&out, &bits, 4); return out;
    }
    if (mag >= 8u) {
        uint32_t bits = sgn | ((mag << 20) + 0x3C000000u);
        float out; std::memcpy(&out, &bits, 4); return out;
    }
    float v = float(mag) * 0.001953125f;
    return (b & 0x80u) ? -v : v;
}

inline float ue8m0_to_f32(uint8_t sc) {
    if (sc == 0xFFu) return NAN;
    uint32_t bits = (sc == 0u) ? 0x00400000u : (uint32_t(sc) << 23);
    float out; std::memcpy(&out, &bits, 4); return out;
}

inline uint8_t f32_to_e4m3_simple(float v) {
    // Small exact encoder for test fixtures: covers 0, ±0.5, ±1, ±2, ±4, ..., ±448
    uint8_t sgn = std::signbit(v) ? 0x80u : 0u;
    float av = std::fabs(v);
    if (av == 0.0f) return sgn;
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint8_t m = 0u; m < 127u; ++m) {
        float c = e4m3fn_to_f32(m);
        float e = std::fabs(c - av);
        if (e < best_err) { best_err = e; best = m; }
    }
    return uint8_t(sgn | best);
}

inline float round_e4m3_act_quant(float a, float sc_f) {
    if (std::isnan(a)) return NAN;
    uint32_t sb; std::memcpy(&sb, &sc_f, 4);
    int sc_e = int((sb >> 23) & 255u) - 127;
    if (sc_e < -126) sc_e = -126;
    if (sc_e > 127) sc_e = 127;
    float sv = (sc_e == 127) ? ((a * 0x1p-64f) * 0x1p-63f) : (a * ue8m0_to_f32(uint8_t(127 - sc_e)));
    if (sv < -448.0f) sv = -448.0f;
    if (sv > 448.0f) sv = 448.0f;
    float b = std::min(std::fabs(sv), 448.0f);
    uint32_t bb; std::memcpy(&bb, &b, 4);
    int e = std::max(int((bb >> 23) & 255u) - 127 - 3, -9);
    float step = std::ldexp(1.0f, e);
    float inv_step = std::ldexp(1.0f, -e);
    float q = std::copysign(std::min(std::nearbyint(b * inv_step) * step, 448.0f), sv);
    return q * sc_f;
}

inline float act_scale_f32(float amax) {
    float scaled = std::max(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t pb; std::memcpy(&pb, &scaled, 4);
    int e = int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u);
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    uint32_t bits = uint32_t(e + 127) << 23;
    float out; std::memcpy(&out, &bits, 4); return out;
}

bool read_file(const std::string& p, std::string& out) {
    std::ifstream ifs(p);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

void strip_pragma_once(std::string& s) {
    size_t pos = 0;
    while ((pos = s.find("#pragma once", pos)) != std::string::npos) {
        s.replace(pos, 12u, "// pragma once");
        pos += 14u;
    }
}

void decode_win_row(const uint8_t* wp, float out[512]) {
    for (int d = 0; d < 512; ++d) {
        float sc = ue8m0_to_f32(wp[512 + (d >> 5)]);
        out[d] = bf16_to_f32(f32_to_bf16_rn(e4m3fn_to_f32(wp[d]) * sc));
    }
}

void decode_pool_row_e4m3(const uint8_t* pp, float out[512]) {
    for (int d = 0; d < 512; ++d) {
        uint8_t byte = pp[d >> 1];
        uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
        float sc = e4m3fn_to_f32(pp[256 + (d >> 4)]);
        out[d] = bf16_to_f32(f32_to_bf16_rn(fp4_val(nib) * sc));
    }
}

void cpu_attn_ref(
    const float* q_row,
    const std::vector<const float*>& keys,
    float sink,
    int abs_pos,
    const V41InlineRopeParams& rp,
    bool use_10k,
    bool do_epi,
    float out[512])
{
    constexpr float kScale = 0.04419417382415922f;
    float mx = sink;
    std::vector<float> scores(keys.size(), 0.0f);
    for (size_t k = 0; k < keys.size(); ++k) {
        float dp = 0.0f;
        for (int d = 0; d < 512; ++d) dp += q_row[d] * keys[k][d];
        scores[k] = dp * kScale;
        if (scores[k] > mx) mx = scores[k];
    }
    float den = std::exp(sink - mx);
    for (int d = 0; d < 512; ++d) out[d] = 0.0f;
    for (size_t k = 0; k < keys.size(); ++k) {
        float w = std::exp(scores[k] - mx);
        den += w;
        for (int d = 0; d < 512; ++d) out[d] += w * keys[k][d];
    }
    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
    for (int d = 0; d < 512; ++d) {
        out[d] = bf16_to_f32(f32_to_bf16_rn(out[d] * inv));
    }
    if (do_epi) {
        const float* inv_f = use_10k ? rp.inv_freq_10k : rp.inv_freq_comp;
        for (int p = 0; p < 32; ++p) {
            float ang = float(abs_pos) * inv_f[p];
            float cs = std::cos(ang), sn = -std::sin(ang);
            int d0 = 448 + p * 2;
            float x0 = out[d0], x1 = out[d0 + 1];
            out[d0]     = x0 * cs - x1 * sn;
            out[d0 + 1] = x0 * sn + x1 * cs;
        }
        for (int g = 0; g < 16; ++g) {
            float amax = 1e-4f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(out[g * 32 + i]));
            float sc = act_scale_f32(amax);
            for (int i = 0; i < 32; ++i) {
                out[g * 32 + i] = bf16_to_f32(f32_to_bf16_rn(round_e4m3_act_quant(out[g * 32 + i], sc)));
            }
        }
    }
}

struct GpuCtx {
    id<MTLDevice> dev = nil;
    id<MTL4CommandQueue> q4 = nil;
    id<MTL4Compiler> comp = nil;
    id<MTL4CommandBuffer> cb = nil;
    id<MTL4CommandAllocator> alloc = nil;
    id<MTL4ArgumentTable> at = nil;
    id<MTLResidencySet> rset = nil;
    id<MTLLibrary> lib_p1 = nil;
    id<MTLLibrary> lib_p2 = nil;
    id<MTLLibrary> lib_p2_tb3 = nil;

    id<MTLBuffer> mk_buf(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 256u)
                                           options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (b != nil) {
            [rset addAllocation:b];
            [rset commit];
            [rset requestResidency];
        }
        return b;
    }

    id<MTLComputePipelineState> mk_pso(id<MTLLibrary> lib, NSString* name, uint32_t tpg) {
        MTL4LibraryFunctionDescriptor* f = [MTL4LibraryFunctionDescriptor new];
        f.library = lib;
        f.name = name;
        MTL4ComputePipelineDescriptor* p = [MTL4ComputePipelineDescriptor new];
        p.computeFunctionDescriptor = f;
        p.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        if (tpg > 0u) p.requiredThreadsPerThreadgroup = MTLSizeMake(tpg, 1, 1);
        NSError* e = nil;
        id<MTLComputePipelineState> pso = [comp newComputePipelineStateWithDescriptor:p compilerTaskOptions:nil error:&e];
        if (!pso) {
            std::fprintf(stderr, "PSO %s failed: %s\n", name.UTF8String, e ? e.localizedDescription.UTF8String : "nil");
        }
        return pso;
    }

    bool submit_and_wait() {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block bool ok = true;
        MTL4CommitOptions* opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error != nil) {
                std::fprintf(stderr, "MTL4CommitFeedback error: %s\n", fb.error.localizedDescription.UTF8String);
                ok = false;
            }
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = {cb};
        [q4 commit:cbs count:1 options:opts];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        return ok;
    }
};

float max_abs_diff(const uint16_t* got_bf, const float* ref, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float g = bf16_to_f32(got_bf[i]);
        float r = ref[i];
        if (std::isnan(g) || std::isnan(r)) return 1e30f;
        mx = std::max(mx, std::fabs(g - r));
    }
    return mx;
}

void fill_win_row(uint8_t* wp, uint32_t seed) {
    for (int d = 0; d < 512; ++d) {
        float v = ((int((seed * 37u + d * 13u) % 17u) - 8) * 0.125f);
        wp[d] = f32_to_e4m3_simple(v);
    }
    for (int g = 0; g < 16; ++g) wp[512 + g] = 127u; // UE8M0 = 1.0f
}

void fill_pool_row_e4m3(uint8_t* pp, uint32_t seed, uint8_t sc_byte) {
    for (int i = 0; i < 256; ++i) {
        uint8_t lo = uint8_t((seed * 7u + i * 3u) % 15u);
        uint8_t hi = uint8_t((seed * 11u + i * 5u + 2u) % 15u);
        if (lo == 8u) lo = 1u;
        if (hi == 8u) hi = 2u;
        pp[i] = uint8_t(lo | (hi << 4));
    }
    for (int g = 0; g < 32; ++g) {
        pp[256 + g] = sc_byte; // E4M3FN! (e.g. 0x38 = 1.0, 0x30 = 0.5, 0x40 = 2.0, 0x01 = 2^-9, 0x7E = 448.0)
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <native_root_dir>\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        const std::string root = argv[1];
        std::string abi_s, ocp_s, da_s, p1_s, p2_s;
        if (!read_file(root + "/include/v41_metal41_abi.h", abi_s) ||
            !read_file(root + "/include/v41_ocp_mx_common.h", ocp_s) ||
            !read_file(root + "/statepool/decode_attn_dispatch.h", da_s) ||
            !read_file(root + "/shaders/p1_barriers_common.metal", p1_s) ||
            !read_file(root + "/shaders/p2_decode_attn_bk64.metal", p2_s)) {
            std::fprintf(stderr, "Failed to read shader/header files under %s\n", root.c_str());
            return 2;
        }
        strip_pragma_once(abi_s);
        strip_pragma_once(ocp_s);
        strip_pragma_once(da_s);

        GpuCtx ctx{};
        ctx.dev = MTLCreateSystemDefaultDevice();
        if (!ctx.dev) { std::fprintf(stderr, "No Metal device\n"); return 2; }
        ctx.q4 = [ctx.dev newMTL4CommandQueue];
        NSError* err = nil;
        ctx.comp = [ctx.dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        ctx.cb = [ctx.dev newCommandBuffer];
        ctx.alloc = [ctx.dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 12;
        ctx.at = [ctx.dev newArgumentTableWithDescriptor:atd error:&err];
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 64;
        ctx.rset = [ctx.dev newResidencySetWithDescriptor:rsd error:&err];
        [ctx.q4 addResidencySet:ctx.rset];

        auto compile_lib = [&](const std::string& src) -> id<MTLLibrary> {
            MTLCompileOptions* o = [MTLCompileOptions new];
            o.languageVersion = MTLLanguageVersion4_1;
            o.mathMode = MTLMathModeSafe;
            MTL4LibraryDescriptor* ld = [MTL4LibraryDescriptor new];
            ld.source = [NSString stringWithUTF8String:src.c_str()];
            ld.options = o;
            NSError* ce = nil;
            id<MTLLibrary> lib = [ctx.comp newLibraryWithDescriptor:ld error:&ce];
            if (!lib) std::fprintf(stderr, "Compile failed: %s\n", ce ? ce.localizedDescription.UTF8String : "nil");
            return lib;
        };

        std::string p1_full = "#define V41_ABI_PREINCLUDED 1\n#define V41_OCP_MX_COMMON_PRELOADED 1\n" + abi_s + "\n" + ocp_s + "\n" + p1_s;
        std::string p2_base = "#define V41_ABI_PREINCLUDED 1\n#define V41_OCP_MX_COMMON_PRELOADED 1\n#define V41_P2_ARGS_PREINCLUDED 1\n" + abi_s + "\n" + ocp_s + "\n" + da_s + "\n" + p2_s;
        ctx.lib_p1     = compile_lib(p1_full);
        ctx.lib_p2     = compile_lib("#define V41_P2_OPT_IN_FAST_EXP2 0\n" + p2_base);
        ctx.lib_p2_tb3 = compile_lib("#define V41_P2_OPT_IN_FAST_EXP2 1\n" + p2_base);
        if (!ctx.lib_p1 || !ctx.lib_p2 || !ctx.lib_p2_tb3) return 3;

        auto pso_short   = ctx.mk_pso(ctx.lib_p2, @"v41_p2_b1_short_t2_scalar", 128u);
        auto pso_htg4    = ctx.mk_pso(ctx.lib_p2, @"v41_p2_b1_htg4_sk_fused", 128u);
        auto pso_htg4_t3 = ctx.mk_pso(ctx.lib_p2_tb3, @"v41_p2_b1_htg4_sk_fused", 128u);
        auto pso_varb    = ctx.mk_pso(ctx.lib_p2, @"v41_p2_nax_variant_b", 128u);
        auto pso_merge   = ctx.mk_pso(ctx.lib_p2, @"v41_p2_splitk_merge_fast", 32u);
        auto pso_m1d     = ctx.mk_pso(ctx.lib_p2, @"v41_p2_mode1_64h_option_d_bk64", 512u);
        auto pso_m1c     = ctx.mk_pso(ctx.lib_p2, @"v41_p2_mode1_64h_option_c_bk16_d256", 512u);
        auto pso_unpack  = ctx.mk_pso(ctx.lib_p2, @"rt2_fused_paged_dedup_unpack_bf16", 128u);
        auto pso_bqr2    = ctx.mk_pso(ctx.lib_p2, @"v41_p2_mode1_bqr2_pair_union", 32u);
        auto pso_gather  = ctx.mk_pso(ctx.lib_p1, @"v41_p1_prefill_gather_kv_batched", 128u);
        if (!pso_short || !pso_htg4 || !pso_htg4_t3 || !pso_varb || !pso_merge ||
            !pso_m1d || !pso_m1c || !pso_unpack || !pso_bqr2 || !pso_gather) return 4;

        // Shared fixtures: 32 batch slots, 128 win rows/slot, 4 pages (512 pooled rows) E4M3FN
        const uint32_t max_b_test = 32u;
        const uint32_t n_pages = 64u;
        id<MTLBuffer> bQ       = ctx.mk_buf(max_b_test * 64u * 512u * 2u);
        id<MTLBuffer> bOut     = ctx.mk_buf(max_b_test * 64u * 512u * 2u);
        id<MTLBuffer> bWin     = ctx.mk_buf(uint64_t(kNumLayers) * kMaxBatch * kWinSize * kWinRowBytes);
        id<MTLBuffer> bKvSlab  = ctx.mk_buf(uint64_t(n_pages) * kPageRows * kCompRowBytes);
        id<MTLBuffer> bPT      = ctx.mk_buf(uint64_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * 4u);
        id<MTLBuffer> bTopk    = ctx.mk_buf(max_b_test * kIdxTopK * 4u);
        id<MTLBuffer> bSlotPos = ctx.mk_buf(kMaxBatch * 4u);
        id<MTLBuffer> bSlots   = ctx.mk_buf(max_b_test * 2u);
        id<MTLBuffer> bSink    = ctx.mk_buf(64u * 4u);
        id<MTLBuffer> bRope    = ctx.mk_buf(sizeof(V41InlineRopeParams));
        id<MTLBuffer> bPartO   = ctx.mk_buf(128u * 64u * 512u * 4u);
        id<MTLBuffer> bPartM   = ctx.mk_buf(128u * 64u * 4u + 8192u);
        id<MTLBuffer> bPartL   = ctx.mk_buf(128u * 64u * 4u);
        id<MTLBuffer> bArgs    = ctx.mk_buf(4096u);
        id<MTLBuffer> bWinNew  = ctx.mk_buf(64u * kWinRowBytes);
        id<MTLBuffer> bStageC  = ctx.mk_buf(16u * kCompRowBytes);
        id<MTLBuffer> bOutW    = ctx.mk_buf(64u * 256u * 512u * 2u);
        id<MTLBuffer> bOutP    = ctx.mk_buf(64u * 512u * 2u);
        id<MTLBuffer> bOutT    = ctx.mk_buf(64u * 512u * 4u);
        id<MTLBuffer> bSeqOff  = ctx.mk_buf((max_b_test + 1u) * 4u);
        id<MTLBuffer> bSeqLen  = ctx.mk_buf(max_b_test * 4u);

        auto* q_bf = static_cast<uint16_t*>(bQ.contents);
        auto* sinks = static_cast<float*>(bSink.contents);
        auto* rope = static_cast<V41InlineRopeParams*>(bRope.contents);
        std::memset(rope, 0, sizeof(V41InlineRopeParams));
        for (int p = 0; p < 32; ++p) {
            rope->inv_freq_10k[p]  = std::pow(10000.0f, -float(p) / 32.0f);
            rope->inv_freq_comp[p] = std::pow(160000.0f, -float(p) / 32.0f);
        }
        for (int h = 0; h < 64; ++h) sinks[h] = -0.25f + 0.01f * float(h);
        for (uint32_t b = 0; b < max_b_test; ++b) {
            static_cast<uint16_t*>(bSlots.contents)[b] = uint16_t(b);
            for (int h = 0; h < 64; ++h) {
                for (int d = 0; d < 512; ++d) {
                    // Distinct variation across D[0..255] AND D[256..511] to catch FIXABLE-2!
                    float v = (d < 256 ? 0.1f : -0.15f) + 0.01f * float((b + h + d) % 13);
                    q_bf[(b * 64 + h) * 512 + d] = f32_to_bf16_rn(v);
                }
            }
        }
        auto* win_p = static_cast<uint8_t*>(bWin.contents);
        auto* kv_p  = static_cast<uint8_t*>(bKvSlab.contents);
        auto* pt_p  = static_cast<int32_t*>(bPT.contents);
        for (size_t i = 0; i < uint64_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq; ++i) pt_p[i] = -1;
        for (uint32_t b = 0; b < max_b_test; ++b) {
            for (uint32_t r = 0; r < kWinSize; ++r) {
                fill_win_row(win_p + ((uint64_t(2u) * kMaxBatch + b) * kWinSize + r) * kWinRowBytes, b * 1000u + r + 1u);
            }
            pt_p[(uint64_t(0u) * kMaxBatch + b) * kMaxPagesPerSeq + 0u] = int32_t(b);
            for (uint32_t r = 0; r < kPageRows; ++r) {
                // Exercise E4M3FN scales: 0x38 (1.0), 0x30 (0.5), 0x40 (2.0), 0x3C (1.5)
                static constexpr uint8_t kSc[4] = {0x38u, 0x30u, 0x40u, 0x3Cu};
                fill_pool_row_e4m3(kv_p + (uint64_t(b) * kPageRows + r) * kCompRowBytes, b * 500u + r + 17u, kSc[r & 3u]);
            }
        }

        auto run_decode_case = [&](const char* label, id<MTLComputePipelineState> pso, uint32_t B, int32_t pos,
                                   uint32_t SK, uint32_t hg_grid, bool fused_sk, bool do_epi, float tol) -> bool {
            const uint32_t pool_len = std::min<uint32_t>(uint32_t(pos + 1) / 2u, 64u);
            for (uint32_t b = 0; b < B; ++b) {
                static_cast<int32_t*>(bSlotPos.contents)[b] = pos;
                int32_t* tk = static_cast<int32_t*>(bTopk.contents) + b * kIdxTopK;
                for (uint32_t k = 0; k < kIdxTopK; ++k) tk[k] = (k < pool_len) ? int32_t(k % kPageRows) : -1;
            }
            std::memset(bPartM.contents, 0, bPartM.length);
            std::memset(bOut.contents, 0, bOut.length);
            V41DecodeAttnArgs da{};
            da.Q = bQ.gpuAddress; da.win_ring = bWin.gpuAddress; da.kv_slabs[0] = bKvSlab.gpuAddress;
            da.page_table = bPT.gpuAddress; da.topk_idx = bTopk.gpuAddress; da.slot_pos = bSlotPos.gpuAddress;
            da.active_slots = bSlots.gpuAddress; da.attn_sink = bSink.gpuAddress;
            da.rope_cos = bRope.gpuAddress; da.rope_sin = 0ULL;
            da.part_o = bPartO.gpuAddress; da.part_m = bPartM.gpuAddress; da.part_l = bPartL.gpuAddress;
            da.out_bf = bOut.gpuAddress;
            da.B = B; da.layer_idx = 2u; da.kv_src_idx = 0u; da.ratio = 2u; da.SK = SK;
            da.do_epilogue = do_epi ? 1u : 0u; da.n_kv_pages_cap = n_pages; da.rope_mode = kRopeModeInlineYarn;
            std::memcpy(bArgs.contents, &da, sizeof(da));

            [ctx.alloc reset];
            [ctx.cb beginCommandBufferWithAllocator:ctx.alloc];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];
            [ctx.at setAddress:bArgs.gpuAddress atIndex:0];
            [enc setArgumentTable:ctx.at];
            [enc setComputePipelineState:pso];
            [enc dispatchThreadgroups:MTLSizeMake(SK, B, hg_grid) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (!fused_sk && SK > 1u) {
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                [enc setComputePipelineState:pso_merge];
                [enc dispatchThreadgroups:MTLSizeMake(2, 64, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding];
            [ctx.cb endCommandBuffer];
            if (!ctx.submit_and_wait()) return false;

            // Verify head_done tail reset to 0 on fused kernels
            if (fused_sk) {
                const uint32_t* hd = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(bPartM.contents) + 32768u);
                for (uint32_t i = 0; i < 64u * 32u; ++i) {
                    if (hd[i] != 0u) { std::fprintf(stderr, "%s: head_done[%u]=%u != 0\n", label, i, hd[i]); return false; }
                }
            }

            float worst = 0.0f;
            const uint32_t win_len = std::min<uint32_t>(uint32_t(pos + 1), kWinSize);
            const uint32_t win_start = uint32_t(pos + 1) - win_len;
            for (uint32_t b = 0; b < std::min<uint32_t>(B, 2u); ++b) {
                std::vector<std::vector<float>> key_bufs(win_len + pool_len, std::vector<float>(512));
                std::vector<const float*> key_ptrs;
                for (uint32_t w = 0; w < win_len; ++w) {
                    uint32_t ws = (win_start + w) & (kWinSize - 1u);
                    decode_win_row(win_p + ((uint64_t(2u) * kMaxBatch + b) * kWinSize + ws) * kWinRowBytes, key_bufs[w].data());
                    key_ptrs.push_back(key_bufs[w].data());
                }
                for (uint32_t p = 0; p < pool_len; ++p) {
                    decode_pool_row_e4m3(kv_p + (uint64_t(b) * kPageRows + (p % kPageRows)) * kCompRowBytes, key_bufs[win_len + p].data());
                    key_ptrs.push_back(key_bufs[win_len + p].data());
                }
                for (int h = 0; h < 64; h += 16) {
                    float qf[512], ref[512];
                    for (int d = 0; d < 512; ++d) qf[d] = bf16_to_f32(q_bf[(b * 64 + h) * 512 + d]);
                    cpu_attn_ref(qf, key_ptrs, sinks[h], pos, *rope, false, do_epi, ref);
                    const uint16_t* got = static_cast<const uint16_t*>(bOut.contents) + (b * 64 + h) * 512;
                    worst = std::max(worst, max_abs_diff(got, ref, 512));
                }
            }
            std::printf("[PARITY] %-34s max_abs=%.6f (tol=%.4f) %s\n", label, worst, tol, (worst <= tol) ? "PASS" : "FAIL");
            return worst <= tol;
        };

        bool ok = true;
        ok &= run_decode_case("b1_short_pos63_sk1_raw",  pso_short, 1, 63,  1, 64, true, false, 0.03f);
        ok &= run_decode_case("b1_short_pos127_sk2_epi", pso_short, 1, 127, 2, 64, true, true,  0.04f);
        ok &= run_decode_case("b1_htg4_pos600_sk5_raw",  pso_htg4,  1, 600, 5, 16, true, false, 0.03f);
        ok &= run_decode_case("b1_htg4_pos600_sk8_raw",  pso_htg4,  1, 600, 8, 16, true, false, 0.03f);
        ok &= run_decode_case("b1_htg4_pos600_sk10_epi", pso_htg4,  1, 600, 10,16, true, true,  0.04f);
        ok &= run_decode_case("b1_htg4_tb3_fast_exp2",   pso_htg4_t3, 1, 600, 5, 16, true, false, 0.04f);
        ok &= run_decode_case("varb_b8_sk5_raw",         pso_varb,  8, 255, 5, 4,  false, false, 0.03f);
        ok &= run_decode_case("varb_b16_sk2_raw",        pso_varb, 16, 255, 2, 4,  false, false, 0.03f);
        ok &= run_decode_case("varb_b32_sk1_raw",        pso_varb, 32, 255, 1, 4,  false, false, 0.03f);
        ok &= run_decode_case("varb_b32_sk1_epi",        pso_varb, 32, 255, 1, 4,  false, true,  0.04f);

        // MODE1 Option D & Option C parity (do_epilogue=0 and do_epilogue=1 w/ conjugate inv-RoPE!)
        auto run_mode1_case = [&](const char* label, id<MTLComputePipelineState> pso, bool do_epi, float tol) -> bool {
            const uint32_t B = 2u, R = 2u, M = B * R;
            const int32_t pos = 127;
            for (uint32_t b = 0; b < B; ++b) {
                static_cast<int32_t*>(bSlotPos.contents)[b] = pos;
                static_cast<uint32_t*>(bSeqOff.contents)[b] = b * R;
                static_cast<uint32_t*>(bSeqLen.contents)[b] = R;
            }
            static_cast<uint32_t*>(bSeqOff.contents)[B] = M;
            for (uint32_t r = 0; r < M; ++r) {
                fill_win_row(static_cast<uint8_t*>(bWinNew.contents) + r * kWinRowBytes, 900u + r);
                int32_t* tk = static_cast<int32_t*>(bTopk.contents) + r * kIdxTopK;
                for (uint32_t k = 0; k < kIdxTopK; ++k) tk[k] = (k < 32u) ? int32_t(k) : -1;
            }
            std::memset(bOut.contents, 0, bOut.length);
            V41Mode1AttnArgs m1{};
            m1.Q = bQ.gpuAddress; m1.win_ring = bWin.gpuAddress; m1.win_new = bWinNew.gpuAddress;
            m1.kv_slabs[0] = bKvSlab.gpuAddress; m1.page_table = bPT.gpuAddress;
            m1.topk_idx = bTopk.gpuAddress; m1.slot_pos = bSlotPos.gpuAddress;
            m1.active_slots = bSlots.gpuAddress; m1.seq_offsets = bSeqOff.gpuAddress;
            m1.seq_lens = bSeqLen.gpuAddress; m1.attn_sink = bSink.gpuAddress;
            m1.out_bf = bOut.gpuAddress; m1.B = B; m1.R_uniform = R; m1.total_q = M;
            m1.layer_idx = 2u; m1.num_layers = 40u; m1.kv_src_idx = 0u; m1.ratio = 2u;
            m1.n_pages_cap = n_pages; m1.scale = 1.0f / std::sqrt(512.0f);
            m1.inline_rope_ptr = bRope.gpuAddress; m1.do_epilogue = do_epi ? 1u : 0u; m1.use_10k_rope = 0u;
            std::memcpy(bArgs.contents, &m1, sizeof(m1));

            [ctx.alloc reset];
            [ctx.cb beginCommandBufferWithAllocator:ctx.alloc];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];
            [ctx.at setAddress:bArgs.gpuAddress atIndex:0];
            [enc setArgumentTable:ctx.at];
            [enc setComputePipelineState:pso];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            [enc endEncoding];
            [ctx.cb endCommandBuffer];
            if (!ctx.submit_and_wait()) return false;

            float worst = 0.0f;
            for (uint32_t q = 0; q < M; ++q) {
                uint32_t b = q / R, r_loc = q % R;
                uint32_t start_pos = uint32_t(pos + 1);
                uint32_t prior_rows = std::min<uint32_t>(start_pos, kWinSize);
                uint32_t prior_start = (prior_rows + r_loc >= kWinSize) ? (prior_rows + r_loc - (kWinSize - 1u)) : 0u;
                uint32_t win_n = (prior_rows - prior_start) + r_loc + 1u;
                std::vector<std::vector<float>> kb(win_n + 32u, std::vector<float>(512));
                std::vector<const float*> kp;
                size_t ki = 0u;
                for (uint32_t w = prior_start; w < prior_rows; ++w) {
                    uint32_t ring_idx = (start_pos - prior_rows + w) & (kWinSize - 1u);
                    decode_win_row(win_p + ((uint64_t(2u) * kMaxBatch + b) * kWinSize + ring_idx) * kWinRowBytes, kb[ki].data());
                    kp.push_back(kb[ki].data());
                    ++ki;
                }
                for (uint32_t rn = 0; rn <= r_loc; ++rn) {
                    decode_win_row(static_cast<uint8_t*>(bWinNew.contents) + (b * R + rn) * kWinRowBytes, kb[ki].data());
                    kp.push_back(kb[ki].data());
                    ++ki;
                }
                for (uint32_t p = 0; p < 32u; ++p) {
                    decode_pool_row_e4m3(kv_p + (uint64_t(b) * kPageRows + p) * kCompRowBytes, kb[ki].data());
                    kp.push_back(kb[ki].data());
                    ++ki;
                }
                for (int h = 0; h < 64; h += 16) {
                    float qf[512], ref[512];
                    for (int d = 0; d < 512; ++d) qf[d] = bf16_to_f32(q_bf[(q * 64 + h) * 512 + d]);
                    cpu_attn_ref(qf, kp, sinks[h], int(start_pos + r_loc), *rope, false, do_epi, ref);
                    const uint16_t* got = static_cast<const uint16_t*>(bOut.contents) + (q * 64 + h) * 512;
                    worst = std::max(worst, max_abs_diff(got, ref, 512));
                }
            }
            std::printf("[PARITY] %-34s max_abs=%.6f (tol=%.4f) %s\n", label, worst, tol, (worst <= tol) ? "PASS" : "FAIL");
            return worst <= tol;
        };

        ok &= run_mode1_case("mode1_opt_d_bk64_raw", pso_m1d, false, 0.03f);
        ok &= run_mode1_case("mode1_opt_d_bk64_epi", pso_m1d, true,  0.04f);
        ok &= run_mode1_case("mode1_opt_c_bk16_raw", pso_m1c, false, 0.03f);
        ok &= run_mode1_case("mode1_opt_c_bk16_epi", pso_m1c, true,  0.04f);

        // Odd start_pos=129, ratio=2 kVerifyUnpackIdentityRange -> comp_new_stage r_cand={0,2,4,6}
        {
            static_cast<int32_t*>(bSlotPos.contents)[0] = 128; // start_pos = 129
            for (uint32_t r = 0; r < 8u; ++r) {
                fill_pool_row_e4m3(static_cast<uint8_t*>(bStageC.contents) + r * kCompRowBytes, 700u + r, 0x38u);
            }
            V41VerifyFusedUnpackArgs fu{};
            fu.win_ring_ptr = bWin.gpuAddress; fu.win_new_ptr = bWinNew.gpuAddress;
            fu.kv_slabs[0] = bKvSlab.gpuAddress; fu.comp_new_stage_ptr = bStageC.gpuAddress;
            fu.page_table_ptr = bPT.gpuAddress; fu.out_win_bf_ptr = bOutW.gpuAddress;
            fu.out_pool_bf_ptr = bOutP.gpuAddress; fu.out_topk_ptr = bOutT.gpuAddress;
            fu.slot_pos_ptr = bSlotPos.gpuAddress; fu.active_slots_ptr = bSlots.gpuAddress;
            fu.B = 1u; fu.R_uniform = 8u; fu.max_u = 128u; fu.win_stride = 192u;
            fu.layer_idx = 2u; fu.kv_src_idx = 0u; fu.ratio = 2u; fu.n_pages_cap = n_pages;
            fu.flags = kVerifyUnpackPool | kVerifyUnpackIdentityRange; fu.num_layers = 40u;
            std::memcpy(bArgs.contents, &fu, sizeof(fu));

            [ctx.alloc reset];
            [ctx.cb beginCommandBufferWithAllocator:ctx.alloc];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];
            [ctx.at setAddress:bArgs.gpuAddress atIndex:0];
            [enc setArgumentTable:ctx.at];
            [enc setComputePipelineState:pso_unpack];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [ctx.cb endCommandBuffer];
            ok &= ctx.submit_and_wait();

            float worst = 0.0f;
            for (uint32_t ui = 64u; ui < 68u; ++ui) {
                uint32_t r_cand = (ui - 64u) * 2u;
                float ref[512];
                decode_pool_row_e4m3(static_cast<uint8_t*>(bStageC.contents) + r_cand * kCompRowBytes, ref);
                worst = std::max(worst, max_abs_diff(static_cast<const uint16_t*>(bOutP.contents) + ui * 512u, ref, 512));
            }
            std::printf("[PARITY] %-34s max_abs=%.6f %s\n", "identity_range_odd_sp129", worst, (worst == 0.0f) ? "PASS" : "FAIL");
            ok &= (worst == 0.0f);
        }

        // Batched P6 gather smoke (2 sequences uint4 copy)
        {
            id<MTLBuffer> bEntries = ctx.mk_buf(2u * sizeof(P6BatchedSeqEntry));
            auto* es = static_cast<P6BatchedSeqEntry*>(bEntries.contents);
            es[0] = P6BatchedSeqEntry{0, 0, 2, 10, 10, 12, 4, 4, 0, 0, 0, 0};
            es[1] = P6BatchedSeqEntry{1, 2, 2, 10, 10, 12, 4, 4, 12, 4, 0, 16};
            id<MTLBuffer> bOutWinB = ctx.mk_buf(24u * kWinRowBytes);
            id<MTLBuffer> bOutPoolB = ctx.mk_buf(8u * kCompRowBytes);
            struct {
                uint64_t win_ring_ptr, win_new_ptr, kv_slabs[16], page_table_ptr, topk_in_ptr;
                uint64_t out_win_base, out_pool_base, out_topk_ptr, seq_entries_ptr;
                uint32_t num_seqs, layer_idx, kv_src_idx, ratio, slab_shift, slab_mask, n_pages_cap, total_tgs;
            } ba{};
            ba.win_ring_ptr = bWin.gpuAddress; ba.win_new_ptr = bWinNew.gpuAddress;
            ba.kv_slabs[0] = bKvSlab.gpuAddress; ba.page_table_ptr = bPT.gpuAddress;
            ba.out_win_base = bOutWinB.gpuAddress; ba.out_pool_base = bOutPoolB.gpuAddress;
            ba.seq_entries_ptr = bEntries.gpuAddress;
            ba.num_seqs = 2u; ba.layer_idx = 2u; ba.kv_src_idx = 0u; ba.ratio = 2u;
            ba.n_pages_cap = n_pages; ba.total_tgs = 32u;
            std::memcpy(bArgs.contents, &ba, sizeof(ba));

            [ctx.alloc reset];
            [ctx.cb beginCommandBufferWithAllocator:ctx.alloc];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];
            [ctx.at setAddress:bArgs.gpuAddress atIndex:0];
            [enc setArgumentTable:ctx.at];
            [enc setComputePipelineState:pso_gather];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [ctx.cb endCommandBuffer];
            ok &= ctx.submit_and_wait();

            bool eq = (std::memcmp(bOutPoolB.contents, kv_p, 4u * kCompRowBytes) == 0) &&
                      (std::memcmp(static_cast<uint8_t*>(bOutPoolB.contents) + 4u * kCompRowBytes,
                                   kv_p + uint64_t(kPageRows) * kCompRowBytes, 4u * kCompRowBytes) == 0);
            std::printf("[PARITY] %-34s %s\n", "p6_gather_kv_batched_uint4", eq ? "PASS" : "FAIL");
            ok &= eq;
        }

        // BQ_R=2 pair_union (R=1 & odd R=3 same-branch vs cross-branch)
        {
            id<MTLBuffer> bAnc  = ctx.mk_buf(8u * 8u);
            id<MTLBuffer> bPIdx = ctx.mk_buf(4u * 1024u * 4u);
            id<MTLBuffer> bPCnt = ctx.mk_buf(4u * 4u);
            id<MTLBuffer> bPRow = ctx.mk_buf(4u * 8u);
            auto* anc = static_cast<uint64_t*>(bAnc.contents);
            anc[0] = 0b001ULL; anc[1] = 0b011ULL; anc[2] = 0b101ULL; // 0->1 same-branch, 2 orphan
            for (uint32_t r = 0u; r < 3u; ++r) {
                int32_t* tk = static_cast<int32_t*>(bTopk.contents) + r * kIdxTopK;
                for (uint32_t k = 0u; k < kIdxTopK; ++k) tk[k] = (k < 4u) ? int32_t(r + k) : -1;
            }
            V41Mode1BqR2PairUnionArgs pu{};
            pu.topk_raw_ptr = bTopk.gpuAddress; pu.tree_anc_mask_ptr = bAnc.gpuAddress;
            pu.pair_union_idx = bPIdx.gpuAddress; pu.pair_union_cnt = bPCnt.gpuAddress;
            pu.pair_rows = bPRow.gpuAddress; pu.B = 1u; pu.R_uniform = 3u; pu.max_pairs = 2u;
            std::memcpy(bArgs.contents, &pu, sizeof(pu));

            [ctx.alloc reset];
            [ctx.cb beginCommandBufferWithAllocator:ctx.alloc];
            id<MTL4ComputeCommandEncoder> enc = [ctx.cb computeCommandEncoder];
            [ctx.at setAddress:bArgs.gpuAddress atIndex:0];
            [enc setArgumentTable:ctx.at];
            [enc setComputePipelineState:pso_bqr2];
            [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [ctx.cb endCommandBuffer];
            ok &= ctx.submit_and_wait();

            auto* pc = static_cast<uint32_t*>(bPCnt.contents);
            auto* pr = static_cast<uint32_t*>(bPRow.contents);
            bool bq_ok = (pc[0] == 5u && pr[0] == 0u && pr[1] == 1u && pc[1] == 4u && pr[2] == 2u && pr[3] == 0xFFFFFFFFu);
            std::printf("[PARITY] %-34s %s\n", "bqr2_pair_union_odd_r3", bq_ok ? "PASS" : "FAIL");
            ok &= bq_ok;
        }

        return ok ? 0 : 1;
    }
}
