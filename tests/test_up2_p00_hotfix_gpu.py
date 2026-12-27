# SPDX-License-Identifier: MIT
"""GPU-only verification test for UP2-P0-HOTFIX (executes strictly via FIFO queue).

Run via:
  MTL_SHADER_VALIDATION=1 /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh up2-p00-hotfix -- \\
      /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python -m pytest -v -m gpu tests/test_up2_p00_hotfix_gpu.py

Verifies on live M5 Ultra Metal 4.1 silicon with MTL_SHADER_VALIDATION=1:
  1. p7_head_sz12_bm128_64_asym_8sg_dram with kP7FlagGuardM=1u<<0 across B in {130, 155, 160}
     (B_pad=192) into exact-sized B*N*4 buffers — ZERO OOB writes, exact parity vs CPU ref!
  2. p7_head_sz12_bm128_8sg_2iter_dram with kP7FlagGuardM=1u<<0 across B in {193, 224}
     (B_pad=256) into exact-sized B*N*4 buffers — ZERO OOB writes, exact parity vs CPU ref!
  3. p9_mk8_gather_embed BOS-0 #3 fix: negative/out-of-range tokens emit 0.0f (never BOS 0).
  4. v41_p1_logits_row_argmax_lse_fp32 BOS-0 #4 fix: all-NaN row emits -1 sentinel;
     normal row with argmax 0 emits 0.
  5. v41_f32_to_fp8_e4m3fn / v41_round_e4m3_act_quant_exp at ce==127 (FLT_MAX, -0.0f, ±NaN).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
INCLUDE_DIR = NATIVE_ROOT / "include"
SHADERS_DIR = NATIVE_ROOT / "shaders"

_OBJCPP_HARNESS = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "v41_metal41_abi.h"
#include "../dspark/dspark_pack.h"

struct alignas(16) P7HeadParamsHost {
    uint32_t B, B_pad, N, K, exp_base, n_blocks, _pad1, _pad2;
};
static_assert(sizeof(P7HeadParamsHost) == 32, "P7HeadParamsHost");

struct alignas(16) V41LogitsRowArgmaxLseArgsHost {
    uint64_t logits_ptr;
    uint64_t out_argmax_ptr;
    uint64_t out_lse_ptr;
    uint32_t M;
    uint32_t V;
    float    inv_temp;
    uint32_t _pad;
};
static_assert(sizeof(V41LogitsRowArgmaxLseArgsHost) == 48, "V41LogitsRowArgmaxLseArgsHost");

static NSString* assemble_metal_source(NSString* path, NSString* inc_dir) {
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    if (!src) { std::fprintf(stderr, "read failed %s: %s\n", path.UTF8String, err.localizedDescription.UTF8String); std::exit(2); }
    NSString* native_dir = [inc_dir stringByDeletingLastPathComponent];
    NSString* abi = [NSString stringWithContentsOfFile:[inc_dir stringByAppendingPathComponent:@"v41_metal41_abi.h"] encoding:NSUTF8StringEncoding error:&err];
    NSString* ocp = [NSString stringWithContentsOfFile:[inc_dir stringByAppendingPathComponent:@"v41_ocp_mx_common.h"] encoding:NSUTF8StringEncoding error:&err];
    NSString* dsp = [NSString stringWithContentsOfFile:[native_dir stringByAppendingPathComponent:@"dspark/dspark_pack.h"] encoding:NSUTF8StringEncoding error:&err];
    if (!abi || !ocp || !dsp) {
        std::fprintf(stderr, "header read failed for %s\n", path.UTF8String);
        std::exit(2);
    }
    // Strip #pragma once from inlined headers to avoid -Werror=pragma-once-outside-header.
    abi = [abi stringByReplacingOccurrencesOfString:@"#pragma once" withString:@""];
    ocp = [ocp stringByReplacingOccurrencesOfString:@"#pragma once" withString:@""];
    dsp = [dsp stringByReplacingOccurrencesOfString:@"#pragma once" withString:@""];
    // Inline dspark_pack.h FIRST (because dspark_pack.h itself #includes ../include/v41_metal41_abi.h).
    src = [src stringByReplacingOccurrencesOfString:@"#include \"../dspark/dspark_pack.h\"" withString:dsp];
    // Replace FIRST occurrence of v41_metal41_abi.h with full header; strip any duplicate #includes.
    NSString* abi_inc = @"#include \"../include/v41_metal41_abi.h\"";
    NSRange first_abi = [src rangeOfString:abi_inc];
    if (first_abi.location != NSNotFound) {
        src = [src stringByReplacingCharactersInRange:first_abi withString:abi];
        src = [src stringByReplacingOccurrencesOfString:abi_inc withString:@""];
    }
    NSString* ocp_inc = @"#include \"../include/v41_ocp_mx_common.h\"";
    NSRange first_ocp = [src rangeOfString:ocp_inc];
    if (first_ocp.location != NSNotFound) {
        src = [src stringByReplacingCharactersInRange:first_ocp withString:ocp];
        src = [src stringByReplacingOccurrencesOfString:ocp_inc withString:@""];
    }
    return src;
}

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, NSString* path, NSString* inc_dir, NSString* fn_name) {
    NSError* err = nil;
    NSString* src = assemble_metal_source(path, inc_dir);
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) { std::fprintf(stderr, "compile failed %s: %s\n", path.UTF8String, err.localizedDescription.UTF8String); std::exit(3); }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) { std::fprintf(stderr, "missing fn %s\n", fn_name.UTF8String); std::exit(4); }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "pso failed %s: %s\n", fn_name.UTF8String, err.localizedDescription.UTF8String); std::exit(5); }
    return pso;
}

static inline float bf16_to_f32_cpu(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_trunc_cpu(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}

static bool test_p7_guard_m(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString* inc_dir, NSString* sh_dir,
                          NSString* fn_name, uint32_t B, uint32_t B_pad) {
    const uint32_t N = 64u, K = 64u, exp_base = 112u;
    NSString* p7_path = [sh_dir stringByAppendingPathComponent:@"p7_head_embed_engram.metal"];
    id<MTLComputePipelineState> pso = load_pso(dev, p7_path, inc_dir, fn_name);

    // Varied non-constant BF16 activations & SplitZip-12b weights (distinct across rows & cols)
    // plus an explicit c==15 escape entry so transposed/broadcast bugs cannot hide.
    std::vector<uint16_t> X(size_t(B) * K);
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t k = 0u; k < K; ++k) {
            const int v = int((b * 7u + k * 3u) % 29u) - 14;
            X[size_t(b) * K + k] = f32_to_bf16_trunc_cpu(float(v) * 0.25f);
        }
    }
    std::vector<uint8_t> sm(size_t(N) * K);
    std::vector<uint8_t> ep(size_t(N) * (K / 2u), 0u);
    std::vector<float> W_ref(size_t(N) * K, 0.0f);
    std::vector<uint32_t> te_val;
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t k = 0u; k < K; ++k) {
            const bool is_esc = (n == 5u && k == 11u) || (n == 61u && k == 47u);
            const uint8_t sgn = ((n + k) & 1u) ? 0x80u : 0x00u;
            const uint8_t mant = uint8_t(((n * 11u + k * 5u) & 0x7Fu));
            const uint8_t s = uint8_t(sgn | mant);
            const uint8_t c = is_esc ? 15u : uint8_t((n * 3u + k * 13u) % 15u);
            sm[size_t(n) * K + k] = s;
            ep[size_t(n) * (K / 2u) + (k >> 1)] |= uint8_t(c << ((k & 1u) * 4u));
            if (is_esc) {
                const uint16_t esc_bf = f32_to_bf16_trunc_cpu((n == 5u) ? 3.5f : -2.25f);
                te_val.push_back((uint32_t(esc_bf) << 16) | ((n << 6) | k));
                W_ref[size_t(n) * K + k] = bf16_to_f32_cpu(esc_bf);
            } else {
                const uint16_t bf = uint16_t(((uint32_t(s & 0x80u)) << 8) | ((exp_base + uint32_t(c)) << 7) | uint32_t(s & 0x7Fu));
                W_ref[size_t(n) * K + k] = bf16_to_f32_cpu(bf);
            }
        }
    }
    std::vector<uint32_t> te_off = {0u, uint32_t(te_val.size())};

    std::vector<float> Y_ref(size_t(B) * N, 0.0f);
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t n = 0u; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += bf16_to_f32_cpu(X[size_t(b) * K + k]) * W_ref[size_t(n) * K + k];
            }
            Y_ref[size_t(b) * N + n] = acc;
        }
    }

    id<MTLBuffer> bx = [dev newBufferWithBytes:X.data() length:X.size()*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [dev newBufferWithBytes:sm.data() length:sm.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> be = [dev newBufferWithBytes:ep.data() length:ep.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithBytes:te_off.data() length:te_off.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithBytes:te_val.data() length:te_val.size()*4 options:MTLResourceStorageModeShared];
    // Exact B*N*4 allocation pre-filled with NaN (NOT zeros!) so untouched rows fail loudly.
    id<MTLBuffer> by = [dev newBufferWithLength:size_t(B) * N * sizeof(float) options:MTLResourceStorageModeShared];
    std::fill_n(static_cast<float*>(by.contents), size_t(B) * N, NAN);

    P7HeadParamsHost hp{B, B_pad, N, K, exp_base, 0u, 1u /* kP7FlagGuardM */, 0u};
    id<MTLBuffer> bp = [dev newBufferWithBytes:&hp length:sizeof(hp) options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bs offset:0 atIndex:1];
    [enc setBuffer:be offset:0 atIndex:2];
    [enc setBuffer:bo offset:0 atIndex:3];
    [enc setBuffer:bv offset:0 atIndex:4];
    [enc setBuffer:by offset:0 atIndex:5];
    [enc setBuffer:bp offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error != nil) {
        std::fprintf(stderr, "GPU error on %s B=%u B_pad=%u: %s\n",
                     fn_name.UTF8String, B, B_pad, cb.error.localizedDescription.UTF8String);
        return false;
    }
    const float* y = static_cast<const float*>(by.contents);
    for (size_t i = 0; i < size_t(B) * N; ++i) {
        const float tol = 1e-4f * (1.0f + std::fabs(Y_ref[i]));
        if (!std::isfinite(y[i]) || std::fabs(y[i] - Y_ref[i]) > tol) {
            std::fprintf(stderr, "Parity fail on %s B=%u idx=%zu got=%f ref=%f\n",
                         fn_name.UTF8String, B, i, y[i], Y_ref[i]);
            return false;
        }
    }
    return true;
}

static bool test_bos0_p1_and_p9(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString* inc_dir, NSString* sh_dir) {
    // BOS-0 #4: v41_p1_logits_row_argmax_lse_fp32
    id<MTLComputePipelineState> pso_p1 = load_pso(
        dev, [sh_dir stringByAppendingPathComponent:@"p1_barriers_common.metal"], inc_dir, @"v41_p1_logits_row_argmax_lse_fp32");
    const uint32_t M = 2u, V = 64u;
    std::vector<float> logits(M * V, NAN);
    for (uint32_t v = 0; v < V; ++v) logits[V + v] = (v == 0u) ? 5.0f : -1.0f;
    id<MTLBuffer> blog = [dev newBufferWithBytes:logits.data() length:logits.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> btok = [dev newBufferWithLength:M*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> blse = [dev newBufferWithLength:M*4 options:MTLResourceStorageModeShared];
    V41LogitsRowArgmaxLseArgsHost a{};
    a.logits_ptr = blog.gpuAddress;
    a.out_argmax_ptr = btok.gpuAddress;
    a.out_lse_ptr = blse.gpuAddress;
    a.M = M; a.V = V; a.inv_temp = 1.0f;
    id<MTLBuffer> ba = [dev newBufferWithBytes:&a length:sizeof(a) options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_p1];
    [enc setBuffer:ba offset:0 atIndex:0];
    [enc useResource:blog usage:MTLResourceUsageRead];
    [enc useResource:btok usage:MTLResourceUsageWrite];
    [enc useResource:blse usage:MTLResourceUsageWrite];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return false;
    const int32_t* toks = static_cast<const int32_t*>(btok.contents);
    if (toks[0] != kP9InvalidTokenSentinel || toks[1] != 0) {
        std::fprintf(stderr, "BOS-0 #4 fail: toks={%d, %d}\n", toks[0], toks[1]);
        return false;
    }

    // BOS-0 #3: p9_mk8_gather_embed
    id<MTLComputePipelineState> pso_p9 = load_pso(
        dev, [sh_dir stringByAppendingPathComponent:@"p9_dspark_q4_mtp.metal"], inc_dir, @"p9_mk8_gather_embed");
    const uint32_t B = 4u, N = 8u;
    std::vector<int32_t> cur_tok = {-1, 0, int32_t(N), 3};
    std::vector<uint16_t> emb(size_t(N) * 256u, 0x3F80u); // bf16 1.0f
    id<MTLBuffer> bct = [dev newBufferWithBytes:cur_tok.data() length:cur_tok.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bem = [dev newBufferWithBytes:emb.data() length:emb.size()*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bxp = [dev newBufferWithLength:size_t(32u) * 256u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bhh = [dev newBufferWithLength:size_t(B) * 256u * 2u options:MTLResourceStorageModeShared];
    P9MarkovParams mp{};
    mp.B = B; mp.N = N; mp.K = 256u; mp.step = 0u; mp.k_steps = 1u; mp.n_blocks = 0u;
    mp.save_embed_hist = 0u; mp.is_stochastic = 0u; mp.inv_temp = 1.0f; mp.max_slots = 256u; mp.cycle_id = 0ULL;
    id<MTLBuffer> bmp = [dev newBufferWithBytes:&mp length:sizeof(mp) options:MTLResourceStorageModeShared];

    cb = [q commandBuffer];
    enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_p9];
    [enc setBuffer:bct offset:0 atIndex:0];
    [enc setBuffer:bem offset:0 atIndex:1];
    [enc setBuffer:bxp offset:0 atIndex:2];
    [enc setBuffer:bhh offset:0 atIndex:3];
    [enc setBuffer:bmp offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return false;
    const uint16_t* xp = static_cast<const uint16_t*>(bxp.contents);
    if (xp[0 * 256] != 0u || xp[1 * 256] != 0x3F80u || xp[2 * 256] != 0u || xp[3 * 256] != 0x3F80u) {
        std::fprintf(stderr, "BOS-0 #3 fail: xp={%04x,%04x,%04x,%04x}\n",
                     xp[0], xp[256], xp[512], xp[768]);
        return false;
    }
    return true;
}

static bool test_ce127_and_nan_metal(id<MTLDevice> dev, id<MTLCommandQueue> q, NSString* inc_dir) {
    NSError* err = nil;
    NSString* ocp = [NSString stringWithContentsOfFile:[inc_dir stringByAppendingPathComponent:@"v41_ocp_mx_common.h"] encoding:NSUTF8StringEncoding error:&err];
    if (!ocp) return false;
    ocp = [ocp stringByReplacingOccurrencesOfString:@"#pragma once" withString:@""];
    NSString* ksrc = [ocp stringByAppendingString:@"\n"
        "kernel void test_ce127_k(const device float* in [[buffer(0)]], const device int* ce [[buffer(1)]],\n"
        "                         device uchar* out_b [[buffer(2)]], device float* out_f [[buffer(3)]],\n"
        "                         uint i [[thread_position_in_grid]]) {\n"
        "    out_b[i] = v41_f32_to_fp8_e4m3fn(in[i], ce[i]);\n"
        "    out_f[i] = v41_round_e4m3_act_quant_exp(in[i], ce[i], 1.0f);\n"
        "}\n"];
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [dev newLibraryWithSource:ksrc options:opts error:&err];
    if (!lib) { std::fprintf(stderr, "ce127 compile fail: %s\n", err.localizedDescription.UTF8String); return false; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"test_ce127_k"] error:&err];
    if (!pso) return false;

    std::vector<float> vals = {
        3.402823466e+38f, -3.402823466e+38f, std::ldexp(1.0f, 127), -std::ldexp(1.0f, 127),
        -0.0f, NAN, -NAN, INFINITY, -INFINITY
    };
    std::vector<int> ces = {127, 127, 127, 127, 127, 127, 127, 127, 127};
    std::vector<uint8_t> exp_b = {0x40, 0xC0, 0x38, 0xB8, 0x80, 0x7F, 0xFF, 0x7E, 0xFE};
    std::vector<float> exp_f = {2.0f, -2.0f, 1.0f, -1.0f, 0.0f, NAN, NAN, 448.0f, -448.0f};
    id<MTLBuffer> bi = [dev newBufferWithBytes:vals.data() length:vals.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc = [dev newBufferWithBytes:ces.data() length:ces.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:vals.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bf = [dev newBufferWithLength:vals.size()*4 options:MTLResourceStorageModeShared];
    std::fill_n(static_cast<float*>(bf.contents), vals.size(), -999.0f);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bi offset:0 atIndex:0];
    [enc setBuffer:bc offset:0 atIndex:1];
    [enc setBuffer:bo offset:0 atIndex:2];
    [enc setBuffer:bf offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(vals.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(vals.size(), 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return false;
    const uint8_t* ob = static_cast<const uint8_t*>(bo.contents);
    const float* of = static_cast<const float*>(bf.contents);
    for (size_t i = 0; i < vals.size(); ++i) {
        if (ob[i] != exp_b[i]) {
            std::fprintf(stderr, "ce127 byte mismatch idx=%zu got=0x%02x exp=0x%02x\n", i, ob[i], exp_b[i]);
            return false;
        }
        if (std::isnan(exp_f[i])) {
            if (!std::isnan(of[i])) {
                std::fprintf(stderr, "ce127 float mismatch idx=%zu got=%f exp=NaN\n", i, of[i]);
                return false;
            }
        } else if (of[i] != exp_f[i] || (exp_f[i] == 0.0f && std::signbit(of[i]))) {
            std::fprintf(stderr, "ce127 float mismatch idx=%zu got=%f exp=%f\n", i, of[i], exp_f[i]);
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) return 10;
    NSString* inc_dir = [NSString stringWithUTF8String:argv[1]];
    NSString* sh_dir = [NSString stringWithUTF8String:argv[2]];
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (!dev || !q) return 11;
    for (uint32_t B : {130u, 155u, 160u}) {
        if (!test_p7_guard_m(dev, q, inc_dir, sh_dir, @"p7_head_sz12_bm128_64_asym_8sg_dram", B, 192u)) return 12;
    }
    for (uint32_t B : {193u, 224u}) {
        if (!test_p7_guard_m(dev, q, inc_dir, sh_dir, @"p7_head_sz12_bm128_8sg_2iter_dram", B, 256u)) return 13;
    }
    if (!test_bos0_p1_and_p9(dev, q, inc_dir, sh_dir)) return 14;
    if (!test_ce127_and_nan_metal(dev, q, inc_dir)) return 15;
    std::printf("PASS: UP2-P0-HOTFIX GPU verification\n");
    return 0;
}
"""


def test_up2_p00_hotfix_gpu_shader_validation(tmp_path: Path) -> None:
    mm_file = tmp_path / "up2_p00_hotfix_probe.mm"
    bin_file = tmp_path / "up2_p00_hotfix_probe"
    mm_file.write_text(_OBJCPP_HARNESS, encoding="utf-8")
    subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-O2",
            "-ObjC++",
            "-fobjc-arc",
            f"-I{INCLUDE_DIR}",
            str(mm_file),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(bin_file),
        ],
        check=True,
    )
    env = dict(os.environ)
    env.setdefault("MTL_SHADER_VALIDATION", "1")
    res = subprocess.run([str(bin_file), str(INCLUDE_DIR), str(SHADERS_DIR)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "PASS: UP2-P0-HOTFIX GPU verification" in res.stdout
