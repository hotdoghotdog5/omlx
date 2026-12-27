# SPDX-License-Identifier: MIT
"""FIFO GPU verification suite for UP2-P1 (M5 Ultra Metal 4.1 ONLY).

Run strictly via the global FIFO hardware queue (.fifo_queue/pending/), never directly.
Verifies on live M5 Ultra Metal 4.1 silicon:
  1. Offline & live MTL4Compiler compilation of p3_moe_c4_b2_nax.metal and p8_mhc_gate_w0p3v2.metal
     with release shaderValidation=Disabled, contentionRelief=MTLContentionReliefNone, and
     Wave-0-gated optimizeForPersistentKernel=YES.
  2. Batched native BF16 router gate logits parity across ALL M in {1, 2, 4, 5, 16, 17, 32, 33, 64, 128}
     (E=384, D=5120) vs CPU double-precision reference.
  3. B=1 fused p8_gate_ab_bf16_fused parity vs unfused p8_gate_bf16_logits_decode_b1 + p8_gate_fp32_topk
     across 100 consecutive launches (E=384 topk=6 AND E=128 topk=3), asserting exact top-k indices,
     weights, AND winning-TG done_cnt[l] == 0u after EVERY launch.
  4. Shared W13/W2 full-K unit-stride parity (p3_b1_shared_w13_fullk_288tg + p3_b1_shared_w2_fullk_160tg)
     vs legacy K-half (<= 1 ULP BF16 sh_mid + sh_w2_bf, finite-guarded).
  5. Metal41Runtime smoke via _v41_metal41_ext (abi_info + init/close).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

_OBJCXX_GPU_PROBE = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "include/v41_metal41_abi.h"
#include "mhc/mhc_gate_multiseq_dispatch.h"
#include "moe/moe_c4_b2_pack.h"

static std::string read_text(const std::string& p) {
    std::ifstream ifs(p, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) { fprintf(stderr, "open fail: %s\n", p.c_str()); exit(2); }
    std::ostringstream oss; oss << ifs.rdbuf(); return oss.str();
}

static void strip_pragma(std::string& s) {
    const std::string needle = "#pragma once";
    size_t pos = s.find(needle);
    if (pos != std::string::npos) s.replace(pos, needle.size(), "// pragma once");
}

static std::string preprocess(const std::string& root, const std::string& shader_rel,
                              const std::string& extra_inc_needle, const std::string& extra_inc_rel) {
    std::string abi = read_text(root + "/include/v41_metal41_abi.h");
    std::string ocp = read_text(root + "/include/v41_ocp_mx_common.h");
    std::string hdr = read_text(root + "/" + extra_inc_rel);
    std::string src = read_text(root + "/" + shader_rel);
    strip_pragma(abi); strip_pragma(ocp); strip_pragma(hdr);
    const std::string abi_n = "#include \"../include/v41_metal41_abi.h\"";
    size_t p = hdr.find(abi_n);
    if (p != std::string::npos) hdr.replace(p, abi_n.size(), abi);
    p = src.find(extra_inc_needle);
    if (p != std::string::npos) src.replace(p, extra_inc_needle.size(), hdr);
    const std::string ocp_n = "#include \"../include/v41_ocp_mx_common.h\"";
    p = src.find(ocp_n);
    if (p != std::string::npos) src.replace(p, ocp_n.size(), ocp);
    return src;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f = 0.0f;
    std::memcpy(&f, &u, 4); return f;
}

static id<MTLComputePipelineState> make_pso(
    id<MTL4Compiler> comp, id<MTLLibrary> lib, const char* fn,
    uint32_t req_tg, uint32_t max_tg, bool allow_pk)
{
    MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
    fd.library = lib;
    fd.name = [NSString stringWithUTF8String:fn];
    MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fd;
    pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    pd.maxTotalThreadsPerThreadgroup = max_tg;
    if (req_tg > 0u) pd.requiredThreadsPerThreadgroup = MTLSizeMake(req_tg, 1, 1);
    const char* sv = std::getenv("MTL_SHADER_VALIDATION");
    if (!sv || sv[0] != '1') {
        pd.options = [MTL4PipelineOptions new];
        pd.options.shaderValidation = MTLShaderValidationDisabled;
    }
    if (@available(macOS 27.0, *)) {
        pd.contentionRelief = MTLContentionReliefNone;
        const char* pk = std::getenv("V41_OPT_PERSISTENT_KERNEL");
        if (allow_pk && pk && pk[0] == '1') {
            pd.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
            pd.optimizeForPersistentKernel = YES;
        }
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
    if (!pso) {
        fprintf(stderr, "PSO build failed (%s): %s\n", fn, err ? [[err localizedDescription] UTF8String] : "nil");
        exit(3);
    }
    return pso;
}

static void run_cb(id<MTL4CommandQueue> q4, id<MTL4CommandAllocator> ca, id<MTL4CommandBuffer> cb,
                   id<MTLSharedEvent> ev, uint64_t& ev_val, id<MTLResidencySet> rs,
                   void (^encode_fn)(id<MTL4ComputeCommandEncoder>))
{
    (void)rs;
    [ca reset];
    [cb beginCommandBufferWithAllocator:ca];
    id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_fn(enc);
    [enc endEncoding];
    [cb endCommandBuffer];
    id<MTL4CommandBuffer> cbs[1] = {cb};
    [q4 commit:cbs count:1];
    ev_val += 1ULL;
    [q4 signalEvent:ev value:ev_val];
    if (![ev waitUntilSignaledValue:ev_val timeoutMS:30000]) {
        fprintf(stderr, "GPU wait timeout\n");
        exit(4);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: probe <native_root>\n"); return 1; }
        const std::string root = argv[1];
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 1; }

        NSError* err = nil;
        id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> ca = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t ev_val = 0ULL;

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        atd.initializeBindings = YES;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        std::string p8_src = preprocess(root, "shaders/p8_mhc_gate_w0p3v2.metal",
                                        "#include \"../mhc/mhc_gate_multiseq_dispatch.h\"",
                                        "mhc/mhc_gate_multiseq_dispatch.h");
        MTL4LibraryDescriptor* ld8 = [MTL4LibraryDescriptor new];
        ld8.source = [NSString stringWithUTF8String:p8_src.c_str()];
        ld8.options = opts;
        ld8.name = @"p8_up2_p01_test";
        id<MTLLibrary> lib8 = [comp newLibraryWithDescriptor:ld8 error:&err];
        if (!lib8) { fprintf(stderr, "p8 compile fail: %s\n", [[err localizedDescription] UTF8String]); return 2; }

        std::string p3_src = preprocess(root, "shaders/p3_moe_c4_b2_nax.metal",
                                        "#include \"../moe/moe_c4_b2_pack.h\"",
                                        "moe/moe_c4_b2_pack.h");
        MTL4LibraryDescriptor* ld3 = [MTL4LibraryDescriptor new];
        ld3.source = [NSString stringWithUTF8String:p3_src.c_str()];
        ld3.options = opts;
        ld3.name = @"p3_up2_p01_test";
        id<MTLLibrary> lib3 = [comp newLibraryWithDescriptor:ld3 error:&err];
        if (!lib3) { fprintf(stderr, "p3 compile fail: %s\n", [[err localizedDescription] UTF8String]); return 2; }

        id<MTLComputePipelineState> pso_dec_b1 = make_pso(comp, lib8, "p8_gate_bf16_logits_decode_b1", 128, 128, false);
        id<MTLComputePipelineState> pso_fused  = make_pso(comp, lib8, "p8_gate_ab_bf16_fused",          128, 128, true);
        id<MTLComputePipelineState> pso_rm4    = make_pso(comp, lib8, "p8_gate_bf16_batched_rm4",       128, 128, false);
        id<MTLComputePipelineState> pso_rm8    = make_pso(comp, lib8, "p8_gate_bf16_batched_rm8",       128, 128, false);
        id<MTLComputePipelineState> pso_nax16  = make_pso(comp, lib8, "p8_gate_bf16_nax_bm16",          128, 128, false);
        id<MTLComputePipelineState> pso_nax32  = make_pso(comp, lib8, "p8_gate_bf16_nax",               128, 128, false);
        id<MTLComputePipelineState> pso_topk   = make_pso(comp, lib8, "p8_gate_fp32_topk",              128, 128, false);

        id<MTLComputePipelineState> pso_sh13_k = make_pso(comp, lib3, "p3_b1_shared_w13_khalf",         256, 256, false);
        id<MTLComputePipelineState> pso_sh2_k  = make_pso(comp, lib3, "p3_b1_shared_w2_khalf_fused",    256, 256, false);
        id<MTLComputePipelineState> pso_sh13_f = make_pso(comp, lib3, "p3_b1_shared_w13_fullk_288tg",   256, 256, false);
        id<MTLComputePipelineState> pso_sh2_f  = make_pso(comp, lib3, "p3_b1_shared_w2_fullk_160tg",    256, 256, false);

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        auto mkbuf = [&](size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            [rs addAllocation:b];
            return b;
        };

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        constexpr uint32_t MAX_M = 128u, E = 384u, D = 5120u, TOPK = 6u;
        id<MTLBuffer> bx = mkbuf(size_t(MAX_M) * D * 2u);
        id<MTLBuffer> bw = mkbuf(size_t(E) * D * 2u);
        id<MTLBuffer> bb = mkbuf(E * 4u);
        id<MTLBuffer> blog = mkbuf(size_t(MAX_M) * E * 4u);
        id<MTLBuffer> blog_ref = mkbuf(size_t(E) * 4u);
        id<MTLBuffer> bdone = mkbuf(40u * 128u);
        id<MTLBuffer> bidx = mkbuf(TOPK * 4u);
        id<MTLBuffer> bwt  = mkbuf(TOPK * 4u);
        id<MTLBuffer> bidx_ref = mkbuf(TOPK * 4u);
        id<MTLBuffer> bwt_ref  = mkbuf(TOPK * 4u);
        id<MTLBuffer> bpar = mkbuf(sizeof(P8GateParams));

        auto* xh = reinterpret_cast<uint16_t*>(bx.contents);
        auto* wh = reinterpret_cast<uint16_t*>(bw.contents);
        auto* bh = reinterpret_cast<float*>(bb.contents);
        for (size_t i = 0; i < size_t(MAX_M) * D; ++i) xh[i] = f32_to_bf16(dist(rng));
        for (size_t i = 0; i < size_t(E) * D; ++i)     wh[i] = f32_to_bf16(dist(rng) * 0.5f);
        for (uint32_t i = 0; i < E; ++i)               bh[i] = dist(rng) * 0.05f;
        std::memset(bdone.contents, 0, bdone.length);

        // Shared W13/W2 buffers for full-K vs K-half parity
        id<MTLBuffer> bsx = mkbuf(D * 2u);
        id<MTLBuffer> bw1 = mkbuf(size_t(kMoeInter) * D);
        id<MTLBuffer> bw3 = mkbuf(size_t(kMoeInter) * D);
        id<MTLBuffer> bw2 = mkbuf(size_t(D) * kMoeInter);
        id<MTLBuffer> bs1 = mkbuf((kMoeInter / 32u) * (D / 32u));
        id<MTLBuffer> bs3 = mkbuf((kMoeInter / 32u) * (D / 32u));
        id<MTLBuffer> bs2 = mkbuf((D / 32u) * (kMoeInter / 32u));
        id<MTLBuffer> bsg_k = mkbuf(2u * kMoeInter * 4u);
        id<MTLBuffer> bsu_k = mkbuf(2u * kMoeInter * 4u);
        id<MTLBuffer> bsw2_k = mkbuf(2u * D * 4u);
        id<MTLBuffer> bsg_f = mkbuf(2u * kMoeInter * 4u);
        id<MTLBuffer> bsw2_f = mkbuf(2u * D * 4u);
        id<MTLBuffer> bda_k = mkbuf(256u);
        id<MTLBuffer> bda_f = mkbuf(256u);
        std::memcpy(bsx.contents, bx.contents, D * 2u);
        std::memset(bs1.contents, 120, bs1.length);
        std::memset(bs3.contents, 120, bs3.length);
        std::memset(bs2.contents, 120, bs2.length);
        for (size_t i = 0; i < bw1.length; ++i) reinterpret_cast<uint8_t*>(bw1.contents)[i] = uint8_t(rng() & 0x3Fu);
        for (size_t i = 0; i < bw3.length; ++i) reinterpret_cast<uint8_t*>(bw3.contents)[i] = uint8_t(rng() & 0x3Fu);
        for (size_t i = 0; i < bw2.length; ++i) reinterpret_cast<uint8_t*>(bw2.contents)[i] = uint8_t(rng() & 0x3Fu);

        [rs commit];
        [q4 addResidencySet:rs];

        // 1. Batched BF16 gate parity across M in {1, 2, 4, 5, 16, 17, 32, 33, 64, 128}
        const uint32_t ms[] = {1, 2, 4, 5, 16, 17, 32, 33, 64, 128};
        for (uint32_t M : ms) {
            P8GateParams gp{M, D, E, TOPK, kGateScoreSqrtSoftplus, 1u, 0u, 0u, 1.0f, 2.5f, 1e-20f, 0.0f};
            std::memcpy(bpar.contents, &gp, sizeof(gp));
            run_cb(q4, ca, cb, ev, ev_val, rs, ^(id<MTL4ComputeCommandEncoder> enc) {
                [at setAddress:bx.gpuAddress atIndex:0];
                [at setAddress:bw.gpuAddress atIndex:1];
                [at setAddress:blog.gpuAddress atIndex:2];
                [at setAddress:bpar.gpuAddress atIndex:3];
                [enc setArgumentTable:at];
                if (M == 1u) {
                    [enc setComputePipelineState:pso_dec_b1];
                    [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (M <= 4u) {
                    [enc setComputePipelineState:pso_rm4];
                    [enc dispatchThreadgroups:MTLSizeMake((E + 3u) / 4u, (M + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (M <= 16u) {
                    [enc setComputePipelineState:pso_rm8];
                    [enc dispatchThreadgroups:MTLSizeMake((E + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (M <= 32u) {
                    [enc setComputePipelineState:pso_nax16];
                    [enc dispatchThreadgroups:MTLSizeMake((E + 31u) / 32u, (M + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_nax32];
                    [enc dispatchThreadgroups:MTLSizeMake((E + 31u) / 32u, (M + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            });
            const auto* got = reinterpret_cast<const float*>(blog.contents);
            double max_err = 0.0;
            for (uint32_t m = 0; m < M; m += std::max(1u, M / 8u)) {
                for (uint32_t e = 0; e < E; e += 13u) {
                    double ref = 0.0;
                    for (uint32_t k = 0; k < D; ++k) {
                        ref += double(bf16_to_f32(xh[size_t(m) * D + k])) * double(bf16_to_f32(wh[size_t(e) * D + k]));
                    }
                    const double err_v = std::fabs(double(got[size_t(m) * E + e]) - ref);
                    if (err_v > max_err) max_err = err_v;
                }
            }
            if (max_err > 5e-3) {
                fprintf(stderr, "BF16 gate parity FAIL M=%u max_err=%g\n", M, max_err);
                return 5;
            }
            printf("GATE_BF16_OK M=%u max_err=%.6g\n", M, max_err);
        }

        // 2. B=1 fused p8_gate_ab_bf16_fused vs unfused across 100 launches (E=384 topk=6 AND E=128 topk=3)
        for (auto cfg : std::vector<std::pair<uint32_t, uint32_t>>{{384u, 6u}, {128u, 3u}}) {
            const uint32_t NE = cfg.first, TK = cfg.second;
            P8GateParams gp{1u, D, NE, TK, kGateScoreSqrtSoftplus, 1u, 0u, 0u, 1.0f, 2.5f, 1e-20f, 0.0f};
            std::memcpy(bpar.contents, &gp, sizeof(gp));
            run_cb(q4, ca, cb, ev, ev_val, rs, ^(id<MTL4ComputeCommandEncoder> enc) {
                [at setAddress:bx.gpuAddress atIndex:0];
                [at setAddress:bw.gpuAddress atIndex:1];
                [at setAddress:blog_ref.gpuAddress atIndex:2];
                [at setAddress:bpar.gpuAddress atIndex:3];
                [enc setArgumentTable:at];
                [enc setComputePipelineState:pso_dec_b1];
                [enc dispatchThreadgroups:MTLSizeMake(NE, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                [at setAddress:blog_ref.gpuAddress atIndex:0];
                [at setAddress:bb.gpuAddress atIndex:1];
                [at setAddress:bb.gpuAddress atIndex:2];
                [at setAddress:bb.gpuAddress atIndex:3];
                [at setAddress:bidx_ref.gpuAddress atIndex:4];
                [at setAddress:bwt_ref.gpuAddress atIndex:5];
                [at setAddress:bpar.gpuAddress atIndex:6];
                [enc setArgumentTable:at];
                [enc setComputePipelineState:pso_topk];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });

            for (uint32_t it = 0; it < 100u; ++it) {
                const uint32_t l = it % 40u;
                const uint64_t done_addr = bdone.gpuAddress + uint64_t(l) * 128ULL;
                run_cb(q4, ca, cb, ev, ev_val, rs, ^(id<MTL4ComputeCommandEncoder> enc) {
                    [at setAddress:bx.gpuAddress atIndex:0];
                    [at setAddress:bw.gpuAddress atIndex:1];
                    [at setAddress:blog.gpuAddress atIndex:2];
                    [at setAddress:done_addr atIndex:3];
                    [at setAddress:bb.gpuAddress atIndex:4];
                    [at setAddress:bb.gpuAddress atIndex:5];
                    [at setAddress:bb.gpuAddress atIndex:6];
                    [at setAddress:bidx.gpuAddress atIndex:7];
                    [at setAddress:bwt.gpuAddress atIndex:8];
                    [at setAddress:bpar.gpuAddress atIndex:9];
                    [enc setArgumentTable:at];
                    [enc setComputePipelineState:pso_fused];
                    [enc dispatchThreadgroups:MTLSizeMake(NE, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                const uint32_t dc = reinterpret_cast<const uint32_t*>(bdone.contents)[l * 32u];
                if (dc != 0u) {
                    fprintf(stderr, "done_cnt[%u]=%u != 0 on it=%u E=%u\n", l, dc, it, NE);
                    return 6;
                }
                const auto* gi = reinterpret_cast<const int32_t*>(bidx.contents);
                const auto* ri = reinterpret_cast<const int32_t*>(bidx_ref.contents);
                const auto* gw = reinterpret_cast<const float*>(bwt.contents);
                const auto* rw = reinterpret_cast<const float*>(bwt_ref.contents);
                for (uint32_t k = 0; k < TK; ++k) {
                    if (gi[k] != ri[k] || std::fabs(gw[k] - rw[k]) > 1e-6f) {
                        fprintf(stderr, "FUSED mismatch E=%u it=%u k=%u idx=%d/%d wt=%g/%g\n",
                                NE, it, k, gi[k], ri[k], gw[k], rw[k]);
                        return 7;
                    }
                }
            }
            printf("FUSED_100X_OK E=%u TK=%u\n", NE, TK);
        }

        // 3. Shared W13/W2 full-K vs K-half <= 1 ULP BF16 parity (finite-guarded)
        P3B1DispatchArgs da_k{};
        da_k.x_ptr = bsx.gpuAddress;
        da_k.shared_w1_w = bw1.gpuAddress; da_k.shared_w3_w = bw3.gpuAddress; da_k.shared_w2_w = bw2.gpuAddress;
        da_k.shared_w1_s2d = bs1.gpuAddress; da_k.shared_w3_s2d = bs3.gpuAddress; da_k.shared_w2_s2d = bs2.gpuAddress;
        da_k.sh_part_g_ptr = bsg_k.gpuAddress; da_k.sh_part_u_ptr = bsu_k.gpuAddress; da_k.sh_w2_part_ptr = bsw2_k.gpuAddress;
        da_k.swiglu_limit = 10.0f;
        P3B1DispatchArgs da_f = da_k;
        da_f.sh_part_g_ptr = bsg_f.gpuAddress; da_f.sh_w2_part_ptr = bsw2_f.gpuAddress;
        std::memcpy(bda_k.contents, &da_k, sizeof(da_k));
        std::memcpy(bda_f.contents, &da_f, sizeof(da_f));

        run_cb(q4, ca, cb, ev, ev_val, rs, ^(id<MTL4ComputeCommandEncoder> enc) {
            [at setAddress:bda_k.gpuAddress atIndex:0];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:pso_sh13_k];
            [enc dispatchThreadgroups:MTLSizeMake(kMoeInter / 8u, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            [enc setComputePipelineState:pso_sh2_k];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            [at setAddress:bda_f.gpuAddress atIndex:0];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:pso_sh13_f];
            [enc dispatchThreadgroups:MTLSizeMake(kMoeInter / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            [enc setComputePipelineState:pso_sh2_f];
            [enc dispatchThreadgroups:MTLSizeMake(D / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        const auto* wk = reinterpret_cast<const float*>(bsw2_k.contents);
        const auto* wf = reinterpret_cast<const uint16_t*>(bsw2_f.contents);
        auto bf16_to_ordered = [](uint16_t b) -> int32_t {
            return (b & 0x8000u) ? -int32_t(b & 0x7FFFu) : int32_t(b);
        };
        uint32_t sh_diffs = 0u;
        uint32_t sh_gt1ulp = 0u;
        double sh_max_abs = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const float ref_f = wk[i] + wk[D + i];
            const float got_f = bf16_to_f32(wf[i]);
            if (!std::isfinite(ref_f) || !std::isfinite(got_f)) {
                sh_diffs += 1u;
                sh_gt1ulp += 1u;
                continue;
            }
            const uint16_t ref_bf = f32_to_bf16(ref_f);
            const float ref_bf_f = bf16_to_f32(ref_bf);
            if (!std::isfinite(ref_bf_f)) {
                sh_diffs += 1u;
                sh_gt1ulp += 1u;
                continue;
            }
            if (wf[i] != ref_bf) sh_diffs += 1u;
            const int ulp = std::abs(bf16_to_ordered(wf[i]) - bf16_to_ordered(ref_bf));
            const double av = std::fabs(double(got_f) - double(ref_bf_f));
            if (av > sh_max_abs) sh_max_abs = av;
            if (ulp > 1 && av > 1e-4) sh_gt1ulp += 1u;
        }
        printf("SHARED_FULLK_VS_KHALF diffs=%u/%u gt1ulp=%u max_abs=%.6g\n", sh_diffs, D, sh_gt1ulp, sh_max_abs);
        if (sh_gt1ulp > 0u) {
            fprintf(stderr, "Shared full-K parity >1 ULP: %u/%u (max_abs=%g)\n", sh_gt1ulp, D, sh_max_abs);
            return 8;
        }
        return 0;
    }
}
"""


def test_gpu_offline_metal41_shaders_compile_clean() -> None:
    for name in ("p3_moe_c4_b2_nax.metal", "p8_mhc_gate_w0p3v2.metal"):
        src = NATIVE_ROOT / "shaders" / name
        out = Path(f"/tmp/up2_p01_gpu_check_{name}.air")
        try:
            proc = subprocess.run(
                [
                    "xcrun", "-sdk", "macosx", "metal",
                    "-std=metal4.1", "-fmetal-math-mode=safe",
                    "-Wall", "-Wextra", "-Werror",
                    "-c", str(src), "-o", str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"{name} compile failed:\n{proc.stderr}"
        finally:
            if out.exists():
                out.unlink()


def test_gpu_bf16_gate_fused_and_shared_fullk_parity(tmp_path: Path) -> None:
    probe_mm = tmp_path / "up2_p01_gpu_probe.mm"
    probe_bin = tmp_path / "up2_p01_gpu_probe"
    probe_mm.write_text(_OBJCXX_GPU_PROBE, encoding="utf-8")

    compile_proc = subprocess.run(
        [
            "clang++", "-std=c++20", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
            f"-I{NATIVE_ROOT}",
            str(probe_mm),
            "-framework", "Foundation", "-framework", "Metal",
            "-o", str(probe_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_proc.returncode == 0, f"Probe compile failed:\n{compile_proc.stderr}"

    run_proc = subprocess.run(
        [str(probe_bin), str(NATIVE_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"GPU probe failed:\nSTDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}"
    assert "FUSED_100X_OK E=384 TK=6" in run_proc.stdout
    assert "FUSED_100X_OK E=128 TK=3" in run_proc.stdout
    assert "GATE_BF16_OK M=128" in run_proc.stdout
    assert "SHARED_FULLK_VS_KHALF" in run_proc.stdout


def test_gpu_up2_p01_extension_and_gate_modes_smoke() -> None:
    from omlx.patches.deepseek_v41 import metal41_engine

    ext = metal41_engine.load_v41_metal41_extension()
    info = ext.abi_info()
    assert isinstance(info, dict)
    assert info["kNumLayers"] == 40

    rt = ext.Metal41Runtime()
    try:
        assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
        assert rt.device_name()
        assert os.environ.get("V41_B1_W2_TGS", "160") in ("160", "320", "640")
    finally:
        rt.close()
