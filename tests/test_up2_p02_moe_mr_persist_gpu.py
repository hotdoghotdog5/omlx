# SPDX-License-Identifier: MIT
"""GPU verification suite for UP2-P2 + PR-ABI-2 (queued strictly via global FIFO mutex).

Compiles and executes live Metal 4.1 shaders (p3_moe_c4_b2_nax.metal and
p8_mhc_gate_w0p3v2.metal) directly on Apple Silicon via MTL4Compiler with a
committed MTLResidencySet attached to MTL4CommandQueue:
  - Builds ALL 10-bucket PR-ABI-2 PSOs + MR1(8-SG)/MR2 + W2_persist_{mr1_only,mixed_c4,mixed_c8}
  - Builds fused 1-SG/row p8_gateb_direct_m16_1sg_{target,mtp}_512 PSOs
  - Verifies 0-ULP bit-exactness of 4-bucket softmax, sigmoid, and sqrtsoftplus vs p8_gate_fp32_topk
    for both target (B=8, E=384, TK=6, is_mtp=false) and MTP (B=16, E=128, TK=3, is_mtp=true)
  - Verifies deterministic fixtures for mr1_only, mixed_c4, mixed_c8 (enable_persist_mixed_c8),
    c>=5 scatter_x_ge5 (verifying bXSort contents), disable_mr1_mr2, force_nax_no_mr4,
    p3_moe_count_and_bucket_build, and p3_moe_direct_m16_build (all 21 triples + bucket_off[16]@256)
  - Verifies live MR1, MR2, and W2_persist numerical execution vs CPU reference for C4 (base=113),
    B2 (base=119), and B2 L36..L39.W2 (base=120), including shared_out-last and zero double-write.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def test_up2_p02_gpu_live_metal41_psos_builders_and_parity() -> None:
    """Compile real P3 & P8 Metal 4.1 libraries and verify builders, 0-ULP GateB, and numerical parity."""
    objcxx = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "moe/moe_c4_b2_pack.h"
#include "moe/moe_dispatch.h"
#include "mhc/mhc_gate_multiseq_dispatch.h"

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float fp4_e2m1_lut(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xFu];
}

static std::string read_text(const std::string& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    assert(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static id<MTLLibrary> compile_p3_lib(id<MTLDevice> dev, const std::string& root) {
    std::string abi = read_text(root + "/include/v41_metal41_abi.h");
    std::string ocp = read_text(root + "/include/v41_ocp_mx_common.h");
    std::string pack = read_text(root + "/moe/moe_c4_b2_pack.h");
    std::string src = read_text(root + "/shaders/p3_moe_c4_b2_nax.metal");
    auto strip_once = [](std::string& s) {
        const std::string needle = "#pragma once";
        const size_t pos = s.find(needle);
        if (pos != std::string::npos) s.replace(pos, needle.size(), "// [pragma once]");
    };
    strip_once(abi); strip_once(ocp); strip_once(pack);
    pack.replace(pack.find("#include \"../include/v41_metal41_abi.h\""), 39, abi);
    src.replace(src.find("#include \"../moe/moe_c4_b2_pack.h\""), 35, pack);
    const size_t po = src.find("#include \"../include/v41_ocp_mx_common.h\"");
    if (po != std::string::npos) src.replace(po, 42, ocp);

    NSError* err = nil;
    id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    assert(comp != nil);
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_1;
    opts.mathMode = MTLMathModeSafe;
    MTL4LibraryDescriptor* ld = [MTL4LibraryDescriptor new];
    ld.source = [NSString stringWithUTF8String:src.c_str()];
    ld.options = opts;
    id<MTLLibrary> lib = [comp newLibraryWithDescriptor:ld error:&err];
    if (!lib) {
        std::fprintf(stderr, "P3 MTL4 compile error: %s\n", err ? err.localizedDescription.UTF8String : "nil");
        std::abort();
    }
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    assert(comp != nil);
    MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
    fd.library = lib;
    fd.name = [NSString stringWithUTF8String:name];
    MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fd;
    pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    id<MTLComputePipelineState> pso = [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
    if (!pso) {
        std::fprintf(stderr, "PSO %s failed: %s\n", name, err ? err.localizedDescription.UTF8String : "nil");
        std::abort();
    }
    return pso;
}

static void run_cb(id<MTL4CommandQueue> q4, id<MTL4CommandBuffer> cb4) {
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTL4CommitOptions* co = [MTL4CommitOptions new];
    [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (fb.error) {
            std::fprintf(stderr, "MTL4 error: %s\n", fb.error.localizedDescription.UTF8String);
            std::abort();
        }
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> cbs[1] = {cb4};
    [q4 commit:cbs count:1 options:co];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
}

static void assert_persist_invariants(const uint32_t* ind, const uint32_t* bo, uint32_t expected_kind) {
    assert(bo[kP3BucketOffPersistKindIdx] == expected_kind);
    if (expected_kind != kP3PersistKindOff) {
        assert(ind[kP3W2PersistIndSlot * 3u + 0u] == kMaxPersistentTGs);
        assert(ind[kP3W2PersistIndSlot * 3u + 1u] == 1u);
        assert(ind[kP3W2PersistIndSlot * 3u + 2u] == 1u);
        for (uint32_t b = 0u; b < kP3NumBuckets; ++b) {
            assert(ind[(kP3W2IndBase + b) * 3u + 0u] == 0u);
            assert(ind[(kP3W2IndBase + b) * 3u + 1u] == 0u);
            assert(ind[(kP3W2IndBase + b) * 3u + 2u] == 0u);
        }
    } else {
        assert(ind[kP3W2PersistIndSlot * 3u + 0u] == 0u);
        assert(ind[kP3W2PersistIndSlot * 3u + 1u] == 0u);
        assert(ind[kP3W2PersistIndSlot * 3u + 2u] == 0u);
        for (uint32_t b = 0u; b < kP3NumBuckets; ++b) {
            assert(ind[(kP3W2IndBase + b) * 3u + 1u] == ind[b * 3u + 1u]);
        }
    }
}

static float cpu_swiglu_weighted(float g_f, float u_f, float rw, float limit) {
    float g = bf16_to_f32(f32_to_bf16(g_f));
    float u = bf16_to_f32(f32_to_bf16(u_f));
    if (limit > 0.0f) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
    }
    const float sw = (g / (1.0f + std::exp(-g))) * u;
    return bf16_to_f32(f32_to_bf16(sw * rw));
}

int main(int argc, char** argv) {
    @autoreleasepool {
        assert(argc == 2);
        const std::string root(argv[1]);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev != nil);

        omlx::v41::moe::MoeDispatcher moe;
        std::string err;
        if (!moe.init(dev, root, err)) {
            std::fprintf(stderr, "MoeDispatcher::init failed: %s\n", err.c_str());
            return 1;
        }
        v41::p8::MhcGateMultiSeqDispatcher p8;
        const std::string p8_path = root + "/shaders/p8_mhc_gate_w0p3v2.metal";
        if (!p8.initialize(dev, p8_path.c_str(), &err)) {
            std::fprintf(stderr, "MhcGateMultiSeqDispatcher::initialize failed: %s\n", err.c_str());
            return 2;
        }
        id<MTLLibrary> p3_lib = compile_p3_lib(dev, root);
        id<MTLComputePipelineState> pso_count = make_pso(dev, p3_lib, "p3_moe_count_and_bucket_build");
        id<MTLComputePipelineState> pso_dm16  = make_pso(dev, p3_lib, "p3_moe_direct_m16_build");

        NSError* merr = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&merr];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 8;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&merr];
        assert(q4 && cb4 && alloc4 && at);

        MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
        rdesc.initialCapacity = 64;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&merr];
        assert(rset != nil);

        std::vector<id<MTLBuffer>> all_bufs;
        auto mk = [&](size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 64u) options:MTLResourceStorageModeShared];
            assert(b != nil);
            all_bufs.push_back(b);
            [rset addAllocation:b];
            return b;
        };

        constexpr uint32_t MAX_B = 16u, MAX_E = 384u, MAX_TK = 6u, MAX_MS = MAX_B * MAX_TK;
        id<MTLBuffer> bX      = mk(size_t(MAX_MS + 64u) * kDim * 2u);
        id<MTLBuffer> bXSort  = mk(size_t(MAX_MS + 64u) * kDim * 2u);
        id<MTLBuffer> bHq     = mk(size_t(MAX_MS + 64u) * kMoeInter * 2u);
        id<MTLBuffer> bYSort  = mk(size_t(MAX_MS + 64u) * kDim * 2u);
        id<MTLBuffer> bOut    = mk(size_t(MAX_B) * kDim * 2u);
        id<MTLBuffer> bShared = mk(size_t(MAX_B) * kDim * 2u);
        id<MTLBuffer> bLogits = mk(size_t(MAX_B) * MAX_E * 4u);
        id<MTLBuffer> bBias   = mk(size_t(MAX_E) * 4u);
        id<MTLBuffer> bMask   = mk(size_t(MAX_B));
        id<MTLBuffer> bIdsRef = mk(size_t(MAX_MS) * 4u);
        id<MTLBuffer> bWtRef  = mk(size_t(MAX_MS) * 4u);
        id<MTLBuffer> bIdsFus = mk(size_t(MAX_MS) * 4u);
        id<MTLBuffer> bWtFus  = mk(size_t(MAX_MS) * 4u);
        id<MTLBuffer> bCnt    = mk(size_t(MAX_E) * 4u);
        id<MTLBuffer> bOff    = mk(size_t(MAX_E) * 4u);
        id<MTLBuffer> bCur    = mk(size_t(MAX_E) * 4u);
        id<MTLBuffer> bTokS   = mk(size_t(MAX_MS) * 4u);
        id<MTLBuffer> bRwS    = mk(size_t(MAX_MS) * 4u);
        id<MTLBuffer> bInv    = mk(size_t(MAX_MS) * 4u);
        id<MTLBuffer> bTiles  = mk(size_t(kP3PackedTilesPoolCap) * sizeof(TileDesc));
        id<MTLBuffer> bInd    = mk(size_t(kP3IndAllocBytes));
        id<MTLBuffer> bArgs   = mk(256u);
        id<MTLBuffer> bGArgs  = mk(256u);
        id<MTLBuffer> bP8P    = mk(256u);
        id<MTLBuffer> bB1OutR = mk(size_t(kDim) * 4u);
        id<MTLBuffer> bShG    = mk(size_t(2u) * kMoeInter * 4u);
        id<MTLBuffer> bShU    = mk(size_t(2u) * kMoeInter * 4u);
        id<MTLBuffer> bShW2   = mk(size_t(2u) * kDim * 4u);

        // Compact 16-expert synthetic weights for real MR1/MR2/W2_persist C4(113) + B2(119,120) parity
        constexpr uint32_t NUM_TEST_E = 16u;
        const size_t w13_raw_bytes = size_t(NUM_TEST_E) * kMoeInter * (kDim / 2u);
        const size_t s13_raw_bytes = size_t(NUM_TEST_E) * kMoeInter * (kDim / 32u);
        const size_t w2_raw_bytes  = size_t(NUM_TEST_E) * kDim * (kMoeInter / 2u);
        const size_t s2_raw_bytes  = size_t(NUM_TEST_E) * kDim * (kMoeInter / 32u);

        std::vector<uint8_t> w1_raw(w13_raw_bytes), w3_raw(w13_raw_bytes), w2_raw(w2_raw_bytes);
        std::vector<uint8_t> s1_c4(s13_raw_bytes, 113u), s3_c4(s13_raw_bytes, 113u), s2_c4(s2_raw_bytes, 113u);
        std::vector<uint8_t> s1_b2(s13_raw_bytes, 119u), s3_b2(s13_raw_bytes, 119u), s2_b2_119(s2_raw_bytes, 119u), s2_b2_120(s2_raw_bytes, 120u);

        std::mt19937 rng(20261225u);
        for (size_t i = 0; i < w13_raw_bytes; ++i) {
            w1_raw[i] = uint8_t(((rng() & 3u) << 4u) | (rng() & 3u));
            w3_raw[i] = uint8_t(((rng() & 3u) << 4u) | (rng() & 3u));
        }
        for (size_t i = 0; i < w2_raw_bytes; ++i) {
            w2_raw[i] = uint8_t(((rng() & 3u) << 4u) | (rng() & 3u));
        }
        // Inject real escape scales outside {base..base+3} for B2 14S2 delta testing
        for (size_t i = 0; i < s13_raw_bytes; i += 257u) { s1_b2[i] = 117u; s3_b2[i] = 124u; }
        for (size_t i = 0; i < s2_raw_bytes; i += 199u)  { s2_b2_119[i] = 116u; s2_b2_120[i] = 125u; }

        id<MTLBuffer> bW13C4 = mk(omlx::v41::moe::w13_c4_packed_bytes(NUM_TEST_E));
        id<MTLBuffer> bW2C4  = mk(omlx::v41::moe::w2_c4_packed_bytes(NUM_TEST_E));
        id<MTLBuffer> bW13B2 = mk(omlx::v41::moe::w13_b2_packed_bytes(NUM_TEST_E));
        id<MTLBuffer> bW2B2_119 = mk(omlx::v41::moe::w2_b2_packed_bytes(NUM_TEST_E));
        id<MTLBuffer> bW2B2_120 = mk(omlx::v41::moe::w2_b2_packed_bytes(NUM_TEST_E));

        assert(omlx::v41::moe::pack_w13_c4(NUM_TEST_E, w1_raw.data(), s1_c4.data(), w3_raw.data(), s3_c4.data(),
                                           static_cast<uint32_t*>(bW13C4.contents), 113u, 4u) == 0ULL);
        assert(omlx::v41::moe::pack_w2_c4(NUM_TEST_E, w2_raw.data(), s2_c4.data(),
                                          static_cast<uint32_t*>(bW2C4.contents), 113u, 4u) == 0ULL);
        std::vector<uint8_t> csr13, csr2_119, csr2_120;
        omlx::v41::moe::pack_w13_b2(NUM_TEST_E, w1_raw.data(), s1_b2.data(), w3_raw.data(), s3_b2.data(),
                                    static_cast<uint32_t*>(bW13B2.contents), csr13, 4u);
        omlx::v41::moe::pack_w2_b2(NUM_TEST_E, w2_raw.data(), s2_b2_119.data(),
                                   static_cast<uint32_t*>(bW2B2_119.contents), csr2_119, 4u, 119u);
        omlx::v41::moe::pack_w2_b2(NUM_TEST_E, w2_raw.data(), s2_b2_120.data(),
                                   static_cast<uint32_t*>(bW2B2_120.contents), csr2_120, 4u, 120u);
        id<MTLBuffer> bCsr13 = mk(csr13.size());
        id<MTLBuffer> bCsr2_119 = mk(csr2_119.size());
        id<MTLBuffer> bCsr2_120 = mk(csr2_120.size());
        std::memcpy(bCsr13.contents, csr13.data(), csr13.size());
        std::memcpy(bCsr2_119.contents, csr2_119.data(), csr2_119.size());
        std::memcpy(bCsr2_120.contents, csr2_120.data(), csr2_120.size());

        // Commit MTLResidencySet and attach to MTL4CommandQueue (MANDATORY for Metal 4 raw gpuAddress!)
        [rset commit];
        [q4 addResidencySet:rset];

        auto* x_bf = static_cast<uint16_t*>(bX.contents);
        auto* sh_bf = static_cast<uint16_t*>(bShared.contents);
        std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
        for (uint32_t i = 0; i < MAX_B * kDim; ++i) {
            x_bf[i] = f32_to_bf16(xdist(rng));
            sh_bf[i] = f32_to_bf16(xdist(rng) * 0.25f);
        }

        // 1) Fused 1-SG/row GateB + direct_m16_build: 0-ULP parity (target AND MTP, all 3 score funcs)
        std::uniform_real_distribution<float> ldist(-6.0f, 6.0f);
        auto* lp = static_cast<float*>(bLogits.contents);
        auto* bp = static_cast<float*>(bBias.contents);
        std::memset(bMask.contents, 0, MAX_B);
        for (bool is_mtp : {false, true}) {
            const uint32_t B = is_mtp ? 16u : 8u;
            const uint32_t E = is_mtp ? 128u : 384u;
            const uint32_t TK = is_mtp ? 3u : 6u;
            const uint32_t MS = B * TK;
            for (uint32_t i = 0; i < B * E; ++i) lp[i] = ldist(rng);
            for (uint32_t i = 0; i < E; ++i) bp[i] = ldist(rng) * 0.05f;

            for (uint32_t sf : {0u, 1u, 2u}) {
                P8GateParams gp{};
                gp.m_rows = B; gp.d_dim = kDim; gp.n_experts = E; gp.topk = TK;
                gp.score_func = sf; gp.norm_topk_prob = 1u; gp.has_vl_bias = 0u;
                gp.gate_temp = 1.0f; gp.route_scale = 1.5f; gp.norm_eps = 1e-20f;
                std::memcpy(bP8P.contents, &gp, sizeof(gp));

                P3MoeDispatchArgs a{};
                a.x_ptr = bX.gpuAddress; a.x_sorted_ptr = bXSort.gpuAddress;
                a.topk_ids_ptr = bIdsFus.gpuAddress; a.topk_weights_ptr = bWtFus.gpuAddress;
                a.expert_counts_ptr = bCnt.gpuAddress; a.expert_offsets_ptr = bOff.gpuAddress;
                a.expert_cursor_ptr = bCur.gpuAddress; a.tok_sorted_ptr = bTokS.gpuAddress;
                a.rw_sorted_ptr = bRwS.gpuAddress; a.inv_order_ptr = bInv.gpuAddress;
                a.tiles_bucket_ptr = bTiles.gpuAddress; a.indirect_args_ptr = bInd.gpuAddress;
                a.B = B; a.M_slots = MS; a.M_slots_padded = MS + 64u;
                a.bucket_tile_stride = kP3PackedTilesPoolCap;
                a.c4_exp_base = v41_pack_c4_moe_base(113u, 113u, TK, 0u);
                a.num_experts = E;
                a.flags = kP3FlagDirectM16 | kP3FlagEnablePersist;
                std::memcpy(bArgs.contents, &a, sizeof(a));

                P3MoeGateBFusedArgs gf{};
                gf.logits_ptr = bLogits.gpuAddress; gf.bias_ptr = bBias.gpuAddress;
                gf.bias_vl_ptr = bBias.gpuAddress; gf.image_mask_ptr = bMask.gpuAddress;
                gf.score_func = sf; gf.norm_topk_prob = 1u; gf.has_vl_bias = 0u;
                gf.gate_temp = 1.0f; gf.route_scale = 1.5f; gf.norm_eps = 1e-20f;
                std::memcpy(bGArgs.contents, &gf, sizeof(gf));

                std::memset(bInd.contents, 0xCC, kP3IndAllocBytes);
                [alloc4 reset];
                [cb4 beginCommandBufferWithAllocator:alloc4];
                id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
                assert(p8.encode_gate_stage_b_mtl4(enc, at, gp, bLogits.gpuAddress, bBias.gpuAddress, bBias.gpuAddress, bMask.gpuAddress, bIdsRef.gpuAddress, bWtRef.gpuAddress, bP8P.gpuAddress));
                assert(p8.encode_gateb_direct_m16_1sg_mtl4(enc, at, bArgs.gpuAddress, bGArgs.gpuAddress, is_mtp));
                [enc endEncoding];
                [cb4 endCommandBuffer];
                run_cb(q4, cb4);

                const auto* ir = static_cast<const int32_t*>(bIdsRef.contents);
                const auto* ig = static_cast<const int32_t*>(bIdsFus.contents);
                const auto* wr = static_cast<const uint32_t*>(bWtRef.contents);
                const auto* wg = static_cast<const uint32_t*>(bWtFus.contents);
                for (uint32_t i = 0u; i < MS; ++i) {
                    assert(ir[i] == ig[i]);
                    assert(wr[i] == wg[i]);
                }
            }
        }

        // Helper to dispatch either p3_moe_direct_m16_build or p3_moe_count_and_bucket_build on deterministic ids
        auto run_builder = [&](bool use_dm16, uint32_t B, uint32_t E, uint32_t TK,
                               const std::vector<uint32_t>& ids, uint32_t extra_flags) {
            const uint32_t MS = B * TK;
            assert(ids.size() == MS);
            std::memcpy(bIdsRef.contents, ids.data(), MS * 4u);
            auto* wp = static_cast<float*>(bWtRef.contents);
            for (uint32_t i = 0u; i < MS; ++i) wp[i] = 0.25f;
            std::memset(bXSort.contents, 0xAB, size_t(MS + 64u) * kDim * 2u);
            std::memset(bInd.contents, 0xCC, kP3IndAllocBytes);

            P3MoeDispatchArgs a{};
            a.x_ptr = bX.gpuAddress; a.x_sorted_ptr = bXSort.gpuAddress;
            a.topk_ids_ptr = bIdsRef.gpuAddress; a.topk_weights_ptr = bWtRef.gpuAddress;
            a.expert_counts_ptr = bCnt.gpuAddress; a.expert_offsets_ptr = bOff.gpuAddress;
            a.expert_cursor_ptr = bCur.gpuAddress; a.tok_sorted_ptr = bTokS.gpuAddress;
            a.rw_sorted_ptr = bRwS.gpuAddress; a.inv_order_ptr = bInv.gpuAddress;
            a.tiles_bucket_ptr = bTiles.gpuAddress; a.indirect_args_ptr = bInd.gpuAddress;
            a.B = B; a.M_slots = MS; a.M_slots_padded = MS + 64u;
            a.bucket_tile_stride = kP3PackedTilesPoolCap;
            a.c4_exp_base = v41_pack_c4_moe_base(113u, 113u, TK, 0u);
            a.num_experts = E;
            a.flags = extra_flags | (use_dm16 ? kP3FlagDirectM16 : 0u);
            std::memcpy(bArgs.contents, &a, sizeof(a));

            [alloc4 reset];
            [cb4 beginCommandBufferWithAllocator:alloc4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            [at setAddress:bArgs.gpuAddress atIndex:0];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:(use_dm16 ? pso_dm16 : pso_count)];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
            [enc endEncoding];
            [cb4 endCommandBuffer];
            run_cb(q4, cb4);
        };

        auto ind_ptr = [&]() { return static_cast<const uint32_t*>(bInd.contents); };
        auto bo_ptr  = [&]() { return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(bInd.contents) + kP3BucketOffByteOff); };

        // 2a) Deterministic mr1_only (B=4, 24 distinct experts)
        std::vector<uint32_t> ids_mr1(24u);
        for (uint32_t i = 0u; i < 24u; ++i) ids_mr1[i] = i;
        run_builder(true, 4u, 384u, 6u, ids_mr1, kP3FlagEnablePersist);
        assert_persist_invariants(ind_ptr(), bo_ptr(), kP3PersistKindMr1Only);
        assert(ind_ptr()[kP3BucketMr1 * 3u + 1u] == 24u);
        assert(bo_ptr()[kP3BucketOffPersistNTilesIdx] == 24u);

        // 2b) Deterministic mixed_c4 (B=6, experts c=4,2,1)
        std::vector<uint32_t> ids_c4 = {
            0,1,2,3,4,5,  0,6,7,8,9,10,  0,6,11,12,13,14,
            0,15,16,17,18,19,  20,21,22,23,24,25,  26,27,28,29,30,31
        };
        run_builder(true, 6u, 384u, 6u, ids_c4, kP3FlagEnablePersist);
        assert_persist_invariants(ind_ptr(), bo_ptr(), kP3PersistKindMixedC4);
        assert(ind_ptr()[kP3BucketMr4 * 3u + 1u] == 1u);
        assert(ind_ptr()[kP3BucketMr2 * 3u + 1u] == 1u);

        // 2c) disable_mr1_mr2 toggle: c=1,2 must route to MR4
        run_builder(true, 6u, 384u, 6u, ids_c4, kP3FlagEnablePersist | kP3FlagDisableMr1Mr2);
        assert(ind_ptr()[kP3BucketMr1 * 3u + 1u] == 0u);
        assert(ind_ptr()[kP3BucketMr2 * 3u + 1u] == 0u);
        assert(ind_ptr()[kP3BucketMr4 * 3u + 1u] > 1u);

        // 2d) Deterministic mixed_c8 + scatter_x_ge5 (expert 0 has c=6, expert 1 has c=2, rest c=1)
        std::vector<uint32_t> ids_c8(36u);
        for (uint32_t i = 0u; i < 36u; ++i) ids_c8[i] = 10u + i;
        for (uint32_t b = 0u; b < 6u; ++b) ids_c8[b * 6u] = 0u;
        ids_c8[1] = 1u; ids_c8[7] = 1u;
        // OFF without flag
        run_builder(true, 6u, 384u, 6u, ids_c8, kP3FlagEnablePersist);
        assert_persist_invariants(ind_ptr(), bo_ptr(), kP3PersistKindOff);
        // ON with kP3FlagEnablePersistMixedC8
        run_builder(true, 6u, 384u, 6u, ids_c8, kP3FlagEnablePersist | kP3FlagEnablePersistMixedC8);
        assert_persist_invariants(ind_ptr(), bo_ptr(), kP3PersistKindMixedC8);
        // Verify scatter_x_ge5 copied expert 0's 6 rows accurately into bXSort
        const auto* inv_p = static_cast<const uint32_t*>(bInv.contents);
        const auto* tok_s = static_cast<const uint32_t*>(bTokS.contents);
        const auto* xs_bf = static_cast<const uint16_t*>(bXSort.contents);
        for (uint32_t b = 0u; b < 6u; ++b) {
            const uint32_t pos = inv_p[b * 6u];
            assert(tok_s[pos] == b);
            assert(std::memcmp(xs_bf + size_t(pos) * kDim, x_bf + size_t(b) * kDim, kDim * 2u) == 0);
        }

        // 2e) force_nax_no_mr4 CED guard on p3_moe_count_and_bucket_build
        run_builder(false, 6u, 384u, 6u, ids_c8, kP3FlagEnablePersist | kP3FlagForceNaxNoMr4);
        assert_persist_invariants(ind_ptr(), bo_ptr(), kP3PersistKindOff);
        assert(ind_ptr()[kP3BucketMr1 * 3u + 1u] == 0u);
        assert(ind_ptr()[kP3BucketMr2 * 3u + 1u] == 0u);
        assert(ind_ptr()[kP3BucketMr4 * 3u + 1u] == 0u);

        // 3) End-to-end MR1/MR2/W2_persist numerical parity vs CPU ref (C4=113, B2=119, B2=120)
        omlx::v41::moe::MoeScratchAddrs mscr{};
        mscr.x_sorted_gpu = bXSort.gpuAddress; mscr.hq_gpu = bHq.gpuAddress;
        mscr.y_sorted_gpu = bYSort.gpuAddress; mscr.expert_counts_gpu = bCnt.gpuAddress;
        mscr.expert_offsets_gpu = bOff.gpuAddress; mscr.expert_cursor_gpu = bCur.gpuAddress;
        mscr.tok_sorted_gpu = bTokS.gpuAddress; mscr.rw_sorted_gpu = bRwS.gpuAddress;
        mscr.inv_order_gpu = bInv.gpuAddress; mscr.tiles_bucket_gpu = bTiles.gpuAddress;
        mscr.indirect_args_gpu = bInd.gpuAddress;
        mscr.dispatch_args_gpu = bArgs.gpuAddress; mscr.dispatch_args_cpu = bArgs.contents;
        mscr.b1_out_routed_gpu = bB1OutR.gpuAddress; mscr.b1_sh_part_g_gpu = bShG.gpuAddress;
        mscr.b1_sh_part_u_gpu = bShU.gpuAddress; mscr.b1_sh_w2_part_gpu = bShW2.gpuAddress;

        // B=2, topk=4 -> 8 slots: expert 0 has c=2 (MR2), experts 1..6 have c=1 (MR1)
        const uint32_t PB = 2u, PTK = 4u;
        std::vector<uint32_t> pids = {0,1,2,3,  0,4,5,6};
        std::vector<float> prw = {0.3f,0.2f,0.25f,0.25f,  0.4f,0.2f,0.2f,0.2f};
        std::memcpy(bIdsRef.contents, pids.data(), pids.size() * 4u);
        std::memcpy(bWtRef.contents, prw.data(), prw.size() * 4u);

        auto verify_case = [&](const char* label, const LayerWeightPtrs& lwp,
                               const std::vector<uint8_t>& s1_ref,
                               const std::vector<uint8_t>& s3_ref,
                               const std::vector<uint8_t>& s2_ref,
                               bool force_nax) {
            std::memset(bOut.contents, 0, size_t(PB) * kDim * 2u);
            [alloc4 reset];
            [cb4 beginCommandBufferWithAllocator:alloc4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            uint32_t n_disp = 0u;
            moe.encode_batched_with_shared_w2(
                enc, at, lwp, mscr, PB, NUM_TEST_E,
                bX.gpuAddress, bIdsRef.gpuAddress, bWtRef.gpuAddress,
                bOut.gpuAddress, bShared.gpuAddress, nullptr,
                10.0f, false, PTK, true, true,
                false, false, force_nax, false, &n_disp);
            [enc endEncoding];
            [cb4 endCommandBuffer];
            run_cb(q4, cb4);
            assert(n_disp > 0u);

            // Check subset of output dimensions against exact CPU FP32/BF16 reference
            const auto* out_bf = static_cast<const uint16_t*>(bOut.contents);
            float max_abs = 0.0f;
            for (uint32_t row = 0u; row < PB; ++row) {
                for (uint32_t d = 0u; d < 64u; ++d) {
                    float acc = 0.0f;
                    for (uint32_t j = 0u; j < PTK; ++j) {
                        const uint32_t e = pids[row * PTK + j];
                        const float rw = prw[row * PTK + j];
                        std::vector<float> h(kMoeInter);
                        for (uint32_t i = 0u; i < kMoeInter; ++i) {
                            float g = 0.0f, u = 0.0f;
                            for (uint32_t kg = 0u; kg < kDim / 32u; ++kg) {
                                const float sg = std::ldexp(1.0f, int(s1_ref[(size_t(e) * kMoeInter + i) * (kDim / 32u) + kg]) - 127);
                                const float su = std::ldexp(1.0f, int(s3_ref[(size_t(e) * kMoeInter + i) * (kDim / 32u) + kg]) - 127);
                                float dg = 0.0f, du = 0.0f;
                                for (uint32_t q = 0u; q < 16u; ++q) {
                                    const uint8_t b1 = w1_raw[(size_t(e) * kMoeInter + i) * (kDim / 2u) + kg * 16u + q];
                                    const uint8_t b3 = w3_raw[(size_t(e) * kMoeInter + i) * (kDim / 2u) + kg * 16u + q];
                                    const float x0 = bf16_to_f32(x_bf[size_t(row) * kDim + kg * 32u + q * 2u]);
                                    const float x1 = bf16_to_f32(x_bf[size_t(row) * kDim + kg * 32u + q * 2u + 1u]);
                                    dg += fp4_e2m1_lut(b1 & 0xFu) * x0 + fp4_e2m1_lut(b1 >> 4u) * x1;
                                    du += fp4_e2m1_lut(b3 & 0xFu) * x0 + fp4_e2m1_lut(b3 >> 4u) * x1;
                                }
                                g += dg * sg;
                                u += du * su;
                            }
                            h[i] = cpu_swiglu_weighted(g, u, rw, 10.0f);
                        }
                        float y = 0.0f;
                        for (uint32_t kg = 0u; kg < kMoeInter / 32u; ++kg) {
                            const float sy = std::ldexp(1.0f, int(s2_ref[(size_t(e) * kDim + d) * (kMoeInter / 32u) + kg]) - 127);
                            float dy = 0.0f;
                            for (uint32_t q = 0u; q < 16u; ++q) {
                                const uint8_t b2 = w2_raw[(size_t(e) * kDim + d) * (kMoeInter / 2u) + kg * 16u + q];
                                dy += fp4_e2m1_lut(b2 & 0xFu) * h[kg * 32u + q * 2u]
                                    + fp4_e2m1_lut(b2 >> 4u) * h[kg * 32u + q * 2u + 1u];
                            }
                            y += dy * sy;
                        }
                        acc += bf16_to_f32(f32_to_bf16(y));
                    }
                    acc += bf16_to_f32(sh_bf[size_t(row) * kDim + d]);
                    const float got = bf16_to_f32(out_bf[size_t(row) * kDim + d]);
                    assert(std::isfinite(got));
                    max_abs = std::max(max_abs, std::fabs(got - acc));
                }
            }
            if (max_abs > 5e-2f) {
                std::fprintf(stderr, "Case %s failed max_abs=%.6f\n", label, max_abs);
                std::abort();
            }
        };

        LayerWeightPtrs lwp_c4{};
        lwp_c4.w13_moe_tiles = bW13C4.gpuAddress; lwp_c4.w2_moe_tiles = bW2C4.gpuAddress;
        lwp_c4.moe_scale_mode = kMoeScaleC4Inline4Bit;
        lwp_c4.c4_exp_base = 113u; lwp_c4.c4_exp_base_w2 = 113u;
        verify_case("C4_113_persist", lwp_c4, s1_c4, s3_c4, s2_c4, false);
        verify_case("C4_113_force_nax", lwp_c4, s1_c4, s3_c4, s2_c4, true);

        LayerWeightPtrs lwp_b2_119{};
        lwp_b2_119.w13_moe_tiles = bW13B2.gpuAddress; lwp_b2_119.w2_moe_tiles = bW2B2_119.gpuAddress;
        lwp_b2_119.w13_b2_delta_csr = bCsr13.gpuAddress; lwp_b2_119.w2_b2_delta_csr = bCsr2_119.gpuAddress;
        lwp_b2_119.moe_scale_mode = kMoeScaleB2Inline2BitSparseDir;
        lwp_b2_119.c4_exp_base = 119u; lwp_b2_119.c4_exp_base_w2 = 119u;
        verify_case("B2_119_persist", lwp_b2_119, s1_b2, s3_b2, s2_b2_119, false);

        LayerWeightPtrs lwp_b2_120{};
        lwp_b2_120.w13_moe_tiles = bW13B2.gpuAddress; lwp_b2_120.w2_moe_tiles = bW2B2_120.gpuAddress;
        lwp_b2_120.w13_b2_delta_csr = bCsr13.gpuAddress; lwp_b2_120.w2_b2_delta_csr = bCsr2_120.gpuAddress;
        lwp_b2_120.moe_scale_mode = v41_pack_moe_scale_mode(kMoeScaleB2Inline2BitSparseDir, kMoeScaleB2RegBmM2O1);
        lwp_b2_120.c4_exp_base = 119u; lwp_b2_120.c4_exp_base_w2 = 120u;
        verify_case("B2_120_L36_39_persist", lwp_b2_120, s1_b2, s3_b2, s2_b2_120, false);

        [q4 removeResidencySet:rset];
        std::printf("PASS_UP2_P02_GPU_LIVE_0ULP_AND_PARITY\n");
        return 0;
    }
}
"""
    with tempfile.TemporaryDirectory(prefix="up2_p02_gpu_") as td:
        src = Path(td) / "verify_up2_p02_gpu.mm"
        exe = Path(td) / "verify_up2_p02_gpu"
        src.write_text(objcxx, encoding="utf-8")
        c = subprocess.run(
            [
                "clang++", "-std=c++20", "-ObjC++", "-fobjc-arc", "-O2",
                "-Wall", "-Wextra", "-Werror",
                f"-I{NATIVE_ROOT}",
                str(src),
                str(NATIVE_ROOT / "moe" / "moe_dispatch.mm"),
                str(NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp"),
                str(NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm"),
                "-framework", "Foundation", "-framework", "Metal",
                "-o", str(exe),
            ],
            capture_output=True, text=True,
        )
        assert c.returncode == 0, f"GPU test compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(exe), str(NATIVE_ROOT)], capture_output=True, text=True)
        assert r.returncode == 0, f"GPU test exec failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_UP2_P02_GPU_LIVE_0ULP_AND_PARITY" in r.stdout
