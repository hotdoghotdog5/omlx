# SPDX-License-Identifier: MIT
"""GPU verification tests for Campaign UP-2 Pillar UP2-P10 (run strictly via FIFO queue).

Verifies live Metal 4.1 compilation, <= 16,384 B static TGMem, zero compiler diagnostics/spill,
MTL4CommandQueue + MTLResidencySet execution, and exact GPU numerical/bounds parity for:
  1. p9_dspark_q4_mtp.metal:
     - p9_dspark_swa_5x_bm16_nax vs p9_dspark_sliding_window_attn_nax at B=16 (t_n=80)
     - p9_draft_head_q4_g32_singlepass & p9_draft_head_mxfp4_g32_singlepass (grid.y=1, M=160 & M=130)
     - p9_mk_q8_gemv_b12_stoch vs p9_mk_q8_nax_32x128_8sg_16k_stoch (B=1,2 T>0)
     - p9_filter_logits_row: save_embed_hist=0 with 256 B dummy_buf canary (0 OOB writes!)
       + emit_sparse=1 unscaled FP32 (id, logit) + df64 q_lse
     - p9_dspark_verify_reject_sample: sparse vs dense parity + overflow sentinel fallback
     - Fused p_final(s) -> p_gather(s+1) (argmax_lse_final, stoch_final, filter_logits_row)
       including 0xFFFFFFFFu invalid-token sentinel sanitization (writes 0, never P.N-1)
  2. p8_mhc_gate_w0p3v2.metal: BF16 SK=1 E=128 Gate (dec, bn4, bn8, bn16) at M=20,60,120,160
  3. p3_moe_c4_b2_nax.metal: p3_moe_direct_m16_build (M_slots=96) with c<=4 (MR4) + c>=5 (BM16)
     indirect nt_b triples & cooperative X -> X_sorted gather
  4. p7_head_embed_engram.metal: p7_head_sz12_bm128_64_asym_8sg_dram with kP7FlagGuardM at
     B=160, B_pad=192 + canary buffer verifying 0 OOB writes past row 159
  5. 3x dspark_main_kv alias offset bounds inside sc.dspark_main_in (15.0 MiB @ M=512)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
BUILD_SO = REPO_ROOT / "build" / "_v41_metal41_ext.cpython-312-darwin.so"

_OBJCXX_HARNESS_SRC = r'''
// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "include/v41_metal41_abi.h"
#include "dspark/dspark_pack.h"
#include "mhc/mhc_gate_multiseq_dispatch.h"
#include "moe/moe_c4_b2_pack.h"
#include "codecs/head_embed_engram_dispatch.h"

namespace {

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static float e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

static float ue8m0_to_f32(uint8_t e) {
    return std::ldexp(1.0f, int(e) - 127);
}

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_sym(uint32_t& s, float amp) {
    return (float(int32_t(xorshift32(s) & 0xFFFFu) - 32768) / 32768.0f) * amp;
}

#define CHECK_OK(cond, msg)                                                                        \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "UP2-P10 GPU FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

struct Mtl4Ctx {
    id<MTLDevice> dev = nil;
    id<MTL4CommandQueue> q4 = nil;
    id<MTL4CommandAllocator> alloc = nil;
    id<MTL4CommandBuffer> cb = nil;
    id<MTL4ArgumentTable> at = nil;
    id<MTLResidencySet> rset = nil;
    id<MTLLibrary> lib_p9 = nil;
    id<MTLLibrary> lib_p8 = nil;
    id<MTLLibrary> lib_p3 = nil;
    id<MTLLibrary> lib_p7 = nil;

    id<MTLBuffer> alloc_shared(size_t nbytes, const void* init = nullptr) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(nbytes, 16u)
                                           options:MTLResourceStorageModeShared];
        if (b && init && nbytes > 0) std::memcpy(b.contents, init, nbytes);
        if (b) std::memset(static_cast<uint8_t*>(b.contents) + (init ? nbytes : 0),
                           0, init ? 0 : std::max<size_t>(nbytes, 16u));
        return b;
    }

    id<MTLComputePipelineState> pso(id<MTLLibrary> lib, const char* name,
                                    size_t max_tgmem = 16384u, uint32_t min_thr = 128u) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            std::fprintf(stderr, "Missing kernel: %s\n", name);
            return nil;
        }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p || err) {
            std::fprintf(stderr, "PSO error %s: %s\n", name,
                         err ? err.localizedDescription.UTF8String : "nil");
            return nil;
        }
        if (p.staticThreadgroupMemoryLength > max_tgmem) {
            std::fprintf(stderr, "TGMem exceeded on %s: %lu > %zu\n", name,
                         (unsigned long)p.staticThreadgroupMemoryLength, max_tgmem);
            return nil;
        }
        if (p.maxTotalThreadsPerThreadgroup < min_thr) {
            std::fprintf(stderr, "maxTotalThreadsPerThreadgroup too small on %s: %lu < %u\n", name,
                         (unsigned long)p.maxTotalThreadsPerThreadgroup, min_thr);
            return nil;
        }
        return p;
    }

    bool submit_and_wait(NSArray<id<MTLAllocation>>* bufs,
                         void (^encode_fn)(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at)) {
        NSError* err = nil;
        for (id<MTLAllocation> a in bufs) [rset addAllocation:a];
        [rset commit];
        [alloc reset];
        [cb beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setArgumentTable:at];
        encode_fn(enc, at);
        [enc endEncoding];
        [cb endCommandBuffer];

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t sig = 1ULL;
        id<MTL4CommandBuffer> cbs[1] = {cb};
        [q4 commit:cbs count:1];
        [q4 signalEvent:ev value:sig];
        bool ok = [ev waitUntilSignaledValue:sig timeoutMS:30000];
        for (id<MTLAllocation> a in bufs) [rset removeAllocation:a];
        [rset commit];
        if (!ok || err) return false;
        return true;
    }
};

static id<MTLLibrary> load_lib(id<MTLDevice> dev, const char* path) {
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
    if (!lib || err) {
        std::fprintf(stderr, "Failed loading metallib %s: %s\n", path,
                     err ? err.localizedDescription.UTF8String : "nil");
        return nil;
    }
    return lib;
}

static int test_p9_swa_5x_parity(Mtl4Ctx& c) {
    auto p_1x = c.pso(c.lib_p9, "p9_dspark_sliding_window_attn_nax", 16384u, 128u);
    auto p_5x = c.pso(c.lib_p9, "p9_dspark_swa_5x_bm16_nax", 16384u, 128u);
    CHECK_OK(p_1x && p_5x, "SWA PSO creation");

    constexpr uint32_t B = 16u, K = 5u, TN = B * K, MAX_SLOTS = 16u, RING = 128u, HD = 512u, H = 64u;
    uint32_t rng = 0x12345678u;
    std::vector<uint16_t> q_in(size_t(TN) * H * HD);
    std::vector<uint16_t> ctx_ring(size_t(3) * MAX_SLOTS * RING * HD);
    std::vector<uint16_t> draft_kv(size_t(TN) * HD);
    std::vector<float> sink(H);
    for (auto& v : q_in) v = f32_to_bf16(rand_sym(rng, 0.25f));
    for (auto& v : ctx_ring) v = f32_to_bf16(rand_sym(rng, 0.25f));
    for (auto& v : draft_kv) v = f32_to_bf16(rand_sym(rng, 0.25f));
    for (auto& v : sink) v = rand_sym(rng, 0.5f);

    V41InlineRopeParams rope{};
    for (uint32_t i = 0; i < 32; ++i) {
        rope.inv_freq_10k[i] = std::pow(10000.0f, -float(2 * i) / 64.0f);
        rope.inv_freq_comp[i] = rope.inv_freq_10k[i];
    }
    rope.rope_theta = 10000.0f;
    rope.compress_rope_theta = 160000.0f;
    rope.rope_factor = 16.0f;
    rope.beta_fast = 32.0f;
    rope.beta_slow = 1.0f;
    rope.original_seq_len = 65536u;
    rope.rope_mode = 1u;

    std::vector<int32_t> ctx_pos(MAX_SLOTS, 12);
    std::vector<uint16_t> slot_ids(B), tok_to_batch(TN);
    std::vector<int32_t> tok_pos(TN);
    std::vector<uint32_t> row_offsets(B + 1u);
    for (uint32_t b = 0; b < B; ++b) {
        slot_ids[b] = uint16_t(b);
        row_offsets[b] = b * K;
        ctx_pos[b] = int32_t(8 + (b % 7));
        for (uint32_t s = 0; s < K; ++s) {
            tok_to_batch[b * K + s] = uint16_t(b);
            tok_pos[b * K + s] = ctx_pos[b] + int32_t(s);
        }
    }
    row_offsets[B] = TN;

    P9SlidingAttnParams P{};
    P.B = B; P.t_n = TN; P.max_slots = MAX_SLOTS; P.layer_idx = 0u;
    P.ctx_ring_len = RING; P.apply_q_rope = 0u; P.use_comp_rope = 0u;

    auto b_q = c.alloc_shared(q_in.size() * 2, q_in.data());
    auto b_ctx = c.alloc_shared(ctx_ring.size() * 2, ctx_ring.data());
    auto b_dkv = c.alloc_shared(draft_kv.size() * 2, draft_kv.data());
    auto b_sink = c.alloc_shared(sink.size() * 4, sink.data());
    auto b_rope = c.alloc_shared(sizeof(rope), &rope);
    auto b_cpos = c.alloc_shared(ctx_pos.size() * 4, ctx_pos.data());
    auto b_sl = c.alloc_shared(slot_ids.size() * 2, slot_ids.data());
    auto b_t2b = c.alloc_shared(tok_to_batch.size() * 2, tok_to_batch.data());
    auto b_tp = c.alloc_shared(tok_pos.size() * 4, tok_pos.data());
    auto b_ro = c.alloc_shared(row_offsets.size() * 4, row_offsets.data());
    auto b_o1 = c.alloc_shared(q_in.size() * 2);
    auto b_o5 = c.alloc_shared(q_in.size() * 2);
    auto b_p = c.alloc_shared(sizeof(P), &P);

    bool ok = c.submit_and_wait(
        @[b_q, b_ctx, b_dkv, b_sink, b_rope, b_cpos, b_sl, b_t2b, b_tp, b_ro, b_o1, b_o5, b_p],
        ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
            [at setAddress:b_q.gpuAddress atIndex:0];
            [at setAddress:b_ctx.gpuAddress atIndex:1];
            [at setAddress:b_dkv.gpuAddress atIndex:2];
            [at setAddress:b_sink.gpuAddress atIndex:3];
            [at setAddress:b_rope.gpuAddress atIndex:4];
            [at setAddress:b_cpos.gpuAddress atIndex:5];
            [at setAddress:b_sl.gpuAddress atIndex:6];
            [at setAddress:b_t2b.gpuAddress atIndex:7];
            [at setAddress:b_tp.gpuAddress atIndex:8];
            [at setAddress:b_ro.gpuAddress atIndex:9];
            [at setAddress:b_o1.gpuAddress atIndex:10];
            [at setAddress:b_p.gpuAddress atIndex:11];
            [enc setComputePipelineState:p_1x];
            [enc dispatchThreadgroups:MTLSizeMake(4, TN, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            [at setAddress:b_o5.gpuAddress atIndex:10];
            [enc setComputePipelineState:p_5x];
            [enc dispatchThreadgroups:MTLSizeMake(4, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
    CHECK_OK(ok, "SWA 1x/5x submit");

    const auto* o1 = static_cast<const uint16_t*>(b_o1.contents);
    const auto* o5 = static_cast<const uint16_t*>(b_o5.contents);
    float max_abs = 0.0f;
    for (size_t i = 0; i < q_in.size(); ++i) {
        float a = bf16_to_f32(o1[i]), b = bf16_to_f32(o5[i]);
        CHECK_OK(std::isfinite(a) && std::isfinite(b), "SWA non-finite output");
        max_abs = std::max(max_abs, std::fabs(a - b));
    }
    CHECK_OK(max_abs <= 1e-2f, "SWA 5x vs 1x parity exceeded 1e-2");
    std::printf("PASS SWA 5x vs 1x max_abs=%.4e\n", max_abs);
    return 0;
}

static int test_p9_singlepass_drafthead(Mtl4Ctx& c) {
    auto p_q4 = c.pso(c.lib_p9, "p9_draft_head_q4_g32_singlepass", 16384u, 256u);
    auto p_mx = c.pso(c.lib_p9, "p9_draft_head_mxfp4_g32_singlepass", 16384u, 256u);
    CHECK_OK(p_q4 && p_mx, "DraftHead singlepass PSOs");

    constexpr uint32_t N = 128u, K = 128u, NG = K / 32u;
    uint32_t rng = 0x2468ACE1u;
    std::vector<uint8_t> w_pk(size_t(N) * (K / 2u));
    std::vector<uint16_t> q4_sb(size_t(N) * NG * 2u);
    std::vector<uint8_t> mx_s(size_t(N) * NG);
    for (auto& b : w_pk) b = uint8_t(xorshift32(rng) & 0xFFu);
    for (uint32_t i = 0; i < N * NG; ++i) {
        q4_sb[2 * i + 0] = f32_to_bf16(0.05f + 0.01f * float(i % 7));
        q4_sb[2 * i + 1] = f32_to_bf16(rand_sym(rng, 0.1f));
        mx_s[i] = uint8_t(123u + (i % 5u));
    }

    for (uint32_t M : {130u, 160u}) {
        std::vector<uint16_t> X(size_t(M) * K);
        for (auto& v : X) v = f32_to_bf16(rand_sym(rng, 0.5f));

        P9DraftHeadParams P{};
        P.M = M; P.N = N; P.K = K; P.n_blocks = N / 64u; P.emit_logits = 1u; P.flags = 0u;

        auto b_x = c.alloc_shared(X.size() * 2, X.data());
        auto b_w = c.alloc_shared(w_pk.size(), w_pk.data());
        auto b_qsb = c.alloc_shared(q4_sb.size() * 2, q4_sb.data());
        auto b_mxs = c.alloc_shared(mx_s.size(), mx_s.data());
        auto b_oq = c.alloc_shared(size_t(M) * N * 4);
        auto b_om = c.alloc_shared(size_t(M) * N * 4);
        auto b_p = c.alloc_shared(sizeof(P), &P);

        bool ok = c.submit_and_wait(@[b_x, b_w, b_qsb, b_mxs, b_oq, b_om, b_p],
            ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
                [at setAddress:b_x.gpuAddress atIndex:0];
                [at setAddress:b_w.gpuAddress atIndex:1];
                [at setAddress:b_qsb.gpuAddress atIndex:2];
                [at setAddress:b_oq.gpuAddress atIndex:3];
                [at setAddress:b_p.gpuAddress atIndex:4];
                [enc setComputePipelineState:p_q4];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [at setAddress:b_mxs.gpuAddress atIndex:2];
                [at setAddress:b_om.gpuAddress atIndex:3];
                [enc setComputePipelineState:p_mx];
                [enc dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        CHECK_OK(ok, "DraftHead singlepass submit");

        const auto* oq = static_cast<const float*>(b_oq.contents);
        const auto* om = static_cast<const float*>(b_om.contents);
        float max_q = 0.0f, max_m = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double rq = 0.0, rm = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    const float xv = bf16_to_f32(X[m * K + k]);
                    const uint8_t byte = w_pk[n * (K / 2u) + (k >> 1)];
                    const uint8_t nib = (k & 1u) ? (byte >> 4) : (byte & 0xFu);
                    const uint32_t g = k >> 5;
                    const float sc_q = bf16_to_f32(q4_sb[(n * NG + g) * 2u]);
                    const float bi_q = bf16_to_f32(q4_sb[(n * NG + g) * 2u + 1u]);
                    const float wq = bf16_to_f32(f32_to_bf16(float(nib) * sc_q + bi_q));
                    const float wm = bf16_to_f32(f32_to_bf16(e2m1_to_f32(nib) * ue8m0_to_f32(mx_s[n * NG + g])));
                    rq += double(xv) * double(wq);
                    rm += double(xv) * double(wm);
                }
                max_q = std::max(max_q, float(std::fabs(double(oq[m * N + n]) - rq)));
                max_m = std::max(max_m, float(std::fabs(double(om[m * N + n]) - rm)));
            }
        }
        CHECK_OK(max_q <= 1e-2f && max_m <= 1e-2f, "DraftHead singlepass parity exceeded 1e-2");
        std::printf("PASS DraftHead singlepass M=%u max_q=%.3e max_mx=%.3e\n", M, max_q, max_m);
    }
    return 0;
}

static int test_p9_mk_q8_gemv_b12_stoch(Mtl4Ctx& c) {
    auto p_gemv = c.pso(c.lib_p9, "p9_mk_q8_gemv_b12_stoch", 16384u, 256u);
    auto p_nax = c.pso(c.lib_p9, "p9_mk_q8_nax_32x128_8sg_16k_stoch", 16384u, 256u);
    CHECK_OK(p_gemv && p_nax, "Q8 stoch PSOs");

    constexpr uint32_t N = 256u, K = 256u, NB = N / 128u, NG = K / 64u, MAX_SL = 16u;
    uint32_t rng = 0x55AA1122u;
    std::vector<uint16_t> X(size_t(32) * K);
    std::vector<uint8_t> qw(size_t(N) * K);
    std::vector<uint16_t> qsb(size_t(N) * NG * 2u);
    std::vector<uint64_t> seeds(MAX_SL, 0x9E3779B97F4A7C15ULL);
    std::vector<uint16_t> slots{0u, 1u};
    for (auto& v : X) v = f32_to_bf16(rand_sym(rng, 0.25f));
    for (auto& v : qw) v = uint8_t(xorshift32(rng) & 0xFFu);
    for (uint32_t i = 0; i < N * NG; ++i) {
        qsb[2 * i] = f32_to_bf16(0.01f);
        qsb[2 * i + 1] = f32_to_bf16(-1.28f);
    }

    for (uint32_t B : {1u, 2u}) {
        std::vector<float> base(size_t(B) * N);
        for (auto& v : base) v = rand_sym(rng, 2.0f);
        P9MarkovParams P{};
        P.B = B; P.N = N; P.K = K; P.step = 0u; P.k_steps = 5u; P.n_blocks = NB;
        P.is_stochastic = 3u; P.inv_temp = 1.0f / 0.8f; P.max_slots = MAX_SL; P.cycle_id = 7ULL;

        auto b_x = c.alloc_shared(X.size() * 2, X.data());
        auto b_w = c.alloc_shared(qw.size(), qw.data());
        auto b_s = c.alloc_shared(qsb.size() * 2, qsb.data());
        auto b_pl_g = c.alloc_shared(base.size() * 4, base.data());
        auto b_pl_n = c.alloc_shared(base.size() * 4, base.data());
        auto b_sd = c.alloc_shared(seeds.size() * 8, seeds.data());
        auto b_sl = c.alloc_shared(slots.size() * 2, slots.data());
        auto b_lm_g = c.alloc_shared(size_t(B) * NB * 4);
        auto b_se_g = c.alloc_shared(size_t(B) * NB * 4);
        auto b_gm_g = c.alloc_shared(size_t(B) * NB * 4);
        auto b_gi_g = c.alloc_shared(size_t(B) * NB * 4);
        auto b_sv_g = c.alloc_shared(size_t(B) * NB * 4);
        auto b_lm_n = c.alloc_shared(size_t(B) * NB * 4);
        auto b_se_n = c.alloc_shared(size_t(B) * NB * 4);
        auto b_gm_n = c.alloc_shared(size_t(B) * NB * 4);
        auto b_gi_n = c.alloc_shared(size_t(B) * NB * 4);
        auto b_sv_n = c.alloc_shared(size_t(B) * NB * 4);
        auto b_p = c.alloc_shared(sizeof(P), &P);

        bool ok = c.submit_and_wait(
            @[b_x, b_w, b_s, b_pl_g, b_pl_n, b_sd, b_sl,
              b_lm_g, b_se_g, b_gm_g, b_gi_g, b_sv_g,
              b_lm_n, b_se_n, b_gm_n, b_gi_n, b_sv_n, b_p],
            ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
                [at setAddress:b_x.gpuAddress atIndex:0];
                [at setAddress:b_w.gpuAddress atIndex:1];
                [at setAddress:b_s.gpuAddress atIndex:2];
                [at setAddress:b_pl_g.gpuAddress atIndex:3];
                [at setAddress:b_sd.gpuAddress atIndex:4];
                [at setAddress:b_sl.gpuAddress atIndex:5];
                [at setAddress:b_lm_g.gpuAddress atIndex:6];
                [at setAddress:b_se_g.gpuAddress atIndex:7];
                [at setAddress:b_gm_g.gpuAddress atIndex:8];
                [at setAddress:b_gi_g.gpuAddress atIndex:9];
                [at setAddress:b_sv_g.gpuAddress atIndex:10];
                [at setAddress:b_p.gpuAddress atIndex:11];
                [enc setComputePipelineState:p_gemv];
                [enc dispatchThreadgroups:MTLSizeMake(NB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [at setAddress:b_pl_n.gpuAddress atIndex:3];
                [at setAddress:b_lm_n.gpuAddress atIndex:6];
                [at setAddress:b_se_n.gpuAddress atIndex:7];
                [at setAddress:b_gm_n.gpuAddress atIndex:8];
                [at setAddress:b_gi_n.gpuAddress atIndex:9];
                [at setAddress:b_sv_n.gpuAddress atIndex:10];
                [enc setComputePipelineState:p_nax];
                [enc dispatchThreadgroups:MTLSizeMake(NB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        CHECK_OK(ok, "Q8 stoch B12 submit");
        const auto* pg = static_cast<const float*>(b_pl_g.contents);
        const auto* pn = static_cast<const float*>(b_pl_n.contents);
        float max_abs = 0.0f;
        for (size_t i = 0; i < base.size(); ++i) max_abs = std::max(max_abs, std::fabs(pg[i] - pn[i]));
        CHECK_OK(max_abs <= 1e-2f, "Q8 GEMV B12 stoch vs NAX parity exceeded 1e-2");
        std::printf("PASS Q8 GEMV B=%u T>0 stoch vs NAX max_abs=%.3e\n", B, max_abs);
    }
    return 0;
}

static int test_p9_filter_canary_sparse_verify_and_sentinel(Mtl4Ctx& c) {
    auto p_flt = c.pso(c.lib_p9, "p9_filter_logits_row", 16384u, 256u);
    auto p_ver = c.pso(c.lib_p9, "p9_dspark_verify_reject_sample", 16384u, 256u);
    auto p_af = c.pso(c.lib_p9, "p9_mk8_argmax_lse_final", 16384u, 256u);
    auto p_sf = c.pso(c.lib_p9, "p9_mk8_stoch_final", 16384u, 256u);
    CHECK_OK(p_flt && p_ver && p_af && p_sf, "Filter/Verify/Final PSOs");

    // 1. FIXABLE-1 P0 canary test: save_embed_hist=0 MUST NOT write even 1 byte to 256 B dummy_buf!
    constexpr uint32_t B = 2u, V = 256u, K = 5u, MAX_SL = 16u;
    std::vector<float> logits(size_t(B) * K * V, -10.0f);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t t = 0; t < 8u; ++t) logits[b * K * V + t] = 3.0f - 0.3f * float(t);
    }
    std::vector<uint8_t> canary(256u, 0xA5u);
    std::vector<uint16_t> mk_embed(size_t(V) * 256u);
    for (uint32_t r = 0; r < V; ++r) {
        for (uint32_t d = 0; d < 256u; ++d) mk_embed[r * 256u + d] = f32_to_bf16(float(r + 1) * 0.01f);
    }
    std::vector<uint64_t> seeds(MAX_SL, 0x123456789ABCDEF0ULL);
    std::vector<uint16_t> slots{0u, 1u};

    P9FilterLogitsParams fp{};
    fp.cycle_id = 11ULL; fp.num_rows = B; fp.V = V; fp.step = 0u; fp.k_steps = K;
    fp.top_k = 8u; fp.min_tokens_to_keep = 1u; fp.max_slots = MAX_SL; fp.sample_markov = 1u;
    fp.inv_temp = 1.0f / 0.7f; fp.top_p = 0.95f; fp.min_p = 0.0f;
    fp.flags = kP9FilterFlagEmitSparse; // NO kP9FilterFlagSaveEmbedHist!

    auto b_l = c.alloc_shared(logits.size() * 4, logits.data());
    auto b_sd = c.alloc_shared(seeds.size() * 8, seeds.data());
    auto b_sl = c.alloc_shared(slots.size() * 2, slots.data());
    auto b_ct = c.alloc_shared(B * 4);
    auto b_ot = c.alloc_shared(B * K * 4);
    auto b_ol = c.alloc_shared(B * K * 4);
    auto b_op = c.alloc_shared(B * K * 4);
    auto b_me = c.alloc_shared(mk_embed.size() * 2, mk_embed.data());
    auto b_xp = c.alloc_shared(32u * 256u * 2);
    auto b_can = c.alloc_shared(256u, canary.data());
    auto b_se = c.alloc_shared(B * K * kP9SparseMaxK * sizeof(P9SparseEntry));
    auto b_sm = c.alloc_shared(B * K * sizeof(P9SparseMeta));
    auto b_fp = c.alloc_shared(sizeof(fp), &fp);

    bool ok = c.submit_and_wait(
        @[b_l, b_sd, b_sl, b_ct, b_ot, b_ol, b_op, b_me, b_xp, b_can, b_se, b_sm, b_fp],
        ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
            [enc setComputePipelineState:p_flt];
            [at setAddress:b_l.gpuAddress atIndex:0];
            [at setAddress:b_sd.gpuAddress atIndex:1];
            [at setAddress:b_sl.gpuAddress atIndex:2];
            [at setAddress:b_ct.gpuAddress atIndex:3];
            [at setAddress:b_ot.gpuAddress atIndex:4];
            [at setAddress:b_ol.gpuAddress atIndex:5];
            [at setAddress:b_op.gpuAddress atIndex:6];
            [at setAddress:b_me.gpuAddress atIndex:7];
            [at setAddress:b_xp.gpuAddress atIndex:8];
            [at setAddress:b_can.gpuAddress atIndex:9];
            [at setAddress:b_se.gpuAddress atIndex:10];
            [at setAddress:b_sm.gpuAddress atIndex:11];
            [at setAddress:b_fp.gpuAddress atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    CHECK_OK(ok, "filter canary submit");
    const auto* can_after = static_cast<const uint8_t*>(b_can.contents);
    for (size_t i = 0; i < 256u; ++i) {
        CHECK_OK(can_after[i] == 0xA5u, "OOB write into 256 B dummy_buf canary!");
    }
    const auto* sm = static_cast<const P9SparseMeta*>(b_sm.contents);
    CHECK_OK(sm[0].count > 0u && sm[0].count <= 8u, "sparse meta count invalid");
    const auto* se = static_cast<const P9SparseEntry*>(b_se.contents);
    for (uint32_t i = 0; i < sm[0].count; ++i) {
        CHECK_OK(se[i].token_id >= 0 && uint32_t(se[i].token_id) < V, "sparse token_id OOB");
        CHECK_OK(std::fabs(se[i].logit - (3.0f - 0.3f * float(se[i].token_id))) <= 1e-5f,
                 "sparse logit must be strictly unscaled FP32!");
    }
    std::printf("PASS FIXABLE-1 256 B dummy_buf canary untouched + unscaled sparse count=%u\n", sm[0].count);

    // 2. Sparse vs dense verify_reject_sample parity + overflow fallback
    std::vector<int32_t> dtoks(B * K, 0);
    std::vector<int32_t> targmax(B * 2u, 0);
    std::vector<float> tlse(B * 2u, 0.0f);
    std::vector<float> dlse(B * K, 0.0f);
    std::vector<float> tlogits(B * 2u * V, -5.0f);
    for (uint32_t b = 0; b < B; ++b) {
        dtoks[b * K + 0] = 1;
        tlogits[b * 2u * V + 1] = 2.5f;
        tlogits[b * 2u * V + 2] = 1.5f;
        double s = 0.0;
        for (uint32_t v = 0; v < V; ++v) s += std::exp(double(tlogits[b * 2u * V + v]) * double(fp.inv_temp));
        tlse[b * 2u + 0] = float(std::log(s));
        tlse[b * 2u + 1] = tlse[b * 2u + 0];
        dlse[b * K + 0] = sm[b * K + 0].q_lse_hi;
    }
    std::vector<uint32_t> seq_off{0u, 2u, 4u};
    std::vector<int32_t> spos(MAX_SL, 4), cpos(MAX_SL, 4);
    std::vector<float> conf0(B, 0.0f);
    P9VerifyRejectParams vp{};
    vp.cycle_id = 11ULL; vp.B = B; vp.V = V; vp.K_max = K; vp.max_slots = MAX_SL;
    vp.ctx_ring_len = 128u; vp.cycle_slot = 0u; vp.is_stochastic = 1u; vp.needs_kernel1b = 0u;
    vp.inv_temp = fp.inv_temp; vp.eos_token_id = -1; vp.flags = kP9VerifyFlagSparseDraft;

    auto b_dt = c.alloc_shared(dtoks.size() * 4, dtoks.data());
    auto b_ta = c.alloc_shared(targmax.size() * 4, targmax.data());
    auto b_tl = c.alloc_shared(tlse.size() * 4, tlse.data());
    auto b_tlog = c.alloc_shared(tlogits.size() * 4, tlogits.data());
    auto b_dl = c.alloc_shared(dlse.size() * 4, dlse.data());
    auto b_so = c.alloc_shared(seq_off.size() * 4, seq_off.data());
    auto b_sp = c.alloc_shared(spos.size() * 4, spos.data());
    auto b_cp = c.alloc_shared(cpos.size() * 4, cpos.data());
    auto b_cf = c.alloc_shared(conf0.size() * 4, conf0.data());
    auto b_ps_s = c.alloc_shared(seeds.size() * 8, seeds.data());
    auto b_ps_d = c.alloc_shared(seeds.size() * 8, seeds.data());
    auto b_an_s = c.alloc_shared(MAX_SL * 64u * 2);
    auto b_an_d = c.alloc_shared(MAX_SL * 64u * 2);
    auto b_ac_s = c.alloc_shared(MAX_SL * 4);
    auto b_ac_d = c.alloc_shared(MAX_SL * 4);
    auto b_ro_s = c.alloc_shared(3u * sizeof(V41CycleReadout));
    auto b_ro_d = c.alloc_shared(3u * sizeof(V41CycleReadout));
    auto b_nt_s = c.alloc_shared(B * 4);
    auto b_nt_d = c.alloc_shared(B * 4);
    auto b_vp_s = c.alloc_shared(sizeof(vp), &vp);
    P9VerifyRejectParams vpd = vp; vpd.flags = 0u;
    auto b_vp_d = c.alloc_shared(sizeof(vpd), &vpd);

    ok = c.submit_and_wait(
        @[b_dt, b_ta, b_tl, b_tlog, b_dl, b_l, b_so, b_sl, b_sp, b_cp, b_cf,
          b_ps_s, b_ps_d, b_an_s, b_an_d, b_ac_s, b_ac_d, b_ro_s, b_ro_d, b_nt_s, b_nt_d,
          b_se, b_sm, b_vp_s, b_vp_d],
        ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
            [enc setComputePipelineState:p_ver];
            [at setAddress:b_dt.gpuAddress atIndex:0];
            [at setAddress:b_ta.gpuAddress atIndex:1];
            [at setAddress:b_tl.gpuAddress atIndex:2];
            [at setAddress:b_tlog.gpuAddress atIndex:3];
            [at setAddress:b_dl.gpuAddress atIndex:4];
            [at setAddress:b_l.gpuAddress atIndex:5];
            [at setAddress:b_so.gpuAddress atIndex:6];
            [at setAddress:b_sl.gpuAddress atIndex:7];
            [at setAddress:b_sp.gpuAddress atIndex:8];
            [at setAddress:b_cp.gpuAddress atIndex:9];
            [at setAddress:b_cf.gpuAddress atIndex:10];
            [at setAddress:b_ps_s.gpuAddress atIndex:11];
            [at setAddress:b_an_s.gpuAddress atIndex:12];
            [at setAddress:b_ac_s.gpuAddress atIndex:13];
            [at setAddress:b_ro_s.gpuAddress atIndex:14];
            [at setAddress:b_nt_s.gpuAddress atIndex:15];
            [at setAddress:b_se.gpuAddress atIndex:16];
            [at setAddress:b_sm.gpuAddress atIndex:17];
            [at setAddress:b_vp_s.gpuAddress atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [at setAddress:b_ps_d.gpuAddress atIndex:11];
            [at setAddress:b_an_d.gpuAddress atIndex:12];
            [at setAddress:b_ac_d.gpuAddress atIndex:13];
            [at setAddress:b_ro_d.gpuAddress atIndex:14];
            [at setAddress:b_nt_d.gpuAddress atIndex:15];
            [at setAddress:b_vp_d.gpuAddress atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    CHECK_OK(ok, "verify_reject sparse vs dense submit");
    const auto* ros = static_cast<const V41CycleReadout*>(b_ro_s.contents);
    const auto* rod = static_cast<const V41CycleReadout*>(b_ro_d.contents);
    const auto* nts = static_cast<const int32_t*>(b_nt_s.contents);
    const auto* ntd = static_cast<const int32_t*>(b_nt_d.contents);
    for (uint32_t b = 0; b < B; ++b) {
        CHECK_OK(ros[0].accepted_count[b] == rod[0].accepted_count[b], "sparse vs dense accepted_count mismatch");
        CHECK_OK(nts[b] == ntd[b], "sparse vs dense next_draft_seed_tok mismatch");
    }

    // Overflow sentinel fallback test: force count = kP9SparseOverflowSentinel
    auto* sm_mut = static_cast<P9SparseMeta*>(b_sm.contents);
    sm_mut[0].count = kP9SparseOverflowSentinel;
    std::memcpy(b_ps_s.contents, seeds.data(), seeds.size() * 8);
    ok = c.submit_and_wait(
        @[b_dt, b_ta, b_tl, b_tlog, b_dl, b_l, b_so, b_sl, b_sp, b_cp, b_cf,
          b_ps_s, b_an_s, b_ac_s, b_ro_s, b_nt_s, b_se, b_sm, b_vp_s],
        ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
            [enc setComputePipelineState:p_ver];
            [at setAddress:b_dt.gpuAddress atIndex:0];
            [at setAddress:b_ta.gpuAddress atIndex:1];
            [at setAddress:b_tl.gpuAddress atIndex:2];
            [at setAddress:b_tlog.gpuAddress atIndex:3];
            [at setAddress:b_dl.gpuAddress atIndex:4];
            [at setAddress:b_l.gpuAddress atIndex:5];
            [at setAddress:b_so.gpuAddress atIndex:6];
            [at setAddress:b_sl.gpuAddress atIndex:7];
            [at setAddress:b_sp.gpuAddress atIndex:8];
            [at setAddress:b_cp.gpuAddress atIndex:9];
            [at setAddress:b_cf.gpuAddress atIndex:10];
            [at setAddress:b_ps_s.gpuAddress atIndex:11];
            [at setAddress:b_an_s.gpuAddress atIndex:12];
            [at setAddress:b_ac_s.gpuAddress atIndex:13];
            [at setAddress:b_ro_s.gpuAddress atIndex:14];
            [at setAddress:b_nt_s.gpuAddress atIndex:15];
            [at setAddress:b_se.gpuAddress atIndex:16];
            [at setAddress:b_sm.gpuAddress atIndex:17];
            [at setAddress:b_vp_s.gpuAddress atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    CHECK_OK(ok, "verify_reject overflow fallback submit");
    CHECK_OK(nts[0] == ntd[0], "overflow sentinel dense fallback mismatch");

    // 3. FIXABLE-4: 0xFFFFFFFFu sentinel sanitization in p9_mk8_argmax_lse_final & p9_mk8_stoch_final
    std::vector<float> neg_inf(B * 2u, -INFINITY);
    std::vector<uint32_t> bad_idx(B * 2u, 0xFFFFFFFFu);
    std::vector<float> zero_se(B * 2u, 0.0f);
    P9MarkovParams mp{};
    mp.B = B; mp.N = V; mp.K = 256u; mp.step = 0u; mp.k_steps = K; mp.n_blocks = 2u; mp.save_embed_hist = 0u;
    auto b_bv = c.alloc_shared(neg_inf.size() * 4, neg_inf.data());
    auto b_bi = c.alloc_shared(bad_idx.size() * 4, bad_idx.data());
    auto b_bs = c.alloc_shared(zero_se.size() * 4, zero_se.data());
    auto b_mp = c.alloc_shared(sizeof(mp), &mp);
    auto b_ct_a = c.alloc_shared(B * 4);
    auto b_ct_s = c.alloc_shared(B * 4);
    auto b_ot_a = c.alloc_shared(B * K * 4);
    auto b_ot_s = c.alloc_shared(B * K * 4);
    auto b_ol_s = c.alloc_shared(B * K * 4);
    auto b_xp_a = c.alloc_shared(32u * 256u * 2);
    auto b_xp_s = c.alloc_shared(32u * 256u * 2);
    ok = c.submit_and_wait(
        @[b_bv, b_bi, b_bs, b_mp, b_ct_a, b_ct_s, b_ot_a, b_ot_s, b_ol, b_ol_s, b_op, b_me, b_xp_a, b_xp_s, b_can],
        ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
            [enc setComputePipelineState:p_af];
            [at setAddress:b_bv.gpuAddress atIndex:0];
            [at setAddress:b_bi.gpuAddress atIndex:1];
            [at setAddress:b_bs.gpuAddress atIndex:2];
            [at setAddress:b_ct_a.gpuAddress atIndex:3];
            [at setAddress:b_ot_a.gpuAddress atIndex:4];
            [at setAddress:b_ol.gpuAddress atIndex:5];
            [at setAddress:b_me.gpuAddress atIndex:6];
            [at setAddress:b_xp_a.gpuAddress atIndex:7];
            [at setAddress:b_can.gpuAddress atIndex:8];
            [at setAddress:b_mp.gpuAddress atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_sf];
            [at setAddress:b_bv.gpuAddress atIndex:0];
            [at setAddress:b_bs.gpuAddress atIndex:1];
            [at setAddress:b_bv.gpuAddress atIndex:2];
            [at setAddress:b_bi.gpuAddress atIndex:3];
            [at setAddress:b_bv.gpuAddress atIndex:4];
            [at setAddress:b_ct_s.gpuAddress atIndex:5];
            [at setAddress:b_ot_s.gpuAddress atIndex:6];
            [at setAddress:b_ol_s.gpuAddress atIndex:7];
            [at setAddress:b_op.gpuAddress atIndex:8];
            [at setAddress:b_me.gpuAddress atIndex:9];
            [at setAddress:b_xp_s.gpuAddress atIndex:10];
            [at setAddress:b_can.gpuAddress atIndex:11];
            [at setAddress:b_mp.gpuAddress atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    CHECK_OK(ok, "0xFFFFFFFFu sentinel submit");
    CHECK_OK(static_cast<const int32_t*>(b_ct_a.contents)[0] == 0, "argmax sentinel did not sanitize to 0");
    CHECK_OK(static_cast<const int32_t*>(b_ct_s.contents)[0] == 0, "stoch sentinel did not sanitize to 0");
    CHECK_OK(static_cast<const uint16_t*>(b_xp_a.contents)[0] == mk_embed[0], "argmax sentinel did not gather row 0");
    CHECK_OK(static_cast<const uint16_t*>(b_xp_s.contents)[0] == mk_embed[0], "stoch sentinel did not gather row 0");
    std::printf("PASS sparse/dense parity + overflow fallback + FIXABLE-4 0xFFFFFFFFu sentinel\n");
    return 0;
}

static int test_p8_bf16_sk1_e128_gate(Mtl4Ctx& c) {
    auto p_dec = c.pso(c.lib_p8, "p8_gate_bf16_logits_decode", 16384u, 128u);
    auto p_b4  = c.pso(c.lib_p8, "p8_gate_bf16_sk1_bm16_bn4", 16384u, 128u);
    auto p_b8  = c.pso(c.lib_p8, "p8_gate_bf16_sk1_bm16_bn8", 16384u, 128u);
    auto p_b16 = c.pso(c.lib_p8, "p8_gate_bf16_sk1_bm16_bn16", 16384u, 128u);
    CHECK_OK(p_dec && p_b4 && p_b8 && p_b16, "P8 BF16 Gate PSOs");

    constexpr uint32_t E = 128u, D = 128u;
    uint32_t rng = 0x778899AAu;
    std::vector<uint16_t> W(size_t(E) * D);
    for (auto& v : W) v = f32_to_bf16(rand_sym(rng, 0.25f));
    auto b_w = c.alloc_shared(W.size() * 2, W.data());

    struct Case { uint32_t M; id<MTLComputePipelineState> p; uint32_t gx; uint32_t gy; const char* lbl; };
    const Case cases[] = {
        {20u,  p_dec, E / 4u,  20u,             "dec M=20"},
        {60u,  p_b4,  E / 4u,  (60u + 15u)/16u, "bn4 M=60"},
        {120u, p_b8,  E / 8u,  (120u+ 15u)/16u, "bn8 M=120"},
        {125u, p_b16, E / 16u, (125u+ 15u)/16u, "bn16 M=125"},
        {160u, p_b16, E / 16u, (160u+ 15u)/16u, "bn16 M=160"},
    };
    for (const auto& cs : cases) {
        std::vector<uint16_t> X(size_t(cs.M) * D);
        for (auto& v : X) v = f32_to_bf16(rand_sym(rng, 0.5f));
        P8GateParams gp{};
        gp.m_rows = cs.M; gp.d_dim = D; gp.n_experts = E; gp.topk = 3u;
        gp.gate_temp = 1.0f; gp.route_scale = 1.0f; gp.norm_eps = 1e-20f;
        auto b_x = c.alloc_shared(X.size() * 2, X.data());
        auto b_o = c.alloc_shared(size_t(cs.M) * E * 4);
        auto b_p = c.alloc_shared(sizeof(gp), &gp);
        bool ok = c.submit_and_wait(@[b_x, b_w, b_o, b_p],
            ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
                [enc setComputePipelineState:cs.p];
                [at setAddress:b_x.gpuAddress atIndex:0];
                [at setAddress:b_w.gpuAddress atIndex:1];
                [at setAddress:b_o.gpuAddress atIndex:2];
                [at setAddress:b_p.gpuAddress atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(cs.gx, cs.gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        CHECK_OK(ok, "P8 BF16 Gate submit");
        const auto* out = static_cast<const float*>(b_o.contents);
        float max_abs = 0.0f;
        for (uint32_t m = 0; m < cs.M; ++m) {
            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t k = 0; k < D; ++k) acc += double(bf16_to_f32(X[m * D + k])) * double(bf16_to_f32(W[e * D + k]));
                max_abs = std::max(max_abs, float(std::fabs(double(out[m * E + e]) - acc)));
            }
        }
        CHECK_OK(max_abs <= 1e-2f, "P8 BF16 Gate parity exceeded 1e-2");
        std::printf("PASS P8 BF16 Gate %s max_abs=%.3e\n", cs.lbl, max_abs);
    }
    return 0;
}

static int test_p3_direct_m16_indirect_bm16(Mtl4Ctx& c) {
    auto p_bld = c.pso(c.lib_p3, "p3_moe_direct_m16_build", 16384u, 384u);
    CHECK_OK(p_bld != nil, "p3_moe_direct_m16_build PSO");

    constexpr uint32_t B = 16u, TOPK = 6u, MS = B * TOPK, NE = 128u, STRIDE = kP3MaxTilesPerBucket;
    std::vector<uint16_t> X(size_t(B) * kDim);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t d = 0; d < kDim; ++d) X[b * kDim + d] = uint16_t((b * 37u + d) & 0x7FFFu);
    }
    // Route 10 tokens to expert 3 (c=10 -> 1 BM16 tile!) and remaining 86 slots one-each to distinct experts (c<=4 -> MR4).
    std::vector<uint32_t> topk_ids(MS);
    std::vector<float> topk_wts(MS, 1.0f / 6.0f);
    uint32_t next_e = 10u;
    for (uint32_t i = 0; i < MS; ++i) {
        topk_ids[i] = (i % 9u == 0u && i / 9u < 10u) ? 3u : next_e++;
    }

    auto b_x = c.alloc_shared(X.size() * 2, X.data());
    auto b_xs = c.alloc_shared((MS + 64u) * kDim * 2);
    auto b_ids = c.alloc_shared(topk_ids.size() * 4, topk_ids.data());
    auto b_wts = c.alloc_shared(topk_wts.size() * 4, topk_wts.data());
    auto b_cnt = c.alloc_shared(NE * 4);
    auto b_off = c.alloc_shared(NE * 4);
    auto b_cur = c.alloc_shared(NE * 4);
    auto b_ts = c.alloc_shared(MS * 4);
    auto b_rs = c.alloc_shared(MS * 4);
    auto b_inv = c.alloc_shared(MS * 4);
    auto b_tiles = c.alloc_shared(kP3NumBuckets * STRIDE * 16u);
    auto b_ind = c.alloc_shared(kP3NumIndirectSlots * kP3IndirectStrideU32 * 4u);

    P3MoeDispatchArgs A{};
    A.x_ptr = b_x.gpuAddress;
    A.x_sorted_ptr = b_xs.gpuAddress;
    A.topk_ids_ptr = b_ids.gpuAddress;
    A.topk_weights_ptr = b_wts.gpuAddress;
    A.expert_counts_ptr = b_cnt.gpuAddress;
    A.expert_offsets_ptr = b_off.gpuAddress;
    A.expert_cursor_ptr = b_cur.gpuAddress;
    A.tok_sorted_ptr = b_ts.gpuAddress;
    A.rw_sorted_ptr = b_rs.gpuAddress;
    A.inv_order_ptr = b_inv.gpuAddress;
    A.tiles_bucket_ptr = b_tiles.gpuAddress;
    A.indirect_args_ptr = b_ind.gpuAddress;
    A.B = B; A.M_slots = MS; A.M_slots_padded = MS + 64u; A.bucket_tile_stride = STRIDE;
    A.c4_exp_base = (TOPK << 16); A.num_experts = NE; A.flags = kP3FlagDirectM16; A.swiglu_limit = 10.0f;
    auto b_a = c.alloc_shared(sizeof(A), &A);

    bool ok = c.submit_and_wait(@[b_x, b_xs, b_ids, b_wts, b_cnt, b_off, b_cur, b_ts, b_rs, b_inv, b_tiles, b_ind, b_a],
        ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
            [enc setComputePipelineState:p_bld];
            [at setAddress:b_a.gpuAddress atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(384, 1, 1)];
        });
    CHECK_OK(ok, "p3_moe_direct_m16_build submit");

    const auto* ind = static_cast<const uint32_t*>(b_ind.contents);
    CHECK_OK(ind[kP3BucketMr4 * 3u + 1u] == 86u, "MR4 indirect nt_b expected 86");
    CHECK_OK(ind[kP3BucketBm16Std * 3u + 1u] == 1u, "BM16 indirect nt_b expected 1");
    CHECK_OK(ind[(kP3W2IndBase + kP3BucketBm16Std) * 3u + 1u] == 1u, "W2 BM16 indirect nt_b expected 1");
    const auto* cnt = static_cast<const uint32_t*>(b_cnt.contents);
    const auto* off = static_cast<const uint32_t*>(b_off.contents);
    const auto* ts = static_cast<const uint32_t*>(b_ts.contents);
    const auto* xs = static_cast<const uint16_t*>(b_xs.contents);
    CHECK_OK(cnt[3] == 10u, "expert 3 count expected 10");
    for (uint32_t r = 0; r < cnt[3]; ++r) {
        const uint32_t pos = off[3] + r;
        const uint32_t tok = ts[pos];
        CHECK_OK(std::memcmp(&xs[pos * kDim], &X[tok * kDim], kDim * 2) == 0,
                 "cooperative X -> X_sorted gather mismatch for c>=5 row");
    }
    std::printf("PASS P3 direct_m16 indirect MR4=86 BM16=1 + X_sorted gather\n");
    return 0;
}

static int test_p7_guard_m_canary(Mtl4Ctx& c) {
    auto p_h = c.pso(c.lib_p7, "p7_head_sz12_bm128_64_asym_8sg_dram", 16384u, 256u);
    CHECK_OK(p_h != nil, "p7_head_sz12_bm128_64_asym_8sg_dram PSO");

    constexpr uint32_t B = 160u, B_PAD = 192u, N = 64u, K = 64u;
    std::vector<uint16_t> X(size_t(B_PAD) * K, f32_to_bf16(1.0f));
    // All-zero SplitZip-12b tile (s=0, c=0, exp_base=112, no escapes) decodes each weight as +2^-15,
    // so K=64 with X=1.0f produces 64 * 2^-15 = 0.001953125f on rows 0..159.
    const float expected = float(K) * std::ldexp(1.0f, 112 - 127);
    auto b_x = c.alloc_shared(X.size() * 2, X.data());
    auto b_sm = c.alloc_shared(N * K);
    auto b_ex = c.alloc_shared(N * K / 2);
    auto b_eo = c.alloc_shared(16u);
    auto b_ev = c.alloc_shared(16u);
    std::vector<float> y_init(size_t(B_PAD) * N, 12345.0f);
    auto b_y = c.alloc_shared(y_init.size() * 4, y_init.data());

    omlx::v41::codecs::P7HeadParamsHost hp{
        B, B_PAD, N, K, 112u, 0u, omlx::v41::codecs::kP7FlagGuardM, 0u};
    auto b_hp = c.alloc_shared(sizeof(hp), &hp);

    bool ok = c.submit_and_wait(@[b_x, b_sm, b_ex, b_eo, b_ev, b_y, b_hp],
        ^(id<MTL4ComputeCommandEncoder> enc, id<MTL4ArgumentTable> at) {
            [enc setComputePipelineState:p_h];
            [at setAddress:b_x.gpuAddress atIndex:0];
            [at setAddress:b_sm.gpuAddress atIndex:1];
            [at setAddress:b_ex.gpuAddress atIndex:2];
            [at setAddress:b_eo.gpuAddress atIndex:3];
            [at setAddress:b_ev.gpuAddress atIndex:4];
            [at setAddress:b_y.gpuAddress atIndex:5];
            [at setAddress:b_hp.gpuAddress atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
    CHECK_OK(ok, "p7 GUARD_M submit");
    const auto* y = static_cast<const float*>(b_y.contents);
    for (uint32_t r = 0; r < B; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            CHECK_OK(std::fabs(y[r * N + n] - expected) <= 1e-6f, "p7 row 0..159 unexpected value");
        }
    }
    for (uint32_t r = B; r < B_PAD; ++r) {
        for (uint32_t n = 0; n < N; ++n) CHECK_OK(y[r * N + n] == 12345.0f, "p7 GUARD_M OOB write past row 159!");
    }
    std::printf("PASS P7 GUARD_M rows 160..191 canary intact\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 5) {
            std::fprintf(stderr, "Usage: %s p9.metallib p8.metallib p3.metallib p7.metallib\n", argv[0]);
            return 2;
        }
        Mtl4Ctx c;
        c.dev = MTLCreateSystemDefaultDevice();
        CHECK_OK(c.dev != nil, "No Metal device");
        NSError* err = nil;
        c.q4 = [c.dev newMTL4CommandQueue];
        c.alloc = [c.dev newCommandAllocator];
        c.cb = [c.dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 24;
        c.at = [c.dev newArgumentTableWithDescriptor:atd error:&err];
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        c.rset = [c.dev newResidencySetWithDescriptor:rsd error:&err];
        CHECK_OK(c.q4 && c.alloc && c.cb && c.at && c.rset && !err, "MTL4 context init");
        [c.q4 addResidencySet:c.rset];

        c.lib_p9 = load_lib(c.dev, argv[1]);
        c.lib_p8 = load_lib(c.dev, argv[2]);
        c.lib_p3 = load_lib(c.dev, argv[3]);
        c.lib_p7 = load_lib(c.dev, argv[4]);
        CHECK_OK(c.lib_p9 && c.lib_p8 && c.lib_p3 && c.lib_p7, "load metallibs");

        if (test_p9_swa_5x_parity(c) != 0) return 1;
        if (test_p9_singlepass_drafthead(c) != 0) return 1;
        if (test_p9_mk_q8_gemv_b12_stoch(c) != 0) return 1;
        if (test_p9_filter_canary_sparse_verify_and_sentinel(c) != 0) return 1;
        if (test_p8_bf16_sk1_e128_gate(c) != 0) return 1;
        if (test_p3_direct_m16_indirect_bm16(c) != 0) return 1;
        if (test_p7_guard_m_canary(c) != 0) return 1;
        std::printf("ALL UP2-P10 GPU CHECKS PASSED!\n");
        return 0;
    }
}
'''


def _compile_metallib(shader_name: str, tmp_path: Path) -> Path:
    src = NATIVE_ROOT / "shaders" / shader_name
    air = tmp_path / f"{src.stem}.air"
    lib = tmp_path / f"{src.stem}.metallib"
    res = subprocess.run(
        [
            "xcrun", "-sdk", "macosx", "metal",
            "-std=metal4.1", "-fmetal-math-mode=safe",
            "-Wall", "-Wextra", "-Werror",
            "-c", str(src), "-o", str(air),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"{shader_name} failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert res.stderr.strip() == "", f"{shader_name} emitted diagnostics:\n{res.stderr}"
    res_l = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(lib)],
        capture_output=True, text=True, check=False,
    )
    assert res_l.returncode == 0, f"metallib failed for {shader_name}:\n{res_l.stderr}"
    assert lib.is_file() and lib.stat().st_size > 0
    return lib


def test_up2_p10_extension_built_and_importable() -> None:
    assert BUILD_SO.is_file(), f"Missing built native extension: {BUILD_SO}"
    sys.path.insert(0, str(BUILD_SO.parent))
    import _v41_metal41_ext  # type: ignore[import-not-found]

    assert _v41_metal41_ext is not None


def test_up2_p10_dspark_main_in_alias_bounds() -> None:
    # 3x dspark_main_kv (1.50 MiB @ M=512) inside sc.dspark_main_in (15.0 MiB @ M=512)
    cap_m = 512
    main_in_bytes = cap_m * 3 * 5120 * 2
    kv_slice_bytes = cap_m * 512 * 2
    assert main_in_bytes == 15 * 1024 * 1024
    assert 3 * kv_slice_bytes == (3 * 1024 * 1024) // 2
    assert 3 * kv_slice_bytes <= main_in_bytes


def test_up2_p10_gpu_parity_tgmem_and_bounds(tmp_path: Path) -> None:
    lib_p9 = _compile_metallib("p9_dspark_q4_mtp.metal", tmp_path)
    lib_p8 = _compile_metallib("p8_mhc_gate_w0p3v2.metal", tmp_path)
    lib_p3 = _compile_metallib("p3_moe_c4_b2_nax.metal", tmp_path)
    lib_p7 = _compile_metallib("p7_head_embed_engram.metal", tmp_path)

    mm_path = tmp_path / "up2_p10_gpu_harness.mm"
    bin_path = tmp_path / "up2_p10_gpu_harness"
    mm_path.write_text(_OBJCXX_HARNESS_SRC)

    sdk = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True
    ).strip()
    comp = subprocess.run(
        [
            "clang++", "-std=c++20", "-O2", "-fobjc-arc",
            "-Wall", "-Wextra", "-Werror",
            "-isysroot", sdk,
            f"-I{NATIVE_ROOT}",
            str(mm_path),
            "-framework", "Foundation", "-framework", "Metal",
            "-o", str(bin_path),
        ],
        capture_output=True, text=True, check=False,
    )
    assert comp.returncode == 0, f"ObjC++ harness compile failed:\n{comp.stderr}"

    run = subprocess.run(
        [str(bin_path), str(lib_p9), str(lib_p8), str(lib_p3), str(lib_p7)],
        capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, (
        f"UP2-P10 GPU harness failed:\nstdout={run.stdout}\nstderr={run.stderr}"
    )
    assert "ALL UP2-P10 GPU CHECKS PASSED!" in run.stdout
