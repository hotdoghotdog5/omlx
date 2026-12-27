#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Phase B Live M5 Ultra GPU FIFO Verification Suite for Pillar NP-5.

STRICTLY GPU-MARKED (`pytestmark = pytest.mark.gpu`): NEVER executed in Phase A CPU runs.
Invoke in Phase B ONLY after HARDWARE_SLOT_GRANTED, wrapped in:
  MTL_SHADER_VALIDATION=0 /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh ...
  MTL_SHADER_VALIDATION=1 /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh ...

Covers all 5 live NP-5 GPU verification paths:
  1. FTZ-immune ce==127 fix (v41_ocp_mx_common.h) under Metal 4.1 MTLMathModeSafe:
     all 63 FP32-representable finite positive E4M3FN codes at ce==127 (codes 1..63,
     since unit >= 2.0 overflows FP32 at 2^127), all 126 finite positive codes at ce==0,
     exact `-0.0f` contract (`v41_f32_to_fp8_e4m3fn` preserves `0x80`; `v41_round_e4m3_act_quant_exp`
     canonicalizes `-0.0f -> +0.0f` per activation.py:27 `metal::sign()`), and +/-qNaN.
  2. Wave 1 Hero p8 mHC Better Wheel 1B `BD=512 RM=32` vs baseline `BD=512 RM=64`
     bit-exact parity & cold-SLC (>= 96 MiB) randomized interleaved A/B timing at M=192 and M=256
     (plus finite/zero-NaN execution check of CED exact invariance `BD=256 RM=32`).
  3. Lock-free parallel p8_gate_f2b_a_plus_b_{1row,16row,32row} exact parity vs
     2-stage encode_gate_fp32_mtl4 with adversarial tie storms at M=1, 16, 32, 192, 256, 4096,
     plus ced_exact_invariance=true, f2b_tiles > 1024u fallback (returns 2u), and
     d_dim alignment fail-closed checks on encode_gate_fp32_mtl4/stage_a.
  4. CED <=1M wedge checks: production Metal 4.1 `-Werror` compilation of
     `p5_indexer_w0p1v2.metal`, `p3_moe_c4_b2_nax.metal`, and `p1_barriers_common.metal`;
     drop-q_beg `h_val` formula parity probe mirroring `p5_indexer_w0p1v2.metal:331-334,2744-2745`
     at 64K/512K/1M `total_tiles` & strides; `p3` `kP3FlagForceNaxNoMr4=8u` shader gating;
     and dense BM=64 SK=1 + kSharedW13SwiGLU 2*N1 Split-K.
  5. Canonical Set 24 `compute_set24_graph_colored_plan(4096u, ...)` zero-overlap check
     verifying `p4_splitk` (64 MiB: `[0..48 MiB)` / `[48..64 MiB)`) & `engram_splitk` (18.75 MiB),
     AGX3 stack_bytes==0 audit, and vm_stat gate (pageouts_delta==0, swapouts_delta==0,
     comp_delta <= 2.0 GiB, comp_abs <= 16.0 GiB).
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
INCLUDE_DIR = NATIVE_ROOT / "include"
SHADERS_DIR = NATIVE_ROOT / "shaders"
MODEL_DIR = pathlib.Path(
    os.environ.get(
        "DEEPSEEK_V41_MODEL_DIR",
        "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp",
    )
)


def _macos_sdk_path() -> pathlib.Path:
    env_sdk = os.environ.get("MACOS_SDK_PATH")
    if env_sdk:
        return pathlib.Path(env_sdk)
    return pathlib.Path(
        subprocess.check_output(["/usr/bin/xcrun", "--show-sdk-path"], text=True).strip()
    )

NP5_CE127_AND_HVAL_METAL = r"""
#include <metal_stdlib>
#include "v41_ocp_mx_common.h"
using namespace metal;

kernel void np5_probe_ce127(
    const device float* inputs [[buffer(0)]],
    device uint8_t*     out_fp8 [[buffer(1)]],
    device float*       out_aq  [[buffer(2)]],
    constant uint32_t&  count   [[buffer(3)]],
    uint                tid     [[thread_position_in_grid]])
{
    if (tid >= count) return;
    const float a = inputs[tid];
    const float sc_f = as_type<float>(uint32_t(127 + 127) << 23); // 2^127
    out_fp8[tid] = v41_f32_to_fp8_e4m3fn(a, 127);
    out_aq[tid] = v41_round_e4m3_act_quant_exp(a, 127, sc_f);
}

kernel void np5_probe_ce0(
    const device float* inputs  [[buffer(0)]],
    device uint8_t*     out_fp8 [[buffer(1)]],
    device float*       out_aq  [[buffer(2)]],
    constant uint32_t&  count   [[buffer(3)]],
    uint                tid     [[thread_position_in_grid]])
{
    if (tid >= count) return;
    const float a = inputs[tid];
    out_fp8[tid] = v41_f32_to_fp8_e4m3fn(a, 0);
    out_aq[tid] = v41_round_e4m3_act_quant_exp(a, 0, 1.0f);
}

// Mirrors the exact drop-q_beg h_val formula in p5_indexer_w0p1v2.metal:331-334,2744-2745
// (the full production shader is also compiled with -Wall -Wextra -Werror in this test).
kernel void np5_probe_p5_hval_drop_qbeg(
    const device uint* struts      [[buffer(0)]],
    const device uint* strides     [[buffer(1)]],
    const device uint* total_tiles [[buffer(2)]],
    device uint*       out_h       [[buffer(3)]],
    device uint*       out_tile    [[buffer(4)]],
    constant uint&     count       [[buffer(5)]],
    uint               tid         [[thread_position_in_grid]])
{
    if (tid >= count) return;
    const uint st = struts[tid];
    const uint stride = strides[tid];
    const uint tt = total_tiles[tid];
    const uint h_val = (stride > 1u) ? ((st * 2654435761u) % stride) : 0u;
    out_h[tid] = h_val;
    out_tile[tid] = min(tt - 1u, st * stride + h_val);
}

kernel void np5_cold_slc_flush(
    device uint*       buf   [[buffer(0)]],
    constant uint&     count [[buffer(1)]],
    constant uint&     seed  [[buffer(2)]],
    uint               tid   [[thread_position_in_grid]])
{
    if (tid >= count) return;
    buf[tid] = (buf[tid] ^ seed) + 0x9E3779B9u;
}
"""

NP5_GPU_HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mhc/mhc_gate_multiseq_dispatch.h"
#include "dense/dense_mxfp8_dispatch.h"
#include "moe/moe_c4_b2_pack.h"
#include "runtime/step_dispatcher.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static inline uint32_t f2u(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float u2f(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = f2u(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static bool submit_and_wait(
    id<MTL4CommandQueue> q4,
    id<MTL4CommandBuffer> cb4,
    id<MTLSharedEvent> ev,
    uint64_t& ev_val)
{
    [cb4 endCommandBuffer];
    id<MTL4CommandBuffer> one[1] = {cb4};
    [q4 commit:one count:1];
    ++ev_val;
    [q4 signalEvent:ev value:ev_val];
    return [ev waitUntilSignaledValue:ev_val timeoutMS:30000] == YES;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) {
            std::fprintf(stderr, "usage: %s <p8_shader_path> <probe_metallib_path>\n", argv[0]);
            return 2;
        }
        const char* p8_path = argv[1];
        const char* probe_lib_path = argv[2];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "MTLCreateSystemDefaultDevice returned nil\n");
            return 3;
        }
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        if (!q4) {
            std::fprintf(stderr, "newMTL4CommandQueue returned nil\n");
            return 4;
        }
        NSError* err = nil;
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        uint64_t ev_val = 0u;

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 24;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!alloc || !cb4 || !ev || !at) {
            std::fprintf(stderr, "MTL4 object creation failed\n");
            return 5;
        }

        // Track every allocation in a dedicated MTLResidencySet for clean teardown
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 64;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rs) {
            std::fprintf(stderr, "newResidencySetWithDescriptor failed\n");
            return 6;
        }
        auto mk = [&](size_t bytes) -> id<MTLBuffer> {
            size_t sz = std::max<size_t>(bytes, 256u);
            id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
            if (b) [rs addAllocation:b];
            return b;
        };

        // Load probe metallib (ce==127, p5 h_val, cold-SLC 96 MiB flush)
        NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:probe_lib_path]];
        id<MTLLibrary> probe_lib = [dev newLibraryWithURL:lib_url error:&err];
        if (!probe_lib) {
            std::fprintf(stderr, "probe metallib load failed: %s\n",
                         err ? err.localizedDescription.UTF8String : "unknown");
            return 7;
        }
        auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [probe_lib newFunctionWithName:name];
            if (!fn) return nil;
            return [dev newComputePipelineStateWithFunction:fn error:&err];
        };
        id<MTLComputePipelineState> pso_ce127 = make_pso(@"np5_probe_ce127");
        id<MTLComputePipelineState> pso_ce0 = make_pso(@"np5_probe_ce0");
        id<MTLComputePipelineState> pso_hval = make_pso(@"np5_probe_p5_hval_drop_qbeg");
        id<MTLComputePipelineState> pso_flush = make_pso(@"np5_cold_slc_flush");
        if (!pso_ce127 || !pso_ce0 || !pso_hval || !pso_flush) {
            std::fprintf(stderr, "probe PSO creation failed\n");
            return 8;
        }

        // Initialize real MhcGateMultiSeqDispatcher
        v41::p8::MhcGateMultiSeqDispatcher disp;
        std::string derr;
        if (!disp.initialize(dev, p8_path, &derr)) {
            std::fprintf(stderr, "MhcGateMultiSeqDispatcher::initialize failed: %s\n", derr.c_str());
            return 9;
        }

        // 1a. Live GPU ce==127 check: ALL 63 FP32-representable finite positive E4M3FN codes
        //     (codes 1..63; for e>=8, unit >= 2.0 so unit*2^127 overflows FP32), plus -0.0f and +/-qNaN.
        std::vector<float> ce_in;
        std::vector<uint8_t> ce_exp;
        uint32_t ce127_tested = 0u;
        for (uint8_t code = 1u; code < 0x7Fu; ++code) {
            const uint32_t e = (uint32_t(code) >> 3) & 0xFu;
            const uint32_t m = uint32_t(code) & 0x7u;
            const float unit = (e == 0u) ? (float(m) * (1.0f / 512.0f))
                                         : ((1.0f + float(m) * 0.125f) * u2f((e + 120u) << 23));
            const float scaled = std::ldexp(unit, 127);
            if (std::isfinite(scaled) && scaled != 0.0f) {
                ce_in.push_back(scaled);
                ce_exp.push_back(code);
                ++ce127_tested;
            }
        }
        if (ce127_tested != 63u) {
            std::fprintf(stderr, "expected exactly 63 FP32-representable ce==127 codes, got %u\n", ce127_tested);
            return 13;
        }
        const uint32_t idx_neg0 = uint32_t(ce_in.size());
        ce_in.push_back(-0.0f); ce_exp.push_back(0x80u);
        const uint32_t idx_pnan = uint32_t(ce_in.size());
        ce_in.push_back(u2f(0x7FC00000u)); ce_exp.push_back(0x7Fu);
        const uint32_t idx_nnan = uint32_t(ce_in.size());
        ce_in.push_back(u2f(0xFFC00000u)); ce_exp.push_back(0xFFu);
        const uint32_t ce_cnt = uint32_t(ce_in.size());

        // 1b. Live GPU ce==0 check: ALL 126 finite positive E4M3FN codes (1..126) with zero filtering.
        std::vector<float> ce0_in;
        std::vector<uint8_t> ce0_exp;
        for (uint8_t code = 1u; code < 0x7Fu; ++code) {
            const uint32_t e = (uint32_t(code) >> 3) & 0xFu;
            const uint32_t m = uint32_t(code) & 0x7u;
            const float unit = (e == 0u) ? (float(m) * (1.0f / 512.0f))
                                         : ((1.0f + float(m) * 0.125f) * u2f((e + 120u) << 23));
            ce0_in.push_back(unit);
            ce0_exp.push_back(code);
        }
        const uint32_t ce0_cnt = uint32_t(ce0_in.size());
        if (ce0_cnt != 126u) {
            std::fprintf(stderr, "expected exactly 126 finite positive ce==0 codes, got %u\n", ce0_cnt);
            return 13;
        }

        id<MTLBuffer> b_ce_in = mk(ce_cnt * 4u);
        id<MTLBuffer> b_ce_fp8 = mk(ce_cnt);
        id<MTLBuffer> b_ce_aq = mk(ce_cnt * 4u);
        id<MTLBuffer> b_ce_n = mk(16u);
        std::memcpy(b_ce_in.contents, ce_in.data(), ce_cnt * 4u);
        *reinterpret_cast<uint32_t*>(b_ce_n.contents) = ce_cnt;

        id<MTLBuffer> b_ce0_in = mk(ce0_cnt * 4u);
        id<MTLBuffer> b_ce0_fp8 = mk(ce0_cnt);
        id<MTLBuffer> b_ce0_aq = mk(ce0_cnt * 4u);
        id<MTLBuffer> b_ce0_n = mk(16u);
        std::memcpy(b_ce0_in.contents, ce0_in.data(), ce0_cnt * 4u);
        *reinterpret_cast<uint32_t*>(b_ce0_n.contents) = ce0_cnt;

        // 2. Live P5 drop-q_beg h_val formula parity probe across 64K / 512K / 1M strata
        const uint32_t test_tt[3] = {1024u, 8192u, 16384u};
        const uint32_t test_strides[4] = {1u, 32u, 256u, 1024u};
        const uint32_t hv_cnt = 128u * 3u;
        id<MTLBuffer> b_st = mk(hv_cnt * 4u);
        id<MTLBuffer> b_stride = mk(hv_cnt * 4u);
        id<MTLBuffer> b_tt = mk(hv_cnt * 4u);
        id<MTLBuffer> b_hv = mk(hv_cnt * 4u);
        id<MTLBuffer> b_tile = mk(hv_cnt * 4u);
        id<MTLBuffer> b_hv_n = mk(16u);
        *reinterpret_cast<uint32_t*>(b_hv_n.contents) = hv_cnt;
        auto* st_p = reinterpret_cast<uint32_t*>(b_st.contents);
        auto* str_p = reinterpret_cast<uint32_t*>(b_stride.contents);
        auto* tt_p = reinterpret_cast<uint32_t*>(b_tt.contents);
        for (uint32_t i = 0u; i < hv_cnt; ++i) {
            const uint32_t tt = test_tt[i / 128u];
            const uint32_t stride = test_strides[i & 3u];
            const uint32_t max_st = std::max<uint32_t>(1u, (tt + stride - 1u) / stride);
            st_p[i] = i % max_st;
            str_p[i] = stride;
            tt_p[i] = tt;
        }

        // 3. Cold-SLC 96 MiB flush buffer
        const uint32_t slc_words = (96u << 20) / 4u;
        id<MTLBuffer> b_slc = mk(size_t(slc_words) * 4u);
        id<MTLBuffer> b_slc_n = mk(16u);
        id<MTLBuffer> b_slc_seed = mk(16u);
        *reinterpret_cast<uint32_t*>(b_slc_n.contents) = slc_words;

        // 4. Gate F2b vs 2-stage parity + tie-storm buffers (M up to 4096)
        constexpr uint32_t kD = 5120u;
        constexpr uint32_t kE = 384u;
        constexpr uint32_t kK = 6u;
        constexpr uint32_t kMaxM = 4096u;
        id<MTLBuffer> b_gx = mk(size_t(kMaxM) * kD * 2u);
        id<MTLBuffer> b_gw = mk(size_t(kE) * kD * 4u);
        id<MTLBuffer> b_gb = mk(size_t(kE) * 4u);
        id<MTLBuffer> b_gvl = mk(size_t(kE) * 4u);
        id<MTLBuffer> b_gim = mk(kMaxM);
        id<MTLBuffer> b_glog_ref = mk(size_t(kMaxM) * kE * 4u);
        id<MTLBuffer> b_glog_f2b = mk(size_t(kMaxM) * kE * 4u);
        id<MTLBuffer> b_done = mk(4096u);
        id<MTLBuffer> b_idx_ref = mk(size_t(kMaxM) * kK * 4u);
        id<MTLBuffer> b_wt_ref = mk(size_t(kMaxM) * kK * 4u);
        id<MTLBuffer> b_idx_f2b = mk(size_t(kMaxM) * kK * 4u);
        id<MTLBuffer> b_wt_f2b = mk(size_t(kMaxM) * kK * 4u);
        id<MTLBuffer> b_gp = mk(256u);

        std::mt19937 rng(0x51A7F2Bu);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        auto* gx = reinterpret_cast<uint16_t*>(b_gx.contents);
        auto* gw = reinterpret_cast<float*>(b_gw.contents);
        auto* gb = reinterpret_cast<float*>(b_gb.contents);
        auto* gvl = reinterpret_cast<float*>(b_gvl.contents);
        auto* gim = reinterpret_cast<uint8_t*>(b_gim.contents);
        for (size_t i = 0; i < size_t(kMaxM) * kD; ++i) gx[i] = f32_to_bf16((i % 17 == 0) ? 0.0f : dist(rng));
        for (size_t i = 0; i < size_t(kE) * kD; ++i) gw[i] = (i < 64u * kD) ? 0.0f : dist(rng) * 0.05f;
        for (uint32_t e = 0u; e < kE; ++e) {
            gb[e] = (e < 64u) ? 0.5f : dist(rng) * 0.1f; // tie-storm across first 64 experts!
            gvl[e] = gb[e] + ((e & 1u) ? 0.05f : -0.05f);
        }
        for (uint32_t r = 0u; r < kMaxM; ++r) gim[r] = uint8_t(r & 1u);

        // 5. mHC Better Wheel 1B BD=512 RM=32 vs BD=512 RM=64 parity + timing (plus CED BD=256 RM=32)
        constexpr uint32_t kMhcM = 256u;
        id<MTLBuffer> b_h_old = mk(size_t(kMhcM) * 4u * kD * 2u);
        id<MTLBuffer> b_sub_in = mk(size_t(kMhcM) * kD * 2u);
        id<MTLBuffer> b_post_in = mk(size_t(kMhcM) * 4u * 4u);
        id<MTLBuffer> b_comb_in = mk(size_t(kMhcM) * 16u * 4u);
        id<MTLBuffer> b_pre_in = mk(size_t(kMhcM) * 4u * 4u);
        id<MTLBuffer> b_fn_w = mk(size_t(24u) * 20480u * 4u);
        id<MTLBuffer> b_norm_w = mk(size_t(kD) * 2u);
        id<MTLBuffer> b_scale_w = mk(3u * 4u);
        id<MTLBuffer> b_base_w = mk(24u * 4u);
        id<MTLBuffer> b_h_new_a = mk(size_t(kMhcM) * 4u * kD * 2u);
        id<MTLBuffer> b_h_new_b = mk(size_t(kMhcM) * 4u * kD * 2u);
        id<MTLBuffer> b_pre_bf = mk(size_t(kMhcM) * kD * 2u);
        id<MTLBuffer> b_mhc_part = mk(size_t(kMhcM) * 160u * 26u * 4u);
        id<MTLBuffer> b_pre_o_a = mk(size_t(kMhcM) * 4u * 4u);
        id<MTLBuffer> b_pre_o_b = mk(size_t(kMhcM) * 4u * 4u);
        id<MTLBuffer> b_post_o_a = mk(size_t(kMhcM) * 4u * 4u);
        id<MTLBuffer> b_post_o_b = mk(size_t(kMhcM) * 4u * 4u);
        id<MTLBuffer> b_comb_o_a = mk(size_t(kMhcM) * 16u * 4u);
        id<MTLBuffer> b_comb_o_b = mk(size_t(kMhcM) * 16u * 4u);
        id<MTLBuffer> b_x_a = mk(size_t(kMhcM) * kD * 2u);
        id<MTLBuffer> b_x_b = mk(size_t(kMhcM) * kD * 2u);
        id<MTLBuffer> b_xq_a = mk(size_t(kMhcM) * kD * 2u);
        id<MTLBuffer> b_xq_b = mk(size_t(kMhcM) * kD * 2u);
        id<MTLBuffer> b_mp = mk(256u);

        // 6. Verify canonical Set 24 scratch plan (p4_splitk_pre_g 48 MiB, p4_splitk_idx_16m 16 MiB,
        //    p4_splitk_post_g 64 MiB, engram_splitk 18.75 MiB) via real compute_set24_graph_colored_plan().
        {
            const auto plan = v41::compute_set24_graph_colored_plan(
                4096u, 256u, kMaxRefPagesUpfront, /*split_p4_splitk=*/true);
            std::string perr;
            if (!plan.verify_zero_overlap(&perr)) {
                std::fprintf(stderr, "Set24 zero-overlap check failed: %s\n", perr.c_str());
                return 10;
            }
            const auto* s_pre = plan.find_slice("p4_splitk_pre_g");
            const auto* s_idx = plan.find_slice("p4_splitk_idx_16m");
            const auto* s_post = plan.find_slice("p4_splitk_post_g");
            const auto* s_en = plan.find_slice("engram_splitk");
            if (!s_pre || !s_idx || !s_post || !s_en) {
                std::fprintf(stderr, "Set24 missing splitk slice(s)\n");
                return 10;
            }
            if (s_pre->bytes != (48ULL << 20) || s_idx->bytes != (16ULL << 20) ||
                s_post->bytes != (64ULL << 20) || s_en->bytes != 19660800ULL) {
                std::fprintf(stderr, "Set24 unexpected splitk sizes: pre=%llu idx=%llu post=%llu engram=%llu\n",
                             (unsigned long long)s_pre->bytes, (unsigned long long)s_idx->bytes,
                             (unsigned long long)s_post->bytes, (unsigned long long)s_en->bytes);
                return 10;
            }
            auto disjoint = [](const v41::Set24BufferSlice* a, const v41::Set24BufferSlice* b) {
                return (a->offset + a->bytes <= b->offset) || (b->offset + b->bytes <= a->offset);
            };
            if (!disjoint(s_pre, s_idx)) {
                std::fprintf(stderr, "Set24 p4_splitk_pre_g and p4_splitk_idx_16m overlap\n");
                return 11;
            }
            std::printf("set24_splitk_ok pre=[%llu,%llu) idx=[%llu,%llu) post=[%llu,%llu) engram=[%llu,%llu) algo=%s\n",
                        (unsigned long long)s_pre->offset, (unsigned long long)(s_pre->offset + s_pre->bytes),
                        (unsigned long long)s_idx->offset, (unsigned long long)(s_idx->offset + s_idx->bytes),
                        (unsigned long long)s_post->offset, (unsigned long long)(s_post->offset + s_post->bytes),
                        (unsigned long long)s_en->offset, (unsigned long long)(s_en->offset + s_en->bytes),
                        plan.best_algorithm.c_str());
        }

        [rs commit];
        [q4 addResidencySet:rs];

        // Fill mHC buffers deterministically
        for (size_t i = 0; i < size_t(kMhcM) * 4u * kD; ++i)
            reinterpret_cast<uint16_t*>(b_h_old.contents)[i] = f32_to_bf16(dist(rng) * 0.5f);
        for (size_t i = 0; i < size_t(kMhcM) * kD; ++i) {
            reinterpret_cast<uint16_t*>(b_sub_in.contents)[i] = f32_to_bf16(dist(rng) * 0.5f);
            if (i < kD) reinterpret_cast<uint16_t*>(b_norm_w.contents)[i] = f32_to_bf16(1.0f);
        }
        for (uint32_t i = 0u; i < kMhcM * 4u; ++i) {
            reinterpret_cast<float*>(b_post_in.contents)[i] = 0.25f;
            reinterpret_cast<float*>(b_pre_in.contents)[i] = 0.25f;
        }
        for (uint32_t i = 0u; i < kMhcM * 16u; ++i)
            reinterpret_cast<float*>(b_comb_in.contents)[i] = ((i % 5u) == 0u) ? 1.0f : 0.0f;
        for (uint32_t i = 0u; i < 3u; ++i) reinterpret_cast<float*>(b_scale_w.contents)[i] = 0.01f;
        for (uint32_t i = 0u; i < 24u; ++i) reinterpret_cast<float*>(b_base_w.contents)[i] = 0.0f;
        for (size_t i = 0; i < size_t(24u) * 20480u; ++i)
            reinterpret_cast<float*>(b_fn_w.contents)[i] = dist(rng) * 0.002f;

        // Execute probe 1: ce==127, ce==0, & p5 h_val
        [alloc reset];
        [cb4 beginCommandBufferWithAllocator:alloc];
        id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
        [enc setArgumentTable:at];
        [at setAddress:b_ce_in.gpuAddress atIndex:0];
        [at setAddress:b_ce_fp8.gpuAddress atIndex:1];
        [at setAddress:b_ce_aq.gpuAddress atIndex:2];
        [at setAddress:b_ce_n.gpuAddress atIndex:3];
        [enc setComputePipelineState:pso_ce127];
        [enc dispatchThreadgroups:MTLSizeMake((ce_cnt + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [at setAddress:b_ce0_in.gpuAddress atIndex:0];
        [at setAddress:b_ce0_fp8.gpuAddress atIndex:1];
        [at setAddress:b_ce0_aq.gpuAddress atIndex:2];
        [at setAddress:b_ce0_n.gpuAddress atIndex:3];
        [enc setComputePipelineState:pso_ce0];
        [enc dispatchThreadgroups:MTLSizeMake((ce0_cnt + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [at setAddress:b_st.gpuAddress atIndex:0];
        [at setAddress:b_stride.gpuAddress atIndex:1];
        [at setAddress:b_tt.gpuAddress atIndex:2];
        [at setAddress:b_hv.gpuAddress atIndex:3];
        [at setAddress:b_tile.gpuAddress atIndex:4];
        [at setAddress:b_hv_n.gpuAddress atIndex:5];
        [enc setComputePipelineState:pso_hval];
        [enc dispatchThreadgroups:MTLSizeMake((hv_cnt + 63u) / 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        if (!submit_and_wait(q4, cb4, ev, ev_val)) {
            std::fprintf(stderr, "ce127/ce0/hval GPU timeout\n");
            return 12;
        }
        const auto* got_fp8 = reinterpret_cast<const uint8_t*>(b_ce_fp8.contents);
        const auto* got_aq = reinterpret_cast<const float*>(b_ce_aq.contents);
        int ce_fails = 0;
        for (uint32_t i = 0u; i < ce_cnt; ++i) {
            if (got_fp8[i] != ce_exp[i]) ++ce_fails;
            if (i < idx_neg0 && f2u(got_aq[i]) != f2u(ce_in[i])) ++ce_fails;
        }
        // Per v41_ocp_mx_common.h:16-19,135,154:
        //   - v41_f32_to_fp8_e4m3fn(-0.0f, 127) preserves sign bit -> 0x80u (checked above in ce_exp).
        //   - v41_round_e4m3_act_quant_exp(-0.0f, 127, sc_f) uses metal::sign() -> +0.0f (0x00000000u).
        if (f2u(got_aq[idx_neg0]) != 0u || !std::isnan(got_aq[idx_pnan]) || !std::isnan(got_aq[idx_nnan])) ++ce_fails;
        const auto* got_fp8_0 = reinterpret_cast<const uint8_t*>(b_ce0_fp8.contents);
        const auto* got_aq_0 = reinterpret_cast<const float*>(b_ce0_aq.contents);
        int ce0_fails = 0;
        for (uint32_t i = 0u; i < ce0_cnt; ++i) {
            if (got_fp8_0[i] != ce0_exp[i] || f2u(got_aq_0[i]) != f2u(ce0_in[i])) ++ce0_fails;
        }
        int hv_fails = 0;
        const auto* got_hv = reinterpret_cast<const uint32_t*>(b_hv.contents);
        const auto* got_tile = reinterpret_cast<const uint32_t*>(b_tile.contents);
        for (uint32_t i = 0u; i < hv_cnt; ++i) {
            const uint32_t exp_h = (str_p[i] > 1u) ? ((st_p[i] * 2654435761u) % str_p[i]) : 0u;
            const uint32_t exp_t = std::min<uint32_t>(tt_p[i] - 1u, st_p[i] * str_p[i] + exp_h);
            const uint32_t base_t = st_p[i] * str_p[i];
            if (got_hv[i] != exp_h || got_hv[i] >= str_p[i] ||
                got_tile[i] != exp_t || got_tile[i] < base_t || got_tile[i] >= tt_p[i]) {
                ++hv_fails;
            }
        }
        std::printf("ce127_tested=%u ce127_gpu_fails=%d ce0_tested=%u ce0_gpu_fails=%d p5_hval_tested=%u p5_hval_gpu_fails=%d\n",
                    ce127_tested, ce_fails, ce0_cnt, ce0_fails, hv_cnt, hv_fails);
        if (ce_fails != 0 || ce0_fails != 0 || hv_fails != 0) return 13;

        // Execute probe 3: Gate F2b vs 2-stage parity (tie storms) + fallback checks
        for (uint32_t m : {1u, 16u, 32u, 192u, 256u, 4096u}) {
            P8GateParams gp{};
            gp.m_rows = m; gp.d_dim = kD; gp.n_experts = kE; gp.topk = kK;
            gp.score_func = 1u; gp.norm_topk_prob = 1u; gp.has_vl_bias = 1u;
            gp.gate_temp = 1.0f; gp.route_scale = 2.5f; gp.norm_eps = 1e-20f;
            std::memcpy(b_gp.contents, &gp, sizeof(gp));
            std::memset(b_done.contents, 0, b_done.length);

            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            const bool ok_ref = disp.encode_gate_fp32_mtl4(
                enc, at, gp, b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, b_gvl.gpuAddress,
                b_gim.gpuAddress, b_glog_ref.gpuAddress, b_idx_ref.gpuAddress, b_wt_ref.gpuAddress, b_gp.gpuAddress);
            [enc endEncoding];
            if (!ok_ref || !submit_and_wait(q4, cb4, ev, ev_val)) return 14;

            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            const uint32_t f2b_d = disp.encode_gate_f2b_mtl4(
                enc, at, gp, b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, b_gvl.gpuAddress,
                b_gim.gpuAddress, b_glog_f2b.gpuAddress, b_done.gpuAddress,
                b_idx_f2b.gpuAddress, b_wt_f2b.gpuAddress, b_gp.gpuAddress, false);
            [enc endEncoding];
            if (f2b_d != 1u || !submit_and_wait(q4, cb4, ev, ev_val)) return 15;

            int g_fails = 0;
            const auto* ir = reinterpret_cast<const int32_t*>(b_idx_ref.contents);
            const auto* i2 = reinterpret_cast<const int32_t*>(b_idx_f2b.contents);
            const auto* wr = reinterpret_cast<const float*>(b_wt_ref.contents);
            const auto* w2 = reinterpret_cast<const float*>(b_wt_f2b.contents);
            for (uint32_t j = 0u; j < m * kK; ++j) {
                if (ir[j] != i2[j] || f2u(wr[j]) != f2u(w2[j])) ++g_fails;
            }
            std::printf("f2b_M=%u dispatches=%u mismatches=%d\n", m, f2b_d, g_fails);
            if (g_fails != 0) return 16;

            // Also verify ced_exact_invariance=true uniform BM=32/BN=32 F2b wedge parity
            std::memset(b_done.contents, 0, b_done.length);
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            const uint32_t f2b_ced_d = disp.encode_gate_f2b_mtl4(
                enc, at, gp, b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, b_gvl.gpuAddress,
                b_gim.gpuAddress, b_glog_f2b.gpuAddress, b_done.gpuAddress,
                b_idx_f2b.gpuAddress, b_wt_f2b.gpuAddress, b_gp.gpuAddress, true);
            [enc endEncoding];
            if (f2b_ced_d != 1u || !submit_and_wait(q4, cb4, ev, ev_val)) return 15;
            int g_ced_fails = 0;
            for (uint32_t j = 0u; j < m * kK; ++j) {
                if (ir[j] != i2[j] || f2u(wr[j]) != f2u(w2[j])) ++g_ced_fails;
            }
            std::printf("f2b_ced_M=%u dispatches=%u mismatches=%d\n", m, f2b_ced_d, g_ced_fails);
            if (g_ced_fails != 0) return 16;
        }

        // Verify 40 chained F2b dispatches at M=192 with real-model score_func=2 (sqrtsoftplus)
        // in ONE MTL4 encoder with NO CPU memset on done between dispatches (coherency check).
        {
            P8GateParams gp_ssp{};
            gp_ssp.m_rows = 192u; gp_ssp.d_dim = kD; gp_ssp.n_experts = kE; gp_ssp.topk = kK;
            gp_ssp.score_func = 2u; gp_ssp.norm_topk_prob = 1u; gp_ssp.has_vl_bias = 0u;
            gp_ssp.gate_temp = 1.0f; gp_ssp.route_scale = 1.5f; gp_ssp.norm_eps = 1e-20f;
            std::memcpy(b_gp.contents, &gp_ssp, sizeof(gp_ssp));
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            const bool ok_ref = disp.encode_gate_fp32_mtl4(
                enc, at, gp_ssp, b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, b_gvl.gpuAddress,
                b_gim.gpuAddress, b_glog_ref.gpuAddress, b_idx_ref.gpuAddress, b_wt_ref.gpuAddress, b_gp.gpuAddress);
            [enc endEncoding];
            if (!ok_ref || !submit_and_wait(q4, cb4, ev, ev_val)) return 14;

            std::memset(b_done.contents, 0, b_done.length);
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            for (int iter = 0; iter < 40; ++iter) {
                const uint32_t d = disp.encode_gate_f2b_mtl4(
                    enc, at, gp_ssp, b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, b_gvl.gpuAddress,
                    b_gim.gpuAddress, b_glog_f2b.gpuAddress, b_done.gpuAddress,
                    b_idx_f2b.gpuAddress, b_wt_f2b.gpuAddress, b_gp.gpuAddress, false);
                if (d != 1u) return 15;
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [enc endEncoding];
            if (!submit_and_wait(q4, cb4, ev, ev_val)) return 15;

            int ssp_fails = 0;
            const auto* ir = reinterpret_cast<const int32_t*>(b_idx_ref.contents);
            const auto* i2 = reinterpret_cast<const int32_t*>(b_idx_f2b.contents);
            const auto* wr = reinterpret_cast<const float*>(b_wt_ref.contents);
            const auto* w2 = reinterpret_cast<const float*>(b_wt_f2b.contents);
            for (uint32_t j = 0u; j < 192u * kK; ++j) {
                if (ir[j] != i2[j] || f2u(wr[j]) != f2u(w2[j])) ++ssp_fails;
            }
            int done_nonzero = 0;
            const auto* dv = reinterpret_cast<const uint32_t*>(b_done.contents);
            for (uint32_t j = 0u; j < 1024u; ++j) {
                if (dv[j] != 0u) ++done_nonzero;
            }
            std::printf("f2b_ssp_40L_M=192 mismatches=%d done_nonzero=%d\n", ssp_fails, done_nonzero);
            if (ssp_fails != 0 || done_nonzero != 0) return 16;
        }

        // Verify f2b_tiles > 1024u fallback (returns 2u), ced_exact unaligned d_dim fail-closed (returns 0u),
        // and unaligned d_dim fail-closed in stage A (returns false)
        {
            P8GateParams bad_d{};
            bad_d.m_rows = 64u; bad_d.d_dim = 5118u; bad_d.n_experts = kE; bad_d.topk = kK;
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            const bool rejected = !disp.encode_gate_stage_a_mtl4(
                enc, at, bad_d, b_gx.gpuAddress, b_gw.gpuAddress, b_glog_ref.gpuAddress, b_gp.gpuAddress);
            [enc endEncoding];
            [cb4 endCommandBuffer];
            if (!rejected) {
                std::fprintf(stderr, "encode_gate_stage_a_mtl4 failed to reject unaligned d_dim\n");
                return 17;
            }
            P8GateParams bad_ced_d{};
            bad_ced_d.m_rows = 16u; bad_ced_d.d_dim = 5116u; bad_ced_d.n_experts = kE; bad_ced_d.topk = kK;
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            const uint32_t ced_rej = disp.encode_gate_f2b_mtl4(
                enc, at, bad_ced_d, b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, b_gvl.gpuAddress,
                b_gim.gpuAddress, b_glog_f2b.gpuAddress, b_done.gpuAddress,
                b_idx_f2b.gpuAddress, b_wt_f2b.gpuAddress, b_gp.gpuAddress, true);
            [enc endEncoding];
            [cb4 endCommandBuffer];
            if (ced_rej != 0u) {
                std::fprintf(stderr, "encode_gate_f2b_mtl4 must fail closed (0u) for ced_exact + unaligned d_dim, got %u\n", ced_rej);
                return 17;
            }
            P8GateParams huge_m{};
            huge_m.m_rows = 32769u; huge_m.d_dim = kD; huge_m.n_experts = kE; huge_m.topk = kK;
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            enc = [cb4 computeCommandEncoder];
            const uint32_t fb = disp.encode_gate_f2b_mtl4(
                enc, at, huge_m, b_gx.gpuAddress, b_gw.gpuAddress, b_gb.gpuAddress, b_gvl.gpuAddress,
                b_gim.gpuAddress, b_glog_f2b.gpuAddress, b_done.gpuAddress,
                b_idx_f2b.gpuAddress, b_wt_f2b.gpuAddress, b_gp.gpuAddress, false);
            [enc endEncoding];
            [cb4 endCommandBuffer];
            if (fb != 2u) {
                std::fprintf(stderr, "encode_gate_f2b_mtl4 expected fallback 2u for huge M, got %u\n", fb);
                return 18;
            }
        }

        // Execute probe 2: mHC Better Wheel 1B BD=512 RM=32 vs BD=512 RM=64 parity & cold-SLC randomized A/B
        auto flush_slc = [&](uint32_t seed) -> bool {
            *reinterpret_cast<uint32_t*>(b_slc_seed.contents) = seed;
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> e2 = [cb4 computeCommandEncoder];
            [e2 setArgumentTable:at];
            [at setAddress:b_slc.gpuAddress atIndex:0];
            [at setAddress:b_slc_n.gpuAddress atIndex:1];
            [at setAddress:b_slc_seed.gpuAddress atIndex:2];
            [e2 setComputePipelineState:pso_flush];
            [e2 dispatchThreadgroups:MTLSizeMake((slc_words + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e2 endEncoding];
            return submit_and_wait(q4, cb4, ev, ev_val);
        };
        for (uint32_t m : {192u, 256u}) {
            auto r_new = v41::p8::select_mhc_regime(m, true, 5u, true, false, false);
            auto r_old = r_new;
            r_old.bd = 512u; r_old.rm_step = 64u; r_old.n_tiles = kD / 512u;
            if (r_new.bd != 512u || r_new.rm_step != 32u) return 19;

            double sum_new_ms = 0.0, sum_old_ms = 0.0;
            constexpr int kReps = 5;
            std::vector<int> order;
            for (int r = 0; r < kReps; ++r) { order.push_back(0); order.push_back(1); }
            std::shuffle(order.begin(), order.end(), rng);
            uint32_t seed = 1u;
            for (int arm : order) {
                if (!flush_slc(seed++)) return 20;
                const auto& reg = (arm == 0) ? r_new : r_old;
                P8MhcParams mp{};
                mp.m_rows = m; mp.d_dim = kD; mp.n_tiles = reg.n_tiles;
                mp.sinkhorn_iters = 20u; mp.norm_eps = 1e-20f; mp.hc_eps = 1e-6f;
                mp.flags = (reg.post ? 1u : 0u) | (reg.need_x ? 2u : 0u);
                std::memcpy(b_mp.contents, &mp, sizeof(mp));
                auto t0 = std::chrono::steady_clock::now();
                [alloc reset];
                [cb4 beginCommandBufferWithAllocator:alloc];
                id<MTL4ComputeCommandEncoder> e2 = [cb4 computeCommandEncoder];
                const bool ok = disp.encode_mhc_fused_mtl4(
                    e2, at, reg, m,
                    b_h_old.gpuAddress, b_sub_in.gpuAddress, b_post_in.gpuAddress, b_comb_in.gpuAddress, b_pre_in.gpuAddress,
                    b_fn_w.gpuAddress, b_norm_w.gpuAddress, b_scale_w.gpuAddress, b_base_w.gpuAddress,
                    (arm == 0 ? b_h_new_a : b_h_new_b).gpuAddress,
                    b_pre_bf.gpuAddress, b_mhc_part.gpuAddress,
                    (arm == 0 ? b_pre_o_a : b_pre_o_b).gpuAddress,
                    (arm == 0 ? b_post_o_a : b_post_o_b).gpuAddress,
                    (arm == 0 ? b_comb_o_a : b_comb_o_b).gpuAddress,
                    (arm == 0 ? b_x_a : b_x_b).gpuAddress,
                    (arm == 0 ? b_xq_a : b_xq_b).gpuAddress,
                    b_mp.gpuAddress);
                [e2 endEncoding];
                if (!ok || !submit_and_wait(q4, cb4, ev, ev_val)) return 21;
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (arm == 0) sum_new_ms += ms; else sum_old_ms += ms;
            }
            float pre_diff = 0.0f, post_diff = 0.0f, comb_diff = 0.0f;
            const auto* ha = reinterpret_cast<const float*>(b_pre_o_a.contents);
            const auto* hb = reinterpret_cast<const float*>(b_pre_o_b.contents);
            const auto* pa = reinterpret_cast<const float*>(b_post_o_a.contents);
            const auto* pb = reinterpret_cast<const float*>(b_post_o_b.contents);
            const auto* ca = reinterpret_cast<const float*>(b_comb_o_a.contents);
            const auto* cb = reinterpret_cast<const float*>(b_comb_o_b.contents);
            for (uint32_t i = 0u; i < m * 4u; ++i) {
                pre_diff = std::max(pre_diff, std::fabs(ha[i] - hb[i]));
                post_diff = std::max(post_diff, std::fabs(pa[i] - pb[i]));
            }
            for (uint32_t i = 0u; i < m * 16u; ++i) comb_diff = std::max(comb_diff, std::fabs(ca[i] - cb[i]));
            const int h_mm = std::memcmp(b_h_new_a.contents, b_h_new_b.contents, size_t(m) * 4u * kD * 2u);
            const int pre_mm = std::memcmp(b_pre_o_a.contents, b_pre_o_b.contents, size_t(m) * 4u * 4u);
            const int post_mm = std::memcmp(b_post_o_a.contents, b_post_o_b.contents, size_t(m) * 4u * 4u);
            const int comb_mm = std::memcmp(b_comb_o_a.contents, b_comb_o_b.contents, size_t(m) * 16u * 4u);
            const int x_mm = std::memcmp(b_x_a.contents, b_x_b.contents, size_t(m) * kD * 2u);
            const int xq_mm = std::memcmp(b_xq_a.contents, b_xq_b.contents, size_t(m) * kD * 2u);
            const double mean_new_ms = sum_new_ms / kReps;
            const double mean_old_ms = sum_old_ms / kReps;
            std::printf("mhc_M=%u bd512_rm32_ms=%.3f bd512_rm64_ms=%.3f pre=%.3e post=%.3e comb=%.3e bitdiff(hn,pre,post,comb,x,xq)=%d,%d,%d,%d,%d,%d\n",
                        m, mean_new_ms, mean_old_ms, pre_diff, post_diff, comb_diff, h_mm, pre_mm, post_mm, comb_mm, x_mm, xq_mm);
            if (!(std::isfinite(mean_new_ms) && mean_new_ms > 0.0 &&
                  std::isfinite(mean_old_ms) && mean_old_ms > 0.0)) return 22;
            if (!(h_mm == 0 && pre_mm == 0 && post_mm == 0 && comb_mm == 0 && x_mm == 0 && xq_mm == 0)) return 22;

            // Also execute CED exact invariance regime (BD=256, RM=32) and verify finite zero-NaN outputs.
            const auto r_ced = v41::p8::select_mhc_regime(m, true, 5u, true, false, true);
            if (r_ced.bd != 256u || r_ced.rm_step != 32u || r_ced.n_tiles != kD / 256u) return 23;
            P8MhcParams mp_ced{};
            mp_ced.m_rows = m; mp_ced.d_dim = kD; mp_ced.n_tiles = r_ced.n_tiles;
            mp_ced.sinkhorn_iters = 20u; mp_ced.norm_eps = 1e-20f; mp_ced.hc_eps = 1e-6f;
            mp_ced.flags = (r_ced.post ? 1u : 0u) | (r_ced.need_x ? 2u : 0u);
            std::memcpy(b_mp.contents, &mp_ced, sizeof(mp_ced));
            [alloc reset];
            [cb4 beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> e_ced = [cb4 computeCommandEncoder];
            const bool ok_ced = disp.encode_mhc_fused_mtl4(
                e_ced, at, r_ced, m,
                b_h_old.gpuAddress, b_sub_in.gpuAddress, b_post_in.gpuAddress, b_comb_in.gpuAddress, b_pre_in.gpuAddress,
                b_fn_w.gpuAddress, b_norm_w.gpuAddress, b_scale_w.gpuAddress, b_base_w.gpuAddress,
                b_h_new_b.gpuAddress, b_pre_bf.gpuAddress, b_mhc_part.gpuAddress,
                b_pre_o_b.gpuAddress, b_post_o_b.gpuAddress, b_comb_o_b.gpuAddress,
                b_x_b.gpuAddress, b_xq_b.gpuAddress, b_mp.gpuAddress);
            [e_ced endEncoding];
            if (!ok_ced || !submit_and_wait(q4, cb4, ev, ev_val)) return 21;
            int ced_nonfinite = 0;
            for (uint32_t i = 0u; i < m * 4u; ++i) {
                if (!std::isfinite(hb[i]) || !std::isfinite(pb[i])) ++ced_nonfinite;
            }
            for (uint32_t i = 0u; i < m * 16u; ++i) {
                if (!std::isfinite(cb[i])) ++ced_nonfinite;
            }
            if (ced_nonfinite != 0) return 22;
            std::printf("mhc_ced_bd256_rm32_M=%u nonfinite=%d\n", m, ced_nonfinite);
        }

        // Verify ABI constants & CED exact invariance regimes for P3, mHC, & Dense
        if (kP3FlagForceNaxNoMr4 != 8u) return 23;
        for (uint32_t cm : {1u, 16u, 192u, 256u, 4096u}) {
            auto cr = v41::p8::select_mhc_regime(cm, true, 5u, true, false, true);
            if (cr.bd != 256u || cr.n_tiles != kD / 256u) return 23;
        }
        auto dp = omlx::v41::p4::select_dense_regime(omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU, 192u, 2304u, 5120u, true);
        if (dp.bm != 64u || dp.sk != 1u) return 24;
        // Verify kSharedW13SwiGLU 2*N1 Split-K bound against 48 MiB slice & kIndexerWqB against 16 MiB slice
        auto dp_sk = omlx::v41::p4::select_dense_regime(omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU, 192u, 2304u, 5120u, false);
        if (dp_sk.sk > 1u && dp_sk.bm > 0u) {
            const uint64_t mp = ((192ULL + dp_sk.bm - 1ULL) / dp_sk.bm) * dp_sk.bm;
            const uint64_t need = uint64_t(dp_sk.sk) * mp * (2304ULL * 2ULL) * 4ULL;
            if (need > (48ULL << 20)) return 25;
        }
        auto ix_sk = omlx::v41::p4::select_dense_regime(omlx::v41::p4::DenseOpKind::kIndexerWqB, 192u, 4096u, 1280u, false);
        if (ix_sk.sk > 1u && ix_sk.bm > 0u) {
            const uint64_t mp = ((192ULL + ix_sk.bm - 1ULL) / ix_sk.bm) * ix_sk.bm;
            const uint64_t need = uint64_t(ix_sk.sk) * mp * 4096ULL * 4ULL;
            if (need > (16ULL << 20)) return 26;
        }

        [q4 removeResidencySet:rs];
        std::printf("NP5_GPU_FIFO_ALL_PASS\n");
        return 0;
    }
}
"""


def _read_vm_stat() -> dict[str, int]:
    ps = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.pagesize"], text=True).strip())
    out = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    vals: dict[str, int] = {"page_size": ps}
    for line in out.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\.$", line.strip())
        if m:
            vals[m.group(1).strip()] = int(m.group(2))
    return vals


def _find_metal_bin() -> pathlib.Path:
    out = subprocess.check_output(["/usr/bin/xcodebuild", "-showComponent", "MetalToolchain"], text=True)
    m = re.search(r"Toolchain Search Path:\s*(.+)", out)
    if m is not None:
        base = pathlib.Path(m.group(1).strip())
        for cand in (base / "Metal.xctoolchain" / "usr" / "bin", base / "usr" / "bin"):
            if (cand / "metal").is_file():
                return cand
    m2 = re.search(r"Toolchain Path:\s*(.+)", out)
    if m2 is not None:
        cand = pathlib.Path(m2.group(1).strip()) / "usr" / "bin"
        if (cand / "metal").is_file():
            return cand
    raise RuntimeError(f"MetalToolchain bin dir not found:\n{out}")


def test_np5_gpu_fifo_full_suite() -> None:
    """Execute full live NP-5 GPU FIFO suite (requires granted M5 Ultra hardware slot)."""
    assert MODEL_DIR.exists(), f"Missing real model dir: {MODEL_DIR}"
    sdk_path = _macos_sdk_path()
    metal_bin = _find_metal_bin()
    vm0 = _read_vm_stat()

    p3_src = (SHADERS_DIR / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    assert "kP3FlagForceNaxNoMr4" in p3_src and "allow_mr4" in p3_src

    with tempfile.TemporaryDirectory(prefix="np5_gpu_fifo_") as td:
        tdir = pathlib.Path(td)
        probe_metal = tdir / "np5_probe.metal"
        probe_air = tdir / "np5_probe.air"
        probe_lib = tdir / "np5_probe.metallib"
        harness_mm = tdir / "np5_gpu_harness.mm"
        harness_bin = tdir / "np5_gpu_harness"
        probe_metal.write_text(NP5_CE127_AND_HVAL_METAL, encoding="utf-8")
        harness_mm.write_text(NP5_GPU_HARNESS_MM, encoding="utf-8")

        metal_flags = [
            str(metal_bin / "metal"),
            "-isysroot",
            str(sdk_path),
            "-std=metal4.1",
            "-fmetal-math-mode=safe",
            "-mmacos-version-min=27.0",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(INCLUDE_DIR),
        ]
        subprocess.run([*metal_flags, "-c", str(probe_metal), "-o", str(probe_air)], check=True)
        for shader_name in (
            "p5_indexer_w0p1v2.metal",
            "p3_moe_c4_b2_nax.metal",
            "p1_barriers_common.metal",
        ):
            subprocess.run(
                [
                    *metal_flags,
                    "-c",
                    str(SHADERS_DIR / shader_name),
                    "-o",
                    str(tdir / f"{shader_name}.air"),
                ],
                check=True,
            )
        subprocess.run([str(metal_bin / "metallib"), str(probe_air), "-o", str(probe_lib)], check=True)
        subprocess.run(
            [
                "/usr/bin/clang++",
                "-isysroot",
                str(sdk_path),
                "-mmacosx-version-min=27.0",
                "-std=c++20",
                "-ObjC++",
                "-fobjc-arc",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(NATIVE_ROOT),
                str(harness_mm),
                str(NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm"),
                str(NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm"),
                str(NATIVE_ROOT / "runtime" / "step_dispatcher.mm"),
                str(NATIVE_ROOT / "runtime" / "metal41_runtime.mm"),
                str(NATIVE_ROOT / "runtime" / "residency_arena.mm"),
                str(NATIVE_ROOT / "runtime" / "mmap_arena_loader.mm"),
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                "-o",
                str(harness_bin),
            ],
            check=True,
        )

        env = os.environ.copy()
        run = subprocess.run(
            [str(harness_bin), str(SHADERS_DIR / "p8_mhc_gate_w0p3v2.metal"), str(probe_lib)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run.returncode == 0, f"NP-5 GPU harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        assert "NP5_GPU_FIFO_ALL_PASS" in run.stdout

    # AGX3 stack_bytes == 0 verification (preserve tracked APPLEGPU_NT_REPORT.md cleanly)
    report_path = REPO_ROOT / "formal/silicon/APPLEGPU_NT_REPORT.md"
    orig_report = report_path.read_bytes() if report_path.exists() else None
    try:
        agx = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "formal/silicon/check_applegpu_nt.py"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        if orig_report is not None:
            report_path.write_bytes(orig_report)
    assert agx.returncode == 0, f"AGX3 zero-spill check failed:\n{agx.stdout}\n{agx.stderr}"

    vm1 = _read_vm_stat()
    ps = vm0["page_size"]
    pageouts_delta = vm1.get("Pageouts", 0) - vm0.get("Pageouts", 0)
    swapouts_delta = vm1.get("Swapouts", 0) - vm0.get("Swapouts", 0)
    comp0 = vm0.get("Pages occupied by compressor", 0) * ps
    comp1 = vm1.get("Pages occupied by compressor", 0) * ps
    assert pageouts_delta == 0, f"Unexpected pageouts_delta={pageouts_delta}"
    assert swapouts_delta == 0, f"Unexpected swapouts_delta={swapouts_delta}"
    assert (comp1 - comp0) <= (2 * (1 << 30)), f"Compressor delta exceeded 2 GiB: {comp1 - comp0}"
    assert comp1 <= (16 * (1 << 30)), f"Compressor absolute exceeded 16 GiB: {comp1}"
