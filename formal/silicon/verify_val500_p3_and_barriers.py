#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone Silicon Verification Wheel: Real Corpus val500 Pillar 3 MoE & Pillar 1 160-TG Barriers.

Verifies two critical v3 silicon gates on Apple M5 Ultra:
  (a) Real Corpus (`/Users/omlx/dsp41-dspine/dsp41_regen_val500.jsonl`) B=256 diverse token
      distribution & U≈252 routing skew executed directly on REAL 384-expert checkpoint weights
      through Pillar 3's production `omlx::v41::moe::MoeDispatcher::encode_batched` (Metal 4.1):
        - BOTH `C4` ([113..128], 0 OOR) and `B2` ({119..122}+PostDelta CSR) <= 230.0 ms (40L gate)
        - `C4` vs `B2` exact `0` BF16 bit diffs (0 / 1,310,720) & 100% finite outputs
        - Also cross-checks exact U=252 (`alpha=1.12`) via `v41_p3_bench_zipfian`.
  (b) Pillar 1 `160`-TG `coherent(device)` persistent cross-die barrier integrity via
      `DeepSeekV41Metal41Engine.runtime.benchmark_coherent_barriers`:
        - 161-TG hard ABI guard rejection (`ok=False`)
        - 160-TG cross-die exactness: `4096/4096` exact (`cross_die_exact=True`)
        - Latency bar: `<= 1.65 us/step` (tightened RT2 silicon gate).

Run serialized on M5 Ultra silicon wrapped in the cross-session GPU mutex:
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh v41-val500-p3-barriers -- \\
      /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python3 -u \\
      formal/silicon/verify_val500_p3_and_barriers.py
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

CORPUS_PATH = Path("/Users/omlx/dsp41-dspine/dsp41_regen_val500.jsonl")
MODEL_PATH = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
DEFAULT_OUT_JSON = Path("/tmp/v41_val500_p3_and_barriers.json")

K_DIM = 5120
K_INTER = 2304
K_TOPK = 6
K_NUM_EXPERTS = 384
K_C4_BASE = 113
P3_40L_GATE_MS = 230.0
P1_BARRIER_US_GATE = 1.65


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================
# Standalone ObjC++ Shim Linking Directly Against Production MoeDispatcher
# (Zero edits to repo C++/Metal files; uses StorageModePrivate + P0 warmups)
# ============================================================================

_SHIM_MM_SOURCE = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "moe_dispatch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct Val500EvalResultC {
    double   c4_med_1l_ms;
    double   c4_min_1l_ms;
    double   c4_med_40l_ms;
    double   c4_min_40l_ms;
    double   c4_effective_gbps;
    double   b2_med_1l_ms;
    double   b2_min_1l_ms;
    double   b2_med_40l_ms;
    double   b2_min_40l_ms;
    double   b2_effective_gbps;
    uint64_t c4_vs_b2_bit_diffs;
    uint64_t c4_nonfinite_count;
    uint64_t b2_nonfinite_count;
    uint32_t unique_experts;
    uint32_t status;
};

struct Val500P3Handle {
    id<MTLDevice>            device    = nil;
    id<MTLCommandQueue>      q3        = nil;
    id<MTL4CommandQueue>     q4        = nil;
    id<MTL4CommandBuffer>    cb4       = nil;
    id<MTL4CommandAllocator> alloc4    = nil;
    id<MTL4ArgumentTable>    arg_table = nil;
    omlx::v41::moe::MoeDispatcher dispatcher;

    id<MTLBuffer> bW13C4 = nil;
    id<MTLBuffer> bW2C4  = nil;
    id<MTLBuffer> bW13B2 = nil;
    id<MTLBuffer> bW2B2  = nil;
    id<MTLBuffer> bC13B2 = nil;
    id<MTLBuffer> bC2B2  = nil;

    uint64_t c4_oor_w13 = 0;
    uint64_t c4_oor_w2  = 0;
    uint64_t b2_esc_w13 = 0;
    uint64_t b2_esc_w2  = 0;
    size_t   w13_c4_bytes = 0;
    size_t   w2_c4_bytes  = 0;
    size_t   w13_b2_bytes = 0;
    size_t   w2_b2_bytes  = 0;
};

namespace {

double commit_wait(Val500P3Handle* h, bool& had_error) {
    __block double gpu_ms = 0.0;
    __block bool cb_err = false;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTL4CommitOptions* co = [MTL4CommitOptions new];
    [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (fb.error) {
            cb_err = true;
            std::fprintf(stderr, "[val500_p3] MTL4 commit error: %s\n",
                         fb.error.localizedDescription.UTF8String);
        }
        gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> cbs[1] = {h->cb4};
    [h->q4 commit:cbs count:1 options:co];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    if (cb_err || !(gpu_ms > 0.0)) had_error = true;
    return gpu_ms;
}

inline bool bf16_is_finite(uint16_t u) {
    return ((u & 0x7F80u) != 0x7F80u);
}

struct LocalScratch {
    id<MTLBuffer> bXSort   = nil;
    id<MTLBuffer> bHq      = nil;
    id<MTLBuffer> bYSort   = nil;
    id<MTLBuffer> bCounts  = nil;
    id<MTLBuffer> bOffsets = nil;
    id<MTLBuffer> bCursor  = nil;
    id<MTLBuffer> bTokS    = nil;
    id<MTLBuffer> bRWS     = nil;
    id<MTLBuffer> bInv     = nil;
    id<MTLBuffer> bTiles   = nil;
    id<MTLBuffer> bInd     = nil;
    id<MTLBuffer> bArgs    = nil;
    id<MTLBuffer> bB1OutR  = nil;
    id<MTLBuffer> bShPG    = nil;
    id<MTLBuffer> bShPU    = nil;
    id<MTLBuffer> bShW2P   = nil;

    omlx::v41::moe::MoeScratchAddrs addrs{};

    bool alloc(id<MTLDevice> dev, uint32_t max_B) {
        const size_t max_slots = size_t(max_B) * kTopK;
        bXSort   = [dev newBufferWithLength:(max_slots + 64u) * kDim * 2u      options:MTLResourceStorageModePrivate];
        bHq      = [dev newBufferWithLength:(max_slots + 64u) * kMoeInter * 2u options:MTLResourceStorageModePrivate];
        bYSort   = [dev newBufferWithLength:(max_slots + 64u) * kDim * 2u      options:MTLResourceStorageModePrivate];
        bCounts  = [dev newBufferWithLength:kNumExperts * 4u                   options:MTLResourceStorageModePrivate];
        bOffsets = [dev newBufferWithLength:kNumExperts * 4u                   options:MTLResourceStorageModePrivate];
        bCursor  = [dev newBufferWithLength:kNumExperts * 4u                   options:MTLResourceStorageModePrivate];
        bTokS    = [dev newBufferWithLength:max_slots * 4u                     options:MTLResourceStorageModePrivate];
        bRWS     = [dev newBufferWithLength:max_slots * 4u                     options:MTLResourceStorageModePrivate];
        bInv     = [dev newBufferWithLength:max_slots * 4u                     options:MTLResourceStorageModePrivate];
        bTiles   = [dev newBufferWithLength:size_t(kP3PackedTilesPoolCap) * sizeof(TileDesc)
                                    options:MTLResourceStorageModePrivate];
        bInd     = [dev newBufferWithLength:size_t(kP3IndAllocBytes)          options:MTLResourceStorageModePrivate];
        bArgs    = [dev newBufferWithLength:256u                               options:MTLResourceStorageModeShared];
        bB1OutR  = [dev newBufferWithLength:kDim * 4u                          options:MTLResourceStorageModePrivate];
        bShPG    = [dev newBufferWithLength:2u * kMoeInter * 4u                options:MTLResourceStorageModePrivate];
        bShPU    = [dev newBufferWithLength:2u * kMoeInter * 4u                options:MTLResourceStorageModePrivate];
        bShW2P   = [dev newBufferWithLength:2u * kDim * 4u                     options:MTLResourceStorageModePrivate];
        if (!bXSort || !bHq || !bYSort || !bCounts || !bOffsets || !bCursor ||
            !bTokS || !bRWS || !bInv || !bTiles || !bInd || !bArgs ||
            !bB1OutR || !bShPG || !bShPU || !bShW2P) {
            return false;
        }
        addrs.x_sorted_gpu       = bXSort.gpuAddress;
        addrs.hq_gpu             = bHq.gpuAddress;
        addrs.y_sorted_gpu       = bYSort.gpuAddress;
        addrs.expert_counts_gpu  = bCounts.gpuAddress;
        addrs.expert_offsets_gpu = bOffsets.gpuAddress;
        addrs.expert_cursor_gpu  = bCursor.gpuAddress;
        addrs.tok_sorted_gpu     = bTokS.gpuAddress;
        addrs.rw_sorted_gpu      = bRWS.gpuAddress;
        addrs.inv_order_gpu      = bInv.gpuAddress;
        addrs.tiles_bucket_gpu   = bTiles.gpuAddress;
        addrs.indirect_args_gpu  = bInd.gpuAddress;
        addrs.dispatch_args_gpu  = bArgs.gpuAddress;
        addrs.dispatch_args_cpu  = bArgs.contents;
        addrs.b1_out_routed_gpu  = bB1OutR.gpuAddress;
        addrs.b1_sh_part_g_gpu   = bShPG.gpuAddress;
        addrs.b1_sh_part_u_gpu   = bShPU.gpuAddress;
        addrs.b1_sh_w2_part_gpu  = bShW2P.gpuAddress;
        return true;
    }

    void add_to(id<MTLResidencySet> rs) const {
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
            bXSort, bHq, bYSort, bCounts, bOffsets, bCursor,
            bTokS, bRWS, bInv, bTiles, bInd, bArgs,
            bB1OutR, bShPG, bShPU, bShW2P}) {
            if (b) [rs addAllocation:b];
        }
    }
};

} // namespace

extern "C" {

Val500P3Handle* v41_val500_create(
    const char* metal41_root_dir,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint64_t* out_c4_oor_w13,
    uint64_t* out_c4_oor_w2,
    uint64_t* out_b2_esc_w13,
    uint64_t* out_b2_esc_w2,
    char* err_buf, size_t err_buf_len)
{
    @autoreleasepool {
        auto set_err = [&](const std::string& msg) {
            if (err_buf && err_buf_len > 0) {
                std::snprintf(err_buf, err_buf_len, "%s", msg.c_str());
            }
        };
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            set_err("MTLCreateSystemDefaultDevice() returned nil");
            return nullptr;
        }
        auto* h = new Val500P3Handle();
        h->device = dev;
        h->q3 = [dev newCommandQueue];
        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        h->q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        h->cb4 = [dev newCommandBuffer];
        h->alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        h->arg_table = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!h->q4 || !h->cb4 || !h->alloc4 || !h->arg_table) {
            set_err("Failed to initialize MTL4 queue / command buffer / allocator / argument table");
            delete h;
            return nullptr;
        }
        std::string init_err;
        if (!h->dispatcher.init(dev, metal41_root_dir ? metal41_root_dir : "", init_err)) {
            set_err(init_err);
            delete h;
            return nullptr;
        }

        h->w13_c4_bytes = omlx::v41::moe::w13_c4_packed_bytes(kNumExperts);
        h->w2_c4_bytes  = omlx::v41::moe::w2_c4_packed_bytes(kNumExperts);
        h->w13_b2_bytes = omlx::v41::moe::w13_b2_packed_bytes(kNumExperts);
        h->w2_b2_bytes  = omlx::v41::moe::w2_b2_packed_bytes(kNumExperts);

        // Pack C4 [113..128] -> StorageModePrivate (chunked <= 2 GiB)
        id<MTLBuffer> sW13C4 = [dev newBufferWithLength:h->w13_c4_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sW2C4  = [dev newBufferWithLength:h->w2_c4_bytes  options:MTLResourceStorageModeShared];
        if (!sW13C4 || !sW2C4) {
            set_err("Failed to allocate C4 staging buffers");
            delete h;
            return nullptr;
        }
        h->c4_oor_w13 = omlx::v41::moe::pack_w13_c4(
            kNumExperts, w1_fp4, s1_u8, w3_fp4, s3_u8,
            static_cast<uint32_t*>(sW13C4.contents), kC4ExpBaseDefault);
        h->c4_oor_w2 = omlx::v41::moe::pack_w2_c4(
            kNumExperts, w2_fp4, s2_u8,
            static_cast<uint32_t*>(sW2C4.contents), kC4ExpBaseDefault);
        h->bW13C4 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, h->q3, sW13C4);
        h->bW2C4  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, h->q3, sW2C4);
        sW13C4 = nil;
        sW2C4 = nil;

        // Pack B2 {119..122}+PostDelta CSR -> StorageModePrivate (chunked <= 2 GiB)
        id<MTLBuffer> sW13B2 = [dev newBufferWithLength:h->w13_b2_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sW2B2  = [dev newBufferWithLength:h->w2_b2_bytes  options:MTLResourceStorageModeShared];
        if (!sW13B2 || !sW2B2) {
            set_err("Failed to allocate B2 staging buffers");
            delete h;
            return nullptr;
        }
        std::vector<uint8_t> csr13, csr2;
        h->b2_esc_w13 = omlx::v41::moe::pack_w13_b2(
            kNumExperts, w1_fp4, s1_u8, w3_fp4, s3_u8,
            static_cast<uint32_t*>(sW13B2.contents), csr13);
        h->b2_esc_w2 = omlx::v41::moe::pack_w2_b2(
            kNumExperts, w2_fp4, s2_u8,
            static_cast<uint32_t*>(sW2B2.contents), csr2);

        h->bW13B2 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, h->q3, sW13B2);
        h->bW2B2  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, h->q3, sW2B2);
        sW13B2 = nil;
        sW2B2 = nil;

        id<MTLBuffer> sC13 = [dev newBufferWithBytes:csr13.data() length:csr13.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> sC2  = [dev newBufferWithBytes:csr2.data()  length:csr2.size()  options:MTLResourceStorageModeShared];
        h->bC13B2 = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, h->q3, sC13);
        h->bC2B2  = omlx::v41::moe::MoeDispatcher::copy_to_private_chunked(dev, h->q3, sC2);
        sC13 = nil;
        sC2 = nil;

        if (!h->bW13C4 || !h->bW2C4 || !h->bW13B2 || !h->bW2B2 || !h->bC13B2 || !h->bC2B2) {
            set_err("Failed to copy packed C4/B2 buffers to StorageModePrivate");
            delete h;
            return nullptr;
        }
        if (out_c4_oor_w13) *out_c4_oor_w13 = h->c4_oor_w13;
        if (out_c4_oor_w2)  *out_c4_oor_w2  = h->c4_oor_w2;
        if (out_b2_esc_w13) *out_b2_esc_w13 = h->b2_esc_w13;
        if (out_b2_esc_w2)  *out_b2_esc_w2  = h->b2_esc_w2;
        return h;
    }
}

void v41_val500_destroy(Val500P3Handle* h) {
    @autoreleasepool {
        delete h;
    }
}

int v41_val500_eval_routing(
    Val500P3Handle* h,
    uint32_t B,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    int warmups,
    int iters,
    struct Val500EvalResultC* out_res)
{
    if (!h || !out_res || B < 2u || B > kMaxPrefillChunk || iters <= 0) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = h->device;
        const size_t x_bytes = size_t(B) * kDim * 2u;
        const size_t id_bytes = size_t(B) * kTopK * 4u;
        id<MTLBuffer> bX     = [dev newBufferWithBytes:x_bf16 length:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds   = [dev newBufferWithBytes:topk_ids length:id_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts   = [dev newBufferWithBytes:topk_w length:id_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutC4 = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutB2 = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        if (!bX || !bIds || !bWts || !bOutC4 || !bOutB2) return -2;

        LocalScratch scratch;
        if (!scratch.alloc(dev, B)) return -3;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -4;
        for (id<MTLBuffer> b : std::vector<id<MTLBuffer>>{
            h->bW13C4, h->bW2C4, h->bW13B2, h->bW2B2, h->bC13B2, h->bC2B2,
            bX, bIds, bWts, bOutC4, bOutB2}) {
            if (b) [rset addAllocation:b];
        }
        scratch.add_to(rset);
        [rset commit];
        [h->q4 addResidencySet:rset];

        bool any_gpu_err = false;
        auto bench_mode = [&](uint8_t mode, id<MTLBuffer> bOut, double& med_ms, double& min_ms) {
            LayerWeightPtrs lw{};
            if (mode == kMoeScaleC4Inline4Bit) {
                lw.w13_moe_tiles = h->bW13C4.gpuAddress;
                lw.w2_moe_tiles  = h->bW2C4.gpuAddress;
            } else {
                lw.w13_moe_tiles    = h->bW13B2.gpuAddress;
                lw.w2_moe_tiles     = h->bW2B2.gpuAddress;
                lw.w13_b2_delta_csr = h->bC13B2.gpuAddress;
                lw.w2_b2_delta_csr  = h->bC2B2.gpuAddress;
            }
            lw.c4_exp_base    = kC4ExpBaseDefault;
            lw.moe_scale_mode = mode;

            auto run_once = [&]() -> double {
                [h->alloc4 reset];
                [h->cb4 beginCommandBufferWithAllocator:h->alloc4];
                id<MTL4ComputeCommandEncoder> enc = [h->cb4 computeCommandEncoder];
                h->dispatcher.encode_batched(
                    enc, h->arg_table, lw, scratch.addrs,
                    B, kNumExperts,
                    bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
                    0ull, 10.0f);
                [enc endEncoding];
                [h->cb4 endCommandBuffer];
                return commit_wait(h, any_gpu_err);
            };
            for (int w = 0; w < warmups; ++w) run_once();
            std::vector<double> ts;
            ts.reserve(size_t(iters));
            for (int i = 0; i < iters; ++i) ts.push_back(run_once());
            std::sort(ts.begin(), ts.end());
            min_ms = ts[0];
            med_ms = ts[size_t(iters) / 2u];
        };

        double c4_med = 0.0, c4_min = 0.0, b2_med = 0.0, b2_min = 0.0;
        bench_mode(kMoeScaleC4Inline4Bit, bOutC4, c4_med, c4_min);
        bench_mode(kMoeScaleB2Inline2BitPostDelta, bOutB2, b2_med, b2_min);

        [h->q4 removeResidencySet:rset];

        // Count unique experts in topk_ids
        std::vector<uint8_t> seen(kNumExperts, 0u);
        for (size_t i = 0; i < size_t(B) * kTopK; ++i) {
            if (topk_ids[i] < kNumExperts) seen[topk_ids[i]] = 1u;
        }
        uint32_t uniq = 0u;
        for (uint8_t v : seen) uniq += v;

        // Exact bit-for-bit C4 vs B2 diff, finite, and non-zero output norm check across all B * 5120 BF16 elements
        const uint16_t* pC4 = static_cast<const uint16_t*>(bOutC4.contents);
        const uint16_t* pB2 = static_cast<const uint16_t*>(bOutB2.contents);
        uint64_t diffs = 0, nf_c4 = 0, nf_b2 = 0, nz_c4 = 0, nz_b2 = 0;
        const size_t total_elems = size_t(B) * kDim;
        for (size_t i = 0; i < total_elems; ++i) {
            if (pC4[i] != pB2[i]) diffs++;
            if (!bf16_is_finite(pC4[i])) nf_c4++;
            if (!bf16_is_finite(pB2[i])) nf_b2++;
            if ((pC4[i] & 0x7FFFu) != 0u) nz_c4++;
            if ((pB2[i] & 0x7FFFu) != 0u) nz_b2++;
        }

        const double c4_gb = double(uniq) * (double(h->w13_c4_bytes + h->w2_c4_bytes) / double(kNumExperts)) / 1e9;
        const double b2_gb = double(uniq) * (double(h->w13_b2_bytes + h->w2_b2_bytes) / double(kNumExperts)) / 1e9;

        out_res->c4_med_1l_ms       = c4_med;
        out_res->c4_min_1l_ms       = c4_min;
        out_res->c4_med_40l_ms      = c4_med * double(kNumLayers);
        out_res->c4_min_40l_ms      = c4_min * double(kNumLayers);
        out_res->c4_effective_gbps  = (c4_med > 0.0) ? (c4_gb / (c4_med * 1e-3)) : 0.0;
        out_res->b2_med_1l_ms       = b2_med;
        out_res->b2_min_1l_ms       = b2_min;
        out_res->b2_med_40l_ms      = b2_med * double(kNumLayers);
        out_res->b2_min_40l_ms      = b2_min * double(kNumLayers);
        out_res->b2_effective_gbps  = (b2_med > 0.0) ? (b2_gb / (b2_med * 1e-3)) : 0.0;
        out_res->c4_vs_b2_bit_diffs = diffs;
        out_res->c4_nonfinite_count = nf_c4;
        out_res->b2_nonfinite_count = nf_b2;
        out_res->unique_experts     = uniq;
        const bool ok_eval = !any_gpu_err && (c4_med > 0.0) && (b2_med > 0.0) && (nz_c4 > 0) && (nz_b2 > 0);
        out_res->status             = ok_eval ? 0u : 1u;
        return ok_eval ? 0 : -5;
    }
}

} // extern "C"
"""


class Val500EvalResultC(ctypes.Structure):
    _fields_ = [
        ("c4_med_1l_ms", ctypes.c_double),
        ("c4_min_1l_ms", ctypes.c_double),
        ("c4_med_40l_ms", ctypes.c_double),
        ("c4_min_40l_ms", ctypes.c_double),
        ("c4_effective_gbps", ctypes.c_double),
        ("b2_med_1l_ms", ctypes.c_double),
        ("b2_min_1l_ms", ctypes.c_double),
        ("b2_med_40l_ms", ctypes.c_double),
        ("b2_min_40l_ms", ctypes.c_double),
        ("b2_effective_gbps", ctypes.c_double),
        ("c4_vs_b2_bit_diffs", ctypes.c_uint64),
        ("c4_nonfinite_count", ctypes.c_uint64),
        ("b2_nonfinite_count", ctypes.c_uint64),
        ("unique_experts", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


class V41P3BenchResultC(ctypes.Structure):
    _fields_ = [
        ("median_1l_ms", ctypes.c_double),
        ("min_1l_ms", ctypes.c_double),
        ("median_40l_ms", ctypes.c_double),
        ("min_40l_ms", ctypes.c_double),
        ("effective_gbps", ctypes.c_double),
        ("effective_tflops", ctypes.c_double),
        ("unique_experts", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
    ]


def build_val500_p3_shim(build_dir: Path) -> ctypes.CDLL:
    """Compile production moe_c4_b2_pack.cpp + moe_dispatch.mm + standalone val500 shim into a dylib."""
    build_dir.mkdir(parents=True, exist_ok=True)
    shim_mm = build_dir / "val500_p3_shim.mm"
    shim_mm.write_text(_SHIM_MM_SOURCE, encoding="utf-8")

    pack_cpp = METAL41_ROOT / "moe" / "moe_c4_b2_pack.cpp"
    tb2_cpp = METAL41_ROOT / "moe" / "moe_tb2_pack.cpp"
    disp_mm = METAL41_ROOT / "moe" / "moe_dispatch.mm"
    pack_o = build_dir / "moe_c4_b2_pack.o"
    tb2_o = build_dir / "moe_tb2_pack.o"
    disp_o = build_dir / "moe_dispatch.o"
    shim_o = build_dir / "val500_p3_shim.o"
    dylib = build_dir / "libv41_val500_p3_shim.dylib"

    subprocess.run(
        ["clang++", "-std=c++20", "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror",
         "-c", str(pack_cpp), "-o", str(pack_o)],
        check=True,
    )
    subprocess.run(
        ["clang++", "-std=c++20", "-O3", "-fPIC", "-Wall", "-Wextra", "-Werror",
         "-c", str(tb2_cpp), "-o", str(tb2_o)],
        check=True,
    )
    subprocess.run(
        ["clang++", "-std=c++20", "-O3", "-fPIC", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
         "-c", str(disp_mm), "-o", str(disp_o)],
        check=True,
    )
    subprocess.run(
        ["clang++", "-std=c++20", "-O3", "-fPIC", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
         f"-I{METAL41_ROOT / 'include'}", f"-I{METAL41_ROOT / 'moe'}",
         "-c", str(shim_mm), "-o", str(shim_o)],
        check=True,
    )
    subprocess.run(
        ["clang++", "-shared", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal",
         str(pack_o), str(tb2_o), str(disp_o), str(shim_o), "-o", str(dylib)],
        check=True,
    )
    lib = ctypes.CDLL(str(dylib))
    lib.v41_val500_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.v41_val500_create.restype = ctypes.c_void_p
    lib.v41_val500_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_val500_eval_routing.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(Val500EvalResultC),
    ]
    lib.v41_val500_eval_routing.restype = ctypes.c_int

    # Also bind v41_p3_create / v41_p3_bench_zipfian / v41_p3_destroy from moe_dispatch.o
    lib.v41_p3_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.v41_p3_create.restype = ctypes.c_void_p
    lib.v41_p3_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p3_bench_zipfian.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_double, ctypes.c_uint8, ctypes.c_uint32,
        ctypes.POINTER(V41P3BenchResultC),
    ]
    lib.v41_p3_bench_zipfian.restype = ctypes.c_int
    return lib


# ============================================================================
# Real Corpus Loader & Routing Distribution Analysis (dsp41_regen_val500.jsonl)
# ============================================================================

def load_val500_prompts(corpus_path: Path, tokenizer: Any, count: int = 256, min_len: int = 64) -> tuple[list[list[int]], dict[str, Any]]:
    """Load 256 real diverse prompts from dsp41_regen_val500.jsonl (exact Stage 0B loader)."""
    texts: list[str] = []
    total_lines = 0
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            total_lines += 1
            obj = json.loads(line)
            parts = [m.get("content", "") for m in obj.get("conversations", []) if m.get("content")]
            joined = "\n".join(parts).strip()
            if len(joined) >= 60:
                texts.append(joined)
    if len(texts) < count:
        raise RuntimeError(f"Expected >= {count} diverse records in {corpus_path}, found {len(texts)}")

    prompts: list[list[int]] = []
    for i in range(count):
        txt = texts[i % len(texts)]
        ids = tokenizer.encode(txt, add_special_tokens=True)
        j = 1
        while len(ids) < min_len:
            ids = ids + tokenizer.encode(texts[(i + j) % len(texts)], add_special_tokens=False)
            j += 1
        prompts.append(ids[:min_len])

    last_tokens = [p[-1] for p in prompts]
    all_tokens = [t for p in prompts for t in p]

    def _entropy_bits(seq: list[int]) -> float:
        ctr = Counter(seq)
        n = float(len(seq))
        return -sum((c / n) * math.log2(c / n) for c in ctr.values())

    stats = {
        "corpus_path": str(corpus_path),
        "total_jsonl_records": total_lines,
        "valid_records_ge_60chars": len(texts),
        "batch_prompts": count,
        "prompt_len": min_len,
        "unique_last_tokens": len(set(last_tokens)),
        "last_token_entropy_bits": round(_entropy_bits(last_tokens), 3),
        "unique_tokens_all_positions": len(set(all_tokens)),
        "all_positions_entropy_bits": round(_entropy_bits(all_tokens), 3),
    }
    return prompts, stats


def routing_skew_stats(topk_ids: np.ndarray) -> dict[str, Any]:
    """Summarize Pillar 3 bucket histogram (MR4, BM16, BM32, BM48, BM64) and unique experts U."""
    counts = np.bincount(topk_ids.reshape(-1), minlength=K_NUM_EXPERTS)
    active = counts[counts > 0]
    u = int(active.size)
    return {
        "unique_experts_U": u,
        "total_assignments": int(topk_ids.size),
        "max_expert_load": int(active.max()) if u else 0,
        "p90_active_load": round(float(np.percentile(active, 90)), 2) if u else 0.0,
        "median_active_load": round(float(np.median(active)), 2) if u else 0.0,
        "buckets": {
            "MR4_1_4": int(np.sum((counts >= 1) & (counts <= 4))),
            "BM16_5_16": int(np.sum((counts >= 5) & (counts <= 16))),
            "BM32_17_32": int(np.sum((counts >= 17) & (counts <= 32))),
            "BM48_33_48": int(np.sum((counts >= 33) & (counts <= 48))),
            "BM64_49_plus": int(np.sum(counts >= 49)),
        },
    }


def _route_numpy_gate(x_f32: np.ndarray, weight_f32: np.ndarray, bias_f32: np.ndarray,
                      route_scale: float = 1.5, topk: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Exact DeepSeek-V4.1 sqrtsoftplus + bias + norm_topk_prob router on CPU FP32."""
    logits = x_f32 @ weight_f32.T  # [B, 384]
    # Exact sqrtsoftplus matching language.py Gate: sqrt(softplus(x)) = sqrt(log(1 + exp(x)))
    sp = np.where(logits > 20.0, logits, np.log1p(np.exp(np.clip(logits, -80.0, 20.0))))
    scores = np.sqrt(np.maximum(sp, 0.0))
    biased = scores + bias_f32[None, :]
    idx = np.argpartition(-biased, topk, axis=-1)[:, :topk]
    row_idx = np.arange(x_f32.shape[0])[:, None]
    # Sort topk descending by biased score for determinism
    order = np.argsort(-biased[row_idx, idx], axis=-1)
    idx = idx[row_idx, order].astype(np.uint32)
    w = scores[row_idx, idx]
    w = (w / np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-20)) * np.float32(route_scale)
    return np.ascontiguousarray(idx, dtype=np.uint32), np.ascontiguousarray(w, dtype=np.float32)


def capture_real_val500_routing_and_weights(
    model_path: Path,
    corpus_path: Path,
    n_capture_layers: int = 4,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    """Run real 256 diverse prompts from dsp41_regen_val500.jsonl through 4 real checkpoint layers,
    capturing exact post-attention hidden states x[256, 5120], real L0..L3 router topk_ids/topk_w,
    40-layer real gate routing sweep on x_L3 (finding exact real-gate U≈252), and real 384-expert
    L3 MXFP4 weights & UE8M0 scales."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.deepseek_v41 import loading
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.model import Model as V41Model
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection
    from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding, TensorFile, decode_array

    raw = json.loads((model_path / "config.json").read_text())
    mapping = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    format_spec = raw["omlx_deepseek_v41"]

    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    prompts, corpus_stats = load_val500_prompts(corpus_path, tokenizer, count=256, min_len=64)
    log(
        f"[val500 Corpus] {corpus_stats['batch_prompts']} prompts x {corpus_stats['prompt_len']} toks | "
        f"unique_last_toks={corpus_stats['unique_last_tokens']}/256 "
        f"(H={corpus_stats['last_token_entropy_bits']} bits) | "
        f"unique_all={corpus_stats['unique_tokens_all_positions']} "
        f"(H={corpus_stats['all_positions_entropy_bits']} bits)"
    )

    cfg_full = ModelConfig.from_dict(raw)
    cfg_sub = ModelConfig.from_dict(raw)
    cfg_sub.n_layers = n_capture_layers
    cfg_sub.vision_n_layers = 0
    cfg_sub.preserve_mtp = False
    cfg_sub.compress_ratios = tuple(cfg_full.compress_ratios[:n_capture_layers])
    cfg_sub.kv_source_layers = tuple(x for x in cfg_full.kv_source_layers if x < n_capture_layers)
    cfg_sub.index_source_layers = tuple(x for x in cfg_full.index_source_layers if x < n_capture_layers)
    cfg_sub.engram_layer_ids = tuple(x for x in cfg_full.engram_layer_ids if x < n_capture_layers)
    cfg_sub.engram_num_embeddings = tuple(
        cfg_full.engram_num_embeddings[i]
        for i, lid in enumerate(cfg_full.engram_layer_ids)
        if lid < n_capture_layers
    )
    if cfg_sub.candidate_source_layer >= n_capture_layers:
        cfg_sub.candidate_source_layer = -1

    dev_info = mx.device_info()
    mx.set_wired_limit(int(dev_info["max_recommended_working_set_size"]))

    log(f"[val500 Router] Loading {n_capture_layers} real layers from {model_path} (~25 GiB)...")
    t0 = time.perf_counter()
    model = V41Model(cfg_sub)
    if cfg_sub.engram_layer_ids:
        model.language_model.set_tokenizer(tokenizer)

    try:
        engram_keys: set[str] = set()
        initial_params = {name for name, _ in tree_flatten(model.parameters())}
        for module, spec in format_spec.get("engram_tables", {}).items():
            for k_field in ("weight_key", "scale_key", "bias_key"):
                key = spec.get(k_field)
                if key is not None:
                    engram_keys.add(key)
            if f"{module}.weight" in initial_params:
                loading.set_module(
                    model,
                    module,
                    DiskEngramEmbedding(
                        model_path / spec["weight_file"],
                        spec["weight_key"],
                        spec.get("scale_key"),
                        model_path / spec["scale_file"] if spec.get("scale_file") else None,
                        bias_key=spec.get("bias_key"),
                        bits=spec.get("bits"),
                        group_size=spec.get("group_size", 32),
                    ),
                )

        expected_shapes = {name: value.shape for name, value in tree_flatten(model.parameters())}
        held = set(expected_shapes.keys())
        siblings = ("scales", "biases", "rscale", "oqh_signs")

        def _in_scope(key: str) -> bool:
            if key in engram_keys or key.startswith("language_model.mtp."):
                return False
            if key in held:
                return True
            mod, _, leaf = key.rpartition(".")
            return leaf in siblings and f"{mod}.weight" in held

        shards_to_keys: dict[str, list[str]] = {}
        for key, shard in mapping.items():
            if _in_scope(key):
                shards_to_keys.setdefault(shard, []).append(key)

        quantized_specs = format_spec.get("quantized_modules", {})
        for shard, keys in shards_to_keys.items():
            reader = TensorFile(model_path / shard)
            try:
                values = {k: decode_array(*reader.read(k)) for k in keys}
            finally:
                reader.close()
            for name, spec in quantized_specs.items():
                if f"{name}.weight" in values:
                    loading.set_module(
                        model,
                        name,
                        QuantizedProjection(
                            values[f"{name}.weight"],
                            values[f"{name}.scales"],
                            biases=values.get(f"{name}.biases"),
                            **spec,
                        ),
                    )
            model.load_weights(list(values.items()), strict=False)
            mx.eval(values)
        model.eval()
        mx.eval(model.parameters())
        log(f"[val500 Router] Loaded {n_capture_layers} real layers in {time.perf_counter() - t0:.2f}s")

        # Hook ffn.gate on L0..L{n-1} to record exact last-token hidden state x & real topk_ids/topk_w.
        # Note: Python looks up __call__ on the class, NOT instance __dict__, so replace layer.ffn.gate with a proxy!
        lm = model.language_model
        lm._splitzip12_head = None
        captured_x: dict[int, list[np.ndarray]] = {l: [] for l in range(n_capture_layers)}
        captured_ids: dict[int, list[np.ndarray]] = {l: [] for l in range(n_capture_layers)}
        captured_w: dict[int, list[np.ndarray]] = {l: [] for l in range(n_capture_layers)}
        orig_gates = [layer.ffn.gate for layer in lm.layers]

        class _GateCaptureProxy:
            def __init__(self, lid: int, inner):
                self._lid = lid
                self._inner = inner

            def __call__(self, x_in, image_mask=None):
                idx, weights = self._inner(x_in, image_mask)
                # x_in shape: [B_mb, L, 5120] -> capture last token of each prompt!
                x_last = x_in[:, -1, :]
                id_last = idx[:, -1, :]
                w_last = weights[:, -1, :]
                mx.eval(x_last, id_last, w_last)
                captured_x[self._lid].append(np.asarray(x_last.view(mx.uint16), dtype=np.uint16).copy())
                captured_ids[self._lid].append(np.asarray(id_last, dtype=np.uint32).copy())
                captured_w[self._lid].append(np.asarray(w_last.astype(mx.float32), dtype=np.float32).copy())
                return idx, weights

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

        for lid, layer in enumerate(lm.layers):
            layer.ffn.gate = _GateCaptureProxy(lid, orig_gates[lid])

        try:
            mb_size = 32
            for b0 in range(0, 256, mb_size):
                batch_ids = mx.array(prompts[b0 : b0 + mb_size], dtype=mx.int32)
                c_mb = lm.make_cache()
                out_mb = lm(batch_ids, cache=c_mb, skip_logits=True)
                mx.eval(out_mb)
                del c_mb, out_mb
                mx.clear_cache()
        finally:
            for lid, layer in enumerate(lm.layers):
                layer.ffn.gate = orig_gates[lid]

        layer_routing: dict[int, dict[str, Any]] = {}
        for lid in range(n_capture_layers):
            x_u16 = np.ascontiguousarray(np.concatenate(captured_x[lid], axis=0), dtype=np.uint16)
            ids_u32 = np.ascontiguousarray(np.concatenate(captured_ids[lid], axis=0), dtype=np.uint32)
            w_f32 = np.ascontiguousarray(np.concatenate(captured_w[lid], axis=0), dtype=np.float32)
            st = routing_skew_stats(ids_u32)
            layer_routing[lid] = {"x_u16": x_u16, "ids": ids_u32, "w": w_f32, "stats": st}
            log(f"  [Real val500 L{lid}] U={st['unique_experts_U']}/384 | max_load={st['max_expert_load']} | buckets={st['buckets']}")

        # Extract real 384-expert MXFP4 weights & UE8M0 scales from L{n_capture_layers - 1}
        src_layer = lm.layers[n_capture_layers - 1]
        exp = src_layer.ffn.experts
        w1_u8 = np.ascontiguousarray(np.asarray(exp.w1.weight).view(np.uint8).reshape(K_NUM_EXPERTS, K_INTER, K_DIM // 2))
        s1_u8 = np.ascontiguousarray(np.asarray(exp.w1.scales, dtype=np.uint8).reshape(K_NUM_EXPERTS, K_INTER, K_DIM // 32))
        w3_u8 = np.ascontiguousarray(np.asarray(exp.w3.weight).view(np.uint8).reshape(K_NUM_EXPERTS, K_INTER, K_DIM // 2))
        s3_u8 = np.ascontiguousarray(np.asarray(exp.w3.scales, dtype=np.uint8).reshape(K_NUM_EXPERTS, K_INTER, K_DIM // 32))
        w2_u8 = np.ascontiguousarray(np.asarray(exp.w2.weight).view(np.uint8).reshape(K_NUM_EXPERTS, K_DIM, K_INTER // 2))
        s2_u8 = np.ascontiguousarray(np.asarray(exp.w2.scales, dtype=np.uint8).reshape(K_NUM_EXPERTS, K_DIM, K_INTER // 32))
        real_weights = {
            "layer_idx": n_capture_layers - 1,
            "w1": w1_u8, "s1": s1_u8,
            "w3": w3_u8, "s3": s3_u8,
            "w2": w2_u8, "s2": s2_u8,
        }
    finally:
        model.close()
        del model
        mx.set_wired_limit(0)
        mx.clear_cache()
        gc.collect()

    # Sweep ALL 40 real checkpoint router gates on real L3 val500 hidden states to identify exact U≈252 gate skew!
    x_l3_u16 = layer_routing[n_capture_layers - 1]["x_u16"]
    x_l3_f32 = (x_l3_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    gate_shards: dict[str, list[str]] = {}
    for l_idx in range(40):
        for suffix in ("weight", "bias"):
            k = f"language_model.layers.{l_idx}.ffn.gate.{suffix}"
            if k in mapping:
                gate_shards.setdefault(mapping[k], []).append(k)

    gate_tensors: dict[str, np.ndarray] = {}
    for shard, keys in gate_shards.items():
        reader = TensorFile(model_path / shard)
        try:
            for k in keys:
                arr = decode_array(*reader.read(k))
                mx.eval(arr)
                gate_tensors[k] = np.asarray(arr.astype(mx.float32), dtype=np.float32).copy()
        finally:
            reader.close()

    gate_sweep_u: list[tuple[int, int, dict[str, Any], np.ndarray, np.ndarray]] = []
    for l_idx in range(40):
        gw = gate_tensors[f"language_model.layers.{l_idx}.ffn.gate.weight"]
        gb = gate_tensors[f"language_model.layers.{l_idx}.ffn.gate.bias"]
        ids_g, w_g = _route_numpy_gate(x_l3_f32, gw, gb, route_scale=1.5, topk=K_TOPK)
        st_g = routing_skew_stats(ids_g)
        gate_sweep_u.append((l_idx, st_g["unique_experts_U"], st_g, ids_g, w_g))

    u_vals = [x[1] for x in gate_sweep_u]
    # Pick the real checkpoint gate layer whose val500 U is closest to Stage 0B's 40L mean U=252!
    best_u252 = min(gate_sweep_u, key=lambda item: abs(item[1] - 252))
    log(
        f"[val500 40-Gate Sweep] U range=[{min(u_vals)}..{max(u_vals)}] mean={np.mean(u_vals):.2f} | "
        f"closest to U=252: L{best_u252[0]} (U={best_u252[1]}, buckets={best_u252[2]['buckets']})"
    )

    routing_bundle = {
        "direct_l3": {
            "label": f"val500_real_L{n_capture_layers - 1}_direct",
            "x_u16": x_l3_u16,
            "ids": layer_routing[n_capture_layers - 1]["ids"],
            "w": layer_routing[n_capture_layers - 1]["w"],
            "stats": layer_routing[n_capture_layers - 1]["stats"],
        },
        "closest_u252_gate": {
            "label": f"val500_real_L{best_u252[0]}_gate_on_L3_hidden_U{best_u252[1]}",
            "gate_layer": best_u252[0],
            "x_u16": x_l3_u16,
            "ids": best_u252[3],
            "w": best_u252[4],
            "stats": best_u252[2],
        },
        "captured_layers_summary": {f"L{k}": v["stats"] for k, v in layer_routing.items()},
        "gate_sweep_40l_u_mean": round(float(np.mean(u_vals)), 2),
        "gate_sweep_40l_u_min": int(min(u_vals)),
        "gate_sweep_40l_u_max": int(max(u_vals)),
    }
    return corpus_stats, routing_bundle, real_weights


# ============================================================================
# Part (a): Pillar 3 C4 & B2 Silicon Gate on Real val500 Routing + Weights
# ============================================================================

def verify_part_a_val500_p3(
    model_path: Path,
    corpus_path: Path,
    warmups: int = 40,
    iters: int = 15,
) -> tuple[bool, dict[str, Any]]:
    log("=== PART (a): REAL CORPUS val500 B=256 PILLAR 3 (C4 & B2 <= 230.0 ms, 0 BIT DIFFS) ===")
    corpus_stats, routing_bundle, rw = capture_real_val500_routing_and_weights(
        model_path, corpus_path, n_capture_layers=4
    )

    all_ok = True
    results: dict[str, Any] = {
        "corpus_stats": corpus_stats,
        "captured_layers_summary": routing_bundle["captured_layers_summary"],
        "gate_sweep_40l": {
            "u_mean": routing_bundle["gate_sweep_40l_u_mean"],
            "u_min": routing_bundle["gate_sweep_40l_u_min"],
            "u_max": routing_bundle["gate_sweep_40l_u_max"],
        },
        "weight_source_layer": int(rw["layer_idx"]),
        "cases": {},
    }

    with tempfile.TemporaryDirectory(prefix="v41_val500_p3_") as td:
        lib = build_val500_p3_shim(Path(td))
        err_buf = ctypes.create_string_buffer(8192)
        c4_oor13, c4_oor2 = ctypes.c_uint64(0), ctypes.c_uint64(0)
        b2_esc13, b2_esc2 = ctypes.c_uint64(0), ctypes.c_uint64(0)
        handle = lib.v41_val500_create(
            str(METAL41_ROOT).encode("utf-8"),
            rw["w1"].ctypes.data, rw["s1"].ctypes.data,
            rw["w3"].ctypes.data, rw["s3"].ctypes.data,
            rw["w2"].ctypes.data, rw["s2"].ctypes.data,
            ctypes.byref(c4_oor13), ctypes.byref(c4_oor2),
            ctypes.byref(b2_esc13), ctypes.byref(b2_esc2),
            err_buf, len(err_buf),
        )
        if not handle:
            raise RuntimeError(f"v41_val500_create failed: {err_buf.value.decode()}")

        results["real_weights_packing"] = {
            "c4_oor_w13": int(c4_oor13.value),
            "c4_oor_w2": int(c4_oor2.value),
            "b2_esc_w13": int(b2_esc13.value),
            "b2_esc_w2": int(b2_esc2.value),
        }
        log(
            f"[P3 Real 384E Pack L{rw['layer_idx']}] C4 OOR: w13={c4_oor13.value}, w2={c4_oor2.value} | "
            f"B2 escapes: w13={b2_esc13.value}, w2={b2_esc2.value}"
        )
        if c4_oor13.value != 0 or c4_oor2.value != 0:
            log(f"  [FAIL] Unexpected C4 OOR scales on real checkpoint L{rw['layer_idx']}!")
            all_ok = False

        try:
            for case_key in ("direct_l3", "closest_u252_gate"):
                c = routing_bundle[case_key]
                ev = Val500EvalResultC()
                rc = lib.v41_val500_eval_routing(
                    handle, 256,
                    c["x_u16"].ctypes.data, c["ids"].ctypes.data, c["w"].ctypes.data,
                    warmups, iters, ctypes.byref(ev),
                )
                assert rc == 0 and ev.status == 0, f"v41_val500_eval_routing failed rc={rc}"
                c4_pass = (0.0 < ev.c4_med_40l_ms <= P3_40L_GATE_MS)
                b2_pass = (0.0 < ev.b2_med_40l_ms <= P3_40L_GATE_MS)
                bit_pass = (ev.c4_vs_b2_bit_diffs == 0) and (ev.c4_nonfinite_count == 0) and (ev.b2_nonfinite_count == 0)
                case_ok = bool(c4_pass and b2_pass and bit_pass)
                all_ok = all_ok and case_ok
                results["cases"][case_key] = {
                    "label": c["label"],
                    "routing_stats": c["stats"],
                    "unique_experts": int(ev.unique_experts),
                    "c4_med_1l_ms": round(ev.c4_med_1l_ms, 4),
                    "c4_med_40l_ms": round(ev.c4_med_40l_ms, 2),
                    "c4_min_40l_ms": round(ev.c4_min_40l_ms, 2),
                    "c4_effective_gbps": round(ev.c4_effective_gbps, 1),
                    "b2_med_1l_ms": round(ev.b2_med_1l_ms, 4),
                    "b2_med_40l_ms": round(ev.b2_med_40l_ms, 2),
                    "b2_min_40l_ms": round(ev.b2_min_40l_ms, 2),
                    "b2_effective_gbps": round(ev.b2_effective_gbps, 1),
                    "c4_vs_b2_bit_diffs": int(ev.c4_vs_b2_bit_diffs),
                    "c4_nonfinite": int(ev.c4_nonfinite_count),
                    "b2_nonfinite": int(ev.b2_nonfinite_count),
                    "pass": case_ok,
                }
                log(
                    f"  [{c['label']:28s}] U={ev.unique_experts:3d} | "
                    f"C4 40L={ev.c4_med_40l_ms:6.2f}ms (min {ev.c4_min_40l_ms:6.2f}, {ev.c4_effective_gbps:5.1f} GB/s) | "
                    f"B2 40L={ev.b2_med_40l_ms:6.2f}ms (min {ev.b2_min_40l_ms:6.2f}, {ev.b2_effective_gbps:5.1f} GB/s) | "
                    f"bit_diffs={ev.c4_vs_b2_bit_diffs} | {'PASS' if case_ok else 'FAIL'} (gate <= {P3_40L_GATE_MS:.1f}ms)"
                )
        finally:
            lib.v41_val500_destroy(handle)

        # Cross-check exact U=252 Zipfian baseline (alpha=1.12, seed=1262) for C4 & B2
        p3_ctx = lib.v41_p3_create(str(METAL41_ROOT).encode("utf-8"), err_buf, len(err_buf))
        assert p3_ctx, f"v41_p3_create failed: {err_buf.value.decode()}"
        try:
            zipf_res = {}
            for mode, mname in ((0, "c4"), (1, "b2")):
                br = V41P3BenchResultC()
                assert lib.v41_p3_bench_zipfian(p3_ctx, 256, 1.12, mode, 1262, ctypes.byref(br)) == 0
                ok_z = (br.unique_experts == 252) and (br.median_40l_ms <= P3_40L_GATE_MS)
                all_ok = all_ok and ok_z
                zipf_res[mname] = {
                    "unique_experts": int(br.unique_experts),
                    "median_40l_ms": round(br.median_40l_ms, 2),
                    "min_40l_ms": round(br.min_40l_ms, 2),
                    "effective_gbps": round(br.effective_gbps, 1),
                    "pass": ok_z,
                }
                log(
                    f"  [Zipf a=1.12 exact U=252 {mname.upper()}] U={br.unique_experts:3d} | "
                    f"40L={br.median_40l_ms:6.2f}ms (min {br.min_40l_ms:6.2f}, {br.effective_gbps:5.1f} GB/s) | "
                    f"{'PASS' if ok_z else 'FAIL'}"
                )
            results["zipf_exact_u252_crosscheck"] = zipf_res
        finally:
            lib.v41_p3_destroy(p3_ctx)

    results["all_pass"] = all_ok
    return all_ok, results


# ============================================================================
# Part (b): Pillar 1 160-TG coherent(device) Cross-Die Barrier Integrity
# ============================================================================

def verify_part_b_p1_160tg_barriers(n_rounds: int = 560, warmup: int = 8, iters: int = 15) -> tuple[bool, dict[str, Any]]:
    log("=== PART (b): PILLAR 1 160-TG coherent(device) CROSS-DIE BARRIER INTEGRITY (4096/4096, <= 1.65 us/step) ===")
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    with DeepSeekV41Metal41Engine(activation_scratch_bytes=8 << 20, engram_posture="disk_stream") as eng:
        # 1. Verify hard 161-TG guard rejects out-of-spec grid
        bad = eng.runtime.benchmark_coherent_barriers(
            num_tgs=161, n_rounds=16, payload_bytes=4096, warmup=0, iters=1
        )
        guard_161_rejected = (bad.get("ok") is False)

        # 2. Live 160-TG cross-die coherent(device) barrier stress & latency measurement
        cb = eng.runtime.benchmark_coherent_barriers(
            num_tgs=160, n_rounds=n_rounds, payload_bytes=16384, warmup=warmup, iters=iters
        )
        ok_exec = bool(cb.get("ok", False))
        exact_4096 = bool(cb.get("cross_die_exact") is True and int(cb.get("matched", -1)) == 4096 and int(cb.get("expected", -1)) == 4096)
        us_per_step = float(cb.get("us_per_step", float("inf")))
        speed_ok = (0.0 < us_per_step <= P1_BARRIER_US_GATE)
        all_ok = bool(guard_161_rejected and ok_exec and exact_4096 and speed_ok)

        res = {
            "guard_161tg_rejected": guard_161_rejected,
            "num_tgs": int(cb.get("num_tgs", 0)),
            "n_rounds": int(cb.get("n_rounds", 0)),
            "payload_bytes": 16384,
            "gpu_med_ms": round(float(cb.get("gpu_med_ms", -1.0)), 4),
            "us_per_step": round(us_per_step, 4),
            "us_per_step_gate": P1_BARRIER_US_GATE,
            "cross_die_exact": bool(cb.get("cross_die_exact", False)),
            "matched": int(cb.get("matched", 0)),
            "expected": int(cb.get("expected", 0)),
            "all_pass": all_ok,
        }
        log(
            f"  [P1 160-TG coherent(device)] guard_161_rejected={guard_161_rejected} | "
            f"exact={res['matched']}/{res['expected']} ({res['cross_die_exact']}) | "
            f"us_per_step={res['us_per_step']:.4f} us (gate <= {P1_BARRIER_US_GATE:.2f} us) | "
            f"{'PASS' if all_ok else 'FAIL'}"
        )
        return all_ok, res


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify real corpus val500 B=256 Pillar 3 (C4/B2 <= 230 ms, 0 bit diffs) & Pillar 1 160-TG barriers (4096/4096, <= 1.65 us/step)."
    )
    ap.add_argument("--model-path", type=Path, default=MODEL_PATH)
    ap.add_argument("--corpus-path", type=Path, default=CORPUS_PATH)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--warmups", type=int, default=40)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--skip-p3", action="store_true", help="Skip Part (a) Pillar 3 val500 gate")
    ap.add_argument("--skip-barriers", action="store_true", help="Skip Part (b) Pillar 1 160-TG barrier gate")
    args = ap.parse_args()
    if args.skip_p3 and args.skip_barriers:
        log("FAIL: --skip-p3 and --skip-barriers cannot both be set (no verification would run)")
        return 2

    summary: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_path": str(args.model_path),
        "corpus_path": str(args.corpus_path),
    }
    all_ok = True

    if not args.skip_p3:
        if not args.corpus_path.is_file():
            log(f"FAIL: Corpus file missing: {args.corpus_path}")
            return 1
        if not args.model_path.is_dir():
            log(f"FAIL: Checkpoint directory missing: {args.model_path}")
            return 1
        ok_a, res_a = verify_part_a_val500_p3(
            args.model_path, args.corpus_path, warmups=args.warmups, iters=args.iters
        )
        summary["part_a_val500_p3"] = res_a
        all_ok = all_ok and ok_a

    if not args.skip_barriers:
        ok_b, res_b = verify_part_b_p1_160tg_barriers()
        summary["part_b_p1_160tg_barriers"] = res_b
        all_ok = all_ok and ok_b

    summary["all_pass"] = all_ok
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Receipt written to {args.out_json}")
    log(f"=== VAL500 P3 + P1 BARRIERS RESULT: {'ALL PASSED' if all_ok else 'FAILED'} ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
