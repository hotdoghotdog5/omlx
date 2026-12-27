# SPDX-License-Identifier: MIT
"""Phase B live-GPU FIFO verification suite for Pillar NP-4 (strictly `@pytest.mark.gpu`).

Run ONLY inside an exclusive M5 Ultra GPU slot (`/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh`),
NEVER during Phase A pure-CPU verification!

Covers all Pillar NP-4 live-GPU contracts:
  (a) `fast_r1_decode` transactional `c_b==0` rollback at `old_pos=-1->0`, `ctx=1` (odd `r=2`),
      `ctx=2` (even `r=2`), `ctx=128` (`pos=128` ring-wrap slot 0 + 128-row `r=1` page boundary),
      `ctx=256/257` (`r=1`/`r=2` 128-row page boundaries verifying 0 leaked KV/Idx pages via
      `free_kv_pages` & `preempt_slot_to_host`), mixed `[1, 0]` across `B=2`, & `S1-M8` recovery.
  (b) DSpark MTP `t_n==1` true 4-phase Schedule L (`encode_gate_stage_a_mtl4 || b1_shared_w13` ->
      `encode_gate_stage_b_mtl4` -> `b1_w13_only || b1_shared_w2` -> `b1_w2_160tg_6sg_fused_add`,
      `has_shared_mode=2u`, `topk=3`, `NE=128`, split-base `109/112`) parity vs
      `encode_batched_with_shared_w2` + exact routed dispatch return count.
  (c) 7-bucket MoE indirect ABI:
      - `BM16_fast` crossover (`<=4` C4 / `<=6` B2 vs `5/7/8` -> `BM16_std`) & 0 poisoned `ind[0..41]`.
      - `direct_m16 v2` (`M_slots <= 96`, `c >= 5` mixed counts, `unique_topk_per_tok=true`).
      - `W2_mr1 || MR4` decoupling (`B >= 16` mixed `c=1` and `c=2..4`).
      - `kP3FlagForceNaxNoMr4` (`ind[Mr4]==0`, `ind[DirectM16]==0`, `ind[Bm16Fast]==0` + parity).
      - MTP `B=20, 24` (`topk=3`, `NE=128`, split-base `109/112`) `direct_m16=1` vs `0` parity.
  (d) `O3B-P2` pipelined `shared_w2` (`M=4`, `M=16 BM=16 SK=4`, `M=144 BM=48 SK=2 RF`,
      `M=256 BM=128 SK=2 LF`) parity + `v41_p4_run_option3b_verify` +
      `v41_p4_run_correctness_and_canary_suite` (incl. explicit `k_p4_gemv_n32_8sg_b4` `kSharedW2`
      at `M=2, 4` FP64 parity & OOB canaries).
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pytest


class _IntegratedProto(Protocol):
    def preempt_slot_to_host(self, slot_id: int) -> dict[str, object]: ...
    def init_summary(self) -> dict[str, object]: ...


class _EngineProto(Protocol):
    _integrated: _IntegratedProto

    def __enter__(self) -> _EngineProto: ...
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...
    def load_from_mlx_model(
        self,
        language_model: object,
        *,
        n_kv_pages_cap: int = ...,
        promote_engram_to_ram: bool | None = ...,
    ) -> object: ...
    def allocate_slot(self) -> int: ...
    def free_slot(self, slot_id: int) -> bool: ...
    def get_slot_pos(self, slot_id: int) -> int: ...
    def reservation_fcfs_stats(self) -> dict[str, int]: ...
    def forward_multiseq_prefill(
        self,
        input_ids: npt.NDArray[np.int32],
        multiseq_meta: dict[str, object],
        *,
        skip_logits: bool = ...,
    ) -> object: ...
    def step_verify_tree_batch(
        self,
        input_ids: npt.NDArray[np.int32],
        seq_lens: Sequence[int],
        seq_start_pos: Sequence[int],
        seq_slot_ids: Sequence[int],
        *,
        fused_argmax_lse: bool = ...,
        transactional_verify: bool = ...,
        tree_anc_masks: Sequence[int] | None = ...,
        tree_depths: Sequence[int] | None = ...,
        tree_parents: Sequence[int] | None = ...,
    ) -> dict[str, object]: ...
    def commit_verify_accepted(
        self,
        accepted_counts: Sequence[int],
        accepted_nodes: Sequence[Sequence[int]] | None = ...,
        *,
        slot_ids: Sequence[int] | None = ...,
    ) -> dict[str, object]: ...


DeepSeekV41Metal41Engine: Callable[..., _EngineProto] | None = None
_build_synthetic_3l_mlx_model: Callable[..., tuple[object, object]] | None = None
try:
    from omlx.patches.deepseek_v41.metal41_engine import (
        DeepSeekV41Metal41Engine as _EngineCls,
    )
    from tests.test_o3b_wt2b_python_integration import (
        _build_synthetic_3l_mlx_model as _build_syn_fn,
    )

    DeepSeekV41Metal41Engine = _EngineCls
    _build_synthetic_3l_mlx_model = _build_syn_fn
except ImportError:
    pass

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SDK_PATH = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"
K_DIM = 5120
K_INTER = 2304

# Standalone ObjC++20 GPU harness compiled against the REAL p3/p4/p8 dispatchers (zero stubs!).
_NP4_HARNESS_OBJCXX = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "include/v41_metal41_abi.h"
#include "moe/moe_c4_b2_pack.h"
#include "moe/moe_dispatch.h"
#include "dense/dense_mxfp8_dispatch.h"
#include "mhc/mhc_gate_multiseq_dispatch.h"

namespace {

struct HarnessCtx {
    id<MTLDevice> device = nil;
    id<MTL4CommandQueue> q4 = nil;
    id<MTL4CommandAllocator> alloc4 = nil;
    id<MTL4CommandBuffer> cb4 = nil;
    id<MTL4ArgumentTable> arg_table = nil;
    id<MTLSharedEvent> ev = nil;
    uint64_t ev_val = 0ull;
    omlx::v41::moe::MoeDispatcher moe;
    omlx::v41::p4::DenseMxfp8Dispatcher dense;
    v41::p8::MhcGateMultiSeqDispatcher p8;
    std::string metal41_root;
};

struct HarnessScratch {
    id<MTLBuffer> x_sorted = nil, hq = nil, y_sorted = nil;
    id<MTLBuffer> counts = nil, offsets = nil, cursor = nil;
    id<MTLBuffer> tok_sorted = nil, rw_sorted = nil, inv_order = nil;
    id<MTLBuffer> tiles_bucket = nil, indirect = nil, dargs = nil;
    id<MTLBuffer> b1_out_routed = nil, b1_sh_g = nil, b1_sh_u = nil, b1_sh_w2 = nil;
    id<MTLBuffer> dense_part = nil, dense_gm = nil, dense_gv = nil;
    omlx::v41::moe::MoeScratchAddrs addrs{};

    bool alloc(id<MTLDevice> dev, uint32_t max_B, uint32_t topk) {
        const size_t M_slots = size_t(max_B) * size_t(topk);
        const size_t M_pad = M_slots + 64u;
        auto mk = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:std::max<size_t>(bytes, 256u)
                                    options:MTLResourceStorageModeShared];
        };
        x_sorted      = mk(M_pad * kDim * 2u);
        hq            = mk(M_pad * kMoeInter * 2u);
        y_sorted      = mk(M_pad * kDim * 2u);
        counts        = mk(kNumExperts * 4u);
        offsets       = mk(kNumExperts * 4u);
        cursor        = mk(kNumExperts * 4u);
        tok_sorted    = mk(M_slots * 4u);
        rw_sorted     = mk(M_slots * 4u);
        inv_order     = mk(M_slots * 4u);
        tiles_bucket  = mk(size_t(kP3NumBuckets) * kP3MaxTilesPerBucket * 16u);
        indirect      = mk(size_t(kP3NumIndirectSlots) * kP3IndirectStrideU32 * 4u);
        dargs         = mk(512u);
        b1_out_routed = mk(kDim * 4u);
        b1_sh_g       = mk(2u * kMoeInter * 4u);
        b1_sh_u       = mk(2u * kMoeInter * 4u);
        b1_sh_w2      = mk(2u * kDim * 4u);
        dense_part    = mk(64ULL << 20); // 64 MiB cap
        dense_gm      = mk(1024u);
        dense_gv      = mk(1024u);
        if (!x_sorted || !hq || !y_sorted || !counts || !offsets || !cursor ||
            !tok_sorted || !rw_sorted || !inv_order || !tiles_bucket || !indirect || !dargs ||
            !b1_out_routed || !b1_sh_g || !b1_sh_u || !b1_sh_w2 ||
            !dense_part || !dense_gm || !dense_gv) {
            return false;
        }
        addrs.x_sorted_gpu       = x_sorted.gpuAddress;
        addrs.hq_gpu             = hq.gpuAddress;
        addrs.y_sorted_gpu       = y_sorted.gpuAddress;
        addrs.expert_counts_gpu  = counts.gpuAddress;
        addrs.expert_offsets_gpu = offsets.gpuAddress;
        addrs.expert_cursor_gpu  = cursor.gpuAddress;
        addrs.tok_sorted_gpu     = tok_sorted.gpuAddress;
        addrs.rw_sorted_gpu      = rw_sorted.gpuAddress;
        addrs.inv_order_gpu      = inv_order.gpuAddress;
        addrs.tiles_bucket_gpu   = tiles_bucket.gpuAddress;
        addrs.indirect_args_gpu  = indirect.gpuAddress;
        addrs.dispatch_args_gpu  = dargs.gpuAddress;
        addrs.dispatch_args_cpu  = dargs.contents;
        addrs.b1_out_routed_gpu  = b1_out_routed.gpuAddress;
        addrs.b1_sh_part_g_gpu   = b1_sh_g.gpuAddress;
        addrs.b1_sh_part_u_gpu   = b1_sh_u.gpuAddress;
        addrs.b1_sh_w2_part_gpu  = b1_sh_w2.gpuAddress;
        return true;
    }

    void add_residency(id<MTLResidencySet> rset) const {
        for (id<MTLBuffer> b : {x_sorted, hq, y_sorted, counts, offsets, cursor,
                                tok_sorted, rw_sorted, inv_order, tiles_bucket, indirect, dargs,
                                b1_out_routed, b1_sh_g, b1_sh_u, b1_sh_w2,
                                dense_part, dense_gm, dense_gv}) {
            if (b) [rset addAllocation:b];
        }
    }
};

void emit_barrier(id<MTL4ComputeCommandEncoder> enc) {
    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
}

bool commit_and_wait(HarnessCtx* ctx) {
    id<MTL4CommandBuffer> cbs[1] = {ctx->cb4};
    [ctx->q4 commit:cbs count:1];
    ctx->ev_val += 1ull;
    [ctx->q4 signalEvent:ctx->ev value:ctx->ev_val];
    return [ctx->ev waitUntilSignaledValue:ctx->ev_val timeoutMS:30000] == YES;
}

} // namespace

extern "C" {

void* np4_harness_create(const char* metal41_root_dir, char* err_buf, size_t err_cap) {
    @autoreleasepool {
        auto* ctx = new HarnessCtx();
        ctx->metal41_root = metal41_root_dir ? metal41_root_dir : "";
        ctx->device = MTLCreateSystemDefaultDevice();
        if (!ctx->device) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil");
            delete ctx;
            return nullptr;
        }
        ctx->q4 = [ctx->device newMTL4CommandQueue];
        ctx->alloc4 = [ctx->device newCommandAllocator];
        ctx->cb4 = [ctx->device newCommandBuffer];
        ctx->ev = [ctx->device newSharedEvent];
        NSError* ns_err = nil;
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        ctx->arg_table = [ctx->device newArgumentTableWithDescriptor:atd error:&ns_err];
        if (!ctx->q4 || !ctx->alloc4 || !ctx->cb4 || !ctx->ev || !ctx->arg_table) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "Failed creating MTL4 runtime objects");
            delete ctx;
            return nullptr;
        }
        std::string err;
        if (!ctx->moe.init(ctx->device, ctx->metal41_root, err)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "moe.init: %s", err.c_str());
            delete ctx;
            return nullptr;
        }
        const std::string abi_h = ctx->metal41_root + "/include/v41_metal41_abi.h";
        const std::string p4_h  = ctx->metal41_root + "/dense/dense_mxfp8_dispatch.h";
        const std::string p4_m  = ctx->metal41_root + "/shaders/p4_dense_mxfp8_nax.metal";
        if (!ctx->dense.initialize(ctx->device, abi_h, p4_h, p4_m, &err)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "dense.initialize: %s", err.c_str());
            delete ctx;
            return nullptr;
        }
        const std::string p8_m = ctx->metal41_root + "/shaders/p8_mhc_gate_w0p3v2.metal";
        if (!ctx->p8.initialize(ctx->device, p8_m.c_str(), &err)) {
            if (err_buf && err_cap) std::snprintf(err_buf, err_cap, "p8.initialize: %s", err.c_str());
            delete ctx;
            return nullptr;
        }
        return ctx;
    }
}

void np4_harness_destroy(void* ptr) {
    delete static_cast<HarnessCtx*>(ptr);
}

int np4_run_batched_inspect(
    void* raw_ctx,
    uint32_t num_experts,
    uint32_t B,
    uint32_t topk,
    uint8_t scale_mode,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    uint8_t allow_direct_m16,
    uint8_t unique_topk_per_tok,
    uint8_t force_nax_no_mr4,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint32_t* topk_ids,
    const float* topk_w,
    const uint32_t* w13_tiles, size_t w13_bytes,
    const uint8_t*  w13_csr,   size_t w13_csr_bytes,
    const uint32_t* w2_tiles,  size_t w2_bytes,
    const uint8_t*  w2_csr,    size_t w2_csr_bytes,
    uint16_t* out_bf16,
    uint32_t* out_ind_42)
{
    auto* ctx = static_cast<HarnessCtx*>(raw_ctx);
    if (!ctx || B == 0u || num_experts == 0u || topk == 0u) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        id<MTLBuffer> bX   = [dev newBufferWithBytes:x_bf16 length:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds = [dev newBufferWithBytes:topk_ids length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts = [dev newBufferWithBytes:topk_w length:size_t(B) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13 = [dev newBufferWithBytes:w13_tiles length:w13_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2  = [dev newBufferWithBytes:w2_tiles length:w2_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC13 = (w13_csr && w13_csr_bytes) ? [dev newBufferWithBytes:w13_csr length:w13_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bC2  = (w2_csr && w2_csr_bytes)   ? [dev newBufferWithBytes:w2_csr length:w2_csr_bytes options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> bOut = [dev newBufferWithLength:size_t(B) * kDim * 2u options:MTLResourceStorageModeShared];
        HarnessScratch sc;
        if (!sc.alloc(dev, B, topk)) return -2;

        // Poison ALL 42 indirect_args uint32s to prove count_bucket overwrites ind[0..41] cleanly!
        auto* ind_cpu = static_cast<uint32_t*>(sc.indirect.contents);
        for (uint32_t i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) {
            ind_cpu[i] = 0xDEADBEEFu;
        }

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 48;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;
        for (id<MTLBuffer> b : {bX, bIds, bWts, bW13, bW2, bC13, bC2, bOut}) {
            if (b) [rset addAllocation:b];
        }
        sc.add_residency(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs lwp{};
        lwp.w13_moe_tiles    = bW13.gpuAddress;
        lwp.w2_moe_tiles     = bW2.gpuAddress;
        lwp.w13_b2_delta_csr = bC13 ? bC13.gpuAddress : 0ull;
        lwp.w2_b2_delta_csr  = bC2  ? bC2.gpuAddress  : 0ull;
        lwp.c4_exp_base      = c4_exp_base_w13;
        lwp.c4_exp_base_w2   = c4_exp_base_w2;
        lwp.moe_scale_mode   = scale_mode;

        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> enc = [ctx->cb4 computeCommandEncoder];
        ctx->moe.encode_batched(
            enc, ctx->arg_table, lwp, sc.addrs, B, num_experts,
            bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut.gpuAddress,
            0ull, swiglu_limit, /*poison_inv=*/true, topk,
            allow_direct_m16 != 0u, unique_topk_per_tok != 0u, force_nax_no_mr4 != 0u);
        [enc endEncoding];
        [ctx->cb4 endCommandBuffer];
        const bool ok = commit_and_wait(ctx);
        [ctx->q4 removeResidencySet:rset];
        if (!ok) return -20;

        std::memcpy(out_bf16, bOut.contents, size_t(B) * kDim * 2u);
        if (out_ind_42) {
            std::memcpy(out_ind_42, ind_cpu, size_t(kP3NumIndirectSlots) * kP3IndirectStrideU32 * 4u);
        }
        return 0;
    }
}

int np4_run_mtp_tn1_schedule_l_vs_batched(
    void* raw_ctx,
    uint32_t num_experts,
    uint32_t topk,
    uint8_t c4_exp_base_w13,
    uint8_t c4_exp_base_w2,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const float* gate_w_fp32,
    const float* gate_b_fp32,
    const uint8_t* sh_w1_fp8, const uint8_t* sh_s1_2d,
    const uint8_t* sh_w3_fp8, const uint8_t* sh_s3_2d,
    const uint8_t* sh_w2_fp8, const uint8_t* sh_s2_2d,
    const uint32_t* w13_tiles, size_t w13_bytes,
    const uint32_t* w2_tiles,  size_t w2_bytes,
    uint16_t* out_sched_l_bf16,
    uint16_t* out_batched_bf16,
    uint32_t* out_batched_dispatches)
{
    auto* ctx = static_cast<HarnessCtx*>(raw_ctx);
    if (!ctx || num_experts == 0u || topk == 0u) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        id<MTLBuffer> bX    = [dev newBufferWithBytes:x_bf16 length:kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGW   = [dev newBufferWithBytes:gate_w_fp32 length:size_t(num_experts) * kDim * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGB   = [dev newBufferWithBytes:gate_b_fp32 length:size_t(num_experts) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bLog  = [dev newBufferWithLength:size_t(num_experts) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithLength:size_t(topk) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts  = [dev newBufferWithLength:size_t(topk) * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGP   = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSw1  = [dev newBufferWithBytes:sh_w1_fp8 length:size_t(kMoeInter) * kDim options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSs1  = [dev newBufferWithBytes:sh_s1_2d length:size_t(kMoeInter / 32u) * (kDim / 32u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSw3  = [dev newBufferWithBytes:sh_w3_fp8 length:size_t(kMoeInter) * kDim options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSs3  = [dev newBufferWithBytes:sh_s3_2d length:size_t(kMoeInter / 32u) * (kDim / 32u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSw2  = [dev newBufferWithBytes:sh_w2_fp8 length:size_t(kDim) * kMoeInter options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSs2  = [dev newBufferWithBytes:sh_s2_2d length:size_t(kDim / 32u) * (kMoeInter / 32u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bShH  = [dev newBufferWithLength:kMoeInter * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bShO  = [dev newBufferWithLength:kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13  = [dev newBufferWithBytes:w13_tiles length:w13_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2   = [dev newBufferWithBytes:w2_tiles length:w2_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutL = [dev newBufferWithLength:kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutB = [dev newBufferWithLength:kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGv13 = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGv2  = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
        HarnessScratch sc;
        if (!sc.alloc(dev, 4u, topk)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 64;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;
        for (id<MTLBuffer> b : {bX, bGW, bGB, bLog, bIds, bWts, bGP,
                                bSw1, bSs1, bSw3, bSs3, bSw2, bSs2, bShH, bShO,
                                bW13, bW2, bOutL, bOutB, bGv13, bGv2}) {
            if (b) [rset addAllocation:b];
        }
        sc.add_residency(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs lwp{};
        lwp.w13_moe_tiles  = bW13.gpuAddress;
        lwp.w2_moe_tiles   = bW2.gpuAddress;
        lwp.shared_w1_w    = bSw1.gpuAddress;
        lwp.shared_w3_w    = bSw3.gpuAddress;
        lwp.shared_w2_w    = bSw2.gpuAddress;
        lwp.shared_w1_s2d  = bSs1.gpuAddress;
        lwp.shared_w3_s2d  = bSs3.gpuAddress;
        lwp.shared_w2_s2d  = bSs2.gpuAddress;
        lwp.c4_exp_base    = c4_exp_base_w13;
        lwp.c4_exp_base_w2 = c4_exp_base_w2;
        lwp.moe_scale_mode = 0u;

        P8GateParams gp{};
        gp.m_rows = 1u; gp.d_dim = kDim; gp.n_experts = num_experts; gp.topk = topk;
        gp.score_func = 0u; gp.norm_topk_prob = 1u; gp.has_vl_bias = 0u;
        gp.gate_temp = 1.0f; gp.route_scale = 1.0f; gp.norm_eps = 1e-20f;
        std::memcpy(bGP.contents, &gp, sizeof(gp));

        // 1) True 4-phase MTP t_n==1 Schedule L (has_shared_mode=2u, matching exec.mm!)
        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> encL = [ctx->cb4 computeCommandEncoder];
        ctx->moe.prepare_b1_args(
            lwp, sc.addrs, bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOutL.gpuAddress,
            /*has_shared_mode=*/2u, swiglu_limit, topk, num_experts);
        if (!ctx->p8.encode_gate_stage_a_mtl4(encL, ctx->arg_table, gp,
                bX.gpuAddress, bGW.gpuAddress, bLog.gpuAddress, bGP.gpuAddress)) {
            [encL endEncoding]; [ctx->cb4 endCommandBuffer]; [ctx->q4 removeResidencySet:rset];
            return -10;
        }
        ctx->moe.encode_b1_shared_w13(encL, ctx->arg_table, sc.addrs);
        emit_barrier(encL);
        if (!ctx->p8.encode_gate_stage_b_mtl4(encL, ctx->arg_table, gp,
                bLog.gpuAddress, bGB.gpuAddress, bGB.gpuAddress, 0ull,
                bIds.gpuAddress, bWts.gpuAddress, bGP.gpuAddress)) {
            [encL endEncoding]; [ctx->cb4 endCommandBuffer]; [ctx->q4 removeResidencySet:rset];
            return -11;
        }
        emit_barrier(encL);
        ctx->moe.encode_b1_w13_only(encL, ctx->arg_table, lwp, sc.addrs, topk);
        ctx->moe.encode_b1_shared_w2(encL, ctx->arg_table, sc.addrs);
        emit_barrier(encL);
        ctx->moe.encode_b1_w2_160tg_6sg_fused_add(encL, ctx->arg_table, lwp, sc.addrs, topk);
        [encL endEncoding];
        [ctx->cb4 endCommandBuffer];
        if (!commit_and_wait(ctx)) {
            [ctx->q4 removeResidencySet:rset];
            return -21;
        }

        // 2) Reference: standalone P4 SharedW13SwiGLU + encode_batched_with_shared_w2 (same topk ids/wts!)
        auto* gv13 = static_cast<P4DenseGemvArgs*>(bGv13.contents);
        std::memset(gv13, 0, sizeof(*gv13));
        gv13->x_ptr = bX.gpuAddress; gv13->w_ptr = bSw1.gpuAddress; gv13->s2d_ptr = bSs1.gpuAddress;
        gv13->w2_ptr = bSw3.gpuAddress; gv13->s2d_2_ptr = bSs3.gpuAddress; gv13->y_ptr = bShH.gpuAddress;
        gv13->B = 1u; gv13->N = kMoeInter; gv13->N1 = kMoeInter; gv13->K = kDim;
        gv13->K_u4 = kDim / 16u; gv13->K32 = kDim / 32u; gv13->swiglu_limit = swiglu_limit;

        auto* gv2 = static_cast<P4DenseGemvArgs*>(bGv2.contents);
        std::memset(gv2, 0, sizeof(*gv2));
        gv2->x_ptr = bShH.gpuAddress; gv2->w_ptr = bSw2.gpuAddress; gv2->s2d_ptr = bSs2.gpuAddress;
        gv2->y_ptr = bShO.gpuAddress;
        gv2->B = 1u; gv2->N = kDim; gv2->N1 = kDim; gv2->K = kMoeInter;
        gv2->K_u4 = kMoeInter / 16u; gv2->K32 = kMoeInter / 32u; gv2->swiglu_limit = swiglu_limit;

        uint32_t routed_disp = 0u;
        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> encB = [ctx->cb4 computeCommandEncoder];
        ctx->dense.encode_gemv_b1to3(encB, ctx->arg_table,
            omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU, 1u, kMoeInter, kDim, bGv13.gpuAddress);
        emit_barrier(encB);
        routed_disp = ctx->moe.encode_batched_with_shared_w2(
            encB, ctx->arg_table, lwp, sc.addrs, 1u, num_experts,
            bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOutB.gpuAddress, bShO.gpuAddress,
            [&](id<MTL4ComputeCommandEncoder> e) {
                ctx->dense.encode_gemv_b1to3(e, ctx->arg_table,
                    omlx::v41::p4::DenseOpKind::kSharedW2, 1u, kDim, kMoeInter, bGv2.gpuAddress);
            },
            swiglu_limit, /*poison_inv=*/false, topk, /*allow_direct_m16=*/true);
        [encB endEncoding];
        [ctx->cb4 endCommandBuffer];
        const bool okB = commit_and_wait(ctx);
        [ctx->q4 removeResidencySet:rset];
        if (!okB) return -22;

        std::memcpy(out_sched_l_bf16, bOutL.contents, kDim * 2u);
        std::memcpy(out_batched_bf16, bOutB.contents, kDim * 2u);
        if (out_batched_dispatches) *out_batched_dispatches = routed_disp;
        return 0;
    }
}

int np4_run_pipelined_shared_w2_parity(
    void* raw_ctx,
    uint32_t num_experts,
    uint32_t M,
    uint32_t topk,
    float swiglu_limit,
    const uint16_t* x_bf16,
    const uint16_t* sh_h_bf16,
    const uint8_t*  sh_w2_fp8, const uint8_t* sh_s2_2d,
    const uint32_t* topk_ids,
    const float*    topk_w,
    const uint32_t* w13_tiles, size_t w13_bytes,
    const uint32_t* w2_tiles,  size_t w2_bytes,
    uint16_t* out_pipe_bf16,
    uint16_t* out_sep_bf16,
    uint32_t* out_pipe_dispatches)
{
    auto* ctx = static_cast<HarnessCtx*>(raw_ctx);
    if (!ctx || M == 0u || num_experts == 0u || topk == 0u) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        id<MTLBuffer> bX    = [dev newBufferWithBytes:x_bf16 length:size_t(M) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bShH  = [dev newBufferWithBytes:sh_h_bf16 length:size_t(M) * kMoeInter * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSw2  = [dev newBufferWithBytes:sh_w2_fp8 length:size_t(kDim) * kMoeInter options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSs2  = [dev newBufferWithBytes:sh_s2_2d length:size_t(kDim / 32u) * (kMoeInter / 32u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIds  = [dev newBufferWithBytes:topk_ids length:size_t(M) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWts  = [dev newBufferWithBytes:topk_w length:size_t(M) * topk * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW13  = [dev newBufferWithBytes:w13_tiles length:w13_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2   = [dev newBufferWithBytes:w2_tiles length:w2_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bShO1 = [dev newBufferWithLength:size_t(M) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bShO2 = [dev newBufferWithLength:size_t(M) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut1 = [dev newBufferWithLength:size_t(M) * kDim * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut2 = [dev newBufferWithLength:size_t(M) * kDim * 2u options:MTLResourceStorageModeShared];
        HarnessScratch sc;
        if (!sc.alloc(dev, M, topk)) return -2;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 64;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;
        for (id<MTLBuffer> b : {bX, bShH, bSw2, bSs2, bIds, bWts, bW13, bW2, bShO1, bShO2, bOut1, bOut2}) {
            if (b) [rset addAllocation:b];
        }
        sc.add_residency(rset);
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        LayerWeightPtrs lwp{};
        lwp.w13_moe_tiles  = bW13.gpuAddress;
        lwp.w2_moe_tiles   = bW2.gpuAddress;
        lwp.shared_w2_w    = bSw2.gpuAddress;
        lwp.shared_w2_s2d  = bSs2.gpuAddress;
        lwp.c4_exp_base    = kC4ExpBaseDefault;
        lwp.c4_exp_base_w2 = kC4ExpBaseDefault;
        lwp.moe_scale_mode = 0u;

        const auto plan = omlx::v41::p4::select_shared_w2_pipelined_regime(M, kDim, kMoeInter, false);
        auto* gm = static_cast<P4DenseGemmArgs*>(sc.dense_gm.contents);
        std::memset(gm, 0, sizeof(*gm));
        gm->a_ptr = bShH.gpuAddress; gm->b_ptr = bSw2.gpuAddress; gm->bs2d_ptr = bSs2.gpuAddress;
        gm->c_ptr = bShO1.gpuAddress; gm->part_ptr = sc.dense_part.gpuAddress;
        gm->M = M; gm->N = kDim; gm->N1 = kDim; gm->K = kMoeInter;
        gm->SK = (plan.sk >= 1u) ? plan.sk : 1u; gm->K_chunk = kMoeInter / gm->SK;
        gm->swizzle_g = plan.swizzle_g; gm->swiglu_limit = swiglu_limit;

        auto* gv = static_cast<P4DenseGemvArgs*>(sc.dense_gv.contents);
        std::memset(gv, 0, sizeof(*gv));
        gv->x_ptr = bShH.gpuAddress; gv->w_ptr = bSw2.gpuAddress; gv->s2d_ptr = bSs2.gpuAddress;
        gv->y_ptr = bShO1.gpuAddress;
        gv->B = M; gv->N = kDim; gv->N1 = kDim; gv->K = kMoeInter;
        gv->K_u4 = kMoeInter / 16u; gv->K32 = kMoeInter / 32u; gv->swiglu_limit = swiglu_limit;

        // 1) Zero-barrier O3B-P2 pipelined SharedW2 inside encode_batched_with_shared_w2
        uint32_t sh_pipe = 0u;
        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> e1 = [ctx->cb4 computeCommandEncoder];
        const uint32_t routed_pipe = ctx->moe.encode_batched_with_shared_w2(
            e1, ctx->arg_table, lwp, sc.addrs, M, num_experts,
            bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut1.gpuAddress, bShO1.gpuAddress,
            [&](id<MTL4ComputeCommandEncoder> e) {
                sh_pipe += ctx->dense.encode_nax_gemm_part_only(
                    e, ctx->arg_table, omlx::v41::p4::DenseOpKind::kSharedW2,
                    M, kDim, kMoeInter, sc.dense_gm.gpuAddress, &plan, sc.dense_gv.gpuAddress);
            },
            swiglu_limit, false, topk, /*allow_direct_m16=*/true, /*unique_topk_per_tok=*/true,
            [&](id<MTL4ComputeCommandEncoder> e) {
                sh_pipe += ctx->dense.encode_nax_splitk_reduce_only(
                    e, ctx->arg_table, omlx::v41::p4::DenseOpKind::kSharedW2,
                    M, kDim, kMoeInter, sc.dense_gm.gpuAddress, &plan);
            });
        const uint32_t d_pipe = routed_pipe + sh_pipe;
        [e1 endEncoding];
        [ctx->cb4 endCommandBuffer];
        if (!commit_and_wait(ctx)) {
            [ctx->q4 removeResidencySet:rset];
            return -23;
        }

        // 2) Separate non-pipelined baseline: full SharedW2 -> barrier -> encode_batched
        gm->c_ptr = bShO2.gpuAddress;
        gv->y_ptr = bShO2.gpuAddress;
        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> e2 = [ctx->cb4 computeCommandEncoder];
        if (plan.regime == omlx::v41::p4::DenseRegime::kDecodeGemvB1to3) {
            ctx->dense.encode_gemv_b1to3(
                e2, ctx->arg_table, omlx::v41::p4::DenseOpKind::kSharedW2,
                M, kDim, kMoeInter, sc.dense_gv.gpuAddress);
        } else {
            ctx->dense.encode_nax_gemm(
                e2, ctx->arg_table, omlx::v41::p4::DenseOpKind::kSharedW2,
                M, kDim, kMoeInter, sc.dense_gm.gpuAddress, &plan);
        }
        emit_barrier(e2);
        ctx->moe.encode_batched(
            e2, ctx->arg_table, lwp, sc.addrs, M, num_experts,
            bX.gpuAddress, bIds.gpuAddress, bWts.gpuAddress, bOut2.gpuAddress, bShO2.gpuAddress,
            swiglu_limit, false, topk, true, true, false);
        [e2 endEncoding];
        [ctx->cb4 endCommandBuffer];
        const bool ok2 = commit_and_wait(ctx);
        [ctx->q4 removeResidencySet:rset];
        if (!ok2) return -24;

        std::memcpy(out_pipe_bf16, bOut1.contents, size_t(M) * kDim * 2u);
        std::memcpy(out_sep_bf16, bOut2.contents, size_t(M) * kDim * 2u);
        if (out_pipe_dispatches) *out_pipe_dispatches = d_pipe;
        return 0;
    }
}

static inline float np4_bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t np4_f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

static inline float np4_fp8_e4m3fn_to_f32(uint8_t bits) {
    const uint32_t s = uint32_t(bits >> 7) & 1u;
    const uint32_t e = uint32_t(bits >> 3) & 0xFu;
    const uint32_t m = uint32_t(bits) & 0x7u;
    if (e == 0u && m == 0u) return s ? -0.0f : 0.0f;
    if (e == 0xFu && m == 0x7u) return 0.0f;
    float val = (e == 0u)
        ? std::ldexp(float(m) / 8.0f, -6)
        : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return s ? -val : val;
}

static inline float np4_ue8m0_to_f32(uint8_t sc) {
    if (sc == 255u) return 0.0f;
    return std::ldexp(1.0f, int(sc) - 127);
}

int np4_run_gemv_zero_addr_and_wqb_rope_b6(
    void* ptr,
    uint32_t* out_zero_addr_dispatches,
    uint32_t* out_core_psos,
    uint32_t* out_total_psos,
    uint32_t* out_b6_dispatches,
    uint32_t* out_oob_violations,
    double* out_max_rel_l2)
{
    auto* ctx = static_cast<HarnessCtx*>(ptr);
    if (!ctx) return -1;
    @autoreleasepool {
        if (out_core_psos) *out_core_psos = ctx->moe.num_psos_compiled();
        if (out_total_psos) *out_total_psos = ctx->moe.num_psos_total_compiled();

        id<MTLDevice> dev = ctx->device;
        constexpr uint32_t N = 512u;
        constexpr uint32_t K = 1280u;
        constexpr uint32_t MAX_M = 6u;
        constexpr size_t CANARY_BYTES = 256u;

        id<MTLBuffer> bX   = [dev newBufferWithLength:size_t(MAX_M) * K * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW   = [dev newBufferWithLength:size_t(N) * K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS   = [dev newBufferWithLength:size_t(N / 32u) * (K / 32u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCos = [dev newBufferWithLength:size_t(MAX_M) * kRopePairs * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSin = [dev newBufferWithLength:size_t(MAX_M) * kRopePairs * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:size_t(MAX_M) * N * 2u + 2u * CANARY_BYTES options:MTLResourceStorageModeShared];
        id<MTLBuffer> bArg = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
        if (!bX || !bW || !bS || !bCos || !bSin || !bOut || !bArg) return -2;

        uint32_t seed = 0x4B514236u;
        auto next_u32 = [&]() -> uint32_t {
            seed = seed * 1664525u + 1013904223u;
            return seed;
        };
        auto* x_u16 = static_cast<uint16_t*>(bX.contents);
        for (size_t i = 0u; i < size_t(MAX_M) * K; ++i) {
            const float v = (float(int(next_u32() & 0xFFFFu) - 32768) / 32768.0f) * 0.25f;
            x_u16[i] = np4_f32_to_bf16_rne(v);
        }
        auto* w_u8 = static_cast<uint8_t*>(bW.contents);
        for (size_t i = 0u; i < size_t(N) * K; ++i) {
            uint8_t b = uint8_t(next_u32() & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;
            w_u8[i] = b;
        }
        auto* s_u8 = static_cast<uint8_t*>(bS.contents);
        for (size_t i = 0u; i < size_t(N / 32u) * (K / 32u); ++i) {
            s_u8[i] = uint8_t(120u + (next_u32() % 5u));
        }
        auto* cos_f = static_cast<float*>(bCos.contents);
        auto* sin_f = static_cast<float*>(bSin.contents);
        for (uint32_t m = 0u; m < MAX_M; ++m) {
            for (uint32_t p = 0u; p < kRopePairs; ++p) {
                const float angle = float(m) * std::pow(10000.0f, -float(p) / float(kRopePairs));
                cos_f[size_t(m) * kRopePairs + p] = std::cos(angle);
                sin_f[size_t(m) * kRopePairs + p] = std::sin(angle);
            }
        }

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        if (!rset) return -3;
        for (id<MTLBuffer> b : {bX, bW, bS, bCos, bSin, bOut, bArg}) [rset addAllocation:b];
        [rset commit];
        [ctx->q4 addResidencySet:rset];

        // 1) Fail-closed zero gemv_args_gpu_addr check in GEMV regime (M=4 kSharedW2)
        uint32_t zero_disp = 99u;
        [ctx->alloc4 reset];
        [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
        id<MTL4ComputeCommandEncoder> e0 = [ctx->cb4 computeCommandEncoder];
        const auto plan_gemv = omlx::v41::p4::select_dense_regime(omlx::v41::p4::DenseOpKind::kSharedW2, 4u, kDim, kMoeInter);
        zero_disp = ctx->dense.encode_nax_gemm_part_only(
            e0, ctx->arg_table, omlx::v41::p4::DenseOpKind::kSharedW2, 4u, kDim, kMoeInter, 0ull, &plan_gemv, 0ull);
        [e0 endEncoding];
        [ctx->cb4 endCommandBuffer];
        if (!commit_and_wait(ctx)) {
            [ctx->q4 removeResidencySet:rset];
            return -10;
        }
        if (out_zero_addr_dispatches) *out_zero_addr_dispatches = zero_disp;

        // 2) k_p4_gemv_wqb_rope_n32_8sg_b6 dispatch + OOB canary + FP64 parity for M = 5, 6
        uint32_t oob = 0u;
        uint32_t b6_disp_sum = 0u;
        double max_rel = 0.0;
        for (uint32_t M : {5u, 6u}) {
            const size_t out_bytes = size_t(M) * N * 2u;
            auto* out_raw = static_cast<uint8_t*>(bOut.contents);
            std::memset(out_raw, 0xA5, CANARY_BYTES);
            std::memset(out_raw + CANARY_BYTES, 0x00, out_bytes);
            std::memset(out_raw + CANARY_BYTES + out_bytes, 0xA5, CANARY_BYTES);

            auto* va = static_cast<P4DenseGemvArgs*>(bArg.contents);
            std::memset(va, 0, sizeof(*va));
            va->x_ptr = bX.gpuAddress;
            va->w_ptr = bW.gpuAddress;
            va->s2d_ptr = bS.gpuAddress;
            va->y_ptr = bOut.gpuAddress + CANARY_BYTES;
            va->cos_ptr = bCos.gpuAddress;
            va->sin_ptr = bSin.gpuAddress;
            va->B = M;
            va->N = N;
            va->N1 = N;
            va->K = K;
            va->K_u4 = K / 16u;
            va->K32 = K / 32u;
            va->layer_idx = 0u;
            va->rope_pos_mode = kP4RopePosLinear;
            va->rope_mode = 0u;

            const auto plan_b6 = omlx::v41::p4::select_dense_regime(omlx::v41::p4::DenseOpKind::kWqBRope, M, N, K);
            [ctx->alloc4 reset];
            [ctx->cb4 beginCommandBufferWithAllocator:ctx->alloc4];
            id<MTL4ComputeCommandEncoder> e1 = [ctx->cb4 computeCommandEncoder];
            const uint32_t d = ctx->dense.encode_nax_gemm_part_only(
                e1, ctx->arg_table, omlx::v41::p4::DenseOpKind::kWqBRope, M, N, K, 0ull, &plan_b6, bArg.gpuAddress);
            b6_disp_sum += d;
            [e1 endEncoding];
            [ctx->cb4 endCommandBuffer];
            if (!commit_and_wait(ctx)) {
                [ctx->q4 removeResidencySet:rset];
                return -11;
            }
            for (size_t i = 0u; i < CANARY_BYTES; ++i) {
                if (out_raw[i] != 0xA5u) ++oob;
                if (out_raw[CANARY_BYTES + out_bytes + i] != 0xA5u) ++oob;
            }
            const auto* y_gpu = reinterpret_cast<const uint16_t*>(out_raw + CANARY_BYTES);
            double num = 0.0, den = 0.0;
            for (uint32_t m = 0u; m < M; ++m) {
                std::vector<float> pre_rope(N, 0.0f);
                for (uint32_t r = 0u; r < N; ++r) {
                    const uint32_t nt = r / 32u;
                    double acc = 0.0;
                    for (uint32_t kg = 0u; kg < K / 32u; ++kg) {
                        const double sc = double(np4_ue8m0_to_f32(s_u8[size_t(nt) * (K / 32u) + kg]));
                        double dot = 0.0;
                        for (uint32_t kk = 0u; kk < 32u; ++kk) {
                            const uint32_t k = kg * 32u + kk;
                            dot += double(np4_bf16_to_f32(x_u16[size_t(m) * K + k]))
                                 * double(np4_fp8_e4m3fn_to_f32(w_u8[size_t(r) * K + k]));
                        }
                        acc += dot * sc;
                    }
                    pre_rope[r] = float(acc);
                }
                for (uint32_t r = 0u; r < N; ++r) {
                    float ref_f = pre_rope[r];
                    const uint32_t d_in_head = r & (kHeadDim - 1u);
                    if (d_in_head >= (kHeadDim - kRopeHeadDim)) {
                        const uint32_t pair_idx = (d_in_head - (kHeadDim - kRopeHeadDim)) >> 1;
                        const float c = cos_f[size_t(m) * kRopePairs + pair_idx];
                        const float s = sin_f[size_t(m) * kRopePairs + pair_idx];
                        const float y0 = np4_bf16_to_f32(np4_f32_to_bf16_rne(pre_rope[r & ~1u]));
                        const float y1 = np4_bf16_to_f32(np4_f32_to_bf16_rne(pre_rope[r | 1u]));
                        ref_f = ((r & 1u) == 0u) ? (y0 * c - y1 * s) : (y0 * s + y1 * c);
                    }
                    const double ref_bf = double(np4_bf16_to_f32(np4_f32_to_bf16_rne(ref_f)));
                    const double got_bf = double(np4_bf16_to_f32(y_gpu[size_t(m) * N + r]));
                    const double diff = got_bf - ref_bf;
                    num += diff * diff;
                    den += ref_bf * ref_bf;
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-24));
            max_rel = std::max(max_rel, rel);
        }
        [ctx->q4 removeResidencySet:rset];
        if (out_b6_dispatches) *out_b6_dispatches = b6_disp_sum;
        if (out_oob_violations) *out_oob_violations = oob;
        if (out_max_rel_l2) *out_max_rel_l2 = max_rel;
        return 0;
    }
}

} // extern "C"
"""


class _V41P4Option3BReportC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("b4_wob_rel_l2", ctypes.c_double),
        ("b4_wob_max_ulp", ctypes.c_uint32),
        ("b4_dual_rel_l2", ctypes.c_double),
        ("b4_dual_max_ulp", ctypes.c_uint32),
        ("shared_w2_sk1_rel_l2", ctypes.c_double),
        ("shared_w2_sk1_dispatches", ctypes.c_uint32),
        ("inline_rope_gemv_b1_rel_l2", ctypes.c_double),
        ("inline_rope_gemv_bn_rel_l2", ctypes.c_double),
        ("inline_rope_nax_sk1_rel_l2", ctypes.c_double),
        ("inline_rope_nax_skn_rel_l2", ctypes.c_double),
        ("inline_rope_max_ulp", ctypes.c_uint32),
        ("oob_violations", ctypes.c_uint32),
    ]


class _V41P4CorrectnessReportC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("oob_canary_violations", ctypes.c_uint32),
        ("fp32_accum_rel_l2", ctypes.c_double),
        ("max_rel_l2_generic", ctypes.c_double),
        ("max_rel_l2_wqa_wkv", ctypes.c_double),
        ("max_rel_l2_wqb_rope_l0_10k", ctypes.c_double),
        ("max_rel_l2_wqb_rope_l2_40k", ctypes.c_double),
        ("max_rel_l2_wqb_multiseq", ctypes.c_double),
        ("max_rel_l2_woa_aq", ctypes.c_double),
        ("max_rel_l2_shared_swiglu", ctypes.c_double),
        ("max_rel_l2_b1_gemv", ctypes.c_double),
        ("max_rel_l2_b2_b3_gemv", ctypes.c_double),
        ("max_bf16_ulp_all_ops", ctypes.c_uint32),
        ("woa_m1_oob", ctypes.c_uint32),
        ("woa_m37_oob", ctypes.c_uint32),
        ("woa_m255_oob", ctypes.c_uint32),
        ("woa_m2048_oob", ctypes.c_uint32),
        ("all_ops_gm_matrix_cases_tested", ctypes.c_uint32),
        ("all_ops_gm_matrix_oob", ctypes.c_uint32),
        ("max_rel_l2_gm_overrides", ctypes.c_double),
        ("max_bf16_ulp_gm_overrides", ctypes.c_uint32),
        ("gemv_unaligned_n_cases_tested", ctypes.c_uint32),
        ("gemv_unaligned_n_oob", ctypes.c_uint32),
        ("max_rel_l2_gemv_unaligned_n", ctypes.c_double),
    ]


def _f32_to_bf16_u16(arr: npt.NDArray[np.float32]) -> npt.NDArray[np.uint16]:
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return np.asarray(u >> np.uint32(16), dtype=np.uint16)


def _bf16_u16_to_f32(arr: npt.NDArray[np.uint16]) -> npt.NDArray[np.float32]:
    return (np.asarray(arr, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _rand_valid_fp8(rng: np.random.Generator, shape: tuple[int, ...]) -> npt.NDArray[np.uint8]:
    """Generate random E4M3FN bytes with NaN encodings (0x7F / 0xFF) masked to finite 1.0 (0x38)."""
    arr = rng.integers(0, 256, shape, dtype=np.uint8)
    arr[(arr & np.uint8(0x7F)) == np.uint8(0x7F)] = np.uint8(0x38)
    return arr


def _vm_stat_snapshot() -> dict[str, float]:
    """Capture macOS vm_stat counters needed for NP-4 VM watchdog assertions."""
    out = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    m_ps = re.search(r"page size of (\d+) bytes", out)
    if not m_ps:
        raise RuntimeError(f"Failed to parse vm_stat page size:\n{out}")
    page_size = int(m_ps.group(1))

    def _grab(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s*(\d+)", out)
        if not m:
            raise RuntimeError(f"Failed to parse vm_stat counter {label!r}:\n{out}")
        return int(m.group(1))

    comp_pages = _grab("Pages occupied by compressor")
    return {
        "page_size": float(page_size),
        "pageouts": float(_grab("Pageouts")),
        "swapouts": float(_grab("Swapouts")),
        "comp_gib": (comp_pages * page_size) / float(1 << 30),
    }


@pytest.fixture(scope="module", autouse=True)
def np4_vm_stat_guard() -> Iterator[None]:
    """Assert zero pageout/swapout deltas and compressor bounds across the GPU suite."""
    before = _vm_stat_snapshot()
    yield
    after = _vm_stat_snapshot()
    pageouts_delta = int(after["pageouts"] - before["pageouts"])
    swapouts_delta = int(after["swapouts"] - before["swapouts"])
    comp_delta_gib = after["comp_gib"] - before["comp_gib"]
    comp_abs_gib = after["comp_gib"]
    assert pageouts_delta == 0, f"vm_stat pageouts delta != 0: {pageouts_delta}"
    assert swapouts_delta == 0, f"vm_stat swapouts delta != 0: {swapouts_delta}"
    assert comp_delta_gib <= 2.0, f"vm_stat compressor delta {comp_delta_gib:.3f} GiB > 2.0 GiB"
    assert comp_abs_gib <= 16.0, f"vm_stat compressor abs {comp_abs_gib:.3f} GiB > 16.0 GiB"


def _rel_l2(a_bf16: npt.NDArray[np.uint16], b_bf16: npt.NDArray[np.uint16]) -> float:
    fa = _bf16_u16_to_f32(a_bf16).astype(np.float64)
    fb = _bf16_u16_to_f32(b_bf16).astype(np.float64)
    return float(np.linalg.norm(fa - fb) / max(float(np.linalg.norm(fb)), 1e-12))


def _compile_dylib(out_dylib: Path, sources: list[Path]) -> ctypes.CDLL:
    cmd = [
        "clang++",
        "-std=c++20",
        "-O2",
        "-shared",
        "-fPIC",
        "-fobjc-arc",
        "-fobjc-arc-exceptions",
        "-isysroot",
        SDK_PATH,
        "-mmacosx-version-min=27.0",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{METAL41_ROOT}",
        f"-I{METAL41_ROOT / 'include'}",
        f"-I{METAL41_ROOT / 'moe'}",
        f"-I{METAL41_ROOT / 'dense'}",
        f"-I{METAL41_ROOT / 'mhc'}",
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-framework",
        "Accelerate",
        *[str(s) for s in sources],
        "-o",
        str(out_dylib),
    ]
    subprocess.run(cmd, check=True)
    return ctypes.CDLL(str(out_dylib))


@pytest.fixture(scope="module")
def np4_gpu_libs() -> Iterator[tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL, int]]:
    with tempfile.TemporaryDirectory(prefix="np4_gpu_fifo_") as td:
        tdir = Path(td)
        harness_mm = tdir / "np4_gpu_harness.mm"
        harness_mm.write_text(_NP4_HARNESS_OBJCXX, encoding="utf-8")
        p3_lib = _compile_dylib(
            tdir / "libnp4_p3.dylib",
            [
                METAL41_ROOT / "moe" / "moe_dispatch.mm",
                METAL41_ROOT / "moe" / "moe_c4_b2_pack.cpp",
                METAL41_ROOT / "moe" / "moe_tb2_pack.cpp",
            ],
        )
        p3_lib.v41_p3_pack_w13_c4.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint8,
        ]
        p3_lib.v41_p3_pack_w13_c4.restype = ctypes.c_uint64
        p3_lib.v41_p3_pack_w2_c4.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint8,
        ]
        p3_lib.v41_p3_pack_w2_c4.restype = ctypes.c_uint64
        p4_lib = _compile_dylib(tdir / "libnp4_p4.dylib", [METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.mm"])
        h_lib = _compile_dylib(
            tdir / "libnp4_harness.dylib",
            [
                harness_mm,
                METAL41_ROOT / "moe" / "moe_dispatch.mm",
                METAL41_ROOT / "moe" / "moe_c4_b2_pack.cpp",
                METAL41_ROOT / "moe" / "moe_tb2_pack.cpp",
                METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.mm",
                METAL41_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm",
            ],
        )
        h_lib.np4_harness_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        h_lib.np4_harness_create.restype = ctypes.c_void_p
        h_lib.np4_harness_destroy.argtypes = [ctypes.c_void_p]
        err = ctypes.create_string_buffer(2048)
        h_ctx = h_lib.np4_harness_create(str(METAL41_ROOT).encode(), err, len(err))
        assert h_ctx, f"np4_harness_create failed: {err.value.decode(errors='replace')}"
        try:
            yield p3_lib, p4_lib, h_lib, h_ctx
        finally:
            h_lib.np4_harness_destroy(h_ctx)


def _pack_sparse_b2(
    p3_lib: ctypes.CDLL,
    n_experts: int,
    w1: npt.NDArray[np.uint8],
    s1: npt.NDArray[np.uint8],
    w3: npt.NDArray[np.uint8],
    s3: npt.NDArray[np.uint8],
    w2: npt.NDArray[np.uint8],
    s2: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.uint32], bytes, npt.NDArray[np.uint32], bytes]:
    p3_lib.v41_p3_pack_w13_b2_sparse_dir.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    p3_lib.v41_p3_pack_w13_b2_sparse_dir.restype = ctypes.c_uint64
    p3_lib.v41_p3_pack_w2_b2_sparse_dir.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    p3_lib.v41_p3_pack_w2_b2_sparse_dir.restype = ctypes.c_uint64
    p3_lib.v41_p3_free_buf.argtypes = [ctypes.c_void_p]

    w13_b2 = np.empty(n_experts * 72 * 20 * 2080, dtype=np.uint32)
    w2_b2 = np.empty(n_experts * 80 * 9 * 2080, dtype=np.uint32)
    invalid_exp_base = (1 << 64) - 1
    p13 = ctypes.c_void_p()
    z13 = ctypes.c_size_t()
    p2 = ctypes.c_void_p()
    z2 = ctypes.c_size_t()
    esc13 = p3_lib.v41_p3_pack_w13_b2_sparse_dir(
        n_experts, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data,
        w13_b2.ctypes.data, ctypes.byref(p13), ctypes.byref(z13),
    )
    esc2 = p3_lib.v41_p3_pack_w2_b2_sparse_dir(
        n_experts, w2.ctypes.data, s2.ctypes.data,
        w2_b2.ctypes.data, ctypes.byref(p2), ctypes.byref(z2),
    )
    try:
        assert esc13 != invalid_exp_base, "v41_p3_pack_w13_b2_sparse_dir failed (returned kP3C4InvalidExpBase)"
        assert esc2 != invalid_exp_base, "v41_p3_pack_w2_b2_sparse_dir failed (returned kP3C4InvalidExpBase)"
        assert p13.value and z13.value > 0, "v41_p3_pack_w13_b2_sparse_dir produced empty CSR directory"
        assert p2.value and z2.value > 0, "v41_p3_pack_w2_b2_sparse_dir produced empty CSR directory"
        c13 = ctypes.string_at(p13.value, z13.value)
        c2 = ctypes.string_at(p2.value, z2.value)
    finally:
        if p13.value:
            p3_lib.v41_p3_free_buf(p13)
        if p2.value:
            p3_lib.v41_p3_free_buf(p2)
    return w13_b2, c13, w2_b2, c2


def _make_topk_with_counts(batch: int, topk: int, counts: list[int], n_experts: int) -> npt.NDArray[np.uint32]:
    """Assign exact per-expert counts with strictly unique experts per token row."""
    assert sum(counts) == batch * topk
    assert len(counts) <= n_experts
    rem = list(counts)
    ids = np.zeros((batch, topk), dtype=np.uint32)
    for b in range(batch):
        # Pick topk distinct experts with largest remaining quota (guarantees feasibility on valid counts).
        avail = sorted([e for e, c in enumerate(rem) if c > 0], key=lambda e: (-rem[e], e))
        assert len(avail) >= topk, f"Cannot place unique topk={topk} at row {b}: rem={rem}"
        for k in range(topk):
            e = avail[k]
            ids[b, k] = np.uint32(e)
            rem[e] -= 1
    assert all(c == 0 for c in rem)
    return ids


def test_gpu_fast_r1_decode_transactional_rollback_and_page_boundary() -> None:
    """Suite (a): fast_r1_decode c_b==0 rollback, ring wrap slot 0, 128-row page boundary 0 leaks, mixed B=2."""
    assert DeepSeekV41Metal41Engine is not None and _build_synthetic_3l_mlx_model is not None
    _, lm = _build_synthetic_3l_mlx_model(seed=404)
    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        eng.load_from_mlx_model(lm, n_kv_pages_cap=2048, promote_engram_to_ram=False)
        init_sum = eng._integrated.init_summary()
        assert init_sum["p3_pso_count"] == 31
        assert init_sum["p3_pso_total_count"] == 105

        # 1) old_pos=-1 -> new_pos=0: allocates r=1 lp=0; c_b==0 rollback frees lp=0 (0 leaked pages!).
        s0 = eng.allocate_slot()
        free_before = eng.reservation_fcfs_stats()["free_kv_pages"]
        eng.step_verify_tree_batch(
            input_ids=np.array([17], dtype=np.int32),
            seq_lens=[1], seq_start_pos=[0], seq_slot_ids=[s0],
            transactional_verify=True,
        )
        assert eng.get_slot_pos(s0) == 0
        eng.commit_verify_accepted([0], [[]], slot_ids=[s0])
        assert eng.get_slot_pos(s0) == -1
        assert eng.reservation_fcfs_stats()["free_kv_pages"] == free_before
        eng.free_slot(s0)

        # Helper: compare c_b==0 rollback + re-decode against untouched twin slot!
        def check_ctx_rollback(prefill_toks: list[int], next_tok: int, probe_tok: int) -> None:
            sa, sb = eng.allocate_slot(), eng.allocate_slot()
            ids = np.array(prefill_toks * 2, dtype=np.int32)
            seq_len = len(prefill_toks)
            eng.forward_multiseq_prefill(
                input_ids=ids,
                multiseq_meta={
                    "num_seqs": 2, "seq_lens": [seq_len, seq_len], "seq_start_pos": [0, 0],
                    "slot_ids": [sa, sb], "emit_logit_mask": [1, 1],
                },
                skip_logits=True,
            ) if seq_len > 0 else None
            free_pre = eng.reservation_fcfs_stats()["free_kv_pages"]
            assert eng.get_slot_pos(sa) == seq_len - 1
            assert eng.get_slot_pos(sb) == seq_len - 1

            # Speculative fast_r1_decode on sa -> reject (c_b==0)
            eng.step_verify_tree_batch(
                input_ids=np.array([probe_tok], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[seq_len], seq_slot_ids=[sa],
                transactional_verify=True,
            )
            eng.commit_verify_accepted([0], [[]], slot_ids=[sa])
            assert eng.get_slot_pos(sa) == seq_len - 1
            free_post = eng.reservation_fcfs_stats()["free_kv_pages"]
            assert free_post == free_pre, f"Leaked {free_pre - free_post} KV/Idx pages at ctx={seq_len}!"

            # Real decode on both sa (rolled back) and sb (untouched twin): exact logit parity!
            ra = eng.step_verify_tree_batch(
                input_ids=np.array([next_tok], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[seq_len], seq_slot_ids=[sa],
                transactional_verify=False, fused_argmax_lse=False,
            )
            rb = eng.step_verify_tree_batch(
                input_ids=np.array([next_tok], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[seq_len], seq_slot_ids=[sb],
                transactional_verify=False, fused_argmax_lse=False,
            )
            np.testing.assert_array_equal(ra["output_array"], rb["output_array"])
            eng.free_slot(sa)
            eng.free_slot(sb)

        # ctx=1 (odd new_pos=1, r=2 partial->lp=0 alloc), ctx=2 (even new_pos=2, r=2),
        # ctx=128 (new_pos=128 ring-wrap slot 0 + r=1 lp=1 boundary!),
        # ctx=256 (r=1 lp=2 boundary), ctx=257 (r=2 lp=1 boundary across src=0..2).
        for ctx_len in (1, 2, 128, 256, 257):
            prefill = [((i * 13 + 5) % 200) + 1 for i in range(ctx_len)]
            check_ctx_rollback(prefill, next_tok=42, probe_tok=99)

        # 2) Verify preempt_slot_to_host sees ZERO unused trailing page after ctx=128 boundary rollback!
        sp = eng.allocate_slot()
        eng.forward_multiseq_prefill(
            input_ids=np.array([(i % 200) + 1 for i in range(128)], dtype=np.int32),
            multiseq_meta={
                "num_seqs": 1, "seq_lens": [128], "seq_start_pos": [0],
                "slot_ids": [sp], "emit_logit_mask": [1],
            },
            skip_logits=True,
        )
        free_128 = eng.reservation_fcfs_stats()["free_kv_pages"]
        eng.step_verify_tree_batch(
            input_ids=np.array([77], dtype=np.int32),
            seq_lens=[1], seq_start_pos=[128], seq_slot_ids=[sp],
            transactional_verify=True,
        )
        # During pending stage, r=1 lp=1 was allocated (1 page fewer free)
        assert eng.reservation_fcfs_stats()["free_kv_pages"] == free_128 - 1
        eng.commit_verify_accepted([0], [[]], slot_ids=[sp])
        assert eng.reservation_fcfs_stats()["free_kv_pages"] == free_128
        pre = eng._integrated.preempt_slot_to_host(sp)
        assert pre["ok"] is True
        # Exactly 4 pages total across 4 KV sources (lp=0 only for r=2 x3 and r=1 x1; NO trailing lp=1!)
        assert pre["pages_freed"] == 4
        eng.free_slot(sp)

        # 3) Mixed B=2 ([c_b=1 commit, c_b=0 rollback]) + S1-M8 invalid commit rejection recovery!
        s1, s2 = eng.allocate_slot(), eng.allocate_slot()
        eng.forward_multiseq_prefill(
            input_ids=np.array([(i % 200) + 1 for i in range(128)] * 2, dtype=np.int32),
            multiseq_meta={
                "num_seqs": 2, "seq_lens": [128, 128], "seq_start_pos": [0, 0],
                "slot_ids": [s1, s2], "emit_logit_mask": [1, 1],
            },
            skip_logits=True,
        )
        free_mix = eng.reservation_fcfs_stats()["free_kv_pages"]
        eng.step_verify_tree_batch(
            input_ids=np.array([11, 22], dtype=np.int32),
            seq_lens=[1, 1], seq_start_pos=[128, 128], seq_slot_ids=[s1, s2],
            transactional_verify=True,
        )
        # S1-M8: reject invalid accepted_counts / mismatched accepted_nodes without breaking latch!
        with pytest.raises(RuntimeError):
            eng.commit_verify_accepted([2, 0], [[0], []], slot_ids=[s1, s2])
        with pytest.raises(RuntimeError):
            eng.commit_verify_accepted([1, 0], [[0]], slot_ids=[s1, s2])
        with pytest.raises(RuntimeError):
            eng.commit_verify_accepted([1, 0], [[], []], slot_ids=[s1, s2])
        with pytest.raises(RuntimeError):
            eng.commit_verify_accepted([1, 0], [[0, 1], []], slot_ids=[s1, s2])
        with pytest.raises(RuntimeError):
            eng.commit_verify_accepted([1, 0], [[0], [0]], slot_ids=[s1, s2])
        # Valid mixed commit: s1 commits (keeps lp=1), s2 rolls back (releases lp=1)!
        eng.commit_verify_accepted([1, 0], [[0], []], slot_ids=[s1, s2])
        assert eng.get_slot_pos(s1) == 128
        assert eng.get_slot_pos(s2) == 127
        assert eng.reservation_fcfs_stats()["free_kv_pages"] == free_mix - 1

        # Reject invalid non-trivial or mismatched R=1 tree metadata before stripping
        with pytest.raises(RuntimeError):
            eng.step_verify_tree_batch(
                input_ids=np.array([33], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[128], seq_slot_ids=[s2],
                transactional_verify=True, tree_anc_masks=[2],
            )
        with pytest.raises(RuntimeError):
            eng.step_verify_tree_batch(
                input_ids=np.array([33], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[128], seq_slot_ids=[s2],
                transactional_verify=True, tree_anc_masks=[1, 1],
            )
        with pytest.raises(RuntimeError):
            eng.step_verify_tree_batch(
                input_ids=np.array([33], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[128], seq_slot_ids=[s2],
                transactional_verify=True, tree_depths=[1],
            )
        with pytest.raises(RuntimeError):
            eng.step_verify_tree_batch(
                input_ids=np.array([33], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[128], seq_slot_ids=[s2],
                transactional_verify=True, tree_depths=[0, 0],
            )
        with pytest.raises(RuntimeError):
            eng.step_verify_tree_batch(
                input_ids=np.array([33], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[128], seq_slot_ids=[s2],
                transactional_verify=True, tree_parents=[0],
            )
        with pytest.raises(RuntimeError):
            eng.step_verify_tree_batch(
                input_ids=np.array([33], dtype=np.int32),
                seq_lens=[1], seq_start_pos=[128], seq_slot_ids=[s2],
                transactional_verify=True, tree_parents=[0xFFFF, 0xFFFF],
            )
        assert eng.get_slot_pos(s2) == 127
        eng.free_slot(s1)
        eng.free_slot(s2)


def test_gpu_mtp_tn1_schedule_l_parity(
    np4_gpu_libs: tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL, int],
) -> None:
    """Suite (b): MTP t_n==1 true 4-phase Schedule L (has_shared=2, topk=3, NE=128, 109/112) parity."""
    p3_lib, _, h_lib, h_ctx = np4_gpu_libs
    rng = np.random.default_rng(20261225)
    n_experts, topk = 128, 3
    populated = (0, 7, 19, 42, 63, 95, 111, 127)
    w1 = np.zeros((n_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w3 = np.zeros((n_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w2 = np.zeros((n_experts, K_DIM, K_INTER // 2), dtype=np.uint8)
    s1 = np.full((n_experts, K_INTER, K_DIM // 32), 109, dtype=np.uint8)
    s3 = np.full((n_experts, K_INTER, K_DIM // 32), 109, dtype=np.uint8)
    s2 = np.full((n_experts, K_DIM, K_INTER // 32), 112, dtype=np.uint8)
    for e in populated:
        w1[e] = rng.integers(0, 256, (K_INTER, K_DIM // 2), dtype=np.uint8)
        w3[e] = rng.integers(0, 256, (K_INTER, K_DIM // 2), dtype=np.uint8)
        w2[e] = rng.integers(0, 256, (K_DIM, K_INTER // 2), dtype=np.uint8)
        s1[e] = rng.integers(109, 125, (K_INTER, K_DIM // 32), dtype=np.uint8)
        s3[e] = rng.integers(109, 125, (K_INTER, K_DIM // 32), dtype=np.uint8)
        s2[e] = rng.integers(112, 128, (K_DIM, K_INTER // 32), dtype=np.uint8)

    w13_c4 = np.empty(n_experts * 72 * 40 * 1056, dtype=np.uint32)
    w2_c4 = np.empty(n_experts * 80 * 18 * 1056, dtype=np.uint32)
    assert p3_lib.v41_p3_pack_w13_c4(n_experts, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_c4.ctypes.data, 109) == 0
    assert p3_lib.v41_p3_pack_w2_c4(n_experts, w2.ctypes.data, s2.ctypes.data, w2_c4.ctypes.data, 112) == 0

    x_bf16 = _f32_to_bf16_u16(rng.standard_normal(K_DIM).astype(np.float32) * 0.25)
    gate_w = rng.standard_normal((n_experts, K_DIM)).astype(np.float32) * 0.05
    # Guarantee all top-3 routed experts are populated non-zero experts (never trivially zero-masked!)
    gate_b = np.full(n_experts, -5.0, dtype=np.float32)
    for e in (0, 7, 19):
        gate_b[e] = 10.0
    x_f32 = _bf16_u16_to_f32(x_bf16)
    logits = gate_w @ x_f32 + gate_b
    top3_ids = [int(i) for i in np.argsort(-logits)[:topk]]
    assert set(top3_ids) == {0, 7, 19} and all(e in populated for e in top3_ids), f"Unexpected top3_ids={top3_ids}"
    sh_w1 = _rand_valid_fp8(rng, (K_INTER, K_DIM))
    sh_s1 = rng.integers(115, 119, (K_INTER // 32, K_DIM // 32), dtype=np.uint8)
    sh_w3 = _rand_valid_fp8(rng, (K_INTER, K_DIM))
    sh_s3 = rng.integers(115, 119, (K_INTER // 32, K_DIM // 32), dtype=np.uint8)
    sh_w2 = _rand_valid_fp8(rng, (K_DIM, K_INTER))
    sh_s2 = rng.integers(116, 120, (K_DIM // 32, K_INTER // 32), dtype=np.uint8)

    out_l = np.empty(K_DIM, dtype=np.uint16)
    out_b = np.empty(K_DIM, dtype=np.uint16)
    disp = ctypes.c_uint32(0)
    h_lib.np4_run_mtp_tn1_schedule_l_vs_batched.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
    ]
    h_lib.np4_run_mtp_tn1_schedule_l_vs_batched.restype = ctypes.c_int
    rc = h_lib.np4_run_mtp_tn1_schedule_l_vs_batched(
        h_ctx, n_experts, topk, 109, 112, 10.0,
        x_bf16.ctypes.data, gate_w.ctypes.data, gate_b.ctypes.data,
        sh_w1.ctypes.data, sh_s1.ctypes.data, sh_w3.ctypes.data, sh_s3.ctypes.data,
        sh_w2.ctypes.data, sh_s2.ctypes.data,
        w13_c4.ctypes.data, w13_c4.nbytes, w2_c4.ctypes.data, w2_c4.nbytes,
        out_l.ctypes.data, out_b.ctypes.data, ctypes.byref(disp),
    )
    assert rc == 0
    # B=1, topk=3 (M_slots=3 <= 96, direct_m16): 1 build + 3 W13 + 3 W2 + 1 combine = 8
    assert disp.value == 8
    assert _rel_l2(out_l, out_b) <= 5e-3

    # Contrast check: zero-routed baseline (gate_b selecting only empty experts) must differ strongly,
    # proving routed non-zero experts actually contributed to out_l / out_b parity!
    gate_b_empty = np.full(n_experts, -5.0, dtype=np.float32)
    for e in (1, 2, 3):
        gate_b_empty[e] = 10.0
    out_l_empty = np.empty(K_DIM, dtype=np.uint16)
    out_b_empty = np.empty(K_DIM, dtype=np.uint16)
    rc_empty = h_lib.np4_run_mtp_tn1_schedule_l_vs_batched(
        h_ctx, n_experts, topk, 109, 112, 10.0,
        x_bf16.ctypes.data, gate_w.ctypes.data, gate_b_empty.ctypes.data,
        sh_w1.ctypes.data, sh_s1.ctypes.data, sh_w3.ctypes.data, sh_s3.ctypes.data,
        sh_w2.ctypes.data, sh_s2.ctypes.data,
        w13_c4.ctypes.data, w13_c4.nbytes, w2_c4.ctypes.data, w2_c4.nbytes,
        out_l_empty.ctypes.data, out_b_empty.ctypes.data, ctypes.byref(disp),
    )
    assert rc_empty == 0
    rel_routed_contrib = _rel_l2(out_l, out_l_empty)
    assert rel_routed_contrib > 0.1, (
        f"Routed experts had negligible contribution ({rel_routed_contrib:.6f}) vs zero-expert baseline"
    )


def test_gpu_7bucket_moe_bm16fast_directm16v2_mr1_forcenax(
    np4_gpu_libs: tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL, int],
) -> None:
    """Suite (c): BM16_fast (<=4 C4 / <=6 B2 vs >=8), direct_m16 v2, W2_mr1||MR4, force_nax_no_mr4, MTP B=20,24."""
    p3_lib, _, h_lib, h_ctx = np4_gpu_libs
    rng = np.random.default_rng(7777)
    n_experts = 48
    w1 = rng.integers(0, 256, (n_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w3 = rng.integers(0, 256, (n_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w2 = rng.integers(0, 256, (n_experts, K_DIM, K_INTER // 2), dtype=np.uint8)
    s1 = rng.integers(119, 123, (n_experts, K_INTER, K_DIM // 32), dtype=np.uint8)
    s3 = rng.integers(119, 123, (n_experts, K_INTER, K_DIM // 32), dtype=np.uint8)
    s2 = rng.integers(119, 123, (n_experts, K_DIM, K_INTER // 32), dtype=np.uint8)
    # Inject sparse escapes into B2 for realistic 14S2 CSR traversal
    s1[0, 0, 0] = 115
    s2[0, 0, 0] = 125

    w13_c4 = np.empty(n_experts * 72 * 40 * 1056, dtype=np.uint32)
    w2_c4 = np.empty(n_experts * 80 * 18 * 1056, dtype=np.uint32)
    assert p3_lib.v41_p3_pack_w13_c4(n_experts, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_c4.ctypes.data, 113) == 0
    assert p3_lib.v41_p3_pack_w2_c4(n_experts, w2.ctypes.data, s2.ctypes.data, w2_c4.ctypes.data, 113) == 0
    w13_b2, c13, w2_b2, c2 = _pack_sparse_b2(p3_lib, n_experts, w1, s1, w3, s3, w2, s2)

    h_lib.np4_run_batched_inspect.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    h_lib.np4_run_batched_inspect.restype = ctypes.c_int

    def make_inputs(
        batch: int, topk: int, counts: list[int],
    ) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.uint32], npt.NDArray[np.float32]]:
        x = _f32_to_bf16_u16(rng.standard_normal((batch, K_DIM)).astype(np.float32) * 0.2)
        ids = _make_topk_with_counts(batch, topk, counts, n_experts)
        wts = rng.uniform(0.1, 0.4, (batch, topk)).astype(np.float32)
        return x, ids, wts

    def run_case(
        batch: int, topk: int,
        x: npt.NDArray[np.uint16], ids: npt.NDArray[np.uint32], wts: npt.NDArray[np.float32],
        mode: int, allow_dir: int, force_nax: int,
        w13: npt.NDArray[np.uint32], csr13: bytes, w2b: npt.NDArray[np.uint32], csr2: bytes,
        base13: int = 113, base2: int = 113, unique_topk: int = 1,
    ) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.uint32]]:
        out = np.empty((batch, K_DIM), dtype=np.uint16)
        ind = np.empty(42, dtype=np.uint32)
        p13 = ctypes.create_string_buffer(csr13, len(csr13)) if csr13 else None
        p2 = ctypes.create_string_buffer(csr2, len(csr2)) if csr2 else None
        rc = h_lib.np4_run_batched_inspect(
            h_ctx, n_experts, batch, topk, mode, base13, base2, allow_dir, unique_topk, force_nax, 10.0,
            x.ctypes.data, ids.ctypes.data, wts.ctypes.data,
            w13.ctypes.data, w13.nbytes, p13, len(csr13),
            w2b.ctypes.data, w2b.nbytes, p2, len(csr2),
            out.ctypes.data, ind.ctypes.data,
        )
        assert rc == 0
        assert not np.any(ind == np.uint32(0xDEADBEEF)), f"Poisoned ind[0..41] left behind: {ind}"
        return out, ind

    # 1) BM16_fast crossover (B=18, topk=6, M_slots=108 > 96): C4 <=4 vs 5/8; B2 <=6 vs 7/8
    for n_bm16, exp_fast, exp_std in [(4, 4, 0), (5, 0, 5), (8, 0, 8)]:
        counts = [6] * n_bm16 + [4] * ((108 - 6 * n_bm16) // 4)
        if sum(counts) < 108:
            counts.append(108 - sum(counts))
        x, ids, wts = make_inputs(18, 6, counts)
        out, ind = run_case(18, 6, x, ids, wts, 0, 0, 0, w13_c4, b"", w2_c4, b"")
        out_ref, ind_ref = run_case(18, 6, x, ids, wts, 0, 0, 1, w13_c4, b"", w2_c4, b"")
        assert int(ind[5 * 3 + 1]) == exp_fast and int(ind[1 * 3 + 1]) == exp_std
        assert int(ind[(7 + 5) * 3 + 1]) == exp_fast and int(ind[(7 + 1) * 3 + 1]) == exp_std
        assert int(ind_ref[0 * 3 + 1]) == 0 and int(ind_ref[6 * 3 + 1]) == 0 and int(ind_ref[5 * 3 + 1]) == 0
        assert _rel_l2(out, out_ref) <= 2e-3

    for n_bm16, exp_fast, exp_std in [(6, 6, 0), (7, 0, 7), (8, 0, 8)]:
        counts = [6] * n_bm16 + [4] * ((108 - 6 * n_bm16) // 4)
        if sum(counts) < 108:
            counts.append(108 - sum(counts))
        x, ids, wts = make_inputs(18, 6, counts)
        out, ind = run_case(18, 6, x, ids, wts, 1, 0, 0, w13_b2, c13, w2_b2, c2)
        out_ref, ind_ref = run_case(18, 6, x, ids, wts, 1, 0, 1, w13_b2, c13, w2_b2, c2)
        assert int(ind[5 * 3 + 1]) == exp_fast and int(ind[1 * 3 + 1]) == exp_std
        assert int(ind[(7 + 5) * 3 + 1]) == exp_fast and int(ind[(7 + 1) * 3 + 1]) == exp_std
        assert int(ind_ref[0 * 3 + 1]) == 0 and int(ind_ref[5 * 3 + 1]) == 0 and int(ind_ref[6 * 3 + 1]) == 0
        assert _rel_l2(out, out_ref) <= 2e-3

    # 2) W2_mr1 || MR4 decoupling edge cases:
    #    (a) B=16 mixed c=1 & c=2..4 -> decoupled; (b) B=15 -> folded; (c) B=16 c=1-only -> folded!
    mr1_counts = [1] * 12 + [4] * 21
    x_mr1, ids_mr1, wts_mr1 = make_inputs(16, 6, mr1_counts)
    out_mr1, ind_mr1 = run_case(16, 6, x_mr1, ids_mr1, wts_mr1, 0, 0, 0, w13_c4, b"", w2_c4, b"")
    out_nax, ind_nax = run_case(16, 6, x_mr1, ids_mr1, wts_mr1, 0, 0, 1, w13_c4, b"", w2_c4, b"")
    assert int(ind_mr1[0 * 3 + 1]) == 21
    assert int(ind_mr1[6 * 3 + 1]) == 12
    assert int(ind_mr1[(7 + 6) * 3 + 1]) == 12
    assert int(ind_nax[0 * 3 + 1]) == 0 and int(ind_nax[6 * 3 + 1]) == 0
    assert _rel_l2(out_mr1, out_nax) <= 2e-3

    x_b15, ids_b15, wts_b15 = make_inputs(15, 6, [1] * 6 + [4] * 21)
    out_b15, ind_b15 = run_case(15, 6, x_b15, ids_b15, wts_b15, 0, 0, 0, w13_c4, b"", w2_c4, b"")
    out_b15_ref, _ = run_case(15, 6, x_b15, ids_b15, wts_b15, 0, 0, 1, w13_c4, b"", w2_c4, b"")
    assert int(ind_b15[0 * 3 + 1]) == 27 and int(ind_b15[6 * 3 + 1]) == 0
    assert _rel_l2(out_b15, out_b15_ref) <= 2e-3

    # B=16, topk=3 (M_slots=48 == n_experts): 48 distinct experts each with count==1 (mr24 == 0!)
    x_c1, ids_c1, wts_c1 = make_inputs(16, 3, [1] * 48)
    out_c1, ind_c1 = run_case(16, 3, x_c1, ids_c1, wts_c1, 0, 0, 0, w13_c4, b"", w2_c4, b"")
    out_c1_ref, _ = run_case(16, 3, x_c1, ids_c1, wts_c1, 0, 0, 1, w13_c4, b"", w2_c4, b"")
    assert int(ind_c1[0 * 3 + 1]) == 48 and int(ind_c1[6 * 3 + 1]) == 0
    assert _rel_l2(out_c1, out_c1_ref) <= 2e-3

    # 3) direct_m16 v2 edge cases:
    #    - C4 (mode=0): B=16 M_slots=96, MTP B=20,24 (topk=3, M_slots=60,72<=96)
    #    - B2 (mode=1): B=16 M_slots=96 with allow_dir=1
    #    - M_slots > 96 (B=18, topk=6, M_slots=108) with allow_dir=1 (falls back to count_bucket -> decouples MR1!)
    #    - unique_topk_per_tok=0 (duplicate expert within a token row -> disables direct_m16!)
    for batch, tk, counts, mode, w13_buf, csr13_buf, w2_buf, csr2_buf in [
        (16, 6, [6] * 4 + [4] * 18, 0, w13_c4, b"", w2_c4, b""),
        (20, 3, [6] * 3 + [4] * 9 + [1] * 6, 0, w13_c4, b"", w2_c4, b""),
        (24, 3, [7] * 4 + [4] * 9 + [1] * 8, 0, w13_c4, b"", w2_c4, b""),
        (16, 6, [6] * 4 + [4] * 18, 1, w13_b2, c13, w2_b2, c2),
    ]:
        x_d, ids_d, wts_d = make_inputs(batch, tk, counts)
        out_dir, ind_dir = run_case(batch, tk, x_d, ids_d, wts_d, mode, 1, 0, w13_buf, csr13_buf, w2_buf, csr2_buf)
        out_std, ind_std = run_case(batch, tk, x_d, ids_d, wts_d, mode, 0, 0, w13_buf, csr13_buf, w2_buf, csr2_buf)
        n_mr1 = sum(1 for c in counts if c == 1)
        n_mr24 = sum(1 for c in counts if 2 <= c <= 4)
        n_bm16 = sum((c + 15) // 16 for c in counts if c >= 5)
        exp_decouple = n_mr1 > 0 and n_mr24 > 0
        assert int(ind_dir[0 * 3 + 1]) == n_mr1 + n_mr24
        assert int(ind_dir[5 * 3 + 1]) == n_bm16
        assert int(ind_dir[1 * 3 + 1]) == 0
        assert int(ind_dir[6 * 3 + 1]) == 0
        assert int(ind_dir[(7 + 0) * 3 + 1]) == n_mr1 + n_mr24
        assert int(ind_dir[(7 + 5) * 3 + 1]) == n_bm16
        assert int(ind_dir[(7 + 6) * 3 + 1]) == 0
        assert int(ind_std[0 * 3 + 1]) == (n_mr24 if exp_decouple else n_mr1 + n_mr24)
        assert int(ind_std[6 * 3 + 1]) == (n_mr1 if exp_decouple else 0)
        assert int(ind_std[5 * 3 + 1]) == n_bm16
        assert int(ind_std[1 * 3 + 1]) == 0
        assert int(ind_std[(7 + 6) * 3 + 1]) == (n_mr1 if exp_decouple else 0)
        assert _rel_l2(out_dir, out_std) <= 2e-3

    # allow_direct_m16=1 with M_slots=108 > 96 falls back to count_bucket (so MR1 decouples identically to allow_dir=0)
    x_gt96, ids_gt96, wts_gt96 = make_inputs(18, 6, [6] * 4 + [4] * 18 + [1] * 12)
    out_gt96_d, ind_gt96_d = run_case(18, 6, x_gt96, ids_gt96, wts_gt96, 0, 1, 0, w13_c4, b"", w2_c4, b"")
    out_gt96_s, ind_gt96_s = run_case(18, 6, x_gt96, ids_gt96, wts_gt96, 0, 0, 0, w13_c4, b"", w2_c4, b"")
    assert int(ind_gt96_d[6 * 3 + 1]) == 12 and int(ind_gt96_s[6 * 3 + 1]) == 12
    assert int(ind_gt96_d[0 * 3 + 1]) == 18 and int(ind_gt96_d[5 * 3 + 1]) == 4
    assert _rel_l2(out_gt96_d, out_gt96_s) <= 2e-3

    # unique_topk_per_tok=0 with duplicate experts inside a single token row disables direct_m16 cleanly
    x_dup = _f32_to_bf16_u16(rng.standard_normal((16, K_DIM)).astype(np.float32) * 0.2)
    ids_dup = np.zeros((16, 6), dtype=np.uint32)
    for b in range(16):
        ids_dup[b] = [0, 0, 1, 2, 3, 4] if b == 0 else [1 + b, 2 + b, 3 + b, 4 + b, 5 + b, 6 + b]
    ids_dup %= np.uint32(n_experts)
    wts_dup = rng.uniform(0.1, 0.3, (16, 6)).astype(np.float32)
    out_dup, ind_dup = run_case(16, 6, x_dup, ids_dup, wts_dup, 0, 1, 0, w13_c4, b"", w2_c4, b"", unique_topk=0)
    out_dup_ref, ind_dup_ref = run_case(16, 6, x_dup, ids_dup, wts_dup, 0, 0, 1, w13_c4, b"", w2_c4, b"", unique_topk=0)
    assert int(ind_dup_ref[0 * 3 + 1]) == 0 and int(ind_dup_ref[6 * 3 + 1]) == 0
    # Exact deterministic counts proving direct_m16 was bypassed in favor of count_bucket:
    # n_mr24=8 (experts 0,2,3,4,5,18,19,20), n_mr1=2 (1,21), n_bm16_std=12 (6..17 > C4 fast_thresh=4), n_bm16_fast=0
    assert int(ind_dup[0 * 3 + 1]) == 8, f"Expected n_mr24=8, got {ind_dup[0 * 3 + 1]}"
    assert int(ind_dup[6 * 3 + 1]) == 2, f"Expected n_mr1=2, got {ind_dup[6 * 3 + 1]}"
    assert int(ind_dup[1 * 3 + 1]) == 12, f"Expected n_bm16_std=12, got {ind_dup[1 * 3 + 1]}"
    assert int(ind_dup[5 * 3 + 1]) == 0, f"Expected n_bm16_fast=0, got {ind_dup[5 * 3 + 1]}"
    assert _rel_l2(out_dup, out_dup_ref) <= 2e-3


def test_gpu_p4_o3bp2_pipelined_shared_w2_and_gemv_b4_parity(
    np4_gpu_libs: tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL, int],
) -> None:
    """Suite (d): v41_p4_run_option3b_verify, correctness+canary (incl. k_p4_gemv_n32_8sg_b4), & O3B-P2 pipelined sh_w2."""
    p3_lib, p4_lib, h_lib, h_ctx = np4_gpu_libs
    abi_h = str(METAL41_ROOT / "include" / "v41_metal41_abi.h").encode()
    p4_h = str(METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.h").encode()
    p4_m = str(METAL41_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").encode()

    p4_lib.v41_p4_run_option3b_verify.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_V41P4Option3BReportC),
    ]
    p4_lib.v41_p4_run_option3b_verify.restype = ctypes.c_int
    o3b = _V41P4Option3BReportC()
    assert p4_lib.v41_p4_run_option3b_verify(abi_h, p4_h, p4_m, ctypes.byref(o3b)) == 0
    assert o3b.status == 0 and o3b.oob_violations == 0
    assert o3b.b4_wob_rel_l2 <= 5e-3 and o3b.b4_dual_rel_l2 <= 5e-3
    assert o3b.shared_w2_sk1_rel_l2 <= 5e-3 and o3b.shared_w2_sk1_dispatches == 1

    p4_lib.v41_p4_run_correctness_and_canary_suite.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_V41P4CorrectnessReportC),
    ]
    p4_lib.v41_p4_run_correctness_and_canary_suite.restype = ctypes.c_int
    cor = _V41P4CorrectnessReportC()
    assert p4_lib.v41_p4_run_correctness_and_canary_suite(abi_h, p4_h, p4_m, ctypes.byref(cor)) == 0
    assert cor.status == 0 and cor.oob_canary_violations == 0
    assert cor.max_rel_l2_b2_b3_gemv <= 5e-3
    assert cor.max_rel_l2_generic <= 5e-3
    assert cor.max_rel_l2_shared_swiglu <= 5e-3

    # O3B-P2 zero-barrier pipelined SharedW2 parity at M=4 (gemv_b4), M=16 (BM=16 SK=4),
    # M=144 (BM=48 SK=2 RF), M=256 (BM=128 SK=2 LF)!
    rng = np.random.default_rng(9090)
    n_experts = 16
    w1 = rng.integers(0, 256, (n_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w3 = rng.integers(0, 256, (n_experts, K_INTER, K_DIM // 2), dtype=np.uint8)
    w2 = rng.integers(0, 256, (n_experts, K_DIM, K_INTER // 2), dtype=np.uint8)
    s1 = rng.integers(119, 123, (n_experts, K_INTER, K_DIM // 32), dtype=np.uint8)
    s3 = rng.integers(119, 123, (n_experts, K_INTER, K_DIM // 32), dtype=np.uint8)
    s2 = rng.integers(119, 123, (n_experts, K_DIM, K_INTER // 32), dtype=np.uint8)
    w13_c4 = np.empty(n_experts * 72 * 40 * 1056, dtype=np.uint32)
    w2_c4 = np.empty(n_experts * 80 * 18 * 1056, dtype=np.uint32)
    assert p3_lib.v41_p3_pack_w13_c4(n_experts, w1.ctypes.data, s1.ctypes.data, w3.ctypes.data, s3.ctypes.data, w13_c4.ctypes.data, 113) == 0
    assert p3_lib.v41_p3_pack_w2_c4(n_experts, w2.ctypes.data, s2.ctypes.data, w2_c4.ctypes.data, 113) == 0
    sh_w2 = _rand_valid_fp8(rng, (K_DIM, K_INTER))
    sh_s2 = rng.integers(120, 125, (K_DIM // 32, K_INTER // 32), dtype=np.uint8)

    h_lib.np4_run_pipelined_shared_w2_parity.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
    ]
    h_lib.np4_run_pipelined_shared_w2_parity.restype = ctypes.c_int

    # Exact routed + shared_w2 dispatch counts:
    #   M=4   (direct_m16=8  + GEMV=1 + reduce=0) = 9
    #   M=16  (direct_m16=8  + SK4 part=1 + reduce=1) = 10
    #   M=144 (7-bucket=17   + SK2 part=1 + reduce=1) = 19
    #   M=256 (7-bucket=17   + SK2 part=1 + reduce=1) = 19
    expected_dispatches = {4: 9, 16: 10, 144: 19, 256: 19}
    for m_tokens in (4, 16, 144, 256):
        x = _f32_to_bf16_u16(rng.standard_normal((m_tokens, K_DIM)).astype(np.float32) * 0.2)
        sh_h = _f32_to_bf16_u16(rng.standard_normal((m_tokens, K_INTER)).astype(np.float32) * 0.2)
        ids = np.vstack([rng.choice(n_experts, size=6, replace=False) for _ in range(m_tokens)]).astype(np.uint32)
        wts = rng.uniform(0.1, 0.3, (m_tokens, 6)).astype(np.float32)
        out_p = np.empty((m_tokens, K_DIM), dtype=np.uint16)
        out_s = np.empty((m_tokens, K_DIM), dtype=np.uint16)
        disp = ctypes.c_uint32(0)
        rc = h_lib.np4_run_pipelined_shared_w2_parity(
            h_ctx, n_experts, m_tokens, 6, 10.0,
            x.ctypes.data, sh_h.ctypes.data, sh_w2.ctypes.data, sh_s2.ctypes.data,
            ids.ctypes.data, wts.ctypes.data,
            w13_c4.ctypes.data, w13_c4.nbytes, w2_c4.ctypes.data, w2_c4.nbytes,
            out_p.ctypes.data, out_s.ctypes.data, ctypes.byref(disp),
        )
        assert rc == 0 and disp.value == expected_dispatches[m_tokens]
        assert _rel_l2(out_p, out_s) <= 2e-3, f"Pipelined SharedW2 mismatch at M={m_tokens}"


def test_gpu_p3_pso_counts_and_wqb_rope_b6_and_zero_gemv_addr(
    np4_gpu_libs: tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL, int],
) -> None:
    """Verify v41_p3_pso_total_count C ABI, gemv_args_gpu_addr=0ull fail-closed guard, & wq_b b6 parity."""
    p3_lib, _, h_lib, h_ctx = np4_gpu_libs
    p3_lib.v41_p3_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    p3_lib.v41_p3_create.restype = ctypes.c_void_p
    p3_lib.v41_p3_destroy.argtypes = [ctypes.c_void_p]
    p3_lib.v41_p3_pso_count.argtypes = [ctypes.c_void_p]
    p3_lib.v41_p3_pso_count.restype = ctypes.c_uint32
    p3_lib.v41_p3_pso_total_count.argtypes = [ctypes.c_void_p]
    p3_lib.v41_p3_pso_total_count.restype = ctypes.c_uint32
    err = ctypes.create_string_buffer(2048)
    p3_ctx = p3_lib.v41_p3_create(str(METAL41_ROOT).encode(), err, len(err))
    assert p3_ctx, f"v41_p3_create failed: {err.value.decode(errors='replace')}"
    try:
        assert int(p3_lib.v41_p3_pso_count(p3_ctx)) == 31
        assert int(p3_lib.v41_p3_pso_total_count(p3_ctx)) == 105
    finally:
        p3_lib.v41_p3_destroy(p3_ctx)

    h_lib.np4_run_gemv_zero_addr_and_wqb_rope_b6.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
    ]
    h_lib.np4_run_gemv_zero_addr_and_wqb_rope_b6.restype = ctypes.c_int
    zero_disp = ctypes.c_uint32(99)
    core_psos = ctypes.c_uint32(0)
    total_psos = ctypes.c_uint32(0)
    b6_disp = ctypes.c_uint32(0)
    oob = ctypes.c_uint32(99)
    max_rel = ctypes.c_double(1.0)
    rc = h_lib.np4_run_gemv_zero_addr_and_wqb_rope_b6(
        h_ctx,
        ctypes.byref(zero_disp),
        ctypes.byref(core_psos),
        ctypes.byref(total_psos),
        ctypes.byref(b6_disp),
        ctypes.byref(oob),
        ctypes.byref(max_rel),
    )
    assert rc == 0
    assert zero_disp.value == 0
    assert core_psos.value == 31
    assert total_psos.value == 105
    assert b6_disp.value == 2
    assert oob.value == 0
    assert max_rel.value <= 5e-3


def _find_metal_and_sdk() -> tuple[str, list[str]]:
    cryptex_root = Path("/var/run/com.apple.security.cryptexd/mnt")
    metal_bin: str | None = None
    if cryptex_root.is_dir():
        for cand in sorted(cryptex_root.glob("com.apple.MobileAsset.MetalToolchain*/Metal.xctoolchain/usr/bin/metal")):
            if cand.is_file() and os.access(cand, os.X_OK):
                metal_bin = str(cand)
                break
    if metal_bin is None:
        metal_bin = shutil.which("metal")
    assert metal_bin is not None, "Cryptex metal toolchain not installed on macOS silicon runner"
    sdk = Path(SDK_PATH)
    assert sdk.is_dir(), f"Missing macOS SDK at {SDK_PATH}"
    return metal_bin, ["-isysroot", str(sdk), "-mmacos-version-min=27.0"]


def test_np4_metal41_cryptex_compile() -> None:
    """Compile p3 and p4 Metal 4.1 shaders with -Wall -Wextra -Werror using Cryptex metal."""
    metal_bin, sdk_flags = _find_metal_and_sdk()
    with tempfile.TemporaryDirectory(prefix="np4_metal41_") as td:
        for name in ("p3_moe_c4_b2_nax.metal", "p4_dense_mxfp8_nax.metal"):
            air = Path(td) / f"{Path(name).stem}.air"
            res = subprocess.run(
                [
                    metal_bin,
                    *sdk_flags,
                    "-std=metal4.1",
                    "-fmetal-math-mode=safe",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{METAL41_ROOT}",
                    "-c",
                    str(METAL41_ROOT / "shaders" / name),
                    "-o",
                    str(air),
                ],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"{name} compile failed:\n{res.stderr}\n{res.stdout}"
            assert air.is_file() and air.stat().st_size > 0
