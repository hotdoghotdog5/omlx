# SPDX-License-Identifier: MIT
"""Option 3B WT-1A (O3B-P0 + O3B-P1) Verification Suite:
  (a) Inline YaRN RoPE (max_f32_ulp <= 3 across pos=0..4,000,000 for 10k & 160k)
  (b) 0 / 196,608 bit diffs (0.000000e+00) for Fused Deduped-Unpack + Batched Tree
      V3_SHORT+Epi (both B<=2 direct skip-union & B>=3 deduped + SWA win_prior=125
      + arbitrary R<=64 tree mask) vs literal prod P6+Epi (p6_csa2_w0p2v3_short_epi_bf16)
      + P6 Inline YaRN RoPE parity
  (c) p5_verify_indexer_bq16 (L2 & L20 + vllm#54521 tie-breaking + idx_page_slab_ptrs_hi[4])
      & p5_verify_postcand_nax exact parity
  (d) Transactional v41_p2_commit_verify_accepted (linear + tree + c_b==0 + all 4
      ratio=2 parity cases + atomic V41GpuFreedPagesRingHeader)
  (e) Metal41Runtime hygiene (Cryptex resolver, 9-shader .mtlarc SHA-256, q4_commit_mu,
      unconditional wait_for_queue4_idle before reset, DEV-04 close) + 0 B AGX3 stack
      spill across ALL kernels in p1/p2/p5/p6!
"""

from __future__ import annotations

import ctypes
import math
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADERS_DIR = NATIVE_ROOT / "shaders"
SDK_PATH = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"

HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "v41_metal41_abi.h"
#include "v41_ocp_mx_common.h"
#include "decode_attn_dispatch.h"
#include "indexer_w0p1v2_dispatch.h"
#include "csa2_w0p2v3_dispatch.h"
#include "metal41_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr MTLResourceOptions kShared =
    MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;

void write_err(char* buf, size_t n, const std::string& msg) {
    if (!buf || n == 0) return;
    std::snprintf(buf, n, "%s", msg.c_str());
}

bool wait_q4_sync(v41::Metal41Runtime& rt, id<MTL4CommandBuffer> cb, std::string* err_out) {
    id<MTL4CommandBuffer> one[1] = { cb };
    const uint64_t tv = rt.commit_and_signal_q4(one, 1u);
    if (tv == 0ULL) {
        if (err_out) *err_out = "commit_and_signal_q4 returned 0";
        return false;
    }
    if (!rt.wait_for_queue4_idle(30000ULL, err_out)) return false;
    return true;
}

V41InlineRopeParams build_inline_rope_params() {
    V41InlineRopeParams p{};
    std::memset(&p, 0, sizeof(p));
    const double dim = 64.0;
    const double theta_10k = 10000.0;
    const double theta_comp = 160000.0;
    const double orig_max = 65536.0;
    const double factor = 16.0;
    const double beta_fast = 32.0;
    const double beta_slow = 1.0;

    auto find_correction_dim = [&](double num_rot) -> double {
        return (dim * std::log(orig_max / (num_rot * 2.0 * M_PI))) / (2.0 * std::log(theta_comp));
    };
    const double low = std::max(std::floor(find_correction_dim(beta_fast)), 0.0);
    const double high = std::min(std::ceil(find_correction_dim(beta_slow)), dim - 1.0);
    const double span = (high == low) ? 0.001 : (high - low);

    for (uint32_t i = 0; i < kRopePairs; ++i) {
        const double d2 = static_cast<double>(2u * i);
        p.inv_freq_10k[i] = static_cast<float>(1.0 / std::pow(theta_10k, d2 / dim));
        const double freq_extra = 1.0 / std::pow(theta_comp, d2 / dim);
        const double freq_inter = 1.0 / (factor * std::pow(theta_comp, d2 / dim));
        const double ramp = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
        const double mask = 1.0 - ramp;
        p.inv_freq_comp[i] = static_cast<float>(freq_inter * (1.0 - mask) + freq_extra * mask);
    }
    p.rope_mode = kRopeModeInlineYarn;
    return p;
}

} // namespace

extern "C" {

// 1. Evaluate REAL v41_p1_eval_inline_rope on M5 Ultra GPU across arbitrary positions (0..4,000,000)
int wt1a_eval_inline_rope_gpu(
    const char* native_root_c,
    const uint32_t* positions,
    uint32_t n_pos,
    uint32_t use_10k,
    float* cos_out,
    float* sin_out,
    char* err_buf,
    size_t err_len)
{
    @autoreleasepool {
        std::string native_root(native_root_c);
        v41::Metal41Runtime rt;
        if (!rt.is_ready()) { write_err(err_buf, err_len, rt.init_error()); return -1; }

        auto cm = rt.compile_metal_file(native_root + "/shaders/p1_barriers_common.metal", "p1", true, false);
        if (!cm.ok) { write_err(err_buf, err_len, cm.error); return -2; }
        auto pm = rt.create_pipeline("p1", "v41_p1_eval_inline_rope");
        if (!pm.ok) { write_err(err_buf, err_len, pm.error); return -3; }

        id<MTLDevice> dev = rt.device();
        id<MTLBuffer> bParams = [dev newBufferWithLength:sizeof(V41InlineRopeParams) options:kShared];
        id<MTLBuffer> bCos    = [dev newBufferWithLength:std::max<size_t>(1, n_pos) * 32u * sizeof(float) options:kShared];
        id<MTLBuffer> bSin    = [dev newBufferWithLength:std::max<size_t>(1, n_pos) * 32u * sizeof(float) options:kShared];
        struct V41EvalInlineRopeArgsH {
            uint64_t rope_params_ptr;
            uint64_t out_cos_ptr;
            uint64_t out_sin_ptr;
            uint32_t pos_base;
            uint32_t count;
            uint32_t use_10k;
            uint32_t _pad;
        };
        id<MTLBuffer> bArgs = [dev newBufferWithLength:std::max<size_t>(1, n_pos) * sizeof(V41EvalInlineRopeArgsH) options:kShared];

        *static_cast<V41InlineRopeParams*>(bParams.contents) = build_inline_rope_params();
        auto* arg_arr = static_cast<V41EvalInlineRopeArgsH*>(bArgs.contents);
        for (uint32_t i = 0; i < n_pos; ++i) {
            arg_arr[i] = V41EvalInlineRopeArgsH{
                bParams.gpuAddress,
                bCos.gpuAddress + uint64_t(i) * 32u * sizeof(float),
                bSin.gpuAddress + uint64_t(i) * 32u * sizeof(float),
                positions[i],
                1u,
                use_10k,
                0u,
            };
        }

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 8;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : {bParams, bCos, bSin, bArgs}) [rset addAllocation:b];
        [rset commit];
        [rt.queue4() addResidencySet:rset];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];
        std::string serr;
        if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) {
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -4;
        }
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:rt.get_pipeline("v41_p1_eval_inline_rope")];
        for (uint32_t i = 0; i < n_pos; ++i) {
            [at setAddress:(bArgs.gpuAddress + uint64_t(i) * sizeof(V41EvalInlineRopeArgsH)) atIndex:0];
            [enc setArgumentTable:at];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!wait_q4_sync(rt, cb, &serr)) {
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -5;
        }
        std::memcpy(cos_out, bCos.contents, n_pos * 32u * sizeof(float));
        std::memcpy(sin_out, bSin.contents, n_pos * 32u * sizeof(float));
        [rt.queue4() removeResidencySet:rset];
        rt.close();
        return 0;
    }
}

// 2. Compare REAL P2 Verify Pipeline (Union + Remap + Fused Dedup Unpack + Batched Tree V3_SHORT+Epi)
//    vs literal prod P6+Epi (p6_csa2_w0p2v3_short_epi_bf16) on M5 Ultra GPU!
//    Supports both direct B<=2 skip-union and B>=3 deduped, SWA win_prior=125 boundary,
//    linear causal AND arbitrary R<=64 tree masks, AND P6 Inline YaRN RoPE parity!
int wt1a_verify_attn_vs_p6_gpu(
    const char* native_root_c,
    uint32_t B,
    uint32_t R,
    uint32_t prior_rows,
    uint32_t start_pos,
    uint32_t num_pooled,
    uint32_t ratio,
    uint32_t is_tree,
    uint32_t skip_union_b_le_2,
    uint32_t use_p6_inline_rope,
    const uint16_t* q_bf16,         // [B*R, 64, 512]
    const uint8_t*  win_prior_pack, // [B, prior_rows, 528]
    const uint8_t*  win_new_pack,   // [B*R, 528]
    const uint8_t*  pool_pack,      // [B, num_pooled, 288]
    const int32_t*  topk_raw,       // [B*R, 512] sorted ascending (leading -1 ok)
    const float*    sinks_f32,      // [64]
    const uint64_t* tree_mask_u64,  // [B*R]
    const uint16_t* tree_depth_u16, // [B*R]
    uint16_t*       out_verify_bf,  // [B*R, 64, 512]
    uint16_t*       out_p6_bf,      // [B*R, 64, 512] (reference per-seq/per-branch P6+Epi!)
    uint32_t*       out_union_cnts, // [B]
    char* err_buf,
    size_t err_len)
{
    @autoreleasepool {
        std::string native_root(native_root_c);
        v41::Metal41Runtime rt;
        if (!rt.is_ready()) { write_err(err_buf, err_len, rt.init_error()); return -1; }
        id<MTLDevice> dev = rt.device();

        omlx::v41::StatePoolManager sp_mgr;
        omlx::v41::StatePoolConfig cfg{};
        const uint32_t npages = std::max<uint32_t>(64u, B * ((num_pooled + 127u) / 128u + 4u));
        cfg.n_kv_pages_cap = npages;
        cfg.n_idx_pages_cap = npages;
        cfg.kv_slab_shift = 17u;
        cfg.idx_slab_shift = 17u;
        std::string serr;
        if (!sp_mgr.init_with_device(cfg, dev, &serr)) { write_err(err_buf, err_len, serr); return -2; }

        omlx::v41::DecodeAttnDispatcher p2_disp;
        if (!p2_disp.init_with_shared_runtime(&sp_mgr, native_root, dev, rt.queue4(), rt.compiler(), &serr)) {
            write_err(err_buf, err_len, serr); return -3;
        }

        omlx::v41::csa2::Csa2W0P2v3Dispatcher p6_disp;
        auto p6_rep = p6_disp.initialize(dev, native_root + "/shaders/p6_csa2_w0p2v3.metal");
        if (!p6_rep.ok) { write_err(err_buf, err_len, p6_rep.error); return -4; }

        // Populate StatePool win_ring & paged KV slabs for sequences b=0..B-1 (layer 2, kv_src_idx=0)
        const uint32_t layer_idx = (ratio == 0u) ? 0u : ((ratio == 2u) ? 2u : 20u);
        const uint32_t kv_src_idx = (ratio == 2u) ? 0u : 3u;
        const uint32_t n_pages_per_seq = (num_pooled + kPageRows - 1u) / kPageRows;
        uint8_t* win_ring = sp_mgr.win_ring_data();
        for (uint32_t b = 0; b < B; ++b) {
            sp_mgr.ensure_slot_active(static_cast<uint16_t>(b));
            sp_mgr.slot_pos_data()[b] = static_cast<int32_t>(start_pos) - 1;
            const uint32_t p_start = (start_pos >= prior_rows) ? (start_pos - prior_rows) : 0u;
            for (uint32_t r = 0; r < prior_rows; ++r) {
                const uint32_t ring_idx = (p_start + r) & 127u;
                const size_t dst_off = (((static_cast<size_t>(layer_idx) * kMaxBatch + b) * kWinSize) + ring_idx) * kWinRowBytes;
                std::memcpy(win_ring + dst_off, win_prior_pack + (static_cast<size_t>(b) * prior_rows + r) * kWinRowBytes, kWinRowBytes);
            }
            if (ratio > 0u && num_pooled > 0u) {
                for (uint32_t lp = 0; lp < n_pages_per_seq; ++lp) {
                    const int32_t phys = sp_mgr.alloc_kv_page();
                    if (phys < 0 || !sp_mgr.set_page_table_entry(kv_src_idx, static_cast<uint16_t>(b), lp, phys)) {
                        write_err(err_buf, err_len, "alloc_kv_page/set_page_table_entry failed"); return -5;
                    }
                    uint8_t* page_dst = sp_mgr.kv_page_ptr(phys);
                    const uint32_t row0 = lp * kPageRows;
                    const uint32_t rows = std::min<uint32_t>(kPageRows, num_pooled - row0);
                    std::memcpy(page_dst, pool_pack + (static_cast<size_t>(b) * num_pooled + row0) * kCompRowBytes, rows * kCompRowBytes);
                }
            }
        }

        const uint32_t total_q = B * R;
        const uint32_t max_u = std::max<uint32_t>(1u, R * kIdxTopK);
        const uint32_t win_stride = 128u + R;
        const bool direct_b_le_2 = (skip_union_b_le_2 != 0u && B <= 2u);

        id<MTLBuffer> bQ         = [dev newBufferWithLength:size_t(total_q) * 64u * 512u * 2u options:kShared];
        id<MTLBuffer> bWinNew    = [dev newBufferWithLength:size_t(total_q) * kWinRowBytes options:kShared];
        id<MTLBuffer> bTopkRaw   = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * 4u options:kShared];
        id<MTLBuffer> bUnionIdx  = [dev newBufferWithLength:size_t(B) * max_u * 4u options:kShared];
        id<MTLBuffer> bUnionMask = [dev newBufferWithLength:size_t(B) * max_u * 8u options:kShared];
        id<MTLBuffer> bUnionCnt  = [dev newBufferWithLength:size_t(B) * 4u options:kShared];
        id<MTLBuffer> bScrK      = [dev newBufferWithLength:size_t(B) * 2u * max_u * 4u options:kShared];
        id<MTLBuffer> bScrM      = [dev newBufferWithLength:size_t(B) * 2u * max_u * 8u options:kShared];
        id<MTLBuffer> bWinBf     = [dev newBufferWithLength:size_t(B) * win_stride * 512u * 2u options:kShared];
        id<MTLBuffer> bPoolBf    = [dev newBufferWithLength:size_t(B) * max_u * 512u * 2u options:kShared];
        id<MTLBuffer> bTopkOut   = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * 4u options:kShared];
        id<MTLBuffer> bSinks     = [dev newBufferWithLength:64u * 4u options:kShared];
        id<MTLBuffer> bRopePrm   = [dev newBufferWithLength:sizeof(V41InlineRopeParams) options:kShared];
        id<MTLBuffer> bTreeMask  = [dev newBufferWithLength:size_t(total_q) * 8u options:kShared];
        id<MTLBuffer> bTreeDepth = [dev newBufferWithLength:size_t(total_q) * 2u options:kShared];
        id<MTLBuffer> bOutVerify = [dev newBufferWithLength:size_t(total_q) * 64u * 512u * 2u options:kShared];
        id<MTLBuffer> bUArgs     = [dev newBufferWithLength:sizeof(V41VerifyUnionArgs) options:kShared];
        id<MTLBuffer> bFArgs     = [dev newBufferWithLength:sizeof(V41VerifyFusedUnpackArgs) options:kShared];
        id<MTLBuffer> bVArgs     = [dev newBufferWithLength:sizeof(V41VerifyV3ShortParams) options:kShared];

        std::memcpy(bQ.contents, q_bf16, size_t(total_q) * 64u * 512u * 2u);
        std::memcpy(bWinNew.contents, win_new_pack, size_t(total_q) * kWinRowBytes);
        std::memcpy(bTopkRaw.contents, topk_raw, size_t(total_q) * kIdxTopK * 4u);
        std::memcpy(bSinks.contents, sinks_f32, 64u * 4u);
        const V41InlineRopeParams rp_host = build_inline_rope_params();
        *static_cast<V41InlineRopeParams*>(bRopePrm.contents) = rp_host;
        std::memcpy(bTreeMask.contents, tree_mask_u64, size_t(total_q) * 8u);
        std::memcpy(bTreeDepth.contents, tree_depth_u16, size_t(total_q) * 2u);
        std::memset(bUnionCnt.contents, 0, size_t(B) * 4u);
        std::memset(bOutVerify.contents, 0, size_t(total_q) * 64u * 512u * 2u);

        V41VerifyUnionArgs uargs{};
        std::memset(&uargs, 0, sizeof(uargs));
        uargs.topk_raw_ptr    = bTopkRaw.gpuAddress;
        uargs.union_idx_ptr   = bUnionIdx.gpuAddress;
        uargs.union_qmask_ptr = bUnionMask.gpuAddress;
        uargs.union_cnt_ptr   = bUnionCnt.gpuAddress;
        uargs.scratch_k_ptr   = bScrK.gpuAddress;
        uargs.scratch_m_ptr   = bScrM.gpuAddress;
        uargs.B               = B;
        uargs.R_uniform       = R;
        uargs.max_u           = max_u;
        uargs.scratch_stride  = max_u;
        *static_cast<V41VerifyUnionArgs*>(bUArgs.contents) = uargs;

        const BatchedV41StatePool sp_abi = sp_mgr.abi();
        V41VerifyFusedUnpackArgs fargs{};
        std::memset(&fargs, 0, sizeof(fargs));
        fargs.win_ring_ptr       = sp_abi.win_ring_ptr;
        fargs.win_new_ptr        = bWinNew.gpuAddress;
        for (int s = 0; s < 16; ++s) fargs.kv_slabs[s] = sp_abi.kv_page_slab_ptrs[s];
        fargs.page_table_ptr     = sp_abi.page_table_ptr;
        fargs.union_idx_ptr      = bUnionIdx.gpuAddress;
        fargs.union_cnt_ptr      = bUnionCnt.gpuAddress;
        fargs.topk_in_ptr        = bTopkRaw.gpuAddress;
        fargs.out_win_bf_ptr     = bWinBf.gpuAddress;
        fargs.out_pool_bf_ptr    = bPoolBf.gpuAddress;
        fargs.out_topk_ptr       = bTopkOut.gpuAddress;
        fargs.slot_pos_ptr       = 0ULL;
        fargs.tree_depth_ptr     = is_tree ? bTreeDepth.gpuAddress : 0ULL;
        fargs.B                  = B;
        fargs.R_uniform          = R;
        fargs.max_u              = max_u;
        fargs.win_stride         = win_stride;
        fargs.layer_idx          = layer_idx;
        fargs.start_pos_uniform  = start_pos;
        fargs.prior_rows_uniform = prior_rows;
        fargs.kv_src_idx         = kv_src_idx;
        fargs.num_pooled_uniform = num_pooled;
        fargs.ratio              = ratio;
        fargs.slab_shift         = sp_abi.kv_slab_shift;
        fargs.slab_mask          = sp_abi.kv_slab_mask;
        fargs.n_pages_cap        = sp_abi.n_kv_pages_cap;
        fargs.flags              = kVerifyUnpackWin | ((ratio > 0u) ? kVerifyUnpackPool : 0u) |
                                   (direct_b_le_2 ? kVerifyUnpackDirectBLe2 : 0u);
        fargs.num_layers         = kNumLayers;
        *static_cast<V41VerifyFusedUnpackArgs*>(bFArgs.contents) = fargs;

        V41VerifyV3ShortParams vprm{};
        std::memset(&vprm, 0, sizeof(vprm));
        vprm.tree_depth_ptr     = is_tree ? bTreeDepth.gpuAddress : 0ULL;
        vprm.B                  = B;
        vprm.R_uniform          = R;
        vprm.total_q            = total_q;
        vprm.max_u              = max_u;
        vprm.win_stride         = win_stride;
        vprm.prior_rows_uniform = prior_rows;
        vprm.start_pos_uniform  = start_pos;
        vprm.ratio              = ratio;
        vprm.topk_k             = (ratio > 0u) ? kIdxTopK : 0u;
        vprm.is_tree            = is_tree;
        vprm.fuse_epi           = 1u;
        vprm.rope_mode          = kRopeModeInlineYarn;
        vprm.use_10k_rope       = (ratio == 0u) ? 1u : 0u;
        vprm.win_size           = 128u;
        vprm.scale              = 1.0f / std::sqrt(512.0f);
        *static_cast<V41VerifyV3ShortParams*>(bVArgs.contents) = vprm;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 32;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : {bQ, bWinNew, bTopkRaw, bUnionIdx, bUnionMask, bUnionCnt,
                                bScrK, bScrM, bWinBf, bPoolBf, bTopkOut, bSinks, bRopePrm,
                                bTreeMask, bTreeDepth, bOutVerify, bUArgs, bFArgs, bVArgs}) {
            [rset addAllocation:b];
        }
        [rset commit];
        [rt.queue4() addResidencySet:rset];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (ratio > 0u) {
            p2_disp.encode_verify_union_remap(enc, at, bUArgs.gpuAddress, bFArgs.gpuAddress, B, total_q, skip_union_b_le_2 != 0u);
            if (!direct_b_le_2) {
                [enc barrierAfterEncoderStages:MTLStageDispatch
                           beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
        }
        const uint32_t max_rows_per_seq = win_stride + ((ratio > 0u) ? max_u : 0u);
        p2_disp.encode_verify_fused_dedup_unpack(enc, at, bFArgs.gpuAddress, B, max_rows_per_seq);
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        p2_disp.encode_verify_batched_tree_v3_short_epi(
            enc, at,
            bQ.gpuAddress, bWinBf.gpuAddress, bPoolBf.gpuAddress, bTopkOut.gpuAddress,
            bSinks.gpuAddress, bRopePrm.gpuAddress, 0ULL, bTreeMask.gpuAddress,
            bOutVerify.gpuAddress, bVArgs.gpuAddress, total_q, true);
        [enc endEncoding];
        [cb endCommandBuffer];

        if (!wait_q4_sync(rt, cb, &serr)) {
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -6;
        }
        std::memcpy(out_verify_bf, bOutVerify.contents, size_t(total_q) * 64u * 512u * 2u);
        if (out_union_cnts) std::memcpy(out_union_cnts, bUnionCnt.contents, size_t(B) * 4u);

        // Now run literal prod P6+Epi (p6_csa2_w0p2v3_short_epi_bf16) as ground-truth oracle!
        // For linear: 1 P6 call per sequence b=0..B-1 (L=R).
        // For tree: 1 P6 call per tree node (b, qi) with its exact ancestor chain [prior_rows + depth_r + 1]!
        const uint32_t max_rope_pos = start_pos + R + 4u;
        id<MTLBuffer> bP6Cos = [dev newBufferWithLength:size_t(max_rope_pos) * 32u * 4u options:kShared];
        id<MTLBuffer> bP6Sin = [dev newBufferWithLength:size_t(max_rope_pos) * 32u * 4u options:kShared];
        {
            float* cp = static_cast<float*>(bP6Cos.contents);
            float* sp_f = static_cast<float*>(bP6Sin.contents);
            const float* inv_f = (ratio == 0u) ? rp_host.inv_freq_10k : rp_host.inv_freq_comp;
            for (uint32_t p = 0; p < max_rope_pos; ++p) {
                for (uint32_t i = 0; i < 32u; ++i) {
                    const float ang = float(p) * inv_f[i];
                    cp[p * 32u + i] = std::cos(ang);
                    sp_f[p * 32u + i] = std::sin(ang);
                }
            }
        }
        const uint32_t p6_win_cap = prior_rows + R;
        const uint32_t p6_pool_cap = std::max<uint32_t>(1u, num_pooled);
        id<MTLBuffer> bP6Q       = [dev newBufferWithLength:size_t(R) * 64u * 512u * 2u options:kShared];
        id<MTLBuffer> bP6Win     = [dev newBufferWithLength:size_t(p6_win_cap) * kWinRowBytes options:kShared];
        id<MTLBuffer> bP6Pool    = [dev newBufferWithLength:size_t(p6_pool_cap) * kCompRowBytes options:kShared];
        id<MTLBuffer> bP6Topk    = [dev newBufferWithLength:size_t(R) * kIdxTopK * 4u options:kShared];
        id<MTLBuffer> bP6Out     = [dev newBufferWithLength:size_t(R) * 64u * 512u * 2u options:kShared];
        id<MTLBuffer> bP6ScrLoc  = [dev newBufferWithLength:size_t(p6_win_cap) * 512u * 2u options:kShared];
        id<MTLBuffer> bP6ScrPool = [dev newBufferWithLength:size_t(p6_pool_cap) * 512u * 2u options:kShared];
        id<MTLBuffer> bP6Prm     = [dev newBufferWithLength:sizeof(P6Csa2Params) options:kShared];
        id<MTLBuffer> bP6UPrm    = [dev newBufferWithLength:sizeof(P6UnpackParams) options:kShared];

        MTLResidencySetDescriptor* rsd2 = [MTLResidencySetDescriptor new];
        rsd2.initialCapacity = 16;
        id<MTLResidencySet> rset2 = [dev newResidencySetWithDescriptor:rsd2 error:&err];
        for (id<MTLBuffer> b : {bP6Cos, bP6Sin, bP6Q, bP6Win, bP6Pool, bP6Topk, bP6Out, bP6ScrLoc, bP6ScrPool, bP6Prm, bP6UPrm}) {
            [rset2 addAllocation:b];
        }
        [rset2 commit];
        [rt.queue4() addResidencySet:rset2];

        for (uint32_t b = 0; b < B; ++b) {
            if (ratio > 0u && num_pooled > 0u) {
                std::memcpy(bP6Pool.contents, pool_pack + size_t(b) * num_pooled * kCompRowBytes, size_t(num_pooled) * kCompRowBytes);
            }
            if (!is_tree) {
                std::memcpy(bP6Q.contents, q_bf16 + size_t(b * R) * 64u * 512u, size_t(R) * 64u * 512u * 2u);
                std::memcpy(bP6Win.contents, win_prior_pack + size_t(b) * prior_rows * kWinRowBytes, size_t(prior_rows) * kWinRowBytes);
                std::memcpy(static_cast<uint8_t*>(bP6Win.contents) + size_t(prior_rows) * kWinRowBytes,
                            win_new_pack + size_t(b * R) * kWinRowBytes, size_t(R) * kWinRowBytes);
                uint32_t* tk_dst = static_cast<uint32_t*>(bP6Topk.contents);
                for (uint32_t i = 0; i < R * kIdxTopK; ++i) {
                    const int32_t v = topk_raw[size_t(b * R) * kIdxTopK + i];
                    tk_dst[i] = (v >= 0) ? static_cast<uint32_t>(v) : 0xFFFFFFFFu;
                }
                P6UnpackParams up{};
                up.window_rows = prior_rows + R;
                up.pooled_rows = (ratio > 0u) ? num_pooled : 0u;
                *static_cast<P6UnpackParams*>(bP6UPrm.contents) = up;

                P6Csa2Params p6p{};
                std::memset(&p6p, 0, sizeof(p6p));
                p6p.offset          = static_cast<int32_t>(start_pos);
                p6p.window          = 128;
                p6p.ratio           = static_cast<int32_t>(ratio);
                p6p.num_pooled      = static_cast<int32_t>(num_pooled);
                p6p.num_window      = static_cast<int32_t>(prior_rows + R);
                p6p.seq_len         = static_cast<int32_t>(R);
                p6p.topk_k          = (ratio > 0u) ? static_cast<int32_t>(kIdxTopK) : 0;
                p6p.num_heads       = 64;
                p6p.rope_pos_offset = static_cast<int32_t>(start_pos);
                p6p.flags           = kP6FlagFuseEpilogue | ((ratio == 0u) ? kP6FlagRope10k : 0u) |
                                      (use_p6_inline_rope ? kP6FlagInlineYarnRope : 0u);
                p6p.scale           = 1.0f / std::sqrt(512.0f);
                p6p.layer_idx       = layer_idx;
                p6p.rope_theta_kind = (ratio == 0u) ? kP6RopeTheta10k : kP6RopeTheta40kYarn;
                *static_cast<P6Csa2Params*>(bP6Prm.contents) = p6p;

                omlx::v41::csa2::Csa2GpuAddresses addrs{};
                addrs.q_bf16            = bP6Q.gpuAddress;
                addrs.window_packed     = bP6Win.gpuAddress;
                addrs.pooled_packed     = bP6Pool.gpuAddress;
                addrs.topk_u32          = bP6Topk.gpuAddress;
                addrs.attn_sinks_fp32   = bSinks.gpuAddress;
                addrs.rope_cos_fp32     = use_p6_inline_rope ? bRopePrm.gpuAddress : bP6Cos.gpuAddress;
                addrs.rope_sin_fp32     = use_p6_inline_rope ? 0ULL : bP6Sin.gpuAddress;
                addrs.out_bf16          = bP6Out.gpuAddress;
                addrs.scratch_local_bf  = bP6ScrLoc.gpuAddress;
                addrs.scratch_pooled_bf = bP6ScrPool.gpuAddress;
                addrs.params_gpu        = bP6Prm.gpuAddress;
                addrs.unpack_params_gpu = bP6UPrm.gpuAddress;

                if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) { write_err(err_buf, err_len, serr); return -7; }
                [cb beginCommandBufferWithAllocator:al];
                id<MTL4ComputeCommandEncoder> e2 = [cb computeCommandEncoder];
                p6_disp.encode_mtl4(e2, at, p6p, addrs, true);
                [e2 endEncoding];
                [cb endCommandBuffer];
                if (!wait_q4_sync(rt, cb, &serr)) { write_err(err_buf, err_len, serr); return -8; }
                std::memcpy(out_p6_bf + size_t(b * R) * 64u * 512u, bP6Out.contents, size_t(R) * 64u * 512u * 2u);
            } else {
                // Arbitrary tree oracle: for each node qi, extract its exact ancestor path from tree_mask_u64
                for (uint32_t qi = 0; qi < R; ++qi) {
                    const uint32_t qr = b * R + qi;
                    const uint64_t mask = tree_mask_u64[qr];
                    std::vector<uint32_t> anc;
                    for (uint32_t k = 0; k < R; ++k) if ((mask & (uint64_t(1) << k)) != 0ULL) anc.push_back(k);
                    const uint32_t depth_r = static_cast<uint32_t>(anc.size()) - 1u;
                    const uint32_t ns_node = prior_rows + depth_r + 1u;
                    std::memcpy(bP6Q.contents, q_bf16 + size_t(qr) * 64u * 512u, 64u * 512u * 2u);
                    std::memcpy(bP6Win.contents, win_prior_pack + size_t(b) * prior_rows * kWinRowBytes, size_t(prior_rows) * kWinRowBytes);
                    for (size_t a_i = 0; a_i < anc.size(); ++a_i) {
                        std::memcpy(static_cast<uint8_t*>(bP6Win.contents) + (prior_rows + a_i) * kWinRowBytes,
                                    win_new_pack + size_t(b * R + anc[a_i]) * kWinRowBytes, kWinRowBytes);
                    }
                    uint32_t* tk_dst = static_cast<uint32_t*>(bP6Topk.contents);
                    for (uint32_t i = 0; i < kIdxTopK; ++i) {
                        const int32_t v = topk_raw[size_t(qr) * kIdxTopK + i];
                        tk_dst[i] = (v >= 0) ? static_cast<uint32_t>(v) : 0xFFFFFFFFu;
                    }
                    P6UnpackParams up{};
                    up.window_rows = ns_node;
                    up.pooled_rows = (ratio > 0u) ? num_pooled : 0u;
                    *static_cast<P6UnpackParams*>(bP6UPrm.contents) = up;

                    P6Csa2Params p6p{};
                    std::memset(&p6p, 0, sizeof(p6p));
                    p6p.offset          = static_cast<int32_t>(start_pos + depth_r);
                    p6p.window          = 128;
                    p6p.ratio           = static_cast<int32_t>(ratio);
                    p6p.num_pooled      = static_cast<int32_t>(num_pooled);
                    p6p.num_window      = static_cast<int32_t>(ns_node);
                    p6p.seq_len         = 1;
                    p6p.topk_k          = (ratio > 0u) ? static_cast<int32_t>(kIdxTopK) : 0;
                    p6p.num_heads       = 64;
                    p6p.rope_pos_offset = static_cast<int32_t>(start_pos + depth_r);
                    p6p.flags           = kP6FlagFuseEpilogue | ((ratio == 0u) ? kP6FlagRope10k : 0u) |
                                          (use_p6_inline_rope ? kP6FlagInlineYarnRope : 0u);
                    p6p.scale           = 1.0f / std::sqrt(512.0f);
                    p6p.layer_idx       = layer_idx;
                    p6p.rope_theta_kind = (ratio == 0u) ? kP6RopeTheta10k : kP6RopeTheta40kYarn;
                    *static_cast<P6Csa2Params*>(bP6Prm.contents) = p6p;

                    omlx::v41::csa2::Csa2GpuAddresses addrs{};
                    addrs.q_bf16            = bP6Q.gpuAddress;
                    addrs.window_packed     = bP6Win.gpuAddress;
                    addrs.pooled_packed     = bP6Pool.gpuAddress;
                    addrs.topk_u32          = bP6Topk.gpuAddress;
                    addrs.attn_sinks_fp32   = bSinks.gpuAddress;
                    addrs.rope_cos_fp32     = use_p6_inline_rope ? bRopePrm.gpuAddress : bP6Cos.gpuAddress;
                    addrs.rope_sin_fp32     = use_p6_inline_rope ? 0ULL : bP6Sin.gpuAddress;
                    addrs.out_bf16          = bP6Out.gpuAddress;
                    addrs.scratch_local_bf  = bP6ScrLoc.gpuAddress;
                    addrs.scratch_pooled_bf = bP6ScrPool.gpuAddress;
                    addrs.params_gpu        = bP6Prm.gpuAddress;
                    addrs.unpack_params_gpu = bP6UPrm.gpuAddress;

                    if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) { write_err(err_buf, err_len, serr); return -9; }
                    [cb beginCommandBufferWithAllocator:al];
                    id<MTL4ComputeCommandEncoder> e2 = [cb computeCommandEncoder];
                    p6_disp.encode_mtl4(e2, at, p6p, addrs, true);
                    [e2 endEncoding];
                    [cb endCommandBuffer];
                    if (!wait_q4_sync(rt, cb, &serr)) { write_err(err_buf, err_len, serr); return -10; }
                    std::memcpy(out_p6_bf + size_t(qr) * 64u * 512u, bP6Out.contents, 64u * 512u * 2u);
                }
            }
        }

        [rt.queue4() removeResidencySet:rset2];
        [rt.queue4() removeResidencySet:rset];
        p2_disp.shutdown();
        sp_mgr.shutdown();
        rt.close();
        return 0;
    }
}

// 3. Test REAL p5_verify_indexer_bq16 (incl. idx_page_slab_ptrs_hi[4] slab_id=5!) & p5_verify_postcand_nax
int wt1a_verify_p5_bq16_gpu(
    const char* native_root_c,
    uint32_t B,
    uint32_t R,
    uint32_t P,
    uint32_t layer_idx,
    uint32_t kv_src_idx,
    uint32_t use_hi_slab5,
    const uint16_t* q_bf16,     // [B*R, 32, 128]
    const uint8_t*  keys_u8,    // [B, P, 68]
    const float*    w_f32,      // [B*R, 32]
    const int32_t*  vis_per_q,  // [B*R]
    int32_t*        out_idx,    // [B*R, 512]
    int32_t*        out_blocks, // [B*R, 2048] (when layer_idx==20)
    char* err_buf,
    size_t err_len)
{
    @autoreleasepool {
        std::string native_root(native_root_c);
        v41::Metal41Runtime rt;
        if (!rt.is_ready()) { write_err(err_buf, err_len, rt.init_error()); return -1; }
        id<MTLDevice> dev = rt.device();

        omlx::v41::p5::Metal41P5IndexerDispatcher p5;
        std::string serr;
        if (!p5.initialize(dev, native_root + "/shaders/p5_indexer_w0p1v2.metal", &serr)) {
            write_err(err_buf, err_len, serr); return -2;
        }

        const uint32_t total_q = B * R;
        const uint32_t P_stride = (P + 31u) & ~31u;
        const uint32_t blk_stride = (P_stride + 7u) >> 3;
        const uint32_t max_q_tiles = (R + 15u) >> 4;
        const uint32_t S_K = omlx::v41::p5::p5_verify_select_sk(total_q, B, max_q_tiles);
        const uint32_t m_tgs = omlx::v41::p5::select_decode_merge_tgs(total_q);
        const bool do_blocks = (layer_idx == kCandSrcLayer);

        id<MTLBuffer> bQ      = [dev newBufferWithLength:size_t(total_q) * 32u * 128u * 2u options:kShared];
        id<MTLBuffer> bW      = [dev newBufferWithLength:size_t(total_q) * 32u * 4u options:kShared];
        id<MTLBuffer> bVis    = [dev newBufferWithLength:size_t(total_q) * 4u options:kShared];
        id<MTLBuffer> bSc     = [dev newBufferWithLength:size_t(total_q) * P_stride * 2u options:kShared];
        id<MTLBuffer> bBm     = [dev newBufferWithLength:size_t(total_q) * std::max<size_t>(1, blk_stride) * 2u options:kShared];
        id<MTLBuffer> bSh     = [dev newBufferWithLength:size_t(total_q) * S_K * 256u * 4u options:kShared];
        id<MTLBuffer> bSbh    = [dev newBufferWithLength:size_t(total_q) * S_K * 256u * 4u options:kShared];
        id<MTLBuffer> bLh     = [dev newBufferWithLength:size_t(total_q) * m_tgs * 256u * 4u options:kShared];
        id<MTLBuffer> bMeta   = [dev newBufferWithLength:size_t(total_q) * 4u * 4u options:kShared];
        id<MTLBuffer> bLbh    = [dev newBufferWithLength:size_t(total_q) * m_tgs * 256u * 4u options:kShared];
        id<MTLBuffer> bBmeta  = [dev newBufferWithLength:size_t(total_q) * 4u * 4u options:kShared];
        id<MTLBuffer> bOut    = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * 4u options:kShared];
        id<MTLBuffer> bBOut   = [dev newBufferWithLength:size_t(total_q) * kCandTopKBlocks * 4u options:kShared];
        id<MTLBuffer> bPrm    = [dev newBufferWithLength:256u options:kShared];

        std::memcpy(bQ.contents, q_bf16, size_t(total_q) * 32u * 128u * 2u);
        std::memcpy(bW.contents, w_f32, size_t(total_q) * 32u * 4u);
        std::memcpy(bVis.contents, vis_per_q, size_t(total_q) * 4u);

        // Set up paged StatePool with idx_slab_shift=4 (16 pages/slab) so slab_id=5 lives in idx_page_slab_ptrs_hi[1]!
        const uint32_t pages_per_seq = (P + kPageRows - 1u) / kPageRows;
        const uint32_t total_pages = B * pages_per_seq;
        const uint32_t slab_shift = use_hi_slab5 ? 6u : 17u; // 64 pages per slab -> slab 5 starts at phys_page=320!
        const uint32_t slab_mask = (1u << slab_shift) - 1u;
        const uint32_t base_phys = use_hi_slab5 ? (5u << slab_shift) : 0u;

        id<MTLBuffer> bSlab = [dev newBufferWithLength:size_t(std::max<uint32_t>(1u, total_pages)) * kPageRows * kIdxRowBytes options:kShared];
        id<MTLBuffer> bPT   = [dev newBufferWithLength:size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * 4u options:kShared];
        id<MTLBuffer> bSP   = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:kShared];
        std::memset(bPT.contents, 0xFF, bPT.length);
        int32_t* pt = static_cast<int32_t*>(bPT.contents);
        uint8_t* slab_p = static_cast<uint8_t*>(bSlab.contents);

        uint32_t pcur = 0u;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t lp = 0; lp < pages_per_seq; ++lp) {
                const uint32_t local_p = pcur++;
                const int32_t phys = static_cast<int32_t>(base_phys + local_p);
                const size_t pt_off = (size_t(kv_src_idx) * kMaxBatch + b) * kMaxPagesPerSeq + lp;
                pt[pt_off] = phys;
                const uint32_t r0 = lp * kPageRows;
                const uint32_t rows = std::min<uint32_t>(kPageRows, P - r0);
                std::memcpy(slab_p + size_t(local_p) * kPageRows * kIdxRowBytes,
                            keys_u8 + (size_t(b) * P + r0) * kIdxRowBytes,
                            size_t(rows) * kIdxRowBytes);
            }
        }
        BatchedV41StatePool sp_abi{};
        std::memset(&sp_abi, 0, sizeof(sp_abi));
        sp_abi.page_table_ptr = bPT.gpuAddress;
        sp_abi.idx_slab_shift = slab_shift;
        sp_abi.idx_slab_mask  = slab_mask;
        sp_abi.n_idx_pages_cap = base_phys + total_pages + 1u;
        if (use_hi_slab5) {
            sp_abi.idx_page_slab_ptrs_hi[1] = bSlab.gpuAddress; // slab_id == 5 -> hi[5-4] = hi[1]!
        } else {
            sp_abi.idx_page_slab_ptrs[0] = bSlab.gpuAddress;
        }
        *static_cast<BatchedV41StatePool*>(bSP.contents) = sp_abi;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 24;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : {bQ, bW, bVis, bSc, bBm, bSh, bSbh, bLh, bMeta, bLbh, bBmeta, bOut, bBOut, bPrm, bSlab, bPT, bSP}) {
            [rset addAllocation:b];
        }
        [rset commit];
        [rt.queue4() addResidencySet:rset];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

        omlx::v41::p5::P5VerifyIndexerArgs va{};
        std::memset(&va, 0, sizeof(va));
        va.q_gpu_addr          = bQ.gpuAddress;
        va.w_gpu_addr          = bW.gpuAddress;
        va.vis_per_q_addr      = bVis.gpuAddress;
        va.state_pool_gpu_addr = bSP.gpuAddress;
        va.scores_u16_addr     = bSc.gpuAddress;
        va.bmax_u16_addr       = bBm.gpuAddress;
        va.split_hist_addr     = bSh.gpuAddress;
        va.split_bhist_addr    = bSbh.gpuAddress;
        va.lo_hists_addr       = bLh.gpuAddress;
        va.meta_addr           = bMeta.gpuAddress;
        va.lo_bhists_addr      = bLbh.gpuAddress;
        va.bmeta_addr          = bBmeta.gpuAddress;
        va.out_idx_addr        = bOut.gpuAddress;
        va.out_blocks_addr     = bBOut.gpuAddress;
        va.param_buf_gpu_addr  = bPrm.gpuAddress;
        va.param_buf_cpu_ptr   = bPrm.contents;
        va.param_buf_bytes     = bPrm.length;
        va.layer_idx           = layer_idx;
        va.B                   = B;
        va.total_q             = total_q;
        va.R_uniform           = R;
        va.R_max               = R;
        va.P_stride            = P_stride;
        va.ratio               = (layer_idx == 20u) ? 1u : 2u;
        va.kv_src_idx          = kv_src_idx;
        va.paged               = true;
        if (!p5.encode_verify_indexer_bq16(enc, at, va, &serr)) {
            [enc endEncoding]; [cb endCommandBuffer];
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -3;
        }
        [enc endEncoding];
        [cb endCommandBuffer];
        if (!wait_q4_sync(rt, cb, &serr)) {
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -4;
        }
        std::memcpy(out_idx, bOut.contents, size_t(total_q) * kIdxTopK * 4u);
        if (do_blocks && out_blocks) {
            std::memcpy(out_blocks, bBOut.contents, size_t(total_q) * kCandTopKBlocks * 4u);
        }
        [rt.queue4() removeResidencySet:rset];
        rt.close();
        return 0;
    }
}

// 4. Test REAL p5_verify_postcand_nax + p5_index_select_rows_bf16_512 (both shared_blocks=1 & 0)
int wt1a_verify_p5_postcand_gpu(
    const char* native_root_c,
    uint32_t B,
    uint32_t R,
    uint32_t P,
    uint32_t n_blks,
    uint32_t shared_blocks,
    const uint16_t* q_bf16,    // [B*R, 32, 128]
    const uint8_t*  keys_u8,   // [B, P, 68]
    const float*    w_f32,     // [B*R, 32]
    const int32_t*  block_idx, // [B, n_blks] if shared else [B*R, n_blks]
    const int32_t*  vis_per_q, // [B*R]
    int32_t*        out_idx,   // [B*R, 512]
    char* err_buf,
    size_t err_len)
{
    @autoreleasepool {
        std::string native_root(native_root_c);
        v41::Metal41Runtime rt;
        if (!rt.is_ready()) { write_err(err_buf, err_len, rt.init_error()); return -1; }
        id<MTLDevice> dev = rt.device();

        omlx::v41::p5::Metal41P5IndexerDispatcher p5;
        std::string serr;
        if (!p5.initialize(dev, native_root + "/shaders/p5_indexer_w0p1v2.metal", &serr)) {
            write_err(err_buf, err_len, serr); return -2;
        }

        const uint32_t total_q = B * R;
        const size_t bidx_rows = shared_blocks ? size_t(B) : size_t(total_q);
        id<MTLBuffer> bQ    = [dev newBufferWithLength:size_t(total_q) * 32u * 128u * 2u options:kShared];
        id<MTLBuffer> bK    = [dev newBufferWithLength:size_t(B) * P * kIdxRowBytes options:kShared];
        id<MTLBuffer> bW    = [dev newBufferWithLength:size_t(total_q) * 32u * 4u options:kShared];
        id<MTLBuffer> bBIdx = [dev newBufferWithLength:bidx_rows * n_blks * 4u options:kShared];
        id<MTLBuffer> bVis  = [dev newBufferWithLength:size_t(total_q) * 4u options:kShared];
        id<MTLBuffer> bSc   = [dev newBufferWithLength:size_t(total_q) * n_blks * 8u * 2u options:kShared];
        id<MTLBuffer> bOut  = [dev newBufferWithLength:size_t(total_q) * kIdxTopK * 4u options:kShared];
        id<MTLBuffer> bPrm  = [dev newBufferWithLength:256u options:kShared];

        std::memcpy(bQ.contents, q_bf16, bQ.length);
        std::memcpy(bK.contents, keys_u8, bK.length);
        std::memcpy(bW.contents, w_f32, bW.length);
        std::memcpy(bBIdx.contents, block_idx, bBIdx.length);
        std::memcpy(bVis.contents, vis_per_q, bVis.length);

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : {bQ, bK, bW, bBIdx, bVis, bSc, bOut, bPrm}) [rset addAllocation:b];
        [rset commit];
        [rt.queue4() addResidencySet:rset];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

        omlx::v41::p5::P5VerifyPostCandArgs pa{};
        std::memset(&pa, 0, sizeof(pa));
        pa.q_gpu_addr         = bQ.gpuAddress;
        pa.keys_gpu_addr      = bK.gpuAddress;
        pa.w_gpu_addr         = bW.gpuAddress;
        pa.block_idx_addr     = bBIdx.gpuAddress;
        pa.vis_per_q_addr     = bVis.gpuAddress;
        pa.scores_u16_addr    = bSc.gpuAddress;
        pa.out_idx_addr       = bOut.gpuAddress;
        pa.param_buf_gpu_addr = bPrm.gpuAddress;
        pa.param_buf_cpu_ptr  = bPrm.contents;
        pa.param_buf_bytes    = bPrm.length;
        pa.B                  = B;
        pa.total_q            = total_q;
        pa.R_uniform          = R;
        pa.R_max              = R;
        pa.n_blks             = n_blks;
        pa.P_max              = P;
        pa.kv_src_idx         = 3u;
        pa.shared_blocks      = (shared_blocks != 0u);
        pa.paged              = false;
        if (!p5.encode_verify_postcand_nax(enc, at, pa, &serr)) {
            [enc endEncoding]; [cb endCommandBuffer];
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -3;
        }
        [enc endEncoding];
        [cb endCommandBuffer];
        if (!wait_q4_sync(rt, cb, &serr)) {
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -4;
        }
        std::memcpy(out_idx, bOut.contents, bOut.length);
        [rt.queue4() removeResidencySet:rset];
        rt.close();
        return 0;
    }
}

// 5. Test REAL transactional v41_p2_commit_verify_accepted:
//    - c_b == 0 guard (untouched state!)
//    - linear & arbitrary tree commit (non-contiguous accept_path_nodes)
//    - ALL 4 ratio=2 parity cases: (even->even), (even->odd), (odd->even), (odd->odd)
//    - atomic V41GpuFreedPagesRingHeader push of speculative COW pages!
int wt1a_verify_transactional_commit_gpu(
    const char* native_root_c,
    uint32_t* out_checks_passed,
    char* err_buf,
    size_t err_len)
{
    @autoreleasepool {
        *out_checks_passed = 0u;
        std::string native_root(native_root_c);
        v41::Metal41Runtime rt;
        if (!rt.is_ready()) { write_err(err_buf, err_len, rt.init_error()); return -1; }
        id<MTLDevice> dev = rt.device();

        omlx::v41::StatePoolManager sp_mgr;
        omlx::v41::StatePoolConfig cfg{};
        cfg.n_kv_pages_cap = 256u;
        cfg.n_idx_pages_cap = 256u;
        cfg.kv_slab_shift = 17u;
        cfg.idx_slab_shift = 17u;
        std::string serr;
        if (!sp_mgr.init_with_device(cfg, dev, &serr)) { write_err(err_buf, err_len, serr); return -2; }

        omlx::v41::DecodeAttnDispatcher p2_disp;
        if (!p2_disp.init_with_shared_runtime(&sp_mgr, native_root, dev, rt.queue4(), rt.compiler(), &serr)) {
            write_err(err_buf, err_len, serr); return -3;
        }

        // 6 sequences covering EVERY edge case in ONE batched transactional commit!
        //   seq 0: c_b = 0 (ZERO accepted -> MUST leave slot_pos, win_ring, partial_kv untouched!)
        //   seq 1: ratio=2 even->even (base_pos=254 [last_pos=253], c_b=2 -> new_seq_len=256, max_seq_len=262 -> frees 4 spec pages!)
        //   seq 2: ratio=2 even->odd  (base_pos=256 [last_pos=255], c_b=3 -> last_pos=258 even -> stashes partial!)
        //   seq 3: ratio=2 odd->even  (base_pos=257 [last_pos=256], c_b=3 -> last_pos=259 odd -> completes pair!)
        //   seq 4: ratio=2 odd->odd   (base_pos=257 [last_pos=256], c_b=2 -> last_pos=258 even -> completes pair + stashes odd!)
        //   seq 5: arbitrary tree     (base_pos=512 [last_pos=511], c_b=3, accepted_nodes=[0, 2, 5])
        constexpr uint32_t B = 6u;
        constexpr uint32_t R = 8u;
        constexpr uint32_t M = B * R;
        const int32_t init_last_pos[B] = { 100, 253, 255, 256, 256, 511 };
        const uint32_t accept_cnt[B]   = {   0,   2,   3,   3,   2,   3 };
        const uint16_t paths[B][4] = {
            {0, 0, 0, 0},
            {0, 1, 0, 0},
            {0, 1, 2, 0},
            {0, 1, 2, 0},
            {0, 1, 0, 0},
            {0, 2, 5, 0}, // non-contiguous tree path!
        };

        // Pre-allocate logical pages 0..5 for all 4 kv_src layers on each slot
        // For seq 1 (base_pos=254, c_b=2 -> new_seq_len=256, R=8 -> max_seq_len=262):
        //   ratio=2 (ks=0,1,2): new_pages=1, max_pages=2 -> frees lp=1!
        //   ratio=1 (ks=3):     new_pages=2, max_pages=3 -> frees lp=2!
        int32_t spec_pages_seq1[4] = {-1, -1, -1, -1};
        const uint32_t spec_lp_seq1[4] = {1u, 1u, 1u, 2u};
        for (uint32_t b = 0; b < B; ++b) {
            sp_mgr.ensure_slot_active(static_cast<uint16_t>(b));
            sp_mgr.slot_pos_data()[b] = init_last_pos[b];
            for (uint32_t s = 0; s < 4u; ++s) {
                for (uint32_t lp = 0; lp < 6u; ++lp) {
                    const int32_t phys = sp_mgr.alloc_kv_page();
                    if (phys < 0 || !sp_mgr.set_page_table_entry(s, static_cast<uint16_t>(b), lp, phys)) {
                        write_err(err_buf, err_len, "alloc_kv_page/set_page_table_entry failed"); return -4;
                    }
                    if (b == 1u && lp == spec_lp_seq1[s]) spec_pages_seq1[s] = phys;
                }
            }
            if (b == 0u) {
                sp_mgr.partial_kv_fp32_data()[0] = 42.5f;
                sp_mgr.win_ring_data()[((0u * kMaxBatch + 0u) * kWinSize + (101u & 127u)) * kWinRowBytes] = 0xAAu;
            }
        }

        id<MTLBuffer> bHdrs   = [dev newBufferWithLength:B * sizeof(V41VerifyStageSlotHeader) options:kShared];
        id<MTLBuffer> bWinStg = [dev newBufferWithLength:size_t(M) * kNumLayers * kWinRowBytes options:kShared];
        id<MTLBuffer> bCompSt = [dev newBufferWithLength:size_t(4u) * M * kCompRowBytes options:kShared];
        id<MTLBuffer> bIdxSt  = [dev newBufferWithLength:size_t(4u) * M * kIdxRowBytes options:kShared];
        id<MTLBuffer> bPkvSt  = [dev newBufferWithLength:size_t(M) * 3u * 512u * 4u options:kShared];
        id<MTLBuffer> bPgtSt  = [dev newBufferWithLength:size_t(M) * 3u * 512u * 4u options:kShared];
        id<MTLBuffer> bEngSt  = [dev newBufferWithLength:B * 3u * sizeof(int64_t) options:kShared];
        id<MTLBuffer> bAccNd  = [dev newBufferWithLength:B * kVerifyMaxTreeNodes * sizeof(uint16_t) options:kShared];
        id<MTLBuffer> bAccCnt = [dev newBufferWithLength:B * sizeof(uint32_t) options:kShared];
        id<MTLBuffer> bRingH  = [dev newBufferWithLength:sizeof(V41GpuFreedPagesRingHeader) options:kShared];
        id<MTLBuffer> bRingP  = [dev newBufferWithLength:64u * sizeof(V41FreedPageEntry) options:kShared];
        id<MTLBuffer> bDesc   = [dev newBufferWithLength:sizeof(V41VerifyStageBufferDesc) options:kShared];
        id<MTLBuffer> bSP     = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:kShared];
        id<MTLBuffer> bCArgs  = [dev newBufferWithLength:sizeof(V41VerifyCommitArgs) options:kShared];

        std::memset(bHdrs.contents, 0, bHdrs.length);
        std::memset(bWinStg.contents, 0, bWinStg.length);
        std::memset(bCompSt.contents, 0, bCompSt.length);
        std::memset(bIdxSt.contents, 0, bIdxSt.length);
        std::memset(bPkvSt.contents, 0, bPkvSt.length);
        std::memset(bPgtSt.contents, 0, bPgtSt.length);
        std::memset(bAccNd.contents, 0, bAccNd.length);
        std::memset(bAccCnt.contents, 0, bAccCnt.length);
        std::memset(bRingH.contents, 0, bRingH.length);
        std::memset(bRingP.contents, 0, bRingP.length);

        auto* hdrs = static_cast<V41VerifyStageSlotHeader*>(bHdrs.contents);
        auto* win_st = static_cast<uint8_t*>(bWinStg.contents);
        auto* comp_st = static_cast<uint8_t*>(bCompSt.contents);
        auto* idx_st = static_cast<uint8_t*>(bIdxSt.contents);
        auto* pkv_st = static_cast<float*>(bPkvSt.contents);
        auto* pgt_st = static_cast<float*>(bPgtSt.contents);
        auto* eng_st = static_cast<int64_t*>(bEngSt.contents);
        auto* acc_nd = static_cast<uint16_t*>(bAccNd.contents);
        auto* acc_cn = static_cast<uint32_t*>(bAccCnt.contents);

        for (uint32_t b = 0; b < B; ++b) {
            hdrs[b].slot_id  = static_cast<uint16_t>(b);
            hdrs[b].R        = static_cast<uint16_t>(R);
            hdrs[b].base_pos = init_last_pos[b] + 1;
            hdrs[b].is_tree  = (b == 5u) ? 1u : 0u;
            acc_cn[b]        = accept_cnt[b];
            for (uint32_t k = 0; k < 4u; ++k) acc_nd[b * kVerifyMaxTreeNodes + k] = paths[b][k];
            eng_st[b * 3u + 0u] = 1000 + b;
            eng_st[b * 3u + 1u] = 2000 + b;
            eng_st[b * 3u + 2u] = 3000 + b;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t m_row = b * R + r;
                const uint8_t tag = static_cast<uint8_t>((b + 1u) * 16u + r + 1u);
                for (uint32_t l = 0; l < kNumLayers; ++l) {
                    std::memset(win_st + (size_t(m_row) * kNumLayers + l) * kWinRowBytes, tag, kWinRowBytes);
                }
                for (uint32_t s = 0; s < 4u; ++s) {
                    std::memset(comp_st + (size_t(s) * M + m_row) * kCompRowBytes, static_cast<uint8_t>(tag ^ (s + 1u)), kCompRowBytes);
                    std::memset(idx_st + (size_t(s) * M + m_row) * kIdxRowBytes, static_cast<uint8_t>(tag + s + 1u), kIdxRowBytes);
                }
                for (uint32_t r2 = 0; r2 < 3u; ++r2) {
                    for (uint32_t d = 0; d < 512u; ++d) {
                        pkv_st[(size_t(m_row) * 3u + r2) * 512u + d] = float(tag) + 0.25f * float(r2);
                        pgt_st[(size_t(m_row) * 3u + r2) * 512u + d] = float(tag) + 0.5f * float(r2);
                    }
                }
            }
        }

        auto* rh = static_cast<V41GpuFreedPagesRingHeader*>(bRingH.contents);
        rh->capacity = 64u;
        rh->mask = 63u;
        rh->entries_ptr = bRingP.gpuAddress;

        V41VerifyStageBufferDesc desc{};
        std::memset(&desc, 0, sizeof(desc));
        desc.slot_hdrs_ptr          = bHdrs.gpuAddress;
        desc.win_ring_stage_ptr     = bWinStg.gpuAddress;
        desc.comp_kv_stage_ptr      = bCompSt.gpuAddress;
        desc.idx_stage_ptr          = bIdxSt.gpuAddress;
        desc.partial_kv_stage_ptr   = bPkvSt.gpuAddress;
        desc.partial_gate_stage_ptr = bPgtSt.gpuAddress;
        desc.engram_hist_stage_ptr  = bEngSt.gpuAddress;
        desc.accepted_nodes_ptr     = bAccNd.gpuAddress;
        desc.accepted_counts_ptr    = bAccCnt.gpuAddress;
        desc.freed_pages_ring_ptr   = bRingH.gpuAddress;
        desc.max_slots              = B;
        desc.max_rows_m             = M;
        desc.max_tree_nodes         = kVerifyMaxTreeNodes;
        *static_cast<V41VerifyStageBufferDesc*>(bDesc.contents) = desc;

        *static_cast<BatchedV41StatePool*>(bSP.contents) = sp_mgr.abi();

        V41VerifyCommitArgs ca{};
        std::memset(&ca, 0, sizeof(ca));
        ca.stage_desc_ptr = bDesc.gpuAddress;
        ca.state_pool_ptr = bSP.gpuAddress;
        ca.B              = B;
        ca.R_uniform      = R;
        ca.num_layers     = kNumLayers;
        ca.flags          = kVerifyCommitUseStagedEngram | kVerifyCommitPartialByNode | kVerifyCommitReleaseSpecPages;
        *static_cast<V41VerifyCommitArgs*>(bCArgs.contents) = ca;

        NSError* err = nil;
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 20;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b : {bHdrs, bWinStg, bCompSt, bIdxSt, bPkvSt, bPgtSt, bEngSt, bAccNd, bAccCnt, bRingH, bRingP, bDesc, bSP, bCArgs}) {
            [rset addAllocation:b];
        }
        [rset commit];
        [rt.queue4() addResidencySet:rset];

        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];
        [cb beginCommandBufferWithAllocator:al];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        p2_disp.encode_verify_commit_accepted(enc, at, bCArgs.gpuAddress, B);
        [enc endEncoding];
        [cb endCommandBuffer];
        if (!wait_q4_sync(rt, cb, &serr)) {
            [rt.queue4() removeResidencySet:rset];
            write_err(err_buf, err_len, serr);
            return -5;
        }

        uint32_t checks = 0u;
        // Check 1: seq 0 (c_b == 0) COMPLETELY UNTOUCHED!
        if (sp_mgr.slot_pos_data()[0] != 100) { write_err(err_buf, err_len, "c_b==0 modified slot_pos!"); return -10; }
        if (sp_mgr.partial_kv_fp32_data()[0] != 42.5f) { write_err(err_buf, err_len, "c_b==0 modified partial_kv!"); return -11; }
        if (sp_mgr.win_ring_data()[((0u * kMaxBatch + 0u) * kWinSize + (101u & 127u)) * kWinRowBytes] != 0xAAu) {
            write_err(err_buf, err_len, "c_b==0 modified win_ring!"); return -12;
        }
        ++checks;

        // Check 2: slot_pos & engram_hist updated for seq 1..5
        for (uint32_t b = 1u; b < B; ++b) {
            const int32_t expect_pos = init_last_pos[b] + static_cast<int32_t>(accept_cnt[b]);
            if (sp_mgr.slot_pos_data()[b] != expect_pos) {
                write_err(err_buf, err_len, "slot_pos mismatch on seq " + std::to_string(b)); return -13;
            }
            if (sp_mgr.engram_hist_data()[b * 3u + 2u] != static_cast<int64_t>(3000 + b)) {
                write_err(err_buf, err_len, "engram_hist mismatch on seq " + std::to_string(b)); return -14;
            }
        }
        ++checks;

        // Check 3: ratio=2 parity cases (seq 1 even->even, seq 2 even->odd, seq 3 odd->even, seq 4 odd->odd)
        const float pkv_seq2 = sp_mgr.partial_kv_fp32_data()[((2u * 3u + 0u) * 2u + 0u) * 512u + 0u];
        const float pkv_seq4 = sp_mgr.partial_kv_fp32_data()[((4u * 3u + 0u) * 2u + 0u) * 512u + 0u];
        if (pkv_seq2 != float((2u + 1u) * 16u + 2u + 1u)) { write_err(err_buf, err_len, "seq 2 even->odd partial_kv mismatch"); return -15; }
        if (pkv_seq4 != float((4u + 1u) * 16u + 1u + 1u)) { write_err(err_buf, err_len, "seq 4 odd->odd partial_kv mismatch"); return -16; }
        ++checks;

        // Check 4: seq 5 arbitrary tree path [0, 2, 5] wrote node 5's win_ring row to (512 + 2) & 127 = 2
        const uint8_t tree_expect_tag = static_cast<uint8_t>((5u + 1u) * 16u + 5u + 1u);
        const uint8_t tree_got_win = sp_mgr.win_ring_data()[((39u * kMaxBatch + 5u) * kWinSize + (514u & 127u)) * kWinRowBytes + 17u];
        if (tree_got_win != tree_expect_tag) { write_err(err_buf, err_len, "seq 5 tree win_ring L39 mismatch"); return -17; }
        const int32_t phys_tree_p4 = sp_mgr.get_page_table_entry(3u, 5u, 4u);
        const uint8_t tree_got_comp = sp_mgr.kv_page_ptr(phys_tree_p4)[2u * kCompRowBytes + 10u];
        if (tree_got_comp != static_cast<uint8_t>(tree_expect_tag ^ 4u)) {
            write_err(err_buf, err_len, "seq 5 tree kv_page ratio=1 mismatch"); return -18;
        }
        ++checks;

        // Check 5: atomic V41GpuFreedPagesRingHeader received seq 1's 4 released speculative COW pages!
        if (rh->gpu_write_head != 4u || rh->overflow_count != 0u) {
            write_err(err_buf, err_len, "freed_pages_ring head=" + std::to_string(rh->gpu_write_head) +
                      " overflow=" + std::to_string(rh->overflow_count));
            return -19;
        }
        const auto* ring_ents = static_cast<const V41FreedPageEntry*>(bRingP.contents);
        for (uint32_t s = 0; s < 4u; ++s) {
            if (sp_mgr.get_page_table_entry(s, 1u, spec_lp_seq1[s]) != -1) {
                write_err(err_buf, err_len, "released spec page_table entry not cleared to -1"); return -20;
            }
            bool found = false;
            for (uint32_t k = 0; k < rh->gpu_write_head; ++k) {
                if (ring_ents[k].phys_page == spec_pages_seq1[s] && ring_ents[k].kv_src_idx == s && ring_ents[k].slot_id == 1u) {
                    found = true; break;
                }
            }
            if (!found) { write_err(err_buf, err_len, "released spec phys page missing from freed ring"); return -21; }
        }
        ++checks;

        *out_checks_passed = checks;
        [rt.queue4() removeResidencySet:rset];
        p2_disp.shutdown();
        sp_mgr.shutdown();
        rt.close();
        return 0;
    }
}

// 6. Test Metal41Runtime hygiene: Cryptex metal resolver + 9-shader .mtlarc SHA-256 + q4_commit_mu + reset_safe
int wt1a_verify_runtime_hygiene(
    const char* native_root_c,
    char* metal_path_out,
    size_t metal_path_len,
    char* sha256_out,
    size_t sha256_len,
    uint32_t* hashed_shaders_out,
    char* err_buf,
    size_t err_len)
{
    @autoreleasepool {
        std::string tc_id;
        const std::string mp = v41::Metal41Runtime::resolve_cryptex_metal_compiler_path(&tc_id);
        if (metal_path_out && metal_path_len > 0) std::snprintf(metal_path_out, metal_path_len, "%s", mp.c_str());

        uint32_t cnt = 0u;
        std::string serr;
        const std::string sha = v41::Metal41Runtime::compute_shader_bundle_sha256(native_root_c, &cnt, &serr);
        if (sha.size() != 64u) { write_err(err_buf, err_len, serr); return -1; }
        if (sha256_out && sha256_len > 0) std::snprintf(sha256_out, sha256_len, "%s", sha.c_str());
        if (hashed_shaders_out) *hashed_shaders_out = cnt;

        v41::Metal41Runtime rt;
        if (!rt.is_ready()) { write_err(err_buf, err_len, rt.init_error()); return -2; }
        id<MTL4CommandAllocator> al = [rt.device() newCommandAllocator];
        const uint64_t tv = rt.commit_and_signal_q4(nullptr, 0u);
        if (tv == 0ULL) { write_err(err_buf, err_len, "commit_and_signal_q4 failed"); return -3; }
        if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) {
            write_err(err_buf, err_len, serr); return -4;
        }
        rt.close();
        return 0;
    }
}

// 7. Regression tests for WT-1A sharded diff audit findings:
//    (a) CRITICAL #2: comp_new_stage_ptr isolation with POISONED live KV pages (0 bit diffs vs P6+Epi!)
//    (b) HIGH #4: rt1_union_pairwise_merge_tree duplicate spanning >= 6 threads & R==1 intra-run dedup!
//    (c) HIGH #3: v41_p2_commit_verify_accepted freed-page ring overflow (never advances head / never wipes pt_slot!)
//    (d) MEDIUM #12/#13/#14: P5 encode_verify_indexer_bq16 & encode_verify_postcand_nax strict validation!
int wt1a_verify_audit_regressions_gpu(
    const char* native_root_c,
    uint32_t* out_subtests_passed,
    char* err_buf,
    size_t err_len)
{
    @autoreleasepool {
        *out_subtests_passed = 0u;
        std::string native_root(native_root_c);
        v41::Metal41Runtime rt;
        if (!rt.is_ready()) { write_err(err_buf, err_len, rt.init_error()); return -1; }
        id<MTLDevice> dev = rt.device();

        omlx::v41::StatePoolManager sp_mgr;
        omlx::v41::StatePoolConfig cfg{};
        cfg.n_kv_pages_cap = 256u;
        cfg.n_idx_pages_cap = 256u;
        cfg.kv_slab_shift = 17u;
        cfg.idx_slab_shift = 17u;
        std::string serr;
        if (!sp_mgr.init_with_device(cfg, dev, &serr)) { write_err(err_buf, err_len, serr); return -2; }

        omlx::v41::DecodeAttnDispatcher p2_disp;
        if (!p2_disp.init_with_shared_runtime(&sp_mgr, native_root, dev, rt.queue4(), rt.compiler(), &serr)) {
            write_err(err_buf, err_len, serr); return -3;
        }
        omlx::v41::csa2::Csa2W0P2v3Dispatcher p6_disp;
        auto p6_rep = p6_disp.initialize(dev, native_root + "/shaders/p6_csa2_w0p2v3.metal");
        if (!p6_rep.ok) { write_err(err_buf, err_len, p6_rep.error); return -4; }

        omlx::v41::p5::Metal41P5IndexerDispatcher p5_disp;
        if (!p5_disp.initialize(dev, native_root + "/shaders/p5_indexer_w0p1v2.metal", &serr)) {
            write_err(err_buf, err_len, serr); return -5;
        }

        NSError* err = nil;
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 16;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTL4CommandAllocator> al = [dev newCommandAllocator];

        uint32_t passed = 0u;

        // --- Subtest (a): CRITICAL #2 comp_new_stage_ptr isolation with poisoned live KV pages ---
        {
            // start_pos=2048, ratio=2 -> committed_pooled = 1024; R=6 -> new candidate rows at 1024 (r=1), 1025 (r=3), 1026 (r=5)!
            constexpr uint32_t B = 1u, R = 6u, prior_rows = 128u, start_pos = 2048u;
            constexpr uint32_t num_pooled = 1027u, ratio = 2u;
            constexpr uint32_t layer_idx = 2u, kv_src_idx = 0u, win_stride = 128u + R, max_u = R * kIdxTopK;

            sp_mgr.ensure_slot_active(0u);
            sp_mgr.slot_pos_data()[0] = int32_t(start_pos) - 1;
            std::vector<uint8_t> win_prior(prior_rows * kWinRowBytes);
            std::vector<uint8_t> win_new(R * kWinRowBytes);
            std::vector<uint8_t> pool_all(num_pooled * kCompRowBytes);
            std::vector<uint8_t> comp_stage(R * kCompRowBytes, 0u);
            uint32_t seed = 0x12345678u;
            auto nxt = [&]() -> uint32_t { seed = seed * 1664525u + 1013904223u; return seed; };
            for (uint32_t r = 0; r < prior_rows; ++r) {
                for (uint32_t d = 0; d < 512u; ++d) win_prior[r * kWinRowBytes + d] = uint8_t(((nxt() >> 24) & 0x77u));
                for (uint32_t s = 0; s < 16u; ++s) win_prior[r * kWinRowBytes + 512u + s] = 125u;
                const uint32_t ring_idx = (start_pos - prior_rows + r) & 127u;
                std::memcpy(sp_mgr.win_ring_data() + ((size_t(layer_idx) * kMaxBatch + 0u) * kWinSize + ring_idx) * kWinRowBytes,
                            &win_prior[r * kWinRowBytes], kWinRowBytes);
            }
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t d = 0; d < 512u; ++d) win_new[r * kWinRowBytes + d] = uint8_t(((nxt() >> 24) & 0x77u));
                for (uint32_t s = 0; s < 16u; ++s) win_new[r * kWinRowBytes + 512u + s] = 125u;
            }
            for (uint32_t p = 0; p < num_pooled; ++p) {
                for (uint32_t d = 0; d < 256u; ++d) pool_all[p * kCompRowBytes + d] = uint8_t((nxt() >> 16) & 0xFFu);
                for (uint32_t s = 0; s < 32u; ++s) pool_all[p * kCompRowBytes + 256u + s] = uint8_t(24u + (p % 16u));
            }
            // Place candidate rows 1024, 1025, 1026 into comp_stage at r_cand = 1, 3, 5!
            std::memcpy(&comp_stage[1u * kCompRowBytes], &pool_all[1024u * kCompRowBytes], kCompRowBytes);
            std::memcpy(&comp_stage[3u * kCompRowBytes], &pool_all[1025u * kCompRowBytes], kCompRowBytes);
            std::memcpy(&comp_stage[5u * kCompRowBytes], &pool_all[1026u * kCompRowBytes], kCompRowBytes);

            // Populate live KV pages 0..8, and POISON rows 1024..1026 (page 8, rows 0..2) in live kv_slabs!
            for (uint32_t lp = 0; lp < 9u; ++lp) {
                const int32_t phys = sp_mgr.alloc_kv_page();
                sp_mgr.set_page_table_entry(kv_src_idx, 0u, lp, phys);
                uint8_t* dst = sp_mgr.kv_page_ptr(phys);
                const uint32_t r0 = lp * kPageRows;
                if (lp < 8u) {
                    std::memcpy(dst, &pool_all[r0 * kCompRowBytes], kPageRows * kCompRowBytes);
                } else {
                    std::memset(dst, 0x77, kPageRows * kCompRowBytes); // POISON live uncommitted page!
                }
            }

            id<MTLBuffer> bQ       = [dev newBufferWithLength:R * 64u * 512u * 2u options:kShared];
            id<MTLBuffer> bWinNew  = [dev newBufferWithLength:R * kWinRowBytes options:kShared];
            id<MTLBuffer> bCompStg = [dev newBufferWithLength:R * kCompRowBytes options:kShared];
            id<MTLBuffer> bTopkRaw = [dev newBufferWithLength:R * kIdxTopK * 4u options:kShared];
            id<MTLBuffer> bUIdx    = [dev newBufferWithLength:max_u * 4u options:kShared];
            id<MTLBuffer> bUMsk    = [dev newBufferWithLength:max_u * 8u options:kShared];
            id<MTLBuffer> bUCnt    = [dev newBufferWithLength:4u options:kShared];
            id<MTLBuffer> bScrK    = [dev newBufferWithLength:2u * max_u * 4u options:kShared];
            id<MTLBuffer> bScrM    = [dev newBufferWithLength:2u * max_u * 8u options:kShared];
            id<MTLBuffer> bWinBf   = [dev newBufferWithLength:win_stride * 512u * 2u options:kShared];
            id<MTLBuffer> bPoolBf  = [dev newBufferWithLength:max_u * 512u * 2u options:kShared];
            id<MTLBuffer> bTopkOut = [dev newBufferWithLength:R * kIdxTopK * 4u options:kShared];
            id<MTLBuffer> bSinks   = [dev newBufferWithLength:64u * 4u options:kShared];
            id<MTLBuffer> bRope    = [dev newBufferWithLength:sizeof(V41InlineRopeParams) options:kShared];
            id<MTLBuffer> bOutV    = [dev newBufferWithLength:R * 64u * 512u * 2u options:kShared];
            id<MTLBuffer> bUArgs   = [dev newBufferWithLength:sizeof(V41VerifyUnionArgs) options:kShared];
            id<MTLBuffer> bFArgs   = [dev newBufferWithLength:sizeof(V41VerifyFusedUnpackArgs) options:kShared];
            id<MTLBuffer> bVArgs   = [dev newBufferWithLength:sizeof(V41VerifyV3ShortParams) options:kShared];
            // P6 oracle buffers
            id<MTLBuffer> bP6Win   = [dev newBufferWithLength:(prior_rows + R) * kWinRowBytes options:kShared];
            id<MTLBuffer> bP6Pool  = [dev newBufferWithLength:num_pooled * kCompRowBytes options:kShared];
            id<MTLBuffer> bP6Topk  = [dev newBufferWithLength:R * kIdxTopK * 4u options:kShared];
            id<MTLBuffer> bP6Out   = [dev newBufferWithLength:R * 64u * 512u * 2u options:kShared];
            id<MTLBuffer> bP6SL    = [dev newBufferWithLength:(prior_rows + R) * 512u * 2u options:kShared];
            id<MTLBuffer> bP6SP    = [dev newBufferWithLength:num_pooled * 512u * 2u options:kShared];
            id<MTLBuffer> bP6Prm   = [dev newBufferWithLength:sizeof(P6Csa2Params) options:kShared];
            id<MTLBuffer> bP6UPrm  = [dev newBufferWithLength:sizeof(P6UnpackParams) options:kShared];

            uint16_t* qp = static_cast<uint16_t*>(bQ.contents);
            for (size_t i = 0; i < R * 64u * 512u; ++i) qp[i] = uint16_t(0x3D00u + (nxt() & 0xFFu));
            float* sp = static_cast<float*>(bSinks.contents);
            for (int h = 0; h < 64; ++h) sp[h] = -1.5f;
            *static_cast<V41InlineRopeParams*>(bRope.contents) = build_inline_rope_params();
            std::memcpy(bWinNew.contents, win_new.data(), win_new.size());
            std::memcpy(bCompStg.contents, comp_stage.data(), comp_stage.size());

            int32_t* tk = static_cast<int32_t*>(bTopkRaw.contents);
            uint32_t* tk6 = static_cast<uint32_t*>(bP6Topk.contents);
            for (uint32_t qi = 0; qi < R; ++qi) {
                for (uint32_t j = 0; j < 509u; ++j) {
                    tk[qi * kIdxTopK + j] = int32_t(j * 2u);
                    tk6[qi * kIdxTopK + j] = j * 2u;
                }
                // Include candidate pooled rows 1024, 1025, 1026 in topk!
                tk[qi * kIdxTopK + 509u] = 1024; tk6[qi * kIdxTopK + 509u] = 1024u;
                tk[qi * kIdxTopK + 510u] = 1025; tk6[qi * kIdxTopK + 510u] = 1025u;
                tk[qi * kIdxTopK + 511u] = 1026; tk6[qi * kIdxTopK + 511u] = 1026u;
            }

            V41VerifyUnionArgs uargs{};
            std::memset(&uargs, 0, sizeof(uargs));
            uargs.topk_raw_ptr = bTopkRaw.gpuAddress; uargs.union_idx_ptr = bUIdx.gpuAddress;
            uargs.union_qmask_ptr = bUMsk.gpuAddress; uargs.union_cnt_ptr = bUCnt.gpuAddress;
            uargs.scratch_k_ptr = bScrK.gpuAddress; uargs.scratch_m_ptr = bScrM.gpuAddress;
            uargs.B = B; uargs.R_uniform = R; uargs.max_u = max_u; uargs.scratch_stride = max_u;
            *static_cast<V41VerifyUnionArgs*>(bUArgs.contents) = uargs;

            const BatchedV41StatePool sp_abi = sp_mgr.abi();
            V41VerifyFusedUnpackArgs fargs{};
            std::memset(&fargs, 0, sizeof(fargs));
            fargs.win_ring_ptr = sp_abi.win_ring_ptr; fargs.win_new_ptr = bWinNew.gpuAddress;
            for (int s = 0; s < 16; ++s) fargs.kv_slabs[s] = sp_abi.kv_page_slab_ptrs[s];
            fargs.comp_new_stage_ptr = bCompStg.gpuAddress; // TRANSACTIONAL STAGE!
            fargs.page_table_ptr = sp_abi.page_table_ptr; fargs.union_idx_ptr = bUIdx.gpuAddress;
            fargs.union_cnt_ptr = bUCnt.gpuAddress; fargs.topk_in_ptr = bTopkRaw.gpuAddress;
            fargs.out_win_bf_ptr = bWinBf.gpuAddress; fargs.out_pool_bf_ptr = bPoolBf.gpuAddress;
            fargs.out_topk_ptr = bTopkOut.gpuAddress;
            fargs.B = B; fargs.R_uniform = R; fargs.max_u = max_u; fargs.win_stride = win_stride;
            fargs.layer_idx = layer_idx; fargs.start_pos_uniform = start_pos; fargs.prior_rows_uniform = prior_rows;
            fargs.kv_src_idx = kv_src_idx; fargs.num_pooled_uniform = num_pooled; fargs.ratio = ratio;
            fargs.slab_shift = sp_abi.kv_slab_shift; fargs.slab_mask = sp_abi.kv_slab_mask;
            fargs.n_pages_cap = sp_abi.n_kv_pages_cap; fargs.flags = kVerifyUnpackWin | kVerifyUnpackPool;
            fargs.num_layers = kNumLayers;
            *static_cast<V41VerifyFusedUnpackArgs*>(bFArgs.contents) = fargs;

            V41VerifyV3ShortParams vprm{};
            std::memset(&vprm, 0, sizeof(vprm));
            vprm.B = B; vprm.R_uniform = R; vprm.total_q = R; vprm.max_u = max_u; vprm.win_stride = win_stride;
            vprm.prior_rows_uniform = prior_rows; vprm.start_pos_uniform = start_pos; vprm.ratio = ratio;
            vprm.topk_k = kIdxTopK; vprm.is_tree = 0u; vprm.fuse_epi = 1u; vprm.rope_mode = kRopeModeInlineYarn;
            vprm.use_10k_rope = 0u; vprm.win_size = 128u; vprm.scale = 1.0f / std::sqrt(512.0f);
            *static_cast<V41VerifyV3ShortParams*>(bVArgs.contents) = vprm;

            std::memcpy(bP6Win.contents, win_prior.data(), win_prior.size());
            std::memcpy(static_cast<uint8_t*>(bP6Win.contents) + win_prior.size(), win_new.data(), win_new.size());
            std::memcpy(bP6Pool.contents, pool_all.data(), pool_all.size());
            *static_cast<P6UnpackParams*>(bP6UPrm.contents) = P6UnpackParams{prior_rows + R, num_pooled, 0u, 0u};
            P6Csa2Params p6p{};
            std::memset(&p6p, 0, sizeof(p6p));
            p6p.offset = int32_t(start_pos); p6p.window = 128; p6p.ratio = int32_t(ratio);
            p6p.num_pooled = int32_t(num_pooled); p6p.num_window = int32_t(prior_rows + R);
            p6p.seq_len = int32_t(R); p6p.topk_k = int32_t(kIdxTopK); p6p.num_heads = 64;
            p6p.rope_pos_offset = int32_t(start_pos);
            p6p.flags = kP6FlagFuseEpilogue | kP6FlagInlineYarnRope;
            p6p.scale = 1.0f / std::sqrt(512.0f); p6p.layer_idx = layer_idx; p6p.rope_theta_kind = kP6RopeTheta40kYarn;
            *static_cast<P6Csa2Params*>(bP6Prm.contents) = p6p;

            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 32;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
            for (id<MTLBuffer> b : {bQ, bWinNew, bCompStg, bTopkRaw, bUIdx, bUMsk, bUCnt, bScrK, bScrM, bWinBf, bPoolBf,
                                    bTopkOut, bSinks, bRope, bOutV, bUArgs, bFArgs, bVArgs,
                                    bP6Win, bP6Pool, bP6Topk, bP6Out, bP6SL, bP6SP, bP6Prm, bP6UPrm}) {
                [rset addAllocation:b];
            }
            [rset commit]; [rt.queue4() addResidencySet:rset];

            if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) { write_err(err_buf, err_len, serr); return -10; }
            [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            p2_disp.encode_verify_union_remap(enc, at, bUArgs.gpuAddress, bFArgs.gpuAddress, B, R, false);
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            p2_disp.encode_verify_fused_dedup_unpack(enc, at, bFArgs.gpuAddress, B, win_stride + max_u);
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            p2_disp.encode_verify_batched_tree_v3_short_epi(
                enc, at, bQ.gpuAddress, bWinBf.gpuAddress, bPoolBf.gpuAddress, bTopkOut.gpuAddress,
                bSinks.gpuAddress, bRope.gpuAddress, 0ULL, bVArgs.gpuAddress, bOutV.gpuAddress, bVArgs.gpuAddress, R, true);
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            omlx::v41::csa2::Csa2GpuAddresses addrs{};
            addrs.q_bf16 = bQ.gpuAddress; addrs.window_packed = bP6Win.gpuAddress; addrs.pooled_packed = bP6Pool.gpuAddress;
            addrs.topk_u32 = bP6Topk.gpuAddress; addrs.attn_sinks_fp32 = bSinks.gpuAddress;
            addrs.rope_cos_fp32 = bRope.gpuAddress; addrs.rope_sin_fp32 = 0ULL;
            addrs.out_bf16 = bP6Out.gpuAddress; addrs.scratch_local_bf = bP6SL.gpuAddress;
            addrs.scratch_pooled_bf = bP6SP.gpuAddress; addrs.params_gpu = bP6Prm.gpuAddress;
            addrs.unpack_params_gpu = bP6UPrm.gpuAddress;
            p6_disp.encode_mtl4(enc, at, p6p, addrs, true);
            [enc endEncoding]; [cb endCommandBuffer];
            if (!wait_q4_sync(rt, cb, &serr)) { [rt.queue4() removeResidencySet:rset]; write_err(err_buf, err_len, serr); return -11; }

            const uint16_t* got = static_cast<const uint16_t*>(bOutV.contents);
            const uint16_t* ref = static_cast<const uint16_t*>(bP6Out.contents);
            size_t diffs = 0;
            for (size_t i = 0; i < R * 64u * 512u; ++i) if (got[i] != ref[i]) ++diffs;
            [rt.queue4() removeResidencySet:rset];
            if (diffs != 0) {
                write_err(err_buf, err_len, "CRITICAL #2 regression failed: comp_new_stage_ptr diffs=" + std::to_string(diffs));
                return -12;
            }
            ++passed;
        }

        // --- Subtest (b): HIGH #4 multi-thread duplicate span (>= 6 threads) & R==1 intra-run dedup ---
        {
            // B=2: seq 0 has R=1 with 20 duplicates of key 77; seq 1 has R=4 with 40 duplicates of key 42 across all 4 runs!
            constexpr uint32_t B = 2u, max_u = 2048u;
            id<MTLBuffer> bRaw  = [dev newBufferWithLength:5u * kIdxTopK * 4u options:kShared];
            id<MTLBuffer> bOff  = [dev newBufferWithLength:3u * 4u options:kShared];
            id<MTLBuffer> bLen  = [dev newBufferWithLength:2u * 4u options:kShared];
            id<MTLBuffer> bUIdx = [dev newBufferWithLength:B * max_u * 4u options:kShared];
            id<MTLBuffer> bUMsk = [dev newBufferWithLength:B * max_u * 8u options:kShared];
            id<MTLBuffer> bUCnt = [dev newBufferWithLength:B * 4u options:kShared];
            id<MTLBuffer> bScrK = [dev newBufferWithLength:B * 2u * max_u * 4u options:kShared];
            id<MTLBuffer> bScrM = [dev newBufferWithLength:B * 2u * max_u * 8u options:kShared];
            id<MTLBuffer> bUA   = [dev newBufferWithLength:sizeof(V41VerifyUnionArgs) options:kShared];
            id<MTLBuffer> bFA   = [dev newBufferWithLength:sizeof(V41VerifyFusedUnpackArgs) options:kShared];
            id<MTLBuffer> bTkO  = [dev newBufferWithLength:5u * kIdxTopK * 4u options:kShared];

            uint32_t* offs = static_cast<uint32_t*>(bOff.contents); offs[0] = 0u; offs[1] = 1u; offs[2] = 5u;
            uint32_t* lens = static_cast<uint32_t*>(bLen.contents); lens[0] = 1u; lens[1] = 4u;
            int32_t* raw = static_cast<int32_t*>(bRaw.contents);
            // seq 0 (R=1): 20 copies of 77, followed by 78..569 (512 entries -> 20 dupes span 10 threads!)
            for (uint32_t j = 0; j < 20u; ++j) raw[j] = 77;
            for (uint32_t j = 20u; j < kIdxTopK; ++j) raw[j] = 78 + int32_t(j - 20u);
            // seq 1 (R=4): each run has 15 copies of 42 (total 60 copies spanning >= 8 threads!) + unique keys
            for (uint32_t r = 0; r < 4u; ++r) {
                int32_t* row = raw + (1u + r) * kIdxTopK;
                for (uint32_t j = 0; j < 15u; ++j) row[j] = 42;
                for (uint32_t j = 15u; j < kIdxTopK; ++j) row[j] = 100 + int32_t(j - 15u) * 4 + int32_t(r);
            }

            V41VerifyUnionArgs uargs{};
            std::memset(&uargs, 0, sizeof(uargs));
            uargs.topk_raw_ptr = bRaw.gpuAddress; uargs.union_idx_ptr = bUIdx.gpuAddress;
            uargs.union_qmask_ptr = bUMsk.gpuAddress; uargs.union_cnt_ptr = bUCnt.gpuAddress;
            uargs.scratch_k_ptr = bScrK.gpuAddress; uargs.scratch_m_ptr = bScrM.gpuAddress;
            uargs.seq_offsets_ptr = bOff.gpuAddress; uargs.seq_lens_ptr = bLen.gpuAddress;
            uargs.B = B; uargs.R_uniform = 0u; uargs.max_u = max_u; uargs.scratch_stride = max_u;
            *static_cast<V41VerifyUnionArgs*>(bUA.contents) = uargs;

            V41VerifyFusedUnpackArgs fargs{};
            std::memset(&fargs, 0, sizeof(fargs));
            fargs.union_idx_ptr = bUIdx.gpuAddress; fargs.union_cnt_ptr = bUCnt.gpuAddress;
            fargs.topk_in_ptr = bRaw.gpuAddress; fargs.out_topk_ptr = bTkO.gpuAddress;
            fargs.seq_offsets_ptr = bOff.gpuAddress; fargs.seq_lens_ptr = bLen.gpuAddress;
            fargs.B = B; fargs.max_u = max_u; fargs.ratio = 1u; fargs.num_pooled_uniform = 10000u;
            *static_cast<V41VerifyFusedUnpackArgs*>(bFA.contents) = fargs;

            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 16;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
            for (id<MTLBuffer> b : {bRaw, bOff, bLen, bUIdx, bUMsk, bUCnt, bScrK, bScrM, bUA, bFA, bTkO}) [rset addAllocation:b];
            [rset commit]; [rt.queue4() addResidencySet:rset];

            if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) { write_err(err_buf, err_len, serr); return -20; }
            [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            p2_disp.encode_verify_union_remap(enc, at, bUA.gpuAddress, bFA.gpuAddress, B, 5u, false);
            [enc endEncoding]; [cb endCommandBuffer];
            if (!wait_q4_sync(rt, cb, &serr)) { [rt.queue4() removeResidencySet:rset]; write_err(err_buf, err_len, serr); return -21; }

            const uint32_t* cnts = static_cast<const uint32_t*>(bUCnt.contents);
            const int32_t* uidx = static_cast<const int32_t*>(bUIdx.contents);
            const uint64_t* umsk = static_cast<const uint64_t*>(bUMsk.contents);
            [rt.queue4() removeResidencySet:rset];
            // seq 0 (R=1): 20 copies of 77 -> 1 copy + 492 unique keys = 493!
            if (cnts[0] != 493u || uidx[0] != 77 || uidx[1] != 78 || umsk[0] != 1ULL) {
                write_err(err_buf, err_len, "HIGH #4 R==1 dedup failed: cnt=" + std::to_string(cnts[0])); return -22;
            }
            // seq 1 (R=4): 60 copies of 42 -> 1 copy with mask 0xF + 4*497 = 1989 unique keys!
            if (cnts[1] != 1989u || uidx[max_u + 0u] != 42 || uidx[max_u + 1u] != 100 || umsk[max_u + 0u] != 0xFULL) {
                write_err(err_buf, err_len, "HIGH #4 multi-thread dup span failed: cnt=" + std::to_string(cnts[1]) +
                          " mask=" + std::to_string(umsk[max_u + 0u]));
                return -23;
            }
            ++passed;
        }

        // --- Subtest (c): HIGH #3 freed-page ring overflow safety (never advances head / never wipes pt_slot!) ---
        {
            constexpr uint32_t slot = 7u, R = 8u;
            sp_mgr.ensure_slot_active(slot);
            sp_mgr.slot_pos_data()[slot] = 253; // base_pos=254, c_b=2 -> tries to free 4 speculative pages!
            int32_t orig_phys[4] = {-1, -1, -1, -1};
            const uint32_t spec_lp[4] = {1u, 1u, 1u, 2u};
            for (uint32_t s = 0; s < 4u; ++s) {
                for (uint32_t lp = 0; lp < 4u; ++lp) {
                    const int32_t p = sp_mgr.alloc_kv_page();
                    sp_mgr.set_page_table_entry(s, slot, lp, p);
                    if (lp == spec_lp[s]) orig_phys[s] = p;
                }
            }
            id<MTLBuffer> bHdr  = [dev newBufferWithLength:sizeof(V41VerifyStageSlotHeader) options:kShared];
            id<MTLBuffer> bAccN = [dev newBufferWithLength:kVerifyMaxTreeNodes * 2u options:kShared];
            id<MTLBuffer> bAccC = [dev newBufferWithLength:4u options:kShared];
            id<MTLBuffer> bRH   = [dev newBufferWithLength:sizeof(V41GpuFreedPagesRingHeader) options:kShared];
            id<MTLBuffer> bRP   = [dev newBufferWithLength:2u * sizeof(V41FreedPageEntry) options:kShared];
            id<MTLBuffer> bDesc = [dev newBufferWithLength:sizeof(V41VerifyStageBufferDesc) options:kShared];
            id<MTLBuffer> bSP   = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:kShared];
            id<MTLBuffer> bCA   = [dev newBufferWithLength:sizeof(V41VerifyCommitArgs) options:kShared];
            std::memset(bHdr.contents, 0, bHdr.length);
            std::memset(bAccN.contents, 0, bAccN.length);
            std::memset(bRH.contents, 0, bRH.length);
            std::memset(bRP.contents, 0, bRP.length);
            auto* h = static_cast<V41VerifyStageSlotHeader*>(bHdr.contents);
            h->slot_id = slot; h->R = R; h->base_pos = 254;
            static_cast<uint16_t*>(bAccN.contents)[0] = 0u;
            static_cast<uint16_t*>(bAccN.contents)[1] = 1u;
            *static_cast<uint32_t*>(bAccC.contents) = 2u;
            auto* rh = static_cast<V41GpuFreedPagesRingHeader*>(bRH.contents);
            rh->capacity = 2u; rh->mask = 1u; rh->entries_ptr = bRP.gpuAddress; // Tight capacity=2 for 4 pages -> 2 overflows!
            V41VerifyStageBufferDesc desc{}; std::memset(&desc, 0, sizeof(desc));
            desc.slot_hdrs_ptr = bHdr.gpuAddress; desc.accepted_nodes_ptr = bAccN.gpuAddress;
            desc.accepted_counts_ptr = bAccC.gpuAddress; desc.freed_pages_ring_ptr = bRH.gpuAddress;
            desc.max_slots = 1u; desc.max_rows_m = R; desc.max_tree_nodes = kVerifyMaxTreeNodes;
            *static_cast<V41VerifyStageBufferDesc*>(bDesc.contents) = desc;
            *static_cast<BatchedV41StatePool*>(bSP.contents) = sp_mgr.abi();
            V41VerifyCommitArgs ca{}; std::memset(&ca, 0, sizeof(ca));
            ca.stage_desc_ptr = bDesc.gpuAddress; ca.state_pool_ptr = bSP.gpuAddress;
            ca.B = 1u; ca.R_uniform = R; ca.num_layers = kNumLayers; ca.flags = kVerifyCommitReleaseSpecPages;
            *static_cast<V41VerifyCommitArgs*>(bCA.contents) = ca;

            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new]; rsd.initialCapacity = 12;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
            for (id<MTLBuffer> b : {bHdr, bAccN, bAccC, bRH, bRP, bDesc, bSP, bCA}) [rset addAllocation:b];
            [rset commit]; [rt.queue4() addResidencySet:rset];

            if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) { write_err(err_buf, err_len, serr); return -30; }
            [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            p2_disp.encode_verify_commit_accepted(enc, at, bCA.gpuAddress, 1u);
            [enc endEncoding]; [cb endCommandBuffer];
            if (!wait_q4_sync(rt, cb, &serr)) { [rt.queue4() removeResidencySet:rset]; write_err(err_buf, err_len, serr); return -31; }
            [rt.queue4() removeResidencySet:rset];

            if (rh->gpu_write_head != 2u || rh->overflow_count != 2u) {
                write_err(err_buf, err_len, "HIGH #3 overflow ring head=" + std::to_string(rh->gpu_write_head) +
                          " ovf=" + std::to_string(rh->overflow_count));
                return -32;
            }
            // Pages 0 & 1 were freed (pt_slot == -1); pages 2 & 3 overflowed and MUST remain intact (pt_slot == orig_phys)!
            if (sp_mgr.get_page_table_entry(0u, slot, spec_lp[0]) != -1 ||
                sp_mgr.get_page_table_entry(1u, slot, spec_lp[1]) != -1 ||
                sp_mgr.get_page_table_entry(2u, slot, spec_lp[2]) != orig_phys[2] ||
                sp_mgr.get_page_table_entry(3u, slot, spec_lp[3]) != orig_phys[3]) {
                write_err(err_buf, err_len, "HIGH #3 overflow wiped pt_slot of unfreed page!");
                return -33;
            }
            ++passed;
        }

        // --- Subtest (d): MEDIUM #12/#13/#14 P5 strict validation checks ---
        {
            uint8_t dummy_prm[256] = {};
            if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) { write_err(err_buf, err_len, serr); return -40; }
            [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            omlx::v41::p5::P5VerifyIndexerArgs va{};
            std::memset(&va, 0, sizeof(va));
            va.B = 1u; va.total_q = 4u; va.R_uniform = 4u; va.P_stride = 100u; // invalid: not % 32!
            va.layer_idx = 2u; va.q_gpu_addr = 1; va.w_gpu_addr = 1; va.vis_per_q_addr = 1;
            va.scores_u16_addr = 1; va.split_hist_addr = 1; va.lo_hists_addr = 1; va.meta_addr = 1;
            va.out_idx_addr = 1; va.keys_gpu_addr = 1; va.param_buf_gpu_addr = 1; va.param_buf_cpu_ptr = dummy_prm;
            va.param_buf_bytes = sizeof(dummy_prm);
            if (p5_disp.encode_verify_indexer_bq16(enc, at, va, &serr)) { write_err(err_buf, err_len, "P_stride%32 accepted!"); return -41; }

            va.P_stride = 128u; va.layer_idx = 20u; // L20 do_blocks with bmax_u16_addr=0 MUST fail!
            if (p5_disp.encode_verify_indexer_bq16(enc, at, va, &serr)) { write_err(err_buf, err_len, "L20 null bmax accepted!"); return -42; }

            omlx::v41::p5::P5VerifyPostCandArgs pa{};
            std::memset(&pa, 0, sizeof(pa));
            pa.B = 2u; pa.total_q = 4u; pa.R_uniform = 2u; pa.n_blks = 16u; pa.shared_blocks = true;
            pa.seq_offsets_addr = 1; pa.seq_lens_addr = 1; // ragged + shared_blocks MUST fail!
            pa.q_gpu_addr = 1; pa.w_gpu_addr = 1; pa.block_idx_addr = 1; pa.vis_per_q_addr = 1;
            pa.scores_u16_addr = 1; pa.out_idx_addr = 1; pa.keys_gpu_addr = 1;
            pa.param_buf_gpu_addr = 1; pa.param_buf_cpu_ptr = dummy_prm;
            pa.param_buf_bytes = sizeof(dummy_prm);
            if (p5_disp.encode_verify_postcand_nax(enc, at, pa, &serr)) { write_err(err_buf, err_len, "ragged shared_blocks accepted!"); return -43; }
            [enc endEncoding]; [cb endCommandBuffer];
            ++passed;
        }

        // --- Subtest (e): Audit #18 DEV-05 runtime fail-closed checks for Gate 3 #1753 ---
        {
            uint8_t dummy_prm[1024] = {};
            uint32_t bad_off0[2] = {1u, 3u};
            uint32_t bad_len0[2] = {2u, 2u};
            uint32_t bad_off_gap[2] = {0u, 3u};
            uint32_t bad_len_gap[2] = {2u, 1u};
            uint32_t ok_off[2] = {0u, 2u};
            uint32_t ok_len[2] = {2u, 2u};

            if (!rt.reset_command_allocator_safe(al, 10000ULL, &serr)) { write_err(err_buf, err_len, serr); return -50; }
            [cb beginCommandBufferWithAllocator:al];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1. encode_verify_indexer_bq16: non-contiguous seq_offsets_cpu & undersized param_buf_bytes
            omlx::v41::p5::P5VerifyIndexerArgs va{};
            std::memset(&va, 0, sizeof(va));
            va.B = 2u; va.total_q = 4u; va.R_uniform = 2u; va.R_max = 2u; va.P_stride = 128u; va.layer_idx = 2u;
            va.seq_offsets_addr = 1; va.seq_lens_addr = 1;
            va.seq_offsets_cpu = bad_off0; va.seq_lens_cpu = bad_len0;
            va.q_gpu_addr = 1; va.w_gpu_addr = 1; va.vis_per_q_addr = 1;
            va.scores_u16_addr = 1; va.split_hist_addr = 1; va.lo_hists_addr = 1; va.meta_addr = 1;
            va.out_idx_addr = 1; va.keys_gpu_addr = 1;
            va.param_buf_gpu_addr = 1; va.param_buf_cpu_ptr = dummy_prm; va.param_buf_bytes = sizeof(dummy_prm);
            va.use_streaming_profk = false;
            serr.clear();
            if (p5_disp.encode_verify_indexer_bq16(enc, at, va, &serr) || serr.find("strictly contiguous") == std::string::npos) {
                write_err(err_buf, err_len, "bq16 accepted seq_offsets_cpu[0]!=0: " + serr); return -51;
            }
            va.seq_offsets_cpu = bad_off_gap; va.seq_lens_cpu = bad_len_gap;
            serr.clear();
            if (p5_disp.encode_verify_indexer_bq16(enc, at, va, &serr) || serr.find("strictly contiguous") == std::string::npos) {
                write_err(err_buf, err_len, "bq16 accepted gapped seq_offsets_cpu: " + serr); return -52;
            }
            va.seq_offsets_cpu = ok_off; va.seq_lens_cpu = ok_len;
            va.param_buf_bytes = 128ULL; // < 256 B per chunk
            serr.clear();
            if (p5_disp.encode_verify_indexer_bq16(enc, at, va, &serr) || serr.find("param_buf_bytes too small") == std::string::npos) {
                write_err(err_buf, err_len, "bq16 accepted undersized param_buf_bytes: " + serr); return -53;
            }

            // 2. encode_verify_source_streaming_with_gt_cap: non-contiguous seq_offsets_cpu & undersized param_buf_bytes
            omlx::v41::p5::P5VerifyIndexerArgs vs = va;
            vs.topk_sc_u16_addr = 1;
            vs.stream_ring_addr = 1;
            vs.stream_ring_bytes = (64ULL << 20);
            vs.use_streaming_profk = true;
            vs.param_buf_bytes = sizeof(dummy_prm);
            vs.seq_offsets_cpu = bad_off0; vs.seq_lens_cpu = bad_len0;
            serr.clear();
            if (p5_disp.encode_verify_source_streaming_with_gt_cap(enc, at, vs, 0u, &serr) || serr.find("strictly contiguous") == std::string::npos) {
                write_err(err_buf, err_len, "streaming accepted seq_offsets_cpu[0]!=0: " + serr); return -54;
            }
            vs.seq_offsets_cpu = bad_off_gap; vs.seq_lens_cpu = bad_len_gap;
            serr.clear();
            if (p5_disp.encode_verify_source_streaming_with_gt_cap(enc, at, vs, 0u, &serr) || serr.find("strictly contiguous") == std::string::npos) {
                write_err(err_buf, err_len, "streaming accepted gapped seq_offsets_cpu: " + serr); return -55;
            }
            vs.seq_offsets_cpu = ok_off; vs.seq_lens_cpu = ok_len;
            vs.param_buf_bytes = 128ULL; // < 512 B per wave
            serr.clear();
            if (p5_disp.encode_verify_source_streaming_with_gt_cap(enc, at, vs, 0u, &serr) || serr.find("param_buf_bytes too small") == std::string::npos) {
                write_err(err_buf, err_len, "streaming accepted undersized param_buf_bytes: " + serr); return -56;
            }

            // 3. encode_verify_postcand_nax unchunked fallback: raw_sc_bytes > scores_u16_cap_bytes & undersized param_buf_bytes
            omlx::v41::p5::P5VerifyPostCandArgs pa{};
            std::memset(&pa, 0, sizeof(pa));
            pa.B = 1u; pa.total_q = 64u; pa.R_uniform = 64u; pa.R_max = 64u;
            pa.n_blks = 2048u; pa.P_max = 2097152u; // > 1048576 -> forces unchunked fallback even with use_qmask_clustered=true
            pa.shared_blocks = false; pa.paged = false;
            pa.use_qmask_clustered = true; pa.union_scratch_addr = 1; pa.union_scratch_bytes = (64ULL << 20);
            pa.q_gpu_addr = 1; pa.w_gpu_addr = 1; pa.block_idx_addr = 1; pa.vis_per_q_addr = 1;
            pa.scores_u16_addr = 1; pa.out_idx_addr = 1; pa.keys_gpu_addr = 1;
            pa.scores_u16_cap_bytes = 1024ULL; // << 64 * 2048 * 16 = 2 MiB
            pa.param_buf_gpu_addr = 1; pa.param_buf_cpu_ptr = dummy_prm; pa.param_buf_bytes = sizeof(dummy_prm);
            serr.clear();
            if (p5_disp.encode_verify_postcand_nax(enc, at, pa, &serr) || serr.find("raw_sc_bytes exceeds scores_u16_cap_bytes") == std::string::npos) {
                write_err(err_buf, err_len, "postcand fallback accepted raw_sc_bytes > cap: " + serr); return -57;
            }
            pa.scores_u16_cap_bytes = (128ULL << 20);
            pa.param_buf_bytes = 128ULL; // < 256 B
            serr.clear();
            if (p5_disp.encode_verify_postcand_nax(enc, at, pa, &serr) || serr.find("param_buf_bytes too small") == std::string::npos) {
                write_err(err_buf, err_len, "postcand fallback accepted undersized param_buf_bytes: " + serr); return -58;
            }
            [enc endEncoding]; [cb endCommandBuffer];

            // 4. C ABI v41_p5_gpu_verify_np2_postcand rejects use_qmask=1 with P_max > 1048576 & raw_sc_bytes > 128 MiB
            uint16_t d_q = 0u; uint8_t d_k = 0u; float d_w = 0.0f; int32_t d_blk = 0; int32_t d_vis = 0;
            char c_err[512] = {};
            const int32_t rc_pc = v41_p5_gpu_verify_np2_postcand(
                nullptr, &d_q, &d_k, &d_w, &d_blk, &d_vis,
                8, 520, 1048577, 2048, 1, 0, 1,
                nullptr, nullptr, nullptr, c_err, sizeof(c_err));
            if (rc_pc == 0 || std::string(c_err).find("P_max > 1048576") == std::string::npos) {
                write_err(err_buf, err_len, std::string("np2_postcand accepted P_max>1M use_qmask=1 raw_sc>128MiB: ") + c_err); return -59;
            }

            // 5. v41_p5_export_agx3_archives exports all 23 archives incl. p5_write_ovf_indirect_args (tg_mult_width=false)
            char tmp_tpl[] = "/tmp/np2_agx3_XXXXXX";
            char* tmp_dir = ::mkdtemp(tmp_tpl);
            if (!tmp_dir) { write_err(err_buf, err_len, "mkdtemp failed for agx3 archive test"); return -60; }
            const std::string p5_metal = native_root + "/shaders/p5_indexer_w0p1v2.metal";
            std::memset(c_err, 0, sizeof(c_err));
            const int32_t n_exp = v41_p5_export_agx3_archives(p5_metal.c_str(), tmp_dir, c_err, sizeof(c_err));
            NSString* ovf_bin = [NSString stringWithFormat:@"%s/p5_write_ovf_indirect_args.bin", tmp_dir];
            const BOOL ovf_exists = [[NSFileManager defaultManager] fileExistsAtPath:ovf_bin];
            NSString* tmp_ns = [NSString stringWithUTF8String:tmp_dir];
            [[NSFileManager defaultManager] removeItemAtPath:tmp_ns error:nil];
            if (n_exp != 23 || !ovf_exists) {
                write_err(err_buf, err_len, "v41_p5_export_agx3_archives failed (n_exp=" + std::to_string(n_exp) +
                          ", ovf_exists=" + std::to_string(ovf_exists ? 1 : 0) + "): " + std::string(c_err));
                return -61;
            }
            ++passed;
        }

        *out_subtests_passed = passed;
        p2_disp.shutdown();
        sp_mgr.shutdown();
        rt.close();
        return 0;
    }
}

} // extern "C"
"""


@pytest.fixture(scope="module")
def wt1a_lib():
    """Compile the WT-1A live GPU test harness linking worktree's real C++/ObjC++ dispatchers."""
    with tempfile.TemporaryDirectory(prefix="wt1a_harness_") as td:
        td_path = pathlib.Path(td)
        src_mm = td_path / "wt1a_harness.mm"
        dylib = td_path / "libwt1a_harness.dylib"
        src_mm.write_text(HARNESS_MM)

        sources = [
            str(src_mm),
            str(NATIVE_ROOT / "runtime" / "metal41_runtime.mm"),
            str(NATIVE_ROOT / "runtime" / "residency_arena.mm"),
            str(NATIVE_ROOT / "runtime" / "mmap_arena_loader.mm"),
            str(NATIVE_ROOT / "statepool" / "state_pool.mm"),
            str(NATIVE_ROOT / "statepool" / "decode_attn_dispatch.mm"),
            str(NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm"),
            str(NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm"),
        ]
        cmd = [
            "clang++",
            "-std=c++20",
            "-O2",
            "-dynamiclib",
            "-fobjc-arc",
            "-fobjc-arc-exceptions",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-isysroot",
            SDK_PATH,
            f"-I{NATIVE_ROOT / 'include'}",
            f"-I{NATIVE_ROOT / 'runtime'}",
            f"-I{NATIVE_ROOT / 'statepool'}",
            f"-I{NATIVE_ROOT / 'indexer'}",
            f"-I{NATIVE_ROOT / 'csa2'}",
            *sources,
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-framework",
            "Accelerate",
            "-o",
            str(dylib),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"Harness build failed:\n{proc.stderr}\n{proc.stdout}"
        lib = ctypes.CDLL(str(dylib))
        yield lib


def _f32_ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ua = a.astype(np.float32).view(np.int32).astype(np.int64)
    ub = b.astype(np.float32).view(np.int32).astype(np.int64)
    ua = np.where(ua < 0, 0x80000000 - ua, ua)
    ub = np.where(ub < 0, 0x80000000 - ub, ub)
    return np.abs(ua - ub)


def _yarn_inv_freq_fp64(use_10k: bool) -> np.ndarray:
    dim = 64.0
    if use_10k:
        return np.array([1.0 / (10000.0 ** ((2 * i) / dim)) for i in range(32)], dtype=np.float64)
    theta = 160000.0
    orig = 65536.0
    factor = 16.0
    low = max(math.floor((dim * math.log(orig / (32.0 * 2.0 * math.pi))) / (2.0 * math.log(theta))), 0.0)
    high = min(math.ceil((dim * math.log(orig / (1.0 * 2.0 * math.pi))) / (2.0 * math.log(theta))), dim - 1.0)
    span = 0.001 if high == low else (high - low)
    out = np.empty(32, dtype=np.float64)
    for i in range(32):
        fe = 1.0 / (theta ** ((2 * i) / dim))
        fi = 1.0 / (factor * (theta ** ((2 * i) / dim)))
        ramp = min(max((i - low) / span, 0.0), 1.0)
        mask = 1.0 - ramp
        out[i] = fi * (1.0 - mask) + fe * mask
    return out


def _pack_e4m3_fp8_code(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    # Safe non-NaN E4M3FN codes (abs bits in 0..126 -> avoids 0x7F/0xFF NaN)
    mag = rng.integers(0, 120, size=shape, dtype=np.uint8)
    sgn = rng.integers(0, 2, size=shape, dtype=np.uint8) << 7
    return (sgn | mag).astype(np.uint8)


def _make_random_win_rows(rng: np.random.Generator, n_rows: int) -> np.ndarray:
    out = np.zeros((n_rows, 528), dtype=np.uint8)
    out[:, :512] = _pack_e4m3_fp8_code(rng, (n_rows, 512))
    out[:, 512:] = rng.integers(120, 130, size=(n_rows, 16), dtype=np.uint8)
    return out


def _make_random_comp_rows(rng: np.random.Generator, n_rows: int) -> np.ndarray:
    out = np.zeros((n_rows, 288), dtype=np.uint8)
    out[:, :256] = rng.integers(0, 256, size=(n_rows, 256), dtype=np.uint8)
    out[:, 256:] = rng.integers(16, 64, size=(n_rows, 32), dtype=np.uint8) # positive small FP8 scales
    return out


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)


def _bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def _cpu_ref_p5_scores_u16(q_bf16: np.ndarray, keys_u8: np.ndarray, w_f32: np.ndarray) -> np.ndarray:
    """Exact CPU reference matching p5_indexer_w0p1v2.metal bf16_ordered_exact & FP4x4*E8M0 dequant."""
    fp4_tbl = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    P = keys_u8.shape[0]
    nib_lo = keys_u8[:, :64] & 0x0F
    nib_hi = (keys_u8[:, :64] >> 4) & 0x0F
    codes = np.empty((P, 128), dtype=np.uint8)
    codes[:, 0::2] = nib_lo
    codes[:, 1::2] = nib_hi
    scales_u8 = keys_u8[:, 64:68]
    scales_f32 = np.where(scales_u8 == 0, np.float32(0.0), (scales_u8.astype(np.uint32) << 23).view(np.float32))
    k_f32 = fp4_tbl[codes] * np.repeat(scales_f32, 32, axis=1)
    k_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(k_f32))
    q_f32 = _bf16_u16_to_f32(q_bf16)  # [R, 32, 128]
    # [R, 32, P]
    dots = np.einsum("rhd,pd->rhp", q_f32, k_bf, optimize=True).astype(np.float32)
    dots_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(dots))
    rel = np.where(dots_bf < 0.0, np.float32(0.0), dots_bf)
    weighted = _bf16_u16_to_f32(_f32_to_bf16_u16(rel * w_f32[:, :, None]))
    acc = np.sum(weighted, axis=1, dtype=np.float32)
    bits = _f32_to_bf16_u16(acc)
    # bf16_ordered_exact
    mag = bits & 0x7FFF
    out = np.where(
        mag > 0x7F80,
        np.uint16(0x007F),
        np.where(
            mag == 0,
            np.uint16(0x8000),
            np.where((bits & 0x8000) != 0, (~bits).astype(np.uint16), (bits ^ 0x8000).astype(np.uint16)),
        ),
    )
    return out


# ============================================================================
# TEST (a): Inline YaRN RoPE max_f32_ulp <= 3 across pos = 0..4,000,000 (10k & 160k)
# ============================================================================
def test_a_inline_yarn_rope_ulp_0_to_4m(wt1a_lib):
    positions = np.array(
        [
            0, 1, 2, 3, 7, 15, 31, 63, 64, 127, 128, 255, 512, 1024, 4095, 4096,
            8192, 16384, 32768, 65535, 65536, 131072, 262144, 524288, 1000000,
            1048576, 1500000, 2000000, 2621440, 3141592, 3999999, 4000000,
        ],
        dtype=np.uint32,
    )
    n_pos = len(positions)
    err = ctypes.create_string_buffer(2048)

    for use_10k, label in ((1, "10k"), (0, "160k_yarn")):
        cos_gpu = np.zeros((n_pos, 32), dtype=np.float32)
        sin_gpu = np.zeros((n_pos, 32), dtype=np.float32)
        rc = wt1a_lib.wt1a_eval_inline_rope_gpu(
            str(NATIVE_ROOT).encode(),
            positions.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_uint32(n_pos),
            ctypes.c_uint32(use_10k),
            cos_gpu.ctypes.data_as(ctypes.c_void_p),
            sin_gpu.ctypes.data_as(ctypes.c_void_p),
            err,
            ctypes.c_size_t(len(err)),
        )
        assert rc == 0, f"wt1a_eval_inline_rope_gpu({label}) failed rc={rc}: {err.value.decode()}"
        assert np.all(np.isfinite(cos_gpu)) and np.all(np.isfinite(sin_gpu))

        # Exact FP64 trig on the FP32 angle (matching RT2-D1 probe_rt2_inline_rope_edge_and_compile.mm:292!)
        inv_f32 = _yarn_inv_freq_fp64(bool(use_10k)).astype(np.float32)
        ang = (positions.astype(np.float32)[:, None] * inv_f32[None, :]).astype(np.float64)
        cos_ref = np.cos(ang).astype(np.float32)
        sin_ref = np.sin(ang).astype(np.float32)

        max_cos_ulp = int(_f32_ulp_diff(cos_gpu, cos_ref).max())
        max_sin_ulp = int(_f32_ulp_diff(sin_gpu, sin_ref).max())
        max_abs = float(max(np.abs(cos_gpu - cos_ref).max(), np.abs(sin_gpu - sin_ref).max()))
        print(f"  [RoPE {label}] n_pos={n_pos} (0..4,000,000) max_cos_ulp={max_cos_ulp} max_sin_ulp={max_sin_ulp} max_abs={max_abs:.3e}")
        assert max_cos_ulp <= 3, f"{label} cos max_f32_ulp={max_cos_ulp} > 3"
        assert max_sin_ulp <= 3, f"{label} sin max_f32_ulp={max_sin_ulp} > 3"


# ============================================================================
# TEST (b): 0 / 196,608 bit diffs for Fused Deduped-Unpack + Batched Tree
#           V3_SHORT+Epi vs literal prod P6+Epi (linear, B<=2 direct, B=4 deduped,
#           SWA win_prior=125 boundary, arbitrary R=16 tree, P6 Inline YaRN RoPE!)
# ============================================================================
@pytest.mark.parametrize(
    "case_name,B,R,prior_rows,start_pos,num_pooled,ratio,is_tree,skip_b2,p6_inline",
    [
        ("B1_R6_direct_skip_union_196608", 1, 6, 128, 2048, 1024, 2, 0, 1, 1),
        ("B4_R6_dedup_union_786432",       4, 6, 128, 2048, 1024, 2, 0, 0, 1),
        ("B1_R6_swa_boundary_prior125",    1, 6, 125,  125,  512, 2, 0, 0, 0),
        ("B2_R16_arbitrary_tree_mask",     2, 16, 125, 1024, 1024, 2, 1, 0, 1),
        ("B1_R6_L0_swa128_10k_rope",       1, 6, 128,  512,    0, 0, 0, 1, 1),
    ],
)
def test_b_verify_attn_zero_bit_diffs_vs_p6_epi(
    wt1a_lib, case_name, B, R, prior_rows, start_pos, num_pooled, ratio, is_tree, skip_b2, p6_inline
):
    rng = np.random.default_rng(20261222 + B * 97 + R * 13 + prior_rows + is_tree * 7 + ratio)
    total_q = B * R
    q_bf16 = _f32_to_bf16_u16(rng.normal(0.0, 0.35, size=(total_q, 64, 512)).astype(np.float32))
    win_prior = _make_random_win_rows(rng, B * prior_rows)
    win_new = _make_random_win_rows(rng, total_q)
    pool_pack = _make_random_comp_rows(rng, max(1, B * max(1, num_pooled)))
    sinks = rng.normal(-2.0, 1.0, size=(64,)).astype(np.float32)

    # Generate realistic high-overlap sorted top-512 indices (with leading -1 sentinels on some queries)
    topk_raw = np.full((total_q, 512), -1, dtype=np.int32)
    if ratio > 0 and num_pooled > 0:
        for b in range(B):
            base_set = np.sort(rng.choice(num_pooled, size=min(480, num_pooled), replace=False)).astype(np.int32)
            for qi in range(R):
                qr = b * R + qi
                extra = rng.choice(num_pooled, size=min(32, num_pooled), replace=False).astype(np.int32)
                merged = np.unique(np.concatenate([base_set, extra]))[:512]
                if qi == 0 and len(merged) > 10:
                    # Inject 10 leading -1 sentinels to test binary-search leading -1 strip!
                    merged = merged[:502]
                    topk_raw[qr, 512 - len(merged):] = merged
                else:
                    topk_raw[qr, 512 - len(merged):] = merged

    tree_mask = np.zeros((total_q,), dtype=np.uint64)
    tree_depth = np.zeros((total_q,), dtype=np.uint16)
    if is_tree:
        # Realistic branching 16-node draft tree:
        #   0 -> 1 -> 2 -> 3 -> 4
        #   0 -> 1 -> 5 -> 6 -> 7
        #   0 -> 8 -> 9 -> 10 -> 11
        #   0 -> 8 -> 12 -> 13 -> 14 -> 15
        parents = [-1, 0, 1, 2, 3, 1, 5, 6, 0, 8, 9, 10, 8, 12, 13, 14]
        assert len(parents) >= R
        for b in range(B):
            for qi in range(R):
                m = 0
                cur = qi
                depth = -1
                while cur >= 0:
                    m |= 1 << cur
                    depth += 1
                    cur = parents[cur]
                tree_mask[b * R + qi] = np.uint64(m)
                tree_depth[b * R + qi] = np.uint16(depth)
    else:
        for b in range(B):
            for qi in range(R):
                tree_mask[b * R + qi] = np.uint64((1 << (qi + 1)) - 1)
                tree_depth[b * R + qi] = np.uint16(qi)

    out_verify = np.zeros((total_q, 64, 512), dtype=np.uint16)
    out_p6 = np.zeros((total_q, 64, 512), dtype=np.uint16)
    union_cnts = np.zeros((B,), dtype=np.uint32)
    err = ctypes.create_string_buffer(2048)

    rc = wt1a_lib.wt1a_verify_attn_vs_p6_gpu(
        str(NATIVE_ROOT).encode(),
        ctypes.c_uint32(B),
        ctypes.c_uint32(R),
        ctypes.c_uint32(prior_rows),
        ctypes.c_uint32(start_pos),
        ctypes.c_uint32(num_pooled),
        ctypes.c_uint32(ratio),
        ctypes.c_uint32(is_tree),
        ctypes.c_uint32(skip_b2),
        ctypes.c_uint32(p6_inline),
        q_bf16.ctypes.data_as(ctypes.c_void_p),
        win_prior.ctypes.data_as(ctypes.c_void_p),
        win_new.ctypes.data_as(ctypes.c_void_p),
        pool_pack.ctypes.data_as(ctypes.c_void_p),
        topk_raw.ctypes.data_as(ctypes.c_void_p),
        sinks.ctypes.data_as(ctypes.c_void_p),
        tree_mask.ctypes.data_as(ctypes.c_void_p),
        tree_depth.ctypes.data_as(ctypes.c_void_p),
        out_verify.ctypes.data_as(ctypes.c_void_p),
        out_p6.ctypes.data_as(ctypes.c_void_p),
        union_cnts.ctypes.data_as(ctypes.c_void_p),
        err,
        ctypes.c_size_t(len(err)),
    )
    assert rc == 0, f"{case_name} failed rc={rc}: {err.value.decode()}"
    bit_diffs = int(np.count_nonzero(out_verify != out_p6))
    max_abs = float(np.abs(_bf16_u16_to_f32(out_verify) - _bf16_u16_to_f32(out_p6)).max())
    print(f"  [{case_name}] bit_diffs={bit_diffs} / {out_verify.size} max_abs={max_abs:.6e} union_cnts={union_cnts.tolist()}")
    assert bit_diffs == 0, f"{case_name}: {bit_diffs} / {out_verify.size} bit diffs (max_abs={max_abs:.6e})"
    assert max_abs == 0.0


# ============================================================================
# TEST (c): p5_verify_indexer_bq16 (vllm#54521 ties + idx_page_slab_ptrs_hi[4])
#           & p5_verify_postcand_nax exact parity
# ============================================================================
@pytest.mark.parametrize(
    "case_name,B,R,P,layer_idx,kv_src_idx,use_hi_slab5,tie_stress",
    [
        ("L2_bq16_hi_slab5_ties", 2, 8, 1024,  2, 0, 1, True),
        ("L20_bq16_blocks_slab0", 2, 6, 1536, 20, 3, 0, False),
    ],
)
def test_c_p5_verify_indexer_bq16_exact_parity(
    wt1a_lib, case_name, B, R, P, layer_idx, kv_src_idx, use_hi_slab5, tie_stress
):
    rng = np.random.default_rng(7777 + layer_idx * 100 + use_hi_slab5)
    total_q = B * R
    q_bf16 = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(total_q, 32, 128)).astype(np.float32))
    w_f32 = rng.uniform(0.1, 1.5, size=(total_q, 32)).astype(np.float32)
    keys_u8 = np.zeros((B, P, 68), dtype=np.uint8)
    keys_u8[:, :, :64] = rng.integers(0, 256, size=(B, P, 64), dtype=np.uint8)
    keys_u8[:, :, 64:68] = rng.integers(123, 129, size=(B, P, 4), dtype=np.uint8)
    if tie_stress:
        # Force massive exact score ties across 600 keys to verify vllm#54521 smallest-index-wins!
        keys_u8[:, 100:700, :] = keys_u8[:, 100:101, :]

    vis_per_q = np.array([P - (r % 5) for b in range(B) for r in range(R)], dtype=np.int32)
    out_idx = np.full((total_q, 512), -999, dtype=np.int32)
    out_blocks = np.full((total_q, 2048), -999, dtype=np.int32)
    err = ctypes.create_string_buffer(2048)

    rc = wt1a_lib.wt1a_verify_p5_bq16_gpu(
        str(NATIVE_ROOT).encode(),
        ctypes.c_uint32(B),
        ctypes.c_uint32(R),
        ctypes.c_uint32(P),
        ctypes.c_uint32(layer_idx),
        ctypes.c_uint32(kv_src_idx),
        ctypes.c_uint32(use_hi_slab5),
        q_bf16.ctypes.data_as(ctypes.c_void_p),
        keys_u8.ctypes.data_as(ctypes.c_void_p),
        w_f32.ctypes.data_as(ctypes.c_void_p),
        vis_per_q.ctypes.data_as(ctypes.c_void_p),
        out_idx.ctypes.data_as(ctypes.c_void_p),
        out_blocks.ctypes.data_as(ctypes.c_void_p),
        err,
        ctypes.c_size_t(len(err)),
    )
    assert rc == 0, f"{case_name} failed rc={rc}: {err.value.decode()}"

    for b in range(B):
        sc_ref = _cpu_ref_p5_scores_u16(q_bf16[b * R : (b + 1) * R], keys_u8[b], w_f32[b * R : (b + 1) * R])
        for qi in range(R):
            qr = b * R + qi
            vis = int(vis_per_q[qr])
            # Exact deterministic top-512: (-score, idx) ascending -> chronological ascending!
            order = np.lexsort((np.arange(vis, dtype=np.int32), -sc_ref[qi, :vis].astype(np.int64)))
            k_eff = min(512, vis)
            ref_top = np.sort(order[:k_eff].astype(np.int32))
            ref_row = np.full(512, -1, dtype=np.int32)
            ref_row[512 - k_eff :] = ref_top
            assert np.array_equal(out_idx[qr], ref_row), (
                f"{case_name} qr={qr} top-512 mismatch!\n  gpu[:10]={out_idx[qr, :10]}\n  ref[:10]={ref_row[:10]}"
            )
            if layer_idx == 20:
                n_blks = (vis + 7) >> 3
                bmax = np.empty(n_blks, dtype=np.uint16)
                for bk in range(n_blks):
                    bmax[bk] = sc_ref[qi, bk * 8 : min(vis, (bk + 1) * 8)].max()
                bmax[n_blks - 1] = np.uint16(0xFF80)  # force_latest!
                b_ord = np.lexsort((np.arange(n_blks, dtype=np.int32), -bmax.astype(np.int64)))
                kb_eff = min(2048, n_blks)
                ref_b = np.full(2048, -1, dtype=np.int32)
                ref_b[2048 - kb_eff :] = np.sort(b_ord[:kb_eff].astype(np.int32))
                assert np.array_equal(out_blocks[qr], ref_b), f"{case_name} qr={qr} L20 block top-K mismatch!"


@pytest.mark.parametrize("shared_blocks", [1, 0])
def test_c_p5_verify_postcand_nax_exact_parity(wt1a_lib, shared_blocks):
    rng = np.random.default_rng(9991 + shared_blocks)
    B, R, P, n_blks = 2, 6, 1024, 96
    total_q = B * R
    q_bf16 = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(total_q, 32, 128)).astype(np.float32))
    w_f32 = rng.uniform(0.1, 1.5, size=(total_q, 32)).astype(np.float32)
    keys_u8 = np.zeros((B, P, 68), dtype=np.uint8)
    keys_u8[:, :, :64] = rng.integers(0, 256, size=(B, P, 64), dtype=np.uint8)
    keys_u8[:, :, 64:68] = rng.integers(123, 129, size=(B, P, 4), dtype=np.uint8)
    vis_per_q = np.full((total_q,), P, dtype=np.int32)
    if shared_blocks:
        block_idx = np.stack([np.sort(rng.choice(P // 8, size=n_blks, replace=False)) for _ in range(B)]).astype(np.int32)
    else:
        block_idx = np.stack([np.sort(rng.choice(P // 8, size=n_blks, replace=False)) for _ in range(total_q)]).astype(np.int32)
    out_idx = np.full((total_q, 512), -999, dtype=np.int32)
    err = ctypes.create_string_buffer(2048)

    rc = wt1a_lib.wt1a_verify_p5_postcand_gpu(
        str(NATIVE_ROOT).encode(),
        ctypes.c_uint32(B),
        ctypes.c_uint32(R),
        ctypes.c_uint32(P),
        ctypes.c_uint32(n_blks),
        ctypes.c_uint32(shared_blocks),
        q_bf16.ctypes.data_as(ctypes.c_void_p),
        keys_u8.ctypes.data_as(ctypes.c_void_p),
        w_f32.ctypes.data_as(ctypes.c_void_p),
        block_idx.ctypes.data_as(ctypes.c_void_p),
        vis_per_q.ctypes.data_as(ctypes.c_void_p),
        out_idx.ctypes.data_as(ctypes.c_void_p),
        err,
        ctypes.c_size_t(len(err)),
    )
    assert rc == 0, f"postcand(shared={shared_blocks}) failed rc={rc}: {err.value.decode()}"

    for b in range(B):
        sc_all = _cpu_ref_p5_scores_u16(q_bf16[b * R : (b + 1) * R], keys_u8[b], w_f32[b * R : (b + 1) * R])
        for qi in range(R):
            qr = b * R + qi
            b_row = block_idx[b] if shared_blocks else block_idx[qr]
            cand_keys = (b_row[:, None] * 8 + np.arange(8)[None, :]).reshape(-1)
            cand_sc = sc_all[qi, cand_keys]
            order = np.lexsort((np.arange(len(cand_keys), dtype=np.int32), -cand_sc.astype(np.int64)))
            ref_top = np.sort(cand_keys[order[:512]].astype(np.int32))
            assert np.array_equal(out_idx[qr], ref_top), f"postcand(shared={shared_blocks}) qr={qr} mismatch!"


# ============================================================================
# TEST (d): Transactional v41_p2_commit_verify_accepted
# ============================================================================
def test_d_transactional_commit_verify_accepted(wt1a_lib):
    checks = ctypes.c_uint32(0)
    err = ctypes.create_string_buffer(2048)
    rc = wt1a_lib.wt1a_verify_transactional_commit_gpu(
        str(NATIVE_ROOT).encode(),
        ctypes.byref(checks),
        err,
        ctypes.c_size_t(len(err)),
    )
    assert rc == 0, f"transactional commit failed rc={rc}: {err.value.decode()}"
    assert checks.value == 5, f"expected 5/5 commit checks, got {checks.value}"


# ============================================================================
# TEST (e): Metal41Runtime Hygiene + 0 B AGX3 Spill across ALL p1/p2/p5/p6 + Guardrails
# ============================================================================
def test_e_runtime_hygiene_and_agx3_zero_spill(wt1a_lib):
    metal_path = ctypes.create_string_buffer(1024)
    sha256_hex = ctypes.create_string_buffer(128)
    hashed_cnt = ctypes.c_uint32(0)
    err = ctypes.create_string_buffer(2048)
    rc = wt1a_lib.wt1a_verify_runtime_hygiene(
        str(NATIVE_ROOT).encode(),
        metal_path,
        ctypes.c_size_t(len(metal_path)),
        sha256_hex,
        ctypes.c_size_t(len(sha256_hex)),
        ctypes.byref(hashed_cnt),
        err,
        ctypes.c_size_t(len(err)),
    )
    assert rc == 0, f"runtime hygiene failed rc={rc}: {err.value.decode()}"
    mp_str = metal_path.value.decode()
    sha_str = sha256_hex.value.decode()
    print(f"  [Runtime] metal={mp_str} bundle_sha256={sha_str[:16]}... shaders_hashed={hashed_cnt.value}")
    assert mp_str and os.access(mp_str, os.X_OK), f"Resolved metal compiler not executable: {mp_str}"
    assert len(sha_str) == 64 and hashed_cnt.value in (8, 9)

    # Verify 0 B AGX3 stack spill & tgmem <= 16384 B across ALL kernels in p1, p2, p5, p6!
    sys.path.insert(0, str(REPO_ROOT / "formal" / "silicon"))
    import check_applegpu_nt as nt

    tc = nt.find_metal_toolchain_bin()
    with tempfile.TemporaryDirectory(prefix="wt1a_agx3_") as td:
        tdp = pathlib.Path(td)
        ba = nt.build_ba_helper(tdp)
        for sh_name in (
            "p1_barriers_common.metal",
            "p2_decode_attn_bk64.metal",
            "p5_indexer_w0p1v2.metal",
            "p6_csa2_w0p2v3.metal",
        ):
            rows = nt.compile_and_analyze_shader(tc, ba, SHADERS_DIR / sh_name, tdp)
            assert len(rows) > 0, f"No kernels lowered from {sh_name}"
            spills = [r for r in rows if r.stack_bytes > 0]
            tg_over = [r for r in rows if r.tgmem_bytes > 16384]
            print(f"  [AGX3] {sh_name}: {len(rows)} kernels, {len(spills)} spilling, {len(tg_over)} tgmem>16KiB")
            assert not spills, f"AGX3 stack spill in {sh_name}: {spills}"
            assert not tg_over, f"AGX3 tgmem > 16 KiB in {sh_name}: {tg_over}"

    # Verify DEV-01 relaxations are gone and pruned dead ends are absent!
    mtp_test_src = (REPO_ROOT / "tests" / "test_v3_native_mtp_option_a.py").read_text()
    assert "0.85 if full_40l" not in mtp_test_src
    assert "10 if full_40l" not in mtp_test_src
    assert "n_eq >= b_steps - 1" not in mtp_test_src
    p2_src = (SHADERS_DIR / "p2_decode_attn_bk64.metal").read_text()
    assert "v41_p2_verify_attn_bk64_nax" not in p2_src


# ============================================================================
# TEST (f): Sharded Diff Audit Regression Tests (CRITICAL #2, HIGH #3/#4, MEDIUM #12/#13/#14)
# ============================================================================
def test_f_audit_regressions_stage_isolation_union_dedup_overflow_r10(wt1a_lib):
    passed = ctypes.c_uint32(0)
    err = ctypes.create_string_buffer(2048)
    rc = wt1a_lib.wt1a_verify_audit_regressions_gpu(
        str(NATIVE_ROOT).encode(),
        ctypes.byref(passed),
        err,
        ctypes.c_size_t(len(err)),
    )
    assert rc == 0, f"audit regressions failed rc={rc}: {err.value.decode()}"
    assert passed.value == 5, f"expected 5/5 audit regression subtests, got {passed.value}"
