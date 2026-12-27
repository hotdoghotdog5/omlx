# SPDX-License-Identifier: MIT
"""GPU-only silicon verification tests for Campaign UP-5 Pillar UP5-P2.

MUST run strictly through the M5 Ultra FIFO queue (DEV-01 3-way hardware mutex).
Top-level `pytestmark = pytest.mark.gpu` stays directly in `tree.body` per Gate 4!
ZERO skip markers!
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADERS_DIR = NATIVE_ROOT / "shaders"


def _compile_shader_to_metallib(shader_name: str, out_dir: pathlib.Path, stem: str) -> pathlib.Path:
    air = out_dir / f"{stem}.air"
    mlib = out_dir / f"{stem}.metallib"
    c_cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-std=metal4.1",
        "-fmetal-math-mode=safe",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-c",
        str(SHADERS_DIR / shader_name),
        "-o",
        str(air),
    ]
    c_res = subprocess.run(c_cmd, capture_output=True, text=True, check=False)
    assert c_res.returncode == 0, f"{shader_name} Metal 4.1 compile failed:\n{c_res.stderr}"
    l_cmd = ["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(mlib)]
    l_res = subprocess.run(l_cmd, capture_output=True, text=True, check=False)
    assert l_res.returncode == 0, f"{stem}.metallib link failed:\n{l_res.stderr}"
    return mlib


def _run_objc_metal_runner(src: str, out_dir: pathlib.Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    mm_path = out_dir / "runner.mm"
    bin_path = out_dir / "runner"
    mm_path.write_text(src, encoding="utf-8")
    b_cmd = [
        "clang++",
        "-std=c++20",
        "-O2",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{NATIVE_ROOT / 'include'}",
        f"-I{NATIVE_ROOT / 'statepool'}",
        str(mm_path),
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-o",
        str(bin_path),
    ]
    b_res = subprocess.run(b_cmd, capture_output=True, text=True, check=False)
    assert b_res.returncode == 0, f"Metal GPU runner compile failed:\n{b_res.stderr}"
    return subprocess.run([str(bin_path), *args], capture_output=True, text=True, check=False)


_P2_RAGGED_RUNNER_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "v41_up5_dfly2_abi.h"
#include "decode_attn_dispatch.h"

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No MTLDevice\n"); return 3; }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) { fprintf(stderr, "Library load failed: %s\n", err.localizedDescription.UTF8String); return 4; }
        id<MTLComputePipelineState> psoPlan = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"up5_p2_verify_ragged_plan"] error:&err];
        id<MTLComputePipelineState> psoRemap = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rt2_remap_topk_to_union"] error:&err];
        if (!psoPlan || !psoRemap) { fprintf(stderr, "PSO build failed\n"); return 5; }
        if (psoPlan.staticThreadgroupMemoryLength > 16384 || psoRemap.staticThreadgroupMemoryLength > 16384) return 6;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        constexpr uint32_t B = 4u, pool_cap = 16384u;
        id<MTLBuffer> bCnt = [dev newBufferWithLength:B * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOff = [dev newBufferWithLength:(B + 1) * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOvf = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOvfFlag = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIndPool = [dev newBufferWithLength:12 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIndFb = [dev newBufferWithLength:12 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIndMb = [dev newBufferWithLength:8 * 12 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMbRng = [dev newBufferWithLength:8 * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bScrK = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bScrM = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bUIdx = [dev newBufferWithLength:pool_cap * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bUMsk = [dev newBufferWithLength:pool_cap * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTopkIn = [dev newBufferWithLength:B * 512 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTopkOut = [dev newBufferWithLength:B * 512 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPlanArgs = [dev newBufferWithLength:sizeof(Up5VerifyRaggedPlanArgs) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bUnpackArgs = [dev newBufferWithLength:sizeof(V41VerifyFusedUnpackArgs) options:MTLResourceStorageModeShared];

        auto run_case = [&](uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t& out_flag, uint32_t& out_ovf, uint32_t* out_offs, uint32_t* out_ind, uint32_t& out_tk0) {
            uint32_t* cnt = (uint32_t*)bCnt.contents;
            cnt[0] = c0; cnt[1] = c1; cnt[2] = c2; cnt[3] = c3;
            std::memset(bOvf.contents, 0, 4);
            std::memset(bOvfFlag.contents, 0, 4);
            std::memset(bTopkOut.contents, 0x55, B * 512 * 4);
            int32_t* ti = (int32_t*)bTopkIn.contents;
            for (uint32_t i = 0; i < B * 512; ++i) ti[i] = -1;
            ti[0] = 42;
            int32_t* ui = (int32_t*)bUIdx.contents;
            for (uint32_t i = 0; i < pool_cap; ++i) ui[i] = (int32_t)i;

            Up5VerifyRaggedPlanArgs rp{};
            rp.union_cnt_ptr = bCnt.gpuAddress;
            rp.union_offsets_ptr = bOff.gpuAddress;
            rp.union_overflow_ptr = bOvf.gpuAddress;
            rp.union_overflow_flag_ptr = bOvfFlag.gpuAddress;
            rp.indirect_pool_args_ptr = bIndPool.gpuAddress;
            rp.indirect_u4_fb_args_ptr = bIndFb.gpuAddress;
            rp.indirect_mb_args_ptr = bIndMb.gpuAddress;
            rp.mb_ranges_ptr = bMbRng.gpuAddress;
            rp.scratch_k_ptr = bScrK.gpuAddress;
            rp.scratch_m_ptr = bScrM.gpuAddress;
            rp.union_idx_ptr = bUIdx.gpuAddress;
            rp.union_qmask_ptr = bUMsk.gpuAddress;
            rp.B = B; rp.pool_cap_rows = pool_cap; rp.scratch_stride = 1024; rp.max_microbatches = 8;
            std::memcpy(bPlanArgs.contents, &rp, sizeof(rp));

            V41VerifyFusedUnpackArgs fu{};
            fu.union_idx_ptr = bUIdx.gpuAddress;
            fu.union_cnt_ptr = bCnt.gpuAddress;
            fu.topk_in_ptr = bTopkIn.gpuAddress;
            fu.out_topk_ptr = bTopkOut.gpuAddress;
            fu.union_offsets_ptr = bOff.gpuAddress;
            fu.union_overflow_ptr = bOvf.gpuAddress;
            fu.union_overflow_flag_ptr = bOvfFlag.gpuAddress;
            fu.B = B; fu.R_uniform = 1; fu.max_u = pool_cap; fu.ratio = 2;
            fu.num_pooled_uniform = 64; fu.start_pos_uniform = 128; fu.pool_cap_rows = pool_cap;
            std::memcpy(bUnpackArgs.contents, &fu, sizeof(fu));

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoPlan];
            [enc setBuffer:bPlanArgs offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:psoRemap];
            [enc setBuffer:bUnpackArgs offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((B*512+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                fprintf(stderr, "P2 CB failed status=%lu err=%s\n", (unsigned long)cb.status,
                        cb.error ? cb.error.localizedDescription.UTF8String : "nil");
                return 9;
            }
            out_flag = *(uint32_t*)bOvfFlag.contents;
            out_ovf = *(uint32_t*)bOvf.contents;
            std::memcpy(out_offs, bOff.contents, (B + 1) * 4);
            std::memcpy(out_ind, bIndPool.contents, 12);
            out_tk0 = ((uint32_t*)bTopkOut.contents)[0];
            return 0;
        };

        uint32_t fl = 0, ov = 0, offs[5] = {}, ind[3] = {}, tk0 = 0;
        // Case A: Skew fits pool_cap
        if (const int rc = run_case(10000, 1000, 2000, 3000, fl, ov, offs, ind, tk0); rc != 0) return rc;
        if (fl != 0 || ov != 0 || offs[1] != 10000 || offs[4] != 16000 || ind[0] != 4000 || tk0 != 42) {
            fprintf(stderr, "Skew case mismatch fl=%u ov=%u offs=%u,%u ind=%u tk0=%u\n", fl, ov, offs[1], offs[4], ind[0], tk0);
            return 10;
        }
        // Case B: Overflow fails closed (remap writes 0xFFFFFFFFu)
        if (const int rc = run_case(6000, 6000, 6000, 6000, fl, ov, offs, ind, tk0); rc != 0) return rc;
        if (fl != 1 || ov == 0 || ind[0] != 0 || tk0 != 0xFFFFFFFFu) {
            fprintf(stderr, "Overflow case mismatch fl=%u ov=%u ind=%u tk0=0x%x\n", fl, ov, ind[0], tk0);
            return 11;
        }
        printf("P2_RAGGED_GPU_OK\n");
        return 0;
    }
}
"""

_P9_PARITY_RUNNER_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "v41_up5_dfly2_abi.h"

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No MTLDevice\n"); return 3; }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) { fprintf(stderr, "Library load failed\n"); return 4; }
        id<MTLComputePipelineState> psoS1 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p9_up5_wave33e_s1_f32"] error:&err];
        id<MTLComputePipelineState> psoS2 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p9_up5_wave33e_s2"] error:&err];
        id<MTLComputePipelineState> psoFast = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p9_up5_filter_logits_row_fast"] error:&err];
        id<MTLComputePipelineState> psoD1 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p9_up5_option_d1_sz12_topk_s1"] error:&err];
        if (!psoS1 || !psoS2 || !psoFast || !psoD1) { fprintf(stderr, "PSO build failed\n"); return 5; }
        if (psoS1.staticThreadgroupMemoryLength > 16384 || psoS2.staticThreadgroupMemoryLength > 16384 ||
            psoFast.staticThreadgroupMemoryLength > 16384 || psoD1.staticThreadgroupMemoryLength > 16384) {
            fprintf(stderr, "TGMem > 16384 B\n"); return 6;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // 1. Wave 33E S1/S2: row 0 normal, row 1 NaN + -inf, row 2 +inf == +inf ties
        constexpr uint32_t M = 3u, V = 1024u, K = 8u, C = 16u;
        id<MTLBuffer> bLogits = [dev newBufferWithLength:M * V * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPM = [dev newBufferWithLength:M * C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPS = [dev newBufferWithLength:M * C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPSU = [dev newBufferWithLength:M * C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPF = [dev newBufferWithLength:M * C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPV = [dev newBufferWithLength:M * C * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPI = [dev newBufferWithLength:M * C * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutEnt = [dev newBufferWithLength:M * sizeof(Up5TargetEntropyOut) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutV = [dev newBufferWithLength:M * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutI = [dev newBufferWithLength:M * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutLp = [dev newBufferWithLength:M * K * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW33P = [dev newBufferWithLength:sizeof(Up5Wave33EParams) options:MTLResourceStorageModeShared];

        float* lg = (float*)bLogits.contents;
        for (uint32_t i = 0; i < M * V; ++i) lg[i] = -1000.0f;
        // Row 0: two equal finite peaks -> H1 = log(2), lse = 1005 + log(2)
        lg[0 * V + 10] = 1005.0f;
        lg[0 * V + 700] = 1005.0f;
        // Row 1: NaN + -inf + two finite values -> HAS_NAN flag set, H1 = log(2)
        lg[1 * V + 3] = NAN;
        lg[1 * V + 4] = -INFINITY;
        lg[1 * V + 50] = -12.5f;
        lg[1 * V + 900] = -12.5f;
        // Row 2: 3 +inf ties -> HAS_POS_INF flag set, out_lp == -log(3)
        lg[2 * V + 1] = INFINITY;
        lg[2 * V + 500] = INFINITY;
        lg[2 * V + 999] = INFINITY;

        Up5Wave33EParams wp{};
        wp.M = M; wp.V = V; wp.K_out = K; wp.n_chunks = C;
        wp.flags = kUp5Wave33EFlagEmitLogProb; wp.inv_temp = 1.0f;
        std::memcpy(bW33P.contents, &wp, sizeof(wp));

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoS1];
        [enc setBuffer:bLogits offset:0 atIndex:0];
        [enc setBuffer:bDummy offset:0 atIndex:1];
        [enc setBuffer:bDummy offset:0 atIndex:2];
        [enc setBuffer:bPM offset:0 atIndex:3];
        [enc setBuffer:bPS offset:0 atIndex:4];
        [enc setBuffer:bPSU offset:0 atIndex:5];
        [enc setBuffer:bPF offset:0 atIndex:6];
        [enc setBuffer:bPV offset:0 atIndex:7];
        [enc setBuffer:bPI offset:0 atIndex:8];
        [enc setBuffer:bW33P offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(C, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:psoS2];
        [enc setBuffer:bPM offset:0 atIndex:0];
        [enc setBuffer:bPS offset:0 atIndex:1];
        [enc setBuffer:bPSU offset:0 atIndex:2];
        [enc setBuffer:bPF offset:0 atIndex:3];
        [enc setBuffer:bPV offset:0 atIndex:4];
        [enc setBuffer:bPI offset:0 atIndex:5];
        [enc setBuffer:bOutEnt offset:0 atIndex:6];
        [enc setBuffer:bOutV offset:0 atIndex:7];
        [enc setBuffer:bOutI offset:0 atIndex:8];
        [enc setBuffer:bOutLp offset:0 atIndex:9];
        [enc setBuffer:bW33P offset:0 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "W33E CB failed status=%lu err=%s\n", (unsigned long)cb.status,
                    cb.error ? cb.error.localizedDescription.UTF8String : "nil");
            return 9;
        }

        const auto* eo = (const Up5TargetEntropyOut*)bOutEnt.contents;
        const auto* olp = (const float*)bOutLp.contents;
        if (std::fabs(eo[0].target_H1 - std::log(2.0f)) > 1e-4f) { fprintf(stderr, "Row0 H1 err %f\n", eo[0].target_H1); return 10; }
        if ((eo[1].flags & kUp5StatsFlagHasNan) == 0u || std::fabs(eo[1].target_H1 - std::log(2.0f)) > 1e-4f) { fprintf(stderr, "Row1 NaN err\n"); return 11; }
        if ((eo[2].flags & kUp5StatsFlagHasPosInf) == 0u || std::fabs(olp[2 * K + 0] + std::log(3.0f)) > 1e-4f) { fprintf(stderr, "Row2 +inf err %f\n", olp[2*K+0]); return 12; }

        // 2. Fast Filter: (a) massive tie plateau + emit_sparse=0 mask; (b) K_eff==0 top_p fallback + emit_sparse=1
        id<MTLBuffer> bFRow = [dev newBufferWithLength:V * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSeeds = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSlots = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCur = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutTok = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutLse = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOutLogp = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSpIds = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSpVals = [dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSpCnt = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFP = [dev newBufferWithLength:sizeof(Up5FilterLogitsFastParams) options:MTLResourceStorageModeShared];

        // (a) Plateau at 1.0f (>512 entries), true highest logits at end of vocab, emit_sparse=0
        float* fr = (float*)bFRow.contents;
        for (uint32_t i = 0; i < V; ++i) fr[i] = 1.0f;
        fr[950] = 5.0f; fr[910] = 4.0f; fr[999] = 4.0f; fr[1020] = 3.5f;
        Up5FilterLogitsFastParams fp{};
        fp.num_rows = 1; fp.V = V; fp.k_steps = 1; fp.top_k = 4; fp.min_tokens_to_keep = 1;
        fp.max_slots = 1; fp.sample_markov = 0; fp.emit_sparse = 0; fp.inv_temp = 1.0f; fp.top_p = 1.0f; fp.min_p = 0.0f;
        std::memcpy(bFP.contents, &fp, sizeof(fp));
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoFast];
        [enc setBuffer:bFRow offset:0 atIndex:0];
        [enc setBuffer:bSeeds offset:0 atIndex:1];
        [enc setBuffer:bSlots offset:0 atIndex:2];
        [enc setBuffer:bCur offset:0 atIndex:3];
        [enc setBuffer:bOutTok offset:0 atIndex:4];
        [enc setBuffer:bOutLse offset:0 atIndex:5];
        [enc setBuffer:bOutLogp offset:0 atIndex:6];
        [enc setBuffer:bSpIds offset:0 atIndex:7];
        [enc setBuffer:bSpVals offset:0 atIndex:8];
        [enc setBuffer:bSpCnt offset:0 atIndex:9];
        [enc setBuffer:bDummy offset:0 atIndex:10];
        [enc setBuffer:bFP offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "FastFilter(a) CB failed status=%lu err=%s\n", (unsigned long)cb.status,
                    cb.error ? cb.error.localizedDescription.UTF8String : "nil");
            return 9;
        }
        if (fr[950] != 5.0f || fr[910] != 4.0f || fr[999] != 4.0f || fr[1020] != 3.5f || !std::isinf(fr[0]) || fr[0] > 0.0f) {
            fprintf(stderr, "Plateau/mask failed: fr[950]=%f fr[0]=%f\n", fr[950], fr[0]); return 13;
        }

        // (a2) Fast-path emit_sparse=1 with kept > sparse_cap verifies clamp out_sparse_cnt[r] == sparse_cap
        for (uint32_t i = 0; i < V; ++i) fr[i] = -50.0f;
        fr[100] = 10.0f; fr[200] = 9.0f; fr[300] = 8.0f; fr[400] = 7.0f; fr[500] = 6.0f;
        fp.top_k = 5; fp.top_p = 1.0f; fp.emit_sparse = 1; fp.sparse_cap = 3;
        std::memcpy(bFP.contents, &fp, sizeof(fp));
        std::memset(bSpCnt.contents, 0, 16);
        std::memset(bSpIds.contents, 0xFF, 64 * 4);
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoFast];
        [enc setBuffer:bFRow offset:0 atIndex:0];
        [enc setBuffer:bSeeds offset:0 atIndex:1];
        [enc setBuffer:bSlots offset:0 atIndex:2];
        [enc setBuffer:bCur offset:0 atIndex:3];
        [enc setBuffer:bOutTok offset:0 atIndex:4];
        [enc setBuffer:bOutLse offset:0 atIndex:5];
        [enc setBuffer:bOutLogp offset:0 atIndex:6];
        [enc setBuffer:bSpIds offset:0 atIndex:7];
        [enc setBuffer:bSpVals offset:0 atIndex:8];
        [enc setBuffer:bSpCnt offset:0 atIndex:9];
        [enc setBuffer:bDummy offset:0 atIndex:10];
        [enc setBuffer:bFP offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "FastFilter(a2) CB failed status=%lu err=%s\n", (unsigned long)cb.status,
                    cb.error ? cb.error.localizedDescription.UTF8String : "nil");
            return 9;
        }
        const uint32_t sp_cnt_a2 = *(const uint32_t*)bSpCnt.contents;
        const uint32_t* sp_ids_a2 = (const uint32_t*)bSpIds.contents;
        if (sp_cnt_a2 != 3u || sp_ids_a2[0] != 100u || sp_ids_a2[1] != 200u || sp_ids_a2[2] != 300u) {
            fprintf(stderr, "FastFilter(a2) clamp failed cnt=%u ids=%u,%u,%u\n",
                    sp_cnt_a2, sp_ids_a2[0], sp_ids_a2[1], sp_ids_a2[2]);
            return 15;
        }

        // (b) Fallback K_eff==0, top_p=0.80, emit_sparse=1
        for (uint32_t i = 0; i < V; ++i) fr[i] = -50.0f;
        fr[10] = 10.0f; fr[20] = 9.0f; fr[30] = 5.0f;
        fp.top_k = 0; fp.top_p = 0.80f; fp.emit_sparse = 1; fp.sparse_cap = 16;
        std::memcpy(bFP.contents, &fp, sizeof(fp));
        std::memset(bSpCnt.contents, 0, 16);
        std::memset(bSpIds.contents, 0xFF, 64 * 4);
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoFast];
        [enc setBuffer:bFRow offset:0 atIndex:0];
        [enc setBuffer:bSeeds offset:0 atIndex:1];
        [enc setBuffer:bSlots offset:0 atIndex:2];
        [enc setBuffer:bCur offset:0 atIndex:3];
        [enc setBuffer:bOutTok offset:0 atIndex:4];
        [enc setBuffer:bOutLse offset:0 atIndex:5];
        [enc setBuffer:bOutLogp offset:0 atIndex:6];
        [enc setBuffer:bSpIds offset:0 atIndex:7];
        [enc setBuffer:bSpVals offset:0 atIndex:8];
        [enc setBuffer:bSpCnt offset:0 atIndex:9];
        [enc setBuffer:bDummy offset:0 atIndex:10];
        [enc setBuffer:bFP offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "FastFilter(b) CB failed status=%lu err=%s\n", (unsigned long)cb.status,
                    cb.error ? cb.error.localizedDescription.UTF8String : "nil");
            return 9;
        }
        const uint32_t sp_cnt = *(const uint32_t*)bSpCnt.contents;
        const uint32_t* sp_ids = (const uint32_t*)bSpIds.contents;
        if (sp_cnt != 2u || sp_ids[0] != 10u || sp_ids[1] != 20u) {
            fprintf(stderr, "Fallback emit_sparse mismatch cnt=%u ids=%u,%u\n", sp_cnt, sp_ids[0], sp_ids[1]);
            return 14;
        }

        // (b2) Fallback overflow clamp: K_eff==0, top_p=0.99 with 5 equal surviving tokens, sparse_cap=2
        for (uint32_t i = 0; i < V; ++i) fr[i] = -50.0f;
        fr[5] = 10.0f; fr[15] = 10.0f; fr[25] = 10.0f; fr[35] = 10.0f; fr[45] = 10.0f;
        fp.top_k = 0; fp.top_p = 0.99f; fp.emit_sparse = 1; fp.sparse_cap = 2;
        std::memcpy(bFP.contents, &fp, sizeof(fp));
        std::memset(bSpCnt.contents, 0, 16);
        std::memset(bSpIds.contents, 0xFF, 64 * 4);
        cb = [q commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoFast];
        [enc setBuffer:bFRow offset:0 atIndex:0];
        [enc setBuffer:bSeeds offset:0 atIndex:1];
        [enc setBuffer:bSlots offset:0 atIndex:2];
        [enc setBuffer:bCur offset:0 atIndex:3];
        [enc setBuffer:bOutTok offset:0 atIndex:4];
        [enc setBuffer:bOutLse offset:0 atIndex:5];
        [enc setBuffer:bOutLogp offset:0 atIndex:6];
        [enc setBuffer:bSpIds offset:0 atIndex:7];
        [enc setBuffer:bSpVals offset:0 atIndex:8];
        [enc setBuffer:bSpCnt offset:0 atIndex:9];
        [enc setBuffer:bDummy offset:0 atIndex:10];
        [enc setBuffer:bFP offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            fprintf(stderr, "FastFilter(b2) CB failed status=%lu err=%s\n", (unsigned long)cb.status,
                    cb.error ? cb.error.localizedDescription.UTF8String : "nil");
            return 9;
        }
        const uint32_t sp_cnt_b2 = *(const uint32_t*)bSpCnt.contents;
        const uint32_t* sp_ids_b2 = (const uint32_t*)bSpIds.contents;
        if (sp_cnt_b2 != 2u || sp_ids_b2[0] != 5u || sp_ids_b2[1] != 15u) {
            fprintf(stderr, "Fallback overflow clamp mismatch cnt=%u ids=%u,%u\n",
                    sp_cnt_b2, sp_ids_b2[0], sp_ids_b2[1]);
            return 16;
        }
        printf("P9_PARITY_GPU_OK\n");
        return 0;
    }
}
"""


def test_gpu_up5_p2_p_r1_verify_scaling_live_pipelines() -> None:
    """P-R1: Execute live Metal ragged U4 planner & fail-closed overflow remap on GPU."""
    manifest_raw = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "probes" / "up5_p2_silicon_probes.py"), "--mode", "plan", "--probe", "P-R1"],
        text=True,
    )
    p_r1 = json.loads(manifest_raw)["probes"][0]
    assert p_r1["probe_id"] == "P-R1"
    for cfg in p_r1["configs"]:
        assert cfg["M"] == cfg["B"] * cfg["R"] <= 512
        assert cfg["ragged_u4"] is (cfg["B"] >= 3)

    with tempfile.TemporaryDirectory(prefix="up5_p2_pr1_") as tmp:
        tmp_path = pathlib.Path(tmp)
        _compile_shader_to_metallib("p1_barriers_common.metal", tmp_path, "p1")
        p2_mlib = _compile_shader_to_metallib("p2_decode_attn_bk64.metal", tmp_path, "p2")
        run_res = _run_objc_metal_runner(_P2_RAGGED_RUNNER_MM, tmp_path, [str(p2_mlib)])
        assert run_res.returncode == 0, f"P-R1 GPU runner failed:\n{run_res.stdout}\n{run_res.stderr}"
        assert "P2_RAGGED_GPU_OK" in run_res.stdout


def test_gpu_up5_p2_p_s1_wave33e_option_d1_fast_filter_psos() -> None:
    """P-S1: Execute live Metal Wave 33E S1/S2 & Fast Filter parity checks on GPU."""
    with tempfile.TemporaryDirectory(prefix="up5_p2_ps1_") as tmp:
        tmp_path = pathlib.Path(tmp)
        p7_mlib = _compile_shader_to_metallib("p7_head_embed_engram.metal", tmp_path, "p7")
        p9_mlib = _compile_shader_to_metallib("p9_dspark_q4_mtp.metal", tmp_path, "p9")
        assert p7_mlib.stat().st_size > 0
        p7_syms = subprocess.check_output(["xcrun", "nm", "-g", str(tmp_path / "p7.air")], text=True)
        for kname in (
            "p7_head_sz12_gemv_var_dram_bf16",
            "p7_head_sz12_bm64_8sg_mt4_dram_bf16",
            "p7_head_sz12_bm64_8sg_2iter_dram_bf16",
        ):
            assert kname in p7_syms
        run_res = _run_objc_metal_runner(_P9_PARITY_RUNNER_MM, tmp_path, [str(p9_mlib)])
        assert run_res.returncode == 0, f"P-S1 GPU runner failed:\n{run_res.stdout}\n{run_res.stderr}"
        assert "P9_PARITY_GPU_OK" in run_res.stdout


def test_gpu_up5_p2_w0_d3_longctx_64k_128k_archive() -> None:
    """W0-D3-LONGCTX: Verify 64K/128K sizing + live p1/p2 metallib link & symbol exports."""
    manifest_raw = subprocess.check_output(
        [
            sys.executable,
            str(REPO_ROOT / "probes" / "up5_p2_silicon_probes.py"),
            "--mode",
            "plan",
            "--probe",
            "W0-D3-LONGCTX",
        ],
        text=True,
    )
    wc = json.loads(manifest_raw)["probes"][0]
    assert wc["probe_id"] == "W0-D3-LONGCTX"
    for cfg in (c for c in wc["configs"] if c["ctx_len"] == 65536):
        assert cfg["scores_u16_mib"] <= 64.0
        assert cfg["q_base_off_live_scores"] is True

    with tempfile.TemporaryDirectory(prefix="up5_p2_longctx_") as tmp:
        tmp_path = pathlib.Path(tmp)
        p1_mlib = _compile_shader_to_metallib("p1_barriers_common.metal", tmp_path, "p1")
        p2_mlib = _compile_shader_to_metallib("p2_decode_attn_bk64.metal", tmp_path, "p2")
        assert p1_mlib.stat().st_size > 0 and p2_mlib.stat().st_size > 0
        p2_syms = subprocess.check_output(["xcrun", "nm", "-g", str(tmp_path / "p2.air")], text=True)
        for kname in (
            "rt1_union_pairwise_merge_tree",
            "up5_p2_verify_ragged_plan",
            "up5_p2_verify_ragged_scatter",
            "up5_p2_verify_pool_unpack_flat1d",
            "rt2_remap_topk_to_union",
            "rt2_batched_v3_short_verify",
        ):
            assert kname in p2_syms
