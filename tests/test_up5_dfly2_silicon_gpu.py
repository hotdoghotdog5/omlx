# SPDX-License-Identifier: MIT
"""Strictly GPU-only M5 Ultra silicon parity & canary test suite for Campaign UP-5 UP5-P1.

All tests in this module require live M5 Ultra Metal 4.1 execution under the FIFO GPU queue
with BOTH MTL_SHADER_VALIDATION=0 and MTL_SHADER_VALIDATION=1.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
INCLUDE_DIR = NATIVE_ROOT / "include"
P1_METAL = NATIVE_ROOT / "shaders" / "p1_barriers_common.metal"
P9_METAL = NATIVE_ROOT / "shaders" / "p9_up5_dfly2_q4_draft.metal"

_GPU_PARITY_HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "v41_up5_dfly2_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <p9_up5.metallib> <p1.metallib>\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            std::fprintf(stderr, "MTLCreateSystemDefaultDevice returned nil\n");
            return 3;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            std::fprintf(stderr, "newCommandQueue returned nil\n");
            return 4;
        }

        NSError* err = nil;
        NSURL* p9_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        NSURL* p1_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
        id<MTLLibrary> p9_lib = [dev newLibraryWithURL:p9_url error:&err];
        if (p9_lib == nil) {
            std::fprintf(stderr, "p9 lib load failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 5;
        }
        id<MTLLibrary> p1_lib = [dev newLibraryWithURL:p1_url error:&err];
        if (p1_lib == nil) {
            std::fprintf(stderr, "p1 lib load failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 6;
        }

        // ---- Test 1: p9_up5_dense_aff8_g64_gemv W8A16 numerical parity vs FP32 ref ----
        id<MTLFunction> fn_gemv = [p9_lib newFunctionWithName:@"p9_up5_dense_aff8_g64_gemv"];
        id<MTLComputePipelineState> pso_gemv = [dev newComputePipelineStateWithFunction:fn_gemv error:&err];
        if (pso_gemv == nil) {
            std::fprintf(stderr, "gemv PSO failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 7;
        }
        constexpr uint32_t M = 2u, N = 4u, K = 128u, KG = K / 64u;
        id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:N * K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:N * KG * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:N * KG * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:M * N * 2 options:MTLResourceStorageModeShared];
        auto* px = static_cast<uint16_t*>(bx.contents);
        auto* pw = static_cast<uint8_t*>(bw.contents);
        auto* ps = static_cast<uint16_t*>(bs.contents);
        auto* pb = static_cast<uint16_t*>(bb.contents);
        auto* py = static_cast<uint16_t*>(by.contents);
        for (uint32_t i = 0; i < M * K; ++i) {
            px[i] = f32_to_bf16_rne(0.01f * float(int(i % 29u) - 14));
        }
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t g = 0; g < KG; ++g) {
                ps[n * KG + g] = f32_to_bf16_rne(0.005f * float(1u + ((n + g) % 3u)));
                pb[n * KG + g] = f32_to_bf16_rne(-0.25f + 0.1f * float(n));
            }
            for (uint32_t k = 0; k < K; ++k) {
                pw[n * K + k] = static_cast<uint8_t>((n * 37u + k * 13u) & 0xFFu);
            }
        }
        std::memset(py, 0, M * N * 2);

        Up5Aff8GemmParams gp{};
        gp.x_ptr = bx.gpuAddress;
        gp.w_u8_ptr = bw.gpuAddress;
        gp.s_bf16_ptr = bs.gpuAddress;
        gp.b_bf16_ptr = bb.gpuAddress;
        gp.y_ptr = by.gpuAddress;
        gp.residual_ptr = 0ULL;
        gp.M = M; gp.N = N; gp.K = K; gp.flags = 0u; gp.swiglu_limit = 0.0f;

        // ---- Test 2: v41_p1_up5_snapshot_topk decode 0x40000000u|r_cand + slot_pos+1 + ascending re-sort ----
        id<MTLFunction> fn_snap = [p1_lib newFunctionWithName:@"v41_p1_up5_snapshot_topk"];
        id<MTLComputePipelineState> pso_snap = [dev newComputePipelineStateWithFunction:fn_snap error:&err];
        if (pso_snap == nil) {
            std::fprintf(stderr, "snap PSO failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 8;
        }
        id<MTLBuffer> b_in = [dev newBufferWithLength:512 * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [dev newBufferWithLength:3 * 512 * 512 * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_so = [dev newBufferWithLength:2 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sl = [dev newBufferWithLength:1 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp = [dev newBufferWithLength:1 * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_as = [dev newBufferWithLength:1 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_td = [dev newBufferWithLength:4 * sizeof(uint16_t) options:MTLResourceStorageModeShared];

        auto* pin = static_cast<int32_t*>(b_in.contents);
        for (int i = 0; i < 512; ++i) pin[i] = -1;
        // Out-of-order staged candidate keys with slot_pos=99 -> start_pos = max(0, 99+1) = 100, ratio=2
        pin[0] = 48;
        pin[1] = 49;
        pin[2] = int32_t(kUp5StagedKeyTag | 2u); // depth 3 -> (100+3)/2 = 51
        pin[3] = int32_t(kUp5StagedKeyTag | 0u); // depth 0 -> (100+0)/2 = 50
        pin[4] = int32_t(kUp5StagedKeyTag | 1u); // depth 1 -> (100+1)/2 = 50
        std::memset(b_out.contents, 0xFF, 3 * 512 * 512 * sizeof(int32_t));
        static_cast<uint32_t*>(b_so.contents)[0] = 0u;
        static_cast<uint32_t*>(b_so.contents)[1] = 4u;
        static_cast<uint32_t*>(b_sl.contents)[0] = 4u;
        static_cast<int32_t*>(b_sp.contents)[0] = 99; // last written token index -> next abs start_pos = 100!
        static_cast<uint16_t*>(b_as.contents)[0] = 0u;
        auto* ptd = static_cast<uint16_t*>(b_td.contents);
        ptd[0] = 0u; ptd[1] = 1u; ptd[2] = 3u; ptd[3] = 4u;

        Up5SnapshotTopkParams sp{};
        sp.topk_in_ptr = b_in.gpuAddress;
        sp.out_captured_ptr = b_out.gpuAddress;
        sp.seq_offsets_ptr = b_so.gpuAddress;
        sp.seq_lens_ptr = b_sl.gpuAddress;
        sp.slot_pos_ptr = b_sp.gpuAddress;
        sp.active_slots_ptr = b_as.gpuAddress;
        sp.tree_depth_ptr = b_td.gpuAddress;
        sp.prefill_rows_ptr = 0ULL;
        sp.tap_idx = 0u; sp.M_l = 1u; sp.eff_cap_rows = 1u;
        sp.src_row_offset = 0u; sp.dst_row_offset = 0u;
        sp.B = 1u; sp.R_uniform = 4u; sp.ratio = 2u;
        sp.flags = 2u | 4u; // decode_staged_tags | has_tree_depth

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_gemv];
        [enc useResource:bx usage:MTLResourceUsageRead];
        [enc useResource:bw usage:MTLResourceUsageRead];
        [enc useResource:bs usage:MTLResourceUsageRead];
        [enc useResource:bb usage:MTLResourceUsageRead];
        [enc useResource:by usage:MTLResourceUsageWrite];
        [enc setBytes:&gp length:sizeof(gp) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:pso_snap];
        [enc useResource:b_in usage:MTLResourceUsageRead];
        [enc useResource:b_so usage:MTLResourceUsageRead];
        [enc useResource:b_sl usage:MTLResourceUsageRead];
        [enc useResource:b_sp usage:MTLResourceUsageRead];
        [enc useResource:b_as usage:MTLResourceUsageRead];
        [enc useResource:b_td usage:MTLResourceUsageRead];
        [enc useResource:b_out usage:MTLResourceUsageWrite];
        [enc setBytes:&sp length:sizeof(sp) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            std::fprintf(stderr, "CB failed status=%ld err=%s\n",
                         long(cb.status), cb.error ? cb.error.localizedDescription.UTF8String : "none");
            return 9;
        }

        // Verify GEMV numerical parity vs FP32 reference
        float max_err = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t g = k >> 6u;
                    const float w = std::fma(float(pw[n * K + k]), bf16_to_f32(ps[n * KG + g]), bf16_to_f32(pb[n * KG + g]));
                    ref = std::fma(w, bf16_to_f32(px[m * K + k]), ref);
                }
                const float got = bf16_to_f32(py[m * N + n]);
                const float ref_bf = bf16_to_f32(f32_to_bf16_rne(ref));
                max_err = std::max(max_err, std::fabs(got - ref_bf));
            }
        }
        if (max_err > 1e-2f) {
            std::fprintf(stderr, "GEMV parity FAIL max_err=%f\n", max_err);
            return 10;
        }

        // Verify snapshot_topk decode + slot_pos+1 + ascending re-sort
        const int32_t* pout = static_cast<const int32_t*>(b_out.contents);
        const int32_t expect[5] = {48, 49, 50, 50, 51};
        for (int i = 0; i < 5; ++i) {
            if (pout[i] != expect[i]) {
                std::fprintf(stderr, "SNAP mismatch [%d]: got=%d expect=%d\n", i, pout[i], expect[i]);
                return 11;
            }
        }
        for (int i = 5; i < 512; ++i) {
            if (pout[i] != -1) {
                std::fprintf(stderr, "SNAP tail mismatch [%d]: got=%d expect=-1\n", i, pout[i]);
                return 12;
            }
        }
        std::printf("UP5_P1_GPU_PARITY_OK max_err=%.6f\n", max_err);
        return 0;
    }
}
"""


def _load_v41_ext():
    rt = str(NATIVE_ROOT / "runtime")
    bld = str(REPO_ROOT / "build")
    for p in (bld, rt):
        if p not in sys.path:
            sys.path.insert(0, p)
    import _v41_metal41_ext  # type: ignore[import-not-found]

    return _v41_metal41_ext


def _init_engine_with_up5():
    ext = _load_v41_ext()
    rt = ext.Metal41Runtime()
    assert rt.is_ready(), f"Metal41Runtime init failed: {rt.init_error()}"
    eng = ext.IntegratedForwardEngine(rt, str(NATIVE_ROOT))
    summary = eng.initialize(n_kv_pages_cap=256)
    assert summary["ok"] is True, f"IntegratedForwardEngine::initialize failed: {summary}"
    assert summary["p1_glue_pso_count"] >= 26
    assert eng.init_up5_dfly2(str(P9_METAL)) is True
    assert eng.up5_dfly2_ready() is True
    return rt, eng


def test_up5_dfly2_pipeline_compile_and_state_guards() -> None:
    """Compiles p9_up5_dfly2_q4_draft.metal via preprocess_metal_includes + MTL4Compiler."""
    assert P9_METAL.is_file()
    rt, eng = _init_engine_with_up5()
    try:
        assert eng.up5_dfly2_ready() is True
        eng.up5_dfly2_set_pool_bf_dirty(False)
        assert eng.up5_dfly2_pool_bf_dirty() is False
        eng.up5_dfly2_set_pool_bf_dirty(True)
        assert eng.up5_dfly2_pool_bf_dirty() is True
        eng.up5_dfly2_set_snapshot_dst_row_offset(0)
        eng.up5_dfly2_set_default_cap_taps(3)
    finally:
        eng.close()
        assert eng.up5_dfly2_ready() is False
        rt.close()


def test_up5_dfly2_captured_topk_and_zero_tap_drop() -> None:
    """Verifies captured_topk allocation (3*512*512*4 B) is readable & 0-tap hook is live."""
    rt, eng = _init_engine_with_up5()
    try:
        eng.up5_dfly2_set_default_cap_taps(0)
        assert eng.up5_dfly2_ensure_scratch(16) is True
        raw_head = eng.read_scratch_bytes("captured_topk", 0, 16)
        assert len(raw_head) == 16
        # Last 4 bytes of 3 MiB captured_topk [3, 512, 512] int32 must be in bounds
        cap_end = 3 * 512 * 512 * 4
        raw_tail = eng.read_scratch_bytes("captured_topk", cap_end - 4, 4)
        assert len(raw_tail) == 4
        eng.up5_dfly2_set_default_cap_taps(3)
        assert eng.up5_dfly2_ensure_scratch(16) is True
        # 256 * 3 * 5120 * 2 B = 7,864,320 B (verify last 4 bytes are in bounds!)
        cap_3tap_bytes = 256 * 3 * 5120 * 2
        assert len(eng.read_scratch_bytes("dspark_capture", cap_3tap_bytes - 4, 4)) == 4
    finally:
        eng.close()
        rt.close()


def test_up5_dfly2_gpu_aff8_gemv_and_snapshot_topk_parity() -> None:
    """Real Metal GPU dispatch verifying cb.status==Completed, Aff8 W8A16 GEMV parity, and staged-key snapshot."""
    metal_bin = shutil.which("metal") or subprocess.check_output(["xcrun", "--find", "metal"], text=True).strip()
    metallib_bin = shutil.which("metallib") or subprocess.check_output(["xcrun", "--find", "metallib"], text=True).strip()
    clang_bin = shutil.which("clang++")
    assert metal_bin and metallib_bin and clang_bin

    with tempfile.TemporaryDirectory(prefix="up5_p1_gpu_parity_") as td:
        tdir = pathlib.Path(td)
        p9_air = tdir / "p9_up5.air"
        p9_lib = tdir / "p9_up5.metallib"
        p1_air = tdir / "p1.air"
        p1_lib = tdir / "p1.metallib"
        mm_src = tdir / "harness.mm"
        exe = tdir / "harness"

        for src, air, lib in ((P9_METAL, p9_air, p9_lib), (P1_METAL, p1_air, p1_lib)):
            subprocess.run(
                [
                    metal_bin, "-std=metal4.1", "-fmetal-math-mode=safe", "-Wall", "-Wextra", "-Werror",
                    "-I", str(INCLUDE_DIR), "-c", str(src), "-o", str(air),
                ],
                check=True,
            )
            subprocess.run([metallib_bin, str(air), "-o", str(lib)], check=True)

        mm_src.write_text(_GPU_PARITY_HARNESS_MM, encoding="utf-8")
        subprocess.run(
            [
                clang_bin, "-std=c++20", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
                "-I", str(INCLUDE_DIR), str(mm_src),
                "-framework", "Foundation", "-framework", "Metal",
                "-o", str(exe),
            ],
            check=True,
        )
        out = subprocess.check_output([str(exe), str(p9_lib), str(p1_lib)], text=True)
        assert "UP5_P1_GPU_PARITY_OK" in out
