#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU W0-2 head-to-head race & compiler verification for Campaign UP-1 UP1-P08.

MUST be executed strictly through the cross-session GPU mutex (NEVER directly):
  /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh up1-p08-w02 -- \\
      /Users/omlx/dsp41-dspine/omlx-venv-085/bin/pytest -q tests/test_up1_p08_w02_subbyte_race_gpu.py
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

_REPO_ROOT = Path(__file__).resolve().parents[1]
_V41_ROOT = _REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
_SHADERS = (
    _V41_ROOT / "shaders" / "p5_indexer_w0p1v2.metal",
    _V41_ROOT / "shaders" / "p9_dspark_q4_mtp.metal",
    _V41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal",
)


def _cryptex_metal_cmd(shader: Path, out_air: Path) -> list[str]:
    return [
        "xcrun",
        "metal",
        "-std=metal4.1",
        "-fmetal-math-mode=safe",
        "-mmacosx-version-min=27.0",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(_V41_ROOT / "include"),
        "-I",
        str(_V41_ROOT / "moe"),
        "-c",
        str(shader),
        "-o",
        str(out_air),
    ]


@pytest.mark.parametrize("shader", _SHADERS, ids=lambda p: p.name)
def test_metal41_werror_compile(shader: Path) -> None:
    """Verify every touched UP1-P08 shader compiles cleanly under Metal 4.1 -Werror."""
    with tempfile.TemporaryDirectory(prefix="up1_p08_air_") as tmpdir:
        out_air = Path(tmpdir) / f"{shader.stem}.air"
        proc = subprocess.run(
            _cryptex_metal_cmd(shader, out_air),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{shader.name} failed:\n{proc.stdout}\n{proc.stderr}"
        assert out_air.exists() and out_air.stat().st_size > 0


def _build_p5_dylib(tmpdir: Path) -> Path:
    """Compile indexer_w0p1v2_dispatch.mm into an isolated temp dylib (zero shared cache churn)."""
    dylib = tmpdir / "libomlx_v41_p5_indexer_up1_p08.dylib"
    cmd = [
        "clang++",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fobjc-arc",
        "-O3",
        "-shared",
        "-fPIC",
        f"-I{_V41_ROOT / 'include'}",
        str(_V41_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm"),
        "-framework",
        "Metal",
        "-framework",
        "Foundation",
        "-o",
        str(dylib),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"clang++ failed:\n{proc.stdout}\n{proc.stderr}"
    return dylib


def _bind_mode_fn(lib):
    import ctypes

    fn = lib.v41_p5_gpu_verify_prefill_source_mode
    fn.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    fn.restype = ctypes.c_int32
    return fn


def test_w02_p5_ki8_vs_fp4_tgmem_recall_and_nan_safety() -> None:
    """Head-to-head W0-2 race: BF16 vs Track O KI8 vs Track G TGMem-inline _v2 fp4xfp4."""
    import ctypes

    import numpy as np

    rng = np.random.default_rng(20261225)
    s_len, p_len, before, ratio = 128, 1024, 1024, 1
    q_f32 = rng.integers(-4, 5, size=(s_len, 32, 128)).astype(np.float32) * 0.25
    q_bf16 = (q_f32.view(np.uint32) >> 16).astype(np.uint16)
    keys = np.zeros((p_len, 68), dtype=np.uint8)
    keys[:, :64] = rng.integers(0, 256, size=(p_len, 64), dtype=np.uint8)
    keys[:, 64:] = rng.integers(124, 128, size=(p_len, 4), dtype=np.uint8)
    # Inject OCP MX E8M0 0xFF NaN sentinel key at row 17 to confirm NaN safety
    keys[17, 64:] = 0xFF
    w_f32 = rng.uniform(0.1, 1.0, size=(s_len, 32)).astype(np.float32)
    shader_b = str(_V41_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="up1_p08_p5_") as tmpdir:
        lib = ctypes.CDLL(str(_build_p5_dylib(Path(tmpdir))))
        fn = _bind_mode_fn(lib)
        results: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
        for mode in (0, 1, 2, 3):
            out_idx = np.full((s_len, 512), -2, dtype=np.int32)
            out_blk = np.full((s_len, 2048), -2, dtype=np.int32)
            ovf = ctypes.c_uint32(0)
            sc_bytes = ctypes.c_uint64(0)
            med_ms = ctypes.c_double(0.0)
            err = ctypes.create_string_buffer(1024)
            rc = fn(
                shader_b,
                mode,
                q_bf16.ctypes.data,
                keys.ctypes.data,
                w_f32.ctypes.data,
                s_len,
                p_len,
                before,
                ratio,
                20,  # L20 exercises DO_BLOCKS=true
                1,
                3,
                out_idx.ctypes.data,
                out_blk.ctypes.data,
                ctypes.byref(ovf),
                ctypes.byref(sc_bytes),
                ctypes.byref(med_ms),
                err,
                len(err),
            )
            assert rc == 0, f"mode={mode} failed: {err.value.decode(errors='replace')}"
            assert ovf.value == 0, f"mode={mode} overflowed"
            assert not np.any(out_idx == 17), f"mode={mode} leaked sc==0xFF NaN key 17"
            results[mode] = (out_idx.copy(), out_blk.copy(), med_ms.value)

    # Track O KI8 (mode=1) MUST be 0-diff exact against BF16 (mode=0) on L20!
    np.testing.assert_array_equal(results[1][0], results[0][0])
    np.testing.assert_array_equal(results[1][1], results[0][1])

    # Track G FP4 TGMem-inline _v2 (tight=2, pad128=3) must preserve high recall against BF16
    for mode in (2, 3):
        overlaps = [
            len(set(results[0][0][r].tolist()) & set(results[mode][0][r].tolist())) / 512.0
            for r in range(s_len)
        ]
        assert float(np.mean(overlaps)) >= 0.90, f"mode={mode} recall too low: {np.mean(overlaps)}"


def test_w02_p5_ki8_l14_auto_routes_to_bf16() -> None:
    """Verify L14 (32.73% misfit tiles) yields 0-diff identical output under mode=1 (KI8)."""
    import ctypes

    import numpy as np

    rng = np.random.default_rng(14)
    s_len, p_len, before, ratio = 64, 512, 1024, 2
    q_f32 = rng.standard_normal((s_len, 32, 128)).astype(np.float32)
    q_bf16 = (q_f32.view(np.uint32) >> 16).astype(np.uint16)
    keys = rng.integers(0, 256, size=(p_len, 68), dtype=np.uint8)
    keys[:, 64:] = rng.integers(120, 130, size=(p_len, 4), dtype=np.uint8)
    w_f32 = rng.uniform(0.1, 1.0, size=(s_len, 32)).astype(np.float32)
    shader_b = str(_V41_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="up1_p08_l14_") as tmpdir:
        lib = ctypes.CDLL(str(_build_p5_dylib(Path(tmpdir))))
        fn = _bind_mode_fn(lib)
        outs = {}
        for mode in (0, 1):
            out_idx = np.full((s_len, 512), -2, dtype=np.int32)
            out_blk = np.full((s_len, 2048), -2, dtype=np.int32)
            ovf = ctypes.c_uint32(0)
            sc_bytes = ctypes.c_uint64(0)
            med_ms = ctypes.c_double(0.0)
            err = ctypes.create_string_buffer(1024)
            rc = fn(
                shader_b,
                mode,
                q_bf16.ctypes.data,
                keys.ctypes.data,
                w_f32.ctypes.data,
                s_len,
                p_len,
                before,
                ratio,
                14,
                1,
                2,
                out_idx.ctypes.data,
                out_blk.ctypes.data,
                ctypes.byref(ovf),
                ctypes.byref(sc_bytes),
                ctypes.byref(med_ms),
                err,
                len(err),
            )
            assert rc == 0, f"L14 mode={mode} failed: {err.value.decode(errors='replace')}"
            outs[mode] = out_idx
    np.testing.assert_array_equal(outs[1], outs[0])


def test_w02_p5_ki8_half_d1_misfit_and_outlier_key() -> None:
    """Verify half_d==1 misfits (e0=e1=124, e2=128/130) and outlier key (e=250) stay 0-diff."""
    import ctypes

    import numpy as np

    rng = np.random.default_rng(130)
    s_len, p_len, before, ratio = 64, 256, 256, 1
    # spr = 0..1 queries so KI8 is definitely active on normal keys
    q_f32 = rng.integers(-2, 3, size=(s_len, 32, 128)).astype(np.float32) * 0.5
    q_bf16 = (q_f32.view(np.uint32) >> 16).astype(np.uint16)
    keys = np.zeros((p_len, 68), dtype=np.uint8)
    keys[:, :64] = rng.integers(0, 256, size=(p_len, 64), dtype=np.uint8)
    keys[:, 64:] = 124
    # Explicit half_d == 1 misfits: e0=e1=124, e2=128 or 130 (> emin_base + 3 = 127)
    for row in (3, 19, 35, 63, 71, 127):
        keys[row, 64] = 124
        keys[row, 65] = 124
        keys[row, 66] = 128 if (row % 2 == 1) else 130
        keys[row, 67] = 124
    # Explicit extreme outlier key in tile 0 (e=250 forces tile_spr = 126 >> 6!)
    keys[5, 64:] = 250
    # Also test half_d == 1 NaN sentinel
    keys[41, 64:66] = 124
    keys[41, 66] = 0xFF
    keys[41, 67] = 124
    w_f32 = rng.uniform(0.1, 1.0, size=(s_len, 32)).astype(np.float32)
    shader_b = str(_V41_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="up1_p08_hd1_") as tmpdir:
        lib = ctypes.CDLL(str(_build_p5_dylib(Path(tmpdir))))
        fn = _bind_mode_fn(lib)
        outs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for mode in (0, 1):
            out_idx = np.full((s_len, 512), -2, dtype=np.int32)
            out_blk = np.full((s_len, 2048), -2, dtype=np.int32)
            ovf = ctypes.c_uint32(0)
            sc_bytes = ctypes.c_uint64(0)
            med_ms = ctypes.c_double(0.0)
            err = ctypes.create_string_buffer(1024)
            rc = fn(
                shader_b,
                mode,
                q_bf16.ctypes.data,
                keys.ctypes.data,
                w_f32.ctypes.data,
                s_len,
                p_len,
                before,
                ratio,
                20,
                1,
                2,
                out_idx.ctypes.data,
                out_blk.ctypes.data,
                ctypes.byref(ovf),
                ctypes.byref(sc_bytes),
                ctypes.byref(med_ms),
                err,
                len(err),
            )
            assert rc == 0, f"half_d1 mode={mode} failed: {err.value.decode(errors='replace')}"
            assert ovf.value == 0, f"half_d1 mode={mode} overflowed"
            assert not np.any(out_idx == 41), f"mode={mode} leaked half_d==1 NaN key 41"
            outs[mode] = (out_idx.copy(), out_blk.copy())

    np.testing.assert_array_equal(outs[1][0], outs[0][0])
    np.testing.assert_array_equal(outs[1][1], outs[0][1])


_P9_PARITY_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include "dspark_pack.h"

extern "C" int32_t up1_p08_run_p9_factored_parity(
    const char* metallib_path,
    uint32_t B,
    uint32_t N,
    uint32_t is_stoch,
    const uint16_t* X_pad,
    const uint8_t* q8_w,
    const uint16_t* q8_sb,
    const float* base_pl,
    const uint64_t* seeds,
    const uint16_t* slot_ids,
    float* out_ref_a,
    uint32_t* out_ref_i,
    float* out_ref_b,
    float* out_ref_c,
    float* out_ref_d,
    float* out_fac_a,
    uint32_t* out_fac_i,
    float* out_fac_b,
    float* out_fac_c,
    float* out_fac_d,
    char* err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { snprintf(err_buf, err_cap, "no MTLDevice"); return -1; }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            snprintf(err_buf, err_cap, "newLibraryWithURL: %s", err ? err.localizedDescription.UTF8String : "null");
            return -2;
        }
        NSString* fn_ref = is_stoch ? @"p9_mk_q8_nax_32x128_8sg_16k_stoch"
                                    : @"p9_mk_q8_nax_32x128_8sg_16k_fused";
        NSString* fn_fac = is_stoch ? @"p9_mk_q8_nax_32x128_8sg_factored_stoch"
                                    : @"p9_mk_q8_nax_32x128_8sg_factored_fused";
        id<MTLFunction> f_ref = [lib newFunctionWithName:fn_ref];
        id<MTLFunction> f_fac = [lib newFunctionWithName:fn_fac];
        if (!f_ref || !f_fac) { snprintf(err_buf, err_cap, "missing p9 kernel"); return -3; }
        id<MTLComputePipelineState> p_ref = [dev newComputePipelineStateWithFunction:f_ref error:&err];
        id<MTLComputePipelineState> p_fac = [dev newComputePipelineStateWithFunction:f_fac error:&err];
        if (!p_ref || !p_fac) {
            snprintf(err_buf, err_cap, "PSO fail: %s", err ? err.localizedDescription.UTF8String : "null");
            return -4;
        }

        const uint32_t n_blocks = N / 128u;
        const size_t x_sz = size_t(32) * 256u * sizeof(uint16_t);
        const size_t w_sz = size_t(N) * 256u;
        const size_t sb_sz = size_t(N) * 4u * 2u * sizeof(uint16_t);
        const size_t pl_sz = size_t(32) * size_t(N) * sizeof(float);
        const size_t o_sz = size_t(32) * n_blocks * sizeof(float);
        const size_t oi_sz = size_t(32) * n_blocks * sizeof(uint32_t);

        id<MTLBuffer> bX = [dev newBufferWithBytes:X_pad length:x_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW = [dev newBufferWithBytes:q8_w length:w_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSB = [dev newBufferWithBytes:q8_sb length:sb_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPL = [dev newBufferWithBytes:base_pl length:pl_sz options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSeeds = [dev newBufferWithBytes:seeds length:256u * sizeof(uint64_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSlots = [dev newBufferWithBytes:slot_ids length:32u * sizeof(uint16_t) options:MTLResourceStorageModeShared];

        P9MarkovParams prm{};
        prm.B = B; prm.N = N; prm.K = 256u; prm.step = 0u; prm.k_steps = 1u;
        prm.n_blocks = n_blocks; prm.save_embed_hist = 0u; prm.is_stochastic = is_stoch;
        prm.inv_temp = is_stoch ? 0.7f : 1.0f; prm.max_slots = 256u; prm.cycle_id = 42ULL;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto run_one = [&](id<MTLComputePipelineState> pso,
                           float* oa, uint32_t* oi, float* ob, float* oc, float* od) {
            id<MTLBuffer> bA = [dev newBufferWithLength:o_sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bI = [dev newBufferWithLength:oi_sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB = [dev newBufferWithLength:o_sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [dev newBufferWithLength:o_sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> bD = [dev newBufferWithLength:o_sz options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bSB offset:0 atIndex:2];
            [enc setBuffer:bPL offset:0 atIndex:3];
            if (is_stoch) {
                [enc setBuffer:bSeeds offset:0 atIndex:4];
                [enc setBuffer:bSlots offset:0 atIndex:5];
                [enc setBuffer:bA offset:0 atIndex:6];
                [enc setBuffer:bB offset:0 atIndex:7];
                [enc setBuffer:bC offset:0 atIndex:8];
                [enc setBuffer:bI offset:0 atIndex:9];
                [enc setBuffer:bD offset:0 atIndex:10];
                [enc setBytes:&prm length:sizeof(prm) atIndex:11];
            } else {
                [enc setBuffer:bA offset:0 atIndex:4];
                [enc setBuffer:bI offset:0 atIndex:5];
                [enc setBuffer:bB offset:0 atIndex:6];
                [enc setBytes:&prm length:sizeof(prm) atIndex:7];
            }
            [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(oa, bA.contents, o_sz);
            memcpy(oi, bI.contents, oi_sz);
            memcpy(ob, bB.contents, o_sz);
            if (is_stoch) {
                memcpy(oc, bC.contents, o_sz);
                memcpy(od, bD.contents, o_sz);
            }
        };
        run_one(p_ref, out_ref_a, out_ref_i, out_ref_b, out_ref_c, out_ref_d);
        run_one(p_fac, out_fac_a, out_fac_i, out_fac_b, out_fac_c, out_fac_d);
        return 0;
    }
}
"""

_P3_PARITY_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "moe_c4_b2_pack.h"

extern "C" int32_t up1_p08_run_p3_b2_i8_parity(
    const char* metallib_path,
    uint32_t bm,
    uint32_t bucket_id,
    uint32_t is_w2,
    uint32_t base_exp,
    const uint16_t* x_sorted,
    const uint32_t* w_tiles,
    size_t w_tiles_bytes,
    const uint8_t* csr_blob,
    size_t csr_bytes,
    const float* rw_sorted,
    uint16_t* out_ref,
    uint16_t* out_i8,
    char* err_buf,
    size_t err_cap)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { snprintf(err_buf, err_cap, "no MTLDevice"); return -1; }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            snprintf(err_buf, err_cap, "newLibraryWithURL: %s", err ? err.localizedDescription.UTF8String : "null");
            return -2;
        }
        NSString* fn_ref = [NSString stringWithFormat:@"p3_%s_nax_b2_%u", is_w2 ? "w2" : "w13", bm];
        NSString* fn_i8  = [NSString stringWithFormat:@"p3_%s_nax_b2_i8_%u", is_w2 ? "w2" : "w13", bm];
        if (bucket_id == 0u && is_w2) {
            fn_ref = @"p3_w2_mr4_b2";
            fn_i8  = @"p3_w2_mr4_b2";
        }
        id<MTLFunction> f_ref = [lib newFunctionWithName:fn_ref];
        id<MTLFunction> f_i8  = [lib newFunctionWithName:fn_i8];
        if (!f_ref || !f_i8) { snprintf(err_buf, err_cap, "missing p3 kernel"); return -3; }
        id<MTLComputePipelineState> p_ref = [dev newComputePipelineStateWithFunction:f_ref error:&err];
        id<MTLComputePipelineState> p_i8  = [dev newComputePipelineStateWithFunction:f_i8 error:&err];
        if (!p_ref || !p_i8) {
            snprintf(err_buf, err_cap, "PSO fail: %s", err ? err.localizedDescription.UTF8String : "null");
            return -4;
        }

        const uint32_t m_pad = bm + 64u;
        const size_t x_cols = is_w2 ? size_t(kMoeInter) : size_t(kDim);
        const size_t y_cols = is_w2 ? size_t(kDim) : size_t(kMoeInter);
        const uint32_t nt_grid = is_w2 ? kC4W2_64Nt : kC4W13Nt;

        id<MTLBuffer> bX = [dev newBufferWithBytes:x_sorted length:size_t(m_pad) * x_cols * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW = [dev newBufferWithBytes:w_tiles length:w_tiles_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCSR = [dev newBufferWithBytes:csr_blob length:csr_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bRW = [dev newBufferWithBytes:rw_sorted length:size_t(bm) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTD = [dev newBufferWithLength:size_t(kP3NumBuckets) * kP3MaxTilesPerBucket * sizeof(TileDesc) options:MTLResourceStorageModeShared];
        memset(bTD.contents, 0, bTD.length);
        TileDesc* td = reinterpret_cast<TileDesc*>(bTD.contents) + bucket_id * kP3MaxTilesPerBucket;
        td[0].expert_id = 0; td[0].rows = uint16_t(bm); td[0].nt_idx = 0;
        td[0].bm_mode = uint16_t(bucket_id); td[0].row_start = 0u;

        id<MTLCommandQueue> q = [dev newCommandQueue];
        auto run_one = [&](id<MTLComputePipelineState> pso, uint16_t* dst) {
            id<MTLBuffer> bY = [dev newBufferWithLength:size_t(m_pad) * y_cols * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            memset(bY.contents, 0, bY.length);
            P3MoeDispatchArgs args{};
            args.x_sorted_ptr       = is_w2 ? 0ull : bX.gpuAddress;
            args.hq_ptr             = is_w2 ? bX.gpuAddress : bY.gpuAddress;
            args.y_sorted_ptr       = is_w2 ? bY.gpuAddress : 0ull;
            args.w13_tiles_ptr      = is_w2 ? 0ull : bW.gpuAddress;
            args.w2_tiles_ptr       = is_w2 ? bW.gpuAddress : 0ull;
            args.w13_b2_csr_ptr     = is_w2 ? 0ull : bCSR.gpuAddress;
            args.w2_b2_csr_ptr      = is_w2 ? bCSR.gpuAddress : 0ull;
            args.rw_sorted_ptr      = bRW.gpuAddress;
            args.tiles_bucket_ptr   = bTD.gpuAddress;
            args.B                  = bm;
            args.M_slots            = bm;
            args.M_slots_padded     = m_pad;
            args.bucket_tile_stride = kP3MaxTilesPerBucket;
            args.c4_exp_base        = v41_pack_c4_moe_base(uint8_t(base_exp), uint8_t(base_exp), 6u, 0u);
            args.num_experts        = 1u;
            args.swiglu_limit       = 10.0f;

            id<MTLBuffer> bA = [dev newBufferWithBytes:&args length:sizeof(args) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            const NSUInteger tg_thr = (bucket_id == 0u && is_w2) ? 192u : 128u;
            [enc dispatchThreadgroups:MTLSizeMake(nt_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            memcpy(dst, bY.contents, size_t(bm) * y_cols * sizeof(uint16_t));
        };
        run_one(p_ref, out_ref);
        run_one(p_i8, out_i8);
        return 0;
    }
}
"""


def _build_metallib(shader: Path, tmpdir: Path, include_dirs: list[Path]) -> Path:
    air = tmpdir / f"{shader.stem}.air"
    lib = tmpdir / f"{shader.stem}.metallib"
    xcrun_bin = shutil.which("xcrun") or "/usr/bin/xcrun"
    cmd = [
        xcrun_bin, "--sdk", "macosx", "metal",
        "-std=metal4.1", "-fmetal-math-mode=safe", "-mmacosx-version-min=27.0",
        "-Wall", "-Wextra", "-Werror",
    ]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend(["-c", str(shader), "-o", str(air)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"metal compile failed:\n{proc.stdout}\n{proc.stderr}"
    proc2 = subprocess.run(
        [xcrun_bin, "--sdk", "macosx", "metallib", str(air), "-o", str(lib)],
        capture_output=True, text=True, check=False,
    )
    assert proc2.returncode == 0, f"metallib link failed:\n{proc2.stdout}\n{proc2.stderr}"
    return lib


def _build_mm_dylib(src_text: str, name: str, tmpdir: Path, include_dirs: list[Path]) -> Path:
    src = tmpdir / f"{name}.mm"
    dylib = tmpdir / f"lib{name}.dylib"
    src.write_text(src_text, encoding="utf-8")
    clang_bin = shutil.which("clang++") or "/usr/bin/clang++"
    cmd = [
        clang_bin, "-std=c++20", "-Wall", "-Wextra", "-Werror",
        "-fobjc-arc", "-O3", "-shared", "-fPIC",
    ]
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    cmd.extend([str(src), "-framework", "Metal", "-framework", "Foundation", "-o", str(dylib)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"clang++ failed:\n{proc.stdout}\n{proc.stderr}"
    return dylib


def _bf16_to_f32(arr_u16):
    import numpy as np

    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def test_p9_factored_q8_fused_and_stoch_gpu_parity() -> None:
    """Verify p9_mk_q8_nax_32x128_8sg_factored_{fused,stoch} match 16k non-factored kernels."""
    import ctypes

    import numpy as np

    rng = np.random.default_rng(909)
    batch_size, vocab_n = 17, 256
    n_blocks = vocab_n // 128
    x_f32 = rng.uniform(-1.5, 1.5, size=(32, 256)).astype(np.float32)
    x_bf16 = (x_f32.view(np.uint32) >> 16).astype(np.uint16)
    q8_w = rng.integers(0, 256, size=(vocab_n, 256), dtype=np.uint8)
    sb_f32 = np.empty((vocab_n, 4, 2), dtype=np.float32)
    sb_f32[..., 0] = rng.uniform(0.01, 0.15, size=(vocab_n, 4)).astype(np.float32)
    sb_f32[..., 1] = rng.uniform(-0.5, 0.5, size=(vocab_n, 4)).astype(np.float32)
    q8_sb = (sb_f32.view(np.uint32) >> 16).astype(np.uint16)
    base_pl = rng.uniform(-0.5, 0.5, size=(32, vocab_n)).astype(np.float32)
    seeds = rng.integers(1, 2**62, size=(256,), dtype=np.uint64)
    slot_ids = np.arange(32, dtype=np.uint16)

    with tempfile.TemporaryDirectory(prefix="up1_p08_p9_") as tmpdir_s:
        tmpdir = Path(tmpdir_s)
        mlib = _build_metallib(
            _V41_ROOT / "shaders" / "p9_dspark_q4_mtp.metal",
            tmpdir,
            [_V41_ROOT / "include", _V41_ROOT / "dspark"],
        )
        dylib = _build_mm_dylib(
            _P9_PARITY_MM,
            "up1_p08_p9_parity",
            tmpdir,
            [_V41_ROOT / "include", _V41_ROOT / "dspark"],
        )
        lib = ctypes.CDLL(str(dylib))
        fn = lib.up1_p08_run_p9_factored_parity
        fn.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int32

        for is_stoch in (0, 1):
            ra = np.zeros((32, n_blocks), dtype=np.float32)
            ri = np.zeros((32, n_blocks), dtype=np.uint32)
            rb = np.zeros((32, n_blocks), dtype=np.float32)
            rc_arr = np.zeros((32, n_blocks), dtype=np.float32)
            rd = np.zeros((32, n_blocks), dtype=np.float32)
            fa = np.zeros((32, n_blocks), dtype=np.float32)
            fi = np.zeros((32, n_blocks), dtype=np.uint32)
            fb = np.zeros((32, n_blocks), dtype=np.float32)
            fc = np.zeros((32, n_blocks), dtype=np.float32)
            fd = np.zeros((32, n_blocks), dtype=np.float32)
            err = ctypes.create_string_buffer(1024)
            rc = fn(
                str(mlib).encode("utf-8"), batch_size, vocab_n, is_stoch,
                x_bf16.ctypes.data, q8_w.ctypes.data, q8_sb.ctypes.data, base_pl.ctypes.data,
                seeds.ctypes.data, slot_ids.ctypes.data,
                ra.ctypes.data, ri.ctypes.data, rb.ctypes.data, rc_arr.ctypes.data, rd.ctypes.data,
                fa.ctypes.data, fi.ctypes.data, fb.ctypes.data, fc.ctypes.data, fd.ctypes.data,
                err, len(err),
            )
            assert rc == 0, f"p9 stoch={is_stoch} failed: {err.value.decode(errors='replace')}"
            np.testing.assert_allclose(fa[:batch_size], ra[:batch_size], atol=1e-2, rtol=1e-3)
            np.testing.assert_allclose(fb[:batch_size], rb[:batch_size], atol=1e-2, rtol=1e-3)
            np.testing.assert_array_equal(fi[:batch_size], ri[:batch_size])
            if is_stoch:
                np.testing.assert_allclose(fc[:batch_size], rc_arr[:batch_size], atol=1e-2, rtol=1e-3)
                np.testing.assert_allclose(fd[:batch_size], rd[:batch_size], atol=1e-2, rtol=1e-3)


def _pack_empty_14s2_with_one_escape(num_nt: int, num_rows: int, nt_id: int, row_id: int, kg: int, sc_true: int) -> bytes:
    import struct

    n_bm = (num_nt + 31) // 32
    def align64(v: int) -> int:
        return (v + 63) & ~63

    bm_off = align64(64)
    exp_off = align64(bm_off + n_bm * 4)
    ent_off = align64(exp_off + 2 * 4)
    val_off = align64(ent_off + 8)
    total = align64(val_off + 2)
    buf = bytearray(total)
    struct.pack_into(
        "<11I", buf, 0,
        0x32533431, 1, num_nt, num_rows, 1, 1,
        bm_off, exp_off, ent_off, val_off, total,
    )
    bm_word = struct.unpack_from("<I", buf, bm_off + (nt_id >> 5) * 4)[0]
    struct.pack_into("<I", buf, bm_off + (nt_id >> 5) * 4, bm_word | (1 << (nt_id & 31)))
    struct.pack_into("<2I", buf, exp_off, 0, 1)
    struct.pack_into("<2I", buf, ent_off, row_id, (1 << 24) | 0)
    struct.pack_into("<H", buf, val_off, ((sc_true & 0xFF) << 8) | (kg & 0xFF))
    return bytes(buf)


def test_p3_b2_tgmem_i8_w13_and_w2_gpu_parity() -> None:
    """Verify p3_w{13,2}_nax_b2_i8_{16,32,48,64} match B2 reference for base=119 & L39 W2 base=120."""
    import ctypes

    import numpy as np

    rng = np.random.default_rng(120)
    with tempfile.TemporaryDirectory(prefix="up1_p08_p3_") as tmpdir_s:
        tmpdir = Path(tmpdir_s)
        mlib = _build_metallib(
            _V41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal",
            tmpdir,
            [_V41_ROOT / "include", _V41_ROOT / "moe"],
        )
        dylib = _build_mm_dylib(
            _P3_PARITY_MM,
            "up1_p08_p3_parity",
            tmpdir,
            [_V41_ROOT / "include", _V41_ROOT / "moe"],
        )
        lib = ctypes.CDLL(str(dylib))
        fn = lib.up1_p08_run_p3_b2_i8_parity
        fn.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int32

        for is_w2, base_exp in ((0, 119), (1, 119), (1, 120)):
            nt_cnt = 80 if is_w2 else 72
            sup_cnt = 9 if is_w2 else 20
            x_cols = 2304 if is_w2 else 5120
            y_cols = 5120 if is_w2 else 2304
            w_tiles = rng.integers(0, 0xFFFFFFFF, size=(nt_cnt, sup_cnt, 2080), dtype=np.uint32)
            # Keep inline 2-bit scale words deterministic in [0..1] and row0 kg0 at s_bits=0
            w_tiles[:, :, :32] &= 0x55555555
            w_tiles[0, 0, 0] &= np.uint32(0xFFFFFFFC)
            # p3_w2_nax_b2_* and p3_w2_nax_b2_i8_* both honor base=120 (L39 W2);
            # sc_true=120 tests exact base=120 delta cancellation vs 2.0 * ref119!
            esc_sc = base_exp if base_exp == 120 else 0
            csr_i8 = _pack_empty_14s2_with_one_escape(nt_cnt, y_cols if is_w2 else 2 * y_cols, 0, 0, 0, esc_sc)
            csr_ref = _pack_empty_14s2_with_one_escape(nt_cnt, y_cols if is_w2 else 2 * y_cols, 0, 0, 0, 119 if base_exp == 120 else 0)
            for bid, bm in ((1, 16), (2, 32), (3, 48), (4, 64)):
                x_f32 = rng.uniform(-0.5, 0.5, size=(bm + 64, x_cols)).astype(np.float32)
                x_bf16 = (x_f32.view(np.uint32) >> 16).astype(np.uint16)
                rw = rng.uniform(0.1, 0.5, size=(bm,)).astype(np.float32)
                y_ref = np.zeros((bm, y_cols), dtype=np.uint16)
                y_i8 = np.zeros((bm, y_cols), dtype=np.uint16)
                err = ctypes.create_string_buffer(1024)
                rc = fn(
                    str(mlib).encode("utf-8"), bm, bid, is_w2, base_exp,
                    x_bf16.ctypes.data, w_tiles.ctypes.data, w_tiles.nbytes,
                    csr_i8, len(csr_i8), rw.ctypes.data,
                    y_ref.ctypes.data, y_i8.ctypes.data, err, len(err),
                )
                assert rc == 0, (
                    f"p3 is_w2={is_w2} base={base_exp} bm={bm} failed: {err.value.decode(errors='replace')}"
                )
                if base_exp == 120:
                    y_ref119 = np.zeros((bm, y_cols), dtype=np.uint16)
                    y_tmp = np.zeros((bm, y_cols), dtype=np.uint16)
                    rc2 = fn(
                        str(mlib).encode("utf-8"), bm, bid, is_w2, 119,
                        x_bf16.ctypes.data, w_tiles.ctypes.data, w_tiles.nbytes,
                        csr_ref, len(csr_ref), rw.ctypes.data,
                        y_ref119.ctypes.data, y_tmp.ctypes.data, err, len(err),
                    )
                    assert rc2 == 0, f"p3 base119 ref failed: {err.value.decode(errors='replace')}"
                    expected = 2.0 * _bf16_to_f32(y_ref119)
                    diff_nax = float(np.max(np.abs(_bf16_to_f32(y_ref) - expected)))
                    assert diff_nax <= 2e-2, f"p3_w2_nax_b2_{bm} base=120 max_abs={diff_nax}"
                else:
                    expected = _bf16_to_f32(y_ref)
                diff = float(np.max(np.abs(_bf16_to_f32(y_i8) - expected)))
                assert diff <= 2e-2, f"p3 is_w2={is_w2} base={base_exp} bm={bm} max_abs={diff}"


def test_p3_w2_mr4_b2_base120_gpu_parity() -> None:
    """Verify p3_w2_mr4_b2 honors c4_exp_base_w2=120 (L39 W2) and matches 2.0 * ref119."""
    import ctypes

    import numpy as np

    rng = np.random.default_rng(1200)
    nt_cnt, sup_cnt, x_cols, y_cols, bm = 80, 9, 2304, 5120, 4
    w_tiles = rng.integers(0, 0xFFFFFFFF, size=(nt_cnt, sup_cnt, 2080), dtype=np.uint32)
    w_tiles[:, :, :32] &= 0x55555555
    w_tiles[0, 0, 0] &= np.uint32(0xFFFFFFFC)
    csr_119 = _pack_empty_14s2_with_one_escape(nt_cnt, y_cols, 0, 0, 0, 119)
    csr_120 = _pack_empty_14s2_with_one_escape(nt_cnt, y_cols, 0, 0, 0, 120)
    x_f32 = rng.uniform(-0.5, 0.5, size=(bm + 64, x_cols)).astype(np.float32)
    x_bf16 = (x_f32.view(np.uint32) >> 16).astype(np.uint16)
    rw = rng.uniform(0.1, 0.5, size=(bm,)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="up1_p08_mr4_") as tmpdir_s:
        tmpdir = Path(tmpdir_s)
        mlib = _build_metallib(
            _V41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal",
            tmpdir,
            [_V41_ROOT / "include", _V41_ROOT / "moe"],
        )
        dylib = _build_mm_dylib(
            _P3_PARITY_MM,
            "up1_p08_p3_mr4_parity",
            tmpdir,
            [_V41_ROOT / "include", _V41_ROOT / "moe"],
        )
        lib = ctypes.CDLL(str(dylib))
        fn = lib.up1_p08_run_p3_b2_i8_parity
        fn.argtypes = [
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int32

        y119 = np.zeros((bm, y_cols), dtype=np.uint16)
        y120 = np.zeros((bm, y_cols), dtype=np.uint16)
        y_tmp = np.zeros((bm, y_cols), dtype=np.uint16)
        err = ctypes.create_string_buffer(1024)
        rc1 = fn(
            str(mlib).encode("utf-8"), bm, 0, 1, 119,
            x_bf16.ctypes.data, w_tiles.ctypes.data, w_tiles.nbytes,
            csr_119, len(csr_119), rw.ctypes.data,
            y119.ctypes.data, y_tmp.ctypes.data, err, len(err),
        )
        assert rc1 == 0, f"mr4 base=119 failed: {err.value.decode(errors='replace')}"
        rc2 = fn(
            str(mlib).encode("utf-8"), bm, 0, 1, 120,
            x_bf16.ctypes.data, w_tiles.ctypes.data, w_tiles.nbytes,
            csr_120, len(csr_120), rw.ctypes.data,
            y120.ctypes.data, y_tmp.ctypes.data, err, len(err),
        )
        assert rc2 == 0, f"mr4 base=120 failed: {err.value.decode(errors='replace')}"
        diff = float(np.max(np.abs(_bf16_to_f32(y120) - 2.0 * _bf16_to_f32(y119))))
        assert diff <= 2e-2, f"p3_w2_mr4_b2 base=120 vs 2.0*ref119 max_abs={diff}"
