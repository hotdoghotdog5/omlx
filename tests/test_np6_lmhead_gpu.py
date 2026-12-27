# SPDX-License-Identifier: MIT
"""Phase B live-silicon FIFO GPU parity & AGX3 zero-spill verification for Pillar NP-6.

Marked `@pytest.mark.gpu` (excluded from pure-CPU CI; executed ONLY via FIFO slot wrapped in:
  MTL_SHADER_VALIDATION=0 /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh np6-gpu -- \\
      /Users/omlx/dsp41-dspine/omlx-venv-085/bin/python -m pytest -v -m gpu tests/test_np6_lmhead_gpu.py)

Verifies on REAL DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp language_model.head.weight [129280, 5120]:
  1. p7_head_sz12_gemv_b{1..12}_argmax_lse (0 B spill, 0 argmax mismatches, exact LSE <= 1e-4)
  2. p7_head_sz12_argmax_lse_final fail-closed -INF (no NaN)
  3. p7_head_sz12_nax_inline_64x64_tail256 + bm128_8sg_2iter_dram (2-dispatch Wx=2 M=257..320)
  4. All 27 p7_t0_* kernels (incl. true top-4 merge, p7_t0_global_top32_merge,
     p7_t0_stage2_sz12_rescore32, p7_t0_cand32_argmax, p7_t0_margin_fail_sz12_block_max,
     p7_t0_margin_fail_sz12_row_reduce) with tau=2.0 indirect fail-closed fallback
  5. v41_p1_final_hc_pre_rmsnorm & v41_p1_rmsnorm_bf16 prologue zero-pad +
     v41_p1_logits_row_argmax_lse_fp32 out_max_ptr (finite + -INF)
  6. p9_draft_head_int4b_{g32,g64,g128}_gemv & p9_draft_head_argmax_lse_final parity
  7. Live MTLBinaryArchive AGX3 stack_bytes == 0 across promoted kernels (len(meta) > 0)
     and vm_stat pageouts_delta == 0, swapouts_delta == 0.
"""

from __future__ import annotations

import ctypes
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
REAL_CKPT = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")


def _vm_stat_counters() -> tuple[int, int, float]:
    vm_stat_bin = shutil.which("vm_stat") or "/usr/bin/vm_stat"
    txt = subprocess.check_output([vm_stat_bin], text=True)

    ps_m = re.search(r"page size of (\d+) bytes", txt)
    assert ps_m is not None, "Missing vm_stat page size"
    page_size = int(ps_m.group(1))

    def _grab(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", txt)
        assert m is not None, f"Missing vm_stat counter: {label}"
        return int(m.group(1))

    comp_gib = (_grab("Pages occupied by compressor") * page_size) / float(1024**3)
    return _grab("Pageouts"), _grab("Swapouts"), comp_gib


def _assert_vm_stat_safe(before: tuple[int, int, float], after: tuple[int, int, float]) -> None:
    po0, so0, comp0 = before
    po1, so1, comp1 = after
    assert po1 - po0 == 0, f"Unexpected pageouts delta: {po1 - po0}"
    assert so1 - so0 == 0, f"Unexpected swapouts delta: {so1 - so0}"
    assert comp1 <= 16.0, f"Compressor occupied too high: {comp1:.3f} GiB > 16.0 GiB"
    assert (comp1 - comp0) <= 2.0, (
        f"Compressor delta too high: {comp1 - comp0:.3f} GiB > 2.0 GiB (before={comp0:.3f}, after={comp1:.3f})"
    )


def _load_real_head_bf16_u16() -> np.ndarray:
    idx_path = REAL_CKPT / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text())["weight_map"]
    shard_path = REAL_CKPT / wmap["language_model.head.weight"]
    with shard_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr["language_model.head.weight"]
        start = 8 + hdr_len + int(meta["data_offsets"][0])
        end = 8 + hdr_len + int(meta["data_offsets"][1])
        f.seek(start)
        raw = f.read(end - start)
    return np.frombuffer(raw, dtype=np.uint16).reshape(tuple(meta["shape"])).copy()


def _bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    u = u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))
    return (u >> 16).astype(np.uint16)


def test_np6_live_gpu_sz12_gemv_b1_12_and_t0_k32_real_head():
    """Live M5 Ultra verification of streaming gemv_b{1..12}_argmax_lse & T=0 K=32 shortlist."""
    from omlx.patches.deepseek_v41.head import _get_native_p7

    vm0 = _vm_stat_counters()
    lib, ctx = _get_native_p7()
    lib.v41_p7_head_create.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_int,
    ]
    lib.v41_p7_head_create.restype = ctypes.c_void_p
    lib.v41_p7_head_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_destroy.restype = None
    lib.v41_p7_head_fused_argmax_lse.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v41_p7_head_fused_argmax_lse.restype = ctypes.c_int
    lib.v41_p7_t0_shortlist_create.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.v41_p7_t0_shortlist_create.restype = ctypes.c_void_p
    lib.v41_p7_t0_shortlist_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_t0_shortlist_destroy.restype = None
    lib.v41_p7_head_t0_k32_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v41_p7_head_t0_k32_forward.restype = ctypes.c_int

    w_u16 = _load_real_head_bf16_u16()
    n_rows, k_cols = w_u16.shape
    assert (n_rows, k_cols) == (129280, 5120)
    w_f32 = _bf16_u16_to_f32(w_u16)

    rng = np.random.default_rng(1214)
    h_sz = lib.v41_p7_head_create(ctx, w_u16.ctypes.data, n_rows, k_cols, ctypes.c_uint8(112), 1)
    assert h_sz
    try:
        # 1. Exact streaming p7_head_sz12_gemv_b{1..12}_argmax_lse & p7_head_sz12_argmax_lse_final
        for b in (1, 2, 4, 8, 9, 12, 16):
            x_u16 = _f32_to_bf16_u16(rng.standard_normal((b, k_cols)).astype(np.float32) * 0.25)
            ref = _bf16_u16_to_f32(x_u16) @ w_f32.T
            ref_tok = np.argmax(ref, axis=1).astype(np.uint32)
            ref_max = ref[np.arange(b), ref_tok].astype(np.float32)
            ref_lse = (ref_max + np.log(np.sum(np.exp(ref - ref_max[:, None]), axis=1))).astype(np.float32)

            out_tok = np.zeros((b,), dtype=np.uint32)
            out_max = np.zeros((b,), dtype=np.float32)
            out_lse = np.zeros((b,), dtype=np.float32)
            ms = ctypes.c_double(0.0)
            rc = lib.v41_p7_head_fused_argmax_lse(
                ctx, h_sz, x_u16.ctypes.data, b, 0,
                out_tok.ctypes.data, out_max.ctypes.data, out_lse.ctypes.data, ctypes.byref(ms),
            )
            assert rc == 0, f"fused argmax+lse failed for B={b}: rc={rc}"
            np.testing.assert_array_equal(out_tok, ref_tok)
            np.testing.assert_allclose(out_max, ref_max, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(out_lse, ref_lse, rtol=1e-4, atol=1e-4)

        # 2. T=0 K=32 shortlist + indirect fail-closed fallback (g32 M<=64, g64, g128 M=1..256)
        assert lib.v41_p7_t0_shortlist_create(ctx, w_u16.ctypes.data, n_rows, 256, 128) in (0, None)
        for gs, batches in ((128, (1, 8, 32, 64, 128, 192, 256)), (64, (1, 16, 192, 256)), (32, (1, 16, 64))):
            h_t0 = lib.v41_p7_t0_shortlist_create(ctx, w_u16.ctypes.data, n_rows, k_cols, gs)
            assert h_t0
            try:
                for b in batches:
                    x_u16 = _f32_to_bf16_u16(rng.standard_normal((b, k_cols)).astype(np.float32) * 0.25)
                    # Force row 0 to exact zeros so margin=0 triggers indirect fail-closed SZ12!
                    x_u16[0] = 0
                    ref = _bf16_u16_to_f32(x_u16) @ w_f32.T
                    ref_tok = np.argmax(ref, axis=1).astype(np.uint32)
                    ref_max = ref[np.arange(b), ref_tok].astype(np.float32)

                    out_tok = np.zeros((b,), dtype=np.uint32)
                    out_max = np.zeros((b,), dtype=np.float32)
                    out_fail = np.zeros((b,), dtype=np.uint32)
                    ms = ctypes.c_double(0.0)
                    rc = lib.v41_p7_head_t0_k32_forward(
                        ctx, h_sz, h_t0, x_u16.ctypes.data, b, 2.0,
                        out_tok.ctypes.data, out_max.ctypes.data, out_fail.ctypes.data, ctypes.byref(ms),
                    )
                    assert rc == 0, f"t0_k32 failed gs={gs} B={b}: rc={rc}"
                    assert out_fail[0] == 1, f"flat zero row must fail closed (gs={gs} B={b})"
                    np.testing.assert_array_equal(out_tok, ref_tok)
                    np.testing.assert_allclose(out_max, ref_max, rtol=1e-4, atol=1e-4)

                # Confirm fail-closed rejection of invalid tau (negative, NaN, Inf)
                x1 = np.zeros((1, k_cols), dtype=np.uint16)
                t1 = np.zeros((1,), dtype=np.uint32)
                m1 = np.zeros((1,), dtype=np.float32)
                for bad_tau in (-1.0, math.nan, math.inf):
                    assert lib.v41_p7_head_t0_k32_forward(
                        ctx, h_sz, h_t0, x1.ctypes.data, 1, bad_tau,
                        t1.ctypes.data, m1.ctypes.data, None, None,
                    ) != 0

                # Confirm pruned g32 M > 64 is rejected cleanly
                if gs == 32:
                    x65 = np.zeros((65, k_cols), dtype=np.uint16)
                    tok65 = np.zeros((65,), dtype=np.uint32)
                    max65 = np.zeros((65,), dtype=np.float32)
                    assert lib.v41_p7_head_t0_k32_forward(
                        ctx, h_sz, h_t0, x65.ctypes.data, 65, 2.0,
                        tok65.ctypes.data, max65.ctypes.data, None, None,
                    ) != 0
            finally:
                lib.v41_p7_t0_shortlist_destroy(h_t0)
    finally:
        lib.v41_p7_head_destroy(h_sz)

    _assert_vm_stat_safe(vm0, _vm_stat_counters())


def test_np6_live_gpu_m257_320_wx2_p1_p7_p9_and_agx3():
    """Live M5 Ultra check of 2-dispatch Wx=2 (M=257..320), p1/p7/p9 fail-closed, & AGX3 0-spill."""
    from omlx.patches.deepseek_v41.head import _get_native_p7

    vm0 = _vm_stat_counters()
    lib, ctx = _get_native_p7()
    lib.v41_p7_head_create.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8, ctypes.c_int,
    ]
    lib.v41_p7_head_create.restype = ctypes.c_void_p
    lib.v41_p7_head_destroy.argtypes = [ctypes.c_void_p]
    lib.v41_p7_head_destroy.restype = None
    lib.v41_p7_head_forward.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.v41_p7_head_forward.restype = ctypes.c_int

    # 1. Real head [129280, 5120] M=257, 288, 320 via 2-dispatch Wx=2 (bm128_8sg_2iter_dram + nax_inline_64x64_tail256)
    w_u16 = _load_real_head_bf16_u16()
    n_rows, k_cols = w_u16.shape
    w_f32 = _bf16_u16_to_f32(w_u16)
    rng = np.random.default_rng(2026)
    h_sz = lib.v41_p7_head_create(ctx, w_u16.ctypes.data, n_rows, k_cols, ctypes.c_uint8(112), 1)
    assert h_sz
    try:
        for b in (257, 288, 320):
            x_u16 = _f32_to_bf16_u16(rng.standard_normal((b, k_cols)).astype(np.float32) * 0.25)
            y_out = np.empty((b, n_rows), dtype=np.float32)
            ms = ctypes.c_double(0.0)
            rc = lib.v41_p7_head_forward(ctx, h_sz, x_u16.ctypes.data, b, y_out.ctypes.data, ctypes.byref(ms))
            assert rc == 0, f"v41_p7_head_forward failed B={b}: rc={rc}"
            ref_tail = _bf16_u16_to_f32(x_u16[256:]) @ w_f32.T
            np.testing.assert_allclose(y_out[256:], ref_tail, rtol=1e-4, atol=1e-3)
            ref_head = _bf16_u16_to_f32(x_u16[:4]) @ w_f32.T
            np.testing.assert_allclose(y_out[:4], ref_head, rtol=1e-4, atol=1e-3)
    finally:
        lib.v41_p7_head_destroy(h_sz)

    # 2. Live GPU check of p1 prologue/out_max_ptr, p7 argmax_lse_final -INF, p9 int4b heads, & AGX3 0-spill
    mm_src = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "splitzip12_pack.h"
#include "dspark_pack.h"

struct V41FinalNormArgs {
    uint64_t h4_ptr, pre_ptr, norm_w_ptr, emit_map_ptr, out_ptr;
    uint32_t M_out, D; float norm_eps; uint32_t M_pad;
};
struct V41RmsNormBf16Args {
    uint64_t in_ptr, weight_ptr, out_ptr, count_ptr;
    uint32_t M, D; float eps; uint32_t M_pad;
};
struct V41LogitsRowArgmaxLseArgs {
    uint64_t logits_ptr, out_argmax_ptr, out_max_ptr, out_lse_ptr;
    uint32_t M, V; float inv_temp, _pad;
};

static uint16_t rd16(const uint8_t* p) { uint16_t v = 0; std::memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t* p) { uint32_t v = 0; std::memcpy(&v, p, 4); return v; }
static int32_t  rdi32(const uint8_t* p) { int32_t v = 0; std::memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t* p) { uint64_t v = 0; std::memcpy(&v, p, 8); return v; }

static bool inspect_agx3_zero_spill(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* fn_name, const std::string& bin_path) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    assert(fn != nil);
    MTLBinaryArchiveDescriptor* bad = [MTLBinaryArchiveDescriptor new];
    id<MTLBinaryArchive> ba = [dev newBinaryArchiveWithDescriptor:bad error:&err];
    assert(ba != nil && err == nil);
    MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = fn;
    assert([ba addComputePipelineFunctionsWithDescriptor:pd error:&err] && err == nil);
    NSURL* url = [NSURL fileURLWithPath:@(bin_path.c_str())];
    assert([ba serializeToURL:url error:&err] && err == nil);

    std::ifstream ifs(bin_path, std::ios::binary | std::ios::ate);
    assert(ifs.good());
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> b(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(b.data()), sz);

    const uint8_t* meta = nullptr;
    size_t meta_sz = 0;
    for (size_t pos = 0; pos + 4 <= b.size() && meta == nullptr; pos += 4) {
        if (b[pos] == 0xCFu && b[pos + 1] == 0xFAu && b[pos + 2] == 0xEDu && b[pos + 3] == 0xFEu) {
            const uint8_t* in = b.data() + pos;
            const size_t rem = b.size() - pos;
            if (rem < 32) continue;
            const uint32_t ncmds = std::min<uint32_t>(rd32(in + 16), 64u);
            size_t off = 32;
            for (uint32_t c = 0; c < ncmds && off + 8 <= rem; ++c) {
                const uint32_t cmd = rd32(in + off);
                const uint32_t csz = rd32(in + off + 4);
                if (csz < 8 || off + csz > rem) break;
                if (cmd == 0x19u && off + 72 <= rem) {
                    const uint32_t ns = std::min<uint32_t>(rd32(in + off + 64), 64u);
                    size_t soff = off + 72;
                    for (uint32_t s = 0; s < ns && soff + 80 <= rem; ++s) {
                        char sseg[17]{};
                        std::memcpy(sseg, in + soff + 16, 16);
                        const uint64_t ssz = rd64(in + soff + 40);
                        const uint32_t foff = rd32(in + soff + 48);
                        if (std::strcmp(sseg, "__GPU_METADATA") == 0 && ssz >= 16 && uint64_t(foff) + ssz <= rem) {
                            meta = in + foff;
                            meta_sz = size_t(ssz);
                            break;
                        }
                        soff += 80;
                    }
                }
                off += csz;
            }
        }
    }
    assert(meta != nullptr && meta_sz >= 16);
    const uint32_t root = rd32(meta);
    assert(uint64_t(root) + 12ULL <= meta_sz);
    const uint32_t tpos_rel = rd32(meta + root + 8u);
    assert(uint64_t(root) + 8ULL + uint64_t(tpos_rel) + 4ULL <= meta_sz);
    const size_t tpos = size_t(root) + 8u + size_t(tpos_rel);
    const int64_t vt_signed = int64_t(tpos) - int64_t(rdi32(meta + tpos));
    assert(vt_signed >= 0 && uint64_t(vt_signed) + 4ULL <= meta_sz);
    const size_t vt = size_t(vt_signed);
    const uint16_t vlen = rd16(meta + vt);
    assert(vlen >= 4u && uint64_t(vt) + uint64_t(vlen) <= meta_sz);
    const uint32_t nf = uint32_t((vlen - 4u) / 2u);
    auto fu32 = [&](uint32_t fi) -> uint32_t {
        if (fi >= nf || uint64_t(vt) + 4ULL + 2ULL * uint64_t(fi) + 2ULL > meta_sz) return 0u;
        const uint16_t fo = rd16(meta + vt + 4 + 2 * size_t(fi));
        if (fo == 0u || uint64_t(tpos) + uint64_t(fo) + 4ULL > meta_sz) return 0u;
        return rd32(meta + tpos + fo);
    };
    const uint32_t stack_bytes = std::max(fu32(14u), fu32(41u));
    if (stack_bytes != 0u) {
        std::fprintf(stderr, "AGX3 SPILL %s: stack_bytes=%u\n", [fn_name UTF8String], stack_bytes);
        return false;
    }
    return true;
}

static id<MTLComputePipelineState> mk_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    assert(fn != nil);
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    assert(pso != nil && err == nil);
    return pso;
}

int main(int argc, char** argv) {
    assert(argc == 5);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev != nil);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib_p1 = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
        assert(lib_p1 != nil && err == nil);
        id<MTLLibrary> lib_p7 = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&err];
        assert(lib_p7 != nil && err == nil);
        id<MTLLibrary> lib_p9 = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[3])] error:&err];
        assert(lib_p9 != nil && err == nil);
        const std::string bin_dir = argv[4];

        // AGX3 0-spill check across ALL promoted NP-6 kernels (asserts non-empty metadata!)
        size_t agx_checked = 0;
        for (NSString* kn in @[
            @"v41_p1_final_hc_pre_rmsnorm", @"v41_p1_rmsnorm_bf16", @"v41_p1_logits_row_argmax_lse_fp32"
        ]) {
            assert(inspect_agx3_zero_spill(dev, lib_p1, kn, bin_dir + "/" + std::string([kn UTF8String]) + ".bin"));
            ++agx_checked;
        }
        for (NSString* kn in @[
            @"p7_head_sz12_nax_inline_64x64_tail256", @"p7_head_sz12_bm128_8sg_2iter_dram",
            @"p7_head_sz12_argmax_lse_final",
            @"p7_head_sz12_gemv_b1_argmax_lse", @"p7_head_sz12_gemv_b2_argmax_lse",
            @"p7_head_sz12_gemv_b3_argmax_lse", @"p7_head_sz12_gemv_b4_argmax_lse",
            @"p7_head_sz12_gemv_b5_argmax_lse", @"p7_head_sz12_gemv_b6_argmax_lse",
            @"p7_head_sz12_gemv_b7_argmax_lse", @"p7_head_sz12_gemv_b8_argmax_lse",
            @"p7_head_sz12_gemv_b9_argmax_lse", @"p7_head_sz12_gemv_b10_argmax_lse",
            @"p7_head_sz12_gemv_b11_argmax_lse", @"p7_head_sz12_gemv_b12_argmax_lse",
            @"p7_t0_quant_act_i8_g32", @"p7_t0_quant_act_i8_g64", @"p7_t0_quant_act_i8_g128",
            @"p7_t0_sum_act_fp16_g32", @"p7_t0_sum_act_fp16_g64", @"p7_t0_sum_act_fp16_g128",
            @"p7_t0_q4_gemv_b1_g128", @"p7_t0_q4_gemv_b1_g64", @"p7_t0_q4_gemv_b1_g32",
            @"p7_t0_bf16_i4b_bm16_bn128_g128", @"p7_t0_bf16_i4b_bm16_bn128_g64", @"p7_t0_bf16_i4b_bm16_bn128_g32",
            @"p7_t0_bm32_g128_mc1", @"p7_t0_bm32_g64_mc1", @"p7_t0_bm32_g32_mc1",
            @"p7_t0_bm64_g128_mc1", @"p7_t0_bm64_g128_mc2_seq", @"p7_t0_bm64_g128_mc3_seq",
            @"p7_t0_bm64_g64_mc1", @"p7_t0_bm64_g64_mc2_seq", @"p7_t0_bm64_g64_mc3_seq",
            @"p7_t0_bm64_g32_mc1",
            @"p7_t0_global_top32_merge", @"p7_t0_stage2_sz12_rescore32",
            @"p7_t0_cand32_argmax", @"p7_t0_margin_fail_sz12_block_max", @"p7_t0_margin_fail_sz12_row_reduce"
        ]) {
            assert(inspect_agx3_zero_spill(dev, lib_p7, kn, bin_dir + "/" + std::string([kn UTF8String]) + ".bin"));
            ++agx_checked;
        }
        for (NSString* kn in @[
            @"p9_draft_head_int4b_g32_gemv", @"p9_draft_head_int4b_g64_gemv",
            @"p9_draft_head_int4b_g128_gemv", @"p9_draft_head_argmax_lse_final"
        ]) {
            assert(inspect_agx3_zero_spill(dev, lib_p9, kn, bin_dir + "/" + std::string([kn UTF8String]) + ".bin"));
            ++agx_checked;
        }
        assert(agx_checked > 0);

        auto p_fn = mk_pso(dev, lib_p1, @"v41_p1_final_hc_pre_rmsnorm");
        auto p_rn = mk_pso(dev, lib_p1, @"v41_p1_rmsnorm_bf16");
        auto p_la = mk_pso(dev, lib_p1, @"v41_p1_logits_row_argmax_lse_fp32");
        auto p_p7_fin = mk_pso(dev, lib_p7, @"p7_head_sz12_argmax_lse_final");

        const uint32_t D = 64u, M_out = 2u, M_pad = 16u, V = 128u;
        id<MTLBuffer> b_h4 = [dev newBufferWithLength:M_out * 4u * D * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pre = [dev newBufferWithLength:M_out * 4u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nw = [dev newBufferWithLength:D * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out_fn = [dev newBufferWithLength:M_pad * D * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out_rn = [dev newBufferWithLength:M_pad * D * 2u options:MTLResourceStorageModeShared];
        std::memset(b_out_fn.contents, 0x7F, b_out_fn.length);
        std::memset(b_out_rn.contents, 0x7F, b_out_rn.length);
        std::memset(b_h4.contents, 0, b_h4.length);
        std::memset(b_pre.contents, 0, b_pre.length);
        std::memset(b_nw.contents, 0, b_nw.length);

        id<MTLBuffer> b_log = [dev newBufferWithLength:2u * V * 4u options:MTLResourceStorageModeShared];
        auto* lp = static_cast<float*>(b_log.contents);
        for (uint32_t i = 0u; i < V; ++i) {
            lp[i] = float(i) * 0.1f;
            lp[V + i] = -INFINITY;
        }
        id<MTLBuffer> b_arg = [dev newBufferWithLength:8u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_max = [dev newBufferWithLength:8u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lse = [dev newBufferWithLength:8u options:MTLResourceStorageModeShared];

        // Fail-closed -INF check on p7_head_sz12_argmax_lse_final (1 row, 4 blocks all -INFINITY)
        float ninf_bv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint32_t ninf_bi[4] = {0u, 1u, 2u, 3u};
        float ninf_se[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        id<MTLBuffer> b_nbv = [dev newBufferWithBytes:ninf_bv length:sizeof(ninf_bv) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nbi = [dev newBufferWithBytes:ninf_bi length:sizeof(ninf_bi) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nse = [dev newBufferWithBytes:ninf_se length:sizeof(ninf_se) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ntok = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nmax = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_nlse = [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
        uint32_t p7_fin_p[8] = {1u, 1u, 256u, 64u, 112u, 4u, 0u, 0u};
        id<MTLBuffer> b_nfp = [dev newBufferWithBytes:p7_fin_p length:sizeof(p7_fin_p) options:MTLResourceStorageModeShared];

        V41FinalNormArgs fna{b_h4.gpuAddress, b_pre.gpuAddress, b_nw.gpuAddress, 0ULL, b_out_fn.gpuAddress, M_out, D, 1e-6f, M_pad};
        V41RmsNormBf16Args rna{b_out_fn.gpuAddress, b_nw.gpuAddress, b_out_rn.gpuAddress, 0ULL, M_out, D, 1e-6f, M_pad};
        V41LogitsRowArgmaxLseArgs la{b_log.gpuAddress, b_arg.gpuAddress, b_max.gpuAddress, b_lse.gpuAddress, 2u, V, 1.0f, 0u};

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_fn];
        [enc setBytes:&fna length:sizeof(fna) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_rn];
        [enc setBytes:&rna length:sizeof(rna) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_la];
        [enc setBytes:&la length:sizeof(la) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_p7_fin];
        [enc setBuffer:b_nbv offset:0 atIndex:0];
        [enc setBuffer:b_nbi offset:0 atIndex:1];
        [enc setBuffer:b_nse offset:0 atIndex:2];
        [enc setBuffer:b_ntok offset:0 atIndex:3];
        [enc setBuffer:b_nmax offset:0 atIndex:4];
        [enc setBuffer:b_nlse offset:0 atIndex:5];
        [enc setBuffer:b_nfp offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.error == nil);

        auto* fn_u16 = static_cast<const uint16_t*>(b_out_fn.contents);
        auto* rn_u16 = static_cast<const uint16_t*>(b_out_rn.contents);
        for (uint32_t i = M_out * D; i < M_pad * D; ++i) {
            assert(fn_u16[i] == 0u);
            assert(rn_u16[i] == 0u);
        }
        auto* op_arg = static_cast<const int32_t*>(b_arg.contents);
        auto* op_max = static_cast<const float*>(b_max.contents);
        auto* op_lse = static_cast<const float*>(b_lse.contents);
        assert(op_arg[0] == int32_t(V - 1u));
        assert(std::fabs(op_max[0] - float(V - 1u) * 0.1f) < 1e-4f);
        assert(std::isfinite(op_lse[0]));
        assert(!std::isfinite(op_max[1]) && op_max[1] < 0.0f);
        assert(!std::isfinite(op_lse[1]) && op_lse[1] < 0.0f);
        const float p7_nm = *static_cast<const float*>(b_nmax.contents);
        const float p7_nl = *static_cast<const float*>(b_nlse.contents);
        assert(!std::isnan(p7_nm) && !std::isfinite(p7_nm) && p7_nm < 0.0f);
        assert(!std::isnan(p7_nl) && !std::isfinite(p7_nl) && p7_nl < 0.0f);

        // 3. p9_draft_head_int4b_{g32,g64,g128}_gemv + p9_draft_head_argmax_lse_final
        auto p_p9_fin = mk_pso(dev, lib_p9, @"p9_draft_head_argmax_lse_final");
        const uint32_t Np = 128u, Kp = 256u, Mp = 4u;
        std::vector<uint16_t> w_bf(size_t(Np) * Kp, 0x3F80u);
        std::vector<uint16_t> x_bf(size_t(16u) * Kp, 0u);
        for (uint32_t r = 0u; r < Mp; ++r)
            for (uint32_t k = 0u; k < Kp; ++k)
                x_bf[size_t(r) * Kp + k] = 0x3F80u;
        id<MTLBuffer> bx = [dev newBufferWithBytes:x_bf.data() length:x_bf.size() * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bl = [dev newBufferWithLength:Mp * Np * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv = [dev newBufferWithLength:Mp * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bi = [dev newBufferWithLength:Mp * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:Mp * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba = [dev newBufferWithLength:Mp * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:Mp * 4u options:MTLResourceStorageModeShared];
        for (uint32_t gs : {32u, 64u, 128u}) {
            auto pk = omlx::v41::codecs::pack_int4b_shortlist_bf16(w_bf.data(), Np, Kp, gs, 1u);
            id<MTLBuffer> bw = [dev newBufferWithBytes:pk.w_int4b.data() length:pk.w_int4b.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsw = [dev newBufferWithBytes:pk.sw_kmaj.data() length:pk.sw_kmaj.size() * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bbw = [dev newBufferWithBytes:pk.bw_kmaj.data() length:pk.bw_kmaj.size() * 2u options:MTLResourceStorageModeShared];
            NSString* kn = [NSString stringWithFormat:@"p9_draft_head_int4b_g%u_gemv", gs];
            auto p_g = mk_pso(dev, lib_p9, kn);
            P9DraftHeadParams dp{Mp, Np, Kp, Np / 128u, 1u, 0u, 0u, 0u};
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
            [e2 setComputePipelineState:p_g];
            [e2 setBuffer:bx offset:0 atIndex:0];
            [e2 setBuffer:bw offset:0 atIndex:1];
            [e2 setBuffer:bsw offset:0 atIndex:2];
            [e2 setBuffer:bbw offset:0 atIndex:3];
            [e2 setBuffer:bl offset:0 atIndex:4];
            [e2 setBuffer:bv offset:0 atIndex:5];
            [e2 setBuffer:bi offset:0 atIndex:6];
            [e2 setBuffer:bs offset:0 atIndex:7];
            [e2 setBytes:&dp length:sizeof(dp) atIndex:8];
            [e2 dispatchThreadgroups:MTLSizeMake(dp.n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e2 setComputePipelineState:p_p9_fin];
            [e2 setBuffer:bv offset:0 atIndex:0];
            [e2 setBuffer:bi offset:0 atIndex:1];
            [e2 setBuffer:bs offset:0 atIndex:2];
            [e2 setBuffer:ba offset:0 atIndex:3];
            [e2 setBuffer:bo offset:0 atIndex:4];
            [e2 setBytes:&dp length:sizeof(dp) atIndex:5];
            [e2 dispatchThreadgroups:MTLSizeMake(Mp, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            assert(cb2.error == nil);
            auto* lo = static_cast<const float*>(bo.contents);
            auto* ao = static_cast<const int32_t*>(ba.contents);
            auto* ll = static_cast<const float*>(bl.contents);
            const float exp_lse = float(Kp) + std::log(float(Np));
            for (uint32_t r = 0u; r < Mp; ++r) {
                assert(ao[r] == 0);
                assert(std::fabs(ll[size_t(r) * Np] - float(Kp)) < 1e-2f);
                assert(std::isfinite(lo[r]) && std::fabs(lo[r] - exp_lse) < 1e-2f);
            }
        }
    }
    return 0;
}
"""
    metal_bin = shutil.which("metal")
    if not metal_bin:
        candidates = sorted(
            Path("/private/var/run/com.apple.security.cryptexd/mnt").glob(
                "*/Metal.xctoolchain/usr/bin/metal"
            )
        )
        assert candidates, "Cryptex Metal 4.1 toolchain not found"
        metal_bin = str(candidates[0])
    metallib_bin = str(Path(metal_bin).with_name("metallib"))
    clangxx = shutil.which("clang++")
    assert clangxx is not None
    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"
    shaders = NATIVE_ROOT / "shaders"
    inc = NATIVE_ROOT / "include"

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for sname in ("p1_barriers_common", "p7_head_embed_engram", "p9_dspark_q4_mtp"):
            air = tdir / f"{sname}.air"
            mlib = tdir / f"{sname}.metallib"
            subprocess.run(
                [metal_bin, "-isysroot", sdk, f"-I{shaders}", f"-I{inc}", "-std=metal4.1",
                 "-fmetal-math-mode=safe", "-mmacos-version-min=27.0", "-Wall", "-Wextra", "-Werror",
                 "-c", str(shaders / f"{sname}.metal"), "-o", str(air)],
                check=True,
            )
            subprocess.run([metallib_bin, str(air), "-o", str(mlib)], check=True)
        mm_p = tdir / "check_p1_p7_p9.mm"
        bin_p = tdir / "check_p1_p7_p9"
        bin_dir = tdir / "agx3_bins"
        bin_dir.mkdir()
        mm_p.write_text(mm_src)
        subprocess.run(
            [clangxx, "-std=c++20", "-O2", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
             "-isysroot", sdk, f"-I{NATIVE_ROOT / 'codecs'}", f"-I{NATIVE_ROOT / 'dspark'}",
             f"-I{inc}", str(NATIVE_ROOT / "codecs" / "splitzip12_pack.cpp"), str(mm_p),
             "-framework", "Foundation", "-framework", "Metal", "-o", str(bin_p)],
            check=True,
        )
        subprocess.run(
            [
                str(bin_p),
                str(tdir / "p1_barriers_common.metallib"),
                str(tdir / "p7_head_embed_engram.metallib"),
                str(tdir / "p9_dspark_q4_mtp.metallib"),
                str(bin_dir),
            ],
            check=True,
        )

    _assert_vm_stat_safe(vm0, _vm_stat_counters())
