# SPDX-License-Identifier: MIT
"""UP1-P03 GPU A/B & parity test suite (M5 Ultra Metal 4.1 — FIFO-gated).

Tests live silicon correctness & A/B parity for:
  1. `p4` `DenseMxfp8Dispatcher` Metal 4.1 compile + die-optimal `G_N*` policy
     (`wo_a=0`, `wq_a=14/28`, `wo_b=10/16`, `sh_w13=12`, `engram=10`, `wq_b=16`).
  2. `pad_lm_head_b` across all 256 batch sizes (1x weight read contract).
  3. `p6 V3_SHORT` `kP6FlagDiePairBitSwap` bit-exact GPU parity vs baseline across
     odd and even sequence lengths (`L in {1, 3, 5, 16, 17, 64}`).

Execute ONLY via `.fifo_queue/pending/` under 3-way hardware mutex.
"""

from __future__ import annotations

import pathlib
import subprocess
import tempfile

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


_GPU_HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "dense/dense_mxfp8_dispatch.h"
#include "csa2/csa2_w0p2v3_dispatch.h"
#include "codecs/head_embed_engram_dispatch.h"

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::fprintf(stderr, "Usage: %s <native_root>\n", argv[0]);
            return 2;
        }
        const std::string root(argv[1]);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "FATAL: no Metal device\n");
            return 3;
        }

        // 1. P4 Metal 4.1 compile + die-optimal G_N* checks
        {
            omlx::v41::p4::DenseMxfp8Dispatcher disp;
            std::string err;
            const bool ok = disp.initialize(
                dev,
                root + "/include/v41_metal41_abi.h",
                root + "/dense/dense_mxfp8_dispatch.h",
                root + "/shaders/p4_dense_mxfp8_nax.metal",
                &err);
            if (!ok) {
                std::fprintf(stderr, "FATAL: P4 init failed: %s\n", err.c_str());
                return 4;
            }
            for (uint32_t m : {1u, 37u, 64u, 193u, 512u}) {
                const auto plan = omlx::v41::p4::select_dense_regime(
                    omlx::v41::p4::DenseOpKind::kWoAActQuant, m, 8192u, 4096u);
                if (plan.swizzle_g != omlx::v41::p4::kP4SwizzleNone) {
                    std::fprintf(stderr, "FAIL: wo_a M=%u expected G=0, got %u\n", m, plan.swizzle_g);
                    return 5;
                }
            }
            const auto check_g = [&](omlx::v41::p4::DenseOpKind op, uint32_t N, uint32_t K,
                                     uint32_t want0, uint32_t want1) {
                const auto p = omlx::v41::p4::select_dense_regime(op, 512u, N, K);
                if (p.swizzle_g != want0 && p.swizzle_g != want1) {
                    std::fprintf(stderr, "FAIL: op=%u got G=%u (want %u or %u)\n",
                                 static_cast<unsigned>(op), p.swizzle_g, want0, want1);
                    return false;
                }
                return true;
            };
            if (!check_g(omlx::v41::p4::DenseOpKind::kWqAWkv, 1792u, 5120u, 14u, 28u) ||
                !check_g(omlx::v41::p4::DenseOpKind::kWoB, 5120u, 8192u, 10u, 16u) ||
                !check_g(omlx::v41::p4::DenseOpKind::kSharedW13SwiGLU, 4608u, 5120u, 12u, 12u) ||
                !check_g(omlx::v41::p4::DenseOpKind::kEngramWkv, 25600u, 6144u, 10u, 10u) ||
                !check_g(omlx::v41::p4::DenseOpKind::kWqBRope, 32768u, 1280u, 16u, 16u)) {
                return 6;
            }
        }

        // 2. Verify pad_lm_head_b contract across all 256 batch sizes
        for (uint32_t b = 1u; b <= 256u; ++b) {
            const uint32_t bp = omlx::v41::codecs::pad_lm_head_b(b);
            if (bp < b || (b > 32u && (bp % 64u) != 0u)) {
                std::fprintf(stderr, "FAIL: pad_lm_head_b(%u)=%u\n", b, bp);
                return 7;
            }
        }

        // 3. P6 V3_SHORT odd-L safe bit-swap bit-exact GPU A/B parity
        {
            omlx::v41::csa2::Csa2W0P2v3Dispatcher p6;
            auto rep = p6.initialize(dev, root + "/shaders/p6_csa2_w0p2v3.metal");
            if (!rep.ok) {
                std::fprintf(stderr, "FATAL: P6 init failed: %s\n", rep.error.c_str());
                return 8;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            constexpr uint32_t H = 64u, D = 512u, W = 128u;
            for (uint32_t L : {1u, 3u, 5u, 16u, 17u, 64u}) {
                const uint32_t NS = W + L;
                const size_t q_elems = size_t(L) * H * D;
                const size_t kv_elems = size_t(NS) * D;
                const size_t out_elems = size_t(H) * L * D;

                id<MTLBuffer> bQ = [dev newBufferWithLength:q_elems * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bWin = [dev newBufferWithLength:size_t(NS) * 528u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPool = [dev newBufferWithLength:288u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bScrLoc = [dev newBufferWithLength:kv_elems * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bScrPool = [dev newBufferWithLength:D * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bTopk = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSinks = [dev newBufferWithLength:H * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bCos = [dev newBufferWithLength:std::max<size_t>(NS, 64u) * 32 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSin = [dev newBufferWithLength:std::max<size_t>(NS, 64u) * 32 * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOut0 = [dev newBufferWithLength:out_elems * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bOut1 = [dev newBufferWithLength:out_elems * 2 options:MTLResourceStorageModeShared];

                auto* qp = static_cast<uint16_t*>(bQ.contents);
                for (size_t i = 0; i < q_elems; ++i) qp[i] = f32_to_bf16(0.05f * std::sin(float(i % 97)));
                // Valid packed window rows: E4M3FN bytes [0..511], UE8M0 scales [512..527] = 127 (2^0)
                auto* wp = static_cast<uint8_t*>(bWin.contents);
                for (uint32_t r = 0; r < NS; ++r) {
                    uint8_t* row = wp + size_t(r) * 528u;
                    for (uint32_t d = 0; d < D; ++d) row[d] = uint8_t(((r * 13u + d) % 55u) + 16u);
                    for (uint32_t g = 0; g < 16u; ++g) row[D + g] = 124u;
                }
                std::memset(bPool.contents, 0, bPool.length);
                std::memset(bScrLoc.contents, 0, bScrLoc.length);
                std::memset(bScrPool.contents, 0, bScrPool.length);
                std::memset(bTopk.contents, 0, bTopk.length);
                auto* sp = static_cast<float*>(bSinks.contents);
                for (uint32_t h = 0; h < H; ++h) sp[h] = -0.1f * float(h % 5);
                auto* cp = static_cast<float*>(bCos.contents);
                auto* snp = static_cast<float*>(bSin.contents);
                for (size_t i = 0; i < bCos.length / 4; ++i) { cp[i] = 1.0f; snp[i] = 0.0f; }

                P6Csa2Params prm{};
                prm.offset = 0;
                prm.window = int32_t(W);
                prm.ratio = 0;
                prm.num_pooled = 0;
                prm.num_window = int32_t(NS);
                prm.seq_len = int32_t(L);
                prm.topk_k = 0;
                prm.num_heads = int32_t(H);
                prm.rope_pos_offset = 0;
                prm.flags = kP6FlagRope10k;
                prm.scale = 1.0f / std::sqrt(float(D));
                prm.layer_idx = 0u;
                prm.rope_theta_kind = kP6RopeTheta10k;

                for (int mode = 0; mode < 2; ++mode) {
                    P6Csa2Params pm = prm;
                    if (mode == 1) pm.flags |= kP6FlagDiePairBitSwap;
                    id<MTLBuffer> out_b = (mode == 0) ? bOut0 : bOut1;
                    std::memset(out_b.contents, 0, out_b.length);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    p6.encode_mtl3(enc, pm, bQ, bWin, bPool, bTopk, bSinks, bCos, bSin, nil, out_b, bScrLoc, bScrPool);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        std::fprintf(stderr, "FAIL: P6 CB failed for L=%u mode=%d\n", L, mode);
                        return 9;
                    }
                }
                if (std::memcmp(bOut0.contents, bOut1.contents, out_elems * 2) != 0) {
                    std::fprintf(stderr, "FAIL: P6 DiePairBitSwap mismatch vs baseline at L=%u\n", L);
                    return 10;
                }
            }
        }

        std::printf("UP1_P03_GPU_AB_OK\n");
        return 0;
    }
}
"""


def test_up1_p03_gpu_swizzle_p6_and_lmhead_ab() -> None:
    with tempfile.TemporaryDirectory(prefix="up1_p03_gpu_") as td:
        tmp = pathlib.Path(td)
        src = tmp / "up1_p03_gpu_ab.mm"
        exe = tmp / "up1_p03_gpu_ab"
        src.write_text(_GPU_HARNESS_MM)

        cmd = [
            "clang++",
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            "-mmacosx-version-min=27.0",
            f"-I{NATIVE_ROOT}",
            f"-I{NATIVE_ROOT / 'include'}",
            str(src),
            str(NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm"),
            str(NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm"),
            "-framework", "Foundation",
            "-framework", "Metal",
            "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"clang++ failed:\n{res.stdout}\n{res.stderr}"

        run = subprocess.run([str(exe), str(NATIVE_ROOT)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"GPU A/B failed:\n{run.stdout}\n{run.stderr}"
        assert "UP1_P03_GPU_AB_OK" in run.stdout
