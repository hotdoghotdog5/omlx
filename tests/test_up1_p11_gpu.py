# SPDX-License-Identifier: MIT
"""GPU Wave-0 (W0-4) 10K-cycle odd-barrier & persistent MarkovHead verification tests.

MUST be executed strictly on M5 Ultra under the 3-way hardware mutex (FIFO queue).
Top-level `pytestmark = pytest.mark.gpu` ensures Gate 4 CI cleanly separates GPU tests.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


OBJC_HARNESS = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

struct O56BarrierVerifyParamsV3 {
    uint32_t num_tgs;
    uint32_t n_rounds;
    uint32_t dispatch_id;
    uint32_t fuzzy_work;
    uint32_t words_bytes;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: %s <p1_barriers_common.air_or_metallib>\n", argv[0]);
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 3; }

        NSError* err = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:libURL error:&err];
        if (!lib) {
            fprintf(stderr, "newLibraryWithURL failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return 4;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"o56_epoch_barrier_verify_v3"];
        if (!fn) { fprintf(stderr, "missing o56_epoch_barrier_verify_v3\n"); return 5; }

        MTL4CompilerDescriptor* cd = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:cd error:&err];
        MTL4LibraryFunctionDescriptor* fnd = [MTL4LibraryFunctionDescriptor new];
        fnd.library = lib;
        fnd.name = @"o56_epoch_barrier_verify_v3";
        MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor = fnd;
        pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        pd.optimizeForPersistentKernel = YES;
        pd.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel;
        pd.requiredThreadsPerThreadgroup = MTLSizeMake(256, 1, 1);

        id<MTLComputePipelineState> pso =
            [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
        if (!pso) {
            fprintf(stderr, "PSO failed: %s\n", err ? err.localizedDescription.UTF8String : "unknown");
            return 6;
        }
        const NSUInteger rec = [pso recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (rec == 0u) {
            fprintf(stderr, "recommendedPersistentThreadgroupsPerGrid returned 0\n");
            return 9;
        }
        const uint32_t num_tgs = (rec >= 160u) ? 160u : uint32_t(rec);
        const uint32_t tpg = 256u;
        const uint32_t n_elems = num_tgs * tpg;
        const uint32_t n_rounds = 10000u; // 10K-cycle odd/even cross-die stress test!

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> bufA = [dev newBufferWithLength:n_elems * sizeof(uint32_t) options:opts];
        id<MTLBuffer> bufB = [dev newBufferWithLength:n_elems * sizeof(uint32_t) options:opts];
        id<MTLBuffer> words = [dev newBufferWithLength:256 options:opts];
        id<MTLBuffer> params = [dev newBufferWithLength:sizeof(O56BarrierVerifyParamsV3) options:opts];
        id<MTLBuffer> errors = [dev newBufferWithLength:sizeof(uint32_t) options:opts];

        std::memset(bufA.contents, 0, n_elems * sizeof(uint32_t));
        std::memset(bufB.contents, 0, n_elems * sizeof(uint32_t));
        std::memset(words.contents, 0, 256);
        *static_cast<uint32_t*>(errors.contents) = 0u;
        *static_cast<O56BarrierVerifyParamsV3*>(params.contents) = {num_tgs, n_rounds, 0u, 37u, 256u};

        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 8;
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b in @[bufA, bufB, words, params, errors]) [rs addAllocation:b];
        [rs commit]; [rs requestResidency]; [q4 addResidencySet:rs];

        id<MTL4ArgumentTableDescriptor> atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 5;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        [at setAddress:bufA.gpuAddress atIndex:0];
        [at setAddress:bufB.gpuAddress atIndex:1];
        [at setAddress:words.gpuAddress atIndex:2];
        [at setAddress:params.gpuAddress atIndex:3];
        [at setAddress:errors.gpuAddress atIndex:4];

        id<MTL4CommandAllocator> al4 = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        [cb4 beginCommandBufferWithAllocator:al4];
        id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setArgumentTable:at];
        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        [enc endEncoding];
        [cb4 endCommandBuffer];

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        id<MTL4CommandBuffer> one[1] = {cb4};
        [q4 commit:one count:1];
        [q4 signalEvent:ev value:1];
        if (![ev waitUntilSignaledValue:1 timeoutMS:30000]) {
            fprintf(stderr, "DEADLOCK/TIMEOUT in o56_epoch_barrier_verify_v3 (num_tgs=%u, rounds=%u)\n", num_tgs, n_rounds);
            return 7;
        }
        const uint32_t err_cnt = *static_cast<uint32_t*>(errors.contents);
        printf("PASS rec=%lu num_tgs=%u n_rounds=%u errors=%u\n",
               (unsigned long)rec, num_tgs, n_rounds, err_cnt);
        return (err_cnt == 0u) ? 0 : 8;
    }
}
"""


def test_w0_4_o56_epoch_barrier_v3_10k_cycles() -> None:
    """Compile and execute o56_epoch_barrier_verify_v3 for 10,000 cross-die cycles with TGMem fuzzy_work."""
    with tempfile.TemporaryDirectory(prefix="up1_p11_w04_") as td:
        tmp = Path(td)
        air = tmp / "p1_barriers_common.air"
        metallib = tmp / "p1_barriers_common.metallib"
        harness_mm = tmp / "harness.mm"
        harness_bin = tmp / "harness"
        harness_mm.write_text(OBJC_HARNESS, encoding="utf-8")

        shader = NATIVE_ROOT / "shaders" / "p1_barriers_common.metal"
        subprocess.run(
            [
                "/usr/bin/xcrun", "--sdk", "macosx", "metal",
                "-std=metal4.1", "-fmetal-math-mode=safe",
                "-mmacosx-version-min=27.0",
                "-Wall", "-Wextra", "-Werror",
                "-I", str(NATIVE_ROOT / "include"),
                "-c", str(shader), "-o", str(air),
            ],
            check=True,
        )
        subprocess.run(
            ["/usr/bin/xcrun", "--sdk", "macosx", "metallib", str(air), "-o", str(metallib)],
            check=True,
        )
        subprocess.run(
            [
                "/usr/bin/xcrun", "--sdk", "macosx", "clang++",
                "-std=c++20", "-O2", "-fobjc-arc",
                "-mmacosx-version-min=27.0",
                "-framework", "Foundation", "-framework", "Metal",
                str(harness_mm), "-o", str(harness_bin),
            ],
            check=True,
        )
        proc = subprocess.run([str(harness_bin), str(metallib)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"W0-4 failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}"
        assert "errors=0" in proc.stdout
