# SPDX-License-Identifier: MIT
"""Pure-CPU Apple/macOS unit tests for Pillar NP-5 (Metal/Foundation ObjC++ linkage, zero GPU calls).

Registered in ci/apple_cpu_unit_tests.json so macbook runs them while Linux proxmox defers cleanly.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

_CANDIDATE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "omlx").is_dir() else pathlib.Path.cwd()
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _macos_sdk_path() -> str:
    env_sdk = os.environ.get("MACOS_SDK_PATH")
    if env_sdk:
        return env_sdk
    return subprocess.check_output(["/usr/bin/xcrun", "--show-sdk-path"], text=True).strip()


def _run_objcxx_driver(mm_src: str, extra_sources: list[pathlib.Path] | None = None) -> str:
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        src_path = tdir / "driver.mm"
        bin_path = tdir / "driver"
        src_path.write_text(mm_src, encoding="utf-8")
        cmd = ["/usr/bin/clang++"]
        if sys.platform == "darwin":
            cmd.extend([
                "-isysroot", _macos_sdk_path(),
                "-mmacosx-version-min=27.0",
            ])
        cmd.extend([
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{NATIVE_ROOT / 'include'}",
            f"-I{NATIVE_ROOT / 'codecs'}",
            f"-I{NATIVE_ROOT / 'csa2'}",
            f"-I{NATIVE_ROOT / 'dense'}",
            f"-I{NATIVE_ROOT / 'dspark'}",
            f"-I{NATIVE_ROOT / 'indexer'}",
            f"-I{NATIVE_ROOT / 'mhc'}",
            f"-I{NATIVE_ROOT / 'moe'}",
            f"-I{NATIVE_ROOT / 'runtime'}",
            f"-I{NATIVE_ROOT / 'spec'}",
            f"-I{NATIVE_ROOT / 'statepool'}",
            "-ObjC++",
            "-fobjc-arc",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            str(src_path),
        ])
        if extra_sources:
            cmd.extend(str(p) for p in extra_sources)
        cmd.extend(["-o", str(bin_path)])
        rc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert rc.returncode == 0, f"Compile failed:\nSTDOUT:\n{rc.stdout}\nSTDERR:\n{rc.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"Driver failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        return run.stdout


def test_real_mhc_dense_regimes_and_splitk_bounds() -> None:
    """Link real mhc_gate_multiseq_dispatch.mm and dense_mxfp8_dispatch.mm (zero GPU calls!)."""
    mm = r"""
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include "mhc_gate_multiseq_dispatch.h"
#include "dense_mxfp8_dispatch.h"

int main() {
    using namespace v41::p8;
    using namespace omlx::v41::p4;

    // 1. Better Wheel 1B: is_prefill && M in [65, 512] -> BD=512, RM=32 (bit-exact vs 512x64, -9.66 ms/80L @ M=192)
    for (uint32_t m : {65u, 128u, 192u, 256u, 288u, 512u}) {
        auto r = select_mhc_regime(m, true, 10u, true, false, false);
        if (r.bd != 512u || r.rm_step != 32u || r.n_tiles != 10u || r.use_decode_k1_b1 || r.use_splitd_k2) {
            std::printf("FAIL mHC hero M=%u bd=%u rm=%u\n", m, r.bd, r.rm_step);
            return 1;
        }
    }
    // M=4096 keeps prod_p8_2pass BD=256, RM=64 (1-pass & slc_tiled permanently pruned!)
    {
        auto r4k = select_mhc_regime(4096u, true, 10u, true, false, false);
        if (r4k.bd != 256u || r4k.rm_step != 64u || r4k.n_tiles != 20u) return 2;
    }
    // CED exact invariance unifies BD=256 (N_TILES=20) across ALL M>=1
    for (uint32_t m : {1u, 4u, 32u, 64u, 65u, 192u, 256u, 512u, 2048u, 4096u, 8192u}) {
        auto r = select_mhc_regime(m, true, 24u, true, false, true);
        if (r.bd != 256u || r.n_tiles != 20u || r.use_decode_k1_b1 || r.use_splitd_k2) {
            std::printf("FAIL mHC CED M=%u bd=%u\n", m, r.bd);
            return 3;
        }
    }

    // 2. Dense CED exact invariance forces BM=64, SK=1, G=8 (G=0 wo_a) across ALL M>=1
    const DenseOpKind ops[] = {
        DenseOpKind::kWqAWkv, DenseOpKind::kWqBRope, DenseOpKind::kWoAActQuant,
        DenseOpKind::kWoB, DenseOpKind::kSharedW13, DenseOpKind::kSharedW13SwiGLU,
        DenseOpKind::kSharedW2, DenseOpKind::kIndexerWqB, DenseOpKind::kEngramWkv,
    };
    const uint32_t ns[] = {1792u, 32768u, 8192u, 5120u, 4608u, 2304u, 5120u, 4096u, 25600u};
    const uint32_t ks[] = {5120u, 1280u, 4096u, 8192u, 5120u, 5120u, 2304u, 1280u, 6144u};
    for (size_t i = 0; i < 9; ++i) {
        for (uint32_t m : {1u, 4u, 64u, 128u, 192u, 256u, 512u, 4096u}) {
            auto p = select_dense_regime(ops[i], m, ns[i], ks[i], true);
            uint32_t exp_g = (ops[i] == DenseOpKind::kWoAActQuant) ? kP4SwizzleNone : kP4SwizzleG8;
            if (p.bm != 64u || p.sk != 1u || p.swizzle_g != exp_g) {
                std::printf("FAIL Dense CED op=%zu M=%u bm=%u sk=%u g=%u\n", i, m, p.bm, p.sk, p.swizzle_g);
                return 4;
            }
        }
        auto sh = select_shared_w2_concurrent_regime(192u, 5120u, 2304u, true);
        if (sh.bm != 64u || sh.sk != 1u || sh.swizzle_g != kP4SwizzleG8) return 5;
    }

    // 3. Split-K slice bounds check across ALL M in [1, 512]
    //    kSharedW13SwiGLU writes p_cols = 2 * N1 floats per row (gate + up)!
    for (size_t i = 0; i < 9; ++i) {
        uint64_t cap = (ops[i] == DenseOpKind::kEngramWkv) ? 19660800ULL
                     : (ops[i] == DenseOpKind::kIndexerWqB) ? (16ULL << 20)
                     : (48ULL << 20);
        uint64_t part_cols = (ops[i] == DenseOpKind::kSharedW13SwiGLU) ? (uint64_t(ns[i]) * 2ULL) : uint64_t(ns[i]);
        for (uint32_t m = 1u; m <= 512u; ++m) {
            auto p = select_dense_regime(ops[i], m, ns[i], ks[i], false);
            if (p.sk > 1u && p.bm > 0u) {
                uint64_t mp = ((uint64_t(m) + p.bm - 1ULL) / p.bm) * p.bm;
                uint64_t need = uint64_t(p.sk) * mp * part_cols * 4ULL;
                if (need > cap) {
                    std::printf("FAIL Split-K overflow op=%zu M=%u SK=%u need=%llu cap=%llu\n",
                                i, m, p.sk, (unsigned long long)need, (unsigned long long)cap);
                    return 6;
                }
            }
        }
    }
    std::printf("PASS mHC/Dense/SplitK\n");
    return 0;
}
"""
    out = _run_objcxx_driver(
        mm,
        extra_sources=[
            NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm",
            NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm",
        ],
    )
    assert "PASS mHC/Dense/SplitK" in out
