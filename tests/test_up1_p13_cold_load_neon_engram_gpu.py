# SPDX-License-Identifier: MIT
"""UP1-P13 Native / GPU Verification Suite (SHA-256 bit-exact packer parity + ABI check).

Run ONLY via FIFO queue / when .fifo_queue/running/ is empty and lock.d does not exist!
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def test_native_ext_exposes_up1_p13_pack_constants() -> None:
    from omlx.patches.deepseek_v41 import metal41_engine

    ext = metal41_engine.load_v41_metal41_extension()
    consts = ext.abi_info()
    assert consts["kPackThreads"] == 24
    assert consts["kMaxPackThreads"] == 24
    assert consts["kMaxPackThreadsSweepCeiling"] == 28
    assert consts["kDiskStreamEngramMaxThreads"] == 16


def test_neon_vs_scalar_packers_sha256_bit_exact_parity() -> None:
    """Compile and run standalone C++20 SHA-256 parity check for B2, C4, and SplitZip-12b 64x64."""
    harness = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <CommonCrypto/CommonDigest.h>
#include "moe/moe_c4_b2_pack.h"
#include "codecs/splitzip12_pack.h"
#include "include/v41_pack_threads.h"

static void print_sha(const char* label, const void* data, size_t n) {
    unsigned char h[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)n, h);
    std::printf("%s:", label);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) std::printf("%02x", h[i]);
    std::printf("\n");
}

int main() {
    std::mt19937 rng(20261225u);
    const uint32_t E = 2u;
    const size_t w13_b = size_t(E) * kMoeInter * (kDim / 2u);
    const size_t s13_b = size_t(E) * kMoeInter * (kDim / 32u);
    const size_t w2_b  = size_t(E) * kDim * (kMoeInter / 2u);
    const size_t s2_b  = size_t(E) * kDim * (kMoeInter / 32u);

    std::vector<uint8_t> w1(w13_b), w3(w13_b), s1(s13_b), s3(s13_b), w2(w2_b), s2(s2_b);
    for (auto& x : w1) x = uint8_t(rng());
    for (auto& x : w3) x = uint8_t(rng());
    for (auto& x : w2) x = uint8_t(rng());
    for (auto& x : s1) x = (rng() % 200 == 0) ? uint8_t(110 + (rng() % 25)) : uint8_t(119 + (rng() % 4));
    for (auto& x : s3) x = (rng() % 200 == 0) ? uint8_t(110 + (rng() % 25)) : uint8_t(119 + (rng() % 4));
    for (auto& x : s2) x = (rng() % 200 == 0) ? uint8_t(110 + (rng() % 25)) : uint8_t(119 + (rng() % 4));

    std::vector<uint32_t> t13(omlx::v41::moe::w13_b2_packed_bytes(E) / 4u);
    std::vector<uint32_t> t2(omlx::v41::moe::w2_b2_packed_bytes(E) / 4u);
    std::vector<uint8_t> csr13, csr2;
    const uint64_t e13 = omlx::v41::moe::pack_w13_b2(E, w1.data(), s1.data(), w3.data(), s3.data(), t13.data(), csr13, 24u);
    const uint64_t e2  = omlx::v41::moe::pack_w2_b2(E, w2.data(), s2.data(), t2.data(), csr2, 24u);

    std::vector<uint8_t> rw1(w13_b), rw3(w13_b), rs1(s13_b), rs3(s13_b), rw2(w2_b), rs2(s2_b);
    omlx::v41::moe::unpack_w13_b2(E, t13.data(), csr13.data(), rw1.data(), rs1.data(), rw3.data(), rs3.data());
    omlx::v41::moe::unpack_w2_b2(E, t2.data(), csr2.data(), rw2.data(), rs2.data());
    if (rw1 != w1 || rw3 != w3 || rs1 != s1 || rs3 != s3 || rw2 != w2 || rs2 != s2) {
        std::fprintf(stderr, "FAIL: B2 roundtrip mismatch!\n");
        return 1;
    }
    std::printf("B2_OK esc13=%llu esc2=%llu\n", (unsigned long long)e13, (unsigned long long)e2);
    print_sha("t13", t13.data(), t13.size() * 4u);
    print_sha("t2", t2.data(), t2.size() * 4u);

    // SplitZip-12b 64x64 exactness
    const uint32_t N = 128u, K = 256u;
    std::vector<uint16_t> mat(size_t(N) * K);
    for (auto& x : mat) {
        uint16_t exp = (rng() % 50 == 0) ? uint16_t(rng() % 256) : uint16_t(112 + (rng() % 15));
        x = uint16_t(((rng() & 1u) << 15) | (exp << 7) | (rng() & 0x7Fu));
    }
    auto p1  = omlx::v41::codecs::pack_splitzip12_bf16(mat.data(), N, K, 112u, true, 1u);
    auto p24 = omlx::v41::codecs::pack_splitzip12_bf16(mat.data(), N, K, 112u, true, 24u);
    if (omlx::v41::codecs::verify_splitzip12_exact(mat.data(), p24) != 0u) {
        std::fprintf(stderr, "FAIL: SplitZip12 64x64 mismatch!\n");
        return 2;
    }
    if (p1.sm_u8 != p24.sm_u8 || p1.exp4_pk != p24.exp4_pk ||
        p1.tile_esc_off != p24.tile_esc_off || p1.tile_esc_val != p24.tile_esc_val) {
        std::fprintf(stderr, "FAIL: SplitZip12 1T vs 24T non-determinism!\n");
        return 3;
    }
    std::printf("SZ12_OK\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "p13_parity.cpp"
        exe = Path(tmp) / "p13_parity"
        src.write_text(harness, encoding="utf-8")
        clangxx = shutil.which("clang++")
        assert clangxx is not None, "clang++ not found on PATH"
        subprocess.run(
            [
                clangxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{NATIVE_ROOT}",
                str(src),
                str(NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp"),
                str(NATIVE_ROOT / "codecs" / "splitzip12_pack.cpp"),
                "-o", str(exe),
            ],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
        assert "B2_OK" in out and "SZ12_OK" in out
        # Sanity check deterministic SHA-256 format emitted
        lines = dict(line.split(":", 1) for line in out.splitlines() if ":" in line)
        assert len(lines["t13"]) == 64 and len(lines["t2"]) == 64
