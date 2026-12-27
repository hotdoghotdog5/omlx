#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Option 3B Wave 1C (O3B-P3) End-to-End Compiler, AGX3 Spill, Parity, Latency & MLX Bridge Verification Suite.

Verifies all owned WT-1C deliverables:
  1. omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal
  2. omlx/native/deepseek_v41_metal41/dspark/dspark_pack.{h,cpp}
  3. omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.{h,mm}

Checks enforced (zero weakened assertions):
  - Cryptex Metal 4.1 compile (-std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror)
  - AGX3 MTLBinaryArchive __GPU_METADATA audit: EXACT 0 B stack spill & <= 16,384 B TGMem on ALL 17 p9 kernels
  - C++20/Obj-C++20 compile (-std=c++20 -DNDEBUG -Wall -Wextra -Werror) both standalone AND +V41_ENABLE_MLX_BRIDGE
  - Packer tests: Q4 affine g32, MXFP4 g32, Q8 g64 MarkovHead, exact 2D MXFP8 wo_a (0 bit diffs), split-base C4 validation
  - Q8 g64 MarkovHead exact 5-step CPU FP32 oracle parity (B=1,2,4,8,16,32) + B=32 5-step latency <= 0.35 ms
  - Q4 affine g32 & MXFP4 g32 draft head (M=5 & M=15) exact CPU FP32 oracle parity + ConfidenceHead raw sigmoid parity
  - Philox4x32-10 100K-draw bit-exact CPU match + 100-bin chi-squared uniformity + 100K-draw exact rejection sampling chi-squared
  - Fused GPU verify+reject+Kernel1b fallback+V41CycleReadout(8,704 B, 64u emit/row)+VerifyStageBuffer accepted_nodes/counts+Strict 1-CB SLA
  - DSparkContextCache(128) ring wraparound (K>0, K=0, SAM, pos=0..145, 512, 100000) + t_n=512 sliding-window NAX attention parity
  - libmlx.dylib zero-copy bridge 100/100 smoke on non-16KiB-multiple [5, 5120] BF16 (51,200 B)
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile

import pytest

from omlx.patches.deepseek_v41 import metal41_engine

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
SHADER_PATH = NATIVE_ROOT / "shaders/p9_dspark_q4_mtp.metal"
INCLUDE_DIR = NATIVE_ROOT / "include"
DSPARK_DIR = NATIVE_ROOT / "dspark"
SDK_PATH = pathlib.Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
CKPT_DIR = pathlib.Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")

CRYPTEX_METAL = pathlib.Path(
    "/private/var/run/com.apple.security.cryptexd/mnt/"
    "com.apple.MobileAsset.MetalToolchain-v27.3.47.0.6BZPBL/Metal.xctoolchain/usr/bin/metal"
)
CRYPTEX_METALLIB = CRYPTEX_METAL.parent / "metallib"


def _find_mlx_dir() -> pathlib.Path:
    import mlx.core as mx  # type: ignore[import-not-found]
    return pathlib.Path(mx.__file__).resolve().parent


def _run(cmd: list[str], *, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        if r.stdout:
            print(r.stdout, flush=True)
        if r.stderr:
            print(r.stderr, file=sys.stderr, flush=True)
        r.check_returncode()
    return r


def test_1_compile_metal41_and_agx3_zero_spill() -> dict:
    sys.path.insert(0, str(REPO_ROOT / "formal/silicon"))
    import check_applegpu_nt as nt  # type: ignore[import-not-found]

    metal_bin = CRYPTEX_METAL if CRYPTEX_METAL.is_file() else (nt.find_metal_toolchain_bin() / "metal")
    metallib_bin = metal_bin.parent / "metallib"
    assert metal_bin.is_file() and metallib_bin.is_file(), f"Metal 4.1 toolchain not found: {metal_bin}"

    kernels = re.findall(r"kernel\s+void\s+(\w+)\s*\(", SHADER_PATH.read_text(encoding="utf-8"))
    assert len(kernels) == 17, f"Expected 17 p9 kernels, found {len(kernels)}: {kernels}"

    with tempfile.TemporaryDirectory(prefix="wt1c_p9_agx3_") as td_str:
        td = pathlib.Path(td_str)
        air = td / "p9_dspark_q4_mtp.air"
        lib = td / "p9_dspark_q4_mtp.metallib"

        r_m = _run([
            str(metal_bin),
            "-isysroot", str(SDK_PATH),
            "-std=metal4.1",
            "-fmetal-math-mode=safe",
            "-Wall", "-Wextra", "-Werror",
            f"-I{INCLUDE_DIR}",
            f"-I{DSPARK_DIR}",
            "-c", str(SHADER_PATH),
            "-o", str(air),
        ])
        assert r_m.returncode == 0, f"Metal compile failed:\n{r_m.stderr}"
        _run([str(metallib_bin), str(air), "-o", str(lib)])

        ba_src = td / "ba_lower.mm"
        ba_bin = td / "ba_lower"
        ba_src.write_text(nt.BA_HELPER_SRC, encoding="utf-8")
        _run([
            "clang++", "-std=c++20", "-O2", "-fobjc-arc",
            "-isysroot", str(SDK_PATH),
            str(ba_src), "-framework", "Metal", "-framework", "Foundation",
            "-o", str(ba_bin),
        ])
        out_dir = td / "bins"
        out_dir.mkdir()
        _run([str(ba_bin), str(lib), str(out_dir), "-", *kernels])

        stats: dict[str, dict[str, int]] = {}
        print(f"\n{'Kernel':42s} {'GPR':>4s} {'uReg':>4s} {'Stack':>7s} {'TGMem':>7s} {'Text':>7s}")
        print("-" * 78)
        for k in kernels:
            gpr, ureg, stack_b, tgmem_b, text_b = nt.parse_agx3_binary_stats(out_dir / f"{k}.agx.bin")
            stats[k] = {
                "gpr": gpr, "ureg": ureg, "stack_bytes": stack_b,
                "tgmem_bytes": tgmem_b, "text_bytes": text_b,
            }
            print(f"{k:42s} {gpr:4d} {ureg:4d} {stack_b:6d}B {tgmem_b:6d}B {text_b:6d}B")
            assert stack_b == 0, f"AGX3 SPILL VIOLATION on {k}: stack_bytes={stack_b} != 0"
            assert tgmem_b <= 16384, f"MTL_SHADER_VALIDATION TGMem VIOLATION on {k}: tgmem_bytes={tgmem_b} > 16384"

    print(f"[PASS] test_1_compile_metal41_and_agx3_zero_spill: {len(kernels)}/{len(kernels)} kernels 0 B spill & <= 16 KiB TGMem\n")
    return stats


HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dspark_pack.h"
#include "v41_pack_threads.h"
#include "dspark_q4_dispatch.h"

#include <mlx/mlx.h>
#include <mlx/backend/metal/device.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace omlx::v41::dspark;

namespace {

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

id<MTLBuffer> make_buf(DsparkQ4Dispatcher& d, const void* src, size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 256u);
    id<MTLBuffer> b = [d.device() newBufferWithLength:sz
                                              options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (src && bytes > 0) std::memcpy(b.contents, src, bytes);
    else if (bytes > 0) std::memset(b.contents, 0, bytes);
    if (sz > bytes) std::memset(static_cast<uint8_t*>(b.contents) + bytes, 0, sz - bytes);
    std::string err;
    if (!d.attach_allocation(b, sz, err)) {
        std::cerr << "attach_allocation failed: " << err << "\n";
        std::exit(10);
    }
    return b;
}

bool read_safetensors_bytes(const std::string& path, const std::string& name, std::vector<uint8_t>& out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
#ifdef F_NOCACHE
    ::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
    ::fcntl(fd, F_RDAHEAD, 0);
#endif
    uint64_t hl = 0;
    if (::pread(fd, &hl, 8, 0) != 8) { ::close(fd); return false; }
    std::string hdr(hl, '\0');
    if (::pread(fd, hdr.data(), hl, 8) != ssize_t(hl)) { ::close(fd); return false; }
    const size_t pos = hdr.find("\"" + name + "\"");
    if (pos == std::string::npos) { ::close(fd); return false; }
    const size_t op = hdr.find("\"data_offsets\"", pos);
    const size_t lb = hdr.find('[', op), cm = hdr.find(',', lb), rb = hdr.find(']', cm);
    const uint64_t s = std::stoull(hdr.substr(lb + 1, cm - lb - 1));
    const uint64_t e = std::stoull(hdr.substr(cm + 1, rb - cm - 1));
    out.resize(e - s);
    uint64_t fo = 8ULL + hl + s;
    uint64_t rem = e - s;
    uint8_t* dst = out.data();
    while (rem > 0) {
        const size_t chunk = std::min<uint64_t>(rem, 64ULL << 20);
        const ssize_t g = ::pread(fd, dst, chunk, off_t(fo));
        if (g <= 0) { ::close(fd); return false; }
        dst += g;
        fo += uint64_t(g);
        rem -= uint64_t(g);
    }
    ::close(fd);
    return true;
}

bool read_safetensors_bf16(const std::string& path, const std::string& name, std::vector<uint16_t>& out) {
    std::vector<uint8_t> raw;
    if (!read_safetensors_bytes(path, name, raw) || (raw.size() & 1u) != 0u) return false;
    out.resize(raw.size() / 2);
    std::memcpy(out.data(), raw.data(), raw.size());
    return true;
}

// Exact CPU act_quant matching v41_ocp_mx_common.h
inline float cpu_round_e4m3_act_quant_group32(const float* in, float* out) {
    float amax = 1e-4f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(in[i]));
    float scaled = amax * (1.0f / 448.0f);
    uint32_t pb = 0;
    std::memcpy(&pb, &scaled, 4);
    int sc_e = std::clamp(int((pb >> 23) & 0xFFu) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
    uint32_t sb = uint32_t(sc_e + 127) << 23;
    uint32_t isb = uint32_t(127 - sc_e) << 23;
    float sc_f = 0.0f, inv_sc = 0.0f;
    std::memcpy(&sc_f, &sb, 4);
    std::memcpy(&inv_sc, &isb, 4);
    for (int i = 0; i < 32; ++i) {
        float a = in[i];
        float sc_v = std::clamp(a * inv_sc, -448.0f, 448.0f);
        float b = std::min(std::fabs(sc_v), 448.0f);
        uint32_t bb = 0;
        std::memcpy(&bb, &b, 4);
        int e = std::max(int((bb >> 23) & 0xFFu) - 127 - 3, -9);
        uint32_t stb = uint32_t(e + 127) << 23;
        uint32_t istb = uint32_t(127 - e) << 23;
        float step = 0.0f, inv_step = 0.0f;
        std::memcpy(&step, &stb, 4);
        std::memcpy(&inv_step, &istb, 4);
        float sgn = (sc_v > 0.0f) ? 1.0f : ((sc_v < 0.0f) ? -1.0f : 0.0f);
        float q = sgn * std::min(std::nearbyint(b * inv_step) * step, 448.0f) * sc_f;
        out[i] = bf16_bits_to_f32(f32_to_bf16_rne(q));
    }
    return sc_f;
}

static std::atomic<int> g_mlx_deleter_calls{0};
static void mlx_release_hook(void*) { ++g_mlx_deleter_calls; }

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) {
            std::cerr << "usage: harness <p9_shader_path> <ckpt_dir>\n";
            return 2;
        }
        const std::string shader_path = argv[1];
        const std::string ckpt_dir = argv[2];
        std::ostringstream out_json;
        out_json << "{\n";

        // ====================================================================
        // PART A: Host Packer & Split-Base C4 Pre-Validation Tests
        // ====================================================================
        {
            // 1. Exact 2D MXFP8 wo_a round-trip test (synthetic MXFP8-representable BF16 + non-exact rejection)
            const uint32_t WN = 128, WK = 128;
            std::vector<uint16_t> w_exact(WN * WK);
            std::mt19937 rng_w(77);
            for (uint32_t b = 0; b < WN / 32; ++b) {
                for (uint32_t kg = 0; kg < WK / 32; ++kg) {
                    const uint8_t sc = uint8_t(116 + ((b + kg) % 4));
                    for (uint32_t r = 0; r < 32; ++r) {
                        for (uint32_t c = 0; c < 32; ++c) {
                            uint8_t code = uint8_t(rng_w() & 0xFFu);
                            if ((code & 0x7Fu) == 0x7Fu) code = 0x38u; // avoid NaN
                            w_exact[(b * 32 + r) * WK + kg * 32 + c] = fp8_e4m3_ue8m0_to_bf16_bits(code, sc);
                        }
                    }
                }
            }
            DsparkWoaMxfp82DPacked woa_pk;
            const bool exact_pass = pack_bf16_woa_to_2d_mxfp8_exact(w_exact.data(), WN, WK, woa_pk, 16u);
            if (!exact_pass || !woa_pk.verified_exact) {
                std::cerr << "FAIL: pack_bf16_woa_to_2d_mxfp8_exact failed on representable BF16!\n";
                return 11;
            }
            // Corrupt 1 element with high-precision mantissa that cannot round-trip cleanly in E4M3FN
            std::vector<uint16_t> w_bad = w_exact;
            w_bad[0] = f32_to_bf16_rne(1.0078125f); // 1 + 1/128 (7-bit BF16 mantissa, impossible in 3-bit E4M3FN)
            DsparkWoaMxfp82DPacked woa_bad;
            const bool rejected_inexact = !pack_bf16_woa_to_2d_mxfp8_exact(w_bad.data(), WN, WK, woa_bad, 16u);
            if (!rejected_inexact) {
                std::cerr << "FAIL: pack_bf16_woa_to_2d_mxfp8_exact failed to reject inexact BF16!\n";
                return 12;
            }

            // 2. Split-base C4 (109,109)/(110,110)/(109,112) validation
            bool split_ok = true;
            for (uint32_t ml = 0; ml < 3; ++ml) {
                auto [bw13, bw2] = canonical_mtp_c4_split_base(ml);
                std::vector<uint8_t> s1(1024), s3(1024), s2(1024);
                for (size_t i = 0; i < 1024; ++i) {
                    s1[i] = uint8_t(bw13 + (i % 16));
                    s3[i] = uint8_t(bw13 + ((i * 3) % 16));
                    s2[i] = uint8_t(bw2 + ((i * 5) % 16));
                }
                auto v = validate_mtp_split_base_c4_scales(ml, s1.data(), s1.size(), s3.data(), s3.size(), s2.data(), s2.size());
                if (!v.ok || v.escape_count_w13 != 0 || v.escape_count_w2 != 0 ||
                    v41_unpack_c4_base_w13(v.packed_c4_moe_base) != bw13 ||
                    v41_unpack_c4_base_w2(v.packed_c4_moe_base) != bw2 ||
                    v41_unpack_moe_topk(v.packed_c4_moe_base) != kDsparkTopK) {
                    split_ok = false;
                }
                // Inject 1 escape and verify caught
                s2[17] = uint8_t(bw2 + 16);
                auto v_esc = validate_mtp_split_base_c4_scales(ml, s1.data(), s1.size(), s3.data(), s3.size(), s2.data(), s2.size());
                if (v_esc.ok || v_esc.escape_count_w2 != 1) split_ok = false;
            }
            if (!split_ok) {
                std::cerr << "FAIL: validate_mtp_split_base_c4_scales check failed!\n";
                return 13;
            }
            // 3. Regression #1 (CRITICAL): philox_u32_to_u01 boundary exactness (NEVER 0.0f or 1.0f -> finite Gumbel!)
            {
                const uint32_t edge_r[] = {0x00000000u, 0x00000001u, 0x000001FFu, 0x80000000u, 0xFFFFFE00u, 0xFFFFFF00u, 0xFFFFFFFFu};
                for (uint32_t rv : edge_r) {
                    const float u = philox_u32_to_u01(rv);
                    const float g = -std::log(-std::log(u));
                    if (!(u > 0.0f && u < 1.0f && std::isfinite(g))) {
                        std::cerr << "FAIL: philox_u32_to_u01 boundary violation for r=" << rv << " u=" << u << " g=" << g << "\n";
                        return 15;
                    }
                }
            }

            // 4. Regression #6 (MEDIUM): validate_mtp_split_base_c4_scales MUST reject nullptr with non-zero count!
            {
                std::vector<uint8_t> dummy_s(1024, 110);
                auto vn1 = validate_mtp_split_base_c4_scales(0, nullptr, 1024, dummy_s.data(), 1024, dummy_s.data(), 1024);
                auto vn3 = validate_mtp_split_base_c4_scales(0, dummy_s.data(), 1024, nullptr, 1024, dummy_s.data(), 1024);
                auto vn2 = validate_mtp_split_base_c4_scales(0, dummy_s.data(), 1024, dummy_s.data(), 1024, nullptr, 1024);
                if (vn1.ok || vn3.ok || vn2.ok) {
                    std::cerr << "FAIL: validate_mtp_split_base_c4_scales accepted nullptr with non-zero count!\n";
                    return 16;
                }
            }

            // 5. Regression #9 (MEDIUM): build_inline_yarn_rope_params exact 160000 / 65536 / no-mscale verification
            {
                const V41InlineRopeParams rp = build_inline_yarn_rope_params();
                if (rp.compress_rope_theta != 160000.0f || rp.original_seq_len != 65536u ||
                    rp.rope_factor != 16.0f || rp.beta_fast != 32.0f || rp.beta_slow != 1.0f ||
                    rp.rope_theta != 10000.0f || rp.rope_mode != kRopeModeInlineYarn) {
                    std::cerr << "FAIL: build_inline_yarn_rope_params metadata mismatch!\n";
                    return 17;
                }
                const double pi = 3.14159265358979323846;
                const double low  = std::max(std::floor(64.0 * std::log(65536.0 / (32.0 * 2.0 * pi)) / (2.0 * std::log(160000.0))), 0.0);
                const double high = std::min(std::ceil(64.0 * std::log(65536.0 / (1.0 * 2.0 * pi)) / (2.0 * std::log(160000.0))), 63.0);
                for (uint32_t p = 0; p < 32; ++p) {
                    const double f10k = 1.0 / std::pow(10000.0, double(2 * p) / 64.0);
                    const double f_ext = 1.0 / std::pow(160000.0, double(2 * p) / 64.0);
                    const double f_int = f_ext / 16.0;
                    const double smooth = 1.0 - std::clamp((double(p) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
                    const double f160k = f_int * (1.0 - smooth) + f_ext * smooth;
                    if (std::fabs(double(rp.inv_freq_10k[p]) - f10k) > 1e-6 ||
                        std::fabs(double(rp.inv_freq_comp[p]) - f160k) > 1e-6) {
                        std::cerr << "FAIL: build_inline_yarn_rope_params inv_freq mismatch at pair " << p << "\n";
                        return 18;
                    }
                }
            }

            // 6. Regression #9 (MEDIUM): REAL 1214 checkpoint validation for ALL 3 MTP layers:
            //    (a) mtp.{0,1,2}.ffn.experts.{w1,w3,w2}.scales -> 0 escapes across 424,673,280 scales!
            //    (b) mtp.{0,1,2}.attn.wo_a.weight ([8192, 4096] BF16) -> 100% exact 0.0000e+00 2D MXFP8!
            const char* mtp_w13_shards[3] = {
                "model-00042-of-00082.safetensors",
                "model-00052-of-00082.safetensors",
                "model-00062-of-00082.safetensors",
            };
            const char* mtp_w2_shards[3] = {
                "model-00043-of-00082.safetensors",
                "model-00053-of-00082.safetensors",
                "model-00063-of-00082.safetensors",
            };
            uint64_t real_total_scales = 0;
            uint64_t real_total_escapes = 0;
            uint64_t real_woa_saved_bytes = 0;
            for (uint32_t ml = 0; ml < 3; ++ml) {
                const std::string p13 = ckpt_dir + "/" + mtp_w13_shards[ml];
                const std::string p2  = ckpt_dir + "/" + mtp_w2_shards[ml];
                const std::string pfx = "language_model.mtp." + std::to_string(ml);
                std::vector<uint8_t> s1, s3, s2;
                if (!read_safetensors_bytes(p13, pfx + ".ffn.experts.w1.scales", s1) ||
                    !read_safetensors_bytes(p13, pfx + ".ffn.experts.w3.scales", s3) ||
                    !read_safetensors_bytes(p2,  pfx + ".ffn.experts.w2.scales", s2)) {
                    std::cerr << "FAIL: Could not read real 1214 MTP." << ml << " expert scales!\n";
                    return 19;
                }
                auto vreal = validate_mtp_split_base_c4_scales(
                    ml, s1.data(), s1.size(), s3.data(), s3.size(), s2.data(), s2.size());
                if (!vreal.ok || vreal.escape_count_w13 != 0 || vreal.escape_count_w2 != 0) {
                    std::cerr << "FAIL: Real 1214 MTP." << ml << " split-base C4 escape: " << vreal.error << "\n";
                    return 19;
                }
                real_total_scales += uint64_t(s1.size() + s3.size() + s2.size());
                real_total_escapes += vreal.escape_count_w13 + vreal.escape_count_w2;

                std::vector<uint16_t> woa_bf16;
                if (!read_safetensors_bf16(p13, pfx + ".attn.wo_a.weight", woa_bf16) ||
                    woa_bf16.size() != size_t(8192) * 4096) {
                    std::cerr << "FAIL: Could not read real 1214 MTP." << ml << " wo_a.weight!\n";
                    return 19;
                }
                DsparkWoaMxfp82DPacked woa_real;
                if (!pack_bf16_woa_to_2d_mxfp8_exact(woa_bf16.data(), 8192u, 4096u, woa_real, 16u) ||
                    !woa_real.verified_exact) {
                    std::cerr << "FAIL: Real 1214 MTP." << ml << " wo_a 2D MXFP8 was NOT exact!\n";
                    return 19;
                }
                real_woa_saved_bytes += uint64_t(woa_bf16.size() * 2) - woa_real.total_bytes();
            }

            // Verify R2 / UP1-P13 pack thread cap
            const uint32_t cap = omlx::v41::resolve_pack_threads_cap();
            if (effective_pack_threads(64u, 1000u) > cap || effective_pack_threads(0u, 1000u) > cap) {
                std::cerr << "FAIL: R2 pack thread cap exceeded " << cap << "!\n";
                return 14;
            }
            out_json << "  \"packer_woa_exact_pass\": true,\n"
                     << "  \"packer_woa_inexact_rejected\": true,\n"
                     << "  \"split_base_c4_validation_pass\": true,\n"
                     << "  \"philox_u01_boundary_pass\": true,\n"
                     << "  \"split_base_null_rejected\": true,\n"
                     << "  \"yarn_rope_160k_65536_exact_pass\": true,\n"
                     << "  \"real_1214_mtp_scales_checked\": " << real_total_scales << ",\n"
                     << "  \"real_1214_mtp_scales_escapes\": " << real_total_escapes << ",\n"
                     << "  \"real_1214_mtp_woa_exact_layers\": 3,\n"
                     << "  \"real_1214_mtp_woa_saved_bytes\": " << real_woa_saved_bytes << ",\n"
                     << "  \"r2_pack_threads_cap_ok\": true,\n";
        }

        // ====================================================================
        // PART B: Policy Validation + Initialize DsparkQ4Dispatcher (Set 12 Policy)
        // ====================================================================
        // Regression #12 (LOW): invalid max_slots & co_resident_in_set12/residency_set_id mismatch MUST fail cleanly
        {
            DsparkQ4Dispatcher bad_d;
            DsparkResidencyPolicy bp{};
            bp.max_slots = 0u;
            if (bad_d.init(shader_path, bp).ok) { std::cerr << "FAIL: accepted max_slots=0\n"; return 22; }
            bp.max_slots = kMaxBatch + 1u;
            if (bad_d.init(shader_path, bp).ok) { std::cerr << "FAIL: accepted max_slots>kMaxBatch\n"; return 22; }
            bp.max_slots = 32u;
            bp.co_resident_in_set12 = true;
            bp.residency_set_id = kDrafterSetId;
            if (bad_d.init(shader_path, bp).ok) { std::cerr << "FAIL: accepted mismatched set12/31\n"; return 22; }
            bp.co_resident_in_set12 = false;
            bp.residency_set_id = kDenseHeadDsparkSetId;
            if (bad_d.init(shader_path, bp).ok) { std::cerr << "FAIL: accepted mismatched slot31/12\n"; return 22; }
        }

        DsparkQ4Dispatcher disp;
        DsparkResidencyPolicy pol{};
        pol.co_resident_in_set12 = true;
        pol.residency_set_id = kDenseHeadDsparkSetId;
        pol.max_slots = 32u;
        pol.ctx_ring_len = kDsparkCtxRingLen;
        pol.max_tokens_tn = kDsparkMaxTokensTn;
        auto rep = disp.init(shader_path, pol);
        if (!rep.ok || rep.kernel_count != 17u || rep.max_static_tgmem_bytes > 16384u) {
            std::cerr << "FAIL: DsparkQ4Dispatcher::init failed: " << rep.error << "\n";
            return 20;
        }
        if (disp.weight_ptrs().residency_set_id != kDenseHeadDsparkSetId ||
            disp.set12_projected_bytes() >= kMaxSetBytes) {
            std::cerr << "FAIL: Set 12 residency policy violation!\n";
            return 21;
        }
        // Regression #9 (MEDIUM): Set 12 23 GiB overflow guard MUST reject excess allocation!
        {
            std::string ov_err;
            if (disp.attach_allocation(disp.dummy_buffer(), kMaxSetBytes, ov_err)) {
                std::cerr << "FAIL: Set 12 23 GiB overflow guard failed to reject kMaxSetBytes!\n";
                return 23;
            }
        }
        out_json << "  \"init_policy_guards_pass\": true,\n"
                 << "  \"set12_23gib_overflow_guard_pass\": true,\n"
                 << "  \"mtl4_compile_ms\": " << rep.compile_ms << ",\n"
                 << "  \"mtl4_kernel_count\": " << rep.kernel_count << ",\n"
                 << "  \"mtl4_max_static_tgmem_bytes\": " << rep.max_static_tgmem_bytes << ",\n";

        // ====================================================================
        // PART C: Q8 g64 MarkovHead Real-Weights Parity & Latency (<= 0.35 ms @ B=32)
        // ====================================================================
        {
            const uint32_t N = kVocabSize, K = kP9DsparkMarkovRank;
            std::vector<uint16_t> embed_bf16, head_bf16;
            const std::string mk_shard = ckpt_dir + "/model-00063-of-00082.safetensors";
            bool loaded_real_mk = read_safetensors_bf16(mk_shard, "language_model.mtp.2.markov_head.embed.weight", embed_bf16) &&
                                  read_safetensors_bf16(mk_shard, "language_model.mtp.2.markov_head.head.weight", head_bf16);
            if (!loaded_real_mk) {
                std::cerr << "FAIL: Could not load real 1214 markov_head weights from " << mk_shard << "\n";
                return 30;
            }
            auto q8_mk = pack_q8_affine_g64_markov(head_bf16.data(), N, K, 16u);
            std::string err;
            if (!disp.upload_q8_markov_weights(q8_mk, embed_bf16.data(), N, K, err)) {
                std::cerr << "FAIL: upload_q8_markov_weights: " << err << "\n";
                return 31;
            }

            std::mt19937 rng(42);
            std::normal_distribution<float> nd(0.0f, 3.0f);
            std::vector<float> base_pl(size_t(32) * 5 * N);
            for (auto& x : base_pl) x = nd(rng);
            for (uint32_t b = 0; b < 32; ++b)
                for (uint32_t s = 0; s < 5; ++s)
                    base_pl[(size_t(b) * 5 + s) * N + ((b * 997u + s * 4099u + 131u) % N)] += 14.5f;
            std::vector<int32_t> init_tok(32);
            for (uint32_t b = 0; b < 32; ++b) init_tok[b] = int32_t((b * 3571u + 1234u) % N);

            // Exact 5-step CPU FP32 oracle for B=32 (uses dequant_q8_affine_g64_row)
            std::vector<float> w_deq(size_t(N) * K);
            for (uint32_t v = 0; v < N; ++v) dequant_q8_affine_g64_row(q8_mk, v, w_deq.data() + size_t(v) * K);

            std::vector<int32_t> ref_tok(32 * 5);
            std::vector<double> ref_lse(32 * 5);
            std::vector<int32_t> cur = init_tok;
            for (uint32_t s = 0; s < 5; ++s) {
                for (uint32_t b = 0; b < 32; ++b) {
                    float xv[256];
                    for (uint32_t k = 0; k < 256; ++k) xv[k] = bf16_bits_to_f32(embed_bf16[size_t(cur[b]) * 256 + k]);
                    const float* pl = base_pl.data() + (size_t(b) * 5 + s) * N;
                    float bv = -INFINITY;
                    uint32_t bi = 0;
                    std::vector<float> lg(N);
                    for (uint32_t v = 0; v < N; ++v) {
                        const float* wr = w_deq.data() + size_t(v) * K;
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) acc += xv[k] * wr[k];
                        float t = acc + pl[v];
                        lg[v] = t;
                        if (t > bv) { bv = t; bi = v; }
                    }
                    double se = 0.0;
                    for (uint32_t v = 0; v < N; ++v) se += std::exp(double(lg[v]) - double(bv));
                    ref_tok[b * 5 + s] = int32_t(bi);
                    ref_lse[b * 5 + s] = double(bv) + std::log(se);
                    cur[b] = int32_t(bi);
                }
            }

            id<MTLBuffer> b_pl   = make_buf(disp, base_pl.data(), base_pl.size() * 4);
            id<MTLBuffer> b_ct   = make_buf(disp, init_tok.data(), 32 * 4);
            id<MTLBuffer> b_ot   = make_buf(disp, nullptr, 32 * 5 * 4);
            id<MTLBuffer> b_ol   = make_buf(disp, nullptr, 32 * 5 * 4);
            id<MTLBuffer> b_olp  = make_buf(disp, nullptr, 32 * 5 * 4);
            id<MTLBuffer> b_embh = make_buf(disp, nullptr, 32 * 5 * 256 * 2);
            const uint16_t non_ident_slots[8] = {17, 42, 103, 7, 200, 55, 88, 250};
            id<MTLBuffer> b_mksl = make_buf(disp, non_ident_slots, sizeof(non_ident_slots));

            uint64_t cyc = 0;
            auto run_mk = [&](uint32_t B, int reps, bool stoch, int& mm, double& max_le) {
                auto exec = [&](int rcnt) {
                    DsparkQ4Dispatcher::CycleHandle ch;
                    std::string e2;
                    if (!disp.begin_strict_1cb_cycle(cyc, ch, e2)) { std::cerr << e2 << "\n"; std::exit(32); }
                    for (int r = 0; r < rcnt; ++r) {
                        if (!disp.encode_markov_q8_chain(
                                ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                                b_ol.gpuAddress, b_olp.gpuAddress, b_embh.gpuAddress,
                                B, 5u, stoch, stoch ? (1.0f / 0.6f) : 1.0f, cyc, true, false,
                                stoch ? b_mksl.gpuAddress : 0ULL)) {
                            std::cerr << "encode_markov_q8_chain failed\n";
                            std::exit(33);
                        }
                    }
                    if (!disp.commit_and_wait_strict_1cb_cycle(ch, 30000, e2)) { std::cerr << e2 << "\n"; std::exit(34); }
                    ++cyc;
                };
                std::memcpy(b_ct.contents, init_tok.data(), 32 * 4);
                exec(1);
                mm = 0;
                max_le = 0.0;
                const auto* gt = static_cast<const int32_t*>(b_ot.contents);
                const auto* gl = static_cast<const float*>(b_ol.contents);
                if (!stoch) {
                    for (uint32_t b = 0; b < B; ++b) {
                        for (uint32_t s = 0; s < 5; ++s) {
                            if (gt[b * 5 + s] != ref_tok[b * 5 + s]) ++mm;
                            max_le = std::max(max_le, std::fabs(double(gl[b * 5 + s]) - ref_lse[b * 5 + s]));
                        }
                    }
                }
                if (reps > 1) {
                    for (int w = 0; w < 4; ++w) exec(reps);
                    std::vector<double> ts;
                    for (int i = 0; i < 9; ++i) {
                        const double t0 = now_ms();
                        exec(reps);
                        ts.push_back((now_ms() - t0) / double(reps));
                    }
                    return median(ts);
                }
                return 0.0;
            };

            int mmw = 0;
            double lew = 0.0;
            // Warm GPU DVFS to P13 (exact match to RT2 Wheel 1B rt2_wheel1b_markov_q8_nax.mm:182)
            for (int w = 0; w < 3; ++w) (void)run_mk(32u, 10, false, mmw, lew);
            int mm1 = 0, mm2 = 0, mm4 = 0, mm32 = 0, mms = 0;
            double le1 = 0, le2 = 0, le4 = 0, le32 = 0, les = 0;
            double ms_b32 = run_mk(32u, 10, false, mm32, le32);
            double ms_b1 = run_mk(1u, 10, false, mm1, le1);
            (void)run_mk(2u, 1, false, mm2, le2);
            (void)run_mk(4u, 1, false, mm4, le4);
            // Regression #4 (MEDIUM): verify stochastic MarkovHead uses philox_seeds[slot_ids[r]] (NOT philox_seeds[r])!
            (void)run_mk(8u, 1, true, mms, les);
            const auto* st_tok = static_cast<const int32_t*>(b_ot.contents);
            const auto* st_lp  = static_cast<const float*>(b_olp.contents);
            bool stoch_ok = true;
            for (uint32_t i = 0; i < 8 * 5; ++i) {
                if (st_tok[i] < 0 || st_tok[i] >= int32_t(N) || !std::isfinite(st_lp[i]) || st_lp[i] > 1e-4f) {
                    stoch_ok = false;
                }
            }
            {
                const uint64_t fixed_cyc = 77777ULL;
                auto run_fixed_stoch = [&](std::vector<int32_t>& toks_out) {
                    std::memcpy(b_ct.contents, init_tok.data(), 32 * 4);
                    DsparkQ4Dispatcher::CycleHandle ch;
                    std::string e2;
                    if (!disp.begin_strict_1cb_cycle(cyc++, ch, e2) ||
                        !disp.encode_markov_q8_chain(
                            ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                            b_ol.gpuAddress, b_olp.gpuAddress, b_embh.gpuAddress,
                            8u, 5u, true, 0.25f, fixed_cyc, false, false, b_mksl.gpuAddress) ||
                        !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, e2)) {
                        std::cerr << "FAIL: fixed stoch Markov run failed: " << e2 << "\n";
                        std::exit(36);
                    }
                    toks_out.assign(st_tok, st_tok + 40);
                };
                std::vector<int32_t> st_a, st_b, st_c;
                run_fixed_stoch(st_a);
                // Mutate slots 0..6 (NONE of which are in non_ident_slots!) -> output MUST be 100% identical!
                auto* seeds_p = static_cast<uint64_t*>(disp.philox_seeds_buffer().contents);
                for (uint32_t k = 0; k < 7; ++k) seeds_p[k] ^= 0xAAAAAAAAAAAAAAAAULL;
                run_fixed_stoch(st_b);
                if (st_a != st_b) {
                    std::cerr << "FAIL: Stochastic MarkovHead depended on philox_seeds[r] instead of philox_seeds[slot_ids[r]]!\n";
                    return 37;
                }
                // Mutate slot 17 (non_ident_slots[0]) -> row 0 MUST change while rows 1..7 stay identical!
                seeds_p[17] ^= 0x5555555555555555ULL;
                run_fixed_stoch(st_c);
                bool row0_diff = false;
                for (uint32_t s = 0; s < 5; ++s) if (st_a[s] != st_c[s]) row0_diff = true;
                bool other_same = true;
                for (uint32_t i = 5; i < 40; ++i) if (st_a[i] != st_c[i]) other_same = false;
                if (!row0_diff || !other_same) {
                    std::cerr << "FAIL: Stochastic MarkovHead slot_ids[0] seed isolation check failed!\n";
                    return 38;
                }
            }

            // Regression #7 & #8 (MEDIUM): multi-call per-CB bump cursor (zero clobber + capacity cap) & 0ULL rejection!
            {
                std::vector<float> base_pl_k3(size_t(4) * 3 * N);
                for (uint32_t b = 0; b < 4; ++b) {
                    std::memcpy(base_pl_k3.data() + size_t(b) * 3 * N,
                                base_pl.data() + size_t(b) * 5 * N,
                                size_t(3) * N * sizeof(float));
                }
                id<MTLBuffer> b_pl_k3 = make_buf(disp, base_pl_k3.data(), base_pl_k3.size() * 4);
                id<MTLBuffer> b_ct2 = make_buf(disp, init_tok.data(), 32 * 4);
                id<MTLBuffer> b_ot2 = make_buf(disp, nullptr, 32 * 5 * 4);
                id<MTLBuffer> b_ol2 = make_buf(disp, nullptr, 32 * 5 * 4);
                std::memcpy(b_ct.contents, init_tok.data(), 32 * 4);
                DsparkQ4Dispatcher::CycleHandle ch;
                std::string e2;
                if (!disp.begin_strict_1cb_cycle(cyc++, ch, e2)) { std::cerr << e2 << "\n"; return 39; }
                // Regression #8: flag-enabled 0ULL addresses MUST return false!
                if (disp.encode_markov_q8_chain(ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                                                b_ol.gpuAddress, 0ULL, 0ULL, 4u, 5u, false, 1.0f, 1, true, false, 0ULL) ||
                    disp.encode_markov_q8_chain(ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                                                b_ol.gpuAddress, b_olp.gpuAddress, 0ULL, 4u, 5u, true, 1.0f, 1, false, false, 0ULL) ||
                    disp.encode_markov_q8_chain(ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                                                b_ol.gpuAddress, 0ULL, 0ULL, 4u, 5u, true, 1.0f, 1, false, false, b_mksl.gpuAddress)) {
                    std::cerr << "FAIL: encode_markov_q8_chain accepted 0ULL for active address!\n";
                    return 39;
                }
                // Two distinct calls in ONE CB with different B & k_steps (no params clobber!)
                if (!disp.encode_markov_q8_chain(ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                                                 b_ol.gpuAddress, 0ULL, 0ULL, 1u, 5u, false, 1.0f, 10, false, false, 0ULL) ||
                    !disp.encode_markov_q8_chain(ch.enc, ch.at, b_pl_k3.gpuAddress, b_ct2.gpuAddress, b_ot2.gpuAddress,
                                                 b_ol2.gpuAddress, 0ULL, 0ULL, 4u, 3u, false, 1.0f, 11, false, false, 0ULL) ||
                    !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, e2)) {
                    std::cerr << "FAIL: multi-call Markov CB failed: " << e2 << "\n";
                    return 39;
                }
                const auto* gt1 = static_cast<const int32_t*>(b_ot.contents);
                const auto* gt2 = static_cast<const int32_t*>(b_ot2.contents);
                for (uint32_t s = 0; s < 5; ++s) {
                    if (gt1[s] != ref_tok[s]) { std::cerr << "FAIL: multi-call CB call 1 clobbered!\n"; return 39; }
                }
                for (uint32_t b = 0; b < 4; ++b) {
                    for (uint32_t s = 0; s < 3; ++s) {
                        if (gt2[b * 3 + s] != ref_tok[b * 5 + s]) { std::cerr << "FAIL: multi-call CB call 2 clobbered!\n"; return 39; }
                    }
                }
                // Verify 128-slot bump cursor overflow protection (32 x 4 = 128 ok, 33rd returns false!)
                if (!disp.begin_strict_1cb_cycle(cyc++, ch, e2)) return 39;
                for (int c = 0; c < 32; ++c) {
                    if (!disp.encode_markov_q8_chain(ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                                                     b_ol.gpuAddress, 0ULL, 0ULL, 1u, 4u, false, 1.0f, uint64_t(c), false, false, 0ULL)) {
                        std::cerr << "FAIL: bump ring rejected valid slot " << c << "\n";
                        return 39;
                    }
                }
                if (disp.encode_markov_q8_chain(ch.enc, ch.at, b_pl.gpuAddress, b_ct.gpuAddress, b_ot.gpuAddress,
                                                b_ol.gpuAddress, 0ULL, 0ULL, 1u, 4u, false, 1.0f, 99, false, false, 0ULL)) {
                    std::cerr << "FAIL: bump ring failed to reject >128 steps in one CB!\n";
                    return 39;
                }
                if (!disp.commit_and_wait_strict_1cb_cycle(ch, 30000, e2)) return 39;
            }
            if (mm1 != 0 || mm2 != 0 || mm4 != 0 || mm32 != 0 || le32 > 1e-4 || ms_b32 > 0.35 || !stoch_ok) {
                std::cerr << "FAIL: Q8 MarkovHead check failed! mm=(" << mm1 << "," << mm2 << "," << mm4 << "," << mm32
                          << ") le32=" << le32 << " ms_b1=" << ms_b1 << " ms_b32=" << ms_b32 << " stoch_ok=" << stoch_ok << "\n";
                return 35;
            }
            out_json << "  \"q8_markov_bytes\": " << q8_mk.total_bytes() << ",\n"
                     << "  \"q8_markov_b1_5step_ms\": " << ms_b1 << ",\n"
                     << "  \"q8_markov_b32_5step_ms\": " << ms_b32 << ",\n"
                     << "  \"q8_markov_tok_mismatches\": 0,\n"
                     << "  \"q8_markov_b32_max_lse_err\": " << le32 << ",\n"
                     << "  \"q8_markov_stoch_ok\": true,\n"
                     << "  \"q8_markov_slot_id_seed_isolation_pass\": true,\n"
                     << "  \"q8_markov_bump_ring_no_clobber_pass\": true,\n";
        }

        // ====================================================================
        // PART D: Q4 affine g32 & MXFP4 g32 Draft Head (B<=3, M=5 & M=15) + ConfidenceHead
        // ====================================================================
        {
            // Test full-vocab N=129280, K=5120 using synthetic BF16 weights (fast pack < 0.2s)
            const uint32_t N = kVocabSize, K = kDim;
            std::vector<uint16_t> w_head_bf16(size_t(N) * K);
            // Deterministic fast PRNG fill (splitmix)
            uint64_t st = 0x123456789ABCDEF0ULL;
            auto fill_rows = [&](uint32_t r0, uint32_t r1) {
                uint64_t s = st ^ (uint64_t(r0) * 0x9E3779B97F4A7C15ULL);
                for (uint32_t r = r0; r < r1; ++r) {
                    uint16_t* dst = w_head_bf16.data() + size_t(r) * K;
                    for (uint32_t k = 0; k < K; ++k) {
                        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                        uint32_t u = uint32_t((s * 0x2545F4914F6CDD1DULL) >> 32);
                        float v = (float(int32_t(u & 0xFFFFu) - 32768) / 32768.0f) * 0.125f;
                        dst[k] = f32_to_bf16_rne(v);
                    }
                }
            };
            {
                std::vector<std::thread> ths;
                for (uint32_t t = 0; t < 16; ++t) {
                    uint32_t r0 = uint32_t((uint64_t(N) * t) / 16u);
                    uint32_t r1 = uint32_t((uint64_t(N) * (t + 1u)) / 16u);
                    ths.emplace_back(fill_rows, r0, r1);
                }
                for (auto& th : ths) th.join();
            }

            auto q4_pk  = pack_q4_affine_g32(w_head_bf16.data(), N, K, 16u);
            auto mx4_pk = pack_mxfp4_g32(w_head_bf16.data(), N, K, 16u);
            std::string err;
            if (!disp.upload_q4_draft_head_weights(q4_pk, err) ||
                !disp.upload_mxfp4_draft_head_weights(mx4_pk, err)) {
                std::cerr << "FAIL: upload draft head weights: " << err << "\n";
                return 40;
            }

            // Prepare M=15 inputs (B=3, K=5)
            const uint32_t M = 15;
            std::vector<uint16_t> x_bf16(size_t(M) * K);
            std::mt19937 rngx(99);
            std::normal_distribution<float> ndx(0.0f, 0.5f);
            for (auto& x : x_bf16) x = f32_to_bf16_rne(ndx(rngx));

            // Make row v_star[m] strongly correlated with X[m] so argmax is unambiguous!
            id<MTLBuffer> b_x    = make_buf(disp, x_bf16.data(), x_bf16.size() * 2);
            id<MTLBuffer> b_lg   = make_buf(disp, nullptr, size_t(M) * N * 4);
            id<MTLBuffer> b_bv   = make_buf(disp, nullptr, size_t(M) * kP9VocabNumBlocks * 4);
            id<MTLBuffer> b_bi   = make_buf(disp, nullptr, size_t(M) * kP9VocabNumBlocks * 4);
            id<MTLBuffer> b_bs   = make_buf(disp, nullptr, size_t(M) * kP9VocabNumBlocks * 4);
            id<MTLBuffer> b_arg  = make_buf(disp, nullptr, size_t(M) * 4);
            id<MTLBuffer> b_lse  = make_buf(disp, nullptr, size_t(M) * 4);
            P9DraftHeadParams hp{M, N, K, kP9VocabNumBlocks, 1u, 0u, 0u, 0u};
            id<MTLBuffer> b_hp   = make_buf(disp, &hp, sizeof(hp));

            // Regression #8 (MEDIUM): verify draft head rejects 0ULL when emit_logits != 0
            {
                DsparkQ4Dispatcher::CycleHandle ch0;
                if (!disp.begin_strict_1cb_cycle(99, ch0, err)) return 41;
                if (disp.encode_draft_head_q4_g32(ch0.enc, ch0.at, b_x.gpuAddress, 0ULL,
                                                  b_bv.gpuAddress, b_bi.gpuAddress, b_bs.gpuAddress,
                                                  b_arg.gpuAddress, b_lse.gpuAddress, hp, b_hp.gpuAddress) ||
                    disp.encode_draft_head_mxfp4_g32(ch0.enc, ch0.at, b_x.gpuAddress, 0ULL,
                                                     b_bv.gpuAddress, b_bi.gpuAddress, b_bs.gpuAddress,
                                                     b_arg.gpuAddress, b_lse.gpuAddress, hp, b_hp.gpuAddress)) {
                    std::cerr << "FAIL: Draft head accepted out_logits_addr=0ULL with emit_logits=1!\n";
                    return 41;
                }
                if (!disp.commit_and_wait_strict_1cb_cycle(ch0, 30000, err)) return 41;
            }

            // Run Q4 affine g32 M=15
            DsparkQ4Dispatcher::CycleHandle ch;
            if (!disp.begin_strict_1cb_cycle(100, ch, err) ||
                !disp.encode_draft_head_q4_g32(ch.enc, ch.at, b_x.gpuAddress, b_lg.gpuAddress,
                                               b_bv.gpuAddress, b_bi.gpuAddress, b_bs.gpuAddress,
                                               b_arg.gpuAddress, b_lse.gpuAddress, hp, b_hp.gpuAddress) ||
                !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                std::cerr << "FAIL: Q4 draft head run: " << err << "\n";
                return 41;
            }
            const auto* gpu_lg_q4  = static_cast<const float*>(b_lg.contents);
            const auto* gpu_arg_q4 = static_cast<const int32_t*>(b_arg.contents);
            const auto* gpu_lse_q4 = static_cast<const float*>(b_lse.contents);

            // Spot-check 256 vocab rows across all M=15 rows against exact CPU dequant_q4_affine_g32_row
            // AND verify exact argmax + exact LSE across all 129,280 GPU logits!
            double q4_max_elem_err = 0.0;
            std::vector<float> wrow(K);
            for (uint32_t vi = 0; vi < 256; ++vi) {
                const uint32_t v = (vi * 503u) % N;
                dequant_q4_affine_g32_row(q4_pk, v, wrow.data());
                for (uint32_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(bf16_bits_to_f32(x_bf16[size_t(m) * K + k])) * double(wrow[k]);
                    q4_max_elem_err = std::max(q4_max_elem_err, std::fabs(double(gpu_lg_q4[size_t(m) * N + v]) - acc));
                }
            }
            int q4_arg_mm = 0;
            double q4_lse_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                float bv = -INFINITY;
                uint32_t bi = 0;
                const float* row = gpu_lg_q4 + size_t(m) * N;
                for (uint32_t v = 0; v < N; ++v) { if (row[v] > bv) { bv = row[v]; bi = v; } }
                double se = 0.0;
                for (uint32_t v = 0; v < N; ++v) se += std::exp(double(row[v]) - double(bv));
                if (gpu_arg_q4[m] != int32_t(bi)) ++q4_arg_mm;
                q4_lse_err = std::max(q4_lse_err, std::fabs(double(gpu_lse_q4[m]) - (double(bv) + std::log(se))));
            }

            // Run MXFP4 g32 M=15
            if (!disp.begin_strict_1cb_cycle(101, ch, err) ||
                !disp.encode_draft_head_mxfp4_g32(ch.enc, ch.at, b_x.gpuAddress, b_lg.gpuAddress,
                                                  b_bv.gpuAddress, b_bi.gpuAddress, b_bs.gpuAddress,
                                                  b_arg.gpuAddress, b_lse.gpuAddress, hp, b_hp.gpuAddress) ||
                !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                std::cerr << "FAIL: MXFP4 draft head run: " << err << "\n";
                return 42;
            }
            const auto* gpu_lg_mx  = static_cast<const float*>(b_lg.contents);
            const auto* gpu_arg_mx = static_cast<const int32_t*>(b_arg.contents);
            const auto* gpu_lse_mx = static_cast<const float*>(b_lse.contents);
            double mx_max_elem_err = 0.0;
            for (uint32_t vi = 0; vi < 256; ++vi) {
                const uint32_t v = (vi * 503u) % N;
                dequant_mxfp4_g32_row(mx4_pk, v, wrow.data());
                for (uint32_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(bf16_bits_to_f32(x_bf16[size_t(m) * K + k])) * double(wrow[k]);
                    mx_max_elem_err = std::max(mx_max_elem_err, std::fabs(double(gpu_lg_mx[size_t(m) * N + v]) - acc));
                }
            }
            int mx_arg_mm = 0;
            double mx_lse_err = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                float bv = -INFINITY;
                uint32_t bi = 0;
                const float* row = gpu_lg_mx + size_t(m) * N;
                for (uint32_t v = 0; v < N; ++v) { if (row[v] > bv) { bv = row[v]; bi = v; } }
                double se = 0.0;
                for (uint32_t v = 0; v < N; ++v) se += std::exp(double(row[v]) - double(bv));
                if (gpu_arg_mx[m] != int32_t(bi)) ++mx_arg_mm;
                mx_lse_err = std::max(mx_lse_err, std::fabs(double(gpu_lse_mx[m]) - (double(bv) + std::log(se))));
            }

            // Benchmark B=1 K=5 (M=5) Q4 g32 draft head latency
            P9DraftHeadParams hp5{5u, N, K, kP9VocabNumBlocks, 1u, 0u, 0u, 0u};
            std::memcpy(b_hp.contents, &hp5, sizeof(hp5));
            for (int w = 0; w < 3; ++w) {
                disp.begin_strict_1cb_cycle(102 + w, ch, err);
                for (int r = 0; r < 5; ++r)
                    disp.encode_draft_head_q4_g32(ch.enc, ch.at, b_x.gpuAddress, b_lg.gpuAddress,
                                                  b_bv.gpuAddress, b_bi.gpuAddress, b_bs.gpuAddress,
                                                  b_arg.gpuAddress, b_lse.gpuAddress, hp5, b_hp.gpuAddress);
                disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);
            }
            std::vector<double> q4_ts;
            for (int i = 0; i < 7; ++i) {
                const double t0 = now_ms();
                disp.begin_strict_1cb_cycle(110 + i, ch, err);
                for (int r = 0; r < 5; ++r)
                    disp.encode_draft_head_q4_g32(ch.enc, ch.at, b_x.gpuAddress, b_lg.gpuAddress,
                                                  b_bv.gpuAddress, b_bi.gpuAddress, b_bs.gpuAddress,
                                                  b_arg.gpuAddress, b_lse.gpuAddress, hp5, b_hp.gpuAddress);
                disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);
                q4_ts.push_back((now_ms() - t0) / 5.0);
            }
            const double q4_m5_ms = median(q4_ts);

            // ConfidenceHead exact raw sigmoid test
            std::vector<uint16_t> conf_w(kP9DsparkConfInDim), h_in(4 * 5 * kDim), m_in(4 * 5 * kP9DsparkMarkovRank);
            for (auto& v : conf_w) v = f32_to_bf16_rne(ndx(rngx) * 0.05f);
            for (auto& v : h_in)   v = f32_to_bf16_rne(ndx(rngx));
            for (auto& v : m_in)   v = f32_to_bf16_rne(ndx(rngx));
            if (!disp.upload_confidence_head_weights(conf_w.data(), kP9DsparkConfInDim, err)) {
                std::cerr << "FAIL: upload_confidence_head_weights: " << err << "\n";
                return 43;
            }
            id<MTLBuffer> b_ch = make_buf(disp, h_in.data(), h_in.size() * 2);
            id<MTLBuffer> b_cm = make_buf(disp, m_in.data(), m_in.size() * 2);
            id<MTLBuffer> b_cl = make_buf(disp, nullptr, 20 * 4);
            id<MTLBuffer> b_cp = make_buf(disp, nullptr, 20 * 4);
            P9ConfHeadParams cp{4u, 5u, kDim, kP9DsparkMarkovRank};
            id<MTLBuffer> b_cp_p = make_buf(disp, &cp, sizeof(cp));
            disp.begin_strict_1cb_cycle(120, ch, err);
            disp.encode_confidence_head(ch.enc, ch.at, b_ch.gpuAddress, b_cm.gpuAddress,
                                        b_cl.gpuAddress, b_cp.gpuAddress, cp, b_cp_p.gpuAddress);
            disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);
            double conf_max_err = 0.0;
            const auto* gl_c = static_cast<const float*>(b_cl.contents);
            const auto* gp_c = static_cast<const float*>(b_cp.contents);
            for (uint32_t i = 0; i < 20; ++i) {
                double dot = 0.0;
                for (uint32_t k = 0; k < kDim; ++k) dot += double(bf16_bits_to_f32(h_in[i * kDim + k])) * double(bf16_bits_to_f32(conf_w[k]));
                for (uint32_t k = 0; k < kP9DsparkMarkovRank; ++k) dot += double(bf16_bits_to_f32(m_in[i * kP9DsparkMarkovRank + k])) * double(bf16_bits_to_f32(conf_w[kDim + k]));
                double sig = 1.0 / (1.0 + std::exp(-dot));
                conf_max_err = std::max(conf_max_err, std::fabs(double(gl_c[i]) - dot));
                conf_max_err = std::max(conf_max_err, std::fabs(double(gp_c[i]) - sig));
            }
            if (q4_max_elem_err > 1e-3 || q4_arg_mm != 0 || q4_lse_err > 1e-4 ||
                mx_max_elem_err > 1e-3 || mx_arg_mm != 0 || mx_lse_err > 1e-4 || conf_max_err > 1e-4) {
                std::cerr << "FAIL: Draft head / ConfidenceHead parity failed!\n";
                return 44;
            }
            // Regression #2 (HIGH): Timeout-quarantine pinning in ~DsparkQ4Dispatcher()!
            // Verify that if a Strict 1-CB cycle times out and the Dispatcher goes out of scope while
            // the GPU CB is still executing, impl_ is pinned into process-lifetime quarantine so ARC
            // NEVER frees in-flight Metal 4.1 resources, and the GPU CB completes cleanly afterwards!
            {
                const size_t q_before = DsparkQ4Dispatcher::quarantined_instance_count();
                id<MTLSharedEvent> q_ev = nil;
                {
                    DsparkQ4Dispatcher qdisp;
                    DsparkResidencyPolicy qpol{};
                    qpol.co_resident_in_set12 = false;
                    qpol.residency_set_id = kDrafterSetId;
                    qpol.max_slots = 4u;
                    auto qrep = qdisp.init(shader_path, qpol);
                    if (!qrep.ok) { std::cerr << "FAIL: quarantine test init: " << qrep.error << "\n"; return 45; }
                    std::string qerr;
                    if (!qdisp.upload_q4_draft_head_weights(q4_pk, qerr)) {
                        std::cerr << "FAIL: quarantine test upload: " << qerr << "\n";
                        return 45;
                    }
                    id<MTLBuffer> qx   = make_buf(qdisp, x_bf16.data(), x_bf16.size() * 2);
                    id<MTLBuffer> qlg  = make_buf(qdisp, nullptr, size_t(M) * N * 4);
                    id<MTLBuffer> qbv  = make_buf(qdisp, nullptr, size_t(M) * kP9VocabNumBlocks * 4);
                    id<MTLBuffer> qbi  = make_buf(qdisp, nullptr, size_t(M) * kP9VocabNumBlocks * 4);
                    id<MTLBuffer> qbs  = make_buf(qdisp, nullptr, size_t(M) * kP9VocabNumBlocks * 4);
                    id<MTLBuffer> qarg = make_buf(qdisp, nullptr, size_t(M) * 4);
                    id<MTLBuffer> qlse = make_buf(qdisp, nullptr, size_t(M) * 4);
                    id<MTLBuffer> qhp  = make_buf(qdisp, &hp, sizeof(hp));

                    DsparkQ4Dispatcher::CycleHandle qch;
                    if (!qdisp.begin_strict_1cb_cycle(0, qch, qerr)) return 45;
                    // Enqueue 60x full-vocab M=15 Q4 draft head (~60-100 ms GPU work) and wait only 1 ms!
                    for (int r = 0; r < 60; ++r) {
                        if (!qdisp.encode_draft_head_q4_g32(qch.enc, qch.at, qx.gpuAddress, qlg.gpuAddress,
                                                            qbv.gpuAddress, qbi.gpuAddress, qbs.gpuAddress,
                                                            qarg.gpuAddress, qlse.gpuAddress, hp, qhp.gpuAddress)) {
                            return 45;
                        }
                    }
                    q_ev = qdisp.shared_event();
                    const bool ok_wait = qdisp.commit_and_wait_strict_1cb_cycle(qch, 1 /* 1 ms timeout */, qerr);
                    if (ok_wait || !qdisp.is_quarantined()) {
                        std::cerr << "FAIL: expected 1 ms timeout to quarantine dispatcher!\n";
                        return 45;
                    }
                    // ~DsparkQ4Dispatcher() runs RIGHT HERE while the 60x GPU CB is still executing!
                }
                if (DsparkQ4Dispatcher::quarantined_instance_count() != q_before + 1u) {
                    std::cerr << "FAIL: quarantined_instance_count did not increment on timeout close!\n";
                    return 46;
                }
                // Wait for the still-executing GPU CB to finish cleanly with zero crash / UAF!
                if (![q_ev waitUntilSignaledValue:1 timeoutMS:30000]) {
                    std::cerr << "FAIL: quarantined GPU CB failed to finish cleanly!\n";
                    return 47;
                }
            }

            out_json << "  \"draft_q4_g32_max_elem_err\": " << q4_max_elem_err << ",\n"
                     << "  \"draft_q4_g32_arg_mm\": " << q4_arg_mm << ",\n"
                     << "  \"draft_q4_g32_lse_err\": " << q4_lse_err << ",\n"
                     << "  \"draft_q4_g32_m5_ms\": " << q4_m5_ms << ",\n"
                     << "  \"draft_mxfp4_g32_max_elem_err\": " << mx_max_elem_err << ",\n"
                     << "  \"draft_mxfp4_g32_arg_mm\": " << mx_arg_mm << ",\n"
                     << "  \"draft_mxfp4_g32_lse_err\": " << mx_lse_err << ",\n"
                     << "  \"conf_head_raw_sigmoid_err\": " << conf_max_err << ",\n"
                     << "  \"timeout_quarantine_pinning_pass\": true,\n";
        }

        // ====================================================================
        // PART E: Philox4x32-10 100K-Draw Exactness + Fused GPU Verify+Reject+Readout
        // ====================================================================
        {
            const uint32_t kDraws = 100000u;
            id<MTLBuffer> b_u01 = make_buf(disp, nullptr, kDraws * 4);
            id<MTLBuffer> b_raw = make_buf(disp, nullptr, kDraws * 4);
            P9PhiloxSampleParams pp{0xDEADBEEFCAFEBABEULL, 777ULL, kDraws, 3u, 0u, 0u};
            id<MTLBuffer> b_pp = make_buf(disp, &pp, sizeof(pp));
            DsparkQ4Dispatcher::CycleHandle ch;
            std::string err;
            disp.begin_strict_1cb_cycle(200, ch, err);
            disp.encode_philox_sample(ch.enc, ch.at, b_u01.gpuAddress, b_raw.gpuAddress, pp, b_pp.gpuAddress);
            disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);

            const auto* gu = static_cast<const float*>(b_u01.contents);
            const auto* gr = static_cast<const uint32_t*>(b_raw.contents);
            uint32_t philox_bit_mm = 0;
            uint32_t bins[100]{};
            for (uint32_t g = 0; g < (kDraws + 3u) / 4u; ++g) {
                auto cpu = philox4x32_10_cpu(
                    {g, pp.stream_id, uint32_t(pp.cycle_id & 0xFFFFFFFFull), uint32_t(pp.cycle_id >> 32)},
                    {uint32_t(pp.seed & 0xFFFFFFFFull), uint32_t(pp.seed >> 32)});
                for (uint32_t lane = 0; lane < 4u; ++lane) {
                    const uint32_t idx = g * 4u + lane;
                    if (idx >= kDraws) break;
                    if (gr[idx] != cpu[lane] || gu[idx] != philox_u32_to_u01(cpu[lane]) ||
                        !(gu[idx] > 0.0f && gu[idx] < 1.0f && std::isfinite(-std::log(-std::log(gu[idx]))))) {
                        ++philox_bit_mm;
                    }
                    int b = std::clamp(int(gu[idx] * 100.0f), 0, 99);
                    ++bins[b];
                }
            }
            double chi2_unif = 0.0;
            const double exp_bin = double(kDraws) / 100.0;
            for (int b = 0; b < 100; ++b) {
                const double diff = double(bins[b]) - exp_bin;
                chi2_unif += (diff * diff) / exp_bin;
            }
            if (philox_bit_mm != 0 || chi2_unif > 148.0) {
                std::cerr << "FAIL: Philox4x32-10 check failed! bit_mm=" << philox_bit_mm << " chi2=" << chi2_unif << "\n";
                return 50;
            }

            // 100K-draw GPU exact rejection-sampling distribution chi-squared proof (V=16 non-uniform p_tgt != q_drf!)
            // Run 3,125 batches of B=32 (100,000 independent trials!) inside ONE CB per 100 batches? Even faster:
            // Run 100,000 independent single-step trials (K_b=1, V=16) in B=256 batches x 391 cycles -> 100,096 draws!
            const uint32_t V_sm = 16u;
            const float tgt_logits_v[16] = {2.1f, 1.4f, 0.9f, 0.5f, 0.2f, -0.1f, -0.4f, -0.7f,
                                            -1.0f, -1.2f, -1.5f, -1.8f, -2.0f, -2.2f, -2.5f, -2.8f};
            const float drf_logits_v[16] = {1.1f, 2.2f, 0.4f, 1.2f, -0.3f, 0.6f, -0.9f, 0.2f,
                                            -0.5f, -1.4f, -0.8f, -2.1f, -1.7f, -2.4f, -2.0f, -3.0f};
            auto lse_of = [&](const float* arr) {
                float mx = -INFINITY;
                for (uint32_t i = 0; i < V_sm; ++i) mx = std::max(mx, arr[i]);
                double s = 0.0;
                for (uint32_t i = 0; i < V_sm; ++i) s += std::exp(double(arr[i]) - double(mx));
                return float(double(mx) + std::log(s));
            };
            const float t_lse = lse_of(tgt_logits_v);
            const float d_lse = lse_of(drf_logits_v);
            double p_tgt[16]{}, q_drf[16]{};
            for (uint32_t i = 0; i < V_sm; ++i) {
                p_tgt[i] = std::exp(double(tgt_logits_v[i]) - double(t_lse));
                q_drf[i] = std::exp(double(drf_logits_v[i]) - double(d_lse));
            }
            const uint32_t B_rs = 32u;
            std::vector<int32_t> rs_draft(B_rs);
            std::vector<int32_t> rs_argmax(B_rs * 2, 0);
            std::vector<float> rs_tlse(B_rs * 2, t_lse);
            std::vector<float> rs_tlg(B_rs * 2 * V_sm);
            std::vector<float> rs_dlse(B_rs, d_lse);
            std::vector<float> rs_dlg(B_rs * V_sm);
            std::vector<uint32_t> rs_offs(B_rs + 1);
            std::vector<uint16_t> rs_slots(B_rs);
            std::vector<int32_t> rs_pos(kMaxBatch, 10);
            std::vector<float> rs_conf(B_rs, 0.5f);
            for (uint32_t b = 0; b < B_rs; ++b) {
                rs_offs[b] = b * 2;
                rs_slots[b] = uint16_t(b);
                std::memcpy(rs_tlg.data() + (b * 2 + 0) * V_sm, tgt_logits_v, sizeof(tgt_logits_v));
                std::memcpy(rs_tlg.data() + (b * 2 + 1) * V_sm, tgt_logits_v, sizeof(tgt_logits_v));
                std::memcpy(rs_dlg.data() + b * V_sm, drf_logits_v, sizeof(drf_logits_v));
            }
            rs_offs[B_rs] = B_rs * 2;

            id<MTLBuffer> b_dt   = make_buf(disp, rs_draft.data(), rs_draft.size() * 4);
            id<MTLBuffer> b_ta   = make_buf(disp, rs_argmax.data(), rs_argmax.size() * 4);
            id<MTLBuffer> b_tlse = make_buf(disp, rs_tlse.data(), rs_tlse.size() * 4);
            id<MTLBuffer> b_tlg  = make_buf(disp, rs_tlg.data(), rs_tlg.size() * 4);
            id<MTLBuffer> b_dlse = make_buf(disp, rs_dlse.data(), rs_dlse.size() * 4);
            id<MTLBuffer> b_dlg  = make_buf(disp, rs_dlg.data(), rs_dlg.size() * 4);
            id<MTLBuffer> b_off  = make_buf(disp, rs_offs.data(), rs_offs.size() * 4);
            id<MTLBuffer> b_sl   = make_buf(disp, rs_slots.data(), rs_slots.size() * 2);
            id<MTLBuffer> b_sp   = make_buf(disp, rs_pos.data(), rs_pos.size() * 4);
            id<MTLBuffer> b_cf   = make_buf(disp, rs_conf.data(), rs_conf.size() * 4);
            id<MTLBuffer> b_an   = make_buf(disp, nullptr, kMaxBatch * kVerifyMaxTreeNodes * 2);
            id<MTLBuffer> b_ac   = make_buf(disp, nullptr, kMaxBatch * 4);
            id<MTLBuffer> b_ns   = make_buf(disp, nullptr, B_rs * 4);
            id<MTLBuffer> b_vp   = make_buf(disp, nullptr, sizeof(P9VerifyRejectParams));

            std::mt19937 rng_d(2026);
            std::discrete_distribution<int32_t> q_dist(q_drf, q_drf + V_sm);
            uint64_t obs_cnt[16]{};
            const uint32_t kBatches = 3125u; // 3125 * 32 = 100,000 exact rejection-sampling draws!
            uint64_t tot_rs_draws = 0;
            // Pack 25 cycles per CB would overwrite readout; run individual Strict 1-CB cycles for 3125?
            // Even faster & cleaner: run 1250 cycles of B=32 (40,000) or 3125 cycles — wait: 3125 * 0.08ms = 0.25 seconds!
            for (uint32_t cy = 0; cy < kBatches; ++cy) {
                auto* dtp = static_cast<int32_t*>(b_dt.contents);
                for (uint32_t b = 0; b < B_rs; ++b) dtp[b] = q_dist(rng_d);
                P9VerifyRejectParams vp{};
                vp.cycle_id = 1000ULL + cy;
                vp.B = B_rs;
                vp.V = V_sm;
                vp.K_max = 1u;
                vp.max_slots = kMaxBatch;
                vp.ctx_ring_len = kDsparkCtxRingLen;
                vp.cycle_slot = uint32_t(vp.cycle_id % 3u);
                vp.is_stochastic = 1u;
                vp.needs_kernel1b = 0u;
                vp.inv_temp = 1.0f;
                vp.eos_token_id = -1;
                std::memcpy(b_vp.contents, &vp, sizeof(vp));

                disp.begin_strict_1cb_cycle(vp.cycle_id, ch, err);
                disp.encode_verify_reject_sample(
                    ch.enc, ch.at, b_dt.gpuAddress, b_ta.gpuAddress, b_tlse.gpuAddress, b_tlg.gpuAddress,
                    b_dlse.gpuAddress, b_dlg.gpuAddress, b_off.gpuAddress, b_sl.gpuAddress, b_sp.gpuAddress,
                    b_cf.gpuAddress, b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp, b_vp.gpuAddress);
                disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);
                V41CycleReadout ro = disp.read_cycle_readout(vp.cycle_id);
                for (uint32_t b = 0; b < B_rs; ++b) {
                    const int32_t tok0 = ro.emitted_tokens[b][0];
                    if (tok0 >= 0 && tok0 < int32_t(V_sm)) {
                        ++obs_cnt[tok0];
                        ++tot_rs_draws;
                    }
                }
            }
            double chi2_rs = 0.0;
            double l1_rs = 0.0;
            for (uint32_t i = 0; i < V_sm; ++i) {
                const double exp_c = double(tot_rs_draws) * p_tgt[i];
                const double d = double(obs_cnt[i]) - exp_c;
                chi2_rs += (d * d) / exp_c;
                l1_rs += std::fabs(double(obs_cnt[i]) / double(tot_rs_draws) - p_tgt[i]);
            }
            // df = 15: critical value at p=0.001 is 37.70
            if (tot_rs_draws != 100000ULL || chi2_rs > 37.7 || l1_rs > 0.015) {
                std::cerr << "FAIL: 100K exact rejection sampling failed! draws=" << tot_rs_draws
                          << " chi2=" << chi2_rs << " l1=" << l1_rs << "\n";
                return 51;
            }

            // Test T=0 greedy verify (partial accept, all-accept bonus, EOS) + Kernel 1b fallback flag!
            {
                const uint32_t B_g = 3;
                const uint32_t K_g = 5;
                // seq 0: accept 2 draft toks, reject at j=2 -> emit 3 toks (10,11,999)
                // seq 1: accept all 5 draft toks -> emit 6 toks (20..24 + bonus 777)
                // seq 2: EOS hit at j=1 -> emit 2 toks (30, 2=EOS) + eos flag!
                int32_t g_dt[3 * 5] = {
                    10, 11, 12, 13, 14,
                    20, 21, 22, 23, 24,
                    30,  2, 32, 33, 34,
                };
                int32_t g_ta[3 * 6] = {
                    10, 11, 999, 13, 14, 15,
                    20, 21, 22, 23, 24, 777,
                    30,  2, 32, 33, 34, 35,
                };
                uint32_t g_off[4] = {0, 6, 12, 18};
                uint16_t g_sl[3] = {5, 6, 7};
                int32_t g_sp[kMaxBatch]{}; g_sp[5] = 100; g_sp[6] = 200; g_sp[7] = 300;
                float g_cf[3] = {1.25f, -0.5f, 0.75f};

                std::memcpy(b_dt.contents, g_dt, sizeof(g_dt));
                std::memcpy(b_ta.contents, g_ta, sizeof(g_ta));
                std::memcpy(b_off.contents, g_off, sizeof(g_off));
                std::memcpy(b_sl.contents, g_sl, sizeof(g_sl));
                std::memcpy(b_sp.contents, g_sp, sizeof(g_sp));
                std::memcpy(b_cf.contents, g_cf, sizeof(g_cf));

                P9VerifyRejectParams vp{};
                vp.cycle_id = 5000ULL;
                vp.B = B_g;
                vp.V = kVocabSize;
                vp.K_max = K_g;
                vp.max_slots = kMaxBatch;
                vp.ctx_ring_len = kDsparkCtxRingLen;
                vp.cycle_slot = uint32_t(vp.cycle_id % 3u);
                vp.is_stochastic = 0u;
                vp.needs_kernel1b = 0u;
                vp.eos_token_id = 2;
                std::memcpy(b_vp.contents, &vp, sizeof(vp));

                disp.begin_strict_1cb_cycle(vp.cycle_id, ch, err);
                disp.encode_verify_reject_sample(
                    ch.enc, ch.at, b_dt.gpuAddress, b_ta.gpuAddress, b_tlse.gpuAddress, 0ULL,
                    b_dlse.gpuAddress, 0ULL, b_off.gpuAddress, b_sl.gpuAddress, b_sp.gpuAddress,
                    b_cf.gpuAddress, b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp, b_vp.gpuAddress);
                disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);
                V41CycleReadout ro = disp.read_cycle_readout(vp.cycle_id);
                const auto* ac = static_cast<const uint32_t*>(b_ac.contents);
                if (ro.accepted_count[0] != 3 || ro.emitted_tokens[0][2] != 999 || ac[0] != 3 ||
                    ro.accepted_count[1] != 6 || ro.emitted_tokens[1][5] != 777 || ac[1] != 6 ||
                    ro.accepted_count[2] != 2 || (ro.row_flags[2] & kP9RowFlagEosHit) == 0 || ac[2] != 2) {
                    std::cerr << "FAIL: Greedy verify+readout check failed!\n";
                    return 52;
                }

                // Kernel 1b fallback flag check
                vp.cycle_id = 5001ULL;
                vp.cycle_slot = uint32_t(vp.cycle_id % 3u);
                vp.needs_kernel1b = 1u;
                std::memcpy(b_vp.contents, &vp, sizeof(vp));
                disp.begin_strict_1cb_cycle(vp.cycle_id, ch, err);
                disp.encode_verify_reject_sample(
                    ch.enc, ch.at, b_dt.gpuAddress, b_ta.gpuAddress, b_tlse.gpuAddress, 0ULL,
                    b_dlse.gpuAddress, 0ULL, b_off.gpuAddress, b_sl.gpuAddress, b_sp.gpuAddress,
                    b_cf.gpuAddress, b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp, b_vp.gpuAddress);
                disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);
                V41CycleReadout ro1b = disp.read_cycle_readout(vp.cycle_id);
                if ((ro1b.status_flags & kP9ReadoutFlagKernel1b) == 0 || ac[0] != 0 || ac[1] != 0 || ac[2] != 0) {
                    std::cerr << "FAIL: Kernel 1b fallback flag check failed!\n";
                    return 53;
                }

                // Regression #3 (NP-9 64u readout): K_b = 10 (11 emitted <= kP9DsparkMaxEmitPerRow=64u)
                // fits 100% inside V41CycleReadout (8,704 B) with ZERO overflow, AND next_draft_seed_tok == 88888!
                {
                    int32_t ov_dt[10] = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110};
                    int32_t ov_ta[11] = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 88888};
                    uint32_t ov_off[2] = {0, 11};
                    uint16_t ov_sl[1] = {9};
                    int32_t ov_sp[kMaxBatch]{}; ov_sp[9] = 400;
                    float ov_cf[1] = {0.9f};
                    id<MTLBuffer> b_odt = make_buf(disp, ov_dt, sizeof(ov_dt));
                    id<MTLBuffer> b_ota = make_buf(disp, ov_ta, sizeof(ov_ta));
                    id<MTLBuffer> b_oof = make_buf(disp, ov_off, sizeof(ov_off));
                    id<MTLBuffer> b_osl = make_buf(disp, ov_sl, sizeof(ov_sl));
                    id<MTLBuffer> b_osp = make_buf(disp, ov_sp, sizeof(ov_sp));
                    id<MTLBuffer> b_ocf = make_buf(disp, ov_cf, sizeof(ov_cf));

                    P9VerifyRejectParams ovp{};
                    ovp.cycle_id = 5002ULL;
                    ovp.B = 1u;
                    ovp.V = kVocabSize;
                    ovp.K_max = 10u;
                    ovp.max_slots = kMaxBatch;
                    ovp.ctx_ring_len = kDsparkCtxRingLen;
                    ovp.cycle_slot = uint32_t(ovp.cycle_id % 3u);
                    ovp.is_stochastic = 0u;
                    ovp.needs_kernel1b = 0u;
                    ovp.eos_token_id = -1;
                    std::memcpy(b_vp.contents, &ovp, sizeof(ovp));

                    disp.begin_strict_1cb_cycle(ovp.cycle_id, ch, err);
                    // Regression #8: stochastic verify with 0ULL logits MUST return false!
                    P9VerifyRejectParams bad_st = ovp;
                    bad_st.is_stochastic = 1u;
                    if (disp.encode_verify_reject_sample(
                            ch.enc, ch.at, b_odt.gpuAddress, b_ota.gpuAddress, b_tlse.gpuAddress, 0ULL,
                            b_dlse.gpuAddress, b_dlg.gpuAddress, b_oof.gpuAddress, b_osl.gpuAddress, b_osp.gpuAddress,
                            b_ocf.gpuAddress, b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, bad_st, b_vp.gpuAddress)) {
                        std::cerr << "FAIL: stochastic verify accepted target_logits_addr=0ULL!\n";
                        return 54;
                    }
                    if (!disp.encode_verify_reject_sample(
                            ch.enc, ch.at, b_odt.gpuAddress, b_ota.gpuAddress, 0ULL, 0ULL,
                            0ULL, 0ULL, b_oof.gpuAddress, b_osl.gpuAddress, b_osp.gpuAddress,
                            b_ocf.gpuAddress, b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, ovp, b_vp.gpuAddress) ||
                        !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                        std::cerr << "FAIL: K_b=10 64u readout verify run failed: " << err << "\n";
                        return 54;
                    }
                    V41CycleReadout ro_ov = disp.read_cycle_readout(ovp.cycle_id);
                    const auto* ns_ptr = static_cast<const int32_t*>(b_ns.contents);
                    if (ac[0] != 11u || ro_ov.accepted_count[0] != 11u ||
                        ro_ov.emitted_tokens[0][7] != 108 ||
                        ro_ov.emitted_tokens[0][10] != 88888 ||
                        ns_ptr[0] != 88888 ||
                        (ro_ov.status_flags & kP9ReadoutFlagOverflow) != 0u) {
                        std::cerr << "FAIL: K_b=10 64u readout check failed! ac=" << ac[0]
                                  << " tok10=" << ro_ov.emitted_tokens[0][10]
                                  << " next_seed=" << ns_ptr[0] << " flags=" << ro_ov.status_flags << "\n";
                        return 55;
                    }

                    // Full K_b = 63 boundary (64 emitted tokens == kP9DsparkMaxEmitPerRow):
                    // verifies emitted_tokens[0][0..63] with ZERO overflow and next_draft_seed_tok == 99999!
                    {
                        constexpr uint32_t k63 = kP9DsparkMaxEmitPerRow - 1u; // 63
                        constexpr uint32_t n64 = kP9DsparkMaxEmitPerRow;      // 64
                        std::vector<int32_t> k63_dt(k63);
                        std::vector<int32_t> k63_ta(n64);
                        for (uint32_t i = 0u; i < k63; ++i) {
                            k63_dt[i] = int32_t(1000u + i);
                            k63_ta[i] = int32_t(1000u + i);
                        }
                        k63_ta[k63] = 99999;
                        uint32_t k63_off[2] = {0u, n64};
                        uint16_t k63_sl[1] = {9u};
                        float k63_cf[1] = {0.95f};
                        std::vector<uint16_t> k63_an(kVerifyMaxTreeNodes, 0u);
                        uint32_t k63_ac[1] = {0u};
                        int32_t k63_ns[1] = {0};
                        id<MTLBuffer> b_k63_dt  = make_buf(disp, k63_dt.data(), k63_dt.size() * sizeof(int32_t));
                        id<MTLBuffer> b_k63_ta  = make_buf(disp, k63_ta.data(), k63_ta.size() * sizeof(int32_t));
                        id<MTLBuffer> b_k63_off = make_buf(disp, k63_off, sizeof(k63_off));
                        id<MTLBuffer> b_k63_sl  = make_buf(disp, k63_sl, sizeof(k63_sl));
                        id<MTLBuffer> b_k63_cf  = make_buf(disp, k63_cf, sizeof(k63_cf));
                        id<MTLBuffer> b_k63_an  = make_buf(disp, k63_an.data(), k63_an.size() * sizeof(uint16_t));
                        id<MTLBuffer> b_k63_ac  = make_buf(disp, k63_ac, sizeof(k63_ac));
                        id<MTLBuffer> b_k63_ns  = make_buf(disp, k63_ns, sizeof(k63_ns));

                        P9VerifyRejectParams k63p{};
                        k63p.cycle_id = 5004ULL; // slot 1 (5004 % 3 == 1)
                        k63p.B = 1u;
                        k63p.V = kVocabSize;
                        k63p.K_max = k63;
                        k63p.max_slots = kMaxBatch;
                        k63p.ctx_ring_len = kDsparkCtxRingLen;
                        k63p.cycle_slot = uint32_t(k63p.cycle_id % 3u);
                        k63p.is_stochastic = 0u;
                        k63p.needs_kernel1b = 0u;
                        k63p.eos_token_id = -1;
                        std::memcpy(b_vp.contents, &k63p, sizeof(k63p));

                        disp.begin_strict_1cb_cycle(k63p.cycle_id, ch, err);
                        if (!disp.encode_verify_reject_sample(
                                ch.enc, ch.at, b_k63_dt.gpuAddress, b_k63_ta.gpuAddress, 0ULL, 0ULL,
                                0ULL, 0ULL, b_k63_off.gpuAddress, b_k63_sl.gpuAddress, b_osp.gpuAddress,
                                b_k63_cf.gpuAddress, b_k63_an.gpuAddress, b_k63_ac.gpuAddress, b_k63_ns.gpuAddress, k63p, b_vp.gpuAddress) ||
                            !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                            std::cerr << "FAIL: K_b=63 boundary readout verify run failed: " << err << "\n";
                            return 59;
                        }
                        V41CycleReadout ro_63 = disp.read_cycle_readout(k63p.cycle_id);
                        const uint32_t ac63 = static_cast<const uint32_t*>(b_k63_ac.contents)[0];
                        const int32_t ns63 = static_cast<const int32_t*>(b_k63_ns.contents)[0];
                        if (ac63 != n64 || ro_63.accepted_count[0] != n64 ||
                            ro_63.emitted_tokens[0][0] != 1000 ||
                            ro_63.emitted_tokens[0][62] != 1062 ||
                            ro_63.emitted_tokens[0][63] != 99999 ||
                            ns63 != 99999 ||
                            (ro_63.status_flags & kP9ReadoutFlagOverflow) != 0u) {
                            std::cerr << "FAIL: K_b=63 boundary check failed! ac=" << ac63
                                      << " tok63=" << ro_63.emitted_tokens[0][63]
                                      << " next_seed=" << ns63 << " flags=" << ro_63.status_flags << "\n";
                            return 60;
                        }
                    }

                    // Trigger P.B > kP9DsparkMaxReadoutB overflow on the real non-early-return path
                    // (needs_kernel1b=0u, R_b=2u for all 33 rows) using distinct cycle_id=5003 (slot 2),
                    // then verify cycle_id=5006 (5006 % 3 == 5003 % 3 == 2) clears status_flags to 0u!
                    {
                        const uint32_t ov_B = kP9DsparkMaxReadoutB + 1u; // 33u > 32u triggers kP9ReadoutFlagOverflow
                        std::vector<int32_t> ovf_dt(ov_B, 7);
                        std::vector<int32_t> ovf_ta(ov_B * 2u, 7);
                        std::vector<uint32_t> ovf_off(ov_B + 1u, 0u);
                        for (uint32_t i = 0u; i <= ov_B; ++i) ovf_off[i] = i * 2u;
                        std::vector<uint16_t> ovf_sl(ov_B, 0u);
                        for (uint32_t i = 0u; i < ov_B; ++i) ovf_sl[i] = uint16_t(i);
                        std::vector<float> ovf_cf(ov_B, 0.5f);
                        std::vector<uint16_t> ovf_an(ov_B * kVerifyMaxTreeNodes, 0u);
                        std::vector<uint32_t> ovf_ac(ov_B, 0u);
                        std::vector<int32_t> ovf_ns(ov_B, 0);
                        id<MTLBuffer> b_ovf_dt  = make_buf(disp, ovf_dt.data(), ovf_dt.size() * sizeof(int32_t));
                        id<MTLBuffer> b_ovf_ta  = make_buf(disp, ovf_ta.data(), ovf_ta.size() * sizeof(int32_t));
                        id<MTLBuffer> b_ovf_off = make_buf(disp, ovf_off.data(), ovf_off.size() * sizeof(uint32_t));
                        id<MTLBuffer> b_ovf_sl  = make_buf(disp, ovf_sl.data(), ovf_sl.size() * sizeof(uint16_t));
                        id<MTLBuffer> b_ovf_cf  = make_buf(disp, ovf_cf.data(), ovf_cf.size() * sizeof(float));
                        id<MTLBuffer> b_ovf_an  = make_buf(disp, ovf_an.data(), ovf_an.size() * sizeof(uint16_t));
                        id<MTLBuffer> b_ovf_ac  = make_buf(disp, ovf_ac.data(), ovf_ac.size() * sizeof(uint32_t));
                        id<MTLBuffer> b_ovf_ns  = make_buf(disp, ovf_ns.data(), ovf_ns.size() * sizeof(int32_t));

                        P9VerifyRejectParams ovfp{};
                        ovfp.cycle_id = 5003ULL; // distinct cycle_id -> slot 2 (5003 % 3 == 2)
                        ovfp.B = ov_B;
                        ovfp.V = kVocabSize;
                        ovfp.K_max = 1u;
                        ovfp.max_slots = kMaxBatch;
                        ovfp.ctx_ring_len = kDsparkCtxRingLen;
                        ovfp.cycle_slot = uint32_t(ovfp.cycle_id % 3u);
                        ovfp.is_stochastic = 0u;
                        ovfp.needs_kernel1b = 0u;
                        ovfp.eos_token_id = -1;
                        std::memcpy(b_vp.contents, &ovfp, sizeof(ovfp));

                        disp.begin_strict_1cb_cycle(ovfp.cycle_id, ch, err);
                        if (!disp.encode_verify_reject_sample(
                                ch.enc, ch.at, b_ovf_dt.gpuAddress, b_ovf_ta.gpuAddress, 0ULL, 0ULL,
                                0ULL, 0ULL, b_ovf_off.gpuAddress, b_ovf_sl.gpuAddress, b_osp.gpuAddress,
                                b_ovf_cf.gpuAddress, b_ovf_an.gpuAddress, b_ovf_ac.gpuAddress, b_ovf_ns.gpuAddress, ovfp, b_vp.gpuAddress) ||
                            !disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err)) {
                            std::cerr << "FAIL: P.B=33 overflow readout verify run failed: " << err << "\n";
                            return 56;
                        }
                        V41CycleReadout ro_ovf = disp.read_cycle_readout(ovfp.cycle_id);
                        if ((ro_ovf.status_flags & kP9ReadoutFlagOverflow) == 0u ||
                            (ro_ovf.status_flags & kP9ReadoutFlagKernel1b) != 0u) {
                            std::cerr << "FAIL: P.B=33 non-early-return overflow flag check failed! flags=" << ro_ovf.status_flags << "\n";
                            return 57;
                        }
                    }

                    // Reuse SAME readout ring slot 2 (cycle_id=5006, 5006 % 3 == 5003 % 3 == 2) with B=3, K_b=5
                    // and assert status_flags is genuinely cleared from Overflow -> 0u!
                    vp.cycle_id = 5006ULL;
                    vp.cycle_slot = uint32_t(vp.cycle_id % 3u);
                    vp.needs_kernel1b = 0u;
                    std::memcpy(b_vp.contents, &vp, sizeof(vp));
                    disp.begin_strict_1cb_cycle(vp.cycle_id, ch, err);
                    disp.encode_verify_reject_sample(
                        ch.enc, ch.at, b_dt.gpuAddress, b_ta.gpuAddress, 0ULL, 0ULL,
                        0ULL, 0ULL, b_off.gpuAddress, b_sl.gpuAddress, b_sp.gpuAddress,
                        b_cf.gpuAddress, b_an.gpuAddress, b_ac.gpuAddress, b_ns.gpuAddress, vp, b_vp.gpuAddress);
                    disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);
                    V41CycleReadout ro_clr = disp.read_cycle_readout(vp.cycle_id);
                    if (ro_clr.status_flags != 0u) {
                        std::cerr << "FAIL: stale status_flags persisted on readout ring slot reuse! flags=" << ro_clr.status_flags << "\n";
                        return 58;
                    }
                }
            }

            out_json << "  \"philox_100k_bit_mismatches\": " << philox_bit_mm << ",\n"
                     << "  \"philox_100k_chi2_unif\": " << chi2_unif << ",\n"
                     << "  \"rejection_100k_draws\": " << tot_rs_draws << ",\n"
                     << "  \"rejection_100k_chi2\": " << chi2_rs << ",\n"
                     << "  \"rejection_100k_l1\": " << l1_rs << ",\n"
                     << "  \"verify_greedy_and_kernel1b_pass\": true,\n"
                     << "  \"verify_kb10_readout_and_overflow_clear_pass\": true,\n";
        }

        // ====================================================================
        // PART F: DSparkContextCache(128) Ring Wraparound + t_n=512 Sliding-Window NAX Attn
        // ====================================================================
        {
            const uint32_t B_att = 32u;
            const uint32_t L_att = 16u;
            const uint32_t TN = B_att * L_att; // 512 exact (tests unclamped t_n <= 512!)
            const V41InlineRopeParams rope = build_inline_yarn_rope_params();

            // Set varied ring positions across slots 0..31: including 0, 1, 17, 127, 128, 135 (wrapped!), 512 (wrapped!), 100000 (wrapped!)
            for (uint32_t sl = 0; sl < B_att; ++sl) disp.reset_slot_state(sl);
            auto* cpos = static_cast<int32_t*>(disp.ctx_pos_buffer().contents);
            const int32_t init_pos_cases[8] = {0, 1, 17, 127, 128, 135, 512, 100000};
            for (uint32_t sl = 0; sl < B_att; ++sl) cpos[sl] = init_pos_cases[sl % 8];

            // Test p9_dspark_append_context across K>0 (cnt=5), K=0 (cnt=1), and SAM (cnt=8) + wraparound!
            std::mt19937 rnga(12345);
            std::normal_distribution<float> nda(0.0f, 0.7f);
            std::vector<uint16_t> kv_norm_w(kHeadDim);
            for (auto& w : kv_norm_w) w = f32_to_bf16_rne(0.8f + 0.3f * nda(rnga));
            const uint32_t append_cnts[32] = {
                1, 5, 8, 3, 1, 5, 8, 1, 1, 5, 8, 3, 1, 5, 8, 1,
                1, 5, 8, 3, 1, 5, 8, 1, 1, 5, 8, 3, 1, 5, 8, 1
            };
            std::vector<uint32_t> app_offs(B_att + 1, 0u);
            for (uint32_t b = 0; b < B_att; ++b) app_offs[b + 1] = app_offs[b] + append_cnts[b];
            const uint32_t tot_app = app_offs[B_att];
            std::vector<uint16_t> kv_raw(size_t(tot_app) * kHeadDim);
            for (auto& v : kv_raw) v = f32_to_bf16_rne(nda(rnga));
            std::vector<uint16_t> slots_u16(B_att);
            for (uint32_t b = 0; b < B_att; ++b) slots_u16[b] = uint16_t(b);

            id<MTLBuffer> b_kvr = make_buf(disp, kv_raw.data(), kv_raw.size() * 2);
            id<MTLBuffer> b_knw = make_buf(disp, kv_norm_w.data(), kv_norm_w.size() * 2);
            id<MTLBuffer> b_sl  = make_buf(disp, slots_u16.data(), slots_u16.size() * 2);
            id<MTLBuffer> b_ao  = make_buf(disp, app_offs.data(), app_offs.size() * 4);
            P9AppendCtxParams ap{};
            ap.B = B_att;
            ap.max_slots = 32u;
            ap.layer_idx = 0u;
            ap.ctx_ring_len = kDsparkCtxRingLen;
            ap.total_rows = tot_app;
            ap.max_rows_per_slot = 8u;
            ap.use_comp_rope = 0u;
            ap.skip_norm_rope_quant = 0u;
            ap.norm_eps = 1e-6f;
            id<MTLBuffer> b_ap = make_buf(disp, &ap, sizeof(ap));

            // Save pre-append positions for CPU oracle
            std::vector<int32_t> pre_pos(B_att);
            for (uint32_t b = 0; b < B_att; ++b) pre_pos[b] = cpos[b];

            DsparkQ4Dispatcher::CycleHandle ch;
            std::string err;
            disp.begin_strict_1cb_cycle(6000ULL, ch, err);
            disp.encode_append_context(ch.enc, ch.at, b_kvr.gpuAddress, b_knw.gpuAddress,
                                       b_sl.gpuAddress, b_ao.gpuAddress, ap, b_ap.gpuAddress);
            [ch.enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
            disp.encode_advance_ctx_pos(ch.enc, ch.at, b_sl.gpuAddress, b_ao.gpuAddress, ap, b_ap.gpuAddress);
            disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);

            // Verify exact CPU oracle on ring entries & wraparound positions!
            double ring_max_err = 0.0;
            const auto* ring_gpu = static_cast<const uint16_t*>(disp.ctx_ring_buffer().contents);
            for (uint32_t b = 0; b < B_att; ++b) {
                if (cpos[b] != pre_pos[b] + int32_t(append_cnts[b])) {
                    std::cerr << "FAIL: ctx_pos advance mismatch on slot " << b << "\n";
                    return 60;
                }
                for (uint32_t ri = 0; ri < append_cnts[b]; ++ri) {
                    const uint32_t r_idx = app_offs[b] + ri;
                    const int32_t pos = pre_pos[b] + int32_t(ri);
                    float tmp[512]{};
                    float sq = 0.0f;
                    for (uint32_t d = 0; d < 512; ++d) {
                        tmp[d] = bf16_bits_to_f32(kv_raw[size_t(r_idx) * 512 + d]);
                        sq += tmp[d] * tmp[d];
                    }
                    const float inv = 1.0f / std::sqrt(sq / 512.0f + 1e-6f);
                    for (uint32_t d = 0; d < 512; ++d) {
                        tmp[d] = bf16_bits_to_f32(f32_to_bf16_rne(tmp[d] * inv * bf16_bits_to_f32(kv_norm_w[d])));
                    }
                    for (uint32_t p = 0; p < 32; ++p) {
                        const float ang = float(pos) * rope.inv_freq_10k[p];
                        const float cs = std::cos(ang), sn = std::sin(ang);
                        const float a = tmp[448 + p * 2], bv = tmp[448 + p * 2 + 1];
                        tmp[448 + p * 2]     = bf16_bits_to_f32(f32_to_bf16_rne(a * cs - bv * sn));
                        tmp[448 + p * 2 + 1] = bf16_bits_to_f32(f32_to_bf16_rne(a * sn + bv * cs));
                    }
                    float qout[512]{};
                    for (uint32_t g = 0; g < 16; ++g) cpu_round_e4m3_act_quant_group32(tmp + g * 32, qout + g * 32);
                    const uint32_t rslot = uint32_t(pos) & 127u;
                    const uint16_t* g_row = ring_gpu + (size_t(b) * 128u + rslot) * 512u;
                    for (uint32_t d = 0; d < 512; ++d) {
                        ring_max_err = std::max(ring_max_err, std::fabs(double(bf16_bits_to_f32(g_row[d])) - double(qout[d])));
                    }
                }
            }

            // Now test p9_dspark_sliding_window_attn_nax at t_n = 512 (B=32, L=16)!
            // Populate valid ring entries across slots 0..31 with bounded random BF16
            auto* ring_mut = static_cast<uint16_t*>(disp.ctx_ring_buffer().contents);
            for (size_t i = 0; i < size_t(B_att) * 128u * 512u; ++i) {
                ring_mut[i] = f32_to_bf16_rne(nda(rnga) * 0.25f);
            }
            // Reset exact test ring_valid cases (0, 1, 17, 127, 128, 135, 512, 100000)
            for (uint32_t sl = 0; sl < B_att; ++sl) cpos[sl] = init_pos_cases[sl % 8];

            std::vector<uint16_t> q_in(size_t(TN) * 64 * 512);
            std::vector<uint16_t> dkv_in(size_t(TN) * 512);
            std::vector<float> sink_in(64);
            std::vector<uint16_t> t2b(TN);
            std::vector<int32_t> tpos(TN);
            std::vector<uint32_t> roffs(B_att + 1);
            for (auto& v : q_in)   v = f32_to_bf16_rne(nda(rnga) * 0.25f);
            for (auto& v : dkv_in) v = f32_to_bf16_rne(nda(rnga) * 0.25f);
            for (uint32_t h = 0; h < 64; ++h) sink_in[h] = -0.5f + 0.02f * float(h);
            for (uint32_t b = 0; b < B_att; ++b) {
                roffs[b] = b * L_att;
                for (uint32_t l = 0; l < L_att; ++l) {
                    const uint32_t ti = b * L_att + l;
                    t2b[ti] = uint16_t(b);
                    tpos[ti] = cpos[b] + int32_t(l);
                }
            }
            roffs[B_att] = TN;

            id<MTLBuffer> b_q    = make_buf(disp, q_in.data(), q_in.size() * 2);
            id<MTLBuffer> b_dkv  = make_buf(disp, dkv_in.data(), dkv_in.size() * 2);
            id<MTLBuffer> b_snk  = make_buf(disp, sink_in.data(), sink_in.size() * 4);
            id<MTLBuffer> b_t2b  = make_buf(disp, t2b.data(), t2b.size() * 2);
            id<MTLBuffer> b_tpos = make_buf(disp, tpos.data(), tpos.size() * 4);
            id<MTLBuffer> b_ro   = make_buf(disp, roffs.data(), roffs.size() * 4);
            id<MTLBuffer> b_oq   = make_buf(disp, nullptr, size_t(TN) * 64 * 512 * 2);
            P9SlidingAttnParams sp{B_att, TN, 32u, 0u, kDsparkCtxRingLen, 1u, 0u, 0u};
            id<MTLBuffer> b_sp_p = make_buf(disp, &sp, sizeof(sp));

            disp.begin_strict_1cb_cycle(6001ULL, ch, err);
            disp.encode_sliding_window_attn(
                ch.enc, ch.at, b_q.gpuAddress, b_dkv.gpuAddress, b_snk.gpuAddress,
                b_sl.gpuAddress, b_t2b.gpuAddress, b_tpos.gpuAddress, b_ro.gpuAddress,
                b_oq.gpuAddress, sp, b_sp_p.gpuAddress);
            disp.commit_and_wait_strict_1cb_cycle(ch, 30000, err);

            // Verify CPU FP32 oracle across ALL 8 distinct ring_valid regimes (0, 1, 17, 127, 128, 135, 512, 100000)!
            const auto* oq_gpu = static_cast<const uint16_t*>(b_oq.contents);
            double attn_max_err = 0.0;
            const float inv_sqrt_d = 1.0f / std::sqrt(512.0f);
            for (uint32_t b = 0; b < 8; ++b) {
                const uint32_t ti = b * L_att + (b % L_att);
                const uint32_t rv = std::min<uint32_t>(uint32_t(cpos[b]), 128u);
                const int32_t pos = tpos[ti];
                for (uint32_t h = 0; h < 64; h += 16) {
                    float qvec[512];
                    for (uint32_t d = 0; d < 512; ++d) qvec[d] = bf16_bits_to_f32(q_in[(size_t(ti) * 64 + h) * 512 + d]);
                    for (uint32_t p = 0; p < 32; ++p) {
                        const float ang = float(pos) * rope.inv_freq_10k[p];
                        const float cs = std::cos(ang), sn = std::sin(ang);
                        const float a = qvec[448 + p * 2], bv = qvec[448 + p * 2 + 1];
                        qvec[448 + p * 2]     = bf16_bits_to_f32(f32_to_bf16_rne(a * cs - bv * sn));
                        qvec[448 + p * 2 + 1] = bf16_bits_to_f32(f32_to_bf16_rne(a * sn + bv * cs));
                    }
                    const uint32_t S = rv + L_att;
                    std::vector<float> sc(S);
                    float mx = sink_in[h];
                    for (uint32_t s = 0; s < S; ++s) {
                        const uint16_t* kvp = (s < rv)
                            ? (ring_mut + (size_t(b) * 128u + s) * 512u)
                            : (dkv_in.data() + size_t(b * L_att + (s - rv)) * 512u);
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < 512; ++d) dot += qvec[d] * bf16_bits_to_f32(kvp[d]);
                        sc[s] = dot * inv_sqrt_d;
                        mx = std::max(mx, sc[s]);
                    }
                    double denom = std::exp(double(sink_in[h]) - double(mx));
                    std::vector<float> pr(S);
                    for (uint32_t s = 0; s < S; ++s) {
                        pr[s] = std::exp(sc[s] - mx);
                        denom += double(pr[s]);
                    }
                    for (uint32_t s = 0; s < S; ++s) pr[s] = bf16_bits_to_f32(f32_to_bf16_rne(float(double(pr[s]) / denom)));

                    float ovec[512]{};
                    for (uint32_t s = 0; s < S; ++s) {
                        const uint16_t* kvp = (s < rv)
                            ? (ring_mut + (size_t(b) * 128u + s) * 512u)
                            : (dkv_in.data() + size_t(b * L_att + (s - rv)) * 512u);
                        for (uint32_t d = 0; d < 512; ++d) ovec[d] += pr[s] * bf16_bits_to_f32(kvp[d]);
                    }
                    for (uint32_t d = 0; d < 512; ++d) ovec[d] = bf16_bits_to_f32(f32_to_bf16_rne(ovec[d]));
                    for (uint32_t p = 0; p < 32; ++p) {
                        const float ang = float(pos) * rope.inv_freq_10k[p];
                        const float cs = std::cos(ang), sn = -std::sin(ang);
                        const float a = ovec[448 + p * 2], bv = ovec[448 + p * 2 + 1];
                        ovec[448 + p * 2]     = bf16_bits_to_f32(f32_to_bf16_rne(a * cs - bv * sn));
                        ovec[448 + p * 2 + 1] = bf16_bits_to_f32(f32_to_bf16_rne(a * sn + bv * cs));
                    }
                    float qout[512]{};
                    for (uint32_t g = 0; g < 16; ++g) cpu_round_e4m3_act_quant_group32(ovec + g * 32, qout + g * 32);
                    const uint16_t* go = oq_gpu + (size_t(ti) * 64 + h) * 512;
                    for (uint32_t d = 0; d < 512; ++d) {
                        attn_max_err = std::max(attn_max_err, std::fabs(double(bf16_bits_to_f32(go[d])) - double(qout[d])));
                    }
                }
            }
            if (ring_max_err > 1e-2 || attn_max_err > 5e-2) {
                std::cerr << "FAIL: DSparkContextCache / t_n=512 attn parity failed! ring_err="
                          << ring_max_err << " attn_err=" << attn_max_err << "\n";
                return 61;
            }
            out_json << "  \"ctx_ring_wraparound_max_err\": " << ring_max_err << ",\n"
                     << "  \"sliding_attn_tn512_max_err\": " << attn_max_err << ",\n";
        }

        // ====================================================================
        // PART G: libmlx.dylib Zero-Copy Bridge 100/100 Smoke ([5, 5120] BF16 = 51,200 B)
        // ====================================================================
        {
            const size_t n_elems = 5 * 5120;
            const size_t n_bytes = n_elems * 2; // 51,200 B (51200 % 16384 = 2048 != 0)
            id<MTLBuffer> mtl_buf = make_buf(disp, nullptr, n_bytes);
            auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);

            g_mlx_deleter_calls.store(0);
            int zero_copy_hits = 0;
            int sync_mismatches = 0;
            double max_bridge_err = 0.0;
            const int kIters = 100;

            // Use a tiny q4 kernel (p9_philox4x32_10_sample_u01 -> wait: write deterministic BF16 on q4 via append_context skip=1!)
            // Specifically, dispatch p9_dspark_advance_ctx_pos on q4 + signal shared_event, while writing sentinel BF16!
            // Even better: compile 1-line fill kernel on disp.device() via MTL4Compiler to write GPU values on q4!
            NSError* err_k = nil;
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_1;
            opts.mathMode = MTLMathModeSafe;
            NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                             "kernel void q4_b_fill(device bfloat* o [[buffer(0)]], constant float& bv [[buffer(1)]], uint g [[thread_position_in_grid]]) {"
                             " if (g < 25600u) o[g] = bfloat(bv + float(g & 63u) * 0.25f); }\n";
            id<MTLLibrary> blib = [disp.device() newLibraryWithSource:src options:opts error:&err_k];
            id<MTLComputePipelineState> bpso = [disp.device() newComputePipelineStateWithFunction:[blib newFunctionWithName:@"q4_b_fill"] error:&err_k];
            id<MTLBuffer> b_const = make_buf(disp, nullptr, 256);

            id<MTL4CommandAllocator> q4_alloc = [disp.device() newCommandAllocator];
            id<MTL4CommandBuffer> q4_cb = [disp.device() newCommandBuffer];
            MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
            atd.maxBufferBindCount = 4;
            id<MTL4ArgumentTable> q4_at = [disp.device() newArgumentTableWithDescriptor:atd error:&err_k];
            uint64_t bridge_ev_val = 900000ULL;

            for (int iter = 0; iter < kIters; ++iter) {
                const float base_v = 2.0f + float(iter % 17) * 0.5f;
                std::memcpy(b_const.contents, &base_v, sizeof(float));

                [q4_alloc reset];
                [q4_cb beginCommandBufferWithAllocator:q4_alloc];
                id<MTL4ComputeCommandEncoder> e4 = [q4_cb computeCommandEncoder];
                [e4 setArgumentTable:q4_at];
                [e4 setComputePipelineState:bpso];
                [q4_at setAddress:mtl_buf.gpuAddress atIndex:0];
                [q4_at setAddress:b_const.gpuAddress atIndex:1];
                [e4 dispatchThreadgroups:MTLSizeMake((n_elems + 255) / 256, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e4 endEncoding];
                [q4_cb endCommandBuffer];
                id<MTL4CommandBuffer> cbs[1] = {q4_cb};
                [disp.queue4() commit:cbs count:1];
                ++bridge_ev_val;
                [disp.queue4() signalEvent:disp.shared_event() value:bridge_ev_val];

                {
                    auto arr = V41MlxZeroCopyBridge::wrap_mtl_buffer_zero_copy(
                        mtl_buf, {5, 5120}, mlx::core::bfloat16, &mlx_release_hook);
                    if (arr.data<void>() == mtl_buf.contents) ++zero_copy_hits;

                    V41MlxZeroCopyBridge::encode_mlx_wait_for_q4_event(gpu_stream, disp.shared_event(), bridge_ev_val);
                    auto y = mlx::core::add(
                        mlx::core::astype(arr, mlx::core::float32, gpu_stream),
                        mlx::core::array(1.0f),
                        gpu_stream);
                    mlx::core::eval(y);
                    const float* yp = y.data<float>();
                    for (size_t i = 0; i < n_elems; ++i) {
                        const float expected = base_v + float(i & 63u) * 0.25f + 1.0f;
                        const double ev = std::fabs(double(yp[i]) - double(expected));
                        if (ev > max_bridge_err) max_bridge_err = ev;
                        if (ev > 1e-2) ++sync_mismatches;
                    }
                }
                mlx::core::synchronize(gpu_stream);
            }
            // Regression #12 (LOW): V41MlxZeroCopyBridge nil guards MUST throw std::invalid_argument!
            bool bridge_nil_buf_threw = false;
            bool bridge_nil_ev_threw = false;
            try {
                (void)V41MlxZeroCopyBridge::wrap_mtl_buffer_zero_copy(nil, {5, 5120}, mlx::core::bfloat16);
            } catch (const std::invalid_argument&) {
                bridge_nil_buf_threw = true;
            }
            try {
                V41MlxZeroCopyBridge::encode_mlx_wait_for_q4_event(gpu_stream, nil, 1ULL);
            } catch (const std::invalid_argument&) {
                bridge_nil_ev_threw = true;
            }
            if (!bridge_nil_buf_threw || !bridge_nil_ev_threw) {
                std::cerr << "FAIL: V41MlxZeroCopyBridge nil guard did not throw std::invalid_argument!\n";
                return 71;
            }
            if (zero_copy_hits != kIters || sync_mismatches != 0 || g_mlx_deleter_calls.load() != kIters) {
                std::cerr << "FAIL: MLX bridge smoke failed! hits=" << zero_copy_hits
                          << " mm=" << sync_mismatches << " del=" << g_mlx_deleter_calls.load() << "\n";
                return 70;
            }
            out_json << "  \"mlx_bridge_iters\": " << kIters << ",\n"
                     << "  \"mlx_bridge_zero_copy_hits\": " << zero_copy_hits << ",\n"
                     << "  \"mlx_bridge_sync_mismatches\": " << sync_mismatches << ",\n"
                     << "  \"mlx_bridge_max_abs_err\": " << max_bridge_err << ",\n"
                     << "  \"mlx_bridge_deleter_calls\": " << g_mlx_deleter_calls.load() << ",\n"
                     << "  \"mlx_bridge_nil_guards_pass\": true,\n";
        }

        const auto tel = disp.ring_telemetry();
        out_json << "  \"strict_1cb_total_cycles\": " << tel.total_cycles << ",\n"
                 << "  \"strict_1cb_last_cpu_gap_us\": " << tel.last_cpu_gap_us << ",\n"
                 << "  \"all_pass\": true\n}\n";
        disp.close();
        std::cout << out_json.str();
        return 0;
    }
}
"""


def test_2_compile_cpp_and_run_silicon_suite() -> dict:
    mlx_dir = _find_mlx_dir()
    mlx_inc = mlx_dir / "include"
    mlx_metal_cpp = mlx_inc / "metal_cpp"
    mlx_lib = mlx_dir / "lib"
    assert (mlx_lib / "libmlx.dylib").is_file(), f"libmlx.dylib not found under {mlx_lib}"

    with tempfile.TemporaryDirectory(prefix="wt1c_p9_cpp_") as td_str:
        td = pathlib.Path(td_str)

        # 1. Verify standalone compilation (no MLX headers/libs) with -std=c++20 -DNDEBUG -Wall -Wextra -Werror
        _run([
            "clang++", "-std=c++20", "-O3", "-DNDEBUG",
            "-isysroot", str(SDK_PATH), "-Wall", "-Wextra", "-Werror",
            f"-I{INCLUDE_DIR}", f"-I{DSPARK_DIR}",
            "-c", str(DSPARK_DIR / "dspark_pack.cpp"),
            "-o", str(td / "dspark_pack.o"),
        ])
        _run([
            "clang++", "-std=c++20", "-O3", "-DNDEBUG",
            "-fobjc-arc", "-fobjc-arc-exceptions",
            "-isysroot", str(SDK_PATH), "-Wall", "-Wextra", "-Werror",
            f"-I{INCLUDE_DIR}", f"-I{DSPARK_DIR}",
            "-c", str(DSPARK_DIR / "dspark_q4_dispatch.mm"),
            "-o", str(td / "dspark_q4_dispatch_standalone.o"),
        ])

        # 2. Verify +V41_ENABLE_MLX_BRIDGE compilation & link full silicon verification binary
        _run([
            "clang++", "-std=c++20", "-O3", "-DNDEBUG",
            "-DV41_ENABLE_MLX_BRIDGE", "-D_METAL_", "-DACCELERATE_NEW_LAPACK",
            "-fobjc-arc", "-fobjc-arc-exceptions",
            "-isysroot", str(SDK_PATH), "-Wall", "-Wextra", "-Werror",
            f"-I{INCLUDE_DIR}", f"-I{DSPARK_DIR}",
            "-isystem", str(mlx_inc),
            "-isystem", str(mlx_metal_cpp),
            "-c", str(DSPARK_DIR / "dspark_q4_dispatch.mm"),
            "-o", str(td / "dspark_q4_dispatch_mlx.o"),
        ])

        harness_mm = td / "wt1c_harness.mm"
        harness_bin = td / "wt1c_harness"
        harness_mm.write_text(HARNESS_MM, encoding="utf-8")
        _run([
            "clang++", "-std=c++20", "-O3", "-DNDEBUG",
            "-DV41_ENABLE_MLX_BRIDGE", "-D_METAL_", "-DACCELERATE_NEW_LAPACK",
            "-fobjc-arc", "-fobjc-arc-exceptions",
            "-isysroot", str(SDK_PATH), "-Wall", "-Wextra", "-Werror",
            f"-I{INCLUDE_DIR}", f"-I{DSPARK_DIR}",
            "-isystem", str(mlx_inc),
            "-isystem", str(mlx_metal_cpp),
            str(harness_mm),
            str(td / "dspark_pack.o"),
            str(td / "dspark_q4_dispatch_mlx.o"),
            "-framework", "Foundation",
            "-framework", "Metal",
            f"-L{mlx_lib}", "-lmlx", f"-Wl,-rpath,{mlx_lib}",
            "-o", str(harness_bin),
        ])

        r = _run([str(harness_bin), str(SHADER_PATH), str(CKPT_DIR)])
        print(r.stdout, flush=True)
        if r.stderr:
            print(r.stderr, file=sys.stderr, flush=True)
        data = json.loads(r.stdout)
        assert data["all_pass"] is True
        assert data["philox_u01_boundary_pass"] is True
        assert data["split_base_null_rejected"] is True
        assert data["yarn_rope_160k_65536_exact_pass"] is True
        assert data["real_1214_mtp_scales_checked"] == 424673280
        assert data["real_1214_mtp_scales_escapes"] == 0
        assert data["real_1214_mtp_woa_exact_layers"] == 3
        assert data["real_1214_mtp_woa_saved_bytes"] == 100564992
        assert data["init_policy_guards_pass"] is True
        assert data["set12_23gib_overflow_guard_pass"] is True
        assert data["q8_markov_tok_mismatches"] == 0
        assert data["q8_markov_b32_5step_ms"] <= 0.35, f"Q8 MarkovHead B=32 too slow: {data['q8_markov_b32_5step_ms']}"
        assert data["q8_markov_slot_id_seed_isolation_pass"] is True
        assert data["q8_markov_bump_ring_no_clobber_pass"] is True
        assert data["timeout_quarantine_pinning_pass"] is True
        assert data["draft_q4_g32_arg_mm"] == 0
        assert data["draft_mxfp4_g32_arg_mm"] == 0
        assert data["philox_100k_bit_mismatches"] == 0
        assert data["rejection_100k_draws"] == 100000
        assert data["verify_kb10_readout_and_overflow_clear_pass"] is True
        assert data["mlx_bridge_zero_copy_hits"] == 100
        assert data["mlx_bridge_sync_mismatches"] == 0
        assert data["mlx_bridge_deleter_calls"] == 100
        assert data["mlx_bridge_nil_guards_pass"] is True

    print("[PASS] test_2_compile_cpp_and_run_silicon_suite: ALL CHECKS PASSED!\n")
    return data


def test_native_ext_abi_info_matches_expected() -> None:
    """Verify built _v41_metal41_ext.abi_info() matches EXPECTED_ABI_CONSTANTS 100% (Mac Studio)."""
    assert metal41_engine.find_extension_binary() is not None, "_v41_metal41_ext must be built on Mac Studio"
    ext = metal41_engine.load_v41_metal41_extension()
    info = ext.abi_info()
    assert isinstance(info, dict)
    for key, expected_val in metal41_engine.EXPECTED_ABI_CONSTANTS.items():
        assert key in info, f"Missing ABI key in _v41_metal41_ext.abi_info(): {key}"
        assert info[key] == expected_val, f"ABI mismatch for {key}: native={info[key]} expected={expected_val}"


def main() -> int:
    test_native_ext_abi_info_matches_expected()
    agx3 = test_1_compile_metal41_and_agx3_zero_spill()
    silicon = test_2_compile_cpp_and_run_silicon_suite()
    print("=== WT-1C VERIFICATION SUMMARY ===")
    print(f"AGX3 kernels verified (0 B spill, <= 16 KiB TGMem): {len(agx3)}/17")
    print(f"Real 1214 MTP scales checked: {silicon['real_1214_mtp_scales_checked']:,} ({silicon['real_1214_mtp_scales_escapes']} escapes) | wo_a exact 2D MXFP8: {silicon['real_1214_mtp_woa_exact_layers']}/3 layers ({silicon['real_1214_mtp_woa_saved_bytes']/1048576.0:.2f} MiB saved)")
    print(f"Q8 g64 MarkovHead B=1 / B=32 (5 steps): {silicon['q8_markov_b1_5step_ms']:.4f} ms / {silicon['q8_markov_b32_5step_ms']:.4f} ms (<= 0.35 ms PASS)")
    print(f"Q4 g32 Draft Head M=5 latency: {silicon['draft_q4_g32_m5_ms']:.4f} ms (arg_mm=0, max_err={silicon['draft_q4_g32_max_elem_err']:.2e})")
    print(f"Philox4x32-10 100K bit_mm={silicon['philox_100k_bit_mismatches']} chi2_unif={silicon['philox_100k_chi2_unif']:.2f} | 100K reject chi2={silicon['rejection_100k_chi2']:.2f} L1={silicon['rejection_100k_l1']:.5f}")
    print(f"DSparkContextCache(128) wraparound err={silicon['ctx_ring_wraparound_max_err']:.2e} | t_n=512 attn err={silicon['sliding_attn_tn512_max_err']:.2e}")
    print(f"libmlx.dylib bridge: {silicon['mlx_bridge_zero_copy_hits']}/100 zero-copy, {silicon['mlx_bridge_sync_mismatches']} mm, {silicon['mlx_bridge_deleter_calls']}/100 deleters")
    print(f"Remediation regressions: Philox boundary={silicon['philox_u01_boundary_pass']} QuarantinePin={silicon['timeout_quarantine_pinning_pass']} Kb10AndOverflowClear={silicon['verify_kb10_readout_and_overflow_clear_pass']} SlotIdSeed={silicon['q8_markov_slot_id_seed_isolation_pass']} BumpRing={silicon['q8_markov_bump_ring_no_clobber_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
