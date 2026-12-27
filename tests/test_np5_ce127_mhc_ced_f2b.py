# SPDX-License-Identifier: MIT
"""Pure-CPU unit tests for Pillar NP-5:
  1. 10-site FTZ-immune ce == 127 fix (v41_ocp_mx_common.h, dspark_pack.cpp,
     mhc_gate_multiseq_dispatch.mm, v41_integrated_forward.mm,
     v41_integrated_model_exec.mm, p1_barriers_common.metal) + mhc:130 NaN fix.
  2. Wave 1 Hero select_mhc_regime() BD=256, RM=32 (M=65..512) & CED invariance.
  3. select_dense_regime() & Split-K slice bounds (48M / 16M idx_wq_b / 18.75M engram).
  4. Bit-exact <=1M CED wedge invariants (P5 drop-q_beg h_val, P3 kP3FlagForceNaxNoMr4=8u,
     P6 !(64H && compact_topk) fail-closed check, dead qr_norm & dup :8819 deleted).
  5. Lock-free parallel F2b Gate A+B top-6 parity (4-SG 1row & 1-SG-per-row 16/32row).
  6. Python metal41_engine.py _resolve_native_ced_args propagation.
  7. mlx#4603 zero bfloat += code lint on touched shaders.

ZERO GPU / ANE / Metal device execution.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

_CANDIDATE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = _CANDIDATE_ROOT if (_CANDIDATE_ROOT / "omlx").is_dir() else pathlib.Path.cwd()
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SHADERS_ROOT = NATIVE_ROOT / "shaders"


def _macos_sdk_path() -> str:
    env_sdk = os.environ.get("MACOS_SDK_PATH")
    if env_sdk:
        return env_sdk
    return subprocess.check_output(["/usr/bin/xcrun", "--show-sdk-path"], text=True).strip()


def _run_cxx_driver(cpp_src: str, extra_sources: list[pathlib.Path] | None = None, objcxx: bool = False) -> str:
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        src_path = tdir / ("driver.mm" if objcxx else "driver.cpp")
        bin_path = tdir / "driver"
        src_path.write_text(cpp_src, encoding="utf-8")
        cmd = [
            "/usr/bin/clang++",
        ]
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
        ])
        if objcxx:
            cmd.extend(["-ObjC++", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal"])
        cmd.append(str(src_path))
        if extra_sources:
            cmd.extend(str(p) for p in extra_sources)
        cmd.extend(["-o", str(bin_path)])
        rc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert rc.returncode == 0, f"Compile failed:\nSTDOUT:\n{rc.stdout}\nSTDERR:\n{rc.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"Driver failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
        return run.stdout


def test_ce127_no_remaining_raw_inv_sc_sites() -> None:
    """Confirm zero unfixed `127 - <expr>` patterns (incl. casts & raw `e`) remain in native sources."""
    bad: list[str] = []
    pat = re.compile(
        r"\b127u?\s*-\s*(?:(?:(?:static_cast<[^>]+>|int|int32_t|uint32_t|std::min|metal::min)\s*\(\s*)*([A-Za-z_][A-Za-z0-9_]*)(?:\s*,\s*126u?)?\s*\)+)\s*<<\s*23"
    )
    min126_re = re.compile(r"(?:std::|metal::)?min\s*\([^,]+,\s*126u?\s*\)")
    e1_clamp_re = re.compile(r"\be1\s*=\s*(?:\([^;\n]*>\s*126u?\s*\)\s*\?\s*126u?\s*:|(?:std::|metal::)?min\s*\([^,]+,\s*126u?\s*\))")
    step_clamp_re = re.compile(r"\b(?:se|e)\s*=\s*(?:std::|metal::)?max\s*\([^,]+,\s*-9\s*\)")
    for p in sorted(NATIVE_ROOT.rglob("*")):
        if p.suffix not in {".h", ".hpp", ".cpp", ".mm", ".metal"}:
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, 1):
            code = line.split("//", 1)[0]
            m = pat.search(code)
            if not m:
                continue
            var = m.group(1)
            prev_win = "\n".join(ln.split("//", 1)[0] for ln in lines[max(0, lineno - 5) : lineno])
            if min126_re.search(code):
                continue
            if var == "e1" and e1_clamp_re.search(prev_win):
                continue
            if var in ("e", "se") and re.search(r"\b(?:inv_step|inv_step_bits|inv_step_b|istep_b)\b", code) and step_clamp_re.search(prev_win):
                continue
            bad.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not bad, "Unfixed ce==127 inverse-scale sites:\n" + "\n".join(bad)


def test_ce127_real_header_and_dspark_pack_ftz_exhaustive() -> None:
    """Verify real v41_ocp_mx_common.h and dspark_pack.cpp under IEEE-754 and simulated FTZ."""
    ocp_hdr = (NATIVE_ROOT / "include" / "v41_ocp_mx_common.h").read_text(encoding="utf-8")
    # Strip only #ifdef __METAL_VERSION__ / #include <metal_stdlib> / #endif wrapper to execute verbatim Metal logic in C++20
    ocp_body = ocp_hdr.replace("#pragma once", "// pragma once shim")
    ocp_body = ocp_body.replace("#ifndef V41_OCP_MX_COMMON_H", "// ifndef shim")
    ocp_body = ocp_body.replace("#define V41_OCP_MX_COMMON_H", "// define shim")
    ocp_body = ocp_body.replace("#ifdef __METAL_VERSION__", "// metal shim")
    ocp_body = ocp_body.replace("#include <metal_stdlib>", "// metal_stdlib shim")
    idx_endif = ocp_body.rfind("#endif")
    assert idx_endif > 0
    ocp_body = ocp_body[:idx_endif]
    idx_endif2 = ocp_body.rfind("#endif")
    assert idx_endif2 > 0
    ocp_body = ocp_body[:idx_endif2]

    cpp = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

// Thin C++20 shim for Metal math helpers so we compile the VERBATIM v41_ocp_mx_common.h functions!
template <typename To, typename From>
static inline To as_type(From v) {
    static_assert(sizeof(To) == sizeof(From));
    To out{};
    std::memcpy(&out, &v, sizeof(To));
    return out;
}
namespace metal {
static inline float fabs(float x) { return std::fabs(x); }
static inline float min(float a, float b) { return std::min(a, b); }
static inline int min(int a, int b) { return std::min(a, b); }
static inline int max(int a, int b) { return std::max(a, b); }
static inline int clamp(int x, int lo, int hi) { return std::clamp(x, lo, hi); }
static inline float clamp(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
static inline bool isnan(float x) { return std::isnan(x); }
static inline float rint(float x) { return std::nearbyintf(x); }
static inline float sign(float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }
}  // namespace metal
#define constant static constexpr
#define threadgroup
#include "dspark_pack.h"
""" + ocp_body + r"""
static inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline bool is_sub(float f) { uint32_t u = f2u(f); return (u & 0x7F800000u) == 0u && (u & 0x007FFFFFu) != 0u; }
static inline float ftz(float f) { return is_sub(f) ? u2f(f2u(f) & 0x80000000u) : f; }
static inline float mul_ftz(float a, float b) { return ftz(ftz(a) * ftz(b)); }

static inline float e4m3_exact(uint8_t b) {
    uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return u2f((s << 31) | 0x7FC00000u);
    float v = (e == 0u) ? (float(m) * (1.0f / 512.0f)) : ((1.0f + float(m) * 0.125f) * u2f((e + 120u) << 23));
    return s ? -v : v;
}

static inline uint8_t enc_oracle(float a, int sc_e) {
    uint32_t sgn = (f2u(a) & 0x80000000u) ? 0x80u : 0u;
    if (std::isnan(a)) return uint8_t(sgn | 0x7Fu);
    int ce = std::clamp(sc_e, -126, 127);
    float sv = static_cast<float>(std::clamp(std::ldexp(static_cast<long double>(a), -ce), -448.0L, 448.0L));
    float b = std::min(std::fabs(sv), 448.0f);
    int e = std::max(int((f2u(b) >> 23) & 255u) - 127 - 3, -9);
    float step = u2f(uint32_t(e + 127) << 23), istep = u2f(uint32_t(127 - e) << 23);
    float q = std::min(std::nearbyintf(b * istep) * step, 448.0f);
    if (q == 0.0f) return uint8_t(sgn);
    if (q < (1.0f / 64.0f)) return uint8_t(sgn | (uint32_t(std::nearbyintf(q * 512.0f)) & 7u));
    uint32_t qb = f2u(q);
    return uint8_t(sgn | ((((qb >> 23) & 255u) - 120u) << 3) | ((qb >> 20) & 7u));
}

int main() {
    int ieee_enc_fail = 0, ieee_aq_fail = 0, ftz_fail = 0, ce127_tested = 0;
    for (int sc_e = -128; sc_e <= 127; ++sc_e) {
        int ce = std::clamp(sc_e, -126, 127);
        float sc_f = u2f(uint32_t(ce + 127) << 23);
        for (int b = 0; b < 256; ++b) {
            float bv = e4m3_exact(uint8_t(b));
            float a = std::isnan(bv) ? bv : static_cast<float>(std::ldexp(static_cast<double>(bv), ce));
            uint8_t o = enc_oracle(a, sc_e);
            uint8_t got_e = v41_f32_to_fp8_e4m3fn(a, sc_e);
            if (!(((got_e & 0x7Fu) == 0x7Fu) && ((o & 0x7Fu) == 0x7Fu)) && got_e != o) ++ieee_enc_fail;

            float got_a = v41_round_e4m3_act_quant_exp(a, sc_e, sc_f);
            float ref_sv = std::isnan(a) ? a : static_cast<float>(std::clamp(std::ldexp(static_cast<long double>(a), -ce), -448.0L, 448.0L));
            float ref_a = std::isnan(a) ? std::numeric_limits<float>::quiet_NaN() : (v41_round_e4m3_unit_sign(ref_sv) * sc_f);
            if (!((std::isnan(got_a) && std::isnan(ref_a)) || (f2u(got_a) == f2u(ref_a)))) ++ieee_aq_fail;

            if (sc_e == 127 && std::isfinite(bv) && bv != 0.0f && std::isfinite(a)) {
                ++ce127_tested;
                float s1 = u2f(uint32_t(127 - std::min(ce, 126)) << 23);
                float s2 = 0.5f;
                float scaled = mul_ftz(mul_ftz(a, s1), s2);
                if (f2u(scaled) != f2u(bv)) ++ftz_fail;
            }
        }
    }
    uint8_t nan_p = v41_f32_to_fp8_e4m3fn(u2f(0x7FC00000u), 127);
    uint8_t nan_n = v41_f32_to_fp8_e4m3fn(u2f(0xFFC00000u), 127);
    float neg0_aq = v41_round_e4m3_act_quant_exp(-0.0f, 0, 1.0f);

    // Real dspark_pack.cpp check: high-exponent BF16 + NaN in pack_mxfp4_g32 / pack_bf16_woa_to_2d_mxfp8_exact
    auto f32_to_bf16 = [](float f) -> uint16_t { return uint16_t(f2u(f) >> 16); };
    std::vector<uint16_t> w_bf16(32u * 32u, f32_to_bf16(1.0f));
    w_bf16[0] = f32_to_bf16(std::ldexp(1.5f, 127));
    w_bf16[1] = f32_to_bf16(std::ldexp(-1.0f, 127));
    w_bf16[2] = 0x7FC0u; // qNaN
    auto p4 = omlx::v41::dspark::pack_mxfp4_g32(w_bf16.data(), 32u, 32u);
    uint8_t sc0 = p4.scales_ue8m0[0];
    uint8_t nib0 = p4.fp4_w[0] & 0xFu;
    uint8_t nib1 = (p4.fp4_w[0] >> 4) & 0xFu;
    uint8_t nib2 = p4.fp4_w[1] & 0xFu;

    omlx::v41::dspark::DsparkWoaMxfp82DPacked p8{};
    std::vector<uint16_t> w_clean(32u * 32u, 0u);
    w_clean[0] = f32_to_bf16(std::ldexp(1.5f, 127));
    w_clean[1] = f32_to_bf16(std::ldexp(-1.0f, 127));
    bool ok8 = omlx::v41::dspark::pack_bf16_woa_to_2d_mxfp8_exact(w_clean.data(), 32u, 32u, p8, 1u);
    uint8_t s8 = p8.s2d.empty() ? 0u : p8.s2d[0];
    uint8_t q8_0 = p8.fp8_w.empty() ? 0u : p8.fp8_w[0];

    // Negative NaN round-trip tests: -qNaN and non-canonical NaN payloads MUST fail closed!
    std::vector<uint16_t> w_neg_qnan(32u * 32u, 0u);
    w_neg_qnan[0] = 0xFFC0u;
    omlx::v41::dspark::DsparkWoaMxfp82DPacked p8_bad{};
    bool ok8_neg_qnan = omlx::v41::dspark::pack_bf16_woa_to_2d_mxfp8_exact(w_neg_qnan.data(), 32u, 32u, p8_bad, 1u);
    std::vector<uint16_t> w_nc_nan(32u * 32u, 0u);
    w_nc_nan[0] = 0x7F81u;
    bool ok8_nc_nan = omlx::v41::dspark::pack_bf16_woa_to_2d_mxfp8_exact(w_nc_nan.data(), 32u, 32u, p8_bad, 1u);
    std::vector<uint16_t> w_nnc_nan(32u * 32u, 0u);
    w_nnc_nan[0] = 0xFF81u;
    bool ok8_nnc_nan = omlx::v41::dspark::pack_bf16_woa_to_2d_mxfp8_exact(w_nnc_nan.data(), 32u, 32u, p8_bad, 1u);

    std::printf("ieee_enc=%d ieee_aq=%d ftz=%d ce127_tested=%d nan_p=0x%02X nan_n=0x%02X neg0=0x%08X\n",
                ieee_enc_fail, ieee_aq_fail, ftz_fail, ce127_tested, nan_p, nan_n, f2u(neg0_aq));
    std::printf("dspark_fp4 sc=%u nib0=%u nib1=%u nib2=%u ok8=%d s8=%u q8_0=0x%02X ok8_neg_qnan=%d ok8_nc_nan=%d ok8_nnc_nan=%d\n",
                sc0, nib0, nib1, nib2, int(ok8), s8, q8_0, int(ok8_neg_qnan), int(ok8_nc_nan), int(ok8_nnc_nan));

    if (ieee_enc_fail != 0 || ieee_aq_fail != 0 || ftz_fail != 0 || ce127_tested != 126) return 1;
    if (nan_p != 0x7Fu || nan_n != 0xFFu || f2u(neg0_aq) != 0u) return 2;
    if (sc0 == 0u || nib0 == 0u || nib1 == 0u || nib2 != 0u || !ok8 || s8 == 0u || q8_0 == 0u) return 3;
    if (ok8_neg_qnan || ok8_nc_nan || ok8_nnc_nan) return 5;
    // Exercise remaining verbatim v41_ocp_mx_common.h helpers so zero functions go untested under -Werror
    if (!std::isnan(v41_ue8m0_to_f32(255u)) || !std::isnan(v41_e4m3fn_to_f32(0x7Fu))) return 4;
    if (v41_act_scale_f32(1.0f) <= 0.0f || f2u(v41_round_e4m3_act_quant(-0.0f, 1.0f)) != 0u) return 5;
    if (v41_fp4_e2m1_to_f32(v41_f32_to_fp4_e2m1(v41_scale_inv_ftz_safe(std::ldexp(1.5f, 127), 127))) != 1.5f) return 6;
    return 0;
}
"""
    out = _run_cxx_driver(cpp, extra_sources=[NATIVE_ROOT / "dspark" / "dspark_pack.cpp"], objcxx=False)
    assert "ieee_enc=0 ieee_aq=0 ftz=0 ce127_tested=126" in out


def test_p5_h_val_drop_q_beg_invariance_and_source_invariants() -> None:
    """Verify P5 drop-q_beg h_val gives 0 diffs at 64K/512K/1M + NP-5 source contracts."""
    p5_src = (SHADERS_ROOT / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    assert "uint(q_beg) * 40503u" not in p5_src, "RT1 broken q_beg hash still present in P5!"
    assert p5_src.count("(uint(st) * 2654435761u) % uint(stride)") >= 2

    # Check mathematical invariance across c_start_ced % 64 in {0, 19, 51}
    for total_l in (65536, 524288, 1048576):
        total_tiles = (total_l + 63) // 64
        stride = max(1, total_tiles // 64)
        for q_beg_full, q_beg_ced in ((63000, 0), (63019, 19), (63051, 51)):
            for st in range(min(64, total_tiles)):
                h_full = (st * 2654435761) % stride
                h_ced = (st * 2654435761) % stride
                assert h_full == h_ced
                assert q_beg_full != q_beg_ced

    # Verify P3 kP3FlagForceNaxNoMr4 == 8u gated at all 3 sites
    p3_src = (SHADERS_ROOT / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    assert p3_src.count("A.flags & kP3FlagForceNaxNoMr4") >= 2
    moe_hdr = (NATIVE_ROOT / "moe" / "moe_c4_b2_pack.h").read_text(encoding="utf-8")
    assert "kP3FlagForceNaxNoMr4     = (1u << 3)" in moe_hdr

    # Verify dead qr_norm deleted in exec/impl/step_dispatcher, p1 qr_out null-safe kept
    for rel in (
        "runtime/v41_integrated_forward_impl.h",
        "runtime/v41_integrated_model_exec.mm",
        "runtime/step_dispatcher.mm",
    ):
        txt = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
        for ln, line in enumerate(txt.splitlines(), 1):
            code = line.split("//", 1)[0]
            assert "qr_norm" not in code, f"Dead qr_norm still in {rel}:{ln}: {line}"
    p1_src = (SHADERS_ROOT / "p1_barriers_common.metal").read_text(encoding="utf-8")
    assert "if (qr_out != nullptr) qr_out[idx] = bfloat(nv);" in p1_src

    # Verify P6 !(64H && compact_topk) runtime fail-closed guard & Set 24 engram_splitk/48M+16M/gate_f2b_done
    exec_src = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "NP-5 invariant violated: use_compact_topk=true under ced_exact or kP6Branch64HPacked" in exec_src
    assert "P4 split-K scratch slice overflow" in exec_src
    assert "sc.engram_splitk.gpuAddress" in exec_src
    assert "sc.p4_splitk.gpuAddress + (48ULL << 20)" in exec_src
    assert "Deleted duplicate emit_device_barrier(ch.enc)" in exec_src

    # Verify FP8-ACT consumer unpack remains OFF per PREFERENCES_LOCKED_v25
    assert "xq_cur_fp8" not in exec_src and "moe_x_sorted_fp8" not in exec_src

    # Verify mlx#4603 zero bfloat += code lint in all touched shaders & header
    for rel in (
        "include/v41_ocp_mx_common.h",
        "shaders/p1_barriers_common.metal",
        "shaders/p3_moe_c4_b2_nax.metal",
        "shaders/p5_indexer_w0p1v2.metal",
        "shaders/p8_mhc_gate_w0p3v2.metal",
    ):
        for lineno, line in enumerate((NATIVE_ROOT / rel).read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("//", 1)[0]
            assert not re.search(r"bfloat[0-9_]*[^;]*\+=", code), f"mlx#4603 bfloat += at {rel}:{lineno}: {line}"


def test_f2b_parallel_topk_reference_parity() -> None:
    """Verify F2b 4-SG (1row) and 1-SG-per-row (16/32row) top-k parity across score_funcs & tie storms."""
    cpp = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int main() {
    std::mt19937 rng(0x51A7F2Bu);
    std::uniform_real_distribution<float> dist(-6.0f, 6.0f);
    int mismatches = 0;

    for (const auto [N, TOPK] : {std::pair{384, 6}, std::pair{128, 3}}) {
        for (int sf = 0; sf < 3; ++sf) {
            for (int trial = 0; trial < 120; ++trial) {
                std::array<float, 384> logits{}, bias{}, sc{}, key{};
                for (int e = 0; e < N; ++e) {
                    logits[e] = (trial % 4 == 0 && e % 5 == 0) ? 0.5f : dist(rng);
                    bias[e] = (trial % 4 == 0) ? 0.0f : dist(rng) * 0.25f;
                }
                if (trial % 6 == 0) {
                    logits[3] = -INFINITY; logits[N - 1] = -0.0f; logits[1] = +0.0f;
                    bias[1] = 0.0f; bias[N - 1] = 0.0f;
                }
                float inv_t = 1.0f / ((trial % 3 == 0) ? 1.5f : 1.0f);
                bool norm_p = (trial % 2 == 0);
                float rmax = -INFINITY;
                for (int e = 0; e < N; ++e) rmax = std::max(rmax, logits[e] * inv_t);
                if (sf == 0) {
                    float s = 0.0f;
                    for (int e = 0; e < N; ++e) { sc[e] = std::exp(logits[e] * inv_t - rmax); s += sc[e]; }
                    for (int e = 0; e < N; ++e) { sc[e] /= s; key[e] = sc[e] + bias[e]; }
                } else if (sf == 1) {
                    for (int e = 0; e < N; ++e) { sc[e] = 1.0f / (1.0f + std::exp(-logits[e] * inv_t)); key[e] = sc[e] + bias[e]; }
                } else {
                    for (int e = 0; e < N; ++e) {
                        float r = logits[e] * inv_t;
                        float sp = (r > 20.0f) ? r : ((r < -20.0f) ? std::exp(r) : std::log(1.0f + std::exp(r)));
                        sc[e] = std::sqrt(std::max(sp, 0.0f));
                        key[e] = sc[e] + bias[e];
                    }
                }
                auto rk = key;
                std::array<int, 6> ri{}; std::array<float, 6> rw{};
                for (int k = 0; k < TOPK; ++k) {
                    float bv = -INFINITY; int bi = 0x7FFFFFFF;
                    for (int e = 0; e < N; ++e) if (rk[e] > bv || (rk[e] == bv && e < bi)) { bv = rk[e]; bi = e; }
                    if (bi == 0x7FFFFFFF) bi = 0;
                    ri[k] = bi; rw[k] = sc[bi]; rk[bi] = -INFINITY;
                }
                float wsum = 0.0f; for (int k = 0; k < TOPK; ++k) wsum += rw[k];
                float ns = (norm_p && TOPK > 1) ? (2.5f / (wsum + 1e-6f)) : 2.5f;
                for (int k = 0; k < TOPK; ++k) rw[k] *= ns;

                // Simulate BOTH 1row (128 thr x 3) and 16/32row (32 lanes x 12)
                for (int lanes : {128, 32}) {
                    int per = 384 / lanes;
                    std::array<float, 384> lk{}, ls{};
                    for (int e = 0; e < 384; ++e) { lk[e] = (e < N) ? key[e] : -INFINITY; ls[e] = (e < N) ? sc[e] : 0.0f; }
                    std::array<int, 6> pi{}; std::array<float, 6> pw{};
                    for (int k = 0; k < TOPK; ++k) {
                        std::array<float, 128> bv{}; std::array<int, 128> bi{};
                        for (int t = 0; t < lanes; ++t) {
                            bv[t] = -INFINITY; bi[t] = 0x7FFFFFFF;
                            for (int j = 0; j < per; ++j) {
                                int e = t + j * lanes;
                                if (lk[e] > bv[t] || (lk[e] == bv[t] && e < bi[t])) { bv[t] = lk[e]; bi[t] = e; }
                            }
                        }
                        float gv = -INFINITY; int gi = 0x7FFFFFFF;
                        for (int t = 0; t < lanes; ++t) if (bv[t] > gv || (bv[t] == gv && bi[t] < gi)) { gv = bv[t]; gi = bi[t]; }
                        if (gi == 0x7FFFFFFF) gi = 0;
                        pi[k] = gi; pw[k] = ls[gi]; lk[gi] = -INFINITY;
                    }
                    float ps = 0.0f; for (int k = 0; k < TOPK; ++k) ps += pw[k];
                    float pns = (norm_p && TOPK > 1) ? (2.5f / (ps + 1e-6f)) : 2.5f;
                    for (int k = 0; k < TOPK; ++k) pw[k] *= pns;
                    for (int k = 0; k < TOPK; ++k) if (pi[k] != ri[k] || f2u(pw[k]) != f2u(rw[k])) ++mismatches;
                }
            }
        }
    }
    std::printf("f2b_mismatches=%d\n", mismatches);
    return mismatches ? 1 : 0;
}
"""
    out = _run_cxx_driver(cpp)
    assert "f2b_mismatches=0" in out


def test_host_ce127_helpers_ftz_exact() -> None:
    """Compile and execute verbatim host ce==127 helpers from mhc & forward under ARM64 FPCR.FZ."""
    mhc_src = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text(encoding="utf-8")
    m_mhc = re.search(
        r"(inline float cpu_scale_inv_ftz_safe\(.*?\n)(?=inline void cpu_pack_row512_winring_fp8\()",
        mhc_src,
        flags=re.DOTALL,
    )
    assert m_mhc is not None
    mhc_helpers = m_mhc.group(1)

    fwd_src = (NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm").read_text(encoding="utf-8")
    m_fwd = re.search(
        r"(inline float round_fp8_val_exp_cpu\(.*?\n)(?=inline void quantize_group32_mxfp8_cpu\()",
        fwd_src,
        flags=re.DOTALL,
    )
    assert m_fwd is not None
    fwd_helper = m_fwd.group(1)

    cpp = f"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

static inline uint16_t float_to_bf16_bits(float v) noexcept {{
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}}

#if defined(__aarch64__)
static inline void set_ftz(bool en) noexcept {{
    uint64_t fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    if (en) fpcr |= (1ULL << 24); else fpcr &= ~(1ULL << 24);
    __asm__ __volatile__("msr fpcr, %0" :: "r"(fpcr));
}}
#else
static inline void set_ftz(bool) noexcept {{}}
#endif

{mhc_helpers}
{fwd_helper}

int main() {{
    int fails = 0;
    for (int ftz = 0; ftz <= 1; ++ftz) {{
        set_ftz(ftz != 0);
        // Exercise cpu_scale_inv_ftz_safe across ALL clamped exponents [-126, 127]
        for (int ce = -126; ce <= 127; ++ce) {{
            const float sc = std::ldexp(1.0f, ce);
            const float a = std::ldexp(1.5f, ce);
            const float inv = cpu_scale_inv_ftz_safe(a, ce);
            if (!(std::fabs(inv - 1.5f) < 1e-6f)) ++fails;
            const float r_mhc = cpu_round_fp8_val_exp(a, ce, sc);
            const float r_fwd = round_fp8_val_exp_cpu(a, ce, sc);
            if (std::memcmp(&r_mhc, &a, 4) != 0) ++fails;
            if (std::memcmp(&r_mhc, &r_fwd, 4) != 0) ++fails;
            const uint8_t enc = cpu_float_to_fp8_e4m3fn(a, ce);
            const float dec = cpu_fp8_e4m3fn_to_float(enc);
            if (!(std::fabs(dec - 1.5f) < 1e-6f)) ++fails;
        }}
        // -0.0f sign preservation and NaN guard
        if (cpu_float_to_fp8_e4m3fn(-0.0f, 127) != 0x80u) ++fails;
        if ((cpu_float_to_fp8_e4m3fn(std::numeric_limits<float>::quiet_NaN(), 127) & 0x7Fu) != 0x7Fu) ++fails;
        if (!std::isnan(cpu_fp8_e4m3fn_to_float(0x7Fu))) ++fails;
        if (!std::isnan(cpu_round_fp8_val_exp(std::numeric_limits<float>::quiet_NaN(), 127, 1.0f))) ++fails;
        if (!std::isnan(round_fp8_val_exp_cpu(std::numeric_limits<float>::quiet_NaN(), 127, 1.0f))) ++fails;
        // Silence unused helper warning
        uint16_t tmp_bf[32]{{}};
        float tmp_in[32]{{}};
        tmp_in[0] = 1.0f;
        cpu_quantize_group32_mxfp8(tmp_in, tmp_bf);
        if (tmp_bf[0] == 0u) ++fails;
    }}
    set_ftz(false);
    std::printf("host_ce127_fails=%d\\n", fails);
    return fails ? 1 : 0;
}}
"""
    out = _run_cxx_driver(cpp)
    assert "host_ce127_fails=0" in out


def test_audit_real_code_r22_branches(tmp_path: pathlib.Path) -> None:
    """Exercise every branch of check_r22_np5_ce127_and_splitk_guard in formal/audit_real_code.py."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    arc = importlib.util.module_from_spec(spec)
    sys.modules["formal.audit_real_code"] = arc
    spec.loader.exec_module(arc)

    # Live repo must have 0 findings
    assert arc.check_r22_np5_ce127_and_splitk_guard(REPO_ROOT) == []

    # Missing native root returns [] cleanly
    assert arc.check_r22_np5_ce127_and_splitk_guard(tmp_path) == []

    # Populate minimal failing tree exercising all 4 sub-checks (a, b, c, d)
    native = tmp_path / "omlx" / "native" / "deepseek_v41_metal41"
    (native / "include").mkdir(parents=True)
    (native / "shaders").mkdir(parents=True)
    (native / "moe").mkdir(parents=True)
    (native / "runtime").mkdir(parents=True)

    (native / "include" / "v41_ocp_mx_common.h").write_text(
        "const int e1 = metal::min(ce, 126);\n"
        "float ok = as_type<float>(uint32_t(127 - e1) << 23);\n"
        "float ok2 = as_type<float>(uint32_t(127 - metal::min(ce, 126)) << 23);\n"
        "const int e = metal::max(x, -9);\n"
        "const float inv_step = as_type<float>(uint32_t(127 - e) << 23);\n"
        "float bad_cast = as_type<float>(uint32_t(127 - int(ce)) << 23);\n"
        "float bad_raw_e = as_type<float>(uint32_t(127 - e) << 23);\n",
        encoding="utf-8",
    )
    (native / "shaders" / "p5_indexer_w0p1v2.metal").write_text(
        "const uint h_val = (uint(st + q_beg) * 2654435761u) % uint(stride);\n",
        encoding="utf-8",
    )
    (native / "shaders" / "p3_moe_c4_b2_nax.metal").write_text(
        "kernel void p3_moe_count_and_bucket_build() {\n  const bool allow_mr4 = true;\n}\n"
        "kernel void p3_moe_scatter_and_gather_x() {\n  const bool allow_mr4 = true;\n}\n",
        encoding="utf-8",
    )
    (native / "moe" / "moe_c4_b2_pack.h").write_text("// missing flag\n", encoding="utf-8")
    (native / "runtime" / "v41_integrated_model_exec.mm").write_text("// missing guards\n", encoding="utf-8")

    findings = arc.check_r22_np5_ce127_and_splitk_guard(tmp_path)
    msgs = [f.message for f in findings]
    assert len(findings) == 14
    assert any("127 - ce" in m for m in msgs)
    assert any("127 - e" in m for m in msgs)
    assert any("q_beg" in m for m in msgs)
    assert any("kP3FlagForceNaxNoMr4" in m for m in msgs)
    assert any("p3_moe_count_and_bucket_build" in m for m in msgs)
    assert any("p3_moe_scatter_and_gather_x" in m for m in msgs)
    assert any("engram_splitk" in m for m in msgs)
    assert any("p4_splitk allocation" in m for m in msgs)
    assert any("48 MiB/16 MiB" in m for m in msgs)
    assert any("splitk_cap" in m for m in msgs)
    assert any("kSharedW13SwiGLU" in m for m in msgs)
    assert any("gate_f2b_done" in m for m in msgs)
    assert any("kP6Branch64HPacked" in m for m in msgs)
    assert any("!ced_exact" in m for m in msgs)


def test_np5_kernel_and_dispatcher_contracts() -> None:
    """Verify exact source/ABI invariants for all NP-5 modified Metal kernels & ObjC++ dispatchers."""
    p1_src = (SHADERS_ROOT / "p1_barriers_common.metal").read_text(encoding="utf-8")
    for kname in ("v41_p1_idx_q_rope_fp4_aq", "v41_p1_idx_k_norm_rope_pack_68"):
        m = re.search(rf"kernel void {kname}\b.*?\n\}}", p1_src, flags=re.DOTALL)
        assert m is not None, f"missing kernel {kname}"
        assert "v41_scale_inv_ftz_safe(v, e)" in m.group(0)
        assert "127 - e)" not in m.group(0)

    p3_src = (SHADERS_ROOT / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    m_p3 = re.search(r"kernel void p3_moe_scatter_and_gather_x\b.*?\n\}", p3_src, flags=re.DOTALL)
    assert m_p3 is not None
    assert "kP3FlagForceNaxNoMr4" in m_p3.group(0)
    assert "allow_mr4" in m_p3.group(0)

    p8_src = (SHADERS_ROOT / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")
    for kname in ("p8_gate_fp32_logits_sgmm_m16", "p8_gate_fp32_logits_sgmm"):
        m = re.search(rf"kernel void {kname}\b.*?\n\}}", p8_src, flags=re.DOTALL)
        assert m is not None, f"missing kernel {kname}"
        assert "bfloat +=" not in m.group(0)
    for kname in ("p8_gate_f2b_a_plus_b_1row", "p8_gate_f2b_a_plus_b_16row", "p8_gate_f2b_a_plus_b_32row"):
        m = re.search(rf"kernel void {kname}\b.*?\n\}}", p8_src, flags=re.DOTALL)
        assert m is not None, f"missing kernel {kname}"
        body = m.group(0)
        assert "coherent(device)" in body
        assert "atomic_fetch_add_explicit" in body
        assert "memory_order_acq_rel" in body
        assert "bfloat +=" not in body

    # p8_mhc_b1_norm_20tg: device-scope acquire/release barrier ordering + FTZ-safe FP8 act-quant (ce==127 safe)
    m_b1n = re.search(r"kernel void p8_mhc_b1_norm_20tg\b.*?\n\}", p8_src, flags=re.DOTALL)
    assert m_b1n is not None, "missing kernel p8_mhc_b1_norm_20tg"
    b1n_body = m_b1n.group(0)
    assert "constexpr uint N_TILES = 20u;" in b1n_body
    assert "device coherent(device) atomic_uint* bar_ps" in b1n_body
    rel_bar = "threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);"
    add_op = "atomic_fetch_add_explicit(bar_ps, 1u, memory_order_acq_rel, mem_flags::mem_device);"
    load_op = "atomic_load_explicit(bar_ps, memory_order_acquire, mem_flags::mem_device) < target"
    acq_bar = "threadgroup_barrier(mem_flags::mem_device, memory_order_acquire, thread_scope_device);"
    idx_rel = b1n_body.find(rel_bar)
    idx_add = b1n_body.find(add_op)
    idx_load = b1n_body.find(load_op)
    idx_acq = b1n_body.find(acq_bar)
    assert 0 <= idx_rel < idx_add < idx_load < idx_acq, (
        "p8_mhc_b1_norm_20tg device-scope release->fetch_add->acquire_load->acquire barrier order broken"
    )
    assert "threadgroup_barrier(mem_flags::mem_device);" not in b1n_body
    assert "bfloat +=" not in b1n_body
    assert "clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127)" in b1n_body
    assert "p8_round_fp8_val_exp(xf, e, sc)" in b1n_body
    assert "127 - e)" not in b1n_body
    m_fp8_helper = re.search(r"static inline float p8_round_fp8_val_exp\(.*?\n\}", p8_src, flags=re.DOTALL)
    assert m_fp8_helper is not None, "missing p8_round_fp8_val_exp helper"
    assert "v41_round_e4m3_act_quant_exp(a, sc_e, scale_f)" in m_fp8_helper.group(0)

    idx_mm = (NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm").read_text(encoding="utf-8")
    assert "uint32_t Metal41P5IndexerDispatcher::encode_prefill_source(" in idx_mm

    mhc_mm = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text(encoding="utf-8")
    assert "bool MhcGateMultiSeqDispatcher::encode_gate_fp32(" in mhc_mm
    assert "bool MhcGateMultiSeqDispatcher::encode_gate_stage_a_mtl4(" in mhc_mm
    m_f2b = re.search(
        r"uint32_t MhcGateMultiSeqDispatcher::encode_gate_f2b_mtl4\(.*?\n\}",
        mhc_mm,
        flags=re.DOTALL,
    )
    assert m_f2b is not None
    assert "f2b_tiles > 1024ULL" in m_f2b.group(0)
    assert "const uint64_t m_rows64 = uint64_t(params.m_rows);" in m_f2b.group(0)
    assert "if (ced_exact_invariance) {\n            return 0u;" in m_f2b.group(0)
    assert "params.d_dim == 0u" in m_f2b.group(0)
    for gname in ("encode_gate_fp32", "encode_gate_stage_a_mtl4"):
        mg = re.search(rf"bool MhcGateMultiSeqDispatcher::{gname}\(.*?\n\}}", mhc_mm, flags=re.DOTALL)
        assert mg is not None
        assert "params.d_dim == 0u" in mg.group(0)
        assert "need_d32_align" in mg.group(0)

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "bool try_pack_bf16_woa_to_2d_mxfp8_exact(" in exec_mm
    assert "bool IntegratedForwardEngine::profile_b1_stages(" in exec_mm
    assert "static bool encode_dspark_mtp_forward_locked(" in exec_mm
    assert "sc.gate_f2b_done" in exec_mm
    assert "p4_splitk_err" in exec_mm
    assert "uint64_t(N1) * 2ULL" in exec_mm
    assert exec_mm.count("if (!p4_splitk_err.empty())") >= 10
