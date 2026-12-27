# SPDX-License-Identifier: MIT
"""GPU verification & DEV-18 Test-8 suite for UP1-P04 (execute via FIFO mutex ticket only)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
from typing import Any

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
V41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _compile_and_run_p6_live(env_overrides: dict[str, str]) -> dict[str, Any]:
    driver_src = r"""
#include <cstdio>
#include "csa2/csa2_w0p2v3_dispatch.h"
int main(int argc, char** argv) {
    char buf[4096] = {0};
    int rc = p6_csa2_verify_metal41_live(argv[1], buf, sizeof(buf));
    std::printf("%s\n", buf);
    return rc;
}
"""
    with tempfile.TemporaryDirectory(prefix="up1_p04_p6_") as td:
        drv = pathlib.Path(td) / "driver.mm"
        exe = pathlib.Path(td) / "driver"
        drv.write_text(driver_src)
        cmd = [
            "clang++",
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            f"-I{V41_ROOT}",
            str(V41_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm"),
            str(drv),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(exe),
        ]
        subprocess.run(cmd, check=True)
        env = os.environ.copy()
        env.update(env_overrides)
        proc = subprocess.run(
            [str(exe), str(V41_ROOT / "shaders" / "p6_csa2_w0p2v3.metal")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"rc={proc.returncode} stdout={proc.stdout} stderr={proc.stderr}"
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        assert isinstance(parsed, dict)
        return parsed


def _compile_and_run_p2_live(env_overrides: dict[str, str]) -> dict[str, Any]:
    driver_src = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "statepool/decode_attn_dispatch.h"

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static double e4m3_to_f64(uint8_t b) {
    const uint32_t mag = b & 0x7Fu;
    const double sgn = (b & 0x80u) ? -1.0 : 1.0;
    if (mag == 0x7Fu) return std::nan("");
    if (mag < 8u) return sgn * (static_cast<double>(mag) * 0.001953125);
    const int exp = static_cast<int>(mag >> 3) - 7;
    const double mant = 1.0 + static_cast<double>(mag & 7u) / 8.0;
    return sgn * std::ldexp(mant, exp);
}

static double fp4_e2m1(uint32_t nib) {
    static constexpr double kLut[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
       -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    return kLut[nib & 15u];
}

static double ue8m0_to_f64(uint8_t sc) {
    return std::ldexp(1.0, static_cast<int>(sc) - 127);
}

static void decode_win_row(const uint8_t* row, std::vector<double>& out) {
    for (int d = 0; d < 512; ++d) {
        out[static_cast<size_t>(d)] = e4m3_to_f64(row[d]) * ue8m0_to_f64(row[512 + (d >> 5)]);
    }
}

static void decode_pool_row(const uint8_t* row, std::vector<double>& out) {
    for (int d = 0; d < 512; ++d) {
        const uint8_t pb = row[d >> 1];
        const uint32_t nib = (d & 1) ? (pb >> 4) : (pb & 0xFu);
        out[static_cast<size_t>(d)] = fp4_e2m1(nib) * e4m3_to_f64(row[256 + (d >> 4)]);
    }
}

struct ParityStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    uint32_t nan_or_inf = 0u;
};

static ParityStats compute_ref_and_compare(
    const std::vector<uint16_t>& q_bf16,
    const std::vector<float>& sinks,
    const std::vector<std::vector<double>>& keys,
    const std::vector<uint16_t>& got_bf16)
{
    constexpr int H = 64;
    constexpr int D = 512;
    const double scale = 1.0 / std::sqrt(512.0);
    ParityStats st{};
    double sum_abs = 0.0;
    const int K = static_cast<int>(keys.size());
    std::vector<double> scores(static_cast<size_t>(K));
    for (int h = 0; h < H; ++h) {
        double m = static_cast<double>(sinks[static_cast<size_t>(h)]);
        for (int k = 0; k < K; ++k) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) {
                dot += static_cast<double>(bf16_to_f32(q_bf16[static_cast<size_t>(h * D + d)])) * keys[static_cast<size_t>(k)][static_cast<size_t>(d)];
            }
            const double s = dot * scale;
            scores[static_cast<size_t>(k)] = s;
            if (s > m) m = s;
        }
        double denom = std::exp(static_cast<double>(sinks[static_cast<size_t>(h)]) - m);
        std::vector<double> w(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) {
            w[static_cast<size_t>(k)] = std::exp(scores[static_cast<size_t>(k)] - m);
            denom += w[static_cast<size_t>(k)];
        }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += w[static_cast<size_t>(k)] * keys[static_cast<size_t>(k)][static_cast<size_t>(d)];
            }
            const double ref = acc / denom;
            const float got = bf16_to_f32(got_bf16[static_cast<size_t>(h * D + d)]);
            if (!std::isfinite(got)) {
                ++st.nan_or_inf;
                continue;
            }
            const double ae = std::abs(static_cast<double>(got) - ref);
            if (ae > st.max_abs) st.max_abs = ae;
            sum_abs += ae;
        }
    }
    st.mean_abs = sum_abs / static_cast<double>(H * D);
    return st;
}

static uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    char err[1024] = {0};
    V41P2Handle* h = v41_p2_create_ex(argv[1], 16u, 16u, 0u, 0u, err, sizeof(err));
    if (!h) {
        std::fprintf(stderr, "v41_p2_create_ex failed: %s\n", err);
        return 3;
    }

    int32_t* slot_pos = v41_p2_slot_pos_ptr(h);
    uint8_t* win_ring = v41_p2_win_ring_ptr(h);
    int32_t* topk_idx = v41_p2_topk_idx_ptr(h);
    int32_t pg = v41_p2_alloc_kv_page(h);
    if (pg < 0 || v41_p2_set_page_table_entry(h, 0u, 0u, 0u, pg) != 0) {
        std::fprintf(stderr, "page alloc/map failed\n");
        v41_p2_destroy(h);
        return 4;
    }

    uint64_t rng = 0x50345550313034ULL;
    std::vector<uint16_t> q_bf16(64u * 512u);
    for (auto& v : q_bf16) {
        const float rf = (static_cast<double>(splitmix64(rng) & 0xFFFFu) / 32768.0 - 1.0) * 0.5;
        v = f32_to_bf16(rf);
    }
    std::vector<float> sinks(64u);
    for (size_t i = 0; i < 64u; ++i) {
        sinks[i] = static_cast<float>((static_cast<double>(splitmix64(rng) & 0xFFFFu) / 32768.0 - 1.0) * 0.25);
    }
    std::vector<float> cos_v(32u, 1.0f), sin_v(32u, 0.0f);
    uint16_t slot0 = 0u;

    // Populate layer 0 window (32 rows for pos=31, 2 tiles of 16 -> tests SWA strip rescale on ALL 16 heads!)
    std::vector<std::vector<double>> keys_swa(32u, std::vector<double>(512u));
    for (uint32_t r = 0u; r < 32u; ++r) {
        uint8_t* dst = win_ring + static_cast<size_t>(r) * kWinRowBytes;
        for (uint32_t d = 0u; d < 512u; ++d) {
            const uint8_t sgn = static_cast<uint8_t>((splitmix64(rng) & 1u) << 7);
            const uint8_t mag = static_cast<uint8_t>(0x20u + (splitmix64(rng) % 0x18u)); // finite normal E4M3
            dst[d] = sgn | mag;
        }
        // Vary scales slightly across tiles so tile 1 rescales tile 0!
        std::memset(dst + 512u, (r >= 16u) ? 0x7Eu : 0x7Cu, 16u);
        decode_win_row(dst, keys_swa[r]);
    }

    // Populate layer 2 window (128 rows) + pooled page (64 rows) for pos=127 (total_k = 192!)
    std::vector<std::vector<double>> keys_l2(192u, std::vector<double>(512u));
    uint8_t* win_l2 = win_ring + static_cast<size_t>(2u) * static_cast<size_t>(kMaxBatch) * static_cast<size_t>(kWinSize) * static_cast<size_t>(kWinRowBytes);
    for (uint32_t r = 0u; r < 128u; ++r) {
        uint8_t* dst = win_l2 + static_cast<size_t>(r) * kWinRowBytes;
        for (uint32_t d = 0u; d < 512u; ++d) {
            const uint8_t sgn = static_cast<uint8_t>((splitmix64(rng) & 1u) << 7);
            const uint8_t mag = static_cast<uint8_t>(0x20u + (splitmix64(rng) % 0x18u));
            dst[d] = sgn | mag;
        }
        std::memset(dst + 512u, (r >= 64u) ? 0x7Eu : 0x7Cu, 16u);
        decode_win_row(dst, keys_l2[r]);
    }
    uint8_t* kv_pg = v41_p2_kv_page_ptr(h, pg);
    for (uint32_t r = 0u; r < 64u; ++r) {
        uint8_t* dst = kv_pg + static_cast<size_t>(r) * kCompRowBytes;
        for (uint32_t d = 0u; d < 256u; ++d) {
            dst[d] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
        }
        std::memset(dst + 256u, (r >= 32u) ? 0x2Cu : 0x24u, 32u); // small finite E4M3 scales
        decode_pool_row(dst, keys_l2[128u + r]);
    }
    for (uint32_t k = 0u; k < 512u; ++k) {
        topk_idx[k] = (k < 64u) ? static_cast<int32_t>(k) : -1;
    }

    auto run_case = [&](uint32_t layer_idx, int32_t pos, uint32_t regime, uint32_t sk,
                        const std::vector<std::vector<double>>& keys) -> ParityStats {
        slot_pos[0] = pos;
        std::vector<uint16_t> out(64u * 512u, 0x7FC0u);
        int rc = v41_p2_run_decode_attn(
            h, q_bf16.data(), sinks.data(), cos_v.data(), sin_v.data(), &slot0,
            1u, layer_idx, 0u, regime, sk, out.data(), err, sizeof(err));
        if (rc != 0) {
            std::fprintf(stderr, "run failed layer=%u regime=%u sk=%u: %s\n", layer_idx, regime, sk, err);
            std::exit(5);
        }
        return compute_ref_and_compare(q_bf16, sinks, keys, out);
    };

    const auto sel_b1 = omlx::v41::select_decode_attn_regime(1u, 2u, 127, false);
    const ParityStats s_swa     = run_case(0u, 31,  2u, 1u, keys_swa); // v41_p2_bk16_hg4_swa (2 tiles!)
    const ParityStats s_b1_sk1  = run_case(2u, 127, 0u, 0u, keys_l2);  // v41_p2_reg_alu_b1_sk1_8sg (kAuto @ pos=127!)
    const ParityStats s_nax_h64 = run_case(2u, 127, 3u, 1u, keys_l2);  // v41_p2_nax_h64_bk64 (SK=1, 3 tiles!)
    const ParityStats s_bk128   = run_case(2u, 127, 4u, 1u, keys_l2);  // v41_p2_bk128_vec_sk1 (SK=1, 192 keys!)
    const ParityStats s_a1_bk64 = run_case(2u, 127, 5u, 1u, keys_l2);  // v41_p2_a1_bk64_8sg_sk1 (SK=1, 3 tiles!)

    v41_p2_destroy(h);

    const bool ok =
        (sel_b1.regime == omlx::v41::DecodeAttnRegime::kRegAluSk && sel_b1.sk == 1u) &&
        (s_swa.nan_or_inf == 0u && s_swa.max_abs < 0.05 && s_swa.mean_abs < 5e-3) &&
        (s_b1_sk1.nan_or_inf == 0u && s_b1_sk1.max_abs < 0.05 && s_b1_sk1.mean_abs < 5e-3) &&
        (s_nax_h64.nan_or_inf == 0u && s_nax_h64.max_abs < 0.05 && s_nax_h64.mean_abs < 5e-3) &&
        (s_bk128.nan_or_inf == 0u && s_bk128.max_abs < 0.05 && s_bk128.mean_abs < 5e-3) &&
        (s_a1_bk64.nan_or_inf == 0u && s_a1_bk64.max_abs < 0.05 && s_a1_bk64.mean_abs < 5e-3);

    std::printf(
        "{\"ok\":%s,\"b1_127_sk\":%u,"
        "\"swa_max\":%.6f,\"swa_mean\":%.6f,\"swa_bad\":%u,"
        "\"b1_sk1_max\":%.6f,\"b1_sk1_mean\":%.6f,\"b1_sk1_bad\":%u,"
        "\"nax_h64_max\":%.6f,\"nax_h64_mean\":%.6f,\"nax_h64_bad\":%u,"
        "\"bk128_max\":%.6f,\"bk128_mean\":%.6f,\"bk128_bad\":%u,"
        "\"a1_bk64_max\":%.6f,\"a1_bk64_mean\":%.6f,\"a1_bk64_bad\":%u}\n",
        ok ? "true" : "false",
        sel_b1.sk,
        s_swa.max_abs, s_swa.mean_abs, s_swa.nan_or_inf,
        s_b1_sk1.max_abs, s_b1_sk1.mean_abs, s_b1_sk1.nan_or_inf,
        s_nax_h64.max_abs, s_nax_h64.mean_abs, s_nax_h64.nan_or_inf,
        s_bk128.max_abs, s_bk128.mean_abs, s_bk128.nan_or_inf,
        s_a1_bk64.max_abs, s_a1_bk64.mean_abs, s_a1_bk64.nan_or_inf);
    return ok ? 0 : 6;
}
"""
    with tempfile.TemporaryDirectory(prefix="up1_p04_p2_") as td:
        drv = pathlib.Path(td) / "driver.mm"
        exe = pathlib.Path(td) / "driver"
        drv.write_text(driver_src)
        cmd = [
            "clang++",
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            f"-I{V41_ROOT}",
            f"-I{V41_ROOT / 'include'}",
            str(V41_ROOT / "statepool" / "state_pool.mm"),
            str(V41_ROOT / "statepool" / "decode_attn_dispatch.mm"),
            str(drv),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(exe),
        ]
        subprocess.run(cmd, check=True)
        env = os.environ.copy()
        env.update(env_overrides)
        proc = subprocess.run(
            [str(exe), str(V41_ROOT / "shaders")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"rc={proc.returncode} stdout={proc.stdout} stderr={proc.stderr}"
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        assert isinstance(parsed, dict)
        return parsed


def test_p6_default_exp_and_dev18_test8_zero_nan() -> None:
    rep = _compile_and_run_p6_live(
        {"OMLX_V41_P4_USE_PRECISE_EXP2": "0", "OMLX_V41_P4_SHORT_1X8": "0"}
    )
    assert rep["ok"] is True
    assert rep["use_precise_exp2"] is False
    assert rep["huge_nan_violations"] == 0
    assert rep["huge_inf_violations"] == 0
    assert rep["inf_to_nan_ok"] is True
    assert rep["short_1x8_sram_bytes"] == 6176


def test_p6_1x8_nv64_short_ab_and_dev18_test8() -> None:
    rep = _compile_and_run_p6_live(
        {"OMLX_V41_P4_USE_PRECISE_EXP2": "0", "OMLX_V41_P4_SHORT_1X8": "1"}
    )
    assert rep["ok"] is True
    assert rep["short_1x8_sram_bytes"] == 6176
    assert rep["huge_nan_violations"] == 0
    assert rep["huge_inf_violations"] == 0
    assert rep["inf_to_nan_ok"] is True


def test_p6_opt_in_precise_exp2_gate2_and_dev18() -> None:
    rep = _compile_and_run_p6_live(
        {"OMLX_V41_P4_USE_PRECISE_EXP2": "1", "OMLX_V41_P4_SHORT_1X8": "1"}
    )
    assert rep["ok"] is True
    assert rep["use_precise_exp2"] is True
    assert rep["huge_nan_violations"] == 0
    assert rep["huge_inf_violations"] == 0
    assert rep["inf_to_nan_ok"] is True


def test_p2_all_modified_kernels_parity_and_b1_127_sk1() -> None:
    rep = _compile_and_run_p2_live({"OMLX_V41_P4_USE_PRECISE_EXP2": "0"})
    assert rep["ok"] is True
    assert rep["b1_127_sk"] == 1
    for k in ("swa", "b1_sk1", "nax_h64", "bk128", "a1_bk64"):
        assert rep[f"{k}_bad"] == 0
