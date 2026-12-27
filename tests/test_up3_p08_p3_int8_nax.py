# SPDX-License-Identifier: MIT
"""Pure-Python CPU verification test for Campaign UP-3 Pillar UP3-P08.

Verifies without MLX or macOS .so imports:
  1. Expanded b2_base=120u across exact 5 real tensors (L36.w2, L37.w2, L38.w2, L39.w3, L39.w2)
     and L39.W2 sc==127 bit-exact split-exponent FP32 delta math.
  2. Exact 4x256 (1,024-entry) kB2E2M1x2 / kH1B2E2M1x2 LUT parity in both P3 shader & H1 probe.
  3. Method D P4 OTF E4M3->INT8 1D g64 exponent constant (148 - emax_rel, max_abs=120 <= 127).
  4. ABI/header contracts (P3Int8StageAArgs, P3Int8NaxArgs, Up3TrackBOptInFlags, kP3FlagB2Int8Nax,
     kMhcFlagK2Int8G64Bf16, Mode A/B k2_prefill wiring, Track B opt-ins strictly OFF by default).
  5. Mandatory M=4,096 dual-grid Gate 2 KLD helper (ci/kld_thresholds.json unchanged).
  6. Rebuilt W0-UP3-H1 probe wheel (p3_int8_nax_bench_v2.{metal,mm}) completeness & zero-stub checks.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METAL41 = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _expected_b2_lut_table() -> list[list[int]]:
    e2m1_x2 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
    table: list[list[int]] = []
    for d2 in range(4):
        row: list[int] = []
        for b in range(256):
            lo = (e2m1_x2[b & 0xF] << d2) & 0xFF
            hi = (e2m1_x2[(b >> 4) & 0xF] << d2) & 0xFF
            row.append(lo | (hi << 8))
        table.append(row)
    return table


def _parse_metal_lut(src: str, symbol: str) -> list[list[int]]:
    m = re.search(rf"constant\s+ushort\s+{re.escape(symbol)}\s*\[4\]\s*\[256\]\s*=\s*\{{(.*?)\n\}};", src, re.S)
    assert m is not None, f"Missing {symbol}[4][256] LUT definition"
    vals = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]{4}", m.group(1))]
    assert len(vals) == 1024, f"Expected 1024 LUT entries for {symbol}, got {len(vals)}"
    return [vals[d * 256 : (d + 1) * 256] for d in range(4)]


def test_expanded_b2_base_120_exact_five_tensors() -> None:
    abi = (METAL41 / "include" / "v41_metal41_abi.h").read_text(encoding="utf-8")
    assert "kP3B2Base120              = 120u;" in abi
    assert "return (role == 2u && layer_idx >= 36u && layer_idx <= 39u) || (role == 1u && layer_idx == 39u);" in abi

    def is_120(layer_idx: int, role: int) -> bool:
        return (role == 2 and 36 <= layer_idx <= 39) or (role == 1 and layer_idx == 39)

    tensors_120 = {(layer_idx, r) for layer_idx in range(40) for r in range(3) if is_120(layer_idx, r)}
    assert tensors_120 == {(36, 2), (37, 2), (38, 2), (39, 1), (39, 2)}
    assert len(tensors_120) == 5

    # Verify L39.W2 sc==127 bit-exact split-exponent delta math vs b2_base=120u
    sc_true = 127
    b2_base = 120
    s_sum = sc_true + 141
    e1 = s_sum >> 1
    e2 = s_sum - e1
    assert (e1, e2) == (134, 134)
    # Effective multiplier on d_raw (which is scaled by 2^-14) must equal 2^(sc_true - 127) * 2^14 = 2^14
    true_mult = (2.0 ** (e1 - 127)) * (2.0 ** (e2 - 127))
    def_mult = 2.0 ** ((b2_base + 14) - 127)
    d_raw = 0.375
    acc_default = d_raw * def_mult
    acc_corrected = (acc_default - d_raw * def_mult) + d_raw * true_mult
    exact = d_raw * (2.0 ** 14)
    assert math.isclose(acc_corrected, exact, rel_tol=0.0, abs_tol=1e-12)


def test_b2_pack_and_dispatch_per_tensor_base_120_wired() -> None:
    hdr = (METAL41 / "moe" / "moe_c4_b2_pack.h").read_text(encoding="utf-8")
    cpp = (METAL41 / "moe" / "moe_c4_b2_pack.cpp").read_text(encoding="utf-8")
    dsp_h = (METAL41 / "moe" / "moe_dispatch.h").read_text(encoding="utf-8")
    dsp_mm = (METAL41 / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    exe = (METAL41 / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")

    assert "kP3BaseExtW3Base120      = (1u << 0);" in hdr
    assert "v41_p3_unpack_b2_base_w1" in hdr
    assert "v41_p3_unpack_b2_base_w2" in hdr
    assert "v41_p3_unpack_b2_base_w3" in hdr
    assert "b2_base_w1" in cpp and "b2_base_w3" in cpp and "b2_base_w2" in cpp
    assert "v41_p3_pack_w13_b2_with_base" in dsp_h and "v41_p3_pack_w2_b2_with_base" in dsp_h
    assert "v41_p3_pack_w13_b2_with_base" in dsp_mm and "v41_p3_pack_w2_b2_with_base" in dsp_mm
    assert "v41_p3_tensor_b2_base(l, 0u)" in exe
    assert "v41_p3_tensor_b2_base(l, 1u)" in exe
    assert "v41_p3_tensor_b2_base(l, 2u)" in exe


def test_b2fold_2kb_lut_bit_exact_in_p3_and_h1() -> None:
    expected = _expected_b2_lut_table()
    # Lossless signed int8 range check (max |8 * 12| = 96 <= 127)
    for d2 in range(4):
        for entry in expected[d2]:
            lo = entry & 0xFF
            hi = (entry >> 8) & 0xFF
            lo_s = lo - 256 if lo >= 128 else lo
            hi_s = hi - 256 if hi >= 128 else hi
            assert -96 <= lo_s <= 96 and -96 <= hi_s <= 96

    p3_src = (METAL41 / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    h1_src = (METAL41 / "probes" / "p3_int8_nax_bench_v2.metal").read_text(encoding="utf-8")
    assert _parse_metal_lut(p3_src, "kB2E2M1x2") == expected
    assert _parse_metal_lut(h1_src, "kH1B2E2M1x2") == expected


def test_p3_int8_nax_kernels_and_no_hardcoded_apply_b2_delta() -> None:
    p3_src = (METAL41 / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    # Every apply_b2_delta definition must take explicit b2_base
    assert "static inline float apply_b2_delta(float acc, float d_raw, uchar sc_true, uint b2_base)" in p3_src
    # Zero unguarded hardcoded kP3B2ScaleBase inside apply_b2_delta body
    m_abd = re.search(r"static inline float apply_b2_delta\([^)]*\)\s*\{([^}]*)\}", p3_src)
    assert m_abd is not None and "kP3B2ScaleBase" not in m_abd.group(1)

    required_kernels = [
        "p3_int8_stage_a_g64_bf16",
        "p3_int8_stage_a_g128_bf16",
        "p3_w13_int8_b2_g64bf16_bk64_nsg8",
        "p3_w2_int8_b2_g64bf16_bk64_nsg8",
        "p3_w13_int8_b2_g64bf16_bk32_tga_nsg8",
        "p3_w2_int8_b2_g64bf16_bk32_tga_nsg8",
        "p3_w13_int8_b2_g128bf16_bk64_nsg8",
        "p3_w2_int8_b2_g128bf16_bk64_nsg8",
        "p3_w13_int8_b2_g64bf16_mreuse2_bm128_nsg8",
        "p3_w13_mr4_int8_b2_g64bf16",
        "p3_w2_mr4_int8_b2_g64bf16",
    ]
    for fn in required_kernels:
        assert f"kernel void {fn}(" in p3_src, f"Missing kernel {fn}"

    # Verify BK=32 2-sub-step multiply + multiply_accumulate AND M_reuse=2 single reused acc
    assert "matmul2d_descriptor::mode::multiply)" in p3_src
    assert "matmul2d_descriptor::mode::multiply_accumulate)" in p3_src


def test_scatter_and_gather_x_copies_small_experts_for_int8_nax_and_force_nax() -> None:
    p3_src = (METAL41 / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    m = re.search(
        r"kernel void p3_moe_scatter_and_gather_x\((.*?)\n\}\n",
        p3_src,
        re.S,
    )
    assert m is not None, "Missing p3_moe_scatter_and_gather_x kernel"
    body = m.group(1)
    assert "(ecounts[e] <= 4u) ? ~0u : pos" not in body
    assert (
        "const bool need_copy = (ecounts[e] > 4u) || ((A.flags & (kP3FlagB2Int8Nax | kP3FlagForceNaxNoMr4)) != 0u);"
        in body
    )
    assert "atomic_store_explicit(&tg_pos, need_copy ? pos : ~0u, memory_order_relaxed);" in body


def test_p4_otf_tb4a_method_d_148_exhaustive() -> None:
    def e4m3_val(b: int) -> float | None:
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            return None
        if e == 0:
            return s * (m / 8.0) * (2.0 ** -6)
        return s * (1.0 + m / 8.0) * (2.0 ** (e - 7))

    max_abs = 0
    for em in range(1, 16):
        sh = 148 - 127 - 8 - em
        for b in range(256):
            if ((b >> 3) & 0xF) > em:
                continue
            v = e4m3_val(b)
            if v is None:
                continue
            q = round(v * (2.0 ** sh))
            assert -127 <= q <= 127
            max_abs = max(max_abs, abs(q))
    assert max_abs == 120

    p4_src = (METAL41 / "shaders" / "p4_dense_mxfp8_nax.metal").read_text(encoding="utf-8")
    assert "kernel void k_p4_otf_e4m3_i8_1dg64_hwrint_bk64(" in p4_src
    assert "uint(148 - min(emax_rel, 147)) << 23" in p4_src
    assert "fma(float(tY_i32[e]), Asc[r] * Wsc[c], cf[i])" in p4_src
    assert "(void)sw_avg;" not in p4_src


def test_track_b_opt_ins_off_by_default_and_k2_mode_b() -> None:
    fwd_h = (METAL41 / "runtime" / "v41_integrated_forward.h").read_text(encoding="utf-8")
    for field in (
        "enable_p3_int8_nax = false;",
        "opt_in_p4_otf_e4m3_i8_g64 = false;",
        "opt_in_p3_int8_g128_bf16 = false;",
        "opt_in_p5_int4b_keys = false;",
        "opt_in_pa6_atomic_partial = false;",
    ):
        assert field in fwd_h, f"Missing default-OFF field: {field}"

    p8_h = (METAL41 / "mhc" / "mhc_gate_multiseq_dispatch.h").read_text(encoding="utf-8")
    p8_m = (METAL41 / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")
    assert "kMhcFlagK2Int8G64Bf16 = (1u << 4);" in p8_h
    assert "encode_mhc_k2_prefill_g64bf16_mtl4" in p8_h
    assert "kernel void p8_mhc_k2_prefill_g64bf16(" in p8_m


def test_abi_and_h1_probe_completeness() -> None:
    hdr = (METAL41 / "moe" / "moe_c4_b2_pack.h").read_text(encoding="utf-8")
    assert "sizeof(P3Int8StageAArgs) == 64" in hdr
    assert "sizeof(P3Int8NaxArgs) == 192" in hdr
    assert "sizeof(Up3TrackBOptInFlags) == 16" in hdr

    h1_m = (METAL41 / "probes" / "p3_int8_nax_bench_v2.metal").read_text(encoding="utf-8")
    h1_mm = (METAL41 / "probes" / "p3_int8_nax_bench_v2.mm").read_text(encoding="utf-8")
    for fn in (
        "k_h1_v0_i8_i8_bk64_nsg8",
        "k_h1_v2_base_tgbf16_b2",
        "k_h1_v5_g32_ue8m0_nsg4",
        "k_h1_v6a_g64_bf16_bk64_nsg8",
        "k_h1_v6b_g64_bf16_bk32_tga_nsg8",
        "k_h1_v6c_g64_bf16_mreuse2_bm128_nsg8",
        "k_h1_v6d_g64_fp16_bk64_nsg8",
        "k_h1_v7_g128_bf16_bk64_nsg8",
        "k_h1_v9_stage_a_g64_bf16",
        "k_h1_v9_stage_a_g64_fp16",
        "k_h1_v9_stage_a_g32_ue8m0",
        "k_p4_bf16_unrolled_bk64",
        "k_p4_otf_e4m3_i8_1dg64_lut_bk64",
        "k_p4_otf_e4m3_i8_1dg64_hwrint_bk64",
    ):
        assert f"kernel void {fn}(" in h1_m
        assert f'"{fn}"' in h1_mm
    assert "num_experts < 24u" in h1_mm and "reps < 11u" in h1_mm


def test_gate2_dual_grid_m192_m4096_and_thresholds_unchanged() -> None:
    thresholds = json.loads((REPO_ROOT / "ci" / "kld_thresholds.json").read_text(encoding="utf-8"))
    assert thresholds["forward_kl_max_nats"] == {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}
    assert thresholds["reverse_kl_max_nats"] == {"p50": 0.001, "p90": 0.005, "p99": 0.02, "p99_9": 0.05}
    assert thresholds["argmax_match_min_pct"] == 98.5

    spec = importlib.util.spec_from_file_location(
        "run_gate2_mac_studio_bench",
        REPO_ROOT / "ci" / "run_gate2_mac_studio_bench.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    good = {
        "tokens_evaluated": 2048,
        "forward_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p99_9": 0.0},
        "reverse_kl_nats": {"p50": 0.0, "p90": 0.0, "p99": 0.0, "p99_9": 0.0},
        "argmax_match_pct": 100.0,
    }
    res = mod.build_dual_grid_kld_report(
        good, good, thresholds, bf16_golden_kld_m192=good, bf16_golden_kld_m4096=good
    )
    assert res["dual_grid_ok"] is True
    assert res["m192"]["grid_m"] == 192
    assert res["m4096"]["grid_m"] == 4096
    assert res["optional_bf16_golden"]["user_ratified_for_track_a"] is False

    bad = dict(good)
    bad["argmax_match_pct"] = 97.0
    res_bad = mod.build_dual_grid_kld_report(good, bad, thresholds)
    assert res_bad["m192"]["ok"] is True
    assert res_bad["m4096"]["ok"] is False
    assert res_bad["dual_grid_ok"] is False
