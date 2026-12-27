# SPDX-License-Identifier: MIT
"""Linux-safe pure-CPU verification for Campaign UP-6 Pillar UP6-P3.

Verifies:
  1. apply_b2_delta(acc, d_raw, sc_true, sc_base) achieves 0.000e+00 relative error
     across sc_base in {119..122} x sc_true in {0..254} (incl. 56.00x regression guard
     at sc_true=116, base_r=122).
  2. Exact base_nt / base_r byte layouts:
       - W13 2 b/nt = 6,912 B (6.750 KiB/L; 27.000 KiB across L36..L39.W13)
       - W2  1 b/nt = 3,840 B (3.750 KiB/L for E=384, kC4W2_64Nt=80)
       - W13 2 b/row = 442,368 B (432.0 KiB/L)
       - W2  2 b/row = 491,520 B (480.0 KiB/L)
  3. PR-ABI-UP6 LayerWeightPtrs::moe_scale_mode_w2 (offset 453) and 256 B
     P3MoeDispatchArgs / P3B1DispatchArgs + C++20 pack/unpack round-trip of
     base_nt & base_r at b2_base in {119, 120} (0 bit diffs, lower escape count!).
  4. Static hygiene:
       - ZERO hardcoded kP3B2ScaleBase or 119u in p3_moe_c4_b2_nax.metal
       - ZERO B2-mode c4_exp_base = kC4ExpBaseDefault (113u) in exec.mm / moe_dispatch.mm
       - 14S2 sparse dir in v41_p3_bench_zipfian_ex + read-only vs dirty SLC thrash
       - Padded BK=64 warp-coalesced remap strictly gated to PAD_BK in {66, 68, 72}
"""

from __future__ import annotations

import importlib.util
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def _pow2_f32(exp_biased: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", exp_biased << 23))[0])


def _scale_fp4_dot_safe_false(d_raw: float, sc_u8: int) -> float:
    s = sc_u8 + 141
    e1 = s >> 1
    e2 = s - e1
    return _f32(_f32(d_raw * _pow2_f32(e1)) * _pow2_f32(e2))


def _apply_b2_delta(acc: float, d_raw: float, sc_true: int, sc_base: int) -> float:
    true_term = _scale_fp4_dot_safe_false(d_raw, sc_true)
    def_term = _scale_fp4_dot_safe_false(d_raw, sc_base)
    return _f32(_f32(acc - def_term) + true_term)


def test_apply_b2_delta_exact_all_bases_and_scales() -> None:
    """0.000e+00 relative error across sc_base in {119..122} x sc_true in {0..254}."""
    d_values = [1.5, -0.75, 0.03125, -0.00107, 2.0**-16]
    max_rel_err = 0.0

    for sc_base in (119, 120, 121, 122):
        for sc_true in range(255):
            for d_raw in d_values:
                # Skip only pairs whose true IEEE-754 product overflows FP32 (>= 2^127.99)
                if abs(d_raw) * (2.0 ** (sc_true - 113)) >= 2.0**127:
                    continue
                d_f32 = _f32(d_raw)
                acc_default = _scale_fp4_dot_safe_false(d_f32, sc_base)
                got = _apply_b2_delta(acc_default, d_f32, sc_true, sc_base)
                ref = _scale_fp4_dot_safe_false(d_f32, sc_true)
                if ref == 0.0:
                    assert got == 0.0, f"expected 0 at base={sc_base} true={sc_true} d={d_f32}, got={got}"
                else:
                    rel = abs(got - ref) / abs(ref)
                    if rel > max_rel_err:
                        max_rel_err = rel
                    assert rel == 0.0, (
                        f"nonzero rel error {rel} at base={sc_base} true={sc_true} d={d_f32}: "
                        f"got={got} ref={ref}"
                    )
    assert max_rel_err == 0.0

    # Regression guard for RT2-D2 real-1214 min_scale=116 at base_r=122 (buggy 119u gives 56.00x error!)
    d_g = _f32(1.0)
    acc_122 = _scale_fp4_dot_safe_false(d_g, 122)
    ref_116 = _scale_fp4_dot_safe_false(d_g, 116)
    buggy = _apply_b2_delta(acc_122, d_g, 116, 119)
    buggy_rel = abs(buggy - ref_116) / abs(ref_116)
    assert math.isclose(buggy_rel, 56.0, rel_tol=0.0, abs_tol=1e-6), f"unexpected buggy_rel={buggy_rel}"
    fixed = _apply_b2_delta(acc_122, d_g, 116, 122)
    assert fixed == ref_116


def test_base_nt_and_base_r_exact_layouts() -> None:
    """Verify exact per-layer byte footprints for E=384 target geometry."""
    n_experts = 384
    w13_nt = 72
    w2_nt = 80
    inter = 2304
    dim = 5120

    assert (n_experts * w13_nt * 2) // 8 == 6912  # 6.750 KiB/L
    assert 4 * 6912 == 27648  # 27.000 KiB across L36..L39.W13
    assert (n_experts * w2_nt * 1) // 8 == 3840  # 3.750 KiB/L
    assert (n_experts * 2 * inter * 2) // 8 == 442368  # 432.0 KiB/L
    assert (n_experts * dim * 2) // 8 == 491520  # 480.0 KiB/L


def test_static_hygiene_no_hardcoded_119u_or_b2_113u() -> None:
    """Verify 0 hardcoded kP3B2ScaleBase/119u in MSL, 0 B2 113u host init, 14S2 & PAD_BK hygiene."""
    metal_src = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    metal_code = re.sub(r"//.*", "", metal_src)
    assert "kP3B2ScaleBase" not in metal_code, "hardcoded kP3B2ScaleBase remains in p3_moe_c4_b2_nax.metal"
    assert re.search(r"\b119u?\b", metal_code) is None, "hardcoded 119/119u remains in p3_moe_c4_b2_nax.metal"

    # Parameterized apply_b2_delta takes 4 args (acc, d_raw, sc_true, sc_base)
    assert "apply_b2_delta(float acc, float d_raw, uchar sc_true, uint sc_base)" in metal_src
    # All 11 calls pass 4 arguments
    calls = re.findall(r"apply_b2_delta\(([^;]+)\)", metal_src)
    # Exclude the definition line (contains 'float acc')
    call_sites = [c for c in calls if "float acc" not in c]
    assert len(call_sites) == 11, f"expected 11 apply_b2_delta call sites, found {len(call_sites)}"
    for c in call_sites:
        assert c.count(",") >= 3, f"apply_b2_delta call missing sc_base arg: {c}"

    # Unpadded BK=64 remap is forbidden; remap strictly gated to BK == 64 && PAD_BK > 64
    assert "const bool use_remap = (BK == 64 && PAD_BK > 64);" in metal_src
    assert ".template slice<BK, BN>(0, 0)" in metal_src
    for pad in (66, 68, 72):
        assert f"P3_DEF_W13_NAX_PAD(64, 4, {pad}," in metal_src
        assert f"P3_DEF_W2_NAX_PAD(64, 4, {pad}," in metal_src

    # Clean read-only vs dirty 96 MiB SLC thrash kernels exist
    assert "kernel void p3_bench_slc_thrash_ro(" in metal_src
    assert "kernel void p3_bench_slc_thrash_dirty(" in metal_src

    # Host exec.mm B2 branch MUST NOT assign kC4ExpBaseDefault (113u)
    exec_src = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    b2_idx = exec_src.index("lwp.moe_scale_mode = kMoeScaleB2Inline2BitSparseDir;")
    b2_block = exec_src[b2_idx - 220 : b2_idx + 900]
    assert "kC4ExpBaseDefault" not in b2_block, "exec.mm B2 branch still writes kC4ExpBaseDefault (113u)!"
    assert "kP3B2ScaleBase" in b2_block
    assert "kL39W2B2Base" in b2_block
    assert "v41_resolve_layer_moe_scale_mode_w13" in exec_src
    assert "v41_resolve_layer_moe_scale_mode_w2" in exec_src

    # moe_dispatch.mm split resolve_mode_{w13,w2}, 14S2 bench, and no B2 113u
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "resolve_mode_w13(" in moe_mm and "resolve_mode_w2(" in moe_mm
    assert re.search(r"\bresolve_mode\(", moe_mm) is None, "old single resolve_mode() still present!"
    assert "convert_b2_csr_to_sparse_dir" in moe_mm
    assert "v41_p3_bench_zipfian_ex(" in moe_mm
    assert "lw.c4_exp_base      = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;" in moe_mm
    assert "lw.c4_exp_base_w2   = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;" in moe_mm


def test_cpp20_base_r_base_nt_pack_unpack_and_resolve_modes() -> None:
    """Compile and run standalone C++20 test for pack/unpack round-trip + PR-ABI-UP6 resolvers."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.fail("No C++20 compiler available on PATH")
    assert cxx is not None

    cpp_src = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "include/v41_metal41_abi.h"
#include "moe/moe_c4_b2_pack.h"

static_assert(kP3B2W13BaseNtBytes == 6912u, "6.750 KiB/L");
static_assert(kP3B2W2BaseNtBytes == 3840u, "3.750 KiB/L");
static_assert(sizeof(P3MoeDispatchArgs) == 256u, "P3MoeDispatchArgs 256 B");
static_assert(sizeof(P3B1DispatchArgs) == 256u, "P3B1DispatchArgs 256 B");
static_assert(offsetof(LayerWeightPtrs, moe_scale_mode_w2) == 453u, "moe_scale_mode_w2 @ 453");

int main() {
    // 1. Test PR-ABI-UP6 resolve_mode_w13 / resolve_mode_w2 helpers
    LayerWeightPtrs l{};
    l.moe_scale_mode = v41_pack_moe_scale_mode(kMoeScaleB2Inline2BitSparseDir, kMoeScaleB2RegBmM2O1);
    l.moe_scale_mode_w2 = 0u;
    assert(v41_resolve_layer_moe_scale_mode_w13(l) == kMoeScaleB2Inline2BitSparseDir);
    assert(v41_resolve_layer_moe_scale_mode_w2(l) == kMoeScaleB2RegBmM2O1);

    // Explicit C4 on W2 paired with B2 base_r on W13 (impossible under legacy nibble-split!)
    l.moe_scale_mode = kMoeScaleB2BaseRow2Bit;
    l.moe_scale_mode_w2 = uint8_t(1u + kMoeScaleC4Inline4Bit);
    assert(v41_resolve_layer_moe_scale_mode_w13(l) == kMoeScaleB2BaseRow2Bit);
    assert(v41_resolve_layer_moe_scale_mode_w2(l) == kMoeScaleC4Inline4Bit);

    // Base tables via _reserved[1]/[2]
    l._reserved[1] = 0x1111222233334444ULL;
    l._reserved[2] = 0x5555666677778888ULL;
    assert(v41_layer_w13_base_tbl(l) == 0x1111222233334444ULL);
    assert(v41_layer_w2_base_tbl(l) == 0x5555666677778888ULL);

    // 2. Directly verify p3_b2_load_base_{row,nt_w13,nt_w2} bit decoding
    {
        uint8_t row_tbl[2] = {uint8_t(0b11'10'01'00u), uint8_t(0b00'11'01'10u)};
        assert(p3_b2_load_base_row(row_tbl, 0u, 119u) == 119u);
        assert(p3_b2_load_base_row(row_tbl, 1u, 119u) == 120u);
        assert(p3_b2_load_base_row(row_tbl, 2u, 119u) == 121u);
        assert(p3_b2_load_base_row(row_tbl, 3u, 119u) == 122u);
        assert(p3_b2_load_base_row(row_tbl, 4u, 119u) == 121u);
        assert(p3_b2_load_base_row(row_tbl, 5u, 119u) == 120u);
        assert(p3_b2_load_base_row(row_tbl, 6u, 119u) == 122u);
        assert(p3_b2_load_base_row(row_tbl, 7u, 119u) == 119u);

        std::vector<uint8_t> w13_nt_tbl(kP3B2W13BaseNtBytes, 0u);
        // e=1, nt=5 -> nt_id=1*72+5=77; byte 77>>2=19, shift=(77&3)*2 + is_w3 = 2 + is_w3
        const uint32_t nt_id_13 = 1u * kC4W13Nt + 5u;
        w13_nt_tbl[nt_id_13 >> 2u] = uint8_t(0b10u << ((nt_id_13 & 3u) * 2u));  // bit0=W1=0, bit1=W3=1
        assert(p3_b2_load_base_nt_w13(w13_nt_tbl.data(), nt_id_13, 0u, 119u) == 119u);
        assert(p3_b2_load_base_nt_w13(w13_nt_tbl.data(), nt_id_13, 1u, 119u) == 120u);
        w13_nt_tbl[nt_id_13 >> 2u] = uint8_t(0b01u << ((nt_id_13 & 3u) * 2u));  // bit0=W1=1, bit1=W3=0
        assert(p3_b2_load_base_nt_w13(w13_nt_tbl.data(), nt_id_13, 0u, 119u) == 120u);
        assert(p3_b2_load_base_nt_w13(w13_nt_tbl.data(), nt_id_13, 1u, 119u) == 119u);

        std::vector<uint8_t> w2_nt_tbl(kP3B2W2BaseNtBytes, 0u);
        // e=2, nt=9 -> nt_id=2*80+9=169; byte 169>>3=21, bit (169&7)=1
        const uint32_t nt_id_2 = 2u * kC4W2_64Nt + 9u;
        w2_nt_tbl[nt_id_2 >> 3u] = uint8_t(1u << (nt_id_2 & 7u));
        assert(p3_b2_load_base_nt_w2(w2_nt_tbl.data(), nt_id_2, 119u) == 120u);
        assert(p3_b2_load_base_nt_w2(w2_nt_tbl.data(), nt_id_2 - 1u, 119u) == 119u);
    }

    // 3. Round-trip pack/unpack for E=2 across fixed (119 & 120), base_nt, and base_r!
    const uint32_t E = 2u;
    const size_t w13_w_sz = size_t(E) * kMoeInter * (kDim / 2u);
    const size_t w13_s_sz = size_t(E) * kMoeInter * (kDim / 32u);
    const size_t w2_w_sz  = size_t(E) * kDim * (kMoeInter / 2u);
    const size_t w2_s_sz  = size_t(E) * kDim * (kMoeInter / 32u);

    std::vector<uint8_t> w1(w13_w_sz), w3(w13_w_sz), w2(w2_w_sz);
    std::vector<uint8_t> s1(w13_s_sz), s3(w13_s_sz), s2(w2_s_sz);
    uint32_t st = 0x12345678u;
    auto xs = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (auto& b : w1) b = uint8_t(xs());
    for (auto& b : w3) b = uint8_t(xs());
    for (auto& b : w2) b = uint8_t(xs());

    // Construct realistic shifted rows (W1 centered at 119..122, W3 shifted +1 to 120..123, plus 116 & 126 escapes!)
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t r = 0; r < kMoeInter; ++r) {
            const uint8_t b1 = uint8_t(119u + (r % 4u));
            const uint8_t b3 = uint8_t(120u + (r % 4u));
            for (uint32_t kg = 0; kg < kDim / 32u; ++kg) {
                s1[(size_t(e) * kMoeInter + r) * (kDim / 32u) + kg] = uint8_t(b1 + (xs() & 3u));
                s3[(size_t(e) * kMoeInter + r) * (kDim / 32u) + kg] = uint8_t(b3 + (xs() & 3u));
            }
        }
        s1[size_t(e) * kMoeInter * (kDim / 32u) + 7u] = 116u;
        s3[size_t(e) * kMoeInter * (kDim / 32u) + 19u] = 126u;
        for (uint32_t r = 0; r < kDim; ++r) {
            const uint8_t b2 = uint8_t(119u + ((r / 64u) & 3u));
            for (uint32_t kg = 0; kg < kMoeInter / 32u; ++kg) {
                s2[(size_t(e) * kDim + r) * (kMoeInter / 32u) + kg] = uint8_t(b2 + (xs() & 3u));
            }
        }
        s2[size_t(e) * kDim * (kMoeInter / 32u) + 5u] = 116u;
    }

    // W13 fixed 119 vs base_nt vs base_r
    std::vector<uint32_t> t13(omlx::v41::moe::w13_b2_packed_bytes(E) / 4u);
    std::vector<uint8_t> csr13, bt13;
    std::vector<uint8_t> ow1(w13_w_sz), ow3(w13_w_sz), os1(w13_s_sz), os3(w13_s_sz);

    const uint64_t esc13_fix = omlx::v41::moe::pack_w13_b2(E, w1.data(), s1.data(), w3.data(), s3.data(), t13.data(), csr13, 1u, 119u);
    omlx::v41::moe::unpack_w13_b2(E, t13.data(), csr13.data(), ow1.data(), os1.data(), ow3.data(), os3.data(), 119u);
    assert(ow1 == w1 && ow3 == w3 && os1 == s1 && os3 == s3);

    const uint64_t esc13_row = omlx::v41::moe::pack_w13_b2_with_base_tbl(
        E, w1.data(), s1.data(), w3.data(), s3.data(), kMoeScaleB2BaseRow2Bit, t13.data(), csr13, bt13, 1u, 119u);
    assert(bt13.size() == omlx::v41::moe::w13_b2_base_row_bytes(E));
    omlx::v41::moe::unpack_w13_b2_with_base_tbl(
        E, t13.data(), csr13.data(), kMoeScaleB2BaseRow2Bit, bt13.data(), ow1.data(), os1.data(), ow3.data(), os3.data(), 119u);
    assert(ow1 == w1 && ow3 == w3 && os1 == s1 && os3 == s3);
    assert(esc13_row < esc13_fix);

    const uint64_t esc13_nt = omlx::v41::moe::pack_w13_b2_with_base_tbl(
        E, w1.data(), s1.data(), w3.data(), s3.data(), kMoeScaleB2BaseNt, t13.data(), csr13, bt13, 1u, 119u);
    assert(bt13.size() == omlx::v41::moe::w13_b2_base_nt_bytes(E));
    omlx::v41::moe::unpack_w13_b2_with_base_tbl(
        E, t13.data(), csr13.data(), kMoeScaleB2BaseNt, bt13.data(), ow1.data(), os1.data(), ow3.data(), os3.data(), 119u);
    assert(ow1 == w1 && ow3 == w3 && os1 == s1 && os3 == s3);
    assert(esc13_nt < esc13_fix);

    // W2 fixed 120 (L39.W2!), base_nt, and base_r
    std::vector<uint32_t> t2(omlx::v41::moe::w2_b2_packed_bytes(E) / 4u);
    std::vector<uint8_t> csr2, bt2;
    std::vector<uint8_t> ow2(w2_w_sz), os2(w2_s_sz);

    const uint64_t esc2_120 = omlx::v41::moe::pack_w2_b2(E, w2.data(), s2.data(), t2.data(), csr2, 1u, 120u);
    omlx::v41::moe::unpack_w2_b2(E, t2.data(), csr2.data(), ow2.data(), os2.data(), 120u);
    assert(ow2 == w2 && os2 == s2);

    const uint64_t esc2_nt = omlx::v41::moe::pack_w2_b2_with_base_tbl(
        E, w2.data(), s2.data(), kMoeScaleB2BaseNt, t2.data(), csr2, bt2, 1u, 119u);
    assert(bt2.size() == omlx::v41::moe::w2_b2_base_nt_bytes(E));
    omlx::v41::moe::unpack_w2_b2_with_base_tbl(
        E, t2.data(), csr2.data(), kMoeScaleB2BaseNt, bt2.data(), ow2.data(), os2.data(), 119u);
    assert(ow2 == w2 && os2 == s2);

    const uint64_t esc2_row = omlx::v41::moe::pack_w2_b2_with_base_tbl(
        E, w2.data(), s2.data(), kMoeScaleB2BaseRow2Bit, t2.data(), csr2, bt2, 1u, 119u);
    assert(bt2.size() == omlx::v41::moe::w2_b2_base_row_bytes(E));
    omlx::v41::moe::unpack_w2_b2_with_base_tbl(
        E, t2.data(), csr2.data(), kMoeScaleB2BaseRow2Bit, bt2.data(), ow2.data(), os2.data(), 119u);
    assert(ow2 == w2 && os2 == s2);
    assert(esc2_row < esc2_nt && esc2_nt < esc2_120);

    // 4. Directly verify analyze_moe_scales at b2_base=119u and b2_base=120u
    const auto st2_119 = omlx::v41::moe::analyze_moe_scales(s2.data(), s2.size(), kC4ExpBaseDefault, false, 119u);
    const auto st2_120 = omlx::v41::moe::analyze_moe_scales(s2.data(), s2.size(), kC4ExpBaseDefault, false, 120u);
    assert(st2_119.total_scales == s2.size());
    assert(st2_120.total_scales == s2.size());
    assert(st2_119.min_sc == 116u);
    assert(st2_119.b2_escape_count >= E);
    assert(st2_120.b2_escape_count == esc2_120);
    assert(st2_119.b2_escape_count != st2_120.b2_escape_count);

    std::printf("PASS_UP6_P3_ROUNDTRIP esc13=%llu/%llu/%llu esc2=%llu/%llu/%llu\n",
                (unsigned long long)esc13_fix, (unsigned long long)esc13_nt, (unsigned long long)esc13_row,
                (unsigned long long)esc2_120, (unsigned long long)esc2_nt, (unsigned long long)esc2_row);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up6_p3_rt_") as td:
        src_path = Path(td) / "verify_up6_p3.cpp"
        bin_path = Path(td) / "verify_up6_p3"
        src_path.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{NATIVE_ROOT}",
                str(src_path),
                str(NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp"),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(bin_path)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 verifier failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_UP6_P3_ROUNDTRIP" in r.stdout


def test_moe_dispatch_b1_and_fp32_verify_wiring() -> None:
    """Verify PR-ABI-UP6 split mode / base_tbl wiring across B=1 and FP32 verify dispatchers."""
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    moe_h = (NATIVE_ROOT / "moe" / "moe_dispatch.h").read_text(encoding="utf-8")

    # Every flagged host dispatch method must be declared and implemented with live wiring
    methods = [
        ("encode_b1", ("resolve_mode_w13(", "resolve_mode_w2(")),
        ("prepare_b1_args", ("pack_layer_c4_base(", "args.w13_base_tbl_ptr", "args.w2_base_tbl_ptr")),
        ("encode_b1_routed_fused_add", ("resolve_mode_w13(", "resolve_mode_w2(", "pso_b1_w13_[mode_w13]", "pso_b1_w2_12sg_[mode_w2]")),
        ("encode_b1_w13_only", ("resolve_mode_w13(", "pso_b1_w13_[mode_w13]")),
        ("encode_b1_w2_160tg_6sg_fused_add", ("resolve_mode_w2(", "pso_b1_w2_160_[mode_w2]")),
        ("encode_w13_fp32_verify", ("resolve_mode_w13(",)),
    ]
    for name, required_calls in methods:
        assert f"{name}(" in moe_h, f"{name} missing declaration in moe_dispatch.h"
        m = re.search(rf"MoeDispatcher::{re.escape(name)}\s*\(", moe_mm)
        assert m is not None, f"MoeDispatcher::{name} missing definition in moe_dispatch.mm"
        body = moe_mm[m.start() : m.start() + 3200]
        for req in required_calls:
            assert req in body, f"{name} missing expected call/symbol {req}"

    # Verify B=1 args preparation writes split scale_mode_{w13,w2} and base_tbl pointers
    m_prep = re.search(r"MoeDispatcher::prepare_b1_args\s*\(", moe_mm)
    assert m_prep is not None
    prep_body = moe_mm[m_prep.start() : m_prep.start() + 2600]
    assert "args.scale_mode_w13" in prep_body
    assert "args.scale_mode_w2" in prep_body
    assert "args.w13_base_tbl_ptr" in prep_body
    assert "args.w2_base_tbl_ptr" in prep_body


def test_p3_metal_kernel_family_contract() -> None:
    """Verify exact template wiring & PSO registration for all 31 flagged p3_* Metal kernels."""
    metal_src = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")

    expected_kernels: list[tuple[str, str]] = [
        # 15 p3_b1_* kernels
        ("p3_b1_w13_c4", "exec_b1_w13<0, true, 0>"),
        ("p3_b1_w13_c4_ext", "exec_b1_w13<0, false, 0>"),
        ("p3_b1_w13_b2", "exec_b1_w13<1, true, 0>"),
        ("p3_b1_w13_b2_basent", "exec_b1_w13<1, true, 1>"),
        ("p3_b1_w13_b2_baser", "exec_b1_w13<1, true, 2>"),
        ("p3_b1_w2_c4_12sg", "exec_b1_w2_12sg<0, true, 0>"),
        ("p3_b1_w2_c4_12sg_ext", "exec_b1_w2_12sg<0, false, 0>"),
        ("p3_b1_w2_b2_12sg", "exec_b1_w2_12sg<1, true, 0>"),
        ("p3_b1_w2_b2_12sg_basent", "exec_b1_w2_12sg<1, true, 1>"),
        ("p3_b1_w2_b2_12sg_baser", "exec_b1_w2_12sg<1, true, 2>"),
        ("p3_b1_w2_c4_6sg_160tg", "exec_b1_w2_6sg_160tg<0, true, 0>"),
        ("p3_b1_w2_c4_6sg_160tg_ext", "exec_b1_w2_6sg_160tg<0, false, 0>"),
        ("p3_b1_w2_b2_6sg_160tg", "exec_b1_w2_6sg_160tg<1, true, 0>"),
        ("p3_b1_w2_b2_6sg_160tg_basent", "exec_b1_w2_6sg_160tg<1, true, 1>"),
        ("p3_b1_w2_b2_6sg_160tg_baser", "exec_b1_w2_6sg_160tg<1, true, 2>"),
        # 8 p3_w13_mr4_* kernels
        ("p3_w13_mr4_b2", "exec_w13_mr4<1, true, false, 0>"),
        ("p3_w13_mr4_b2_basent", "exec_w13_mr4<1, true, false, 1>"),
        ("p3_w13_mr4_b2_baser", "exec_w13_mr4<1, true, false, 2>"),
        ("p3_w13_mr4_c4_fp32", "exec_w13_mr4<0, true, true, 0>"),
        ("p3_w13_mr4_c4_ext_fp32", "exec_w13_mr4<0, false, true, 0>"),
        ("p3_w13_mr4_b2_fp32", "exec_w13_mr4<1, true, true, 0>"),
        ("p3_w13_mr4_b2_basent_fp32", "exec_w13_mr4<1, true, true, 1>"),
        ("p3_w13_mr4_b2_baser_fp32", "exec_w13_mr4<1, true, true, 2>"),
        # 8 p3_w2_mr4_* kernels
        ("p3_w2_mr4_b2", "exec_w2_mr4_dualhalf<1, true, false, 0>"),
        ("p3_w2_mr4_b2_basent", "exec_w2_mr4_dualhalf<1, true, false, 1>"),
        ("p3_w2_mr4_b2_baser", "exec_w2_mr4_dualhalf<1, true, false, 2>"),
        ("p3_w2_mr4_c4_fp32", "exec_w2_mr4_dualhalf<0, true, true, 0>"),
        ("p3_w2_mr4_c4_ext_fp32", "exec_w2_mr4_dualhalf<0, false, true, 0>"),
        ("p3_w2_mr4_b2_fp32", "exec_w2_mr4_dualhalf<1, true, true, 0>"),
        ("p3_w2_mr4_b2_basent_fp32", "exec_w2_mr4_dualhalf<1, true, true, 1>"),
        ("p3_w2_mr4_b2_baser_fp32", "exec_w2_mr4_dualhalf<1, true, true, 2>"),
    ]
    assert len(expected_kernels) == 31

    for kname, expected_call in expected_kernels:
        m = re.search(
            rf"kernel\s+void\s+{re.escape(kname)}\s*\((?:[^()]|\([^()]*\))*\)\s*\{{([^}}]*)\}}",
            metal_src,
            re.S,
        )
        assert m is not None, f"missing Metal kernel definition: {kname}"
        body = m.group(1)
        assert expected_call in body, f"{kname} expected {expected_call} in body, got: {body.strip()}"
        assert f'"{kname}"' in moe_mm, f"{kname} missing PSO registration in moe_dispatch.mm"


def test_audit_real_code_r22_up6_p3_hygiene(tmp_path: Path) -> None:
    """Exercise formal/audit_real_code.py check_r22_up6_p3_moe_b2_hygiene (clean + mutated branches)."""
    audit_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location("audit_real_code_r22_test", audit_path)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit_mod
    try:
        spec.loader.exec_module(audit_mod)
    finally:
        sys.modules.pop(spec.name, None)

    # 1. Live repo must pass R22 with zero findings
    assert audit_mod.check_r22_up6_p3_moe_b2_hygiene(REPO_ROOT) == []

    # 2. Empty tree triggers missing-file findings for all 5 audited UP6-P3 files
    empty_findings = audit_mod.check_r22_up6_p3_moe_b2_hygiene(tmp_path)
    assert len(empty_findings) == 5
    assert all(f.rule == "R22_UP6_P3_MOE_B2_HYGIENE" for f in empty_findings)

    # 3. Mutated tree exercises every (a)/(b)/(c)/(d) failure branch
    mut = tmp_path / "mut"
    rel_files = [
        "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
        "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
        "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.h",
    ]
    for rel in rel_files:
        dst = mut / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)

    assert audit_mod.check_r22_up6_p3_moe_b2_hygiene(mut) == []

    def _mutate(rel: str, fn) -> list[str]:
        p = mut / rel
        orig = p.read_text(encoding="utf-8")
        try:
            p.write_text(fn(orig), encoding="utf-8")
            return [f.message for f in audit_mod.check_r22_up6_p3_moe_b2_hygiene(mut)]
        finally:
            p.write_text(orig, encoding="utf-8")

    # (a) hardcoded kP3B2ScaleBase / 119u in metal
    assert any("kP3B2ScaleBase" in m for m in _mutate(rel_files[0], lambda s: s + "\nuint bad() { return kP3B2ScaleBase; }\n"))
    assert any("119/119u" in m for m in _mutate(rel_files[0], lambda s: s + "\nuint bad2() { return 119u; }\n"))
    # (d) weakened use_remap gate
    assert any("use_remap" in m for m in _mutate(rel_files[0], lambda s: s.replace("const bool use_remap = (BK == 64 && PAD_BK > 64);", "const bool use_remap = (BK == 64);", 1)))
    # (b) exec.mm missing B2 branch, assigning 113u, and missing kL39W2B2Base
    assert any("Missing B2 pack branch" in m for m in _mutate(rel_files[1], lambda s: s.replace("lwp.moe_scale_mode = kMoeScaleB2Inline2BitSparseDir;", "lwp.moe_scale_mode = 0u;", 1)))
    assert any("kC4ExpBaseDefault" in m for m in _mutate(rel_files[1], lambda s: s.replace("lwp.c4_exp_base = b2_base_w13;", "lwp.c4_exp_base = kC4ExpBaseDefault;", 1)))
    assert any("kL39W2B2Base" in m for m in _mutate(rel_files[1], lambda s: s.replace("kL39W2B2Base", "kOtherBase")))
    # (b) moe_dispatch.mm bench & non-C4 113u assignment
    assert any("zipfian bench" in m for m in _mutate(rel_files[2], lambda s: s.replace("lw.c4_exp_base      = is_b2 ? kP3B2ScaleBase : kC4ExpBaseDefault;", "lw.c4_exp_base      = kC4ExpBaseDefault;", 1)))
    assert any("Non-C4 c4_exp_base" in m for m in _mutate(rel_files[2], lambda s: s + "\nvoid bad_init() { lw.c4_exp_base = 113u; }\n"))
    # (c) ABI offset & pack header static_asserts
    assert any("moe_scale_mode_w2" in m for m in _mutate(rel_files[3], lambda s: s.replace("== 453,", "== 454,", 1)))
    assert any("kP3B2W2BaseNtBytes" in m for m in _mutate(rel_files[4], lambda s: s.replace("== 3840u,", "== 3456u,", 1)))
