# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for UP2-P3: MoE NAX BK=64, D3_bf2/bf4, BM64_tail64 NSG=8,
2x(BN=64)@BK=64, BM=8, BM=32 BK=32, Track A bfloat x int8_t -> float, scan_scatter_32tg,
parameterized B2 scale_base (L36..L39.W2=120), counts_32 48 KiB zeroing, and Combine+mHC fusion.

Linux-portable, ZERO GPU/ANE/MLX execution, ZERO pytest.mark.skip!
"""

from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _bf16_bits_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def _f32_to_bf16_bits(x: float) -> int:
    if math.isinf(x) or abs(x) > 3.4028234663852886e38:
        return 0xFF80 if x < 0 else 0x7F80
    u32 = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    exp = (u32 >> 23) & 0xFF
    if exp == 0xFF:
        return (u32 >> 16) & 0xFFFF
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16) & 0xFFFF


def _e2m1_value(nib: int) -> float:
    table = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    v = table[nib & 7]
    return -v if (nib & 8) else v


def _decode_fp4_direct_bf16_u16(nib: int, sc_u8: int) -> int:
    sc_m1 = ((sc_u8 - 1) << 7) & 0xFFFF
    sgn = ((nib & 8) << 12) & 0xFFFF
    mag = nib & 7
    if mag == 0:
        body = 0
    elif mag == 1:
        body = sc_m1
    else:
        body = (sc_m1 + (mag << 6)) & 0xFFFF
    return sgn | body


def _decode_fp4_nib_to_i8(nib: int, d_shift: int) -> int:
    table = (0, 1, 2, 3, 4, 6, 8, 12)
    mag = table[nib & 7] << d_shift
    return -mag if (nib & 8) else mag


def test_direct_bf16_exhaustive_sc_2_to_252_zero_diffs() -> None:
    """All 251 * 16 = 4,016 (sc_u8 in [2..252], nib in [0..15]) decode with 0 bit diffs."""
    diffs = 0
    for sc in range(2, 253):
        scale = math.ldexp(1.0, sc - 127)
        for nib in range(16):
            got = _decode_fp4_direct_bf16_u16(nib, sc)
            expected_f = _e2m1_value(nib) * scale
            exp_u16 = _f32_to_bf16_bits(expected_f)
            if got != exp_u16:
                diffs += 1
    assert diffs == 0, f"decode_fp4_pair_direct_bf16 had {diffs} diffs in [2..252]!"

    # Outside [2..252], direct_bf16 MUST NOT match (why c4_base in [2..237], b2_base in [2..249]).
    bad_outside = 0
    for sc in (0, 1, 253, 254):
        scale = math.ldexp(1.0, sc - 127)
        for nib in range(16):
            if _decode_fp4_direct_bf16_u16(nib, sc) != _f32_to_bf16_bits(_e2m1_value(nib) * scale):
                bad_outside += 1
    assert bad_outside > 0, "Expected direct_bf16 to fail outside [2..252] — range guard is mandatory!"


def test_decode_fp4_nib_to_i8_exhaustive_128_triples_and_hoist() -> None:
    """All 16 * 4 = 64 (+ signed zero) nib/d_shift triples exact, max |q| == 96 <= 127."""
    max_abs = 0
    for d in range(4):
        for nib in range(16):
            q = _decode_fp4_nib_to_i8(nib, d)
            assert -127 <= q <= 127
            max_abs = max(max_abs, abs(q))
            for base in (2, 119, 120, 249):
                hoist_bits = (base - 1) << 23
                hoist = struct.unpack("<f", struct.pack("<I", hoist_bits))[0]
                got = float(q) * hoist
                want = _e2m1_value(nib) * math.ldexp(1.0, (base + d) - 127)
                assert got == want, f"Mismatch nib={nib} d={d} base={base}: {got} vs {want}"
    assert max_abs == 96


def test_d3_bf2_and_bf4_bit_exact_and_1way_bank_conflict() -> None:
    """Verify exact W1/W3 placement and 32x4B bank conflict count for D3_bf2 & D3_bf4."""
    w1_k0 = [100 + lane for lane in range(32)]
    w1_k1 = [200 + lane for lane in range(32)]
    w3_k0 = [300 + lane for lane in range(32)]
    w3_k1 = [400 + lane for lane in range(32)]

    # Simulate d3_store_pair_bf2
    my1 = []
    my3 = []
    for lane in range(32):
        even = (lane & 1) == 0
        p = lane ^ 1
        if even:
            my1.append((w1_k0[lane], w1_k0[p]))
            my3.append((w3_k0[lane], w3_k0[p]))
        else:
            my1.append((w1_k1[p], w1_k1[lane]))
            my3.append((w3_k1[p], w3_k1[lane]))

    ws_k0 = [0] * 64
    ws_k1 = [0] * 64
    banks_k0 = []
    banks_k1 = []
    for lane in range(32):
        src_even = (lane & 15) << 1
        src_odd = src_even | 1
        pair0 = my1[src_even] if lane < 16 else my3[src_even]
        pair1 = my1[src_odd] if lane < 16 else my3[src_odd]
        ws_k0[lane * 2 + 0], ws_k0[lane * 2 + 1] = pair0
        ws_k1[lane * 2 + 0], ws_k1[lane * 2 + 1] = pair1
        banks_k0.append(((0 * 128 + lane * 4) // 4) % 32)
        banks_k1.append(((1 * 128 + lane * 4) // 4) % 32)

    assert ws_k0 == w1_k0 + w3_k0
    assert ws_k1 == w1_k1 + w3_k1
    assert len(set(banks_k0)) == 32, "D3_bf2 must be exact 1-way (32/32 distinct banks)"
    assert len(set(banks_k1)) == 32, "D3_bf2 must be exact 1-way (32/32 distinct banks)"

    # Simulate d3_store_pair_bf4
    ws4_k0 = [0] * 64
    ws4_k1 = [0] * 64
    banks_p0 = []
    banks_p1 = []
    for lane in range(32):
        q_col = lane & 7
        row_sel = (lane >> 4) & 1
        is_hi = (lane & 8) != 0
        src_a = (q_col << 2) | row_sel
        src_b = src_a | 2
        pa = my3[src_a] if is_hi else my1[src_a]
        pb = my3[src_b] if is_hi else my1[src_b]
        off = (lane & 15) * 4
        if row_sel == 0:
            ws4_k0[off : off + 4] = [pa[0], pa[1], pb[0], pb[1]]
            b_start = ((0 * 128 + off * 2) // 4) % 32
            banks_p0.extend([b_start, (b_start + 1) % 32])
        else:
            ws4_k1[off : off + 4] = [pa[0], pa[1], pb[0], pb[1]]
            b_start = ((1 * 128 + off * 2) // 4) % 32
            banks_p1.extend([b_start, (b_start + 1) % 32])

    assert ws4_k0 == w1_k0 + w3_k0
    assert ws4_k1 == w1_k1 + w3_k1
    assert len(set(banks_p0)) == 32, "D3_bf4 16-lane phase 0 must be exact 1-way (32/32 banks)"
    assert len(set(banks_p1)) == 32, "D3_bf4 16-lane phase 1 must be exact 1-way (32/32 banks)"


def test_cpp20_pack_unpack_b2_scale_base_and_ext_abi() -> None:
    """Compile & run C++20 -Wall -Wextra -Werror test of PR-ABI-1, P3MoeExtArgs, and B2 base=[2..249]."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required"

    cpp_src = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "moe/moe_c4_b2_pack.h"

static_assert(kP3NumBuckets == 7u && kP3W2IndBase == 7u && kP3NumIndirectSlots == 14u, "PR-ABI-1 preserved");
static_assert(sizeof(P3MoeDispatchArgs) == 192u && offsetof(P3MoeDispatchArgs, flags) == 184u, "P3MoeDispatchArgs 192 B");
static_assert(sizeof(TileDesc) == 16u, "TileDesc 16 B");
static_assert(sizeof(P3MoeExtArgs) == 128u && alignof(P3MoeExtArgs) == 64u, "P3MoeExtArgs 128 B");
static_assert(kP3Counts32Bytes == 49152u && kP3Counts32Uint4s == 384u * 8u, "counts_32 48 KiB");
static_assert(kP3C4MinExpBase == 2u && kP3C4MaxExpBase == 237u, "C4 direct_bf16 range");
static_assert(kP3B2MinExpBase == 2u && kP3B2MaxExpBase == 249u, "B2 direct_bf16 range");
static_assert(kP3B2BaseW2HighLayers == 120u, "L36..L39.W2 opt_b2_base = 120");

int main() {
    using namespace omlx::v41::moe;

    // 1. select_optimal_b2_base & pair
    std::vector<uint8_t> h119 = {119, 119, 120, 121, 122};
    std::vector<uint8_t> h120 = {120, 121, 122, 123, 123, 123};
    assert(select_optimal_b2_base(h119.data(), h119.size(), 119, 120) == 119u);
    assert(select_optimal_b2_base(h120.data(), h120.size(), 119, 120) == 120u);
    assert(select_optimal_b2_base_pair(h120.data(), h120.size(), h120.data(), h120.size(), 119, 120) == 120u);

    // 2. Roundtrip pack/unpack W13 & W2 B2 across edge & production bases
    constexpr uint32_t E = 1u;
    const size_t w13_nbytes = size_t(E) * kMoeInter * (kDim / 2u);
    const size_t w13_nsc    = size_t(E) * kMoeInter * (kDim / 32u);
    const size_t w2_nbytes  = size_t(E) * kDim * (kMoeInter / 2u);
    const size_t w2_nsc     = size_t(E) * kDim * (kMoeInter / 32u);

    std::vector<uint8_t> w1(w13_nbytes), w3(w13_nbytes), w2(w2_nbytes);
    std::vector<uint8_t> s1(w13_nsc), s3(w13_nsc), s2(w2_nsc);
    for (size_t i = 0; i < w13_nbytes; ++i) { w1[i] = uint8_t(i * 37u + 3u); w3[i] = uint8_t(i * 53u + 11u); }
    for (size_t i = 0; i < w2_nbytes;  ++i) { w2[i] = uint8_t(i * 29u + 7u); }

    std::vector<uint32_t> t13(w13_b2_packed_bytes(E) / 4u), t2(w2_b2_packed_bytes(E) / 4u);
    for (uint8_t base : {uint8_t(2), uint8_t(119), uint8_t(120), uint8_t(238), uint8_t(249)}) {
        for (size_t i = 0; i < w13_nsc; ++i) {
            s1[i] = (i % 97u == 0u) ? uint8_t(i % 255u) : uint8_t(base + (i & 3u));
            s3[i] = (i % 89u == 0u) ? uint8_t((i * 7u) % 255u) : uint8_t(base + ((i + 1u) & 3u));
        }
        for (size_t i = 0; i < w2_nsc; ++i) {
            s2[i] = (i % 73u == 0u) ? uint8_t((i * 11u) % 255u) : uint8_t(base + ((i + 2u) & 3u));
        }
        std::vector<uint8_t> c13, c2;
        pack_w13_b2(E, w1.data(), s1.data(), w3.data(), s3.data(), t13.data(), c13, 1u, base);
        pack_w2_b2(E, w2.data(), s2.data(), t2.data(), c2, 1u, base);

        std::vector<uint8_t> uw1(w13_nbytes), uw3(w13_nbytes), uw2(w2_nbytes);
        std::vector<uint8_t> us1(w13_nsc), us3(w13_nsc), us2(w2_nsc);
        unpack_w13_b2(E, t13.data(), c13.data(), uw1.data(), us1.data(), uw3.data(), us3.data(), base);
        unpack_w2_b2(E, t2.data(), c2.data(), uw2.data(), us2.data(), base);
        assert(uw1 == w1 && uw3 == w3 && us1 == s1 && us3 == s3);
        assert(uw2 == w2 && us2 == s2);
    }

    // 3. Reject out-of-range bases (< 2 or > 249)
    for (uint8_t bad : {uint8_t(0), uint8_t(1), uint8_t(250), uint8_t(255)}) {
        bool threw = false;
        std::vector<uint8_t> c2;
        try {
            pack_w2_b2(E, w2.data(), s2.data(), t2.data(), c2, 1u, bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }
    std::printf("PASS_UP2_P03_CPP20\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up2_p03_cpp_") as td:
        src = Path(td) / "test_up2_p03.cpp"
        bin_p = Path(td) / "test_up2_p03"
        src.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{NATIVE_ROOT}",
                str(src),
                str(NATIVE_ROOT / "moe" / "moe_c4_b2_pack.cpp"),
                "-o", str(bin_p),
            ],
            capture_output=True, text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(bin_p)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 run failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_UP2_P03_CPP20" in r.stdout


def test_p3_shader_and_runtime_wiring_invariants() -> None:
    """Verify all UP2-P3 shader/dispatcher/runtime invariants & zero p8 edit."""
    p3 = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    p1 = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    impl_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8")
    sd_mm = (NATIVE_ROOT / "runtime" / "step_dispatcher.mm").read_text(encoding="utf-8")

    # 1. Metal 4.1 bans simd_shuffle_xor(bfloat) (check non-comment code only)
    p3_code = "\n".join(line.split("//", 1)[0] for line in p3.splitlines())
    assert "simd_shuffle_xor(bfloat" not in p3_code
    assert re.search(r"d3_store_pair_bf2\s*\(", p3_code)
    assert re.search(r"d3_store_pair_bf4\s*\(", p3_code)

    # 2. Required UP2-P3 kernels all exist (direct or macro-instantiated) and are wired into moe_dispatch.mm
    direct_kernels = (
        "p3_moe_hist_32tg_counts32",
        "p3_moe_scan_scatter_gather_x_32tg",
        "p3_moe_combine_top6_vec",
        "p3_moe_combine_top6_mhc_post_only",
        "p3_moe_combine_top6_mhc_norm_only_batched",
        "p3_w13_nax_b2_64_tail64_nsg8",
        "p3_w2_nax_b2_64_tail64_nsg8",
        "p3_w13_nax_b2_32_bk32",
        "p3_w2_nax_b2_32_bk32",
    )
    for kname in direct_kernels:
        assert kname in p3, f"Missing kernel {kname} in p3 shader"
        assert kname in moe_mm, f"Missing PSO wiring for {kname} in moe_dispatch.mm"

    macro_insts = (
        ("P3_DEF_2BN64(32, 2, 4)", "p3_w13_nax_b2_32_2bn64"),
        ("P3_DEF_2BN64(48, 3, 8)", "p3_w13_nax_b2_48_2bn64"),
        ("P3_DEF_2BN64(64, 4, 8)", "p3_w2_nax_b2_64_2bn64"),
        ("P3_DEF_BM8_NAX(32)", "p3_w13_nax_b2_8_bk32"),
        ("P3_DEF_BM8_NAX(64)", "p3_w2_nax_b2_8_bk64"),
        ("P3_DEF_BF16_I8(32, 2)", "p3_w13_b2_bf16_i8_32"),
        ("P3_DEF_BF16_I8(64, 4)", "p3_w2_b2_bf16_i8_64_bfstage"),
        ("P3_DEF_NAX_BF4(32, 2)", "p3_w13_nax_b2_32_bf4"),
        ("P3_DEF_NAX_BF4(64, 4)", "p3_w2_nax_b2_64_bf4"),
    )
    for macro_call, kname in macro_insts:
        assert macro_call in p3, f"Missing macro instantiation {macro_call} in p3 shader"
        assert kname in moe_mm, f"Missing PSO wiring for {kname} in moe_dispatch.mm"

    # 3. Zero hardcoded uint(kP3B2ScaleBase) inside inner K-loops or apply_b2_delta
    assert "uint(kP3B2ScaleBase) +" not in p3
    assert "apply_b2_delta(float acc, float d_raw, uchar sc_true, uint scale_base)" in p3

    # 4. ALL 5 live sites fixed in moe_dispatch.mm + FIXABLE-2..6 guards
    assert "kP3C4MinExpBase && b13 <= kP3C4FastScaleDotMaxBase" in moe_mm
    assert "kP3FlagB2SparseDir" in moe_mm
    assert "args.flags          = (layer.moe_scale_mode == kMoeScaleB2Inline2BitSparseDir) ? 1u : 0u;" in moe_mm
    assert "pso_scan_scatter_32tg_" in moe_mm
    assert "pso_combine_mhc_post_only_" in moe_mm
    assert "pso_combine_mhc_norm_only_" in moe_mm
    assert "fallback_ext_args_buf_" in moe_mm
    assert "fallback_ext_args_buf()" in (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "moe" / "moe_dispatch.h").read_text(encoding="utf-8")
    assert "register_internal_allocations" in moe_mm
    assert "impl.p3_moe.fallback_ext_args_buf()" in (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    assert "wants_1x_override" in moe_mm
    assert "(layer.w2_b2_delta_csr == 0ull)" in moe_mm
    assert "b2_nt_has_escape(csr_base, e * kC4W2_64Nt + nt64, csr_magic)" in p3_code
    assert 'add("moe_counts_32",       uint64_t(kP3Counts32Bytes),                                all_phases, true);' in sd_mm
    assert "from tests.test_v3_p3_moe_c4_b2_nax import build_p3_dylib, load_p3_lib" in (
        REPO_ROOT / "tests" / "test_up2_p03_moe_nax_bk64_gpu.py"
    ).read_text(encoding="utf-8")

    # 5. CRITICAL RT2-D1 P0 catch: counts_32 48 KiB zeroing BEFORE early-return in ALL 3 sites!
    p1_code = "\n".join(line.split("//", 1)[0] for line in p1.splitlines())
    g3_idx = p1_code.index("kernel void v41_p1_dspark_gather_3taps")
    g3_body = p1_code[g3_idx : g3_idx + 1200]
    assert g3_body.index("a.moe_counts_ptr != 0ull") < g3_body.index("if (tg_id >= a.max_acc_rows")
    assert g3_body.index("a.moe_counts_ptr != 0ull") < g3_body.index("if (tg_id >= total_acc)")

    ih_idx = p1_code.index("kernel void v41_p1_init_h4_from_embed")
    ih_body = p1_code[ih_idx : ih_idx + 800]
    assert ih_body.index("a.moe_counts_ptr != 0ull") < ih_body.index("if (uint64_t(tid) >= total) return;")

    cb_idx = p3.index("kernel void p3_moe_combine_top6_vec")
    cb_body = p3[cb_idx : cb_idx + 400]
    assert cb_body.index("zero_counts_32_if_requested") < cb_body.index("if (gid >= total) return;")

    # 6. Host mirror structs & live wiring in exec.mm / step_dispatcher.mm
    assert "uint64_t moe_counts_ptr;" in impl_h
    assert "uint32_t zero_counts_min_m;" in impl_h
    assert "moe_counts_32" in exec_mm and "moe_ext_tiles" in exec_mm and "moe_ext_ind" in exec_mm
    assert "moe_counts_32" in sd_mm and "moe_ext_tiles" in sd_mm and "moe_ext_ind" in sd_mm
    assert "kP3B2BaseW2HighLayers" in exec_mm
    assert "mscr.mhc_h_old_gpu = h_cur_ptr();" in exec_mm
    assert "mscr.mhc_h_old_gpu = h_cur;" in exec_mm

    # 7. Exact 40L L36..L39.W2 opt_b2_base = 120 rule
    assert "l >= 36u && l <= 39u" in exec_mm
    assert "kP3B2BaseW2HighLayers" in exec_mm

    # 8. p8_mhc_gate_w0p3v2.metal untouched
    st = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "diff", "--name-only", "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal"],
        capture_output=True, text=True, check=True,
    )
    assert st.stdout.strip() == "", "p8_mhc_gate_w0p3v2.metal is owned by UP2-P5 and must remain untouched!"
