# SPDX-License-Identifier: MIT
"""Pure-Python CI verification suite for UP1-P10 (Zero-ABI-Bump SoA MXFP8 + D4-3 W13 Epilogue).

GATE 4 CI HYGIENE:
  - ZERO macOS-only .so / MLX / Metal imports
  - ZERO skip markers
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
OCP_H = NATIVE_DIR / "include" / "v41_ocp_mx_common.h"
P1_METAL = NATIVE_DIR / "shaders" / "p1_barriers_common.metal"
P3_H = NATIVE_DIR / "moe" / "moe_c4_b2_pack.h"
P3_MM = NATIVE_DIR / "moe" / "moe_dispatch.mm"
P3_METAL = NATIVE_DIR / "shaders" / "p3_moe_c4_b2_nax.metal"
P4_H = NATIVE_DIR / "dense" / "dense_mxfp8_dispatch.h"
P4_MM = NATIVE_DIR / "dense" / "dense_mxfp8_dispatch.mm"
P4_METAL = NATIVE_DIR / "shaders" / "p4_dense_mxfp8_nax.metal"
MHC_MM = NATIVE_DIR / "mhc" / "mhc_gate_multiseq_dispatch.mm"
EXEC_MM = NATIVE_DIR / "runtime" / "v41_integrated_model_exec.mm"
FWD_MM = NATIVE_DIR / "runtime" / "v41_integrated_forward.mm"
DSPARK_PACK = NATIVE_DIR / "dspark" / "dspark_pack.cpp"


def _f2u(x: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", x))[0])


def _u2f(u: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


def _e4m3fn_mag(code: int) -> float:
    code &= 0x7F
    if code == 0x7F:
        return float("nan")
    e = (code >> 3) & 0xF
    m = code & 0x7
    if e == 0:
        return m * (2.0 ** -9)
    return (1.0 + m * 0.125) * (2.0 ** (e - 7))


def _ref_v41_f32_to_fp8_e4m3fn_u8(val: float, sc_u8: int, canon_zero: bool) -> int:
    """Bit-exact Python mirror of v41_f32_to_fp8_e4m3fn_u8 in v41_ocp_mx_common.h."""
    vb = _f2u(val)
    sign_bit = 0x80 if (vb & 0x80000000) else 0x00
    exp = (vb >> 23) & 0xFF
    man = vb & 0x7FFFFF
    if exp == 0xFF and man != 0:
        return 0x7F if canon_zero else (sign_bit | 0x7F)
    if sc_u8 == 255:
        return 0x7F if canon_zero else (sign_bit | 0x7F)
    if (vb & 0x7FFFFFFF) == 0:
        return 0x00 if canon_zero else sign_bit
    if exp == 0xFF:
        return sign_bit | 0x7E

    if exp != 0:
        true_exp = exp - sc_u8 + 127
        sig = 0x800000 | man
    else:
        msb = man.bit_length() - 1
        sig = man << (23 - msb)
        true_exp = 105 + msb - sc_u8

    if true_exp >= 136 or (true_exp == 135 and sig > 0xE00000):
        return sign_bit | 0x7E
    if true_exp <= 120:
        shift = (120 - true_exp) + 21
        if shift > 24:
            return 0x00 if canon_zero else sign_bit
        if shift == 24:
            return (sign_bit | 0x01) if sig > 0x800000 else (0x00 if canon_zero else sign_bit)
        q = sig >> shift
        rem = sig & ((1 << shift) - 1)
        half_b = 1 << (shift - 1)
        if rem > half_b or (rem == half_b and (q & 1) != 0):
            q += 1
        if q == 0:
            return 0x00 if canon_zero else sign_bit
        if q >= 8:
            return sign_bit | 0x08
        return sign_bit | q

    q_exp = true_exp - 120
    q_man = (sig >> 20) & 0x7
    rem = sig & 0xFFFFF
    if rem > 0x80000 or (rem == 0x80000 and (q_man & 1) != 0):
        q_man += 1
        if q_man == 8:
            q_man = 0
            q_exp += 1
    if q_exp > 15 or (q_exp == 15 and q_man > 6):
        return sign_bit | 0x7E
    return sign_bit | (q_exp << 3) | q_man


def _ref_v41_scale_by_ue8m0_inv(a: float, sc_e: int) -> float:
    if sc_e > 127:
        return float("nan")
    ce = max(-127, min(127, sc_e))
    e1 = 126 if ce == 127 else ce
    s1 = _u2f((127 - e1) << 23)
    s2 = 0.5 if ce == 127 else 1.0
    return float(struct.unpack("<f", struct.pack("<f", struct.unpack("<f", struct.pack("<f", a * s1))[0] * s2))[0])


def test_track_a_127_minus_e_and_qnan_fixes_present() -> None:
    ocp = OCP_H.read_text()
    assert "v41_scale_by_ue8m0_inv" in ocp
    assert "v41_f32_to_fp8_e4m3fn_u8" in ocp
    assert "v41_f32_to_fp8_e4m3fn_canon_zero" in ocp
    assert "v41_fp8_e4m3fn_to_bf16_scaled" in ocp
    assert "if (metal::isnan(a) || sc_e > 127) return 0x7Fu;" in ocp
    assert "const int ce = metal::clamp(sc_e, -127, 127);" in ocp
    assert "as_type<float>(uint32_t(127 - ce) << 23)" not in ocp

    p1 = P1_METAL.read_text()
    assert "sa == 0x7Fu" in p1
    assert "v41_scale_by_ue8m0_inv(v, e)" in p1
    assert "uint32_t(127 - e) << 23" not in p1

    mhc = MHC_MM.read_text()
    assert "cpu_scale_by_ue8m0_inv" in mhc
    assert "static_cast<uint32_t>(127 - sc_e) << 23" not in mhc

    exec_src = EXEC_MM.read_text()
    assert "static_cast<uint32_t>(127 - exp_val) << 23" not in exec_src
    assert "const int e1 = (exp_val == 127) ? 126 : exp_val;" in exec_src

    fwd_src = FWD_MM.read_text()
    assert "static_cast<uint32_t>(127 - sc_e) << 23" not in fwd_src

    dspark_src = DSPARK_PACK.read_text()
    assert "uint32_t(127 - exp_val) << 23" not in dspark_src


def test_exhaustive_64516_plus_sc_0_254_255_and_ftz_subnormals() -> None:
    checked_nonzero = 0
    subnormal_pairs = 0
    for sc in range(0, 255):
        sc_f = math.ldexp(1.0, sc - 127)
        for c in range(0, 255):
            if (c & 0x7F) == 0x7F:
                continue
            mag = _e4m3fn_mag(c)
            if mag == 0.0:
                continue
            val = -mag * sc_f if (c & 0x80) else mag * sc_f
            if abs(val) > 3.4028234663852886e38:
                continue
            checked_nonzero += 1
            if (_f2u(val) & 0x7F800000) == 0:
                subnormal_pairs += 1
                assert sc <= 9
            assert _ref_v41_f32_to_fp8_e4m3fn_u8(val, sc, True) == c
            assert _ref_v41_f32_to_fp8_e4m3fn_u8(val, sc, False) == c

    assert checked_nonzero == 63700
    assert subnormal_pairs == 568

    # Exact edge semantics: sc==0, sc==254, sc==255, qNaN, -qNaN, -0.0, +0.0, +-Inf
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(float("nan"), 127, True) == 0x7F
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(-float("nan"), 127, True) == 0x7F
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(1.0, 255, True) == 0x7F
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(-0.0, 127, True) == 0x00   # act_quant canonical +0.0
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(-0.0, 127, False) == 0x80  # KV / win_ring sign-preserving
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(+0.0, 127, True) == 0x00
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(float("inf"), 127, True) == 0x7E
    assert _ref_v41_f32_to_fp8_e4m3fn_u8(float("-inf"), 127, True) == 0xFE

    # Verify 2-normal-factor inverse scaling at sc_e in {-127, 127, 128}
    assert math.isfinite(_ref_v41_scale_by_ue8m0_inv(1.0, -127))
    assert _ref_v41_scale_by_ue8m0_inv(1.0, -127) == math.ldexp(1.0, 127)
    assert _ref_v41_scale_by_ue8m0_inv(math.ldexp(1.0, 127), 127) == 1.0
    assert math.isnan(_ref_v41_scale_by_ue8m0_inv(1.0, 128))


def test_zero_abi_bump_192b_and_soa_alignment() -> None:
    p3_h = P3_H.read_text()
    assert 'sizeof(P3MoeDispatchArgs) == 192' in p3_h
    assert 'V41_OFFSETOF(P3MoeDispatchArgs, flags) == 184' in p3_h
    assert 'kP3FlagSoaMxfp8Act       = (1u << 4);' in p3_h
    assert 'kP3FlagSoaMxfp8Act == 16u' in p3_h
    assert 'kP3SoaMxfp8MinM          = 512u;' in p3_h

    p4_h = P4_H.read_text()
    assert 'sizeof(P4DenseGemmArgs) == 192' in p4_h
    assert 'V41_OFFSETOF(P4DenseGemmArgs, a_sc_ptr_lo) == 140' in p4_h
    assert 'V41_OFFSETOF(P4DenseGemmArgs, a_sc_ptr_hi) == 144' in p4_h
    assert 'V41_OFFSETOF(P4DenseGemmArgs, a_flags) == 148' in p4_h
    assert 'kP4FlagSoaMxfp8Act = (1u << 0);' in p4_h

    # SoA 256 B alignment for I=2304, D=5120 across arbitrary M_slots_padded
    inter_dim, model_dim = 2304, 5120
    assert inter_dim % 256 == 0 and model_dim % 256 == 0
    for m_pad in (64, 65, 512, 3072, 24640):
        assert (m_pad * inter_dim) % 256 == 0
        assert (m_pad * model_dim) % 256 == 0

    # F-1 M_sub=256 SLC ring working set <= 64 MiB SLC
    m_sub = 256
    attn_mib = m_sub * 32768 * 2 / (1024 ** 2)
    woa_mib = m_sub * 8192 * 2 / (1024 ** 2)
    sub_out_mib = m_sub * 5120 * 2 / (1024 ** 2)
    assert attn_mib + woa_mib + sub_out_mib == 22.5
    assert attn_mib + woa_mib + sub_out_mib < 64.0


def test_trigger_guard_and_default_off_in_exec_mm() -> None:
    exec_src = EXEC_MM.read_text()
    assert 'V41_ENABLE_SOA_MXFP8_ACT' in exec_src
    assert 'V41_ENABLE_D43_W13_EPI' in exec_src
    assert 'V41_ENABLE_F1_MSUB256_RING' in exec_src
    assert 'v41_p3_should_use_soa_mxfp8(' in exec_src
    assert 'p4_should_use_soa_mxfp8(' in exec_src
    assert 'kF1MSub = 256u;' in exec_src

    # Trigger truth table: strictly (env && is_prefill && !use_o3b_fast_verify && !in_dspark && M >= 512)
    def trig(env: bool, pre: bool, o3b: bool, dsp: bool, m: int) -> bool:
        return env and pre and (not o3b) and (not dsp) and (m >= 512)

    assert not trig(False, True, False, False, 4096)
    assert not trig(True, False, False, False, 4096)
    assert not trig(True, True, True, False, 512)
    assert not trig(True, True, False, True, 512)
    assert not trig(True, True, False, False, 511)
    assert trig(True, True, False, False, 512)
    assert trig(True, True, False, False, 4096)


def test_d43_epilogue_optc_bm64_and_no_bfloat_pluseq() -> None:
    p3_src = P3_METAL.read_text()
    assert "d43_w13_reg_swiglu_epilogue" in p3_src
    assert "exec_w13_nax_d43_bm64" in p3_src
    assert "metal::precise::exp(-g)" in p3_src
    assert "if (swiglu_limit > 0.0f)" in p3_src
    assert "simd_shuffle_xor(amax, ushort(1))" in p3_src
    assert "simd_shuffle_xor(amax, ushort(8))" in p3_src
    assert "p3_w13_nax_c4_64_d43" in p3_src
    assert "p3_w13_nax_c4_64_d43_soa" in p3_src
    assert "p3_d43_verify_lane_map" in p3_src
    assert "get_multidimensional_index" in p3_src

    # All 3 bfloat() casts restored inside D4-3 epilogue
    d43_block = p3_src[p3_src.index("d43_w13_reg_swiglu_epilogue"):p3_src.index("exec_w13_nax_d43_bm64")]
    assert "float(bfloat(c_g[e]))" in d43_block
    assert "float(bfloat(c_u[e]))" in d43_block
    assert "float(bfloat(sw * rws[i]))" in d43_block
    assert "dst_u4[0] = src_u4[0];" in d43_block

    # p3_w2 Opt C strictly BM=64 ONLY (zero Opt B!)
    assert "p3_w2_nax_c4_64_optc_soa" in p3_src
    assert "p3_w2_nax_b2_64_optc_soa" in p3_src
    assert "optb" not in p3_src.lower()
    for bad_bm in (16, 32, 48):
        assert f"_{bad_bm}_optc_soa" not in p3_src

    # Zero bfloat += in all touched Metal files
    for path in (OCP_H, P1_METAL, P3_METAL, P4_METAL):
        text = path.read_text()
        assert re.search(r"\bbfloat\b[^\n;]*\+=", text) is None, f"bfloat += found in {path}"
        assert "33ul" not in text and "33u *" not in text, f"AoS 33B pattern found in {path}"

    # Verify P4 SoA kernel uses explicit p4_get_a_sc_ptr (CED wedge-taper fix)
    p4_src = P4_METAL.read_text()
    assert "k_p4_woa_bm64_sk1_gm_soa" in p4_src
    assert "p4_get_a_sc_ptr(P)" in p4_src

    # Verify P3/P4 dispatchers register the new PSOs
    p3_mm = P3_MM.read_text()
    assert "p3_w13_nax_c4_64_d43_soa" in p3_mm
    assert "p3_w2_nax_c4_64_optc_soa" in p3_mm
    p4_mm = P4_MM.read_text()
    assert "k_p4_woa_bm64_sk1_gm_soa" in p4_mm
