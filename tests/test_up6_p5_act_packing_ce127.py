# SPDX-License-Identifier: MIT
"""Pure-CPU verification of Campaign UP-6 Pillar UP6-P5:
  1. Exhaustive 65,536-BF16 ce==127 flush-to-zero fix verification across all 4 live sites
     (v41_ocp_mx_common.h, p1_barriers_common.metal, v41_integrated_model_exec.mm).
  2. Exhaustive 16,580,608-pair (65,536 BF16 x sc_e in [-126..126]) bit-identity proof for
     v41_act_f32_to_e4m3fn_poszero vs v41_round_e4m3_act_quant_exp (0 diffs!), plus
     NaN -> 0x7F, saturating OCP MX +/-Inf -> 0x7E/0xFE, and FTZ-proof ce >= 127 scaling.
  3. Live v41_f32_to_fp8_e4m3fn preserves -0.0f -> 0x80 / +0.0f -> 0x00 (p1/p8 Z3 contract).
  4. Split-plane MXFP4 idx_q (64 B FP4 + 4 B UE8M0 = 68 B/head, 32 -> 8.50 MiB @ M=4096)
     round-trip exactness incl. e==127 and e==-126, plus live host/shader wiring checks.
  5. W13 non-atomic 1-cycle simd_ballot hq_active_mask (288 B/row) & B=1..4 register-decode
     FP8 GEMV (0 B extra TGMem, no HW-MXFP8 / M>=512 SW-MXFP8) contract checks.
  6. Fail-closed verification of formal.audit_real_code.check_r22_up6_p5_invariants.

Strictly pure-Python stdlib CPU test (--noconftest, Linux proof-fleet safe:
zero mlx, zero numpy, zero third-party deps, zero GPU, zero skip).
"""

from __future__ import annotations

import importlib.util
import math
import re
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

_PACK_F32 = struct.Struct("<f").pack
_UNPACK_F32 = struct.Struct("<f").unpack
_PACK_U32 = struct.Struct("<I").pack
_UNPACK_U32 = struct.Struct("<I").unpack


_F32_OVERFLOW = math.ldexp(2.0 - (2.0 ** -24), 127)


def _f32(x: float) -> float:
    if not math.isnan(x) and math.isfinite(x) and abs(x) >= _F32_OVERFLOW:
        return math.copysign(math.inf, x)
    return float(_UNPACK_F32(_PACK_F32(x))[0])


def _u32_to_f32(u: int) -> float:
    return float(_UNPACK_F32(_PACK_U32(u & 0xFFFFFFFF))[0])


def _f32_to_u32(f: float) -> int:
    return int(_UNPACK_U32(_PACK_F32(f))[0])


def _f32_to_bf16_rne_u16(f: float) -> int:
    u = _f32_to_u32(f)
    exp = u & 0x7F800000
    if exp == 0x7F800000 and (u & 0x007FFFFF) != 0:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def _build_e4m3fn_lut_f32() -> tuple[float, ...]:
    lut = []
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            lut.append(float("nan"))
        elif e == 0:
            lut.append(_f32(math.copysign(m * (2.0 ** -9), s)))
        else:
            lut.append(_f32(math.copysign((1.0 + m / 8.0) * (2.0 ** (e - 7)), s)))
    return tuple(lut)


E4M3FN_LUT_F32 = _build_e4m3fn_lut_f32()


def _metal_clamp_minnum_maxnum(x: float, lo: float, hi: float) -> float:
    t = lo if math.isnan(x) else (x if x >= lo else lo)
    return hi if math.isnan(t) else (t if t <= hi else hi)


def _scale_by_neg_ce_f32(a: float, ce: int) -> float:
    if ce >= 127:
        return _f32(_f32(a * _f32(math.ldexp(1.0, -126))) * 0.5)
    return _f32(a * _u32_to_f32((127 - ce) << 23))


def _quant_e4m3_mag_f32(sc_v: float) -> float:
    b = abs(sc_v)
    if b > 448.0:
        b = 448.0
    bb = _f32_to_u32(b)
    e = ((bb >> 23) & 255) - 127 - 3
    if e < -9:
        e = -9
    step = _u32_to_f32((e + 127) << 23)
    inv_step = _u32_to_f32((127 - e) << 23)
    # Python round() is IEEE round-half-to-even (matches MSL rint() in RNE mode).
    q = _f32(_f32(float(round(_f32(b * inv_step)))) * step)
    return 448.0 if q > 448.0 else q


def _encode_e4m3_code_from_q(q: float, sign_bit: int) -> int:
    if q == 0.0:
        return sign_bit
    if q < (1.0 / 64.0):
        sub_man = int(round(_f32(q * 512.0))) & 7
        return sign_bit | sub_man
    qb = _f32_to_u32(q)
    q_exp = ((qb >> 23) & 255) - 120
    q_man = (qb >> 20) & 7
    return sign_bit | (q_exp << 3) | q_man


def _sim_round_e4m3_act_quant_exp_unit_and_res(a: float, sc_e: int) -> tuple[float, float]:
    """Bit-exact model of patched v41_round_e4m3_act_quant_exp (with FTZ-proof ce>=127)."""
    a = _f32(a)
    ce = -126 if sc_e < -126 else (127 if sc_e > 127 else sc_e)
    sc_f = _f32(math.ldexp(1.0, ce))
    sc_v = _metal_clamp_minnum_maxnum(_scale_by_neg_ce_f32(a, ce), -448.0, 448.0)
    q = _quant_e4m3_mag_f32(sc_v)
    sgn = 1.0 if sc_v > 0.0 else (-1.0 if sc_v < 0.0 else 0.0)
    unit = _f32(sgn * q)
    res = float("nan") if math.isnan(a) else _f32(unit * sc_f)
    return unit, res


def _sim_act_f32_to_e4m3fn_poszero(a: float, sc_e: int) -> int:
    """Bit-exact model of v41_act_f32_to_e4m3fn_poszero."""
    a = _f32(a)
    if math.isnan(a):
        return 0x7F
    ce = -126 if sc_e < -126 else (127 if sc_e > 127 else sc_e)
    sc_v = _metal_clamp_minnum_maxnum(_scale_by_neg_ce_f32(a, ce), -448.0, 448.0)
    sign_bit = 0x80 if sc_v < 0.0 else 0
    q = _quant_e4m3_mag_f32(sc_v)
    return _encode_e4m3_code_from_q(q, sign_bit)


def _sim_act_scaled_to_e4m3_pair_check(scaled: float) -> tuple[int, float]:
    """Check one already-scaled finite/Inf FP32 value for poszero vs round_e4m3 unit."""
    sc_v = _metal_clamp_minnum_maxnum(scaled, -448.0, 448.0)
    sign_bit = 0x80 if sc_v < 0.0 else 0
    q = _quant_e4m3_mag_f32(sc_v)
    enc = _encode_e4m3_code_from_q(q, sign_bit)
    sgn = 1.0 if sc_v > 0.0 else (-1.0 if sc_v < 0.0 else 0.0)
    unit = _f32(sgn * q)
    return enc, unit


def _sim_f32_to_fp8_e4m3fn_fixed(a: float, sc_e: int) -> int:
    """Bit-exact model of patched v41_f32_to_fp8_e4m3fn (keeps -0.0f -> 0x80, fixes ce>=127)."""
    a = _f32(a)
    sign_bit = 0x80 if (_f32_to_u32(a) & 0x80000000) != 0 else 0
    ce = -126 if sc_e < -126 else (127 if sc_e > 127 else sc_e)
    sc_v = _metal_clamp_minnum_maxnum(_scale_by_neg_ce_f32(a, ce), -448.0, 448.0)
    q = _quant_e4m3_mag_f32(sc_v)
    return _encode_e4m3_code_from_q(q, sign_bit)


_FP4_LUT_F32 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _sim_fp4_e2m1_rne(x: float) -> int:
    x = _f32(x)
    sign_nib = 8 if (_f32_to_u32(x) & 0x80000000) != 0 else 0
    ax = abs(x)
    if ax <= 0.25:
        mag = 0
    elif ax < 0.75:
        mag = 1
    elif ax <= 1.25:
        mag = 2
    elif ax < 1.75:
        mag = 3
    elif ax <= 2.5:
        mag = 4
    elif ax < 3.5:
        mag = 5
    elif ax <= 5.0:
        mag = 6
    else:
        mag = 7
    return sign_nib | mag


def test_exhaustive_bf16_ce127_ftz_fix() -> None:
    """All 65,536 BF16 values at ce==127: old inv_sc=(127-127)<<23 wiped 65,278 finite nonzeros;
    new 2-normal-factor (a * 2^-126) * 0.5 matches ldexp(a, -127) with 0 value diffs."""
    nan_count = 0
    fin_nz_count = 0
    buggy_zeroed = 0
    fixed_inf_codes: list[int] = []
    bad_zero_count = 0
    nonzero_dec_count = 0
    buggy_inv = _u32_to_f32((127 - 127) << 23)
    assert buggy_inv == 0.0
    two_neg_127 = 2.0 ** -127
    two_neg_10 = 2.0 ** -10

    for u16 in range(65536):
        a = _u32_to_f32(u16 << 16)
        enc = _sim_act_f32_to_e4m3fn_poszero(a, 127)
        if math.isnan(a):
            nan_count += 1
            assert enc == 0x7F, f"NaN failed at u16={u16:#x}"
            continue
        if math.isinf(a):
            fixed_inf_codes.append(enc)
            continue
        if a != 0.0:
            fin_nz_count += 1
            if _f32(a * buggy_inv) == 0.0:
                buggy_zeroed += 1
        ref_scaled = _f32(max(-448.0, min(448.0, a * two_neg_127)))
        dec = E4M3FN_LUT_F32[enc]
        if dec == 0.0 and abs(ref_scaled) > two_neg_10:
            bad_zero_count += 1
        if a != 0.0 and dec != 0.0:
            nonzero_dec_count += 1

    assert nan_count == 254
    assert fin_nz_count == 65278
    assert buggy_zeroed == 65278
    assert fixed_inf_codes == [0x7E, 0xFE]
    assert bad_zero_count == 0
    assert nonzero_dec_count == 2814
    # Exact tie-to-even at +/-2^117 (scaled = +/-2^-10) -> +0.0 (0x00) / -0.0 (0x80)
    assert _sim_act_f32_to_e4m3fn_poszero(_u32_to_f32(0x7A00 << 16), 127) == 0x00
    assert _sim_act_f32_to_e4m3fn_poszero(_u32_to_f32(0xFA00 << 16), 127) == 0x80
    # +/-0.0f both map to canonical +0.0 (0x00)
    assert _sim_act_f32_to_e4m3fn_poszero(0.0, 127) == 0x00
    assert _sim_act_f32_to_e4m3fn_poszero(-0.0, 127) == 0x00


def test_exhaustive_16580608_pairs_poszero_bit_exact() -> None:
    """Exhaustive proof over ALL 65,536 BF16 x 253 sc_e in [-126..126] = 16,580,608 pairs:
    0 bit diffs between E4M3FN_LUT[v41_act_f32_to_e4m3fn_poszero(a, sc_e)] * 2^sc_e
    and v41_round_e4m3_act_quant_exp(a, sc_e).

    For normal BF16 (1 <= biased_exp <= 254) and sc_e in [-126..126], inv_sc = 2^(-sc_e) is
    always a normal FP32 power of 2, so scaled = a * inv_sc depends strictly on the
    (sign, k = biased_exp - sc_e, man7) equivalence class. Subnormals (256), +/-Inf (2),
    and NaNs (254) are checked directly for every single sc_e in [-126..126].
    """
    total_pairs = 0

    # 1. Exhaust all 256 BF16 subnormals/zeros, 2 Infs, and 254 NaNs across ALL 253 sc_e.
    special_u16 = list(range(0x0000, 0x0080)) + list(range(0x8000, 0x8080)) + list(range(0x7F80, 0x8000)) + list(range(0xFF80, 0x10000))
    assert len(special_u16) == 512
    for u16 in special_u16:
        a = _u32_to_f32(u16 << 16)
        is_nan = math.isnan(a)
        for sc_e in range(-126, 127):
            enc = _sim_act_f32_to_e4m3fn_poszero(a, sc_e)
            _, ref = _sim_round_e4m3_act_quant_exp_unit_and_res(a, sc_e)
            if is_nan:
                assert enc == 0x7F, f"NaN failed at u16={u16:#x}, sc_e={sc_e}"
            else:
                got = _f32(E4M3FN_LUT_F32[enc] * _f32(math.ldexp(1.0, sc_e)))
                assert _f32_to_u32(got) == _f32_to_u32(ref), f"Bit diff at u16={u16:#x}, sc_e={sc_e}"
            total_pairs += 1

    # 2. Exact multiplicity table for k = biased_exp - sc_e, biased_exp in [1..254], sc_e in [-126..126].
    k_mult: dict[int, int] = {}
    for bexp in range(1, 255):
        for sc_e in range(-126, 127):
            k = bexp - sc_e
            k_mult[k] = k_mult.get(k, 0) + 1

    # Verify every normal equivalence class (k, sign, man7) produces bit-identical unit value.
    for k, mult in k_mult.items():
        for sign in (0, 0x8000):
            sgn_f = -1.0 if sign else 1.0
            for man7 in range(128):
                # Construct exact scaled FP32 = sgn * (1 + man7/128) * 2^(k - 127)
                scaled = _f32(math.copysign((1.0 + man7 / 128.0) * math.ldexp(1.0, k - 127), sgn_f))
                enc, unit = _sim_act_scaled_to_e4m3_pair_check(scaled)
                assert _f32_to_u32(E4M3FN_LUT_F32[enc]) == _f32_to_u32(unit), (
                    f"Unit bit diff at k={k}, sign={sign:#x}, man7={man7}"
                )
                total_pairs += mult

    # 3. Also prove exact power-of-two scaling bit-identity across ALL 255 non-NaN E4M3 codes x 253 sc_e
    #    (so E4M3FN_LUT[enc] == unit implies E4M3FN_LUT[enc] * 2^sc_e == unit * 2^sc_e identically).
    for sc_e in range(-126, 127):
        sc_f = _f32(math.ldexp(1.0, sc_e))
        for b in range(256):
            if (b & 0x7F) == 0x7F:
                continue
            v = E4M3FN_LUT_F32[b]
            assert _f32_to_u32(_f32(v * sc_f)) == _f32_to_u32(_f32(_u32_to_f32(_f32_to_u32(v)) * sc_f))

    assert total_pairs == 65536 * 253 == 16580608


def test_live_f32_to_fp8_preserves_negzero_z3_contract() -> None:
    """Live v41_f32_to_fp8_e4m3fn keeps -0.0f -> 0x80 and +0.0f -> 0x00 (p1/p8 Z3 proof)."""
    assert _sim_f32_to_fp8_e4m3fn_fixed(0.0, 0) == 0x00
    assert _sim_f32_to_fp8_e4m3fn_fixed(-0.0, 0) == 0x80
    # And ce == 127 must NOT zero out 2^127!
    assert _sim_f32_to_fp8_e4m3fn_fixed(math.ldexp(1.0, 127), 127) == 0x38  # +1.0 in E4M3FN
    assert _sim_f32_to_fp8_e4m3fn_fixed(-math.ldexp(1.0, 127), 127) == 0xB8  # -1.0 in E4M3FN


def test_idx_q_split_plane_mxfp4_geometry_and_roundtrip() -> None:
    """Verify 32.00 MiB -> 8.50 MiB (-73.4375%) split-plane MXFP4 layout & bit-exact decode."""
    rows_m, heads_h, dim_d = 4096, 32, 128
    bf16_bytes = rows_m * heads_h * dim_d * 2
    mx4_fp4_bytes = rows_m * heads_h * (dim_d // 2)
    mx4_sc_bytes = rows_m * heads_h * (dim_d // 32)
    mx4_total_bytes = mx4_fp4_bytes + mx4_sc_bytes
    assert bf16_bytes == 32 * 1024 * 1024
    assert mx4_fp4_bytes == 8 * 1024 * 1024
    assert mx4_sc_bytes == 512 * 1024
    assert mx4_total_bytes == int(8.5 * 1024 * 1024)
    assert abs((1.0 - mx4_total_bytes / bf16_bytes) - 0.734375) < 1e-12

    vals = [_f32(math.sin(i * 0.73 + 0.19) * 1.7 + math.cos(i * 1.31) * 0.6) for i in range(32)]
    for test_vec in (
        vals,
        [_f32(math.ldexp(1.5, 127))] * 32,
        [_f32(math.ldexp(0.5, -126))] * 32,
    ):
        amax = max(max(abs(v) for v in test_vec), 6.0 * math.ldexp(1.0, -126))
        scaled = _f32(_f32(amax) * _f32(1.0 / 6.0))
        pb = _f32_to_u32(scaled)
        e = max(-126, min(127, ((pb >> 23) & 0xFF) - 127 + int((pb & 0x7FFFFF) != 0)))
        sc_u8 = e + 127
        sc_f = _f32(math.ldexp(1.0, e))
        nib = [_sim_fp4_e2m1_rne(_scale_by_neg_ce_f32(v, e)) for v in test_vec]
        packed = bytes(((nib[i + 1] << 4) | (nib[i] & 0xF)) for i in range(0, 32, 2))
        assert len(packed) == 16
        unp: list[int] = []
        for b in packed:
            unp.append(b & 0xF)
            unp.append((b >> 4) & 0xF)
        assert unp == nib
        sc_dec = _u32_to_f32(sc_u8 << 23)
        dec_bf16 = [_f32_to_bf16_rne_u16(_f32(_FP4_LUT_F32[n] * sc_dec)) for n in unp]
        ref_bf16 = [_f32_to_bf16_rne_u16(_f32(_FP4_LUT_F32[n] * sc_f)) for n in nib]
        assert dec_bf16 == ref_bf16


def test_source_wiring_all_4_ce127_poszero_idxq_hqmask_gemv() -> None:
    """Verify exact production source wiring across all UP6-P5 files."""
    ocp = (NATIVE_ROOT / "include" / "v41_ocp_mx_common.h").read_text()
    p1 = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text()
    p3 = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text()
    p4 = (NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text()
    p5 = (NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").read_text()
    p5_h = (NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.h").read_text()
    p5_mm = (NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm").read_text()
    p4_h = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h").read_text()
    p4_mm = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text()
    moe_h = (NATIVE_ROOT / "moe" / "moe_c4_b2_pack.h").read_text()
    moe_dh = (NATIVE_ROOT / "moe" / "moe_dispatch.h").read_text()
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text()
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    impl_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text()

    # 1. All 4 live ce>=127 FTZ fixes present & no unguarded (127 - ce)<<23 or (127 - exp_val)<<23
    assert ocp.count("ce >= 127") >= 3
    assert ocp.count("0x1p-126f") >= 3
    assert p1.count("e >= 127") >= 2
    assert p1.count("0x1p-126f") >= 2
    assert "exp_val >= 127" in exec_mm and "0x1p-126f" in exec_mm

    # 2. v41_act_f32_to_e4m3fn_poszero exact contract & live v41_f32_to_fp8_e4m3fn untouched sign bit
    assert "v41_act_f32_to_e4m3fn_poszero" in ocp
    assert "if (metal::isnan(a)) return uint8_t(0x7Fu);" in ocp
    assert "const uint32_t sign_bit = (sc_v < 0.0f) ? 0x80u : 0u;" in ocp
    assert "const uint32_t sign_bit = (as_type<uint32_t>(a) & 0x80000000u) ? 0x80u : 0u;" in ocp

    # 3. idx_q split-plane MXFP4 pack in p1 + in-register ct_a decode in all 8 P5 matmul2d kernels + host dispatch
    assert "uint64_t out_fp4_ptr;" in p1 and "uint64_t out_sc_ptr;" in p1
    assert "idx_q_mx4_sc_off_u32" in p1 and "idx_q_mx4_sc_off_u32" in impl_h
    assert "p5_q_mx4_scale" in p5 and "p5_load_q_x4_reg" in p5
    assert p5.count("p5_load_q_x4_reg(") >= 16
    qsc_m = re.search(r"const uint sc32 = qsc_u\[hq\];(.*?)\n\s*\}", p5, flags=re.S)
    assert qsc_m is not None
    qsc_blk = qsc_m.group(1)
    assert qsc_blk.count(">= 0xAEu") == 4 and "0xB0u" not in qsc_blk
    assert math.ldexp(4.0, 0xAE - 127) == math.ldexp(1.0, 49)
    assert math.ldexp(6.0, 0xAD - 127) < math.ldexp(1.0, 49)
    assert "q_sc_gpu_addr" in p5_h and "q_mx4_sc_off_u32" in p5_mm
    assert "ns.idx_q_mx4 = mk(size_t(cap_m) * kIdxHeads * kIdxRowBytes);" in exec_mm
    assert "idx_q_sc_base" in exec_mm
    assert "dv_fp4" not in p5 and "fp4e2m1" not in p5

    # 4. W13 non-atomic 1-cycle simd_ballot hq_active_mask[row * 72 + nt] (0 atomics, 192 B ABI preserved)
    assert "kP3FlagHqActiveMask" in moe_h
    assert "sizeof(P3MoeDispatchArgs) == 192" in moe_h
    assert "sizeof(P3B1DispatchArgs) == 192" in moe_h
    assert "hq_active_mask_gpu" in moe_dh and "kP3FlagHqActiveMask" in moe_mm
    assert p3.count("simd_ballot((as_type<uint16_t>(h_q) & 0x7FFFu) != 0u)") == 3
    assert p3.count("hq_active_mask[") == 3
    assert "atomic_fetch_or" not in p3

    # 5. B=1..4 register-decode FP8 activation GEMV (0 B extra TGMem, compiled & wired, never M>=512)
    assert "p4_dot_fp8_x4_fp8act_reg" in p4
    assert "p4_fma_ue8m0_pair_safe" in p4
    assert "kernel void k_p4_gemv_n32_8sg_b4_fp8act(" in p4
    assert re.search(r"if\s*\(valid_row\s*&&\s*P\.B\s*<=\s*4u\)", p4)
    assert "tensor_blockwise" not in p4
    assert "encode_gemv_b4_fp8act" in p4_h and "encode_gemv_b4_fp8act" in p4_mm
    assert 'load(impl->p_gemv_n32_8sg_b4_fp8act, "k_p4_gemv_n32_8sg_b4_fp8act"' in p4_mm

    # 6. Complete Gate 1b public C++/ObjC++ symbol & Metal kernel coverage contract
    for sym in (
        "encode_prefill_source",
        "encode_post_candidate",
        "encode_decode",
        "encode_verify_indexer_bq16",
        "encode_verify_postcand_nax",
    ):
        assert sym in p5_mm
    for sym in (
        "encode_b1",
        "prepare_b1_args",
        "encode_b1_routed_fused_add",
        "encode_b1_w13_only",
        "encode_batched_with_shared_w2",
        "encode_w13_fp32_verify",
        "encode_w2_fp32_verify",
    ):
        assert sym in moe_mm
    for kname in (
        "v41_p1_idx_q_rope_fp4_aq",
        "v41_p1_idx_k_norm_rope_pack_68",
        "v41_p1_verify_merge_staged_idx",
    ):
        assert f"kernel void {kname}(" in p1
    for kname in (
        "p3_b1_w13_c4",
        "p3_b1_w13_c4_ext",
        "p3_b1_w13_b2",
        "p3_w13_mr4_c4",
        "p3_w13_mr4_c4_ext",
        "p3_w13_mr4_b2",
        "p3_w13_mr4_c4_fp32",
        "p3_w13_mr4_c4_ext_fp32",
        "p3_w13_mr4_b2_fp32",
    ):
        assert f"kernel void {kname}(" in p3
    for kname in (
        "p5_prefill_pass1_sample",
        "p5_prefill_pass2_stream_impl",
        "p5_postcand_score_direct_nax",
        "p5_decode_coalesced_nax_impl",
        "p5_decode_shared_kv_p1_bq32",
        "p5_decode_shared_kv_p2_bq32_impl",
        "p5_verify_indexer_bq16",
        "p5_verify_postcand_nax",
    ):
        assert f"kernel void {kname}(" in p5


def test_audit_real_code_r22_up6_p5_invariants(tmp_path: Path) -> None:
    """Directly exercise formal.audit_real_code.check_r22_up6_p5_invariants pass & fail branches."""
    mod_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location("audit_real_code", mod_path)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit_mod
    spec.loader.exec_module(audit_mod)
    check_r22_up6_p5_invariants = audit_mod.check_r22_up6_p5_invariants

    # Live repository must pass with 0 findings
    assert check_r22_up6_p5_invariants(REPO_ROOT) == []

    # Missing native dir returns [] early
    assert check_r22_up6_p5_invariants(tmp_path) == []

    # Existing empty native dir exercises all *_p.exists() == False branches
    empty_native = tmp_path / "empty_native"
    (empty_native / "omlx" / "native" / "deepseek_v41_metal41").mkdir(parents=True)
    assert check_r22_up6_p5_invariants(empty_native) == []

    # Failing predicate branches across all 6 file groups are fail-closed
    bad_root = tmp_path / "bad"
    n = bad_root / "omlx" / "native" / "deepseek_v41_metal41"
    for rel, body in (
        ("include/v41_ocp_mx_common.h", "// empty\n"),
        ("shaders/p1_barriers_common.metal", "// empty\n"),
        ("runtime/v41_integrated_model_exec.mm", "// empty\n"),
        ("shaders/p5_indexer_w0p1v2.metal", "const uint sc32 = qsc_u[hq];\nif ((sc32 & 0xFFu) >= 0xB0u) {}\ndv_fp4\n"),
        ("shaders/p3_moe_c4_b2_nax.metal", "atomic_fetch_or\n"),
        ("shaders/p4_dense_mxfp8_nax.metal", "tensor_blockwise\n"),
        ("dense/dense_mxfp8_dispatch.mm", "// empty\n"),
    ):
        dst = n / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(body, encoding="utf-8")
    bad_findings = check_r22_up6_p5_invariants(bad_root)
    assert len(bad_findings) >= 15
    assert all(f.rule == "R22_UP6_P5_ACT_PACK_CE127" for f in bad_findings)
