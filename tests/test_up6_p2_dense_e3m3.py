#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-Python, Linux-safe unit test suite for Campaign UP-6 Pillar UP6-P2.

Verifies:
  1. Offline-permuted 7xuint32 pack/unpack round-trip (0 diffs across 324,096+ weights),
     plus Tile64 3-subarray (+0/+2048/+3072 B) and row-major RmBk256 layouts.
  2. Exhaustive [6..242] fast path + dedicated pre=4096.0f / sc+36u / sc==255->qNaN
     edge helper across ALL 128 codes x ALL sc in [0..255] (0 +Inf@243, 0 sign-wrap@244..254,
     0 FTZ@0..5), plus bf2_fma [4..250] and non-FTZ h2_hmul [108..130].
  3. RNE-refitted s_e3m3 quantization (never naive s_orig + 4).
  4. 0x7F (-30.0) finite code & packed 7xuint32 NaN-bypass contract (source E4M3FN validated
     pre-quant; CPU mxfp8_bytes_contain_nan bypassed on packed E3M3 payloads).
  5. Exact 295 / 301 / 319 / 200 / 330 eligibility counts and exact 25 <65 dB sh_* exclusions,
     matching dense_e3m3_pack.cpp bitmasks and source contracts.

ZERO macOS-only .so, ZERO mlx, ZERO GPU imports (safe on Linux proof-fleet).
"""

from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

# Locked UP-6 v3 RT1-D1 / RT2-D1 exact < 65.0 dB tensor sets
IDX_PRESENT = {2, 8, 14, 20, 24, 28, 32, 36}
IDX_LT65 = {14, 32}
ENGRAM_PRESENT = {1, 14}
SH_W1_LT65 = {7, 9, 11, 14, 19, 23, 33}
SH_W2_LT65 = {7, 13, 14, 16, 19, 34, 35, 36, 37, 38, 39}
SH_W3_LT65 = {14, 33, 34, 35, 36, 37, 38}


# ---------------------------------------------------------------------------
# Pure-Python bit-exact mirrors of dense_e3m3_pack.cpp & p4_dense_mxfp8_nax.metal
# ---------------------------------------------------------------------------

def _f32_to_u32(f: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", f))[0])


def _u32_to_f32(u: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


def _f32_to_bf16_u16_rne(f: float) -> int:
    if math.isnan(f):
        return 0x7FC0
    try:
        u = _f32_to_u32(f)
    except OverflowError:
        return 0xFF80 if f < 0.0 else 0x7F80
    exp = (u >> 23) & 0xFF
    if exp == 0xFF and (u & 0x7FFFFF) != 0:
        return 0x7FC0
    if exp == 0xFF:
        return (u >> 16) & 0xFFFF
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def _bf16_u16_to_f32(b: int) -> float:
    return _u32_to_f32((b & 0xFFFF) << 16)


def _fp16_u16_to_f32(h: int) -> float:
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    man = h & 0x3FF
    if exp == 0:
        if man == 0:
            return _u32_to_f32(sign)
        val = math.ldexp(man / 1024.0, -14)
        return -val if sign else val
    if exp == 31:
        return _u32_to_f32(sign | 0x7F800000 | (man << 13))
    return _u32_to_f32(sign | ((exp + 112) << 23) | (man << 13))


def _fp16_mul_rne_noftz(a: int, b: int) -> int:
    fa = _fp16_u16_to_f32(a)
    fb = _fp16_u16_to_f32(b)
    prod = float(fa) * float(fb)
    sign = (a ^ b) & 0x8000
    if prod == 0.0:
        return sign
    ap = abs(prod)
    if ap >= 65520.0:
        return sign | 0x7C00
    sig, e = math.frexp(ap)
    sig *= 2.0
    e -= 1
    if e >= -14:
        scaled = (sig - 1.0) * 1024.0
        fl = math.floor(scaled)
        rem = scaled - fl
        m = int(fl)
        if rem > 0.5 or (rem == 0.5 and (m & 1) != 0):
            m += 1
        he = e + 15
        if m == 1024:
            m = 0
            he += 1
        if he >= 31:
            return sign | 0x7C00
        return sign | (he << 10) | m
    scaled = math.ldexp(ap, 24)
    fl = math.floor(scaled)
    rem = scaled - fl
    m = int(fl)
    if rem > 0.5 or (rem == 0.5 and (m & 1) != 0):
        m += 1
    return sign | m


def _e3m3_code_to_unscaled(code7: int) -> float:
    s = (code7 >> 6) & 1
    e3 = (code7 >> 3) & 7
    m3 = code7 & 7
    mag = (m3 / 8.0) * (2.0 ** -2) if e3 == 0 else (1.0 + m3 / 8.0) * (2.0 ** (e3 - 3))
    return -mag if s else mag


def _e3m3_scale_low_to_bf16_u16_exact(f_m12: float, sc: int) -> int:
    f_hi = _u32_to_f32(_f32_to_u32(f_m12 * _u32_to_f32((sc + 36) << 23)))
    u = _f32_to_u32(f_hi)
    sign16 = (u >> 16) & 0x8000
    if (u & 0x7FFFFFFF) == 0:
        return sign16
    exp = ((u >> 23) & 0xFF) - 24
    if exp >= 1:
        return sign16 | (exp << 7) | ((u >> 16) & 0x7F)
    shift = 1 - exp
    if shift >= 9:
        return sign16
    sig8 = 0x80 | ((u >> 16) & 0x7F)
    q = sig8 >> shift
    rem = sig8 & ((1 << shift) - 1)
    half_bit = 1 << (shift - 1)
    inc = 1 if (rem > half_bit or (rem == half_bit and (q & 1) != 0)) else 0
    return sign16 | (q + inc)


def _e3m3_decode_bf16_u16(code7: int, sc: int, mode: str = "f32") -> int:
    if sc == 255:
        return 0x7FC0
    c = code7 & 0x7F
    s = (c >> 6) & 1
    em = c & 0x3F
    e3 = (em >> 3) & 7
    h_raw = (s << 15) | (em << 7)
    f_m12 = _fp16_u16_to_f32(h_raw)

    if mode == "bf2_fma" and 4 <= sc <= 250:
        bf_norm_u = (s << 15) | ((em << 4) + ((sc - 3) << 7))
        if e3 != 0:
            return bf_norm_u
        sub_bias_u = (s << 15) | ((sc - 2) << 7)
        sub_f = _bf16_u16_to_f32(bf_norm_u) * 2.0 - _bf16_u16_to_f32(sub_bias_u)
        return _f32_to_bf16_u16_rne(sub_f)

    if mode == "h2_hmul" and 108 <= sc <= 130:
        h_exp = sc - 115 + 15
        hs = (h_exp << 10) if h_exp >= 1 else (1 << (9 + h_exp))
        prod_h = _fp16_mul_rne_noftz(h_raw, hs)
        return _f32_to_bf16_u16_rne(_fp16_u16_to_f32(prod_h))

    if 6 <= sc <= 242:
        scale = _u32_to_f32((sc + 12) << 23)
        return _f32_to_bf16_u16_rne(f_m12 * scale)
    if sc < 6:
        return _e3m3_scale_low_to_bf16_u16_exact(f_m12, sc)
    # Upper edge [243..254]: pre = 4096.0f (16x fix vs p4_ue8m0_edge_factors pre=256.0f)
    scale = _u32_to_f32(sc << 23)
    return _f32_to_bf16_u16_rne((f_m12 * 4096.0) * scale)


def pack_e3m3_32_to_7xu32(codes7: list[int]) -> list[int]:
    p14_lo_em = codes7[28] & 0x3F
    p14_hi_em = codes7[30] & 0x3F
    p14_lo_s = (codes7[28] >> 6) & 1
    p14_hi_s = (codes7[30] >> 6) & 1

    p15_lo_em = codes7[29] & 0x3F
    p15_hi_em = codes7[31] & 0x3F
    p15_lo_s = (codes7[29] >> 6) & 1
    p15_hi_s = (codes7[31] >> 6) & 1

    out = [0] * 7
    for w in range(7):
        pa_lo = codes7[4 * w + 0] & 0x7F
        pa_hi = codes7[4 * w + 2] & 0x7F
        pb_lo = codes7[4 * w + 1] & 0x7F
        pb_hi = codes7[4 * w + 3] & 0x7F
        if w < 3:
            top_lo = (p14_lo_em >> (2 * w)) & 3
            top_hi = (p14_hi_em >> (2 * w)) & 3
        elif w < 6:
            top_lo = (p15_lo_em >> (2 * (w - 3))) & 3
            top_hi = (p15_hi_em >> (2 * (w - 3))) & 3
        else:
            top_lo = p14_lo_s | (p15_lo_s << 1)
            top_hi = p14_hi_s | (p15_hi_s << 1)
        lo16 = pa_lo | (pb_lo << 7) | (top_lo << 14)
        hi16 = pa_hi | (pb_hi << 7) | (top_hi << 14)
        out[w] = (lo16 | (hi16 << 16)) & 0xFFFFFFFF
    return out


def unpack_e3m3_7xu32_to_codes(u: list[int]) -> list[int]:
    mask_em = 0x1F801F80
    mask_s = 0x80008000
    h2 = [0] * 16
    for w in range(7):
        uw = u[w]
        h2[2 * w + 0] = (((uw << 7) & mask_em) | ((uw << 9) & mask_s)) & 0xFFFFFFFF
        h2[2 * w + 1] = ((uw & mask_em) | ((uw << 2) & mask_s)) & 0xFFFFFFFF
    h2[14] = (
        ((u[0] >> 7) & 0x01800180)
        | ((u[1] >> 5) & 0x06000600)
        | ((u[2] >> 3) & 0x18001800)
        | ((u[6] << 1) & mask_s)
    ) & 0xFFFFFFFF
    h2[15] = (
        ((u[3] >> 7) & 0x01800180)
        | ((u[4] >> 5) & 0x06000600)
        | ((u[5] >> 3) & 0x18001800)
        | (u[6] & mask_s)
    ) & 0xFFFFFFFF

    def h16_to_c7(h: int) -> int:
        return ((h >> 9) & 0x40) | ((h >> 7) & 0x3F)

    out = [0] * 32
    for i in range(4):
        a02, a13, b02, b13 = h2[4 * i : 4 * i + 4]
        out[8 * i + 0] = h16_to_c7(a02 & 0xFFFF)
        out[8 * i + 1] = h16_to_c7(a13 & 0xFFFF)
        out[8 * i + 2] = h16_to_c7(a02 >> 16)
        out[8 * i + 3] = h16_to_c7(a13 >> 16)
        out[8 * i + 4] = h16_to_c7(b02 & 0xFFFF)
        out[8 * i + 5] = h16_to_c7(b13 & 0xFFFF)
        out[8 * i + 6] = h16_to_c7(b02 >> 16)
        out[8 * i + 7] = h16_to_c7(b13 >> 16)
    return out


def e4m3fn_bytes_contain_nan(data: bytes) -> bool:
    return any((b & 0x7F) == 0x7F for b in data)


def _e4m3fn_mag(b: int) -> float:
    m = b & 0x7F
    exp = (m >> 3) & 0xF
    man = m & 0x7
    if exp == 15 and man == 7:
        return 0.0
    if exp == 0:
        return (man / 8.0) * (2.0 ** -6)
    return (1.0 + man / 8.0) * (2.0 ** (exp - 7))


def _e3m3_pos_grid() -> list[float]:
    vals = [(m / 8.0) * (2.0 ** -2) for m in range(8)]
    for e in range(1, 8):
        vals.extend((1.0 + m / 8.0) * (2.0 ** (e - 3)) for m in range(8))
    return vals


E3M3_POS = _e3m3_pos_grid()


def quant_tile_rne(tile_e4m3: list[int], s_e4m3: int) -> tuple[int, list[int]]:
    bmax = max(_e4m3fn_mag(b) for b in tile_e4m3)
    if bmax == 0.0:
        return 1, [0] * len(tile_e4m3)
    ds = int(math.ceil(math.log2(bmax / 30.0)))
    s_e3 = max(1, min(254, s_e4m3 + ds))
    ds_eff = s_e3 - s_e4m3
    out = []
    for b in tile_e4m3:
        s = (b >> 1) & 0x40
        v = _e4m3fn_mag(b) * (2.0 ** (-ds_eff))
        if v >= 30.0:
            idx = 63
        elif v <= 0.0:
            idx = 0
        else:
            best_lo = 0
            for i in range(64):
                if E3M3_POS[i] <= v:
                    best_lo = i
                else:
                    break
            if best_lo == 63:
                idx = 63
            else:
                dl = v - E3M3_POS[best_lo]
                dh = E3M3_POS[best_lo + 1] - v
                if dl < dh:
                    idx = best_lo
                elif dh < dl:
                    idx = best_lo + 1
                else:
                    idx = best_lo if (best_lo & 1) == 0 else (best_lo + 1)
        out.append(s | idx)
    return s_e3, out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_7xu32_bit_exact_roundtrip():
    state = 20261225

    def next_code() -> int:
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return int((state >> 25) & 0x7F)

    diffs = 0
    total_wts = 0
    # All 128 uniform codes
    for c in range(128):
        blk = [c] * 32
        packed = pack_e3m3_32_to_7xu32(blk)
        assert len(packed) == 7
        got = unpack_e3m3_7xu32_to_codes(packed)
        assert got == blk, f"Mismatch on uniform code {c}: {got} != {blk}"
        total_wts += 32

    # 10,128 deterministic pseudo-random 32-wt blocks = 324,096 weights
    for _ in range(10128):
        blk = [next_code() for _ in range(32)]
        packed = pack_e3m3_32_to_7xu32(blk)
        got = unpack_e3m3_7xu32_to_codes(packed)
        if got != blk:
            diffs += sum(1 for a, b in zip(got, blk) if a != b)
        total_wts += 32
    assert diffs == 0, f"7xuint32 roundtrip had {diffs} bit diffs across {total_wts} weights"
    assert total_wts >= 324096


def test_tile64_and_rm_bk256_layout_geometry():
    # Tile64 3-subarray: 64x64 tile = 128 groups of 32 wts -> 896 u32 = 3,584 B = 28.0 x 128B CL
    for n_rows, k_cols in (
        (1280, 5120), (512, 5120), (32768, 1280), (8192, 4096), (5120, 8192),
        (2304, 5120), (5120, 2304), (4096, 1280), (25600, 6144),
    ):
        assert n_rows % 64 == 0 and k_cols % 64 == 0 and k_cols % 256 == 0
        # Tile64 exact bytes == n_rows * k_cols * 7 / 8
        t64_bytes = (n_rows // 64) * (k_cols // 64) * 896 * 4
        rm_bytes = n_rows * (k_cols // 32) * 7 * 4
        assert t64_bytes == rm_bytes == (n_rows * k_cols * 7) // 8
        assert (k_cols // 32) * 28 % 224 == 0  # Every row 32 B sector-aligned!


def test_all_sc_0_to_255_and_edge_helper():
    # Verify ALL 128 codes x ALL sc in [0..255] = 32,768 pairs!
    for sc in range(256):
        for code7 in range(128):
            got_f32 = _e3m3_decode_bf16_u16(code7, sc, "f32")
            if sc == 255:
                assert got_f32 == 0x7FC0, f"sc=255 must emit qNaN, got {hex(got_f32)}"
                continue
            val = _e3m3_code_to_unscaled(code7)
            ref_f64 = val * (2.0 ** (sc - 127))
            # Avoid float32 overflow on sc>=251 where true BF16 result is +-Inf
            if abs(ref_f64) >= 3.39e38:
                expected_inf = 0xFF80 if ref_f64 < 0 else 0x7F80
                assert got_f32 == expected_inf, f"sc={sc} code={code7}: expected Inf {hex(expected_inf)}, got {hex(got_f32)}"
                continue
            ref_bf = _f32_to_bf16_u16_rne(float(ref_f64))
            assert got_f32 == ref_bf, f"f32 mismatch sc={sc} code={code7}: got={hex(got_f32)} ref={hex(ref_bf)}"
            # Check no sign-wrap on sc in [244..254]
            if val > 0.0:
                assert (got_f32 & 0x8000) == 0, f"Sign-wrap positive->negative at sc={sc} code={code7}!"
            elif val < 0.0:
                assert (got_f32 & 0x8000) != 0, f"Sign-wrap negative->positive at sc={sc} code={code7}!"

            # Check bf2_fma exact value on [4..250]
            if 4 <= sc <= 250:
                got_bf2 = _e3m3_decode_bf16_u16(code7, sc, "bf2_fma")
                assert _bf16_u16_to_f32(got_bf2) == _bf16_u16_to_f32(ref_bf), (
                    f"bf2_fma value mismatch sc={sc} code={code7}"
                )
            # Check non-FTZ h2_hmul exact value on [108..130]
            if 108 <= sc <= 130:
                got_h2 = _e3m3_decode_bf16_u16(code7, sc, "h2_hmul")
                assert _bf16_u16_to_f32(got_h2) == _bf16_u16_to_f32(ref_bf), (
                    f"h2_hmul value mismatch sc={sc} code={code7}"
                )


def test_0x7f_finite_and_nan_bypass_contract():
    # 0x7F in E3M3 is finite -30.0 (NOT NaN!).
    assert _e3m3_code_to_unscaled(0x7F) == -30.0
    assert _e3m3_decode_bf16_u16(0x7F, 127, "f32") == _f32_to_bf16_u16_rne(-30.0)
    # Packed 7xuint32 containing 0x7F codes triggers E4M3FN byte NaN scanner!
    codes = [0x7F] * 32
    packed_u32 = pack_e3m3_32_to_7xu32(codes)
    packed_bytes = b"".join(struct.pack("<I", w) for w in packed_u32)
    assert e4m3fn_bytes_contain_nan(packed_bytes), (
        "Expected packed E3M3 payload to contain 0x7F/0xFF bytes, proving CPU NaN bypass is mandatory!"
    )
    # Verify C++ exec.mm explicitly validates source pre-quant and bypasses on packed E3M3
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    assert "Deliberately BYPASS mxfp8_bytes_contain_nan on packed.data_u32" in exec_mm
    assert "upload_dense_pair_maybe_e3m3" in exec_mm


def test_rne_refit_beats_naive_s_orig_plus_4():
    # Tile whose max magnitude is 8.0 (E4M3FN byte 0x50) -> ds = ceil(log2(8/30)) = -1 (NOT +4!)
    tile = [0x50] * 1024
    s_orig = 120
    s_e3_refit, q_refit = quant_tile_rne(tile, s_orig)
    assert s_e3_refit == 119, f"Expected refit s_e3=119, got {s_e3_refit}"
    # Exact reconstruction error = 0 with refit s_e3 = 119
    recon_refit = _e3m3_code_to_unscaled(q_refit[0]) * (2.0 ** (s_e3_refit - 127))
    orig_val = _e4m3fn_mag(0x50) * (2.0 ** (s_orig - 127))
    assert recon_refit == orig_val

    # Test with small value 0.0625 (0x20): naive s_orig+4 pushes it below E3M3 min normal, refit keeps precision
    tile_small = [0x50] + [0x20] * 1023
    s_ref, q_ref = quant_tile_rne(tile_small, 120)
    assert s_ref == 119
    assert q_ref[1] != 0


def test_eligibility_295_301_319_200_330_and_cpp_bitmasks():
    cpp = (NATIVE_ROOT / "codecs" / "dense_e3m3_pack.cpp").read_text()

    def parse_mask(name: str) -> set[int]:
        m = re.search(rf"{name}\s*=\s*([^;]+);", cpp)
        assert m, f"Missing {name} in dense_e3m3_pack.cpp"
        return {int(x) for x in re.findall(r"1ULL\s*<<\s*(\d+)", m.group(1))}

    assert parse_mask("kIdxPresentMask") == IDX_PRESENT
    assert parse_mask("kIdxLt65Mask") == IDX_LT65
    assert parse_mask("kEngramPresentMask") == ENGRAM_PRESENT
    assert parse_mask("kShW1Lt65Mask") == SH_W1_LT65
    assert parse_mask("kShW2Lt65Mask") == SH_W2_LT65
    assert parse_mask("kShW3Lt65Mask") == SH_W3_LT65

    total_present = 40 * 8 + len(IDX_PRESENT) + len(ENGRAM_PRESENT)
    assert total_present == 330
    assert len(SH_W1_LT65) + len(SH_W2_LT65) + len(SH_W3_LT65) == 25

    count_295 = total_present - len(ENGRAM_PRESENT) - len(IDX_PRESENT) - 25
    count_301 = total_present - len(ENGRAM_PRESENT) - len(IDX_LT65) - 25
    count_319 = total_present - len(ENGRAM_PRESENT) - len(IDX_PRESENT) - 1
    count_200 = 40 * 5
    assert (count_295, count_301, count_319, count_200, total_present) == (295, 301, 319, 200, 330)


def test_source_wiring_and_fail_closed_invariants():
    pack_h = (NATIVE_ROOT / "codecs" / "dense_e3m3_pack.h").read_text()
    metal = (NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text()
    disp_h = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h").read_text()
    disp_mm = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text()
    build_py = (NATIVE_ROOT / "runtime" / "build_ext.py").read_text()
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()

    # Strictly OFF by default!
    assert "bool enabled = false;" in pack_h
    assert "V41_OPT_IN_UP6_P2_DENSE_E3M3" in disp_mm
    assert "dense_e3m3_pack.cpp" in build_py

    # ABI struct sizes untouched!
    assert "sizeof(P4DenseGemmArgs) == 192" in disp_h
    assert "sizeof(P4DenseGemvArgs) == 128" in disp_h

    # Shader exact bounds, 16x edge fix, and both Tile64 + RM BK_stage=256 kernels present
    assert "sc >= 6u && sc <= 242u" in metal
    assert "pre = 4096.0f;" in metal
    assert "uint(sc + 36u) << 23" in metal
    assert "k_p4_e3m3_audit_all_pairs" in metal
    assert "k_p4_e3m3_t64_dense_bm64_sk1" in metal
    assert "k_p4_e3m3_t64_gemv_b1" in metal
    assert "k_p4_e3m3_rm_dense_bm64_sk1" in metal
    assert "k_p4_e3m3_rm_gemv_n4_4sg_bn" in metal
    assert "raw_stage[3584]" in metal

    # B=1 shared expert E3M3 safety (never feeds E3M3 shared weights to raw P3 E4M3FN kernels!)
    assert "use_p4_e3_shared_b1" in exec_mm
    assert "has_shared_mode=*/use_p4_e3_shared_b1 ? 3u : 2u" in exec_mm

    # Explicitly verify all ObjC++ API symbols & all 4 E3M3 GEMV/reduce Metal kernels (Gate 1b coverage!)
    for sym in ("e3m3_psos_ready", "e3m3_unpack_mode", "encode_dense_op_ex"):
        assert sym in disp_h and sym in disp_mm, f"Missing dispatcher symbol {sym}"
    assert "profile_b1_stages" in exec_mm
    for stage in (
        "gate_plus_p3_b1_40l",
        "calib_j1_gate384_shw13_576_40l",
        "calib_j2_w13_shw2_fn96_40l",
        "calib_j3_w2_160tg_6sg_sink_40l",
    ):
        m = re.search(rf'time_cb\("{stage}".*?\n        \}}\);', exec_mm, flags=re.S)
        assert m is not None, f"Missing {stage} in profile_b1_stages"
        assert "use_p4_e3_shared_b1" in m.group(0)
        assert "use_p4_e3_shared_b1 ? 3u : 2u" in m.group(0)

    for kern in (
        "k_p4_e3m3_t64_gemv_b1_reduce",
        "k_p4_e3m3_rm_gemv_wqb_rope_bn",
        "k_p4_e3m3_rm_gemv_woa_aq_bn",
        "k_p4_e3m3_rm_gemv_shared_w13_swiglu",
    ):
        assert f"kernel void {kern}(" in metal, f"Missing Metal kernel {kern}"
        assert f'"{kern}"' in disp_mm, f"Metal kernel {kern} not loaded in dispatcher"


def test_cpp20_dense_e3m3_pack_portable_cpu():
    """Portable pure-CPU C++20 compile-and-run test (Linux/macOS safe, zero Metal/.so/MLX deps)."""
    import shutil
    import subprocess
    import tempfile

    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "Need clang++ or g++ to compile pure-CPU dense_e3m3_pack.cpp"

    driver = r"""
#include "codecs/dense_e3m3_pack.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace omlx::v41::codecs;

static uint16_t f32_to_bf16_u16_rne(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0xFFu && (u & 0x7FFFFFu)) return 0x7FC0u;
    if (exp == 0xFFu) return uint16_t(u >> 16);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f = 0; std::memcpy(&f, &u, 4); return f;
}
static double code7_val(uint8_t c) {
    int s = (c >> 6) & 1, e = (c >> 3) & 7, m = c & 7;
    double mag = (e == 0) ? (m / 8.0) * 0.25 : (1.0 + m / 8.0) * std::ldexp(1.0, e - 3);
    return s ? -mag : mag;
}

int main() {
    // Policy & env parsing (default strictly OFF!)
    DenseE3m3Policy def = parse_dense_e3m3_policy_from_env();
    assert(!def.enabled);
    assert(dense_e3m3_family_bit(DenseE3m3Family::kWqA) == 1u);
    assert(is_dense_e3m3_layer_family_present(1u, DenseE3m3Family::kEngramWkv));
    assert(!is_dense_e3m3_layer_family_present(0u, DenseE3m3Family::kEngramWkv));
    assert(!is_dense_e3m3_eligible(def, 0u, DenseE3m3Family::kWqA));
    assert(count_dense_e3m3_eligible(DenseE3m3Subset::kDefault295) == 295u);
    assert(count_dense_e3m3_eligible(DenseE3m3Subset::kGe65dB301) == 301u);
    assert(count_dense_e3m3_eligible(DenseE3m3Subset::kExclEngIdxL39ShW2_319) == 319u);
    assert(count_dense_e3m3_eligible(DenseE3m3Subset::kAttnOnly200) == 200u);
    assert(count_dense_e3m3_eligible(DenseE3m3Subset::kAll330) == 330u);

    // 7xuint32 pack / half2 unpack / codes unpack round-trip
    std::mt19937 rng(20261225);
    uint8_t c32[32], out32[32];
    uint32_t u7[7], h2[16];
    for (int i = 0; i < 32; ++i) c32[i] = uint8_t(rng() & 127u);
    pack_e3m3_32_to_7xu32(c32, u7);
    unpack_e3m3_7xu32_to_half2_u32(u7, h2);
    unpack_e3m3_7xu32_to_codes(u7, out32);
    assert(std::memcmp(c32, out32, 32) == 0);

    // Exhaustive sc in [0..255] x all 128 codes + direct low-scale helper
    assert(e3m3_scale_low_to_bf16_u16_exact(0.0f, 0u) == 0u);
    for (int sc = 0; sc <= 255; ++sc) {
        for (int c = 0; c < 128; ++c) {
            uint16_t got_f32 = e3m3_decode_code_sc_to_bf16_u16(uint8_t(c), uint8_t(sc), DenseE3m3UnpackMode::kHalf2ToF32);
            if (sc == 255) { assert(got_f32 == 0x7FC0u); continue; }
            uint16_t ref_bf = f32_to_bf16_u16_rne(float(code7_val(uint8_t(c)) * std::ldexp(1.0, sc - 127)));
            assert(got_f32 == ref_bf);
            if (sc >= 4 && sc <= 250) {
                assert(bf16_to_f32(e3m3_decode_code_sc_to_bf16_u16(uint8_t(c), uint8_t(sc), DenseE3m3UnpackMode::kBf2Fma)) == bf16_to_f32(ref_bf));
            }
            if (sc >= 108 && sc <= 130) {
                assert(bf16_to_f32(e3m3_decode_code_sc_to_bf16_u16(uint8_t(c), uint8_t(sc), DenseE3m3UnpackMode::kHalf2Hmul)) == bf16_to_f32(ref_bf));
            }
        }
    }

    // Tile quantizer NaN-scale sentinel preservation
    std::vector<uint8_t> tile(1024, 0x50u), tile_q(1024, 0u);
    assert(quantize_e4m3fn_tile32_to_e3m3_rne(tile.data(), 255u, tile_q.data()) == 255u);
    assert(quantize_e4m3fn_tile32_to_e3m3_rne(tile.data(), 120u, tile_q.data()) == 119u);

    // Full-matrix pack/unpack for Tile64 and RmBk256 (with num_threads=64 exercising R2 clamp!)
    const uint32_t N = 64u, K = 256u;
    std::vector<uint8_t> w(N * K, 0x50u);
    w[0] = 0xF7u; // -240.0 -> -30.0 (0x7F finite code!)
    std::vector<uint8_t> s2d((N / 32u) * (K / 32u), 120u);
    DenseE3m3Packed pt64, prm;
    std::string err;
    assert(pack_dense_e4m3fn_to_e3m3(w.data(), s2d.data(), N, K, DenseE3m3Layout::kTile64, pt64, &err, 64u));
    assert(pack_dense_e4m3fn_to_e3m3(w.data(), s2d.data(), N, K, DenseE3m3Layout::kRmBk256, prm, &err, 2u));
    assert(pt64.count_0x7f_finite > 0u);
    std::vector<uint8_t> ct, cr;
    assert(unpack_dense_e3m3_to_codes(pt64, ct, &err));
    assert(unpack_dense_e3m3_to_codes(prm, cr, &err));
    assert(ct == cr);
    assert(verify_dense_e3m3_codes_exact(pt64, ct.data()) == 0u);
    assert(verify_dense_e3m3_codes_exact(prm, cr.data()) == 0u);

    // Fail-closed: reject UE8M0 NaN scale (255u) and E4M3FN NaN weight (0x7Fu) pre-quant!
    s2d[3] = 255u;
    assert(!pack_dense_e4m3fn_to_e3m3(w.data(), s2d.data(), N, K, DenseE3m3Layout::kTile64, pt64, &err, 1u));
    s2d[3] = 120u;
    w[17] = 0x7Fu;
    assert(!pack_dense_e4m3fn_to_e3m3(w.data(), s2d.data(), N, K, DenseE3m3Layout::kRmBk256, prm, &err, 1u));
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "driver.cpp"
        exe = Path(td) / "driver"
        src.write_text(driver, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{NATIVE_ROOT}",
                str(src),
                str(NATIVE_ROOT / "codecs" / "dense_e3m3_pack.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        subprocess.run(
            [str(exe)],
            check=True,
            env=dict(os.environ, V41_OPT_IN_UP6_P2_DENSE_E3M3="0"),
        )


def test_r22_audit_real_code_up6_p2_invariants():
    """Covers formal/audit_real_code.py::check_r22_up6_p2_e3m3_invariants (happy + fail-closed paths)."""
    import importlib.util
    import sys
    import tempfile

    audit_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location("audit_real_code", audit_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    check_r22 = mod.check_r22_up6_p2_e3m3_invariants

    # Real repo must pass with 0 findings
    assert check_r22(REPO_ROOT) == []

    # Empty root triggers missing-file fail-closed return
    with tempfile.TemporaryDirectory() as td:
        missing_root = Path(td)
        f_miss = check_r22(missing_root)
        assert len(f_miss) == 5

        # Copy the 5 audited files and break every invariant to prove 100% detection
        rels = (
            "omlx/native/deepseek_v41_metal41/codecs/dense_e3m3_pack.h",
            "omlx/native/deepseek_v41_metal41/codecs/dense_e3m3_pack.cpp",
            "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
            "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
            "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        )
        for rel in rels:
            dst = missing_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("", encoding="utf-8")
        f_broken = check_r22(missing_root)
        assert len(f_broken) >= 15

        # Also cover missing-stage-body branch in profile_b1_stages check
        exec_p = missing_root / rels[4]
        exec_p.write_text(
            'time_cb("gate_plus_p3_b1_40l", []() {\n'
            "        });\n",
            encoding="utf-8",
        )
        f_stage = check_r22(missing_root)
        assert any("gate_plus_p3_b1_40l" in str(x) for x in f_stage)


def test_e3m3_gemv_bf16_uint4_stride_contracts():
    """Guards against 2x BF16 uint4-stride bugs in all 5 E3M3 GEMV kernels."""
    metal = (NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text(encoding="utf-8")

    def _body(name: str) -> str:
        m = re.search(rf"kernel void {re.escape(name)}\b.*?(?=\nkernel void |\Z)", metal, re.S)
        assert m is not None, f"Missing kernel {name}"
        return m.group(0)

    t64 = _body("k_p4_e3m3_t64_gemv_b1")
    assert "const uint ku = (kt * 64u + h_k * 32u) >> 3;" in t64
    assert "(kt * 64u + h_k * 32u) >> 2" not in t64

    n4 = _body("k_p4_e3m3_rm_gemv_n4_4sg_bn")
    assert "X_all + size_t(b) * size_t(P.K_u4 * 2u)" in n4
    assert "X_all + size_t(b) * size_t(P.K_u4)," not in n4

    wqb = _body("k_p4_e3m3_rm_gemv_wqb_rope_bn")
    assert "X_all + size_t(b) * size_t(P.K_u4 * 2u)" in wqb
    assert "X_all + size_t(b) * size_t(P.K_u4)," not in wqb

    woa = _body("k_p4_e3m3_rm_gemv_woa_aq_bn")
    assert "X_all + size_t(b) * 4096u + size_t(grp) * 512u;" in woa
    assert "p4_e3m3_rm_row_dot_b(wr, nullptr, sb, X_grp, 128u, 512u, true, lane, 32u);" in woa
    assert "2048u" not in woa and "256u" not in woa

    sh = _body("k_p4_e3m3_rm_gemv_shared_w13_swiglu")
    assert "X_all + size_t(b) * size_t(P.K_u4 * 2u);" in sh
    assert "X_all + size_t(b) * size_t(P.K_u4);" not in sh
