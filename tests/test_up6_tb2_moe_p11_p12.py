"""Pure-CPU, Linux proof-fleet-safe tests for UP-6 Track B Opt-In Pillar UP6-TB2:
  - P11-7b (--opt-in-moe-p11-7b): BK=256 7xuint4 (112 B/row), 57-CL B2 super-tile (7,296 B),
    simd_shuffle(kP11_lut, q/r) vs constant half2[128] LUT, spare codes 121..127.
  - Zero-Stitch 60-CL Split-Plane P12-11b (--opt-in-moe-p12-11b-mid): 7,680 B exact,
    1 CL scales + 4 CLs raw 4-bit FP4 leftovers + 55 CLs (40*11 uint4) 11-bit triplets,
    odd/even sign-alternated 12-level codebook (>= 23.4 dB SQNR).
  - PO-D2-5: minimal (c * 1821u) >> 18u (/144), (c * 683u) >> 13u (/12), (c * 187u) >> 11u (/11),
    0/2,048 fails, 0 <= d2, d1, d0 <= 11, and spare-code OOB guards (c >= 121, c >= 1728).
  - Track B STRICTLY OFF-by-default invariant across Python, C++, ObjC++, and Metal 4.1.

Zero MLX, zero Metal/GPU, zero macOS-only imports, zero third-party deps (stdlib only).
"""

from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
ABI_H = NATIVE_DIR / "include/v41_metal41_abi.h"
C4_PACK_H = NATIVE_DIR / "moe/moe_c4_b2_pack.h"
TB2_PACK_H = NATIVE_DIR / "moe/moe_tb2_pack.h"
TB2_PACK_CPP = NATIVE_DIR / "moe/moe_tb2_pack.cpp"
MOE_DISP_H = NATIVE_DIR / "moe/moe_dispatch.h"
MOE_DISP_MM = NATIVE_DIR / "moe/moe_dispatch.mm"
P3_METAL = NATIVE_DIR / "shaders/p3_moe_c4_b2_nax.metal"
FWD_H = NATIVE_DIR / "runtime/v41_integrated_forward.h"
EXEC_MM = NATIVE_DIR / "runtime/v41_integrated_model_exec.mm"
ENGINE_PY = REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py"

# OCP E2M1 canonical 15 values (nibble 8 maps to 0.0)
FP4_E2M1 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
CANON_15_NIBS = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)
P11_CB = (-6.0, -4.0, -2.426, -1.162, -0.5, 0.0, 0.5, 1.162, 2.426, 4.0, 6.0)
P11_SPARES = ((-3.0, -3.0), (-3.0, 3.0), (3.0, 3.0), (3.0, -3.0), (-3.0, 2.0), (-2.0, -3.0), (-2.0, 3.0))
P12_ASYM_CB = (-6.0, -4.0, -3.0, -1.8184, -1.0, -0.1865, 0.5, 1.0, 1.8182, 3.0, 4.0, 6.0)

# Measured real-1214 L15.w2 E2M1 frequency profile (6 experts [0,64,128,192,256,320],
# symmetrized over +/- pairs; matches RT2-D2 w04: P12-11b base 23.1409 dB -> 60-CL split-plane 23.4212 dB).
L15_W2_E2M1_HIST = {
    0: 0.116802,  #  0.0
    1: 0.069510,  # +0.5
    2: 0.101926,  # +1.0
    3: 0.048760,  # +1.5
    4: 0.085439,  # +2.0
    5: 0.063382,  # +3.0
    6: 0.051598,  # +4.0
    7: 0.020986,  # +6.0
    9: 0.069510,  # -0.5
    10: 0.101926, # -1.0
    11: 0.048760, # -1.5
    12: 0.085439, # -2.0
    13: 0.063382, # -3.0
    14: 0.051598, # -4.0
    15: 0.020986, # -6.0
}


def _f32_to_f16_bits(val: float) -> int:
    return int(struct.unpack("<H", struct.pack("<e", val))[0])


def _p12_level(d: int, is_odd: bool) -> float:
    return -P12_ASYM_CB[11 - d] if is_odd else P12_ASYM_CB[d]


def _quantize_p12(v: float, is_odd: bool) -> int:
    best_i = 0
    best_d = abs(v - _p12_level(0, is_odd))
    for i in range(1, 12):
        d = abs(v - _p12_level(i, is_odd))
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _quantize_p11(v: float) -> int:
    best_i = 0
    best_d = abs(v - P11_CB[0])
    for i in range(1, 11):
        d = abs(v - P11_CB[i])
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def _write_bits_lsb(buf: bytearray, bit_pos: int, val: int, nbits: int) -> None:
    rem = nbits
    bp = bit_pos
    v = val
    while rem > 0:
        idx = bp >> 3
        off = bp & 7
        take = min(rem, 8 - off)
        mask = (1 << take) - 1
        buf[idx] = (buf[idx] & ~(mask << off)) | ((v & mask) << off)
        v >>= take
        bp += take
        rem -= take


def _read_bits_lsb(buf: bytes | bytearray, bit_pos: int, nbits: int) -> int:
    out = 0
    done = 0
    bp = bit_pos
    while done < nbits:
        idx = bp >> 3
        off = bp & 7
        take = min(nbits - done, 8 - off)
        mask = (1 << take) - 1
        out |= ((buf[idx] >> off) & mask) << done
        bp += take
        done += take
    return out


def test_po_d2_5_magic_mul_exhaustive_and_oob_guards() -> None:
    # 1. Confirm buggy Stage-1 (c * 456) >> 16 fails 16/1,728 codes starting at c=575
    bad_456 = [c for c in range(1728) if ((c * 456) >> 16) != (c // 144)]
    assert len(bad_456) == 16
    assert bad_456[0] == 575 and bad_456[-1] == 1727

    # 2. Verify minimal (c * 1821) >> 18 has 0/2,048 fails (first_fail == 3311)
    assert all(((c * 1821) >> 18) == (c // 144) for c in range(2048))
    assert ((3311 * 1821) >> 18) != (3311 // 144)

    # 3. Verify minimal (c * 683) >> 13 and alt (c * 2731) >> 15 for /12 (0/2,048 fails)
    assert all(((c * 683) >> 13) == (c // 12) for c in range(2048))
    assert ((2051 * 683) >> 13) != (2051 // 12)
    assert all(((c * 2731) >> 15) == (c // 12) for c in range(2048))

    # 4. Verify (c * 187) >> 11 for /11 (0/121 fails, first_fail == 230)
    assert all(((c * 187) >> 11) == (c // 11) for c in range(121))
    assert ((230 * 187) >> 11) != (230 // 11)

    # 5. Exhaustive bijections + strict digit bounds 0 <= d2,d1,d0 <= 11 and 0 <= q,r <= 10
    for a in range(11):
        for b in range(11):
            c = a * 11 + b
            q = (c * 187) >> 11
            r = c - q * 11
            assert (q, r) == (a, b)
            assert 0 <= q <= 10 and 0 <= r <= 10

    for a in range(12):
        for b in range(12):
            for d in range(12):
                c = a * 144 + b * 12 + d
                d2 = (c * 1821) >> 18
                rem = c - d2 * 144
                d1 = (rem * 683) >> 13
                d0 = rem - d1 * 12
                assert (d2, d1, d0) == (a, b, d)
                assert 0 <= d2 <= 11 and 0 <= d1 <= 11 and 0 <= d0 <= 11
                # Cascaded minimal /12 -> /12 cross-check
                q1 = (c * 683) >> 13
                cd0 = c - q1 * 12
                cd2 = (q1 * 683) >> 13
                cd1 = q1 - cd2 * 12
                assert (cd2, cd1, cd0) == (a, b, d)

    # 6. Mandatory spare-code OOB triggers: c >= 121 -> q == 11; c >= 1728 -> d2 in {12, 13, 14}
    for c in range(121, 128):
        assert ((c * 187) >> 11) == 11
    for c in range(1728, 2048):
        d2 = (c * 1821) >> 18
        assert 12 <= d2 <= 14


def test_p11_7b_layout_lut_hex_and_footprint() -> None:
    # Exact BK=256 = 7 x uint4 = 112 B; 57-CL super-tile = 7,296 B exact
    assert 7 * 16 == 112 and 112 % 16 == 0
    assert 128 + 64 * 112 == 7296 and 7296 == 57 * 128

    # All-B2 40L footprint exact reconciliation (-33.974 GB = -31.641 GiB = -12.308%)
    total_wts = 40 * 384 * (3 * 2304 * 5120)
    total_g32 = total_wts // 32
    b2_bytes = 40 * 384 * 17971200
    p11_bytes = (total_g32 // 512) * 7296
    saved = b2_bytes - p11_bytes
    assert round(saved / 1e9, 3) == 33.974
    assert round(saved / (1024 ** 3), 3) == 31.641
    assert round(saved / b2_bytes * 100.0, 3) == 12.308

    # Parse BOTH kTb2P11PairH2Bits[128] (MSL) and kP11PairH2Bits[128] (C++) and verify bit-exact match
    src = TB2_PACK_H.read_text(encoding="utf-8")
    tables = re.findall(r"PairH2Bits\[128\]\s*=\s*\{([^}]+)\}", src)
    assert len(tables) == 2
    expected: list[int] = []
    for a in range(11):
        for b in range(11):
            expected.append(_f32_to_f16_bits(P11_CB[a]) | (_f32_to_f16_bits(P11_CB[b]) << 16))
    for sa, sb in P11_SPARES:
        expected.append(_f32_to_f16_bits(sa) | (_f32_to_f16_bits(sb) << 16))
    assert len(expected) == 128
    for tbl_text in tables:
        got = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]+)u", tbl_text)]
        assert len(got) == 128
        assert got == expected

    # Round-trip 1 BK=256 (112 B) pack/unpack & check cross-u32 straddle handling
    nibs = [(i * 7 + 3) % 15 for i in range(256)]
    nibs = [8 if v == 8 else v for v in nibs]
    buf = bytearray(112)
    for p in range(128):
        n0, n1 = nibs[p * 2], nibs[p * 2 + 1]
        v0, v1 = FP4_E2M1[n0], FP4_E2M1[n1]
        if (v0, v1) in P11_SPARES:
            c = 121 + P11_SPARES.index((v0, v1))
        else:
            c = _quantize_p11(v0) * 11 + _quantize_p11(v1)
        _write_bits_lsb(buf, p * 7, c, 7)

    # Verify cross-u32 count inside 112 B = 24/128 (18.75%)
    cross_u32 = sum(1 for p in range(128) if (p * 7) // 32 != (p * 7 + 6) // 32)
    assert cross_u32 == 24

    for p in range(128):
        c = _read_bits_lsb(buf, p * 7, 7)
        if c >= 121:
            got_pair = P11_SPARES[c - 121]
            assert got_pair == (FP4_E2M1[nibs[p * 2]], FP4_E2M1[nibs[p * 2 + 1]])
        else:
            q = (c * 187) >> 11
            r = c - q * 11
            assert 0 <= q <= 10 and 0 <= r <= 10
            assert P11_CB[q] == P11_CB[_quantize_p11(FP4_E2M1[nibs[p * 2]])]
            assert P11_CB[r] == P11_CB[_quantize_p11(FP4_E2M1[nibs[p * 2 + 1]])]


def test_p12_11b_zero_stitch_60cl_exact_layout_footprint_and_sqnr() -> None:
    # Exact Zero-Stitch 60-CL Split-Plane layout:
    #   Plane 0: 1 CL (128 B) B2 scales
    #   Plane 1: 4 CLs (512 B = 32 uint4) raw exact 4-bit FP4 leftovers (2/g32: w30, w31)
    #   Plane 2: 55 CLs (7,040 B = 40 * 11 uint4) 5,120 x 11-bit triplets (10/g32: w0..w29)
    #   Total = 7,680 B = 60 CLs EXACT, all planes 16 B aligned!
    scale_b, lv_b, trip_b = 128, 512, 7040
    assert lv_b == 32 * 16 == 4 * 128
    assert trip_b == 40 * 11 * 16 == 55 * 128
    assert scale_b + lv_b + trip_b == 7680 == 60 * 128
    assert scale_b % 16 == 0 and (scale_b + lv_b) % 16 == 0 and 7680 % 16 == 0

    # Max bit position in triplet plane for r_slot=63, t=79 stays strictly in-bounds (<= 7,040 B)
    max_bit_pos = 63 * 880 + 79 * 11
    assert max_bit_pos + 11 == trip_b * 8
    assert max_bit_pos // 32 == 1759 and (max_bit_pos % 32) == 21

    # Exact 40L & mid-W13 (L4..L35) DRAM/RAM savings
    total_g32 = (40 * 384 * (3 * 2304 * 5120)) // 32
    mid_w13_g32 = (32 * 384 * (2 * 2304 * 5120)) // 32
    b2_40l = 40 * 384 * 17971200
    saved_40l = total_g32 * 1.25  # 16.00 - 14.75 B/g32
    saved_mid = mid_w13_g32 * 1.25
    assert round(saved_40l / 1e9, 3) == 21.234
    assert round(saved_40l / (1024 ** 3), 3) == 19.775
    assert round(saved_40l / b2_40l * 100.0, 3) == 7.692
    assert round(saved_mid / 1e9, 3) == 11.325
    assert round(saved_mid / b2_40l * 100.0, 3) == 4.103

    # Exact Zero-Stitch 60-CL pack/unpack round-trip over a full 64-row x 256-wt super-tile
    st = bytearray(7680)
    scales_in = bytes([(i * 13) & 0xFF for i in range(128)])
    st[0:128] = scales_in
    orig_nibs = [[CANON_15_NIBS[(r * 37 + k * 11) % 15] for k in range(256)] for r in range(64)]

    for r in range(64):
        for g in range(8):
            g_nibs = orig_nibs[r][g * 32 : (g + 1) * 32]
            # Plane 1: exact raw 4-bit FP4 leftovers (w30, w31)
            st[128 + r * 8 + g] = (g_nibs[30] & 0xF) | ((g_nibs[31] & 0xF) << 4)
            # Plane 2: 10 x 11-bit triplets (w0..w29)
            for t in range(10):
                w0 = t * 3
                d2 = _quantize_p12(FP4_E2M1[g_nibs[w0 + 0]], ((w0 + 0) & 1) != 0)
                d1 = _quantize_p12(FP4_E2M1[g_nibs[w0 + 1]], ((w0 + 1) & 1) != 0)
                d0 = _quantize_p12(FP4_E2M1[g_nibs[w0 + 2]], ((w0 + 2) & 1) != 0)
                code = d2 * 144 + d1 * 12 + d0
                assert 0 <= code < 1728
                _write_bits_lsb(st, 640 * 8 + r * 880 + (g * 10 + t) * 11, code, 11)

    # Verify unpack recovers exact w30/w31 and exact quantized w0..w29
    assert bytes(st[0:128]) == scales_in
    for r in range(64):
        for g in range(8):
            lv = st[128 + r * 8 + g]
            assert (lv & 0xF) == orig_nibs[r][g * 32 + 30]
            assert ((lv >> 4) & 0xF) == orig_nibs[r][g * 32 + 31]
            for t in range(10):
                c = _read_bits_lsb(st, 640 * 8 + r * 880 + (g * 10 + t) * 11, 11)
                assert c < 1728
                d2 = (c * 1821) >> 18
                rem = c - d2 * 144
                d1 = (rem * 683) >> 13
                d0 = rem - d1 * 12
                w0 = t * 3
                assert 0 <= d2 <= 11 and 0 <= d1 <= 11 and 0 <= d0 <= 11
                assert _p12_level(d2, ((w0 + 0) & 1) != 0) == _p12_level(
                    _quantize_p12(FP4_E2M1[orig_nibs[r][g * 32 + w0 + 0]], ((w0 + 0) & 1) != 0),
                    ((w0 + 0) & 1) != 0,
                )
                assert _p12_level(d1, ((w0 + 1) & 1) != 0) == _p12_level(
                    _quantize_p12(FP4_E2M1[orig_nibs[r][g * 32 + w0 + 1]], ((w0 + 1) & 1) != 0),
                    ((w0 + 1) & 1) != 0,
                )
                assert _p12_level(d0, ((w0 + 2) & 1) != 0) == _p12_level(
                    _quantize_p12(FP4_E2M1[orig_nibs[r][g * 32 + w0 + 2]], ((w0 + 2) & 1) != 0),
                    ((w0 + 2) & 1) != 0,
                )

    # Verify Zero-Stitch 60-CL Split-Plane SQNR >= 23.4 dB on odd/even sign-alternated codebook
    # (30/32 weights quantized via odd/even asymmetric 12-level codebook + 2/32 exact raw FP4 leftovers)
    total_w = sum(L15_W2_E2M1_HIST.values())
    var = sum((p / total_w) * (FP4_E2M1[n] ** 2) for n, p in L15_W2_E2M1_HIST.items())
    mse_even = sum(
        (p / total_w) * ((FP4_E2M1[n] - _p12_level(_quantize_p12(FP4_E2M1[n], False), False)) ** 2)
        for n, p in L15_W2_E2M1_HIST.items()
    )
    mse_odd = sum(
        (p / total_w) * ((FP4_E2M1[n] - _p12_level(_quantize_p12(FP4_E2M1[n], True), True)) ** 2)
        for n, p in L15_W2_E2M1_HIST.items()
    )
    mse_trip = 0.5 * (mse_even + mse_odd)
    mse_60cl = (30.0 / 32.0) * mse_trip + (2.0 / 32.0) * 0.0
    sqnr_60cl_db = -10.0 * math.log10(mse_60cl / var)
    assert sqnr_60cl_db >= 23.4, f"Expected >= 23.4 dB, got {sqnr_60cl_db:.3f} dB"

    # Also verify exact 0.0 DC bias of the odd/even sign-alternated codebook!
    mean_even = sum(
        (p / total_w) * _p12_level(_quantize_p12(FP4_E2M1[n], False), False)
        for n, p in L15_W2_E2M1_HIST.items()
    )
    mean_odd = sum(
        (p / total_w) * _p12_level(_quantize_p12(FP4_E2M1[n], True), True)
        for n, p in L15_W2_E2M1_HIST.items()
    )
    assert abs(0.5 * (mean_even + mean_odd)) < 1e-12


def test_track_b_off_by_default_and_shader_contracts() -> None:
    # 1. Verify ABI structs remain strictly unchanged (0 B growth vs np-v3/abi-base 7b475418)
    abi_text = ABI_H.read_text(encoding="utf-8")
    assert "kMoeScaleP11_7b" in abi_text and "= 4u" in abi_text
    assert "kMoeScaleP12_11b" in abi_text and "= 5u" in abi_text
    assert "sizeof(LayerWeightPtrs) == 512" in abi_text

    c4_text = C4_PACK_H.read_text(encoding="utf-8")
    assert "sizeof(P3MoeDispatchArgs) == 192" in c4_text
    assert "sizeof(P3B1DispatchArgs) == 192" in c4_text
    assert "kP3FlagTb2P11H2Lut" in c4_text
    assert "kP3FlagTb2P12MidW13" in c4_text

    # 2. Verify C++ / ObjC++ default strictly OFF
    fwd_text = FWD_H.read_text(encoding="utf-8")
    assert "bool     opt_in_moe_p11_7b = false;" in fwd_text
    assert "bool     opt_in_moe_p11_h2_lut = false;" in fwd_text
    assert "bool     opt_in_moe_p12_11b_mid = false;" in fwd_text

    disp_h = MOE_DISP_H.read_text(encoding="utf-8")
    assert "tb2_p11_7b_enabled_      = false;" in disp_h
    assert "tb2_p11_h2_lut_enabled_  = false;" in disp_h
    assert "tb2_p12_11b_mid_enabled_ = false;" in disp_h

    # 3. Verify Metal 4.1 shader has BOTH simd_shuffle AND constant half2[128], uses 1821u>>18u,
    #    NEVER uses buggy 456u>>16u, and enforces spare-code OOB guards!
    msl = P3_METAL.read_text(encoding="utf-8")
    assert "simd_shuffle(lut_p11_scalar, q)" in msl
    assert "simd_shuffle(lut_p11_scalar, r)" in msl
    assert "kTb2P11PairH2Bits[c & 127u]" in msl
    assert "kTb2Div144MinMult" in msl and "kTb2Div144MinShift" in msl
    assert "kTb2Div12MinMult" in msl and "kTb2Div12MinShift" in msl
    assert "c < kTb2P11ValidPairs" in msl
    assert "c < kTb2P12ValidTriplets" in msl
    msl_code_only = "\n".join(line.split("//", 1)[0] for line in msl.splitlines())
    assert "456u" not in msl_code_only
    assert "p3_b1_w13_tb2_p11_shuffle" in msl
    assert "p3_b1_w13_tb2_p11_h2lut" in msl
    assert "p3_b1_w2_tb2_p11_shuffle_6sg_160tg" in msl
    assert "p3_b1_w2_tb2_p11_h2lut_6sg_160tg" in msl
    assert "p3_b1_w13_tb2_p12_60cl" in msl
    assert "p3_b1_w2_tb2_p12_60cl_6sg_160tg" in msl

    # 5. Verify ALL 6 MR4 + ALL 6 B=1 TB2 Metal kernels exist and ZERO divergent simd_shuffle in escape helpers
    for kern in (
        "p3_b1_w13_tb2_p11_shuffle",
        "p3_b1_w13_tb2_p11_h2lut",
        "p3_b1_w2_tb2_p11_shuffle_6sg_160tg",
        "p3_b1_w2_tb2_p11_h2lut_6sg_160tg",
        "p3_b1_w13_tb2_p12_60cl",
        "p3_b1_w2_tb2_p12_60cl_6sg_160tg",
        "p3_w13_mr4_tb2_p11_shuffle",
        "p3_w13_mr4_tb2_p11_h2lut",
        "p3_w13_mr4_tb2_p12_60cl",
        "p3_w2_mr4_tb2_p11_shuffle",
        "p3_w2_mr4_tb2_p11_h2lut",
        "p3_w2_mr4_tb2_p12_60cl",
    ):
        assert f"kernel void {kern}" in msl, f"Missing Metal kernel {kern}"

    for esc_fn in ("tb2_p11_dot_single_g32_esc", "tb2_p12_dot_single_g32_esc"):
        m = re.search(rf"static\s+inline\s+float\s+{esc_fn}\s*\([^)]*\)\s*\{{", msl_code_only)
        assert m is not None, f"Missing escape helper {esc_fn}"
        pos = m.end()
        depth = 1
        while pos < len(msl_code_only) and depth > 0:
            if msl_code_only[pos] == "{":
                depth += 1
            elif msl_code_only[pos] == "}":
                depth -= 1
            pos += 1
        assert "simd_shuffle" not in msl_code_only[m.end():pos], (
            f"P0 divergent simd_shuffle UB detected in {esc_fn}!"
        )

    # 6. Verify ALL C++ / ObjC++ TB2 symbols (Gate 1b cpp_objcxx mapping) & no std::abort()
    disp_mm = MOE_DISP_MM.read_text(encoding="utf-8")
    assert "std::abort" not in disp_mm
    for sym in (
        "encode_b1",
        "encode_b1_routed_fused_add",
        "encode_b1_w13_only",
        "encode_b1_w2_160tg_6sg_fused_add",
        "pso_b1_w13_tb2_p11_",
        "pso_b1_w2_tb2_p11_160_",
        "pso_b1_w13_tb2_p12_",
        "pso_b1_w2_tb2_p12_160_",
        "v41_p3_tb2_verify_po_d2_5",
    ):
        assert sym in disp_mm, f"Missing symbol {sym} in moe_dispatch.mm"

    tb2_h_text = TB2_PACK_H.read_text(encoding="utf-8")
    for h_sym in (
        "tb2_is_mid_w13_layer",
        "tb2_p11_is_spare",
        "tb2_p12_is_spare",
        "tb2_p11_unpack_pair_guarded",
        "tb2_p12_unpack_triplet_guarded",
        "tb2_p12_unpack_triplet_cascaded_guarded",
        "w13_p11_7b_packed_bytes",
        "w2_p11_7b_packed_bytes",
        "w13_p12_60cl_packed_bytes",
        "w2_p12_60cl_packed_bytes",
    ):
        assert h_sym in tb2_h_text, f"Missing helper {h_sym} in moe_tb2_pack.h"

    tb2_cpp_text = TB2_PACK_CPP.read_text(encoding="utf-8")
    for c_sym in (
        "verify_po_d2_5_exhaustive",
        "build_default_p12_spare_triplets",
        "pack_p11_7b_g32",
        "unpack_p11_7b_g32",
        "pack_p11_7b_bk256",
        "unpack_p11_7b_bk256",
        "pack_w13_p11_7b",
        "pack_w2_p11_7b",
        "unpack_w13_p11_7b_unscaled",
        "unpack_w2_p11_7b_unscaled",
        "pack_p12_60cl_supertile",
        "unpack_p12_60cl_supertile_unscaled",
        "pack_w13_p12_60cl",
        "pack_w2_p12_60cl",
        "unpack_w13_p12_60cl_unscaled",
        "unpack_w2_p12_60cl_unscaled",
    ):
        assert c_sym in tb2_cpp_text, f"Missing function {c_sym} in moe_tb2_pack.cpp"

    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    assert "pack_w13_p11_7b" in exec_mm and "pack_w13_p12_60cl" in exec_mm
    assert "opt_in_moe_p11_7b && opt_in_moe_p12_11b_mid" in exec_mm
    assert "OMLX_OPT_IN_MOE_P11_7B" not in exec_mm

    # 7. Import real metal41_engine module (zero mlx/native deps at import time!) to hit 100% Python diff coverage
    import importlib.util
    import sys
    import types

    import pytest

    pkg_stub = types.ModuleType("omlx.patches.deepseek_v41.engram")
    pkg_stub.__dict__["engram_ram_promote_enabled"] = lambda: True
    spec = importlib.util.spec_from_file_location(
        "omlx.patches.deepseek_v41.metal41_engine", ENGINE_PY
    )
    assert spec is not None and spec.loader is not None
    eng_mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("omlx.patches.deepseek_v41.engram", pkg_stub)
    prev_mod = sys.modules.get("omlx.patches.deepseek_v41.metal41_engine")
    sys.modules["omlx.patches.deepseek_v41.metal41_engine"] = eng_mod
    try:
        spec.loader.exec_module(eng_mod)
        assert eng_mod.TB2_CLI_FLAGS == ("--opt-in-moe-p11-7b", "--opt-in-moe-p12-11b-mid")

        # Save and properly restore env vars (including pre-existing values!)
        env_keys = ("OMLX_OPT_IN_MOE_P11_7B", "OMLX_OPT_IN_MOE_P12_11B_MID", "OMLX_OPT_IN_MOE_P11_H2_LUT")
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            for k in env_keys:
                os.environ.pop(k, None)
            assert eng_mod.opt_in_moe_p11_7b_enabled() is False
            assert eng_mod.opt_in_moe_p12_11b_mid_enabled() is False
            assert eng_mod.opt_in_moe_p11_h2_lut_enabled() is False
            assert eng_mod.parse_tb2_opt_in_flags([]) == {
                "opt_in_moe_p11_7b": False,
                "opt_in_moe_p12_11b_mid": False,
                "opt_in_moe_p11_h2_lut": False,
            }
            assert eng_mod.parse_tb2_opt_in_flags(["--opt-in-moe-p11-7b"])["opt_in_moe_p11_7b"] is True
            assert eng_mod.parse_tb2_opt_in_flags(["--opt-in-moe-p12-11b-mid"])["opt_in_moe_p12_11b_mid"] is True
            assert eng_mod.parse_tb2_opt_in_flags(["--opt-in-moe-p11-h2-lut"])["opt_in_moe_p11_h2_lut"] is True

            os.environ["OMLX_OPT_IN_MOE_P11_7B"] = "1"
            os.environ["OMLX_OPT_IN_MOE_P12_11B_MID"] = "true"
            os.environ["OMLX_OPT_IN_MOE_P11_H2_LUT"] = "on"
            assert eng_mod.opt_in_moe_p11_7b_enabled() is True
            assert eng_mod.opt_in_moe_p12_11b_mid_enabled() is True
            assert eng_mod.opt_in_moe_p11_h2_lut_enabled() is True
            for k in env_keys:
                os.environ.pop(k, None)

            # Exercise load_checkpoint_option_a directly with a mocked _integrated object (no GPU/mlx!)
            calls: list[tuple[object, ...]] = []

            class _FakeIntegrated:
                def is_ready(self) -> bool:
                    return True

                def load_checkpoint_option_a(self, *args: object) -> dict[str, object]:
                    calls.append(args)
                    return {"ok": True, "layers_loaded": 40}

            eng = eng_mod.DeepSeekV41Metal41Engine.__new__(eng_mod.DeepSeekV41Metal41Engine)
            eng._integrated = _FakeIntegrated()
            eng._engram_posture = "disk_stream"

            mock_model_dir = "mock_model_dir"
            # Default OFF (explicit False, False, False; zero os.environ mutation!)
            r0 = eng.load_checkpoint_option_a(
                mock_model_dir,
                promote_engram_to_ram=True,
                load_dspark_mtp=False,
            )
            assert r0["opt_in_moe_p11_7b"] is False
            assert r0["opt_in_moe_p12_11b_mid"] is False
            assert r0["opt_in_moe_p11_h2_lut"] is False
            assert calls[-1] == (mock_model_dir, True, 40, False, False, False, False)
            assert all(k not in os.environ for k in env_keys)

            # Explicit P11-7b + half2 LUT
            r1 = eng.load_checkpoint_option_a(
                mock_model_dir,
                promote_engram_to_ram=True,
                load_dspark_mtp=False,
                opt_in_moe_p11_7b=True,
                opt_in_moe_p11_h2_lut=True,
            )
            assert r1["opt_in_moe_p11_7b"] is True
            assert r1["opt_in_moe_p11_h2_lut"] is True
            assert calls[-1] == (mock_model_dir, True, 40, False, True, False, True)
            assert all(k not in os.environ for k in env_keys)

            # Explicit P12-11b mid-W13
            r2 = eng.load_checkpoint_option_a(
                mock_model_dir,
                promote_engram_to_ram=True,
                load_dspark_mtp=False,
                opt_in_moe_p12_11b_mid=True,
            )
            assert r2["opt_in_moe_p12_11b_mid"] is True
            assert calls[-1] == (mock_model_dir, True, 40, False, False, True, False)

            # Mutual exclusion rejected loudly!
            with pytest.raises(ValueError, match="mutually exclusive"):
                eng.load_checkpoint_option_a(
                    mock_model_dir,
                    promote_engram_to_ram=True,
                    load_dspark_mtp=False,
                    opt_in_moe_p11_7b=True,
                    opt_in_moe_p12_11b_mid=True,
                )
        finally:
            for k, prev in saved_env.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev
    finally:
        if prev_mod is None:
            sys.modules.pop("omlx.patches.deepseek_v41.metal41_engine", None)
        else:
            sys.modules["omlx.patches.deepseek_v41.metal41_engine"] = prev_mod


def test_formal_r22_up6_tb2_safety_and_mutations(tmp_path: Path) -> None:
    """Exercise 100% of formal/audit_real_code.py::check_r22_up6_tb2_safety branches."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "formal.audit_real_code", REPO_ROOT / "formal/audit_real_code.py"
    )
    assert spec is not None and spec.loader is not None
    audit = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["formal.audit_real_code"] = audit
    spec.loader.exec_module(audit)

    # 1. Clean repo passes with 0 findings
    assert audit.check_r22_up6_tb2_safety(REPO_ROOT) == []

    # 2. Mirror minimal file tree in tmp_path to exercise every negative branch
    rels = (
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.h",
        "omlx/native/deepseek_v41_metal41/moe/moe_tb2_pack.h",
        "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal",
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.mm",
    )
    for rel in rels:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

    assert audit.check_r22_up6_tb2_safety(tmp_path) == []

    def _mutate_check(rel: str, old: str, new: str, *, replace_all: bool = False) -> None:
        p = tmp_path / rel
        orig = p.read_text(encoding="utf-8")
        assert old in orig
        mutated = orig.replace(old, new) if replace_all else orig.replace(old, new, 1)
        p.write_text(mutated, encoding="utf-8")
        try:
            findings = audit.check_r22_up6_tb2_safety(tmp_path)
            assert any(f.rule == "R22_UP6_TB2_SAFETY" for f in findings), f"Missed {old!r}"
        finally:
            p.write_text(orig, encoding="utf-8")

    _mutate_check(rels[0], "bool     opt_in_moe_p11_7b = false;", "bool     opt_in_moe_p11_7b = true;")
    _mutate_check(rels[1], "tb2_p11_7b_enabled_      = false;", "tb2_p11_7b_enabled_      = true;")
    _mutate_check(rels[2], "kTb2Div144MinMult      = 1821u", "kTb2Div144MinMult      = 456u")
    _mutate_check(rels[3], "const uint d2 = (safe_c * kTb2Div144MinMult) >> sh144;", "const uint d2 = (safe_c * 456u) >> 16u;")
    _mutate_check(rels[3], "c < kTb2P11ValidPairs", "true /* stripped */", replace_all=True)
    _mutate_check(rels[3], "const float v0 = kTb2P12AsymScalarLut[idx0];", "const float v0 = simd_shuffle(kTb2P12AsymScalarLut[0], idx0);")
    _mutate_check(rels[4], "refusing invalid dispatch\\n\",\n            B, M_slots);\n        return;", "refusing invalid dispatch\\n\",\n            B, M_slots);\n        std::abort();")
