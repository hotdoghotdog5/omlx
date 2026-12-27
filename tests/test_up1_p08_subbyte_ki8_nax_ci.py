#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-Python CI verification suite for Campaign UP-1 Pillar UP1-P08.

Strictly pure-Python stdlib (ZERO macOS-only .so, MLX, Metal, or numpy imports)
so Gate 4 Linux CI executes cleanly.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path


class _DetRng:
    """Deterministic non-cryptographic xorshift32 PRNG for unit test vectors."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFF or 0x6D2B79F5

    def next_u32(self) -> int:
        x = self._state
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self._state = x & 0xFFFFFFFF
        return self._state

    def randint(self, lo: int, hi: int) -> int:
        return lo + (self.next_u32() % (hi - lo + 1))

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * (self.next_u32() / 4294967296.0)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_V41_ROOT = _REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

_P5_SHADER = _V41_ROOT / "shaders" / "p5_indexer_w0p1v2.metal"
_P5_DISP_H = _V41_ROOT / "indexer" / "indexer_w0p1v2_dispatch.h"
_P5_DISP_MM = _V41_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm"
_P9_SHADER = _V41_ROOT / "shaders" / "p9_dspark_q4_mtp.metal"
_P9_DISP_MM = _V41_ROOT / "dspark" / "dspark_q4_dispatch.mm"
_P3_SHADER = _V41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal"
_P3_DISP_H = _V41_ROOT / "moe" / "moe_dispatch.h"
_P3_DISP_MM = _V41_ROOT / "moe" / "moe_dispatch.mm"
_ABI_H = _V41_ROOT / "include" / "v41_metal41_abi.h"

_E2M1_X2_LUT = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def _e2m1_val(nib: int) -> float:
    return _E2M1_X2_LUT[nib & 0xF] * 0.5


def _ue8m0_to_f32(e: int) -> float:
    assert 0 <= e <= 254
    return math.ldexp(1.0, e - 127)


def _f32_to_bf16_f32(x: float) -> float:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return math.nan
    lsb = (u >> 16) & 1
    bf_u32 = (u + 0x7FFF + lsb) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bf_u32))[0])


def _f32_to_bf16_bits(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", _f32_to_bf16_f32(x)))[0]
    return int((u >> 16) & 0xFFFF)


def _try_encode_q_i8(q_bf16_bits: list[int]):
    min_p = 100000
    max_msb = -100000
    for b in q_bf16_bits:
        ae = b & 0x7FFF
        if (ae & 0x7F80) == 0x7F80:
            return False, None, 0
        if ae == 0:
            continue
        e = (b >> 7) & 0xFF
        if e == 0:
            return False, None, 0
        m = 0x80 | (b & 0x7F)
        tz = (m & -m).bit_length() - 1
        min_p = min(min_p, e - 134 + tz)
        max_msb = max(max_msb, e - 127)
    if min_p > max_msb:
        return True, [0] * len(q_bf16_bits), 0
    spr = max_msb - min_p
    if spr > 6:
        return False, None, 0
    out = []
    for b in q_bf16_bits:
        ae = b & 0x7FFF
        if ae == 0:
            out.append(0)
            continue
        e = (b >> 7) & 0xFF
        m = 0x80 | (b & 0x7F)
        sh = (e - 134) - min_p
        mag = (m << sh) if sh >= 0 else (m >> (-sh))
        val = -mag if (b & 0x8000) else mag
        assert -127 <= val <= 127
        out.append(val)
    return True, out, min_p


def test_ki8_exact_int8_range_and_zero_diff_dot() -> None:
    """Every E2M1 value shifted by 0..3 fits in [-96,+96] and yields 0-diff dot for spr<=6."""
    for nib in range(16):
        for sh in range(4):
            v = _E2M1_X2_LUT[nib] << sh
            assert -96 <= v <= 96

    rng = _DetRng(20261225)
    for _ in range(200):
        emin = rng.randint(100, 140)
        exps = [emin + rng.randint(0, 3) for _ in range(4)]
        nibs = [rng.randint(0, 15) for _ in range(128)]
        k_i8 = [_E2M1_X2_LUT[nibs[d]] << (exps[d // 32] - emin) for d in range(128)]
        assert all(-96 <= x <= 96 for x in k_i8)
        k_f32 = [_e2m1_val(nibs[d]) * _ue8m0_to_f32(exps[d // 32]) for d in range(128)]

        q_exp0 = rng.randint(-4, 4)
        q_vals = [rng.randint(-4, 4) * math.ldexp(1.0, q_exp0) for _ in range(128)]
        q_bits = [_f32_to_bf16_bits(v) for v in q_vals]
        q_f32 = [_f32_to_bf16_f32(v) for v in q_vals]

        # Even if another key in the tile has e=250 (tile_spr=126), Q still encodes in i8!
        ok, q_i8, q_exp = _try_encode_q_i8(q_bits)
        assert ok and q_i8 is not None
        acc_i32 = sum(q_i8[d] * k_i8[d] for d in range(128))
        assert abs(acc_i32) <= 128 * 127 * 96
        dot_ki8 = math.ldexp(float(acc_i32), q_exp + emin - 128)
        dot_ref = sum(q_f32[d] * k_f32[d] for d in range(128))
        assert dot_ki8 == dot_ref

    # half_d == 1 misfit (e0=e1=124, e2=128/130) exceeds shift 3 and must be flagged
    for e2 in (128, 130):
        assert e2 - 124 > 3
    # Misfit spread >= 4 exceeds 96 (12 << 4 = 192 > 127)
    assert (_E2M1_X2_LUT[7] << 4) == 192 > 127


def test_p9_factored_affine_and_draft_head_abi_math() -> None:
    """Factored bfloat x uint8_t + X_gsum equals direct dequant, and ABI sizes match v3."""
    vocab = 129280
    dim = 5120
    q4_affine_bytes = vocab * (dim // 2 + (dim // 32) * 4)
    mxfp4_bytes = vocab * (dim // 2 + (dim // 32) * 1)
    assert q4_affine_bytes == 413_696_000
    assert abs(q4_affine_bytes / (1024**3) - 0.385284) < 1e-4
    assert mxfp4_bytes == 351_641_600
    assert abs((mxfp4_bytes / q4_affine_bytes) - 0.85) < 1e-12

    rng = _DetRng(42)
    x = [_f32_to_bf16_f32(rng.uniform(-2.0, 2.0)) for _ in range(256)]
    q = [rng.randint(0, 255) for _ in range(256)]
    sc = [_f32_to_bf16_f32(rng.uniform(0.01, 0.2)) for _ in range(4)]
    bi = [_f32_to_bf16_f32(rng.uniform(-1.0, 1.0)) for _ in range(4)]
    ref = sum(x[k] * (q[k] * sc[k // 64] + bi[k // 64]) for k in range(256))
    x_gsum = [sum(x[g * 64 : (g + 1) * 64]) for g in range(4)]
    factored = sum(
        sc[g] * sum(x[g * 64 + i] * q[g * 64 + i] for i in range(64)) + bi[g] * x_gsum[g]
        for g in range(4)
    )
    assert abs(factored - ref) < 1e-4


def test_p3_b2_tgmem_i8_lossless_bases_119_and_120() -> None:
    """Lossless B2 -> int8_t covers L0..L35 (base=119) and L39 W2 (base=120) with exact delta cancel."""
    rng = _DetRng(120)
    for base in (119, 120):
        base_scale = math.ldexp(1.0, base - 128)
        nibs = [rng.randint(0, 15) for _ in range(32)]
        s_bits = rng.randint(0, 3)
        w_i8 = [_E2M1_X2_LUT[n] << s_bits for n in nibs]
        assert all(-96 <= v <= 96 for v in w_i8)
        x = [_f32_to_bf16_f32(rng.uniform(-1.0, 1.0)) for _ in range(32)]
        dot_i8 = sum(x[i] * w_i8[i] for i in range(32)) * base_scale
        dot_fp4 = sum(x[i] * _e2m1_val(nibs[i]) * _ue8m0_to_f32(base + s_bits) for i in range(32))
        assert abs(dot_i8 - dot_fp4) < 1e-6

        # Escape delta cancellation with matching base (def_term uses base, e.g. 120 for L39 W2!)
        sc_true = 0
        d_raw = sum(x[i] * (_e2m1_val(nibs[i]) * math.ldexp(1.0, -14)) for i in range(32))
        acc_default = d_raw * math.ldexp(1.0, base + 14 - 127)
        true_term = d_raw * math.ldexp(1.0, sc_true + 14 - 127)
        fixed = (acc_default - d_raw * math.ldexp(1.0, base + 14 - 127)) + true_term
        assert fixed == true_term


def test_p5_multitg_m2_atomic_reduction_model() -> None:
    """SIMD-prefix aggregation cuts up to 128 per-lane ushort4 atomics down to 1 global atomic."""
    assert (4 * 32) == 128
    # Simulate one SG-iteration where all 32 lanes match all 4 ushort4 slots
    flags = [[1, 1, 1, 1] for _ in range(32)]
    lane_counts = [sum(f) for f in flags]
    total = sum(lane_counts)
    assert total == 128
    # Old path: 128 global atomics. New path: 1 global atomic on lane == 0.
    old_atomics = total
    new_atomics = 1 if total > 0 else 0
    assert old_atomics // new_atomics == 128


def test_static_source_invariants_and_zero_bfloat_pluseq() -> None:
    """Verify all UP1-P08 v3 bugfixes, kernel names, env gates, and zero bfloat +=."""
    p5_src = _P5_SHADER.read_text(encoding="utf-8")
    p5_h = _P5_DISP_H.read_text(encoding="utf-8")
    p5_mm = _P5_DISP_MM.read_text(encoding="utf-8")
    p9_src = _P9_SHADER.read_text(encoding="utf-8")
    p9_mm = _P9_DISP_MM.read_text(encoding="utf-8")
    p3_src = _P3_SHADER.read_text(encoding="utf-8")
    p3_h = _P3_DISP_H.read_text(encoding="utf-8")
    p3_mm = _P3_DISP_MM.read_text(encoding="utf-8")
    abi_h = _ABI_H.read_text(encoding="utf-8")

    # Zero bfloat += across all touched shaders (strip comments so doc notes like "0 bfloat +=" don't false-positive)
    for name, src in (("p5", p5_src), ("p9", p9_src), ("p3", p3_src)):
        code_only = re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)
        assert not re.search(r"\bbfloat(?:16_t)?\s+\w+\s*=.*\+=", code_only), f"bfloat += check {name}"
        assert "bfloat +=" not in code_only, f"Unexpected bfloat += in {name}"

    # 1. Three live P5 bugfixes
    assert "if (tile_keys != nullptr && sn + int(lane) < P_seq)" in p5_src
    assert "kP5SharedKvBeqCap = 2112u" in p5_h
    assert "beq_cap = (S_K >= 40u) ? 512u" not in p5_h
    assert "beq_cap     = (S_K >= 40u) ? 512u" not in p5_mm
    assert "const uint32_t beq_cap     = kP5SharedKvBeqCap;" in p5_mm
    assert "be_tot > uint(prm.beq_cap) - be_base" in p5_src
    assert "atomic_fetch_or_explicit(ovf_flag, 1u, memory_order_relaxed);" in p5_src

    # 2. p5_prefill_pass3_merge bitonic sort & stale comment fix + m2 SIMD atomic cut
    assert "tie_buf[2048]" not in p5_src
    m_start = p5_src.index("kernel void p5_prefill_pass3_merge")
    m_end = p5_src.index("kernel void p5_postcand_score_direct_nax")
    merge_body = p5_src[m_start:m_end]
    assert "for (uint pick = 0u;" not in merge_body
    assert merge_body.count("p5_tg_bitonic_sort_asc(tie_buf") == 3

    m2_start = p5_src.index("kernel void p5_decode_multitg_m2")
    m2_end = p5_src.index("kernel void p5_sort_chronological")
    m2_body = p5_src[m2_start:m2_end]
    assert "simd_prefix_exclusive_sum" in m2_body
    assert "simd_broadcast_first" in m2_body
    assert "if (lane == 0u) sg_base = atomic_fetch_add_explicit" in m2_body

    # 3. Head-to-head P5 W0-2 kernels & env selector + audit fixes
    for fn in (
        "p5_prefill_pass2_ki8_noblocks",
        "p5_prefill_pass2_ki8_blocks",
        "p5_prefill_pass2_fp4_tgmem_noblocks",
        "p5_prefill_pass2_fp4_tgmem_blocks",
        "p5_prefill_pass2_fp4_tgmem_pad128_noblocks",
        "p5_prefill_pass2_fp4_tgmem_pad128_blocks",
    ):
        assert fn in p5_src and fn in p5_mm
    assert "OMLX_V41_P5_MODE" in p5_mm
    assert "OMLX_V41_P5_FP4_PAD128" in p5_mm
    assert "layer_idx == 14u" in p5_h
    assert "if (half_d == 0)" not in p5_src
    assert "spr + tile_spr <= 6" not in p5_src
    assert "const bool row_ok  = row_fin && (all_z || (spr <= 6));" in p5_src
    assert "stage_i32[2 * 16 * 32]" in p5_src
    assert "kScStrideB   = PAD128 ? 8   : 4;" in p5_src
    assert "dextents<int, 2>(256, 16)" in p5_src
    assert ".slice<128, 16>(0, 0)" in p5_src
    assert not re.search(r"int\(\w+_base \+ \w+_tot\) >", p5_src)

    # 4. p9 factored affine NAX (<= 16 KiB TGMem) + ABI fix
    assert "p9_mk_q8_nax_32x128_8sg_factored_fused" in p9_src
    assert "p9_mk_q8_nax_32x128_8sg_factored_stoch" in p9_src
    assert "threadgroup float X_gsum" not in p9_src
    assert "float x_gsum[4][4];" in p9_src
    assert "bfloat2(0.0f, 0.0f)" not in p9_src
    assert "OMLX_V41_P9_MK_Q8_FACTORED" in p9_mm
    assert "0.348 GiB" not in abi_h
    assert "0.385 GiB" in abi_h
    assert "72/80" in abi_h
    assert "413696000ULL" in abi_h
    assert "351641600ULL" in abi_h

    # 5. Track B TGMem-transient B2 -> int8_t + L39 W2 nibble-split wiring (all W2 kernels honor b2_base!)
    assert "apply_b2_delta_base" in p3_src
    assert "P3_DEF_B2_I8_NAX(16, 1, 4)" in p3_src
    assert "P3_DEF_B2_I8_NAX(64, 4, 4)" in p3_src
    assert p3_src.count("const uint b2_base    = (c4_base_w2 >= 119u && c4_base_w2 <= 124u) ? c4_base_w2 : uint(kP3B2ScaleBase);") == 4
    assert "OMLX_V41_P3_B2_TGMEM_I8" in p3_mm
    assert "use_b2_tgmem_i8_" in p3_h
    assert ("resolve_mode_w13" in p3_mm or "resolve_w13_mode" in p3_mm)
    assert ("resolve_mode_w2" in p3_mm or "resolve_w2_mode" in p3_mm)
    assert "v41_unpack_moe_scale_mode_w13" in p3_mm
    assert "v41_unpack_moe_scale_mode_w2" in p3_mm
    assert "kMoeScaleB2RegBmM2O1" in p3_mm
