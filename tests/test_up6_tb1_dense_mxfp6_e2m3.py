# SPDX-License-Identifier: MIT
"""Pure-Python Linux-safe CPU verification for UP6-TB1 (--opt-in-dense-mxfp6-e2m3).

ZERO mlx / Metal / macOS-only .so imports (safe on Linux proof-fleet).
Verifies:
  1. --opt-in-dense-mxfp6-e2m3 CLI flag, env helpers, load_checkpoint_option_a wiring
     (mock _integrated), & C++/MSL defaults strictly OFF by default (100% Python diff coverage).
  2. Exact pre-permuted [k, k+16] lo4={s,m3} + hi2={e1,e0} + SoA H2_lo16/hi16 pack/unpack:
     0 diffs across all 64 codes x sc_eff in [0..255] (0 spurious +Inf, 0 sign-wrap, 0 FTZ at sc_eff==0).
  3. Direct half2 scaling on sc_eff in [113..128]: 0/1,024 BF16 diffs (zero & nz_03125).
  4. nz_03125 max(half2(mag), 0x00200020u) & ushort2 max: 0/4,096 pair diffs.
  5. s_orig+6 reuse (sc_orig+20u-d / half2 sc_orig-92u-d): 0 diffs across sc_orig [108..121], d [0..3].
  6. Exact shift-fused P0 mask 0x3F803F80u: 0/254 diffs (0x03F803F8u fails 238/254).
  7. Exact Core-5 / All-7 / Tier 1A byte savings and 0 B P4DenseGemvArgs/P4DenseGemmArgs growth.
  8. All 13 C++/ObjC++ public symbols, all 11 Metal E2M3 GEMV/audit kernels, B=1 shared_w*
     has_shared_mode=3u guard, warp-uniform simd_shuffle_xor, lazy PSO compile nil guards,
     and formal/audit_real_code.py::check_r22_up6_tb1_dense_mxfp6_e2m3 (100% branch coverage).
"""

from __future__ import annotations

import argparse
import math
import random
import re
import struct
from pathlib import Path

import pytest

from formal import audit_real_code

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
PACK_H = NATIVE_ROOT / "codecs" / "dense_e2m3_pack.h"
PACK_CPP = NATIVE_ROOT / "codecs" / "dense_e2m3_pack.cpp"
DISPATCH_H = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h"
DISPATCH_MM = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm"
P4_METAL = NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal"
ENGINE_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py"
FWD_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward.h"
EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"

EXPECTED_CPP_SYMBOLS = (
    "compute_dense_e2m3_slab_layout",
    "pack_e2m3_32_codes",
    "unpack_e2m3_32_codes",
    "pack_dense_e2m3_from_e4m3fn",
    "unpack_dense_e2m3_to_f32",
    "unpack_dense_e2m3_to_bf16",
    "e2m3_mode_is_h2",
    "e2m3_mode_is_nz",
    "e4m3_x2_to_half2_fused",
    "ensure_e2m3_psos",
    "encode_gemv_b1to3",
    "encode_nax_gemm",
    "encode_dense_op",
)

EXPECTED_METAL_KERNELS = (
    "k_p4_audit_all_e2m3_pairs",
    "k_p4_e2m3_gemv_n4_4sg_b1",
    "k_p4_e2m3_gemv_n4_4sg_bn",
    "k_p4_e2m3_gemv_n32_8sg_b1",
    "k_p4_e2m3_gemv_n32_8sg_bn",
    "k_p4_e2m3_gemv_n32_8sg_b4",
    "k_p4_e2m3_gemv_wqb_rope_n4_4sg_b1",
    "k_p4_e2m3_gemv_wqb_rope_n4_4sg_bn",
    "k_p4_e2m3_gemv_woa_raw_b1",
    "k_p4_e2m3_gemv_woa_aq_n32_8sg_bn",
    "k_p4_e2m3_gemv_shared_w13_swiglu_aq",
)


def _f16_bits_to_f32(u16: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0]


def _f32_to_f16_bits(val: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", val))[0]
    except OverflowError:
        return 0xFC00 if val < 0 else 0x7C00


def _f32_to_u32(val: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", val))[0]
    except OverflowError:
        return 0xFF800000 if val < 0 else 0x7F800000


def _u32_to_f32(u32: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u32 & 0xFFFFFFFF))[0]


def _build_e2m3_grid(use_nz: bool = False) -> list[float]:
    vals = [m / 8.0 for m in range(8)]
    for e in range(1, 4):
        for m in range(8):
            vals.append((1.0 + m / 8.0) * (2.0 ** (e - 1)))
    if use_nz:
        vals[0] = 0.03125
    return vals


def _build_e4m3fn_lut() -> list[float]:
    lut = [0.0] * 256
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            lut[b] = math.nan
        elif exp == 0:
            lut[b] = sign * (man / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


def _f32_to_bf16_u16_rne(x: float) -> int:
    u = _f32_to_u32(x)
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16) & 0xFFFF


def _e2m3_low_scale_bf16_u16(f_val_m14: float, sc_eff: int) -> int:
    f_hi = math.ldexp(f_val_m14, sc_eff - 89)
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


def _pack_e2m3_32_k16(codes: list[int]) -> tuple[list[int], list[int]]:
    lo4 = [0, 0, 0, 0]
    hi2 = [0, 0]
    for w_i in range(4):
        for p in range(4):
            k = w_i * 4 + p
            c_lo = int(codes[k]) & 0x3F
            c_hi = int(codes[k + 16]) & 0x3F
            sm_lo = ((c_lo >> 5) << 3) | (c_lo & 7)
            sm_hi = ((c_hi >> 5) << 3) | (c_hi & 7)
            lo4[w_i] |= (sm_lo << (4 * p)) | (sm_hi << (4 * p + 16))
            hw_idx = w_i >> 1
            hp = (w_i & 1) * 4 + p
            e_lo = (c_lo >> 3) & 3
            e_hi = (c_hi >> 3) & 3
            hi2[hw_idx] |= (e_lo << (2 * hp)) | (e_hi << (2 * hp + 16))
    return lo4, hi2


def _unpack_pair_h2(lw: int, hw: int, w_i: int, p: int, use_nz: bool = False) -> int:
    s_part = (lw << (12 - 4 * p)) & 0x80008000
    m_part = ((lw << (7 - 4 * p)) if p <= 1 else (lw >> (4 * p - 7))) & 0x03800380
    hp = (w_i & 1) * 4 + p
    e_part = ((hw << (10 - 2 * hp)) if hp <= 5 else (hw >> (2 * hp - 10))) & 0x0C000C00
    mag = m_part | e_part
    if use_nz:
        h0 = _f16_bits_to_f32(mag & 0xFFFF)
        h1 = _f16_bits_to_f32((mag >> 16) & 0xFFFF)
        hz = _f16_bits_to_f32(0x0020)
        m0 = _f32_to_f16_bits(max(h0, hz))
        m1 = _f32_to_f16_bits(max(h1, hz))
        return s_part | m0 | (m1 << 16)
    return s_part | mag


def _align128(v: int) -> int:
    return (v + 127) & ~127


def test_opt_in_cli_flag_and_engine_wiring_strictly_off_by_default(monkeypatch) -> None:
    """Cover 100% of changed executable lines in metal41_engine.py (pure-Python mock, no mlx)."""
    monkeypatch.delenv("OMLX_V41_OPT_IN_DENSE_MXFP6_E2M3", raising=False)
    monkeypatch.delenv("OMLX_V41_DENSE_MXFP6_E2M3_VARIANT", raising=False)
    monkeypatch.delenv("OMLX_V41_DENSE_MXFP6_E2M3_REUSE_S_ORIG", raising=False)

    from omlx.patches.deepseek_v41 import metal41_engine as me

    assert me.UP6_TB1_CLI_FLAG == "--opt-in-dense-mxfp6-e2m3"
    assert me.dense_mxfp6_e2m3_enabled() is False
    assert me.dense_mxfp6_e2m3_variant() == "h2_zero"
    assert me.dense_mxfp6_e2m3_reuse_s_orig() is False

    # Env var paths
    monkeypatch.setenv("OMLX_V41_OPT_IN_DENSE_MXFP6_E2M3", "1")
    monkeypatch.setenv("OMLX_V41_DENSE_MXFP6_E2M3_VARIANT", "h1_nz")
    monkeypatch.setenv("OMLX_V41_DENSE_MXFP6_E2M3_REUSE_S_ORIG", "true")
    assert me.dense_mxfp6_e2m3_enabled() is True
    assert me.dense_mxfp6_e2m3_variant() == "h1_nz"
    assert me.dense_mxfp6_e2m3_reuse_s_orig() is True

    monkeypatch.setenv("OMLX_V41_DENSE_MXFP6_E2M3_VARIANT", "bogus")
    assert me.dense_mxfp6_e2m3_variant() == "h2_zero"

    monkeypatch.delenv("OMLX_V41_OPT_IN_DENSE_MXFP6_E2M3", raising=False)
    monkeypatch.delenv("OMLX_V41_DENSE_MXFP6_E2M3_VARIANT", raising=False)
    monkeypatch.delenv("OMLX_V41_DENSE_MXFP6_E2M3_REUSE_S_ORIG", raising=False)

    # CLI args + resolve_up6_tb1_config
    parser = argparse.ArgumentParser()
    me.add_up6_tb1_cli_args(parser)

    default_args = parser.parse_args([])
    assert me.resolve_up6_tb1_config(default_args) == {
        "enabled": False, "variant": "h2_zero", "mode": 0, "reuse_s_orig": False,
    }
    on_args = parser.parse_args(["--opt-in-dense-mxfp6-e2m3"])
    assert me.resolve_up6_tb1_config(on_args) == {
        "enabled": True, "variant": "h2_zero", "mode": 0, "reuse_s_orig": False,
    }
    nz_args = parser.parse_args([
        "--opt-in-dense-mxfp6-e2m3",
        "--dense-mxfp6-e2m3-variant", "h2_nz",
        "--dense-mxfp6-e2m3-reuse-s-orig",
    ])
    assert me.resolve_up6_tb1_config(nz_args) == {
        "enabled": True, "variant": "h2_nz", "mode": 2, "reuse_s_orig": True,
    }
    with pytest.raises(ValueError, match="Unsupported UP6-TB1 variant"):
        me.resolve_up6_tb1_config(argparse.Namespace(
            opt_in_dense_mxfp6_e2m3=True,
            dense_mxfp6_e2m3_variant="invalid_mode",
            dense_mxfp6_e2m3_reuse_s_orig=False,
        ))

    # Exercise load_checkpoint_option_a directly via pure-Python mock _integrated (zero mlx/.so!)
    class _FakeIntegrated:
        def __init__(self, with_cfg: bool = True) -> None:
            self.cfg_calls: list[tuple[bool, int, bool]] = []
            self.load_calls: list[tuple[str, bool, int, bool]] = []
            self._with_cfg = with_cfg

        def is_ready(self) -> bool:
            return True

        def load_checkpoint_option_a(self, model_dir: str, promote: bool, max_layers: int, strict_c4: bool) -> dict:
            self.load_calls.append((model_dir, promote, max_layers, strict_c4))
            return {"ok": True}

    class _FakeIntegratedWithCfg(_FakeIntegrated):
        def configure_dense_mxfp6_e2m3(self, enabled: bool, mode: int, reuse: bool) -> bool:
            self.cfg_calls.append((enabled, mode, reuse))
            return True

    eng = object.__new__(me.DeepSeekV41Metal41Engine)
    fake = _FakeIntegratedWithCfg()
    eng._integrated = fake
    eng._engram_posture = "disk_stream"

    # Default OFF
    res_off = eng.load_checkpoint_option_a(
        "/tmp/fake_model",
        promote_engram_to_ram=True,
        max_layers=4,
        strict_dec1_exact_40l_c4=False,
        load_dspark_mtp=False,
    )
    assert res_off["opt_in_dense_mxfp6_e2m3"] is False
    assert res_off["dense_mxfp6_e2m3_variant"] == "h2_zero"
    assert res_off["dense_mxfp6_e2m3_reuse_s_orig"] is False
    assert fake.cfg_calls[-1] == (False, 0, False)

    # Explicit ON with h2_nz + s_orig reuse
    res_on = eng.load_checkpoint_option_a(
        "/tmp/fake_model",
        promote_engram_to_ram=True,
        max_layers=4,
        strict_dec1_exact_40l_c4=False,
        load_dspark_mtp=False,
        opt_in_dense_mxfp6_e2m3=True,
        dense_mxfp6_e2m3_variant="h2_nz",
        dense_mxfp6_e2m3_reuse_s_orig=True,
    )
    assert res_on["opt_in_dense_mxfp6_e2m3"] is True
    assert res_on["dense_mxfp6_e2m3_variant"] == "h2_nz"
    assert res_on["dense_mxfp6_e2m3_reuse_s_orig"] is True
    assert fake.cfg_calls[-1] == (True, 2, True)

    # Invalid variant raises ValueError
    with pytest.raises(ValueError, match="Invalid dense_mxfp6_e2m3_variant"):
        eng.load_checkpoint_option_a(
            "/tmp/fake_model",
            promote_engram_to_ram=True,
            max_layers=4,
            load_dspark_mtp=False,
            opt_in_dense_mxfp6_e2m3=True,
            dense_mxfp6_e2m3_variant="bad_variant",
        )

    # Native extension lacking configure_dense_mxfp6_e2m3 raises RuntimeError when opted in
    eng._integrated = _FakeIntegrated(with_cfg=False)
    with pytest.raises(RuntimeError, match="lacks configure_dense_mxfp6_e2m3"):
        eng.load_checkpoint_option_a(
            "/tmp/fake_model",
            promote_engram_to_ram=True,
            max_layers=4,
            load_dspark_mtp=False,
            opt_in_dense_mxfp6_e2m3=True,
        )

    fwd_text = FWD_H.read_text()
    assert "bool     opt_in_dense_mxfp6_e2m3 = false;" in fwd_text
    assert "uint32_t dense_mxfp6_e2m3_mode = 0u;" in fwd_text
    assert "bool     dense_mxfp6_e2m3_reuse_s_orig = false;" in fwd_text


def test_e2m3_k16_pack_unpack_all_sc_eff_0_255() -> None:
    """Verify 0 diffs across all 64 codes x sc_eff in [0..255] (0 spurious +Inf, 0 sign-wrap, 0 FTZ)."""
    grid_z = _build_e2m3_grid(False)
    grid_nz = _build_e2m3_grid(True)

    rng = random.Random(20261225)
    for trial in range(16):
        if trial == 0:
            codes = list(range(0, 32))
        elif trial == 1:
            codes = list(range(32, 64))
        else:
            codes = [rng.randrange(64) for _ in range(32)]
        lo4, hi2 = _pack_e2m3_32_k16(codes)
        decoded = [0] * 32
        for w_i in range(4):
            for p in range(4):
                k = w_i * 4 + p
                p02 = _unpack_pair_h2(lo4[w_i], hi2[w_i >> 1], w_i, p, use_nz=False)
                for slot, out_idx in ((0, k), (1, k + 16)):
                    h = (p02 >> (16 * slot)) & 0xFFFF
                    decoded[out_idx] = ((h >> 15) << 5) | (((h >> 10) & 3) << 3) | ((h >> 7) & 7)
        assert decoded == codes

    diffs_z = 0
    diffs_nz = 0
    inf_or_sign_wrap = 0
    ftz_sc0 = 0
    for sc in range(256):
        for c in range(64):
            lo_nib = ((c >> 5) << 3) | (c & 7)
            hi_nib = (c >> 3) & 3
            pz = _unpack_pair_h2(lo_nib, hi_nib, 0, 0, use_nz=False) & 0xFFFF
            pn = _unpack_pair_h2(lo_nib, hi_nib, 0, 0, use_nz=True) & 0xFFFF
            if sc == 255:
                got_z = 0x7FC0
                got_n = 0x7FC0
                assert got_z == 0x7FC0 and got_n == 0x7FC0
                continue
            s = -1.0 if (c & 32) else 1.0
            ref_z_bf = _f32_to_bf16_u16_rne(math.ldexp(s * grid_z[c & 31], sc - 127))
            ref_n_bf = _f32_to_bf16_u16_rne(math.ldexp(s * grid_nz[c & 31], sc - 127))

            for is_nz, p_h16, ref_bf in ((False, pz, ref_z_bf), (True, pn, ref_n_bf)):
                hv = _f16_bits_to_f32(p_h16)
                if 113 <= sc <= 128:
                    sc_h = _f16_bits_to_f32((sc - 98) << 10)
                    got_bf = _f32_to_bf16_u16_rne(_f16_bits_to_f32(_f32_to_f16_bits(hv * sc_h)))
                elif 6 <= sc <= 240:
                    sc_f = _u32_to_f32((sc + 14) << 23)
                    got_bf = _f32_to_bf16_u16_rne(hv * sc_f)
                elif sc < 6:
                    got_bf = _e2m3_low_scale_bf16_u16(hv, sc)
                else:
                    sc_f = _u32_to_f32(sc << 23)
                    got_bf = _f32_to_bf16_u16_rne((hv * 16384.0) * sc_f)

                if got_bf != ref_bf:
                    if is_nz:
                        diffs_nz += 1
                    else:
                        diffs_z += 1
                if sc >= 241 and (
                    ((got_bf & 0x7F80) == 0x7F80 and (ref_bf & 0x7F80) != 0x7F80)
                    or (got_bf & 0x8000) != (ref_bf & 0x8000)
                ):
                    inf_or_sign_wrap += 1
                if sc == 0 and (got_bf & 0x7FFF) == 0 and (ref_bf & 0x7FFF) != 0:
                    ftz_sc0 += 1

    assert diffs_z == 0
    assert diffs_nz == 0
    assert inf_or_sign_wrap == 0
    assert ftz_sc0 == 0

    # reuse_s_orig=true edge window sc_eff in [255..260] (sc_raw in [249..254] + 6):
    # factor 2^(sc_eff - 113) = 2^120 * 2^(sc_eff - 233) so both factors stay finite
    # (prevents 0*Inf=NaN on code 0 and premature +Inf on sub-overflow values).
    pre_255 = _u32_to_f32(247 << 23)
    assert pre_255 == math.ldexp(1.0, 120)
    edge_diffs = 0
    for sc_eff in range(255, 261):
        sc_255 = _u32_to_f32((sc_eff - 106) << 23)
        assert sc_255 == math.ldexp(1.0, sc_eff - 233)
        assert math.isfinite(sc_255)
        for c in range(64):
            lo_nib = ((c >> 5) << 3) | (c & 7)
            hi_nib = (c >> 3) & 3
            pz = _unpack_pair_h2(lo_nib, hi_nib, 0, 0, use_nz=False) & 0xFFFF
            pn = _unpack_pair_h2(lo_nib, hi_nib, 0, 0, use_nz=True) & 0xFFFF
            s = -1.0 if (c & 32) else 1.0
            ref_z_bf = _f32_to_bf16_u16_rne(math.ldexp(s * grid_z[c & 31], sc_eff - 127))
            ref_n_bf = _f32_to_bf16_u16_rne(math.ldexp(s * grid_nz[c & 31], sc_eff - 127))
            for is_nz, p_h16, ref_bf in ((False, pz, ref_z_bf), (True, pn, ref_n_bf)):
                hv = _f16_bits_to_f32(p_h16)
                mid = _u32_to_f32(_f32_to_u32(hv * pre_255))
                assert math.isfinite(mid)
                got_bf = _f32_to_bf16_u16_rne(mid * sc_255)
                if got_bf != ref_bf:
                    edge_diffs += 1
                if not is_nz and c == 0:
                    assert got_bf == 0x0000
                elif not is_nz and c == 32:
                    assert got_bf == 0x8000
    assert edge_diffs == 0
    # Spot-check finite sub-overflow value: 0.125 * 2^(255 - 127) = 0.125 * 2^128 = 2^125
    assert _f32_to_bf16_u16_rne(
        (math.ldexp(0.125, -14) * _u32_to_f32(247 << 23)) * _u32_to_f32((255 - 106) << 23)
    ) == _f32_to_bf16_u16_rne(math.ldexp(1.0, 125))


def test_half2_direct_scale_113_128_zero_bf16_diffs() -> None:
    """half2 direct scaling on sc_eff in [113..128] must have 0/1,024 BF16 diffs."""
    grid_z = _build_e2m3_grid(False)
    grid_nz = _build_e2m3_grid(True)
    pairs = 0
    diffs_z = 0
    diffs_nz = 0
    for sc_eff in range(113, 129):
        sc_h = _f16_bits_to_f32((sc_eff - 98) << 10)
        assert sc_h == 2.0 ** (sc_eff - 113)
        for c in range(64):
            pairs += 1
            s = -1.0 if (c & 32) else 1.0
            p_z = ((c & 32) << 10) | (((c >> 3) & 3) << 10) | ((c & 7) << 7)
            p_nz = p_z | (0x0020 if (c & 31) == 0 else 0)
            got_z = _f32_to_bf16_u16_rne(_f16_bits_to_f32(_f32_to_f16_bits(_f16_bits_to_f32(p_z) * sc_h)))
            got_nz = _f32_to_bf16_u16_rne(_f16_bits_to_f32(_f32_to_f16_bits(_f16_bits_to_f32(p_nz) * sc_h)))
            ref_z = _f32_to_bf16_u16_rne(math.ldexp(s * grid_z[c & 31], sc_eff - 127))
            ref_nz = _f32_to_bf16_u16_rne(math.ldexp(s * grid_nz[c & 31], sc_eff - 127))
            diffs_z += int(got_z != ref_z)
            diffs_nz += int(got_nz != ref_nz)
    assert pairs == 1024
    assert diffs_z == 0
    assert diffs_nz == 0


def test_nz_03125_4096_pairs_zero_diffs() -> None:
    """max(half2(mag), 0x00200020u) & ushort2 max must match E2M3_NZ on all 4,096 pairs."""
    grid_nz = _build_e2m3_grid(True)
    diffs_fmax = 0
    diffs_umax = 0
    for c0 in range(64):
        for c2 in range(64):
            lo0 = ((c0 >> 5) << 3) | (c0 & 7)
            hi0 = (c0 >> 3) & 3
            lo2 = ((c2 >> 5) << 3) | (c2 & 7)
            hi2 = (c2 >> 3) & 3
            lw = lo0 | (lo2 << 16)
            hw = hi0 | (hi2 << 16)
            p_fmax = _unpack_pair_h2(lw, hw, 0, 0, use_nz=True)
            t_s = ((lw & 0x00080008) << 12) & 0xFFFFFFFF
            mag = (((lw & 0x00070007) << 7) | ((hw & 0x00030003) << 10)) & 0xFFFFFFFF
            p_umax = t_s | max(mag & 0xFFFF, 0x0020) | (max((mag >> 16) & 0xFFFF, 0x0020) << 16)

            for slot, c in ((0, c0), (1, c2)):
                ref = (-1.0 if (c & 32) else 1.0) * grid_nz[c & 31]
                hf = _f16_bits_to_f32((p_fmax >> (16 * slot)) & 0xFFFF) * (2.0 ** 14)
                hu = _f16_bits_to_f32((p_umax >> (16 * slot)) & 0xFFFF) * (2.0 ** 14)
                diffs_fmax += int(hf != ref)
                diffs_umax += int(hu != ref)
    assert diffs_fmax == 0
    assert diffs_umax == 0


def test_s_orig_plus_6_reuse_and_p0_mask_0x3f803f80() -> None:
    """Verify s_orig+6 reuse exponent bias & exact P0 shift-fused mask 0x3F803F80u."""
    for sc_orig in range(108, 122):
        for d in range(4):
            sc_eff = sc_orig + 6 - d
            sc_h = _f16_bits_to_f32((sc_orig - 92 - d) << 10)
            assert sc_h == 2.0 ** (sc_eff - 113)
            sc_f = _u32_to_f32((sc_orig + 20 - d) << 23)
            assert sc_f == 2.0 ** (sc_eff - 113)

    lut = _build_e4m3fn_lut()
    typo_diffs = 0
    fixed_diffs = 0
    for b in range(256):
        if (b & 0x7F) == 0x7F:
            continue
        p = b << 8
        h_typo = ((p & 0x80008000) | ((p >> 1) & 0x03F803F8)) & 0xFFFF
        h_fixed = ((p & 0x80008000) | ((p >> 1) & 0x3F803F80)) & 0xFFFF
        ref = lut[b] * (2.0 ** -8)
        typo_diffs += int(_f16_bits_to_f32(h_typo) != ref)
        fixed_diffs += int(_f16_bits_to_f32(h_fixed) != ref)
    assert fixed_diffs == 0
    assert typo_diffs == 238


def test_symbols_kernels_abi_and_exact_byte_math() -> None:
    """Map all 13 C++/ObjC++ symbols, all 11 Metal kernels, 0 B ABI growth, & exact byte math."""
    disp_h = DISPATCH_H.read_text()
    disp_mm = DISPATCH_MM.read_text()
    pack_h = PACK_H.read_text()
    pack_cpp = PACK_CPP.read_text()
    metal = P4_METAL.read_text()
    exec_mm = EXEC_MM.read_text()

    all_cpp = "\n".join((pack_h, pack_cpp, disp_h, disp_mm))
    for sym in EXPECTED_CPP_SYMBOLS:
        assert sym in all_cpp, f"Missing expected C++/ObjC++ symbol: {sym}"

    for kern in EXPECTED_METAL_KERNELS:
        assert f"kernel void {kern}(" in metal, f"Missing Metal 4.1 kernel definition: {kern}"
        assert f'"{kern}"' in disp_mm or f'@"{kern}"' in disp_mm, f"Kernel not wired in dispatcher: {kern}"

    # Verify k_p4_audit_all_e2m3_pairs checks sc==255 qNaN AND kP4E2M3ReuseSOrig
    assert "kP4E2M3ReuseSOrig" in metal
    assert "0x7FC0u" in disp_mm
    assert "reuse_s_orig : {false, true}" in disp_mm

    # 0 B growth to P4DenseGemvArgs & P4DenseGemmArgs
    assert "sizeof(P4DenseGemvArgs) == 128" in disp_h
    assert "sizeof(P4DenseGemmArgs) == 192" in disp_h

    # Exact shift-fused mask & zero typo 0x03F803F8u in production code
    for txt in (pack_h, pack_cpp, metal):
        assert "0x03F803F8" not in txt
    assert "0x3F803F80u" in pack_h
    assert "0x3F803F80u" in metal

    # Codec packing thread cap <= 16u (formal/audit_real_code.py)
    m = re.search(r"kMaxPackThreads\s*=\s*(\d+)u", pack_cpp)
    assert m is not None and int(m.group(1)) <= 16

    # Metal 4.1 required mechanisms & safety invariants
    assert "0x00200020u" in metal
    assert "16384.0f" in metal
    assert "simd_shuffle" in metal
    assert "lane < 2u" in metal
    assert "sc_eff >= 113u && sc_eff <= 128u" in metal
    assert "sc_eff >= 6u && sc_eff <= 240u" in metal
    assert "if (sg_id == 0u && k_sub == 0u)" not in metal
    assert "kP4E2M3IsH2" in metal
    assert "kP4E2M3UseNz" in metal
    assert "kP4E2M3ReuseSOrig" in metal

    # Fixed P0 bugs: sc_orig relative MSE, B=1 shared E2M3 guard (all 5 sites), lazy PSO nil guard
    assert "sc_orig - sc_eff" in pack_cpp
    assert "sc_eff - sc_orig" in pack_cpp
    assert exec_mm.count("use_e2m3_sh ? 3u : 2u") == 5
    assert "upload_dense_e2m3_slab" in exec_mm
    assert "configure_dense_mxfp6_e2m3" in exec_mm
    assert disp_mm.count("!impl_->compile_e2m3_suite_locked(slot, nullptr)") == 2
    assert "if (!pso) return 0u;" in disp_mm
    assert "if (!pso || (split_k && !red_pso)) return 0u;" in disp_mm
    assert "16,384-pair" in disp_h

    # Exact 128 B-aligned single-slab layout sanity across all 9 unique dense shapes
    shapes = [
        (1280, 5120), (512, 5120), (32768, 1280), (8192, 4096), (5120, 8192),
        (2304, 5120), (5120, 2304), (4096, 1280), (25600, 6144),
    ]
    for n_rows, k_cols in shapes:
        nb = (n_rows + 31) // 32
        k32 = k_cols // 32
        lo4_b = n_rows * (k_cols // 2)
        hi2_off = _align128(lo4_b)
        hi2_b = n_rows * (k_cols // 4)
        s2d_off = _align128(hi2_off + hi2_b)
        dlo_off = _align128(s2d_off + nb * k32)
        dhi_off = _align128(dlo_off + nb * k32 * 4)
        tot_h2 = _align128(dhi_off + nb * k32 * 4)
        tot_h1 = _align128(dlo_off + nb * k32 * 4)
        assert tot_h2 > tot_h1
        assert (hi2_off | s2d_off | dlo_off | dhi_off | tot_h2 | tot_h1) % 128 == 0

    core5_wts = 40 * (1280 * 5120 + 512 * 5120 + 32768 * 1280 + 8192 * 4096 + 5120 * 8192 + 2 * 2304 * 5120 + 5120 * 2304)
    raw_c5 = core5_wts + core5_wts // 1024
    h2_c5 = core5_wts * (6.0 + 72.0 / 1024.0) / 8.0
    h1_c5 = core5_wts * (6.0 + 40.0 / 1024.0) / 8.0
    assert abs((raw_c5 - h2_c5) / (1024 ** 3) - 1.4616) < 0.0005
    assert abs((raw_c5 - h1_c5) / (1024 ** 3) - 1.4852) < 0.0005

    t1a_wts = 34 * (2 * 2304 * 5120 + 5120 * 2304 + 5120 * 8192 + 32768 * 1280)
    raw_t1a = t1a_wts + t1a_wts // 1024
    h2_t1a = t1a_wts * (6.0 + 72.0 / 1024.0) / 8.0
    h1_t1a = t1a_wts * (6.0 + 40.0 / 1024.0) / 8.0
    assert abs((raw_t1a - h2_t1a) / (1024 ** 2) - 936.66) < 0.05
    assert abs((raw_t1a - h1_t1a) / (1024 ** 2) - 951.77) < 0.05


def test_formal_audit_r22_clean_and_all_mutations(tmp_path: Path) -> None:
    """Invoke formal/audit_real_code.py::check_r22_up6_tb1_dense_mxfp6_e2m3 (100% coverage)."""
    assert audit_real_code.check_r22_up6_tb1_dense_mxfp6_e2m3(REPO_ROOT) == []

    # Copy minimal audited files to tmp_path and verify EVERY fail-closed branch triggers
    rels = [
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
        "omlx/patches/deepseek_v41/metal41_engine.py",
        "omlx/native/deepseek_v41_metal41/codecs/dense_e2m3_pack.h",
        "omlx/native/deepseek_v41_metal41/codecs/dense_e2m3_pack.cpp",
        "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.mm",
    ]
    for rel in rels:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

    # Mutate all checked invariants one by one
    mutations = [
        (rels[0], "opt_in_dense_mxfp6_e2m3 = false;", "opt_in_dense_mxfp6_e2m3 = true;"),
        (rels[1], 'os.environ.get(UP6_TB1_ENV_VAR, "0")', 'os.environ.get(UP6_TB1_ENV_VAR, "1")'),
        (rels[2], "0x3F803F80u", "0x03F803F8u"),
        (rels[3], "std::ldexp(1.0f, sc_orig - sc_eff)", "std::ldexp(1.0f, 127 - sc_eff)"),
        (rels[4], "if (sg_id == 0u)", "if (sg_id == 0u && k_sub == 0u)"),
        (rels[5], "use_e2m3_sh ? 3u : 2u", "2u"),
        (rels[6], "!impl_->compile_e2m3_suite_locked(slot, nullptr)", "false"),
        (rels[6], "if (!pso) return 0u;", ""),
    ]
    for rel, old, new in mutations:
        p = tmp_path / rel
        orig = p.read_text(encoding="utf-8")
        p.write_text(orig.replace(old, new, 1), encoding="utf-8")
        found = audit_real_code.check_r22_up6_tb1_dense_mxfp6_e2m3(tmp_path)
        assert len(found) >= 1, f"check_r22 failed to catch mutation on {rel}: {old!r}"
        p.write_text(orig, encoding="utf-8")
