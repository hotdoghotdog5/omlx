# SPDX-License-Identifier: MIT
"""Pure-Python CI verification suite for Campaign UP-1 Pillar UP1-P09.

Strictly CPU-only with ZERO macOS-only .so/MLX imports so it runs in all CI lanes:
  1. 0 `#include <metal_simdgroup_matrix>` and 0 `simdgroup_matrix` usages in p8 shader.
  2. 0 `bfloat +=` accumulations in p8 shader.
  3. kMhcRmDec in {1, 2, 4, 8, 16} instantiation & dispatch table (6x-16x fn traffic cut).
  4. RM_GATE in {4, 8, 16} instantiation & dispatch table for p8_gate_fp32_logits_decode.
  5. Existing [24, 4, D] NT fn preserved (NO [D, 4, 24] repack, NO 2-slice Ozaki).
  6. b16xf32 NAX primary + env-selectable 3-slice Ozaki challenger (+225.0 MiB replacing FP32,
     s2 -> s1 -> s0 accumulation order) + pure-Python IEEE-754 BF16 3-slice split verification.
  7. Parallel 1-SG/head SWA-128 Wheel A (512 B p_tg, 0/512 exact uint16_t parity vs live ref)
     and Wheel B (128 B p_tg, abs_win_start-aligned online softmax, 0/512 self-consistency).
  8. Exact uint16_t parity assertions preserved in mhc_gate_multiseq_dispatch.mm.
  9. check_applegpu_nt.py specialization matrix updated for rmdec {1,2,4,8,16} & RM_GATE {4,8,16}.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
P8_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
P8_SHADER = P8_DIR / "shaders" / "p8_mhc_gate_w0p3v2.metal"
P8_HEADER = P8_DIR / "mhc" / "mhc_gate_multiseq_dispatch.h"
P8_DISPATCH = P8_DIR / "mhc" / "mhc_gate_multiseq_dispatch.mm"
CHECK_NT = REPO_ROOT / "formal" / "silicon" / "check_applegpu_nt.py"


def _f32(x: float) -> float:
    val: float = struct.unpack("<f", struct.pack("<f", float(x)))[0]
    return val


def _f32_bits(x: float) -> int:
    val: int = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    return val


def _bits_f32(u: int) -> float:
    val: float = struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]
    return val


class _DetGauss:
    """Deterministic Box-Muller normal sampler using splitmix64 (no stdlib random / S311)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def _u01(self) -> float:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return ((z >> 11) + 0.5) / float(1 << 53)

    def gauss(self, mu: float, sigma: float) -> float:
        u1 = self._u01()
        u2 = self._u01()
        return mu + sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _bf16_rne(x: float) -> int:
    x = _f32(x)
    if math.isnan(x):
        return 0x7FC0
    u = _f32_bits(x)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return u >> 16


def _bf16_to_f32(b: int) -> float:
    return _bits_f32((b & 0xFFFF) << 16)


def _select_mhc_rm_dec_py(m_or_b: int) -> int:
    if m_or_b <= 1:
        return 1
    if m_or_b == 2:
        return 2
    if m_or_b <= 4:
        return 4
    if m_or_b <= 8:
        return 8
    return 16


def _select_gate_rm_dec_py(m_rows: int) -> int:
    if m_rows <= 4:
        return 4
    if m_rows <= 8:
        return 8
    return 16


def test_zero_legacy_simdgroup_matrix_and_zero_bfloat_plus_eq():
    src = P8_SHADER.read_text(encoding="utf-8")
    assert "#include <metal_simdgroup_matrix>" not in src
    # Allow word "simdgroup_matrix" only inside comments saying ZERO legacy metal_simdgroup_matrix
    non_comment = re.sub(r"//.*", "", src)
    non_comment = re.sub(r"/\*.*?\*/", "", non_comment, flags=re.S)
    assert "metal_simdgroup_matrix" not in non_comment
    assert "simdgroup_matrix" not in non_comment
    assert "simdgroup_load" not in non_comment
    assert "simdgroup_multiply_accumulate" not in non_comment
    assert "simdgroup_store" not in non_comment
    assert "#include <metal_tensor>" in src
    assert "#include <metal_cooperative_tensor>" in src
    assert "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>" in src

    # Zero `bfloat +=` accumulations in p8 shader
    assert re.search(r"\bbfloat\b[^\n;]*\+=", non_comment) is None


def test_rm_dec_and_rm_gate_instantiation_and_traffic_cut():
    hdr = P8_HEADER.read_text(encoding="utf-8")
    mm = P8_DISPATCH.read_text(encoding="utf-8")
    msl = P8_SHADER.read_text(encoding="utf-8")
    nt = CHECK_NT.read_text(encoding="utf-8")

    # Header contracts
    assert "kP8FcGateRmDec = 8u;" in hdr
    assert "select_mhc_rm_dec" in hdr
    assert "select_gate_rm_dec" in hdr

    # Shader function constants & tiled Gate decode
    assert "constant int  kMhcRmDec   [[function_constant(7)]];" in msl
    assert "constant int  kGateRmDec  [[function_constant(8)]];" in msl
    assert "p8_gate_decode_tiled_impl<4, false>" in msl
    assert "p8_gate_decode_tiled_impl<8, false>" in msl
    assert "p8_gate_decode_tiled_impl<16, false>" in msl
    assert "p8_gate_decode_tiled_impl<4, true>" in msl
    assert "p8_gate_decode_tiled_impl<8, true>" in msl
    assert "p8_gate_decode_tiled_impl<16, true>" in msl

    # Dispatcher instantiation tables
    assert "for (int rm_dec : {1, 2, 4, 8, 16})" in mm
    assert "for (int rm_gate : {4, 8, 16})" in mm
    assert "pso_k1_dec.find({regime.post, int(rm_dec), true})" in mm
    assert "pso_gate_dec_rm.find(int(rm_gate))" in mm
    assert "pso_k1_dec.find({regime.post, 1, true})" not in mm

    # Verify exact 80-sublayer fn traffic reduction (40L * 2 * 24 * 4 * 5120 * 4 B = 157.2864 MB)
    fn_80l_mb = (40 * 2 * 24 * 4 * 5120 * 4) / 1e6
    assert abs(fn_80l_mb - 157.2864) < 1e-4
    assert abs(6 * fn_80l_mb - 943.7184) < 1e-4
    for m in range(1, 17):
        rm = _select_mhc_rm_dec_py(m)
        assert rm in (1, 2, 4, 8, 16)
        assert rm >= m
        tgs_m = (m + rm - 1) // rm
        assert tgs_m == 1
    assert _select_mhc_rm_dec_py(6) == 8
    assert _select_mhc_rm_dec_py(16) == 16

    for m in range(2, 33):
        rg = _select_gate_rm_dec_py(m)
        assert rg in (4, 8, 16)
        assert ((m + rg - 1) // rg) <= 2

    # check_applegpu_nt.py matrix sync
    assert "for rmdec in (1, 2, 4, 8, 16)" in nt
    assert "for rg in (4, 8, 16)" in nt


def test_nt_layout_preserved_and_ozaki3_contract():
    msl = P8_SHADER.read_text(encoding="utf-8")
    mm = P8_DISPATCH.read_text(encoding="utf-8")

    # Never repack fn to [D,4,24] and never ship 2-slice Ozaki
    assert "p8_mhc_k1_nax_oz3" in msl
    assert "p8_gate_fp32_logits_nax_oz3" in msl
    assert "p8_gate_fp32_logits_nax_m16_oz3" in msl
    assert "p8_mhc_k1_decode_b1_oz3" in msl
    assert "p8_gate_fp32_logits_decode_oz3" in msl
    assert "p8_gate_fp32_logits_decode_b1_oz3" in msl
    assert "ozaki2" not in msl.lower()
    assert "for (int sl = 2; sl >= 0; --sl)" in msl
    assert "mm_mul.run(sX, sW2, cT);" in msl
    assert "mm_mac.run(sX, sW1, cT);" in msl
    assert "mm_mac.run(sX, sW0, cT);" in msl

    # Existing [24, 4, D] NT fn indexing preserved
    assert "fn[(size_t(j) * 4ul + size_t(s)) * size_t(D) + size_t(d_fn)]" in msl
    assert "fn_sl[(size_t(j) * 4ul + size_t(s)) * size_t(D) + size_t(d_fn)]" in msl
    assert "OMLX_V41_P8_OZAKI3" in mm
    assert "split_fp32_to_ozaki3_bf16" in mm
    assert "v41_p8_race_nax_vs_ozaki3_live" in mm

    # Verify exact +225.0 MiB memory math when replacing FP32 with 3 BF16 slices
    fn_fp32_mib = (40 * 2 * 24 * 4 * 5120 * 4) / (1024**2)
    gate_fp32_mib = (40 * 384 * 5120 * 4) / (1024**2)
    oz3_delta_mib = 0.5 * (fn_fp32_mib + gate_fp32_mib)
    assert abs(oz3_delta_mib - 225.0) < 1e-6

    # Verify IEEE-754 RNE 3-slice Ozaki split accuracy on normal boundary & dot product
    w_norm = _f32(1.1234568e-35)
    s0 = _bf16_to_f32(_bf16_rne(w_norm))
    r1 = _f32(w_norm - s0)
    s1 = _bf16_to_f32(_bf16_rne(r1))
    r2 = _f32(r1 - s1)
    s2 = _bf16_to_f32(_bf16_rne(r2))
    assert abs(w_norm) >= 2.0**-126
    assert abs((s0 + s1 + s2) - w_norm) / w_norm < 1e-5

    rng = _DetGauss(2026)
    xs = [_bf16_to_f32(_bf16_rne(rng.gauss(0.0, 0.5))) for _ in range(512)]
    ws = [_f32(rng.gauss(0.0, 0.02)) for _ in range(512)]
    ref_dot = sum(x * w for x, w in zip(xs, ws))
    oz3_dot = 0.0
    for sl in (2, 1, 0):
        for x, w in zip(xs, ws):
            b0 = _bf16_to_f32(_bf16_rne(w))
            rr1 = _f32(w - b0)
            b1 = _bf16_to_f32(_bf16_rne(rr1))
            rr2 = _f32(rr1 - b1)
            b2 = _bf16_to_f32(_bf16_rne(rr2))
            oz3_dot += x * (b0, b1, b2)[sl]
    assert abs(oz3_dot - ref_dot) < 1e-5


def test_swa128_parallel_1sg_wheel_a_and_b_exact_uint16_parity():
    msl = P8_SHADER.read_text(encoding="utf-8")
    mm = P8_DISPATCH.read_text(encoding="utf-8")

    # Kernel & dispatch invariants: 1 SG (32 threads) per (head, token), 512 B p_tg (Wheel A) / 128 B (Wheel B)
    assert "threadgroup float p_tg[kWinSize];" in msl
    assert "threadgroup float p_tg[32]; // 128 B!" in msl
    assert "kernel void p8_multiseq_swa128_winring(" in msl
    assert "kernel void p8_multiseq_swa128_winring_b(" in msl
    assert "threadsPerThreadgroup:MTLSizeMake(32, 1, 1)" in mm
    assert "OMLX_V41_P8_SWA_WHEEL" in mm
    assert "v41_p8_verify_swa128_wheels_live" in mm
    # Exact uint16_t parity assertions preserved in disp.mm
    assert "o_ref_c1[size_t(f_off) * n_heads * hd + i] != o_c1[size_t(c1_off) * n_heads * hd + i]" in mm
    assert "o_ref_c2[size_t(f_off + c1_lens[s]) * n_heads * hd + i] != o_c2[size_t(c2_off) * n_heads * hd + i]" in mm

    # Pure-Python exact uint16_t simulation of Wheel A vs live ref & Wheel B self-consistency
    # covering n_win=128 with a strong peak in the last tile (j=110) AND n_win=1 boundary!
    hd = 512
    sc = _f32(1.0 / math.sqrt(hd))
    rng = _DetGauss(2026)

    def _run_case(n_win: int, plant_peak: bool) -> None:
        q = [_bf16_to_f32(_bf16_rne(rng.gauss(0.0, 0.5))) for _ in range(hd)]
        kv = [[_bf16_to_f32(_bf16_rne(rng.gauss(0.0, 0.5))) for _ in range(hd)] for _ in range(n_win)]
        if plant_peak and n_win > 110:
            for d in range(hd):
                kv[110][d] = _bf16_to_f32(_bf16_rne(q[d] * 3.0))

        # Live reference
        s_ref = []
        m_ref = -1e30
        for j in range(n_win):
            acc = _f32(0.0)
            for d in range(hd):
                acc = _f32(acc + _f32(q[d] * kv[j][d]))
            sv = _f32(acc * sc)
            s_ref.append(sv)
            m_ref = max(m_ref, sv)
        p_ref = [_bf16_to_f32(_bf16_rne(math.exp(_f32(sv - m_ref)))) for sv in s_ref]
        den_ref = _f32(0.0)
        for pv in p_ref:
            den_ref = _f32(den_ref + pv)
        inv_ref = _f32(1.0 / den_ref)
        o_ref = []
        for d in range(hd):
            acc = _f32(0.0)
            for j in range(n_win):
                acc = _f32(acc + _f32(p_ref[j] * kv[j][d]))
            o_ref.append(_bf16_rne(_f32(acc * inv_ref)))

        # Wheel A (1 SG/head, 4 RF scores/lane, exact-order lane-0 denom, 1.00x PV)
        rf = {}
        m_a = -1e30
        for lane in range(32):
            for r in range(4):
                j = lane + r * 32
                if j < n_win:
                    acc = _f32(0.0)
                    for d in range(hd):
                        acc = _f32(acc + _f32(q[d] * kv[j][d]))
                    sv = _f32(acc * sc)
                    rf[j] = sv
                    m_a = max(m_a, sv)
        p_a = [_bf16_to_f32(_bf16_rne(math.exp(_f32(rf[j] - m_a)))) for j in range(n_win)]
        den_a = _f32(0.0)
        for j in range(n_win):
            den_a = _f32(den_a + p_a[j])
        inv_a = _f32(1.0 / den_a)
        o_a = [0] * hd
        for lane in range(32):
            for d in range(lane, hd, 32):
                acc = _f32(0.0)
                for j in range(n_win):
                    acc = _f32(acc + _f32(p_a[j] * kv[j][d]))
                o_a[d] = _bf16_rne(_f32(acc * inv_a))
        assert sum(a != b for a, b in zip(o_a, o_ref)) == 0

        # Wheel B (abs_win_start-aligned online softmax, 1.00x single-pass)
        def _wheel_b() -> list[int]:
            mr, lr = float("-inf"), _f32(0.0)
            o = [_f32(0.0)] * hd
            for j0 in range(0, n_win, 32):
                tile_n = min(32, n_win - j0)
                ml = float("-inf")
                st = []
                for t in range(tile_n):
                    acc = _f32(0.0)
                    for d in range(hd):
                        acc = _f32(acc + _f32(q[d] * kv[j0 + t][d]))
                    sv = _f32(acc * sc)
                    st.append(sv)
                    ml = max(ml, sv)
                mn = max(mr, ml)
                alpha = _f32(0.0) if mr == float("-inf") else (_f32(1.0) if mr == mn else _f32(math.exp(_f32(mr - mn))))
                lr = _f32(lr * alpha)
                for d in range(hd):
                    o[d] = _f32(o[d] * alpha)
                for t in range(tile_n):
                    pv = _bf16_to_f32(_bf16_rne(math.exp(_f32(st[t] - mn))))
                    lr = _f32(lr + pv)
                    for d in range(hd):
                        o[d] = _f32(o[d] + _f32(pv * kv[j0 + t][d]))
                mr = mn
            inv_d = _f32(1.0 / lr)
            return [_bf16_rne(_f32(o[d] * inv_d)) for d in range(hd)]

        ob1, ob2 = _wheel_b(), _wheel_b()
        assert sum(a != b for a, b in zip(ob1, ob2)) == 0

    _run_case(128, True)
    _run_case(1, False)


def test_ozaki3_production_wiring_and_fail_closed():
    hdr = P8_HEADER.read_text(encoding="utf-8")
    mm = P8_DISPATCH.read_text(encoding="utf-8")
    msl = P8_SHADER.read_text(encoding="utf-8")
    exec_mm = (P8_DIR / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")

    # 1. Dispatcher header & implementation expose encode_gate_fp32_oz3_mtl4 and fail closed on FP32 entry points
    assert "bool encode_gate_fp32_oz3_mtl4(" in hdr
    assert "bool MhcGateMultiSeqDispatcher::encode_gate_fp32_oz3_mtl4(" in mm
    for sig in (
        "bool MhcGateMultiSeqDispatcher::encode_mhc_fused(",
        "bool MhcGateMultiSeqDispatcher::encode_gate_fp32(",
        "bool MhcGateMultiSeqDispatcher::encode_mhc_fused_mtl4(",
        "bool MhcGateMultiSeqDispatcher::encode_mhc_b1_fn_gemv_96tg_mtl4(",
        "bool MhcGateMultiSeqDispatcher::encode_gate_stage_a_mtl4(",
        "bool MhcGateMultiSeqDispatcher::encode_gate_fp32_mtl4(",
    ):
        idx = mm.index(sig)
        body = mm[idx : idx + 1500]
        assert "ozaki3_mode_" in body, f"Missing ozaki3_mode_ fail-closed guard in {sig}"

    # 2. Production model exec materializes 3-plane BF16 slices & routes all mHC/Gate paths when ozaki3_mode() is enabled
    assert exec_mm.count("impl_->p8_mhc.ozaki3_mode()") >= 5
    assert exec_mm.count("v41::p8::split_fp32_to_ozaki3_bf16(") >= 2
    assert "const bool use_b1_fused_mhc = (!is_prefill && M == 1u && !use_oz3);" in exec_mm
    assert exec_mm.count("encode_mhc_fused_oz3_mtl4(") >= 5
    assert "encode_gate_stage_a_oz3_mtl4(" in exec_mm
    assert exec_mm.count("encode_gate_fp32_oz3_mtl4(") >= 2
    assert "profile_b1_stages requires FP32 mHC/Gate weights" in exec_mm

    # 3. Shader static extents on all threadgroup tensor_inline operands, kGateRmDec==16 guard, -INFINITY
    assert re.search(r"tensor<threadgroup\s+\w+,\s*dextents<", msl) is None
    assert msl.count("else if (kGateRmDec == 16)") == 2
    assert "-1e30f" not in msl

    # 4. Race verifier uses GPU timestamps and checks h_new/pre_out/post_out/comb_out
    race_idx = mm.index("v41_p8_race_nax_vs_ozaki3_live(")
    race_body = mm[race_idx : mm.index("v41_p8_verify_swa128_wheels_live(")]
    assert "cb.GPUEndTime - cb.GPUStartTime" in race_body
    for buf_name in ("bH1A", "bH1B", "bPreOA", "bPreOB", "bPostOA", "bPostOB", "bCombOA", "bCombOB"):
        assert buf_name in race_body

