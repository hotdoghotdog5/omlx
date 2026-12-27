# SPDX-License-Identifier: MIT
"""Pure-Python CI tests for UP1-P04 (zero .so / MLX / GPU imports)."""

from __future__ import annotations

import ast
import math
import pathlib
import re
import struct

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
V41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
P2_METAL = V41_ROOT / "shaders" / "p2_decode_attn_bk64.metal"
P6_METAL = V41_ROOT / "shaders" / "p6_csa2_w0p2v3.metal"
P2_H = V41_ROOT / "statepool" / "decode_attn_dispatch.h"
P2_MM = V41_ROOT / "statepool" / "decode_attn_dispatch.mm"
P6_H = V41_ROOT / "csa2" / "csa2_w0p2v3_dispatch.h"
P6_MM = V41_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm"

M_LOG2E_F = struct.unpack("<f", struct.pack("<f", 1.44269504088896340736))[0]


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def _py_clamp_b1_sk1_max_pos(v: int) -> int:
    return 63 if v < 63 else (255 if v > 255 else v)


def _py_compute_c_len(pos: int, ratio: int) -> int:
    if ratio == 0 or pos < 0:
        return 0
    return min(512, (pos + 1) // ratio)


def _py_select_decode_attn_regime(
    batch: int,
    ratio: int,
    max_pos: int,
    all_c_len_zero: bool,
    b1_sk1_max_pos: int = 127,
) -> tuple[str, int]:
    c_len_zero = ratio == 0 or all_c_len_zero or _py_compute_c_len(max_pos, ratio) == 0
    if c_len_zero and batch <= 8:
        sk = 1 if max_pos < 16 else max(1, min(8, (80 + 4 * batch - 1) // (4 * batch)))
        return ("kBk16Hg4Swa", sk)
    if batch <= 4:
        if batch == 1:
            thr = _py_clamp_b1_sk1_max_pos(b1_sk1_max_pos)
            sk = 1 if max_pos <= thr else (8 if max_pos >= 512 else 5)
        elif batch == 2:
            sk = 4
        else:
            sk = 2
        return ("kRegAluSk", sk)
    if batch <= 8:
        return ("kNaxH64Bk64", 10)
    if batch <= 48:
        return ("kNaxH64Bk64", max(2, min(10, 128 // batch)))
    if batch <= 96:
        return ("kBk128VecSk1", 1)
    return ("kA1Bk64Sk1", 1)


def _p4_safe_rescale_alpha(m_old: float, m_new: float, use_exp2: bool) -> float:
    if math.isnan(m_old) or math.isnan(m_new) or (math.isinf(m_old) and m_old > 0.0):
        return math.nan
    if m_old == -math.inf:
        return 0.0
    if m_old == m_new:
        return 1.0
    diff = _f32(m_old - m_new)
    return _f32(math.pow(2.0, _f32(diff * M_LOG2E_F))) if use_exp2 else _f32(math.exp(diff))


def _p4_safe_sink_weight(sink_val: float, m_run_val: float, use_exp2: bool) -> float:
    if math.isnan(sink_val) or math.isnan(m_run_val):
        return math.nan
    if sink_val == -math.inf:
        return 0.0
    if m_run_val == -math.inf:
        return math.nan if (math.isinf(sink_val) and sink_val > 0.0) else 1.0
    diff = _f32(sink_val - m_run_val)
    return _f32(math.pow(2.0, _f32(diff * M_LOG2E_F))) if use_exp2 else _f32(math.exp(diff))


def _p4_exp_scaled_diff(s: float, sc: float, m: float, use_exp2: bool) -> float:
    d = _f32(_f32(s * sc) - m)
    return _f32(math.pow(2.0, _f32(d * M_LOG2E_F))) if use_exp2 else _f32(math.exp(d))


def test_b1_sk1_8sg_threshold_lifted_and_dev04_bounded() -> None:
    p2_h = P2_H.read_text()
    assert "kP2B1Sk1DefaultMaxPos = 127" in p2_h
    assert "kP2B1Sk1MaxPosCap     = 255" in p2_h
    assert "clamp_b1_sk1_max_pos" in p2_h

    p2_mm = P2_MM.read_text()
    assert 'std::getenv("OMLX_V41_P2_B1_SK1_MAX_POS")' in p2_mm
    assert "impl_->psoInfo.b1_sk1_max_pos" in p2_mm

    # Default lifts B=1 c128 (pos=127) to SK=1 (eliminating 54.00 MB part_o + 114 mem_device barrier sites).
    assert _py_select_decode_attn_regime(1, 2, 127, False) == ("kRegAluSk", 1)
    assert _py_select_decode_attn_regime(1, 2, 128, False) == ("kRegAluSk", 5)
    assert _py_select_decode_attn_regime(1, 2, 512, False) == ("kRegAluSk", 8)
    # Env threshold clamped to [63, 255] supports ctx <= 256 silicon A/B.
    assert _py_select_decode_attn_regime(1, 2, 255, False, b1_sk1_max_pos=255) == ("kRegAluSk", 1)
    assert _py_select_decode_attn_regime(1, 2, 255, False, b1_sk1_max_pos=999) == ("kRegAluSk", 1)
    assert _py_select_decode_attn_regime(1, 2, 64, False, b1_sk1_max_pos=16) == ("kRegAluSk", 5)

    for thr in (63, 127, 255):
        for batch in range(1, 257):
            for ratio in (0, 1, 2):
                for pos in (0, 17, 127, 255, 1048576):
                    cz = _py_compute_c_len(pos, ratio) == 0
                    _, sk = _py_select_decode_attn_regime(batch, ratio, pos, cz, thr)
                    if sk > 1:
                        assert batch * sk <= 128, f"DEV-04 violation: B={batch} sk={sk} thr={thr}"


def test_exp2_safe_form_and_unscaled_sinks_vs_buggy_rt1() -> None:
    sc = _f32(1.0 / math.sqrt(512.0))
    p_gt_1_safe = 0
    p_gt_1_fma = 0
    for k in range(1, 5001):
        s = _f32((k * 0.0137) - 34.0)
        m = _f32(s * sc)
        if _p4_exp_scaled_diff(s, sc, m, True) > 1.0:
            p_gt_1_safe += 1
        sc_log2e = _f32(sc * M_LOG2E_F)
        m_log2e = _f32(m * M_LOG2E_F)
        # Exact IEEE-754 float32 FMA (single rounding from exact product + addend).
        fma_arg = _f32(float(s) * float(sc_log2e) - float(m_log2e))
        if _f32(math.pow(2.0, fma_arg)) > 1.0:
            p_gt_1_fma += 1
    assert p_gt_1_safe == 0
    assert p_gt_1_fma > 0

    # Verify sinks[head] stays UNSCALED (RT2-D1-12 overturn of RT1-D1-12 unit mismatch).
    sink, m_run = _f32(2.5), _f32(3.0)
    ref_exp = _p4_safe_sink_weight(sink, m_run, False)
    safe_exp2 = _p4_safe_sink_weight(sink, m_run, True)
    buggy_rt1 = _f32(math.pow(2.0, _f32(_f32(sink * M_LOG2E_F) - m_run)))
    assert abs(safe_exp2 - ref_exp) < 1e-6
    assert abs(buggy_rt1 - ref_exp) > 0.9


def test_dev18_guards_and_v298e38_behavior() -> None:
    # -inf - (-inf) sink guard returns 0.0 (zero NaN).
    assert _p4_safe_sink_weight(-math.inf, -math.inf, False) == 0.0
    assert _p4_safe_sink_weight(-math.inf, -math.inf, True) == 0.0
    # Finite sink with no valid keys returns 1.0 (zero exp(+inf)).
    assert _p4_safe_sink_weight(2.0, -math.inf, True) == 1.0
    # +Inf sink vs -inf returns NaN; +Inf vs +Inf returns NaN; +Inf vs finite returns +Inf.
    assert math.isnan(_p4_safe_sink_weight(math.inf, -math.inf, True))
    assert math.isnan(_p4_safe_sink_weight(math.inf, math.inf, False))
    assert math.isinf(_p4_safe_sink_weight(math.inf, 1.0, False))
    # m_run == m_new finite skip returns exact 1.0; -inf returns 0.0; +inf propagates NaN.
    assert _p4_safe_rescale_alpha(3.25, 3.25, True) == 1.0
    assert _p4_safe_rescale_alpha(-math.inf, -math.inf, True) == 0.0
    assert math.isnan(_p4_safe_rescale_alpha(math.inf, math.inf, False))
    assert math.isnan(_p4_safe_rescale_alpha(math.inf, math.inf, True))
    # Extreme finite V = 2.98e38, Q = 2^-10 -> finite output, zero NaN.
    q = _f32(2.0 ** -10)
    k = _f32(448.0 * (2.0 ** 119))
    sc = _f32(1.0 / math.sqrt(512.0))
    score = _f32(512.0 * q * k)
    m = _f32(score * sc)
    assert math.isfinite(m)
    assert _p4_exp_scaled_diff(score, sc, m, True) == 1.0
    assert _p4_safe_sink_weight(0.0, m, True) == 0.0


def test_static_shader_and_dispatcher_contracts() -> None:
    p2_src = P2_METAL.read_text()
    p6_src = P6_METAL.read_text()
    p2_mm = P2_MM.read_text()
    p6_h = P6_H.read_text()
    p6_mm = P6_MM.read_text()

    # Zero bfloat += anywhere in modified Metal shaders.
    assert re.search(r"bfloat[^\n;]*\+=", p2_src) is None
    assert re.search(r"bfloat[^\n;]*\+=", p6_src) is None

    # Exact TGMem sizes & static_asserts (9,068 B raw payload + 4 B uint64_t tail pad = 9,072 B).
    assert "sizeof(P2Bk16Hg4SwaTgMem) == 9072u" in p2_src
    assert "sizeof(P2VerifyShort1x8TgMem) == 6208u" in p2_src
    assert "sizeof(P6Short1x8TgMem) == 6176u" in p6_src
    assert "kP6Short1x8SramBytes      = 6176u" in p6_h

    # All-4-SG half-split SWA PV (no `if (sg_id >= 2u)` / `if (sg_id < 2u)` serializing PV).
    swa_body = p2_src.split("kernel void v41_p2_bk16_hg4_swa", 1)[1].split("KERNEL 3:", 1)[0]
    assert "if (sg_id >= 2u)" not in swa_body
    assert "if (sg_id < 2u)" not in swa_body
    assert "run_strip(" in swa_body

    # Register-direct kb/pb decode & de-unrolled H64/PV/EMIT/STORE macros gone.
    assert "decode_tagged_4_reg" in p2_src
    for macro in ("H64_PV_SL(", "H64_EMIT_SL(", "H64_STORE_SL(", "RUN_PV64_SL(", "EMIT64_SL(", "STORE64_P(", "RUN_PV128_SL(", "EMIT_128("):
        assert macro not in p2_src, f"Macro {macro} should be de-unrolled"

    # Barrier count check on v41_p2_nax_h64_bk64 & v41_p2_a1_bk64_8sg_sk1 main tile loop (<= 2/tile -> 21 <= 30 @ 640 keys!).
    nax_body = p2_src.split("kernel void v41_p2_nax_h64_bk64", 1)[1].split("KERNEL 4:", 1)[0]
    nax_tile = nax_body.split("for (uint32_t tile = t_start; tile < t_end; ++tile)", 1)[1].split("if (a.SK == 1u)", 1)[0]
    assert nax_tile.count("threadgroup_barrier(") == 2

    a1_body = p2_src.split("kernel void v41_p2_a1_bk64_8sg_sk1", 1)[1].split("KERNEL 6:", 1)[0]
    a1_tile = a1_body.split("for (uint32_t tile = t_start; tile < t_end; ++tile)", 1)[1].split("if (a.SK == 1u)", 1)[0]
    assert a1_tile.count("threadgroup_barrier(") == 2

    # bk128_vec_sk1: 1 resolve + 2*(2 per kh=64) + 1 between-tile + 1 al_sh WAR => 30 dynamic @ 640 keys (down from 345!).
    bk128_body = p2_src.split("kernel void v41_p2_bk128_vec_sk1", 1)[1].split("KERNEL 5:", 1)[0]
    bk128_tile = bk128_body.split("for (uint32_t tile = 0; tile < n_tiles; ++tile)", 1)[1].split("if (tid < 32u)", 1)[0]
    bk128_kh = bk128_tile.split("for (uint kh = 0u; kh < 2u; ++kh)", 1)[1].split("if (tile + 1u < n_tiles)", 1)[0]
    assert bk128_kh.count("threadgroup_barrier(") == 2
    assert bk128_tile.count("threadgroup_barrier(") == 5
    # Verify exact dynamic barrier count at total_k=640 (n_tiles=5): 5*(1 + 2*2) + 4 + 1 = 30 <= 30!
    n_tiles_640 = 5
    dyn_barriers_640 = n_tiles_640 * (1 + 2 * bk128_kh.count("threadgroup_barrier(")) + (n_tiles_640 - 1) + 1
    assert dyn_barriers_640 == 30
    assert "total TGMem 13,744 B" in bk128_body
    assert "13,752 B" not in bk128_body

    # UP1-P04 audit fixes:
    # (1) SWA strip softmax stashes per-strip alpha (zero overwritten scalar al_stash_h/al_stash_v!)
    assert "al_stash_h" not in swa_body
    assert "al_stash_v" not in swa_body
    assert "float al_stash[5]" in swa_body
    # (2) SK==1 al_sh WAR barrier emitted before epilogue `if (tid < 32u)` in nax_h64, bk128_vec_sk1, a1_bk64_8sg_sk1
    for body_name, body, loop_end_marker in (
        ("nax_h64", nax_body, "if (a.SK == 1u)"),
        ("bk128_vec_sk1", bk128_body, "for (uint32_t tile = 0; tile < n_tiles; ++tile)"),
        ("a1_bk64_8sg_sk1", a1_body, "if (a.SK == 1u)"),
    ):
        epilogue = body.split(loop_end_marker, 1)[1]
        if loop_end_marker == "if (a.SK == 1u)":
            epilogue = body.split("for (uint32_t tile = t_start; tile < t_end; ++tile)", 1)[1].split("if (a.SK == 1u)", 1)[1]
        pre_al = epilogue.split("if (tid < 32u)", 1)[0].rstrip()
        assert pre_al.endswith("threadgroup_barrier(mem_flags::mem_threadgroup);"), (
            f"{body_name} missing al_sh WAR barrier before epilogue `if (tid < 32u)`"
        )
    # (3) Per-row NaN reduction in 1x8 kernels (zero over-broad simd_any(saw_nan)!)
    assert "simd_any(saw_nan)" not in p2_src
    assert "simd_any(saw_nan)" not in p6_src
    # (4) huge_inf_violations enforced in p6 parity_ok
    assert "(huge_inf_violations == 0u)" in p6_mm
    # (5) encode_mtl3 honors use_short_1x8 & kRegAluSk honors b1_sk1_max_pos & non-softmax PSOs pass nil
    assert "if (impl_->use_short_1x8)" in p6_mm.split("encode_mtl3(", 1)[1].split("return branch;", 1)[0]
    p2_h = P2_H.read_text()
    reg_case = p2_h.split("case DecodeAttnRegime::kRegAluSk:", 1)[1].split("break;", 1)[0]
    assert "clamp_b1_sk1_max_pos(b1_sk1_max_pos)" in reg_case
    assert "uses_p4_fc ? fc_p4 : nil" in p2_mm

    # p6 sincos hoisted before `for (short i = 0; i < 2; ++i)` and c_round_fp8 loop unroll disabled.
    rope_fn = p6_src.split("static inline void emit_epilogue_qtr_rope", 1)[1].split("KERNEL 0:", 1)[0]
    assert rope_fn.index("sincos(") < rope_fn.index("for (short i = 0; i < 2; ++i)")
    assert rope_fn.count('unroll(disable)') >= 2

    # No unguarded exp(sinks[head] - m_run[i]) in p2 or p6.
    assert "exp(sinks[" not in p2_src
    assert "exp(sinks[" not in p6_src

    # Default-OFF opt-in gating for precise::exp2 & Test-8 isinf tracking.
    assert "kV41P4UsePreciseExp2 [[function_constant(0)]]" in p2_src
    assert "kV41P4UsePreciseExp2 [[function_constant(0)]]" in p6_src
    assert 'std::getenv("OMLX_V41_P4_USE_PRECISE_EXP2")' in p2_mm
    assert 'std::getenv("OMLX_V41_P4_USE_PRECISE_EXP2")' in p6_mm
    assert "huge_inf_violations" in p6_mm

    # Gate 4 hygiene check: GPU test file has top-level `pytestmark = pytest.mark.gpu` in tree.body.
    gpu_test = REPO_ROOT / "tests" / "test_up1_p04_attn_gpu.py"
    if gpu_test.exists():
        tree = ast.parse(gpu_test.read_text())
        has_top_gpu = any(
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets)
            for node in tree.body
        )
        assert has_top_gpu
        assert "pytest.mark.skip" not in gpu_test.read_text()
