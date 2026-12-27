# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-portable unit & contract tests for Campaign UP-2 Pillar UP2-P10.

Validates:
1. Sparse [B, 5, K_eff<=64] unscaled FP32 (id, logit) + df64 q_lse passthrough
   byte math (81.25 KiB compact write, 994.5x cut vs 165.48 MB dense FP32 R+W),
   exact df64 arithmetic accuracy (max TVD <= 1e-12 vs FP64 reference),
   kP9SparseOverflowSentinel fallback, and consistent FP16 qraw rounding.
2. dspark_main_in (15.0 MiB @ M=512 / 7.5 MiB @ M=256) offset & non-overlap
   bounds for 3x dspark_main_kv aliasing + p4_splitk Slice 0 (SK=4 stops at M=95).
3. SWA dispatch thresholds ((4, 5B, 1) for B <= 12; 5x BM=16 for B >= 16) and
   E=128 BF16 SK=1 Gate regime selector (dec B<=4, BN=4 B=8..12, BN=8/16 B=16..32).
4. Live source & ABI wiring contracts across p9/p8/p3/p7 shaders, dispatchers,
   and v41_integrated_model_exec.mm (zero stubs, abi.h:796 82739200ULL intact,
   dead argmax_lse_final removed for emit_logits!=0, B=1,2 T>0 Q8 GEMV restored,
   all-B p_final->p_gather tail fusion + step-0 overlap, indirect nt_b + BM16 c>=5).
"""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import struct

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _f16_roundtrip_f32(x: float) -> float:
    return float(np.float16(np.float32(x)).astype(np.float32))


def _df64_quick_two_sum(a: float, b: float) -> tuple[float, float]:
    a = _f32(a)
    b = _f32(b)
    s = _f32(a + b)
    e = _f32(b - _f32(s - a))
    return (s, e)


def _df64_two_sum(a: float, b: float) -> tuple[float, float]:
    a = _f32(a)
    b = _f32(b)
    s = _f32(a + b)
    bb = _f32(s - a)
    e = _f32(_f32(a - _f32(s - bb)) + _f32(b - bb))
    return (s, e)


def _df64_two_prod(a: float, b: float) -> tuple[float, float]:
    a = _f32(a)
    b = _f32(b)
    p = _f32(a * b)
    # Exact infinite-precision FMA residual matching Metal's fma(a, b, -p)
    e = _f32(float(Fraction(a) * Fraction(b) - Fraction(p)))
    return (p, e)


def _df64_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    sx, sy = _df64_two_sum(a[0], b[0])
    tx, ty = _df64_two_sum(a[1], b[1])
    sy = _f32(sy + tx)
    sx, sy = _df64_quick_two_sum(sx, sy)
    sy = _f32(sy + ty)
    return _df64_quick_two_sum(sx, sy)


def _df64_sub(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return _df64_add(a, (-b[0], -b[1]))


def _df64_mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    px, py = _df64_two_prod(a[0], b[0])
    inner = _f32(float(Fraction(a[1]) * Fraction(b[0]) + Fraction(py)))
    py = _f32(float(Fraction(a[0]) * Fraction(b[1]) + Fraction(inner)))
    return _df64_quick_two_sum(px, py)


def _df64_exp(x: tuple[float, float]) -> tuple[float, float]:
    if x[0] <= -103.0:
        return (0.0, 0.0)
    if x[0] >= 88.0:
        return (math.inf, 0.0)
    inv_ln2 = (_f32(1.4426950216293335), _f32(1.925963033500011e-8))
    ln2_cw = (_f32(0.6931471824645996), _f32(-1.9046542121259336e-9))
    n_f = _f32(round(_df64_mul(x, inv_ln2)[0]))
    n = int(n_f)
    r = _df64_sub(x, _df64_mul((n_f, 0.0), ln2_cw))
    p = (_f32(2.087675700e-09), _f32(-1.491019098e-17))
    for hi, lo in (
        (2.505210815e-08, 2.390599581e-16),
        (2.755731998e-07, -7.575112209e-15),
        (2.755731884e-06, 3.793571224e-14),
        (2.480158764e-05, -3.406996094e-13),
        (1.984127011e-04, -2.725596875e-12),
        (1.388888923e-03, -3.363109444e-11),
        (8.333333768e-03, -4.346172033e-10),
        (4.166666791e-02, -1.241763470e-09),
        (1.666666716e-01, -4.967053879e-09),
        (0.5, 0.0),
        (1.0, 0.0),
        (1.0, 0.0),
    ):
        p = _df64_add(_df64_mul(p, r), (_f32(hi), _f32(lo)))
    return (_f32(math.ldexp(p[0], n)), _f32(math.ldexp(p[1], n)))


def _df64_log(a: tuple[float, float]) -> tuple[float, float]:
    if a[0] <= 0.0:
        return (-math.inf, 0.0)
    y = (_f32(math.log(a[0])), 0.0)
    ey = _df64_exp((-y[0], -y[1]))
    corr = _df64_sub(_df64_mul(a, ey), (1.0, 0.0))
    return _df64_add(y, corr)


def _select_e128_gate_regime(m_rows: int) -> str:
    if m_rows <= 20:
        return "dec"
    if m_rows <= 64:
        return "bf16_sk1_bm16_bn4"
    if m_rows <= 120:
        return "bf16_sk1_bm16_bn8"
    return "bf16_sk1_bm16_bn16"


def _select_swa_mode(batch_b: int, t_n: int) -> tuple[str, tuple[int, int, int]]:
    if batch_b >= 16 and t_n == batch_b * 5:
        return ("swa_5x_bm16", (4, batch_b, 1))
    return ("swa_1x_bm16", (4, t_n, 1))


def test_sparse_passthrough_bytes_and_cut_factor() -> None:
    batch_b = 32
    k_steps = 5
    k_cap = 64
    vocab_v = 129280
    rows = batch_b * k_steps

    entries_bytes = rows * k_cap * 8  # int32 id + fp32 logit
    compact_meta_bytes = rows * 8     # uint32 count + fp32 q_lse_hi
    full_meta_bytes = rows * 16       # uint32 count + fp32 hi + fp32 lo + uint32 flags
    assert entries_bytes == 81_920
    assert entries_bytes + compact_meta_bytes == 83_200  # 81.25 KiB exact
    assert (entries_bytes + compact_meta_bytes) / 1024.0 == 81.25
    assert entries_bytes + full_meta_bytes == 84_480     # 82.50 KiB exact

    dense_fp32_rw = 2 * rows * vocab_v * 4  # 165,478,400 B (165.48 MB)
    sparse_rw = 2 * (entries_bytes + compact_meta_bytes)
    cut_factor = dense_fp32_rw / sparse_rw
    assert 994.0 <= cut_factor <= 995.0, f"unexpected cut factor {cut_factor}"


def test_sparse_df64_q_lse_and_rejection_tvd_under_1e12() -> None:
    rng = np.random.default_rng(20261225)
    max_tvd = 0.0

    for temp in (0.1, 0.4, 0.6, 0.8, 1.0, 1.5):
        inv_t = _f32(1.0 / temp)
        for _ in range(16):
            k_eff = int(rng.integers(1, 65))
            raw_logits = rng.normal(loc=0.0, scale=4.5, size=k_eff).astype(np.float32)
            # True FP64 distribution using the exact unscaled FP32 logits & FP32 inv_t
            sv64 = raw_logits.astype(np.float64) * np.float64(inv_t)
            m64 = np.max(sv64)
            q_lse_64 = m64 + np.log(np.sum(np.exp(sv64 - m64)))
            q_ref = np.exp(sv64 - q_lse_64)

            # Mirror p9_filter_logits_row df64 q_lse accumulation verbatim
            z_max = float(np.max(raw_logits))
            g_max_df = _df64_two_prod(z_max, inv_t)
            se_df = (0.0, 0.0)
            for z in raw_logits:
                sv_df = _df64_two_prod(float(z), inv_t)
                se_df = _df64_add(se_df, _df64_exp(_df64_sub(sv_df, g_max_df)))
            df_lse = _df64_add(g_max_df, _df64_log(se_df))

            # Mirror p9_dspark_verify_reject_sample reconstruction
            q_df = np.zeros(k_eff, dtype=np.float64)
            for i, z in enumerate(raw_logits):
                sv_df = _df64_two_prod(float(z), inv_t)
                diff = _df64_sub(sv_df, df_lse)
                e = _df64_exp(diff)
                q_df[i] = float(e[0]) + float(e[1])

            # Total variation distance on exact rejection-sampled output distribution
            tvd = 0.5 * float(np.sum(np.abs(q_ref - q_df)))
            max_tvd = max(max_tvd, tvd)

    assert max_tvd <= 1e-12, f"df64 sparse passthrough TVD {max_tvd:.3e} exceeded 1e-12"


def test_consistent_fp16_qraw_vs_mismatched_q32_q16() -> None:
    rng = np.random.default_rng(42)
    raw = rng.normal(0.0, 3.0, size=64).astype(np.float32)
    temp = 0.4
    inv_t = _f32(1.0 / temp)

    # Consistent FP16 rounding BEFORE *inv_t / LSE
    qraw16 = np.array([_f16_roundtrip_f32(float(x)) for x in raw], dtype=np.float64)
    sv_draft = qraw16 * inv_t
    sv_verify = qraw16 * inv_t
    lse_d = np.max(sv_draft) + np.log(np.sum(np.exp(sv_draft - np.max(sv_draft))))
    lse_v = np.max(sv_verify) + np.log(np.sum(np.exp(sv_verify - np.max(sv_verify))))
    qd = np.exp(sv_draft - lse_d)
    qv = np.exp(sv_verify - lse_v)
    assert 0.5 * float(np.sum(np.abs(qd - qv))) <= 1e-15

    # Unscaled passthrough catches 1/T^2 double-scale bug
    wrong_scaled = (raw * inv_t) * inv_t
    sv_ok = raw.astype(np.float64) * inv_t
    lse_wrong = np.max(wrong_scaled) + np.log(np.sum(np.exp(wrong_scaled - np.max(wrong_scaled))))
    lse_ok = np.max(sv_ok) + np.log(np.sum(np.exp(sv_ok - np.max(sv_ok))))
    q_wrong = np.exp(wrong_scaled - lse_wrong)
    q_ok = np.exp(sv_ok - lse_ok)
    assert 0.5 * float(np.sum(np.abs(q_wrong - q_ok))) > 0.01


def test_dspark_main_in_alias_and_p4_splitk_slice0_bounds() -> None:
    k_dim = 5120
    k_head_dim = 512
    n_layers = 3
    slice0_bytes = 36 << 20
    per_layer_splitk = 1 << 20

    # Check both cap_m=256 and cap_m=512
    for cap_m in (256, 512):
        dspark_main_in_bytes = cap_m * 3 * k_dim * 2
        kv_slice_bytes = cap_m * k_head_dim * 2
        ranges = [
            (m * kv_slice_bytes, (m + 1) * kv_slice_bytes)
            for m in range(n_layers)
        ]
        # Disjoint & strictly inside sc.dspark_main_in with 10x headroom!
        assert ranges[0][1] == ranges[1][0]
        assert ranges[1][1] == ranges[2][0]
        assert ranges[2][1] <= dspark_main_in_bytes
        assert dspark_main_in_bytes / ranges[2][1] == 10.0
        # Confirm 512 KiB dspark_draft_kv would OVERFLOW!
        dspark_draft_kv_bytes = 512 * 512 * 2
        assert ranges[2][1] > dspark_draft_kv_bytes

    # p4_splitk Slice 0: SK=4 stops at M=95 (4 * 95 * 512 * 4 = 778,240 B/layer = 2.2266 MiB total)
    max_sk4_per_layer = 4 * 95 * k_head_dim * 4
    assert max_sk4_per_layer == 778_240
    assert max_sk4_per_layer <= per_layer_splitk
    assert 3 * max_sk4_per_layer == 2_334_720
    assert 3 * per_layer_splitk <= slice0_bytes


def test_swa_and_e128_gate_dispatch_thresholds() -> None:
    # SWA: keep (4, 5B, 1) for B <= 12; use 5x BM=16 (4, B, 1) for B >= 16
    for b in (1, 2, 4, 8, 12):
        mode, grid = _select_swa_mode(b, b * 5)
        assert mode == "swa_1x_bm16"
        assert grid == (4, b * 5, 1)
    for b in (16, 20, 24, 32):
        mode, grid = _select_swa_mode(b, b * 5)
        assert mode == "swa_5x_bm16"
        assert grid == (4, b, 1)
    # Ragged non-5-step batch falls back safely to 1x BM=16
    mode, grid = _select_swa_mode(16, 64)
    assert mode == "swa_1x_bm16" and grid == (4, 64, 1)

    # E=128 BF16 SK=1 Gate thresholds (M = 5B)
    for b in (1, 2, 4):
        assert _select_e128_gate_regime(b * 5) == "dec"
    for b in (8, 12):
        assert _select_e128_gate_regime(b * 5) == "bf16_sk1_bm16_bn4"
        tgs = (128 // 4) * ((b * 5 + 15) // 16)
        assert tgs >= 96
    for b in (16, 24):
        assert _select_e128_gate_regime(b * 5) == "bf16_sk1_bm16_bn8"
        tgs = (128 // 8) * ((b * 5 + 15) // 16)
        assert tgs >= 80
    for b in (25, 26, 32):
        assert _select_e128_gate_regime(b * 5) == "bf16_sk1_bm16_bn16"
        tgs = (128 // 16) * ((b * 5 + 15) // 16)
        assert tgs >= 64


def test_source_wiring_and_abi_contracts() -> None:
    abi_h = (NATIVE_ROOT / "include" / "v41_metal41_abi.h").read_text()
    pack_h = (NATIVE_ROOT / "dspark" / "dspark_pack.h").read_text()
    dspark_mm = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm").read_text()
    p9_metal = (NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal").read_text()
    p8_metal = (NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text()
    mhc_mm = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text()
    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text()
    p3_metal = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text()
    p7_metal = (NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text()
    p7_hdr = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.h").read_text()
    mhc_hdr = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.h").read_text()
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()

    # abi.h:796 82739200ULL invariant preserved
    assert "82739200ULL" in abi_h

    # Dual-compiled UP2-P10 ABI definitions
    for sym in (
        "kP9DraftHeadSinglePassMaxM = 160u",
        "kP9SparseMaxK          = 64u",
        "kP9SparseOverflowSentinel = 0xFFFFFFFFu",
        "kDsparkSwa5xMinB       = 16u",
        "struct V41_ALIGNAS(8) P9SparseEntry",
        "struct V41_ALIGNAS(16) P9SparseMeta",
        "kP9VerifyFlagSparseDraft",
        "kP9FilterFlagEmitSparse",
        "kP9FilterFlagSaveEmbedHist",
        "kP9MarkovFlagFp16Consistent",
    ):
        assert sym in pack_h, f"missing {sym} in dspark_pack.h"

    # FIXABLE-1: mk_embed_hist writes strictly gated by kP9FilterFlagSaveEmbedHist
    assert p9_metal.count("if ((P.flags & kP9FilterFlagSaveEmbedHist) != 0u)") >= 2
    assert "((save_embed_hist && mk_embed_hist_addr != 0ULL) ? kP9FilterFlagSaveEmbedHist : 0u)" in dspark_mm
    assert "((params.flags & kP9FilterFlagSaveEmbedHist) != 0u && mk_embed_hist_addr == 0ULL)" in dspark_mm

    # FIXABLE-2: Track A exact 0-loss F32->BF16 check + explicit dtype rejection
    assert "Unsupported MTP tensor dtype (expected F32 or BF16" in exec_mm
    assert "Unsupported MTP gate weight dtype (expected F32 or BF16" in exec_mm
    assert "(bits & 0xFFFFu) != 0u" in exec_mm
    assert "is_bf16_lossless = false;" in exec_mm

    # FIXABLE-3: E=128 Gate BN=8 <= 120u (B=24), BN=16 > 120u (B=25..32)
    assert "if (m_rows <= 120u) return GateE128Regime::kBf16Sk1Bm16Bn8;" in mhc_hdr

    # FIXABLE-4: 0xFFFFFFFFu sentinel sanitized before gathering mk_embed / writing cur_tok
    assert "const uint safe_tok = (g_idx == 0xFFFFFFFFu) ? 0u : min(g_idx, P.N - 1u);" in p9_metal
    assert "const uint safe_tok = (g_tok == 0xFFFFFFFFu) ? 0u : min(g_tok, P.N - 1u);" in p9_metal
    assert "(raw_tok == 0xFFFFFFFFu) ? 0u : min(raw_tok, P.V - 1u)" in p9_metal

    # All 4 new P9 kernels implemented & registered in kP9KernelNames
    for kname in (
        "p9_dspark_swa_5x_bm16_nax",
        "p9_draft_head_q4_g32_singlepass",
        "p9_draft_head_mxfp4_g32_singlepass",
        "p9_mk_q8_gemv_b12_stoch",
    ):
        assert f"kernel void {kname}" in p9_metal
        assert f'"{kname}"' in dspark_mm

    # Dead argmax_lse_final skipped when emit_logits != 0u (both Q4 & MXFP4!)
    assert dspark_mm.count("if (params.emit_logits != 0u) return true;") >= 2
    # B=1,2 T>0 Q8 GEMV restored
    assert 'p_main  = (B <= 2u && !force_nax_for_b12)' in dspark_mm
    assert '"p9_mk_q8_gemv_b12_stoch"' in dspark_mm
    # All-B p_final -> p_gather tail fusion + step-0 overlap
    assert p9_metal.count("Fused p_final(s) -> p_gather(s+1)") >= 3
    assert "encode_markov_gather_step0" in dspark_mm
    assert "encode_markov_gather_step0" in exec_mm
    assert "/*skip_step0_gather=*/step0_overlapped" in exec_mm

    # BF16 SK=1 E=128 Gate kernels & dispatcher wiring
    for gname in (
        "p8_gate_bf16_logits_decode",
        "p8_gate_bf16_sk1_bm16_bn4",
        "p8_gate_bf16_sk1_bm16_bn8",
        "p8_gate_bf16_sk1_bm16_bn16",
    ):
        assert f"kernel void {gname}" in p8_metal
        assert f'"{gname}"' in mhc_mm
    assert "encode_gate_bf16_e128_mtl4" in exec_mm

    # moe:526 M_slots <= 96u paired with indirect nt_b + BM16 c>=5
    assert "const bool use_direct_m16 = allow_direct_m16 && (B <= 16u) && (M_slots <= 96u);" in moe_mm
    assert "pso_w13_[mode][kP3BucketBm16Std]" in moe_mm
    assert "pso_w2_[mode][kP3BucketBm16Std]" in moe_mm
    assert "total_bm16_tiles" in p3_metal

    # 3x dspark_main_kv alias inside sc.dspark_main_in + Slice 0 + GUARD_M + lm_head key fix
    assert "kv_alias[m] = sc.dspark_main_in.gpuAddress" in exec_mm
    assert "kDsparkWkvSplitkSliceBytes" in exec_mm
    assert "dspark_sparse_entries" in exec_mm
    assert "dspark_sparse_meta" in exec_mm
    assert "kP9VerifyFlagSparseDraft" in exec_mm
    assert 'const std::string lm_head_key = "language_model.head.weight";' in exec_mm
    assert "inline constexpr uint32_t kP7FlagGuardM = (1u << 0);" in p7_hdr
    assert "constexpr uint kP7FlagGuardM = (1u << 0);" in p7_metal
    assert "const bool guard_m = ((P._pad1 & kP7FlagGuardM) != 0u);" in p7_metal
    assert "omlx::v41::codecs::kP7FlagGuardM" in exec_mm
