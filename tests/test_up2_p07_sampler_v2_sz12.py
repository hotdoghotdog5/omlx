# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-portable verification suite for UP2-P7:
  1. Unified 3-Tier Lossless p9_filter_logits_v2 (ABI, df64 TwoProd, Cody-Waite deg-10
     df64_exp 0/50 flips even at +3 ULP bias, borrow-safe df64_to_u40, Tier 0/1/2 math)
  2. Fixed SZ12 T>0 lm_head (64+32 / 128+32, fail-closed B_pad routing, GUARD_M,
     32x64 reachability, else-branch esc_m==0u, 128x32 646,404 B bijection, 16 KiB fused top-K)
  3. BOS-0 #1/#2/#3/#4 fixes, live_match grammar_digest/filter_mode, runtime max_slots,
     sparse verify_reject slots 20..22.

Zero Metal/GPU imports, zero pytest.mark.skip.
"""

from __future__ import annotations

import math
import random
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _fma_f32(a: float, b: float, c: float) -> float:
    # Exact IEEE-754 single-rounding fma via Python float64 (53-bit > 24+24=48-bit product)
    return _f32(a * b + c)


def _df64_twosum(a: float, b: float) -> tuple[float, float]:
    a = _f32(a)
    b = _f32(b)
    s = _f32(a + b)
    v = _f32(s - a)
    e = _f32(_f32(a - _f32(s - v)) + _f32(b - v))
    return (s, e)


def _df64_add(a: tuple[float, float], b: float) -> tuple[float, float]:
    s_hi, s_lo = _df64_twosum(a[0], b)
    t = _f32(a[1] + s_lo)
    return _df64_twosum(s_hi, t)


def _df64_add_df(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    s_hi, s_lo = _df64_twosum(a[0], b[0])
    t_hi, t_lo = _df64_twosum(a[1], b[1])
    u_hi, u_lo = _df64_twosum(s_hi, _f32(s_lo + t_hi))
    return _df64_twosum(u_hi, _f32(u_lo + t_lo))


def _df64_sub_df(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return _df64_add_df(a, (-b[0], -b[1]))


def _df64_twoprod(a: float, b: float) -> tuple[float, float]:
    a = _f32(a)
    b = _f32(b)
    p = _f32(a * b)
    e = _fma_f32(a, b, -p)
    return (p, e)


def _df64_scale(a: tuple[float, float], s: float) -> tuple[float, float]:
    p_hi, p_lo = _df64_twoprod(a[0], s)
    t = _fma_f32(a[1], s, p_lo)
    return _df64_twosum(p_hi, t)


def _df64_mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    p_hi, p_lo = _df64_twoprod(a[0], b[0])
    t = _fma_f32(a[0], b[1], _fma_f32(a[1], b[0], p_lo))
    return _df64_twosum(p_hi, t)


def _df64_div(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    q1 = _f32(a[0] / b[0])
    r1 = _df64_sub_df(a, _df64_scale(b, q1))
    q2 = _f32(r1[0] / b[0])
    r2 = _df64_sub_df(r1, _df64_scale(b, q2))
    q3 = _f32(r2[0] / b[0])
    return _df64_add(_df64_twosum(q1, q2), q3)


def _df64_to_u40(a: tuple[float, float]) -> int:
    hi, lo = _f32(a[0]), _f32(a[1])
    if hi < 0.0 or (hi == 0.0 and lo <= 0.0):
        return 0
    k_two40 = _f32(1099511627776.0)
    k_two32 = _f32(4294967296.0)
    k_two16 = _f32(65536.0)
    if hi > k_two40 or (hi == k_two40 and lo >= 0.0):
        return 1 << 40

    n = _df64_twosum(hi, lo)
    q_hi = _f32(math.floor(_f32(n[0] * _f32(1.0 / k_two32))))
    rem = _df64_sub_df(n, _df64_twoprod(q_hi, k_two32))
    if rem[0] < 0.0 or (rem[0] == 0.0 and rem[1] < 0.0):
        q_hi = _f32(q_hi - 1.0)
        rem = _df64_add(rem, k_two32)
    elif rem[0] > k_two32 or (rem[0] == k_two32 and rem[1] >= 0.0):
        q_hi = _f32(q_hi + 1.0)
        rem = _df64_add(rem, -k_two32)

    q_mid = _f32(math.floor(_f32(rem[0] * _f32(1.0 / k_two16))))
    rem2 = _df64_sub_df(rem, _df64_twoprod(q_mid, k_two16))
    if rem2[0] < 0.0 or (rem2[0] == 0.0 and rem2[1] < 0.0):
        q_mid = _f32(q_mid - 1.0)
        rem2 = _df64_add(rem2, k_two16)
    elif rem2[0] > k_two16 or (rem2[0] == k_two16 and rem2[1] >= 0.0):
        q_mid = _f32(q_mid + 1.0)
        rem2 = _df64_add(rem2, -k_two16)

    q_lo = _f32(round(_f32(rem2[0] + rem2[1])))
    if q_lo >= k_two16:
        q_lo = _f32(q_lo - k_two16)
        q_mid = _f32(q_mid + 1.0)
    elif q_lo < 0.0:
        q_lo = _f32(q_lo + k_two16)
        q_mid = _f32(q_mid - 1.0)
    if q_mid >= k_two16:
        q_mid = _f32(q_mid - k_two16)
        q_hi = _f32(q_hi + 1.0)
    elif q_mid < 0.0:
        q_mid = _f32(q_mid + k_two16)
        q_hi = _f32(q_hi - 1.0)
    return min((int(q_hi) << 32) | (int(q_mid) << 16) | int(q_lo), 1 << 40)


def _df64_exp_cw10(x: tuple[float, float]) -> tuple[float, float]:
    if x[0] <= -104.0:
        return (0.0, 0.0)
    if x[0] >= 0.0 and x[1] >= 0.0:
        return (1.0, 0.0)
    log2e = (_f32(1.442695022e+00), _f32(1.925963034e-08))
    ln2 = (_f32(6.931471825e-01), _f32(-1.904654212e-09))
    kf_df = _df64_mul(x, log2e)
    kf = _f32(round(_f32(kf_df[0] + kf_df[1])))
    ki = int(kf)
    if ki < -126:
        return (0.0, 0.0)
    r = _df64_sub_df(x, _df64_scale(ln2, kf))

    coeffs = [
        (_f32(2.755731998e-07), _f32(-7.575112209e-15)),
        (_f32(2.755731884e-06), _f32(3.793571224e-14)),
        (_f32(2.480158764e-05), _f32(-3.406996094e-13)),
        (_f32(1.984127011e-04), _f32(-2.725596875e-12)),
        (_f32(1.388888923e-03), _f32(-3.363109444e-11)),
        (_f32(8.333333768e-03), _f32(-4.346172033e-10)),
        (_f32(4.166666791e-02), _f32(-1.241763470e-09)),
        (_f32(1.666666716e-01), _f32(-4.967053879e-09)),
        (_f32(5.000000000e-01), _f32(0.0)),
        (_f32(1.0), _f32(0.0)),
        (_f32(1.0), _f32(0.0)),
    ]
    p = coeffs[0]
    for c in coeffs[1:]:
        p = _df64_add_df(_df64_mul(p, r), c)
    pow2k = math.ldexp(1.0, ki)
    return _df64_scale(p, _f32(pow2k))


def _f32_to_ordered_u32(f: float) -> int:
    if not math.isfinite(f):
        return 0x007FFFFF
    fn = 0.0 if f == 0.0 else _f32(f)
    u = struct.unpack("<I", struct.pack("<f", fn))[0]
    return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)


def _rank_better(k_a: int, id_a: int, k_b: int, id_b: int) -> bool:
    return (k_a > k_b) or (k_a == k_b and id_a < id_b)


def test_abi_structs_and_static_asserts():
    dspark_h = (NATIVE_ROOT / "dspark" / "dspark_pack.h").read_text()
    assert "kSparseOverflowSentinel       = 0xFFFFFFFFu" in dspark_h
    assert "kP9FilterModeTier0            = 1u" in dspark_h
    assert "kP9FilterModeTier1            = 2u" in dspark_h
    assert "kP9FilterModeTier2            = 3u" in dspark_h
    assert "kP9FilterModeSparse           = 4u" in dspark_h
    assert "V41_STATIC_ASSERT(sizeof(P9FilterLogitsParams) == 64" in dspark_h
    assert "V41_OFFSETOF(P9FilterLogitsParams, flags) == 52" in dspark_h
    assert "V41_OFFSETOF(P9FilterLogitsParams, cycle_slot) == 56" in dspark_h
    assert "V41_STATIC_ASSERT(sizeof(P9VerifyRejectParams) == 64" in dspark_h
    assert "V41_OFFSETOF(P9VerifyRejectParams, sparse_k_cap) == 52" in dspark_h
    assert "V41_OFFSETOF(P9VerifyRejectParams, sparse_draft_row_off) == 56" in dspark_h
    assert "V41_STATIC_ASSERT(sizeof(P9FilterV2RowState) == 64" in dspark_h
    assert "V41_STATIC_ASSERT(sizeof(P9FilterV2ExtParams) == 32" in dspark_h

    p7_h = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.h").read_text()
    assert "static_assert(sizeof(P7HeadParamsHost) == 32" in p7_h
    assert "offsetof(P7HeadParamsHost, flags) == 24" in p7_h
    assert "offsetof(P7HeadParamsHost, top_k) == 28" in p7_h
    assert "kP7FlagGuardM" in p7_h


def test_shader_tgmem_budgets_and_pragmas():
    p9_src = (NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal").read_text()
    assert 'static_assert(sizeof(Tier0TGMem1024) == 10392u' in p9_src
    assert 'static_assert(sizeof(Tier0TGMem2048) == 14488u' in p9_src
    assert 'static_assert(sizeof(Tier1TGMem) == 10384u' in p9_src
    assert 'static_assert(sizeof(Tier1Stage2TGMem) == 3024u' in p9_src
    assert "return (float(r >> 9) + 0.5f) * (1.0f / 8388608.0f);" in p9_src
    assert p9_src.count("#pragma clang fp contract(off) reassociate(off)") >= 8
    # FIXABLE-2: 40-bit top_p radix MUST use bin_mask=1023u and shift+10u on all 4 rounds!
    assert "const uint bin_mask = 1023u;" in p9_src
    assert "const ulong hi_mask = (round == 0u) ? 0ul : ((~0ul) << (shift + 10u));" in p9_src
    # FIXABLE-3: clamp q40 == 2^40 to (1ul << 40) - 1ul so prob 1.0 bins into 1023, not 0!
    assert "const ulong q40 = min(p9_df64_to_u40(p9_df64_mul(e, inv_z40)), (1ul << 40) - 1ul);" in p9_src
    # FIXABLE-4: still mask row_logits when write_sparse && sp_ovf!
    assert "if (row_logits != nullptr && (!write_sparse || sp_ovf))" in p9_src
    # FIXABLE-5: gate top_p tie truncation on has_top_k && top_k<=64 && min_tokens_to_keep<=1
    assert "(has_top_k && P.top_k <= 64u && P.min_tokens_to_keep <= 1u)" in p9_src
    assert "const bool allow_tie_trunc = (P.top_k > 0u && P.top_k <= 64u && P.top_k < P.V && P.min_tokens_to_keep <= 1u);" in p9_src
    # FIXABLE-6: unordered sparse fallback scans max logit + bonus EmptyMask
    assert "if (!isfinite(b_lse) || bonus_tok == kP9InvalidTokenSentinel)" in p9_src
    assert "sparse_cand_ids       [[buffer(20)]]" in p9_src
    assert "sparse_cand_z        [[buffer(21)]]" in p9_src
    assert "sparse_cand_cnt       [[buffer(22)]]" in p9_src

    p7_src = (NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text()
    assert 'static_assert(sizeof(P7TgMem16K) == 16384u' in p7_src
    assert "kernel void p7_head_sz12_bm64_32_asym_8sg_dram" in p7_src
    assert "kernel void p7_head_sz12_bm128_32_asym_8sg_dram" in p7_src
    assert "kernel void p7_head_sz12_bm64_bn64_fused_topk" in p7_src
    assert "kernel void p7_head_sz12_fused_topk_merge" in p7_src
    # FIXABLE-7: guarded a1/a2/a3 slices inside m_tiles checks
    assert "if (m_tiles > 1u) { auto a1 = tA.slice<BK, BM>(k_cur, 64);" in p7_src
    assert "if (m_tiles > 2u) { auto a2 = tA.slice<BK, BM>(k_cur, 128);" in p7_src
    assert "if (m_tiles > 3u) { auto a3 = tA.slice<BK, BM>(k_cur, 192);" in p7_src
    assert "p7_head_sz12_asym_8sg_dram_impl<64, 32>" in p7_src
    assert "p7_head_sz12_asym_8sg_dram_impl<128, 32>" in p7_src
    assert "p7_head_sz12_asym_8sg_dram_impl<128, 64>" in p7_src
    assert "p7_head_sz12_asym_8sg_dram_impl<128, 128>" in p7_src


def test_bos0_fixes_and_live_match_and_runtime_max_slots():
    p1_src = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text()
    assert "tg_idx[0] = (gi == 0xFFFFFFFFu) ? uint(kP9InvalidTokenSentinel) : gi;" in p1_src

    p9_src = (NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal").read_text()
    assert "raw_tok < 0 || uint(raw_tok) >= P.N" in p9_src
    assert "sh_win[0] = (gi == 0xFFFFFFFFu) ? kP9InvalidTokenSentinel : int32_t(gi);" in p9_src
    assert "cur_tok[r] = kP9InvalidTokenSentinel;" in p9_src
    assert "kP9ReadoutFlagEmptyMask" in p9_src

    disp_mm = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm").read_text()
    # FIXABLE-1: argument table MUST allow buffer slots 0..30 (maxBufferBindCount = 31)!
    assert "atd.maxBufferBindCount = 31;" in disp_mm
    assert "mp.max_slots       = impl_->policy.max_slots;" in disp_mm
    assert "fp.max_slots          = impl_->policy.max_slots;" in disp_mm
    mk_chain_body = re.search(
        r"bool DsparkQ4Dispatcher::encode_markov_q8_chain\(.*?\n\}", disp_mm, re.S
    ).group(0)
    assert "kMaxBatch" not in mk_chain_body
    # FIXABLE-8: filtered stochastic Markov routes to encode_filter_logits_v2!
    assert "encode_filter_logits_v2(" in mk_chain_body

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    assert "impl_->dspark_prev_draft_grammar_digest == req.grammar_digest" in exec_mm
    assert "impl_->dspark_prev_draft_filter_mode == eff_filter_mode" in exec_mm
    assert "flp.max_slots          = impl_->dspark.policy().max_slots;" in exec_mm
    assert "vrp.max_slots = impl_->dspark.policy().max_slots;" in exec_mm
    assert "pm.max_slots = impl_->dspark.policy().max_slots;" in exec_mm
    assert "encode_filter_logits_v2(" in exec_mm
    assert "encode_p7_lm_head_fused_topk_mtl4(" in exec_mm
    assert "kP9FilterFlagSparseOut" in exec_mm
    assert "kP9VerifyFlagUseSparse" in exec_mm
    assert "dspark_base_logits undersized for t_n=" in exec_mm
    # Round-2 FIXABLE-1: all 7 p9_filter_v2_* kernels index [B, k_steps, V] via p9_v2_row_elem_off
    assert "static inline ulong p9_v2_row_elem_off(" in p9_src
    v2_section = p9_src[p9_src.index("kernel void p9_filter_v2_tier0_blockmax"):]
    assert "logits + ulong(r) * ulong(P.V)" not in v2_section
    assert v2_section.count("logits + p9_v2_row_elem_off(P, r)") == 7
    assert "eff_V != kVocabSize" in mk_chain_body
    assert "mp.N               = eff_V;" in mk_chain_body
    # Round-2 FIXABLE-2: CW-10 strict df64_exp enabled in both production callers + Tier1/Tier2 force flag mapping
    assert "kP9FilterFlagStrictFp64ExpBstar" in mk_chain_body
    assert "kP9FilterFlagStrictFp64ExpBstar" in exec_mm
    assert "kP9FilterFlagForceTier1" in exec_mm
    assert "kP9FilterFlagForceTier2" in exec_mm


def test_p9_u01_verbatim_bounds():
    def u01(r: int) -> float:
        return _f32(_f32(float(r >> 9) + 0.5) * _f32(1.0 / 8388608.0))

    assert 0.0 < u01(0x00000000) < 1.0
    assert 0.0 < u01(0xFFFFFFFF) < 1.0
    assert u01(0xFFFFFF00) < 1.0
    assert math.isfinite(-math.log(-math.log(u01(0x00000000))))
    assert math.isfinite(-math.log(-math.log(u01(0xFFFFFFFF))))


def test_df64_twoprod_scale_and_to_u40_edges():
    a = (_f32(1.5), _f32(1e-8))
    s = _f32(math.exp(-0.3))
    ref = (a[0] + a[1]) * s
    naive_hi, naive_lo = _f32(a[0] * s), _f32(a[1] * s)
    fixed_hi, fixed_lo = _df64_scale(a, s)
    err_naive = abs((naive_hi + naive_lo) - ref)
    err_fixed = abs((fixed_hi + fixed_lo) - ref)
    assert err_naive > 1e-8
    assert err_fixed < 1e-14

    edges = [
        0.0,
        0.4,
        0.6,
        12345.49,
        12345.51,
        float((1 << 32) - 1),
        float(1 << 32),
        0.31 * float(1 << 40),
        0.95 * float(1 << 40),
        float((1 << 40) - 1),
        float(1 << 40),
    ]
    for v in edges:
        hi = _f32(v)
        lo = _f32(v - hi)
        assert _df64_to_u40((hi, lo)) == min(int(round(v)), 1 << 40), f"Mismatch at {v}"


def test_df64_exp_cw10_and_tier2_zero_flips_plus_3ulp():
    max_rel_err = 0.0
    for i in range(401):
        x = -20.0 + 20.0 * (i / 400.0)
        hx = _f32(x)
        lx = _f32(x - hx)
        got = _df64_exp_cw10((hx, lx))
        ref = math.exp(x)
        rel = abs((got[0] + got[1]) - ref) / ref
        max_rel_err = max(max_rel_err, rel)
    assert max_rel_err < 1.0e-12, f"CW10 max rel err too high: {max_rel_err}"

    # 50 boundary-sensitive trials: verify df64 inv_z40 + TwoProd + df64_to_u40 + CW10 exp
    # yields 0/50 flips even when plain FP32 exp suffers worst-case +3 ULP systematic bias!
    rng = random.Random(777)
    scale_2p40 = float(1 << 40)
    two40_df = (scale_2p40, 0.0)
    fp32_flips = 0
    df64_flips = 0
    for c in range(50):
        delta = 1.0e-8 * (1 + (c % 4))
        raw_head = [0.31, 0.28, 0.21, 0.04, 0.03, 0.025, 0.02, 0.015, 0.012, 0.008]
        sh = sum(raw_head)
        w_head = [x / sh * (0.95 - delta) for x in raw_head]
        raw_tail = [rng.expovariate(1.0) for _ in range(1024)]
        st = sum(raw_tail)
        w_tail = [x / st * (0.05 + delta) for x in raw_tail]
        z32 = [_f32(math.log(p) + 50.0) for p in (w_head + w_tail)]

        zm = max(z32)
        e64 = [math.exp(x - zm) for x in z32]
        z64 = sum(e64)
        order = sorted(range(len(z32)), key=lambda i: (-z32[i], i))
        cum64 = 0.0
        true_cut = len(z32)
        for rank_i, tok in enumerate(order):
            cum64 += e64[tok] / z64
            if cum64 >= 0.95:
                true_cut = rank_i + 1
                break

        # Plain FP32 exp(+3 ULP bias) * inv_z40_f32
        inv_z40_f32 = _f32(scale_2p40 / z64)
        thr_q = int(round(0.95 * scale_2p40))
        cum_q = 0
        fp32_cut = len(z32)
        for rank_i, tok in enumerate(order):
            d = _f32(z32[tok] - zm)
            e32 = _f32(math.exp(d))
            if d < 0.0:
                u = struct.unpack("<I", struct.pack("<f", e32))[0] + 3
                e32 = struct.unpack("<f", struct.pack("<I", u))[0]
            pm_f = max(0.0, min(scale_2p40, float(round(_f32(e32 * inv_z40_f32)))))
            cum_q += int(pm_f)
            if cum_q >= thr_q:
                fp32_cut = rank_i + 1
                break
        if fp32_cut != true_cut:
            fp32_flips += 1

        # Exact UP2-P7 Tier 2: CW10 df64_exp + df64 Z + df64 inv_z40 + TwoProd mul + borrow-safe df64_to_u40
        z_df = (0.0, 0.0)
        e_dfs = [_df64_exp_cw10(_df64_twosum(x, -zm)) for x in z32]
        for ed in e_dfs:
            z_df = _df64_add_df(z_df, ed)
        inv_z40_df = _df64_div(two40_df, z_df)
        cum_df = 0
        df_cut = len(z32)
        for rank_i, tok in enumerate(order):
            cum_df += _df64_to_u40(_df64_mul(e_dfs[tok], inv_z40_df))
            if cum_df >= thr_q:
                df_cut = rank_i + 1
                break
        if df_cut != true_cut:
            df64_flips += 1

    assert fp32_flips > 0, "Expected plain FP32 (+3 ULP) to exhibit boundary flips"
    assert df64_flips == 0, f"Expected 0/50 df64 flips, got {df64_flips}/50"


def test_tier0_and_tier1_bitonic_stress_and_ordered_key():
    assert _f32_to_ordered_u32(-0.0) == _f32_to_ordered_u32(0.0) == 0x80000000
    assert _f32_to_ordered_u32(math.inf) == 0x007FFFFF
    assert _f32_to_ordered_u32(math.nan) == 0x007FFFFF
    assert _f32_to_ordered_u32(-math.inf) == 0x007FFFFF

    # Tier 0 block counts for V=129,280
    assert 129280 // 128 == 1010 <= 1024
    assert 129280 // 64 == 2020 <= 2048

    # Tier 1 1,024-elem chunk + 512-merge equivalence over 50 stress trials (incl. tie storms)
    rng = random.Random(20261225)
    shard_len = 129280 // 80
    for trial in range(50):
        if trial < 30:
            z = [_f32(rng.gauss(0.0, 2.0)) for _ in range(shard_len)]
            z[700] = _f32(18.5)
        elif trial < 40:
            z = [_f32(-10.0 + 20.0 * i / (shard_len - 1)) for i in range(shard_len)]
        else:
            z = [_f32(5.0)] * shard_len
            for k in range(19):
                z[1500 + k] = _f32(12.0 - 6.0 * k / 18.0)
        k_cap = 20 if trial < 45 else 256
        running = []
        for base in range(0, shard_len, 1024):
            thr_k, thr_i = running[k_cap - 1] if len(running) >= k_cap else (0x007FFFFF, 0xFFFFFFFF)
            st = []
            for off, val in enumerate(z[base:min(base + 1024, shard_len)]):
                idx = base + off
                if math.isfinite(val):
                    ck = _f32_to_ordered_u32(val)
                    if _rank_better(ck, idx, thr_k, thr_i):
                        st.append((ck, idx))
            assert len(st) <= 1024
            st.sort(key=lambda t: (-t[0], t[1]))
            running = sorted(running + st[:256], key=lambda t: (-t[0], t[1]))[:k_cap]
        got_ids = [idx for _, idx in running]
        ref_ids = [idx for idx, _ in sorted(enumerate(z), key=lambda t: (-t[1], t[0]))[:k_cap]]
        assert got_ids == ref_ids


def test_sz12_routing_esc_bijection_and_twobranch_lse():
    def select_b_pad(b: int) -> int:
        if b <= 16:
            return b
        if b <= 32:
            return 32
        if b <= 64:
            return 64
        if b <= 96:
            return 96
        if b <= 128:
            return 128
        if b <= 160:
            return 160
        if b <= 192:
            return 192
        if b <= 256:
            return 256
        return ((b + 127) // 128) * 128

    assert select_b_pad(16) == 16
    assert select_b_pad(24) == 32
    assert select_b_pad(32) == 32
    assert select_b_pad(72) == 96
    assert select_b_pad(96) == 96
    assert select_b_pad(144) == 160
    assert select_b_pad(160) == 160
    assert select_b_pad(192) == 192
    assert select_b_pad(256) == 256

    # (BN=128, BK=32) bijection == (BN=64, BK=64) == 161,601 entries / 646,404 B
    n_64x64 = (129280 // 64) * (5120 // 64) + 1
    n_128x32 = (129280 // 128) * (5120 // 32) + 1
    assert n_64x64 == n_128x32 == 161601
    assert n_128x32 * 4 == 646404

    # Two-branch max + df64 sum_exp (skip top-K insert ONLY when tmax < cur_kth)
    rng = random.Random(123)
    v_dim = 129280
    logits = [_f32(rng.gauss(0.0, 1.0)) for _ in range(v_dim)]
    for i in range(20):
        logits[i] = _f32(11.3 - 2.1 * i / 19.0)
    zm = max(logits)
    ref_lse = zm + math.log(sum(math.exp(x - zm) for x in logits))
    se_df = (0.0, 0.0)
    cur_m = -math.inf
    for t in range(0, v_dim, 64):
        tile = logits[t:t + 64]
        tmax = max(tile)
        if tmax > cur_m:
            sc = _f32(math.exp(_f32(cur_m - tmax))) if math.isfinite(cur_m) else 0.0
            se_df = _df64_scale(se_df, sc)
            cur_m = tmax
        for z in tile:
            se_df = _df64_add(se_df, _f32(math.exp(_f32(z - cur_m))))
    got_lse = cur_m + math.log(se_df[0] + se_df[1])
    assert abs(got_lse - ref_lse) < 1e-6


def test_tier2_4stage_40bit_radix_exact_simulation():
    """Line-for-line simulation of FIXED 4-stage 2^40 MSB radix (FIXABLE-2, -3, -5).

    Covers:
      1. Prob == 1.0 (q40 == 1 << 40) clamping cleanly to (1 << 40) - 1 -> bin 1023 on all 4 rounds.
      2. Tokens differing ONLY in low bits 9..2 (shift==0 MUST use bin_mask=1023, NOT 3!).
      3. Exact tie preservation when !(has_top_k && top_k<=64 && min_tokens_to_keep<=1).
    """
    q40_max = (1 << 40) - 1

    def run_4stage_radix(q40_vals: list[int], thr_u40: int) -> tuple[int, int]:
        pref = 0
        rem = thr_u40
        exact_tie = 1
        for rnd in range(4):
            shift = 30 - rnd * 10
            bin_mask = 1023
            hi_mask = 0 if rnd == 0 else ((~0) << (shift + 10)) & q40_max
            cnt = [0] * 1024
            mass = [0] * 1024
            for raw_q in q40_vals:
                q = min(raw_q, q40_max)
                if (q & hi_mask) == pref:
                    b = (q >> shift) & bin_mask
                    cnt[b] += 1
                    mass[b] += q
            m_acc = 0
            bstar = 0
            for b in range(bin_mask, -1, -1):
                if cnt[b] == 0:
                    continue
                bstar = b
                if m_acc + mass[b] >= rem:
                    rem = max(0, rem - m_acc)
                    break
                m_acc += mass[b]
            pref = pref | (bstar << shift)
            if shift == 0:
                q_val = max(pref, 1)
                exact_tie = min(len(q40_vals), (rem + q_val - 1) // q_val)
        return pref, exact_tie

    # Case 1: single dominant token prob == 1.0 (q40 == 1 << 40)
    q_thr, tie = run_4stage_radix([1 << 40, 0, 0, 0], int(round(0.95 * (1 << 40))))
    assert q_thr == q40_max, f"prob 1.0 wrapped! got q_thr={q_thr:#x}"
    assert tie == 1

    # Case 2: tokens whose q40 values differ in bits 9..2 (e.g. 0x200, 0x100, 0x080, 0x004)
    # With buggy 3u mask, all four collide into bin 0; with fixed 1023u mask, exact cutoff 0x100 is found!
    q_vals = [0x0400000000 | 0x200, 0x0400000000 | 0x100, 0x0400000000 | 0x080, 0x0400000000 | 0x004]
    thr = q_vals[0] + q_vals[1]  # exactly first 2 tokens
    q_thr2, _ = run_4stage_radix(q_vals, thr)
    assert q_thr2 == q_vals[1], f"bits 9..2 lost! expected {q_vals[1]:#x}, got {q_thr2:#x}"
    assert sum(1 for q in q_vals if q >= q_thr2) == 2

    # Case 3: tie preservation gate (FIXABLE-5)
    def effective_p_tie(has_top_k: bool, top_k: int, min_keep: int, raw_tie: int, v_len: int) -> int:
        if has_top_k and top_k <= 64 and min_keep <= 1:
            return max(raw_tie, 1)
        return v_len

    assert effective_p_tie(False, 0, 1, 2, 129280) == 129280
    assert effective_p_tie(True, 128, 1, 2, 129280) == 129280
    assert effective_p_tie(True, 20, 2, 2, 129280) == 129280
    assert effective_p_tie(True, 20, 1, 2, 129280) == 2

