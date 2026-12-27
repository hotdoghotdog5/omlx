# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-safe unit & regression tests for Campaign UP-5 Pillar UP5-P4.

ZERO hard imports of `mlx`, `torch`, or macOS-only `.so` extensions.
ZERO `pytest.mark.skip` calls.
"""

from __future__ import annotations

import math
import random
import struct
from collections.abc import Sequence
from pathlib import Path

from omlx.speculative.up5.adaptive_controller import (
    BSS_COLLAPSE_THRESHOLD,
    CONF_LOGITS_MAX_K,
    DEFAULT_ADASERVE_SLO_MS,
    K0_COOLDOWN_BASE,
    K0_COOLDOWN_MAX,
    K0_MAX_PROBE_INTERVAL,
    K0_MIN_PROBE_INTERVAL,
    K0_STEALTH_CAP_1PCT,
    LUT_CELLS,
    RLS_DIM,
    RLS_STATE_BYTES,
    TILE_LATTICE_13,
    VERIFY_CAPTURE_CAP_M,
    K0WakeController,
    K0WakeReason,
    RlsLatencyModel9,
    SlotAction,
    UncensoredHierPlattCalibeater,
    base_rt2_verify_ms,
    build_tile_lattice_13,
    draft_dfly2_native_ms,
    entropy_h1_from_logits,
    entropy_h1_from_su,
    entropy_h_inf,
    entropy_h_inf_from_logits,
    load_up5_native_controller,
    plan_fast_k_coupled,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def _make_slot_menu(
    p_cond: Sequence[float],
    block_size: int = 16,
    allow_mode_a: bool = True,
    mode_a_len: int = 0,
    mode_a_acc: float = 0.90,
    tree_gain: float = 0.0,
) -> list[SlotAction]:
    acts: list[SlotAction] = [SlotAction(m_rows=1, k_neural_p1=0, tree_nodes=0, n_loops=0, exp_tau=1.0)]
    if allow_mode_a and mode_a_len > 0:
        surv = 1.0
        et = 1.0
        for d in range(1, min(mode_a_len, 28) + 1):
            surv *= mode_a_acc
            et += surv
            acts.append(SlotAction(m_rows=1 + d, k_neural_p1=0, tree_nodes=0, n_loops=0, exp_tau=et))
    surv = 1.0
    et = 1.0
    for k in range(1, block_size):
        p = p_cond[min(k - 1, len(p_cond) - 1)]
        surv *= p
        et += surv
        acts.append(SlotAction(m_rows=1 + k, k_neural_p1=k, tree_nodes=0, n_loops=1, exp_tau=et))
        if tree_gain > 0.0 and k >= 3 and (1 + k + 2) <= 32:
            acts.append(
                SlotAction(
                    m_rows=1 + k + 2,
                    k_neural_p1=k,
                    tree_nodes=2,
                    n_loops=1,
                    exp_tau=et + tree_gain * (k / 16.0),
                )
            )
    return acts


def _solve_exact_dp_oracle(
    menus: Sequence[Sequence[SlotAction]],
    mean_ctx: float,
    max_ctx: float,
    is_stochastic: bool,
    slo_ms: float = DEFAULT_ADASERVE_SLO_MS,
    block_size: int = 16,
    max_ctx_weight: float = 0.5,
) -> tuple[float, int, int, int, float]:
    b = len(menus)
    t_ar = base_rt2_verify_ms(b, b, mean_ctx, max_ctx, max_ctx_weight, is_stochastic, False)
    best_tps = float(b) / t_ar
    best_m, best_k, best_bd, best_ms = b, 0, 0, t_ar
    snaps = build_tile_lattice_13(b, VERIFY_CAPTURE_CAP_M)
    if not snaps:
        return best_tps, best_m, best_k, best_bd, best_ms
    m_max = max(snaps)

    for k1_cap in range(block_size):
        for allow_tree in ((0,) if k1_cap == 0 else (0, 1)):
            tables: list[dict[int, SlotAction]] = []
            for i in range(b):
                bm: dict[int, SlotAction] = {}
                for a in menus[i]:
                    if a.n_loops > 1:
                        continue
                    if not allow_tree and a.tree_nodes > 0:
                        continue
                    k_eff = 0 if a.n_loops == 0 else min(block_size - 1, a.k_neural_p1)
                    if k_eff > k1_cap:
                        continue
                    if a.m_rows not in bm or a.exp_tau > bm[a.m_rows].exp_tau:
                        bm[a.m_rows] = a
                tables.append(bm)
            dp = [-1e18] * (m_max + 1)
            dp[0] = 0.0
            bptr: list[list[int]] = []
            for i in range(b):
                ndp = [-1e18] * (m_max + 1)
                bp = [-1] * (m_max + 1)
                items = list(tables[i].items())
                hi = m_max - (b - 1 - i)
                for mp in range(i, hi + 1):
                    vp = dp[mp]
                    if vp < -1e17:
                        continue
                    for ri, act in items:
                        mn = mp + ri
                        if mn <= hi:
                            cv = vp + act.exp_tau
                            if cv > ndp[mn]:
                                ndp[mn] = cv
                                bp[mn] = ri
                dp = ndp
                bptr.append(bp)
            for ms in snaps:
                if dp[ms] < -1e17:
                    continue
                acts: list[SlotAction] = []
                rem = ms
                ok = True
                for i in range(b - 1, -1, -1):
                    ri = bptr[i][rem]
                    if ri <= 0:
                        ok = False
                        break
                    acts.append(tables[i][ri])
                    rem -= ri
                if not ok:
                    continue
                bd = sum(1 for a in acts if a.n_loops >= 1 and a.k_neural_p1 > 0)
                k_act = max((a.k_neural_p1 for a in acts if a.n_loops >= 1), default=0)
                ht = any(a.tree_nodes > 0 for a in acts)
                tv = base_rt2_verify_ms(b, ms, mean_ctx, max_ctx, max_ctx_weight, is_stochastic, ht)
                td = draft_dfly2_native_ms(bd, k_act, block_size)
                tt = tv + td
                if tt <= slo_ms and (dp[ms] / tt) > best_tps:
                    best_tps = dp[ms] / tt
                    best_m, best_k, best_bd, best_ms = ms, k_act, bd, tt
    return best_tps, best_m, best_k, best_bd, best_ms


def test_entropy_shift_invariance_and_h1_cancellation() -> None:
    rng = random.Random(42)
    base_logits = [rng.gauss(0.0, 2.5) for _ in range(2048)]
    base_logits[17] = 7.5
    h_inf_ref = entropy_h_inf_from_logits(base_logits, temperature=1.0)
    h1_ref = entropy_h1_from_logits(base_logits, temperature=1.0)
    assert h_inf_ref > 0.0
    assert h1_ref > h_inf_ref

    for shift in (-10000.0, -100.0, 0.0, 20.0, 10000.0):
        shifted = [z + shift for z in base_logits]
        assert abs(entropy_h_inf_from_logits(shifted) - h_inf_ref) < 1e-10
        assert abs(entropy_h1_from_logits(shifted) - h1_ref) < 1e-10

    # Verify FP32 streaming H_1 = log(S) - U/S dramatically beats naive (lse - U/S) - zmax!
    shift = 10000.0
    z_f32 = [_f32(z + shift) for z in base_logits]
    z_max = max(z_f32)
    h1_ref_f32_in = entropy_h1_from_logits(z_f32, temperature=1.0)
    s_f32 = _f32(0.0)
    u_f32 = _f32(0.0)
    for zv in z_f32:
        d = _f32(zv - z_max)
        e = _f32(math.exp(d))
        s_f32 = _f32(s_f32 + e)
        u_f32 = _f32(u_f32 + _f32(d * e))
    h1_stream = entropy_h1_from_su(s_f32, u_f32)
    lse_f32 = _f32(z_max + _f32(math.log(s_f32)))
    h1_naive = _f32(_f32(lse_f32 - _f32(u_f32 / s_f32)) - z_max)
    err_stream = abs(h1_stream - h1_ref_f32_in)
    err_naive = abs(h1_naive - h1_ref_f32_in)
    assert err_stream < 1e-4
    assert err_stream * 50.0 < err_naive  # >50x smaller cancellation error at |shift|=10,000!

    # Matching-domain temperature scaling check: H_inf(p_T=0.6) != lse(p_T=0.6) - z_max_unscaled
    h_inf_t06 = entropy_h_inf_from_logits(base_logits, temperature=0.6)
    z_max_unscaled = max(base_logits)
    z_max_scaled = z_max_unscaled / 0.6
    lse_scaled = z_max_scaled + math.log(
        sum(math.exp((z - z_max_unscaled) / 0.6) for z in base_logits)
    )
    assert abs(entropy_h_inf(lse_scaled, z_max_scaled) - h_inf_t06) < 1e-12
    assert abs(entropy_h_inf(lse_scaled, z_max_unscaled) - h_inf_t06) > 4.0

    # Non-finite guards
    assert entropy_h_inf(float("nan"), 1.0) == 0.0
    assert entropy_h_inf(float("-inf"), float("-inf")) == 0.0
    assert entropy_h1_from_su(0.0, 0.0) == 0.0
    assert entropy_h1_from_su(float("inf"), -1.0) == 0.0


def test_fast_hull_vs_exact_dp_and_mode_a_subsnap() -> None:
    rng = random.Random(2026)
    assert TILE_LATTICE_13 == (16, 32, 48, 64, 96, 128, 144, 160, 192, 256, 320, 384, 512)

    # Check B=4 and B=8 optimality gap against exact 2-level DP oracle
    for b in (4, 8):
        menus = [
            _make_slot_menu(
                [max(0.15, min(0.95, 0.72 + rng.uniform(-0.20, 0.15))) for _ in range(16)],
                allow_mode_a=(i % 2 == 0),
                mode_a_len=rng.randint(4, 14) if i % 2 == 0 else 0,
                tree_gain=0.18 if i % 3 == 0 else 0.0,
            )
            for i in range(b)
        ]
        fast = plan_fast_k_coupled(
            menus, mean_ctx=4096.0, max_ctx=32768.0, is_stochastic=False, slo_ms=200.0
        )
        dp_tps, _, _, _, _ = _solve_exact_dp_oracle(
            menus, mean_ctx=4096.0, max_ctx=32768.0, is_stochastic=False, slo_ms=200.0
        )
        assert fast.slo_ok
        assert fast.total_ms <= 200.0 + 1e-9
        assert fast.m_total <= 512
        gap_pct = 100.0 * (dp_tps - fast.tps) / dp_tps
        assert gap_pct < 0.8

    # Explicit Mode-A M <= m_s sub-snap check (B=8, Mode-A maxes at M=55 < 64)
    # 7 slots with max R=7 (m_rows=7) + 1 slot with max R=6 -> total max Mode-A M = 55 < 64
    subsnap_menus = [
        _make_slot_menu([0.10] * 16, allow_mode_a=True, mode_a_len=(6 if i < 7 else 5), mode_a_acc=0.96)
        for i in range(8)
    ]
    sub_plan = plan_fast_k_coupled(
        subsnap_menus, mean_ctx=4096.0, max_ctx=4096.0, is_stochastic=False, slo_ms=200.0
    )
    assert sub_plan.b_draft == 0
    assert sub_plan.m_total == 55
    assert sub_plan.tps > 0.0


def test_adaserve_coupled_slo_vs_fixed_14ms() -> None:
    rng = random.Random(12345)
    # 20 heterogeneous B=32 trials under hard AdaServe <= 200 ms SLO
    for _ in range(20):
        menus = [
            _make_slot_menu(
                [max(0.10, min(0.95, 0.70 + rng.uniform(-0.30, 0.20))) for _ in range(16)],
                allow_mode_a=(rng.random() < 0.45),
                mode_a_len=rng.randint(5, 20),
                tree_gain=0.15 if rng.random() < 0.35 else 0.0,
            )
            for _ in range(32)
        ]
        plan = plan_fast_k_coupled(
            menus,
            mean_ctx=8192.0,
            max_ctx=65536.0,
            is_stochastic=False,
            slo_ms=DEFAULT_ADASERVE_SLO_MS,
        )
        assert plan.slo_ok
        assert plan.total_ms <= DEFAULT_ADASERVE_SLO_MS + 1e-9
        assert plan.verify_ms + plan.draft_ms == plan.total_ms

    # Exact draft_ms coupling beats constant 14.0 ms reserve on Mode A (0.00 ms draft!)
    code_mode_a = [
        _make_slot_menu([0.20] * 16, allow_mode_a=True, mode_a_len=16, mode_a_acc=0.95)
        for _ in range(32)
    ]
    exact_p = plan_fast_k_coupled(
        code_mode_a, mean_ctx=16384.0, max_ctx=16384.0, is_stochastic=False, slo_ms=150.0
    )
    # Under constant 14.0 ms reserve, verify is forced <= 136 ms (M<=64) instead of M=96!
    assert exact_p.b_draft == 0
    assert exact_p.draft_ms == 0.0
    assert exact_p.m_total >= 96
    assert exact_p.total_ms <= 150.0

    # At B_d=32, k1=15 true draft cost > 14.0 ms (17.58 ms), proving constant 14 ms would breach SLO!
    assert draft_dfly2_native_ms(32, 15, 16) > 14.0
    assert draft_dfly2_native_ms(0, 0, 16) == 0.0


def test_rls_p9_max_ctx_and_40cell_lut() -> None:
    assert RLS_DIM == 9
    assert LUT_CELLS == 40
    assert RLS_STATE_BYTES == 2000

    rng = random.Random(77)
    rls = RlsLatencyModel9(lam=0.995, ridge=1e-3)
    # Generate w02-faithful mixed + straggler batches (1x64K..128K + (B-1)x2K)
    def _sample(is_straggler: bool):
        b = rng.choice([8, 16, 24, 32])
        m = max(b, rng.choice([64, 128, 192, 256]))
        if is_straggler:
            max_ctx = rng.uniform(65536.0, 131072.0)
            mean_ctx = (max_ctx + (b - 1) * 2048.0) / b
        else:
            mean_ctx = rng.uniform(1024.0, 8192.0)
            max_ctx = mean_ctx * rng.uniform(1.0, 1.4)
        e_uniq = rng.uniform(10.0, 80.0)
        c_mean = max(0.0, (mean_ctx - 128.0) / 1024.0)
        c_max = max(0.0, (max_ctx - 128.0) / 1024.0)
        y = (
            12.0
            + 0.45 * b
            + 0.62 * m
            + 0.12 * max(0.0, m - 192.0)
            + 1.8 * ((m + 63) // 64)
            + 0.012 * m * c_mean
            + 0.08 * b * c_mean
            + 0.032 * b * c_max
            + 0.02 * e_uniq
        )
        return (b, m, mean_ctx, max_ctx, e_uniq, y)

    train = [_sample(rng.random() < 0.35) for _ in range(400)]
    for b, m, mc, xc, eu, y in train:
        rls.update(b, m, mc, xc, eu, y)

    rls_no_max = RlsLatencyModel9(lam=0.995, ridge=1e-3)
    for b, m, mc, _xc, eu, y in train:
        rls_no_max.update(b, m, mc, mc, eu, y)

    held_out = [_sample(True) for _ in range(100)]
    err_with_max = math.sqrt(
        sum((rls.predict_raw(b, m, mc, xc, eu) - y) ** 2 for b, m, mc, xc, eu, y in held_out)
        / len(held_out)
    )
    err_no_max = math.sqrt(
        sum((rls_no_max.predict_raw(b, m, mc, mc, eu) - y) ** 2 for b, m, mc, xc, eu, y in held_out)
        / len(held_out)
    )
    assert err_with_max < 2.0
    assert err_with_max * 2.0 < err_no_max


def test_uncensored_calibeater_cusum_and_bss_collapse() -> None:
    cal = UncensoredHierPlattCalibeater()

    # 1. Right-censoring fix: k_used=6, acc_draft=2 -> MUST only observe indices 0, 1, 2!
    logits = [2.0, 1.5, 1.0, 0.8, 0.5, 0.2]
    n_obs = cal.observe_prefix(
        domain_seg=0,
        conf_logits=logits,
        k_used=6,
        acc_draft=2,
        is_stochastic=False,
        is_mode_a=False,
        is_grammar_forced=False,
    )
    assert n_obs == 3
    assert cal.skipped_censored == 3

    # 2. Mode A & grammar-forced leak guard: MUST observe 0 positions!
    assert cal.observe_prefix(0, logits, 6, 4, False, is_mode_a=True) == 0
    assert cal.observe_prefix(0, logits, 6, 4, False, is_grammar_forced=True) == 0
    assert cal.skipped_mode_a == 6
    assert cal.skipped_grammar == 6

    # 3. Per-domain_segment banking isolation
    for _ in range(30):
        cal.observe(0, 1.5, True, False)
        cal.observe(1, 1.5, False, False)
    p_seg0, _, _ = cal.predict(0, 1.5, False)
    p_seg1, _, _ = cal.predict(1, 1.5, False)
    assert p_seg0 > 0.70
    assert p_seg1 < 0.35

    # 4. CUSUM shift reset flushes stale calibeating bins!
    cal2 = UncensoredHierPlattCalibeater()
    for _ in range(40):
        cal2.observe(0, 2.0, True, False)
    resets_before = cal2.bank(0, False).cusum_resets
    for _ in range(20):
        cal2.observe(0, 2.0, False, False)
    assert cal2.bank(0, False).cusum_resets > resets_before

    # 5. BSS <= 0.02 bucket-collapse fallback (uninformative constant-wrong predictions)
    cal3 = UncensoredHierPlattCalibeater()
    rng = random.Random(99)
    for _ in range(64):
        # Deliberately anti-correlated logits -> terrible BSS <= 0.02!
        y = rng.random() < 0.5
        z = -2.0 if y else 2.0
        cal3.observe(0, z, y, True)
    p_fb, bss_val, fb_active = cal3.predict(0, 2.0, True)
    assert bss_val <= BSS_COLLAPSE_THRESHOLD
    assert fb_active is True
    assert 0.25 <= p_fb <= 0.75


def test_better_wheel_e2_k0_wakeup_mechanics_and_sim() -> None:
    # 1. Deterministic state-machine contract checks
    ctrl = K0WakeController(n_cap_stealth=0)
    ctrl.trip(init_h1=1.50)
    assert ctrl.tripped

    # Tier 0: SAM/SA >= 4 wakes to Mode A (r_probe=0, 0.00 ms neural draft)
    d_sam = ctrl.step(h1_cur=1.50, sam_sa_match_len=4)
    assert d_sam.wake and d_sam.r_probe == 0 and d_sam.reason == K0WakeReason.SAM_MODE_A
    ctrl.observe_probe_outcome(d_sam.reason, acc_draft=2)
    assert not ctrl.tripped

    # Tier 1: structural tag resets backoff and wakes at R=3
    ctrl.trip(init_h1=1.50)
    d_st = ctrl.step(h1_cur=1.50, struct_tag_hit=True)
    assert d_st.wake and d_st.r_probe == 3 and d_st.reset_backoff and d_st.reason == K0WakeReason.STRUCT

    # Tier 2: negative Delta-H1 triggers R_probe=2, does NOT reset probe_interval,
    #         and failed probes escalate non-resetting cooldown 32 -> 64 -> 128 -> 256!
    ctrl.reset()
    ctrl.trip(init_h1=1.50)
    # Push periodic probe failure first so probe_interval escalates 8 -> 16
    for _ in range(9):
        dec = ctrl.step(h1_cur=1.50)
    assert dec.reason == K0WakeReason.PERIODIC
    ctrl.observe_probe_outcome(dec.reason, acc_draft=0)
    assert ctrl.probe_interval == 16

    expected_cds = (32, 64, 128, 256, 256)
    for exp_cd in expected_cds:
        # Advance enough steps for re-arm & cooldown expiry
        fired = False
        for _ in range(300):
            d = ctrl.step(h1_cur=1.60)
            if d.wake and d.reason == K0WakeReason.PERIODIC:
                ctrl.observe_probe_outcome(d.reason, acc_draft=0)
            if ctrl.delta_cooldown == 0 and ctrl.h1_delta_armed and ctrl.steps_in_trip >= 4:
                d_dh = ctrl.step(h1_cur=0.30)  # sharp drop: dh1 = 0.30 - ~1.60 < -0.55
                if d_dh.reason == K0WakeReason.DELTA_H1:
                    assert d_dh.r_probe == 2
                    assert d_dh.reset_backoff is False
                    prev_pi = ctrl.probe_interval
                    ctrl.observe_probe_outcome(d_dh.reason, acc_draft=0)
                    assert ctrl.probe_interval == prev_pi  # NEVER resets backoff!
                    assert ctrl.delta_cooldown == exp_cd
                    fired = True
                    break
        assert fired

    # Verify raw low-H (constant H_1=0.20, zero drop) NEVER triggers Delta-H1!
    ctrl_low = K0WakeController(n_cap_stealth=0)
    ctrl_low.trip(init_h1=0.20)
    for _ in range(20):
        d = ctrl_low.step(h1_cur=0.20)
        assert d.reason != K0WakeReason.DELTA_H1
    assert K0_MIN_PROBE_INTERVAL == 8
    assert K0_MAX_PROBE_INTERVAL == 512
    assert K0_COOLDOWN_BASE == 32
    assert K0_COOLDOWN_MAX == 256
    assert K0_STEALTH_CAP_1PCT == 69

    # Optional N_cap=69 caps worst-case wait even when probe_interval=512
    ctrl_cap = K0WakeController(n_cap_stealth=K0_STEALTH_CAP_1PCT)
    ctrl_cap.trip(init_h1=1.0)
    ctrl_cap.fail_streak = 6
    ctrl_cap.probe_interval = 512
    woke = False
    for _ in range(K0_STEALTH_CAP_1PCT + 2):
        d = ctrl_cap.step(h1_cur=1.0)
        if d.wake and d.reason == K0WakeReason.PERIODIC:
            woke = True
            break
    assert woke

    # 2. Multi-seed closed-loop B=1 T=0.6 simulation (Pure HM, Osc HM, HM->Code NoStruct)
    def _sim(kind: str, seed: int) -> tuple[float, int | None]:
        rng = random.Random(seed)
        t_ar = base_rt2_verify_ms(1, 1, 4096.0, 4096.0, 0.5, True, False)
        t_p2 = base_rt2_verify_ms(1, 2, 4096.0, 4096.0, 0.5, True, False) + draft_dfly2_native_ms(1, 1, 16)
        t_p3 = base_rt2_verify_ms(1, 3, 4096.0, 4096.0, 0.5, True, False) + draft_dfly2_native_ms(1, 2, 16)
        t_r10 = base_rt2_verify_ms(1, 10, 4096.0, 4096.0, 0.5, True, True) + draft_dfly2_native_ms(1, 9, 16)
        stream: list[tuple[float, float]] = []  # (h1, p_acc)
        if kind == "pure_hm":
            for j in range(2000):
                h = max(0.05, rng.gauss(0.45, 0.12))
                if j > 0 and rng.random() < 0.08:
                    h = max(0.05, h - rng.uniform(0.65, 1.3))
                stream.append((h, 0.15))
        elif kind == "osc_hm":
            for _ in range(10):
                for _ in range(100):
                    stream.append((max(0.05, rng.gauss(1.65, 0.25)), 0.15))
                for _ in range(100):
                    stream.append((max(0.05, rng.gauss(0.42, 0.12)), 0.15))
        else:  # hm_to_code_nostruct
            for _ in range(80):
                stream.append((max(0.05, rng.gauss(1.50, 0.20)), 0.15))
            for _ in range(160):
                stream.append((max(0.05, rng.gauss(0.55, 0.15)), 0.84))

        c = K0WakeController(n_cap_stealth=0)
        c.trip(init_h1=stream[0][0])
        tot_tok = 0
        tot_ms = 0.0
        idx = 0
        first_good = 80 if kind == "hm_to_code_nostruct" else None
        wake_lag: int | None = None
        while idx < len(stream):
            h1, p_acc = stream[idx]
            if not c.tripped:
                acc = 0
                for _ in range(9):
                    if rng.random() < p_acc:
                        acc += 1
                    else:
                        break
                em = 1 + acc
                tot_tok += em
                tot_ms += t_r10
                if first_good is not None and idx >= first_good and wake_lag is None:
                    wake_lag = idx - first_good
                if acc == 0:
                    c.trip(init_h1=h1)
                idx += min(em, len(stream) - idx)
            else:
                dec = c.step(h1_cur=h1)
                if dec.wake:
                    if dec.r_probe == 2:
                        acc = 1 if rng.random() < p_acc else 0
                        tot_tok += 1 + acc
                        tot_ms += t_p2
                        c.observe_probe_outcome(dec.reason, acc)
                        idx += min(1 + acc, len(stream) - idx)
                    else:
                        acc = 0
                        for _ in range(2):
                            if rng.random() < p_acc:
                                acc += 1
                            else:
                                break
                        tot_tok += 1 + acc
                        tot_ms += t_p3
                        c.observe_probe_outcome(dec.reason, acc, confirm_hit_ok=(acc >= 1))
                        if not c.tripped and first_good is not None and idx >= first_good and wake_lag is None:
                            wake_lag = idx - first_good
                        idx += min(1 + acc, len(stream) - idx)
                else:
                    tot_tok += 1
                    tot_ms += t_ar
                    idx += 1
        return (tot_tok / (tot_ms / 1000.0)) / (1000.0 / t_ar), wake_lag

    pure_sp = sum(_sim("pure_hm", 1000 + s)[0] for s in range(15)) / 15.0
    osc_sp = sum(_sim("osc_hm", 2000 + s)[0] for s in range(15)) / 15.0
    rec_rows = [_sim("hm_to_code_nostruct", 3000 + s) for s in range(15)]
    rec_sp = sum(r[0] for r in rec_rows) / len(rec_rows)
    lags = [r[1] for r in rec_rows if r[1] is not None]
    assert pure_sp >= 0.985, f"Pure HM speedup {pure_sp:.4f} < 0.985"
    assert osc_sp >= 0.985, f"Osc HM speedup {osc_sp:.4f} < 0.985"
    assert rec_sp >= 1.16, f"HM->Code NoStruct recovery {rec_sp:.4f} < 1.16"
    assert lags and (sum(lags) / len(lags)) <= 40.0


def test_source_and_abi_contracts() -> None:
    assert CONF_LOGITS_MAX_K == 32
    assert VERIFY_CAPTURE_CAP_M == 512

    abi_txt = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/include/v41_up5_controller_abi.h").read_text()
    assert "kUp5ConfLogitsMaxK          = 32u;" in abi_txt
    assert "kUp5VerifyCaptureCapM       = 512u;" in abi_txt
    assert "Up5TargetEntropyOut" in abi_txt
    assert "up5_entropy_h_inf" in abi_txt
    assert "up5_entropy_h1_from_su" in abi_txt

    p9_txt = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal").read_text()
    assert "eo.target_max = valid_se ? g_max_s : -INFINITY;" in p9_txt
    assert "eo.target_lse = final_lse;" in p9_txt
    assert "up5_entropy_h1_from_su(tot_se, tot_su)" in p9_txt

    exec_txt = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text()
    assert "M_out <= kUp5VerifyCaptureCapM" in exec_txt
    assert "encode_p7_lm_head_fused_argmax_lse_h1_mtl4" in exec_txt
    assert "flp.write_entropy      = 1u;" in exec_txt
    assert "head_out_entropy" in exec_txt
    assert 'out.error = "Invalid draft_tokens size or M > 512";' in exec_txt
    assert "if (req.needs_kernel1b)" in exec_txt
    assert "ns.up5_conf_logits_ring = mk(size_t(kUp5ConfLogitsRingSlots) * size_t(kUp5ConfLogitsSlotBytes));" in exec_txt

    eng_txt = (REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py").read_text()
    assert "_B16_WATERFILL_SUM_R_CAP = 512" in eng_txt
    assert '"h1_vals": list(res.get("h1_vals", [])),' in eng_txt

    mtp_txt = (REPO_ROOT / "omlx/patches/deepseek_v41/mtp.py").read_text()
    assert "n_verified = min(k_used, len(raw_c_i), acc_draft + 1)" in mtp_txt
    assert "if not is_mode_a_i and not is_grammar_i:" in mtp_txt
    assert "ent_idx = ent_row_off + max(0, min(acc_draft, r_i - 1))" in mtp_txt
    assert "ent_row_off += max(0, r_i)" in mtp_txt

    sched_txt = (REPO_ROOT / "omlx/patches/deepseek_v41/spec_scheduler.py").read_text()
    assert "def observe_target_entropy(" in sched_txt
    assert "def plan_fast_k_coupled_step(" in sched_txt
    assert "if b >= 16 and sum(r_per_req) > _UP5_VERIFY_CAPTURE_CAP_M:" in sched_txt
    assert "sum(r_per_req) > 192" not in sched_txt
    assert "self.up5_rls = _Up5RlsLatencyModel9()" in sched_txt
    assert "self.up5_calibeater = _Up5HierPlattCalibeater()" in sched_txt

    ctrl_txt = (REPO_ROOT / "omlx/speculative/up5/adaptive_controller.py").read_text()
    assert "\nimport heapq\n" in ctrl_txt
    assert "        import heapq" not in ctrl_txt

    z3_txt = (REPO_ROOT / "formal/z3/11_up5_p4_hull_slo_bounds.smt2").read_text()
    assert z3_txt.count("(check-sat)") == 1
    assert "(=> is_mode_a (not obs_allowed))" in z3_txt
    assert "(=> (> pos_j acc_draft) (not obs_allowed))" in z3_txt
    assert "(=> (and (>= n_ring 16) (<= bss 0.02)) (not use_binned_calib))" in z3_txt


def test_flattened_entropy_indexing_and_kmax_decrease() -> None:
    # 1. Verify exact flattened row-offset entropy indexing across B=3 with variable seq_lens
    seq_lens = [5, 2, 7]
    accepted_counts = [3, 2, 1]  # acc_draft = [2, 1, 0]
    target_h1 = [float(100 + idx) for idx in range(sum(seq_lens))]
    observed: list[float] = []
    ent_row_off = 0
    for i, r_i in enumerate(seq_lens):
        acc_draft = max(0, accepted_counts[i] - 1)
        ent_idx = ent_row_off + max(0, min(acc_draft, r_i - 1))
        observed.append(target_h1[ent_idx])
        ent_row_off += r_i
    # Seq 0: off=0 + 2 = 2 -> 102.0; Seq 1: off=5 + 1 = 6 -> 106.0; Seq 2: off=7 + 0 = 7 -> 107.0
    assert observed == [102.0, 106.0, 107.0]

    # 2. Verify k1_actual decreases properly when a higher-k action transitions to Mode A (k_eff=0)
    #    at a larger m_rows on the hull (mixed k_eff < k1_cap parity check!)
    menu_drop_to_mode_a = [
        SlotAction(m_rows=1, k_neural_p1=0, tree_nodes=0, n_loops=0, exp_tau=1.0),
        SlotAction(m_rows=4, k_neural_p1=3, tree_nodes=0, n_loops=1, exp_tau=2.2),
        SlotAction(m_rows=8, k_neural_p1=7, tree_nodes=0, n_loops=1, exp_tau=3.4),
        SlotAction(m_rows=12, k_neural_p1=0, tree_nodes=0, n_loops=0, exp_tau=9.5),  # huge Mode-A jump!
    ]
    menu_low_k = [
        SlotAction(m_rows=1, k_neural_p1=0, tree_nodes=0, n_loops=0, exp_tau=1.0),
        SlotAction(m_rows=3, k_neural_p1=2, tree_nodes=0, n_loops=1, exp_tau=2.5),
    ]
    menus = [menu_drop_to_mode_a, menu_low_k]
    p_py = plan_fast_k_coupled(menus, mean_ctx=512.0, max_ctx=512.0, is_stochastic=False, slo_ms=200.0)
    # Wait: best plan picks m=12 (Mode A, k=0) on slot 0 and m=3 (k=2) on slot 1 -> k1_actual MUST be 2 (NOT 7!)
    assert p_py.chosen[0].n_loops == 0
    assert p_py.k1_actual == 2
    assert p_py.b_draft == 1

    native = load_up5_native_controller()
    if native is not None:
        cpp_menus = [
            [(a.m_rows, a.k_neural_p1, a.tree_nodes, a.n_loops, a.exp_tau) for a in m]
            for m in menus
        ]
        p_cpp = native.plan_fast_k_coupled(cpp_menus, 512.0, 512.0, False, 200.0)
        assert p_cpp["k1_actual"] == 2
        assert p_cpp["b_draft"] == 1
        assert p_cpp["m_total"] == p_py.m_total
        assert abs(p_cpp["tps"] - p_py.tps) < 1e-6


def test_native_cpp20_parity_and_25us_p99_if_built() -> None:
    native = load_up5_native_controller()
    if native is None:
        return
    assert native.kUp5ConfLogitsMaxK == 32
    assert native.kUp5VerifyCaptureCapM == 512
    assert native.kUp5RlsStateBytes == 2000

    rng = random.Random(20261225)
    py_menus: list[list[SlotAction]] = []
    cpp_menus: list[list[tuple[int, int, int, int, float]]] = []
    for _ in range(32):
        m = _make_slot_menu(
            [max(0.10, min(0.95, 0.72 + rng.uniform(-0.25, 0.18))) for _ in range(16)],
            allow_mode_a=(rng.random() < 0.35),
            mode_a_len=rng.randint(4, 14),
            tree_gain=0.16 if rng.random() < 0.30 else 0.0,
        )
        py_menus.append(m)
        cpp_menus.append([(a.m_rows, a.k_neural_p1, a.tree_nodes, a.n_loops, a.exp_tau) for a in m])

    p_py = plan_fast_k_coupled(py_menus, mean_ctx=4096.0, max_ctx=32768.0, is_stochastic=False, slo_ms=200.0)
    p_cpp = native.plan_fast_k_coupled(cpp_menus, 4096.0, 32768.0, False, 200.0)
    assert p_cpp["slo_ok"] is True
    assert p_cpp["m_total"] == p_py.m_total
    assert abs(p_cpp["tps"] - p_py.tps) < 1e-6

    bench = native.bench_fast_k_coupled_us(cpp_menus, 500, 4096.0, 32768.0, False, 200.0)
    assert bench["p99_us"] < 25.0, f"Fast K-Coupled Hull p99={bench['p99_us']:.2f} us >= 25.0 us"
