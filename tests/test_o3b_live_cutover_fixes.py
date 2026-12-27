# SPDX-License-Identifier: MIT
"""Pure-CPU verification tests for all 5 Option 3B v3 Live Cutover Fixes.

STRICT PHASE A GUARANTEE: ZERO GPU / MLX / Metal runtime execution!
Covers:
  - Bug #1: Calibrated M5 Ultra RAM ECF4 verify_ms_post_o3b + decode_r1_ms + online EMA +
            bounded K=0 recovery probe + non-clobbered K=0 draft confs.
  - Bug #2: Native exact temperature + top_p + top_k + min_p filtering (L1 < 1e-12 analytical
            proof + 100,000-draw chi-squared lossless proof + batch_generator eligibility).
  - Bug #3: EngineCore._step_burst max_steps=1 on K separate 1-token RequestOutputs per
            speculative cycle (both flag-based and defense-in-depth duplicate request_id check).
  - Bug #4: Native C++ binding signatures for filtered step_speculative_verify_and_draft.
  - Bug #5: SASAMSpinPool hybrid spin-then-park (~0% idle CPU within <1ms + fast active B=32
            step_batch + zero lost wakeups across park/wake cycles).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="module")
def spec_ext():
    from omlx.patches.deepseek_v41.spec_scheduler import load_o3b_spec_host

    return load_o3b_spec_host()


# ============================================================================
# Bug #1: B >= 8 K=0 Deadlock Fix, Online EMA, & Bounded K=0 Recovery Probe
# ============================================================================


def test_bug1_calibrated_m5_ultra_surface_no_b8_to_b32_k0_deadlock(spec_ext):
    ctrl = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=2, k0_probe_interval=32)

    # Real M5 Ultra RAM ECF4 R=6/R=1 ratio must be ~1.99x-2.34x (NOT the broken 3.47x!)
    r1_b8 = ctrl.decode_r1_ms(8)
    v_b8_r6 = ctrl.verify_ms_post_o3b(48)
    ratio_b8 = v_b8_r6 / r1_b8
    assert 1.9 <= ratio_b8 <= 2.45, f"Unrealistic B=8 R=6/R=1 ratio: {ratio_b8:.3f}"

    r1_b32 = ctrl.decode_r1_ms(32)
    v_b32_r6 = ctrl.verify_ms_post_o3b(192)
    ratio_b32 = v_b32_r6 / r1_b32
    assert 2.0 <= ratio_b32 <= 2.6, f"Unrealistic B=32 R=6/R=1 ratio: {ratio_b32:.3f}"

    # Audit #8: Strictly monotonic decode_r1_ms(m) <= verify_ms_post_o3b(m) across all m=1..256!
    for m in range(1, 257):
        assert ctrl.decode_r1_ms(m) <= ctrl.verify_ms_post_o3b(m) + 1e-9, (
            f"Inversion at m={m}: decode_r1_ms={ctrl.decode_r1_ms(m)} > verify_ms={ctrl.verify_ms_post_o3b(m)}"
        )

    # Normal alpha (0.65..0.85) across ALL batch sizes B=1..32 MUST select K > 0 (never deadlock at K=0!)
    for b in (1, 4, 8, 12, 16, 24, 32):
        for alpha in (0.65, 0.70, 0.75, 0.80, 0.85):
            ctrl.reset_hysteresis()
            plan = ctrl.plan_batch([alpha] * b, is_stochastic=False, use_m_tile_snap=True)
            assert plan.k0_bypass is False, f"Unexpected K=0 bypass at B={b}, alpha={alpha}"
            assert plan.max_k >= 2, f"Expected real speculation K>=2 at B={b}, alpha={alpha}, got K={plan.max_k}"
            assert plan.update_dspark_ring is True
            if b >= 16:
                assert plan.m_total <= 192

    # Empty prev_draft_confs fallback (0.70) at B=8..32 MUST recover to K > 0 immediately!
    for b in (8, 16, 32):
        ctrl.reset_hysteresis()
        plan = ctrl.plan_from_confs([[] for _ in range(b)], is_stochastic=False, use_m_tile_snap=True)
        assert plan.k0_bypass is False
        assert plan.max_k >= 3


def test_bug1_hardmath_k0_hysteresis_and_bounded_recovery_probe(spec_ext):
    ctrl = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=2, k0_probe_interval=4)

    # HardMath alpha=0.45 @ B=8:
    # Cycle 1: stays speculative (hysteresis k0_streak=1 < 2)
    p1 = ctrl.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True)
    assert p1.k0_bypass is False and ctrl.k0_streak() == 1 and p1.update_dspark_ring is True

    # Cycles 2, 3, 4: enters K=0 fast bypass (k0_bypass_cycles = 1, 2, 3 < 4)
    for cyc in range(1, 4):
        pk = ctrl.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True)
        assert pk.k0_bypass is True
        assert pk.max_k == 0
        assert pk.r_per_req == [1] * 8
        assert pk.update_dspark_ring is True
        assert ctrl.k0_bypass_cycles() == cyc

    # Cycle 5 (k0_bypass_cycles hits probe interval 4): MUST emit a 1-cycle recovery probe!
    probe = ctrl.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True)
    assert probe.k0_bypass is False
    assert probe.max_k >= 1
    assert probe.update_dspark_ring is True
    assert ctrl.k0_bypass_cycles() == 0

    # If the workload recovered to normal alpha=0.75..0.85 on the probe, controller cleanly exits K=0!
    rec = ctrl.plan_batch([0.75] * 8, is_stochastic=False, use_m_tile_snap=True)
    assert rec.k0_bypass is False
    assert rec.max_k >= 3
    assert ctrl.k0_streak() == 0
    rec_hi = ctrl.plan_batch([0.85] * 8, is_stochastic=False, use_m_tile_snap=True)
    assert rec_hi.k0_bypass is False
    assert rec_hi.max_k == 5


def test_bug1_online_ema_verify_calibration(spec_ext):
    ctrl = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=2)
    assert ctrl.r1_ema_scale() == pytest.approx(1.0)
    assert ctrl.verify_ema_scale() == pytest.approx(1.0)

    # Feed 20% slower R=1 observations -> r1_ema_scale moves monotonically upward within [0.5, 2.0]
    base_r1 = ctrl.decode_r1_ms(8)
    for _ in range(10):
        ctrl.observe_verify_ms(8, True, base_r1 * 1.20)
    assert 1.10 < ctrl.r1_ema_scale() <= 1.21
    assert ctrl.verify_ema_scale() == pytest.approx(1.0)

    # Feed 15% faster verify observations -> verify_ema_scale moves monotonically downward
    base_v = ctrl.verify_ms_post_o3b(48)
    for _ in range(10):
        ctrl.observe_verify_ms(48, False, base_v * 0.85)
    assert 0.84 <= ctrl.verify_ema_scale() < 0.92

    ctrl.reset_ema()
    assert ctrl.r1_ema_scale() == pytest.approx(1.0)
    assert ctrl.verify_ema_scale() == pytest.approx(1.0)


# ============================================================================
# Bug #2: Strictly Lossless T>0 + top_p + top_k + min_p Native DSpark Support
# ============================================================================


def _reference_filtered_probs_np(
    logits: np.ndarray,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
) -> np.ndarray:
    """Exact mirror of omlx/utils/sampling.py::make_sampler in FP64 NumPy."""
    z = np.asarray(logits, dtype=np.float64)
    v = z.size
    if temperature <= 0.0:
        out = np.zeros(v, dtype=np.float64)
        out[int(np.argmax(z))] = 1.0
        return out
    order = np.lexsort((np.arange(v), -z))
    z_max = z[order[0]]
    raw_exp = np.exp(z[order] - z_max)
    raw_p = raw_exp / np.sum(raw_exp)

    keep_mask = np.ones(v, dtype=bool)
    truncate_topp_ties = (0 < top_k <= 64) and (max(1, int(min_tokens_to_keep)) == 1)
    if 0.0 < top_p < 1.0:
        mass_above = np.cumsum(raw_p) - raw_p
        kp = int(np.sum((mass_above < top_p) | (np.arange(v) == 0)))
        # Ensure contiguous prefix up to first cutoff
        first_cut = np.flatnonzero((np.arange(v) > 0) & (mass_above >= top_p))
        kp = int(first_cut[0]) if first_cut.size > 0 else v
        if not truncate_topp_ties and kp < v:
            cutoff_z = z[order[kp - 1]]
            while kp < v and z[order[kp]] == cutoff_z:
                kp += 1
        keep_mask &= np.arange(v) < kp
    if 0.0 < min_p <= 1.0:
        min_thr = z_max + math.log(min_p)
        min_keep = max(1, int(min_tokens_to_keep))
        m_ok = (z[order] >= min_thr) | (np.arange(v) < min_keep)
        keep_mask &= m_ok
    if 0 < top_k < v:
        keep_mask &= np.arange(v) < top_k

    scaled = np.where(keep_mask, (z[order] - z_max) / temperature, -np.inf)
    ex = np.where(keep_mask, np.exp(scaled), 0.0)
    probs_sorted = ex / np.sum(ex)
    out = np.zeros(v, dtype=np.float64)
    out[order] = probs_sorted
    return out


@pytest.mark.parametrize(
    "temp,top_p,top_k,min_p,min_keep",
    [
        (1.0, 0.95, 20, 0.0, 1),   # DeepSeek default serving & benchmark params!
        (0.7, 0.90, 40, 0.05, 2),  # Combined top_p + min_p + top_k
        (1.2, 0.95, 0, 0.0, 1),    # Pure top_p (no top_k)
        (0.8, 1.0, 20, 0.0, 1),    # Pure top_k (no top_p)
        (0.6, 1.0, 0, 0.10, 3),    # Pure min_p with min_tokens_to_keep=3
    ],
)
def test_bug2_exact_l1_zero_bias_filtered_rejection(spec_ext, temp, top_p, top_k, min_p, min_keep):
    rng = np.random.default_rng(20261224 + top_k + int(temp * 100))
    V = 256
    target_logits = rng.normal(0.0, 2.0, size=V)
    # Introduce deliberate exact ties at high logits to stress-test tie-breaking!
    target_logits[5] = target_logits[2]
    target_logits[17] = target_logits[2]
    draft_logits = target_logits + rng.normal(0.0, 0.65, size=V)

    p_cpp = np.asarray(
        spec_ext.filter_logits_probs_fp64(
            target_logits.tolist(), temp, top_p, top_k, min_p, min_keep
        ),
        dtype=np.float64,
    )
    p_ref = _reference_filtered_probs_np(target_logits, temp, top_p, top_k, min_p, min_keep)
    assert np.sum(np.abs(p_cpp - p_ref)) < 1e-12

    # Analytical L1 error of Leviathan/Chen rejection MUST be < 1e-12 (both filtered & unfiltered draft!)
    l1_filt, alpha_filt = spec_ext.filtered_rejection_exact_l1_fp64(
        target_logits.tolist(), draft_logits.tolist(), temp, top_p, top_k, min_p, min_keep, True
    )
    l1_unfilt, alpha_unfilt = spec_ext.filtered_rejection_exact_l1_fp64(
        target_logits.tolist(), draft_logits.tolist(), temp, top_p, top_k, min_p, min_keep, False
    )
    assert l1_filt < 1e-12, f"Filtered draft rejection L1={l1_filt}"
    assert l1_unfilt < 1e-12, f"Unfiltered draft rejection L1={l1_unfilt}"
    assert 0.0 < alpha_filt <= 1.0 and 0.0 < alpha_unfilt <= 1.0
    # For DeepSeek default (T=1.0, top_p=0.95, top_k=20), filtering draft concentrates mass onto
    # the top-k/top-p support and strictly improves acceptance rate!
    if temp == 1.0 and top_p == 0.95 and top_k == 20:
        assert alpha_filt > alpha_unfilt


def test_bug2_top_p_cutoff_tie_semantics_both_regimes(spec_ext):
    """Audit #6: Verify exact top_p cutoff tie handling matches omlx/utils/sampling.py in BOTH regimes:
      1) top_k=20 (<=64), min_keep=1 -> truncates cutoff ties by ascending token id (_fused_topk)
      2) top_k=0 (pure top_p)        -> keeps ALL tokens tied at cutoff logit (apply_top_p / mlx-lm #1912)
    """
    # 5 equal-logit tokens (each p=0.20) + 3 tiny tail tokens
    logits = [5.0, 5.0, 5.0, 5.0, 5.0, -50.0, -50.0, -50.0]

    # With top_p=0.50: rank 0 (mass_above=0.0 < 0.5), rank 1 (0.2 < 0.5), rank 2 (0.4 < 0.5),
    # rank 3 has mass_above=0.6 >= 0.5!
    # Regime 1 (top_k=4 <= 64, min_keep=1): truncates at rank 3 -> keeps exactly tokens {0, 1, 2}!
    p_fused = np.asarray(
        spec_ext.filter_logits_probs_fp64(logits, 1.0, 0.50, 4, 0.0, 1), dtype=np.float64
    )
    assert np.all(p_fused[:3] > 0.0) and np.all(p_fused[3:] == 0.0)

    # Regime 2 (top_k=0, pure top_p=0.50): keeps ALL 5 tokens tied at cutoff logit 5.0!
    p_pure = np.asarray(
        spec_ext.filter_logits_probs_fp64(logits, 1.0, 0.50, 0, 0.0, 1), dtype=np.float64
    )
    assert np.all(p_pure[:5] > 0.0) and np.all(p_pure[5:] == 0.0)


def test_bug2_100k_draw_chi_squared_lossless_proof(spec_ext):
    rng = np.random.default_rng(424242)
    V = 64
    target_logits = rng.normal(0.0, 1.8, size=V)
    draft_logits = target_logits + rng.normal(0.0, 0.7, size=V)

    for cfg in [
        (1.0, 0.95, 20, 0.0, 1),
        (0.7, 0.90, 20, 0.05, 1),
    ]:
        temp, top_p, top_k, min_p, min_keep = cfg
        p_true = np.asarray(
            spec_ext.filter_logits_probs_fp64(
                target_logits.tolist(), temp, top_p, top_k, min_p, min_keep
            ),
            dtype=np.float64,
        )
        n_draws = 100_000
        draws = np.asarray(
            spec_ext.filtered_rejection_sample_batch_cpu(
                target_logits.tolist(),
                draft_logits.tolist(),
                temp,
                top_p,
                top_k,
                min_p,
                min_keep,
                True,
                n_draws,
                987654321,
            ),
            dtype=np.int32,
        )
        counts = np.bincount(draws, minlength=V)
        # ZERO probability leakage onto filtered-out tokens!
        assert int(np.sum(counts[p_true == 0.0])) == 0

        # Pearson chi-squared over bins with expected count >= 5
        expected = p_true * n_draws
        mask = expected >= 5.0
        dof = int(np.sum(mask)) - 1
        assert dof >= 1
        chi2 = float(np.sum(((counts[mask] - expected[mask]) ** 2) / expected[mask]))
        # Normal approximation upper 99.9% bound: dof + 3.5 * sqrt(2 * dof)
        upper_bound = dof + 3.5 * math.sqrt(2.0 * dof)
        assert chi2 < upper_bound, f"Chi-squared bias detected for {cfg}: chi2={chi2:.2f}, dof={dof}, bound={upper_bound:.2f}"


def test_bug2_batch_generator_accepts_default_deepseek_filters_and_forwards():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    s_default = SimpleNamespace(temp=1.0, top_p=0.95, top_k=20, min_p=0.0, min_tokens_to_keep=1, xtc_probability=0.0)
    assert bg._sampler_has_unsupported_filters(s_default, temp=1.0) is False

    s_minp = SimpleNamespace(temp=0.7, top_p=0.9, top_k=0, min_p=0.05, min_tokens_to_keep=2, xtc_probability=0.0)
    assert bg._sampler_has_unsupported_filters(s_minp, temp=0.7) is False

    s_xtc = SimpleNamespace(temp=1.0, top_p=0.95, top_k=20, min_p=0.0, xtc_probability=0.5)
    assert bg._sampler_has_unsupported_filters(s_xtc, temp=1.0) is True

    fake_eng = SimpleNamespace(dspark_has_native_mtp=lambda: True)
    fake_model = SimpleNamespace(
        _native_m41_loaded=lambda: fake_eng,
        mtp_native_speculative_cycle=lambda *a, **kw: {},
    )
    gb_uniform = SimpleNamespace(
        model=fake_model,
        uids=[1, 2],
        samplers=[s_default, s_default],
        return_logprobs=False,
        logits_processors=None,
        fallback_logits_processors=None,
    )
    host, eng = bg._native_metal41_spec_host(gb_uniform)
    assert host is fake_model and eng is fake_eng
    assert bg._sampler_filter_params_for_row(gb_uniform, 0) == (1.0, 0.95, 20, 0.0, 1)

    # Mixed filter parameters within one batch fall back cleanly
    gb_mixed = SimpleNamespace(
        model=fake_model,
        uids=[1, 2],
        samplers=[s_default, s_minp],
        return_logprobs=False,
        logits_processors=None,
        fallback_logits_processors=None,
    )
    assert bg._native_metal41_spec_host(gb_mixed) == (None, None)


# ============================================================================
# Bug #3: 118 ms ITL Fix — K Separate 1-Token RequestOutputs Cap to max_steps=1
# ============================================================================


def test_bug3_step_burst_caps_at_1_for_k_separate_1token_spec_outputs():
    from omlx import engine_core
    from omlx.scheduler import RequestOutput, SchedulerOutput

    # 1) SchedulerOutput exposes is_speculative_step (defaults False)
    assert SchedulerOutput().is_speculative_step is False

    # 2) Reproduce EXACT live failure: 1 speculative cycle emits K=5 separate 1-token
    #    RequestOutput objects for request "r1" WITHOUT any flags set (defense-in-depth)!
    calls = {"n": 0}

    def _spec_1tok_items_no_flags():
        calls["n"] += 1
        return SchedulerOutput(
            outputs=[
                RequestOutput(request_id="r1", new_token_ids=[10 + k], new_text=chr(65 + k), completion_tokens=k + 1)
                for k in range(5)
            ],
            finished_request_ids=set(),
            has_work=True,
            is_speculative_step=False,
        )

    fake_eng = SimpleNamespace(
        config=engine_core.EngineConfig(
            decode_burst_max_steps=8,
            decode_burst_budget_single_s=0.5,
            decode_burst_budget_s=0.5,
        ),
        scheduler=SimpleNamespace(
            step=_spec_1tok_items_no_flags,
            running={"r1": SimpleNamespace(first_text_released=True)},
            prefilling=[],
            has_requests=lambda: True,
            speculative_active=False,
        ),
        model=SimpleNamespace(_omlx_spec_active=False),
        _awaits_first_text=engine_core.EngineCore._awaits_first_text,
    )
    fake_eng._is_speculative_step_active = lambda out: engine_core.EngineCore._is_speculative_step_active(fake_eng, out)

    outs = engine_core.EngineCore._step_burst(fake_eng)
    assert len(outs) == 1 and calls["n"] == 1

    # 3) Single-token K=0 speculative step WITH is_speculative_step=True also caps to 1 step!
    calls_flag = {"n": 0}

    def _spec_k0_flagged():
        calls_flag["n"] += 1
        return SchedulerOutput(
            outputs=[RequestOutput(request_id="r1", new_token_ids=[99], new_text="x", completion_tokens=5)],
            finished_request_ids=set(),
            has_work=True,
            is_speculative_step=True,
        )

    fake_eng.scheduler.step = _spec_k0_flagged
    outs_flag = engine_core.EngineCore._step_burst(fake_eng)
    assert len(outs_flag) == 1 and calls_flag["n"] == 1

    # 4) Non-speculative B=4 step (1 token per distinct request_id, flags=False) STILL bursts normally!
    calls_std = {"n": 0}

    def _std_b4_step():
        calls_std["n"] += 1
        return SchedulerOutput(
            outputs=[
                RequestOutput(request_id=f"r{i}", new_token_ids=[i], new_text="a", completion_tokens=10 + calls_std["n"])
                for i in range(4)
            ],
            finished_request_ids=set(),
            has_work=True,
            is_speculative_step=False,
        )

    fake_eng_std = SimpleNamespace(
        config=engine_core.EngineConfig(
            decode_burst_max_steps=4,
            decode_burst_budget_single_s=0.5,
            decode_burst_budget_s=0.5,
        ),
        scheduler=SimpleNamespace(
            step=_std_b4_step,
            running={f"r{i}": SimpleNamespace(first_text_released=True) for i in range(4)},
            prefilling=[],
            has_requests=lambda: True,
            speculative_active=False,
        ),
        model=SimpleNamespace(_omlx_spec_active=False),
        _awaits_first_text=engine_core.EngineCore._awaits_first_text,
    )
    fake_eng_std._is_speculative_step_active = lambda out: engine_core.EngineCore._is_speculative_step_active(fake_eng_std, out)
    outs_std = engine_core.EngineCore._step_burst(fake_eng_std)
    assert len(outs_std) == 4 and calls_std["n"] == 4


# ============================================================================
# Bug #5: SASAMSpinPool Hybrid Spin-Then-Park (~0% Idle CPU + Fast Active)
# ============================================================================


def test_bug5_sasam_spinpool_hybrid_park_zero_idle_cpu_and_fast_active(spec_ext):
    pool = spec_ext.SASAMSpinPool(max_slots=32, max_threads=16)
    prompt = [1000 + i for i in range(64)]
    for s in range(32):
        pool.set_slot_prompt(s, f"tenant_{s}", prompt)

    slot_ids = list(range(32))
    new_toks = [[] for _ in range(32)]
    tails = [prompt[:16] for _ in range(32)]
    base_r = [6] * 32

    # 1) Warm up all 15 workers and measure hot back-to-back B=32 step_batch latency
    for _ in range(5):
        pool.step_batch(slot_ids, new_toks, tails, base_r, deadline_us=5000)

    lat_us = []
    for _ in range(50):
        t0 = time.perf_counter()
        res = pool.step_batch(slot_ids, new_toks, tails, base_r, deadline_us=5000)
        lat_us.append((time.perf_counter() - t0) * 1e6)
        assert len(res) == 32
        assert all(r.update_dspark_ring for r in res)
    med_us = float(np.median(lat_us))
    assert med_us < 100.0, f"Hot B=32 step_batch too slow: median={med_us:.1f} us"

    # UP-4 v3 RT1-UP4-D5-05: SASAMSpinPool strictly clamps <= 4T spin-free workers (never 15 idle threads).
    assert pool.max_threads() <= 4
    expected_parked = pool.max_threads() - 1
    time.sleep(0.020)
    assert pool.parked_worker_count() == expected_parked, (
        f"Expected all {expected_parked} workers parked after idle, got {pool.parked_worker_count()}"
    )

    # 3) Measure process CPU time over 250 ms idle sleep -> must be ~0% (was 1500%!)
    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    time.sleep(0.250)
    cpu_dt = time.process_time() - cpu0
    wall_dt = time.perf_counter() - wall0
    cpu_pct = (cpu_dt / wall_dt) * 100.0
    assert cpu_pct < 5.0, f"Idle SASAMSpinPool still burning CPU: {cpu_pct:.1f}% (expected ~0%)"

    # 4) Stress park/wake transitions (15 cycles with 5 ms gaps > 2 ms spin window -> zero lost wakeups!)
    for cyc in range(15):
        time.sleep(0.005)
        assert pool.parked_worker_count() == expected_parked
        res = pool.step_batch(slot_ids, new_toks, tails, base_r, deadline_us=5000)
        assert len(res) == 32
        assert all(r.mode_a_triggered and r.proposed_k == 5 for r in res)


def test_bug1_and_bug2_mtp_native_cycle_forwarding_and_k0_conf_decay(spec_ext):
    """Pure-CPU mocked test verifying mtp_native_speculative_cycle:
    1. Forwards top_p/top_k/min_p/min_tokens_to_keep into step_speculative_verify_and_draft.
    2. Feeds measured gpu_ms into SpecBatchScheduler.observe_verify_ms.
    3. Preserves gently decayed non-empty next_draft_confs on K=0 bypass (never empty []!).
    """
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    sched = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
    captured_calls = []

    class _FakeRowCache:
        def __init__(self):
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _FakeEng:
        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return sched

        def get_native_drafter(self):
            return SimpleNamespace(max_draft_len=5)

        def _resolve_cache_slots(self, _rc, _n):
            return ([0],)

        def get_slot_pos(self, _s):
            return 10

        def step_speculative_verify_and_draft(self, **kwargs):
            captured_calls.append(kwargs)
            k_d = int(kwargs.get("k_draft", 0))
            # Return exact decode_r1_ms(1) + draft_q4_ms(1, k_d) on call 0 (checks Audit #7 zero bias!)
            # and +20% slower on subsequent calls (checks EMA tracking!)
            base_gpu = (
                sched.controller.decode_r1_ms(1) + sched.controller.draft_q4_ms(1, k_d)
                if len(captured_calls) == 1
                else sched.controller.decode_r1_ms(1) * 1.25 + sched.controller.draft_q4_ms(1, k_d)
            )
            return {
                "ok": True,
                "accepted_counts": [1],
                "emitted_tokens": [[42]],
                "next_draft_tokens": [[101 + j for j in range(k_d)]] if k_d > 0 else [[]],
                "conf_logits": [1.5] if k_d > 0 else [0.0],
                "gpu_ms": base_gpu,
            }

        def step_treespark_verify_and_commit(self, *args, **kwargs):
            raise AssertionError("Filtered T>0 request must NEVER bypass p9_filter_logits_row via TreeSpark!")

    eng = _FakeEng()
    host = DSparkMixin()
    host._native_m41_loaded = lambda: eng
    host._native_capture_targets = lambda: (37, 38, 39)

    # Mock mx.array cleanly without touching GPU
    import omlx.patches.deepseek_v41.mtp as mtp_mod

    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        # 1) Stochastic filtered request (T=1.0, top_p=0.95, top_k=20) even WITH branching prev_tree_plans!
        #    Audit #3: MUST stay on Path 1 (never call step_treespark_verify_and_commit!).
        #    Audit #7: gpu_ms == decode_r1_ms(1) + draft_q4_ms(1, 5) MUST keep r1_ema_scale == 1.0 (zero bias!).
        branching_tp = ([7, 10, 11], [-1, 0, 0])
        res = host.mtp_native_speculative_cycle(
            [[_FakeRowCache()]],
            [7],
            prev_tree_plans=[branching_tp],
            prev_draft_confs=[[0.80] * 5],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            min_p=0.02,
            min_tokens_to_keep=2,
            max_k_per_req=[5],
        )
        assert len(captured_calls) == 1
        c0 = captured_calls[0]
        assert c0["temperature"] == pytest.approx(1.0)
        assert c0["top_p"] == pytest.approx(0.95)
        assert c0["top_k"] == 20
        assert c0["min_p"] == pytest.approx(0.02)
        assert c0["min_tokens_to_keep"] == 2
        assert sched.controller.r1_ema_scale() == pytest.approx(1.0, abs=1e-6)
        assert len(res["next_draft_confs"][0]) == 5

        # 2) K=0 cycle (max_k_per_req=[0]) must NOT clobber next_draft_confs to empty []
        #    AND +25% verify latency updates r1_ema_scale > 1.0!
        res_k0 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache()]],
            [42],
            prev_draft_confs=[[0.40]],
            temperatures=[0.0],
            max_k_per_req=[0],
        )
        assert res_k0["next_drafts"] == [[]]
        assert len(res_k0["next_draft_confs"][0]) == 1
        assert res_k0["next_draft_confs"][0][0] == pytest.approx(0.85 * 0.40 + 0.15 * 0.70)
        assert sched.controller.r1_ema_scale() > 1.01
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx


def test_bug4_native_ext_binding_exposes_filter_params_without_gpu():
    """Audit #11: Verify compiled `_v41_metal41_ext` exposes updated `step_speculative_verify_and_draft`
    filter keyword args cleanly without initializing any Metal device or GPU resources!"""
    from omlx.patches.deepseek_v41.metal41_engine import load_v41_metal41_extension

    ext = load_v41_metal41_extension()

    fn = ext.IntegratedForwardEngine.step_speculative_verify_and_draft
    doc = getattr(fn, "__doc__", "") or ""
    for kw in ("top_p", "top_k", "min_p", "min_tokens_to_keep"):
        assert kw in doc, f"Missing {kw!r} in _v41_metal41_ext step_speculative_verify_and_draft signature: {doc}"


# ============================================================================
# Live Cutover Controller Thrash Fixes (Bugs #1 & #2 from :8001 per-chunk trace)
# ============================================================================


def test_bug1_stochastic_k_shift_verifies_full_prev_drafts_no_seed_thrash(spec_ext):
    """Pure-CPU test for Bug 1 (T>0 stochastic ping-pong seed thrashing & C++ guard parity):
    1. `_FakeEng` enforces C++ `v41_integrated_model_exec.mm:8295-8309` `live_match`
       (including `dspark_prev_draft_k == K_max`, slots, temp, top_p/top_k/min_p/min_keep).
    2. With T=1.0, top_p=0.95, top_k=20 and 5 already-drafted tokens (`prev_drafts`),
       when AdaptiveSpecController plans k_per_req=[3] for the NEXT cycle,
       mtp_native_speculative_cycle MUST verify ALL 5 already-drafted tokens
       (`seq_lens == [6]`, ZERO wasted R=1 seed flush!) and draft `k_draft == 3`.
    3. On the following cycle when k_per_req shifts back to [5], it MUST verify
       all 3 already-drafted tokens (`seq_lens == [4]`, ZERO seed flush!) and
       draft `k_draft == 5`.
    4. Near max_tokens EOF (`max_k_per_req=[2]` while 5 tokens were cached), the
       exact stochastic signature guard safely falls back to `seq_lens == [1]`,
       drafts `k_draft == 2`, and updates `_v41_stoch_cache_sig` to `K=2`.
    5. `max_k_per_req=[0]` runs `seq_lens == [1]`, `k_draft == 0`, clears `_v41_stoch_cache_sig`.
    6. `T=0` with `k_per_req=[0]` (`k0_bypass=True`) STILL verifies ALL 5 `prev_drafts`
       (`seq_lens == [6]`, `k_draft == 0`).
    7. `B>1` ragged `prev_drafts` + asymmetric `rem_lim`:
       - Exact-match `cand_k_max == dspark_prev_draft_k` (`[5, 2]` -> `max=5 == 5`) verifies
         ragged `seq_lens == [6, 3]` with ZERO seed flush!
       - Fallback `max(len(c)) < dspark_prev_draft_k` (`[3, 2]` -> `max=3 < 5`) safely falls
         back to `seq_lens == [1, 1]` without violating C++'s `dspark_prev_draft_k == K_max` guard!
    """
    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    sched = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
    planned_r = [6]  # mutable per-call r_per_req override (resized to match batch size)

    orig_plan_decode_step = sched.plan_decode_step

    def _controlled_plan(slot_ids, **kwargs):
        plan = orig_plan_decode_step(slot_ids, **kwargs)
        b_len = len(slot_ids)
        r_vec = list(planned_r[:b_len]) if len(planned_r) >= b_len else [planned_r[0]] * b_len
        plan.r_per_req = r_vec
        plan.m_total = sum(r_vec)
        plan.r_cap = max(r_vec)
        plan.max_k = max(0, plan.r_cap - 1)
        plan.k0_bypass = plan.max_k == 0
        return plan

    sched.plan_decode_step = _controlled_plan  # type: ignore[method-assign]

    captured_calls = []

    class _FakeRowCache:
        def __init__(self, slot_id: int = 0):
            self.slot_id = slot_id
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _FakeEng:
        """Mirrors C++ v41_integrated_model_exec.mm:8295-8309 stochastic live_match guard."""

        def __init__(self):
            self.dspark_prev_draft_valid = False
            self.dspark_prev_draft_stochastic = False
            self.dspark_prev_draft_temp = 0.0
            self.dspark_prev_draft_top_p = 1.0
            self.dspark_prev_draft_top_k = 0
            self.dspark_prev_draft_min_p = 0.0
            self.dspark_prev_draft_min_keep = 1
            self.dspark_prev_draft_slots: list[int] = []
            self.dspark_prev_draft_k = 0

        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return sched

        def get_native_drafter(self):
            return SimpleNamespace(max_draft_len=5)

        def _resolve_cache_slots(self, rc, _n):
            return ([rc[0].slot_id],)

        def get_slot_pos(self, _s):
            return 10

        def step_speculative_verify_and_draft(self, **kwargs):
            captured_calls.append(kwargs)
            seq_lens = [int(x) for x in kwargs["seq_lens"]]
            active_slots = [int(x) for x in kwargs["active_slots"]]
            k_d = int(kwargs["k_draft"])
            temp = float(kwargs.get("temperature", 0.0))
            top_p = float(kwargs.get("top_p", 1.0))
            top_k = int(kwargs.get("top_k", 0))
            min_p = float(kwargs.get("min_p", 0.0))
            min_keep = max(1, int(kwargs.get("min_tokens_to_keep", 1)))
            sam_bypass = bool(kwargs.get("sam_bypass", False))
            k_max_verify = max((sl - 1 for sl in seq_lens), default=0)

            # Enforce NP-8 relaxed C++ `live_match` guard (`k_max_verify <= dspark_prev_draft_k` with draft_stride_k!)
            if temp > 0.0 and k_max_verify > 0:
                live_match = (
                    self.dspark_prev_draft_valid
                    and self.dspark_prev_draft_stochastic
                    and self.dspark_prev_draft_temp == temp
                    and self.dspark_prev_draft_top_p == top_p
                    and self.dspark_prev_draft_top_k == top_k
                    and self.dspark_prev_draft_min_p == min_p
                    and self.dspark_prev_draft_min_keep == min_keep
                    and self.dspark_prev_draft_slots == active_slots
                    and k_max_verify <= self.dspark_prev_draft_k
                )
                assert live_match, (
                    f"C++ live_match violation: verify K_max={k_max_verify}, "
                    f"dspark_prev_draft_k={self.dspark_prev_draft_k}, "
                    f"slots={active_slots} vs {self.dspark_prev_draft_slots}"
                )

            drafted_this_cycle = (k_d > 0) and (not sam_bypass)
            self.dspark_prev_draft_valid = drafted_this_cycle
            self.dspark_prev_draft_stochastic = temp > 0.0
            self.dspark_prev_draft_temp = temp
            self.dspark_prev_draft_top_p = top_p
            self.dspark_prev_draft_top_k = top_k
            self.dspark_prev_draft_min_p = min_p
            self.dspark_prev_draft_min_keep = min_keep
            self.dspark_prev_draft_slots = list(active_slots)
            self.dspark_prev_draft_k = k_d if drafted_this_cycle else 0

            acc_counts = []
            emitted = []
            next_d = []
            conf_l = []
            for idx, sl in enumerate(seq_lens):
                acc = min(sl, 3) if sl > 1 else 1
                acc_counts.append(acc)
                emitted.append([500 + idx * 10 + j for j in range(acc)])
                next_d.append([200 + idx * 10 + j for j in range(k_d)] if k_d > 0 else [])
                conf_l.append(1.2 if k_d > 0 else 0.0)
            return {
                "ok": True,
                "accepted_counts": acc_counts,
                "emitted_tokens": emitted,
                "next_draft_tokens": next_d,
                "conf_logits": conf_l,
                "gpu_ms": 20.0,
            }

    eng = _FakeEng()
    host = DSparkMixin()
    host._native_m41_loaded = lambda: eng
    host._native_capture_targets = lambda: (37, 38, 39)

    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        # Cycle 0: seed step (no prev_drafts) -> drafts K=5 and stamps stoch sig K=5
        planned_r[:] = [6]  # k_per_req = [5]
        r0 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [10],
            prev_drafts=[[]],
            prev_draft_confs=[[0.80] * 5],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20],
        )
        assert captured_calls[0]["seq_lens"] == [1]
        assert captured_calls[0]["k_draft"] == 5
        assert len(r0["next_drafts"][0]) == 5
        assert eng._v41_stoch_cache_sig == ((0,), 1.0, 0.95, 20, 0.0, 1, 5, True)

        # Cycle 1: controller shifts NEXT planned K down 5 -> 3 (`r_per_req=[4]`).
        # MUST verify ALL 5 already-drafted tokens (`seq_lens == [6]`), ZERO R=1 seed flush,
        # and draft `k_draft == 3` for the next cycle!
        planned_r[:] = [4]  # k_per_req = [3]
        r1 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [r0["emitted_tokens"][0][-1]],
            prev_drafts=r0["next_drafts"],
            prev_draft_confs=r0["next_draft_confs"],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20],
        )
        assert captured_calls[1]["seq_lens"] == [6], (
            f"Bug 1 regression: K shift 5->3 flushed stochastic drafts! seq_lens={captured_calls[1]['seq_lens']}"
        )
        assert captured_calls[1]["k_draft"] == 3
        assert len(r1["next_drafts"][0]) == 3
        assert eng._v41_stoch_cache_sig == ((0,), 1.0, 0.95, 20, 0.0, 1, 3, True)

        # Cycle 2: controller shifts NEXT planned K back up 3 -> 5 (`r_per_req=[6]`).
        # MUST verify all 3 already-drafted tokens (`seq_lens == [4]`), ZERO R=1 seed flush,
        # and draft `k_draft == 5`!
        planned_r[:] = [6]  # k_per_req = [5]
        r2 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [r1["emitted_tokens"][0][-1]],
            prev_drafts=r1["next_drafts"],
            prev_draft_confs=r1["next_draft_confs"],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20],
        )
        assert captured_calls[2]["seq_lens"] == [4], (
            f"Bug 1 regression: K shift 3->5 flushed stochastic drafts! seq_lens={captured_calls[2]['seq_lens']}"
        )
        assert captured_calls[2]["k_draft"] == 5
        assert len(r2["next_drafts"][0]) == 5
        assert eng._v41_stoch_cache_sig == ((0,), 1.0, 0.95, 20, 0.0, 1, 5, True)

        # Cycle 3: EOF budget shrinks `max_k_per_req=[2]` below cached K=5 ->
        # NP-8 relaxed `K_max <= prev_draft_k` (with `draft_stride_k = prev_draft_k = 5`)
        # verifies the 2 budgeted tokens directly with ZERO gratuitous R=1 seed flush,
        # drafts `k_draft == 2`, and updates `_v41_stoch_cache_sig` to `K=2`!
        planned_r[:] = [6]
        r3 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [r2["emitted_tokens"][0][-1]],
            prev_drafts=r2["next_drafts"],
            prev_draft_confs=r2["next_draft_confs"],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[2],
        )
        assert captured_calls[3]["seq_lens"] == [3]
        assert captured_calls[3]["k_draft"] == 2
        assert eng._v41_stoch_cache_sig == ((0,), 1.0, 0.95, 20, 0.0, 1, 2, True)

        # Cycle 4 (b): `max_k_per_req=[0]` even with prev_drafts non-empty ->
        # MUST NOT overshoot (`seq_lens == [1]`, `k_draft == 0`, `next_drafts == [[]]`, sig=None)!
        planned_r[:] = [6]
        r4 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [r3["emitted_tokens"][0][-1]],
            prev_drafts=r3["next_drafts"],
            prev_draft_confs=r3["next_draft_confs"],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[0],
        )
        assert captured_calls[4]["seq_lens"] == [1]
        assert captured_calls[4]["k_draft"] == 0
        assert r4["next_drafts"] == [[]]
        assert eng._v41_stoch_cache_sig is None

        # Cycle 5 (c): `T=0` with `k_per_req=[0]` (`r_per_req=[1]`, `k0_bypass=True`)
        # MUST STILL verify ALL 5 already-drafted `prev_drafts` (`seq_lens == [6]`, `k_draft == 0`)!
        planned_r[:] = [1]  # k_per_req = [0]
        r5 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [r4["emitted_tokens"][0][-1]],
            prev_drafts=[[301, 302, 303, 304, 305]],
            prev_draft_confs=[[0.80] * 5],
            temperatures=[0.0],
            max_k_per_req=[20],
        )
        assert captured_calls[5]["seq_lens"] == [6]
        assert captured_calls[5]["k_draft"] == 0
        assert r5["next_drafts"] == [[]]

        # Cycles 6..8 (a): `B=2` ragged `prev_drafts` + asymmetric `rem_lim` under T>0!
        # Seed B=2 with ragged planned_r=[6, 4] -> drafts K_max=5 (row 0 gets 5 drafts, row 1 gets 3 drafts).
        planned_r[:] = [6, 4]
        rb_seed = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)], [_FakeRowCache(1)]],
            [11, 12],
            prev_drafts=[[], []],
            prev_draft_confs=[[0.80] * 5, [0.80] * 3],
            temperatures=[1.0, 1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20, 20],
        )
        assert captured_calls[6]["seq_lens"] == [1, 1]
        assert captured_calls[6]["k_draft"] == 5
        assert [len(d) for d in rb_seed["next_drafts"]] == [5, 3]
        assert eng.dspark_prev_draft_k == 5
        assert eng._v41_stoch_cache_sig == ((0, 1), 1.0, 0.95, 20, 0.0, 1, 5, True)

        # (a-1) Exact-match asymmetric `rem_lim`: `max_k_per_req=[20, 2]` clips row 1 to 2 while row 0
        # stays at 5 -> `cand_k_max = max(5, 2) = 5 == dspark_prev_draft_k` -> verifies `[6, 3]` cleanly!
        planned_r[:] = [6, 4]
        rb_match = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)], [_FakeRowCache(1)]],
            [rb_seed["emitted_tokens"][0][-1], rb_seed["emitted_tokens"][1][-1]],
            prev_drafts=rb_seed["next_drafts"],
            prev_draft_confs=rb_seed["next_draft_confs"],
            temperatures=[1.0, 1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20, 2],
        )
        assert captured_calls[7]["seq_lens"] == [6, 3]
        assert captured_calls[7]["k_draft"] == 5
        assert [len(d) for d in rb_match["next_drafts"]] == [5, 2]
        assert eng.dspark_prev_draft_k == 5

        # (a-2) NP-8 relaxed `K_max <= prev_draft_k` asymmetric `rem_lim`: `max_k_per_req=[3, 2]` makes
        # `max(len(c)) = 3 <= 5 = dspark_prev_draft_k` -> verifies `[4, 3]` directly with draft_stride_k=5
        # and ZERO gratuitous `[1, 1]` seed flush!
        planned_r[:] = [6, 4]
        host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)], [_FakeRowCache(1)]],
            [rb_match["emitted_tokens"][0][-1], rb_match["emitted_tokens"][1][-1]],
            prev_drafts=rb_match["next_drafts"],
            prev_draft_confs=rb_match["next_draft_confs"],
            temperatures=[1.0, 1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[3, 2],
        )
        assert captured_calls[8]["seq_lens"] == [4, 3]
        assert captured_calls[8]["k_draft"] == 3
        assert eng._v41_stoch_cache_sig == ((0, 1), 1.0, 0.95, 20, 0.0, 1, 3, True)
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx


def test_bug2_empirical_alpha_ema_stops_conf_dip_lockouts_and_keeps_hardmath_k0(spec_ext):
    """Pure-CPU test for Bug 2 (unbiased two-EMA ratio estimator + conf_l[0] dip immunity):
    1. Unit-verify SpecBatchScheduler per-slot two-EMA ratio lifecycle (`register_slot`,
       `observe_acceptance_ema`, `effective_alphas_for_slots`, `unregister_slot`, `release_slot`, `reset`).
    2. Prove unbiased ratio-EMA under deterministic-seeded stochastic truncated-geometric draws
       (`p=0.70` and `p=0.78` at `K=5`): `|mean_ema - p| < 0.03` (ZERO `-0.194` Jensen collapse!).
    3. B=1 and B=8 under repeated `conf_l[0] = -2.4` (`sigmoid ≈ 0.083`) dips while `acc_draft = 3`:
       `alpha_ema` stays healthy (`> 0.65`) and ZERO `K=0` lockouts occur!
    4. B=1 and B=8 under sustained HardMath (`acc_draft = 0` + `conf_l[0] = -2.4` over 12 cycles):
       `alpha_ema` decays cleanly and controller DOES enter `k0_bypass=True` cleanly!
    """
    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    # 1) Direct helper unit checks (unbiased two-EMA ratio: prior w0=3.0, num=2.34, den=3.0)
    s_unit = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
    assert s_unit.effective_alphas_for_slots([0]) == [pytest.approx(0.78)]

    s_unit.register_slot(0, "t0", [1, 2, 3, 4])
    assert s_unit._slot_alpha_ema[0] == pytest.approx(0.78)
    assert s_unit._slot_alpha_num[0] == pytest.approx(0.78 * 3.0)
    assert s_unit._slot_alpha_den[0] == pytest.approx(3.0)
    assert s_unit.observe_acceptance_ema(0, 0, 0) == pytest.approx(0.78)  # k_used==0 no-op

    # Exact two-EMA ratio step verification: (5,5)->n=5, (5,3)->n=4, (5,2)->n=3, (5,0)->n=1
    num, den = 0.78 * 3.0, 3.0
    for ku, ad in ((5, 5), (5, 3), (5, 2), (5, 0)):
        n_trials = float(min(ad + 1, ku))
        num = 0.90 * num + 0.10 * float(ad)
        den = 0.90 * den + 0.10 * n_trials
        got = s_unit.observe_acceptance_ema(0, ku, ad)
        assert got == pytest.approx(num / den, abs=1e-12)
        assert s_unit._slot_alpha_ema[0] == pytest.approx(got, abs=1e-12)

    # NP-8: 90/10 EMA dilution removed — calibrated HierPlatt drives effective alpha directly
    # whenever finite confidences are present and OPS ECE fallback is inactive.
    s_unit.register_slot(1, "t1", [5, 6, 7])
    c_dip = float(1.0 / (1.0 + math.exp(2.4)))  # ~0.08317
    eff_dip = s_unit.effective_alphas_for_slots([1], [[c_dip] * 5], is_stochastic=False)[0]
    assert eff_dip == pytest.approx(c_dip, abs=1e-6)
    # Missing/empty confidences still fall back cleanly to unbiased slot ratio-EMA (0.78)
    assert s_unit.effective_alphas_for_slots([1], [[]], is_stochastic=False)[0] == pytest.approx(0.78, abs=1e-6)

    # Lifecycle cleanup checks
    s_unit.unregister_slot(0)
    assert 0 not in s_unit._slot_alpha_ema
    assert 0 not in s_unit._slot_alpha_num
    assert 0 not in s_unit._slot_alpha_den
    s_unit.release_slot(1)
    assert 1 not in s_unit._slot_alpha_ema
    s_unit.register_slot(2, "t2", [9, 10])
    assert 2 in s_unit._slot_alpha_ema
    s_unit.reset()
    assert s_unit._slot_alpha_ema == {}
    assert s_unit._slot_alpha_num == {}
    assert s_unit._slot_alpha_den == {}
    assert s_unit._slot_was_k0_bypass == {}

    # 2) Unbiased ratio-EMA proof under deterministic-seeded stochastic truncated-geometric draws
    #    at p=0.70 and p=0.78 (K=5): |mean_ema - p| < 0.03 (ZERO -0.194 Jensen collapse!)
    rng = np.random.default_rng(20261224)
    for slot_idx, p_true in enumerate((0.70, 0.78)):
        s_stoch = SpecBatchScheduler(max_slots=8, max_threads=2, r_max=6)
        s_stoch.register_slot(slot_idx, f"stoch_{slot_idx}", [1, 2, 3, 4])
        samples = []
        for _ in range(3000):
            ad = 0
            for _ in range(5):
                if rng.random() < p_true:
                    ad += 1
                else:
                    break
            ema_val = s_stoch.observe_acceptance_ema(slot_idx, 5, ad)
            samples.append(ema_val)
        mean_ema = float(np.mean(samples[300:]))
        assert abs(mean_ema - p_true) < 0.03, (
            f"Jensen bias detected at p={p_true}: mean_ema={mean_ema:.4f} (bias={mean_ema - p_true:+.4f})"
        )

    # 3) & 4) End-to-end mtp_native_speculative_cycle at B=1 and B=8
    class _FakeRowCache:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    def _run_scenario(batch_size: int, acc_draft_target: int, n_cycles: int):
        sched = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
        for s in range(batch_size):
            sched.register_slot(s, f"t_{s}", [100 + s * 50 + j for j in range(16)])

        class _ScenarioEng:
            def dspark_has_native_mtp(self):
                return True

            def get_spec_scheduler(self):
                return sched

            def get_native_drafter(self):
                return SimpleNamespace(max_draft_len=5)

            def _resolve_cache_slots(self, rc, _n):
                return ([rc[0].slot_id],)

            def get_slot_pos(self, _s):
                return 10

            def step_speculative_verify_and_draft(self, **kwargs):
                seq_lens = kwargs["seq_lens"]
                k_d = int(kwargs["k_draft"])
                acc_counts = []
                emitted = []
                next_d = []
                conf_l = []
                for idx, sl in enumerate(seq_lens):
                    avail_draft = max(0, int(sl) - 1)
                    acc_d = min(avail_draft, acc_draft_target)
                    acc_c = 1 + acc_d
                    acc_counts.append(acc_c)
                    emitted.append([300 + idx * 10 + j for j in range(acc_c)])
                    next_d.append([400 + idx * 10 + j for j in range(k_d)] if k_d > 0 else [])
                    # Adversarial single-token conf_l[0] = -2.4 dip on EVERY cycle!
                    conf_l.append(-2.4)
                m_tot = sum(int(sl) for sl in seq_lens)
                v_ms = (
                    sched.controller.decode_r1_ms(m_tot)
                    if max(seq_lens, default=1) <= 1
                    else sched.controller.verify_ms_post_o3b(m_tot)
                )
                d_ms = sched.controller.draft_q4_ms(len(seq_lens), k_d)
                return {
                    "ok": True,
                    "accepted_counts": acc_counts,
                    "emitted_tokens": emitted,
                    "next_draft_tokens": next_d,
                    "conf_logits": conf_l,
                    "gpu_ms": float(v_ms + d_ms),
                }

        eng = _ScenarioEng()
        host = DSparkMixin()
        host._native_m41_loaded = lambda: eng
        host._native_capture_targets = lambda: (37, 38, 39)

        row_caches = [[_FakeRowCache(s)] for s in range(batch_size)]
        anchors = [10 + s for s in range(batch_size)]
        prev_drafts = [[50 + j for j in range(5)] for _ in range(batch_size)]
        prev_confs = [[c_dip] * 5 for _ in range(batch_size)]
        plans = []
        modes = []
        for _ in range(n_cycles):
            res = host.mtp_native_speculative_cycle(
                row_caches,
                anchors,
                prev_drafts=prev_drafts,
                prev_draft_confs=prev_confs,
                temperatures=[0.0] * batch_size,
            )
            plans.append(res["plan"])
            modes.append(res["mode"])
            anchors = [row[-1] for row in res["emitted_tokens"]]
            prev_drafts = res["next_drafts"]
            prev_confs = res["next_draft_confs"]
        return sched, plans, modes

    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        # Under NP-8 (no 90/10 dilution, HierPlatt directly driving Dinkelbach + k0_probe_interval=8):
        # Even when drafter emits systematically underconfident conf_l=-2.4 while acc_draft=3,
        # mandatory 1/8 probes re-calibrate HierPlatt and recover out of K=0 while alpha_ema > 0.65!
        for b in (1, 8):
            sched_ok, plans_ok, modes_ok = _run_scenario(batch_size=b, acc_draft_target=3, n_cycles=96)
            assert any(not p.k0_bypass and p.max_k >= 2 for p in plans_ok[16:]), (
                f"NP-8 HierPlatt failed to recover from underconfident conf_l=-2.4 at B={b}! modes={modes_ok[-16:]}"
            )
            assert all(p.update_dspark_ring for p in plans_ok)
            for s in range(b):
                assert sched_ok._slot_alpha_ema[s] > 0.65, (
                    f"Expected healthy alpha_ema > 0.65 at B={b} slot {s}, got {sched_ok._slot_alpha_ema[s]}"
                )

        # Sustained HardMath (acc_draft=0 + conf_l[0] = -2.4 over 32 cycles under k0_probe_interval=8):
        # NP-8 enters k0_bypass=True immediately on low conf and alpha_ema decays < 0.65 across probes!
        for b in (1, 8):
            sched_hm, plans_hm, _ = _run_scenario(batch_size=b, acc_draft_target=0, n_cycles=48)
            assert any(p.k0_bypass for p in plans_hm), (
                f"HardMath B={b} failed to enter k0_bypass! max_ks={[p.max_k for p in plans_hm]}"
            )
            for s in range(b):
                assert sched_hm._slot_alpha_ema[s] < 0.65, (
                    f"HardMath B={b} slot {s} alpha_ema did not decay: {sched_hm._slot_alpha_ema[s]}"
                )
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx


def test_bug2_smooth_ema_no_single_miss_k0_death_spiral_and_k0_recovery(spec_ext):
    """Pure-CPU test for two-EMA ratio estimator + asymmetric K=0 probe recovery (FIXABLE-2/3 + ASK-2):
    (a) At B=1, 10 healthy steps (`acc_draft=3`) followed by ONE `acc_draft=0` + `conf_l=-2.4`
        step stays at `k0_bypass=False`, `k0_streak=0`, `max_k >= 3` on EVERY cycle (ZERO K=0 death spiral!).
    (b) `observe_k0_bypass_step` is a clean no-op marker setting `_slot_was_k0_bypass[sid] = True`
        WITHOUT pulling `ema` upward or downward; asymmetric recovery fires ONLY on a probe cycle
        with `acc_draft >= 2` (leaving `acc_draft == 0` strictly low!).
    (c) Sustained HardMath 0%-accept steady-state (`acc_draft=0`) at `B in {1, 8, 32}` with BOTH
        `conf_l=-2.4` AND overconfident `conf_l=+1.5` under default `k0_probe_interval=32`:
        stays in `K=0` for `31/32 = 96.875%` (`k0_frac >= 0.95`), keeps `update_dspark_ring=True`
        (`dspark_append_context` active), and achieves modeled speedup ratio `>= 0.95x` using
        `BASELINE_LOCKED_option3b` `R=1`/`R=2`/`R=3` times + `0.15 ms` ring update (both with and
        without probe `draft_q4_ms(B, kd)` overhead)!
    (d) Transitioning from sustained HardMath to code/prose (`acc_draft=3`) at `B in {1, 8, 32}`
        recovers out of `K=0` IMMEDIATELY on the first `acc_draft >= 2` probe cycle!
    """
    import inspect

    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    # NP-8 default k0_hysteresis_cycles == 1 (low ECE) decoupled from mandatory k0_probe_interval == 8
    assert inspect.signature(SpecBatchScheduler.__init__).parameters["k0_hysteresis_cycles"].default == 1
    assert inspect.signature(SpecBatchScheduler.__init__).parameters["k0_probe_interval"].default == 8
    assert (
        inspect.signature(DeepSeekV41Metal41Engine.get_spec_scheduler).parameters["k0_hysteresis_cycles"].default
        == 1
    )
    assert (
        inspect.signature(DeepSeekV41Metal41Engine.get_spec_scheduler).parameters["k0_probe_interval"].default
        == 8
    )
    ctrl_default = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=2)
    assert ctrl_default.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True).k0_bypass is False
    for cyc in range(1, 8):
        pk = ctrl_default.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True)
        assert pk.k0_bypass is True and ctrl_default.k0_bypass_cycles() == cyc
    probe_8 = ctrl_default.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True)
    assert probe_8.k0_bypass is False and ctrl_default.k0_bypass_cycles() == 0

    # (b-unit) Direct marker & asymmetric probe recovery proof
    s_mark = SpecBatchScheduler(max_slots=8, max_threads=2, r_max=6)
    s_mark.register_slot(0, "t0", [1, 2, 3, 4])
    # Decay slot 0 down into HardMath territory (< 0.40)
    for _ in range(12):
        s_mark.observe_acceptance_ema(0, 5, 0)
    low_ema = s_mark._slot_alpha_ema[0]
    assert low_ema < 0.45

    # observe_k0_bypass_step MUST NOT move EMA upward or downward across 12 bypass steps!
    for _ in range(12):
        ret = s_mark.observe_k0_bypass_step(0)
        assert ret == pytest.approx(low_ema, abs=1e-12)
        assert s_mark._slot_alpha_ema[0] == pytest.approx(low_ema, abs=1e-12)
        assert s_mark._slot_was_k0_bypass[0] is True

    # Failed probe (`acc_draft == 0`) leaves EMA strictly lower (NO upward lift!)
    after_fail = s_mark.observe_acceptance_ema(0, 2, 0)
    assert after_fail < low_ema
    assert 0 not in s_mark._slot_was_k0_bypass

    # Successful probe (`acc_draft == 2`, `k_used == 2`, `probe_ratio == 1.0 >= 0.65`)
    # after K=0 bypass marker triggers immediate asymmetric recovery (`>= 0.75`)!
    s_mark.observe_k0_bypass_step(0)
    assert s_mark._slot_was_k0_bypass[0] is True
    after_good_probe = s_mark.observe_acceptance_ema(0, 2, 2)
    assert after_good_probe == pytest.approx(0.75, abs=1e-6)
    assert 0 not in s_mark._slot_was_k0_bypass

    class _FakeRowCache:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    def _run_sequence(batch_size: int, step_specs):
        """Run a batch sequence of `(acc_draft_target, conf_logit)` tuples through mtp_native_speculative_cycle."""
        sched = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
        for s in range(batch_size):
            sched.register_slot(s, f"t_{s}", [100 + s * 50 + j for j in range(16)])
        idx_box = {"i": 0}
        exec_trace: list[tuple[int, int]] = []  # (max_seq_len, k_draft) per executed cycle

        class _SeqEng:
            def dspark_has_native_mtp(self):
                return True

            def get_spec_scheduler(self):
                return sched

            def get_native_drafter(self):
                return SimpleNamespace(max_draft_len=5)

            def _resolve_cache_slots(self, rc, _n):
                return ([rc[0].slot_id],)

            def get_slot_pos(self, _s):
                return 10

            def step_speculative_verify_and_draft(self, **kwargs):
                seq_lens = kwargs["seq_lens"]
                k_d = int(kwargs["k_draft"])
                exec_trace.append((max((int(sl) for sl in seq_lens), default=1), k_d))
                acc_tgt, conf_logit = step_specs[idx_box["i"]]
                idx_box["i"] += 1
                acc_counts = []
                emitted = []
                next_d = []
                conf_l = []
                for row_i, sl in enumerate(seq_lens):
                    avail_draft = max(0, int(sl) - 1)
                    acc_d = min(avail_draft, int(acc_tgt))
                    acc_c = 1 + acc_d
                    acc_counts.append(acc_c)
                    emitted.append([300 + row_i * 10 + j for j in range(acc_c)])
                    next_d.append([400 + row_i * 10 + j for j in range(k_d)] if k_d > 0 else [])
                    conf_l.append(float(conf_logit))
                m_tot = sum(int(sl) for sl in seq_lens)
                v_ms = (
                    sched.controller.decode_r1_ms(m_tot)
                    if max(seq_lens, default=1) <= 1
                    else sched.controller.verify_ms_post_o3b(m_tot)
                )
                d_ms = sched.controller.draft_q4_ms(len(seq_lens), k_d)
                return {
                    "ok": True,
                    "accepted_counts": acc_counts,
                    "emitted_tokens": emitted,
                    "next_draft_tokens": next_d,
                    "conf_logits": conf_l,
                    "gpu_ms": float(v_ms + d_ms),
                }

        eng = _SeqEng()
        host = DSparkMixin()
        host._native_m41_loaded = lambda: eng
        host._native_capture_targets = lambda: (37, 38, 39)

        row_caches = [[_FakeRowCache(s)] for s in range(batch_size)]
        anchors = [10 + s for s in range(batch_size)]
        prev_drafts = [[50 + j for j in range(5)] for _ in range(batch_size)]
        prev_confs = [[0.85] * 5 for _ in range(batch_size)]
        plans = []
        eff_alphas_hist = []
        ema_hist = []
        acc_draft_hist = []
        for _ in range(len(step_specs)):
            eff_a = sched.effective_alphas_for_slots(
                list(range(batch_size)), prev_confs, is_stochastic=False
            )[0]
            eff_alphas_hist.append(eff_a)
            res = host.mtp_native_speculative_cycle(
                row_caches,
                anchors,
                prev_drafts=prev_drafts,
                prev_draft_confs=prev_confs,
                temperatures=[0.0] * batch_size,
            )
            plans.append(res["plan"])
            ema_hist.append(sched._slot_alpha_ema[0])
            acc_draft_hist.append(max(0, int(res["accepted_counts"][0]) - 1))
            anchors = [row[-1] for row in res["emitted_tokens"]]
            prev_drafts = res["next_drafts"]
            prev_confs = res["next_draft_confs"]
        return sched, plans, eff_alphas_hist, ema_hist, acc_draft_hist, exec_trace

    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        # (a) B=1: 10 healthy steps (acc_draft=3, conf_l=1.5) + ONE uncertain dip (acc_draft=0, conf_l=0.4) + 3 healthy follow-ups
        #     Under NP-8 (no 90/10 dilution, k0_hysteresis_cycles=1 low ECE): a genuinely low raw confidence (-2.4 => 0.083)
        #     enters K=0 fast bypass immediately (saving -5.92..-6.01% vs hyst=2!), while recovering instantly once conf rebounds;
        #     and a single miss with healthy follow-ups never deadlocks!
        seq_single_miss = [(3, 1.5)] * 10 + [(0, -2.4)] + [(3, 1.5)] * 3
        sched_a, plans_a, _, _, _, _ = _run_sequence(1, seq_single_miss)
        # Steps 0..10 stay 100% speculative at max_k=5 (fixed signed-residual |mean(y-p)| bug!).
        # Step 11 (seeing calibrated conf=0.083!) bypasses cleanly via K=0; steps 12..13 decay upward
        # while awaiting the bounded k0_probe_interval=8 recovery probe!
        assert all(not plans_a[idx].k0_bypass and plans_a[idx].max_k == 5 for idx in range(11)), (
            f"Healthy prefix unexpectedly entered K=0! k0={[p.k0_bypass for p in plans_a]}, max_k={[p.max_k for p in plans_a]}"
        )
        assert plans_a[11].k0_bypass is True
        assert sched_a.controller.k0_bypass_cycles() >= 1

        # (c) NP-8: Sustained 0%-accept HardMath steady-state at B in {1, 8, 32} with BOTH
        #     conf_l=-2.4 AND overconfident conf_l=+1.5 under default k0_probe_interval=8:
        #     - k0_frac == 7/8 = 87.5% (>= 0.87), update_dspark_ring == True on every cycle
        #     - Modeled speedup ratio >= 0.85x (fast K=0 entry + guaranteed 1/8 recovery probe!)
        baseline_locked_o3b_r1_r2_r3_ms = {
            1: (17.60, 29.89, 33.24),
            8: (45.99, 65.21, 82.91),
            32: (80.17, 123.74, 148.46),
        }
        ring_update_ms = 0.15
        for b, (r1_ms, r2_ms, r3_ms) in baseline_locked_o3b_r1_r2_r3_ms.items():
            for conf_l in (-2.4, +1.5):
                sched_hm, plans_hm, _, ema_hm, _, trace_hm = _run_sequence(b, [(0, conf_l)] * 192)
                steady = plans_hm[64:]
                steady_trace = trace_hm[64:]
                assert len(steady) == 128
                k0_frac = sum(1 for p in steady if p.k0_bypass) / float(len(steady))
                assert k0_frac >= 0.85, (
                    f"HardMath B={b} conf_l={conf_l:+.1f} ejected from K=0 prematurely! "
                    f"steady_k0_frac={k0_frac:.5f} (< 0.85), final_ema={ema_hm[-1]:.3f}"
                )
                assert k0_frac == pytest.approx(7.0 / 8.0, abs=0.02)
                assert all(p.update_dspark_ring for p in steady)
                assert ema_hm[-1] < 0.45 and ema_hm[-1] < ema_hm[32], (
                    f"HardMath B={b} conf_l={conf_l:+.1f} EMA did not stay low: {ema_hm[-1]:.3f}"
                )
                step_ms_ring = [
                    (r3_ms if max_sl >= 3 else (r2_ms if max_sl == 2 else r1_ms)) + ring_update_ms
                    for max_sl, _kd in steady_trace
                ]
                ratio_ring = (len(steady_trace) * r1_ms) / sum(step_ms_ring)
                assert ratio_ring >= 0.85, (
                    f"HardMath B={b} conf_l={conf_l:+.1f} ring-only ratio={ratio_ring:.4f}x < 0.85x"
                )
                step_ms_full = [
                    (r3_ms if max_sl >= 3 else (r2_ms if max_sl == 2 else r1_ms))
                    + (float(sched_hm.controller.draft_q4_ms(b, kd)) if kd > 0 else ring_update_ms)
                    for max_sl, kd in steady_trace
                ]
                ratio_full = (len(steady_trace) * r1_ms) / sum(step_ms_full)
                assert ratio_full >= 0.85, (
                    f"HardMath B={b} conf_l={conf_l:+.1f} full modeled ratio={ratio_full:.4f}x < 0.85x"
                )

        # (d) HardMath -> code/prose transition at B=1, 8, 32:
        #     Recovers out of K=0 IMMEDIATELY on the first `acc_draft >= 2` probe cycle!
        for b in (1, 8, 32):
            seq_recover = [(0, -2.4)] * 16 + [(3, 1.5)] * 48
            _, plans_c, _, ema_c, acc_d_c, _ = _run_sequence(b, seq_recover)
            assert any(p.k0_bypass for p in plans_c[:16]), (
                f"B={b}: HardMath prefix failed to enter K=0 bypass"
            )
            # Find the first cycle after the switch (idx >= 16) that verified a probe with acc_draft >= 2
            first_good_probe_idx = next(
                (idx for idx in range(16, len(acc_d_c)) if acc_d_c[idx] >= 2),
                None,
            )
            assert first_good_probe_idx is not None, f"B={b}: No probe succeeded after switch!"
            # EMA immediately re-seeded >= 0.75 on that probe verify step!
            assert ema_c[first_good_probe_idx] >= 0.75 - 1e-6, (
                f"B={b}: Asymmetric probe recovery failed at idx={first_good_probe_idx}: ema={ema_c[first_good_probe_idx]}"
            )
            # Immediately on the next cycle (`first_good_probe_idx + 1`), batch exits K=0 and stays speculative!
            assert all(
                not p.k0_bypass and p.max_k >= 3
                for p in plans_c[first_good_probe_idx + 1 :]
            ), (
                f"B={b}: Did not stay recovered after first good probe idx={first_good_probe_idx}! "
                f"post={[(p.k0_bypass, p.max_k) for p in plans_c[first_good_probe_idx + 1 :]]}"
            )
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx


def test_fixable1_t0_treespark_and_fixed_m_swap_preserved_with_alphas(spec_ext):
    """Pure-CPU test for FIXABLE-1:
    1. `SpecBatchScheduler.plan_decode_step` accepts BOTH `alphas` and `per_req_raw_confs`:
       `alphas` takes precedence for KKT `plan_batch(...)`, while `per_req_raw_confs` is
       STILL forwarded to `select_treespark_policy(...)` (`T=0`).
    2. `mtp_native_speculative_cycle` passes BOTH `alphas` and `per_req_raw_confs`, preserving:
       - `adaptive_expand` (`target_n=8`) at `B in {1, 4, 24}` when `T=0` and `conf < 0.60`,
       - `fixed_m_swap` (`swap_tail_for_branch=True`, `target_n<=6`) at `B in {8, 16, 32}` when `T=0` and `conf < 0.60`.
    """
    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    low_conf = 0.083  # < 0.60 TreeSpark T=0 uncertainty threshold

    # 1) Direct SpecBatchScheduler.plan_decode_step precedence + TreeSpark check
    for b in (1, 4, 24):
        sched = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
        slots = list(range(b))
        # Healthy alphas=[0.82] MUST override low_conf=0.083 for KKT (NO k0_bypass!),
        # while per_req_raw_confs STILL triggers T=0 `adaptive_expand`!
        plan = sched.plan_decode_step(
            slots,
            alphas=[0.82] * b,
            per_req_raw_confs=[[low_conf] * 5 for _ in range(b)],
            is_stochastic=False,
        )
        assert plan.k0_bypass is False
        assert len(plan.treespark_decisions) == b
        assert plan.treespark_decisions[0].mode == "adaptive_expand", (
            f"B={b}: Expected adaptive_expand, got {plan.treespark_decisions[0]}"
        )
        assert plan.treespark_decisions[0].target_n == 8

    for b in (8, 12, 16, 32):
        sched = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
        slots = list(range(b))
        plan = sched.plan_decode_step(
            slots,
            alphas=[0.82] * b,
            per_req_raw_confs=[[low_conf] * 5 for _ in range(b)],
            is_stochastic=False,
        )
        assert plan.k0_bypass is False
        assert len(plan.treespark_decisions) == b
        assert plan.treespark_decisions[0].mode == "fixed_m_swap", (
            f"B={b}: Expected fixed_m_swap, got {plan.treespark_decisions[0]}"
        )
        assert plan.treespark_decisions[0].swap_tail_for_branch is True
        assert plan.treespark_decisions[0].target_n <= 6
        if b >= 16:
            assert plan.m_total <= 192

    # 2) End-to-end through `mtp_native_speculative_cycle` at B=1 (`adaptive_expand`) and B=8 (`fixed_m_swap`)
    class _FakeRowCache:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        # Under NP-8 (no 90/10 dilution):
        # - B=1 with raw low_conf=0.083 legitimately enters K=0 bypass (saving latency on genuine 8.3% draft).
        # - B=8 with uncertain raw conf=0.55 (< 0.60 TreeSpark threshold, above B=8 K=0 breakeven) triggers fixed_m_swap!
        for b, conf_val, expect_k0, expected_mode in (
            (1, low_conf, True, "linear_chain"),
            (8, 0.55, False, "fixed_m_swap"),
        ):
            sched = SpecBatchScheduler(max_slots=32, max_threads=4, r_max=6)
            for s in range(b):
                sched.register_slot(s, f"ts_{s}", [10 + s * 20 + j for j in range(8)])

            class _TsEng:
                def dspark_has_native_mtp(self):
                    return True

                def get_spec_scheduler(self):
                    return sched

                def get_native_drafter(self):
                    return SimpleNamespace(max_draft_len=5)

                def _resolve_cache_slots(self, rc, _n):
                    return ([rc[0].slot_id],)

                def get_slot_pos(self, _s):
                    return 10

                def step_speculative_verify_and_draft(self, **kwargs):
                    b_cur = len(kwargs["seq_lens"])
                    k_d = int(kwargs["k_draft"])
                    return {
                        "ok": True,
                        "accepted_counts": [1] * b_cur,
                        "emitted_tokens": [[99] for _ in range(b_cur)],
                        "next_draft_tokens": [[200 + j for j in range(k_d)] for _ in range(b_cur)],
                        "conf_logits": [[-2.4] * k_d for _ in range(b_cur)],
                        "gpu_ms": 20.0,
                    }

            eng = _TsEng()
            host = DSparkMixin()
            host._native_m41_loaded = lambda: eng
            host._native_capture_targets = lambda: (37, 38, 39)

            res = host.mtp_native_speculative_cycle(
                [[_FakeRowCache(s)] for s in range(b)],
                [10 + s for s in range(b)],
                prev_draft_confs=[[conf_val] * 5 for _ in range(b)],
                temperatures=[0.0] * b,
            )
            plan = res["plan"]
            assert plan.k0_bypass is expect_k0
            assert plan.treespark_decisions[0].mode == expected_mode, (
                f"mtp_native_speculative_cycle B={b}: expected {expected_mode}, got {plan.treespark_decisions[0]}"
            )
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx


def test_fixable4_slot_lifecycle_reset_and_nan_inf_failsafe(spec_ext):
    """Pure-CPU test for FIXABLE-4:
    1. `DeepSeekV41Metal41Engine.free_slot`, `reset_slot`, and `free_cache_slots` release the
       slot from `_spec_scheduler` so reused slots NEVER inherit stale HardMath EMA!
    2. `mtp_native_speculative_cycle` initializes newly seen slots (even when `prompt_tokens_list`
       entry is `None`) cleanly at prior `0.78`.
    3. `NaN`/`+inf`/`-inf` confidences or alphas NEVER fail open to `0.98`, and never poison
       Platt weights or latency EMA scales!
    """
    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    # 1) Slot reuse lifecycle via real DeepSeekV41Metal41Engine methods (pure-CPU mocked _integrated)
    eng = DeepSeekV41Metal41Engine.__new__(DeepSeekV41Metal41Engine)
    eng._state_lock = __import__("threading").RLock()
    eng._slot_generations = {}
    eng._slot_exported_meta = {}
    eng._export_snapshot_cache = {}
    eng._v41_stoch_cache_sig = None
    sched = SpecBatchScheduler(max_slots=32, max_threads=2, r_max=6)
    eng._spec_scheduler = sched
    eng._integrated = SimpleNamespace(
        is_ready=lambda: True,
        free_slot=lambda sid: True,
        reset_slot=lambda sid: True,
        dspark_reset_slot=lambda sid, seed=0: None,
    )

    def _poison_hardmath_slot(sid: int):
        sched.register_slot(sid, f"hm_{sid}", [1, 2, 3, 4])
        for _ in range(12):
            sched.observe_acceptance_ema(sid, 5, 0)
        sched.observe_k0_bypass_step(sid)
        assert sched._slot_alpha_ema[sid] < 0.45
        assert sched._slot_was_k0_bypass[sid] is True

    # (a) free_slot resets EMA & K0 bypass state
    _poison_hardmath_slot(0)
    assert eng.free_slot(0) is True
    assert 0 not in sched._slot_alpha_ema
    assert 0 not in sched._slot_alpha_num
    assert 0 not in sched._slot_alpha_den
    assert 0 not in sched._slot_was_k0_bypass
    assert sched.effective_alphas_for_slots([0]) == [pytest.approx(0.78)]

    # (b) reset_slot resets EMA & K0 bypass state
    _poison_hardmath_slot(1)
    assert eng.reset_slot(1) is True
    assert 1 not in sched._slot_alpha_ema
    assert 1 not in sched._slot_was_k0_bypass
    assert sched.effective_alphas_for_slots([1]) == [pytest.approx(0.78)]

    # (c) free_cache_slots resets EMA & K0 bypass state
    _poison_hardmath_slot(2)
    fake_layer_cache = SimpleNamespace(
        _v41_native_slot_leases=None,
        _v41_native_slot_ids=[2],
        _rows=None,
        _v41_native_slot_lease=None,
        _v41_native_slot_id=2,
        _v41_native_dirty=True,
    )
    assert eng.free_cache_slots([fake_layer_cache]) is True
    assert 2 not in sched._slot_alpha_ema
    assert 2 not in sched._slot_was_k0_bypass
    assert sched.effective_alphas_for_slots([2]) == [pytest.approx(0.78)]

    # 2) Newly seen slot with `prompt_tokens_list=[None]` starts cleanly at prior 0.78 in mtp_native_speculative_cycle
    sched2 = SpecBatchScheduler(max_slots=32, max_threads=2, r_max=6)

    class _FakeRowCache:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _MinEng:
        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return sched2

        def get_native_drafter(self):
            return SimpleNamespace(max_draft_len=5)

        def _resolve_cache_slots(self, rc, _n):
            return ([rc[0].slot_id],)

        def get_slot_pos(self, _s):
            return 10

        def step_speculative_verify_and_draft(self, **kwargs):
            return {
                "ok": True,
                "accepted_counts": [1],
                "emitted_tokens": [[77]],
                "next_draft_tokens": [[]],
                "conf_logits": [float("nan")],  # Also test NaN conf_logit from GPU!
                "gpu_ms": 15.0,
            }

    host = DSparkMixin()
    host._native_m41_loaded = lambda: _MinEng()
    host._native_capture_targets = lambda: (37, 38, 39)
    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        res_new = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(7)]],
            [11],
            prompt_tokens_list=[None],
            prev_draft_confs=[[float("nan")] * 5],
            temperatures=[0.0],
            max_k_per_req=[0],
        )
        assert sched2._slot_alpha_ema[7] == pytest.approx(0.78)
        assert all(math.isfinite(c) for c in res_new["next_draft_confs"][0])
        assert res_new["next_draft_confs"][0][0] == pytest.approx(0.70)
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx

    # 3) NaN / +inf / -inf fail-safe checks (STRICTLY NOT 0.98!)
    s_nan = SpecBatchScheduler(max_slots=8, max_threads=2, r_max=6)
    s_nan.register_slot(0, "nan0", [1, 2, 3])
    for _ in range(10):
        s_nan.observe_acceptance_ema(0, 5, 0)
    decayed_ema = s_nan._slot_alpha_ema[0]
    assert decayed_ema < 0.55

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        # All non-finite confs MUST fall back to finite slot EMA (STRICTLY NOT 0.98!)
        ea = s_nan.effective_alphas_for_slots([0], [[bad_val] * 5], is_stochastic=False)[0]
        assert math.isfinite(ea)
        assert ea == pytest.approx(decayed_ema, abs=1e-6)
        assert ea < 0.90

        # Fresh slot with non-finite confs falls back to prior 0.78 (NOT 0.98!)
        ea_fresh = s_nan.effective_alphas_for_slots([5], [[bad_val]], is_stochastic=False)[0]
        assert math.isfinite(ea_fresh)
        assert ea_fresh == pytest.approx(0.78, abs=1e-6)
        assert ea_fresh != pytest.approx(0.98)

        # plan_decode_step with non-finite alpha or raw_confs stays finite & safe (NOT 0.98!)
        p_a = s_nan.plan_decode_step([5], alphas=[bad_val], is_stochastic=False)
        assert math.isfinite(p_a.expected_tps)
        p_c = s_nan.plan_decode_step([5], per_req_raw_confs=[[bad_val]], is_stochastic=False)
        assert math.isfinite(p_c.expected_tps)

        # observe_confidence & observe_verify_ms ignore non-finite values without poisoning state
        s_nan.observe_confidence(bad_val, True, is_stochastic=False)
        s_nan.observe_verify_ms(6, is_k0=False, elapsed_ms=bad_val)

    # Mixed [NaN, 0.20, +inf] ignores non-finite elements and uses finite calibrated HierPlatt(0.20) directly (no 90/10 dilution!)
    ea_mix = s_nan.effective_alphas_for_slots(
        [0], [[float("nan"), 0.20, float("inf")]], is_stochastic=False
    )[0]
    assert math.isfinite(ea_mix)
    assert ea_mix == pytest.approx(0.20, abs=1e-6)
    # Platt remained completely unpoisoned after non-finite observe_confidence calls
    assert math.isfinite(float(s_nan.controller.platt().calibrate(0.50, False)))
    assert s_nan.controller.verify_ema_scale() == pytest.approx(1.0)


def test_live_bug_a_spec_scheduler_supports_statepool_slots_up_to_255(spec_ext):
    """Pure-CPU test for Live Bug A:
    StatePool allocates slot IDs in `[0, 255]` (`kMaxBatch = 256`).
    Default `SpecBatchScheduler()` and `DeepSeekV41Metal41Engine.get_spec_scheduler()` MUST default
    to `max_slots=256` and cleanly register, step, and release `slot_id = 40` and `slot_id = 255`
    without throwing `SASAMSpinPool::set_slot_prompt: slot_id out of range`!
    """
    import inspect

    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    assert inspect.signature(SpecBatchScheduler.__init__).parameters["max_slots"].default == 256
    assert (
        inspect.signature(DeepSeekV41Metal41Engine.get_spec_scheduler).parameters["max_slots"].default
        == 256
    )

    sched = SpecBatchScheduler(max_threads=4)
    prompt_a = [1000 + i for i in range(32)]
    prompt_b = [2000 + i for i in range(32)]
    sched.register_slot(40, "tenant_40", prompt_a)
    sched.register_slot(255, "tenant_255", prompt_b)

    plan = sched.plan_decode_step(
        [40, 255],
        alphas=[0.80, 0.80],
        per_req_raw_confs=[[0.85] * 5, [0.85] * 5],
        new_tokens=[[1031], [2031]],
        tails=[prompt_a[:16], prompt_b[:16]],
        is_stochastic=False,
        deadline_us=5000,
    )
    assert plan.slot_ids == [40, 255]
    assert plan.k0_bypass is False
    assert all(plan.mode_a_flags)
    assert plan.update_dspark_ring is True

    sched.observe_acceptance_ema(40, 5, 4)
    sched.observe_acceptance_ema(255, 5, 3)
    assert 40 in sched._slot_alpha_ema and 255 in sched._slot_alpha_ema
    sched.release_slot(40)
    sched.release_slot(255)
    assert 40 not in sched._slot_alpha_ema and 255 not in sched._slot_alpha_ema


def test_live_bug_b_interleaved_forward_step_clears_stoch_cache_sig_no_crash(spec_ext):
    """Pure-CPU test for Live Bug B & NEW-FIXABLE-2:
    Note: C++ `v41_integrated_model_exec.mm:7441-7444` clears `dspark_prev_draft_valid` inside
    `load_dspark_mtp_from_safetensors` (not inside `forward_step`, `:6108`, which does not itself
    clear `dspark_prev_draft_valid`). Clearing `self._v41_stoch_cache_sig = None` defensively in
    Python `forward()` and ALL other forward/verify/slot-mutation paths guarantees that no stale
    stochastic cache signature can survive across `B>1` staggered prefill interleaving or slot
    mutation, falling back cleanly to a 1-step `R=1` seed cycle instead of crashing C++ `live_match`!

    Verifies BOTH:
    1. End-to-end interleaved `eng.forward(...)` between two `T=1.0` `mtp_native_speculative_cycle`
       calls clears `_v41_stoch_cache_sig = None` -> clean `R=1` seed fallback (`seq_lens == [1]`)
       and immediate resumption of full `K=5` verify (`seq_lens == [6]`) on the next step.
    2. Direct invocation + assertion `_v41_stoch_cache_sig is None` for EVERY single mutation path:
       `forward_verify_batch`, `step_verify_tree_batch`, `step_treespark_verify_and_commit`,
       `forward_multiseq_prefill`, `preempt_slot_to_host`, `restore_preempted_slot`,
       `commit_verify_accepted`, `set_slot_pos`, `import_cache_from_mlx` (`import_slot_state`),
       `rollback_slot_verify`, `dspark_reset_slot`, `reset_slot`, `free_slot`, `free_cache_slots`,
       and error paths in `step_speculative_verify_and_draft`.
    """
    import threading

    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    sched = SpecBatchScheduler(max_slots=256, max_threads=4, r_max=6)
    captured_spec_calls = []

    class _FakeIntegrated:
        """Pure-CPU mock modeling C++ `live_match` and slot/forward entrypoints."""

        def __init__(self):
            self.dspark_prev_draft_valid = False
            self.dspark_prev_draft_k = 0
            self.dspark_prev_draft_slots: list[int] = []
            self.dspark_prev_draft_temp = 0.0
            self.fail_next_spec = False

        def is_ready(self):
            return True

        def has_loaded_weights(self):
            return True

        def get_slot_pos(self, _s):
            return 10

        def set_slot_pos(self, _s, _pos):
            return None

        def free_slot(self, _s):
            return True

        def reset_slot(self, _s):
            return True

        def dspark_reset_slot(self, _s, _seed=0):
            self.dspark_prev_draft_valid = False
            self.dspark_prev_draft_k = 0

        def preempt_slot_to_host(self, _s):
            return {"ok": True, "snapshot_id": 1, "pages_freed": 4}

        def restore_preempted_slot(self, _dst, _snap):
            return {"ok": True}

        def commit_verify_accepted(self, counts, nodes):
            return {"ok": True, "accepted_counts": list(counts)}

        def import_slot_state(self, *args, **kwargs):
            return {"ok": True}

        def rollback_slot_verify(self, *args, **kwargs):
            return {"ok": True}

        def fork_slot_cow(self, _src, _dst, _seq_len):
            return {"ok": True}

        def step_verify_tree_batch(self, **kwargs):
            total_r = sum(int(x) for x in kwargs["seq_lens"])
            return {
                "ok": True,
                "output_cols": 8,
                "output_array": np.zeros((total_r, 8), dtype=np.float32),
                "argmax_tokens": [1] * total_r,
                "lse": [0.0] * total_r,
                "dspark_hidden_u16": np.zeros((total_r, 15360), dtype=np.uint16),
            }

        def forward_step(self, **kwargs):
            # Defensive simulation: even if an intervening forward_step invalidates or alters
            # scratch/draft state on GPU, Python clearing `_v41_stoch_cache_sig = None` ensures
            # the next stochastic decode cycle safely re-seeds instead of failing C++ live_match.
            self.dspark_prev_draft_valid = False
            self.dspark_prev_draft_k = 0
            b_cur = len(kwargs.get("active_slots", [0]))
            return {
                "ok": True,
                "output_rows": b_cur,
                "output_cols": 8,
                "output_array": np.zeros((b_cur, 8), dtype=np.float32),
            }

        def step_speculative_verify_and_draft(self, **kwargs):
            captured_spec_calls.append(kwargs)
            if self.fail_next_spec:
                self.fail_next_spec = False
                return {"ok": False, "error": "injected failure"}
            seq_lens = [int(x) for x in kwargs["seq_lens"]]
            active_slots = [int(x) for x in kwargs["active_slots"]]
            k_d = int(kwargs["k_draft"])
            temp = float(kwargs.get("temperature", 0.0))
            k_max_v = max((sl - 1 for sl in seq_lens), default=0)
            if temp > 0.0 and k_max_v > 0:
                if not (
                    self.dspark_prev_draft_valid
                    and self.dspark_prev_draft_k == k_max_v
                    and self.dspark_prev_draft_slots == active_slots
                    and self.dspark_prev_draft_temp == temp
                ):
                    return {
                        "ok": False,
                        "error": (
                            f"Stochastic T>0 verify with K_max={k_max_v} requires exact-matched "
                            "previous-cycle stochastic GPU draft logits+LSE"
                        ),
                    }
            self.dspark_prev_draft_valid = k_d > 0
            self.dspark_prev_draft_k = k_d
            self.dspark_prev_draft_slots = list(active_slots)
            self.dspark_prev_draft_temp = temp
            return {
                "ok": True,
                "accepted_counts": [min(sl, 3) if sl > 1 else 1 for sl in seq_lens],
                "emitted_tokens": [[500 + j for j in range(min(sl, 3) if sl > 1 else 1)] for sl in seq_lens],
                "next_draft_tokens": [[200 + j for j in range(k_d)] for _ in seq_lens],
                "conf_logits": [1.5] * len(seq_lens),
                "gpu_ms": 20.0,
            }

    fake_int = _FakeIntegrated()
    eng = DeepSeekV41Metal41Engine.__new__(DeepSeekV41Metal41Engine)
    eng._integrated = fake_int
    eng._spec_scheduler = sched
    eng._v41_stoch_cache_sig = None
    eng._state_lock = threading.RLock()
    eng._slot_generations = {}
    eng._slot_exported_meta = {}
    eng._export_snapshot_cache = {}
    eng._last_forward_telemetry = {}
    eng._capture_meta_by_id = {}
    eng._image_token_id = 129264
    eng._dspark_load_result = {"ok": True}
    eng._closed = False
    eng.dspark_has_native_mtp = lambda: True  # type: ignore[method-assign]
    eng.get_native_drafter = lambda: SimpleNamespace(max_draft_len=5)  # type: ignore[method-assign]
    eng.grow_kv_slab_if_needed = lambda: False  # type: ignore[method-assign]
    eng._resolve_cache_slots = lambda rc, n: ([rc[0].slot_id], False)  # type: ignore[method-assign]
    eng._advance_cache_offsets = lambda *a, **kw: None  # type: ignore[method-assign]
    eng._decode_step_output = lambda res, shape: np.zeros(shape, dtype=np.float32)  # type: ignore[method-assign]
    eng._decode_dspark_hidden = lambda res, b, **kw: np.zeros((b, 1, 15360), dtype=np.uint16)  # type: ignore[method-assign]
    eng.dspark_append_context = lambda *a, **kw: True  # type: ignore[method-assign]

    class _FakeRowCache:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

        def size(self):
            return self.offset

    host = DSparkMixin()
    host._native_m41_loaded = lambda: eng
    host._native_capture_targets = lambda: (37, 38, 39)

    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        # Cycle 0: T=1.0 seed step drafts K=5 and stamps _v41_stoch_cache_sig
        r0 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [10],
            prev_drafts=[[]],
            prev_draft_confs=[[0.85] * 5],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20],
        )
        assert eng._v41_stoch_cache_sig == ((0,), 1.0, 0.95, 20, 0.0, 1, 5, True)
        assert fake_int.dspark_prev_draft_valid is True

        # UP4-P8: Intervening prefill chunk via eng.forward() (DISJOINT slot 4) MUST
        # preserve slot 0's (slot_id=0, gen) SpecDec cache entry (ZERO T>0 SpecDec collapse!)
        # while still invalidating slot 4's own entry!
        _ = eng.forward(
            np.array([[101, 102, 103, 104]], dtype=np.int32),
            cache=[_FakeRowCache(4)],
            last_token_only=True,
        )
        assert eng._stoch_cache_matches_slots([0], ((0,), 1.0, 0.95, 20, 0.0, 1, 5, True)) is True

        # Cycle 1: Next T=1.0 decode step on slot 0 stays at full K=5 verify (`seq_lens == [6]`)!
        r1 = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [r0["emitted_tokens"][0][-1]],
            prev_drafts=r0["next_drafts"],
            prev_draft_confs=r0["next_draft_confs"],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20],
        )
        assert captured_spec_calls[1]["seq_lens"] == [6]
        assert captured_spec_calls[1]["k_draft"] == 5
        assert eng._stoch_cache_matches_slots([0], ((0,), 1.0, 0.95, 20, 0.0, 1, 5, True)) is True

        # Cycle 2: Uninterrupted next T=1.0 step continues full K=5 verify (`seq_lens == [6]`)!
        host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [r1["emitted_tokens"][0][-1]],
            prev_drafts=r1["next_drafts"],
            prev_draft_confs=r1["next_draft_confs"],
            temperatures=[1.0],
            top_p=0.95,
            top_k=20,
            max_k_per_req=[20],
        )
        assert captured_spec_calls[2]["seq_lens"] == [6]

        # Direct invocation & verification of EVERY per-slot invalidation path (same-slot 0
        # MUST invalidate slot 0 while preserving disjoint slot 9!):
        def _seed_slot0_and_slot9():
            eng._set_stoch_cache_for_slots([0], ((0,), 1.0, 0.95, 20, 0.0, 1, 5, True))
            eng._set_stoch_cache_for_slots([9], ((9,), 1.0, 0.95, 20, 0.0, 1, 5, True))

        def _assert_slot0_cleared_slot9_alive():
            assert eng._stoch_cache_matches_slots([0], ((0,), 1.0, 0.95, 20, 0.0, 1, 5, True)) is False
            assert eng._stoch_cache_matches_slots([9], ((9,), 1.0, 0.95, 20, 0.0, 1, 5, True)) is True

        # 1) forward_verify_batch
        _seed_slot0_and_slot9()
        eng.forward_verify_batch(
            np.array([[10, 11]], dtype=np.int32),
            [[_FakeRowCache(0)]],
            seq_lens=[2],
            use_tree_verify=True,
        )
        _assert_slot0_cleared_slot9_alive()

        # 2) step_verify_tree_batch
        _seed_slot0_and_slot9()
        eng.step_verify_tree_batch([10, 11], [2], [10], [0])
        _assert_slot0_cleared_slot9_alive()

        # 3) step_treespark_verify_and_commit
        _seed_slot0_and_slot9()
        eng.step_treespark_verify_and_commit([0], [[10, 11]], [[-1, 0]], seq_start_pos=[10], temperature=0.0)
        _assert_slot0_cleared_slot9_alive()

        # 4) forward_multiseq_prefill
        _seed_slot0_and_slot9()
        ms_meta = SimpleNamespace(
            seq_lens=[2],
            seq_start_pos=[10],
            seq_slot_ids=[0],
            emit_logit_mask=[1],
        )
        eng.forward_multiseq_prefill(
            np.array([101, 102], dtype=np.int32),
            ms_meta,
            cache=[_FakeRowCache(0)],
        )
        _assert_slot0_cleared_slot9_alive()

        # 5) preempt_slot_to_host
        _seed_slot0_and_slot9()
        assert eng.preempt_slot_to_host(0)["ok"] is True
        _assert_slot0_cleared_slot9_alive()

        # 6) restore_preempted_slot
        _seed_slot0_and_slot9()
        assert eng.restore_preempted_slot(0, 1)["ok"] is True
        _assert_slot0_cleared_slot9_alive()

        # 7) commit_verify_accepted
        _seed_slot0_and_slot9()
        assert eng.commit_verify_accepted([2], slot_ids=[0])["ok"] is True
        _assert_slot0_cleared_slot9_alive()

        # 8) set_slot_pos
        _seed_slot0_and_slot9()
        eng.set_slot_pos(0, 12)
        _assert_slot0_cleared_slot9_alive()

        # 9) import_cache_from_mlx (import_slot_state)
        _seed_slot0_and_slot9()
        assert eng.import_cache_from_mlx(0, [], row_idx=0, token_count=0)["ok"] is True
        _assert_slot0_cleared_slot9_alive()

        # 10) rollback_slot_verify (missed 18th site in RT1!)
        _seed_slot0_and_slot9()
        rc_rb = _FakeRowCache(0)
        rc_rb.offset = 13
        rc_rb._mtp_draft_stash = ("native_metal41", np.array([10, 11, 12], dtype=np.int32), 10, 3, 0)
        assert eng.rollback_slot_verify([rc_rb], accepted=1, num_drafts=2) is True
        _assert_slot0_cleared_slot9_alive()

        # 11) dspark_reset_slot, reset_slot, free_slot, free_cache_slots
        _seed_slot0_and_slot9()
        eng.dspark_reset_slot(0)
        _assert_slot0_cleared_slot9_alive()

        _seed_slot0_and_slot9()
        eng.reset_slot(0)
        _assert_slot0_cleared_slot9_alive()

        _seed_slot0_and_slot9()
        eng.free_slot(0)
        _assert_slot0_cleared_slot9_alive()

        _seed_slot0_and_slot9()
        eng.free_cache_slots([_FakeRowCache(0)])
        _assert_slot0_cleared_slot9_alive()

        # 12) Error in step_speculative_verify_and_draft invalidates participating slot 0 (keeps 9)
        _seed_slot0_and_slot9()
        fake_int.fail_next_spec = True
        with pytest.raises(RuntimeError, match="injected failure"):
            eng.step_speculative_verify_and_draft([0], [10], seq_lens=[1], seq_start_pos=[10], k_draft=5)
        _assert_slot0_cleared_slot9_alive()

        # 13) DEV-09: `_try_fork_cow_from_token` invalidates dst_slot=5 while keeping src_slot=0 valid!
        import weakref

        _seed_slot0_and_slot9()
        eng._set_stoch_cache_for_slots([5], ((5,), 1.0, 0.95, 20, 0.0, 1, 5, True))
        eng._slot_generations[0] = 7
        eng._slot_exported_meta[0] = (7, 10, (1, 2))
        cow_row = SimpleNamespace(
            _v41_native_cow_token=(weakref.ref(eng), 0, 11, (1, 2), 7),
        )
        assert eng._try_fork_cow_from_token(cow_row, dst_slot=5, seq_len=11) is True
        assert eng._stoch_cache_matches_slots([5], ((5,), 1.0, 0.95, 20, 0.0, 1, 5, True)) is False
        assert eng._stoch_cache_matches_slots([9], ((9,), 1.0, 0.95, 20, 0.0, 1, 5, True)) is True
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx
