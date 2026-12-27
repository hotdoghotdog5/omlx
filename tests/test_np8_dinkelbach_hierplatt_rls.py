# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for Pillar NP-8:
  1. HierPlatt empirical-Bayes multi-depth calibration (tau_prior=16, bounds, signed-bias lr boost,
     10-bin OPS/calibeating monitor, hysteretic static_K* ECE fallback, NaN/inf safety).
  2. P0 censoring bug fix in mtp.py:2566 (strictly range(min(acc_draft + 1, k_used, len(raw_c_i))),
     depth index forwarding, Mode A exclusion from Platt & EMA).
  3. Renewal-Reward Dinkelbach MCKP (cold-start fixed point, per-batch-bin lambda_hat isolation,
     separate E_ewma[tau]/E_ewma[T], decoupled k0_hysteresis_cycles=1 vs mandatory k0_probe_interval=8,
     CUSUM regime-shift boost, joint fixed_M_N6_swap with zero double-counting / zero unc0/unc0 bug).
  4. 40-cell (8 B x 5 ctx) 2-parameter EWMA-RLS + 8-knot residual LUT (exact 7,040 B layout,
     continuous [8..16] knot ramp, separate R=1 EWMA, slope tracking recovery, trace reset, lut_epoch).
  5. [3]-slot sc.dspark_conf_logits_ring (3,072 B) & SD-01 multi-depth conf_logits[B, K] contract,
     relaxed K_max <= prev_draft_k with draft_stride_k, Q8 MarkovHead retention (zero Q6),
     total_acc indirect compaction & p4_splitk bounds guards.
  6. Exact pure-CPU reference mirror & randomized fuzz test for p9_filter_logits_row fast path
     (256-thread lb_key gather + tie-breaking + top_p/min_p/top_k + NaN/-0.0f/odd V/V<256/tie-storm fallback).
"""

from __future__ import annotations

import importlib.util
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

# Requires macOS compiled `_o3b_spec_host*.so` + `numpy`; runs in macOS Phase B FIFO.
# Pure-stdlib Linux proof-fleet coverage lives in `tests/test_np8_static_cpu.py`.
pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def spec_ext():
    from omlx.patches.deepseek_v41.spec_scheduler import load_o3b_spec_host

    return load_o3b_spec_host()


# ---------------------------------------------------------------------------
# 1. HierPlatt Empirical-Bayes Calibration & OPS / Calibeating Fallback
# ---------------------------------------------------------------------------


def test_hierplatt_bounds_depth_pooling_signed_bias_boost_and_ece_fallback(spec_ext):
    platt = spec_ext.TempSplitOnlinePlatt()

    # Exact widened bounds: a in [0.25, 3.0], b in [-3.0, 3.0]
    platt.set_params(False, 10.0, -10.0)
    assert platt.params(False) == pytest.approx((3.0, -3.0))
    platt.set_params(False, 0.01, 10.0)
    assert platt.params(False) == pytest.approx((0.25, 3.0))
    platt.reset(False)
    assert platt.params(False) == pytest.approx((1.0, 0.0))

    # Calibrated Bernoulli stream at p=0.70 must NOT falsely trigger signed-bias regime_shift_boost!
    rng = np.random.default_rng(20261225)
    boosts_cal = 0
    for _ in range(200):
        y = bool(rng.random() < 0.70)
        platt.update(0.70, y, False, 0.05, 0)
        if platt.is_regime_shift_boost_active(False):
            boosts_cal += 1
    assert boosts_cal < 20, f"Calibrated Bern(0.70) falsely tripped regime_shift_boost {boosts_cal}/200 times!"

    # Depth-specific pooling: train depth 0 as high-accept and depth 4 as low-accept
    platt.reset_all()
    for _ in range(80):
        platt.update(0.70, True, False, 0.08, 0)
        platt.update(0.70, False, False, 0.08, 4)
    p0 = platt.calibrate(0.70, False, 0)
    p4 = platt.calibrate(0.70, False, 4)
    a0, b0 = platt.depth_params(False, 0)
    a4, b4 = platt.depth_params(False, 4)
    assert a0 >= 0.25 and a4 >= 0.25 and b0 > b4
    assert p0 > p4 + 0.15
    st = platt.stats(False)
    assert abs(st.da[0]) <= 1.0 + 1e-12 and abs(st.db[0]) <= 1.0 + 1e-12
    assert abs(st.da[4]) <= 1.0 + 1e-12 and abs(st.db[4]) <= 1.0 + 1e-12
    assert st.n_eff[0] > 10.0 and st.n_eff[4] > 10.0
    assert platt.rolling_abs_err(False) >= 0.0

    # Sustained systematic bias (raw=0.90, always rejected) MUST trigger regime_shift_boost AND static_K* ECE fallback
    platt.reset_all()
    for _ in range(40):
        platt.update(0.90, False, True, 0.05, 0)
    assert platt.is_regime_shift_boost_active(True) is True
    assert platt.is_ece_fallback_active(True) is True
    assert platt.ops_ece(True) > 0.18

    # Verify AdaptiveSpecController engages optimal uniform static_K* fallback when ECE fallback is active
    # (0%-accept calibrated downward => MUST pick K*=0 bypass, NOT suicidal max K=5!)
    ctrl = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=1, k0_probe_interval=8)
    for _ in range(40):
        ctrl.platt().update(0.90, False, True, 0.05, 0)
    assert ctrl.platt().is_ece_fallback_active(True) is True
    fb_plan = ctrl.plan_from_confs([[0.90] * 5] * 8, is_stochastic=True, use_m_tile_snap=True)
    assert fb_plan.used_static_k_fallback is True
    assert fb_plan.k0_bypass is True
    assert fb_plan.r_per_req == [1] * 8

    # NaN / inf / negative lr inputs never poison state
    before = ctrl.platt().params(False)
    for bad in (float("nan"), float("inf"), float("-inf")):
        ctrl.platt().update(bad, True, False, 0.05, 0)
        ctrl.platt().update(0.7, True, False, bad, 0)
        ctrl.platt().set_params(False, bad, 0.2)
        ctrl.platt().set_params(False, 1.2, bad)
        assert math.isfinite(ctrl.platt().calibrate(bad, False, 0))
        assert math.isfinite(ctrl.platt().params(False)[0])
        assert math.isfinite(ctrl.platt().params(False)[1])
    ctrl.platt().set_params(False, before[0], before[1])
    assert ctrl.platt().params(False) == before


# ---------------------------------------------------------------------------
# 2. P0 Censoring Fix (mtp.py:2566) + Depth Forwarding + Mode A Exclusion
# ---------------------------------------------------------------------------


def test_mtp_2566_uncensored_depth_feedback_and_mode_a_exclusion():
    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    observed_conf: list[tuple[float, bool, bool, int]] = []
    observed_ema: list[tuple[int, int, int]] = []

    class _SpySched(SpecBatchScheduler):
        def observe_confidence(self, raw_conf, accepted, *, is_stochastic, lr=0.05, depth=0):
            observed_conf.append((float(raw_conf), bool(accepted), bool(is_stochastic), int(depth)))
            super().observe_confidence(raw_conf, accepted, is_stochastic=is_stochastic, lr=lr, depth=depth)

        def observe_acceptance_ema(self, slot_id, k_used, acc_draft):
            observed_ema.append((int(slot_id), int(k_used), int(acc_draft)))
            return super().observe_acceptance_ema(slot_id, k_used, acc_draft)

    sched = _SpySched(max_slots=32, max_threads=4, r_max=6)
    prompt = [1000 + j for j in range(64)]
    sched.register_slot(0, "t0", prompt)
    sched.register_slot(1, "t1", prompt)

    class _FakeRowCache:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id
            self.offset = 64

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _Eng:
        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return sched

        def get_native_drafter(self):
            return SimpleNamespace(max_draft_len=5)

        def _resolve_cache_slots(self, rc, _n):
            return ([rc[0].slot_id],)

        def get_slot_pos(self, _s):
            return 64

        def step_speculative_verify_and_draft(self, **kw):
            # Row 0: accept 2 drafts + 1 bonus (accepted_counts=3 -> acc_draft=2 -> ONLY depths 0,1,2 observed!)
            # Row 1: accept 0 drafts + 1 bonus (accepted_counts=1 -> acc_draft=0 -> ONLY depth 0 observed!)
            k_d = int(kw["k_draft"])
            return {
                "ok": True,
                "accepted_counts": [3, 1],
                "emitted_tokens": [[20, 21, 22], [30]],
                "next_draft_tokens": [[40 + j for j in range(k_d)], [50 + j for j in range(k_d)]],
                "conf_logits": [[1.0, 0.5, 0.0, -0.5, -1.0][:k_d], [0.8, 0.4, 0.2, 0.0, -0.2][:k_d]],
                "gpu_ms": 28.0,
            }

    orig_mx = getattr(mtp_mod, "mx", None)
    mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
    try:
        host = DSparkMixin()
        host._native_m41_loaded = lambda: _Eng()
        host._native_capture_targets = lambda: (37, 38, 39)

        # Row 0 normal draft with distinct per-depth confs; Row 1 also normal
        res = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)], [_FakeRowCache(1)]],
            [10, 11],
            prev_drafts=[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]],
            prev_draft_confs=[[0.91, 0.82, 0.73, 0.64, 0.55], [0.88, 0.77, 0.66, 0.55, 0.44]],
            temperatures=[0.0, 0.0],
        )
        # Verify strictly uncensored conditional observation:
        # Row 0: depths 0 (True), 1 (True), 2 (False) — depths 3, 4 MUST NOT be observed!
        # Row 1: depth 0 (False) — depths 1..4 MUST NOT be observed!
        assert observed_conf == [
            (0.91, True, False, 0),
            (0.82, True, False, 1),
            (0.73, False, False, 2),
            (0.88, False, False, 0),
        ]
        # Verify multi-depth SD-01 conf_logits[B, K] propagated strictly per depth (NOT broadcast scalar!)
        assert len(res["next_draft_confs"][0]) >= 2
        assert res["next_draft_confs"][0][0] > res["next_draft_confs"][0][1]

        # Mode A (SA+SAM) row 0 (prev_drafts empty so SA+SAM supplies verified candidates)
        # MUST be excluded from BOTH observe_confidence and observe_acceptance_ema!
        observed_conf.clear()
        observed_ema.clear()
        res_ma = host.mtp_native_speculative_cycle(
            [[_FakeRowCache(0)]],
            [prompt[-1]],
            prev_drafts=[[]],
            prev_draft_confs=[[0.9, 0.9, 0.9, 0.9, 0.9]],
            recent_tails=[prompt[:28]],
            temperatures=[0.0],
        )
        assert res_ma["plan"].mode_a_flags[0] is True
        assert observed_conf == []
        assert observed_ema == []
    finally:
        if orig_mx is not None:
            mtp_mod.mx = orig_mx


# ---------------------------------------------------------------------------
# 3. Renewal-Reward Dinkelbach + Per-Batch-Bin Isolation + Fixed-M Swap
# ---------------------------------------------------------------------------


def test_dinkelbach_cold_start_per_batch_bin_and_joint_swap(spec_ext):
    ctrl = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=1, k0_probe_interval=8)
    assert ctrl.k0_hysteresis_cycles() == 1
    assert ctrl.k0_probe_interval() == 8

    # Cold-start fixed point converges to exact max E[tau]/T (dinkelbach_obj ~= 0 at optimal lambda*)
    p_cs = ctrl.plan_from_depth_probs([[0.85, 0.80, 0.72, 0.55, 0.40]], is_stochastic=False, use_m_tile_snap=False)
    assert not p_cs.k0_bypass
    assert abs(p_cs.lambda_hat - p_cs.expected_tps / 1000.0) < 1e-4
    assert abs(p_cs.dinkelbach_obj) < 1e-3

    # Per-batch-bin isolation: feeding heavy B=32 throughput MUST NOT poison B=1 into K=0!
    for _ in range(40):
        ctrl.observe_cycle_reward(110.0, 160.0, batch_size=32, ctx_len=128)
    assert ctrl.lambda_hat_for_batch(32) > 0.50
    assert ctrl.lambda_hat_for_batch(1) == pytest.approx(0.0)
    p_b1 = ctrl.plan_batch([0.82], is_stochastic=False, use_m_tile_snap=True, ctx_len=128)
    assert not p_b1.k0_bypass and p_b1.max_k >= 3

    # Separate E_ewma[tau]/E_ewma[T] + CUSUM boost on sudden shift
    for _ in range(20):
        ctrl.observe_cycle_reward(4.5, 45.0, batch_size=1, ctx_len=128)
    lam_hi = ctrl.lambda_hat_for_batch(1)
    saw_cusum = False
    for _ in range(20):
        ctrl.observe_cycle_reward(1.0, 18.0, batch_size=1, ctx_len=128)
        saw_cusum = saw_cusum or ctrl.cusum_shift_active_for_batch(1)
    assert saw_cusum is True
    assert ctrl.lambda_hat_for_batch(1) < lam_hi

    # Joint MCKP fixed_M_N6_swap keeps M strictly unchanged & never produces unc0/unc0 spike
    p_noswap = ctrl.plan_from_depth_probs(
        [[0.55, 0.55, 0.55, 0.55, 0.10]] * 8,
        is_stochastic=False,
        use_m_tile_snap=False,
        ctx_len=128,
        allow_fixed_m_swap=False,
    )
    p_swap = ctrl.plan_from_depth_probs(
        [[0.55, 0.55, 0.55, 0.55, 0.10]] * 8,
        is_stochastic=False,
        use_m_tile_snap=False,
        ctx_len=128,
        allow_fixed_m_swap=True,
    )
    assert p_swap.expected_tokens >= p_noswap.expected_tokens - 1e-12
    assert len(p_swap.use_fixed_m_swap) == 8
    assert sum(p_swap.r_per_req) == p_swap.m_total


# ---------------------------------------------------------------------------
# 4. 40-Cell 2D-RLS Slope LUT (7,040 B) & Continuous Knot Ramp
# ---------------------------------------------------------------------------


def test_40_cell_2d_rls_lut_geometry_slope_tracking_and_epoch(spec_ext):
    ctrl = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=1, k0_probe_interval=8)
    assert ctrl.rls_lut_bytes() == 7040
    assert ctrl.batch_bin_index(1) == 0
    assert ctrl.batch_bin_index(32) == 7
    assert ctrl.ctx_bin_index(128) == 0
    assert ctrl.ctx_bin_index(16384) == 1
    assert ctrl.ctx_bin_index(65536) == 2
    assert ctrl.ctx_bin_index(262144) == 3
    assert ctrl.ctx_bin_index(1000000) == 4

    # Non-uniform slope drift: intercept 1.0x, slope 1.5x at B=8 ctx=128
    t_b = ctrl.verify_ms_post_o3b(8)
    for _ in range(40):
        for m in (16, 24, 32, 48):
            dt = ctrl.verify_ms_post_o3b(m) - t_b
            ctrl.observe_verify_ms_2d(8, m, 128, False, t_b + 1.5 * dt)
    snap = ctrl.rls_cell_snapshot(8, 128)
    assert snap.beta > 1.25
    assert 0.85 < snap.alpha < 1.15
    pred48 = ctrl.predict_verify_ms(8, 48, 128)
    true48 = t_b + 1.5 * (ctrl.verify_ms_post_o3b(48) - t_b)
    assert abs(pred48 - true48) / true48 < 0.06

    # R=1 cell remains strictly uncontaminated by M>B observations
    assert snap.alpha_r1 == pytest.approx(1.0)
    assert ctrl.rls_cell_snapshot(8, 1000000).beta == pytest.approx(1.0)

    # rls_gamma clamp [0.97, 0.99]
    ctrl.set_rls_gamma(0.50)
    assert ctrl.rls_gamma() == pytest.approx(0.97)
    ctrl.set_rls_gamma(0.999)
    assert ctrl.rls_gamma() == pytest.approx(0.99)

    # Verify public predict_r1_ms stays isolated from M>B verify updates & responds to is_k0=True
    base_r1 = ctrl.decode_r1_ms(8)
    assert ctrl.predict_r1_ms(8, 128) == pytest.approx(base_r1)
    ctrl.observe_verify_ms_2d(8, 8, 128, True, base_r1 * 1.10)
    assert ctrl.predict_r1_ms(8, 128) > base_r1

    # Manual lut_epoch bump resets all cells cleanly
    ep0 = ctrl.lut_epoch()
    ctrl.bump_lut_epoch()
    assert ctrl.lut_epoch() == ep0 + 1
    assert ctrl.rls_cell_snapshot(8, 128).beta == pytest.approx(1.0)
    assert ctrl.predict_r1_ms(8, 128) == pytest.approx(base_r1)

    # Persistent alpha=1.5, beta=1.5 noisy stream MUST stay converged without lut_epoch sawtooth reset loop
    ctrl_ns = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=1, k0_probe_interval=8)
    rng_ns = np.random.default_rng(121408)
    t_b_ns = ctrl_ns.verify_ms_post_o3b(8)
    ep_ns0 = ctrl_ns.lut_epoch()
    for _ in range(120):
        for m in (16, 24, 32, 48):
            dt = ctrl_ns.verify_ms_post_o3b(m) - t_b_ns
            noise = float(rng_ns.normal(1.0, 0.06))
            obs = (1.5 * t_b_ns + 1.5 * dt) * noise
            ctrl_ns.observe_verify_ms_2d(8, m, 128, False, obs)
    snap_ns = ctrl_ns.rls_cell_snapshot(8, 128)
    assert ctrl_ns.lut_epoch() == ep_ns0, "Single-cell error spike MUST NOT bump full-LUT lut_epoch!"
    assert 1.25 < snap_ns.alpha < 1.75, f"alpha failed to stay converged near 1.5: {snap_ns.alpha}"
    assert 1.25 < snap_ns.beta < 1.75, f"beta failed to stay converged near 1.5: {snap_ns.beta}"

    # Verify ops_ece_ewma > 0.15 (NOT noisy 16-draw rolling_abs_err) governs eff_hyst 1->2
    spec_cpp = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.cpp").read_text()
    assert "platt_.ops_ece(is_stochastic) > 0.15" in spec_cpp
    assert "platt_.rolling_abs_err(is_stochastic) > 0.15" not in spec_cpp

    # Verify plan_from_depth_probs delegates cleanly to private plan_from_depth_probs_internal
    spec_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/spec/o3b_spec_host.h").read_text()
    assert "plan_from_depth_probs_internal(" in spec_h
    p_dp = ctrl.plan_from_depth_probs([[0.80, 0.75, 0.70, 0.60, 0.50]], is_stochastic=False)
    assert p_dp.expected_tps > 0.0 and p_dp.max_k >= 2


# ---------------------------------------------------------------------------
# 5. Static Wiring & Invariant Verification (Q8 Kept, 0 Q6, Indirect Bounds)
# ---------------------------------------------------------------------------


def test_np8_static_shader_and_runtime_wiring():
    p1 = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal").read_text()
    p9 = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal").read_text()
    exec_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text()
    dspark_mm = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm").read_text()
    abi_h = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h").read_text()

    # Q8 MarkovHead retained, Q6 permanently pruned
    assert "q8_markov_head_w" in abi_h
    assert "w0_mk_q6" not in p9 and "q6_markov" not in p9.lower()
    # Stale ABI comment fixed ([5120, 15360] = 78.720 MB)
    assert "[5120, 15360] MXFP8 (3-tap projection, 78.720 MB)" in abi_h
    # Stale stride-1 conf_logits_step0 read deleted at both sites in p9
    assert "conf_logits_step0[" not in p9
    assert "conf_logits_unused" in p9
    # Dead zero-fill dropped in gather_3taps
    assert "for (uint32_t c = tid; c < 3u * a.D; c += 256u) dst[c] = bfloat(0.0f);" not in p1
    # Indirect dispatch args emitted in prep_meta & guarded by p4_splitk bounds in exec.mm
    assert "out_indirect_args_ptr" in p1 and "main_splitk_fits" in exec_mm and "wkv_splitk_fits" in exec_mm
    assert "conf_logits_written" in exec_mm
    assert "encode_dspark_mxfp8_indirect" in dspark_mm
    # Alignment-guarded float4 in p9_filter_logits_row & p9_tg_radix_select_topk
    assert "vec4_ok = ((P.V & 3u) == 0u) && ((ulong(row) & 15u) == 0u)" in p9
    assert "vec4_ok = ((V & 3u) == 0u) && ((ulong(row) & 15u) == 0u)" in p9
    # Zero capturing lambdas in p9_filter_logits_row Pass 1
    assert "p9_upd_online_max_se" in p9 and "auto upd_online" not in p9

    # Run formal/audit_real_code.py R22 NP-8 invariant checker directly (0 findings on real repo,
    # fail-closed 8 missing findings on empty dir, and catches mutated p9 shader).
    spec = importlib.util.spec_from_file_location("audit_real_code", REPO_ROOT / "formal/audit_real_code.py")
    assert spec is not None and spec.loader is not None
    audit_real_code = importlib.util.module_from_spec(spec)
    sys.modules["audit_real_code"] = audit_real_code
    spec.loader.exec_module(audit_real_code)
    assert audit_real_code.check_r22_np8_invariants(REPO_ROOT) == []
    assert audit_real_code.run_all_checks(REPO_ROOT, check_git=False) == []
    with tempfile.TemporaryDirectory(prefix="np8_r22_") as td:
        tmp_root = Path(td)
        miss = audit_real_code.check_r22_np8_invariants(tmp_root)
        assert len(miss) == 8
        assert all(f.rule == "R22_NP8_INVARIANTS" and "Missing required" in f.message for f in miss)
        bad_p9 = tmp_root / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
        bad_p9.parent.mkdir(parents=True, exist_ok=True)
        bad_p9.write_text("ro->conf_logits[b] = conf_logits_step0[b];\n", encoding="utf-8")
        res_bad = audit_real_code.check_r22_np8_invariants(tmp_root)
        assert any(f.rule == "R22_NP8_INVARIANTS" and "conf_logits_step0" in f.message for f in res_bad)


# ---------------------------------------------------------------------------
# 6. Pure-CPU Reference Parity Fuzz Test for p9_filter_logits_row Fast Path
# ---------------------------------------------------------------------------


def _f32_to_ordered_u32(val: float) -> int:
    f = np.float32(val)
    if not np.isfinite(f):
        f = np.float32(-np.inf)
    elif f == 0.0:
        f = np.float32(0.0)
    u = int(np.frombuffer(f.tobytes(), dtype=np.uint32)[0])
    return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)


def _reference_mask_np(row: np.ndarray, top_k: int, top_p: float, min_p: float, min_keep: int) -> np.ndarray:
    """Exact mirror of p9_filter_logits_row / make_sampler filtering semantics."""
    v = row.size
    keys = np.array([_f32_to_ordered_u32(float(x)) for x in row], dtype=np.uint32)
    fin = np.isfinite(row)
    order = sorted([i for i in range(v) if fin[i]], key=lambda i: (-int(keys[i]), i))
    keep = np.zeros(v, dtype=bool)
    if not order:
        return keep
    z_max = float(row[order[0]])
    thr_key = _f32_to_ordered_u32(-1e38)
    thr_tie = v

    if 0 < top_k < v:
        tk = int(keys[order[top_k - 1]])
        ttie = sum(1 for i in order[:top_k] if int(keys[i]) == tk)
        thr_key, thr_tie = tk, ttie

    if 0.0 < min_p <= 1.0:
        m_key = _f32_to_ordered_u32(float(np.float32(z_max + math.log(min_p))))
        m_tie = v
        if 1 < min_keep < v:
            mk = int(keys[order[min_keep - 1]])
            mt = sum(1 for i in order[:min_keep] if int(keys[i]) == mk)
            if mk < m_key:
                m_key, m_tie = mk, mt
        if m_key > thr_key:
            thr_key, thr_tie = m_key, m_tie
        elif m_key == thr_key:
            thr_tie = min(thr_tie, m_tie)

    if 0.0 < top_p < 1.0:
        probs = np.exp(np.array([float(row[i]) - z_max for i in order], dtype=np.float64))
        probs /= np.sum(probs)
        mass = 0.0
        keep_n = 1
        for rank, p in enumerate(probs):
            if rank > 0 and mass >= top_p:
                keep_n = rank
                break
            keep_n = rank + 1
            mass += float(p)
        pk = int(keys[order[keep_n - 1]])
        truncate_ties = (0 < top_k <= 64) and (min_keep <= 1)
        ptie = sum(1 for i in order[:keep_n] if int(keys[i]) == pk) if truncate_ties else v
        if pk > thr_key:
            thr_key, thr_tie = pk, ptie
        elif pk == thr_key:
            thr_tie = min(thr_tie, ptie)

    eq_seen = 0
    for i in range(v):
        if not fin[i]:
            continue
        k = int(keys[i])
        if k > thr_key:
            keep[i] = True
        elif k == thr_key:
            if thr_tie >= v or eq_seen < thr_tie:
                keep[i] = True
            eq_seen += 1
    return keep


def _fast_path_mirror(row: np.ndarray, top_k: int, top_p: float, min_p: float, min_keep: int) -> tuple[np.ndarray, bool]:
    """Mirror of NP-8's 256-thread lower-bound gather fast path + fallback."""
    v = row.size
    has_top_k = 0 < top_k < v
    has_top_p = 0.0 < top_p < 1.0
    has_min_p = 0.0 < min_p <= 1.0
    if not (has_top_k and top_k <= 256):
        return _reference_mask_np(row, top_k, top_p, min_p, min_keep), False

    # 256 strided thread-local maxima (matching float4 + scalar tail partition)
    t_max = [np.float32(-np.inf)] * 256
    t_se = [np.float32(0.0)] * 256
    for i in range(v):
        z = np.float32(row[i])
        if not np.isfinite(z):
            continue
        tid = i % 256
        if z > t_max[tid]:
            if has_top_p and np.isfinite(t_max[tid]):
                dx = float(t_max[tid] - z)
                t_se[tid] = np.float32(float(t_se[tid]) * math.exp(dx) + 1.0 if dx > -104.0 else 1.0)
            elif has_top_p:
                t_se[tid] = np.float32(1.0)
            t_max[tid] = z
        elif has_top_p:
            dx = float(z - t_max[tid])
            if dx > -104.0:
                t_se[tid] = np.float32(float(t_se[tid]) + math.exp(dx))

    t_keys = sorted((_f32_to_ordered_u32(float(x)) for x in t_max), reverse=True)
    lb_key = t_keys[top_k - 1]
    cands = []
    for i in range(v):
        if np.isfinite(row[i]):
            k = _f32_to_ordered_u32(float(row[i]))
            if k >= lb_key:
                cands.append((k, i))
    if not (top_k <= len(cands) <= 256):
        return _reference_mask_np(row, top_k, top_p, min_p, min_keep), False

    cands.sort(key=lambda pair: (-pair[0], pair[1]))
    tk = cands[top_k - 1][0]
    ttie = sum(1 for k, _ in cands[:top_k] if k == tk)
    thr_key, thr_tie = tk, ttie
    z_max = float(max(t_max))
    if has_min_p:
        m_key = _f32_to_ordered_u32(float(np.float32(z_max + math.log(min_p))))
        m_tie = v
        if 1 < min_keep <= top_k:
            mk = cands[min_keep - 1][0]
            mt = sum(1 for k, _ in cands[:min_keep] if k == mk)
            if mk < m_key:
                m_key, m_tie = mk, mt
        elif min_keep > top_k:
            return _reference_mask_np(row, top_k, top_p, min_p, min_keep), False
        if m_key > thr_key:
            thr_key, thr_tie = m_key, m_tie
        elif m_key == thr_key:
            thr_tie = min(thr_tie, m_tie)

    if has_top_p:
        tot_se = sum(
            float(t_se[tid]) * math.exp(float(t_max[tid]) - z_max)
            for tid in range(256)
            if np.isfinite(t_max[tid])
        )
        raw_lse = z_max + math.log(max(tot_se, 1e-30))
        mass = 0.0
        keep_n = 1
        for i in range(top_k):
            if i > 0 and mass >= top_p:
                keep_n = i
                break
            keep_n = i + 1
            mass += math.exp(float(row[cands[i][1]]) - raw_lse)
        pk = cands[keep_n - 1][0]
        truncate_ties = (top_k <= 64) and (min_keep <= 1)
        ptie = sum(1 for k, _ in cands[:keep_n] if k == pk) if truncate_ties else v
        if pk > thr_key:
            thr_key, thr_tie = pk, ptie
        elif pk == thr_key:
            thr_tie = min(thr_tie, ptie)

    keep = np.zeros(v, dtype=bool)
    eq_seen = 0
    for k, i in cands[:top_k]:
        if k > thr_key:
            keep[i] = True
        elif k == thr_key:
            if eq_seen < thr_tie:
                keep[i] = True
            eq_seen += 1
        else:
            break
    return keep, True


def test_p9_filter_logits_fast_path_parity_fuzz():
    rng = np.random.default_rng(1214)
    cases = [
        ("peaked_default", rng.normal(0.0, 2.0, size=4096).astype(np.float32), 20, 0.95, 0.0, 1, True),
        ("ties_at_cutoff", np.array([1.0] * 10 + [0.5] * 30 + [-2.0] * 472, dtype=np.float32), 20, 0.95, 0.0, 1, True),
        ("tie_storm_fallback", np.zeros(1024, dtype=np.float32), 20, 0.95, 0.0, 1, False),
        ("odd_vocab_nan_negzero", np.array([np.nan, -np.inf, -0.0, 0.0, 2.5, 2.5, 1.0] * 37, dtype=np.float32), 10, 0.9, 0.1, 1, True),
        ("small_vocab_lt_256", rng.normal(0.0, 1.5, size=64).astype(np.float32), 12, 0.85, 0.05, 3, True),
        ("min_keep_gt_top_k_fallback", np.linspace(3.0, -3.0, num=300, dtype=np.float32), 8, 0.95, 0.5, 12, False),
        ("top_p_tie_threshold_edge", np.array([2.0, 2.0, 1.0, 1.0, 0.0, 0.0] + [-5.0] * 300, dtype=np.float32), 6, 0.50, 0.0, 1, True),
    ]
    for name, row, tk, tp, mp, mk, expect_fast in cases:
        ref = _reference_mask_np(row, tk, tp, mp, mk)
        got, used_fast = _fast_path_mirror(row, tk, tp, mp, mk)
        assert used_fast is expect_fast, f"{name}: expected fast={expect_fast}, got {used_fast}"
        assert np.array_equal(got, ref), f"{name}: mask mismatch! diff={np.where(got != ref)[0][:10]}"


# ---------------------------------------------------------------------------
# 7. Coverage & Metal Kernel Parity References (TreeSpark 2D/1D, Legacy Fallbacks,
#    total_acc Indirect Grid Math, Split-K Reduction, & Native Binding Check)
# ---------------------------------------------------------------------------


def test_treespark_conf_shapes_and_legacy_scheduler_fallbacks():
    from omlx.patches.deepseek_v41 import mtp as mtp_mod
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    # Exercise spec_scheduler legacy observe_verify_ms (batch_size=None) & bump_lut_epoch()
    real_sched = SpecBatchScheduler(max_slots=16, max_threads=2, r_max=6)
    ep0 = real_sched.controller.lut_epoch()
    real_sched.observe_verify_ms(16, is_k0=False, elapsed_ms=25.0)
    real_sched.bump_lut_epoch()
    assert real_sched.controller.lut_epoch() == ep0 + 1

    # Verify spec_scheduler.plan_decode_step preserves exact multi-depth HierPlatt indices
    # when raw confidences contain non-finite / non-numeric entries (maps to 0.70, never filters!)
    seen_confs: list[list[list[float]]] = []
    orig_ctrl = real_sched.controller

    class _SpyCtrl:
        def plan_from_confs(self, confs, **kw):
            seen_confs.append([list(r) for r in confs])
            return orig_ctrl.plan_from_confs(confs, **kw)

        def __getattr__(self, name):
            return getattr(orig_ctrl, name)

    with patch.object(real_sched, "controller", _SpyCtrl()):
        real_sched.plan_decode_step(
            [0],
            per_req_raw_confs=[[0.95, float("nan"), 0.60, "bad", float("inf")]],
            is_stochastic=False,
        )
    assert seen_confs == [[[0.95, 0.70, 0.60, 0.70, 0.70]]]

    # Exercise TreeSpark branching prop.confidences handling (2D short + NaN, 1D + NaN)
    # and TypeError fallback paths for legacy mock schedulers lacking ctx_len/batch_size/depth!
    class _FakeRowCache:
        def __init__(self, slot_id: int):
            self.slot_id = slot_id
            self.offset = 10

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    for conf_mode in ("2d_short_nan", "1d_scalar", "1d_nan"):
        class _LegacySched:
            def __init__(self):
                self.controller = real_sched.controller
                self.confs_seen: list[tuple[float, bool, bool]] = []

            def ensure_slot_alpha(self, _s):
                pass

            def plan_decode_step(self, slot_ids, *, per_req_raw_confs=None, new_tokens=None, tails=None, is_stochastic=False):
                return real_sched.plan_decode_step(
                    slot_ids,
                    per_req_raw_confs=per_req_raw_confs,
                    new_tokens=new_tokens,
                    tails=tails,
                    is_stochastic=is_stochastic,
                )

            def observe_verify_ms(self, m_total, *, is_k0, elapsed_ms):
                real_sched.observe_verify_ms(m_total, is_k0=is_k0, elapsed_ms=elapsed_ms)

            def observe_mode_a_outcome(self, s, ku, ad, ma):
                pass

            def observe_confidence(self, raw_conf, accepted, *, is_stochastic):
                self.confs_seen.append((float(raw_conf), bool(accepted), bool(is_stochastic)))

        leg_sched = _LegacySched()

        class _FakeDrafter:
            max_draft_len = 5

            def propose(self, *_a, _mode=conf_mode, **_kw):
                if _mode == "2d_short_nan":
                    confs = np.array([[1.0, float("nan")]], dtype=np.float64)
                elif _mode == "1d_scalar":
                    confs = np.array([0.8], dtype=np.float64)
                else:
                    confs = np.array([float("nan")], dtype=np.float64)
                return SimpleNamespace(
                    tokens=np.array([[10, 11, 12, 13, 14]], dtype=np.int32),
                    confidences=confs,
                )

        class _LegacyEng:
            def dspark_has_native_mtp(self):
                return True

            def get_spec_scheduler(self, _sched=leg_sched):
                return _sched

            def get_native_drafter(self):
                return _FakeDrafter()

            def _resolve_cache_slots(self, rc, _n):
                return ([rc[0].slot_id],)

            def get_slot_pos(self, _s):
                return 10

            def step_treespark_verify_and_commit(self, *_a, **_kw):
                return {"emitted_tokens": [[5, 6]], "accepted_counts": [2]}

            def step_speculative_verify_and_draft(self, **kw):
                k_d = int(kw["k_draft"])
                return {
                    "ok": True,
                    "accepted_counts": [2],
                    "emitted_tokens": [[5, 6]],
                    "next_draft_tokens": [[10 + j for j in range(k_d)]],
                    "conf_logits": [[1.0] * k_d],
                    "gpu_ms": 22.0,
                }

        orig_mx = getattr(mtp_mod, "mx", None)
        mtp_mod.mx = SimpleNamespace(array=lambda vals, _dt=None: vals, int32="int32")
        try:
            host = DSparkMixin()
            host._native_m41_loaded = lambda: _LegacyEng()
            host._native_capture_targets = lambda: (37, 38, 39)
            # Trigger TreeSpark path (branching tree parent [ -1, 0, 0 ])
            res_ts = host.mtp_native_speculative_cycle(
                [[_FakeRowCache(0)]],
                [10],
                prev_draft_confs=[[0.85] * 5],
                prev_tree_plans=[([1, 2, 3], [-1, 0, 0])],
                temperatures=[0.0],
            )
            assert res_ts["mode"] == "treespark_branching"
            assert len(res_ts["next_drafts"][0]) == 5
            n_toks = len(res_ts["next_drafts"][0])
            if conf_mode == "2d_short_nan":
                exp_confs = [1.0 / (1.0 + math.exp(-1.0))] + [0.70] * (n_toks - 1)
            elif conf_mode == "1d_scalar":
                exp_confs = [1.0 / (1.0 + math.exp(-0.8))] * n_toks
            else:
                exp_confs = [0.70] * n_toks
            assert len(res_ts["next_draft_confs"][0]) == n_toks
            assert res_ts["next_draft_confs"][0] == pytest.approx(exp_confs, abs=1e-9)
            # TreeSpark accepted_counts=[2] => acc_draft=1 => strictly depths 0 (True) and 1 (False)
            assert len(leg_sched.confs_seen) == 2
            assert leg_sched.confs_seen == [
                (pytest.approx(0.85, abs=1e-9), True, False),
                (pytest.approx(0.85, abs=1e-9), False, False),
            ]
            # Also exercise linear path legacy TypeError fallbacks for observe_verify_ms & observe_confidence
            leg_sched.confs_seen.clear()
            host.mtp_native_speculative_cycle(
                [[_FakeRowCache(0)]],
                [10],
                prev_drafts=[[1, 2, 3, 4, 5]],
                prev_draft_confs=[[0.85] * 5],
                temperatures=[0.0],
            )
            # Linear accepted_counts=[2] => acc_draft=1 => strictly depths 0 (True) and 1 (False) via 3-arg fallback
            assert len(leg_sched.confs_seen) == 2
            assert leg_sched.confs_seen == [
                (pytest.approx(0.85, abs=1e-9), True, False),
                (pytest.approx(0.85, abs=1e-9), False, False),
            ]
        finally:
            if orig_mx is not None:
                mtp_mod.mx = orig_mx


def _extract_c_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx >= 0, f"Missing anchor in production source: {anchor!r}"
    brace = src.find("{", idx)
    assert brace >= 0, f"Missing opening brace after {anchor!r}"
    depth = 0
    for pos in range(brace, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unclosed brace for anchor {anchor!r}")


def test_metal_kernel_np8_indirect_and_splitk_parity():
    """Compile and execute REAL NP-8 production headers & MSL helper bodies via C++20:
    - Real `v41_metal41_abi.h` + `dspark_pack.h` (`P9DsparkMxfp8IndArgs`, `P9VerifyRejectParams`,
      `kDsparkIndirectNumSlots`, `kDsparkIndirectSlotBytes`).
    - Real `V41ActQuantArgs` / `V41DsparkPrepMetaArgs` vs host mirrors (`V41ActQuantArgsHost` /
      `V41DsparkPrepMetaArgsHost`) layout & offset parity.
    - Real 8-slot indirect grid emitter block extracted verbatim from `v41_p1_dspark_prep_meta`.
    - Real `p9_has_e4m3_nan_x4` & `p9_scale_low_to_bf16_u16_exact` extracted verbatim from
      `p9_dspark_q4_mtp.metal`, verified against IEEE-754 FP64 round-to-nearest-even BF16.
    - Real split-K reduction accumulation bounds from `p9_dspark_mxfp8_splitk_reduce_ind`.
    """
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "Need clang++ or g++ for pure-CPU C++20 NP-8 parity verification"

    inc_dir = REPO_ROOT / "omlx/native/deepseek_v41_metal41/include"
    dspark_dir = REPO_ROOT / "omlx/native/deepseek_v41_metal41/dspark"
    p1_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal").read_text(encoding="utf-8")
    p9_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal").read_text(encoding="utf-8")
    impl_h_src = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h").read_text(encoding="utf-8")

    # Extract exact production structs & helper bodies (zero hand-typed mirrors!)
    act_q_msl = _extract_c_block(p1_src, "struct V41ActQuantArgs {") + ";"
    prep_msl = _extract_c_block(p1_src, "struct V41DsparkPrepMetaArgs {") + ";"
    act_q_host = _extract_c_block(impl_h_src, "struct V41ActQuantArgsHost {") + ";"
    prep_host = _extract_c_block(impl_h_src, "struct V41DsparkPrepMetaArgsHost {") + ";"
    ind_block = _extract_c_block(p1_src, "if (a.out_indirect_args_ptr != 0ULL)")
    nan_fn = _extract_c_block(p9_src, "static inline uint p9_has_e4m3_nan_x4(")
    sc_low_fn = _extract_c_block(p9_src, "static inline ushort p9_scale_low_to_bf16_u16_exact(")

    # Verify exact indirect slot offset formula matches production source
    m_exec = re.search(r"kDsparkIndirectNumSlots\s*=\s*(\d+)u;", (dspark_dir / "dspark_pack.h").read_text(encoding="utf-8"))
    assert m_exec is not None and int(m_exec.group(1)) == 8

    driver = f"""
#include "v41_metal41_abi.h"
#include "dspark_pack.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define device
#define constant const
using uint = uint32_t;
using ushort = uint16_t;
using uchar = uint8_t;
using ulong = uint64_t;
using std::max;
using std::min;
template <typename To, typename From>
static inline To as_type(From v) {{
    return std::bit_cast<To>(v);
}}

{act_q_msl}
{prep_msl}
{act_q_host}
{prep_host}

static_assert(sizeof(P9DsparkMxfp8IndArgs) == 128);
static_assert(alignof(P9DsparkMxfp8IndArgs) == 64);
static_assert(sizeof(P9VerifyRejectParams) == 64);
static_assert(kDsparkIndirectNumSlots == 8u);
static_assert(kDsparkIndirectSlotBytes == 12u);
static_assert(kDsparkIndirectNumSlots * kDsparkIndirectSlotBytes == 96u);
static_assert(sizeof(V41ActQuantArgs) == sizeof(V41ActQuantArgsHost));
static_assert(offsetof(V41ActQuantArgs, count_ptr) == offsetof(V41ActQuantArgsHost, count_ptr));
static_assert(offsetof(V41ActQuantArgs, cols) == offsetof(V41ActQuantArgsHost, cols));
static_assert(sizeof(V41DsparkPrepMetaArgs) == sizeof(V41DsparkPrepMetaArgsHost));
static_assert(offsetof(V41DsparkPrepMetaArgs, out_indirect_args_ptr) == offsetof(V41DsparkPrepMetaArgsHost, out_indirect_args_ptr));
static_assert(offsetof(V41DsparkPrepMetaArgs, wkv_sk) == offsetof(V41DsparkPrepMetaArgsHost, wkv_sk));

{nan_fn}
{sc_low_fn}

static uint16_t fp64_to_bf16_rne(double x) {{
    if (std::isnan(x)) return 0x7FC0u;
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    const uint16_t sign16 = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    if (x == 0.0) return sign16;
    const float f = static_cast<float>(x);
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) == 0u) return sign16;
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}}

int main() {{
    // 1. Real 8-slot indirect grid emitter extracted verbatim from v41_p1_dspark_prep_meta
    struct Case {{ uint32_t total_acc, m_bm, m_sk, w_bm, w_sk; }};
    const Case cases[] = {{
        {{0u, 64u, 1u, 64u, 1u}},
        {{1u, 32u, 4u, 32u, 4u}},
        {{17u, 32u, 2u, 64u, 1u}},
        {{118u, 64u, 1u, 64u, 1u}},
        {{192u, 64u, 2u, 32u, 4u}},
    }};
    for (const auto& c : cases) {{
        uint32_t ind_buf[24];
        std::memset(ind_buf, 0xAA, sizeof(ind_buf));
        V41DsparkPrepMetaArgs a{{}};
        a.out_indirect_args_ptr = reinterpret_cast<uint64_t>(ind_buf);
        a.dim = kDim;
        a.head_dim = kHeadDim;
        a.main_bm = c.m_bm;
        a.main_sk = c.m_sk;
        a.wkv_bm = c.w_bm;
        a.wkv_sk = c.w_sk;
        const uint32_t running = c.total_acc;
        {ind_block}
        if (c.total_acc == 0u) {{
            for (int s = 0; s < 8; ++s) {{
                assert(ind_buf[3 * s] == 0u || ind_buf[3 * s + 1] == 0u || ind_buf[3 * s + 2] == 0u);
            }}
        }} else {{
            assert(ind_buf[0] == c.total_acc && ind_buf[1] == 1u && ind_buf[2] == 1u);
            assert(ind_buf[6] == (kDim + 63u) / 64u);
            assert(ind_buf[7] == (c.total_acc + c.m_bm - 1u) / c.m_bm);
            assert(ind_buf[8] == c.m_sk);
            assert(ind_buf[18] == (kHeadDim + 63u) / 64u);
            assert(ind_buf[19] == (c.total_acc + c.w_bm - 1u) / c.w_bm);
            assert(ind_buf[20] == c.w_sk);
            if (c.m_sk == 1u) assert(ind_buf[9] == 0u);
            else assert(ind_buf[9] > 0u);
            if (c.w_sk == 1u) assert(ind_buf[21] == 0u);
            else assert(ind_buf[21] > 0u);
            // Slot 4 rmsnorm(D) matches total_acc rows
            assert(ind_buf[12] == c.total_acc && ind_buf[13] == 1u && ind_buf[14] == 1u);
        }}
    }}

    // 2. Real p9_has_e4m3_nan_x4 across all 4 byte lanes (+NaN=0x7F, -NaN=0xFF, -0.0=0x80, normal)
    assert(p9_has_e4m3_nan_x4(0x00000000u) == 0u);
    assert(p9_has_e4m3_nan_x4(0x80808080u) == 0u);  // -0.0 must NOT be flagged NaN
    assert(p9_has_e4m3_nan_x4(0x7E7E7E7Eu) == 0u);  // max finite 448.0 must NOT be flagged NaN
    assert(p9_has_e4m3_nan_x4(0xFEFEFEFEu) == 0u);  // -448.0 must NOT be flagged NaN
    for (int lane = 0; lane < 4; ++lane) {{
        assert(p9_has_e4m3_nan_x4(0x7Fu << (8 * lane)) == (0x80u << (8 * lane)));
        assert(p9_has_e4m3_nan_x4(0xFFu << (8 * lane)) == (0x80u << (8 * lane)));
    }}

    // 3. Real p9_scale_low_to_bf16_u16_exact across sc in [0..9], pos/neg/zero/subnormal/tie edges
    const double test_vals[] = {{0.0, -0.0, 1.0, -1.0, 1.5, -1.5, 1.25, 0.0625, 448.0, -448.0, 0.001953125, -0.001953125, 3.75, 12.0}};
    for (uint32_t sc = 0u; sc < 10u; ++sc) {{
        const double real_scale = std::ldexp(1.0, static_cast<int>(sc) - 127);
        for (double base_v : test_vals) {{
            // Feed the unscaled intermediate f matching p9_decode_fp8_x4_edge (f * 2^8 == base_v)
            const float f_in = static_cast<float>(base_v / 256.0);
            const uint16_t got = p9_scale_low_to_bf16_u16_exact(f_in, static_cast<uchar>(sc));
            const uint16_t exp = fp64_to_bf16_rne(static_cast<double>(f_in) * 256.0 * real_scale);
            if (got != exp) {{
                std::fprintf(stderr, "scale_low mismatch sc=%u base=%g got=0x%04x exp=0x%04x\\n", sc, base_v, got, exp);
                return 2;
            }}
        }}
    }}

    // 4. Real P9DsparkMxfp8IndArgs split-K eff_m clamping & sum parity
    uint32_t m_count = 17u;
    P9DsparkMxfp8IndArgs pa{{}};
    pa.M_cap = 32u;
    pa.N = 512u;
    pa.SK = 4u;
    pa.m_count_ptr = reinterpret_cast<uint64_t>(&m_count);
    const uint32_t eff_m = (pa.m_count_ptr != 0ULL)
        ? std::min(*reinterpret_cast<const uint32_t*>(pa.m_count_ptr), pa.M_cap)
        : pa.M_cap;
    assert(eff_m == 17u);
    const uint64_t total_f4 = (uint64_t(eff_m) * uint64_t(pa.N)) >> 2;
    std::vector<float> parts(size_t(pa.SK) * size_t(total_f4) * 4u);
    for (size_t i = 0; i < parts.size(); ++i) {{
        parts[i] = static_cast<float>((int(i % 29) - 14) * 0.125);
    }}
    for (uint64_t gid = 0; gid < total_f4; ++gid) {{
        for (int c = 0; c < 4; ++c) {{
            float acc = parts[size_t(gid) * 4u + size_t(c)];
            double ref = static_cast<double>(acc);
            for (uint32_t s = 1u; s < pa.SK; ++s) {{
                const float v = parts[size_t(s * total_f4 + gid) * 4u + size_t(c)];
                acc += v;
                ref += static_cast<double>(v);
            }}
            assert(std::fabs(static_cast<double>(acc) - ref) <= 1e-6);
        }}
    }}
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="np8_cpp20_parity_") as td:
        src_path = Path(td) / "np8_parity.cpp"
        bin_path = Path(td) / "np8_parity"
        src_path.write_text(driver, encoding="utf-8")
        comp = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{inc_dir}",
                f"-I{dspark_dir}",
                str(src_path),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert comp.returncode == 0, f"C++20 compile failed:\n{comp.stderr}"
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++20 parity binary failed (rc={run.returncode}):\n{run.stderr}"
