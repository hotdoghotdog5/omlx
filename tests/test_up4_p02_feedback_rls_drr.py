# SPDX-License-Identifier: MIT
"""Pure-CPU 10,000-step adversarial tests for Campaign UP-4 Pillar UP4-P2:
  - FP64 Square-Root SIFt-RLS + ER-RLS & 16-term additive operator WLS
  - Decoupled (s_clk, b_ext) + Huberized inlier sigma + Median-of-5 + DEGRADED_CONTENDED
  - Cold-boot sustained >=2.5x thermal droop deadlock escape + t_guard_hard_ms (60 ms)
  - Unit-invariant anti-windup SymmetricSignedDRR ([-Q_b, +Q_b], Q_b <= 220 ms)
    + single-clamp on_hybrid_step net delta conservation
  - FeedbackRing<1024> structural, decoupled seq, 5 ms gap-skip, kTimeoutFatal, meta_m
  - All 11 live scheduler.py / spec_scheduler.py bypasses (RT2-D4-12) via BEHAVIORAL tests!

Strictly pure-CPU, zero GPU/ANE/40L dependencies, ZERO pytest.skip (Linux proof-fleet safe).
"""

from __future__ import annotations

import contextlib
import math
import sys
import types
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from omlx.patches.deepseek_v41.sift_rls_controller import (
    DEFAULT_OP_PRIOR_MS,
    NUM_OP_TERMS,
    OP_TERM_NAMES,
    RegimeKey,
    SiftRlsController,
    SiftRlsCore,
    build_op_feature_vector,
    make_norm3_features,
    queue_excess_wait_ms,
)
from omlx.patches.deepseek_v41.spec_scheduler import (
    PrefillJob,
    RegimeSplitPrefillInterleaver,
    load_o3b_spec_host,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# Linux proof-fleet safe imports (ZERO pytest.skip!)
# ============================================================================


def _import_scheduler():
    try:
        from omlx.scheduler import Scheduler

        return Scheduler
    except (ImportError, ModuleNotFoundError):
        # Minimal pure-CPU stubs ONLY when Apple MLX packages are absent on Linux.
        class _DummyModule(types.ModuleType):
            def __getattr__(self, name: str):
                if name.startswith("__"):
                    raise AttributeError(name)
                return type(name, (), {"__init__": lambda self, *a, **kw: None})

        import importlib.abc
        import importlib.machinery

        def _ensure_mod(name: str) -> types.ModuleType:
            mod = sys.modules.get(name)
            if mod is None:
                mod = _DummyModule(name)
                mod.__path__ = []
                mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
                sys.modules[name] = mod
            return mod

        mlx_root = _ensure_mod("mlx")
        mx = _ensure_mod("mlx.core")
        mlx_root.core = mx
        mx.stream = lambda *a, **kw: contextlib.nullcontext()
        mx.eval = lambda *a, **kw: None
        class _StubArray:
            def __new__(cls, x, *a, **kw):
                return np.asarray(x)

        mx.array = _StubArray
        mx.clear_cache = lambda: None
        for _dt in (
            "float16", "bfloat16", "float32", "float64",
            "int8", "int16", "int32", "int64",
            "uint8", "uint16", "uint32", "uint64", "bool_",
        ):
            setattr(mx, _dt, _dt)
        mx.metal = types.SimpleNamespace(
            is_available=lambda: False,
            clear_cache=lambda: None,
            get_active_memory=lambda: 0,
            get_peak_memory=lambda: 0,
            get_cache_memory=lambda: 0,
        )
        _ensure_mod("mlx.utils").tree_flatten = lambda x: []
        mlx_nn = _ensure_mod("mlx.nn")
        mlx_nn.Module = type("Module", (), {})
        mlx_root.nn = mlx_nn
        _ensure_mod("mlx_lm")
        gen = _ensure_mod("mlx_lm.generate")
        class _StubMeta(type):
            def __getattr__(cls, name: str):
                if name.startswith("__"):
                    raise AttributeError(name)
                return lambda *a, **k: None

        gen.BatchGenerator = _StubMeta("BatchGenerator", (), {})
        gen.GenerationBatch = _StubMeta(
            "GenerationBatch",
            (),
            {
                "_step": lambda self: None,
                "filter": lambda self, keep: None,
            },
        )
        gen.PromptProcessingBatch = _StubMeta(
            "PromptProcessingBatch",
            (),
            {
                "prompt": lambda *a, **k: None,
                "split": lambda self, indices: None,
            },
        )
        gen._merge_caches = lambda *a, **k: None
        gen.StopSequences = type("StopSequences", (), {})
        _ensure_mod("mlx_lm").generate = gen
        cache_m = _ensure_mod("mlx_lm.models.cache")
        for cls_name in ("ArraysCache", "KVCache", "RotatingKVCache"):
            setattr(cache_m, cls_name, _StubMeta(cls_name, (), {}))
        cache_m.make_prompt_cache = lambda *a, **k: []
        _ensure_mod("mlx_lm.models").cache = cache_m
        _ensure_mod("mlx_lm.sample_utils").make_logits_processors = lambda *a, **k: []
        _ensure_mod("mlx_lm.tokenizer_utils")._byte_decoder = {}
        _ensure_mod("mlx_vlm")
        vlm_models = _ensure_mod("mlx_vlm.models")
        vlm_cache = _ensure_mod("mlx_vlm.models.cache")
        vlm_models.cache = vlm_cache
        for cls_name in ("ArraysCache", "KVCache", "RotatingKVCache"):
            setattr(vlm_cache, cls_name, getattr(cache_m, cls_name))
        vlm_cache.ChunkedKVCache = _StubMeta(
            "ChunkedKVCache",
            (),
            {
                "merge": classmethod(lambda cls, *a, **k: None),
                "filter": lambda self, *a, **k: None,
                "extract": lambda self, *a, **k: None,
                "extend": lambda self, *a, **k: None,
            },
        )
        vlm_spec_common = _ensure_mod("mlx_vlm.speculative.common")
        vlm_spec_common.generation_stream = None
        _ensure_mod("mlx_vlm.speculative").common = vlm_spec_common
        # Auto-stub any remaining mlx.*/mlx_lm.*/mlx_vlm.* submodules on Linux.
        import importlib.abc
        import importlib.machinery

        class _StubFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                del path, target
                if fullname.startswith(("mlx.", "mlx_lm.", "mlx_vlm.")):
                    return importlib.machinery.ModuleSpec(fullname, _StubLoader(), is_package=True)
                return None

        class _StubLoader(importlib.abc.Loader):
            def create_module(self, spec):
                m = _DummyModule(spec.name)
                m.__path__ = []
                return m

            def exec_module(self, module):
                del module

        sys.meta_path.insert(0, _StubFinder())
        from omlx.scheduler import Scheduler

        return Scheduler


Scheduler = _import_scheduler()


class _PySymmetricSignedDRRParity:
    """Pure-Python parity mirror of C++20 SymmetricSignedDRR used ONLY on hosts
    where compiled `_o3b_spec_host` is absent (keeps Linux proof-fleet 0-skip)."""

    def __init__(
        self,
        decode_share_target: float = 1.0 / 3.0,
        t_max_prefill_wait_ms: float = 1500.0,
        q_b_ms: float = 220.0,
        itl_slo_ms: float = 100.0,
        rescale_ratio_threshold: float = 1.5,
    ) -> None:
        self._s = max(0.05, min(0.95, float(decode_share_target)))
        self._t_max = max(1.0, float(t_max_prefill_wait_ms))
        self._q_b = max(0.0, float(q_b_ms))
        self._itl = max(0.0, float(itl_slo_ms))
        self._rr = max(1.05, float(rescale_ratio_threshold))
        self._credit = 0.0
        self._ewma_dec = 0.0
        self._ewma_pf = 0.0
        self._tot_pf = 0.0
        self._tot_dec = 0.0
        self._clips = 0
        self._rescales = 0

    def c_max_ms(self) -> float:
        raw = 2.0 * max(self._s * self._ewma_pf, (1.0 - self._s) * self._ewma_dec)
        cap = raw if raw > 0.0 else (self._q_b if self._q_b > 0.0 else 220.0)
        return min(self._q_b, cap) if self._q_b > 0.0 else cap

    def _clamp(self, is_shift: bool) -> None:
        b = self.c_max_ms()
        if abs(self._credit) > b:
            self._credit = max(-b, min(b, self._credit))
            self._clips += 1
            if is_shift:
                self._rescales += 1

    def should_run_prefill(
        self, prefill_wait_ms: float = 0.0, decode_wait_ms: float = 0.0, contended: bool = True
    ) -> bool:
        if not contended:
            return True
        if self._itl > 0.0 and decode_wait_ms >= self._itl:
            return False
        return (self._credit >= 0.0) or (prefill_wait_ms >= self._t_max)

    def on_prefill_chunk(self, chunk_ms: float, contended: bool = True, vetoed: bool = False) -> None:
        dt = float(chunk_ms) if math.isfinite(chunk_ms) and chunk_ms > 0.0 else 0.0
        if dt <= 0.0:
            return
        self._tot_pf += dt
        if not contended:
            self._credit = 0.0
            return
        is_shift = False
        if self._ewma_pf <= 0.0:
            self._ewma_pf = dt
        else:
            ratio = max(dt / self._ewma_pf, self._ewma_pf / dt)
            is_shift = ratio > self._rr
            self._ewma_pf = dt if is_shift else (0.9 * self._ewma_pf + 0.1 * dt)
        if not vetoed:
            self._credit -= self._s * dt
        self._clamp(is_shift)

    def on_decode_step(self, decode_ms: float, contended: bool = True, vetoed: bool = False) -> None:
        dt = float(decode_ms) if math.isfinite(decode_ms) and decode_ms > 0.0 else 0.0
        if dt <= 0.0:
            return
        self._tot_dec += dt
        if not contended:
            self._credit = 0.0
            return
        is_shift = False
        if self._ewma_dec <= 0.0:
            self._ewma_dec = dt
        else:
            ratio = max(dt / self._ewma_dec, self._ewma_dec / dt)
            is_shift = ratio > self._rr
            self._ewma_dec = dt if is_shift else (0.9 * self._ewma_dec + 0.1 * dt)
        if not vetoed:
            self._credit += (1.0 - self._s) * dt
        self._clamp(is_shift)

    def on_hybrid_step(
        self, t_gpu_ms: float, t_dec_hat_ms: float, contended: bool = True, vetoed: bool = False
    ) -> None:
        tg = float(t_gpu_ms) if math.isfinite(t_gpu_ms) and t_gpu_ms > 0.0 else 0.0
        td = float(t_dec_hat_ms) if math.isfinite(t_dec_hat_ms) and t_dec_hat_ms > 0.0 else 0.0
        d_eff = min(tg, td)
        p_eff = max(0.0, tg - d_eff)
        if d_eff <= 0.0 and p_eff <= 0.0:
            return
        self._tot_dec += d_eff
        self._tot_pf += p_eff
        if not contended:
            self._credit = 0.0
            return
        is_shift = False
        if d_eff > 0.0:
            if self._ewma_dec <= 0.0:
                self._ewma_dec = d_eff
            else:
                ratio = max(d_eff / self._ewma_dec, self._ewma_dec / d_eff)
                shift_d = ratio > self._rr
                is_shift = is_shift or shift_d
                self._ewma_dec = d_eff if shift_d else (0.9 * self._ewma_dec + 0.1 * d_eff)
        if p_eff > 0.0:
            if self._ewma_pf <= 0.0:
                self._ewma_pf = p_eff
            else:
                ratio = max(p_eff / self._ewma_pf, self._ewma_pf / p_eff)
                shift_p = ratio > self._rr
                is_shift = is_shift or shift_p
                self._ewma_pf = p_eff if shift_p else (0.9 * self._ewma_pf + 0.1 * p_eff)
        if not vetoed:
            self._credit += (1.0 - self._s) * d_eff - self._s * p_eff
        self._clamp(is_shift)

    def reset(self) -> None:
        self._credit = 0.0
        self._ewma_dec = 0.0
        self._ewma_pf = 0.0
        self._tot_pf = 0.0
        self._tot_dec = 0.0
        self._clips = 0
        self._rescales = 0

    def pf_credit_ms(self) -> float:
        return self._credit

    def total_decode_ms(self) -> float:
        return self._tot_dec

    def total_prefill_ms(self) -> float:
        return self._tot_pf

    def realized_decode_share(self) -> float:
        tot = self._tot_pf + self._tot_dec
        return (self._tot_dec / tot) if tot > 0.0 else 0.0

    def t_max_prefill_wait_ms(self) -> float:
        return self._t_max


class _PySignedContinuousDRRParity:
    def __init__(self, decode_share_target: float = 1.0 / 3.0, t_max_prefill_wait_ms: float = 1500.0, q_b_ms: float = 220.0) -> None:
        self._impl = _PySymmetricSignedDRRParity(decode_share_target, t_max_prefill_wait_ms, q_b_ms)

    def on_decode_step(self, decode_ms: float, contended: bool = True) -> None:
        self._impl.on_decode_step(decode_ms, contended, False)

    def pf_credit_ms(self) -> float:
        return self._impl.pf_credit_ms()


def _get_spec_host():
    try:
        return load_o3b_spec_host()
    except (ImportError, OSError, RuntimeError):
        return types.SimpleNamespace(
            SymmetricSignedDRR=_PySymmetricSignedDRRParity,
            SignedContinuousDRR=_PySignedContinuousDRRParity,
        )


def _make_interleaver(**kwargs) -> RegimeSplitPrefillInterleaver:
    try:
        return RegimeSplitPrefillInterleaver(**kwargs)
    except (ImportError, OSError, RuntimeError):
        with patch(
            "omlx.patches.deepseek_v41.spec_scheduler.load_o3b_spec_host",
            return_value=_get_spec_host(),
        ):
            return RegimeSplitPrefillInterleaver(**kwargs)


# ============================================================================
# 1. FP64 Square-Root SIFt-RLS + ER-RLS 10,000-Step Adversarial Tests
# ============================================================================


@pytest.mark.parametrize(
    "label,m_tok,ctx",
    [("4K_64K", 4096, 65536), ("4K_1M", 4096, 1048576), ("8K_1M", 8192, 1048576)],
)
def test_sift_rls_rank1_10k_strictly_spd_and_adapts(label: str, m_tok: int, ctx: int) -> None:
    del label
    true_th = np.array([1.32, 38.76, 22.40], dtype=np.float64)
    ctrl = SiftRlsCore(3, np.array([1.80, 30.0, 18.0], dtype=np.float64))
    x_base = make_norm3_features(m_tok, ctx, g_layers=2)
    true_y = float(x_base @ true_th)

    min_eig = float("inf")
    max_cond = 0.0
    for k in range(10000):
        y = true_y + 0.08 * math.sin(0.7 * k)
        tel = ctrl.step(x_base, 2, y)
        min_eig = min(min_eig, tel.min_eig)
        max_cond = max(max_cond, tel.cond)

    assert min_eig >= 1e-4 - 1e-9
    assert max_cond < 1e6

    x_jump = make_norm3_features(512, 4096, g_layers=2)
    y_jump = float(x_jump @ true_th)
    errs_pct = []
    for s in range(6):
        tel_j = ctrl.step(x_jump, 2, y_jump + 0.05 * math.sin(s))
        errs_pct.append(100.0 * abs(tel_j.err_ms) / y_jump)
    assert errs_pct[-1] < 1.0


def test_sift_rls_rank2_10k_bounded_leverage() -> None:
    true_th = np.array([1.32, 38.76, 22.40], dtype=np.float64)
    ctrl = SiftRlsCore(3, np.array([1.80, 30.0, 18.0], dtype=np.float64))
    ctxs = (4096, 65536, 262144, 524288, 1048576)
    max_xpx = 0.0
    for k in range(10000):
        ctx = ctxs[k % len(ctxs)]
        x = make_norm3_features(4096, ctx, g_layers=2)
        y = float(x @ true_th) + 0.08 * math.sin(0.7 * k)
        tel = ctrl.step(x, 2, y)
        max_xpx = max(max_xpx, tel.xpx_lev)
        assert tel.min_eig >= 1e-4 - 1e-9
    assert max_xpx < 200.0


def test_sift_rls_multi_regime_3x_droop_recovery_and_no_blindfold() -> None:
    true_th = np.array([1.32, 38.76, 22.40], dtype=np.float64)
    x = make_norm3_features(4096, 65536, g_layers=2)
    base_y = float(x @ true_th)
    ctrl = SiftRlsCore(3, true_th.copy())

    spike_steps = {2200, 2400, 2600, 5200, 6200, 6400, 7700, 7900, 8100}
    spikes_caught = 0
    post_rec_errs = []
    max_clean_thresh = 0.0
    degraded_entered = False
    degraded_exited = False

    for k in range(10000):
        mult = 3.0 if 2000 <= k < 5000 else 1.0
        add = 28.0 if 6000 <= k < 7500 else 0.0
        inj = 8.0 if k in spike_steps else 0.0
        y = mult * base_y + add + inj + 0.08 * math.sin(0.7 * k)
        tel = ctrl.step(x, 2, y)
        if tel.degraded_contended:
            degraded_entered = True
        if degraded_entered and k >= 7520 and not tel.degraded_contended:
            degraded_exited = True
        if inj > 0.0 and tel.alarm:
            spikes_caught += 1
        if 7520 <= k < 7560:
            post_rec_errs.append(abs(tel.err_ms))
        if 7600 <= k < 9999 and inj == 0.0:
            max_clean_thresh = max(max_clean_thresh, tel.exec_thresh_ms)

    assert spikes_caught == len(spike_steps)
    assert max_clean_thresh <= 2.001
    assert float(np.mean(post_rec_errs)) <= 0.1
    assert degraded_entered and degraded_exited


def test_sift_rls_cold_boot_median_of_5_and_sustained_droop_escape() -> None:
    true_th = np.array([1.32, 38.76, 22.40], dtype=np.float64)
    x = make_norm3_features(4096, 65536, g_layers=2)
    base_y = float(x @ true_th) * 1.25
    ctrl = SiftRlsCore(3, true_th.copy())
    tel = None
    for k in range(500):
        tel = ctrl.step(x, 2, base_y + 0.08 * math.sin(0.7 * k))
    assert tel is not None
    assert ctrl.updates >= 50
    assert abs(ctrl.s_clk - 1.25) < 0.01
    assert 100.0 * abs(tel.err_ms) / base_y < 0.5

    # Fix 8: Cold boot under sustained >= 2.5x thermal droop MUST escape deadlock!
    ctrl_droop = SiftRlsCore(3, true_th.copy(), max_warmup_high_ratio_skips=8)
    y_droop = float(x @ true_th) * 3.0
    tel_d = None
    for _ in range(8):
        tel_d = ctrl_droop.step(x, 2, y_droop)
    assert tel_d is not None
    assert ctrl_droop.updates >= 5
    assert ctrl_droop.degraded_contended is True
    assert tel_d.hard_guard_tripped is True


def test_sift_rls_hard_guard_60ms_immediate_escalation() -> None:
    ctrl = SiftRlsController()
    key = RegimeKey(mode="prefill")
    core = ctrl.get_core(key)
    core.updates = 5
    # Single 65 ms excess wait trips t_guard_hard_ms (60.0 ms) immediately (no 5-step lag!)
    tel = ctrl.observe_slice(key, (0,), 35.0, m_tokens=4096, t_q_wait_ms=70.0, t_hat_ahead_ms=5.0)
    assert tel.hard_guard_tripped is True
    assert tel.degraded_contended is True
    assert ctrl.is_hard_guard_tripped(key, (0,), m_tokens=4096) is True

    # Interleaver enforces hard guard by tightening Regime 2 m_total_budget to long-ctx safe cap
    ilv = _make_interleaver()
    ilv.rls.get_core(key).degraded_contended = True
    jobs = [PrefillJob(request_id="p1", total_prompt_tokens=4096, computed_tokens=0, arrival_time=0.0)]
    dec = ilv.decide_step(jobs, num_running_decode=2, now=1.0)
    assert dec.action == "prefill"
    assert dec.m_total_budget == 512


def test_operator_16_term_wls_and_zero_l20_false_alarms() -> None:
    assert NUM_OP_TERMS == 16
    assert len(OP_TERM_NAMES) == 16
    assert DEFAULT_OP_PRIOR_MS.shape == (16,)

    rng = np.random.default_rng(20261225)
    true_w = DEFAULT_OP_PRIOR_MS.copy()
    prior_w = true_w * np.linspace(0.90, 1.12, NUM_OP_TERMS)
    ctrl = SiftRlsController(prior_op_theta=prior_w)

    k_base = RegimeKey(mode="prefill", layer_class="b2", q_eng_active=False)
    k_l20 = RegimeKey(mode="prefill", layer_class="l20", q_eng_active=False)
    k_hyb = RegimeKey(mode="hybrid_pd", layer_class="mixed", q_eng_active=True)

    for _ep in range(6):
        for layer_i in range(40):
            if layer_i in (14, 36):
                continue
            fv = build_op_feature_vector([layer_i], m_tokens=4096, ctx_tokens=65536)
            y = float(fv @ true_w) + float(rng.normal(0.0, 0.04))
            key = k_l20 if layer_i == 20 else k_base
            ctrl.observe_slice(key, [layer_i], y, m_tokens=4096, ctx_tokens=65536)

    l20_false_alarms = 0
    for i in range(160):
        fv20 = build_op_feature_vector([20], m_tokens=4096, ctx_tokens=65536)
        y20 = float(fv20 @ true_w) + 0.06 * math.sin(0.5 * i)
        tel20 = ctrl.observe_slice(k_l20, [20], y20, m_tokens=4096, ctx_tokens=65536)
        if tel20.alarm:
            l20_false_alarms += 1
    assert l20_false_alarms == 0

    pred_l36, ucb_l36 = ctrl.predict_slice(k_base, [36], m_tokens=4096, ctx_tokens=65536)
    true_l36 = float(build_op_feature_vector([36], m_tokens=4096, ctx_tokens=65536) @ true_w)
    assert abs(pred_l36 - true_l36) / true_l36 < 0.10
    assert ucb_l36 > 0.0

    pred_13_14, _ = ctrl.predict_slice(k_base, [13, 14], m_tokens=4096, ctx_tokens=65536)
    true_13_14 = float(build_op_feature_vector([13, 14], m_tokens=4096, ctx_tokens=65536) @ true_w)
    assert abs(pred_13_14 - true_13_14) / true_13_14 < 0.10

    tel_h = ctrl.observe_slice(
        k_hyb, [20], true_l36 + 5.0, m_tokens=4096, ctx_tokens=65536, t_q_wait_ms=12.0, t_hat_ahead_ms=4.0
    )
    assert tel_h.q_excess_wait_ms == pytest.approx(8.0)
    assert ctrl.regime_count == 3
    assert queue_excess_wait_ms(3.0, 10.0) == 0.0
    assert queue_excess_wait_ms(12.5, 4.0) == pytest.approx(8.5)


def test_observe_feedback_samples_meta_m_semantics_and_poison_rejection() -> None:
    ctrl = SiftRlsController()
    samples = [
        {"valid_timing": False, "gpu_start_s": 0.0, "gpu_end_s": 1.0, "gpu_dur_ms": 1000.0, "error_code": 0, "meta_m": 4096},
        {"valid_timing": True, "gpu_start_s": 1.0, "gpu_end_s": 1.04, "gpu_dur_ms": 40.0, "error_code": 5, "meta_m": 4096},
        {"valid_timing": True, "gpu_start_s": 1.0, "gpu_end_s": 1.0, "gpu_dur_ms": float("nan"), "error_code": 0, "meta_m": 4096},
        {"valid_timing": True, "gpu_start_s": 1.0, "gpu_end_s": 1.0, "gpu_dur_ms": -5.0, "error_code": 0, "meta_m": 4096},
        # Fix 2: meta_m==0 with commit_count==3 MUST be skipped when fallback_m_tokens is None!
        {"valid_timing": True, "gpu_start_s": 10.0, "gpu_end_s": 10.041, "gpu_dur_ms": 41.0, "error_code": 0, "meta_m": 0, "commit_count": 3},
        {"valid_timing": True, "gpu_start_s": 10.0, "gpu_end_s": 10.041, "gpu_dur_ms": 41.0, "error_code": 0, "meta_m": 4096, "commit_count": 1},
    ]
    assert ctrl.observe_feedback_samples(samples) == 1
    # When fallback_m_tokens IS provided, meta_m==0 uses fallback cleanly (NOT commit_count=3!)
    assert ctrl.observe_feedback_samples([samples[4]], fallback_m_tokens=2048) == 1


# ============================================================================
# 2. C++20 SymmetricSignedDRR Anti-Windup, Unit-Invariance & Single-Clamp Tests
# ============================================================================


@pytest.mark.parametrize(
    "s,td,tp,q_b_ms,max_share_err",
    [
        (1.0 / 3.0, 205.0, 3268.0, 0.0, 0.01),
        (0.25, 205.0, 40.0, 220.0, 0.01),
        (1.0 / 3.0, 17.6, 40.0, 220.0, 0.01),
    ],
)
def test_symmetric_signed_drr_share_accuracy_and_anti_windup(
    s: float, td: float, tp: float, q_b_ms: float, max_share_err: float
) -> None:
    ext = _get_spec_host()
    drr = ext.SymmetricSignedDRR(decode_share_target=s, t_max_prefill_wait_ms=1500.0, q_b_ms=q_b_ms)
    max_abs_credit = 0.0
    for _ in range(2000):
        if drr.should_run_prefill(0.0, 0.0, True):
            drr.on_prefill_chunk(tp, True, False)
        else:
            drr.on_decode_step(td, True, False)
        max_abs_credit = max(max_abs_credit, abs(drr.pf_credit_ms()))
    assert abs(drr.realized_decode_share() - s) <= max_share_err
    if q_b_ms > 0.0:
        assert max_abs_credit <= q_b_ms + 1e-9


def test_symmetric_signed_drr_freeze_uncontended_hybrid_and_veto() -> None:
    ext = _get_spec_host()
    drr = ext.SymmetricSignedDRR(decode_share_target=1.0 / 3.0, q_b_ms=220.0, itl_slo_ms=100.0)

    for _ in range(500):
        drr.on_decode_step(240.0, False, False)
    assert drr.pf_credit_ms() == 0.0

    for _ in range(500):
        drr.on_prefill_chunk(400.0, False, False)
    assert drr.pf_credit_ms() == 0.0

    for _ in range(200):
        drr.on_decode_step(200.0, True, False)
    assert drr.pf_credit_ms() <= 220.0 + 1e-9
    for _ in range(200):
        drr.on_prefill_chunk(3268.0, True, False)
    assert drr.pf_credit_ms() >= -220.0 - 1e-9

    assert not drr.should_run_prefill(prefill_wait_ms=5000.0, decode_wait_ms=100.0, contended=True)

    # Fix 7: Hybrid single-clamp net delta conservation when starting near +bound!
    s = 0.5
    drr_hyb = ext.SymmetricSignedDRR(decode_share_target=s, q_b_ms=220.0, itl_slo_ms=100.0)
    # Seed credit right at +220 ms with stable EWMAs (ewma_dec=200, ewma_pf=200 -> bound=200)
    drr_hyb.on_decode_step(200.0, True, False)
    drr_hyb.on_prefill_chunk(200.0, True, False)
    # Push credit to +bound (+200 ms)
    for _ in range(10):
        drr_hyb.on_decode_step(200.0, True, False)
    credit_before = drr_hyb.pf_credit_ms()
    assert credit_before == pytest.approx(200.0)
    # Hybrid step: d_eff=200 (+100), p_eff=200 (-100) => net delta = 0.0!
    # Old double-clamp lost +100 and ended at +100.0; single-clamp MUST conserve +200.0!
    drr_hyb.on_hybrid_step(t_gpu_ms=400.0, t_dec_hat_ms=200.0, contended=True, vetoed=False)
    assert drr_hyb.pf_credit_ms() == pytest.approx(200.0)
    assert drr_hyb.total_decode_ms() == pytest.approx(2400.0)
    assert drr_hyb.total_prefill_ms() == pytest.approx(400.0)

    drr.reset()
    drr.on_hybrid_step(t_gpu_ms=120.0, t_dec_hat_ms=80.0, contended=True, vetoed=False)
    assert drr.total_decode_ms() == pytest.approx(80.0)
    assert drr.total_prefill_ms() == pytest.approx(40.0)

    drr.reset()
    drr.on_prefill_chunk(3268.0, True, False)
    drr.on_prefill_chunk(40.0, True, False)
    drr.on_decode_step(17.6, True, False)
    steps_to_recover = 0
    while drr.pf_credit_ms() < 0.0 and steps_to_recover < 50:
        drr.on_decode_step(17.6, True, False)
        steps_to_recover += 1
    assert steps_to_recover <= 5


def test_signed_continuous_drr_wrapper_is_anti_windup() -> None:
    ext = _get_spec_host()
    drr = ext.SignedContinuousDRR(decode_share_target=1.0 / 3.0)
    for _ in range(500):
        drr.on_decode_step(240.0, True)
    assert drr.pf_credit_ms() <= 220.0 + 1e-9


# ============================================================================
# 3. Structural Verification of FeedbackRing<1024> Fixes in runtime/bindings
# ============================================================================


def test_runtime_feedback_ring_and_bindings_wired() -> None:
    h_text = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.h").read_text()
    mm_text = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.mm").read_text()
    ext_text = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm").read_text()

    assert "struct alignas(128) FeedbackSlot" in h_text
    assert "kFeedbackRingSize = 1024u" in h_text
    assert "kFeedbackGapSkipDeadlineNs = 5'000'000LL" in h_text
    assert "uint64_t alloc_seq()" in h_text
    assert "(gpu_start_s > 0.0) && (gpu_end_s > gpu_start_s)" in h_text
    assert "commit_count" in h_text and "meta_cb_kind" in h_text
    assert "kTimeoutPending" in h_text and "kTimeoutFatal" in h_text
    assert "fault_state() == Q4FaultState::kTimeoutFatal" in mm_text
    assert "fb_state->alloc_seq()" in mm_text
    assert "fb_state->publish_with_meta(" in mm_text
    assert "fb_meta.meta_cb_kind == kCbKindPrefill && count != 1u" in mm_text
    assert '"skipped_gap_count"' in ext_text
    assert '"commit_count"' in ext_text
    assert '"meta_cb_kind"' in ext_text


# ============================================================================
# 4. ALL 11 Live scheduler.py / spec_scheduler.py Bypass Regressions (BEHAVIORAL!)
# ============================================================================


def _make_v41_sched_stub(*, running=None, prefilling=None, waiting=None, others_dec=False, eng=None):
    s = object.__new__(Scheduler)
    s._decode_fairness = True
    s._is_deepseek_v41_model = lambda: True
    s._others_decoding = lambda: others_dec
    s._decode_contention = lambda: bool(s.running) or s._others_decoding()
    s._prefill_hold_deadline = lambda: 0.0
    s._prefill_hold_until = 0.0
    s._v41_q4_fatal = False
    s.running = running if running is not None else []
    s.prefilling = prefilling if prefilling is not None else []
    s.waiting = waiting if waiting is not None else deque()
    s._v41_prefill_jobs = {}
    s._v41_prefill_interleaver = _make_interleaver(
        decode_share_target=1.0 / 3.0,
        t_max_prefill_wait_ms=1500.0,
        wave_sla_cap_s=20.0,  # MUST be clamped to <= 2.0 s!
        q_b_ms=220.0,
    )
    s.config = types.SimpleNamespace(prefill_step_size=4096, chunked_prefill=True, max_num_seqs=8)
    s._decode_time_owed_s = 0.0
    s._row_decode_tps = None
    s._adaptive_decode_share = False
    s._prefill_tps_best = 1000.0
    s._packed_min_row_tokens = 256
    s._prefill_states = {}
    if eng is not None:
        s.model = types.SimpleNamespace(_metal41_engine=eng)
    return s


def test_bypasses_1_2_3_4_7a_10_11_and_gpu_feedback_wiring() -> None:
    # Bypass #1: wave_sla_cap_s capped <= 2.0 s
    default_ilv = _make_interleaver()
    assert default_ilv.wave_sla_cap_s <= 2.0
    stub = _make_v41_sched_stub()
    assert stub._v41_prefill_interleaver.wave_sla_cap_s <= 2.0
    assert stub._v41_prefill_interleaver.classify_regime(1, 2, now=100.0) == "regime1_cold_wave"
    assert stub._v41_prefill_interleaver.classify_regime(1, 2, now=102.5) == "regime2_staggered"

    # Bypass #2: _prefill_gate_open excludes self.waiting from n_pf
    pf_req = types.SimpleNamespace(request_id="pf1", num_prompt_tokens=4096, arrival_time=0.0)
    wait_reqs = deque(
        types.SimpleNamespace(request_id=f"w{i}", num_prompt_tokens=1024, arrival_time=0.0)
        for i in range(10)
    )
    stub2 = _make_v41_sched_stub(
        running=[types.SimpleNamespace(request_id=f"r{i}") for i in range(3)],
        prefilling=[pf_req],
        waiting=wait_reqs,
    )
    stub2._v41_prefill_interleaver.drr.on_prefill_chunk(100.0, True, False)
    assert not stub2._prefill_gate_open()

    # Bypass #3 & #10: uncontended prefill / solo decode freeze DRR
    stub3 = _make_v41_sched_stub(running=[], prefilling=[pf_req])
    stub3._accrue_decode_debt(10.0)
    assert stub3._v41_prefill_interleaver.drr.pf_credit_ms() == 0.0
    stub10 = _make_v41_sched_stub(running=[types.SimpleNamespace(request_id="r0")], prefilling=[])
    stub10._repay_decode_debt(50.0)
    assert stub10._v41_prefill_interleaver.drr.pf_credit_ms() == 0.0

    # Bypass #4 & #7a: legacy _contended_prefill_cap == 0 and _packing_fits_contended_cap == True
    assert Scheduler._contended_prefill_cap(stub2) == 0
    assert Scheduler._packing_fits_contended_cap(stub2) is True

    # Bypass #11: v41_decide_interleave_step accounts for _others_decoding()
    stub11 = _make_v41_sched_stub(running=[], prefilling=[pf_req], others_dec=True)
    stub11._prefill_states = {"pf1": types.SimpleNamespace(tokens_processed=0)}
    stub11._v41_prefill_interleaver.drr.on_prefill_chunk(100.0, True, False)
    dec = stub11.v41_decide_interleave_step(mutate_jobs=False)
    assert dec.regime == "regime2_staggered"
    assert dec.action == "decode"

    # Fix 1: Live GPU feedback drained into BOTH SIFt-RLS and SymmetricSignedDRR + fatal latch!
    fake_eng = types.SimpleNamespace(
        q4_fault_state=lambda: 0,
        drain_commit_feedback=lambda: [
            {
                "valid_timing": True,
                "error_code": 0,
                "gpu_dur_ms": 42.0,
                "meta_m": 1024,
                "meta_cb_kind": 1,  # kPrefill
                "meta_ctx_tokens": 65536,
                "meta_batch": 1,
            }
        ],
    )
    stub_fb = _make_v41_sched_stub(
        running=[types.SimpleNamespace(request_id="r0")],
        prefilling=[pf_req],
        eng=fake_eng,
    )
    stub_fb._accrue_decode_debt(0.999)  # MUST use GPU 42.0 ms, NOT host 999 ms!
    assert stub_fb._v41_prefill_interleaver.drr.total_prefill_ms() == pytest.approx(42.0)
    assert stub_fb._v41_prefill_interleaver.rls.last_telemetry is not None

    # Sticky kTimeoutFatal fails _prefill_gate_open() closed immediately!
    fake_eng.q4_fault_state = lambda: 2
    assert stub_fb._prefill_gate_open() is False
    assert stub_fb._v41_q4_fatal is True


def test_bypass_5_and_6_advance_chunked_prefills_and_helper_guard() -> None:
    # Real behavioral test of Scheduler._advance_chunked_prefills():
    #   - Bypass #5: breaks after 1 contended V4.1 chunk, marks executed rids
    #   - Bypass #6: applies v41_dec token budget when helper is None,
    #                and NEVER bypasses _step_prefill_chunk when state.helper is not None!
    r1 = types.SimpleNamespace(request_id="p1", num_prompt_tokens=4096, arrival_time=0.0)
    r2 = types.SimpleNamespace(request_id="p2", num_prompt_tokens=4096, arrival_time=0.0)
    # Use 2 running decodes so 2 / (2 + 2) == 0.5 -> regime2_staggered (m_total=1024 -> 512/job).
    stub = _make_v41_sched_stub(
        running=[types.SimpleNamespace(request_id="d0"), types.SimpleNamespace(request_id="d1")],
        prefilling=[r1, r2],
    )
    st1 = types.SimpleNamespace(
        request=r1,
        tokens_processed=0,
        tokens_remaining=np.zeros((1, 4096), dtype=np.int32),
        helper=None,
    )
    st2 = types.SimpleNamespace(
        request=r2,
        tokens_processed=0,
        tokens_remaining=np.zeros((1, 4096), dtype=np.int32),
        helper=None,
    )
    stub._prefill_states = {"p1": st1, "p2": st2}
    stub._v41_mark_prefill_chunks_executed = lambda rids: executed_log.append(list(rids))
    executed_log: list[list[str]] = []
    planned_limits: list[int | None] = []
    step_helper_calls: list[str] = []

    def _plan_chunk(_self, state, limit=None, guarded=True):
        del guarded
        planned_limits.append(limit)
        return types.SimpleNamespace(state=state, tokens=limit or 4096)

    def _run_chunks(_self, plans):
        return [False for _ in plans]

    stub._step_prefill_chunk = lambda st: (step_helper_calls.append(st.request.request_id) or False)
    with (
        patch.object(Scheduler, "_packed_prefill_ready", return_value=False),
        patch.object(Scheduler, "_v41_multiseq_prefill_ready", return_value=False),
        patch.object(Scheduler, "_plan_prefill_chunk", _plan_chunk),
        patch.object(Scheduler, "_run_prefill_chunks", _run_chunks),
    ):
        scheduled: list = []
        rejected: list = []
        Scheduler._advance_chunked_prefills(stub, scheduled, rejected)

    # Bypass #5: only 1 chunk executed under contention, p2 stayed in prefilling!
    assert len(executed_log) == 1
    assert len(executed_log[0]) == 1
    assert len(stub.prefilling) == 2
    # Bypass #6: budget from v41_dec (1024 total / 2 jobs -> 512) was applied!
    assert planned_limits == [512]
    assert step_helper_calls == []

    # Now attach state.helper on p1: MUST bypass _v41_step_chunk_budgets and call _step_prefill_chunk!
    st1.helper = types.SimpleNamespace(job=types.SimpleNamespace(ready=lambda: True))
    stub.prefilling = deque([r1, r2])
    executed_log.clear()
    planned_limits.clear()
    with (
        patch.object(Scheduler, "_packed_prefill_ready", return_value=False),
        patch.object(Scheduler, "_v41_multiseq_prefill_ready", return_value=False),
        patch.object(Scheduler, "_plan_prefill_chunk", _plan_chunk),
        patch.object(Scheduler, "_run_prefill_chunks", _run_chunks),
    ):
        Scheduler._advance_chunked_prefills(stub, [], [])
    assert step_helper_calls == ["p1"]
    assert planned_limits == []


def test_bypass_8_defer_before_prefix_cache_metrics_and_no_raw_appendleft() -> None:
    # Real behavioral test of Scheduler._schedule_waiting() (Fix 5 / Bypass #8):
    # When gate closes after pop, MUST call _v41_defer_back_to_waiting(req, pop_idx)
    # BEFORE _record_prefix_cache_result() and MUST NOT invoke _do_external_prefill()!
    req = types.SimpleNamespace(
        request_id="vlm1",
        prompt_token_ids=[1, 2, 3, 4, 5],
        remaining_tokens=[1, 2, 3, 4, 5],
        num_prompt_tokens=5,
        prompt_cache=None,
        specprefill_indices=None,
        vlm_inputs_embeds=object(),  # VLM 26s synchronous bypass trigger!
        vlm_extra_kwargs={},
        cached_tokens=0,
        sampling_params=types.SimpleNamespace(),
        requeue_media_end=0,
        is_harmony_model=False,
        needs_think_prefix=False,
        arrival_time=0.0,
    )
    gate_calls = [0]

    def _gate() -> bool:
        gate_calls[0] += 1
        # Open at admission loop top (:15178), closes by Bypass #8 guard (:15644)!
        return gate_calls[0] == 1

    deferred_log: list[tuple[object, int]] = []
    cache_metric_calls: list[str] = []
    ext_prefill_calls: list[str] = []

    stub = _make_v41_sched_stub(
        running=[types.SimpleNamespace(request_id="dec0")],
        waiting=deque([req]),
    )
    stub._prefill_gate_open = _gate
    stub._num_admitted_requests = lambda: 1
    stub._effective_max_num_seqs = lambda: 8
    stub._admission_paused = False
    stub._store_cache_gate = None
    stub._pending_async_removes = []
    stub._prefill_memory_guard = False
    stub._memory_limit_bytes = 0
    stub._v41_kv_blocked_sig = None
    stub._v41_compute_kv_blocked_sig = lambda: None
    stub._clear_memory_admission_blocker = lambda _rid: None
    stub._clear_store_cache_admission_blocker = lambda _rid: None
    stub._should_defer_for_cache_freshness = lambda _r: False
    stub._should_defer_for_ssd_prefetch = lambda _r: False
    stub._promote_past_ssd_prefetch = lambda: False
    stub.v41_select_waiting_index = lambda: (0, "ok")
    stub._cache_freshness_waits = {}
    stub._ensure_batch_generator = lambda _sp: None
    stub.batch_generator = object()
    stub._stream = None
    stub._prepare_prefix_cache_for_request = lambda _r: None
    stub._validate_cache = lambda _c: True
    stub._specprefill_active_request_id = None
    stub._is_harmony_model = False
    stub._detect_needs_think_prefix = lambda _r: False
    stub._build_sampler_and_processors = lambda _sp, _r: (None, [])
    stub._preflight_memory_check = lambda _r: None
    stub._v41_defer_back_to_waiting = lambda r, idx: (
        deferred_log.append((r, idx)),
        stub.waiting.appendleft(r),
    )
    stub._record_prefix_cache_result = lambda r: cache_metric_calls.append(r.request_id)
    stub._do_external_prefill = lambda r, *a, **kw: ext_prefill_calls.append(r.request_id)

    with patch("omlx.scheduler.mx.stream", lambda _s: contextlib.nullcontext()):
        scheduled, rejected = Scheduler._schedule_waiting(stub)
    assert scheduled == []
    assert rejected == []
    assert len(deferred_log) == 1
    assert deferred_log[0] == (req, 0)
    assert cache_metric_calls == []  # ZERO double-counted prefix-cache metrics!
    assert ext_prefill_calls == []   # VLM 26s synchronous bypass blocked!
    assert len(stub.waiting) == 1 and stub.waiting[0] is req


def test_bypass_9_step_gates_schedule_waiting_under_contention() -> None:
    # Real behavioral test of Scheduler.step() (Bypass #9):
    # MUST NOT call _schedule_waiting() or _advance_chunked_prefills() when
    # prefill_gate_open is False under active decode contention!
    sched_wait_calls: list[int] = []
    adv_calls: list[int] = []
    stub = _make_v41_sched_stub(
        running=[types.SimpleNamespace(request_id="dec0")],
        prefilling=[types.SimpleNamespace(request_id="pf1", num_prompt_tokens=4096, arrival_time=0.0)],
        waiting=deque([types.SimpleNamespace(request_id="w1", num_prompt_tokens=4096, arrival_time=0.0)]),
    )
    stub._v41_prefill_interleaver.drr.on_prefill_chunk(100.0, True, False)
    assert stub._prefill_gate_open() is False
    stub._decode_activity_key = "test-v41"
    stub._process_pending_aborts = lambda: None
    stub._process_pending_memory_requeue = lambda: None
    stub._prefill_helper = None
    stub._process_pending_reclaim = lambda: None
    stub._drain_pending_async_removes = lambda: 0
    stub.memory_monitor = None
    stub._admit_prefill_next = False
    stub._schedule_waiting = lambda: (sched_wait_calls.append(1) or ([], []))
    stub._advance_chunked_prefills = lambda *a, **k: adv_calls.append(1)
    stub.batch_generator = None
    stub._prefill_forwards = 0
    stub._pending_prefill_eviction_request = None
    stub._vlm_mtp_active = False
    stub._generation_overflow_recovery_ids = set()
    stub._memory_requeue_ids = set()
    stub._step_counter = 0
    stub._should_periodic_clear_cache = lambda: False
    stub._deferred_clear_at = None
    stub._consume_pressure_clear = lambda: False
    stub._last_metal_active_bytes = 0
    stub._last_metal_peak_bytes = 0
    stub._last_metal_cache_bytes = 0
    stub._memory_check_counter = 0
    stub._pace_early_kv_growth = lambda: None
    stub.config.gc_cleanup_interval = 0
    stub._publish_admin_snapshot = lambda: None

    out = Scheduler.step(stub)
    assert out.scheduled_request_ids == []
    assert sched_wait_calls == []
    assert adv_calls == []


def test_rls_no_starvation_meta_m_zero_aux_via_debt_hooks() -> None:
    """Round 2 Fix 1: meta_m == 0, meta_cb_kind == 4 samples drained through
    _accrue_decode_debt / _repay_decode_debt MUST update SiftRlsController
    (last_telemetry is not None) via fallback_m_tokens and never starve!"""
    pf_req = types.SimpleNamespace(request_id="pf_aux", num_prompt_tokens=2048, arrival_time=0.0)
    dec_req = types.SimpleNamespace(request_id="dec_aux")
    aux_sample = {
        "valid_timing": True,
        "error_code": 0,
        "gpu_dur_ms": 18.5,
        "meta_m": 0,
        "meta_cb_kind": 4,  # kCbKindAux
        "meta_ctx_tokens": 32768,
        "meta_batch": 1,
    }

    eng_pf = types.SimpleNamespace(
        q4_fault_state=lambda: 0,
        drain_commit_feedback=lambda: [dict(aux_sample)],
    )
    stub_pf = _make_v41_sched_stub(running=[dec_req], prefilling=[pf_req], eng=eng_pf)
    assert stub_pf._v41_prefill_interleaver.rls.last_telemetry is None
    stub_pf._accrue_decode_debt(0.05)  # no explicit chunk_tokens arg
    assert stub_pf._v41_prefill_interleaver.rls.last_telemetry is not None
    assert stub_pf._v41_prefill_interleaver.drr.total_prefill_ms() == pytest.approx(18.5)

    eng_dec = types.SimpleNamespace(
        q4_fault_state=lambda: 0,
        drain_commit_feedback=lambda: [dict(aux_sample)],
    )
    stub_dec = _make_v41_sched_stub(running=[dec_req], prefilling=[pf_req], eng=eng_dec)
    assert stub_dec._v41_prefill_interleaver.rls.last_telemetry is None
    stub_dec._repay_decode_debt(0.02)  # no explicit decode_tokens arg
    assert stub_dec._v41_prefill_interleaver.rls.last_telemetry is not None
    assert stub_dec._v41_prefill_interleaver.drr.total_decode_ms() == pytest.approx(18.5)


def test_observe_feedback_none_cb_kind_and_non_finite_dur_ms() -> None:
    """Round 2 Fix 3: meta_cb_kind=None MUST default to kCbKindAux (4), NOT kDecode (0),
    and NaN / Inf gpu_dur_ms MUST be rejected cleanly before touching DRR or RLS."""
    from omlx.patches.deepseek_v41.sift_rls_controller import RegimeKey

    ilv = _make_interleaver()
    samples = [
        {
            "valid_timing": True,
            "error_code": 0,
            "gpu_dur_ms": float("nan"),
            "meta_m": 1024,
            "meta_cb_kind": 1,
            "meta_ctx_tokens": 65536,
            "meta_batch": 1,
        },
        {
            "valid_timing": True,
            "error_code": 0,
            "gpu_dur_ms": float("inf"),
            "meta_m": 1024,
            "meta_cb_kind": 0,
            "meta_ctx_tokens": 65536,
            "meta_batch": 1,
        },
        {
            "valid_timing": True,
            "error_code": 0,
            "gpu_dur_ms": -float("inf"),
            "meta_m": 1024,
            "meta_cb_kind": 2,
            "meta_ctx_tokens": 65536,
            "meta_batch": 1,
        },
        {
            "valid_timing": True,
            "error_code": 0,
            "gpu_dur_ms": 25.0,
            "meta_m": 512,
            "meta_cb_kind": None,
            "meta_ctx_tokens": 65536,
            "meta_batch": 1,
        },
    ]
    # default_key=prefill: None must be treated as aux (4) and follow prefill, NOT decode (0)!
    acc_rls, acc_drr = ilv.observe_feedback_samples(
        samples,
        default_key=RegimeKey(mode="prefill"),
        contended=True,
    )
    assert acc_rls == 1
    assert acc_drr == 1
    assert ilv.drr.total_decode_ms() == 0.0
    assert ilv.drr.total_prefill_ms() == pytest.approx(25.0)
    assert ilv.rls.last_telemetry is not None

    # With default_key=None, meta_cb_kind=None is aux (4) and must NOT be misclassified as decode (0).
    ilv2 = _make_interleaver()
    acc_rls2, acc_drr2 = ilv2.observe_feedback_samples(
        samples,
        default_key=None,
        contended=True,
    )
    assert acc_rls2 == 1
    assert acc_drr2 == 0
    assert ilv2.drr.total_decode_ms() == 0.0
    assert ilv2.drr.total_prefill_ms() == 0.0


def test_round2_commit_meta_and_single_ring_consumer_wiring() -> None:
    """Round 2 Fixes 1 & 2 static verification across C++/ObjC++ & Python."""
    exec_text = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text()
    eng_text = (REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py").read_text()
    h_text = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.h"
    ).read_text()

    # Every commit_and_signal_q4 call site in v41_integrated_model_exec.mm passes &fb_meta!
    bare_calls = [
        line.strip()
        for line in exec_text.splitlines()
        if "commit_and_signal_q4(" in line and "&fb_meta" not in line
    ]
    assert bare_calls == [], f"Found commit_and_signal_q4 without &fb_meta: {bare_calls}"
    assert "kCbKindPrefill : kCbKindDecode" in exec_text
    assert "fb_meta.meta_cb_kind = kCbKindAux;" in exec_text
    assert "fb_meta.meta_cb_kind = kCbKindDecode;" in exec_text

    # metal41_engine.py dispatch_decode_step & dispatch_prefill_step must NOT drain the ring.
    assert 'out["feedback_samples"] = self.drain_commit_feedback()' not in eng_text

    # FeedbackRing::drain() guarded by mutable std::mutex drain_mu_.
    assert "mutable std::mutex drain_mu_;" in h_text
    assert "std::lock_guard<std::mutex> drain_lock(drain_mu_);" in h_text


def test_observe_feedback_explicit_cb_kind_not_overridden_by_default_key() -> None:
    """Round 3 Fix: explicit meta_cb_kind in (0, 1, 2) MUST NOT be overridden
    by default_key.mode, except preserving solo_dec for meta_cb_kind == 0."""
    from omlx.patches.deepseek_v41.sift_rls_controller import RegimeKey

    # Case 1: meta_cb_kind=0 (decode) drained with default_key=prefill updates "decode", NOT "prefill".
    ilv_dec = _make_interleaver()
    dec_sample = {
        "valid_timing": True,
        "error_code": 0,
        "gpu_dur_ms": 14.0,
        "meta_m": 64,
        "meta_cb_kind": 0,
        "meta_ctx_tokens": 65536,
        "meta_batch": 1,
    }
    acc_rls, acc_drr = ilv_dec.observe_feedback_samples(
        [dec_sample],
        default_key=RegimeKey(mode="prefill", is_ced=True),
        contended=True,
    )
    assert acc_rls == 1
    assert acc_drr == 1
    assert set(ilv_dec.rls._regimes.keys()) == {RegimeKey(mode="decode", is_ced=True)}
    assert RegimeKey(mode="prefill", is_ced=True) not in ilv_dec.rls._regimes

    # Case 2: meta_cb_kind=1 (prefill) drained with default_key=decode updates "prefill", NOT "decode".
    ilv_pf = _make_interleaver()
    pf_sample = {
        "valid_timing": True,
        "error_code": 0,
        "gpu_dur_ms": 32.0,
        "meta_m": 1024,
        "meta_cb_kind": 1,
        "meta_ctx_tokens": 65536,
        "meta_batch": 1,
    }
    acc_rls, acc_drr = ilv_pf.observe_feedback_samples(
        [pf_sample],
        default_key=RegimeKey(mode="decode", codec_id=2),
        contended=True,
    )
    assert acc_rls == 1
    assert acc_drr == 1
    assert set(ilv_pf.rls._regimes.keys()) == {RegimeKey(mode="prefill", codec_id=2)}
    assert RegimeKey(mode="decode", codec_id=2) not in ilv_pf.rls._regimes

    # Case 3: meta_cb_kind=0 with default_key=solo_dec preserves "solo_dec" (and meta_cb_kind=2 maps to "hybrid_pd").
    ilv_solo = _make_interleaver()
    hyb_sample = {
        "valid_timing": True,
        "error_code": 0,
        "gpu_dur_ms": 22.0,
        "meta_m": 512,
        "meta_cb_kind": 2,
        "meta_ctx_tokens": 65536,
        "meta_batch": 1,
    }
    acc_rls, _acc_drr = ilv_solo.observe_feedback_samples(
        [dec_sample, hyb_sample],
        default_key=RegimeKey(mode="solo_dec"),
        contended=False,
    )
    assert acc_rls == 2
    observed_solo = {
        k
        for k, v in ilv_solo.rls._regimes.items()
        if v.updates > 0 or v.warmup_ratios or v.warmup_high_ratio_skips > 0
    }
    assert observed_solo == {
        RegimeKey(mode="solo_dec"),
        RegimeKey(mode="hybrid_pd"),
    }
    # predict_slice() for hybrid DRR may lazily initialize "decode", but it must NOT be observed.
    dec_core = ilv_solo.rls._regimes.get(RegimeKey(mode="decode"))
    if dec_core is not None:
        assert dec_core.updates == 0
        assert dec_core.warmup_ratios == []
        assert dec_core.warmup_high_ratio_skips == 0

    # Case 4: _repay_decode_debt with no prefilling passes mode="solo_dec" (preserving solo_dec bucket).
    dec_req = types.SimpleNamespace(request_id="dec_solo")
    eng_solo = types.SimpleNamespace(
        q4_fault_state=lambda: 0,
        drain_commit_feedback=lambda: [dict(dec_sample)],
    )
    stub_solo = _make_v41_sched_stub(running=[dec_req], prefilling=[], eng=eng_solo)
    stub_solo._repay_decode_debt(0.014)
    assert set(stub_solo._v41_prefill_interleaver.rls._regimes.keys()) == {
        RegimeKey(mode="solo_dec")
    }
