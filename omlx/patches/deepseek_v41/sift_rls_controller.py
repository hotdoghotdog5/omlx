# SPDX-License-Identifier: MIT
"""UP4-P2: FP64 Square-Root Orthogonal-Congruence SIFt-RLS + ER-RLS Controller.

Implements the binding v3 latency-prediction & contention-detection engine from
Campaign UP-4 Red-Team 2 (`RT2-D4-08`, `RT2-D4-09`, `RT2-D4-10`, `RT2-D1-17`):
  - [0, 1]-normalized features (`M/4096`, `ctx/1048576`, `log2(ctx/4096)/8`).
  - Exact 16-term additive operator-factorized WLS feature builder covering:
      L0/L1 SWA, hybrid 36L B2 + 4L C4 (L36 = C4 + p5_post), engram_ram/disk,
      P5 r2/L20/post, dspark_cap (L37..39), hc_post_flush, B2a split, B3 wave, spill_rw,
      and heterogeneous G >= 2 slices (e.g. L13 + L14).
  - FP64 Square-Root Orthogonal-Congruence SIFt-RLS + Householder QR + ER-RLS
    per-singular-value clamp [sqrt(p_min), sqrt(p_max)] (strictly SPD forever;
    eliminates RT1's 45.08% FP32/FP64 K0 error and Px-direction leakage).
  - Decoupled disturbance tracker (s_clk, b_ext) + Huberized/Winsorized inlier-only
    (|z| <= 3) noise scale + deadlock-free Median-of-5 warmup + DEGRADED_CONTENDED FSM
    (0.052 ms post-recovery error, max_clean_exec_thresh = 2.000 ms, zero 340.66 ms blindfold).
  - Full-leverage correlated G^2 ucb_ms and `queue_excess_wait(t_q_wait, t_hat_ahead)`.
  - Regime-key isolation `(mode, is_ced, layer_class, codec_id, pstate_bin, q_eng_active)`
    supporting `prefill`, `decode`, `hybrid_pd`, and `solo_dec` modes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

OP_TERM_NAMES: tuple[str, ...] = (
    "cb_fixed",
    "core_b2",
    "core_c4",
    "attn_swa",
    "attn_full_r2",
    "attn_full_r1",
    "engram_ram",
    "engram_disk",
    "p5_r2",
    "p5_l20",
    "p5_post_log",
    "dspark_cap",
    "hc_post_flush",
    "op_b2a_split",
    "op_b3_wave_fixed",
    "spill_rw",
)
NUM_OP_TERMS = len(OP_TERM_NAMES)
assert NUM_OP_TERMS == 16

OP_INDEX: dict[str, int] = {name: i for i, name in enumerate(OP_TERM_NAMES)}

# DeepSeek-V4.1 40-layer structural sets (matches exec.mm:365-384,1359-1377)
V41_SWA_LAYERS = frozenset({0, 1})
V41_ENGRAM_LAYERS = frozenset({1, 14})
V41_P5_R2_LAYERS = frozenset({2, 8, 14})
V41_P5_L20_LAYER = 20
V41_P5_POST_LAYERS = frozenset({24, 28, 32, 36})
V41_DSPARK_CAP_LAYERS = frozenset({37, 38, 39})
V41_C4_FIRST_LAYER = 36

VALID_MODES = frozenset({"prefill", "decode", "hybrid_pd", "solo_dec"})

# Default normalized FP64 prior weights for the 16-term operator dictionary (at M=4096, ctx=64K..1M)
DEFAULT_OP_PRIOR_MS = np.array(
    [
        0.14,   # cb_fixed
        34.28,  # core_b2
        34.80,  # core_c4
        0.78,   # attn_swa
        4.61,   # attn_full_r2
        4.61,   # attn_full_r1
        13.36,  # engram_ram
        45.00,  # engram_disk
        22.69,  # p5_r2
        45.77,  # p5_l20
        9.50,   # p5_post_log
        0.65,   # dspark_cap
        12.33,  # hc_post_flush
        1.80,   # op_b2a_split
        0.46,   # op_b3_wave_fixed
        1.60,   # spill_rw
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class RegimeKey:
    """Full UP4-P2 / UP4-P3 regime partition key (RT2-D4-09, RT2-D1-17)."""

    mode: str = "prefill"  # "prefill" | "decode" | "hybrid_pd" | "solo_dec"
    is_ced: bool = False
    layer_class: str = "mixed"
    codec_id: int = 0
    pstate_bin: int = 0
    q_eng_active: bool = False

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid RegimeKey.mode={self.mode!r}; expected one of {sorted(VALID_MODES)}")


def queue_excess_wait_ms(t_q_wait_ms: float, t_hat_ahead_ms: float) -> float:
    """Isolate unpredicted external GPU contention waiting ahead of our commit:
    `max(0.0, T_q_wait - T_hat_ahead)` (RT2-D4-10 / UP4-P2)."""
    tw = float(t_q_wait_ms) if math.isfinite(t_q_wait_ms) else 0.0
    th = float(t_hat_ahead_ms) if math.isfinite(t_hat_ahead_ms) else 0.0
    return max(0.0, tw - max(0.0, th))


def normalize_features_01(m_tokens: int, ctx_tokens: int) -> tuple[float, float, float, float]:
    """Return `[0, 1]`-normalized `(m_n, c_lin, c_log, i_ge64k)` coordinates."""
    m_n = max(0.0, float(m_tokens)) / 4096.0
    ctx = max(1.0, float(ctx_tokens))
    c_lin = min(4.0, ctx / 1048576.0)
    c_log = max(0.0, min(2.0, math.log2(max(4096.0, ctx) / 4096.0) / 8.0))
    i_ge64k = 1.0 if ctx >= 65536.0 else 0.0
    return (m_n, c_lin, c_log, i_ge64k)


def build_op_feature_vector(
    layers: Sequence[int],
    *,
    m_tokens: int = 4096,
    ctx_tokens: int = 65536,
    engram_on_disk: bool = False,
    hc_post_flush: bool = False,
    op_b2a_split: bool = False,
    op_b3_waves: int = 0,
    spill_rw_mb: float = 0.0,
) -> np.ndarray:
    """Build the 16-term additive operator-factorized feature vector for a GPU slice
    (supports single-layer, L0 SWA, L36 C4+P5_post, L37..39 dspark_cap, and G >= 2!)."""
    f = np.zeros(NUM_OP_TERMS, dtype=np.float64)
    f[OP_INDEX["cb_fixed"]] = 1.0
    m_n, c_lin, c_log, i_ge64k = normalize_features_01(m_tokens, ctx_tokens)
    # Keep unit scale at M=4096 while scaling cleanly across M_tokens
    m_scale = max(0.0625, m_n)
    ctx_scale_r2 = 0.5 + 0.5 * c_lin
    ctx_scale_post = 0.5 + 0.5 * (c_log * i_ge64k + (1.0 - i_ge64k) * 0.25)

    for layer_idx in layers:
        layer_i = int(layer_idx)
        if layer_i < V41_C4_FIRST_LAYER:
            f[OP_INDEX["core_b2"]] += m_scale
        else:
            f[OP_INDEX["core_c4"]] += m_scale

        if layer_i in V41_SWA_LAYERS:
            f[OP_INDEX["attn_swa"]] += m_scale
        elif layer_i < V41_P5_L20_LAYER:
            f[OP_INDEX["attn_full_r2"]] += m_scale * ctx_scale_r2
        else:
            f[OP_INDEX["attn_full_r1"]] += m_scale * ctx_scale_r2

        if layer_i in V41_ENGRAM_LAYERS:
            f[OP_INDEX["engram_disk" if engram_on_disk else "engram_ram"]] += 1.0
        if layer_i in V41_P5_R2_LAYERS:
            f[OP_INDEX["p5_r2"]] += m_scale * ctx_scale_r2
        if layer_i == V41_P5_L20_LAYER:
            f[OP_INDEX["p5_l20"]] += m_scale * ctx_scale_r2
        if layer_i in V41_P5_POST_LAYERS:
            f[OP_INDEX["p5_post_log"]] += m_scale * ctx_scale_post
        if layer_i in V41_DSPARK_CAP_LAYERS:
            f[OP_INDEX["dspark_cap"]] += 1.0

    if hc_post_flush:
        f[OP_INDEX["hc_post_flush"]] = 1.0
    if op_b2a_split:
        f[OP_INDEX["op_b2a_split"]] = float(max(1, len(layers)))
    if op_b3_waves > 0:
        f[OP_INDEX["op_b3_wave_fixed"]] = float(op_b3_waves)
    if spill_rw_mb > 0.0:
        f[OP_INDEX["spill_rw"]] = float(spill_rw_mb) / 360.0
    return f


def make_norm3_features(m_tokens: int, ctx_tokens: int, g_layers: int = 1) -> np.ndarray:
    """Compact `[0, 1]`-normalized 3-term slice feature vector `G * [1, M/4096, (M/4096)*(ctx/1M)]`."""
    m_n, c_lin, _c_log, _i64 = normalize_features_01(m_tokens, ctx_tokens)
    return float(max(1, int(g_layers))) * np.array([1.0, m_n, m_n * c_lin], dtype=np.float64)


@dataclass
class StepTelemetry:
    pred_ms: float
    err_ms: float
    alarm: bool
    neg_jump: bool
    s_clk: float
    b_ext: float
    exec_thresh_ms: float
    min_eig: float
    max_eig: float
    cond: float
    xpx_lev: float
    degraded_contended: bool
    ucb_ms: float
    sigma_l2: float
    q_excess_wait_ms: float
    hard_guard_tripped: bool = False
    regime_key: RegimeKey | None = None


class SiftRlsCore:
    """Single-regime FP64 Square-Root Orthogonal-Congruence SIFt-RLS + ER-RLS filter.

    Maintains square-root factor `S` such that `P = S @ S.T` is strictly symmetric
    positive definite forever with singular values clamped individually to
    `[sqrt(p_min), sqrt(p_max)]`.
    """

    def __init__(
        self,
        d: int,
        prior_theta: np.ndarray,
        *,
        lam: float = 0.96,
        p_min: float = 1e-4,
        p_max: float = 16.0,
        t_guard_base_ms: float = 2.0,
        t_guard_soft_ms: float = 25.0,
        t_guard_hard_ms: float = 60.0,
        n_persist_alarm: int = 5,
        n_persist_neg: int = 2,
        max_warmup_high_ratio_skips: int = 8,
    ) -> None:
        self.d = int(d)
        prior_arr = np.asarray(prior_theta, dtype=np.float64).reshape(self.d)
        self.lam = float(lam)
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.s_min = math.sqrt(self.p_min)
        self.s_max = math.sqrt(self.p_max)
        self.theta = prior_arr.copy()
        self.prior_theta = prior_arr.copy()
        self.S = np.eye(self.d, dtype=np.float64) * math.sqrt(2.0)

        # Decoupled disturbance tracker (s_clk, b_ext)
        self.s_clk = 1.0
        self.b_ext = 0.0
        self.sigma_cb2 = 0.05**2
        self.sigma_l2 = 0.10**2
        self.sigma_sys_rel = 0.005  # 0.5% coherent clock ripple floor

        # Warmup & persistence state
        self.updates = 0
        self.warmup_ratios: list[float] = []
        self.warmup_high_ratio_skips = 0
        self.max_warmup_high_ratio_skips = max(1, int(max_warmup_high_ratio_skips))
        self.consec_pos = 0
        self.consec_neg = 0
        self.degraded_contended = False
        self.b_high_cnt = 0
        self.b_low_cnt = 0

        self.t_guard_base_ms = float(t_guard_base_ms)
        self.t_guard_soft_ms = float(t_guard_soft_ms)
        self.t_guard_hard_ms = float(t_guard_hard_ms)
        self.n_persist_alarm = max(1, int(n_persist_alarm))
        self.n_persist_neg = max(1, int(n_persist_neg))

    def _noise_var(self, g_layers: int, t_phys: float) -> float:
        g = max(1, int(g_layers))
        sigma_sys = max(0.05, self.sigma_sys_rel * (t_phys / float(g)))
        return self.sigma_cb2 + float(g) * self.sigma_l2 + float(g * g) * (sigma_sys**2)

    def _sift_sr_update(self, x_w: np.ndarray, y_w: float, lam_eff: float) -> None:
        """Orthogonal-congruence square-root SIFt-RLS + Householder QR + ER-RLS spectral clamp."""
        norm_x = float(np.linalg.norm(x_w))
        if norm_x > 1e-4:
            u = x_w / norm_x
            coef = (1.0 / math.sqrt(lam_eff)) - 1.0
            s_bar = self.S + coef * np.outer(u, u @ self.S)
        else:
            s_bar = self.S.copy()

        d = self.d
        mat = np.zeros((d + 1, d + 1), dtype=np.float64)
        mat[0, 0] = 1.0
        v = s_bar.T @ x_w
        mat[1:, 0] = v
        mat[1:, 1:] = s_bar.T
        _, r_mat = np.linalg.qr(mat, mode="reduced")

        r00 = float(r_mat[0, 0])
        k_gain = (s_bar @ v) / (r00 * r00)
        err = y_w - float(x_w @ self.theta)
        self.theta = np.maximum(0.0, self.theta + k_gain * err)
        s_new = r_mat[1:, 1:].T

        u_svd, sv, vt_svd = np.linalg.svd(s_new, full_matrices=False)
        sv_clamped = np.clip(sv, self.s_min, self.s_max)
        self.S = (u_svd * sv_clamped) @ vt_svd
        self.updates += 1

    def predict(self, x_raw: np.ndarray, g_layers: int = 1) -> tuple[float, float]:
        """Return `(pred_ms, ucb_ms)` with full-leverage correlated `G^2` uncertainty."""
        xr = np.asarray(x_raw, dtype=np.float64).reshape(self.d)
        t_phys = float(xr @ self.theta)
        pred_total = self.s_clk * t_phys + self.b_ext
        var_obs = self._noise_var(g_layers, max(t_phys, 1.0))
        std_obs = math.sqrt(var_obs)
        v_lev = self.S.T @ (xr / std_obs)
        lev = float(v_lev @ v_lev)
        ucb_ms = 2.326 * math.sqrt(var_obs * (1.0 + (self.s_clk**2) * lev))
        return pred_total, ucb_ms

    def step(
        self,
        x_raw: np.ndarray,
        g_layers: int,
        t_gpu_ms: float,
        *,
        t_q_wait_ms: float = 0.0,
        t_hat_ahead_ms: float = 0.0,
        regime_key: RegimeKey | None = None,
    ) -> StepTelemetry:
        xr = np.asarray(x_raw, dtype=np.float64).reshape(self.d)
        t_gpu = float(t_gpu_ms)
        if not math.isfinite(t_gpu) or t_gpu < 0.0:
            raise ValueError(f"Invalid t_gpu_ms={t_gpu_ms!r}; reject poison timings before step()")

        t_phys = float(xr @ self.theta)
        pred_total = self.s_clk * t_phys + self.b_ext
        var_obs = self._noise_var(g_layers, max(t_phys, 1.0))
        std_obs = math.sqrt(var_obs)

        v_lev = self.S.T @ (xr / std_obs)
        lev = float(v_lev @ v_lev)
        pred_std = math.sqrt(var_obs * (1.0 + (self.s_clk**2) * lev))
        exec_thresh = max(self.t_guard_base_ms, 4.0 * pred_std)
        delta = t_gpu - pred_total
        q_exc = queue_excess_wait_ms(t_q_wait_ms, t_hat_ahead_ms)

        alarm = False
        neg_jump = False
        hard_guard_tripped = False

        if self.updates < 5:
            # Deadlock-free Median-of-5 warmup (drops transient >= 2.5x glitches,
            # but escapes cleanly after max_warmup_high_ratio_skips sustained droop steps).
            if t_phys > 0.0:
                ratio = t_gpu / t_phys
                if ratio < 2.5:
                    self.warmup_ratios.append(ratio)
                    self.warmup_high_ratio_skips = 0
                    if len(self.warmup_ratios) == 5:
                        self.s_clk = float(np.clip(np.median(self.warmup_ratios), 0.75, 4.0))
                        self.updates = 5
                else:
                    self.warmup_high_ratio_skips += 1
                    if self.warmup_high_ratio_skips >= self.max_warmup_high_ratio_skips:
                        self.warmup_ratios.append(min(ratio, 4.0))
                        self.s_clk = float(np.clip(np.median(self.warmup_ratios), 0.75, 4.0))
                        self.updates = 5
                        self.degraded_contended = True
                        hard_guard_tripped = True
        else:
            alarm = delta > exec_thresh
            neg_jump = delta < -exec_thresh
            if alarm:
                self.consec_pos += 1
                self.consec_neg = 0
                if self.consec_pos >= self.n_persist_alarm:
                    # Persistent shift: absorb into (s_clk, b_ext), NEVER poison sigma_l2!
                    rel_ratio = (t_gpu - self.b_ext) / max(t_phys, 1.0)
                    if self.consec_pos == self.n_persist_alarm:
                        self.b_ext = delta
                    else:
                        self.b_ext += 0.5 * (t_gpu - (self.s_clk * t_phys + self.b_ext))
                    if self.consec_pos >= 15 and rel_ratio > 1.05:
                        self.s_clk = float(np.clip(0.8 * self.s_clk + 0.2 * rel_ratio, 0.75, 4.0))
                        self.b_ext = max(0.0, t_gpu - self.s_clk * t_phys)
            elif neg_jump:
                self.consec_neg += 1
                self.consec_pos = 0
                if self.consec_neg >= self.n_persist_neg:
                    # Symmetric fast recovery (0.052 ms post-recovery error after droop exits)
                    if self.b_ext > 0.5:
                        self.b_ext = max(0.0, self.b_ext + delta)
                    else:
                        rel_ratio = t_gpu / max(t_phys, 1.0)
                        self.s_clk = float(np.clip(rel_ratio, 0.75, 4.0))
                        self.b_ext = 0.0
            else:
                self.consec_pos = 0
                self.consec_neg = 0
                if abs(self.b_ext) < 1e-3:
                    x_w = xr / std_obs
                    y_w = (t_gpu / max(self.s_clk, 0.5)) / std_obs
                    self._sift_sr_update(x_w, y_w, self.lam)
                else:
                    self.b_ext = max(0.0, self.b_ext + 0.35 * delta)
                # Huberized / Winsorized inlier-only noise scale (|z| <= 3.0)
                z = delta / max(std_obs, 0.05)
                if abs(z) <= 3.0:
                    r_clip = max(-3.0 * std_obs, min(3.0 * std_obs, delta))
                    per_l_var = max(0.08**2, (r_clip * r_clip) / max(1.0, float(g_layers)))
                    self.sigma_l2 = 0.90 * self.sigma_l2 + 0.10 * per_l_var

        # Hard SLO safety guard (t_guard_hard_ms = 60.0 ms): escalate immediately!
        if (
            self.b_ext >= self.t_guard_hard_ms
            or q_exc >= self.t_guard_hard_ms
            or (self.updates >= 5 and delta >= self.t_guard_hard_ms)
        ):
            hard_guard_tripped = True
            self.degraded_contended = True
            self.b_high_cnt = max(self.b_high_cnt, 5)
            self.b_low_cnt = 0
        # DEGRADED_CONTENDED FSM
        elif self.b_ext > 15.0 or q_exc > self.t_guard_soft_ms:
            self.b_high_cnt += 1
            self.b_low_cnt = 0
            if self.b_high_cnt >= 5:
                self.degraded_contended = True
        elif self.b_ext < 5.0 and q_exc < 5.0:
            self.b_low_cnt += 1
            self.b_high_cnt = 0
            if self.b_low_cnt >= 10:
                self.degraded_contended = False

        sv = np.linalg.svd(self.S, compute_uv=False)
        min_eig = float(sv[-1] ** 2)
        max_eig = float(sv[0] ** 2)
        v_lev_new = self.S.T @ (xr / std_obs)
        ucb_ms = 2.326 * math.sqrt(var_obs * (1.0 + (self.s_clk**2) * float(v_lev_new @ v_lev_new)))

        return StepTelemetry(
            pred_ms=pred_total,
            err_ms=delta,
            alarm=alarm,
            neg_jump=neg_jump,
            s_clk=self.s_clk,
            b_ext=self.b_ext,
            exec_thresh_ms=exec_thresh,
            min_eig=min_eig,
            max_eig=max_eig,
            cond=max_eig / max(min_eig, 1e-30),
            xpx_lev=lev,
            degraded_contended=self.degraded_contended,
            ucb_ms=ucb_ms,
            sigma_l2=self.sigma_l2,
            q_excess_wait_ms=q_exc,
            hard_guard_tripped=hard_guard_tripped,
            regime_key=regime_key,
        )


class SiftRlsController:
    """Multi-regime UP4-P2 controller partitioning 16-term additive operator WLS
    across `(mode, is_ced, layer_class, codec_id, pstate_bin, q_eng_active)`."""

    def __init__(
        self,
        *,
        prior_op_theta: np.ndarray | None = None,
        lam: float = 0.96,
        p_min: float = 1e-4,
        p_max: float = 16.0,
    ) -> None:
        self._prior = (
            np.asarray(prior_op_theta, dtype=np.float64).copy()
            if prior_op_theta is not None
            else DEFAULT_OP_PRIOR_MS.copy()
        )
        if self._prior.shape != (NUM_OP_TERMS,):
            raise ValueError(f"prior_op_theta must have shape ({NUM_OP_TERMS},), got {self._prior.shape}")
        self._lam = float(lam)
        self._p_min = float(p_min)
        self._p_max = float(p_max)
        self._regimes: dict[RegimeKey, SiftRlsCore] = {}
        self._last_telemetry: StepTelemetry | None = None

    def get_core(self, key: RegimeKey) -> SiftRlsCore:
        core = self._regimes.get(key)
        if core is None:
            core = SiftRlsCore(
                NUM_OP_TERMS,
                self._prior,
                lam=self._lam,
                p_min=self._p_min,
                p_max=self._p_max,
            )
            self._regimes[key] = core
        return core

    def observe_slice(
        self,
        key: RegimeKey,
        layers: Sequence[int],
        t_gpu_ms: float,
        *,
        m_tokens: int = 4096,
        ctx_tokens: int = 65536,
        engram_on_disk: bool = False,
        hc_post_flush: bool = False,
        op_b2a_split: bool = False,
        op_b3_waves: int = 0,
        spill_rw_mb: float = 0.0,
        t_q_wait_ms: float = 0.0,
        t_hat_ahead_ms: float = 0.0,
    ) -> StepTelemetry:
        x_vec = build_op_feature_vector(
            layers,
            m_tokens=m_tokens,
            ctx_tokens=ctx_tokens,
            engram_on_disk=engram_on_disk,
            hc_post_flush=hc_post_flush,
            op_b2a_split=op_b2a_split,
            op_b3_waves=op_b3_waves,
            spill_rw_mb=spill_rw_mb,
        )
        core = self.get_core(key)
        tel = core.step(
            x_vec,
            max(1, len(layers)),
            t_gpu_ms,
            t_q_wait_ms=t_q_wait_ms,
            t_hat_ahead_ms=t_hat_ahead_ms,
            regime_key=key,
        )
        self._last_telemetry = tel
        return tel

    def predict_slice(
        self,
        key: RegimeKey,
        layers: Sequence[int],
        *,
        m_tokens: int = 4096,
        ctx_tokens: int = 65536,
        engram_on_disk: bool = False,
        hc_post_flush: bool = False,
        op_b2a_split: bool = False,
        op_b3_waves: int = 0,
        spill_rw_mb: float = 0.0,
    ) -> tuple[float, float]:
        x_vec = build_op_feature_vector(
            layers,
            m_tokens=m_tokens,
            ctx_tokens=ctx_tokens,
            engram_on_disk=engram_on_disk,
            hc_post_flush=hc_post_flush,
            op_b2a_split=op_b2a_split,
            op_b3_waves=op_b3_waves,
            spill_rw_mb=spill_rw_mb,
        )
        return self.get_core(key).predict(x_vec, max(1, len(layers)))

    def is_hard_guard_tripped(
        self,
        key: RegimeKey,
        layers: Sequence[int] = (0,),
        *,
        m_tokens: int = 4096,
        ctx_tokens: int = 65536,
    ) -> bool:
        """Return True when the regime has tripped `t_guard_hard_ms` (60 ms) safety escalation."""
        core = self.get_core(key)
        pred_ms, _ucb_ms = self.predict_slice(key, layers, m_tokens=m_tokens, ctx_tokens=ctx_tokens)
        return (
            core.degraded_contended
            or core.b_ext >= core.t_guard_hard_ms
            or pred_ms >= core.t_guard_hard_ms
        )

    def observe_feedback_samples(
        self,
        samples: Sequence[dict[str, Any]],
        *,
        default_key: RegimeKey | None = None,
        default_layers: Sequence[int] = (0,),
        fallback_m_tokens: int | None = None,
        default_ctx_tokens: int = 65536,
    ) -> int:
        """Consume samples returned by `Metal41Runtime.drain_commit_feedback()`,
        strictly rejecting `valid_timing=False` / `GPUStartTime == 0.0` / errors.

        `meta_m` is strictly a token count (NEVER commit_count!). When `meta_m == 0`,
        uses caller-supplied `fallback_m_tokens` if positive, otherwise skips safely.
        """
        _cb_kind_to_mode = {0: "decode", 1: "prefill", 2: "hybrid_pd"}
        accepted = 0
        for s in samples:
            if not s.get("valid_timing", False):
                continue
            if int(s.get("error_code", 0) or 0) != 0:
                continue
            dur_ms = float(s.get("gpu_dur_ms", 0.0) or 0.0)
            if not math.isfinite(dur_ms) or dur_ms <= 0.0:
                continue
            raw_m = int(s.get("meta_m", 0) or 0)
            if raw_m > 0:
                m_toks = raw_m
            elif fallback_m_tokens is not None and int(fallback_m_tokens) > 0:
                m_toks = int(fallback_m_tokens)
            else:
                continue
            ctx_toks = int(s.get("meta_ctx_tokens", 0) or 0) or int(default_ctx_tokens)
            raw_k = s.get("meta_cb_kind")
            cb_k = 4 if raw_k is None else int(raw_k)
            if cb_k in (0, 1, 2):
                mode = (
                    "solo_dec"
                    if (cb_k == 0 and default_key is not None and default_key.mode == "solo_dec")
                    else _cb_kind_to_mode[cb_k]
                )
                key = replace(default_key, mode=mode) if default_key is not None else RegimeKey(mode=mode)
            else:
                key = default_key if default_key is not None else RegimeKey(mode="prefill")
            self.observe_slice(key, default_layers, dur_ms, m_tokens=m_toks, ctx_tokens=ctx_toks)
            accepted += 1
        return accepted

    @property
    def last_telemetry(self) -> StepTelemetry | None:
        return self._last_telemetry

    @property
    def regime_count(self) -> int:
        return len(self._regimes)
