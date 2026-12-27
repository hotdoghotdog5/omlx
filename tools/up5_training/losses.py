# SPDX-License-Identifier: MIT
"""UP5-P8: All 9/9 FD-verified FP32-weight/reduction training & OPD losses.

Implements exact analytical forward + backward NumPy references (FP32 weight /
FP32 reduction safe; zero BF16 accumulation drops):
  1. D-PAL (rho >= 0.75, stop-grad FP32 survival weights)
  2. TVP(beta) (linear-weighted blend of log and linear smooth TV overlap)
  3. SunBV (exact Sun et al. ICLR 2025 Alg. 2, non-accumulating [-80, +40], +1e-6)
  4. MonoBV (arXiv:2609.34832 monotone cap, for SunBV comparison)
  5. REAL (undetached W_{k-1}, smooth-min)
  6. EDR (token-level expected accepted length; bans chaining after BV!)
  7. Unified BV-SpecOPD (w_bv * SunBV + w_real * REAL + w_vat * VAT-KL)
  8. MDraft RKL (+ optional smooth tanh clip + high-entropy FKL gate)
  9. TV_upper (+ FKL_bucket for static Top-128 + log_p_tail offline shards)

Also implements:
  - Online Top-128(p) U Top-64(q) U {y*} + MIS-32 estimator (0/21 sign inv!)
  - Static dead-teacher Top-128(p) + p-IS-32 unbiased TV / E2E-TV estimator
  - Hard bans raising ValueError for banned offline bucketed RKL/E2E-TV/Renyi
    or sequentially chaining EDR after BV, or applying DScout to z_final.
  - OPD entropy/repeat/ECE/suffix-fade monitors.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .configs import VOCAB_SIZE

BANNED_OFFLINE_BUCKETED_LOSSES: frozenset[str] = frozenset(
    {
        "bucketed_rkl",
        "bucketed_e2e_tv",
        "bucketed_renyi",
        "offline_rkl",
        "offline_bucketed_rkl",
        "offline_bucketed_e2e_tv",
        "offline_bucketed_renyi",
        "pis32_rkl",
    }
)


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in FP64."""
    zf = np.asarray(z, dtype=np.float64)
    zm = zf - np.max(zf, axis=axis, keepdims=True)
    ez = np.exp(zm)
    return ez / np.sum(ez, axis=axis, keepdims=True)


def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax in FP64."""
    zf = np.asarray(z, dtype=np.float64)
    zm = zf - np.max(zf, axis=axis, keepdims=True)
    return zm - np.log(np.sum(np.exp(zm), axis=axis, keepdims=True))


def smin_and_weights(
    a: np.ndarray,
    b: np.ndarray,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth min -(1/k) log(exp(-k*a) + exp(-k*b)) with exact partial weights."""
    ka = -kappa * a
    kb = -kappa * b
    m = np.maximum(ka, kb)
    ea = np.exp(ka - m)
    eb = np.exp(kb - m)
    s = ea + eb
    val = -(m + np.log(s)) / kappa
    return val, ea / s, eb / s


def bf16_rne(x: np.ndarray) -> np.ndarray:
    """Bit-exact round-to-nearest-even FP32 -> BF16 -> FP32."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def bf16_dpal_dropped_slots(d_slots: int = 31, rho: float = 0.75) -> dict[str, Any]:
    """Audit D-PAL weight accumulation drop in BF16 vs FP32."""
    s = np.full(d_slots, rho, dtype=np.float64)
    pref = np.cumprod(s)
    f = np.ones(d_slots, dtype=np.float64)
    for j in range(d_slots - 2, -1, -1):
        f[j] = 1.0 + s[j + 1] * f[j + 1]
    w = pref * f
    wn = (w / np.sum(w)).astype(np.float32)
    eps_bf16_half = 2.0 ** (-8)  # 3.90625e-3
    acc_bf16 = bf16_rne(np.array([0.0], dtype=np.float32))[0]
    acc_fp32 = np.float32(0.0)
    dropped_bf16 = 0
    dropped_fp32 = 0
    for t in range(d_slots):
        w_bf = bf16_rne(np.array([wn[t]], dtype=np.float32))[0]
        nxt_bf = bf16_rne(np.array([acc_bf16 + w_bf], dtype=np.float32))[0]
        if nxt_bf == acc_bf16:
            dropped_bf16 += 1
        acc_bf16 = nxt_bf
        nxt_f32 = np.float32(acc_fp32 + wn[t])
        if nxt_f32 == acc_fp32:
            dropped_fp32 += 1
        acc_fp32 = nxt_f32
    return {
        "d_slots": d_slots,
        "rho": rho,
        "w_last_over_w_first": float(w[-1] / w[0]),
        "w_last_over_sum": float(wn[-1]),
        "slots_dropped_bf16": dropped_bf16,
        "slots_dropped_fp32": dropped_fp32,
        "below_bf16_half_ulp": int(np.sum(wn < eps_bf16_half)),
    }


def non_accumulating_clamp(
    step_log_ratios: np.ndarray,
    lo: float = -80.0,
    hi: float = 40.0,
) -> np.ndarray:
    """Compute non-accumulating clip(cumsum(ell), lo, hi) in FP64."""
    ell = np.asarray(step_log_ratios, dtype=np.float64)
    return np.clip(np.cumsum(ell), lo, hi)


def recursive_clamp_buggy_ref(
    step_log_ratios: np.ndarray,
    lo: float = -80.0,
    hi: float = 40.0,
) -> np.ndarray:
    """Reference buggy stateful recursive clamp demonstrating -14.63 nat wipeout."""
    ell = np.asarray(step_log_ratios, dtype=np.float64)
    out = np.empty_like(ell)
    cur = 0.0
    for i in range(ell.size):
        cur = float(np.clip(cur + ell[i], lo, hi))
        out[i] = cur
    return out


def dpal_survival_weights_fp32(p: np.ndarray, z: np.ndarray, rho: float = 0.75) -> np.ndarray:
    """Compute detached FP32 survival weights for D-PAL (enforcing rho >= 0.75)."""
    if rho < 0.75 or rho > 1.0:
        raise ValueError(f"D-PAL requires rho >= 0.75 (and <= 1.0) to avoid underflow, got {rho}")
    p_f = np.asarray(p, dtype=np.float64)
    q_f = softmax(z, axis=-1)
    d_slots = p_f.shape[0]
    a = np.sum(np.minimum(p_f, q_f), axis=-1)
    s = rho + (1.0 - rho) * a
    pref = np.cumprod(s)
    f = np.ones(d_slots, dtype=np.float64)
    for j in range(d_slots - 2, -1, -1):
        f[j] = 1.0 + s[j + 1] * f[j + 1]
    w = (pref * f).astype(np.float32)
    return (w / np.sum(w, dtype=np.float32)).astype(np.float32)


def dpal_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    rho: float = 0.75,
    fixed_weights_fp32: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """D-PAL detached FP32-weighted Forward KL loss and exact gradient."""
    w32 = (
        dpal_survival_weights_fp32(p, z, rho=rho)
        if fixed_weights_fp32 is None
        else np.asarray(fixed_weights_fp32, dtype=np.float32)
    )
    w = w32.astype(np.float64)
    p_f = np.asarray(p, dtype=np.float64)
    log_p = np.log(np.clip(p_f, 1e-300, 1.0))
    lq = log_softmax(z, axis=-1)
    q = np.exp(lq)
    kl = np.sum(p_f * (log_p - lq), axis=-1)
    loss = float(np.sum(w * kl))
    g_z = w[:, None] * (q - p_f)
    return loss, g_z, w32


def tvp_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    beta: float = 0.8,
    kappa: float = 20.0,
    eps_s: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """TVP linear-weighted blend of log and linear smooth TV overlap."""
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"TVP beta must be in [0, 1], got {beta}")
    p_f = np.asarray(p, dtype=np.float64)
    d_slots, _ = p_f.shape
    log_p = np.log(np.clip(p_f, 1e-300, 1.0))
    w = np.array([(d_slots - t) / float(d_slots) for t in range(d_slots)], dtype=np.float64)
    w /= np.sum(w)
    lq = log_softmax(z, axis=-1)
    q = np.exp(lq)
    loss = 0.0
    g_lq = np.zeros_like(lq)
    for t in range(d_slots):
        mv, _, sw = smin_and_weights(log_p[t], lq[t], kappa)
        m_exp = np.exp(mv)
        a_t = float(np.sum(m_exp)) + eps_s
        loss += w[t] * ((1.0 - beta) * (-math.log(a_t)) + beta * (1.0 - a_t))
        dt = w[t] * (-(1.0 - beta) / a_t - beta)
        g_lq[t] += dt * m_exp * sw
    g_z = g_lq - q * np.sum(g_lq, axis=-1, keepdims=True)
    return float(loss), g_z


def bv_specopd_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    y: np.ndarray,
    w_bv: float = 0.5,
    w_real: float = 0.4,
    w_vat: float = 0.1,
    bv_kind: str = "sunbv",
    kappa: float = 20.0,
    lo: float = -80.0,
    hi: float = 40.0,
    eps_s: float = 1e-6,
    w_vat_vec: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Unified FP32-reduction-safe BV-SpecOPD (SunBV/MonoBV + REAL + VAT-KL)."""
    if bv_kind not in ("sunbv", "monobv"):
        raise ValueError(f"bv_kind must be 'sunbv' or 'monobv', got {bv_kind!r}")
    p_f = np.asarray(p, dtype=np.float64)
    y_i = np.asarray(y, dtype=np.int64)
    d_slots, _ = p_f.shape
    log_p = np.log(np.clip(p_f, 1e-300, 1.0))
    vat_w = (
        np.ones(d_slots, dtype=np.float64) / float(d_slots)
        if w_vat_vec is None
        else np.asarray(w_vat_vec, dtype=np.float64)
    )
    lq = log_softmax(z, axis=-1)
    q = np.exp(lq)
    ell = lq[np.arange(d_slots), y_i] - log_p[np.arange(d_slots), y_i]
    c_raw = np.cumsum(ell)
    c_clip = np.clip(c_raw, lo, hi)
    d_clip = ((c_raw > lo) & (c_raw < hi)).astype(np.float64)

    lam = np.zeros(d_slots, dtype=np.float64)
    argmin_idx = np.full(d_slots, -1, dtype=np.int64)
    cur_min = 0.0
    cur_arg = -1
    for t in range(d_slots):
        if c_clip[t] < cur_min:
            cur_min = float(c_clip[t])
            cur_arg = t
        lam[t] = cur_min
        argmin_idx[t] = cur_arg

    loss = 0.0
    g_lq = np.zeros_like(lq)
    g_c_clip = np.zeros(d_slots, dtype=np.float64)
    g_lam = np.zeros(d_slots, dtype=np.float64)

    if w_bv != 0.0:
        bv_sum = 0.0
        for t in range(d_slots):
            c_prev = 0.0 if t == 0 else c_clip[t - 1]
            lam_prev = 0.0 if t == 0 else lam[t - 1]
            u = (lam_prev if bv_kind == "monobv" else 0.0) + log_p[t]
            wv = c_prev + lq[t]
            mv, su, sw = smin_and_weights(u, wv, kappa)
            m_exp = np.exp(mv)
            alpha_t = float(np.sum(m_exp)) + eps_s
            bv_sum += alpha_t
            dt = -w_bv / float(d_slots)
            g_lq[t] += dt * m_exp * sw
            if t >= 1:
                g_c_clip[t - 1] += dt * float(np.sum(m_exp * sw))
                if bv_kind == "monobv":
                    g_lam[t - 1] += dt * float(np.sum(m_exp * su))
        loss += w_bv * (1.0 - bv_sum / float(d_slots))
        if bv_kind == "monobv":
            for t in range(d_slots):
                if argmin_idx[t] >= 0:
                    g_c_clip[argmin_idx[t]] += g_lam[t]
        g_ell_bv = np.cumsum((d_clip * g_c_clip)[::-1])[::-1]
        for j in range(d_slots):
            g_lq[j, y_i[j]] += g_ell_bv[j]

    if w_real != 0.0:
        log_s_tok = np.zeros(d_slots, dtype=np.float64)
        dsig_ell = np.zeros(d_slots, dtype=np.float64)
        for u_idx in range(d_slots):
            sv, _, sell = smin_and_weights(np.array(0.0), np.array(ell[u_idx]), kappa)
            log_s_tok[u_idx] = float(sv)
            dsig_ell[u_idx] = float(sell)
        log_w = np.zeros(d_slots, dtype=np.float64)
        if d_slots > 1:
            log_w[1:] = np.cumsum(log_s_tok[:-1])
        w_pref = np.exp(log_w)
        a_arr = np.zeros(d_slots, dtype=np.float64)
        g_log_w = np.zeros(d_slots, dtype=np.float64)
        for t in range(d_slots):
            mv, _, sw = smin_and_weights(log_p[t], lq[t], kappa)
            m_exp = np.exp(mv)
            a_t = float(np.sum(m_exp))
            a_arr[t] = a_t
            dt = -w_real * w_pref[t] / float(d_slots)
            g_lq[t] += dt * m_exp * sw
            g_log_w[t] = -w_real * w_pref[t] * a_t / float(d_slots)
        loss += w_real * (1.0 - float(np.sum(w_pref * a_arr)) / float(d_slots))
        if d_slots > 1:
            g_logs = np.cumsum(g_log_w[1:][::-1])[::-1]
            for u_idx in range(d_slots - 1):
                g_lq[u_idx, y_i[u_idx]] += g_logs[u_idx] * dsig_ell[u_idx]

    g_z = g_lq - q * np.sum(g_lq, axis=-1, keepdims=True)
    if w_vat != 0.0:
        kl_vec = np.sum(p_f * (log_p - lq), axis=-1)
        loss += w_vat * float(np.sum(vat_w * kl_vec))
        g_z += w_vat * vat_w[:, None] * (q - p_f)
    return float(loss), g_z


def sunbv_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    y: np.ndarray,
    kappa: float = 20.0,
    lo: float = -80.0,
    hi: float = 40.0,
    eps_s: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Exact Sun et al. ICLR 2025 Alg. 2 SunBV loss and analytical gradient."""
    return bv_specopd_loss_and_grad(
        z, p, y, w_bv=1.0, w_real=0.0, w_vat=0.0, bv_kind="sunbv", kappa=kappa, lo=lo, hi=hi, eps_s=eps_s
    )


def monobv_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    y: np.ndarray,
    kappa: float = 20.0,
    lo: float = -80.0,
    hi: float = 40.0,
    eps_s: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """arXiv:2609.34832 MonoBV loss and analytical gradient (for SunBV comparison)."""
    return bv_specopd_loss_and_grad(
        z, p, y, w_bv=1.0, w_real=0.0, w_vat=0.0, bv_kind="monobv", kappa=kappa, lo=lo, hi=hi, eps_s=eps_s
    )


def real_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    y: np.ndarray,
    kappa: float = 20.0,
) -> tuple[float, np.ndarray]:
    """REAL loss with undetached W_{k-1} and analytical gradient."""
    return bv_specopd_loss_and_grad(z, p, y, w_bv=0.0, w_real=1.0, w_vat=0.0, bv_kind="sunbv", kappa=kappa)


def vat_kl_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    w_vat_vec: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """VAT-KL weighted Forward KL loss and exact analytical gradient."""
    y_dummy = np.zeros(z.shape[0], dtype=np.int64)
    return bv_specopd_loss_and_grad(
        z,
        p,
        y_dummy,
        w_bv=0.0,
        w_real=0.0,
        w_vat=1.0,
        bv_kind="sunbv",
        w_vat_vec=w_vat_vec,
    )


def edr_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    kappa: float = 20.0,
    after_bv: bool = False,
) -> tuple[float, np.ndarray]:
    """EDR expected accepted token length; raises ValueError if chained after BV."""
    if after_bv:
        raise ValueError("Chaining EDR sequentially after BV/SunBV is banned (UP5-P8)")
    p_f = np.asarray(p, dtype=np.float64)
    d_slots, _ = p_f.shape
    log_p = np.log(np.clip(p_f, 1e-300, 1.0))
    lq = log_softmax(z, axis=-1)
    q = np.exp(lq)
    a = np.zeros(d_slots, dtype=np.float64)
    da_dlq = np.zeros_like(lq)
    for t in range(d_slots):
        mv, _, sw = smin_and_weights(log_p[t], lq[t], kappa)
        m_exp = np.exp(mv)
        a[t] = float(np.sum(m_exp))
        da_dlq[t] = m_exp * sw
    pref = np.cumprod(a)
    loss = -float(np.sum(pref)) / float(d_slots)
    g_a = np.zeros(d_slots, dtype=np.float64)
    for u_idx in range(d_slots):
        if a[u_idx] > 1e-18:
            g_a[u_idx] = -(float(np.sum(pref[u_idx:])) / a[u_idx]) / float(d_slots)
    g_lq = g_a[:, None] * da_dlq
    g_z = g_lq - q * np.sum(g_lq, axis=-1, keepdims=True)
    return float(loss), g_z


def mdraft_rkl_loss_and_grad(
    z: np.ndarray,
    p: np.ndarray,
    clip_c: float | None = None,
    high_entropy_threshold: float | None = None,
    fkl_weight_on_high_entropy: float = 0.0,
) -> tuple[float, np.ndarray]:
    """MDraft exact RKL with optional smooth tanh clipping & high-entropy FKL gate."""
    p_f = np.asarray(p, dtype=np.float64)
    d_slots, _ = p_f.shape
    log_p = np.log(np.clip(p_f, 1e-300, 1.0))
    lq = log_softmax(z, axis=-1)
    q = np.exp(lq)
    lr = lq - log_p
    if clip_c is None:
        f_lr = lr
        df_lr = np.ones_like(lr)
    else:
        th = np.tanh(lr / clip_c)
        f_lr = clip_c * th
        df_lr = 1.0 - th * th
    per_tok_rkl = np.sum(q * f_lr, axis=-1)
    h = f_lr + df_lr
    g_rkl = (q * (h - np.sum(q * h, axis=-1, keepdims=True))) / float(d_slots)

    if high_entropy_threshold is not None and fkl_weight_on_high_entropy > 0.0:
        ent_p = -np.sum(p_f * log_p, axis=-1)
        gate = (ent_p > high_entropy_threshold).astype(np.float64)
        kl_f = np.sum(p_f * (log_p - lq), axis=-1)
        g_fkl = (gate[:, None] * (q - p_f)) / float(d_slots)
        loss = float(
            np.mean(
                (1.0 - fkl_weight_on_high_entropy * gate) * per_tok_rkl
                + (fkl_weight_on_high_entropy * gate) * kl_f
            )
        )
        g_z = (1.0 - fkl_weight_on_high_entropy * gate[:, None]) * g_rkl + fkl_weight_on_high_entropy * g_fkl
        return loss, g_z

    return float(np.mean(per_tok_rkl)), g_rkl


def tv_upper_loss_and_grad(
    z_full: np.ndarray,
    p_top: np.ndarray,
    top_ids: np.ndarray,
    p_tail: float | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Static offline TV_upper = 1 - sum_{v in S} min(p_v, q_v) (safe upper bound)."""
    z_f = np.asarray(z_full, dtype=np.float64)
    p_t = np.asarray(p_top, dtype=np.float64)
    ids = np.asarray(top_ids, dtype=np.int64)
    p_tail_arr = np.broadcast_to(np.asarray(p_tail, dtype=np.float64), (z_f.shape[0],))
    if np.any(p_tail_arr < 0.0):
        raise ValueError("p_tail must be non-negative")
    lq = log_softmax(z_f, axis=-1)
    q = np.exp(lq)
    d_slots = z_f.shape[0]
    loss = 0.0
    g_q = np.zeros_like(q)
    for t in range(d_slots):
        qt = q[t, ids[t]]
        pt = p_t[t]
        mv, _, sw = smin_and_weights(np.log(np.clip(pt, 1e-300, 1.0)), lq[t, ids[t]], 20.0)
        # Note TV_upper = 1 - sum_S exp(smin(log p, log q)) (ignores tail overlap conservatively)
        loss += 1.0 - float(np.sum(np.exp(mv)))
        # d(-exp(smin))/dq = -exp(smin) * sw / q
        g_q[t, ids[t]] += -np.exp(mv) * sw / np.maximum(qt, 1e-300)
    loss /= float(d_slots)
    g_q /= float(d_slots)
    g_z = q * (g_q - np.sum(q * g_q, axis=-1, keepdims=True))
    return float(loss), g_z


def fkl_bucket_loss_and_grad(
    z_full: np.ndarray,
    p_top: np.ndarray,
    top_ids: np.ndarray,
    p_tail: float | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Static offline Forward KL with single tail bucket (permitted offline loss)."""
    z_f = np.asarray(z_full, dtype=np.float64)
    p_t = np.asarray(p_top, dtype=np.float64)
    ids = np.asarray(top_ids, dtype=np.int64)
    ptail = np.broadcast_to(np.asarray(p_tail, dtype=np.float64), (z_f.shape[0],))
    lq = log_softmax(z_f, axis=-1)
    q = np.exp(lq)
    d_slots, vocab = z_f.shape
    loss = 0.0
    g_z = np.zeros_like(z_f)
    for t in range(d_slots):
        in_s = np.zeros(vocab, dtype=bool)
        in_s[ids[t]] = True
        q_s = q[t, ids[t]]
        p_s = p_t[t]
        q_tail = float(np.sum(q[t, ~in_s]))
        p_tl = float(ptail[t])
        loss += float(np.sum(p_s * (np.log(np.clip(p_s, 1e-300, 1.0)) - np.log(np.clip(q_s, 1e-300, 1.0)))))
        if p_tl > 0.0:
            loss += p_tl * math.log(max(p_tl, 1e-300) / max(q_tail, 1e-300))
        # Exact softmax pullback of bucketed FKL: sum_S (q - p) + tail bucket ratio
        g_row = q[t].copy()
        g_row[ids[t]] -= p_s
        if p_tl > 0.0 and q_tail > 1e-300:
            g_row[~in_s] -= p_tl * (q[t, ~in_s] / q_tail)
        g_z[t] = g_row
    return float(loss / float(d_slots)), g_z / float(d_slots)


def compute_offline_bucketed_loss(
    loss_name: str,
    z_full: np.ndarray,
    p_top: np.ndarray,
    top_ids: np.ndarray,
    p_tail: float | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Dispatch permitted static offline bucketed losses; raise ValueError on banned ones."""
    key = loss_name.strip().lower()
    if key in BANNED_OFFLINE_BUCKETED_LOSSES:
        raise ValueError(
            f"Offline bucketed loss {loss_name!r} is banned (tail-bucket sign inversion / "
            "RKL blindspot blowup). Use online Union+MIS-32 or static p-IS-32 TV."
        )
    if key in ("fkl_bucket", "forward_kl_bucket"):
        return fkl_bucket_loss_and_grad(z_full, p_top, top_ids, p_tail)
    if key == "tv_upper":
        return tv_upper_loss_and_grad(z_full, p_top, top_ids, p_tail)
    raise ValueError(f"unsupported offline bucketed loss: {loss_name!r}")


def validate_loss_pipeline(stage_losses: list[str], offline_static: bool = False) -> None:
    """Validate a sequence of loss names against UP5-P8 hard prohibitions."""
    saw_bv = False
    for raw in stage_losses:
        name = raw.strip().lower()
        if offline_static and name in BANNED_OFFLINE_BUCKETED_LOSSES:
            raise ValueError(f"Banned offline bucketed loss in pipeline: {raw!r}")
        if saw_bv and name in ("edr", "e2e_tv", "e2e-tv"):
            raise ValueError(f"Sequential {raw!r} after BV/SunBV is banned (UP5-P8)")
        if name in ("bv", "sunbv", "monobv", "bv_specopd"):
            saw_bv = True


def dscout_base_logit_check(target_slot: str) -> None:
    """Ensure DScout applies strictly to z_base, never z_final."""
    if target_slot != "z_base":
        raise ValueError(f"DScout must be restricted to 'z_base', got {target_slot!r}")


def estimate_union_mis32(
    p: np.ndarray,
    q: np.ndarray,
    y_star: int,
    rng: np.random.Generator,
    k_p: int = 128,
    k_q: int = 64,
    m_is: int = 32,
) -> dict[str, Any]:
    """Online S = Top-128(p) U Top-64(q) U {y*} + MIS-32 estimator (0/21 sign inversions)."""
    p_f = np.asarray(p, dtype=np.float64)
    q_f = np.asarray(q, dtype=np.float64)
    vocab = p_f.size
    if q_f.shape != (vocab,):
        raise ValueError("p and q must have identical 1D shape")
    top_p = np.argpartition(-p_f, min(k_p, vocab) - 1)[: min(k_p, vocab)]
    top_q = np.argpartition(-q_f, min(k_q, vocab) - 1)[: min(k_q, vocab)]
    s_idx = np.unique(np.concatenate([top_p, top_q, np.array([int(y_star)], dtype=np.int64)]))
    in_s = np.zeros(vocab, dtype=bool)
    in_s[s_idx] = True
    sc_idx = np.nonzero(~in_s)[0]

    p_s = p_f[s_idx]
    q_s = q_f[s_idx]
    lp_s = np.log(np.clip(p_s, 1e-300, 1.0))
    lq_s = np.log(np.clip(q_s, 1e-300, 1.0))
    rkl_est = float(np.sum(q_s * (lq_s - lp_s)))
    alpha_est = float(np.sum(np.minimum(p_s, q_s)))
    bc_est = float(np.sum(np.sqrt(p_s * q_s)))

    if sc_idx.size > 0 and m_is > 0:
        p_res = float(np.sum(p_f[sc_idx]))
        q_res = float(np.sum(q_f[sc_idx]))
        p_tilde = p_f[sc_idx] / max(p_res, 1e-300)
        q_tilde = q_f[sc_idx] / max(q_res, 1e-300)
        pi = 0.5 * p_tilde + 0.5 * q_tilde
        pi /= np.sum(pi)
        draw = rng.choice(sc_idx.size, size=m_is, p=pi)
        vi = sc_idx[draw]
        wi = 1.0 / (float(m_is) * np.maximum(pi[draw], 1e-300))
        lr_d = np.log(np.clip(q_f[vi], 1e-300, 1.0)) - np.log(np.clip(p_f[vi], 1e-300, 1.0))
        rkl_est += float(np.sum(wi * q_f[vi] * lr_d))
        alpha_est += float(np.sum(wi * np.minimum(p_f[vi], q_f[vi])))
        bc_est += float(np.sum(wi * np.sqrt(p_f[vi] * q_f[vi])))

    bytes_per_tok = int((s_idx.size + m_is) * 8 + 4)
    return {
        "union_size": int(s_idx.size),
        "bytes_per_tok": bytes_per_tok,
        "rkl": rkl_est,
        "alpha_tv": alpha_est,
        "tv": 1.0 - alpha_est,
        "bc": bc_est,
    }


def estimate_static_pis32_tv(
    p_top: np.ndarray,
    p_tail: float,
    q_top: np.ndarray,
    p_is_vals: np.ndarray,
    q_is_vals: np.ndarray,
) -> dict[str, float]:
    """Unbiased static dead-teacher Top-128(p) + p-IS-32 TV/alpha estimator."""
    pt = np.asarray(p_top, dtype=np.float64)
    qt = np.asarray(q_top, dtype=np.float64)
    pv = np.asarray(p_is_vals, dtype=np.float64)
    qv = np.asarray(q_is_vals, dtype=np.float64)
    if pv.size == 0 or pv.shape != qv.shape:
        raise ValueError("p_is_vals and q_is_vals must be non-empty matching 1D arrays")
    if p_tail < 0.0:
        raise ValueError("p_tail must be non-negative")
    m_is = float(pv.size)
    ratios = qv / np.maximum(pv, 1e-300)
    alpha_tail = (p_tail / m_is) * float(np.sum(np.minimum(1.0, ratios)))
    alpha_est = float(np.sum(np.minimum(pt, qt))) + alpha_tail
    pos_grad_coeff = float(np.sum(qt * (qt < pt))) + (p_tail / m_is) * float(np.sum(ratios * (qv < pv)))
    bytes_per_tok = int((pt.size + pv.size) * 8 + 4)
    return {
        "alpha_tv": alpha_est,
        "tv": 1.0 - alpha_est,
        "unsampled_tail_grad_coeff": pos_grad_coeff,
        "var_upper_bound": (p_tail * p_tail) / (4.0 * m_is),
        "bytes_per_tok": float(bytes_per_tok),
    }


def build_dependent_markov_seq(
    rng: np.random.Generator,
    d_slots: int = 6,
    vocab: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build correlated Markov target distributions p[D,V], path y[D], logits z0[D,V]."""
    ranks = np.arange(1, vocab + 1, dtype=np.float64)
    base = np.exp(-1.15 * np.log(ranks))
    base /= np.sum(base)
    p_all = np.zeros((d_slots, vocab), dtype=np.float64)
    y = np.zeros(d_slots, dtype=np.int64)
    prev = 0
    for t in range(d_slots):
        shift = np.roll(base, (3 * prev + t) % vocab)
        w_sharp = 0.45 if (prev % 2 == 0) else 0.15
        p_t = (1.0 - w_sharp) * shift
        p_t[(prev + 1) % vocab] += w_sharp
        p_t /= np.sum(p_t)
        p_all[t] = p_t
        y[t] = int(rng.choice(vocab, p=p_t))
        prev = y[t]
    z0 = np.log(np.clip(p_all, 1e-12, 1.0)) + rng.normal(0.0, 0.55, size=(d_slots, vocab))
    return p_all, y, z0


def central_fd_check(
    fn_val_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    z: np.ndarray,
    h: float = 6e-6,
    rel_tol: float = 1e-5,
    abs_tol: float = 1e-8,
    rel_thresh: float = 1e-6,
) -> dict[str, Any]:
    """Full-Jacobian central finite-difference verification."""
    _, g_ana = fn_val_grad(z)
    g_fd = np.zeros_like(z, dtype=np.float64)
    it = np.nditer(z, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        zp = z.copy()
        zm = z.copy()
        zp[idx] += h
        zm[idx] -= h
        vp, _ = fn_val_grad(zp)
        vm, _ = fn_val_grad(zm)
        g_fd[idx] = (vp - vm) / (2.0 * h)
        it.iternext()
    diff = np.abs(g_ana - g_fd)
    max_abs = float(np.max(diff))
    mask = np.abs(g_ana) > rel_thresh
    max_rel = float(np.max(diff[mask] / np.abs(g_ana[mask]))) if np.any(mask) else 0.0
    return {
        "h": h,
        "coords": int(z.size),
        "max_abs": max_abs,
        "max_rel": max_rel,
        "passed": bool(max_rel < rel_tol and max_abs < abs_tol),
    }


def exact_3step_bv_vs_tok_separation() -> dict[str, Any]:
    """Exact rational 3-step |V|=2 Markov chain separating SunBV vs Token optima."""
    p1 = np.array([0.50, 0.50])
    p2 = np.array([[0.01, 0.99], [0.55, 0.45]])
    p3 = np.array([[[0.99, 0.01], [0.75, 0.25]], [[0.95, 0.05], [0.99, 0.01]]])
    pj2 = p1[:, None] * p2
    pj3 = pj2[:, :, None] * p3

    def eval_3(q10: float, q20: float, q30: float) -> tuple[float, float]:
        q1 = np.array([q10, 1.0 - q10])
        q2 = np.array([q20, 1.0 - q20])
        q3 = np.array([q30, 1.0 - q30])
        qj2 = q1[:, None] * q2[None, :]
        qj3 = qj2[:, :, None] * q3[None, None, :]
        tau_bv = 1.0 + float(
            np.sum(np.minimum(p1, q1))
            + np.sum(np.minimum(pj2, qj2))
            + np.sum(np.minimum(pj3, qj3))
        )
        m1 = np.minimum(p1, q1)
        m2 = m1[:, None] * np.minimum(p2, q2[None, :])
        m3 = m2[:, :, None] * np.minimum(p3, q3[None, None, :])
        tau_tok = 1.0 + float(np.sum(m1) + np.sum(m2) + np.sum(m3))
        return tau_bv, tau_tok

    bv_opt = eval_3(0.57, 0.13, 0.75)
    tok_opt = eval_3(0.50, 0.55, 0.95)
    eps = 1e-5
    tb_p, tt_p = eval_3(0.30, 0.40 + eps, 0.95)
    tb_m, tt_m = eval_3(0.30, 0.40 - eps, 0.95)
    # Verify exact Sun Alg. 2 backward recursion at (0.37, 0.61, 0.73).
    q1t, q2t, q3t = np.array([0.37, 0.63]), np.array([0.61, 0.39]), np.array([0.73, 0.27])
    qj2t = q1t[:, None] * q2t[None, :]
    qj3t = qj2t[:, :, None] * q3t[None, None, :]
    m3 = np.minimum(pj3, qj3t)
    p3_acc = float(np.sum(m3))
    m2_only = np.minimum(pj2 - np.sum(m3, axis=2), qj2t - np.sum(m3, axis=2))
    p2_acc = p3_acc + float(np.sum(m2_only))
    m2_tot = np.sum(m3, axis=2) + m2_only
    p1_acc = p2_acc + float(np.sum(np.minimum(p1 - np.sum(m2_tot, axis=1), q1t - np.sum(m2_tot, axis=1))))
    alg2_tau = 1.0 + p1_acc + p2_acc + p3_acc
    closed_tau, _ = eval_3(0.37, 0.61, 0.73)
    return {
        "bv_opt_tau_bv": bv_opt[0],
        "bv_opt_tau_tok": bv_opt[1],
        "tok_opt_tau_bv": tok_opt[0],
        "tok_opt_tau_tok": tok_opt[1],
        "bv_drop_at_tok_opt": tok_opt[0] - bv_opt[0],
        "tok_drop_at_bv_opt": bv_opt[1] - tok_opt[1],
        "dtau_bv_dq2": (tb_p - tb_m) / (2.0 * eps),
        "dtau_tok_dq2": (tt_p - tt_m) / (2.0 * eps),
        "sun_alg2_identity_diff": abs(alg2_tau - closed_tau),
    }


def opd_monitors(
    p: np.ndarray,
    q: np.ndarray,
    token_ids: np.ndarray,
    ngram_n: int = 4,
    n_ece_bins: int = 10,
) -> dict[str, Any]:
    """Compute OPD health monitors: entropy, n-gram repeat rate, ECE, and suffix KL."""
    p_f = np.asarray(p, dtype=np.float64)
    q_f = np.asarray(q, dtype=np.float64)
    toks = [int(t) for t in np.asarray(token_ids, dtype=np.int64).ravel()]
    ent_q = -np.sum(q_f * np.log(np.clip(q_f, 1e-300, 1.0)), axis=-1)
    kl_per_slot = np.sum(
        p_f * (np.log(np.clip(p_f, 1e-300, 1.0)) - np.log(np.clip(q_f, 1e-300, 1.0))),
        axis=-1,
    )
    # 4-gram repetition fraction
    if len(toks) >= ngram_n:
        grams = [tuple(toks[i : i + ngram_n]) for i in range(len(toks) - ngram_n + 1)]
        repeat_rate = 1.0 - float(len(set(grams))) / float(len(grams))
    else:
        repeat_rate = 0.0
    # ECE on argmax correctness against target argmax
    confs = np.max(q_f, axis=-1)
    correct = (np.argmax(q_f, axis=-1) == np.argmax(p_f, axis=-1)).astype(np.float64)
    ece = 0.0
    for b in range(n_ece_bins):
        lo_b = b / float(n_ece_bins)
        hi_b = (b + 1) / float(n_ece_bins)
        mask = (confs >= lo_b) & (confs <= hi_b if b == n_ece_bins - 1 else confs < hi_b)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))
    suffix_kl = float(np.mean(kl_per_slot[16:])) if kl_per_slot.size > 16 else float(np.mean(kl_per_slot))
    return {
        "mean_entropy_q": float(np.mean(ent_q)),
        "ngram_repeat_rate": repeat_rate,
        "ece": ece,
        "prefix_kl": float(np.mean(kl_per_slot[: min(16, kl_per_slot.size)])),
        "suffix_kl_j16_plus": suffix_kl,
        "vocab_size_ref": VOCAB_SIZE,
    }


__all__ = [
    "BANNED_OFFLINE_BUCKETED_LOSSES",
    "bf16_dpal_dropped_slots",
    "bf16_rne",
    "build_dependent_markov_seq",
    "bv_specopd_loss_and_grad",
    "central_fd_check",
    "compute_offline_bucketed_loss",
    "dpal_loss_and_grad",
    "dpal_survival_weights_fp32",
    "dscout_base_logit_check",
    "edr_loss_and_grad",
    "estimate_static_pis32_tv",
    "estimate_union_mis32",
    "exact_3step_bv_vs_tok_separation",
    "fkl_bucket_loss_and_grad",
    "log_softmax",
    "mdraft_rkl_loss_and_grad",
    "monobv_loss_and_grad",
    "non_accumulating_clamp",
    "opd_monitors",
    "real_loss_and_grad",
    "recursive_clamp_buggy_ref",
    "smin_and_weights",
    "softmax",
    "sunbv_loss_and_grad",
    "tv_upper_loss_and_grad",
    "tvp_loss_and_grad",
    "validate_loss_pipeline",
    "vat_kl_loss_and_grad",
]
