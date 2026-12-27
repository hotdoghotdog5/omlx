# SPDX-License-Identifier: MIT
"""UP5-P7: Architecture initialization, router scaling, escape audit & roofline.

Implements:
- Exact correlated-expert router variance scaling s_3(rho_exp) = 1.5 * sqrt((1 + 5*rho)/(2 + 4*rho))
- Zero-centered gate.bias (ranking-invariant median shift, 128x-512x FP32 ULP gain)
- noaux_tc bias warm-calibration simulator
- Hybrid Top-K expert selection with MoE Lens empirical SE exclusion
- L36 E370-class B2_14S2 escape audit (b2_base shift & <= 1.0 MiB CSR gate)
- Expert Coactivation router loss + analytical gradient
- DSV41HiddenCorrection swiglu_limit=10.0 config check
- Dual-speed (118/90 TF/s) 25-point (B,W) roofline proving 4L x 80E beats 5L x 64E 25/25
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .configs import (
    B2_SCALE_MIN_DEFAULT,
    NON_ROUTED_PER_LAYER_PARAMS,
    PER_EXPERT_B2_BYTES,
    PER_EXPERT_PARAMS,
)

BLIND_ROUTE_SCALE_UNCORR = 1.5 / math.sqrt(2.0)  # 1.06066017...
W13_UINT24_ESCAPE_LIMIT = 1 << 24


def compute_s3_route_scale(rho_exp: float) -> float:
    """Return exact k=6 -> k=3 variance/RMS-matching route scale s_3(rho_exp)."""
    if not (0.0 <= rho_exp <= 1.0):
        raise ValueError(f"rho_exp must be in [0.0, 1.0], got {rho_exp}")
    return 1.5 * math.sqrt((1.0 + 5.0 * rho_exp) / (2.0 + 4.0 * rho_exp))


def compare_blind_1061_vs_s3(rho_exp: float) -> dict[str, float]:
    """Compare blind 1.061 scaling against exact correlated s_3(rho_exp)."""
    s3_exact = compute_s3_route_scale(rho_exp)
    mean_mag_shrink_pct = 100.0 * (BLIND_ROUTE_SCALE_UNCORR / 1.5 - 1.0)
    var_ratio_blind = ((BLIND_ROUTE_SCALE_UNCORR / 1.5) ** 2) * (
        (2.0 + 4.0 * rho_exp) / (1.0 + 5.0 * rho_exp)
    )
    rms_ratio_blind = math.sqrt(var_ratio_blind)
    return {
        "rho_exp": rho_exp,
        "s3_exact": s3_exact,
        "blind_1061": BLIND_ROUTE_SCALE_UNCORR,
        "mean_mag_shrink_if_1061_pct": mean_mag_shrink_pct,
        "var_ratio_if_blind_1061": var_ratio_blind,
        "rms_ratio_if_blind_1061": rms_ratio_blind,
    }


def compute_empirical_route_scale(
    routed_outputs: np.ndarray,
    target_k: int = 6,
    draft_k: int = 3,
    target_scale: float = 1.5,
) -> dict[str, float]:
    """Estimate empirical rho_exp, coherent mean energy, and residual var from [N, K, D] outputs."""
    arr = np.asarray(routed_outputs, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] < 2:
        raise ValueError("routed_outputs must have shape [N, K>=2, D]")
    if target_k <= 0 or draft_k <= 0:
        raise ValueError("target_k and draft_k must be positive")
    mean_vec = np.mean(arr, axis=(0, 1))  # [D]
    mu_sq = float(np.sum(mean_vec * mean_vec))
    centered = arr - mean_vec[None, None, :]
    k_eff = arr.shape[1]
    # Average pairwise dot product across distinct expert outputs per token.
    sum_all = np.sum(centered, axis=1)  # [N, D]
    sum_sq_all = float(np.mean(np.sum(sum_all * sum_all, axis=1)))
    sum_each_sq = float(np.mean(np.sum(centered * centered, axis=(1, 2))))
    pair_cov = (sum_sq_all - sum_each_sq) / (k_eff * (k_eff - 1))
    var_each = sum_each_sq / k_eff
    if var_each + mu_sq <= 1e-18:
        rho_exp = 0.0
        sigma_eps_sq = 0.0
    else:
        sigma_eps_sq = max(0.0, var_each - pair_cov)
        rho_exp = float(np.clip((mu_sq + pair_cov) / (mu_sq + var_each), 0.0, 1.0))
    # Generalized equal-weight k_target -> k_draft matching.
    num = rho_exp + (1.0 - rho_exp) / float(target_k)
    den = rho_exp + (1.0 - rho_exp) / float(draft_k)
    s_draft = target_scale * math.sqrt(num / den)
    return {
        "rho_exp": rho_exp,
        "mu_l2_sq": mu_sq,
        "sigma_eps_sq": sigma_eps_sq,
        "route_scale": s_draft,
    }


def zero_center_gate_bias(bias: np.ndarray) -> np.ndarray:
    """Subtract median(bias) in FP64 -> FP32 (ranking-invariant, improves FP32 ULP)."""
    b64 = np.asarray(bias, dtype=np.float64)
    if b64.ndim != 1 or b64.size == 0:
        raise ValueError("gate bias must be a non-empty 1D array")
    med = float(np.median(b64))
    return (b64 - med).astype(np.float32)


def fp32_ulp_improvement_report(raw_bias: np.ndarray) -> dict[str, float]:
    """Quantify FP32 ULP reduction from zero-centering a raw copied target gate.bias."""
    raw_f32 = np.asarray(raw_bias, dtype=np.float32)
    centered = zero_center_gate_bias(raw_f32)
    raw_mag = float(np.median(np.abs(raw_f32)))
    ctr_mag = max(float(np.median(np.abs(centered))), 1e-7)
    raw_ulp = float(np.spacing(np.float32(max(raw_mag, 1e-7))))
    ctr_ulp = float(np.spacing(np.float32(ctr_mag)))
    return {
        "raw_median_abs": raw_mag,
        "centered_median_abs": float(np.median(np.abs(centered))),
        "raw_ulp_fp32": raw_ulp,
        "centered_ulp_fp32": ctr_ulp,
        "ulp_improvement_x": raw_ulp / max(ctr_ulp, 1e-30),
    }


def simulate_noaux_tc_bias_warm_cal(
    gate_scores: np.ndarray,
    initial_bias: np.ndarray,
    topk: int = 3,
    n_steps: int = 200,
    gamma_update: float = 0.01,
    center_init: bool = True,
) -> dict[str, Any]:
    """Simulate noaux_tc auxiliary-free bias warm calibration on pure CPU."""
    scores = np.asarray(gate_scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("gate_scores must have shape [N_tokens, E]")
    n_tok, n_exp = scores.shape
    if not (1 <= topk <= n_exp):
        raise ValueError("topk must satisfy 1 <= topk <= E")
    bias = (
        zero_center_gate_bias(initial_bias).astype(np.float64)
        if center_init
        else np.asarray(initial_bias, dtype=np.float64).copy()
    )
    if bias.shape != (n_exp,):
        raise ValueError("initial_bias shape mismatch with gate_scores.shape[1]")
    target_load = float(topk) / float(n_exp)
    cv_history: list[float] = []
    counts = np.zeros(n_exp, dtype=np.int64)
    for _ in range(n_steps):
        biased = scores + bias[None, :]
        top_idx = np.argpartition(-biased, topk - 1, axis=1)[:, :topk]
        counts = np.bincount(top_idx.ravel(), minlength=n_exp)
        fracs = counts.astype(np.float64) / float(n_tok)
        mean_f = float(np.mean(fracs))
        cv = float(np.std(fracs) / max(mean_f, 1e-12))
        cv_history.append(cv)
        bias += gamma_update * np.sign(target_load - fracs)
        # Keep bias zero-centered to preserve FP32 ULP headroom.
        bias -= float(np.median(bias))
    cold_tokens = int(np.min(counts))
    return {
        "final_bias_fp32": bias.astype(np.float32),
        "initial_cv": cv_history[0],
        "final_cv": cv_history[-1],
        "cold_expert_tokens": cold_tokens,
        "load_balanced": bool(cv_history[-1] <= cv_history[0]),
    }


def select_hybrid_topk_experts(
    router_activity_scores: np.ndarray,
    n_select: int,
    outlier_expert_ids: tuple[int, ...] = (),
    super_expert_ids: tuple[int, ...] = (),
    is_late_layer: bool = False,
) -> dict[str, Any]:
    """Hybrid Top-K expert init with MoE Lens SE exclusion on late layers.

    Late layers exclude Outlier Experts (such as L36 E370-class diffuse scale
    outliers) and do NOT blindly reserve Massive-Activation Super Experts
    (MA-only SE rule; rejects the false 99.87% deletion claim).
    """
    scores = np.asarray(router_activity_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size < n_select or n_select <= 0:
        raise ValueError("invalid router_activity_scores or n_select")
    excluded = set(int(i) for i in outlier_expert_ids)
    # Only preserve super experts explicitly in non-late layers if supplied.
    must_keep = set() if is_late_layer else {int(i) for i in super_expert_ids if int(i) not in excluded}
    ranked = [int(i) for i in np.argsort(-scores, kind="stable") if int(i) not in excluded]
    selected: list[int] = sorted(must_keep)[:n_select]
    selected_set = set(selected)
    for eid in ranked:
        if len(selected) >= n_select:
            break
        if eid not in selected_set:
            selected.append(eid)
            selected_set.add(eid)
    if len(selected) != n_select:
        raise ValueError(
            f"cannot select {n_select} experts after excluding {len(excluded)} outlier experts"
        )
    return {
        "selected_expert_ids": np.array(selected, dtype=np.int64),
        "excluded_outliers": sorted(excluded),
        "kept_super_experts": sorted(must_keep & selected_set),
        "is_late_layer": is_late_layer,
    }


@dataclass(frozen=True)
class EscapeAuditReport:
    """Result of auditing B2_14S2 UE8M0 scale escapes for one MoE layer."""

    layer_idx: int
    b2_base: int
    b2_max: int
    total_scales: int
    escape_count: int
    escape_pct: float
    est_csr_mib: float
    max_row_escapes: int
    dominant_expert_id: int
    dominant_expert_escapes: int
    dominant_expert_share: float
    w13_uint24_overflow: bool
    passes_gate: bool
    recommended_b2_base: int
    recommended_pack_format: str


def audit_b2_14s2_escapes(
    ue8m0_scales: np.ndarray,
    layer_idx: int,
    b2_base: int = B2_SCALE_MIN_DEFAULT,
    max_csr_mib: float = 1.0,
    max_escape_pct: float = 0.1,
    csr_row_overhead_bytes: int = 11_520,
    projected_total_groups: int | None = None,
) -> EscapeAuditReport:
    """Audit UE8M0 scales [E, Rows, Groups] for B2_14S2 escapes & L36 E370 anomalies."""
    sc = np.asarray(ue8m0_scales, dtype=np.int32)
    if sc.ndim != 3:
        raise ValueError("ue8m0_scales must have shape [E, Rows, Groups]")
    b2_max = b2_base + 3
    esc_mask = (sc < b2_base) | (sc > b2_max)
    total = int(sc.size)
    esc_count = int(np.sum(esc_mask))
    esc_frac = float(esc_count) / float(max(total, 1))
    per_exp = np.sum(esc_mask, axis=(1, 2))
    dom_exp = int(np.argmax(per_exp))
    dom_esc = int(per_exp[dom_exp])
    dom_share = float(dom_esc) / float(esc_count) if esc_count > 0 else 0.0
    max_row_esc = int(np.max(np.sum(esc_mask, axis=2)))
    eff_total = int(projected_total_groups) if projected_total_groups is not None else total
    est_esc_total = esc_frac * float(eff_total)
    est_csr_mib = (est_esc_total * 4.0 + float(csr_row_overhead_bytes)) / float(1024**2)
    w13_ovf = (est_esc_total * (2.0 / 3.0)) >= float(W13_UINT24_ESCAPE_LIMIT)
    passes = (not w13_ovf) and (100.0 * esc_frac <= max_escape_pct) and (est_csr_mib <= max_csr_mib)

    # Search integer b2_base shift in [112..124] minimizing escapes.
    best_base = b2_base
    best_esc = esc_count
    if not passes:
        for cand_base in range(112, 125):
            cand_esc = int(np.sum((sc < cand_base) | (sc > cand_base + 3)))
            if cand_esc < best_esc:
                best_esc = cand_esc
                best_base = cand_base
    best_pct = 100.0 * float(best_esc) / float(max(total, 1))
    rec_fmt = "B2_14S2" if best_pct <= max_escape_pct else "C4"
    return EscapeAuditReport(
        layer_idx=layer_idx,
        b2_base=b2_base,
        b2_max=b2_max,
        total_scales=total,
        escape_count=esc_count,
        escape_pct=100.0 * esc_frac,
        est_csr_mib=est_csr_mib,
        max_row_escapes=max_row_esc,
        dominant_expert_id=dom_exp,
        dominant_expert_escapes=dom_esc,
        dominant_expert_share=dom_share,
        w13_uint24_overflow=w13_ovf,
        passes_gate=passes,
        recommended_b2_base=best_base,
        recommended_pack_format=rec_fmt,
    )


def expert_coactivation_loss_and_grad(
    router_logits: np.ndarray,
    pair_affinity: np.ndarray,
    temperature: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Compute Expert Coactivation router loss and exact gradient w.r.t. router_logits.

    Minimizes E_t[ sum_{i,j} p_{t,i} * C_{i,j} * p_{t,j} ] where C_{i,j} = 1 - A_{i,j}
    penalizes co-activating poorly aligned expert pairs so tokens cluster into
    larger BM32+ tiles on Apple Silicon NAX.
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    z = np.asarray(router_logits, dtype=np.float64)
    aff = np.asarray(pair_affinity, dtype=np.float64)
    if z.ndim != 2 or aff.ndim != 2 or aff.shape != (z.shape[1], z.shape[1]):
        raise ValueError("router_logits must be [N, E] and pair_affinity must be [E, E]")
    # Symmetrize cost matrix C = 1 - 0.5*(A + A^T).
    sym_aff = 0.5 * (aff + aff.T)
    cost = 1.0 - sym_aff
    scaled = z / temperature
    scaled -= np.max(scaled, axis=1, keepdims=True)
    ep = np.exp(scaled)
    p = ep / np.sum(ep, axis=1, keepdims=True)  # [N, E]
    pc = p @ cost  # [N, E]
    n_tok = float(z.shape[0])
    loss = float(np.sum(p * pc) / n_tok)
    # Exact gradient d/dp = 2 * (p @ cost) / N, pulled through softmax(z / T).
    g_p = (2.0 / n_tok) * pc
    dot = np.sum(p * g_p, axis=1, keepdims=True)
    g_z = (p * (g_p - dot)) / temperature
    return loss, g_z


def validate_hidden_correction_config(cfg: dict[str, Any]) -> None:
    """Validate DSV41HiddenCorrection configuration invariants from UP5-P7."""
    limit = float(cfg.get("swiglu_limit", 0.0))
    if not math.isclose(limit, 10.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"DSV41HiddenCorrection requires swiglu_limit=10.0, got {limit}")
    if bool(cfg.get("has_vl_bias", False)) and float(cfg.get("bias_vl_norm", 0.0)) == 0.0:
        raise ValueError("has_vl_bias must be False when drafter bias_vl == 0.0")
    if cfg.get("use_dead_bias_vl_attr", False):
        raise ValueError("dead dfly2.py:346 gate.bias_vl allocation must be removed or disabled")


def arch_roofline_latency_ms(
    n_layers: int,
    n_experts: int,
    k_routed: int,
    has_moue1: bool,
    batch_size: int,
    block_width: int,
    bw_gbps: float = 1040.0,
    moe_tflops: float = 90.0,
    dense_tflops: float = 118.0,
) -> float:
    """Dual-speed (118/90 TF/s) M5 Ultra roofline latency matching RT2-D2 counter-wheel."""
    m = batch_size * block_width
    unique_exp = n_layers * n_experts * (1.0 - (float(n_experts - k_routed) / float(n_experts)) ** m)
    if has_moue1:
        unique_exp += 1.0  # 1 cross-layer universal shared expert
    dense_mb = n_layers * 166.12 + 52.52 + n_layers * n_experts * 0.020488
    dram_ms = (unique_exp * (PER_EXPERT_B2_BYTES / 1e6) + dense_mb) / bw_gbps
    moe_gf = m * n_layers * (k_routed + (1 if has_moue1 else 0)) * 2.0 * PER_EXPERT_PARAMS / 1e9
    den_gf = m * n_layers * (2.0 * NON_ROUTED_PER_LAYER_PARAMS + 4 * 64 * (640 + block_width) * 512) / 1e9
    cmp_ms = (moe_gf / (moe_tflops * 1e3) + den_gf / (dense_tflops * 1e3)) * 1e3
    return max(dram_ms, cmp_ms)


def compute_arch_grid_comparison() -> dict[str, Any]:
    """Evaluate canonical 25-point (B, W) grid proving 4L x 80E beats 5L x 64E 25/25."""
    pts = [(b, w) for b in (1, 4, 8, 16, 32) for w in (6, 12, 16, 24, 32)]
    deltas_4x80_minus_5x64 = [
        arch_roofline_latency_ms(4, 80, 3, False, b, w)
        - arch_roofline_latency_ms(5, 64, 3, False, b, w)
        for b, w in pts
    ]
    return {
        "n_points": len(pts),
        "arch_4l80e_beats_5l64e": sum(1 for d in deltas_4x80_minus_5x64 if d < 0.0),
        "min_delta_ms": min(deltas_4x80_minus_5x64),
        "max_delta_ms": max(deltas_4x80_minus_5x64),
        "b1_w16_ms": {
            "3l128e": arch_roofline_latency_ms(3, 128, 3, False, 1, 16),
            "4l80e": arch_roofline_latency_ms(4, 80, 3, False, 1, 16),
            "5l64e": arch_roofline_latency_ms(5, 64, 3, False, 1, 16),
            "3l128e_moue1_k2p1": arch_roofline_latency_ms(3, 128, 2, True, 1, 16),
        },
        "b32_w16_ms": {
            "3l128e": arch_roofline_latency_ms(3, 128, 3, False, 32, 16),
            "4l80e": arch_roofline_latency_ms(4, 80, 3, False, 32, 16),
            "5l64e": arch_roofline_latency_ms(5, 64, 3, False, 32, 16),
            "3l128e_moue1_k2p1": arch_roofline_latency_ms(3, 128, 2, True, 32, 16),
        },
    }


def audit_dspark_vs_dfly2_breakeven(
    verify_ms: float,
    dspark_draft_ms: float,
    dfly2_draft_ms: float,
) -> dict[str, float]:
    """Compute minimum DFly2 tau ratio over DSpark to win wall-clock tok/s."""
    if verify_ms <= 0.0 or dspark_draft_ms < 0.0 or dfly2_draft_ms < 0.0:
        raise ValueError("latencies must be positive (verify) / non-negative (draft)")
    ratio = (verify_ms + dfly2_draft_ms) / (verify_ms + dspark_draft_ms)
    return {
        "min_tau_ratio": ratio,
        "min_tau_lift_pct": 100.0 * (ratio - 1.0),
    }


__all__ = [
    "BLIND_ROUTE_SCALE_UNCORR",
    "W13_UINT24_ESCAPE_LIMIT",
    "EscapeAuditReport",
    "arch_roofline_latency_ms",
    "audit_b2_14s2_escapes",
    "audit_dspark_vs_dfly2_breakeven",
    "compare_blind_1061_vs_s3",
    "compute_arch_grid_comparison",
    "compute_empirical_route_scale",
    "compute_s3_route_scale",
    "expert_coactivation_loss_and_grad",
    "fp32_ulp_improvement_report",
    "select_hybrid_topk_experts",
    "simulate_noaux_tc_bias_warm_cal",
    "validate_hidden_correction_config",
    "zero_center_gate_bias",
]
