# SPDX-License-Identifier: MIT
"""Campaign UP-5 Pillar UP5-P3:
Exact 0.000-Nat Dual-Regime Tree Verifier, F9-Fixed Tree HSD, RelLog AO-GBV,
Wave-1 In-Distribution 1P BFS-HC, and Probe P-2P Gate.

Linux-safe pure Python (ZERO hard imports of macOS `.so`, MLX, or PyTorch).
Delegates optionally to compiled C++20 `_o3b_spec_host` when present.
"""

from __future__ import annotations

import enum
import importlib
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ============================================================================
# Canonical UP5-P3 Constants (synchronized with spec/up5_dfly2_tree_builder.h)
# ============================================================================

K_NAX_TILE_SNAPS: tuple[int, ...] = (
    16,
    32,
    48,
    64,
    96,
    128,
    144,
    160,
    192,
    256,
    320,
    384,
    512,
)

K_GBV_MIN_CAND_K: int = 32
K_GBV_MIN_PATHS_K: int = 2
K_GBV_MAX_PATHS_K: int = 4
K_GBV_REGIME_MIN_TAU: float = 7.0
K_GBV_COIN_SHIFT: int = 24
K_GBV_TOK_MASK: int = 0x00FFFFFF
K_GBV_BISECT_ITERS: int = 60  # >= 53 IEEE-754 mantissa bits
K_GBV_SHORTCUT_LOG_DIFF: float = -37.0

# Wave-1 1P BFS-HC block_keys bounds (RT2-D4-24)
K_WAVE1_BFS_HC_MAX_L: int = 5  # DFly2-B6 block_size=6 (draft slots 1..5)
K_ACORR_MAX_BLOCK_SLOTS: int = 16  # acorr_max_block_slots (draft slots 1..15)
K_BLOCK_KEY_BYTES_PER_ROW: int = 1024  # 512 * BF16 = 1 KiB/slot (6 KiB/branch @ B6)
K_BFS_HC_MAX_FORKS: int = 8  # batched K_forks=1..8


class VerifierRegime(enum.IntEnum):
    """Exact 0.000-nat dual-regime verifier selector."""

    TREE_HSD = 0
    RELLOG_AO_GBV = 1


def load_up5_tree_builder_ext() -> Any | None:
    """Best-effort loader for compiled C++20 `_o3b_spec_host` (returns None off-macOS)."""
    try:
        mod = importlib.import_module("_o3b_spec_host")
        if hasattr(mod, "rellog_ao_gbv_split_np"):
            return mod
    except ImportError:
        pass
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    for cand in (
        repo_root / "build" / "o3b_spec_host",
        repo_root / "omlx" / "native" / "deepseek_v41_metal41" / "spec",
    ):
        if cand.is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            try:
                mod = importlib.import_module("_o3b_spec_host")
                if hasattr(mod, "rellog_ao_gbv_split_np"):
                    return mod
            except ImportError:
                continue
    return None


# ============================================================================
# Augmented Coin Label Packing (a_t, c_t)
# ============================================================================


def pack_aug_id(tok: int, coin: int) -> int:
    """Pack `(tok, coin)` into `tok | ((coin & 1) << 24)`."""
    return (int(tok) & K_GBV_TOK_MASK) | ((int(coin) & 1) << K_GBV_COIN_SHIFT)


def unpack_aug_tok(aug_id: int) -> int:
    """Unpack base vocabulary token ID from `aug_id`."""
    return int(aug_id) & K_GBV_TOK_MASK


def unpack_aug_coin(aug_id: int) -> int:
    """Unpack augmented coin label `c_t in {0, 1}` from `aug_id`."""
    return (int(aug_id) >> K_GBV_COIN_SHIFT) & 1


# ============================================================================
# Dual-Regime H*(N, delta) Switch & RelLog AO-GBV Gate
# ============================================================================


def rellog_ao_gbv_is_enabled(
    tau_est: float,
    k_paths: int,
    k_cand: int,
    q_short_exact: bool = True,
) -> bool:
    """Gate matching C++20 `rellog_ao_gbv_is_enabled`."""
    return (
        bool(q_short_exact)
        and (K_GBV_MIN_PATHS_K <= int(k_paths) <= K_GBV_MAX_PATHS_K)
        and (int(k_cand) >= K_GBV_MIN_CAND_K)
        and (float(tau_est) >= K_GBV_REGIME_MIN_TAU)
    )


def compute_h_star_threshold(node_budget: int, delta: float = 0.05) -> float:
    """Compute dual-regime entropy threshold `H*(N, delta)` (in nats).

    Below `H*(N, delta)` (peaked distributions / high acceptance tau), multi-path
    GBV coupling concentrates mass onto K=2..4 exact trajectories; above it,
    tree-structured HSD + RRSw exploits wider branching diversity.
    """
    n_eff = max(2, int(node_budget))
    d_eff = min(max(float(delta), 1e-6), 0.99)
    return math.log(float(n_eff)) * (0.35 + 0.25 * (1.0 - d_eff))


def select_verifier_regime(
    *,
    is_stochastic: bool,
    tau_est: float,
    k_paths: int,
    k_cand: int,
    q_short_exact: bool,
    entropy_h1: float | None = None,
    node_budget: int = 16,
    delta: float = 0.05,
    requested_regime: str = "auto",
) -> VerifierRegime:
    """Select exact 0.000-nat verifier regime (`TREE_HSD` vs `RELLOG_AO_GBV`)."""
    req = str(requested_regime).lower().strip()
    if req in ("tree_hsd", "hsd") or not is_stochastic:
        return VerifierRegime.TREE_HSD
    if not rellog_ao_gbv_is_enabled(tau_est, k_paths, k_cand, q_short_exact):
        return VerifierRegime.TREE_HSD
    if req in ("rellog_ao_gbv", "gbv", "ao_gbv"):
        return VerifierRegime.RELLOG_AO_GBV
    if entropy_h1 is not None:
        h_star = compute_h_star_threshold(node_budget, delta=delta)
        if float(entropy_h1) > h_star:
            return VerifierRegime.TREE_HSD
    return VerifierRegime.RELLOG_AO_GBV


# ============================================================================
# Numerically Stable FP64 Pure-Python Helpers (Neumaier, LogAddExp)
# ============================================================================


def _neumaier_sum(vals: Sequence[float]) -> float:
    s = 0.0
    c = 0.0
    for v in vals:
        t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s + c


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = a if a >= b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def _clamp01(x: float) -> float:
    if not (x > 0.0):
        return 0.0
    return 1.0 if x > 1.0 else x


def _poly_sum_k(x: float, y: float, k: int) -> float:
    s = 0.0
    xj = 1.0
    y_pow = [1.0, y, y * y, y * y * y]
    for j in range(k):
        s += xj * y_pow[k - 1 - j]
        xj *= x
    return s


def _pow1p_eps(eps: float, u: float, m: int) -> float:
    z = eps * u
    p = 1.0
    for _ in range(m):
        p *= 1.0 + z
    return p


def _pow1p_div_eps(eps: float, u: float, m: int) -> float:
    if m == 0:
        return 0.0
    eu = eps * u
    if m == 1:
        return u
    if m == 2:
        return u * (2.0 + eu)
    return u * (3.0 + eu * (3.0 + eu))


def _s_k_div_eps(eps: float, u: float, v: float, k: int) -> float:
    s = 0.0
    for j in range(k):
        m1 = j
        m2 = k - 1 - j
        s += _pow1p_div_eps(eps, u, m1) * _pow1p_eps(eps, v, m2) + _pow1p_div_eps(eps, v, m2)
    return s


def _log_y_from_u(log_y_prev: float, log_g_prev: float, u: float) -> float:
    if u <= 0.0:
        return min(0.0, log_y_prev)
    ly = _logaddexp(log_y_prev, log_g_prev + math.log(u))
    return 0.0 if ly > 0.0 else ly


def _sort_key_for_token(pv: float, qv: float, tok_id: int) -> tuple[int, float, int]:
    if qv <= 0.0:
        cls = 0 if pv > 0.0 else 3
        return (cls, 0.0, tok_id)
    if pv <= 0.0:
        return (2, 0.0, tok_id)
    return (1, -(pv / qv), tok_id)


def _sample_discrete(probs: Sequence[float], u: float) -> int:
    z = _neumaier_sum(probs)
    if not (z > 0.0 and math.isfinite(z)):
        return 0
    target = u * z
    acc = 0.0
    comp = 0.0
    last_pos = 0
    for i, p in enumerate(probs):
        if p > 0.0:
            last_pos = i
            t = acc + p
            if abs(acc) >= abs(p):
                comp += (acc - t) + p
            else:
                comp += (p - t) + acc
            acc = t
            if (acc + comp) > target:
                return i
    return last_pos


# ============================================================================
# Pure-Python Reference RelLog AO-GBV (K=2..4, Exact Mirror of C++20)
# ============================================================================


@dataclass
class RelLogGbvSplit:
    qG_aug: list[float]  # noqa: N815 - matches C++ RelLogGbvSplitOut::qG_aug
    P_aug: list[float]  # noqa: N815 - matches C++ RelLogGbvSplitOut::P_aug
    ly_aug: list[float]
    lg_aug: list[float]
    side_th: list[float]
    rank_side: list[int]
    rank_tie: list[int]
    aug_id: list[int]
    vocab_v: int
    inv_f0_f1_violations: int
    neg_gap_violations: int
    used_closed_form_k2: bool
    used_log_shortcut: bool


@dataclass
class RelLogGbvVerifyResult:
    accepted_tokens: list[int]
    accepted_coins: list[int]
    bonus_token: int
    stop_depth: int
    inv_f0_f1_violations: int
    neg_gap_violations: int
    max_qG_sum_err: float  # noqa: N815 - matches C++ GbvVerifyOutput::max_qG_sum_err
    max_P_sum_err: float  # noqa: N815 - matches C++ GbvVerifyOutput::max_P_sum_err
    used_shortcut: bool


def rellog_ao_gbv_split_py(
    p_d: Sequence[float],
    q_d: Sequence[float],
    log_y_prev: float,
    log_g_prev: float,
    k_paths: int,
    tok_ids: Sequence[int] | None = None,
) -> RelLogGbvSplit:
    """Single-step subtraction-free RelLog AO-GBV split (K in {2, 3, 4})."""
    v_n = len(p_d)
    if v_n == 0 or len(q_d) != v_n:
        raise ValueError("p_d and q_d must be non-empty and equal length")
    if not (K_GBV_MIN_PATHS_K <= k_paths <= K_GBV_MAX_PATHS_K):
        raise ValueError(f"k_paths must be in [{K_GBV_MIN_PATHS_K}, {K_GBV_MAX_PATHS_K}]")

    aug_n = 2 * v_n
    qg_aug = [0.0] * aug_n
    p_aug = [0.0] * aug_n
    ly_aug = [-math.inf] * aug_n
    lg_aug = [-math.inf] * aug_n
    side_th = [0.0] * v_n
    rank_side = [0] * aug_n
    rank_tie = [0] * aug_n
    aug_id = [0] * aug_n

    inv_viol = 0
    neg_gap_viol = 0
    used_shortcut = False

    if log_y_prev > 0.0:
        log_y_prev = 0.0

    tids = [int(tok_ids[i]) for i in range(v_n)] if tok_ids is not None else list(range(v_n))
    order = sorted(range(v_n), key=lambda i: _sort_key_for_token(float(p_d[i]), float(q_d[i]), tids[i]))

    q_ord = [max(0.0, float(q_d[i])) for i in order]
    suffix_q = [0.0] * (v_n + 1)
    for i in range(v_n - 1, -1, -1):
        suffix_q[i] = suffix_q[i + 1] + q_ord[i]

    use_case_b = log_y_prev > log_g_prev
    s_denom = 0.0
    if not use_case_b:
        r_or_eps = 0.0 if log_y_prev == -math.inf else math.exp(log_y_prev - log_g_prev)
        denom = _poly_sum_k(r_or_eps + 1.0, r_or_eps, k_paths)
    else:
        diff = log_g_prev - log_y_prev
        if diff < K_GBV_SHORTCUT_LOG_DIFF:
            used_shortcut = True
        r_or_eps = math.exp(diff) if math.isfinite(diff) else 0.0
        s_denom = _s_k_div_eps(r_or_eps, 1.0, 0.0, k_paths)
        denom = float(k_paths) + r_or_eps * s_denom
    if not (denom > 0.0 and math.isfinite(denom)):
        denom = 1.0

    bot_u = 0.0
    for idx_ord, v in enumerate(order):
        pv = max(0.0, float(p_d[v]))
        qv = q_ord[idx_ord]
        raw_tok = tids[v]
        p_slot = 2 * v
        m_slot = 2 * v + 1
        aug_id[p_slot] = pack_aug_id(raw_tok, 1)
        aug_id[m_slot] = pack_aug_id(raw_tok, 0)

        if qv <= 0.0:
            if pv > 0.0:
                # Retain Q=0, P>0 mass explicitly (RT2-D4-07)!
                p_aug[p_slot] = pv
                qg_aug[p_slot] = 0.0
                rank_side[p_slot] = 2
                rank_tie[p_slot] = -idx_ord
            continue

        rem_u = suffix_q[idx_ord]
        rem_after = suffix_q[idx_ord + 1]
        top_u = bot_u + rem_u
        if top_u < bot_u:
            neg_gap_viol += 1

        def eval_pair_a(th_val: float, _qv=qv, _bot=bot_u, _ra=rem_after, _top=top_u) -> tuple[float, float]:
            r = r_or_eps
            if th_val > 0.0:
                lp = th_val * _qv
                u_p_lo = _bot + _ra + (1.0 - th_val) * _qv
                qp = _clamp01(lp * _poly_sum_k(r + _top, r + u_p_lo, k_paths) / denom)
            else:
                qp = 0.0
            if th_val < 1.0:
                lm = (1.0 - th_val) * _qv
                qm = _clamp01(lm * _poly_sum_k(r + _bot + lm, r + _bot, k_paths) / denom)
            else:
                qm = 0.0
            return qp, qm

        def eval_delta_b(th_val: float, _qv=qv, _bot=bot_u, _ra=rem_after, _top=top_u) -> tuple[float, float]:
            eps = r_or_eps
            if th_val > 0.0:
                lp = th_val * _qv
                u_p_lo = _bot + _ra + (1.0 - th_val) * _qv
                sp = _s_k_div_eps(eps, _top, u_p_lo, k_paths)
                dp = lp * eps * (sp - s_denom) / denom
            else:
                dp = 0.0
            if th_val < 1.0:
                lm = (1.0 - th_val) * _qv
                sm = _s_k_div_eps(eps, _bot + lm, _bot, k_paths)
                dm = lm * eps * (sm - s_denom) / denom
            else:
                dm = 0.0
            return dp, dm

        if pv <= 0.0:
            th = 0.0
        elif not use_case_b:
            if k_paths == 2:
                r = r_or_eps
                f0 = qv * (2.0 * r + 2.0 * bot_u + qv) / denom
                f1 = qv * (2.0 * r + 2.0 * bot_u + 2.0 * rem_after + qv) / denom
                if f0 > f1 + 1e-15:
                    inv_viol += 1
                df = qv * (2.0 * rem_after) / denom
                if pv <= f0:
                    th = 0.0
                elif pv >= f1 or df <= 0.0:
                    th = 1.0
                else:
                    th = (pv - f0) / df
            else:
                _, f0 = eval_pair_a(0.0)
                f1, _ = eval_pair_a(1.0)
                if f0 > f1 + 1e-15:
                    inv_viol += 1
                if pv <= f0:
                    th = 0.0
                elif pv >= f1:
                    th = 1.0
                else:
                    lo, hi = 0.0, 1.0
                    for _ in range(K_GBV_BISECT_ITERS):
                        mid = 0.5 * (lo + hi)
                        mp, mm = eval_pair_a(mid)
                        if (mp + mm) < pv:
                            lo = mid
                        else:
                            hi = mid
                    th = 0.5 * (lo + hi)
        else:
            eps = r_or_eps
            dpq = pv - qv
            if eps == 0.0:
                th = 1.0 if dpq > 0.0 else 0.0
            elif k_paths == 2:
                d0 = qv * eps * (2.0 * bot_u + qv - 1.0) / denom
                df = 2.0 * qv * eps * rem_after / denom
                d1 = d0 + df
                if d0 > d1 + 1e-15:
                    inv_viol += 1
                if dpq <= d0:
                    th = 0.0
                elif dpq >= d1 or df <= 0.0:
                    th = 1.0
                else:
                    th = (dpq - d0) / df
            else:
                _, d0m = eval_delta_b(0.0)
                d1p, _ = eval_delta_b(1.0)
                if d0m > d1p + 1e-15:
                    inv_viol += 1
                if dpq <= d0m:
                    th = 0.0
                elif dpq >= d1p:
                    th = 1.0
                else:
                    lo, hi = 0.0, 1.0
                    for _ in range(K_GBV_BISECT_ITERS):
                        mid = 0.5 * (lo + hi)
                        mp, mm = eval_delta_b(mid)
                        if (mp + mm) < dpq:
                            lo = mid
                        else:
                            hi = mid
                    th = 0.5 * (lo + hi)

        th = _clamp01(th)
        side_th[v] = th

        if not use_case_b:
            qp_m, qm_m = eval_pair_a(th)
        else:
            dp, dm = eval_delta_b(th)
            qp_m = _clamp01(th * qv + dp) if th > 0.0 else 0.0
            qm_m = _clamp01((1.0 - th) * qv + dm) if th < 1.0 else 0.0

        qg_aug[p_slot] = qp_m
        qg_aug[m_slot] = qm_m
        tot_m = qp_m + qm_m
        if tot_m > 0.0 and pv > 0.0:
            p_aug[p_slot] = pv * (qp_m / tot_m)
            p_aug[m_slot] = pv * (qm_m / tot_m)
        elif pv > 0.0:
            p_aug[p_slot] = pv

        log_qv = math.log(qv)
        if th > 0.0:
            u_p_lo = bot_u + rem_after + (1.0 - th) * qv
            ly_aug[p_slot] = _log_y_from_u(log_y_prev, log_g_prev, u_p_lo)
            lg_aug[p_slot] = log_g_prev + log_qv + math.log(th)
        if th < 1.0:
            ly_aug[m_slot] = _log_y_from_u(log_y_prev, log_g_prev, bot_u)
            lg_aug[m_slot] = log_g_prev + log_qv + math.log1p(-th)

        rank_side[p_slot] = 1
        rank_tie[p_slot] = -idx_ord
        rank_side[m_slot] = 0
        rank_tie[m_slot] = idx_ord
        bot_u += (1.0 - th) * qv

    return RelLogGbvSplit(
        qG_aug=qg_aug,
        P_aug=p_aug,
        ly_aug=ly_aug,
        lg_aug=lg_aug,
        side_th=side_th,
        rank_side=rank_side,
        rank_tie=rank_tie,
        aug_id=aug_id,
        vocab_v=v_n,
        inv_f0_f1_violations=inv_viol,
        neg_gap_violations=neg_gap_viol,
        used_closed_form_k2=(k_paths == 2),
        used_log_shortcut=used_shortcut,
    )


def rellog_ao_gbv_verify_chain_py(
    p_rows: Sequence[Sequence[float]],
    q_rows: Sequence[Sequence[float]],
    k_paths: int,
    u_win: Sequence[float],
    u_all: float,
    u_stop: Sequence[float],
    u_bonus: Sequence[float],
    tok_ids_rows: Sequence[Sequence[int]] | None = None,
    drafted_toks: Sequence[int] | None = None,
    drafted_coins: Sequence[int] | None = None,
) -> RelLogGbvVerifyResult:
    """Pure-Python exact RelLog AO-GBV K-path verifier with augmented `(a_t, c_t)` labels.

    When `drafted_toks` and `drafted_coins` are provided, verifies that EXACT forwarded
    trajectory directly against `P_aug / qG_aug` with ZERO resampling of the draft chain.
    """
    depth_l = len(p_rows)
    if depth_l == 0 or len(q_rows) != depth_l:
        raise ValueError("p_rows and q_rows must be non-empty and equal length")
    if (drafted_toks is None) != (drafted_coins is None):
        raise ValueError("drafted_toks and drafted_coins must both be provided or both be None")
    if drafted_toks is not None and drafted_coins is not None and (
        len(drafted_toks) != depth_l or len(drafted_coins) != depth_l
    ):
        raise ValueError("drafted_toks and drafted_coins length must equal len(p_rows)")
    v_n = len(p_rows[0])
    aug_n = 2 * v_n

    ly = -math.inf
    lg = 0.0
    chain_lw = [0.0] * (depth_l + 1)
    chain_w = [1.0] * (depth_l + 1)
    splits: list[RelLogGbvSplit] = []
    win_tok: list[int] = []
    win_coin: list[int] = []
    inv_v = 0
    neg_v = 0
    max_qg_err = 0.0
    max_p_err = 0.0
    used_sc = False

    for d in range(depth_l):
        tids_d = tok_ids_rows[d] if tok_ids_rows is not None else None
        sp = rellog_ao_gbv_split_py(p_rows[d], q_rows[d], ly, lg, k_paths, tok_ids=tids_d)
        splits.append(sp)
        inv_v += sp.inv_f0_f1_violations
        neg_v += sp.neg_gap_violations
        used_sc = used_sc or sp.used_log_shortcut
        max_qg_err = max(max_qg_err, abs(_neumaier_sum(sp.qG_aug) - 1.0))
        max_p_err = max(max_p_err, abs(_neumaier_sum(sp.P_aug) - 1.0))

        if drafted_toks is not None and drafted_coins is not None:
            want_tok = int(drafted_toks[d])
            want_coin = int(drafted_coins[d])
            if want_coin not in (0, 1):
                raise ValueError(f"drafted_coins[{d}] must be 0 or 1, got {want_coin}")
            want_aug = pack_aug_id(want_tok, want_coin)
            s_win = -1
            for s_idx in range(aug_n):
                if sp.aug_id[s_idx] == want_aug:
                    s_win = s_idx
                    break
            if s_win < 0:
                raise ValueError(
                    f"forwarded (tok={want_tok}, coin={want_coin}) at depth {d} not in aug_id support"
                )
            win_tok.append(want_tok)
            win_coin.append(want_coin)
        else:
            s_win = _sample_discrete(sp.qG_aug, float(u_win[d]))
            win_tok.append(unpack_aug_tok(sp.aug_id[s_win]))
            win_coin.append(unpack_aug_coin(sp.aug_id[s_win]))

        pc = sp.P_aug[s_win]
        qc = sp.qG_aug[s_win]
        if pc > 0.0 and qc > 0.0 and math.isfinite(chain_lw[d]):
            nl = min(0.0, chain_lw[d] + math.log(pc) - math.log(qc))
            chain_lw[d + 1] = nl
            chain_w[d + 1] = math.exp(nl)
        else:
            chain_lw[d + 1] = -math.inf
            chain_w[d + 1] = 0.0

        ly = sp.ly_aug[s_win]
        lg = sp.lg_aug[s_win]

    if float(u_all) < chain_w[depth_l]:
        return RelLogGbvVerifyResult(
            accepted_tokens=win_tok,
            accepted_coins=win_coin,
            bonus_token=-1,
            stop_depth=depth_l,
            inv_f0_f1_violations=inv_v,
            neg_gap_violations=neg_v,
            max_qG_sum_err=max_qg_err,
            max_P_sum_err=max_p_err,
            used_shortcut=used_sc,
        )

    for di in range(depth_l - 1, 0, -1):
        sp = splits[di]
        wd = chain_w[di]
        raw = [max(0.0, wd * sp.P_aug[s] - sp.qG_aug[s]) for s in range(aug_n)]
        dn_arr = [max(0.0, sp.qG_aug[s] - wd * sp.P_aug[s]) for s in range(aug_n)]
        zd = _neumaier_sum(raw)
        denom = _neumaier_sum(dn_arr)
        if chain_lw[di] == 0.0 and denom > 0.0:
            p_stop = 1.0
        elif denom > 0.0 and zd > 0.0:
            p_stop = _clamp01(zd / denom)
        else:
            p_stop = 0.0
        if float(u_stop[di]) < p_stop:
            bdist = raw if (zd > 0.0 and math.isfinite(zd)) else sp.P_aug
            s_bon = _sample_discrete(bdist, float(u_bonus[di]))
            return RelLogGbvVerifyResult(
                accepted_tokens=win_tok[:di],
                accepted_coins=win_coin[:di],
                bonus_token=unpack_aug_tok(sp.aug_id[s_bon]),
                stop_depth=di,
                inv_f0_f1_violations=inv_v,
                neg_gap_violations=neg_v,
                max_qG_sum_err=max_qg_err,
                max_P_sum_err=max_p_err,
                used_shortcut=used_sc,
            )

    sp0 = splits[0]
    raw0 = [max(0.0, sp0.P_aug[s] - sp0.qG_aug[s]) for s in range(aug_n)]
    z0 = _neumaier_sum(raw0)
    bdist0 = raw0 if (z0 > 0.0 and math.isfinite(z0)) else sp0.P_aug
    s_b0 = _sample_discrete(bdist0, float(u_bonus[0]))
    return RelLogGbvVerifyResult(
        accepted_tokens=[],
        accepted_coins=[],
        bonus_token=unpack_aug_tok(sp0.aug_id[s_b0]),
        stop_depth=0,
        inv_f0_f1_violations=inv_v,
        neg_gap_violations=neg_v,
        max_qG_sum_err=max_qg_err,
        max_P_sum_err=max_p_err,
        used_shortcut=used_sc,
    )


def exact_vl_distribution_rellog_ao_gbv(
    p_rows: Sequence[Sequence[float]],
    q_rows: Sequence[Sequence[float]],
    k_paths: int,
) -> tuple[list[float], list[list[float]], float]:
    """Non-tautological exact V^L state-tree enumeration for RelLog AO-GBV.

    Directly executes `rellog_ao_gbv_verify_chain_py`'s exact stopping law:
      - Full accept test `u_all < chain_w[L]`
      - Backward `p_stop = Zd / denom` (where `denom = sum max(0, qG - w_d * P_aug)`)
      - Bonus distribution `raw / Zd` (and root fallback `max(0, P_0 - qG_0) / Z_0`)
    Sums over ALL reachable augmented `(a_t, c_t)` paths and asserts total emission
    mass conservation + per-depth marginal L1 error vs `p_rows`.
    """
    depth_l = len(p_rows)
    v_n = len(p_rows[0])
    aug_n = 2 * v_n
    max_qg_err = 0.0
    tok_emits: list[list[float]] = [[0.0] * v_n for _ in range(depth_l)]
    total_term_mass = 0.0

    # Walk every reachable path of length L via DFS (zero algebraic identity shortcuts!)
    win_toks: list[int] = [0] * depth_l
    splits_stack: list[RelLogGbvSplit] = []
    chain_lw: list[float] = [0.0] * (depth_l + 1)
    chain_w: list[float] = [1.0] * (depth_l + 1)

    def _add_stopped_prefix(stop_d: int, bonus_tok: int, prob: float) -> None:
        nonlocal total_term_mass
        if prob <= 0.0:
            return
        total_term_mass += prob
        for k in range(stop_d):
            tok_emits[k][win_toks[k]] += prob
        if stop_d < depth_l:
            tok_emits[stop_d][bonus_tok] += prob
            # Independent target continuation after stop_d (exact AR oracle after rejection)
            for k in range(stop_d + 1, depth_l):
                for v in range(v_n):
                    tok_emits[k][v] += prob * float(p_rows[k][v])

    def _dfs(d: int, ly: float, lg: float, path_q: float) -> None:
        nonlocal max_qg_err
        if d == depth_l:
            # 1. Full-block accept test: u_all < chain_w[L]
            w_all = chain_w[depth_l]
            _add_stopped_prefix(depth_l, -1, path_q * w_all)
            # 2. Backward stop-depth cascade matching rellog_ao_gbv_verify_chain_py verbatim
            rem_rej = path_q * (1.0 - w_all)
            for di in range(depth_l - 1, 0, -1):
                sp = splits_stack[di]
                wd = chain_w[di]
                raw = [max(0.0, wd * sp.P_aug[s] - sp.qG_aug[s]) for s in range(aug_n)]
                dn_arr = [max(0.0, sp.qG_aug[s] - wd * sp.P_aug[s]) for s in range(aug_n)]
                zd = _neumaier_sum(raw)
                denom = _neumaier_sum(dn_arr)
                if chain_lw[di] == 0.0 and denom > 0.0:
                    p_stop = 1.0
                elif denom > 0.0 and zd > 0.0:
                    p_stop = _clamp01(zd / denom)
                else:
                    p_stop = 0.0
                stop_mass = rem_rej * p_stop
                if stop_mass > 0.0:
                    if zd > 0.0 and math.isfinite(zd):
                        for s in range(aug_n):
                            if raw[s] > 0.0:
                                _add_stopped_prefix(
                                    di, unpack_aug_tok(sp.aug_id[s]), stop_mass * (raw[s] / zd)
                                )
                    else:
                        pz = _neumaier_sum(sp.P_aug)
                        for s in range(aug_n):
                            if sp.P_aug[s] > 0.0:
                                _add_stopped_prefix(
                                    di, unpack_aug_tok(sp.aug_id[s]), stop_mass * (sp.P_aug[s] / pz)
                                )
                rem_rej *= 1.0 - p_stop
            # 3. Root fallback d == 0
            if rem_rej > 0.0:
                sp0 = splits_stack[0]
                raw0 = [max(0.0, sp0.P_aug[s] - sp0.qG_aug[s]) for s in range(aug_n)]
                z0 = _neumaier_sum(raw0)
                if z0 > 0.0 and math.isfinite(z0):
                    for s in range(aug_n):
                        if raw0[s] > 0.0:
                            _add_stopped_prefix(
                                0, unpack_aug_tok(sp0.aug_id[s]), rem_rej * (raw0[s] / z0)
                            )
                else:
                    pz0 = _neumaier_sum(sp0.P_aug)
                    for s in range(aug_n):
                        if sp0.P_aug[s] > 0.0:
                            _add_stopped_prefix(
                                0, unpack_aug_tok(sp0.aug_id[s]), rem_rej * (sp0.P_aug[s] / pz0)
                            )
            return

        pd = [float(x) for x in p_rows[d]]
        qd = [float(x) for x in q_rows[d]]
        sp = rellog_ao_gbv_split_py(pd, qd, ly, lg, k_paths)
        max_qg_err = max(max_qg_err, abs(_neumaier_sum(sp.qG_aug) - 1.0))
        splits_stack.append(sp)
        for s in range(aug_n):
            q_s = sp.qG_aug[s]
            if q_s <= 0.0:
                continue
            p_s = sp.P_aug[s]
            win_toks[d] = unpack_aug_tok(sp.aug_id[s])
            if p_s > 0.0 and math.isfinite(chain_lw[d]):
                nl = min(0.0, chain_lw[d] + math.log(p_s) - math.log(q_s))
                chain_lw[d + 1] = nl
                chain_w[d + 1] = math.exp(nl)
            else:
                chain_lw[d + 1] = -math.inf
                chain_w[d + 1] = 0.0
            _dfs(d + 1, sp.ly_aug[s], sp.lg_aug[s], path_q * q_s)
        splits_stack.pop()

    _dfs(0, -math.inf, 0.0, 1.0)
    if abs(total_term_mass - 1.0) > 1e-11:
        raise AssertionError(f"Terminal probability mass not conserved: {total_term_mass}")
    l1_errors = [
        _neumaier_sum([abs(tok_emits[d][v] - float(p_rows[d][v])) for v in range(v_n)])
        for d in range(depth_l)
    ]
    return l1_errors, tok_emits, max_qg_err


# ============================================================================
# F9-Fixed Tree HSD Helpers & Binding Pass-2 Law
# ============================================================================


def f9_reserve_rrsw_slots(
    *,
    q_len: int,
    n_cap: int,
    max_rrsw_per_parent: int,
    force_pass2_det: bool = False,
) -> int:
    """Reserve F9 RRSw slots strictly BEFORE sampling spine token `s0`.

    Strictly realization-independent (never reads `q_rem0[s0]`).
    """
    if force_pass2_det or q_len <= 1 or n_cap <= 2:
        return 0
    cap_rr = max(1, min(int(max_rrsw_per_parent), 4))
    return min(cap_rr, int(q_len) - 1, int(n_cap) - 2)


def enforce_pass2_det_law_py(
    is_graft_det: Sequence[int],
    depends_on_future_spine: Sequence[int],
) -> tuple[list[int], int]:
    """Enforce Binding Pass-2 T>0 law: any fork v / f_root using future spine => is_graft_det=1."""
    out = [int(x) for x in is_graft_det]
    forced = 0
    limit = min(len(out), len(depends_on_future_spine))
    for i in range(limit):
        if int(depends_on_future_spine[i]) != 0 and out[i] == 0:
            out[i] = 1
            forced += 1
    return out, forced


def validate_canonical_child_order_py(
    parents: Sequence[int],
    is_spine_first: Sequence[int],
    is_graft_det: Sequence[int],
) -> bool:
    """Validate canonical child order `[spine (1), ...RRSw (0)..., ...det_graft (1)...]`."""
    n = len(parents)
    if n == 0:
        return True
    last_phase = [0] * n
    has_spine = [False] * n
    for v in range(1, n):
        p = int(parents[v])
        if p < 0 or p >= v:
            return False
        sp = int(is_spine_first[v]) != 0
        gd = int(is_graft_det[v]) != 0
        if sp:
            if gd or has_spine[p]:
                return False
            phase = 0
            has_spine[p] = True
        elif gd:
            phase = 2
        else:
            phase = 1
        if phase < last_phase[p]:
            return False
        last_phase[p] = phase
    return True


def bind_pass2_rng_stream(base_step_id: int, pass2_step_id: int) -> int:
    """Guarantee Pass-2 uses a strictly fresh uniform stream `U^{(2)} != U^{(1)}`."""
    b = int(base_step_id) & 0xFFFFFFFF
    p2 = int(pass2_step_id) & 0xFFFFFFFF
    if p2 == b:
        raise ValueError(
            "Binding Pass-2 Law violation: pass2_step_id must differ from base_step_id for fresh U^(2)"
        )
    return p2


# ============================================================================
# Wave-1 In-Distribution 1P BFS-HC (Immutable 6 KiB block_keys, OOB Guards)
# ============================================================================


@dataclass(frozen=True)
class BfsHcNode:
    """One immutable node in Wave-1 in-distribution 1P BFS-HC expansion."""

    node_id: int
    parent_id: int
    draft_idx: int
    token_id: int
    score: float
    block_keys_snapshot: Any = field(default=None, repr=False)


def bfs_hc_check_slot_bounds(
    draft_idx: int,
    *,
    block_size: int = 6,
    acorr_max_block_slots: int = K_ACORR_MAX_BLOCK_SLOTS,
    strict_wave1: bool = True,
) -> bool:
    """Guard against OOB `block_gate_bias[:, slot_idx]` (`L<=5` Wave-1, `L<=15` ACORR)."""
    d = int(draft_idx)
    if d < 0:
        return False
    slot_idx = d + 1
    if slot_idx >= int(acorr_max_block_slots):
        return False
    return not (strict_wave1 and d >= min(int(block_size) - 1, K_WAVE1_BFS_HC_MAX_L))


def estimate_1p_bfs_hc_kv_bytes(
    block_size: int = 6,
    num_branches: int = 1,
    bytes_per_slot: int = K_BLOCK_KEY_BYTES_PER_ROW,
) -> int:
    """Exact immutable `block_keys` byte footprint (`6 KiB/branch` @ DFly2-B6)."""
    return int(block_size) * int(bytes_per_slot) * int(num_branches)


def plan_wave1_bfs_hc_expansion(
    root_token_id: int,
    expand_fn: Callable[[BfsHcNode, Sequence[int]], Sequence[tuple[int, float, Any]]],
    *,
    max_draft_len: int = K_WAVE1_BFS_HC_MAX_L,
    k_forks: int = 4,
    max_nodes: int = 32,
    block_size: int = 6,
    acorr_max_block_slots: int = K_ACORR_MAX_BLOCK_SLOTS,
    initial_block_keys: Any = None,
) -> list[BfsHcNode]:
    """Wave-1 in-distribution 1P BFS-HC expansion with immutable per-node `block_keys`.

    - Zero `C_{j+2:5}` lookahead => RRSw exactness preserved without forcing `is_graft_det=1`!
    - Batches up to `K_forks in [1, 8]` children per expansion step.
    - Hard-guards `L <= 5` (Wave-1 `DFly2-B6`) and `L <= 15` (`acorr_max_block_slots=16`).
    """
    eff_forks = max(1, min(int(k_forks), K_BFS_HC_MAX_FORKS))
    eff_l = min(int(max_draft_len), int(block_size) - 1, int(acorr_max_block_slots) - 1)
    if eff_l < 0:
        raise ValueError(f"Invalid max_draft_len={max_draft_len} for block_size={block_size}")
    if int(max_nodes) < 1:
        raise ValueError("max_nodes must be >= 1")

    root = BfsHcNode(
        node_id=0,
        parent_id=-1,
        draft_idx=-1,
        token_id=int(root_token_id),
        score=0.0,
        block_keys_snapshot=initial_block_keys,
    )
    nodes: list[BfsHcNode] = [root]
    frontier: list[BfsHcNode] = [root]

    while frontier and len(nodes) < int(max_nodes):
        next_frontier: list[BfsHcNode] = []
        for parent in frontier:
            next_draft_idx = parent.draft_idx + 1
            if next_draft_idx >= eff_l:
                continue
            if not bfs_hc_check_slot_bounds(
                next_draft_idx,
                block_size=block_size,
                acorr_max_block_slots=acorr_max_block_slots,
                strict_wave1=(block_size <= 6),
            ):
                continue
            # Caller returns <= eff_forks (child_tok, child_score, immutable_new_bk)
            cand_indices = list(range(eff_forks))
            children = list(expand_fn(parent, cand_indices))[:eff_forks]
            seen_toks = set()
            for c_tok, c_score, c_bk in children:
                if len(nodes) >= int(max_nodes):
                    break
                tok_i = int(c_tok)
                if tok_i in seen_toks:
                    continue
                seen_toks.add(tok_i)
                child = BfsHcNode(
                    node_id=len(nodes),
                    parent_id=parent.node_id,
                    draft_idx=next_draft_idx,
                    token_id=tok_i,
                    score=float(parent.score) + float(c_score),
                    block_keys_snapshot=c_bk,
                )
                nodes.append(child)
                next_frontier.append(child)
        # Keep top frontier nodes bounded by max_nodes
        next_frontier.sort(key=lambda nd: (-nd.score, nd.node_id))
        frontier = next_frontier[: max(1, int(max_nodes) - len(nodes) + len(next_frontier))]

    return nodes


def run_wave1_bfs_hc_draft_loop(
    dfly2_model: Any,
    state: dict[str, Any],
    root_fork_tokens: Any,
    embed_fn: Callable[[Any], Any],
    *,
    draft_idx: int = 0,
    block_size: int = 6,
    p2p_gate: ProbeP2PGate | None = None,
) -> tuple[Any, Any]:
    """Production caller hook invoking `DFly2Model.bfs_hc_expand_wave1` cleanly.

    Guards Wave-1 `1P BFS-HC` bounds (`L <= 5` @ B6 / `L <= 15` @ ACORR=16), verifies
    `ProbeP2PGate` permits in-dist 1P BFS-HC (zero `C_{j+2:5}` lookahead), and leaves
    `state["block_keys"]` strictly immutable across forks.
    """
    gate = p2p_gate if p2p_gate is not None else ProbeP2PGate()
    if not gate.wave1_in_dist_bfs_hc_allowed(draft_idx, block_size=block_size):
        raise ValueError(
            f"Wave-1 1P BFS-HC rejected draft_idx={draft_idx} for block_size={block_size} "
            "(exceeds immutable block_keys bound)"
        )
    if not hasattr(dfly2_model, "bfs_hc_expand_wave1"):
        raise TypeError("dfly2_model must implement bfs_hc_expand_wave1")
    return dfly2_model.bfs_hc_expand_wave1(
        state,
        int(draft_idx),
        root_fork_tokens,
        embed_fn,
    )


# ============================================================================
# Probe P-2P Gate (Strictly for 7.20 GiB OOD Full-Backbone 2-Pass!)
# ============================================================================


@dataclass
class ProbeP2PGate:
    """Gate isolating Probe P-2P to OOD 7.20 GiB full-backbone 2-pass ONLY."""

    ood_backbone_2pass_enabled: bool = False
    probe_p2p_approved: bool = False
    backbone_vram_gib: float = 7.20

    def allow_ood_two_pass(self) -> bool:
        """True ONLY when explicitly enabled AND Probe P-2P gate has passed."""
        return bool(self.ood_backbone_2pass_enabled and self.probe_p2p_approved)

    def requires_det_graft_and_fresh_u2(self, *, uses_future_spine: bool) -> bool:
        """Binding Pass-2 Law applies whenever future spine tokens inform forks/f_root."""
        return bool(uses_future_spine or self.allow_ood_two_pass())

    def wave1_in_dist_bfs_hc_allowed(self, draft_idx: int, *, block_size: int = 6) -> bool:
        """Wave-1 in-dist 1P BFS-HC NEVER needs Probe P-2P (zero C_{j+2:5} lookahead)."""
        return bfs_hc_check_slot_bounds(draft_idx, block_size=block_size, strict_wave1=(block_size <= 6))
