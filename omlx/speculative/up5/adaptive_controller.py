# SPDX-License-Identifier: MIT
"""Campaign UP-5 Pillar UP5-P4: Pure-Python Adaptive Controller (Linux-safe).

Mirrors `omlx/native/deepseek_v41_metal41/spec/up5_adaptive_controller.{h,cpp}`
with ZERO hard imports of `mlx`, `torch`, or macOS-only `.so` extensions:
  - Exact shift-invariant `H_inf = lse - max` and streaming `H_1 = log(S) - U/S`
  - `w02` Fast K-Coupled Hull over 13-point tile lattice `{16..512}`, `k1 in 0..15`,
    with `M <= m_s` Mode-A sub-snap check and unlimited residual fill
  - Hard coupled AdaServe SLO: `T_verify(B, M, max_ctx, has_tree) + T_draft(B_d, k1) <= slo_ms`
  - Unified `p=9` RLS (`max_ctx`, `mean_ctx`, `E_uniq`) + `40`-cell `(8x5x8)` residual LUT (`2,000 B`)
  - Uncensored `HierPlatt` + Online Logistic Calibeating (`ICML 2023`) + per-`domain_segment`
    banking + CUSUM drift reset + `BSS <= 0.02` bucket-collapse fallback (`ICSE 2025`)
  - Better-Wheel `E2` zero-bookkeeping `K=0` wake-up state machine (`RT2-D5-07`)
"""

from __future__ import annotations

import heapq
import importlib
import math
import sys
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

# ============================================================================
# 1. CANONICAL UP5-P4 CONSTANTS (matching include/v41_up5_controller_abi.h)
# ============================================================================
CONF_LOGITS_MAX_K = 32
VERIFY_CAPTURE_CAP_M = 512
MAX_BATCH = 32
MAX_BLOCK_SIZE = 16
MAX_R_PER_SLOT = 32
TILE_LATTICE_13: tuple[int, ...] = (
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

RLS_DIM = 9
LUT_B_BUCKETS = 8
LUT_CTX_BUCKETS = 5
LUT_TILE_BINS = 8
LUT_CELLS = LUT_B_BUCKETS * LUT_CTX_BUCKETS  # 40
RLS_STATE_BYTES = (RLS_DIM * 8) + (RLS_DIM * RLS_DIM * 8) + (LUT_CELLS * LUT_TILE_BINS * 4)  # 2,000

DEFAULT_ADASERVE_SLO_MS = 200.0
BSS_WINDOW_SIZE = 64
BSS_COLLAPSE_THRESHOLD = 0.02
CUSUM_THRESHOLD = 1.80
CUSUM_SLACK = 0.12
CUSUM_BOOST_LR = 0.45
BASE_LR = 0.08
CALIB_BINS = 10

K0_MIN_PROBE_INTERVAL = 8
K0_MAX_PROBE_INTERVAL = 512
K0_STEALTH_CAP_1PCT = 69
K0_COOLDOWN_BASE = 32
K0_COOLDOWN_MAX = 256
K0_SAM_TRIGGER_LEN = 4
K0_MIN_STEPS_FOR_DELTA_H1 = 4
K0_DELTA_H1_TRIGGER = -0.55
K0_DELTA_H1_REARM = -0.15
K0_H1_EMA_SLOW_DECAY = 0.94
K0_H1_EMA_SLOW_ALPHA = 0.06


def load_up5_native_controller() -> Any | None:
    """Optional loader for compiled C++20 `_up5_adaptive_controller` extension."""
    try:
        return importlib.import_module("_up5_adaptive_controller")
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
                return importlib.import_module("_up5_adaptive_controller")
            except ImportError:
                continue
    return None


# ============================================================================
# 2. SHIFT-INVARIANT ENTROPY HELPERS (ZERO CANCELLATION)
# ============================================================================
def entropy_h_inf(lse: float, max_val: float) -> float:
    """Exact min-entropy H_inf(p) = -log(p_max) = lse - max_val >= 0 (matching domain!)."""
    if not math.isfinite(lse) or not math.isfinite(max_val):
        return 0.0
    h = float(lse) - float(max_val)
    return h if h > 0.0 else 0.0


def entropy_h1_from_su(sum_exp: float, sum_u: float) -> float:
    """Exact streaming Shannon entropy H_1(p) = log(S) - U/S >= 0 (330x less cancellation)."""
    if not math.isfinite(sum_exp) or not math.isfinite(sum_u) or sum_exp <= 0.0:
        return 0.0
    safe_s = max(float(sum_exp), 1e-38)
    h = math.log(safe_s) - (float(sum_u) / safe_s)
    if not math.isfinite(h) or h <= 0.0:
        return 0.0
    return h


def entropy_h_inf_from_logits(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Reference shift-invariant H_inf from raw logits at active temperature."""
    if not logits:
        return 0.0
    inv_t = 1.0 / temperature if temperature > 0.0 else 1.0
    vals = [float(z) * inv_t for z in logits if math.isfinite(float(z))]
    if not vals:
        return 0.0
    z_max = max(vals)
    sum_exp = sum(math.exp(v - z_max) for v in vals)
    lse = z_max + math.log(max(sum_exp, 1e-38))
    return entropy_h_inf(lse, z_max)


def entropy_h1_from_logits(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Reference streaming H_1 = log(S) - U/S from raw logits at active temperature."""
    if not logits:
        return 0.0
    inv_t = 1.0 / temperature if temperature > 0.0 else 1.0
    vals = [float(z) * inv_t for z in logits if math.isfinite(float(z))]
    if not vals:
        return 0.0
    z_max = max(vals)
    sum_exp = 0.0
    sum_u = 0.0
    for v in vals:
        d = v - z_max
        e = math.exp(d)
        sum_exp += e
        sum_u += d * e
    return entropy_h1_from_su(sum_exp, sum_u)


# ============================================================================
# 3. ANALYTICAL BASE-RT2 COST MODEL & 13-POINT TILE LATTICE
# ============================================================================
def _interp_piecewise(
    x: float,
    xs: Sequence[float],
    ys: Sequence[float],
    tail_slope: float,
) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1] + (x - xs[-1]) * tail_slope
    for i in range(len(xs) - 1):
        if x <= xs[i + 1]:
            denom = xs[i + 1] - xs[i]
            t = (x - xs[i]) / denom if denom > 0.0 else 0.0
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def base_rt2_verify_ms(
    batch_size: int,
    m_total: int,
    mean_ctx: float = 128.0,
    max_ctx: float = 128.0,
    max_ctx_weight: float = 0.5,
    is_stochastic: bool = False,
    has_tree: bool = False,
    verify_ema_scale: float = 1.0,
) -> float:
    b = max(1, int(batch_size))
    m = max(b, int(m_total))
    w = max(0.0, min(1.0, float(max_ctx_weight)))
    eff_ctx = (1.0 - w) * float(mean_ctx) + w * float(max_ctx) if max_ctx >= 0.0 else float(mean_ctx)
    ctx_k = max(0.0, (eff_ctx - 128.0) / 1024.0)
    scale = max(0.5, min(2.0, float(verify_ema_scale)))

    r1_bs = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0)
    r1_ms = (17.60, 26.50, 37.29, 45.99, 52.55, 57.30, 71.00, 76.00)
    if m == b:
        base = _interp_piecewise(float(b), r1_bs, r1_ms, 0.5625)
        ctx = 0.042 * ctx_k * (float(b) ** 0.55)
        st = (0.28 + 0.015 * float(b)) if is_stochastic else 0.0
        return (base + ctx + st) * scale

    xs = (
        1.0,
        2.0,
        4.0,
        6.0,
        8.0,
        12.0,
        16.0,
        24.0,
        32.0,
        48.0,
        64.0,
        96.0,
        128.0,
        144.0,
        192.0,
        256.0,
        320.0,
        384.0,
        512.0,
    )
    ys = (
        17.60,
        26.50,
        36.80,
        45.90,
        49.00,
        56.50,
        65.00,
        75.50,
        81.50,
        111.12,
        122.00,
        142.50,
        163.74,
        173.50,
        199.94,
        228.05,
        255.00,
        282.50,
        322.00,
    )
    base = _interp_piecewise(float(m), xs, ys, 0.48)
    cliff = 0.0
    if 193 <= m <= 207:
        cliff = 5.98
    elif 257 <= m <= 268:
        cliff = 4.80
    ratio = max(1.0, float(m) / float(b))
    ctx_ms = 0.048 * ctx_k * (float(b) ** 0.52) * (1.0 + 0.14 * math.log2(ratio))
    stoch_ms = (0.54 + 0.012 * float(m)) if is_stochastic else 0.0
    tree_ms = 0.35 if has_tree else 0.0
    r1_floor = _interp_piecewise(float(b), r1_bs, r1_ms, 0.5625) + 0.042 * ctx_k * (float(b) ** 0.55)
    return max(r1_floor, base + cliff + ctx_ms + stoch_ms + tree_ms) * scale


def draft_dfly2_native_ms(b_draft: int, k1_cap: int, block_size: int = 16) -> float:
    if b_draft <= 0 or k1_cap <= 0:
        return 0.0
    b_f = float(b_draft)
    k_f = float(min(int(k1_cap), max(1, int(block_size) - 1)))
    blk_scale = 1.0 if block_size >= 16 else float(block_size) / 16.0
    base_fixed = 2.15 + 0.25 * math.sqrt(b_f)
    k_term = (0.14 + 0.011 * b_f) * k_f
    b_term = 0.145 * b_f
    bw_adj = -0.75 * (1.0 - blk_scale) if blk_scale < 1.0 else 0.0
    return max(0.0, base_fixed + k_term + b_term + bw_adj)


def build_tile_lattice_13(batch_size: int, m_hard_cap: int = VERIFY_CAPTURE_CAP_M) -> list[int]:
    cap = min(int(m_hard_cap), VERIFY_CAPTURE_CAP_M)
    snaps: list[int] = []
    if batch_size <= 8:
        fine_hi = min(32, cap)
        for m in range(batch_size + 1, fine_hi + 1):
            snaps.append(m)
    for s in TILE_LATTICE_13:
        if batch_size < s <= cap and (not snaps or s > snaps[-1]):
            snaps.append(s)
    return snaps


# ============================================================================
# 4. UNIFIED p=9 RLS (max_ctx, mean_ctx, E_uniq) + 40-CELL LUT (2,000 B)
# ============================================================================
class RlsLatencyModel9:
    def __init__(self, lam: float = 0.995, ridge: float = 1e-3) -> None:
        self.lam = max(0.90, min(0.9999, float(lam)))
        self.ridge = max(1e-6, float(ridge))
        self.theta: list[float] = [0.0] * RLS_DIM
        p0 = 1.0 / self.ridge
        self.P: list[list[float]] = [
            [p0 if i == j else 0.0 for j in range(RLS_DIM)] for i in range(RLS_DIM)
        ]
        self.lut: list[float] = [0.0] * (LUT_CELLS * LUT_TILE_BINS)
        self.update_count = 0
        self.verify_ema_scale = 1.0

    def reset(self, lam: float = 0.995, ridge: float = 1e-3) -> None:
        self.__init__(lam=lam, ridge=ridge)

    @staticmethod
    def build_features(
        batch_size: int,
        m_total: int,
        mean_ctx: float,
        max_ctx: float,
        e_uniq: float = 0.0,
    ) -> list[float]:
        b = float(max(1, int(batch_size)))
        m_int = max(int(batch_size), int(m_total))
        m = float(m_int)
        c_mean = max(0.0, (float(mean_ctx) - 128.0) / 1024.0)
        c_max = max(0.0, (float(max_ctx) - 128.0) / 1024.0)
        return [
            1.0,
            b,
            m,
            max(0.0, m - 192.0),
            float((m_int + 63) // 64),
            m * c_mean,
            b * c_mean,
            b * c_max,
            max(0.0, float(e_uniq)),
        ]

    @staticmethod
    def b_bucket(batch_size: int) -> int:
        for i, hi in enumerate((1, 2, 4, 6, 8, 16, 24)):
            if batch_size <= hi:
                return i
        return 7

    @staticmethod
    def max_ctx_bucket(max_ctx: float) -> int:
        for i, hi in enumerate((4096.0, 16384.0, 65536.0, 262144.0)):
            if max_ctx <= hi:
                return i
        return 4

    @staticmethod
    def tile_bin(m_total: int) -> int:
        for i, hi in enumerate((32, 64, 128, 192, 256, 320, 384)):
            if m_total <= hi:
                return i
        return 7

    @classmethod
    def lut_index(cls, batch_size: int, max_ctx: float, m_total: int) -> int:
        cell = cls.b_bucket(batch_size) * LUT_CTX_BUCKETS + cls.max_ctx_bucket(max_ctx)
        return cell * LUT_TILE_BINS + cls.tile_bin(m_total)

    def predict_raw(
        self,
        batch_size: int,
        m_total: int,
        mean_ctx: float,
        max_ctx: float,
        e_uniq: float = 0.0,
    ) -> float:
        phi = self.build_features(batch_size, m_total, mean_ctx, max_ctx, e_uniq)
        y = sum(self.theta[i] * phi[i] for i in range(RLS_DIM))
        return y + self.lut[self.lut_index(batch_size, max_ctx, m_total)]

    def predict_ms(
        self,
        batch_size: int,
        m_total: int,
        mean_ctx: float,
        max_ctx: float,
        e_uniq: float = 0.0,
        is_stochastic: bool = False,
        has_tree: bool = False,
        max_ctx_weight: float = 0.5,
    ) -> float:
        if self.update_count < 16:
            return base_rt2_verify_ms(
                batch_size,
                m_total,
                mean_ctx,
                max_ctx,
                max_ctx_weight,
                is_stochastic,
                has_tree,
                self.verify_ema_scale,
            )
        pred = self.predict_raw(batch_size, m_total, mean_ctx, max_ctx, e_uniq)
        floor_ms = base_rt2_verify_ms(
            batch_size, batch_size, mean_ctx, max_ctx, max_ctx_weight, False, False, 0.5
        )
        stoch_ms = (0.54 + 0.012 * float(m_total)) if is_stochastic else 0.0
        tree_ms = 0.35 if has_tree else 0.0
        out = max(floor_ms, pred + stoch_ms + tree_ms)
        if not math.isfinite(out):
            return base_rt2_verify_ms(
                batch_size,
                m_total,
                mean_ctx,
                max_ctx,
                max_ctx_weight,
                is_stochastic,
                has_tree,
                self.verify_ema_scale,
            )
        return out

    def update(
        self,
        batch_size: int,
        m_total: int,
        mean_ctx: float,
        max_ctx: float,
        e_uniq: float,
        observed_ms: float,
    ) -> None:
        if not math.isfinite(observed_ms) or observed_ms <= 0.0:
            return
        phi = self.build_features(batch_size, m_total, mean_ctx, max_ctx, e_uniq)
        p_phi = [sum(self.P[i][j] * phi[j] for j in range(RLS_DIM)) for i in range(RLS_DIM)]
        denom = self.lam + sum(phi[i] * p_phi[i] for i in range(RLS_DIM))
        if not math.isfinite(denom) or denom <= 1e-12:
            return
        pred_lin = sum(self.theta[i] * phi[i] for i in range(RLS_DIM))
        err = float(observed_ms) - pred_lin
        inv_d = 1.0 / denom
        k_vec = [p_phi[i] * inv_d for i in range(RLS_DIM)]
        for i in range(RLS_DIM):
            self.theta[i] += k_vec[i] * err
        inv_lam = 1.0 / self.lam
        p_new = [
            [(self.P[i][j] - k_vec[i] * p_phi[j]) * inv_lam for j in range(RLS_DIM)]
            for i in range(RLS_DIM)
        ]
        for i in range(RLS_DIM):
            for j in range(i, RLS_DIM):
                v = 0.5 * (p_new[i][j] + p_new[j][i])
                if i == j and (not math.isfinite(v) or v < 1e-6):
                    v = 1e-6
                v = max(-1e6, min(1e6, v))
                self.P[i][j] = v
                self.P[j][i] = v

        new_lin = sum(self.theta[i] * phi[i] for i in range(RLS_DIM))
        post_res = max(-25.0, min(25.0, float(observed_ms) - new_lin))
        li = self.lut_index(batch_size, max_ctx, m_total)
        self.lut[li] = 0.85 * self.lut[li] + 0.15 * post_res

        ref_ms = base_rt2_verify_ms(batch_size, m_total, mean_ctx, max_ctx, 0.5, False, False, 1.0)
        if ref_ms > 0.1:
            ratio = max(0.5, min(2.0, float(observed_ms) / ref_ms))
            self.verify_ema_scale = max(0.5, min(2.0, 0.90 * self.verify_ema_scale + 0.10 * ratio))
        self.update_count += 1


# ============================================================================
# 5. FAST K-COUPLED HULL OPTIMIZER (w02, 13-POINT LATTICE, AdaServe SLO)
# ============================================================================
@dataclass(frozen=True)
class SlotAction:
    m_rows: int = 1
    k_neural_p1: int = 0
    tree_nodes: int = 0
    n_loops: int = 0
    exp_tau: float = 1.0


@dataclass
class FastHullPlan:
    batch_size: int
    m_total: int
    b_draft: int
    k1_actual: int
    ops_count: int
    has_tree: bool
    slo_ok: bool
    exp_tau: float
    verify_ms: float
    draft_ms: float
    total_ms: float
    tps: float
    chosen_idx: list[int] = field(default_factory=list)
    chosen: list[SlotAction] = field(default_factory=list)


def plan_fast_k_coupled(
    menus: Sequence[Sequence[SlotAction]],
    mean_ctx: float = 128.0,
    max_ctx: float = 128.0,
    is_stochastic: bool = False,
    slo_ms: float = DEFAULT_ADASERVE_SLO_MS,
    m_hard_cap: int = VERIFY_CAPTURE_CAP_M,
    block_size: int = MAX_BLOCK_SIZE,
    max_ctx_weight: float = 0.5,
    rls: RlsLatencyModel9 | None = None,
    e_uniq: float = 0.0,
) -> FastHullPlan:
    b = len(menus)
    if b == 0:
        return FastHullPlan(0, 0, 0, 0, 0, False, True, 0.0, 0.0, 0.0, 0.0, 0.0)

    def _eval_verify(m_val: int, has_tree: bool) -> float:
        if rls is not None and rls.update_count >= 16:
            return rls.predict_ms(
                b, m_val, mean_ctx, max_ctx, e_uniq, is_stochastic, has_tree, max_ctx_weight
            )
        return base_rt2_verify_ms(
            b, m_val, mean_ctx, max_ctx, max_ctx_weight, is_stochastic, has_tree
        )

    base_chosen = [m[0] if m else SlotAction() for m in menus]
    base_v = _eval_verify(b, False)
    best = FastHullPlan(
        batch_size=b,
        m_total=b,
        b_draft=0,
        k1_actual=0,
        ops_count=0,
        has_tree=False,
        slo_ok=base_v <= slo_ms,
        exp_tau=float(b),
        verify_ms=base_v,
        draft_ms=0.0,
        total_ms=base_v,
        tps=float(b) / base_v if base_v > 0.0 else 0.0,
        chosen_idx=[0] * b,
        chosen=list(base_chosen),
    )

    snaps = build_tile_lattice_13(b, m_hard_cap)
    if not snaps:
        return best

    v_min_snap = _eval_verify(snaps[0], False)
    ops = 0

    for k1_cap in range(block_size):
        if k1_cap > 0 and (v_min_snap + draft_dfly2_native_ms(1, k1_cap, block_size) > slo_ms):
            continue

        best_idx_by_m: list[dict[int, int]] = []
        best_val_by_m: list[dict[int, float]] = []
        slot_max_r: list[int] = []
        hulls: list[list[tuple[int, int, float]]] = []
        sum_base_m = 0
        sum_max_m = 0

        for i in range(b):
            menu = menus[i]
            bm_i: dict[int, int] = {}
            bm_v: dict[int, float] = {}
            mr = 1
            for a_idx, act in enumerate(menu):
                if act.n_loops > 1:
                    continue
                r = max(1, min(MAX_R_PER_SLOT, act.m_rows))
                k_eff = 0 if act.n_loops == 0 else min(act.k_neural_p1, block_size - 1)
                if k_eff > k1_cap:
                    continue
                # Match C++20 per-action penalty (0.004 + 0.0015 * k_eff) for exact parity!
                pen = (0.004 + 0.0015 * float(k_eff)) if (act.n_loops >= 1 and k_eff > 0) else 0.0
                v = float(act.exp_tau) - pen
                if r not in bm_v or v > bm_v[r]:
                    bm_v[r] = v
                    bm_i[r] = a_idx
                    if r > mr:
                        mr = r
                ops += 1
            if 1 not in bm_i:
                bm_i[1] = 0
                bm_v[1] = float(menu[0].exp_tau) if menu else 1.0
            best_idx_by_m.append(bm_i)
            best_val_by_m.append(bm_v)
            slot_max_r.append(mr)
            sum_max_m += mr

            hull: list[tuple[int, int, float]] = []
            for r in sorted(bm_i.keys()):
                y = bm_v[r]
                while len(hull) >= 2:
                    m1, _, y1 = hull[-2]
                    m2, _, y2 = hull[-1]
                    if (y - y2) / (r - m2) >= (y2 - y1) / (m2 - m1):
                        hull.pop()
                    else:
                        break
                if hull and y <= hull[-1][2]:
                    continue
                hull.append((r, bm_i[r], y))
                ops += 1
            hulls.append(hull)
            sum_base_m += hull[0][0]

        heap: list[tuple[float, int, int]] = []
        for i in range(b):
            h = hulls[i]
            if len(h) > 1:
                slope = (h[1][2] - h[0][2]) / (h[1][0] - h[0][0])
                heapq.heappush(heap, (-slope, i, 1))

        chosen_h = [0] * b
        cur_m = sum_base_m
        last_eval_m = 0

        for m_s in snaps:
            while heap:
                _, slot, nxt = heap[0]
                h = hulls[slot]
                prev_hi = chosen_h[slot]
                dm = h[nxt][0] - h[prev_hi][0]
                if cur_m + dm > m_s:
                    break
                heapq.heappop(heap)
                cur_m += dm
                chosen_h[slot] = nxt
                ops += 1
                if nxt + 1 < len(h):
                    slope = (h[nxt + 1][2] - h[nxt][2]) / (h[nxt + 1][0] - h[nxt][0])
                    heapq.heappush(heap, (-slope, slot, nxt + 1))

            cand_idx = [hulls[i][chosen_h[i]][1] for i in range(b)]
            cm = cur_m
            rem = max(0, m_s - cm)
            while rem > 0:
                best_gain = 0.0
                best_slot = -1
                best_r_new = 0
                best_dm = 0
                for i in range(b):
                    cur_a = cand_idx[i]
                    r0 = menus[i][cur_a].m_rows if cur_a < len(menus[i]) else hulls[i][chosen_h[i]][0]
                    v0 = best_val_by_m[i].get(r0, -1e18)
                    hi_r = min(slot_max_r[i], r0 + rem)
                    bm_i = best_idx_by_m[i]
                    bm_v = best_val_by_m[i]
                    for r in range(r0 + 1, hi_r + 1):
                        if r not in bm_i:
                            continue
                        gain = bm_v[r] - v0
                        if gain > best_gain + 1e-12:
                            best_gain = gain
                            best_slot = i
                            best_r_new = r
                            best_dm = r - r0
                        ops += 1
                if best_slot < 0:
                    break
                cand_idx[best_slot] = best_idx_by_m[best_slot][best_r_new]
                cm += best_dm
                rem -= best_dm

            if cm == last_eval_m and k1_cap == 0 and sum_max_m < m_s:
                continue
            last_eval_m = cm

            b_d = 0
            k1_act = 0
            has_tree = False
            ctau = 0.0
            cand_acts: list[SlotAction] = []
            for i in range(b):
                act = menus[i][cand_idx[i]] if cand_idx[i] < len(menus[i]) else SlotAction()
                cand_acts.append(act)
                ctau += float(act.exp_tau)
                if act.n_loops >= 1 and act.k_neural_p1 > 0:
                    b_d += 1
                    k1_act = max(k1_act, min(act.k_neural_p1, block_size - 1))
                if act.tree_nodes > 0:
                    has_tree = True

            t_ver = _eval_verify(cm, has_tree)
            t_dft = draft_dfly2_native_ms(b_d, k1_act, block_size)
            t_tot = t_ver + t_dft
            slo_ok = t_tot <= slo_ms
            tps = ctau / t_tot if t_tot > 0.0 else 0.0
            if slo_ok and (not best.slo_ok or tps > best.tps + 1e-12):
                best = FastHullPlan(
                    batch_size=b,
                    m_total=cm,
                    b_draft=b_d,
                    k1_actual=k1_act,
                    ops_count=ops,
                    has_tree=has_tree,
                    slo_ok=True,
                    exp_tau=ctau,
                    verify_ms=t_ver,
                    draft_ms=t_dft,
                    total_ms=t_tot,
                    tps=tps,
                    chosen_idx=list(cand_idx),
                    chosen=cand_acts,
                )

            if k1_cap == 0 and sum_max_m <= m_s:
                break

    best.ops_count = ops
    return best


# ============================================================================
# 6. UNCENSORED HierPlatt + ONLINE LOGISTIC CALIBEATING + CUSUM + BSS <= 0.02
# ============================================================================
@dataclass
class _CalibBank:
    a: float = 1.0
    b: float = 0.0
    bin_count: list[float] = field(default_factory=lambda: [0.0] * CALIB_BINS)
    bin_pos: list[float] = field(default_factory=lambda: [0.0] * CALIB_BINS)
    cusum_pos: float = 0.0
    cusum_neg: float = 0.0
    ref_p_ema: float = 0.5
    n_obs: int = 0
    cusum_resets: int = 0
    bss_trips: int = 0
    boost_steps: int = 0
    bss_fallback_active: bool = False
    ring: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=BSS_WINDOW_SIZE))


class UncensoredHierPlattCalibeater:
    def __init__(self) -> None:
        self._banks: dict[tuple[int, bool], _CalibBank] = {}
        self.skipped_mode_a = 0
        self.skipped_grammar = 0
        self.skipped_censored = 0

    def reset(self) -> None:
        self._banks.clear()
        self.skipped_mode_a = 0
        self.skipped_grammar = 0
        self.skipped_censored = 0

    def _bank(self, domain_seg: int, is_stochastic: bool) -> _CalibBank:
        key = (int(domain_seg), bool(is_stochastic))
        bk = self._banks.get(key)
        if bk is None:
            bk = _CalibBank()
            self._banks[key] = bk
        return bk

    @staticmethod
    def _sigmoid(x: float) -> float:
        xc = max(-20.0, min(20.0, x))
        return 1.0 / (1.0 + math.exp(-xc))

    @staticmethod
    def _prob_bin(p: float) -> int:
        pc = max(0.0, min(0.999999, p))
        return min(CALIB_BINS - 1, int(pc * CALIB_BINS))

    @staticmethod
    def _window_bss(st: _CalibBank) -> float:
        n = len(st.ring)
        if n < 16:
            return 1.0
        bs = sum((p - y) * (p - y) for p, y in st.ring)
        y_bar = sum(y for _, y in st.ring) / n
        bs_ref = sum((y - y_bar) * (y - y_bar) for _, y in st.ring)
        if bs_ref <= 1e-9:
            return 1.0 if bs <= 1e-6 else -1.0
        return 1.0 - (bs / bs_ref)

    def bss(self, domain_seg: int, is_stochastic: bool) -> float:
        return self._window_bss(self._bank(domain_seg, is_stochastic))

    def bank(self, domain_seg: int, is_stochastic: bool) -> _CalibBank:
        return self._bank(domain_seg, is_stochastic)

    def predict(self, domain_seg: int, conf_logit: float, is_stochastic: bool) -> tuple[float, float, bool]:
        st = self._bank(domain_seg, is_stochastic)
        z = float(conf_logit) if math.isfinite(conf_logit) else 0.0
        p_platt = self._sigmoid(st.a * z + st.b)
        bss_val = self._window_bss(st)
        if len(st.ring) >= 16 and bss_val <= BSS_COLLAPSE_THRESHOLD:
            return max(0.02, min(0.98, st.ref_p_ema)), bss_val, True
        bi = self._prob_bin(p_platt)
        cnt = st.bin_count[bi]
        if cnt >= 1.0:
            p_bin = st.bin_pos[bi] / cnt
            w = cnt / (cnt + 4.0)
            p_out = max(0.01, min(0.99, (1.0 - w) * p_platt + w * p_bin))
            return p_out, bss_val, False
        return max(0.01, min(0.99, p_platt)), bss_val, False

    def observe(
        self,
        domain_seg: int,
        conf_logit: float,
        accepted: bool,
        is_stochastic: bool,
        is_mode_a: bool = False,
        is_grammar_forced: bool = False,
    ) -> bool:
        if is_mode_a:
            self.skipped_mode_a += 1
            return False
        if is_grammar_forced:
            self.skipped_grammar += 1
            return False
        if not math.isfinite(conf_logit):
            return False

        st = self._bank(domain_seg, is_stochastic)
        y = 1.0 if accepted else 0.0
        z = max(-20.0, min(20.0, float(conf_logit)))
        p_cur, _, _ = self.predict(domain_seg, z, is_stochastic)
        err = y - p_cur

        st.ring.append((p_cur, y))
        st.ref_p_ema = 0.95 * st.ref_p_ema + 0.05 * y

        cur_bss = self._window_bss(st)
        if len(st.ring) >= 16 and cur_bss <= BSS_COLLAPSE_THRESHOLD:
            st.bss_fallback_active = True
            st.bss_trips += 1
        else:
            st.bss_fallback_active = False

        # CUSUM shift reset: flush stale calibeating bins AND boost lr!
        st.cusum_pos = max(0.0, st.cusum_pos + err - CUSUM_SLACK)
        st.cusum_neg = max(0.0, st.cusum_neg - err - CUSUM_SLACK)
        if st.cusum_pos > CUSUM_THRESHOLD or st.cusum_neg > CUSUM_THRESHOLD:
            st.cusum_pos = 0.0
            st.cusum_neg = 0.0
            st.bin_count = [0.0] * CALIB_BINS
            st.bin_pos = [0.0] * CALIB_BINS
            st.boost_steps = 12
            st.cusum_resets += 1

        lr = CUSUM_BOOST_LR if st.boost_steps > 0 else BASE_LR
        if st.boost_steps > 0:
            st.boost_steps -= 1
        p_platt = self._sigmoid(st.a * z + st.b)
        grad = p_platt - y
        st.a = max(0.05, min(6.0, st.a - lr * (grad * z + 1e-3 * (st.a - 1.0))))
        st.b = max(-6.0, min(6.0, st.b - lr * (grad + 1e-3 * st.b)))

        bi = self._prob_bin(p_platt)
        st.bin_count[bi] = st.bin_count[bi] * 0.99 + 1.0
        st.bin_pos[bi] = st.bin_pos[bi] * 0.99 + y
        st.n_obs += 1
        return True

    def observe_prefix(
        self,
        domain_seg: int,
        conf_logits: Sequence[float],
        k_used: int,
        acc_draft: int,
        is_stochastic: bool,
        is_mode_a: bool = False,
        is_grammar_forced: bool = False,
    ) -> int:
        avail = min(max(0, int(k_used)), len(conf_logits))
        if avail <= 0:
            return 0
        if is_mode_a:
            self.skipped_mode_a += avail
            return 0
        if is_grammar_forced:
            self.skipped_grammar += avail
            return 0
        n_ver = min(avail, max(0, int(acc_draft)) + 1)
        if avail > n_ver:
            self.skipped_censored += avail - n_ver
        obs = 0
        for j in range(n_ver):
            if self.observe(domain_seg, float(conf_logits[j]), j < acc_draft, is_stochastic, False, False):
                obs += 1
        return obs


# ============================================================================
# 7. BETTER-WHEEL E2 ZERO-BOOKKEEPING K=0 WAKE-UP STATE MACHINE (RT2-D5-07)
# ============================================================================
class K0WakeReason(IntEnum):
    NONE = 0
    SAM_MODE_A = 1
    STRUCT = 2
    DELTA_H1 = 3
    PERIODIC = 4
    CONFIRM_R3 = 5


@dataclass(frozen=True)
class K0WakeDecision:
    wake: bool
    r_probe: int
    reset_backoff: bool
    reason: K0WakeReason


class K0WakeController:
    def __init__(self, n_cap_stealth: int = 0) -> None:
        self.reset(n_cap_stealth=n_cap_stealth)

    def reset(self, n_cap_stealth: int = 0) -> None:
        self.tripped = False
        self.h1_ema_init = False
        self.h1_delta_armed = True
        self.confirm_r3_pending = False
        self.steps_in_trip = 0
        self.fail_streak = 0
        self.delta_fail_streak = 0
        self.probe_interval = K0_MIN_PROBE_INTERVAL
        self.delta_cooldown = 0
        self.n_cap_stealth = int(n_cap_stealth)
        self.h1_ema_slow = 0.0

    def trip(self, init_h1: float = 0.0) -> None:
        self.tripped = True
        self.confirm_r3_pending = False
        self.steps_in_trip = 0
        self.fail_streak = 0
        self.delta_fail_streak = 0
        self.probe_interval = K0_MIN_PROBE_INTERVAL
        self.delta_cooldown = 0
        self.h1_delta_armed = True
        if math.isfinite(init_h1) and init_h1 >= 0.0:
            self.h1_ema_slow = float(init_h1)
            self.h1_ema_init = True

    def step(
        self,
        h1_cur: float,
        sam_sa_match_len: int = 0,
        struct_tag_hit: bool = False,
        grammar_forced_entry: bool = False,
        new_request: bool = False,
    ) -> K0WakeDecision:
        h1 = float(h1_cur) if (math.isfinite(h1_cur) and h1_cur >= 0.0) else 0.0
        if not self.h1_ema_init:
            self.h1_ema_slow = h1
            self.h1_ema_init = True
        dh1 = h1 - self.h1_ema_slow
        if dh1 > K0_DELTA_H1_REARM:
            self.h1_delta_armed = True
        self.h1_ema_slow = K0_H1_EMA_SLOW_DECAY * self.h1_ema_slow + K0_H1_EMA_SLOW_ALPHA * h1

        if not self.tripped:
            return K0WakeDecision(False, 1, False, K0WakeReason.NONE)

        if self.confirm_r3_pending:
            self.confirm_r3_pending = False
            return K0WakeDecision(True, 3, False, K0WakeReason.CONFIRM_R3)

        if self.delta_cooldown > 0:
            self.delta_cooldown -= 1

        if struct_tag_hit or grammar_forced_entry or new_request:
            return K0WakeDecision(True, 3, True, K0WakeReason.STRUCT)
        if sam_sa_match_len >= K0_SAM_TRIGGER_LEN:
            return K0WakeDecision(True, 0, True, K0WakeReason.SAM_MODE_A)
        if (
            self.h1_delta_armed
            and self.delta_cooldown == 0
            and self.steps_in_trip >= K0_MIN_STEPS_FOR_DELTA_H1
            and dh1 < K0_DELTA_H1_TRIGGER
        ):
            self.h1_delta_armed = False
            return K0WakeDecision(True, 2, False, K0WakeReason.DELTA_H1)

        eff_int = (
            min(self.probe_interval, self.n_cap_stealth)
            if self.n_cap_stealth > 0
            else self.probe_interval
        )
        if self.steps_in_trip >= eff_int:
            return K0WakeDecision(True, 2, False, K0WakeReason.PERIODIC)

        self.steps_in_trip += 1
        return K0WakeDecision(False, 1, False, K0WakeReason.NONE)

    def observe_probe_outcome(
        self,
        reason: K0WakeReason,
        acc_draft: int,
        confirm_hit_ok: bool = True,
    ) -> None:
        if reason == K0WakeReason.SAM_MODE_A:
            if acc_draft >= 2:
                self.tripped = False
                self.fail_streak = 0
                self.delta_fail_streak = 0
                self.probe_interval = K0_MIN_PROBE_INTERVAL
                self.delta_cooldown = 0
                self.confirm_r3_pending = False
            self.steps_in_trip = 0
            return

        if reason == K0WakeReason.STRUCT:
            if acc_draft >= 1:
                self.tripped = False
                self.fail_streak = 0
                self.delta_fail_streak = 0
                self.probe_interval = K0_MIN_PROBE_INTERVAL
                self.delta_cooldown = 0
                self.confirm_r3_pending = False
            else:
                self.fail_streak += 1
                self.probe_interval = min(
                    K0_MAX_PROBE_INTERVAL,
                    K0_MIN_PROBE_INTERVAL << min(self.fail_streak, 6),
                )
            self.steps_in_trip = 0
            return

        if reason == K0WakeReason.CONFIRM_R3:
            if acc_draft >= 1 and confirm_hit_ok:
                self.tripped = False
                self.fail_streak = 0
                self.delta_fail_streak = 0
                self.probe_interval = K0_MIN_PROBE_INTERVAL
                self.delta_cooldown = 0
            else:
                self.fail_streak += 1
                self.probe_interval = min(
                    K0_MAX_PROBE_INTERVAL,
                    K0_MIN_PROBE_INTERVAL << min(self.fail_streak, 6),
                )
            self.steps_in_trip = 0
            return

        if reason == K0WakeReason.DELTA_H1:
            if acc_draft >= 1:
                self.confirm_r3_pending = True
            else:
                self.delta_fail_streak += 1
                sh = min(self.delta_fail_streak - 1, 3)
                self.delta_cooldown = min(K0_COOLDOWN_MAX, K0_COOLDOWN_BASE << sh)
            self.steps_in_trip = 0
            return

        if reason == K0WakeReason.PERIODIC:
            if acc_draft >= 1:
                self.confirm_r3_pending = True
            else:
                self.fail_streak += 1
                self.probe_interval = min(
                    K0_MAX_PROBE_INTERVAL,
                    K0_MIN_PROBE_INTERVAL << min(self.fail_streak, 6),
                )
            self.steps_in_trip = 0
