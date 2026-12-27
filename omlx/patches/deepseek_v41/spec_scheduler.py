# SPDX-License-Identifier: MIT
"""Option 3B v3 Speculative Batch Scheduler, Regime-Split Prefill Interleaving,
ReservationFCFS + Easy Backfill, and Pure-Python Off-Executor Text Tokenization.

Implements:
  - O3B-P4/P5: Zero-Loop Ragged `SpecBatchScheduler` wrapping C++20 `_o3b_spec_host`
    (`AdaptiveSpecController`, `TempSplitOnlinePlatt`, `SASAMSpinPool`, `SignedContinuousDRR`),
    with `update_dspark_ring=True` ALWAYS enforced and zero cohort MTP teardowns.
  - O3B-P5 (RT2-D5-02): Regime-Split Non-Destructive Prefill Interleaving:
      * Regime 1 (Cold-Batch Packed Wave): K_pack=4, M_total=4096, SRPF + aging
        `max_wait_chunks=4` (2.3-2.4x faster than 1:1 M_c=512, zero M_c->256 collapse).
      * Regime 2 (Staggered Interleaving): K_pack=4, M_total=1024 (ctx<=64K) /
        512 (ctx>100K) + signed continuous-time DRR (`pf_credit_ms`, ~0.10% error)
        + hard `T_max_prefill_wait_ms` starvation bound.
      * Strictly NO in-pass SLOWeave verify+prefill piggybacking (pruned dead end).
  - O3B-P6 (RT1-D5-12): `ReservationFCFS` + Easy Backfill with exact 40-page
    decode lease per 2,048 tokens, 90% watermark (`28 x 1M` on 655,360 pages),
    and `: queued\\n\\n` SSE keepalive.
  - O3B-P7 (RT2-D5-04): Pure-Python `list[int]` off-executor text tokenization
    (`add_special_tokens=False`, `TOKENIZERS_PARALLELISM=false`, `ids.count(129264) == 0`
    guard; 32L Vision stays 100% untouched on `_mlx_executor`).
"""

from __future__ import annotations

import concurrent.futures
import importlib
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from omlx.patches.deepseek_v41 import hybrid_pd_arbiter as _hybrid_arb
from omlx.patches.mlx_lm_mtp import pctree as _pctree
from omlx.speculative.up5.adaptive_controller import (
    VERIFY_CAPTURE_CAP_M as _UP5_VERIFY_CAPTURE_CAP_M,
    K0WakeController as _Up5K0WakeController,
    RlsLatencyModel9 as _Up5RlsLatencyModel9,
    UncensoredHierPlattCalibeater as _Up5HierPlattCalibeater,
    plan_fast_k_coupled as _up5_plan_fast_k_coupled,
)

# Ensure Rust tokenizers never spawn rayon thread pools that contend with SpinPool / MLX
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Option 3B v3 locked constants (RT1-D5-12 / RT2-D5-02 / RT2-D5-04)
V41_IMAGE_TOKEN_ID = 129264
KV_PAGE_ROWS = 128
# 3x r=2 source layers (L2, L8, L14 -> 3*8 = 24 pg) + 1x r=1 source layer (L20 -> 16 pg) = 40 pg
KV_LEASE_PAGES_PER_2048_TOK = 40
KV_PAGES_PER_1M_PROMPT = 20480
KV_WATERMARK_RATIO = 0.90
QS_SHORT_TOKEN_LIMIT = 8192
QS_RESERVE_PAGES = 2400
MAX_BACKFILLS_AHEAD_OF_HEAD = 4
HIER_SFQ_MIN_SLICE_MS = 500.0
HIER_SFQ_MAX_L_WALL_STARVE_S = 10.0
HIER_SFQ_APC_GPU_SLOTS = 2
HIER_SFQ_APC_GPU_BUDGET = 3  # 2 Q_ml + 1 Q_s explicitly budgeted!
TOKENFLOW_B_MAX = 12
TOKENFLOW_EMA_STEP = 0.05
TOKENFLOW_HYST_LO = 0.50
TOKENFLOW_HYST_HI = 0.68
SSE_QUEUED_KEEPALIVE = ": queued\n\n"

REGIME1_K_PACK = 4
REGIME1_K_PACK_MAX = 32  # UP3-P4 (B3): lifted post-MODE1 (bounded by max_slots - active_decodes - 2)
REGIME1_M_TOTAL = 8192  # UP3-P4: M=8,192 uncontended default (dynamic compute_m_max clamps cleanly)
REGIME1_MAX_WAIT_CHUNKS = 4
REGIME2_K_PACK = 4
REGIME2_M_TOTAL_SHORT = 1024  # ctx <= 64K
REGIME2_M_TOTAL_LONG = 512  # ctx > 100K (and > 64K transition)
REGIME2_SHORT_CTX_LIMIT = 65536
REGIME2_LONG_CTX_THRESHOLD = 100000
K_MAX_BACKFILLS_AHEAD_OF_HEAD = 4  # Mirrors StatePoolManager::try_admit_next (state_pool.mm:1537)


def dlpm_peek_sort_key(
    job: PrefillJob,
    max_wait_chunks: int = REGIME1_MAX_WAIT_CHUNKS,
    *,
    is_first: bool = False,
    peek_score: float = 0.0,
    locality_score: float = 0.0,
) -> tuple[int, int, int, float, int, float, float]:
    """Unified DLPM-PEEK waiting/prefill comparator shared by UP7-P9 and UP7-P10.

    Strict dominance hierarchy:
      1. `aged` (`wait_chunks >= max_wait_chunks`) ALWAYS beats `first`, `PEEK`, and locality.
      2. Among non-aged jobs, `is_first` runs before remaining fresh jobs.
      3. Higher `peek_score` / `locality_score` break ties after SRPF remaining tokens & arrival.
    """
    is_aged = 1 if job.wait_chunks >= max(1, int(max_wait_chunks)) else 0
    return (
        0 if is_aged else 1,
        0 if is_first else 1,
        -int(job.wait_chunks) if is_aged else 0,
        float(job.arrival_time) if is_aged else 0.0,
        int(job.remaining_tokens),
        -float(peek_score),
        -float(locality_score),
    )


def lease_pages_for_output_tokens(num_output_tokens: int) -> int:
    """Dynamic 40-page decode lease scaling per 2,048 generated tokens (UP7-P9 Bug #2)."""
    out = max(0, int(num_output_tokens))
    return ((out // 2048) + 1) * KV_LEASE_PAGES_PER_2048_TOK


# UP2-P11 binding roofline & EcoSpec constants (v3 PILLARS_LOCKED_up2-decode-floor-b1-32_v3)
DRAFT_MAX_NEURAL = 5
R_MAX_NEURAL = DRAFT_MAX_NEURAL + 1  # 6 (v41_metal41_abi.h:137 kDraftMaxNeural=5u)
R_MAX_MODE_A = 12  # kModeAWideMaxK + 1 (Mode A SA+SAM/Trie only)
DEFAULT_CYCLE_MS_SLO_RATIO = 1.15
DEFAULT_LOW_P_ITL_SLO_RATIO = 1.15
ECOSPEC_STD_DU_40L_MIN = 0.60
ECOSPEC_R_PRED_MIN = 0.45
ECOSPEC_FILTERED_MAX_TOP_K = 64
ECOSPEC_GATE_TOPK_SNAPSHOT_BYTES = 40 * 32 * 48  # 61,440 B = 60.0 KiB
ECOSPEC_PL_E_TOK_MIN_BYTES = 15 * 1024 * 1024
ECOSPEC_PL_E_TOK_MAX_BYTES = 237 * 1024 * 1024
ECOSPEC_TIER1_DEFERRED_TO_TRACK2 = True  # 5.0625 MiB strictly Track II / Post-Sparrow-Tab36

# UP3-P4 Binding Constants (M=8,192 + B1..B23 + B8 Option D+C + Zero-Wait S1/S3-EXT/S2fix)
UP3_MIN_MAX_SLOTS = 48
UP3_RECOMMENDED_MAX_SLOTS = 64
UP3_DSPARK_OPTION_D_MAX_SEQS = 64
UP3_DSPARK_OPTION_D_TAIL_ROWS = 128
UP3_MODE1_HARD_GATE_CTX_TOKENS = 65536
UP3_ZERO_WAIT_T_MS = 0.0
UP3_CONTENDED_FLOOR_V41 = 512
UP3_S3_EXT_MIN_QUEUE = 16
UP3_IDX_BLOCKS_SKIP_CTX_LIMIT = 16384
UP3_S3_EXT_CKPT_MIB_NO_IDX = 159.20
UP3_S3_EXT_CKPT_MIB_WITH_IDX = 188.98
UP3_S2FIX_CKPT_MIB_NO_IDX = 159.24
UP3_S2FIX_CKPT_MIB_WITH_IDX = 188.03
UP3_S1_CKPT_MIB = 0.0

UP3_SET24_PROFILES: dict[str, tuple[float, float]] = {
    # (dec_base_set24_gib, slope_kib_per_tok) — matches v41_integrated_forward.h verbatim
    "S13": (0.6515, 192.0),
    "S3": (0.6798, 248.0),
    "S8": (0.9400, 288.0),
}


def load_o3b_spec_host():
    """Load the compiled C++20 `_o3b_spec_host` nanobind==3.1.0 extension."""
    try:
        return importlib.import_module("_o3b_spec_host")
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
                return importlib.import_module("_o3b_spec_host")
            except ImportError:
                continue
    raise ImportError(
        "Compiled `_o3b_spec_host` extension not found. Build it with:\n"
        "  python omlx/native/deepseek_v41_metal41/spec/build_spec_host.py"
    )


def kv_pages_for_tokens(num_tokens: int) -> int:
    """Exact paired KV pages for `num_tokens` across DeepSeek-V4.1's 3x r=2 + 1x r=1 sources."""
    t = max(0, int(num_tokens))
    if t == 0:
        return 0
    r1_pages = (t + KV_PAGE_ROWS - 1) // KV_PAGE_ROWS
    r2_rows = (t + 1) // 2
    r2_pages = (r2_rows + KV_PAGE_ROWS - 1) // KV_PAGE_ROWS
    return 3 * r2_pages + r1_pages


# ============================================================================
# 1. ReservationFCFS + Easy Backfill + `: queued\n\n` Keepalive (O3B-P6)
# ============================================================================


@dataclass
class QueuedAdmissionItem:
    request_id: str
    prompt_tokens: int
    arrival_time: float
    lease_tokens: int = 2048
    estimated_duration_s: float = 1.0
    required_pages: int = 0
    last_keepalive_at: float = 0.0
    is_hydrating: bool = False  # UP4-P8: two-phase HYDRATING soft-hold (exempt from backfill cap)
    is_qs_short: bool = False   # UP4-P8: Q_s (<= 8,192 tok) reserve bypass

    def __post_init__(self) -> None:
        if self.required_pages <= 0:
            lease_blocks = max(1, (int(self.lease_tokens) + 2047) // 2048)
            self.required_pages = (
                kv_pages_for_tokens(self.prompt_tokens)
                + lease_blocks * KV_LEASE_PAGES_PER_2048_TOK
            )
        if not self.is_qs_short and int(self.prompt_tokens) <= QS_SHORT_TOKEN_LIMIT:
            self.is_qs_short = True


def compute_soft_cot_headroom_pages(
    running_requests: Sequence[Any],
    *,
    default_est_output_tokens: int = 512,
    max_cot_cap_tokens: int = 32768,
) -> int:
    """UP4-P8: Per-request soft CoT headroom `sum(max(0, est_out_pg_i - leased_pg_i))`.

    Replaces wasteful flat `B * p90` reservation (which cut `1M` capacity from `28 -> 26`),
    safely guarding `max_tokens=None` (`request.py:358`) and preserving `28 x 1M` capacity.
    """
    total = 0
    for r in running_requests:
        out_toks = int(getattr(r, "num_output_tokens", 0) or 0)
        sp = getattr(r, "sampling_params", None)
        raw_max = getattr(r, "max_tokens", None)
        if raw_max is None and sp is not None:
            raw_max = getattr(sp, "max_tokens", None)
        if raw_max is None:
            est_out = max(out_toks, int(default_est_output_tokens))
        else:
            est_out = max(out_toks, min(int(raw_max), int(max_cot_cap_tokens)))
        est_out_pg = kv_pages_for_tokens(est_out)
        leased_pg = int(getattr(r, "leased_kv_pages", 0) or 0)
        if leased_pg <= 0:
            leased_pg = kv_pages_for_tokens(out_toks) + KV_LEASE_PAGES_PER_2048_TOK
        if est_out_pg > leased_pg:
            total += est_out_pg - leased_pg
    return total


def select_kv_eviction_victim(running_requests: Sequence[Any]) -> Optional[Any]:
    """UP4-P8: Pick KV-exhaustion victim by `(largest_total_unleased_pages, lowest_priority)`."""
    if not running_requests:
        return None

    def _victim_key(req: Any) -> Tuple[int, int, str]:
        prompt_toks = int(getattr(req, "num_prompt_tokens", 0) or 0)
        out_toks = int(getattr(req, "num_output_tokens", 0) or 0)
        total_pg = kv_pages_for_tokens(prompt_toks + out_toks)
        leased_pg = int(getattr(req, "leased_kv_pages", 0) or 0)
        unleased_pg = max(0, total_pg - leased_pg)
        # Lower numeric priority value = higher priority; larger priority = evict first.
        prio = int(getattr(req, "priority", 0) or 0)
        rid = str(getattr(req, "request_id", ""))
        return (unleased_pg, prio, rid)

    return max(running_requests, key=_victim_key)


class ReservationFCFSQueue:
    """Head-of-line reservation FCFS + Easy Backfill + Q_s-bypass admission queue.

    Enforces:
      - Exact 40-page decode lease per 2,048 tokens (`KV_LEASE_PAGES_PER_2048_TOK = 40`).
      - 90% KV pool watermark (`28 x 1M` max concurrent on 655,360 pages).
      - Non-borrowable `2,400` pg `Q_s` reserve outside `in_hysteresis_pause` and exempt
        from `kMaxBackfillsAheadOfHead = 4` (so short interactive queries never deadlock!).
      - Latch-deadlock-free hysteresis (`resume_ceil < head_need` when `head_need > pause_floor + 1`).
      - Two-phase `HYDRATING` soft-hold exempt from `kMaxBackfillsAheadOfHead`.
      - `: queued\\n\\n` SSE keepalive emission for waiting requests.
    """

    def __init__(
        self,
        total_kv_pages: int = 655360,
        *,
        watermark_ratio: float = KV_WATERMARK_RATIO,
        keepalive_interval_s: float = 5.0,
        qs_reserve_pages: int = QS_RESERVE_PAGES,
        max_backfills_ahead_of_head: int = MAX_BACKFILLS_AHEAD_OF_HEAD,
    ) -> None:
        self.total_kv_pages = max(1, int(total_kv_pages))
        self.watermark_ratio = max(0.50, min(0.99, float(watermark_ratio)))
        self.keepalive_interval_s = max(0.1, float(keepalive_interval_s))
        self.qs_reserve_pages = max(0, int(qs_reserve_pages))
        self.max_backfills_ahead_of_head = max(0, int(max_backfills_ahead_of_head))
        self._in_hysteresis_pause: bool = False
        self._backfills_ahead_of_head: int = 0
        self._queue: List[QueuedAdmissionItem] = []
        self._pending_set: set[str] = set()
        self._last_head_id: str | None = None

    @property
    def _head_backfill_count(self) -> int:
        return self._backfills_ahead_of_head

    @_head_backfill_count.setter
    def _head_backfill_count(self, value: int) -> None:
        self._backfills_ahead_of_head = int(value)

    @property
    def watermark_pages(self) -> int:
        return int(self.total_kv_pages * self.watermark_ratio)

    @property
    def in_hysteresis_pause(self) -> bool:
        return self._in_hysteresis_pause

    def _update_hysteresis(self, avail: int, head_need: int) -> None:
        cap = self.total_kv_pages
        pause_floor = (cap * 2) // 100
        raw_resume = min((cap * 15) // 100, (cap * 4) // 100 + 2 * head_need)
        # Strictly < head_need whenever head_need > pause_floor + 1 (kills RT1 latch deadlock!)
        if head_need > pause_floor + 1:
            resume_ceil = min(raw_resume, head_need - 1)
        else:
            resume_ceil = max(pause_floor, raw_resume)
        if avail < pause_floor:
            self._in_hysteresis_pause = True
        elif self._in_hysteresis_pause and avail >= resume_ceil:
            self._in_hysteresis_pause = False

    def has_pending(self, request_id: str) -> bool:
        """O(1) membership test (replaces O(Q) `rid in q.pending_ids()`)."""
        return request_id in self._pending_set
    def enqueue(
        self,
        request_id: str,
        prompt_tokens: int,
        *,
        lease_tokens: int = 2048,
        estimated_duration_s: float = 1.0,
        is_hydrating: bool = False,
        now: Optional[float] = None,
    ) -> QueuedAdmissionItem:
        # UP7-P9 Bug #13: O(1) dedup in enqueue() so duplicate enqueues never corrupt FCFS order
        if request_id in self._pending_set:
            for existing in self._queue:
                if existing.request_id == request_id:
                    return existing
        ts = time.monotonic() if now is None else float(now)
        item = QueuedAdmissionItem(
            request_id=request_id,
            prompt_tokens=int(prompt_tokens),
            arrival_time=ts,
            lease_tokens=int(lease_tokens),
            estimated_duration_s=max(0.01, float(estimated_duration_s)),
            last_keepalive_at=ts,
            is_hydrating=bool(is_hydrating),
        )
        self._queue.append(item)
        self._pending_set.add(request_id)
        return item

    def remove(self, request_id: str) -> bool:
        if request_id not in self._pending_set:
            return False
        was_head = bool(self._queue and self._queue[0].request_id == request_id)
        before = len(self._queue)
        self._queue = [it for it in self._queue if it.request_id != request_id]
        self._pending_set.discard(request_id)
        if was_head or self._last_head_id == request_id:
            self._last_head_id = None
            self._backfills_ahead_of_head = 0
        return len(self._queue) < before

    def pending_ids(self) -> List[str]:
        return [it.request_id for it in self._queue]

    def __len__(self) -> int:
        return len(self._queue)

    def admit_ready(
        self,
        used_kv_pages: int,
        *,
        head_eta_s: float = 2.0,
        max_admit: int = 32,
        soft_cot_headroom_pages: int = 0,
    ) -> List[QueuedAdmissionItem]:
        """Select requests to admit under ReservationFCFS + capped Easy Backfill + Q_s-bypass."""
        admitted: List[QueuedAdmissionItem] = []
        avail = max(
            0,
            self.watermark_pages - int(used_kv_pages) - max(0, int(soft_cot_headroom_pages)),
        )

        # 1. Strict FCFS from head while head fits inside watermark
        while self._queue and len(admitted) < max_admit:
            head = self._queue[0]
            self._update_hysteresis(avail, head.required_pages)
            if head.required_pages <= avail:
                self._queue.pop(0)
                self._pending_set.discard(head.request_id)
                admitted.append(head)
                avail -= head.required_pages
                self._last_head_id = None
                self._backfills_ahead_of_head = 0
            else:
                break

        # 2. Easy Backfill + Q_s-bypass behind blocked head-of-line reservation (UP7-P9 Bug #1: capped at 4!)
        if self._queue and len(admitted) < max_admit and avail > 0:
            self._update_hysteresis(avail, self._queue[0].required_pages)
            head_id = self._queue[0].request_id
            if head_id != self._last_head_id:
                self._last_head_id = head_id
                self._backfills_ahead_of_head = 0
            eff_qs_reserve = (
                self.qs_reserve_pages
                if self.qs_reserve_pages < self.watermark_pages
                else 0
            )
            i = 1
            while i < len(self._queue) and len(admitted) < max_admit:
                cand = self._queue[i]
                if cand.is_hydrating:
                    # Two-phase HYDRATING soft-hold: exempt from kMaxBackfillsAheadOfHead
                    i += 1
                    continue
                if (
                    eff_qs_reserve > 0
                    and cand.is_qs_short
                    and cand.required_pages <= eff_qs_reserve
                ):
                    if cand.required_pages <= avail:
                        self._queue.pop(i)
                        self._pending_set.discard(cand.request_id)
                        admitted.append(cand)
                        avail -= cand.required_pages
                        continue
                    i += 1
                    continue
                # Non-Q_s backfill respects hysteresis pause, kMaxBackfillsAheadOfHead, and Q_s reserve!
                if (
                    not self._in_hysteresis_pause
                    and self._backfills_ahead_of_head < self.max_backfills_ahead_of_head
                    and cand.required_pages + eff_qs_reserve <= avail
                    and cand.estimated_duration_s <= head_eta_s
                    and cand.required_pages <= self._queue[0].required_pages
                ):
                    self._queue.pop(i)
                    self._pending_set.discard(cand.request_id)
                    admitted.append(cand)
                    avail -= cand.required_pages
                    self._backfills_ahead_of_head += 1
                else:
                    i += 1

        return admitted

    def poll_keepalives(self, now: Optional[float] = None) -> List[Tuple[str, str]]:
        """Return `(request_id, ': queued\\n\\n')` frames for queued requests due a keepalive."""
        ts = time.monotonic() if now is None else float(now)
        frames: List[Tuple[str, str]] = []
        for item in self._queue:
            if ts - item.last_keepalive_at >= self.keepalive_interval_s:
                item.last_keepalive_at = ts
                frames.append((item.request_id, SSE_QUEUED_KEEPALIVE))
        return frames


# ============================================================================
# 2. Regime-Split Non-Destructive Prefill Interleaving (O3B-P5 / RT2-D5-02)
# ============================================================================


@dataclass
class PrefillJob:
    request_id: str
    total_prompt_tokens: int
    computed_tokens: int = 0
    arrival_time: float = field(default_factory=time.monotonic)
    wait_chunks: int = 0  # Aging counter for SRPF anti-starvation (max_wait_chunks=4)
    last_scheduled_at: float = 0.0

    @property
    def remaining_tokens(self) -> int:
        return max(0, int(self.total_prompt_tokens) - int(self.computed_tokens))

    @property
    def is_done(self) -> bool:
        return self.remaining_tokens <= 0


@dataclass(frozen=True)
class ScheduleStepDecision:
    """Clean step-boundary decision: NEVER mixes un-gated verify+prefill in the same pass."""

    action: str  # "prefill" | "decode" | "hybrid_pd" | "idle"
    regime: str  # "regime1_cold_wave" | "regime2_staggered" | "decode_only" | "idle"
    prefill_chunks: Tuple[Tuple[str, int], ...] = ()  # ((request_id, chunk_tokens), ...)
    m_total_budget: int = 0
    k_pack: int = 0
    starvation_override: bool = False
    hybrid_decision: _hybrid_arb.HybridPdDecision | None = None


class RegimeSplitPrefillInterleaver:
    """Option 3B v3 / UP4-P2 Regime-Split Non-Destructive Prefill Interleaver.

    Replaces both pruned in-pass SLOWeave piggybacking, unbounded `+120 s` windup DRR,
    and RT1's `±26,144 ms` clamp with:
      - Regime 1 (Cold-Batch Packed Wave): `num_running_decode == 0` (solo) or
        `prefilling / (running + prefilling) > 0.5` bounded strictly by
        `wave_sla_cap_s <= 2.0 s` when `num_running_decode > 0` (kills `20.5 s` blackout!).
      - Regime 2 (Staggered): `K_pack=4`, `M_total=1024` (`ctx <= 64K`) / `512`
        (`ctx > 100K`), governed by unit-invariant anti-windup C++20 `SymmetricSignedDRR`
        (`[-Q_b, +Q_b]`, `Q_b <= 220 ms`, frozen when `!contended`, hybrid split
        `d_eff = min(T_gpu, T_dec_hat)`), plus `SiftRlsController` telemetry hook.
    """

    def __init__(
        self,
        *,
        decode_share_target: float = 1.0 / 3.0,
        t_max_prefill_wait_ms: float = 1500.0,
        max_wait_chunks: int = REGIME1_MAX_WAIT_CHUNKS,
        wave_sla_cap_s: float = 2.0,
        q_b_ms: float = 220.0,
        itl_slo_ms: float = 100.0,
        hybrid_arbiter: Optional[_hybrid_arb.HybridPdArbiter] = None,
    ) -> None:
        ext = load_o3b_spec_host()
        if hasattr(ext, "SymmetricSignedDRR"):
            self.drr = ext.SymmetricSignedDRR(
                decode_share_target=float(decode_share_target),
                t_max_prefill_wait_ms=float(t_max_prefill_wait_ms),
                q_b_ms=float(q_b_ms),
                itl_slo_ms=float(itl_slo_ms),
            )
        else:
            self.drr = ext.SignedContinuousDRR(
                decode_share_target=float(decode_share_target),
                t_max_prefill_wait_ms=float(t_max_prefill_wait_ms),
            )
        from omlx.patches.deepseek_v41.sift_rls_controller import SiftRlsController

        self.rls = SiftRlsController()
        self.max_wait_chunks = max(1, int(max_wait_chunks))
        # UP4-P2 (RT2-D4-11/12): hard-cap wave_sla_cap_s <= 2.0s whenever decodes contend!
        self.wave_sla_cap_s = max(0.05, min(2.0, float(wave_sla_cap_s)))
        self._wave_started_at: Optional[float] = None
        self.hybrid_arbiter = hybrid_arbiter if hybrid_arbiter is not None else _hybrid_arb.HybridPdArbiter()

    def classify_regime(
        self,
        num_running_decode: int,
        num_prefilling: int,
        *,
        now: Optional[float] = None,
        mutate_state: bool = True,
    ) -> str:
        if num_prefilling <= 0:
            if mutate_state:
                self._wave_started_at = None
            return "decode_only" if num_running_decode > 0 else "idle"
        ts = time.monotonic() if now is None else float(now)
        total = num_running_decode + num_prefilling
        cold_majority = (num_running_decode == 0) or (num_prefilling / max(1, total) > 0.5)
        if cold_majority:
            wave_start = self._wave_started_at
            if wave_start is None:
                wave_start = ts
                if mutate_state:
                    self._wave_started_at = ts
            if num_running_decode == 0 or (ts - wave_start) < self.wave_sla_cap_s:
                return "regime1_cold_wave"
        elif mutate_state:
            self._wave_started_at = None
        return "regime2_staggered"

    def _select_prefill_jobs(
        self,
        jobs: list[PrefillJob],
        *,
        k_pack: int,
    ) -> list[PrefillJob]:
        """Select up to `k_pack` jobs using SRPF + `max_wait_chunks` aging (no mutation)."""
        active = [j for j in jobs if not j.is_done]
        if not active:
            return []
        aged = [j for j in active if j.wait_chunks >= self.max_wait_chunks]
        fresh = [j for j in active if j.wait_chunks < self.max_wait_chunks]
        aged.sort(key=lambda j: (-j.wait_chunks, j.arrival_time, j.remaining_tokens))
        fresh.sort(key=lambda j: (j.remaining_tokens, j.arrival_time))
        return (aged + fresh)[: max(1, int(k_pack))]

    def _pack_prefill_jobs(
        self,
        jobs: List[PrefillJob],
        *,
        k_pack: int,
        m_total: int,
        starvation_override: bool = False,
        mutate_jobs: bool = True,
        preselected: list[PrefillJob] | None = None,
    ) -> Tuple[Tuple[str, int], ...]:
        """Pack up to `k_pack` jobs within `m_total` tokens using unified DLPM-PEEK comparator + `max_wait_chunks` aging."""
        active = [j for j in jobs if not j.is_done]
        if not active:
            return ()

        if preselected is not None:
            selected = preselected
        elif starvation_override:
            # UP7-P9 Bug #11: When starvation_override is active, oldest-waiting jobs lead the wave!
            ordered = sorted(
                active,
                key=lambda j: (
                    float(j.last_scheduled_at or j.arrival_time),
                    -int(j.wait_chunks),
                    int(j.remaining_tokens),
                ),
            )
            selected = ordered[: max(1, int(k_pack))]
        else:
            ordered = sorted(
                active,
                key=lambda j: dlpm_peek_sort_key(j, self.max_wait_chunks),
            )
            selected = ordered[: max(1, int(k_pack))]
        selected_ids = {j.request_id for j in selected}
        # Increment aging wait_chunks on all non-selected active jobs; reset on selected
        if mutate_jobs:
            for j in active:
                if j.request_id in selected_ids:
                    j.wait_chunks = 0
                else:
                    j.wait_chunks += 1

        # Distribute m_total across selected jobs without collapsing to 256-token shards
        rem_budget = max(1, int(m_total))
        chunks: List[Tuple[str, int]] = []
        for idx, job in enumerate(selected):
            slots_left = len(selected) - idx
            fair_share = max(1, rem_budget // slots_left)
            take = min(job.remaining_tokens, fair_share)
            if take > 0:
                chunks.append((job.request_id, take))
                rem_budget -= take
        # Top-up any leftover budget onto selected jobs that still have remaining tokens
        if rem_budget > 0:
            chunk_map = dict(chunks)
            for job in selected:
                if rem_budget <= 0:
                    break
                cur = chunk_map.get(job.request_id, 0)
                extra = min(job.remaining_tokens - cur, rem_budget)
                if extra > 0:
                    chunk_map[job.request_id] = cur + extra
                    rem_budget -= extra
            chunks = [(rid, chunk_map[rid]) for rid, _ in chunks]
        return tuple(chunks)

    def decide_step(
        self,
        prefill_jobs: List[PrefillJob],
        num_running_decode: int,
        *,
        now: Optional[float] = None,
        mutate_state: bool = True,
        hybrid_request: Optional[_hybrid_arb.HybridPdRequest] = None,
    ) -> ScheduleStepDecision:
        active_pf = [j for j in prefill_jobs if not j.is_done]
        regime = self.classify_regime(
            num_running_decode, len(active_pf), now=now, mutate_state=mutate_state
        )
        if regime == "idle":
            return ScheduleStepDecision(action="idle", regime="idle")
        if regime == "decode_only":
            return ScheduleStepDecision(action="decode", regime="decode_only")

        if regime == "regime1_cold_wave":
            ts_r1 = time.monotonic() if now is None else float(now)
            chunks = self._pack_prefill_jobs(
                active_pf,
                k_pack=REGIME1_K_PACK,
                m_total=REGIME1_M_TOTAL,
                mutate_jobs=mutate_state,
            )
            if mutate_state:
                scheduled_rids = {rid for rid, _ in chunks}
                for j in active_pf:
                    if j.request_id in scheduled_rids:
                        j.last_scheduled_at = ts_r1
            return ScheduleStepDecision(
                action="prefill",
                regime="regime1_cold_wave",
                prefill_chunks=chunks,
                m_total_budget=REGIME1_M_TOTAL,
                k_pack=REGIME1_K_PACK,
                starvation_override=False,
            )

        # Regime 2 (Staggered): evaluate gated UP4-P3 Hybrid P+D arbiter BEFORE pure DRR fallback.
        ts = time.monotonic() if now is None else float(now)
        oldest_wait_ms = max(
            (max(0.0, (ts - (j.last_scheduled_at or j.arrival_time)) * 1000.0) for j in active_pf),
            default=0.0,
        )
        contended = num_running_decode > 0
        starvation = oldest_wait_ms >= self.drr.t_max_prefill_wait_ms()

        hybrid_dec: _hybrid_arb.HybridPdDecision | None = None
        if num_running_decode > 0 and active_pf:
            if hybrid_request is not None:
                cand_req = hybrid_request
            else:
                lead_pf = active_pf[0]
                cand_req = _hybrid_arb.HybridPdRequest(
                    m_dec=int(num_running_decode),
                    b_dec=int(num_running_decode),
                    m_pf=int(lead_pf.remaining_tokens),
                    b_pf=1,
                    ctx_tokens=int(lead_pf.total_prompt_tokens),
                    handoff_layer=0,
                    t_hyb20_ms=0.0,
                    draft_q4_ms=0.0,
                    commit_ms=0.0,
                    min_tau_ewma=0.0,
                    tpot_slo_ms=0.0,
                )
            hybrid_dec = self.evaluate_hybrid_pd(cand_req)
            if hybrid_dec.allowed and hybrid_request is not None:
                lead_pf = active_pf[0]
                lead_pf.last_scheduled_at = ts
                return ScheduleStepDecision(
                    action="hybrid_pd",
                    regime="regime2_staggered",
                    prefill_chunks=((lead_pf.request_id, hybrid_dec.m_pf),),
                    m_total_budget=hybrid_dec.m_tot,
                    k_pack=1,
                    starvation_override=starvation,
                    hybrid_decision=hybrid_dec,
                )

        try:
            run_pf = self.drr.should_run_prefill(oldest_wait_ms, 0.0, contended)
        except TypeError:
            run_pf = self.drr.should_run_prefill(oldest_wait_ms)
        if not run_pf:
            return ScheduleStepDecision(
                action="decode",
                regime="regime2_staggered",
                hybrid_decision=hybrid_dec,
            )

        # UP7-P10 Bug #6 fix: price Regime 2 `m_total` strictly over the selected K_pack jobs
        # (never let an unscheduled 1M job shrink `m_total` from 1024 to 512 for short jobs!).
        if starvation:
            selected = sorted(
                active_pf,
                key=lambda j: (
                    float(j.last_scheduled_at or j.arrival_time),
                    -int(j.wait_chunks),
                    int(j.remaining_tokens),
                ),
            )[: max(1, int(REGIME2_K_PACK))]
        else:
            selected = self._select_prefill_jobs(active_pf, k_pack=REGIME2_K_PACK)
        max_ctx = max((j.total_prompt_tokens for j in selected), default=0)
        m_total = REGIME2_M_TOTAL_SHORT if max_ctx <= REGIME2_SHORT_CTX_LIMIT else REGIME2_M_TOTAL_LONG
        # Wire SiftRlsController.predict_slice + hard SLO guard (t_guard_hard_ms = 60 ms)
        from omlx.patches.deepseek_v41.sift_rls_controller import RegimeKey

        pf_key = RegimeKey(mode="prefill")
        pred_ms, ucb_ms = self.rls.predict_slice(pf_key, (0,), m_tokens=m_total, ctx_tokens=max(1, max_ctx))
        self._last_pred_ms = float(pred_ms)
        self._last_ucb_ms = float(ucb_ms)
        if contended and not starvation and self.rls.is_hard_guard_tripped(
            pf_key, (0,), m_tokens=m_total, ctx_tokens=max(1, max_ctx)
        ):
            m_total = min(m_total, REGIME2_M_TOTAL_LONG)
        chunks = self._pack_prefill_jobs(
            active_pf,
            k_pack=REGIME2_K_PACK,
            m_total=m_total,
            starvation_override=starvation,
            mutate_jobs=mutate_state,
            preselected=selected,
        )
        if mutate_state:
            for j in active_pf:
                if any(rid == j.request_id for rid, _ in chunks):
                    j.last_scheduled_at = ts
        return ScheduleStepDecision(
            action="prefill",
            regime="regime2_staggered",
            prefill_chunks=chunks,
            m_total_budget=m_total,
            k_pack=REGIME2_K_PACK,
            starvation_override=starvation,
            hybrid_decision=hybrid_dec,
        )

    def observe_feedback_samples(
        self,
        samples: List[dict],
        *,
        default_key: Any = None,
        default_layers: Tuple[int, ...] = (0,),
        fallback_m_tokens: Optional[int] = None,
        contended: bool = True,
        vetoed: bool = False,
    ) -> Tuple[int, int]:
        """Feed live GPU feedback samples from `Metal41Runtime.drain_commit_feedback()`
        into both `SiftRlsController` and `SymmetricSignedDRR`.

        Returns `(accepted_rls, accepted_drr)` so callers never skip host RLS
        updates when only DRR accepted samples (or vice versa).
        """
        accepted_rls = self.rls.observe_feedback_samples(
            samples,
            default_key=default_key,
            default_layers=default_layers,
            fallback_m_tokens=fallback_m_tokens,
        )
        accepted_drr = 0
        for s in samples:
            if not s.get("valid_timing", False):
                continue
            if int(s.get("error_code", 0) or 0) != 0:
                continue
            dur_ms = float(s.get("gpu_dur_ms", 0.0) or 0.0)
            if not math.isfinite(dur_ms) or dur_ms <= 0.0:
                continue
            raw_k = s.get("meta_cb_kind")
            cb_k = 4 if raw_k is None else int(raw_k)
            if cb_k == 0:
                self._drr_on_decode_step(dur_ms, bool(contended), bool(vetoed))
                accepted_drr += 1
            elif cb_k == 1:
                self._drr_on_prefill_chunk(dur_ms, bool(contended), bool(vetoed))
                accepted_drr += 1
            elif cb_k == 2:
                from omlx.patches.deepseek_v41.sift_rls_controller import RegimeKey

                dec_hat, _ = self.rls.predict_slice(
                    RegimeKey(mode="decode"),
                    (0,),
                    m_tokens=max(1, int(s.get("meta_batch", 1) or 1)),
                    ctx_tokens=max(1, int(s.get("meta_ctx_tokens", 65536) or 65536)),
                )
                self._drr_on_hybrid_step(dur_ms, dec_hat, bool(contended), bool(vetoed))
                accepted_drr += 1
            else:
                # Aux/unspecified CB kind: honor explicit caller mode when provided.
                mode = getattr(default_key, "mode", None)
                if mode == "decode":
                    self._drr_on_decode_step(dur_ms, bool(contended), bool(vetoed))
                    accepted_drr += 1
                elif mode == "prefill":
                    self._drr_on_prefill_chunk(dur_ms, bool(contended), bool(vetoed))
                    accepted_drr += 1
        return (int(accepted_rls), int(accepted_drr))

    def _drr_on_prefill_chunk(self, dur_ms: float, contended: bool, vetoed: bool) -> None:
        try:
            self.drr.on_prefill_chunk(dur_ms, bool(contended), bool(vetoed))
        except TypeError:
            self.drr.on_prefill_chunk(dur_ms)

    def _drr_on_decode_step(self, dur_ms: float, contended: bool, vetoed: bool) -> None:
        try:
            self.drr.on_decode_step(dur_ms, bool(contended), bool(vetoed))
        except TypeError:
            self.drr.on_decode_step(dur_ms)

    def _drr_on_hybrid_step(
        self, t_gpu_ms: float, t_dec_hat_ms: float, contended: bool, vetoed: bool
    ) -> None:
        if hasattr(self.drr, "on_hybrid_step"):
            self.drr.on_hybrid_step(t_gpu_ms, float(t_dec_hat_ms), bool(contended), bool(vetoed))
        else:
            d_eff, p_eff = _hybrid_arb.split_hybrid_drr_credits(t_gpu_ms, t_dec_hat_ms)
            self._drr_on_decode_step(d_eff, contended, vetoed)
            self._drr_on_prefill_chunk(p_eff, contended, vetoed)

    def observe_prefill_chunk(
        self,
        elapsed_ms: float,
        *,
        contended: bool = True,
        vetoed: bool = False,
        m_tokens: int = 4096,
        ctx_tokens: int = 65536,
        layers: Tuple[int, ...] = (0,),
    ) -> None:
        dt = float(elapsed_ms)
        self._drr_on_prefill_chunk(dt, bool(contended), bool(vetoed))
        if dt > 0.0:
            from omlx.patches.deepseek_v41.sift_rls_controller import RegimeKey

            self.rls.observe_slice(
                RegimeKey(mode="prefill"),
                layers,
                dt,
                m_tokens=m_tokens,
                ctx_tokens=ctx_tokens,
            )

    def observe_decode_step(
        self,
        elapsed_ms: float,
        *,
        contended: bool = True,
        vetoed: bool = False,
        m_tokens: int = 1,
        ctx_tokens: int = 65536,
        layers: Tuple[int, ...] = (0,),
    ) -> None:
        dt = float(elapsed_ms)
        self._drr_on_decode_step(dt, bool(contended), bool(vetoed))
        if dt > 0.0:
            from omlx.patches.deepseek_v41.sift_rls_controller import RegimeKey

            self.rls.observe_slice(
                RegimeKey(mode="decode" if contended else "solo_dec"),
                layers,
                dt,
                m_tokens=m_tokens,
                ctx_tokens=ctx_tokens,
            )

    def observe_hybrid_step(
        self,
        t_gpu_ms: float,
        t_dec_hat_ms: float,
        *,
        contended: bool = True,
        vetoed: bool = False,
        m_tokens: int = 1024,
        ctx_tokens: int = 65536,
        layers: Tuple[int, ...] = (0,),
    ) -> None:
        tg = float(t_gpu_ms)
        self._drr_on_hybrid_step(tg, float(t_dec_hat_ms), bool(contended), bool(vetoed))
        if tg > 0.0:
            from omlx.patches.deepseek_v41.sift_rls_controller import RegimeKey

            self.rls.observe_slice(
                RegimeKey(mode="hybrid_pd"),
                layers,
                tg,
                m_tokens=m_tokens,
                ctx_tokens=ctx_tokens,
            )

    def evaluate_hybrid_pd(self, req: _hybrid_arb.HybridPdRequest) -> _hybrid_arb.HybridPdDecision:
        """Delegate Asymmetric Hybrid P+D admission to the gated UP4-P3 arbiter."""
        return self.hybrid_arbiter.evaluate(req)

    def observe_hybrid_pd_step(
        self,
        t_gpu_ms: float,
        t_dec_hat_ms: float,
        *,
        e_add: Optional[float] = None,
    ) -> Tuple[float, float]:
        """Conservation-safe DRR credit split (`d_eff = min(T_gpu, T_dec_hat)`, `p_eff = max(0, T_gpu - d_eff)`)."""
        d_eff, p_eff = _hybrid_arb.split_hybrid_drr_credits(t_gpu_ms, t_dec_hat_ms)
        self.drr.on_decode_step(d_eff)
        self.drr.on_prefill_chunk(p_eff)
        if e_add is not None:
            self.hybrid_arbiter.observe_e_add(e_add)
        return d_eff, p_eff


# ============================================================================
# 3. Zero-Loop Ragged SpecBatchScheduler (O3B-P4 + O3B-P5)
# ============================================================================


@dataclass(frozen=True)
class EcoSpecGateResult:
    """UP2-P11 W0-D5-TRACE + net-win EcoSpec activation decision."""

    enabled: bool
    mode: str  # "disabled" | "t0_post_draw" | "unfiltered_predraw_dcut" | "filtered_zero_z_qprime"
    w0_trace_passed: bool
    net_win_passed: bool
    verify_saving_ratio: float
    cost_ratio: float
    gate_topk_snapshot_bytes: int = ECOSPEC_GATE_TOPK_SNAPSHOT_BYTES
    tier1_deferred_to_track2: bool = ECOSPEC_TIER1_DEFERRED_TO_TRACK2
    reason: str = ""


def evaluate_ecospec_gate_py(
    *,
    temperature: float,
    top_k: int,
    has_w0_trace: bool,
    std_du_40l: float,
    r_pred: float,
    delta_t_verify_ms: float,
    t_cycle_ms: float,
    delta_e_tau: float,
    e_tau: float,
    t_keep_ms: float,
) -> EcoSpecGateResult:
    """Pure-Python canonical UP2-P11 EcoSpec gate matching C++ `evaluate_ecospec_gate`."""
    if not has_w0_trace or not (math.isfinite(std_du_40l) and math.isfinite(r_pred)):
        return EcoSpecGateResult(
            enabled=False,
            mode="disabled",
            w0_trace_passed=False,
            net_win_passed=False,
            verify_saving_ratio=0.0,
            cost_ratio=0.0,
            reason="W0-D5-TRACE metrics missing or non-finite (fail-closed)",
        )
    w0_ok = (std_du_40l >= ECOSPEC_STD_DU_40L_MIN) and (r_pred >= ECOSPEC_R_PRED_MIN)
    if not w0_ok:
        return EcoSpecGateResult(
            enabled=False,
            mode="disabled",
            w0_trace_passed=False,
            net_win_passed=False,
            verify_saving_ratio=0.0,
            cost_ratio=0.0,
            reason="W0-D5-TRACE gate failed (requires std(dU_40L) >= 0.60 && r_pred >= 0.45)",
        )
    if not (
        t_cycle_ms > 0.0
        and math.isfinite(t_cycle_ms)
        and e_tau > 0.0
        and math.isfinite(e_tau)
        and math.isfinite(delta_t_verify_ms)
        and math.isfinite(delta_e_tau)
        and math.isfinite(t_keep_ms)
    ):
        return EcoSpecGateResult(
            enabled=False,
            mode="disabled",
            w0_trace_passed=True,
            net_win_passed=False,
            verify_saving_ratio=0.0,
            cost_ratio=0.0,
            reason="Invalid timing/tau metrics for net-win inequality",
        )
    saving_ratio = delta_t_verify_ms / t_cycle_ms
    cost_ratio = (abs(delta_e_tau) / e_tau) + (max(0.0, t_keep_ms) / t_cycle_ms)
    net_ok = saving_ratio > cost_ratio
    if not net_ok:
        return EcoSpecGateResult(
            enabled=False,
            mode="disabled",
            w0_trace_passed=True,
            net_win_passed=False,
            verify_saving_ratio=saving_ratio,
            cost_ratio=cost_ratio,
            reason="Net-win gate failed (dT_verify/T_cycle <= |dE[tau]|/E[tau] + T_Keep/T_cycle)",
        )
    if not (temperature > 0.0):
        mode = "t0_post_draw"
        reason = "Greedy T=0 post-draw EcoSpec truncation permitted"
    elif 0 < top_k <= ECOSPEC_FILTERED_MAX_TOP_K:
        mode = "filtered_zero_z_qprime"
        reason = "Filtered top_k<=64 T>0: Token-wise Zero-Z q' on S_filt only (mixed L>=2 BV/HSD banned)"
    else:
        mode = "unfiltered_predraw_dcut"
        reason = "Unfiltered T>0: pre-draw D-Cut + is_graft_det=1 siblings only (post-draw forbidden)"
    return EcoSpecGateResult(
        enabled=True,
        mode=mode,
        w0_trace_passed=True,
        net_win_passed=True,
        verify_saving_ratio=saving_ratio,
        cost_ratio=cost_ratio,
        reason=reason,
    )


@dataclass
class SpecDecodeStepPlan:
    """Unified per-cycle ragged speculative decode plan (strictly 1-CB-per-cycle)."""

    slot_ids: List[int]
    r_per_req: List[int]
    m_total: int
    r_cap: int
    max_k: int
    k0_bypass: bool
    update_dspark_ring: bool  # ALWAYS True!
    expected_tps: float
    treespark_decisions: List[_pctree.TreeSparkPolicyDecision]
    mode_a_flags: List[bool]
    mode_a_draft_tokens: List[List[int]]
    predicted_cycle_ms: float = 0.0
    predicted_cycle_ms_r6: float = 0.0
    predicted_low_p_itl_ms: float = 0.0
    slo_clamped: bool = False
    ecospec_decision: Optional[EcoSpecGateResult] = None


# NP-9: Speculative Canonical-BPE FSM Drafting + Strict Grammar Bitmask Helpers (RT1-D5-14)
def extract_grammar_forced_prefix_draft(
    grammar_processor: Any,
    *,
    canonical_bpe_tokens: Any | None = None,
    max_tokens: int = 8,
    vocab_size: int = 129280,
) -> tuple[list[int], list[int], bool]:
    """Build deterministic grammar-graftable draft tokens (`is_graft_det=1`, 0 draft cost).

    Returns `(draft_tokens, is_graft_det_flags, all_strict_single_legal)`:
      - Exact `|L| == 1` fast-path (`6.10%` of tokens): when xgrammar bitmask has popcount == 1,
        accepts the single legal token speculatively (`P_accept == 1.0`, `0.000` nats).
      - Speculative Canonical-BPE FSM Drafting (`71.54%` boilerplate coverage): when
        `canonical_bpe_tokens` is provided (e.g., schema boilerplate token sequence), verifies each
        token against the live grammar bitmask (and `accept_token`), grafting legal canonical tokens
        with `is_graft_det = 1` at `0` draft cost while preserving exact `0.000`-nat parity with the
        locally-masked target distribution `mu_proj`!
      - Always rolls the `GrammarMatcher` back to its exact pre-probe state before returning!
    """
    if grammar_processor is None or max_tokens <= 0:
        return [], [], True
    matcher = getattr(grammar_processor, "matcher", None)
    if matcher is None or getattr(grammar_processor, "is_terminated", False):
        return [], [], True
    if callable(getattr(matcher, "is_terminated", None)) and matcher.is_terminated():
        return [], [], True

    import numpy as np

    bitmask_words = (int(vocab_size) + 31) // 32
    bm = np.full((1, bitmask_words), -1, dtype=np.int32)
    stop_ids = tuple(getattr(matcher, "stop_token_ids", ()) or ())
    drafted: list[int] = []
    graft_flags: list[int] = []
    all_strict_l1 = True
    accepted_steps = 0

    try:
        for step in range(int(max_tokens)):
            if callable(getattr(matcher, "is_terminated", None)) and matcher.is_terminated():
                break
            bm.fill(-1)
            matcher.fill_next_token_bitmask(bm)
            words = bm.view(np.uint32)[0]
            if callable(getattr(matcher, "is_completed", None)) and not matcher.is_completed():
                for sid in stop_ids:
                    if 0 <= int(sid) < int(vocab_size):
                        words[int(sid) // 32] &= ~np.uint32(1 << (int(sid) % 32))
            # Clear padding bits >= vocab_size in the final 32-bit word
            rem_bits = int(vocab_size) % 32
            if rem_bits != 0:
                words[bitmask_words - 1] &= np.uint32((1 << rem_bits) - 1)

            # Count legal tokens efficiently via numpy uint32 popcount
            nonzero_idx = np.flatnonzero(words)
            if nonzero_idx.size == 0:
                break
            chosen_tok: int | None = None
            is_strict_l1 = False
            if nonzero_idx.size == 1:
                w_idx = int(nonzero_idx[0])
                w_val = int(words[w_idx])
                if (w_val & (w_val - 1)) == 0:
                    chosen_tok = w_idx * 32 + (w_val.bit_length() - 1)
                    is_strict_l1 = True

            if chosen_tok is None and canonical_bpe_tokens is not None:
                if callable(canonical_bpe_tokens):
                    cand_raw = canonical_bpe_tokens(step, words, drafted)
                    cand_list = [int(cand_raw)] if cand_raw is not None else []
                elif hasattr(canonical_bpe_tokens, "suggest_next_tokens"):
                    cand_list = [int(c) for c in canonical_bpe_tokens.suggest_next_tokens(step, words, drafted)]
                elif step < len(canonical_bpe_tokens):
                    cand_list = [int(canonical_bpe_tokens[step])]
                else:
                    cand_list = []
                for cand in cand_list:
                    if 0 <= cand < int(vocab_size) and ((int(words[cand // 32]) >> (cand % 32)) & 1):
                        chosen_tok = cand
                        is_strict_l1 = False
                        break

            if chosen_tok is None:
                break
            if not matcher.accept_token(int(chosen_tok)):
                break
            accepted_steps += 1
            drafted.append(int(chosen_tok))
            graft_flags.append(1)  # Mandatory is_graft_det=1 (prevents E8 L1=0.7000!)
            if not is_strict_l1:
                all_strict_l1 = False
    finally:
        if accepted_steps > 0 and callable(getattr(matcher, "rollback", None)):
            matcher.rollback(accepted_steps)

    return drafted, graft_flags, all_strict_l1


def build_speculative_grammar_bitmask_rows(
    grammar_processors: Sequence[Any],
    candidate_tokens_per_row: Sequence[Sequence[int]],
    *,
    vocab_size: int = 129280,
) -> tuple[Any, list[int]]:
    """Build packed `[M, 4040]` int32 (`16,160 B/row`) grammar bitmask & row-active flags
    for a speculative verify batch, rolling every `GrammarMatcher` back to its pre-verify state.

    Each batch item `i` with `R_i = len(candidate_tokens_per_row[i])` verify rows (where
    `candidate_tokens_per_row[i][0]` is the root anchor and `[1..R_i-1]` are drafted tokens)
    gets exact per-position bitmasks `[m_0, m_1, ..., m_{R_i-1}]`. If a drafted token is rejected
    by the grammar at depth `j` or the matcher terminates legally mid-block, unreachable
    subsequent positions `> j` are left inactive (`row_active=0`, mask `-1`) so neither
    `p9_filter_logits_row` nor `p9_dspark_verify_reject_sample` false-trips `EmptyMask`.
    """
    import numpy as np

    bitmask_words = (int(vocab_size) + 31) // 32
    total_m = sum(len(row) for row in candidate_tokens_per_row)
    bitmasks = np.full((total_m, bitmask_words), -1, dtype=np.int32)
    row_active: list[int] = [0] * total_m
    rem_bits = int(vocab_size) % 32
    tail_mask = np.uint32((1 << rem_bits) - 1) if rem_bits != 0 else np.uint32(0xFFFFFFFF)

    cursor = 0
    for i, cands in enumerate(candidate_tokens_per_row):
        r_i = len(cands)
        proc = grammar_processors[i] if i < len(grammar_processors) else None
        matcher = getattr(proc, "matcher", None) if proc is not None else None
        if proc is None or matcher is None or getattr(proc, "is_terminated", False):
            cursor += r_i
            continue

        stop_ids = tuple(getattr(matcher, "stop_token_ids", ()) or ())
        accepted_steps = 0
        branch_dead = False
        try:
            for j in range(r_i):
                m_row = cursor + j
                if branch_dead or (callable(getattr(matcher, "is_terminated", None)) and matcher.is_terminated()):
                    # Leave unreachable branch_dead & post-termination rows inactive (row_active=0, mask=-1)
                    # so neither p9_filter_logits_row nor p9_dspark_verify_reject_sample false-trips EmptyMask!
                    row_active[m_row] = 0
                    continue
                row_active[m_row] = 1
                row_view = bitmasks[m_row : m_row + 1, :]
                row_view.fill(-1)
                matcher.fill_next_token_bitmask(row_view)
                words = row_view.view(np.uint32)[0]
                if callable(getattr(matcher, "is_completed", None)) and not matcher.is_completed():
                    for sid in stop_ids:
                        if 0 <= int(sid) < int(vocab_size):
                            words[int(sid) // 32] &= ~np.uint32(1 << (int(sid) % 32))
                if rem_bits != 0:
                    words[bitmask_words - 1] &= tail_mask

                # Advance matcher along the drafted path for row j+1 (cands[j+1] is draft token j)
                if j + 1 < r_i:
                    next_draft = int(cands[j + 1])
                    if matcher.accept_token(next_draft):
                        accepted_steps += 1
                    else:
                        branch_dead = True
        finally:
            if accepted_steps > 0 and callable(getattr(matcher, "rollback", None)):
                matcher.rollback(accepted_steps)
        cursor += r_i

    return bitmasks, row_active


def sync_grammar_matcher_after_verify(
    grammar_processor: Any,
    accepted_emitted_tokens: Sequence[int],
    *,
    rollback_count: int = 0,
) -> bool:
    """Synchronize `GrammarConstraintProcessor` / `GrammarMatcher::rollback` after speculative verify.

    Rolls back `rollback_count` speculative transitions (if any), then commits each accepted
    emitted token strictly in order. Returns True iff all accepted tokens were legal under the
    grammar (or processor is None/already terminated).
    """
    if grammar_processor is None:
        return True
    matcher = getattr(grammar_processor, "matcher", None)
    if rollback_count > 0:
        rc = int(rollback_count)
        if matcher is not None and callable(getattr(matcher, "rollback", None)):
            matcher.rollback(rc)
        rem_rc = rc
        if hasattr(grammar_processor, "_speculative"):
            spec_list = grammar_processor._speculative
            while spec_list and rem_rc > 0:
                entry = spec_list.pop()
                was_accepted = bool(entry[1]) if isinstance(entry, tuple) and len(entry) >= 2 else True
                if was_accepted:
                    rem_rc -= 1
            while spec_list and isinstance(spec_list[-1], tuple) and len(spec_list[-1]) >= 2 and not bool(spec_list[-1][1]):
                spec_list.pop()
        if rem_rc > 0 and hasattr(grammar_processor, "_committed"):
            grammar_processor._committed = max(0, int(grammar_processor._committed) - rem_rc)
        if hasattr(grammar_processor, "_pending"):
            grammar_processor._pending = False
        if hasattr(grammar_processor, "_terminated") and matcher is not None and callable(getattr(matcher, "is_terminated", None)):
            grammar_processor._terminated = bool(matcher.is_terminated())

    all_ok = True
    for tok in accepted_emitted_tokens:
        if getattr(grammar_processor, "is_terminated", False):
            break
        if int(tok) < 0:
            all_ok = False
            break
        if matcher is not None:
            ok = bool(matcher.accept_token(int(tok)))
            if not ok:
                all_ok = False
                break
            if hasattr(grammar_processor, "_committed"):
                spec_list = getattr(grammar_processor, "_speculative", ())
                spec_accepted = sum(
                    1 for e in spec_list if not (isinstance(e, tuple) and len(e) >= 2) or bool(e[1])
                )
                grammar_processor._committed += spec_accepted + 1
            if hasattr(grammar_processor, "_speculative"):
                grammar_processor._speculative.clear()
            if hasattr(grammar_processor, "_pending"):
                grammar_processor._pending = False
            if hasattr(grammar_processor, "_terminated") and callable(getattr(matcher, "is_terminated", None)):
                grammar_processor._terminated = bool(matcher.is_terminated())
        elif callable(getattr(grammar_processor, "accept_token", None)):
            grammar_processor.accept_token(int(tok))
    return all_ok


class CanonicalBpeSchemaDrafter:
    """NP-9 (RT1-D5-14): Speculative Canonical-BPE FSM boilerplate drafter (`is_graft_det=1`, 0 draft cost).

    Built from a real model vocabulary (e.g. `tokenizer.json` `model.vocab`) and optional JSON
    schema property keys. At each grammar step where strict `|L| > 1`, proposes the first legal
    canonical JSON/tool-call boilerplate token whose bit is set in the live xgrammar bitmask,
    allowing exact `0.000`-nat speculative grafting (exact `P_accept=1.0` strictly when `|L|=1`,
    and exact verification against locally-masked `mu_proj` otherwise).
    """

    DEFAULT_BOILERPLATE_PIECES: tuple[str, ...] = (
        '{"',
        '":"',
        '","',
        '":{"',
        '":',
        ' "',
        '",',
        '", "',
        '": ',
        '": {',
        '"}',
        '"}}',
        '"}',
        '}}',
        '}',
        '"',
        ',',
        ':',
    )

    def __init__(
        self,
        vocab_map: dict[str, int],
        *,
        schema_keys: Sequence[str] | None = None,
        extra_pieces: Sequence[str] | None = None,
    ) -> None:
        ordered_pieces: list[str] = list(self.DEFAULT_BOILERPLATE_PIECES)
        if schema_keys:
            for k in schema_keys:
                ks = str(k)
                if ks:
                    ordered_pieces.append(ks)
        if extra_pieces:
            for ep in extra_pieces:
                eps = str(ep)
                if eps:
                    ordered_pieces.append(eps)
        seen: set[int] = set()
        self.boilerplate_token_ids: list[int] = []
        for piece in ordered_pieces:
            tid = vocab_map.get(piece)
            if tid is None:
                continue
            tid_i = int(tid)
            if tid_i >= 0 and tid_i not in seen:
                seen.add(tid_i)
                self.boilerplate_token_ids.append(tid_i)

    def suggest_next_tokens(
        self,
        step: int,
        legal_words_u32: Any,
        drafted_so_far: Sequence[int],
    ) -> list[int]:
        del step, drafted_so_far
        n_bits = int(len(legal_words_u32)) * 32
        out: list[int] = []
        for tid in self.boilerplate_token_ids:
            if 0 <= tid < n_bits and ((int(legal_words_u32[tid // 32]) >> (tid % 32)) & 1):
                out.append(tid)
        return out


@dataclass(frozen=True)
class UnifiedVerifyNode:
    """NP-9 (RT1-D5-11): Canonical verify-tree node contract with NON-OPTIONAL `is_graft_det`.

    Eliminates the `is_graft_det=None -> [0]*n_b` footgun (`E8 L1=0.7000` on `|L|=2` grammar masks
    and `L1=0.450` on Mode B SAM grafts!). Every caller constructing stochastic verify trees MUST
    explicitly set `is_graft_det` (`False` for stochastic neural/RRSw nodes, `True` for deterministic
    grammar/SAM/canonical-BPE grafted nodes).
    """

    token_id: int
    parent: int
    is_spine_first: bool
    is_graft_det: bool  # NON-OPTIONAL by construction!


class SpecBatchScheduler:
    """Zero-Loop Ragged Speculative Batch Scheduler wrapping C++20 `_o3b_spec_host`.

    Unifies:
      - C++20 `SASAMSpinPool` (Reversed Static SA + 8K Unified-OA SAM + Tenant Trie)
      - C++20 `AdaptiveSpecController` (Temp-Split Online Platt + 2D `(R_cap, M)` KKT)
      - `RegimeSplitPrefillInterleaver` (Cold-Batch Packed Wave + Signed Continuous DRR)
      - `ReservationFCFSQueue` (40-pg lease, 90% watermark, Easy Backfill, `: queued\\n\\n`)
      - Option 3B v3 Adaptive `TreeSpark` + Fixed-M (`M=6B`) Swap
    """

    def __init__(
        self,
        *,
        max_slots: int = 256,
        max_threads: int = 4,
        r_max: int = 6,
        k0_hysteresis_cycles: int = 1,
        k0_probe_interval: int = 8,
        total_kv_pages: int = 655360,
        active_kv_slabs: int = 4,
        decode_share_target: float = 1.0 / 3.0,
        t_max_prefill_wait_ms: float = 1500.0,
    ) -> None:
        ext = load_o3b_spec_host()
        self._ext = ext
        self.sa_sam = ext.SASAMSpinPool(max_slots=int(max_slots), max_threads=int(max_threads))
        self.k0_hysteresis_cycles = max(1, int(k0_hysteresis_cycles))
        if hasattr(self.sa_sam, "set_active_kv_slabs"):
            self.sa_sam.set_active_kv_slabs(int(active_kv_slabs))
        self.k0_probe_interval = max(1, int(k0_probe_interval))
        self.controller = ext.AdaptiveSpecController(
            r_max=int(r_max),
            k0_hysteresis_cycles=self.k0_hysteresis_cycles,
            k0_probe_interval=self.k0_probe_interval,
        )
        self.interleaver = RegimeSplitPrefillInterleaver(
            decode_share_target=decode_share_target,
            t_max_prefill_wait_ms=t_max_prefill_wait_ms,
        )
        self.admission = ReservationFCFSQueue(total_kv_pages=total_kv_pages)
        self.r_max = int(r_max)
        # Per-slot unbiased two-EMA ratio estimator for geometric acceptance:
        # E[sum(acc_draft)] / E[sum(min(acc_draft + 1, k_used))] == p (zero Jensen bias!).
        # Initialized at prior weight w0 = 3.0 -> num = 0.78 * 3.0 = 2.34, den = 3.0 (ratio = 0.78).
        self._slot_alpha_prior: float = 0.78
        self._slot_alpha_prior_weight: float = 3.0
        self._slot_alpha_num: Dict[int, float] = {}
        self._slot_alpha_den: Dict[int, float] = {}
        # Read-compatible ratio mirror (`_slot_alpha_num[sid] / _slot_alpha_den[sid]`)
        self._slot_alpha_ema: Dict[int, float] = {}
        # Marks slots that were in K=0 bypass so the next successful probe (acc_draft >= 2)
        # can apply asymmetric upward recovery without lifting sustained HardMath out of K=0.
        self._slot_was_k0_bypass: Dict[int, bool] = {}
        # UP2-P11: W0-D5-TRACE measured metrics (fail-closed until populated by real 40L trace!)
        self._w0_d5_trace_metrics: Optional[Tuple[float, float]] = None
        # UP7-P10 Wave 1: bounded per-UID trim deficit for canonical waterfill tie-breaking
        self._trim_deficit_by_uid: dict[str, float] = {}
        self._slot_to_uid: dict[int, str] = {}

    def set_w0_d5_trace_metrics(self, std_du_40l: float, r_pred: float) -> None:
        """Record measured 40L W0-D5-TRACE metrics for EcoSpec gating."""
        self._w0_d5_trace_metrics = (float(std_du_40l), float(r_pred))

    def clear_w0_d5_trace_metrics(self) -> None:
        self._w0_d5_trace_metrics = None

    def evaluate_ecospec_gate(
        self,
        *,
        temperature: float,
        top_k: int,
        delta_t_verify_ms: float,
        t_cycle_ms: float,
        delta_e_tau: float,
        e_tau: float,
        t_keep_ms: float,
    ) -> EcoSpecGateResult:
        has_trace = self._w0_d5_trace_metrics is not None
        std_du = self._w0_d5_trace_metrics[0] if has_trace else 0.0
        r_pred = self._w0_d5_trace_metrics[1] if has_trace else 0.0
        return evaluate_ecospec_gate_py(
            temperature=temperature,
            top_k=top_k,
            has_w0_trace=has_trace,
            std_du_40l=std_du,
            r_pred=r_pred,
            delta_t_verify_ms=delta_t_verify_ms,
            t_cycle_ms=t_cycle_ms,
            delta_e_tau=delta_e_tau,
            e_tau=e_tau,
            t_keep_ms=t_keep_ms,
        )

    def _init_slot_alpha(self, slot_id: int) -> None:
        sid = int(slot_id)
        num = self._slot_alpha_prior * self._slot_alpha_prior_weight
        den = self._slot_alpha_prior_weight
        self._slot_alpha_num[sid] = num
        self._slot_alpha_den[sid] = den
        self._slot_alpha_ema[sid] = self._slot_alpha_prior
        self._slot_was_k0_bypass.pop(sid, None)

    def ensure_slot_alpha(self, slot_id: int) -> float:
        """Ensure slot has initialized finite ratio-EMA state (prior 0.78 on first sight)."""
        sid = int(slot_id)
        if sid not in self._slot_alpha_num or sid not in self._slot_alpha_den:
            self._init_slot_alpha(sid)
            return self._slot_alpha_prior
        num = float(self._slot_alpha_num[sid])
        den = float(self._slot_alpha_den[sid])
        if not (math.isfinite(num) and math.isfinite(den) and den > 1e-6):
            self._init_slot_alpha(sid)
            return self._slot_alpha_prior
        ratio = max(0.0, min(1.0, num / den))
        self._slot_alpha_ema[sid] = ratio
        return ratio

    def register_slot(
        self,
        slot_id: int,
        tenant_id: str,
        prompt_tokens: Sequence[int],
    ) -> None:
        sid = int(slot_id)
        tid = str(tenant_id or "").strip()
        if not tid:
            raise ValueError(
                "SpecBatchScheduler.register_slot requires a non-empty authenticated tenant_id (NP-9 zero cross-tenant leakage!)"
            )
        self.sa_sam.set_slot_prompt(sid, tid, [int(t) for t in prompt_tokens])
        self._init_slot_alpha(sid)

    def set_active_kv_slabs(self, active_kv_slabs: int) -> None:
        """Adjust ChunkedEpochSAMManager global LRU cap: <=2.0 GiB @ >=4 slabs, <=4.0 GiB @ <=3 slabs."""
        if hasattr(self.sa_sam, "set_active_kv_slabs"):
            self.sa_sam.set_active_kv_slabs(int(active_kv_slabs))

    def evict_sam_on_vm_pressure(
        self,
        avail_clean_gib: float,
        floor_gib: float,
        *,
        margin_gib: float = 2.0,
        evict_chunk_bytes: int = 128 * 1024 * 1024,
    ) -> int:
        """NP-9 vm_watchdog hook: O(1) epoch eviction when `avail_clean < floor + 2.0 GiB`."""
        if not (math.isfinite(float(avail_clean_gib)) and math.isfinite(float(floor_gib))):
            return 0
        if float(avail_clean_gib) >= float(floor_gib) + float(margin_gib):
            return 0
        deficit_gib = (float(floor_gib) + float(margin_gib)) - float(avail_clean_gib)
        target_bytes = max(int(evict_chunk_bytes), int(deficit_gib * float(1 << 30)))
        if hasattr(self.sa_sam, "evict_sam_for_pressure"):
            return int(self.sa_sam.evict_sam_for_pressure(int(target_bytes)))
        return 0

    def chunked_sam_stats(self) -> Any:
        """Return ChunkedSAMStats snapshot from C++20 ChunkedEpochSAMManager."""
        if hasattr(self.sa_sam, "chunked_sam_stats"):
            return self.sa_sam.chunked_sam_stats()
        return None

    def register_slot_async(
        self,
        slot_id: int,
        tenant_id: str,
        prompt_tokens: Sequence[int],
    ) -> None:
        """Async copy-before-enqueue registration via fixed 36-slot `SAArtifact` slab."""
        import numpy as _np

        sid = int(slot_id)
        arr = _np.ascontiguousarray(prompt_tokens, dtype=_np.int32)
        if hasattr(self.sa_sam, "submit_slot_prompt_async"):
            self.sa_sam.submit_slot_prompt_async(sid, str(tenant_id), arr)
        else:
            self.sa_sam.set_slot_prompt(sid, str(tenant_id), [int(t) for t in prompt_tokens])
        self._init_slot_alpha(sid)
    def release_slot(self, slot_id: int) -> None:
        sid = int(slot_id)
        self.sa_sam.clear_slot(sid)
        self._slot_alpha_num.pop(sid, None)
        self._slot_alpha_den.pop(sid, None)
        self._slot_alpha_ema.pop(sid, None)
        self._slot_was_k0_bypass.pop(sid, None)
        uid = self._slot_to_uid.pop(sid, None)
        if uid is not None:
            self._trim_deficit_by_uid.pop(uid, None)
        self._trim_deficit_by_uid.pop(f"slot:{sid}", None)

    def unregister_slot(self, slot_id: int) -> None:
        """Alias for release_slot (clears SA/SAM state and per-slot acceptance EMA)."""
        self.release_slot(slot_id)

    def reset(self) -> None:
        """Reset per-slot acceptance EMAs and controller hysteresis/latency EMAs."""
        self._slot_alpha_num.clear()
        self._slot_alpha_den.clear()
        self._slot_alpha_ema.clear()
        self._slot_was_k0_bypass.clear()
        self._trim_deficit_by_uid.clear()
        self._slot_to_uid.clear()
        self.controller.reset_hysteresis()
        self.controller.reset_ema()

    def observe_target_entropy(
        self,
        slot_id: int,
        h1_val: float,
        *,
        sam_sa_match_len: int = 0,
        struct_tag_hit: bool = False,
        grammar_forced_entry: bool = False,
        new_request: bool = False,
    ) -> Optional[Any]:
        """Record exact streaming target entropy H_1 for slot and query E2 K=0 wake state."""
        h1_f = float(h1_val)
        if not math.isfinite(h1_f) or h1_f < 0.0:
            return None
        sid = int(slot_id)
        self._up5_last_h1[sid] = h1_f
        wake = self._up5_k0_wake.get(sid)
        if wake is None:
            wake = _Up5K0WakeController()
            self._up5_k0_wake[sid] = wake
        return wake.step(
            h1_cur=h1_f,
            sam_sa_match_len=int(sam_sa_match_len),
            struct_tag_hit=bool(struct_tag_hit),
            grammar_forced_entry=bool(grammar_forced_entry),
            new_request=bool(new_request),
        )

    def plan_fast_k_coupled_step(
        self,
        menus: Sequence[Sequence[Any]],
        *,
        mean_ctx: float = 128.0,
        max_ctx: float = 128.0,
        is_stochastic: bool = False,
        slo_ms: float = 200.0,
        e_uniq: float = 0.0,
    ) -> Any:
        """Run UP5-P4 Fast K-Coupled Hull planner backed by live p=9 RLS latency state."""
        return _up5_plan_fast_k_coupled(
            menus,
            mean_ctx=float(mean_ctx),
            max_ctx=float(max_ctx),
            is_stochastic=bool(is_stochastic),
            slo_ms=float(slo_ms),
            m_hard_cap=_UP5_VERIFY_CAPTURE_CAP_M,
            rls=self.up5_rls,
            e_uniq=float(e_uniq),
        )

    def observe_acceptance_ema(
        self,
        slot_id: int,
        k_used: int,
        acc_draft: int,
        *,
        draft_source: str = "DSPARK_MTP",
    ) -> float:
        """Update per-slot unbiased two-EMA ratio estimator from verified draft outcome.

        NP-9 (RT1-D5-13): Strictly excludes `GRAMMAR_FORCED` and `SA_SAM_WORKSPACE` drafts so
        forced/deterministic literals NEVER inflate DSpark's neural acceptance EMA!

        Tracks numerator `s_ema` (`acc_draft`) and denominator `n_ema` (`min(acc_draft + 1, k_used)`)
        separately with `0.90/0.10` decay so `E[s_ema] / E[n_ema] == p` under truncated geometric
        draws (eliminating `-0.17..-0.20` Jensen bias of scalar ratio EMAs).

        When verifying a recovery probe out of `K=0` bypass (`_slot_was_k0_bypass[sid]`), applies
        asymmetric upward recovery ONLY when the probe actually succeeds (`acc_draft >= 2`), while
        leaving `acc_draft == 0` strictly low so sustained HardMath stays pinned in `K=0`.
        """
        sid = int(slot_id)
        if str(draft_source).upper() in ("GRAMMAR_FORCED", "SA_SAM_WORKSPACE"):
            return self.ensure_slot_alpha(sid)
        if sid not in self._slot_alpha_num or sid not in self._slot_alpha_den:
            prev_num = self._slot_alpha_prior * self._slot_alpha_prior_weight
            prev_den = self._slot_alpha_prior_weight
        else:
            prev_num = float(self._slot_alpha_num[sid])
            prev_den = float(self._slot_alpha_den[sid])
            if not (math.isfinite(prev_num) and math.isfinite(prev_den) and prev_den > 1e-6):
                prev_num = self._slot_alpha_prior * self._slot_alpha_prior_weight
                prev_den = self._slot_alpha_prior_weight

        ku = int(k_used)
        if ku <= 0:
            ratio = max(0.0, min(1.0, prev_num / max(prev_den, 1e-6)))
            self._slot_alpha_num[sid] = prev_num
            self._slot_alpha_den[sid] = prev_den
            self._slot_alpha_ema[sid] = ratio
            return ratio

        ad = max(0, min(int(acc_draft), ku))
        n_trials = float(min(ad + 1, ku))
        s_ema = 0.90 * prev_num + 0.10 * float(ad)
        n_ema = 0.90 * prev_den + 0.10 * n_trials

        was_k0 = bool(self._slot_was_k0_bypass.pop(sid, False))
        if was_k0 and ad >= 2:
            emp_alpha = float(ad) / max(n_trials, 1e-6)
            if math.isfinite(emp_alpha):
                if emp_alpha >= 0.65:
                    s_ema = max(s_ema, 0.75 * n_ema)
                else:
                    s_ema = max(s_ema, 0.50 * s_ema + 0.50 * emp_alpha * n_ema)

        raw_ratio = s_ema / max(n_ema, 1e-6)
        if not math.isfinite(raw_ratio):
            raw_ratio = 0.70
            s_ema = raw_ratio * self._slot_alpha_prior_weight
            n_ema = self._slot_alpha_prior_weight
        ratio = max(0.0, min(1.0, raw_ratio))
        self._slot_alpha_num[sid] = s_ema
        self._slot_alpha_den[sid] = n_ema
        self._slot_alpha_ema[sid] = ratio
        return ratio

    def observe_k0_bypass_step(self, slot_id: int) -> float:
        """Mark slot as having executed a K=0 bypass step without altering its EMA.

        Leaves the slot's EMA untouched so sustained HardMath stays pinned in K=0, while
        recording `_slot_was_k0_bypass[sid] = True` so the next `k0_probe_interval` probe
        can apply asymmetric upward recovery if `acc_draft >= 2`.
        """
        sid = int(slot_id)
        self._slot_was_k0_bypass[sid] = True
        return self.ensure_slot_alpha(sid)

    def effective_alphas_for_slots(
        self,
        slot_ids: Sequence[int],
        per_req_raw_confs: Optional[Sequence[Sequence[float]]] = None,
        *,
        is_stochastic: bool = False,
    ) -> List[float]:
        """Compute per-slot effective survival alpha using calibrated HierPlatt directly.

        NP-8 (RT1-D5-01 / RT1-D5-03): Removes the legacy 90/10 EMA dilution so calibrated
        multi-depth HierPlatt drives planning directly whenever finite confidences are present
        (and HierPlatt's OPS ECE monitor is healthy); falls back cleanly to unbiased slot ratio-EMA
        only when confidences are absent/non-finite or when HierPlatt ECE fallback is active.
        """
        platt = self.controller.platt()
        ece_fb = bool(hasattr(platt, "is_ece_fallback_active") and platt.is_ece_fallback_active(bool(is_stochastic)))
        out: List[float] = []
        for i, s in enumerate(slot_ids):
            sid = int(s)
            if sid in self._slot_alpha_num and sid in self._slot_alpha_den:
                num = float(self._slot_alpha_num[sid])
                den = float(self._slot_alpha_den[sid])
                if math.isfinite(num) and math.isfinite(den) and den > 1e-6:
                    ema = max(0.0, min(1.0, num / den))
                else:
                    ema = 0.70
            elif sid in self._slot_alpha_ema:
                raw_ema = float(self._slot_alpha_ema[sid])
                ema = max(0.0, min(1.0, raw_ema)) if math.isfinite(raw_ema) else 0.70
            else:
                ema = self._slot_alpha_prior

            raw_row = (
                per_req_raw_confs[i]
                if (per_req_raw_confs is not None and i < len(per_req_raw_confs))
                else None
            )
            platt_vals: List[float] = []
            if raw_row and not ece_fb:
                for depth_idx, c in enumerate(raw_row):
                    try:
                        c_f = float(c)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(c_f):
                        continue
                    pc = float(platt.calibrate(c_f, bool(is_stochastic), int(depth_idx)))
                    if math.isfinite(pc):
                        platt_vals.append(pc)
            raw_eff = sum(platt_vals) / float(len(platt_vals)) if platt_vals else ema
            if not math.isfinite(raw_eff):
                raw_eff = ema if math.isfinite(ema) else 0.70
            eff_a = max(0.05, min(0.98, raw_eff))
            out.append(eff_a)
        return out

    def evict_tenant(self, tenant_id: str) -> None:
        self.sa_sam.evict_tenant(str(tenant_id))

    def observe_confidence(
        self,
        raw_conf: float,
        accepted: bool,
        *,
        is_stochastic: bool,
        lr: float = 0.05,
        depth: int = 0,
        draft_source: str = "DSPARK_MTP",
    ) -> None:
        if str(draft_source).upper() in ("GRAMMAR_FORCED", "SA_SAM_WORKSPACE"):
            return
        rc = float(raw_conf)
        lr_f = float(lr)
        if not (math.isfinite(rc) and math.isfinite(lr_f)):
            return
        self.controller.platt().update(rc, bool(accepted), bool(is_stochastic), lr_f, int(depth))

    def observe_mode_a_outcome(
        self,
        slot_id: int,
        drafted_k: int,
        accepted_k: int,
        was_mode_a: bool,
    ) -> None:
        self.sa_sam.observe_slot_outcome(int(slot_id), int(drafted_k), int(accepted_k), bool(was_mode_a))

    def observe_verify_ms(
        self,
        m_total: int,
        *,
        is_k0: bool,
        elapsed_ms: float,
        batch_size: int | None = None,
        ctx_len: int = 0,
    ) -> None:
        """Feed live GPU step latency into 40-cell 2D-RLS LUT (and scalar EMA mirror)."""
        em = float(elapsed_ms)
        if math.isfinite(em) and em > 0.0 and m_total > 0:
            if batch_size is not None and batch_size > 0 and hasattr(self.controller, "observe_verify_ms_2d"):
                self.controller.observe_verify_ms_2d(
                    int(batch_size), int(m_total), int(ctx_len), bool(is_k0), em
                )
            else:
                self.controller.observe_verify_ms(int(m_total), bool(is_k0), em)

    def observe_cycle_reward(
        self,
        realized_tokens: float,
        cycle_ms: float,
        *,
        batch_size: int,
        ctx_len: int = 0,
    ) -> None:
        """Feed realized cycle tokens & duration into Renewal-Reward Dinkelbach lambda_hat EWMA."""
        rt = float(realized_tokens)
        cm = float(cycle_ms)
        if (
            math.isfinite(rt)
            and math.isfinite(cm)
            and rt > 0.0
            and cm > 0.5
            and batch_size > 0
            and hasattr(self.controller, "observe_cycle_reward")
        ):
            self.controller.observe_cycle_reward(rt, cm, int(batch_size), int(ctx_len))

    def bump_lut_epoch(self) -> None:
        if hasattr(self.controller, "bump_lut_epoch"):
            self.controller.bump_lut_epoch()

    def observe_coupled_ms(
        self,
        batch_size: int,
        m_total: int,
        max_ctx: int,
        *,
        batch_mask384: bytes | bytearray | None = None,
        e_t: float | None = None,
        elapsed_ms: float,
        sigma_eta: float = 0.0,
        lut_epoch: int = 0,
        e_lut: float = -1.0,
    ) -> int | None:
        """Feed FC[9] batch_mask384[40][32] exact E_t (sigma_eta==0) into NP-8 wide-ridge RLS."""
        em = float(elapsed_ms)
        if not (math.isfinite(em) and em > 0.0 and batch_size > 0 and m_total > 0):
            return None
        pop_val: int | None = None
        if isinstance(batch_mask384, bytearray):
            pop_val = int(self._ext.batch_mask384_popcount_and_clear(batch_mask384))
            eff_e = float(pop_val)
        elif isinstance(batch_mask384, bytes):
            pop_val = int(self._ext.batch_mask384_popcount(batch_mask384))
            eff_e = float(pop_val)
        elif e_t is not None and math.isfinite(float(e_t)):
            eff_e = float(e_t)
        else:
            return None
        self.controller.observe_coupled(
            int(batch_size),
            int(m_total),
            int(max_ctx),
            eff_e,
            em,
            float(sigma_eta),
            int(lut_epoch),
            float(e_lut),
        )
        return pop_val

    def predict_coupled_ms(
        self,
        batch_size: int,
        m_total: int,
        max_ctx: int,
        e_t: float,
        *,
        e_lut: float = -1.0,
    ) -> float:
        """Predict step latency via NP-8 40-cell coupled equation + wide-ridge c_e_hat."""
        return float(
            self.controller.predict_coupled_ms(
                int(batch_size), int(m_total), int(max_ctx), float(e_t), float(e_lut)
            )
        )

    def plan_decode_step(
        self,
        slot_ids: Sequence[int],
        *,
        alphas: Optional[Sequence[float]] = None,
        per_req_raw_confs: Optional[Sequence[Sequence[float]]] = None,
        new_tokens: Sequence[Sequence[int]] | None = None,
        tails: Sequence[Sequence[int]] | None = None,
        root_max_qs: Sequence[float | None] | None = None,
        request_uids: Sequence[str] | None = None,
        is_stochastic: bool = False,
        has_sampling_filters: bool = False,
        temperature: float = 0.0,
        top_k: int = 0,
        ctx_len: int = 128,
        cycle_ms_slo_ratio: float = DEFAULT_CYCLE_MS_SLO_RATIO,
        low_p_itl_cap_ms: float = 0.0,
        low_p_itl_slo_ratio: float = DEFAULT_LOW_P_ITL_SLO_RATIO,
        use_m_tile_snap: bool = True,
        deadline_us: int = 250,
        allow_fixed_m_swap: bool = False,
    ) -> SpecDecodeStepPlan:
        b = len(slot_ids)
        if b == 0:
            return SpecDecodeStepPlan(
                slot_ids=[],
                r_per_req=[],
                m_total=0,
                r_cap=1,
                max_k=0,
                k0_bypass=False,
                update_dspark_ring=True,
                expected_tps=0.0,
                treespark_decisions=[],
                mode_a_flags=[],
                mode_a_draft_tokens=[],
            )

        # 1. NP-8 Renewal-Reward Dinkelbach + HierPlatt + 2D (B, M, ctx) roofline KKT plan.
        #    When BOTH `alphas` and `per_req_raw_confs` are supplied, `alphas` takes
        #    precedence for KKT planning while `per_req_raw_confs` is STILL forwarded
        #    to `select_treespark_policy(...)` (FIXABLE-1)!
        if alphas is not None:
            eff_alphas: List[float] = []
            for a in alphas:
                af = float(a)
                if not math.isfinite(af):
                    af = 0.70
                eff_alphas.append(max(0.0, min(0.9999, af)))
            if hasattr(self.controller, "plan_batch_2d"):
                kkt = self.controller.plan_batch_2d(
                    eff_alphas,
                    int(max(0, ctx_len)),
                    [],
                    bool(is_stochastic),
                    bool(has_sampling_filters),
                    bool(use_m_tile_snap),
                    float(cycle_ms_slo_ratio),
                    float(low_p_itl_cap_ms),
                    float(low_p_itl_slo_ratio),
                )
            else:
                kkt = self.controller.plan_batch(
                    eff_alphas,
                    is_stochastic=bool(is_stochastic),
                    use_m_tile_snap=bool(use_m_tile_snap),
                    r_max_override=self.r_max,
                    ctx_len=int(ctx_len),
                    allow_fixed_m_swap=bool(allow_fixed_m_swap),
                )
        elif per_req_raw_confs is not None:
            sanitized_confs: list[list[float]] = []
            for rc in per_req_raw_confs:
                row_c: list[float] = []
                for c in rc:
                    try:
                        cf = float(c)
                    except (TypeError, ValueError):
                        cf = 0.70
                    if not math.isfinite(cf):
                        cf = 0.70
                    row_c.append(cf)
                sanitized_confs.append(row_c)
            platt = self.controller.platt()
            eff_alphas = [
                (
                    sum(float(platt.calibrate(c, bool(is_stochastic))) for c in rc) / float(len(rc))
                    if rc
                    else 0.70
                )
                for rc in sanitized_confs
            ]
            kkt = self.controller.plan_from_confs(
                sanitized_confs,
                is_stochastic=bool(is_stochastic),
                use_m_tile_snap=bool(use_m_tile_snap),
                r_max_override=self.r_max,
                ctx_len=int(ctx_len),
                allow_fixed_m_swap=bool(allow_fixed_m_swap),
            )
            eff_alphas = [0.78] * b
        else:
            eff_alphas = [0.80] * b
            if hasattr(self.controller, "plan_batch_2d"):
                kkt = self.controller.plan_batch_2d(
                    eff_alphas,
                    int(max(0, ctx_len)),
                    [],
                    bool(is_stochastic),
                    bool(has_sampling_filters),
                    bool(use_m_tile_snap),
                    float(cycle_ms_slo_ratio),
                    float(low_p_itl_cap_ms),
                    float(low_p_itl_slo_ratio),
                )
            else:
                kkt = self.controller.plan_batch(
                    eff_alphas,
                    is_stochastic=bool(is_stochastic),
                    use_m_tile_snap=bool(use_m_tile_snap),
                    r_max_override=self.r_max,
                    ctx_len=int(ctx_len),
                    allow_fixed_m_swap=bool(allow_fixed_m_swap),
                )

        r_per_req = list(kkt.r_per_req)
        # FIXABLE-3: When emitting a K=0 recovery probe (`not kkt.k0_bypass`) for a slot
        # previously in K=0 bypass, ensure at least K=2 (`r_per_req[i] >= 3`) so the probe
        # can distinguish genuine recovery (`acc_draft >= 2`) from 1-token HardMath noise.
        if not kkt.k0_bypass and self.r_max >= 3:
            for i, s in enumerate(slot_ids):
                if self._slot_was_k0_bypass.get(int(s), False) and r_per_req[i] == 2:
                    r_per_req[i] = 3
        mode_a_flags = [False] * b
        mode_a_p_emps = [0.0] * b
        mode_a_drafts: list[list[int]] = [[] for _ in range(b)]

        eff_uids: list[str] = []
        for i, s in enumerate(slot_ids):
            sid = int(s)
            if request_uids is not None and i < len(request_uids) and request_uids[i]:
                uid = str(request_uids[i])
            else:
                uid = f"slot:{sid}"
            eff_uids.append(uid)
            self._slot_to_uid[sid] = uid

        # 2. Parallel C++20 Reversed-SA + 8K Unified-OA SAM + Tenant Trie SpinPool
        #    UP7-P10 Wave 1: apply_waterfill_trim=False so canonical trim runs EXACTLY ONCE
        #    after TreeSpark adaptive_expand (eliminating legacy double front/tail trim!).
        if tails is not None:
            nt = (
                [[int(x) for x in row] for row in new_tokens]
                if new_tokens is not None
                else [[] for _ in range(b)]
            )
            tl = [[int(x) for x in row] for row in tails]
            try:
                sa_res = self.sa_sam.step_batch(
                    [int(s) for s in slot_ids],
                    nt,
                    tl,
                    r_per_req,
                    int(deadline_us),
                    eff_uids,
                    eff_alphas,
                    [self._trim_deficit_by_uid.get(uid, 0.0) for uid in eff_uids],
                    False,
                )
            except TypeError:
                sa_res = self.sa_sam.step_batch(
                    [int(s) for s in slot_ids],
                    nt,
                    tl,
                    r_per_req,
                    int(deadline_us),
                )
            r_max_mode_a_eff = 64 if b <= 4 else R_MAX_MODE_A
            for i, sr in enumerate(sa_res):
                if sr.mode_a_triggered:
                    mode_a_flags[i] = True
                    mode_a_p_emps[i] = float(sr.p_emp) if math.isfinite(float(sr.p_emp)) else 0.0
                    mode_a_drafts[i] = list(sr.draft_tokens)
                    r_per_req[i] = min(r_max_mode_a_eff, int(sr.proposed_r))
                elif b >= 16:
                    # Respect water-filled B>=16 trim applied inside SpinPool when active
                    r_per_req[i] = min(R_MAX_NEURAL, int(sr.proposed_r))

            # If any Mode A slot widened past r_max_neural=6, enforce UP2-P11 ITL SLO guard
            # (`cycle_ms <= 1.15 * cycle_ms_r6` + explicit `low_p_itl` ceiling)!
            # S-0216: For B<=4 pure Mode A batches (all slots hit exact suffix match, zero
            # neural siblings to starve), allow wide Mode A continuation up to 64 tokens.
            if any(mode_a_flags) and hasattr(self.controller, "plan_batch_2d") and not (b <= 4 and all(mode_a_flags)):
                kkt_ma = self.controller.plan_batch_2d(
                    eff_alphas,
                    int(max(0, ctx_len)),
                    [1 if f else 0 for f in mode_a_flags],
                    bool(is_stochastic),
                    bool(has_sampling_filters),
                    bool(use_m_tile_snap),
                    float(cycle_ms_slo_ratio),
                    float(low_p_itl_cap_ms),
                    float(low_p_itl_slo_ratio),
                )
                kkt = kkt_ma
                # FIXABLE-3: Clamp ALL rows (both Mode-A and non-Mode-A) to kkt_ma.r_per_req[i]
                # so predicted_cycle_ms <= 1.15 * cycle_ms_r6 and low_p_itl stay strictly satisfied!
                for i in range(b):
                    r_per_req[i] = min(r_per_req[i], int(kkt_ma.r_per_req[i]))
                    if mode_a_flags[i]:
                        max_k_i = max(0, r_per_req[i] - 1)
                        if len(mode_a_drafts[i]) > max_k_i:
                            mode_a_drafts[i] = mode_a_drafts[i][:max_k_i]
                        if r_per_req[i] <= 1:
                            mode_a_flags[i] = False

        # 3. TreeSpark policy per non-Mode-A, non-K0 slot
        treespark_decisions: List[_pctree.TreeSparkPolicyDecision] = []
        for i in range(b):
            if mode_a_flags[i] or r_per_req[i] <= 1:
                treespark_decisions.append(
                    _pctree.TreeSparkPolicyDecision(
                        mode="linear_chain",
                        target_n=r_per_req[i],
                        swap_tail_for_branch=False,
                        branch_depth=0,
                        realization_independent=True,
                    )
                )
            else:
                raw_c_i = (
                    per_req_raw_confs[i]
                    if (per_req_raw_confs is not None and i < len(per_req_raw_confs))
                    else None
                )
                if raw_c_i is not None:
                    confs_i: list[float] | None = (
                        sanitized_confs[i]
                        if (alphas is None and i < len(sanitized_confs))
                        else None
                    )
                    if confs_i is None:
                        tmp_c: list[float] = []
                        for c in raw_c_i:
                            try:
                                cf = float(c)
                            except (TypeError, ValueError):
                                cf = 0.70
                            if not math.isfinite(cf):
                                cf = 0.70
                            tmp_c.append(cf)
                        confs_i = tmp_c
                    if not confs_i:
                        confs_i = None
                else:
                    confs_i = None
                rmq_raw = (
                    root_max_qs[i]
                    if (root_max_qs is not None and i < len(root_max_qs))
                    else None
                )
                rmq_i = (
                    float(rmq_raw)
                    if (rmq_raw is not None and math.isfinite(float(rmq_raw)))
                    else None
                )
                dec = _pctree.select_treespark_policy(
                    b,
                    is_stochastic=bool(is_stochastic),
                    conf_scores=confs_i,
                    root_max_q=rmq_i,
                    base_budget=r_per_req[i],
                )
                treespark_decisions.append(dec)
                # Adaptive expansion applies at B in {1..4, 24}; keep B>=16 waterfill <= 512 (UP5-P4)
                if dec.mode == "adaptive_expand":
                    r_per_req[i] = dec.target_n

        # UP7-P10 Wave 1: Single unified p_emp-aware canonical waterfill trim
        # keyed by (p_marg asc, -trim_deficit_uid[uid], blake2b_u64(uid)).
        # Cap binds lockstep to `_ext.WATERFILL_CAP_B16` (stays 192 until NP-3/4/8/9 bump).
        waterfill_cap = int(self._ext.WATERFILL_CAP_B16)
        if b >= 16 and sum(r_per_req) > waterfill_cap:
            r_before = list(r_per_req)
            if hasattr(self._ext, "canonical_waterfill_trim_uids"):
                trimmed_r, _trimmed_w = self._ext.canonical_waterfill_trim_uids(
                    eff_uids,
                    r_per_req,
                    [1 if f else 0 for f in mode_a_flags],
                    eff_alphas,
                    mode_a_p_emps,
                    [self._trim_deficit_by_uid.get(uid, 0.0) for uid in eff_uids],
                    waterfill_cap,
                )
                r_per_req = [int(v) for v in trimmed_r]
            else:
                excess = sum(r_per_req) - waterfill_cap
                for i in range(b):
                    if excess <= 0:
                        break
                    if not mode_a_flags[i] and r_per_req[i] > 4:
                        cut = min(r_per_req[i] - 4, excess)
                        r_per_req[i] -= cut
                        excess -= cut
                for i in range(b):
                    if excess <= 0:
                        break
                    if r_per_req[i] > 6:
                        cut = min(r_per_req[i] - 6, excess)
                        r_per_req[i] -= cut
                        excess -= cut
                for i in range(b):
                    if excess <= 0:
                        break
                    if r_per_req[i] > 1:
                        cut = min(r_per_req[i] - 1, excess)
                        r_per_req[i] -= cut
                        excess -= cut
            for i in range(b):
                cut_i = r_before[i] - r_per_req[i]
                if cut_i > 0:
                    uid = eff_uids[i]
                    self._trim_deficit_by_uid[uid] = self._trim_deficit_by_uid.get(uid, 0.0) + float(cut_i)
            # Synchronize mode_a_drafts, mode_a_flags, and treespark_decisions
            # after canonical waterfill trims r_per_req[i]!
            for i in range(b):
                max_k_i = max(0, r_per_req[i] - 1)
                if len(mode_a_drafts[i]) > max_k_i:
                    mode_a_drafts[i] = mode_a_drafts[i][:max_k_i]
                if r_per_req[i] <= 1:
                    mode_a_flags[i] = False
                dec_i = treespark_decisions[i]
                if dec_i.target_n != r_per_req[i]:
                    new_mode = (
                        "linear_chain"
                        if (r_per_req[i] <= 6 and dec_i.mode == "adaptive_expand")
                        else dec_i.mode
                    )
                    treespark_decisions[i] = _pctree.TreeSparkPolicyDecision(
                        mode=new_mode,
                        target_n=r_per_req[i],
                        swap_tail_for_branch=bool(dec_i.swap_tail_for_branch and r_per_req[i] >= 4),
                        branch_depth=dec_i.branch_depth,
                        realization_independent=dec_i.realization_independent,
                    )

        m_total = sum(r_per_req)
        r_cap = max(r_per_req) if r_per_req else 1
        max_k = max(0, r_cap - 1)
        is_k0_bypass = max_k == 0
        if is_k0_bypass:
            for s in slot_ids:
                self._slot_was_k0_bypass[int(s)] = True
        pred_cycle_ms = float(getattr(kkt, "predicted_cycle_ms", 0.0) or 0.0)
        pred_cycle_ms_r6 = float(getattr(kkt, "predicted_cycle_ms_r6", pred_cycle_ms) or pred_cycle_ms)
        pred_low_p_itl_ms = float(getattr(kkt, "predicted_low_p_itl_ms", pred_cycle_ms) or pred_cycle_ms)
        slo_clamped = bool(getattr(kkt, "slo_clamped", False))
        # Fail-closed EcoSpec decision unless W0-D5-TRACE + net-win pass
        ecospec_dec = evaluate_ecospec_gate_py(
            temperature=float(temperature),
            top_k=int(top_k),
            has_w0_trace=self._w0_d5_trace_metrics is not None,
            std_du_40l=self._w0_d5_trace_metrics[0] if self._w0_d5_trace_metrics is not None else 0.0,
            r_pred=self._w0_d5_trace_metrics[1] if self._w0_d5_trace_metrics is not None else 0.0,
            delta_t_verify_ms=0.0,
            t_cycle_ms=max(pred_cycle_ms, 1.0),
            delta_e_tau=0.0,
            e_tau=max(float(getattr(kkt, "expected_tokens", 1.0) or 1.0), 1.0),
            t_keep_ms=0.0,
        )
        return SpecDecodeStepPlan(
            slot_ids=[int(s) for s in slot_ids],
            r_per_req=r_per_req,
            m_total=m_total,
            r_cap=r_cap,
            max_k=max_k,
            k0_bypass=is_k0_bypass,
            update_dspark_ring=True,  # ALWAYS True in v3!
            expected_tps=float(kkt.expected_tps),
            treespark_decisions=treespark_decisions,
            mode_a_flags=mode_a_flags,
            mode_a_draft_tokens=mode_a_drafts,
            predicted_cycle_ms=pred_cycle_ms,
            predicted_cycle_ms_r6=pred_cycle_ms_r6,
            predicted_low_p_itl_ms=pred_low_p_itl_ms,
            slo_clamped=slo_clamped,
            ecospec_decision=ecospec_dec,
        )


# ============================================================================
# 4. Pure-Python Off-Executor Text Tokenization (O3B-P7 / RT2-D5-04)
# ============================================================================


class PurePythonTextTokenizer:
    """Bit-exact off-executor text-only tokenizer for DeepSeek-V4.1 (`list[int]`, 0 `mx.array`).

    Guarantees (RT2-D5-04):
      1. NEVER calls `Processor.__call__()` or touches MLX (`mx.array` / `mx.ones`) on CPU threads.
      2. Routes ONLY text-only `model_type == "deepseek_v41"` requests off `_mlx_executor`;
         every 32L Vision / multimodal request remains 100% untouched on `_mlx_executor`!
      3. Enforces `add_special_tokens=False` (`encode_messages` already prepends BOS).
      4. Enforces `TOKENIZERS_PARALLELISM=false` to avoid Rust rayon oversubscription.
      5. Hard `ids.count(129264) == 0` guard (even on `_prefix_tokens` cache paths!).
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        image_token_id: int = V41_IMAGE_TOKEN_ID,
        max_workers: int = 4,
        prefix_tokens: Optional[Any] = None,
        prefix_tokens_min_chars: int = 32768,
        turn_trie: Any = None,
        shm_pool: Any = None,
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self._tokenizer = tokenizer
        self._image_token_id = int(image_token_id)
        self._prefix_tokens = prefix_tokens
        self._prefix_tokens_min_chars = int(prefix_tokens_min_chars)
        self._turn_trie = turn_trie
        self._shm_pool = shm_pool
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(8, int(max_workers))),
            thread_name_prefix="v41-text-tok",
        )
        self._use_fast_backend = self._probe_backend_parity()

    def _probe_backend_parity(self) -> bool:
        """Load-time equality probe between backend_tokenizer.encode(..., False).ids and tokenizer.encode."""
        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        if backend is None or not callable(getattr(backend, "encode", None)):
            return False
        probe = "<｜begin▁of▁sentence｜>Hello, DeepSeek V4.1! 12345\n"
        try:
            ref = list(self._tokenizer.encode(probe, add_special_tokens=False))
            fast_res = backend.encode(probe, add_special_tokens=False)
            fast = list(getattr(fast_res, "ids", fast_res))
            return ref == fast
        except Exception:
            return False

    @staticmethod
    def can_bypass_mlx_executor(
        model_type: Optional[str],
        *,
        images: Any = None,
        audio: Any = None,
        videos: Any = None,
        is_tokenized_prompt: bool = False,
        image_mask: Any = None,
        mm_token_type_ids: Any = None,
        token_type_ids: Any = None,
        vlm_inputs_embeds: Any = None,
        vlm_extra_kwargs: Any = None,
        extra_body: Any = None,
        messages: Any = None,
        **extra_kwargs: Any,
    ) -> bool:
        """Strict UP7-P1 / RT2-D5-04 bypass predicate: multimodal stays on `_mlx_executor`."""
        if model_type != "deepseek_v41":
            return False
        if images or audio or videos or is_tokenized_prompt:
            return False
        if (
            image_mask is not None
            or mm_token_type_ids is not None
            or token_type_ids is not None
            or vlm_inputs_embeds is not None
            or vlm_extra_kwargs is not None
        ):
            return False
        if isinstance(extra_body, dict) and any(
            extra_body.get(k) is not None
            for k in (
                "images",
                "image",
                "image_url",
                "audio",
                "audio_url",
                "videos",
                "video",
                "video_url",
                "image_mask",
                "mm_token_type_ids",
                "token_type_ids",
            )
        ):
            return False
        if any(
            extra_kwargs.get(k) is not None
            for k in (
                "image_mask",
                "mm_token_type_ids",
                "token_type_ids",
                "vlm_inputs_embeds",
                "vlm_extra_kwargs",
                "vlm_image_hash",
            )
        ):
            return False
        if messages is not None:
            from ...utils.image import has_unextracted_media_parts

            if has_unextracted_media_parts(messages):
                return False
        return True

    def encode_text_only_sync(self, prompt: str) -> Tuple[List[int], None, None, None, int, List[Any]]:
        """Encode rendered DeepSeek-V4.1 prompt string into pure Python `list[int]` (zero MLX!)."""
        if not isinstance(prompt, str):
            raise TypeError("PurePythonTextTokenizer.encode_text_only_sync expects a str prompt")

        shm_pool = getattr(self, "_shm_pool", None)
        if (
            shm_pool is not None
            and len(prompt) >= getattr(shm_pool, "_long_threshold_chars", 65_536)
        ):
            span = shm_pool.encode_long_span(prompt, add_special_tokens=False)
            ids = span.to_list()
        elif (
            self._prefix_tokens is not None
            and len(prompt) >= self._prefix_tokens_min_chars
        ):
            ids = self._prefix_tokens.encode(prompt)
        elif self._use_fast_backend:
            fast_res = self._tokenizer.backend_tokenizer.encode(prompt, add_special_tokens=False)
            raw_ids = getattr(fast_res, "ids", fast_res)
            ids = raw_ids if isinstance(raw_ids, list) else list(raw_ids)
        else:
            raw_ids = self._tokenizer.encode(prompt, add_special_tokens=False)
            ids = raw_ids if isinstance(raw_ids, list) else list(raw_ids)

        # Mandatory RT2-D5-04 image_token_id parity guard (catches stray 129264 on ALL paths!)
        if ids.count(self._image_token_id) != 0:
            raise ValueError(
                f"Image placeholder token ({self._image_token_id}) found in text-only prompt "
                f"(count={ids.count(self._image_token_id)}, expected 0)"
            )

        return (ids, None, None, None, 0, [])

    def shed_turn_trie_memory(self, target_bytes: int | None = None) -> int:
        """Evict unpinned TurnCheckpointRadixTrie leaves down to target watermark."""
        if self._turn_trie is None:
            return 0
        return int(self._turn_trie.shed_to_watermark(target_bytes))

    def encode_messages_text_only_sync(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking_mode: str = "thinking",
        drop_thinking: bool = True,
        tools: list[dict[str, Any]] | None = None,
        ingress_digests: Any = None,
    ) -> tuple[list[int], None, None, None, int, list[Any]]:
        """Render & tokenize text-only DeepSeek-V4.1 messages via TurnTrie / encoding_fast."""
        if self._turn_trie is not None:
            dig_chain = (
                ingress_digests.message_chain_digests
                if ingress_digests is not None
                else None
            )
            dig_raw = (
                ingress_digests.message_raw_xxh3
                if ingress_digests is not None
                else None
            )
            dig_tools = (
                ingress_digests.tools_digest
                if (ingress_digests is not None and ingress_digests.has_tools)
                else None
            )
            dig_rf = (
                ingress_digests.response_format_digest
                if (
                    ingress_digests is not None
                    and ingress_digests.has_response_format
                )
                else None
            )
            trie_res = self._turn_trie.encode_messages(
                messages,
                thinking_mode=thinking_mode,
                drop_thinking=drop_thinking,
                tools=tools,
                message_chain_digests=dig_chain,
                message_raw_xxh3=dig_raw,
                tools_sha256=dig_tools,
                response_format_sha256=dig_rf,
            )
            ids = trie_res.to_py_int_list()
            if ids.count(self._image_token_id) != 0:
                raise ValueError(
                    f"Image placeholder token ({self._image_token_id}) found in text-only prompt"
                )
            return (ids, None, None, None, 0, [])
        from .encoding_fast import encode_messages_fast

        rendered = encode_messages_fast(
            messages, thinking_mode, drop_thinking=drop_thinking, tools=tools
        )
        return self.encode_text_only_sync(rendered)

    def submit_text_only(
        self,
        prompt: str,
        *,
        render_fn: Optional[Callable[[], str]] = None,
    ) -> concurrent.futures.Future:
        """Submit text-only tokenization onto the off-executor CPU ThreadPoolExecutor."""
        def _work():
            rendered = render_fn() if render_fn is not None else prompt
            return self.encode_text_only_sync(rendered)

        return self._executor.submit(_work)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)



# ============================================================================
# 5. UP3-P4: Dynamic compute_m_max, Hard MODE1 Gate, & Zero-Wait Tail Policy
# ============================================================================


@dataclass
class MMaxState:
    prev_m_max: int = REGIME1_M_TOTAL
    up_stable_chunks: int = 0


@dataclass(frozen=True)
class MMaxParams:
    dec_base_set24_gib: float = 0.6515
    slope_kib_per_tok: float = 192.0
    hard_floor_gib: float = 14.50
    up_hysteresis_gib: float = 0.50
    min_up_stable: int = 2
    lo_tok: int = 512
    hi_tok: int = REGIME1_M_TOTAL


def make_m_max_params(profile: str = "S13") -> MMaxParams:
    key = profile.strip().upper()
    if key not in UP3_SET24_PROFILES:
        raise ValueError(f"Unknown Set24 profile {profile!r}; expected one of {sorted(UP3_SET24_PROFILES)}")
    dec_base, slope = UP3_SET24_PROFILES[key]
    return MMaxParams(dec_base_set24_gib=dec_base, slope_kib_per_tok=slope)


def _clamp_floor_512(raw_tok: float, lo: int, hi: int) -> int:
    if raw_tok <= float(lo):
        return int(lo)
    floored = (int(raw_tok) // 512) * 512
    return max(int(lo), min(int(hi), floored))


def compute_m_max(
    avail_clean_rev5_gib: float,
    cur_set24_gib: float,
    params: MMaxParams,
    state: MMaxState,
) -> int:
    """Exact pure-Python mirror of v41_integrated_forward.h::compute_m_max().

    Enforces:
      - Exact Set24 slope (S13: 192 KiB/tok, S3: 248, S8: 288)
      - Exact dec_base_set24_gib (S13: 0.6515 GiB)
      - hard_floor_gib = 14.50 GiB (+0.50 GiB cushion above 14.00 GiB rev5 watchdog)
      - Immediate defensive step-down (zero overshoot)
      - 0.50 GiB deadband + 2-chunk up-hysteresis (zero sawtooth oscillation)
    """
    growth_already_alloc = max(0.0, float(cur_set24_gib) - float(params.dec_base_set24_gib))
    budget_gib = (float(avail_clean_rev5_gib) + growth_already_alloc) - float(params.hard_floor_gib)
    tok_per_gib = (1024.0 * 1024.0) / float(params.slope_kib_per_tok)
    raw_m = _clamp_floor_512(budget_gib * tok_per_gib, params.lo_tok, params.hi_tok)

    if raw_m < state.prev_m_max:
        state.prev_m_max = raw_m
        state.up_stable_chunks = 0
        return raw_m
    if raw_m > state.prev_m_max:
        hyst_m = _clamp_floor_512(
            (budget_gib - float(params.up_hysteresis_gib)) * tok_per_gib,
            params.lo_tok,
            params.hi_tok,
        )
        if hyst_m > state.prev_m_max:
            state.up_stable_chunks += 1
            if state.up_stable_chunks >= params.min_up_stable:
                state.prev_m_max = max(state.prev_m_max, hyst_m)
                state.up_stable_chunks = 0
            return state.prev_m_max
    state.up_stable_chunks = 0
    return state.prev_m_max


def compute_v41_k_pack_cap(
    *,
    max_slots: int,
    active_decodes: int,
    mode1_ready: bool,
    max_ctx_tokens: int,
    requested_cap: int = REGIME1_K_PACK_MAX,
) -> int:
    """Compute UP3-P4 K_pack cap under B17 slot safety & Hard MODE1 gate.

    NO G=4 <= 640 MiB escape hatch: if ctx >= 64K and not mode1_ready, cap is strictly <= 4!
    """
    slot_budget = max(1, int(max_slots) - max(0, int(active_decodes)) - 2)
    cap = min(max(1, int(requested_cap)), slot_budget, REGIME1_K_PACK_MAX)
    if int(max_ctx_tokens) >= UP3_MODE1_HARD_GATE_CTX_TOKENS and not mode1_ready:
        cap = min(cap, 4)
    return cap


@dataclass(frozen=True)
class TailBatchDecision:
    policy: str  # "S0" | "S1" | "S3-EXT" | "S2fix" | "SUFFIX_PACK"
    t_wait_ms: float
    batch_size: int
    m_cap: int
    ckpt_mib: float
    skip_idx_blocks: bool
    zero_copy_drop127: bool
    hold_at_l30: bool
    dspark_option_d: bool


def select_zero_wait_tail_batch_policy(
    q_ready: int,
    *,
    m_max: int = REGIME1_M_TOTAL,
    max_prompt_len: int = 4096,
    offline_batch: bool = False,
    suffix_64k_plus: bool = False,
    mode1_ready: bool = True,
    max_slots: int = UP3_RECOMMENDED_MAX_SLOTS,
    active_decodes: int = 0,
    transactional_verify: bool = False,
) -> TailBatchDecision:
    """Strict zero-wait (`t_wait == 0.0`, NEVER hold-at-L30) UP3-P4 idle policy:
      - `q_ready <= 1`                         -> S0 (B=1, 0 B ckpt)
      - `suffix_64k_plus && mode1_ready`       -> SUFFIX_PACK (always-on post-MODE1, K_pack <= 32)
      - `m_max <= 4096` (emergency 4K cap)     -> S2fix (B=2@L24 + B=4@L32, 159.24/188.03 MiB)
      - `q_ready >= 16 or offline_batch`       -> S3-EXT (B=2 8K->L23 + B=4 L24..39, 159.20/188.98 MiB)
      - `2 <= q_ready < 16`                    -> S1 (B=2 x 4K = 8,192, 0 B ckpt, zero-copy drop-127)
    """
    q = max(0, int(q_ready))
    skip_idx = int(max_prompt_len) <= UP3_IDX_BLOCKS_SKIP_CTX_LIMIT
    eff_m = min(max(512, int(m_max)), REGIME1_M_TOTAL)
    k_cap = compute_v41_k_pack_cap(
        max_slots=max_slots,
        active_decodes=active_decodes,
        mode1_ready=mode1_ready,
        max_ctx_tokens=max_prompt_len,
    )

    if q <= 1:
        return TailBatchDecision(
            policy="S0",
            t_wait_ms=0.0,
            batch_size=1,
            m_cap=min(eff_m, 4096 if max_prompt_len <= 4096 else eff_m),
            ckpt_mib=0.0,
            skip_idx_blocks=skip_idx,
            zero_copy_drop127=False,
            hold_at_l30=False,
            dspark_option_d=False,
        )

    if suffix_64k_plus and mode1_ready:
        bsz = min(q, k_cap)
        return TailBatchDecision(
            policy="SUFFIX_PACK",
            t_wait_ms=0.0,
            batch_size=bsz,
            m_cap=eff_m,
            ckpt_mib=0.0,
            skip_idx_blocks=False,
            zero_copy_drop127=False,
            hold_at_l30=False,
            dspark_option_d=(not transactional_verify and 1 < bsz <= UP3_DSPARK_OPTION_D_MAX_SEQS),
        )

    if eff_m <= 4096:
        bsz = min(q, 4, k_cap)
        return TailBatchDecision(
            policy="S2fix",
            t_wait_ms=0.0,
            batch_size=bsz,
            m_cap=4096,
            ckpt_mib=UP3_S2FIX_CKPT_MIB_NO_IDX if skip_idx else UP3_S2FIX_CKPT_MIB_WITH_IDX,
            skip_idx_blocks=skip_idx,
            zero_copy_drop127=True,
            hold_at_l30=False,
            dspark_option_d=(not transactional_verify and 1 < bsz <= UP3_DSPARK_OPTION_D_MAX_SEQS),
        )

    if q >= UP3_S3_EXT_MIN_QUEUE or offline_batch:
        bsz = min(q, 4, k_cap) if q >= 4 else min(q, k_cap)
        return TailBatchDecision(
            policy="S3-EXT",
            t_wait_ms=0.0,
            batch_size=bsz,
            m_cap=eff_m,
            ckpt_mib=UP3_S3_EXT_CKPT_MIB_NO_IDX if skip_idx else UP3_S3_EXT_CKPT_MIB_WITH_IDX,
            skip_idx_blocks=skip_idx,
            zero_copy_drop127=True,
            hold_at_l30=False,
            dspark_option_d=(not transactional_verify and 1 < bsz <= UP3_DSPARK_OPTION_D_MAX_SEQS),
        )

    # Default 2 <= q_ready < 16: S1 (B=2 x 4K = 8,192, 0 B ckpt, zero-copy drop-127!)
    bsz = min(2, q, k_cap)
    return TailBatchDecision(
        policy="S1",
        t_wait_ms=0.0,
        batch_size=bsz,
        m_cap=min(eff_m, 8192),
        ckpt_mib=UP3_S1_CKPT_MIB,
        skip_idx_blocks=skip_idx,
        zero_copy_drop127=True,
        hold_at_l30=False,
        dspark_option_d=(not transactional_verify and 1 < bsz <= UP3_DSPARK_OPTION_D_MAX_SEQS),
    )


def classify_v41_homogeneous_bucket(
    *,
    is_vlm: bool,
    has_cache: bool,
    ced_20l: bool = False,
    is_wedge: bool = False,
) -> str:
    """UP3-P4 (B2/B7/B21c) homogeneous regime bucket classifier.

    Never mixes VLM embeds with text-only sequences in a single super-chunk.
    """
    if is_vlm:
        return "3:vlm"
    if ced_20l:
        return "1:ced_20l"
    if is_wedge:
        return "2c:wedge"
    if has_cache:
        return "2b:suffix_40l"
    return "2a:cold_40l"


# ============================================================================
# 5. UP4-P8: SmoothTokenFlow_EMA (NO D-cut R_i: 6 -> 1 Backfire!)
# ============================================================================


@dataclass
class TokenFlowSlotState:
    slot_id: int
    s_ema: float = 0.78 * 3.0
    n_ema: float = 3.0
    buffered_tokens: int = 0
    in_drip_mode: bool = False
    is_hard_math: bool = False
    first_text_sent: bool = False
    last_emit_ms: float = 0.0
    recent_itls_ms: List[float] = field(default_factory=list)

    @property
    def alpha_hat(self) -> float:
        if not (math.isfinite(self.s_ema) and math.isfinite(self.n_ema) and self.n_ema > 1e-6):
            return 0.70
        return max(0.0, min(1.0, self.s_ema / self.n_ema))


@dataclass(frozen=True)
class TokenFlowEmitPlan:
    slot_id: int
    emit_now: int
    drip_interval_ms: float
    buffer_depth: int
    alpha_hat: float
    in_drip_mode: bool
    is_hard_math: bool
    recommended_r_i: int  # NEVER downgrades HardMath slot individually (no D-cut!)
    bypass_coalesce: bool


class SmoothTokenFlowEMA:
    """UP4-P8 SmoothTokenFlow_EMA egress pacing & sole k_dec burst owner.

    Replaces both `v1` global-min 16ms collapse and RT1 `v2_ModeP_QuantileIso` + `D-cut`:
      - Unbiased `hits/trials` ratio EMA (`hits = tau - 1`, `trials = min(tau, r_used - 1)`).
      - `b_max = 12` burst buffer cap.
      - `ema_step = 0.05` smooth update + `[0.50, 0.68]` hysteresis band.
      - Strictly NO `D-cut` per-slot `R_i: 6 -> 1` downgrade (proved `-52%..-58%` backfire
        on live `q4` `exec.mm:8489,9100`); HardMath slots stay at `R_i = r_cap` and are
        excluded from the healthy `p10_b` buffer throttle signal.
      - Instant 0 ms token-0 release and instant flush on `finished`/`error`/`tool_calls`/`abort`.
      - Coordinated with `engine_core.py:788` `coalesce_egress_outputs` (bypass when Mode P active).
    """

    def __init__(
        self,
        *,
        b_max: int = TOKENFLOW_B_MAX,
        ema_step: float = TOKENFLOW_EMA_STEP,
        hyst_lo: float = TOKENFLOW_HYST_LO,
        hyst_hi: float = TOKENFLOW_HYST_HI,
        itl_slo_ms: float = 100.0,
        window_size: int = 8,
        r_default: int = 6,
    ) -> None:
        self.b_max = max(1, int(b_max))
        self.ema_step = max(0.01, min(0.50, float(ema_step)))
        self.hyst_lo = max(0.05, min(0.90, float(hyst_lo)))
        self.hyst_hi = max(self.hyst_lo + 0.01, min(0.95, float(hyst_hi)))
        self.itl_slo_ms = max(10.0, float(itl_slo_ms))
        self.window_size = max(4, min(32, int(window_size)))
        self.r_default = max(1, int(r_default))
        self._slots: Dict[int, TokenFlowSlotState] = {}

    def _get_slot(self, slot_id: int) -> TokenFlowSlotState:
        sid = int(slot_id)
        st = self._slots.get(sid)
        if st is None:
            st = TokenFlowSlotState(slot_id=sid)
            self._slots[sid] = st
        return st

    def release_slot(self, slot_id: int) -> None:
        self._slots.pop(int(slot_id), None)

    def observe_verify_outcome(
        self,
        slot_id: int,
        tau: int,
        r_used: int,
        *,
        cycle_ms: float = 0.0,
    ) -> float:
        """Update unbiased TruncGeom `alpha_hat` EMA with `hits=tau-1, trials=min(tau, r_used-1)`."""
        st = self._get_slot(slot_id)
        k_used = max(0, int(r_used) - 1)
        if k_used > 0:
            tau_c = max(1, min(int(tau), int(r_used)))
            hits = float(tau_c - 1)
            trials = float(min(tau_c, k_used))
            step = self.ema_step
            st.s_ema = (1.0 - step) * st.s_ema + step * hits
            st.n_ema = (1.0 - step) * st.n_ema + step * trials
        alpha = st.alpha_hat

        # Hysteresis band [0.50, 0.68]: cuts flap rate vs narrow [0.55, 0.63]
        if not st.in_drip_mode and alpha >= self.hyst_hi:
            st.in_drip_mode = True
        elif st.in_drip_mode and alpha < self.hyst_lo:
            st.in_drip_mode = False

        # HardMath classification uses same hysteresis band (NO per-slot R_i downgrade!)
        if not st.is_hard_math and alpha < self.hyst_lo:
            st.is_hard_math = True
        elif st.is_hard_math and alpha >= self.hyst_hi:
            st.is_hard_math = False

        if cycle_ms > 0.0 and math.isfinite(cycle_ms):
            st.recent_itls_ms.append(float(cycle_ms))
            if len(st.recent_itls_ms) > self.window_size:
                del st.recent_itls_ms[: -self.window_size]
        return alpha

    def healthy_p10_buffer(self, active_slots: Sequence[int]) -> float:
        """Compute p10 buffer depth strictly over healthy (non-HardMath) slots."""
        vals = sorted(
            self._get_slot(s).buffered_tokens
            for s in active_slots
            if not self._get_slot(s).is_hard_math
        )
        if not vals:
            return 0.0
        idx = max(0, int(math.floor(0.10 * (len(vals) - 1))))
        return float(vals[idx])

    def should_drop_batch_to_r1(
        self, active_slots: Sequence[int], cycle_ms: float
    ) -> bool:
        """Batch-wide R_max -> 1 ONLY on HardMath majority OR cycle/E[tau] > 0.85 * ITL_SLO."""
        b = len(active_slots)
        if b == 0:
            return False
        n_hard = sum(1 for s in active_slots if self._get_slot(s).is_hard_math)
        if n_hard >= (b // 2 + 1):
            return True
        if cycle_ms > 0.0:
            mean_alpha = sum(self._get_slot(s).alpha_hat for s in active_slots) / float(b)
            # Expected accepted tokens per cycle under geometric survival alpha_hat
            r_k = max(1, self.r_default - 1)
            e_tau = (
                (1.0 - (mean_alpha ** (r_k + 1))) / max(1e-6, 1.0 - mean_alpha)
                if mean_alpha < 0.9999
                else float(r_k + 1)
            )
            if (float(cycle_ms) / max(1.0, e_tau)) > 0.85 * self.itl_slo_ms:
                return True
        return False

    def recommended_k_dec(
        self,
        active_slots: Sequence[int],
        *,
        cycle_ms: float,
        pf_quantum_ms: float,
    ) -> int:
        """Sole `k_dec` burst owner: compute decode burst count balancing ITL99 & underflow."""
        if not active_slots:
            return 1
        p10_buf = self.healthy_p10_buffer(active_slots)
        mean_alpha = sum(self._get_slot(s).alpha_hat for s in active_slots) / float(len(active_slots))
        # Target holding healthy buffer safely inside [2, b_max]
        target_buf = max(2.0, min(float(self.b_max), self.b_max * (0.50 + 0.50 * mean_alpha)))
        if p10_buf >= target_buf:
            return 1
        deficit = target_buf - p10_buf
        # Scale burst smoothly with cycle slack against pf_quantum_ms
        eff_cyc = max(1.0, float(cycle_ms))
        slack_steps = max(1, int(math.ceil(max(0.0, float(pf_quantum_ms)) / eff_cyc)))
        return max(1, min(self.b_max, max(1, int(math.ceil(deficit * 0.5))), slack_steps + 1))

    def plan_slot_emit(
        self,
        slot_id: int,
        new_tokens: int,
        *,
        now_ms: float,
        finished: bool = False,
        error: bool = False,
        has_tool_calls: bool = False,
        aborted: bool = False,
        mode_p_active: bool = True,
        r_cap: Optional[int] = None,
    ) -> TokenFlowEmitPlan:
        """Compute exact per-slot TokenFlow release plan (0 ms token-0, instant terminal flush)."""
        st = self._get_slot(slot_id)
        st.buffered_tokens += max(0, int(new_tokens))
        eff_r = max(1, int(r_cap) if r_cap is not None else self.r_default)

        # Instant flush on terminal/tool/error/abort or non-Mode-P requests
        if not mode_p_active or finished or error or has_tool_calls or aborted:
            emit_n = st.buffered_tokens
            st.buffered_tokens = 0
            st.first_text_sent = st.first_text_sent or (emit_n > 0)
            st.last_emit_ms = float(now_ms)
            return TokenFlowEmitPlan(
                slot_id=st.slot_id,
                emit_now=emit_n,
                drip_interval_ms=0.0,
                buffer_depth=0,
                alpha_hat=st.alpha_hat,
                in_drip_mode=st.in_drip_mode,
                is_hard_math=st.is_hard_math,
                recommended_r_i=eff_r,  # NO D-cut downgrade!
                bypass_coalesce=bool(mode_p_active),
            )

        # 0 ms token-0 release
        if not st.first_text_sent and st.buffered_tokens > 0:
            st.first_text_sent = True
            st.buffered_tokens -= 1
            st.last_emit_ms = float(now_ms)
            return TokenFlowEmitPlan(
                slot_id=st.slot_id,
                emit_now=1,
                drip_interval_ms=self.itl_slo_ms * 0.5,
                buffer_depth=st.buffered_tokens,
                alpha_hat=st.alpha_hat,
                in_drip_mode=st.in_drip_mode,
                is_hard_math=st.is_hard_math,
                recommended_r_i=eff_r,
                bypass_coalesce=True,
            )

        # Overflow cap at b_max: release excess immediately so latency never accumulates
        emit_now = 0
        if st.buffered_tokens > self.b_max:
            emit_now = st.buffered_tokens - self.b_max
            st.buffered_tokens = self.b_max

        # Smooth proportional drip rate scaled to keep buffer draining cleanly within ITL_SLO
        alpha = st.alpha_hat
        fill_frac = float(st.buffered_tokens) / float(self.b_max)
        # Drip faster when buffer is high; gently slower when buffer is low (bounded inside [0.25, 0.90] * SLO)
        dt_ms = self.itl_slo_ms * max(0.25, min(0.90, 0.90 - 0.65 * fill_frac * max(0.5, alpha)))
        elapsed = float(now_ms) - st.last_emit_ms
        if st.buffered_tokens > 0 and (elapsed >= dt_ms or not st.in_drip_mode):
            emit_now += 1
            st.buffered_tokens -= 1
            st.last_emit_ms = float(now_ms)

        return TokenFlowEmitPlan(
            slot_id=st.slot_id,
            emit_now=emit_now,
            drip_interval_ms=dt_ms,
            buffer_depth=st.buffered_tokens,
            alpha_hat=alpha,
            in_drip_mode=st.in_drip_mode,
            is_hard_math=st.is_hard_math,
            recommended_r_i=eff_r,  # Strictly NO per-slot D-cut R_i: 6 -> 1!
            bypass_coalesce=True,
        )


# ============================================================================
# 6. UP4-P8: Hierarchical Work-Conserving Continuous SFQ/DRR
# ============================================================================


@dataclass
class HierSFQJob:
    request_id: str
    uncached_remaining_tokens: int
    arrival_ts: float
    virtual_time: float = 0.0
    last_slice_end_ts: float = 0.0
    wait_ms: float = 0.0
    completed: bool = False

    def __post_init__(self) -> None:
        if self.last_slice_end_ts <= 0.0:
            self.last_slice_end_ts = float(self.arrival_ts)


@dataclass(frozen=True)
class HierSFQDecision:
    request_id: str
    tier: str  # "bypass_cached" | "Q_s" | "Q_ml"
    quantum_ms: float
    weight: float
    tier1_qs_share: float
    tier1_qml_share: float
    starvation_floor_hit: bool
    apc_gpu_slots: int
    apc_gpu_budget: int


class HierarchicalSFQDRRScheduler:
    """UP4-P8 Hierarchical Work-Conserving Continuous Preemptive SFQ/DRR."""

    def __init__(
        self,
        *,
        qs_limit_tokens: int = QS_SHORT_TOKEN_LIMIT,
        min_slice_ms: float = HIER_SFQ_MIN_SLICE_MS,
        max_l_wall_starve_s: float = HIER_SFQ_MAX_L_WALL_STARVE_S,
        apc_gpu_slots: int = HIER_SFQ_APC_GPU_SLOTS,
        apc_gpu_budget: int = HIER_SFQ_APC_GPU_BUDGET,
    ) -> None:
        self.qs_limit_tokens = max(1, int(qs_limit_tokens))
        self.min_slice_ms = max(50.0, float(min_slice_ms))
        self.max_l_wall_starve_s = max(0.5, float(max_l_wall_starve_s))
        self.apc_gpu_slots = max(1, int(apc_gpu_slots))
        self.apc_gpu_budget = max(self.apc_gpu_slots, int(apc_gpu_budget))
        self._jobs: Dict[str, HierSFQJob] = {}
        self._qs_deficit_ms: float = 0.0
        self._qml_deficit_ms: float = 0.0
        self._last_qs_share: float = 0.75
        self._last_qml_share: float = 0.25

    @staticmethod
    def continuous_weight(uncached_rem_tokens: int, wait_ms: float = 0.0) -> float:
        rem_ratio = max(1.0, float(max(0, int(uncached_rem_tokens))) / float(QS_SHORT_TOKEN_LIMIT))
        age_term = min(4.0, max(0.0, float(wait_ms)) / 30000.0)
        log_w = -0.85 * math.log(rem_ratio) + age_term
        return max(0.5, min(2.0, math.exp(log_w)))

    def upsert_job(
        self,
        request_id: str,
        uncached_remaining_tokens: int,
        *,
        now_s: Optional[float] = None,
    ) -> HierSFQJob:
        rid = str(request_id)
        ts = time.monotonic() if now_s is None else float(now_s)
        rem = max(0, int(uncached_remaining_tokens))
        job = self._jobs.get(rid)
        if job is None:
            qml_active = [
                j.virtual_time
                for j in self._jobs.values()
                if not j.completed and j.uncached_remaining_tokens > self.qs_limit_tokens
            ]
            v0 = min(qml_active) if qml_active else 0.0
            job = HierSFQJob(
                request_id=rid,
                uncached_remaining_tokens=rem,
                arrival_ts=ts,
                virtual_time=float(v0),
                last_slice_end_ts=ts,
            )
            self._jobs[rid] = job
        else:
            job.uncached_remaining_tokens = rem
            job.completed = rem <= 0
        return job

    def remove_job(self, request_id: str) -> None:
        self._jobs.pop(str(request_id), None)

    def _rebase_tier1_deficits(self, new_qs_share: float, new_qml_share: float) -> None:
        if (
            abs(new_qs_share - self._last_qs_share) > 1e-9
            or abs(new_qml_share - self._last_qml_share) > 1e-9
        ):
            if self._last_qs_share > 1e-9 and new_qs_share > 0.0:
                self._qs_deficit_ms *= new_qs_share / self._last_qs_share
            elif new_qs_share == 0.0:
                self._qs_deficit_ms = 0.0
            if self._last_qml_share > 1e-9 and new_qml_share > 0.0:
                self._qml_deficit_ms *= new_qml_share / self._last_qml_share
            elif new_qml_share == 0.0:
                self._qml_deficit_ms = 0.0
            self._last_qs_share = new_qs_share
            self._last_qml_share = new_qml_share

    def _tier1_shares(self, n_qs: int, n_qml: int) -> Tuple[float, float]:
        if n_qs == 0 and n_qml == 0:
            return (0.0, 0.0)
        if n_qml == 0:
            return (1.0, 0.0)
        if n_qs == 0:
            return (0.0, 1.0)
        if n_qml == 1:
            return (0.75, 0.25)
        return (0.50, 0.50)

    def _maybe_rebase_virtual_time(self, qml_jobs: Sequence[HierSFQJob]) -> None:
        if not qml_jobs:
            return
        min_v = min(j.virtual_time for j in qml_jobs)
        if min_v > 1e12:
            for j in qml_jobs:
                j.virtual_time -= min_v

    def select_next(self, *, now_s: Optional[float] = None) -> Optional[HierSFQDecision]:
        ts = time.monotonic() if now_s is None else float(now_s)
        active = [j for j in self._jobs.values() if not j.completed]
        if not active:
            return None

        cached_bypass = [j for j in active if j.uncached_remaining_tokens == 0]
        if cached_bypass:
            cached_bypass.sort(key=lambda j: (j.arrival_ts, j.request_id))
            pick = cached_bypass[0]
            return HierSFQDecision(
                request_id=pick.request_id,
                tier="bypass_cached",
                quantum_ms=self.min_slice_ms,
                weight=2.0,
                tier1_qs_share=1.0,
                tier1_qml_share=0.0,
                starvation_floor_hit=False,
                apc_gpu_slots=self.apc_gpu_slots,
                apc_gpu_budget=self.apc_gpu_budget,
            )

        qs_jobs = [j for j in active if j.uncached_remaining_tokens <= self.qs_limit_tokens]
        qml_jobs = [j for j in active if j.uncached_remaining_tokens > self.qs_limit_tokens]
        self._maybe_rebase_virtual_time(qml_jobs)

        qs_share, qml_share = self._tier1_shares(len(qs_jobs), len(qml_jobs))
        self._rebase_tier1_deficits(qs_share, qml_share)

        for j in active:
            j.wait_ms = max(0.0, (ts - j.last_slice_end_ts) * 1000.0)

        starved_l = [
            j for j in qml_jobs if (ts - j.last_slice_end_ts) >= self.max_l_wall_starve_s
        ]
        if starved_l:
            starved_l.sort(key=lambda j: (-(ts - j.last_slice_end_ts), j.arrival_ts, j.request_id))
            pick = starved_l[0]
            w = self.continuous_weight(pick.uncached_remaining_tokens, pick.wait_ms)
            return HierSFQDecision(
                request_id=pick.request_id,
                tier="Q_ml",
                quantum_ms=self.min_slice_ms,
                weight=w,
                tier1_qs_share=qs_share,
                tier1_qml_share=qml_share,
                starvation_floor_hit=True,
                apc_gpu_slots=self.apc_gpu_slots,
                apc_gpu_budget=self.apc_gpu_budget,
            )

        if qs_jobs and qml_jobs:
            self._qs_deficit_ms += self.min_slice_ms * qs_share
            self._qml_deficit_ms += self.min_slice_ms * qml_share
            pick_qs = self._qs_deficit_ms >= self._qml_deficit_ms
        elif qs_jobs:
            pick_qs = True
        else:
            pick_qs = False

        if pick_qs:
            qs_jobs.sort(key=lambda j: (j.uncached_remaining_tokens, j.arrival_ts, j.request_id))
            pick = qs_jobs[0]
            w = self.continuous_weight(pick.uncached_remaining_tokens, pick.wait_ms)
            return HierSFQDecision(
                request_id=pick.request_id,
                tier="Q_s",
                quantum_ms=self.min_slice_ms,
                weight=w,
                tier1_qs_share=qs_share,
                tier1_qml_share=qml_share,
                starvation_floor_hit=False,
                apc_gpu_slots=self.apc_gpu_slots,
                apc_gpu_budget=self.apc_gpu_budget,
            )

        qml_jobs.sort(key=lambda j: (j.virtual_time, j.arrival_ts, j.request_id))
        pick = qml_jobs[0]
        w = self.continuous_weight(pick.uncached_remaining_tokens, pick.wait_ms)
        return HierSFQDecision(
            request_id=pick.request_id,
            tier="Q_ml",
            quantum_ms=self.min_slice_ms,
            weight=w,
            tier1_qs_share=qs_share,
            tier1_qml_share=qml_share,
            starvation_floor_hit=False,
            apc_gpu_slots=self.apc_gpu_slots,
            apc_gpu_budget=self.apc_gpu_budget,
        )

    def charge_slice(
        self,
        request_id: str,
        wall_run_ms: float,
        *,
        tokens_processed: int = 0,
        now_s: Optional[float] = None,
    ) -> None:
        job = self._jobs.get(str(request_id))
        if job is None:
            return
        ts = time.monotonic() if now_s is None else float(now_s)
        dt_ms = max(0.0, float(wall_run_ms))
        if job.uncached_remaining_tokens <= self.qs_limit_tokens:
            self._qs_deficit_ms = max(-4.0 * self.min_slice_ms, self._qs_deficit_ms - dt_ms)
        else:
            w = self.continuous_weight(job.uncached_remaining_tokens, job.wait_ms)
            job.virtual_time = float(job.virtual_time) + dt_ms / w
            self._qml_deficit_ms = max(-4.0 * self.min_slice_ms, self._qml_deficit_ms - dt_ms)
        job.last_slice_end_ts = ts
        job.wait_ms = 0.0
        if tokens_processed > 0:
            job.uncached_remaining_tokens = max(0, job.uncached_remaining_tokens - int(tokens_processed))
            if job.uncached_remaining_tokens == 0:
                job.completed = True



def build_v41_stoch_cache_sig(
    slots_seq: Sequence[int],
    temp_val: float,
    top_p_val: float,
    top_k_val: int,
    min_p_val: float,
    min_keep_val: int,
    row_sigs_val: Sequence[Any],
    k_val: int,
    stoch_val: bool,
) -> tuple[tuple[int, ...], float, float, int, float, int, tuple[Any, ...], int, bool]:
    """Canonical 9-tuple `_v41_stoch_cache_sig` shared across Path 1 & Path 2 (UP7-P9)."""
    return (
        tuple(int(s) for s in slots_seq),
        float(temp_val),
        float(top_p_val),
        int(top_k_val),
        float(min_p_val),
        int(min_keep_val),
        tuple(row_sigs_val),
        int(k_val),
        bool(stoch_val),
    )
