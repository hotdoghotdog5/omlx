# SPDX-License-Identifier: MIT
"""OPT-210 Two-Mode Engine Telemetry for DeepSeek-V4.1 + DSpine on oMLX.

Two explicit operating modes:
  1. Production Mode (default OFF via OMLX_OPT210_ENABLED=0, cached bool; OMLX_OPT210_PROFILE=0):
     - ZERO added mx.eval / mx.synchronize barriers.
     - Records engine step_ms(B, R) split into standard_ms vs verify_ms at existing
       commit boundaries.
     - Tracks per-position acceptance counts p_0..p_14 (drafted/accepted).
     - Tracks per-token segment split (thinking / content / tool_call) via a
       lightweight token-id state machine for DeepSeek-V4.1 special tokens.
     - Computes exact distinct routed experts E_unique(B, R) lazily from existing
       decode_moe out_idx arrays: double-buffered across GenerationBatch._step's
       1-step async pipeline so arrays are only read AFTER the existing mx.eval
       has already materialized them on unified memory.

  2. Profiling Mode (OMLX_OPT210_PROFILE=1, default OFF during throughput runs):
     - Enables explicit mx.eval phase barriers inside DSpineDrafter
       (ring_update_ms, draft_backbone_ms, draft_head_ms, refine_select_ms),
       mtp_partial_rollback (rollback_ms), and logs barrier overhead delta.
     - Enables isolated synced Engram lookup timers in DeepSeek-V4.1 decode
       (engram_hash_ms, per-layer engram_layer_ms, engram_total_ms, and optional
       OMLX_OPT210_ENGRAM_NO_PREFETCH=1 to isolate unhidden SSD lookup latency).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

logger = logging.getLogger("omlx.telemetry.opt210")

# DeepSeek-V4.1 tokenizer special token IDs (verified against tokenizer.json)
TOK_THINK_OPEN = 128821       # <think>
TOK_THINK_CLOSE = 128822      # </think>
TOK_TOOL_CALLS_BEGIN = 128806 # <｜tool▁calls▁begin｜>
TOK_TOOL_CALLS_END = 128807   # <｜tool▁calls▁end｜>
TOK_TOOL_CALL_BEGIN = 128808  # <｜tool▁call▁begin｜>
TOK_TOOL_CALL_END = 128809    # <｜tool▁call▁end｜>
TOK_DSML_BAR = 128825         # ｜DSML｜
TOK_DSML_OPEN = 128840        # <dsml:
TOK_DSML_CLOSE = 128841       # </dsml:

_TOOL_OPEN_IDS = frozenset({TOK_TOOL_CALLS_BEGIN, TOK_TOOL_CALL_BEGIN, TOK_DSML_BAR, TOK_DSML_OPEN})
_TOOL_CLOSE_IDS = frozenset({TOK_TOOL_CALLS_END, TOK_TOOL_CALL_END, TOK_DSML_CLOSE})

MAX_POSITIONS = 15  # p_0 .. p_14


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        return default


_OPT210_ENABLED: bool = _env_flag("OMLX_OPT210_ENABLED", False)
_OPT210_PROFILE: bool = _env_flag("OMLX_OPT210_PROFILE", False)
_OPT210_ENGRAM_NO_PREFETCH: bool = _env_flag("OMLX_OPT210_ENGRAM_NO_PREFETCH", False)


def refresh_flags() -> None:
    """Refresh cached module-level OPT-210 feature flags from environment."""
    global _OPT210_ENABLED, _OPT210_PROFILE, _OPT210_ENGRAM_NO_PREFETCH
    _OPT210_ENABLED = _env_flag("OMLX_OPT210_ENABLED", False)
    _OPT210_PROFILE = _env_flag("OMLX_OPT210_PROFILE", False)
    _OPT210_ENGRAM_NO_PREFETCH = _env_flag("OMLX_OPT210_ENGRAM_NO_PREFETCH", False)


def is_enabled() -> bool:
    return _OPT210_ENABLED


def is_profile_mode() -> bool:
    return _OPT210_PROFILE


def engram_no_prefetch() -> bool:
    return _OPT210_PROFILE and _OPT210_ENGRAM_NO_PREFETCH


@dataclass
class _ForwardCapture:
    kind: str  # "standard" | "verify"
    batch_size: int
    width: int
    idxs: list[Any] = field(default_factory=list)


@dataclass
class _ShapeBucket:
    kind: str
    batch_size: int
    width: int
    steps: int = 0
    step_ms_samples: list[float] = field(default_factory=list)
    step_period_ms_samples: list[float] = field(default_factory=list)
    e_unique_layer_means: list[float] = field(default_factory=list)
    e_unique_min: float = float("inf")
    e_unique_max: float = 0.0
    e_unique_samples: int = 0
    # Per-position acceptance p_0..p_14
    pos_drafted: list[int] = field(default_factory=lambda: [0] * MAX_POSITIONS)
    pos_accepted: list[int] = field(default_factory=lambda: [0] * MAX_POSITIONS)
    # Segment token counts
    seg_thinking: int = 0
    seg_content: int = 0
    seg_tool_call: int = 0

    def to_payload(self) -> dict[str, Any]:
        def _ms_summary(samples: list[float]) -> dict[str, float] | None:
            if not samples:
                return None
            arr = sorted(samples)
            n = len(arr)
            return {
                "mean": round(sum(arr) / n, 3),
                "p50": round(arr[n // 2], 3),
                "p95": round(arr[min(n - 1, int(round(0.95 * (n - 1))))], 3),
                "min": round(arr[0], 3),
                "max": round(arr[-1], 3),
            }

        ms_stats = _ms_summary(self.step_ms_samples)
        period_stats = _ms_summary(self.step_period_ms_samples)

        eu = self.e_unique_layer_means
        if eu:
            eu_stats = {
                "mean": round(sum(eu) / len(eu), 3),
                "min": round(self.e_unique_min, 3),
                "max": round(self.e_unique_max, 3),
                "samples": self.e_unique_samples,
            }
        else:
            eu_stats = None

        p_rates = {}
        for j in range(MAX_POSITIONS):
            d = self.pos_drafted[j]
            if d > 0:
                p_rates[f"p_{j}"] = {
                    "accepted": self.pos_accepted[j],
                    "drafted": d,
                    "rate": round(self.pos_accepted[j] / d, 4),
                }

        key_ms = "standard_ms" if self.kind == "standard" else "verify_ms"
        return {
            "mode": "profile" if is_profile_mode() else "production",
            "kind": self.kind,
            "B": self.batch_size,
            "R": self.width,
            "steps": self.steps,
            key_ms: ms_stats,
            "step_period_ms": period_stats,
            "E_unique": eu_stats,
            "acceptance": p_rates if p_rates else None,
            "segments": {
                "thinking": self.seg_thinking,
                "content": self.seg_content,
                "tool_call": self.seg_tool_call,
            },
        }


def _tile_audit_enabled() -> bool:
    return _env_flag("OMLX_V41_TILE_AUDIT", False)


def _log_tile_audit_from_idxs(kind: str, batch_size: int, width: int, idxs: Sequence[Any]) -> None:
    if not _tile_audit_enabled() or not idxs:
        return
    # Accumulate per-layer stats across the 40 routed MoE layers (already evaluated!)
    n_layers = 0
    sum_eu = 0
    sum_bm16 = 0
    sum_bm24 = 0
    sum_bm32 = 0
    sum_gt16 = 0
    sum_gt32 = 0
    sum_n1 = 0
    sum_n2_4 = 0
    sum_n5_16 = 0
    max_cnt = 0
    m_slots = 0
    for arr in idxs:
        try:
            flat = np.asarray(arr, dtype=np.int32).ravel()
            if flat.size == 0:
                continue
            m_slots = int(flat.size)
            c = np.bincount(flat)
            nz = c[c > 0]
            if nz.size == 0:
                continue
            n_layers += 1
            sum_eu += int(nz.size)
            sum_bm16 += int(np.sum((nz + 15) // 16))
            sum_bm24 += int(np.sum((nz + 23) // 24))
            sum_bm32 += int(np.sum((nz + 31) // 32))
            sum_gt16 += int(np.sum(nz > 16))
            sum_gt32 += int(np.sum(nz > 32))
            sum_n1 += int(np.sum(nz == 1))
            sum_n2_4 += int(np.sum((nz >= 2) & (nz <= 4)))
            sum_n5_16 += int(np.sum((nz >= 5) & (nz <= 16)))
            mc = int(nz.max())
            if mc > max_cnt:
                max_cnt = mc
        except Exception:
            continue
    if n_layers == 0:
        return
    inv = 1.0 / n_layers
    eu = sum_eu * inv
    t16 = sum_bm16 * inv
    t24 = sum_bm24 * inv
    t32 = sum_bm32 * inv
    dup16 = t16 - eu
    dup32 = t32 - eu
    logger.info(
        "V41_TILE_AUDIT kind=%s B=%d R=%d L=%d M=%d eu=%.2f "
        "t16=%.2f dup16=%.2f t24=%.2f t32=%.2f dup32=%.2f "
        "gt16=%.2f gt32=%.2f n1=%.1f n2_4=%.1f n5_16=%.1f max_c=%d",
        kind,
        batch_size,
        width,
        n_layers,
        m_slots,
        eu,
        t16,
        dup16,
        t24,
        t32,
        dup32,
        sum_gt16 * inv,
        sum_gt32 * inv,
        sum_n1 * inv,
        sum_n2_4 * inv,
        sum_n5_16 * inv,
        max_cnt,
    )


def _compute_e_unique_from_idxs(idxs: Sequence[Any]) -> tuple[float, float, float] | None:
    """Read ALREADY-EVALUATED int32 expert index arrays without introducing GPU barriers.

    Returns (mean_unique_per_layer, min_layer_unique, max_layer_unique).
    """
    if not idxs:
        return None
    # If any entry is an MLX array (including a lazy view), evaluate all in at most one
    # batched call rather than 40 sequential np.asarray() syncs. For already-materialized
    # flat arrays (the common case after the OPT-210 idx.reshape fix), memoryview avoids
    # extra copies and reads unified memory directly.
    mx_items = [a for a in idxs if type(a).__module__.startswith("mlx")]
    if mx_items:
        try:
            import mlx.core as mx

            mx.eval(*mx_items)
        except Exception:
            pass
    counts: list[int] = []
    for arr in idxs:
        try:
            flat = np.asarray(arr).ravel()
            if flat.size:
                counts.append(len(set(flat.tolist())))
        except Exception:
            continue
    if not counts:
        return None
    return (sum(counts) / len(counts), float(min(counts)), float(max(counts)))


class _Opt210Collector:
    """Thread-safe OPT-210 telemetry collector."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        # 1-step pipeline queue for standard decode (only pop when len >= 2 so
        # we read exclusively arrays already materialized by GenerationBatch._step).
        self._standard_inflight: deque[_ForwardCapture] = deque(maxlen=4)
        self._last_verify_capture: _ForwardCapture | None = None
        # Per-UID segment state ("thinking" | "content" | "tool_call")
        self._uid_segment: dict[Any, str] = {}
        # Active window buckets keyed by (kind, B, R)
        self._buckets: dict[tuple[str, int, int], _ShapeBucket] = {}
        self._last_shape: tuple[str, int, int] | None = None
        self._last_commit_ts: float | None = None
        # Profiling-mode accumulators
        self._profile_drafter_samples: list[dict[str, float]] = []
        self._profile_engram_samples: list[dict[str, Any]] = []
        self._profile_rollback_samples: list[float] = []
        self._unprofiled_drafter_ref_ms: dict[tuple[int, int], float] = {}

    def reset(self) -> None:
        refresh_flags()
        with self._lock:
            self._standard_inflight.clear()
            self._last_verify_capture = None
            self._uid_segment.clear()
            self._buckets.clear()
            self._last_shape = None
            self._last_commit_ts = None
            self._profile_drafter_samples.clear()
            self._profile_engram_samples.clear()
            self._profile_rollback_samples.clear()
            self._unprofiled_drafter_ref_ms.clear()
        self._local.capture = None

    # --- Forward-pass MoE index capture (zero GPU barriers) ----------------

    def begin_forward(self, kind: str, batch_size: int, width: int) -> None:
        if not is_enabled():
            self._local.capture = None
            return
        self._local.capture = _ForwardCapture(kind=kind, batch_size=int(batch_size), width=int(width))

    def record_moe_indices(self, idx: Any) -> None:
        cap: _ForwardCapture | None = getattr(self._local, "capture", None)
        if cap is not None and len(cap.idxs) < 128:
            cap.idxs.append(idx)

    def finish_forward(self) -> None:
        cap: _ForwardCapture | None = getattr(self._local, "capture", None)
        self._local.capture = None
        if cap is None or not cap.idxs:
            return
        with self._lock:
            if cap.kind == "standard":
                self._standard_inflight.append(cap)
            else:
                self._last_verify_capture = cap

    def discard_inflight(self) -> None:
        """Drop in-flight standard captures without evaluating them (e.g., on batch filter)."""
        with self._lock:
            self._standard_inflight.clear()
            self._last_commit_ts = None

    # --- Segment state machine ---------------------------------------------

    def _classify_token_locked(self, uid: Any, token_id: int) -> str:
        seg = self._uid_segment.get(uid, "thinking")
        if token_id == TOK_THINK_OPEN:
            seg = "thinking"
        elif token_id == TOK_THINK_CLOSE:
            seg = "content"
        elif token_id in _TOOL_OPEN_IDS:
            seg = "tool_call"
        elif token_id in _TOOL_CLOSE_IDS:
            seg = "content"
        self._uid_segment[uid] = seg
        # Bound map size to prevent leaks across long-lived servers
        if len(self._uid_segment) > 2048:
            oldest = next(iter(self._uid_segment))
            self._uid_segment.pop(oldest, None)
        return seg

    def release_uids(self, uids: Iterable[Any]) -> None:
        with self._lock:
            for u in uids:
                self._uid_segment.pop(u, None)

    # --- Production Mode commits (called at existing commit boundaries) ----

    def _get_bucket_locked(self, kind: str, batch_size: int, width: int) -> _ShapeBucket:
        key = (kind, int(batch_size), int(width))
        b = self._buckets.get(key)
        if b is None:
            b = _ShapeBucket(kind=kind, batch_size=int(batch_size), width=int(width))
            self._buckets[key] = b
        return b

    def _maybe_flush_bucket_locked(self, key: tuple[str, int, int], force: bool = False) -> dict[str, Any] | None:
        b = self._buckets.get(key)
        if b is None or b.steps == 0:
            return None
        log_every = _env_int("OMLX_OPT210_LOG_EVERY", 64)
        if not force and b.steps < log_every:
            return None
        payload = b.to_payload()
        del self._buckets[key]
        return payload

    def on_standard_step_commit(
        self,
        *,
        batch_size: int,
        step_ms: float,
        uids: Sequence[Any] = (),
        tokens: Sequence[int] = (),
    ) -> dict[str, Any] | None:
        """Called right after GenerationBatch._step() returns (mx.eval already done for step t-1)."""
        if not is_enabled() or batch_size <= 0:
            return None

        # Pop ONLY when >=2 captures are queued so the popped capture is from
        # step t-1 (already materialized by _step's mx.eval(inputs, _current_logprobs)).
        ready_cap: _ForwardCapture | None = None
        flushed: list[dict[str, Any]] = []
        with self._lock:
            if len(self._standard_inflight) >= 2:
                ready_cap = self._standard_inflight.popleft()

            cur_key = ("standard", int(batch_size), 1)
            now_ts = time.perf_counter()
            period_ms: float | None = None
            if self._last_shape is not None and self._last_shape != cur_key:
                prev_payload = self._maybe_flush_bucket_locked(self._last_shape, force=True)
                if prev_payload is not None:
                    flushed.append(prev_payload)
                self._last_commit_ts = None
            elif self._last_commit_ts is not None:
                dt_ms = (now_ts - self._last_commit_ts) * 1000.0
                if 0.0 < dt_ms < 2000.0:
                    period_ms = dt_ms
            self._last_shape = cur_key
            self._last_commit_ts = now_ts

            bucket = self._get_bucket_locked("standard", batch_size, 1)
            bucket.steps += 1
            if step_ms >= 0.0:
                bucket.step_ms_samples.append(float(step_ms))
            if period_ms is not None:
                bucket.step_period_ms_samples.append(float(period_ms))

            for uid, tok in zip(uids, tokens):
                seg = self._classify_token_locked(uid, int(tok))
                if seg == "thinking":
                    bucket.seg_thinking += 1
                elif seg == "tool_call":
                    bucket.seg_tool_call += 1
                else:
                    bucket.seg_content += 1

        # Read already-materialized out_idx outside lock
        if ready_cap is not None:
            eu = _compute_e_unique_from_idxs(ready_cap.idxs)
            _log_tile_audit_from_idxs(ready_cap.kind, ready_cap.batch_size, ready_cap.width, ready_cap.idxs)
            if eu is not None:
                mean_u, min_u, max_u = eu
                with self._lock:
                    eb = self._get_bucket_locked(ready_cap.kind, ready_cap.batch_size, ready_cap.width)
                    eb.e_unique_layer_means.append(mean_u)
                    eb.e_unique_min = min(eb.e_unique_min, min_u)
                    eb.e_unique_max = max(eb.e_unique_max, max_u)
                    eb.e_unique_samples += 1

        with self._lock:
            maybe = self._maybe_flush_bucket_locked(("standard", int(batch_size), 1), force=False)
            if maybe is not None:
                flushed.append(maybe)

        for p in flushed:
            logger.info("OPT210_TELEMETRY %s", json.dumps(p, separators=(",", ":")))
        return flushed[-1] if flushed else None

    def on_verify_commit(
        self,
        *,
        batch_size: int,
        width: int,
        verify_ms: float,
        drafted_counts: Sequence[int] = (),
        accepted_counts: Sequence[int] = (),
        uids: Sequence[Any] = (),
        emitted_token_lists: Sequence[Sequence[int]] = (),
    ) -> dict[str, Any] | None:
        """Called right after a verify cycle has committed & synchronized its accepted tokens."""
        if not is_enabled() or batch_size <= 0:
            return None

        ready_cap: _ForwardCapture | None = None
        flushed: list[dict[str, Any]] = []
        with self._lock:
            ready_cap = self._last_verify_capture
            self._last_verify_capture = None

            cur_key = ("verify", int(batch_size), int(width))
            now_ts = time.perf_counter()
            period_ms: float | None = None
            if self._last_shape is not None and self._last_shape != cur_key:
                prev_payload = self._maybe_flush_bucket_locked(self._last_shape, force=True)
                if prev_payload is not None:
                    flushed.append(prev_payload)
                self._last_commit_ts = None
            elif self._last_commit_ts is not None:
                dt_ms = (now_ts - self._last_commit_ts) * 1000.0
                if 0.0 < dt_ms < 2000.0:
                    period_ms = dt_ms
            self._last_shape = cur_key
            self._last_commit_ts = now_ts

            bucket = self._get_bucket_locked("verify", batch_size, width)
            bucket.steps += 1
            if verify_ms >= 0.0:
                bucket.step_ms_samples.append(float(verify_ms))
            if period_ms is not None:
                bucket.step_period_ms_samples.append(float(period_ms))

            for k_row, m_row in zip(drafted_counts, accepted_counts):
                k_clamped = min(int(k_row), MAX_POSITIONS)
                m_clamped = min(int(m_row), k_clamped)
                for j in range(k_clamped):
                    bucket.pos_drafted[j] += 1
                    if j < m_clamped:
                        bucket.pos_accepted[j] += 1
                    else:
                        break

            for uid, toks in zip(uids, emitted_token_lists):
                for tok in toks:
                    seg = self._classify_token_locked(uid, int(tok))
                    if seg == "thinking":
                        bucket.seg_thinking += 1
                    elif seg == "tool_call":
                        bucket.seg_tool_call += 1
                    else:
                        bucket.seg_content += 1

        if ready_cap is not None:
            eu = _compute_e_unique_from_idxs(ready_cap.idxs)
            _log_tile_audit_from_idxs("verify", batch_size, width, ready_cap.idxs)
            if eu is not None:
                mean_u, min_u, max_u = eu
                with self._lock:
                    eb = self._get_bucket_locked("verify", batch_size, width)
                    eb.e_unique_layer_means.append(mean_u)
                    eb.e_unique_min = min(eb.e_unique_min, min_u)
                    eb.e_unique_max = max(eb.e_unique_max, max_u)
                    eb.e_unique_samples += 1

        with self._lock:
            maybe = self._maybe_flush_bucket_locked(("verify", int(batch_size), int(width)), force=False)
            if maybe is not None:
                flushed.append(maybe)

        for p in flushed:
            logger.info("OPT210_TELEMETRY %s", json.dumps(p, separators=(",", ":")))
        return flushed[-1] if flushed else None

    def flush_all(self) -> list[dict[str, Any]]:
        """Flush all pending Production Mode buckets to logger."""
        out: list[dict[str, Any]] = []
        with self._lock:
            for key in list(self._buckets.keys()):
                p = self._maybe_flush_bucket_locked(key, force=True)
                if p is not None:
                    out.append(p)
        for p in out:
            logger.info("OPT210_TELEMETRY %s", json.dumps(p, separators=(",", ":")))
        return out

    # --- Profiling Mode (OMLX_OPT210_PROFILE=1) ----------------------------

    def record_unprofiled_drafter_ref(self, batch_size: int, max_k: int, wall_ms: float) -> None:
        with self._lock:
            key = (int(batch_size), int(max_k))
            prev = self._unprofiled_drafter_ref_ms.get(key)
            self._unprofiled_drafter_ref_ms[key] = (
                float(wall_ms) if prev is None else (0.9 * prev + 0.1 * float(wall_ms))
            )

    def record_drafter_profile(
        self,
        *,
        batch_size: int,
        max_k: int,
        ring_update_ms: float,
        draft_backbone_ms: float,
        draft_head_ms: float,
        refine_select_ms: float,
        total_profiled_ms: float,
        path: str = "draft",
    ) -> dict[str, Any] | None:
        if not is_profile_mode():
            return None
        phase_sum = ring_update_ms + draft_backbone_ms + draft_head_ms + refine_select_ms
        with self._lock:
            ref = self._unprofiled_drafter_ref_ms.get((int(batch_size), int(max_k)))
            rollback_ms = (
                sum(self._profile_rollback_samples) / len(self._profile_rollback_samples)
                if self._profile_rollback_samples
                else 0.0
            )
            entry = {
                "path": path,
                "B": int(batch_size),
                "K": int(max_k),
                "ring_update_ms": round(ring_update_ms, 3),
                "draft_backbone_ms": round(draft_backbone_ms, 3),
                "draft_head_ms": round(draft_head_ms, 3),
                "refine_select_ms": round(refine_select_ms, 3),
                "rollback_ms": round(rollback_ms, 3),
                "total_profiled_ms": round(total_profiled_ms, 3),
                "barrier_overhead_ms": round(total_profiled_ms - phase_sum, 3),
                "delta_vs_unprofiled_ms": round(total_profiled_ms - ref, 3) if ref is not None else None,
            }
            self._profile_drafter_samples.append(entry)
            log_every = _env_int("OMLX_OPT210_PROFILE_LOG_EVERY", 16)
            if len(self._profile_drafter_samples) < log_every:
                return None
            samples = self._profile_drafter_samples
            self._profile_drafter_samples = []
            self._profile_rollback_samples.clear()

        keys = (
            "ring_update_ms",
            "draft_backbone_ms",
            "draft_head_ms",
            "refine_select_ms",
            "rollback_ms",
            "total_profiled_ms",
            "barrier_overhead_ms",
        )
        summary = {
            "component": "dspine_drafter",
            "B": samples[-1]["B"],
            "K": samples[-1]["K"],
            "n": len(samples),
            "means": {k: round(sum(s[k] for s in samples) / len(samples), 3) for k in keys},
            "last": samples[-1],
        }
        logger.info("OPT210_PROFILE %s", json.dumps(summary, separators=(",", ":")))
        return summary

    def record_rollback_profile(self, rollback_ms: float) -> None:
        if not is_profile_mode():
            return
        with self._lock:
            self._profile_rollback_samples.append(float(rollback_ms))

    def record_engram_profile(
        self,
        *,
        kind: str,
        batch_size: int,
        width: int,
        hash_ms: float,
        layer_ms: dict[int, float],
        forward_total_ms: float,
        prefetch_enabled: bool,
    ) -> dict[str, Any] | None:
        if not is_profile_mode():
            return None
        engram_total = float(hash_ms) + sum(layer_ms.values())
        pct = (engram_total / forward_total_ms * 100.0) if forward_total_ms > 0 else 0.0
        sample = {
            "kind": kind,
            "B": int(batch_size),
            "R": int(width),
            "prefetch_enabled": bool(prefetch_enabled),
            "engram_hash_ms": round(float(hash_ms), 4),
            "engram_layers_ms": {str(k): round(float(v), 4) for k, v in layer_ms.items()},
            "engram_total_ms": round(engram_total, 4),
            "forward_total_ms": round(float(forward_total_ms), 4),
            "engram_pct": round(pct, 3),
        }
        with self._lock:
            self._profile_engram_samples.append(sample)
            log_every = _env_int("OMLX_OPT210_PROFILE_LOG_EVERY", 16)
            if len(self._profile_engram_samples) < log_every:
                return None
            samples = self._profile_engram_samples
            self._profile_engram_samples = []

        mean_total = sum(s["engram_total_ms"] for s in samples) / len(samples)
        mean_fwd = sum(s["forward_total_ms"] for s in samples) / len(samples)
        mean_hash = sum(s["engram_hash_ms"] for s in samples) / len(samples)
        mean_pct = (mean_total / mean_fwd * 100.0) if mean_fwd > 0 else 0.0
        layer_keys = sorted({k for s in samples for k in s["engram_layers_ms"]})
        mean_layers = {
            lk: round(sum(s["engram_layers_ms"].get(lk, 0.0) for s in samples) / len(samples), 4)
            for lk in layer_keys
        }
        summary = {
            "component": "engram_decode",
            "kind": samples[-1]["kind"],
            "B": samples[-1]["B"],
            "R": samples[-1]["R"],
            "prefetch_enabled": samples[-1]["prefetch_enabled"],
            "n": len(samples),
            "engram_hash_ms_mean": round(mean_hash, 4),
            "engram_layers_ms_mean": mean_layers,
            "engram_total_ms_mean": round(mean_total, 4),
            "engram_total_ms_p50": round(sorted(s["engram_total_ms"] for s in samples)[len(samples) // 2], 4),
            "engram_total_ms_max": round(max(s["engram_total_ms"] for s in samples), 4),
            "forward_total_ms_mean": round(mean_fwd, 4),
            "engram_pct_mean": round(mean_pct, 3),
        }
        logger.info("OPT210_PROFILE %s", json.dumps(summary, separators=(",", ":")))
        return summary


_COLLECTOR = _Opt210Collector()


def get_collector() -> _Opt210Collector:
    return _COLLECTOR


# Module-level convenience wrappers
def begin_forward(kind: str, batch_size: int, width: int) -> None:
    _COLLECTOR.begin_forward(kind, batch_size, width)


def record_moe_indices(idx: Any) -> None:
    _COLLECTOR.record_moe_indices(idx)


def finish_forward() -> None:
    _COLLECTOR.finish_forward()


def discard_inflight() -> None:
    _COLLECTOR.discard_inflight()


def release_uids(uids: Iterable[Any]) -> None:
    _COLLECTOR.release_uids(uids)


def on_standard_step_commit(
    *,
    batch_size: int,
    step_ms: float,
    uids: Sequence[Any] = (),
    tokens: Sequence[int] = (),
) -> dict[str, Any] | None:
    return _COLLECTOR.on_standard_step_commit(
        batch_size=batch_size, step_ms=step_ms, uids=uids, tokens=tokens
    )


def on_verify_commit(
    *,
    batch_size: int,
    width: int,
    verify_ms: float,
    drafted_counts: Sequence[int] = (),
    accepted_counts: Sequence[int] = (),
    uids: Sequence[Any] = (),
    emitted_token_lists: Sequence[Sequence[int]] = (),
) -> dict[str, Any] | None:
    return _COLLECTOR.on_verify_commit(
        batch_size=batch_size,
        width=width,
        verify_ms=verify_ms,
        drafted_counts=drafted_counts,
        accepted_counts=accepted_counts,
        uids=uids,
        emitted_token_lists=emitted_token_lists,
    )


def flush_all() -> list[dict[str, Any]]:
    return _COLLECTOR.flush_all()


def record_unprofiled_drafter_ref(batch_size: int, max_k: int, wall_ms: float) -> None:
    _COLLECTOR.record_unprofiled_drafter_ref(batch_size, max_k, wall_ms)


def record_drafter_profile(**kwargs: Any) -> dict[str, Any] | None:
    return _COLLECTOR.record_drafter_profile(**kwargs)


def record_rollback_profile(rollback_ms: float) -> None:
    _COLLECTOR.record_rollback_profile(rollback_ms)


def record_engram_profile(**kwargs: Any) -> dict[str, Any] | None:
    return _COLLECTOR.record_engram_profile(**kwargs)
