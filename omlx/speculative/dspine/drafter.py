# SPDX-License-Identifier: Apache-2.0
"""Row-wise DSpine drafting against per-request sliding-window context rings.

The drafter replaces the embedded MTP head (or a DFlash block drafter) as the
draft source inside ``omlx.patches.mlx_lm_mtp``: the shared verify forward,
acceptance, cache rollback and emission stay the same, and this module only
turns captured target hidden states into the next draft block for every row.

Differences from ``omlx.speculative.dflash.DFlashDrafter`` that matter here:

* The block is drafted with the DSpine code bridge threaded between every
  draft layer (see ``bridge.py``): position 0 carries the anchor's codebook
  vector and each later position reads its predecessor's gate. A whole-model
  parity test against the Tencent reference pins this.
* Proposals come from ``selection.RefinementTail``, not from the block's own
  logits: it redoes the last write for the ``head_topk`` candidates per
  position and walks the resulting K-state table left to right.
* Concurrent requests batch through stacked per-layer context rings
  (``_Cohort``), ``model.block_forward_batched`` and batched ``RefinementTail``,
  reading the drafter and target ``lm_head`` weights once per decode step
  across all ``B`` active rows. Each row's active prefix length
  (``BatchPolicy`` concurrency cap or depth controller) bounds the drafted
  causal prefix ``k + 1 <= block_size`` with bit-exact prefix invariance.

A sampled row hands Lightning MTP a ``SparseDraftQ``: the candidate ids and
their log densities, which is exactly the draft distribution ``q`` that
``_verify_on_support`` reads for Leviathan acceptance. A greedy row hands an
empty list, and the verifier then runs argmax acceptance.
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from pathlib import Path
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...patches.mlx_lm_mtp import batch_generator as bg
from . import selection
from .bridge import build_serial_tables
from .ring_cache import DSpineRingSidecarStore

logger = logging.getLogger(__name__)

# Finished requests whose context ring stays available for prefix hits / forked
# sub-agents. Copy-on-write ring sharing lets concurrent forks inherit a parent
# orchestrator's trailing 8K window without cold-starting block 0.
_KEPT_REQUESTS = 64


class DSpineDepthController:
    """Acceptance-driven depth controller calibrated for DSpine on DeepSeek-V4.1.

    Eliminates _DepthController 18-cycle warmup sweep and in-loop d=0 overhead.
    Starts at init_depth (default 3), adapts cur = clamp(accepted + 1, min_d, max_d),
    and exits cleanly to zero-tax standard decode only if sustained EMA tok/cycle
    stays below park_min_al.
    """

    def __init__(
        self,
        max_depth: int,
        *,
        init_depth: int | None = None,
        min_depth: int | None = None,
        allow_park: bool | None = None,
        park_min_al: float | None = None,
        park_min_cycles: int | None = None,
        park_confirm_streak: int | None = None,
    ):
        self.max_depth = max(1, int(max_depth))
        if init_depth is None:
            init_depth = int(os.environ.get("OMLX_DSPINE_INIT_DEPTH", "3") or 3)
        if min_depth is None:
            min_depth = int(os.environ.get("OMLX_DSPINE_MIN_DEPTH", "2") or 2)
        if allow_park is None:
            allow_park = os.environ.get("OMLX_DSPINE_ALLOW_PARK", "1").strip().lower() not in (
                "0", "false", "no", "off"
            )
        if park_min_al is None:
            park_min_al = float(os.environ.get("OMLX_DSPINE_PARK_MIN_AL", "1.75") or 1.75)
        if park_min_cycles is None:
            park_min_cycles = int(os.environ.get("OMLX_DSPINE_PARK_MIN_CYCLES", "10") or 10)
        if park_confirm_streak is None:
            park_confirm_streak = int(os.environ.get("OMLX_DSPINE_PARK_CONFIRM_STREAK", "6") or 6)
        self.min_depth = max(1, min(self.max_depth, int(min_depth)))
        self.cur = max(self.min_depth, min(self.max_depth, int(init_depth)))
        self.allow_park = bool(allow_park)
        self.park_min_al = float(park_min_al)
        self.park_min_cycles = max(1, int(park_min_cycles))
        self.park_confirm_streak = max(1, int(park_confirm_streak))
        # Stay in warmup until park_min_cycles so batch_generator._should_clear_park_state
        # does not falsely clear exponential backoff on cycle 1 of a failed re-entry probe.
        self._warmup = True
        self.exit_streak = 0
        self.cycles = 0
        self.ema_al = float(self.cur + 1)
        self.t: dict[int, float] = {}
        self.started_ts = time.monotonic()

    def observe(
        self,
        used: int,
        accepted: int,
        cycle_ms: float,
        time_sample: bool = True,
    ) -> None:
        self.cycles += 1
        used = max(0, min(int(used), self.max_depth))
        accepted = max(0, min(int(accepted), used))
        if time_sample and cycle_ms > 0:
            prev = self.t.get(used)
            self.t[used] = float(cycle_ms) if prev is None else (0.85 * prev + 0.15 * float(cycle_ms))
        tok = float(1 + accepted)
        if self.cycles == 1:
            self.ema_al = tok
        else:
            self.ema_al = 0.85 * self.ema_al + 0.15 * tok
        step = (used + 2) if (used > 0 and accepted == used) else (accepted + 1)
        self.cur = max(self.min_depth, min(self.max_depth, step))
        if self.allow_park and self.cycles >= self.park_min_cycles:
            if self.ema_al < self.park_min_al:
                self.exit_streak += 1
            else:
                self.exit_streak = 0
        if self._warmup and self.cycles >= self.park_min_cycles:
            self._warmup = False

    def should_exit(self) -> bool:
        return self.allow_park and self.exit_streak >= self.park_confirm_streak

    def describe(self) -> str:
        return (
            f"dspine_ctrl cur={self.cur} ema_al={self.ema_al:.2f} "
            f"cycles={self.cycles} exit_streak={self.exit_streak}"
        )
# Released rows waiting for the scheduler to name their tokens.
_RELEASED_ROWS = 32


def _concat_captured(captured, concat_size: int) -> mx.array:
    """Join one position's target features into ``(1, n, concat_size)``.

    ``captured`` is either the K per-layer arrays ``[(1, n, H), ...]`` an
    mlx-lm style target returns, or the single pre-concatenated
    ``(1, n, K*H)`` array DeepSeek-V4.1's forward returns. Both are accepted
    because both runtimes feed this drafter.
    """
    if isinstance(captured, (list, tuple)):
        chunks = list(captured)
        if not chunks:
            raise ValueError("empty target capture")
        if len(chunks) == 1:
            out = chunks[0]
        else:
            out = mx.concatenate(chunks, axis=-1)
    else:
        out = captured
    width = int(out.shape[-1])
    if width != concat_size:
        raise ValueError(
            f"target capture width {width} != {concat_size} "
            f"(target_layer_ids x hidden_size); check that the target captured "
            "the layers the draft checkpoint names"
        )
    return out


def _captures_for_row(captured, index: int):
    """One row's per-layer chunks from a batched capture."""
    if isinstance(captured, (list, tuple)):
        return [mx.contiguous(layer[index : index + 1]) for layer in captured]
    return [mx.contiguous(captured[index : index + 1])]


def _q_arrays(accept_lps) -> list:
    """The lazy arrays a proposal's draft distribution is built from."""
    if isinstance(accept_lps, bg.SparseDraftQ):
        return accept_lps.arrays()
    return [a for a in accept_lps if isinstance(a, mx.array)]


@dataclass
class _RowContext:
    """Per-request drafter state: the bounded K/V ring plus unfed captures.

    ``fed`` counts every context token the ring has seen; a new block query
    sits at absolute position ``fed``. ``pending`` holds target features of
    committed positions that no block has consumed yet.
    """

    pending: list[mx.array] = field(default_factory=list)
    pending_len: int = 0
    fed: int = 0
    # Per draft layer: (keys, values, pos), all [1, n_kv, capacity, D] / [1, cap].
    rings: list | None = None
    # Absolute position after the newest queued context row, or None while the
    # request's first position is unknown.
    end: int | None = None
    # A ring restored for a prefix-cache hit; it already covers ``fed``.
    restored: list | None = None


@dataclass
class _KeptContext:
    """The ring of a finished request, for its prefix-cache hits."""

    tokens: list[int]
    rings: list
    fed: int


@dataclass
class _Cohort:
    """Stacked per-layer rings for the active rows of a generation batch."""

    uids: tuple
    keys: list[mx.array]
    values: list[mx.array]
    pos: mx.array


@dataclass
class _Predraft:
    """A block drafted before the host read how many verify rows committed."""

    uid: Any
    keys: list[mx.array]
    values: list[mx.array]
    pos: mx.array
    base: int
    fed_before: int
    unfed: int
    proposals: tuple
    anchor: Any
    want_count: int


class DSpineDrafter:
    """Row-wise DSpine drafting against per-request context rings."""

    def __init__(
        self,
        model: nn.Module,
        *,
        block_size: int,
        source_path: str,
        window_size: int | None = None,
        adaptive: bool = False,
    ):
        self.model = model
        self.source_path = source_path
        self._window_size = window_size
        self.target_layer_ids: list[int] = [int(i) for i in model.target_layer_ids]
        self.block_size = int(block_size)
        # Lightning MTP reads this as the maximum draft depth.
        self.depth = self.block_size - 1
        # A DSpine block is verified whole: the refinement chain was trained
        # for the full block and the tail's last-write inversion assumes it.
        self.adaptive = bool(adaptive)
        # Row order of the generation batch whose ordinary decode step is
        # running, so a plain forward can be attributed to rows.
        self.scope_uids: tuple | None = None
        self._rows: dict[Any, _RowContext] = {}
        self._cohort: _Cohort | None = None
        self._predraft: _Predraft | None = None
        # Prefill captures wait under the request id until the scheduler
        # learns the row uid at insert time.
        self._request_seeds: dict[str, list[tuple[mx.array, int | None]]] = {}
        self._request_starts: dict[str, int] = {}
        self._request_tokens: dict[str, list[int]] = {}
        self._request_restored: dict[str, tuple[list, int]] = {}
        self._request_uids: dict[str, Any] = {}
        self._uid_requests: dict[Any, str] = {}
        self._uid_tokens: dict[Any, list[int]] = {}
        self._released: OrderedDict[Any, tuple[list, int]] = OrderedDict()
        self._kept: OrderedDict[str, _KeptContext] = OrderedDict()
        self._uid_prompt_len: dict[Any, int] = {}
        self._ring_store: DSpineRingSidecarStore | None = None
        self._persisted_uids: set[Any] = set()
        self._tail: selection.RefinementTail | None = None
        self._warned_context_free = False

    def attach_ring_store(self, root_dir: str | Path) -> None:
        if self._ring_store is None:
            self._ring_store = DSpineRingSidecarStore(root_dir)

    def make_mtp_depth_controller(self, depth: int):
        if os.environ.get("OMLX_DSPINE_DEPTH_CTRL", "1").strip().lower() in (
            "0", "false", "no", "off"
        ):
            return None
        return DSpineDepthController(depth)

    # --- capability markers ------------------------------------------------

    @property
    def kind(self) -> str:
        return "dspine"

    @property
    def causal(self) -> bool:
        """DSpine blocks are always causal (see module docstring)."""
        return True

    @property
    def context_copy(self) -> bool:
        return os.environ.get("OMLX_DSPINE_COPY_DRAFT", "0").strip().lower() not in (
            "", "0", "false", "no", "off"
        )

    @property
    def window(self) -> int:
        """Context tokens the drafter attends to; older captures are dropped."""
        base = (
            int(self._window_size)
            if self._window_size
            else int(getattr(self.model.config, "draft_window", 8192))
        )
        rw_raw = os.environ.get("OMLX_DSPINE_RING_WINDOW", "0").strip()
        if rw_raw.isdigit() and int(rw_raw) > 0:
            return min(base, int(rw_raw))
        return base

    @property
    def ring_slots(self) -> int:
        # A query at position p sees keys p-window+1 .. p.
        return max(1, self.window - 1)

    @property
    def capacity(self) -> int:
        # A block of spare slots lets a predraft write every verify row
        # without overwriting a position that is still attended.
        return self.ring_slots + self.block_size

    @property
    def concat_size(self) -> int:
        return len(self.target_layer_ids) * int(self.model.hidden_size)

    @property
    def tail(self) -> selection.RefinementTail:
        """The refinement tail, built on first use from the bound target head."""
        if self._tail is None:
            bridge = self.model.selected_prefix_bridge
            if bridge.packed_weight is None:
                raise RuntimeError("DSpine code bridge was not prepared at load")
            tg, tsv = build_serial_tables(
                head_rows=self.model.head.rows_range,
                vocab_size=self.model.head.vocab_size,
                norm_w=self.model.norm.weight,
                write_w=bridge.feature_write_weights[-1],
                pv_w=bridge.packed_weight[bridge.rank :],
                codebook=bridge.codebook,
            )
            self._tail = selection.RefinementTail(
                self.model, self.model.head, tg, tsv
            )
        return self._tail

    # --- request bookkeeping ----------------------------------------------

    def _row(self, uid: Any) -> _RowContext:
        row = self._rows.get(uid)
        if row is None:
            row = _RowContext()
            self._rows[uid] = row
        return row

    def _queue(self, row: _RowContext, context: mx.array) -> None:
        row.pending.append(context)
        row.pending_len += int(context.shape[1])
        if row.end is not None:
            row.end += int(context.shape[1])

    def _trim_pending(self, row: _RowContext) -> None:
        """Drop queued rows no block query can attend to any more."""
        drop = row.pending_len - self.ring_slots
        if drop <= 0:
            return
        row.fed += drop
        row.pending_len -= drop
        while drop > 0:
            head = row.pending[0]
            if int(head.shape[1]) <= drop:
                drop -= int(head.shape[1])
                row.pending.pop(0)
            else:
                row.pending[0] = head[:, drop:]
                drop = 0

    def seed(self, uid: Any, captured: Sequence[mx.array] | mx.array) -> None:
        """Queue captures as context for ``uid``.

        ``captured`` is one position's per-layer arrays or a pre-concatenated
        array; see ``_concat_captured``.
        """
        if captured is None:
            return
        row = self._row(uid)
        self._queue(row, _concat_captured(captured, self.concat_size))
        self._trim_pending(row)

    def observe(self, uids: Iterable[Any], captured) -> None:
        """Queue one committed position per row from a batched ``(B, 1, ...)`` capture."""
        if captured is None:
            return
        for index, uid in enumerate(uids):
            self.seed(uid, _captures_for_row(captured, index))

    def seed_request(
        self,
        request_id: str,
        captured: Sequence[mx.array] | mx.array,
        position: int | None = None,
    ) -> None:
        """Queue prefill captures for a request that has no row uid yet.

        ``position`` is the prompt position of the first captured row.
        """
        if captured is None:
            return
        pos = None if position is None else int(position)
        self._request_seeds.setdefault(request_id, []).append(
            (_concat_captured(captured, self.concat_size), pos)
        )
        if pos is not None:
            self._request_starts.setdefault(request_id, pos)

    def register_request_tokens(
        self, request_id: str, prompt_tokens: Sequence[int]
    ) -> None:
        """Record a request's prompt tokens so forked sub-agents can inherit its live 8K ring."""
        if not prompt_tokens:
            return
        tokens = list(prompt_tokens)
        self._request_tokens[request_id] = tokens
        uid = self._request_uids.get(request_id)
        if uid is not None:
            self._uid_tokens[uid] = tokens

    def _match_ring_for_prefix(
        self,
        src_tokens: Sequence[int],
        src_rings: list,
        src_fed: int,
        prefix: list[int],
        cached: int,
    ) -> tuple[list, int] | None:
        """Return ``(rings, restored_tokens)`` if ``src_rings`` covers ``cached``."""
        if src_fed < cached or len(src_tokens) < cached:
            return None
        delta = src_fed - cached
        if delta >= self.capacity:
            return None
        if list(src_tokens[:cached]) != prefix:
            return None
        if delta == 0:
            # Copy-on-write: block_forward_batched detaches via stop_gradient
            # before scattering new slots, so read-only sharing is safe.
            return src_rings, cached
        # Rewind the ring by invalidating slots written at positions >= cached.
        pos = src_rings[0][2]
        rewound_pos = mx.where(pos < cached, pos, mx.array(-1, mx.int32))
        rewound = [(k, v, rewound_pos) for k, v, _ in src_rings]
        restored_tokens = min(cached, self.capacity - delta)
        return (rewound, restored_tokens) if restored_tokens > 0 else None

    def prepare_request(
        self, request_id: str, prompt_tokens: Sequence[int], cached: int
    ) -> int:
        """Restore a prefix-cache hit's 8K ring from a finished or live parent request.

        Cached tokens skip prefill, so the drafter never sees their target
        features. Searches both finished requests (``_kept``) and live active
        parents (``_rows``) for a ring whose token prefix matches ``cached``
        and whose stored window still covers positions ``< cached`` (exact
        match or in-window rewind). Restored rings are shared copy-on-write
        until the forked child writes new tokens.
        """
        self.register_request_tokens(request_id, prompt_tokens)
        cached = int(cached)
        if cached <= 0:
            return 0
        prefix = list(prompt_tokens[:cached])
        best_rings = None
        best_score = 0
        best_kept_key = None

        # 1. Finished requests (most recent first).
        for key in reversed(self._kept):
            kept = self._kept[key]
            matched = self._match_ring_for_prefix(
                kept.tokens, kept.rings, kept.fed, prefix, cached
            )
            if matched is None:
                continue
            rings, score = matched
            if score > best_score:
                best_rings, best_score, best_kept_key = rings, score, key
                if kept.fed == cached:
                    break

        # 2. Live parent requests (forked sub-agents while orchestrator is active).
        if best_score < cached:
            self_uid = self._request_uids.get(request_id)
            for uid, row in self._rows.items():
                if uid == self_uid or row.rings is None:
                    continue
                src_tokens = self._uid_tokens.get(uid)
                if not src_tokens:
                    continue
                matched = self._match_ring_for_prefix(
                    src_tokens, row.rings, int(row.fed), prefix, cached
                )
                if matched is None:
                    continue
                rings, score = matched
                if score > best_score:
                    best_rings, best_score, best_kept_key = rings, score, None
                    if int(row.fed) == cached:
                        break

        # 3. Persistent SSD ring sidecar (OPT-206) across restarts / evictions.
        if best_rings is None and self._ring_store is not None:
            disk_hit = self._ring_store.get(
                self.source_path,
                prompt_tokens,
                cached,
                n_layers=len(self.model.layers),
                capacity=self.capacity,
            )
            if disk_hit is not None:
                best_rings, best_score = disk_hit

        if best_rings is None:
            return 0
        if best_kept_key is not None:
            self._kept.move_to_end(best_kept_key)
        self._request_started(request_id, cached)
        self._request_restored[request_id] = (best_rings, cached)
        return best_score

    def has_prefix_context(self, prompt_tokens: Sequence[int], cached: int) -> bool:
        """Return True if RAM rings or SSD sidecar can restore cached tokens."""
        cached = int(cached)
        if cached <= 0:
            return True
        prefix = list(prompt_tokens[:cached])
        for key in reversed(self._kept):
            kept = self._kept[key]
            if (
                kept.fed >= cached
                and (kept.fed - cached) < self.capacity
                and len(kept.tokens) >= cached
                and list(kept.tokens[:cached]) == prefix
            ):
                return True
        for uid, row in self._rows.items():
            if row.rings is None:
                continue
            src_tokens = self._uid_tokens.get(uid)
            if (
                src_tokens
                and int(row.fed) >= cached
                and (int(row.fed) - cached) < self.capacity
                and len(src_tokens) >= cached
                and list(src_tokens[:cached]) == prefix
            ):
                return True
        if self._ring_store is not None:
            return self._ring_store.has_prefix(
                self.source_path, prompt_tokens, cached, self.capacity
            )
        return False

    def _request_started(self, request_id: str, position: int) -> None:
        self._request_starts[request_id] = int(position)

    def bind_uid(self, request_id: str, uid: Any) -> None:
        self._request_uids[request_id] = uid
        self._uid_requests[uid] = request_id
        tokens = self._request_tokens.pop(request_id, None)
        if tokens is not None:
            self._uid_tokens[uid] = tokens
            self._uid_prompt_len[uid] = len(tokens)
        restored = self._request_restored.pop(request_id, None)
        start = self._request_starts.pop(request_id, None)
        seeds = self._request_seeds.pop(request_id, None)
        if restored is None and not seeds and start is None:
            return
        row = self._row(uid)
        if restored is not None:
            row.rings, fed = restored
            row.fed = int(fed)
            row.end = int(fed)
        else:
            row.end = start
            row.fed = 0 if start is None else int(start)
        for seed, seed_pos in seeds or ():
            # Under CED prefill with a partial prefix-cache hit, the captured
            # decoder tail may start past the restored ring boundary. Advance
            # row.fed/row.end to seed_pos so the tail lands at its true RoPE
            # positions instead of being shifted back onto the restored edge.
            if seed_pos is not None and row.end is not None and seed_pos > row.end:
                # Non-contiguous gap: discard stale pending rows before the gap
                # so later RoPE positions are never shifted backward.
                if row.pending:
                    row.pending = []
                    row.pending_len = 0
                row.fed = int(seed_pos)
                row.end = int(seed_pos)
            self._queue(row, seed)
        self._trim_pending(row)

    def release_request(
        self, request_id: str, tokens: Sequence[int] | None = None
    ) -> None:
        """Forget a request; with its ``tokens``, keep its ring for hits."""
        self._request_seeds.pop(request_id, None)
        self._request_starts.pop(request_id, None)
        self._request_tokens.pop(request_id, None)
        self._request_restored.pop(request_id, None)
        uid = self._request_uids.pop(request_id, None)
        if uid is None:
            return
        self._uid_requests.pop(uid, None)
        self._uid_tokens.pop(uid, None)
        prompt_len = self._uid_prompt_len.pop(uid, None)
        self._persisted_uids.discard(uid)
        kept = self._released.pop(uid, None)
        row = self._rows.get(uid)
        if tokens is None:
            return
        if row is not None and row.rings is not None:
            kept = (row.rings, int(row.fed))
        if kept is None:
            return
        rings, fed = kept
        if fed <= 0 or fed > len(tokens):
            return
        self._kept[request_id] = _KeptContext(
            tokens=list(tokens[:fed]), rings=rings, fed=fed
        )
        while len(self._kept) > _KEPT_REQUESTS:
            self._kept.popitem(last=False)
        if self._ring_store is not None:
            self._ring_store.put(
                self.source_path,
                tokens,
                rings,
                fed,
                capacity=self.capacity,
                prompt_len=prompt_len,
            )

    @contextmanager
    def decode_scope(self, uids: Iterable[Any]):
        previous = self.scope_uids
        self.scope_uids = tuple(uids)
        try:
            yield
        finally:
            self.scope_uids = previous

    def _detach_cohort(self) -> None:
        cohort = self._cohort
        if cohort is None:
            return
        n_layers = len(cohort.keys)
        for index, uid in enumerate(cohort.uids):
            row = self._rows.get(uid)
            if row is not None:
                row.rings = [
                    (
                        cohort.keys[layer][index : index + 1],
                        cohort.values[layer][index : index + 1],
                        cohort.pos[index : index + 1],
                    )
                    for layer in range(n_layers)
                ]
        self._cohort = None

    def _sync_row_rings(self, cohort: _Cohort) -> None:
        n_layers = len(cohort.keys)
        for index, uid in enumerate(cohort.uids):
            row = self._rows.get(uid)
            if row is not None:
                row.rings = [
                    (
                        cohort.keys[layer][index : index + 1],
                        cohort.values[layer][index : index + 1],
                        cohort.pos[index : index + 1],
                    )
                    for layer in range(n_layers)
                ]

    def _assemble_cohort(self, uids: Sequence[Any], dtype) -> _Cohort:
        uids_t = tuple(uids)
        cohort = self._cohort
        if cohort is not None and cohort.uids == uids_t:
            return cohort
        self._detach_cohort()
        n_layers = len(self.model.layers)
        shape = (
            int(self.model.config.num_key_value_heads),
            self.capacity,
            int(self.model.config.head_dim),
        )
        keys: list[mx.array] = []
        values: list[mx.array] = []
        for layer_index in range(n_layers):
            keys.append(
                mx.stack(
                    [
                        (
                            self._rows[uid].rings[layer_index][0][0]
                            if self._rows[uid].rings is not None
                            else mx.zeros(shape, dtype=dtype)
                        )
                        for uid in uids_t
                    ],
                    axis=0,
                )
            )
            values.append(
                mx.stack(
                    [
                        (
                            self._rows[uid].rings[layer_index][1][0]
                            if self._rows[uid].rings is not None
                            else mx.zeros(shape, dtype=dtype)
                        )
                        for uid in uids_t
                    ],
                    axis=0,
                )
            )
        empty = mx.full((self.capacity,), -1, dtype=mx.int32)
        pos = mx.stack(
            [
                (
                    self._rows[uid].rings[0][2][0]
                    if self._rows[uid].rings is not None
                    else empty
                )
                for uid in uids_t
            ],
            axis=0,
        )
        self._cohort = _Cohort(uids=uids_t, keys=keys, values=values, pos=pos)
        return self._cohort

    def release(self, uids: Iterable[Any]) -> None:
        self._predraft = None
        uids = list(uids)
        if any(uid in self._rows for uid in uids):
            self._detach_cohort()
        for uid in uids:
            row = self._rows.pop(uid, None)
            if row is None:
                continue
            # Keep a contiguous copy of the ring only while its request can
            # still claim it, so finished rows never pin a multi-row cohort.
            if row.rings is not None and uid in self._uid_requests:
                detached = [
                    (mx.contiguous(k), mx.contiguous(v), mx.contiguous(p))
                    for k, v, p in row.rings
                ]
                mx.async_eval(*(arr for triple in detached for arr in triple))
                self._released[uid] = (detached, int(row.fed))
                while len(self._released) > _RELEASED_ROWS:
                    self._released.popitem(last=False)

    def reset_rows(self) -> None:
        """Forget every row after the batch generator was replaced."""
        self._predraft = None
        self._cohort = None
        self._rows.clear()
        self._request_uids.clear()
        self._uid_requests.clear()
        self._uid_tokens.clear()
        self._released.clear()

    def clear(self) -> None:
        self.reset_rows()
        self._request_seeds.clear()
        self._request_starts.clear()
        self._request_tokens.clear()
        self._request_restored.clear()
        self._kept.clear()

    def context_length(self, uid: Any) -> int:
        row = self._rows.get(uid)
        return 0 if row is None else row.fed

    # --- proposals ---------------------------------------------------------

    def _proposal_count(self, state) -> int:
        """Drafts to generate for ``state``.

        When Lightning MTP is running a chain cycle (``state.chain`` is True),
        honors the active depth (including ``BatchPolicy``'s concurrency-capped
        ``policy.cur`` or a depth controller's ``cur``) so DSpine only runs the
        needed causal prefix ``k + 1``. Uninitialized test states
        (``chain=False``) draft the full configured block ``self.depth``.
        """
        if not getattr(state, "chain", False):
            return self.depth
        count = min(self.depth, int(getattr(state, "depth", 0) or self.depth))
        controller = getattr(state, "controller", None)
        if controller is not None:
            count = max(0, min(count, int(controller.cur)))
        return count

    def _block_ids_batch(self, anchors: mx.array, draft_count: int) -> mx.array:
        batch = int(anchors.shape[0])
        masks = mx.full(
            (batch, int(draft_count)),
            int(self.model.mask_token_id),
            dtype=mx.int32,
        )
        return mx.concatenate([anchors.astype(mx.int32).reshape(batch, 1), masks], axis=1)

    def _chain_params(self, sampler) -> dict:
        """The request's filters, mapped onto the candidate chain.

        The chain scores only ``head_topk`` candidates per position, so a
        request's top-k is clamped to that width; temp, top-p and min-p pass
        through unchanged. ``inv_temp`` mirrors the reference's
        ``1 / max(temp, 1e-5)``.
        """
        k = int(self.model.head_topk)
        temp = float(getattr(sampler, "temp", 1.0) or 1.0)
        top_k = int(getattr(sampler, "top_k", 0) or 0)
        return {
            "inv_temp": 1.0 / max(temp, 1e-5),
            "top_k": k if top_k <= 0 else min(top_k, k),
            "top_p": float(getattr(sampler, "top_p", 0.0) or 0.0) or 1.0,
            "min_p": float(getattr(sampler, "min_p", 0.0) or 0.0),
        }

    def _sparse_q(self, cand: mx.array, logq: mx.array):
        return bg.SparseDraftQ(cand, logq, int(self.model.head.vocab_size))

    def _project_pending_batch(
        self, pending_list: list[list[mx.array]]
    ) -> tuple[mx.array | None, list[int]]:
        """Concatenate, zero-pad and project all rows' pending captures once."""
        joined: list[mx.array | None] = []
        lengths: list[int] = []
        dtype = self.model.fc.weight.dtype
        for pending in pending_list:
            if not pending:
                joined.append(None)
                lengths.append(0)
            elif len(pending) == 1:
                joined.append(pending[0])
                lengths.append(int(pending[0].shape[1]))
                dtype = pending[0].dtype
            else:
                cat = mx.concatenate(pending, axis=1)
                joined.append(cat)
                lengths.append(int(cat.shape[1]))
                dtype = cat.dtype
        max_n = max(lengths) if lengths else 0
        if max_n == 0:
            return None, lengths
        padded_parts = []
        for seg, n in zip(joined, lengths):
            if seg is None:
                padded_parts.append(
                    mx.zeros((1, max_n, self.concat_size), dtype=dtype)
                )
            elif n == max_n:
                padded_parts.append(seg)
            else:
                padded_parts.append(
                    mx.concatenate(
                        [
                            seg,
                            mx.zeros(
                                (1, max_n - n, self.concat_size), dtype=seg.dtype
                            ),
                        ],
                        axis=1,
                    )
                )
        padded = mx.concatenate(padded_parts, axis=0)
        return self.model.project_context(padded), lengths

    @staticmethod
    def _slice_stash_rows(stash: dict, batch: int, T: int, indices: list[int]) -> dict:
        idx = mx.array(indices, dtype=mx.int32)
        raw = stash["raw"].reshape(batch, T, -1)[idx]
        rms = stash["rms"].reshape(batch, T)[idx]
        packed = stash["packed"].reshape(batch, T, -1)[idx]
        sub_b = len(indices)
        return {
            "raw": raw.reshape(sub_b * T, -1),
            "rms": rms.reshape(sub_b * T),
            "packed": packed.reshape(sub_b * T, -1),
        }

    def _select_proposals_batch(
        self,
        rows_hidden: mx.array,
        stash: dict,
        anchors: mx.array,
        samplers: list[Any],
        *,
        cand: mx.array | None = None,
    ) -> list[tuple[mx.array, Any]]:
        """Run batched ``RefinementTail`` with a single vocabulary head read."""
        batch, n, _ = rows_hidden.shape
        T = n + 1
        tail = self.tail
        if all(s is None for s in samplers):
            tokens, _cand = tail.greedy_batch(rows_hidden, stash, anchors, cand=cand)
            return [(tokens[i], []) for i in range(batch)]
        if all(s is not None for s in samplers):
            tables, cands = tail.sampled_table_batch(rows_hidden, stash, anchors, cand=cand)
            out = []
            for i, sampler in enumerate(samplers):
                toks, q_rows = selection.serial_sample_chain(
                    tables[i],
                    cands[i],
                    uniforms=mx.random.uniform(shape=(n,)),
                    **self._chain_params(sampler),
                )
                out.append(
                    (toks, self._sparse_q(cands[i], selection.log_candidate_probs(q_rows)))
                )
            return out
        # Mixed greedy + sampled batch: still share one vocabulary head matmul.
        cand_all = cand if cand is not None else tail.candidates_batch(rows_hidden)
        greedy_idx = [i for i, s in enumerate(samplers) if s is None]
        sampled_idx = [i for i, s in enumerate(samplers) if s is not None]
        out: list[tuple[mx.array, Any] | None] = [None] * batch
        if greedy_idx:
            g_arr = mx.array(greedy_idx, dtype=mx.int32)
            g_toks, _ = tail.greedy_batch(
                rows_hidden[g_arr],
                self._slice_stash_rows(stash, batch, T, greedy_idx),
                anchors[g_arr],
                cand=cand_all[g_arr],
            )
            for pos, orig in enumerate(greedy_idx):
                out[orig] = (g_toks[pos], [])
        if sampled_idx:
            s_arr = mx.array(sampled_idx, dtype=mx.int32)
            s_tables, s_cands = tail.sampled_table_batch(
                rows_hidden[s_arr],
                self._slice_stash_rows(stash, batch, T, sampled_idx),
                anchors[s_arr],
                cand=cand_all[s_arr],
            )
            for pos, orig in enumerate(sampled_idx):
                toks, q_rows = selection.serial_sample_chain(
                    s_tables[pos],
                    s_cands[pos],
                    uniforms=mx.random.uniform(shape=(n,)),
                    **self._chain_params(samplers[orig]),
                )
                out[orig] = (
                    toks,
                    self._sparse_q(
                        s_cands[pos], selection.log_candidate_probs(q_rows)
                    ),
                )
        return out  # type: ignore[return-value]

    def _commit_proposals(
        self, state, tokens: mx.array, accept_lps, *, count: int | None = None
    ) -> None:
        """Hand the row its drafts and their draft distributions."""
        if count is not None and count < int(tokens.shape[0]):
            tokens = tokens[:count]
            if isinstance(accept_lps, bg.SparseDraftQ):
                accept_lps = bg.SparseDraftQ(
                    accept_lps.ids[:count],
                    accept_lps.logq[:count],
                    accept_lps.vocab,
                )
            elif accept_lps:
                accept_lps = list(accept_lps)[:count]
        state.drafts = tokens.reshape(-1).astype(mx.uint32)
        state.draft_lps = []
        state.draft_accept_lps = accept_lps

    def draft(self, jobs: Sequence[tuple]) -> None:
        """Draft the next block for every job together after its cycle committed.

        Each job is ``(gen_batch, state, captured, committed, prev_buf)`` in
        the Lightning MTP draft-job layout: ``captured`` holds the hidden rows
        of the positions just committed — K per-layer arrays or one
        pre-concatenated array — and ``committed[-1]`` is the newest committed
        token, which anchors the block.
        """
        if not jobs:
            return
        rows = []
        skip_k0 = os.environ.get("OMLX_DSPINE_K0_SKIP_APPEND", "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        want_list = [self._proposal_count(state) for _, state, *_ in jobs]
        if skip_k0 and max(want_list, default=0) <= 0:
            for _, state, captured, _, _ in jobs:
                row = self._row(state.uid)
                if captured is not None:
                    self._queue(row, _concat_captured(captured, self.concat_size))
                self._trim_pending(row)
                self._commit_proposals(state, mx.zeros((0,), dtype=mx.uint32), [])
            return

        for (gen_batch, state, captured, committed, _prev_buf), want in zip(jobs, want_list):
            row = self._row(state.uid)
            if captured is not None:
                self._queue(row, _concat_captured(captured, self.concat_size))
            self._trim_pending(row)
            pending = row.pending
            row.pending, row.pending_len = [], 0
            anchor = committed.reshape(-1)[-1:].astype(mx.int32)
            sampler = None
            if gen_batch is not None and not bg._is_greedy(gen_batch):
                sampler = bg._resolve_draft_sampler(gen_batch, state)
            rows.append((state, row, pending, anchor, sampler, want))

        from omlx import telemetry_opt210 as _opt210

        _prof = _opt210.is_profile_mode()
        started = time.perf_counter()
        uids = [state.uid for state, *_ in rows]
        bases = [row.fed for _, row, *_ in rows]
        _t_ring0 = time.perf_counter() if _prof else 0.0
        ctx_proj, lengths = self._project_pending_batch([p for _, _, p, *_ in rows])
        if _prof and ctx_proj is not None:
            mx.eval(ctx_proj)
        _ring_update_ms = (time.perf_counter() - _t_ring0) * 1000.0 if _prof else 0.0
        if (
            ctx_proj is None
            and any(row.rings is None for _, row, *_ in rows)
            and not self._warned_context_free
        ):
            self._warned_context_free = True
            logger.warning(
                "DSpine drafter has no context for a row yet; drafting a "
                "context-free block (acceptance will be low until the target "
                "feeds target_layer_ids captures)"
            )
        dtype = self.model.fc.weight.dtype
        cohort = self._assemble_cohort(uids, dtype)
        max_k = max(want for *_, want in rows)
        _draft_backbone_ms = 0.0
        _draft_head_ms = 0.0
        _refine_select_ms = 0.0

        if max_k <= 0:
            if ctx_proj is not None and any(lengths):
                _t_app0 = time.perf_counter() if _prof else 0.0
                new_keys, new_values, new_pos = self.model.append_ring_context_batched(
                    ctx_proj=ctx_proj,
                    lengths=lengths,
                    ring_keys=cohort.keys,
                    ring_values=cohort.values,
                    ring_pos=cohort.pos,
                    bases=bases,
                )
                cohort.keys, cohort.values, cohort.pos = new_keys, new_values, new_pos
                self._sync_row_rings(cohort)
                if _prof:
                    mx.eval(*new_keys, *new_values, new_pos)
                    _ring_update_ms += (time.perf_counter() - _t_app0) * 1000.0
                else:
                    mx.async_eval(*new_keys, *new_values, new_pos)
            for (_, row, *_), b, n in zip(rows, bases, lengths):
                row.fed = b + n
            for state, *_ in rows:
                self._commit_proposals(state, mx.zeros((0,), dtype=mx.uint32), [])
        else:
            anchors = mx.concatenate([a for _, _, _, a, _, _ in rows], axis=0).astype(
                mx.int32
            )
            block_ids = self._block_ids_batch(anchors, max_k)
            _t_bb0 = time.perf_counter() if _prof else 0.0
            normed, stash, new_keys, new_values, new_pos = (
                self.model.block_forward_batched(
                    block_ids,
                    ctx_proj=ctx_proj,
                    lengths=lengths,
                    ring_keys=cohort.keys,
                    ring_values=cohort.values,
                    ring_pos=cohort.pos,
                    bases=bases,
                    window=self.window,
                )
            )
            cohort.keys, cohort.values, cohort.pos = new_keys, new_values, new_pos
            self._sync_row_rings(cohort)
            if _prof:
                mx.eval(normed, stash["raw"], stash["rms"], stash["packed"], *new_keys, *new_values, new_pos)
                _draft_backbone_ms = (time.perf_counter() - _t_bb0) * 1000.0
            for (state, row, *_), b, n in zip(rows, bases, lengths):
                row.fed = b + n
                if (
                    self._ring_store is not None
                    and state.uid not in self._persisted_uids
                    and row.rings is not None
                    and n > 1
                ):
                    ptoks = self._uid_tokens.get(state.uid)
                    plen = self._uid_prompt_len.get(state.uid)
                    if ptoks is not None and row.fed <= len(ptoks):
                        self._ring_store.put(
                            self.source_path,
                            ptoks,
                            row.rings,
                            row.fed,
                            capacity=self.capacity,
                            prompt_len=plen,
                        )
                        self._persisted_uids.add(state.uid)
            samplers = [s for _, _, _, _, s, _ in rows]
            if _prof:
                _t_hd0 = time.perf_counter()
                _cand_prof = self.tail.candidates_batch(normed[:, 1:])
                mx.eval(_cand_prof)
                _draft_head_ms = (time.perf_counter() - _t_hd0) * 1000.0
                _t_ref0 = time.perf_counter()
                proposals = self._select_proposals_batch(
                    normed[:, 1:], stash, anchors, samplers, cand=_cand_prof
                )
                eval_arrays: list[mx.array] = []
                for (state, *_, want), (tokens, accept_lps) in zip(rows, proposals):
                    self._commit_proposals(state, tokens, accept_lps, count=want)
                    eval_arrays.append(state.drafts)
                    eval_arrays.extend(_q_arrays(state.draft_accept_lps))
                if eval_arrays:
                    mx.eval(*eval_arrays)
                _refine_select_ms = (time.perf_counter() - _t_ref0) * 1000.0
            else:
                proposals = self._select_proposals_batch(
                    normed[:, 1:], stash, anchors, samplers
                )
                eval_arrays = []
                for (state, *_, want), (tokens, accept_lps) in zip(rows, proposals):
                    self._commit_proposals(state, tokens, accept_lps, count=want)
                    eval_arrays.append(state.drafts)
                    eval_arrays.extend(_q_arrays(state.draft_accept_lps))
                if eval_arrays:
                    mx.async_eval(*eval_arrays)

        total_ms = (time.perf_counter() - started) * 1000.0
        if _prof:
            _opt210.record_drafter_profile(
                batch_size=len(rows),
                max_k=max_k,
                ring_update_ms=_ring_update_ms,
                draft_backbone_ms=_draft_backbone_ms,
                draft_head_ms=_draft_head_ms,
                refine_select_ms=_refine_select_ms,
                total_profiled_ms=total_ms,
                path="draft",
            )
        else:
            _opt210.record_unprofiled_drafter_ref(len(rows), max_k, total_ms)

        share = total_ms / max(1, len(rows))
        for state, *_ in rows:
            stats = getattr(state, "stats", None)
            if stats is not None:
                stats.mtp_head_ms += share

    def predraft(self, gen_batch, state, captured, count, anchor) -> bool:
        """Queue the next block before the host reads this cycle's acceptance.

        ``captured`` holds every verify row; ``count`` (a lazy ``(1,)``
        array) of them commit and ``anchor`` is the lazy last emitted token.
        The ring write is speculative: only ``count`` of the queued rows stay
        live after ``adopt_predraft``.
        """
        if captured is None:
            return False
        want = self._proposal_count(state)
        if want <= 0:
            return False
        row = self._row(state.uid)
        unfed = row.pending_len
        extra = _concat_captured(captured, self.concat_size)
        total = unfed + int(extra.shape[1])
        if total > self.ring_slots:
            return False
        sampler = None
        if gen_batch is not None and not bg._is_greedy(gen_batch):
            sampler = bg._resolve_draft_sampler(gen_batch, state)
        pending = list(row.pending) + [extra]
        committed = count.reshape(1).astype(mx.int32) + int(unfed)
        self._predraft = None

        ctx_proj, lengths = self._project_pending_batch([pending])
        dtype = self.model.fc.weight.dtype
        cohort = self._assemble_cohort([state.uid], dtype)
        anchors = anchor.reshape(1).astype(mx.int32)
        block_ids = self._block_ids_batch(anchors, want)
        normed, stash, new_keys, new_values, new_pos = self.model.block_forward_batched(
            block_ids,
            ctx_proj=ctx_proj,
            lengths=lengths,
            ring_keys=cohort.keys,
            ring_values=cohort.values,
            ring_pos=cohort.pos,
            bases=[row.fed],
            committed=committed,
            window=self.window,
        )
        proposals = self._select_proposals_batch(
            normed[:, 1:], stash, anchors, [sampler]
        )[0]
        tokens, accept_lps = proposals
        self._predraft = _Predraft(
            uid=state.uid,
            keys=new_keys,
            values=new_values,
            pos=new_pos,
            base=row.fed,
            fed_before=row.fed,
            unfed=unfed,
            proposals=proposals,
            anchor=anchor,
            want_count=want,
        )
        mx.async_eval(tokens, *_q_arrays(accept_lps))
        return True

    def extend_context(self, state, captured) -> None:
        """Queue committed rows as context without drafting a block."""
        self.seed(state.uid, captured)

    def adopt_predraft(self, state, count: int) -> None:
        """Commit the queued block: ``count`` verify rows entered the context."""
        pre = self._predraft
        self._predraft = None
        if pre is None or pre.uid != state.uid:
            raise RuntimeError("DSpine predraft does not match the drafting row")
        count = int(count)
        live = pre.base + pre.unfed + count
        new_pos = mx.where(pre.pos < live, pre.pos, mx.array(-1, mx.int32))
        row = self._row(state.uid)
        row.rings = [
            (pre.keys[l], pre.values[l], new_pos) for l in range(len(pre.keys))
        ]
        if self._cohort is not None and self._cohort.uids == (state.uid,):
            self._cohort.keys = pre.keys
            self._cohort.values = pre.values
            self._cohort.pos = new_pos
        else:
            self._detach_cohort()
        row.fed = live
        row.pending, row.pending_len = [], 0
        if row.end is not None:
            row.end = row.fed
        tokens, accept_lps = pre.proposals
        self._commit_proposals(state, tokens, accept_lps, count=pre.want_count)

    def discard_predraft(self) -> None:
        self._predraft = None


def _keep_committed(rings: list, base: int, unfed: int, count: int) -> list:
    """Invalidate the speculative ring slots a rejected verify row wrote."""
    live = base + unfed + int(count)
    out = []
    for keys, values, pos in rings:
        out.append((keys, values, mx.where(pos < live, pos, mx.array(-1, mx.int32))))
    return out
