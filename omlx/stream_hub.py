# SPDX-License-Identifier: Apache-2.0
"""UP7-P3 flat CSR ``CycleEgressBatch``, double-buffered ``WireArena``, and single-wakeup ``StreamHub``.

Implements the binding Campaign UP-7 v3 (`UP7-P3`) egress fan-out hub:
- Flat CSR ``CycleEgressBatch`` + ``CycleEgressRowSidecar`` join table carrying
  ``finish_reason``, ``logprobs``, ``request_uid``, ``benchmark_*``, and ``B > 32``
  overflow arrays — zero raw pointers into GPU ring buffers.
- Double-buffered ``WireArena`` preventing ``_SelectorSocketTransport._buffer`` from
  aliasing reusable slab memory (direct non-blocking ``sock.send()`` fast path on
  plain TCP sockets, copying ONLY unsent remainder ``bytes(mv[n:])`` on partial send;
  immutable ``bytes`` on buffered/TLS paths).
- Hard bounded egress memory: ``8 MiB`` per-sink cap, ``256 MiB`` global hub cap,
  ``30 s`` strict ``bytes_drained`` progress timeout, and ``(256 KiB, 64 KiB)``
  transport write-buffer limits.
- On cap breach, stall timeout, or ``kqueue`` ``EV_EOF && fflags != 0`` RST:
  synchronously removes the slot, pushes into ``AbortRing``, calls
  ``engine.abort_request(uid)``, invokes ``disconnect_signal.disconnect()``, and
  calls ``transport.abort()`` (never ``transport.close()``, never drops frames).
- Single-wakeup cross-thread submission via ``loop.call_soon_threadsafe()`` and a
  single shared ``1 Hz`` timer wheel across all active sinks.
"""
from __future__ import annotations

import asyncio
import errno
import logging
import socket
import threading
import time
import weakref
from array import array
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from .http_protocol import _HEX_HDR_LUT, RawChunkedWriteHandle, format_chunk_header

logger = logging.getLogger("omlx.stream_hub")

# Match v41_metal41_abi.h:135-145 without importing native/MLX modules.
K_READOUT_MAX_B = 32
K_READOUT_MAX_EMIT = 64
K_READOUT_FLAG_OVERFLOW = 1 << 0
K_READOUT_FLAG_KERNEL1B = 1 << 1
K_READOUT_FLAG_EMPTY_MASK = 1 << 2
K_INVALID_TOKEN_SENTINEL = -1

# Binding UP7-P3 buffer and stall limits (RT2-D2 w04 §2.4).
PER_SINK_HIGH_WATER_BYTES = 8 * 1024 * 1024
GLOBAL_HUB_BUFFER_CAP_BYTES = 256 * 1024 * 1024
WRITE_STALL_TIMEOUT_S = 30.0
TRANSPORT_WRITE_HIGH_WATER = 262_144
TRANSPORT_WRITE_LOW_WATER = 65_536
FIN_PROBE_INTERVAL_S = 1.0
TIMER_WHEEL_INTERVAL_S = 1.0
EVICT_LARGE_SINK_THRESHOLD_BYTES = 1 * 1024 * 1024
ABORT_RING_CAPACITY = 4096

_HEX_CRLF = b"\r\n"
_RETRYABLE_SEND_ERRNOS = frozenset(
    code
    for name in ("EAGAIN", "EWOULDBLOCK", "ENOBUFS")
    if (code := getattr(errno, name, None)) is not None
)


@dataclass(frozen=True, slots=True)
class CycleEgressRowSidecar:
    """Host-owned metadata joined 1:1 onto each row of a ``CycleEgressBatch``."""

    request_uid: str
    slot_gen: int = 0
    physical_slot: int = 0
    finish_reason: str | None = None
    row_flags_host: int = 0
    remaining_max_tokens: int = 0
    logprobs: Any = None
    benchmark_meta: dict[str, Any] | None = None


@dataclass(slots=True)
class CycleEgressBatch:
    """Immutable host snapshot of one ``V41CycleReadout`` cycle in flat CSR layout.

    Produced strictly on ``_mlx_executor`` after ``CB[t]`` completes and before
    ``CB[t+1]`` is submitted or readout slot ``t % 3`` is reused. Keeps
    ``emitted_tokens_csr`` as signed ``int32`` so ``kP9InvalidTokenSentinel = -1``
    never aliases to ``0xFFFFFFFFu``; callers reject ``tok < 0`` before prefix hashing.
    """

    cycle_id: int
    batch_size: int
    status_flags: int
    accepted_counts: tuple[int, ...]
    row_offsets: tuple[int, ...]
    emitted_tokens_csr: array
    slot_pos_after: array
    active_slots: array
    dspark_ring_head: array
    sidecar: tuple[CycleEgressRowSidecar, ...]
    conf_logits: array | None = None
    next_draft_toks: array | None = None
    overflow_emitted_tokens: array | None = None
    overflow_row_offsets: tuple[int, ...] | None = None
    overflow_accepted_counts: tuple[int, ...] | None = None
    overflow_slot_pos_after: array | None = None
    # Optional pre-rendered raw SSE payload per row (zero-Python-loop fast path).
    row_payloads: tuple[bytes | bytearray | memoryview, ...] | None = None

    @property
    def has_overflow(self) -> bool:
        return (self.status_flags & K_READOUT_FLAG_OVERFLOW) != 0

    @property
    def kernel1b_fallback(self) -> bool:
        return (self.status_flags & K_READOUT_FLAG_KERNEL1B) != 0

    def row_tokens(self, row_idx: int) -> list[int]:
        """Return emitted tokens for ``row_idx``, reading overflow storage for ``row_idx >= 32``."""
        if row_idx < 0 or row_idx >= self.batch_size:
            raise IndexError(f"row_idx {row_idx} out of range [0, {self.batch_size})")
        if row_idx < K_READOUT_MAX_B:
            start = self.row_offsets[row_idx]
            end = self.row_offsets[row_idx + 1]
            return list(self.emitted_tokens_csr[start:end])
        if self.overflow_emitted_tokens is None or self.overflow_row_offsets is None:
            raise RuntimeError(f"Missing B>32 overflow storage for row_idx={row_idx}")
        ov_idx = row_idx - K_READOUT_MAX_B
        start = self.overflow_row_offsets[ov_idx]
        end = self.overflow_row_offsets[ov_idx + 1]
        return list(self.overflow_emitted_tokens[start:end])

    def row_slot_pos_after(self, row_idx: int) -> int:
        if row_idx < 0 or row_idx >= self.batch_size:
            raise IndexError(f"row_idx {row_idx} out of range [0, {self.batch_size})")
        if row_idx < K_READOUT_MAX_B:
            return int(self.slot_pos_after[row_idx])
        if self.overflow_slot_pos_after is None:
            raise RuntimeError(f"Missing B>32 overflow slot_pos_after for row_idx={row_idx}")
        return int(self.overflow_slot_pos_after[row_idx - K_READOUT_MAX_B])

    @classmethod
    def from_rows(
        cls,
        *,
        cycle_id: int,
        emitted_per_row: Sequence[Sequence[int]],
        slot_pos_after: Sequence[int],
        active_slots: Sequence[int],
        sidecar: Sequence[CycleEgressRowSidecar],
        status_flags: int = 0,
        dspark_ring_head: Sequence[int] | None = None,
        conf_logits: Sequence[float] | None = None,
        next_draft_toks: Sequence[int] | None = None,
        row_payloads: Sequence[bytes | bytearray | memoryview] | None = None,
    ) -> CycleEgressBatch:
        """Build a flat CSR host snapshot (automatically splitting ``B > 32`` into overflow)."""
        b_total = len(emitted_per_row)
        if len(sidecar) != b_total or len(slot_pos_after) != b_total or len(active_slots) != b_total:
            raise ValueError("CycleEgressBatch row arrays and sidecar must have identical length")
        if row_payloads is not None and len(row_payloads) != b_total:
            raise ValueError("row_payloads length must match batch_size")

        inline_b = min(b_total, K_READOUT_MAX_B)
        offsets = [0]
        acc_counts: list[int] = []
        csr_toks = array("i")
        for i in range(inline_b):
            row = emitted_per_row[i]
            n = len(row)
            if n > K_READOUT_MAX_EMIT:
                raise ValueError(f"Row {i} has {n} tokens > K_READOUT_MAX_EMIT={K_READOUT_MAX_EMIT}")
            csr_toks.extend(int(t) for t in row)
            acc_counts.append(n)
            offsets.append(len(csr_toks))

        ov_toks: array | None = None
        ov_offsets: tuple[int, ...] | None = None
        ov_counts: tuple[int, ...] | None = None
        ov_pos: array | None = None
        eff_flags = int(status_flags)
        if b_total > K_READOUT_MAX_B:
            eff_flags |= K_READOUT_FLAG_OVERFLOW
            ov_toks = array("i")
            ov_offs_list = [0]
            ov_cnt_list: list[int] = []
            ov_pos = array("i")
            for i in range(K_READOUT_MAX_B, b_total):
                row = emitted_per_row[i]
                ov_toks.extend(int(t) for t in row)
                ov_cnt_list.append(len(row))
                ov_offs_list.append(len(ov_toks))
                ov_pos.append(int(slot_pos_after[i]))
            ov_offsets = tuple(ov_offs_list)
            ov_counts = tuple(ov_cnt_list)

        heads = (
            array("H", (int(h) for h in dspark_ring_head[:inline_b]))
            if dspark_ring_head is not None
            else array("H", [0] * inline_b)
        )
        return cls(
            cycle_id=int(cycle_id),
            batch_size=b_total,
            status_flags=eff_flags,
            accepted_counts=tuple(acc_counts),
            row_offsets=tuple(offsets),
            emitted_tokens_csr=csr_toks,
            slot_pos_after=array("i", (int(p) for p in slot_pos_after[:inline_b])),
            active_slots=array("H", (int(s) for s in active_slots[:inline_b])),
            dspark_ring_head=heads,
            sidecar=tuple(sidecar),
            conf_logits=array("f", conf_logits) if conf_logits is not None else None,
            next_draft_toks=array("i", next_draft_toks) if next_draft_toks is not None else None,
            overflow_emitted_tokens=ov_toks,
            overflow_row_offsets=ov_offsets,
            overflow_accepted_counts=ov_counts,
            overflow_slot_pos_after=ov_pos,
            row_payloads=tuple(row_payloads) if row_payloads is not None else None,
        )


class WireArena:
    """Double-buffered contiguous HTTP/1.1 chunk staging arena (zero aliasing on reuse)."""

    def __init__(self, slab_bytes: int = 4 * 1024 * 1024) -> None:
        if slab_bytes < 1024:
            raise ValueError("WireArena slab_bytes must be >= 1024")
        self._slab_bytes = slab_bytes
        self._slabs = [bytearray(slab_bytes), bytearray(slab_bytes)]
        self._views = [memoryview(self._slabs[0]), memoryview(self._slabs[1])]
        self._active = 0
        self._cursor = 0
        self._rotations = 0

    @property
    def active_slab_index(self) -> int:
        return self._active

    @property
    def rotations(self) -> int:
        return self._rotations

    def begin_cycle(self) -> None:
        """Rotate to the alternate slab and reset cursor to 0."""
        self._active ^= 1
        self._cursor = 0
        self._rotations += 1

    def frame_chunk(self, payload: bytes | bytearray | memoryview) -> memoryview | bytes:
        """Frame ``<hex>\\r\\n<payload>\\r\\n`` into the active slab (rejects empty payloads)."""
        n = len(payload)
        if n == 0:
            raise ValueError("Cannot frame empty HTTP/1.1 chunk payload")
        hdr = format_chunk_header(n)
        total = len(hdr) + n + 2
        if total > self._slab_bytes:
            # Single chunk larger than the entire slab: return isolated bytes without aliasing.
            return hdr + bytes(payload) + b"\r\n"
        if self._cursor + total > self._slab_bytes:
            # Rotate double-buffered slab instead of permanently exhausting after slab_bytes.
            # Safe because StreamHub sends synchronously and copies any partial remainder.
            self.begin_cycle()
        start = self._cursor
        end = start + total
        slab = self._slabs[self._active]
        h_len = len(hdr)
        slab[start : start + h_len] = hdr
        p_end = start + h_len + n
        slab[start + h_len : p_end] = payload
        slab[p_end] = 13  # '\r'
        slab[p_end + 1] = 10  # '\n'
        self._cursor = end
        return self._views[self._active][start:end]


class AbortRing:
    """Thread-safe fixed-capacity ring of aborted request UIDs for ``_mlx_executor`` polling."""

    def __init__(self, capacity: int = ABORT_RING_CAPACITY) -> None:
        if capacity <= 0:
            raise ValueError("AbortRing capacity must be > 0")
        self._lock = threading.Lock()
        self._capacity = capacity
        self._ring: deque[tuple[int, str, str]] = deque(maxlen=capacity)
        self._seq = 0
        self._aborted_uids: set[str] = set()

    @property
    def seq(self) -> int:
        return self._seq

    def push(self, uid: str, reason: str) -> int:
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._ring.append((seq, uid, reason))
            self._aborted_uids.add(uid)
            if len(self._aborted_uids) > self._capacity * 4:
                self._aborted_uids = {entry[1] for entry in self._ring}
            return seq

    def is_aborted(self, uid: str) -> bool:
        with self._lock:
            return uid in self._aborted_uids

    def drain_since(self, last_seq: int) -> tuple[int, list[tuple[int, str, str]]]:
        """Return ``(latest_seq, [(seq, uid, reason), ...])`` strictly after ``last_seq``."""
        with self._lock:
            items = [entry for entry in self._ring if entry[0] > last_seq]
            return self._seq, items


class StreamSink:
    """Per-request SSE socket sink owned by ``StreamHub``."""

    __slots__ = (
        "uid",
        "slot_idx",
        "raw_handle",
        "raw_sock",
        "send_fn",
        "transport",
        "tr_buf_fn",
        "flow",
        "cycle",
        "on_abort",
        "keepalive_chunk",
        "per_sink_cap_bytes",
        "stall_timeout_s",
        "fin_probe_interval_s",
        "formatter",
        "overflow",
        "overflow_bytes",
        "last_accounted_bytes",
        "total_enqueued",
        "last_bytes_drained",
        "last_progress_mono",
        "last_write_mono",
        "peer_fin_seen",
        "aborted",
        "closed",
        "finishing",
        "abort_reason",
        "abort_called",
        "done_future",
        "_owns_loop_hooks",
    )

    def __init__(
        self,
        *,
        uid: str,
        slot_idx: int,
        raw_handle: RawChunkedWriteHandle,
        done_future: asyncio.Future[str | None],
        on_abort: Callable[[str, str], None] | None = None,
        keepalive_chunk: bytes | str | Callable[[], bytes | str | None] | None = None,
        per_sink_cap_bytes: int = PER_SINK_HIGH_WATER_BYTES,
        stall_timeout_s: float = WRITE_STALL_TIMEOUT_S,
        fin_probe_interval_s: float = FIN_PROBE_INTERVAL_S,
        formatter: Callable[[CycleEgressBatch, int], bytes | bytearray | memoryview | None] | None = None,
    ) -> None:
        self.uid = uid
        self.slot_idx = slot_idx
        self.raw_handle = raw_handle
        raw_sock = raw_handle.get_socket()
        self.raw_sock: socket.socket | None = raw_sock
        self.send_fn = raw_sock.send if raw_sock is not None else None
        tr = raw_handle.transport
        self.transport = tr
        self.tr_buf_fn = tr.get_write_buffer_size if tr is not None else None
        self.flow = raw_handle.flow
        self.cycle = raw_handle._cycle
        self.on_abort = on_abort
        self.keepalive_chunk = keepalive_chunk
        self.per_sink_cap_bytes = per_sink_cap_bytes
        self.stall_timeout_s = stall_timeout_s
        self.fin_probe_interval_s = fin_probe_interval_s
        self.formatter = formatter
        self.overflow: deque[bytes] = deque()
        self.overflow_bytes = 0
        self.last_accounted_bytes = 0
        self.total_enqueued = 0
        self.last_bytes_drained = 0
        now = time.monotonic()
        self.last_progress_mono = now
        self.last_write_mono = now
        self.peer_fin_seen = False
        self.aborted = False
        self.closed = False
        self.finishing = False
        self.abort_reason: str | None = None
        self.abort_called = False
        self.done_future = done_future
        self._owns_loop_hooks = False

    def transport_buffer_size(self) -> int:
        tr = self.transport
        if tr is None:
            return 0
        try:
            return max(0, int(tr.get_write_buffer_size()))
        except (AttributeError, OSError):
            return 0

    def pending_bytes(self) -> int:
        return self.overflow_bytes + self.transport_buffer_size()


class StreamHub:
    """Single-wakeup, double-buffered, hard-bounded egress hub for all active SSE sinks."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop | None = None,
        *,
        per_sink_cap_bytes: int = PER_SINK_HIGH_WATER_BYTES,
        global_cap_bytes: int = GLOBAL_HUB_BUFFER_CAP_BYTES,
        stall_timeout_s: float = WRITE_STALL_TIMEOUT_S,
        arena_slab_bytes: int = 4 * 1024 * 1024,
        timer_interval_s: float = TIMER_WHEEL_INTERVAL_S,
        fin_probe_interval_s: float = FIN_PROBE_INTERVAL_S,
    ) -> None:
        self._loop = loop
        self._per_sink_cap_bytes = per_sink_cap_bytes
        self._global_cap_bytes = global_cap_bytes
        self._stall_timeout_s = stall_timeout_s
        self._timer_interval_s = timer_interval_s
        self._fin_probe_interval_s = fin_probe_interval_s
        self._arena = WireArena(slab_bytes=arena_slab_bytes)
        self.abort_ring = AbortRing()

        self._sinks_by_uid: dict[str, StreamSink] = {}
        self._sinks_by_slot: dict[int, StreamSink] = {}
        self._global_buffered_bytes = 0
        self._next_slot_idx = 0

        self._submit_mu = threading.Lock()
        self._pending_batches: list[CycleEgressBatch] = []
        self._wakeup_pending = False

        self._timer_handle: asyncio.TimerHandle | None = None
        self._closed = False
        self._abort_tasks: set[asyncio.Task[Any]] = set()
        self._total_wakeups = 0
        self._total_batches = 0
        self._total_frames_written = 0
        self._total_aborts = 0

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def active_sinks(self) -> int:
        return len(self._sinks_by_uid)

    @property
    def global_buffered_bytes(self) -> int:
        return self._global_buffered_bytes

    @property
    def stats(self) -> dict[str, int]:
        return {
            "active_sinks": len(self._sinks_by_uid),
            "global_buffered_bytes": self._global_buffered_bytes,
            "total_wakeups": self._total_wakeups,
            "total_batches": self._total_batches,
            "total_frames_written": self._total_frames_written,
            "total_aborts": self._total_aborts,
            "abort_ring_seq": self.abort_ring.seq,
        }

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        return self._loop

    def _start_timer_wheel(self) -> None:
        if self._timer_handle is not None or self._closed or not self._sinks_by_uid:
            return
        loop = self._ensure_loop()
        self._timer_handle = loop.call_later(self._timer_interval_s, self._timer_tick)

    def _stop_timer_wheel(self) -> None:
        if self._timer_handle is not None:
            self._timer_handle.cancel()
            self._timer_handle = None

    def register_sink(
        self,
        *,
        uid: str,
        raw_handle: RawChunkedWriteHandle,
        on_abort: Callable[[str, str], None] | None = None,
        keepalive_chunk: bytes | str | Callable[[], bytes | str | None] | None = None,
        slot_idx: int | None = None,
        per_sink_cap_bytes: int | None = None,
        stall_timeout_s: float | None = None,
        formatter: Callable[[CycleEgressBatch, int], bytes | bytearray | memoryview | None] | None = None,
    ) -> StreamSink:
        """Register an active SSE sink, arm transport limits, and attach kqueue EOF watch."""
        loop = self._ensure_loop()
        if uid in self._sinks_by_uid:
            self.unregister_sink(uid)
        if slot_idx is None:
            slot_idx = self._next_slot_idx
            self._next_slot_idx += 1

        tr = raw_handle.transport
        if tr is not None and hasattr(tr, "set_write_buffer_limits"):
            with suppress(AttributeError, OSError):
                tr.set_write_buffer_limits(
                    high=TRANSPORT_WRITE_HIGH_WATER,
                    low=TRANSPORT_WRITE_LOW_WATER,
                )

        done_future: asyncio.Future[str | None] = loop.create_future()
        sink = StreamSink(
            uid=uid,
            slot_idx=slot_idx,
            raw_handle=raw_handle,
            done_future=done_future,
            on_abort=on_abort,
            keepalive_chunk=keepalive_chunk,
            per_sink_cap_bytes=(
                self._per_sink_cap_bytes if per_sink_cap_bytes is None else per_sink_cap_bytes
            ),
            stall_timeout_s=(
                self._stall_timeout_s if stall_timeout_s is None else stall_timeout_s
            ),
            fin_probe_interval_s=self._fin_probe_interval_s,
            formatter=formatter,
        )
        self._sinks_by_uid[uid] = sink
        self._sinks_by_slot[slot_idx] = sink

        # Per-cycle disconnect hook independent of protocol.cycle.
        def _on_disconnect() -> None:
            self._abort_sink_sync(sink, "transport_disconnect")

        def _on_resume_writing() -> None:
            self._flush_overflow(sink)

        def _on_rst(fflags: int) -> None:
            self._abort_sink_sync(sink, f"kqueue_rst_{fflags}")

        def _on_fin() -> None:
            self._on_peer_fin(sink)

        raw_handle.register_disconnect_callback(_on_disconnect)
        # Resume callback drains per-sink overflow FIFO when transport drops below 64 KiB.
        raw_handle._cycle.on_resume_writing_cb = _on_resume_writing
        sink._owns_loop_hooks = True

        # Shared single-FD kqueue EOF watch: abort ONLY on EV_EOF && fflags != 0.
        raw_handle.watch_eof(on_rst=_on_rst, on_fin=_on_fin)
        self._start_timer_wheel()
        return sink

    def unregister_sink(self, uid: str, *, discard_overflow: bool = False) -> None:
        """Cleanly remove a completed sink (flushing overflow unless ``discard_overflow=True``)."""
        sink = self._sinks_by_uid.get(uid)
        if sink is None:
            return
        if not discard_overflow and sink.overflow and not sink.aborted:
            self._flush_overflow(sink)
            if sink.aborted or sink.closed:
                return
            if sink.overflow:
                # Transport is still paused; keep registered so resume/timer drains remaining frames.
                sink.finishing = True
                return
        self._sinks_by_uid.pop(uid, None)
        self._sinks_by_slot.pop(sink.slot_idx, None)
        sink.closed = True
        self._global_buffered_bytes = max(
            0, self._global_buffered_bytes - sink.last_accounted_bytes
        )
        sink.last_accounted_bytes = 0
        if discard_overflow:
            sink.overflow.clear()
            sink.overflow_bytes = 0
        sink.raw_handle.unwatch_eof()
        if sink._owns_loop_hooks:
            sink.raw_handle.register_disconnect_callback(lambda: None)
            if getattr(sink.raw_handle._cycle, "on_resume_writing_cb", None) is not None:
                sink.raw_handle._cycle.on_resume_writing_cb = None
        if not sink.done_future.done():
            sink.done_future.set_result(None)
        if not self._sinks_by_uid:
            self._stop_timer_wheel()

    def _on_peer_fin(self, sink: StreamSink) -> None:
        if sink.aborted or sink.closed:
            return
        sink.peer_fin_seen = True

    def _update_sink_accounting(self, sink: StreamSink, now: float) -> int:
        pending = sink.pending_bytes()
        delta = pending - sink.last_accounted_bytes
        if delta != 0:
            sink.last_accounted_bytes = pending
            self._global_buffered_bytes = max(0, self._global_buffered_bytes + delta)
        drained = sink.total_enqueued - pending
        if drained > sink.last_bytes_drained:
            sink.last_bytes_drained = drained
            sink.last_progress_mono = now
        return pending

    def _evict_for_global_cap(self, needed_bytes: int, exclude_uid: str) -> bool:
        """Evict the largest stalled sinks (> 1 MiB first) until global cap has headroom."""
        while self._global_buffered_bytes + needed_bytes > self._global_cap_bytes:
            candidates = [
                s for s in self._sinks_by_uid.values() if not s.aborted and not s.closed
            ]
            if not candidates:
                return False
            large = [
                s for s in candidates if s.last_accounted_bytes > EVICT_LARGE_SINK_THRESHOLD_BYTES
            ]
            pool = large if large else [s for s in candidates if s.uid != exclude_uid]
            if not pool:
                return False
            victim = max(pool, key=lambda s: s.last_accounted_bytes)
            if victim.last_accounted_bytes == 0:
                return False
            self._abort_sink_sync(victim, "global_hub_cap_eviction")
        return True

    def _abort_sink_sync(self, sink: StreamSink, reason: str) -> None:
        """Synchronously detach, record abort ring, notify engine + disconnect signal, and abort."""
        if sink.aborted:
            return
        sink.aborted = True
        sink.closed = True
        sink.abort_reason = reason
        self._total_aborts += 1

        # 1. Synchronously remove slot and release buffer accounting.
        self._sinks_by_uid.pop(sink.uid, None)
        self._sinks_by_slot.pop(sink.slot_idx, None)
        self._global_buffered_bytes = max(
            0, self._global_buffered_bytes - sink.last_accounted_bytes
        )
        sink.last_accounted_bytes = 0
        sink.overflow.clear()
        sink.overflow_bytes = 0
        sink.raw_handle.unwatch_eof()
        if sink._owns_loop_hooks:
            sink.raw_handle.register_disconnect_callback(lambda: None)
            if getattr(sink.raw_handle._cycle, "on_resume_writing_cb", None) is not None:
                sink.raw_handle._cycle.on_resume_writing_cb = None

        # 2. Push into thread-safe AbortRing for _mlx_executor.
        self.abort_ring.push(sink.uid, reason)

        # 3. Synchronously invoke engine abort callback.
        if sink.on_abort is not None and not sink.abort_called:
            sink.abort_called = True
            try:
                sink.on_abort(sink.uid, reason)
            except Exception:
                logger.exception("StreamHub on_abort failed for uid=%s", sink.uid)

        # 4. Synchronously trigger ClientDisconnectTrackingMiddleware signal.
        try:
            sink.raw_handle.trigger_disconnect_signal()
        except Exception:
            logger.exception("StreamHub disconnect_signal failed for uid=%s", sink.uid)

        # 5. Immediately abort transport (never transport.close(), never drop frames).
        try:
            sink.raw_handle.fail_and_abort()
        except Exception:
            logger.debug("fail_and_abort raised during teardown for uid=%s", sink.uid)

        if not sink.done_future.done():
            sink.done_future.set_result(reason)
        if not self._sinks_by_uid:
            self._stop_timer_wheel()

    def _flush_overflow(self, sink: StreamSink) -> None:
        if sink.aborted or sink.closed or not sink.overflow:
            return
        if sink.raw_handle.is_write_paused():
            return
        now = time.monotonic()
        while sink.overflow and not sink.raw_handle.is_write_paused():
            chunk = sink.overflow.popleft()
            sink.overflow_bytes -= len(chunk)
            try:
                ok = sink.raw_handle._write_continuation(chunk)
            except BaseException:
                self._abort_sink_sync(sink, "write_exception")
                return
            if not ok:
                # Re-queue at head if paused or ineligible; abort if disconnected.
                sink.overflow.appendleft(chunk)
                sink.overflow_bytes += len(chunk)
                if sink.raw_handle.disconnected or not sink.raw_handle.is_enabled():
                    self._abort_sink_sync(sink, "transport_unavailable")
                return
            sink.last_write_mono = now
        self._update_sink_accounting(sink, now)
        if sink.finishing and not sink.overflow and not sink.aborted and not sink.closed:
            self.unregister_sink(sink.uid)

    def write_payload(
        self,
        sink: StreamSink,
        payload: bytes | bytearray | memoryview,
        *,
        now: float | None = None,
    ) -> bool:
        """Write one non-empty SSE payload chunk via zero-alias ``WireArena`` to ``sink``."""
        if sink.aborted or sink.closed or sink.finishing:
            return False
        if len(payload) == 0:
            return False
        if not sink.raw_handle.is_enabled():
            self._abort_sink_sync(sink, "raw_chunked_disabled")
            return False

        frame = self._arena.frame_chunk(payload)
        return self._write_framed_to_sink(sink, frame, len(payload), now=now)

    def _write_framed_to_sink(
        self,
        sink: StreamSink,
        frame: memoryview | bytes,
        payload_len: int,
        *,
        now: float | None = None,
    ) -> bool:
        if sink.aborted or sink.closed or payload_len <= 0:
            return False
        frame_len = len(frame)
        ts = time.monotonic() if now is None else now

        # Ultra-fast path: plain non-TLS socket, empty overflow & empty transport buffer.
        raw_sock = sink.raw_sock
        if (
            raw_sock is not None
            and sink.overflow_bytes == 0
            and sink.last_accounted_bytes == 0
            and not sink.raw_handle.is_write_paused()
            and sink.transport_buffer_size() == 0
        ):
            if frame_len > sink.per_sink_cap_bytes:
                self._abort_sink_sync(sink, "per_sink_cap_exceeded")
                return False
            if self._global_buffered_bytes + frame_len > self._global_cap_bytes:
                if not self._evict_for_global_cap(frame_len, sink.uid):
                    self._abort_sink_sync(sink, "global_hub_cap_exceeded")
                    return False
                if sink.aborted:
                    return False
            sink.total_enqueued += frame_len
            try:
                sent = raw_sock.send(frame)
            except OSError as exc:
                if exc.errno in _RETRYABLE_SEND_ERRNOS:
                    sent = 0
                else:
                    self._abort_sink_sync(sink, f"sock_send_errno_{exc.errno}")
                    return False
            except BaseException:
                self._abort_sink_sync(sink, "sock_send_exception")
                return False

            if sent == frame_len:
                sink.last_write_mono = ts
                sink.last_bytes_drained = sink.total_enqueued
                sink.last_progress_mono = ts
                self._total_frames_written += 1
                return True

            # Partial send: copy ONLY unsent remainder as immutable bytes (zero arena aliasing!).
            tail = bytes(frame[sent:])
            sink.last_write_mono = ts
            self._total_frames_written += 1
            return self._enqueue_immutable_tail(sink, tail, ts)

        pending = self._update_sink_accounting(sink, ts)

        # Enforce hard per-sink and global caps synchronously before buffering.
        if pending + frame_len > sink.per_sink_cap_bytes:
            self._abort_sink_sync(sink, "per_sink_cap_exceeded")
            return False
        if self._global_buffered_bytes + frame_len > self._global_cap_bytes:
            if not self._evict_for_global_cap(frame_len, sink.uid):
                self._abort_sink_sync(sink, "global_hub_cap_exceeded")
                return False
            if sink.aborted:
                return False

        sink.total_enqueued += frame_len

        # Buffered/paused/TLS path: materialize immutable bytes so _buffer never aliases WireArena.
        tail = frame if isinstance(frame, bytes) else bytes(frame)
        self._total_frames_written += 1
        return self._enqueue_immutable_tail(sink, tail, ts)

    def _enqueue_immutable_tail(self, sink: StreamSink, tail: bytes, now: float) -> bool:
        pending = self._update_sink_accounting(sink, now)
        if pending + len(tail) > sink.per_sink_cap_bytes:
            self._abort_sink_sync(sink, "per_sink_cap_exceeded")
            return False

        if not sink.overflow and not sink.raw_handle.is_write_paused():
            try:
                ok = sink.raw_handle._write_continuation(tail)
            except BaseException:
                self._abort_sink_sync(sink, "transport_write_exception")
                return False
            if ok:
                sink.last_write_mono = now
                self._update_sink_accounting(sink, now)
                return True

        sink.overflow.append(tail)
        sink.overflow_bytes += len(tail)
        self._update_sink_accounting(sink, now)
        if sink.last_accounted_bytes > sink.per_sink_cap_bytes:
            self._abort_sink_sync(sink, "per_sink_cap_exceeded")
            return False
        if self._global_buffered_bytes > self._global_cap_bytes and not self._evict_for_global_cap(
            0, sink.uid
        ):
            self._abort_sink_sync(sink, "global_hub_cap_exceeded")
            return False
        return True

    def finish_sink(self, sink: StreamSink) -> None:
        """Flush queued overflow before unregistering cleanly (caller awaits ``done_future``)."""
        if sink.aborted or sink.closed:
            return
        sink.finishing = True
        if sink.overflow:
            self._flush_overflow(sink)
            if sink.aborted or sink.closed or sink.overflow:
                return
        self.unregister_sink(sink.uid)

    async def drain_and_finish_sink(self, sink: StreamSink) -> bool:
        """Finish ``sink`` and wait until all queued overflow frames flush (returns True if clean)."""
        self.finish_sink(sink)
        if sink.aborted:
            return False
        if not sink.done_future.done():
            reason = await sink.done_future
            return reason is None and not sink.aborted
        return not sink.aborted

    def submit_batch(self, batch: CycleEgressBatch) -> None:
        """Cross-thread single-wakeup submission from ``_mlx_executor`` into the event loop."""
        loop = self._loop
        if loop is None:
            raise RuntimeError("StreamHub.bind_loop(loop) must be called before submit_batch()")
        should_wake = False
        with self._submit_mu:
            if self._closed:
                return
            self._pending_batches.append(batch)
            if not self._wakeup_pending:
                self._wakeup_pending = True
                self._total_wakeups += 1
                should_wake = True
        if should_wake:
            loop.call_soon_threadsafe(self._drain_batches_on_loop)

    def dispatch_batch_on_loop(self, batch: CycleEgressBatch) -> None:
        """Direct same-thread batch dispatch on the event loop."""
        self._process_batch(batch)

    def _drain_batches_on_loop(self) -> None:
        while True:
            with self._submit_mu:
                if not self._pending_batches:
                    self._wakeup_pending = False
                    return
                batches = self._pending_batches
                self._pending_batches = []
            for batch in batches:
                self._process_batch(batch)

    def _process_batch(self, batch: CycleEgressBatch) -> None:
        arena = self._arena
        arena.begin_cycle()
        self._total_batches += 1
        now = time.monotonic()
        n_rows = batch.batch_size
        sidecar = batch.sidecar
        row_payloads = batch.row_payloads
        sinks = self._sinks_by_uid
        slab_bytes = arena._slab_bytes
        slab = arena._slabs[arena._active]
        slab_mv = arena._views[arena._active]
        cursor = arena._cursor
        hex_lut = _HEX_HDR_LUT
        crlf = _HEX_CRLF
        global_cap = self._global_cap_bytes
        global_buf = self._global_buffered_bytes
        frames_written = 0

        if row_payloads is not None:
            for sc, payload in zip(sidecar, row_payloads, strict=True):
                sink = sinks.get(sc.request_uid)
                if sink is None or sink.aborted or sink.closed or sink.finishing:
                    continue
                n = len(payload)
                if n > 0:
                    send_fn = sink.send_fn
                    cyc = sink.cycle
                    tr_buf_fn = sink.tr_buf_fn
                    if (
                        send_fn is not None
                        and n < 4096
                        and sink.overflow_bytes == 0
                        and sink.last_accounted_bytes == 0
                        and not sink.flow.write_paused
                        and cyc._raw_chunked_eligible
                        and not cyc.disconnected
                        and cyc.response_started
                        and not cyc.response_complete
                        and (tr_buf_fn is None or tr_buf_fn() == 0)
                        and n + 8 <= slab_bytes
                        and n + 8 <= sink.per_sink_cap_bytes
                        and global_buf + n + 8 <= global_cap
                    ):
                        if type(payload) is bytes:
                            send_obj: bytes | memoryview = hex_lut[n] + payload + crlf
                            total = len(send_obj)
                        else:
                            hdr = hex_lut[n]
                            h_len = len(hdr)
                            total = h_len + n + 2
                            if cursor + total > slab_bytes:
                                arena.begin_cycle()
                                slab = arena._slabs[arena._active]
                                slab_mv = arena._views[arena._active]
                                cursor = 0
                            end = cursor + total
                            p_end = cursor + h_len + n
                            slab[cursor : cursor + h_len] = hdr
                            slab[cursor + h_len : p_end] = payload
                            slab[p_end:end] = crlf
                            send_obj = slab_mv[cursor:end]
                            cursor = end
                        sink.total_enqueued += total
                        try:
                            sent = send_fn(send_obj)
                        except OSError as exc:
                            arena._cursor = cursor
                            self._total_frames_written += frames_written
                            frames_written = 0
                            if exc.errno in _RETRYABLE_SEND_ERRNOS:
                                self._total_frames_written += 1
                                tail_retry = send_obj if type(send_obj) is bytes else bytes(send_obj)
                                self._enqueue_immutable_tail(sink, tail_retry, now)
                                global_buf = self._global_buffered_bytes
                            else:
                                self._abort_sink_sync(sink, f"sock_send_errno_{exc.errno}")
                                global_buf = self._global_buffered_bytes
                            if sc.finish_reason is not None and not sink.aborted:
                                self.finish_sink(sink)
                            continue
                        except BaseException:
                            arena._cursor = cursor
                            self._total_frames_written += frames_written
                            frames_written = 0
                            self._abort_sink_sync(sink, "sock_send_exception")
                            raise
                        frames_written += 1
                        sink.last_write_mono = now
                        if sent == total:
                            sink.last_bytes_drained = sink.total_enqueued
                            sink.last_progress_mono = now
                        else:
                            arena._cursor = cursor
                            tail_part = send_obj[sent:] if type(send_obj) is bytes else bytes(send_obj[sent:])
                            self._enqueue_immutable_tail(sink, tail_part, now)
                            global_buf = self._global_buffered_bytes
                        if sc.finish_reason is not None and not sink.aborted:
                            self.finish_sink(sink)
                        continue
                    arena._cursor = cursor
                    self.write_payload(sink, payload, now=now)
                    slab = arena._slabs[arena._active]
                    slab_mv = arena._views[arena._active]
                    cursor = arena._cursor
                    global_buf = self._global_buffered_bytes
                if sc.finish_reason is not None and not sink.aborted:
                    self.finish_sink(sink)
                    global_buf = self._global_buffered_bytes
        else:
            for b in range(n_rows):
                sc = sidecar[b]
                sink = sinks.get(sc.request_uid)
                if sink is None or sink.aborted or sink.closed or sink.finishing:
                    continue
                payload_opt = sink.formatter(batch, b) if sink.formatter is not None else None
                if payload_opt is not None and len(payload_opt) > 0:
                    arena._cursor = cursor
                    self.write_payload(sink, payload_opt, now=now)
                    slab = arena._slabs[arena._active]
                    slab_mv = arena._views[arena._active]
                    cursor = arena._cursor
                    global_buf = self._global_buffered_bytes
                if sc.finish_reason is not None and not sink.aborted:
                    self.finish_sink(sink)
                    global_buf = self._global_buffered_bytes

        arena._cursor = cursor
        self._total_frames_written += frames_written

    def _timer_tick(self) -> None:
        self._timer_handle = None
        if self._closed or not self._sinks_by_uid:
            return
        now = time.monotonic()
        for sink in list(self._sinks_by_uid.values()):
            if sink.aborted or sink.closed:
                continue
            pending = self._update_sink_accounting(sink, now)
            # Strict forward-progress check defeats 1 B/s slowloris attacks without
            # aborting healthy idle streams that have zero queued/buffered bytes.
            if pending == 0:
                sink.last_progress_mono = now
            elif now - sink.last_progress_mono >= sink.stall_timeout_s:
                self._abort_sink_sync(sink, "write_stall_timeout")
                continue
            if sink.overflow and not sink.raw_handle.is_write_paused():
                self._flush_overflow(sink)
                if sink.aborted:
                    continue
            # Half-close probe: only emits when peer FIN (fflags==0) was seen and idle >= 1 s.
            if (
                sink.peer_fin_seen
                and sink.keepalive_chunk is not None
                and now - sink.last_write_mono >= sink.fin_probe_interval_s
            ):
                ka = sink.keepalive_chunk() if callable(sink.keepalive_chunk) else sink.keepalive_chunk
                if ka:
                    ka_bytes = ka.encode("utf-8") if isinstance(ka, str) else ka
                    self.write_payload(sink, ka_bytes)
        if self._sinks_by_uid and not self._closed:
            self._timer_handle = self._ensure_loop().call_later(
                self._timer_interval_s, self._timer_tick
            )

    def close(self) -> None:
        self._closed = True
        self._stop_timer_wheel()
        for sink in list(self._sinks_by_uid.values()):
            self._abort_sink_sync(sink, "hub_closed")


_DEFAULT_HUB: StreamHub | None = None
_DEFAULT_HUB_LOOP: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None


def get_default_stream_hub(loop: asyncio.AbstractEventLoop | None = None) -> StreamHub:
    """Return a shared ``StreamHub`` bound to ``loop`` (creating a fresh hub on loop change)."""
    global _DEFAULT_HUB, _DEFAULT_HUB_LOOP
    target_loop = loop or asyncio.get_running_loop()
    cur_loop = _DEFAULT_HUB_LOOP() if _DEFAULT_HUB_LOOP is not None else None
    if _DEFAULT_HUB is None or cur_loop is not target_loop or _DEFAULT_HUB._closed:
        _DEFAULT_HUB = StreamHub(target_loop)
        _DEFAULT_HUB_LOOP = weakref.ref(target_loop)
    return _DEFAULT_HUB
