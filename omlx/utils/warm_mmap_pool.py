# SPDX-License-Identifier: Apache-2.0
"""Persistent 1-2 arena warm mmap pool with paired MADV_FREE_REUSABLE / MADV_FREE_REUSE.

Campaign UP-7 Pillar UP7-P11 (RT2-D5-13):
- Keeps macOS default libmalloc (MallocLargeCache ON; ZERO global MallocLargeCache=0).
- Allocates rare giant ephemeral scratch buffers (>= 64 MiB by default) from a
  persistent 1-2 arena anonymous mmap pool (16 KiB aligned, 0 madvise on hot path).
- Fires madvise(MADV_FREE_REUSABLE = 7) ONLY on idle-TTL expiry or MEMORYPRESSURE,
  NEVER per active forward step.
- ALWAYS pairs checkout of a reusable arena with madvise(MADV_FREE_REUSE = 8) BEFORE
  exposing the mapping to callers so Darwin's RUSAGE_INFO_V6.ri_phys_footprint stays
  100% accurate (without MADV_FREE_REUSE, footprint stays blind by the entire buffer!).
- Pure Python stdlib (zero mlx / macOS-only .so import at module load).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import Enum

# Darwin <sys/mman.h> constants (MacOSX27.2.sdk)
MADV_FREE_REUSABLE = 7
MADV_FREE_REUSE = 8
# Linux fallback constant when releasing idle arenas explicitly
_LINUX_MADV_DONTNEED = 4

DEFAULT_MIN_POOLED_BYTES = 64 * 1024 * 1024  # 64 MiB
DEFAULT_MAX_ARENAS = 2
DEFAULT_IDLE_TTL_S = 5.0
PAGE_ALIGN_BYTES = 16384  # Apple Silicon 16 KiB page size


class ArenaState(Enum):
    ACTIVE = "active"
    REUSABLE = "reusable"
    CLOSED = "closed"


def _align_up(size: int, align: int = PAGE_ALIGN_BYTES) -> int:
    if size <= 0:
        return align
    return (size + align - 1) & ~(align - 1)


def _load_madvise():
    """Load libc madvise(void*, size_t, int) safely on Darwin/Linux."""
    libc_name = ctypes.util.find_library("c")
    if not libc_name:
        return None
    try:
        libc = ctypes.CDLL(libc_name, use_errno=True)
        fn = libc.madvise
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        fn.restype = ctypes.c_int
        return fn
    except OSError:
        return None


_LIBC_MADVISE = _load_madvise()


def _mmap_address(mm: mmap.mmap) -> int:
    """Return raw virtual address of an mmap.mmap object via ctypes buffer view."""
    buf = (ctypes.c_char * 1).from_buffer(mm)
    return ctypes.addressof(buf)


def call_madvise(addr: int, length: int, advice: int) -> int:
    """Invoke madvise(addr, length, advice), returning 0 on success or -errno."""
    if _LIBC_MADVISE is None or addr == 0 or length <= 0:
        return -1
    ctypes.set_errno(0)
    rc = int(_LIBC_MADVISE(ctypes.c_void_p(addr), ctypes.c_size_t(length), ctypes.c_int(advice)))
    if rc != 0:
        err = ctypes.get_errno()
        return -(err if err > 0 else 1)
    return 0


class _WarmArena:
    __slots__ = ("arena_id", "mm", "size", "addr", "state", "in_use", "last_used_s", "_view")

    def __init__(self, arena_id: int, size: int) -> None:
        aligned = _align_up(size, PAGE_ALIGN_BYTES)
        mm = mmap.mmap(-1, aligned, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
        self.arena_id = arena_id
        self.mm = mm
        self.size = aligned
        self._view = memoryview(mm)
        buf = (ctypes.c_char * 1).from_buffer(mm)
        self.addr = ctypes.addressof(buf)
        self.state = ArenaState.ACTIVE
        self.in_use = False
        self.last_used_s = time.monotonic()

    def close(self) -> None:
        if self.state is ArenaState.CLOSED:
            return
        self.state = ArenaState.CLOSED
        self.in_use = False
        self._view.release()
        self.mm.close()

    def view(self, nbytes: int) -> memoryview:
        if nbytes <= 0 or nbytes > self.size:
            raise ValueError(f"Requested view size {nbytes} out of bounds [1, {self.size}]")
        return self._view[:nbytes]


@dataclass(slots=True)
class WarmMmapLease:
    """Checked-out lease pointing into a warm anonymous mmap arena."""

    arena_id: int
    capacity_bytes: int
    requested_bytes: int
    addr: int
    view: memoryview
    state: ArenaState


@dataclass(slots=True)
class WarmMmapPoolStats:
    max_arenas: int
    active_arenas: int
    reusable_arenas: int
    in_use_arenas: int
    total_mapped_bytes: int
    acquire_count: int
    warm_hit_count: int
    reusable_transitions: int
    reuse_transitions: int
    recreate_on_reuse_failure: int
    recreate_for_grow: int
    malloc_large_cache_disabled: bool = False


class WarmMmapPool:
    """Thread-safe persistent 1-2 arena warm mmap pool.

    Hot-path acquire/release performs zero madvise() calls. Only idle_reclaim()
    (idle_ttl_s expired) or on_memory_pressure() calls MADV_FREE_REUSABLE (7),
    and checking out a REUSABLE arena ALWAYS calls MADV_FREE_REUSE (8) before
    returning it (recreating the mapping cleanly if madvise returns non-zero).
    """

    def __init__(
        self,
        *,
        max_arenas: int = DEFAULT_MAX_ARENAS,
        min_pooled_bytes: int = DEFAULT_MIN_POOLED_BYTES,
        idle_ttl_s: float = DEFAULT_IDLE_TTL_S,
        is_darwin: bool | None = None,
    ) -> None:
        if max_arenas < 1 or max_arenas > 2:
            raise ValueError(f"max_arenas must be 1 or 2 per UP7-P11 v3, got {max_arenas}")
        self._max_arenas = int(max_arenas)
        self._min_pooled_bytes = max(PAGE_ALIGN_BYTES, _align_up(int(min_pooled_bytes)))
        self._idle_ttl_s = max(0.0, float(idle_ttl_s))
        self._is_darwin = (sys.platform == "darwin") if is_darwin is None else bool(is_darwin)
        self._lock = threading.Lock()
        self._arenas: list[_WarmArena] = []
        self._next_id = 1
        self._closed = False

        # Counters
        self._acquire_count = 0
        self._warm_hit_count = 0
        self._reusable_transitions = 0
        self._reuse_transitions = 0
        self._recreate_on_reuse_failure = 0
        self._recreate_for_grow = 0

    def _advise_reusable(self, arena: _WarmArena) -> int:
        if arena.state is not ArenaState.ACTIVE or arena.in_use:
            return 0
        advice = MADV_FREE_REUSABLE if self._is_darwin else _LINUX_MADV_DONTNEED
        rc = call_madvise(arena.addr, arena.size, advice)
        if rc == 0:
            arena.state = ArenaState.REUSABLE
            self._reusable_transitions += 1
        return rc

    def _advise_reuse_or_recreate(self, idx: int) -> _WarmArena:
        arena = self._arenas[idx]
        if arena.state is ArenaState.ACTIVE:
            return arena
        if self._is_darwin:
            rc = call_madvise(arena.addr, arena.size, MADV_FREE_REUSE)
            if rc == 0:
                arena.state = ArenaState.ACTIVE
                self._reuse_transitions += 1
                return arena
            # Fail-closed: recreate mapping so ri_phys_footprint is never left blind.
            old_size = arena.size
            arena.close()
            fresh = _WarmArena(self._next_id, old_size)
            self._next_id += 1
            self._arenas[idx] = fresh
            self._recreate_on_reuse_failure += 1
            return fresh
        arena.state = ArenaState.ACTIVE
        self._reuse_transitions += 1
        return arena

    def acquire(self, min_bytes: int) -> WarmMmapLease:
        """Check out a warm arena >= min_bytes, firing MADV_FREE_REUSE if reusable."""
        req = int(min_bytes)
        if req <= 0:
            raise ValueError(f"min_bytes must be > 0, got {req}")
        aligned_req = _align_up(max(req, self._min_pooled_bytes), PAGE_ALIGN_BYTES)

        with self._lock:
            if self._closed:
                raise RuntimeError("WarmMmapPool is closed")
            self._acquire_count += 1

            # Prefer smallest free arena that already satisfies req.
            best_idx: int | None = None
            best_size = 0
            for idx, arena in enumerate(self._arenas):
                if (
                    not arena.in_use
                    and arena.size >= req
                    and (best_idx is None or arena.size < best_size)
                ):
                    best_idx = idx
                    best_size = arena.size

            if best_idx is not None:
                self._warm_hit_count += 1
                chosen = self._advise_reuse_or_recreate(best_idx)
                chosen.in_use = True
                chosen.last_used_s = time.monotonic()
                return WarmMmapLease(
                    arena_id=chosen.arena_id,
                    capacity_bytes=chosen.size,
                    requested_bytes=req,
                    addr=chosen.addr,
                    view=chosen.view(req),
                    state=chosen.state,
                )

            # Create a new arena if under the 1-2 arena cap.
            if len(self._arenas) < self._max_arenas:
                fresh = _WarmArena(self._next_id, aligned_req)
                self._next_id += 1
                fresh.in_use = True
                fresh.last_used_s = time.monotonic()
                self._arenas.append(fresh)
                return WarmMmapLease(
                    arena_id=fresh.arena_id,
                    capacity_bytes=fresh.size,
                    requested_bytes=req,
                    addr=fresh.addr,
                    view=fresh.view(req),
                    state=fresh.state,
                )

            # Otherwise grow the smallest idle arena in-place (close + remap).
            free_idx: int | None = None
            free_size = 0
            for idx, arena in enumerate(self._arenas):
                if not arena.in_use and (free_idx is None or arena.size < free_size):
                    free_idx = idx
                    free_size = arena.size
            if free_idx is None:
                raise RuntimeError(
                    f"WarmMmapPool exhausted (all {self._max_arenas} arenas currently checked out)"
                )

            self._arenas[free_idx].close()
            fresh = _WarmArena(self._next_id, aligned_req)
            self._next_id += 1
            fresh.in_use = True
            fresh.last_used_s = time.monotonic()
            self._arenas[free_idx] = fresh
            self._recreate_for_grow += 1
            return WarmMmapLease(
                arena_id=fresh.arena_id,
                capacity_bytes=fresh.size,
                requested_bytes=req,
                addr=fresh.addr,
                view=fresh.view(req),
                state=fresh.state,
            )

    def release(self, lease: WarmMmapLease) -> None:
        """Return a lease to the warm pool with ZERO madvise() on the hot path."""
        with suppress(ValueError):
            lease.view.release()
        with self._lock:
            for arena in self._arenas:
                if arena.arena_id == lease.arena_id:
                    arena.in_use = False
                    arena.last_used_s = time.monotonic()
                    return

    @contextmanager
    def borrow(self, min_bytes: int) -> Iterator[WarmMmapLease]:
        lease = self.acquire(min_bytes)
        try:
            yield lease
        finally:
            self.release(lease)

    def reclaim_idle(self, *, now_s: float | None = None, force: bool = False) -> int:
        """Mark idle non-checked-out arenas MADV_FREE_REUSABLE (7).

        Called strictly on idle-TTL expiry (or on_memory_pressure(force=True)),
        NEVER on active back-to-back steps.
        """
        cur_s = time.monotonic() if now_s is None else float(now_s)
        reclaimed = 0
        with self._lock:
            for arena in self._arenas:
                if arena.in_use or arena.state is not ArenaState.ACTIVE:
                    continue
                if (
                    force or (cur_s - arena.last_used_s) >= self._idle_ttl_s
                ) and self._advise_reusable(arena) == 0:
                    reclaimed += 1
        return reclaimed

    def on_memory_pressure(self) -> int:
        """Release all idle arenas via MADV_FREE_REUSABLE on OS MEMORYPRESSURE."""
        return self.reclaim_idle(force=True)

    def stats(self) -> WarmMmapPoolStats:
        with self._lock:
            active = sum(1 for a in self._arenas if a.state is ArenaState.ACTIVE)
            reusable = sum(1 for a in self._arenas if a.state is ArenaState.REUSABLE)
            in_use = sum(1 for a in self._arenas if a.in_use)
            total_bytes = sum(a.size for a in self._arenas if a.state is not ArenaState.CLOSED)
            return WarmMmapPoolStats(
                max_arenas=self._max_arenas,
                active_arenas=active,
                reusable_arenas=reusable,
                in_use_arenas=in_use,
                total_mapped_bytes=total_bytes,
                acquire_count=self._acquire_count,
                warm_hit_count=self._warm_hit_count,
                reusable_transitions=self._reusable_transitions,
                reuse_transitions=self._reuse_transitions,
                recreate_on_reuse_failure=self._recreate_on_reuse_failure,
                recreate_for_grow=self._recreate_for_grow,
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for arena in self._arenas:
                arena.close()
            self._arenas.clear()


_DEFAULT_POOL_LOCK = threading.Lock()
_DEFAULT_POOL: WarmMmapPool | None = None


def get_default_warm_mmap_pool() -> WarmMmapPool:
    """Return process-singleton 2-arena warm mmap pool."""
    global _DEFAULT_POOL
    if _DEFAULT_POOL is not None:
        return _DEFAULT_POOL
    with _DEFAULT_POOL_LOCK:
        if _DEFAULT_POOL is None:
            _DEFAULT_POOL = WarmMmapPool(
                max_arenas=DEFAULT_MAX_ARENAS,
                min_pooled_bytes=DEFAULT_MIN_POOLED_BYTES,
                idle_ttl_s=DEFAULT_IDLE_TTL_S,
            )
        return _DEFAULT_POOL
