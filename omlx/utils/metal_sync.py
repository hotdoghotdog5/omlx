# SPDX-License-Identifier: Apache-2.0
"""Sync-before-clear primitive for the Metal buffer cache.

``mx.clear_cache()`` releases buffers from MLX's Metal buffer pool. If work
that references those buffers is still in flight, the driver can hit a
kernel panic, so every cache clear in oMLX has to drain the stream that
carried the work first. This module is the single home for that primitive
plus the lock that keeps it from racing the async store-cache worker.

Callers on an inference thread pass the stream their work rode on (the
per-engine stream for scheduler paths, ``BatchGenerator._stream`` inside
mlx-lm patches, the dependency's own stream where the dependency dispatched
the work). An mlx ``ThreadLocalStream`` resolves to a different concrete
``mx.Stream`` per calling thread, so the drain only covers the stream it is
given, resolved on the calling thread.
"""

import logging
import threading
import time
from collections import deque
from contextlib import suppress
from typing import Any

from .fatal import exit_if_gpu_submissions_ignored
from .proc_memory import get_graphics_footprint

mx: Any
try:
    import mlx.core as _mx

    mx = _mx
except ImportError:
    mx = None

generation_stream: Any
try:
    from mlx_lm.generate import generation_stream as _generation_stream

    generation_stream = _generation_stream
except ImportError:
    generation_stream = None

logger = logging.getLogger(__name__)

# Module-level alias so callers can fall back to mlx-lm's default stream
# when no per-engine stream is provided.
_default_generation_stream = generation_stream

# Serializes Metal buffer-protocol access from the async store-cache worker
# against inference-thread mx.clear_cache / mx.synchronize calls that can
# invalidate the underlying buffer pool. Closes a SIGABRT path where
# _async_store_cache_worker reads tensor bytes via memoryview while the
# inference thread concurrently issues a reclaim-triggering mx op.
# See: https://github.com/jundot/omlx/issues/1106
_mx_buffer_access_lock = threading.RLock()

# UP4-P4: Thread-safe registry of MLX executors so cache clears drain sibling
# executors *outside* _mx_buffer_access_lock before acquiring it for clear_cache().
_exec_reg_mu = threading.Lock()
_registered_executors: list[tuple[object, object]] = []


def register_mlx_executor(executor: object, stream_getter: object = None) -> None:
    """Register an MLX executor (and optional stream getter) for safe cross-executor drains."""
    with _exec_reg_mu:
        for ex, _ in _registered_executors:
            if ex is executor:
                return
        _registered_executors.append((executor, stream_getter))


def unregister_mlx_executor(executor: object) -> None:
    """Remove a closed MLX executor from the cross-executor drain registry."""
    with _exec_reg_mu:
        _registered_executors[:] = [(ex, sg) for ex, sg in _registered_executors if ex is not executor]


def _sync_and_clear_cache_all_executors(local_stream=None) -> bool:
    """Drain registered MLX executors outside `_mx_buffer_access_lock`, then clear cache.

    Never submits onto an executor that matches the current thread (avoids max_workers=1
    self-deadlock). Fails closed (skips `mx.clear_cache()` and returns `False`) if any
    sibling executor times out or raises during drain.
    """
    with _exec_reg_mu:
        snapshot = list(_registered_executors)
    cur_thread = threading.get_ident()
    for ex, stream_getter in snapshot:
        submit = getattr(ex, "submit", None)
        if not callable(submit):
            continue
        # Detect self-thread to prevent max_workers=1 self-deadlock.
        owner_tid = getattr(ex, "_omlx_worker_tid", None)
        if owner_tid is not None and owner_tid == cur_thread:
            continue
        def _drain_one(sg=stream_getter):
            st = sg() if callable(sg) else None
            with suppress(RuntimeError):
                if st is not None:
                    mx.synchronize(st)
                mx.synchronize()
        try:
            submit(_drain_one).result(timeout=5.0)
        except Exception as exc:
            logger.warning(
                "Skipping mx.clear_cache(): sibling MLX executor drain failed or timed out: %s",
                exc,
            )
            return False
    _sync_and_clear_cache(local_stream)
    return True


def clear_thread_streams() -> None:
    """Release every MLX stream owned by the current worker thread.

    MLX keeps a per-thread stream registry. Synchronizing and clearing the
    buffer cache does not remove those entries, so a worker that touched MLX
    must call ``mx.clear_streams()`` immediately before it exits.
    """
    if mx is None:
        return
    # A ThreadPoolExecutor starts lazily. If this is the worker's first task,
    # no default stream exists yet and there is nothing to synchronize.
    with suppress(RuntimeError):
        mx.synchronize()
    mx.clear_streams()


def _sync_and_clear_cache(stream=None):
    """Synchronize in-flight GPU work before clearing the Metal buffer cache.

    Without synchronization, mx.clear_cache() can release Metal buffers that
    are still referenced by in-flight command buffers submitted via
    mx.async_eval(). This causes the GPU driver to hit a
    'completeMemory() prepare count underflow' kernel panic on M4 hardware
    (and SIGSEGV/SIGABRT on M3).

    Held under _mx_buffer_access_lock so the async store-cache worker cannot
    observe a half-reclaimed Metal buffer pool while it is in the middle of
    reading tensor bytes via the Python buffer protocol (#1106).

    See: https://github.com/jundot/omlx/issues/300, #888, #1106
    """
    if mx is None:
        return
    with _mx_buffer_access_lock:
        # The engine stream may not have in-flight work on the current thread
        # (for example, during teardown before that thread submits work). On
        # some MLX builds mx.synchronize raises "There is no Stream(gpu, 0) in
        # current thread" in that case; swallow it since there is nothing to
        # drain. Any other error is a failed command buffer, and MLX clears it
        # on raise, so swallowing it would hide the discarded results.
        target = stream if stream is not None else _default_generation_stream
        if target is not None:
            try:
                mx.synchronize(target)
            except RuntimeError as exc:
                exit_if_gpu_submissions_ignored(exc)
                if "no Stream" not in str(exc):
                    raise
        try:
            mx.synchronize()  # default stream
            mx.clear_cache()
        except RuntimeError as exc:
            exit_if_gpu_submissions_ignored(exc)
            raise


# The kernel footprint keeps charging freed Metal buffers until the driver
# finishes releasing them: 0.1-0.3s on macOS 27, over 1s on some macOS 26
# builds. MLX releases buffers on mx.clear_cache, when a pool trim makes room
# under its memory limit, and on free past the cache limit, so the lag is
# measured instead of tracked per release: the graphics footprint above MLX's
# own bytes, less the settled level of other Metal memory.
_RESIDUAL_WINDOW_S = 10.0
_FRESH_RESULT_S = 2.0
_residuals: deque[tuple[float, int]] = deque()
_last_unreleased: tuple[float, int] = (0.0, 0)
_residual_lock = threading.Lock()
_torch_mps_bytes = 0
_v41_metal_bytes = 0
_v41_metal_buffers: dict[str, int] = {}


def record_torch_mps_bytes(value: int) -> None:
    """Record the bytes PyTorch MPS tensors hold, sampled on the PyTorch
    thread, so :func:`unreleased_graphics_bytes` counts them as live."""
    global _torch_mps_bytes
    _torch_mps_bytes = value


def record_v41_metal_bytes(tag: str, nbytes: int) -> None:
    """Register or update live native DeepSeek-V4.1 Metal 4.1 bytes under ``tag``.

    Pass ``nbytes <= 0`` to unregister a released arena/slab. Keeps
    :func:`unreleased_graphics_bytes` accurate when native Metal 4.1 residency
    slabs coexist with MLX allocations.
    """
    global _v41_metal_bytes
    size = max(0, int(nbytes))
    with _residual_lock:
        if size == 0:
            _v41_metal_buffers.pop(tag, None)
        else:
            _v41_metal_buffers[tag] = size
        _v41_metal_bytes = sum(_v41_metal_buffers.values())


def get_v41_metal_bytes() -> int:
    """Return total registered live native DeepSeek-V4.1 Metal 4.1 bytes."""
    with _residual_lock:
        return _v41_metal_bytes


def unreleased_graphics_bytes(mlx_bytes: int, *, fresh: bool = True) -> int:
    """Freed Metal bytes the kernel footprint still charges.

    ``mlx_bytes`` is MLX active + pool, which drops the moment MLX releases a
    buffer; the last recorded PyTorch MPS tensor bytes and registered native
    v41 Metal 4.1 bytes count as live too. The recent minimum of graphics
    footprint minus all three is other Metal memory; anything above it is
    pending driver release.

    ``fresh=False`` marks a cached, possibly stale MLX sample (the enforcer
    thread must not call MLX): it reuses the last fresh result instead of
    deriving one from mismatched readings.
    """
    global _last_unreleased
    now = time.monotonic()
    if not fresh:
        with _residual_lock:
            at, value = _last_unreleased
        return value if now - at <= _FRESH_RESULT_S else 0
    graphics = get_graphics_footprint()
    if graphics <= 0:
        return 0
    with _residual_lock:
        v41_live = _v41_metal_bytes
        residual = graphics - max(0, int(mlx_bytes)) - _torch_mps_bytes - v41_live
        _residuals.append((now, residual))
        while _residuals and now - _residuals[0][0] > _RESIDUAL_WINDOW_S:
            _residuals.popleft()
        settled = max(0, min(value for _, value in _residuals))
        unreleased = max(0, residual - settled)
        _last_unreleased = (now, unreleased)
    return unreleased


# Per-owner MLX memory limits requested by in-flight prefill chunks. MLX's
# limit is process-wide, so the tightest request wins and the original limit
# returns when no chunk holds one.
_limit_lock = threading.Lock()
_chunk_memory_limits: dict[int, int] = {}
_default_memory_limit: int | None = None


def set_chunk_memory_limit(owner: int, limit: int | None) -> None:
    """Apply or drop one owner's MLX memory limit.

    Above the limit, MLX stops encoding ahead of the GPU until in-flight
    command buffers retire and free their intermediates, and it trims the
    buffer pool before growing it. It never refuses an allocation, so this
    bounds a lazy prefill graph's peak without failing the chunk.
    """
    global _default_memory_limit
    if mx is None:
        return
    with _limit_lock:
        if limit is None:
            if _chunk_memory_limits.pop(owner, None) is None:
                return
        else:
            _chunk_memory_limits[owner] = max(1, int(limit))
        if _chunk_memory_limits:
            effective = min(_chunk_memory_limits.values())
            previous = mx.set_memory_limit(effective)
            if _default_memory_limit is None:
                _default_memory_limit = previous
        elif _default_memory_limit is not None:
            mx.set_memory_limit(_default_memory_limit)
            _default_memory_limit = None
