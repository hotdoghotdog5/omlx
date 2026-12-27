# SPDX-License-Identifier: MIT
"""UP7-P12 WallRing Python facade.

Loads the native C++20/nanobind 3.1.0 ``omlx_wall_ring`` extension when built,
and falls back cleanly to a thread-safe pure-Python separated-ring backend so
Linux CPU CI and uncompiled developer checkouts remain 100% functional.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import struct
import sysconfig
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

# Canonical 10 serving stages + auxiliary OS/GC/residency/pressure stages.
STAGE_TCP_RX = 0
STAGE_HTTP_PARSE = 1
STAGE_TOKENIZE = 2
STAGE_ADMIT = 3
STAGE_SCHED_QUEUE = 4
STAGE_PREFILL_SUBMIT = 5
STAGE_GPU_SUBMIT = 6
STAGE_GPU_FEEDBACK = 7
STAGE_DECODE_SAMPLE = 8
STAGE_SSE_TX = 9
STAGE_GC_EVENT = 10
STAGE_LOCK_WAIT = 11
STAGE_RESIDENCY = 12
STAGE_MEM_PRESSURE = 13

HOT_RING_EVENT_LOOP = 0
HOT_RING_MLX_EXECUTOR = 1
HOT_RING_FEEDBACK_QUEUE = 2
HOT_RING_MEM_PRESSURE = 3

_HOT_RING_COUNT = 4
_AUX_RING_COUNT = 12
_MAX_POOL_RINGS = 32
_HOT_RING_CAP = 16384
_AUX_RING_CAP = 4096
_SLOT_BYTES = 72
_ATTR_SLOT_COUNT = 4096

_TRACE_HEADER_STRUCT = struct.Struct("<8sIIIIQQQQQQ")
_TRACE_EVENT_STRUCT = struct.Struct("<QQQIIIHHBBBBIQQ")
_TRACE_ATTR_STRUCT = struct.Struct("<QQQIIIIQQ")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SEARCH_DIRS = (
    _REPO_ROOT / "build",
    _REPO_ROOT / "omlx" / "native" / "wall_ring",
)


def _find_native_binary() -> Path | None:
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    target = f"omlx_wall_ring{suffix}"
    for directory in _SEARCH_DIRS:
        cand = directory / target
        if cand.is_file():
            return cand
    return None


def _load_native() -> ModuleType | None:
    if os.environ.get("OMLX_WALL_RING_FORCE_PYTHON", "").strip() in ("1", "true", "yes"):
        return None
    bin_path = _find_native_binary()
    if bin_path is None:
        return None
    loader = importlib.machinery.ExtensionFileLoader("omlx_wall_ring", str(bin_path))
    spec = importlib.util.spec_from_loader("omlx_wall_ring", loader)
    if spec is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class _FallbackWallRing:
    """Thread-safe pure-Python fallback mirroring the native 72 B WallRing contract."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        hot_rings: list[deque[dict[str, Any]]] = [
            deque(maxlen=_HOT_RING_CAP) for _ in range(_HOT_RING_COUNT)
        ]
        aux_rings: list[deque[dict[str, Any]]] = [
            deque(maxlen=_AUX_RING_CAP) for _ in range(_AUX_RING_COUNT)
        ]
        self._rings: list[deque[dict[str, Any]]] = hot_rings + aux_rings
        self._ring_in_use = [False] * len(self._rings)
        self._ring_heads = [0] * len(self._rings)
        self._attrs: list[dict[str, Any] | None] = [None] * _ATTR_SLOT_COUNT
        self._attr_gens = [0] * _ATTR_SLOT_COUNT
        self._wrap_drops = 0
        self._overflow_leases = 0
        self._total_recorded = 0
        self._tls = threading.local()

    def timebase_info(self) -> dict[str, int]:
        return {"numer": 1, "denom": 1}

    def ticks_to_ns(self, ticks: int) -> int:
        return int(ticks)

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def acquire_pool_ring(self, preferred_idx: int = _HOT_RING_COUNT) -> int:
        with self._lock:
            pool_len = len(self._rings) - _HOT_RING_COUNT
            pref = max(0, preferred_idx - _HOT_RING_COUNT) % pool_len
            for off in range(pool_len):
                idx = _HOT_RING_COUNT + ((pref + off) % pool_len)
                if not self._ring_in_use[idx]:
                    self._ring_in_use[idx] = True
                    return idx
            self._overflow_leases += 1
            return -1

    def release_pool_ring(self, ring_idx: int) -> None:
        with self._lock:
            if 0 <= ring_idx < len(self._ring_in_use):
                self._ring_in_use[ring_idx] = False

    def lease_thread_ring_id(self) -> int:
        idx = getattr(self._tls, "ring_idx", None)
        if isinstance(idx, int) and idx >= 0:
            return idx
        idx = self.acquire_pool_ring(_HOT_RING_COUNT)
        self._tls.ring_idx = idx
        return idx

    def record_event(
        self,
        ring_idx: int,
        stage_id: int,
        req_id: int = 0,
        step_seq: int = 0,
        span_ns: int = 0,
        aux0: int = 0,
        aux1: int = 0,
        batch_size: int = 0,
        width_r: int = 0,
        flags: int = 0,
        aux2: int = 0,
        extra_ns: int = 0,
        explicit_ts_ns: int = 0,
    ) -> bool:
        if not (0 <= ring_idx < len(self._rings)):
            return False
        ts_ns = int(explicit_ts_ns) if explicit_ts_ns else self.now_ns()
        with self._lock:
            seq = self._ring_heads[ring_idx]
            self._ring_heads[ring_idx] = seq + 1
            ring = self._rings[ring_idx]
            if ring.maxlen is not None and len(ring) >= ring.maxlen:
                self._wrap_drops += 1
            ring.append(
                {
                    "ts_ns": ts_ns,
                    "req_id": int(req_id),
                    "step_seq": int(step_seq),
                    "span_ns": int(span_ns) & 0xFFFFFFFF,
                    "aux0": int(aux0) & 0xFFFFFFFF,
                    "aux1": int(aux1) & 0xFFFFFFFF,
                    "batch_size": int(batch_size) & 0xFFFF,
                    "width_r": int(width_r) & 0xFFFF,
                    "stage_id": int(stage_id) & 0xFF,
                    "producer_id": int(ring_idx) & 0xFF,
                    "flags": int(flags) & 0xFF,
                    "aux2": int(aux2) & 0xFFFFFFFF,
                    "extra_ns": int(extra_ns),
                    "seq_tag": seq,
                }
            )
            self._total_recorded += 1
        return True

    def record_gpu_feedback(
        self,
        req_id: int,
        step_seq: int,
        gpu_start_s: float,
        gpu_end_s: float,
        commit_flags: int = 0,
    ) -> bool:
        if not (gpu_start_s > 0.0 and gpu_end_s >= gpu_start_s):
            return False
        start_ns = int(gpu_start_s * 1e9)
        delta_ns = int(min((gpu_end_s - gpu_start_s) * 1e9, float(0xFFFFFFFF)))
        return self.record_event(
            HOT_RING_FEEDBACK_QUEUE,
            STAGE_GPU_FEEDBACK,
            req_id=req_id,
            step_seq=step_seq,
            span_ns=delta_ns,
            aux0=commit_flags,
            flags=1,
            extra_ns=int((gpu_end_s - gpu_start_s) * 1e9),
            explicit_ts_ns=start_ns,
        )

    def set_request_attr(
        self,
        slot_idx: int,
        first_ts_ns: int,
        last_ts_ns: int,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        emitted_tokens: int = 0,
        flags: int = 0,
        model_tag_hash: int = 0,
    ) -> int:
        idx = int(slot_idx) & (_ATTR_SLOT_COUNT - 1)
        with self._lock:
            gen = (self._attr_gens[idx] + 1) & 0x000FFFFFFFFFFFFF
            self._attr_gens[idx] = gen
            handle = (gen << 12) | idx
            self._attrs[idx] = {
                "req_handle": handle,
                "first_ts_ns": int(first_ts_ns),
                "last_ts_ns": int(last_ts_ns),
                "prompt_tokens": int(prompt_tokens) & 0xFFFFFFFF,
                "cached_tokens": int(cached_tokens) & 0xFFFFFFFF,
                "emitted_tokens": int(emitted_tokens) & 0xFFFFFFFF,
                "flags": int(flags) & 0xFFFFFFFF,
                "model_tag_hash": int(model_tag_hash),
                "generation": gen,
            }
            return handle

    def read_request_attr(self, req_handle: int) -> dict[str, Any] | None:
        idx = int(req_handle) & (_ATTR_SLOT_COUNT - 1)
        gen = int(req_handle) >> 12
        with self._lock:
            slot = self._attrs[idx]
            if slot is None or slot["generation"] != gen or slot["req_handle"] != req_handle:
                return None
            return dict(slot)

    def release_request_attr(self, req_handle: int) -> bool:
        idx = int(req_handle) & (_ATTR_SLOT_COUNT - 1)
        gen = int(req_handle) >> 12
        with self._lock:
            slot = self._attrs[idx]
            if slot is None or slot["generation"] != gen:
                return False
            self._attrs[idx] = None
            self._attr_gens[idx] = (gen + 1) & 0x000FFFFFFFFFFFFF
            return True

    def snapshot_events(self, since_ns: int = 0, max_per_ring: int = 0) -> dict[str, Any]:
        with self._lock:
            events: list[dict[str, Any]] = []
            for ring in self._rings:
                items = list(ring)
                if max_per_ring > 0 and len(items) > max_per_ring:
                    items = items[-max_per_ring:]
                for ev in items:
                    if ev["ts_ns"] >= since_ns:
                        events.append(dict(ev))
            events.sort(key=lambda e: (e["ts_ns"], e["step_seq"]))
            attrs = [dict(a) for a in self._attrs if a is not None]
            return {
                "events": events,
                "attrs": attrs,
                "torn_skips": 0,
                "wrap_drops": self._wrap_drops,
            }

    def dump_omlxtrace(
        self, output_path: str, since_ns: int = 0, trigger_code: int = 0
    ) -> dict[str, Any]:
        if not output_path:
            return {"ok": False, "error": "empty output_path", "path": output_path}
        snap = self.snapshot_events(since_ns=since_ns, max_per_ring=0)
        tb = self.timebase_info()
        events = snap["events"]
        attrs = snap["attrs"]
        hdr = _TRACE_HEADER_STRUCT.pack(
            b"OMLXTRC1",
            1,
            int(trigger_code) & 0xFFFFFFFF,
            tb["numer"],
            tb["denom"],
            int(since_ns),
            self.now_ns(),
            len(events),
            len(attrs),
            int(snap["wrap_drops"]),
            int(snap["torn_skips"]),
        )
        chunks = [hdr]
        for ev in events:
            chunks.append(
                _TRACE_EVENT_STRUCT.pack(
                    ev["ts_ns"],
                    ev["req_id"],
                    ev["step_seq"],
                    ev["span_ns"],
                    ev["aux0"],
                    ev["aux1"],
                    ev["batch_size"],
                    ev["width_r"],
                    ev["stage_id"],
                    ev["producer_id"],
                    ev["flags"],
                    0,
                    ev["aux2"],
                    ev["extra_ns"],
                    ev["seq_tag"],
                )
            )
        for a in attrs:
            chunks.append(
                _TRACE_ATTR_STRUCT.pack(
                    a["req_handle"],
                    a["first_ts_ns"],
                    a["last_ts_ns"],
                    a["prompt_tokens"],
                    a["cached_tokens"],
                    a["emitted_tokens"],
                    a["flags"],
                    a["model_tag_hash"],
                    a["generation"],
                )
            )
        blob = b"".join(chunks)
        out_p = Path(output_path)
        tmp_p = out_p.with_name(f"{out_p.name}.tmp")
        tmp_p.write_bytes(blob)
        tmp_p.replace(out_p)
        return {
            "ok": True,
            "error": "",
            "path": str(out_p),
            "events_written": len(events),
            "attrs_written": len(attrs),
            "wrap_drops": snap["wrap_drops"],
            "torn_skips": snap["torn_skips"],
            "bytes_written": len(blob),
        }

    def start_memory_pressure_monitor(self, callback: Callable[[int], None]) -> bool:
        del callback
        return False

    def stop_memory_pressure_monitor(self) -> None:
        return None

    def memory_pressure_monitor_active(self) -> bool:
        return False

    def memory_stats(self) -> dict[str, int]:
        ring_bytes = (_HOT_RING_COUNT * _HOT_RING_CAP + _AUX_RING_COUNT * _AUX_RING_CAP) * _SLOT_BYTES
        attr_bytes = _ATTR_SLOT_COUNT * 128
        return {
            "hot_ring_count": _HOT_RING_COUNT,
            "aux_ring_count": _AUX_RING_COUNT,
            "max_pool_rings": _MAX_POOL_RINGS,
            "hot_ring_cap": _HOT_RING_CAP,
            "aux_ring_cap": _AUX_RING_CAP,
            "slot_bytes": _SLOT_BYTES,
            "ring_storage_bytes": ring_bytes,
            "attr_storage_bytes": attr_bytes,
            "total_storage_bytes": ring_bytes + attr_bytes,
            "overflow_pool_leases": self._overflow_leases,
            "total_events_recorded": self._total_recorded,
        }

    def reset_for_test(self) -> None:
        with self._lock:
            for ring in self._rings:
                ring.clear()
            self._ring_in_use = [False] * len(self._rings)
            self._ring_heads = [0] * len(self._rings)
            self._attrs = [None] * _ATTR_SLOT_COUNT
            self._attr_gens = [0] * _ATTR_SLOT_COUNT
            self._wrap_drops = 0
            self._overflow_leases = 0
            self._total_recorded = 0


_NATIVE_MOD: ModuleType | None = _load_native()
_FALLBACK = _FallbackWallRing()


def _backend() -> Any:
    return _NATIVE_MOD if _NATIVE_MOD is not None else _FALLBACK


def is_native() -> bool:
    return _NATIVE_MOD is not None


def timebase_info() -> dict[str, int]:
    return dict(_backend().timebase_info())


def ticks_to_ns(ticks: int) -> int:
    return int(_backend().ticks_to_ns(int(ticks)))


def now_ns() -> int:
    return int(_backend().now_ns())


def lease_thread_ring_id() -> int:
    return int(_backend().lease_thread_ring_id())


def acquire_pool_ring(preferred_idx: int = _HOT_RING_COUNT) -> int:
    return int(_backend().acquire_pool_ring(int(preferred_idx)))


def release_pool_ring(ring_idx: int) -> None:
    _backend().release_pool_ring(int(ring_idx))


def record_stage(
    stage_id: int,
    *,
    ring_idx: int = HOT_RING_EVENT_LOOP,
    req_id: int = 0,
    step_seq: int = 0,
    span_ns: int = 0,
    aux0: int = 0,
    aux1: int = 0,
    batch_size: int = 0,
    width_r: int = 0,
    flags: int = 0,
    aux2: int = 0,
    extra_ns: int = 0,
    explicit_ts_ns: int = 0,
) -> bool:
    return bool(
        _backend().record_event(
            int(ring_idx),
            int(stage_id),
            int(req_id),
            int(step_seq),
            int(span_ns),
            int(aux0),
            int(aux1),
            int(batch_size),
            int(width_r),
            int(flags),
            int(aux2),
            int(extra_ns),
            int(explicit_ts_ns),
        )
    )


def record_gpu_feedback(
    req_id: int,
    step_seq: int,
    gpu_start_s: float,
    gpu_end_s: float,
    commit_flags: int = 0,
) -> bool:
    return bool(
        _backend().record_gpu_feedback(
            int(req_id),
            int(step_seq),
            float(gpu_start_s),
            float(gpu_end_s),
            int(commit_flags),
        )
    )


def set_request_attr(
    slot_idx: int,
    first_ts_ns: int,
    last_ts_ns: int,
    *,
    prompt_tokens: int = 0,
    cached_tokens: int = 0,
    emitted_tokens: int = 0,
    flags: int = 0,
    model_tag_hash: int = 0,
) -> int:
    return int(
        _backend().set_request_attr(
            int(slot_idx),
            int(first_ts_ns),
            int(last_ts_ns),
            int(prompt_tokens),
            int(cached_tokens),
            int(emitted_tokens),
            int(flags),
            int(model_tag_hash),
        )
    )


def read_request_attr(req_handle: int) -> dict[str, Any] | None:
    res = _backend().read_request_attr(int(req_handle))
    return dict(res) if res is not None else None


def release_request_attr(req_handle: int) -> bool:
    return bool(_backend().release_request_attr(int(req_handle)))


def snapshot_events(since_ns: int = 0, max_per_ring: int = 0) -> dict[str, Any]:
    return dict(_backend().snapshot_events(int(since_ns), int(max_per_ring)))


def dump_omlxtrace(
    output_path: str | Path, since_ns: int = 0, trigger_code: int = 0
) -> dict[str, Any]:
    return dict(
        _backend().dump_omlxtrace(str(output_path), int(since_ns), int(trigger_code))
    )


def start_memory_pressure_monitor(callback: Callable[[int], None]) -> bool:
    return bool(_backend().start_memory_pressure_monitor(callback))


def stop_memory_pressure_monitor() -> None:
    _backend().stop_memory_pressure_monitor()


def memory_pressure_monitor_active() -> bool:
    return bool(_backend().memory_pressure_monitor_active())


def memory_stats() -> dict[str, int]:
    return dict(_backend().memory_stats())


def reset_for_test() -> None:
    _backend().reset_for_test()
