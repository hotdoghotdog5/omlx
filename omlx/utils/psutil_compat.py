# SPDX-License-Identifier: Apache-2.0
"""Small psutil-compatible memory helpers for macOS VM stat churn.

Unified NP-10 ``rev5`` ``host_statistics64`` contract (zero fork, zero dirty-anon lie):
  avail_clean = ((free_count - speculative_count)
                 + max(0, external_page_count - secluded_count)
                 + purgeable_pageable_count) * page_size
  with companion guards: comp <= 16 GiB, comp_delta <= 2 GiB, swapouts_delta == 0.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import re
import struct
import subprocess
import sys
import time
from collections import namedtuple
from typing import Any

logger = logging.getLogger(__name__)

_HOST_VM_INFO64 = 4
_HOST_INFO64_MAX_COUNT = 256
_VM_STATS_MIN_COUNT = 4
# Exact uint32 (natural_t) element indices into struct vm_statistics64 (MacOSX27.2.sdk,
# 416 B = 104 natural_t). 64-bit fields occupy [idx, idx+1] in little-endian order.
_VM_PAGEOUTS_U64_INDEX = 10          # byte offset 40 (uint64_t)
_VM_PURGEABLE_INDEX = 22             # byte offset 88 (natural_t)
_VM_SPECULATIVE_INDEX = 23           # byte offset 92 (natural_t)
_VM_SWAPOUTS_U64_INDEX = 30          # byte offset 120 (uint64_t)
_VM_COMPRESSOR_INDEX = 32            # byte offset 128 (natural_t)
_VM_EXTERNAL_INDEX = 34              # byte offset 136 (natural_t)
_VM_INTERNAL_INDEX = 35              # byte offset 140 (natural_t)
_VM_SECLUDED_U64_INDEX = 76          # byte offset 304 (uint64_t, count >= 78)
_VM_ACTIVE_INTERNAL_U64_INDEX = 78   # byte offset 312 (uint64_t, count >= 80)
_VM_INACTIVE_INTERNAL_U64_INDEX = 80 # byte offset 320 (uint64_t, count >= 82)
_VM_ACTIVE_EXTERNAL_U64_INDEX = 82   # byte offset 328 (uint64_t, count >= 84)
_VM_INACTIVE_EXTERNAL_U64_INDEX = 84 # byte offset 336 (uint64_t, count >= 86)
_VM_PURGEABLE_PAGEABLE_U64_INDEX = 86 # byte offset 344 (uint64_t, count >= 88)
_VM_PURGEABLE_WIRED_U64_INDEX = 88   # byte offset 352 (uint64_t, count >= 90)
# HOST_VM_INFO64 SDK 27.2 counts: REV5=70, COUNT/REV6=104 (416 B / 4 B = 104 natural_t).
HOST_VM_INFO64_REV5_COUNT = 70
HOST_VM_INFO64_REV6_COUNT = 104
HOST_VM_INFO64_REV6_BYTES = HOST_VM_INFO64_REV6_COUNT * 4
_COMPRESSOR_ABS_LIMIT_BYTES = 16 * (1 << 30)
_COMPRESSOR_DELTA_LIMIT_BYTES = 2 * (1 << 30)
_HOST_INFO64_REV5_COUNT = 104
_HOST_INFO64_REV2_COUNT = 40
_HOST_INFO64_INITIAL_COUNT = _HOST_INFO64_REV5_COUNT
_VM_STATS64_REV6_STRUCT = struct.Struct("<4I24xQ40x2I16x2QI4x2IQ152xQ32xQ64x")
if _VM_STATS64_REV6_STRUCT.size != HOST_VM_INFO64_REV6_COUNT * 4:
    raise RuntimeError(
        f"_VM_STATS64_REV6_STRUCT size mismatch: {_VM_STATS64_REV6_STRUCT.size} != 416"
    )
_VM_STATS64_HEAD_STRUCT = struct.Struct("<4I")
_MIG_ARRAY_TOO_LARGE = -307
_VM_PAGE_SIZE = 16384
_SYSCTL = "/usr/sbin/sysctl"
_VM_STAT = "/usr/bin/vm_stat"
_SLOW_FALLBACK_TTL_S = 1.0
_GIB = 1 << 30
_FALLBACK_WIRED_LIMIT_BYTES = 480 * _GIB

svmem = namedtuple(
    "svmem",
    ["total", "available", "percent", "used", "free", "active", "inactive", "wired"],
)

_cached_total_memory: int | None = None
_cached_slow_virtual_memory: Any | None = None
_cached_slow_virtual_memory_at = 0.0

if sys.platform == "darwin":
    try:
        _libc = ctypes.CDLL(ctypes.util.find_library("c"))
        _libc.mach_host_self.restype = ctypes.c_uint
        _MACH_HOST = _libc.mach_host_self()
        _ps = ctypes.c_uint(0)
        _libc.host_page_size(_MACH_HOST, ctypes.byref(_ps))
        if _ps.value > 0:
            _VM_PAGE_SIZE = int(_ps.value)
    except Exception:  # noqa: BLE001
        _libc = None
        _MACH_HOST = None
else:
    _libc = None
    _MACH_HOST = None


def _read_u64_le(stats: Any, lo_idx: int) -> int:
    lo = int(stats[lo_idx]) & 0xFFFFFFFF
    hi = int(stats[lo_idx + 1]) & 0xFFFFFFFF
    return lo | (hi << 32)


def _sysctlbyname_u64(name: str) -> int | None:
    """Fork-free ctypes sysctlbyname reader for 64-bit integer sysctls on macOS."""
    if _libc is None:
        return None
    try:
        val = ctypes.c_uint64(0)
        sz = ctypes.c_size_t(ctypes.sizeof(val))
        rc = _libc.sysctlbyname(
            name.encode("utf-8"),
            ctypes.byref(val),
            ctypes.byref(sz),
            None,
            ctypes.c_size_t(0),
        )
        if rc == 0 and sz.value in (4, 8):
            if sz.value == 4:
                return int(val.value & 0xFFFFFFFF)
            return int(val.value)
    except (OSError, ValueError, TypeError, AttributeError, ctypes.ArgumentError):
        return None
    return None


def query_iogpu_wired_limit_bytes(fallback_bytes: int = _FALLBACK_WIRED_LIMIT_BYTES) -> int:
    """Query live `iogpu.wired_limit_mb` via fork-free sysctlbyname (fallback 480 GiB)."""
    if sys.platform == "darwin":
        mb = _sysctlbyname_u64("iogpu.wired_limit_mb")
        if mb is not None and mb > 0:
            return int(mb) * (1 << 20)
    return int(fallback_bytes)


def get_total_memory() -> int:
    """Return total physical memory in bytes."""
    global _cached_total_memory

    if _cached_total_memory is not None:
        return _cached_total_memory

    if sys.platform == "darwin":
        mem = _sysctlbyname_u64("hw.memsize")
        if mem is not None and mem > 0:
            _cached_total_memory = mem
            return mem

    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = int(pages) * int(page_size)
        if total > 0:
            _cached_total_memory = total
            return total
    except (AttributeError, ValueError, OSError):
        pass

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output([_SYSCTL, "-n", "hw.memsize"], text=True)
            total = int(out.strip())
            if total > 0:
                _cached_total_memory = total
                return total
        except (subprocess.SubprocessError, ValueError, OSError):
            pass

    try:
        import psutil  # type: ignore

        total = int(psutil.virtual_memory().total)
        if total > 0:
            _cached_total_memory = total
            return total
    except Exception as exc:  # noqa: BLE001
        logger.debug("psutil total memory fallback failed: %s", exc)

    return 0


def compute_available_clean_bytes(stats: dict[str, int]) -> int:
    """Canonical NP-10 rev5 available clean memory formula (zero dirty-anon lie, zero double-count):

      avail_clean = ((free - spec) + max(0, external - secluded) + purgeable_pageable) * page_size

    All values in `stats` are already scaled in bytes.
    Strictly EXCLUDES dirty `inactive_internal` anonymous pages (including idle NP-9 SA+SAM epochs).
    When `free_excludes_speculative` is truthy (e.g., `vm_stat` text fallback where `Pages free`
    already excludes `Pages speculative`), speculative is not subtracted a second time.
    """
    free_b = max(0, int(stats.get("free", 0) or 0))
    spec_b = max(0, int(stats.get("speculative", 0) or 0))
    if stats.get("free_excludes_speculative"):
        free_only = free_b
    else:
        free_only = max(0, free_b - spec_b)
    ext_b = max(0, int(stats.get("external", 0) or 0))
    secluded_b = max(0, int(stats.get("secluded", 0) or 0))
    reclaimable_ext = max(0, ext_b - secluded_b)
    if "purgeable_pageable" in stats:
        reclaimable_purge = max(0, int(stats["purgeable_pageable"] or 0))
    else:
        reclaimable_purge = max(0, int(stats.get("purgeable", 0) or 0))
    return free_only + reclaimable_ext + reclaimable_purge


def get_macos_vm_stats() -> dict[str, int] | None:
    """Return fork-free macOS vm_statistics64 rev5 (count=104) page counters in bytes.

    Uses unsigned 32-bit `ctypes.c_uint32` buffer (eliminating signed `c_int` wrap) and
    automatically adapts to older kernel revisions when fewer counters are returned.
    """
    if _libc is None or _MACH_HOST is None:
        return None
    try:
        stats = (ctypes.c_uint32 * _HOST_INFO64_MAX_COUNT)()
        count = ctypes.c_uint(_HOST_INFO64_INITIAL_COUNT)
        rc = _libc.host_statistics64(
            _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
        )
        if rc == _MIG_ARRAY_TOO_LARGE:
            required_count = int(count.value)
            if not (_VM_STATS_MIN_COUNT <= required_count <= _HOST_INFO64_MAX_COUNT):
                return None
            count = ctypes.c_uint(required_count)
            rc = _libc.host_statistics64(
                _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
            )
        elif rc != 0 and _HOST_INFO64_INITIAL_COUNT > _HOST_INFO64_REV2_COUNT:
            # Graceful fallback for older macOS kernels that reject rev5 count > 40.
            count = ctypes.c_uint(_HOST_INFO64_REV2_COUNT)
            rc = _libc.host_statistics64(
                _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
            )
        if rc != 0 or count.value < _VM_STATS_MIN_COUNT:
            return None

        n_words = int(count.value)
        ps = _VM_PAGE_SIZE
        result: dict[str, int] = {
            "free": (int(stats[0]) & 0xFFFFFFFF) * ps,
            "active": (int(stats[1]) & 0xFFFFFFFF) * ps,
            "inactive": (int(stats[2]) & 0xFFFFFFFF) * ps,
            "wired": (int(stats[3]) & 0xFFFFFFFF) * ps,
            "host_info64_count": n_words,
            "page_size": ps,
        }
        if n_words > _VM_PAGEOUTS_U64_INDEX + 1:
            result["pageouts"] = _read_u64_le(stats, _VM_PAGEOUTS_U64_INDEX)
        if n_words > _VM_PURGEABLE_INDEX:
            result["purgeable"] = (int(stats[_VM_PURGEABLE_INDEX]) & 0xFFFFFFFF) * ps
        if n_words > _VM_SPECULATIVE_INDEX:
            result["speculative"] = (int(stats[_VM_SPECULATIVE_INDEX]) & 0xFFFFFFFF) * ps
        if n_words > _VM_SWAPOUTS_U64_INDEX + 1:
            result["swapouts"] = _read_u64_le(stats, _VM_SWAPOUTS_U64_INDEX)
        if n_words > _VM_COMPRESSOR_INDEX:
            result["compressed"] = (int(stats[_VM_COMPRESSOR_INDEX]) & 0xFFFFFFFF) * ps
        if n_words > _VM_EXTERNAL_INDEX:
            result["external"] = (int(stats[_VM_EXTERNAL_INDEX]) & 0xFFFFFFFF) * ps
        if n_words > _VM_INTERNAL_INDEX:
            result["internal"] = (int(stats[_VM_INTERNAL_INDEX]) & 0xFFFFFFFF) * ps
        if n_words > _VM_SECLUDED_U64_INDEX + 1:
            result["secluded"] = _read_u64_le(stats, _VM_SECLUDED_U64_INDEX) * ps
        if n_words > _VM_ACTIVE_INTERNAL_U64_INDEX + 1:
            result["active_internal"] = _read_u64_le(stats, _VM_ACTIVE_INTERNAL_U64_INDEX) * ps
        if n_words > _VM_INACTIVE_INTERNAL_U64_INDEX + 1:
            result["inactive_internal"] = _read_u64_le(stats, _VM_INACTIVE_INTERNAL_U64_INDEX) * ps
        if n_words > _VM_ACTIVE_EXTERNAL_U64_INDEX + 1:
            result["active_external"] = _read_u64_le(stats, _VM_ACTIVE_EXTERNAL_U64_INDEX) * ps
        if n_words > _VM_INACTIVE_EXTERNAL_U64_INDEX + 1:
            result["inactive_external"] = _read_u64_le(stats, _VM_INACTIVE_EXTERNAL_U64_INDEX) * ps
        if n_words > _VM_PURGEABLE_PAGEABLE_U64_INDEX + 1:
            result["purgeable_pageable"] = _read_u64_le(stats, _VM_PURGEABLE_PAGEABLE_U64_INDEX) * ps
        if n_words > _VM_PURGEABLE_WIRED_U64_INDEX + 1:
            result["purgeable_wired"] = _read_u64_le(stats, _VM_PURGEABLE_WIRED_U64_INDEX) * ps
        result["available_clean"] = compute_available_clean_bytes(result)
        return result
    except Exception:  # noqa: BLE001
        return None


def _build_svmem(stats: dict[str, int], total: int | None = None) -> Any:
    free = max(0, int(stats.get("free", 0) or 0))
    active = max(0, int(stats.get("active", 0) or 0))
    inactive = max(0, int(stats.get("inactive", 0) or 0))
    wired = max(0, int(stats.get("wired", 0) or 0))
    available = compute_available_clean_bytes(stats)
    total_bytes = int(total or get_total_memory() or 0)
    if total_bytes <= 0:
        total_bytes = max(available + active + wired, free + active + inactive + wired)
    used = max(0, total_bytes - available)
    percent = (used / total_bytes * 100.0) if total_bytes > 0 else 0.0
    return svmem(
        total=total_bytes,
        available=available,
        percent=percent,
        used=used,
        free=free,
        active=active,
        inactive=inactive,
        wired=wired,
    )


def _parse_vm_stat_output(output: str) -> dict[str, int] | None:
    page_size = _VM_PAGE_SIZE
    first_line = output.splitlines()[0] if output else ""
    match = re.search(r"page size of (\d+) bytes", first_line)
    if match is not None:
        page_size = int(match.group(1))

    pages: dict[str, int] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        value = raw_value.strip().rstrip(".").replace(" ", "")
        if not value.isdigit():
            continue
        pages[key.strip()] = int(value)

    if not pages:
        return None
    result = {
        "free": pages.get("Pages free", 0) * page_size,
        "free_excludes_speculative": 1,
        "active": pages.get("Pages active", 0) * page_size,
        "inactive": pages.get("Pages inactive", 0) * page_size,
        "wired": pages.get("Pages wired down", 0) * page_size,
        "speculative": pages.get("Pages speculative", 0) * page_size,
        "external": pages.get("File-backed pages", 0) * page_size,
        "purgeable": pages.get("Pages purgeable", 0) * page_size,
        "compressed": pages.get("Pages occupied by compressor", 0) * page_size,
        "pageouts": pages.get("Pageouts", 0),
        "swapouts": pages.get("Swapouts", 0),
        "page_size": page_size,
    }
    result["available_clean"] = compute_available_clean_bytes(result)
    return result


def _virtual_memory_from_vm_stat_cached() -> Any | None:
    global _cached_slow_virtual_memory, _cached_slow_virtual_memory_at

    now = time.monotonic()
    if (
        _cached_slow_virtual_memory is not None
        and now - _cached_slow_virtual_memory_at < _SLOW_FALLBACK_TTL_S
    ):
        return _cached_slow_virtual_memory

    try:
        out = subprocess.check_output([_VM_STAT], text=True)
    except (subprocess.SubprocessError, OSError) as exc:
        logger.debug("vm_stat fallback failed: %s", exc)
        return None

    stats = _parse_vm_stat_output(out)
    if stats is None:
        return None

    vm = _build_svmem(stats)
    _cached_slow_virtual_memory = vm
    _cached_slow_virtual_memory_at = now
    return vm


def available_memory_bytes(*, allow_slow_fallback: bool = True) -> int | None:
    """Single unified NP-10 rev5 available clean RAM query in bytes (fail-closed -> None)."""
    if sys.platform == "darwin":
        stats = get_macos_vm_stats()
        if stats is not None:
            return int(stats["available_clean"])
        if allow_slow_fallback:
            vm = _virtual_memory_from_vm_stat_cached()
            if vm is not None:
                return int(vm.available)
        return None
    try:
        import importlib

        psutil_mod = importlib.import_module("psutil")
        return int(psutil_mod.virtual_memory().available)
    except (ImportError, OSError, ValueError, TypeError, AttributeError):
        return None


def _call_host_statistics64() -> tuple[bytes, int] | None:
    if _libc is None or _MACH_HOST is None:
        return None
    stats = (ctypes.c_int * _HOST_INFO64_MAX_COUNT)()
    count = ctypes.c_uint(HOST_VM_INFO64_REV6_COUNT)
    rc = _libc.host_statistics64(
        _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
    )
    if rc == _MIG_ARRAY_TOO_LARGE:
        required_count = int(count.value)
        if not (_VM_STATS_MIN_COUNT <= required_count <= _HOST_INFO64_MAX_COUNT):
            return None
        count = ctypes.c_uint(required_count)
        rc = _libc.host_statistics64(
            _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
        )
    if rc != 0 or count.value < _VM_STATS_MIN_COUNT:
        return None
    return ctypes.string_at(stats, int(count.value) * 4), int(count.value)


def get_macos_vm_stats_rev6() -> dict[str, int] | None:
    """Return full HOST_VM_INFO64_REV6_COUNT (104) snapshot via ``struct.Struct.unpack_from``.

    Computes exact double-count-free ``avail_clean``:
        ((free - spec) + max(0, external - secluded) + purgeable_pageable) * page_size
    """
    try:
        raw = _call_host_statistics64()
        if raw is None:
            return None
        buf, count_val = raw
        if count_val < HOST_VM_INFO64_REV6_COUNT or len(buf) < _VM_STATS64_REV6_STRUCT.size:
            return None
        (
            free_p,
            active_p,
            inactive_p,
            wired_p,
            pageouts_c,
            purgeable_p,
            spec_p,
            swapins_c,
            swapouts_c,
            comp_p,
            ext_p,
            int_p,
            uncomp_in_comp_p,
            secluded_p,
            purgeable_pg_p,
        ) = _VM_STATS64_REV6_STRUCT.unpack_from(buf, 0)
        ps = _VM_PAGE_SIZE
        free_only_p = max(0, free_p - spec_p)
        ext_clean_p = max(0, ext_p - secluded_p)
        avail_clean_bytes = (free_only_p + ext_clean_p + purgeable_pg_p) * ps
        return {
            "count": count_val,
            "page_size": ps,
            "free": free_p * ps,
            "free_only": free_only_p * ps,
            "active": active_p * ps,
            "inactive": inactive_p * ps,
            "wired": wired_p * ps,
            "speculative": spec_p * ps,
            "purgeable": purgeable_p * ps,
            "compressed": comp_p * ps,
            "external": ext_p * ps,
            "internal": int_p * ps,
            "secluded": secluded_p * ps,
            "purgeable_pageable": purgeable_pg_p * ps,
            "uncomp_in_comp": uncomp_in_comp_p * ps,
            "pageouts": pageouts_c,
            "swapins": swapins_c,
            "swapouts": swapouts_c,
            "avail_clean": avail_clean_bytes,
        }
    except (OSError, struct.error, ValueError, TypeError, ctypes.ArgumentError) as exc:
        logger.debug("get_macos_vm_stats_rev6 failed: %s", exc)
        return None


def check_compressor_watchdog(
    stats: dict[str, int] | None = None,
    baseline_compressed_bytes: int = 0,
    *,
    abs_limit_bytes: int = _COMPRESSOR_ABS_LIMIT_BYTES,
    delta_limit_bytes: int = _COMPRESSOR_DELTA_LIMIT_BYTES,
    prev_swapouts: int | None = None,
) -> dict[str, Any]:
    """Verify macOS VM compressor ceiling (<= 16 GiB), delta (<= 2 GiB), and swapouts delta (== 0)."""
    snap = (
        stats
        if stats is not None
        else (get_macos_vm_stats_rev6() or get_macos_vm_stats())
    )
    if snap is None:
        return {
            "ok": True,
            "abs_ok": True,
            "delta_ok": True,
            "swapouts_ok": True,
            "compressed_bytes": 0,
            "comp_delta_bytes": 0,
            "purgeable_pageable_bytes": 0,
            "purgeable_wired_bytes": 0,
            "swapouts": 0,
            "swapouts_delta": 0,
        }
    comp_b = max(0, int(snap.get("compressed", 0) or 0))
    base_b = max(0, int(baseline_compressed_bytes or 0))
    comp_delta = max(0, comp_b - base_b)
    swapouts = max(0, int(snap.get("swapouts", 0) or 0))
    swapouts_delta = (
        0 if prev_swapouts is None else max(0, swapouts - int(prev_swapouts))
    )
    abs_ok = comp_b <= int(abs_limit_bytes)
    delta_ok = comp_delta <= int(delta_limit_bytes)
    swapouts_ok = swapouts_delta == 0
    return {
        "ok": bool(abs_ok and delta_ok and swapouts_ok),
        "abs_ok": abs_ok,
        "delta_ok": delta_ok,
        "swapouts_ok": swapouts_ok,
        "compressed_bytes": comp_b,
        "comp_delta_bytes": comp_delta,
        "purgeable_pageable_bytes": max(
            0, int(snap.get("purgeable_pageable", 0) or 0)
        ),
        "purgeable_wired_bytes": max(0, int(snap.get("purgeable_wired", 0) or 0)),
        "swapouts": swapouts,
        "swapouts_delta": swapouts_delta,
    }


def virtual_memory(*, allow_slow_fallback: bool = True) -> Any:
    """Return a psutil-like virtual memory snapshot using the unified NP-10 rev5 contract."""
    if sys.platform == "darwin":
        stats = get_macos_vm_stats()
        if stats is not None:
            return _build_svmem(stats)
        if allow_slow_fallback:
            vm = _virtual_memory_from_vm_stat_cached()
            if vm is not None:
                return vm
        raise RuntimeError("macOS VM statistics unavailable")

    import psutil  # type: ignore

    return psutil.virtual_memory()
