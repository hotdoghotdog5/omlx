#!/usr/bin/env python3
"""Live macOS Unified rev5 host_statistics64 Memory Watchdog for Safe 40L Validation.

Monitors fork-free macOS ``host_statistics64`` (``rev5``, ``count=104``) every 0.5 s
while executing a child command and cleanly aborts the entire child process group
(SIGTERM -> 3s grace -> unconditional SIGKILL) BEFORE macOS XNU can enter a 90-second
vm_compressor / watchdogd stall if ANY threshold is breached:
  - avail_clean = ((free - spec) + max(0, ext - secluded) + purgeable_pageable) * page_size
  - File-backed pages growth > --max-filebacked-growth-gib (default: 8.0 GiB)
  - Clean available RAM < --min-free-gib (default: 32.0 GiB)
  - Compressor delta growth > --max-compressor-gib (default: 2.0 GiB)
  - Compressor absolute RAM > --max-compressor-abs-gib (default: 16.0 GiB)
  - Swapouts delta > 0

Usage:
  python3 formal/silicon/vm_watchdog.py -- <command...>
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import math
import os
import re
import signal
import subprocess
import sys
import time

DEFAULT_PAGE_BYTES = 16384.0
GIB = 1024.0 ** 3
PAGE_SIZE_RE = re.compile(r"page size of (\d+) bytes", re.I)

_HOST_VM_INFO64 = 4
_HOST_INFO64_REV5_COUNT = 104
_HOST_INFO64_REV2_COUNT = 40
_HOST_INFO64_MAX_COUNT = 256
_MIG_ARRAY_TOO_LARGE = -307

_VM_PAGEOUTS_U64_INDEX = 10
_VM_PURGEABLE_INDEX = 22
_VM_SPECULATIVE_INDEX = 23
_VM_SWAPOUTS_U64_INDEX = 30
_VM_COMPRESSOR_INDEX = 32
_VM_EXTERNAL_INDEX = 34
_VM_SECLUDED_U64_INDEX = 76
_VM_PURGEABLE_PAGEABLE_U64_INDEX = 86

_libc: ctypes.CDLL | None = None
_MACH_HOST: int | None = None
_VM_PAGE_BYTES: float = DEFAULT_PAGE_BYTES

if sys.platform == "darwin":
    try:
        _cdll = ctypes.CDLL(ctypes.util.find_library("c") or "/usr/lib/libSystem.B.dylib")
        _cdll.mach_host_self.restype = ctypes.c_uint32
        _host = int(_cdll.mach_host_self())
        _ps = ctypes.c_uint32(0)
        _cdll.host_page_size(_host, ctypes.byref(_ps))
        _libc = _cdll
        _MACH_HOST = _host
        _VM_PAGE_BYTES = float(_ps.value) if _ps.value > 0 else DEFAULT_PAGE_BYTES
    except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError) as exc:
        sys.stderr.write(f"[vm_watchdog] failed to initialize host_statistics64 bindings: {exc}\n")
        _libc = None
        _MACH_HOST = None
        _VM_PAGE_BYTES = DEFAULT_PAGE_BYTES


class _WatchdogSignal(BaseException):
    def __init__(self, signum: int) -> None:
        super().__init__(f"received signal {signum}")
        self.signum = signum


def _read_u64_le(stats: ctypes.Array[ctypes.c_uint32], lo_idx: int) -> int:
    lo = int(stats[lo_idx]) & 0xFFFFFFFF
    hi = int(stats[lo_idx + 1]) & 0xFFFFFFFF
    return lo | (hi << 32)


def read_vm_gib_host_statistics64() -> dict[str, float] | None:
    """Fork-free macOS host_statistics64(rev5, count=104) reader matching psutil_compat/enforcer/exec.mm."""
    if _libc is None or _MACH_HOST is None:
        return None
    try:
        stats = (ctypes.c_uint32 * _HOST_INFO64_MAX_COUNT)()
        count = ctypes.c_uint32(_HOST_INFO64_REV5_COUNT)
        rc = _libc.host_statistics64(
            _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
        )
        if rc == _MIG_ARRAY_TOO_LARGE:
            req = int(count.value)
            if not (4 <= req <= _HOST_INFO64_MAX_COUNT):
                return None
            count = ctypes.c_uint32(req)
            rc = _libc.host_statistics64(
                _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
            )
        elif rc != 0:
            count = ctypes.c_uint32(_HOST_INFO64_REV2_COUNT)
            rc = _libc.host_statistics64(
                _MACH_HOST, _HOST_VM_INFO64, stats, ctypes.byref(count)
            )
        if rc != 0 or count.value < 35:
            return None

        n_words = int(count.value)
        ps = _VM_PAGE_BYTES
        free_incl_spec = int(stats[0]) & 0xFFFFFFFF
        wired_raw = int(stats[3]) & 0xFFFFFFFF
        pageouts = _read_u64_le(stats, _VM_PAGEOUTS_U64_INDEX)
        purgeable_raw = int(stats[_VM_PURGEABLE_INDEX]) & 0xFFFFFFFF
        spec_raw = int(stats[_VM_SPECULATIVE_INDEX]) & 0xFFFFFFFF
        swapouts = _read_u64_le(stats, _VM_SWAPOUTS_U64_INDEX)
        comp_raw = int(stats[_VM_COMPRESSOR_INDEX]) & 0xFFFFFFFF
        ext_raw = int(stats[_VM_EXTERNAL_INDEX]) & 0xFFFFFFFF
        secluded_raw = (
            _read_u64_le(stats, _VM_SECLUDED_U64_INDEX)
            if n_words > _VM_SECLUDED_U64_INDEX + 1
            else 0
        )
        purge_pageable_raw = (
            _read_u64_le(stats, _VM_PURGEABLE_PAGEABLE_U64_INDEX)
            if n_words > _VM_PURGEABLE_PAGEABLE_U64_INDEX + 1
            else purgeable_raw
        )

        free_only = max(0, free_incl_spec - spec_raw)
        reclaimable_ext = max(0, ext_raw - secluded_raw)
        reclaimable_clean = reclaimable_ext + purge_pageable_raw
        avail_pages = free_only + reclaimable_clean
        return {
            "free_gib": avail_pages * ps / GIB,
            "free_raw_gib": free_incl_spec * ps / GIB,
            "free_only_gib": free_only * ps / GIB,
            "reclaimable_gib": reclaimable_clean * ps / GIB,
            "wired_gib": wired_raw * ps / GIB,
            "filebacked_gib": ext_raw * ps / GIB,
            "secluded_gib": secluded_raw * ps / GIB,
            "purgeable_pageable_gib": purge_pageable_raw * ps / GIB,
            "compressor_gib": comp_raw * ps / GIB,
            "pageouts": float(pageouts),
            "swapouts": float(swapouts),
            "host_info64_count": float(n_words),
        }
    except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError) as exc:
        sys.stderr.write(f"[vm_watchdog] host_statistics64 read failed: {exc}\n")
        return None


def parse_vm_stat_text(out: str) -> dict[str, float]:
    page_bytes = DEFAULT_PAGE_BYTES
    raw: dict[str, int] = {}
    lines = out.splitlines()
    if lines:
        m = PAGE_SIZE_RE.search(lines[0])
        if m:
            page_bytes = float(int(m.group(1)))
    for line in lines:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip().rstrip(".")
        if v.isdigit():
            raw[k.strip()] = int(v)
    # Exact XNU partition identity matching host_statistics64 rev5:
    #   vm_stat "Pages free" already excludes speculative; "File-backed pages" is
    #   external_page_count; "Pages purgeable" is purgeable_count.
    free_raw = raw.get("Pages free", 0)
    spec_raw = raw.get("Pages speculative", 0)
    filebacked_raw = raw.get("File-backed pages", 0)
    purgeable_raw = raw.get("Pages purgeable", 0)
    reclaimable_clean = filebacked_raw + purgeable_raw
    avail_pages = free_raw + reclaimable_clean
    return {
        "free_gib": avail_pages * page_bytes / GIB,
        "free_raw_gib": (free_raw + spec_raw) * page_bytes / GIB,
        "free_only_gib": free_raw * page_bytes / GIB,
        "reclaimable_gib": reclaimable_clean * page_bytes / GIB,
        "wired_gib": raw.get("Pages wired down", 0) * page_bytes / GIB,
        "filebacked_gib": filebacked_raw * page_bytes / GIB,
        "compressor_gib": raw.get("Pages occupied by compressor", 0) * page_bytes / GIB,
        "pageouts": float(raw.get("Pageouts", 0)),
        "swapouts": float(raw.get("Swapouts", 0)),
    }


def read_vm_gib() -> dict[str, float]:
    """Read live VM stats fork-free via host_statistics64(rev5), falling back to vm_stat if unavailable."""
    snap = read_vm_gib_host_statistics64()
    if snap is not None:
        return snap
    """Read VM statistics using HOST_VM_INFO64_REV6_COUNT (104) first, vm_stat fallback."""
    try:
        from omlx.utils import proc_memory, psutil_compat

        rev6 = psutil_compat.get_macos_vm_stats_rev6()
        if rev6 is not None:
            sys_comp = proc_memory.get_system_compressor_bytes_used()
            if sys_comp <= 0:
                sys_comp = int(rev6.get("compressed", 0))
            return {
                "free_gib": float(rev6["avail_clean"]) / GIB,
                "free_raw_gib": float(rev6["free"]) / GIB,
                "free_only_gib": float(rev6["free_only"]) / GIB,
                "reclaimable_gib": (
                    float(max(0, rev6["external"] - rev6["secluded"]))
                    + float(rev6["purgeable_pageable"])
                )
                / GIB,
                "wired_gib": float(rev6["wired"]) / GIB,
                "filebacked_gib": float(rev6["external"]) / GIB,
                "compressor_gib": float(sys_comp) / GIB,
                "pageouts": float(rev6["pageouts"]),
                "swapouts": float(rev6["swapouts"]),
            }
    except ImportError:
        pass
    out = subprocess.check_output(["vm_stat"], text=True, timeout=5.0)
    return parse_vm_stat_text(out)


def check_vm_thresholds(
    base: dict[str, float],
    cur: dict[str, float],
    *,
    max_filebacked_growth_gib: float,
    min_free_gib: float,
    max_compressor_gib: float,
    max_compressor_abs_gib: float = 16.0,
) -> str | None:
    fb_delta = cur["filebacked_gib"] - base["filebacked_gib"]
    comp_delta = cur["compressor_gib"] - base["compressor_gib"]
    po_delta = int(cur.get("pageouts", 0.0) - base.get("pageouts", 0.0))
    so_delta = int(cur.get("swapouts", 0.0) - base.get("swapouts", 0.0))
    if not all(
        math.isfinite(x)
        for x in (fb_delta, cur["free_gib"], comp_delta, cur["compressor_gib"])
    ):
        return "non-finite VM telemetry (fail-closed)"
    if fb_delta > max_filebacked_growth_gib:
        return f"fileBacked grew {fb_delta:+.2f} GiB (> {max_filebacked_growth_gib:.1f} GiB)"
    if cur["free_gib"] < min_free_gib:
        return f"avail RAM dropped to {cur['free_gib']:.2f} GiB (< {min_free_gib:.1f} GiB)"
    if comp_delta > max_compressor_gib:
        return (
            f"vm_compressor grew {comp_delta:+.2f} GiB "
            f"(to {cur['compressor_gib']:.2f} GiB, > +{max_compressor_gib:.1f} GiB)"
        )
    if cur["compressor_gib"] > max_compressor_abs_gib:
        return (
            f"vm_compressor reached {cur['compressor_gib']:.2f} GiB "
            f"(> {max_compressor_abs_gib:.1f} GiB abs cap)"
        )
    if po_delta > 0:
        return f"pageouts grew by +{po_delta} (> 0)"
    if so_delta > 0:
        return f"swapouts grew by +{so_delta} (> 0)"
    return None


def _kill_group(pgid: int, proc: subprocess.Popen[bytes] | subprocess.Popen[str], grace_s: float = 3.0) -> None:
    """Terminate the entire child process group, ALWAYS escalating to SIGKILL so no grandchild survives."""
    old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
    old_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    old_hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGHUP, old_hup)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-filebacked-growth-gib", type=float, default=8.0)
    ap.add_argument("--min-free-gib", type=float, default=32.0)
    ap.add_argument("--max-compressor-gib", type=float, default=2.0)
    ap.add_argument("--max-compressor-abs-gib", type=float, default=16.0)
    ap.add_argument("--poll-sec", type=float, default=0.5)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.poll_sec <= 0.0:
        print(f"[vm-watchdog] ERROR: --poll-sec must be > 0, got {args.poll_sec}", file=sys.stderr)
        return 2
    if not math.isfinite(args.max_compressor_gib) or args.max_compressor_gib < 0.0:
        print(
            f"[vm-watchdog] ERROR: --max-compressor-gib must be finite and >= 0, got {args.max_compressor_gib}",
            file=sys.stderr,
        )
        return 2
    if not math.isfinite(args.max_compressor_abs_gib) or args.max_compressor_abs_gib < 0.0:
        print(
            f"[vm-watchdog] ERROR: --max-compressor-abs-gib must be finite and >= 0, got {args.max_compressor_abs_gib}",
            file=sys.stderr,
        )
        return 2

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[vm-watchdog] ERROR: missing child command after --", file=sys.stderr)
        return 2

    base = read_vm_gib()
    print(
        f"[vm-watchdog] START baseline: avail={base['free_gib']:.2f} GiB "
        f"(free+spec={base['free_raw_gib']:.2f}G, reclaimable={base['reclaimable_gib']:.2f}G) | "
        f"wired={base['wired_gib']:.2f} GiB | fileBacked={base['filebacked_gib']:.2f} GiB | "
        f"compressor={base['compressor_gib']:.2f} GiB | "
        f"guards: fb_delta<={args.max_filebacked_growth_gib:.1f}G avail>={args.min_free_gib:.1f}G "
        f"comp_delta<={args.max_compressor_gib:.1f}G comp_abs<={args.max_compressor_abs_gib:.1f}G",
        flush=True,
    )
    if base["free_gib"] < args.min_free_gib or base["compressor_gib"] > args.max_compressor_abs_gib:
        print("[vm-watchdog] PREFLIGHT ABORT: host VM already outside safety limits!", file=sys.stderr, flush=True)
        return 125

    def _on_signal(signum: int, _frame: object) -> None:
        raise _WatchdogSignal(signum)

    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    prev_sighup = signal.signal(signal.SIGHUP, _on_signal)

    proc = subprocess.Popen(cmd, start_new_session=True)
    pgid = proc.pid
    peak_fb_delta = 0.0
    min_free_seen = base["free_gib"]
    peak_wired = base["wired_gib"]
    peak_comp = base["compressor_gib"]
    aborted_reason: str | None = None
    child_exited_cleanly = False

    try:
        while True:
            rc = proc.poll()
            cur = read_vm_gib()
            fb_delta = cur["filebacked_gib"] - base["filebacked_gib"]
            peak_fb_delta = max(peak_fb_delta, fb_delta)
            min_free_seen = min(min_free_seen, cur["free_gib"])
            peak_wired = max(peak_wired, cur["wired_gib"])
            peak_comp = max(peak_comp, cur["compressor_gib"])

            if rc is not None:
                child_exited_cleanly = True
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                po_delta = int(cur["pageouts"] - base["pageouts"])
                so_delta = int(cur["swapouts"] - base["swapouts"])
                print(
                    f"[vm-watchdog] EXIT rc={rc} | peak_wired={peak_wired:.2f} GiB | "
                    f"min_avail={min_free_seen:.2f} GiB | peak_fb_delta={peak_fb_delta:+.2f} GiB | "
                    f"peak_comp={peak_comp:.2f} GiB | end_avail={cur['free_gib']:.2f} GiB | "
                    f"pageouts_delta={po_delta} swapouts_delta={so_delta}",
                    flush=True,
                )
                return rc

            aborted_reason = check_vm_thresholds(
                base,
                cur,
                max_filebacked_growth_gib=args.max_filebacked_growth_gib,
                min_free_gib=args.min_free_gib,
                max_compressor_gib=args.max_compressor_gib,
                max_compressor_abs_gib=args.max_compressor_abs_gib,
            )

            if aborted_reason is not None:
                print(f"[vm-watchdog] SAFETY ABORT TRIGGERED: {aborted_reason}!", file=sys.stderr, flush=True)
                _kill_group(pgid, proc, grace_s=3.0)
                child_exited_cleanly = True
                return 124

            time.sleep(args.poll_sec)
    except KeyboardInterrupt:
        print("[vm-watchdog] INTERRUPTED (SIGINT); terminating child process group...", file=sys.stderr, flush=True)
        _kill_group(pgid, proc, grace_s=3.0)
        child_exited_cleanly = True
        return 130
    except _WatchdogSignal as exc:
        print(
            f"[vm-watchdog] SIGNAL {exc.signum} RECEIVED; terminating child process group...",
            file=sys.stderr,
            flush=True,
        )
        _kill_group(pgid, proc, grace_s=3.0)
        child_exited_cleanly = True
        return 128 + exc.signum
    except Exception as exc:
        print(
            f"[vm-watchdog] WATCHDOG ERROR ({type(exc).__name__}: {exc}); fail-closed terminating child group!",
            file=sys.stderr,
            flush=True,
        )
        _kill_group(pgid, proc, grace_s=3.0)
        child_exited_cleanly = True
        return 125
    finally:
        if not child_exited_cleanly:
            _kill_group(pgid, proc, grace_s=3.0)
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGHUP, prev_sighup)


if __name__ == "__main__":
    sys.exit(main())
