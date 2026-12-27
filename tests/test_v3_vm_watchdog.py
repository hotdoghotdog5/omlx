"""Deterministic unit tests for formal/silicon/vm_watchdog.py (DEV-01 XNU accounting)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "formal" / "silicon") not in sys.path:
    sys.path.insert(0, str(ROOT / "formal" / "silicon"))

import vm_watchdog as wd  # noqa: E402

PAGES_PER_GIB = int((1024**3) // 16384)


def _mk_vm_stat(
    *,
    free_gib: float,
    active_gib: float,
    inactive_gib: float,
    spec_gib: float,
    filebacked_gib: float,
    anon_gib: float,
    purgeable_gib: float = 0.0,
    wired_gib: float = 9.0,
    comp_gib: float = 0.03,
    pageouts: int = 0,
    swapouts: int = 0,
) -> str:
    return "\n".join(
        [
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
            f"Pages free: {int(round(free_gib * PAGES_PER_GIB))}.",
            f"Pages active: {int(round(active_gib * PAGES_PER_GIB))}.",
            f"Pages inactive: {int(round(inactive_gib * PAGES_PER_GIB))}.",
            f"Pages speculative: {int(round(spec_gib * PAGES_PER_GIB))}.",
            f"Pages wired down: {int(round(wired_gib * PAGES_PER_GIB))}.",
            f"Pages purgeable: {int(round(purgeable_gib * PAGES_PER_GIB))}.",
            f"File-backed pages: {int(round(filebacked_gib * PAGES_PER_GIB))}.",
            f"Anonymous pages: {int(round(anon_gib * PAGES_PER_GIB))}.",
            f"Pages occupied by compressor: {int(round(comp_gib * PAGES_PER_GIB))}.",
            f"Pageouts: {pageouts}.",
            f"Swapouts: {swapouts}.",
        ]
    )


def test_anonymous_metal_buffers_do_not_false_abort():
    """DEV-01 regression test: 270 GiB anonymous Metal active + 195 GiB clean file-backed MUST pass."""
    base = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=290.0,
            active_gib=14.0,
            inactive_gib=190.0,
            spec_gib=5.0,
            filebacked_gib=195.0,
            anon_gib=14.0,
            comp_gib=0.03,
        )
    )
    cur = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=30.0,
            active_gib=270.0,
            inactive_gib=190.0,
            spec_gib=5.0,
            filebacked_gib=195.0,
            anon_gib=270.0,
            comp_gib=0.03,
        )
    )
    # Exact partition: 30 free + 195 filebacked = 225 GiB (zero spec double-count!)
    assert abs(cur["free_gib"] - 225.0) < 0.05
    reason = wd.check_vm_thresholds(
        base,
        cur,
        max_filebacked_growth_gib=8.0,
        min_free_gib=32.0,
        max_compressor_gib=2.0,
    )
    assert reason is None, f"Unexpected false abort: {reason}"


def test_compressor_storm_aborts():
    base = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=200.0, active_gib=20.0, inactive_gib=100.0, spec_gib=5.0, filebacked_gib=105.0, anon_gib=20.0
        )
    )
    cur = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=100.0,
            active_gib=120.0,
            inactive_gib=100.0,
            spec_gib=5.0,
            filebacked_gib=105.0,
            anon_gib=120.0,
            comp_gib=2.1,
        )
    )
    reason = wd.check_vm_thresholds(
        base, cur, max_filebacked_growth_gib=8.0, min_free_gib=32.0, max_compressor_gib=2.0
    )
    assert reason is not None and "vm_compressor" in reason


def test_true_low_ram_aborts():
    base = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=200.0, active_gib=20.0, inactive_gib=100.0, spec_gib=5.0, filebacked_gib=105.0, anon_gib=20.0
        )
    )
    cur = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=10.0,
            active_gib=470.0,
            inactive_gib=5.0,
            spec_gib=1.0,
            filebacked_gib=5.0,
            anon_gib=471.0,
            comp_gib=0.1,
        )
    )
    assert abs(cur["free_gib"] - 15.0) < 0.05
    reason = wd.check_vm_thresholds(
        base, cur, max_filebacked_growth_gib=8.0, min_free_gib=32.0, max_compressor_gib=2.0
    )
    assert reason is not None and "avail RAM dropped" in reason


def test_filebacked_ubc_bloat_and_swapout_abort():
    base = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=200.0, active_gib=20.0, inactive_gib=100.0, spec_gib=5.0, filebacked_gib=105.0, anon_gib=20.0
        )
    )
    cur_fb = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=190.0, active_gib=20.0, inactive_gib=109.0, spec_gib=5.0, filebacked_gib=114.0, anon_gib=20.0
        )
    )
    reason_fb = wd.check_vm_thresholds(
        base, cur_fb, max_filebacked_growth_gib=8.0, min_free_gib=32.0, max_compressor_gib=2.0
    )
    assert reason_fb is not None and "fileBacked grew" in reason_fb

    cur_sw = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=190.0,
            active_gib=20.0,
            inactive_gib=100.0,
            spec_gib=5.0,
            filebacked_gib=105.0,
            anon_gib=20.0,
            swapouts=3,
        )
    )
    reason_sw = wd.check_vm_thresholds(
        base, cur_sw, max_filebacked_growth_gib=8.0, min_free_gib=32.0, max_compressor_gib=2.0
    )
    assert reason_sw is not None and "swapouts grew" in reason_sw


def test_purgeable_pages_counted_in_available_ram():
    base = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=100.0,
            active_gib=100.0,
            inactive_gib=50.0,
            spec_gib=2.0,
            filebacked_gib=50.0,
            anon_gib=100.0,
            purgeable_gib=10.0,
        )
    )
    cur = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=15.0,
            active_gib=450.0,
            inactive_gib=10.0,
            spec_gib=1.0,
            filebacked_gib=10.0,
            anon_gib=450.0,
            purgeable_gib=15.0,
        )
    )
    # 15 free + 10 filebacked + 15 purgeable = 40 GiB >= 32 GiB threshold
    assert abs(cur["free_gib"] - 40.0) < 0.05
    reason = wd.check_vm_thresholds(
        base, cur, max_filebacked_growth_gib=8.0, min_free_gib=32.0, max_compressor_gib=2.0
    )
    assert reason is None, f"Purgeable pages should count toward reclaimable RAM: {reason}"


def test_host_statistics64_matches_vm_stat_live():
    """DEV-11 cross-check: live XNU host_statistics64(HOST_VM_INFO64) formula used in
    v41_integrated_model_exec.mm:730-750 MUST match vm_watchdog.sample_vm_stat()."""
    import ctypes
    import platform

    if platform.system() != "Darwin":
        return

    class _VmStatistics64(ctypes.Structure):
        _fields_ = [
            ("free_count", ctypes.c_uint32),
            ("active_count", ctypes.c_uint32),
            ("inactive_count", ctypes.c_uint32),
            ("wire_count", ctypes.c_uint32),
            ("zero_fill_count", ctypes.c_uint64),
            ("reactivations", ctypes.c_uint64),
            ("pageins", ctypes.c_uint64),
            ("pageouts", ctypes.c_uint64),
            ("faults", ctypes.c_uint64),
            ("cow_faults", ctypes.c_uint64),
            ("lookups", ctypes.c_uint64),
            ("hits", ctypes.c_uint64),
            ("purges", ctypes.c_uint64),
            ("purgeable_count", ctypes.c_uint32),
            ("speculative_count", ctypes.c_uint32),
            ("decompressions", ctypes.c_uint64),
            ("compressions", ctypes.c_uint64),
            ("swapins", ctypes.c_uint64),
            ("swapouts", ctypes.c_uint64),
            ("compressor_page_count", ctypes.c_uint32),
            ("throttled_count", ctypes.c_uint32),
            ("external_page_count", ctypes.c_uint32),
            ("internal_page_count", ctypes.c_uint32),
            ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
        ]

    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.mach_host_self.restype = ctypes.c_uint32
    page_sz = ctypes.c_size_t(16384)
    assert lib.host_page_size(lib.mach_host_self(), ctypes.byref(page_sz)) == 0

    # Quiesce deferred Python/MLX allocations and wait >1.0s for XNU's per-task
    # host_statistics64_from_user 1s rate-limit cache to expire so host_statistics64()
    # and the fresh vm_stat child process observe the exact same post-free kernel state.
    import gc
    import time
    gc.collect()
    if "mlx.core" in sys.modules:
        sys.modules["mlx.core"].clear_cache()
    time.sleep(1.1)

    vm = _VmStatistics64()
    HOST_VM_INFO64 = 4
    cnt = ctypes.c_uint32(ctypes.sizeof(vm) // ctypes.sizeof(ctypes.c_uint32))
    assert (
        lib.host_statistics64(
            lib.mach_host_self(), HOST_VM_INFO64, ctypes.byref(vm), ctypes.byref(cnt)
        )
        == 0
    )

    ps = int(page_sz.value)
    gi = float(1 << 30)
    # Exact formula from v41_integrated_model_exec.mm:739-748:
    raw_free = int(vm.free_count) * ps
    spec = int(vm.speculative_count) * ps
    free_only = max(0, raw_free - spec)
    file_b = int(vm.external_page_count) * ps
    purge_b = int(vm.purgeable_count) * ps
    wired_b = int(vm.wire_count) * ps
    comp_b = int(vm.compressor_page_count) * ps
    avail_c_gib = (free_only + file_b + purge_b) / gi

    snap = wd.read_vm_gib()
    # Both snapshots are taken milliseconds apart on a live system; require tight agreement (< 1.5 GiB).
    assert abs(avail_c_gib - snap["free_gib"]) < 1.5, (
        f"host_statistics64 avail={avail_c_gib:.2f}G vs vm_stat free_gib={snap['free_gib']:.2f}G"
    )
    assert abs((file_b / gi) - snap["filebacked_gib"]) < 1.5
    assert abs((wired_b / gi) - snap["wired_gib"]) < 1.5
    assert abs((comp_b / gi) - snap["compressor_gib"]) < 0.5


def test_stale_idle_compressor_passes_and_delta_or_abs_cap_aborts():
    """Option A regression test: stale pre-existing compressor passes when delta <= 2.0 & abs <= 16.0,
    while per-run delta > 2.0 OR absolute > 16.0 aborts."""
    base_stale = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=290.0,
            active_gib=14.0,
            inactive_gib=95.0,
            spec_gib=5.0,
            filebacked_gib=100.0,
            anon_gib=14.0,
            comp_gib=2.50,
        )
    )
    cur_idle_ok = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=290.0,
            active_gib=14.0,
            inactive_gib=95.0,
            spec_gib=5.0,
            filebacked_gib=100.0,
            anon_gib=14.0,
            comp_gib=2.60,
        )
    )
    assert cur_idle_ok["free_gib"] >= 390.0 - 0.05
    reason_ok = wd.check_vm_thresholds(
        base_stale,
        cur_idle_ok,
        max_filebacked_growth_gib=8.0,
        min_free_gib=32.0,
        max_compressor_gib=2.0,
        max_compressor_abs_gib=16.0,
    )
    assert reason_ok is None, f"Stale pre-existing idle compressor should pass: {reason_ok}"

    cur_delta_breach = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=290.0,
            active_gib=14.0,
            inactive_gib=95.0,
            spec_gib=5.0,
            filebacked_gib=100.0,
            anon_gib=14.0,
            comp_gib=4.60,
        )
    )
    reason_delta = wd.check_vm_thresholds(
        base_stale,
        cur_delta_breach,
        max_filebacked_growth_gib=8.0,
        min_free_gib=32.0,
        max_compressor_gib=2.0,
        max_compressor_abs_gib=16.0,
    )
    assert reason_delta is not None and "vm_compressor" in reason_delta and "grew" in reason_delta

    base_high = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=290.0,
            active_gib=14.0,
            inactive_gib=95.0,
            spec_gib=5.0,
            filebacked_gib=100.0,
            anon_gib=14.0,
            comp_gib=15.50,
        )
    )
    cur_abs_breach = wd.parse_vm_stat_text(
        _mk_vm_stat(
            free_gib=290.0,
            active_gib=14.0,
            inactive_gib=95.0,
            spec_gib=5.0,
            filebacked_gib=100.0,
            anon_gib=14.0,
            comp_gib=16.10,
        )
    )
    reason_abs = wd.check_vm_thresholds(
        base_high,
        cur_abs_breach,
        max_filebacked_growth_gib=8.0,
        min_free_gib=32.0,
        max_compressor_gib=2.0,
        max_compressor_abs_gib=16.0,
    )
    assert reason_abs is not None and "vm_compressor" in reason_abs and "abs cap" in reason_abs


def test_cli_rejects_negative_or_nan_compressor_caps():
    import subprocess

    script = str(ROOT / "formal" / "silicon" / "vm_watchdog.py")
    for flag, val in (
        ("--max-compressor-gib", "-1"),
        ("--max-compressor-gib", "nan"),
        ("--max-compressor-abs-gib", "-0.5"),
        ("--max-compressor-abs-gib", "nan"),
    ):
        proc = subprocess.run(
            [sys.executable, script, flag, val, "--", "true"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, (flag, val, proc.returncode, proc.stderr)
