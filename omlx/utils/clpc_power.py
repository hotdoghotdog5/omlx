# SPDX-License-Identifier: MIT
"""Live macOS `AppleT6050dCLPC` 6-channel energy reader for `BackgroundCpuBudget` (UP4-P4).

Pure-CPU, zero-Metal, zero-ANE telemetry matching the exact 6 verified channels from
`com.apple.driver.AppleT6050dCLPC` (`rt2_w01_clpc_ioreport_probe.mm`):
  - CPU Energy     : (16 << 32) | 0x18b3010e = 0x1018b3010e
  - GPU Energy     : (25 << 32) | 0xedeca11a = 0x19edeca11a
  - ANE            : (24 << 32) | 0x188bd883 = 0x18188bd883
  - DRAM           : (26 << 32) | 0xa33196f9 = 0x1aa33196f9
  - DCS            : (27 << 32) | 0x0b3c717e = 0x1b0b3c717e
  - Package Energy : ( 9 << 32) | 0x9ee79a95 = 0x99ee79a95  (PD0R < 290 W guard)

Safe to import on Linux (`proof-fleet`): all Darwin IOKit/CoreFoundation/IOReport
bindings load lazily inside `_DarwinClpcBackend`, and callers may inject a mock
`sample_provider` for deterministic pure-CPU tests.
"""

from __future__ import annotations

import ctypes
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

# Exact verified AppleT6050dCLPC channel table (index, key, name, full_id).
CLPC_CHANNELS: tuple[tuple[int, int, str, int], ...] = (
    (16, 0x18B3010E, "CPU Energy", (16 << 32) | 0x18B3010E),
    (25, 0xEDECA11A, "GPU Energy", (25 << 32) | 0xEDECA11A),
    (24, 0x188BD883, "ANE", (24 << 32) | 0x188BD883),
    (26, 0xA33196F9, "DRAM", (26 << 32) | 0xA33196F9),
    (27, 0x0B3C717E, "DCS", (27 << 32) | 0x0B3C717E),
    (9, 0x9EE79A95, "Package Energy", (9 << 32) | 0x9EE79A95),
)

CLPC_PACKAGE_ENERGY_ID = (9 << 32) | 0x9EE79A95
CLPC_DEFAULT_PD0R_GUARD_W = 290.0
CLPC_BUNDLE_ID = "com.apple.driver.AppleT6050dCLPC"


def unit_scale_j(unit: str) -> float:
    """Convert an IOReport energy unit string to Joules (0.0 if unknown)."""
    if "nJ" in unit:
        return 1e-9
    if "uJ" in unit or "\u00b5J" in unit or "\u03bcJ" in unit:
        return 1e-6
    if "mJ" in unit:
        return 1e-3
    if unit == "J":
        return 1.0
    return 0.0


def delta_watts(raw_delta: int, unit: str, dt_s: float, *, fmt: int = 1) -> float | None:
    """Compute validated watts from a single IOReport energy delta sample.

    Enforces `fmt == 1` (simple integer), valid energy unit (`unit_scale_j > 0`),
    non-negative counter delta (`raw_delta >= 0`), and finite positive `dt_s`.
    """
    if fmt != 1 or raw_delta < 0 or not math.isfinite(dt_s) or dt_s <= 0.0:
        return None
    scale = unit_scale_j(unit)
    if scale <= 0.0:
        return None
    watts = float(raw_delta) * scale / dt_s
    if not math.isfinite(watts) or watts < 0.0:
        return None
    return watts


@dataclass(frozen=True)
class ClpcPowerSnapshot:
    cpu_w: float = 0.0
    gpu_w: float = 0.0
    ane_w: float = 0.0
    dram_w: float = 0.0
    dcs_w: float = 0.0
    package_w: float = 0.0
    dt_s: float = 0.0
    is_live: bool = False
    bundle_id: str = ""

    def within_pd0r_guard(self, guard_w: float = CLPC_DEFAULT_PD0R_GUARD_W) -> bool:
        return math.isfinite(self.package_w) and self.package_w < guard_w


def calibrated_t_micro_cb_min_ms(
    package_w: float,
    *,
    q_eng_active: bool = False,
    base_floor_ms: float = 2.0,
    nominal_w: float = 220.0,
    high_w: float = 275.0,
    critical_w: float = 290.0,
) -> float:
    """Compute DVFS-aware minimum micro-CB duration floor `T_microCB_min` (ms).

    Prevents unnecessary GPU frequency droop on short micro-slices under high package
    power or concurrent Engram disk/RAM traffic (`q_eng_active`).
    """
    floor = max(0.5, float(base_floor_ms))
    if not math.isfinite(package_w) or package_w <= 0.0:
        return floor + (0.5 if q_eng_active else 0.0)
    if package_w >= critical_w:
        scale = 2.0
    elif package_w > high_w:
        frac = (package_w - high_w) / max(1.0, critical_w - high_w)
        scale = 1.5 + 0.5 * frac
    elif package_w > nominal_w:
        frac = (package_w - nominal_w) / max(1.0, high_w - nominal_w)
        scale = 1.0 + 0.5 * frac
    else:
        scale = 1.0
    extra = 0.5 if q_eng_active else 0.0
    return floor * scale + extra


class _DarwinClpcBackend:
    """Lazy Darwin-only AppleT6050dCLPC IOReport discovery probe.

    Keeps Python imports zero-overhead and Linux-safe. On hosts where the private
    AppleCLPC synthesized counter ABI is unavailable or denied, `available` stays
    False and callers fall back cleanly to injected telemetry / None.
    """

    def __init__(self) -> None:
        self.available = False
        self.bundle_id = ""
        self.entry_id = 0
        self._init_error = ""
        if sys.platform != "darwin":
            self._init_error = "non-darwin platform"
            return
        try:
            self._iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
            self._cf = ctypes.CDLL(
                "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
            )
            self._ioreport = ctypes.CDLL("/usr/lib/libIOReport.dylib")
        except OSError as exc:
            self._init_error = f"framework load failed: {exc}"
            return
        self._discover_clpc()

    def _discover_clpc(self) -> None:
        try:
            self._iokit.IOServiceMatching.restype = ctypes.c_void_p
            self._iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
            self._iokit.IOServiceGetMatchingServices.restype = ctypes.c_int
            self._iokit.IOServiceGetMatchingServices.argtypes = [
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self._iokit.IOIteratorNext.restype = ctypes.c_uint32
            self._iokit.IOIteratorNext.argtypes = [ctypes.c_uint32]
            self._iokit.IOObjectRelease.restype = ctypes.c_int
            self._iokit.IOObjectRelease.argtypes = [ctypes.c_uint32]
            self._iokit.IORegistryEntryGetRegistryEntryID.restype = ctypes.c_int
            self._iokit.IORegistryEntryGetRegistryEntryID.argtypes = [
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            self._iokit.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
            self._iokit.IORegistryEntryCreateCFProperty.argtypes = [
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            self._cf.CFStringCreateWithCString.restype = ctypes.c_void_p
            self._cf.CFStringCreateWithCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_uint32,
            ]
            self._cf.CFStringGetCString.restype = ctypes.c_bool
            self._cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            self._cf.CFRelease.argtypes = [ctypes.c_void_p]
            self._cf.CFGetTypeID.restype = ctypes.c_ulong
            self._cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
            self._cf.CFStringGetTypeID.restype = ctypes.c_ulong

            k_utf8 = 0x08000100
            matching = self._iokit.IOServiceMatching(b"AppleCLPC")
            if not matching:
                return
            it = ctypes.c_uint32(0)
            if self._iokit.IOServiceGetMatchingServices(0, matching, ctypes.byref(it)) != 0:
                return
            key_cf = self._cf.CFStringCreateWithCString(None, b"CFBundleIdentifier", k_utf8)
            try:
                while True:
                    entry = self._iokit.IOIteratorNext(it.value)
                    if entry == 0:
                        break
                    try:
                        eid = ctypes.c_uint64(0)
                        if (
                            self._iokit.IORegistryEntryGetRegistryEntryID(
                                entry, ctypes.byref(eid)
                            )
                            == 0
                            and self.entry_id == 0
                        ):
                            self.entry_id = int(eid.value)
                            prop = self._iokit.IORegistryEntryCreateCFProperty(entry, key_cf, None, 0)
                            if prop:
                                try:
                                    if self._cf.CFGetTypeID(prop) == self._cf.CFStringGetTypeID():
                                        buf = ctypes.create_string_buffer(256)
                                        if self._cf.CFStringGetCString(prop, buf, len(buf), k_utf8):
                                            self.bundle_id = buf.value.decode("utf-8", "ignore")
                                finally:
                                    self._cf.CFRelease(prop)
                    finally:
                        self._iokit.IOObjectRelease(entry)
            finally:
                if key_cf:
                    self._cf.CFRelease(key_cf)
                self._iokit.IOObjectRelease(it.value)
            if self.entry_id != 0 and self.bundle_id == CLPC_BUNDLE_ID:
                self.available = True
        except Exception as exc:
            self._init_error = str(exc)

    def read_snapshot(self) -> ClpcPowerSnapshot | None:
        if not self.available:
            return None
        try:
            from ..patches.deepseek_v41.metal41_engine import load_v41_metal41_extension

            ext = load_v41_metal41_extension()
            fn = getattr(ext, "read_clpc_power_snapshot", None)
            if not callable(fn):
                return None
            raw = dict(fn())
            if not raw.get("ok", False):
                return None
            return ClpcPowerSnapshot(
                cpu_w=float(raw.get("cpu_w", 0.0)),
                gpu_w=float(raw.get("gpu_w", 0.0)),
                ane_w=float(raw.get("ane_w", 0.0)),
                dram_w=float(raw.get("dram_w", 0.0)),
                dcs_w=float(raw.get("dcs_w", 0.0)),
                package_w=float(raw.get("package_w", 0.0)),
                dt_s=float(raw.get("dt_s", 0.0)),
                is_live=bool(raw.get("is_live", False)),
                bundle_id=str(raw.get("bundle_id", self.bundle_id)),
            )
        except Exception as exc:
            self._init_error = str(exc)
            return None


class ClpcPowerReader:
    """Thread-safe 6-channel `AppleT6050dCLPC` reader with pure-CPU mockable provider."""

    def __init__(
        self,
        *,
        sample_provider: Callable[[], ClpcPowerSnapshot | None] | None = None,
        pd0r_guard_w: float = CLPC_DEFAULT_PD0R_GUARD_W,
        enable_darwin_probe: bool = True,
    ) -> None:
        self._mu = threading.Lock()
        self._provider = sample_provider
        self._pd0r_guard_w = float(pd0r_guard_w)
        self._q_eng_active = False
        self._last_snapshot: ClpcPowerSnapshot | None = None
        self._darwin = (
            _DarwinClpcBackend() if (enable_darwin_probe and sample_provider is None) else None
        )

    @property
    def is_live_backend_available(self) -> bool:
        return bool(self._provider is not None or (self._darwin is not None and self._darwin.available))

    @property
    def bundle_id(self) -> str:
        if self._darwin is not None:
            return self._darwin.bundle_id
        return ""

    @property
    def q_eng_active(self) -> bool:
        with self._mu:
            return self._q_eng_active

    def set_q_eng_active(self, active: bool) -> None:
        with self._mu:
            self._q_eng_active = bool(active)

    def set_sample_provider(
        self, provider: Callable[[], ClpcPowerSnapshot | None] | None
    ) -> None:
        with self._mu:
            self._provider = provider

    def read_snapshot(self) -> ClpcPowerSnapshot | None:
        with self._mu:
            provider = self._provider
            darwin = self._darwin
        snap = provider() if provider is not None else (darwin.read_snapshot() if darwin else None)
        if snap is not None:
            with self._mu:
                self._last_snapshot = snap
        return snap

    def read_package_watts(self) -> float | None:
        snap = self.read_snapshot()
        if snap is None:
            return None
        if not math.isfinite(snap.package_w) or snap.package_w < 0.0:
            return None
        return float(snap.package_w)

    def last_snapshot(self) -> ClpcPowerSnapshot | None:
        with self._mu:
            return self._last_snapshot

    def pd0r_below_guard(self, guard_w: float | None = None) -> bool:
        limit = self._pd0r_guard_w if guard_w is None else float(guard_w)
        snap = self.last_snapshot()
        if snap is None:
            return True
        return snap.within_pd0r_guard(limit)

    def t_micro_cb_min_ms(self, *, base_floor_ms: float = 2.0) -> float:
        with self._mu:
            snap = self._last_snapshot
            q_eng = self._q_eng_active
        pkg_w = snap.package_w if snap is not None else 0.0
        return calibrated_t_micro_cb_min_ms(
            pkg_w, q_eng_active=q_eng, base_floor_ms=base_floor_ms
        )


def build_snapshot_from_raw_deltas(
    raw_deltas: dict[int, tuple[int, str, int]],
    dt_s: float,
    *,
    bundle_id: str = CLPC_BUNDLE_ID,
    is_live: bool = False,
) -> ClpcPowerSnapshot:
    """Build a validated `ClpcPowerSnapshot` from `{chan_id: (raw_delta, unit, fmt)}`."""
    vals: dict[str, float] = {}
    for _idx, _key, name, full_id in CLPC_CHANNELS:
        entry = raw_deltas.get(full_id)
        if entry is None:
            continue
        raw_d, unit, fmt = entry
        w = delta_watts(raw_d, unit, dt_s, fmt=fmt)
        if w is not None:
            vals[name] = w
    return ClpcPowerSnapshot(
        cpu_w=vals.get("CPU Energy", 0.0),
        gpu_w=vals.get("GPU Energy", 0.0),
        ane_w=vals.get("ANE", 0.0),
        dram_w=vals.get("DRAM", 0.0),
        dcs_w=vals.get("DCS", 0.0),
        package_w=vals.get("Package Energy", 0.0),
        dt_s=max(0.0, float(dt_s)) if math.isfinite(dt_s) else 0.0,
        is_live=is_live,
        bundle_id=bundle_id,
    )


def monotonic_ms() -> float:
    return time.monotonic() * 1000.0


__all__ = [
    "CLPC_BUNDLE_ID",
    "CLPC_CHANNELS",
    "CLPC_DEFAULT_PD0R_GUARD_W",
    "CLPC_PACKAGE_ENERGY_ID",
    "ClpcPowerReader",
    "ClpcPowerSnapshot",
    "build_snapshot_from_raw_deltas",
    "calibrated_t_micro_cb_min_ms",
    "delta_watts",
    "unit_scale_j",
]
