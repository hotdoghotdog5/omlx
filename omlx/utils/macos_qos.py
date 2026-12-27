# SPDX-License-Identifier: Apache-2.0
"""Harmonized 5-Tier macOS 27 CPU-QoS x Disk-IOPOL matrix & kevent(NOTE_CRITICAL) timer.

Campaign UP-7 Pillar UP7-P11 (RT2-D5-15 — supersedes v2:237 PRIO_DARWIN_BG regression!):
- Tier 0 (HOT):              QOS_CLASS_USER_INTERACTIVE (0x21) + IOPOL_IMPORTANT (1)
                             (+ optional NSActivityLatencyCritical). NO PRIO_DARWIN_BG!
- Tier 1 (DEMAND_READ):      QOS_CLASS_USER_INITIATED (0x19) + IOPOL_IMPORTANT (1).
                             For UP7-P8 8T F_NOCACHE pread+CRC32CX & SASAMSpinPool. NO PRIO_DARWIN_BG!
- Tier 2 (PY_MAINTENANCE):   QOS_CLASS_UTILITY (0x11) + IOPOL_UTILITY (4).
                             For Python writers/samplers/QueueListener. NO PRIO_DARWIN_BG!
- Tier 3 (GIL_FREE_BG):      QOS_CLASS_BACKGROUND (0x09) + IOPOL_THROTTLE (3).
                             NO PRIO_DARWIN_BG! (PRIO_DARWIN_BG wipes pthread_get_qos_class_np()
                             to 0x0 and forces IOPOL_SCOPE_DARWIN_BG=4 throttleable sleep!)
- Tier 4 (IDLE_ONLY):        QOS_CLASS_BACKGROUND (0x09) + IOPOL_THROTTLE (3).
                             Optional PRIO_DARWIN_BG permitted ONLY here when explicitly opted in.

Pure Python stdlib (zero mlx / macOS-only .so imports at module load; clean Linux fallbacks).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import select
import sys
import time
from dataclasses import dataclass
from enum import Enum

# Verified Darwin <pthread/qos.h> constants (MacOSX27.2.sdk)
QOS_CLASS_USER_INTERACTIVE = 0x21
QOS_CLASS_USER_INITIATED = 0x19
QOS_CLASS_DEFAULT = 0x15
QOS_CLASS_UTILITY = 0x11
QOS_CLASS_BACKGROUND = 0x09
QOS_CLASS_UNSPECIFIED = 0x00

# Verified Darwin <sys/resource.h> IOPOL constants (MacOSX27.2.sdk)
IOPOL_TYPE_DISK = 0
IOPOL_SCOPE_PROCESS = 0
IOPOL_SCOPE_THREAD = 1
IOPOL_DEFAULT = 0
IOPOL_IMPORTANT = 1
IOPOL_PASSIVE = 2
IOPOL_THROTTLE = 3
IOPOL_UTILITY = 4
PRIO_DARWIN_THREAD = 3
PRIO_DARWIN_BG = 0x1000

# Verified Darwin <sys/event.h> timer flags (MacOSX27.2.sdk)
NOTE_USECONDS = 0x0002
NOTE_CRITICAL = 0x0020

# Foundation NSActivityOptions
NS_ACTIVITY_LATENCY_CRITICAL = 0xFF00000000
NS_ACTIVITY_USER_INITIATED_ALLOWING_IDLE_SYSTEM_SLEEP = 0x00FFFFFF


class QosTier(Enum):
    TIER0_HOT = 0
    TIER1_DEMAND_READ = 1
    TIER2_PY_MAINTENANCE = 2
    TIER3_GIL_FREE_BG = 3
    TIER4_IDLE_ONLY = 4


@dataclass(frozen=True, slots=True)
class QosTierSpec:
    tier: QosTier
    qos_class: int
    disk_iopol: int
    use_darwin_bg: bool
    latency_critical: bool
    description: str


TIER_SPECS: dict[QosTier, QosTierSpec] = {
    QosTier.TIER0_HOT: QosTierSpec(
        tier=QosTier.TIER0_HOT,
        qos_class=QOS_CLASS_USER_INTERACTIVE,
        disk_iopol=IOPOL_IMPORTANT,
        use_darwin_bg=False,
        latency_critical=True,
        description="event_loop, mlx_executor, StreamHub, UP7-P2 FSM",
    ),
    QosTier.TIER1_DEMAND_READ: QosTierSpec(
        tier=QosTier.TIER1_DEMAND_READ,
        qos_class=QOS_CLASS_USER_INITIATED,
        disk_iopol=IOPOL_IMPORTANT,
        use_darwin_bg=False,
        latency_critical=False,
        description="SASAMSpinPool / TreeSpark & UP7-P8 8T demand F_NOCACHE pread+CRC32CX",
    ),
    QosTier.TIER2_PY_MAINTENANCE: QosTierSpec(
        tier=QosTier.TIER2_PY_MAINTENANCE,
        qos_class=QOS_CLASS_UTILITY,
        disk_iopol=IOPOL_UTILITY,
        use_darwin_bg=False,
        latency_critical=False,
        description="ssd-cache-writer, boundary-snapshot-writer, system-sampler, usage-history, QueueListener",
    ),
    QosTier.TIER3_GIL_FREE_BG: QosTierSpec(
        tier=QosTier.TIER3_GIL_FREE_BG,
        qos_class=QOS_CLASS_BACKGROUND,
        disk_iopol=IOPOL_THROTTLE,
        use_darwin_bg=False,
        latency_critical=False,
        description="GIL-free C++20/POSIX writeback, GC compactor, idle CRC scrub",
    ),
    QosTier.TIER4_IDLE_ONLY: QosTierSpec(
        tier=QosTier.TIER4_IDLE_ONLY,
        qos_class=QOS_CLASS_BACKGROUND,
        disk_iopol=IOPOL_THROTTLE,
        use_darwin_bg=False,
        latency_critical=False,
        description="True idle-only offline index rebuild / .omlxtrace flush",
    ),
}


@dataclass(frozen=True, slots=True)
class QosApplyResult:
    tier: QosTier
    supported: bool
    qos_rc: int
    iopol_rc: int
    darwin_bg_rc: int
    applied_qos_class: int
    applied_iopol: int
    used_darwin_bg: bool


def _load_darwin_libc():
    if sys.platform != "darwin":
        return None
    name = ctypes.util.find_library("c")
    if not name:
        return None
    try:
        libc = ctypes.CDLL(name, use_errno=True)
        libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint, ctypes.c_int]
        libc.pthread_set_qos_class_self_np.restype = ctypes.c_int
        libc.pthread_self.argtypes = []
        libc.pthread_self.restype = ctypes.c_void_p
        libc.pthread_get_qos_class_np.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_int),
        ]
        libc.pthread_get_qos_class_np.restype = ctypes.c_int
        libc.setiopolicy_np.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        libc.setiopolicy_np.restype = ctypes.c_int
        libc.getiopolicy_np.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.getiopolicy_np.restype = ctypes.c_int
        libc.setpriority.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_int]
        libc.setpriority.restype = ctypes.c_int
        libc.getpriority.argtypes = [ctypes.c_int, ctypes.c_uint]
        libc.getpriority.restype = ctypes.c_int
        return libc
    except (OSError, AttributeError):
        return None


_DARWIN_LIBC = _load_darwin_libc()


def get_current_thread_qos_class() -> int:
    """Return Darwin pthread_get_qos_class_np() class for calling thread (0 if unsupported)."""
    if _DARWIN_LIBC is None:
        return 0
    qos_out = ctypes.c_uint(0)
    rel_out = ctypes.c_int(0)
    tid = _DARWIN_LIBC.pthread_self()
    rc = int(_DARWIN_LIBC.pthread_get_qos_class_np(tid, ctypes.byref(qos_out), ctypes.byref(rel_out)))
    if rc != 0:
        return 0
    return int(qos_out.value)


def get_current_thread_iopol() -> int:
    """Return Darwin thread disk I/O policy via getiopolicy_np (-1 if unsupported)."""
    if _DARWIN_LIBC is None:
        return -1
    return int(_DARWIN_LIBC.getiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD))


def get_current_thread_darwin_bg() -> int:
    """Return 1 if calling thread has PRIO_DARWIN_BG set, 0 if not, -1 if unsupported."""
    if _DARWIN_LIBC is None:
        return -1
    ctypes.set_errno(0)
    return int(_DARWIN_LIBC.getpriority(PRIO_DARWIN_THREAD, 0))


def apply_thread_qos_tier(
    tier: QosTier,
    *,
    allow_darwin_bg_idle_only: bool = False,
    apply_explicit_iopol: bool = False,
) -> QosApplyResult:
    """Apply the harmonized UP7-P11 v3 QoS x Disk-IOPOL policy to the calling thread.

    PRIO_DARWIN_BG is strictly forbidden on Tiers 0..3 (prevents IOPOL_SCOPE_DARWIN_BG=4
    sleep throttling, serial >=2 MiB read splitting, and wiping qos_class to 0x0).

    Empirical macOS 27.2.1 kernel finding: calling setiopolicy_np(IOPOL_TYPE_DISK,
    IOPOL_SCOPE_THREAD, ...) permanently wipes pthread_get_qos_class_np() to 0x0 and
    causes subsequent pthread_set_qos_class_self_np() calls to fail with EPERM (1).
    Therefore, by default we set pthread QoS alone and let XNU derive the disk I/O tier
    cleanly without wiping qos_class_self().
    """
    spec = TIER_SPECS[tier]
    want_bg = bool(allow_darwin_bg_idle_only and tier is QosTier.TIER4_IDLE_ONLY)
    if _DARWIN_LIBC is None:
        return QosApplyResult(
            tier=tier,
            supported=False,
            qos_rc=0,
            iopol_rc=0,
            darwin_bg_rc=0,
            applied_qos_class=0,
            applied_iopol=-1,
            used_darwin_bg=False,
        )

    qos_rc = int(_DARWIN_LIBC.pthread_set_qos_class_self_np(spec.qos_class, 0))
    iopol_rc = 0
    if apply_explicit_iopol:
        iopol_rc = int(
            _DARWIN_LIBC.setiopolicy_np(
                IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, spec.disk_iopol
            )
        )
    darwin_bg_rc = 0
    if want_bg:
        darwin_bg_rc = int(_DARWIN_LIBC.setpriority(PRIO_DARWIN_THREAD, 0, PRIO_DARWIN_BG))

    return QosApplyResult(
        tier=tier,
        supported=True,
        qos_rc=qos_rc,
        iopol_rc=iopol_rc,
        darwin_bg_rc=darwin_bg_rc,
        applied_qos_class=get_current_thread_qos_class(),
        applied_iopol=get_current_thread_iopol(),
        used_darwin_bg=want_bg and darwin_bg_rc == 0,
    )


def begin_latency_critical_activity(reason: str = "oMLX Tier-0 serving"):
    """Acquire Foundation NSActivityLatencyCritical token on Darwin (returns token or None)."""
    if sys.platform != "darwin":
        return None
    objc_path = ctypes.util.find_library("objc")
    if not objc_path:
        return None
    try:
        objc = ctypes.CDLL(objc_path)
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        msg_send_obj = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_send_cstr = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
        )(("objc_msgSend", objc))
        msg_send_activity = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p
        )(("objc_msgSend", objc))

        ns_proc_info_cls = objc.objc_getClass(b"NSProcessInfo")
        ns_string_cls = objc.objc_getClass(b"NSString")
        if not ns_proc_info_cls or not ns_string_cls:
            return None
        proc_info = msg_send_obj(ns_proc_info_cls, objc.sel_registerName(b"processInfo"))
        ns_reason = msg_send_cstr(
            ns_string_cls,
            objc.sel_registerName(b"stringWithUTF8String:"),
            reason.encode("utf-8"),
        )
        opts = NS_ACTIVITY_LATENCY_CRITICAL | NS_ACTIVITY_USER_INITIATED_ALLOWING_IDLE_SYSTEM_SLEEP
        token = msg_send_activity(
            proc_info,
            objc.sel_registerName(b"beginActivityWithOptions:reason:"),
            opts,
            ns_reason,
        )
        if token:
            msg_send_obj(token, objc.sel_registerName(b"retain"))
        return token
    except (OSError, AttributeError):
        return None


def end_latency_critical_activity(token) -> None:
    """Release an activity token obtained from begin_latency_critical_activity()."""
    if not token or sys.platform != "darwin":
        return
    objc_path = ctypes.util.find_library("objc")
    if not objc_path:
        return
    try:
        objc = ctypes.CDLL(objc_path)
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        msg_send_obj = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        msg_send_void_arg = ctypes.CFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(("objc_msgSend", objc))
        ns_proc_info_cls = objc.objc_getClass(b"NSProcessInfo")
        if ns_proc_info_cls:
            proc_info = msg_send_obj(ns_proc_info_cls, objc.sel_registerName(b"processInfo"))
            msg_send_void_arg(proc_info, objc.sel_registerName(b"endActivity:"), token)
        msg_send_obj(token, objc.sel_registerName(b"release"))
    except (OSError, AttributeError):
        return


class CriticalKqueueTimer:
    """Low-jitter microsecond timer using kevent(EVFILT_TIMER, NOTE_CRITICAL | NOTE_USECONDS).

    Avoids macOS 27 timer coalescing (2.5 ms -> ~25 us precision) on Darwin.
    Falls back cleanly to monotonic sleep on platforms without select.kqueue.
    """

    def __init__(self, ident: int = 1) -> None:
        self._ident = int(ident)
        self._has_kqueue = hasattr(select, "kqueue") and sys.platform == "darwin"
        self._kq = select.kqueue() if self._has_kqueue else None

    @property
    def uses_kqueue(self) -> bool:
        return self._kq is not None

    def wait_us(self, delay_us: int) -> float:
        """Sleep for delay_us microseconds with NOTE_CRITICAL; returns elapsed microseconds."""
        d_us = max(1, int(delay_us))
        t0 = time.perf_counter_ns()
        if self._kq is not None:
            kev = select.kevent(
                self._ident,
                filter=select.KQ_FILTER_TIMER,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=NOTE_USECONDS | NOTE_CRITICAL,
                data=d_us,
            )
            self._kq.control([kev], 1, max(0.05, (d_us * 1e-6) + 0.05))
        else:
            time.sleep(d_us * 1e-6)
        return (time.perf_counter_ns() - t0) / 1000.0

    def close(self) -> None:
        if self._kq is not None:
            self._kq.close()
            self._kq = None

    def __enter__(self) -> CriticalKqueueTimer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
