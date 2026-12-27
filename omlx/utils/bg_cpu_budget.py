# SPDX-License-Identifier: MIT
"""Split CPU-compute budget controller with P9 reserved permits & Schmitt hysteresis.

PR-ABI-2 canonical stub ready for UP4-P4's live `AppleT6050dCLPC` PD0R hook:
  - Total CPU-compute cap <= 12T (`max_compute_permits=12`).
  - >= 2 reserved `P9` permits (`QOS_CLASS_USER_INTERACTIVE` lane) that background
    callers (P5/P6/P7/NP-7) can NEVER acquire.
  - Split CPU-compute permits: blocking `pread`/futex waits call `lease.io_wait()`
    to release their CPU permit while asleep and re-acquire upon wakeup.
  - Schmitt hysteresis eliminates 275 W bang-bang chatter:
      * Engage `THROTTLED` (`12 -> 6` total, `bg_cap=4`) when `watts > 275.0 W`
        continuously for `>= 2.0 ms`.
      * Engage `CRITICAL` (`6 -> 2` total, `bg_cap=0`, preserving 2 P9 permits!)
        when `watts >= 290.0 W` continuously for `>= 2.0 ms`.
      * Release back down toward `NORMAL` (`12` total, `bg_cap=10`) only after
        `watts < 255.0 W` continuously for `>= 10.0 ms`.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum


class ThrottleState(StrEnum):
    NORMAL = "normal"
    THROTTLED = "throttled"
    CRITICAL = "critical"


@dataclass(frozen=True)
class BgCpuBudgetConfig:
    max_compute_permits: int = 12
    throttled_compute_permits: int = 6
    critical_compute_permits: int = 2
    reserved_p9_permits: int = 2
    power_high_w: float = 275.0
    power_low_w: float = 255.0
    power_critical_w: float = 290.0
    high_hold_ms: float = 2.0
    low_hold_ms: float = 10.0
    critical_hold_ms: float = 2.0

    def __post_init__(self) -> None:
        if not (1 <= self.max_compute_permits <= 12):
            raise ValueError(f"max_compute_permits must be in [1, 12], got {self.max_compute_permits}")
        if not (0 <= self.reserved_p9_permits <= self.max_compute_permits):
            raise ValueError(
                f"reserved_p9_permits ({self.reserved_p9_permits}) must be in [0, {self.max_compute_permits}]"
            )
        if not (
            self.reserved_p9_permits
            <= self.critical_compute_permits
            <= self.throttled_compute_permits
            <= self.max_compute_permits
        ):
            raise ValueError(
                "Permit ladder must satisfy reserved_p9 <= critical <= throttled <= max_compute"
            )
        if not (self.power_low_w < self.power_high_w <= self.power_critical_w):
            raise ValueError(
                "Power thresholds must satisfy power_low_w < power_high_w <= power_critical_w"
            )
        if self.high_hold_ms < 0.0 or self.low_hold_ms < 0.0 or self.critical_hold_ms < 0.0:
            raise ValueError("Hysteresis hold durations must be non-negative")


@dataclass(frozen=True)
class BudgetSnapshot:
    state: ThrottleState
    effective_total_cap: int
    effective_bg_cap: int
    reserved_p9_permits: int
    active_bg_permits: int
    active_p9_permits: int
    active_io_parked: int
    toggles: int
    p9_starved_ticks: int
    p9_max_wait_ms: float
    last_power_w: float | None


class PermitLease:
    """Context-managed permit lease supporting split I/O release via `io_wait()`."""

    def __init__(self, budget: BackgroundCpuBudget, *, is_p9: bool, count: int) -> None:
        self._budget = budget
        self._is_p9 = is_p9
        self._count = count
        self._released = False
        self._parked = False

    @property
    def count(self) -> int:
        return self._count

    @property
    def is_p9(self) -> bool:
        return self._is_p9

    def release(self) -> None:
        self._budget._release(self)

    @contextmanager
    def io_wait(self) -> Iterator[None]:
        """Release CPU-compute permits across a blocking `pread`/futex wait, then re-acquire."""
        self._budget._enter_io_wait(self)
        try:
            yield
        finally:
            self._budget._exit_io_wait(self)

    def __enter__(self) -> PermitLease:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


class BackgroundCpuBudget:
    """Thread-safe <=12T CPU-compute cap with reserved P9 lane & Schmitt hysteresis."""

    def __init__(
        self,
        config: BgCpuBudgetConfig | None = None,
        *,
        clock_ms: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or BgCpuBudgetConfig()
        self._clock_ms = clock_ms or (lambda: time.monotonic() * 1000.0)
        self._cond = threading.Condition(threading.Lock())

        self._state = ThrottleState.NORMAL
        self._active_bg = 0
        self._active_p9 = 0
        self._active_io_parked = 0

        self._toggles = 0
        self._p9_starved_ticks = 0
        self._p9_max_wait_ms = 0.0

        self._last_power_w: float | None = None
        self._last_sample_ms: float | None = None
        self._last_zone: str | None = None
        self._over_high_ms = 0.0
        self._over_crit_ms = 0.0
        self._under_low_ms = 0.0
        self._clpc_hook: Callable[[], float | None] | None = None
        self._clpc_reader: object | None = None
        self._q_eng_active = False

    def _effective_total_cap_locked(self) -> int:
        if self._state is ThrottleState.CRITICAL:
            return self.config.critical_compute_permits
        if self._state is ThrottleState.THROTTLED:
            return self.config.throttled_compute_permits
        return self.config.max_compute_permits

    def _effective_bg_cap_locked(self) -> int:
        return max(0, self._effective_total_cap_locked() - self.config.reserved_p9_permits)

    @property
    def state(self) -> ThrottleState:
        with self._cond:
            return self._state

    @property
    def effective_total_cap(self) -> int:
        with self._cond:
            return self._effective_total_cap_locked()

    @property
    def effective_bg_cap(self) -> int:
        with self._cond:
            return self._effective_bg_cap_locked()

    @property
    def p9_reserved_permits(self) -> int:
        return self.config.reserved_p9_permits

    def register_clpc_hook(self, hook: Callable[[], float | None] | None) -> None:
        """Install UP4-P4's live `AppleT6050dCLPC` PD0R watt reader callback."""
        with self._cond:
            self._clpc_hook = hook

    def attach_clpc_reader(self, reader: object | None) -> None:
        """Attach a `ClpcPowerReader` (UP4-P4 live hook or pure-CPU mock) and wire PD0R polling."""
        with self._cond:
            self._clpc_reader = reader
            if reader is None:
                self._clpc_hook = None
            else:
                self._clpc_hook = getattr(reader, "read_package_watts", None)
                set_q = getattr(reader, "set_q_eng_active", None)
                if callable(set_q):
                    set_q(self._q_eng_active)

    def register_q_eng_active(self, active: bool) -> None:
        """Register whether the Engram queue (`q_eng`) is currently active (UP4-P4)."""
        with self._cond:
            self._q_eng_active = bool(active)
            reader = self._clpc_reader
        if reader is not None:
            set_q = getattr(reader, "set_q_eng_active", None)
            if callable(set_q):
                set_q(bool(active))

    @property
    def q_eng_active(self) -> bool:
        with self._cond:
            return self._q_eng_active

    def pd0r_below_guard(self, guard_w: float | None = None) -> bool:
        """True if the most recent package-power reading stays below `guard_w` (default 290 W)."""
        limit = self.config.power_critical_w if guard_w is None else float(guard_w)
        with self._cond:
            last_w = self._last_power_w
        if last_w is None:
            return True
        return math.isfinite(last_w) and last_w < limit

    def compute_t_micro_cb_min_ms(self, *, base_floor_ms: float = 2.0) -> float:
        """Compute calibrated DVFS floor `T_microCB_min` (ms) using current PD0R & `q_eng_active`."""
        from .clpc_power import calibrated_t_micro_cb_min_ms

        with self._cond:
            last_w = self._last_power_w if self._last_power_w is not None else 0.0
            q_eng = self._q_eng_active
        return calibrated_t_micro_cb_min_ms(
            last_w,
            q_eng_active=q_eng,
            base_floor_ms=base_floor_ms,
            high_w=self.config.power_high_w,
            critical_w=self.config.power_critical_w,
        )

    def poll_clpc_once(self, now_ms: float | None = None) -> ThrottleState:
        """Read one package-power sample from the registered CLPC hook, if any."""
        with self._cond:
            hook = self._clpc_hook
        if hook is None:
            return self.state
        sample = hook()
        if sample is None:
            return self.state
        return self.update_package_power(sample, now_ms=now_ms)

    def update_package_power(self, watts: float, now_ms: float | None = None) -> ThrottleState:
        """Advance the Schmitt hysteresis state machine using a PD0R power reading."""
        if not math.isfinite(watts) or watts < 0.0:
            return self.state

        ts = self._clock_ms() if now_ms is None else float(now_ms)
        cfg = self.config
        with self._cond:
            if self._last_sample_ms is None:
                dt = 0.0
            else:
                dt = max(0.0, ts - self._last_sample_ms)
            self._last_sample_ms = ts
            self._last_power_w = float(watts)

            prev = self._state
            prev_zone = self._last_zone
            if watts >= cfg.power_critical_w:
                zone = "crit"
                self._over_crit_ms = (self._over_crit_ms + dt) if prev_zone == "crit" else 0.0
                self._over_high_ms = (self._over_high_ms + dt) if prev_zone in ("high", "crit") else 0.0
                self._under_low_ms = 0.0
                if self._state is not ThrottleState.CRITICAL and self._over_crit_ms >= cfg.critical_hold_ms:
                    self._state = ThrottleState.CRITICAL
            elif watts > cfg.power_high_w:
                zone = "high"
                self._over_high_ms = (self._over_high_ms + dt) if prev_zone in ("high", "crit") else 0.0
                self._over_crit_ms = 0.0
                self._under_low_ms = 0.0
                if self._state is ThrottleState.NORMAL and self._over_high_ms >= cfg.high_hold_ms:
                    self._state = ThrottleState.THROTTLED
            elif watts < cfg.power_low_w:
                zone = "low"
                self._under_low_ms = (self._under_low_ms + dt) if prev_zone == "low" else 0.0
                self._over_high_ms = 0.0
                self._over_crit_ms = 0.0
                if self._state is not ThrottleState.NORMAL and self._under_low_ms >= cfg.low_hold_ms:
                    self._state = ThrottleState.NORMAL
            else:
                # Hysteresis deadband [power_low_w, power_high_w]: hold current state, reset timers.
                zone = "band"
                self._over_high_ms = 0.0
                self._over_crit_ms = 0.0
                self._under_low_ms = 0.0
            self._last_zone = zone

            if self._state is not prev:
                self._toggles += 1
                self._cond.notify_all()
            return self._state

    def _can_acquire_bg_locked(self, count: int) -> bool:
        bg_cap = self._effective_bg_cap_locked()
        total_cap = self._effective_total_cap_locked()
        return (self._active_bg + count <= bg_cap) and (self._active_bg + self._active_p9 + count <= total_cap)

    def _can_acquire_p9_locked(self, count: int) -> bool:
        if self._active_p9 + count <= self.config.reserved_p9_permits:
            return True
        return self._active_p9 + self._active_bg + count <= self._effective_total_cap_locked()

    def acquire_bg(self, count: int = 1, timeout_s: float | None = None) -> PermitLease:
        if count <= 0:
            raise ValueError(f"permit count must be >= 1, got {count}")
        max_bg = self.config.max_compute_permits - self.config.reserved_p9_permits
        if count > max_bg:
            raise ValueError(f"background request ({count}) exceeds non-reserved cap ({max_bg})")

        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, timeout_s))
        with self._cond:
            while not self._can_acquire_bg_locked(count):
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError("Timed out waiting for background CPU permits")
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            self._active_bg += count
            return PermitLease(self, is_p9=False, count=count)

    def acquire_p9(self, count: int = 1, timeout_s: float | None = None) -> PermitLease:
        if count <= 0:
            raise ValueError(f"permit count must be >= 1, got {count}")
        if count > self.config.max_compute_permits:
            raise ValueError(f"P9 request ({count}) exceeds max_compute_permits ({self.config.max_compute_permits})")

        t0 = self._clock_ms()
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, timeout_s))
        waited = False
        with self._cond:
            while not self._can_acquire_p9_locked(count):
                waited = True
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        self._p9_starved_ticks += 1
                        wait_ms = max(0.0, self._clock_ms() - t0)
                        if wait_ms > self._p9_max_wait_ms:
                            self._p9_max_wait_ms = wait_ms
                        raise TimeoutError("Timed out waiting for P9 CPU permits")
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            if waited:
                self._p9_starved_ticks += 1
                wait_ms = max(0.0, self._clock_ms() - t0)
                if wait_ms > self._p9_max_wait_ms:
                    self._p9_max_wait_ms = wait_ms
            self._active_p9 += count
            return PermitLease(self, is_p9=True, count=count)

    def _release(self, lease: PermitLease) -> None:
        with self._cond:
            if lease._released:
                return
            lease._released = True
            if lease._parked:
                lease._parked = False
                self._active_io_parked = max(0, self._active_io_parked - lease._count)
            elif lease._is_p9:
                self._active_p9 = max(0, self._active_p9 - lease._count)
            else:
                self._active_bg = max(0, self._active_bg - lease._count)
            self._cond.notify_all()

    def _enter_io_wait(self, lease: PermitLease) -> None:
        with self._cond:
            if lease._released:
                raise RuntimeError("Cannot call io_wait() on a released PermitLease")
            if lease._parked:
                raise RuntimeError("PermitLease is already parked in io_wait()")
            if lease._is_p9:
                self._active_p9 = max(0, self._active_p9 - lease._count)
            else:
                self._active_bg = max(0, self._active_bg - lease._count)
            self._active_io_parked += lease._count
            lease._parked = True
            self._cond.notify_all()

    def _exit_io_wait(self, lease: PermitLease) -> None:
        with self._cond:
            if lease._released or not lease._parked:
                return
            count = lease._count
            if lease._is_p9:
                while not self._can_acquire_p9_locked(count):
                    self._cond.wait()
                # Transition parked -> active atomically ONLY after wait() succeeds.
                self._active_io_parked = max(0, self._active_io_parked - count)
                self._active_p9 += count
            else:
                while not self._can_acquire_bg_locked(count):
                    self._cond.wait()
                # Transition parked -> active atomically ONLY after wait() succeeds.
                self._active_io_parked = max(0, self._active_io_parked - count)
                self._active_bg += count
            lease._parked = False

    def snapshot(self) -> BudgetSnapshot:
        with self._cond:
            return BudgetSnapshot(
                state=self._state,
                effective_total_cap=self._effective_total_cap_locked(),
                effective_bg_cap=self._effective_bg_cap_locked(),
                reserved_p9_permits=self.config.reserved_p9_permits,
                active_bg_permits=self._active_bg,
                active_p9_permits=self._active_p9,
                active_io_parked=self._active_io_parked,
                toggles=self._toggles,
                p9_starved_ticks=self._p9_starved_ticks,
                p9_max_wait_ms=self._p9_max_wait_ms,
                last_power_w=self._last_power_w,
            )


__all__ = [
    "BgCpuBudgetConfig",
    "BackgroundCpuBudget",
    "BudgetSnapshot",
    "PermitLease",
    "ThrottleState",
]
