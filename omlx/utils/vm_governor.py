# SPDX-License-Identifier: MIT
"""UP7-P12 Monotone REV6=104 Lyapunov Governor & Atomic Pre-Allocation Slab Gate.

Pure-Python module (ZERO ``mlx`` import) implementing the exact binding
Campaign UP-7 v3 governor invariants:
  - Slab-independent monotone floor: kFloorHard=14.0, kYellowEnter=15.0, kYellowExit=16.0 GiB
    (eliminates 32/24/14 phantom headroom & YELLOW->GREEN reversals on slab growth!).
  - Decoupled feature-shedding watermarks:
      Tier 2 OFF:          avail_clean < 24.0 GiB or active_kv_slabs >= 4
      SAM 4 -> 2 GiB:      avail_clean < 20.0 GiB or active_kv_slabs >= 4
      UP7-P1 radix 256M:   avail_clean < 18.0 GiB or active_kv_slabs >= 4
  - Atomic resv_mu pre-allocation admission gate:
      u_delta = max(0, uncomp_in_comp_bytes - u_base_bytes)
      B_adm = min(iogpu_wired_limit - cur_mtl, avail_clean - 14 GiB) - u_delta - reserved_in_flight
  - Sticky jetsam_limit_known_active latch:
      EMERGENCY on (rem > 0 and rem < 4 GiB) or (latch and rem == 0)
  - Baseline compressor protection:
      C_base_eff = min(C_base_boot, 8.0 GiB) + hard 16.0 GiB fail-closed startup ceiling
      (--allow-high-baseline-compressor overrides startup abort with capped headroom).
  - sys_comp_bytes from sysctl vm.compressor_bytes_used (>= 8 GiB floor before >35% share).
  - Adaptive 250 ms -> 50 ms poll + 0-tick MEMORYPRESSURE wakeup.
  - Exact Set-24 indexer transient charge: 343-344 MiB (<= 4K) / 470-472 MiB (8K).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Literal

GIB = 1024**3
MIB = 1024**2

GovernorState = Literal["GREEN", "YELLOW", "RED", "EMERGENCY"]

# Slab-independent monotone OS headroom floors (GiB)
K_FLOOR_HARD_GIB = 14.0
K_YELLOW_ENTER_GIB = 15.0
K_YELLOW_EXIT_GIB = 16.0
K_FLOOR_HARD_BYTES = int(K_FLOOR_HARD_GIB * GIB)
K_YELLOW_ENTER_BYTES = int(K_YELLOW_ENTER_GIB * GIB)
K_YELLOW_EXIT_BYTES = int(K_YELLOW_EXIT_GIB * GIB)

# Decoupled feature-shedding watermarks (GiB)
K_TIER2_OFF_GIB = 24.0
K_SAM_SHED_2G_GIB = 20.0
K_RADIX_SHED_256M_GIB = 18.0

# Compressor & Jetsam thresholds
K_C_BASE_EFF_MAX_BYTES = 8 * GIB
K_C_ABS_CEILING_BYTES = 16 * GIB
K_C_DELTA_YELLOW_BYTES = int(0.75 * GIB)
K_C_DELTA_YELLOW_EXIT_BYTES = int(0.50 * GIB)
K_C_DELTA_RED_BYTES = int(1.50 * GIB)
K_C_DELTA_HARD_BYTES = 2 * GIB
K_SYS_COMP_SHARE_FLOOR_BYTES = 8 * GIB
K_PROC_COMP_SHARE_LIMIT = 0.35
K_JETSAM_EMERGENCY_BYTES = 4 * GIB
K_C_RATE_FAST_POLL_BYTES_S = 128 * MIB
K_C_RATE_RED_BYTES_S = 512 * MIB
K_IOGPU_WIRED_LIMIT_DEFAULT_BYTES = int(486.399 * GIB)

# Adaptive polling cadences
K_POLL_CALM_S = 0.250
K_POLL_FAST_S = 0.050

# Darwin DISPATCH_MEMORYPRESSURE flags (sys/event.h)
MEMPRESSURE_NORMAL = 0x01
MEMPRESSURE_WARN = 0x02
MEMPRESSURE_CRITICAL = 0x04

# Exact Set-24 native Metal 4.1 indexer transient constants
K_P5_SCORES_4K_BYTES = 128 * MIB
K_P5_SCORES_8K_BYTES = 256 * MIB
K_P5_PREFILL_RING_BYTES = 214 * MIB  # p5_prefill_scratch_bytes(512, true) = 213.994 MiB
K_P5_SPLIT_HIST_BASE_BYTES = 1 * MIB
K_P5_SPLIT_HIST_SK256_BYTES = 2 * MIB


def compute_avail_clean_bytes(
    *,
    free_pages: int,
    speculative_pages: int,
    external_pages: int,
    secluded_pages: int,
    purgeable_pageable_pages: int,
    page_size: int,
) -> int:
    """Exact HOST_VM_INFO64_REV6_COUNT (104) double-count-free available clean RAM formula."""
    ps = max(0, int(page_size))
    free_only = max(0, int(free_pages) - max(0, int(speculative_pages)))
    file_clean = max(0, int(external_pages) - max(0, int(secluded_pages)))
    purge_pg = max(0, int(purgeable_pageable_pages))
    return (free_only + file_clean + purge_pg) * ps


def estimate_v41_set24_indexer_bytes(
    cap_m: int, *, sk_le_256: bool = False
) -> int:
    """Exact native Metal 4.1 Set-24 indexer transient charge.

    Returns 343-344 MiB for cap_m <= 4096 and 470-472 MiB for cap_m > 4096 (8K burst).
    Never returns the bogus 2.00 GiB estimate and must not be double-counted atop Set 24.
    """
    scores = K_P5_SCORES_4K_BYTES if int(cap_m) <= 4096 else K_P5_SCORES_8K_BYTES
    split_hist = (
        K_P5_SPLIT_HIST_SK256_BYTES if sk_le_256 else K_P5_SPLIT_HIST_BASE_BYTES
    )
    return scores + K_P5_PREFILL_RING_BYTES + split_hist


@dataclass(frozen=True)
class FeatureShedDirectives:
    """Monotone feature-shedding directives decoupled from YELLOW/GREEN OS floor."""

    tier2_off: bool
    sam_cap_gib: float
    radix_cap_mib: int


def feature_shed_directives(
    avail_clean_gib: float, active_kv_slabs: int
) -> FeatureShedDirectives:
    """Compute monotone decoupled feature-shedding watermarks."""
    slabs = max(0, int(active_kv_slabs))
    avail = float(avail_clean_gib)
    return FeatureShedDirectives(
        tier2_off=(avail < K_TIER2_OFF_GIB) or (slabs >= 4),
        sam_cap_gib=2.0 if (avail < K_SAM_SHED_2G_GIB or slabs >= 4) else 4.0,
        radix_cap_mib=256 if (avail < K_RADIX_SHED_256M_GIB or slabs >= 4) else 512,
    )


@dataclass(frozen=True)
class VMSnapshot:
    """Unified kernel snapshot feeding the Monotone REV6=104 Lyapunov Governor."""

    avail_clean_bytes: int
    cur_mtl_bytes: int
    iogpu_wired_limit_bytes: int
    sys_comp_bytes: int
    uncomp_in_comp_bytes: int
    proc_comp_bytes: int
    phys_footprint_bytes: int
    limit_bytes_remaining: int
    pageouts: int
    swapouts: int
    timestamp_s: float
    abort_limit_bytes: int = 0
    mem_pressure_flags: int = 0


@dataclass(frozen=True)
class GovernorDecision:
    state: GovernorState
    poll_interval_s: float
    admissible_bytes: int
    comp_delta_bytes: int
    comp_rate_bytes_s: float
    emergency_reason: str
    red_reason: str
    shed: FeatureShedDirectives
    jetsam_limit_known_active: bool


class ReservationToken:
    """Atomic pre-allocation reservation token released idempotently on completion/error."""

    def __init__(
        self, governor: MonotoneLyapunovGovernor, nbytes: int, tag: str
    ) -> None:
        self._gov = governor
        self.nbytes = int(nbytes)
        self.tag = tag
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._gov._release_reservation(self.nbytes)

    def __enter__(self) -> ReservationToken:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.release()


class MonotoneLyapunovGovernor:
    """Thread-safe monotone REV6=104 Lyapunov governor with atomic reservation ledger."""

    def __init__(
        self,
        *,
        c_base_boot_bytes: int,
        u_base_bytes: int = 0,
        hw_mem_bytes: int = 512 * GIB,
        allow_high_baseline_compressor: bool = False,
        has_configured_memlimit: bool = False,
        floor_hard_bytes: int = K_FLOOR_HARD_BYTES,
        yellow_enter_bytes: int = K_YELLOW_ENTER_BYTES,
        yellow_exit_bytes: int = K_YELLOW_EXIT_BYTES,
    ) -> None:
        boot_c = max(0, int(c_base_boot_bytes))
        self._hw_mem_bytes = max(1, int(hw_mem_bytes))
        self._allow_high_baseline = bool(allow_high_baseline_compressor)

        if boot_c > K_C_ABS_CEILING_BYTES and not self._allow_high_baseline:
            raise RuntimeError(
                f"Startup fail-closed: baseline vm_compressor {boot_c / GIB:.2f} GiB "
                f"exceeds 16.00 GiB ceiling (pass --allow-high-baseline-compressor to override)"
            )

        if boot_c > K_C_ABS_CEILING_BYTES:
            self._c_base_eff_bytes = boot_c
            self._comp_abs_ceiling_bytes = min(
                boot_c + K_C_DELTA_HARD_BYTES, int(self._hw_mem_bytes * 0.06)
            )
        else:
            self._c_base_eff_bytes = min(boot_c, K_C_BASE_EFF_MAX_BYTES)
            self._comp_abs_ceiling_bytes = K_C_ABS_CEILING_BYTES

        self._u_base_bytes = max(0, int(u_base_bytes))
        self._floor_hard_bytes = int(floor_hard_bytes)
        self._yellow_enter_bytes = int(yellow_enter_bytes)
        self._yellow_exit_bytes = int(yellow_exit_bytes)

        self._resv_mu = threading.Lock()
        self._reserved_in_flight = 0
        self._state: GovernorState = "GREEN"
        self._jetsam_limit_known_active = bool(has_configured_memlimit)
        self._consec_swapout_ticks = 0
        self._prev_pageouts: int | None = None
        self._prev_swapouts: int | None = None
        self._prev_comp_bytes: int | None = None
        self._prev_ts: float | None = None
        self._last_comp_rate_bytes_s = 0.0
        self._mp_flags_latched = 0

    @property
    def c_base_eff_bytes(self) -> int:
        return self._c_base_eff_bytes

    @property
    def comp_abs_ceiling_bytes(self) -> int:
        return self._comp_abs_ceiling_bytes

    @property
    def jetsam_limit_known_active(self) -> bool:
        with self._resv_mu:
            return self._jetsam_limit_known_active

    @property
    def reserved_in_flight_bytes(self) -> int:
        with self._resv_mu:
            return self._reserved_in_flight

    @property
    def state(self) -> GovernorState:
        with self._resv_mu:
            return self._state

    def on_memory_pressure_event(self, flags: int) -> None:
        """0-tick notification from Darwin DISPATCH_SOURCE_TYPE_MEMORYPRESSURE."""
        f = int(flags)
        with self._resv_mu:
            if f & MEMPRESSURE_CRITICAL:
                self._mp_flags_latched |= MEMPRESSURE_CRITICAL | MEMPRESSURE_WARN
                if self._state != "EMERGENCY":
                    self._state = "RED"
            elif f & MEMPRESSURE_WARN:
                self._mp_flags_latched |= MEMPRESSURE_WARN
                if self._state == "GREEN":
                    self._state = "YELLOW"
            elif f & MEMPRESSURE_NORMAL:
                self._mp_flags_latched = 0

    def _admissible_bytes_locked(self, snap: VMSnapshot) -> int:
        wired_limit = (
            snap.iogpu_wired_limit_bytes
            if snap.iogpu_wired_limit_bytes > 0
            else K_IOGPU_WIRED_LIMIT_DEFAULT_BYTES
        )
        u_delta = max(0, int(snap.uncomp_in_comp_bytes) - self._u_base_bytes)
        wired_room = wired_limit - int(snap.cur_mtl_bytes)
        avail_room = int(snap.avail_clean_bytes) - self._floor_hard_bytes
        return min(wired_room, avail_room) - u_delta - self._reserved_in_flight

    def admissible_bytes(self, snap: VMSnapshot) -> int:
        with self._resv_mu:
            return self._admissible_bytes_locked(snap)

    def _evaluate_locked(
        self, snap: VMSnapshot, *, active_kv_slabs: int = 1
    ) -> GovernorDecision:
        rem = int(snap.limit_bytes_remaining)
        if rem > 0:
            self._jetsam_limit_known_active = True

        po_delta = (
            0
            if self._prev_pageouts is None
            else max(0, int(snap.pageouts) - self._prev_pageouts)
        )
        so_delta = (
            0
            if self._prev_swapouts is None
            else max(0, int(snap.swapouts) - self._prev_swapouts)
        )
        self._prev_pageouts = int(snap.pageouts)
        self._prev_swapouts = int(snap.swapouts)

        if so_delta > 0:
            self._consec_swapout_ticks += 1
        else:
            self._consec_swapout_ticks = 0

        comp_rate = 0.0
        if (
            self._prev_comp_bytes is not None
            and self._prev_ts is not None
            and snap.timestamp_s > self._prev_ts
        ):
            dt = snap.timestamp_s - self._prev_ts
            comp_rate = max(
                0.0, float(int(snap.sys_comp_bytes) - self._prev_comp_bytes) / dt
            )
        self._prev_comp_bytes = int(snap.sys_comp_bytes)
        self._prev_ts = float(snap.timestamp_s)
        self._last_comp_rate_bytes_s = comp_rate

        comp_delta = max(0, int(snap.sys_comp_bytes) - self._c_base_eff_bytes)
        eff_mp = int(snap.mem_pressure_flags) | self._mp_flags_latched
        mp_crit = bool(eff_mp & MEMPRESSURE_CRITICAL)
        mp_warn = bool(eff_mp & MEMPRESSURE_WARN)

        emergency_reason = ""
        if 0 < rem < K_JETSAM_EMERGENCY_BYTES:
            emergency_reason = f"jetsam_remaining_low:{rem}"
        elif self._jetsam_limit_known_active and rem == 0:
            emergency_reason = "jetsam_limit_exceeded_zero"
        elif (
            snap.abort_limit_bytes > 0
            and snap.phys_footprint_bytes >= snap.abort_limit_bytes
        ):
            emergency_reason = "phys_footprint_abort_limit"
        elif self._consec_swapout_ticks >= 2:
            emergency_reason = f"swapouts_consec:{self._consec_swapout_ticks}"
        elif int(snap.sys_comp_bytes) >= self._comp_abs_ceiling_bytes:
            emergency_reason = "compressor_abs_ceiling"

        red_reason = ""
        if comp_delta >= K_C_DELTA_RED_BYTES:
            red_reason = "compressor_delta_red"
        elif comp_rate >= K_C_RATE_RED_BYTES_S:
            red_reason = "compressor_rate_red"
        elif mp_crit:
            red_reason = "memory_pressure_critical"
        elif po_delta > 0:
            red_reason = "pageouts_delta"
        elif so_delta > 0:
            red_reason = "swapouts_delta"
        elif (
            int(snap.sys_comp_bytes) >= K_SYS_COMP_SHARE_FLOOR_BYTES
            and float(snap.proc_comp_bytes) / float(snap.sys_comp_bytes)
            > K_PROC_COMP_SHARE_LIMIT
        ):
            red_reason = "proc_comp_share_gt_35pct"

        if emergency_reason:
            next_state: GovernorState = "EMERGENCY"
        elif red_reason:
            next_state = "RED"
        elif self._state == "GREEN":
            if (
                int(snap.avail_clean_bytes) < self._yellow_enter_bytes
                or comp_delta >= K_C_DELTA_YELLOW_BYTES
                or mp_warn
            ):
                next_state = "YELLOW"
            else:
                next_state = "GREEN"
        else:
            # Hysteresis exit from YELLOW/RED/EMERGENCY back to GREEN requires >= 16 GiB clean
            if (
                int(snap.avail_clean_bytes) >= self._yellow_exit_bytes
                and comp_delta < K_C_DELTA_YELLOW_EXIT_BYTES
                and not mp_warn
            ):
                next_state = "GREEN"
            else:
                next_state = "YELLOW"

        self._state = next_state
        b_adm = self._admissible_bytes_locked(snap)
        poll_s = (
            K_POLL_FAST_S
            if (next_state != "GREEN" or comp_rate >= K_C_RATE_FAST_POLL_BYTES_S)
            else K_POLL_CALM_S
        )
        shed = feature_shed_directives(
            float(snap.avail_clean_bytes) / float(GIB), active_kv_slabs
        )
        return GovernorDecision(
            state=next_state,
            poll_interval_s=poll_s,
            admissible_bytes=b_adm,
            comp_delta_bytes=comp_delta,
            comp_rate_bytes_s=comp_rate,
            emergency_reason=emergency_reason,
            red_reason=red_reason,
            shed=shed,
            jetsam_limit_known_active=self._jetsam_limit_known_active,
        )

    def evaluate(
        self, snap: VMSnapshot, *, active_kv_slabs: int = 1
    ) -> GovernorDecision:
        with self._resv_mu:
            return self._evaluate_locked(snap, active_kv_slabs=active_kv_slabs)

    def try_reserve(
        self,
        req_bytes: int,
        snap: VMSnapshot,
        *,
        tag: str = "",
        active_kv_slabs: int = 1,
    ) -> ReservationToken | None:
        """Atomically admit & reserve ``req_bytes`` before allocating KV/Idx/Set-24/scratch."""
        need = max(0, int(req_bytes))
        with self._resv_mu:
            dec = self._evaluate_locked(snap, active_kv_slabs=active_kv_slabs)
            if dec.state in ("RED", "EMERGENCY"):
                return None
            if int(snap.sys_comp_bytes) > self._comp_abs_ceiling_bytes:
                return None
            if dec.comp_delta_bytes > K_C_DELTA_HARD_BYTES:
                return None
            b_adm = self._admissible_bytes_locked(snap)
            if need > b_adm:
                return None
            self._reserved_in_flight += need
            return ReservationToken(self, need, tag)

    def _release_reservation(self, nbytes: int) -> None:
        with self._resv_mu:
            self._reserved_in_flight = max(0, self._reserved_in_flight - int(nbytes))

    def snapshot_from_os(
        self,
        *,
        cur_mtl_bytes: int = 0,
        iogpu_wired_limit_bytes: int = 0,
        abort_limit_bytes: int = 0,
        mem_pressure_flags: int = 0,
    ) -> VMSnapshot | None:
        """Build a live VMSnapshot from HOST_VM_INFO64_REV6_COUNT (104) + task_vm_info + sysctl."""
        from omlx.utils import proc_memory, psutil_compat

        vm = psutil_compat.get_macos_vm_stats_rev6()
        if vm is None:
            return None
        tvm = proc_memory.get_task_vm_snapshot()
        sys_comp = proc_memory.get_system_compressor_bytes_used()
        if sys_comp <= 0:
            sys_comp = int(vm.get("compressed", 0))
        if iogpu_wired_limit_bytes <= 0:
            iogpu_wired_limit_bytes = proc_memory.get_iogpu_wired_limit_bytes_sysctl()
        phys = int(tvm["phys_footprint"]) if tvm else proc_memory.get_phys_footprint()
        proc_comp = int(tvm["compressed"]) if tvm else 0
        rem = int(tvm["limit_bytes_remaining"]) if tvm else 0
        return VMSnapshot(
            avail_clean_bytes=int(vm["avail_clean"]),
            cur_mtl_bytes=max(0, int(cur_mtl_bytes)),
            iogpu_wired_limit_bytes=max(0, int(iogpu_wired_limit_bytes)),
            sys_comp_bytes=max(0, int(sys_comp)),
            uncomp_in_comp_bytes=max(0, int(vm.get("uncomp_in_comp", 0))),
            proc_comp_bytes=max(0, proc_comp),
            phys_footprint_bytes=max(0, phys),
            limit_bytes_remaining=max(0, rem),
            pageouts=int(vm.get("pageouts", 0)),
            swapouts=int(vm.get("swapouts", 0)),
            timestamp_s=time.monotonic(),
            abort_limit_bytes=max(0, int(abort_limit_bytes)),
            mem_pressure_flags=int(mem_pressure_flags),
        )
