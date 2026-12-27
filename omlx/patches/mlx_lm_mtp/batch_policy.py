# SPDX-License-Identifier: Apache-2.0
"""Choose draft depth from whole-batch work and measured ordinary decode."""

import os
from collections import deque
from statistics import median


def _dspark_conf_sched_enabled() -> bool:
    raw = os.environ.get("OMLX_DSPARK_CONFIDENCE_SCHED")
    return raw is not None and raw.strip().lower() not in ("", "0", "false", "no", "off")

# Four decisions in a row with MTP below this fraction of ordinary decode
# (expected tokens per ms) park at once instead of after 16 losing ones.
_CLEAR_LOSS = 0.9
_PRIOR = 0.8


class BatchPolicy:
    """A policy belongs to one UID cohort, never to a model or single row.

    Costs include the complete batch call. Acceptance is pooled by conditional
    prefix reach, so rows with different accepted lengths contribute once each.
    Ordinary decode supplies its own baseline; depth-zero MTP is not a proxy.
    """

    def __init__(self, uids, max_depth, *, fixed=False, fast_dspark=False):
        self.uids = tuple(uids)
        self.batch_size = len(self.uids)
        self.max_depth = max(1, max_depth)
        self.fast_dspark = bool(fast_dspark)
        # Wave 24: For embedded DSpark B>=4 cohorts, start at d=3 (R=4) instead of max_depth (R=6)
        # and probe unimodally ([3, 2, 4, 5, 1]) so B=4/B=8 lock onto R=3/R=4 in 4-6 steps.
        if self.fast_dspark and not fixed and self.batch_size >= 4 and self.max_depth >= 4:
            self.cur = 3
        else:
            self.cur = self.max_depth
        # A fixed policy drafts max_depth every cycle: no ordinary-decode
        # calibration, no depth search and no parking. A fixed MTP depth and
        # a block drafter that verifies its whole block use it.
        self.fixed = bool(fixed)
        fast_cal = _dspark_conf_sched_enabled()
        self.standard = deque(maxlen=8)
        if self.fast_dspark:
            self.standard_warmup = 0
            self._std_target = 1
            self._probe_target = 2
        else:
            self.standard_warmup = 1 if fast_cal else 2
            self._std_target = 2 if fast_cal else 3
            self._probe_target = 2 if fast_cal else 3
        self.costs = {}
        self._skipped_depths = set()
        self.acceptance = [_PRIOR] * self.max_depth
        self.reached = [0] * self.max_depth
        self.losing = 0
        self.clear_losing = 0
        self.cooldown = 64 if _dspark_conf_sched_enabled() else 128
        self.remaining = 0
        # Measured MTP decisions since activation or the last park.
        self.decisions = 0
        self.elapsed_ms = 0.0
        self.last_probe_ms = 0.0
        self.last_seen = {}
        self.finished_at = None
        self.last_mode = None
        self._timing_interrupted = False

    def cohort_key(self) -> tuple[int, int, bool, bool]:
        """UID-independent cohort shape key so same-size rotations keep policy state."""
        return (self.batch_size, self.max_depth, self.fixed, self.fast_dspark)

    def rebind_uids(self, uids) -> None:
        """Update active UIDs for a same-size cohort without discarding calibration."""
        new_uids = tuple(uids)
        self.uids = new_uids
        self.batch_size = len(new_uids)

    def interrupt_timing(self):
        self._timing_interrupted = True

    def cycle_time_ms(self, mode, started, finished):
        # Between calls, the scheduler handles responses while the previously
        # dispatched MLX work may still run. Include that interval exactly
        # once, rather than timing only the host's wait inside next().
        begin = self.finished_at if self.last_mode == mode else started
        self.finished_at = finished
        self.last_mode = mode
        if self._timing_interrupted:
            # Prefill may have consumed pending decode work as well as wall time.
            self._timing_interrupted = False
            return None
        return max(0.0, (finished - begin) * 1000)

    def needs_standard(self):
        if self.fixed:
            return False
        return self.standard_warmup > 0 or len(self.standard) < self._std_target or self.remaining > 0

    def observe_standard(self, milliseconds):
        if milliseconds is not None:
            if self.standard_warmup:
                self.standard_warmup -= 1
            else:
                self.standard.append(max(1e-6, milliseconds))
        if self.remaining:
            self.remaining -= 1
            if not self.remaining:
                self.costs.clear()
                self.last_seen.clear()
                self.acceptance = [_PRIOR] * self.max_depth
                self.reached = [0] * self.max_depth
                self.cur = self.max_depth
                self.losing = 0

    def inherit_shrink(self, prev):
        """Carry over calibrated standard baseline, acceptance, and scaled depth costs on cohort
        shrink (B_new < B_old) so remaining requests stay locked on the optimal MTP depth without
        batch-standard-calibration teardown OR post-shrink depth re-probing."""
        if self.fixed or not prev.standard or prev.needs_standard():
            return
        b_old = max(1, len(prev.uids))
        b_new = max(1, len(self.uids))
        if b_new >= b_old:
            return
        scale = (b_new / b_old) ** 0.55
        self.standard.clear()
        for ms in prev.standard:
            self.standard.append(max(1e-6, ms * scale))
        self.standard_warmup = 0
        k = min(self.max_depth, prev.max_depth)
        for i in range(k):
            self.acceptance[i] = prev.acceptance[i]
            self.reached[i] = max(1, prev.reached[i] // 2)
        self._skipped_depths = {
            d for d in getattr(prev, "_skipped_depths", ()) if 1 <= d <= self.max_depth
        }
        self.costs.clear()
        self.last_seen.clear()
        for d, dq in prev.costs.items():
            if 1 <= d <= self.max_depth and dq:
                est_ms = max(1e-6, median(dq) * scale)
                self.costs[d] = deque([est_ms] * self._probe_target, maxlen=8)
                self.last_seen[d] = 0.0
        # If prev already finished probing, mark any unmeasured depths as skipped so shrink
        # doesn't waste steps re-probing depths prev already ruled out.
        if self.costs and prev.decisions > 0:
            for d in range(1, self.max_depth + 1):
                if d not in self.costs:
                    self._skipped_depths.add(d)
        if self.costs:
            self.cur = max(self.costs, key=self.score)
        else:
            self.cur = max(1, min(prev.cur, self.max_depth))

    def score(self, depth):
        if depth == 0:
            return len(self.uids) / median(self.standard) if self.standard else 0.0
        costs = self.costs.get(depth)
        if not costs:
            return 0.0
        expected = reach = 1.0
        for probability in self.acceptance[:depth]:
            reach *= probability
            expected += reach
        if _dspark_conf_sched_enabled() and len(costs) == 2:
            lo, hi = min(costs), max(costs)
            cost_ms = lo if hi > lo * 1.35 else median(costs)
        else:
            cost_ms = median(costs)
        return len(self.uids) * expected / cost_ms

    def observe_mtp(self, depth, accepted, milliseconds, *, stable):
        if depth > len(self.reached):
            extra = depth - len(self.reached)
            self.reached.extend([0] * extra)
            self.acceptance.extend([0.5] * extra)
        for position in range(depth):
            reached = sum(count >= position for count in accepted)
            if not reached:
                break
            rate = sum(count > position for count in accepted) / reached
            self.reached[position] += 1
            weight = max(0.08, 1.0 / (self.reached[position] + 1))
            self.acceptance[position] += weight * (rate - self.acceptance[position])
        if milliseconds is None or self.fixed:
            return
        self.elapsed_ms += milliseconds
        # A depth transition combines the previous asynchronous head and a new
        # CPU dispatch shape. Wait for a complete cycle at the same depth.
        if not stable:
            return
        self.costs.setdefault(depth, deque(maxlen=8)).append(max(1e-6, milliseconds))
        self.last_seen[depth] = self.elapsed_ms
        # Wave 24: Unimodal early-stopping for embedded DSpark B>=4 cohorts.
        if self.fast_dspark and len(self.uids) >= 4 and self.max_depth >= 4:
            probe_order = [3, 2, 4] + list(range(5, self.max_depth + 1)) + [1]
            if (
                len(self.costs.get(2, ())) >= self._probe_target
                and len(self.costs.get(3, ())) >= self._probe_target
                and self.score(2) > self.score(3) * 1.03
            ):
                for d_hi in range(4, self.max_depth + 1):
                    self._skipped_depths.add(d_hi)
            if (
                len(self.costs.get(3, ())) >= self._probe_target
                and len(self.costs.get(4, ())) >= self._probe_target
                and self.score(4) < self.score(3) * 0.97
            ):
                for d_hi in range(5, self.max_depth + 1):
                    self._skipped_depths.add(d_hi)
        else:
            probe_order = list(range(self.max_depth, 0, -1))
        pending = [
            d
            for d in probe_order
            if d <= self.max_depth
            and d not in self._skipped_depths
            and len(self.costs.get(d, ())) < self._probe_target
        ]
        # Skip probing d=1 (lowest acceptance) once d>=2 already clearly beats ordinary decode.
        if (
            pending == [1]
            and self.max_depth >= 2
            and (self.fast_dspark or _dspark_conf_sched_enabled())
            and self.score(2) >= self.score(0) * 1.15
        ):
            self._skipped_depths.add(1)
            pending = []
        if pending:
            self.cur = pending[0]
            return
        self.decisions += 1
        measured = [d for d in range(1, self.max_depth + 1) if self.costs.get(d)]
        best = max(measured, key=self.score) if measured else self.cur
        if self.score(best) > self.score(self.cur) * 1.03:
            self.cur = best
        margin = 1.02 if _dspark_conf_sched_enabled() else 1.03
        self.losing = self.losing + 1 if self.score(best) <= self.score(0) * margin else 0
        # A clear loss needs no long streak: at 8 rows on Qwen3.8-Flash-Next
        # the best depth reaches about 0.86x ordinary decode (M5 Ultra).
        clear_thresh = 0.85 if _dspark_conf_sched_enabled() else _CLEAR_LOSS
        clear = self.score(best) < self.score(0) * clear_thresh
        self.clear_losing = self.clear_losing + 1 if clear else 0
        # Refresh stale alternatives without probing on every decision.
        if self.elapsed_ms - self.last_probe_ms >= 1000:
            rival = min(self.last_seen, key=self.last_seen.get)
            stale = self.elapsed_ms - self.last_seen[rival]
            if rival != self.cur and (
                self.score(rival) * 1.15 >= self.score(best) or stale >= 5000
            ):
                self.cur = rival
                self.last_probe_ms = self.elapsed_ms

    def should_park(self):
        lose_limit = 24 if _dspark_conf_sched_enabled() else 16
        clear_limit = 6 if _dspark_conf_sched_enabled() else 4
        return not self.fixed and (self.losing >= lose_limit or self.clear_losing >= clear_limit)

    def park(self):
        self.start_parked(self.cooldown)
        self.standard_warmup = 2
        self.losing = 0
        self.clear_losing = 0

    def start_parked(self, cooldown, next_cooldown=None):
        """Decode ordinarily for ``cooldown`` steps before measuring MTP again.

        ``next_cooldown`` is the cooldown of the next park (default: twice
        this one, up to 4096 steps).
        """
        self.remaining = cooldown
        self.cooldown = (
            min(4096, cooldown * 2) if next_cooldown is None else next_cooldown
        )
        self.decisions = 0

    def held_up(self):
        """Whether MTP ran long enough in this cohort without being parked."""
        return not self.fixed and self.decisions >= 32


class ParkMemory:
    """Parking verdicts of one model that outlive a cohort.

    Every join or finish starts a new cohort policy, which would measure
    ordinary decode and MTP again from scratch. Where MTP just lost at k rows,
    a new cohort of at least k rows starts parked (MTP does not get cheaper
    per row as rows are added) for what is left of that park. The park runs
    on one clock per model, counted in batched decode steps of any cohort,
    so cohorts that come and go neither restart nor extend it: once it
    expires, the next cohort measures MTP again, and if MTP loses again it
    parks for the doubled cooldown the verdict recorded, so the backoff
    grows across cohorts as it does within one. A cohort where MTP held up
    for 32 measured decisions clears the verdicts it contradicts (those at
    its row count or fewer).
    """

    def __init__(self):
        self.clock = 0
        # rows -> (clock value the park ends at, cooldown of the next park)
        self._verdicts = {}
        # Wave 24: rows -> calibrated standard ordinary-decode median ms (for fast_dspark cohorts)
        self._standard_ms = {}

    def tick(self):
        """Count one batched decode step (ordinary or MTP) of this model."""
        self.clock += 1

    def seed(self, policy):
        if policy.fixed:
            return
        rows = len(policy.uids)
        verdicts = [verdict for k, verdict in self._verdicts.items() if k <= rows]
        if verdicts:
            until = max(until for until, _ in verdicts)
            cooldown = max(cooldown for _, cooldown in verdicts)
            if until > self.clock:
                policy.start_parked(until - self.clock, next_cooldown=cooldown)
                return
            policy.cooldown = cooldown
        if getattr(policy, "fast_dspark", False) and not policy.remaining:
            cached_std = self._standard_ms.get(rows)
            if cached_std is not None and not policy.standard:
                policy.standard.append(cached_std)
                policy.standard_warmup = 0

    def parked(self, policy):
        self._verdicts[len(policy.uids)] = (
            self.clock + policy.remaining,
            policy.cooldown,
        )

    def retired(self, policy):
        if policy.standard and not policy.needs_standard():
            self._standard_ms[len(policy.uids)] = median(policy.standard)
        if policy.held_up():
            rows = len(policy.uids)
            for k in [k for k in self._verdicts if k <= rows]:
                del self._verdicts[k]
