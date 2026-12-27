# SPDX-License-Identifier: Apache-2.0
"""Lock-free-style Single-Producer Single-Consumer (SPSC) egress ring buffer.

Implements UP4-P9 (RT2-D5-16):
  - Decouples `collector_merge` (33.2-153.8 us) from the critical decode turnaround
    path by accepting lightweight `(slot_id, tok_id, flags)` tuples in ~5 us
    with zero locks and zero `dataclasses.replace()` allocations on the hot push.
  - Power-of-two capacity using bitmask wrap-around indexing (O(1) push/pop/drain).
  - Non-blocking push reports backpressure via `False` (never silently drops
    when caller checks return value; tracks `overflow_count`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

EgressEntry = Tuple[int, int, int, Any]  # (slot_id, tok_id, flags, payload)

EGRESS_FLAG_NONE = 0
EGRESS_FLAG_FINISHED = 1 << 0
EGRESS_FLAG_ERROR = 1 << 1
EGRESS_FLAG_TOOL_CALL = 1 << 2
EGRESS_FLAG_FIRST_TEXT = 1 << 3


@dataclass(frozen=True)
class SPSCEgressStats:
    capacity: int
    size: int
    pushed: int
    popped: int
    overflow_count: int


class SPSCEgressRing:
    """Bounded power-of-two SPSC ring buffer for `(slot_id, tok_id, flags, payload)`."""

    __slots__ = (
        "_cap",
        "_mask",
        "_buf",
        "_head",
        "_tail",
        "_pushed",
        "_popped",
        "_overflow",
    )

    def __init__(self, capacity: int = 4096) -> None:
        if capacity < 2 or (capacity & (capacity - 1)) != 0:
            raise ValueError(f"SPSCEgressRing capacity must be a power of 2 >= 2, got {capacity}")
        self._cap = capacity
        self._mask = capacity - 1
        self._buf: list[Optional[EgressEntry]] = [None] * capacity
        self._head = 0  # written exclusively by consumer
        self._tail = 0  # written exclusively by producer
        self._pushed = 0
        self._popped = 0
        self._overflow = 0

    @property
    def capacity(self) -> int:
        return self._cap

    def __len__(self) -> int:
        return self._tail - self._head

    @property
    def empty(self) -> bool:
        return self._tail == self._head

    @property
    def full(self) -> bool:
        return (self._tail - self._head) >= self._cap

    def try_push(
        self,
        slot_id: int,
        tok_id: int,
        flags: int = EGRESS_FLAG_NONE,
        payload: Any = None,
    ) -> bool:
        """Producer-only O(1) push. Returns False if ring is full (zero silent drop)."""
        tail = self._tail
        if (tail - self._head) >= self._cap:
            self._overflow += 1
            return False
        self._buf[tail & self._mask] = (slot_id, tok_id, flags, payload)
        self._tail = tail + 1
        self._pushed += 1
        return True

    def try_pop(self) -> Optional[EgressEntry]:
        """Consumer-only O(1) pop. Returns None if ring is empty."""
        head = self._head
        if head == self._tail:
            return None
        idx = head & self._mask
        item = self._buf[idx]
        self._buf[idx] = None
        self._head = head + 1
        self._popped += 1
        return item

    def drain_into(self, out: List[EgressEntry], *, max_items: Optional[int] = None) -> int:
        """Consumer-only batched drain into `out`. Returns number of drained items."""
        head = self._head
        tail = self._tail
        avail = tail - head
        if avail <= 0:
            return 0
        count = avail if max_items is None else min(avail, max(0, max_items))
        buf = self._buf
        mask = self._mask
        for i in range(count):
            idx = (head + i) & mask
            item = buf[idx]
            buf[idx] = None
            if item is not None:
                out.append(item)
        self._head = head + count
        self._popped += count
        return count

    def clear(self) -> None:
        head = self._head
        tail = self._tail
        buf = self._buf
        mask = self._mask
        while head != tail:
            buf[head & mask] = None
            head += 1
        self._head = tail

    def stats(self) -> SPSCEgressStats:
        return SPSCEgressStats(
            capacity=self._cap,
            size=self._tail - self._head,
            pushed=self._pushed,
            popped=self._popped,
            overflow_count=self._overflow,
        )


__all__ = [
    "EGRESS_FLAG_ERROR",
    "EGRESS_FLAG_FINISHED",
    "EGRESS_FLAG_FIRST_TEXT",
    "EGRESS_FLAG_NONE",
    "EGRESS_FLAG_TOOL_CALL",
    "EgressEntry",
    "SPSCEgressRing",
    "SPSCEgressStats",
]
