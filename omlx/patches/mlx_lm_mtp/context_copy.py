# SPDX-License-Identifier: Apache-2.0
"""Context-copy drafts for Lightning MTP (prompt lookup & Suffix Automaton).

When the text being written repeats something already in the context (a file
being edited, quoted code, a table, or repeated session boilerplate), the tokens
that followed the earlier occurrence are a better draft than the MTP head can
make. The target model still verifies every draft, so output distribution is
100% exact (greedy bit-identical, sampled exact via one-hot Leviathan/Chen rule).

When ``OMLX_DSPARK_SAM_COPY=1`` is set, ContextCopy upgrades from the 32-candidate
3-gram scan (enter=12, narrow=7, wide@64=15) to an O(1)-per-token online Suffix
Automaton (enter=8, narrow=12 when wide_window, wide@20=15) plus an optional
bounded thread-safe cross-request LRU suffix pool (``OMLX_DSPARK_CROSS_SESSION_COPY=1``).
"""

from __future__ import annotations

import os
import threading
from typing import Dict, List, Optional, Sequence

import numpy as np

MAX_COPY = 15
_NARROW_COPY = 7
_MAX_MATCH = 64
_ENTER_MATCH = 12
_MIN_COPY = 2
_CANDIDATES = 32
_MISSES_BEFORE_QUIET = 4
_QUIET_CYCLES = 8
_KEY_BITS = 20

# SAM / SuffixDecoding gated defaults: enter at 10 with safe k=5 (R=6, 42ms) probe,
# widen to MAX_COPY=15 only on verified streak (self._wide) or >=24-token verbatim match.
_SAM_ENTER_MATCH = 10
_SAM_NARROW_COPY = 5
_SAM_WIDE_MATCH = 24
_SAM_SHARED_CAP = 65536


def sam_copy_enabled() -> bool:
    raw = os.environ.get("OMLX_DSPARK_SAM_COPY")
    return raw is not None and raw.strip().lower() not in ("", "0", "false", "no", "off")


def cross_session_copy_enabled() -> bool:
    raw = os.environ.get("OMLX_DSPARK_CROSS_SESSION_COPY")
    if raw is None:
        return sam_copy_enabled()
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def _key(a: int, b: int, c: int) -> int:
    return (a << (2 * _KEY_BITS)) | (b << _KEY_BITS) | c


class _SuffixAutomaton:
    """Online Suffix Automaton tracking most-recent endpos per equivalence class."""

    __slots__ = ("next", "link", "len", "endpos", "last", "tokens")

    def __init__(self) -> None:
        self.next: List[Dict[int, int]] = [{}]
        self.link: List[int] = [-1]
        self.len: List[int] = [0]
        self.endpos: List[int] = [-1]
        self.last: int = 0
        self.tokens: List[int] = []

    def reset(self) -> None:
        self.next = [{}]
        self.link = [-1]
        self.len = [0]
        self.endpos = [-1]
        self.last = 0
        self.tokens = []

    def extend(self, toks: Sequence[int]) -> None:
        nxt = self.next
        lnk = self.link
        lng = self.len
        ep = self.endpos
        arr = self.tokens
        last = self.last
        for raw_t in toks:
            t = int(raw_t)
            pos = len(arr)
            arr.append(t)
            cur = len(nxt)
            nxt.append({})
            lnk.append(0)
            lng.append(lng[last] + 1)
            ep.append(pos)
            p = last
            while p != -1 and t not in nxt[p]:
                nxt[p][t] = cur
                p = lnk[p]
            if p == -1:
                lnk[cur] = 0
            else:
                q = nxt[p][t]
                if lng[p] + 1 == lng[q]:
                    lnk[cur] = q
                else:
                    clone = len(nxt)
                    nxt.append(dict(nxt[q]))
                    lnk.append(lnk[q])
                    lng.append(lng[p] + 1)
                    ep.append(ep[q])
                    while p != -1 and nxt[p].get(t) == q:
                        nxt[p][t] = clone
                        p = lnk[p]
                    lnk[q] = clone
                    lnk[cur] = clone
            last = cur
        self.last = last

    def query_earlier(
        self,
        tail: Sequence[int],
        *,
        min_len: int,
        max_look: int = _MAX_MATCH,
        exclude_end: bool = True,
    ) -> tuple[int, int]:
        """Longest suffix of ``tail`` present strictly before current stream end."""
        if not self.tokens or len(tail) < min_len:
            return 0, -1
        cur_end = len(self.tokens) - 1
        nxt = self.next
        lnk = self.link
        lng = self.len
        ep = self.endpos
        v = 0
        length = 0
        start = max(0, len(tail) - max_look)
        for i in range(start, len(tail)):
            t = int(tail[i])
            while v != -1 and t not in nxt[v]:
                v = lnk[v]
                if v != -1:
                    length = lng[v]
            if v == -1:
                v = 0
                length = 0
            else:
                v = nxt[v][t]
                length += 1
        u = v
        l = length
        while u > 0 and l >= min_len:
            pos = ep[u]
            if pos >= 0 and (not exclude_end or pos < cur_end) and pos + 1 < len(self.tokens):
                return l, pos
            u = lnk[u]
            if u > 0:
                l = min(l, lng[u])
        return 0, -1


class _SharedSuffixPool:
    """Thread-safe bounded cross-request suffix pool (SuffixDecoding style)."""

    def __init__(self, cap: int = _SAM_SHARED_CAP) -> None:
        self._cap = int(cap)
        self._lock = threading.Lock()
        self._sam = _SuffixAutomaton()

    def clear(self) -> None:
        with self._lock:
            self._sam.reset()

    def append(self, toks: Sequence[int]) -> None:
        if not toks:
            return
        with self._lock:
            if len(self._sam.tokens) + len(toks) > self._cap:
                keep = self._sam.tokens[-(self._cap // 2) :] if self._cap >= 2 else []
                self._sam.reset()
                if keep:
                    self._sam.extend(keep)
            self._sam.extend(toks)

    def propose(self, tail: Sequence[int], min_len: int, take: int) -> tuple[int, List[int]]:
        with self._lock:
            mlen, mend = self._sam.query_earlier(
                tail, min_len=min_len, max_look=_MAX_MATCH, exclude_end=False
            )
            if mlen < min_len or mend < 0:
                return 0, []
            end_pos = mend + 1
            if end_pos >= len(self._sam.tokens):
                return 0, []
            return mlen, list(self._sam.tokens[end_pos : end_pos + take])


_SHARED_POOL = _SharedSuffixPool()


def reset_shared_suffix_pool() -> None:
    """Clear cross-request suffix pool (for deterministic tests / benchmarks)."""
    _SHARED_POOL.clear()


class ContextCopy:
    """Suffix lookup over one request's committed tokens (3-gram or Suffix Automaton)."""

    def __init__(self, wide_window: bool = False, *, use_sam: Optional[bool] = None) -> None:
        self._wide_window = wide_window
        self._use_sam = sam_copy_enabled() if use_sam is None else bool(use_sam)
        self._cross_session = cross_session_copy_enabled() if self._use_sam else False
        self._ids: List[int] = []
        self._sorted_keys = np.zeros(0, dtype=np.int64)
        self._sorted_ends = np.zeros(0, dtype=np.int64)
        self._recent: Dict[int, List[int]] = {}
        self._sam: Optional[_SuffixAutomaton] = _SuffixAutomaton() if self._use_sam else None
        self._misses = 0
        self._quiet = 0
        self._wide = False

    @property
    def wide_window(self) -> bool:
        return self._wide_window

    @property
    def use_sam(self) -> bool:
        return self._use_sam

    def _rebuild(self, history: Sequence[int]) -> None:
        self._ids = [int(t) for t in history]
        self._recent = {}
        if self._use_sam:
            assert self._sam is not None
            self._sam.reset()
            # Cap initial SAM index to last 32K prompt tokens so 250K prompts stay <5ms
            if len(self._ids) > 32768:
                self._sam.extend(self._ids[-32768:])
            else:
                self._sam.extend(self._ids)
            if self._cross_session and self._ids:
                _SHARED_POOL.append(self._ids[-1024:])
            return
        if len(history) < 3:
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            return
        t = np.asarray(history, dtype=np.int64)
        keys = (t[:-2] << (2 * _KEY_BITS)) | (t[1:-1] << _KEY_BITS) | t[2:]
        order = np.argsort(keys, kind="stable")
        self._sorted_keys = keys[order]
        self._sorted_ends = order + 2

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        ids = self._ids
        n_ids, n_hist = len(ids), len(history)
        can_append_delta = (
            0 < n_ids < n_hist
            and (n_hist - n_ids) <= 4096
            and int(ids[0]) == int(history[0])
            and int(ids[-1]) == int(history[n_ids - 1])
            and int(ids[n_ids // 2]) == int(history[n_ids // 2])
        )
        if can_append_delta:
            delta = [int(t) for t in history[n_ids:]]
            rebuilt = False
            if self._use_sam:
                assert self._sam is not None
                ids.extend(delta)
                self._sam.extend(delta)
                if self._cross_session and delta:
                    _SHARED_POOL.append(delta)
            else:
                recent = self._recent
                for token in delta:
                    ids.append(token)
                    end = len(ids) - 1
                    if end >= 2:
                        gram = _key(ids[end - 2], ids[end - 1], token)
                        bucket = recent.get(gram)
                        if bucket is None:
                            recent[gram] = [end]
                        else:
                            bucket.append(end)
        else:
            rebuilt = n_ids != n_hist or (ids and history and ids[-1] != history[-1])
            if rebuilt:
                self._rebuild(history)
                ids = self._ids
        if self._use_sam:
            assert self._sam is not None
            comm_list = [int(t) for t in committed]
            ids.extend(comm_list)
            self._sam.extend(comm_list)
            if self._cross_session and comm_list:
                _SHARED_POOL.append(comm_list)
            return bool(rebuilt)
        recent = self._recent
        for token in committed:
            ids.append(token)
            end = len(ids) - 1
            if end >= 2:
                key = _key(ids[end - 2], ids[end - 1], token)
                bucket = recent.get(key)
                if bucket is None:
                    recent[key] = [end]
                else:
                    bucket.append(end)
        return bool(rebuilt)

    def propose(self, limit: int, wide_limit: int | None = None) -> List[int]:
        if self._quiet:
            self._quiet -= 1
            return []
        ids = self._ids
        n = len(ids)
        if self._use_sam:
            assert self._sam is not None
            if limit < _MIN_COPY or n <= _SAM_ENTER_MATCH:
                return []
            mlen, mend = self._sam.query_earlier(
                ids, min_len=_SAM_ENTER_MATCH, max_look=_MAX_MATCH, exclude_end=True
            )
            max_take = min(limit if wide_limit is None else wide_limit, MAX_COPY)
            cand_toks: List[int] = []
            if mlen >= _SAM_ENTER_MATCH and mend >= 0:
                if self._wide_window and (self._wide or mlen >= _SAM_WIDE_MATCH):
                    take = max_take
                else:
                    take = min(max_take if self._wide_window else limit, _SAM_NARROW_COPY)
                cand_toks = list(self._sam.tokens[mend + 1 : mend + 1 + take])
            if self._cross_session:
                g_take = max_take if self._wide_window else min(limit, _SAM_NARROW_COPY)
                gmlen, gtoks = _SHARED_POOL.propose(ids, _SAM_ENTER_MATCH, g_take)
                if gmlen > mlen and len(gtoks) >= _MIN_COPY:
                    if not (self._wide_window and (self._wide or gmlen >= _SAM_WIDE_MATCH)):
                        cap = min(max_take if self._wide_window else limit, _SAM_NARROW_COPY)
                        gtoks = gtoks[:cap]
                    cand_toks = gtoks
            return cand_toks if len(cand_toks) >= _MIN_COPY else []

        if limit < _MIN_COPY or n <= _ENTER_MATCH:
            return []
        key = _key(ids[-3], ids[-2], ids[-1])
        candidates = list(reversed(self._recent.get(key, ())))
        if len(candidates) < _CANDIDATES:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (_CANDIDATES - len(candidates)))
            candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
        best_end, best_len = -1, 0
        tail = n - 1
        for end in candidates[:_CANDIDATES]:
            if end >= tail:
                continue
            length = 3
            cap = min(_MAX_MATCH, end + 1)
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length > best_len:
                best_end, best_len = end, length
                if length == _MAX_MATCH:
                    break
        if best_len < _ENTER_MATCH:
            return []
        verbatim = self._wide_window and self._wide and best_len == _MAX_MATCH
        if verbatim:
            take = min(limit if wide_limit is None else wide_limit, MAX_COPY)
        else:
            take = min(limit, _NARROW_COPY)
        copied = ids[best_end + 1 : best_end + 1 + take]
        return copied if len(copied) >= _MIN_COPY else []

    def observe(self, accepted: int, drafted: int) -> None:
        self._wide = accepted == drafted
        if accepted:
            self._misses = 0
            return
        self._misses += 1
        if self._misses >= _MISSES_BEFORE_QUIET:
            self._misses = 0
            self._quiet = _QUIET_CYCLES
