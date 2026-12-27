# SPDX-License-Identifier: Apache-2.0
"""UP7-P1 delta-chunked 512 MiB ``TurnTrieNode`` radix cache and immutable ``TokenSlab``.

Design invariants:
- Single canonical token storage dtype: immutable 1D C-contiguous
  ``np.ndarray[np.uint32]`` with ``flags.writeable = False`` and ingress guard
  ``0 <= tid < 2^31`` (matching ``UP7-P6`` ``HashVersion=2`` and preventing
  signed-sentinel aliasing with ``V41CycleReadout::emitted_tokens``).
- Zero ``2x`` ``np.concatenate`` peak: each ``TurnTrieNode`` stores only its
  own immutable delta ``TokenSlab`` chunk; callers borrow a pinned slab chain.
- Dual digest per turn: fast 128-bit digest verified against canonical
  key-sorted, whitespace/escape-invariant SHA-256 (matching ``ingress_json``).
- Dual ``(body_end, header_end)`` boundaries per turn: ``thinking`` mode with
  ``effective_drop_thinking=True`` splices from ``body_end``; ``chat`` mode or
  ``effective_drop_thinking=False`` splices from ``header_end``.
- Strict UTF-8 + pre-tokenizer + added-token boundary snap:
  ``offsets[sn][0] >= offsets[sn - 1][1]`` (defeats overlapping ByteLevel emoji
  offsets like ``🚀``), ``word_ids[sn] != word_ids[sn - 1]``,
  ``L_chars - offsets[sn][0] >= max_added_chars`` (36 on DeepSeek-V4.1), and
  ``word_ids[-1] != word_ids[sn]``, widening ``(64, 128, 256, 512)`` with
  parent-checkpoint fallback and ``tail_utf8 <= 16 KiB``.
- Leaf-only LRU eviction skipping nodes with ``pin_refcount > 0``, hard-capped
  at ``512 MiB`` with ``shed_to_watermark(256 MiB)`` for ``UP7-P12``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_MAX_TRIE_BYTES = 512 * 1024 * 1024
SHED_TRIE_BYTES = 256 * 1024 * 1024
MAX_TAIL_UTF8_BYTES = 16 * 1024
DEFAULT_MAX_ADDED_CHARS = 36
TOKEN_ID_UPPER_BOUND = 0x8000_0000
_WIDENING_CAPS = (64, 128, 256, 512)
_CHAIN_SEED = hashlib.sha256(b"omlx-turn-chain-v1").digest()
_GLOBAL_SLAB_IDS = itertools.count(1)
_GLOBAL_NODE_IDS = itertools.count(1)


def make_prompt_token_ids_u32(tokens: Sequence[int] | np.ndarray) -> np.ndarray:
    """Create a read-only C-contiguous ``np.uint32`` array enforcing ``0 <= tid < 2^31``."""
    if isinstance(tokens, np.ndarray):
        if tokens.ndim != 1:
            raise ValueError(f"Expected 1D token array, got ndim={tokens.ndim}")
        if tokens.dtype == np.uint32 and tokens.flags.c_contiguous and not tokens.flags.writeable:
            if tokens.size > 0 and int(tokens.max()) >= TOKEN_ID_UPPER_BOUND:
                raise ValueError("Token ID exceeds int31 upper bound (2^31 - 1)")
            return tokens
        if (
            np.issubdtype(tokens.dtype, np.signedinteger)
            and tokens.size > 0
            and int(tokens.min()) < 0
        ):
            raise ValueError("Negative token ID is invalid for prompt_token_ids_u32")
        arr = np.ascontiguousarray(tokens, dtype=np.uint32)
        if arr.size > 0 and int(arr.max()) >= TOKEN_ID_UPPER_BOUND:
            raise ValueError("Token ID exceeds int31 upper bound (2^31 - 1)")
        arr.flags.writeable = False
        return arr

    count = len(tokens)
    if count == 0:
        empty = np.empty(0, dtype=np.uint32)
        empty.flags.writeable = False
        return empty

    def _checked() -> Iterator[int]:
        for raw_tid in tokens:
            tid = int(raw_tid)
            if tid < 0 or tid >= TOKEN_ID_UPPER_BOUND:
                raise ValueError(
                    f"Token ID {tid} out of valid range [0, {TOKEN_ID_UPPER_BOUND})"
                )
            yield tid

    arr = np.fromiter(_checked(), dtype=np.uint32, count=count)
    arr.flags.writeable = False
    return arr


def concat_tokens_u32(
    a: Sequence[int] | np.ndarray, b: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Concatenate two token sequences into a fresh read-only ``np.uint32`` array."""
    arr_a = make_prompt_token_ids_u32(a)
    arr_b = make_prompt_token_ids_u32(b)
    if arr_a.size == 0:
        return arr_b
    if arr_b.size == 0:
        return arr_a
    out = np.concatenate((arr_a, arr_b))
    out.flags.writeable = False
    return out


def to_py_int_list(tokens: Sequence[int] | np.ndarray | None) -> list[int]:
    """Convert a token sequence or ``np.uint32`` array into pure Python ``list[int]``."""
    if tokens is None:
        return []
    if isinstance(tokens, np.ndarray):
        out: list[int] = tokens.tolist()
        return out
    return [int(t) for t in tokens]


def is_token_sequence(value: Any) -> bool:
    """Return True if ``value`` is a valid token container (excluding ``str``/``bytes``)."""
    if isinstance(value, np.ndarray):
        return bool(value.ndim == 1)
    return isinstance(value, (list, tuple))


class TokenSlab:
    """Immutable refcounted ``np.uint32`` token slab shared with ``UP7-P6`` cursors."""

    __slots__ = ("slab_id", "slab_gen", "_data", "_ref_lock", "_refs", "_sealed_len")

    def __init__(
        self,
        tokens: Sequence[int] | np.ndarray,
        *,
        slab_gen: int = 1,
    ) -> None:
        arr = make_prompt_token_ids_u32(tokens)
        self.slab_id = next(_GLOBAL_SLAB_IDS)
        self.slab_gen = int(slab_gen)
        self._data = arr
        self._ref_lock = threading.Lock()
        self._refs = 1
        self._sealed_len = int(arr.size)

    @property
    def sealed_len(self) -> int:
        return self._sealed_len

    @property
    def nbytes(self) -> int:
        return int(self._data.nbytes)

    @property
    def refcount(self) -> int:
        with self._ref_lock:
            return self._refs

    def acquire(self) -> TokenSlab:
        with self._ref_lock:
            if self._refs <= 0:
                raise RuntimeError("Cannot acquire a released TokenSlab")
            self._refs += 1
        return self

    def release(self) -> int:
        with self._ref_lock:
            if self._refs > 0:
                self._refs -= 1
            return self._refs

    def as_u32_array(self) -> np.ndarray:
        """Zero-copy read-only ``np.uint32`` view."""
        return self._data

    def to_py_int_list(self) -> list[int]:
        """Explicit cold-path conversion to Python ``list[int]``."""
        out: list[int] = self._data.tolist()
        return out

    def __len__(self) -> int:
        return self._sealed_len


@dataclass(frozen=True, slots=True)
class TokenizerTrieContract:
    """Load-time eligibility metadata verified from ``tokenizer.json``."""

    eligible: bool
    reason: str
    max_added_chars: int = DEFAULT_MAX_ADDED_CHARS
    vocab_sha256: str = ""


def validate_tokenizer_for_turn_trie(tokenizer: Any) -> TokenizerTrieContract:
    """Verify ``tokenizer`` satisfies DeepSeek-V4.1 byte-level BPE snap invariants."""
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    to_str = getattr(backend, "to_str", None)
    if not callable(to_str):
        return TokenizerTrieContract(False, "missing backend_tokenizer.to_str()")
    raw_spec = to_str()
    try:
        spec = json.loads(raw_spec)
    except (TypeError, ValueError) as exc:
        return TokenizerTrieContract(False, f"invalid tokenizer JSON: {exc}")

    model = spec.get("model") or {}
    if model.get("type") != "BPE":
        return TokenizerTrieContract(False, f"unsupported model.type={model.get('type')}")
    if bool(model.get("byte_fallback", False)):
        return TokenizerTrieContract(False, "byte_fallback=True is unsupported")

    normalizer = spec.get("normalizer")
    if normalizer is not None and not (
        isinstance(normalizer, dict)
        and normalizer.get("type") == "Sequence"
        and not normalizer.get("normalizers")
    ):
        return TokenizerTrieContract(False, "non-empty normalizer is unsupported")

    pre = spec.get("pre_tokenizer") or {}
    if pre.get("type") == "Sequence":
        stages = pre.get("pretokenizers") or []
        if not stages or stages[-1].get("type") != "ByteLevel":
            return TokenizerTrieContract(False, "pre_tokenizer must end with ByteLevel")
        bl = stages[-1]
        if bool(bl.get("add_prefix_space", False)) or bool(bl.get("use_regex", False)):
            return TokenizerTrieContract(
                False, "ByteLevel pre_tokenizer must have add_prefix_space=false, use_regex=false"
            )
        for st in stages[:-1]:
            if st.get("type") != "Split" or st.get("behavior") != "Isolated":
                return TokenizerTrieContract(
                    False, "all pre-ByteLevel stages must be Split(behavior='Isolated')"
                )
    elif pre.get("type") == "ByteLevel":
        if bool(pre.get("add_prefix_space", False)):
            return TokenizerTrieContract(False, "ByteLevel add_prefix_space=True unsupported")
    else:
        return TokenizerTrieContract(False, f"unsupported pre_tokenizer={pre.get('type')}")

    max_added_chars = 0
    for tok in spec.get("added_tokens") or ():
        if (
            tok.get("lstrip")
            or tok.get("rstrip")
            or tok.get("single_word")
        ):
            return TokenizerTrieContract(
                False, f"added token {tok.get('id')} uses lstrip/rstrip/single_word"
            )
        content = tok.get("content") or ""
        if len(content) > max_added_chars:
            max_added_chars = len(content)

    vocab_sha = hashlib.sha256(raw_spec.encode("utf-8")).hexdigest()
    return TokenizerTrieContract(
        eligible=True,
        reason="ok",
        max_added_chars=max(DEFAULT_MAX_ADDED_CHARS, max_added_chars),
        vocab_sha256=vocab_sha,
    )


@dataclass(frozen=True, slots=True)
class BoundarySnap:
    """Verified safe cut point strictly aligned on UTF-8 + pre-tokenizer + added-token span."""

    snap_tok: int
    tail_start_char: int
    tail_utf8: bytes


def snap_tail_boundary(
    text: str,
    ids: Sequence[int] | np.ndarray,
    offsets: Sequence[tuple[int, int]],
    word_ids: Sequence[int | None],
    *,
    max_added_chars: int = DEFAULT_MAX_ADDED_CHARS,
    max_tail_bytes: int = MAX_TAIL_UTF8_BYTES,
    initial_back: int = 64,
    widening_caps: tuple[int, ...] = _WIDENING_CAPS,
) -> BoundarySnap | None:
    """Snap ``tail_start_tok`` backward enforcing all RT2-D2-04 invariants.

    Requires at index ``sn``:
    - ``word_ids[sn] is not None and word_ids[sn - 1] is not None``
    - ``word_ids[sn] != word_ids[sn - 1]``
    - ``offsets[sn][0] >= offsets[sn - 1][1]`` (defeats overlapping ByteLevel offsets)
    - ``len(text) - offsets[sn][0] >= max_added_chars``
    - ``word_ids[-1] != word_ids[sn]`` (overlap certificate spans >= 1 full chunk)
    - ``len(tail_utf8) <= max_tail_bytes``
    """
    n_tok = len(ids)
    if n_tok < 2 or len(offsets) != n_tok or len(word_ids) != n_tok:
        return None
    end_wid = word_ids[n_tok - 1]
    if end_wid is None:
        return None
    l_chars = len(text)
    target = max(1, n_tok - max(1, int(initial_back)))
    checked_low = target + 1

    for cap in widening_caps:
        low = max(1, n_tok - int(cap))
        high = min(target, checked_low - 1)
        for sn in range(high, low - 1, -1):
            w_cur = word_ids[sn]
            w_prev = word_ids[sn - 1]
            if w_cur is None or w_prev is None or w_cur == w_prev:
                continue
            if w_cur == end_wid:
                continue
            off_cur = offsets[sn]
            off_prev = offsets[sn - 1]
            if off_cur[0] < off_prev[1]:
                continue
            if l_chars - off_cur[0] < max_added_chars:
                continue
            tail_utf8 = text[off_cur[0] :].encode("utf-8")
            if len(tail_utf8) > max_tail_bytes:
                return None
            return BoundarySnap(
                snap_tok=sn,
                tail_start_char=off_cur[0],
                tail_utf8=tail_utf8,
            )
        checked_low = low
        if low <= 1:
            break
    return None


def _canonical_effort(effort: Any) -> int:
    if effort is None:
        return 75
    if isinstance(effort, bool):
        raise ValueError(f"Invalid reasoning_effort: {effort!r}")
    if isinstance(effort, int):
        if 0 <= effort <= 100:
            return effort
        raise ValueError(f"Invalid reasoning_effort: {effort!r}")
    if isinstance(effort, str):
        norm = effort.strip().lower()
        alias_map = {
            "none": 0,
            "off": 0,
            "minimal": 25,
            "low": 50,
            "medium": 65,
            "high": 75,
            "xhigh": 90,
            "max": 100,
        }
        if norm in alias_map:
            return alias_map[norm]
        if norm.isdigit():
            val = int(norm)
            if 0 <= val <= 100:
                return val
    raise ValueError(f"Invalid reasoning_effort: {effort!r}")


def _canonical_sha256(value: Any) -> bytes:
    from ..native.ingress_json import _canonical_hash_py

    return _canonical_hash_py(value)


@dataclass(frozen=True, slots=True)
class RadixRootKey:
    """Canonical root header key isolating all prompt-affecting configuration axes."""

    tenant_id: str
    model_vocab_sha256: str
    tokenizer_cfg_ver: int
    thinking_mode: str
    canonical_reasoning_effort: int
    drop_thinking: bool
    effective_drop_thinking: bool
    add_generation_prompt: bool
    add_default_bos_token: bool
    continue_final_message: bool
    tools_canonical_sha256: bytes
    response_format_canonical_sha256: bytes
    context_prefix_sha256: bytes
    has_media: bool = False
    image_mask_is_none: bool = True


@dataclass(slots=True)
class TurnTrieNode:
    """Delta-chunked immutable radix node with dual ``(body_end, header_end)`` snaps."""

    node_id: int
    parent: TurnTrieNode | None
    root_key: RadixRootKey
    msg_sha256: bytes
    raw_xxh3: tuple[int, int]
    total_prefix_toks: int
    delta_slab: TokenSlab
    body_end_tok: int
    body_snap: BoundarySnap | None
    header_end_tok: int
    header_snap: BoundarySnap | None
    last_msg_task: str | None
    last_msg_role: str
    wo_eos: bool
    has_tool_calls: bool
    last_access_epoch: int
    mem_bytes: int
    pin_refcount: int = 0
    children: dict[bytes, TurnTrieNode] = field(default_factory=dict)
    raw_index: dict[tuple[int, int], bytes] = field(default_factory=dict)

    @property
    def body_valid(self) -> bool:
        return self.body_snap is not None

    @property
    def header_valid(self) -> bool:
        return self.header_snap is not None

    def collect_slabs(self) -> list[TokenSlab]:
        chain: list[TokenSlab] = []
        cur: TurnTrieNode | None = self
        while cur is not None:
            chain.append(cur.delta_slab)
            cur = cur.parent
        chain.reverse()
        return chain


@dataclass(slots=True)
class TrieEncodeResult:
    """Result returned by ``TurnCheckpointRadixTrie.encode_messages``."""

    prompt_text: str | None
    slabs: list[TokenSlab]
    total_tokens: int
    matched_messages: int
    cache_hit: bool
    splice_boundary: str  # "cold", "body", "header", or "parent_fallback"
    leaf_node: TurnTrieNode

    def to_u32_array(self) -> np.ndarray:
        if not self.slabs:
            return make_prompt_token_ids_u32(())
        if len(self.slabs) == 1:
            return self.slabs[0].as_u32_array()
        out = np.concatenate([s.as_u32_array() for s in self.slabs])
        out.flags.writeable = False
        return out

    def to_py_int_list(self) -> list[int]:
        if not self.slabs:
            return []
        result: list[int] = []
        for s in self.slabs:
            result.extend(s.to_py_int_list())
        return result


def _estimate_node_bytes(
    slab: TokenSlab,
    body_snap: BoundarySnap | None,
    header_snap: BoundarySnap | None,
) -> int:
    tail_bytes = (len(body_snap.tail_utf8) if body_snap else 0) + (
        len(header_snap.tail_utf8) if header_snap else 0
    )
    return 256 + slab.nbytes + tail_bytes


@dataclass(slots=True)
class _SpliceResult:
    """Single-encode suffix splice result carrying metadata for dual snaps."""

    slabs: list[TokenSlab]
    new_tok_count: int
    label: str
    snap_tok: int
    snap_char: int
    tail_str: str
    combined_text: str
    enc_ids: list[int]
    enc_offsets: list[tuple[int, int]]
    enc_word_ids: list[int | None]
    matched_depth: int


def _snaps_from_suffix_encode(
    splice: _SpliceResult,
    body_rel_char: int,
    header_rel_char: int,
    *,
    max_added_chars: int,
) -> tuple[int, BoundarySnap | None, int, BoundarySnap | None]:
    """Derive shifted dual ``(body_snap, header_snap)`` from one suffix encode."""
    offsets = splice.enc_offsets
    ids = splice.enc_ids
    word_ids = splice.enc_word_ids
    if not offsets or len(offsets) != len(ids):
        total = splice.snap_tok + len(ids)
        return total, None, total, None

    body_rel_tok = TurnCheckpointRadixTrie._char_to_tok_end(offsets, body_rel_char)
    header_rel_tok = TurnCheckpointRadixTrie._char_to_tok_end(offsets, header_rel_char)

    raw_body_snap = snap_tail_boundary(
        splice.combined_text[:body_rel_char],
        ids[:body_rel_tok],
        offsets[:body_rel_tok],
        word_ids[:body_rel_tok],
        max_added_chars=max_added_chars,
    )
    raw_header_snap = snap_tail_boundary(
        splice.combined_text[:header_rel_char],
        ids[:header_rel_tok],
        offsets[:header_rel_tok],
        word_ids[:header_rel_tok],
        max_added_chars=max_added_chars,
    )

    body_snap = (
        BoundarySnap(
            snap_tok=splice.snap_tok + raw_body_snap.snap_tok,
            tail_start_char=splice.snap_char + raw_body_snap.tail_start_char,
            tail_utf8=raw_body_snap.tail_utf8,
        )
        if raw_body_snap is not None
        else None
    )
    header_snap = (
        BoundarySnap(
            snap_tok=splice.snap_tok + raw_header_snap.snap_tok,
            tail_start_char=splice.snap_char + raw_header_snap.tail_start_char,
            tail_utf8=raw_header_snap.tail_utf8,
        )
        if raw_header_snap is not None
        else None
    )
    return (
        splice.snap_tok + body_rel_tok,
        body_snap,
        splice.snap_tok + header_rel_tok,
        header_snap,
    )


def _slice_chain_tokens(
    slabs: list[TokenSlab], start_tok: int, end_tok: int
) -> list[int]:
    if end_tok <= start_tok:
        return []
    out: list[int] = []
    pos = 0
    for slab in slabs:
        arr = slab.as_u32_array()
        s_end = pos + int(arr.size)
        if s_end > start_tok and pos < end_tok:
            lo = max(0, start_tok - pos)
            hi = min(int(arr.size), end_tok - pos)
            out.extend(arr[lo:hi].tolist())
        pos = s_end
        if pos >= end_tok:
            break
    return out


class TurnCheckpointRadixTrie:
    """Thread-safe delta-chunked multi-turn radix trie capped at ``512 MiB``."""

    def __init__(
        self,
        backend_tokenizer: Any,
        *,
        max_bytes: int = DEFAULT_MAX_TRIE_BYTES,
        shed_bytes: int = SHED_TRIE_BYTES,
        max_added_chars: int = DEFAULT_MAX_ADDED_CHARS,
        tokenizer_cfg_ver: int = 1,
        vocab_sha256: str = "",
    ) -> None:
        self._backend = backend_tokenizer
        self._max_bytes = max(0, int(max_bytes))
        self._shed_bytes = max(0, min(self._max_bytes, int(shed_bytes)))
        self._max_added_chars = max(1, int(max_added_chars))
        self._tokenizer_cfg_ver = int(tokenizer_cfg_ver)
        self._vocab_sha256 = vocab_sha256
        self._lock = threading.Lock()
        self._roots: dict[RadixRootKey, dict[bytes, TurnTrieNode]] = {}
        self._root_raw_index: dict[RadixRootKey, dict[tuple[int, int], bytes]] = {}
        self._total_bytes = 0
        self._epoch = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.overlap_rejections = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def max_bytes(self) -> int:
        with self._lock:
            return self._max_bytes

    def set_memory_budget(self, max_bytes: int) -> int:
        """Adjust cap dynamically (e.g. ``512 MiB -> 256 MiB`` under ``UP7-P12``)."""
        with self._lock:
            self._max_bytes = max(0, int(max_bytes))
            self._evict_locked(self._max_bytes)
            return self._total_bytes

    def shed_to_watermark(self, target_bytes: int | None = None) -> int:
        """Evict unpinned leaf LRU nodes down to ``target_bytes`` (default ``256 MiB``)."""
        with self._lock:
            goal = self._shed_bytes if target_bytes is None else max(0, int(target_bytes))
            self._evict_locked(goal)
            return self._total_bytes

    def pin_chain(self, node: TurnTrieNode) -> list[TokenSlab]:
        """Increment ``pin_refcount`` along ``root..node`` and return immutable slab chain."""
        with self._lock:
            chain: list[TokenSlab] = []
            cur: TurnTrieNode | None = node
            while cur is not None:
                cur.pin_refcount += 1
                cur.delta_slab.acquire()
                chain.append(cur.delta_slab)
                cur = cur.parent
            chain.reverse()
            return chain

    def unpin_chain(self, node: TurnTrieNode) -> None:
        """Release ``pin_refcount`` along ``root..node``."""
        with self._lock:
            cur: TurnTrieNode | None = node
            while cur is not None:
                if cur.pin_refcount > 0:
                    cur.pin_refcount -= 1
                cur.delta_slab.release()
                cur = cur.parent

    @contextmanager
    def borrow_pinned(self, node: TurnTrieNode) -> Iterator[list[TokenSlab]]:
        slabs = self.pin_chain(node)
        try:
            yield slabs
        finally:
            self.unpin_chain(node)

    def _next_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def _touch_path_locked(self, node: TurnTrieNode) -> None:
        ep = self._next_epoch()
        cur: TurnTrieNode | None = node
        while cur is not None:
            cur.last_access_epoch = ep
            cur = cur.parent

    def _collect_evictable_leaves_locked(self) -> list[TurnTrieNode]:
        leaves: list[TurnTrieNode] = []
        stack: list[TurnTrieNode] = []
        for root_map in self._roots.values():
            stack.extend(root_map.values())
        while stack:
            cur = stack.pop()
            if cur.children:
                stack.extend(cur.children.values())
            elif cur.pin_refcount == 0:
                leaves.append(cur)
        leaves.sort(key=lambda n: n.last_access_epoch)
        return leaves

    def _evict_locked(self, target_bytes: int) -> None:
        while self._total_bytes > target_bytes:
            leaves = self._collect_evictable_leaves_locked()
            if not leaves:
                break
            victim = leaves[0]
            if victim.parent is not None:
                victim.parent.children.pop(victim.msg_sha256, None)
                victim.parent.raw_index.pop(victim.raw_xxh3, None)
            else:
                rmap = self._roots.get(victim.root_key)
                if rmap is not None:
                    rmap.pop(victim.msg_sha256, None)
                    if not rmap:
                        self._roots.pop(victim.root_key, None)
                raw_rmap = self._root_raw_index.get(victim.root_key)
                if raw_rmap is not None:
                    raw_rmap.pop(victim.raw_xxh3, None)
                    if not raw_rmap:
                        self._root_raw_index.pop(victim.root_key, None)
            victim.delta_slab.release()
            self._total_bytes = max(0, self._total_bytes - victim.mem_bytes)
            self.evictions += 1

    def _build_root_key(
        self,
        *,
        tenant_id: str,
        thinking_mode: str,
        reasoning_effort: Any,
        drop_thinking: bool,
        effective_drop_thinking: bool,
        add_generation_prompt: bool,
        add_default_bos_token: bool,
        continue_final_message: bool,
        tools: Any,
        response_format: Any,
        context: Any,
        tools_sha256: bytes | None,
        response_format_sha256: bytes | None,
    ) -> RadixRootKey:
        t_sha = (
            (
                tools_sha256
                if tools_sha256 is not None
                else _canonical_sha256(tools)
            )
            if tools
            else b""
        )
        rf_sha = (
            response_format_sha256
            if response_format_sha256 is not None
            else (_canonical_sha256(response_format) if response_format else b"")
        )
        ctx_sha = _canonical_sha256(context) if context else b""
        return RadixRootKey(
            tenant_id=str(tenant_id),
            model_vocab_sha256=self._vocab_sha256,
            tokenizer_cfg_ver=self._tokenizer_cfg_ver,
            thinking_mode=thinking_mode,
            canonical_reasoning_effort=_canonical_effort(reasoning_effort),
            drop_thinking=bool(drop_thinking),
            effective_drop_thinking=bool(effective_drop_thinking),
            add_generation_prompt=bool(add_generation_prompt),
            add_default_bos_token=bool(add_default_bos_token),
            continue_final_message=bool(continue_final_message),
            tools_canonical_sha256=t_sha,
            response_format_canonical_sha256=rf_sha,
            context_prefix_sha256=ctx_sha,
            has_media=False,
            image_mask_is_none=True,
        )

    def _encode_raw_with_meta(
        self, text: str
    ) -> tuple[list[int], list[tuple[int, int]], list[int | None]]:
        enc = self._backend.encode(text, add_special_tokens=False)
        ids = list(getattr(enc, "ids", enc))
        offsets = list(getattr(enc, "offsets", ()))
        word_ids_attr = getattr(enc, "word_ids", None)
        if word_ids_attr is not None:
            word_ids = list(word_ids_attr)
        else:
            word_ids = [None] * len(ids)
        return ids, offsets, word_ids

    @staticmethod
    def _char_to_tok_end(offsets: Sequence[tuple[int, int]], char_pos: int) -> int:
        lo, hi = 0, len(offsets)
        while lo < hi:
            mid = (lo + hi) // 2
            if offsets[mid][1] <= char_pos:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _lookup_prefix_locked(
        self,
        root_key: RadixRootKey,
        msg_shas: list[bytes],
        raw_hashes: list[tuple[int, int]],
    ) -> tuple[TurnTrieNode | None, int]:
        if not msg_shas:
            return None, 0
        rmap = self._roots.get(root_key)
        if not rmap:
            return None, 0
        raw_rmap = self._root_raw_index.get(root_key) or {}
        first_sha = msg_shas[0]
        raw_candidate = raw_rmap.get(raw_hashes[0])
        if raw_candidate == first_sha:
            node = rmap.get(raw_candidate)
        else:
            node = rmap.get(first_sha)
        if node is None:
            return None, 0

        matched = 1
        cur = node
        for idx in range(1, len(msg_shas)):
            nxt_sha = msg_shas[idx]
            raw_cand = cur.raw_index.get(raw_hashes[idx])
            if raw_cand == nxt_sha:
                nxt = cur.children.get(raw_cand)
            else:
                nxt = cur.children.get(nxt_sha)
            if nxt is None:
                break
            cur = nxt
            matched += 1
        self._touch_path_locked(cur)
        return cur, matched

    def _try_splice_from_node(
        self,
        matched_node: TurnTrieNode,
        *,
        use_body_boundary: bool,
        suffix_rendered: str,
        matched_count: int = 0,
        suffix_for_depth: Any = None,
    ) -> _SpliceResult | None:
        # Walk back to parent checkpoints if the leaf boundary was invalid (>512 chunk / >16 KiB tail).
        cur: TurnTrieNode | None = matched_node
        kind = "body" if use_body_boundary else "header"
        steps_back = 0
        while cur is not None:
            snap = cur.body_snap if use_body_boundary else cur.header_snap
            end_tok = cur.body_end_tok if use_body_boundary else cur.header_end_tok
            if snap is not None and end_tok > snap.snap_tok:
                depth = matched_count - steps_back
                if steps_back > 0:
                    if suffix_for_depth is None or depth <= 0:
                        return None
                    cur_suffix = suffix_for_depth(depth)
                    if cur_suffix is None:
                        return None
                else:
                    cur_suffix = suffix_rendered
                chain_slabs = cur.collect_slabs()
                overlap = end_tok - snap.snap_tok
                cached_overlap = _slice_chain_tokens(
                    chain_slabs, snap.snap_tok, end_tok
                )
                tail_str = snap.tail_utf8.decode("utf-8")
                combined_text = tail_str + cur_suffix
                enc_ids, enc_offsets, enc_word_ids = self._encode_raw_with_meta(
                    combined_text
                )
                if len(enc_ids) >= overlap and enc_ids[:overlap] == cached_overlap:
                    # Keep ancestor slabs up to snap_tok without copying whole history.
                    out_slabs: list[TokenSlab] = []
                    consumed = 0
                    for s in chain_slabs:
                        s_len = len(s)
                        if consumed + s_len <= snap.snap_tok:
                            out_slabs.append(s)
                        elif consumed < snap.snap_tok:
                            prefix_slice = s.as_u32_array()[: snap.snap_tok - consumed]
                            out_slabs.append(TokenSlab(prefix_slice))
                            break
                        else:
                            break
                        consumed += s_len
                    out_slabs.append(TokenSlab(enc_ids))
                    label = "parent_fallback" if steps_back > 0 else kind
                    return _SpliceResult(
                        slabs=out_slabs,
                        new_tok_count=len(enc_ids) - overlap,
                        label=label,
                        snap_tok=snap.snap_tok,
                        snap_char=snap.tail_start_char,
                        tail_str=tail_str,
                        combined_text=combined_text,
                        enc_ids=enc_ids,
                        enc_offsets=enc_offsets,
                        enc_word_ids=enc_word_ids,
                        matched_depth=depth,
                    )
                with self._lock:
                    self.overlap_rejections += 1
                return None
            cur = cur.parent
            steps_back += 1
        return None

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tenant_id: str = "default",
        thinking_mode: str = "thinking",
        reasoning_effort: Any = None,
        drop_thinking: bool = True,
        add_generation_prompt: bool = True,
        add_default_bos_token: bool = True,
        continue_final_message: bool = False,
        tools: list[dict[str, Any]] | None = None,
        response_format: Any = None,
        context: list[dict[str, Any]] | None = None,
        message_chain_digests: list[bytes] | None = None,
        message_raw_xxh3: list[tuple[int, int]] | None = None,
        tools_sha256: bytes | None = None,
        response_format_sha256: bytes | None = None,
        has_media: bool = False,
        image_mask_is_none: bool = True,
    ) -> TrieEncodeResult:
        """Encode chat messages using the delta-chunked radix trie (strictly lossless)."""
        from ..patches.deepseek_v41.encoding_fast import (
            prepare_messages_with_tools,
            render_with_turn_boundaries,
        )

        if has_media or not image_mask_is_none:
            raise ValueError(
                "TurnCheckpointRadixTrie only supports text-only requests with image_mask=None"
            )

        # Always apply processing.py:168-171 BEFORE digesting messages!
        prepared_msgs = prepare_messages_with_tools(
            messages,
            tools=tools,
            continue_final_message=continue_final_message,
        )
        effective_drop = bool(
            drop_thinking and not any(m.get("tools") for m in prepared_msgs)
        )
        root_key = self._build_root_key(
            tenant_id=tenant_id,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            drop_thinking=drop_thinking,
            effective_drop_thinking=effective_drop,
            add_generation_prompt=add_generation_prompt,
            add_default_bos_token=add_default_bos_token,
            continue_final_message=continue_final_message,
            tools=tools,
            response_format=response_format,
            context=context,
            tools_sha256=tools_sha256,
            response_format_sha256=response_format_sha256,
        )

        # Compute chained canonical SHA-256 + fast 128-bit digest per prepared message.
        # Reuse ingress_json digests ONLY when no virtual system message was prepended
        # AND tools is empty (prepare_messages_with_tools mutates prepared_msgs[0]["tools"]).
        prepended = bool(
            tools and (not messages or messages[0].get("role") != "system")
        )
        if (
            not prepended
            and not tools
            and not continue_final_message
            and message_chain_digests is not None
            and message_raw_xxh3 is not None
            and len(message_chain_digests) == len(prepared_msgs)
            and len(message_raw_xxh3) == len(prepared_msgs)
        ):
            msg_shas = list(message_chain_digests)
            raw_hashes = list(message_raw_xxh3)
        else:
            from ..native.ingress_json import _canonical_hash_and_fast_py

            msg_shas = []
            raw_hashes = []
            prev_chain = _CHAIN_SEED
            for m in prepared_msgs:
                cur_sha, fast_pair = _canonical_hash_and_fast_py(m)
                prev_chain = hashlib.sha256(prev_chain + cur_sha).digest()
                msg_shas.append(prev_chain)
                raw_hashes.append(fast_pair)

        with self._lock:
            matched_node, matched_count = self._lookup_prefix_locked(
                root_key, msg_shas, raw_hashes
            )

        # Check fast hit when strictly extending an existing cached turn prefix.
        use_body_boundary = bool(thinking_mode == "thinking" and effective_drop)
        if matched_node is not None and matched_count > 0:
            if matched_count == len(prepared_msgs):
                slabs = matched_node.collect_slabs()
                with self._lock:
                    self.hits += 1
                return TrieEncodeResult(
                    prompt_text=None,
                    slabs=slabs,
                    total_tokens=matched_node.total_prefix_toks,
                    matched_messages=matched_count,
                    cache_hit=True,
                    splice_boundary="exact",
                    leaf_node=matched_node,
                )

            if context is None and len(prepared_msgs) > matched_count:
                # Re-render suffix starting strictly after the splice boundary.
                # Derive dual (body_snap, header_snap) directly from the single
                # spliced suffix encode — ZERO full_prompt re-encode on cache hits!
                if use_body_boundary:
                    prefix_msgs = prepared_msgs[:matched_count]
                    prefix_prompt, prefix_bounds = render_with_turn_boundaries(
                        prefix_msgs,
                        thinking_mode,
                        drop_thinking=drop_thinking,
                        add_default_bos_token=add_default_bos_token,
                        add_generation_prompt=add_generation_prompt,
                        continue_final_message=False,
                        reasoning_effort=reasoning_effort,
                    )
                    full_prompt, full_bounds = render_with_turn_boundaries(
                        prepared_msgs,
                        thinking_mode,
                        drop_thinking=drop_thinking,
                        add_default_bos_token=add_default_bos_token,
                        add_generation_prompt=add_generation_prompt,
                        continue_final_message=continue_final_message,
                        reasoning_effort=reasoning_effort,
                    )
                    if prefix_bounds and len(full_bounds) >= len(prefix_bounds):
                        cut_char = prefix_bounds[-1].body_end_char
                        if full_prompt[:cut_char] == prefix_prompt[:cut_char]:
                            suffix_text = full_prompt[cut_char:]
                            last_full_b = full_bounds[-1]
                            rel_cut_by_depth: dict[int, int] = {matched_count: cut_char}

                            def _body_suffix_for(depth: int) -> str | None:
                                if depth <= 0 or depth > len(full_bounds):
                                    return None
                                c_pos = full_bounds[depth - 1].body_end_char
                                rel_cut_by_depth[depth] = c_pos
                                return full_prompt[c_pos:]

                            splice = self._try_splice_from_node(
                                matched_node,
                                use_body_boundary=True,
                                suffix_rendered=suffix_text,
                                matched_count=matched_count,
                                suffix_for_depth=_body_suffix_for,
                            )
                            if splice is not None:
                                used_cut = rel_cut_by_depth.get(
                                    splice.matched_depth, cut_char
                                )
                                anchor_node = matched_node
                                back = matched_count - splice.matched_depth
                                for _ in range(back):
                                    if anchor_node.parent is not None:
                                        anchor_node = anchor_node.parent
                                tail_len = len(splice.tail_str)
                                b_rel = tail_len + (last_full_b.body_end_char - used_cut)
                                h_rel = tail_len + (last_full_b.header_end_char - used_cut)
                                b_tok, b_snap, h_tok, h_snap = _snaps_from_suffix_encode(
                                    splice,
                                    b_rel,
                                    h_rel,
                                    max_added_chars=self._max_added_chars,
                                )
                                total = sum(len(s) for s in splice.slabs)
                                delta_ids = _slice_chain_tokens(
                                    splice.slabs, anchor_node.total_prefix_toks, total
                                )
                                leaf = self._append_single_delta_node(
                                    root_key=root_key,
                                    parent=anchor_node,
                                    msg_sha=msg_shas[-1],
                                    raw_hash=raw_hashes[-1],
                                    msg=prepared_msgs[-1],
                                    delta_ids=delta_ids,
                                    total_prefix_toks=total,
                                    body_end_tok=b_tok,
                                    body_snap=b_snap,
                                    header_end_tok=h_tok,
                                    header_snap=h_snap,
                                    intermediate_shas=msg_shas[splice.matched_depth : -1],
                                    intermediate_raws=raw_hashes[splice.matched_depth : -1],
                                    intermediate_msgs=prepared_msgs[splice.matched_depth : -1],
                                )
                                with self._lock:
                                    self.hits += 1
                                return TrieEncodeResult(
                                    prompt_text=full_prompt,
                                    slabs=splice.slabs,
                                    total_tokens=total,
                                    matched_messages=splice.matched_depth,
                                    cache_hit=True,
                                    splice_boundary=splice.label,
                                    leaf_node=leaf,
                                )
                else:
                    suffix_cache: dict[int, tuple[str, list[Any]]] = {}

                    def _hdr_render(depth: int) -> tuple[str, list[Any]]:
                        cached = suffix_cache.get(depth)
                        if cached is None:
                            cached = render_with_turn_boundaries(
                                prepared_msgs[depth:],
                                thinking_mode,
                                drop_thinking=drop_thinking,
                                add_default_bos_token=False,
                                add_generation_prompt=add_generation_prompt,
                                continue_final_message=continue_final_message,
                                reasoning_effort=reasoning_effort,
                                prev_tail_msg=prepared_msgs[depth - 1],
                            )
                            suffix_cache[depth] = cached
                        return cached

                    suffix_rendered, suffix_bounds = _hdr_render(matched_count)
                    splice = self._try_splice_from_node(
                        matched_node,
                        use_body_boundary=False,
                        suffix_rendered=suffix_rendered,
                        matched_count=matched_count,
                        suffix_for_depth=lambda d: _hdr_render(d)[0],
                    )
                    if splice is not None:
                        used_suffix, used_bounds = _hdr_render(splice.matched_depth)
                        anchor_node = matched_node
                        back = matched_count - splice.matched_depth
                        for _ in range(back):
                            if anchor_node.parent is not None:
                                anchor_node = anchor_node.parent
                        tail_len = len(splice.tail_str)
                        if used_bounds:
                            last_b = used_bounds[-1]
                            b_rel = tail_len + last_b.body_end_char
                            h_rel = tail_len + last_b.header_end_char
                        else:
                            b_rel = tail_len + len(used_suffix)
                            h_rel = b_rel
                        b_tok, b_snap, h_tok, h_snap = _snaps_from_suffix_encode(
                            splice,
                            b_rel,
                            h_rel,
                            max_added_chars=self._max_added_chars,
                        )
                        total = sum(len(s) for s in splice.slabs)
                        new_ids = _slice_chain_tokens(
                            splice.slabs, anchor_node.total_prefix_toks, total
                        )
                        leaf = self._append_single_delta_node(
                            root_key=root_key,
                            parent=anchor_node,
                            msg_sha=msg_shas[-1],
                            raw_hash=raw_hashes[-1],
                            msg=prepared_msgs[-1],
                            delta_ids=new_ids,
                            total_prefix_toks=total,
                            body_end_tok=b_tok,
                            body_snap=b_snap,
                            header_end_tok=h_tok,
                            header_snap=h_snap,
                            intermediate_shas=msg_shas[splice.matched_depth : -1],
                            intermediate_raws=raw_hashes[splice.matched_depth : -1],
                            intermediate_msgs=prepared_msgs[splice.matched_depth : -1],
                        )
                        with self._lock:
                            self.hits += 1
                        return TrieEncodeResult(
                            prompt_text=None,
                            slabs=splice.slabs,
                            total_tokens=leaf.total_prefix_toks,
                            matched_messages=splice.matched_depth,
                            cache_hit=True,
                            splice_boundary=splice.label,
                            leaf_node=leaf,
                        )

        # Full cold encode (strictly lossless fallback & initial population).
        full_prompt, full_bounds = render_with_turn_boundaries(
            prepared_msgs,
            thinking_mode,
            drop_thinking=drop_thinking,
            add_default_bos_token=add_default_bos_token,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            reasoning_effort=reasoning_effort,
        )
        ids, offsets, word_ids = self._encode_raw_with_meta(full_prompt)
        leaf, exact_prefix_ok = self._insert_full_chain(
            root_key=root_key,
            msg_shas=msg_shas,
            raw_hashes=raw_hashes,
            prepared_msgs=prepared_msgs,
            full_prompt=full_prompt,
            full_bounds=full_bounds,
            ids=ids,
            offsets=offsets,
            word_ids=word_ids,
        )
        with self._lock:
            self.misses += 1
        out_slabs = leaf.collect_slabs() if exact_prefix_ok else [TokenSlab(ids)]
        return TrieEncodeResult(
            prompt_text=full_prompt,
            slabs=out_slabs,
            total_tokens=len(ids),
            matched_messages=0,
            cache_hit=False,
            splice_boundary="cold",
            leaf_node=leaf,
        )

    def _append_single_delta_node(
        self,
        *,
        root_key: RadixRootKey,
        parent: TurnTrieNode,
        msg_sha: bytes,
        raw_hash: tuple[int, int],
        msg: dict[str, Any],
        delta_ids: list[int],
        total_prefix_toks: int,
        body_end_tok: int | None = None,
        body_snap: BoundarySnap | None = None,
        header_end_tok: int | None = None,
        header_snap: BoundarySnap | None = None,
        intermediate_shas: Sequence[bytes] = (),
        intermediate_raws: Sequence[tuple[int, int]] = (),
        intermediate_msgs: Sequence[dict[str, Any]] = (),
    ) -> TurnTrieNode:
        with self._lock:
            cur = parent
            ep = self._next_epoch()
            for m_sha, m_raw, m_obj in zip(
                intermediate_shas, intermediate_raws, intermediate_msgs
            ):
                existing = cur.children.get(m_sha)
                if existing is not None:
                    existing.last_access_epoch = ep
                    cur = existing
                    continue
                empty_slab = TokenSlab(())
                node = TurnTrieNode(
                    node_id=next(_GLOBAL_NODE_IDS),
                    parent=cur,
                    root_key=root_key,
                    msg_sha256=m_sha,
                    raw_xxh3=m_raw,
                    total_prefix_toks=cur.total_prefix_toks,
                    delta_slab=empty_slab,
                    body_end_tok=cur.total_prefix_toks,
                    body_snap=None,
                    header_end_tok=cur.total_prefix_toks,
                    header_snap=None,
                    last_msg_task=m_obj.get("task"),
                    last_msg_role=str(m_obj.get("role") or ""),
                    wo_eos=bool(m_obj.get("wo_eos", False)),
                    has_tool_calls=bool(m_obj.get("tool_calls")),
                    last_access_epoch=ep,
                    mem_bytes=_estimate_node_bytes(empty_slab, None, None),
                )
                cur.children[m_sha] = node
                cur.raw_index[m_raw] = m_sha
                self._total_bytes += node.mem_bytes
                cur = node

            existing_leaf = cur.children.get(msg_sha)
            if existing_leaf is not None:
                existing_leaf.last_access_epoch = ep
                return existing_leaf

            slab = TokenSlab(delta_ids)
            node = TurnTrieNode(
                node_id=next(_GLOBAL_NODE_IDS),
                parent=cur,
                root_key=root_key,
                msg_sha256=msg_sha,
                raw_xxh3=raw_hash,
                total_prefix_toks=total_prefix_toks,
                delta_slab=slab,
                body_end_tok=(
                    total_prefix_toks if body_end_tok is None else body_end_tok
                ),
                body_snap=body_snap,
                header_end_tok=(
                    total_prefix_toks if header_end_tok is None else header_end_tok
                ),
                header_snap=header_snap,
                last_msg_task=msg.get("task"),
                last_msg_role=str(msg.get("role") or ""),
                wo_eos=bool(msg.get("wo_eos", False)),
                has_tool_calls=bool(msg.get("tool_calls")),
                last_access_epoch=ep,
                mem_bytes=_estimate_node_bytes(slab, body_snap, header_snap),
            )
            cur.children[msg_sha] = node
            cur.raw_index[raw_hash] = msg_sha
            self._total_bytes += node.mem_bytes
            self._evict_locked(self._max_bytes)
            return node

    def _insert_full_chain(
        self,
        *,
        root_key: RadixRootKey,
        msg_shas: list[bytes],
        raw_hashes: list[tuple[int, int]],
        prepared_msgs: list[dict[str, Any]],
        full_prompt: str,
        full_bounds: list[Any],
        ids: list[int],
        offsets: list[tuple[int, int]],
        word_ids: list[int | None],
    ) -> tuple[TurnTrieNode, bool]:
        with self._lock:
            ep = self._next_epoch()
            rmap = self._roots.setdefault(root_key, {})
            raw_rmap = self._root_raw_index.setdefault(root_key, {})
            prev_tok = 0
            parent: TurnTrieNode | None = None
            last_node: TurnTrieNode | None = None
            n_bounds = len(full_bounds)
            exact_prefix_ok = True

            for i, (m_sha, m_raw, m_obj) in enumerate(
                zip(msg_shas, raw_hashes, prepared_msgs)
            ):
                if parent is None:
                    existing = rmap.get(m_sha)
                else:
                    existing = parent.children.get(m_sha)
                if existing is not None:
                    delta_len = len(existing.delta_slab)
                    if (
                        prev_tok + delta_len <= len(ids)
                        and ids[prev_tok : prev_tok + delta_len]
                        == existing.delta_slab.as_u32_array().tolist()
                    ):
                        existing.last_access_epoch = ep
                        prev_tok = existing.total_prefix_toks
                        parent = existing
                        last_node = existing
                        continue
                    # BPE boundary merge shifted prefix tokens; do NOT corrupt
                    # the existing sibling node or return mismatched slab tokens.
                    exact_prefix_ok = False
                    last_node = existing
                    break

                if i == len(prepared_msgs) - 1:
                    end_tok = len(ids)
                    b_char = (
                        full_bounds[-1].body_end_char if n_bounds else len(full_prompt)
                    )
                    h_char = (
                        full_bounds[-1].header_end_char
                        if n_bounds
                        else len(full_prompt)
                    )
                elif i < n_bounds:
                    b_char = full_bounds[i].body_end_char
                    h_char = full_bounds[i].header_end_char
                    end_tok = self._char_to_tok_end(offsets, h_char)
                else:
                    b_char = len(full_prompt)
                    h_char = len(full_prompt)
                    end_tok = len(ids)

                b_tok = self._char_to_tok_end(offsets, b_char)
                h_tok = self._char_to_tok_end(offsets, h_char)
                body_snap = snap_tail_boundary(
                    full_prompt[:b_char],
                    ids[:b_tok],
                    offsets[:b_tok],
                    word_ids[:b_tok],
                    max_added_chars=self._max_added_chars,
                )
                header_snap = snap_tail_boundary(
                    full_prompt[:h_char],
                    ids[:h_tok],
                    offsets[:h_tok],
                    word_ids[:h_tok],
                    max_added_chars=self._max_added_chars,
                )
                delta_ids = ids[prev_tok:end_tok]
                slab = TokenSlab(delta_ids)
                node = TurnTrieNode(
                    node_id=next(_GLOBAL_NODE_IDS),
                    parent=parent,
                    root_key=root_key,
                    msg_sha256=m_sha,
                    raw_xxh3=m_raw,
                    total_prefix_toks=end_tok,
                    delta_slab=slab,
                    body_end_tok=b_tok,
                    body_snap=body_snap,
                    header_end_tok=h_tok,
                    header_snap=header_snap,
                    last_msg_task=m_obj.get("task"),
                    last_msg_role=str(m_obj.get("role") or ""),
                    wo_eos=bool(m_obj.get("wo_eos", False)),
                    has_tool_calls=bool(m_obj.get("tool_calls")),
                    last_access_epoch=ep,
                    mem_bytes=_estimate_node_bytes(slab, body_snap, header_snap),
                )
                if parent is None:
                    rmap[m_sha] = node
                    raw_rmap[m_raw] = m_sha
                else:
                    parent.children[m_sha] = node
                    parent.raw_index[m_raw] = m_sha
                self._total_bytes += node.mem_bytes
                prev_tok = end_tok
                parent = node
                last_node = node

            self._evict_locked(self._max_bytes)
            if last_node is None:
                empty = TokenSlab(())
                return (
                    TurnTrieNode(
                        node_id=next(_GLOBAL_NODE_IDS),
                        parent=None,
                        root_key=root_key,
                        msg_sha256=b"",
                        raw_xxh3=(0, 0),
                        total_prefix_toks=0,
                        delta_slab=empty,
                        body_end_tok=0,
                        body_snap=None,
                        header_end_tok=0,
                        header_snap=None,
                        last_msg_task=None,
                        last_msg_role="",
                        wo_eos=False,
                        has_tool_calls=False,
                        last_access_epoch=ep,
                        mem_bytes=0,
                    ),
                    exact_prefix_ok,
                )
            return last_node, exact_prefix_ok


__all__ = [
    "DEFAULT_MAX_ADDED_CHARS",
    "DEFAULT_MAX_TRIE_BYTES",
    "MAX_TAIL_UTF8_BYTES",
    "SHED_TRIE_BYTES",
    "TOKEN_ID_UPPER_BOUND",
    "BoundarySnap",
    "RadixRootKey",
    "TokenSlab",
    "TokenizerTrieContract",
    "TrieEncodeResult",
    "TurnCheckpointRadixTrie",
    "TurnTrieNode",
    "concat_tokens_u32",
    "is_token_sequence",
    "make_prompt_token_ids_u32",
    "snap_tail_boundary",
    "to_py_int_list",
    "validate_tokenizer_for_turn_trie",
]
