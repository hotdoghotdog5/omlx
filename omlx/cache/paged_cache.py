# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-mlx (https://github.com/vllm-project/vllm-mlx).
"""
Paged KV Cache Manager for oMLX.

This module implements block-based paged KV cache management following vLLM's
architecture (vllm/v1/core/block_pool.py), adapted for MLX on Apple Silicon.

Key components:
- KVCacheBlock: Metadata for each cache block with doubly linked list pointers
- FreeKVCacheBlockQueue: O(1) doubly linked list for LRU block allocation
- BlockHashToBlockMap: Hash-to-block cache for prefix caching
- PagedCacheManager: Main manager with block allocation, prefix caching, and COW

Features:
- Block-based allocation (configurable tokens per block)
- Reference counting for shared blocks
- Copy-on-Write (COW) for efficient prefix sharing
- LRU eviction using doubly linked list (O(1) operations)
- Chain hashing for prefix caching (hash depends on parent block)

Reference: vLLM v1 - vllm/v1/core/block_pool.py, vllm/v1/core/kv_cache_utils.py
"""

from __future__ import annotations

import array
import hashlib
import logging
import struct
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, NewType, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from .hash_v2 import (
    DOMAIN_BLK_V2,
    HASH_FLAG_COMMITTED_ONLY,
    HASH_FLAG_HAS_IMAGE_MASK,
    HASH_VERSION_V2,
    HashV2Context,
    PrefixRadixIndex,
    compute_hash_v2,
)
from .interface import CacheManager
from .stats import BaseCacheStats, PagedCacheStats
from .token_span import TokenSpan

logger = logging.getLogger(__name__)

# Type alias for block hash (content-based hash for prefix caching)
BlockHash = NewType("BlockHash", bytes)


def _unpack_extra_key_range(
    entry: Tuple[Any, ...],
) -> Tuple[int, Optional[int], Any]:
    """Unpack either legacy ``(start, keys)`` or full ``(start, end, keys)`` range tuples."""
    if len(entry) == 2:
        start, keys = entry
        return int(start), None, keys
    if len(entry) == 3:
        start, end, keys = entry
        return int(start), (None if end is None else int(end)), keys
    raise ValueError(
        f"extra_key_ranges entries must be (start, keys) or (start, end, keys), got len={len(entry)}"
    )


def resolve_block_extra_key_ranges(
    block_start: int,
    block_end: int,
    extra_keys: Optional[Tuple[Any, ...]] = None,
    extra_key_token_start: Optional[int] = None,
    extra_key_ranges: Optional[List[Tuple[Any, ...]]] = None,
) -> List[Tuple[int, Optional[int], int, int, Any]]:
    """Return ALL overlapping extra-key ranges in ``[block_start, block_end)``.

    Each entry preserves the FULL ``(range_start_abs, range_end_abs)`` alongside
    clipped ``(rel_start, rel_end)`` and ``keys``, preventing both:
      - multi-range silent drops when a single block (e.g. bs=8192) spans >1 range, and
      - clip_ambiguity between e.g. (2, 6, "img") and (2, 4, "img") clipped to [0, 4).
    """
    b_start = int(block_start)
    b_end = int(block_end)
    if extra_key_ranges:
        unpacked = [_unpack_extra_key_range(e) for e in extra_key_ranges]
        assert all(
            unpacked[i][0] <= unpacked[i + 1][0] for i in range(len(unpacked) - 1)
        ), "extra_key_ranges must be sorted ascending by start position"
        overlaps: List[Tuple[int, Optional[int], int, int, Any]] = []
        for s_abs, e_abs, keys in unpacked:
            eff_end = b_end if e_abs is None else e_abs
            if b_end <= s_abs:
                break
            if eff_end <= b_start:
                continue
            rel_s = max(s_abs, b_start) - b_start
            rel_e = min(eff_end, b_end) - b_start
            overlaps.append((s_abs, e_abs, rel_s, rel_e, keys))
        overlaps.sort(
            key=lambda item: (item[0], item[1] if item[1] is not None else (1 << 62))
        )
        return overlaps
    if extra_keys is not None and (
        extra_key_token_start is None or b_end > extra_key_token_start
    ):
        s_abs = int(extra_key_token_start) if extra_key_token_start is not None else 0
        rel_s = max(s_abs, b_start) - b_start
        return [(s_abs, None, rel_s, max(0, b_end - b_start), extra_keys)]
    return []


def resolve_block_extra_keys(
    block_end: int,
    extra_keys: Optional[Tuple[Any, ...]] = None,
    extra_key_token_start: Optional[int] = None,
    extra_key_ranges: Optional[List[Tuple[Any, ...]]] = None,
) -> Optional[Tuple[Any, ...]]:
    """Resolve which cache key salt applies to a block ending at ``block_end``.

    ``extra_key_ranges`` takes precedence over ``extra_keys`` and is intended
    for segmented VLM cache keying.

    ``extra_key_ranges`` must be sorted ascending by start position. The
    function uses early break on the first non-matching entry, so unsorted
    input will produce incorrect results.
    """
    if extra_key_ranges:
        unpacked = [_unpack_extra_key_range(e) for e in extra_key_ranges]
        assert all(
            unpacked[i][0] <= unpacked[i + 1][0] for i in range(len(unpacked) - 1)
        ), "extra_key_ranges must be sorted ascending by start position"
        selected = None
        for start, _end, keys in unpacked:
            if block_end > start:
                selected = keys
            else:
                break
        return selected
    if extra_keys is not None and (
        extra_key_token_start is None or block_end > extra_key_token_start
    ):
        return extra_keys
    return None


def _encode_canonical_value(val: Any, out: bytearray) -> None:
    """Recursive type-tagged length-prefixed binary encoding (collision-free)."""
    if val is None:
        out.append(0x00)
    elif isinstance(val, bool):
        out.append(0x01)
        out.append(1 if val else 0)
    elif isinstance(val, int):
        byte_len = max(1, (val.bit_length() + 8) // 8)
        raw = val.to_bytes(byte_len, "big", signed=True)
        out.append(0x02)
        out.extend(struct.pack(">I", len(raw)))
        out.extend(raw)
    elif isinstance(val, float):
        out.append(0x03)
        out.extend(struct.pack(">d", val))
    elif isinstance(val, str):
        raw = val.encode("utf-8")
        out.append(0x04)
        out.extend(struct.pack(">I", len(raw)))
        out.extend(raw)
    elif isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        out.append(0x05)
        out.extend(struct.pack(">I", len(raw)))
        out.extend(raw)
    elif isinstance(val, TokenSpan):
        raw = val.tobytes()
        out.append(0x09)
        out.extend(struct.pack(">I", len(raw)))
        out.extend(raw)
    elif isinstance(val, tuple):
        out.append(0x06)
        out.extend(struct.pack(">I", len(val)))
        for item in val:
            _encode_canonical_value(item, out)
    elif isinstance(val, list):
        out.append(0x07)
        out.extend(struct.pack(">I", len(val)))
        for item in val:
            _encode_canonical_value(item, out)
    elif isinstance(val, dict):
        items = []
        for k, v in val.items():
            kb = bytearray()
            _encode_canonical_value(k, kb)
            vb = bytearray()
            _encode_canonical_value(v, vb)
            items.append((bytes(kb), bytes(vb)))
        items.sort(key=lambda pair: (pair[0], pair[1]))
        out.append(0x08)
        out.extend(struct.pack(">I", len(items)))
        for kb, vb in items:
            out.extend(kb)
            out.extend(vb)
    else:
        raw = repr(val).encode("utf-8")
        out.append(0x0F)
        out.extend(struct.pack(">I", len(raw)))
        out.extend(raw)


def _encode_extra_key_ranges_v6(
    ranges: List[Tuple[int, Optional[int], int, int, Any]],
) -> bytes:
    """Encode resolved overlapping extra-key ranges with full (start, end) + clipped (rel_s, rel_e)."""
    buf = bytearray()
    buf.extend(struct.pack(">I", len(ranges)))
    for s_abs, e_abs, rel_s, rel_e, keys in ranges:
        buf.extend(
            struct.pack(
                ">qBqqq",
                int(s_abs),
                1 if e_abs is not None else 0,
                int(e_abs) if e_abs is not None else 0,
                int(rel_s),
                int(rel_e),
            )
        )
        _encode_canonical_value(keys, buf)
    return bytes(buf)


def _tokens_to_i4_buffer(token_ids: Sequence[int]) -> Tuple[Any, int]:
    """Return ``(buffer_or_memoryview_of_le_i4, n_tokens)`` without ``str(tuple)``."""
    if isinstance(token_ids, TokenSpan):
        mv = token_ids.as_memoryview()
        return mv, len(token_ids)
    if np is not None and isinstance(token_ids, np.ndarray):
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids array must be 1D, got shape {token_ids.shape}")
        if token_ids.dtype == np.dtype("<i4") and token_ids.flags.c_contiguous:
            return memoryview(token_ids).cast("B"), int(token_ids.size)
        arr = np.ascontiguousarray(token_ids, dtype="<i4")
        return memoryview(arr).cast("B"), int(arr.size)
    if isinstance(token_ids, array.array) and token_ids.typecode == "i" and token_ids.itemsize == 4:
        if sys.byteorder == "little":
            return memoryview(token_ids).cast("B"), len(token_ids)
    if np is not None:
        arr = np.asarray(token_ids, dtype="<i4")
        if arr.ndim != 1:
            raise ValueError(f"token_ids must be 1D sequence, got shape {arr.shape}")
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        return memoryview(arr).cast("B"), int(arr.size)
    arr_std = array.array("i", token_ids)
    if sys.byteorder != "little":
        arr_std.byteswap()
    return memoryview(arr_std).cast("B"), len(arr_std)


# Tail index bounds. Entries are advisory and verified on every lookup.
_TAIL_INDEX_PER_PARENT = 48
_TAIL_INDEX_MAX_PARENTS = 4096

# Canonical HashVersion=2 export for callers inspecting active scheme.
BLOCK_HASH_VERSION = HASH_VERSION_V2

# Canonical block-hash framing version (UP3-P1 / F-PRE-4).
BLOCK_HASH_SCHEMA = "omlx-blk-v2"
_BLK_HASH_PREFIX_V2 = b"omlx-blk-v2\x00"
_BLK_HASH_ROOT_V2 = b"omlx-root"
_PACK_U32_LE = struct.Struct("<I").pack
_PACK_BI_LE = struct.Struct("<BI").pack
_IS_LITTLE_ENDIAN = sys.byteorder == "little"


def _update_token_ids_v2(hasher: hashlib._Hash, token_ids: Any) -> None:
    """Feed token_ids using length-prefixed little-endian <i4 (or <q fallback).

    Fast path: zero-copy memoryview slice for contiguous <i4 / int32 buffers
    (113.9x faster than str(tuple(token_ids))). Fallback: stdlib array('i')
    with automatic <q promotion if any token exceeds int32 bounds.
    """
    if isinstance(token_ids, memoryview):
        mv = token_ids
        if mv.format in ("i", "<i") and mv.c_contiguous and mv.ndim == 1 and _IS_LITTLE_ENDIAN:
            hasher.update(_PACK_BI_LE(4, len(mv)))
            hasher.update(mv.cast("B"))
            return
        if mv.format in ("q", "<q") and mv.c_contiguous and mv.ndim == 1 and _IS_LITTLE_ENDIAN:
            if len(mv) == 0 or (min(mv) >= -2147483648 and max(mv) <= 2147483647):
                arr = array.array("i", mv)
                hasher.update(_PACK_BI_LE(4, len(mv)))
                hasher.update(memoryview(arr).cast("B"))
                return
            hasher.update(_PACK_BI_LE(8, len(mv)))
            hasher.update(mv.cast("B"))
            return
    elif hasattr(token_ids, "dtype") and hasattr(token_ids, "tobytes"):
        # Duck-typed numpy ndarray fast path (zero numpy import!)
        dt_str = str(token_ids.dtype)
        flags = getattr(token_ids, "flags", None)
        if dt_str == "int32" and _IS_LITTLE_ENDIAN and (flags is None or getattr(flags, "c_contiguous", False)):
            raw = memoryview(token_ids).cast("B")
            hasher.update(_PACK_BI_LE(4, len(token_ids)))
            hasher.update(raw)
            return
        if dt_str == "int64" and _IS_LITTLE_ENDIAN and (flags is None or getattr(flags, "c_contiguous", False)):
            if len(token_ids) == 0 or (
                hasattr(token_ids, "min")
                and int(token_ids.min()) >= -2147483648
                and int(token_ids.max()) <= 2147483647
            ):
                arr32 = token_ids.astype("<i4", copy=False)
                hasher.update(_PACK_BI_LE(4, len(arr32)))
                hasher.update(memoryview(arr32).cast("B"))
                return
            raw = memoryview(token_ids).cast("B")
            hasher.update(_PACK_BI_LE(8, len(token_ids)))
            hasher.update(raw)
            return

    n = len(token_ids)
    try:
        arr = array.array("i", token_ids)
        if not _IS_LITTLE_ENDIAN:
            arr.byteswap()
        hasher.update(_PACK_BI_LE(4, n))
        hasher.update(memoryview(arr).cast("B"))
    except OverflowError:
        arr64 = array.array("q", token_ids)
        if not _IS_LITTLE_ENDIAN:
            arr64.byteswap()
        hasher.update(_PACK_BI_LE(8, n))
        hasher.update(memoryview(arr64).cast("B"))


def _update_extra_keys_v2(hasher: hashlib._Hash, extra_keys: tuple[Any, ...] | None) -> None:
    """Length-prefixed framing distinguishing None vs () vs tuple contents."""
    if extra_keys is None:
        hasher.update(b"\x00")
        return
    hasher.update(b"\x01")
    hasher.update(_PACK_U32_LE(len(extra_keys)))
    for ek in extra_keys:
        ek_bytes = ek if isinstance(ek, (bytes, bytearray, memoryview)) else repr(ek).encode("utf-8")
        hasher.update(_PACK_U32_LE(len(ek_bytes)))
        hasher.update(ek_bytes)


def _extract_tokens_for_hash(token_ids: Any) -> Tuple[List[int], bytes]:
    """Normalize any token sequence/buffer/duck-ndarray into (int_list, overflow64_bytes)."""
    if isinstance(token_ids, TokenSpan):
        vals = list(token_ids)
    elif isinstance(token_ids, memoryview):
        vals = list(token_ids)
    elif hasattr(token_ids, "dtype") and hasattr(token_ids, "tobytes"):
        dt_str = str(token_ids.dtype)
        try:
            mv = memoryview(token_ids)
            if dt_str == "int32":
                vals = list(mv.cast("i"))
            elif dt_str == "int64":
                vals = list(mv.cast("q"))
            else:
                vals = [int(x) for x in token_ids]
        except (TypeError, ValueError):
            vals = [int(x) for x in token_ids]
    else:
        vals = [int(x) for x in token_ids]

    has_i64_overflow = any(t < -2147483648 or t > 2147483647 for t in vals)
    if has_i64_overflow:
        arr64 = array.array("q", vals)
        if not _IS_LITTLE_ENDIAN:
            arr64.byteswap()
        return vals, arr64.tobytes()
    return vals, b""


def compute_block_hash(
    parent_hash: Optional[BlockHash],
    token_ids: Any,
    extra_keys: Optional[Tuple[Any, ...]] = None,
    model_name: Optional[str] = None,
    *,
    domain_sep: str = DOMAIN_BLK_V2,
    flags: int = HASH_FLAG_COMMITTED_ONLY,
    tenant_id: str = "",
    cache_salt: str = "",
    model_revision: str = "",
    weight_fingerprint: bytes = b"",
    tokenizer_sha256: bytes = b"",
    tokenizer_fp: str = "",
    kv_quant_format: str = "",
    quant_cfg: str = "",
    numerics: str = "",
    numerics_rev: str = "",
    lora_sig: str = "",
    ced_mode: str = "",
    cache_layout_id: str = "",
    payload_layout: str = "",
    rope_theta: float = 10000.0,
    compress_rope_theta: float = 10000.0,
    original_seq_len: int = 0,
    rope_factor: float = 1.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    max_seq_len: int = 0,
    swa_window_size: int = 128,
    block_size: int | None = None,
    is_tail: bool = False,
    block_start: int = 0,
    extra_key_token_start: int | None = None,
    has_image_mask: bool = False,
    vision_feature_hash: bytes = b"",
    image_mask_digest: bytes = b"",
    quant_mode: str = "",
    extra_key_ranges: list[tuple[Any, ...]] | None = None,
) -> BlockHash:
    """Compute canonical length-framed binary ``<i4`` SHA-256 block hash (HashVersion=2 / Format ``"6"``).

    Unifies UP7-P6 ascending-tag TLV HashVersion=2 with UP4-P7 RT2-D5-09 header fields,
    full overlapping extra-key range provenance (zero clip_ambiguity), and UP3-P1
    memoryview / duck-ndarray / int64-overflow parity.
    """
    vals, overflow64 = _extract_tokens_for_hash(token_ids)
    n_tokens = len(vals)

    effective_flags = int(flags)
    if has_image_mask:
        effective_flags |= HASH_FLAG_HAS_IMAGE_MASK
    # Distinguish parent_hash=None vs parent_hash=b"" (UP4-P7 zero-collision invariant).
    if parent_hash is not None and len(parent_hash) == 0:
        effective_flags |= 0x100
    # Distinguish extra_keys=None vs extra_keys=() (UP3-P1 framing invariant).
    if extra_keys is not None and len(extra_keys) == 0 and extra_key_ranges is None:
        effective_flags |= 0x200

    if block_size is None:
        eff_block_size = n_tokens
    elif is_tail:
        eff_block_size = n_tokens
        if int(block_size) == n_tokens:
            effective_flags |= 0x400
    else:
        eff_block_size = int(block_size)

    eff_tenant = tenant_id
    if cache_salt:
        eff_tenant = f"{eff_tenant}|salt={cache_salt}" if eff_tenant else f"salt={cache_salt}"
    eff_tok_sha = tokenizer_sha256
    if tokenizer_fp and not eff_tok_sha:
        eff_tok_sha = hashlib.sha256(f"tok_fp:{tokenizer_fp}".encode("utf-8")).digest()
    elif tokenizer_fp:
        eff_tok_sha = hashlib.sha256(eff_tok_sha + f"|tok_fp:{tokenizer_fp}".encode("utf-8")).digest()
    eff_kv_quant = kv_quant_format
    if quant_cfg:
        eff_kv_quant = f"{eff_kv_quant}|qcfg={quant_cfg}" if eff_kv_quant else f"qcfg={quant_cfg}"
    eff_numerics = numerics
    if numerics_rev:
        eff_numerics = f"{eff_numerics}|nrev={numerics_rev}" if eff_numerics else f"nrev={numerics_rev}"
    eff_layout = cache_layout_id
    if payload_layout:
        eff_layout = f"{eff_layout}|playout={payload_layout}" if eff_layout else f"playout={payload_layout}"
    eff_lora = lora_sig
    if ced_mode:
        eff_lora = f"{eff_lora}|ced={ced_mode}" if eff_lora else f"ced={ced_mode}"

    v2_ranges: list[tuple[int, bytes | tuple[Any, ...]]] | None = None
    if extra_key_ranges is not None or extra_key_token_start is not None:
        resolved = resolve_block_extra_key_ranges(
            block_start,
            block_start + n_tokens,
            extra_keys=extra_keys,
            extra_key_token_start=extra_key_token_start,
            extra_key_ranges=extra_key_ranges,
        )
        if resolved:
            v2_ranges = [(0, _encode_extra_key_ranges_v6(resolved))]
    elif extra_keys:
        ek_buf = bytearray()
        _encode_canonical_value(extra_keys, ek_buf)
        v2_ranges = [(0, bytes(ek_buf))]

    if overflow64:
        overflow_entry = (max(0, n_tokens), b"i64:" + overflow64)
        v2_ranges = list(v2_ranges) + [overflow_entry] if v2_ranges else [overflow_entry]

    ctx = HashV2Context(
        domain_sep=domain_sep,
        flags=effective_flags,
        tenant_id=eff_tenant,
        model_name=model_name or "",
        model_revision=model_revision,
        weight_fingerprint=weight_fingerprint,
        tokenizer_sha256=eff_tok_sha,
        kv_quant_format=eff_kv_quant,
        numerics=eff_numerics,
        lora_sig=eff_lora,
        cache_layout_id=eff_layout,
        rope_theta=rope_theta,
        compress_rope_theta=compress_rope_theta,
        original_seq_len=original_seq_len,
        rope_factor=rope_factor,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        max_seq_len=max_seq_len,
        swa_window_size=swa_window_size,
        block_size=eff_block_size,
        has_image_mask=has_image_mask,
        vision_feature_hash=vision_feature_hash,
        image_mask_digest=image_mask_digest,
        quant_mode=quant_mode,
    )
    digest = compute_hash_v2(
        ctx,
        bytes(parent_hash) if parent_hash is not None else None,
        vals,
        extra_keys=None,
        extra_key_ranges=v2_ranges,
    )
    return BlockHash(digest)


# =============================================================================
# KVCacheBlock - Following vLLM's design
# =============================================================================

@dataclass
class CacheBlock:
    """
    KV cache block metadata following vLLM's design.

    Each block represents a fixed number of tokens (block_size) worth
    of KV cache data. Blocks can be shared across requests via
    reference counting for prefix caching.

    NOTE: In paged SSD-only mode, blocks do NOT store cache_data in GPU memory.
    All KV cache data is stored on paged SSD via PagedSSDCacheManager, and only
    loaded when needed for inference via BatchGenerator.

    Attributes:
        block_id: Physical block index (0 to num_blocks - 1)
        ref_count: Reference count for sharing (0 = can be evicted)
        block_hash: Content hash for prefix caching and paged SSD storage key
        prev_free_block: Previous block in free list (doubly linked)
        next_free_block: Next block in free list (doubly linked)
        is_null: True if this is the null/placeholder block
        token_count: Number of tokens stored in this block
    """

    block_id: int
    ref_count: int = 0
    block_hash: Optional[BlockHash] = None

    # Doubly linked list pointers for FreeKVCacheBlockQueue
    prev_free_block: Optional["CacheBlock"] = None
    next_free_block: Optional["CacheBlock"] = None

    # Special flags
    is_null: bool = False

    # Metadata
    token_count: int = 0
    last_access: float = field(default_factory=time.time)
    # UP6-P8: Single-owner GPU-resident sealed paired-page pin count (managed ONLY
    # by BlockAwarePrefixCache._v41_pin_lock; 0 for non-V4.1 or unpinned blocks).
    v41_gpu_pin_refcount: int = 0

    def is_full(self, block_size: int) -> bool:
        """Check if block is at capacity."""
        return self.token_count >= block_size

    def is_shared(self) -> bool:
        """Check if block is shared (ref_count > 1)."""
        return self.ref_count > 1

    def reset_hash(self) -> None:
        """Reset block hash when evicted from cache."""
        self.block_hash = None

    def touch(self) -> None:
        """Update last access time."""
        self.last_access = time.time()

    def __repr__(self) -> str:
        prev_id = self.prev_free_block.block_id if self.prev_free_block else None
        next_id = self.next_free_block.block_id if self.next_free_block else None
        hash_str = f", hash={self.block_hash.hex()[:8]}..." if self.block_hash else ""
        return (
            f"CacheBlock(id={self.block_id}, ref={self.ref_count}, "
            f"tokens={self.token_count}, prev={prev_id}, next={next_id}{hash_str})"
        )


# =============================================================================
# FreeKVCacheBlockQueue - O(1) Doubly Linked List (vLLM style)
# =============================================================================

class FreeKVCacheBlockQueue:
    """
    Doubly linked list of free blocks following vLLM's design.

    Provides O(1) operations for:
    - popleft(): Allocate block from front (LRU order)
    - remove(): Remove block from middle (when touched by cache hit)
    - append(): Return block to end (when freed)

    The queue maintains LRU eviction order:
    - Front = least recently used (evict first)
    - Back = most recently used (evict last)

    Uses fake head/tail sentinels to simplify edge cases.
    """

    def __init__(self, blocks: List[CacheBlock]) -> None:
        """
        Initialize queue with all blocks as free.

        Args:
            blocks: List of all CacheBlock objects
        """
        self.num_free_blocks = len(blocks)

        # Initialize doubly linked list
        for i in range(len(blocks)):
            if i > 0:
                blocks[i].prev_free_block = blocks[i - 1]
            if i < len(blocks) - 1:
                blocks[i].next_free_block = blocks[i + 1]

        # Create sentinel nodes (never popped)
        self.fake_head = CacheBlock(block_id=-1)
        self.fake_tail = CacheBlock(block_id=-2)

        if blocks:
            self.fake_head.next_free_block = blocks[0]
            blocks[0].prev_free_block = self.fake_head
            self.fake_tail.prev_free_block = blocks[-1]
            blocks[-1].next_free_block = self.fake_tail
        else:
            self.fake_head.next_free_block = self.fake_tail
            self.fake_tail.prev_free_block = self.fake_head

    def popleft(self) -> CacheBlock:
        """
        Pop and return the first (LRU) free block.

        Raises:
            ValueError: If no free blocks available
        """
        if self.fake_head.next_free_block is self.fake_tail:
            raise ValueError("No free blocks available")

        block = self.fake_head.next_free_block
        assert block is not None

        # Remove from list
        self.fake_head.next_free_block = block.next_free_block
        if block.next_free_block:
            block.next_free_block.prev_free_block = self.fake_head

        block.prev_free_block = None
        block.next_free_block = None
        self.num_free_blocks -= 1

        return block

    def popleft_n(self, n: int) -> List[CacheBlock]:
        """
        Pop n blocks from the front.

        Args:
            n: Number of blocks to allocate

        Returns:
            List of n free blocks

        Raises:
            AssertionError: If not enough free blocks
        """
        if n == 0:
            return []

        assert self.num_free_blocks >= n, f"Need {n} blocks, have {self.num_free_blocks}"

        result = []
        curr = self.fake_head.next_free_block

        for _ in range(n):
            assert curr is not None and curr is not self.fake_tail
            result.append(curr)
            last = curr
            curr = curr.next_free_block
            # Clear pointers
            last.prev_free_block = None
            last.next_free_block = None

        # Reconnect list
        self.fake_head.next_free_block = curr
        if curr:
            curr.prev_free_block = self.fake_head

        self.num_free_blocks -= n
        return result

    def remove(self, block: CacheBlock) -> None:
        """
        Remove a block from the middle of the queue.

        Used when a free block is "touched" (reused by prefix cache hit).

        Args:
            block: Block to remove

        Raises:
            RuntimeError: If block not in queue
        """
        if block.prev_free_block is None or block.next_free_block is None:
            raise RuntimeError(f"Block {block.block_id} not in free queue")

        # Unlink
        block.prev_free_block.next_free_block = block.next_free_block
        block.next_free_block.prev_free_block = block.prev_free_block
        block.prev_free_block = None
        block.next_free_block = None

        self.num_free_blocks -= 1

    def append(self, block: CacheBlock) -> None:
        """
        Append a block to the end (MRU position).

        Args:
            block: Block to append
        """
        last = self.fake_tail.prev_free_block
        assert last is not None

        last.next_free_block = block
        block.prev_free_block = last
        block.next_free_block = self.fake_tail
        self.fake_tail.prev_free_block = block

        self.num_free_blocks += 1

    def append_n(self, blocks: List[CacheBlock]) -> None:
        """
        Append multiple blocks to the end.

        Args:
            blocks: Blocks to append (in order)
        """
        if not blocks:
            return

        last = self.fake_tail.prev_free_block
        assert last is not None

        for block in blocks:
            block.prev_free_block = last
            last.next_free_block = block
            last = block

        last.next_free_block = self.fake_tail
        self.fake_tail.prev_free_block = last

        self.num_free_blocks += len(blocks)

    def get_all_free_blocks(self) -> List[CacheBlock]:
        """Get all free blocks (for testing)."""
        result = []
        curr = self.fake_head.next_free_block
        while curr and curr is not self.fake_tail:
            result.append(curr)
            curr = curr.next_free_block
        return result


# =============================================================================
# BlockHashToBlockMap - Hash-based prefix cache (vLLM style)
# =============================================================================

class BlockHashToBlockMap:
    """
    Cache mapping block hashes to blocks for prefix caching.

    Follows vLLM's design where the same hash can map to multiple
    blocks (for different KV cache groups in hybrid models).
    """

    def __init__(self) -> None:
        self._radix_index = PrefixRadixIndex()
        # Authoritative storage keyed strictly by radix node handle (no duplicate hash dict).
        self._nodes: dict[int, CacheBlock | dict[int, CacheBlock]] = {}
        self._node_hashes: dict[int, BlockHash] = {}
        # O(1) reverse map from normalized 32 B radix key -> node handle.
        self._key_to_handle: dict[bytes, int] = {}

    @staticmethod
    def _to_index_key(block_hash: BlockHash) -> bytes:
        raw = bytes(block_hash)
        if len(raw) == 32:
            return raw
        return hashlib.sha256(raw).digest()

    def get_block(self, block_hash: BlockHash) -> Optional[CacheBlock]:
        """Look up block authoritatively via slab-indexed PrefixRadixIndex."""
        res = self._radix_index.lookup(self._to_index_key(block_hash))
        if res is None:
            return None
        handle = int(res["handle"])
        blocks = self._nodes.get(handle)
        if blocks is None:
            return None
        if isinstance(blocks, CacheBlock):
            return blocks
        if isinstance(blocks, dict):
            return next(iter(blocks.values()), None)
        return None

    def insert(
        self,
        block_hash: BlockHash,
        block: CacheBlock,
        *,
        parent_handle: int = 0,
        prefix_len: int = 0,
        byte_size: int = 1,
    ) -> int:
        """Insert a block into authoritative PrefixRadixIndex + handle map."""
        idx_key = self._to_index_key(block_hash)
        handle = int(
            self._radix_index.insert(
                idx_key,
                parent_handle=parent_handle,
                block_id=int(block.block_id),
                token_count=int(block.token_count),
                prefix_len=int(prefix_len or block.token_count),
                byte_size=max(1, int(byte_size)),
                now_ns=time.monotonic_ns(),
            )
        )
        self._node_hashes[handle] = block_hash
        self._key_to_handle[idx_key] = handle
        existing = self._nodes.get(handle)
        if existing is None:
            self._nodes[handle] = block
        elif isinstance(existing, CacheBlock):
            if existing.block_id == block.block_id:
                self._nodes[handle] = block
            else:
                self._nodes[handle] = {
                    existing.block_id: existing,
                    block.block_id: block,
                }
        elif isinstance(existing, dict):
            existing[block.block_id] = block
        self._radix_index.set_ref_count(idx_key, max(0, int(block.ref_count)))
        self._radix_index.set_pinned(idx_key, block.ref_count > 0)
        return handle

    def pop(self, block_hash: BlockHash, block_id: int) -> Optional[CacheBlock]:
        """Remove and return a specific block from authoritative radix index."""
        idx_key = self._to_index_key(block_hash)
        res = self._radix_index.lookup(idx_key)
        if res is None:
            return None
        handle = int(res["handle"])
        blocks = self._nodes.get(handle)
        if blocks is None:
            return None

        if isinstance(blocks, CacheBlock):
            if blocks.block_id == block_id:
                self._nodes.pop(handle, None)
                self._node_hashes.pop(handle, None)
                self._key_to_handle.pop(idx_key, None)
                self._radix_index.remove_force(idx_key)
                return blocks
            return None

        if isinstance(blocks, dict):
            block = blocks.pop(block_id, None)
            if not blocks:
                self._nodes.pop(handle, None)
                self._node_hashes.pop(handle, None)
                self._key_to_handle.pop(idx_key, None)
                self._radix_index.remove_force(idx_key)
            return block

        return None

    def remove_hash(self, block_hash: BlockHash | bytes) -> bool:
        """Hash-only removal cleaning radix node, handle map, and reverse index."""
        idx_key = self._to_index_key(BlockHash(bytes(block_hash)))
        handle = self._key_to_handle.pop(idx_key, None)
        if handle is not None:
            self._nodes.pop(handle, None)
            self._node_hashes.pop(handle, None)
        removed = bool(self._radix_index.remove_force(idx_key))
        return removed or (handle is not None)

    def set_ref_count(self, block_hash: BlockHash, ref_count: int) -> bool:
        """Mirror block reference count into leaf-first eviction tracker."""
        return self._radix_index.set_ref_count(self._to_index_key(block_hash), ref_count)

    def set_pinned(self, block_hash: BlockHash, pinned: bool) -> bool:
        """Pin/unpin a block hash against leaf-first eviction."""
        return self._radix_index.set_pinned(self._to_index_key(block_hash), pinned)

    def pop_leaf_eviction_candidate(
        self,
    ) -> tuple[BlockHash, CacheBlock | dict[int, CacheBlock] | None] | None:
        """Pop one O(1) leaf-first eviction candidate and drop its handle mapping."""
        idx_key = self._radix_index.pop_leaf_eviction_candidate()
        if idx_key is None:
            return None
        handle = self._key_to_handle.pop(idx_key, None)
        if handle is not None:
            bh = self._node_hashes.pop(handle, BlockHash(idx_key))
            entry = self._nodes.pop(handle, None)
            return bh, entry
        return BlockHash(idx_key), None

    def radix_stats(self) -> dict[str, Any]:
        """Return radix index / Hazard Pointer statistics."""
        return self._radix_index.stats()

    def __len__(self) -> int:
        return len(self._nodes)

    def clear(self) -> None:
        self._nodes.clear()
        self._node_hashes.clear()
        self._key_to_handle.clear()
        self._radix_index.clear()


# =============================================================================
# BlockTable - Per-request block mapping
# =============================================================================

@dataclass
class BlockTable:
    """
    Per-request block table mapping logical to physical blocks.

    Similar to vLLM's block table, this maps a request's token positions
    to physical cache blocks.

    Attributes:
        request_id: Unique request identifier
        block_ids: List of physical block IDs
        num_tokens: Total number of cached tokens
    """

    request_id: str
    block_ids: List[int] = field(default_factory=list)
    num_tokens: int = 0
    block_hashes: list[BlockHash] = field(default_factory=list)

    def add_block(
        self,
        block_id: int,
        num_tokens: int,
        block_hash: BlockHash | None = None,
    ) -> None:
        """Add a block to the table."""
        self.block_ids.append(block_id)
        self.num_tokens += num_tokens
        if block_hash is not None:
            self.block_hashes.append(block_hash)

    def truncate_to_tokens(self, kept_tokens: int, block_size: int) -> None:
        """vllm#61160: truncate block_hashes/block_ids strictly on rewind/abort/peel."""
        kept = max(0, int(kept_tokens))
        bs = max(1, int(block_size))
        keep_full = kept // bs
        if len(self.block_hashes) > keep_full:
            del self.block_hashes[keep_full:]
        if len(self.block_ids) > keep_full:
            del self.block_ids[keep_full:]
        self.num_tokens = min(self.num_tokens, kept)

    def publish_committed_hashes(
        self, committed_slot_pos: int, block_size: int
    ) -> list[BlockHash]:
        """vllm#53912: expose block hashes strictly up to committed slot_pos."""
        if committed_slot_pos < 0 or block_size <= 0:
            return []
        committed_blocks = (int(committed_slot_pos) + 1) // int(block_size)
        return self.block_hashes[:committed_blocks]

    def __len__(self) -> int:
        return len(self.block_ids)

    def copy(self, new_request_id: str) -> "BlockTable":
        """Create a copy with new request ID."""
        return BlockTable(
            request_id=new_request_id,
            block_ids=self.block_ids.copy(),
            num_tokens=self.num_tokens,
            block_hashes=self.block_hashes.copy(),
        )


# =============================================================================
# PagedCacheManager - Main manager (vLLM BlockPool style)
# =============================================================================

class PagedCacheManager(CacheManager):
    """
    Paged KV cache manager following vLLM's BlockPool architecture.

    Features:
    - Block allocation/deallocation with reference counting
    - Prefix sharing via chain-based hash deduplication
    - Copy-on-Write for efficient forking
    - O(1) LRU eviction using doubly linked list

    Implements the CacheManager ABC interface for consistency with other
    cache implementations in oMLX.

    Args:
        block_size: Number of tokens per block (default: 64)
        max_blocks: Maximum number of blocks to allocate (default: 1000)
        enable_caching: Whether to enable prefix caching (default: True)
    """

    def __init__(
        self,
        block_size: int = 64,
        max_blocks: int = 1000,
        enable_caching: bool = True,
        model_name: str = "",
        initial_blocks: int = 256,
    ):
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.enable_caching = enable_caching
        self.model_name = model_name
        self.initial_blocks = initial_blocks

        # Warn if model_name is not set (cache isolation may not work)
        if not model_name:
            logger.warning(
                "PagedCacheManager initialized without model_name. "
                "Cache isolation between models may not work correctly."
            )

        # Dynamic allocation tracking
        # Only create initial blocks; grow dynamically as needed up to max_blocks
        initial_count = min(initial_blocks, max_blocks)
        self._current_allocated_count = initial_count

        # Create only initial blocks (memory optimization)
        self.blocks: List[CacheBlock] = [
            CacheBlock(block_id=i) for i in range(initial_count)
        ]

        # Free block queue (doubly linked list for O(1) LRU)
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Hash-to-block cache for prefix caching
        self.cached_block_hash_to_block = BlockHashToBlockMap()

        # Request to block table mapping
        self.request_tables: Dict[str, BlockTable] = {}

        # Allocated blocks (for fast lookup)
        self.allocated_blocks: Dict[int, CacheBlock] = {}

        # Reserve null block (block 0) - never freed
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True
        self.null_block.ref_count = 1
        self.allocated_blocks[self.null_block.block_id] = self.null_block

        # Statistics - track actual created blocks, not max
        self.stats = PagedCacheStats(
            total_blocks=initial_count,
            allocated_blocks=1,  # null block
            free_blocks=initial_count - 1,
        )

        # Thread safety
        self._lock = threading.RLock()

        # paged SSD cache manager for storage (set via set_paged_ssd_cache_manager)
        self._paged_ssd_cache_manager: Optional[Any] = None

        # Lifecycle hooks for hash-keyed side indexes (e.g. the prefix index
        # in BlockAwarePrefixCache). on_block_hash_dropped fires when a
        # (hash -> block) association ceases to exist; on_hash_map_cleared
        # fires after a wholesale hash-map clear. Callbacks may run with
        # self._lock held and must not call back into this manager.
        self.on_block_hash_dropped: Callable[[BlockHash], None] | None = None
        self.on_hash_map_cleared: Callable[[], None] | None = None

        # Tail blocks by chain parent (None for a root). A tail is shorter
        # than a block, so the grid walk cannot derive its hash.
        self._tail_index: Dict[Optional[BlockHash], "OrderedDict[BlockHash, int]"] = {}
        # Tails shared across conversations, capped apart from ordinary tails.
        self._shared_tails: set[BlockHash] = set()
        # Single shared source of live HashVersion=2 kwargs (no split-brain hashing).
        self._hash_v2_kwargs_provider: Callable[[], dict[str, Any]] | None = None

        logger.info(
            f"PagedCacheManager initialized: block_size={block_size}, "
            f"initial_blocks={initial_count}, max_blocks={max_blocks}, "
            f"max_tokens={block_size * max_blocks}"
        )

    def set_paged_ssd_cache_manager(self, paged_ssd_cache_manager: Any) -> None:
        """
        Set paged SSD cache manager for tiered storage.

        When set, evicted blocks will be saved to paged SSD before clearing
        GPU memory, allowing them to be restored later.

        Args:
            paged_ssd_cache_manager: PagedSSDCacheManager instance
        """
        self._paged_ssd_cache_manager = paged_ssd_cache_manager
        logger.info("paged SSD cache manager connected to PagedCacheManager")

    # =========================================================================
    # Dynamic Block Pool Growth (Elastic KV Cache)
    # =========================================================================

    def _grow_blocks(self, additional_blocks: int) -> int:
        """
        Dynamically expand the block pool.

        This method is called when more blocks are needed but the current
        pool is exhausted. It creates new blocks up to max_blocks limit.

        Args:
            additional_blocks: Number of blocks to add.

        Returns:
            Number of blocks actually created.
        """
        with self._lock:
            available = self.max_blocks - self._current_allocated_count
            to_create = min(additional_blocks, available)

            if to_create <= 0:
                return 0

            start_id = self._current_allocated_count
            new_blocks = [
                CacheBlock(block_id=i)
                for i in range(start_id, start_id + to_create)
            ]

            self.blocks.extend(new_blocks)
            self.free_block_queue.append_n(new_blocks)
            self._current_allocated_count += to_create

            self.stats.total_blocks = self._current_allocated_count
            self.stats.free_blocks = self.free_block_queue.num_free_blocks

            logger.info(
                f"Block pool grown: +{to_create}, "
                f"total={self._current_allocated_count}/{self.max_blocks}"
            )
            return to_create

    # =========================================================================
    # Block Allocation (vLLM style)
    # =========================================================================

    def allocate_block(self) -> Optional[CacheBlock]:
        """
        Allocate a new cache block.

        Returns:
            CacheBlock if available, None if out of memory.
        """
        with self._lock:
            if self.free_block_queue.num_free_blocks == 0:
                # Try to grow the block pool dynamically
                grown = self._grow_blocks(min(256, self.max_blocks - self._current_allocated_count))
                if grown == 0:
                    logger.warning("Out of cache blocks (max reached)")
                    return None

            block = self.free_block_queue.popleft()

            # Evict from hash cache if needed
            if self.enable_caching:
                self._maybe_evict_cached_block(block)

            block.ref_count = 1
            block.touch()
            self.allocated_blocks[block.block_id] = block

            self.stats.allocated_blocks += 1
            self.stats.free_blocks -= 1

            return block

    def get_new_blocks(self, num_blocks: int) -> List[CacheBlock]:
        """
        Allocate multiple blocks at once (vLLM style).

        Args:
            num_blocks: Number of blocks to allocate

        Returns:
            List of allocated blocks

        Raises:
            ValueError: If not enough free blocks even after dynamic growth
        """
        with self._lock:
            if num_blocks > self.free_block_queue.num_free_blocks:
                # Try to grow the block pool dynamically
                needed = num_blocks - self.free_block_queue.num_free_blocks
                self._grow_blocks(needed + 128)  # Extra buffer for future allocations

            if num_blocks > self.free_block_queue.num_free_blocks:
                raise ValueError(
                    f"Cannot allocate {num_blocks} blocks, "
                    f"only {self.free_block_queue.num_free_blocks} available "
                    f"(max={self.max_blocks})"
                )

            blocks = self.free_block_queue.popleft_n(num_blocks)

            for block in blocks:
                if self.enable_caching:
                    self._maybe_evict_cached_block(block)

                block.ref_count = 1
                block.touch()
                self.allocated_blocks[block.block_id] = block

            self.stats.allocated_blocks += num_blocks
            self.stats.free_blocks -= num_blocks

            return blocks

    def _notify_hash_dropped(self, block_hash: BlockHash | None) -> None:
        """Fire on_block_hash_dropped once a hash maps to no block at all.

        Called from every path that can kill a (hash -> block) association —
        the internal free/evict paths hold self._lock, while the prefix
        cache's own map pops call it lock-free (dict reads and the callback's
        dict.pop are GIL-atomic). The get_block re-check keeps hybrid models
        correct: the same hash can map to several blocks (one per KV cache
        group), and the association only dies with the last one.
        """
        if block_hash is None or self.on_block_hash_dropped is None:
            return
        if self.cached_block_hash_to_block.get_block(block_hash) is None:
            self.on_block_hash_dropped(block_hash)

    def _maybe_evict_cached_block(self, block: CacheBlock) -> bool:
        """
        Evict a block from the hash cache if present.

        In paged SSD-only mode, block data is always on paged SSD, so this just
        removes the block from the cache index.

        Args:
            block: Block to evict

        Returns:
            True if block was evicted from cache
        """
        if block.block_hash is None:
            return False

        block_hash = block.block_hash
        evicted = self.cached_block_hash_to_block.pop(block_hash, block.block_id)
        self._notify_hash_dropped(block_hash)

        if evicted:
            block.reset_hash()
            self.stats.evictions += 1
            return True

        return False

    def free_block(self, block_id: int) -> bool:
        """
        Free a cache block (decrements ref_count, frees if 0).

        Returns:
            True if block was freed, False if still referenced.
        """
        with self._lock:
            if block_id not in self.allocated_blocks:
                logger.warning(f"Attempted to free unknown block: {block_id}")
                return False

            block = self.allocated_blocks[block_id]
            if block.is_null:
                return False  # Never free null block

            block.ref_count -= 1
            if block.block_hash is not None:
                self.cached_block_hash_to_block.set_ref_count(
                    block.block_hash, max(0, block.ref_count)
                )
                self.cached_block_hash_to_block.set_pinned(
                    block.block_hash, block.ref_count > 0
                )

            if block.ref_count <= 0:
                # Remove from hash cache
                if block.block_hash is not None:
                    self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
                    self._notify_hash_dropped(block.block_hash)

                # Free-queue blocks carry no hash or token count.
                block.reset_hash()
                self.stats.total_tokens_cached -= block.token_count
                block.token_count = 0

                # Remove from allocated
                del self.allocated_blocks[block_id]

                # Add to free queue (back = MRU)
                self.free_block_queue.append(block)

                self.stats.allocated_blocks -= 1
                self.stats.free_blocks += 1

                return True

            return False

    def set_hash_v2_kwargs_provider(
        self, provider: Callable[[], dict[str, Any]] | None
    ) -> None:
        """Register the single live HashVersion=2 context kwargs provider."""
        self._hash_v2_kwargs_provider = provider

    def _compute_chain_block_hash(
        self,
        parent_hash: BlockHash | None,
        token_ids: Sequence[int],
        extra_keys: tuple[Any, ...] | None = None,
        *,
        block_start: int = 0,
        extra_key_token_start: int | None = None,
        extra_key_ranges: list[tuple[Any, ...]] | None = None,
    ) -> BlockHash:
        extra_kw: dict[str, Any] = {}
        if self._hash_v2_kwargs_provider is not None:
            extra_kw = dict(self._hash_v2_kwargs_provider())
        # Always bind block_size to the actual token slice length so partial/tail
        # blocks never inherit self.block_size and split-brain against prefix_cache.
        extra_kw["block_size"] = len(token_ids)
        return compute_block_hash(
            parent_hash,
            token_ids,
            extra_keys=extra_keys,
            model_name=self.model_name,
            block_start=block_start,
            extra_key_token_start=extra_key_token_start,
            extra_key_ranges=extra_key_ranges,
            **extra_kw,
        )

    def touch(self, blocks: Iterable[CacheBlock]) -> None:
        """
        Touch blocks to prevent eviction (cache hit, vLLM style).

        Increments ref_count and removes from free queue if needed.

        Args:
            blocks: Blocks to touch
        """
        with self._lock:
            for block in blocks:
                if block.ref_count == 0 and not block.is_null:
                    # Block is in free queue, remove it
                    try:
                        self.free_block_queue.remove(block)
                        self.stats.free_blocks -= 1
                        self.stats.allocated_blocks += 1
                        self.allocated_blocks[block.block_id] = block
                    except RuntimeError:
                        pass  # Block not in queue

                block.ref_count += 1
                block.touch()
                if block.block_hash is not None:
                    self.cached_block_hash_to_block.set_ref_count(
                        block.block_hash, block.ref_count
                    )
                    self.cached_block_hash_to_block.set_pinned(block.block_hash, True)

    # =========================================================================
    # Reference Counting
    # =========================================================================

    def evict_leaf_candidate(self) -> BlockHash | None:
        """Evict one unreferenced leaf block via O(1) radix leaf-first eviction."""
        with self._lock:
            popped = self.cached_block_hash_to_block.pop_leaf_eviction_candidate()
            if popped is None:
                return None
            bh, entry = popped
            blks: list[CacheBlock] = []
            if isinstance(entry, CacheBlock):
                blks = [entry]
            elif isinstance(entry, dict):
                blks = list(entry.values())
            for blk in blks:
                blk.reset_hash()
                if blk.ref_count <= 0 and blk.block_id in self.allocated_blocks:
                    self.stats.total_tokens_cached = max(
                        0, self.stats.total_tokens_cached - blk.token_count
                    )
                    blk.token_count = 0
                    del self.allocated_blocks[blk.block_id]
                    self.free_block_queue.append(blk)
                    self.stats.allocated_blocks -= 1
                    self.stats.free_blocks += 1
            self.stats.evictions += 1
            self._notify_hash_dropped(bh)
            return bh

    def increment_ref(self, block_id: int) -> bool:
        """Increment reference count for a block."""
        with self._lock:
            if block_id not in self.allocated_blocks:
                return False

            block = self.allocated_blocks[block_id]
            block.ref_count += 1
            block.touch()
            if block.block_hash is not None:
                self.cached_block_hash_to_block.set_ref_count(
                    block.block_hash, block.ref_count
                )
                self.cached_block_hash_to_block.set_pinned(block.block_hash, True)

            if block.ref_count == 2:
                self.stats.shared_blocks += 1

            return True

    def acquire_cached_block(
        self, block_id: int, expected_hash: BlockHash
    ) -> CacheBlock | None:
        """Atomically take a reference on a block iff it still holds a hash.

        Prefix-index entries can outlive the blocks they point at (a block
        may have been freed and reused for other content). Checking the hash
        and taking the reference under the same lock keeps a concurrent
        eviction from slipping in between the two steps.

        Args:
            block_id: Physical block index to acquire.
            expected_hash: Chain hash the block must still hold.

        Returns:
            The block on success, None when it is gone or reassigned.
        """
        with self._lock:
            block = self.allocated_blocks.get(block_id)
            if (
                block is None
                or block.is_null
                or block.block_hash != expected_hash
            ):
                return None
            block.ref_count += 1
            block.touch()
            self.cached_block_hash_to_block.set_ref_count(
                expected_hash, block.ref_count
            )
            self.cached_block_hash_to_block.set_pinned(expected_hash, True)
            if block.ref_count == 2:
                self.stats.shared_blocks += 1
            return block

    def decrement_ref(self, block_id: int) -> bool:
        """Decrement reference count (alias for free_block)."""
        return self.free_block(block_id)

    def release_for_eviction(self, block_ids: List[int]) -> int:
        """
        Release blocks for eviction without removing from allocated_blocks.

        Decrements ref_count so blocks become evictable, but keeps them in
        allocated_blocks so they can still be found by cache lookups.

        Args:
            block_ids: List of block IDs to release.

        Returns:
            Number of blocks released.
        """
        released = 0
        with self._lock:
            for block_id in block_ids:
                block = self.allocated_blocks.get(block_id)
                if block is None or block.is_null:
                    continue

                if block.ref_count > 0:
                    block.ref_count -= 1
                    released += 1
                    if block.block_hash is not None:
                        self.cached_block_hash_to_block.set_ref_count(
                            block.block_hash, block.ref_count
                        )
                        self.cached_block_hash_to_block.set_pinned(
                            block.block_hash, block.ref_count > 0
                        )

                    if block.ref_count == 1:
                        self.stats.shared_blocks = max(0, self.stats.shared_blocks - 1)

        return released

    # =========================================================================
    # Prefix Caching (vLLM chain-hash style)
    # =========================================================================

    def get_cached_block(self, block_hash: BlockHash) -> Optional[CacheBlock]:
        """
        Get a cached block by its hash (vLLM style).

        Args:
            block_hash: Content hash of the block

        Returns:
            Cached block if found, None otherwise
        """
        if not self.enable_caching:
            return None

        with self._lock:
            block = self.cached_block_hash_to_block.get_block(block_hash)
            if block:
                self.stats.hits += 1
            else:
                self.stats.misses += 1
            return block

    def cache_full_blocks(
        self,
        blocks: List[CacheBlock],
        token_ids: Sequence[int],
        num_cached_blocks: int,
        num_full_blocks: int,
        extra_keys: Optional[Tuple[Any, ...]] = None,
        extra_key_token_start: Optional[int] = None,
        extra_key_ranges: Optional[List[Tuple[Any, ...]]] = None,
    ) -> None:
        """
        Cache full blocks for prefix caching (vLLM style).

        Computes chain hashes and adds blocks to the cache.

        Args:
            blocks: All blocks for the request
            token_ids: All token IDs for the request
            num_cached_blocks: Number of blocks already cached
            num_full_blocks: Number of full blocks to cache
            extra_keys: Additional keys for hash (e.g., VLM image hash)
            extra_key_token_start: Optional start offset for ``extra_keys``
            extra_key_ranges: Optional sorted ranges covering multimodal segments
        """
        if not self.enable_caching:
            return

        if num_cached_blocks >= num_full_blocks:
            return

        with self._lock:
            # Get parent hash from last cached block
            parent_hash = None
            if num_cached_blocks > 0:
                parent_hash = blocks[num_cached_blocks - 1].block_hash

            for i in range(num_cached_blocks, num_full_blocks):
                block = blocks[i]
                if block.block_hash is not None:
                    parent_hash = block.block_hash
                    continue  # Already cached

                # Get tokens for this block
                start = i * self.block_size
                end = start + self.block_size
                block_tokens = token_ids[start:end]

                # Compute chain hash via single shared HashVersion=2 context.
                block_hash = self._compute_chain_block_hash(
                    parent_hash,
                    block_tokens,
                    extra_keys=extra_keys,
                    block_start=start,
                    extra_key_token_start=extra_key_token_start,
                    extra_key_ranges=extra_key_ranges,
                )
                block.block_hash = block_hash
                block.token_count = len(block_tokens)

                # Add to cache (insert syncs ref_count/pinned to radix index)
                self.cached_block_hash_to_block.insert(block_hash, block)

                parent_hash = block_hash

    def get_computed_blocks(
        self,
        token_ids: Sequence[int],
        extra_keys: Optional[Tuple[Any, ...]] = None,
        extra_key_token_start: Optional[int] = None,
        extra_key_ranges: Optional[List[Tuple[Any, ...]]] = None,
    ) -> Tuple[List[CacheBlock], int]:
        """
        Find cached blocks for a token prefix (vLLM style).

        Args:
            token_ids: Token IDs to look up
            extra_keys: Additional keys for hash (e.g., VLM image hash)

        Returns:
            Tuple of (cached_blocks, num_cached_tokens)
        """
        if not self.enable_caching:
            return [], 0

        with self._lock:
            cached_blocks = []
            parent_hash = None
            num_cached_tokens = 0

            num_full_blocks = len(token_ids) // self.block_size

            for i in range(num_full_blocks):
                start = i * self.block_size
                end = start + self.block_size
                block_tokens = token_ids[start:end]

                # Compute expected hash via single shared HashVersion=2 context
                # with full overlapping range provenance.
                block_hash = self._compute_chain_block_hash(
                    parent_hash,
                    block_tokens,
                    extra_keys=extra_keys,
                    block_start=start,
                    extra_key_token_start=extra_key_token_start,
                    extra_key_ranges=extra_key_ranges,
                )

                # Look up in cache
                cached_block = self.cached_block_hash_to_block.get_block(block_hash)

                # Lazy restore: if not in memory but exists on SSD, register it
                if cached_block is None and self._paged_ssd_cache_manager is not None:
                    if self._paged_ssd_cache_manager.has_block(block_hash):
                        # Use standard allocation path so we handle an empty
                        # free queue gracefully (grow/evict) and keep stats in sync.
                        block = self.allocate_block()
                        if block is not None:
                            block.block_hash = block_hash
                            block.token_count = self.block_size
                            # Cold-registered blocks are metadata-only until a
                            # request claims them via increment_ref().
                            block.ref_count = 0
                            self.cached_block_hash_to_block.insert(
                                block_hash, block
                            )
                            cached_block = block

                if cached_block is None:
                    self.stats.misses += 1
                    # Block-0 (or interior) miss breaks chained hash walk immediately.
                    break

                cached_blocks.append(cached_block)
                parent_hash = block_hash
                num_cached_tokens += self.block_size
                self.stats.hits += 1

            # A tail under the last matched block (or the root) may still
            # cover the tokens that follow the grid walk.
            if num_cached_tokens < len(token_ids):
                tail_block = self._match_tail_block(
                    token_ids,
                    parent_hash,
                    num_cached_tokens,
                    extra_keys=extra_keys,
                    extra_key_token_start=extra_key_token_start,
                    extra_key_ranges=extra_key_ranges,
                )
                if tail_block is not None:
                    cached_blocks.append(tail_block)
                    num_cached_tokens += tail_block.token_count
                    self.stats.hits += 1

            return cached_blocks, num_cached_tokens

    # =========================================================================
    # Legacy hash methods (for backwards compatibility)
    # =========================================================================

    def find_cached_block(
        self,
        tokens: Sequence[int],
        parent_hash: Optional[BlockHash] = None,
        extra_keys: Optional[Tuple[Any, ...]] = None,
        *,
        block_start: int = 0,
        extra_key_token_start: Optional[int] = None,
        extra_key_ranges: Optional[List[Tuple[Any, ...]]] = None,
    ) -> Optional[CacheBlock]:
        """
        Find a cached block matching the given tokens using chain hash.

        Args:
            tokens: Token IDs to look up
            parent_hash: Hash of the parent block (for chain), or None for first block
            extra_keys: Additional keys for hash (e.g., VLM image hash)
            block_start: Absolute token start index for range provenance
            extra_key_token_start: Optional start offset for ``extra_keys``
            extra_key_ranges: Optional sorted ranges covering multimodal segments

        Returns:
            Cached block if found, None otherwise
        """
        if not self.enable_caching:
            return None

        with self._lock:
            block_hash = self._compute_chain_block_hash(
                parent_hash,
                tokens,
                extra_keys=extra_keys,
                block_start=block_start,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
            )
            block = self.cached_block_hash_to_block.get_block(block_hash)
            if block:
                block.touch()
                self.stats.hits += 1
                return block

            self.stats.misses += 1
            return None

    def register_block_hash(
        self,
        block: CacheBlock,
        tokens: Sequence[int],
        parent_hash: Optional[BlockHash] = None,
        extra_keys: Optional[Tuple[Any, ...]] = None,
        *,
        block_start: int = 0,
        extra_key_token_start: Optional[int] = None,
        extra_key_ranges: Optional[List[Tuple[Any, ...]]] = None,
    ) -> None:
        """
        Register a block's hash for deduplication using chain hash.

        Args:
            block: Block to register
            tokens: Token IDs in this block
            parent_hash: Hash of the parent block (for chain), or None for first block
            extra_keys: Additional keys for hash (e.g., VLM image hash)
            block_start: Absolute token start index for range provenance
            extra_key_token_start: Optional start offset for ``extra_keys``
            extra_key_ranges: Optional sorted ranges covering multimodal segments
        """
        if not self.enable_caching:
            return

        with self._lock:
            block_hash = self._compute_chain_block_hash(
                parent_hash,
                tokens,
                extra_keys=extra_keys,
                block_start=block_start,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
            )
            block.block_hash = block_hash
            self.cached_block_hash_to_block.insert(block_hash, block)

    def register_tail_block(
        self,
        parent_hash: Optional[BlockHash],
        tail_hash: BlockHash,
        token_count: int,
        shared: bool = False,
    ) -> None:
        """Index a tail block under its chain parent for later lookup.

        Shared tails have their own cap of half the slots, so one-off tails
        neither evict them nor lose room to them.
        """
        if token_count <= 0:
            return
        with self._lock:
            if (
                parent_hash not in self._tail_index
                and len(self._tail_index) >= _TAIL_INDEX_MAX_PARENTS
            ):
                self._tail_index.clear()
                self._shared_tails.clear()
            tails = self._tail_index.setdefault(parent_hash, OrderedDict())
            tails.pop(tail_hash, None)
            tails[tail_hash] = token_count
            if shared:
                self._shared_tails.add(tail_hash)
            while len(tails) > _TAIL_INDEX_PER_PARENT:
                shared = [h for h in tails if h in self._shared_tails]
                if len(tails) - len(shared) > _TAIL_INDEX_PER_PARENT:
                    victim = next(h for h in tails if h not in self._shared_tails)
                elif len(shared) > _TAIL_INDEX_PER_PARENT // 2:
                    victim = shared[0]
                else:
                    break
                del tails[victim]
                self._shared_tails.discard(victim)

    def is_shared_tail(self, block_hash: Any) -> bool:
        return block_hash in self._shared_tails

    def seed_tail_blocks(
        self, entries: Iterable[Tuple[Optional[BlockHash], BlockHash, int]]
    ) -> int:
        """Rebuild the tail index from persisted block metadata."""
        seeded = 0
        for parent_hash, tail_hash, token_count in entries:
            self.register_tail_block(parent_hash, tail_hash, token_count)
            seeded += 1
        return seeded

    def _match_tail_block(
        self,
        token_ids: Sequence[int],
        parent_hash: Optional[BlockHash],
        start: int,
        extra_keys: Optional[Tuple[Any, ...]] = None,
        extra_key_token_start: Optional[int] = None,
        extra_key_ranges: Optional[List[Tuple[Any, ...]]] = None,
    ) -> Optional[CacheBlock]:
        """Find the longest tail block that prefixes ``token_ids[start:]``.

        Stale entries are dropped on the way. Called with ``self._lock`` held.
        """
        tails = self._tail_index.get(parent_hash)
        if not tails:
            return None
        remaining = len(token_ids) - start
        for tail_hash, length in sorted(tails.items(), key=lambda kv: -kv[1]):
            if length > remaining:
                continue
            end = start + length
            expected = self._compute_chain_block_hash(
                parent_hash,
                token_ids[start:end],
                extra_keys=extra_keys,
                block_start=start,
                extra_key_token_start=extra_key_token_start,
                extra_key_ranges=extra_key_ranges,
            )
            if expected != tail_hash:
                continue
            block = self.cached_block_hash_to_block.get_block(tail_hash)
            if block is None:
                ssd = self._paged_ssd_cache_manager
                if ssd is None or not ssd.has_block(tail_hash):
                    tails.pop(tail_hash, None)
                    self._shared_tails.discard(tail_hash)
                    if not tails:
                        self._tail_index.pop(parent_hash, None)
                    continue
                block = self.allocate_block()
                if block is None:
                    return None
                block.block_hash = tail_hash
                block.token_count = length
                block.ref_count = 0
                self.cached_block_hash_to_block.insert(tail_hash, block)
            tails.move_to_end(tail_hash)
            return block
        return None

    # =========================================================================
    # Block Table Management
    # =========================================================================

    def create_block_table(self, request_id: str) -> BlockTable:
        """Create a new block table for a request."""
        with self._lock:
            table = BlockTable(request_id=request_id)
            self.request_tables[request_id] = table
            return table

    def get_block_table(self, request_id: str) -> Optional[BlockTable]:
        """Get block table for a request."""
        with self._lock:
            return self.request_tables.get(request_id)

    def get_or_create_block_table(self, request_id: str) -> BlockTable:
        """Get or create block table for a request."""
        with self._lock:
            if request_id not in self.request_tables:
                self.request_tables[request_id] = BlockTable(request_id=request_id)
            return self.request_tables[request_id]

    def detach_block_table(self, request_id: str) -> Optional[BlockTable]:
        """Remove a request's block table without freeing its blocks."""
        with self._lock:
            return self.request_tables.pop(request_id, None)

    def delete_block_table(self, request_id: str) -> None:
        """Delete block table and free associated blocks."""
        with self._lock:
            table = self.request_tables.pop(request_id, None)
            if table:
                for block_id in table.block_ids:
                    self.free_block(block_id)

    def add_block_to_table(
        self,
        table: BlockTable,
        block: CacheBlock,
        tokens_in_block: int,
    ) -> None:
        """Add a block to a block table."""
        with self._lock:
            table.block_ids.append(block.block_id)
            if block.block_hash is not None:
                table.block_hashes.append(block.block_hash)
            block.token_count = tokens_in_block
            table.num_tokens += tokens_in_block
            self.stats.total_tokens_cached += tokens_in_block

    # =========================================================================
    # Prefix Sharing & COW
    # =========================================================================

    def find_shared_prefix(
        self,
        tokens: List[int],
        extra_keys: Optional[Tuple[Any, ...]] = None,
        extra_key_token_start: Optional[int] = None,
        extra_key_ranges: Optional[List[Tuple[int, Tuple[Any, ...]]]] = None,
    ) -> Tuple[List[int], List[Optional[BlockHash]], List[int]]:
        """
        Find shared prefix blocks for a token sequence.

        Uses get_computed_blocks for consistent chain-hash lookup. Returns
        each block's hash as observed at lookup time alongside its id, so
        the caller can acquire it with acquire_cached_block(id, hash)
        instead of a membership-only increment_ref -- closing the TOCTOU
        window between this lookup (outside any lock the caller holds) and
        the caller taking a reference, where a concurrent eviction +
        reallocation could otherwise splice a foreign block's content into
        the returned chain (docs/qwen35-hardening-and-optimization.md A2).
        """
        cached_blocks, num_cached_tokens = self.get_computed_blocks(
            tokens,
            extra_keys=extra_keys,
            extra_key_token_start=extra_key_token_start,
            extra_key_ranges=extra_key_ranges,
        )

        shared_block_ids = [b.block_id for b in cached_blocks]
        shared_block_hashes = [b.block_hash for b in cached_blocks]
        remaining_tokens = tokens[num_cached_tokens:]

        return shared_block_ids, shared_block_hashes, remaining_tokens

    def fork_block_table(
        self,
        source_table: BlockTable,
        new_request_id: str,
    ) -> BlockTable:
        """
        Fork a block table for a new request (COW).
        """
        with self._lock:
            new_table = source_table.copy(new_request_id)

            for block_id in new_table.block_ids:
                self.increment_ref(block_id)

            self.request_tables[new_request_id] = new_table

            logger.debug(
                f"Forked block table: {source_table.request_id} -> {new_request_id}, "
                f"blocks={len(new_table.block_ids)}"
            )

            return new_table

    def get_blocks_for_generation(
        self,
        table: BlockTable,
    ) -> Tuple[List[CacheBlock], bool]:
        """
        Get blocks for generation, applying COW if needed.
        """
        with self._lock:
            blocks = []
            was_copied = False

            for i, block_id in enumerate(table.block_ids):
                block = self.allocated_blocks.get(block_id)
                if not block:
                    continue

                if block.is_shared():
                    new_block = self._cow_copy_block(block)
                    if new_block:
                        table.block_ids[i] = new_block.block_id
                        blocks.append(new_block)
                        was_copied = True
                        self.stats.cow_copies += 1
                    else:
                        blocks.append(block)
                else:
                    blocks.append(block)

                block.touch()

            return blocks, was_copied

    def _cow_copy_block(self, source_block: CacheBlock) -> Optional[CacheBlock]:
        """
        Create a copy of a block for COW.

        In paged SSD-only mode, we don't copy data - we just allocate a new block
        with the same metadata. The actual KV data will be loaded from paged SSD
        when needed.
        """
        new_block = self.allocate_block()
        if not new_block:
            return None

        new_block.token_count = source_block.token_count
        new_block.block_hash = source_block.block_hash

        source_block.ref_count -= 1
        if source_block.block_hash is not None:
            self.cached_block_hash_to_block.set_ref_count(
                source_block.block_hash, max(0, source_block.ref_count)
            )
            self.cached_block_hash_to_block.set_pinned(
                source_block.block_hash, source_block.ref_count > 0
            )
        if source_block.ref_count == 1:
            self.stats.shared_blocks -= 1

        logger.debug(
            f"COW copy: block {source_block.block_id} -> {new_block.block_id}"
        )

        return new_block

    # =========================================================================
    # Legacy allocation methods (for backwards compatibility)
    # =========================================================================

    def allocate_blocks_for_tokens(self, num_tokens: int) -> List[CacheBlock]:
        """Allocate enough blocks to hold num_tokens."""
        num_blocks_needed = (num_tokens + self.block_size - 1) // self.block_size
        return self.get_new_blocks(num_blocks_needed)

    # =========================================================================
    # Eviction
    # =========================================================================

    # =========================================================================
    # Statistics and Properties
    # =========================================================================

    @property
    def free_blocks(self) -> int:
        """Number of free blocks available."""
        return self.free_block_queue.num_free_blocks

    @property
    def usage(self) -> float:
        """Cache usage ratio (0.0 to 1.0)."""
        total = self.max_blocks - 1  # Exclude null block
        if total == 0:
            return 0.0
        return 1.0 - (self.free_blocks / total)

    def get_stats(self) -> PagedCacheStats:
        """Get current cache statistics."""
        with self._lock:
            self.stats.shared_blocks = sum(
                1 for b in self.allocated_blocks.values() if b.ref_count > 1
            )
            self.stats.free_blocks = self.free_block_queue.num_free_blocks
            return self.stats

    def get_memory_usage(self) -> Dict[str, Any]:
        """Get memory usage information."""
        with self._lock:
            stats = self.get_stats()
            return {
                "block_size": self.block_size,
                "max_blocks": self.max_blocks,
                "allocated_blocks": stats.allocated_blocks,
                "free_blocks": stats.free_blocks,
                "shared_blocks": stats.shared_blocks,
                "total_tokens_cached": stats.total_tokens_cached,
                "utilization": stats.allocated_blocks / self.max_blocks,
                "cache_hit_rate": (
                    stats.hits / (stats.hits + stats.misses)
                    if (stats.hits + stats.misses) > 0 else 0
                ),
            }

    def reset_stats(self) -> None:
        """Reset statistics counters."""
        with self._lock:
            self.stats.hits = 0
            self.stats.misses = 0
            self.stats.cow_copies = 0
            self.stats.evictions = 0

    def clear(self) -> int:
        """
        Clear all cached data and reset to initial block count.

        Returns:
            Number of entries cleared.
        """
        with self._lock:
            # Count entries before clearing
            cleared_count = len(self.allocated_blocks) - 1  # Exclude null block

            # Reset to initial blocks (memory optimization)
            initial_count = min(self.initial_blocks, self.max_blocks)
            self._current_allocated_count = initial_count

            # Recreate blocks and queue with only initial blocks
            self.blocks = [
                CacheBlock(block_id=i) for i in range(initial_count)
            ]
            self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

            self.cached_block_hash_to_block.clear()
            self._tail_index.clear()
            self._shared_tails.clear()
            if self.on_hash_map_cleared is not None:
                self.on_hash_map_cleared()
            self.request_tables.clear()
            self.allocated_blocks.clear()

            # Reserve null block
            self.null_block = self.free_block_queue.popleft()
            self.null_block.is_null = True
            self.null_block.ref_count = 1
            self.allocated_blocks[self.null_block.block_id] = self.null_block

            self.stats = PagedCacheStats(
                total_blocks=initial_count,
                allocated_blocks=1,
                free_blocks=initial_count - 1,
            )

            logger.info(
                f"PagedCacheManager cleared (reset to {initial_count} initial blocks)"
            )

            return max(0, cleared_count)

    # =========================================================================
    # SSD Cache Support
    # =========================================================================

    def get_evictable_blocks(self, count: int) -> List[CacheBlock]:
        """
        Get LRU blocks that can be evicted (metadata cleared).

        In paged SSD-only mode, blocks don't store data in GPU memory,
        so this returns blocks that can be freed from the metadata index.

        Args:
            count: Maximum number of blocks to return.

        Returns:
            List of evictable blocks in LRU order.
        """
        with self._lock:
            candidates = []

            # Iterate through free queue (LRU order)
            current = self.free_block_queue.fake_head.next_free_block
            while (
                current is not None
                and current != self.free_block_queue.fake_tail
                and len(candidates) < count
            ):
                # Block must not be null and have ref_count == 0
                if not current.is_null and current.ref_count == 0:
                    candidates.append(current)
                current = current.next_free_block

            # Also check allocated blocks with ref_count == 0 (not in free queue yet)
            if len(candidates) < count:
                # Sort by last_access (LRU)
                remaining = []
                for block in self.allocated_blocks.values():
                    if (
                        not block.is_null
                        and block.ref_count == 0
                        and block not in candidates
                    ):
                        remaining.append(block)

                remaining.sort(key=lambda b: b.last_access)
                candidates.extend(remaining[: count - len(candidates)])

            return candidates[:count]

    def mark_block_cold(self, block_id: int) -> bool:
        """
        Mark a block as evicted (metadata preserved).

        In paged SSD-only mode, this is a no-op since block data is always on paged SSD.
        Kept for API compatibility.

        Args:
            block_id: Block ID to mark.

        Returns:
            True if successful, False if block not found or has data users.
        """
        with self._lock:
            block = self.blocks[block_id] if block_id < len(self.blocks) else None
            if block is None:
                logger.warning(f"Block {block_id} not found")
                return False

            if block.ref_count > 0:
                logger.warning(
                    f"Cannot mark block {block_id}: ref_count={block.ref_count}"
                )
                return False

            if block.is_null:
                logger.warning("Cannot mark null block")
                return False

            # In paged SSD-only mode, data is already on paged SSD
            self.stats.evictions += 1

            logger.debug(
                f"Marked block {block_id} "
                f"(hash={block.block_hash.hex()[:16] if block.block_hash else 'None'}...)"
            )
            return True

    def evict_block_permanently(self, block_id: int) -> bool:
        """
        Evict a block permanently (removes from metadata index).

        This method:
        - Removes from hash cache (block won't be found in cache lookups)
        - Returns block to free queue (can be reallocated)
        - Removes from allocated_blocks

        Note: In paged SSD-only mode, the data remains on paged SSD and may be deleted
        by PagedSSDCacheManager's LRU eviction if needed.

        Args:
            block_id: Block ID to evict.

        Returns:
            True if successful, False if block not found or in use.
        """
        with self._lock:
            block = self.blocks[block_id] if block_id < len(self.blocks) else None
            if block is None:
                logger.warning(f"Block {block_id} not found for permanent eviction")
                return False

            if block.ref_count > 0:
                logger.warning(
                    f"Cannot permanently evict block {block_id}: ref_count={block.ref_count}"
                )
                return False

            if block.is_null:
                logger.warning("Cannot evict null block")
                return False

            # Remove from hash cache
            if block.block_hash is not None:
                self.cached_block_hash_to_block.pop(block.block_hash, block.block_id)
                self._notify_hash_dropped(block.block_hash)

            # Clear metadata
            block.reset_hash()
            block.token_count = 0

            # Remove from allocated_blocks and add to free queue
            if block_id in self.allocated_blocks:
                del self.allocated_blocks[block_id]
                self.stats.allocated_blocks -= 1

            # Only return the block to the free queue if it is not already
            # in it: get_evictable_blocks() walks the free queue itself, so
            # most evictees are already linked. Re-appending would corrupt
            # the chain (num_free_blocks over-counted, two popleft()s can
            # return the same block, and the relink orphans the middle of
            # the list). Membership test: append/popleft/remove keep
            # next_free_block non-None iff linked.
            if block.next_free_block is None:
                self.free_block_queue.append(block)
                self.stats.free_blocks += 1
            self.stats.evictions += 1

            logger.debug(f"Permanently evicted block {block_id}")
            return True

    def restore_block(
        self,
        block_id: int,
        cache_data: List[Tuple[Any, Any]],
    ) -> bool:
        """
        Restore block data from cold storage.

        In paged SSD-only mode, this is a no-op since data is always loaded
        directly from paged SSD when needed. Kept for API compatibility.

        Args:
            block_id: Block ID to restore.
            cache_data: KV cache data (unused in paged SSD-only mode).

        Returns:
            True if successful, False if block not found.
        """
        with self._lock:
            block = self.blocks[block_id] if block_id < len(self.blocks) else None
            if block is None:
                logger.warning(f"Block {block_id} not found for restoration")
                return False

            block.touch()

            logger.debug(
                f"Block {block_id} touched "
                f"(hash={block.block_hash.hex()[:16] if block.block_hash else 'None'}...)"
            )
            return True

    def get_cold_blocks(self) -> List[CacheBlock]:
        """
        Get all blocks that have data on paged SSD.

        In paged SSD-only mode, returns all blocks with block_hash set
        (i.e., blocks that have data stored on paged SSD).

        Returns:
            List of blocks with paged SSD data.
        """
        with self._lock:
            return [b for b in self.blocks if b.block_hash is not None and not b.is_null]

    @property
    def cold_block_count(self) -> int:
        """Number of blocks with data on paged SSD."""
        with self._lock:
            return sum(1 for b in self.blocks if b.block_hash is not None and not b.is_null)

    def get_ref_count_distribution(self) -> Dict[int, int]:
        """
        Get distribution of blocks by ref_count.

        Returns:
            Dict mapping ref_count -> number of blocks with that count.
            Only includes ref_counts that have at least one block.
        """
        with self._lock:
            distribution: Dict[int, int] = {}
            for block in self.allocated_blocks.values():
                rc = block.ref_count
                distribution[rc] = distribution.get(rc, 0) + 1
            return distribution

    def get_ref_count_summary(self) -> str:
        """
        Get a compact string summary of ref_count distribution.

        Returns:
            String like "rc0=5(ssd=3),rc1=100" showing counts per ref_count.
            In paged SSD-only mode, all blocks have data on paged SSD.
        """
        dist = self.get_ref_count_distribution()
        if not dist:
            return "rc=none"

        # Count blocks with paged SSD data (blocks with block_hash)
        ssd_count = 0
        with self._lock:
            for block in self.allocated_blocks.values():
                if block.ref_count == 0 and block.block_hash is not None:
                    ssd_count += 1

        parts = []
        for k, v in sorted(dist.items()):
            if k == 0:
                # Show paged SSD count for rc0
                parts.append(f"rc0={v}(ssd={ssd_count})")
            else:
                parts.append(f"rc{k}={v}")
        return ",".join(parts)

    # =========================================================================
    # CacheManager ABC Interface Implementation
    # =========================================================================

    def fetch(self, key: Any) -> Tuple[Optional[Any], bool]:
        """
        Fetch a cached block by its hash.

        Args:
            key: BlockHash (bytes) to look up.

        Returns:
            Tuple of (CacheBlock, True) if found, (None, False) otherwise.
        """
        if not isinstance(key, bytes):
            return None, False

        block = self.get_cached_block(BlockHash(key))
        if block is not None:
            return block, True
        return None, False

    def store(self, key: Any, value: Any) -> bool:
        """
        Store a block in the cache.

        For PagedCacheManager, use allocate_block() and register_block_hash()
        for the full workflow. This method provides a simplified interface.

        Args:
            key: BlockHash (bytes) for the block.
            value: CacheBlock to store.

        Returns:
            True if stored successfully.
        """
        if not isinstance(key, bytes) or not isinstance(value, CacheBlock):
            return False

        with self._lock:
            block_hash = BlockHash(key)
            value.block_hash = block_hash
            self.cached_block_hash_to_block.insert(block_hash, value)
            return True

    def evict(self, key: Any) -> bool:
        """
        Evict a specific block from the cache.

        Args:
            key: BlockHash (bytes) or block_id (int) to evict.

        Returns:
            True if evicted, False if not found.
        """
        if isinstance(key, bytes):
            # Evict by block hash
            block = self.cached_block_hash_to_block.get_block(BlockHash(key))
            if block is not None:
                return self.evict_block_permanently(block.block_id)
            return False
        elif isinstance(key, int):
            # Evict by block ID
            return self.evict_block_permanently(key)
        return False

    @property
    def size(self) -> int:
        """
        Get the current number of allocated blocks.

        Returns:
            Number of allocated blocks (excluding null block).
        """
        return max(0, len(self.allocated_blocks) - 1)  # Exclude null block

    @property
    def max_size(self) -> int:
        """
        Get the maximum number of blocks.

        Returns:
            Maximum number of blocks.
        """
        return self.max_blocks
