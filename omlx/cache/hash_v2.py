# SPDX-License-Identifier: Apache-2.0
"""Campaign UP-7 Pillar UP7-P6 (v3 Binding): Shared HashVersion=2 TLV,
TokenSlab, SessionHashCursor, SeqLock/HP PrefixRadixIndex, 33,432 B N->N-1
Undo Sidecar, Unified Hierarchical Pin Accountant, DLPM-PEEK Key & Vectorized
Prefix Comparison.

Uses the native C++20/nanobind 3.1.0 module ``_omlx_prefix_index`` when built
(ARMv8 CC_SHA256, hardware CRC32CX, 128 B-aligned 64-shard atomic SeqLock +
noexcept Hazard Pointers, zero std::shared_mutex). Provides a byte-exact
pure-Python mirror so cross-platform CPU CI produces identical digests and
wire headers without requiring macOS native binaries.
"""

from __future__ import annotations

import hashlib
import json
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    np = None
    _HAS_NUMPY = False

from ..native.prefix_index import load_native_prefix_index

_NATIVE = load_native_prefix_index()
NATIVE_PREFIX_INDEX_AVAILABLE: bool = _NATIVE is not None

HASH_VERSION_V2 = 2
HASH_VERSION_V2_STR = "2"
HASH_V2_FIELD_COUNT = 17
SHA256_BYTES = 32
PREFIX_SHARDS = 64

DOMAIN_BLK_V2 = "omlx-v41-blk-v2"
DOMAIN_MTP_V2 = "omlx-v41-mtp-v2"
DOMAIN_EXACT_TERM_V2 = "omlx-v41-exact-term-v2"
DOMAIN_EXACT_SPLIT_V2 = "omlx-v41-exact-split-v2"

HASH_FLAG_EXACT_TERMINAL = 1 << 0
HASH_FLAG_EXACT_SPLIT = 1 << 1
HASH_FLAG_HAS_IMAGE_MASK = 1 << 2
HASH_FLAG_HAS_PARENT = 1 << 3
HASH_FLAG_MTP_DOMAIN = 1 << 4
HASH_FLAG_COMMITTED_ONLY = 1 << 5
HASH_FLAG_TAIL_TERMINAL = 1 << 6

V41_WIN_RING_SNAP_MAGIC = 0x52573456  # "V4WR"
V41_EXACT_UNDO_MAGIC = 0x554E3456  # "V4NU"
V41_SWA_SCHEMA_VER = 1

V41_NUM_LAYERS = 40
V41_WIN_SIZE = 128
V41_WIN_ROW_BYTES = 528
V41_EVICTED_ROW_BYTES = V41_NUM_LAYERS * V41_WIN_ROW_BYTES  # 21,120 B
V41_ODD_PARTIAL_BYTES = 12288  # 2 * (3 * 1 * 512 * 4)
V41_ENGRAM_HIST_BYTES = 24  # int64[3]
V41_MAX_UNDO_PAYLOAD_BYTES = V41_EVICTED_ROW_BYTES + V41_ODD_PARTIAL_BYTES  # 33,408 B
V41_MAX_LOGICAL_UNDO_BYTES = V41_MAX_UNDO_PAYLOAD_BYTES + V41_ENGRAM_HIST_BYTES  # 33,432 B
V41_FULL_WIN_RING_BYTES = V41_NUM_LAYERS * V41_WIN_SIZE * V41_WIN_ROW_BYTES  # 2,703,360 B
V41_FULL_ODD_TIP_BYTES = V41_FULL_WIN_RING_BYTES + V41_ODD_PARTIAL_BYTES + V41_ENGRAM_HIST_BYTES

UNDO_FLAG_HAS_EVICTED_ROW = 1 << 0
UNDO_FLAG_HAS_ODD_PARTIALS = 1 << 1

PAGES_PER_SLAB = 131072
ONE_MILLION_PAIRED_PAGES = 20480
DECODE_LEASE_2048_PAGES = 40
FROZEN_COMMITTING_PAGES = 65536
UNIFIED_PIN_WATERMARK_PCT = 85
PAIRED_PAGE_BYTES = 45568

_ZERO_DIGEST32 = b"\x00" * SHA256_BYTES
_PACK_U16 = struct.Struct("<H")
_PACK_U32 = struct.Struct("<I")
_PACK_TLV = struct.Struct("<HI")
_PACK_HDR = struct.Struct("<HHH")
_PACK_ROPE = struct.Struct("<ddIdddI")
_PACK_UNDO_HDR = struct.Struct("<IHHIIIIqqqIIII")
_PACK_BND_HDR = struct.Struct("<IHHIIHqqqQQII")


def _make_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ 0x82F63B78) if (c & 1) else (c >> 1)
        table.append(c)
    return tuple(table)


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes, seed: int = 0) -> int:
    """Compute IEEE/iSCSI CRC32C (Castagnoli) matching ARMv8 CRC32CX."""
    if _NATIVE is not None:
        return int(_NATIVE.crc32c(data, seed & 0xFFFFFFFF))
    if not data:
        return seed & 0xFFFFFFFF
    crc = (~seed) & 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def sha256_digest(data: bytes) -> bytes:
    """Compute SHA-256 using ARMv8 CC_SHA256 when native extension is loaded."""
    if _NATIVE is not None:
        return bytes(_NATIVE.sha256_bytes(data))
    return hashlib.sha256(data).digest()


def _normalize_digest32(value: bytes | None, name: str) -> bytes:
    if not value:
        return _ZERO_DIGEST32
    if len(value) != SHA256_BYTES:
        raise ValueError(f"{name} must be 0 or {SHA256_BYTES} bytes, got {len(value)}")
    return bytes(value)


def canonicalize_extra_keys(extra_keys: tuple[Any, ...] | None) -> bytes:
    """Encode extra_keys tuple deterministically without Python repr ambiguity."""
    if not extra_keys:
        return b""
    return json.dumps(extra_keys, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


@dataclass(frozen=True)
class HashV2Context:
    """All metadata fields committed into canonical ascending-tag TLV HashVersion=2."""

    domain_sep: str = DOMAIN_BLK_V2
    flags: int = HASH_FLAG_COMMITTED_ONLY
    tenant_id: str = ""
    model_name: str = ""
    model_revision: str = ""
    weight_fingerprint: bytes = _ZERO_DIGEST32
    tokenizer_sha256: bytes = _ZERO_DIGEST32
    kv_quant_format: str = ""
    numerics: str = ""
    lora_sig: str = ""
    cache_layout_id: str = ""
    rope_theta: float = 10000.0
    compress_rope_theta: float = 10000.0
    original_seq_len: int = 0
    rope_factor: float = 1.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    max_seq_len: int = 0
    swa_window_size: int = V41_WIN_SIZE
    block_size: int = 8192
    has_image_mask: bool = False
    vision_feature_hash: bytes = _ZERO_DIGEST32
    image_mask_digest: bytes = _ZERO_DIGEST32
    quant_mode: str = ""

    def with_overrides(self, **kwargs: Any) -> HashV2Context:
        data: dict[str, Any] = {
            "domain_sep": self.domain_sep,
            "flags": self.flags,
            "tenant_id": self.tenant_id,
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "weight_fingerprint": self.weight_fingerprint,
            "tokenizer_sha256": self.tokenizer_sha256,
            "kv_quant_format": self.kv_quant_format,
            "numerics": self.numerics,
            "lora_sig": self.lora_sig,
            "cache_layout_id": self.cache_layout_id,
            "rope_theta": self.rope_theta,
            "compress_rope_theta": self.compress_rope_theta,
            "original_seq_len": self.original_seq_len,
            "rope_factor": self.rope_factor,
            "beta_fast": self.beta_fast,
            "beta_slow": self.beta_slow,
            "max_seq_len": self.max_seq_len,
            "swa_window_size": self.swa_window_size,
            "block_size": self.block_size,
            "has_image_mask": self.has_image_mask,
            "vision_feature_hash": self.vision_feature_hash,
            "image_mask_digest": self.image_mask_digest,
            "quant_mode": self.quant_mode,
        }
        data.update(kwargs)
        return HashV2Context(**data)

    def to_native_dict(self) -> dict[str, Any]:
        return {
            "domain_sep": self.domain_sep,
            "flags": int(self.flags),
            "tenant_id": self.tenant_id,
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "weight_fingerprint": _normalize_digest32(self.weight_fingerprint, "weight_fingerprint"),
            "tokenizer_sha256": _normalize_digest32(self.tokenizer_sha256, "tokenizer_sha256"),
            "kv_quant_format": self.kv_quant_format,
            "numerics": self.numerics,
            "lora_sig": self.lora_sig,
            "cache_layout_id": self.cache_layout_id,
            "rope_theta": float(self.rope_theta),
            "compress_rope_theta": float(self.compress_rope_theta),
            "original_seq_len": int(self.original_seq_len),
            "rope_factor": float(self.rope_factor),
            "beta_fast": float(self.beta_fast),
            "beta_slow": float(self.beta_slow),
            "max_seq_len": int(self.max_seq_len),
            "swa_window_size": int(self.swa_window_size),
            "block_size": int(self.block_size),
            "has_image_mask": bool(self.has_image_mask),
            "vision_feature_hash": _normalize_digest32(self.vision_feature_hash, "vision_feature_hash"),
            "image_mask_digest": _normalize_digest32(self.image_mask_digest, "image_mask_digest"),
            "quant_mode": self.quant_mode,
        }


def _encode_tlv_field(out: bytearray, tag: int, payload: bytes) -> None:
    out.extend(_PACK_TLV.pack(tag, len(payload)))
    if payload:
        out.extend(payload)


def _encode_common_ctx_py(out: bytearray, ctx: HashV2Context) -> None:
    _encode_tlv_field(out, 0x01, ctx.tenant_id.encode("utf-8"))
    _encode_tlv_field(out, 0x02, ctx.model_name.encode("utf-8"))
    _encode_tlv_field(out, 0x03, ctx.model_revision.encode("utf-8"))
    _encode_tlv_field(out, 0x04, _normalize_digest32(ctx.weight_fingerprint, "weight_fingerprint"))
    _encode_tlv_field(out, 0x05, _normalize_digest32(ctx.tokenizer_sha256, "tokenizer_sha256"))
    _encode_tlv_field(out, 0x06, ctx.kv_quant_format.encode("utf-8"))
    _encode_tlv_field(out, 0x07, ctx.numerics.encode("utf-8"))
    _encode_tlv_field(out, 0x08, ctx.lora_sig.encode("utf-8"))
    _encode_tlv_field(out, 0x09, ctx.cache_layout_id.encode("utf-8"))
    rope_bytes = _PACK_ROPE.pack(
        float(ctx.rope_theta),
        float(ctx.compress_rope_theta),
        int(ctx.original_seq_len),
        float(ctx.rope_factor),
        float(ctx.beta_fast),
        float(ctx.beta_slow),
        int(ctx.max_seq_len),
    )
    _encode_tlv_field(out, 0x0A, rope_bytes)
    _encode_tlv_field(out, 0x0B, _PACK_U32.pack(int(ctx.swa_window_size)))
    _encode_tlv_field(out, 0x0C, _PACK_U32.pack(int(ctx.block_size)))
    vlm_bytes = (
        (b"\x01" if ctx.has_image_mask else b"\x00")
        + _normalize_digest32(ctx.vision_feature_hash, "vision_feature_hash")
        + _normalize_digest32(ctx.image_mask_digest, "image_mask_digest")
    )
    _encode_tlv_field(out, 0x0D, vlm_bytes)


def _normalize_ranges(
    extra_keys: tuple[Any, ...] | None = None,
    extra_key_ranges: Sequence[tuple[int, bytes | tuple[Any, ...]]] | None = None,
) -> list[tuple[int, bytes]]:
    if extra_key_ranges is not None:
        normalized: list[tuple[int, bytes]] = []
        prev_start = -1
        for start, raw_keys in extra_key_ranges:
            st = int(start)
            if st < prev_start:
                raise ValueError("extra_key_ranges must be sorted ascending by start position")
            prev_start = st
            kb = raw_keys if isinstance(raw_keys, (bytes, bytearray)) else canonicalize_extra_keys(raw_keys)
            normalized.append((st, bytes(kb)))
        return normalized
    if extra_keys:
        return [(0, canonicalize_extra_keys(extra_keys))]
    return []


def encode_hash_v2_tlv(
    ctx: HashV2Context,
    parent_hash: bytes | None,
    token_ids: Sequence[int],
    *,
    extra_keys: tuple[Any, ...] | None = None,
    extra_key_ranges: Sequence[tuple[int, bytes | tuple[Any, ...]]] | None = None,
) -> bytes:
    """Encode canonical ascending-tag u32-length-prefixed TLV frame for HashVersion=2."""
    parent_bytes = bytes(parent_hash) if parent_hash else b""
    tok_list = [int(t) & 0xFFFFFFFF for t in token_ids]
    ranges = _normalize_ranges(extra_keys=extra_keys, extra_key_ranges=extra_key_ranges)

    if _NATIVE is not None:
        return bytes(_NATIVE.encode_hash_v2_tlv(ctx.to_native_dict(), parent_bytes, tok_list, ranges))

    effective_flags = int(ctx.flags)
    if parent_bytes:
        effective_flags |= HASH_FLAG_HAS_PARENT
    else:
        effective_flags &= ~HASH_FLAG_HAS_PARENT
    if ctx.has_image_mask:
        effective_flags |= HASH_FLAG_HAS_IMAGE_MASK

    dom = ctx.domain_sep.encode("utf-8")
    out = bytearray()
    out.extend(_PACK_U32.pack(len(dom)))
    out.extend(dom)
    out.extend(_PACK_HDR.pack(HASH_VERSION_V2, effective_flags, HASH_V2_FIELD_COUNT))
    _encode_common_ctx_py(out, ctx)

    ek = bytearray()
    ek.extend(_PACK_U32.pack(len(ranges)))
    for start, kb in ranges:
        ek.extend(_PACK_U32.pack(start))
        ek.extend(_PACK_U32.pack(len(kb)))
        ek.extend(kb)
    _encode_tlv_field(out, 0x0E, bytes(ek))
    _encode_tlv_field(out, 0x0F, parent_bytes)

    tok_buf = bytearray(_PACK_U32.pack(len(tok_list)))
    if tok_list:
        tok_buf.extend(struct.pack(f"<{len(tok_list)}I", *tok_list))
    _encode_tlv_field(out, 0x10, bytes(tok_buf))
    _encode_tlv_field(out, 0x11, ctx.quant_mode.encode("utf-8"))
    return bytes(out)


def compute_hash_v2(
    ctx: HashV2Context,
    parent_hash: bytes | None,
    token_ids: Sequence[int],
    *,
    extra_keys: tuple[Any, ...] | None = None,
    extra_key_ranges: Sequence[tuple[int, bytes | tuple[Any, ...]]] | None = None,
) -> bytes:
    """Compute SHA-256 digest over canonical ascending-tag TLV HashVersion=2 frame."""
    parent_bytes = bytes(parent_hash) if parent_hash else b""
    tok_list = [int(t) & 0xFFFFFFFF for t in token_ids]
    ranges = _normalize_ranges(extra_keys=extra_keys, extra_key_ranges=extra_key_ranges)
    if _NATIVE is not None:
        return bytes(_NATIVE.compute_hash_v2(ctx.to_native_dict(), parent_bytes, tok_list, ranges))
    tlv = encode_hash_v2_tlv(
        ctx,
        parent_bytes,
        tok_list,
        extra_key_ranges=ranges,
    )
    return hashlib.sha256(tlv).digest()


def _context_digest_py(ctx: HashV2Context) -> bytes:
    dom = ctx.domain_sep.encode("utf-8")
    out = bytearray()
    out.extend(_PACK_U32.pack(len(dom)))
    out.extend(dom)
    out.extend(_PACK_U16.pack(HASH_VERSION_V2))
    out.extend(_PACK_U16.pack(int(ctx.flags)))
    _encode_common_ctx_py(out, ctx)
    _encode_tlv_field(out, 0x11, ctx.quant_mode.encode("utf-8"))
    return hashlib.sha256(bytes(out)).digest()


def common_prefix_len_fast(a: Sequence[int], b: Sequence[int]) -> int:
    """Vectorized NumPy common prefix length with safe Python fallback."""
    n = min(len(a), len(b))
    if n <= 0:
        return 0
    if _HAS_NUMPY and n >= 32:
        arr_a = np.asarray(a[:n], dtype=np.int64)
        arr_b = np.asarray(b[:n], dtype=np.int64)
        diff = np.nonzero(arr_a != arr_b)[0]
        return int(diff[0]) if diff.size else n
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


# ============================================================================
# Immutable TokenSlab & Bounded LRU/TTL/RAM SessionHashCursorStore
# ============================================================================

class TokenSlabHandle:
    """Immutable append-only refcounted token slab handle shared with UP7-P1."""

    _next_id = 1
    _id_lock = threading.Lock()

    def __init__(
        self,
        capacity_tokens: int,
        *,
        slab_id: int | None = None,
        slab_gen: int = 1,
    ) -> None:
        if slab_id is None:
            with TokenSlabHandle._id_lock:
                slab_id = TokenSlabHandle._next_id
                TokenSlabHandle._next_id += 1
        self.slab_id = int(slab_id)
        self.slab_gen = int(slab_gen)
        self.capacity = max(1, int(capacity_tokens))
        self._native = (
            _NATIVE.TokenSlab(self.slab_id, self.slab_gen, self.capacity)
            if _NATIVE is not None
            else None
        )
        self._lock = threading.Lock()
        self._tokens: list[int] = []

    @property
    def sealed_len(self) -> int:
        if self._native is not None:
            return int(self._native.sealed_len)
        with self._lock:
            return len(self._tokens)

    def append_tokens(self, tokens: Sequence[int]) -> bool:
        tok_list = [int(t) & 0xFFFFFFFF for t in tokens]
        if self._native is not None:
            return bool(self._native.append_tokens(tok_list))
        with self._lock:
            if len(self._tokens) + len(tok_list) > self.capacity:
                return False
            self._tokens.extend(tok_list)
            return True

    def copy_range(self, offset: int, count: int) -> list[int]:
        if self._native is not None:
            return list(self._native.copy_range(int(offset), int(count)))
        with self._lock:
            end = int(offset) + int(count)
            if offset < 0 or end > len(self._tokens):
                raise IndexError("TokenSlabHandle range out of sealed bounds")
            return self._tokens[int(offset) : end]

    def equals_prefix(self, other: Sequence[int]) -> bool:
        tok_list = [int(t) & 0xFFFFFFFF for t in other]
        if self._native is not None:
            return bool(self._native.equals_prefix(tok_list))
        with self._lock:
            n = len(tok_list)
            if n > len(self._tokens):
                return False
            return common_prefix_len_fast(self._tokens[:n], tok_list) == n


@dataclass
class _PyCursorEntry:
    session_id: str
    slab: TokenSlabHandle
    slab_id: int
    slab_gen: int
    ctx_digest: bytes
    block_size: int
    hashed_len: int
    committed_slot_pos: int
    block_hashes: list[bytes]
    last_access_ns: int
    approx_bytes: int


class SessionHashCursorStore:
    """Bounded LRU/TTL/RAM session cursor cache with slab-lineage fast path."""

    def __init__(
        self,
        *,
        max_ram_bytes: int = 1024 * 1024 * 1024,
        max_entries: int = 1024,
        ttl_s: float = 300.0,
    ) -> None:
        self.max_ram_bytes = max(0, int(max_ram_bytes))
        self.max_entries = max(1, int(max_entries))
        self.ttl_ns = max(0, int(ttl_s * 1_000_000_000))
        self._native = (
            _NATIVE.SessionHashCursorCache(self.max_ram_bytes, self.max_entries, self.ttl_ns)
            if _NATIVE is not None
            else None
        )
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _PyCursorEntry] = OrderedDict()
        self._bytes_used = 0
        self._stats = {
            "slab_lineage_hits": 0,
            "memcmp_reuse_hits": 0,
            "cold_misses": 0,
            "evictions": 0,
            "truncations": 0,
        }

    def advance_from_slab(
        self,
        session_id: str,
        slab: TokenSlabHandle,
        ctx: HashV2Context,
        token_count: int,
        *,
        extra_key_ranges: Sequence[tuple[int, bytes | tuple[Any, ...]]] | None = None,
        now_ns: int | None = None,
    ) -> dict[str, Any]:
        ts = time.monotonic_ns() if now_ns is None else int(now_ns)
        ranges = _normalize_ranges(extra_key_ranges=extra_key_ranges)
        if self._native is not None and slab._native is not None:
            return dict(
                self._native.advance_from_slab(
                    session_id,
                    slab._native,
                    ctx.to_native_dict(),
                    int(token_count),
                    ranges,
                    ts,
                )
            )
        return self._advance_py(session_id, slab, ctx, int(token_count), ranges, ts)

    def advance_from_tokens(
        self,
        session_id: str,
        tokens: Sequence[int],
        ctx: HashV2Context,
        *,
        extra_key_ranges: Sequence[tuple[int, bytes | tuple[Any, ...]]] | None = None,
        now_ns: int | None = None,
    ) -> dict[str, Any]:
        ts = time.monotonic_ns() if now_ns is None else int(now_ns)
        tok_list = [int(t) & 0xFFFFFFFF for t in tokens]
        ranges = _normalize_ranges(extra_key_ranges=extra_key_ranges)
        if self._native is not None:
            return dict(
                self._native.advance_from_tokens(
                    session_id,
                    tok_list,
                    ctx.to_native_dict(),
                    ranges,
                    ts,
                )
            )
        # FIXABLE-06: reuse existing immutable slab and append only delta suffix when possible.
        ctx_digest = _context_digest_py(ctx)
        bs = max(1, int(ctx.block_size))
        reuse_slab: TokenSlabHandle | None = None
        with self._lock:
            existing = self._entries.get(session_id)
            if existing is not None:
                expired = (
                    self.ttl_ns > 0
                    and ts > existing.last_access_ns
                    and (ts - existing.last_access_ns) > self.ttl_ns
                )
                if (
                    not expired
                    and existing.ctx_digest == ctx_digest
                    and existing.block_size == bs
                    and not ranges
                ):
                    sealed = existing.slab.sealed_len
                    if (
                        len(tok_list) <= sealed and existing.slab.equals_prefix(tok_list)
                    ) or (
                        sealed < len(tok_list) <= existing.slab.capacity
                        and existing.slab.equals_prefix(tok_list[:sealed])
                        and existing.slab.append_tokens(tok_list[sealed:])
                    ):
                        reuse_slab = existing.slab
        if reuse_slab is not None:
            return self._advance_py(session_id, reuse_slab, ctx, len(tok_list), ranges, ts)

        cap_with_slack = max(8192, len(tok_list) + 8192)
        slab = TokenSlabHandle(cap_with_slack)
        slab.append_tokens(tok_list)
        return self._advance_py(session_id, slab, ctx, len(tok_list), ranges, ts)

    def _advance_py(
        self,
        session_id: str,
        slab: TokenSlabHandle,
        ctx: HashV2Context,
        token_count: int,
        ranges: list[tuple[int, bytes]],
        ts: int,
    ) -> dict[str, Any]:
        effective = min(token_count, slab.sealed_len)
        bs = max(1, int(ctx.block_size))
        n_blocks = effective // bs
        ctx_digest = _context_digest_py(ctx)

        hit_kind = "cold_miss"
        did_memcmp = False
        start_block = 0
        hashes: list[bytes] = []

        with self._lock:
            existing = self._entries.get(session_id)
            if existing is not None:
                expired = self.ttl_ns > 0 and ts > existing.last_access_ns and (ts - existing.last_access_ns) > self.ttl_ns
                if (
                    not expired
                    and existing.ctx_digest == ctx_digest
                    and existing.block_size == bs
                    and not ranges
                ):
                    comparable = min(existing.hashed_len, effective)
                    reusable_blocks = comparable // bs
                    if (
                        existing.slab_id == slab.slab_id
                        and existing.slab_gen == slab.slab_gen
                        and existing.hashed_len <= effective
                    ):
                        hit_kind = "slab_lineage_hit"
                        start_block = reusable_blocks
                        hashes = list(existing.block_hashes[:start_block])
                    elif reusable_blocks > 0:
                        cmp_toks = reusable_blocks * bs
                        did_memcmp = True
                        if existing.slab.equals_prefix(slab.copy_range(0, cmp_toks)):
                            hit_kind = "memcmp_reuse_hit"
                            start_block = reusable_blocks
                            hashes = list(existing.block_hashes[:start_block])

        parent = hashes[-1] if hashes else None
        for b in range(start_block, n_blocks):
            st = b * bs
            en = st + bs
            blk_ranges = [(s, k) for s, k in ranges if en > s]
            h = compute_hash_v2(ctx, parent, slab.copy_range(st, bs), extra_key_ranges=blk_ranges)
            hashes.append(h)
            parent = h

        with self._lock:
            if hit_kind == "slab_lineage_hit":
                self._stats["slab_lineage_hits"] += 1
            elif hit_kind == "memcmp_reuse_hit":
                self._stats["memcmp_reuse_hits"] += 1
            else:
                self._stats["cold_misses"] += 1
            old = self._entries.pop(session_id, None)
            if old is not None:
                self._bytes_used = max(0, self._bytes_used - old.approx_bytes)
            hashed_len = len(hashes) * bs
            approx_bytes = 128 + len(session_id) + len(hashes) * SHA256_BYTES + hashed_len * 4
            committed = old.committed_slot_pos if old is not None else -1
            if committed >= hashed_len:
                committed = hashed_len - 1
            self._entries[session_id] = _PyCursorEntry(
                session_id=session_id,
                slab=slab,
                slab_id=slab.slab_id,
                slab_gen=slab.slab_gen,
                ctx_digest=ctx_digest,
                block_size=bs,
                hashed_len=hashed_len,
                committed_slot_pos=committed,
                block_hashes=list(hashes),
                last_access_ns=ts,
                approx_bytes=approx_bytes,
            )
            self._bytes_used += approx_bytes
            self._evict_locked(ts)

        return {
            "hit_kind": hit_kind,
            "reused_tokens": start_block * bs,
            "hashed_tokens": len(hashes) * bs,
            "did_memcmp": did_memcmp,
            "block_hashes": hashes,
        }

    def _evict_locked(self, now_ns: int) -> None:
        if self.ttl_ns > 0 and now_ns > 0:
            # Scan full LRU window (never rely on brittle early break under non-monotonic now_ns).
            for sid in list(self._entries.keys()):
                ent = self._entries[sid]
                if now_ns > ent.last_access_ns and (now_ns - ent.last_access_ns) > self.ttl_ns:
                    self._entries.pop(sid)
                    self._bytes_used = max(0, self._bytes_used - ent.approx_bytes)
                    self._stats["evictions"] += 1
        while self._entries and (
            len(self._entries) > self.max_entries or self._bytes_used > self.max_ram_bytes
        ):
            _, victim = self._entries.popitem(last=False)
            self._bytes_used = max(0, self._bytes_used - victim.approx_bytes)
            self._stats["evictions"] += 1

    def truncate_to_tokens(self, session_id: str, kept_tokens: int, block_size: int) -> bool:
        """vllm#61160: truncate block_hashes strictly to floor(kept_tokens / block_size)."""
        if self._native is not None:
            return bool(self._native.truncate_to_tokens(session_id, max(0, int(kept_tokens)), int(block_size)))
        with self._lock:
            ent = self._entries.get(session_id)
            if ent is None or block_size <= 0:
                return False
            self._bytes_used = max(0, self._bytes_used - ent.approx_bytes)
            keep_blocks = max(0, int(kept_tokens)) // int(block_size)
            ent.block_hashes = ent.block_hashes[:keep_blocks]
            ent.hashed_len = len(ent.block_hashes) * int(block_size)
            ent.committed_slot_pos = min(ent.committed_slot_pos, max(0, int(kept_tokens)) - 1)
            ent.approx_bytes = 128 + len(session_id) + len(ent.block_hashes) * SHA256_BYTES + ent.hashed_len * 4
            self._bytes_used += ent.approx_bytes
            self._stats["truncations"] += 1
            return True

    def publish_committed(self, session_id: str, committed_slot_pos: int, block_size: int) -> list[bytes]:
        """vllm#53912: expose block hashes strictly up to committed slot_pos."""
        if self._native is not None:
            return [bytes(h) for h in self._native.publish_committed(session_id, int(committed_slot_pos), int(block_size))]
        if block_size <= 0 or committed_slot_pos < 0:
            return []
        with self._lock:
            ent = self._entries.get(session_id)
            if ent is None:
                return []
            if committed_slot_pos > ent.committed_slot_pos:
                ent.committed_slot_pos = int(committed_slot_pos)
            committed_blocks = min(len(ent.block_hashes), (ent.committed_slot_pos + 1) // int(block_size))
            return list(ent.block_hashes[:committed_blocks])

    def evict_expired(self, now_ns: int | None = None) -> int:
        ts = time.monotonic_ns() if now_ns is None else int(now_ns)
        if self._native is not None:
            return int(self._native.evict_expired(ts))
        with self._lock:
            before = len(self._entries)
            self._evict_locked(ts)
            return before - len(self._entries)

    def remove_session(self, session_id: str) -> None:
        if self._native is not None:
            self._native.remove_session(session_id)
            return
        with self._lock:
            ent = self._entries.pop(session_id, None)
            if ent is not None:
                self._bytes_used = max(0, self._bytes_used - ent.approx_bytes)

    def clear(self) -> None:
        if self._native is not None:
            self._native.clear()
            return
        with self._lock:
            self._entries.clear()
            self._bytes_used = 0

    def stats(self) -> dict[str, Any]:
        if self._native is not None:
            return dict(self._native.stats())
        with self._lock:
            return {
                **self._stats,
                "entry_count": len(self._entries),
                "bytes_used": self._bytes_used,
                "max_ram_bytes": self.max_ram_bytes,
                "max_entries": self.max_entries,
                "ttl_ns": self.ttl_ns,
            }


# ============================================================================
# PrefixRadixIndex (Native 128 B-Aligned 64-Shard SeqLock/HP or Pure-Python Mirror)
# ============================================================================

@dataclass
class _PyPrefixNode:
    block_hash: bytes
    handle: int
    parent_handle: int
    block_id: int
    token_count: int
    prefix_len: int
    byte_size: int
    flags: int
    last_access_ns: int
    ref_count: int = 0
    child_count: int = 0
    hit_count: int = 0


class PrefixRadixIndex:
    """Slab-indexed prefix radix index with O(1) leaf-first expected-return eviction."""

    def __init__(self) -> None:
        self._native = _NATIVE.PrefixIndex() if _NATIVE is not None else None
        self._lock = threading.RLock()
        self._next_handle = 1
        self._by_hash: dict[bytes, _PyPrefixNode] = {}
        self._by_handle: dict[int, _PyPrefixNode] = {}
        self._leaves: OrderedDict[bytes, None] = OrderedDict()
        self._lookups = 0
        self._hits = 0
        self._inserts = 0
        self._evictions = 0

    def lookup(self, block_hash: bytes) -> dict[str, Any] | None:
        if self._native is not None:
            res = self._native.lookup(bytes(block_hash))
            return dict(res) if res is not None else None
        with self._lock:
            self._lookups += 1
            node = self._by_hash.get(bytes(block_hash))
            if node is None:
                return None
            node.hit_count += 1
            self._hits += 1
            return {
                "handle": node.handle,
                "parent_handle": node.parent_handle,
                "block_id": node.block_id,
                "token_count": node.token_count,
                "prefix_len": node.prefix_len,
                "ref_count": node.ref_count,
                "child_count": node.child_count,
                "gen": 1,
                "flags": node.flags,
            }

    def insert(
        self,
        block_hash: bytes,
        *,
        parent_handle: int = 0,
        block_id: int = 0,
        token_count: int = 0,
        prefix_len: int = 0,
        byte_size: int = 1,
        flags: int = 1,
        now_ns: int = 0,
    ) -> int:
        bh = bytes(block_hash)
        if self._native is not None:
            return int(
                self._native.insert(
                    bh, int(parent_handle), int(block_id), int(token_count),
                    int(prefix_len), max(1, int(byte_size)), int(flags), int(now_ns)
                )
            )
        with self._lock:
            node = self._by_hash.get(bh)
            if node is not None:
                node.block_id = int(block_id)
                node.token_count = int(token_count)
                node.prefix_len = int(prefix_len)
                node.byte_size = max(1, int(byte_size))
                # FIXABLE-05: preserve pinned bit across metadata updates.
                node.flags = int(flags) | (node.flags & 2)
                if now_ns:
                    node.last_access_ns = int(now_ns)
                return node.handle
            h = self._next_handle
            self._next_handle += 1
            valid_parent = parent_handle if parent_handle in self._by_handle else 0
            node = _PyPrefixNode(
                block_hash=bh,
                handle=h,
                parent_handle=valid_parent,
                block_id=int(block_id),
                token_count=int(token_count),
                prefix_len=int(prefix_len),
                byte_size=max(1, int(byte_size)),
                flags=int(flags),
                last_access_ns=int(now_ns),
            )
            self._by_hash[bh] = node
            self._by_handle[h] = node
            if valid_parent:
                p = self._by_handle[valid_parent]
                p.child_count += 1
                self._leaves.pop(p.block_hash, None)
            self._leaves[bh] = None
            self._inserts += 1
            return h

    def _sync_leaf_locked(self, node: _PyPrefixNode) -> None:
        eligible = node.child_count == 0 and node.ref_count == 0 and (node.flags & 2) == 0
        if eligible:
            self._leaves[node.block_hash] = None
        else:
            self._leaves.pop(node.block_hash, None)

    def set_ref_count(self, block_hash: bytes, ref_count: int) -> bool:
        bh = bytes(block_hash)
        if self._native is not None:
            return bool(self._native.set_ref_count(bh, int(ref_count)))
        with self._lock:
            node = self._by_hash.get(bh)
            if node is None:
                return False
            node.ref_count = int(ref_count)
            self._sync_leaf_locked(node)
            return True

    def set_pinned(self, block_hash: bytes, pinned: bool) -> bool:
        bh = bytes(block_hash)
        if self._native is not None:
            return bool(self._native.set_pinned(bh, bool(pinned)))
        with self._lock:
            node = self._by_hash.get(bh)
            if node is None:
                return False
            node.flags = (node.flags | 2) if pinned else (node.flags & ~2)
            self._sync_leaf_locked(node)
            return True

    def remove_leaf(self, block_hash: bytes) -> bool:
        bh = bytes(block_hash)
        if self._native is not None:
            return bool(self._native.remove_leaf(bh))
        with self._lock:
            node = self._by_hash.get(bh)
            if node is None or node.child_count > 0 or node.ref_count > 0 or (node.flags & 2):
                return False
            return self._remove_node_locked(node)

    def remove_force(self, block_hash: bytes) -> bool:
        bh = bytes(block_hash)
        if self._native is not None:
            return bool(self._native.remove_force(bh))
        with self._lock:
            node = self._by_hash.get(bh)
            if node is None:
                return False
            return self._remove_node_locked(node)

    def _remove_node_locked(self, node: _PyPrefixNode) -> bool:
        self._leaves.pop(node.block_hash, None)
        self._by_hash.pop(node.block_hash, None)
        self._by_handle.pop(node.handle, None)
        if node.parent_handle in self._by_handle:
            parent = self._by_handle[node.parent_handle]
            parent.child_count = max(0, parent.child_count - 1)
            self._sync_leaf_locked(parent)
        self._evictions += 1
        return True

    def pop_leaf_eviction_candidate(self) -> bytes | None:
        if self._native is not None:
            res = self._native.pop_leaf_eviction_candidate()
            return bytes(res) if res is not None else None
        with self._lock:
            if not self._leaves:
                return None
            best_key = None
            best_score = float("inf")
            best_ts = float("inf")
            for idx, key in enumerate(self._leaves):
                if idx >= 8:
                    break
                node = self._by_hash[key]
                score = ((node.hit_count + 1) * max(1, node.prefix_len)) / max(1, node.byte_size)
                if score < best_score or (score == best_score and node.last_access_ns < best_ts):
                    best_score = score
                    best_ts = node.last_access_ns
                    best_key = key
            if best_key is None:
                return None
            node = self._by_hash[best_key]
            self._remove_node_locked(node)
            return best_key

    def clear(self) -> None:
        if self._native is not None:
            self._native.clear()
            return
        with self._lock:
            self._by_hash.clear()
            self._by_handle.clear()
            self._leaves.clear()

    def stats(self) -> dict[str, Any]:
        if self._native is not None:
            return dict(self._native.stats())
        with self._lock:
            return {
                "live_nodes": len(self._by_hash),
                "leaf_evictable_count": len(self._leaves),
                "pool_allocated_slots": len(self._by_hash),
                "lookups": self._lookups,
                "hits": self._hits,
                "inserts": self._inserts,
                "evictions": self._evictions,
                "hp_reclaimed_tables": 0,
                "hp_pending_tables": 0,
            }


# ============================================================================
# 33,432 B N->N-1 Single-Row Undo Sidecar & V41BoundaryMeta
# ============================================================================

def compute_exact_undo_plan(n: int, block_size: int = 8192) -> dict[str, Any]:
    """Compute exact N->N-1 undo sizes, full_rows=(N-1)//ratio, and trailing COW pages."""
    ni = max(0, int(n))
    bs = max(1, int(block_size))
    if _NATIVE is not None:
        return dict(_NATIVE.compute_exact_undo_plan(ni, bs))
    if ni == 0:
        return {
            "valid": False, "n": 0, "tip": 0, "tip_is_odd": False, "tip_win_len": 0,
            "partials_bytes": 0, "evicted_bytes": 0, "evicted_abs_pos": 0xFFFFFFFF,
            "evicted_ring_slot": 0xFFFFFFFF, "logical_undo_bytes": 0, "wire_total_bytes": 0,
            "r2_rows": 0, "r1_rows": 0, "trailing_r2_page": 0, "trailing_r1_page": 0,
            "needs_partial_cow": False, "is_vllm69253_boundary": False,
        }
    tip = ni - 1
    tip_is_odd = bool(tip & 1)
    partials = V41_ODD_PARTIAL_BYTES if tip_is_odd else 0
    if ni >= 129:
        evicted = V41_EVICTED_ROW_BYTES
        evicted_abs = ni - 129
        evicted_slot = evicted_abs & 127
    else:
        evicted = 0
        evicted_abs = 0xFFFFFFFF
        evicted_slot = 0xFFFFFFFF
    if ni == 1:
        logical = 0
        wire_total = 0
    else:
        logical = evicted + partials + V41_ENGRAM_HIST_BYTES
        wire_total = 64 + evicted + partials
    r2_rows = tip // 2
    r1_rows = tip
    return {
        "valid": True,
        "n": ni,
        "tip": tip,
        "tip_is_odd": tip_is_odd,
        "tip_win_len": min(tip, V41_WIN_SIZE),
        "partials_bytes": partials,
        "evicted_bytes": evicted,
        "evicted_abs_pos": evicted_abs,
        "evicted_ring_slot": evicted_slot,
        "logical_undo_bytes": logical,
        "wire_total_bytes": wire_total,
        "r2_rows": r2_rows,
        "r1_rows": r1_rows,
        "trailing_r2_page": r2_rows // 128,
        "trailing_r1_page": r1_rows // 128,
        "needs_partial_cow": (r2_rows % 128 != 0) or (r1_rows % 128 != 0),
        "is_vllm69253_boundary": ni > V41_WIN_SIZE and ((ni - V41_WIN_SIZE + 1) % bs == 0),
    }


def encode_exact_undo_nm1(
    source_n: int,
    engram_hist_nm1: Sequence[int],
    evicted_row: bytes = b"",
    odd_partials: bytes = b"",
) -> bytes:
    """Encode 64 B V41ExactUndoHeader + trailing single-row undo payload."""
    eh = [int(x) for x in engram_hist_nm1]
    if len(eh) != 3:
        raise ValueError("engram_hist_nm1 must have length 3")
    ev_b = bytes(evicted_row)
    pt_b = bytes(odd_partials)
    if _NATIVE is not None:
        return bytes(_NATIVE.encode_exact_undo_nm1(int(source_n), eh, ev_b, pt_b))
    plan = compute_exact_undo_plan(source_n)
    if not plan["valid"] or source_n < 2:
        raise ValueError("source_n must be >= 2 for N->N-1 undo record")
    if len(ev_b) != plan["evicted_bytes"]:
        raise ValueError(f"evicted_row length {len(ev_b)} != expected {plan['evicted_bytes']}")
    if len(pt_b) != plan["partials_bytes"]:
        raise ValueError(f"odd_partials length {len(pt_b)} != expected {plan['partials_bytes']}")
    flags = 0
    if ev_b:
        flags |= UNDO_FLAG_HAS_EVICTED_ROW
    if pt_b:
        flags |= UNDO_FLAG_HAS_ODD_PARTIALS
    payload = ev_b + pt_b
    payload_crc = crc32c(payload)
    hdr_prefix = struct.pack(
        "<IHHIIIIqqqIII",
        V41_EXACT_UNDO_MAGIC,
        V41_SWA_SCHEMA_VER,
        flags,
        int(source_n),
        int(source_n) - 1,
        plan["evicted_abs_pos"],
        plan["evicted_ring_slot"],
        eh[0],
        eh[1],
        eh[2],
        len(payload),
        payload_crc,
        0,
    )
    hdr_crc = crc32c(hdr_prefix)
    return hdr_prefix + _PACK_U32.pack(hdr_crc) + payload


def decode_exact_undo_nm1(buf: bytes) -> dict[str, Any]:
    """Decode and CRC32C-verify a V41ExactUndoHeader + payload record."""
    raw = bytes(buf)
    if _NATIVE is not None:
        return dict(_NATIVE.decode_and_verify_exact_undo_nm1(raw))
    if len(raw) < 64:
        return {"ok": False, "error": "buffer shorter than V41ExactUndoHeader (64 B)"}
    fields = _PACK_UNDO_HDR.unpack_from(raw, 0)
    (
        magic, schema_ver, flags, src_n, tgt_n, ev_abs, ev_slot,
        eh0, eh1, eh2, payload_bytes, payload_crc, _res, hdr_crc,
    ) = fields
    if magic != V41_EXACT_UNDO_MAGIC:
        return {"ok": False, "error": "bad V41ExactUndoHeader magic"}
    if schema_ver != V41_SWA_SCHEMA_VER:
        return {"ok": False, "error": "unsupported V41ExactUndoHeader schema_ver"}
    if crc32c(raw[:60]) != hdr_crc:
        return {"ok": False, "error": "V41ExactUndoHeader CRC32C mismatch"}
    if src_n < 2 or tgt_n != src_n - 1:
        return {"ok": False, "error": "invalid source/target token count"}
    plan = compute_exact_undo_plan(src_n)
    expected_payload = plan["evicted_bytes"] + plan["partials_bytes"]
    if payload_bytes != expected_payload or len(raw) != 64 + expected_payload:
        return {"ok": False, "error": "payload size mismatch"}
    if ev_abs != plan["evicted_abs_pos"] or ev_slot != plan["evicted_ring_slot"]:
        return {"ok": False, "error": "evicted row position/slot mismatch"}
    expected_flags = (
        (UNDO_FLAG_HAS_EVICTED_ROW if plan["evicted_bytes"] else 0)
        | (UNDO_FLAG_HAS_ODD_PARTIALS if plan["partials_bytes"] else 0)
    )
    if flags != expected_flags:
        return {"ok": False, "error": "undo flags mismatch"}
    payload = raw[64:]
    if crc32c(payload) != payload_crc:
        return {"ok": False, "error": "payload CRC32C mismatch"}
    ev_len = plan["evicted_bytes"]
    return {
        "ok": True,
        "error": "",
        "source_token_count": src_n,
        "target_token_count": tgt_n,
        "evicted_abs_pos": ev_abs,
        "evicted_ring_slot": ev_slot,
        "engram_hist_nm1": [eh0, eh1, eh2],
        "payload_bytes": payload_bytes,
        "evicted_row": payload[:ev_len],
        "odd_partials": payload[ev_len:],
    }


def apply_exact_undo_to_win_ring_state(
    undo_buf: bytes,
    win_ring_rows: dict[int, bytes],
    *,
    partial_refcount: int = 1,
) -> dict[str, Any]:
    """Verify and apply an N->N-1 undo record to a slot's win_ring metadata dict.

    Returns updated token count, full_rows per KV source ratio, restored
    engram_hist_nm1, odd partials, and whether trailing partial-page COW is needed.
    """
    decoded = decode_exact_undo_nm1(undo_buf)
    if not decoded["ok"]:
        return {"ok": False, "error": decoded["error"]}
    src_n = int(decoded["source_token_count"])
    plan = compute_exact_undo_plan(src_n)
    evicted = decoded["evicted_row"]
    if evicted:
        slot_idx = int(decoded["evicted_ring_slot"])
        win_ring_rows[slot_idx] = evicted
    return {
        "ok": True,
        "cached_tokens": plan["tip"],
        "slot_pos": plan["tip"] - 1,
        "full_rows_r2": plan["r2_rows"],
        "full_rows_r1": plan["r1_rows"],
        "trailing_r2_page": plan["trailing_r2_page"],
        "trailing_r1_page": plan["trailing_r1_page"],
        "cow_clone_trailing_page": bool(plan["needs_partial_cow"] and partial_refcount > 1),
        "engram_hist_nm1": list(decoded["engram_hist_nm1"]),
        "odd_partials": decoded["odd_partials"],
        "has_odd_partial": bool(plan["tip_is_odd"]),
    }


# ============================================================================
# Unified Hierarchical Pin Accountant & 5/6/7-Slab Table
# ============================================================================

def compute_slab_capacity_spec(slabs: int) -> dict[str, Any]:
    """Exact 5 / 6 / 7-slab disjoint 1M & COW-sharing table (RT2-D4-20)."""
    if _NATIVE is not None:
        return dict(_NATIVE.compute_slab_capacity_spec(int(slabs)))
    total_pg = int(slabs) * PAGES_PER_SLAB
    wm90 = (total_pg * 90) // 100
    u85 = (total_pg * UNIFIED_PIN_WATERMARK_PCT) // 100
    post_frozen = max(0, u85 - FROZEN_COMMITTING_PAGES)
    disjoint_32 = 32 * ONE_MILLION_PAIRED_PAGES
    leases_32 = 32 * DECODE_LEASE_2048_PAGES
    if post_frozen >= disjoint_32 + leases_32:
        min_cow = 0.0
    else:
        max_prompt = max(0, post_frozen - leases_32)
        min_cow = max(0.0, 100.0 * (1.0 - max_prompt / float(disjoint_32)))
    return {
        "slabs": int(slabs),
        "total_pages": total_pg,
        "total_gib": total_pg * PAIRED_PAGE_BYTES / float(1024**3),
        "wm90_pages": wm90,
        "wm90_max_1m": wm90 // ONE_MILLION_PAIRED_PAGES,
        "unified85_pages": u85,
        "unified85_max_1m": u85 // ONE_MILLION_PAIRED_PAGES,
        "post_frozen_pages": post_frozen,
        "post_frozen_max_1m": post_frozen // ONE_MILLION_PAIRED_PAGES,
        "min_cow_pct_for_32x1m": min_cow,
    }


class UnifiedPinAccountant:
    """Single hierarchical pin budget (staging vs resident split, r_head deficit)."""

    def __init__(
        self,
        *,
        max_slabs: int = 5,
        staging_quota_pages: int = FROZEN_COMMITTING_PAGES,
        max_prefetch_head_reqs: int = 2,
        max_head_skips: int = 4,
        reserve_after_ms: float = 50.0,
        max_defer_ms: float = 5000.0,
    ) -> None:
        reserve_ns = int(max(0.0, reserve_after_ms) * 1_000_000)
        max_defer_ns = int(max(0.0, max_defer_ms) * 1_000_000)
        self._native = (
            _NATIVE.UnifiedPinAccountant(
                int(max_slabs),
                int(staging_quota_pages),
                int(max_prefetch_head_reqs),
                int(max_head_skips),
                reserve_ns,
                max_defer_ns,
            )
            if _NATIVE is not None
            else None
        )
        self._lock = threading.Lock()
        self._max_slabs = max(1, int(max_slabs))
        self._staging_quota = int(staging_quota_pages)
        self._max_prefetch = max(1, min(2, int(max_prefetch_head_reqs)))
        self._max_skips = int(max_head_skips)
        self._reserve_ns = reserve_ns
        self._max_defer_ns = max_defer_ns
        self._staging_used = 0
        self._resident_used = 0
        self._head_req_id = 0
        self._head_need = 0
        self._head_deficit = 0
        self._head_skips = 0
        self._head_reserved = False
        self._recompute()

    def _recompute(self) -> None:
        self._total_pages = self._max_slabs * PAGES_PER_SLAB
        self._unified_cap = (self._total_pages * UNIFIED_PIN_WATERMARK_PCT) // 100
        self._resident_quota = max(0, self._unified_cap - self._staging_quota)

    def set_max_slabs(self, max_slabs: int) -> None:
        if self._native is not None:
            self._native.set_max_slabs(int(max_slabs))
            return
        with self._lock:
            self._max_slabs = max(1, int(max_slabs))
            self._recompute()

    def reserve_staging(self, pages: int) -> bool:
        if self._native is not None:
            return bool(self._native.reserve_staging(int(pages)))
        p = int(pages)
        with self._lock:
            if (
                self._staging_used + p > self._staging_quota
                or self._staging_used + self._resident_used + p > self._unified_cap
            ):
                return False
            self._staging_used += p
            return True

    def release_staging(self, pages: int) -> None:
        if self._native is not None:
            self._native.release_staging(int(pages))
            return
        with self._lock:
            self._staging_used = max(0, self._staging_used - int(pages))

    def reserve_resident(self, pages: int) -> bool:
        if self._native is not None:
            return bool(self._native.reserve_resident(int(pages)))
        p = int(pages)
        with self._lock:
            if (
                self._resident_used + p > self._resident_quota
                or self._staging_used + self._resident_used + p > self._unified_cap
            ):
                return False
            self._resident_used += p
            return True

    def release_resident(self, pages: int) -> None:
        if self._native is not None:
            self._native.release_resident(int(pages))
            return
        with self._lock:
            self._resident_used = max(0, self._resident_used - int(pages))

    def whole_request_fits(self, request_pages: int) -> bool:
        if self._native is not None:
            return bool(self._native.whole_request_fits(int(request_pages)))
        with self._lock:
            avail = max(0, self._resident_quota - self._resident_used)
            return int(request_pages) <= avail and int(request_pages) <= self._resident_quota

    def allow_wait_prefetch(self, wait_index: int, request_pages: int) -> bool:
        if self._native is not None:
            return bool(self._native.allow_wait_prefetch(int(wait_index), int(request_pages)))
        if int(wait_index) >= self._max_prefetch:
            return False
        return self.whole_request_fits(request_pages)

    def evaluate_head(
        self,
        head_req_id: int,
        head_need_pages: int,
        wait_elapsed_ms: float,
        has_preemptible_victim: bool,
    ) -> dict[str, Any]:
        wait_ns = int(max(0.0, wait_elapsed_ms) * 1_000_000)
        if self._native is not None:
            return dict(
                self._native.evaluate_head(
                    int(head_req_id), int(head_need_pages), wait_ns, bool(has_preemptible_victim)
                )
            )
        with self._lock:
            hid = int(head_req_id)
            need = int(head_need_pages)
            if hid != self._head_req_id:
                self._head_req_id = hid
                self._head_skips = 0
                self._head_deficit = 0
                self._head_reserved = False
            self._head_need = need
            avail = max(0, self._resident_quota - self._resident_used)
            if need <= avail:
                self._head_deficit = 0
                self._head_skips = 0
                self._head_reserved = False
                return {
                    "allow_admit": True, "should_preempt_victim": False,
                    "shed_head": False, "deficit_pages": 0, "reason": "whole_request_fits",
                }
            if need > self._resident_quota:
                if wait_ns >= self._max_defer_ns:
                    if has_preemptible_victim:
                        return {
                            "allow_admit": False, "should_preempt_victim": True,
                            "shed_head": False, "deficit_pages": 0, "reason": "head_exceeds_quota_preempt",
                        }
                    return {
                        "allow_admit": False, "should_preempt_victim": False,
                        "shed_head": True, "deficit_pages": 0, "reason": "head_exceeds_quota_shed",
                    }
                return {
                    "allow_admit": False, "should_preempt_victim": False,
                    "shed_head": False, "deficit_pages": 0, "reason": "head_exceeds_quota_defer",
                }
            cur_deficit = need - avail
            if self._head_skips >= self._max_skips or wait_ns >= self._reserve_ns:
                if not self._head_reserved:
                    self._head_reserved = True
                    self._head_deficit = cur_deficit
                else:
                    self._head_deficit = min(self._head_deficit, cur_deficit)
            if wait_ns >= self._max_defer_ns:
                return {
                    "allow_admit": False,
                    "should_preempt_victim": bool(has_preemptible_victim),
                    "shed_head": not has_preemptible_victim,
                    "deficit_pages": self._head_deficit,
                    "reason": "head_max_defer_preempt" if has_preemptible_victim else "head_max_defer_no_victim_shed",
                }
            return {
                "allow_admit": False,
                "should_preempt_victim": False,
                "shed_head": False,
                "deficit_pages": self._head_deficit,
                "reason": "head_deficit_reserved" if self._head_reserved else "head_waiting",
            }

    def allow_backfill(self, backfill_need_pages: int) -> bool:
        if self._native is not None:
            return bool(self._native.allow_backfill(int(backfill_need_pages)))
        with self._lock:
            avail = max(0, self._resident_quota - self._resident_used)
            need = int(backfill_need_pages)
            if self._head_reserved:
                if avail < self._head_need or need > avail - self._head_need:
                    return False
                self._head_skips += 1
                return True
            if self._head_skips >= self._max_skips:
                return False
            if need <= avail:
                self._head_skips += 1
                return True
            return False

    def clear_head_reservation(self, req_id: int) -> None:
        if self._native is not None:
            self._native.clear_head_reservation(int(req_id))
            return
        with self._lock:
            if int(req_id) == self._head_req_id:
                self._head_req_id = 0
                self._head_need = 0
                self._head_deficit = 0
                self._head_skips = 0
                self._head_reserved = False

    def snapshot(self) -> dict[str, Any]:
        if self._native is not None:
            return dict(self._native.snapshot())
        with self._lock:
            return {
                "max_slabs": self._max_slabs,
                "total_pages": self._total_pages,
                "unified_cap_pages": self._unified_cap,
                "staging_quota_pages": self._staging_quota,
                "resident_quota_pages": self._resident_quota,
                "staging_used_pages": self._staging_used,
                "resident_used_pages": self._resident_used,
                "head_deficit_reserved_pages": self._head_deficit,
                "head_skip_count": self._head_skips,
                "head_req_id": self._head_req_id,
                "head_reservation_active": self._head_reserved,
                "max_prefetch_head_reqs": self._max_prefetch,
            }


# ============================================================================
# Unified DLPM-PEEK Waiting-Queue Key Hook (shared with UP7-P9)
# ============================================================================

@dataclass(frozen=True)
class DLPMPEEKKey:
    """Compatibility-first waiting-queue key uniting PEEK and DLPM-MoE."""

    is_starving_head: bool
    compat_sig: str
    is_vlm: bool
    prefix_hit_blocks: int
    cluster_size: int
    arrival_seq: int
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def sort_tuple(self) -> tuple[int, str, int, int, int, int]:
        return (
            0 if self.is_starving_head else 1,
            self.compat_sig,
            1 if self.is_vlm else 0,
            -self.prefix_hit_blocks,
            -self.cluster_size,
            self.arrival_seq,
        )


def dlpm_peek_priority_key(
    *,
    compat_sig: str,
    is_vlm: bool,
    prefix_hit_blocks: int,
    cluster_size: int,
    arrival_seq: int,
    is_starving_head: bool = False,
) -> DLPMPEEKKey:
    """Build a unified DLPM-PEEK priority key (compat & VLM/text isolated)."""
    return DLPMPEEKKey(
        is_starving_head=bool(is_starving_head),
        compat_sig=str(compat_sig),
        is_vlm=bool(is_vlm),
        prefix_hit_blocks=max(0, int(prefix_hit_blocks)),
        cluster_size=max(1, int(cluster_size)),
        arrival_seq=int(arrival_seq),
    )
