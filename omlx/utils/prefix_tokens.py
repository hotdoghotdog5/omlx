# SPDX-License-Identifier: Apache-2.0
"""Reuse the tokens of a recent prompt that shares a long text prefix with a new one.

Byte-level BPE behind a regex pre-tokenizer is local: once a re-encode from a
cut point reproduces the tokens a previous encode produced for the same text,
the rest of the shared prefix tokenizes the same way. A new text that shares a
long prefix with a recent one is therefore encoded from a cut a margin before
the end of the shared prefix, and the re-encoded margin must equal the cached
tokens exactly. Anything else falls back to a full encode, so the result is
always the tokenizer's own.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

import pydantic_core

from ..cache.token_span import TokenSpan
from .shm_tokenizer_worker import (
    DualLaneTokenizerPool,
    build_byte_level_lut,
    compute_exact_utf8_offsets,
    get_shared_tokenizer_pool,
    prefix_byte_len,
    validate_token_offsets,
)

MIN_CHARS = 32_768
_MARGIN_CHARS = 256
_CHECK_TOKENS = 64
_ENTRIES = 4


class PrefixTokenCache:
    """Encodes texts without special tokens, reusing a recent shared prefix."""

    def __init__(
        self,
        backend: Any,
        *,
        shm_pool: Optional[DualLaneTokenizerPool] = None,
    ):
        self._backend = backend
        self._shm_pool = shm_pool
        self._items: list[tuple[str, TokenSpan | list[int], list[tuple[int, int]]]] = []
        self._lock = threading.Lock()
        self._byte_level_lut = None
        self.reused = 0
        self.full = 0

    def get_byte_level_lut(self):
        """Return cached exact ByteLevel inverse byte-map `uint16` LUT (`+0 B` drift)."""
        if self._byte_level_lut is None:
            self._byte_level_lut = build_byte_level_lut(self._backend)
        return self._byte_level_lut

    @staticmethod
    def _shared_chars(a: str, b: str) -> int:
        lo, hi = 0, min(len(a), len(b))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if a[:mid] == b[:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _reuse(self, text: str, item, shared: int):
        prev_text, ids, offsets = item
        if not ids or not offsets or len(ids) != len(offsets):
            return None
        # Reject dummy/degenerate `[(0, 0)]` offsets (fixes RT2-D5-01 1.9918x prompt doubling!).
        if not validate_token_offsets(prev_text, ids, offsets):
            return None
        is_utf8_byte_offsets = offsets[-1][1] != len(prev_text)
        if is_utf8_byte_offsets:
            limit = len(text[: max(0, shared - _MARGIN_CHARS)].encode("utf-8"))
        else:
            limit = shared - _MARGIN_CHARS
        if limit <= 0:
            return None

        lo, hi = 0, len(offsets)
        while lo < hi:
            mid = (lo + hi) // 2
            if offsets[mid][1] <= limit:
                lo = mid + 1
            else:
                hi = mid
        end = lo
        if end <= 0:
            return None
        start_token = max(0, end - _CHECK_TOKENS)
        start = offsets[start_token][0]
        # Guard against non-advancing / zeroed start offsets reproducing periodic prefixes.
        if start_token > 0 and start <= 0:
            return None
        if offsets[end - 1][1] <= start:
            return None
        if is_utf8_byte_offsets:
            text_bytes = text.encode("utf-8")
            if start < 0 or start >= len(text_bytes):
                return None
            # Walk back if ByteLevel BPE split a multi-byte UTF-8 sequence across tokens.
            while (
                start_token > 0
                and 0 <= start < len(text_bytes)
                and (text_bytes[start] & 0xC0) == 0x80
            ):
                start_token -= 1
                start = offsets[start_token][0]
            if start_token > 0 and start <= 0:
                return None
            if start < 0 or start >= len(text_bytes) or (text_bytes[start] & 0xC0) == 0x80:
                return None
            if offsets[end - 1][1] <= start:
                return None
            try:
                suffix = text_bytes[start:].decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                return None
        else:
            if start >= len(text):
                return None
            suffix = text[start:]

        enc = self._backend.encode(suffix, add_special_tokens=False)
        prefix_ids = list(ids[:start_token]) if not isinstance(ids, list) else ids[:start_token]
        expected_ids = (
            list(ids[start_token:end]) if not isinstance(ids, list) else ids[start_token:end]
        )
        if enc.ids[: end - start_token] != expected_ids:
            return None
        if is_utf8_byte_offsets:
            enc_offsets = compute_exact_utf8_offsets(enc.ids, self.get_byte_level_lut())
        else:
            enc_offsets = enc.offsets
        return (
            prefix_ids + enc.ids,
            offsets[:start_token] + [(a + start, b + start) for a, b in enc_offsets],
        )

    def _encode_full(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        if self._shm_pool is not None and len(text) >= self._shm_pool._long_threshold_chars:
            span = self._shm_pool.encode_long_span(text, add_special_tokens=False)
            ids = span.to_list()
            offsets = compute_exact_utf8_offsets(span.as_array(), self.get_byte_level_lut())
            return ids, offsets
        enc = self._backend.encode(text, add_special_tokens=False)
        ids = enc.ids
        offsets = enc.offsets
        if ids and not validate_token_offsets(text, ids, offsets):
            offsets = compute_exact_utf8_offsets(ids, self.get_byte_level_lut())
        return ids, offsets

    def encode_span(self, text: str) -> TokenSpan:
        """``backend.encode(text, add_special_tokens=False).ids`` as immutable `TokenSpan`."""
        with self._lock:
            items = list(self._items)
        best, shared = None, 0
        for item in items:
            n = self._shared_chars(item[0], text)
            if n > shared:
                best, shared = item, n
        result = None
        if shared >= MIN_CHARS and best is not None:
            result = self._reuse(text, best, shared)
        if result is None:
            result = self._encode_full(text)
            self.full += 1
        else:
            self.reused += 1
        span = TokenSpan.from_sequence(result[0])
        with self._lock:
            self._items.insert(0, (text, span, result[1]))
            del self._items[_ENTRIES:]
        return span

    def encode(self, text: str) -> list[int]:
        """``backend.encode(text, add_special_tokens=False).ids``, faster on shared prefixes."""
        return self.encode_span(text).to_list()


def _byte_level_bpe(backend: Any) -> bool:
    try:
        spec = pydantic_core.from_json(backend.to_str())
    except Exception:
        return False

    def has_byte_level(node) -> bool:
        if not isinstance(node, dict):
            return False
        if node.get("type") == "ByteLevel":
            return True
        return any(has_byte_level(n) for n in node.get("pretokenizers") or [])

    return (spec.get("model") or {}).get("type") == "BPE" and has_byte_level(
        spec.get("pre_tokenizer")
    )


def prefix_token_cache_for(
    tokenizer: Any,
    *,
    shm_pool: Optional[DualLaneTokenizerPool] = None,
    tokenizer_json_path: str | os.PathLike[str] | None = None,
) -> PrefixTokenCache | None:
    """A cache for ``tokenizer``, or None when it does not qualify.

    Only fast (``tokenizers``-backed) byte-level BPE tokenizers whose ``encode``
    adds no special tokens qualify, so the cache's ids equal
    ``tokenizer.encode(text)`` and the tokenization is local.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or not _byte_level_bpe(backend):
        return None
    probe = "Probe text,\n  with spaces and a tab\t."
    no_specials = backend.encode(probe, add_special_tokens=False).ids
    if list(tokenizer.encode(probe)) != no_specials:
        return None
    if shm_pool is None:
        cand = tokenizer_json_path
        if cand is None:
            name_or_path = getattr(tokenizer, "name_or_path", None)
            if name_or_path:
                maybe_json = os.path.join(str(name_or_path), "tokenizer.json")
                if os.path.isfile(maybe_json):
                    cand = maybe_json
        if cand is not None:
            shm_pool = get_shared_tokenizer_pool(backend, tokenizer_json_path=cand)
    return PrefixTokenCache(backend, shm_pool=shm_pool)


def encode_prompt(
    tokenizer: Any, cache: PrefixTokenCache | None, prompt: str
) -> list[int]:
    """``tokenizer.encode(prompt)``, through ``cache`` for long prompts."""
    if cache is not None and len(prompt) >= MIN_CHARS:
        return cache.encode(prompt)
    return list(tokenizer.encode(prompt))


def build_prompt_token_slab(tokens: Any) -> Any:
    """Wrap token IDs in an immutable refcounted ``np.uint32`` ``TokenSlab``."""
    from ..api.turn_checkpoint_trie import TokenSlab

    return TokenSlab(tokens)


def create_turn_checkpoint_trie(tokenizer: Any) -> Any | None:
    """Build a ``TurnCheckpointRadixTrie`` when ``tokenizer`` passes load-time checks."""
    from ..api.turn_checkpoint_trie import (
        TurnCheckpointRadixTrie,
        validate_tokenizer_for_turn_trie,
    )

    contract = validate_tokenizer_for_turn_trie(tokenizer)
    if not contract.eligible:
        return None
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    return TurnCheckpointRadixTrie(
        backend,
        max_added_chars=contract.max_added_chars,
        vocab_sha256=contract.vocab_sha256,
    )
