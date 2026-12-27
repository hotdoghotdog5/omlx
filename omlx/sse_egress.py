# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU SSE egress helpers for OpenAI chat streaming and non-streaming parity.

Provides zero-MLX, stdlib-only primitives shared by ``omlx/server.py`` and
``omlx/engine_core.py``:

- ``DesignAEgressTextTracker``: monotonic UTF-8 offset (sglang#54171) +
  earliest-position stop-string matching (sglang#55614) + partial-prefix
  holdback (sglang#50736), using a bounded O(1) sliding window per step
  and accelerating stop matching through native ``StopAC256`` when available.
- ``PrebuiltSseChunkFormatter`` & ``wants_chunk_tokens_header``: O3B-P7
  pre-built JSON SSE chunk formatter with strict ``X-OMLX-Chunk-Tokens: 1``
  opt-in accounting.
- ``SseContentParityFilter`` & ``finalize_nonstream_chat_content``: lossless
  ``stream=True`` vs ``stream=False`` newline parity across ``</think>``
  transitions, stop sequences, and tool-call separators.
- Native ``_omlx_serving_fsm`` loader (UP7-P2) with full pure-Python fallback
  so ``--noconftest`` zero-dep CI stays green when the `.so` is absent.
"""
from __future__ import annotations

import importlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_native_fsm: Any
try:
    _native_fsm = importlib.import_module("omlx.native.serving_fsm._omlx_serving_fsm")
except ImportError:
    _native_fsm = None

USING_NATIVE_SERVING_FSM: bool = _native_fsm is not None

SSE_CHUNK_TOKENS_HEADER = "x-omlx-chunk-tokens"
SSE_QUEUED_KEEPALIVE_LINE = ": queued\n\n"
_MIN_PREFIX_WINDOW = 16


def get_native_serving_fsm() -> Any:
    """Return the loaded ``_omlx_serving_fsm`` module, or ``None`` if unbuilt."""
    return _native_fsm


def sanitize_error_ascii(msg: str | bytes) -> str:
    """Sanitize an error message to printable ASCII (nanobind 3.1.0 #1455 guard)."""
    if isinstance(msg, bytes):
        return "".join(chr(b) if 0x20 <= b <= 0x7E else "?" for b in msg)
    return "".join(ch if 0x20 <= ord(ch) <= 0x7E else "?" for ch in msg)


def build_gpt2_byte_decoder() -> dict[str, int]:
    """Return the exact GPT-2 ByteLevel char->byte table (mapping 'Ā' -> 0x00)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_flat_vocab_from_tokenizer_json(
    tokenizer_json: str | Path | Mapping[str, Any],
) -> Any:
    """Build a native ``FlatVocabTable`` directly from ``tokenizer.json``.

    Validates ``decoder.type == "ByteLevel"``, loads ``added_tokens`` with
    ``special``/``added`` flags, rejects any ``ord >= 128`` byte-decoder
    collision inside ``added_tokens``, and fixes ``id=191`` (``'Ā' -> 0x00``)
    unconditionally.
    """
    if _native_fsm is None:
        raise RuntimeError("_omlx_serving_fsm native extension is not built")
    if isinstance(tokenizer_json, (str, Path)):
        raw_text = Path(tokenizer_json).read_text(encoding="utf-8")
        data = json.loads(raw_text)
    else:
        data = tokenizer_json

    decoder = data.get("decoder")
    is_byte_level = isinstance(decoder, Mapping) and decoder.get("type") == "ByteLevel"
    if not is_byte_level:
        raise ValueError("FlatVocabTable requires tokenizer.json decoder.type == 'ByteLevel'")

    model = data.get("model")
    if not isinstance(model, Mapping) or not isinstance(model.get("vocab"), Mapping):
        raise ValueError("tokenizer.json missing model.vocab mapping")
    vocab_map: Mapping[str, int] = model["vocab"]
    added_list = data.get("added_tokens") or []
    if not isinstance(added_list, list):
        raise ValueError("tokenizer.json added_tokens must be a list")

    byte_dec = build_gpt2_byte_decoder()
    max_id = max(vocab_map.values(), default=-1)
    for entry in added_list:
        if isinstance(entry, Mapping):
            eid = int(entry["id"])
            if eid > max_id:
                max_id = eid
    if max_id < 0:
        raise ValueError("tokenizer.json contains empty vocabulary")

    total = max_id + 1
    tokens: list[bytes] = [b""] * total
    is_special: list[bool] = [False] * total
    is_added: list[bool] = [False] * total

    for tok_str, tok_id in vocab_map.items():
        tid = int(tok_id)
        if tid < 0 or tid >= total:
            raise ValueError(f"vocab token id out of bounds: {tid}")
        out = bytearray()
        for ch in tok_str:
            bv = byte_dec.get(ch)
            if bv is not None:
                out.append(bv)
            else:
                out.extend(ch.encode("utf-8"))
        tokens[tid] = bytes(out)

    added_collisions = 0
    for entry in added_list:
        if not isinstance(entry, Mapping):
            continue
        tid = int(entry["id"])
        if tid < 0 or tid >= total:
            raise ValueError(f"added_token id out of bounds: {tid}")
        content = str(entry["content"])
        if any(ord(ch) >= 128 and ch in byte_dec for ch in content):
            added_collisions += 1
        tokens[tid] = content.encode("utf-8")
        is_added[tid] = True
        is_special[tid] = bool(entry.get("special", False))

    table = _native_fsm.FlatVocabTable()
    table.build_from_raw(tokens, is_special, is_added, True, added_collisions)
    return table


_VOCAB_CACHE_LOCK = threading.Lock()
_VOCAB_CACHE: OrderedDict[str, Any] = OrderedDict()
_VOCAB_CACHE_MAX_ENTRIES = 8
_VOCAB_CACHE_MISS = object()


def _resolve_tokenizer_json_path(tokenizer_or_path: Any) -> Path | None:
    """Resolve a tokenizer object, model directory, or tokenizer.json path."""
    if isinstance(tokenizer_or_path, (str, Path)):
        cand = Path(tokenizer_or_path)
        if cand.is_file() and cand.name.endswith(".json"):
            return cand
        nested = cand / "tokenizer.json"
        return nested if nested.is_file() else None
    for attr in ("name_or_path", "tokenizer_path", "model_path"):
        val = getattr(tokenizer_or_path, attr, None)
        if isinstance(val, (str, Path)) and str(val):
            cand = Path(val)
            if cand.is_file() and cand.name.endswith(".json"):
                return cand
            nested = cand / "tokenizer.json"
            if nested.is_file():
                return nested
    return None


def get_or_build_cached_flat_vocab(tokenizer_or_path: Any) -> Any:
    """Return a cached native ``FlatVocabTable`` for ``tokenizer_or_path``, or ``None``.

    Thread-safe bounded LRU cache keyed by resolved ``tokenizer.json`` path and
    ``(mtime_ns, size)``. Negatively caches invalid/non-ByteLevel tokenizer files
    so repeated requests do not re-parse them. Returns ``None`` when
    ``_omlx_serving_fsm`` is unbuilt or the tokenizer does not expose a
    ByteLevel ``tokenizer.json``.
    """
    if _native_fsm is None:
        return None
    tok_json = _resolve_tokenizer_json_path(tokenizer_or_path)
    if tok_json is None:
        return None
    try:
        st = tok_json.stat()
    except OSError:
        return None
    cache_key = f"{tok_json.resolve()}:{st.st_mtime_ns}:{st.st_size}"
    with _VOCAB_CACHE_LOCK:
        if cache_key in _VOCAB_CACHE:
            cached = _VOCAB_CACHE[cache_key]
            _VOCAB_CACHE.move_to_end(cache_key)
            return None if cached is _VOCAB_CACHE_MISS else cached
    try:
        table = build_flat_vocab_from_tokenizer_json(tok_json)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError, KeyError, TypeError):
        table = None
    entry = _VOCAB_CACHE_MISS if table is None else table
    with _VOCAB_CACHE_LOCK:
        _VOCAB_CACHE[cache_key] = entry
        _VOCAB_CACHE.move_to_end(cache_key)
        while len(_VOCAB_CACHE) > _VOCAB_CACHE_MAX_ENTRIES:
            _VOCAB_CACHE.popitem(last=False)
    return table


def create_native_serving_fsm_engine(
    tokenizer_or_path: Any,
    *,
    max_slots: int = 1,
) -> tuple[Any, Any] | None:
    """Instantiate a live ``(ServingFsmEngine, FlatVocabTable)`` pair, or ``None``."""
    if _native_fsm is None or max_slots <= 0:
        return None
    vocab = get_or_build_cached_flat_vocab(tokenizer_or_path)
    if vocab is None:
        return None
    return _native_fsm.ServingFsmEngine(vocab, int(max_slots)), vocab


def format_choice_logprobs_json_native(
    entries: Sequence[Any] | None,
    vocab: Any,
    *,
    use_f64: bool = True,
    json_null_nonfinite: bool = True,
) -> str | None:
    """Serialize ``ChoiceLogprobs`` JSON via ``_native_fsm.format_top_logprobs_batch``.

    Returns ``None`` when native acceleration is unavailable, ``vocab`` is missing,
    or any entry lacks an integer ``token_id`` in range (or uniform ``top`` width).
    """
    if _native_fsm is None or vocab is None or not entries:
        return None
    try:
        import numpy as np
    except ImportError:
        return None
    vcount = int(vocab.token_count)
    n = len(entries)
    top_k = -1
    chosen_ids: list[int] = []
    chosen_lps: list[float] = []
    top_ids_flat: list[int] = []
    top_lps_flat: list[float] = []
    for entry in entries:
        tid = getattr(entry, "token_id", None)
        lp = getattr(entry, "logprob", None)
        top = getattr(entry, "top", None) or ()
        if not isinstance(tid, int) or isinstance(tid, bool) or tid < 0 or tid >= vcount:
            return None
        if not isinstance(lp, (int, float)) or isinstance(lp, bool):
            return None
        if top_k < 0:
            top_k = len(top)
        elif len(top) != top_k:
            return None
        chosen_ids.append(tid)
        chosen_lps.append(float(lp))
        for alt in top:
            atid = getattr(alt, "token_id", None)
            alp = getattr(alt, "logprob", None)
            if not isinstance(atid, int) or isinstance(atid, bool) or atid < 0 or atid >= vcount:
                return None
            if not isinstance(alp, (int, float)) or isinstance(alp, bool):
                return None
            top_ids_flat.append(atid)
            top_lps_flat.append(float(alp))
    c_ids_arr = np.asarray(chosen_ids, dtype=np.int32)
    c_lps_arr = np.asarray(chosen_lps, dtype=np.float64)
    t_ids_arr = np.asarray(top_ids_flat, dtype=np.int32).reshape(n, max(top_k, 0))
    t_lps_arr = np.asarray(top_lps_flat, dtype=np.float64).reshape(n, max(top_k, 0))
    blob: bytes = _native_fsm.format_top_logprobs_batch(
        vocab,
        c_ids_arr,
        c_lps_arr,
        t_ids_arr,
        t_lps_arr,
        bool(use_f64),
        bool(json_null_nonfinite),
    )
    return blob.decode("utf-8")


def native_validate_rfc8259_json(text: str | bytes) -> int | None:
    """Validate JSON via native C++20 RFC-8259 validator, or ``None`` if unbuilt."""
    if _native_fsm is None:
        return None
    return int(_native_fsm.validate_rfc8259_json(text))


def native_parse_dsml_calls(
    inner: str | bytes,
) -> tuple[bool, bool, str, list[dict[str, str]]] | None:
    """Parse V4.1 DSML inner payload via C++20 fast path + lazy Python ``json.loads``.

    Returns ``(ok, used_py_fallback, error_msg, calls)`` where ``calls`` matches
    ``omlx.patches.deepseek_v41.tool_parser.parse_tool_call`` output format,
    or ``None`` when ``_omlx_serving_fsm`` is not built.
    """
    if _native_fsm is None:
        return None
    ok, needs_py_fallback, err_msg, raw_calls = _native_fsm.parse_dsml_calls(inner)
    if needs_py_fallback:
        parsed_calls: list[dict[str, str]] = []
        for rc in raw_calls:
            args_str = rc["arguments"].decode("utf-8")
            try:
                loaded = json.loads(args_str)
            except (json.JSONDecodeError, ValueError) as exc:
                return (False, True, sanitize_error_ascii(str(exc)), [])
            if not isinstance(loaded, dict):
                return (
                    False,
                    True,
                    "DeepSeek V4.1 tool arguments must be a JSON object",
                    [],
                )
            parsed_calls.append(
                {
                    "name": rc["name"].decode("utf-8"),
                    "arguments": args_str,
                }
            )
        return (True, True, "", parsed_calls)
    if not ok:
        return (False, False, sanitize_error_ascii(err_msg), [])
    calls = [
        {
            "name": rc["name"].decode("utf-8"),
            "arguments": rc["arguments"].decode("utf-8"),
        }
        for rc in raw_calls
    ]
    return (True, False, "", calls)


def wants_chunk_tokens_header(headers: Mapping[str, str] | None) -> bool:
    """Return True iff HTTP header ``X-OMLX-Chunk-Tokens: 1`` is explicitly present."""
    if not headers:
        return False
    for k, v in headers.items():
        if str(k).lower() == SSE_CHUNK_TOKENS_HEADER:
            return str(v).strip() == "1"
    return False


def normalize_stop_strings(raw_stop: object) -> list[str] | None:
    """Normalize an OpenAI ``stop`` parameter into a non-empty list of strings."""
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else None
    if isinstance(raw_stop, (list, tuple)):
        stops = [s for s in raw_stop if isinstance(s, str) and s]
        return stops or None
    return None


class DesignAEgressTextTracker:
    """Exact per-token monotonic UTF-8 offset (sglang#54171) + earliest-position
    stop-string matcher (sglang#55614) for streaming SSE egress.

    Retains only a bounded sliding string buffer (``max(max_stop_len, 16)``
    characters before ``sent_offset`` plus any currently held suffix) so
    incremental text buffering uses O(1) string memory per token. Set
    ``record_token_ids=False`` on long streams to avoid retaining accepted
    token-id history.
    """

    def __init__(
        self,
        stop_strings: Sequence[str] | None = None,
        *,
        include_stop_str_in_output: bool = False,
        record_token_ids: bool = True,
    ) -> None:
        self._stop_strings: tuple[str, ...] = tuple(
            s for s in (stop_strings or ()) if isinstance(s, str) and len(s) > 0
        )
        self._max_stop_len: int = max((len(s) for s in self._stop_strings), default=0)
        self._keep_prefix: int = max(self._max_stop_len, _MIN_PREFIX_WINDOW)
        self._include_stop = bool(include_stop_str_in_output)
        self._record_token_ids = bool(record_token_ids)
        self._buf: str = ""
        self._base_offset: int = 0
        self._sent_offset: int = 0
        self._stopped: bool = False
        self._matched_stop: str | None = None
        self._accepted_token_ids: list[int] = []
        self._native_ac: Any = None
        if _native_fsm is not None and self._stop_strings:
            try:
                ac = _native_fsm.StopAC256()
                ac.compile(list(self._stop_strings), self._include_stop)
                self._native_ac = ac
            except (ValueError, OverflowError):
                self._native_ac = None

    @property
    def sent_offset(self) -> int:
        return self._sent_offset

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def matched_stop(self) -> str | None:
        return self._matched_stop

    @property
    def accepted_token_ids(self) -> list[int]:
        return list(self._accepted_token_ids)

    @property
    def has_pending_utf8(self) -> bool:
        """Return True while trailing U+FFFD replacement chars are held back."""
        local_sent = self._sent_offset - self._base_offset
        return (
            not self._stopped
            and len(self._buf) > local_sent
            and self._buf.endswith("\ufffd")
        )

    def _compact_window(self) -> None:
        local_sent = self._sent_offset - self._base_offset
        drop = local_sent - self._keep_prefix
        if drop > 0:
            self._buf = self._buf[drop:]
            self._base_offset += drop

    def _find_stop_python(self, scan_start: int, safe_end: int) -> tuple[int, str | None]:
        earliest_pos = -1
        earliest_stop: str | None = None
        for s in self._stop_strings:
            pos = self._buf.find(s, scan_start, safe_end)
            if pos != -1 and (
                earliest_pos == -1
                or pos < earliest_pos
                or (
                    pos == earliest_pos
                    and earliest_stop is not None
                    and len(s) < len(earliest_stop)
                )
            ):
                earliest_pos = pos
                earliest_stop = s
        return earliest_pos, earliest_stop

    def _advance_buf(self, token_id: int, new_buf: str) -> tuple[str, bool]:
        if self._record_token_ids:
            self._accepted_token_ids.append(int(token_id))
        self._buf = new_buf
        local_sent = self._sent_offset - self._base_offset

        safe_end = len(self._buf)
        if self._buf.endswith("\ufffd"):
            safe_end = len(self._buf.rstrip("\ufffd"))

        if self._stop_strings and safe_end > local_sent:
            scan_start = max(0, local_sent - self._max_stop_len + 1)
            if self._native_ac is not None and len(self._stop_strings) >= 4:
                # Re-sync check via StopAC256 on active window for multi-stop scans.
                try:
                    win_bytes = self._buf[scan_start:safe_end].encode("utf-8")
                except UnicodeEncodeError:
                    win_bytes = None
                if win_bytes is not None:
                    self._native_ac.reset(self._include_stop)
                    emitted_b, hit = self._native_ac.feed(win_bytes)
                    if not hit:
                        fl_b, hit = self._native_ac.flush()
                        emitted_b = emitted_b + fl_b
                    if hit:
                        mid = int(self._native_ac.matched_id)
                        if 0 <= mid < len(self._stop_strings):
                            matched = self._stop_strings[mid]
                            emitted_str = emitted_b.decode("utf-8")
                            cut = scan_start + len(emitted_str)
                            cut = max(local_sent, cut)
                            self._stopped = True
                            self._matched_stop = matched
                            delta = self._buf[local_sent:cut]
                            self._sent_offset = self._base_offset + cut
                            self._compact_window()
                            return delta, True
                else:
                    earliest_pos, earliest_stop = self._find_stop_python(scan_start, safe_end)
                    if earliest_pos != -1 and earliest_stop is not None:
                        self._stopped = True
                        self._matched_stop = earliest_stop
                        cut = earliest_pos + (len(earliest_stop) if self._include_stop else 0)
                        cut = max(local_sent, cut)
                        delta = self._buf[local_sent:cut]
                        self._sent_offset = self._base_offset + cut
                        self._compact_window()
                        return delta, True
            else:
                earliest_pos, earliest_stop = self._find_stop_python(scan_start, safe_end)
                if earliest_pos != -1 and earliest_stop is not None:
                    self._stopped = True
                    self._matched_stop = earliest_stop
                    cut = earliest_pos + (len(earliest_stop) if self._include_stop else 0)
                    cut = max(local_sent, cut)
                    delta = self._buf[local_sent:cut]
                    self._sent_offset = self._base_offset + cut
                    self._compact_window()
                    return delta, True

            hold = 0
            tail = self._buf[local_sent:safe_end]
            for s in self._stop_strings:
                max_pref = min(len(tail), len(s) - 1)
                for k in range(max_pref, 0, -1):
                    if tail.endswith(s[:k]):
                        if k > hold:
                            hold = k
                        break
            emit_end = max(local_sent, safe_end - hold)
        else:
            emit_end = max(local_sent, safe_end)

        delta = self._buf[local_sent:emit_end]
        self._sent_offset = self._base_offset + emit_end
        self._compact_window()
        return delta, False

    def advance_token(self, token_id: int, cumulative_decoded_text: str) -> tuple[str, bool]:
        """Advance state by one step using cumulative detokenized text.

        - Monotonic ``sent_offset`` (sglang#54171): never re-emits characters already
          sent and holds back trailing U+FFFD replacement chars until complete.
        - Earliest-match ``stop_strs`` (sglang#55614): scans all stop strings across
          the active window and cuts at the minimum start index (shortest on tie).
        """
        if self._stopped:
            return "", True
        if len(cumulative_decoded_text) < self._sent_offset:
            return "", False
        return self._advance_buf(token_id, cumulative_decoded_text[self._base_offset :])

    def advance_delta(
        self,
        token_id: int,
        delta_text: str,
        *,
        cumulative_text: str | None = None,
    ) -> tuple[str, bool]:
        """Advance state from an incremental text delta.

        When trailing U+FFFD is currently held back, reconciles against
        ``cumulative_text`` (if supplied and consistent with the emitted prefix)
        or replaces the held U+FFFD run when a completed non-ASCII character
        arrives incrementally (including ``\\ufffd``-prefixed replacement chunks),
        preventing U+FFFD leakage across token splits.
        """
        if self._stopped:
            return "", True

        local_sent = self._sent_offset - self._base_offset
        if (
            self.has_pending_utf8
            and cumulative_text is not None
            and len(cumulative_text) >= self._sent_offset
            and cumulative_text[self._base_offset : self._sent_offset] == self._buf[:local_sent]
        ):
            return self._advance_buf(token_id, cumulative_text[self._base_offset :])

        if not delta_text:
            return "", False

        base = self._buf
        if self.has_pending_utf8:
            stripped = delta_text.lstrip("\ufffd")
            if not stripped:
                return self._advance_buf(token_id, base)
            if ord(stripped[0]) >= 0x80:
                trim_len = max(local_sent, len(base.rstrip("\ufffd")))
                base = base[:trim_len]
                delta_text = stripped

        return self._advance_buf(token_id, base + delta_text)

    def flush(self) -> str:
        """Flush any remaining held-back characters at end-of-stream."""
        if self._stopped:
            return ""
        local_sent = self._sent_offset - self._base_offset
        if local_sent >= len(self._buf):
            return ""
        delta = self._buf[local_sent:]
        self._sent_offset = self._base_offset + len(self._buf)
        self._compact_window()
        return delta


class PrebuiltSseChunkFormatter:
    """Pre-built JSON SSE template formatter (O3B-P7) with strictly opt-in
    ``X-OMLX-Chunk-Tokens: 1`` gating.

    Accumulates ``pending_chunk_tokens`` across held parser deltas so that
    whenever ``include_chunk_tokens=True``, ``sum(x_omlx_tokens) == completion_tokens``
    identically. When ``include_chunk_tokens=False`` (default), emits strict
    OpenAI-compatible JSON with zero extra fields.
    """

    def __init__(
        self,
        response_id: str,
        model: str,
        *,
        created: int | None = None,
        include_chunk_tokens: bool = False,
    ) -> None:
        self.response_id = str(response_id)
        self.model = str(model)
        self.created = int(time.time()) if created is None else int(created)
        self.include_chunk_tokens = bool(include_chunk_tokens)
        self._pending_chunk_tokens: int = 0
        self._total_emitted_chunk_tokens: int = 0
        if _native_fsm is not None:
            self._prefix = _native_fsm.build_sse_prefix(
                self.response_id,
                self.model,
                self.created,
                _native_fsm.PROTO_OPENAI_CHAT,
            ).decode("utf-8")
        else:
            id_json = json.dumps(self.response_id, ensure_ascii=False)
            model_json = json.dumps(self.model, ensure_ascii=False)
            self._prefix = (
                f'data: {{"id":{id_json},"object":"chat.completion.chunk",'
                f'"created":{self.created},"model":{model_json},'
                f'"choices":[{{"index":0,"delta":'
            )

    def add_pending_tokens(self, n_tokens: int) -> None:
        """Record tokens produced in a step whose visible delta may be held by a parser."""
        self._pending_chunk_tokens += max(0, int(n_tokens))

    @property
    def total_emitted_chunk_tokens(self) -> int:
        return self._total_emitted_chunk_tokens

    def format_delta(
        self,
        *,
        content: str | None = None,
        reasoning_content: str | None = None,
        finish_reason: str | None = None,
        n_tokens: int = 0,
    ) -> str:
        """Format one SSE ``data: {...}\\n\\n`` chunk using the pre-built JSON template."""
        if n_tokens > 0:
            self._pending_chunk_tokens += int(n_tokens)

        parts: list[str] = []
        if reasoning_content is not None and reasoning_content != "":
            parts.append(f'"reasoning_content":{json.dumps(reasoning_content, ensure_ascii=False)}')
        if content is not None and content != "":
            parts.append(f'"content":{json.dumps(content, ensure_ascii=False)}')
        delta_json = "{" + ",".join(parts) + "}"
        fr_json = "null" if finish_reason is None else json.dumps(finish_reason, ensure_ascii=False)

        if self.include_chunk_tokens:
            tok_cnt = self._pending_chunk_tokens
            self._pending_chunk_tokens = 0
            self._total_emitted_chunk_tokens += tok_cnt
            return f'{self._prefix}{delta_json},"finish_reason":{fr_json}}}],"x_omlx_tokens":{tok_cnt}}}\n\n'
        self._pending_chunk_tokens = 0
        return f'{self._prefix}{delta_json},"finish_reason":{fr_json}}}]}}\n\n'

    def format_delta_with_logprobs_json(
        self,
        *,
        logprobs_json: str,
        content: str | None = None,
        reasoning_content: str | None = None,
        finish_reason: str | None = None,
        n_tokens: int = 0,
    ) -> str:
        """Format one SSE chunk with a pre-serialized native ``logprobs`` JSON object."""
        if n_tokens > 0:
            self._pending_chunk_tokens += int(n_tokens)
        parts: list[str] = []
        if reasoning_content is not None and reasoning_content != "":
            parts.append(f'"reasoning_content":{json.dumps(reasoning_content, ensure_ascii=False)}')
        if content is not None and content != "":
            parts.append(f'"content":{json.dumps(content, ensure_ascii=False)}')
        delta_json = "{" + ",".join(parts) + "}"
        fr_json = "null" if finish_reason is None else json.dumps(finish_reason, ensure_ascii=False)
        if self.include_chunk_tokens:
            tok_cnt = self._pending_chunk_tokens
            self._pending_chunk_tokens = 0
            self._total_emitted_chunk_tokens += tok_cnt
            return (
                f'{self._prefix}{delta_json},"logprobs":{logprobs_json},'
                f'"finish_reason":{fr_json}}}],"x_omlx_tokens":{tok_cnt}}}\n\n'
            )
        self._pending_chunk_tokens = 0
        return (
            f'{self._prefix}{delta_json},"logprobs":{logprobs_json},'
            f'"finish_reason":{fr_json}}}]}}\n\n'
        )

    @staticmethod
    def format_queued_keepalive() -> str:
        return SSE_QUEUED_KEEPALIVE_LINE


class SseContentParityFilter:
    """Maintain ``stream=True`` vs ``stream=False`` newline parity across
    ``</think>`` transitions and tool-call separator boundaries.
    """

    def __init__(self, *, hold_tool_separator_newlines: bool = False) -> None:
        self._hold_tool_newlines = bool(hold_tool_separator_newlines)
        self._awaiting_post_think_content = False
        self._content_started = False
        self._held_newlines = ""

    def on_thinking_closed(self) -> None:
        """Record that ``</think>`` closed a reasoning block before content started."""
        if not self._content_started:
            self._awaiting_post_think_content = True

    def discard_held_newlines(self) -> None:
        """Drop buffered trailing separator newlines immediately before a tool call."""
        self._held_newlines = ""

    def trim_post_think(self, text: str) -> str:
        """Trim leading ``\\r``/``\\n`` transition newlines immediately after ``</think>``."""
        if not text:
            return ""
        if self._awaiting_post_think_content:
            text = text.lstrip("\r\n")
            if not text:
                return ""
            self._awaiting_post_think_content = False
        self._content_started = True
        return text

    def filter_content(self, text: str) -> str:
        """Hold trailing ``\\r``/``\\n`` on tool-enabled turns until prose or EOF."""
        if not text:
            return ""
        if not self._hold_tool_newlines:
            return text
        combined = self._held_newlines + text
        stripped = combined.rstrip("\r\n")
        self._held_newlines = combined[len(stripped) :]
        return stripped

    def finish(self, *, has_tool_calls: bool) -> str:
        """Flush held trailing newlines on plain replies or drop before tool calls."""
        held = self._held_newlines
        self._held_newlines = ""
        if has_tool_calls:
            return ""
        return held


def finalize_nonstream_chat_content(
    cleaned_text: str,
    *,
    raw_text: str = "",
    has_tool_calls: bool = False,
    had_thinking: bool = False,
) -> str | None:
    """Finalize non-streaming assistant content with exact SSE parity.

    - Preserves leading whitespace on non-thinking replies (including tool-call
      turns with leading newlines before prose) so stream=True and stream=False
      remain byte-identical.
    - Preserves trailing horizontal whitespace and newlines on non-tool replies
      (e.g., ``hello  \\n`` or ``def add(a, b): return a + b\\n``).
    - Drops trailing ``\\r``/``\\n`` separator newlines adjacent to tool calls.
    """
    if not cleaned_text:
        return None
    if has_tool_calls:
        trimmed = cleaned_text.rstrip("\r\n")
        if not trimmed:
            return None
        result = trimmed
        if raw_text:
            region = raw_text
            if had_thinking:
                for close_tag in ("</think>", "</mm:think>"):
                    close_idx = region.rfind(close_tag)
                    if close_idx != -1:
                        region = region[close_idx + len(close_tag) :]
            region_ltrim = region.lstrip(" \t\r\n")
            if region_ltrim.startswith(trimmed):
                prefix = region[: len(region) - len(region_ltrim)]
                if not had_thinking and prefix:
                    result = prefix + result
                after = region_ltrim[len(trimmed) :]
                after_no_hws = after.lstrip(" \t")
                trailing_hws = after[: len(after) - len(after_no_hws)]
                if (
                    trailing_hws
                    and not result.endswith(trailing_hws)
                    and (not after_no_hws or after_no_hws[0] in "\r\n<[{")
                ):
                    result = result + trailing_hws
        return result
    result = cleaned_text
    if raw_text:
        raw_no_ws = raw_text.rstrip(" \t\r\n")
        trailing_ws = raw_text[len(raw_no_ws) :]
        if raw_no_ws.endswith(cleaned_text):
            prefix = raw_no_ws[: len(raw_no_ws) - len(cleaned_text)]
            if not had_thinking and prefix and not prefix.strip():
                result = prefix + result
            if trailing_ws and not result.endswith(trailing_ws):
                result = result + trailing_ws
    return result
