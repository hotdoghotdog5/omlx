# SPDX-License-Identifier: Apache-2.0
"""UP7-P1 strict UTF-8 JSON ingress parser with GIL-free yyjson fast path.

Uses the compiled C++20/nanobind ``_omlx_ingress_json`` extension (vendored
MIT ``yyjson`` 0.12.0 + canonical ``CC_SHA256`` per-message digesting) for
payloads above ``NATIVE_THRESHOLD_BYTES`` (64 KiB) when compiled, and falls
back cleanly to ``pydantic_core.from_json`` (zero extra dependencies) on
``<= 64 KiB`` payloads or uncompiled source trees (e.g. Linux CPU CI).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import struct
from dataclasses import dataclass, field
from typing import Any

from ...api.utils import find_lone_surrogate

_native: Any
try:
    _native = importlib.import_module("._omlx_ingress_json", __package__)
except ImportError:
    _native = None

USING_NATIVE_INGRESS_JSON: bool = _native is not None

ERR_OK = 0
ERR_INVALID_UTF8_OR_SURROGATE = 1
ERR_BOM_REJECTED = 2
ERR_SYNTAX = 3
ERR_DEPTH_EXCEEDED = 4

MAX_JSON_DEPTH = 512
NATIVE_THRESHOLD_BYTES = 64 * 1024

_CHAIN_SEED = hashlib.sha256(b"omlx-turn-chain-v1").digest()


class StrictJsonError(ValueError):
    """Structured parse error raised for strict UTF-8 / RFC-8259 violations."""

    def __init__(
        self,
        error_code: int,
        message: str,
        *,
        param: str = "body",
        byte_pos: int = 0,
    ) -> None:
        super().__init__(message)
        self.error_code = int(error_code)
        self.message = message
        self.param = param or "body"
        self.byte_pos = int(byte_pos)


@dataclass(slots=True)
class IngressDigests:
    """Per-request canonical SHA-256 and fast 128-bit digests computed at ingress."""

    message_chain_digests: list[bytes] = field(default_factory=list)
    message_raw_xxh3: list[tuple[int, int]] = field(default_factory=list)
    tools_digest: bytes = b""
    has_tools: bool = False
    response_format_digest: bytes = b""
    has_response_format: bool = False
    message_count: int = 0
    used_native: bool = False


def _detect_bom(raw: bytes) -> str | None:
    if raw.startswith(b"\xef\xbb\xbf"):
        return "UTF-8 BOM is not allowed in strict UTF-8 JSON"
    if raw.startswith(b"\xff\xfe\x00\x00"):
        return "UTF-32LE BOM is not allowed; JSON must be UTF-8"
    if raw.startswith(b"\x00\x00\xfe\xff"):
        return "UTF-32BE BOM is not allowed; JSON must be UTF-8"
    if raw.startswith(b"\xff\xfe"):
        return "UTF-16LE BOM is not allowed; JSON must be UTF-8"
    if raw.startswith(b"\xfe\xff"):
        return "UTF-16BE BOM is not allowed; JSON must be UTF-8"
    return None


def _looks_like_utf16_no_bom(raw: bytes) -> bool:
    if len(raw) >= 2 and (raw[0] == 0 or raw[1] == 0):
        return b"\x00" in raw[:64]
    return False


def _sanitize_ascii_key(text: str) -> str:
    out: list[str] = []
    for ch in text[:128]:
        code = ord(ch)
        if 0x20 <= code <= 0x7E:
            out.append(ch)
        elif code <= 0xFFFF:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    if len(text) > 128:
        out.append("...")
    return "".join(out)


def _join_path(parent: str, key: str | None = None, index: int | None = None) -> str:
    if index is not None:
        return f"{parent}[{index}]"
    safe = _sanitize_ascii_key(key or "")
    return f"{parent}.{safe}" if parent else safe


def _diagnose_raw_fallback(raw: bytes) -> StrictJsonError:
    """Iterative pure-Python fallback diagnostic matching native error codes."""
    bom_msg = _detect_bom(raw)
    if bom_msg is not None:
        return StrictJsonError(ERR_BOM_REJECTED, bom_msg, param="body", byte_pos=0)
    if _looks_like_utf16_no_bom(raw):
        return StrictJsonError(
            ERR_INVALID_UTF8_OR_SURROGATE,
            "Non-UTF-8 (NUL-interleaved / UTF-16) JSON payload rejected",
            param="body",
            byte_pos=0,
        )
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        msg = "Invalid UTF-8 (WTF-8 surrogate or malformed sequence) in JSON"
        return StrictJsonError(
            ERR_INVALID_UTF8_OR_SURROGATE, msg, param="body", byte_pos=exc.start
        )

    # Iterative scan for escaped lone surrogates in BOTH dict keys and values.
    stack: list[list[Any]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "{":
            if stack:
                top = stack[-1]
                parent = (
                    _join_path(top[1], key=top[3])
                    if top[0] == "obj" and top[4]
                    else (
                        _join_path(top[1], index=top[2])
                        if top[0] == "arr"
                        else top[1]
                    )
                )
            else:
                parent = ""
            if len(stack) + 1 > MAX_JSON_DEPTH:
                return StrictJsonError(
                    ERR_DEPTH_EXCEEDED,
                    "JSON nesting depth exceeds maximum allowed limit",
                    param=parent or "body",
                    byte_pos=i,
                )
            stack.append(["obj", parent, True, "", False])
            i += 1
            continue
        if ch == "[":
            if stack:
                top = stack[-1]
                parent = (
                    _join_path(top[1], key=top[3])
                    if top[0] == "obj" and top[4]
                    else (
                        _join_path(top[1], index=top[2])
                        if top[0] == "arr"
                        else top[1]
                    )
                )
            else:
                parent = ""
            if len(stack) + 1 > MAX_JSON_DEPTH:
                return StrictJsonError(
                    ERR_DEPTH_EXCEEDED,
                    "JSON nesting depth exceeds maximum allowed limit",
                    param=parent or "body",
                    byte_pos=i,
                )
            stack.append(["arr", parent, 0, "", False])
            i += 1
            continue
        if ch in "}]":
            if stack:
                stack.pop()
            i += 1
            continue
        if ch == ":":
            if stack and stack[-1][0] == "obj":
                stack[-1][2] = False
            i += 1
            continue
        if ch == ",":
            if stack:
                if stack[-1][0] == "obj":
                    stack[-1][2] = True
                    stack[-1][3] = ""
                    stack[-1][4] = False
                else:
                    stack[-1][2] += 1
            i += 1
            continue
        if ch == '"':
            i += 1
            decoded_parts: list[str] = []
            is_key = bool(stack and stack[-1][0] == "obj" and stack[-1][2])
            while i < n:
                s = text[i]
                if s == '"':
                    i += 1
                    break
                if s == "\\":
                    if i + 1 >= n:
                        return StrictJsonError(
                            ERR_SYNTAX,
                            "Unterminated escape sequence in JSON string",
                            byte_pos=i,
                        )
                    esc = text[i + 1]
                    if esc == "u" and i + 6 <= n:
                        hex_part = text[i + 2 : i + 6]
                        try:
                            u1 = int(hex_part, 16)
                        except ValueError:
                            return StrictJsonError(
                                ERR_SYNTAX,
                                "Invalid unicode escape in JSON string",
                                byte_pos=i,
                            )
                        if 0xD800 <= u1 <= 0xDBFF:
                            valid_pair = False
                            if i + 12 <= n and text[i + 6 : i + 8] == "\\u":
                                try:
                                    u2 = int(text[i + 8 : i + 12], 16)
                                    valid_pair = 0xDC00 <= u2 <= 0xDFFF
                                except ValueError:
                                    valid_pair = False
                            if not valid_pair:
                                if is_key:
                                    key_name = "".join(decoded_parts) + f"\\u{u1:04x}"
                                    param = _join_path(stack[-1][1], key=key_name)
                                else:
                                    top_entry: Any = stack[-1] if stack else None
                                    param = (
                                        _join_path(top_entry[1], key=top_entry[3])
                                        if top_entry and top_entry[0] == "obj" and top_entry[4]
                                        else (
                                            _join_path(top_entry[1], index=top_entry[2])
                                            if top_entry and top_entry[0] == "arr"
                                            else "body"
                                        )
                                    )
                                return StrictJsonError(
                                    ERR_INVALID_UTF8_OR_SURROGATE,
                                    f"Invalid string in '{param}': unpaired UTF-16 surrogate",
                                    param=param,
                                    byte_pos=i,
                                )
                            if len(decoded_parts) < 128:
                                decoded_parts.append("?")
                            i += 12
                            continue
                        if 0xDC00 <= u1 <= 0xDFFF:
                            if is_key:
                                key_name = "".join(decoded_parts) + f"\\u{u1:04x}"
                                param = _join_path(stack[-1][1], key=key_name)
                            else:
                                top_entry = stack[-1] if stack else None
                                param = (
                                    _join_path(top_entry[1], key=top_entry[3])
                                    if top_entry and top_entry[0] == "obj" and top_entry[4]
                                    else (
                                        _join_path(top_entry[1], index=top_entry[2])
                                        if top_entry and top_entry[0] == "arr"
                                        else "body"
                                    )
                                )
                            return StrictJsonError(
                                ERR_INVALID_UTF8_OR_SURROGATE,
                                f"Invalid string in '{param}': unpaired UTF-16 surrogate",
                                param=param,
                                byte_pos=i,
                            )
                        if len(decoded_parts) < 128:
                            decoded_parts.append(chr(u1))
                        i += 6
                        continue
                    if len(decoded_parts) < 128:
                        decoded_parts.append(esc)
                    i += 2
                    continue
                if len(decoded_parts) < 128:
                    decoded_parts.append(s)
                i += 1
            if is_key and stack:
                stack[-1][3] = "".join(decoded_parts)
                stack[-1][2] = False
                stack[-1][4] = True
            continue
        i += 1

    return StrictJsonError(ERR_SYNTAX, "Invalid JSON syntax", param="body", byte_pos=0)


_U64_MASK = (1 << 64) - 1


class _FastHash128Py:
    """Bit-identical Python mirror of native C++ ``FastHash128``."""

    __slots__ = ("lo", "hi")

    def __init__(self) -> None:
        self.lo = 0x9E3779B97F4A7C15
        self.hi = 0xBF58476D1CE4E5B9

    @staticmethod
    def _mix64(x: int) -> int:
        x &= _U64_MASK
        x ^= x >> 30
        x = (x * 0xBF58476D1CE4E5B9) & _U64_MASK
        x ^= x >> 27
        x = (x * 0x94D049BB133111EB) & _U64_MASK
        x ^= x >> 31
        return x

    def update(self, data: bytes) -> None:
        length = len(data)
        i = 0
        mix64 = self._mix64
        while i + 16 <= length:
            a, b = struct.unpack_from("<QQ", data, i)
            self.lo = mix64(self.lo ^ ((a * 0x9E3779B185EBCA87) & _U64_MASK))
            self.hi = mix64(self.hi ^ ((b * 0xC2B2AE3D27D4EB4F) & _U64_MASK))
            i += 16
        rem = length - i
        if rem > 8:
            tail_a = struct.unpack_from("<Q", data, i)[0]
            tail_b = int.from_bytes(data[i + 8 : length], "little")
        elif rem > 0:
            tail_a = int.from_bytes(data[i:length], "little")
            tail_b = 0
        else:
            tail_a = 0
            tail_b = 0
        self.lo = mix64(self.lo ^ tail_a ^ length)
        self.hi = mix64(
            self.hi ^ tail_b ^ ((length * 0x165667B19E3779F9) & _U64_MASK)
        )

    def final(self) -> tuple[int, int]:
        return (
            self._mix64(self.lo ^ (self.hi >> 17)),
            self._mix64(self.hi ^ ((self.lo << 13) & _U64_MASK)),
        )


def _canonical_hash_and_fast_py(value: Any) -> tuple[bytes, tuple[int, int]]:
    """Iterative canonical SHA-256 + bit-identical FastHash128 matching native C++."""
    import math

    h = hashlib.sha256()
    fh = _FastHash128Py()

    def _upd(chunk: bytes) -> None:
        h.update(chunk)
        fh.update(chunk)

    def _upd_bytes(payload: bytes) -> None:
        _upd(struct.pack("<I", len(payload)))
        if payload:
            _upd(payload)

    stack: list[tuple[int, Any]] = [(0, value)]
    while stack:
        kind, obj = stack.pop()
        if kind == 1:
            _upd(obj)
            continue
        if kind == 2:
            raw_k = obj.encode("utf-8")
            _upd(b"K")
            _upd_bytes(raw_k)
            continue
        if obj is None:
            _upd(b"N")
        elif isinstance(obj, bool):
            _upd(b"T" if obj else b"F")
        elif isinstance(obj, str):
            raw_s = obj.encode("utf-8")
            _upd(b"S")
            _upd_bytes(raw_s)
        elif isinstance(obj, int):
            raw_i = str(obj).encode("ascii")
            _upd(b"I")
            _upd_bytes(raw_i)
        elif isinstance(obj, float):
            _upd(b"D")
            if math.isnan(obj):
                raw_d = b"NaN"
            elif math.isinf(obj):
                raw_d = b"-Inf" if obj < 0 else b"Inf"
            elif obj == 0.0:
                raw_d = b"0"
            elif obj.is_integer() and abs(obj) < 1e16:
                raw_d = str(int(obj)).encode("ascii")
            else:
                raw_d = repr(obj).encode("ascii")
            _upd_bytes(raw_d)
        elif isinstance(obj, list):
            _upd(b"[")
            _upd(struct.pack("<I", len(obj)))
            stack.append((1, b"]"))
            for item in reversed(obj):
                stack.append((0, item))
        elif isinstance(obj, dict):
            items = sorted(obj.items(), key=lambda kv: str(kv[0]).encode("utf-8"))
            _upd(b"{")
            _upd(struct.pack("<I", len(items)))
            stack.append((1, b"}"))
            for k, v in reversed(items):
                stack.append((0, v))
                stack.append((2, str(k)))
        else:
            raw_r = repr(obj).encode("utf-8")
            _upd(b"R")
            _upd_bytes(raw_r)
    return h.digest(), fh.final()


def _canonical_hash_py(value: Any) -> bytes:
    """Iterative canonical SHA-256 matching native canonical_hash_value semantics."""
    sha, _ = _canonical_hash_and_fast_py(value)
    return sha


def _fast_hash_128_bytes(data: bytes) -> tuple[int, int]:
    """Compute FastHash128 over raw bytes matching native C++ FastHash128."""
    fh = _FastHash128Py()
    fh.update(data)
    return fh.final()


def _compute_digests_py(parsed: Any) -> IngressDigests:
    out = IngressDigests(used_native=False)
    if not isinstance(parsed, dict):
        return out
    tools = parsed.get("tools")
    if tools is not None:
        out.tools_digest = _canonical_hash_py(tools)
        out.has_tools = True
    rf = parsed.get("response_format")
    if rf is not None:
        out.response_format_digest = _canonical_hash_py(rf)
        out.has_response_format = True
    messages = parsed.get("messages")
    if isinstance(messages, list):
        out.message_count = len(messages)
        prev = _CHAIN_SEED
        for msg in messages:
            cur, fast_pair = _canonical_hash_and_fast_py(msg)
            prev = hashlib.sha256(prev + cur).digest()
            out.message_chain_digests.append(prev)
            out.message_raw_xxh3.append(fast_pair)
    return out


def _convert_native_result(res: Any) -> IngressDigests:
    if not res.ok:
        raise StrictJsonError(
            res.error_code,
            res.error_message,
            param=res.error_param or "body",
            byte_pos=res.error_byte_pos,
        )
    return IngressDigests(
        message_chain_digests=[bytes(d) for d in res.message_chain_digests],
        message_raw_xxh3=[(int(pair[0]), int(pair[1])) for pair in res.message_raw_xxh3],
        tools_digest=bytes(res.tools_digest) if res.has_tools else b"",
        has_tools=bool(res.has_tools),
        response_format_digest=(
            bytes(res.response_format_digest) if res.has_response_format else b""
        ),
        has_response_format=bool(res.has_response_format),
        message_count=int(res.message_count),
        used_native=True,
    )


def _check_depth_py_iterative(root: Any) -> bool:
    stack: list[tuple[Any, int]] = [(root, 1)]
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            return False
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
    return True


def _parse_json_fallback(raw: bytes, *, compute_digests: bool = True) -> tuple[Any, IngressDigests]:
    import pydantic_core

    bom_msg = _detect_bom(raw)
    if bom_msg is not None:
        raise StrictJsonError(ERR_BOM_REJECTED, bom_msg, param="body", byte_pos=0)
    if _looks_like_utf16_no_bom(raw):
        raise StrictJsonError(
            ERR_INVALID_UTF8_OR_SURROGATE,
            "Non-UTF-8 (NUL-interleaved / UTF-16) JSON payload rejected",
            param="body",
            byte_pos=0,
        )
    try:
        parsed = pydantic_core.from_json(raw, allow_inf_nan=True)
    except ValueError as exc:
        err_msg = str(exc)
        if "recursion limit exceeded" in err_msg:
            try:
                text = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError as ude:
                raise StrictJsonError(
                    ERR_INVALID_UTF8_OR_SURROGATE,
                    "Invalid UTF-8 byte sequence in JSON",
                    param="body",
                    byte_pos=ude.start,
                ) from ude
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as jde:
                raise _diagnose_raw_fallback(raw) from jde
            except RecursionError as rerr:
                raise StrictJsonError(
                    ERR_DEPTH_EXCEEDED,
                    "JSON nesting depth exceeds maximum allowed limit",
                    param="body",
                    byte_pos=0,
                ) from rerr
            bad_field = find_lone_surrogate(parsed)
            if bad_field is not None:
                raise StrictJsonError(
                    ERR_INVALID_UTF8_OR_SURROGATE,
                    f"Invalid string in '{bad_field}': unpaired UTF-16 surrogate",
                    param=bad_field,
                    byte_pos=0,
                ) from exc
            if not _check_depth_py_iterative(parsed):
                raise StrictJsonError(
                    ERR_DEPTH_EXCEEDED,
                    "JSON nesting depth exceeds maximum allowed limit",
                    param="body",
                    byte_pos=0,
                ) from exc
        else:
            raise _diagnose_raw_fallback(raw) from exc

    digests = _compute_digests_py(parsed) if compute_digests else IngressDigests()
    return parsed, digests


def parse_json_strict(
    raw: bytes | bytearray | memoryview,
    *,
    force_native: bool = False,
    compute_digests: bool = True,
    yield_every_nodes: int = 4096,
) -> tuple[Any, IngressDigests]:
    """Parse raw JSON bytes with strict UTF-8 & lone-surrogate rejection.

    Uses the native GIL-free yyjson module when available and either
    ``len(raw) > NATIVE_THRESHOLD_BYTES`` or ``force_native=True``.
    """
    raw_bytes = raw if isinstance(raw, bytes) else bytes(raw)
    use_native = _native is not None and (
        force_native or len(raw_bytes) > NATIVE_THRESHOLD_BYTES
    )
    if use_native:
        res, parsed = _native.parse_json_bytes(raw_bytes, int(yield_every_nodes))
        digests = _convert_native_result(res)
        return parsed, digests
    return _parse_json_fallback(raw_bytes, compute_digests=compute_digests)


def compute_ingress_digests(
    raw: bytes | bytearray | memoryview,
    *,
    force_native: bool = False,
) -> IngressDigests:
    """Parse and compute canonical per-message digests without allocating Python dicts on native path."""
    raw_bytes = raw if isinstance(raw, bytes) else bytes(raw)
    if _native is not None and (force_native or len(raw_bytes) > NATIVE_THRESHOLD_BYTES):
        res = _native.parse_and_digest(raw_bytes)
        return _convert_native_result(res)
    _, digests = _parse_json_fallback(raw_bytes, compute_digests=True)
    return digests


def materialize_messages_from(
    raw: bytes | bytearray | memoryview,
    start_idx: int,
) -> tuple[IngressDigests, list[Any]]:
    """Parse raw bytes and materialize only ``messages[start_idx:]``."""
    raw_bytes = raw if isinstance(raw, bytes) else bytes(raw)
    if _native is not None:
        res, msgs = _native.materialize_messages_slice(raw_bytes, max(0, int(start_idx)))
        digests = _convert_native_result(res)
        return digests, list(msgs)
    parsed, digests = _parse_json_fallback(raw_bytes, compute_digests=True)
    messages = parsed.get("messages") if isinstance(parsed, dict) else None
    if not isinstance(messages, list):
        return digests, []
    return digests, messages[max(0, int(start_idx)) :]


__all__ = [
    "ERR_BOM_REJECTED",
    "ERR_DEPTH_EXCEEDED",
    "ERR_INVALID_UTF8_OR_SURROGATE",
    "ERR_OK",
    "ERR_SYNTAX",
    "MAX_JSON_DEPTH",
    "NATIVE_THRESHOLD_BYTES",
    "USING_NATIVE_INGRESS_JSON",
    "IngressDigests",
    "StrictJsonError",
    "compute_ingress_digests",
    "materialize_messages_from",
    "parse_json_strict",
]
