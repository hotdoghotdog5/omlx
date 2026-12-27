# SPDX-License-Identifier: MIT
"""Request-local V4.1 DSML framing with opaque reasoning content.

Uses a cursor-indexed ``bytearray`` buffer to eliminate O(L^2) string
concatenation and slicing on large DSML payloads (e.g. 100 KB tool calls),
and delegates completed envelope parsing to ``native_parse_dsml_calls``
(C++20 RFC-8259 validator + lazy Python ``json.loads`` fallback strictly on
``kNonRfcToken``) when ``_omlx_serving_fsm`` is built.
"""

from contextlib import suppress

from ...adapter.output_parser import (
    OutputParserFinalizeResult,
    OutputParserTokenResult,
    _decode_output_token,
    create_streaming_detokenizer,
)
from ...sse_egress import native_parse_dsml_calls
from .tool_parser import parse_tool_call, tool_call_end, tool_call_start

_THINK_OPEN_B = b"<think>"
_THINK_CLOSE_B = b"</think>"
_TC_START_B = tool_call_start.encode("utf-8")
_TC_END_B = tool_call_end.encode("utf-8")
_COMPACT_MIN_CURSOR = 4096


def _parse_dsml_inner(inner_bytes: bytes) -> list[dict[str, str]]:
    native_res = native_parse_dsml_calls(inner_bytes)
    if native_res is not None:
        ok, _used_py, err_msg, calls = native_res
        if ok:
            return calls
        raise ValueError(err_msg or "Invalid DeepSeek V4.1 tool invocation")
    parsed: list[dict[str, str]] = parse_tool_call(inner_bytes.decode("utf-8"))
    return parsed


class DeepSeekV41OutputParserSession:
    def __init__(self, tokenizer, model_path=None):
        self._tokenizer = tokenizer
        self._detokenizer = create_streaming_detokenizer(tokenizer, model_path)
        if self._detokenizer is not None:
            self._detokenizer.reset()
        self._buf = bytearray()
        self._cursor = 0
        self._state = "content"
        self._stopped = False
        self._calls = []
        self._ended_by_eos = False

    def notify_prefilled_thought(self):
        self._state = "reasoning"

    def notify_finish_reason(self, finish_reason):
        self._ended_by_eos = finish_reason == "stop"

    def _compact(self):
        buf_len = len(self._buf)
        if self._cursor >= buf_len:
            self._buf.clear()
            self._cursor = 0
        elif self._cursor >= _COMPACT_MIN_CURSOR and self._cursor * 2 >= buf_len:
            del self._buf[: self._cursor]
            self._cursor = 0

    def _consume(self, final=False):
        output = []
        while self._cursor < len(self._buf):
            if self._state == "tool":
                end = self._buf.find(_TC_END_B, self._cursor)
                if end < 0:
                    if final:
                        # EOS can follow the last invoke without the outer close.
                        # A length stop keeps the unfinished envelope as text.
                        if self._ended_by_eos:
                            inner = bytes(self._buf[self._cursor + len(_TC_START_B) :])
                            with suppress(ValueError, AssertionError):
                                self._calls = _parse_dsml_inner(inner)
                        if not self._calls:
                            output.append(
                                bytes(self._buf[self._cursor :]).decode("utf-8", "replace")
                            )
                        self._buf.clear()
                        self._cursor = 0
                    break
                cutoff = end + len(_TC_END_B)
                block = bytes(self._buf[self._cursor : cutoff])
                inner = bytes(self._buf[self._cursor + len(_TC_START_B) : end])
                try:
                    calls = _parse_dsml_inner(inner)
                except (ValueError, AssertionError):
                    # An invalid envelope cannot terminate the assistant turn.
                    output.append(block.decode("utf-8", "replace"))
                    self._cursor = cutoff
                    self._state = "content"
                    self._compact()
                    continue
                self._calls = calls
                self._stopped = True
                self._buf.clear()
                self._cursor = 0
                break
            markers = (
                (_THINK_CLOSE_B,)
                if self._state == "reasoning"
                else (_THINK_OPEN_B, _TC_START_B)
            )
            best_pos = -1
            best_marker = b""
            for m in markers:
                pos = self._buf.find(m, self._cursor)
                if pos >= 0 and (best_pos < 0 or pos < best_pos):
                    best_pos = pos
                    best_marker = m
            if best_pos >= 0:
                if best_pos > self._cursor:
                    output.append(
                        bytes(self._buf[self._cursor : best_pos]).decode("utf-8", "replace")
                    )
                if best_marker == _TC_START_B:
                    self._cursor = best_pos
                    self._state = "tool"
                else:
                    output.append(best_marker.decode("utf-8"))
                    self._cursor = best_pos + len(best_marker)
                    self._state = (
                        "content" if best_marker == _THINK_CLOSE_B else "reasoning"
                    )
                self._compact()
                continue
            rem = len(self._buf) - self._cursor
            held = 0
            if not final:
                for marker in markers:
                    max_size = min(len(marker) - 1, rem)
                    for size in range(max_size, held, -1):
                        if self._buf[-size:] == marker[:size]:
                            held = size
                            break
            count = rem - held
            if count > 0:
                output.append(
                    bytes(self._buf[self._cursor : self._cursor + count]).decode(
                        "utf-8", "replace"
                    )
                )
                self._cursor += count
                self._compact()
            break
        return "".join(output)

    def process_token(self, token_id):
        if self._stopped:
            return OutputParserTokenResult(is_stop=True, record_token=False)
        piece = _decode_output_token(self._tokenizer, self._detokenizer, token_id)
        if piece:
            self._buf.extend(piece.encode("utf-8"))
        text = self._consume()
        return OutputParserTokenResult(
            stream_text=text,
            visible_text=text,
            is_stop=self._stopped,
            record_token=True,
        )

    def finalize(self):
        if self._detokenizer is not None and not self._stopped:
            self._detokenizer.finalize()
            if self._detokenizer.last_segment:
                self._buf.extend(self._detokenizer.last_segment.encode("utf-8"))
        text = self._consume(final=True)
        return OutputParserFinalizeResult(
            stream_text=text,
            visible_text=text,
            tool_calls=self._calls,
            finish_reason="tool_calls" if self._calls else None,
        )
