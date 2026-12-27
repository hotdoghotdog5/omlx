# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit tests for omlx/sse_egress.py and omlx/server.py SSE parity.

Verifies stream=True vs stream=False byte-identical parity across:
- Newline preservation across chunk boundaries, </think> transitions, stop
  sequences, trailing horizontal whitespace, and tool-call separators
  (seeded E2E v0.8.5 reference cases).
- Earliest-match stop-sequence enforcement (sglang#55614) across 2-3 chunk
  splits, overlapping stop strings, EOS partial-prefix false alarms, and
  strict post-stop suppression of late tool calls and parser flushes.
- Multi-byte UTF-8 boundary holdback (sglang#54171) for emoji, CJK, and
  accented characters (including double-U+FFFD chunks and O(1) bounded
  sliding window) with zero U+FFFD corruption and chronological </think>
  reasoning flush before content.
- Tool-call streaming and Option 3B O3B-P7 X-OMLX-Chunk-Tokens invariants.
"""
from __future__ import annotations

import ast
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from omlx.sse_egress import (
    SSE_QUEUED_KEEPALIVE_LINE,
    DesignAEgressTextTracker,
    PrebuiltSseChunkFormatter,
    SseContentParityFilter,
    finalize_nonstream_chat_content,
    normalize_stop_strings,
    wants_chunk_tokens_header,
)

try:
    from fastapi.testclient import TestClient

    import omlx.server as omlx_server_mod
    from omlx.api.openai_models import ChatCompletionRequest, Message
    from omlx.engine.base import BaseEngine, GenerationOutput
    from omlx.request import TokenLogprob
    from omlx.server import app as omlx_app
    from omlx.server import stream_chat_completion

    _HAS_SERVER = True
except ImportError:
    _HAS_SERVER = False

REPO_ROOT = Path(__file__).resolve().parents[1]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _as_dict(value: object) -> dict[str, object]:
    _require(isinstance(value, dict), f"expected dict, got {type(value).__name__}")
    if not isinstance(value, dict):
        raise AssertionError("unreachable")
    return {str(k): v for k, v in value.items()}


def _as_list(value: object) -> list[object]:
    _require(isinstance(value, list), f"expected list, got {type(value).__name__}")
    if not isinstance(value, list):
        raise AssertionError("unreachable")
    return list(value)


def _as_int(value: object) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"expected int, got {type(value).__name__}",
    )
    if not isinstance(value, int) or isinstance(value, bool):
        raise AssertionError("unreachable")
    return value


def _parse_sse_events(raw_events: list[str]) -> list[dict[str, object]]:
    parsed: list[dict[str, object]] = []
    for ev in raw_events:
        if ev.startswith("data: ") and not ev.startswith("data: [DONE]"):
            parsed.append(_as_dict(json.loads(ev[6:].strip())))
    return parsed


def _collect_stream_fields(
    events: list[dict[str, object]],
) -> tuple[str, str, list[dict[str, object]], str | None]:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, object]] = []
    finish_reason: str | None = None
    for payload in events:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict):
            c = delta.get("content")
            if isinstance(c, str):
                content_parts.append(c)
            r = delta.get("reasoning_content")
            if isinstance(r, str):
                reasoning_parts.append(r)
            tcs = delta.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        tool_calls.append(_as_dict(tc))
        fr = choice.get("finish_reason")
        if isinstance(fr, str):
            finish_reason = fr
    return ("".join(content_parts), "".join(reasoning_parts), tool_calls, finish_reason)


# ============================================================================
# 1. Pure-CPU tests for omlx/sse_egress.py (zero MLX / yaml / third-party deps)
# ============================================================================


def test_normalize_stop_strings_and_chunk_tokens_header() -> None:
    assert normalize_stop_strings(None) is None
    assert normalize_stop_strings("") is None
    assert normalize_stop_strings("END_CODE") == ["END_CODE"]
    assert normalize_stop_strings([]) is None
    assert normalize_stop_strings(["", 123]) is None
    assert normalize_stop_strings(["END", "", "STOP"]) == ["END", "STOP"]
    assert normalize_stop_strings(("A", "B")) == ["A", "B"]

    assert wants_chunk_tokens_header(None) is False
    assert wants_chunk_tokens_header({}) is False
    assert wants_chunk_tokens_header({"X-Other": "1"}) is False
    assert wants_chunk_tokens_header({"X-OMLX-Chunk-Tokens": "1"}) is True
    assert wants_chunk_tokens_header({"x-omlx-chunk-tokens": " 1 "}) is True
    assert wants_chunk_tokens_header({"x-omlx-chunk-tokens": "true"}) is False
    assert PrebuiltSseChunkFormatter.format_queued_keepalive() == SSE_QUEUED_KEEPALIVE_LINE


def test_prebuilt_sse_chunk_formatter_default_and_optin_accounting() -> None:
    fmt_default = PrebuiltSseChunkFormatter(
        "chatcmpl-1", "deepseek-v41", created=1700000000, include_chunk_tokens=False
    )
    fmt_default.add_pending_tokens(2)
    ev = fmt_default.format_delta(content="hello\n", n_tokens=1)
    payload = _as_dict(json.loads(ev[6:].strip()))
    assert "x_omlx_tokens" not in payload
    choice0 = _as_dict(_as_list(payload["choices"])[0])
    assert choice0["delta"] == {"content": "hello\n"}
    assert choice0["finish_reason"] is None

    fmt_opt = PrebuiltSseChunkFormatter(
        "chatcmpl-2", "deepseek-v41", created=1700000000, include_chunk_tokens=True
    )
    fmt_opt.add_pending_tokens(3)
    ev1 = fmt_opt.format_delta(reasoning_content="think", n_tokens=2)
    ev2 = fmt_opt.format_delta(content="ans", finish_reason="stop", n_tokens=1)
    p1 = _as_dict(json.loads(ev1[6:].strip()))
    p2 = _as_dict(json.loads(ev2[6:].strip()))
    assert p1["x_omlx_tokens"] == 5
    assert p2["x_omlx_tokens"] == 1
    assert fmt_opt.total_emitted_chunk_tokens == 6


def test_stop_sequences_whole_split_overlapping_and_false_alarm_eos() -> None:
    # 1) Whole stop sequence in one chunk (case_07: trailing \n before END_CODE preserved!)
    t_whole = DesignAEgressTextTracker(stop_strings=["END_CODE"])
    delta, stopped = t_whole.advance_delta(1, "def add(a, b): return a + b\nEND_CODE\nextra")
    assert stopped is True
    assert t_whole.stopped is True
    assert t_whole.matched_stop == "END_CODE"
    assert delta == "def add(a, b): return a + b\n"
    assert t_whole.accepted_token_ids == [1]
    assert t_whole.advance_token(2, "ignored") == ("", True)
    assert t_whole.advance_delta(3, "ignored") == ("", True)
    assert t_whole.flush() == ""

    # 2) Stop sequence split across 3 SSE chunks -> zero leakage
    t_split = DesignAEgressTextTracker(stop_strings=["END_CODE"])
    chunks = ["def add(a, b): return a + b\nEN", "D_CO", "DE\nexplanation"]
    out_parts: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        d, st = t_split.advance_delta(idx, ch)
        out_parts.append(d)
        if st:
            break
    out_parts.append(t_split.flush())
    assert t_split.stopped is True
    assert t_split.matched_stop == "END_CODE"
    assert "".join(out_parts) == "def add(a, b): return a + b\n"
    assert "END" not in "".join(out_parts)

    # 3) Overlapping multiple stop sequences: earliest start index wins (shortest on tie)
    t_overlap = DesignAEgressTextTracker(stop_strings=["STOP", "END_STOP", "END_"])
    out_ov: list[str] = []
    for idx, ch in enumerate(["hello ", "EN", "D_", "STOP!"], start=1):
        d, st = t_overlap.advance_delta(idx, ch)
        out_ov.append(d)
        if st:
            break
    assert t_overlap.stopped is True
    assert t_overlap.matched_stop == "END_"
    assert "".join(out_ov) == "hello "

    # 4) Overlapping cross-chunk: ["BC", "ABCD"] with "xAB" + "CD" -> "ABCD" starts earlier
    t_cross = DesignAEgressTextTracker(stop_strings=["BC", "ABCD"])
    d1, s1 = t_cross.advance_delta(1, "xAB")
    d2, s2 = t_cross.advance_delta(2, "CD")
    assert (d1, s1) == ("x", False)
    assert (d2, s2) == ("", True)
    assert t_cross.matched_stop == "ABCD"

    # 5) include_stop_str_in_output=True keeps exact matched stop string
    t_inc = DesignAEgressTextTracker(
        stop_strings=["END", "END_LONG"], include_stop_str_in_output=True
    )
    d_inc, s_inc = t_inc.advance_delta(1, "alphaEND_LONGtail")
    assert s_inc is True
    assert t_inc.matched_stop == "END"
    assert d_inc == "alphaEND"

    # 6) Partial prefix false alarm -> flushed cleanly at EOS
    t_false = DesignAEgressTextTracker(stop_strings=["END_CODE"])
    d_a, s_a = t_false.advance_delta(1, "result END_")
    assert d_a == "result "
    assert s_a is False
    assert t_false.sent_offset == len("result ")
    assert t_false.flush() == "END_"
    assert t_false.flush() == ""

    # 7) Partial prefix diverges mid-stream -> held prefix emitted immediately
    t_div = DesignAEgressTextTracker(stop_strings=["END_CODE"])
    assert t_div.advance_delta(1, "ok END") == ("ok ", False)
    assert t_div.advance_delta(2, "_NOTE") == ("END_NOT", False)
    assert t_div.flush() == "E"


def test_utf8_multibyte_boundaries_double_fffd_and_bounded_window() -> None:
    # 1) Cumulative byte-by-byte decode across 2-byte accented, 3-byte CJK, 4-byte emoji
    sample = "café 서울🔥 테스트🚀 日本語\n오늘도 화이팅! 🚀🔥"
    raw_bytes = sample.encode("utf-8")
    tracker = DesignAEgressTextTracker()
    emitted: list[str] = []
    for pos in range(1, len(raw_bytes) + 1):
        cum = raw_bytes[:pos].decode("utf-8", errors="replace")
        delta, stopped = tracker.advance_token(pos, cum)
        assert stopped is False
        assert "\ufffd" not in delta
        emitted.append(delta)
    emitted.append(tracker.flush())
    assert "".join(emitted) == sample
    assert "\ufffd" not in "".join(emitted)

    # 2) Incremental delta mode with trailing U+FFFD resolved across 2-3 chunks
    t_inc = DesignAEgressTextTracker()
    d1, _ = t_inc.advance_delta(1, "서울\ufffd")
    assert d1 == "서울"
    assert t_inc.has_pending_utf8 is True
    d2, _ = t_inc.advance_delta(2, "\ufffd")
    assert d2 == ""
    assert t_inc.has_pending_utf8 is True
    d3, _ = t_inc.advance_delta(3, "🔥\ufffd")
    assert d3 == "🔥"
    assert t_inc.has_pending_utf8 is True
    d4, _ = t_inc.advance_delta(4, "🚀 café")
    assert d4 == "🚀 café"
    assert t_inc.has_pending_utf8 is False
    assert d1 + d2 + d3 + d4 + t_inc.flush() == "서울🔥🚀 café"

    # 3) Double-U+FFFD chunk ("\ufffd🔥") after held "\ufffd" -> zero U+FFFD leak
    t_dbl = DesignAEgressTextTracker()
    assert t_dbl.advance_delta(1, "hi \ufffd") == ("hi ", False)
    assert t_dbl.advance_delta(2, "\ufffd🔥") == ("🔥", False)
    assert t_dbl.flush() == ""

    t_dbl_chain = DesignAEgressTextTracker()
    assert t_dbl_chain.advance_delta(1, "hi \ufffd") == ("hi ", False)
    assert t_dbl_chain.advance_delta(2, "\ufffd\ufffd") == ("", False)
    assert t_dbl_chain.advance_delta(3, "\ufffd🔥") == ("🔥", False)
    assert t_dbl_chain.flush() == ""

    # 4) Cumulative reconciliation on empty delta_text
    t_cum = DesignAEgressTextTracker()
    assert t_cum.advance_delta(1, "hi \ufffd") == ("hi ", False)
    assert t_cum.advance_delta(2, "", cumulative_text="hi 🚀") == ("🚀", False)
    assert t_cum.advance_delta(3, "") == ("", False)
    assert t_cum.flush() == ""

    # 5) Literal U+FFFD followed by ASCII is preserved losslessly (including double U+FFFD + ASCII)
    t_lit = DesignAEgressTextTracker()
    assert t_lit.advance_delta(1, "bad:\ufffd") == ("bad:", False)
    assert t_lit.advance_delta(2, " ok") == ("\ufffd ok", False)
    assert t_lit.flush() == ""

    t_lit2 = DesignAEgressTextTracker()
    assert t_lit2.advance_delta(1, "bad:\ufffd") == ("bad:", False)
    assert t_lit2.advance_delta(2, "\ufffd ok") == ("\ufffd\ufffd ok", False)
    assert t_lit2.flush() == ""

    # 6) Multi-byte UTF-8 stop string split mid-character
    t_cjk_stop = DesignAEgressTextTracker(stop_strings=["終了"])
    assert t_cjk_stop.advance_delta(1, "答え終") == ("答え", False)
    assert t_cjk_stop.advance_delta(2, "\ufffd") == ("", False)
    assert t_cjk_stop.advance_delta(3, "了あと") == ("", True)
    assert t_cjk_stop.matched_stop == "終了"

    # 7) Bounded O(1) sliding window across 5,000 incremental tokens (both UTF-8-only & stop mode)
    t_long_utf8 = DesignAEgressTextTracker()
    parts_u: list[str] = []
    for i in range(5000):
        d, st = t_long_utf8.advance_delta(i, "ab")
        assert st is False
        parts_u.append(d)
    assert len("".join(parts_u)) == 10000
    assert t_long_utf8.sent_offset == 10000
    assert len(t_long_utf8._buf) <= 32
    # Monotonic guard: shorter cumulative_decoded_text (< sent_offset) must NOT corrupt _buf
    t_mono = DesignAEgressTextTracker()
    for idx in range(20):
        assert t_mono.advance_delta(idx, "ab") == ("ab", False)
    assert t_mono.sent_offset == 40
    assert t_mono.advance_token(21, "x" * 30) == ("", False)
    assert t_mono.advance_delta(22, "YZ") == ("YZ", False)
    assert t_mono.sent_offset == 42

    t_long_stop = DesignAEgressTextTracker(stop_strings=["END_CODE"])
    parts_s: list[str] = []
    for i in range(5000):
        d, st = t_long_stop.advance_delta(i, "xy")
        assert st is False
        parts_s.append(d)
    assert len("".join(parts_s)) == 10000
    assert t_long_stop.sent_offset == 10000
    assert len(t_long_stop._buf) <= 32


def test_newline_parity_filter_and_nonstream_finalization() -> None:
    # 1) </think> -> \n\n -> content with trailing \n (stream vs non-stream exact!)
    pf = SseContentParityFilter(hold_tool_separator_newlines=False)
    pf.on_thinking_closed()
    assert pf.trim_post_think("") == ""
    assert pf.trim_post_think("\n\n") == ""
    c1 = pf.filter_content(pf.trim_post_think("def add(a, b): return a + b\n"))
    pf.on_thinking_closed()
    c2 = pf.filter_content(pf.trim_post_think("\nnext"))
    assert c1 + c2 + pf.finish(has_tool_calls=False) == "def add(a, b): return a + b\n\nnext"

    # 2) Tool-enabled turn with tool_calls (case_03 / case_04 / case_05)
    pf_tc_only = SseContentParityFilter(hold_tool_separator_newlines=True)
    assert pf_tc_only.filter_content("") == ""
    assert pf_tc_only.filter_content("\n\n") == ""
    assert pf_tc_only.finish(has_tool_calls=True) == ""
    assert finalize_nonstream_chat_content("\n\n", raw_text="\n\n", has_tool_calls=True) is None

    pf_tc_prose = SseContentParityFilter(hold_tool_separator_newlines=True)
    pf_tc_prose.on_thinking_closed()
    emitted = pf_tc_prose.filter_content(pf_tc_prose.trim_post_think("\n\nCanary is safer.\n\n"))
    assert emitted == "Canary is safer."
    assert pf_tc_prose.finish(has_tool_calls=True) == ""
    assert (
        finalize_nonstream_chat_content(
            "Canary is safer.",
            raw_text="<think>r</think>\n\nCanary is safer.\n\n",
            has_tool_calls=True,
            had_thinking=True,
        )
        == "Canary is safer."
    )

    # 3) Tool-call turn WITHOUT <think>: leading newlines, trailing horizontal ws, raw <tool_call>
    pf_tc_lead = SseContentParityFilter(hold_tool_separator_newlines=True)
    s_lead = pf_tc_lead.filter_content("\n\nHello\n\n") + pf_tc_lead.finish(has_tool_calls=True)
    ns_lead = finalize_nonstream_chat_content(
        "Hello",
        raw_text="\n\nHello\n\n",
        has_tool_calls=True,
        had_thinking=False,
    )
    assert s_lead == "\n\nHello"
    assert ns_lead == s_lead

    pf_tc_hws = SseContentParityFilter(hold_tool_separator_newlines=True)
    s_hws = pf_tc_hws.filter_content("Hello  \n\n") + pf_tc_hws.finish(has_tool_calls=True)
    ns_hws = finalize_nonstream_chat_content(
        "Hello",
        raw_text="Hello  \n\n",
        has_tool_calls=True,
        had_thinking=False,
    )
    assert s_hws == "Hello  "
    assert ns_hws == s_hws

    ns_raw_tc = finalize_nonstream_chat_content(
        "Hello",
        raw_text="\n\nHello<tool_call>{}</tool_call>",
        has_tool_calls=True,
        had_thinking=False,
    )
    assert ns_raw_tc == "\n\nHello"

    ns_both_tc = finalize_nonstream_chat_content(
        "Hello",
        raw_text="\n\nHello  \n\n",
        has_tool_calls=True,
        had_thinking=False,
    )
    assert ns_both_tc == "\n\nHello  "

    # Trailing horizontal whitespace immediately before raw <tool_call> markup (3 cases)
    tc_markup = '<tool_call>{"name":"get_weather","arguments":{"city":"Boston"}}</tool_call>'
    assert (
        finalize_nonstream_chat_content(
            "Hello",
            raw_text="\n\nHello  " + tc_markup,
            has_tool_calls=True,
            had_thinking=False,
        )
        == "\n\nHello  "
    )
    assert (
        finalize_nonstream_chat_content(
            "Hello",
            raw_text="\n\nHello  \n\n" + tc_markup,
            has_tool_calls=True,
            had_thinking=False,
        )
        == "\n\nHello  "
    )
    assert (
        finalize_nonstream_chat_content(
            "Hello",
            raw_text="<think>r</think>\n\nHello  \n\n" + tc_markup,
            has_tool_calls=True,
            had_thinking=True,
        )
        == "Hello  "
    )
    assert (
        finalize_nonstream_chat_content(
            "Hello",
            raw_text="Hello  ",
            has_tool_calls=True,
            had_thinking=False,
        )
        == "Hello  "
    )

    # 4) Tool-enabled turn WITHOUT tool_calls preserves internal AND trailing newlines (case_06)
    pf_no_tc = SseContentParityFilter(hold_tool_separator_newlines=True)
    p1 = pf_no_tc.filter_content("Header:\n\n")
    p2 = pf_no_tc.filter_content("- Item 1\n")
    p3 = pf_no_tc.finish(has_tool_calls=False)
    assert p1 + p2 + p3 == "Header:\n\n- Item 1\n"
    assert (
        finalize_nonstream_chat_content("Header:\n\n- Item 1\n", has_tool_calls=False)
        == "Header:\n\n- Item 1\n"
    )

    # 5) discard_held_newlines drops buffered separator before mid-stream envelope
    pf_disc = SseContentParityFilter(hold_tool_separator_newlines=True)
    assert pf_disc.filter_content("Calling tool.\n\n") == "Calling tool."
    pf_disc.discard_held_newlines()
    assert pf_disc.finish(has_tool_calls=False) == ""

    # 6) finalize_nonstream_chat_content edge cases: trailing horizontal whitespace + indentation
    assert finalize_nonstream_chat_content("") is None
    assert (
        finalize_nonstream_chat_content(
            "def add(a, b): return a + b",
            raw_text="def add(a, b): return a + b\n",
        )
        == "def add(a, b): return a + b\n"
    )
    assert (
        finalize_nonstream_chat_content(
            "hello",
            raw_text="hello   \n",
            had_thinking=False,
        )
        == "hello   \n"
    )
    assert (
        finalize_nonstream_chat_content(
            "hello",
            raw_text="hello  \t",
            had_thinking=False,
        )
        == "hello  \t"
    )
    assert (
        finalize_nonstream_chat_content(
            "return a + b",
            raw_text="    return a + b  \n",
            had_thinking=False,
        )
        == "    return a + b  \n"
    )
    assert (
        finalize_nonstream_chat_content(
            "def add(a, b): return a + b",
            raw_text="<think>plan</think>\n\ndef add(a, b): return a + b\n",
            has_tool_calls=False,
            had_thinking=True,
        )
        == "def add(a, b): return a + b\n"
    )
    assert (
        finalize_nonstream_chat_content(
            "mid",
            raw_text="<think>a</think>mid<think>b</think>\n",
            has_tool_calls=False,
            had_thinking=True,
        )
        == "mid"
    )


def test_server_py_wires_sse_egress_parity_helpers() -> None:
    """Static AST check (always runs pure-CPU) verifying server.py wiring."""
    source = (REPO_ROOT / "omlx" / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_names = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "finalize_nonstream_chat_content" in called_names
    assert "SseContentParityFilter" in called_names
    assert "DesignAEgressTextTracker" in called_names
    assert "normalize_stop_strings" in called_names


# ============================================================================
# 2. Live omlx/server.py stream=True vs stream=False end-to-end parity helpers
#    (uses _require -> AssertionError; zero ast.Assert inside gated helpers so
#    Gate 4 never sees unexecuted ast.Assert mutants on non-MLX runners!)
# ============================================================================


if _HAS_SERVER:

    class _StubTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) for ch in text]

    class _StubServerEngine(BaseEngine):
        def __init__(
            self,
            *,
            stream_outputs: Sequence[GenerationOutput] = (),
            final_output: GenerationOutput | None = None,
            tok: object = None,
        ) -> None:
            self._stream_outputs = list(stream_outputs)
            self._final_output = final_output
            self._tokenizer = tok

        @property
        def model_name(self) -> str:
            return "deepseek-v41"

        @property
        def model_type(self) -> str:
            return "llm"

        @property
        def tokenizer(self) -> object:
            return self._tokenizer

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def generate(self, *args: object, **kwargs: object) -> GenerationOutput:
            raise NotImplementedError

        async def stream_generate(self, *args, **kwargs):
            if False:
                yield GenerationOutput(text="")
            raise NotImplementedError

        async def chat(self, *args: object, **kwargs: object) -> GenerationOutput:
            _require(self._final_output is not None, "final_output missing")
            if self._final_output is None:
                raise AssertionError("unreachable")
            return self._final_output

        async def stream_chat(self, *args, **kwargs):
            for out in self._stream_outputs:
                yield out

        def count_chat_tokens(self, *args: object, **kwargs: object) -> int:
            return 10

        def get_stats(self) -> dict[str, object]:
            return {}

        def get_cache_stats(self) -> dict[str, object]:
            return {}


def _run_server_stream(
    outputs: Sequence[object],
    *,
    stop: list[str] | None = None,
    tools: list[dict[str, object]] | None = None,
    stop_skips_reasoning: bool = True,
    include_chunk_tokens: bool = False,
    logprobs: bool = False,
    tokenizer: object = None,
) -> tuple[str, str, list[dict[str, object]], str | None, list[dict[str, object]]]:
    gen_outputs = [out for out in outputs if isinstance(out, GenerationOutput)]
    engine = _StubServerEngine(stream_outputs=gen_outputs, tok=tokenizer)
    req = ChatCompletionRequest(
        model="deepseek-v41",
        messages=[Message(role="user", content="test")],
        stream=True,
        logprobs=logprobs,
        stop=stop,
    )

    async def _collect() -> list[str]:
        raw: list[str] = []
        if tools is not None:
            stream_iter = stream_chat_completion(
                engine,
                [{"role": "user", "content": "test"}],
                req,
                response_id="chatcmpl-parity",
                include_chunk_tokens=include_chunk_tokens,
                stop_skips_reasoning=stop_skips_reasoning,
                tools=tools,
            )
        else:
            stream_iter = stream_chat_completion(
                engine,
                [{"role": "user", "content": "test"}],
                req,
                response_id="chatcmpl-parity",
                include_chunk_tokens=include_chunk_tokens,
                stop_skips_reasoning=stop_skips_reasoning,
            )
        async for ev in stream_iter:
            raw.append(ev)
        return raw

    raw_events = asyncio.run(_collect())
    events = _parse_sse_events(raw_events)
    content, reasoning, tcs, fr = _collect_stream_fields(events)
    return content, reasoning, tcs, fr, events


def _run_server_nonstream(
    monkeypatch: pytest.MonkeyPatch,
    final_output: object,
    *,
    stop: list[str] | None = None,
    tools: list[dict[str, object]] | None = None,
    tokenizer: object = None,
) -> dict[str, object]:
    _require(isinstance(final_output, GenerationOutput), "expected GenerationOutput")
    if not isinstance(final_output, GenerationOutput):
        raise AssertionError("unreachable")
    tok = tokenizer if tokenizer is not None else _StubTokenizer()
    fake_eng = _StubServerEngine(final_output=final_output, tok=tok)

    class _FakePool:
        def __init__(self, eng: BaseEngine) -> None:
            self._eng = eng

        def resolve_model_id(
            self,
            model_id: str,
            settings_manager: object = None,
            tier_aliases: object = None,
        ) -> str:
            return model_id

        async def get_engine(
            self, model_id: str, _lease: bool = False, runtime_settings: object = None
        ) -> BaseEngine:
            return self._eng

        async def release_engine(self, model_id: str) -> None:
            return None

        def get_available_models(self) -> list[str]:
            return ["deepseek-v41"]

        def get_model_info(self, model_id: str) -> dict[str, object] | None:
            return None

        def get_entry(self, model_id: str) -> object | None:
            return None

    fake_pool = _FakePool(fake_eng)
    monkeypatch.setattr(omlx_server_mod._server_state, "engine_pool", fake_pool)
    payload: dict[str, object] = {
        "model": "deepseek-v41",
        "messages": [{"role": "user", "content": "test"}],
        "stream": False,
    }
    if stop is not None:
        payload["stop"] = stop
    if tools is not None:
        payload["tools"] = tools
    client = TestClient(omlx_app)
    resp = client.post("/v1/chat/completions", json=payload)
    _require(resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}")
    return _as_dict(resp.json())


def _extract_nonstream_message(body: dict[str, object]) -> dict[str, object]:
    choice0 = _as_dict(_as_list(body["choices"])[0])
    return _as_dict(choice0["message"])


def _event_indices_with_delta_key(
    events: list[dict[str, object]], key: str
) -> list[int]:
    indices: list[int] = []
    for idx, payload in enumerate(events):
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = _as_dict(choices[0])
        delta = choice.get("delta")
        if isinstance(delta, dict) and key in delta:
            indices.append(idx)
    return indices


def _verify_server_live_newline_stop_and_think_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) case_07: stop=["END_CODE"] split across 3 chunks + trailing \n exact parity!
    stream_outs = [
        GenerationOutput(
            text="def add(a, b): return a + b\nEN",
            new_text="def add(a, b): return a + b\nEN",
            completion_tokens=6,
            prompt_tokens=10,
            finished=False,
        ),
        GenerationOutput(
            text="def add(a, b): return a + b\nEND_CO",
            new_text="D_CO",
            completion_tokens=8,
            prompt_tokens=10,
            finished=False,
        ),
        GenerationOutput(
            text="def add(a, b): return a + b\nEND_CODE\nextra",
            new_text="DE\nextra",
            completion_tokens=10,
            prompt_tokens=10,
            finished=True,
            finish_reason="stop",
        ),
    ]
    s_content, s_reas, s_tcs, s_fr, _ = _run_server_stream(
        stream_outs, stop=["END_CODE"], stop_skips_reasoning=True
    )
    ns_body = _run_server_nonstream(
        monkeypatch,
        GenerationOutput(
            text="def add(a, b): return a + b\n",
            completion_tokens=10,
            prompt_tokens=10,
            finished=True,
            finish_reason="stop",
        ),
        stop=["END_CODE"],
    )
    ns_msg = _extract_nonstream_message(ns_body)
    _require(s_content == "def add(a, b): return a + b\n", f"got {s_content!r}")
    _require(ns_msg["content"] == s_content, f"nonstream={ns_msg['content']!r} != {s_content!r}")
    _require(s_reas == "" and s_tcs == [] and s_fr == "stop", "unexpected metadata")

    # 2) </think>\n\n -> content\n parity (stream == nonstream byte-identical!)
    think_outs = [
        GenerationOutput(
            text="<think>plan\n</think>\n\n",
            new_text="<think>plan\n</think>\n\n",
            completion_tokens=4,
            prompt_tokens=8,
            finished=False,
        ),
        GenerationOutput(
            text="<think>plan\n</think>\n\n452  \n",
            new_text="452  \n",
            completion_tokens=6,
            prompt_tokens=8,
            finished=True,
            finish_reason="stop",
        ),
    ]
    st_c, st_r, _, st_fr, _ = _run_server_stream(think_outs)
    ns_think = _run_server_nonstream(
        monkeypatch,
        GenerationOutput(
            text="<think>plan\n</think>\n\n452  \n",
            completion_tokens=6,
            prompt_tokens=8,
            finished=True,
            finish_reason="stop",
        ),
    )
    _require(st_c == "452  \n", f"got {st_c!r}")
    _require(_extract_nonstream_message(ns_think)["content"] == st_c, "think+ws mismatch")
    _require(st_r.strip() == "plan" and st_fr == "stop", "think metadata mismatch")

    # 3) Partial stop-string false alarm flushed cleanly at EOS (stop_skips_reasoning=True & False)
    false_outs = [
        GenerationOutput(
            text="hello EN",
            new_text="hello EN",
            completion_tokens=2,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    sc_true, _, _, _, _ = _run_server_stream(
        false_outs, stop=["END_CODE"], stop_skips_reasoning=True
    )
    _require(sc_true == "hello EN", f"got {sc_true!r}")

    # 4) flushed_raw routed through reasoning_utf8_tracker + </think> flush + parity_filter
    raw_false_outs = [
        GenerationOutput(
            text="<think>ok\ufffd</think>\n\nhi EN",
            new_text="<think>ok\ufffd</think>\n\nhi EN",
            completion_tokens=4,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    sc_raw, sr_raw, _, _, raw_ev = _run_server_stream(
        raw_false_outs, stop=["END_CODE"], stop_skips_reasoning=False
    )
    _require(sr_raw == "ok\ufffd", f"got sr_raw={sr_raw!r}")
    _require(sc_raw == "hi EN", f"got sc_raw={sc_raw!r}")
    # Chronology check: reasoning U+FFFD emitted BEFORE post-</think> content!
    r_indices = _event_indices_with_delta_key(raw_ev, "reasoning_content")
    c_indices = _event_indices_with_delta_key(raw_ev, "content")
    _require(bool(r_indices) and bool(c_indices) and max(r_indices) < min(c_indices), "reasoning emitted after content")

    # 5) Raw stop (stop_skips_reasoning=False) flushing reasoning + </think> in flushed_raw
    raw_think_flush = [
        GenerationOutput(
            text="<think>ok\ufffd</think>E",
            new_text="<think>ok\ufffd</think>E",
            completion_tokens=2,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    sc_rf, sr_rf, _, _, _ = _run_server_stream(
        raw_think_flush, stop=["END"], stop_skips_reasoning=False
    )
    _require(sr_rf == "ok\ufffd" and sc_rf == "E", f"got ({sr_rf!r}, {sc_rf!r})")

    raw_think_in_r = [
        GenerationOutput(
            text="<think>r\ufffdE",
            new_text="<think>r\ufffdE",
            completion_tokens=2,
            prompt_tokens=4,
            finished=True,
            finish_reason="length",
        )
    ]
    _, sr_tf, _, _, _ = _run_server_stream(
        raw_think_in_r, stop=["END"], stop_skips_reasoning=False
    )
    _require(sr_tf == "r\ufffdE", f"got {sr_tf!r}")

    # 6) Unclosed <think> recovered as content in thinking_parser.finish() + stop hit inside finish()
    unclosed_rec = [
        GenerationOutput(
            text="<think>recovered answer END tail",
            new_text="<think>recovered answer END tail",
            completion_tokens=3,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    rec_c, _, _, rec_fr, _ = _run_server_stream(unclosed_rec, stop=["END"])
    _require(rec_c == "recovered answer ", f"got {rec_c!r}")
    _require(rec_fr == "stop", f"got {rec_fr!r}")

    # 7) Chronology on </think> closing with pending literal U+FFFD in default mode
    close_utf8 = [
        GenerationOutput(
            text="<think>ok\ufffd</think>after",
            new_text="<think>ok\ufffd</think>after",
            completion_tokens=3,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    cu_c, cu_r, _, _, cu_ev = _run_server_stream(close_utf8)
    _require(cu_r == "ok\ufffd" and cu_c == "after", f"got ({cu_r!r}, {cu_c!r})")
    cu_r_idx = _event_indices_with_delta_key(cu_ev, "reasoning_content")
    cu_c_idx = _event_indices_with_delta_key(cu_ev, "content")
    _require(max(cu_r_idx) < min(cu_c_idx), "reasoning flushed after content on </think>")

    # 8) cum_for_content must NOT leak thinking_parser._buffer when egress_tracker has pending U+FFFD
    buf_outs = [
        GenerationOutput(
            text="서울\ufffd",
            new_text="서울\ufffd",
            completion_tokens=1,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="서울\ufffd<thi",
            new_text="<thi",
            completion_tokens=2,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="서울\ufffd<think>r</think>🔥",
            new_text="nk>r</think>🔥",
            completion_tokens=4,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        ),
    ]
    buf_c, buf_r, _, _, _ = _run_server_stream(buf_outs)
    _require(buf_r == "r", f"got buf_r={buf_r!r}")
    _require(buf_c == "서울🔥" and "<thi" not in buf_c, f"got buf_c={buf_c!r}")

    # 9) FIXABLE-1: cum_for_content must NOT leak "\ufffd<think>" when entering <think> or <think>\ufffd
    enter_think_a = [
        GenerationOutput(
            text="서울\ufffd",
            new_text="서울\ufffd",
            completion_tokens=1,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="서울\ufffd<think>",
            new_text="<think>",
            completion_tokens=2,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="서울\ufffd<think>r</think>🔥",
            new_text="r</think>🔥",
            completion_tokens=4,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        ),
    ]
    et_ca, et_ra, _, _, _ = _run_server_stream(enter_think_a)
    _require(et_ra == "r" and et_ca == "서울🔥" and "<think>" not in et_ca, f"got ({et_ra!r}, {et_ca!r})")

    enter_think_b = [
        GenerationOutput(
            text="서울\ufffd",
            new_text="서울\ufffd",
            completion_tokens=1,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="서울\ufffd<think>\ufffd",
            new_text="<think>\ufffd",
            completion_tokens=2,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="서울\ufffd<think>한</think>🔥",
            new_text="한</think>🔥",
            completion_tokens=4,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        ),
    ]
    et_cb, et_rb, _, _, _ = _run_server_stream(enter_think_b)
    _require(et_rb == "한" and et_cb == "서울🔥" and "<think>" not in et_cb, f"got ({et_rb!r}, {et_cb!r})")

    # 10) FIXABLE-2: Two-<think> stream with split UTF-8 inside reopened <think> must NOT flush \ufffd early
    two_think_outs = [
        GenerationOutput(
            text="<think>first</think>mid<think>서울\ufffd",
            new_text="<think>first</think>mid<think>서울\ufffd",
            completion_tokens=4,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="<think>first</think>mid<think>서울🔥</think>end",
            new_text="🔥</think>end",
            completion_tokens=6,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        ),
    ]
    tt_c, tt_r, _, _, _ = _run_server_stream(two_think_outs)
    _require(tt_r == "first서울🔥" and "\ufffd" not in tt_r, f"got tt_r={tt_r!r}")
    _require(tt_c == "midend", f"got tt_c={tt_c!r}")

    # 10b) Close + reopen in same chunk trims post-</think> \n\n while still holding reasoning \ufffd
    two_think_nl_a = [
        GenerationOutput(
            text="<think>first</think>\n\nmid<think>서울\ufffd",
            new_text="<think>first</think>\n\nmid<think>서울\ufffd",
            completion_tokens=4,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="<think>first</think>\n\nmid<think>서울🔥</think>end",
            new_text="🔥</think>end",
            completion_tokens=6,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        ),
    ]
    tta_c, tta_r, _, _, _ = _run_server_stream(two_think_nl_a)
    _require(tta_r == "first서울🔥" and "\ufffd" not in tta_r, f"got tta_r={tta_r!r}")
    _require(tta_c == "midend", f"got tta_c={tta_c!r}")

    two_think_nl_b = [
        GenerationOutput(
            text="<think>first</think>\n\n<think>서울\ufffd",
            new_text="<think>first</think>\n\n<think>서울\ufffd",
            completion_tokens=4,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="<think>first</think>\n\n<think>서울🔥</think>\n\nend",
            new_text="🔥</think>\n\nend",
            completion_tokens=6,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        ),
    ]
    ttb_c, ttb_r, _, _, _ = _run_server_stream(two_think_nl_b)
    _require(ttb_r == "first서울🔥" and "\ufffd" not in ttb_r, f"got ttb_r={ttb_r!r}")
    _require(ttb_c == "end", f"got ttb_c={ttb_c!r}")

    # 10c) use_raw_egress EOF flush with </think>\n\n<think>r trims post-</think> \n\n cleanly
    raw_reopen_eof = [
        GenerationOutput(
            text="<think>first</think>\n\n<think>r",
            new_text="<think>first</think>\n\n<think>r",
            completion_tokens=4,
            prompt_tokens=4,
            finished=True,
            finish_reason="length",
        )
    ]
    rre_c, rre_r, _, _, _ = _run_server_stream(
        raw_reopen_eof,
        stop=["</think>\n\n<think>rX"],
        stop_skips_reasoning=False,
    )
    _require(rre_r == "firstr" and rre_c == "", f"got ({rre_r!r}, {rre_c!r})")

    # 11) FIXABLE-3: use_raw_egress=True + egress_stopped=True flushes pre-stop partial tag & reasoning \ufffd
    raw_stop_partial_tag = [
        GenerationOutput(
            text="if a <tEND",
            new_text="if a <tEND",
            completion_tokens=3,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    rs_c, rs_r, _, rs_fr, _ = _run_server_stream(
        raw_stop_partial_tag, stop=["END"], stop_skips_reasoning=False
    )
    _require(rs_c == "if a <t" and rs_r == "" and rs_fr == "stop", f"got ({rs_c!r}, {rs_r!r}, {rs_fr!r})")

    raw_stop_reas_utf8 = [
        GenerationOutput(
            text="<think>a\ufffdEND",
            new_text="<think>a\ufffdEND",
            completion_tokens=3,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    ru_sc, ru_sr, _, ru_sfr, _ = _run_server_stream(
        raw_stop_reas_utf8, stop=["END"], stop_skips_reasoning=False
    )
    _require(ru_sr == "a\ufffd" and ru_sc == "" and ru_sfr == "stop", f"got ({ru_sc!r}, {ru_sr!r}, {ru_sfr!r})")

    raw_stop_reas_tag = [
        GenerationOutput(
            text="<think>a</thiEND",
            new_text="<think>a</thiEND",
            completion_tokens=3,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    rt_sc, rt_sr, _, rt_sfr, _ = _run_server_stream(
        raw_stop_reas_tag, stop=["END"], stop_skips_reasoning=False
    )
    _require(rt_sr == "a</thi" and rt_sc == "" and rt_sfr == "stop", f"got ({rt_sc!r}, {rt_sr!r}, {rt_sfr!r})")


def _verify_server_live_utf8_and_tool_call_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Multi-byte UTF-8 without stop (cumulative empty new_text resolution + incremental)
    utf8_outs = [
        GenerationOutput(
            text="서울\ufffd",
            new_text="서울\ufffd",
            completion_tokens=1,
            prompt_tokens=5,
            finished=False,
        ),
        GenerationOutput(
            text="서울🔥",
            new_text="",
            completion_tokens=2,
            prompt_tokens=5,
            finished=False,
        ),
        GenerationOutput(
            text="서울🔥 테스트🚀",
            new_text=" 테스트\ufffd",
            completion_tokens=3,
            prompt_tokens=5,
            finished=False,
        ),
        GenerationOutput(
            text="서울🔥 테스트🚀",
            new_text="🚀",
            completion_tokens=4,
            prompt_tokens=5,
            finished=True,
            finish_reason="stop",
        ),
    ]
    u_c, _, _, u_fr, _ = _run_server_stream(utf8_outs)
    _require(u_c == "서울🔥 테스트🚀" and "\ufffd" not in u_c and u_fr == "stop", f"got {u_c!r}")

    # 2) Multi-byte UTF-8 split inside <think>...</think>
    think_utf8_outs = [
        GenerationOutput(
            text="<think>한\ufffd",
            new_text="<think>한\ufffd",
            completion_tokens=1,
            prompt_tokens=5,
            finished=False,
        ),
        GenerationOutput(
            text="<think>한글</think>답\ufffd",
            new_text="글</think>답\ufffd",
            completion_tokens=3,
            prompt_tokens=5,
            finished=False,
        ),
        GenerationOutput(
            text="<think>한글</think>답🔥",
            new_text="🔥",
            completion_tokens=4,
            prompt_tokens=5,
            finished=True,
            finish_reason="stop",
        ),
    ]
    tu_c, tu_r, _, _, _ = _run_server_stream(think_utf8_outs)
    _require(tu_r == "한글" and tu_c == "답🔥" and "\ufffd" not in tu_r + tu_c, "think utf8 failed")

    # 3) Truncated partial close tag in thinking_parser.finish()
    unclosed_think = [
        GenerationOutput(
            text="<think>hi</thi",
            new_text="<think>hi</thi",
            completion_tokens=2,
            prompt_tokens=4,
            finished=True,
            finish_reason="length",
        )
    ]
    _, ur_r, _, _, _ = _run_server_stream(unclosed_think)
    _require(ur_r == "hi</thi", f"got {ur_r!r}")

    # 4) case_03 & case_05: DSML separator \n\n dropped before structured tool calls
    weather_tools: list[dict[str, object]] = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    tc_only_outs = [
        GenerationOutput(
            text="\n\n",
            new_text="\n\n",
            completion_tokens=1,
            prompt_tokens=10,
            finished=False,
        ),
        GenerationOutput(
            text="\n\n",
            new_text="",
            completion_tokens=4,
            prompt_tokens=10,
            finished=True,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_1", "name": "get_weather", "arguments": '{"city": "Boston"}'}
            ],
        ),
    ]
    tc_c, _, tc_list, tc_fr, tc_ev = _run_server_stream(
        tc_only_outs, tools=weather_tools, include_chunk_tokens=True
    )
    ns_tc = _run_server_nonstream(
        monkeypatch,
        GenerationOutput(
            text="\n\n",
            completion_tokens=4,
            prompt_tokens=10,
            finished=True,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_1", "name": "get_weather", "arguments": '{"city": "Boston"}'}
            ],
        ),
        tools=weather_tools,
    )
    _require(tc_c == "" and _extract_nonstream_message(ns_tc).get("content") is None, "case_03 failed")
    _require(len(tc_list) == 1 and _as_dict(tc_list[0]["function"])["name"] == "get_weather", "tc mismatch")
    _require(tc_fr == "tool_calls", f"got {tc_fr!r}")
    _require(sum(_as_int(p["x_omlx_tokens"]) for p in tc_ev if "x_omlx_tokens" in p) == 4, "token sum mismatch")

    # 5) Leading \n\n before prose + tool call (no <think>) -> stream == nonstream == "\n\nHello"
    lead_tc_outs = [
        GenerationOutput(
            text="\n\nHello\n\n",
            new_text="\n\nHello\n\n",
            completion_tokens=3,
            prompt_tokens=10,
            finished=False,
        ),
        GenerationOutput(
            text="\n\nHello\n\n",
            new_text="",
            completion_tokens=6,
            prompt_tokens=10,
            finished=True,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_lead", "name": "get_weather", "arguments": '{"city": "NYC"}'}
            ],
        ),
    ]
    lt_c, _, lt_tcs, _, _ = _run_server_stream(lead_tc_outs, tools=weather_tools)
    ns_lt = _run_server_nonstream(
        monkeypatch,
        GenerationOutput(
            text="\n\nHello\n\n",
            completion_tokens=6,
            prompt_tokens=10,
            finished=True,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_lead", "name": "get_weather", "arguments": '{"city": "NYC"}'}
            ],
        ),
        tools=weather_tools,
    )
    _require(lt_c == "\n\nHello" and len(lt_tcs) == 1, f"got lt_c={lt_c!r}")
    _require(_extract_nonstream_message(ns_lt)["content"] == lt_c, "leading nl + tool mismatch")

    # 5b) Trailing horizontal whitespace before raw <tool_call> markup: stream == nonstream on all 3 cases!
    raw_tc_xml = '<tool_call>{"name":"get_weather","arguments":{"city":"Boston"}}</tool_call>'
    for raw_case, expected_content in (
        ("\n\nHello  " + raw_tc_xml, "\n\nHello  "),
        ("\n\nHello  \n\n" + raw_tc_xml, "\n\nHello  "),
        ("<think>r</think>\n\nHello  \n\n" + raw_tc_xml, "Hello  "),
    ):
        case_s, _, case_tcs, case_fr, _ = _run_server_stream(
            [
                GenerationOutput(
                    text=raw_case,
                    new_text=raw_case,
                    completion_tokens=6,
                    prompt_tokens=10,
                    finished=True,
                    finish_reason="stop",
                )
            ],
            tools=weather_tools,
        )
        case_ns = _run_server_nonstream(
            monkeypatch,
            GenerationOutput(
                text=raw_case,
                completion_tokens=6,
                prompt_tokens=10,
                finished=True,
                finish_reason="stop",
            ),
            tools=weather_tools,
        )
        ns_content = _extract_nonstream_message(case_ns)["content"]
        _require(
            case_s == expected_content and ns_content == case_s,
            f"raw <tool_call> hws parity mismatch: stream={case_s!r} nonstream={ns_content!r} expected={expected_content!r}",
        )
        _require(len(case_tcs) == 1 and case_fr == "tool_calls", f"expected tool call for {raw_case!r}")

    # 6) case_05: <think> + prose + \n\n + tool_calls -> byte-identical parity!
    think_tc_outs = [
        GenerationOutput(
            text="<think>choose canary</think>Canary is safer.\n\n",
            new_text="<think>choose canary</think>Canary is safer.\n\n",
            completion_tokens=5,
            prompt_tokens=10,
            finished=False,
        ),
        GenerationOutput(
            text="<think>choose canary</think>Canary is safer.\n\n",
            new_text="",
            completion_tokens=8,
            prompt_tokens=10,
            finished=True,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_2", "name": "get_weather", "arguments": '{"city": "Tokyo"}'}
            ],
        ),
    ]
    c5_s, r5_s, t5_s, fr5_s, _ = _run_server_stream(think_tc_outs, tools=weather_tools)
    ns_c5 = _run_server_nonstream(
        monkeypatch,
        GenerationOutput(
            text="<think>choose canary</think>Canary is safer.\n\n",
            completion_tokens=8,
            prompt_tokens=10,
            finished=True,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_2", "name": "get_weather", "arguments": '{"city": "Tokyo"}'}
            ],
        ),
        tools=weather_tools,
    )
    _require(c5_s == "Canary is safer." and _extract_nonstream_message(ns_c5)["content"] == c5_s, "case_05 mismatch")
    _require(r5_s == "choose canary" and len(t5_s) == 1 and fr5_s == "tool_calls", "case_05 meta mismatch")

    # 7) case_06 + trailing \n with tools present & NO tool call -> trailing \n flushed!
    no_tc_outs = [
        GenerationOutput(
            text="Weather:\n\n",
            new_text="Weather:\n\n",
            completion_tokens=2,
            prompt_tokens=10,
            finished=False,
            logprobs=[
                TokenLogprob(token_id=1, text="Weather:", token_bytes=[87], logprob=-0.1)
            ],
        ),
        GenerationOutput(
            text="Weather:\n\n- Boston\n",
            new_text="- Boston\n",
            completion_tokens=4,
            prompt_tokens=10,
            finished=True,
            finish_reason="stop",
        ),
    ]
    c6_s, _, t6_s, fr6_s, _ = _run_server_stream(
        no_tc_outs, tools=weather_tools, logprobs=True
    )
    _require(c6_s == "Weather:\n\n- Boston\n" and t6_s == [] and fr6_s == "stop", "case_06 failed")

    # 8) Post-stop suppression: stop=["END"] before raw <tool_call> AND structured tool_calls MUST NOT leak!
    post_stop_tc_outs = [
        GenerationOutput(
            text='Answer\nEND<tool_call>{"name":"get_weather","arguments":{"city":"Boston"}}</tool_call>',
            new_text='Answer\nEND<tool_call>{"name":"get_weather","arguments":{"city":"Boston"}}</tool_call>',
            completion_tokens=5,
            prompt_tokens=8,
            finished=True,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_post", "name": "get_weather", "arguments": '{"city": "Boston"}'}
            ],
        )
    ]
    ps_c, _, ps_tcs, ps_fr, _ = _run_server_stream(
        post_stop_tc_outs, tools=weather_tools, stop=["END"]
    )
    _require(ps_c == "Answer\n", f"expected pre-stop newline preserved, got {ps_c!r}")
    _require(ps_tcs == [], f"post-stop tool_calls leaked: {ps_tcs!r}")
    _require(ps_fr == "stop", f"expected finish_reason='stop', got {ps_fr!r}")

    # 9) Raw stop + tools + partial tool_filter suffix after stop MUST NOT leak on finish()
    tool_stop_raw_tc = [
        GenerationOutput(
            text="Answer E",
            new_text="Answer E",
            completion_tokens=2,
            prompt_tokens=8,
            finished=False,
        ),
        GenerationOutput(
            text='Answer END<tool_call>{"name":"get_weather","arguments":{"city":"LA"}}</tool_call>',
            new_text='ND<tool_call>{"name":"get_weather","arguments":{"city":"LA"}}</tool_call>',
            completion_tokens=5,
            prompt_tokens=8,
            finished=True,
            finish_reason="stop",
        ),
    ]
    ts_c, _, ts_tcs, ts_fr, _ = _run_server_stream(
        tool_stop_raw_tc, tools=weather_tools, stop=["END"]
    )
    _require(ts_c == "Answer " and ts_tcs == [] and ts_fr == "stop", f"post-stop raw tc leaked: {ts_c!r} {ts_tcs!r}")

    # 10) Unresolved trailing U+FFFD in reasoning channel + tool_filter.finish() partial suffix
    eos_r_utf8 = [
        GenerationOutput(
            text="<think>ok\ufffd</think>val [",
            new_text="<think>ok\ufffd</think>val [",
            completion_tokens=3,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        )
    ]
    er_c, er_r, _, _, _ = _run_server_stream(eos_r_utf8, tools=weather_tools)
    _require(er_r == "ok\ufffd" and er_c == "val [", f"got ({er_r!r}, {er_c!r})")

    # 11) Raw stop + pending UTF-8 resolved on empty new_text
    raw_utf8_outs = [
        GenerationOutput(
            text="hi \ufffd",
            new_text="hi \ufffd",
            completion_tokens=1,
            prompt_tokens=4,
            finished=False,
        ),
        GenerationOutput(
            text="hi 🚀END",
            new_text="",
            completion_tokens=2,
            prompt_tokens=4,
            finished=True,
            finish_reason="stop",
        ),
    ]
    ru_c, _, _, ru_fr, _ = _run_server_stream(
        raw_utf8_outs, stop=["END"], stop_skips_reasoning=False
    )
    _require(ru_c == "hi 🚀" and ru_fr == "stop", f"got {ru_c!r} {ru_fr!r}")


def test_optional_live_server_parity_if_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Always runs pure-CPU parity assert; also exercises live server when MLX/FastAPI are present."""
    assert (
        finalize_nonstream_chat_content(
            "def add(a, b): return a + b",
            raw_text="def add(a, b): return a + b\n",
        )
        == "def add(a, b): return a + b\n"
    )
    if _HAS_SERVER:
        _verify_server_live_newline_stop_and_think_parity(monkeypatch)
        _verify_server_live_utf8_and_tool_call_parity(monkeypatch)
