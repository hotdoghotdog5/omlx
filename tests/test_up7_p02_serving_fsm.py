# SPDX-License-Identifier: Apache-2.0
"""Comprehensive pure-CPU verification suite for Pillar UP7-P2 (omlx_serving_fsm).

Covers:
- FlatVocabTable (ByteLevel, added_tokens, 0xFFFF overflow, id=191 NUL fix,
  kTokLeadingSpace / kTokSingleSpace, invalid-UTF-8 standalone flags)
- Utf8StreamFsm (CPython 3.12 incremental decoder parity, multi-byte splits)
- StopAC256 (ascii65, all256, CJK >64B, 70K-node u32 promotion, empty stops,
  L1D footprint <= 64 KiB, 5,000-case adversarial oracle fuzz)
- Complete b7b5f2b3 ServingFsmEngine (all 4 wire protocols, DsmlThinkStage,
  ThinkingStage + Hy3, start_in_thinking, leading_only, ToolFilterStage,
  SseParityFsm, JSON-escaped sse_prefix, I11 pending_tokens, trim_opening_space,
  stop_mode unification, invalid_tool_call re-scan)
- DSML parser + strict RFC-8259 validator + lazy Python json.loads fallback
- Zero-snprintf top_logprobs=20 serializer (exact OpenAI schema, -inf handling,
  invalid-UTF-8 token vs raw bytes, f32/f64 parity)
- nanobind 3.1.0 safety fuzzing (bounds, -1 sentinel, lone surrogate #1455 guard)
- Zipfian V=129,280 B=32, R=6 latency gates:
    non-logprobs: p50 <= 20 us, p99 <= 30 us
    top_logprobs=20: p50 <= 165 us, p99 <= 250 us
- Pure-Python bytearray DSML fallback, ThinkingParser fast-scan, extract_thinking,
  server.py AST contracts (/v1/completions finally _aclose, stop_mode, record_token_ids=False)
- Z3 formal proof 06_stopac_earliest_match.smt2 (O1..O9)
"""
from __future__ import annotations

import ast
import codecs
import json
import math
import shutil
import struct
import subprocess
import time
from pathlib import Path

import pytest

from omlx.api.thinking import ThinkingParser, extract_thinking
from omlx.patches.deepseek_v41.output_parser import DeepSeekV41OutputParserSession
from omlx.sse_egress import (
    DesignAEgressTextTracker,
    PrebuiltSseChunkFormatter,
    build_flat_vocab_from_tokenizer_json,
    create_native_serving_fsm_engine,
    format_choice_logprobs_json_native,
    get_native_serving_fsm,
    get_or_build_cached_flat_vocab,
    native_parse_dsml_calls,
    native_validate_rfc8259_json,
    sanitize_error_ascii,
)

try:
    import numpy as np
except ImportError:
    np = None

REPO_ROOT = Path(__file__).resolve().parents[1]
DSV41_TOKENIZER_JSON = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp/tokenizer.json"
)
_FSM = get_native_serving_fsm()


def _stop_oracle(
    stops: list[str], text: bytes, include_stop: bool
) -> tuple[bool, bytes, int]:
    found = False
    bs = 0
    bl = 0
    bid = -1
    for idx, pat_s in enumerate(stops):
        if not pat_s:
            continue
        pat = pat_s.encode("utf-8")
        p = text.find(pat)
        if p != -1 and (not found or p < bs or (p == bs and len(pat) < bl)):
            found = True
            bs = p
            bl = len(pat)
            bid = idx
    if not found:
        return False, text, -1
    cut = bs + (bl if include_stop else 0)
    return True, text[:cut], bid


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = int((p / 100.0) * (len(s) - 1))
    return s[idx]


def test_pure_python_output_parser_bytearray_and_thinking_fastscan() -> None:
    class _CharTok:
        def decode(self, tids: list[int]) -> str:
            return "".join(chr(t) for t in tids)

    tok = _CharTok()

    # 1) Valid DSML tool call across split chunks
    payload = (
        'Intro <｜DSML｜ calls>\n'
        '<｜DSML｜ invoke name="write_file">\n'
        '<｜DSML｜ parameter name="path" string="true">/work/a.py</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="n" string="false">42</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
        '</｜DSML｜ calls>'
    )
    sess = DeepSeekV41OutputParserSession(tok)
    out = []
    for ch in payload:
        r = sess.process_token(ord(ch))
        out.append(r.stream_text)
        if r.is_stop:
            assert r.record_token is True
            break
    fin = sess.finalize()
    assert "".join(out) + fin.stream_text == "Intro "
    assert fin.finish_reason == "tool_calls"
    assert len(fin.tool_calls) == 1
    assert fin.tool_calls[0]["name"] == "write_file"
    assert json.loads(fin.tool_calls[0]["arguments"]) == {"path": "/work/a.py", "n": 42}

    # 2) Stopped session returns record_token=False
    post = sess.process_token(ord("X"))
    assert post.is_stop is True
    assert post.record_token is False

    # 3) Invalid DSML envelope returned as visible text (does not terminate turn)
    bad_sess = DeepSeekV41OutputParserSession(tok)
    bad = "<｜DSML｜ calls>\nbroken\n</｜DSML｜ calls>after"
    bad_out = "".join(bad_sess.process_token(ord(c)).stream_text for c in bad)
    bad_fin = bad_sess.finalize()
    assert bad_out + bad_fin.stream_text == bad
    assert bad_fin.finish_reason is None
    assert bad_fin.tool_calls == []

    # 4) EOS without outer close parses invoke; length stop keeps raw text
    eos_sess = DeepSeekV41OutputParserSession(tok)
    eos_sess.notify_finish_reason("stop")
    unclosed = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="ping">\n'
        '<｜DSML｜ parameter name="ok" string="false">true</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>'
    )
    for c in unclosed:
        eos_sess.process_token(ord(c))
    eos_fin = eos_sess.finalize()
    assert eos_fin.finish_reason == "tool_calls"
    assert len(eos_fin.tool_calls) == 1

    len_sess = DeepSeekV41OutputParserSession(tok)
    len_sess.notify_finish_reason("length")
    for c in unclosed:
        len_sess.process_token(ord(c))
    len_fin = len_sess.finalize()
    assert len_fin.finish_reason is None
    assert len_fin.stream_text == unclosed

    # 5) Single-pass O(N) extract_thinking & ThinkingParser fast-scan parity
    assert extract_thinking("<think>r1</think>a<think>r2</think>b") == ("r1\nr2", "ab")
    assert extract_thinking("<think>open", truncated=True) == ("open", "")
    assert extract_thinking("<think>open", truncated=False) == ("", "open")
    tp = ThinkingParser(leading_only=True)
    t1, c1 = tp.feed("   <think:opensource>reason</think:opensource>ans <think>lit</think>")
    t2, c2 = tp.finish()
    assert t1 + t2 == "reason"
    assert c1 + c2 == "   ans <think>lit</think>"


def test_server_and_ci_contracts_ast_and_z3() -> None:
    server_src = (REPO_ROOT / "omlx" / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(server_src)

    # 1) /v1/completions stream finally: await _aclose_async_iterator(outputs)
    assert "await _aclose_async_iterator(outputs)" in server_src
    # 2) Unified stop_mode (no has_tools split-brain) + record_token_ids=False
    assert "use_raw_egress = bool(stop_list and not stop_skips_reasoning)" in server_src
    assert "stop_list and not has_tools and not stop_skips_reasoning" not in server_src
    assert "record_token_ids=False" in server_src
    assert 'chat_kwargs.setdefault("stop_skips_reasoning", True)' in server_src

    # 3) All 4 AST-checked helper names stay wired in omlx/server.py
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for name in (
        "finalize_nonstream_chat_content",
        "SseContentParityFilter",
        "DesignAEgressTextTracker",
        "normalize_stop_strings",
        "create_native_serving_fsm_engine",
        "format_choice_logprobs_json_native",
    ):
        assert name in called

    # 4) DesignAEgressTextTracker record_token_ids=False leaves history empty
    tr = DesignAEgressTextTracker(stop_strings=["END"], record_token_ids=False)
    d, st = tr.advance_delta(99, "hello END")
    assert d == "hello " and st is True
    assert tr.accepted_token_ids == []

    # 4b) UnicodeEncodeError guard on lone-surrogate window falls back to _find_stop_python
    tr_surr = DesignAEgressTextTracker(
        stop_strings=["S1", "S2", "S3", "END"],
        record_token_ids=False,
    )
    ds, ss = tr_surr.advance_delta(1, "ok \ud800 END")
    assert ds == "ok \ud800 " and ss is True and tr_surr.matched_stop == "END"

    # 5) Multi-stop DesignAEgressTextTracker works cleanly (native StopAC256 path)
    tr_multi = DesignAEgressTextTracker(
        stop_strings=["STOP", "END_STOP", "END_", "QUIT"],
        record_token_ids=False,
    )
    dm, sm = tr_multi.advance_delta(1, "hello END_STOP!")
    assert dm == "hello " and sm is True and tr_multi.matched_stop == "END_"

    # 6) JSON-escaped sse_prefix handles quotes/backslashes/newlines cleanly
    fmt = PrebuiltSseChunkFormatter('id"\\\n1', 'model"\tname', created=1700000000)
    ev = fmt.format_delta(content="ok")
    parsed = json.loads(ev[6:].strip())
    assert parsed["id"] == 'id"\\\n1'
    assert parsed["model"] == 'model"\tname'

    # 7) Proof obligation map includes serving_fsm_and_egress
    omap = json.loads((REPO_ROOT / "ci" / "proof_obligation_map.json").read_text(encoding="utf-8"))
    ids = {ob["id"] for ob in omap["obligations"]}
    assert "serving_fsm_and_egress" in ids

    # 8) Z3 proof 06_stopac_earliest_match.smt2 passes (all unsat) when z3 is installed
    smt_path = REPO_ROOT / "formal" / "z3" / "06_stopac_earliest_match.smt2"
    assert smt_path.is_file()
    z3_bin = shutil.which("z3")
    if z3_bin is not None:
        res = subprocess.run([z3_bin, str(smt_path)], capture_output=True, text=True, check=True)
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        assert len(lines) == 10
        assert all(ln == "unsat" for ln in lines), f"Z3 failures: {lines}"


def test_native_vocab_utf8_and_stopac256(tmp_path: Path) -> None:
    if _FSM is None:
        return
    assert _FSM.TOKEN_META_SIZE == 8
    assert _FSM.SLOT_DESC_SIZE == 16

    # 1) Reject non-ByteLevel & collision, test 0xFFFF overflow sentinel, save/load roundtrip
    vt_bad = _FSM.FlatVocabTable()
    with pytest.raises(ValueError):
        vt_bad.build_from_raw([b"a"], [False], [False], False, 0)
    with pytest.raises(ValueError):
        vt_bad.build_from_raw([b"a"], [False], [False], True, 1)

    long_tok = b"x" * 70000
    vt_ov = _FSM.FlatVocabTable()
    vt_ov.build_from_raw([b"\x00", b" ", b" hi", long_tok], [False, False, False, True], [False, False, False, True], True, 0)
    assert vt_ov.token_bytes(0) == b"\x00"
    assert vt_ov.token_bytes(3) == long_tok
    assert (vt_ov.token_flags(3) & _FSM.TOK_LEN_OVERFLOW) != 0
    assert (vt_ov.token_flags(1) & _FSM.TOK_SINGLE_SPACE) != 0
    assert (vt_ov.token_flags(2) & _FSM.TOK_LEADING_SPACE) != 0
    bin_path = tmp_path / "vocab.bin"
    vt_ov.save_to_bin(str(bin_path))
    vt_re = _FSM.FlatVocabTable()
    vt_re.load_from_bin(str(bin_path))
    assert vt_re.token_bytes(3) == long_tok
    assert vt_re.token_count == 4

    # 2) Utf8StreamFsm parity vs CPython 3.12 incremental decoder on 33 edge vectors
    vectors = [
        b"\x00", b"\x7f", b"\x80", b"\xc0\xaf", b"\xc1\xbf", b"\xc2\x80",
        b"\xdf\xbf", b"\xe0\x80\xaf", b"\xe0\x9f\xbf", b"\xe0\xa0\x80",
        b"\xed\x9f\xbf", b"\xed\xa0\x80", b"\xed\xbf\xbf", b"\xee\x80\x80",
        b"\xef\xbf\xbd", b"\xef\xbf\xbf", b"\xf0\x8f\xbf\xbf", b"\xf0\x90\x80\x80",
        b"\xf4\x8f\xbf\xbf", b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80",
        b"\xf8\x88\x80\x80\x80", b"\xfc\x84\x80\x80\x80\x80",
        b"\xe7\xb5", b"\xf0\x9f\x9a", b"\xf0\x9f", b"\xf0", b"\xe0\xa0",
        b"\xed\xa0", b"\xf4\x8f\xbf", b"\xe7\xb5\x41", b"\xf0\x9f\x9a\x41", b"\xf0\x9f\x41",
    ]
    fsm = _FSM.Utf8StreamFsm()
    for vec in vectors:
        expected = vec.decode("utf-8", "replace").encode("utf-8")
        # Whole vector
        assert _FSM.Utf8StreamFsm.decode_replace(vec) == expected
        # 1-byte streaming
        fsm.reset()
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        got_fsm = bytearray()
        got_py = []
        for b in vec:
            got_fsm.extend(fsm.feed(bytes([b]), 0))
            got_py.append(dec.decode(bytes([b]), final=False))
        got_fsm.extend(fsm.flush())
        got_py.append(dec.decode(b"", final=True))
        assert "".join(got_py).encode("utf-8") == expected
        assert bytes(got_fsm) == expected
        assert _FSM.Utf8StreamFsm.is_valid_complete_utf8(vec) == (
            vec == expected and b"\xef\xbf\xbd" not in vec or vec == b"\xef\xbf\xbd"
        )

    # 3) StopAC256: ascii65, all256, CJK >64B, 70K-node u32 promotion, empty stops, L1D size
    ac = _FSM.StopAC256()
    ac.compile(["0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_", "!?"])
    out_b, hit = ac.feed(b"hello  world")
    fl_b, hit2 = ac.flush()
    assert not hit and not hit2 and (out_b + fl_b) == b"hello  world"

    all256 = bytes(range(256))
    ac.compile([all256, b"XYZ"])
    assert ac.num_classes == 256
    assert ac.eq_class_bytes() == all256
    out256, hit256 = ac.feed(b"abcXYZdef")
    assert hit256 and out256 == b"abc"

    cjk_stops = [
        "停止生成回答结束标志符号完成输出任务结果确认检查测试",
        "终结信号",
    ]
    ac.compile(cjk_stops)
    oc, hc = ac.feed("prefix 终结信号 suffix".encode())
    assert hc and oc == b"prefix "

    big_pat = b"a" * 69999 + b"b"
    ac.compile([big_pat])
    assert ac.use_u32_go is True
    assert ac.node_count == 70001
    ob, hb = ac.feed(b"zz" + big_pat + b"yy")
    assert hb and ob == b"zz"

    ac.compile(["", ""])
    oe, he = ac.feed(b"unchanged")
    fe, he2 = ac.flush()
    assert not he and not he2 and oe + fe == b"unchanged"

    realistic16 = [
        "\nUser:", "\nAssistant:", "</s>", "<|eot_id|>", "<|im_end|>",
        "END_OF_TURN", "```json\nEND", "STOP_MARKER_1", "STOP_MARKER_2",
        "TERMINATE", "\n\nHuman:", "DONE_OK", "### End", "<end_of_turn>",
        "<|end|>", "FINAL_ANSWER_END",
    ]
    ac.compile(realistic16)
    assert ac.use_u32_go is False
    dense_256 = ac.node_count * 256 * 4
    assert ac.table_bytes <= 65536
    assert ac.table_bytes * 5 < dense_256

    # 4) 5,000 overlapping adversarial fuzz cases vs oracle (deterministic SplitMix64 PRNG)
    class _DetRng:
        def __init__(self, seed: int) -> None:
            self._s = seed & 0xFFFFFFFFFFFFFFFF

        def _next(self) -> int:
            self._s = (self._s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = self._s
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            return z ^ (z >> 31)

        def randrange(self, stop: int) -> int:
            return self._next() % stop

        def choice(self, seq: str) -> str:
            return seq[self._next() % len(seq)]

    rng = _DetRng(2026)
    alph = "abcd"
    for tc in range(5000):
        npats = 1 + rng.randrange(5)
        stops = [""] if tc % 25 == 0 else []
        for _ in range(npats):
            ln = 1 + rng.randrange(6)
            stops.append("".join(rng.choice(alph) for _ in range(ln)))
        txt = "".join(rng.choice(alph) for _ in range(1 + rng.randrange(28))).encode("utf-8")
        inc = bool(tc & 1)
        csz = 1 + rng.randrange(5)
        ac.compile(stops, inc)
        got = bytearray()
        hit = False
        for off in range(0, len(txt), csz):
            piece, hit = ac.feed(txt[off : off + csz])
            got.extend(piece)
            if hit:
                break
        if not hit:
            piece, hit = ac.flush()
            got.extend(piece)
        exp_stop, exp_out, _ = _stop_oracle(stops, txt, inc)
        assert ac.stopped == exp_stop
        assert bytes(got) == exp_out


def test_native_serving_fsm_protocols_dsml_and_safety() -> None:
    if _FSM is None:
        return

    # Minimal synthetic vocab covering all test bytes + special tokens
    toks = [bytes([i]) for i in range(256)]
    idx_the = len(toks)
    toks.append(b" the")       # 256: kTokLeadingSpace
    idx_dblsp = len(toks)
    toks.append(b"  ")         # 257: two leading spaces
    idx_think_o = len(toks)
    toks.append(b"<think>")
    idx_think_c = len(toks)
    toks.append(b"</think>")
    idx_hy_o = len(toks)
    toks.append(b"<think:opensource>")
    idx_hy_c = len(toks)
    toks.append(b"</think:opensource>")
    # Match real DeepSeek-V4.1 tokenizer.json: think tags are added (non-special);
    # EOS/BOS tokens carry special=True and MUST NOT emit raw literal bytes.
    idx_eos = len(toks)
    toks.append(b"<|eos|>")
    is_sp = [False] * len(toks)
    is_ad = [False] * len(toks)
    for sid in (idx_think_o, idx_think_c, idx_hy_o, idx_hy_c):
        is_ad[sid] = True
    is_sp[idx_eos] = True
    is_ad[idx_eos] = True

    vt = _FSM.FlatVocabTable()
    vt.build_from_raw(toks, is_sp, is_ad, True, 0)
    eng = _FSM.ServingFsmEngine(vt, 8)

    # 1) trim_opening_space exact semantics: [the, the], [' ', the], [' ']+EOF, [' ',' ']+EOF, ['  ']
    cfg_trim = _FSM.SlotConfig()
    cfg_trim.trim_opening_space = True
    cfg_trim.protocol = _FSM.PROTO_COMPLETIONS
    cfg_trim.use_dsml = False

    def _run_ids(slot_id: int, cfg, ids: list[int], stops: list[str] | None = None, fr: str = "stop") -> tuple[bytes, int, int]:
        eng.init_slot(slot_id, 'id"\\1', "m\n1", 1700000000, cfg, stops or [], False)
        out = bytearray()
        for tid in ids:
            out.extend(eng.process_token(slot_id, tid))
        out.extend(eng.finish_slot(slot_id, fr, 4, len(ids), True, 1))
        return bytes(out), eng.slot_flags(slot_id), eng.slot_emitted_tokens(slot_id)

    def _collect_comp_text(raw: bytes) -> str:
        parts = []
        for ln in raw.decode("utf-8").splitlines():
            if ln.startswith("data: ") and ln != "data: [DONE]":
                obj = json.loads(ln[6:])
                if obj.get("choices"):
                    parts.append(obj["choices"][0]["text"])
        return "".join(parts)

    r1, _, _ = _run_ids(0, cfg_trim, [idx_the, idx_the])
    assert _collect_comp_text(r1) == "the the"
    r2, _, _ = _run_ids(0, cfg_trim, [32, idx_the])
    assert _collect_comp_text(r2) == " the"
    r3, _, _ = _run_ids(0, cfg_trim, [32])
    assert _collect_comp_text(r3) == ""
    r4, _, _ = _run_ids(0, cfg_trim, [32, 32])
    assert _collect_comp_text(r4) == " "
    r5, _, _ = _run_ids(0, cfg_trim, [idx_dblsp])
    assert _collect_comp_text(r5) == " "

    cfg_notrim = _FSM.SlotConfig()
    cfg_notrim.trim_opening_space = False
    cfg_notrim.protocol = _FSM.PROTO_COMPLETIONS
    cfg_notrim.use_dsml = False
    rn, _, _ = _run_ids(0, cfg_notrim, [idx_the, idx_the])
    assert _collect_comp_text(rn) == " the the"

    # Generated <think>a</think>[the, the] MUST NOT trim after </think>
    cfg_chat = _FSM.SlotConfig()
    cfg_chat.protocol = _FSM.PROTO_OPENAI_CHAT
    cfg_chat.trim_opening_space = True
    cfg_chat.include_chunk_tokens = True
    cfg_chat.record_token_ids = False
    ids_th = [idx_think_o, ord("a"), idx_think_c, idx_the, idx_the]
    rc, _, em_toks = _run_ids(1, cfg_chat, ids_th)
    assert eng.slot_accepted_token_ids(1) == []
    assert em_toks == len(ids_th)
    rc_lines = [ln[6:] for ln in rc.decode("utf-8").splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
    rc_objs = [json.loads(x) for x in rc_lines]
    content = "".join(o["choices"][0]["delta"].get("content", "") for o in rc_objs if o["choices"])
    reasoning = "".join(o["choices"][0]["delta"].get("reasoning_content", "") for o in rc_objs if o["choices"])
    assert reasoning == "a"
    assert content == " the the"
    assert sum(o["x_omlx_tokens"] for o in rc_objs if "x_omlx_tokens" in o) == len(ids_th)
    assert rc_objs[0]["id"] == 'id"\\1'
    assert rc_objs[0]["model"] == "m\n1"

    # 2) Hy3 tags + start_in_thinking + leading_only + Anthropic + Responses protocols
    cfg_anth = _FSM.SlotConfig()
    cfg_anth.protocol = _FSM.PROTO_ANTHROPIC
    cfg_anth.use_dsml = False
    cfg_anth.leading_only = True
    ra, _, _ = _run_ids(2, cfg_anth, [idx_hy_o, ord("r"), idx_hy_c, ord("a")])
    ra_s = ra.decode("utf-8")
    assert "thinking_delta" in ra_s and "text_delta" in ra_s and "message_stop" in ra_s

    cfg_resp = _FSM.SlotConfig()
    cfg_resp.protocol = _FSM.PROTO_RESPONSES
    cfg_resp.use_dsml = False
    cfg_resp.start_in_thinking = True
    rr, _, _ = _run_ids(3, cfg_resp, [ord("r"), idx_think_c, ord("b")])
    rr_s = rr.decode("utf-8")
    assert "response.reasoning_summary_text.delta" in rr_s
    assert "response.output_text.delta" in rr_s
    assert "response.completed" in rr_s

    # 3) discard_held_newlines & stop_mode unification (incl. has_tools + kRawBeforeThink)
    cfg_raw_tools = _FSM.SlotConfig()
    cfg_raw_tools.protocol = _FSM.PROTO_OPENAI_CHAT
    cfg_raw_tools.stop_mode = _FSM.STOP_MODE_RAW_BEFORE_THINK
    cfg_raw_tools.has_tools = True
    cfg_raw_tools.use_dsml = True
    cfg_raw_tools.stop_in_tool_args = False
    cfg_raw_tools.trim_opening_space = False
    valid_dsml = (
        '<｜DSML｜ calls>\n'
        '<｜DSML｜ invoke name="ns::write_file">\n'
        '<｜DSML｜ parameter name="text" string="true">END inside arg</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>\n'
        '</｜DSML｜ calls>'
    ).encode()
    rd, df, _ = _run_ids(4, cfg_raw_tools, list(valid_dsml), stops=["END"])
    assert (df & _FSM.DESC_FINISH_TOOL_CALLS) != 0
    assert eng.slot_matched_stop_id(4) == -1
    calls = eng.take_parsed_calls(4)
    assert len(calls) == 1 and calls[0]["name"] == b"ns::write_file"
    assert calls[0]["namespace"] == b"ns"
    assert rd.endswith(b"data: [DONE]\n\n")

    # stop_in_tool_args=False vs raw stop in prose with has_tools=True
    prose_stop = b"hello END tail"
    _, pf, _ = _run_ids(5, cfg_raw_tools, list(prose_stop), stops=["END"])
    assert (pf & _FSM.DESC_FINISH_STOP) != 0
    assert eng.slot_stopped(5) is True
    assert eng.slot_matched_stop_id(5) == 0

    # Invalid DSML re-injected into ThinkingStage -> ToolFilterStage + DESC_INVALID_TOOL_CALL
    bad_dsml = b"<" + "\xef\xbd\x9cDSML\xef\xbd\x9c calls>bad</\xef\xbd\x9cDSML\xef\xbd\x9c calls>ok".encode("latin1")
    _, bf, _ = _run_ids(6, cfg_raw_tools, list(bad_dsml))
    assert (bf & _FSM.DESC_INVALID_TOOL_CALL) != 0
    eng.discard_held_newlines(6)
    assert eng.slot_prefix(6).startswith(b"data: ")
    assert eng.slot_consumed_tokens(6) == len(bad_dsml)

    # kSkipLeadingThink ignores stop inside <think>...</think>
    cfg_skip = _FSM.SlotConfig()
    cfg_skip.protocol = _FSM.PROTO_OPENAI_CHAT
    cfg_skip.stop_mode = _FSM.STOP_MODE_SKIP_LEADING_THINK
    cfg_skip.use_dsml = True
    cfg_skip.trim_opening_space = False
    th_stop_ids = [idx_think_o, ord("E"), ord("N"), ord("D"), idx_think_c, ord("o"), ord("k")]
    _, sf, _ = _run_ids(7, cfg_skip, th_stop_ids, stops=["END"])
    assert eng.slot_stopped(7) is False
    assert (sf & _FSM.DESC_HAS_VISIBLE_OUTPUT) != 0

    # 4) DSML RFC-8259 validator + lazy Python json.loads fallback on kNonRfcToken
    assert native_validate_rfc8259_json('{"a": 1}') == _FSM.JSON_VALID_OBJECT
    assert native_validate_rfc8259_json('[1, 2]') == _FSM.JSON_VALID
    assert native_validate_rfc8259_json('{"x": "\\uD800"}') == _FSM.JSON_INVALID
    assert native_validate_rfc8259_json('{"x": "\\uD83D\\uDE00"}') == _FSM.JSON_VALID_OBJECT
    assert native_validate_rfc8259_json('{"x": NaN}') == _FSM.JSON_NON_RFC_TOKEN
    assert native_validate_rfc8259_json('{"x": -Infinity}') == _FSM.JSON_NON_RFC_TOKEN
    assert native_validate_rfc8259_json('{"x": ' + ("[" * 66) + "0" + ("]" * 66) + "}") == _FSM.JSON_NON_RFC_TOKEN
    assert native_validate_rfc8259_json('{"x": ' + ("1" * 101) + "}") == _FSM.JSON_NON_RFC_TOKEN

    nan_inner = (
        '<｜DSML｜ invoke name="f">\n'
        '<｜DSML｜ parameter name="v" string="false">NaN</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>'
    )
    res_nan = native_parse_dsml_calls(nan_inner)
    assert res_nan is not None
    ok, used_py, err, parsed = res_nan
    assert ok is True and used_py is True and err == ""
    assert parsed[0]["name"] == "f" and parsed[0]["arguments"] == '{"v": NaN}'

    dup_inner = (
        '<｜DSML｜ invoke name="f">\n'
        '<｜DSML｜ parameter name="a" string="false">1</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="a" string="false">2</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>'
    )
    dup_res = native_parse_dsml_calls(dup_inner)
    assert dup_res is not None and dup_res[0] is False

    # 5) nanobind 3.1.0 safety: hostile lone surrogate "\udc80", -1 sentinel, bad shapes
    assert sanitize_error_ascii("bad\udc80ok") == "bad?ok"
    assert _FSM.sanitize_ascii_error(b"bad\x80ok") == "bad?ok"
    with pytest.raises(ValueError):
        eng.init_slot(0, "\udc80", "m", 0, cfg_skip, [], False)
    with pytest.raises(ValueError):
        eng.process_token(0, -1)
    with pytest.raises(IndexError):
        eng.process_token(999, 0)
    with pytest.raises(ValueError):
        eng.process_batch_bytes(b"\x00\x00\x00\x00", b"\x00\x00\x00\x00", b"")
    # Valid process_batch_bytes smoke check + strict bytes-only rejection (reject str)
    wb = eng.process_batch_bytes(
        struct.pack("<i", 0),
        struct.pack("<II", 0, 1),
        struct.pack("<i", ord("A")),
    )
    assert isinstance(wb, bytes)
    with pytest.raises(ValueError):
        eng.process_batch_bytes("bad", b"\x00\x00\x00\x00\x04\x00\x00\x00", b"\x41\x00\x00\x00")

    # 6) FIXABLE-03: <mm:think> and <think:opensource> under BOTH use_dsml=False and use_dsml=True
    mm_o = len(toks)
    toks.append(b"<mm:think>")
    mm_c = len(toks)
    toks.append(b"</mm:think>")
    is_sp.extend([False, False])
    is_ad.extend([True, True])
    vt2 = _FSM.FlatVocabTable()
    vt2.build_from_raw(toks, is_sp, is_ad, True, 0)
    eng2 = _FSM.ServingFsmEngine(vt2, 4)
    cfg_mm_dsml = _FSM.SlotConfig()
    cfg_mm_dsml.protocol = _FSM.PROTO_OPENAI_CHAT
    cfg_mm_dsml.use_dsml = True
    cfg_mm_dsml.trim_opening_space = False
    eng2.init_slot(0, "mm1", "m", 1700000000, cfg_mm_dsml, [], False)
    mm_out = b"".join(eng2.process_token(0, tid) for tid in [mm_o, ord("r"), mm_c, ord("a"), idx_eos])
    mm_out += eng2.finish_slot(0, "stop", 2, 5, False, 0)
    mm_s = mm_out.decode()
    assert '"reasoning_content":"r"' in mm_s and '"content":"a"' in mm_s
    assert "<|eos|>" not in mm_s
    assert eng2.slot_reasoning_tokens(0) == 1

    eng2.init_slot(1, "hy1", "m", 1700000000, cfg_mm_dsml, [], False)
    hy_out = b"".join(eng2.process_token(1, tid) for tid in [idx_hy_o, ord("q"), idx_hy_c, ord("b")])
    hy_out += eng2.finish_slot(1, "stop", 2, 4, False, 0)
    hy_s = hy_out.decode()
    assert '"reasoning_content":"q"' in hy_s and '"content":"b"' in hy_s

    # 7) FIXABLE-06: Anthropic stop_sequence + usage, Responses closing events + status/output/usage
    cfg_anth_stop = _FSM.SlotConfig()
    cfg_anth_stop.protocol = _FSM.PROTO_ANTHROPIC
    cfg_anth_stop.use_dsml = False
    cfg_anth_stop.trim_opening_space = False
    eng2.init_slot(2, "as1", "m", 1700000000, cfg_anth_stop, ["END"], False)
    as_out = b"".join(eng2.process_token(2, tid) for tid in list(b"hiEND"))
    as_out += eng2.finish_slot(2, "stop", 11, 5, True, 3)
    as_s = as_out.decode()
    assert '"stop_reason":"stop_sequence"' in as_s
    assert '"stop_sequence":"END"' in as_s
    assert '"usage":{"input_tokens":11,"output_tokens":5}' in as_s

    cfg_resp_full = _FSM.SlotConfig()
    cfg_resp_full.protocol = _FSM.PROTO_RESPONSES
    cfg_resp_full.use_dsml = False
    cfg_resp_full.trim_opening_space = False
    eng2.init_slot(3, "rf1", "m", 1700000000, cfg_resp_full, [], False)
    rf_out = b"".join(eng2.process_token(3, tid) for tid in [idx_think_o, ord("t"), idx_think_c, ord("x")])
    rf_out += eng2.finish_slot(3, "stop", 7, 4, True, 0)
    rf_s = rf_out.decode()
    assert "response.reasoning_summary_text.done" in rf_s
    assert "response.output_text.done" in rf_s
    assert "response.content_part.done" in rf_s
    assert "response.output_item.done" in rf_s
    assert '"status":"completed"' in rf_s
    assert '"output":[' in rf_s
    assert '"usage":{"input_tokens":7,"output_tokens":4,"total_tokens":11}' in rf_s

    # 8) FIXABLE-11: invalid UTF-8 bytes in JSON string & quote in DSML parameter name
    assert native_validate_rfc8259_json(b'{"a":"\x80"}') == _FSM.JSON_INVALID
    assert native_validate_rfc8259_json(b'{"a":"\xf0\x9f\x9a\x80"}') == _FSM.JSON_VALID_OBJECT
    bad_pname_inner = (
        '<｜DSML｜ invoke name="f">\n'
        '<｜DSML｜ parameter name="a\\"b" string="false">1</｜DSML｜ parameter>\n'
        '</｜DSML｜ invoke>'
    )
    bad_pname_res = native_parse_dsml_calls(bad_pname_inner)
    assert bad_pname_res is not None and bad_pname_res[0] is False


def test_real_dsv41_vocab_zipf_and_top_logprobs_gates() -> None:
    if _FSM is None or np is None or not DSV41_TOKENIZER_JSON.is_file():
        return

    vt = build_flat_vocab_from_tokenizer_json(DSV41_TOKENIZER_JSON)
    # FIXABLE-01: verify cached FlatVocabTable, live engine factory, and native logprobs SSE helper
    vt_cached_1 = get_or_build_cached_flat_vocab(DSV41_TOKENIZER_JSON)
    vt_cached_2 = get_or_build_cached_flat_vocab(DSV41_TOKENIZER_JSON.parent)
    assert vt_cached_1 is not None and vt_cached_1 is vt_cached_2
    pair = create_native_serving_fsm_engine(DSV41_TOKENIZER_JSON, max_slots=1)
    assert pair is not None and pair[1] is vt_cached_1

    class _LpEntry:
        def __init__(self, tid: int, lp: float, top: list) -> None:
            self.token_id = tid
            self.logprob = lp
            self.top = top

    lp_json_str = format_choice_logprobs_json_native(
        [_LpEntry(270, -0.25, [_LpEntry(270, -0.25, [])])],
        vt_cached_1,
    )
    assert lp_json_str is not None and '"top_logprobs":[' in lp_json_str
    sse_fmt = PrebuiltSseChunkFormatter("lp1", "dsv41", created=1700000000)
    lp_sse_ev = sse_fmt.format_delta_with_logprobs_json(content=" the", logprobs_json=lp_json_str)
    lp_sse_obj = json.loads(lp_sse_ev[6:].strip())
    assert lp_sse_obj["choices"][0]["logprobs"]["content"][0]["bytes"] == [32, 116, 104, 101]
    assert vt.byte_level_verified is True
    assert vt.token_count == 129280
    assert vt.added_count == 1283
    assert vt.special_count == 1229
    assert vt.leading_space_count == 51172
    assert vt.single_space_id == 223
    # id=191 ('Ā') MUST decode cleanly to raw byte 0x00
    assert vt.token_bytes(191) == b"\x00"
    assert vt.token_bytes(223) == b" "
    assert vt.token_bytes(270) == b" the"
    assert (vt.token_flags(223) & _FSM.TOK_SINGLE_SPACE) != 0
    assert (vt.token_flags(270) & _FSM.TOK_LEADING_SPACE) != 0

    # Confirm invalid standalone UTF-8 tokens do NOT carry TOK_UTF8_COMPLETE
    invalid_utf8_id = None
    for tid in range(vt.token_count):
        if (vt.token_flags(tid) & _FSM.TOK_UTF8_COMPLETE) == 0:
            invalid_utf8_id = tid
            break
    assert invalid_utf8_id is not None

    # 1) Non-logprobs Zipfian V=129,280 B=32, R=6 gate: p50 <= 20 us, p99 <= 30 us
    batch_b = 32
    spec_r = 6
    eng = _FSM.ServingFsmEngine(vt, batch_b)
    cfg = _FSM.SlotConfig()
    cfg.protocol = _FSM.PROTO_OPENAI_CHAT
    cfg.stop_mode = _FSM.STOP_MODE_SKIP_LEADING_THINK
    cfg.trim_opening_space = True
    cfg.use_dsml = True
    cfg.has_tools = False
    cfg.chunked_http = True
    cfg.record_token_ids = False
    for b in range(batch_b):
        eng.init_slot(b, f"chatcmpl-{b}", "deepseek-v41", 1766678400, cfg, ["END_CODE", "\nUser:"], False)

    rng = np.random.default_rng(2026)
    ranks = np.arange(1, vt.token_count + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, 1.05)
    probs /= probs.sum()
    cdf = np.cumsum(probs)
    stream_n = 120000
    u = rng.random(stream_n)
    zipf_ids = np.searchsorted(cdf, u).clip(0, vt.token_count - 1).astype(np.int32)
    slot_ids = np.arange(batch_b, dtype=np.int32)
    tok_offsets = np.arange(0, (batch_b + 1) * spec_r, spec_r, dtype=np.uint32)

    warmup, iters = 100, 600
    fsm_us: list[float] = []
    cur = 0
    for it in range(warmup + iters):
        end = cur + batch_b * spec_r
        if end > stream_n:
            cur = 0
            end = batch_b * spec_r
        tok_slice = zipf_ids[cur:end]
        cur = end
        t0 = time.perf_counter_ns()
        wire, descs = eng.process_batch(slot_ids, tok_offsets, tok_slice)
        t1 = time.perf_counter_ns()
        assert len(descs) == batch_b * 16
        assert len(wire) > 0
        if it >= warmup:
            fsm_us.append((t1 - t0) / 1000.0)
        if it % 200 == 199:
            for b in range(batch_b):
                eng.init_slot(b, f"chatcmpl-{b}", "deepseek-v41", 1766678400, cfg, ["END_CODE", "\nUser:"], False)

    fsm_p50 = _pct(fsm_us, 50)
    fsm_p99 = _pct(fsm_us, 99)
    assert fsm_p50 <= 20.0, f"Zipfian B=32 R=6 p50={fsm_p50:.3f} us > 20 us"
    assert fsm_p99 <= 30.0, f"Zipfian B=32 R=6 p99={fsm_p99:.3f} us > 30 us"

    # 2) top_logprobs=20 valid JSON gate (192 chosen + 3,840 alts = 4,032 entries):
    #    p50 <= 165 us, p99 <= 250 us
    n_tok = batch_b * spec_r
    top_k = 20
    chosen_ids = zipf_ids[:n_tok].copy()
    chosen_ids[0] = invalid_utf8_id
    chosen_lps = -np.log(1.0 + rng.random(n_tok) * 100.0).astype(np.float64)
    chosen_lps[1] = -math.inf
    top_ids = zipf_ids[: n_tok * top_k].reshape(n_tok, top_k).copy()
    top_lps = -np.log(1.0 + rng.random((n_tok, top_k)) * 100.0).astype(np.float64)

    # Correctness check: null vs -Infinity + U+FFFD in "token" vs raw "bytes"
    lp_null = json.loads(
        _FSM.format_top_logprobs_batch(vt, chosen_ids, chosen_lps, top_ids, top_lps, True, True)
    )
    assert len(lp_null["content"]) == n_tok
    assert lp_null["content"][0]["bytes"] == list(vt.token_bytes(invalid_utf8_id))
    assert "\ufffd" in lp_null["content"][0]["token"]
    assert lp_null["content"][1]["logprob"] is None

    lp_raw_bytes = _FSM.format_top_logprobs_batch(
        vt, chosen_ids, chosen_lps, top_ids, top_lps, True, False
    )
    assert b"-Infinity" in lp_raw_bytes

    lp_us: list[float] = []
    for it in range(60 + 300):
        t0 = time.perf_counter_ns()
        blob = _FSM.format_top_logprobs_batch(
            vt, chosen_ids, chosen_lps, top_ids, top_lps, True, True
        )
        t1 = time.perf_counter_ns()
        assert len(blob) > 100000
        if it >= 60:
            lp_us.append((t1 - t0) / 1000.0)
    lp_p50 = _pct(lp_us, 50)
    lp_p99 = _pct(lp_us, 99)
    assert lp_p50 <= 165.0, f"top_logprobs=20 p50={lp_p50:.3f} us > 165 us"
    assert lp_p99 <= 250.0, f"top_logprobs=20 p99={lp_p99:.3f} us > 250 us"

    # 3) 100 KB DSML document extract + RFC-8259 validation parity
    one_call = (
        "<｜DSML｜ calls>"
        '<｜DSML｜ invoke name="write_file">'
        '<｜DSML｜ parameter name="args" string="false">'
        '{"path":"/tmp/test_file_123.py","content":"def foo(x):\\n    return [x*i for i in range(10)]\\n",'
        '"meta":{"lines":42,"ok":true,"tags":["a","b","c"]}}'
        "</｜DSML｜ parameter>"
        "</｜DSML｜ invoke>"
        "</｜DSML｜ calls>\n"
    )
    repeats = (100000 // len(one_call.encode("utf-8"))) + 1
    doc100k = one_call * repeats
    valid_cnt, parsed_doc = _FSM.parse_dsml_document(doc100k)
    assert valid_cnt == repeats and len(parsed_doc) == repeats
    assert all(c["json_status"] == _FSM.JSON_VALID_OBJECT for c in parsed_doc)
    print(
        f"UP7-P2 BENCH: zipf_b32_r6 p50={fsm_p50:.3f}us p99={fsm_p99:.3f}us | "
        f"top20_lp p50={lp_p50:.3f}us p99={lp_p99:.3f}us | dsml100k_params={repeats}"
    )
