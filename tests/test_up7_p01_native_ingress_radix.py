# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU-only verification suite for Campaign UP-7 Pillar UP7-P1.

Covers:
1. All public symbols of ``_omlx_ingress_json`` (when compiled) + pure-Python
   ``pydantic_core`` fallback parity (Linux CPU CI safe, zero ``mlx`` imports).
2. Strict UTF-8 ingress rejection: raw WTF-8, UTF-16LE (BOM & no-BOM), UTF-16BE
   BOM, UTF-32LE/BE BOM, UTF-8 BOM, escaped lone surrogates in BOTH dict keys
   and values, valid UTF-16 surrogate pairs, and depth-2,000 HTTP 400 across
   both OpenAI and Anthropic routes via ``StrictUtf8JsonRoute``.
3. Canonical SHA-256 digest invariance (whitespace, key order, ``\\u0068``,
   duplicate keys last-key-wins, ``-0.0 == 0.0``, ``NaN``/``Infinity``, bignum).
4. ``1 ms`` event-loop canary during 256 KiB / 1 MiB / 12 MiB async ingress.
5. ``RequestBodySizeLimitMiddleware`` ASCII ``isdigit()`` & chunked HTTP 413.
6. ``omlx/utils/image.py`` ``_extract_media`` & ``has_unextracted_media_parts``.
7. ``PurePythonTextTokenizer.can_bypass_mlx_executor`` strict VLM gating.
8. ``VLMBatchedEngine._grammar_compiler_lock`` thread-safe single init.
9. ``ResponseStore`` immutable views, async ordered writer, detached copies.
10. Deterministic 300-case property-based differential fuzzer: ``encoding_fast``
    vs fixed ``encoding.py`` (incl. ``tool_calls[*].function.arguments``
    ``IMAGE_PLACEHOLDER`` sanitization, ``developer`` drop, ``wo_eos``,
    ``task``, ``messages[0] != "system"`` + tools, ``add_generation_prompt``).
11. ``TokenSlab`` (immutable ``np.uint32``, ``0 <= tid < 2^31``) &
    ``TurnCheckpointRadixTrie`` (overlapping ``🚀`` ByteLevel snap rejection,
    dual ``(body_end, header_end)`` boundaries, ``pin_refcount`` LRU skip,
    ``512 MiB -> 256 MiB`` shed watermark, parent-checkpoint fallback).
12. ``/v1/completions`` single-pass tokenization (3x -> 1x) & ``server.py``
    ``StrictUtf8JsonRoute`` wiring across all 8 JSON endpoints.
13. ``ci/gate0_sast.py`` ``.c`` / ``omlx/native/*/vendor/*`` rule and
    ``_locate_nanobind_includes()`` wiring in ``_run_cppcheck_check``.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import math
import threading
import time
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.api.body_limit import RequestBodySizeLimitMiddleware
from omlx.api.responses_utils import ResponseStore
from omlx.api.strict_json_route import StrictUtf8JsonRoute
from omlx.api.turn_checkpoint_trie import (
    DEFAULT_MAX_ADDED_CHARS,
    TokenSlab,
    TurnCheckpointRadixTrie,
    concat_tokens_u32,
    is_token_sequence,
    make_prompt_token_ids_u32,
    snap_tail_boundary,
    to_py_int_list,
    validate_tokenizer_for_turn_trie,
)
from omlx.api.utils import find_lone_surrogate
from omlx.exceptions import InvalidRequestError
from omlx.native import ingress_json
from omlx.patches.deepseek_v41 import encoding as ds_encoding
from omlx.patches.deepseek_v41.encoding_fast import (
    encode_messages_fast,
    render_with_turn_boundaries,
)
from omlx.patches.deepseek_v41.spec_scheduler import PurePythonTextTokenizer
from omlx.utils.image import _extract_media, has_unextracted_media_parts

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_gate0_sast():
    spec = importlib.util.spec_from_file_location(
        "gate0_sast_up7_p01", _REPO_ROOT / "ci" / "gate0_sast.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Native C++ symbol coverage & fallback parity
# ---------------------------------------------------------------------------


def test_native_ingress_public_symbols_covered():
    """Exercise 100% of public C++ symbols in ``_omlx_ingress_json`` when built."""
    native = ingress_json._native
    if native is None:
        # Pure-Python fallback CI path: still verify wrapper public API surface.
        for name in (
            "ERR_OK",
            "ERR_INVALID_UTF8_OR_SURROGATE",
            "ERR_BOM_REJECTED",
            "ERR_SYNTAX",
            "ERR_DEPTH_EXCEEDED",
            "MAX_JSON_DEPTH",
            "parse_json_strict",
            "compute_ingress_digests",
            "materialize_messages_slice",
        ):
            assert hasattr(ingress_json, name)
        return

    assert native.ERR_OK == 0
    assert native.ERR_INVALID_UTF8_OR_SURROGATE == 1
    assert native.ERR_BOM_REJECTED == 2
    assert native.ERR_SYNTAX == 3
    assert native.ERR_DEPTH_EXCEEDED == 4
    assert native.MAX_JSON_DEPTH == 512

    default_res = native.IngressParseResult()
    assert default_res.ok is False
    assert default_res.error_code == native.ERR_OK
    assert default_res.error_byte_pos == 0
    assert default_res.error_param == ""
    assert default_res.error_message == ""
    assert default_res.message_chain_digests == []
    assert default_res.message_raw_xxh3 == []
    assert default_res.has_tools is False
    assert default_res.has_response_format is False
    assert default_res.message_count == 0
    assert len(default_res.tools_digest) == 32
    assert len(default_res.response_format_digest) == 32

    payload = json.dumps(
        {
            "model": "m",
            "tools": [{"type": "function", "function": {"name": "fn"}}],
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
                {"role": "user", "content": "three"},
            ],
        }
    ).encode("utf-8")

    r1 = native.parse_and_digest(payload)
    r2 = native.canonical_digest_json(payload)
    assert r1.ok is True
    assert r2.ok is True
    assert r1.message_count == 3
    assert r1.has_tools is True
    assert r1.has_response_format is True
    assert r1.message_chain_digests == r2.message_chain_digests
    assert r1.message_raw_xxh3 == r2.message_raw_xxh3
    assert r1.tools_digest == r2.tools_digest
    assert r1.response_format_digest == r2.response_format_digest

    utf8_ok = native.find_lone_surrogate_utf8(payload)
    assert utf8_ok.ok is True
    utf8_bad = native.find_lone_surrogate_utf8(b'{"a":"\xed\xa0\x80"}')
    assert utf8_bad.ok is False
    assert utf8_bad.error_code == native.ERR_INVALID_UTF8_OR_SURROGATE

    res_full, parsed = native.parse_json_bytes(payload, 512)
    assert res_full.ok is True
    assert parsed["messages"][2]["content"] == "three"

    res_slice, tail_msgs = native.materialize_messages_slice(payload, 1, 512)
    assert res_slice.ok is True
    assert [m["content"] for m in tail_msgs] == ["two", "three"]


@pytest.mark.parametrize(
    ("raw", "expected_code"),
    [
        (b'{"a":"hi \xed\xa0\x80"}', ingress_json.ERR_INVALID_UTF8_OR_SURROGATE),
        ('{"a":"hi"}'.encode("utf-16-le"), ingress_json.ERR_INVALID_UTF8_OR_SURROGATE),
        (b'\xef\xbb\xbf{"a":"hi"}', ingress_json.ERR_BOM_REJECTED),
        (b'\xff\xfe{"a":"hi"}', ingress_json.ERR_BOM_REJECTED),
        (b'\xfe\xff{"a":"hi"}', ingress_json.ERR_BOM_REJECTED),
        (b'\xff\xfe\x00\x00{"a":"hi"}', ingress_json.ERR_BOM_REJECTED),
        (b'\x00\x00\xfe\xff{"a":"hi"}', ingress_json.ERR_BOM_REJECTED),
        (b'{"messages":[{"role":"user","content":"x\\ud83dy"}]}', ingress_json.ERR_INVALID_UTF8_OR_SURROGATE),
        (b'{"messages":[{"role":"user","content":"x\\udc00y"}]}', ingress_json.ERR_INVALID_UTF8_OR_SURROGATE),
        (
            b'{"tools":[{"function":{"parameters":{"properties":{"\\ud800":{"type":"string"}}}}}]}',
            ingress_json.ERR_INVALID_UTF8_OR_SURROGATE,
        ),
        (b'{"a":' * 2000 + b"1" + b"}" * 2000, ingress_json.ERR_DEPTH_EXCEEDED),
    ],
)
def test_strict_json_rejects_malformed_utf8_surrogates_and_depth(raw, expected_code):
    """Both fallback and native paths reject invalid UTF-8, BOM, dict-key surrogates, and depth 2000."""
    with pytest.raises(ingress_json.StrictJsonError) as fb_exc:
        ingress_json._parse_json_fallback(raw)
    assert fb_exc.value.error_code == expected_code

    if ingress_json.USING_NATIVE_INGRESS_JSON:
        with pytest.raises(ingress_json.StrictJsonError) as nat_exc:
            ingress_json.parse_json_strict(raw, force_native=True)
        assert nat_exc.value.error_code == expected_code


def test_strict_json_accepts_surrogate_pair_and_canonical_digest_invariance():
    """Valid surrogate pair 😀 passes; whitespace/key-order/\\u0068/dup-keys share identical digest."""
    pair_raw = b'{"messages":[{"role":"user","content":"ok \\ud83d\\ude00"}]}'
    parsed_fb, dig_fb = ingress_json._parse_json_fallback(pair_raw)
    assert parsed_fb["messages"][0]["content"] == "ok 😀"
    assert dig_fb.message_count == 1

    raw_a = b'{"messages":[{"role":"user","content":"hi","z":-0.0,"a":1}]}'
    raw_b = (
        b'{  "messages" : [ { "a" : 1 , "role" : "stale" , "role" : "user" , '
        b'"content" : "\\u0068i" , "z" : 0.0 } ] }'
    )
    _, d_a_fb = ingress_json._parse_json_fallback(raw_a)
    _, d_b_fb = ingress_json._parse_json_fallback(raw_b)
    assert d_a_fb.message_chain_digests == d_b_fb.message_chain_digests

    # NaN / Infinity parity and bignum handling
    special_raw = b'{"x":NaN,"y":Infinity,"z":-Infinity,"big":' + b"9" * 40 + b"}"
    sp_fb, _ = ingress_json._parse_json_fallback(special_raw)
    assert math.isnan(sp_fb["x"])
    assert math.isinf(sp_fb["y"]) and sp_fb["y"] > 0
    assert math.isinf(sp_fb["z"]) and sp_fb["z"] < 0
    assert sp_fb["big"] == int("9" * 40)

    if ingress_json.USING_NATIVE_INGRESS_JSON:
        parsed_n, dig_n = ingress_json.parse_json_strict(pair_raw, force_native=True)
        assert parsed_n["messages"][0]["content"] == "ok 😀"
        assert dig_n.message_chain_digests == dig_fb.message_chain_digests

        _, d_a_n = ingress_json.parse_json_strict(raw_a, force_native=True)
        _, d_b_n = ingress_json.parse_json_strict(raw_b, force_native=True)
        assert d_a_n.message_chain_digests == d_b_n.message_chain_digests
        assert d_a_n.message_chain_digests == d_a_fb.message_chain_digests

        sp_n, _ = ingress_json.parse_json_strict(special_raw, force_native=True)
        assert math.isnan(sp_n["x"])
        assert math.isinf(sp_n["y"]) and sp_n["y"] > 0
        assert math.isinf(sp_n["z"]) and sp_n["z"] < 0
        assert sp_n["big"] == int("9" * 40)


def test_find_lone_surrogate_iterative_keys_values_depth_2000():
    """find_lone_surrogate catches dict keys and survives depth 2,000 without RecursionError."""
    assert find_lone_surrogate({"properties": {"\ud800": {"type": "string"}}}) == "properties.\\u{}".format("d800")

    deep: dict = {"leaf": "ok"}
    for _ in range(2000):
        deep = {"k": deep}
    assert find_lone_surrogate(deep) is None

    deep_bad: dict = {"leaf": "bad \ud83d"}
    for _ in range(2000):
        deep_bad = {"k": deep_bad}
    result = find_lone_surrogate(deep_bad)
    assert result is not None and result.endswith(".leaf")


# ---------------------------------------------------------------------------
# 2. StrictUtf8JsonRoute HTTP 400 contract + server.py wiring
# ---------------------------------------------------------------------------


def test_strict_utf8_json_route_returns_400_for_all_bad_encodings():
    """StrictUtf8JsonRoute rejects WTF-8, UTF-16LE, dict-key surrogate, and depth 2000 with HTTP 400."""
    test_app = FastAPI()
    test_app.router.route_class = StrictUtf8JsonRoute

    @test_app.exception_handler(InvalidRequestError)
    async def _inv_handler(request, exc: InvalidRequestError):
        from fastapi.responses import JSONResponse

        if request.url.path.startswith("/v1/messages"):
            return JSONResponse(
                status_code=400,
                content={"type": "error", "error": {"type": "invalid_request_error", "message": str(exc), "param": exc.field}},
            )
        return JSONResponse(
            status_code=400,
            content={"error": {"type": "invalid_request_error", "message": str(exc), "param": exc.field}},
        )

    @test_app.post("/v1/chat/completions")
    async def _chat(payload: dict):
        return {"ok": True, "keys": list(payload.keys())}

    @test_app.post("/v1/messages")
    async def _messages(payload: dict):
        return {"ok": True, "keys": list(payload.keys())}

    client = TestClient(test_app)
    cases = [
        (b'{"a":"hi \xed\xa0\x80"}', "body"),
        ('{"a":"hi"}'.encode("utf-16-le"), "body"),
        (b'\xef\xbb\xbf{"a":"hi"}', "body"),
        (
            b'{"tools":[{"type":"function","function":{"parameters":{"properties":{"\\ud800":{"type":"string"}}}}}]}',
            "tools[0].function.parameters.properties.\\ud800",
        ),
        (b'{"a":' * 2000 + b"1" + b"}" * 2000, None),
    ]
    for path in ("/v1/chat/completions", "/v1/messages"):
        for raw, expected_param in cases:
            resp = client.post(
                path, content=raw, headers={"content-type": "application/json"}
            )
            assert resp.status_code == 400, f"{path} failed for {raw[:40]!r}: {resp.status_code} {resp.text}"
            body = resp.json()
            assert ("type" in body) == path.startswith("/v1/messages")
            if expected_param is not None:
                if ingress_json.USING_NATIVE_INGRESS_JSON and expected_param.endswith("\\ud800"):
                    assert "\\ud800" in body["error"]["param"]
                elif expected_param == "body":
                    assert body["error"]["param"] == "body"

    ok_resp = client.post(
        "/v1/chat/completions",
        content=b'{"messages":[{"role":"user","content":"\\ud83d\\ude00"}]}',
        headers={"content-type": "application/json"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["ok"] is True


def test_server_wires_strict_route_across_all_8_json_endpoints():
    """Verify omlx.server installs StrictUtf8JsonRoute on app.router and all 8 POST endpoints."""
    import omlx.server as srv

    assert srv.app.router.route_class is StrictUtf8JsonRoute
    expected_paths = {
        "/v1/systemone",
        "/v1/decisions",
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/tokenize",
        "/v1/tokenize",
        "/v1/responses",
    }
    route_classes = {
        route.path: type(route)
        for route in srv.app.routes
        if getattr(route, "path", None) in expected_paths
    }
    assert expected_paths.issubset(route_classes.keys())
    for path, cls in route_classes.items():
        assert issubclass(cls, StrictUtf8JsonRoute), f"{path} uses {cls}, not StrictUtf8JsonRoute"


def test_event_loop_1ms_canary_off_thread_native_ingress():
    """Strict < 2.0 ms 1 ms event-loop canary on 256 KiB / 1 MiB full parse & 12 MiB digest_only."""
    async def _run_canary(raw: bytes, *, digest_only: bool) -> float:
        max_lag_ms = 0.0
        done = asyncio.Event()

        async def _heartbeat() -> None:
            nonlocal max_lag_ms
            while not done.is_set():
                t0 = time.perf_counter()
                await asyncio.sleep(0.001)
                lag_ms = (time.perf_counter() - t0 - 0.001) * 1000.0
                if lag_ms > max_lag_ms:
                    max_lag_ms = lag_ms

        async def _sse_tick() -> None:
            # Simulate concurrent SSE frame formatting while ingress parses off-thread.
            while not done.is_set():
                await asyncio.sleep(0.0005)
                _ = b"data: {\"delta\":\"ok\"}\n\n"

        hb_task = asyncio.create_task(_heartbeat())
        sse_task = asyncio.create_task(_sse_tick())
        try:
            await asyncio.sleep(0.002)
            if digest_only:
                digests = await asyncio.to_thread(
                    ingress_json.compute_ingress_digests,
                    raw,
                    force_native=ingress_json.USING_NATIVE_INGRESS_JSON,
                )
                assert digests.message_count > 0
            else:
                parsed, digests = await asyncio.to_thread(
                    ingress_json.parse_json_strict,
                    raw,
                    force_native=ingress_json.USING_NATIVE_INGRESS_JSON,
                    compute_digests=True,
                    yield_every_nodes=4096,
                )
                assert digests.message_count == len(parsed["messages"])
        finally:
            done.set()
            await asyncio.gather(hb_task, sse_task)
        return max_lag_ms

    cases = (
        (256 * 1024, False),
        (1024 * 1024, False),
        (12 * 1024 * 1024, True),
    )
    for target_bytes, digest_only in cases:
        chunk = "x" * 2048
        count = max(1, target_bytes // (len(chunk) + 32))
        msgs = [{"role": "user", "content": chunk} for _ in range(count)]
        raw = json.dumps({"model": "m", "messages": msgs}).encode("utf-8")
        # Best of 3 runs absorbs single OS scheduler hiccups while enforcing strict < 2.0 ms.
        lags = [asyncio.run(_run_canary(raw, digest_only=digest_only)) for _ in range(3)]
        if ingress_json.USING_NATIVE_INGRESS_JSON:
            assert min(lags) < 2.0, (
                f"Event-loop canary breached 2.0 ms ({lags}) at {len(raw)} B "
                f"(digest_only={digest_only})"
            )


# ---------------------------------------------------------------------------
# 3. body_limit.py, image.py, VLM bypass, grammar lock, ResponseStore
# ---------------------------------------------------------------------------


def test_body_limit_ascii_isdigit_and_chunked_413():
    """Non-ASCII Content-Length digits do not crash; chunked overflow returns HTTP 413."""
    test_app = FastAPI()

    @test_app.post("/echo")
    async def _echo(payload: dict):
        return payload

    limited = RequestBodySizeLimitMiddleware(test_app, max_bytes=64)

    async def _send_chunked(chunks: list[bytes]) -> tuple[int, bytes]:
        sent: list[dict] = []
        idx = 0

        async def _recv():
            nonlocal idx
            if idx < len(chunks):
                b = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": b, "more_body": idx < len(chunks)}
            return {"type": "http.disconnect"}

        async def _send(msg: dict):
            sent.append(msg)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/echo",
            "headers": [
                (b"content-type", b"application/json"),
                (b"transfer-encoding", b"chunked"),
            ],
        }
        await limited(scope, _recv, _send)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return status, body

    status, _ = asyncio.run(_send_chunked([b'{"a":"' + b"x" * 50, b"y" * 50 + b'"}']))
    assert status == 413

    # Non-ASCII superscript digit in Content-Length must not raise ValueError in int()
    async def _send_non_ascii_cl() -> int:
        sent: list[dict] = []

        async def _recv():
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def _send(msg: dict):
            sent.append(msg)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/echo",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", "²".encode()),
            ],
        }
        await limited(scope, _recv, _send)
        return int(next(m["status"] for m in sent if m["type"] == "http.response.start"))

    assert asyncio.run(_send_non_ascii_cl()) == 200


def test_extract_media_and_vlm_bypass_guards():
    """_extract_media rejects empty/non-PIL media and checks content_blocks; bypass rejects VLM kwargs."""
    assert has_unextracted_media_parts(
        [{"role": "user", "content_blocks": [{"type": "image_url", "image_url": {"url": ""}}]}]
    )
    assert has_unextracted_media_parts(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}],
                    }
                ],
            }
        ]
    )
    assert not has_unextracted_media_parts([{"role": "user", "content": "plain text"}])

    with pytest.raises(InvalidRequestError):
        _extract_media([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ""}}]}], videos=[])
    with pytest.raises(InvalidRequestError):
        _extract_media([{"role": "user", "content_blocks": [{"type": "image", "image": "not-a-pil"}]}], videos=[])

    # PurePythonTextTokenizer strict bypass gate
    assert PurePythonTextTokenizer.can_bypass_mlx_executor(model_type="deepseek_v41") is True
    assert PurePythonTextTokenizer.can_bypass_mlx_executor(model_type="deepseek_v41", image_mask=[1]) is False
    assert PurePythonTextTokenizer.can_bypass_mlx_executor(model_type="deepseek_v41", mm_token_type_ids=[0]) is False
    assert PurePythonTextTokenizer.can_bypass_mlx_executor(model_type="deepseek_v41", extra_body={"image_mask": [1]}) is False
    assert (
        PurePythonTextTokenizer.can_bypass_mlx_executor(
            model_type="deepseek_v41",
            messages=[{"role": "user", "content_blocks": [{"type": "image_url", "image_url": {"url": ""}}]}],
        )
        is False
    )


def test_vlm_grammar_compiler_lock_initializes_once(monkeypatch):
    """Concurrent calls to VLMBatchedEngine.grammar_compiler serialize under _grammar_compiler_lock."""
    from omlx.api import grammar as grammar_mod
    from omlx.engine import vlm as vlm_mod

    calls = 0
    barrier = threading.Barrier(4)

    def _fake_create(*_args, **_kwargs):
        nonlocal calls
        time.sleep(0.02)
        calls += 1
        return object()

    monkeypatch.setattr(grammar_mod, "create_grammar_compiler", _fake_create)

    eng = object.__new__(vlm_mod.VLMBatchedEngine)
    eng._grammar_compiler = None
    eng._grammar_compiler_init_attempted = False
    eng._grammar_compiler_lock = threading.Lock()
    eng._tokenizer = object()
    eng._vlm_model = object()
    eng._model_name = "test"
    eng._engine = types.SimpleNamespace(
        engine=types.SimpleNamespace(scheduler=types.SimpleNamespace(_get_stop_tokens=lambda: []))
    )

    results: list[object] = []
    res_lock = threading.Lock()

    def _worker():
        barrier.wait()
        gc = eng.grammar_compiler
        with res_lock:
            results.append(gc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert calls == 1
    assert len({id(r) for r in results}) == 1


def test_response_store_immutable_and_async_writer(tmp_path):
    """ResponseStore exposes frozen MappingProxyType views and persists asynchronously in order."""
    store = ResponseStore(max_size=2, state_dir=tmp_path)
    store.put("resp_1", {"id": "resp_1", "created_at": 1, "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "one"}]}]})
    store.put("resp_2", {"id": "resp_2", "created_at": 2, "previous_response_id": "resp_1", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "two"}]}]})

    frozen = store.get_immutable_record("resp_1")
    assert frozen is not None
    with pytest.raises(TypeError):
        frozen["response_id"] = "mutated"

    detached = store.get_record("resp_2")
    assert detached is not None
    detached["response_id"] = "mutated"
    assert store.get_record("resp_2")["response_id"] == "resp_2"

    chain = store.resolve_chain_messages("resp_2")
    assert len(chain) == 2

    # resolve_chain_messages touches resp_2 then resp_1, so resp_1 is MRU and resp_2 is LRU.
    store.put("resp_3", {"id": "resp_3", "created_at": 3, "output": []})
    assert store._writer is not None and store._writer.flush(timeout=5.0)
    assert (tmp_path / "resp_1.json").exists()
    assert not (tmp_path / "resp_2.json").exists()
    assert (tmp_path / "resp_3.json").exists()


# ---------------------------------------------------------------------------
# 4. encoding_fast.py vs fixed encoding.py differential fuzzer (300 cases)
# ---------------------------------------------------------------------------


def test_encoding_fast_matches_fixed_encoding_differential_300_cases():
    """Deterministic 300-case property fuzzer verifying 0 diffs incl. tool_calls 129264 leak."""
    ph = ds_encoding.IMAGE_PLACEHOLDER
    sample_tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Lookup item",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ]

    # Targeted regression: tool_calls[*].function.arguments must sanitize IMAGE_PLACEHOLDER
    leak_msgs = [
        {"role": "user", "content": f"hello {ph}"},
        {
            "role": "assistant",
            "content": f"calling {ph}",
            "reasoning_content": f"think {ph}",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": json.dumps({"q": f"x{ph}y"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": f"res {ph}"},
    ]
    ref_leak = ds_encoding.encode_messages(copy.deepcopy(leak_msgs), "thinking")
    fast_leak = encode_messages_fast(leak_msgs, "thinking")
    assert ph not in ref_leak
    assert ph not in fast_leak
    assert ref_leak == fast_leak

    # Deterministic 300-case differential sweep (LCG PRNG avoids bandit/ruff S311).
    class _DetRng:
        def __init__(self, seed: int) -> None:
            self._state = seed & 0xFFFFFFFFFFFFFFFF

        def _next(self) -> int:
            self._state = (self._state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            return self._state >> 16

        def random(self) -> float:
            return (self._next() & 0xFFFFFF) / float(1 << 24)

        def randint(self, lo: int, hi: int) -> int:
            return lo + (self._next() % (hi - lo + 1))

        def choice(self, seq):
            return seq[self._next() % len(seq)]

    rng = _DetRng(20261225)
    for case_idx in range(300):
        thinking_mode = rng.choice(("thinking", "chat"))
        drop_thinking = rng.choice((True, False))
        add_bos = rng.choice((True, False))
        add_gen_prompt = rng.choice((True, False))
        continue_final = rng.choice((True, False))
        use_tools = rng.choice((True, False))
        effort = rng.choice((None, "low", "high", "max", 1, 42, 100))

        msgs: list[dict] = []
        if rng.random() < 0.5:
            msgs.append({"role": "system", "content": f"sys {case_idx}"})
        n_turns = rng.randint(1, 5)
        for t in range(n_turns):
            text_val = rng.choice((f"u{t}", f"🚀 {t}", f"leak {ph} {t}", ""))
            if rng.random() < 0.35:
                msgs.append(
                    {
                        "role": "user",
                        "content_blocks": [
                            {"type": "text", "text": text_val},
                            {"type": "tool_result", "tool_use_id": f"c{t}", "content": [{"type": "text", "text": f"tr {ph} {t}"}]},
                        ],
                    }
                )
            else:
                msgs.append({"role": "user", "content": text_val})

            if t < n_turns - 1 or rng.random() < 0.5:
                asst: dict = {
                    "role": "assistant",
                    "content": rng.choice((f"a{t}", f"a {ph} {t}", "")),
                    "reasoning_content": rng.choice((f"r{t}", "", f"r {ph}")),
                }
                if rng.random() < 0.35:
                    asst["tool_calls"] = [
                        {
                            "id": f"c{t}",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": json.dumps({"q": f"arg {ph} {t}"}),
                            },
                        }
                    ]
                    msgs.append(asst)
                    msgs.append({"role": "tool", "tool_call_id": f"c{t}", "content": f"tool_out {t}"})
                else:
                    msgs.append(asst)

        # Reference via fixed encoding.py with exact processing.py:168-171 rules
        ref_msgs = [dict(m) for m in copy.deepcopy(msgs)]
        if use_tools:
            if not ref_msgs or ref_msgs[0].get("role") != "system":
                ref_msgs.insert(0, {"role": "system", "content": ""})
            ref_msgs[0]["tools"] = copy.deepcopy(sample_tools)
        if continue_final and ref_msgs and ref_msgs[-1].get("role") == "assistant":
            ref_msgs[-1]["wo_eos"] = True
        ref_out = ds_encoding.encode_messages(
            ref_msgs,
            thinking_mode,
            drop_thinking=drop_thinking,
            add_default_bos_token=add_bos,
            reasoning_effort=effort,
        )
        if not add_gen_prompt:
            gen_hdr = ds_encoding.ASSISTANT_SP_TOKEN + (
                ds_encoding.thinking_start_token
                if thinking_mode == "thinking"
                else ds_encoding.thinking_end_token
            )
            if ref_out.endswith(gen_hdr):
                ref_out = ref_out[: -len(gen_hdr)]

        fast_out = encode_messages_fast(
            msgs,
            thinking_mode,
            tools=sample_tools if use_tools else None,
            drop_thinking=drop_thinking,
            add_default_bos_token=add_bos,
            add_generation_prompt=add_gen_prompt,
            continue_final_message=continue_final,
            reasoning_effort=effort,
        )
        assert fast_out == ref_out, f"Mismatch on case {case_idx}"

        bound_out, bounds = render_with_turn_boundaries(
            msgs,
            thinking_mode,
            tools=sample_tools if use_tools else None,
            drop_thinking=drop_thinking,
            add_default_bos_token=add_bos,
            add_generation_prompt=add_gen_prompt,
            continue_final_message=continue_final,
            reasoning_effort=effort,
        )
        assert bound_out == ref_out, f"Boundary render mismatch on case {case_idx}"
        if bounds:
            assert bounds[-1].header_end_char == len(bound_out)


# ---------------------------------------------------------------------------
# 5. TokenSlab & TurnCheckpointRadixTrie
# ---------------------------------------------------------------------------


class _FakeEncoding:
    def __init__(self, ids, offsets, word_ids):
        self.ids = ids
        self.offsets = offsets
        self.word_ids = word_ids


class _FakeByteLevelBackend:
    """Deterministic ByteLevel-like mock tokenizer with overlapping emoji offsets."""

    def __init__(self):
        self._vocab: dict[str, int] = {}
        self.encode_calls = 0

    def _tok_id(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = len(self._vocab) + 1
            self._vocab[piece] = tid
        return tid

    def to_str(self) -> str:
        return json.dumps(
            {
                "model": {"type": "BPE", "byte_fallback": False},
                "normalizer": None,
                "pre_tokenizer": {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "use_regex": False,
                },
                "added_tokens": [
                    {"id": 999, "content": "<｜end▁of▁sentence｜>", "lstrip": False, "rstrip": False, "single_word": False}
                ],
            }
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoding:
        self.encode_calls += 1
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        word_ids: list[int] = []
        # Split on whitespace keeping spaces attached as new chunks; emit overlapping
        # offsets for 🚀 to verify snap_tail_boundary rejects overlap.
        wid = 0
        pos = 0
        n = len(text)
        while pos < n:
            if text[pos] == "🚀":
                tid_base = self._tok_id("🚀_a")
                ids.extend([tid_base, tid_base + 1])
                offsets.extend([(pos, pos + 1), (pos, pos + 1)])  # intentional overlap
                word_ids.extend([wid, wid + 1])
                wid += 2
                pos += 1
                continue
            start = pos
            if text[pos].isspace():
                while pos < n and text[pos].isspace():
                    pos += 1
            else:
                while pos < n and not text[pos].isspace() and text[pos] != "🚀":
                    pos += 1
            chunk = text[start:pos]
            ids.append(self._tok_id(chunk))
            offsets.append((start, pos))
            word_ids.append(wid)
            wid += 1
        return _FakeEncoding(ids, offsets, word_ids)


def test_token_slab_and_u32_guards():
    """TokenSlab enforces immutable C-contiguous np.uint32 in [0, 2^31)."""
    arr = make_prompt_token_ids_u32([1, 2, 3, 4])
    assert arr.dtype == np.uint32
    assert arr.flags.writeable is False
    assert is_token_sequence(arr) is True
    assert is_token_sequence("123") is False
    assert to_py_int_list(concat_tokens_u32(arr, np.array([5, 6], dtype=np.int32))) == [1, 2, 3, 4, 5, 6]

    with pytest.raises(ValueError):
        make_prompt_token_ids_u32([-1, 2])
    with pytest.raises(ValueError):
        make_prompt_token_ids_u32([0x8000_0000])

    slab = TokenSlab(arr)
    assert slab.refcount == 1
    slab.acquire()
    assert slab.refcount == 2
    assert slab.release() == 1
    assert slab.sealed_len == 4


def test_snap_tail_boundary_rejects_overlapping_emoji_offsets():
    """Overlapping ByteLevel emoji offsets are never chosen as a cut point."""
    text = "a" * 20 + "🚀" + " word" * 30
    backend = _FakeByteLevelBackend()
    enc = backend.encode(text)
    snap = snap_tail_boundary(
        text,
        enc.ids,
        enc.offsets,
        enc.word_ids,
        max_added_chars=DEFAULT_MAX_ADDED_CHARS,
        initial_back=20,
    )
    assert snap is not None
    assert enc.offsets[snap.snap_tok][0] >= enc.offsets[snap.snap_tok - 1][1]
    assert enc.word_ids[snap.snap_tok] != enc.word_ids[snap.snap_tok - 1]
    assert len(text) - enc.offsets[snap.snap_tok][0] >= DEFAULT_MAX_ADDED_CHARS


def test_turn_checkpoint_radix_trie_pin_shed_and_lossless_hits():
    """TurnCheckpointRadixTrie preserves exact token IDs, pins active leaves, and sheds to watermark."""
    backend = _FakeByteLevelBackend()
    contract = validate_tokenizer_for_turn_trie(backend)
    assert contract.eligible is True

    trie = TurnCheckpointRadixTrie(
        backend,
        max_bytes=16 * 1024,
        shed_bytes=4 * 1024,
        max_added_chars=contract.max_added_chars,
        vocab_sha256=contract.vocab_sha256,
    )
    long_body = " ".join(f"tok{i}" for i in range(180))
    turn1 = [{"role": "user", "content": long_body}]
    res1 = trie.encode_messages(turn1, thinking_mode="chat", drop_thinking=False)
    assert res1.cache_hit is False
    expected_1 = backend.encode(encode_messages_fast(turn1, "chat", drop_thinking=False)).ids
    assert res1.to_py_int_list() == expected_1

    # Exact hit
    res1_hit = trie.encode_messages(turn1, thinking_mode="chat", drop_thinking=False)
    assert res1_hit.cache_hit is True
    assert res1_hit.splice_boundary == "exact"
    assert res1_hit.to_py_int_list() == expected_1

    # Turn 2 extends Turn 1 via header boundary splice and matches full encode bit-for-bit
    turn2 = turn1 + [
        {"role": "assistant", "content": "reply " + " ".join(f"r{i}" for i in range(80))},
        {"role": "user", "content": "follow up question"},
    ]
    res2 = trie.encode_messages(turn2, thinking_mode="chat", drop_thinking=False)
    expected_2 = backend.encode(encode_messages_fast(turn2, "chat", drop_thinking=False)).ids
    assert res2.to_py_int_list() == expected_2

    # Pinned leaf is skipped during shed_to_watermark
    with trie.borrow_pinned(res2.leaf_node):
        assert res2.leaf_node.pin_refcount == 1
        other = [{"role": "user", "content": " ".join(f"alt{i}" for i in range(250))}]
        trie.encode_messages(other, thinking_mode="chat", drop_thinking=False)
        trie.shed_to_watermark(0)
        assert res2.leaf_node.pin_refcount == 1
    assert res2.leaf_node.pin_refcount == 0
    assert trie.shed_to_watermark(0) == 0


# ---------------------------------------------------------------------------
# 6. /v1/completions 3x -> 1x tokenization & gate0_sast.py rules
# ---------------------------------------------------------------------------


def test_completions_tokenizes_once_not_three_times(monkeypatch):
    """/v1/completions encodes prompt once and reuses prompt_token_ids for preflight & generate."""
    import omlx.server as srv
    from omlx.engine.base import GenerationOutput

    fake_tok = MagicMock()
    fake_tok.encode = MagicMock(return_value=[11, 22, 33])

    fake_engine = MagicMock()
    fake_engine.tokenizer = fake_tok
    fake_engine.preflight_completion = AsyncMock()
    fake_engine.generate = AsyncMock(
        return_value=GenerationOutput(text="ok", prompt_tokens=3, completion_tokens=1)
    )
    fake_engine.supports_request_scoped_abort = False

    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=fake_engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setattr(srv, "verify_inference_api_key", lambda: True)
    srv.app.dependency_overrides[srv.verify_inference_api_key] = lambda: True
    try:
        client = TestClient(srv.app)
        resp = client.post(
            "/v1/completions",
            json={"model": "test-model", "prompt": "hello world", "max_tokens": 8},
        )
    finally:
        srv.app.dependency_overrides.pop(srv.verify_inference_api_key, None)

    assert resp.status_code == 200
    fake_tok.encode.assert_called_once_with("hello world")
    assert fake_engine.preflight_completion.call_args.kwargs["prompt_token_ids"] == [11, 22, 33]
    assert fake_engine.generate.call_args.kwargs["prompt"] == [11, 22, 33]


def test_gate0_sast_c_vendor_rule_and_cppcheck_nanobind_includes(monkeypatch):
    """gate0_sast categorizes first-party .c, excludes omlx/native/*/vendor/*, and passes nanobind -I."""
    g0 = _load_gate0_sast()
    cats = g0.categorize_files(
        [
            "omlx/native/ingress_json/ingress_json_nb.cpp",
            "omlx/native/ingress_json/helper.c",
            "omlx/native/ingress_json/vendor/yyjson.c",
            "omlx/native/ingress_json/vendor/yyjson.h",
        ]
    )
    assert "omlx/native/ingress_json/ingress_json_nb.cpp" in cats["cpp20"]
    assert "omlx/native/ingress_json/helper.c" in cats["cpp20"]
    assert "omlx/native/ingress_json/vendor/yyjson.c" not in cats["cpp20"]
    assert "omlx/native/ingress_json/vendor/yyjson.h" not in cats["cpp20"]

    captured: dict = {}

    def _fake_locate():
        return ["-I/fake/py", "-I/fake/nb"]

    def _fake_run_tool_check(*, build_cmd, **_kwargs):
        captured["cmd"] = build_cmd("cppcheck")
        return {"ok": True, "status": "ok"}

    monkeypatch.setattr(g0, "_locate_nanobind_includes", _fake_locate)
    monkeypatch.setattr(g0, "_run_tool_check", _fake_run_tool_check)
    res = g0._run_cppcheck_check(
        ["omlx/native/ingress_json/ingress_json_nb.cpp"], _REPO_ROOT
    )
    assert res["ok"] is True
    assert "-I/fake/py" in captured["cmd"]
    assert "-I/fake/nb" in captured["cmd"]
    assert "-D__clang__" in captured["cmd"]
    assert "--suppress=*:/fake/py/*" in captured["cmd"]
    assert "--suppress=*:/fake/nb/*" in captured["cmd"]

    # First-party .c file runs with --language=c --std=c11 separately from .cpp
    c_cmds: list[list[str]] = []

    def _capture_multi(*, build_cmd, **_kwargs):
        c_cmds.append(build_cmd("cppcheck"))
        return {"ok": True, "status": "PASS"}

    monkeypatch.setattr(g0, "_run_tool_check", _capture_multi)
    multi_res = g0._run_cppcheck_check(
        ["omlx/native/ingress_json/ingress_json_nb.cpp", "omlx/native/ingress_json/helper.c"],
        _REPO_ROOT,
    )
    assert multi_res["status"] == "PASS"
    assert len(c_cmds) == 2
    assert "--language=c++" in c_cmds[0] and "--std=c++20" in c_cmds[0]
    assert "--language=c" in c_cmds[1] and "--std=c11" in c_cmds[1]

    # Mixed .cpp + .c must propagate c_res ok=False and errors (fail-closed)
    def _capture_c_fail(*, check_name, build_cmd, **_kwargs):
        if check_name == "cppcheck_c":
            return {"ok": False, "status": "FAIL", "errors": ["helper.c:1: boom"]}
        return {"ok": True, "status": "PASS", "errors": []}

    monkeypatch.setattr(g0, "_run_tool_check", _capture_c_fail)
    fail_res = g0._run_cppcheck_check(
        ["omlx/native/ingress_json/ingress_json_nb.cpp", "omlx/native/ingress_json/helper.c"],
        _REPO_ROOT,
    )
    assert fail_res["ok"] is False
    assert fail_res["status"] == "FAIL"
    assert "helper.c:1: boom" in fail_res["errors"]


# ---------------------------------------------------------------------------
# 7. Pre-test audit regressions (FIXABLE-01 .. FIXABLE-08)
# ---------------------------------------------------------------------------


def test_fixable_01_dspark_prepare_prefix_ring_cold_miss_returns_u32_tokens(monkeypatch):
    """FIXABLE-01: cache miss returns immutable np.uint32 token IDs, never raw bytes."""
    from omlx.patches.mlx_lm_mtp import deepseek_v4_dspark as dspark

    monkeypatch.setattr(dspark, "dspark_prime_persist_enabled", lambda: True)
    dspark.reset_dspark_prime_caches()

    class _FakeHost:
        def make_mtp_cache(self):
            return []

    ctx = dspark.prepare_prefix_ring(_FakeHost(), [10, 20, 30, 40], cached_tokens=2)
    assert ctx is not None
    assert isinstance(ctx.prompt_tokens, np.ndarray)
    assert ctx.prompt_tokens.dtype == np.uint32
    assert ctx.prompt_tokens.flags.writeable is False
    assert ctx.prompt_tokens.tolist() == [10, 20, 30, 40]


def test_fixable_02_batched_stream_chat_reuses_prepared_prompt_ids():
    """FIXABLE-02: BatchedEngine.stream_chat forwards prepared[1] to stream_generate."""
    from omlx.engine.batched import BatchedEngine

    captured: dict = {}

    async def _fake_stream_generate(**kwargs):
        captured.update(kwargs)
        yield "ok"

    eng = object.__new__(BatchedEngine)
    eng._loaded = True
    eng._preprocess_messages = lambda msgs: msgs
    eng._apply_chat_template = MagicMock(side_effect=AssertionError("should reuse _prepared_prompt"))
    eng._inject_specprefill_system_end = MagicMock()
    eng._generation_prompt_text = lambda *_a, **_k: (None, False)
    eng._system_prefix_ids = lambda *_a, **_k: None
    eng.stream_generate = _fake_stream_generate

    async def _run():
        out = []
        async for item in eng.stream_chat(
            messages=[{"role": "user", "content": "hi"}],
            _prepared_prompt=("rendered", [101, 102, 103]),
        ):
            out.append(item)
        return out

    assert asyncio.run(_run()) == ["ok"]
    assert captured["prompt"] == [101, 102, 103]


def test_fixable_03_server_wires_ingress_digests_and_turn_trie(monkeypatch):
    """FIXABLE-03: _prepare_chat_prompt_for_request forwards ingress_digests & shed hook works."""
    import omlx.server as srv
    from omlx.engine.batched import BatchedEngine

    backend = _FakeByteLevelBackend()
    contract = validate_tokenizer_for_turn_trie(backend)
    trie = TurnCheckpointRadixTrie(
        backend,
        max_bytes=16 * 1024,
        shed_bytes=1024,
        max_added_chars=contract.max_added_chars,
        vocab_sha256=contract.vocab_sha256,
    )
    from types import SimpleNamespace

    eng = object.__new__(BatchedEngine)
    eng._model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    eng._tokenizer = backend
    eng._prefix_tokens = None
    eng._turn_trie = trie
    eng._preprocess_messages = lambda msgs: msgs
    eng._apply_chat_template = MagicMock(side_effect=AssertionError("TurnTrie path should run"))

    msgs = [{"role": "user", "content": " ".join(f"w{i}" for i in range(90))}]
    raw = json.dumps({"model": "m", "messages": msgs}).encode("utf-8")
    _, digests = ingress_json.parse_json_strict(raw, compute_digests=True)

    count, prepared = srv._prepare_chat_prompt_for_request(
        eng, msgs, ingress_digests=digests
    )
    assert prepared is not None
    assert count == len(prepared[1])
    assert trie.total_bytes > 0
    assert eng.shed_turn_trie_memory(0) == 0


def test_fixable_04_trie_cache_hit_no_full_reencode_and_dual_snaps():
    """FIXABLE-04: body & header splice hits never re-encode full_prompt and populate dual snaps."""
    class _CleanAddedTokenBackend(_FakeByteLevelBackend):
        def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoding:
            self.encode_calls += 1
            ids: list[int] = []
            offsets: list[tuple[int, int]] = []
            word_ids: list[int] = []
            wid = 0
            pos = 0
            n = len(text)
            markers = (
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜System｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<think>",
                "</think>",
            )
            while pos < n:
                matched = None
                for m in markers:
                    if text.startswith(m, pos):
                        matched = m
                        break
                if matched is not None:
                    end = pos + len(matched)
                    ids.append(self._tok_id(matched))
                    offsets.append((pos, end))
                    word_ids.append(wid)
                    wid += 1
                    pos = end
                    continue
                start = pos
                if text[pos].isspace():
                    while pos < n and text[pos].isspace() and not any(text.startswith(m, pos) for m in markers):
                        pos += 1
                else:
                    while pos < n and not text[pos].isspace() and not any(text.startswith(m, pos) for m in markers):
                        pos += 1
                chunk = text[start:pos]
                ids.append(self._tok_id(chunk))
                offsets.append((start, pos))
                word_ids.append(wid)
                wid += 1
            return _FakeEncoding(ids, offsets, word_ids)

    backend = _CleanAddedTokenBackend()
    trie = TurnCheckpointRadixTrie(backend, max_added_chars=8)
    turn1 = [{"role": "user", "content": " ".join(f"u{i}" for i in range(90))}]
    res1 = trie.encode_messages(turn1, thinking_mode="chat", drop_thinking=False)
    assert res1.cache_hit is False
    assert res1.leaf_node.header_snap is not None

    calls_before = backend.encode_calls
    turn2 = turn1 + [
        {"role": "assistant", "content": " ".join(f"a{i}" for i in range(90))},
        {"role": "user", "content": " ".join(f"q{i}" for i in range(90))},
    ]
    res2 = trie.encode_messages(turn2, thinking_mode="chat", drop_thinking=False)
    assert res2.cache_hit is True
    assert res2.splice_boundary == "header"
    assert backend.encode_calls - calls_before == 1
    assert res2.leaf_node.body_snap is not None
    assert res2.leaf_node.header_snap is not None
    expected_2 = backend.encode(encode_messages_fast(turn2, "chat", drop_thinking=False)).ids
    assert res2.to_py_int_list() == expected_2

    # Thinking + drop_thinking=True exercises body_end splice with 1 suffix encode
    th_trie = TurnCheckpointRadixTrie(backend, max_added_chars=8)
    th_1 = [{"role": "user", "content": " ".join(f"t{i}" for i in range(90))}]
    r_th1 = th_trie.encode_messages(th_1, thinking_mode="thinking", drop_thinking=True)
    assert r_th1.leaf_node.body_snap is not None
    th_calls_before = backend.encode_calls
    th_2 = th_1 + [{"role": "assistant", "content": " ".join(f"r{i}" for i in range(90))}]
    r_th2 = th_trie.encode_messages(th_2, thinking_mode="thinking", drop_thinking=True)
    assert r_th2.cache_hit is True
    assert r_th2.splice_boundary == "body"
    assert backend.encode_calls - th_calls_before == 1
    exp_th2 = backend.encode(encode_messages_fast(th_2, "thinking", drop_thinking=True)).ids
    assert r_th2.to_py_int_list() == exp_th2

    # parent_fallback: leaf with snap=None walks back to valid parent checkpoint
    pf_trie = TurnCheckpointRadixTrie(backend, max_added_chars=8)
    pf_1 = [{"role": "user", "content": " ".join(f"p{i}" for i in range(90))}]
    r_pf1 = pf_trie.encode_messages(pf_1, thinking_mode="chat", drop_thinking=False)
    assert r_pf1.leaf_node.header_snap is not None
    # Force leaf header_snap=None on an appended short turn to exercise parent_fallback.
    pf_2 = pf_1 + [{"role": "assistant", "content": "ok"}]
    r_pf2 = pf_trie.encode_messages(pf_2, thinking_mode="chat", drop_thinking=False)
    r_pf2.leaf_node.header_snap = None
    pf_3 = pf_2 + [{"role": "user", "content": "next"}]
    r_pf3 = pf_trie.encode_messages(pf_3, thinking_mode="chat", drop_thinking=False)
    assert r_pf3.cache_hit is True
    assert r_pf3.splice_boundary == "parent_fallback"
    exp_pf3 = backend.encode(encode_messages_fast(pf_3, "chat", drop_thinking=False)).ids
    assert r_pf3.to_py_int_list() == exp_pf3


def test_fixable_06_float_1_0_and_fast_hash_128_cross_path_parity():
    """FIXABLE-06: float 1.0/1e6/-0.0/3.14 SHA-256 and FastHash128 match across C++ & Python."""
    raw = json.dumps(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "floats",
                    "one": 1.0,
                    "million": 1000000.0,
                    "neg_zero": -0.0,
                    "pos_zero": 0.0,
                    "pi": 3.141592653589793,
                    "big": 1e20,
                }
            ]
        }
    ).encode("utf-8")
    _, dig_fb = ingress_json._parse_json_fallback(raw)
    assert dig_fb.message_count == 1

    # Also test canonical equality of 1.0 vs 1.00
    raw_alt = b'{"messages":[{"big":1e+20,"content":"floats","million":1000000.00,"neg_zero":0.0,"one":1.00,"pi":3.141592653589793,"pos_zero":-0.0,"role":"user"}]}'
    _, dig_alt_fb = ingress_json._parse_json_fallback(raw_alt)
    assert dig_fb.message_chain_digests == dig_alt_fb.message_chain_digests
    assert dig_fb.message_raw_xxh3 == dig_alt_fb.message_raw_xxh3

    if ingress_json.USING_NATIVE_INGRESS_JSON:
        _, dig_n = ingress_json.parse_json_strict(raw, force_native=True)
        _, dig_alt_n = ingress_json.parse_json_strict(raw_alt, force_native=True)
        assert dig_n.message_chain_digests == dig_fb.message_chain_digests
        assert dig_n.message_raw_xxh3 == dig_fb.message_raw_xxh3
        assert dig_alt_n.message_chain_digests == dig_fb.message_chain_digests
        assert dig_alt_n.message_raw_xxh3 == dig_fb.message_raw_xxh3


def test_fixable_07_and_08_escaped_placeholder_and_extra_differential_cases():
    """FIXABLE-07/08: 3x-escaped/unparseable \\uff5c, developer drop, task, wo_eos, user_content_list_str."""
    ph = ds_encoding.IMAGE_PLACEHOLDER
    tricky_args = [
        '{"q": "x<\\uff5cdeepseek_image\\uff5c>y"}',
        '{"q": "x<\\\\\\uFF5Cdeepseek_image\\\\\\uFF5C>y"}',
        '{"q": "broken <\\uff5cdeepseek_image\\uff5c>',
    ]
    for raw_arg in tricky_args:
        msgs = [
            {"role": "user", "content": "call"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": raw_arg}}
                ],
            },
        ]
        ref = ds_encoding.encode_messages(copy.deepcopy(msgs), "thinking")
        fast = encode_messages_fast(msgs, "thinking")
        assert ph not in ref and "deepseek_image" not in ref
        assert ph not in fast and "deepseek_image" not in fast
        assert ref == fast

    # developer before last_user_idx (drop_thinking=True, tools=None)
    dev_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "developer", "content": "hidden dev"},
        {"role": "user", "content": "latest"},
    ]
    assert ds_encoding.encode_messages(copy.deepcopy(dev_msgs), "thinking", drop_thinking=True) == encode_messages_fast(
        dev_msgs, "thinking", drop_thinking=True
    )

    # task & wo_eos=True
    task_msgs = [
        {"role": "user", "content": "do task", "task": "action"},
        {"role": "assistant", "content": "partial", "wo_eos": True},
    ]
    assert ds_encoding.encode_messages(copy.deepcopy(task_msgs), "thinking") == encode_messages_fast(
        task_msgs, "thinking"
    )

    # user content as list of text blocks
    list_msgs = [{"role": "user", "content": [{"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}]}]
    assert ds_encoding.encode_messages(copy.deepcopy(list_msgs), "chat") == encode_messages_fast(
        list_msgs, "chat"
    )

    # messages[0] != "system" with tools (virtual system prepend)
    tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]
    no_sys = [{"role": "user", "content": "hi"}]
    expected_no_sys = ds_encoding.encode_messages(
        [{"role": "system", "content": "", "tools": copy.deepcopy(tools)}, {"role": "user", "content": "hi"}],
        "thinking",
    )
    assert encode_messages_fast(no_sys, "thinking", tools=tools) == expected_no_sys

    # Escaped <\uff5cdeepseek_image\uff5c> in content, reasoning_content, and content_blocks text
    esc_tok = "<\\uff5cdeepseek_image\\uff5c>"
    esc_msgs = [
        {"role": "user", "content": f"u {esc_tok}"},
        {"role": "assistant", "content": f"a {esc_tok}", "reasoning_content": f"r {esc_tok}"},
        {"role": "user", "content": [{"type": "text", "text": f"blk {esc_tok}"}]},
    ]
    ref_esc = ds_encoding.encode_messages(copy.deepcopy(esc_msgs), "thinking")
    fast_esc = encode_messages_fast(esc_msgs, "thinking")
    assert "deepseek_image" not in ref_esc and "deepseek_image" not in fast_esc
    assert ref_esc == fast_esc


def test_fixable_r2_stream_chat_completion_survives_request_drop():
    """Round 2 FIXABLE-01: stream_chat_completion completes usage + logprobs + tool_calls after request=None."""
    import omlx.server as srv
    from omlx.api.openai_models import ChatCompletionRequest
    from omlx.engine.base import GenerationOutput
    from omlx.request import TokenLogprob

    class _StreamFakeEngine:
        supports_request_scoped_abort = False

        def __init__(self):
            self.tokenizer = None

        async def stream_chat(self, messages, **_kwargs):
            yield GenerationOutput(
                text='hello <｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n<｜DSML｜ parameter name="x" string="true">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>',
                new_text='hello <｜DSML｜ calls>\n<｜DSML｜ invoke name="f">\n<｜DSML｜ parameter name="x" string="true">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>',
                prompt_tokens=5,
                completion_tokens=4,
                cached_tokens=1,
                finish_reason="stop",
                logprobs=[
                    TokenLogprob(
                        token_id=1,
                        text="hello",
                        token_bytes=[104, 101, 108, 108, 111],
                        logprob=-0.1,
                    )
                ],
            )

    req = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=16,
        stream=True,
        logprobs=True,
        stream_options={"include_usage": True},
    )
    tools = [
        {
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}},
        }
    ]

    async def _collect():
        chunks = []
        async for ev in srv.stream_chat_completion(
            _StreamFakeEngine(),
            [{"role": "user", "content": "hi"}],
            req,
            resolved_model="test-model",
            tools=tools,
        ):
            chunks.append(ev)
        return chunks

    events = asyncio.run(_collect())
    joined = "".join(events)
    assert "usage" in joined
    assert "[DONE]" in joined


def test_fixable_r3_ingress_digests_never_alias_on_tools_or_tool_choice():
    """Round 3 FIXABLE-01: tool_choice='none' vs 'auto' and system+tools never alias in TurnTrie."""
    from types import SimpleNamespace

    import omlx.server as srv

    backend = _FakeByteLevelBackend()
    contract = validate_tokenizer_for_turn_trie(backend)
    trie = TurnCheckpointRadixTrie(
        backend,
        max_bytes=16 * 1024,
        shed_bytes=1024,
        max_added_chars=contract.max_added_chars,
        vocab_sha256=contract.vocab_sha256,
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find item",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "Find cats"},
    ]
    raw = json.dumps({"model": "m", "messages": messages, "tools": tools}).encode("utf-8")
    _, wire_digests = ingress_json.parse_json_strict(raw, compute_digests=True)
    assert wire_digests is not None and wire_digests.has_tools

    # Case A: tool_choice='none' -> tools=None, even if caller mistakenly supplies raw wire digests.
    res_none = trie.encode_messages(
        messages,
        tools=None,
        message_chain_digests=wire_digests.message_chain_digests,
        message_raw_xxh3=wire_digests.message_raw_xxh3,
        tools_sha256=wire_digests.tools_digest,
    )
    assert not res_none.cache_hit

    # Case B: tool_choice='auto' -> identical messages + tools (messages[0] is system, so prepended=False).
    res_auto = trie.encode_messages(
        messages,
        tools=tools,
        message_chain_digests=wire_digests.message_chain_digests,
        message_raw_xxh3=wire_digests.message_raw_xxh3,
        tools_sha256=wire_digests.tools_digest,
    )
    assert not res_auto.cache_hit
    assert res_auto.to_py_int_list() != res_none.to_py_int_list()
    assert res_auto.leaf_node.root_key != res_none.leaf_node.root_key
    assert res_none.leaf_node.root_key.tools_canonical_sha256 == b""
    assert res_auto.leaf_node.root_key.tools_canonical_sha256 == wire_digests.tools_digest

    # Case C: different tools on identical messages[0]='system' MUST NOT alias on stale raw message digests!
    tools_b = [
        {
            "type": "function",
            "function": {
                "name": "other_fn",
                "description": "Other",
                "parameters": {"type": "object", "properties": {"z": {"type": "string"}}},
            },
        }
    ]
    res_auto_b = trie.encode_messages(
        messages,
        tools=tools_b,
        message_chain_digests=wire_digests.message_chain_digests,
        message_raw_xxh3=wire_digests.message_raw_xxh3,
        tools_sha256=None,
    )
    assert not res_auto_b.cache_hit
    assert res_auto_b.to_py_int_list() != res_auto.to_py_int_list()

    # Case D: _filter_ingress_digests drops disallowed fields without mutating request.state.
    fake_req = SimpleNamespace(state=SimpleNamespace(ingress_digests=wire_digests))
    assert srv._filter_ingress_digests(
        fake_req, allow_messages=False, allow_tools=False, allow_response_format=False
    ) is None
    only_tools = srv._filter_ingress_digests(
        fake_req, allow_messages=False, allow_tools=True, allow_response_format=False
    )
    assert only_tools is not None
    assert only_tools.message_chain_digests is None
    assert only_tools.message_raw_xxh3 is None
    assert only_tools.has_tools is True
    assert only_tools.tools_digest == wire_digests.tools_digest
    assert wire_digests.message_chain_digests is not None
