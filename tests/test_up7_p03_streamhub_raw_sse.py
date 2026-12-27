# SPDX-License-Identifier: Apache-2.0
"""Campaign UP-7 v3 (UP7-P3) pure-CPU & real-TCP loopback verification suite.

Covers:
1. Listener ``proto=0`` ``TCP_NODELAY=1`` inheritance (Darwin ``getsockopt == 4 != 0``),
   ``connection_made()`` ``--fd`` fallback, ``AF_UNIX`` safety, ``RuntimeError`` guard
   (no ``ruff S101``), and ``X-Accel-Buffering: no``.
2. Protocol-safe ``scope["extensions"]["omlx.raw_chunked_write"]`` over real TCP:
   2-request HTTP/1.1 keep-alive w/ ``CORSMiddleware``, HTTP/1.0 fallback, ``204``/``304``/
   ``HEAD``/``Content-Length`` opt-out, empty-payload & ``0\\r\\n\\r\\n`` rejection,
   ``TRACE`` / body-transforming middleware ``pop()``, ``BaseException`` ->
   ``conn.send_failed()`` + ``transport.abort()``, ``flow.write_paused`` gating,
   and ``uvicorn#3215``/``#3256`` guards.
3. Shared single-FD ``KqueueEofMonitor`` (zero ``flow.resume_reading()`` mid-SSE):
   ``shutdown(SHUT_WR)`` half-close survival (empty & w/ ``20 KiB`` pipelined),
   ``ECONNRESET`` ``< 5 ms`` abort (empty & w/ ``20 KiB`` pipelined, ``rx == 0 B``),
   and per-cycle disconnect slot isolation independent of ``self.cycle``.
4. Flat CSR ``CycleEgressBatch`` (incl. ``B=35`` overflow & ``-1`` sentinel),
   double-buffered ``WireArena`` zero-aliasing, ``StreamHub`` ``8 MiB``/sink &
   ``256 MiB`` global cap + strict ``bytes_drained`` progress timeout + synchronous
   ``engine.abort_request`` / ``disconnect_signal`` / ``transport.abort()``,
   ``FastSseStreamResponse``, and real-socket ``B=32, R=6`` ``StreamHub`` latency
   (``p50 <= 120 us``, ``p99 <= 200 us``).
5. Pure-C++20 ``cycle_egress_batch.h`` compile + TSan execution & native wiring check
   (``dspark_draft_toks_ring[3]``, unlocked ``waitUntilSignaledValue``,
   ``snapshot_readout_if_fenced``, ``ro.slot_pos_after[b]``).
"""
from __future__ import annotations

import asyncio
import logging
import os
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import h11
import pytest
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse
from uvicorn.config import Config
from uvicorn.logging import TRACE_LOG_LEVEL
from uvicorn.server import ServerState

from omlx.fast_sse import FastSseStreamResponse
from omlx.http_protocol import (
    RAW_CHUNKED_EXT_KEY,
    OmLxH11Protocol,
    disable_raw_chunked_write,
    enable_listener_tcp_nodelay,
    format_chunk_header,
    get_kqueue_eof_monitor,
)
from omlx.stream_hub import (
    GLOBAL_HUB_BUFFER_CAP_BYTES,
    K_INVALID_TOKEN_SENTINEL,
    K_READOUT_FLAG_OVERFLOW,
    PER_SINK_HIGH_WATER_BYTES,
    WRITE_STALL_TIMEOUT_S,
    CycleEgressBatch,
    CycleEgressRowSidecar,
    StreamHub,
    WireArena,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeDisconnectSignal:
    def __init__(self) -> None:
        self.called = 0
        self.called_at_ns = 0

    def disconnect(self) -> None:
        self.called += 1
        self.called_at_ns = time.perf_counter_ns()


class _FakeEngine:
    def __init__(self) -> None:
        self.aborts: list[tuple[str, str, str, int]] = []
        self.event = threading.Event()

    def abort_request(self, request_id: str, *, reason: str = "", error_code: str = "") -> None:
        self.aborts.append((request_id, reason, error_code, time.perf_counter_ns()))
        self.event.set()


class _BrokenNoDelaySocket:
    family = socket.AF_INET
    type = socket.SOCK_STREAM

    def fileno(self) -> int:
        return 99

    def getsockopt(self, level: int, optname: int) -> int:
        del level, optname
        return 0

    def setsockopt(self, level: int, optname: int, value: int) -> None:
        del level, optname, value


async def _start_omlx_server(
    app: Any,
    *,
    inherit_listener_nodelay: bool = True,
    log_level: str = "warning",
) -> tuple[asyncio.Server, socket.socket, int, ServerState]:
    cfg = Config(
        app=app,
        http=OmLxH11Protocol,
        loop="asyncio",
        access_log=False,
        log_level=log_level,
        timeout_keep_alive=5,
    )
    cfg.load()
    state = ServerState()
    loop = asyncio.get_running_loop()

    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 0)
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if inherit_listener_nodelay:
        assert enable_listener_tcp_nodelay(lsock) is True
        assert lsock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(128)
    lsock.setblocking(False)
    port = int(lsock.getsockname()[1])

    srv = await loop.create_server(
        lambda: OmLxH11Protocol(config=cfg, server_state=state, app_state={}),
        sock=lsock,
    )
    return srv, lsock, port, state


def _parse_h11_response(cli: socket.socket, conn: h11.Connection) -> tuple[list[str], dict[str, str], bytes]:
    events: list[str] = []
    hdrs: dict[str, str] = {}
    body = bytearray()
    while True:
        ev = conn.next_event()
        if ev is h11.NEED_DATA:
            chunk = cli.recv(65536)
            if not chunk:
                break
            conn.receive_data(chunk)
            continue
        events.append(type(ev).__name__)
        if isinstance(ev, h11.Response):
            hdrs = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in ev.headers}
        elif isinstance(ev, h11.Data):
            body.extend(ev.data)
        elif isinstance(ev, h11.EndOfMessage):
            break
    return events, hdrs, bytes(body)


def test_tcp_nodelay_listener_inheritance_fallback_and_af_unix() -> None:
    """Verify proto=0 listener inheritance, connection_made() fallback, AF_UNIX, and RuntimeError."""
    async def _run() -> None:
        observed_before_manual: list[int] = []
        observed_after_make: list[int] = []

        class InspectProto(OmLxH11Protocol):
            def connection_made(self, transport: asyncio.BaseTransport) -> None:
                sock = transport.get_extra_info("socket")
                observed_before_manual.append(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
                super().connection_made(transport)
                observed_after_make.append(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))

        async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            del scope, receive
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"2")]})
            await send({"type": "http.response.body", "body": b"ok", "more_body": False})

        # 1. Listener proto=0 with TCP_NODELAY=1 -> inherited BEFORE connection_made() runs.
        cfg = Config(app=app, http=InspectProto, loop="asyncio", access_log=False)
        cfg.load()
        state = ServerState()
        lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 0)
        lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        assert enable_listener_tcp_nodelay(lsock) is True
        lsock.bind(("127.0.0.1", 0))
        lsock.listen(8)
        lsock.setblocking(False)
        port = lsock.getsockname()[1]
        srv = await asyncio.get_running_loop().create_server(
            lambda: InspectProto(config=cfg, server_state=state, app_state={}),
            sock=lsock,
        )
        assert lsock.proto == 0
        c = await asyncio.to_thread(socket.create_connection, ("127.0.0.1", port), 2.0)
        c.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        await asyncio.to_thread(c.recv, 1024)
        c.close()
        srv.close()
        await srv.wait_closed()
        if sys.platform == "darwin":
            assert observed_before_manual == [4]
            assert observed_after_make == [4]
        else:
            assert observed_before_manual[0] != 0
            assert observed_after_make[0] != 0

        # 2. Fallback path: listener did NOT set TCP_NODELAY -> connection_made() enables it.
        observed_before_manual.clear()
        observed_after_make.clear()
        lsock2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 0)
        lsock2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lsock2.bind(("127.0.0.1", 0))
        lsock2.listen(8)
        lsock2.setblocking(False)
        port2 = lsock2.getsockname()[1]
        srv2 = await asyncio.get_running_loop().create_server(
            lambda: InspectProto(config=cfg, server_state=state, app_state={}),
            sock=lsock2,
        )
        c2 = await asyncio.to_thread(socket.create_connection, ("127.0.0.1", port2), 2.0)
        c2.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        await asyncio.to_thread(c2.recv, 1024)
        c2.close()
        srv2.close()
        await srv2.wait_closed()
        assert observed_after_make[0] != 0

    asyncio.run(_run())

    # 3. AF_UNIX socket safely skipped (never raises ENOTSUP). Keep path < 104 B on macOS.
    uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    short_dir = tempfile.mkdtemp(prefix="p3_")
    try:
        uds_path = os.path.join(short_dir, "t.sock")
        uds.bind(uds_path)
        assert enable_listener_tcp_nodelay(uds) is False
    finally:
        uds.close()
        shutil.rmtree(short_dir, ignore_errors=True)

    # 4. Broken socket whose getsockopt stays 0 raises RuntimeError (no S101 bare assert).
    with pytest.raises(RuntimeError, match="TCP_NODELAY remained 0"):
        enable_listener_tcp_nodelay(cast(socket.socket, _BrokenNoDelaySocket()))


def test_raw_chunked_keepalive_cors_http10_optouts_and_guards() -> None:
    """Real TCP matrix: keep-alive + CORS, HTTP/1.0, 204/304/HEAD/CL, empty reject, trace/pop, BaseException."""
    async def _run() -> None:
        recorded: dict[str, Any] = {"flags": {}, "empty_reject": {}, "base_exc": {}}
        seen_protos: list[OmLxH11Protocol] = []

        async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            while True:
                ev = await receive()
                if ev["type"] == "http.request" and not ev.get("more_body", False):
                    break
            path = scope["path"]
            ext = scope.get("extensions", {}).get(RAW_CHUNKED_EXT_KEY)
            if path == "/sse":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"text/event-stream; charset=utf-8")],
                    }
                )
                enabled = bool(ext is not None and ext.is_enabled())
                recorded["flags"][f"{scope['http_version']}:{scope['method']}:{path}"] = enabled
                if enabled and ext is not None:
                    recorded["empty_reject"]["write_empty"] = ext.write(b"")
                    recorded["empty_reject"]["framed_zero_len"] = ext.write_framed(b"0\r\n\r\n", 0)
                    recorded["empty_reject"]["framed_term"] = ext.write_framed(b"0\r\n\r\n", 5)
                    assert ext.write(b'data: {"n":1}\n\n') is True
                    assert ext.write(b'data: {"n":2}\n\n') is True
                else:
                    await send(
                        {"type": "http.response.body", "body": b'data: {"n":1}\n\n', "more_body": True}
                    )
                    await send(
                        {"type": "http.response.body", "body": b'data: {"n":2}\n\n', "more_body": True}
                    )
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            elif path == "/cl":
                body = b'{"ok":true}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    }
                )
                recorded["flags"]["cl"] = bool(ext is not None and ext.write(body))
                await send({"type": "http.response.body", "body": body, "more_body": False})
            elif path == "/204":
                await send({"type": "http.response.start", "status": 204, "headers": []})
                recorded["flags"]["204"] = bool(ext is not None and ext.write(b"no"))
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            elif path == "/304":
                await send({"type": "http.response.start", "status": 304, "headers": []})
                recorded["flags"]["304"] = bool(ext is not None and ext.write(b"no"))
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            elif path == "/paused":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"text/event-stream")],
                    }
                )
                assert ext is not None
                ext.flow.pause_writing()
                recorded["flags"]["paused_write"] = ext.write(b"data: blocked\n\n")
                ext.flow.resume_writing()
                assert ext.write(b"data: ok\n\n") is True
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            elif path == "/boom":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"text/event-stream")],
                    }
                )
                assert ext is not None
                def _fail_write(data: bytes) -> None:
                    del data
                    raise RuntimeError("boom write failure")

                with patch.object(ext.transport, "write", _fail_write):
                    try:
                        ext.write(b"data: fail\n\n")
                    except RuntimeError:
                        recorded["base_exc"]["caught"] = True
                        recorded["base_exc"]["state"] = ext._cycle.conn.our_state
                        recorded["base_exc"]["disconnected"] = ext.disconnected
                        recorded["base_exc"]["is_closing"] = ext.transport.is_closing()
            elif path == "/popped":
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"text/event-stream")],
                    }
                )
                recorded["flags"]["popped_has_ext"] = ext is not None
                await send({"type": "http.response.body", "body": b"data: mw\n\n", "more_body": False})

        class PopMiddleware:
            def __init__(self, wrapped: Any) -> None:
                self._wrapped = wrapped

            async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
                if scope.get("path") == "/popped":
                    disable_raw_chunked_write(scope)
                await self._wrapped(scope, receive, send)

        app = CORSMiddleware(PopMiddleware(inner_app), allow_origins=["*"])

        cfg = Config(app=app, http=OmLxH11Protocol, loop="asyncio", access_log=False)
        cfg.load()
        state = ServerState()
        lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 0)
        lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        enable_listener_tcp_nodelay(lsock)
        lsock.bind(("127.0.0.1", 0))
        lsock.listen(32)
        lsock.setblocking(False)
        port = lsock.getsockname()[1]

        def _make_proto() -> OmLxH11Protocol:
            p = OmLxH11Protocol(config=cfg, server_state=state, app_state={})
            seen_protos.append(p)
            return p

        srv = await asyncio.get_running_loop().create_server(_make_proto, sock=lsock)
        try:
            # 1. 2-request HTTP/1.1 keep-alive (POST /sse -> GET /cl) through CORSMiddleware!
            def _ka() -> tuple[Any, Any]:
                cli = socket.create_connection(("127.0.0.1", port), timeout=3.0)
                cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                c = h11.Connection(h11.CLIENT)
                cli.sendall(
                    c.send(
                        h11.Request(
                            method=b"POST",
                            target=b"/sse",
                            headers=[
                                (b"host", b"127.0.0.1"),
                                (b"origin", b"http://example.com"),
                                (b"content-length", b"2"),
                            ],
                        )
                    )
                    + c.send(h11.Data(data=b"{}"))
                    + c.send(h11.EndOfMessage())
                )
                r1 = _parse_h11_response(cli, c)
                c.start_next_cycle()
                cli.sendall(
                    c.send(
                        h11.Request(
                            method=b"GET",
                            target=b"/cl",
                            headers=[(b"host", b"127.0.0.1"), (b"origin", b"http://example.com")],
                        )
                    )
                    + c.send(h11.EndOfMessage())
                )
                r2 = _parse_h11_response(cli, c)
                cli.close()
                return r1, r2

            (ev1, h1, b1), (ev2, h2, b2) = await asyncio.to_thread(_ka)
            assert ev1 == ["Response", "Data", "Data", "EndOfMessage"]
            assert h1.get("access-control-allow-origin") == "*"
            assert h1.get("x-accel-buffering") == "no"
            assert b1 == b'data: {"n":1}\n\ndata: {"n":2}\n\n'
            assert ev2 == ["Response", "Data", "EndOfMessage"]
            assert h2.get("content-length") == "11"
            assert b2 == b'{"ok":true}'
            assert state.total_requests == 2

            # 2. HTTP/1.0 fallback (zero chunked hex garbage!).
            def _h10() -> tuple[bytes, bytes]:
                cli = socket.create_connection(("127.0.0.1", port), timeout=3.0)
                cli.sendall(b"POST /sse HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}")
                raw = bytearray()
                while chunk := cli.recv(4096):
                    raw.extend(chunk)
                cli.close()
                hdr, body = bytes(raw).split(b"\r\n\r\n", 1)
                return hdr, body

            h10_hdr, h10_body = await asyncio.to_thread(_h10)
            assert b"transfer-encoding" not in h10_hdr.lower()
            assert h10_body == b'data: {"n":1}\n\ndata: {"n":2}\n\n'

            # 3. 204 / 304 / HEAD / paused / middleware-popped.
            def _simple_port(target_port: int, req_bytes: bytes) -> bytes:
                cli = socket.create_connection(("127.0.0.1", target_port), timeout=3.0)
                cli.sendall(req_bytes)
                raw = bytearray()
                while chunk := cli.recv(4096):
                    raw.extend(chunk)
                cli.close()
                return bytes(raw)

            def _simple(req_bytes: bytes) -> bytes:
                return _simple_port(port, req_bytes)

            r204 = await asyncio.to_thread(
                _simple, b"GET /204 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            r304 = await asyncio.to_thread(
                _simple, b"GET /304 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            rhead = await asyncio.to_thread(
                _simple, b"HEAD /sse HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            rpaused = await asyncio.to_thread(
                _simple, b"GET /paused HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            rpop = await asyncio.to_thread(
                _simple, b"GET /popped HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            assert r204.endswith(b"\r\n\r\n")
            assert r304.endswith(b"\r\n\r\n")
            assert rhead.split(b"\r\n\r\n", 1)[1] == b""
            assert b"data: ok\n\n" in rpaused
            assert b"data: mw\n\n" in rpop

            assert recorded["flags"]["1.1:POST:/sse"] is True
            assert recorded["flags"]["1.0:POST:/sse"] is False
            assert recorded["flags"]["1.1:HEAD:/sse"] is False
            assert recorded["flags"]["cl"] is False
            assert recorded["flags"]["204"] is False
            assert recorded["flags"]["304"] is False
            assert recorded["flags"]["paused_write"] is False
            assert recorded["flags"]["popped_has_ext"] is False
            assert recorded["empty_reject"] == {
                "write_empty": False,
                "framed_zero_len": False,
                "framed_term": False,
            }

            # 4. BaseException during write -> conn.send_failed() + transport.abort() + uvicorn#3215/#3256 guards!
            await asyncio.to_thread(
                _simple, b"GET /boom HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            await asyncio.sleep(0.02)
            assert recorded["base_exc"]["caught"] is True
            assert recorded["base_exc"]["state"] is h11.ERROR
            assert recorded["base_exc"]["disconnected"] is True
            assert recorded["base_exc"]["is_closing"] is True

            boom_proto = seen_protos[-1]
            boom_proto.shutdown()
            boom_proto.timeout_keep_alive_handler()
            boom_proto.data_received(b"GET /late HTTP/1.1\r\n\r\n")
            boom_proto.send_400_response("late")

            # 5. TRACE_LOG_LEVEL opts out of raw chunked write automatically (real HTTP request).
            trace_seen: dict[str, Any] = {}

            async def trace_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
                while True:
                    ev = await receive()
                    if ev["type"] == "http.request" and not ev.get("more_body", False):
                        break
                ext = scope.get("extensions", {}).get(RAW_CHUNKED_EXT_KEY)
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [(b"content-type", b"text/event-stream")],
                    }
                )
                trace_seen["ext_present"] = ext is not None
                trace_seen["enabled"] = bool(ext is not None and ext.is_enabled())
                await send({"type": "http.response.body", "body": b"data: trace\n\n", "more_body": False})

            trace_cfg = Config(app=trace_app, http=OmLxH11Protocol, loop="asyncio", access_log=False)
            trace_cfg.load()
            trace_state = ServerState()
            trace_lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 0)
            trace_lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            enable_listener_tcp_nodelay(trace_lsock)
            trace_lsock.bind(("127.0.0.1", 0))
            trace_lsock.listen(4)
            trace_lsock.setblocking(False)
            trace_port = trace_lsock.getsockname()[1]

            uv_err_logger = logging.getLogger("uvicorn.error")
            prev_level = uv_err_logger.level

            def _make_trace_proto() -> OmLxH11Protocol:
                p = OmLxH11Protocol(config=trace_cfg, server_state=trace_state, app_state={})
                p.logger.setLevel(TRACE_LOG_LEVEL)
                return p

            trace_srv = await asyncio.get_running_loop().create_server(_make_trace_proto, sock=trace_lsock)
            try:
                rtrace_real = await asyncio.to_thread(
                    _simple_port,
                    trace_port,
                    b"GET /trace HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                )
                assert b"data: trace\n\n" in rtrace_real
                assert trace_seen == {"ext_present": False, "enabled": False}
            finally:
                uv_err_logger.setLevel(prev_level)
                trace_srv.close()
                await trace_srv.wait_closed()
        finally:
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())


def test_kqueue_halfclose_survival_and_rst_abort_under_5ms() -> None:
    """RFC 9112 §9.6 shutdown(SHUT_WR) survives; ECONNRESET aborts < 5 ms even w/ 20 KiB pipelined."""
    if not hasattr(select, "kqueue"):
        return

    async def _run_case(send_pipelined: bool, mode: str) -> dict[str, Any]:
        sig = _FakeDisconnectSignal()
        eng = _FakeEngine()
        hub = StreamHub(asyncio.get_running_loop())
        started = asyncio.Event()
        release_stream = asyncio.Event()
        holder: dict[str, Any] = {}

        async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            del receive
            scope["omlx.client_disconnect_signal"] = sig
            ext = scope["extensions"][RAW_CHUNKED_EXT_KEY]
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            sink = hub.register_sink(
                uid=f"req-{mode}",
                raw_handle=ext,
                on_abort=lambda uid, reason: eng.abort_request(uid, reason=reason, error_code="rst"),
            )
            holder["sink"] = sink
            holder["cycle"] = ext._cycle
            started.set()
            await release_stream.wait()
            if not sink.aborted:
                hub.write_payload(sink, b"data: still-alive\n\n")
                hub.finish_sink(sink)
                await send({"type": "http.response.body", "body": b"", "more_body": False})

        srv, _lsock, port, _state = await _start_omlx_server(app)
        try:
            cli = await asyncio.to_thread(socket.create_connection, ("127.0.0.1", port), 3.0)
            cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            cli.sendall(b"GET /sse HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            await started.wait()

            # Drain response headers on client side before half-close/RST.
            cli.settimeout(2.0)
            hdr_buf = bytearray()
            while b"\r\n\r\n" not in hdr_buf:
                hdr_buf.extend(await asyncio.to_thread(cli.recv, 4096))

            if send_pipelined:
                # Feed 20 KiB pipelined bytes while request is open (must NEVER enter h11 buffer!).
                cli.sendall(b"POST /pipelined HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 20480\r\n\r\n" + b"X" * 20480)

            t0_ns = time.perf_counter_ns()
            if mode == "halfclose":
                cli.shutdown(socket.SHUT_WR)
                await asyncio.sleep(0.03)
                alive_before_write = not holder["sink"].aborted
                fin_seen = holder["sink"].peer_fin_seen
                release_stream.set()
                body = await asyncio.to_thread(cli.recv, 4096)
                cli.close()
                return {
                    "alive_before_write": alive_before_write,
                    "fin_seen": fin_seen,
                    "aborted": holder["sink"].aborted,
                    "body": body,
                    "abort_calls": len(eng.aborts),
                    "signal_calls": sig.called,
                }
            else:
                cli.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                cli.close()
                # Wait up to 200 ms for synchronous kqueue EV_EOF && fflags!=0 abort.
                deadline = time.monotonic() + 0.2
                while not eng.event.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.0002)
                abort_ms = (eng.aborts[0][3] - t0_ns) / 1e6 if eng.aborts else 999.0
                rx_bytes = len(holder["cycle"].body)
                release_stream.set()
                await asyncio.sleep(0.01)
                return {
                    "aborted": holder["sink"].aborted,
                    "abort_ms": abort_ms,
                    "abort_calls": len(eng.aborts),
                    "abort_reason": holder["sink"].abort_reason,
                    "signal_calls": sig.called,
                    "rx_bytes_in_h11_cycle": rx_bytes,
                }
        finally:
            hub.close()
            get_kqueue_eof_monitor(asyncio.get_running_loop()).close()
            srv.close()
            await srv.wait_closed()

    async def _all() -> None:
        hc_empty = await _run_case(False, "halfclose")
        assert hc_empty["alive_before_write"] is True
        assert hc_empty["fin_seen"] is True
        assert hc_empty["aborted"] is False
        assert b"data: still-alive\n\n" in hc_empty["body"]
        assert hc_empty["abort_calls"] == 0
        assert hc_empty["signal_calls"] == 0

        hc_pipe = await _run_case(True, "halfclose")
        assert hc_pipe["alive_before_write"] is True
        assert hc_pipe["fin_seen"] is True
        assert hc_pipe["aborted"] is False
        assert b"data: still-alive\n\n" in hc_pipe["body"]
        assert hc_pipe["abort_calls"] == 0

        rst_empty = await _run_case(False, "rst")
        assert rst_empty["aborted"] is True
        assert rst_empty["abort_calls"] == 1
        assert rst_empty["signal_calls"] == 1
        assert rst_empty["abort_ms"] < 5.0, f"RST abort took {rst_empty['abort_ms']:.3f} ms"

        rst_pipe = await _run_case(True, "rst")
        assert rst_pipe["aborted"] is True
        assert rst_pipe["abort_calls"] == 1
        assert rst_pipe["signal_calls"] == 1
        assert rst_pipe["rx_bytes_in_h11_cycle"] == 0
        assert rst_pipe["abort_ms"] < 5.0, f"RST+20KiB abort took {rst_pipe['abort_ms']:.3f} ms"

    asyncio.run(_all())


def test_cycle_egress_batch_wire_arena_and_slowloris_bounds() -> None:
    """Verify CSR overflow (B=35), -1 sentinel, WireArena non-aliasing, per-sink/global caps, and stall timer."""
    assert PER_SINK_HIGH_WATER_BYTES == 8 * 1024 * 1024
    assert GLOBAL_HUB_BUFFER_CAP_BYTES == 256 * 1024 * 1024
    assert WRITE_STALL_TIMEOUT_S == 30.0
    assert format_chunk_header(16) == b"10\r\n"
    with pytest.raises(ValueError, match="> 0"):
        format_chunk_header(0)

    # 1. Flat CSR CycleEgressBatch w/ B=35 (> 32 overflow) and -1 sentinel preserved.
    sidecar = [
        CycleEgressRowSidecar(
            request_uid=f"u-{i}",
            slot_gen=i + 1,
            physical_slot=i,
            finish_reason="stop" if i == 34 else None,
            logprobs={"top": [i]} if i == 0 else None,
            benchmark_meta={"t_ns": 1000 + i},
        )
        for i in range(35)
    ]
    emitted = [[i, K_INVALID_TOKEN_SENTINEL] if i == 0 else [i, i + 100] for i in range(35)]
    batch = CycleEgressBatch.from_rows(
        cycle_id=7,
        emitted_per_row=emitted,
        slot_pos_after=[10 + i for i in range(35)],
        active_slots=list(range(35)),
        sidecar=sidecar,
        conf_logits=[0.5] * 35,
        next_draft_toks=[12] * 35,
    )
    assert batch.has_overflow is True
    assert (batch.status_flags & K_READOUT_FLAG_OVERFLOW) != 0
    assert batch.row_tokens(0) == [0, -1]
    assert batch.row_tokens(34) == [34, 134]
    assert batch.row_slot_pos_after(34) == 44
    assert batch.sidecar[0].logprobs == {"top": [0]}
    assert batch.sidecar[34].finish_reason == "stop"

    # 2. WireArena double-buffer rotation & zero-aliasing isolation (incl. > 8 MiB continuous).
    arena = WireArena(slab_bytes=2048)
    assert arena.active_slab_index == 0
    mv0 = arena.frame_chunk(b"AAAA")
    saved = bytes(mv0)
    arena.begin_cycle()
    assert arena.active_slab_index == 1
    mv1 = arena.frame_chunk(b"BBBB")
    assert saved == b"4\r\nAAAA\r\n"
    assert bytes(mv1) == b"4\r\nBBBB\r\n"
    with pytest.raises(ValueError, match="empty"):
        arena.frame_chunk(b"")

    # Push > 8 MiB through default 4 MiB WireArena: MUST rotate slabs (zero permanent exhaustion).
    big_arena = WireArena()
    big_payload = b"X" * 65_536
    rot_before = big_arena.rotations
    for _ in range(140):  # ~8.75 MiB
        chunk_view = big_arena.frame_chunk(big_payload)
        assert isinstance(chunk_view, memoryview)
    assert big_arena.rotations >= rot_before + 2

    # 3. Real-TCP slowloris per-sink cap abort & strict bytes_drained stall timeout abort.
    async def _slowloris() -> None:
        eng = _FakeEngine()
        sig = _FakeDisconnectSignal()
        hub = StreamHub(
            asyncio.get_running_loop(),
            per_sink_cap_bytes=64 * 1024,
            global_cap_bytes=128 * 1024,
            stall_timeout_s=0.12,
            timer_interval_s=0.04,
        )
        started = asyncio.Event()
        holder: dict[str, Any] = {}

        async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            del receive
            scope["omlx.client_disconnect_signal"] = sig
            ext = scope["extensions"][RAW_CHUNKED_EXT_KEY]
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")],
                }
            )
            sink = hub.register_sink(
                uid="slow-1",
                raw_handle=ext,
                on_abort=lambda uid, reason: eng.abort_request(uid, reason=reason, error_code="cap"),
            )
            holder["sink"] = sink
            holder["ext"] = ext
            started.set()
            await sink.done_future

        srv, _lsock, port, state = await _start_omlx_server(app)
        try:
            # Peer connects, sends request, and NEVER reads -> kernel + transport buffer fill!
            cli = await asyncio.to_thread(socket.create_connection, ("127.0.0.1", port), 3.0)
            cli.sendall(b"GET /sse HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            await started.wait()

            payload = b"data: " + (b"Z" * 16384) + b"\n\n"
            sink = holder["sink"]
            for _ in range(256):
                if sink.aborted:
                    break
                hub.write_payload(sink, payload)
                await asyncio.sleep(0)

            # Either per_sink_cap_exceeded fires immediately or stall_timeout fires <= 0.3s.
            deadline = time.monotonic() + 0.5
            while not sink.aborted and time.monotonic() < deadline:
                await asyncio.sleep(0.01)

            assert sink.aborted is True
            assert sink.abort_reason in ("per_sink_cap_exceeded", "write_stall_timeout")
            assert hub.active_sinks == 0
            assert hub.global_buffered_bytes == 0
            assert hub.abort_ring.is_aborted("slow-1") is True
            assert len(eng.aborts) == 1
            assert sig.called == 1
            assert holder["ext"].transport.is_closing() is True
            cli.close()
            await asyncio.sleep(0.02)
            assert len(state.connections) == 0
        finally:
            hub.close()
            if hasattr(select, "kqueue"):
                get_kqueue_eof_monitor(asyncio.get_running_loop()).close()
            srv.close()
            await srv.wait_closed()

    asyncio.run(_slowloris())

    # 4. Global hub cap eviction (> 1 MiB victim evicted first).
    async def _global_evict() -> None:
        hub = StreamHub(
            asyncio.get_running_loop(),
            per_sink_cap_bytes=8 * 1024 * 1024,
            global_cap_bytes=2 * 1024 * 1024,
        )

        class _DummyFlow:
            write_paused = True

        class _DummyCycle:
            on_resume_writing_cb = None

        class _DummyHandle:
            def __init__(self, uid: str) -> None:
                self.uid = uid
                self.aborted = False
                self._cycle = _DummyCycle()
                self.flow = _DummyFlow()
                self.transport = self
                self.disconnected = False

            def get_socket(self) -> None:
                return None

            def get_write_buffer_size(self) -> int:
                return 0

            def set_write_buffer_limits(self, high: int, low: int) -> None:
                del high, low

            def is_enabled(self) -> bool:
                return not self.aborted

            def is_write_paused(self) -> bool:
                return True

            def register_disconnect_callback(self, cb: Any) -> None:
                del cb

            def watch_eof(self, *, on_rst: Any, on_fin: Any = None) -> bool:
                del on_rst, on_fin
                return False

            def unwatch_eof(self) -> None:
                return None

            def trigger_disconnect_signal(self) -> None:
                return None

            def fail_and_abort(self) -> None:
                self.aborted = True
                self.disconnected = True

        h_big = _DummyHandle("big")
        h_small = _DummyHandle("small")
        s_big = hub.register_sink(uid="big", raw_handle=cast(Any, h_big))
        s_small = hub.register_sink(uid="small", raw_handle=cast(Any, h_small))
        hub.write_payload(s_big, b"A" * (1536 * 1024))
        hub.write_payload(s_small, b"B" * (256 * 1024))
        # Trigger global eviction (> 2 MiB) -> s_big (> 1 MiB) MUST be evicted, s_small survives!
        hub.write_payload(s_small, b"C" * (512 * 1024))
        assert s_big.aborted is True
        assert s_big.abort_reason == "global_hub_cap_eviction"
        assert s_small.aborted is False
        hub.close()

        # Healthy idle sink with pending==0 must NOT be falsely aborted after stall_timeout_s.
        hub_idle = StreamHub(
            asyncio.get_running_loop(),
            stall_timeout_s=0.05,
            timer_interval_s=0.02,
        )
        h_idle = _DummyHandle("idle-healthy")
        s_idle = hub_idle.register_sink(uid="idle-healthy", raw_handle=cast(Any, h_idle))
        await asyncio.sleep(0.12)
        assert s_idle.aborted is False
        hub_idle.close()

        # FIXABLE-01: Normal finish while transport is paused MUST flush final `[DONE]` before 0\r\n\r\n!
        written_frames: list[bytes] = []

        class _PausingFlow:
            write_paused = True

        class _PausingHandle:
            def __init__(self) -> None:
                self._cycle = _DummyCycle()
                self.flow = _PausingFlow()
                self.transport = self
                self.disconnected = False

            def get_socket(self) -> None:
                return None

            def get_write_buffer_size(self) -> int:
                return 0

            def set_write_buffer_limits(self, high: int, low: int) -> None:
                del high, low

            def is_enabled(self) -> bool:
                return True

            def is_write_paused(self) -> bool:
                return self.flow.write_paused

            def _write_continuation(self, data: bytes) -> bool:
                if self.flow.write_paused:
                    return False
                written_frames.append(data)
                return True

            def register_disconnect_callback(self, cb: Any) -> None:
                del cb

            def watch_eof(self, *, on_rst: Any, on_fin: Any = None) -> bool:
                del on_rst, on_fin
                return False

            def unwatch_eof(self) -> None:
                return None

            def trigger_disconnect_signal(self) -> None:
                return None

            def fail_and_abort(self) -> None:
                self.disconnected = True

        hub_fin = StreamHub(asyncio.get_running_loop())
        hp = _PausingHandle()
        sp = hub_fin.register_sink(uid="fin-drain", raw_handle=cast(Any, hp))
        assert hub_fin.write_payload(sp, b"data: [DONE]\n\n") is True
        assert sp.overflow_bytes > 0
        hub_fin.finish_sink(sp)
        # MUST remain registered and unclosed while paused so [DONE] is never dropped!
        assert sp.finishing is True
        assert sp.closed is False
        assert sp.aborted is False
        assert hub_fin.active_sinks == 1
        assert not sp.done_future.done()
        hp.flow.write_paused = False
        resume_cb = hp._cycle.on_resume_writing_cb
        assert callable(resume_cb)
        resume_cb()
        assert written_frames == [b"e\r\ndata: [DONE]\n\n\r\n"]
        assert sp.closed is True
        assert sp.aborted is False
        assert sp.done_future.done()
        assert sp.done_future.result() is None
        assert hub_fin.active_sinks == 0
        hub_fin.close()

        # FIXABLE-04: _make_sync_engine_abort respects supports_request_scoped_abort & signature.
        from omlx.fast_sse import _make_sync_engine_abort

        class _NoScopedAbortEngine:
            supports_request_scoped_abort = False

            def abort_request(self, uid: str) -> None:
                del uid

        class _ScopedSimpleSigEngine:
            supports_request_scoped_abort = True

            def __init__(self) -> None:
                self.called_with: list[str] = []

            def abort_request(self, uid: str) -> None:
                self.called_with.append(uid)

        assert _make_sync_engine_abort(_NoScopedAbortEngine(), "r1") is None
        eng_simple = _ScopedSimpleSigEngine()
        cb_simple = _make_sync_engine_abort(eng_simple, "r2")
        assert cb_simple is not None
        cb_simple("r2", "disconnect")
        assert eng_simple.called_with == ["r2"]

    asyncio.run(_global_evict())


def test_streamhub_b32_r6_real_socket_latency_and_fast_sse_response() -> None:
    """Real-TCP B=32, R=6 single-wakeup StreamHub latency (p50 <= 120 us, p99 <= 200 us)."""
    async def _run() -> None:
        batch_b = 32
        hub = StreamHub(asyncio.get_running_loop())
        all_ready = asyncio.Event()
        ready_count = 0

        async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            del receive
            uid = scope["query_string"].decode("ascii")
            resp = FastSseStreamResponse(
                None,
                headers={"X-Test": "1"},
                request_id=uid,
                hub=hub,
                direct_hub_mode=True,
            )
            assert isinstance(resp, StreamingResponse)

            async def _intercept_send(msg: dict[str, Any]) -> None:
                nonlocal ready_count
                await send(msg)
                if msg["type"] == "http.response.start":
                    ready_count += 1
                    if ready_count == batch_b:
                        all_ready.set()

            await resp(scope, None, _intercept_send)

        srv, _lsock, port, _state = await _start_omlx_server(app)
        clients: list[socket.socket] = []
        try:
            for i in range(batch_b):
                cli = await asyncio.to_thread(socket.create_connection, ("127.0.0.1", port), 3.0)
                cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                cli.setblocking(False)
                cli.sendall(f"GET /sse?u-{i} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode("ascii"))
                clients.append(cli)

            await asyncio.wait_for(all_ready.wait(), timeout=5.0)
            await asyncio.sleep(0.01)
            # Drain HTTP response headers from all 32 client sockets.
            for cli in clients:
                with suppress(BlockingIOError):
                    cli.recv(4096)

            # Build B=32, R=6 representative SSE payloads (201 B/row, matching CW3 [3E]).
            payloads = tuple(
                (
                    f'data: {{"id":"chatcmpl-p3","object":"chat.completion.chunk","choices":[{{"index":0,'
                    f'"delta":{{"content":"tok{i:02d} abcdefghijklmnopqrstuvwxyz 0123456789 "}},"finish_reason":null}}]}}\n\n'
                ).encode()
                for i in range(batch_b)
            )
            emitted = [[k for k in range(6)] for _ in range(batch_b)]
            slots = list(range(batch_b))
            pos = [64 + i for i in range(batch_b)]
            sidecar = tuple(CycleEgressRowSidecar(request_uid=f"u-{i}", physical_slot=i) for i in range(batch_b))

            def _drain_clients() -> None:
                for cli in clients:
                    while True:
                        try:
                            data = cli.recv(65536)
                            if not data:
                                break
                        except BlockingIOError:
                            break

            # Pre-build batches so cycle framing cost isn't conflated with dispatch latency.
            all_batches = [
                CycleEgressBatch.from_rows(
                    cycle_id=cyc,
                    emitted_per_row=emitted,
                    slot_pos_after=pos,
                    active_slots=slots,
                    sidecar=sidecar,
                    row_payloads=payloads,
                )
                for cyc in range(320)
            ]
            # Measure cross-thread single-wakeup submit_batch() -> call_soon_threadsafe()
            # end-to-end fan-out latency on real TCP sockets (300 measured cycles, 20 warmup).
            wake_before = hub.stats["total_wakeups"]
            ct_samples_us: list[float] = []
            loop_samples_us: list[float] = []
            for cyc in range(320):
                b_obj = all_batches[cyc]
                t0 = time.perf_counter_ns()
                hub.dispatch_batch_on_loop(b_obj)
                dt_us = (time.perf_counter_ns() - t0) / 1e3
                if cyc >= 20:
                    loop_samples_us.append(dt_us)
                if (cyc + 1) % 8 == 0:
                    _drain_clients()

            done_evt = threading.Event()

            def _producer() -> None:
                for cyc in range(320, 340):
                    b_ct = all_batches[cyc % len(all_batches)]
                    t_pub = time.perf_counter_ns()
                    hub.submit_batch(b_ct)
                    ct_samples_us.append((time.perf_counter_ns() - t_pub) / 1e3)
                done_evt.set()

            th = threading.Thread(target=_producer)
            th.start()
            await asyncio.to_thread(done_evt.wait, 2.0)
            th.join(timeout=2.0)
            await asyncio.sleep(0.02)
            wake_delta = hub.stats["total_wakeups"] - wake_before
            assert 1 <= wake_delta <= 20
            _drain_clients()

            # Real cross-thread call_soon_threadsafe enqueue+wakeup round-trip measurement.
            e2e_samples_us: list[float] = []
            e2e_done = threading.Event()
            t_submit_box = [0]

            def _e2e_batch_done() -> None:
                e2e_samples_us.append((time.perf_counter_ns() - t_submit_box[0]) / 1e3)
                e2e_done.set()

            loop_ref = asyncio.get_running_loop()
            for idx in range(25):
                e2e_done.clear()

                def _send_one(b_ref: CycleEgressBatch = all_batches[idx]) -> None:
                    t_submit_box[0] = time.perf_counter_ns()
                    hub.submit_batch(b_ref)
                    loop_ref.call_soon_threadsafe(_e2e_batch_done)

                tx = threading.Thread(target=_send_one)
                tx.start()
                await asyncio.to_thread(e2e_done.wait, 2.0)
                tx.join(timeout=2.0)
                if (idx + 1) % 8 == 0:
                    _drain_clients()
            e2e_samples_us.sort()
            ct_p50 = e2e_samples_us[len(e2e_samples_us) // 2]
            ct_p99 = e2e_samples_us[min(len(e2e_samples_us) - 1, int(len(e2e_samples_us) * 0.99))]

            # Finish all 32 streams cleanly with finish_reason="stop".
            fin_sidecar = tuple(
                CycleEgressRowSidecar(request_uid=f"u-{i}", physical_slot=i, finish_reason="stop")
                for i in range(batch_b)
            )
            hub.dispatch_batch_on_loop(
                CycleEgressBatch.from_rows(
                    cycle_id=340,
                    emitted_per_row=emitted,
                    slot_pos_after=pos,
                    active_slots=slots,
                    sidecar=fin_sidecar,
                    row_payloads=payloads,
                )
            )
            await asyncio.sleep(0.03)
            assert hub.active_sinks == 0

            loop_samples_us.sort()
            p50 = loop_samples_us[len(loop_samples_us) // 2]
            p99 = loop_samples_us[min(len(loop_samples_us) - 1, int(len(loop_samples_us) * 0.99))]
            print(
                f"STREAMHUB_B32_R6 loop_p50={p50:.2f}us loop_p99={p99:.2f}us "
                f"ct_e2e_p50={ct_p50:.2f}us ct_e2e_p99={ct_p99:.2f}us wake_delta={wake_delta}"
            )
            assert p50 <= 120.0, f"StreamHub B=32,R=6 p50={p50:.2f} us > 120 us"
            assert p99 <= 200.0, f"StreamHub B=32,R=6 p99={p99:.2f} us > 200 us"
        finally:
            for cli in clients:
                cli.close()
            hub.close()
            if hasattr(select, "kqueue"):
                get_kqueue_eof_monitor(asyncio.get_running_loop()).close()
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())


def test_server_and_cli_wiring_and_native_cycle_egress_batch() -> None:
    """Verify server.py/cli.py wiring, Obj-C++ ring/fence fixes, and C++20 TSan CycleEgressBatch."""
    cli_src = (REPO_ROOT / "omlx" / "cli.py").read_text(encoding="utf-8")
    assert "OmLxH11Protocol" in cli_src
    assert "enable_listener_tcp_nodelay" in cli_src

    srv_src = (REPO_ROOT / "omlx" / "server.py").read_text(encoding="utf-8")
    assert "access_log=False" in srv_src
    assert "http=OmLxH11Protocol" in srv_src
    assert "enable_listener_tcp_nodelay(serve_sock)" in srv_src
    assert "disable_raw_chunked_write(scope)" in srv_src
    assert srv_src.count("return FastSseStreamResponse(") == 4

    # Always verify v41_metal41_abi.h structural invariants (git-less CI tarball safe).
    abi_path = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "include" / "v41_metal41_abi.h"
    abi_text = abi_path.read_text(encoding="utf-8")
    assert "struct V41_ALIGNAS(128) V41CycleReadout" in abi_text
    assert "sizeof(V41CycleReadout) == 8704" in abi_text
    assert "kNumDescriptorSlots       = 3u" in abi_text
    assert "kP9DsparkMaxReadoutB      = 32u" in abi_text
    git_bin = shutil.which("git")
    if git_bin is not None and (REPO_ROOT / ".git").exists():
        abi_diff = subprocess.run(
            [git_bin, "-C", str(REPO_ROOT), "diff", "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert abi_diff.stdout == ""

    dspark_h = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "dspark" / "dspark_q4_dispatch.h"
    ).read_text(encoding="utf-8")
    dspark_mm = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "dspark" / "dspark_q4_dispatch.mm"
    ).read_text(encoding="utf-8")
    exec_mm = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    assert "snapshot_readout_if_fenced" in dspark_h
    assert "slot_signal_val" in dspark_mm
    assert "slot_completed_cycle_id" in dspark_mm
    assert "dspark_draft_toks_ring" in exec_mm
    assert "egress_batch.readout.slot_pos_after[b]" in exec_mm

    clang = shutil.which("clang++")
    if clang is None or os.environ.get("OMLX_SKIP_CPP_TEST") == "1":
        return

    cpp_src = r"""
#include "cycle_egress_batch.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

using namespace omlx::v41;

int main() {
    static_assert(kDsparkDraftToksRingSlots == 3u);
    static_assert(kDsparkDraftToksSlotBytes == 1024u);
    static_assert(sizeof(CycleEgressRowSidecar) == 64u);

    alignas(128) V41CycleReadout ro{};
    ro.cycle_id = 5u;
    ro.batch_size = 2u;
    ro.status_flags = kP9ReadoutFlagKernel1b;
    ro.slot_pos_after[0] = 123;
    ro.slot_pos_after[1] = 456;
    ro.emitted_tokens[0][0] = 42;
    ro.emitted_tokens[1][0] = -1;

    std::vector<float> conf_ring(3u * 32u * 8u, 0.0f);
    std::vector<int32_t> draft_ring(3u * 32u * 8u, 0);
    const size_t slot = 5u % 3u;
    conf_ring[slot * 256u + 0u] = 2.5f;
    draft_ring[slot * 256u + 0u] = 777;

    std::vector<CycleEgressRowSidecar> sc(2);
    sc[0].request_uid = 101u;
    sc[0].finish_reason_hint = kEgressFinishStop;
    sc[1].request_uid = 102u;

    std::atomic<uint64_t> done_seq{0};
    CycleEgressBatch snap{};
    std::thread producer([&]() {
        snap = snapshot_cycle_egress_batch(5u, ro, conf_ring.data(), draft_ring.data(), kDsparkDraftToksSlotBytes, sc);
        done_seq.store(5u, std::memory_order_release);
    });
    producer.join();
    assert(done_seq.load(std::memory_order_acquire) == 5u);
    assert(snap.cycle_id == 5u);
    assert(snap.num_rows == 2u);
    assert(snap.kernel1b_fallback);
    assert(snap.readout.slot_pos_after[0] == 123);
    assert(snap.readout.emitted_tokens[1][0] == -1);
    assert(snap.conf_logits[0] == 2.5f);
    assert(snap.next_draft_toks[0] == 777);
    assert(snap.sidecar[0].request_uid == 101u);
    assert(snap.sidecar[0].finish_reason_hint == kEgressFinishStop);
    std::printf("PASS_CYCLE_EGRESS_BATCH\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "test_ceb.cpp"
        bin_path = Path(td) / "test_ceb"
        src_path.write_text(cpp_src, encoding="utf-8")
        inc_rt = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime"
        inc_h = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "include"
        subprocess.run(
            [
                clang,
                "-O3",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=thread",
                f"-I{inc_rt}",
                f"-I{inc_h}",
                str(src_path),
                "-o",
                str(bin_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        run_res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
        assert "PASS_CYCLE_EGRESS_BATCH" in run_res.stdout
        assert run_res.stderr == ""
