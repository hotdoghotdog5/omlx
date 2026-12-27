# SPDX-License-Identifier: Apache-2.0
"""UP7-P3 HTTP/1.1 protocol, Darwin TCP_NODELAY inheritance, and shared kqueue EOF monitor.

Implements the binding Campaign UP-7 v3 (`UP7-P3`) transport contract:
- Keeps ``proto=0`` on listening sockets (zero ``python/cpython#161076`` exposure on 3.11/3.12).
- Sets ``TCP_NODELAY=1`` on listening sockets (100% XNU inheritance as ``TF_NODELAY == 4`` on
  macOS) plus a guarded ``try/except OSError`` fallback in ``connection_made()`` for ``--fd``
  or pre-bound sockets, validating ``getsockopt(IPPROTO_TCP, TCP_NODELAY) != 0`` via
  ``RuntimeError`` (never ``== 1``, never bare ``assert``).
- Exposes protocol-safe ``scope["extensions"]["omlx.raw_chunked_write"]`` strictly on
  ``HTTP/1.1`` + chunked framing + ``method != "HEAD"`` + ``status not in (204, 304)`` +
  no ``Content-Length`` + no trace/body-transforming middleware (call
  ``disable_raw_chunked_write(scope)`` to ``pop()`` the extension).
  Writes payload chunks ONLY (rejects ``len(payload) == 0``; never emits ``0\\r\\n\\r\\n``);
  callers MUST always terminate via ``send({"type": "http.response.body", "body": b"",
  "more_body": False})``. Calls ``conn.send_failed()`` + ``transport.abort()`` on
  ``BaseException`` and honors ``flow.write_paused``.
- Guards ``H11Protocol.shutdown()``, ``timeout_keep_alive_handler()``, ``data_received()``,
  and ``send_400_response()`` against ``LocalProtocolError`` (``uvicorn#3215``/``#3256``).
- Replaces bare ``flow.resume_reading()`` mid-SSE with one shared process-wide (per-loop)
  ``select.kqueue()`` watcher registered via ``loop.add_reader()``. Aborts immediately ONLY on
  ``EV_EOF && ev.fflags != 0`` (e.g., ``ECONNRESET``/``ETIMEDOUT``), preserving legitimate
  RFC 9112 §9.6 ``shutdown(SHUT_WR)`` half-closed SSE clients (``EV_EOF && fflags == 0``).
- Tracks disconnect callbacks in per-cycle slots independent of ``self.cycle``.
"""
from __future__ import annotations

import asyncio
import contextvars
import errno
import logging
import select
import socket
import sys
import weakref
from collections.abc import Callable
from contextlib import suppress
from typing import Any, cast
from urllib.parse import unquote

import h11
from uvicorn.config import Config
from uvicorn.logging import TRACE_LOG_LEVEL
from uvicorn.protocols.http.flow_control import (
    HIGH_WATER_LIMIT,
    FlowControl,
    service_unavailable,
)
from uvicorn.protocols.http.h11_impl import (
    STATUS_PHRASES,
    H11Protocol,
    RequestResponseCycle,
)
from uvicorn.server import ServerState

RAW_CHUNKED_EXT_KEY = "omlx.raw_chunked_write"
_DISCONNECT_SIGNAL_SCOPE_KEY = "omlx.client_disconnect_signal"

_IGNORED_NODELAY_ERRNOS = frozenset(
    code
    for name in ("ENOTSUP", "EOPNOTSUPP", "EINVAL", "EBADF", "ENOTSOCK", "ECONNRESET", "EPIPE")
    if (code := getattr(errno, name, None)) is not None
)

# Precomputed ASCII chunk-size headers for common payload lengths [1..4095].
_HEX_HDR_LUT: tuple[bytes, ...] = tuple(f"{n:x}\r\n".encode("ascii") for n in range(4096))


def format_chunk_header(length: int) -> bytes:
    """Return ``<hex>\\r\\n`` for a strictly positive chunk payload length."""
    if length <= 0:
        raise ValueError("HTTP/1.1 raw chunk payload length must be > 0")
    if length < 4096:
        return _HEX_HDR_LUT[length]
    return f"{length:x}\r\n".encode("ascii")


def disable_raw_chunked_write(scope: dict[str, Any]) -> None:
    """Remove ``omlx.raw_chunked_write`` from ``scope["extensions"]``.

    Body-transforming and trace-logging middlewares MUST call this helper so
    streaming responses fall back to normal ASGI ``send()`` framing.
    """
    exts = scope.get("extensions")
    if isinstance(exts, dict):
        exts.pop(RAW_CHUNKED_EXT_KEY, None)


def _is_tcp_stream_socket(sock: socket.socket | None) -> bool:
    if sock is None:
        return False
    try:
        family = sock.family
        sock_type = sock.type
    except (OSError, AttributeError):
        return False
    if family not in (socket.AF_INET, socket.AF_INET6):
        return False
    # Mask platform-specific flags (e.g., SOCK_NONBLOCK on Linux) if present.
    stream_mask = getattr(socket, "SOCK_STREAM", 1)
    return (sock_type & stream_mask) == stream_mask and (
        sock_type == socket.SOCK_STREAM or (sock_type & 0xF) == socket.SOCK_STREAM
    )


def _apply_tcp_nodelay(sock: socket.socket | None, *, verify_nonzero: bool = True) -> bool:
    """Set ``TCP_NODELAY=1`` on an IPv4/IPv6 stream socket and verify ``getsockopt != 0``.

    Skips ``AF_UNIX`` and non-stream sockets, tolerates ``ENOTSUP``/``EINVAL``/
    ``ECONNRESET``/``EBADF`` (e.g., peer RST before ``accept()`` on Darwin),
    and raises ``RuntimeError`` if ``setsockopt`` succeeded yet the kernel still
    reports ``0`` (never checks ``== 1`` because Darwin returns ``4``).
    """
    if not _is_tcp_stream_socket(sock) or sock is None:
        return False
    try:
        current = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
    except OSError as exc:
        if exc.errno in _IGNORED_NODELAY_ERRNOS:
            return False
        raise
    if current != 0:
        return True
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError as exc:
        if exc.errno in _IGNORED_NODELAY_ERRNOS:
            return False
        raise
    if verify_nonzero:
        try:
            updated = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
        except OSError as exc:
            if exc.errno in _IGNORED_NODELAY_ERRNOS:
                return False
            raise
        if updated == 0:
            raise RuntimeError(
                f"TCP_NODELAY remained 0 after setsockopt on fd={sock.fileno()}"
            )
    return True


def enable_listener_tcp_nodelay(sock: socket.socket | None) -> bool:
    """Apply ``TCP_NODELAY=1`` on a ``proto=0`` listening socket (XNU inherits it as ``4``)."""
    return _apply_tcp_nodelay(sock, verify_nonzero=True)


class _KqueueWatchEntry:
    __slots__ = ("fd", "token", "on_rst", "on_fin", "fin_seen")

    def __init__(
        self,
        fd: int,
        token: int,
        on_rst: Callable[[int], None],
        on_fin: Callable[[], None] | None,
    ) -> None:
        self.fd = fd
        self.token = token
        self.on_rst = on_rst
        self.on_fin = on_fin
        self.fin_seen = False


class KqueueEofMonitor:
    """Shared single-FD ``select.kqueue()`` watcher bound once via ``loop.add_reader``.

    Never calls ``flow.resume_reading()`` mid-SSE and never touches
    ``SelectorEventLoop``'s internal selector callback on monitored socket FDs.
    Aborts immediately ONLY when ``EV_EOF && ev.fflags != 0`` (e.g., ``ECONNRESET``
    or ``ETIMEDOUT``). Clean ``EV_EOF && ev.fflags == 0`` invokes ``on_fin`` once
    so the caller can probe via the next write or protocol-aware keepalive without
    falsely killing valid RFC 9112 §9.6 ``shutdown(SHUT_WR)`` half-closed clients.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._logger = logging.getLogger("omlx.http_protocol")
        self._entries: dict[int, _KqueueWatchEntry] = {}
        self._next_token = 1
        self._kq: Any = None
        self._reader_installed = False
        self._closed = False
        if hasattr(select, "kqueue"):
            self._kq = select.kqueue()

    @property
    def available(self) -> bool:
        return self._kq is not None and not self._closed

    @property
    def watched_count(self) -> int:
        return len(self._entries)

    def _ensure_reader(self) -> None:
        if self._reader_installed or self._kq is None or self._closed:
            return
        self._loop.add_reader(self._kq.fileno(), self._drain_events)
        self._reader_installed = True

    def register(
        self,
        fd: int,
        *,
        on_rst: Callable[[int], None],
        on_fin: Callable[[], None] | None = None,
    ) -> int:
        """Register ``fd`` for ``EVFILT_READ | EV_ADD | EV_CLEAR`` edge events."""
        if self._kq is None or self._closed or fd < 0:
            return 0
        if fd in self._entries:
            self.unregister(fd)
        self._ensure_reader()
        token = self._next_token
        self._next_token += 1
        entry = _KqueueWatchEntry(fd=fd, token=token, on_rst=on_rst, on_fin=on_fin)
        ev = select.kevent(
            fd,
            filter=select.KQ_FILTER_READ,
            flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
            udata=token,
        )
        try:
            self._kq.control([ev], 0)
        except OSError as exc:
            if exc.errno in (errno.EBADF, errno.EINVAL, errno.ENOENT):
                return 0
            raise
        self._entries[fd] = entry
        return token

    def unregister(self, fd: int, *, token: int | None = None) -> None:
        """Remove ``fd`` (optionally matching ``token`` so stale teardowns never drop a new watch)."""
        entry = self._entries.get(fd)
        if entry is None:
            return
        if token is not None and entry.token != token:
            return
        self._entries.pop(fd, None)
        if self._kq is None or self._closed:
            return
        ev = select.kevent(
            fd,
            filter=select.KQ_FILTER_READ,
            flags=select.KQ_EV_DELETE,
        )
        try:
            self._kq.control([ev], 0)
        except OSError as exc:
            if exc.errno not in (errno.EBADF, errno.ENOENT, errno.EINVAL):
                self._logger.debug("kqueue EV_DELETE failed on fd=%d: %s", fd, exc)

    def _drain_events(self) -> None:
        if self._kq is None or self._closed:
            return
        try:
            events = self._kq.control(None, 64, 0)
        except OSError as exc:
            if exc.errno in (errno.EBADF, errno.EINTR):
                return
            self._logger.warning("kqueue control error: %s", exc)
            return
        for ev in events:
            if not (ev.flags & select.KQ_EV_EOF):
                continue
            fd = int(ev.ident)
            entry = self._entries.get(fd)
            if entry is None or (ev.udata and int(ev.udata) != entry.token):
                continue
            if ev.fflags != 0:
                self.unregister(fd, token=entry.token)
                try:
                    entry.on_rst(int(ev.fflags))
                except Exception:
                    self._logger.exception("kqueue on_rst callback failed on fd=%d", fd)
            elif not entry.fin_seen:
                # RFC 9112 §9.6: fflags == 0 is indistinguishable between shutdown(SHUT_WR)
                # and close() until the next write. Never abort here; notify once so
                # StreamHub can run a protocol-aware liveness probe if idle.
                entry.fin_seen = True
                if entry.on_fin is not None:
                    try:
                        entry.on_fin()
                    except Exception:
                        self._logger.exception("kqueue on_fin callback failed on fd=%d", fd)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._entries.clear()
        if self._kq is not None:
            if self._reader_installed:
                with suppress(OSError, RuntimeError, ValueError):
                    self._loop.remove_reader(self._kq.fileno())
                self._reader_installed = False
            with suppress(OSError):
                self._kq.close()
            self._kq = None


_LOOP_MONITORS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, KqueueEofMonitor] = (
    weakref.WeakKeyDictionary()
)


def get_kqueue_eof_monitor(loop: asyncio.AbstractEventLoop | None = None) -> KqueueEofMonitor:
    """Return the single shared ``KqueueEofMonitor`` for ``loop`` (1 FD per loop/process)."""
    target_loop = loop or asyncio.get_running_loop()
    monitor = _LOOP_MONITORS.get(target_loop)
    if monitor is None or not monitor.available:
        monitor = KqueueEofMonitor(target_loop)
        _LOOP_MONITORS[target_loop] = monitor
    return monitor


class RawChunkedWriteHandle:
    """Protocol-safe handle exposed under ``scope["extensions"]["omlx.raw_chunked_write"]``.

    Guarantees:
    - Active ONLY on HTTP/1.1 chunked responses (no HEAD/204/304/1xx/Content-Length/trace).
    - ``write(payload)`` rejects ``len(payload) == 0`` and writes payload chunks ONLY;
      it NEVER writes ``0\\r\\n\\r\\n``.
    - ``write_framed(frame, payload_len)`` rejects ``payload_len <= 0`` and any frame
      beginning with ``b"0\\r\\n"``.
    - Honors ``flow.write_paused`` (returns ``False`` on sync write when paused;
      callers await ``drain()`` or buffer immutably in ``StreamHub``).
    - On ``BaseException`` during write, invokes ``conn.send_failed()`` + ``transport.abort()``.
    """

    __slots__ = ("_cycle", "_watch_fd", "_watch_token")

    def __init__(self, cycle: OmLxRequestResponseCycle) -> None:
        self._cycle = cycle
        self._watch_fd: int = -1
        self._watch_token: int = 0

    def __call__(self, payload: bytes | bytearray | memoryview) -> bool:
        return self.write(payload)

    @property
    def transport(self) -> asyncio.Transport:
        return cast(asyncio.Transport, self._cycle.transport)

    @property
    def flow(self) -> FlowControl:
        return self._cycle.flow

    @property
    def disconnected(self) -> bool:
        return self._cycle.disconnected

    def is_enabled(self) -> bool:
        return self._cycle.is_raw_chunked_enabled()

    def is_write_paused(self) -> bool:
        return bool(self._cycle.flow.write_paused)

    def get_socket(self) -> socket.socket | None:
        """Return raw non-TLS socket for direct zero-alias ``sock.send()``, or ``None``.

        Unwraps ``asyncio.trsock.TransportSocket._sock`` because CPython's wrapper
        does not subclass ``socket.socket`` and omits ``.send()``.
        """
        tr = self._cycle.transport
        if tr is None or tr.get_extra_info("ssl_object") is not None:
            return None
        sock = tr.get_extra_info("socket")
        if sock is None:
            return None
        if isinstance(sock, socket.socket):
            return sock
        inner = getattr(sock, "_sock", None)
        if isinstance(inner, socket.socket):
            return inner
        if callable(getattr(sock, "send", None)):
            return cast(socket.socket, sock)
        return None

    async def drain(self) -> None:
        if self._cycle.flow.write_paused and not self._cycle.disconnected:
            await self._cycle.flow.drain()

    def write(self, payload: bytes | bytearray | memoryview) -> bool:
        """Frame and write a non-empty SSE payload chunk (never emits ``0\\r\\n\\r\\n``)."""
        if len(payload) == 0:
            return False
        if not self._cycle.is_raw_chunked_enabled() or self._cycle.flow.write_paused:
            return False
        n = len(payload)
        hdr = format_chunk_header(n)
        frame = hdr + bytes(payload) + b"\r\n"
        return self._cycle.write_raw_frame(frame)

    def write_framed(self, frame: bytes | bytearray | memoryview, payload_len: int) -> bool:
        """Write a pre-framed single HTTP/1.1 non-zero chunk ``<hex>\\r\\n<payload>\\r\\n``."""
        if payload_len <= 0 or len(frame) < payload_len + 5:
            return False
        # Guard against emitting terminal 0\r\n\r\n mid-stream.
        if bytes(frame[:3]) == b"0\r\n":
            return False
        if not self._cycle.is_raw_chunked_enabled() or self._cycle.flow.write_paused:
            return False
        return self._cycle.write_raw_frame(frame if isinstance(frame, (bytes, bytearray)) else bytes(frame))

    def _write_continuation(self, data: bytes) -> bool:
        """Write an already-validated chunk or partial-send tail from ``StreamHub``."""
        if not data or not self._cycle.is_raw_chunked_enabled() or self._cycle.flow.write_paused:
            return False
        return self._cycle.write_raw_frame(data)

    def fail_and_abort(self) -> None:
        """Mark h11 ERROR state and abort transport immediately."""
        self._cycle.fail_and_abort()

    def register_disconnect_callback(self, cb: Callable[[], None]) -> None:
        """Register a per-cycle disconnect hook independent of ``protocol.cycle``."""
        self._cycle.on_disconnect_cb = cb

    def trigger_disconnect_signal(self) -> None:
        """Invoke ``ClientDisconnectTrackingMiddleware``'s signal if installed on scope."""
        sig = self._cycle.scope.get(_DISCONNECT_SIGNAL_SCOPE_KEY)
        disc = getattr(sig, "disconnect", None)
        if callable(disc):
            disc()

    def watch_eof(
        self,
        *,
        on_rst: Callable[[int], None],
        on_fin: Callable[[], None] | None = None,
    ) -> bool:
        """Watch the underlying TCP socket via the shared single-FD ``KqueueEofMonitor``."""
        sock = self.get_socket()
        if sock is None:
            tr = self._cycle.transport
            sock = tr.get_extra_info("socket") if tr is not None else None
        if sock is None:
            return False
        try:
            fd = sock.fileno()
        except OSError:
            return False
        if fd < 0:
            return False
        monitor = get_kqueue_eof_monitor(asyncio.get_running_loop())
        if not monitor.available:
            return False
        self.unwatch_eof()
        token = monitor.register(fd, on_rst=on_rst, on_fin=on_fin)
        if token == 0:
            return False
        # Pause asyncio socket reads while SSE is active so pipelined bytes cannot
        # enter h11._receive_buffer (never call flow.resume_reading() mid-SSE).
        self._cycle.flow.pause_reading()
        self._watch_fd = fd
        self._watch_token = token
        return True

    def unwatch_eof(self) -> None:
        if self._watch_fd < 0:
            return
        fd = self._watch_fd
        token = self._watch_token
        self._watch_fd = -1
        self._watch_token = 0
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        monitor = _LOOP_MONITORS.get(loop)
        if monitor is not None:
            monitor.unregister(fd, token=token)


class OmLxRequestResponseCycle(RequestResponseCycle):
    """``RequestResponseCycle`` with protocol-safe ``omlx.raw_chunked_write`` and per-cycle hooks."""

    def __init__(
        self,
        *args: Any,
        cycle_id: int,
        allow_raw_chunked: bool,
        on_cycle_finish: Callable[[int], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.cycle_id = cycle_id
        self._allow_raw_chunked = allow_raw_chunked
        self._on_cycle_finish = on_cycle_finish
        self._raw_chunked_eligible = False
        self._status_code: int = 0
        self._has_content_length = False
        self._is_chunked_framing = False
        self.on_disconnect_cb: Callable[[], None] | None = None
        self._raw_handle = RawChunkedWriteHandle(self)

    def is_raw_chunked_enabled(self) -> bool:
        return (
            self._allow_raw_chunked
            and self._raw_chunked_eligible
            and not self.disconnected
            and self.response_started
            and not self.response_complete
            and self.conn.our_state is h11.SEND_BODY
            and self.transport is not None
            and not self.transport.is_closing()
        )

    def fail_and_abort(self) -> None:
        if self.conn.our_state is not h11.ERROR:
            self.conn.send_failed()
        self.disconnected = True
        self.message_event.set()
        if self.transport is not None:
            self.transport.abort()

    def write_raw_frame(self, data: bytes | bytearray | memoryview) -> bool:
        if not self.is_raw_chunked_enabled():
            return False
        try:
            self.transport.write(data)
        except BaseException:
            self.fail_and_abort()
            raise
        return True

    def notify_disconnect(self) -> None:
        if not self.response_complete:
            self.disconnected = True
        self._raw_chunked_eligible = False
        self._raw_handle.unwatch_eof()
        cb = self.on_disconnect_cb
        self.on_disconnect_cb = None
        if cb is not None:
            try:
                cb()
            except Exception:
                self.logger.exception("Per-cycle disconnect callback failed")
        self.message_event.set()

    async def run_asgi(self, app: Any) -> None:
        if self._allow_raw_chunked:
            exts = self.scope.get("extensions")
            if not isinstance(exts, dict):
                exts = {}
                self.scope["extensions"] = exts
            exts[RAW_CHUNKED_EXT_KEY] = self._raw_handle
        try:
            await super().run_asgi(app)
        finally:
            self._raw_chunked_eligible = False
            self._raw_handle.unwatch_eof()
            self.on_disconnect_cb = None
            self._on_cycle_finish(self.cycle_id)

    async def send(self, message: dict[str, Any]) -> None:
        if not self.response_started and message.get("type") == "http.response.start":
            status = int(message["status"])
            raw_headers = list(message.get("headers", []))
            lower_map: dict[bytes, bytes] = {}
            for k, v in raw_headers:
                lower_map[k.lower()] = v.lower()

            # Guarantee X-Accel-Buffering: no on every SSE response.
            content_type = lower_map.get(b"content-type", b"")
            if content_type.startswith(b"text/event-stream") and b"x-accel-buffering" not in lower_map:
                raw_headers.append((b"x-accel-buffering", b"no"))
                message = {**message, "headers": raw_headers}

            self._status_code = status
            self._has_content_length = b"content-length" in lower_map
            te_val = lower_map.get(b"transfer-encoding")
            te_ok = te_val is None or te_val.strip() == b"chunked"
            self._is_chunked_framing = (
                self.scope.get("http_version") == "1.1"
                and self.scope.get("method") != "HEAD"
                and status not in (204, 304)
                and not (100 <= status < 200)
                and not self._has_content_length
                and te_ok
            )

            await super().send(message)
            # Eligible ONLY after h11 transitioned into SEND_BODY and middleware did not pop().
            exts = self.scope.get("extensions")
            ext_present = isinstance(exts, dict) and exts.get(RAW_CHUNKED_EXT_KEY) is self._raw_handle
            self._raw_chunked_eligible = (
                self._allow_raw_chunked
                and ext_present
                and self._is_chunked_framing
                and not self.disconnected
                and self.conn.our_state is h11.SEND_BODY
            )
            return

        if message.get("type") == "http.response.body" and not message.get("more_body", False):
            self._raw_chunked_eligible = False
            self._raw_handle.unwatch_eof()
        await super().send(message)


class OmLxH11Protocol(H11Protocol):
    """Custom uvicorn ``H11Protocol`` enforcing UP7-P3 TCP/SSE/kqueue/keep-alive contracts."""

    def __init__(
        self,
        config: Config,
        server_state: ServerState,
        app_state: dict[str, Any],
        _loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        super().__init__(config=config, server_state=server_state, app_state=app_state, _loop=_loop)
        self._next_cycle_id = 1
        self._active_cycles: dict[int, OmLxRequestResponseCycle] = {}

    def _on_cycle_finish(self, cycle_id: int) -> None:
        self._active_cycles.pop(cycle_id, None)

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        super().connection_made(cast(asyncio.Transport, transport))
        # Guarded fallback for --fd / externally bound sockets (primary path sets it on listener).
        # Do NOT check isinstance(sock, socket.socket): asyncio passes TransportSocket.
        sock = transport.get_extra_info("socket")
        if sock is not None:
            _apply_tcp_nodelay(sock, verify_nonzero=True)

    def eof_received(self) -> bool | None:
        """Preserve valid RFC 9112 §9.6 half-closed connections while a response is active."""
        has_active = any(not cyc.response_complete for cyc in self._active_cycles.values())
        return has_active

    def connection_lost(self, exc: Exception | None) -> None:
        self.connections.discard(self)
        if self.logger.level <= TRACE_LOG_LEVEL:
            prefix = f"{self.client[0]}:{self.client[1]} - " if self.client else ""
            self.logger.log(TRACE_LOG_LEVEL, "%sHTTP connection lost", prefix)

        # Notify EVERY active cycle slot independently of self.cycle (no pipelining hijack).
        cycles = list(self._active_cycles.values())
        self._active_cycles.clear()
        for cyc in cycles:
            cyc.notify_disconnect()

        if self.cycle and not self.cycle.response_complete:
            self.cycle.disconnected = True
        if self.conn.our_state not in (h11.ERROR, h11.CLOSED):
            with suppress(h11.LocalProtocolError):
                self.conn.send(h11.ConnectionClosed())
        if self.cycle is not None:
            self.cycle.message_event.set()
        if self.flow is not None:
            self.flow.resume_writing()
        if exc is None and self.transport is not None:
            self.transport.close()
            self._unset_keepalive_if_required()

    def data_received(self, data: bytes) -> None:
        self._unset_keepalive_if_required()
        # Guard uvicorn#3256: ignore late bytes once connection is closed or errored.
        if (
            self.transport is None
            or self.transport.is_closing()
            or self.conn.our_state in (h11.ERROR, h11.CLOSED)
            or self.conn.their_state in (h11.ERROR, h11.CLOSED)
        ):
            return
        try:
            self.conn.receive_data(data)
        except (h11.LocalProtocolError, h11.RemoteProtocolError):
            self.logger.warning("Invalid HTTP data received on closing/errored connection.")
            self.send_400_response("Invalid HTTP request received.")
            return
        self.handle_events()

    def handle_events(self) -> None:
        while True:
            try:
                event = self.conn.next_event()
            except (h11.RemoteProtocolError, h11.LocalProtocolError):
                msg = "Invalid HTTP request received."
                self.logger.warning(msg)
                self.send_400_response(msg)
                return

            if event is h11.NEED_DATA:
                break

            if event is h11.PAUSED:
                # Never resume_reading() mid-SSE; let active cycle finish before pipelined reqs.
                self.flow.pause_reading()
                break

            if isinstance(event, h11.Request):
                self._unset_keepalive_if_required()
                self.headers = [(key.lower(), value) for key, value in event.headers]
                raw_path, _, query_string = event.target.partition(b"?")
                path = unquote(raw_path.decode("ascii"))
                full_path = self.root_path + path
                full_raw_path = self.root_path.encode("ascii") + raw_path
                self.scope = {
                    "type": "http",
                    "asgi": {"version": self.asgi_version, "spec_version": "2.3"},
                    "http_version": event.http_version.decode("ascii"),
                    "server": self.server,
                    "client": self.client,
                    "scheme": cast(Any, self.scheme),
                    "method": event.method.decode("ascii"),
                    "root_path": self.root_path,
                    "path": full_path,
                    "raw_path": full_raw_path,
                    "query_string": query_string,
                    "headers": self.headers,
                    "state": self.app_state.copy(),
                    "extensions": {},
                }
                if self._should_upgrade():
                    self.handle_websocket_upgrade(event)
                    return

                if self.limit_concurrency is not None and (
                    len(self.connections) >= self.limit_concurrency
                    or len(self.tasks) >= self.limit_concurrency
                ):
                    app = service_unavailable
                    self.logger.warning("Exceeded concurrency limit.")
                else:
                    app = self.app

                cycle_id = self._next_cycle_id
                self._next_cycle_id += 1
                allow_raw = self.logger.level > TRACE_LOG_LEVEL
                cycle = OmLxRequestResponseCycle(
                    scope=self.scope,
                    conn=self.conn,
                    transport=self.transport,
                    flow=self.flow,
                    logger=self.logger,
                    access_logger=self.access_logger,
                    access_log=self.access_log,
                    default_headers=self.server_state.default_headers,
                    message_event=asyncio.Event(),
                    on_response=self.on_response_complete,
                    cycle_id=cycle_id,
                    allow_raw_chunked=allow_raw,
                    on_cycle_finish=self._on_cycle_finish,
                )
                self.cycle = cycle
                self._active_cycles[cycle_id] = cycle
                if self.config.reset_contextvars:
                    if sys.version_info >= (3, 11):
                        task = self.loop.create_task(
                            cycle.run_asgi(app), context=contextvars.Context()
                        )
                    else:
                        task = contextvars.Context().run(
                            self.loop.create_task, cycle.run_asgi(app)
                        )
                else:
                    task = self.loop.create_task(cycle.run_asgi(app))
                task.add_done_callback(self.tasks.discard)
                self.tasks.add(task)

            elif isinstance(event, h11.Data):
                if self.conn.our_state is h11.DONE or self.cycle is None:
                    continue
                self.cycle.body += event.data
                if len(self.cycle.body) > HIGH_WATER_LIMIT:
                    self.flow.pause_reading()
                self.cycle.message_event.set()

            elif isinstance(event, h11.EndOfMessage):
                if self.conn.our_state is h11.DONE:
                    self.transport.resume_reading()
                    self.conn.start_next_cycle()
                    continue
                if self.cycle is not None:
                    self.cycle.more_body = False
                    self.cycle.message_event.set()
                if self.conn.their_state == h11.MUST_CLOSE:
                    break

    def send_400_response(self, msg: str) -> None:
        # Guard uvicorn#3256: never emit LocalProtocolError out of protocol callbacks.
        if self.transport is None or self.transport.is_closing():
            return
        if self.conn.our_state in (h11.ERROR, h11.CLOSED, h11.MUST_CLOSE):
            self.transport.close()
            return
        try:
            reason = STATUS_PHRASES[400]
            headers: list[tuple[bytes, bytes]] = [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"connection", b"close"),
            ]
            self.transport.write(
                self.conn.send(h11.Response(status_code=400, headers=headers, reason=reason))
            )
            self.transport.write(self.conn.send(event=h11.Data(data=msg.encode("ascii"))))
            self.transport.write(self.conn.send(event=h11.EndOfMessage()))
        except h11.LocalProtocolError:
            pass
        self.transport.close()

    def shutdown(self) -> None:
        """Guard ``uvicorn#3215``: never call ``ConnectionClosed()`` when ``our_state == ERROR``."""
        if self.cycle is None or self.cycle.response_complete:
            if self.conn.our_state not in (h11.ERROR, h11.CLOSED):
                with suppress(h11.LocalProtocolError):
                    self.conn.send(h11.ConnectionClosed())
            if self.transport is not None:
                self.transport.close()
        else:
            self.cycle.keep_alive = False

    def timeout_keep_alive_handler(self) -> None:
        """Guard ``uvicorn#3215``: never call ``ConnectionClosed()`` when ``our_state == ERROR``."""
        if self.transport is not None and not self.transport.is_closing():
            if self.conn.our_state not in (h11.ERROR, h11.CLOSED):
                with suppress(h11.LocalProtocolError):
                    self.conn.send(h11.ConnectionClosed())
            self.transport.close()

    def resume_writing(self) -> None:
        super().resume_writing()
        # Wake any active cycle waiting on StreamHub overflow drain.
        for cyc in list(self._active_cycles.values()):
            cb = getattr(cyc, "on_resume_writing_cb", None)
            if callable(cb):
                cb()
