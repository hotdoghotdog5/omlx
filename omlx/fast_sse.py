# SPDX-License-Identifier: Apache-2.0
"""UP7-P3 raw-ASGI ``FastSseStreamResponse`` backed by ``omlx.raw_chunked_write`` and ``StreamHub``.

Subclasses ``starlette.responses.StreamingResponse`` for drop-in compatibility
(preserving ``isinstance(resp, StreamingResponse)``), while overriding ``__call__``
to bypass ``anyio.create_task_group()`` and Starlette's ``listen_for_disconnect``
double-task wrapper whenever ``scope["extensions"]["omlx.raw_chunked_write"]``
is active.

ALWAYS terminates HTTP/1.1 chunked responses via ASGI
``send({"type": "http.response.body", "body": b"", "more_body": False})`` so
``h11`` emits the sole ``0\\r\\n\\r\\n`` and preserves HTTP/1.1 keep-alive.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterable, Callable, Mapping
from typing import Any

from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

from .http_protocol import RAW_CHUNKED_EXT_KEY, RawChunkedWriteHandle
from .stream_hub import StreamHub, StreamSink, get_default_stream_hub

logger = logging.getLogger("omlx.fast_sse")

_ABORT_TASKS: set[asyncio.Task[Any]] = set()


def _make_sync_engine_abort(engine: Any, request_id: str | None) -> Callable[[str, str], None] | None:
    """Wrap ``engine.abort_request`` into a synchronous callback suitable for ``StreamHub``."""
    if engine is None or not request_id:
        return None
    if not getattr(engine, "supports_request_scoped_abort", False):
        return None
    abort_fn = getattr(engine, "abort_request", None)
    if not callable(abort_fn):
        return None

    accepts_error_code = True
    accepts_reason = True
    try:
        params = inspect.signature(abort_fn).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if not has_var_kw:
            err_param = params.get("error_code")
            rsn_param = params.get("reason")
            accepts_error_code = (
                err_param is not None and err_param.kind is not inspect.Parameter.POSITIONAL_ONLY
            )
            accepts_reason = (
                rsn_param is not None and rsn_param.kind is not inspect.Parameter.POSITIONAL_ONLY
            )
    except (TypeError, ValueError):
        accepts_error_code = True
        accepts_reason = True

    def _abort(uid: str, reason: str) -> None:
        kwargs: dict[str, Any] = {}
        if accepts_reason:
            kwargs["reason"] = reason
        if accepts_error_code:
            kwargs["error_code"] = "client_disconnected"
        res = abort_fn(uid, **kwargs)
        if asyncio.iscoroutine(res):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                res.close()
                return
            task = loop.create_task(res)
            _ABORT_TASKS.add(task)
            task.add_done_callback(_ABORT_TASKS.discard)

    return _abort


def _ensure_sse_headers(raw_headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    lower_keys = {k.lower() for k, _ in raw_headers}
    headers = list(raw_headers)
    if b"x-accel-buffering" not in lower_keys:
        headers.append((b"x-accel-buffering", b"no"))
    if b"cache-control" not in lower_keys:
        headers.append((b"cache-control", b"no-cache"))
    return headers


class FastSseStreamResponse(StreamingResponse):
    """Raw-ASGI SSE response wired into ``omlx.raw_chunked_write`` and ``StreamHub``."""

    def __init__(
        self,
        content: AsyncIterable[str | bytes] | None = None,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = "text/event-stream",
        background: BackgroundTask | None = None,
        *,
        engine: Any = None,
        request_id: str | None = None,
        hub: StreamHub | None = None,
        keepalive_chunk: bytes | str | Callable[[], bytes | str | None] | None = None,
        on_abort: Callable[[str, str], None] | None = None,
        formatter: Callable[[Any, int], bytes | bytearray | memoryview | None] | None = None,
        direct_hub_mode: bool = False,
        slot_idx: int | None = None,
        per_sink_cap_bytes: int | None = None,
        stall_timeout_s: float | None = None,
    ) -> None:
        async def _empty_iter() -> AsyncIterable[bytes]:
            if False:  # pragma: no cover
                yield b""

        super().__init__(
            content=_empty_iter() if content is None else content,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
            background=background,
        )
        self._has_content_stream = content is not None
        self._engine = engine
        self._request_id = request_id
        self._hub = hub
        self._keepalive_chunk = keepalive_chunk
        self._on_abort = on_abort or _make_sync_engine_abort(engine, request_id)
        self._formatter = formatter
        self._direct_hub_mode = direct_hub_mode
        self._slot_idx = slot_idx
        self._per_sink_cap_bytes = per_sink_cap_bytes
        self._stall_timeout_s = stall_timeout_s

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        del receive  # SSE disconnection is handled via kqueue EV_EOF && fflags!=0 + ClientDisconnectSignal.
        headers = _ensure_sse_headers(self.raw_headers)
        await send(
            {
                "type": "http.response.start",
                "status": self.status_code,
                "headers": headers,
            }
        )

        exts = scope.get("extensions")
        ext = exts.get(RAW_CHUNKED_EXT_KEY) if isinstance(exts, dict) else None
        use_raw = isinstance(ext, RawChunkedWriteHandle) and ext.is_enabled()

        if use_raw and isinstance(ext, RawChunkedWriteHandle):
            await self._stream_via_hub(ext, send)
        else:
            await self._stream_via_asgi_fallback(send)

        if self.background is not None:
            await self.background()

    async def _stream_via_hub(self, ext: RawChunkedWriteHandle, send: Any) -> None:
        hub = self._hub or get_default_stream_hub(asyncio.get_running_loop())
        uid = self._request_id or f"sse-{id(self)}"
        sink: StreamSink = hub.register_sink(
            uid=uid,
            raw_handle=ext,
            on_abort=self._on_abort,
            keepalive_chunk=self._keepalive_chunk,
            slot_idx=self._slot_idx,
            per_sink_cap_bytes=self._per_sink_cap_bytes,
            stall_timeout_s=self._stall_timeout_s,
            formatter=self._formatter,
        )
        aborted = False
        try:
            if self._direct_hub_mode or not self._has_content_stream:
                await sink.done_future
                aborted = sink.aborted
            else:
                async for chunk in self.body_iterator:
                    if sink.aborted or ext.disconnected:
                        aborted = True
                        break
                    if not chunk:
                        continue
                    data = chunk.encode(self.charset) if isinstance(chunk, str) else chunk
                    if not data:
                        continue
                    if not hub.write_payload(sink, data):
                        aborted = sink.aborted or ext.disconnected
                        break
                    if ext.is_write_paused() and not sink.aborted:
                        await ext.drain()
        except BaseException:
            if not sink.aborted:
                hub._abort_sink_sync(sink, "sse_stream_exception")
            aborted = True
            raise
        finally:
            if not aborted and not sink.aborted and not sink.closed:
                # Drain any paused/partial overflow (e.g., final `data: [DONE]\n\n`)
                # BEFORE sending ASGI `more_body=False` / HTTP `0\r\n\r\n`.
                clean = await hub.drain_and_finish_sink(sink)
                if not clean:
                    aborted = True
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    logger.debug("FastSseStreamResponse body_iterator.aclose failed", exc_info=True)

        # ALWAYS finish via ASGI send(b"", more_body=False) so h11 emits the sole 0\r\n\r\n.
        if not aborted and not ext.disconnected:
            try:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            except BaseException:
                ext.fail_and_abort()
                raise

    async def _stream_via_asgi_fallback(self, send: Any) -> None:
        try:
            if self._has_content_stream:
                async for chunk in self.body_iterator:
                    if not chunk:
                        continue
                    data = chunk.encode(self.charset) if isinstance(chunk, str) else bytes(chunk)
                    if not data:
                        continue
                    await send({"type": "http.response.body", "body": data, "more_body": True})
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except Exception:
                    logger.debug("FastSseStreamResponse fallback aclose failed", exc_info=True)
        await send({"type": "http.response.body", "body": b"", "more_body": False})
