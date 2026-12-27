# SPDX-License-Identifier: Apache-2.0
"""Transport-level cap on request body size.

A Content-Length above the cap gets a 413 before the app reads the body.
Chunked bodies are cut off once they pass the cap.
"""

from __future__ import annotations

import logging

from starlette.requests import Headers
from starlette.responses import JSONResponse

from ..settings import get_settings

logger = logging.getLogger(__name__)

# Fits a 200 MB video sent as base64 (about 267 MB).
DEFAULT_MAX_REQUEST_BODY_BYTES = 512 * 1024 * 1024


def _resolve_limit() -> int:
    """Return the body cap, never below the upload limits users can raise."""
    try:
        settings = get_settings()
        server = settings.server
        integrations = settings.integrations
        uploads = max(
            server.max_audio_upload_bytes(),
            server.max_image_upload_bytes(),
            integrations.markitdown_max_file_size_mb
            * integrations.markitdown_max_files_per_request
            * 1024**2,
        )
        # Uploads can arrive as base64, which adds a third.
        return max(server.max_request_body_bytes(), uploads * 4 // 3 + 1024**2)
    except (RuntimeError, AttributeError, TypeError, ValueError):
        return DEFAULT_MAX_REQUEST_BODY_BYTES


class _BodyTooLargeError(Exception):
    """Internal control-flow signal for chunked request overflow."""


def _is_ascii_decimal_digits(value: str | None) -> bool:
    if not value:
        return False
    stripped = value.strip()
    return bool(stripped) and stripped.isascii() and stripped.isdigit()


def _payload_too_large_response(limit: int) -> JSONResponse:
    return JSONResponse(
        status_code=413,
        content={
            "type": "error",
            "error": {
                "message": (
                    "Request body exceeds the maximum allowed size "
                    f"of {limit} bytes."
                ),
                "type": "request_too_large",
            },
        },
    )


class RequestBodySizeLimitMiddleware:
    """ASGI middleware enforcing ``server.max_request_body_size``."""

    def __init__(self, app, max_bytes: int | None = None):
        self.app = app
        self._fixed_limit = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self._fixed_limit if self._fixed_limit is not None else _resolve_limit()
        if limit <= 0:
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        content_length = headers.get("content-length")
        if (
            _is_ascii_decimal_digits(content_length)
            and int(content_length.strip()) > limit
        ):
            logger.warning(
                "Rejected %s %s: Content-Length %s exceeds limit %d",
                scope.get("method"),
                scope.get("path"),
                content_length,
                limit,
            )
            response = _payload_too_large_response(limit)
            await response(scope, receive, send)
            return

        total = 0
        overflowed = False
        response_started = False

        async def tracking_send(message):
            nonlocal response_started
            if overflowed and not response_started:
                # Suppress downstream 400/500 responses caused by truncating an
                # overflowing chunked body so we always reply with HTTP 413.
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        async def counting_receive():
            nonlocal total, overflowed
            message = await receive()
            if overflowed:
                return {"type": "http.disconnect"}
            if message.get("type") == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    overflowed = True
                    logger.warning(
                        "Chunked request body on %s %s exceeded limit %d; "
                        "rejecting with 413",
                        scope.get("method"),
                        scope.get("path"),
                        limit,
                    )
                    if send is not None and not response_started:
                        raise _BodyTooLargeError()
                    return {"type": "http.disconnect"}
            return message

        wrapped_send = tracking_send if send is not None else None
        try:
            await self.app(scope, counting_receive, wrapped_send)
        except _BodyTooLargeError:
            overflowed = True
        if overflowed and send is not None and not response_started:
            response = _payload_too_large_response(limit)
            await response(scope, receive, send)
