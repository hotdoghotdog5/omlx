# SPDX-License-Identifier: Apache-2.0
"""UP7-P1 ``StrictUtf8JsonRoute`` for FastAPI JSON endpoints.

Parses raw HTTP request bodies before Pydantic/Starlette ``Request.json()``
runs, rejecting invalid UTF-8, raw WTF-8, UTF-16/UTF-32 payloads, BOMs, and
escaped lone UTF-16 surrogates in BOTH dict keys and values with canonical
HTTP ``400`` + exact ``error.param`` (and Anthropic error envelope on
``/v1/messages*`` routes). Preserves FastAPI's existing ``422`` (OpenAI) /
``400`` (Anthropic) semantics for general JSON syntax/depth errors.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from ..exceptions import InvalidRequestError
from ..native.ingress_json import (
    ERR_BOM_REJECTED,
    ERR_DEPTH_EXCEEDED,
    ERR_INVALID_UTF8_OR_SURROGATE,
    NATIVE_THRESHOLD_BYTES,
    StrictJsonError,
    parse_json_strict,
)

_JSON_METHODS = frozenset({"POST", "PUT", "PATCH"})


def _is_json_content_type(request: Request) -> bool:
    ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if not ctype:
        # FastAPI defaults body parsing to JSON when content-type is absent.
        return True
    return ctype == "application/json" or ctype.endswith("+json")


class StrictUtf8JsonRoute(APIRoute):
    """Custom ``APIRoute`` enforcing strict UTF-8 & GIL-free yyjson ingress."""

    def get_route_handler(self) -> Callable:
        original_handler = super().get_route_handler()

        async def strict_handler(request: Request) -> Response:
            if request.method in _JSON_METHODS and _is_json_content_type(request):
                raw = await request.body()
                if raw:
                    try:
                        if len(raw) > NATIVE_THRESHOLD_BYTES:
                            parsed, digests = await asyncio.to_thread(
                                parse_json_strict, raw, compute_digests=True
                            )
                        else:
                            parsed, digests = parse_json_strict(
                                raw, compute_digests=True
                            )
                    except StrictJsonError as exc:
                        if exc.error_code in (
                            ERR_INVALID_UTF8_OR_SURROGATE,
                            ERR_BOM_REJECTED,
                            ERR_DEPTH_EXCEEDED,
                        ):
                            raise InvalidRequestError(
                                exc.message, field=exc.param
                            ) from exc
                        raise RequestValidationError(
                            [
                                {
                                    "type": "json_invalid",
                                    "loc": ("body", exc.byte_pos),
                                    "msg": exc.message,
                                    "input": {},
                                    "ctx": {"error": exc.message},
                                }
                            ]
                        ) from exc
                    request._json = parsed
                    request.state.ingress_digests = digests
                    request.state.strict_utf8_verified = True
            return await original_handler(request)

        return strict_handler
