"""Cross-cutting HTTP concerns: correlation ids, access logs, limits and errors."""

from __future__ import annotations

import logging
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.cloud.errors import DomainError
from backend.cloud.logs import correlation_id, emit_metrics, safe_correlation_id

logger = logging.getLogger(__name__)
REQUEST_ID_HEADER = "X-Request-ID"
UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later."


class RequestContextMiddleware:
    """One correlation id, one access-log line and one size limit per request.

    The limit counts received bytes, because FastAPI buffers a body before it
    checks who sent it.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app, self.max_body_bytes = app, max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        request_id = safe_correlation_id(
            headers.get(REQUEST_ID_HEADER) or headers.get("X-Amzn-Trace-Id")
        )
        context = correlation_id.set(request_id)
        started, status, received = time.perf_counter(), 500, 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_body_bytes:
                # FastAPI passes HTTPException through; others become a 400.
                raise HTTPException(status_code=413, detail="The request is too large.")
            return message

        async def tagged_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                response_headers = MutableHeaders(scope=message)
                response_headers[REQUEST_ID_HEADER] = request_id
                response_headers["X-Content-Type-Options"] = "nosniff"
                response_headers.setdefault("Cache-Control", "no-store")
            await send(message)

        try:
            await self.app(scope, limited_receive, tagged_send)
        finally:
            if scope["path"] != "/healthz":
                logger.info(
                    "request",
                    extra={
                        "method": scope["method"],
                        "path": scope["path"],  # never the query string
                        "status": status,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    },
                )
                if status >= 500:
                    emit_metrics(ServerErrors=1)
            correlation_id.reset(context)


def _error(status: int, detail: str, code: str) -> JSONResponse:
    return JSONResponse(
        {"detail": detail, "code": code, "request_id": correlation_id.get()}, status_code=status
    )


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(DomainError)
    async def domain_error(_request: Request, exc: DomainError) -> JSONResponse:
        response = _error(exc.status_code, str(exc), exc.code)
        if exc.status_code == 401:
            response.headers["WWW-Authenticate"] = "Bearer"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Name the field and problem, but never echo the submitted value.
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"][1:])
        detail = f"{field}: {first['msg']}" if field else first["msg"]
        return _error(422, detail, "invalid_request")

    @app.exception_handler(Exception)
    async def unexpected(_request: Request, exc: Exception) -> JSONResponse:
        # Details go to the logs only. Starlette runs this outside the request
        # context middleware, which has already logged the request itself.
        logger.error("Unhandled API error", exc_info=exc)
        return _error(500, UNAVAILABLE, "internal_error")
