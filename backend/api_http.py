"""What every HTTP request gets: a correlation id, an access log line, a size
limit, and errors in one format: {"detail", "code", "request_id"}."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.config import ConfigurationError
from backend.ingestion.validators import ValidationError
from backend.jobs.store import OverloadedError, StoreError
from backend.observability import (
    current_correlation_id,
    log_context,
    safe_correlation_id,
)

logger = logging.getLogger(__name__)
REQUEST_ID_HEADER = "X-Request-ID"
# Requests other than files and recordings are smaller than this.
SMALL_BODY_BYTES = 1024 * 1024
UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later."
MISSING_TABLE_OR_COLUMN = {"42P01", "42703"}
_CODES = {
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "too_large",
    422: "invalid_request",
    503: "unavailable",
}


class RequestContext:
    """The limit counts received bytes, because FastAPI reads a body before it
    checks who sent it."""

    def __init__(self, app: ASGIApp, largest_file: Callable[[], int]) -> None:
        self.app, self._largest_file = app, largest_file

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = safe_correlation_id(Headers(scope=scope).get(REQUEST_ID_HEADER))
        started, status, received = time.perf_counter(), 500, 0

        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > SMALL_BODY_BYTES and (
                received > self._largest_file() + SMALL_BODY_BYTES
            ):
                raise HTTPException(413, "The request is too large.")
            return message

        async def tagged(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        with log_context(correlation_id=request_id):
            try:
                await self.app(scope, limited, tagged)
            finally:
                if not scope["path"].startswith(("/api/health", "/api/metrics")):
                    logger.info(
                        "Request",
                        extra={
                            "method": scope["method"],
                            "path": scope["path"],  # never the query string
                            "status": status,
                            "duration_ms": round((time.perf_counter() - started) * 1000),
                        },
                    )


def _error(
    status: int, code: str, detail: str, headers: dict[str, str] | None = None
) -> JSONResponse:
    body = {"detail": detail, "code": code, "request_id": current_correlation_id()}
    return JSONResponse(body, status_code=status, headers=headers)


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        code = _CODES.get(exc.status_code, "error")
        return _error(exc.status_code, code, str(exc.detail), exc.headers)

    @app.exception_handler(StoreError)
    async def refused(_request: Request, exc: StoreError) -> JSONResponse:
        headers = {"Retry-After": "120"} if isinstance(exc, OverloadedError) else None
        return _error(exc.status_code, exc.code, str(exc), headers)

    @app.exception_handler(ValidationError)
    async def invalid(_request: Request, exc: ValidationError) -> JSONResponse:
        return _error(400, "invalid_document", str(exc))

    @app.exception_handler(RequestValidationError)
    async def malformed(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Name the field and the problem, but never repeat the submitted value.
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"][1:])
        return _error(422, "invalid_request", f"{field}: {first['msg']}")

    @app.exception_handler(ConfigurationError)
    async def misconfigured(_request: Request, exc: ConfigurationError) -> JSONResponse:
        # Configuration details go only to server logs, never to the client.
        logger.error("Papeer configuration is invalid: %s", exc)
        return _error(503, "unavailable", UNAVAILABLE)

    @app.exception_handler(OperationalError)
    @app.exception_handler(PoolTimeout)
    async def database_down(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("The database is unavailable", exc_info=exc)
        return _error(503, "unavailable", UNAVAILABLE, {"Retry-After": "10"})

    @app.exception_handler(ProgrammingError)
    async def wrong_tables(_request: Request, exc: ProgrammingError) -> JSONResponse:
        if getattr(exc.orig, "sqlstate", None) not in MISSING_TABLE_OR_COLUMN:
            return await unhandled(_request, exc)
        logger.error("Database tables are missing or old. Run: uv run alembic upgrade head")
        return _error(503, "unavailable", UNAVAILABLE)

    @app.exception_handler(Exception)
    async def unhandled(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled API error", exc_info=exc)
        return _error(500, "internal_error", UNAVAILABLE)
