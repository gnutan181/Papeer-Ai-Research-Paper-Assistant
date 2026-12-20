"""Application errors and the single place that maps them to HTTP responses.

Domain code raises these; it never builds HTTP responses itself. Messages are
safe to show to the client; internal details go only to logs.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.core.logging import get_correlation_id

logger = logging.getLogger(__name__)

UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later."


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str = UNAVAILABLE) -> None:
        super().__init__(message)
        self.message = message


class InvalidInput(AppError):
    status_code = 422
    code = "invalid_input"


class Unauthorized(AppError):
    status_code = 401
    code = "unauthorized"

    def __init__(self, message: str = "Authentication required.") -> None:
        super().__init__(message)


class NotFound(AppError):
    """Also used for resources owned by someone else, so ids cannot be probed."""

    status_code = 404
    code = "not_found"

    def __init__(self, message: str = "Not found.") -> None:
        super().__init__(message)


class Conflict(AppError):
    status_code = 409
    code = "conflict"


class ServiceUnavailable(AppError):
    status_code = 503
    code = "unavailable"


def _body(code: str, message: str) -> dict:
    body = {"detail": message, "code": code}
    if correlation_id := get_correlation_id():
        body["request_id"] = correlation_id
    return body


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("Request failed", extra={"error_code": exc.code}, exc_info=exc)
        headers = {"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None
        return JSONResponse(
            _body(exc.code, exc.message), status_code=exc.status_code, headers=headers
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Field locations and messages only; never echo the submitted values.
        errors = [
            {"loc": list(error.get("loc", ())), "msg": error.get("msg", "")}
            for error in exc.errors()
        ]
        body = _body("invalid_input", "The request is invalid.")
        body["errors"] = errors
        return JSONResponse(body, status_code=422)

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error", exc_info=exc)
        return JSONResponse(_body("internal_error", UNAVAILABLE), status_code=500)
