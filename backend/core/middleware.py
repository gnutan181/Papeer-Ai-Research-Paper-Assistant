"""Request correlation and access logging for the FastAPI app."""

from __future__ import annotations

import logging
import re
import time

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.core.logging import (
    new_correlation_id,
    reset_correlation_id,
    set_correlation_id,
)

logger = logging.getLogger("papeer.access")

REQUEST_ID_HEADER = "x-request-id"
# Accept a caller-supplied id only when it is short and harmless to log.
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{8,128}$")


class CorrelationIdMiddleware:
    """Pure ASGI middleware, so streaming responses are not buffered."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        supplied = headers.get(REQUEST_ID_HEADER.encode(), b"").decode("latin-1")
        # ALB adds X-Amzn-Trace-Id; we prefer an explicit request id when given.
        correlation_id = supplied if _SAFE_ID.match(supplied) else new_correlation_id()
        token = set_correlation_id(correlation_id)
        started = time.perf_counter()
        status_code = 500

        async def send_with_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                message.setdefault("headers", [])
                message["headers"].append(
                    (REQUEST_ID_HEADER.encode(), correlation_id.encode())
                )
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            path = scope.get("path", "")
            if path != "/api/health":  # ALB health checks would flood the log
                logger.info(
                    "request completed",
                    extra={
                        "http_method": scope.get("method"),
                        "path": path,
                        "status_code": status_code,
                        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    },
                )
            reset_correlation_id(token)
