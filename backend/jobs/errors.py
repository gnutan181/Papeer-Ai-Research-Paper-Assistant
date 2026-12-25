"""Which errors are worth another attempt, and when."""

from __future__ import annotations

import socket
import ssl
import time
import urllib.error
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

from backend.db import Stage

MAX_HTTP_STATUS = 599


class JobError(Exception):
    """A classified error. ``message`` is safe to show and to log."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        transient: bool,
        retry_after: float | None = None,
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code, self.message, self.transient = code, message, transient
        self.retry_after, self.provider = retry_after, provider


def permanent(code: str, message: str) -> JobError:
    return JobError(code, message, transient=False)


class JobLostError(Exception):
    """Cancelled, deleted, replaced, or taken over after the lease ended."""


class ShuttingDownError(Exception):
    """The worker was asked to stop; the job continues elsewhere."""


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int
    base_seconds: float


# Cheap, flaky network steps get more attempts than expensive CPU steps, which
# usually fail the same way again.
POLICIES: dict[Stage | None, RetryPolicy] = {
    Stage.DOWNLOADING: RetryPolicy(5, 10),
    Stage.PARSING: RetryPolicy(2, 30),
    # Vision models are rate limited: wait for them, then give up on figures.
    Stage.DESCRIBING: RetryPolicy(6, 30),
    Stage.CHUNKING: RetryPolicy(2, 30),
    Stage.EMBEDDING: RetryPolicy(3, 30),
    Stage.INDEXING: RetryPolicy(6, 20),
    Stage.FINALIZING: RetryPolicy(6, 5),
    None: RetryPolicy(3, 30),
}
# Of requests, urllib3, httpx, groq, qdrant, redis and urllib, which do not
# share a base class.
NETWORK_ERRORS = {
    "APIConnectionError", "ChunkedEncodingError", "ConnectError", "ConnectionError",
    "ProtocolError", "ReadError", "RemoteProtocolError", "ResponseHandlingException",
    "URLError", "WriteError",
}
TRY_LATER = "A service we depend on is not responding. We will try again."


def _chain(exc: BaseException):
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )


def _http_status(exc: BaseException) -> int | None:
    """The status of groq, qdrant, requests, urllib and boto errors."""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):  # botocore
        value = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    elif isinstance(exc, urllib.error.HTTPError):
        value = exc.code
    else:
        value = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    return value if isinstance(value, int) and 100 <= value <= MAX_HTTP_STATUS else None


def retry_after(exc: BaseException) -> float | None:
    """The Retry-After header, as seconds or as an HTTP date."""
    for error in _chain(exc):
        response = getattr(error, "response", None)
        if isinstance(response, dict):
            headers = response.get("ResponseMetadata", {}).get("HTTPHeaders")
        else:
            headers = getattr(response, "headers", None) or getattr(error, "headers", None)
        value = headers.get("retry-after") if hasattr(headers, "get") else None
        if not value:
            continue
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            pass
        try:
            return max(0.0, parsedate_to_datetime(str(value)).timestamp() - time.time())
        except (TypeError, ValueError):
            continue
    return None


def classify(exc: BaseException, provider: str | None = None) -> JobError:
    """Turn any exception into a JobError without copying its text, which may
    contain document content or credentials."""
    from botocore.exceptions import BotoCoreError, NoCredentialsError
    from celery.exceptions import SoftTimeLimitExceeded
    from sqlalchemy.exc import InterfaceError, OperationalError
    from sqlalchemy.exc import TimeoutError as PoolTimeout

    errors = [*_chain(exc)]
    for error in errors:
        if isinstance(error, JobError):
            return error

    def transient(code: str, message: str = TRY_LATER) -> JobError:
        return JobError(
            code, message, transient=True, retry_after=retry_after(exc), provider=provider
        )

    for error in errors:
        if isinstance(error, SoftTimeLimitExceeded):
            return transient("time_limit", "Processing took too long. We will try again.")
        if isinstance(error, NoCredentialsError):
            return permanent("provider_credentials", "A service is not configured correctly.")
        if (status := _http_status(error)) is not None:
            if status == 429:
                return transient("rate_limited", "A service is busy. We will try again.")
            if status >= 500 or status in (408, 409, 425):
                return transient("provider_unavailable")
            if status in (401, 403):
                return (
                    permanent("provider_credentials", "A service is not configured correctly.")
                    if provider
                    else permanent("permission_denied", "This source does not allow access.")
                )
            if status in (404, 410):
                return permanent("source_not_found", "The source was not found.")
            return permanent("provider_rejected", "A service refused this document.")
        if isinstance(error, (OperationalError, InterfaceError, PoolTimeout)):
            return transient("database_unavailable")
        if isinstance(error, ssl.SSLCertVerificationError):
            return permanent("insecure_source", "The source has an invalid certificate.")
        name = type(error).__name__
        if (
            isinstance(error, (TimeoutError, ConnectionError, socket.gaierror, BotoCoreError))
            or "Timeout" in name
            or name in NETWORK_ERRORS
        ):
            return transient("network_error")
        if isinstance(error, MemoryError):
            return transient("out_of_memory", "This document needed too much memory.")
    # Unknown: perhaps a bug. A few attempts, then the dead-letter list.
    return transient("internal_error", "Something went wrong while processing.")
