"""Errors shared by the API and the worker."""

from __future__ import annotations


class DomainError(Exception):
    """An expected error the API reports to its caller."""

    status_code = 400
    code = "bad_request"


class NotFoundError(DomainError):
    # Also used for another user's document, so ids cannot be probed.
    status_code, code = 404, "not_found"


class ConflictError(DomainError):
    status_code, code = 409, "conflict"


class QuotaExceededError(DomainError):
    status_code, code = 429, "quota_exceeded"


class AuthenticationError(DomainError):
    status_code, code = 401, "unauthenticated"


class ServiceUnavailableError(DomainError):
    status_code, code = 503, "unavailable"


class PermanentIngestionError(Exception):
    """Retrying cannot help. The message is shown to the user."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class LeaseLostError(Exception):
    """Another worker, a deletion or a newer version took this job over."""
