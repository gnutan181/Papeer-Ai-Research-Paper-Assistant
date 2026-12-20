"""Which errors are retried, and what may appear in logs."""

import json
import logging
import socket
import urllib.error
from email.message import Message
from email.utils import formatdate
from time import time

import groq
import httpx
import pytest
import requests
from botocore.exceptions import ClientError, EndpointConnectionError
from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy.exc import OperationalError

from backend.guardrails import GuardrailError
from backend.jobs.errors import classify, permanent, retry_after
from backend.jobs.store import backoff
from backend.observability import JsonFormatter, log_context, safe_correlation_id


def _groq(status, headers=None):
    response = httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://g"))
    return groq.APIStatusError("secret text", response=response, body=None)


def _requests(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError("secret", response=response)


def _boto(status):
    return ClientError({"Error": {}, "ResponseMetadata": {"HTTPStatusCode": status}}, "GetObject")


def _wrapped(cause):
    try:
        raise GuardrailError("scan failed") from cause
    except GuardrailError as exc:
        return exc


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (_groq(429), "rate_limited"),
        (_wrapped(_groq(429)), "rate_limited"),
        *((_requests(status), "provider_unavailable") for status in (500, 502, 503, 504)),
        (_boto(503), "provider_unavailable"),
        (urllib.error.HTTPError("u", 503, "m", Message(), None), "provider_unavailable"),
        (urllib.error.URLError(socket.gaierror()), "network_error"),
        (requests.ConnectTimeout(), "network_error"),
        (requests.ConnectionError(), "network_error"),
        (EndpointConnectionError(endpoint_url="https://r2"), "network_error"),
        (TimeoutError(), "network_error"),
        (OperationalError("s", {}, OSError()), "database_unavailable"),
        (SoftTimeLimitExceeded(), "time_limit"),
        (MemoryError(), "out_of_memory"),
        (RuntimeError("bug"), "internal_error"),
    ],
)
def test_transient_errors(error, code):
    result = classify(error, "groq")
    assert (result.code, result.transient) == (code, True)
    assert "secret" not in result.message


@pytest.mark.parametrize(
    ("error", "provider", "code"),
    [
        (_groq(401), "groq", "provider_credentials"),
        (_boto(403), "storage", "provider_credentials"),
        (_requests(403), None, "permission_denied"),
        (_requests(404), None, "source_not_found"),
        (_groq(400), "groq", "provider_rejected"),
        (permanent("corrupted_pdf", "x"), None, "corrupted_pdf"),
    ],
)
def test_permanent_errors(error, provider, code):
    result = classify(error, provider)
    assert (result.code, result.transient) == (code, False)


def test_retry_after_formats():
    assert retry_after(_wrapped(_groq(429, {"retry-after": "12.5"}))) == 12.5
    date = formatdate(time() + 60, usegmt=True)
    assert 55 < retry_after(_groq(503, {"retry-after": date})) <= 60
    assert retry_after(_groq(429, {"retry-after": "soon"})) is None


def test_backoff_grows_varies_and_is_capped():
    for attempt, ceiling in ((1, 10), (2, 20), (3, 40), (30, 100)):
        delays = [backoff(attempt, 10, 100) for _ in range(50)]
        assert all(ceiling / 2 <= delay <= ceiling for delay in delays)
        assert len(set(delays)) > 10


def test_logs_have_context_but_no_exception_text():
    logger = logging.getLogger("test")
    try:
        raise ValueError("the secret document")
    except ValueError as exc:
        record = logger.makeRecord(
            "test", logging.ERROR, __file__, 1, "Failed", (), (type(exc), exc, exc.__traceback__),
            extra={"error_code": "x"},
        )
    with log_context(job_id="j1", tenant_id="t1"):
        entry = json.loads(JsonFormatter().format(record))
    assert (entry["job_id"], entry["error_code"], entry["exception"]) == ("j1", "x", "ValueError")
    assert "secret" not in json.dumps(entry)


def test_forged_correlation_ids_are_replaced():
    assert safe_correlation_id("abc-1") == "abc-1"
    for bad in ('a" injected', "x" * 65, "", None, "a\nb"):
        assert safe_correlation_id(bad) != bad
