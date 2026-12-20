import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.logging import (
    JsonFormatter,
    bind_context,
    reset_context,
    reset_correlation_id,
    set_correlation_id,
)
from backend.core.middleware import CorrelationIdMiddleware


def _format(**extra):
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello %s", ("x",), None)
    for key, value in extra.items():
        setattr(record, key, value)
    return json.loads(JsonFormatter("api").format(record))


def test_json_formatter_includes_correlation_and_context():
    token = set_correlation_id("abc12345")
    ctx = bind_context(ingestion_id="job-1")
    try:
        entry = _format(document_id="doc-1")
    finally:
        reset_context(ctx)
        reset_correlation_id(token)
    assert entry["message"] == "hello x"
    assert entry["service"] == "api"
    assert entry["correlation_id"] == "abc12345"
    assert entry["ingestion_id"] == "job-1"
    assert entry["document_id"] == "doc-1"


def test_json_formatter_omits_correlation_when_unset():
    assert "correlation_id" not in _format()


def _app():
    app = FastAPI()
    app.add_middleware(CorrelationIdMiddleware)

    @app.get("/ping")
    def ping():
        from backend.core.logging import get_correlation_id

        return {"cid": get_correlation_id()}

    return app


def test_middleware_echoes_safe_request_id():
    client = TestClient(_app())
    response = client.get("/ping", headers={"X-Request-ID": "req-12345678"})
    assert response.headers["x-request-id"] == "req-12345678"
    assert response.json()["cid"] == "req-12345678"


def test_middleware_replaces_unsafe_request_id():
    client = TestClient(_app())
    response = client.get("/ping", headers={"X-Request-ID": "bad id\nwith newline"})
    generated = response.headers["x-request-id"]
    assert generated != "bad id\nwith newline"
    assert len(generated) == 32
    assert response.json()["cid"] == generated
