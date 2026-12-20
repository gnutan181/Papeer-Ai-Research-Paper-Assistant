"""JSON logs with job context, plus optional Sentry and OpenTelemetry.

Log lines never contain exception messages: those can quote a document, a URL
with credentials or a key. They carry the exception type and the code location.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import traceback
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

from opentelemetry import trace

_context: ContextVar[dict] = ContextVar("log_context", default={})  # noqa: B039
_SAFE_ID = re.compile(r"[A-Za-z0-9._:=-]{1,64}")
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}
_service = "papeer"
tracer = trace.get_tracer("papeer")


def safe_correlation_id(value: str | None) -> str:
    """Accept a caller's id only when it is short and cannot forge log lines."""
    return value if value and _SAFE_ID.fullmatch(value) else uuid.uuid4().hex


def current_correlation_id() -> str:
    return _context.get().get("correlation_id") or uuid.uuid4().hex


@contextmanager
def log_context(**values: object) -> Iterator[None]:
    """Add fields to every log line written inside the block."""
    token = _context.set({**_context.get(), **values})
    try:
        yield
    finally:
        _context.reset(token)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "service": _service,
            "logger": record.name,
            "message": record.getMessage(),
            **_context.get(),
            **{k: v for k, v in vars(record).items() if k not in _STANDARD},
        }
        if record.exc_info and record.exc_info[0]:
            entry["exception"] = record.exc_info[0].__name__
            entry["traceback"] = [
                f"{frame.filename}:{frame.lineno} {frame.name}"
                for frame in traceback.extract_tb(record.exc_info[2])[-15:]
            ]
        return json.dumps({k: v for k, v in entry.items() if v is not None}, default=str)


def configure(service: str) -> None:
    """Call once per process, before anything else logs."""
    global _service
    _service = service
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), handlers=[handler], force=True)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers, logger.propagate = [], True
    # Replaced by the access log of backend.api, which has correlation ids.
    logging.getLogger("uvicorn.access").disabled = True
    # These log full request URLs, which can hold signatures.
    for name in ("httpx", "httpcore", "botocore", "urllib3", "alembic"):
        logging.getLogger(name).setLevel(logging.WARNING)
    _configure_sentry(service)
    _configure_tracing(service)


def _configure_sentry(service: str) -> None:
    if not (dsn := os.getenv("SENTRY_DSN", "").strip()):
        return
    import sentry_sdk

    def scrub(event: dict, _hint: dict) -> dict:
        for error in event.get("exception", {}).get("values", []):
            error["value"] = "[removed]"
        event.pop("request", None)
        event.pop("logentry", None)
        event.pop("breadcrumbs", None)
        event.setdefault("tags", {}).update(
            {k: str(v) for k, v in _context.get().items()}
        )
        return event

    sentry_sdk.init(
        dsn=dsn,
        environment=os.getenv("PAPEER_ENV", "development"),
        server_name=service,
        send_default_pii=False,
        include_local_variables=False,  # they would hold document text
        max_request_body_size="never",
        before_send=scrub,
        traces_sample_rate=0.0,
    )


def _configure_tracing(service: str) -> None:
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
        return  # the tracer then does nothing
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": f"papeer-{service}"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
