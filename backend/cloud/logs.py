"""Structured JSON logs, correlation ids and CloudWatch metrics.

Metrics use the CloudWatch Embedded Metric Format: a JSON log line that
CloudWatch Logs turns into metrics, so no extra API calls or permissions.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)
_SAFE_ID = re.compile(r"[A-Za-z0-9._:=-]{1,64}")
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}
_service = "papeer"


def safe_correlation_id(value: str | None) -> str:
    """Accept a caller's id only when it is short and cannot forge log lines."""
    return value if value and _SAFE_ID.fullmatch(value) else uuid.uuid4().hex


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "service": _service,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": correlation_id.get(),
            **{k: v for k, v in vars(record).items() if k not in _STANDARD},
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps({k: v for k, v in entry.items() if v is not None}, default=str)


def configure_logging(service: str) -> None:
    global _service
    _service = service
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), handlers=[handler], force=True)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers, logger.propagate = [], True
    # Replaced by the access log in backend.cloud.http, which has correlation ids.
    logging.getLogger("uvicorn.access").disabled = True
    # These log full request URLs at INFO, which is noise here.
    for name in ("httpx", "httpcore", "botocore", "urllib3", "alembic"):
        logging.getLogger(name).setLevel(logging.WARNING)


def emit_metrics(**values: float) -> None:
    """Publish metrics to the Papeer namespace, by environment and service."""
    entry = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": "Papeer",
                    "Dimensions": [["Environment", "Service"]],
                    "Metrics": [
                        {"Name": name, "Unit": "Seconds" if name.endswith("Seconds") else "Count"}
                        for name in values
                    ],
                }
            ],
        },
        "Environment": os.getenv("PAPEER_ENV", "local"),
        "Service": _service,
        **values,
    }
    print(json.dumps(entry), flush=True)
