"""Background jobs: Celery with Redis as the message broker.

    celery -A backend.worker worker    runs the jobs (add --pool=solo on Windows)
    celery -A backend.worker beat      starts the periodic ones; run exactly one

Messages carry only a document id. backend/documents.py decides in PostgreSQL
whether there is still something to do, so a repeated message does no harm.
"""

from __future__ import annotations

import logging
import random
import ssl
import threading
import time
import uuid
from typing import Self

from celery import Celery

from backend.config import load_server_settings, load_settings
from backend.db import Document, get_session_factory
from backend.documents import GAVE_UP, HEARTBEAT_SECONDS, MAX_ATTEMPTS, Documents

logger = logging.getLogger(__name__)
JOB_TIME_LIMIT_SECONDS = 30 * 60
RETRY_BASE_SECONDS = 30

_redis_url = load_server_settings().redis_url

app = Celery("papeer", broker=_redis_url)
app.conf.update(
    broker_connection_retry_on_startup=True,
    # rediss:// (Upstash and other hosted Redis): verify the certificate.
    broker_use_ssl={"ssl_cert_reqs": ssl.CERT_REQUIRED}
    if _redis_url.startswith("rediss://")
    else None,
    # Redis re-delivers a message that is not acknowledged within this time,
    # so it must be longer than the longest job.
    broker_transport_options={"visibility_timeout": 2 * 60 * 60},
    # With Redis down, an upload waits a few seconds at most; recover() sends
    # the job later.
    task_publish_retry_policy={"max_retries": 1, "interval_start": 0, "interval_max": 1},
    task_default_queue="papeer",
    task_serializer="json",
    accept_content=["json"],
    task_ignore_result=True,  # the result is the document's status in PostgreSQL
    task_acks_late=True,  # a message survives a worker that dies mid-job
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,  # jobs are long: never hoard them
    worker_hijack_root_logger=False,
    # Enforced by the prefork pool (Linux); the solo pool cannot stop a job.
    task_soft_time_limit=JOB_TIME_LIMIT_SECONDS,
    task_time_limit=JOB_TIME_LIMIT_SECONDS + 60,
    beat_schedule={
        "recover-interrupted-documents": {"task": "papeer.recover", "schedule": 60.0},
        "delete-expired-anonymous-data": {"task": "papeer.cleanup", "schedule": 3600.0},
    },
)


def _documents() -> Documents:
    return Documents(get_session_factory())


def send(task, document_id: uuid.UUID, **options: object) -> None:
    """Send a job. Failing is not an error for the user: the document is already
    saved in PostgreSQL, and recover() sends the message again later."""
    try:
        task.apply_async([str(document_id)], **options)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Job not sent, will retry later (%s)", type(exc).__name__)


class Heartbeat:
    """Keeps a running document marked as alive, so recover() leaves it alone."""

    def __init__(self, documents: Documents, document: Document) -> None:
        self._documents, self._document = documents, document
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name="heartbeat", daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=20)

    def ensure_owned(self) -> None:
        from backend.ingestion.process import JobLostError

        if not self._documents.heartbeat(self._document):
            raise JobLostError

    def _beat(self) -> None:
        # Stops at the time limit, so a hung job is given to another worker.
        deadline = time.monotonic() + JOB_TIME_LIMIT_SECONDS
        while not self._stop.wait(HEARTBEAT_SECONDS) and time.monotonic() < deadline:
            try:
                if not self._documents.heartbeat(self._document):
                    return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Heartbeat failed, trying again (%s)", type(exc).__name__)


def retry_delay(attempt: int) -> int:
    """About 30 s, 1 min, 2 min; the jitter keeps failed jobs apart."""
    return round(RETRY_BASE_SECONDS * 2 ** (attempt - 1) * random.uniform(0.75, 1.25))


@app.task(name="papeer.ingest")
def ingest(document_id: str) -> None:
    """Index one document."""
    from backend.ingestion.process import (
        JobLostError,
        RejectedDocumentError,
        erase_vectors,
        process_document,
    )

    documents = _documents()
    document = documents.claim(uuid.UUID(document_id))
    if document is None:
        logger.info("Nothing to do for document %s", document_id)
        return
    settings = load_settings()
    logger.info("Processing document %s (attempt %d)", document_id, document.attempts)
    try:
        with Heartbeat(documents, document) as heartbeat:
            result = process_document(document, settings, heartbeat.ensure_owned)
        if not documents.finish(document, result.chunk_count, result.warnings, result.title):
            raise JobLostError
        logger.info("Document %s is ready (%d chunks)", document_id, result.chunk_count)
    except JobLostError:
        logger.info("Document %s was deleted or taken over", document_id)
        if documents.is_deleted(document.id):
            # erase() may have run before this job's last write: clean up after it.
            erase_vectors(document, settings)
    except RejectedDocumentError as exc:
        logger.info("Document %s was rejected", document_id)
        documents.fail(document, str(exc))
    except Exception as exc:  # including SoftTimeLimitExceeded
        logger.exception("Document %s failed (attempt %d)", document_id, document.attempts)
        if document.attempts >= MAX_ATTEMPTS:
            documents.fail(document, _final_message(exc))
        elif documents.requeue(document):
            send(ingest, document.id, countdown=retry_delay(document.attempts))


def _final_message(exc: Exception) -> str:
    from backend.guardrails import GuardrailError

    if isinstance(exc, GuardrailError):
        return "The safety scan is busy. Please try again in a few minutes."
    return GAVE_UP


@app.task(name="papeer.erase")
def erase(document_id: str) -> None:
    """Delete a document's vectors, figures and file, then its row."""
    from backend.ingestion.process import erase_document

    documents = _documents()
    document = documents.to_erase(uuid.UUID(document_id))
    if document is None:
        return
    # On an error the row stays, and recover() tries again.
    erase_document(document, load_settings())
    documents.remove(document.id)


@app.task(name="papeer.recover")
def recover() -> None:
    """Restart jobs whose worker crashed or whose message was lost."""
    to_process, to_erase = _documents().recover()
    for document_id in to_process:
        send(ingest, document_id)
    for document_id in to_erase:
        send(erase, document_id)
    if to_process or to_erase:
        logger.info("Recovered %d job(s), %d deletion(s)", len(to_process), len(to_erase))


@app.task(name="papeer.cleanup")
def cleanup() -> None:
    """Delete what the earlier anonymous version stored, after its 24 hours."""
    from backend.services import cleanup_expired

    cleanup_expired(load_settings())
