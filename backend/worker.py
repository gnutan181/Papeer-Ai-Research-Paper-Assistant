"""Celery application: receives messages from Redis and runs jobs.

    celery -A backend.worker worker -Q cpu,io -n main@%h   (add --pool=solo on Windows)
    celery -A backend.worker worker -Q vision -n vision@%h   charts and images
    celery -A backend.worker worker -Q ocr -n ocr@%h       scanned pages, hard tables

Keep the vision and ocr queues on workers of their own: a vision model takes
seconds a figure and Docling about half a minute a page, and text uploads
should not wait behind them.

Messages are sent by backend/dispatcher.py and only name a job. They may be
lost, late or repeated; backend/jobs/store.py decides what is still to do.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import shutil
import ssl
import tempfile
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

from celery import Celery, signals

from backend import providers
from backend.config import load_server_settings, load_settings
from backend.db import OutboxKind, Phase, get_session_factory
from backend.jobs.store import JobStore, Message
from backend.observability import configure, log_context

logger = logging.getLogger(__name__)
_server = load_server_settings()

app = Celery("papeer", broker=_server.redis_url)
app.conf.update(
    broker_connection_retry_on_startup=True,
    broker_connection_max_retries=None,  # outlive a Redis restart
    # rediss:// (Upstash and other hosted Redis): verify the certificate.
    broker_use_ssl={"ssl_cert_reqs": ssl.CERT_REQUIRED}
    if _server.redis_url.startswith("rediss://")
    else None,
    broker_transport_options={
        # Redis delivers an unacknowledged message again after this time, so it
        # must exceed the longest task. Crashes do not wait for it: the lease
        # in PostgreSQL ends after two minutes.
        "visibility_timeout": _server.job_time_limit_seconds * 2,
        "socket_connect_timeout": 5,
    },
    task_serializer="json",
    accept_content=["json"],
    task_ignore_result=True,  # PostgreSQL has the state
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    worker_hijack_root_logger=False,
    worker_cancel_long_running_tasks_on_connection_loss=False,  # the lease decides
    # Enforced by the prefork pool (Linux). The solo pool cannot stop a task.
    task_soft_time_limit=_server.job_time_limit_seconds,
    task_time_limit=_server.job_time_limit_seconds + 60,
    # Give back memory that PDF parsing and models leave behind.
    worker_max_tasks_per_child=50,
    worker_max_memory_per_child=3_000_000,  # KB
)

# Set when the worker is told to stop. Created before the pool forks, so its
# child processes see it too. Jobs then stop at their next checkpoint.
_stopping = multiprocessing.Event()


@lru_cache(maxsize=1)
def get_store() -> JobStore:
    return JobStore(get_session_factory(), _server)


# ── Tasks ─────────────────────────────────────────────────────────────────────


@app.task(name="papeer.run", bind=True)
def run(self, job_id: str, phase: str, correlation_id: str) -> None:
    from backend.jobs.runner import Runner

    worker_id = f"{self.request.hostname}:{os.getpid()}"
    Runner(get_store(), _server, load_settings, worker_id, _stopping.is_set).run(
        uuid.UUID(job_id), Phase(phase), correlation_id
    )


@app.task(name="papeer.clean")
def clean(job_id: str, correlation_id: str) -> None:
    """Remove checkpoints and unused vectors of a finished job."""
    from backend.jobs.pipeline import erase_version

    store = get_store()
    with log_context(correlation_id=correlation_id, job_id=job_id):
        found = store.to_clean(uuid.UUID(job_id))
        if found is None:
            return  # running again, or erased
        job, not_searchable = found
        superseded = store.is_superseded(job)
        erase_version(
            job,
            load_settings(),
            vectors=not_searchable,
            file=not_searchable and superseded,
        )
        store.mark_cleaned(job.id)


@app.task(name="papeer.erase")
def erase(document_id: str, correlation_id: str) -> None:
    """Remove everything about a deleted document, its row last."""
    from backend.jobs.pipeline import erase_version

    store = get_store()
    with log_context(correlation_id=correlation_id, document_id=document_id):
        found = store.to_erase(uuid.UUID(document_id))
        if found is None:
            return
        document, jobs = found
        settings = load_settings()
        for job in jobs:
            erase_version(job, settings, vectors=True, file=True)
            if job.file_key:
                store.forget_file(job.file_key)
        store.remove_document(document.id)
        logger.info("Document erased")


QUEUES = {Phase.PREPARE: "cpu", Phase.VISION: "vision", Phase.OCR: "ocr", Phase.PUBLISH: "io"}


def publish(message: Message) -> None:
    """Send one outbox message. Raises when Redis does not take it."""
    if message.kind is OutboxKind.INGEST:
        task, arguments = run, [str(message.job_id), message.phase, message.correlation_id]
        queue = QUEUES[Phase(message.phase)]
    elif message.kind is OutboxKind.CLEAN_VERSION:
        task, arguments, queue = clean, [str(message.job_id), message.correlation_id], "io"
    else:
        task, arguments, queue = erase, [str(message.document_id), message.correlation_id], "io"
    task.apply_async(arguments, queue=queue, retry=False)


# ── Process lifecycle ─────────────────────────────────────────────────────────


@signals.setup_logging.connect
def _setup_logging(**_kwargs: object) -> None:
    configure("worker")


@signals.worker_process_init.connect
def _forget_connections(**_kwargs: object) -> None:
    """A forked child must not share sockets with its parent."""
    get_store.cache_clear()
    get_session_factory.cache_clear()
    providers.get_redis.cache_clear()
    from backend.retrieval.multimodal_store import shared_client

    shared_client.cache_clear()


@signals.worker_process_init.connect
def _start_warm_up(**_kwargs: object) -> None:
    """Load the models beside start-up, so the first document does not wait for
    them. A job that comes first waits for the same load. In a thread, because
    Celery replaces a child that takes more than four seconds to start."""
    queues = frozenset(app.amqp.queues.consume_from)
    threading.Thread(target=_warm_up, args=(queues,), name="warm-up", daemon=True).start()


def _warm_up(queues: frozenset[str]) -> None:
    """Load the models that make text searchable, where that happens: on the cpu
    queue, which embeds and scans every document first. The vision and ocr
    workers load them when they have work, to save memory. Never raises: a job
    loads what is missing and reports its own errors."""
    try:
        from backend import guardrails
        from backend.embeddings.text_embeddings import embed_texts
        from backend.jobs import runner  # noqa: F401 - its imports take seconds

        settings = load_settings()
        if "cpu" in queues:
            embed_texts(["warm-up"])
            guardrails.warm_up(settings)
        logger.info("Models ready")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Models did not load yet (%s)", type(exc).__name__)


@signals.worker_shutting_down.connect
def _stop(**_kwargs: object) -> None:
    logger.info("Stopping: running jobs end at their next checkpoint")
    _stopping.set()


@signals.worker_ready.connect
def _ready(sender, **_kwargs: object) -> None:
    from backend.jobs.pipeline import TEMP_PREFIX

    # A killed worker cannot remove its own temporary files.
    for leftover in Path(tempfile.gettempdir()).glob(f"{TEMP_PREFIX}*"):
        if time.time() - leftover.stat().st_mtime > 2 * _server.job_time_limit_seconds:
            shutil.rmtree(leftover, ignore_errors=True)

    def announce() -> None:
        while not _stopping.is_set():
            try:
                providers.announce_worker(sender.hostname, sender.controller.concurrency)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not announce this worker (%s)", type(exc).__name__)
            time.sleep(30)

    threading.Thread(target=announce, name="announce", daemon=True).start()
    logger.info("Worker ready")
