"""Ingestion worker: SQS → parse, embed, index → PostgreSQL.

Run with:  python -m backend.cloud.worker

SQS delivers at least once, so a message only says "look at this job".
PostgreSQL decides who may run it. A message is deleted only when its job is
finished or no longer wanted; every failure leaves it in the queue, where it is
retried with backoff and finally moved to the dead-letter queue.
"""

from __future__ import annotations

import json
import logging
import os
import random
import signal
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from backend.cloud.db import make_engine, make_session_factory
from backend.cloud.errors import LeaseLostError, PermanentIngestionError
from backend.cloud.logs import (
    configure_logging,
    correlation_id,
    emit_metrics,
    safe_correlation_id,
)
from backend.cloud.models import Ingestion, SourceType
from backend.cloud.processor import IngestionProcessor
from backend.cloud.queue import IngestionQueue, ReceivedMessage
from backend.cloud.repository import ATTEMPTS_EXHAUSTED, ClaimKind, Repository
from backend.cloud.settings import CloudSettings
from backend.cloud.storage import DocumentStorage
from backend.config import load_settings

logger = logging.getLogger(__name__)

LOST_MESSAGE_SECONDS = 6 * 3600
PUBLISH_GRACE_SECONDS = 60
STALE_LEASE_SECONDS = 600
ABANDONED_UPLOAD_SECONDS = 24 * 3600


def retry_delay(attempt: int, base: int, maximum: int) -> int:
    """Exponential backoff with jitter, so failed jobs do not return together."""
    ceiling = min(maximum, base * 2 ** max(attempt - 1, 0))
    return round(random.uniform(ceiling / 2, ceiling))


def set_task_protection(enabled: bool, minutes: int = 60) -> None:
    """Ask ECS not to stop this task mid-job when scaling in or deploying."""
    agent = os.getenv("ECS_AGENT_URI")
    if not agent:
        return
    body = {"ProtectionEnabled": enabled} | ({"ExpiresInMinutes": minutes} if enabled else {})
    request = urllib.request.Request(
        f"{agent}/task-protection/v1/state",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="PUT",
    )
    try:
        urllib.request.urlopen(request, timeout=3).close()
    except OSError as exc:
        # Only an optimization: an interrupted job is released and retried.
        logger.warning("Task protection unavailable", extra={"reason": type(exc).__name__})


class JobLease:
    """Keeps the database lease and the SQS message alive while a job runs."""

    def __init__(
        self,
        ingestion: Ingestion,
        message: ReceivedMessage,
        repository: Repository,
        queue: IngestionQueue,
        settings: CloudSettings,
        on_alive: Callable[[], None],
        on_timeout: Callable[[], None],
    ) -> None:
        self._ingestion, self._message = ingestion, message
        self._repository, self._queue, self._settings = repository, queue, settings
        self._on_alive, self._on_timeout = on_alive, on_timeout
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name="heartbeat", daemon=True)

    def __enter__(self) -> JobLease:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=30)

    def ensure_held(self) -> None:
        """Ask PostgreSQL, right before writing, whether this job is still ours."""
        if not self._repository.extend_lease(self._ingestion, self._settings.lease_seconds):
            raise LeaseLostError

    def _beat(self) -> None:
        deadline = time.monotonic() + self._settings.job_timeout_seconds
        while not self._stop.wait(self._settings.heartbeat_seconds):
            if time.monotonic() > deadline:
                self._on_timeout()
                return
            try:
                if not self._repository.extend_lease(
                    self._ingestion, self._settings.lease_seconds
                ):
                    return  # ensure_held() stops the job at its next write
                self._queue.set_visibility(self._message, self._settings.lease_seconds)
                self._on_alive()
            except Exception:
                logger.exception("Heartbeat failed; trying again")


class Worker:
    def __init__(
        self,
        settings: CloudSettings,
        repository: Repository,
        queue: IngestionQueue,
        processor: IngestionProcessor,
        exit_process: Callable[[int], None] = os._exit,
    ) -> None:
        self._settings, self._repository = settings, repository
        self._queue, self._processor = queue, processor
        self._exit = exit_process
        self._stopping = threading.Event()
        self._current: tuple[Ingestion, ReceivedMessage] | None = None

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        maintenance = threading.Thread(target=self._maintain, name="maintenance", daemon=True)
        maintenance.start()
        failures = 0
        logger.info("Worker ready")
        while not self._stopping.is_set():
            self._alive()
            try:
                self.run_once()
                failures = 0
            except Exception:
                # SQS or PostgreSQL is unreachable; the message reappears later.
                failures += 1
                logger.exception("Worker iteration failed")
                self._stopping.wait(retry_delay(failures, base=2, maximum=60))
        logger.info("Worker stopped")

    def run_once(self, wait_seconds: int = 20) -> bool:
        """Handle at most one message; False when the queue was empty."""
        message = self._queue.receive(wait_seconds)
        if message is None:
            return False
        if self._stopping.is_set():
            self._queue.set_visibility(message, 0)  # let another worker have it
            return False
        context = correlation_id.set(
            safe_correlation_id(message.job.correlation_id if message.job else None)
        )
        try:
            self._handle(message)
        finally:
            correlation_id.reset(context)
        return True

    def _handle(self, message: ReceivedMessage) -> None:
        if message.job is None:
            logger.error("Unreadable message", extra={"message_id": message.message_id})
            self._queue.set_visibility(message, 0)  # goes on to the DLQ
            return
        settings = self._settings
        claim = self._repository.claim(
            message.job.ingestion_id, settings.lease_seconds, settings.sqs_max_receive_count
        )
        if claim.kind is ClaimKind.CLAIMED:
            self._queue.set_visibility(message, settings.lease_seconds)
            self._run_job(claim.ingestion, claim.source_type, message)
            return
        logger.info(
            "Job not started",
            extra={"ingestion_id": message.job.ingestion_id, "reason": claim.kind.value},
        )
        if claim.kind in (ClaimKind.DONE, ClaimKind.OBSOLETE):
            self._queue.delete(message)
        elif claim.kind is ClaimKind.BUSY:
            self._queue.set_visibility(message, claim.retry_after)
        else:
            # Permanently failed: never deleted, so it ends up in the DLQ.
            self._queue.set_visibility(message, 0)

    def _run_job(
        self, ingestion: Ingestion, source_type: SourceType, message: ReceivedMessage
    ) -> None:
        settings, started = self._settings, time.monotonic()
        details = {
            "ingestion_id": ingestion.id,
            "document_id": ingestion.document_id,
            "version": ingestion.version,
            "attempt": ingestion.attempts,
        }
        logger.info("Job started", extra=details)
        self._current = (ingestion, message)
        set_task_protection(True, minutes=settings.job_timeout_seconds // 60 + 5)
        lease = JobLease(
            ingestion,
            message,
            self._repository,
            self._queue,
            settings,
            self._alive,
            self._on_job_timeout,
        )
        try:
            with lease:
                result = self._processor.process(ingestion, source_type, lease.ensure_held)
                finished = self._repository.complete(
                    ingestion, result.chunk_count, result.warnings, result.title
                )
            if not finished:
                raise LeaseLostError
            self._queue.delete(message)
            seconds = round(time.monotonic() - started, 2)
            emit_metrics(JobsSucceeded=1, JobSeconds=seconds)
            logger.info(
                "Job finished",
                extra={**details, "chunks": result.chunk_count, "seconds": seconds},
            )
        except LeaseLostError:
            # Whoever owns the job now also handles the message.
            logger.warning("Job was taken over, replaced or deleted", extra=details)
        except PermanentIngestionError as exc:
            logger.warning("Job rejected", extra={**details, "reason": exc.code})
            self._fail(ingestion, message, exc.code, str(exc))
        except Exception as exc:
            logger.exception("Job attempt failed", extra=details)
            self._retry_or_fail(ingestion, message, type(exc).__name__)
        finally:
            self._current = None
            set_task_protection(False)

    def _retry_or_fail(self, ingestion: Ingestion, message: ReceivedMessage, code: str) -> None:
        settings = self._settings
        if ingestion.attempts >= settings.sqs_max_receive_count:
            text = "Processing kept failing. Please try again later."
            self._fail(ingestion, message, ATTEMPTS_EXHAUSTED, text)
        elif self._repository.release(ingestion, code[:64]):
            emit_metrics(JobsRetried=1)
            delay = retry_delay(
                ingestion.attempts, settings.retry_base_seconds, settings.retry_max_seconds
            )
            self._queue.set_visibility(message, delay)

    def _fail(self, ingestion: Ingestion, message: ReceivedMessage, code: str, text: str) -> None:
        if self._repository.fail(ingestion, code, text):
            emit_metrics(JobsFailed=1)
            self._queue.set_visibility(message, 0)

    # ── Stopping ──────────────────────────────────────────────────────────────

    def request_stop(self, *_signal_args: object) -> None:
        """SIGTERM: take no new job, and give the current one time to finish."""
        if self._stopping.is_set():
            return
        self._stopping.set()
        timer = threading.Timer(self._settings.shutdown_grace_seconds, self._give_up_job)
        timer.daemon = True
        timer.start()

    def _give_up_job(self) -> None:
        """Out of time before SIGKILL: hand the job to another worker now."""
        self._abandon("shutdown", count_attempt=False)
        self._exit(0)

    def _on_job_timeout(self) -> None:
        """A hung parser cannot be interrupted from Python, so end the process."""
        logger.error("Job exceeded its time limit; restarting the worker")
        self._abandon("timeout", count_attempt=True)
        self._exit(1)

    def _abandon(self, code: str, *, count_attempt: bool) -> None:
        current = self._current
        if current is None:
            return
        ingestion, message = current
        try:
            if count_attempt:
                self._retry_or_fail(ingestion, message, code)
            elif self._repository.release(ingestion, code, count_attempt=False):
                self._queue.set_visibility(message, 0)
        except Exception:
            # The lease expires on its own and the message reappears.
            logger.exception("Could not release the job")

    # ── Maintenance ───────────────────────────────────────────────────────────

    def maintain_once(self) -> None:
        """Recovery sweeps. Row locks let every worker run them at the same time."""
        settings, repository = self._settings, self._repository
        sweeps: dict[str, Callable[[], int]] = {
            "recovered": lambda: repository.recover_stale(
                STALE_LEASE_SECONDS, settings.sqs_max_receive_count
            ),
            "published": lambda: repository.publish_pending(
                PUBLISH_GRACE_SECONDS, LOST_MESSAGE_SECONDS, self._queue.publish
            ),
            "expired_uploads": lambda: repository.expire_uploads(ABANDONED_UPLOAD_SECONDS),
            "erased": lambda: repository.purge(
                settings.lease_seconds * 2, settings.upload_url_ttl_seconds, self._processor.erase
            ),
        }
        for name, sweep in sweeps.items():
            try:
                if count := sweep():
                    logger.info("Maintenance", extra={"sweep": name, "count": count})
            except Exception:
                logger.exception("Maintenance failed", extra={"sweep": name})
                emit_metrics(MaintenanceErrors=1)

    def _maintain(self) -> None:
        while not self._stopping.wait(self._settings.maintenance_interval_seconds):
            self.maintain_once()

    def _alive(self) -> None:
        """Touched regularly; the container health check looks at its age."""
        if self._settings.worker_health_file:
            Path(self._settings.worker_health_file).touch()


def main() -> None:
    configure_logging("worker")
    os.environ.setdefault("PAPEER_ROLE", "worker")
    settings = CloudSettings()
    engine = make_engine(settings)
    storage = DocumentStorage(settings)
    worker = Worker(
        settings,
        Repository(make_session_factory(engine)),
        IngestionQueue(settings),
        IngestionProcessor(load_settings(), storage),
    )
    signal.signal(signal.SIGTERM, worker.request_stop)
    signal.signal(signal.SIGINT, worker.request_stop)
    worker.run()
    engine.dispose()


if __name__ == "__main__":
    main()
