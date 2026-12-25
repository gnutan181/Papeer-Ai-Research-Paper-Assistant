"""Runs one phase of one job: claims it, keeps its lease, handles its errors."""

from __future__ import annotations

import logging
import random
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Self

from backend import providers
from backend.config import ServerSettings, Settings
from backend.db import Job, Phase, Stage
from backend.jobs import pipeline
from backend.jobs.errors import (
    POLICIES,
    JobError,
    JobLostError,
    ShuttingDownError,
    classify,
    permanent,
)
from backend.jobs.store import HEARTBEAT_SECONDS, Failure, JobStore, backoff
from backend.observability import log_context, tracer

logger = logging.getLogger(__name__)
PAUSING_CODES = {"rate_limited", "provider_unavailable", "network_error"}
WORK = {
    Phase.PREPARE: pipeline.prepare,
    Phase.VISION: pipeline.describe,
    Phase.OCR: pipeline.recognise,
}
DEADLINE = "deadline_exceeded"


class JobRun:
    """The pipeline's view of its job; implements pipeline.Run."""

    def __init__(
        self, store: JobStore, job: Job, time_limit: float, stopping: Callable[[], bool]
    ) -> None:
        self.job = job
        self.current_stage: Stage | None = Stage(job.stage) if job.stage else None
        self.current_provider: str | None = None
        self._store, self._stopping = store, stopping
        self._time_limit = time_limit
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._beat, name="heartbeat", daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._done.set()
        self._thread.join(timeout=20)

    def _beat(self) -> None:
        """Renew the lease while a stage is busy. Stops at the time limit, so a
        hung worker loses the job instead of keeping it forever."""
        end = time.monotonic() + self._time_limit
        while not self._done.wait(HEARTBEAT_SECONDS) and time.monotonic() < end:
            try:
                if not self._store.heartbeat(self.job):
                    return  # ensure_owned() will tell the pipeline
            except Exception as exc:  # noqa: BLE001
                logger.warning("Heartbeat failed, trying again (%s)", type(exc).__name__)

    # ── Used by the pipeline ──────────────────────────────────────────────────

    def ensure_owned(self) -> None:
        self._check(self._store.heartbeat(self.job))

    def open(self) -> None:
        """Questions may search what is stored so far (of a first version)."""
        self._check(self._store.open_early(self.job))

    def report(self, parts: dict, done: int, total: int) -> None:
        """What is ready, and what each page still waits for."""
        self._check(
            self._store.heartbeat(
                self.job, parts=parts, progress_done=done, progress_total=total
            )
        )

    def _check(self, owned: bool) -> None:
        if not owned:
            raise JobLostError
        if self._stopping():
            raise ShuttingDownError
        if self.job.deadline_at and datetime.now(UTC) > self.job.deadline_at:
            raise permanent(DEADLINE, "Processing took too long in total.")

    @contextmanager
    def stage(self, stage: Stage) -> Iterator[None]:
        self.current_stage = stage
        with log_context(stage=stage.value), tracer.start_as_current_span(
            f"ingest.{stage.lower()}",
            attributes={
                "job.id": str(self.job.id),
                "document.id": str(self.job.document_id),
                "job.attempt": self.job.attempt_count,
            },
            record_exception=False,  # messages may quote the document
        ):
            self._check(
                self._store.heartbeat(
                    self.job, stage=stage, progress_done=None, progress_total=None
                )
            )
            started = time.perf_counter()
            yield
            seconds = time.perf_counter() - started
            self._store.record_stage(self.job, stage, seconds)
            logger.info("Stage finished", extra={"duration_ms": round(seconds * 1000)})

    @contextmanager
    def provider(self, name: str) -> Iterator[None]:
        """Names the service in use, so that its errors are attributed to it."""
        previous, self.current_provider = self.current_provider, name
        yield
        self.current_provider = previous  # kept on an error, for classify()


class Runner:
    def __init__(
        self,
        store: JobStore,
        server: ServerSettings,
        load_settings: Callable[[], Settings],
        worker_id: str,
        stopping: Callable[[], bool] = lambda: False,
    ) -> None:
        self._store, self._server = store, server
        self._load_settings, self._worker_id = load_settings, worker_id
        self._stopping = stopping

    def run(self, job_id: uuid.UUID, phase: Phase, correlation_id: str) -> None:
        with log_context(correlation_id=correlation_id, job_id=str(job_id)):
            job = self._store.claim(job_id, phase, self._worker_id)
            if job is None:
                logger.info("Nothing to do: duplicate, finished or cancelled")
                return
            with log_context(
                document_id=str(job.document_id),
                tenant_id=str(job.user_id),
                attempt=job.attempt_count,
            ):
                self._run_claimed(job, phase)

    def _run_claimed(self, job: Job, phase: Phase) -> None:
        run = JobRun(
            self._store, job, self._server.job_time_limit_seconds, self._stopping
        )
        if job.deadline_at and datetime.now(UTC) > job.deadline_at:
            failure = Failure(DEADLINE, "Processing took too long in total.", run.current_stage)
            self._store.dead_letter(job, failure)
            return
        # Every phase stores batches, so each needs Qdrant; figures need vision.
        needed = ("vision", "qdrant") if phase is Phase.VISION else ("groq", "qdrant")
        if wait := providers.paused_for(*needed):
            # Someone already found this provider to be down. Do not pile on.
            delay = wait + random.uniform(1, 15)
            if job.deadline_at and datetime.now(UTC).timestamp() + delay > (
                job.deadline_at.timestamp()
            ):
                failure = Failure(DEADLINE, "Processing took too long in total.", run.current_stage)
                self._store.dead_letter(job, failure)  # no point in waiting
                return
            failure = Failure(
                "provider_paused", "A service is busy. We will try again.", run.current_stage
            )
            self._store.retry_later(job, delay, failure, counts=False)
            return
        logger.info("Phase started", extra={"phase": phase.value})
        started = time.perf_counter()
        try:
            with run:
                settings = self._load_settings()
                if phase is Phase.PUBLISH:
                    pipeline.publish(run, settings, self._store.complete)
                else:
                    following = WORK[phase](run, settings)
                    if following is Phase.PUBLISH:
                        # One quick check: not worth a trip through the queue.
                        pipeline.publish(run, settings, self._store.complete)
                    elif not self._store.next_phase(job, following):
                        raise JobLostError
                    else:
                        # Otherwise it waits for the dispatcher's next look.
                        providers.wake_dispatcher()
        except JobLostError:
            # Cancelling, deleting and replacing already planned the cleanup.
            logger.info("Job was cancelled, replaced or taken over")
        except ShuttingDownError:
            failure = Failure(
                "worker_stopping", "Processing will continue shortly.", run.current_stage
            )
            self._store.retry_later(job, 1, failure, counts=False)
            logger.info("Job released: the worker is stopping")
        except pipeline.CheckpointMissingError as exc:
            failure = Failure(exc.code, exc.message, run.current_stage)
            self._retry(job, run, failure, None, Phase.PREPARE)
        except Exception as exc:  # noqa: BLE001 - every outcome must be recorded
            self._handle(job, run, exc)
        else:
            logger.info(
                "Phase finished",
                extra={
                    "phase": phase.value,
                    "duration_ms": round((time.perf_counter() - started) * 1000),
                },
            )

    def _handle(self, job: Job, run: JobRun, exc: Exception) -> None:
        error = classify(exc, run.current_provider)
        failure = Failure(
            error.code,
            error.message,
            run.current_stage,
            # Where it happened, for a person looking at the dead-letter list.
            {"exception": type(exc).__name__, "provider": error.provider},
        )
        logger.warning(
            "Attempt failed",
            exc_info=exc,
            extra={
                "error_code": error.code,
                "transient": error.transient,
                "stage": run.current_stage,
                "provider": error.provider,
            },
        )
        if error.provider and error.code in PAUSING_CODES:
            providers.pause(error.provider, error.retry_after)
        if error.code == DEADLINE:
            self._store.dead_letter(job, failure)
        elif not error.transient:
            self._store.fail(job, failure)
        else:
            self._retry(job, run, failure, error, None)

    def _retry(
        self,
        job: Job,
        run: JobRun,
        failure: Failure,
        error: JobError | None,
        phase: Phase | None,
    ) -> None:
        policy = POLICIES[run.current_stage]
        failures = 1 + (
            job.stage_attempts if job.failed_stage == failure.stage else 0
        )
        maximum = self._server.retry_max_delay_seconds
        delay = backoff(failures, policy.base_seconds, maximum)
        if error and error.retry_after:
            # The provider knows best. A little extra keeps jobs from all
            # coming back in the same second.
            delay = max(delay, error.retry_after + random.uniform(0, 5))
        out_of_time = (
            job.deadline_at is not None
            and datetime.now(UTC).timestamp() + delay > job.deadline_at.timestamp()
        )
        if job.attempt_count >= job.max_attempts or failures >= policy.attempts or out_of_time:
            self._store.dead_letter(job, failure)
            logger.error("Job moved to the dead-letter list", extra={"error_code": failure.code})
            return
        self._store.retry_later(job, delay, failure, phase=phase)
