"""Every read and write of documents, jobs and the outbox.

PostgreSQL decides who may do what; nothing here talks to another service, so
no transaction is ever open during an external call. See docs/JOBS.md.

Lock order, to rule out deadlocks: user, then document, then job.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import ColumnElement, delete, exists, func, or_, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from backend.config import ServerSettings
from backend.db import (
    ACTIVE,
    RETRYABLE,
    Document,
    Job,
    JobEvent,
    Outbox,
    OutboxKind,
    Phase,
    SourceType,
    Stage,
    Status,
    StoredFile,
    UploadRequest,
)

LEASE_SECONDS = 120
HEARTBEAT_SECONDS = 30
# A worker that lost its lease may still have one write to Qdrant under way
# (at most 120 s). Clean up only after that write must have ended.
SETTLE_SECONDS = LEASE_SECONDS + 180
PUBLISH_LOCK_SECONDS = 60  # a dispatcher that dies mid-publish is replaced after this
LOST_MESSAGE_SECONDS = 600
ORPHAN_FILE_SECONDS = 60 * 60
KEEP_FAILED_ARTIFACTS = timedelta(days=7)
KEEP_EVENTS = timedelta(days=90)
KEEP_OUTBOX = timedelta(days=7)
KEEP_IDEMPOTENCY_KEYS = timedelta(days=1)
MAX_USER_RETRIES = 5
DISPATCHER_LOCK = 727275  # arbitrary; one dispatcher publishes at a time


class StoreError(Exception):
    """An expected refusal. The message is safe to show."""

    status_code, code = 400, "bad_request"


class NotFoundError(StoreError):
    # Also used for another user's document, so ids cannot be probed.
    status_code, code = 404, "not_found"


class ConflictError(StoreError):
    status_code, code = 409, "conflict"


class LimitError(StoreError):
    status_code, code = 429, "limit_reached"


class OverloadedError(StoreError):
    status_code, code = 503, "overloaded"


class IdempotencyError(StoreError):
    status_code, code = 422, "idempotency_key_reused"


@dataclass(frozen=True)
class NewSource:
    source_type: SourceType
    source_ref: str
    fingerprint: str
    title: str
    file_key: str | None = None
    size_bytes: int | None = None


@dataclass(frozen=True)
class RequestKey:
    """The caller's Idempotency-Key and a hash of what was requested."""

    key: str
    request_hash: str


@dataclass(frozen=True)
class Item:
    document: Document
    job: Job  # of the latest version


@dataclass(frozen=True)
class Message:
    outbox_id: int
    kind: OutboxKind
    document_id: uuid.UUID
    job_id: uuid.UUID | None
    phase: Phase | None
    correlation_id: str


@dataclass
class Recovered:
    crashed: int = 0
    dead: int = 0
    resent: int = 0
    cleanups: int = 0


@dataclass(frozen=True)
class Failure:
    code: str
    message: str
    stage: Stage | None = None
    detail: dict = field(default_factory=dict)


def in_seconds(seconds: float) -> ColumnElement[datetime]:
    """A time relative to the database clock, the only clock that counts."""
    return func.now() + timedelta(seconds=seconds)


def backoff(attempt: int, base: float, maximum: float) -> float:
    """Exponential, with jitter so that failed jobs do not come back together."""
    ceiling = min(maximum, base * 2 ** max(attempt - 1, 0))
    return random.uniform(ceiling / 2, ceiling)


class JobStore:
    def __init__(self, sessions: sessionmaker[Session], settings: ServerSettings) -> None:
        self._sessions, self._settings = sessions, settings
        # For reads, and for writes of one statement: without BEGIN and COMMIT
        # they take one round trip instead of three.
        self._single = sessionmaker(
            sessions.kw["bind"].execution_options(isolation_level="AUTOCOMMIT"),
            expire_on_commit=False,
        )

    # ── Submitting ────────────────────────────────────────────────────────────

    def find_request(self, user_id: uuid.UUID, request: RequestKey) -> Item | None:
        """The result of an earlier request with the same Idempotency-Key."""
        with self._single() as db:
            return self._find_request(db, user_id, request)

    def find_source(
        self, user_id: uuid.UUID, fingerprint: str, document_id: uuid.UUID | None = None
    ) -> Item | None:
        with self._single() as db:
            return self._find_source(db, user_id, fingerprint, document_id)

    def record_file(self, key: str, user_id: uuid.UUID) -> None:
        """Call before storing a file: until submit() commits, it is an orphan."""
        with self._single.begin() as db:
            db.add(StoredFile(key=key, user_id=user_id))

    def submit(
        self,
        user_id: uuid.UUID,
        new: NewSource,
        correlation_id: str,
        document_id: uuid.UUID | None = None,
        request: RequestKey | None = None,
    ) -> tuple[Item, bool]:
        """Commit document, job and outbox message together.

        With ``document_id`` this adds a new version. Returns False as second
        value when the request or its content was already known.
        """
        with self._sessions.begin() as db:
            self._lock_user(db, user_id)
            if request and (item := self._find_request(db, user_id, request)):
                return item, False
            item = self._find_source(db, user_id, new.fingerprint, document_id)
            created = item is None
            if item is None:
                self._check_limits(db, user_id, new_document=document_id is None)
                document = self._new_version(db, user_id, new, document_id)
                job = Job(
                    document_id=document.id,
                    user_id=user_id,
                    document_version=document.latest_version,
                    source_ref=new.source_ref,
                    fingerprint=new.fingerprint,
                    file_key=new.file_key,
                    size_bytes=new.size_bytes,
                    max_attempts=self._settings.job_max_attempts,
                    correlation_id=correlation_id,
                )
                db.add(job)
                db.flush()
                if new.file_key:
                    linked = db.execute(
                        update(StoredFile)
                        .where(StoredFile.key == new.file_key, StoredFile.job_id.is_(None))
                        .values(job_id=job.id)
                    )
                    if linked.rowcount != 1:
                        raise ConflictError("The upload took too long. Please try again.")
                self._send_ingest(db, job)
                self._event(db, job, f"user:{user_id}", "submitted")
                item = Item(document, job)
            if request:
                db.add(
                    UploadRequest(
                        user_id=user_id,
                        key=request.key,
                        request_hash=request.request_hash,
                        job_id=item.job.id,
                    )
                )
            db.flush()
            db.refresh(item.document)
            db.refresh(item.job)
            return item, created

    def _new_version(
        self, db: Session, user_id: uuid.UUID, new: NewSource, document_id: uuid.UUID | None
    ) -> Document:
        if document_id is None:
            document = Document(
                user_id=user_id,
                title=new.title[:500],
                source_type=new.source_type,
                fingerprint=new.fingerprint,
                latest_version=1,
            )
            db.add(document)
            db.flush()
            return document
        document = self._lock_document(db, user_id, document_id)
        # Work on older versions is pointless now. The active one stays
        # searchable until the new version is complete.
        self._cancel_jobs(db, document, f"user:{user_id}", "superseded")
        document.latest_version += 1
        document.fingerprint = new.fingerprint
        db.flush()
        return document

    # ── Reading ───────────────────────────────────────────────────────────────

    def list(self, user_id: uuid.UUID) -> list[Item]:
        with self._single() as db:
            rows = db.execute(self._items(user_id).order_by(Document.created_at.desc()))
            return [Item(*row) for row in rows]

    def get_document(self, user_id: uuid.UUID, document_id: uuid.UUID) -> Item:
        with self._single() as db:
            row = db.execute(self._items(user_id).where(Document.id == document_id)).first()
            if row is None:
                raise NotFoundError("Document not found.")
            return Item(*row)

    def get_version(self, user_id: uuid.UUID, document_id: uuid.UUID, version: int) -> Item:
        """One version of a user's document, with the job that processed it.
        For an answer's source, which names the version that was searched."""
        with self._single() as db:
            row = db.execute(
                select(Document, Job)
                .join(Job, Job.document_id == Document.id)
                .where(
                    Document.user_id == user_id,
                    Document.id == document_id,
                    Document.deleted_at.is_(None),
                    Job.document_version == version,
                )
            ).first()
            if row is None:
                raise NotFoundError("Document not found.")
            return Item(*row)

    def get_job(self, user_id: uuid.UUID | None, job_id: uuid.UUID) -> Job:
        """``user_id=None`` is for administrators only."""
        with self._single() as db:
            return self._job(db, user_id, job_id)

    def searchable(self, user_id: uuid.UUID) -> dict[str, str]:
        """{Qdrant document id: title} of complete, current documents."""
        from backend.db import index_id

        with self._single() as db:
            rows = db.execute(
                select(Document.id, Document.active_version, Document.title)
                .where(
                    Document.user_id == user_id,
                    Document.deleted_at.is_(None),
                    Document.active_version.is_not(None),
                )
                .order_by(Document.created_at.desc())
            )
            return {index_id(row.id, row.active_version): row.title for row in rows}

    def dead_letters(self, limit: int = 100) -> list[Job]:
        with self._single() as db:
            return [
                *db.scalars(
                    select(Job)
                    .where(Job.status == Status.DEAD_LETTERED)
                    .order_by(Job.completed_at.desc())
                    .limit(limit)
                )
            ]

    def events(self, job_id: uuid.UUID) -> list[JobEvent]:
        with self._single() as db:
            return [
                *db.scalars(select(JobEvent).where(JobEvent.job_id == job_id).order_by(JobEvent.id))
            ]

    def ping(self) -> None:
        """Raises when the database is unreachable or its tables are missing."""
        with self._single() as db:
            db.execute(select(Job.id).limit(1))

    # ── User actions ──────────────────────────────────────────────────────────

    def cancel(self, user_id: uuid.UUID, job_id: uuid.UUID) -> Job:
        """Cancel an unfinished job. Repeating it is fine."""
        with self._sessions.begin() as db:
            # Document before job, the lock order: cancelling may close it.
            self._lock_document(db, user_id, self._job(db, user_id, job_id).document_id)
            job = self._job(db, user_id, job_id, lock=True)
            if job.status == Status.CANCELLED:
                return job
            if job.status not in ACTIVE:
                raise ConflictError("This job has already finished.")
            self._cancel(db, job, f"user:{user_id}", "cancelled")
            db.flush()
            db.refresh(job)
            return job

    def retry(self, user_id: uuid.UUID | None, job_id: uuid.UUID, actor: str) -> Job:
        """Start a finished, unsuccessful job again from its last checkpoint.

        ``user_id=None`` is the administrative retry, without per-user limits.
        """
        with self._sessions.begin() as db:
            owner = self._job(db, user_id, job_id).user_id
            self._lock_user(db, owner)
            document_id = self._job(db, user_id, job_id).document_id
            document = self._lock_document(db, owner, document_id)
            job = self._job(db, user_id, job_id, lock=True)
            if job.status in ACTIVE:
                return job  # a repeated request
            if job.status not in RETRYABLE:
                raise ConflictError("This job has already completed.")
            if job.document_version != document.latest_version:
                raise ConflictError("A newer version of this document exists.")
            if user_id is not None:
                if job.manual_retries >= MAX_USER_RETRIES:
                    raise LimitError("This document was retried too often. Upload it again.")
                self._check_limits(db, owner, new_document=False)
            self._event(
                db, job, actor, "manual_retry", error_code=job.error_code, detail={"from": job.status}
            )
            # A cleanup still waiting for this job must not run any more.
            db.execute(
                update(Outbox)
                .where(
                    Outbox.job_id == job.id,
                    Outbox.kind == OutboxKind.CLEAN_VERSION,
                    Outbox.published_at.is_(None),
                )
                .values(published_at=func.now())
            )
            if job.cleaned_at is not None:
                job.phase = Phase.PREPARE  # its checkpoints are gone
            job.status = Status.PENDING
            job.attempt_count = job.stage_attempts = 0
            job.failed_stage = job.error_code = job.error_message = None
            job.deadline_at = job.completed_at = job.cleaned_at = None
            job.manual_retries += 1
            self._send_ingest(db, job)
            db.flush()
            db.refresh(job)
            return job

    def delete_documents(
        self, user_id: uuid.UUID, correlation_id: str, document_id: uuid.UUID | None = None
    ) -> int:
        """Hide documents at once; a worker then erases all their data."""
        with self._sessions.begin() as db:
            query = (
                select(Document)
                .where(Document.user_id == user_id, Document.deleted_at.is_(None))
                .order_by(Document.id)
                .with_for_update()
            )
            if document_id is not None:
                query = query.where(Document.id == document_id)
            documents = [*db.scalars(query)]
            if document_id is not None and not documents:
                raise NotFoundError("Document not found.")
            for document in documents:
                running = self._cancel_jobs(db, document, f"user:{user_id}", "document_deleted")
                document.deleted_at = func.now()
                db.add(
                    Outbox(
                        kind=OutboxKind.ERASE_DOCUMENT,
                        document_id=document.id,
                        correlation_id=correlation_id,
                        available_at=in_seconds(SETTLE_SECONDS if running else 0),
                    )
                )
            return len(documents)

    # ── Worker ────────────────────────────────────────────────────────────────

    def claim(self, job_id: uuid.UUID, phase: Phase, worker_id: str) -> Job | None:
        """Lease a QUEUED job. None for duplicate, late and unwanted messages."""
        current = exists().where(
            Document.id == Job.document_id,
            Document.deleted_at.is_(None),
            Document.latest_version == Job.document_version,
        )
        deadline = in_seconds(self._settings.job_deadline_seconds)
        with self._sessions.begin() as db:
            return db.scalar(
                update(Job)
                .where(
                    Job.id == job_id, Job.status == Status.QUEUED, Job.phase == phase, current
                )
                .values(
                    status=Status.PROCESSING,
                    worker_id=worker_id[:200],
                    lease_token=uuid.uuid4(),
                    lease_expires_at=in_seconds(LEASE_SECONDS),
                    heartbeat_at=func.now(),
                    attempt_count=func.greatest(Job.attempt_count, 1),
                    started_at=func.coalesce(Job.started_at, func.now()),
                    deadline_at=func.coalesce(Job.deadline_at, deadline),
                )
                .returning(Job)
                .execution_options(synchronize_session=False)
            )

    def heartbeat(self, job: Job, **progress: object) -> bool:
        """Renew the lease; False when this run no longer owns the job."""
        with self._single.begin() as db:
            result = db.execute(
                update(Job)
                .where(*_owned(job))
                .values(
                    lease_expires_at=in_seconds(LEASE_SECONDS), heartbeat_at=func.now(), **progress
                )
            )
            return result.rowcount == 1

    def record_stage(self, job: Job, stage: Stage, seconds: float) -> None:
        with self._single.begin() as db:
            self._event(
                db, job, "worker", "stage", stage=stage, duration_ms=round(seconds * 1000)
            )

    def next_phase(self, job: Job, phase: Phase) -> bool:
        """Put the job on the queue of another phase."""
        with self._sessions.begin() as db:
            if not self._release(db, job, status=Status.QUEUED, phase=phase, queued_at=func.now()):
                return False
            self._send_ingest(db, job, phase)
            return True

    def open_early(self, job: Job) -> bool:
        """Let questions search a first version while its later pages are still
        being processed. A document that already has a searchable version keeps
        it until the new one is complete. False when this run no longer owns
        the job."""
        with self._sessions.begin() as db:
            document = db.scalar(
                select(Document)
                .where(
                    Document.id == job.document_id,
                    Document.deleted_at.is_(None),
                    Document.latest_version == job.document_version,
                )
                .with_for_update()
            )
            if document is None or not db.scalar(select(exists().where(*_owned(job)))):
                return False
            if document.active_version is None:
                document.active_version = job.document_version
                self._event(db, job, "worker", "opened")
            return True

    def complete(
        self, job: Job, chunk_count: int, warnings: list[str], title: str | None
    ) -> bool:
        """Make this version the searchable one. Nothing is visible before."""
        with self._sessions.begin() as db:
            document = db.scalar(
                select(Document)
                .where(
                    Document.id == job.document_id,
                    Document.deleted_at.is_(None),
                    Document.latest_version == job.document_version,
                )
                .with_for_update()
            )
            if document is None or not self._release(
                db,
                job,
                status=Status.COMPLETED,
                completed_at=func.now(),
                chunk_count=chunk_count,
                warnings=warnings,
                error_code=None,
                error_message=None,
                progress_done=None,
                progress_total=None,
            ):
                return False
            previous = document.active_version
            document.active_version = job.document_version
            if title:
                document.title = title[:500]
            self._event(db, job, "worker", "completed", detail={"chunks": chunk_count})
            self._send_clean(db, job)  # the artifacts are no longer needed
            if previous not in (None, job.document_version):  # not opened early
                old = db.scalar(
                    select(Job).where(
                        Job.document_id == document.id, Job.document_version == previous
                    )
                )
                old.cleaned_at = None
                self._send_clean(db, old)
            return True

    def fail(self, job: Job, failure: Failure) -> bool:
        """A permanent error: FAILED, without further attempts."""
        return self._finish_badly(job, Status.FAILED, failure)

    def dead_letter(self, job: Job, failure: Failure) -> bool:
        return self._finish_badly(job, Status.DEAD_LETTERED, failure)

    def _finish_badly(self, job: Job, status: Status, failure: Failure) -> bool:
        with self._sessions.begin() as db:
            db.execute(  # document before job, the lock order
                select(Document.id).where(Document.id == job.document_id).with_for_update()
            )
            if not self._release(
                db,
                job,
                status=status,
                completed_at=func.now(),
                failed_stage=failure.stage,
                error_code=failure.code,
                error_message=failure.message,
            ):
                return False
            self._event(
                db,
                job,
                "worker",
                status.lower(),
                stage=failure.stage,
                error_code=failure.code,
                detail=failure.detail,
            )
            self._close_early(db, job)
            return True

    def retry_later(
        self,
        job: Job,
        delay: float,
        failure: Failure,
        *,
        counts: bool = True,
        phase: Phase | None = None,
    ) -> bool:
        """Try again after ``delay``. Waiting for a paused provider or a worker
        that is shutting down does not count as an attempt."""
        values: dict[str, object] = {"phase": phase or job.phase}
        if counts:
            same = job.failed_stage == failure.stage
            values |= {
                "attempt_count": Job.attempt_count + 1,
                "failed_stage": failure.stage,
                "stage_attempts": Job.stage_attempts + 1 if same else 1,
            }
        with self._sessions.begin() as db:
            if not self._release(
                db,
                job,
                status=Status.RETRYING,
                next_retry_at=in_seconds(delay),
                error_code=failure.code,
                error_message=failure.message,
                **values,
            ):
                return False
            self._send_ingest(db, job, phase, available_at=in_seconds(delay))
            self._event(
                db,
                job,
                "worker",
                "retry" if counts else "deferred",
                stage=failure.stage,
                error_code=failure.code,
                detail={**failure.detail, "delay_seconds": round(delay)},
            )
            return True

    def to_clean(self, job_id: uuid.UUID) -> tuple[Job, bool] | None:
        """A finished job whose leftovers may go, and whether its vectors may."""
        with self._single() as db:
            row = db.execute(
                select(Job, Document)
                .join(Document, Document.id == Job.document_id)
                .where(Job.id == job_id, Job.status.not_in(ACTIVE))
            ).first()
            if row is None:
                return None
            job, document = row
            return job, document.active_version != job.document_version

    def is_superseded(self, job: Job) -> bool:
        with self._single() as db:
            latest = db.scalar(
                select(Document.latest_version).where(Document.id == job.document_id)
            )
            return latest is None or latest > job.document_version

    def mark_cleaned(self, job_id: uuid.UUID) -> None:
        with self._sessions.begin() as db:
            db.execute(
                update(Job)
                .where(Job.id == job_id, Job.status.not_in(ACTIVE))
                .values(cleaned_at=func.now())
            )

    def to_erase(self, document_id: uuid.UUID) -> tuple[Document, list[Job]] | None:
        with self._single() as db:
            document = db.scalar(
                select(Document).where(
                    Document.id == document_id, Document.deleted_at.is_not(None)
                )
            )
            if document is None:
                return None
            jobs = db.scalars(select(Job).where(Job.document_id == document_id))
            return document, [*jobs]

    def remove_document(self, document_id: uuid.UUID) -> None:
        """The last step of an erasure; jobs go with it, the audit trail stays."""
        with self._sessions.begin() as db:
            db.execute(
                delete(Document).where(
                    Document.id == document_id, Document.deleted_at.is_not(None)
                )
            )

    def forget_file(self, key: str) -> None:
        with self._sessions.begin() as db:
            db.execute(delete(StoredFile).where(StoredFile.key == key))

    # ── Dispatcher ────────────────────────────────────────────────────────────

    def take_messages(self, limit: int = 50) -> list[Message]:
        """Reserve messages that are due. mark_published() confirms them;
        without it they come back, so a message can be sent twice."""
        per_user = self._settings.max_running_jobs_per_user
        in_redis = (
            select(Job.user_id, func.count().label("running"))
            .where(Job.status.in_([Status.QUEUED, Status.PROCESSING]))
            .group_by(Job.user_id)
            .subquery()
        )
        due = (Outbox.published_at.is_(None), Outbox.available_at <= func.now())
        waiting = (
            select(
                Outbox.id,
                Job.user_id,
                func.row_number()
                .over(partition_by=Job.user_id, order_by=(Outbox.available_at, Outbox.id))
                .label("place"),
            )
            .join(Job, Job.id == Outbox.job_id)
            .where(
                *due,
                Outbox.kind == OutboxKind.INGEST,
                Job.status.in_([Status.PENDING, Status.RETRYING]),
            )
            .subquery()
        )
        with self._sessions.begin() as db:
            if not db.scalar(
                text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": DISPATCHER_LOCK}
            ):
                return []
            # Each user's first jobs go before anyone's later ones.
            allowed = db.execute(
                select(waiting.c.id)
                .outerjoin(in_redis, in_redis.c.user_id == waiting.c.user_id)
                .where(waiting.c.place <= per_user - func.coalesce(in_redis.c.running, 0))
                .order_by(waiting.c.place, waiting.c.id)
                .limit(limit)
            )
            ids = [row.id for row in allowed]
            held_back = exists().where(
                Job.id == Outbox.job_id,
                Outbox.kind == OutboxKind.INGEST,
                Job.status.in_([Status.PENDING, Status.RETRYING]),
            )
            rows = [
                *db.scalars(
                    select(Outbox)
                    .where(*due, or_(Outbox.id.in_(ids), ~held_back))
                    .order_by(Outbox.id)
                    .limit(limit)
                    .with_for_update(skip_locked=True)
                )
            ]
            return [message for row in rows if (message := self._reserve(db, row))]

    def _reserve(self, db: Session, row: Outbox) -> Message | None:
        if row.kind == OutboxKind.INGEST:
            # A worker may hold this job while it waits for our outbox row: never
            # wait for it here. The message stays due and is taken next time.
            job = db.scalar(
                select(Job).where(Job.id == row.job_id).with_for_update(skip_locked=True)
            )
            if job is None and db.scalar(select(exists().where(Job.id == row.job_id))):
                return None
            if job is None or job.status not in (
                Status.PENDING,
                Status.RETRYING,
                Status.QUEUED,
            ):
                row.published_at = func.now()  # cancelled or already running
                return None
            job.status = Status.QUEUED
            job.next_retry_at = None
            job.queued_at = func.now()
            row.phase = job.phase
        row.attempts += 1
        row.available_at = in_seconds(PUBLISH_LOCK_SECONDS)
        return Message(
            row.id,
            OutboxKind(row.kind),
            row.document_id,
            row.job_id,
            Phase(row.phase) if row.phase else None,
            row.correlation_id,
        )

    def mark_published(self, outbox_id: int) -> None:
        with self._sessions.begin() as db:
            db.execute(
                update(Outbox)
                .where(Outbox.id == outbox_id, Outbox.published_at.is_(None))
                .values(published_at=func.now())
            )

    def publish_failed(self, outbox_id: int) -> None:
        """Redis is down: try again soon, but less and less often."""
        with self._sessions.begin() as db:
            row = db.get(Outbox, outbox_id)
            if row and row.published_at is None:
                row.available_at = in_seconds(backoff(row.attempts, base=2, maximum=60))

    def seconds_until_work(self) -> float | None:
        """When the dispatcher must look again; None when everything is done."""
        with self._single() as db:
            wait = func.extract("epoch", func.min(Outbox.available_at) - func.now())
            due = db.scalar(select(wait).where(Outbox.published_at.is_(None)))
            unfinished = db.scalar(select(exists().where(Job.status.in_(ACTIVE))))
        if due is None and not unfinished:
            return None
        # Unfinished jobs also need checking for crashes and free places.
        return min(float(due) if due is not None else 15.0, 15.0)

    def recover(self) -> Recovered:
        """Restart what a crash, a Redis restart or a lost message interrupted."""
        done = Recovered()
        with self._sessions.begin() as db:
            crashed = db.scalars(
                select(Job)
                .where(Job.status == Status.PROCESSING, Job.lease_expires_at < func.now())
                .limit(100)
                .with_for_update(skip_locked=True)
            )
            for job in crashed:
                self._recover_crashed(db, job, done)
        with self._sessions.begin() as db:
            unsent = exists().where(
                Outbox.job_id == Job.id,
                Outbox.kind == OutboxKind.INGEST,
                Outbox.published_at.is_(None),
            )
            lost = db.scalars(
                select(Job)
                .where(
                    Job.status == Status.QUEUED,
                    Job.queued_at < in_seconds(-LOST_MESSAGE_SECONDS),
                    ~unsent,
                )
                .limit(100)
                .with_for_update(skip_locked=True)
            )
            for job in lost:
                job.queued_at = func.now()
                self._send_ingest(db, job)
                done.resent += 1
        done.cleanups = self._resend_cleanups()
        return done

    def _recover_crashed(self, db: Session, job: Job, done: Recovered) -> None:
        job.lease_token = job.lease_expires_at = None
        job.attempt_count += 1
        job.error_code = "worker_lost"
        expired = job.deadline_at is not None and job.deadline_at < db.scalar(
            select(func.now())
        )
        if expired or job.attempt_count > job.max_attempts:
            job.status = Status.DEAD_LETTERED
            job.completed_at = func.now()
            job.error_message = "Processing was interrupted too often."
            self._event(db, job, "system", "dead_lettered", error_code="worker_lost")
            done.dead += 1
            return
        delay = backoff(job.attempt_count - 1, 5, self._settings.retry_max_delay_seconds)
        job.status = Status.RETRYING
        job.next_retry_at = in_seconds(delay)
        job.error_message = "Processing was interrupted and will continue."
        self._send_ingest(db, job, available_at=in_seconds(delay))
        self._event(db, job, "system", "retry", error_code="worker_lost")
        done.crashed += 1

    def _resend_cleanups(self) -> int:
        """Cleanup messages may get lost too; the rows say what is still to do."""
        old = in_seconds(-(SETTLE_SECONDS + LOST_MESSAGE_SECONDS))
        with self._sessions.begin() as db:
            sent = exists().where(
                Outbox.kind == OutboxKind.CLEAN_VERSION,
                Outbox.job_id == Job.id,
                Outbox.created_at > in_seconds(-LOST_MESSAGE_SECONDS),
            )
            unsent = exists().where(
                Outbox.kind == OutboxKind.CLEAN_VERSION,
                Outbox.job_id == Job.id,
                Outbox.published_at.is_(None),
            )
            jobs = [
                *db.scalars(
                    select(Job)
                    .where(
                        Job.cleaned_at.is_(None),
                        or_(
                            Job.status.in_([Status.COMPLETED, Status.CANCELLED])
                            & (Job.completed_at < old),
                            # Kept for a while, so a manual retry can resume.
                            Job.status.in_([Status.FAILED, Status.DEAD_LETTERED])
                            & (Job.completed_at < func.now() - KEEP_FAILED_ARTIFACTS),
                        ),
                        ~sent,
                        ~unsent,
                    )
                    .limit(100)
                )
            ]
            for job in jobs:
                self._send_clean(db, job)
            sent_erase = exists().where(
                Outbox.kind == OutboxKind.ERASE_DOCUMENT,
                Outbox.document_id == Document.id,
                or_(
                    Outbox.published_at.is_(None),
                    Outbox.created_at > in_seconds(-LOST_MESSAGE_SECONDS),
                ),
            )
            erasures = [
                *db.scalars(
                    select(Document.id)
                    .where(Document.deleted_at < old, ~sent_erase)
                    .limit(100)
                )
            ]
            for document_id in erasures:
                db.add(
                    Outbox(
                        kind=OutboxKind.ERASE_DOCUMENT,
                        document_id=document_id,
                        correlation_id=f"recover-{document_id}",
                    )
                )
            return len(jobs) + len(erasures)

    def orphan_files(self, limit: int = 100) -> list[str]:
        """Files whose request died before its document was committed."""
        with self._single() as db:
            return [
                *db.scalars(
                    select(StoredFile.key).where(*_ORPHANED).limit(limit)
                )
            ]

    def take_orphan(self, key: str) -> bool:
        """Forget the file before deleting it: a slow submit() then fails
        instead of creating a document without its file."""
        with self._sessions.begin() as db:
            result = db.execute(delete(StoredFile).where(StoredFile.key == key, *_ORPHANED))
            return result.rowcount == 1

    def give_back_orphan(self, key: str) -> None:
        with self._sessions.begin() as db:
            owner = uuid.UUID(key.split("/")[1])  # uploads/<user>/<file>
            db.add(StoredFile(key=key, user_id=owner, created_at=in_seconds(-ORPHAN_FILE_SECONDS)))

    def prune(self) -> None:
        """Delete history nobody needs any more."""
        with self._sessions.begin() as db:
            now = func.now()
            db.execute(delete(JobEvent).where(JobEvent.created_at < now - KEEP_EVENTS))
            db.execute(delete(Outbox).where(Outbox.published_at < now - KEEP_OUTBOX))
            db.execute(
                delete(UploadRequest).where(
                    UploadRequest.created_at < now - KEEP_IDEMPOTENCY_KEYS
                )
            )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _items(user_id: uuid.UUID):
        return (
            select(Document, Job)
            .join(
                Job,
                (Job.document_id == Document.id)
                & (Job.document_version == Document.latest_version),
            )
            .where(Document.user_id == user_id, Document.deleted_at.is_(None))
        )

    def _find_request(
        self, db: Session, user_id: uuid.UUID, request: RequestKey
    ) -> Item | None:
        known = db.get(UploadRequest, (user_id, request.key))
        if known is None:
            return None
        if known.request_hash != request.request_hash:
            raise IdempotencyError("This Idempotency-Key was used for a different request.")
        row = db.execute(
            select(Document, Job)
            .join(Job, Job.document_id == Document.id)
            .where(Job.id == known.job_id, Document.deleted_at.is_(None))
        ).first()
        if row is None:
            raise ConflictError("The document of this request was deleted since.")
        return Item(*row)

    def _find_source(
        self,
        db: Session,
        user_id: uuid.UUID,
        fingerprint: str,
        document_id: uuid.UUID | None,
    ) -> Item | None:
        row = db.execute(
            self._items(user_id).where(Document.fingerprint == fingerprint)
        ).first()
        if row is None:
            return None
        if document_id is not None and row[0].id != document_id:
            raise ConflictError("You already have this content as another document.")
        return Item(*row)

    @staticmethod
    def _lock_user(db: Session, user_id: uuid.UUID) -> None:
        """One submission at a time per user, so parallel requests obey limits."""
        db.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:user, 0))"),
            {"user": str(user_id)},
        )

    @staticmethod
    def _lock_document(db: Session, user_id: uuid.UUID, document_id: uuid.UUID) -> Document:
        document = db.scalar(
            select(Document)
            .where(
                Document.id == document_id,
                Document.user_id == user_id,
                Document.deleted_at.is_(None),
            )
            .with_for_update()
        )
        if document is None:
            raise NotFoundError("Document not found.")
        return document

    @staticmethod
    def _job(
        db: Session, user_id: uuid.UUID | None, job_id: uuid.UUID, lock: bool = False
    ) -> Job:
        query = (
            select(Job)
            .join(Document, Document.id == Job.document_id)
            .where(Job.id == job_id, Document.deleted_at.is_(None))
            .execution_options(populate_existing=True)
        )
        if user_id is not None:
            query = query.where(Job.user_id == user_id)
        if lock:
            query = query.with_for_update(of=Job)
        job = db.scalar(query)
        if job is None:
            raise NotFoundError("Job not found.")
        return job

    def _check_limits(self, db: Session, user_id: uuid.UUID, new_document: bool) -> None:
        settings = self._settings
        active = Job.status.in_(ACTIVE)
        if db.scalar(select(func.count()).select_from(Job).where(active)) >= (
            settings.max_queue_depth
        ):
            raise OverloadedError("Papeer is very busy. Please try again in a few minutes.")
        mine = select(func.count()).select_from(Job).where(active, Job.user_id == user_id)
        if db.scalar(mine) >= settings.max_active_jobs_per_user:
            raise LimitError("Please wait for your current documents to finish processing.")
        if new_document:
            total = db.scalar(
                select(func.count())
                .select_from(Document)
                .where(Document.user_id == user_id, Document.deleted_at.is_(None))
            )
            if total >= settings.max_documents_per_user:
                raise LimitError(
                    f"You can keep up to {settings.max_documents_per_user} documents. "
                    "Delete some first."
                )

    def _cancel_jobs(self, db: Session, document: Document, actor: str, reason: str) -> bool:
        """Cancel a document's unfinished jobs; True if a worker was running one."""
        jobs = [
            *db.scalars(
                select(Job)
                .where(Job.document_id == document.id, Job.status.in_(ACTIVE))
                .order_by(Job.document_version)
                .with_for_update()
            )
        ]
        was_running = False
        for job in jobs:
            was_running |= self._cancel(db, job, actor, reason)
        return was_running

    def _cancel(self, db: Session, job: Job, actor: str, reason: str) -> bool:
        running = job.status == Status.PROCESSING
        job.status = Status.CANCELLED
        job.lease_token = job.lease_expires_at = job.next_retry_at = None
        job.completed_at = func.now()
        job.error_code, job.error_message = reason, None
        self._event(db, job, actor, "cancelled", error_code=reason)
        self._close_early(db, job)
        self._send_clean(db, job, delay=SETTLE_SECONDS if running else 0)
        return running

    @staticmethod
    def _close_early(db: Session, job: Job) -> None:
        """An unfinished version opened early stops being searchable when its
        job ends without completing. The caller holds the document's lock."""
        db.execute(
            update(Document)
            .where(
                Document.id == job.document_id,
                Document.active_version == job.document_version,
            )
            .values(active_version=None)
            .execution_options(synchronize_session=False)
        )

    @staticmethod
    def _release(db: Session, job: Job, **values: object) -> bool:
        """End this run. Only its owner can, and only while the lease lasts."""
        result = db.execute(
            update(Job)
            .where(*_owned(job))
            .values(lease_token=None, lease_expires_at=None, **values)
            .execution_options(synchronize_session=False)
        )
        return result.rowcount == 1

    @staticmethod
    def _send_ingest(
        db: Session, job: Job, phase: Phase | None = None, available_at: object = None
    ) -> None:
        # The message that started this run may not be marked as sent yet.
        db.execute(
            update(Outbox)
            .where(
                Outbox.job_id == job.id,
                Outbox.kind == OutboxKind.INGEST,
                Outbox.published_at.is_(None),
            )
            .values(published_at=func.now())
        )
        db.add(
            Outbox(
                kind=OutboxKind.INGEST,
                document_id=job.document_id,
                job_id=job.id,
                phase=phase or job.phase,
                correlation_id=job.correlation_id,
                available_at=func.now() if available_at is None else available_at,
            )
        )

    @staticmethod
    def _send_clean(db: Session, job: Job, delay: float = 0) -> None:
        db.add(
            Outbox(
                kind=OutboxKind.CLEAN_VERSION,
                document_id=job.document_id,
                job_id=job.id,
                correlation_id=job.correlation_id,
                available_at=in_seconds(delay),
            )
        )

    @staticmethod
    def _event(db: Session, job: Job, actor: str, action: str, **values: object) -> None:
        db.add(
            JobEvent(
                job_id=job.id,
                user_id=job.user_id,
                actor=actor,
                action=action,
                attempt=job.attempt_count,
                **{"detail": {}, **values},
            )
        )


def _owned(job: Job) -> tuple[ColumnElement[bool], ...]:
    """The fence: this run, still running, with a lease that has not expired."""
    return (
        Job.id == job.id,
        Job.status == Status.PROCESSING,
        Job.lease_token == job.lease_token,
        Job.lease_expires_at > func.now(),
    )


_ORPHANED = (
    StoredFile.job_id.is_(None),
    StoredFile.created_at < func.now() - timedelta(seconds=ORPHAN_FILE_SECONDS),
)
