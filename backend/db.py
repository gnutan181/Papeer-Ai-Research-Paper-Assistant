"""Neon PostgreSQL: tables, job states and the connection pool."""

from __future__ import annotations

import enum
import time
import uuid
from datetime import datetime
from functools import lru_cache
from typing import ClassVar

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Engine,
    ForeignKeyConstraint,
    Identity,
    Index,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import InvalidatePoolError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from backend.config import load_server_settings


class Status(enum.StrEnum):
    PENDING = "PENDING"  # saved, not yet sent to Redis
    QUEUED = "QUEUED"  # sent, waiting for a worker
    PROCESSING = "PROCESSING"  # leased by exactly one worker run
    RETRYING = "RETRYING"  # waiting until next_retry_at
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"  # permanent error: retrying cannot help
    CANCELLED = "CANCELLED"  # by the user, a deletion or a newer version
    DEAD_LETTERED = "DEAD_LETTERED"  # out of attempts or time


class Stage(enum.StrEnum):
    DOWNLOADING = "DOWNLOADING"
    PARSING = "PARSING"
    DESCRIBING = "DESCRIBING"  # a vision model reads the charts and images
    CHUNKING = "CHUNKING"
    EMBEDDING = "EMBEDDING"
    INDEXING = "INDEXING"
    FINALIZING = "FINALIZING"


class Phase(enum.StrEnum):
    """Which queue runs the next part of a job."""

    PREPARE = "prepare"  # CPU: text pages, then ruled tables, published in batches
    VISION = "vision"  # a vision model describes the charts and images
    OCR = "ocr"  # Docling: pages without a text layer, and hard tables
    PUBLISH = "publish"  # check that everything is stored, finalize


class SourceType(enum.StrEnum):
    UPLOAD = "upload"
    URL = "url"
    ARXIV = "arxiv"


class OutboxKind(enum.StrEnum):
    INGEST = "ingest"  # run the job's current phase
    CLEAN_VERSION = "clean_version"  # erase one version's vectors and artifacts
    ERASE_DOCUMENT = "erase_document"


# PostgreSQL enforces the same table with a trigger (see the migration), so no
# writer can skip it. tests/test_jobs_store.py checks that both agree.
TRANSITIONS: dict[Status, set[Status]] = {
    Status.PENDING: {Status.QUEUED, Status.CANCELLED},
    Status.QUEUED: {Status.PROCESSING, Status.CANCELLED, Status.DEAD_LETTERED},
    Status.PROCESSING: {
        Status.QUEUED,
        Status.RETRYING,
        Status.COMPLETED,
        Status.FAILED,
        Status.CANCELLED,
        Status.DEAD_LETTERED,
    },
    Status.RETRYING: {Status.QUEUED, Status.CANCELLED, Status.DEAD_LETTERED},
    Status.COMPLETED: set(),
    Status.FAILED: {Status.PENDING, Status.CANCELLED},
    Status.CANCELLED: {Status.PENDING},
    Status.DEAD_LETTERED: {Status.PENDING, Status.CANCELLED},
}
ACTIVE = (Status.PENDING, Status.QUEUED, Status.PROCESSING, Status.RETRYING)
RETRYABLE = (Status.FAILED, Status.CANCELLED, Status.DEAD_LETTERED)


def _one_of(column: str, values: type[enum.StrEnum]) -> str:
    return f"{column} IN ({', '.join(repr(str(value)) for value in values)})"


def index_id(document_id: uuid.UUID, version: int) -> str:
    """Qdrant document_id: each version is a separate set of points."""
    return f"{document_id}:{version}"


class Base(DeclarativeBase):
    type_annotation_map: ClassVar = {datetime: DateTime(timezone=True)}


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(_one_of("source_type", SourceType), name="ck_documents_source_type"),
        CheckConstraint(
            "latest_version >= 1 AND (active_version IS NULL OR active_version <= latest_version)",
            name="ck_documents_versions",
        ),
        # The same file, URL or paper exists once per user. A deleted document
        # does not count, so it can be added again straight away.
        Index(
            "uq_documents_user_fingerprint",
            "user_id",
            "fingerprint",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
        Index("ix_documents_user_created", "user_id", "created_at"),
        # Target of the composite key that ties a job to its document's owner.
        UniqueConstraint("id", "user_id", name="uq_documents_id_user"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID]  # the tenant: a Supabase user, in another database
    title: Mapped[str] = mapped_column(String(500))
    source_type: Mapped[str] = mapped_column(String(16))
    fingerprint: Mapped[str] = mapped_column(String(64))  # of the latest version
    latest_version: Mapped[int] = mapped_column(default=1)
    # The only version questions may search. A first version becomes active
    # when its first page batch is stored, before its job has finished.
    active_version: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    deleted_at: Mapped[datetime | None]


class Job(Base):
    """One ingestion of one document version."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        # Also makes it impossible for a job to belong to someone else's document.
        ForeignKeyConstraint(
            ["document_id", "user_id"],
            ["documents.id", "documents.user_id"],
            name="fk_jobs_document_owner",
            ondelete="CASCADE",
        ),
        UniqueConstraint("document_id", "document_version", name="uq_jobs_document_version"),
        CheckConstraint(_one_of("status", Status), name="ck_jobs_status"),
        CheckConstraint(_one_of("stage", Stage), name="ck_jobs_stage"),
        CheckConstraint(_one_of("phase", Phase), name="ck_jobs_phase"),
        CheckConstraint(
            "(status = 'PROCESSING') = (lease_token IS NOT NULL) "
            "AND (lease_token IS NULL) = (lease_expires_at IS NULL)",
            name="ck_jobs_lease",
        ),
        CheckConstraint(
            "(status = 'RETRYING') = (next_retry_at IS NOT NULL)", name="ck_jobs_next_retry"
        ),
        Index("ix_jobs_user_status", "user_id", "status"),
        Index("ix_jobs_status_lease", "status", "lease_expires_at"),
        Index("ix_jobs_completed", "completed_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID]
    user_id: Mapped[uuid.UUID]
    document_version: Mapped[int]
    # What to process
    source_ref: Mapped[str] = mapped_column(Text)  # file name, URL or ArXiv query
    fingerprint: Mapped[str] = mapped_column(String(64))
    file_key: Mapped[str | None] = mapped_column(Text)  # uploads only
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    # Where it is
    status: Mapped[str] = mapped_column(String(16), default=Status.PENDING)
    phase: Mapped[str] = mapped_column(String(16), default=Phase.PREPARE)
    stage: Mapped[str | None] = mapped_column(String(16))
    progress_done: Mapped[int | None]
    progress_total: Mapped[int | None]
    # What is ready and what each page still waits for (pipeline.status()).
    parts: Mapped[dict | None] = mapped_column(JSONB)
    # Attempts: of the job, and of the stage it is in
    attempt_count: Mapped[int] = mapped_column(default=0)
    max_attempts: Mapped[int]
    failed_stage: Mapped[str | None] = mapped_column(String(16))
    stage_attempts: Mapped[int] = mapped_column(default=0)  # failures in failed_stage
    manual_retries: Mapped[int] = mapped_column(default=0)
    # Who is running it
    worker_id: Mapped[str | None] = mapped_column(String(200))
    lease_token: Mapped[uuid.UUID | None]
    lease_expires_at: Mapped[datetime | None]
    heartbeat_at: Mapped[datetime | None]
    # How it ended
    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)  # safe to show
    warnings: Mapped[list[str]] = mapped_column(JSONB, default=list)
    chunk_count: Mapped[int | None]
    correlation_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    queued_at: Mapped[datetime | None]
    started_at: Mapped[datetime | None]
    deadline_at: Mapped[datetime | None]
    next_retry_at: Mapped[datetime | None]
    completed_at: Mapped[datetime | None]
    cleaned_at: Mapped[datetime | None]  # leftovers of this version were erased


class Outbox(Base):
    """Messages to send, written in the same transaction as what they announce."""

    __tablename__ = "outbox"
    __table_args__ = (
        CheckConstraint(_one_of("kind", OutboxKind), name="ck_outbox_kind"),
        Index(
            "ix_outbox_unpublished",
            "available_at",
            postgresql_where=text("published_at IS NULL"),
        ),
        # A job has at most one unsent "run me" message.
        Index(
            "uq_outbox_pending_ingest",
            "job_id",
            unique=True,
            postgresql_where=text("published_at IS NULL AND kind = 'ingest'"),
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    # No foreign keys: an erase message outlives what it erases.
    document_id: Mapped[uuid.UUID]
    job_id: Mapped[uuid.UUID | None]
    phase: Mapped[str | None] = mapped_column(String(16))
    correlation_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    available_at: Mapped[datetime] = mapped_column(server_default=func.now())
    published_at: Mapped[datetime | None]
    attempts: Mapped[int] = mapped_column(default=0)


class StoredFile(Base):
    """Recorded before a file is stored, so a crash cannot leave an unknown one."""

    __tablename__ = "stored_files"
    __table_args__ = (
        Index("ix_stored_files_orphans", "created_at", postgresql_where=text("job_id IS NULL")),
    )

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    user_id: Mapped[uuid.UUID]
    job_id: Mapped[uuid.UUID | None]  # None until the document is committed
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class UploadRequest(Base):
    """What an Idempotency-Key was used for."""

    __tablename__ = "upload_requests"
    __table_args__ = (Index("ix_upload_requests_created", "created_at"),)

    user_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    request_hash: Mapped[str] = mapped_column(String(64))
    job_id: Mapped[uuid.UUID]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class JobEvent(Base):
    """Job history: state changes, stage timings and manual actions."""

    __tablename__ = "job_events"
    __table_args__ = (
        Index("ix_job_events_job", "job_id", "id"),
        Index("ix_job_events_created", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    job_id: Mapped[uuid.UUID]  # no foreign key: the audit trail outlives the job
    user_id: Mapped[uuid.UUID]
    actor: Mapped[str] = mapped_column(String(200))  # user:<id>, admin:<id>, worker or system
    action: Mapped[str] = mapped_column(String(32))
    stage: Mapped[str | None] = mapped_column(String(16))
    attempt: Mapped[int | None]
    duration_ms: Mapped[int | None] = mapped_column(BigInteger)
    error_code: Mapped[str | None] = mapped_column(String(64))
    detail: Mapped[dict] = mapped_column(JSONB, default=dict)  # never document text
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


CHECK_IDLE_SECONDS = 30  # shorter than any idle time after which Neon hangs up


def make_engine(database_url: str) -> Engine:
    engine = create_engine(
        database_url,
        pool_size=5,
        max_overflow=5,
        pool_timeout=10,
        pool_recycle=300,
        connect_args={
            "connect_timeout": 15,  # a suspended Neon database needs a moment
            # Neon's pooled (-pooler) URLs share server connections, so
            # client-side prepared statements must stay off.
            "prepare_threshold": None,
            "application_name": "papeer",
            # Notice a dead network path instead of waiting for it forever.
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 3,
        },
    )
    _check_idle_connections(engine)
    return engine


def _check_idle_connections(engine: Engine) -> None:
    """Neon suspends when idle and drops connections, so test one that has not
    been used for a while. Not before every use, as pool_pre_ping does: that is
    one more round trip each time, and the database may be a continent away."""

    @event.listens_for(engine, "checkin")
    def _note(_connection, record) -> None:
        record.info["used"] = time.monotonic()

    @event.listens_for(engine, "checkout")
    def _check(connection, record, _proxy) -> None:
        used = record.info.get("used")
        if used is None or time.monotonic() - used < CHECK_IDLE_SECONDS:
            return
        try:
            engine.dialect.do_ping(connection)
        except engine.dialect.loaded_dbapi.Error as exc:
            # The pool replaces it, and every other connection of its age.
            raise InvalidatePoolError from exc


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    engine = make_engine(load_server_settings().database_url)
    return sessionmaker(engine, expire_on_commit=False)
