"""Neon PostgreSQL: the documents table and the connection pool."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from functools import lru_cache

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Engine,
    Index,
    String,
    Text,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from backend.config import load_server_settings


class Status(enum.StrEnum):
    QUEUED = "QUEUED"  # waiting for a worker
    PROCESSING = "PROCESSING"  # owned by the worker run named in run_id
    READY = "READY"  # searchable
    FAILED = "FAILED"  # rejected, or out of attempts; the user can retry
    DELETING = "DELETING"  # hidden from the user until a worker has erased it


class SourceType(enum.StrEnum):
    UPLOAD = "upload"
    URL = "url"
    ARXIV = "arxiv"


def _one_of(column: str, values: type[enum.StrEnum]) -> str:
    return f"{column} IN ({', '.join(repr(str(value)) for value in values)})"


class Base(DeclarativeBase):
    pass


class Document(Base):
    """One document of one user, and the state of its background job."""

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(_one_of("status", Status), name="ck_documents_status"),
        CheckConstraint(_one_of("source_type", SourceType), name="ck_documents_source_type"),
        # The same file, URL or paper is added once. A document being deleted
        # does not count, so it can be added again straight away.
        Index(
            "uq_documents_user_fingerprint",
            "user_id",
            "fingerprint",
            unique=True,
            postgresql_where=text("status <> 'DELETING'"),
        ),
        Index("ix_documents_user_created", "user_id", "created_at"),
        Index("ix_documents_status_updated", "status", "updated_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID]  # the Supabase user; Supabase is a separate database
    title: Mapped[str] = mapped_column(String(500))
    source_type: Mapped[str] = mapped_column(String(16))
    source_ref: Mapped[str] = mapped_column(Text)  # file name, URL or ArXiv query
    fingerprint: Mapped[str] = mapped_column(String(64))  # SHA-256 of the source
    file_key: Mapped[str | None] = mapped_column(Text)  # uploads only
    status: Mapped[str] = mapped_column(String(16), default=Status.QUEUED)
    attempts: Mapped[int] = mapped_column(default=0, server_default="0")
    run_id: Mapped[uuid.UUID | None]
    chunk_count: Mapped[int | None]
    error_message: Mapped[str | None] = mapped_column(Text)
    warnings: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default="[]")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # Also the worker's heartbeat while PROCESSING.
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


def make_engine(database_url: str) -> Engine:
    return create_engine(
        database_url,
        pool_size=5,
        max_overflow=5,
        pool_timeout=10,
        # Neon suspends when idle and drops connections: check before each use.
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args={
            "connect_timeout": 15,  # a suspended Neon database needs a moment
            # Neon's pooled (-pooler) URLs share server connections, so
            # client-side prepared statements must stay off.
            "prepare_threshold": None,
            "application_name": "papeer",
        },
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    engine = make_engine(load_server_settings().database_url)
    return sessionmaker(engine, expire_on_commit=False)
