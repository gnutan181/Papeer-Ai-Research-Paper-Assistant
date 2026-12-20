"""Tables: a document, and one ingestion per document version."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import ClassVar

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

INGESTION_NAMESPACE = uuid.UUID("5b0f0c53-5a57-4c0a-9a53-0c0f5f2a7d11")


class Status(enum.StrEnum):
    PENDING_UPLOAD = "PENDING_UPLOAD"  # waiting for the browser's PUT to S3
    QUEUED = "QUEUED"  # ready for a worker
    PROCESSING = "PROCESSING"  # leased by exactly one worker
    READY = "READY"  # indexed
    FAILED = "FAILED"  # rejected, or out of attempts
    CANCELLED = "CANCELLED"  # document deleted or version superseded


class SourceType(enum.StrEnum):
    UPLOAD = "upload"
    URL = "url"
    ARXIV = "arxiv"


def ingestion_id_for(user_id: str, document_id: uuid.UUID, version: int) -> uuid.UUID:
    """The same user, document and version always give the same ingestion id."""
    return uuid.uuid5(INGESTION_NAMESPACE, f"{user_id}:{document_id}:{version}")


def index_id_for(document_id: uuid.UUID, version: int) -> str:
    """Qdrant document_id: each version is a separate set of points."""
    return f"{document_id}:{version}"


def _in(column: str, values: type[enum.StrEnum]) -> str:
    return f"{column} IN ({', '.join(repr(str(value)) for value in values)})"


class Base(DeclarativeBase):
    type_annotation_map: ClassVar = {datetime: DateTime(timezone=True), str: Text}


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(_in("source_type", SourceType), name="ck_documents_source_type"),
        CheckConstraint("latest_version >= 1", name="ck_documents_latest_version"),
        CheckConstraint(
            "active_version IS NULL OR active_version <= latest_version",
            name="ck_documents_active_version",
        ),
        # One live document per user and content, even for concurrent requests.
        Index(
            "uq_documents_user_fingerprint",
            "user_id",
            "source_fingerprint",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
        Index("ix_documents_user_created", "user_id", "created_at"),
        Index(
            "ix_documents_deleted", "deleted_at", postgresql_where=text("deleted_at IS NOT NULL")
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(128))
    title: Mapped[str] = mapped_column(String(500))
    source_type: Mapped[str] = mapped_column(String(16))
    # SHA-256 of the latest file, or of the normalized URL / arXiv query.
    source_fingerprint: Mapped[str] = mapped_column(String(64))
    latest_version: Mapped[int] = mapped_column(Integer, default=1)
    # The version questions are answered from; NULL until one is READY.
    active_version: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    deleted_at: Mapped[datetime | None]


class Ingestion(Base):
    __tablename__ = "ingestions"
    __table_args__ = (
        UniqueConstraint("document_id", "version", name="uq_ingestions_document_version"),
        CheckConstraint(_in("status", Status), name="ck_ingestions_status"),
        CheckConstraint("version >= 1", name="ck_ingestions_version"),
        CheckConstraint("attempts >= 0", name="ck_ingestions_attempts"),
        # PROCESSING always has an owner and an expiry; no other state does.
        CheckConstraint(
            "(status = 'PROCESSING') = (lease_token IS NOT NULL) "
            "AND (lease_token IS NULL) = (lease_expires_at IS NULL)",
            name="ck_ingestions_lease",
        ),
        Index("ix_ingestions_status_updated", "status", "updated_at"),
        Index("ix_ingestions_user_status", "user_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    user_id: Mapped[str] = mapped_column(String(128))
    version: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))

    # Upload: file name, S3 key, SHA-256 and size. URL / arXiv: source_ref only.
    source_ref: Mapped[str]
    s3_key: Mapped[str | None]
    content_sha256: Mapped[str | None] = mapped_column(String(64))
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)

    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # Changes on every claim, so a worker that lost its lease cannot finish.
    lease_token: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    lease_expires_at: Mapped[datetime | None]
    # NULL while QUEUED means the SQS publish is still owed.
    published_at: Mapped[datetime | None]
    correlation_id: Mapped[str | None] = mapped_column(String(64))

    error_code: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None]
    warnings: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default="[]")
    chunk_count: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())
    completed_at: Mapped[datetime | None]
    # Set once vectors and the S3 object of an unused version are erased.
    purged_at: Mapped[datetime | None]

    @property
    def index_id(self) -> str:
        return index_id_for(self.document_id, self.version)
