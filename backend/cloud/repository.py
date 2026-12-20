"""Every database read and state transition of the platform.

Each public method is one transaction. Transitions re-check the current state
under a row lock, so they stay correct with duplicate messages and concurrent
workers. Time comparisons use PostgreSQL's clock, never a container's.

Lock order is always document, then ingestion.
"""

from __future__ import annotations

import enum
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import ColumnElement, Select, exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from backend.cloud.errors import ConflictError, NotFoundError, QuotaExceededError
from backend.cloud.models import (
    Document,
    Ingestion,
    SourceType,
    Status,
    index_id_for,
    ingestion_id_for,
)

UNFINISHED = (Status.PENDING_UPLOAD, Status.QUEUED, Status.PROCESSING)
ATTEMPTS_EXHAUSTED = "attempts_exhausted"


@dataclass(frozen=True)
class NewSource:
    """What a caller wants ingested."""

    source_type: SourceType
    fingerprint: str
    source_ref: str
    title: str
    size_bytes: int | None = None

    @property
    def initial_status(self) -> Status:
        is_upload = self.source_type is SourceType.UPLOAD
        return Status.PENDING_UPLOAD if is_upload else Status.QUEUED


@dataclass(frozen=True)
class DocumentView:
    document: Document
    ingestion: Ingestion  # of the latest version


class ClaimKind(enum.Enum):
    CLAIMED = "claimed"
    BUSY = "busy"  # another worker holds a live lease
    DONE = "done"  # already indexed
    OBSOLETE = "obsolete"  # deleted, superseded or waiting for a new upload
    FAILED = "failed"  # terminal failure


@dataclass(frozen=True)
class Claim:
    kind: ClaimKind
    ingestion: Ingestion | None = None
    source_type: SourceType | None = None
    retry_after: int = 0


def _ago(seconds: float) -> ColumnElement:
    return func.now() - timedelta(seconds=seconds)


def s3_key_for(user_id: str, document_id: uuid.UUID, version: int) -> str:
    return f"documents/{user_id}/{document_id}/v{version}"


class Repository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory

    def ping(self) -> None:
        with self._sessions() as session:
            session.execute(select(1))

    # ── API ───────────────────────────────────────────────────────────────────

    def create_document(
        self,
        user_id: str,
        source: NewSource,
        max_documents: int,
        max_active: int,
        correlation_id: str | None = None,
    ) -> tuple[DocumentView, bool]:
        """Register a source, or return the user's existing copy of it."""
        with self._sessions.begin() as session:
            self._lock_user(session, user_id)
            document = session.scalar(
                select(Document)
                .where(
                    Document.user_id == user_id,
                    Document.source_fingerprint == source.fingerprint,
                    Document.deleted_at.is_(None),
                )
                .with_for_update()
            )
            if document is not None:
                ingestion = self._latest(session, document)
                self._revive(session, ingestion, source, max_active, correlation_id)
                return self._view(session, document, ingestion), False

            total = session.scalar(
                select(func.count()).where(
                    Document.user_id == user_id, Document.deleted_at.is_(None)
                )
            )
            if total >= max_documents:
                raise QuotaExceededError(f"You can keep at most {max_documents} documents.")
            self._check_active_quota(session, user_id, max_active)
            document = Document(
                id=uuid.uuid4(),
                user_id=user_id,
                title=source.title[:500],
                source_type=source.source_type,
                source_fingerprint=source.fingerprint,
                latest_version=1,
            )
            session.add(document)
            session.flush()
            ingestion = self._add_ingestion(session, document, source, correlation_id)
            return self._view(session, document, ingestion), True

    def create_version(
        self,
        user_id: str,
        document_id: uuid.UUID,
        source: NewSource,
        max_active: int,
        correlation_id: str | None = None,
    ) -> tuple[DocumentView, bool]:
        """Start the next version. The previous one answers questions until it is ready."""
        try:
            with self._sessions.begin() as session:
                self._lock_user(session, user_id)
                document = self._owned(session, user_id, document_id)
                if document.source_type != SourceType.UPLOAD:
                    raise ConflictError("Only uploaded documents can have new versions.")
                latest = self._latest(session, document)
                if document.source_fingerprint == source.fingerprint:
                    self._revive(session, latest, source, max_active, correlation_id)
                    return self._view(session, document, latest), False
                if latest.status in UNFINISHED:
                    self._set_final(latest, Status.CANCELLED)
                    session.flush()
                self._check_active_quota(session, user_id, max_active)
                document.latest_version += 1
                document.source_fingerprint = source.fingerprint
                ingestion = self._add_ingestion(session, document, source, correlation_id)
                return self._view(session, document, ingestion), True
        except IntegrityError as exc:
            raise ConflictError("You already have another document with this content.") from exc

    def mark_uploaded(
        self, user_id: str, document_id: uuid.UUID, version: int
    ) -> DocumentView:
        """PENDING_UPLOAD → QUEUED. Repeating the call changes nothing."""
        with self._sessions.begin() as session:
            document = self._owned(session, user_id, document_id)
            ingestion = self._latest(session, document)
            if ingestion.version != version:
                raise ConflictError("A newer version of this document exists.")
            if ingestion.status == Status.PENDING_UPLOAD:
                ingestion.status = Status.QUEUED
                ingestion.published_at = None
            return self._view(session, document, ingestion)

    def retry(self, user_id: str, document_id: uuid.UUID, max_active: int) -> DocumentView:
        with self._sessions.begin() as session:
            self._lock_user(session, user_id)
            document = self._owned(session, user_id, document_id)
            ingestion = self._latest(session, document)
            if ingestion.status == Status.FAILED:
                self._check_active_quota(session, user_id, max_active)
                self._reset(ingestion, Status.QUEUED)
            elif ingestion.status != Status.QUEUED:
                raise ConflictError("Only failed documents can be retried.")
            return self._view(session, document, ingestion)

    def requeue_failed(self, error_code: str, limit: int = 1000) -> list[Ingestion]:
        """Operator recovery after an outage: retry jobs that failed this way."""
        with self._sessions.begin() as session:
            rows = session.scalars(
                select(Ingestion)
                .join(Document, Document.id == Ingestion.document_id)
                .where(
                    Ingestion.status == Status.FAILED,
                    Ingestion.error_code == error_code,
                    Ingestion.version == Document.latest_version,
                    Document.deleted_at.is_(None),
                )
                .limit(limit)
                .with_for_update(of=Ingestion, skip_locked=True)
            ).all()
            for row in rows:
                self._reset(row, Status.QUEUED)
            session.flush()
            for row in rows:
                session.refresh(row)
            return list(rows)

    def list_documents(self, user_id: str) -> list[DocumentView]:
        with self._sessions() as session:
            rows = session.execute(
                self._views(user_id).order_by(Document.created_at.desc(), Document.id)
            )
            return [DocumentView(document, ingestion) for document, ingestion in rows]

    def get_document(self, user_id: str, document_id: uuid.UUID) -> DocumentView:
        with self._sessions() as session:
            row = session.execute(self._views(user_id).where(Document.id == document_id)).first()
        if row is None:
            raise NotFoundError("Document not found.")
        return DocumentView(row[0], row[1])

    def searchable_documents(self, user_id: str) -> dict[str, str]:
        """Index id → title of exactly what this user may search right now."""
        with self._sessions() as session:
            rows = session.execute(
                select(Document.id, Document.active_version, Document.title)
                .where(
                    Document.user_id == user_id,
                    Document.deleted_at.is_(None),
                    Document.active_version.is_not(None),
                )
                .order_by(Document.created_at)
            )
            return {index_id_for(row.id, row.active_version): row.title for row in rows}

    def delete_documents(self, user_id: str, document_id: uuid.UUID | None = None) -> int:
        """Hide one or all documents at once; maintenance erases the data."""
        with self._sessions.begin() as session:
            condition = [Document.user_id == user_id, Document.deleted_at.is_(None)]
            if document_id is not None:
                condition.append(Document.id == document_id)
            documents = session.scalars(
                select(Document).where(*condition).order_by(Document.id).with_for_update()
            ).all()
            if document_id is not None and not documents:
                raise NotFoundError("Document not found.")
            for document in documents:
                self._soft_delete(session, document)
            return len(documents)

    # ── Publishing ────────────────────────────────────────────────────────────

    def mark_published(self, ingestion_id: uuid.UUID) -> None:
        with self._sessions.begin() as session:
            session.execute(
                update(Ingestion)
                .where(Ingestion.id == ingestion_id, Ingestion.status == Status.QUEUED)
                .values(published_at=func.now())
            )

    def publish_pending(
        self, grace_seconds: int, lost_after_seconds: int, publish: Callable[[Ingestion], None]
    ) -> int:
        """Publish QUEUED jobs whose message was never sent, or seems lost."""
        with self._sessions.begin() as session:
            never_sent = Ingestion.published_at.is_(None) & (
                Ingestion.updated_at < _ago(grace_seconds)
            )
            rows = session.scalars(
                select(Ingestion)
                .where(
                    Ingestion.status == Status.QUEUED,
                    never_sent | (Ingestion.published_at < _ago(lost_after_seconds)),
                )
                .order_by(Ingestion.updated_at)
                .limit(50)
                .with_for_update(skip_locked=True)
            ).all()
            for row in rows:
                publish(row)
                row.published_at = func.now()
            return len(rows)

    # ── Worker ────────────────────────────────────────────────────────────────

    def claim(self, ingestion_id: uuid.UUID, lease_seconds: int, max_attempts: int) -> Claim:
        """Give one worker the job, or say why it must not run."""
        with self._sessions.begin() as session:
            document = session.scalar(
                select(Document)
                .where(
                    Document.id
                    == select(Ingestion.document_id)
                    .where(Ingestion.id == ingestion_id)
                    .scalar_subquery()
                )
                .with_for_update()
            )
            if document is None:
                return Claim(ClaimKind.OBSOLETE)
            ingestion = session.get_one(Ingestion, ingestion_id, with_for_update=True)
            status = Status(ingestion.status)
            if document.deleted_at is not None or status in (
                Status.CANCELLED,
                Status.PENDING_UPLOAD,
            ):
                return Claim(ClaimKind.OBSOLETE, ingestion)
            if status is Status.READY:
                return Claim(ClaimKind.DONE, ingestion)
            if status is Status.FAILED:
                return Claim(ClaimKind.FAILED, ingestion)
            if status is Status.PROCESSING:
                remaining = session.scalar(
                    select(
                        func.extract("epoch", Ingestion.lease_expires_at - func.now())
                    ).where(Ingestion.id == ingestion_id)
                )
                if remaining > 0:
                    return Claim(ClaimKind.BUSY, ingestion, retry_after=int(remaining) + 1)
            if ingestion.attempts >= max_attempts:
                self._exhaust(ingestion)
                return Claim(ClaimKind.FAILED, ingestion)
            ingestion.status = Status.PROCESSING
            ingestion.attempts += 1
            ingestion.lease_token = uuid.uuid4()
            ingestion.lease_expires_at = func.now() + timedelta(seconds=lease_seconds)
            session.flush()
            session.refresh(ingestion)
            return Claim(ClaimKind.CLAIMED, ingestion, SourceType(document.source_type))

    def extend_lease(self, claimed: Ingestion, lease_seconds: int) -> bool:
        with self._sessions.begin() as session:
            result = session.execute(
                update(Ingestion)
                .where(*self._held(claimed), Ingestion.lease_expires_at > func.now())
                .values(lease_expires_at=func.now() + timedelta(seconds=lease_seconds))
            )
            return result.rowcount == 1

    def complete(
        self, claimed: Ingestion, chunk_count: int, warnings: list[str], title: str | None = None
    ) -> bool:
        """PROCESSING → READY and switch questions to this version, atomically."""
        with self._sessions.begin() as session:
            document = session.get(Document, claimed.document_id, with_for_update=True)
            ingestion = self._lock_held(session, claimed)
            if document is None or ingestion is None:
                return False
            self._set_final(ingestion, Status.READY)
            ingestion.chunk_count, ingestion.warnings = chunk_count, warnings
            ingestion.error_code = ingestion.error_message = None
            document.active_version = max(document.active_version or 0, ingestion.version)
            if title:
                document.title = title[:500]
            return True

    def fail(self, claimed: Ingestion, code: str, message: str) -> bool:
        with self._sessions.begin() as session:
            ingestion = self._lock_held(session, claimed)
            if ingestion is None:
                return False
            self._set_final(ingestion, Status.FAILED)
            ingestion.error_code, ingestion.error_message = code, message
            return True

    def release(self, claimed: Ingestion, code: str, *, count_attempt: bool = True) -> bool:
        """PROCESSING → QUEUED. The job's SQS message is still in the queue."""
        with self._sessions.begin() as session:
            ingestion = self._lock_held(session, claimed)
            if ingestion is None:
                return False
            ingestion.status = Status.QUEUED
            ingestion.lease_token = ingestion.lease_expires_at = None
            ingestion.error_code = code
            ingestion.published_at = func.now()
            if not count_attempt:
                ingestion.attempts = max(ingestion.attempts - 1, 0)
            return True

    # ── Maintenance ───────────────────────────────────────────────────────────

    def recover_stale(self, stale_seconds: int, max_attempts: int) -> int:
        """Requeue or fail jobs whose worker died and whose message is gone.

        SQS normally redelivers first; this covers a message already in the DLQ.
        """
        with self._sessions.begin() as session:
            rows = session.scalars(
                select(Ingestion)
                .where(
                    Ingestion.status == Status.PROCESSING,
                    Ingestion.lease_expires_at < _ago(stale_seconds),
                )
                .limit(50)
                .with_for_update(skip_locked=True)
            ).all()
            for row in rows:
                if row.attempts >= max_attempts:
                    self._exhaust(row)
                else:
                    row.status = Status.QUEUED
                    row.lease_token = row.lease_expires_at = row.published_at = None
            return len(rows)

    def expire_uploads(self, max_age_seconds: int) -> int:
        """Drop documents and versions whose file never arrived."""
        with self._sessions.begin() as session:
            rows = session.execute(
                select(Document, Ingestion)
                .join(Ingestion, Ingestion.document_id == Document.id)
                .where(
                    Ingestion.status == Status.PENDING_UPLOAD,
                    Ingestion.updated_at < _ago(max_age_seconds),
                )
                .limit(50)
                .with_for_update(skip_locked=True)
            ).all()
            for document, ingestion in rows:
                if document.active_version is None:
                    self._soft_delete(session, document)
                else:
                    self._set_final(ingestion, Status.CANCELLED)
            return len(rows)

    def purge(
        self, quiet_seconds: int, upload_ttl_seconds: int, erase: Callable[[Ingestion], None]
    ) -> int:
        """Erase data of deleted documents and unused versions.

        Waits until no worker can still be writing (quiet_seconds) and no upload
        URL is still valid. ``erase`` must be idempotent; it runs under the row
        lock, so a concurrent re-upload of the same version waits for it.
        """
        erased = 0
        for _ in range(50):
            with self._sessions.begin() as session:
                superseded = (Ingestion.status == Status.READY) & (
                    Ingestion.version < Document.active_version
                )
                ingestion = session.scalar(
                    select(Ingestion)
                    .join(Document, Document.id == Ingestion.document_id)
                    .where(
                        Ingestion.purged_at.is_(None),
                        Document.deleted_at.is_not(None)
                        | (Ingestion.status == Status.CANCELLED)
                        | superseded,
                        Ingestion.status != Status.PROCESSING,
                        func.coalesce(Document.deleted_at, Ingestion.updated_at)
                        < _ago(quiet_seconds),
                        Ingestion.updated_at < _ago(quiet_seconds),
                        Ingestion.created_at < _ago(upload_ttl_seconds),
                    )
                    .limit(1)
                    .with_for_update(of=Ingestion, skip_locked=True)
                )
                if ingestion is None:
                    break
                erase(ingestion)
                ingestion.purged_at = func.now()
                erased += 1
        with self._sessions.begin() as session:
            pending = exists().where(
                Ingestion.document_id == Document.id, Ingestion.purged_at.is_(None)
            )
            finished = session.scalars(
                select(Document)
                .where(Document.deleted_at.is_not(None), ~pending)
                .limit(100)
                .with_for_update(skip_locked=True)
            ).all()
            for document in finished:
                session.delete(document)  # ingestions follow by ON DELETE CASCADE
        return erased

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _lock_user(session: Session, user_id: str) -> None:
        """Serialize one user's creations, so quotas and duplicates cannot race."""
        session.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(user_id, 0))))

    @staticmethod
    def _view(session: Session, document: Document, ingestion: Ingestion) -> DocumentView:
        """Load server-generated columns, so the result is usable after commit."""
        session.flush()
        session.refresh(document)
        session.refresh(ingestion)
        return DocumentView(document, ingestion)

    @staticmethod
    def _views(user_id: str) -> Select:
        return (
            select(Document, Ingestion)
            .join(
                Ingestion,
                (Ingestion.document_id == Document.id)
                & (Ingestion.version == Document.latest_version),
            )
            .where(Document.user_id == user_id, Document.deleted_at.is_(None))
        )

    @staticmethod
    def _owned(session: Session, user_id: str, document_id: uuid.UUID) -> Document:
        document = session.scalar(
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
    def _latest(session: Session, document: Document) -> Ingestion:
        return session.scalars(
            select(Ingestion)
            .where(
                Ingestion.document_id == document.id,
                Ingestion.version == document.latest_version,
            )
            .with_for_update()
        ).one()

    @staticmethod
    def _check_active_quota(session: Session, user_id: str, max_active: int) -> None:
        active = session.scalar(
            select(func.count()).where(
                Ingestion.user_id == user_id, Ingestion.status.in_(UNFINISHED)
            )
        )
        if active >= max_active:
            raise QuotaExceededError("Please wait for your current documents to finish processing.")

    @staticmethod
    def _add_ingestion(
        session: Session, document: Document, source: NewSource, correlation_id: str | None
    ) -> Ingestion:
        version = document.latest_version
        is_upload = source.source_type is SourceType.UPLOAD
        ingestion = Ingestion(
            id=ingestion_id_for(document.user_id, document.id, version),
            document_id=document.id,
            user_id=document.user_id,
            version=version,
            status=source.initial_status,
            source_ref=source.source_ref,
            s3_key=s3_key_for(document.user_id, document.id, version) if is_upload else None,
            content_sha256=source.fingerprint if is_upload else None,
            size_bytes=source.size_bytes,
            correlation_id=correlation_id,
        )
        session.add(ingestion)
        return ingestion

    def _revive(
        self,
        session: Session,
        ingestion: Ingestion,
        source: NewSource,
        max_active: int,
        correlation_id: str | None,
    ) -> None:
        """Submitting the same content again restarts a failed or cancelled job."""
        if ingestion.status in (Status.FAILED, Status.CANCELLED):
            self._check_active_quota(session, ingestion.user_id, max_active)
            self._reset(ingestion, source.initial_status)
            ingestion.source_ref, ingestion.correlation_id = source.source_ref, correlation_id

    @staticmethod
    def _reset(ingestion: Ingestion, status: Status) -> None:
        ingestion.status, ingestion.attempts = status, 0
        ingestion.error_code = ingestion.error_message = None
        ingestion.published_at = ingestion.completed_at = ingestion.purged_at = None

    @staticmethod
    def _set_final(ingestion: Ingestion, status: Status) -> None:
        ingestion.status = status
        ingestion.lease_token = ingestion.lease_expires_at = None
        ingestion.completed_at = func.now()

    def _exhaust(self, ingestion: Ingestion) -> None:
        self._set_final(ingestion, Status.FAILED)
        ingestion.error_code = ATTEMPTS_EXHAUSTED
        ingestion.error_message = "Processing kept failing. Please try again later."

    def _soft_delete(self, session: Session, document: Document) -> None:
        document.deleted_at = func.now()
        for ingestion in session.scalars(
            select(Ingestion).where(Ingestion.document_id == document.id).with_for_update()
        ):
            if ingestion.status in UNFINISHED:
                self._set_final(ingestion, Status.CANCELLED)

    @staticmethod
    def _held(claimed: Ingestion) -> tuple[ColumnElement[bool], ...]:
        return (
            Ingestion.id == claimed.id,
            Ingestion.status == Status.PROCESSING,
            Ingestion.lease_token == claimed.lease_token,
        )

    def _lock_held(self, session: Session, claimed: Ingestion) -> Ingestion | None:
        return session.scalar(select(Ingestion).where(*self._held(claimed)).with_for_update())
