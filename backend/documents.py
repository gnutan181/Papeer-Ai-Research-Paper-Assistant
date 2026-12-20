"""The document state machine. Every status change happens in this file.

    QUEUED -> PROCESSING -> READY
      ^          |
      |          +-> FAILED      (retry by the user goes back to QUEUED)
      +----------+               (a failed attempt, or a crashed worker)
    any status -> DELETING -> row removed

PostgreSQL decides who may work on a document. A Celery message only says
"look at this document", so lost and duplicate messages are both harmless.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from backend.db import Document, SourceType, Status

MAX_ATTEMPTS = 4
HEARTBEAT_SECONDS = 30
# A worker that has been silent for this long has crashed.
STALE_SECONDS = 180
# Longer than the longest retry delay, so waiting jobs are not sent twice.
LOST_MESSAGE_SECONDS = 600
GAVE_UP = "Processing kept failing. Please try again later."


class DocumentNotFoundError(Exception):
    """Unknown id, or someone else's: callers must not be able to tell."""


class LimitReachedError(Exception):
    """The message is shown to the user."""


@dataclass(frozen=True)
class NewDocument:
    source_type: SourceType
    source_ref: str
    fingerprint: str
    title: str
    file_key: str | None = None
    id: uuid.UUID | None = None


class Documents:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    # ── For the API ───────────────────────────────────────────────────────────

    def list(self, user_id: uuid.UUID) -> list[Document]:
        with self._sessions() as db:
            return [
                *db.scalars(
                    select(Document)
                    .where(Document.user_id == user_id, Document.status != Status.DELETING)
                    .order_by(Document.created_at.desc())
                )
            ]

    def ready_titles(self, user_id: uuid.UUID) -> dict[str, str]:
        """{id: title} of what this user's questions may search."""
        with self._sessions() as db:
            rows = db.execute(
                select(Document.id, Document.title)
                .where(Document.user_id == user_id, Document.status == Status.READY)
                .order_by(Document.created_at.desc())
            )
            return {str(row.id): row.title for row in rows}

    def find(self, user_id: uuid.UUID, fingerprint: str) -> Document | None:
        with self._sessions() as db:
            return self._find(db, user_id, fingerprint)

    @staticmethod
    def _find(db: Session, user_id: uuid.UUID, fingerprint: str) -> Document | None:
        return db.scalar(
            select(Document).where(
                Document.user_id == user_id,
                Document.fingerprint == fingerprint,
                Document.status != Status.DELETING,
            )
        )

    def create(
        self, user_id: uuid.UUID, new: NewDocument, max_documents: int, max_active: int
    ) -> tuple[Document, bool]:
        """Add a QUEUED document, or return the existing one and False."""
        try:
            with self._sessions.begin() as db:
                self._lock_user(db, user_id)
                if existing := self._find(db, user_id, new.fingerprint):
                    return existing, False
                total = self._count(db, user_id, Document.status != Status.DELETING)
                if total >= max_documents:
                    raise LimitReachedError(
                        f"You can keep up to {max_documents} documents. Delete some first."
                    )
                self._check_active(db, user_id, max_active)
                document = Document(
                    id=new.id or uuid.uuid4(),
                    user_id=user_id,
                    title=new.title[:500],
                    source_type=new.source_type,
                    source_ref=new.source_ref,
                    fingerprint=new.fingerprint,
                    file_key=new.file_key,
                    status=Status.QUEUED,
                )
                db.add(document)
                db.flush()
                db.refresh(document)
                return document, True
        except IntegrityError:
            if existing := self.find(user_id, new.fingerprint):
                return existing, False
            raise

    def retry(self, user_id: uuid.UUID, document_id: uuid.UUID, max_active: int) -> Document:
        """Queue a FAILED document again; any other status is left alone."""
        with self._sessions.begin() as db:
            self._lock_user(db, user_id)
            document = db.scalar(
                select(Document)
                .where(
                    Document.id == document_id,
                    Document.user_id == user_id,
                    Document.status != Status.DELETING,
                )
                .with_for_update()
            )
            if document is None:
                raise DocumentNotFoundError
            if document.status == Status.FAILED:
                self._check_active(db, user_id, max_active)
                document.status = Status.QUEUED
                document.attempts, document.error_message = 0, None
                db.flush()
                db.refresh(document)
            return document

    def mark_deleting(
        self, user_id: uuid.UUID, document_id: uuid.UUID | None = None
    ) -> list[uuid.UUID]:
        """Hide one document (or all of them); a worker then erases the data."""
        where = [Document.user_id == user_id, Document.status != Status.DELETING]
        if document_id is not None:
            where.append(Document.id == document_id)
        with self._sessions.begin() as db:
            ids = [
                *db.scalars(
                    update(Document)
                    .where(*where)
                    .values(status=Status.DELETING, run_id=None)
                    .returning(Document.id)
                )
            ]
        if document_id is not None and not ids:
            raise DocumentNotFoundError
        return ids

    # ── For the worker ────────────────────────────────────────────────────────

    def claim(self, document_id: uuid.UUID) -> Document | None:
        """Take a QUEUED document, or None when there is nothing to do."""
        with self._sessions.begin() as db:
            return db.scalar(
                update(Document)
                .where(Document.id == document_id, Document.status == Status.QUEUED)
                .values(
                    status=Status.PROCESSING,
                    run_id=uuid.uuid4(),
                    attempts=Document.attempts + 1,
                )
                .returning(Document)
            )

    def heartbeat(self, document: Document) -> bool:
        """Report that this run is alive; False when the document was taken away."""
        return self._update_own(document, updated_at=func.now())

    def finish(
        self, document: Document, chunk_count: int, warnings: list[str], title: str | None
    ) -> bool:
        return self._update_own(
            document,
            status=Status.READY,
            run_id=None,
            chunk_count=chunk_count,
            warnings=warnings,
            error_message=None,
            title=(title or document.title)[:500],
        )

    def requeue(self, document: Document) -> bool:
        return self._update_own(document, status=Status.QUEUED, run_id=None)

    def fail(self, document: Document, message: str) -> bool:
        return self._update_own(
            document, status=Status.FAILED, run_id=None, error_message=message
        )

    def _update_own(self, document: Document, **values: object) -> bool:
        """Only the run that still owns the document may change it."""
        with self._sessions.begin() as db:
            result = db.execute(
                update(Document)
                .where(
                    Document.id == document.id,
                    Document.status == Status.PROCESSING,
                    Document.run_id == document.run_id,
                )
                .values(**values)
            )
            return result.rowcount == 1

    def is_deleted(self, document_id: uuid.UUID) -> bool:
        with self._sessions() as db:
            document = db.get(Document, document_id)
            return document is None or document.status == Status.DELETING

    def to_erase(self, document_id: uuid.UUID) -> Document | None:
        with self._sessions() as db:
            return db.scalar(
                select(Document).where(
                    Document.id == document_id, Document.status == Status.DELETING
                )
            )

    def remove(self, document_id: uuid.UUID) -> None:
        with self._sessions.begin() as db:
            db.execute(
                delete(Document).where(
                    Document.id == document_id, Document.status == Status.DELETING
                )
            )

    def recover(self) -> tuple[list[uuid.UUID], list[uuid.UUID]]:
        """Find interrupted work; returns (ids to process, ids to erase).

        Covers workers that crashed and messages that never reached Redis.
        """
        with self._sessions.begin() as db:
            crashed = [
                Document.status == Status.PROCESSING,
                Document.updated_at < _ago(STALE_SECONDS),
            ]
            db.execute(
                update(Document)
                .where(*crashed, Document.attempts >= MAX_ATTEMPTS)
                .values(status=Status.FAILED, run_id=None, error_message=GAVE_UP)
            )
            to_process = [
                *db.scalars(
                    update(Document)
                    .where(
                        or_(
                            (crashed[0] & crashed[1]),
                            (Document.status == Status.QUEUED)
                            & (Document.updated_at < _ago(LOST_MESSAGE_SECONDS)),
                        )
                    )
                    .values(status=Status.QUEUED, run_id=None)
                    .returning(Document.id)
                )
            ]
            to_erase = [
                *db.scalars(
                    update(Document)
                    .where(
                        Document.status == Status.DELETING,
                        Document.updated_at < _ago(LOST_MESSAGE_SECONDS),
                    )
                    .values(updated_at=func.now())
                    .returning(Document.id)
                )
            ]
            return to_process, to_erase

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _lock_user(db: Session, user_id: uuid.UUID) -> None:
        """One change at a time per user, so parallel requests respect limits."""
        db.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:user, 0))"),
            {"user": str(user_id)},
        )

    @staticmethod
    def _count(db: Session, user_id: uuid.UUID, condition) -> int:
        return db.scalar(
            select(func.count()).select_from(Document).where(
                Document.user_id == user_id, condition
            )
        )

    def _check_active(self, db: Session, user_id: uuid.UUID, limit: int) -> None:
        active = Document.status.in_([Status.QUEUED, Status.PROCESSING])
        if self._count(db, user_id, active) >= limit:
            raise LimitReachedError(
                "Please wait for your current documents to finish processing."
            )


def _ago(seconds: int) -> datetime:
    return func.now() - timedelta(seconds=seconds)
