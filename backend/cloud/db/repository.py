"""Transactional data access for documents and ingestion jobs.

Every job state transition is one conditional ``UPDATE ... RETURNING``. The
``WHERE`` clause encodes the allowed source states (and, for a worker, that it
still holds the lease), so two workers racing on the same SQS message cannot
both claim, complete or fail a job: exactly one statement matches a row.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, case, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend.cloud.db.models import (
    Document,
    DocumentStatus,
    DocumentVersion,
    IngestionJob,
    JobStatus,
)

MAX_ERROR_CHARS = 2_000
CLAIMABLE = (JobStatus.QUEUED.value, JobStatus.RETRYING.value)


def utcnow() -> datetime:
    return datetime.now(UTC)


# ── Documents ────────────────────────────────────────────────────────────────


class DocumentRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        owner_id: str,
        title: str,
        filename: str,
        content_type: str,
        declared_size_bytes: int,
        key_for: Callable[[uuid.UUID, int], str],
    ) -> tuple[Document, DocumentVersion]:
        document = Document(
            id=uuid.uuid4(),
            owner_id=owner_id,
            title=title,
            filename=filename,
            content_type=content_type,
            current_version=1,
            status=DocumentStatus.AWAITING_UPLOAD.value,
        )
        version = DocumentVersion(
            document_id=document.id,
            version=1,
            s3_key=key_for(document.id, 1),
            declared_size_bytes=declared_size_bytes,
        )
        document.versions.append(version)
        self.session.add(document)
        self.session.flush()
        return document, version

    def get(self, owner_id: str, document_id: uuid.UUID, for_update: bool = False) -> Document | None:
        """The owner's live document; another owner's id behaves as missing."""
        stmt = select(Document).where(
            Document.id == document_id,
            Document.owner_id == owner_id,
            Document.deleted_at.is_(None),
        )
        if for_update:
            stmt = stmt.with_for_update()
        return self.session.scalars(stmt).one_or_none()

    def list(self, owner_id: str, limit: int = 50, before: datetime | None = None) -> list[Document]:
        stmt = select(Document).where(
            Document.owner_id == owner_id, Document.deleted_at.is_(None)
        )
        if before is not None:
            stmt = stmt.where(Document.created_at < before)
        stmt = stmt.order_by(Document.created_at.desc(), Document.id.desc()).limit(limit)
        return list(self.session.scalars(stmt))

    def get_version(self, document_id: uuid.UUID, version: int) -> DocumentVersion | None:
        return self.session.get(DocumentVersion, (document_id, version))

    def add_version(
        self,
        owner_id: str,
        document_id: uuid.UUID,
        declared_size_bytes: int,
        key_for: Callable[[uuid.UUID, int], str],
    ) -> DocumentVersion | None:
        """Atomically allocate the next version number (row-level increment)."""
        new_version = self.session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.owner_id == owner_id,
                Document.deleted_at.is_(None),
            )
            .values(
                current_version=Document.current_version + 1,
                status=DocumentStatus.AWAITING_UPLOAD.value,
                updated_at=utcnow(),
            )
            .returning(Document.current_version)
        ).scalar_one_or_none()
        if new_version is None:
            return None
        version = DocumentVersion(
            document_id=document_id,
            version=new_version,
            s3_key=key_for(document_id, new_version),
            declared_size_bytes=declared_size_bytes,
        )
        self.session.add(version)
        self.session.flush()
        return version

    def mark_uploaded(self, version: DocumentVersion, size_bytes: int) -> None:
        version.size_bytes = size_bytes
        version.uploaded_at = version.uploaded_at or utcnow()

    def soft_delete(self, owner_id: str, document_id: uuid.UUID) -> Document | None:
        """Hide the document at once; the worker skips jobs for deleted documents."""
        return self.session.scalars(
            update(Document)
            .where(
                Document.id == document_id,
                Document.owner_id == owner_id,
                Document.deleted_at.is_(None),
            )
            .values(deleted_at=utcnow(), updated_at=utcnow())
            .returning(Document)
        ).one_or_none()


# ── Ingestion jobs ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CompletionResult:
    completed: bool
    # The version that was searchable before this one; its vectors can go.
    previous_ready_version: int | None = None
    # A newer version had already succeeded; this one's vectors are obsolete.
    obsolete: bool = False


class JobRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def _insert(self):
        dialect = self.session.get_bind().dialect.name
        return pg_insert if dialect == "postgresql" else sqlite_insert

    def get(self, job_id: uuid.UUID) -> IngestionJob | None:
        return self.session.get(IngestionJob, job_id, populate_existing=True)

    def get_for(self, owner_id: str, document_id: uuid.UUID, version: int) -> IngestionJob | None:
        return self.session.scalars(
            select(IngestionJob).where(
                IngestionJob.document_id == document_id,
                IngestionJob.owner_id == owner_id,
                IngestionJob.version == version,
            )
        ).one_or_none()

    def latest_for_documents(self, document_ids: list[uuid.UUID]) -> dict[uuid.UUID, IngestionJob]:
        if not document_ids:
            return {}
        jobs = self.session.scalars(
            select(IngestionJob)
            .where(IngestionJob.document_id.in_(document_ids))
            .order_by(IngestionJob.document_id, IngestionJob.version.desc())
        )
        latest: dict[uuid.UUID, IngestionJob] = {}
        for job in jobs:
            latest.setdefault(job.document_id, job)
        return latest

    def create_or_get(self, owner_id: str, document_id: uuid.UUID, version: int) -> tuple[IngestionJob, bool]:
        """Idempotent: the unique (document, owner, version) key allows one job."""
        insert = self._insert()
        job_id = uuid.uuid4()
        inserted = self.session.execute(
            insert(IngestionJob)
            .values(
                id=job_id,
                document_id=document_id,
                owner_id=owner_id,
                version=version,
                status=JobStatus.QUEUED.value,
                attempts=0,
            )
            .on_conflict_do_nothing(
                index_elements=["document_id", "owner_id", "version"]
            )
            .returning(IngestionJob.id)
        ).scalar_one_or_none()
        job = self.get_for(owner_id, document_id, version)
        assert job is not None  # inserted now or by a concurrent request
        if inserted is not None:
            self.session.execute(
                update(Document)
                .where(
                    Document.id == document_id,
                    Document.current_version == version,
                    Document.status == DocumentStatus.AWAITING_UPLOAD.value,
                )
                .values(status=DocumentStatus.QUEUED.value, updated_at=utcnow())
            )
        return job, inserted is not None

    def mark_published(self, job_id: uuid.UUID) -> None:
        self.session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(published_at=utcnow())
        )

    def claim(
        self, job_id: uuid.UUID, worker_id: str, lease_seconds: int, now: datetime | None = None
    ) -> IngestionJob | None:
        """Take the lease if the job is waiting, or its previous holder's lease lapsed."""
        now = now or utcnow()
        job = self.session.scalars(
            update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                or_(
                    IngestionJob.status.in_(CLAIMABLE),
                    and_(
                        IngestionJob.status == JobStatus.PROCESSING.value,
                        IngestionJob.lease_expires_at < now,
                    ),
                ),
            )
            .values(
                status=JobStatus.PROCESSING.value,
                attempts=IngestionJob.attempts + 1,
                lease_owner=worker_id,
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                updated_at=now,
            )
            .returning(IngestionJob)
            .execution_options(populate_existing=True)
        ).one_or_none()
        if job is not None:
            self.session.execute(
                update(Document)
                .where(
                    Document.id == job.document_id,
                    Document.current_version == job.version,
                )
                .values(status=DocumentStatus.PROCESSING.value, updated_at=now)
            )
        return job

    def _owned(self, job_id: uuid.UUID, worker_id: str):
        return (
            IngestionJob.id == job_id,
            IngestionJob.status == JobStatus.PROCESSING.value,
            IngestionJob.lease_owner == worker_id,
        )

    def heartbeat(self, job_id: uuid.UUID, worker_id: str, lease_seconds: int) -> bool:
        now = utcnow()
        return (
            self.session.execute(
                update(IngestionJob)
                .where(*self._owned(job_id, worker_id))
                .values(lease_expires_at=now + timedelta(seconds=lease_seconds), updated_at=now)
            ).rowcount
            == 1
        )

    def complete(self, job_id: uuid.UUID, worker_id: str) -> CompletionResult:
        now = utcnow()
        job = self.session.scalars(
            update(IngestionJob)
            .where(*self._owned(job_id, worker_id))
            .values(
                status=JobStatus.SUCCEEDED.value,
                lease_owner=None,
                lease_expires_at=None,
                last_error=None,
                completed_at=now,
                updated_at=now,
            )
            .returning(IngestionJob)
            .execution_options(populate_existing=True)
        ).one_or_none()
        if job is None:
            return CompletionResult(completed=False)
        document = self.session.scalars(
            select(Document).where(Document.id == job.document_id).with_for_update()
        ).one()
        previous = document.ready_version
        if previous is not None and previous > job.version:
            return CompletionResult(completed=True, obsolete=True)
        document.ready_version = job.version
        if document.current_version == job.version:
            document.status = DocumentStatus.READY.value
        document.updated_at = now
        # Older versions still waiting are no longer worth processing.
        self.session.execute(
            update(IngestionJob)
            .where(
                IngestionJob.document_id == job.document_id,
                IngestionJob.version < job.version,
                IngestionJob.status.in_(CLAIMABLE),
            )
            .values(status=JobStatus.SUPERSEDED.value, completed_at=now, updated_at=now)
        )
        return CompletionResult(completed=True, previous_ready_version=previous)

    def fail(self, job_id: uuid.UUID, worker_id: str, error: str, permanent: bool) -> bool:
        now = utcnow()
        status = JobStatus.FAILED if permanent else JobStatus.RETRYING
        job = self.session.scalars(
            update(IngestionJob)
            .where(*self._owned(job_id, worker_id))
            .values(
                status=status.value,
                lease_owner=None,
                lease_expires_at=None,
                last_error=error[:MAX_ERROR_CHARS],
                completed_at=now if permanent else None,
                updated_at=now,
            )
            .returning(IngestionJob)
            .execution_options(populate_existing=True)
        ).one_or_none()
        if job is not None and permanent:
            self.session.execute(
                update(Document)
                .where(
                    Document.id == job.document_id,
                    Document.current_version == job.version,
                )
                .values(status=DocumentStatus.FAILED.value, updated_at=now)
            )
        return job is not None

    def release(self, job_id: uuid.UUID, worker_id: str) -> bool:
        """Give the job back on shutdown without counting it as an attempt."""
        return (
            self.session.execute(
                update(IngestionJob)
                .where(*self._owned(job_id, worker_id))
                .values(
                    status=JobStatus.RETRYING.value,
                    attempts=case(
                        (IngestionJob.attempts > 0, IngestionJob.attempts - 1), else_=0
                    ),
                    lease_owner=None,
                    lease_expires_at=None,
                    updated_at=utcnow(),
                )
            ).rowcount
            == 1
        )

    def skip(self, job_id: uuid.UUID, reason: str) -> None:
        """Close a job whose document was deleted, without processing it."""
        now = utcnow()
        self.session.execute(
            update(IngestionJob)
            .where(
                IngestionJob.id == job_id,
                IngestionJob.status.not_in(
                    [JobStatus.SUCCEEDED.value, JobStatus.FAILED.value]
                ),
            )
            .values(
                status=JobStatus.SUPERSEDED.value,
                lease_owner=None,
                lease_expires_at=None,
                last_error=reason,
                completed_at=now,
                updated_at=now,
            )
        )

    def stale_unpublished(self, older_than_seconds: int, limit: int = 100) -> list[IngestionJob]:
        """Queued jobs whose SQS message may never have been sent."""
        cutoff = utcnow() - timedelta(seconds=older_than_seconds)
        return list(
            self.session.scalars(
                select(IngestionJob)
                .where(
                    IngestionJob.status == JobStatus.QUEUED.value,
                    func.coalesce(IngestionJob.published_at, IngestionJob.created_at) < cutoff,
                )
                .order_by(IngestionJob.created_at)
                .limit(limit)
                .with_for_update(skip_locked=True)
            )
        )
