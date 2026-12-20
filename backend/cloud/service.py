"""Document use cases behind the /api/v1 routes."""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath

from backend.cloud.errors import ConflictError, DomainError
from backend.cloud.logs import correlation_id
from backend.cloud.models import Ingestion, SourceType, Status
from backend.cloud.queue import IngestionQueue
from backend.cloud.repository import DocumentView, NewSource, Repository
from backend.cloud.settings import CloudSettings
from backend.cloud.storage import DocumentStorage, UploadTarget
from backend.config import Settings
from backend.ingestion.validators import (
    ValidationError,
    parse_url_list,
    sanitize_filename,
)

logger = logging.getLogger(__name__)
UPLOAD_SUFFIXES = {".pdf", ".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class Submitted:
    view: DocumentView
    created: bool
    upload: UploadTarget | None = None  # set while the file is still needed


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class DocumentService:
    def __init__(
        self,
        settings: CloudSettings,
        rag_settings: Settings,
        repository: Repository,
        storage: DocumentStorage,
        queue: IngestionQueue,
    ) -> None:
        self._settings, self._rag = settings, rag_settings
        self._repository, self._storage, self._queue = repository, storage, queue

    # ── Submitting ────────────────────────────────────────────────────────────

    def submit_upload(
        self,
        user_id: str,
        filename: str,
        size: int,
        sha256: str,
        document_id: uuid.UUID | None = None,
    ) -> Submitted:
        """Register a file (or a new version of one) and say where to upload it."""
        source = self._upload_source(filename, size, sha256)
        if document_id is None:
            view, created = self._create(user_id, source)
        else:
            view, created = self._repository.create_version(
                user_id,
                document_id,
                source,
                self._settings.max_active_ingestions_per_user,
                correlation_id.get(),
            )
        upload = None
        if view.ingestion.status == Status.PENDING_UPLOAD:
            upload = self._storage.create_upload(view.ingestion.s3_key, sha256, size)
        return Submitted(view, created, upload)

    def confirm_upload(self, user_id: str, document_id: uuid.UUID, version: int) -> DocumentView:
        """Queue the document once its file is in S3. Safe to call repeatedly."""
        view = self._repository.get_document(user_id, document_id)
        ingestion = view.ingestion
        if ingestion.version == version and ingestion.status == Status.PENDING_UPLOAD:
            size = self._storage.size(ingestion.s3_key)
            if size is None:
                raise ConflictError("The file has not been uploaded yet.")
            if size != ingestion.size_bytes:
                raise ConflictError("The uploaded file is incomplete. Please upload it again.")
        view = self._repository.mark_uploaded(user_id, document_id, version)
        self._publish(view.ingestion)
        return view

    def submit_urls(self, user_id: str, text: str) -> list[Submitted]:
        try:
            urls = parse_url_list(text, self._rag)
        except ValidationError as exc:
            raise DomainError(str(exc)) from exc
        if not urls:
            raise DomainError("Enter at least one URL.")
        if bad := next((url for url in urls if not url.startswith("https://")), None):
            raise DomainError(f"Only public HTTPS URLs are allowed: {bad[:60]}")
        # The worker resolves and re-validates hosts right before fetching.
        return [
            self._submit_remote(user_id, NewSource(SourceType.URL, _digest(url), url, url))
            for url in urls
        ]

    def submit_arxiv(self, user_id: str, query: str) -> Submitted:
        query = " ".join(query.split())
        if not query:
            raise DomainError("Enter a paper title or ArXiv ID.")
        fingerprint = _digest(f"arxiv:{query.lower()}")
        return self._submit_remote(
            user_id, NewSource(SourceType.ARXIV, fingerprint, query, f"arXiv: {query}")
        )

    def retry(self, user_id: str, document_id: uuid.UUID) -> DocumentView:
        view = self._repository.retry(
            user_id, document_id, self._settings.max_active_ingestions_per_user
        )
        self._publish(view.ingestion)
        return view

    # ── Reading and deleting ──────────────────────────────────────────────────

    def list(self, user_id: str) -> list[DocumentView]:
        return self._repository.list_documents(user_id)

    def get(self, user_id: str, document_id: uuid.UUID) -> DocumentView:
        return self._repository.get_document(user_id, document_id)

    def delete(self, user_id: str, document_id: uuid.UUID | None = None) -> int:
        return self._repository.delete_documents(user_id, document_id)

    def searchable(self, user_id: str) -> dict[str, str]:
        return self._repository.searchable_documents(user_id)

    def ping(self) -> None:
        self._repository.ping()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _upload_source(self, filename: str, size: int, sha256: str) -> NewSource:
        try:
            name = sanitize_filename(filename)
        except ValidationError as exc:
            raise DomainError(str(exc)) from exc
        path = PurePosixPath(name)
        if path.suffix.lower() not in UPLOAD_SUFFIXES:
            raise DomainError("Only PDF, text, and Markdown files are supported.")
        if size > self._rag.max_file_size_bytes:
            raise DomainError(f"Files must be {self._rag.max_file_size_mb} MB or smaller.")
        return NewSource(SourceType.UPLOAD, sha256, name, path.stem, size)

    def _create(self, user_id: str, source: NewSource) -> tuple[DocumentView, bool]:
        return self._repository.create_document(
            user_id,
            source,
            self._settings.max_documents_per_user,
            self._settings.max_active_ingestions_per_user,
            correlation_id.get(),
        )

    def _submit_remote(self, user_id: str, source: NewSource) -> Submitted:
        view, created = self._create(user_id, source)
        self._publish(view.ingestion)
        return Submitted(view, created)

    def _publish(self, ingestion: Ingestion) -> None:
        """Send the job unless that already happened.

        The job is committed as QUEUED first, so a failed send is not an error
        for the user: the worker's sweep publishes it within about a minute.
        """
        if ingestion.status != Status.QUEUED or ingestion.published_at is not None:
            return
        try:
            self._queue.publish(ingestion)
            self._repository.mark_published(ingestion.id)
        except Exception:
            logger.exception(
                "Publishing failed; the sweep will retry", extra={"ingestion_id": ingestion.id}
            )
