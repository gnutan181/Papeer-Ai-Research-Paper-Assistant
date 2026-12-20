"""Turn one claimed ingestion into searchable vectors.

Parsing, guardrail scanning, chunking and embedding are the same code the local
app uses. This module only decides which failures are permanent.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from backend.cloud.errors import LeaseLostError, PermanentIngestionError
from backend.cloud.models import Ingestion, SourceType
from backend.cloud.storage import DocumentStorage
from backend.config import Settings
from backend.guardrails import UploadBlockedError
from backend.ingestion.asset_store import LocalAssetStore
from backend.ingestion.element_schema import DocumentElement
from backend.ingestion.pipeline import ingest_upload
from backend.ingestion.validators import ValidationError, detect_document_kind
from backend.paper_loader import (
    load_arxiv,
    load_document,
    load_webpage,
    set_document_title,
)
from backend.retrieval.multimodal_store import MultimodalStore
from backend.vector_store import NEVER_EXPIRES, delete_document, replace_paper

logger = logging.getLogger(__name__)
EnsureHeld = Callable[[], None]


@dataclass
class Processed:
    chunk_count: int
    warnings: list[str] = field(default_factory=list)
    title: str | None = None  # set when the source itself names the document


def _check_content(name: str, data: bytes, settings: Settings) -> None:
    """Reject files that no retry can fix, before any expensive parsing."""
    if detect_document_kind(name, data) != "pdf":
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PermanentIngestionError("invalid_file", "Text files must be UTF-8.") from exc
        return
    import fitz

    try:
        with fitz.open(stream=data, filetype="pdf") as pdf:
            encrypted, pages = pdf.needs_pass, pdf.page_count
    except Exception as exc:
        raise PermanentIngestionError("invalid_file", "This PDF is damaged.") from exc
    if encrypted:
        raise PermanentIngestionError("invalid_file", "This PDF is password-protected.")
    if pages > settings.max_pdf_pages:
        raise PermanentIngestionError(
            "too_many_pages",
            f"This PDF has {pages} pages; the limit is {settings.max_pdf_pages}.",
        )


class IngestionProcessor:
    def __init__(self, settings: Settings, storage: DocumentStorage) -> None:
        self._settings, self._storage = settings, storage
        self._multimodal = MultimodalStore(settings)

    def process(
        self, ingestion: Ingestion, source_type: SourceType, ensure_held: EnsureHeld
    ) -> Processed:
        """Index the document. ``ensure_held`` raises once the job is lost."""
        try:
            if source_type is SourceType.UPLOAD:
                return self._process_upload(ingestion, ensure_held)
            return self._process_remote(ingestion, source_type, ensure_held)
        except UploadBlockedError as exc:
            raise PermanentIngestionError("blocked_content", str(exc)) from exc
        except ValidationError as exc:
            raise PermanentIngestionError("invalid_source", str(exc)) from exc

    def erase(self, ingestion: Ingestion) -> None:
        """Remove everything stored for one document version; safe to repeat."""
        delete_document(ingestion.user_id, ingestion.index_id)
        self._multimodal.delete_document(ingestion.user_id, ingestion.index_id)
        if ingestion.s3_key:
            self._storage.delete(ingestion.s3_key)

    def _process_upload(self, ingestion: Ingestion, ensure_held: EnsureHeld) -> Processed:
        name = ingestion.source_ref
        data = self._storage.download(
            ingestion.s3_key, ingestion.content_sha256, self._settings.max_file_size_bytes
        )
        _check_content(name, data, self._settings)
        # A private directory, so nothing outlives the job even on errors.
        with tempfile.TemporaryDirectory(prefix="papeer-") as directory:
            parsed = ingest_upload(
                name, data, ingestion.user_id, self._settings, LocalAssetStore(directory)
            )
            path = Path(directory) / f"source{Path(name).suffix.lower()}"
            path.write_bytes(data)
            title = Path(name).stem
            chunks = set_document_title(load_document(str(path)), title)
        source_type = Path(name).suffix.lower().removeprefix(".")
        count = self._index(ingestion, chunks, title, source_type, ensure_held)

        elements = [
            element.model_copy(update={"document_id": ingestion.index_id})
            for element in parsed.elements
            if element.searchable_text()
        ]
        if not chunks and not elements:
            raise PermanentIngestionError("no_text", "No readable text was found in this file.")
        warnings = list(parsed.warnings)
        try:
            self._index_elements(ingestion, elements, title, source_type, ensure_held)
        except LeaseLostError:
            raise
        except Exception as exc:
            if not chunks:
                raise  # a scanned PDF: the OCR text is all there is
            logger.warning("Multimodal indexing failed", extra={"reason": type(exc).__name__})
            warnings.append("Multimodal indexing was unavailable; text search is ready.")
        return Processed(count, warnings)

    def _process_remote(
        self, ingestion: Ingestion, kind: SourceType, ensure_held: EnsureHeld
    ) -> Processed:
        source = ingestion.source_ref
        if kind is SourceType.URL:
            chunks, source_type = load_webpage(source), "web"
        else:
            try:
                chunks, source_type = load_arxiv(source), "pdf"
            except ValueError as exc:
                raise PermanentIngestionError(
                    "not_found", "That ArXiv paper was not found. Check the title or ID."
                ) from exc
        if not chunks:
            raise PermanentIngestionError("no_text", "No readable text was found there.")
        title = str(chunks[0].metadata.get("title") or source)
        count = self._index(ingestion, chunks, title, source_type, ensure_held)
        return Processed(count, title=title)

    @staticmethod
    def _index(
        ingestion: Ingestion,
        chunks: list[Document],
        title: str,
        source_type: str,
        ensure_held: EnsureHeld,
    ) -> int:
        return replace_paper(
            chunks, ingestion.user_id, ingestion.index_id, title, source_type, ensure_held
        )

    def _index_elements(
        self,
        ingestion: Ingestion,
        elements: list[DocumentElement],
        title: str,
        source_type: str,
        ensure_held: EnsureHeld,
    ) -> None:
        ensure_held()
        self._multimodal.delete_document(ingestion.user_id, ingestion.index_id)
        self._multimodal.index(
            elements,
            document_title=title,
            source_type=source_type,
            expires_at=NEVER_EXPIRES,
        )
