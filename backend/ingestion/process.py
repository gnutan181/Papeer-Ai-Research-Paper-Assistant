"""Turn one document into searchable vectors. Runs inside the Celery worker."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from botocore.exceptions import ClientError

from backend.config import Settings
from backend.db import Document, SourceType
from backend.guardrails import UploadBlockedError
from backend.ingestion.pipeline import ingest_upload, make_asset_store
from backend.ingestion.upload_storage import delete_upload, load_upload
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


class RejectedDocumentError(Exception):
    """Retrying cannot help. The message is shown to the user."""


class JobLostError(Exception):
    """The document was deleted, or another worker took it over."""


@dataclass
class Processed:
    chunk_count: int
    warnings: list[str] = field(default_factory=list)
    title: str | None = None  # set when the source itself names the document


def process_document(
    document: Document, settings: Settings, ensure_owned: Callable[[], None]
) -> Processed:
    """Parse, scan, embed and index. ``ensure_owned`` runs before every write
    and raises JobLostError when this worker must stop."""
    try:
        if document.source_type == SourceType.UPLOAD:
            return _process_upload(document, settings, ensure_owned)
        return _process_remote(document, ensure_owned)
    except (UploadBlockedError, ValidationError) as exc:
        raise RejectedDocumentError(str(exc)) from exc


def erase_document(document: Document, settings: Settings) -> None:
    """Remove everything stored for a document; safe to repeat."""
    erase_vectors(document, settings)
    if document.file_key:
        delete_upload(document.file_key, settings)


def erase_vectors(document: Document, settings: Settings) -> None:
    user_id, document_id = str(document.user_id), str(document.id)
    delete_document(user_id, document_id)
    MultimodalStore(settings).delete_document(user_id, document_id, make_asset_store(settings))


def _check_content(name: str, data: bytes, settings: Settings) -> None:
    """Reject files that no retry can fix, before any expensive parsing."""
    if detect_document_kind(name, data) != "pdf":
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RejectedDocumentError("Text files must be UTF-8.") from exc
        return
    import fitz

    try:
        with fitz.open(stream=data, filetype="pdf") as pdf:
            encrypted, pages = pdf.needs_pass, pdf.page_count
    except Exception as exc:
        raise RejectedDocumentError("This PDF is damaged.") from exc
    if encrypted:
        raise RejectedDocumentError("This PDF is password-protected.")
    if pages > settings.max_pdf_pages:
        raise RejectedDocumentError(
            f"This PDF has {pages} pages; the limit is {settings.max_pdf_pages}."
        )


def _load_file(document: Document, settings: Settings) -> bytes:
    missing = "The uploaded file is missing. Please delete this document and upload it again."
    try:
        return load_upload(document.file_key, settings)
    except FileNotFoundError as exc:
        raise RejectedDocumentError(missing) from exc
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            raise RejectedDocumentError(missing) from exc
        raise


def _process_upload(
    document: Document, settings: Settings, ensure_owned: Callable[[], None]
) -> Processed:
    name, user_id, document_id = document.source_ref, str(document.user_id), str(document.id)
    suffix = Path(name).suffix.lower()
    data = _load_file(document, settings)
    _check_content(name, data, settings)
    parsed = ingest_upload(name, data, user_id, settings)
    with tempfile.TemporaryDirectory(prefix="papeer-") as directory:
        path = Path(directory) / f"source{suffix}"
        path.write_bytes(data)
        chunks = set_document_title(load_document(str(path)), document.title)

    source_type = suffix.removeprefix(".")
    count = 0
    if chunks:
        count = replace_paper(
            chunks, user_id, document_id, document.title, source_type, ensure_owned
        )
    elements = [
        element.model_copy(update={"document_id": document_id})
        for element in parsed.elements
        if element.searchable_text()
    ]
    if not chunks and not elements:
        raise RejectedDocumentError("No readable text was found in this file.")

    warnings = list(parsed.warnings)
    try:
        ensure_owned()
        # No delete first: the same file always gives the same point ids, so a
        # second attempt overwrites its own points.
        MultimodalStore(settings).index(
            elements,
            make_asset_store(settings),
            document_title=document.title,
            source_type=source_type,
            expires_at=NEVER_EXPIRES,
        )
    except JobLostError:
        raise
    except Exception as exc:
        if not chunks:
            raise  # a scanned PDF: the OCR text is all there is
        logger.warning("Optional multimodal indexing failed (%s)", type(exc).__name__)
        warnings.append("Multimodal indexing was unavailable; text search is ready.")
    return Processed(count, warnings)


def _process_remote(document: Document, ensure_owned: Callable[[], None]) -> Processed:
    if document.source_type == SourceType.URL:
        chunks, source_type = load_webpage(document.source_ref), "web"
    else:
        try:
            chunks, source_type = load_arxiv(document.source_ref), "pdf"
        except ValueError as exc:
            raise RejectedDocumentError(
                "That ArXiv paper was not found. Check the title or ID."
            ) from exc
    if not chunks:
        raise RejectedDocumentError("No readable text was found there.")
    title = str(chunks[0].metadata.get("title") or document.source_ref)
    count = replace_paper(
        chunks, str(document.user_id), str(document.id), title, source_type, ensure_owned
    )
    return Processed(count, title=title)
