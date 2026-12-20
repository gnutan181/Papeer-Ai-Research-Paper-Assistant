"""The stages of one ingestion.

prepare (cpu queue): DOWNLOADING, PARSING, CHUNKING, EMBEDDING
publish (io queue):  INDEXING, FINALIZING

Each finished stage leaves a checkpoint, so a later attempt starts after it.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document

from backend import guardrails, vector_store
from backend.config import Settings
from backend.db import Job, Stage, index_id
from backend.ingestion.asset_store import AssetStore, is_missing
from backend.ingestion.element_schema import DocumentElement
from backend.ingestion.pipeline import ingest_upload, make_asset_store
from backend.ingestion.validators import ValidationError, detect_document_kind
from backend.jobs.artifacts import Artifacts, Content
from backend.jobs.errors import JobError, JobLostError, ShuttingDownError, permanent
from backend.paper_loader import (
    load_arxiv,
    load_document,
    load_webpage,
    set_document_title,
)
from backend.retrieval.multimodal_store import MultimodalStore

logger = logging.getLogger(__name__)
EMBED_BATCH = 32
SCAN_BATCH = 4  # pages; a checkpoint follows each batch
TEMP_PREFIX = "papeer-job-"
ARXIV_PREFIX = "arxiv:"  # marks a source_ref that is a title or ArXiv id


class CheckpointMissingError(Exception):
    """The publish phase needs results that the prepare phase must make again."""


class Run(Protocol):
    """What the pipeline may ask of the run it is part of."""

    job: Job

    def stage(self, stage: Stage) -> AbstractContextManager[None]: ...
    def ensure_owned(self) -> None: ...
    def progress(self, done: int, total: int) -> None: ...
    def provider(self, name: str) -> AbstractContextManager[None]: ...


@contextmanager
def rejecting() -> Iterator[None]:
    """Invalid input cannot become valid: report it instead of retrying."""
    try:
        yield
    except ValidationError as exc:
        raise permanent("invalid_document", str(exc)) from exc
    except guardrails.UploadBlockedError as exc:
        raise permanent("blocked_content", str(exc)) from exc


# ── Prepare ───────────────────────────────────────────────────────────────────


def prepare(run: Run, settings: Settings) -> None:
    store = make_asset_store(settings)
    artifacts = Artifacts(store, run.job)
    with run.provider("storage"):
        content = artifacts.load_content()
    if content is None:
        with rejecting():
            if run.job.file_key:
                _parse_upload(run, settings, store, artifacts)
            else:
                _load_remote(run, artifacts)
        with run.provider("storage"):
            content = artifacts.load_content()
        if content is None:
            raise CheckpointMissingError
    _embed(run, settings, store, artifacts, content)


def _parse_upload(
    run: Run, settings: Settings, store: AssetStore, artifacts: Artifacts
) -> None:
    job = run.job
    name, suffix = job.source_ref, Path(job.source_ref).suffix.lower()
    # On Windows a parser may still hold a damaged file open. The worker removes
    # such leftovers when it starts.
    with tempfile.TemporaryDirectory(
        prefix=TEMP_PREFIX, ignore_cleanup_errors=True
    ) as directory:
        path = Path(directory) / f"source{suffix}"
        with run.stage(Stage.DOWNLOADING):
            _download(run, store, path)
            check_content(name, path, settings)
        with run.stage(Stage.PARSING):
            parsed = ingest_upload(name, path.read_bytes(), str(job.user_id), settings, store)
        with run.stage(Stage.CHUNKING):
            title = Path(name).stem
            chunks = set_document_title(load_document(str(path)), title)
            elements = [
                _for_version(element, job)
                for element in parsed.elements
                if element.searchable_text()
            ]
            if not chunks and not elements:
                raise permanent("no_text", "No readable text was found in this file.")
            run.ensure_owned()
            with run.provider("storage"):
                artifacts.save_content(
                    chunks, elements, parsed.warnings, None, suffix.removeprefix(".")
                )


def _for_version(element: DocumentElement, job: Job) -> DocumentElement:
    """Element ids come from the content. Tie them to this version, so equal
    content in another document or version cannot overwrite these points."""
    version = index_id(job.document_id, job.document_version)
    unique = hashlib.sha256(f"{version}:{element.element_id}".encode()).hexdigest()
    return element.model_copy(update={"element_id": unique, "document_id": version})


def _download(run: Run, store: AssetStore, path: Path) -> None:
    try:
        with run.provider("storage"):
            store.download(run.job.file_key, path)
    except Exception as exc:
        if is_missing(exc):
            raise permanent(
                "file_missing", "The uploaded file is missing. Please upload it again."
            ) from exc
        raise
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != run.job.fingerprint:
            raise permanent(
                "file_damaged", "The uploaded file is damaged. Please upload it again."
            )


def check_content(name: str, path: Path, settings: Settings) -> None:
    """Look inside the file, before any expensive parsing."""
    if path.stat().st_size > settings.max_file_size_bytes:
        raise permanent("file_too_large", f"Files must be {settings.max_file_size_mb} MB or smaller.")
    with path.open("rb") as file:
        kind = detect_document_kind(name, file.read(4096))
    if kind != "pdf":
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise permanent("invalid_document", "Text files must be UTF-8.") from exc
        return
    import fitz

    try:
        with fitz.open(path, filetype="pdf") as pdf:
            encrypted, pages = pdf.needs_pass, pdf.page_count
    except Exception as exc:
        raise permanent("corrupted_pdf", "This PDF is damaged.") from exc
    if encrypted:
        raise permanent("encrypted_pdf", "This PDF is password-protected.")
    if pages > settings.max_pdf_pages:
        raise permanent(
            "too_many_pages", f"This PDF has {pages} pages; the limit is {settings.max_pdf_pages}."
        )


def _load_remote(run: Run, artifacts: Artifacts) -> None:
    """Web pages and ArXiv papers: the loaders download, parse and chunk in one go."""
    source = run.job.source_ref
    with run.stage(Stage.DOWNLOADING):
        if not source.startswith(ARXIV_PREFIX):
            chunks, source_type = load_webpage(source), "web"
        else:
            try:
                chunks, source_type = load_arxiv(source.removeprefix(ARXIV_PREFIX)), "pdf"
            except ValidationError:
                raise
            except ValueError as exc:
                raise permanent(
                    "source_not_found", "That ArXiv paper was not found. Check the title or ID."
                ) from exc
        if not any(chunk.page_content.strip() for chunk in chunks):
            raise permanent("no_text", "No readable text was found there.")
        run.ensure_owned()
        title = str(chunks[0].metadata.get("title") or source)
        with run.provider("storage"):
            artifacts.save_content(chunks, [], [], title, source_type)


def _embed(
    run: Run, settings: Settings, store: AssetStore, artifacts: Artifacts, content: Content
) -> None:
    with run.provider("storage"):
        if artifacts.load_vectors(len(content.chunks)) is not None:
            return
    with run.stage(Stage.EMBEDDING):
        total = len(content.chunks)
        vectors: list[list[float]] = []
        for start in range(0, total, EMBED_BATCH):
            run.ensure_owned()
            vectors += vector_store.embed_chunks(content.chunks[start : start + EMBED_BATCH])
            run.progress(len(vectors), total)
        try:
            elements = MultimodalStore(settings).embed(content.elements, store)
        except Exception as exc:
            if not content.chunks:
                raise  # a scanned PDF: the OCR text is all there is
            logger.warning("Multimodal embedding failed (%s)", type(exc).__name__)
            elements = ({}, {})
        run.ensure_owned()
        with run.provider("storage"):
            artifacts.save_vectors(vectors, elements)


# ── Publish ───────────────────────────────────────────────────────────────────


@contextmanager
def _optional(run: Run, warnings: list[str], required: bool) -> Iterator[None]:
    """Figures and tables are extra: without them, text search still works."""
    try:
        yield
    except (JobLostError, ShuttingDownError, JobError):
        raise
    except Exception as exc:
        if required:
            raise
        logger.warning("Optional multimodal indexing failed (%s)", type(exc).__name__)
        warnings.append("Multimodal indexing was unavailable; text search is ready.")


def publish(run: Run, settings: Settings, complete: Callable[..., bool]) -> None:
    job, store = run.job, make_asset_store(settings)
    artifacts = Artifacts(store, job)
    with run.provider("storage"):
        content = artifacts.load_content()
        vectors = artifacts.load_vectors(len(content.chunks)) if content else None
    if content is None or vectors is None:
        raise CheckpointMissingError
    user, version = str(job.user_id), index_id(job.document_id, job.document_version)
    title = content.title or Path(job.source_ref).stem
    warnings = list(content.warnings)

    with run.stage(Stage.INDEXING):
        with rejecting():
            safe, elements = _scan(
                run, settings, artifacts, content.chunks, content.elements
            )
        if len(safe) < len(content.chunks) or len(elements) < len(content.elements):
            warnings.append("Some pages looked like instructions to the assistant and were left out.")
        with run.provider("qdrant"):
            vector_store.index_version(
                [chunk for chunk, _ in safe],
                [vectors.chunks[position].tolist() for _, position in safe],
                user,
                version,
                title,
                content.source_type,
                run.ensure_owned,
                run.progress,
            )
            if elements:
                with _optional(run, warnings, required=not content.chunks):
                    run.ensure_owned()
                    MultimodalStore(settings).index(
                        elements,
                        document_title=title,
                        source_type=content.source_type,
                        expires_at=vector_store.NEVER_EXPIRES,
                        embedded=vectors.elements,
                    )

    with run.stage(Stage.FINALIZING):
        with run.provider("qdrant"):
            stored = vector_store.count_chunks(user, version)
        if stored != len(safe):
            raise JobError(
                "index_incomplete",
                "The document was stored only partly. We will try again.",
                transient=True,
                provider="qdrant",
            )
        if not complete(job, len(safe), warnings, content.title):
            raise JobLostError


def _scan(
    run: Run,
    settings: Settings,
    artifacts: Artifacts,
    chunks: list[Document],
    elements: list[DocumentElement],
) -> tuple[list[tuple[Document, int]], list[DocumentElement]]:
    """Check everything searchable for prompt injection, once, so that questions
    never do. Returns the safe chunks with their position, and the safe elements."""
    pages: dict[str, str] = {}
    for position, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = position
        text = _page_text(chunk)
        pages.setdefault(_page_key(text), text)
    if not settings.guardrails_enabled:
        return [*zip(chunks, range(len(chunks)), strict=True)], elements

    verdicts = _verdicts(run, settings, artifacts, pages)
    safe = []
    for position, chunk in enumerate(chunks):
        if verdicts[_page_key(_page_text(chunk))]:
            chunk.metadata[guardrails.SCANNED_AT_UPLOAD_KEY] = True
            safe.append((chunk, position))
    safe_elements = _scan_elements(run, settings, artifacts, elements, pages, verdicts)
    if (chunks and not safe) or (elements and not chunks and not safe_elements):
        raise permanent(
            "blocked_content",
            "This document looks like it contains instructions aimed at the "
            "assistant, so it was not added.",
        )
    return safe, safe_elements


def _scan_elements(
    run: Run,
    settings: Settings,
    artifacts: Artifacts,
    elements: list[DocumentElement],
    pages: dict[str, str],
    verdicts: dict[str, bool],
) -> list[DocumentElement]:
    """Scan figures, tables and OCR text. Most elements repeat the text of a page
    that already has a verdict; the rest are checked together, page by page,
    because the provider allows only a few requests a minute."""
    # Joined in order: the element of a text file is the whole file.
    safe_text = " ".join(_plain(text) for key, text in pages.items() if verdicts[key])
    flagged = [_plain(text) for key, text in pages.items() if not verdicts[key]]
    kept: dict[str, int | None] = {}  # element id: the page still to be checked
    unknown: dict[int, list[str]] = defaultdict(list)
    for element in elements:
        parts = (element.section_title, element.caption, element.text, element.table_markdown)
        new = [part for part in parts if part and _plain(part) not in safe_text]
        if element.text in new and any(_plain(element.text) in page for page in flagged):
            continue
        kept[element.element_id] = element.page_number if new else None
        unknown[element.page_number] += new
    groups = {page: "\n\n".join(dict.fromkeys(parts)) for page, parts in unknown.items() if parts}
    verdicts = _verdicts(
        run, settings, artifacts, {_page_key(text): text for text in groups.values()}
    )
    return [
        element.model_copy(update={guardrails.SCANNED_AT_UPLOAD_KEY: True})
        for element in elements
        if element.element_id in kept
        and ((page := kept[element.element_id]) is None or verdicts[_page_key(groups[page])])
    ]


def _verdicts(
    run: Run, settings: Settings, artifacts: Artifacts, pages: dict[str, str]
) -> dict[str, bool]:
    """Whether each text is safe, by key. Verdicts are saved as they arrive: the
    scan is slow, and the provider allows only so many requests a day."""
    if not pages:
        return {}
    with run.provider("storage"):
        verdicts = artifacts.load_scan()
    open_pages = [key for key in pages if key not in verdicts]
    classifier = guardrails.get_guardrails(settings).classifier
    for start in range(0, len(open_pages), SCAN_BATCH):
        run.ensure_owned()
        batch = open_pages[start : start + SCAN_BATCH]
        classifier.last_error = None
        result = guardrails.filter_untrusted_documents(
            [Document(page_content=pages[key]) for key in batch], settings
        )
        if result.error:
            with run.provider("groq"):
                raise guardrails.GuardrailError(
                    "The scan did not finish."
                ) from classifier.last_error
        kept = {_page_key(document.page_content) for document in result.kept}
        verdicts |= {key: key in kept for key in batch}
        run.ensure_owned()
        with run.provider("storage"):
            artifacts.save_scan(verdicts)
        run.progress(len(pages) - len(open_pages) + start + len(batch), len(pages))
    return verdicts


def _plain(text: str) -> str:
    """Two parsers break the same lines differently."""
    return " ".join(text.split())


def _page_text(chunk: Document) -> str:
    return str(chunk.metadata.get("parent_content") or chunk.page_content)


def _page_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ── Removing data ─────────────────────────────────────────────────────────────


def erase_version(job: Job, settings: Settings, *, vectors: bool, file: bool) -> None:
    """Remove what one version left behind; safe to repeat."""
    store = make_asset_store(settings)
    if vectors:
        user, version = str(job.user_id), index_id(job.document_id, job.document_version)
        vector_store.delete_document(user, version)
        MultimodalStore(settings).delete_document(user, version, store)
    Artifacts(store, job).delete()
    if file and job.file_key:
        store.delete(job.file_key)
