"""The stages of one ingestion, published page batch by page batch.

prepare (cpu queue): download, read the pages that have text (PyMuPDF), split
                     them, then publish them PAGE_BATCH pages at a time
ocr     (ocr queue): only for PDFs with image pages: Docling reads them,
                     PAGE_BATCH at a time, and each batch is published at once
publish (io queue):  check that every page is stored, then complete

Publishing a batch embeds its chunks while the safety scan checks its pages,
then stores both in Qdrant. The first stored batch makes a new document
searchable, so a first answer does not wait for the whole file. A new version
of a document is searchable only once complete: the old one answers meanwhile.

Each finished step leaves a checkpoint, so a later attempt starts after it.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document

from backend import guardrails, vector_store
from backend.config import Settings
from backend.db import Job, Phase, Stage, index_id
from backend.ingestion.asset_store import AssetStore, is_missing
from backend.ingestion.docling_parser import image_pages, ocr_element, ocr_pages
from backend.ingestion.element_schema import DocumentElement
from backend.ingestion.pipeline import ingest_upload, make_asset_store
from backend.ingestion.validators import ValidationError, detect_document_kind
from backend.jobs.artifacts import Artifacts, Content, Indexed, Vectors
from backend.jobs.errors import JobError, JobLostError, ShuttingDownError, permanent
from backend.paper_loader import (
    load_arxiv,
    load_document,
    load_webpage,
    set_document_title,
    split_pages,
)
from backend.retrieval.multimodal_store import MultimodalStore
from backend.tracing import in_this_context

logger = logging.getLogger(__name__)
EMBED_BATCH = 32
SCAN_BATCH = 4  # pages; a checkpoint follows each batch
PAGE_BATCH = 8  # pages published together; the first batch opens a new document
UNPAGED_CHUNKS = 3  # web pages and text files have no pages: chunks per "page"
TEMP_PREFIX = "papeer-job-"
ARXIV_PREFIX = "arxiv:"  # marks a source_ref that is a title or ArXiv id
LEFT_OUT = "Some pages looked like instructions to the assistant and were left out."
BLOCKED = (
    "This document looks like it contains instructions aimed at the "
    "assistant, so it was not added."
)


class CheckpointMissingError(Exception):
    """Work of an earlier phase must be done again: the job goes back to prepare."""

    def __init__(
        self,
        code: str = "checkpoint_missing",
        message: str = "Some work has to be repeated.",
    ) -> None:
        super().__init__(code)
        self.code, self.message = code, message


class Run(Protocol):
    """What the pipeline may ask of the run it is part of."""

    job: Job

    def stage(self, stage: Stage) -> AbstractContextManager[None]: ...
    def ensure_owned(self) -> None: ...
    def progress(self, done: int, total: int) -> None: ...
    def provider(self, name: str) -> AbstractContextManager[None]: ...
    def open(self) -> None: ...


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


def prepare(run: Run, settings: Settings) -> Phase:
    """Read and publish the pages with text; returns the phase that follows."""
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
    _publish_pages(run, settings, store, artifacts, content)
    return Phase.OCR if content.ocr_pages else Phase.PUBLISH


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
            kind = check_content(name, path, settings)
        with run.stage(Stage.PARSING):
            # Pages without a text layer wait for the ocr queue.
            scans = image_pages(str(path)) if kind == "pdf" and settings.enable_ocr else []
            parsed = ingest_upload(
                name, path.read_bytes(), str(job.user_id), settings, store, ocr_pages=scans
            )
        with run.stage(Stage.CHUNKING):
            title = Path(name).stem
            chunks = [
                chunk
                for chunk in set_document_title(load_document(str(path)), title)
                if chunk.metadata.get("page_number") not in scans
            ]
            _number(chunks)
            elements = [
                _for_version(element, job)
                for element in parsed.elements
                if element.searchable_text()
            ]
            if not chunks and not elements and not scans:
                raise permanent("no_text", "No readable text was found in this file.")
            run.ensure_owned()
            with run.provider("storage"):
                artifacts.save_content(
                    chunks,
                    elements,
                    parsed.warnings,
                    None,
                    suffix.removeprefix("."),
                    scans,
                )


def _number(chunks: list[Document], start: int = 0) -> None:
    """A chunk's place in the document: its point id and the key of its vector."""
    for position, chunk in enumerate(chunks, start=start):
        chunk.metadata["chunk_index"] = position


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


def check_content(name: str, path: Path, settings: Settings) -> str:
    """Look inside the file, before any expensive parsing. Returns its kind."""
    if path.stat().st_size > settings.max_file_size_bytes:
        raise permanent("file_too_large", f"Files must be {settings.max_file_size_mb} MB or smaller.")
    with path.open("rb") as file:
        kind = detect_document_kind(name, file.read(4096))
    if kind != "pdf":
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise permanent("invalid_document", "Text files must be UTF-8.") from exc
        return kind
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
    return kind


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
        _number(chunks)
        run.ensure_owned()
        title = str(chunks[0].metadata.get("title") or source)
        with run.provider("storage"):
            artifacts.save_content(chunks, [], [], title, source_type)


# ── OCR ───────────────────────────────────────────────────────────────────────


def recognise(run: Run, settings: Settings) -> Phase:
    """The ocr queue: Docling reads the image pages, PAGE_BATCH at a time, and
    each batch is published as soon as it is read. Text uploads never wait
    behind this, because only ocr workers take these jobs."""
    store = make_asset_store(settings)
    artifacts = Artifacts(store, run.job)
    with run.provider("storage"):
        content = artifacts.load_content()
    if content is None:
        raise CheckpointMissingError
    _publish_pages(run, settings, store, artifacts, content)  # read before a stop
    if not content.ocr_pages:
        return Phase.PUBLISH
    with tempfile.TemporaryDirectory(
        prefix=TEMP_PREFIX, ignore_cleanup_errors=True
    ) as directory:
        path = Path(directory) / "source.pdf"
        with run.stage(Stage.DOWNLOADING):
            _download(run, store, path)
        while content.ocr_pages:
            content = _read_scans(run, artifacts, content, path, directory)
            _publish_pages(run, settings, store, artifacts, content)
    return Phase.PUBLISH


def _read_scans(
    run: Run, artifacts: Artifacts, content: Content, path: Path, directory: str
) -> Content:
    """OCR the next PAGE_BATCH image pages and add them to the content."""
    job = run.job
    pages, rest = content.ocr_pages[:PAGE_BATCH], content.ocr_pages[PAGE_BATCH:]
    warnings = list(content.warnings)
    with run.provider("storage"):
        indexed = artifacts.load_indexed()
    with run.stage(Stage.PARSING):
        run.progress(*_page_progress(content, indexed))
        try:
            texts = ocr_pages(str(path), pages, directory)
        except Exception as exc:  # noqa: BLE001 - the pages with text stay searchable
            logger.warning("OCR failed (%s)", type(exc).__name__)
            texts = {}
            warnings.append(f"Scanned pages {_span(pages)} could not be read.")
        else:
            warnings += [
                f"Page {page} contained no readable text." for page in pages if not texts[page]
            ]
    with run.stage(Stage.CHUNKING):
        title = content.title or Path(job.source_ref).stem
        chunks = split_pages(texts, title)
        _number(chunks, start=1 + max(
            (chunk.metadata["chunk_index"] for chunk in content.chunks), default=-1
        ))
        elements = [
            _for_version(
                ocr_element(job.fingerprint, str(job.user_id), job.source_ref, page, text),
                job,
            )
            for page, text in texts.items()
            if text
        ]
        run.ensure_owned()
        with run.provider("storage"):
            artifacts.save_content(
                content.chunks + chunks,
                content.elements + elements,
                warnings,
                content.title,
                content.source_type,
                rest,
            )
            saved = artifacts.load_content()
    if saved is None:
        raise CheckpointMissingError
    return saved


def _span(pages: list[int]) -> str:
    return f"{pages[0]}" if len(pages) == 1 else f"{pages[0]} to {pages[-1]}"


# ── Publishing page batches ───────────────────────────────────────────────────


def _unit(chunk: Document) -> int:
    """The page a chunk belongs to. Text without pages is cut into parts."""
    page = chunk.metadata.get("page_number")
    if isinstance(page, int):
        return page
    return 1 + chunk.metadata["chunk_index"] // UNPAGED_CHUNKS


def _units(content: Content) -> set[int]:
    return {_unit(chunk) for chunk in content.chunks} | {
        element.page_number for element in content.elements
    }


def _page_progress(content: Content, indexed: Indexed) -> tuple[int, int]:
    """Pages stored, of all pages: what the document list shows."""
    total = _units(content) | set(content.ocr_pages) | indexed.pages
    return len(indexed.pages & total), len(total)


def _publish_pages(
    run: Run, settings: Settings, store: AssetStore, artifacts: Artifacts, content: Content
) -> None:
    """Embed, scan and store every page not yet in the index, PAGE_BATCH at a
    time. Questions can use a new document from its first stored batch on."""
    with run.provider("storage"):
        indexed = artifacts.load_indexed()
    pending = sorted(_units(content) - indexed.pages - set(content.ocr_pages))
    if not pending:
        return
    job = run.job
    user, version = str(job.user_id), index_id(job.document_id, job.document_version)
    title = content.title or Path(job.source_ref).stem
    if not indexed.pages:
        # A fresh start: remove what an attempt left without a record of it.
        run.ensure_owned()
        with run.provider("qdrant"):
            vector_store.delete_document(user, version)
    with run.provider("storage"):
        vectors = artifacts.load_vectors()
    for start in range(0, len(pending), PAGE_BATCH):
        pages = set(pending[start : start + PAGE_BATCH])
        chunks = [chunk for chunk in content.chunks if _unit(chunk) in pages]
        elements = [element for element in content.elements if element.page_number in pages]
        with run.stage(Stage.EMBEDDING):
            run.progress(*_page_progress(content, indexed))
            safe, safe_elements = _embed_and_scan(
                run, settings, store, artifacts, vectors, chunks, elements, bool(content.chunks)
            )
        with run.stage(Stage.INDEXING):
            run.progress(*_page_progress(content, indexed))
            with run.provider("qdrant"):
                vector_store.index_version(
                    safe,
                    [vectors.chunks[chunk.metadata["chunk_index"]] for chunk in safe],
                    user,
                    version,
                    title,
                    content.source_type,
                    run.ensure_owned,
                )
                if safe_elements:
                    with _optional(run, indexed.warnings, required=not content.chunks):
                        run.ensure_owned()
                        MultimodalStore(settings).index(
                            safe_elements,
                            document_title=title,
                            source_type=content.source_type,
                            expires_at=vector_store.NEVER_EXPIRES,
                            embedded=vectors.elements,
                        )
            indexed.pages |= pages
            indexed.chunks += len(safe)
            indexed.elements += len(safe_elements)
            flagged = len(safe) < len(chunks) or len(safe_elements) < len(elements)
            if flagged and LEFT_OUT not in indexed.warnings:
                indexed.warnings.append(LEFT_OUT)
            run.ensure_owned()
            with run.provider("storage"):
                artifacts.save_indexed(indexed)
            if indexed.chunks or indexed.elements:
                run.open()
            run.progress(*_page_progress(content, indexed))


def _embed_and_scan(
    run: Run,
    settings: Settings,
    store: AssetStore,
    artifacts: Artifacts,
    vectors: Vectors,
    chunks: list[Document],
    elements: list[DocumentElement],
    has_chunks: bool,
) -> tuple[list[Document], list[DocumentElement]]:
    """Scan a batch while its embeddings are made, so neither waits for the
    other. ``vectors`` gains the new embeddings, which are saved even when
    the scan fails, so a retry does not embed again."""
    text, visual = vectors.elements
    new_chunks = [chunk for chunk in chunks if chunk.metadata["chunk_index"] not in vectors.chunks]
    new_elements = [
        element
        for element in elements
        if element.element_id not in text and element.element_id not in visual
    ]
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="embed") as pool:
        embedding = pool.submit(
            in_this_context(_embed), settings, store, new_chunks, new_elements, has_chunks
        )
        try:
            scanned = _scan(run, settings, artifacts, chunks, elements)
        except JobLostError:
            raise
        except BaseException:
            if embedding.exception() is None:
                try:
                    _keep(run, artifacts, vectors, embedding)
                except Exception as exc:  # noqa: BLE001 - report the scan's error
                    logger.warning("Embeddings not saved (%s)", type(exc).__name__)
            raise
        _keep(run, artifacts, vectors, embedding)
    return scanned


def _keep(run: Run, artifacts: Artifacts, vectors: Vectors, embedding: Future) -> None:
    made_chunks, (made_text, made_visual) = embedding.result()
    if not (made_chunks or made_text or made_visual):
        return
    vectors.chunks |= made_chunks
    vectors.elements[0].update(made_text)
    vectors.elements[1].update(made_visual)
    run.ensure_owned()
    with run.provider("storage"):
        artifacts.save_vectors(vectors)


def _embed(
    settings: Settings,
    store: AssetStore,
    chunks: list[Document],
    elements: list[DocumentElement],
    has_chunks: bool,
) -> tuple[dict[int, list[float]], tuple[dict[str, list[float]], dict[str, list[float]]]]:
    made: dict[int, list[float]] = {}
    for start in range(0, len(chunks), EMBED_BATCH):
        part = chunks[start : start + EMBED_BATCH]
        for chunk, vector in zip(part, vector_store.embed_chunks(part), strict=True):
            made[chunk.metadata["chunk_index"]] = vector
    if not elements:
        return made, ({}, {})
    try:
        return made, MultimodalStore(settings).embed(elements, store)
    except Exception as exc:
        if not has_chunks:
            raise  # a scanned PDF without OCR text: the elements are all there is
        logger.warning("Multimodal embedding failed (%s)", type(exc).__name__)
        return made, ({}, {})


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
        message = "Multimodal indexing was unavailable; text search is ready."
        if message not in warnings:
            warnings.append(message)


# ── Publish ───────────────────────────────────────────────────────────────────


def publish(run: Run, settings: Settings, complete: Callable[..., bool]) -> None:
    """Check that every page is stored, then make the version complete."""
    job, store = run.job, make_asset_store(settings)
    artifacts = Artifacts(store, job)
    with run.provider("storage"):
        content = artifacts.load_content()
        indexed = artifacts.load_indexed()
    if content is None or content.ocr_pages or _units(content) - indexed.pages:
        raise CheckpointMissingError
    user, version = str(job.user_id), index_id(job.document_id, job.document_version)

    with run.stage(Stage.FINALIZING):
        if not content.chunks and not content.elements:
            raise permanent("no_text", "No readable text was found in this file.")
        if (content.chunks and not indexed.chunks) or (
            not content.chunks and not indexed.elements
        ):
            raise permanent("blocked_content", BLOCKED)
        with run.provider("qdrant"):
            stored = vector_store.count_chunks(user, version)
        if stored != indexed.chunks:
            run.ensure_owned()
            with run.provider("storage"):
                artifacts.save_indexed(Indexed())  # store every page again
            raise CheckpointMissingError(
                "index_incomplete", "The document was stored only partly. We will try again."
            )
        warnings = content.warnings + indexed.warnings
        if not complete(job, indexed.chunks, warnings, content.title):
            raise JobLostError


# ── Safety scan ───────────────────────────────────────────────────────────────


def _scan(
    run: Run,
    settings: Settings,
    artifacts: Artifacts,
    chunks: list[Document],
    elements: list[DocumentElement],
) -> tuple[list[Document], list[DocumentElement]]:
    """Check one batch for prompt injection, once, so that questions never do.
    Returns its safe chunks and elements."""
    pages: dict[str, str] = {}
    for chunk in chunks:
        text = _page_text(chunk)
        pages.setdefault(_page_key(text), text)
    if not settings.guardrails_enabled:
        return list(chunks), elements

    verdicts = _verdicts(run, settings, artifacts, pages)
    safe = []
    for chunk in chunks:
        if verdicts[_page_key(_page_text(chunk))]:
            chunk.metadata[guardrails.SCANNED_AT_UPLOAD_KEY] = True
            safe.append(chunk)
    return safe, _scan_elements(run, settings, artifacts, elements, pages, verdicts)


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
