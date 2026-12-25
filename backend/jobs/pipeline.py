"""The stages of one ingestion, published batch by batch, the fastest first.

prepare (cpu queue):    read the text of every page that has a text layer
                        (PyMuPDF, milliseconds a page), chunk it by headings,
                        publish it; then find ruled tables (find_tables) and
                        publish them, one chunk per table with its header
ocr     (ocr queue):    Docling reads the pages without a text layer, and the
                        captioned tables that PyMuPDF could not read
vision  (vision queue): crop each chart and image that is left and have a
                        vision model describe it; publish the descriptions
publish:                check that everything is stored, then complete

While prepare and ocr work, a thread already has figures described (see
backend/jobs/figures.py). A phase runs only when it has work, and the last one
also does publish. Publishing a batch embeds its chunks while
the safety scan checks them, then stores both in Qdrant. The first stored
batch makes a new document searchable, so questions work within seconds of an
upload; tables, figures and scans follow. A new version of a document is
searchable only once complete: the old one answers meanwhile.

Every chunk is tagged with its type (text, table, chart or image), page and
box, for citations and for highlighting it in the PDF. The job's ``parts`` say what is
ready and what each page still waits for.

Each finished step leaves a checkpoint, so a later attempt starts after it.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol

from langchain_core.documents import Document

from backend import guardrails, vector_store
from backend.config import Settings
from backend.db import Job, Phase, Stage, index_id
from backend.ingestion.asset_store import AssetStore, is_missing
from backend.ingestion.docling_parser import image_pages, ocr_element, ocr_pages
from backend.ingestion.element_schema import DocumentElement
from backend.ingestion.layout import (
    crop,
    docling_table,
    drop_covered,
    figure_chunk,
    find_tables,
    read_text_layer,
    table_chunks,
)
from backend.ingestion.pipeline import ingest_upload, make_asset_store
from backend.ingestion.validators import ValidationError, detect_document_kind
from backend.jobs.artifacts import Artifacts, Content, Indexed, Vectors
from backend.jobs.errors import (
    POLICIES,
    JobError,
    JobLostError,
    ShuttingDownError,
    classify,
    permanent,
)
from backend.jobs.figures import FigureReader
from backend.paper_loader import (
    load_arxiv,
    load_document,
    load_webpage,
    set_document_title,
    split_pages,
)
from backend.retrieval.multimodal_store import MultimodalStore
from backend.tracing import in_this_context, trace
from backend.vision.figure_analyzer import analyze_figure
from backend.vision.schemas import FigureAnalysis

logger = logging.getLogger(__name__)
EMBED_BATCH = 32
SCAN_BATCH = 4  # pages; a checkpoint follows each batch
PAGE_BATCH = 8  # pages published together; the first batch opens a new document
FIGURE_BATCH = 4  # figures described, then published, together
FIGURES_AHEAD = 8  # cropped for the thread: more than the vision model's limit allows
UNPAGED_CHUNKS = 3  # web pages and text files have no pages: chunks per "page"
TEMP_PREFIX = "papeer-job-"
ARXIV_PREFIX = "arxiv:"  # marks a source_ref that is a title or ArXiv id
LEFT_OUT = "Some pages looked like instructions to the assistant and were left out."
NOT_DESCRIBED = (
    "Some figures could not be described; their captions and the text around "
    "them are still searchable."
)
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
    def report(self, parts: dict[str, Any], done: int, total: int) -> None: ...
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


# ── Prepare: text first, then tables ──────────────────────────────────────────


def prepare(run: Run, settings: Settings) -> Phase:
    """Publish the text, then the ruled tables; returns the phase that follows."""
    store = make_asset_store(settings)
    artifacts = Artifacts(store, run.job)
    with run.provider("storage"):
        content = artifacts.load_content()
    with _workspace() as directory:
        path = None
        if content is None:
            with rejecting():
                if run.job.file_key:
                    path = _parse_upload(run, settings, store, artifacts, directory)
                else:
                    _load_remote(run, artifacts)
            content = _reload(run, artifacts)
        with _reading_figures(run, settings, content, path) as reader:
            _publish_pages(run, settings, store, artifacts, content)
            while content.table_pages:
                path = path or _fetch(run, store, directory)
                content = _read_tables(run, settings, artifacts, content, path)
                reader.keep(content.figures)
                _publish_pages(run, settings, store, artifacts, content)
        content = _add_figures(run, artifacts, content, reader.take())
        _publish_pages(run, settings, store, artifacts, content)
    return _following(content)


def _following(content: Content) -> Phase:
    """The next phase with work. OCR first: figures are described meanwhile."""
    if content.ocr_pages or content.docling_pages:
        return Phase.OCR
    if content.figures:
        return Phase.VISION
    return Phase.PUBLISH


@contextmanager
def _workspace() -> Iterator[str]:
    # On Windows a parser may still hold a damaged file open. The worker removes
    # such leftovers when it starts.
    with tempfile.TemporaryDirectory(
        prefix=TEMP_PREFIX, ignore_cleanup_errors=True
    ) as directory:
        yield directory


def _reload(run: Run, artifacts: Artifacts) -> Content:
    with run.provider("storage"):
        content = artifacts.load_content()
    if content is None:
        raise CheckpointMissingError
    return content


def _fetch(run: Run, store: AssetStore, directory: str) -> Path:
    """The uploaded file, for a step after the first reading."""
    path = Path(directory) / f"source{Path(run.job.source_ref).suffix.lower()}"
    with run.stage(Stage.DOWNLOADING):
        _download(run, store, path)
    return path


def _parse_upload(
    run: Run, settings: Settings, store: AssetStore, artifacts: Artifacts, directory: str
) -> Path:
    job = run.job
    name, suffix = job.source_ref, Path(job.source_ref).suffix.lower()
    title = Path(name).stem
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
        layer = (
            read_text_layer(str(path), scans, title, find_figures=settings.enable_vision)
            if kind == "pdf"
            else None
        )
    with run.stage(Stage.CHUNKING):
        warnings = list(parsed.warnings)
        if layer is None:
            chunks, figures, table_pages = (
                set_document_title(load_document(str(path)), title), [], []
            )
        else:
            chunks, figures, table_pages = layer.chunks, layer.figures, layer.pages
        if len(figures) > settings.max_figures_per_document:
            figures = figures[: settings.max_figures_per_document]
            warnings.append(
                f"Only the first {settings.max_figures_per_document} figures are described."
            )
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
                warnings,
                None,
                suffix.removeprefix("."),
                ocr_pages=scans,
                table_pages=table_pages,
                figures=figures,
            )
    return path


def _number(chunks: list[Document], start: int = 0) -> None:
    """A chunk's place in the document: its point id and the key of its vector."""
    for position, chunk in enumerate(chunks, start=start):
        chunk.metadata["chunk_index"] = position


def _next_index(content: Content) -> int:
    return 1 + max((chunk.metadata["chunk_index"] for chunk in content.chunks), default=-1)


def _read_tables(
    run: Run, settings: Settings, artifacts: Artifacts, content: Content, path: Path
) -> Content:
    """Ruled tables of the next PAGE_BATCH text pages. Captioned tables that
    PyMuPDF cannot read well are left to Docling (on the ocr queue)."""
    import pymupdf

    pages, rest = content.table_pages[:PAGE_BATCH], content.table_pages[PAGE_BATCH:]
    tables: list[dict[str, Any]] = []
    boxes: list[dict[str, Any]] = []
    hard: list[int] = []
    with run.stage(Stage.PARSING), pymupdf.open(path) as doc:
        for number in pages:
            try:
                found = find_tables(doc[number - 1], number)
            except Exception as exc:  # noqa: BLE001 - its text is published already
                logger.warning("Table search failed on a page (%s)", type(exc).__name__)
                continue
            tables += found.tables
            boxes += [{"page": number, "box": box} for box in found.boxes]
            if found.needs_docling and settings.enable_ocr:
                hard.append(number)
    with run.stage(Stage.CHUNKING):
        title = content.title or Path(run.job.source_ref).stem
        chunks = [chunk for table in tables for chunk in table_chunks(table, title)]
        _number(chunks, start=_next_index(content))
        run.ensure_owned()
        with run.provider("storage"):
            artifacts.update_content(
                content,
                chunks=content.chunks + chunks,
                table_pages=rest,
                docling_pages=content.docling_pages + hard,
                figures=drop_covered(content.figures, boxes),
            )
    return _reload(run, artifacts)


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


# ── Vision: charts and images ─────────────────────────────────────────────────


def describe(run: Run, settings: Settings) -> Phase:
    """The vision queue: each figure is cropped from its page and described by
    a vision model, FIGURE_BATCH at a time, and published as soon as it is."""
    store = make_asset_store(settings)
    artifacts = Artifacts(store, run.job)
    content = _reload(run, artifacts)
    _publish_pages(run, settings, store, artifacts, content)  # read before a stop
    if content.figures:
        with _workspace() as directory:
            path = _fetch(run, store, directory)
            while content.figures:
                content = _describe_figures(run, settings, artifacts, content, path)
                _publish_pages(run, settings, store, artifacts, content)
    return _following(content)


def _trace_figures(job: Job, figures: list[dict[str, Any]]) -> AbstractContextManager[Any]:
    """In Langfuse: each figure's model, tokens and cost, under the user."""
    return trace(
        "describe-figures",
        user_id=str(job.user_id),
        metadata={
            "document_id": str(job.document_id),
            "version": str(job.document_version),
            "job_id": str(job.id),
        },
        input={"figures": [{"page": f["page"], "caption": f.get("caption")} for f in figures]},
    )


def _reading_figures(
    run: Run, settings: Settings, content: Content, path: Path | None
) -> FigureReader:
    """Has figures described in the background, for a phase with other work."""
    import pymupdf

    # A drawing without a caption may be a ruled table, which is known only
    # after the tables are read. It goes last, so its description is not wasted.
    figures = sorted(
        content.figures, key=lambda f: not (f.get("number") or f.get("kind") == "image")
    )[:FIGURES_AHEAD]
    images: list[bytes] = []
    if figures and path:
        with pymupdf.open(path) as doc:  # here: PyMuPDF is not for several threads
            images = [crop(doc[figure["page"] - 1], figure["box"]) for figure in figures]
    return FigureReader(
        list(zip(figures, images, strict=False)),
        lambda image: analyze_figure(image, settings, wait=False),
        lambda: _trace_figures(run.job, figures),
    )


def _add_figures(
    run: Run,
    artifacts: Artifacts,
    content: Content,
    readings: list[tuple[dict[str, Any], FigureAnalysis | None]],
) -> Content:
    """Save what the background thread read as chunks, still to be published."""
    if not readings:
        return content
    title = content.title or Path(run.job.source_ref).stem
    chunks = [figure_chunk(figure, analysis, title) for figure, analysis in readings if analysis]
    done = [figure for figure, _ in readings]
    warnings = list(content.warnings)
    if len(chunks) < len(readings) and NOT_DESCRIBED not in warnings:
        warnings.append(NOT_DESCRIBED)
    with run.stage(Stage.CHUNKING):
        _number(chunks, start=_next_index(content))
        run.ensure_owned()
        with run.provider("storage"):
            artifacts.update_content(
                content,
                chunks=content.chunks + chunks,
                warnings=warnings,
                figures=[figure for figure in content.figures if figure not in done],
            )
    return _reload(run, artifacts)


def _describe_figures(
    run: Run, settings: Settings, artifacts: Artifacts, content: Content, path: Path
) -> Content:
    import pymupdf

    batch, rest = content.figures[:FIGURE_BATCH], content.figures[FIGURE_BATCH:]
    title = content.title or Path(run.job.source_ref).stem
    chunks: list[Document] = []
    failed = False
    with (
        run.stage(Stage.DESCRIBING),
        pymupdf.open(path) as doc,
        _trace_figures(run.job, batch) as traced,
    ):
        with run.provider("storage"):
            indexed = artifacts.load_indexed()
        _report(run, content, indexed)
        for figure in batch:
            run.ensure_owned()
            image = crop(doc[figure["page"] - 1], figure["box"])
            try:
                with run.provider("vision"):
                    analysis = analyze_figure(image, settings)
            except ValueError as exc:  # an unreadable reply: skip this figure only
                logger.warning("A figure was not described (%s)", type(exc).__name__)
                failed = True
                continue
            except Exception as exc:
                error = classify(exc, "vision")
                if error.transient and not _last_try(run):
                    raise  # busy or down: try again later, from this figure
                logger.warning("A figure was not described (%s)", type(exc).__name__)
                failed = True
                if error.transient:
                    rest = []  # out of attempts: the text is what there is
                    break
                continue
            chunks.append(figure_chunk(figure, analysis, title))
        traced.update(output={"described": len(chunks), "skipped": len(batch) - len(chunks)})
    with run.stage(Stage.CHUNKING):
        _number(chunks, start=_next_index(content))
        warnings = list(content.warnings)
        if failed and NOT_DESCRIBED not in warnings:
            warnings.append(NOT_DESCRIBED)
        run.ensure_owned()
        with run.provider("storage"):
            artifacts.update_content(
                content, chunks=content.chunks + chunks, warnings=warnings, figures=rest
            )
    return _reload(run, artifacts)


def _last_try(run: Run) -> bool:
    """Whether a failure now would end the job: then give up on the figures
    instead, and keep the rest of the document."""
    job = run.job
    failures = 1 + (job.stage_attempts if job.failed_stage == Stage.DESCRIBING else 0)
    return (
        job.attempt_count >= job.max_attempts
        or failures >= POLICIES[Stage.DESCRIBING].attempts
    )


# ── OCR: scanned pages and hard tables ────────────────────────────────────────


def recognise(run: Run, settings: Settings) -> Phase:
    """The ocr queue: Docling reads the image pages, then the tables PyMuPDF
    could not, PAGE_BATCH pages at a time, each batch published at once. Text
    uploads never wait behind this, because only ocr workers take these jobs."""
    store = make_asset_store(settings)
    artifacts = Artifacts(store, run.job)
    content = _reload(run, artifacts)
    _publish_pages(run, settings, store, artifacts, content)  # read before a stop
    if content.ocr_pages or content.docling_pages:
        with _workspace() as directory:
            path = _fetch(run, store, directory)
            with _reading_figures(run, settings, content, path) as reader:
                while content.ocr_pages or content.docling_pages:
                    read = _read_scans if content.ocr_pages else _read_hard_tables
                    content = read(run, artifacts, content, path, directory)
                    if not (content.ocr_pages or content.docling_pages):
                        reader.stop()
                    content = _add_figures(run, artifacts, content, reader.take())
                    _publish_pages(run, settings, store, artifacts, content)
    return _following(content)


def _read_scans(
    run: Run, artifacts: Artifacts, content: Content, path: Path, directory: str
) -> Content:
    """OCR the next PAGE_BATCH image pages and add them to the content."""
    job = run.job
    pages, rest = content.ocr_pages[:PAGE_BATCH], content.ocr_pages[PAGE_BATCH:]
    warnings = list(content.warnings)
    with run.stage(Stage.PARSING):
        _report(run, content, artifacts.load_indexed())
        try:
            read = ocr_pages(str(path), pages, directory)
        except Exception as exc:  # noqa: BLE001 - the pages with text stay searchable
            logger.warning("OCR failed (%s)", type(exc).__name__)
            texts, tables = {}, []
            warnings.append(f"Scanned pages {_span(pages)} could not be read.")
        else:
            texts, tables = read.text, read.tables
            warnings += [
                f"Page {page} contained no readable text." for page in pages if not texts.get(page)
            ]
    with run.stage(Stage.CHUNKING):
        title = content.title or Path(job.source_ref).stem
        chunks = split_pages(texts, title)
        for chunk in chunks:
            chunk.metadata["content_type"] = "text"
        chunks += [
            chunk for table in tables for chunk in table_chunks(docling_table(table), title)
        ]
        _number(chunks, start=_next_index(content))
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
            artifacts.update_content(
                content,
                chunks=content.chunks + chunks,
                elements=content.elements + elements,
                warnings=warnings,
                ocr_pages=rest,
            )
    return _reload(run, artifacts)


def _read_hard_tables(
    run: Run, artifacts: Artifacts, content: Content, path: Path, directory: str
) -> Content:
    """Docling reads the tables of the next PAGE_BATCH text pages."""
    pages, rest = content.docling_pages[:PAGE_BATCH], content.docling_pages[PAGE_BATCH:]
    warnings = list(content.warnings)
    with run.stage(Stage.PARSING):
        _report(run, content, artifacts.load_indexed())
        try:
            tables = ocr_pages(str(path), pages, directory).tables
        except Exception as exc:  # noqa: BLE001 - their text is searchable already
            logger.warning("Docling tables failed (%s)", type(exc).__name__)
            tables = []
            warnings.append(
                f"Tables on pages {_span(pages)} could not be read as tables; "
                "their text is still searchable."
            )
    with run.stage(Stage.CHUNKING):
        title = content.title or Path(run.job.source_ref).stem
        chunks = [
            chunk for table in tables for chunk in table_chunks(docling_table(table), title)
        ]
        _number(chunks, start=_next_index(content))
        run.ensure_owned()
        with run.provider("storage"):
            artifacts.update_content(
                content, chunks=content.chunks + chunks, warnings=warnings, docling_pages=rest
            )
    return _reload(run, artifacts)


def _span(pages: list[int]) -> str:
    return f"{pages[0]}" if len(pages) == 1 else f"{pages[0]} to {pages[-1]}"


# ── Publishing batches ────────────────────────────────────────────────────────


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


def status(content: Content, indexed: Indexed) -> dict[str, Any]:
    """What is ready and what each page still waits for: the job's ``parts``.

    ``waiting`` maps a page to the kinds of work left on it: "text", "scan"
    (OCR), "tables" and "figure" (one entry per figure)."""
    waiting: dict[int, list[str]] = defaultdict(list)
    ready: Counter[str] = Counter()
    for chunk in content.chunks:
        kind = chunk.metadata.get("content_type") or "text"
        if chunk.metadata["chunk_index"] in indexed.done:
            ready[kind] += 1
        elif kind == "text":
            waiting[_unit(chunk)].append("text")
        else:
            waiting[_unit(chunk)].append("table" if kind == "table" else "figure")
    for element in content.elements:
        if element.element_id not in indexed.done_elements:
            waiting[element.page_number].append("text")
    for page in content.ocr_pages:
        waiting[page].append("scan")
    for page in {*content.table_pages, *content.docling_pages}:
        waiting[page].append("tables")
    for figure in content.figures:
        waiting[figure["page"]].append("figure")
    pages = (
        _units(content) | set(content.ocr_pages) | set(content.table_pages)
        | set(content.docling_pages)
    )
    text_left = {page for page, kinds in waiting.items() if {"text", "scan"} & set(kinds)}
    return {
        "pages": len(pages),
        "text_ready": len(pages - text_left),
        "ready": {kind: ready[kind] for kind in ("table", "chart", "image") if ready[kind]},
        "waiting": {
            str(page): sorted(set(kinds) - {"figure"}) + ["figure"] * kinds.count("figure")
            for page, kinds in sorted(waiting.items())
        },
    }


def _report(run: Run, content: Content, indexed: Indexed) -> None:
    parts = status(content, indexed)
    run.report(parts, parts["text_ready"], parts["pages"])


def _publish_pages(
    run: Run, settings: Settings, store: AssetStore, artifacts: Artifacts, content: Content
) -> None:
    """Embed, scan and store every chunk and element not yet done, PAGE_BATCH
    pages at a time. Questions can use a new document from its first stored
    batch on."""
    with run.provider("storage"):
        indexed = artifacts.load_indexed()
    chunks_left = [
        chunk for chunk in content.chunks if chunk.metadata["chunk_index"] not in indexed.done
    ]
    elements_left = [
        element for element in content.elements
        if element.element_id not in indexed.done_elements
    ]
    pending = sorted(
        {_unit(chunk) for chunk in chunks_left}
        | {element.page_number for element in elements_left}
    )
    if not pending:
        _report(run, content, indexed)
        return
    job = run.job
    user, version = str(job.user_id), index_id(job.document_id, job.document_version)
    title = content.title or Path(job.source_ref).stem
    if not indexed.done and not indexed.done_elements:
        # A fresh start: remove what an attempt left without a record of it.
        run.ensure_owned()
        with run.provider("qdrant"):
            vector_store.delete_document(user, version)
    with run.provider("storage"):
        vectors = artifacts.load_vectors()
    for start in range(0, len(pending), PAGE_BATCH):
        pages = set(pending[start : start + PAGE_BATCH])
        chunks = [chunk for chunk in chunks_left if _unit(chunk) in pages]
        elements = [element for element in elements_left if element.page_number in pages]
        with run.stage(Stage.EMBEDDING):
            _report(run, content, indexed)
            safe, safe_elements = _embed_and_scan(
                run, settings, store, artifacts, vectors, chunks, elements, bool(content.chunks)
            )
        with run.stage(Stage.INDEXING):
            _report(run, content, indexed)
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
            indexed.done |= {chunk.metadata["chunk_index"] for chunk in chunks}
            indexed.done_elements |= {element.element_id for element in elements}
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
            _report(run, content, indexed)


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
    """Check that everything is stored, then make the version complete."""
    job, store = run.job, make_asset_store(settings)
    artifacts = Artifacts(store, job)
    with run.provider("storage"):
        content = artifacts.load_content()
        indexed = artifacts.load_indexed()
    if (
        content is None
        or content.ocr_pages
        or content.table_pages
        or content.docling_pages
        or content.figures
        or any(chunk.metadata["chunk_index"] not in indexed.done for chunk in content.chunks)
        or any(element.element_id not in indexed.done_elements for element in content.elements)
    ):
        raise CheckpointMissingError
    user, version = str(job.user_id), index_id(job.document_id, job.document_version)

    with run.stage(Stage.FINALIZING):
        _report(run, content, indexed)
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
                artifacts.save_indexed(Indexed())  # store everything again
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
