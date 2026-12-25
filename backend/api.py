"""HTTP API for the Next.js frontend.

Run with:  uvicorn backend.api:app --port 8000

Every route except /api/config, /api/health* and /api/metrics needs a Supabase
access token. Adding a document only saves it and its job; the slow work
happens in backend/worker.py. See docs/JOBS.md.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field
from sqlalchemy.exc import ProgrammingError

from backend import arxiv_papers, providers, services, vector_store
from backend.api_http import RequestContext, add_error_handlers
from backend.audio.transcription import TranscriptionError, transcribe_audio
from backend.auth import current_admin, current_user
from backend.config import (
    ServerSettings,
    Settings,
    load_server_settings,
    load_settings,
)
from backend.db import Job, SourceType, Stage, Status, get_session_factory, index_id
from backend.ingestion.asset_store import is_missing
from backend.ingestion.pipeline import make_asset_store
from backend.ingestion.validators import (
    ValidationError,
    detect_document_kind,
    parse_url_list,
    sanitize_filename,
)
from backend.jobs.pipeline import ARXIV_PREFIX
from backend.jobs.store import Item, JobStore, NewSource, RequestKey
from backend.observability import configure, current_correlation_id
from backend.tracing import trace

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 4_000
MAX_HISTORY_MESSAGES = 50
CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def get_server_settings() -> ServerSettings:
    return load_server_settings()


@lru_cache(maxsize=1)
def get_store() -> JobStore:
    return JobStore(get_session_factory(), get_server_settings())


@lru_cache(maxsize=1)
def get_graph():
    from backend.rag_graph import build_graph

    return build_graph()


def _largest_file() -> int:
    settings = get_settings()
    return max(settings.max_file_size_bytes, settings.max_audio_size_bytes)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Load the models every question uses (Prompt Guard, embeddings, reranker)
    # once, beside start-up, so no question waits for them. A question that
    # comes first waits for the same load instead of starting a second one.
    try:
        settings = get_settings()
    except Exception:  # noqa: BLE001 - routes report missing configuration
        settings = None
    if settings is not None:
        from backend.guardrails import warm_up
        from backend.retrieval.warm_up import warm_up_models

        for name, target in (
            ("prompt-guard-warm-up", warm_up),
            ("retrieval-models-warm-up", warm_up_models),
        ):
            threading.Thread(
                target=target, args=(settings,), name=name, daemon=True
            ).start()
    yield


configure("api")
app = FastAPI(
    title="Papeer API",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=_lifespan,
)
app.add_middleware(RequestContext, largest_file=_largest_file)
add_error_handlers(app)

User = Annotated[uuid.UUID, Depends(current_user)]
Admin = Annotated[uuid.UUID, Depends(current_admin)]
IdempotencyKey = Annotated[
    str | None, Header(alias="Idempotency-Key", min_length=8, max_length=128)
]


# ── Schemas ───────────────────────────────────────────────────────────────────


class ProgressOut(BaseModel):
    """Real units of the current stage: chunks, or pages being scanned."""

    done: int
    total: int


class PartsOut(BaseModel):
    """What is ready, and what each page still waits for."""

    pages: int  # pages, or parts of a text without pages
    text_ready: int  # pages whose text questions can use
    ready: dict[str, int]  # tables, charts and images stored, by type
    waiting: dict[str, list[str]]  # page: "text", "scan", "tables", one "figure" each


class JobOut(BaseModel):
    job_id: uuid.UUID
    document_id: uuid.UUID
    document_version: int
    status: Status
    current_stage: Stage | None
    progress: ProgressOut | None
    parts: PartsOut | None = None
    attempt_count: int
    max_attempts: int
    error_code: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    next_retry_at: datetime | None

    @classmethod
    def of(cls, job: Job) -> JobOut:
        values = {name: getattr(job, name, None) for name in cls.model_fields}
        counted = job.status == Status.PROCESSING and job.progress_total is not None
        values |= {
            "job_id": job.id,
            "current_stage": job.stage,
            "progress": ProgressOut(done=job.progress_done or 0, total=job.progress_total)
            if counted
            else None,
            "parts": job.parts or None,
        }
        return cls(**values)


class AdminJobOut(JobOut):
    user_id: uuid.UUID
    worker_id: str | None
    heartbeat_at: datetime | None
    correlation_id: str
    failed_stage: Stage | None
    manual_retries: int


class DocumentOut(BaseModel):
    document_id: uuid.UUID
    title: str
    source_type: SourceType
    version: int  # the latest one, which the job belongs to
    searchable_version: int | None  # the one questions use
    warnings: list[str]
    created_at: datetime
    job: JobOut

    @classmethod
    def of(cls, item: Item) -> DocumentOut:
        document = item.document
        return cls(
            document_id=document.id,
            title=document.title,
            source_type=document.source_type,
            version=document.latest_version,
            searchable_version=document.active_version,
            warnings=item.job.warnings,
            created_at=document.created_at,
            job=JobOut.of(item.job),
        )


class AddedOut(BaseModel):
    document_id: uuid.UUID
    job_id: uuid.UUID
    title: str
    status: Status
    created: bool  # False when this request or content was already known

    @classmethod
    def of(cls, item: Item, created: bool) -> AddedOut:
        return cls(
            document_id=item.document.id,
            job_id=item.job.id,
            title=item.document.title,
            status=item.job.status,
            created=created,
        )


class UrlsIn(BaseModel):
    text: str = Field(max_length=20_000)


class ArxivIn(BaseModel):
    query: str = Field(max_length=500)


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=50_000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    history: list[HistoryItem] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)
    conversation_id: uuid.UUID | None = None  # groups traces; grants nothing


class BtwIn(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    conversation_id: uuid.UUID | None = None


# ── Public ────────────────────────────────────────────────────────────────────


@app.get("/api/health")
@app.get("/api/health/live")
def live() -> dict:
    """The process works. Ignores every other service on purpose: restarting
    the API does not repair a database."""
    return {"status": "ok"}


@app.get("/api/health/ready")
def ready() -> JSONResponse:
    """Whether requests can be served. Redis is reported but not required:
    uploads are accepted without it and processed later."""
    checks = {}
    for name, check in (
        ("database", lambda: get_store().ping()),
        ("redis", lambda: providers.get_redis().ping()),
    ):
        try:
            check()
            checks[name] = "ok"
        except ProgrammingError:
            logger.error("Database tables are missing or old. Run: uv run alembic upgrade head")
            checks[name] = "tables missing"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Check of %s failed (%s)", name, type(exc).__name__)
            checks[name] = "unavailable"
    return JSONResponse(checks, status_code=200 if checks["database"] == "ok" else 503)


@app.get("/api/config")
def config() -> dict:
    """What the page needs before sign-in. Contains no secrets."""
    settings, server = get_settings(), get_server_settings()
    return {
        "supabase_url": server.supabase_url,
        "supabase_publishable_key": server.supabase_publishable_key,
        "enable_audio_input": settings.enable_audio_input,
        "max_file_size_mb": settings.max_file_size_mb,
        "max_audio_size_mb": settings.max_audio_size_mb,
        "max_urls_per_request": settings.max_urls_per_request,
    }


@app.get("/api/metrics")
def metrics(authorization: Annotated[str, Header()] = "") -> PlainTextResponse:
    """For Prometheus, with METRICS_TOKEN as its bearer token."""
    from backend.metrics import render

    token = get_server_settings().metrics_token
    if not token or not hmac.compare_digest(
        authorization.encode(), f"Bearer {token}".encode()
    ):
        raise HTTPException(404, "Not found.")
    return PlainTextResponse(render(get_session_factory()))


# ── Adding documents ──────────────────────────────────────────────────────────


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _submit(
    user: uuid.UUID,
    new: NewSource,
    document_id: uuid.UUID | None = None,
    request: RequestKey | None = None,
) -> AddedOut:
    item, created = get_store().submit(
        user, new, current_correlation_id(), document_id, request
    )
    if created:
        logger.info(
            "Job created",
            extra={
                "job_id": str(item.job.id),
                "document_id": str(item.document.id),
                "tenant_id": str(user),
            },
        )
        providers.wake_dispatcher()
    return AddedOut.of(item, created)


def _add_file(
    user: uuid.UUID, file: UploadFile, key: str | None, document_id: uuid.UUID | None
) -> AddedOut:
    settings, store, upload = get_settings(), get_store(), file.file
    name = sanitize_filename(file.filename or "")
    path = PurePosixPath(name)
    suffix = path.suffix.lower()
    if suffix not in CONTENT_TYPES:
        raise ValidationError("Only PDF, text, and Markdown files are supported.")
    size = upload.seek(0, os.SEEK_END)
    if not size:
        raise ValidationError("The uploaded file is empty.")
    if size > settings.max_file_size_bytes:
        raise HTTPException(413, f"Files must be {settings.max_file_size_mb} MB or smaller.")
    upload.seek(0)
    kind = detect_document_kind(name, upload.read(4096))  # the content, not the name
    if (kind == "pdf") != (suffix == ".pdf"):
        raise ValidationError("The file's content does not match its name.")
    upload.seek(0)
    fingerprint = hashlib.file_digest(upload, "sha256").hexdigest()

    request = None
    if key:
        request = RequestKey(key, _digest(f"{document_id}|{name}|{fingerprint}"))
        if known := store.find_request(user, request):
            return AddedOut.of(known, False)
    file_key = None
    if store.find_source(user, fingerprint, document_id) is None:
        file_key = f"uploads/{user}/{uuid.uuid4()}{suffix}"
        # First the record, then the file: the dispatcher removes files whose
        # document was never committed.
        store.record_file(file_key, user)
        upload.seek(0)
        try:
            make_asset_store(settings).put_file(upload, file_key, CONTENT_TYPES[suffix])
        except Exception as exc:  # noqa: BLE001
            logger.warning("File storage failed (%s)", type(exc).__name__)
            raise HTTPException(
                503, "The file could not be stored. Please try again."
            ) from None
    new = NewSource(SourceType.UPLOAD, name, fingerprint, path.stem, file_key, size)
    return _submit(user, new, document_id, request)


@app.post("/api/documents", status_code=202)
def add_document(
    user: User, file: Annotated[UploadFile, File()], key: IdempotencyKey = None
) -> AddedOut:
    """Store one file and its job. Processing happens in the background."""
    return _add_file(user, file, key, None)


@app.post("/api/documents/{document_id}/versions", status_code=202)
def add_version(
    document_id: uuid.UUID,
    user: User,
    file: Annotated[UploadFile, File()],
    key: IdempotencyKey = None,
) -> AddedOut:
    """Replace a document. The old version stays searchable until this is ready."""
    if get_store().get_document(user, document_id).document.source_type != SourceType.UPLOAD:
        raise HTTPException(409, "Only uploaded files can be replaced.")
    return _add_file(user, file, key, document_id)


@app.post("/api/documents/urls", status_code=202)
def add_urls(body: UrlsIn, user: User) -> list[AddedOut]:
    urls = parse_url_list(body.text, get_settings())
    if not urls:
        raise ValidationError("Enter at least one URL.")
    if bad := next((url for url in urls if not url.startswith("https://")), None):
        raise ValidationError(f"Only public HTTPS URLs are allowed: {bad[:60]}")
    # The worker checks where each host really points, right before fetching.
    return [_submit(user, NewSource(SourceType.URL, url, _digest(url), url)) for url in urls]


@app.post("/api/documents/arxiv", status_code=202)
def add_arxiv(body: ArxivIn, user: User) -> AddedOut:
    query = " ".join(body.query.split())
    if not query:
        raise ValidationError("Enter a paper title or ArXiv ID.")
    source = f"{ARXIV_PREFIX}{query}"
    return _submit(
        user, NewSource(SourceType.ARXIV, source, _digest(source.lower()), f"arXiv: {query}")
    )


# ── Documents and jobs ────────────────────────────────────────────────────────


@app.get("/api/documents")
def list_documents(user: User) -> list[DocumentOut]:
    return [DocumentOut.of(item) for item in get_store().list(user)]


@app.get("/api/documents/{document_id}/status")
def document_status(document_id: uuid.UUID, user: User) -> DocumentOut:
    return DocumentOut.of(get_store().get_document(user, document_id))


class ChunkOut(BaseModel):
    index: int | None
    page: int | None  # 1-based; none for web pages and text files
    text: str
    type: str = "text"  # text, table, chart or image
    box: list[float] | None = None  # [left, top, right, bottom] in PDF points
    section: str | None = None  # the heading it is under


class ChunksOut(BaseModel):
    document_id: uuid.UUID
    version: int
    title: str
    chunks: list[ChunkOut]


@app.get("/api/documents/{document_id}/chunks")
def document_chunks(document_id: uuid.UUID, user: User) -> ChunksOut:
    """The pieces the document was split into for search, with their pages:
    exactly what questions search, for the version questions use."""
    document = get_store().get_document(user, document_id).document
    version = document.active_version
    if version is None:
        raise HTTPException(409, "This document is not ready yet.")
    try:
        chunks = vector_store.list_chunks(str(user), index_id(document.id, version))
    except Exception as exc:  # noqa: BLE001 - Qdrant errors vary by transport
        logger.warning("Chunk listing failed (%s)", type(exc).__name__)
        raise HTTPException(503, "The chunks could not be loaded. Please try again.") from None
    return ChunksOut(
        document_id=document.id,
        version=version,
        title=document.title,
        chunks=[ChunkOut(**chunk) for chunk in chunks],
    )


def _delete(user: uuid.UUID, document_id: uuid.UUID | None) -> dict:
    count = get_store().delete_documents(user, current_correlation_id(), document_id)
    providers.wake_dispatcher()
    return {"deleted": count}


@app.delete("/api/documents/{document_id}", status_code=202)
def delete_document(document_id: uuid.UUID, user: User) -> dict:
    """Hidden at once; its data is erased in the background."""
    return _delete(user, document_id)


@app.delete("/api/documents", status_code=202)
def delete_all_documents(user: User) -> dict:
    return _delete(user, None)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: uuid.UUID, user: User) -> JobOut:
    return JobOut.of(get_store().get_job(user, job_id))


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: uuid.UUID, user: User) -> JobOut:
    job = get_store().cancel(user, job_id)
    providers.wake_dispatcher()
    return JobOut.of(job)


@app.post("/api/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: uuid.UUID, user: User) -> JobOut:
    job = get_store().retry(user, job_id, f"user:{user}")
    providers.wake_dispatcher()
    return JobOut.of(job)


# ── Sources of answers ────────────────────────────────────────────────────────
# An answer names each source's document as "<document id>:<version>", the
# version that was searched. The side panel asks here what it can show.

# Not kept in shared caches, and never sniffed into another type.
_FILE_HEADERS = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
# Text files are shown as plain text; Markdown is not rendered as HTML.
_PREVIEW_TYPES = {".pdf": "application/pdf"}


class SourceOut(BaseModel):
    document_id: uuid.UUID
    version: int
    title: str
    source_type: SourceType
    media_type: str | None  # of file_url
    file_url: str | None  # the original file, for an inline preview
    web_url: str | None  # a web page added by link
    arxiv_id: str | None


def _preview_type(name: str) -> str:
    suffix = PurePosixPath(name).suffix.lower()
    return _PREVIEW_TYPES.get(suffix, "text/plain; charset=utf-8")


def _arxiv_error(exc: Exception) -> HTTPException:
    if isinstance(exc, arxiv_papers.PaperNotFoundError):
        return HTTPException(404, "ArXiv has no paper with this id.")
    return HTTPException(502, "ArXiv could not be reached. Please try again.")


@app.get("/api/documents/{document_id}/versions/{version}/source")
def document_source(document_id: uuid.UUID, version: int, user: User) -> SourceOut:
    """What an answer's source is, and where its original can be seen."""
    item = get_store().get_version(user, document_id, version)
    document, job = item.document, item.job
    base = f"/api/documents/{document.id}/versions/{version}"
    file_url = media_type = web_url = arxiv_id = None
    if document.source_type == SourceType.UPLOAD and job.file_key:
        file_url, media_type = f"{base}/file", _preview_type(job.source_ref)
    elif document.source_type == SourceType.URL:
        web_url = job.source_ref if job.source_ref.startswith("https://") else None
    elif document.source_type == SourceType.ARXIV:
        try:
            arxiv_id = arxiv_papers.resolve(job.source_ref.removeprefix(ARXIV_PREFIX))
        except (arxiv_papers.PaperNotFoundError, arxiv_papers.ArxivUnavailableError):
            arxiv_id = None  # the panel still shows the passage
        if arxiv_id:
            file_url, media_type = f"/api/arxiv/{arxiv_id}/pdf", "application/pdf"
    return SourceOut(
        document_id=document.id,
        version=version,
        title=document.title,
        source_type=document.source_type,
        media_type=media_type,
        file_url=file_url,
        web_url=web_url,
        arxiv_id=arxiv_id,
    )


@app.get("/api/documents/{document_id}/versions/{version}/file")
def document_file(document_id: uuid.UUID, version: int, user: User) -> Response:
    """The uploaded file itself, to preview beside an answer."""
    job = get_store().get_version(user, document_id, version).job
    if not job.file_key:
        raise HTTPException(404, "This source has no uploaded file.")
    try:
        data = make_asset_store(get_settings()).get(job.file_key)
    except Exception as exc:  # noqa: BLE001
        if is_missing(exc):
            raise HTTPException(404, "The original file is no longer available.") from None
        logger.warning("File read failed (%s)", type(exc).__name__)
        raise HTTPException(503, "The file could not be read. Please try again.") from None
    return Response(data, media_type=_preview_type(job.source_ref), headers=_FILE_HEADERS)


MAX_BOXES = 30


def _boxes(value: str | None) -> list[list[float]]:
    """ "l,t,r,b;l,t,r,b" in PDF points, as the sources of an answer give them."""
    if not value:
        return []
    try:
        boxes = [[float(v) for v in part.split(",")] for part in value.split(";") if part]
    except ValueError:
        raise HTTPException(422, "boxes must be numbers.") from None
    if len(boxes) > MAX_BOXES or any(
        len(box) != 4 or box[2] <= box[0] or box[3] <= box[1] for box in boxes
    ):
        raise HTTPException(422, "boxes must be left,top,right,bottom, separated by ;.")
    return boxes


def _passage(page: int | None, boxes: str | None, quote: str | None) -> list:
    """The one passage an answer used, highlighted, or nothing."""
    from backend.ingestion.highlight import Mark

    if page is None:
        return []
    return [Mark(page, _boxes(boxes), quote=quote, focus=True, note="Passage used in the answer")]


def _highlighted(data: bytes, marks: list) -> Response:
    from backend.ingestion.highlight import highlight

    try:
        data = highlight(data, marks) if marks else data
    except Exception as exc:  # noqa: BLE001 - the plain PDF is still worth showing
        logger.warning("Highlighting failed (%s)", type(exc).__name__)
    return Response(data, media_type="application/pdf", headers=_FILE_HEADERS)


@app.get("/api/documents/{document_id}/versions/{version}/highlighted")
def document_highlighted(
    document_id: uuid.UUID,
    version: int,
    user: User,
    page: int | None = Query(None, ge=1, description="with boxes or quote: one passage"),
    boxes: str | None = Query(None, max_length=2000),
    quote: str | None = Query(None, max_length=1600),
) -> Response:
    """The uploaded PDF with highlights the browser's viewer shows. With a
    page: the passage an answer used. Without: every chunk questions search,
    numbered as in the chunk list, coloured by type."""
    from backend.ingestion.highlight import chunk_marks

    job = get_store().get_version(user, document_id, version).job
    if not job.file_key or _preview_type(job.source_ref) != "application/pdf":
        raise HTTPException(404, "This source has no PDF to highlight.")
    marks = _passage(page, boxes, quote)
    try:
        data = make_asset_store(get_settings()).get(job.file_key)
        if page is None:
            marks = chunk_marks(vector_store.list_chunks(str(user), index_id(document_id, version)))
    except Exception as exc:  # noqa: BLE001
        if is_missing(exc):
            raise HTTPException(404, "The original file is no longer available.") from None
        logger.warning("Highlight source read failed (%s)", type(exc).__name__)
        raise HTTPException(503, "The file could not be read. Please try again.") from None
    return _highlighted(data, marks)


@app.get("/api/arxiv/{arxiv_id}")
def arxiv_paper(arxiv_id: str, _user: User) -> dict:
    """Title, authors, abstract and links of an ArXiv paper."""
    try:
        return arxiv_papers.paper_details(arxiv_papers.check_id(arxiv_id))
    except ValueError:
        raise ValidationError("That is not an ArXiv id.") from None
    except (arxiv_papers.PaperNotFoundError, arxiv_papers.ArxivUnavailableError) as exc:
        raise _arxiv_error(exc) from None


@app.get("/api/arxiv/{arxiv_id}/pdf")
def arxiv_pdf(
    arxiv_id: str,
    _user: User,
    page: int | None = Query(None, ge=1),
    quote: str | None = Query(None, max_length=1600),
) -> Response:
    """An ArXiv paper's PDF, through this server so it previews in the page;
    with a page and a quote, the passage an answer used is highlighted."""
    try:
        data = arxiv_papers.paper_pdf(
            arxiv_papers.check_id(arxiv_id), make_asset_store(get_settings())
        )
    except ValueError:
        raise ValidationError("That is not an ArXiv id.") from None
    except (arxiv_papers.PaperNotFoundError, arxiv_papers.ArxivUnavailableError) as exc:
        raise _arxiv_error(exc) from None
    return _highlighted(data, _passage(page, None, quote))


# ── Administration ────────────────────────────────────────────────────────────


@app.get("/api/admin/dead-letters")
def dead_letters(_admin: Admin) -> list[AdminJobOut]:
    return [AdminJobOut.of(job) for job in get_store().dead_letters()]


class EventOut(BaseModel):
    model_config = {"from_attributes": True}

    created_at: datetime
    actor: str
    action: str
    stage: Stage | None
    attempt: int | None
    duration_ms: int | None
    error_code: str | None
    detail: dict


@app.get("/api/admin/jobs/{job_id}/events")
def job_events(job_id: uuid.UUID, _admin: Admin) -> list[EventOut]:
    return [EventOut.model_validate(event) for event in get_store().events(job_id)]


@app.post("/api/admin/jobs/{job_id}/retry", status_code=202)
def admin_retry(job_id: uuid.UUID, admin: Admin) -> AdminJobOut:
    """Run a failed or dead-lettered job of any user again. Audited."""
    job = get_store().retry(None, job_id, f"admin:{admin}")
    providers.wake_dispatcher()
    return AdminJobOut.of(job)


# ── Questions ─────────────────────────────────────────────────────────────────


@app.post("/api/chat")
def chat(body: ChatIn, user: User) -> dict:
    searchable = get_store().searchable(user)
    history = [item.model_dump() for item in body.history]
    answer = services.ask(
        get_graph(),
        body.message.strip(),
        history,
        str(user),
        searchable,
        conversation_id=str(body.conversation_id) if body.conversation_id else None,
    )
    return {
        "answer": answer.text,
        "error": answer.text == services.CHAT_ERROR,
        "sources": answer.sources,
    }


@app.post("/api/btw")
def btw(body: BtwIn, user: User) -> StreamingResponse:
    get_settings()
    from backend.btw_handler import handle_btw

    conversation = str(body.conversation_id) if body.conversation_id else None

    def stream() -> Iterator[str]:
        try:
            yield from handle_btw(body.query.strip(), str(user), conversation)
        except Exception:
            logger.exception("Side-channel response failed")
            yield f"\n\n{services.CHAT_ERROR}"

    return StreamingResponse(
        stream(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/transcribe")
async def transcribe(
    user: User,
    audio: Annotated[UploadFile, File()],
    accuracy: Annotated[bool, Form()] = False,
) -> dict:
    settings = get_settings()
    if not settings.enable_audio_input:
        raise HTTPException(status_code=404, detail="Audio input is disabled.")
    data = await audio.read(settings.max_audio_size_bytes + 1)
    try:
        # The recording itself is not sent to Langfuse, only what was heard.
        with trace(
            "transcribe-question",
            user_id=str(user),
            metadata={"feature": "voice"},
            input={"audio_bytes": len(data), "mime_type": audio.content_type},
        ) as root:
            transcript = await asyncio.to_thread(
                transcribe_audio,
                data,
                audio.filename or "recording.webm",
                audio.content_type,
                settings,
                accuracy,
            )
            root.update(output=transcript.text)
    except (TranscriptionError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"text": transcript.text}
