"""HTTP API for the Next.js frontend.

Run with:  uvicorn backend.api:app --port 8000

Every route except /api/config and /api/health needs a Supabase access token.
Adding a document only saves it and queues a job; backend/worker.py does the
slow parsing and indexing, so no request waits for it.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Iterator
from datetime import datetime
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend import services
from backend.audio.transcription import TranscriptionError, transcribe_audio
from backend.auth import current_user
from backend.config import (
    ConfigurationError,
    ServerSettings,
    Settings,
    load_server_settings,
    load_settings,
)
from backend.db import Document, SourceType, Status, get_session_factory
from backend.documents import (
    DocumentNotFoundError,
    Documents,
    LimitReachedError,
    NewDocument,
)
from backend.ingestion.upload_storage import CONTENT_TYPES, delete_upload, save_upload
from backend.ingestion.validators import (
    ValidationError,
    parse_url_list,
    sanitize_filename,
    validate_upload,
)

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 4_000
MAX_HISTORY_MESSAGES = 50
# Other requests are small; only a file or a recording may use the full size.
BODY_OVERHEAD_BYTES = 1024 * 1024
UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later."


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def get_server_settings() -> ServerSettings:
    return load_server_settings()


@lru_cache(maxsize=1)
def get_documents() -> Documents:
    return Documents(get_session_factory())


@lru_cache(maxsize=1)
def get_graph():
    from backend.rag_graph import build_graph

    return build_graph()


def send_job(name: Literal["ingest", "erase"], document_id: uuid.UUID) -> None:
    from backend import worker

    worker.send(getattr(worker, name), document_id)


class BodyLimit:
    """Stops reading a request that is too large. FastAPI reads a body before it
    checks who sent it, so without this anyone could fill the disk."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        received = 0

        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > BODY_OVERHEAD_BYTES:  # settings are only needed for large bodies
                settings = get_settings()
                largest = max(settings.max_file_size_bytes, settings.max_audio_size_bytes)
                if received > largest + BODY_OVERHEAD_BYTES:
                    raise HTTPException(413, "The request is too large.")
            return message

        await self.app(scope, limited, send)


app = FastAPI(title="Papeer API", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(BodyLimit)

User = Annotated[uuid.UUID, Depends(current_user)]


# ── Schemas ───────────────────────────────────────────────────────────────────


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    source_type: SourceType
    status: Status
    error_message: str | None
    warnings: list[str]
    created_at: datetime


class AddedOut(BaseModel):
    document: DocumentOut
    created: bool  # False when the user already had this document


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


class BtwIn(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


# ── Public ────────────────────────────────────────────────────────────────────


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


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


# ── Documents ─────────────────────────────────────────────────────────────────


def _add(user: uuid.UUID, new: NewDocument) -> tuple[Document, bool]:
    limits = get_server_settings()
    document, created = get_documents().create(
        user, new, limits.max_documents_per_user, limits.max_active_jobs_per_user
    )
    if created:
        send_job("ingest", document.id)
    return document, created


def _added(document: Document, created: bool) -> AddedOut:
    return AddedOut(document=DocumentOut.model_validate(document), created=created)


@app.get("/api/documents")
def list_documents(user: User) -> list[DocumentOut]:
    return [DocumentOut.model_validate(item) for item in get_documents().list(user)]


@app.post("/api/documents/files", status_code=202)
def add_file(user: User, file: Annotated[UploadFile, File()]) -> AddedOut:
    """Store one file and queue it for processing."""
    settings = get_settings()
    data = file.file.read(settings.max_file_size_bytes + 1)
    validate_upload(file.filename or "", data, settings)
    name = sanitize_filename(file.filename or "")
    path = PurePosixPath(name)
    if path.suffix.lower() not in CONTENT_TYPES:
        raise ValidationError("Only PDF, text, and Markdown files are supported.")
    fingerprint = hashlib.sha256(data).hexdigest()
    if existing := get_documents().find(user, fingerprint):
        return _added(existing, False)

    document_id = uuid.uuid4()
    key = save_upload(data, user, document_id, name, settings)
    created = False
    try:
        document, created = _add(
            user,
            NewDocument(SourceType.UPLOAD, name, fingerprint, path.stem, key, document_id),
        )
    finally:
        if not created:  # a limit was reached, or the same file arrived twice
            delete_upload(key, settings)
    return _added(document, created)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@app.post("/api/documents/urls", status_code=202)
def add_urls(body: UrlsIn, user: User) -> list[AddedOut]:
    urls = parse_url_list(body.text, get_settings())
    if not urls:
        raise ValidationError("Enter at least one URL.")
    if bad := next((url for url in urls if not url.startswith("https://")), None):
        raise ValidationError(f"Only public HTTPS URLs are allowed: {bad[:60]}")
    # The worker checks where each host really points, right before fetching.
    return [
        _added(*_add(user, NewDocument(SourceType.URL, url, _digest(url), url))) for url in urls
    ]


@app.post("/api/documents/arxiv", status_code=202)
def add_arxiv(body: ArxivIn, user: User) -> AddedOut:
    query = " ".join(body.query.split())
    if not query:
        raise ValidationError("Enter a paper title or ArXiv ID.")
    fingerprint = _digest(f"arxiv:{query.lower()}")
    return _added(
        *_add(user, NewDocument(SourceType.ARXIV, query, fingerprint, f"arXiv: {query}"))
    )


@app.post("/api/documents/{document_id}/retry", status_code=202)
def retry_document(document_id: uuid.UUID, user: User) -> DocumentOut:
    document = get_documents().retry(
        user, document_id, get_server_settings().max_active_jobs_per_user
    )
    if document.status == Status.QUEUED:
        send_job("ingest", document.id)
    return DocumentOut.model_validate(document)


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_one(document_id: uuid.UUID, user: User) -> None:
    for item in get_documents().mark_deleting(user, document_id):
        send_job("erase", item)


@app.delete("/api/documents")
def delete_all(user: User) -> dict:
    ids = get_documents().mark_deleting(user)
    for item in ids:
        send_job("erase", item)
    return {"deleted": len(ids)}


# ── Questions ─────────────────────────────────────────────────────────────────


@app.post("/api/chat")
def chat(body: ChatIn, user: User) -> dict:
    ready = get_documents().ready_titles(user)
    history = [item.model_dump() for item in body.history]
    answer = services.answer_question(
        get_graph(), body.message.strip(), history, str(user), ready
    )
    return {"answer": answer, "error": answer == services.CHAT_ERROR}


@app.post("/api/btw")
def btw(body: BtwIn, _user: User) -> StreamingResponse:
    get_settings()
    from backend.btw_handler import handle_btw

    def stream() -> Iterator[str]:
        try:
            yield from handle_btw(body.query.strip())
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
    _user: User,
    audio: Annotated[UploadFile, File()],
    accuracy: Annotated[bool, Form()] = False,
) -> dict:
    settings = get_settings()
    if not settings.enable_audio_input:
        raise HTTPException(status_code=404, detail="Audio input is disabled.")
    data = await audio.read(settings.max_audio_size_bytes + 1)
    try:
        transcript = await asyncio.to_thread(
            transcribe_audio,
            data,
            audio.filename or "recording.webm",
            audio.content_type,
            settings,
            accuracy,
        )
    except (TranscriptionError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"text": transcript.text}


# ── Errors ────────────────────────────────────────────────────────────────────


@app.exception_handler(ValidationError)
async def invalid(_request: Request, exc: ValidationError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(LimitReachedError)
async def limit_reached(_request: Request, exc: LimitReachedError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=429)


@app.exception_handler(DocumentNotFoundError)
async def not_found(_request: Request, _exc: DocumentNotFoundError) -> JSONResponse:
    return JSONResponse({"detail": "Document not found."}, status_code=404)


@app.exception_handler(ConfigurationError)
async def misconfigured(_request: Request, exc: ConfigurationError) -> JSONResponse:
    # Configuration details go only to server logs, never to the client.
    logger.error("Papeer configuration is invalid: %s", exc)
    return JSONResponse({"detail": UNAVAILABLE}, status_code=503)


@app.exception_handler(Exception)
async def unhandled(_request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled API error", exc_info=exc)
    return JSONResponse({"detail": UNAVAILABLE}, status_code=500)
