"""HTTP API for the Next.js frontend.

Run with:  uvicorn backend.api:app --port 8000

Each browser gets an anonymous session id in an httpOnly cookie: the id is
never readable or settable by page JavaScript, and "Delete my documents"
rotates it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend import services
from backend.audio.transcription import TranscriptionError, transcribe_audio
from backend.config import ConfigurationError, Settings, load_settings
from backend.ingestion.validators import ValidationError

logger = logging.getLogger(__name__)

SESSION_COOKIE = "papeer_session"
SESSION_MAX_AGE = 24 * 60 * 60  # matches the 24-hour document retention
CLEANUP_INTERVAL_SECONDS = 60 * 60
MAX_QUESTION_CHARS = 4_000
MAX_HISTORY_MESSAGES = 50
UNAVAILABLE = "Papeer is temporarily unavailable. Please try again later."


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def get_graph():
    from backend.rag_graph import build_graph

    return build_graph()


def _settings_or_503() -> Settings:
    try:
        return get_settings()
    except ConfigurationError:
        # Configuration details go only to server logs, never to the client.
        logger.exception("Papeer configuration validation failed")
        raise HTTPException(status_code=503, detail=UNAVAILABLE) from None


async def _cleanup_loop() -> None:
    """Hourly retention cleanup."""
    while True:
        try:
            await asyncio.to_thread(services.cleanup_expired, get_settings())
        except Exception:
            # A failed cleanup must not stop the app or users deleting their data.
            logger.exception("Document expiry cleanup failed")
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_cleanup_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="Papeer API", lifespan=lifespan, docs_url=None, redoc_url=None)


# ── Session ───────────────────────────────────────────────────────────────────


def _valid_session_id(value: str | None) -> str | None:
    try:
        return str(uuid.UUID(value)) if value else None
    except ValueError:
        return None


def _set_session_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        session_id,
        max_age=SESSION_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=os.getenv("PAPEER_SECURE_COOKIES", "false").lower() == "true",
        path="/",
    )


def session_id(request: Request, response: Response) -> str:
    """The caller's anonymous session id, issuing a new one when missing."""
    existing = _valid_session_id(request.cookies.get(SESSION_COOKIE))
    if existing:
        return existing
    new_id = str(uuid.uuid4())
    _set_session_cookie(response, new_id)
    return new_id


# ── Schemas ───────────────────────────────────────────────────────────────────


class NoticeOut(BaseModel):
    level: Literal["success", "info", "warning", "error"]
    text: str


class NoticesOut(BaseModel):
    notices: list[NoticeOut]


def _notices(items: list[services.Notice]) -> NoticesOut:
    return NoticesOut(notices=[NoticeOut(**asdict(item)) for item in items])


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


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/api/config")
def config(response: Response, request: Request) -> dict:
    settings = _settings_or_503()
    session_id(request, response)  # issue the session cookie on first load
    return {
        "enable_audio_input": settings.enable_audio_input,
        "max_file_size_mb": settings.max_file_size_mb,
        "max_audio_size_mb": settings.max_audio_size_mb,
        "max_urls_per_request": settings.max_urls_per_request,
    }


@app.get("/api/documents")
def documents(sid: str = Depends(session_id)) -> dict:
    _settings_or_503()
    return {"titles": services.document_titles(sid)}


@dataclass
class UploadJob:
    """A file upload being parsed in the background.

    PDF parsing (Docling layout, tables, OCR) can take several minutes, longer
    than a proxied request may stay open, so the upload route returns a job id
    at once and the browser polls GET /api/documents/jobs/{id} for the result.
    """

    session_id: str
    done: bool = False
    notices: list[services.Notice] = field(default_factory=list)
    finished_at: float | None = None
    task: asyncio.Task | None = None


_upload_jobs: dict[str, UploadJob] = {}
FINISHED_JOB_TTL_SECONDS = 60 * 60
MAX_RUNNING_JOBS_PER_SESSION = 3


def _prune_upload_jobs() -> None:
    cutoff = time.monotonic() - FINISHED_JOB_TTL_SECONDS
    for job_id in [
        key
        for key, job in _upload_jobs.items()
        if job.finished_at is not None and job.finished_at < cutoff
    ]:
        del _upload_jobs[job_id]


async def _run_upload_job(
    job: UploadJob, files: list[tuple[str, bytes]], settings: Settings
) -> None:
    try:
        for name, data in files:
            job.notices += await asyncio.to_thread(
                services.add_uploaded_file, name, data, job.session_id, settings
            )
    except Exception:
        logger.exception("Upload job failed")
        job.notices.append(services.Notice("error", "Could not process the upload."))
    finally:
        job.done = True
        job.finished_at = time.monotonic()
        job.task = None


@app.post("/api/documents/files")
async def upload_files(
    files: list[UploadFile] = File(...), sid: str = Depends(session_id)
) -> dict:
    settings = _settings_or_503()
    _prune_upload_jobs()
    running = sum(1 for job in _upload_jobs.values() if job.session_id == sid and not job.done)
    if running >= MAX_RUNNING_JOBS_PER_SESSION:
        raise HTTPException(
            status_code=429,
            detail="Please wait for your current uploads to finish processing.",
        )
    job = UploadJob(session_id=sid)
    accepted: list[tuple[str, bytes]] = []
    for upload in files:
        name = upload.filename or "upload"
        # Read at most one byte past the limit so oversized files are cheap to reject.
        data = await upload.read(settings.max_file_size_bytes + 1)
        if len(data) > settings.max_file_size_bytes:
            job.notices.append(
                services.Notice(
                    "error",
                    f"Could not process {name}: files must be "
                    f"{settings.max_file_size_mb} MB or smaller.",
                )
            )
            continue
        accepted.append((name, data))
    job_id = str(uuid.uuid4())
    _upload_jobs[job_id] = job
    # Keep a reference so the task is not garbage-collected mid-run.
    job.task = asyncio.create_task(_run_upload_job(job, accepted, settings))
    return {"job_id": job_id}


@app.get("/api/documents/jobs/{job_id}")
def upload_job(job_id: str, sid: str = Depends(session_id)) -> dict:
    job = _upload_jobs.get(job_id)
    # Another session's job id is reported exactly like an unknown one.
    if job is None or job.session_id != sid:
        raise HTTPException(status_code=404, detail="Upload not found.")
    return {"done": job.done, **_notices(job.notices).model_dump()}


@app.post("/api/documents/urls", response_model=NoticesOut)
def load_urls(body: UrlsIn, sid: str = Depends(session_id)) -> NoticesOut:
    return _notices(services.load_urls(body.text, sid, _settings_or_503()))


@app.post("/api/documents/arxiv", response_model=NoticesOut)
def load_arxiv(body: ArxivIn, sid: str = Depends(session_id)) -> NoticesOut:
    _settings_or_503()
    return _notices(services.load_arxiv_paper(body.query, sid))


@app.delete("/api/documents")
def delete_documents(
    request: Request, response: Response, sid: str = Depends(session_id)
) -> dict:
    settings = _settings_or_503()
    try:
        services.delete_session(sid, settings)
    except Exception:
        logger.exception("Unable to delete session documents")
        raise HTTPException(
            status_code=502,
            detail="We could not delete your documents right now. Please try again.",
        ) from None
    # A fresh id prevents any late request from reusing deleted vectors.
    _set_session_cookie(response, str(uuid.uuid4()))
    return {"message": "Your uploaded documents were deleted."}


@app.post("/api/chat")
def chat(body: ChatIn, sid: str = Depends(session_id)) -> dict:
    _settings_or_503()
    history = [item.model_dump() for item in body.history]
    answer = services.answer_question(get_graph(), body.message.strip(), history, sid)
    return {"answer": answer, "error": answer == services.CHAT_ERROR}


def btw_response(query: str) -> StreamingResponse:
    from backend.btw_handler import handle_btw

    def stream() -> Iterator[str]:
        try:
            yield from handle_btw(query.strip())
        except Exception:
            logger.exception("Side-channel response failed")
            yield f"\n\n{services.CHAT_ERROR}"

    return StreamingResponse(
        stream(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.post("/api/btw")
def btw(body: BtwIn, _sid: str = Depends(session_id)) -> StreamingResponse:
    _settings_or_503()
    return btw_response(body.query)


async def transcribe_upload(audio: UploadFile, accuracy: bool, settings: Settings) -> dict:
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


@app.post("/api/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    accuracy: bool = Form(False),
    _sid: str = Depends(session_id),
) -> dict:
    return await transcribe_upload(audio, accuracy, _settings_or_503())


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.exception_handler(Exception)
async def unhandled(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error", exc_info=exc)
    return JSONResponse({"detail": UNAVAILABLE}, status_code=500)
