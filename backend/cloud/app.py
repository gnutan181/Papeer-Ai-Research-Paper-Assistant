"""Cloud API: Cognito users, direct-to-S3 uploads and queued ingestion.

Run with:  uvicorn --factory backend.cloud.app:create_app

Chat, /btw and transcription reuse the code of the local app (backend.api).
"""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from backend import services
from backend.api import (
    ArxivIn,
    BtwIn,
    ChatIn,
    UrlsIn,
    btw_response,
    get_graph,
    transcribe_upload,
)
from backend.cloud.auth import Authenticator, make_authenticator
from backend.cloud.db import make_engine, make_session_factory
from backend.cloud.http import (
    REQUEST_ID_HEADER,
    RequestContextMiddleware,
    add_error_handlers,
)
from backend.cloud.logs import configure_logging
from backend.cloud.models import Status
from backend.cloud.queue import IngestionQueue
from backend.cloud.repository import DocumentView, Repository
from backend.cloud.service import DocumentService, Submitted
from backend.cloud.settings import CloudSettings
from backend.cloud.storage import DocumentStorage
from backend.config import Settings, load_settings

logger = logging.getLogger(__name__)


# ── Schemas ───────────────────────────────────────────────────────────────────


class UploadIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class UploadTargetOut(BaseModel):
    method: Literal["PUT"] = "PUT"
    url: str
    headers: dict[str, str]
    expires_in: int


class DocumentOut(BaseModel):
    id: uuid.UUID
    title: str
    source_type: str
    version: int
    active_version: int | None
    ingestion_id: uuid.UUID
    status: Status
    attempts: int
    error_code: str | None
    error_message: str | None
    warnings: list[str]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, view: DocumentView) -> DocumentOut:
        document, ingestion = view.document, view.ingestion
        failed = ingestion.status == Status.FAILED
        return cls(
            id=document.id,
            title=document.title,
            source_type=document.source_type,
            version=ingestion.version,
            active_version=document.active_version,
            ingestion_id=ingestion.id,
            status=Status(ingestion.status),
            attempts=ingestion.attempts,
            # A code left by a retried attempt is not an outcome yet.
            error_code=ingestion.error_code if failed else None,
            error_message=ingestion.error_message if failed else None,
            warnings=ingestion.warnings,
            created_at=document.created_at,
            updated_at=ingestion.updated_at,
        )


class SubmittedOut(BaseModel):
    document: DocumentOut
    created: bool
    upload: UploadTargetOut | None

    @classmethod
    def of(cls, item: Submitted) -> SubmittedOut:
        target = item.upload
        return cls(
            document=DocumentOut.of(item.view),
            created=item.created,
            upload=UploadTargetOut(
                url=target.url, headers=target.headers, expires_in=target.expires_in
            )
            if target
            else None,
        )


# ── Dependencies ──────────────────────────────────────────────────────────────


def _service(request: Request) -> DocumentService:
    return request.app.state.service


def _user(request: Request) -> str:
    authenticator: Authenticator = request.app.state.authenticator
    return authenticator.user_id(request)


Service = Annotated[DocumentService, Depends(_service)]
User = Annotated[str, Depends(_user)]


# ── Documents ─────────────────────────────────────────────────────────────────

documents = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@documents.post("", status_code=201)
def submit_upload(body: UploadIn, response: Response, user: User, service: Service) -> SubmittedOut:
    """Register a file; upload it to the returned URL, then call /complete."""
    result = service.submit_upload(user, body.filename, body.size_bytes, body.sha256)
    response.status_code = 201 if result.created else 200
    return SubmittedOut.of(result)


@documents.post("/urls", status_code=202)
def submit_urls(body: UrlsIn, user: User, service: Service) -> list[SubmittedOut]:
    return [SubmittedOut.of(item) for item in service.submit_urls(user, body.text)]


@documents.post("/arxiv", status_code=202)
def submit_arxiv(body: ArxivIn, user: User, service: Service) -> SubmittedOut:
    return SubmittedOut.of(service.submit_arxiv(user, body.query))


@documents.get("")
def list_documents(user: User, service: Service) -> list[DocumentOut]:
    return [DocumentOut.of(view) for view in service.list(user)]


@documents.get("/{document_id}")
def get_document(document_id: uuid.UUID, user: User, service: Service) -> DocumentOut:
    return DocumentOut.of(service.get(user, document_id))


@documents.post("/{document_id}/versions", status_code=201)
def submit_version(
    document_id: uuid.UUID, body: UploadIn, response: Response, user: User, service: Service
) -> SubmittedOut:
    result = service.submit_upload(
        user, body.filename, body.size_bytes, body.sha256, document_id=document_id
    )
    response.status_code = 201 if result.created else 200
    return SubmittedOut.of(result)


@documents.post("/{document_id}/versions/{version}/complete", status_code=202)
def complete_upload(
    document_id: uuid.UUID, version: int, user: User, service: Service
) -> DocumentOut:
    return DocumentOut.of(service.confirm_upload(user, document_id, version))


@documents.post("/{document_id}/retry", status_code=202)
def retry_document(document_id: uuid.UUID, user: User, service: Service) -> DocumentOut:
    return DocumentOut.of(service.retry(user, document_id))


@documents.delete("/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, user: User, service: Service) -> None:
    service.delete(user, document_id)


@documents.delete("", status_code=202)
def delete_all_documents(user: User, service: Service) -> dict[str, int]:
    return {"deleted": service.delete(user)}


# ── Questions, configuration and health ───────────────────────────────────────

general = APIRouter()


@general.get("/api/config")
def config(request: Request) -> dict:
    """Public: tells the web page how to sign in. Contains no secrets."""
    cloud: CloudSettings = request.app.state.settings
    rag: Settings = request.app.state.rag_settings
    return {
        "mode": "cloud",
        "auth": {
            "mode": cloud.auth_mode,
            "domain": cloud.cognito_domain,
            "client_id": cloud.cognito_client_id,
        },
        "enable_audio_input": rag.enable_audio_input,
        "max_file_size_mb": rag.max_file_size_mb,
        "max_audio_size_mb": rag.max_audio_size_mb,
        "max_urls_per_request": rag.max_urls_per_request,
    }


@general.post("/api/chat")
def chat(body: ChatIn, user: User, service: Service) -> dict:
    answer = services.answer_question(
        get_graph(),
        body.message.strip(),
        [item.model_dump() for item in body.history],
        user,
        document_scope=service.searchable(user),
    )
    return {"answer": answer, "error": answer == services.CHAT_ERROR}


@general.post("/api/btw")
def btw(body: BtwIn, _user_id: User) -> StreamingResponse:
    return btw_response(body.query)


@general.post("/api/transcribe")
async def transcribe(
    request: Request,
    _user_id: User,
    audio: Annotated[UploadFile, File()],
    accuracy: Annotated[bool, Form()] = False,
) -> dict:
    return await transcribe_upload(audio, accuracy, request.app.state.rag_settings)


@general.get("/healthz")
async def healthz() -> dict:
    """Load-balancer check. Deliberately ignores PostgreSQL: replacing every
    task during a database outage would only make recovery slower."""
    return {"status": "ok"}


@general.get("/readyz")
def readyz(service: Service) -> JSONResponse:
    """Deeper check for people and dashboards."""
    try:
        service.ping()
    except Exception:
        logger.exception("Database is unreachable")
        return JSONResponse({"status": "database unavailable"}, status_code=503)
    return JSONResponse({"status": "ok"})


# ── Application ───────────────────────────────────────────────────────────────


def _warm_up() -> None:
    """Load models before the first health check passes, not on a user's request."""
    from langchain_core.documents import Document

    from backend.vector_store import _get_embeddings, rerank_documents

    get_graph()
    _get_embeddings().embed_query("warm up")
    rerank_documents("warm up", [Document(page_content="warm up")], 1)


def create_app(
    settings: CloudSettings | None = None,
    rag_settings: Settings | None = None,
    authenticator: Authenticator | None = None,
) -> FastAPI:
    configure_logging("api")
    settings = settings or CloudSettings()
    rag_settings = rag_settings or load_settings()
    engine = make_engine(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if os.getenv("PRELOAD_MODELS", "false").lower() == "true":
            _warm_up()
        logger.info("API ready")
        yield
        engine.dispose()

    app = FastAPI(title="Papeer API", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.settings, app.state.rag_settings = settings, rag_settings
    app.state.authenticator = authenticator or make_authenticator(settings)
    app.state.service = DocumentService(
        settings,
        rag_settings,
        Repository(make_session_factory(engine)),
        DocumentStorage(settings),
        IngestionQueue(settings),
    )
    app.include_router(documents)
    app.include_router(general)
    add_error_handlers(app)
    # Audio is the largest thing the API receives; documents go straight to S3.
    app.add_middleware(
        RequestContextMiddleware, max_body_bytes=rag_settings.max_audio_size_bytes + 1024 * 1024
    )
    if settings.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", REQUEST_ID_HEADER],
            expose_headers=[REQUEST_ID_HEADER],
        )
    return app
