"""UI-independent application actions, shared by the HTTP API.

Each function performs one user action and returns plain data, so any
frontend can present the result.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage

from backend.config import Settings
from backend.guardrails import GuardrailError, UploadBlockedError
from backend.ingestion.indexing import index_uploaded_document
from backend.ingestion.pdf_storage import (
    delete_expired_pdfs,
    delete_session_pdfs,
    save_pdf,
)
from backend.ingestion.pipeline import ingest_upload, make_asset_store
from backend.ingestion.validators import ValidationError, parse_url_list
from backend.paper_loader import (
    arxiv_document_key,
    load_arxiv,
    load_document,
    load_webpage,
    set_document_title,
)
from backend.retrieval.multimodal_store import MultimodalStore
from backend.vector_store import (
    add_paper,
    delete_expired_documents,
    delete_session_documents,
    document_id_for_bytes,
    list_papers,
)

logger = logging.getLogger(__name__)

Level = Literal["success", "info", "warning", "error"]
CHAT_ERROR = "I could not answer that right now. Please try again."


@dataclass(frozen=True)
class Notice:
    level: Level
    text: str


def _load_error(name: str, exc: Exception) -> str:
    """A user-facing reason for a failed load, without internal details.

    Uploads are scanned for prompt injection once, at
    load time, so a busy or blocking scan is reported here.
    """
    if isinstance(exc, UploadBlockedError):
        return f"Not added {name}: {exc}"
    if isinstance(exc, GuardrailError):
        return f"Could not add {name}: the safety scan is busy. Please try again in a minute."
    return f"Could not process {name}."


def cleanup_expired(settings: Settings) -> None:
    """Delete everything past its 24-hour retention (text, multimodal, images, PDFs)."""
    delete_expired_documents()
    MultimodalStore(settings).delete_expired(make_asset_store(settings))
    delete_expired_pdfs(settings)


def delete_session(session_id: str, settings: Settings) -> None:
    delete_session_documents(session_id)
    MultimodalStore(settings).delete_session(session_id, make_asset_store(settings))
    delete_session_pdfs(session_id, settings)


def document_titles(session_id: str) -> list[str] | None:
    """Titles of this session's documents, or None when the store is unavailable."""
    try:
        return list_papers(session_id)
    except Exception:
        logger.exception("Document listing failed")
        return None


def add_uploaded_file(
    filename: str, data: bytes, session_id: str, settings: Settings
) -> list[Notice]:
    suffix = Path(filename).suffix.lower()
    temp_path: str | None = None
    try:
        result = ingest_upload(filename, data, session_id, settings)
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
            temporary_file.write(data)
            temp_path = temporary_file.name
        docs = load_document(temp_path)
        title = Path(filename).stem
        document_id = document_id_for_bytes(data)
        set_document_title(docs, title)
        inserted, multimodal_warning = index_uploaded_document(
            docs=docs,
            elements=result.elements,
            asset_store=make_asset_store(settings),
            session_id=session_id,
            document_id=document_id,
            document_title=title,
            source_type=suffix.removeprefix("."),
            settings=settings,
        )
        if not inserted:
            return [Notice("info", f"Already loaded: {filename}")]
        counts: dict[str, int] = {}
        for element in result.elements:
            counts[element.content_type] = counts.get(element.content_type, 0) + 1
        summary = ", ".join(f"{kind}: {count}" for kind, count in counts.items())
        notices = [Notice("success", f"Added: {filename} ({summary})")]
        notices += [Notice("warning", warning) for warning in result.warnings]
        if multimodal_warning:
            notices.append(Notice("warning", multimodal_warning))
        if suffix == ".pdf":
            try:
                save_pdf(data, session_id, document_id, settings)
            except Exception as exc:  # noqa: BLE001
                # The paper is already searchable, so report this without failing.
                logger.warning("PDF storage failed (%s)", type(exc).__name__)
                notices.append(
                    Notice("warning", "The original PDF could not be saved; questions still work.")
                )
        return notices
    except ValidationError as exc:
        return [Notice("error", f"Could not process {filename}: {exc}")]
    except Exception as exc:
        logger.exception("Upload processing failed for %s", filename)
        return [Notice("error", _load_error(filename, exc))]
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def load_urls(text: str, session_id: str, settings: Settings) -> list[Notice]:
    try:
        urls = parse_url_list(text, settings)
    except ValidationError as exc:
        return [Notice("error", str(exc))]
    if not urls:
        return [Notice("warning", "Enter at least one URL.")]
    notices: list[Notice] = []
    for url in urls:
        try:
            docs = load_webpage(url)
            inserted = add_paper(
                docs=docs,
                session_id=session_id,
                document_id=document_id_for_bytes(url.encode()),
                document_title=docs[0].metadata.get("title", url) if docs else url,
                source_type="web",
            )
            verb = "Loaded" if inserted else "Already loaded"
            notices.append(Notice("success", f"{verb}: {url[:60]}"))
        except ValidationError as exc:
            logger.warning("Blocked URL load: %s", exc)
            notices.append(Notice("error", f"Blocked {url[:60]}: {exc}"))
        except Exception as exc:
            logger.exception("Web page loading failed")
            notices.append(Notice("error", _load_error(url[:60], exc)))
    return notices


def load_arxiv_paper(query: str, session_id: str) -> list[Notice]:
    query = query.strip()
    if not query:
        return [Notice("warning", "Enter a paper title or ArXiv ID.")]
    try:
        docs = load_arxiv(query)
        title = docs[0].metadata.get("title", query) if docs else query
        inserted = add_paper(
            docs=docs,
            session_id=session_id,
            document_id=document_id_for_bytes(arxiv_document_key(docs, query)),
            document_title=title,
            source_type="pdf",
        )
        return [Notice("success", f"{'Loaded' if inserted else 'Already loaded'}: {title}")]
    except (GuardrailError, UploadBlockedError) as exc:
        logger.warning("ArXiv paper not added (%s).", type(exc).__name__)
        return [Notice("error", _load_error("that ArXiv paper", exc))]
    except Exception:
        logger.exception("ArXiv loading failed")
        return [
            Notice(
                "error",
                "Could not load that ArXiv paper. Check the title or ID and try again.",
            )
        ]


def answer_question(
    graph,
    question: str,
    history: list[dict[str, str]],
    session_id: str,
    document_scope: dict[str, str] | None = None,
) -> str:
    """Run the grounded LangGraph workflow; history ends before this question."""
    messages: list[HumanMessage | AIMessage] = [
        HumanMessage(content=item["content"])
        if item["role"] == "user"
        else AIMessage(content=item["content"])
        for item in history
    ]
    messages.append(HumanMessage(content=question))
    try:
        result = graph.invoke(
            {
                "messages": messages,
                "session_id": session_id,
                "query": question,
                "route": None,
                "retrieved_docs": [],
                "retrieval_attempts": 0,
                "claim_verdict": None,
                "claim_source": None,
                "superseding_papers": [],
                "answer": None,
                "is_relevant": None,
                "rewrite_count": 0,
                "search_filters": {},
                "search_queries": [],
                "web_fallback_attempted": False,
                "document_scope": document_scope,
            }
        )
        return result.get("answer") or "No response generated."
    except Exception:
        logger.exception("Grounded response failed")
        return CHAT_ERROR
