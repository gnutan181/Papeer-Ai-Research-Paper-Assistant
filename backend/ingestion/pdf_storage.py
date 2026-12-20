"""Original uploaded PDFs, kept in private object storage (Cloudflare R2).

Nothing is stored when ASSET_STORE=local: PDFs are then only parsed from a
temporary file and discarded. Objects are grouped by session so one visitor's
files can be erased together, and expire with the rest of the visitor's data.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime

from backend.config import Settings
from backend.ingestion.pipeline import make_r2_store
from backend.vector_store import DOCUMENT_TTL

logger = logging.getLogger(__name__)

PREFIX = "documents/"


def _session_prefix(session_id: str) -> str:
    # The session id is the visitor's credential, so it never appears in a key.
    return f"{PREFIX}{hashlib.sha256(session_id.encode()).hexdigest()}/"


def pdf_key(session_id: str, document_id: str) -> str:
    return f"{_session_prefix(session_id)}{document_id}.pdf"


def save_pdf(
    data: bytes, session_id: str, document_id: str, settings: Settings
) -> str | None:
    """Store one PDF and return its key, or None when R2 is not enabled."""
    if settings.asset_store != "r2":
        return None
    return make_r2_store(settings).put(
        data, key=pdf_key(session_id, document_id), content_type="application/pdf"
    )


def delete_session_pdfs(session_id: str, settings: Settings) -> None:
    """Erase a session's PDFs. Raises on failure so the user is not misled."""
    if settings.asset_store != "r2":
        return
    store = make_r2_store(settings)
    for key, _ in store.list_objects(_session_prefix(session_id)):
        store.delete(key)


def delete_expired_pdfs(settings: Settings) -> int:
    """Erase PDFs older than the 24-hour retention; returns how many."""
    if settings.asset_store != "r2":
        return 0
    store = make_r2_store(settings)
    cutoff = datetime.now(UTC) - DOCUMENT_TTL
    deleted = 0
    for key, modified in store.list_objects(PREFIX):
        if modified >= cutoff:
            continue
        try:
            store.delete(key)
            deleted += 1
        except Exception as exc:  # noqa: BLE001 - one object must not stop cleanup.
            logger.warning("Expired PDF deletion failed (%s)", type(exc).__name__)
    return deleted
