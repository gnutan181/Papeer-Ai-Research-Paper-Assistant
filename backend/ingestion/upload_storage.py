"""Uploaded files, kept in the asset store so a worker can read them.

With ASSET_STORE=r2 they live in a private Cloudflare R2 bucket. With
ASSET_STORE=local they are on disk, so the API and the worker must then run on
the same machine.
"""

from __future__ import annotations

import uuid
from pathlib import PurePosixPath

from backend.config import Settings
from backend.ingestion.pipeline import make_asset_store

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
}


def save_upload(
    data: bytes, user_id: uuid.UUID, document_id: uuid.UUID, filename: str, settings: Settings
) -> str:
    suffix = PurePosixPath(filename).suffix.lower()
    key = f"uploads/{user_id}/{document_id}{suffix}"
    return make_asset_store(settings).put(data, key=key, content_type=CONTENT_TYPES[suffix])


def load_upload(key: str, settings: Settings) -> bytes:
    return make_asset_store(settings).get(key)


def delete_upload(key: str, settings: Settings) -> None:
    """Safe to repeat: a missing file is not an error."""
    make_asset_store(settings).delete(key)
