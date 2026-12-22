"""Checkpoints: the saved results of finished stages.

They live next to the uploads in the private asset store, under a key that
names the user, document and version. FORMAT changes whenever the content does,
so a new release never reads files of an old one.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile

import numpy as np
from langchain_core.documents import Document

from backend.db import Job
from backend.ingestion.asset_store import AssetStore, is_missing
from backend.ingestion.element_schema import DocumentElement

logger = logging.getLogger(__name__)
FORMAT = "v1"
NAMES = ("content.json", "vectors.npz", "scan.json")
# What indexing and the safety scan read from a chunk.
METADATA = (
    "title", "page_number", "page", "parent_id", "parent_content",
    "contextual_content", "url", "source", "chunk_index", "arxiv_id",
)


class Artifacts:
    def __init__(self, store: AssetStore, job: Job) -> None:
        self._store = store
        self._prefix = (
            f"artifacts/{FORMAT}/{job.user_id}/{job.document_id}/{job.document_version}/"
        )
        self._fingerprint = job.fingerprint

    # ── Parsed content ────────────────────────────────────────────────────────

    def save_content(
        self,
        chunks: list[Document],
        elements: list[DocumentElement],
        warnings: list[str],
        title: str | None,
        source_type: str,
    ) -> None:
        self._save_json(
            "content.json",
            {
                "chunks": [
                    {
                        "text": chunk.page_content,
                        "metadata": {
                            k: v for k, v in chunk.metadata.items() if k in METADATA
                        },
                    }
                    for chunk in chunks
                ],
                "elements": [element.model_dump(mode="json") for element in elements],
                "warnings": warnings,
                "title": title,
                "source_type": source_type,
            },
        )

    def load_content(self) -> Content | None:
        data = self._load_json("content.json")
        return Content(data) if data else None

    # ── Embeddings ────────────────────────────────────────────────────────────

    def save_vectors(
        self,
        chunks: list[list[float]],
        elements: tuple[dict[str, list[float]], dict[str, list[float]]],
    ) -> None:
        text, visual = elements
        buffer = io.BytesIO()
        np.savez(
            buffer,
            fingerprint=np.array(self._fingerprint),
            chunks=np.array(chunks, dtype=np.float32),
            **{f"text:{key}": np.array(value, np.float32) for key, value in text.items()},
            **{f"visual:{key}": np.array(value, np.float32) for key, value in visual.items()},
        )
        self._store.put(buffer.getvalue(), self._prefix + "vectors.npz", "application/zip")

    def load_vectors(self, expected_chunks: int) -> Vectors | None:
        if (data := self._read("vectors.npz")) is None:
            return None
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                if str(arrays["fingerprint"]) != self._fingerprint:
                    return None
                vectors = Vectors({name: arrays[name] for name in arrays.files})
        except (ValueError, KeyError, OSError, zipfile.BadZipFile):
            logger.warning("Unreadable embeddings checkpoint; embedding again")
            return None
        return vectors if len(vectors.chunks) == expected_chunks else None

    # ── Safety scan verdicts, by page ─────────────────────────────────────────

    def save_scan(self, verdicts: dict[str, bool]) -> None:
        self._save_json("scan.json", {"verdicts": verdicts})

    def load_scan(self) -> dict[str, bool]:
        return (self._load_json("scan.json") or {}).get("verdicts", {})

    def delete(self) -> None:
        """Safe to repeat."""
        for name in NAMES:
            self._store.delete(self._prefix + name)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _save_json(self, name: str, data: dict) -> None:
        body = json.dumps({"fingerprint": self._fingerprint, **data}).encode()
        self._store.put(body, self._prefix + name, "application/json")

    def _load_json(self, name: str) -> dict | None:
        if (body := self._read(name)) is None:
            return None
        try:
            data = json.loads(body)
        except ValueError:
            logger.warning("Unreadable checkpoint; doing that stage again")
            return None
        return data if data.get("fingerprint") == self._fingerprint else None

    def _read(self, name: str) -> bytes | None:
        try:
            return self._store.get(self._prefix + name)
        except Exception as exc:
            if is_missing(exc):
                return None
            raise


class Content:
    def __init__(self, data: dict) -> None:
        self.chunks = [
            Document(page_content=item["text"], metadata=item["metadata"])
            for item in data["chunks"]
        ]
        self.elements = [DocumentElement.model_validate(item) for item in data["elements"]]
        self.warnings: list[str] = data["warnings"]
        self.title: str | None = data["title"]
        self.source_type: str = data["source_type"]


class Vectors:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.chunks: np.ndarray = arrays["chunks"]
        self.elements = tuple(
            {
                name.removeprefix(kind): value.tolist()
                for name, value in arrays.items()
                if name.startswith(kind)
            }
            for kind in ("text:", "visual:")
        )
