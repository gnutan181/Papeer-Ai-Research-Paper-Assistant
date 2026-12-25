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
from dataclasses import dataclass, field

import numpy as np
from langchain_core.documents import Document

from backend.db import Job
from backend.ingestion.asset_store import AssetStore, is_missing
from backend.ingestion.element_schema import DocumentElement

logger = logging.getLogger(__name__)
FORMAT = "v3"
NAMES = ("content.json", "vectors.npz", "scan.json", "indexed.json")
# What indexing and the safety scan read from a chunk.
METADATA = (
    "title", "page_number", "page", "parent_id", "parent_content",
    "contextual_content", "url", "source", "chunk_index", "arxiv_id",
    "content_type", "bbox", "boxes", "section_title", "table_number", "figure_number",
)
# Work still waiting after the text is published, kept in content.json.
WAITING = ("ocr_pages", "table_pages", "docling_pages", "figures")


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
        **waiting: list,
    ) -> None:
        """``waiting`` (see WAITING): pages without a text layer for OCR, text
        pages to search for tables, pages whose tables Docling reads, and
        figures for the vision model."""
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
                **{name: list(waiting.get(name) or []) for name in WAITING},
            },
        )

    def update_content(self, content: Content, **changes: object) -> None:
        """Save ``content`` with some of its parts replaced."""
        values = {
            "chunks": content.chunks,
            "elements": content.elements,
            "warnings": content.warnings,
            "title": content.title,
            "source_type": content.source_type,
            **{name: getattr(content, name) for name in WAITING},
            **changes,
        }
        self.save_content(**values)

    def load_content(self) -> Content | None:
        data = self._load_json("content.json")
        return Content(data) if data else None

    # ── Embeddings ────────────────────────────────────────────────────────────

    def save_vectors(self, vectors: Vectors) -> None:
        """Every embedding made so far: chunks by chunk_index, elements by id."""
        text, visual = vectors.elements
        buffer = io.BytesIO()
        np.savez(
            buffer,
            fingerprint=np.array(self._fingerprint),
            **{f"chunk:{key}": np.array(value, np.float32) for key, value in vectors.chunks.items()},
            **{f"text:{key}": np.array(value, np.float32) for key, value in text.items()},
            **{f"visual:{key}": np.array(value, np.float32) for key, value in visual.items()},
        )
        self._store.put(buffer.getvalue(), self._prefix + "vectors.npz", "application/zip")

    def load_vectors(self) -> Vectors:
        """What was embedded before; empty when nothing was, or it is unreadable."""
        if (data := self._read("vectors.npz")) is None:
            return Vectors()
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                if str(arrays["fingerprint"]) != self._fingerprint:
                    return Vectors()
                return Vectors.of({name: arrays[name] for name in arrays.files})
        except (ValueError, KeyError, OSError, zipfile.BadZipFile):
            logger.warning("Unreadable embeddings checkpoint; embedding again")
            return Vectors()

    # ── Pages already in the index ────────────────────────────────────────────

    def save_indexed(self, indexed: Indexed) -> None:
        self._save_json(
            "indexed.json",
            {
                "done": sorted(indexed.done),
                "done_elements": sorted(indexed.done_elements),
                "chunks": indexed.chunks,
                "elements": indexed.elements,
                "warnings": indexed.warnings,
            },
        )

    def load_indexed(self) -> Indexed:
        data = self._load_json("indexed.json") or {}
        return Indexed(
            set(data.get("done", [])),
            set(data.get("done_elements", [])),
            data.get("chunks", 0),
            data.get("elements", 0),
            data.get("warnings", []),
        )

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
        self.ocr_pages: list[int] = data.get("ocr_pages", [])
        self.table_pages: list[int] = data.get("table_pages", [])
        self.docling_pages: list[int] = data.get("docling_pages", [])
        self.figures: list[dict] = data.get("figures", [])


@dataclass
class Vectors:
    chunks: dict[int, list[float]] = field(default_factory=dict)
    elements: tuple[dict[str, list[float]], dict[str, list[float]]] = field(
        default_factory=lambda: ({}, {})
    )

    @classmethod
    def of(cls, arrays: dict[str, np.ndarray]) -> Vectors:
        def named(kind: str) -> dict[str, list[float]]:
            return {
                name.removeprefix(kind): value.tolist()
                for name, value in arrays.items()
                if name.startswith(kind)
            }

        chunks = {int(key): value for key, value in named("chunk:").items()}
        return cls(chunks, (named("text:"), named("visual:")))


@dataclass
class Indexed:
    """The chunks (by chunk_index) and elements (by id) that are done: stored
    in Qdrant, or left out by the safety scan; and how many were stored."""

    done: set[int] = field(default_factory=set)
    done_elements: set[str] = field(default_factory=set)
    chunks: int = 0
    elements: int = 0
    warnings: list[str] = field(default_factory=list)  # for the finished job
