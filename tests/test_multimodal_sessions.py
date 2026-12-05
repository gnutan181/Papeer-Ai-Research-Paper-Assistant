"""Two visitors uploading the same file must not share or overwrite points."""

from __future__ import annotations

import warnings

import pytest
from qdrant_client import QdrantClient

from backend.config import Settings
from backend.ingestion.element_schema import (
    DocumentElement,
    deterministic_element_id,
    stable_content_hash,
)
from backend.retrieval import multimodal_store as ms

warnings.filterwarnings("ignore", message="Payload indexes have no effect")

SAME_FILE = b"identical pdf bytes"


@pytest.fixture(autouse=True)
def fake_text_embeddings(monkeypatch):
    monkeypatch.setattr(ms, "embed_texts", lambda texts: [[0.1] * 384 for _ in texts])


@pytest.fixture
def settings():
    return Settings("g", "https://qdrant.example.test", "q", "t")


@pytest.fixture
def client():
    return QdrantClient(":memory:")


@pytest.fixture
def store(settings, client):
    return ms.MultimodalStore(settings, client=client)


def element(session_id: str) -> DocumentElement:
    """The same file always yields the same content-derived element_id."""
    document_id = stable_content_hash(SAME_FILE)
    return DocumentElement(
        element_id=deterministic_element_id(document_id, "table", 3, "h"),
        document_id=document_id,
        session_id=session_id,
        content_type="table",
        table_markdown="| model | BLEU |\n| Transformer | 28.4 |",
        page_number=3,
        source_filename="paper.pdf",
        extraction_method="docling",
        content_hash="h",
    )


def owners(client, settings):
    points, _ = client.scroll(settings.multimodal_collection, limit=100, with_payload=True)
    return sorted(p.payload["session_id"] for p in points)


def test_same_file_from_two_visitors_keeps_both_copies(store, client, settings):
    store.index([element("visitor-A")])
    store.index([element("visitor-B")])

    assert owners(client, settings) == ["visitor-A", "visitor-B"]
    assert store.search("BLEU table", "visitor-A")
    assert store.search("BLEU table", "visitor-B")


def test_one_visitor_deleting_does_not_affect_the_other(store, client, settings):
    store.index([element("visitor-A")])
    store.index([element("visitor-B")])

    store.delete_session("visitor-B")

    assert owners(client, settings) == ["visitor-A"]
    assert store.search("BLEU table", "visitor-A")
    assert store.search("BLEU table", "visitor-B") == []


def test_reindexing_in_the_same_session_upserts_in_place(store, client, settings):
    store.index([element("visitor-A")])
    store.index([element("visitor-A")])
    assert owners(client, settings) == ["visitor-A"]


def test_point_id_is_stable_and_session_scoped():
    assert ms.point_id("A", "e1") == ms.point_id("A", "e1")
    assert ms.point_id("A", "e1") != ms.point_id("B", "e1")
