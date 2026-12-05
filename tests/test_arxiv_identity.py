"""The same arXiv paper must get one document id however it was requested."""

from __future__ import annotations

import io

import pytest
from langchain_core.documents import Document

from backend import paper_loader
from backend.vector_store import document_id_for_bytes


@pytest.fixture(autouse=True)
def offline_arxiv(monkeypatch):
    """Serve every arXiv request locally; title search resolves to 1706.03762."""
    downloaded = []

    def fake_urlopen(url, timeout=None):
        downloaded.append(url)
        return io.BytesIO(b"%PDF-1.4 fake")

    class FakePdfLoader:
        def __init__(self, path):
            self.path = path

        def load(self):
            return [
                Document(
                    page_content="The Transformer relies entirely on attention.",
                    metadata={"title": "Attention Is All You Need", "page": 0},
                )
            ]

    monkeypatch.setattr(paper_loader.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(paper_loader, "PyMuPDFLoader", FakePdfLoader)
    monkeypatch.setattr(paper_loader, "_arxiv_search", lambda query: "1706.03762")
    return downloaded


def document_id(query: str) -> str:
    docs = paper_loader.load_arxiv(query)
    return document_id_for_bytes(paper_loader.arxiv_document_key(docs, query))


def test_id_version_url_and_title_share_one_document_id():
    ids = {
        document_id("1706.03762"),
        document_id("1706.03762v7"),
        document_id("https://arxiv.org/abs/1706.03762"),
        document_id("Attention Is All You Need"),
        document_id("  attention is all you need  "),
    }
    assert len(ids) == 1


def test_different_papers_get_different_ids():
    assert document_id("1706.03762") != document_id("1810.04805")


def test_chunks_record_the_resolved_arxiv_id():
    docs = paper_loader.load_arxiv("1706.03762v7")
    assert docs and all(doc.metadata["arxiv_id"] == "1706.03762" for doc in docs)


def test_key_falls_back_to_the_query_without_an_arxiv_id():
    assert paper_loader.arxiv_document_key([], " Some Query ") == b"some query"
