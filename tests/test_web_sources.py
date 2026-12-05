"""Web results from both web paths must carry the metadata citations read."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend import rag_graph

RESULTS = [
    {
        "content": "Transformers rely on self-attention.",
        "url": "https://example.com/transformer",
        "title": "Transformer explained",
    },
    {"content": "No title here.", "url": "https://example.com/untitled", "title": ""},
    {"content": "", "url": "https://example.com/empty", "title": "Empty"},
    {"content": "No url.", "title": "Missing URL"},
]

EXPECTED_FIRST = {
    "document_title": "Transformer explained",
    "source_url": "https://example.com/transformer",
    "source_type": "web",
    "citation_label": "Transformer explained",
}


@pytest.fixture(autouse=True)
def fake_tavily(monkeypatch):
    monkeypatch.setattr(
        rag_graph,
        "TavilyClient",
        lambda api_key: SimpleNamespace(search=lambda q, max_results: {"results": RESULTS}),
    )
    monkeypatch.setattr(rag_graph, "_screen_documents", lambda docs: (docs, {}))


def _sources_line(doc, index=1):
    """Same formatting generate_answer_node uses for the Sources list."""
    label = doc.metadata.get("citation_label") or doc.metadata.get(
        "document_title", "Source"
    )
    url = doc.metadata.get("source_url")
    return f"[S{index}] {label}" + (f" — {url}" if url else "")


def test_helper_maps_tavily_keys_and_skips_unusable_results():
    docs = rag_graph._web_result_documents(RESULTS)
    assert len(docs) == 2
    assert docs[0].metadata == EXPECTED_FIRST
    assert docs[1].metadata["citation_label"] == "Web result"
    assert all("url" not in d.metadata and "title" not in d.metadata for d in docs)


def test_agent_web_search_tool_produces_linked_sources():
    out = rag_graph.web_search.func(
        optimized_query="transformer",
        max_results=4,
        current_docs=[],
        tool_call_id="call-1",
    )
    docs = out[1].update["retrieved_docs"]
    assert docs[0].metadata == EXPECTED_FIRST
    assert _sources_line(docs[0]) == (
        "[S1] Transformer explained — https://example.com/transformer"
    )


def test_web_fallback_uses_the_same_metadata():
    update = rag_graph.web_fallback_node({"query": "transformer"})
    assert update["retrieved_docs"][0].metadata == EXPECTED_FIRST


def test_web_search_is_still_a_tool():
    assert rag_graph.web_search.name == "web_search"
    assert rag_graph.web_search in rag_graph.RETRIEVAL_TOOLS
