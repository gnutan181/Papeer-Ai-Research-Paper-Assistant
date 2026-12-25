"""The sources behind an answer, for the side panel that previews them."""

import os

os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("QDRANT_URL", "https://qdrant.example.test")
os.environ.setdefault("QDRANT_API_KEY", "test")
os.environ.setdefault("TAVILY_API_KEY", "test")

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from backend import arxiv_papers, rag_graph, services
from backend.guardrails import GuardResult
from backend.ingestion.asset_store import LocalAssetStore


def _paper(**metadata):
    return Document(
        page_content="Whole page text.",
        metadata={
            "document_id": "doc-1:1",
            "document_title": "Attention",
            "page_number": 3,
            "source_type": "pdf",
            "citation_label": "Attention, p. 3",
            "matched_chunk": "Self-attention relates positions.",
            **metadata,
        },
    )


def test_each_source_says_where_it_came_from():
    web = Document(
        page_content="A web page.",
        metadata={
            "document_title": "Blog",
            "source_type": "web",
            "source_url": "https://example.com/post",
            "citation_label": "Blog",
        },
    )
    sneaky = _paper(
        source_url="javascript:alert(1)", page_number="3", document_id=None, arxiv_id="../x"
    )
    first, second, third = rag_graph.source_entries([_paper(arxiv_id="1706.03762"), web, sneaky])
    assert first == {
        "id": "S1",
        "label": "Attention, p. 3",
        "title": "Attention",
        "page": 3,
        "source_type": "pdf",
        "url": None,
        "document_id": "doc-1:1",
        "arxiv_id": "1706.03762",
        "content_type": None,
        "box": None,
        "boxes": None,
        "excerpt": "Self-attention relates positions.",
    }

    assert (second["id"], second["url"], second["excerpt"], second["arxiv_id"]) == (
        "S2",
        "https://example.com/post",
        "A web page.",
        None,
    )
    # Odd metadata is dropped rather than trusted.
    assert (third["url"], third["page"], third["document_id"], third["arxiv_id"]) == (
        None,
        None,
        None,
        None,
    )


def test_arxiv_links_name_their_paper():
    assert rag_graph.arxiv_id_of("https://arxiv.org/abs/2310.06825v2") == "2310.06825"
    assert rag_graph.arxiv_id_of("https://arxiv.org/pdf/1706.03762.pdf") == "1706.03762"
    assert rag_graph.arxiv_id_of("https://arxiv.org.evil.test/abs/1706.03762") is None
    assert rag_graph.arxiv_id_of("https://example.com/abs/1706.03762") is None
    assert rag_graph.arxiv_id_of(None) is None
    web = Document(page_content="x", metadata={"source_url": "https://arxiv.org/abs/1706.03762"})
    assert rag_graph.source_entries([web])[0]["arxiv_id"] == "1706.03762"


def test_long_passages_are_shortened():
    (entry,) = rag_graph.source_entries([_paper(matched_chunk="x" * 5000)])
    assert len(entry["excerpt"]) == rag_graph.MAX_SOURCE_EXCERPT_CHARS + 1
    assert entry["excerpt"].endswith("…")


def _answer(monkeypatch, text, allowed=True, **state):
    monkeypatch.setattr(
        rag_graph, "llm", SimpleNamespace(invoke=lambda *_a: AIMessage(content=text))
    )
    monkeypatch.setattr(
        rag_graph,
        "guard_output",
        lambda *_a: GuardResult(
            allowed, "allow" if allowed else "unsafe", None if allowed else "Withheld."
        ),
    )
    return rag_graph.generate_answer_node(
        {
            "route": "retrieve",
            "query": "q",
            "retrieved_docs": [_paper()],
            "is_relevant": True,
            **state,
        }
    )


def test_grounded_answers_return_their_sources(monkeypatch):
    result = _answer(monkeypatch, "Positions are related [S1].")
    assert [item["id"] for item in result["sources"]] == ["S1"]
    assert "**Sources**\n[S1] Attention, p. 3" in result["answer"]


def test_withheld_answers_return_no_sources(monkeypatch):
    result = _answer(monkeypatch, "Something unsafe.", allowed=False)
    assert (result["answer"], result["sources"]) == ("Withheld.", [])


def test_claim_checks_return_the_papers_they_found(monkeypatch):
    papers = [
        {"title": "Newer", "url": "https://arxiv.org/abs/2401.00001", "summary": "Better."},
        {"title": "Blog", "url": "https://example.com", "summary": "Context."},
    ]
    result = _answer(
        monkeypatch, "", route="verify_claim", claim_verdict="Outdated.", superseding_papers=papers
    )
    assert [(s["id"], s["arxiv_id"], s["excerpt"]) for s in result["sources"]] == [
        ("P1", "2401.00001", "Better."),
        ("P2", None, "Context."),
    ]


def test_ask_returns_text_and_sources():
    class Graph:
        def invoke(self, state, config=None):
            assert state["sources"] == []
            return {"answer": "A [S1]", "sources": [{"id": "S1"}]}

    answer = services.ask(Graph(), "q", [], "user", {})
    assert (answer.text, answer.sources) == ("A [S1]", [{"id": "S1"}])
    assert services.answer_question(Graph(), "q", [], "user", {}) == "A [S1]"


# ── ArXiv papers ──────────────────────────────────────────────────────────────


def test_an_unknown_paper_is_not_found():
    feed = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Error</title></entry></feed>'
    with pytest.raises(arxiv_papers.PaperNotFoundError):
        arxiv_papers.parse_feed(feed, "9999.99999")
    with pytest.raises(arxiv_papers.ArxivUnavailableError):
        arxiv_papers.parse_feed(b"<html>busy", "1706.03762")


def test_only_arxiv_ids_are_accepted():
    for good in ("1706.03762", "2310.06825v2"):
        assert arxiv_papers.check_id(good) == good
    for bad in ("", "1706.03762/../x", "https://evil.test", "hep-th/9901001x"):
        with pytest.raises(ValueError):
            arxiv_papers.check_id(bad)


def test_a_pdf_is_downloaded_once(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(arxiv_papers, "_fetch", lambda url, limit: calls.append(url) or b"%PDF-1")
    store = LocalAssetStore(str(tmp_path))
    assert arxiv_papers.paper_pdf("1706.03762v7", store) == b"%PDF-1"
    assert arxiv_papers.paper_pdf("1706.03762", store) == b"%PDF-1"
    assert calls == ["https://arxiv.org/pdf/1706.03762v7"]


def test_a_page_that_is_not_a_pdf_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(arxiv_papers, "_fetch", lambda url, limit: b"<html>captcha")
    with pytest.raises(arxiv_papers.ArxivUnavailableError):
        arxiv_papers.paper_pdf("1706.03762", LocalAssetStore(str(tmp_path)))


def test_papers_added_by_title_are_found_again(monkeypatch):
    arxiv_papers.resolve.cache_clear()
    monkeypatch.setattr(arxiv_papers, "_arxiv_search", lambda q: "1706.03762")
    assert arxiv_papers.resolve("arXiv 2310.06825v2") == "2310.06825"
    assert arxiv_papers.resolve("Attention is all you need") == "1706.03762"


def test_the_index_keeps_a_papers_arxiv_id():
    from datetime import UTC, datetime

    from backend import vector_store

    chunk = Document(page_content="text", metadata={"arxiv_id": "1706.03762", "page": 0})
    (point,) = vector_store._points(
        [chunk], [[0.0]], "user", "doc:1", "Attention", "pdf", datetime.now(UTC)
    )
    assert point.payload["arxiv_id"] == "1706.03762"


# ── General questions about a loaded paper ────────────────────────────────────


def _graph_with(monkeypatch, *, relevant, papers="Attention Is All You Need"):
    from backend.models import RelevancyDecision, RouterDecision

    calls = []

    class Recorder:
        def __init__(self, name, result):
            self.name, self.result = name, result

        def invoke(self, *_a):
            calls.append(self.name)
            return self.result

    monkeypatch.setattr(rag_graph, "router_chain", Recorder("router", RouterDecision(route="direct_answer")))
    monkeypatch.setattr(
        rag_graph, "relevancy_llm", Recorder("relevancy", RelevancyDecision(is_relevant=relevant, reason=""))
    )
    monkeypatch.setattr(rag_graph, "llm", Recorder("answer", AIMessage(content="It weighs tokens [S1].")))
    monkeypatch.setattr(rag_graph, "_loaded_paper_titles", lambda _s: papers)

    def no_rewrite(*_a):
        raise AssertionError("no rewrite or web search for a general question")

    monkeypatch.setattr(rag_graph, "rewrite_llm", SimpleNamespace(invoke=no_rewrite))
    monkeypatch.setattr(rag_graph, "TavilyClient", no_rewrite)
    searched = []

    def retrieve(queries, **_kw):
        searched.extend(queries)
        return [_paper()]

    monkeypatch.setattr(rag_graph, "retrieve_uploaded_evidence", retrieve)
    question = "What is attention?"
    result = rag_graph.build_graph().invoke(
        {
            "messages": [rag_graph.HumanMessage(content=question)],
            "session_id": "s",
            "query": question,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "rewrite_count": 0,
            "search_filters": {},
            "search_queries": [],
            "web_fallback_attempted": False,
        }
    )
    return result, calls, searched


def test_a_general_question_is_answered_from_the_loaded_paper(monkeypatch):
    result, calls, searched = _graph_with(monkeypatch, relevant=True)
    assert searched == ["What is attention?"]
    assert calls == ["router", "relevancy", "answer"]
    assert [source["id"] for source in result["sources"]] == ["S1"]


def test_it_falls_back_to_general_knowledge_when_the_paper_does_not_cover_it(monkeypatch):
    result, calls, _ = _graph_with(monkeypatch, relevant=False)
    assert calls == ["router", "relevancy", "answer"]
    assert result["route"] == "direct_answer" and result["sources"] == []
    assert result["answer"] == "It weighs tokens [S1]."


def test_without_papers_a_general_question_is_answered_directly(monkeypatch):
    result, calls, searched = _graph_with(monkeypatch, relevant=True, papers="(none)")
    assert (calls, searched, result["sources"]) == (["router", "answer"], [], [])


def test_a_table_source_says_what_it_is_and_where():
    table = _paper(content_type="table", bbox=[108.0, 130.0, 509.0, 384.0])
    entry = rag_graph.source_entries([table])[0]
    assert (entry["content_type"], entry["box"]) == ("table", [108.0, 130.0, 509.0, 384.0])
    assert entry["boxes"] == [[108.0, 130.0, 509.0, 384.0]]  # one box: the table
    two_columns = _paper(bbox=[50, 600, 560, 760], boxes=[[50, 600, 300, 760], [310, 60, 560, 200]])
    assert rag_graph.source_entries([two_columns])[0]["boxes"] == [[50, 600, 300, 760], [310, 60, 560, 200]]
    odd = _paper(content_type="script", bbox=["1", 2, 3, 4])
    odd_entry = rag_graph.source_entries([odd])[0]
    assert (odd_entry["content_type"], odd_entry["box"]) == (None, None)  # unknown, or not numbers
