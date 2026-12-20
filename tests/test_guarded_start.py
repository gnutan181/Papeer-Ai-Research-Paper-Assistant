"""The input guard runs beside routing and search, and its verdict decides."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from backend import guardrails, rag_graph
from backend.guardrails import INJECTION_MESSAGE, GuardResult
from backend.ingestion.element_schema import DocumentElement
from backend.jobs import pipeline

ALLOW = GuardResult(True, "allow")
BLOCK = GuardResult(False, "injection", INJECTION_MESSAGE)
WAIT = 10  # seconds until a test gives up


def _state():
    return {"messages": [HumanMessage(content="q")], "session_id": "s", "query": "q"}


def test_guard_and_search_overlap(monkeypatch):
    # Each side waits for the other: run one after the other, this would time out.
    both = threading.Barrier(2, timeout=WAIT)
    monkeypatch.setattr(rag_graph, "guard_input", lambda *_: both.wait() is None or ALLOW)

    def route(_state):
        both.wait()
        return {"route": "direct_answer"}

    monkeypatch.setattr(rag_graph, "router_node", route)
    result = rag_graph.make_guarded_start()(_state())
    assert result["route"] == "direct_answer"
    assert not result.get("guardrail_message")


@pytest.mark.parametrize("fails", [False, True])
def test_a_refusal_does_not_wait_for_the_search(monkeypatch, fails):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    # The refusal comes while the search is running.
    monkeypatch.setattr(rag_graph, "guard_input", lambda *_: started.wait(WAIT) and BLOCK)

    def slow_route(_state):
        started.set()
        release.wait(WAIT)
        finished.set()
        if fails:
            raise RuntimeError("the search failed after the refusal")
        return {"route": "direct_answer"}

    monkeypatch.setattr(rag_graph, "router_node", slow_route)
    try:
        result = rag_graph.make_guarded_start()(_state())
        assert not finished.is_set()
    finally:
        release.set()
    assert finished.wait(WAIT)
    assert result == {"guardrail_message": INJECTION_MESSAGE}
    assert rag_graph.after_guarded_start(result) == "blocked"


def test_a_failed_search_is_still_an_error(monkeypatch):
    def broken(_state):
        raise RuntimeError("search failed")

    monkeypatch.setattr(rag_graph, "guard_input", lambda *_: ALLOW)
    monkeypatch.setattr(rag_graph, "router_node", broken)
    with pytest.raises(RuntimeError, match="search failed"):
        rag_graph.make_guarded_start()(_state())


# ── Uploads are scanned once ──────────────────────────────────────────────────


def _element(name, page=1, **values):
    return DocumentElement(
        element_id=name, document_id="d", session_id="s", page_number=page,
        content_type="table", source_filename="a.pdf", extraction_method="docling",
        content_hash=name, **values,
    )


class Artifacts:
    def __init__(self):
        self.verdicts = {}

    def load_scan(self):
        return dict(self.verdicts)

    def save_scan(self, verdicts):
        self.verdicts = dict(verdicts)


@pytest.fixture
def scan(monkeypatch):
    from contextlib import nullcontext

    scanned = []

    def check(docs, _settings):
        scanned.extend(doc.page_content for doc in docs)
        return guardrails.DocumentFilterResult(
            [doc for doc in docs if "EVIL" not in doc.page_content]
        )

    monkeypatch.setattr(guardrails, "filter_untrusted_documents", check)
    monkeypatch.setattr(
        guardrails, "get_guardrails",
        lambda _s: SimpleNamespace(classifier=SimpleNamespace(last_error=None)),
    )
    run = SimpleNamespace(
        ensure_owned=lambda: None, progress=lambda *_: None, provider=lambda _n: nullcontext()
    )
    artifacts = Artifacts()

    def start(chunks, elements):
        settings = SimpleNamespace(guardrails_enabled=True)
        safe, kept = pipeline._scan(run, settings, artifacts, chunks, elements)
        return [c.page_content for c, _ in safe], {e.element_id: e for e in kept}

    return start, scanned


def test_elements_are_scanned_once_and_marked(scan):
    start, scanned = scan
    chunks = [Document(page_content="Page one has\nthis text."), Document(page_content="EVIL page two.")]
    elements = [
        _element("repeats", text="this text."),  # in a safe page: no request
        _element("whole", text="Page one has this text."),  # a text file's element
        _element("flagged", 2, text="page two."),  # in a flagged page: left out
        _element("table", 3, table_markdown="| a | b |"),
        _element("figure", 3, caption="Figure 1"),
        _element("bad", 4, caption="EVIL caption"),
    ]
    safe, kept = start(chunks, elements)
    assert safe == ["Page one has\nthis text."]
    assert set(kept) == {"repeats", "whole", "table", "figure"}
    assert all(e.payload()[guardrails.SCANNED_AT_UPLOAD_KEY] for e in kept.values())
    assert scanned[2:] == ["| a | b |\n\nFigure 1", "EVIL caption"]  # one check per page
    before = len(scanned)
    start(chunks, elements)  # a retry uses the saved verdicts
    assert len(scanned) == before


def test_an_older_figure_is_scanned_only_the_first_time(monkeypatch):
    marked = []
    store = SimpleNamespace(mark_scanned=lambda session, ids: marked.append((session, ids)))
    monkeypatch.setattr(rag_graph, "MultimodalStore", lambda _s: store)
    monkeypatch.setattr(rag_graph, "settings", SimpleNamespace(guardrails_enabled=True))
    old = {"element_id": "old", "extraction_method": "docling"}
    rag_graph._remember_safe("s", [
        Document(page_content="a", metadata=old),
        Document(page_content="b", metadata={**old, "element_id": "new", "guardrail_scanned": True}),
        Document(page_content="c", metadata={"element_id": "legacy:page"}),
    ])
    assert marked == [("s", ["old"])]
