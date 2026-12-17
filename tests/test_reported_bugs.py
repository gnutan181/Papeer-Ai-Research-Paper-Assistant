"""Regression tests for five reported production problems.

1. "Not found" answers: the relevance check read only 300 characters a page.
2. Safety checks blocked normal questions: every question re-scanned pages.
3. Too many Groq requests per question.
4. The app crashed after many reruns: st.chat_input was wrapped every rerun.
5. Upload and ArXiv errors disappeared after st.rerun().
"""

import os
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("QDRANT_URL", "https://qdrant.example.test")
os.environ.setdefault("QDRANT_API_KEY", "test")
os.environ.setdefault("TAVILY_API_KEY", "test")

from langchain_core.documents import Document

from backend import rag_graph
from backend.models import RelevancyDecision

ROOT = Path(__file__).resolve().parent.parent

# A page whose answer sits well past the first 300 characters.
INTRO = "We study regularisation-free baselines for image classification. " * 8
ANSWER = "We use dropout of 0.1 and L2 weight decay of 5e-4 for regularization."
PAGE = f"{INTRO}\n\n{ANSWER}\n\nTraining runs for 90 epochs."


class Recorder:
    """A structured-output LLM stand-in that records every request."""

    def __init__(self, calls, name, result):
        self.calls, self.name, self.result = calls, name, result

    def invoke(self, messages):
        self.calls.append((self.name, messages))
        return self.result(messages) if callable(self.result) else self.result


# ── 1. Relevance check reads the page, not a 300-character prefix ────────────


def test_relevance_check_sees_answer_beyond_first_300_characters(monkeypatch):
    calls = []
    monkeypatch.setattr(
        rag_graph,
        "relevancy_llm",
        Recorder(calls, "relevancy", RelevancyDecision(is_relevant=True, reason="")),
    )
    doc = Document(page_content=PAGE, metadata={"matched_chunk": ANSWER})
    assert PAGE.index(ANSWER) > 300

    rag_graph.relevancy_check_node(
        {"query": "What types of regularization were used?", "retrieved_docs": [doc]}
    )

    prompt = calls[0][1][-1]["content"]
    assert ANSWER in prompt


def test_relevance_check_keeps_matched_chunk_of_a_very_long_page():
    filler = "Unrelated background sentence. " * 400  # ~12,000 characters
    page = f"{filler}{ANSWER}{filler}"
    excerpt = rag_graph._relevancy_excerpt(
        Document(page_content=page, metadata={"matched_chunk": ANSWER})
    )
    assert ANSWER in excerpt
    assert len(excerpt) <= rag_graph.RELEVANCY_EXCERPT_CHARS


def test_relevance_check_grades_every_retrieved_document(monkeypatch):
    calls = []
    monkeypatch.setattr(
        rag_graph,
        "relevancy_llm",
        Recorder(calls, "relevancy", RelevancyDecision(is_relevant=True, reason="")),
    )
    docs = [Document(page_content=f"page {i}") for i in range(4)]
    rag_graph.relevancy_check_node({"query": "q", "retrieved_docs": docs})
    assert "page 3" in calls[0][1][-1]["content"]
