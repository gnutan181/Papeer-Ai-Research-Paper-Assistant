"""Questions search exactly the documents PostgreSQL allows, nothing else."""

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from qdrant_client import QdrantClient

from backend import rag_graph, services, vector_store
from backend.config import Settings
from backend.models import RouterDecision
from backend.retrieval import orchestration


class FakeEmbeddings:
    def embed_documents(self, documents):
        return [[0.1] * vector_store.EMBEDDING_DIM for _ in documents]

    def embed_query(self, _query):
        return [0.1] * vector_store.EMBEDDING_DIM


@pytest.fixture
def store(monkeypatch):
    settings = Settings(
        "g", "https://q.example.test", "q", "t", guardrails_enabled=False
    )
    client = QdrantClient(":memory:")
    monkeypatch.setattr(vector_store, "_settings", lambda: settings)
    monkeypatch.setattr(vector_store, "_get_client", lambda: client)
    monkeypatch.setattr(vector_store, "_get_embeddings", FakeEmbeddings)
    return client


def _chunks(*texts):
    return [Document(page_content=text) for text in texts]


def _replace(document_id, *texts, check=lambda: None, user="user"):
    vector_store.index_version(
        _chunks(*texts), [[0.1] * vector_store.EMBEDDING_DIM] * len(texts),
        user, document_id, "T", "pdf", check, lambda _done, _total: None,
    )
    return vector_store.count_chunks(user, document_id)


def _count(client):
    return client.count(vector_store._collection_name()).count


def _search(scope):
    found = vector_store.search_candidates(["alpha"], "user", filters={"document_ids": scope})
    return {doc.metadata["document_id"] for doc in found}


def test_page_batches_add_up_and_a_fresh_start_removes_leftovers(store):
    assert _replace("d:1", "alpha one", "alpha two", "alpha three") == 3
    later = _chunks("alpha four")
    later[0].metadata["chunk_index"] = 3
    vector_store.index_version(
        later, [[0.1] * vector_store.EMBEDDING_DIM], "user", "d:1", "T", "pdf", lambda: None
    )
    assert vector_store.count_chunks("user", "d:1") == 4  # a second batch adds
    # The pipeline clears a version before an attempt with no record of its batches.
    vector_store.delete_document("user", "d:1")
    assert _replace("d:1", "alpha one") == 1
    assert _count(store) == 1


def test_a_worker_that_lost_its_job_writes_nothing(store):
    _replace("d:1", "alpha one", "alpha two")

    def lost():
        raise RuntimeError("lease lost")

    with pytest.raises(RuntimeError):
        _replace("d:1", "alpha other", check=lost)
    assert _count(store) == 2


def test_kept_documents_survive_the_anonymous_retention_cleanup(store):
    _replace("d:1", "alpha one")
    vector_store.delete_expired_documents()
    assert _count(store) == 1


def test_only_documents_in_scope_are_found(store):
    _replace("d:1", "alpha old")
    _replace("d:2", "alpha new")
    _replace("other:1", "alpha secret", user="someone-else")
    assert _search(["d:2"]) == {"d:2"}
    assert _search(["d:2", "other:1"]) == {"d:2"}  # tenant filter still applies
    assert _search([]) == set()


def test_deleting_one_document_keeps_the_others(store):
    _replace("d:1", "alpha old")
    _replace("d:2", "alpha new")
    vector_store.delete_document("user", "d:1")
    vector_store.delete_document("user", "d:1")
    assert _search(["d:1", "d:2"]) == {"d:2"}


def test_empty_scope_never_reaches_the_vector_store(monkeypatch):
    def must_not_run(*_args, **_kwargs):
        raise AssertionError("searched without any allowed document")

    monkeypatch.setattr(orchestration, "search_candidates", must_not_run)
    result = orchestration.retrieve_uploaded_evidence(
        ["alpha"], "user", None, filters={"document_ids": []}, multimodal_factory=must_not_run
    )
    assert result == []


def test_scope_travels_from_the_question_to_the_search(monkeypatch):
    seen = {}

    class Graph:
        def invoke(self, state, config=None):
            tool = rag_graph.retrieve_from_vectorstore.func
            tool(
                query="q",
                k=4,
                session_id=state["session_id"],
                current_docs=[],
                search_queries=[],
                search_filters={"page_number": 2, "document_ids": ["forged"]},
                tool_call_id="1",
                state=state,
            )
            return {"answer": "ok"}

    def capture(_queries, **kwargs):
        seen.update(kwargs["filters"])
        return []

    monkeypatch.setattr(rag_graph, "retrieve_uploaded_evidence", capture)
    services.answer_question(Graph(), "q", [], "user", {"d:1": "Title"})
    assert seen == {"page_number": 2, "document_ids": ["d:1"]}


@pytest.mark.parametrize(("scope", "papers"), [({"d:1": "Title"}, "Title"), ({}, "(none)")])
def test_the_router_sees_only_titles_in_scope(monkeypatch, scope, papers):
    seen = {}

    class Router:
        def invoke(self, values):
            seen.update(values)
            return RouterDecision(route="direct_answer")

    monkeypatch.setattr(rag_graph, "router_chain", Router())
    rag_graph.router_node(
        {
            "messages": [HumanMessage(content="q")],
            "query": "q",
            "session_id": "u",
            "document_scope": scope,
        }
    )
    assert seen["papers"] == papers
