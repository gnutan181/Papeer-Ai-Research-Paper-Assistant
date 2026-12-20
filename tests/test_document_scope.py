"""Cloud mode searches exactly the documents PostgreSQL allows, nothing else."""

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from qdrant_client import QdrantClient

from backend import rag_graph, services, vector_store
from backend.config import ConfigurationError, Settings, load_settings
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
    return vector_store.replace_paper(_chunks(*texts), user, document_id, "T", "pdf", check)


def _count(client):
    return client.count(vector_store._collection_name()).count


def _search(scope):
    found = vector_store.search_candidates(["alpha"], "user", filters={"document_ids": scope})
    return {doc.metadata["document_id"] for doc in found}


def test_reindexing_replaces_leftovers_of_a_crashed_attempt(store):
    assert _replace("d:1", "alpha one", "alpha two", "alpha three") == 3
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
        def invoke(self, state):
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
        {"messages": [HumanMessage(content="q")], "session_id": "u", "document_scope": scope}
    )
    assert seen["papers"] == papers


def _environment(monkeypatch, **values):
    monkeypatch.setattr("backend.config.load_dotenv", lambda: None)
    base = {"GROQ_API_KEY": "g", "QDRANT_API_KEY": "q", "TAVILY_API_KEY": "t", "ASSET_STORE": "local"}
    for name, value in {**base, **values}.items():
        monkeypatch.setenv(name, value)


def test_worker_does_not_need_the_web_search_key(monkeypatch):
    _environment(monkeypatch, QDRANT_URL="https://q.example.test", TAVILY_API_KEY="")
    with pytest.raises(ConfigurationError, match="TAVILY"):
        load_settings()
    monkeypatch.setenv("PAPEER_ROLE", "worker")
    assert load_settings().tavily_api_key == ""


@pytest.mark.parametrize(
    ("env", "url", "allowed"),
    [
        ("local", "http://qdrant:6333", True),
        ("local", "http://qdrant.example.test", False),
        ("production", "http://qdrant:6333", False),
    ],
)
def test_plain_http_qdrant_only_works_in_the_local_stack(monkeypatch, env, url, allowed):
    _environment(monkeypatch, QDRANT_URL=url, PAPEER_ENV=env)
    if allowed:
        assert load_settings().qdrant_url == url
    else:
        with pytest.raises(ConfigurationError, match="HTTPS"):
            load_settings()
