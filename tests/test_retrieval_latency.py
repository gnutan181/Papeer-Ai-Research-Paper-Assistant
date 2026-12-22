"""A question's Qdrant round trips run at the same time and are not repeated."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from qdrant_client.models import VectorParams

from backend import vector_store
from backend.retrieval import multimodal_store, orchestration


def test_collection_is_checked_once_per_client(monkeypatch):
    calls = []

    class Client:
        def collection_exists(self, _name):
            calls.append("exists")
            return True

        def get_collection(self, _name):
            calls.append("get")
            vectors = VectorParams(size=vector_store.EMBEDDING_DIM, distance="Cosine")
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)))

    first, second = Client(), Client()
    current = {"client": first}
    monkeypatch.setattr(vector_store, "_get_client", lambda: current["client"])
    monkeypatch.setattr(vector_store, "_collection_ready", None)
    monkeypatch.setattr(vector_store, "_collection_name", lambda: "papers")
    for _ in range(3):
        vector_store._ensure_collection()
    assert calls == ["exists", "get"]
    current["client"] = second  # a new client (after a reset) is checked again
    vector_store._ensure_collection()
    assert calls == ["exists", "get", "exists", "get"]


def test_both_indexes_and_all_searches_run_at_the_same_time(monkeypatch):
    # Each search waits until every other one has started: run one after
    # another, they would time out instead.
    started = threading.Barrier(3, timeout=5)

    def search(source):
        def run(query, *_args):
            started.wait()
            return [SimpleNamespace(page_content=f"{source} {query}", metadata={"point_id": source})]

        return run

    monkeypatch.setattr(vector_store, "_ensure_collection", lambda: None)
    monkeypatch.setattr(vector_store, "_dense_search", search("dense"))
    monkeypatch.setattr(vector_store, "_lexical_search", search("bm25"))
    monkeypatch.setattr(vector_store, "rerank_documents", lambda _q, docs, limit: docs[:limit])
    monkeypatch.setattr(orchestration, "rerank_documents", lambda _q, docs, limit: docs[:limit])

    class Multimodal:
        def search_many(self, *_args, **_kwargs):
            started.wait()
            return []

    docs = orchestration.retrieve_uploaded_evidence(
        ["q"], "s", SimpleNamespace(), multimodal_factory=lambda _s: Multimodal()
    )
    assert docs  # nothing timed out


def test_figure_store_reuses_one_connection(monkeypatch):
    made = []
    monkeypatch.setattr(multimodal_store, "QdrantClient", lambda **kw: made.append(kw) or object())
    multimodal_store.shared_client.cache_clear()
    settings = SimpleNamespace(qdrant_url="https://q.test", qdrant_api_key="k")
    first = multimodal_store.MultimodalStore(settings).client
    second = multimodal_store.MultimodalStore(settings).client
    assert first is second and len(made) == 1
    multimodal_store.shared_client.cache_clear()
