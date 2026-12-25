"""The models a question uses load once per process, at start-up."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend import api, vector_store
from backend.embeddings import text_embeddings, visual_embeddings
from backend.retrieval import warm_up


@pytest.fixture
def unloaded(monkeypatch):
    """Fresh model slots and loaders that count how often they run."""
    loads = {"text": 0, "reranker": 0}

    class Text:
        def __init__(self, _name):
            time.sleep(0.05)  # long enough for a second caller to arrive
            loads["text"] += 1

        def encode(self, values, **_kwargs):
            return np.array([[float(len(value))] for value in values])

    class Reranker:
        def __init__(self, _name):
            time.sleep(0.05)
            loads["reranker"] += 1

        def predict(self, pairs):
            return [float(len(doc)) for _query, doc in pairs]

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Text)
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", Reranker)
    monkeypatch.setattr(text_embeddings, "_model", None)
    monkeypatch.setattr(vector_store, "_reranker", None)
    monkeypatch.setattr(vector_store, "_embeddings", None)
    return loads


def test_each_model_loads_once_however_many_questions_ask(unloaded):
    threads = [
        threading.Thread(target=warm_up.warm_up_models, args=(SimpleNamespace(enable_image_embeddings=False),)),
        *(threading.Thread(target=vector_store._get_embeddings().embed_query, args=("q",)) for _ in range(3)),
        *(threading.Thread(target=vector_store.get_reranker) for _ in range(3)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    vector_store._get_embeddings().embed_documents(["another question"])
    assert unloaded == {"text": 1, "reranker": 1}


def test_different_models_never_load_at_the_same_time(monkeypatch):
    """Two threads inside transformers at once make one of the loads fail."""
    import sentence_transformers
    import transformers

    from backend import guardrails

    loading, most = [], []

    def load(*_args, **_kwargs):
        loading.append(1)
        most.append(len(loading))
        time.sleep(0.05)
        loading.pop()
        return SimpleNamespace(eval=lambda: None)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", load)
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load)
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification, "from_pretrained", load
    )
    monkeypatch.setattr(text_embeddings, "_model", None)
    monkeypatch.setattr(vector_store, "_reranker", None)
    threads = [
        threading.Thread(target=target)
        for target in (
            guardrails.LocalPromptGuard("guard")._load,
            text_embeddings.get_text_embedder,
            vector_store.get_reranker,
        )
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(most) == 4
    assert max(most) == 1


def test_main_and_figure_indexes_share_one_text_model(unloaded):
    vector_store._get_embeddings().embed_query("q")
    text_embeddings.embed_texts(["figure caption"])
    assert unloaded["text"] == 1


def test_line_breaks_become_spaces_as_in_the_stored_vectors(unloaded, monkeypatch):
    seen = []
    monkeypatch.setattr(
        vector_store, "embed_texts", lambda texts: seen.extend(texts) or [[0.0]] * len(texts)
    )
    embeddings = vector_store._get_embeddings()
    embeddings.embed_documents(["a\nb"])
    embeddings.embed_query("c\nd")
    assert seen == ["a b", "c d"]


def test_visual_model_loads_only_when_figures_are_searched_by_image(unloaded, monkeypatch):
    visual = []
    monkeypatch.setattr(visual_embeddings, "embed_visual_texts", lambda texts: visual.append(texts))
    warm_up.warm_up_models(SimpleNamespace(enable_image_embeddings=False))
    assert visual == []
    warm_up.warm_up_models(SimpleNamespace(enable_image_embeddings=True))
    assert visual == [["warm-up"]]


def test_warm_up_never_raises(monkeypatch, caplog):
    def fail(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(text_embeddings, "embed_texts", fail)
    monkeypatch.setattr(vector_store, "get_reranker", fail)
    monkeypatch.setattr(visual_embeddings, "embed_visual_texts", fail)
    warm_up.warm_up_models(SimpleNamespace(enable_image_embeddings=True))
    assert caplog.text.count("did not load (OSError)") == 3


def test_api_start_up_loads_the_models(monkeypatch):
    from backend import guardrails

    started = []
    done = threading.Event()
    settings = SimpleNamespace(enable_image_embeddings=False)
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(guardrails, "warm_up", lambda s: started.append(("guard", s)))

    def models(s):
        started.append(("models", s))
        done.set()

    monkeypatch.setattr(warm_up, "warm_up_models", models)

    async def run():
        async with api._lifespan(api.app):
            pass

    asyncio.run(run())
    assert done.wait(5)
    assert ("models", settings) in started


@pytest.mark.parametrize(
    ("queues", "expected"),
    [({"cpu", "io"}, ["embeddings", "guard"]), ({"io"}, []), ({"vision"}, []), ({"ocr"}, [])],
)
def test_only_the_cpu_worker_loads_models_at_start_up(monkeypatch, queues, expected):
    from backend import guardrails, worker

    loaded = []
    monkeypatch.setattr(worker, "load_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(text_embeddings, "embed_texts", lambda _t: loaded.append("embeddings"))
    monkeypatch.setattr(guardrails, "warm_up", lambda _s: loaded.append("guard"))

    worker._warm_up(frozenset(queues))
    assert loaded == expected


def test_worker_warm_up_never_raises(monkeypatch, caplog):
    from backend import worker

    def fail():
        raise OSError("no settings")

    monkeypatch.setattr(worker, "load_settings", fail)
    worker._warm_up(frozenset({"cpu", "io"}))
    assert "Models did not load yet (OSError)" in caplog.text


def test_starting_a_worker_process_warms_it_up(monkeypatch):
    from celery import signals

    from backend import worker

    started = threading.Event()
    monkeypatch.setattr(worker, "_warm_up", lambda _queues: started.set())
    signals.worker_process_init.send(sender=None)
    assert started.wait(5)
