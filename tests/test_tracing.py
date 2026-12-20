"""Langfuse traces: off without keys, nested correctly, and free of secrets."""

from __future__ import annotations

import json
import threading

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, MessagesState, StateGraph

from backend import services, tracing


@pytest.fixture
def spans(monkeypatch):
    """Record with a real client whose spans stay in memory."""
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    key = f"pk-lf-test-{id(exporter)}"
    client = Langfuse(
        public_key=key,
        secret_key="sk-lf-test",
        base_url="http://127.0.0.1:1",
        mask_otel_spans=tracing._mask,
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
    )
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", key)
    monkeypatch.setattr(tracing, "_client", lambda: client)

    def finished():
        client.flush()
        return {span.name: span for span in exporter.get_finished_spans()}

    return finished


def _graph():
    def step(_state):
        with tracing.observe("search", "retriever", input="q") as found:
            found.update(output=[])
        model = tracing.named(FakeListChatModel(responses=["42"]), "generate-answer")
        return {"messages": [model.invoke("q")]}

    graph = StateGraph(MessagesState)
    graph.add_node("work", step)
    graph.add_edge(START, "work")
    graph.add_edge("work", END)
    return graph.compile()


def test_nothing_is_recorded_without_keys():
    tracing._client.cache_clear()
    assert tracing._client() is None
    with tracing.trace("question", input="q") as root, tracing.observe("step") as step:
        root.update(output="a")
        step.update(output="a")
        assert tracing.langchain_config() == {}


def test_steps_outside_a_trace_are_not_recorded(spans):
    with tracing.observe("scan-upload", "guardrail", input="page text"):
        pass
    assert spans() == {}


def test_a_question_is_one_nested_trace(spans):
    services.answer_question(_graph(), "What is it?", [], "user-1", {}, conversation_id="chat-1")
    found = spans()
    root = found["answer-question"]
    assert root.parent is None
    assert root.attributes["langfuse.observation.input"] == "What is it?"
    assert len({span.context.trace_id for span in found.values()}) == 1
    for name in ("search", "generate-answer"):
        assert found[name].parent.span_id == found["work"].context.span_id
        assert found[name].attributes["user.id"] == "user-1"
        assert found[name].attributes["session.id"] == "chat-1"


def test_a_failed_question_is_marked(spans):
    class Broken:
        def invoke(self, *_args, **_kwargs):
            raise RuntimeError("boom")

    answer = services.answer_question(Broken(), "q", [], "user-1", {})
    assert answer == services.CHAT_ERROR
    attributes = spans()["answer-question"].attributes
    assert attributes["langfuse.observation.level"] == "ERROR"
    assert attributes["langfuse.observation.status_message"] == "RuntimeError"


def test_a_stream_keeps_its_trace_across_threads(spans):
    def answer():
        with tracing.trace("streamed"):
            yield "a"
            with tracing.observe("second"):
                yield "b"

    chunks, received = tracing.in_one_context(answer()), []
    for _ in range(3):  # as Starlette does: each step may run in another thread
        thread = threading.Thread(target=lambda: received.extend([next(chunks, None)]))
        thread.start()
        thread.join()
    assert received == ["a", "b", None]
    found = spans()
    assert found["second"].parent.span_id == found["streamed"].context.span_id


def test_secrets_and_addresses_are_masked(spans):
    with tracing.trace("question", input={"text": "Hi\nada@example.org gsk_" + "a" * 30}):
        pass
    sent = spans()["question"].attributes["langfuse.observation.input"]
    assert json.loads(sent) == {"text": "Hi\n[email] [key]"}
