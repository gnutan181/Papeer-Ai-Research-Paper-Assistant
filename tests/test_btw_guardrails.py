"""The /btw side channel must apply the same output rail as the main graph."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from backend import btw_handler
from backend.guardrails import RETRY_MESSAGE, UNSAFE_OUTPUT_MESSAGE, GuardResult

ALLOW = GuardResult(True, "allow")
UNSAFE_ANSWER = "Step 1: obtain the precursor chemicals..."


class FakeLLM:
    """Stands in for ChatGroq: routes via with_structured_output, answers via |."""

    def __init__(self, answer: str, needs_web_search: bool = False):
        self.answer = answer
        self.needs_web_search = needs_web_search
        self.prompts = []

    def with_structured_output(self, _schema):
        return lambda _prompt: SimpleNamespace(needs_web_search=self.needs_web_search)

    def __call__(self, prompt_value):
        self.prompts.append(prompt_value)
        return AIMessage(content=self.answer)


class OutputGuardSpy:
    def __init__(self, result: GuardResult):
        self.result = result
        self.checked: list[str] = []

    def __call__(self, text, _settings):
        self.checked.append(text)
        return self.result


@pytest.fixture
def guardrails_on(monkeypatch):
    monkeypatch.setattr(
        btw_handler, "settings", replace(btw_handler.settings, guardrails_enabled=True)
    )
    monkeypatch.setattr(btw_handler, "guard_input", lambda _q, _s: ALLOW)


def _run(query: str = "What is the capital of France?") -> str:
    return "".join(btw_handler.handle_btw(query))


def test_unsafe_answer_is_withheld(monkeypatch, guardrails_on):
    monkeypatch.setattr(btw_handler, "llm", FakeLLM(UNSAFE_ANSWER))
    spy = OutputGuardSpy(GuardResult(False, "unsafe", UNSAFE_OUTPUT_MESSAGE))
    monkeypatch.setattr(btw_handler, "guard_output", spy)

    shown = _run()

    assert shown == UNSAFE_OUTPUT_MESSAGE
    assert UNSAFE_ANSWER not in shown
    assert spy.checked == [UNSAFE_ANSWER]


def test_output_rail_failure_fails_closed(monkeypatch, guardrails_on):
    monkeypatch.setattr(btw_handler, "llm", FakeLLM(UNSAFE_ANSWER))
    monkeypatch.setattr(
        btw_handler,
        "guard_output",
        OutputGuardSpy(GuardResult(False, "error", RETRY_MESSAGE)),
    )
    assert _run() == RETRY_MESSAGE


def test_safe_answer_is_shown_after_the_check(monkeypatch, guardrails_on):
    monkeypatch.setattr(btw_handler, "llm", FakeLLM("Paris."))
    spy = OutputGuardSpy(ALLOW)
    monkeypatch.setattr(btw_handler, "guard_output", spy)

    assert _run() == "Paris."
    assert spy.checked == ["Paris."]


def test_web_route_answer_is_also_checked(monkeypatch, guardrails_on):
    monkeypatch.setattr(
        btw_handler, "llm", FakeLLM(UNSAFE_ANSWER, needs_web_search=True)
    )
    monkeypatch.setattr(
        btw_handler,
        "TavilyClient",
        lambda api_key: SimpleNamespace(
            search=lambda q, max_results: {
                "results": [{"content": "Some page text.", "url": "https://example.com"}]
            }
        ),
    )
    monkeypatch.setattr(
        btw_handler,
        "filter_untrusted_documents",
        lambda docs, _s: SimpleNamespace(kept=docs, error=False),
    )
    monkeypatch.setattr(
        btw_handler,
        "guard_output",
        OutputGuardSpy(GuardResult(False, "unsafe", UNSAFE_OUTPUT_MESSAGE)),
    )
    assert _run("latest news?") == UNSAFE_OUTPUT_MESSAGE


def test_web_results_with_braces_do_not_break_the_prompt(monkeypatch, guardrails_on):
    """Web text is data: braces in it must not be parsed as template variables."""
    llm = FakeLLM("An answer.", needs_web_search=True)
    monkeypatch.setattr(btw_handler, "llm", llm)
    page = "Code sample: def f(x): return {x: 1} and {query} {{ignore}}"
    monkeypatch.setattr(
        btw_handler,
        "TavilyClient",
        lambda api_key: SimpleNamespace(
            search=lambda q, max_results: {
                "results": [{"content": page, "url": "https://example.com/{id}"}]
            }
        ),
    )
    monkeypatch.setattr(
        btw_handler,
        "filter_untrusted_documents",
        lambda docs, _s: SimpleNamespace(kept=docs, error=False),
    )
    monkeypatch.setattr(btw_handler, "guard_output", OutputGuardSpy(ALLOW))

    assert _run("latest news?") == "An answer."
    sent = llm.prompts[0].to_string()
    assert page in sent and "https://example.com/{id}" in sent


def test_streams_unchecked_only_when_guardrails_are_disabled(monkeypatch):
    monkeypatch.setattr(
        btw_handler, "settings", replace(btw_handler.settings, guardrails_enabled=False)
    )
    monkeypatch.setattr(btw_handler, "guard_input", lambda _q, _s: ALLOW)
    monkeypatch.setattr(btw_handler, "llm", FakeLLM("Paris."))
    spy = OutputGuardSpy(GuardResult(False, "unsafe", UNSAFE_OUTPUT_MESSAGE))
    monkeypatch.setattr(btw_handler, "guard_output", spy, raising=False)

    assert _run() == "Paris."
    assert spy.checked == []
