"""/btw must use the shared LLM factory (timeout + Portkey), like the main graph."""

from __future__ import annotations

import importlib
from dataclasses import replace

from backend import btw_handler, llm as llm_module
from backend.config import Settings


def _settings(**overrides) -> Settings:
    return replace(Settings("g", "https://qdrant.example.test", "q", "t"), **overrides)


def test_btw_builds_its_model_with_make_llm(monkeypatch):
    sentinel = object()
    calls = []

    def fake_make_llm(settings=None):
        calls.append(settings)
        return sentinel

    monkeypatch.setattr(llm_module, "make_llm", fake_make_llm)
    try:
        reloaded = importlib.reload(btw_handler)
        assert reloaded.llm is sentinel
        assert calls == [reloaded.settings]
    finally:
        monkeypatch.undo()
        importlib.reload(btw_handler)


def test_btw_no_longer_constructs_chatgroq_directly():
    source = importlib.util.find_spec("backend.btw_handler").origin
    with open(source, encoding="utf-8") as file:
        code = file.read()
    assert "ChatGroq(" not in code


def test_direct_groq_has_a_request_timeout():
    model = llm_module.make_llm(_settings(portkey_api_key=""))
    assert type(model).__name__ == "ChatGroq"
    assert model.request_timeout == 45


def test_portkey_gateway_is_used_when_configured():
    model = llm_module.make_llm(
        _settings(portkey_api_key="pk-test", portkey_provider="@production-groq")
    )
    assert type(model).__name__ == "ChatOpenAI"
    assert str(model.openai_api_base).startswith(llm_module.PORTKEY_GATEWAY_URL)
    assert model.default_headers["x-portkey-provider"] == "@production-groq"
    assert model.request_timeout == 45
