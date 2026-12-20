"""Langfuse traces of questions: one trace for each question a user asks.

Without LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY everything here does nothing,
and a tracing problem never reaches the user. Unlike the logs, traces hold the
question, the retrieved passages and the answer; see "Tracing" in the README.

Only code inside ``trace()`` is recorded. Upload scans and evaluation scripts use
the same models outside of one, so they send nothing.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

_in_trace: ContextVar[bool] = ContextVar("in_langfuse_trace", default=False)

# Values are JSON inside span attributes, so an escape such as \n can stand
# directly before an address. It is kept: removing half of it breaks the JSON.
_EMAIL = re.compile(
    r"(\\[nrtbf]|\\u[0-9a-fA-F]{4})?[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+"
)
_KEY = re.compile(
    r"\b(?:gsk_|sk-|pk-lf-|tvly-|hf_|sb_secret_|AKIA|AIza)[\w-]{12,}"
    r"|\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}"
)


# Steps without children that only repeat what their neighbours show: filled-in
# prompts, parsed replies, and the graph's routing functions.
_NOISE = {
    "ChatPromptTemplate",
    "PydanticToolsParser",
    "PydanticOutputParser",
    "after_guarded_start",
    "route_query",
    "agent_routing",
    "after_relevancy_routing",
    "after_query_rewrite_routing",
}


def redact(text: str) -> str:
    """Remove email addresses and anything that looks like an access key."""
    return _KEY.sub("[key]", _EMAIL.sub(r"\1[email]", text))


def _mask(*, params) -> object:
    """Runs on the exporter's thread, just before spans leave this process."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        changed = {
            key: clean
            for key, value in span.attributes.items()
            if isinstance(value, str) and (clean := redact(value)) != value
        }
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)


@lru_cache(maxsize=1)
def _client():
    """The Langfuse client, or None when it is not configured."""
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not public_key or not secret_key:
        return None
    try:
        from langfuse import Langfuse
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider

        return Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=os.getenv("LANGFUSE_BASE_URL", "").strip() or None,
            environment=os.getenv("PAPEER_ENV", "").strip().lower() or "development",
            mask_otel_spans=_mask,
            should_export_span=lambda span: span.name not in _NOISE,
            # Its own provider. The shared one would send these texts to
            # OTEL_EXPORTER_OTLP_ENDPOINT, and job spans to Langfuse.
            tracer_provider=TracerProvider(
                resource=Resource.create({"service.name": "papeer-api"})
            ),
        )
    except Exception as exc:  # noqa: BLE001 - questions must work without tracing
        logger.warning("Langfuse tracing is off (%s)", type(exc).__name__)
        return None


class _Nothing:
    """Stands in for an observation while nothing is recorded."""

    def update(self, **_fields: object) -> None:
        pass


@contextmanager
def _observation(name: str, as_type: str, fields: dict[str, Any]) -> Iterator[Any]:
    with _client().start_as_current_observation(
        name=name, as_type=as_type, **fields
    ) as observation:
        try:
            yield observation
        except Exception as exc:
            observation.update(level="ERROR", status_message=type(exc).__name__)
            raise


@contextmanager
def trace(
    name: str,
    *,
    as_type: str = "chain",
    user_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, str] | None = None,
    **fields: Any,
) -> Iterator[Any]:
    """Record one unit of work, such as a question, as a trace of its own."""
    if _client() is None:
        yield _Nothing()
        return
    from langfuse import propagate_attributes

    from backend.observability import current_correlation_id

    token = _in_trace.set(True)
    try:
        with (
            propagate_attributes(
                trace_name=name,
                user_id=user_id,
                session_id=session_id,
                # Finds the log lines of the same request.
                metadata={"correlation_id": current_correlation_id(), **(metadata or {})},
            ),
            _observation(name, as_type, fields) as root,
        ):
            yield root
    finally:
        _in_trace.reset(token)


@contextmanager
def observe(name: str, as_type: str = "span", **fields: Any) -> Iterator[Any]:
    """Record one step of the current trace; does nothing outside of one."""
    if not _in_trace.get():
        yield _Nothing()
        return
    with _observation(name, as_type, fields) as observation:
        yield observation


def langchain_config() -> dict:
    """Config for invoke() that records LangChain and LangGraph steps."""
    if not _in_trace.get():
        return {}
    try:
        from langfuse.langchain import CallbackHandler

        # One for each run: a handler keeps the state of the run it follows.
        key = os.environ["LANGFUSE_PUBLIC_KEY"].strip()
        return {"callbacks": [CallbackHandler(public_key=key)]}
    except Exception as exc:  # noqa: BLE001
        logger.warning("LangChain steps are not traced (%s)", type(exc).__name__)
        return {}


def named(llm: Any, name: str) -> Any:
    """The same model under the name of its task, instead of "ChatGroq"."""
    return llm.model_copy(update={"name": name}) if isinstance(llm, BaseChatModel) else llm


def describe(docs: list[Document]) -> list[dict]:
    """Retrieved passages as a reviewer needs them."""
    keys = ("document_title", "page_number", "source_url", "content_type", "document_id")
    return [
        {
            "content": doc.page_content,
            **{key: doc.metadata[key] for key in keys if doc.metadata.get(key)},
        }
        for doc in docs
    ]


def in_one_context(chunks: Generator[str, None, None]) -> Generator[str, None, None]:
    """Run every step of a generator in the same context.

    Starlette may run each step of a streamed response in a different thread and
    context, where the current trace would be lost between two chunks.
    """
    context, done = copy_context(), object()
    try:
        while (chunk := context.run(next, chunks, done)) is not done:
            yield chunk
    finally:
        context.run(chunks.close)


def in_this_context(function: Callable) -> Callable:
    """``function`` for a thread pool, whose threads do not inherit the context."""
    contexts = copy_context()
    return lambda *args: contexts.copy().run(function, *args)
