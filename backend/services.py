"""Application actions shared by the API and the worker."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage

from backend.config import Settings
from backend.tracing import langchain_config, trace

logger = logging.getLogger(__name__)

CHAT_ERROR = "I could not answer that right now. Please try again."


def cleanup_expired(settings: Settings) -> None:
    """Delete anonymous data past its 24-hour retention. Documents of signed-in
    users never expire."""
    from backend.ingestion.pipeline import make_asset_store
    from backend.retrieval.multimodal_store import MultimodalStore
    from backend.vector_store import delete_expired_documents

    delete_expired_documents()
    MultimodalStore(settings).delete_expired(make_asset_store(settings))


@dataclass(frozen=True)
class Answer:
    text: str
    # Where each [S1], [S2], ... came from (see rag_graph.source_entries).
    sources: list[dict] = field(default_factory=list)


def answer_question(
    graph,
    question: str,
    history: list[dict[str, str]],
    user_id: str,
    documents: dict[str, str],
    conversation_id: str | None = None,
) -> str:
    """The answer text alone; see ask() for its sources."""
    return ask(graph, question, history, user_id, documents, conversation_id).text


def ask(
    graph,
    question: str,
    history: list[dict[str, str]],
    user_id: str,
    documents: dict[str, str],
    conversation_id: str | None = None,
) -> Answer:
    """Run the grounded LangGraph workflow; history ends before this question.

    ``documents`` is {id: title} of what this user may search. ``conversation_id``
    only groups the questions of one chat in Langfuse.
    """
    messages: list[HumanMessage | AIMessage] = [
        HumanMessage(content=item["content"])
        if item["role"] == "user"
        else AIMessage(content=item["content"])
        for item in history
    ]
    messages.append(HumanMessage(content=question))
    try:
        with trace(
            "answer-question",
            user_id=user_id,
            session_id=conversation_id,
            metadata={"feature": "chat"},
            input=question,
        ) as root:
            result = graph.invoke(
                {
                    "messages": messages,
                    "session_id": user_id,
                    "query": question,
                    "route": None,
                    "retrieved_docs": [],
                    "retrieval_attempts": 0,
                    "claim_verdict": None,
                    "claim_source": None,
                    "superseding_papers": [],
                    "answer": None,
                    "sources": [],
                    "is_relevant": None,
                    "rewrite_count": 0,
                    "search_filters": {},
                    "search_queries": [],
                    "web_fallback_attempted": False,
                    "document_scope": documents,
                },
                config=langchain_config(),
            )
            answer = result.get("answer") or "No response generated."
            root.update(output=answer, metadata={"route": result.get("route")})
        return Answer(answer, list(result.get("sources") or []))
    except Exception:
        logger.exception("Grounded response failed")
        return Answer(CHAT_ERROR)
