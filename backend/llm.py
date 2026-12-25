"""Central LLM construction."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq

from backend.config import Settings, load_settings

# The chat renders LaTeX in these delimiters (KaTeX), so a formula looks as
# it does in the paper. No braces here: prompt templates treat them as fields.
MATH_STYLE = (
    "Write mathematics in LaTeX: inline between \\( and \\), and a formula on "
    "its own line between \\[ and \\]. Give a formula exactly as the source "
    "states it, with the same symbols and names; do not simplify or rename it. "
    "Do not put formulas in code blocks."
)


def make_llm(settings: Settings | None = None) -> BaseChatModel:
    """Build the Groq chat model shared by the main graph and /btw."""
    settings = settings or load_settings()
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        timeout=45,
        max_retries=2,
        # Streamed even when the caller waits for the whole reply, so that traces
        # show the time to the first token. Groq still reports the token counts.
        streaming=True,
    )
