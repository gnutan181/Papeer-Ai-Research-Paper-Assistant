from typing import Literal

from pydantic import BaseModel, Field


class BtwRouteDecision(BaseModel):
    needs_web_search: bool


class RouterDecision(BaseModel):
    route: Literal["retrieve", "web_search", "verify_claim", "direct_answer"]
    # Filled for "retrieve" so the graph needs no separate query-expansion call.
    search_queries: list[str] = Field(default_factory=list)


class RelevancyDecision(BaseModel):
    is_relevant: bool
    reason: str


class MetadataFilters(BaseModel):
    """Only explicit user constraints become retrieval filters."""

    document_title: str | None = None
    source_type: Literal["pdf", "web", "txt", "markdown"] | None = None
    page_number: int | None = None


class QueryVariants(BaseModel):
    queries: list[str]


class QueryRewrite(BaseModel):
    query: str
    variants: list[str] = Field(default_factory=list)


class SupersedingPaper(BaseModel):
    title: str
    url: str
    summary: str


class ClaimVerificationResult(BaseModel):
    is_superseded: bool
    verdict_summary: str
    superseding_papers: list[SupersedingPaper]
