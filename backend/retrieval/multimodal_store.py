"""Versioned named-vector Qdrant collection; legacy collection remains untouched."""

from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    DatetimeRange,
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    IsEmptyCondition,
    MatchAny,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from backend.citations.formatter import citation_label
from backend.config import Settings
from backend.embeddings.text_embeddings import embed_texts
from backend.embeddings.visual_embeddings import (
    embed_images,
    embed_visual_texts,
)
from backend.ingestion.element_schema import DocumentElement
from backend.retrieval.fusion import (
    deduplicate_hits,
    reciprocal_rank_fusion,
)
from backend.retrieval.models import RetrievalHit

# These are model architecture dimensions, not probes.  Keeping them static
# lets an empty/disabled visual collection initialize without loading SigLIP.
TEXT_VECTOR_DIMENSION = 384
VISUAL_VECTOR_DIMENSION = 768

# Matches backend.vector_store.DOCUMENT_TTL, the retention promised in the UI.
DOCUMENT_TTL = timedelta(hours=24)

logger = logging.getLogger(__name__)
# The client and collection already checked, so a page batch skips three round trips.
_collection_ready: tuple[QdrantClient, str] | None = None


def point_id(session_id: str, element_id: str) -> str:
    """Stable per-session point ID.

    element_id is derived from the file's content, so two visitors uploading the
    same file produce the same element_id. Scoping the point ID by session keeps
    each visitor's copy separate instead of the second upload overwriting the
    first; re-indexing within one session still upserts in place.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{element_id}"))


def session_filter(session_id: str) -> Filter:
    return Filter(
        must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
    )


@lru_cache(maxsize=4)
def shared_client(url: str | None, api_key: str | None) -> QdrantClient:
    """One client per process, so a question reuses its open connection
    instead of starting a new one (a TLS handshake to Qdrant Cloud)."""
    return QdrantClient(url=url, api_key=api_key, timeout=30)


class MultimodalStore:
    def __init__(self, settings: Settings, client: QdrantClient | None = None) -> None:
        self.settings, self.client = (
            settings,
            client or shared_client(settings.qdrant_url, settings.qdrant_api_key),
        )
        self._retention_indexes_ready = False

    def ensure_collection(
        self, text_dim: int | None = None, visual_dim: int | None = None
    ) -> None:
        global _collection_ready
        name = self.settings.multimodal_collection
        ready = _collection_ready
        if ready is not None and ready[0] is self.client and ready[1] == name:
            return
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config={
                    "text_dense": VectorParams(
                        size=text_dim or TEXT_VECTOR_DIMENSION, distance=Distance.COSINE
                    ),
                    "visual_dense": VectorParams(
                        size=visual_dim or VISUAL_VECTOR_DIMENSION,
                        distance=Distance.COSINE,
                    ),
                },
            )
            for field in ("session_id", "document_id", "element_id", "parent_id"):
                self.client.create_payload_index(name, field, PayloadSchemaType.KEYWORD)
        self._ensure_retention_indexes()
        _collection_ready = (self.client, name)

    def _ensure_retention_indexes(self) -> None:
        """Indexes used by expiry and asset cleanup; also added to older collections."""
        if self._retention_indexes_ready:
            return
        name = self.settings.multimodal_collection
        self.client.create_payload_index(name, "expires_at", PayloadSchemaType.DATETIME)
        self.client.create_payload_index(name, "image_key", PayloadSchemaType.KEYWORD)
        self._retention_indexes_ready = True

    def index(
        self,
        elements: list[DocumentElement],
        asset_store: Any | None = None,
        document_title: str | None = None,
        source_type: str | None = None,
        expires_at: datetime | None = None,
        embedded: tuple[dict[str, list[float]], dict[str, list[float]]] | None = None,
    ) -> None:
        """Store elements. ``embedded`` is an earlier result of embed()."""
        text_map, visual_map = embedded or self.embed(elements, asset_store)
        self.ensure_collection(
            len(next(iter(text_map.values()))) if text_map else None,
            len(next(iter(visual_map.values()))) if visual_map else None,
        )
        # Same 24-hour retention as the text collection (vector_store.DOCUMENT_TTL).
        expiry = (expires_at or datetime.now(UTC) + DOCUMENT_TTL).isoformat()
        points = []
        for element in elements:
            vectors = {}
            if element.element_id in text_map:
                vectors["text_dense"] = text_map[element.element_id]
            if element.element_id in visual_map:
                vectors["visual_dense"] = visual_map[element.element_id]
            if vectors:
                points.append(
                    PointStruct(
                        id=point_id(element.session_id, element.element_id),
                        vector=vectors,
                        payload={
                            **element.payload(),
                            "document_title": document_title or element.source_filename,
                            "source_type": source_type or element.extraction_method,
                            "expires_at": expiry,
                        },
                    )
                )
        if points:
            self.client.upsert(
                self.settings.multimodal_collection, points=points, wait=True
            )

    def embed(
        self, elements: list[DocumentElement], asset_store: Any | None = None
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        """Text and image vectors by element id."""
        textable = [element for element in elements if element.searchable_text()]
        texts = (
            embed_texts([element.searchable_text() for element in textable])
            if textable
            else []
        )
        text_map = dict(zip((item.element_id for item in textable), texts, strict=True))
        visual_map: dict[str, list[float]] = {}
        if self.settings.enable_image_embeddings and asset_store:
            visual_items = [item for item in elements if item.image_key]
            if visual_items:
                visual_map = dict(
                    zip(
                        (item.element_id for item in visual_items),
                        embed_images(
                            [asset_store.get(item.image_key) for item in visual_items]
                        ),
                        strict=True,
                    )
                )
        return text_map, visual_map

    def _metadata_filter(
        self, session_id: str, filters: dict[str, Any] | None = None
    ) -> Filter:
        conditions = list(session_filter(session_id).must or [])
        for field in ("document_title", "source_type", "page_number"):
            if (value := (filters or {}).get(field)) is not None:
                conditions.append(
                    FieldCondition(key=field, match=MatchValue(value=value))
                )
        if (document_ids := (filters or {}).get("document_ids")) is not None:
            conditions.append(
                FieldCondition(key="document_id", match=MatchAny(any=document_ids))
            )
        return Filter(must=conditions)

    def _query(
        self,
        vector: list[float],
        using: str,
        session_id: str,
        limit: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        response = self.client.query_points(
            collection_name=self.settings.multimodal_collection,
            query=vector,
            using=using,
            query_filter=self._metadata_filter(session_id, filters),
            limit=limit,
            with_payload=True,
        )
        result = []
        for index, point in enumerate(response.points, 1):
            p = point.payload or {}
            result.append(
                RetrievalHit(
                    element_id=p["element_id"],
                    content_type=p.get("content_type", "text"),
                    page_number=p.get("page_number", 1),
                    score=float(getattr(point, "score", 0)),
                    rank=index,
                    retrieval_sources=[using],
                    text=p.get("text") or p.get("table_markdown") or p.get("caption"),
                    image_key=p.get("image_key"),
                    citation_label=citation_label(p),
                    document_id=p.get("document_id", ""),
                    parent_id=p.get("parent_id"),
                    section_title=p.get("section_title"),
                    figure_number=p.get("figure_number"),
                    table_number=p.get("table_number"),
                    source_filename=p.get("source_filename"),
                    source_url=p.get("source_url"),
                    original_ranks={using: index},
                    original_scores={using: float(getattr(point, "score", 0))},
                    metadata=dict(p),
                )
            )
        return result

    def _has_visual_elements(
        self, session_id: str, filters: dict[str, Any] | None = None
    ) -> bool:
        """Avoid loading SigLIP when this filtered session has no images."""
        points, _ = self.client.scroll(
            collection_name=self.settings.multimodal_collection,
            scroll_filter=self._metadata_filter(session_id, filters),
            limit=10_000,
            with_payload=["image_key"],
            with_vectors=False,
        )
        return any(point.payload and point.payload.get("image_key") for point in points)

    def search_many(
        self,
        queries: list[str],
        session_id: str,
        limit: int = 6,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        """Search every query variant and both applicable named vectors.

        The Qdrant round trips run at the same time; results are fused in the
        same order as before, so the ranking is unchanged."""
        log = logging.getLogger(__name__)
        variants = list(dict.fromkeys(q.strip() for q in queries if q.strip()))

        def text(query: str) -> list[RetrievalHit]:
            return self._query(
                embed_texts([query])[0], "text_dense", session_id, limit * 3, filters
            )

        def visual(query: str) -> list[RetrievalHit]:
            return self._query(
                embed_visual_texts([query])[0], "visual_dense", session_id, limit * 3, filters
            )

        with ThreadPoolExecutor(max_workers=2 * len(variants) + 1) as pool:
            has_visual = (
                pool.submit(self._has_visual_elements, session_id, filters)
                if self.settings.enable_image_embeddings
                else None
            )
            texts = [pool.submit(text, query) for query in variants]
            search_visual = False
            if has_visual is not None:
                try:
                    search_visual = has_visual.result()
                except Exception as exc:  # noqa: BLE001 - failure must not broaden search.
                    log.warning(
                        "Multimodal visual availability check failed (%s)",
                        type(exc).__name__,
                    )
            visuals = [pool.submit(visual, query) for query in variants] if search_visual else []
            rankings: dict[str, list[RetrievalHit]] = {}
            for index in range(len(variants)):
                try:
                    rankings[f"multimodal_text:{index}"] = texts[index].result()
                except Exception as exc:  # noqa: BLE001 - one source/variant is optional.
                    log.warning(
                        "Multimodal text retrieval failed for query variant %d (%s)",
                        index,
                        type(exc).__name__,
                    )
                if visuals:
                    try:
                        rankings[f"multimodal_visual:{index}"] = visuals[index].result()
                    except Exception as exc:  # noqa: BLE001 - visual retrieval is optional.
                        log.warning(
                            "Multimodal visual retrieval failed for query variant %d (%s)",
                            index,
                            type(exc).__name__,
                        )
        return deduplicate_hits(reciprocal_rank_fusion(rankings))[:limit]

    def search(
        self,
        query: str,
        session_id: str,
        limit: int = 6,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalHit]:
        """Backward-compatible single-query entry point."""
        return self.search_many([query], session_id, limit, filters)

    def _delete_points_and_assets(
        self, selection: Filter, asset_store: Any | None
    ) -> int:
        """Delete the selected points, then any figure image no other point uses."""
        name = self.settings.multimodal_collection
        if not self.client.collection_exists(name):
            return 0
        self._ensure_retention_indexes()
        image_keys: set[str] = set()
        count = 0
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=name,
                scroll_filter=selection,
                limit=1_000,
                offset=offset,
                with_payload=["image_key"],
                with_vectors=False,
            )
            count += len(points)
            image_keys.update(
                key for point in points if (key := (point.payload or {}).get("image_key"))
            )
            if offset is None:
                break
        self.client.delete(
            collection_name=name,
            points_selector=FilterSelector(filter=selection),
            wait=True,
        )
        if asset_store is not None:
            for key in image_keys:
                # Identical images can share a key; keep it while anyone still uses it.
                still_used = self.client.count(
                    collection_name=name,
                    count_filter=Filter(
                        must=[FieldCondition(key="image_key", match=MatchValue(value=key))]
                    ),
                    exact=True,
                ).count
                if still_used:
                    continue
                try:
                    asset_store.delete(key)
                except Exception as exc:  # noqa: BLE001 - one asset must not stop cleanup.
                    logger.warning("Asset deletion failed (%s)", type(exc).__name__)
        return count

    def delete_session(self, session_id: str, asset_store: Any | None = None) -> None:
        """Erase this browser session's vectors and its figure images."""
        self._delete_points_and_assets(session_filter(session_id), asset_store)

    def delete_document(
        self, session_id: str, document_id: str, asset_store: Any | None = None
    ) -> None:
        """Erase one document's vectors and figure images; safe to repeat."""
        selection = self._metadata_filter(session_id, {"document_ids": [document_id]})
        self._delete_points_and_assets(selection, asset_store)

    def delete_expired(self, asset_store: Any | None = None) -> int:
        """Delete points past their 24-hour retention, plus their figure images.

        Points written before retention was added carry no expires_at; they are
        treated as expired so nothing is kept indefinitely.
        """
        expired = Filter(
            should=[
                FieldCondition(
                    key="expires_at", range=DatetimeRange(lt=datetime.now(UTC))
                ),
                IsEmptyCondition(is_empty=PayloadField(key="expires_at")),
            ]
        )
        return self._delete_points_and_assets(expired, asset_store)
