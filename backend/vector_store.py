"""Session-isolated storage in one Qdrant collection.

Qdrant collections are application-level resources, not chat-session resources.
Every point carries the session identifier and an expiry timestamp so anonymous
documents remain isolated and can be removed without retaining user accounts.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import (
    DatetimeRange,
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from backend.config import Settings, load_settings
from backend.embeddings.text_embeddings import TEXT_MODEL, embed_texts
from backend.guardrails import (
    SCANNED_AT_UPLOAD_KEY,
    is_prescanned,
    screen_documents_for_indexing,
)
from backend.model_loading import LOAD_LOCK

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = TEXT_MODEL
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBEDDING_DIM = 384
DOCUMENT_TTL = timedelta(hours=24)
# Documents of signed-in users are kept until deleted. A real date, rather than
# no date, keeps them safe from delete_expired() in either collection.
NEVER_EXPIRES = datetime(9999, 1, 1, tzinfo=UTC)
UPSERT_BATCH_SIZE = 32  # a page batch in one or two requests
UPSERT_MAX_ATTEMPTS = 4

_collection_lock = threading.Lock()
_embeddings: Any | None = None
_client: QdrantClient | None = None
# The client and collection already checked, so questions skip two round trips.
_collection_ready: tuple[QdrantClient, str] | None = None


def document_id_for_bytes(content: bytes) -> str:
    """Return a stable ID used to detect a repeated upload in one session."""
    return hashlib.sha256(content).hexdigest()


def _settings() -> Settings:
    return load_settings()


def _get_client() -> QdrantClient:
    global _client
    if _client is None:
        settings = _settings()
        _client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=120,
        )
    return _client


def _reset_client() -> None:
    """Discard a broken HTTP connection pool before a transport retry."""
    global _client
    client, _client = _client, None
    if client is not None:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def _upsert_batch_with_retry(
    collection_name: str,
    points: list[PointStruct],
    batch_number: int,
    ensure_owned: Callable[[], None] | None = None,
) -> None:
    """Retry only transient Qdrant transport failures.

    Point IDs are deterministic UUID5 values, so repeating an upsert after an
    uncertain disconnect overwrites the same points instead of duplicating them.
    """
    for attempt in range(1, UPSERT_MAX_ATTEMPTS + 1):
        if ensure_owned:
            ensure_owned()
        try:
            _get_client().upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )
            return
        except ResponseHandlingException:
            if attempt == UPSERT_MAX_ATTEMPTS:
                raise

            delay_seconds = 2 ** (attempt - 1)
            logger.warning(
                "Qdrant disconnected while uploading batch %d; retrying in %ds "
                "(attempt %d/%d).",
                batch_number,
                delay_seconds,
                attempt + 1,
                UPSERT_MAX_ATTEMPTS,
            )
            _reset_client()
            time.sleep(delay_seconds)


class _SharedEmbeddings:
    """The text model that figures and tables also use: one copy in memory,
    loaded once per process (``warm_up_models`` loads it at start-up).

    Line breaks become spaces, as LangChain's HuggingFaceEmbeddings did when it
    created the stored vectors, so new queries match them.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts([text.replace("\n", " ") for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _get_embeddings() -> Any:
    global _embeddings
    if _embeddings is None:
        _embeddings = _SharedEmbeddings()
    return _embeddings


def _collection_name() -> str:
    return _settings().qdrant_collection


def _ensure_collection() -> None:
    """Create and verify the sole collection before reading or writing points.

    Done once per client: later calls cost nothing."""
    global _collection_ready
    client = _get_client()
    collection_name = _collection_name()
    ready = _collection_ready
    if ready is not None and ready[0] is client and ready[1] == collection_name:
        return
    with _collection_lock:
        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIM, distance=Distance.COSINE
                ),
            )
            for field_name, field_type in (
                ("session_id", PayloadSchemaType.KEYWORD),
                ("document_id", PayloadSchemaType.KEYWORD),
                ("expires_at", PayloadSchemaType.DATETIME),
            ):
                client.create_payload_index(collection_name, field_name, field_type)
            _collection_ready = (client, collection_name)
            return

        info = client.get_collection(collection_name)
        vectors = info.config.params.vectors
        configured_dimension = (
            vectors.size if isinstance(vectors, VectorParams) else None
        )
        if configured_dimension != EMBEDDING_DIM:
            raise RuntimeError(
                f"Qdrant collection '{collection_name}' uses {configured_dimension} dimensions; "
                f"{EMBEDDING_MODEL} requires {EMBEDDING_DIM}. Create or migrate the collection first."
            )
        _collection_ready = (client, collection_name)


def _session_filter(session_id: str) -> Filter:
    return Filter(
        must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))]
    )


def _page_number(document: Document) -> int | None:
    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else document.metadata.get("page_number")


def _contextual_content(document: Document) -> str:
    """Text embedded and ranked for retrieval, keeping display text pristine."""
    return str(document.metadata.get("contextual_content") or document.page_content)


def _metadata_filter(session_id: str, filters: dict[str, Any] | None = None) -> Filter:
    conditions = list(_session_filter(session_id).must or [])
    filters = filters or {}
    if title := filters.get("document_title"):
        conditions.append(
            FieldCondition(key="document_title", match=MatchValue(value=title))
        )
    if source_type := filters.get("source_type"):
        conditions.append(
            FieldCondition(key="source_type", match=MatchValue(value=source_type))
        )
    if page_number := filters.get("page_number"):
        conditions.append(
            FieldCondition(key="page_number", match=MatchValue(value=page_number))
        )
    if (document_ids := filters.get("document_ids")) is not None:
        # Set by the server, never by the model: the documents this user may search.
        conditions.append(
            FieldCondition(key="document_id", match=MatchAny(any=document_ids))
        )
    return Filter(must=conditions)


def _document_filter(session_id: str, document_id: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(key="session_id", match=MatchValue(value=session_id)),
            FieldCondition(key="document_id", match=MatchValue(value=document_id)),
        ]
    )


def _point_to_document(point: Any) -> Document:
    payload = point.payload or {}
    return Document(
        page_content=str(payload.get("content", "")),
        metadata={
            key: value
            for key, value in payload.items()
            if key not in {"content", "contextual_content"}
        },
    )


def add_paper(
    docs: list[Document],
    session_id: str,
    document_id: str,
    document_title: str,
    source_type: str = "pdf",
) -> bool:
    """Store chunks once, returning ``False`` when the same file is already present."""
    if not docs:
        return False
    _ensure_collection()
    existing, _ = _get_client().scroll(
        collection_name=_collection_name(),
        scroll_filter=_document_filter(session_id, document_id),
        limit=1,
        with_payload=False,
    )
    if existing:
        return False
    _index_chunks(
        docs,
        session_id,
        document_id,
        document_title,
        source_type,
        expires_at=datetime.now(UTC) + DOCUMENT_TTL,
    )
    return True


def delete_document(session_id: str, document_id: str) -> None:
    """Erase one document's chunks; deleting it again changes nothing."""
    if not _get_client().collection_exists(_collection_name()):
        return
    _get_client().delete(
        collection_name=_collection_name(),
        points_selector=_document_filter(session_id, document_id),
        wait=True,
    )


def index_version(
    docs: list[Document],
    vectors: Sequence[Sequence[float]],
    session_id: str,
    document_id: str,
    document_title: str,
    source_type: str,
    ensure_owned: Callable[[], None],
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    """Add chunks of a document version with their embeddings: a version is
    stored a page batch at a time, so this never removes earlier batches.

    Every document carries its original ``chunk_index``, so a repeated run
    writes the same point ids. ``ensure_owned`` runs before each request,
    including retries, and raises when this worker must stop.
    """
    _ensure_collection()
    ensure_owned()
    points = _points(
        docs, vectors, session_id, document_id, document_title, source_type, NEVER_EXPIRES
    )
    _upsert(points, ensure_owned, on_progress)


def count_chunks(session_id: str, document_id: str) -> int:
    return (
        _get_client()
        .count(_collection_name(), count_filter=_document_filter(session_id, document_id))
        .count
    )


MAX_LISTED_CHUNKS = 5000


def list_chunks(session_id: str, document_id: str) -> list[dict[str, Any]]:
    """Every stored chunk of one document version, in reading order: what a
    question can find, and the page each piece came from. Vectors are not read."""
    chunks: list[dict[str, Any]] = []
    offset = None
    while len(chunks) < MAX_LISTED_CHUNKS:
        points, offset = _get_client().scroll(
            _collection_name(),
            scroll_filter=_document_filter(session_id, document_id),
            limit=256,
            offset=offset,
            with_payload=[
                "content", "page_number", "chunk_index", "content_type", "bbox", "boxes",
                "section_title",
            ],
            with_vectors=False,
        )
        chunks += [point.payload or {} for point in points]
        if offset is None:
            break
    # By page: pages read by OCR are numbered after the others.
    chunks.sort(
        key=lambda payload: (payload.get("page_number") or 0, payload.get("chunk_index") or 0)
    )
    return [
        {
            "index": payload.get("chunk_index"),
            "page": payload.get("page_number"),
            "text": str(payload.get("content", "")),
            "type": payload.get("content_type") or "text",
            "box": payload.get("bbox"),
            "boxes": payload.get("boxes"),
            "section": payload.get("section_title"),
        }
        for payload in chunks[:MAX_LISTED_CHUNKS]
    ]


def embed_chunks(docs: list[Document]) -> list[list[float]]:
    return _get_embeddings().embed_documents([_contextual_content(doc) for doc in docs])


def _index_chunks(
    docs: list[Document],
    session_id: str,
    document_id: str,
    document_title: str,
    source_type: str,
    expires_at: datetime,
) -> None:
    # Scan each page once here instead of on every question that retrieves it.
    docs = screen_documents_for_indexing(docs, _settings())
    _upsert(
        _points(
            docs,
            embed_chunks(docs),
            session_id,
            document_id,
            document_title,
            source_type,
            expires_at,
        )
    )


def _points(
    docs: list[Document],
    vectors: Sequence[Sequence[float]],
    session_id: str,
    document_id: str,
    document_title: str,
    source_type: str,
    expires_at: datetime,
) -> list[PointStruct]:
    points = []
    for position, (document, vector) in enumerate(zip(docs, vectors, strict=True)):
        chunk_index = document.metadata.get("chunk_index", position)
        # A UUID5 gives retries a stable point ID without leaking the file hash.
        point_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{document_id}:{chunk_index}")
        )
        source_url = document.metadata.get("url") or document.metadata.get("source")
        if not isinstance(source_url, str) or not source_url.startswith(
            ("https://", "http://")
        ):
            source_url = None
        payload = {
            "content": document.page_content,
            "contextual_content": _contextual_content(document),
            "session_id": session_id,
            "document_id": document_id,
            "document_title": document_title,
            "page_number": _page_number(document),
            "chunk_index": chunk_index,
            "source_type": source_type,
            "parent_id": document.metadata.get("parent_id"),
            "parent_content": document.metadata.get("parent_content"),
            "source_url": source_url,
            # Lets an answer's source show the paper's ArXiv page and PDF.
            "arxiv_id": document.metadata.get("arxiv_id"),
            # What the chunk is and where it sits on its page, for citations
            # and for highlighting it in the PDF.
            "content_type": document.metadata.get("content_type") or "text",
            "bbox": document.metadata.get("bbox"),
            "boxes": document.metadata.get("boxes"),  # of its blocks, for highlights
            "section_title": document.metadata.get("section_title"),
            "table_number": document.metadata.get("table_number"),
            "figure_number": document.metadata.get("figure_number"),
            "expires_at": expires_at.isoformat(),
            SCANNED_AT_UPLOAD_KEY: is_prescanned(document),
        }
        points.append(PointStruct(id=point_id, vector=vector, payload=payload))
    return points


def _upsert(
    points: list[PointStruct],
    ensure_owned: Callable[[], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    for batch_number, start in enumerate(
        range(0, len(points), UPSERT_BATCH_SIZE),
        start=1,
    ):
        batch = points[start : start + UPSERT_BATCH_SIZE]
        _upsert_batch_with_retry(
            collection_name=_collection_name(),
            points=batch,
            batch_number=batch_number,
            ensure_owned=ensure_owned,
        )
        if on_progress:
            on_progress(start + len(batch), len(points))


def list_papers(session_id: str) -> list[str]:
    _ensure_collection()
    points, _ = _get_client().scroll(
        collection_name=_collection_name(),
        scroll_filter=_session_filter(session_id),
        with_payload=["document_title"],
        limit=1_000,
    )
    return list(
        dict.fromkeys(
            point.payload["document_title"]
            for point in points
            if point.payload and point.payload.get("document_title")
        )
    )


def _dense_search(
    query: str, session_id: str, filters: dict[str, Any] | None, limit: int
) -> list[Document]:
    response = _get_client().query_points(
        collection_name=_collection_name(),
        query=_get_embeddings().embed_query(query),
        query_filter=_metadata_filter(session_id, filters),
        limit=limit,
        with_payload=True,
    )
    return [_point_to_document(point) for point in response.points if point.payload]


_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")


def _tokens(value: str) -> list[str]:
    return _TOKEN_RE.findall(value.lower())


def _lexical_search(
    query: str, session_id: str, filters: dict[str, Any] | None, limit: int
) -> list[Document]:
    """Per-session BM25 over payload text.

    Anonymous sessions are deliberately bounded in the UI; this avoids a
    global inverted index that could leak or retain document terms across
    users. Qdrant remains the durable source of truth.
    """
    points, _ = _get_client().scroll(
        collection_name=_collection_name(),
        scroll_filter=_metadata_filter(session_id, filters),
        limit=10_000,
        with_payload=True,
        with_vectors=False,
    )
    if not points:
        return []
    query_terms = _tokens(query)
    if not query_terms:
        return []
    documents = [_point_to_document(point) for point in points if point.payload]
    corpus = [
        _tokens(str(point.payload.get("contextual_content", "")))
        for point in points
        if point.payload
    ]
    total = len(corpus)
    average_length = sum(map(len, corpus)) / max(total, 1)
    frequencies: dict[str, int] = {}
    for terms in corpus:
        for term in set(terms):
            frequencies[term] = frequencies.get(term, 0) + 1
    scored: list[tuple[float, int]] = []
    for index, terms in enumerate(corpus):
        term_counts: dict[str, int] = {}
        for term in terms:
            term_counts[term] = term_counts.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            if not (count := term_counts.get(term)):
                continue
            idf = math.log(
                1
                + (total - frequencies.get(term, 0) + 0.5)
                / (frequencies.get(term, 0) + 0.5)
            )
            score += (
                idf
                * (count * 2.0)
                / (
                    count
                    + 1.2 * (1 - 0.75 + 0.75 * len(terms) / max(average_length, 1))
                )
            )
        if score:
            scored.append((score, index))
    return [documents[index] for _, index in sorted(scored, reverse=True)[:limit]]


def _rrf(rankings: list[list[Document]], limit: int, k: int = 60) -> list[Document]:
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking in rankings:
        for position, document in enumerate(ranking, start=1):
            key = str(
                document.metadata.get("point_id")
                or document.metadata.get("parent_id")
                or (
                    document.metadata.get("document_id"),
                    document.metadata.get("chunk_index"),
                )
            )
            scores[key] = scores.get(key, 0.0) + 1 / (k + position)
            docs[key] = document
    return [
        docs[key]
        for key, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)[
            :limit
        ]
    ]


def search_candidates(
    queries: list[str],
    session_id: str,
    k: int = 4,
    filters: dict[str, Any] | None = None,
) -> list[Document]:
    """Return legacy hybrid candidates before global source fusion.

    Each variant/source is isolated so one unavailable embedding, Qdrant call,
    or lexical scan cannot discard candidates produced by the others.
    """
    _ensure_collection()
    searches = [
        (source_name, source, query)
        for query in dict.fromkeys(q.strip() for q in queries if q.strip())
        for source_name, source in (
            ("dense", _dense_search),
            ("bm25", _lexical_search),
        )
    ]
    if not searches:
        return []
    # Each search is a Qdrant round trip; they run at the same time and are
    # fused in their original order, so the ranking is unchanged.
    rankings: list[list[Document]] = []
    with ThreadPoolExecutor(max_workers=len(searches)) as pool:
        futures = [
            (source_name, pool.submit(source, query, session_id, filters, max(k * 4, 12)))
            for source_name, source, query in searches
        ]
        for source_name, future in futures:
            try:
                rankings.append(future.result())
            except Exception as exc:  # noqa: BLE001 - retrieve from surviving sources.
                logger.warning(
                    "Legacy %s retrieval failed for one query variant (%s)",
                    source_name,
                    type(exc).__name__,
                )
    return _rrf(rankings, limit=max(k * 6, 24))


_reranker: Any | None = None
_reranker_lock = threading.Lock()


def get_reranker() -> Any:
    """The cross-encoder, loaded once per process; a second caller waits for
    the first load instead of starting another."""
    global _reranker
    with _reranker_lock:
        if _reranker is None:
            with LOAD_LOCK:
                from sentence_transformers import CrossEncoder

                _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def _cross_encoder_rerank(
    query: str, docs: list[Document], limit: int
) -> list[Document]:
    """Rerank candidates, degrading safely when model download is unavailable."""
    if not docs:
        return []
    try:
        scores = get_reranker().predict([(query, _contextual_content(doc)) for doc in docs])
        return [
            doc
            for _, doc in sorted(
                zip(scores, docs, strict=True), key=lambda item: item[0], reverse=True
            )[:limit]
        ]
    except (ImportError, OSError, RuntimeError, ValueError):
        # Retrieval remains available in restricted/offline deployments.
        return docs[:limit]


def rerank_documents(query: str, docs: list[Document], limit: int) -> list[Document]:
    """Public compatibility seam for global retrieval orchestration."""
    return _cross_encoder_rerank(query, docs, limit)


def _parents_for_matches(matches: list[Document], limit: int) -> list[Document]:
    """Return page-sized parent documents while retaining child-hit provenance."""
    parents: list[Document] = []
    seen: set[str] = set()
    for match in matches:
        parent_id = str(
            match.metadata.get("parent_id")
            or f"{match.metadata.get('document_id')}:{match.metadata.get('chunk_index')}"
        )
        if parent_id in seen:
            continue
        seen.add(parent_id)
        parent_content = match.metadata.get("parent_content")
        content = str(parent_content or match.page_content)
        metadata = dict(match.metadata)
        metadata["matched_chunk"] = match.page_content
        metadata["citation_label"] = _citation_label(metadata)
        parents.append(Document(page_content=content, metadata=metadata))
        if len(parents) >= limit:
            break
    return parents


def _citation_label(metadata: dict[str, Any]) -> str:
    title = str(metadata.get("document_title") or "Source")
    page = metadata.get("page_number")
    return f"{title}, p. {page}" if page else title


def search_many(
    queries: list[str],
    session_id: str,
    k: int = 4,
    filters: dict[str, Any] | None = None,
) -> list[Document]:
    """Multi-query hybrid retrieval: dense + BM25 → RRF → cross encoder → parents."""
    fused = search_candidates(queries, session_id, k, filters)
    return _parents_for_matches(
        _cross_encoder_rerank(queries[0], fused, max(k * 3, 12)), k
    )


def search(query: str, session_id: str, k: int = 4) -> list[Document]:
    """Backward-compatible single-query entry point for hybrid retrieval."""
    return search_many([query], session_id=session_id, k=k)


def delete_session_documents(session_id: str) -> None:
    """Immediately erase all vectors owned by the browser session."""
    _ensure_collection()
    _get_client().delete(
        collection_name=_collection_name(),
        points_selector=_session_filter(session_id),
        wait=True,
    )


def delete_expired_documents() -> None:
    """Delete anonymous documents whose 24-hour retention period has elapsed."""
    _ensure_collection()
    expired = Filter(
        must=[
            FieldCondition(key="expires_at", range=DatetimeRange(lt=datetime.now(UTC)))
        ]
    )
    _get_client().delete(
        collection_name=_collection_name(), points_selector=expired, wait=True
    )
