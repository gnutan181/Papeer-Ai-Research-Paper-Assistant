"""24-hour retention for multimodal vectors and their figure images."""

from __future__ import annotations

import warnings
from datetime import UTC, datetime, timedelta

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from backend.config import Settings
from backend.ingestion.asset_store import LocalAssetStore
from backend.ingestion.element_schema import (
    DocumentElement,
    deterministic_element_id,
    stable_content_hash,
)
from backend.retrieval import multimodal_store as ms

warnings.filterwarnings("ignore", message="Payload indexes have no effect")


@pytest.fixture(autouse=True)
def fake_text_embeddings(monkeypatch):
    monkeypatch.setattr(ms, "embed_texts", lambda texts: [[0.1] * 384 for _ in texts])


@pytest.fixture
def settings():
    return Settings("g", "https://qdrant.example.test", "q", "t")


@pytest.fixture
def client():
    return QdrantClient(":memory:")


@pytest.fixture
def store(settings, client):
    return ms.MultimodalStore(settings, client=client)


@pytest.fixture
def assets(tmp_path):
    return LocalAssetStore(str(tmp_path / "assets"))


def figure(session_id: str, image_key: str | None, source: bytes = b"paper") -> DocumentElement:
    document_id = stable_content_hash(source)
    content_hash = stable_content_hash(f"{session_id}{image_key}")
    return DocumentElement(
        element_id=deterministic_element_id(document_id, "figure", 1, content_hash),
        document_id=document_id,
        session_id=session_id,
        content_type="figure",
        caption="Figure 1: model architecture",
        image_key=image_key,
        page_number=1,
        source_filename="paper.pdf",
        extraction_method="docling",
        content_hash=content_hash,
    )


def all_points(client, settings):
    points, _ = client.scroll(settings.multimodal_collection, limit=100, with_payload=True)
    return points


def age_all_points(client, settings, hours: float) -> None:
    """Move every point's expiry into the past (as if `hours` had elapsed)."""
    for point in all_points(client, settings):
        expires = datetime.fromisoformat(point.payload["expires_at"]) - timedelta(hours=hours)
        client.set_payload(
            settings.multimodal_collection,
            payload={"expires_at": expires.isoformat()},
            points=[point.id],
        )


def test_indexed_points_carry_a_24_hour_expiry(store, client, settings):
    before = datetime.now(UTC)
    store.index([figure("A", None)])
    expires = datetime.fromisoformat(all_points(client, settings)[0].payload["expires_at"])
    assert timedelta(hours=23, minutes=59) < expires - before <= timedelta(hours=24, minutes=1)


def test_fresh_points_and_images_survive_cleanup(store, client, settings, assets):
    assets.put(b"png", key="fig-a.png")
    store.index([figure("A", "fig-a.png")])

    assert store.delete_expired(assets) == 0
    assert len(all_points(client, settings)) == 1
    assert assets.get("fig-a.png") == b"png"


def test_expired_points_and_their_images_are_deleted(store, client, settings, assets):
    assets.put(b"png", key="fig-a.png")
    store.index([figure("A", "fig-a.png")])
    age_all_points(client, settings, hours=25)

    assert store.delete_expired(assets) == 1
    assert all_points(client, settings) == []
    with pytest.raises(FileNotFoundError):
        assets.get("fig-a.png")


def test_legacy_points_without_expiry_are_cleaned_up(store, client, settings, assets):
    store.ensure_collection()
    assets.put(b"old", key="legacy.png")
    client.upsert(
        settings.multimodal_collection,
        points=[
            PointStruct(
                id=1,
                vector={"text_dense": [0.1] * 384},
                payload={"session_id": "old", "element_id": "x", "image_key": "legacy.png"},
            )
        ],
    )
    assert store.delete_expired(assets) == 1
    assert all_points(client, settings) == []
    with pytest.raises(FileNotFoundError):
        assets.get("legacy.png")


def test_delete_session_removes_only_that_sessions_points_and_images(
    store, client, settings, assets
):
    assets.put(b"a", key="fig-a.png")
    assets.put(b"b", key="fig-b.png")
    store.index([figure("A", "fig-a.png")])
    store.index([figure("B", "fig-b.png", source=b"other paper")])

    store.delete_session("A", assets)

    owners = {p.payload["session_id"] for p in all_points(client, settings)}
    assert owners == {"B"}
    with pytest.raises(FileNotFoundError):
        assets.get("fig-a.png")
    assert assets.get("fig-b.png") == b"b"


def test_shared_image_is_kept_while_another_session_uses_it(
    store, client, settings, assets
):
    assets.put(b"shared", key="shared.png")
    store.index([figure("A", "shared.png")])
    store.index([figure("B", "shared.png", source=b"other paper")])

    store.delete_session("A", assets)
    assert assets.get("shared.png") == b"shared"

    store.delete_session("B", assets)
    with pytest.raises(FileNotFoundError):
        assets.get("shared.png")


def test_cleanup_is_a_no_op_before_the_collection_exists(store, assets):
    assert store.delete_expired(assets) == 0
    store.delete_session("A", assets)  # must not raise


def test_one_failing_asset_does_not_stop_cleanup(store, client, settings):
    class FlakyAssets:
        def __init__(self):
            self.deleted = []

        def delete(self, key):
            if key == "bad.png":
                raise OSError("disk error")
            self.deleted.append(key)

    flaky = FlakyAssets()
    store.index([figure("A", "bad.png"), figure("A", "good.png", source=b"p2")])
    age_all_points(client, settings, hours=25)

    assert store.delete_expired(flaky) == 2
    assert flaky.deleted == ["good.png"]
    assert all_points(client, settings) == []
