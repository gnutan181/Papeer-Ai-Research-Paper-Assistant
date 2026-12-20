"""Uploaded PDFs live in R2, scoped to a session and removed with its data."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from backend import config, services
from backend.config import ConfigurationError, Settings
from backend.ingestion import pdf_storage
from backend.ingestion.asset_store import LocalAssetStore, R2AssetStore
from backend.ingestion.pipeline import IngestionResult, make_asset_store

R2 = {
    "asset_store": "r2",
    "r2_endpoint_url": "https://acct.r2.cloudflarestorage.com",
    "r2_access_key_id": "id",
    "r2_secret_access_key": "secret",
    "r2_bucket_name": "papeer",
}


def _settings(**overrides) -> Settings:
    return Settings("g", "https://qdrant.example.test", "q", "t", **overrides)


class FakeStore:
    def __init__(self):
        self.objects, self.types, self.broken = {}, {}, set()

    def put(self, data, key=None, content_type="image/png"):
        self.objects[key] = datetime.now(UTC)
        self.types[key] = content_type
        return key

    def delete(self, key):
        if key in self.broken:
            raise ConnectionError("down")
        del self.objects[key]

    def list_objects(self, prefix):
        return [(k, t) for k, t in self.objects.items() if k.startswith(prefix)]


@pytest.fixture
def store(monkeypatch):
    fake = FakeStore()
    monkeypatch.setattr(pdf_storage, "make_r2_store", lambda _s: fake)
    return fake


def test_pdf_is_saved_without_exposing_the_session_id(store):
    key = pdf_storage.save_pdf(b"%PDF", "session-a", "doc1", _settings(**R2))
    assert key.startswith("documents/") and key.endswith("/doc1.pdf")
    assert "session-a" not in key
    assert store.types[key] == "application/pdf"


def test_local_mode_keeps_no_pdf(store):
    assert pdf_storage.save_pdf(b"%PDF", "a", "doc1", _settings()) is None
    assert store.objects == {}


def test_deleting_one_session_keeps_the_others(store):
    settings = _settings(**R2)
    pdf_storage.save_pdf(b"1", "a", "doc", settings)
    kept = pdf_storage.save_pdf(b"1", "b", "doc", settings)
    pdf_storage.delete_session_pdfs("a", settings)
    assert list(store.objects) == [kept]


def test_failed_session_delete_is_raised(store):
    settings = _settings(**R2)
    store.broken.add(pdf_storage.save_pdf(b"1", "a", "doc", settings))
    with pytest.raises(ConnectionError):
        pdf_storage.delete_session_pdfs("a", settings)


def test_only_expired_pdfs_are_cleaned_up(store):
    settings = _settings(**R2)
    fresh = pdf_storage.save_pdf(b"1", "a", "fresh", settings)
    stuck = pdf_storage.save_pdf(b"1", "a", "stuck", settings)
    old = pdf_storage.save_pdf(b"1", "a", "old", settings)
    past = datetime.now(UTC) - timedelta(hours=25)
    store.objects.update({stuck: past, old: past, "figure.png": past})
    store.broken.add(stuck)
    assert pdf_storage.delete_expired_pdfs(settings) == 1
    assert set(store.objects) == {fresh, stuck, "figure.png"}


@pytest.fixture
def upload(monkeypatch):
    monkeypatch.setattr(
        services, "ingest_upload", lambda *_a: IngestionResult([], [], "x")
    )
    monkeypatch.setattr(services, "load_document", lambda _p: [])
    monkeypatch.setattr(services, "make_asset_store", lambda _s: SimpleNamespace())

    def run(name, inserted=True):
        monkeypatch.setattr(
            services, "index_uploaded_document", lambda **_k: (inserted, None)
        )
        return services.add_uploaded_file(name, b"%PDF", "a", _settings(**R2))

    return run


def test_only_newly_added_pdfs_are_stored(store, upload):
    upload("notes.txt")
    upload("paper.pdf", inserted=False)
    assert store.objects == {}
    assert [n.level for n in upload("paper.PDF")] == ["success"]
    assert len(store.objects) == 1


def test_storage_failure_keeps_the_paper_and_warns(monkeypatch, upload):
    def down(*_a):
        raise ConnectionError("secret detail")

    monkeypatch.setattr(services, "save_pdf", down)
    notices = upload("paper.pdf")
    assert [n.level for n in notices] == ["success", "warning"]
    assert "secret detail" not in notices[1].text


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    values = {
        "GROQ_API_KEY": "g",
        "QDRANT_URL": "https://qdrant.example.test",
        "QDRANT_API_KEY": "q",
        "TAVILY_API_KEY": "t",
        **{name.upper(): value for name, value in R2.items()},
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def test_complete_r2_settings_select_r2(env, tmp_path):
    assert isinstance(make_asset_store(config.load_settings()), R2AssetStore)
    local = _settings(local_asset_dir=str(tmp_path))
    assert isinstance(make_asset_store(local), LocalAssetStore)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("R2_SECRET_ACCESS_KEY", "", "R2_SECRET_ACCESS_KEY"),
        ("R2_ENDPOINT_URL", f"{R2['r2_endpoint_url']}/papeer", "no bucket name"),
        ("ASSET_STORE", "s3", "local or r2"),
    ],
)
def test_bad_storage_settings_are_rejected(env, name, value, message):
    env.setenv(name, value)
    with pytest.raises(ConfigurationError, match=message):
        config.load_settings()
