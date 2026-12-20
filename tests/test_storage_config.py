"""ASSET_STORE picks R2 or local disk, and refuses an incomplete R2 setup."""

import io
from pathlib import Path

import pytest

from backend import config
from backend.config import ConfigurationError, Settings
from backend.ingestion.asset_store import LocalAssetStore, R2AssetStore
from backend.ingestion.pipeline import make_asset_store

R2 = {
    "asset_store": "r2",
    "r2_endpoint_url": "https://acct.r2.cloudflarestorage.com",
    "r2_access_key_id": "id",
    "r2_secret_access_key": "secret",
    "r2_bucket_name": "papeer",
}


def _settings(**overrides) -> Settings:
    return Settings("g", "https://qdrant.example.test", "q", "t", **overrides)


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


def test_local_files_are_written_whole_and_under_short_names(tmp_path, monkeypatch):
    store = LocalAssetStore(str(tmp_path))
    key = "a/b/content.json"
    written = []
    original = Path.write_bytes
    monkeypatch.setattr(
        Path, "write_bytes", lambda self, data: written.append(self) or original(self, data)
    )
    store.put(b"one", key)
    assert len(str(written[0])) < len(str(tmp_path)) + 30  # Windows allows 260 in total
    store.put_file(io.BytesIO(b"two"), key, "text/plain")
    assert store.get(key) == b"two"
    assert [path.name for path in tmp_path.rglob("*") if path.is_file()] == ["content.json"]
