import pytest

from backend.cloud.settings import load_cloud_settings
from backend.config import ConfigurationError

CLOUD_VARS = [
    "APP_ENV", "AUTH_MODE", "DATABASE_URL", "DB_HOST", "DB_USER", "DB_PASSWORD",
    "DB_NAME", "DB_PORT", "DB_SSLMODE", "DOCUMENTS_BUCKET", "INGESTION_QUEUE_URL",
    "COGNITO_USER_POOL_ID", "COGNITO_APP_CLIENT_ID", "AWS_ENDPOINT_URL",
    "WORKER_HEARTBEAT_SECONDS", "WORKER_LEASE_SECONDS",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in CLOUD_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_local_anonymous_without_cloud():
    settings = load_cloud_settings()
    assert settings.app_env == "local"
    assert settings.auth_mode == "anonymous"
    assert settings.cloud_enabled is False


def test_database_url_built_from_parts_with_escaped_password(monkeypatch):
    monkeypatch.setenv("DB_HOST", "db.internal")
    monkeypatch.setenv("DB_USER", "papeer_app")
    monkeypatch.setenv("DB_PASSWORD", "p@ss/word")
    monkeypatch.setenv("DOCUMENTS_BUCKET", "b")
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs/q")
    url = load_cloud_settings().database_url
    assert url == (
        "postgresql+psycopg://papeer_app:p%40ss%2Fword@db.internal:5432/papeer"
        "?sslmode=require"
    )


def test_db_host_without_password_is_rejected(monkeypatch):
    monkeypatch.setenv("DB_HOST", "db.internal")
    monkeypatch.setenv("DB_USER", "u")
    with pytest.raises(ConfigurationError):
        load_cloud_settings()


def test_deployed_env_requires_cognito(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    with pytest.raises(ConfigurationError, match="cognito"):
        load_cloud_settings()


def test_cognito_requires_pool_and_client(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    with pytest.raises(ConfigurationError):
        load_cloud_settings()


def test_cognito_issuer(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "cognito")
    monkeypatch.setenv("COGNITO_USER_POOL_ID", "eu-west-1_abc")
    monkeypatch.setenv("COGNITO_APP_CLIENT_ID", "client")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    settings = load_cloud_settings()
    assert settings.cognito_issuer == "https://cognito-idp.eu-west-1.amazonaws.com/eu-west-1_abc"


def test_database_requires_bucket_and_queue(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    with pytest.raises(ConfigurationError, match="DOCUMENTS_BUCKET"):
        load_cloud_settings()


def test_lease_must_outlast_two_heartbeats(monkeypatch):
    monkeypatch.setenv("WORKER_HEARTBEAT_SECONDS", "60")
    monkeypatch.setenv("WORKER_LEASE_SECONDS", "90")
    with pytest.raises(ConfigurationError, match="LEASE"):
        load_cloud_settings()
