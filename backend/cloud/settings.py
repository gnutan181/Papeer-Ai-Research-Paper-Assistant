"""Settings for the AWS platform layer (database, S3, SQS, Cognito, worker).

Kept separate from ``backend.config.Settings`` (model/provider settings) so the
RAG code does not depend on infrastructure, and so each can be validated on its
own. Secrets are injected as environment variables by ECS from Secrets Manager;
nothing here has a secret default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import quote_plus

from backend.config import ConfigurationError

AUTH_MODES = {"anonymous", "cognito"}
APP_ENVS = {"local", "test", "dev", "prod"}


def _int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        raise ConfigurationError(f"{name} must be an integer.") from None
    if value < minimum:
        raise ConfigurationError(f"{name} must be at least {minimum}.")
    return value


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class CloudSettings:
    app_env: str = "local"
    auth_mode: str = "anonymous"
    aws_region: str = "us-east-1"
    # Only for LocalStack in docker-compose; unset in AWS.
    aws_endpoint_url: str = ""
    # Database: a full URL (local) or parts with the password from Secrets Manager.
    database_url: str = ""
    db_pool_size: int = 5
    db_max_overflow: int = 5
    db_pool_timeout_seconds: int = 10
    db_pool_recycle_seconds: int = 1800
    # Cognito
    cognito_user_pool_id: str = ""
    cognito_app_client_id: str = ""
    # S3
    documents_bucket: str = ""
    presigned_url_ttl_seconds: int = 900
    # SQS
    ingestion_queue_url: str = ""
    # Worker
    sqs_wait_seconds: int = 20
    sqs_visibility_timeout_seconds: int = 300
    heartbeat_interval_seconds: int = 60
    lease_seconds: int = 360
    max_attempts: int = 5
    backoff_base_seconds: int = 30
    backoff_max_seconds: int = 900
    shutdown_grace_seconds: int = 100
    # Requeue jobs that stayed "queued" this long (publish lost after commit).
    stale_queued_seconds: int = 600
    # 0 keeps documents until the user deletes them.
    document_retention_hours: int = 0

    @property
    def cloud_enabled(self) -> bool:
        return bool(self.database_url)

    @property
    def cognito_issuer(self) -> str:
        return (
            f"https://cognito-idp.{self.aws_region}.amazonaws.com/"
            f"{self.cognito_user_pool_id}"
        )

    @property
    def cognito_jwks_url(self) -> str:
        return f"{self.cognito_issuer}/.well-known/jwks.json"


def _database_url() -> str:
    if url := _str("DATABASE_URL"):
        return url
    host = _str("DB_HOST")
    if not host:
        return ""
    user = _str("DB_USER")
    password = _str("DB_PASSWORD")
    if not (user and password):
        raise ConfigurationError("DB_USER and DB_PASSWORD are required with DB_HOST.")
    name = _str("DB_NAME", "papeer")
    port = _int("DB_PORT", 5432, 1)
    sslmode = _str("DB_SSLMODE", "require")
    return (
        f"postgresql+psycopg://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{name}?sslmode={sslmode}"
    )


def load_cloud_settings() -> CloudSettings:
    app_env = _str("APP_ENV", "local").lower()
    if app_env not in APP_ENVS:
        raise ConfigurationError(f"APP_ENV must be one of {sorted(APP_ENVS)}.")
    auth_mode = _str("AUTH_MODE", "anonymous").lower()
    if auth_mode not in AUTH_MODES:
        raise ConfigurationError(f"AUTH_MODE must be one of {sorted(AUTH_MODES)}.")
    settings = CloudSettings(
        app_env=app_env,
        auth_mode=auth_mode,
        aws_region=_str("AWS_REGION", _str("AWS_DEFAULT_REGION", "us-east-1")),
        aws_endpoint_url=_str("AWS_ENDPOINT_URL"),
        database_url=_database_url(),
        db_pool_size=_int("DB_POOL_SIZE", 5, 1),
        db_max_overflow=_int("DB_MAX_OVERFLOW", 5),
        db_pool_timeout_seconds=_int("DB_POOL_TIMEOUT_SECONDS", 10, 1),
        db_pool_recycle_seconds=_int("DB_POOL_RECYCLE_SECONDS", 1800, 60),
        cognito_user_pool_id=_str("COGNITO_USER_POOL_ID"),
        cognito_app_client_id=_str("COGNITO_APP_CLIENT_ID"),
        documents_bucket=_str("DOCUMENTS_BUCKET"),
        presigned_url_ttl_seconds=_int("PRESIGNED_URL_TTL_SECONDS", 900, 60),
        ingestion_queue_url=_str("INGESTION_QUEUE_URL"),
        sqs_wait_seconds=min(_int("SQS_WAIT_SECONDS", 20), 20),
        sqs_visibility_timeout_seconds=_int("SQS_VISIBILITY_TIMEOUT_SECONDS", 300, 30),
        heartbeat_interval_seconds=_int("WORKER_HEARTBEAT_SECONDS", 60, 5),
        lease_seconds=_int("WORKER_LEASE_SECONDS", 360, 30),
        max_attempts=_int("INGESTION_MAX_ATTEMPTS", 5, 1),
        backoff_base_seconds=_int("INGESTION_BACKOFF_BASE_SECONDS", 30, 1),
        backoff_max_seconds=_int("INGESTION_BACKOFF_MAX_SECONDS", 900, 1),
        shutdown_grace_seconds=_int("WORKER_SHUTDOWN_GRACE_SECONDS", 100, 1),
        stale_queued_seconds=_int("STALE_QUEUED_SECONDS", 600, 60),
        document_retention_hours=_int("DOCUMENT_RETENTION_HOURS", 0),
    )
    _validate(settings)
    return settings


def _validate(settings: CloudSettings) -> None:
    if settings.heartbeat_interval_seconds * 2 > settings.lease_seconds:
        raise ConfigurationError(
            "WORKER_LEASE_SECONDS must be at least twice WORKER_HEARTBEAT_SECONDS."
        )
    if settings.heartbeat_interval_seconds * 2 > settings.sqs_visibility_timeout_seconds:
        raise ConfigurationError(
            "SQS_VISIBILITY_TIMEOUT_SECONDS must be at least twice WORKER_HEARTBEAT_SECONDS."
        )
    if settings.auth_mode == "cognito" and not (
        settings.cognito_user_pool_id and settings.cognito_app_client_id
    ):
        raise ConfigurationError(
            "AUTH_MODE=cognito needs COGNITO_USER_POOL_ID and COGNITO_APP_CLIENT_ID."
        )
    if settings.app_env in {"dev", "prod"}:
        if settings.auth_mode != "cognito":
            raise ConfigurationError("Deployed environments must use AUTH_MODE=cognito.")
        if settings.aws_endpoint_url:
            raise ConfigurationError("AWS_ENDPOINT_URL is for local development only.")
    if settings.cloud_enabled and not (
        settings.documents_bucket and settings.ingestion_queue_url
    ):
        raise ConfigurationError(
            "DOCUMENTS_BUCKET and INGESTION_QUEUE_URL are required with a database."
        )


@lru_cache(maxsize=1)
def get_cloud_settings() -> CloudSettings:
    return load_cloud_settings()
