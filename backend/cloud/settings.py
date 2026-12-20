"""Settings for the cloud platform, read from the environment.

Provider keys (Groq, Qdrant, Tavily) stay in backend.config. AWS credentials
are never configured here: boto3 takes them from the ECS task role.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class CloudSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    papeer_env: str = "local"
    aws_region: str = "us-east-1"

    # PostgreSQL. With DB_IAM_AUTH the password is a short-lived token signed
    # by the task role, so there is no database password to store or rotate.
    db_host: str
    db_port: int = 5432
    db_name: str = "papeer"
    db_user: str = "papeer_app"
    db_password: SecretStr | None = None
    db_iam_auth: bool = False
    db_ssl_root_cert: str = ""
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=5, ge=0, le=50)

    # S3 and SQS. The *_ENDPOINT_URL values exist only for local emulators.
    s3_bucket: str
    s3_endpoint_url: str | None = None
    # Host the browser uses, when it differs from the one the containers use.
    s3_public_endpoint_url: str | None = None
    sqs_queue_url: str
    sqs_endpoint_url: str | None = None

    # Cognito. "dev" accepts an X-Dev-User header and is refused outside local.
    auth_mode: Literal["cognito", "dev"] = "cognito"
    cognito_user_pool_id: str = ""
    cognito_client_id: str = ""
    # Managed login host, e.g. https://papeer.auth.us-east-1.amazoncognito.com
    cognito_domain: str = ""
    cors_allowed_origins: Annotated[list[str], NoDecode] = []

    upload_url_ttl_seconds: int = Field(default=900, ge=60, le=3600)
    max_documents_per_user: int = Field(default=50, ge=1, le=500)
    max_active_ingestions_per_user: int = Field(default=10, ge=1, le=100)

    # Worker. SQS_MAX_RECEIVE_COUNT must match the queue's redrive policy.
    sqs_max_receive_count: int = Field(default=5, ge=1, le=20)
    lease_seconds: int = Field(default=180, ge=3, le=43200)
    heartbeat_seconds: float = Field(default=45, gt=0)
    job_timeout_seconds: int = Field(default=1800, ge=1, le=39600)
    retry_base_seconds: int = Field(default=30, ge=0)
    retry_max_seconds: int = Field(default=900, ge=0, le=43200)
    # Below Fargate's 120-second SIGKILL, leaving time to release the job.
    shutdown_grace_seconds: float = Field(default=100, ge=0, le=115)
    maintenance_interval_seconds: int = Field(default=60, ge=1)
    worker_health_file: str = ""

    @field_validator("cors_allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip().rstrip("/") for item in value.split(",") if item.strip()]
        return value

    @field_validator("s3_endpoint_url", "s3_public_endpoint_url", "sqs_endpoint_url", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return value or None

    @model_validator(mode="after")
    def _check(self) -> CloudSettings:
        local = self.papeer_env == "local"
        if self.auth_mode == "dev" and not local:
            raise ValueError("AUTH_MODE=dev is only allowed with PAPEER_ENV=local.")
        if self.auth_mode == "cognito" and not (
            self.cognito_user_pool_id and self.cognito_client_id
        ):
            raise ValueError("COGNITO_USER_POOL_ID and COGNITO_CLIENT_ID are required.")
        if not self.db_iam_auth and self.db_password is None:
            raise ValueError("Set DB_IAM_AUTH=true or DB_PASSWORD.")
        if not local and not self.db_ssl_root_cert:
            raise ValueError("DB_SSL_ROOT_CERT is required outside PAPEER_ENV=local.")
        if "*" in self.cors_allowed_origins:
            raise ValueError("CORS_ALLOWED_ORIGINS must list exact origins.")
        # Two missed heartbeats must not lose the lease.
        if self.heartbeat_seconds * 3 > self.lease_seconds:
            raise ValueError("LEASE_SECONDS must be at least 3x HEARTBEAT_SECONDS.")
        return self

    @property
    def cognito_issuer(self) -> str:
        # The pool id starts with its region: us-east-1_AbCdEf.
        region = self.cognito_user_pool_id.split("_", 1)[0]
        return f"https://cognito-idp.{region}.amazonaws.com/{self.cognito_user_pool_id}"


@lru_cache(maxsize=1)
def get_cloud_settings() -> CloudSettings:
    return CloudSettings()
