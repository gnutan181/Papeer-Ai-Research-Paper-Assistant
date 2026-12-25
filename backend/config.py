"""Validated, centralized runtime configuration."""

from __future__ import annotations

import base64
import json
import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic.dataclasses import dataclass


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing or unsafe."""


def _flag(value: str | bool | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _threshold(value: str) -> float:
    threshold = float(value)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("GUARDRAIL_INJECTION_THRESHOLD must be in (0, 1].")
    return threshold


def _prompt_guard_backend(value: str) -> str:
    backend = value.strip().lower() or "local"
    if backend not in {"groq", "local"}:
        raise ValueError("PROMPT_GUARD_BACKEND must be groq or local.")
    return backend


def _rpm(value: str) -> int:
    rpm = int(value or 0)
    if rpm < 0:
        raise ValueError("Guard model RPM limits cannot be negative.")
    return rpm


@dataclass(frozen=True)
class Settings:
    """Settings model; the four leading fields retain legacy positional use."""

    groq_api_key: str
    qdrant_url: str
    qdrant_api_key: str
    tavily_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    qdrant_collection: str = "papeer_chunks_v2"
    multimodal_collection: str = "papeer_multimodal_v1"
    asset_store: str = "local"
    local_asset_dir: str = "./data/assets"
    r2_endpoint_url: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = ""
    r2_public_base_url: str = ""
    enable_ocr: bool = True
    enable_vision: bool = True
    # Describes charts and images at upload. Groq retires models: when this
    # one goes, set VISION_MODEL (see console.groq.com/docs/vision).
    vision_model: str = "qwen/qwen3.8-27b"
    enable_image_embeddings: bool = True
    enable_audio_input: bool = True
    max_file_size_mb: int = 20
    max_pdf_pages: int = 40
    max_figures_per_document: int = 30
    max_audio_size_mb: int = 10
    max_urls_per_request: int = 5
    debug: bool = False
    guardrails_enabled: bool = True
    guardrail_injection_threshold: float = 0.8
    guardrail_timeout_seconds: float = 10.0
    prompt_guard_model: str = "meta-llama/llama-prompt-guard-2-86m"
    safety_guard_model: str = "openai/gpt-oss-safeguard-20b"
    # "local" (the default) runs Prompt Guard 2 in-process with transformers:
    # no request limit, so uploads and questions never wait for a quota.
    # "groq" calls it on Groq, at most prompt_guard_rpm requests a minute.
    prompt_guard_backend: str = "local"
    prompt_guard_local_model: str = "meta-llama/Llama-Prompt-Guard-2-86M"
    # Requests per minute this process may send to each Groq guard model;
    # 0 means no client-side limit. load_settings() defaults Prompt Guard to 10.
    prompt_guard_rpm: int = 0
    safety_guard_rpm: int = 0

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def max_audio_size_bytes(self) -> int:
        return self.max_audio_size_mb * 1024 * 1024


def _check_storage(settings: Settings) -> None:
    """Reject a partial R2 setup instead of quietly writing to local disk."""
    if settings.asset_store not in {"local", "r2"}:
        raise ConfigurationError("ASSET_STORE must be local or r2.")
    if settings.asset_store == "local":
        return
    missing = [
        name
        for name, value in {
            "R2_ENDPOINT_URL": settings.r2_endpoint_url,
            "R2_ACCESS_KEY_ID": settings.r2_access_key_id,
            "R2_SECRET_ACCESS_KEY": settings.r2_secret_access_key,
            "R2_BUCKET_NAME": settings.r2_bucket_name,
        }.items()
        if not value
    ]
    if missing:
        raise ConfigurationError("ASSET_STORE=r2 also needs: " + ", ".join(missing))
    endpoint = urlparse(settings.r2_endpoint_url)
    if endpoint.scheme != "https" or not endpoint.netloc or endpoint.path.strip("/"):
        raise ConfigurationError(
            "R2_ENDPOINT_URL must look like https://<account-id>.r2.cloudflarestorage.com "
            "with no bucket name after it."
        )


def load_settings() -> Settings:
    """Load required core secrets and optional feature settings from the environment."""
    load_dotenv()
    values = {
        name: os.getenv(env, "").strip()
        for name, env in {
            "groq_api_key": "GROQ_API_KEY",
            "qdrant_url": "QDRANT_URL",
            "qdrant_api_key": "QDRANT_API_KEY",
            "tavily_api_key": "TAVILY_API_KEY",
        }.items()
    }
    missing = [name.upper() for name, value in values.items() if not value]
    if missing:
        raise ConfigurationError(
            "Missing required configuration: " + ", ".join(missing)
        )
    parsed = urlparse(values["qdrant_url"])
    # Plain HTTP only for a Qdrant on this computer (compose.yaml).
    local = parsed.hostname in {"localhost", "127.0.0.1"}
    if not parsed.netloc or (parsed.scheme != "https" and not local):
        raise ConfigurationError("QDRANT_URL must be a valid HTTPS URL.")
    try:
        settings = Settings(
            **values,
            groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
            qdrant_collection=os.getenv(
                "QDRANT_COLLECTION", "papeer_chunks_v2"
            ).strip(),
            multimodal_collection=os.getenv(
                "MULTIMODAL_QDRANT_COLLECTION", "papeer_multimodal_v1"
            ).strip(),
            asset_store=os.getenv("ASSET_STORE", "local").strip().lower(),
            local_asset_dir=os.getenv("LOCAL_ASSET_DIR", "./data/assets").strip(),
            r2_endpoint_url=os.getenv("R2_ENDPOINT_URL", "").strip(),
            r2_access_key_id=os.getenv("R2_ACCESS_KEY_ID", "").strip(),
            r2_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY", "").strip(),
            r2_bucket_name=os.getenv("R2_BUCKET_NAME", "").strip(),
            r2_public_base_url=os.getenv("R2_PUBLIC_BASE_URL", "").strip(),
            enable_ocr=_flag(os.getenv("ENABLE_OCR"), True),
            enable_vision=_flag(os.getenv("ENABLE_VISION"), True),
            vision_model=os.getenv("VISION_MODEL", "qwen/qwen3.8-27b").strip(),
            enable_image_embeddings=_flag(os.getenv("ENABLE_IMAGE_EMBEDDINGS"), True),
            enable_audio_input=_flag(os.getenv("ENABLE_AUDIO_INPUT"), True),
            max_file_size_mb=int(os.getenv("MAX_FILE_SIZE_MB", "20")),
            max_pdf_pages=int(os.getenv("MAX_PDF_PAGES", "40")),
            max_figures_per_document=int(os.getenv("MAX_FIGURES_PER_DOCUMENT", "30")),
            max_audio_size_mb=int(os.getenv("MAX_AUDIO_SIZE_MB", "10")),
            max_urls_per_request=int(os.getenv("MAX_URLS_PER_REQUEST", "5")),
            debug=_flag(os.getenv("DEBUG")),
            guardrails_enabled=_flag(os.getenv("GUARDRAILS_ENABLED"), True),
            guardrail_injection_threshold=_threshold(
                os.getenv("GUARDRAIL_INJECTION_THRESHOLD", "0.8")
            ),
            guardrail_timeout_seconds=float(
                os.getenv("GUARDRAIL_TIMEOUT_SECONDS", "10")
            ),
            prompt_guard_model=os.getenv(
                "PROMPT_GUARD_MODEL", "meta-llama/llama-prompt-guard-2-86m"
            ).strip(),
            safety_guard_model=os.getenv(
                "SAFETY_GUARD_MODEL", "openai/gpt-oss-safeguard-20b"
            ).strip(),
            prompt_guard_backend=_prompt_guard_backend(
                os.getenv("PROMPT_GUARD_BACKEND", "local")
            ),
            prompt_guard_local_model=os.getenv(
                "PROMPT_GUARD_LOCAL_MODEL", "meta-llama/Llama-Prompt-Guard-2-86M"
            ).strip(),
            prompt_guard_rpm=_rpm(os.getenv("PROMPT_GUARD_RPM", "10")),
            safety_guard_rpm=_rpm(os.getenv("SAFETY_GUARD_RPM", "0")),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError("Invalid Papeer configuration value.") from exc
    _check_storage(settings)
    return settings


# ── Server: database, job queue and sign-in ───────────────────────────────────


@dataclass(frozen=True)
class ServerSettings:
    """What the API and worker need besides the RAG settings above."""

    database_url: str
    redis_url: str
    supabase_url: str
    # Public by design: the browser sends it to Supabase. Never the secret key.
    supabase_publishable_key: str
    # Only for older Supabase projects that still sign tokens with HS256.
    supabase_jwt_secret: str = ""
    max_documents_per_user: int = 50
    max_active_jobs_per_user: int = 10  # waiting or running
    max_running_jobs_per_user: int = 2  # in Redis or in a worker
    max_queue_depth: int = 500  # unfinished jobs of all users
    job_max_attempts: int = 6
    job_deadline_seconds: int = 24 * 60 * 60  # from the first attempt
    job_time_limit_seconds: int = 45 * 60  # of one attempt
    retry_max_delay_seconds: int = 15 * 60
    dispatch_idle_seconds: int = 600
    metrics_token: str = ""  # empty: /api/metrics does not exist


_SERVER_LIMITS = {
    "max_documents_per_user": 50,
    "max_active_jobs_per_user": 10,
    "max_running_jobs_per_user": 2,
    "max_queue_depth": 500,
    "job_max_attempts": 6,
    "job_deadline_seconds": 24 * 60 * 60,
    "job_time_limit_seconds": 45 * 60,
    "retry_max_delay_seconds": 15 * 60,
    "dispatch_idle_seconds": 600,
}


def _positive(name: str, default: int) -> int:
    value = int(os.getenv(name.upper()) or default)
    if value < 1:
        raise ValueError(f"{name.upper()} must be at least 1.")
    return value


def normalize_database_url(url: str) -> str:
    """Neon shows postgresql:// URLs; SQLAlchemy also needs the driver name."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url.removeprefix(prefix)
    return url


def _is_secret_supabase_key(key: str) -> bool:
    if key.startswith("sb_secret_"):
        return True
    # Older keys are JWTs that name their role: "anon" or "service_role".
    try:
        payload = key.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return claims.get("role") == "service_role"
    except (IndexError, ValueError, AttributeError):
        return False


def load_server_settings() -> ServerSettings:
    load_dotenv()
    required = {
        name: os.getenv(name, "").strip()
        for name in (
            "DATABASE_URL",
            "REDIS_URL",
            "SUPABASE_URL",
            "SUPABASE_PUBLISHABLE_KEY",
        )
    }
    if missing := [name for name, value in required.items() if not value]:
        raise ConfigurationError("Missing required configuration: " + ", ".join(missing))
    database_url = normalize_database_url(required["DATABASE_URL"])
    if not database_url.startswith("postgresql+psycopg://"):
        raise ConfigurationError("DATABASE_URL must start with postgresql://")
    if urlparse(required["REDIS_URL"]).scheme not in {"redis", "rediss"}:
        raise ConfigurationError("REDIS_URL must start with redis:// or rediss://")
    supabase = urlparse(required["SUPABASE_URL"])
    local = supabase.hostname in {"localhost", "127.0.0.1"}
    if not supabase.netloc or (supabase.scheme != "https" and not local):
        raise ConfigurationError("SUPABASE_URL must look like https://<project>.supabase.co")
    if _is_secret_supabase_key(required["SUPABASE_PUBLISHABLE_KEY"]):
        # It is sent to every browser, so a secret key here would be a leak.
        raise ConfigurationError(
            "SUPABASE_PUBLISHABLE_KEY holds a secret key. Use the publishable (anon) key."
        )
    try:
        return ServerSettings(
            database_url=database_url,
            redis_url=required["REDIS_URL"],
            supabase_url=f"{supabase.scheme}://{supabase.netloc}",
            supabase_publishable_key=required["SUPABASE_PUBLISHABLE_KEY"],
            supabase_jwt_secret=os.getenv("SUPABASE_JWT_SECRET", "").strip(),
            metrics_token=os.getenv("METRICS_TOKEN", "").strip(),
            **{name: _positive(name, default) for name, default in _SERVER_LIMITS.items()},
        )
    except ValueError as exc:
        raise ConfigurationError("Invalid Papeer configuration value.") from exc
