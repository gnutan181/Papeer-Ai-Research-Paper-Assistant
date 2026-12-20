import os

import pytest

# The suite never calls live APIs. Guardrails are switched off for the
# existing tests (they then behave exactly as before guardrails existed);
# tests/test_guardrails.py enables them explicitly with a mocked Groq client.
os.environ.setdefault("GUARDRAILS_ENABLED", "false")
# Set before anything reads .env, so no test can reach a real database, queue
# or sign-in service. Nothing listens on port 1.
os.environ |= {
    "DATABASE_URL": "postgresql://test:test@127.0.0.1:1/never",
    "REDIS_URL": "redis://127.0.0.1:1/0",
    "SUPABASE_URL": "https://project.supabase.co",
    "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_test",
    "SENTRY_DSN": "",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "",
    "LANGFUSE_PUBLIC_KEY": "",
    "LANGFUSE_SECRET_KEY": "",
    "ASSET_STORE": "local",
}


@pytest.fixture(autouse=True)
def _no_redis(request, monkeypatch):
    """Without Redis the shared limits step aside; do not wait to find out."""
    if request.node.get_closest_marker("integration"):
        return
    from backend import providers

    def down():
        raise ConnectionError("no Redis in unit tests")

    monkeypatch.setattr(providers, "get_redis", down)
