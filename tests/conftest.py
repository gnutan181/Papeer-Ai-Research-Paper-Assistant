import os

# The suite never calls live APIs. Guardrails are switched off for the
# existing tests (they then behave exactly as before guardrails existed);
# tests/test_guardrails.py enables them explicitly with a mocked Groq client.
os.environ.setdefault("GUARDRAILS_ENABLED", "false")

# Some modules load settings at import time. Placeholder values let the suite
# run in CI and containers without a .env file; no test reaches these hosts.
for _name, _value in {
    "GROQ_API_KEY": "test-groq-key",
    "QDRANT_URL": "https://qdrant.invalid",
    "QDRANT_API_KEY": "test-qdrant-key",
    "TAVILY_API_KEY": "test-tavily-key",
}.items():
    os.environ.setdefault(_name, _value)
