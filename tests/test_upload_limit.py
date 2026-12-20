"""One upload size limit: MAX_FILE_SIZE_MB, used by the API and the validator."""

from __future__ import annotations

from dataclasses import replace

import pytest

from backend.config import Settings
from backend.ingestion.validators import ValidationError, validate_upload


def _settings(**overrides) -> Settings:
    return replace(Settings("g", "https://qdrant.example.test", "q", "t"), **overrides)


def test_validator_enforces_the_same_limit():
    settings = _settings(max_file_size_mb=1)
    pdf = b"%PDF-1.4 "
    validate_upload("ok.pdf", pdf + b"x" * (1024 * 1024 - len(pdf)), settings)
    with pytest.raises(ValidationError, match="1 MB or smaller"):
        validate_upload("big.pdf", pdf + b"x" * (1024 * 1024), settings)


def test_default_limit_is_20_mb(monkeypatch):
    monkeypatch.delenv("MAX_FILE_SIZE_MB", raising=False)
    assert _settings().max_file_size_mb == 20
    assert _settings().max_file_size_bytes == 20 * 1024 * 1024
