"""One upload size limit: MAX_FILE_SIZE_MB, used by the widget and the validator."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from backend.config import Settings
from backend.ingestion.validators import ValidationError, validate_upload

APP = Path(__file__).resolve().parent.parent / "app.py"


def _settings(**overrides) -> Settings:
    return replace(Settings("g", "https://qdrant.example.test", "q", "t"), **overrides)


def _app_tree() -> ast.Module:
    return ast.parse(APP.read_text(encoding="utf-8"))


def test_app_has_no_separate_hardcoded_file_size_limit():
    names = {
        target.id
        for node in ast.walk(_app_tree())
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "MAX_FILE_SIZE_BYTES" not in names


def test_uploader_widget_uses_the_configured_limit():
    calls = [
        node
        for node in ast.walk(_app_tree())
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "file_uploader"
    ]
    assert len(calls) == 1
    limit = {kw.arg: kw.value for kw in calls[0].keywords}.get("max_upload_size")
    assert limit is not None, "file_uploader must set max_upload_size"
    assert ast.unparse(limit) == "settings.max_file_size_mb"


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
