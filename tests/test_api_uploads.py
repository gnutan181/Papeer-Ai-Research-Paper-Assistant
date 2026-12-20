"""Uploads run as background jobs so slow PDF parsing cannot time out the proxy."""

import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import api, services


@pytest.fixture
def client(monkeypatch):
    settings = SimpleNamespace(max_file_size_bytes=1024, max_file_size_mb=0.001)
    monkeypatch.setattr(api, "_settings_or_503", lambda: settings)
    monkeypatch.setattr(api, "_cleanup_loop", _idle)
    api._upload_jobs.clear()
    with TestClient(api.app) as test_client:
        yield test_client
    api._upload_jobs.clear()


async def _idle():
    return None


def _wait_for(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/documents/jobs/{job_id}").json()
        if body["done"]:
            return body
        time.sleep(0.05)
    raise AssertionError("upload job did not finish")


def test_upload_returns_job_immediately_and_reports_result(client, monkeypatch):
    def slow_add(name, data, session_id, settings):
        time.sleep(0.3)
        return [services.Notice("success", f"Added: {name}")]

    monkeypatch.setattr(services, "add_uploaded_file", slow_add)
    started = time.monotonic()
    response = client.post(
        "/api/documents/files", files={"files": ("paper.txt", b"hello", "text/plain")}
    )
    assert response.status_code == 200
    assert time.monotonic() - started < 0.3  # did not wait for parsing
    job_id = response.json()["job_id"]
    assert client.get(f"/api/documents/jobs/{job_id}").json()["done"] is False
    body = _wait_for(client, job_id)
    assert body["notices"] == [{"level": "success", "text": "Added: paper.txt"}]


def test_oversized_file_is_rejected_without_parsing(client, monkeypatch):
    calls = []
    monkeypatch.setattr(services, "add_uploaded_file", lambda *a: calls.append(a) or [])
    response = client.post(
        "/api/documents/files", files={"files": ("big.pdf", b"x" * 2048, "application/pdf")}
    )
    body = _wait_for(client, response.json()["job_id"])
    assert calls == []
    assert body["notices"][0]["level"] == "error"
    assert "big.pdf" in body["notices"][0]["text"]


def test_parser_crash_is_reported_as_error(client, monkeypatch):
    def boom(*_args):
        raise RuntimeError("parser exploded")

    monkeypatch.setattr(services, "add_uploaded_file", boom)
    response = client.post(
        "/api/documents/files", files={"files": ("paper.txt", b"hello", "text/plain")}
    )
    body = _wait_for(client, response.json()["job_id"])
    assert body["notices"] == [{"level": "error", "text": "Could not process the upload."}]
    assert "exploded" not in str(body)


def test_job_is_private_to_its_session(client, monkeypatch):
    monkeypatch.setattr(services, "add_uploaded_file", lambda *a: [])
    job_id = client.post(
        "/api/documents/files", files={"files": ("paper.txt", b"hello", "text/plain")}
    ).json()["job_id"]
    with TestClient(api.app) as other_browser:
        assert other_browser.get(f"/api/documents/jobs/{job_id}").status_code == 404
    assert client.get("/api/documents/jobs/not-a-job").status_code == 404


def test_too_many_running_uploads_are_refused(client, monkeypatch):
    monkeypatch.setattr(services, "add_uploaded_file", lambda *a: time.sleep(1) or [])
    statuses = [
        client.post(
            "/api/documents/files", files={"files": ("p.txt", b"hello", "text/plain")}
        ).status_code
        for _ in range(api.MAX_RUNNING_JOBS_PER_SESSION + 1)
    ]
    assert statuses[:-1] == [200] * api.MAX_RUNNING_JOBS_PER_SESSION
    assert statuses[-1] == 429


# ── Load errors are explained to the user ─────────────────────────────────────


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            "blocked",
            "Not added that ArXiv paper: This document looks like it contains "
            "instructions aimed at the assistant, so it was not added.",
        ),
        ("busy", "Could not add that ArXiv paper: the safety scan is busy."),
    ],
)
def test_arxiv_guardrail_errors_are_explained(monkeypatch, error, expected):
    from backend.guardrails import GuardrailError, UploadBlockedError

    exc = (
        UploadBlockedError(
            "This document looks like it contains instructions aimed at the "
            "assistant, so it was not added."
        )
        if error == "blocked"
        else GuardrailError("Upload scan could not finish.")
    )
    monkeypatch.setattr(services, "load_arxiv", lambda _q: [])

    def refuse(**_kwargs):
        raise exc

    monkeypatch.setattr(services, "add_paper", refuse)
    notices = services.load_arxiv_paper("1706.03762", "session")
    assert notices[0].level == "error"
    assert notices[0].text.startswith(expected)
    assert "could not finish" not in notices[0].text


def test_url_load_reports_busy_safety_scan(monkeypatch):
    from backend.guardrails import GuardrailError

    settings = SimpleNamespace(max_urls_per_request=5)
    monkeypatch.setattr(services, "parse_url_list", lambda _t, _s: ["https://example.org/a"])
    monkeypatch.setattr(services, "load_webpage", lambda _u: [])

    def busy(**_kwargs):
        raise GuardrailError("Upload scan could not finish.")

    monkeypatch.setattr(services, "add_paper", busy)
    notices = services.load_urls("https://example.org/a", "session", settings)
    assert notices == [
        services.Notice(
            "error",
            "Could not add https://example.org/a: the safety scan is busy. "
            "Please try again in a minute.",
        )
    ]


def test_unknown_arxiv_paper_is_reported(monkeypatch):
    def no_match(_query):
        raise ValueError("internal detail")

    monkeypatch.setattr(services, "load_arxiv", no_match)
    notices = services.load_arxiv_paper("Not A Real Paper Title 123", "session")
    assert notices == [
        services.Notice(
            "error",
            "Could not load that ArXiv paper. Check the title or ID and try again.",
        )
    ]


def test_config_exposes_the_configured_upload_limit(monkeypatch):
    settings = SimpleNamespace(
        enable_audio_input=True,
        max_file_size_mb=7,
        max_audio_size_mb=10,
        max_urls_per_request=5,
    )
    monkeypatch.setattr(api, "_settings_or_503", lambda: settings)
    # No lifespan: the hourly cleanup must not touch the real store.
    assert TestClient(api.app).get("/api/config").json()["max_file_size_mb"] == 7
