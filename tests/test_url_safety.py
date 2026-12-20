"""SSRF protection for "Load URLs": no network calls are made in these tests."""

from __future__ import annotations

import io
import socket
from dataclasses import replace

import pytest
import requests

from backend import paper_loader
from backend.config import Settings
from backend.ingestion import validators
from backend.ingestion.validators import (
    PublicUrlSession,
    ValidationError,
    parse_url_list,
    validate_public_url,
)

PUBLIC_IP = "93.184.216.34"

# Hostnames used by the tests and the address each one "resolves" to.
FAKE_DNS = {
    "example.com": [PUBLIC_IP],
    "public.example": [PUBLIC_IP],
    "localhost": ["127.0.0.1"],
    "127.0.0.1": ["127.0.0.1"],
    "10.0.0.5": ["10.0.0.5"],
    "192.168.1.20": ["192.168.1.20"],
    "169.254.169.254": ["169.254.169.254"],
    "metadata.google.internal": ["169.254.169.254"],
    "100.64.0.1": ["100.64.0.1"],
    "::1": ["::1"],
    "::ffff:127.0.0.1": ["::ffff:127.0.0.1"],
    "0.0.0.0": ["0.0.0.0"],
    # DNS answers containing one public and one private address must be blocked.
    "mixed.example": [PUBLIC_IP, "10.1.2.3"],
}


def fake_getaddrinfo(host, port, *args, **kwargs):
    if host not in FAKE_DNS:
        raise socket.gaierror("unknown host")
    return [
        (socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))
        for ip in FAKE_DNS[host]
    ]


@pytest.fixture(autouse=True)
def fake_dns(monkeypatch):
    monkeypatch.setattr(validators.socket, "getaddrinfo", fake_getaddrinfo)


@pytest.fixture
def settings():
    return Settings("g", "https://qdrant.example.test", "q", "t")


# ── validate_public_url ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "https://localhost/",
        "https://127.0.0.1/admin",
        "https://10.0.0.5/",
        "https://192.168.1.20:8501/",
        "https://169.254.169.254/latest/meta-data/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://100.64.0.1/",
        "https://[::1]/",
        "https://[::ffff:127.0.0.1]/",
        "https://0.0.0.0/",
        "https://mixed.example/",
    ],
)
def test_blocks_private_local_and_metadata_hosts(url):
    with pytest.raises(ValidationError, match="Private, local, and metadata"):
        validate_public_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/",  # plain HTTP
        "ftp://example.com/file",
        "file:///etc/passwd",
        "https://user:pass@example.com/",  # embedded credentials
        "https:///no-host",
        "not a url",
    ],
)
def test_blocks_non_https_and_malformed_urls(url):
    with pytest.raises(ValidationError, match="Only public HTTPS URLs"):
        validate_public_url(url)


def test_blocks_unresolvable_host():
    with pytest.raises(ValidationError, match="could not be resolved"):
        validate_public_url("https://does-not-exist.invalid/")


def test_allows_public_https_url():
    url = "https://example.com/paper?id=1"
    assert validate_public_url(url) == url


# ── parse_url_list (max_urls_per_request) ─────────────────────────────────────


def test_url_list_strips_blanks_and_duplicates(settings):
    text = "\n https://example.com/a \n\nhttps://example.com/a\nhttps://example.com/b\n"
    assert parse_url_list(text, settings) == [
        "https://example.com/a",
        "https://example.com/b",
    ]


def test_url_list_allows_exactly_the_limit(settings):
    urls = [f"https://example.com/{i}" for i in range(settings.max_urls_per_request)]
    assert parse_url_list("\n".join(urls), settings) == urls


def test_url_list_rejects_more_than_the_limit(settings):
    capped = replace(settings, max_urls_per_request=2)
    text = "https://example.com/1\nhttps://example.com/2\nhttps://example.com/3"
    with pytest.raises(ValidationError, match="at most 2 URLs"):
        parse_url_list(text, capped)


def test_url_list_empty_input(settings):
    assert parse_url_list("  \n\n", settings) == []


# ── PublicUrlSession (redirect hops) ──────────────────────────────────────────


class FakeAdapter(requests.adapters.BaseAdapter):
    """Answers requests without a network; records every URL it was asked for."""

    def __init__(self, routes: dict[str, tuple[int, dict]]):
        super().__init__()
        self.routes = routes
        self.requested: list[str] = []

    def send(self, request, **kwargs):
        self.requested.append(request.url)
        status, headers = self.routes[request.url]
        response = requests.Response()
        response.status_code = status
        response.headers.update({k: v for k, v in headers.items() if k != "body"})
        response.url = request.url
        response.request = request
        response.raw = io.BytesIO(
            headers.get("body", b"<html><title>ok</title><body>hello</body></html>")
        )
        return response

    def close(self):
        pass


def _session_with(routes):
    session = PublicUrlSession()
    adapter = FakeAdapter(routes)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session, adapter


def test_session_blocks_redirect_to_metadata_address():
    session, adapter = _session_with(
        {
            "https://public.example/": (
                302,
                {"Location": "https://169.254.169.254/latest/meta-data/"},
            )
        }
    )
    with pytest.raises(ValidationError):
        session.get("https://public.example/")
    # The metadata address was never contacted.
    assert adapter.requested == ["https://public.example/"]


def test_session_blocks_redirect_to_plain_http():
    session, adapter = _session_with(
        {"https://public.example/": (301, {"Location": "http://example.com/"})}
    )
    with pytest.raises(ValidationError):
        session.get("https://public.example/")
    assert adapter.requested == ["https://public.example/"]


def test_session_follows_public_redirects():
    session, adapter = _session_with(
        {
            "https://public.example/": (302, {"Location": "https://example.com/final"}),
            "https://example.com/final": (200, {}),
        }
    )
    response = session.get("https://public.example/")
    assert response.status_code == 200
    assert adapter.requested == ["https://public.example/", "https://example.com/final"]


def test_session_caps_redirect_chain():
    session, _ = _session_with(
        {"https://public.example/": (302, {"Location": "https://public.example/"})}
    )
    with pytest.raises(requests.TooManyRedirects):
        session.get("https://public.example/")


def test_session_ignores_environment_proxies():
    assert PublicUrlSession().trust_env is False


# ── load_webpage ──────────────────────────────────────────────────────────────


def test_load_webpage_rejects_internal_url_before_any_fetch(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("WebBaseLoader must not be created for a blocked URL")

    monkeypatch.setattr(paper_loader, "WebBaseLoader", must_not_run)
    with pytest.raises(ValidationError):
        paper_loader.load_webpage("https://169.254.169.254/latest/meta-data/")


def test_load_webpage_uses_the_validating_session(monkeypatch):
    captured = {}

    class FakeLoader:
        def __init__(self, url, session=None, requests_kwargs=None, raise_for_status=False):
            captured.update(
                url=url, session=session, kwargs=requests_kwargs, strict=raise_for_status
            )

        def load(self):
            from langchain_core.documents import Document

            return [Document(page_content="Body text.", metadata={"title": "Page"})]

    monkeypatch.setattr(paper_loader, "WebBaseLoader", FakeLoader)
    docs = paper_loader.load_webpage("https://example.com/paper")
    assert isinstance(captured["session"], PublicUrlSession)
    assert captured["kwargs"]["timeout"] == 30
    assert captured["strict"]
    assert docs and docs[0].metadata["title"] == "Page"


def test_huge_pages_are_refused(monkeypatch):
    monkeypatch.setattr(validators, "validate_public_url", lambda url: url)
    monkeypatch.setattr(validators, "MAX_WEB_PAGE_BYTES", 1000)
    session = PublicUrlSession()
    pages = {"https://a.example/": (200, {}), "https://b.example/": (200, {"body": b"x" * 1001})}
    session.mount("https://", FakeAdapter(pages))
    assert "hello" in session.get("https://a.example/").text
    with pytest.raises(validators.ValidationError, match="smaller"):
        session.get("https://b.example/")


@pytest.mark.parametrize("status", [404, 503])
def test_error_pages_are_not_loaded_as_articles(monkeypatch, status):
    monkeypatch.setattr(validators, "validate_public_url", lambda url: url)
    monkeypatch.setattr(paper_loader, "validate_public_url", lambda url: url)
    session = PublicUrlSession()
    session.mount("https://", FakeAdapter({"https://a.example/": (status, {})}))
    monkeypatch.setattr(paper_loader, "PublicUrlSession", lambda: session)
    with pytest.raises(requests.HTTPError):
        paper_loader.load_webpage("https://a.example/")
