"""The HTTP API: authorization, uploads, jobs, limits and health."""

import itertools
import uuid

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from backend import api, arxiv_papers, auth, metrics, providers, services
from backend.auth import Principal
from backend.db import Status
from backend.ingestion.asset_store import LocalAssetStore
from backend.ingestion.pipeline import make_asset_store
from backend.jobs.store import JobStore

pytestmark = pytest.mark.integration
PUBLIC = {"/api/health", "/api/health/live", "/api/health/ready", "/api/config", "/api/metrics"}


@pytest.fixture
def client(system, monkeypatch):
    class FakeAuth:
        """Tokens are "<user id>" or "admin:<user id>"."""

        def verify(self, token):
            try:
                return Principal(uuid.UUID(token.removeprefix("admin:")), token.startswith("admin:"))
            except ValueError:
                raise HTTPException(401, "no") from None

    monkeypatch.setattr(api, "get_settings", lambda: system.settings)
    monkeypatch.setattr(api, "get_server_settings", lambda: system.server)
    monkeypatch.setattr(api, "get_store", lambda: system.store)
    monkeypatch.setattr(api, "get_session_factory", lambda: system.sessions)
    monkeypatch.setattr(auth, "get_auth", FakeAuth)
    return TestClient(api.app, raise_server_exceptions=False)


def _as(user, **headers):
    return {"Authorization": f"Bearer {user}", **headers}


def _upload(client, user, data=b"hello", name="paper.txt", path="/api/documents", **headers):
    return client.post(path, files={"file": (name, data)}, headers=_as(user, **headers))


def test_every_route_needs_a_token(client):
    bodies = {
        "/api/chat": {"json": {"message": "hi"}},
        "/api/btw": {"json": {"query": "hi"}},
        "/api/documents/urls": {"json": {"text": "https://example.org"}},
        "/api/documents/arxiv": {"json": {"query": "x"}},
        "/api/documents": {"files": {"file": ("a.txt", b"x")}},
        "/api/documents/{document_id}/versions": {"files": {"file": ("a.txt", b"x")}},
        "/api/transcribe": {"files": {"audio": ("a.webm", b"x")}},
    }
    checked = 0
    for route in api.app.routes:
        if route.path in PUBLIC:
            continue
        path = route.path.replace("{document_id}", str(uuid.uuid4()))
        path = path.replace("{job_id}", str(uuid.uuid4()))
        path = path.replace("{version}", "1").replace("{arxiv_id}", "1706.03762")
        for method in route.methods - {"HEAD"}:
            options = bodies.get(route.path, {}) if method == "POST" else {}
            assert client.request(method, path, **options).status_code == 401, (method, path)
            checked += 1
    assert checked == 23


def test_an_upload_returns_ids_at_once(client, system, user):
    response = _upload(client, user, **{"X-Request-ID": "trace-1"})
    assert response.status_code == 202
    body = response.json()
    assert (body["status"], body["created"], body["title"]) == ("PENDING", True, "paper")
    assert system.embeddings.embedded == 0
    job = client.get(f"/api/jobs/{body['job_id']}", headers=_as(user)).json()
    assert (job["current_stage"], job["progress"], job["attempt_count"]) == (None, None, 0)
    assert system.store.get_job(user, uuid.UUID(body["job_id"])).correlation_id == "trace-1"
    system.settle()
    status = client.get(f"/api/documents/{body['document_id']}/status", headers=_as(user)).json()
    assert status["job"]["status"] == "COMPLETED"
    assert (status["version"], status["searchable_version"]) == (1, 1)
    assert "file_key" not in str(status) and "lease" not in str(status)


def test_repeated_uploads_give_the_same_job(client, system, user):
    first = _upload(client, user, **{"Idempotency-Key": "key-12345"}).json()
    same_request = _upload(client, user, **{"Idempotency-Key": "key-12345"}).json()
    same_content = _upload(client, user, name="copy.txt").json()
    assert first["job_id"] == same_request["job_id"] == same_content["job_id"]
    assert [first["created"], same_request["created"], same_content["created"]] == [
        True, False, False,
    ]
    reused = _upload(client, user, b"other", **{"Idempotency-Key": "key-12345"})
    assert (reused.status_code, reused.json()["code"]) == (422, "idempotency_key_reused")
    assert len(system.stored("uploads")) == 1


@pytest.mark.parametrize(
    ("name", "data", "status"),
    [
        ("virus.exe", b"x", 400),
        ("../../etc/passwd", b"x", 400),
        ("a.txt", b"", 400),
        ("fake.pdf", b"plain text", 400),
        ("hidden.txt", b"%PDF-1.7", 400),
        ("binary.txt", b"a\x00b", 400),
        ("big.txt", b"x" * (1024 * 1024 + 1), 413),
        ("huge.txt", b"x" * (12 * 1024 * 1024), 413),
    ],
    ids=["type", "path", "empty", "not-a-pdf", "hidden-pdf", "binary", "big", "huge"],
)
def test_bad_uploads_are_refused(client, system, user, name, data, status):
    response = _upload(client, user, data, name)
    assert response.status_code == status
    assert set(response.json()) == {"detail", "code", "request_id"}
    assert system.stored() == [] and system.store.list(user) == []


def test_a_storage_outage_is_reported_and_leaves_no_document(client, system, user, monkeypatch):
    def down(*_args):
        raise ConnectionError("https://key:secret@storage")

    monkeypatch.setattr(LocalAssetStore, "put_file", down)
    response = _upload(client, user)
    assert response.status_code == 503 and "secret" not in response.text
    assert system.store.list(user) == []


def test_uploads_are_accepted_while_redis_is_down(client, system, user, monkeypatch):
    def down():
        raise ConnectionError

    with monkeypatch.context() as patch:
        patch.setattr(providers, "get_redis", down)
        system.redis_up = False
        assert _upload(client, user).status_code == 202
        assert client.get("/api/health/ready").json() == {"database": "ok", "redis": "unavailable"}
    system.redis_up = True
    system.skip(120)
    system.settle()
    assert [item.job.status for item in system.store.list(user)] == [Status.COMPLETED]


def test_a_database_outage_is_a_503(client, user, monkeypatch):
    def down(*_args, **_kwargs):
        raise OperationalError("SELECT secret", {}, OSError("password=hunter2"))

    for name in ("list", "ping"):
        monkeypatch.setattr(JobStore, name, down)
    response = client.get("/api/documents", headers=_as(user))
    assert (response.status_code, response.headers["Retry-After"]) == (503, "10")
    assert "hunter2" not in response.text
    assert client.get("/api/health/ready").status_code == 503
    assert client.get("/api/health/live").status_code == 200


def test_missing_tables_are_named_in_the_log(client, system, user, caplog):
    with system.sessions.begin() as db:
        db.execute(text("ALTER TABLE ingestion_jobs RENAME TO hidden"))
    try:
        assert client.get("/api/documents", headers=_as(user)).status_code == 503
        ready = client.get("/api/health/ready")
        assert (ready.status_code, ready.json()["database"]) == (503, "tables missing")
    finally:
        with system.sessions.begin() as db:
            db.execute(text("ALTER TABLE hidden RENAME TO ingestion_jobs"))
    assert caplog.text.count("alembic upgrade head") == 2


def test_overload_is_a_503_with_retry_after(client, user, limits):
    limits(max_queue_depth=1)
    assert _upload(client, user).status_code == 202
    refused = _upload(client, uuid.uuid4())
    assert (refused.status_code, refused.json()["code"]) == (503, "overloaded")
    assert refused.headers["Retry-After"]


def test_other_users_get_404_everywhere(client, system, user):
    added = _upload(client, user).json()
    other = uuid.uuid4()
    document, job = f"/api/documents/{added['document_id']}", f"/api/jobs/{added['job_id']}"
    for method, path in [
        ("GET", f"{document}/status"), ("DELETE", document), ("GET", job),
        ("POST", f"{job}/cancel"), ("POST", f"{job}/retry"),
    ]:
        assert client.request(method, path, headers=_as(other)).status_code == 404, path
    assert _upload(client, other, b"x", path=f"{document}/versions").status_code == 404
    assert client.get("/api/documents", headers=_as(other)).json() == []
    assert client.delete("/api/documents", headers=_as(other)).json() == {"deleted": 0}
    assert len(client.get("/api/documents", headers=_as(user)).json()) == 1


def test_cancel_retry_replace_and_delete(client, system, user):
    added = _upload(client, user).json()
    job, document = f"/api/jobs/{added['job_id']}", f"/api/documents/{added['document_id']}"
    assert client.post(f"{job}/cancel", headers=_as(user)).json()["status"] == "CANCELLED"
    assert client.post(f"{job}/retry", headers=_as(user)).status_code == 202
    system.settle()
    late = client.post(f"{job}/cancel", headers=_as(user))
    assert (late.status_code, late.json()["code"]) == (409, "conflict")
    new = _upload(client, user, b"version two", path=f"{document}/versions").json()
    assert new["document_id"] == added["document_id"] and new["job_id"] != added["job_id"]
    system.settle()
    assert client.get(f"{document}/status", headers=_as(user)).json()["searchable_version"] == 2
    assert client.delete(document, headers=_as(user)).status_code == 202
    assert client.get(f"{document}/status", headers=_as(user)).status_code == 404
    system.settle()
    assert system.stored() == [] and system.all_points() == []


def test_urls_and_papers(client, system, user):
    body = {"text": "https://example.org/a\nhttps://example.org/a\nhttps://example.org/b"}
    assert len(client.post("/api/documents/urls", json=body, headers=_as(user)).json()) == 2
    ids = {
        client.post("/api/documents/arxiv", json={"query": q}, headers=_as(user)).json()["job_id"]
        for q in ("1706.03762", " 1706.03762 ")
    }
    assert len(ids) == 1
    for bad in ("", "http://169.254.169.254/latest"):
        response = client.post("/api/documents/urls", json={"text": bad}, headers=_as(user))
        assert response.status_code == 400


def test_dead_letters_are_for_administrators(client, system, user, limits):
    limits(job_max_attempts=1)
    added = _upload(client, user).json()
    system.dispatch()
    assert system.store.claim(uuid.UUID(added["job_id"]), "prepare", "w")
    system.skip(130)
    system.store.recover()
    admin = f"admin:{uuid.uuid4()}"
    retry = f"/api/admin/jobs/{added['job_id']}/retry"
    for method, path in [("GET", "/api/admin/dead-letters"), ("POST", retry)]:
        assert client.request(method, path, headers=_as(user)).status_code == 403
    (dead,) = client.get("/api/admin/dead-letters", headers=_as(admin)).json()
    assert (dead["job_id"], dead["error_code"]) == (added["job_id"], "worker_lost")
    assert client.post(retry, headers=_as(admin)).status_code == 202
    events = client.get(f"/api/admin/jobs/{added['job_id']}/events", headers=_as(admin)).json()
    assert (events[-1]["action"], events[-1]["actor"]) == ("manual_retry", admin)
    system.redis.clear()
    system.settle()
    assert [item.job.status for item in system.store.list(user)] == [Status.COMPLETED]


def test_the_chunks_of_a_document_are_shown_to_its_owner_only(client, system, user):
    added = _upload(client, user, b"alpha beta gamma").json()
    path = f"/api/documents/{added['document_id']}/chunks"
    not_ready = client.get(path, headers=_as(user))
    assert not_ready.status_code == 409
    system.settle()
    body = client.get(path, headers=_as(user)).json()
    assert (body["document_id"], body["version"], body["title"]) == (
        added["document_id"], 1, "paper",
    )
    assert [chunk["index"] for chunk in body["chunks"]] == list(range(len(body["chunks"])))
    assert "alpha beta gamma" in " ".join(chunk["text"] for chunk in body["chunks"])
    assert client.get(path, headers=_as(uuid.uuid4())).status_code == 404


def test_chunks_and_cited_passages_are_highlighted_in_the_pdf(client, system, user):
    import fitz

    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Self-attention relates the positions of a sequence. " * 3)
    added = _upload(client, user, pdf.tobytes(), "a.pdf").json()
    system.settle()
    path = f"/api/documents/{added['document_id']}/versions/1/highlighted"

    def annotations(response):
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"
        assert "no-store" in response.headers["cache-control"]
        with fitz.open(stream=response.content, filetype="pdf") as marked:
            return [(a.type[1], a.info["content"]) for a in marked[0].annots()]

    # Every chunk, numbered as in the chunk list.
    every = annotations(client.get(path, headers=_as(user)))
    assert ("Square", "Chunk #1 (text)") in every and ("FreeText", "#1") in every
    # The passage an answer used: by its boxes, or by its words.
    box = client.get(
        f"/api/documents/{added['document_id']}/chunks", headers=_as(user)
    ).json()["chunks"][0]["box"]
    by_box = {"page": 1, "boxes": ",".join(map(str, box))}
    assert annotations(client.get(path, params=by_box, headers=_as(user))) == [
        ("Highlight", "Passage used in the answer")
    ]
    by_words = {"page": 1, "quote": "Self-attention relates the positions of a sequence."}
    assert annotations(client.get(path, params=by_words, headers=_as(user)))[0][0] == "Highlight"
    for params in ({"page": 1, "boxes": "1,2,3"}, {"page": 1, "boxes": "5,5,1,1"}, {"page": 0}):
        assert client.get(path, params=params, headers=_as(user)).status_code == 422
    assert client.get(path, headers=_as(uuid.uuid4())).status_code == 404


def test_chat_uses_only_complete_documents(client, system, user, monkeypatch):
    seen = []
    monkeypatch.setattr(api, "get_graph", lambda: None)
    sources = [{"id": "S1", "document_id": "d:1"}]
    monkeypatch.setattr(
        services,
        "ask",
        lambda *args, **_: seen.append(args[3:]) or services.Answer("ok", sources),
    )
    added = _upload(client, user).json()
    for _ in range(2):
        response = client.post("/api/chat", json={"message": "hi"}, headers=_as(user))
        assert response.json() == {"answer": "ok", "error": False, "sources": sources}
        system.settle()
    assert seen == [(str(user), {}), (str(user), {f"{added['document_id']}:1": "paper"})]


def test_invalid_input_is_never_repeated_back(client, user):
    response = client.post("/api/chat", json={"message": {"a": "SECRET"}}, headers=_as(user))
    assert response.status_code == 422 and "SECRET" not in response.text


def test_metrics(client, system, user, monkeypatch):
    assert client.get("/api/metrics").status_code == 404
    _upload(client, user)
    _upload(client, user, b"\xff\xfe")
    system.settle()
    _upload(client, user, b"waiting")
    providers.announce_worker("w", 2)
    providers.record_usage("groq", "m", calls=1, input_tokens=2_000_000, rate_limited=1)
    monkeypatch.setenv("MODEL_PRICES", '{"m": [0.5, 1]}')
    page = client.get("/api/metrics", headers=_as("m" * 20)).text
    for line in (
        'papeer_jobs{status="PENDING",phase="prepare"} 1.0',
        'papeer_jobs_finished_24h{status="COMPLETED"} 1.0',
        'papeer_jobs_finished_24h{status="FAILED"} 1.0',
        "papeer_job_success_ratio_24h 0.5",
        "papeer_worker_slots 2.0",
        'papeer_provider_usage_today{provider="groq",model="m",kind="rate_limited"} 1.0',
        'papeer_provider_cost_usd_today{model="m"} 1.0',
        "papeer_redis_up 1.0",
    ):
        assert line in page, page
    assert 'stage_duration_seconds_24h{stage="PARSING"' in page
    names = [line.split("{")[0].split(" ")[0] for line in page.splitlines() if line[0] != "#"]
    assert len([name for name, _ in itertools.groupby(names)]) == len(set(names))
    monkeypatch.setattr(providers, "usage_today", lambda: 1 / 0)
    assert "papeer_redis_up 0.0" in metrics.render(system.sessions)


# ── Sources of answers ────────────────────────────────────────────────────────

PDF = b"%PDF-1.4\n%fake but enough for the route\n"


def _source(client, user, document_id, version=1, part="source"):
    path = f"/api/documents/{document_id}/versions/{version}/{part}"
    return client.get(path, headers=_as(user))


def test_an_uploaded_pdf_can_be_previewed_by_its_owner_only(client, user):
    added = _upload(client, user, PDF, name="attention.pdf").json()
    body = _source(client, user, added["document_id"]).json()
    file_url = f"/api/documents/{added['document_id']}/versions/1/file"
    assert body | {"document_id": None} == {
        "document_id": None,
        "version": 1,
        "title": "attention",
        "source_type": "upload",
        "media_type": "application/pdf",
        "file_url": file_url,
        "web_url": None,
        "arxiv_id": None,
    }
    response = client.get(file_url, headers=_as(user))
    assert response.status_code == 200 and response.content == PDF
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["cache-control"] == "private, no-store"

    stranger = uuid.uuid4()
    assert _source(client, stranger, added["document_id"]).status_code == 404
    assert _source(client, stranger, added["document_id"], part="file").status_code == 404
    assert _source(client, user, added["document_id"], version=2).status_code == 404


def test_text_files_are_shown_as_plain_text(client, user):
    added = _upload(client, user, b"# Notes\n<script>x</script>", name="notes.md").json()
    assert _source(client, user, added["document_id"]).json()["media_type"].startswith(
        "text/plain"
    )
    response = _source(client, user, added["document_id"], part="file")
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["x-content-type-options"] == "nosniff"


def test_a_lost_file_says_so(client, system, user):
    added = _upload(client, user, PDF, name="gone.pdf").json()
    job = system.store.get_version(user, uuid.UUID(added["document_id"]), 1).job
    make_asset_store(system.settings).delete(job.file_key)
    response = _source(client, user, added["document_id"], part="file")
    assert response.status_code == 404 and "no longer available" in response.json()["detail"]


def test_web_and_arxiv_sources(client, user, monkeypatch):
    page = client.post(
        "/api/documents/urls", json={"text": "https://example.org/post"}, headers=_as(user)
    ).json()[0]
    body = _source(client, user, page["document_id"]).json()
    assert (body["web_url"], body["file_url"], body["arxiv_id"]) == (
        "https://example.org/post",
        None,
        None,
    )

    asked = []
    monkeypatch.setattr(arxiv_papers, "resolve", lambda q: asked.append(q) or "1706.03762")
    paper = client.post(
        "/api/documents/arxiv", json={"query": "Attention is all you need"}, headers=_as(user)
    ).json()
    body = _source(client, user, paper["document_id"]).json()
    assert asked == ["Attention is all you need"]
    assert (body["source_type"], body["arxiv_id"], body["file_url"], body["media_type"]) == (
        "arxiv",
        "1706.03762",
        "/api/arxiv/1706.03762/pdf",
        "application/pdf",
    )
    assert _source(client, user, paper["document_id"], part="file").status_code == 404

    def offline(_query):
        raise arxiv_papers.ArxivUnavailableError

    monkeypatch.setattr(arxiv_papers, "resolve", offline)
    body = _source(client, user, paper["document_id"]).json()
    assert (body["arxiv_id"], body["file_url"]) == (None, None)


def test_arxiv_details_and_pdf(client, system, user, monkeypatch):
    feed = (
        b'<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
        b"<title>Attention Is All\n You Need</title><summary> We propose. </summary>"
        b"<published>2017-06-12T17:57:34Z</published>"
        b"<author><name>Ashish Vaswani</name></author><author><name>Noam Shazeer</name></author>"
        b"</entry></feed>"
    )
    fetched = []

    def fetch(url, limit):
        fetched.append(url)
        return feed if "export.arxiv.org" in url else PDF

    monkeypatch.setattr(arxiv_papers, "_fetch", fetch)
    arxiv_papers.paper_details.cache_clear()
    details = client.get("/api/arxiv/1706.03762v7", headers=_as(user)).json()
    assert details == {
        "arxiv_id": "1706.03762",
        "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani", "Noam Shazeer"],
        "summary": "We propose.",
        "published": "2017-06-12",
        "abs_url": "https://arxiv.org/abs/1706.03762",
        "pdf_url": "https://arxiv.org/pdf/1706.03762",
    }
    for _ in range(2):  # downloaded once, then kept
        response = client.get("/api/arxiv/1706.03762/pdf", headers=_as(user))
        assert response.status_code == 200 and response.content == PDF
    assert fetched == [
        "https://export.arxiv.org/api/query?id_list=1706.03762v7",
        "https://arxiv.org/pdf/1706.03762",
    ]
    # Only ArXiv ids reach arxiv.org: nothing else can be fetched through here.
    for bad in ("evil.example", "1706.03762@evil", "..%2Fsecret"):
        assert client.get(f"/api/arxiv/{bad}/pdf", headers=_as(user)).status_code in {400, 404}
    assert len(fetched) == 2
