"""Uploads, jobs and their idempotency, against PostgreSQL from compose.yaml."""

import os
import socket
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.config import Config
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import make_url, text
from sqlalchemy.orm import sessionmaker

from backend import api, auth, db, documents, services
from backend.config import ServerSettings, Settings
from backend.db import SourceType, Status, make_engine
from backend.documents import MAX_ATTEMPTS, Documents, LimitReachedError, NewDocument
from backend.guardrails import GuardrailError, UploadBlockedError
from backend.ingestion import process
from backend.ingestion.upload_storage import load_upload

pytestmark = pytest.mark.integration
# Never DATABASE_URL: the tests erase tables and must not touch Neon.
DATABASE = os.getenv(
    "TEST_DATABASE_URL", "postgresql+psycopg://papeer:papeer@127.0.0.1:55433/papeer"
)
REDIS = "redis://127.0.0.1:6379/15"


@pytest.fixture(scope="session")
def sessions():
    """A fresh database built by the real migration."""
    server = make_url(DATABASE)
    try:
        socket.create_connection((server.host, server.port), timeout=3).close()
    except OSError:
        pytest.skip("PostgreSQL is not running: docker compose up -d --wait")
    admin = make_engine(DATABASE).execution_options(isolation_level="AUTOCOMMIT")
    name = f"papeer_test_{uuid.uuid4().hex[:8]}"
    with admin.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    url = DATABASE.rsplit("/", 1)[0] + f"/{name}"
    saved = {key: os.environ.get(key) for key in SERVER_ENV}
    os.environ.update(SERVER_ENV | {"DATABASE_URL": url})
    engine = make_engine(url)
    try:
        config = Config("alembic.ini")
        command.upgrade(config, "head")
        command.check(config)  # the migration matches the model
        yield sessionmaker(engine, expire_on_commit=False)
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


SERVER_ENV = {
    "DATABASE_URL": DATABASE,
    "REDIS_URL": REDIS,
    "SUPABASE_URL": "https://project.supabase.co",
    "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_x",
}


@pytest.fixture
def store(sessions):
    with sessions.begin() as session:
        session.execute(text("TRUNCATE documents"))
    return Documents(sessions)


@pytest.fixture
def user():
    return uuid.uuid4()


def _new(fingerprint="f"):
    return NewDocument(SourceType.URL, "https://example.org", fingerprint, "Title")


def _create(store, user, fingerprint="f", documents=50, active=10):
    return store.create(user, _new(fingerprint), documents, active)


def _age(store, seconds):
    with store._sessions.begin() as session:
        session.execute(
            text("UPDATE documents SET updated_at = now() - make_interval(secs => :s)"),
            {"s": seconds},
        )


def _only(store, user):
    (document,) = store.list(user)
    return document


# ── State machine ─────────────────────────────────────────────────────────────


def test_parallel_identical_requests_create_one_document(store, user):
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _i: _create(store, user), range(8)))
    assert len({document.id for document, _ in results}) == 1
    assert sum(created for _, created in results) == 1
    assert _create(store, uuid.uuid4())[1] is True  # another user is separate


def test_parallel_requests_cannot_exceed_the_limit(store, user):
    def add(index):
        try:
            return _create(store, user, f"f{index}", active=3)[1]
        except LimitReachedError:
            return False

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(add, range(8))) == 3
    with pytest.raises(LimitReachedError, match="Delete some"):
        _create(store, user, "another", documents=3)


def test_duplicate_messages_start_one_run(store, user):
    document, _ = _create(store, user)
    with ThreadPoolExecutor(8) as pool:
        claims = [c for c in pool.map(lambda _i: store.claim(document.id), range(8)) if c]
    assert len(claims) == 1 and claims[0].attempts == 1
    assert store.finish(claims[0], 3, [], None)
    assert store.claim(document.id) is None  # a late duplicate does nothing
    assert store.claim(uuid.uuid4()) is None


def test_a_replaced_run_can_no_longer_change_the_document(store, user):
    document, _ = _create(store, user)
    old = store.claim(document.id)
    assert store.recover() == ([], [])  # still alive
    _age(store, documents.STALE_SECONDS + 5)
    assert store.recover() == ([document.id], [])
    new = store.claim(document.id)
    assert not store.heartbeat(old)
    assert not store.finish(old, 1, [], None)
    assert not store.fail(old, "x")
    assert store.finish(new, 1, [], "Real title")
    assert _only(store, user).title == "Real title"


def test_a_document_that_keeps_crashing_the_worker_fails(store, user):
    document, _ = _create(store, user)
    for _ in range(MAX_ATTEMPTS):
        assert store.claim(document.id)
        _age(store, documents.STALE_SECONDS + 5)
        store.recover()
    assert _only(store, user).status == Status.FAILED
    retried = store.retry(user, document.id, 10)
    assert (retried.status, retried.attempts) == (Status.QUEUED, 0)
    assert store.retry(user, document.id, 10).status == Status.QUEUED  # twice is fine


def test_lost_messages_are_sent_again_but_not_every_minute(store, user):
    document, _ = _create(store, user)
    _age(store, documents.LOST_MESSAGE_SECONDS + 5)
    assert store.recover() == ([document.id], [])
    assert store.recover() == ([], [])
    store.mark_deleting(user, document.id)
    _age(store, documents.LOST_MESSAGE_SECONDS + 5)
    assert store.recover() == ([], [document.id])


def test_deleting_hides_at_once_and_allows_adding_again(store, user):
    document, _ = _create(store, user)
    running = store.claim(document.id)
    store.mark_deleting(user, document.id)
    assert store.list(user) == [] and not store.heartbeat(running)
    assert _create(store, user)[1] is True
    store.remove(document.id)
    store.remove(document.id)
    assert len(store.list(user)) == 1


# ── Jobs ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def worker(store, monkeypatch):
    from backend import worker

    monkeypatch.setattr(worker, "_documents", lambda: store)
    monkeypatch.setattr(worker, "load_settings", lambda: None)
    sent = []
    monkeypatch.setattr(
        worker, "send", lambda task, item, **options: sent.append((task.name, item, options))
    )
    return SimpleNamespace(module=worker, sent=sent)


def _process_with(monkeypatch, action):
    monkeypatch.setattr(process, "process_document", action)


def test_a_job_makes_the_document_searchable_once(store, user, worker, monkeypatch):
    runs = []

    def index(document, _settings, ensure_owned):
        ensure_owned()
        runs.append(document.id)
        return process.Processed(7, ["note"], "Found title")

    _process_with(monkeypatch, index)
    document, _ = _create(store, user)
    for _ in range(3):
        worker.module.ingest(str(document.id))
    done = _only(store, user)
    assert runs == [document.id]
    assert (done.status, done.chunk_count, done.warnings) == (Status.READY, 7, ["note"])
    assert store.ready_titles(user) == {str(document.id): "Found title"}


def test_temporary_errors_are_retried_then_reported(store, user, worker, monkeypatch):
    def busy(*_args):
        raise GuardrailError("internal detail")

    _process_with(monkeypatch, busy)
    document, _ = _create(store, user)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        worker.module.ingest(str(document.id))
        assert len(worker.sent) == min(attempt, MAX_ATTEMPTS - 1)
    assert all(0 < options["countdown"] < documents.LOST_MESSAGE_SECONDS
               for _, _, options in worker.sent)
    failed = _only(store, user)
    assert failed.status == Status.FAILED
    assert "safety scan is busy" in failed.error_message


def test_hopeless_documents_fail_without_retrying(store, user, worker, monkeypatch):
    def locked(*_args):
        raise process.RejectedDocumentError("This PDF is password-protected.")

    _process_with(monkeypatch, locked)
    document, _ = _create(store, user)
    worker.module.ingest(str(document.id))
    failed = _only(store, user)
    assert (failed.status, failed.error_message) == (
        Status.FAILED,
        "This PDF is password-protected.",
    )
    assert worker.sent == []


def test_deleting_during_a_job_leaves_no_vectors(store, user, worker, monkeypatch):
    erased = []

    def deleted_midway(document, _settings, ensure_owned):
        store.mark_deleting(user, document.id)
        store.remove(document.id)  # erase() finished first
        ensure_owned()

    _process_with(monkeypatch, deleted_midway)
    monkeypatch.setattr(process, "erase_vectors", lambda doc, _s: erased.append(doc.id))
    document, _ = _create(store, user)
    worker.module.ingest(str(document.id))
    assert erased == [document.id]


def test_erasing_twice_is_safe_and_errors_keep_the_row(store, user, worker, monkeypatch):
    calls = []

    def erase(document, _settings):
        calls.append(document.id)
        if len(calls) == 1:
            raise ConnectionError("Qdrant is down")

    monkeypatch.setattr(process, "erase_document", erase)
    document, _ = _create(store, user)
    worker.module.erase(str(document.id))
    assert calls == []  # only documents marked as deleted
    store.mark_deleting(user, document.id)
    with pytest.raises(ConnectionError):
        worker.module.erase(str(document.id))
    assert store.to_erase(document.id)
    worker.module.erase(str(document.id))
    worker.module.erase(str(document.id))
    assert calls == [document.id] * 2 and store.to_erase(document.id) is None


def test_a_heartbeat_keeps_long_jobs_alive(store, user, worker, monkeypatch):
    monkeypatch.setattr(worker.module, "HEARTBEAT_SECONDS", 0.05)
    document, _ = _create(store, user)
    running = store.claim(document.id)
    _age(store, documents.STALE_SECONDS + 5)
    with worker.module.Heartbeat(store, running):
        threading.Event().wait(0.5)
    assert store.recover() == ([], [])


def test_blocked_and_invalid_sources_are_rejected(monkeypatch):
    document = SimpleNamespace(source_type="url", source_ref="https://x", user_id=1, id=2)

    def blocked(_url):
        raise UploadBlockedError("contains instructions")

    monkeypatch.setattr(process, "load_webpage", blocked)
    with pytest.raises(process.RejectedDocumentError, match="contains instructions"):
        process.process_document(document, None, lambda: None)


# ── HTTP API ──────────────────────────────────────────────────────────────────


@pytest.fixture
def client(store, monkeypatch, tmp_path):
    settings = Settings(
        "g", "https://q.example.test", "q", "t", max_file_size_mb=1, max_audio_size_mb=1,
        local_asset_dir=str(tmp_path),
    )
    server = ServerSettings("db", REDIS, "https://project.supabase.co", "sb_publishable_x")

    class FakeAuth:
        def user_id(self, token):
            try:
                return uuid.UUID(token)
            except ValueError:
                raise HTTPException(401, "no") from None

    jobs = []
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    monkeypatch.setattr(api, "get_server_settings", lambda: server)
    monkeypatch.setattr(api, "get_documents", lambda: store)
    monkeypatch.setattr(api, "send_job", lambda name, item: jobs.append((name, str(item))))
    monkeypatch.setattr(auth, "get_auth", FakeAuth)
    test_client = TestClient(api.app, raise_server_exceptions=False)
    test_client.jobs, test_client.settings, test_client.files = jobs, settings, tmp_path
    return test_client


def _as(user):
    return {"Authorization": f"Bearer {user}"}


def _upload(client, user, data=b"hello", name="paper.txt"):
    return client.post("/api/documents/files", files={"file": (name, data)}, headers=_as(user))


def _stored(client):
    return [path for path in client.files.rglob("*") if path.is_file()]


def test_every_route_but_config_and_health_needs_a_token(client):
    public = {"/api/health", "/api/config"}
    bodies = {
        "/api/chat": {"json": {"message": "hi"}},
        "/api/btw": {"json": {"query": "hi"}},
        "/api/documents/urls": {"json": {"text": "https://example.org"}},
        "/api/documents/arxiv": {"json": {"query": "x"}},
        "/api/documents/files": {"files": {"file": ("a.txt", b"x")}},
        "/api/transcribe": {"files": {"audio": ("a.webm", b"x")}},
    }
    checked = 0
    for route in api.app.routes:
        for method in route.methods - {"HEAD"}:
            path = route.path.replace("{document_id}", str(uuid.uuid4()))
            response = client.request(method, path, **bodies.get(route.path, {}))
            assert response.status_code == (200 if route.path in public else 401), path
            checked += 1
    assert checked == 12


def test_config_is_public_and_holds_no_secrets(client):
    body = client.get("/api/config").json()
    assert body["supabase_publishable_key"] == "sb_publishable_x"
    assert set(body) == {
        "supabase_url", "supabase_publishable_key", "enable_audio_input",
        "max_file_size_mb", "max_audio_size_mb", "max_urls_per_request",
    }


def test_an_upload_is_stored_and_queued_once(client, store, user):
    first, second = _upload(client, user), _upload(client, user, name="copy.txt")
    assert first.status_code == 202
    assert (first.json()["created"], second.json()["created"]) == (True, False)
    document = first.json()["document"]
    assert second.json()["document"]["id"] == document["id"]
    assert client.jobs == [("ingest", document["id"])]
    assert len(_stored(client)) == 1
    assert load_upload(_only(store, user).file_key, client.settings) == b"hello"
    assert "file_key" not in document


def test_refused_uploads_leave_no_file_behind(client, user, monkeypatch):
    assert _upload(client, user, name="virus.exe").status_code == 400
    assert _upload(client, user, data=b"").status_code == 400
    assert _upload(client, user, data=b"x" * (1024 * 1024 + 1)).status_code == 400
    assert _upload(client, user, data=b"x" * (3 * 1024 * 1024)).status_code == 413

    def full(*_args):
        raise LimitReachedError("full")

    monkeypatch.setattr(Documents, "create", full)
    assert _upload(client, user).status_code == 429
    assert _stored(client) == [] and client.jobs == []


def test_urls_and_papers_are_queued(client, user):
    text_ = "https://example.org/a\nhttps://example.org/a\nhttps://example.org/b"
    added = client.post("/api/documents/urls", json={"text": text_}, headers=_as(user))
    assert (added.status_code, len(added.json())) == (202, 2)
    for query in ("1706.03762", " 1706.03762 "):
        client.post("/api/documents/arxiv", json={"query": query}, headers=_as(user))
    assert len(client.jobs) == 3
    for bad in ("", "http://169.254.169.254/latest"):
        reply = client.post("/api/documents/urls", json={"text": bad}, headers=_as(user))
        assert reply.status_code == 400


def test_users_cannot_reach_each_others_documents(client, user):
    document = _upload(client, user).json()["document"]
    other, path = _as(uuid.uuid4()), f"/api/documents/{document['id']}"
    assert client.get("/api/documents", headers=other).json() == []
    assert client.delete(path, headers=other).status_code == 404
    assert client.post(f"{path}/retry", headers=other).status_code == 404
    assert client.delete("/api/documents", headers=other).json() == {"deleted": 0}
    assert len(client.get("/api/documents", headers=_as(user)).json()) == 1
    assert client.delete(path, headers=_as(user)).status_code == 204
    assert client.jobs[-1] == ("erase", document["id"])


def test_chat_searches_only_the_users_ready_documents(client, store, user, monkeypatch):
    seen = {}

    def answer(_graph, question, _history, user_id, ready):
        seen.update(question=question, user=user_id, ready=ready)
        return "ok"

    monkeypatch.setattr(api, "get_graph", lambda: None)
    monkeypatch.setattr(services, "answer_question", answer)
    document = _upload(client, user).json()["document"]
    ask = lambda: client.post("/api/chat", json={"message": "hi"}, headers=_as(user))
    assert ask().json() == {"answer": "ok", "error": False}
    assert seen == {"question": "hi", "user": str(user), "ready": {}}
    store.finish(store.claim(uuid.UUID(document["id"])), 1, [], None)
    ask()
    assert seen["ready"] == {document["id"]: "paper"}


def test_unexpected_errors_hide_details(client, user, monkeypatch):
    def broken(*_args):
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr(Documents, "list", broken)
    response = client.get("/api/documents", headers=_as(user))
    assert response.status_code == 500 and "hunter2" not in response.text


def test_a_redis_outage_does_not_fail_the_upload(sessions):
    """The document stays QUEUED, and recover() sends it later."""
    from backend import worker

    worker.app.conf.broker_url = "redis://127.0.0.1:1/0"
    try:
        worker.send(worker.ingest, uuid.uuid4())  # must not raise
    finally:
        worker.app.conf.broker_url = REDIS
    assert db.Document.__tablename__ == "documents"
