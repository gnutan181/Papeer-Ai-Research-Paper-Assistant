"""A whole job system in one process: real PostgreSQL and Redis, an in-memory
Qdrant, files in a temporary folder, and no models or paid APIs.

Messages are delivered by the test, so it can lose, repeat or delay them.
"""

from __future__ import annotations

import os
import socket
import uuid
from dataclasses import replace

import pytest
import redis
from alembic import command
from alembic.config import Config
from qdrant_client import QdrantClient
from sqlalchemy import make_url, text
from sqlalchemy.orm import sessionmaker

from backend import providers, vector_store, worker
from backend.config import ServerSettings, Settings
from backend.db import Document, Job, SourceType, index_id, make_engine
from backend.dispatcher import Dispatcher
from backend.ingestion.pipeline import make_asset_store
from backend.jobs import pipeline
from backend.jobs.store import JobStore, NewSource
from backend.retrieval import multimodal_store

# Never DATABASE_URL: these tests erase tables.
DATABASE = os.getenv(
    "TEST_DATABASE_URL", "postgresql+psycopg://papeer:papeer@127.0.0.1:55433/papeer"
)
REDIS = os.getenv("TEST_REDIS_URL", "redis://127.0.0.1:6379/15")
TIMES = {
    "ingestion_jobs": (
        "created_at", "queued_at", "started_at", "deadline_at", "next_retry_at",
        "completed_at", "lease_expires_at", "heartbeat_at",
    ),
    "outbox": ("created_at", "available_at", "published_at"),
    "documents": ("created_at", "deleted_at"),
    "stored_files": ("created_at",),
    "upload_requests": ("created_at",),
}


def _require(host: str, port: int) -> None:
    try:
        socket.create_connection((host, port), timeout=3).close()
    except OSError:
        if os.getenv("CI") or os.getenv("PAPEER_REQUIRE_SERVICES"):
            raise
        pytest.skip("Start the test services first: docker compose up -d --wait")


@pytest.fixture(scope="session")
def sessions():
    """A fresh database built by the real migration."""
    server = make_url(DATABASE)
    _require(server.host, server.port)
    admin = make_engine(DATABASE).execution_options(isolation_level="AUTOCOMMIT")
    name = f"papeer_test_{uuid.uuid4().hex[:8]}"
    with admin.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    url = server.set(database=name).render_as_string(hide_password=False)
    before = os.environ["DATABASE_URL"]
    os.environ["DATABASE_URL"] = url
    engine = make_engine(url)
    try:
        config = Config("alembic.ini")
        command.upgrade(config, "head")
        command.check(config)  # the migration matches the models
        yield sessionmaker(engine, expire_on_commit=False)
    finally:
        os.environ["DATABASE_URL"] = before
        engine.dispose()
        with admin.connect() as connection:
            connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))


class FakeEmbeddings:
    def __init__(self):
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return [[0.1] * vector_store.EMBEDDING_DIM for _ in texts]

    def embed_query(self, _text):
        return [0.1] * vector_store.EMBEDDING_DIM


class System:
    def __init__(self, sessions, settings, server, qdrant, embeddings):
        self.sessions, self.settings, self.server = sessions, settings, server
        self.qdrant, self.embeddings = qdrant, embeddings
        self.store = JobStore(sessions, server)
        self.redis: list = []  # messages "in Redis"
        self.redis_up = True
        self.dispatcher = Dispatcher(self.store, server, lambda: settings, self._publish)
        self.files = make_asset_store(settings)

    def _publish(self, message):
        if not self.redis_up:
            raise redis.ConnectionError("down")
        self.redis.append(message)

    # ── Doing things ──────────────────────────────────────────────────────────

    def submit(self, user, data=b"alpha beta gamma", name="paper.txt", document_id=None, **kw):
        import hashlib

        key = f"uploads/{user}/{uuid.uuid4()}.{name.rsplit('.', 1)[-1]}"
        self.store.record_file(key, user)
        self.files.put(data, key)
        source = NewSource(
            SourceType.UPLOAD, name, hashlib.sha256(data).hexdigest(), "paper", key, len(data)
        )
        return self.store.submit(user, source, "test-request", document_id, **kw)[0].job

    def dispatch(self):
        self.dispatcher.publish_due()
        return self.redis

    def deliver(self, message):
        """What Celery does with one message."""
        if message.kind == "ingest":
            worker.run.run(str(message.job_id), message.phase, message.correlation_id)
        elif message.kind == "clean_version":
            worker.clean.run(str(message.job_id), message.correlation_id)
        else:
            worker.erase.run(str(message.document_id), message.correlation_id)

    def step(self):
        """Send what is due and process exactly one message."""
        self.dispatch()
        message = self.redis.pop(0)
        self.deliver(message)
        return message

    def settle(self, skipping=0):
        """Run until nothing is left, optionally jumping over retry delays."""
        for _ in range(60):
            if self.dispatch():
                self.deliver(self.redis.pop(0))
                continue
            if not skipping or self.store.seconds_until_work() is None:
                return
            self.skip(skipping)
            self.store.recover()
        raise AssertionError("the system did not settle")

    def skip(self, seconds):
        """Let time pass, by moving every stored time into the past."""
        with self.sessions.begin() as db:
            for table, columns in TIMES.items():
                changes = ", ".join(f"{c} = {c} - make_interval(secs => :s)" for c in columns)
                db.execute(text(f"UPDATE {table} SET {changes}"), {"s": seconds})
        client = providers.get_redis()
        for key in client.scan_iter("papeer:pause:*"):
            left = client.pttl(key) - int(seconds * 1000)
            client.pexpire(key, left) if left > 0 else client.delete(key)

    # ── Looking at things ─────────────────────────────────────────────────────

    def job(self, job) -> Job:
        with self.sessions() as db:
            return db.get(Job, job.id)

    def document(self, job) -> Document | None:
        with self.sessions() as db:
            return db.get(Document, job.document_id)

    def points(self, job) -> int:
        version = index_id(job.document_id, job.document_version)
        return sum(1 for point in self.all_points() if point.payload["document_id"] == version)

    def all_points(self):
        found = []
        for name in (self.settings.qdrant_collection, self.settings.multimodal_collection):
            if self.qdrant.collection_exists(name):
                found += self.qdrant.scroll(name, limit=10_000)[0]
        return found

    def stored(self, prefix=""):
        root = self.files.root
        return [
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() and path.relative_to(root).as_posix().startswith(prefix)
        ]

    def actions(self, job):
        return [event.action for event in self.store.events(job.id)]


@pytest.fixture
def system(sessions, monkeypatch, tmp_path):
    address = make_url(REDIS.replace("redis://", "http://"))
    _require(address.host, address.port)
    client = redis.Redis.from_url(REDIS, decode_responses=True)
    client.flushdb()
    with sessions.begin() as db:
        db.execute(
            text("TRUNCATE documents, ingestion_jobs, outbox, job_events, stored_files, "
                 "upload_requests")
        )
    settings = Settings(
        "g", "https://q.example.test", "q", "t",
        guardrails_enabled=False, local_asset_dir=str(tmp_path), max_file_size_mb=1,
        enable_image_embeddings=False,
    )
    server = ServerSettings(
        "db", REDIS, "https://project.supabase.co", "sb_publishable_test", metrics_token="m" * 20
    )
    qdrant, embeddings = QdrantClient(":memory:"), FakeEmbeddings()
    monkeypatch.setattr(providers, "get_redis", lambda: client)
    monkeypatch.setattr(vector_store, "_settings", lambda: settings)
    monkeypatch.setattr(vector_store, "_get_client", lambda: qdrant)
    monkeypatch.setattr(vector_store, "_get_embeddings", lambda: embeddings)
    monkeypatch.setattr(multimodal_store, "QdrantClient", lambda **_kw: qdrant)
    monkeypatch.setattr(
        multimodal_store, "embed_texts", lambda texts: [[0.1] * 384 for _ in texts]
    )
    made = System(sessions, settings, server, qdrant, embeddings)
    monkeypatch.setattr(worker, "get_store", lambda: made.store)
    monkeypatch.setattr(worker, "load_settings", lambda: made.settings)
    monkeypatch.setattr(worker, "_server", server)
    worker._stopping.clear()
    yield made
    worker._stopping.clear()
    client.flushdb()
    client.close()


@pytest.fixture
def limits(system):
    """Change server limits for one test."""

    def change(**values):
        system.server = replace(system.server, **values)
        system.store = JobStore(system.sessions, system.server)
        system.dispatcher._store = system.store
        worker._server = system.server

    return change


@pytest.fixture
def user():
    return uuid.uuid4()


@pytest.fixture
def crash(monkeypatch):
    """Kill the "worker" at a chosen call: nothing after it runs, not even
    error handling, as when the process is killed."""

    class Killed(BaseException):
        pass

    def at(owner, name, after=False, times=1):
        original, left = getattr(owner, name), [times]

        def wrapped(*args, **kwargs):
            if left[0] <= 0:
                return original(*args, **kwargs)
            left[0] -= 1
            if after:
                original(*args, **kwargs)
            raise Killed

        monkeypatch.setattr(owner, name, wrapped)

    at.Killed = Killed
    at.pipeline = pipeline
    return at
