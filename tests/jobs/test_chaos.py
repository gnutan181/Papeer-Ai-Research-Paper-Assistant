"""Real processes and real outages: kills workers and restarts Redis and
PostgreSQL while documents are being processed.

    uv run pytest -m chaos

Needs Docker. Starts its own throwaway containers on free ports; nothing from
compose.yaml is touched. Takes several minutes, so it is not part of `pytest`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from qdrant_client import QdrantClient
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from backend import providers
from backend.config import load_server_settings, normalize_database_url
from backend.db import SourceType, Status, make_engine
from backend.ingestion.asset_store import LocalAssetStore
from backend.jobs.store import JobStore, NewSource

pytestmark = [pytest.mark.chaos, pytest.mark.integration]
ROOT = Path(__file__).resolve().parents[2]
TEXT = "\n\n".join(f"Paragraph {i}. " + "words " * 150 for i in range(40))


def _docker(*arguments: str) -> str:
    return subprocess.run(
        ["docker", *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _until(check, seconds: float, what: str):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if result := check():
                return result
        except Exception:  # noqa: BLE001, S110 - the service may be restarting
            pass
        time.sleep(0.3)
    raise AssertionError(f"timed out waiting for {what}")


class World:
    def __init__(self, folder: Path, containers: dict[str, str], env: dict[str, str]) -> None:
        self.folder, self.containers, self.env = folder, containers, env
        self.processes: list[subprocess.Popen] = []
        self.sessions = sessionmaker(make_engine(env["DATABASE_URL"]), expire_on_commit=False)
        self.store = JobStore(self.sessions, load_server_settings())
        self.files = LocalAssetStore(env["LOCAL_ASSET_DIR"])
        self.qdrant = QdrantClient(url=env["QDRANT_URL"], check_compatibility=False)

    def start(self, kind: str, **env: str) -> subprocess.Popen:
        log = (self.folder / f"{kind}-{len(self.processes)}.log").open("w")
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "tests/jobs/chaos_process.py"), kind],
            cwd=ROOT, env={**os.environ, **self.env, **env}, stdout=log, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        self.processes.append(process)
        return process

    def submit(self, body: str = "") -> object:
        data, user = (TEXT + body + uuid.uuid4().hex).encode(), uuid.uuid4()
        key = f"uploads/{user}/{uuid.uuid4()}.txt"
        self.store.record_file(key, user)
        self.files.put(data, key)
        source = NewSource(
            SourceType.UPLOAD, "paper.txt", hashlib.sha256(data).hexdigest(), "paper", key
        )
        job = self.store.submit(user, source, "chaos")[0].job
        providers.wake_dispatcher()  # as the API does
        return job

    def completed(self, job, seconds: float = 120):
        def check():
            found = self.store.get_job(None, job.id)
            assert found.status not in (Status.FAILED, Status.DEAD_LETTERED), found.error_code
            return found if found.status == Status.COMPLETED else None

        done = _until(check, seconds, f"job {job.id}")
        version = f"{job.document_id}:{job.document_version}"
        points = self.qdrant.scroll("papeer_chunks_v2", limit=10_000)[0]
        indexes = [
            p.payload["chunk_index"] for p in points if p.payload["document_id"] == version
        ]
        assert sorted(indexes) == list(range(done.chunk_count))  # none missing, none twice
        return done

    def embedding_started(self):
        marker = self.folder / "embedding"
        _until(marker.exists, 90, "the worker to start embedding")
        marker.unlink()

    def parses(self) -> int:
        path = self.folder / "parses"
        return len(path.read_text()) if path.exists() else 0

    def expire_leases(self):
        """Do not wait two real minutes for the lease of a dead worker."""
        with self.sessions.begin() as db:
            db.execute(text("UPDATE ingestion_jobs SET lease_expires_at = now() "
                            "WHERE status = 'PROCESSING'"))


@contextmanager
def _container(image: str, inner_port: int, *options: str):
    port = _free_port()
    name = _docker("run", "-d", "-p", f"127.0.0.1:{port}:{inner_port}", *options, image)
    try:
        yield name, port
    finally:
        _docker("rm", "-f", "-v", name)


@pytest.fixture(scope="module")
def services():
    if not shutil.which("docker"):
        pytest.skip("Docker is required")
    password = ("-e", "POSTGRES_PASSWORD=test")
    with (
        _container("postgres:17-alpine", 5432, *password) as postgres,
        _container("redis:8-alpine", 6379) as queue,
        _container("qdrant/qdrant:v1.16.3", 6333) as qdrant,
    ):
        yield {"postgres": postgres, "redis": queue, "qdrant": qdrant}


@pytest.fixture
def world(services, tmp_path, monkeypatch):
    address = {name: f"127.0.0.1:{port}" for name, (_, port) in services.items()}
    server = normalize_database_url(f"postgresql://postgres:test@{address['postgres']}/")
    admin = make_engine(server + "postgres").execution_options(isolation_level="AUTOCOMMIT")
    name = f"chaos_{uuid.uuid4().hex[:8]}"

    def create():
        with admin.connect() as connection:
            connection.execute(text(f"CREATE DATABASE {name}"))
        return True

    _until(create, 60, "PostgreSQL")
    env = {
        "DATABASE_URL": server + name,
        "REDIS_URL": f"redis://{address['redis']}/0",
        "QDRANT_URL": f"http://{address['qdrant']}",
        "LOCAL_ASSET_DIR": str(tmp_path / "files"),
        "CHAOS_DIR": str(tmp_path),
        "GUARDRAILS_ENABLED": "false",
        "ENABLE_IMAGE_EMBEDDINGS": "false",
        "PORTKEY_API_KEY": "",
        "QDRANT_COLLECTION": "papeer_chunks_v2",
        **{key: "test" for key in ("GROQ_API_KEY", "TAVILY_API_KEY", "QDRANT_API_KEY")},
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    _docker("exec", services["redis"][0], "redis-cli", "FLUSHALL")
    providers.get_redis.cache_clear()
    made = World(tmp_path, {name: c for name, (c, _) in services.items()}, env)
    yield made
    for process in made.processes:
        process.kill()
        process.wait()
    made.sessions.kw["bind"].dispose()
    providers.get_redis.cache_clear()
    for log in sorted(tmp_path.glob("*.log")):
        print(f"── {log.name}\n{log.read_text(errors='replace')[-3000:]}")


def test_documents_are_processed_by_real_processes(world):
    world.start("dispatcher")
    world.start("worker")
    for job in [world.submit() for _ in range(5)]:
        assert world.completed(job).attempt_count == 1


def test_a_killed_worker_is_replaced_without_parsing_again(world):
    world.start("dispatcher")
    worker = world.start("worker", CHAOS_EMBED_SECONDS="60")
    job = world.submit()
    world.embedding_started()
    worker.kill()
    worker.wait()
    world.expire_leases()
    world.start("worker")
    assert world.completed(job).attempt_count == 2
    assert world.parses() == 1


def test_a_killed_dispatcher_loses_nothing(world):
    dispatcher = world.start("dispatcher")
    world.start("worker")
    jobs = []
    for index in range(6):
        jobs.append(world.submit())
        if index == 2:
            dispatcher.kill()
            dispatcher.wait()
    world.start("dispatcher")
    for job in jobs:
        world.completed(job)


def test_a_redis_restart_that_loses_every_message(world):
    world.start("dispatcher")
    world.start("worker", CHAOS_EMBED_SECONDS="3")
    jobs = [world.submit() for _ in range(3)]
    world.embedding_started()
    _docker("exec", world.containers["redis"], "redis-cli", "FLUSHALL")
    _docker("restart", world.containers["redis"])
    # Messages lost in Redis are sent again after ten minutes; pretend they passed.
    with world.sessions.begin() as db:
        db.execute(text("UPDATE ingestion_jobs SET queued_at = now() - interval '11 minutes'"))
    for job in jobs:
        world.completed(job)


def test_a_postgres_restart_in_the_middle_of_a_job(world):
    world.start("dispatcher")
    world.start("worker", CHAOS_EMBED_SECONDS="4")
    jobs = [world.submit() for _ in range(3)]
    world.embedding_started()
    _docker("restart", "-t", "1", world.containers["postgres"])
    _until(lambda: world.store.ping() or True, 60, "PostgreSQL")
    world.expire_leases()
    for job in jobs:
        world.completed(job)


def test_a_qdrant_outage(world):
    world.start("dispatcher")
    world.start("worker")
    world.completed(world.submit())
    _docker("stop", "-t", "1", world.containers["qdrant"])
    job = world.submit()
    _until(
        lambda: world.store.get_job(None, job.id).status == Status.RETRYING, 120, "a retry"
    )
    _docker("start", world.containers["qdrant"])
    assert world.completed(job, 240).error_code is None


@pytest.mark.skipif(os.name == "nt", reason="Windows has no SIGTERM to handle")
def test_sigterm_hands_the_job_over(world):
    world.start("dispatcher")
    worker = world.start("worker", CHAOS_EMBED_SECONDS="3")
    job = world.submit()
    world.embedding_started()
    worker.send_signal(signal.SIGTERM)
    assert worker.wait(timeout=60) == 0
    world.start("worker")
    assert world.completed(job).attempt_count == 1
