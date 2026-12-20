"""The worker against real SQS, PostgreSQL, S3 and Qdrant containers."""

from __future__ import annotations

import hashlib
import threading
import time
import uuid

import pytest
from qdrant_client import QdrantClient

from backend import vector_store
from backend.cloud import processor as processor_module
from backend.cloud.errors import LeaseLostError, PermanentIngestionError
from backend.cloud.models import SourceType, Status
from backend.cloud.processor import IngestionProcessor, Processed
from backend.cloud.queue import IngestionQueue
from backend.cloud.repository import NewSource
from backend.cloud.storage import DocumentStorage
from backend.cloud.worker import Worker, retry_delay
from backend.config import Settings
from backend.guardrails import GuardrailError, UploadBlockedError
from backend.retrieval import multimodal_store
from tests.cloud.conftest import make_settings

pytestmark = pytest.mark.integration


class FakeProcessor:
    def __init__(self, action=lambda _ingestion, _ensure_held: Processed(1)):
        self.action, self.calls, self.erased = action, 0, []

    def process(self, ingestion, _source_type, ensure_held):
        self.calls += 1
        return self.action(ingestion, ensure_held)

    def erase(self, ingestion):
        self.erased.append(ingestion.id)


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "papeer-local")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "papeer-local-secret")


@pytest.fixture
def settings(database, queues, bucket):
    return make_settings(
        database,
        sqs_queue_url=queues[1],
        s3_bucket=bucket,
        sqs_max_receive_count=3,
        lease_seconds=3,
        heartbeat_seconds=0.5,
        retry_base_seconds=0,
        shutdown_grace_seconds=0.3,
    )


@pytest.fixture
def queue(settings):
    return IngestionQueue(settings)


@pytest.fixture
def make_worker(settings, repository, queue):
    def make(action=None, **changes):
        processor = FakeProcessor(action) if action else FakeProcessor()
        exits = []
        worker = Worker(
            settings.model_copy(update=changes), repository, queue, processor, exits.append
        )
        worker.exits, worker.fake = exits, processor
        return worker

    return make


def submit(repository, queue, user, reference="https://example.org/a"):
    fingerprint = hashlib.sha256(reference.encode()).hexdigest()
    source = NewSource(SourceType.URL, fingerprint, reference, reference)
    view, _ = repository.create_document(user, source, 50, 10)
    queue.publish(view.ingestion)
    repository.mark_published(view.ingestion.id)
    return view


def state(repository, user, view):
    return repository.get_document(user, view.document.id).ingestion


def depth(queues, url_index):
    names = ["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"]
    found = queues[0].get_queue_attributes(QueueUrl=queues[url_index], AttributeNames=names)
    return sum(int(found["Attributes"][name]) for name in names)


def drain(worker, limit=20):
    """Run until the queue stays empty."""
    for _ in range(limit):
        if not worker.run_once(wait_seconds=1):
            return


# ── Success and duplicates ────────────────────────────────────────────────────


def test_success_marks_ready_and_then_deletes_the_message(
    make_worker, repository, queue, queues, user
):
    view = submit(repository, queue, user)

    def action(_ingestion, _ensure_held):
        assert depth(queues, 1) == 1  # still in the queue while processing
        return Processed(7, ["note"], "A title")

    assert make_worker(action).run_once(1)
    result = state(repository, user, view)
    assert (result.status, result.chunk_count, result.warnings) == (Status.READY, 7, ["note"])
    assert repository.searchable_documents(user) == {view.ingestion.index_id: "A title"}
    assert depth(queues, 1) == 0


def test_duplicate_messages_are_processed_once(make_worker, repository, queue, queues, user):
    view = submit(repository, queue, user)
    for _ in range(3):
        queue.publish(view.ingestion)
    worker = make_worker()
    drain(worker)
    assert worker.fake.calls == 1
    assert (depth(queues, 1), depth(queues, 2)) == (0, 0)


def test_two_workers_with_duplicate_messages_do_not_overlap(
    make_worker, repository, queue, queues, user
):
    view = submit(repository, queue, user)
    queue.publish(view.ingestion)
    running, most = [], []

    def slow(_ingestion, _ensure_held):
        running.append(1)
        most.append(len(running))
        time.sleep(1.5)
        running.pop()
        return Processed(1)

    workers = [make_worker(slow), make_worker(slow)]
    threads = [threading.Thread(target=drain, args=(worker,)) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == [1]
    assert state(repository, user, view).status == Status.READY


def test_heartbeat_keeps_a_job_longer_than_its_lease(
    make_worker, repository, queue, queues, user
):
    view = submit(repository, queue, user)

    def longer_than_lease(_ingestion, ensure_held):
        time.sleep(5)
        ensure_held()
        return Processed(1)

    first, second = make_worker(longer_than_lease), make_worker()
    thread = threading.Thread(target=first.run_once, args=(1,))
    thread.start()
    time.sleep(3.8)  # past the original 3-second lease and visibility timeout
    assert not second.run_once(0)
    thread.join()
    assert second.fake.calls == 0
    assert state(repository, user, view).status == Status.READY


# ── Failures ──────────────────────────────────────────────────────────────────


def test_transient_failures_are_retried(make_worker, repository, queue, queues, user):
    view = submit(repository, queue, user)
    attempts = []

    def flaky(_ingestion, _ensure_held):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("Qdrant is busy")
        return Processed(1)

    drain(make_worker(flaky))
    result = state(repository, user, view)
    assert (result.status, result.attempts) == (Status.READY, 3)
    assert (depth(queues, 1), depth(queues, 2)) == (0, 0)


def test_exhausted_jobs_fail_and_reach_the_dead_letter_queue(
    make_worker, repository, queue, queues, user
):
    view = submit(repository, queue, user)

    def broken(_ingestion, _ensure_held):
        raise ConnectionError("secret-host.internal refused")

    worker = make_worker(broken)
    drain(worker)
    result = state(repository, user, view)
    assert worker.fake.calls == 3
    assert (result.status, result.error_code) == (Status.FAILED, "attempts_exhausted")
    assert "secret-host" not in result.error_message
    assert (depth(queues, 1), depth(queues, 2)) == (0, 1)


def test_permanent_failures_are_not_retried(make_worker, repository, queue, queues, user):
    view = submit(repository, queue, user)

    def reject(_ingestion, _ensure_held):
        raise PermanentIngestionError("invalid_file", "This PDF is damaged.")

    worker = make_worker(reject)
    drain(worker)
    result = state(repository, user, view)
    assert worker.fake.calls == 1
    assert (result.status, result.error_message) == (Status.FAILED, "This PDF is damaged.")
    assert (depth(queues, 1), depth(queues, 2)) == (0, 1)


def test_unreadable_messages_reach_the_dead_letter_queue(make_worker, queue, queues):
    queues[0].send_message(QueueUrl=queues[1], MessageBody="{not json")
    worker = make_worker()
    drain(worker)
    assert worker.fake.calls == 0
    assert (depth(queues, 1), depth(queues, 2)) == (0, 1)


def test_backoff_grows_with_jitter_and_is_capped():
    for attempt, ceiling in ((1, 30), (2, 60), (3, 120), (9, 900)):
        delays = {retry_delay(attempt, 30, 900) for _ in range(200)}
        assert ceiling / 2 <= min(delays) <= max(delays) <= ceiling
        assert len(delays) > 5


# ── Interruption ──────────────────────────────────────────────────────────────


def test_a_crashed_worker_is_replaced(make_worker, repository, queue, queues, user):
    view = submit(repository, queue, user)

    class Killed(BaseException):
        """Like SIGKILL: no handler of the worker runs."""

    def die(_ingestion, _ensure_held):
        raise Killed

    with pytest.raises(Killed):
        make_worker(die).run_once(1)
    assert state(repository, user, view).status == Status.PROCESSING
    second = make_worker()
    deadline = time.monotonic() + 15
    while state(repository, user, view).status != Status.READY and time.monotonic() < deadline:
        second.run_once(1)
    result = state(repository, user, view)
    assert (result.status, result.attempts) == (Status.READY, 2)


def test_deleting_a_document_stops_its_job(make_worker, repository, queue, queues, user):
    view = submit(repository, queue, user)
    reached = []

    def deleted_meanwhile(_ingestion, ensure_held):
        repository.delete_documents(user, view.document.id)
        with pytest.raises(LeaseLostError):
            ensure_held()
        reached.append(1)
        raise LeaseLostError

    worker = make_worker(deleted_meanwhile)
    worker.run_once(1)
    assert reached
    assert repository.searchable_documents(user) == {}
    time.sleep(3.2)
    drain(worker)
    assert worker.fake.calls == 1
    assert (depth(queues, 1), depth(queues, 2)) == (0, 0)


def test_shutdown_hands_an_unfinished_job_back(make_worker, repository, queue, queues, user):
    view = submit(repository, queue, user)
    started, finish = threading.Event(), threading.Event()

    def slow(_ingestion, ensure_held):
        started.set()
        finish.wait(10)
        ensure_held()
        return Processed(1)

    worker = make_worker(slow)
    thread = threading.Thread(target=worker.run)
    thread.start()
    assert started.wait(10)
    worker.request_stop()
    deadline = time.monotonic() + 5
    while not worker.exits and time.monotonic() < deadline:
        time.sleep(0.05)
    assert worker.exits == [0]  # the process would end here
    result = state(repository, user, view)
    assert (result.status, result.attempts) == (Status.QUEUED, 0)
    other = make_worker()
    assert other.run_once(2)  # available at once, without waiting for a timeout
    finish.set()
    thread.join(30)
    assert state(repository, user, view).status == Status.READY


def test_a_hung_job_restarts_the_worker(make_worker, repository, queue, user):
    view = submit(repository, queue, user)
    worker = make_worker(None, job_timeout_seconds=1)

    def hang(_ingestion, ensure_held):
        while not worker.exits:
            time.sleep(0.05)
        ensure_held()

    worker.fake.action = hang
    worker.run_once(1)
    assert worker.exits == [1]
    result = state(repository, user, view)
    assert (result.status, result.attempts, result.error_code) == (Status.QUEUED, 1, "timeout")


def test_maintenance_publishes_owed_messages(make_worker, repository, sessions, queues, user):
    from sqlalchemy import text

    source = NewSource(SourceType.ARXIV, uuid.uuid4().hex * 2, "x", "x")
    view, _ = repository.create_document(user, source, 50, 10)  # the API died before publishing
    with sessions.begin() as session:
        session.execute(
            text("UPDATE ingestions SET updated_at = now() - interval '5 minutes' WHERE id = :id"),
            {"id": view.ingestion.id},
        )
    worker = make_worker()
    worker.maintain_once()
    drain(worker)
    assert state(repository, user, view).status == Status.READY


# ── The real pipeline, with fake embedding models ─────────────────────────────


class FakeEmbeddings:
    def embed_documents(self, documents):
        return [[0.1] * vector_store.EMBEDDING_DIM for _ in documents]


@pytest.fixture
def pipeline(settings, monkeypatch):
    suffix = uuid.uuid4().hex[:8]
    rag = Settings(
        "g",
        "http://127.0.0.1:6333",
        "papeer-local",
        "t",
        qdrant_collection=f"test_text_{suffix}",
        multimodal_collection=f"test_mm_{suffix}",
        enable_image_embeddings=False,
        guardrails_enabled=False,
    )
    client = QdrantClient(url=rag.qdrant_url, api_key=rag.qdrant_api_key)
    monkeypatch.setattr(vector_store, "_settings", lambda: rag)
    monkeypatch.setattr(vector_store, "_client", client)
    monkeypatch.setattr(vector_store, "_get_embeddings", FakeEmbeddings)
    monkeypatch.setattr(
        multimodal_store, "embed_texts", lambda values: [[0.1] * 384 for _ in values]
    )
    storage = DocumentStorage(settings)
    yield IngestionProcessor(rag, storage), storage, client, rag
    for name in (rag.qdrant_collection, rag.multimodal_collection):
        client.delete_collection(name)


def put_upload(repository, storage, settings, user, name, data, document_id=None):
    digest = hashlib.sha256(data).hexdigest()
    source = NewSource(SourceType.UPLOAD, digest, name, name, len(data))
    if document_id:
        view, _ = repository.create_version(user, document_id, source, 10)
    else:
        view, _ = repository.create_document(user, source, 50, 10)
    storage._client.put_object(Bucket=settings.s3_bucket, Key=view.ingestion.s3_key, Body=data)
    return repository.mark_uploaded(user, view.document.id, view.ingestion.version)


def test_upload_is_indexed_replaced_and_erased(
    pipeline, settings, repository, queue, sessions, user
):
    from sqlalchemy import text

    processor, storage, client, rag = pipeline
    worker = Worker(settings, repository, queue, processor, lambda _code: None)

    def points(index_id):
        condition = vector_store._document_filter(user, index_id)
        return [
            client.count(name, count_filter=condition).count
            for name in (rag.qdrant_collection, rag.multimodal_collection)
        ]

    first = put_upload(repository, storage, settings, user, "a.md", b"# One\n\nalpha")
    queue.publish(first.ingestion)
    assert worker.run_once(1)
    assert state(repository, user, first).status == Status.READY
    assert points(first.ingestion.index_id) == [1, 1]

    second = put_upload(
        repository, storage, settings, user, "a.md", b"# Two\n\nbeta", first.document.id
    )
    queue.publish(second.ingestion)
    assert worker.run_once(1)
    assert list(repository.searchable_documents(user)) == [second.ingestion.index_id]

    def age():
        with sessions.begin() as session:
            session.execute(
                text(
                    "UPDATE ingestions SET updated_at = now() - interval '1 day', "
                    "created_at = now() - interval '1 day' WHERE user_id = :u"
                ),
                {"u": user},
            )
            session.execute(
                text(
                    "UPDATE documents SET deleted_at = now() - interval '1 day' "
                    "WHERE user_id = :u AND deleted_at IS NOT NULL"
                ),
                {"u": user},
            )

    age()
    worker.maintain_once()
    assert points(first.ingestion.index_id) == [0, 0]
    assert storage.size(first.ingestion.s3_key) is None
    assert points(second.ingestion.index_id) == [1, 1]

    repository.delete_documents(user)
    age()
    worker.maintain_once()
    assert points(second.ingestion.index_id) == [0, 0]
    assert storage.size(second.ingestion.s3_key) is None


def _process(pipeline, repository, settings, user, name, data):
    processor, storage, *_ = pipeline
    view = put_upload(repository, storage, settings, user, name, data)
    return processor.process(view.ingestion, SourceType.UPLOAD, lambda: None)


@pytest.mark.parametrize(
    ("name", "data", "code"),
    [
        ("a.pdf", b"%PDF-1.7 broken", "invalid_file"),
        ("a.txt", b"\xff\xfe\xfa", "invalid_file"),
        ("a.txt", b"   ", "no_text"),
        ("a.pdf", b"not a pdf", "invalid_source"),
    ],
)
def test_hopeless_files_are_rejected(pipeline, repository, settings, user, name, data, code):
    with pytest.raises(PermanentIngestionError) as error:
        _process(pipeline, repository, settings, user, name, data)
    assert error.value.code == code


def test_content_changed_in_storage_is_rejected(pipeline, repository, settings, user):
    processor, storage, *_ = pipeline
    view = put_upload(repository, storage, settings, user, "a.txt", b"good")
    storage._client.put_object(Bucket=settings.s3_bucket, Key=view.ingestion.s3_key, Body=b"evil")
    with pytest.raises(PermanentIngestionError) as error:
        processor.process(view.ingestion, SourceType.UPLOAD, lambda: None)
    assert error.value.code == "checksum_mismatch"


def test_safety_scan_outcomes(pipeline, repository, settings, user, monkeypatch):
    def outcome(error):
        def replace(*_args):
            raise error

        monkeypatch.setattr(processor_module, "replace_paper", replace)

    outcome(UploadBlockedError("Looks like an injection."))
    with pytest.raises(PermanentIngestionError, match="injection"):
        _process(pipeline, repository, settings, user, "a.txt", b"one")
    outcome(GuardrailError("busy"))  # not permanent, so the worker retries it
    with pytest.raises(GuardrailError):
        _process(pipeline, repository, settings, user, "b.txt", b"two")
