"""Whole ingestions: success, crashes at every point, retries and cleanup."""

import threading
import time
import uuid

import groq
import httpx
import pytest
import redis
from langchain_core.documents import Document as Chunk
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from backend import guardrails, providers, vector_store, worker
from backend.db import Phase, Stage, Status
from backend.ingestion.asset_store import LocalAssetStore
from backend.ingestion.docling_parser import DoclingPages
from backend.ingestion.validators import ValidationError
from backend.jobs import pipeline
from backend.jobs.artifacts import Artifacts
from backend.jobs.errors import JobError
from backend.jobs.runner import JobRun
from backend.jobs.store import ORPHAN_FILE_SECONDS, SETTLE_SECONDS, JobStore
from backend.vision.schemas import FigureAnalysis

pytestmark = pytest.mark.integration
LONG = b"\n\n".join(f"Paragraph {i}. ".encode() + b"words " * 150 for i in range(30))


def _fails(monkeypatch, owner, name, error, times=1):
    """Make a call raise ``error`` the first ``times`` times; returns a counter."""
    original, calls = getattr(owner, name), []

    def wrapped(*args, **kwargs):
        calls.append(1)
        if len(calls) <= times:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapped)
    return calls


def _http_error(status, headers=None):
    return UnexpectedResponse(status, "reason", b"", httpx.Headers(headers or {}))


def _completed(system, job, chunks=None):
    done = system.job(job)
    assert done.status == Status.COMPLETED, (done.error_code, done.error_message)
    assert system.document(job).active_version == job.document_version
    ids = [p.id for p in system.all_points()]
    assert len(ids) == len(set(ids))
    text_points = vector_store.count_chunks(
        str(job.user_id), f"{job.document_id}:{job.document_version}"
    )
    assert text_points == done.chunk_count
    if chunks:
        assert done.chunk_count == chunks
    return done


# ── Success ───────────────────────────────────────────────────────────────────


def test_the_second_phase_starts_without_waiting_for_the_dispatchers_next_look(
    system, user, monkeypatch
):
    due = []
    monkeypatch.setattr(
        providers, "wake_dispatcher", lambda: due.append(system.store.seconds_until_work())
    )
    _in_two_phases(system, user, monkeypatch)
    system.step()
    # Called once, after the vision message was committed, so it is found.
    assert len(due) == 1 and due[0] <= 0


def test_a_document_goes_through_every_stage(system, user):
    job = system.submit(user, LONG)
    assert system.store.searchable(user) == {}
    system.step()  # one message: nothing waits for another queue
    done = _completed(system, job)
    system.settle()
    assert done.chunk_count > 10 and done.attempt_count == 1
    assert list(system.store.searchable(user).values()) == ["paper"]
    stages = [e.stage for e in system.store.events(job.id) if e.action == "stage"]
    batch = [Stage.EMBEDDING, Stage.INDEXING]
    reading = [Stage.DOWNLOADING, Stage.PARSING, Stage.CHUNKING]
    assert stages == [*reading, *batch, *batch, Stage.FINALIZING]  # two page batches
    assert system.actions(job).count("opened") == 1
    assert system.stored("artifacts") == []  # checkpoints are gone
    assert len(system.stored("uploads")) == 1


def test_a_new_document_is_searchable_from_its_first_page_batch(system, user, monkeypatch):
    job = system.submit(user, LONG)
    seen = []
    original = vector_store.index_version

    def index(docs, *args, **kwargs):
        seen.append((len(docs), [*system.store.searchable(user)]))
        return original(docs, *args, **kwargs)

    monkeypatch.setattr(vector_store, "index_version", index)
    system.settle()
    version = f"{job.document_id}:1"
    assert seen[0][1] == [] and seen[1][1] == [version]  # open while batch two is stored
    assert seen[0][0] == pipeline.PAGE_BATCH * pipeline.UNPAGED_CHUNKS
    _completed(system, job)


def test_a_failed_job_is_no_longer_searchable(system, user, monkeypatch):
    original = vector_store.index_version
    calls = []

    def fail_later(docs, *args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("the second batch fails")
        return original(docs, *args, **kwargs)

    monkeypatch.setattr(vector_store, "index_version", fail_later)
    job = system.submit(user, LONG)
    system.settle(skipping=200)
    assert system.job(job).status == Status.DEAD_LETTERED
    assert system.store.searchable(user) == {}
    assert system.document(job).active_version is None


def test_image_pages_are_read_on_the_ocr_queue(system, user, monkeypatch):
    import fitz

    pdf = fitz.open()
    for number in range(1, 13):
        page = pdf.new_page()
        if number not in (3, 10):  # pages 3 and 10 are "scans": no text layer
            page.insert_text((72, 72), f"Text page {number}. " + "words " * 40)
    read = []

    def ocr(_path, pages, _directory):
        read.append(pages)
        return DoclingPages({page: f"Scanned page {page} " + "ink " * 30 for page in pages})

    monkeypatch.setattr(pipeline, "ocr_pages", ocr)
    job = system.submit(user, pdf.tobytes(), "mixed.pdf")
    system.step()  # prepare: the ten text pages, searchable already
    assert system.job(job).phase == Phase.OCR
    assert [*system.store.searchable(user)] == [f"{job.document_id}:1"]
    system.dispatch()
    assert system.redis[0].phase == Phase.OCR  # sent to the ocr queue
    system.settle()
    done = _completed(system, job)
    assert read == [[3, 10]]
    chunks = vector_store.list_chunks(str(user), f"{job.document_id}:1")
    assert [chunk["page"] for chunk in chunks] == sorted(chunk["page"] for chunk in chunks)
    assert {3, 10} <= {chunk["page"] for chunk in chunks}
    assert done.warnings == []


def test_a_failed_ocr_keeps_the_text_pages(system, user, monkeypatch):
    import fitz

    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "A page with text. " + "words " * 40)
    pdf.new_page()  # a scan

    def broken(*_args):
        raise RuntimeError("Docling crashed")

    monkeypatch.setattr(pipeline, "ocr_pages", broken)
    job = system.submit(user, pdf.tobytes(), "half.pdf")
    system.settle()
    done = _completed(system, job)
    assert done.warnings == ["Scanned pages 2 could not be read."]


def test_a_fully_scanned_pdf_without_readable_text_fails(system, user, monkeypatch):
    import fitz

    pdf = fitz.open()
    pdf.new_page()
    monkeypatch.setattr(
        pipeline, "ocr_pages", lambda _p, pages, _d: DoclingPages(dict.fromkeys(pages, ""))
    )
    job = system.submit(user, pdf.tobytes(), "blank.pdf")
    system.settle()
    assert system.job(job).error_code == "no_text"


def test_repeated_messages_change_nothing(system, user):
    job = system.submit(user, LONG)
    seen = []
    while system.dispatch():
        seen.append(system.redis.pop(0))
        system.deliver(seen[-1])
    before = {point.id for point in system.all_points()}
    for message in seen * 2:
        system.deliver(message)
    assert {point.id for point in system.all_points()} == before
    _completed(system, job)


# ── Crashes ───────────────────────────────────────────────────────────────────


def _in_two_phases(system, user, monkeypatch, **options):
    """A PDF whose chart is left for the vision queue."""
    monkeypatch.setattr(pipeline, "FIGURES_AHEAD", 0)
    monkeypatch.setattr(pipeline, "analyze_figure", _chart)
    data = _mixed_pdf() + b"%" + uuid.uuid4().hex.encode()
    return system.submit(user, data, "mixed.pdf", **options)


CRASHES = {
    "while downloading": (LocalAssetStore, "download", False),
    "while parsing": (pipeline, "ingest_upload", False),
    "after the parse checkpoint": (Artifacts, "save_content", True),
    "while embedding": (vector_store, "embed_chunks", False),
    "before the next phase": (JobStore, "next_phase", False),
    "after the next phase is committed": (JobStore, "next_phase", True),
    "between vector batches": (vector_store, "_upsert_batch_with_retry", True),
    "after vectors, before the commit": (JobStore, "complete", False),
    "after the commit, before the acknowledgement": (JobStore, "complete", True),
}


@pytest.mark.parametrize("point", CRASHES)
def test_a_killed_worker_is_recovered(system, user, crash, point, monkeypatch):
    owner, name, after = CRASHES[point]
    if name == "next_phase":  # text alone needs only one
        job = _in_two_phases(system, user, monkeypatch)
    else:
        job = system.submit(user, LONG)
    crash(owner, name, after)
    killed = None
    for _ in range(2):
        system.dispatch()
        killed = system.redis.pop(0)
        try:
            system.deliver(killed)
        except crash.Killed:
            break
    else:
        raise AssertionError("the crash point was not reached")
    system.deliver(killed)  # Redis delivers the unacknowledged message again
    system.settle(skipping=130)
    _completed(system, job)


def test_the_dispatcher_takes_over_after_a_crash_without_redis_help(system, user, crash):
    job = system.submit(user)
    crash(pipeline, "ingest_upload")
    with pytest.raises(crash.Killed):
        system.step()
    system.redis.clear()
    assert system.store.recover().crashed == 0  # the lease still runs
    system.settle(skipping=130)
    assert _completed(system, job).attempt_count == 2


# ── Checkpoints ───────────────────────────────────────────────────────────────


def test_a_failed_embedding_does_not_parse_again(system, user, monkeypatch):
    parses = _fails(monkeypatch, pipeline, "ingest_upload", None, times=0)
    _fails(monkeypatch, vector_store, "embed_chunks", TimeoutError(), times=2)
    job = system.submit(user, LONG)
    system.settle(skipping=200)
    assert _completed(system, job).attempt_count == 3
    assert len(parses) == 1


def test_a_failed_insert_does_not_embed_again(system, user, monkeypatch):
    job = system.submit(user, LONG)
    system.step()
    embedded = system.embeddings.embedded
    _fails(monkeypatch, vector_store, "index_version", _http_error(503), times=3)
    system.settle(skipping=1000)
    done = _completed(system, job)
    assert embedded == system.embeddings.embedded == done.chunk_count


def test_lost_or_damaged_checkpoints_are_made_again(system, user, monkeypatch):
    for damage in (lambda p: p.unlink(), lambda p: p.write_bytes(b"{broken")):
        job = _in_two_phases(system, user, monkeypatch)
        system.step()
        for path in system.files.root.glob("artifacts/**/*.*"):
            damage(path)
        system.settle(skipping=200)
        assert _completed(system, job).attempt_count == 2


# ── Retries ───────────────────────────────────────────────────────────────────


def test_retry_after_is_respected_and_shared(system, user, monkeypatch):
    _fails(monkeypatch, vector_store, "index_version", _http_error(429, {"retry-after": "400"}))
    first, second = system.submit(user, b"one"), system.submit(uuid.uuid4(), b"two")
    system.step()  # the first is told to wait while storing its pages
    waiting = system.job(first)
    assert (waiting.status, waiting.error_code) == (Status.RETRYING, "rate_limited")
    delay = (waiting.next_retry_at - waiting.heartbeat_at).total_seconds()
    assert 399 < delay < 410
    system.step()  # the other job finds the provider paused
    deferred = system.job(second)
    assert (deferred.status, deferred.error_code) == (Status.RETRYING, "provider_paused")
    assert deferred.attempt_count == 1  # waiting is not an attempt
    providers.get_redis().flushdb()  # the pause ends
    system.settle(skipping=450)
    _completed(system, first)
    _completed(system, second)


def test_endless_transient_errors_reach_the_dead_letter_list_and_can_be_replayed(
    system, user, monkeypatch
):
    with monkeypatch.context() as patch:
        _fails(patch, vector_store, "index_version", _http_error(500), times=999)
        job = system.submit(user, LONG)
        system.settle(skipping=1000)
    dead = system.job(job)
    assert dead.status == Status.DEAD_LETTERED
    assert (dead.error_code, dead.failed_stage) == ("provider_unavailable", Stage.INDEXING)
    assert dead.attempt_count == system.server.job_max_attempts
    last = system.store.events(job.id)[-1]
    assert last.detail == {"exception": "UnexpectedResponse", "provider": "qdrant"}
    assert system.store.searchable(user) == {}

    embedded = system.embeddings.embedded
    providers.get_redis().flushdb()
    system.store.retry(None, job.id, "admin:someone")
    system.settle(skipping=100)
    done = _completed(system, job)
    assert embedded < done.chunk_count  # batch two was never reached
    assert system.embeddings.embedded == done.chunk_count  # none embedded twice


def test_the_total_deadline_ends_a_job(system, user, monkeypatch, limits):
    limits(job_deadline_seconds=600)
    _fails(
        monkeypatch, vector_store, "index_version", _http_error(429, {"retry-after": "9000"}), 99
    )
    job = system.submit(user)
    system.settle()
    assert system.job(job).status == Status.DEAD_LETTERED  # no point in waiting
    second = system.submit(uuid.uuid4())
    system.step()
    system.skip(700)
    system.settle()
    assert system.job(second).error_code == "deadline_exceeded"


@pytest.mark.parametrize(
    ("data", "name", "code"),
    [
        (b"%PDF-1.7 not really", "a.pdf", "corrupted_pdf"),
        (b"\xff\xfe\xfa latin", "a.txt", "invalid_document"),
        (b"   \n ", "a.txt", "no_text"),
        (b"x" * (1024 * 1024 + 1), "a.txt", "file_too_large"),
    ],
    ids=["corrupted", "not-utf8", "empty", "too-large"],
)
def test_hopeless_files_fail_at_once(system, user, data, name, code):
    job = system.submit(user, data, name)
    system.settle()
    failed = system.job(job)
    assert (failed.status, failed.error_code) == (Status.FAILED, code)
    assert failed.attempt_count == 1 and failed.error_message


def test_long_and_locked_pdfs_are_refused(system, user):
    import fitz

    long, locked = fitz.open(), fitz.open()
    for _ in range(system.settings.max_pdf_pages + 1):
        long.new_page()
    locked.new_page()
    options = {"encryption": fitz.PDF_ENCRYPT_AES_256, "user_pw": "x", "owner_pw": "y"}
    jobs = {
        "too_many_pages": system.submit(user, long.tobytes(), "a.pdf"),
        "encrypted_pdf": system.submit(user, locked.tobytes(**options), "b.pdf"),
    }
    system.settle()
    for code, job in jobs.items():
        assert system.job(job).error_code == code


def test_a_missing_or_changed_file_is_not_retried(system, user):
    gone, changed = system.submit(user, b"one"), system.submit(user, b"two")
    system.files.delete(gone.file_key)
    system.files.put(b"something else", changed.file_key)
    system.settle()
    assert system.job(gone).error_code == "file_missing"
    assert system.job(changed).error_code == "file_damaged"


def test_a_storage_outage_is_retried(system, user, monkeypatch):
    _fails(monkeypatch, LocalAssetStore, "download", ConnectionError("secret"), times=2)
    job = system.submit(user)
    system.settle(skipping=100)
    assert _completed(system, job).attempt_count == 3


def test_a_partly_stored_document_is_noticed(system, user, monkeypatch):
    original = vector_store.index_version

    def loses_one(docs, vectors, *args):
        original(docs, vectors, *args)
        point = system.qdrant.scroll(system.settings.qdrant_collection, limit=1)[0][0]
        system.qdrant.delete(system.settings.qdrant_collection, [point.id])
        monkeypatch.setattr(vector_store, "index_version", original)

    monkeypatch.setattr(vector_store, "index_version", loses_one)
    job = system.submit(user, LONG)
    system.step()
    assert system.job(job).error_code == "index_incomplete"
    assert system.job(job).phase == Phase.PREPARE  # every page is stored again
    providers.get_redis().flushdb()
    system.settle(skipping=100)
    _completed(system, job)


def test_redis_being_down_does_not_fail_a_running_job(system, user, monkeypatch):
    def down():
        raise redis.ConnectionError

    job = system.submit(user)
    monkeypatch.setattr(providers, "get_redis", down)
    system.settle()
    _completed(system, job)


# ── Safety scan ───────────────────────────────────────────────────────────────


@pytest.fixture
def scanner(system, monkeypatch):
    """Guardrails on, with a fake classifier that flags the word EVIL."""
    from dataclasses import replace

    class Classifier:
        last_error = None
        scanned: list = []  # noqa: RUF012
        errors: list = []  # noqa: RUF012

    Classifier.scanned, Classifier.errors = [], []

    def scan(docs, _settings):
        if Classifier.errors:
            Classifier.last_error = Classifier.errors.pop(0)
            return guardrails.DocumentFilterResult([], [], error=True)
        Classifier.scanned += docs
        return guardrails.DocumentFilterResult([d for d in docs if "EVIL" not in d.page_content])

    system.settings = replace(system.settings, guardrails_enabled=True)
    monkeypatch.setattr(guardrails, "filter_untrusted_documents", scan)
    monkeypatch.setattr(
        guardrails, "get_guardrails", lambda _s: type("G", (), {"classifier": Classifier})
    )
    return Classifier


def _pages(system, user, monkeypatch, count=10, evil=()):
    texts = [f"page {i}" + (" EVIL" if i in evil else "") for i in range(count)]
    monkeypatch.setattr(
        pipeline, "load_document", lambda _p: [Chunk(page_content=t, metadata={}) for t in texts]
    )
    return system.submit(user)


def test_pages_are_scanned_once_even_when_the_scan_is_interrupted(
    system, user, scanner, monkeypatch
):
    job = _pages(system, user, monkeypatch)
    response = httpx.Response(
        429, headers={"retry-after": "77"}, request=httpx.Request("POST", "https://groq")
    )
    limited = groq.RateLimitError("text of the page", response=response, body=None)
    original = Artifacts.save_scan

    def then_fail(self, verdicts):
        original(self, verdicts)
        scanner.errors.append(limited)
        monkeypatch.setattr(Artifacts, "save_scan", original)

    monkeypatch.setattr(Artifacts, "save_scan", then_fail)
    system.step()
    waiting = system.job(job)
    assert (waiting.error_code, waiting.error_message) == (
        "rate_limited", "A service is busy. We will try again.",
    )
    assert providers.paused_for("groq") > 60
    providers.get_redis().flushdb()
    system.settle(skipping=100)
    _completed(system, job, chunks=10)
    pages = [doc for doc in scanner.scanned if doc.page_content.startswith("page")]
    assert len(pages) == 10


def test_flagged_pages_are_left_out(system, user, scanner, monkeypatch):
    job = _pages(system, user, monkeypatch, evil={2, 5})
    system.settle()
    done = _completed(system, job, chunks=8)
    assert "left out" in done.warnings[0]
    points = system.qdrant.scroll(system.settings.qdrant_collection, limit=100)[0]
    assert {p.payload["chunk_index"] for p in points} == set(range(10)) - {2, 5}
    assert all(p.payload[guardrails.SCANNED_AT_UPLOAD_KEY] for p in points)


def test_a_fully_flagged_document_is_refused(system, user, scanner, monkeypatch):
    job = _pages(system, user, monkeypatch, count=2, evil={0, 1})
    system.settle()
    assert system.job(job).error_code == "blocked_content"
    assert system.all_points() == []


# ── Web pages ─────────────────────────────────────────────────────────────────


def test_a_web_page_error_is_classified(system, user, monkeypatch):
    import requests

    from backend.db import SourceType
    from backend.jobs.store import NewSource

    def load(url):
        if "private" in url:
            raise ValidationError("This address is not public.")
        response = requests.Response()
        response.status_code = int(url.rsplit("/", 1)[1])
        raise requests.HTTPError("secret", response=response)

    monkeypatch.setattr(pipeline, "load_webpage", load)
    expected = {
        "private": (Status.FAILED, "invalid_document"),
        "404": (Status.FAILED, "source_not_found"),
        "403": (Status.FAILED, "permission_denied"),
        "503": (Status.RETRYING, "provider_unavailable"),
    }
    jobs = {
        name: system.store.submit(
            uuid.uuid4(),
            NewSource(SourceType.URL, f"https://example.org/{name}", name, name),
            "c",
        )[0].job
        for name in expected
    }
    system.settle()
    for name, (status, code) in expected.items():
        assert (system.job(jobs[name]).status, system.job(jobs[name]).error_code) == (status, code)


# ── Cancelling, deleting and replacing ────────────────────────────────────────


def _during(monkeypatch, owner, name, action):
    """Run ``action`` once, just before a pipeline call."""
    original, pending = getattr(owner, name), [action]

    def wrapped(*args, **kwargs):
        if pending:
            pending.pop()()
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapped)


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        (pipeline, "ingest_upload"),
        (vector_store, "embed_chunks"),
        (vector_store, "_upsert_batch_with_retry"),
    ],
)
def test_cancelling_while_running_leaves_nothing_behind(system, user, monkeypatch, owner, name):
    job = system.submit(user, LONG)
    _during(monkeypatch, owner, name, lambda: system.store.cancel(user, job.id))
    system.settle()
    assert system.job(job).status == Status.CANCELLED
    system.skip(SETTLE_SECONDS + 1)
    system.settle()
    assert system.all_points() == [] and system.stored("artifacts") == []
    assert system.store.searchable(user) == {}
    # The upload is kept, so the user can change their mind.
    system.store.retry(user, job.id, "user")
    system.settle()
    _completed(system, job)


@pytest.mark.parametrize(
    ("owner", "name"),
    [(pipeline, "ingest_upload"), (vector_store, "_upsert_batch_with_retry")],
)
def test_deleting_while_running_removes_everything(system, user, monkeypatch, owner, name):
    job = system.submit(user, LONG)
    _during(monkeypatch, owner, name, lambda: system.store.delete_documents(user, "c"))
    system.settle()
    assert system.store.list(user) == []
    assert system.document(job) is not None  # waits until the old worker must be done
    system.skip(SETTLE_SECONDS + 1)
    system.settle()
    assert system.document(job) is None
    assert system.all_points() == [] and system.stored() == []
    system.deliver(_late(job))
    assert system.all_points() == []


def _late(job):
    from backend.db import OutboxKind
    from backend.jobs.store import Message

    return Message(0, OutboxKind.INGEST, job.document_id, job.id, Phase.PREPARE, "late")


def test_a_new_version_replaces_the_old_one_only_when_ready(system, user, monkeypatch):
    first = system.submit(user, LONG)
    system.settle()
    second = _in_two_phases(system, user, monkeypatch, document_id=first.document_id)
    assert second.document_version == 2
    system.step()
    old_id = f"{first.document_id}:1"
    assert [*system.store.searchable(user)] == [old_id]
    system.settle()
    _completed(system, second)
    assert [*system.store.searchable(user)] == [f"{first.document_id}:2"]
    assert system.points(first) == 0 and len(system.stored("uploads")) == 1


def test_a_version_replaced_while_processing_never_becomes_active(system, user, monkeypatch):
    first = system.submit(user, LONG)
    made = []
    _during(
        monkeypatch, vector_store, "_upsert_batch_with_retry",
        lambda: made.append(system.submit(user, b"newer text", document_id=first.document_id)),
    )
    system.settle()
    system.skip(SETTLE_SECONDS + 1)
    system.settle()
    assert system.job(first).status == Status.CANCELLED
    _completed(system, made[0])
    assert system.points(first) == 0


def test_a_failed_new_version_keeps_the_old_one(system, user):
    first = system.submit(user, LONG)
    system.settle()
    second = system.submit(user, b"\xff\xfa", document_id=first.document_id)
    system.settle()
    assert system.job(second).status == Status.FAILED
    assert [*system.store.searchable(user)] == [f"{first.document_id}:1"]


def test_deleted_documents_can_be_added_again(system, user):
    system.submit(user, LONG)
    system.settle()
    system.store.delete_documents(user, "c")
    again = system.submit(user, LONG)  # before the first one is erased
    system.settle()
    _completed(system, again)
    assert system.points(again) == len(system.all_points())


def test_a_failed_cleanup_is_repeated(system, user, monkeypatch):
    job = system.submit(user, LONG)
    system.settle()
    _fails(monkeypatch, pipeline, "erase_version", ConnectionError())
    system.store.delete_documents(user, "c")
    with pytest.raises(ConnectionError):
        system.step()
    assert system.document(job) is not None
    system.skip(2000)
    assert system.store.recover().cleanups == 1
    system.settle()
    assert system.document(job) is None and system.all_points() == []


def test_orphaned_files_are_removed(system, user):
    key = f"uploads/{user}/lost.txt"
    system.store.record_file(key, user)
    system.files.put(b"x", key)
    kept = system.submit(user)
    system.dispatcher._next_cleanup = float("inf")
    system.dispatcher.clean_up()
    assert key in system.stored()  # the request may still be running
    system.skip(ORPHAN_FILE_SECONDS + 1)
    system.dispatcher.clean_up()
    assert system.stored("uploads") == [kept.file_key]


# ── Stopping ──────────────────────────────────────────────────────────────────


def test_a_stopping_worker_hands_its_job_over(system, user, monkeypatch):
    _during(monkeypatch, vector_store, "embed_chunks", worker._stopping.set)
    parses = _fails(monkeypatch, pipeline, "ingest_upload", None, times=0)
    job = system.submit(user, LONG)
    system.step()
    released = system.job(job)
    assert (released.status, released.error_code) == (Status.RETRYING, "worker_stopping")
    worker._stopping.clear()
    system.settle(skipping=5)
    assert _completed(system, job).attempt_count == 1  # not the document's fault
    assert len(parses) == 1


def test_progress_is_visible_while_running(system, user, monkeypatch):
    seen = []
    original = JobRun.report

    def report(self, parts, done, total):
        original(self, parts, done, total)
        job = system.job(self.job)
        seen.append((job.stage, job.progress_done, job.progress_total))

    monkeypatch.setattr(JobRun, "report", report)
    job = system.submit(user, LONG)
    system.settle()
    assert system.job(job).chunk_count
    total = seen[0][2]  # pages (here, parts of the text)
    assert seen[0] == (Stage.EMBEDDING, 0, total) and seen[-1] == (Stage.FINALIZING, total, total)
    assert (Stage.INDEXING, pipeline.PAGE_BATCH, total) in seen  # after the first batch
    done = [value for _, value, _ in seen]
    assert done == sorted(done) and all(value <= total for value in done)


def test_unknown_errors_stay_private(system, user, monkeypatch):
    _fails(monkeypatch, pipeline, "ingest_upload", RuntimeError("the secret text"), times=9)
    job = system.submit(user)
    system.settle(skipping=200)
    dead = system.job(job)
    assert (dead.status, dead.error_code) == (Status.DEAD_LETTERED, "internal_error")
    stored = [dead.error_message, *(str(e.detail) for e in system.store.events(job.id))]
    assert not any("secret" in value for value in stored)


def test_jobs_errors_pass_through():
    error = JobError("x", "y", transient=False)
    assert pipeline.permanent("a", "b").transient is False and error.code == "x"


def test_connection_resets_to_qdrant_check_ownership_again(system, user, monkeypatch):
    """The retry loop inside one batch must stop for a cancelled job, too."""
    job = system.submit(user)
    monkeypatch.setattr(vector_store.time, "sleep", lambda _s: system.store.cancel(user, job.id))
    monkeypatch.setattr(vector_store, "_reset_client", lambda: None)
    calls = _fails(
        monkeypatch, system.qdrant, "upsert", ResponseHandlingException(OSError()), times=9
    )
    system.step()
    assert len(calls) == 1 and system.job(job).status == Status.CANCELLED


# ── Mixed PDFs: text, tables, figures ─────────────────────────────────────────


def _mixed_pdf():
    """One page: a heading and text, a ruled table, a chart, and an icon."""
    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 60), "1 Introduction", fontsize=16, fontname="hebo")
    for line in range(6):
        page.insert_text((72, 90 + 14 * line), f"Body sentence {line} about results.", fontsize=10)
    page.insert_text((72, 200), "Table 1: Scores of the models.", fontsize=10)
    cells = [["Model", "BLEU", "Cost"], ["Base", "27.3", "3.3"], ["Big", "28.4", "23.0"]]
    for row, values in enumerate(cells):
        for column, text in enumerate(values):
            rect = fitz.Rect(72 + 150 * column, 210 + 20 * row, 222 + 150 * column, 230 + 20 * row)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y1 - 6), text, fontsize=9)
    chart = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 200), 0)
    chart.set_rect(chart.irect, (40, 120, 200))
    page.insert_image(fitz.Rect(72, 320, 372, 520), pixmap=chart)
    page.insert_text((72, 540), "Figure 1: Accuracy grows with model size.", fontsize=10)
    icon = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20), 0)
    page.insert_image(fitz.Rect(520, 20, 540, 40), pixmap=icon)  # too small to describe
    return pdf.tobytes()


def _chart(_image=None, _settings=None, wait=True):
    return FigureAnalysis(
        asset_type="chart",
        summary="Accuracy rises from 60% to 90% as models grow.",
        visible_values=["60%", "90%"],
    )


def test_a_mixed_pdf_publishes_text_then_tables_then_figures(system, user, monkeypatch):
    monkeypatch.setattr(pipeline, "FIGURES_AHEAD", 0)
    seen = []
    monkeypatch.setattr(pipeline, "analyze_figure", lambda image, s, wait=True: seen.append(image) or _chart())
    job = system.submit(user, _mixed_pdf(), "mixed.pdf")
    version = f"{job.document_id}:1"
    system.step()  # prepare: the text, then the ruled table
    prepared = system.job(job)
    assert prepared.phase == Phase.VISION
    assert [*system.store.searchable(user)] == [version]  # questions work already
    assert prepared.parts["waiting"] == {"1": ["figure"]}  # "1 chart still processing"
    assert prepared.parts["ready"] == {"table": 1}
    system.dispatch()
    assert system.redis[0].phase == Phase.VISION  # the background queue
    system.settle()
    _completed(system, job)
    assert len(seen) == 1 and seen[0].startswith(b"\x89PNG")  # the chart; not the icon or table
    chunks = vector_store.list_chunks(str(user), version)
    assert {chunk["type"] for chunk in chunks} == {"text", "table", "chart"}
    table = next(chunk for chunk in chunks if chunk["type"] == "table")
    assert "| Base | 27.3 | 3.3 |" in table["text"] and table["text"].startswith("Table 1 on page 1")
    assert table["box"] == [72.0, 210.0, 522.0, 270.0]
    chart = next(chunk for chunk in chunks if chunk["type"] == "chart")
    assert chart["box"] == [72.0, 320.0, 372.0, 520.0]
    assert "Caption: Figure 1: Accuracy grows" in chart["text"] and "90%" in chart["text"]
    text = next(chunk for chunk in chunks if chunk["type"] == "text")
    assert text["section"] == "1 Introduction" and len(text["box"]) == 4
    parts = system.job(job).parts
    assert parts["waiting"] == {} and parts["ready"] == {"table": 1, "chart": 1}


def test_a_busy_vision_model_delays_only_the_figures(system, user, monkeypatch):
    monkeypatch.setattr(pipeline, "FIGURES_AHEAD", 0)
    response = httpx.Response(
        429, headers={"retry-after": "120"}, request=httpx.Request("POST", "https://groq")
    )
    monkeypatch.setattr(pipeline, "analyze_figure", _chart)
    _fails(monkeypatch, pipeline, "analyze_figure", groq.RateLimitError("busy", response=response, body=None))
    job = system.submit(user, _mixed_pdf(), "mixed.pdf")
    system.step()
    system.step()  # the vision model is busy
    waiting = system.job(job)
    assert (waiting.status, waiting.error_code) == (Status.RETRYING, "rate_limited")
    assert providers.paused_for("vision") > 60 and not providers.paused_for("groq", "qdrant")
    assert system.store.searchable(user)  # the text still answers
    other = system.submit(uuid.uuid4(), LONG)
    system.settle()
    _completed(system, other)  # other uploads are not held up
    providers.get_redis().flushdb()
    system.settle(skipping=200)
    _completed(system, job)


def _until(happened, monkeypatch, name):
    """``pipeline.name`` first waits until the background thread got so far."""
    real = getattr(pipeline, name)

    def waiting(*args):
        assert happened.wait(10)
        return real(*args)

    monkeypatch.setattr(pipeline, name, waiting)


def test_figures_are_described_while_the_text_is_read(system, user, monkeypatch):
    called = threading.Event()

    def describe(_image, _settings, wait=True):
        assert not wait  # the thread waits itself, so that it can be stopped
        called.set()
        return _chart()

    monkeypatch.setattr(pipeline, "analyze_figure", describe)
    _until(called, monkeypatch, "_read_tables")
    job = system.submit(user, _mixed_pdf(), "mixed.pdf")
    system.step()  # the only phase
    done = _completed(system, job)
    assert done.parts["waiting"] == {} and done.parts["ready"] == {"table": 1, "chart": 1}
    assert done.warnings == []


def test_figures_are_described_while_docling_reads(system, user, monkeypatch):
    called = threading.Event()
    monkeypatch.setattr(pipeline, "FIGURES_AHEAD", 0)
    monkeypatch.setattr(
        pipeline, "analyze_figure", lambda *_args, **_options: called.set() or _chart()
    )
    monkeypatch.setattr(
        pipeline, "ocr_pages", lambda *_args: DoclingPages({2: "Scanned words of page two."}, [])
    )
    import fitz

    with fitz.open(stream=_mixed_pdf()) as pdf:
        pdf.new_page()
        data = pdf.tobytes()
    job = system.submit(user, data, "mixed.pdf")
    system.step()
    assert system.job(job).phase == Phase.OCR  # before the figures: its text matters more
    monkeypatch.setattr(pipeline, "FIGURES_AHEAD", 8)
    _until(called, monkeypatch, "_read_scans")
    system.step()
    assert _completed(system, job).parts["ready"] == {"table": 1, "chart": 1}


def test_a_figure_that_turns_out_to_be_a_table_is_not_described(system, user, monkeypatch):
    called = threading.Event()
    monkeypatch.setattr(
        pipeline, "analyze_figure", lambda *_args, **_options: called.set() or _chart()
    )
    monkeypatch.setattr(pipeline, "drop_covered", lambda _figures, _tables: [])
    _until(called, monkeypatch, "_read_tables")
    job = system.submit(user, _mixed_pdf(), "mixed.pdf")
    system.step()
    assert _completed(system, job).parts["ready"] == {"table": 1}


def test_a_busy_vision_model_does_not_hold_up_the_text(system, user, monkeypatch):
    """Told to wait for a minute, the thread stops when the text is done."""
    called = threading.Event()
    response = httpx.Response(
        429, headers={"retry-after": "60"}, request=httpx.Request("POST", "https://groq")
    )

    def busy(_image, _settings, wait=True):
        called.set()
        raise groq.RateLimitError("busy", response=response, body=None)

    monkeypatch.setattr(pipeline, "analyze_figure", busy)
    _until(called, monkeypatch, "_read_tables")
    job = system.submit(user, _mixed_pdf(), "mixed.pdf")
    started = time.monotonic()
    system.step()
    assert time.monotonic() - started < 20
    left = system.job(job)
    assert (left.phase, left.status) == (Phase.VISION, Status.QUEUED)
    assert not providers.paused_for("vision")
    monkeypatch.setattr(pipeline, "analyze_figure", _chart)
    system.settle()
    assert _completed(system, job).parts["ready"] == {"table": 1, "chart": 1}


def test_a_figure_the_model_cannot_read_is_skipped(system, user, monkeypatch):
    def unreadable(_image, _settings, wait=True):
        raise ValueError("not JSON")

    monkeypatch.setattr(pipeline, "analyze_figure", unreadable)
    job = system.submit(user, _mixed_pdf(), "mixed.pdf")
    system.settle()
    done = _completed(system, job)
    assert done.warnings == [pipeline.NOT_DESCRIBED]
    assert done.attempt_count == 1


def test_a_vision_model_that_stays_down_does_not_fail_the_document(
    system, user, monkeypatch
):
    monkeypatch.setattr(pipeline, "analyze_figure", _chart)
    _fails(monkeypatch, pipeline, "analyze_figure", ConnectionError("down"), times=99)
    job = system.submit(user, _mixed_pdf(), "mixed.pdf")
    system.settle(skipping=2000)
    done = _completed(system, job)
    assert done.warnings == [pipeline.NOT_DESCRIBED]


def test_hard_tables_are_read_by_docling_on_the_ocr_queue(system, user, monkeypatch):
    import fitz

    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Table 2: Results without ruled lines.", fontsize=10)
    for row, text in enumerate(["Model    BLEU", "Base     27.3", "Big      28.4"]):
        page.insert_text((72, 100 + 14 * row), text, fontsize=10)
    box = [72.0, 90.0, 300.0, 140.0]
    markdown = "Table 2: Results without ruled lines.\n\n| Model | BLEU |\n|---|---|\n| Big | 28.4 |"
    read = []

    def docling(_path, pages, _directory):
        read.append(pages)
        return DoclingPages({}, [{"page": 1, "box": box, "markdown": markdown}])

    monkeypatch.setattr(pipeline, "ocr_pages", docling)
    job = system.submit(user, pdf.tobytes(), "hard.pdf")
    system.step()
    assert system.job(job).phase == Phase.OCR
    assert system.job(job).parts["waiting"] == {"1": ["tables"]}
    system.settle()
    _completed(system, job)
    assert read == [[1]]
    chunks = vector_store.list_chunks(str(user), f"{job.document_id}:1")
    table = next(chunk for chunk in chunks if chunk["type"] == "table")
    assert table["text"].startswith("Table 2 on page 1") and table["box"] == box
