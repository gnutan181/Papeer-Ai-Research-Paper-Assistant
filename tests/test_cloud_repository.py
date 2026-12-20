import threading
import uuid
from datetime import timedelta

import pytest
from sqlalchemy.exc import IntegrityError

from backend.cloud.db.models import DocumentStatus, IngestionJob, JobStatus
from backend.cloud.db.repository import DocumentRepository, JobRepository, utcnow
from backend.cloud.db.session import session_scope
from tests.db_fixtures import session_factory  # noqa: F401 - pytest fixture

OWNER = "user-a"


def key_for(document_id, version):
    return f"users/{OWNER}/documents/{document_id}/v{version}/paper.pdf"


def _new_document(factory, owner=OWNER):
    with session_scope(factory) as session:
        document, _ = DocumentRepository(session).create(
            owner, "Paper", "paper.pdf", "application/pdf", 100,
            lambda d, v: f"users/{owner}/documents/{d}/v{v}/paper.pdf",
        )
        return document.id


def _new_job(factory, document_id, version=1, owner=OWNER):
    with session_scope(factory) as session:
        job, created = JobRepository(session).create_or_get(owner, document_id, version)
        return job.id, created


def test_create_or_get_is_idempotent(session_factory):
    document_id = _new_document(session_factory)
    first, created_first = _new_job(session_factory, document_id)
    second, created_second = _new_job(session_factory, document_id)
    assert first == second
    assert (created_first, created_second) == (True, False)
    with session_scope(session_factory) as session:
        assert DocumentRepository(session).get(OWNER, document_id).status == DocumentStatus.QUEUED


def test_job_cannot_reference_another_owners_document(session_factory):
    document_id = _new_document(session_factory)
    with pytest.raises(IntegrityError):
        with session_scope(session_factory) as session:
            session.add(
                IngestionJob(document_id=document_id, owner_id="user-b", version=1, status="queued")
            )


def test_processing_requires_lease(session_factory):
    document_id = _new_document(session_factory)
    job_id, _ = _new_job(session_factory, document_id)
    with pytest.raises(IntegrityError):
        with session_scope(session_factory) as session:
            session.get(IngestionJob, job_id).status = JobStatus.PROCESSING.value


def test_other_owner_cannot_see_document(session_factory):
    document_id = _new_document(session_factory)
    with session_scope(session_factory) as session:
        assert DocumentRepository(session).get("user-b", document_id) is None
        assert DocumentRepository(session).list("user-b") == []
        assert len(DocumentRepository(session).list(OWNER)) == 1


def test_claim_is_exclusive_until_lease_expires(session_factory):
    document_id = _new_document(session_factory)
    job_id, _ = _new_job(session_factory, document_id)
    with session_scope(session_factory) as session:
        assert JobRepository(session).claim(job_id, "w1", 60).attempts == 1
    with session_scope(session_factory) as session:
        assert JobRepository(session).claim(job_id, "w2", 60) is None
    # w1 crashed: after the lease expires, another worker may take over.
    later = utcnow() + timedelta(seconds=120)
    with session_scope(session_factory) as session:
        job = JobRepository(session).claim(job_id, "w2", 60, now=later)
        assert job.lease_owner == "w2" and job.attempts == 2
    # The crashed worker can no longer finish or fail the job.
    with session_scope(session_factory) as session:
        repo = JobRepository(session)
        assert repo.complete(job_id, "w1").completed is False
        assert repo.fail(job_id, "w1", "late", permanent=True) is False
        assert repo.heartbeat(job_id, "w1", 60) is False


def test_complete_marks_document_ready_and_rejects_reclaim(session_factory):
    document_id = _new_document(session_factory)
    job_id, _ = _new_job(session_factory, document_id)
    with session_scope(session_factory) as session:
        JobRepository(session).claim(job_id, "w1", 60)
    with session_scope(session_factory) as session:
        result = JobRepository(session).complete(job_id, "w1")
        assert result.completed and result.previous_ready_version is None
    with session_scope(session_factory) as session:
        document = DocumentRepository(session).get(OWNER, document_id)
        assert (document.status, document.ready_version) == ("ready", 1)
        # A redelivered SQS message must not reprocess a finished job.
        assert JobRepository(session).claim(job_id, "w2", 60) is None


def test_transient_failure_allows_retry_and_permanent_does_not(session_factory):
    document_id = _new_document(session_factory)
    job_id, _ = _new_job(session_factory, document_id)
    with session_scope(session_factory) as session:
        JobRepository(session).claim(job_id, "w1", 60)
    with session_scope(session_factory) as session:
        assert JobRepository(session).fail(job_id, "w1", "timeout", permanent=False)
    with session_scope(session_factory) as session:
        assert JobRepository(session).get(job_id).status == JobStatus.RETRYING
        assert JobRepository(session).claim(job_id, "w2", 60) is not None
    with session_scope(session_factory) as session:
        assert JobRepository(session).fail(job_id, "w2", "bad pdf", permanent=True)
    with session_scope(session_factory) as session:
        assert JobRepository(session).claim(job_id, "w3", 60) is None
        assert DocumentRepository(session).get(OWNER, document_id).status == "failed"


def test_release_does_not_count_an_attempt(session_factory):
    document_id = _new_document(session_factory)
    job_id, _ = _new_job(session_factory, document_id)
    with session_scope(session_factory) as session:
        JobRepository(session).claim(job_id, "w1", 60)
    with session_scope(session_factory) as session:
        assert JobRepository(session).release(job_id, "w1")
    with session_scope(session_factory) as session:
        job = JobRepository(session).get(job_id)
        assert (job.status, job.attempts, job.lease_owner) == ("retrying", 0, None)


def test_new_version_supersedes_and_reports_previous(session_factory):
    document_id = _new_document(session_factory)
    v1, _ = _new_job(session_factory, document_id, 1)
    with session_scope(session_factory) as session:
        repo = JobRepository(session)
        repo.claim(v1, "w", 60)
    with session_scope(session_factory) as session:
        JobRepository(session).complete(v1, "w")
    with session_scope(session_factory) as session:
        version = DocumentRepository(session).add_version(OWNER, document_id, 50, key_for)
        assert version.version == 2
    v2, _ = _new_job(session_factory, document_id, 2)
    with session_scope(session_factory) as session:
        JobRepository(session).claim(v2, "w", 60)
    with session_scope(session_factory) as session:
        result = JobRepository(session).complete(v2, "w")
        assert result.previous_ready_version == 1


def test_older_version_finishing_late_is_obsolete(session_factory):
    document_id = _new_document(session_factory)
    v1, _ = _new_job(session_factory, document_id, 1)
    with session_scope(session_factory) as session:
        JobRepository(session).claim(v1, "slow", 60)
        DocumentRepository(session).add_version(OWNER, document_id, 50, key_for)
    v2, _ = _new_job(session_factory, document_id, 2)
    with session_scope(session_factory) as session:
        JobRepository(session).claim(v2, "fast", 60)
    with session_scope(session_factory) as session:
        JobRepository(session).complete(v2, "fast")
    with session_scope(session_factory) as session:
        assert JobRepository(session).complete(v1, "slow").obsolete is True
    with session_scope(session_factory) as session:
        assert DocumentRepository(session).get(OWNER, document_id).ready_version == 2


def test_add_version_for_other_owner_is_none(session_factory):
    document_id = _new_document(session_factory)
    with session_scope(session_factory) as session:
        assert DocumentRepository(session).add_version("user-b", document_id, 5, key_for) is None


def test_stale_unpublished_finds_old_queued_jobs(session_factory):
    document_id = _new_document(session_factory)
    job_id, _ = _new_job(session_factory, document_id)
    with session_scope(session_factory) as session:
        session.get(IngestionJob, job_id).created_at = utcnow() - timedelta(hours=1)
    with session_scope(session_factory) as session:
        assert [job.id for job in JobRepository(session).stale_unpublished(600)] == [job_id]
        JobRepository(session).mark_published(job_id)
    with session_scope(session_factory) as session:
        assert JobRepository(session).stale_unpublished(600) == []


def test_concurrent_claims_have_exactly_one_winner(session_factory):
    if session_factory.backend != "postgresql":
        pytest.skip("needs real row locking (set TEST_DATABASE_URL)")
    document_id = _new_document(session_factory)
    job_id, _ = _new_job(session_factory, document_id)
    barrier = threading.Barrier(8)
    winners: list[str] = []

    def contend(worker: str) -> None:
        barrier.wait()
        with session_scope(session_factory) as session:
            if JobRepository(session).claim(job_id, worker, 60):
                winners.append(worker)

    threads = [threading.Thread(target=contend, args=(f"w{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(winners) == 1


def test_concurrent_create_or_get_yields_one_job(session_factory):
    if session_factory.backend != "postgresql":
        pytest.skip("needs real concurrency (set TEST_DATABASE_URL)")
    document_id = _new_document(session_factory)
    barrier = threading.Barrier(6)
    ids: list[uuid.UUID] = []

    def create() -> None:
        barrier.wait()
        ids.append(_new_job(session_factory, document_id)[0])

    threads = [threading.Thread(target=create) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(ids)) == 1
