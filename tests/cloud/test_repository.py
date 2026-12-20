"""State transitions and concurrency, against a real PostgreSQL."""

from __future__ import annotations

import hashlib
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, ProgrammingError

from backend.cloud.errors import ConflictError, NotFoundError, QuotaExceededError
from backend.cloud.models import Base, SourceType, Status, ingestion_id_for
from backend.cloud.repository import ClaimKind, NewSource

pytestmark = pytest.mark.integration
LIMITS = {"max_documents": 50, "max_active": 10}


def upload(content: str = "a") -> NewSource:
    digest = hashlib.sha256(content.encode()).hexdigest()
    return NewSource(SourceType.UPLOAD, digest, "paper.pdf", "paper", size_bytes=len(content))


def queued(repository, user, content="a"):
    view, _ = repository.create_document(user, upload(content), **LIMITS)
    return repository.mark_uploaded(user, view.document.id, view.ingestion.version)


def claim(repository, view, lease=60, attempts=5):
    return repository.claim(view.ingestion.id, lease, attempts)


def run_sql(sessions, statement, **params):
    with sessions.begin() as session:
        return session.execute(text(statement), params)


def expire_lease(sessions, view, seconds=1):
    run_sql(
        sessions,
        "UPDATE ingestions SET lease_expires_at = now() - make_interval(secs => :s) WHERE id = :id",
        s=seconds,
        id=view.ingestion.id,
    )


def age(sessions, view, seconds=100_000):
    run_sql(
        sessions,
        "UPDATE ingestions SET updated_at = now() - make_interval(secs => :s), "
        "created_at = now() - make_interval(secs => :s) WHERE id = :id",
        s=seconds,
        id=view.ingestion.id,
    )
    run_sql(
        sessions,
        "UPDATE documents SET deleted_at = now() - make_interval(secs => :s) "
        "WHERE id = :id AND deleted_at IS NOT NULL",
        s=seconds,
        id=view.document.id,
    )


# ── Schema and roles ──────────────────────────────────────────────────────────


def test_migrations_match_the_models(sessions):
    with sessions() as session:
        context = MigrationContext.configure(session.connection())
        assert compare_metadata(context, Base.metadata) == []


@pytest.mark.parametrize(
    "statement", ["DROP TABLE ingestions", "CREATE TABLE x (id int)", "TRUNCATE documents"]
)
def test_the_application_role_cannot_change_the_schema(sessions, statement):
    with pytest.raises(ProgrammingError, match="permission denied|must be owner"):
        run_sql(sessions, statement)


def test_the_database_rejects_a_second_ingestion_of_one_version(repository, sessions, user):
    view = queued(repository, user)
    with pytest.raises(IntegrityError, match="uq_ingestions_document_version"):
        run_sql(
            sessions,
            "INSERT INTO ingestions (id, document_id, user_id, version, status, source_ref) "
            "VALUES (gen_random_uuid(), :d, :u, 1, 'QUEUED', 'x')",
            d=view.document.id,
            u=user,
        )


def test_the_database_rejects_processing_without_a_lease(repository, sessions, user):
    view = queued(repository, user)
    with pytest.raises(IntegrityError, match="ck_ingestions_lease"):
        run_sql(
            sessions,
            "UPDATE ingestions SET status = 'PROCESSING' WHERE id = :id",
            id=view.ingestion.id,
        )


# ── Creating documents ────────────────────────────────────────────────────────


def test_ingestion_id_is_derived_from_user_document_and_version(repository, user):
    view, created = repository.create_document(user, upload(), **LIMITS)
    assert created
    assert view.ingestion.id == ingestion_id_for(user, view.document.id, 1)
    assert view.ingestion.status == Status.PENDING_UPLOAD


def test_concurrent_identical_requests_create_one_document(repository, user):
    with ThreadPoolExecutor(12) as pool:
        results = list(
            pool.map(lambda _: repository.create_document(user, upload(), **LIMITS), range(12))
        )
    assert len({view.document.id for view, _ in results}) == 1
    assert sum(created for _, created in results) == 1


def test_concurrent_requests_cannot_exceed_the_quota(repository, user):
    def create(index):
        try:
            repository.create_document(user, upload(str(index)), max_documents=3, max_active=10)
            return True
        except QuotaExceededError:
            return False

    with ThreadPoolExecutor(10) as pool:
        assert sum(pool.map(create, range(10))) == 3


def test_another_user_cannot_see_or_change_a_document(repository, user):
    view = queued(repository, user)
    other, document_id = "someone-else", view.document.id
    for action in (
        lambda: repository.get_document(other, document_id),
        lambda: repository.mark_uploaded(other, document_id, 1),
        lambda: repository.retry(other, document_id, 10),
        lambda: repository.delete_documents(other, document_id),
        lambda: repository.create_version(other, document_id, upload("b"), 10),
    ):
        with pytest.raises(NotFoundError):
            action()
    assert repository.list_documents(other) == []


def test_resubmitting_failed_content_starts_again(repository, user):
    view = queued(repository, user)
    claimed = claim(repository, view).ingestion
    assert repository.fail(claimed, "invalid_file", "Broken")
    again, created = repository.create_document(user, upload(), **LIMITS)
    assert not created
    assert again.document.id == view.document.id
    assert (again.ingestion.status, again.ingestion.attempts) == (Status.PENDING_UPLOAD, 0)


# ── Claiming ──────────────────────────────────────────────────────────────────


def test_only_one_of_many_concurrent_workers_gets_the_job(repository, user):
    view = queued(repository, user)
    with ThreadPoolExecutor(16) as pool:
        claims = list(pool.map(lambda _: claim(repository, view), range(16)))
    kinds = [item.kind for item in claims]
    assert kinds.count(ClaimKind.CLAIMED) == 1
    assert kinds.count(ClaimKind.BUSY) == 15
    assert all(0 < c.retry_after <= 61 for c in claims if c.kind is ClaimKind.BUSY)


def test_only_one_worker_takes_over_after_a_crash(repository, sessions, user):
    view = queued(repository, user)
    crashed = claim(repository, view).ingestion
    expire_lease(sessions, view)
    with ThreadPoolExecutor(8) as pool:
        claims = list(pool.map(lambda _: claim(repository, view), range(8)))
    winners = [item for item in claims if item.kind is ClaimKind.CLAIMED]
    assert len(winners) == 1
    assert winners[0].ingestion.attempts == 2
    # The crashed worker wakes up: its token is stale, so it can change nothing.
    assert not repository.extend_lease(crashed, 60)
    assert not repository.complete(crashed, 1, [])
    assert not repository.fail(crashed, "x", "x")
    assert not repository.release(crashed, "x")
    assert repository.complete(winners[0].ingestion, 3, [])


def test_a_duplicate_message_after_success_does_nothing(repository, user):
    view = queued(repository, user)
    assert repository.complete(claim(repository, view).ingestion, 3, ["note"])
    assert claim(repository, view).kind is ClaimKind.DONE
    current = repository.get_document(user, view.document.id)
    assert current.ingestion.status == Status.READY
    assert current.ingestion.warnings == ["note"]


def test_attempts_are_limited(repository, user):
    view = queued(repository, user)
    for _ in range(2):
        assert repository.release(claim(repository, view, attempts=2).ingestion, "busy")
    assert claim(repository, view, attempts=2).kind is ClaimKind.FAILED
    failed = repository.get_document(user, view.document.id).ingestion
    assert (failed.status, failed.error_code) == (Status.FAILED, "attempts_exhausted")


def test_a_shutdown_does_not_use_up_an_attempt(repository, user):
    view = queued(repository, user)
    assert repository.release(claim(repository, view).ingestion, "shutdown", count_attempt=False)
    assert repository.get_document(user, view.document.id).ingestion.attempts == 0


def test_unknown_ingestion_is_obsolete(repository):
    assert repository.claim(uuid.uuid4(), 60, 5).kind is ClaimKind.OBSOLETE


# ── Versions, deletion and what can be searched ───────────────────────────────


def test_the_old_version_answers_until_the_new_one_is_ready(repository, user):
    view = queued(repository, user)
    document_id = view.document.id
    assert repository.searchable_documents(user) == {}
    repository.complete(claim(repository, view).ingestion, 1, [])
    assert list(repository.searchable_documents(user)) == [f"{document_id}:1"]

    second, created = repository.create_version(user, document_id, upload("b"), 10)
    assert created
    assert second.ingestion.version == 2
    second = repository.mark_uploaded(user, document_id, 2)
    running = claim(repository, second).ingestion
    assert list(repository.searchable_documents(user)) == [f"{document_id}:1"]
    repository.complete(running, 1, [])
    assert list(repository.searchable_documents(user)) == [f"{document_id}:2"]


def test_a_new_version_stops_the_one_being_processed(repository, user):
    view = queued(repository, user)
    running = claim(repository, view).ingestion
    repository.create_version(user, view.document.id, upload("b"), 10)
    assert not repository.extend_lease(running, 60)
    assert not repository.complete(running, 1, [])
    assert claim(repository, view).kind is ClaimKind.OBSOLETE


def test_concurrent_new_versions_get_different_numbers(repository, user):
    view = queued(repository, user)
    with ThreadPoolExecutor(6) as pool:
        results = list(
            pool.map(
                lambda i: repository.create_version(user, view.document.id, upload(f"v{i}"), 10),
                range(6),
            )
        )
    assert sorted(item.ingestion.version for item, _ in results) == [2, 3, 4, 5, 6, 7]


def test_a_version_cannot_duplicate_another_document(repository, user):
    first, _ = repository.create_document(user, upload("a"), **LIMITS)
    repository.create_document(user, upload("b"), **LIMITS)
    with pytest.raises(ConflictError):
        repository.create_version(user, first.document.id, upload("b"), 10)


def test_deleting_hides_at_once_stops_the_worker_and_is_erased_later(repository, sessions, user):
    view = queued(repository, user)
    repository.complete(claim(repository, view).ingestion, 1, [])
    repository.create_version(user, view.document.id, upload("b"), 10)
    second = repository.mark_uploaded(user, view.document.id, 2)
    running = claim(repository, second).ingestion

    assert repository.delete_documents(user, view.document.id) == 1
    assert repository.searchable_documents(user) == {}
    assert repository.list_documents(user) == []
    assert not repository.complete(running, 1, [])

    erased = []
    repository.purge(300, 900, lambda row: erased.append(row.id))
    assert not {view.ingestion.id, second.ingestion.id} & set(erased)  # too early
    age(sessions, view)
    age(sessions, second)
    repository.purge(300, 900, lambda row: erased.append(row.id))
    assert {view.ingestion.id, second.ingestion.id} <= set(erased)
    remaining = run_sql(
        sessions, "SELECT count(*) FROM documents WHERE id = :id", id=view.document.id
    )
    assert remaining.scalar() == 0


def test_purge_erases_only_superseded_versions_of_live_documents(repository, sessions, user):
    view = queued(repository, user)
    repository.complete(claim(repository, view).ingestion, 1, [])
    repository.create_version(user, view.document.id, upload("b"), 10)
    second = repository.mark_uploaded(user, view.document.id, 2)
    repository.complete(claim(repository, second).ingestion, 1, [])
    age(sessions, view)
    age(sessions, second)
    erased = []
    repository.purge(300, 900, lambda row: erased.append(row.id))
    assert view.ingestion.id in erased
    assert second.ingestion.id not in erased
    assert list(repository.searchable_documents(user)) == [f"{view.document.id}:2"]


def test_a_failed_erase_is_tried_again(repository, sessions, user):
    view = queued(repository, user)
    repository.delete_documents(user, view.document.id)
    age(sessions, view)

    def broken(_row):
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        repository.purge(300, 900, broken)
    erased = []
    repository.purge(300, 900, lambda row: erased.append(row.id))
    assert view.ingestion.id in erased


# ── Recovery ──────────────────────────────────────────────────────────────────


def test_a_message_that_was_never_sent_is_published_once(repository, sessions, user):
    view = queued(repository, user)
    age(sessions, view, 120)
    sent = []
    with ThreadPoolExecutor(6) as pool:
        list(
            pool.map(
                lambda _: repository.publish_pending(60, 3600, lambda r: sent.append(r.id)),
                range(6),
            )
        )
    assert sent.count(view.ingestion.id) == 1


def test_a_failed_publish_is_kept_for_the_next_sweep(repository, sessions, user):
    view = queued(repository, user)
    age(sessions, view, 120)

    def broken(_row):
        raise ConnectionError("SQS down")

    with pytest.raises(ConnectionError):
        repository.publish_pending(60, 3600, broken)
    sent = []
    repository.publish_pending(60, 3600, lambda row: sent.append(row.id))
    assert view.ingestion.id in sent


def test_a_job_whose_worker_and_message_are_gone_is_requeued(repository, sessions, user):
    view = queued(repository, user)
    claim(repository, view)
    expire_lease(sessions, view, seconds=1000)
    repository.recover_stale(600, max_attempts=5)
    current = repository.get_document(user, view.document.id).ingestion
    assert (current.status, current.attempts) == (Status.QUEUED, 1)

    claim(repository, view)
    expire_lease(sessions, view, seconds=1000)
    repository.recover_stale(600, max_attempts=2)
    assert repository.get_document(user, view.document.id).ingestion.status == Status.FAILED


def test_abandoned_uploads_are_removed(repository, sessions, user):
    view, _ = repository.create_document(user, upload(), **LIMITS)
    age(sessions, view)
    repository.expire_uploads(86400)
    assert repository.list_documents(user) == []


def test_operator_can_requeue_jobs_after_an_outage(repository, user):
    view = queued(repository, user)
    repository.release(claim(repository, view, attempts=1).ingestion, "busy")
    claim(repository, view, attempts=1)
    rows = repository.requeue_failed("attempts_exhausted")
    assert view.ingestion.id in {row.id for row in rows}
    assert claim(repository, view).kind is ClaimKind.CLAIMED
