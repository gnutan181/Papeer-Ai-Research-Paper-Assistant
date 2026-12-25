"""States, claiming, leases, the outbox and limits, against real PostgreSQL."""

import itertools
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from backend.db import TRANSITIONS, Phase, SourceType, Status
from backend.jobs.store import (
    LOST_MESSAGE_SECONDS,
    MAX_USER_RETRIES,
    ConflictError,
    Failure,
    IdempotencyError,
    LimitError,
    NewSource,
    NotFoundError,
    OverloadedError,
    RequestKey,
)

pytestmark = pytest.mark.integration
ERROR = Failure("network_error", "Try later.")


def _url(store, user, name="a", **kwargs):
    source = NewSource(SourceType.URL, f"https://example.org/{name}", name, name)
    return store.submit(user, source, "c", **kwargs)


def _in_parallel(action, times=8):
    with ThreadPoolExecutor(times) as pool:
        return list(pool.map(action, range(times)))


def _claim(system, job, phase=Phase.PREPARE):
    system.dispatch()
    return system.store.claim(job.id, phase, "w")


# ── State machine ─────────────────────────────────────────────────────────────


def test_the_database_allows_exactly_the_documented_transitions(system, user):
    job = _url(system.store, user)[0].job
    extras = {
        Status.PROCESSING: ", lease_token = gen_random_uuid(), lease_expires_at = now()",
        Status.RETRYING: ", next_retry_at = now()",
    }
    clear = ", lease_token = NULL, lease_expires_at = NULL, next_retry_at = NULL"
    for old, new in itertools.permutations(Status, 2):
        with system.sessions() as db:
            db.execute(text("ALTER TABLE ingestion_jobs DISABLE TRIGGER job_transition"))
            db.execute(text(f"UPDATE ingestion_jobs SET status = '{old}' {extras.get(old, clear)}"))
            db.execute(text("ALTER TABLE ingestion_jobs ENABLE TRIGGER job_transition"))
            change = text(
                f"UPDATE ingestion_jobs SET status = '{new}' "
                + (extras.get(new, "") + ("" if new in extras else clear))
                + (", next_retry_at = NULL" if new == Status.PROCESSING else "")
                + (", lease_token = NULL, lease_expires_at = NULL" if new == Status.RETRYING else "")
                + " WHERE id = :id"
            )
            if new in TRANSITIONS[old]:
                db.execute(change, {"id": job.id})
            else:
                with pytest.raises(IntegrityError, match="invalid job transition"):
                    db.execute(change, {"id": job.id})
            db.rollback()


# ── Submitting ────────────────────────────────────────────────────────────────


def test_parallel_identical_requests_create_one_job(system, user):
    results = _in_parallel(lambda _i: _url(system.store, user))
    assert len({item.job.id for item, _ in results}) == 1
    assert sum(created for _, created in results) == 1
    assert len(system.dispatch()) == 1
    assert _url(system.store, uuid.uuid4())[1] is True  # another user is separate


def test_idempotency_keys(system, user):
    key = RequestKey("request-1", "hash-a")
    first, _ = _url(system.store, user, "a", request=key)
    again, created = _url(system.store, user, "a", request=key)
    assert (again.job.id, created) == (first.job.id, False)
    with pytest.raises(IdempotencyError):
        _url(system.store, user, "b", request=RequestKey("request-1", "hash-b"))
    assert _url(system.store, uuid.uuid4(), "a", request=RequestKey("request-1", "x"))[1]
    system.store.delete_documents(user, "c")
    with pytest.raises(ConflictError):  # must not silently create it again
        _url(system.store, user, "a", request=key)


def test_parallel_requests_cannot_exceed_the_limits(system, user, limits):
    limits(max_active_jobs_per_user=3)

    def add(index):
        try:
            return _url(system.store, user, str(index))[1]
        except LimitError:
            return False

    assert sum(_in_parallel(add)) == 3
    limits(max_documents_per_user=3, max_active_jobs_per_user=100)
    with pytest.raises(LimitError, match="Delete some"):
        _url(system.store, user, "another")


def test_new_work_is_refused_when_the_queue_is_too_long(system, limits):
    limits(max_queue_depth=3)
    for _ in range(3):
        _url(system.store, uuid.uuid4())
    with pytest.raises(OverloadedError):
        _url(system.store, uuid.uuid4())


# ── Claiming and fencing ──────────────────────────────────────────────────────


def test_duplicate_messages_start_one_run(system, user):
    job = _url(system.store, user)[0].job
    system.dispatch()
    claims = _in_parallel(lambda i: system.store.claim(job.id, Phase.PREPARE, f"w{i}"))
    assert len([claim for claim in claims if claim]) == 1
    assert system.store.claim(uuid.uuid4(), Phase.PREPARE, "w") is None


def test_a_message_of_an_earlier_phase_is_ignored(system, user):
    job = _url(system.store, user)[0].job
    run = _claim(system, job)
    assert system.store.next_phase(run, Phase.PUBLISH)
    assert system.store.claim(job.id, Phase.PREPARE, "w") is None
    assert _claim(system, job, Phase.PUBLISH)


def test_a_stale_worker_can_change_nothing(system, user):
    store = system.store
    job = _url(store, user)[0].job
    old = _claim(system, job)
    system.skip(130)  # its lease has ended, even though nobody took over yet
    assert not store.heartbeat(old)
    assert not store.complete(old, 1, [], None)
    assert store.recover().crashed == 1
    system.skip(60)
    new = _claim(system, job)
    assert (new.attempt_count, new.error_code) == (2, "worker_lost")
    assert new.lease_token != old.lease_token
    for attempt in (
        lambda: store.heartbeat(old),
        lambda: store.next_phase(old, Phase.PUBLISH),
        lambda: store.complete(old, 1, [], None),
        lambda: store.fail(old, ERROR),
        lambda: store.dead_letter(old, ERROR),
        lambda: store.retry_later(old, 1, ERROR),
    ):
        assert attempt() is False
    assert store.complete(new, 1, [], None)


def test_heartbeats_keep_a_long_job(system, user):
    job = _url(system.store, user)[0].job
    run = _claim(system, job)
    for _ in range(5):
        system.skip(100)
        assert system.store.heartbeat(run)
    assert system.store.recover().crashed == 0


def test_a_worker_that_keeps_crashing_ends_in_the_dead_letter_list(system, user):
    job = _url(system.store, user)[0].job
    for _ in range(system.server.job_max_attempts):
        assert _claim(system, job)
        system.skip(130)
        system.store.recover()
        system.skip(1000)
    assert system.job(job).status == Status.DEAD_LETTERED
    assert [dead.id for dead in system.store.dead_letters()] == [job.id]
    assert system.store.recover() == type(system.store.recover())()


# ── Outbox ────────────────────────────────────────────────────────────────────


def test_nothing_is_lost_while_redis_is_down(system, user):
    job = _url(system.store, user)[0].job
    system.redis_up = False
    for _ in range(3):
        assert system.dispatch() == []
        system.skip(60)
    system.redis_up = True
    assert [message.job_id for message in system.dispatch()] == [job.id]


def test_a_dispatcher_that_dies_after_sending_sends_again(system, user, monkeypatch):
    job = _url(system.store, user)[0].job
    with monkeypatch.context() as patch:
        patch.setattr(system.store, "mark_published", lambda _id: (_ for _ in ()).throw(OSError))
        with pytest.raises(OSError):
            system.dispatch()
    assert system.dispatcher.publish_due() == 0  # reserved for a minute
    system.skip(61)
    assert len(system.dispatch()) == 2
    assert system.store.claim(job.id, Phase.PREPARE, "w")
    assert system.store.claim(job.id, Phase.PREPARE, "w") is None


def test_several_dispatchers_send_each_message_once(system, user):
    for index in range(2):
        _url(system.store, user, str(index))
    _in_parallel(lambda _i: system.dispatcher.publish_due())
    system.dispatch()
    assert len(system.redis) == len({message.job_id for message in system.redis}) == 2


def test_a_message_lost_in_redis_is_sent_again(system, user):
    job = _url(system.store, user)[0].job
    system.dispatch().clear()  # Redis lost its memory
    assert system.store.recover().resent == 0
    system.skip(LOST_MESSAGE_SECONDS + 1)
    assert system.store.recover().resent == 1
    assert [message.job_id for message in system.dispatch()] == [job.id]


def test_one_user_cannot_fill_the_queue(system, limits):
    limits(max_running_jobs_per_user=2, max_active_jobs_per_user=50)
    greedy, modest = uuid.uuid4(), uuid.uuid4()
    for index in range(10):
        _url(system.store, greedy, str(index))
    _url(system.store, modest)
    owners = [system.store.get_job(None, m.job_id).user_id for m in system.dispatch()]
    assert sorted(map(str, owners)) == sorted(map(str, [greedy, greedy, modest]))
    # A finished job makes room for that user's next one.
    first = next(m for m, owner in zip(system.redis, owners, strict=True) if owner == greedy)
    run = system.store.claim(first.job_id, Phase.PREPARE, "w")
    system.store.fail(run, ERROR)
    assert len(system.dispatch()) == 4


def test_an_idle_system_leaves_the_database_alone(system, user):
    assert system.store.seconds_until_work() is None
    job = _url(system.store, user)[0].job
    assert system.store.seconds_until_work() <= 0
    system.dispatch()
    assert system.store.seconds_until_work() == 15
    system.store.cancel(user, job.id)
    system.settle()
    assert system.store.seconds_until_work() is None
    assert system.dispatcher.step() == system.server.dispatch_idle_seconds


# ── Cancelling, retrying, deleting ────────────────────────────────────────────


@pytest.mark.parametrize("running", [False, True])
def test_cancelling(system, user, running):
    job = _url(system.store, user)[0].job
    run = _claim(system, job) if running else None
    for _ in range(2):
        assert system.store.cancel(user, job.id).status == Status.CANCELLED
    if run:
        assert not system.store.heartbeat(run)
    assert system.store.claim(job.id, Phase.PREPARE, "w") is None


def test_manual_retries_are_limited_and_audited(system, user):
    job = _url(system.store, user)[0].job
    for _ in range(MAX_USER_RETRIES):
        system.store.fail(_claim(system, job), ERROR)
        assert system.store.retry(user, job.id, f"user:{user}").status == Status.PENDING
        assert system.store.retry(user, job.id, f"user:{user}").status == Status.PENDING
    system.store.fail(_claim(system, job), ERROR)
    with pytest.raises(LimitError):
        system.store.retry(user, job.id, f"user:{user}")
    admin = uuid.uuid4()
    system.store.retry(None, job.id, f"admin:{admin}")
    events = [e for e in system.store.events(job.id) if e.action == "manual_retry"]
    assert len(events) == MAX_USER_RETRIES + 1
    assert (events[-1].actor, events[-1].detail) == (f"admin:{admin}", {"from": "FAILED"})


def test_finished_jobs_can_be_neither_cancelled_nor_retried(system, user):
    job = _url(system.store, user)[0].job
    system.store.complete(_claim(system, job), 1, [], None)
    for action in (
        lambda: system.store.cancel(user, job.id),
        lambda: system.store.retry(user, job.id, "user"),
    ):
        with pytest.raises(ConflictError):
            action()


def test_other_users_see_nothing(system, user):
    item = _url(system.store, user)[0]
    other, store = uuid.uuid4(), system.store
    for action in (
        lambda: store.get_job(other, item.job.id),
        lambda: store.get_document(other, item.document.id),
        lambda: store.cancel(other, item.job.id),
        lambda: store.retry(other, item.job.id, "x"),
        lambda: store.delete_documents(other, "c", item.document.id),
        lambda: _url(store, other, "new", document_id=item.document.id),
    ):
        with pytest.raises(NotFoundError):
            action()
    assert store.list(other) == [] and store.searchable(other) == {}
    assert store.delete_documents(other, "c") == 0


def test_a_job_cannot_belong_to_someone_elses_document(system, user):
    item = _url(system.store, user)[0]
    with pytest.raises(IntegrityError), system.sessions.begin() as db:
        db.execute(
            text("UPDATE ingestion_jobs SET user_id = gen_random_uuid() WHERE id = :id"),
            {"id": item.job.id},
        )


def test_an_idle_connection_is_checked_and_replaced(sessions, monkeypatch):
    from backend import db as database

    engine = database.make_engine(
        sessions.kw["bind"].url.render_as_string(hide_password=False)
    )
    pings = []
    ping = engine.dialect.do_ping
    monkeypatch.setattr(engine.dialect, "do_ping", lambda c: pings.append(1) or ping(c))
    try:
        with engine.connect() as connection:
            first = connection.scalar(text("SELECT pg_backend_pid()"))
        with engine.connect() as connection:  # just used: no extra round trip
            assert connection.scalar(text("SELECT pg_backend_pid()")) == first
        assert pings == []

        with sessions() as other:  # the server hangs up while the connection is idle
            other.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": first})
        monkeypatch.setattr(database, "CHECK_IDLE_SECONDS", 0)
        with engine.connect() as connection:
            assert connection.scalar(text("SELECT pg_backend_pid()")) != first
        assert pings == [1]
    finally:
        engine.dispose()


def test_a_heartbeat_takes_one_round_trip(system, user):
    from sqlalchemy import event

    job = _url(system.store, user)[0].job
    run = _claim(system, job)
    engine, statements = system.sessions.kw["bind"], []

    def note(connection, *_):
        isolation = connection.get_execution_options().get("isolation_level")
        statements.append(isolation)

    event.listen(engine, "before_cursor_execute", note)
    try:
        assert system.store.heartbeat(run)
    finally:
        event.remove(engine, "before_cursor_execute", note)
    assert statements == ["AUTOCOMMIT"]  # one statement, no BEGIN or COMMIT
