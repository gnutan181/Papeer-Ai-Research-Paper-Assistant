"""Sends outbox messages to Redis and recovers interrupted jobs.

    python -m backend.dispatcher

It is separate from the Celery workers, so recovery never waits behind the
jobs it has to recover. Several may run; only one publishes at a time.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable

from backend import providers
from backend.config import ServerSettings, Settings
from backend.ingestion.pipeline import make_asset_store
from backend.jobs.store import JobStore, Message
from backend.observability import log_context

logger = logging.getLogger(__name__)
RECOVER_SECONDS = 15
CLEANUP_SECONDS = 60 * 60


class Dispatcher:
    def __init__(
        self,
        store: JobStore,
        server: ServerSettings,
        load_settings: Callable[[], Settings],
        publish: Callable[[Message], None],
    ) -> None:
        self._store, self._server = store, server
        self._load_settings, self._publish = load_settings, publish
        self._stopping = threading.Event()
        self._next_recovery = self._next_cleanup = 0.0

    def stop(self, *_signal: object) -> None:
        self._stopping.set()

    def run(self) -> None:
        logger.info("Dispatcher ready")
        failures = 0
        while not self._stopping.is_set():
            try:
                wait = self.step()
                failures = 0
            except Exception:
                failures += 1
                wait = min(60, 2**failures)
                logger.exception("Dispatcher step failed; trying again")
                self._stopping.wait(wait)
                continue
            self._sleep(wait)
        logger.info("Dispatcher stopped")

    def step(self) -> float:
        """Do all work that is due; returns how long to wait for more."""
        now = time.monotonic()
        if now >= self._next_recovery:
            self._next_recovery = now + RECOVER_SECONDS
            done = self._store.recover()
            if done.crashed or done.dead or done.resent or done.cleanups:
                logger.warning("Recovered interrupted work", extra=vars(done))
        if now >= self._next_cleanup:
            self._next_cleanup = now + CLEANUP_SECONDS
            self.clean_up()
        self.publish_due()
        wait = self._store.seconds_until_work()
        if wait is None:
            # Nothing unfinished: leave PostgreSQL alone, so Neon can suspend.
            return self._server.dispatch_idle_seconds
        return max(wait, 0.2)

    def publish_due(self) -> int:
        sent = 0
        while not self._stopping.is_set() and (messages := self._store.take_messages()):
            for message in messages:
                with log_context(
                    correlation_id=message.correlation_id,
                    job_id=str(message.job_id) if message.job_id else None,
                    document_id=str(message.document_id),
                ):
                    try:
                        self._publish(message)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Redis did not take a message (%s)", type(exc).__name__)
                        self._store.publish_failed(message.outbox_id)
                        continue
                    # A crash here sends it again, which is harmless.
                    self._store.mark_published(message.outbox_id)
                    sent += 1
        return sent

    def clean_up(self) -> None:
        """Hourly: orphaned files, old history and expired anonymous data."""
        from backend.services import cleanup_expired

        settings = self._load_settings()
        files = make_asset_store(settings)
        for key in self._store.orphan_files():
            if not self._store.take_orphan(key):
                continue
            try:
                files.delete(key)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Orphaned file not deleted (%s)", type(exc).__name__)
                self._store.give_back_orphan(key)
        self._store.prune()
        try:
            cleanup_expired(settings)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Expired anonymous data not deleted (%s)", type(exc).__name__)

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0 and not self._stopping.is_set():
            try:
                if providers.wait_for_wake(min(left, 2)):
                    return
            except Exception:  # noqa: BLE001 - Redis is down: look again soon
                self._stopping.wait(min(left, 5))
                return


def main() -> None:
    from backend import worker
    from backend.config import load_server_settings, load_settings
    from backend.observability import configure

    configure("dispatcher")
    dispatcher = Dispatcher(
        worker.get_store(), load_server_settings(), load_settings, worker.publish
    )
    signal.signal(signal.SIGTERM, dispatcher.stop)
    signal.signal(signal.SIGINT, dispatcher.stop)
    dispatcher.run()


if __name__ == "__main__":
    main()
