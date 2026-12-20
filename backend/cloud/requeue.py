"""Operator command: retry failed jobs after an outage has been fixed.

    python -m backend.cloud.requeue [error_code]

Moving messages out of the dead-letter queue is not enough, because PostgreSQL
has recorded those jobs as failed. This resets them; a running worker publishes
them again within about two minutes.
"""

from __future__ import annotations

import logging
import sys

from backend.cloud.db import make_engine, make_session_factory
from backend.cloud.logs import configure_logging
from backend.cloud.repository import ATTEMPTS_EXHAUSTED, Repository
from backend.cloud.settings import CloudSettings


def main() -> None:
    configure_logging("requeue")
    code = sys.argv[1] if len(sys.argv) > 1 else ATTEMPTS_EXHAUSTED
    rows = Repository(make_session_factory(make_engine(CloudSettings()))).requeue_failed(code)
    logging.getLogger(__name__).info("Requeued", extra={"error_code": code, "count": len(rows)})


if __name__ == "__main__":
    main()
