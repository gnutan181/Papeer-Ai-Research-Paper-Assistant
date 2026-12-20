"""Prometheus metrics, computed from PostgreSQL and Redis on each scrape.

Counting in memory would be wrong here: workers run in several processes that
are recycled often. "_24h" values cover the last 24 hours.
"""

from __future__ import annotations

import json
import logging
import os

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from backend import providers
from backend.db import Status

logger = logging.getLogger(__name__)

_JOBS = text("""
SELECT status, phase, count(*) AS jobs,
       extract(epoch FROM now() - min(coalesce(queued_at, created_at))) AS oldest
FROM ingestion_jobs WHERE status IN ('PENDING', 'QUEUED', 'PROCESSING', 'RETRYING')
GROUP BY status, phase
""")
_FINISHED = text("""
SELECT status, count(*) AS jobs,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM completed_at - created_at))
         AS p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM completed_at - created_at))
         AS p95
FROM ingestion_jobs WHERE completed_at > now() - interval '24 hours' GROUP BY status
""")
_STAGES = text("""
SELECT stage, count(*) AS runs,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY duration_ms) / 1000.0 AS p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms) / 1000.0 AS p95
FROM job_events WHERE action = 'stage' AND created_at > now() - interval '24 hours'
GROUP BY stage
""")
_RETRIES = text("""
SELECT coalesce(stage, 'none') AS stage, coalesce(error_code, 'none') AS code, count(*) AS retries
FROM job_events WHERE action = 'retry' AND created_at > now() - interval '24 hours'
GROUP BY 1, 2
""")
_TOTALS = text("""
SELECT (SELECT count(*) FROM ingestion_jobs WHERE status = 'DEAD_LETTERED') AS dead,
       (SELECT count(*) FROM ingestion_jobs
         WHERE status = 'PROCESSING' AND lease_expires_at < now()) AS stale,
       (SELECT count(*) FROM outbox WHERE published_at IS NULL AND available_at <= now()) AS unsent,
       (SELECT count(*) FROM stored_files WHERE job_id IS NULL) AS unlinked
""")


class _Page:
    def __init__(self) -> None:
        self._metrics: dict[str, list[str]] = {}  # all samples of a name together

    def add(self, name: str, help_text: str, value: object, **labels: object) -> None:
        name = f"papeer_{name}"
        lines = self._metrics.setdefault(
            name, [f"# HELP {name} {help_text}", f"# TYPE {name} gauge"]
        )
        pairs = ",".join(f"{key}={json.dumps(str(label))}" for key, label in labels.items())
        lines.append(f"{name}{f'{{{pairs}}}' if pairs else ''} {float(value or 0)}")

    def __str__(self) -> str:
        return "".join(f"{line}\n" for lines in self._metrics.values() for line in lines)


def render(sessions: sessionmaker[Session]) -> str:
    page = _Page()
    with sessions() as db:
        processing = _job_metrics(page, db)
        totals = db.execute(_TOTALS).one()
    page.add("jobs_dead_lettered", "Jobs waiting for a manual decision", totals.dead)
    page.add("jobs_stale", "Running jobs whose worker went silent", totals.stale)
    page.add("outbox_unsent", "Messages due but not sent", totals.unsent)
    page.add("files_unlinked", "Files without a document yet", totals.unlinked)
    try:
        _redis_metrics(page, processing)
        page.add("redis_up", "Whether Redis answered", 1)
    except Exception as exc:  # noqa: BLE001 - the database metrics still matter
        logger.warning("Redis metrics unavailable (%s)", type(exc).__name__)
        page.add("redis_up", "Whether Redis answered", 0)
    return str(page)


def _job_metrics(page: _Page, db: Session) -> int:
    processing = 0
    for row in db.execute(_JOBS):
        if row.status == Status.PROCESSING:
            processing += row.jobs
        labels = {"status": row.status, "phase": row.phase}
        page.add("jobs", "Unfinished jobs", row.jobs, **labels)
        page.add("oldest_job_age_seconds", "Time since the oldest was queued", row.oldest, **labels)
    finished = {row.status: row for row in db.execute(_FINISHED)}
    for status, row in finished.items():
        page.add("jobs_finished_24h", "Finished jobs", row.jobs, status=status)
        for quantile, value in (("0.5", row.p50), ("0.95", row.p95)):
            page.add(
                "job_duration_seconds_24h", "From submission to the end", value,
                status=status, quantile=quantile,
            )
    ended = [row.jobs for status, row in finished.items() if status != Status.CANCELLED]
    if ended:
        good = finished.get(Status.COMPLETED)
        ratio = (good.jobs if good else 0) / sum(ended)
        page.add("job_success_ratio_24h", "Completed share of finished jobs", ratio)
    for row in db.execute(_STAGES):
        for quantile, value in (("0.5", row.p50), ("0.95", row.p95)):
            page.add(
                "stage_duration_seconds_24h", "Duration of a stage", value,
                stage=row.stage, quantile=quantile,
            )
    for row in db.execute(_RETRIES):
        page.add(
            "job_retries_24h", "Automatic retries", row.retries,
            stage=row.stage, error_code=row.code,
        )
    return processing


def _redis_metrics(page: _Page, processing: int) -> None:
    client = providers.get_redis()
    for queue in ("cpu", "io"):
        page.add("queue_depth", "Messages in Redis", client.llen(queue), queue=queue)
    slots = providers.worker_slots()
    page.add("worker_slots", "Jobs that can run at the same time", slots)
    if slots:
        page.add("worker_utilization_ratio", "Running jobs per slot", processing / slots)
    for name in ("groq", "qdrant", "storage"):
        page.add(
            "provider_paused_seconds", "Time left of a pause after errors",
            providers.paused_for(name), provider=name,
        )
    usage = providers.usage_today()
    for (provider, model, kind), amount in sorted(usage.items()):
        page.add(
            "provider_usage_today", "Calls, tokens and 429 answers", amount,
            provider=provider, model=model, kind=kind,
        )
    for model, cost in _costs(usage).items():
        page.add("provider_cost_usd_today", "Estimated from MODEL_PRICES", cost, model=model)


def _costs(usage: dict[tuple[str, str, str], int]) -> dict[str, float]:
    """MODEL_PRICES={"<model>": [USD per million input, per million output]}."""
    try:
        prices = json.loads(os.getenv("MODEL_PRICES") or "{}")
        costs: dict[str, float] = {}
        for (_provider, model, kind), amount in usage.items():
            if model in prices and kind in ("input_tokens", "output_tokens"):
                price = float(prices[model][kind == "output_tokens"])
                costs[model] = costs.get(model, 0) + amount * price / 1_000_000
        return costs
    except (ValueError, TypeError, IndexError, KeyError):
        logger.warning("MODEL_PRICES is not valid")
        return {}
