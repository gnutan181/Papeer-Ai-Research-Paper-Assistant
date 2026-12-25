# Background jobs: audit, design and trade-offs

Audience: engineers working on document ingestion. For operating it, see
[RUNBOOK.md](RUNBOOK.md).

## Audit of the previous version

| # | Gap | Consequence |
|---|---|---|
| 1 | No outbox; a failed publish waited for a sweep | Jobs delayed by up to 10 minutes |
| 2 | Job state was stored on the document, without versions or stages | No cancel, replace, progress or history |
| 3 | A retry parsed and scanned the whole document again | Wasted CPU and provider quota |
| 4 | Unknown errors were retried blindly; `Retry-After` was lost | Retry storms during an outage |
| 5 | Recovery ran in the worker queue | A long PDF blocked recovery |
| 6 | A web page answering 503 was indexed as the article | Wrong answers |
| 7 | Web and ArXiv downloads had no size limit | Memory exhaustion |
| 8 | The Groq rate limit was counted per process | API and worker exceeded it together |
| 9 | A crash between file upload and commit left a file behind | Storage leak |
| 10 | Tracebacks could contain document text | Sensitive text in logs |

## Design

```mermaid
flowchart LR
  API -- "1 file" --> F[(R2)]
  API -- "2 one transaction: document, job, outbox" --> DB[(PostgreSQL)]
  D[Dispatcher] -- "reads outbox, recovers jobs" --> DB
  D -- publishes --> R[(Redis)]
  R -- cpu queue --> P["prepare: text chunked by headings, then ruled tables"]
  R -- vision queue --> V["vision: crop each chart and image, a vision model describes it"]
  R -- ocr queue --> O["ocr: Docling on scanned pages and hard tables"]
  R -- io queue --> I["publish: count the stored chunks, complete"]
  P & V & O -- checkpoints --> F
  P & V & O -- "embed while scanning, then store" --> Q[(Qdrant)]
  P & V & O & I -- "lease, progress, parts, result" --> DB
```

**PostgreSQL is the only source of truth.** A Celery message says "look at job
X, phase Y". It may be lost, late or repeated.

| Concern | Mechanism |
|---|---|
| Publishing reliably | The job and its `outbox` row commit together. The dispatcher publishes and then marks the row. A crash in between publishes twice, which is harmless |
| Duplicate messages | One conditional `UPDATE` moves `QUEUED` to `PROCESSING`; only one caller succeeds |
| Stale workers | Each run gets a `lease_token`. Every write, and the final commit, requires that token, an unexpired lease, the latest version and a live document |
| Duplicate chunks | Point ids are UUID5 of user, document version and chunk number; upserts overwrite |
| Partly indexed documents | Questions search only `documents.active_version`. A first version becomes active once its first page batch is stored, so questions can start while later pages are processed; if its job then fails or is cancelled, it stops being active. A new version of a document becomes active only in the final transaction, after the stored points are counted, so the old version answers until then |
| Duplicate requests | `Idempotency-Key` header, plus a unique index on user and content hash |
| Wasted work | Chunks, embeddings and scan verdicts are saved as versioned artifacts and reused |
| One user taking all workers | The dispatcher keeps at most `MAX_RUNNING_JOBS_PER_USER` of a user's jobs in Redis |
| Overload | New documents get 503 with `Retry-After` above `MAX_QUEUE_DEPTH` |
| Provider outage | A shared pause in Redis stops new calls to that provider; waiting does not use up attempts |

### States

```mermaid
stateDiagram-v2
  [*] --> PENDING
  PENDING --> QUEUED: published
  RETRYING --> QUEUED: delay over
  QUEUED --> PROCESSING: claimed
  PROCESSING --> QUEUED: next phase
  PROCESSING --> RETRYING: transient error or crash
  PROCESSING --> COMPLETED
  PROCESSING --> FAILED: permanent error
  PROCESSING --> DEAD_LETTERED: attempts or time used up
  PENDING --> CANCELLED
  QUEUED --> CANCELLED
  RETRYING --> CANCELLED
  PROCESSING --> CANCELLED
  FAILED --> PENDING: manual retry
  DEAD_LETTERED --> PENDING: manual retry
  CANCELLED --> PENDING: manual retry
```

The allowed transitions are listed once, in `backend/db.py`, and enforced by a
database trigger, so no code path can skip them.

Two small steps are not shown: a waiting job past its deadline goes from
`QUEUED` to `DEAD_LETTERED`, and one released by a stopping worker goes through
`RETRYING` without using up an attempt.

### What progress means

`stage` is the step being done. `progress` counts real units inside that step
(chunks embedded, pages scanned, chunks indexed) and is `null` where a step has
no countable units, such as PDF parsing. No overall percentage is invented.

## Breaking changes

- `/api/*` needs a Supabase access token. Anonymous sessions are gone.
- `POST /api/documents` replaces `POST /api/documents/files` and returns
  `document_id` and `job_id`.
- Running Papeer needs PostgreSQL, Redis, a worker and the dispatcher.
- Celery beat is replaced by `python -m backend.dispatcher`.

## Trade-offs

- **Dispatcher process instead of Celery beat.** Recovery must not wait behind
  the jobs it recovers. It costs one small extra process. Several may run; a
  database lock lets one work at a time.
- **Fast first, heavy after.** `prepare` reads every page with a text layer
  with PyMuPDF (milliseconds a page), chunks it by headings and publishes it,
  so questions work within seconds; then it finds ruled tables (about 0.1 s a
  page) and publishes one chunk per table, with its header. `vision` crops
  each chart and image (logos and icons are filtered by size) and has a
  vision model describe it. `ocr` runs Docling on pages without a text layer
  and on captioned tables PyMuPDF cannot read (rows without rules), about
  half a minute a page. Each has a queue of its own, so text uploads never
  wait behind them. A phase runs only when it has work; `publish` checks and
  completes.
- **Every chunk says what and where.** `content_type` (text, table, chart or
  image), `page_number` and `bbox` are stored with it: answers cite it, and
  the PDF beside the answer opens at the cited page with the passage
  highlighted, and the chunk list opens the PDF with every chunk highlighted
  and numbered (`/api/documents/{id}/versions/{v}/highlighted`). The marks
  are PDF annotations, so the browser's own viewer draws them.
- **What each page waits for.** The job's `parts` lists, per page, the work
  left ("text", "scan", "tables", one "figure" each) and what is ready, so the
  list can say "Text ready · 2 tables · 3 figures still processing".
- **A vision model that stays down does not fail a document.** Figures are
  retried while the model is busy; on the last attempt they are skipped with
  a warning, and the text, tables and captions stay searchable.
- **Page batches.** Each phase publishes 8 pages at a time: their chunks are
  embedded while the safety scan checks those pages, then both are stored.
  The checkpoint `indexed.json` records the stored pages, so a retry starts
  at the next batch. The scan runs in-process (`PROMPT_GUARD_BACKEND=local`,
  the default), so no request quota slows it.
- **Wake-ups through Redis, not constant polling.** With nothing to do, the
  dispatcher leaves PostgreSQL alone for `DISPATCH_IDLE_SECONDS`, so Neon can
  suspend and cost nothing. If a wake-up is lost, a new job can wait that long.
- **Cancelling does not interrupt a step.** The job is cancelled at once, but a
  worker inside Docling notices only when it finishes parsing. Its results are
  thrown away.
- **Guard scans share the Groq quota with chat.** During a large upload on the
  free tier, questions can wait behind a few scans. `PROMPT_GUARD_BACKEND=local`
  removes this.
- **Metrics come from PostgreSQL and Redis.** They stay correct across process
  restarts and any number of workers, at the cost of a few queries per scrape.
