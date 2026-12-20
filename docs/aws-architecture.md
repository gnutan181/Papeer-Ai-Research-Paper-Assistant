# Papeer on AWS — assessment, target architecture and plan

This document is the output of the inspection phase that precedes the AWS
platform work. It records what exists, what is reused, what is added, and why.

## 1. What exists today (inspected)

| Area | Current implementation |
| --- | --- |
| Backend framework | FastAPI (`backend/api.py`) + LangGraph RAG graph (`backend/rag_graph.py`) |
| Frontend | Next.js 15 (`frontend/`), proxies `/api/*` to FastAPI so the cookie stays same-origin |
| Identity | Anonymous UUID session in an httpOnly cookie; every Qdrant read/write is filtered by `session_id` |
| Database | **None.** All state lives in Qdrant payloads; upload jobs live in an in-process dict (`_upload_jobs`) |
| Ingestion | Synchronous in the API process: `asyncio.create_task` → `services.add_uploaded_file` → Docling/PyMuPDF parse → guardrail scan → BGE embeddings → Qdrant upsert |
| Object storage | Figure images in `LocalAssetStore` or Cloudflare R2 (`backend/ingestion/asset_store.py`); uploaded PDFs are never stored |
| Vector store | Qdrant Cloud, `papeer_chunks_v2` (text, 384‑d BGE) and `papeer_multimodal_v1` (named text + SigLIP vectors) |
| Retention | 24 h `expires_at` payload + hourly cleanup loop inside the API |
| Duplicate handling | `add_paper` skips when any point for `(session_id, document_id)` exists |
| Guardrails | NeMo Guardrails + Groq Prompt Guard / gpt-oss-safeguard, fail closed |
| Tests | 20 pytest modules, all offline (mocks), plus `ruff` |
| Deploy | None (no Dockerfile, no IaC) |

### Problems for a production cloud deployment

1. **Ingestion is coupled to the API process.** A multi-minute Docling parse
   blocks a worker thread; job state is lost on restart; horizontal scaling
   breaks job polling (job lives on one task only).
2. **Uploads stream through the API.** 20 MB bodies through ALB → API memory.
3. **No durable metadata / status.** No record of what a user owns or the
   state of a job.
4. **Not crash-safe.** `add_paper`'s "already exists" check means a crash
   after a partial upsert makes every retry skip the document forever.
5. **No authenticated identity**; documents are keyed by a browser cookie.
6. **Plain-text logs** with no correlation between API request and work.

### Reusable components (kept as-is or extended, not rewritten)

- `backend/ingestion/*` (validation, Docling parsing, element schema) — the
  worker calls the same pipeline.
- `backend/vector_store.add_paper` and `MultimodalStore.index` — extended with
  an optional retention argument; deterministic UUID5 point ids already make
  upserts retry-safe.
- `backend/guardrails.py` — upload scan runs in the worker unchanged.
- The whole RAG graph and `/api/chat`, `/api/btw`, `/api/transcribe` — they
  only need the *principal id* (Cognito `sub`) instead of the cookie session.
- `backend/ingestion/validators.py` — reused for upload request validation.

## 2. Target architecture

```mermaid
flowchart LR
  U[Browser] -->|HTTPS| ALB
  U -->|Hosted UI / OAuth2 PKCE| COG[Cognito User Pool]
  U -->|PUT pre-signed URL, TLS| S3[(S3 private bucket\nSSE, public access blocked)]

  subgraph VPC
    subgraph Public subnets
      ALB[Application Load Balancer\nHTTPS listener]
      NAT[NAT gateway]
    end
    subgraph Private app subnets
      WEB[ECS Fargate: web\nNext.js]
      API[ECS Fargate: api\nFastAPI]
      WRK[ECS Fargate: worker\nSQS consumer]
    end
    subgraph Private data subnets
      RDS[(RDS PostgreSQL\nencrypted, Multi-AZ in prod)]
    end
  end

  ALB -->|/api/*| API
  ALB -->|default| WEB
  API -->|JWT verify, JWKS| COG
  API -->|metadata + job row| RDS
  API -->|SendMessage| SQS[[SQS ingestion queue]]
  API -->|presign| S3
  SQS -->|maxReceiveCount| DLQ[[SQS DLQ]]
  WRK -->|ReceiveMessage / extend visibility| SQS
  WRK -->|GetObject| S3
  WRK -->|claim lease, status| RDS
  WRK -->|upsert vectors via NAT, TLS + API key| QD[(Qdrant Cloud)]
  API -->|search via NAT| QD
  API & WRK -->|via NAT| GROQ[Groq / Tavily APIs]
  API & WRK & WEB --> CW[CloudWatch Logs, metrics, alarms, dashboard]
  SM[Secrets Manager] -.->|injected at task start| API & WRK
  ECR[ECR] -.->|images| WEB & API & WRK
```

### Request flows

**Upload (new, `/api/v2/documents`)**

1. `POST /api/v2/documents` `{filename, content_type, size_bytes}` → API
   validates, inserts `documents` row (`status=awaiting_upload`, version 1),
   returns a 15‑minute pre-signed **PUT** URL for
   `users/{sub}/documents/{document_id}/v{version}/{filename}`.
2. Browser uploads directly to S3.
3. `POST /api/v2/documents/{id}/versions/{v}/complete` → API `HEAD`s the
   object (exists, size ≤ limit), then in **one transaction** inserts the
   `ingestion_jobs` row (unique on `document_id, owner_id, version`) and marks
   the document `queued`. Then it publishes `{ingestion_id, document_id,
   owner_id, version}` to SQS. Calling `complete` twice returns the same
   ingestion id and re-publishes only if the job is still `queued`
   (covers a crash between commit and publish).
4. Worker receives → **claims** the job with a conditional `UPDATE … WHERE
   status IN ('queued','retrying') OR (status='processing' AND lease_expires_at < now())`
   → downloads → parses → purges any partial vectors of this version →
   embeds/upserts (deterministic ids) → marks `succeeded` → deletes message.
5. Client polls `GET /api/v2/documents/{id}`.

**Chat**: unchanged graph; the Qdrant filter value becomes the Cognito `sub`.

### Why these choices (trade-offs)

| Decision | Alternative | Reason |
| --- | --- | --- |
| Two backend services from **one image** (`api`, `worker` targets) | Separate codebases | Same domain code and ML deps; no extra microservice. Images differ only by entrypoint. |
| Web (Next.js) as a third small ECS service behind the same ALB | S3 + CloudFront static | App uses server rewrites; keeps one origin, cookies/CORS simple. |
| Postgres lease (`lease_owner`, `lease_expires_at`) + SQS visibility | SQS FIFO dedup only | FIFO dedup window is 5 min and doesn't protect against two workers after a visibility timeout; the DB row is the single source of truth. |
| Purge-then-upsert per version | Check-exists-then-skip (old) | Old approach is not crash-safe. Deterministic ids + purge makes reprocessing exact. |
| Separate Qdrant document key per version (`{document_id}:v{n}`) | Overwrite in place | Old version remains searchable until the new one succeeds; then it is removed. |
| JWT verification in the API (JWKS cached) | ALB Cognito authenticate action | ALB auth action is cookie-based for browsers and harder to use for API clients; in-app verification also gives `sub` for authorization. |
| NAT gateway (1 in dev, 1 per AZ in prod) | VPC endpoints only | Qdrant Cloud, Groq and Tavily are on the internet. S3/SQS/Secrets/ECR/Logs get VPC endpoints to cut NAT cost and keep AWS traffic private. |
| Least-privilege DB user created by a one-off migration task | Terraform `postgresql` provider | RDS is in private subnets; Terraform runners usually can't reach it. |

## 3. Data model (PostgreSQL)

```
documents(id uuid pk, owner_id text, title text, filename text,
          content_type text, size_bytes bigint, current_version int,
          status text, created_at, updated_at, deleted_at)
  index (owner_id, created_at desc)

document_versions(document_id fk, version int, s3_key text, sha256 text null,
                  size_bytes bigint, created_at,  pk(document_id, version))

ingestion_jobs(id uuid pk  -- the ingestion identifier
               document_id fk, owner_id text, version int,
               status text check in (queued, processing, retrying,
                                     succeeded, failed, superseded),
               attempts int, lease_owner text null, lease_expires_at timestamptz null,
               last_error text null, created_at, updated_at, completed_at,
               unique (document_id, owner_id, version))
```

State machine (every transition is a single conditional `UPDATE … RETURNING`):

```
queued ──claim──▶ processing ──ok──▶ succeeded
   ▲                 │  │
   │      transient  │  └─permanent / max attempts─▶ failed
   └──── retrying ◀──┘
processing (lease expired: crash) ──claim by another worker──▶ processing
queued/retrying/processing ──newer version succeeded──▶ superseded
```

## 4. Missing components (to be built)

Application: Postgres layer + Alembic migrations; S3 presign/download adapter;
SQS publisher/consumer; Cognito JWT verifier; `/api/v2/documents` router;
worker process with heartbeat, graceful shutdown, backoff; JSON logging with
correlation ids; centralized exception handlers; retention-aware indexing;
Dockerfiles; docker-compose (Postgres, LocalStack S3/SQS, Qdrant); frontend
Cognito login + direct-to-S3 upload.

Infrastructure (Terraform): VPC, subnets, IGW, NAT, endpoints, SGs, ECR,
S3, SQS + DLQ, RDS, Cognito, IAM (execution vs task roles), ECS cluster +
3 services, ALB + target groups + listeners, Secrets Manager, CloudWatch
logs/alarms/dashboard, auto scaling (CPU, memory, queue depth); `dev` and
`prod` environments; build/push and deploy scripts.

## 5. Security risks and mitigations

| Risk | Mitigation |
| --- | --- |
| IDOR on documents | Every query includes `owner_id = :sub`; another user's id returns 404, never 403 |
| Pre-signed URL abuse (huge or wrong file) | Short expiry (15 min), key bound to owner/document/version, `Content-Type` signed, size re-checked with `HEAD` before queuing and again by worker validation (magic bytes) |
| Public bucket exposure | Block Public Access (all four), bucket policy denies non-TLS, SSE, ownership enforced, no ACLs |
| Leaked secrets | Secrets Manager only, injected via ECS `secrets`; execution role can read only those ARNs; nothing in images or tfvars |
| Over-privileged tasks | Separate roles: execution role (pull image, write logs, read secrets) vs task roles (API: presign put/head on prefix, SendMessage; worker: GetObject, Receive/Delete/ChangeVisibility) |
| DB privilege | App user has DML on app tables only; migrations use the master secret in a one-off task |
| JWT forgery / confusion | RS256 only, JWKS from the pool's issuer, `iss`, `exp`, `token_use=access`, `client_id` checked |
| Prompt injection in documents | Existing upload guardrail runs in the worker; permanent failure if every page is flagged |
| SSRF | Existing validators unchanged |
| Qdrant key exposure | Secret only; TLS only (`QDRANT_URL` must be https outside local) |
| Poison messages | `maxReceiveCount` → DLQ + alarm; permanent errors are marked `failed` without retrying |

## 6. Failure scenarios

| Scenario | Behaviour |
| --- | --- |
| Worker crashes mid-job | Message reappears after visibility timeout; lease has expired; another worker reclaims; vectors for the version are purged and rewritten |
| Same message delivered twice concurrently | Only one conditional `UPDATE` wins the claim; the loser leaves the message (it'll be deleted by the winner or reappear) |
| Message for already `succeeded` job | Worker deletes the message without work |
| API crashes after commit, before publish | Job stays `queued`; `complete` is retryable and re-publishes; a reconciler re-publishes `queued` jobs older than N minutes |
| Qdrant / Groq transient error | Job → `retrying`; message visibility set to exponential backoff (30 s · 2^n, max 15 min) |
| Exceeds max attempts | Job `failed`; SQS moves message to DLQ; CloudWatch alarm |
| Deploy / scale-in (SIGTERM) | Worker stops receiving, finishes the current job within `stopTimeout` (120 s); if it can't, it releases the lease and sets visibility 0 so another task resumes promptly |
| RDS failover | Pool `pre_ping` + retry on the next message |

## 7. Implementation phases

1. **Foundations** — JSON logging + correlation ids, centralized errors,
   platform settings. *(no behaviour change)*
2. **Persistence** — SQLAlchemy models, repository with transactional state
   transitions, Alembic migrations, tests (SQLite for unit, Postgres in CI/compose).
3. **AWS adapters** — S3 presigner/downloader, SQS publisher/consumer (boto3,
   tested with `botocore.stub.Stubber`).
4. **Auth** — Cognito JWT verification; `principal` dependency
   (`AUTH_MODE=cognito|anonymous`, anonymous kept for local dev).
5. **API v2 documents router** — create/complete/list/get/delete.
6. **Worker** — claim/heartbeat/process/backoff/shutdown; retention-aware,
   purge-then-upsert indexing.
7. **Containers** — Dockerfile (api/worker targets), web Dockerfile, compose.
8. **Terraform** — modules + dev/prod environments, validated with
   `terraform validate`.
9. **Scripts & frontend** — build/push, migrate, deploy; frontend Cognito +
   direct upload.
10. **Docs / runbook** — manual steps, verification checklist.
