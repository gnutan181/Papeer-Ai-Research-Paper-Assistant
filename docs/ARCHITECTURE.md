# Papeer on AWS: architecture

The local app (`python main.py`) is anonymous and keeps everything in one
process. The cloud version adds signed-in users, durable storage, and a queue
between "a file was uploaded" and "the file is searchable", so slow parsing
never holds a web request open and no upload is lost when a task restarts.

```mermaid
flowchart LR
    B[Browser] -->|HTTPS| ALB[Application Load Balancer]
    B -->|sign-in, PKCE| COG[Cognito managed login]
    B -->|PUT file, pre-signed URL| S3[(S3 bucket\ndocuments/)]
    ALB -->|/api/*| API[ECS service: api]
    ALB -->|everything else| WEB[ECS service: web]
    API -->|verify JWT, JWKS| COG
    API --> PG[(RDS PostgreSQL)]
    API -->|SendMessage| SQS[[SQS ingestion queue]]
    SQS -->|5 receives| DLQ[[dead-letter queue]]
    SQS --> WK[ECS service: worker]
    WK --> PG
    WK -->|GetObject, DeleteObject| S3
    WK --> QD[(Qdrant Cloud)]
    API --> QD
    API & WK --> GROQ[Groq / Tavily APIs]
```

## Components

| Part | Code | Runs as |
|---|---|---|
| Web UI | `frontend/` (Next.js) | ECS service `web`, image from `frontend/Dockerfile` |
| API | `backend/cloud/app.py` (FastAPI) | ECS service `api`, `Dockerfile` target `api` |
| Worker | `backend/cloud/worker.py` | ECS service `worker`, `Dockerfile` target `worker` |
| Migrations | `backend/cloud/migrate.py`, `migrations/` | one-off ECS task from the api image, before each deploy |
| Requeue | `backend/cloud/requeue.py` | one-off task, run by an operator after an outage |

The load balancer sends `/api/*` straight to the API, so the browser, the web
UI and the API share one origin: no CORS on the API, and no secrets in the
browser beyond the user's own Cognito tokens.

## Sign-in

Cognito managed login with the authorization-code flow and PKCE
(`frontend/lib/auth.ts`). The app client is public (no secret). The browser
keeps the tokens in `sessionStorage` and sends the access token as a bearer
token. The API checks the signature against the pool's JWKS (RS256 only),
the issuer, expiry, `token_use=access` and `client_id`, and uses `sub` as the
user id (`backend/cloud/auth.py`). Every query is scoped by that user id.

`AUTH_MODE=dev` replaces all of this with an `X-Dev-User` header for local
work, and the settings refuse it unless `PAPEER_ENV=local`.

## Uploading a file

1. The browser hashes the file (SHA-256) and calls `POST /api/v1/documents`
   with its name, size and hash.
2. The API records the document and version as `PENDING_UPLOAD` and returns a
   pre-signed `PUT` URL. The size and checksum are part of the signature, so
   the URL accepts only those exact bytes, for 15 minutes.
3. The browser uploads straight to S3, then calls
   `POST /api/v1/documents/{id}/versions/{v}/complete`.
4. The API checks the object's size, marks the version `QUEUED` in PostgreSQL,
   commits, and only then sends the SQS message. If the send fails, the
   worker's sweep publishes it within about a minute.
5. The worker takes the message, claims the job in PostgreSQL with a lease,
   downloads and re-verifies the file, parses, embeds and indexes it in
   Qdrant, and marks the version `READY`. The web page polls the list and
   shows the status.

URLs and ArXiv papers skip steps 2 and 3.

Statuses: `PENDING_UPLOAD → QUEUED → PROCESSING → READY`, or `FAILED`, or
`CANCELLED` (document deleted or version replaced). Search only ever sees
`READY` versions of the user's own documents.

## Why jobs are safe to retry

SQS delivers at least once, so a message only says "look at this job".
PostgreSQL decides who runs it:

- **Claim with a lease.** One worker holds a job at a time. A heartbeat extends
  the lease and the message's visibility every 45 s. Before writing results
  the worker checks it still holds the lease.
- **Idempotent ids.** The ingestion id is derived from user, document and
  version, and each version is indexed under its own id, so a repeat run
  replaces rather than duplicates.
- **Failures.** A transient error releases the job with backoff (30 s doubling
  to 15 min). After 5 attempts, or a permanent error (bad file, too many pages,
  blocked content), the job is `FAILED` and the message goes to the DLQ.
- **Crashes and hangs.** A job whose lease expires is recovered by the sweep.
  A job running longer than 30 minutes counts as a failed attempt, and the
  worker process exits so ECS replaces it (a hung parser cannot be interrupted).
- **Deploys and scale-in.** The worker asks ECS for task protection while a job
  runs. On SIGTERM it stops taking jobs and lets the current one finish for up
  to 100 s; if it is still running, the worker releases it without counting an
  attempt, inside the 120 s Fargate allows before SIGKILL.
- **Sweeps** (every minute, on every worker, coordinated by row locks): recover
  stale leases, publish jobs whose message was lost, expire uploads that never
  arrived (24 h), and erase deleted documents from S3 and Qdrant.

## Data and access

- **PostgreSQL** holds `documents` and `ingestions`. Migrations run as the RDS
  master user; the API and worker connect as `papeer_app`, which can only
  read and write rows, using RDS IAM authentication (no stored password) and
  TLS with `sslmode=verify-full`.
- **S3** is private, with keys `documents/<user>/<document>/v<version>`. The API
  role can put and get under `documents/`; the worker can get and delete.
- **Secrets** (Groq, Tavily and Qdrant keys, the RDS master password) are in
  Secrets Manager and injected by ECS. Nothing secret is in an image or a task
  definition.
- **Qdrant** stores chunks tagged with the user and the document version, and
  every search filters on the user.

## Observability

- Logs are JSON lines on stdout (`backend/cloud/logs.py`), one access-log line
  per request with method, path (never the query string), status and duration.
  A correlation id from `X-Request-ID` or the ALB trace header follows a
  request into the queued job and the worker's logs.
- Metrics use the CloudWatch embedded metric format in the `Papeer` namespace,
  by `Environment` and `Service`: `ServerErrors`, `JobsSucceeded`,
  `JobSeconds`, `JobsRetried`, `JobsFailed`, `MaintenanceErrors`.
- Health: `/healthz` for the load balancer (does not touch the database, so a
  database outage does not cycle every task); `/readyz` checks the database.
  The worker touches a file the container health check watches.

## Deployment

No Terraform yet: the AWS resources are created once by hand (see
[RUNBOOK.md](RUNBOOK.md)), and `deploy/aws/deploy.py` ships new code to them:
build and push the images tagged with the commit, register the task
definitions, run migrations and stop if they fail, then roll the services.
Migrations must stay backward compatible with the previous release, because
old tasks keep running while new ones start.

## Not built yet

- Infrastructure as code for the resources in the runbook.
- A CI pipeline that runs `deploy.py` on merge.
- Alarms and a dashboard on the metrics above.
