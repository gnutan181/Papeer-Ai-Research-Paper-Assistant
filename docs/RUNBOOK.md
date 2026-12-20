# Papeer on AWS: runbook

How to run the stack locally, set AWS up once, deploy, and handle the usual
problems. [ARCHITECTURE.md](ARCHITECTURE.md) explains the design and
[ENVIRONMENT.md](ENVIRONMENT.md) every setting.

## Run everything locally

```bash
cp .env.example .env          # then set GROQ_API_KEY and TAVILY_API_KEY
docker compose up --build
```

Open http://localhost:3000. Sign-in is `AUTH_MODE=dev`: type any name, and
each name sees only its own documents. Compose starts PostgreSQL, Qdrant,
SeaweedFS (S3) and ElasticMQ (SQS), runs the migrations, then the API (port
8000), the worker and the web UI. The first upload is slow while the worker
downloads its models into the `models` volume.

Tests against the same services:

```bash
docker compose up -d --wait postgres qdrant s3 sqs
PAPEER_REQUIRE_SERVICES=1 uv run pytest tests/cloud
```

The other tests need placeholder provider keys and no `.env` in the folder
(three guardrail tests fail when `.env` turns guardrails on):

```bash
GROQ_API_KEY=x TAVILY_API_KEY=x QDRANT_API_KEY=x QDRANT_URL=https://q.example.test \
  uv run pytest tests --ignore=tests/cloud
```

## One-time AWS setup

There is no Terraform yet, so create these once, in the console or with the
AWS CLI. The names match `deploy/aws/config.example.env`; copy it to
`deploy/aws/<env>.env` and fill in what you create.

1. **Network.** A VPC with public subnets for the load balancer and private
   subnets for the tasks and the database, with a NAT gateway (the tasks call
   Groq, Tavily, Qdrant Cloud and, without baked models, Hugging Face).
   Gateway endpoints for S3, and interface endpoints for SQS, ECR, Secrets
   Manager and CloudWatch Logs, cut NAT traffic but are optional.
2. **Security groups.** Load balancer: 443 from the internet. Tasks: 8000 and
   3000 from the load balancer only. Database: 5432 from the task and migrate
   security groups only.
3. **RDS PostgreSQL 17**, private, with "Manage master credentials in Secrets
   Manager" and IAM database authentication turned on. Note its endpoint and
   resource id (`db-...`).
4. **S3 bucket**, private: Block Public Access on, default encryption, versioning
   off. Set its CORS from `deploy/aws/s3-cors.json` with your web origin.
   Optional backstop: a lifecycle rule that aborts incomplete multipart uploads.
5. **SQS**: a dead-letter queue `<queue>-dlq`, then the main queue with the
   attributes in `deploy/aws/sqs-redrive.json` (visibility 180 s, long polling,
   5 receives before the DLQ). Keep `maxReceiveCount` equal to
   `SQS_MAX_RECEIVE_COUNT`.
6. **Cognito user pool** with managed login and a domain. App client: public
   (no client secret), authorization-code grant, scopes `openid email`,
   callback URL and sign-out URL both `https://<your web host>/`.
7. **Secrets Manager**: one secret with JSON keys `GROQ_API_KEY`,
   `TAVILY_API_KEY`, `QDRANT_API_KEY`. The RDS master secret already exists.
8. **IAM roles** from `deploy/aws/iam/` (see its README): an execution role,
   and task roles for api, worker, migrate and web.
9. **CloudWatch Logs** group, e.g. `/papeer/staging`, with a retention period.
10. **ECR repositories** `papeer-api`, `papeer-worker`, `papeer-web`, with
    immutable tags and scan on push.
11. **ECS cluster** (Fargate) and an **Application Load Balancer** with an HTTPS
    listener (ACM certificate) and two target groups: api (port 8000, health
    check `/healthz`) and web (port 3000, health check `/`). Listener rules:
    `/api/*` to api, everything else to web. Set the idle timeout to at least
    600 s, because a grounded answer can take minutes.
12. **First deploy**, then the **ECS services**: run `deploy.py push` and
    `deploy.py render`, register the rendered task definitions, and create the
    three services from them (api and web behind their target groups, worker
    with no load balancer), with deployment circuit breaker and rollback on.
    From then on `deploy.py deploy` updates them. Worker scaling: a target
    tracking policy on the queue's `ApproximateNumberOfMessagesVisible`.

## Deploy a new version

From a clean checkout of the commit to ship, with AWS credentials and Docker:

```bash
python deploy/aws/deploy.py push   --config deploy/aws/staging.env
python deploy/aws/deploy.py deploy --config deploy/aws/staging.env --tag <tag printed by push>
```

`deploy` checks the images exist, registers the task definitions, runs the
migrations and stops if they fail (the services keep the old version), then
updates the services and waits until they are stable. Add `--dry-run` to see
the steps without calling AWS, or use `render` to inspect the task definitions.

Migrations must work with the release that is already running: add columns as
nullable or with defaults, and drop anything only in a later release.

### Roll back

Deploy the previous tag: `deploy.py deploy --config ... --tag <previous tag>
--skip-migrate`. Skip the migration only if the newer release's migration is
backward compatible, which the rule above should guarantee. Alembic downgrades
are not run automatically; if one is needed, run the migrate task by hand
with `alembic downgrade <revision>` as its command.

## When something goes wrong

Find the request in CloudWatch Logs Insights by its id (shown to the user in
error responses as `request_id`, and returned in the `X-Request-ID` header):

```
fields @timestamp, service, level, message, ingestion_id, exception
| filter correlation_id = "<request id>"
| sort @timestamp asc
```

### Documents stay "Queued"

- Is the worker service running and healthy? Check its desired and running
  count and the `worker/` log streams.
- Is the queue receiving? `ApproximateNumberOfMessagesVisible` grows if
  workers are down or too few. Scale the worker service up.
- A message that was never sent is re-published by the worker's sweep within
  about a minute; look for `Maintenance` lines with `sweep: published`.

### Documents fail

The list shows the reason. In the logs, `Job rejected` with a `reason` is a
permanent problem with the file (damaged, password-protected, too many pages,
blocked content, nothing to read); the user can fix the file and upload again.
`Job attempt failed` with a traceback is a retryable error; after 5 attempts
the job fails with `attempts_exhausted` and its message is in the DLQ.

### After an outage (Groq, Qdrant, the database)

Fix the cause, then requeue the jobs that ran out of attempts. Run a one-off
task from the migrate task definition with the command overridden to
`python -m backend.cloud.requeue` (it requeues `attempts_exhausted` jobs; pass
another error code as an argument for others). A running worker publishes them
again within about two minutes. Then purge the DLQ: its messages are only a
record, PostgreSQL decides what runs.

### The API returns 503 or the load balancer shows unhealthy targets

- `/healthz` failing: the task is not starting. Check the `api/` logs for a
  settings error (the message names the missing variable) or a failing secret
  reference in the ECS service events.
- `/readyz` returning `database unavailable`: check RDS status, the security
  group, and that the task role can `rds-db:connect` as `papeer_app`.
- Sign-in errors (`Sign-in is temporarily unavailable`): the API cannot fetch
  the Cognito JWKS; check the NAT gateway.

### Uploads fail in the browser

The browser console shows a CORS error on the S3 `PUT`: the bucket's CORS rule
must list the exact web origin and allow the `x-amz-checksum-sha256` header.
A 403 from S3 means the URL expired (15 minutes) or the file changed after it
was hashed; uploading again creates a new URL.

### A worker deployment never finishes

ECS waits for in-flight jobs: a worker that is processing has task protection
for up to the job timeout, then finishes or releases the job on SIGTERM. Long
PDFs can make this take several minutes; this is expected.

## Routine tasks

- **Rotate provider keys**: update the app secret in Secrets Manager, then force
  a new deployment of the api and worker services (tasks read secrets at start).
- **RDS master password**: rotated by RDS; only the migrate task uses it.
- **Delete a user's data**: their documents are deleted from the app with
  "Delete my documents"; the worker's sweep then erases the files from S3 and
  the vectors from Qdrant.
