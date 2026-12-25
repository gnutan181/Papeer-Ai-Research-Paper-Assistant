# Runbook: deploying and operating Papeer

For whoever runs Papeer. The design is in [JOBS.md](JOBS.md).

## Processes

| Process | Command | How many |
|---|---|---|
| API | the image's default command | 1 or more |
| Worker, CPU work | `celery -A backend.worker worker -Q cpu -n cpu@%h --concurrency=1` | by load; about 4 GB of memory each |
| Worker, charts and images | `celery -A backend.worker worker -Q vision -n vision@%h --concurrency=2` | 1 or more; waits on the vision model, so little CPU |
| Worker, OCR and hard tables | `celery -A backend.worker worker -Q ocr -n ocr@%h --concurrency=1` | 1 or more; about 4 GB each; PDFs with scanned pages or unruled tables use it |
| Worker, provider work | `celery -A backend.worker worker -Q io -n io@%h --concurrency=2` | 1 or more |
| Dispatcher | `python -m backend.dispatcher` | 1; a second is safe and stands by |
| Web UI | `frontend/` on Vercel or any Node.js host | |

A small deployment can run three workers: `-Q cpu,io`, `-Q vision` and
`-Q ocr`, each with `--concurrency=1`. Without a worker on `vision` or `ocr`,
a PDF with figures, scans or unruled tables stays searchable from its text
but never finishes.

Figures are described by `VISION_MODEL` on Groq (default `qwen/qwen3.8-27b`),
one request per figure, at most `MAX_FIGURES_PER_DOCUMENT` (30) a document.
Groq retires models: when the model is gone, figures are skipped with a
warning; set `VISION_MODEL` to a current one from console.groq.com/docs/vision.

The safety scan runs Llama Prompt Guard 2 in-process by default. Its Hugging
Face repository is gated: accept Meta's licence on the model page, then give
the workers and the API a `HF_TOKEN`, or run `hf auth login` once where the
models are cached. Until then every check fails closed.

## Deploying

For one small server, follow [HOSTING.md](HOSTING.md) instead.

1. **Neon:** create a project and copy its connection string to `DATABASE_URL`.
2. **Supabase:** create a project. Set `SUPABASE_URL` and
   `SUPABASE_PUBLISHABLE_KEY`. Under Authentication > URL Configuration, add the
   address of the web UI with a final `/`. Set up your own SMTP server:
   the built-in one only sends to members of your Supabase organization.
3. **Redis:** persistence on, eviction policy `noeviction`.
4. **R2:** a private bucket and an API token for it. `ASSET_STORE=r2` is
   required when the API and worker do not share a disk. Set no expiry rule.
5. Build the image and give every process the same environment variables.
   `.env.example` lists them. They must really be the same: the dispatcher, for
   example, writes `JOB_TIME_LIMIT_SECONDS` into each message.
6. Before starting new code, run the migration once:
   `alembic upgrade head`
7. Start the dispatcher and workers, then the API.
8. Deploy `frontend/` with `PAPEER_API_URL` set to the API's address.

Give workers at least 60 seconds between SIGTERM and SIGKILL. They finish or
hand over their job at the next checkpoint. A worker that is killed earlier
loses nothing; its job continues after about two minutes.

Health checks: `/api/health/live` to restart the API, `/api/health/ready` to
send it traffic. Never use the second one for restarts.

**First administrator:** in the Supabase SQL editor, then sign in again:

```sql
UPDATE auth.users SET raw_app_meta_data = raw_app_meta_data || '{"role": "admin"}'
WHERE email = 'you@example.com';
```

## Monitoring

Scrape `GET /api/metrics` with `Authorization: Bearer <METRICS_TOKEN>`. Each
scrape queries PostgreSQL, so it also keeps Neon awake.

| Alert when | Meaning |
|---|---|
| `papeer_jobs_dead_lettered` rises | Jobs need a decision; see below |
| `papeer_outbox_unsent > 0` for 5 min | The dispatcher or Redis is down |
| `papeer_jobs_stale > 0` for 5 min | The dispatcher is down |
| `papeer_worker_slots == 0` | No worker is running |
| `papeer_oldest_job_age_seconds` keeps growing | Too few workers |
| `papeer_provider_paused_seconds > 0` for 15 min | A provider has an outage or a used-up quota |

Logs are JSON. Search by `correlation_id` (the `X-Request-ID` of a response),
`job_id`, `document_id` or `tenant_id`. In Langfuse, filter traces on the metadata
key `correlation_id` to see what the models did for the same request.

## Incidents

Nothing here needs a manual restart of jobs, unless it says so.

| What happened | What the system does | What you do |
|---|---|---|
| Worker crashed or was killed | The lease ends after 2 minutes; the job continues from its last checkpoint | Check memory if `error_code` is `worker_lost` again and again |
| Redis down | Uploads are still accepted and wait in the outbox | Bring Redis back |
| Redis lost its data | Waiting jobs are sent again within about 10 minutes | Nothing |
| PostgreSQL down | API answers 503; running jobs are repeated from a checkpoint | Bring it back |
| Groq, Qdrant or R2 down | Calls pause; jobs retry with growing delays, then go to the dead-letter list | When it is over, replay the dead letters |
| Groq daily quota used up | Jobs wait as long as Groq says, up to `JOB_DEADLINE_SECONDS` | Raise the quota or use `PROMPT_GUARD_BACKEND=local` |
| Wrong provider key | Jobs fail at once with `provider_credentials` | Fix the key, restart workers, retry the jobs |
| Dispatcher down | Nothing new starts; running jobs finish | Restart it; it catches up by itself |

### Dead letters

With an administrator's access token:

```bash
curl -H "Authorization: Bearer $TOKEN" $API/api/admin/dead-letters
curl -H "Authorization: Bearer $TOKEN" $API/api/admin/jobs/$JOB/events   # history
curl -X POST -H "Authorization: Bearer $TOKEN" $API/api/admin/jobs/$JOB/retry
```

A retry resumes from the last checkpoint. Checkpoints of failed jobs are kept
for 7 days, after which a retry starts from the stored file. Every manual retry
is recorded with who made it.

### Rolling back

Stop the workers and dispatcher, deploy the old image, start them again. Jobs
continue. `alembic downgrade` deletes all documents and jobs: do not use it in
production.

## Costs

Checked in December 2026; plans change.

| Service | Free plan | When you need to pay |
|---|---|---|
| [Neon](https://neon.com/pricing) | 100 compute hours a month, 1 GB | With constant traffic or scraping: the smallest size, always awake, needs about 180 hours |
| [Supabase](https://supabase.com/pricing) | 50,000 monthly users; paused after a week without activity | To avoid the pause |
| [Upstash Redis](https://upstash.com/pricing/redis) | 500,000 commands a month | Always: an idle worker and dispatcher send about 7 million commands a month. Use a fixed-price plan, or run Redis next to the workers |
| Groq | Low request limits for the guard models | For more than a few documents a day, unless `PROMPT_GUARD_BACKEND=local` |
| Cloudflare R2, Qdrant Cloud, Tavily | Free allowances | Depends on volume |
| Server for API and workers | | Usually: the models need several GB of memory |
