# Environment variables

Every variable Papeer reads, from `backend/config.py`, `backend/api.py`,
`backend/cloud/*`, `frontend/next.config.mjs` and the evaluation scripts.
`.env.example` lists the same variables with placeholder values.

Services:

- **local**: the anonymous local app (`backend/api.py`, started by `python main.py`)
- **api**: the cloud API (`uvicorn --factory backend.cloud.app:create_app`)
- **worker**: the ingestion worker (`python -m backend.cloud.worker`)
- **migrate**: the one-off migration task (`python -m backend.cloud.migrate`); `python -m backend.cloud.requeue` reads the same settings
- **web**: the Next.js web UI

"Required" means the service refuses to start without it.

## Model providers, vector store and RAG settings

Read by `backend/config.py:load_settings`, so by local, api and worker.

| Variable | Used by | Required | Default | Purpose |
|---|---|---|---|---|
| `GROQ_API_KEY` | local, api, worker | yes | | Groq LLM, vision, speech-to-text and guard models. Secret. |
| `TAVILY_API_KEY` | local, api | yes (not for worker) | | Web search. Secret. |
| `QDRANT_URL` | local, api, worker | yes | | Qdrant cluster. Must be HTTPS, except `http://qdrant`, `localhost` or `127.0.0.1` with `PAPEER_ENV=local`. |
| `QDRANT_API_KEY` | local, api, worker | yes | | Qdrant key. Secret. |
| `QDRANT_COLLECTION` | local, api, worker | no | `papeer_chunks_v2` | Text chunk collection. |
| `MULTIMODAL_QDRANT_COLLECTION` | local, api, worker | no | `papeer_multimodal_v1` | Figure and table collection. |
| `GROQ_MODEL` | local, api, worker | no | `llama-3.3-70b-versatile` | Chat model. |
| `PORTKEY_API_KEY` | local, api, worker | no | | Routes LLM calls through Portkey when set. Secret. |
| `PORTKEY_PROVIDER` | local, api, worker | no | | Saved Portkey provider, e.g. `@production-groq`. |
| `PORTKEY_CONFIG` | local, api, worker | no | | Portkey config id. |
| `ASSET_STORE` | local, api, worker | no | `local` | `local` or `r2`, for figure images (and PDFs in the local app). |
| `LOCAL_ASSET_DIR` | local, api, worker | no | `./data/assets` | Folder for `ASSET_STORE=local`. |
| `R2_ENDPOINT_URL` | local, api, worker | with `ASSET_STORE=r2` | | `https://<account-id>.r2.cloudflarestorage.com`. |
| `R2_ACCESS_KEY_ID` | local, api, worker | with `ASSET_STORE=r2` | | Secret. |
| `R2_SECRET_ACCESS_KEY` | local, api, worker | with `ASSET_STORE=r2` | | Secret. |
| `R2_BUCKET_NAME` | local, api, worker | with `ASSET_STORE=r2` | | Private bucket. |
| `R2_PUBLIC_BASE_URL` | local, api, worker | no | | Leave empty; a public bucket would expose PDFs. |
| `ENABLE_OCR` | local, api, worker | no | `true` | OCR for scanned PDFs. |
| `ENABLE_VISION` | local, api, worker | no | `true` | Figure analysis with a vision model. |
| `ENABLE_IMAGE_EMBEDDINGS` | local, api, worker | no | `true` | Image embeddings for figures. |
| `ENABLE_AUDIO_INPUT` | local, api, worker | no | `true` | Voice questions; also shown to the web page. |
| `MAX_FILE_SIZE_MB` | local, api, worker | no | `20` | Largest upload. |
| `MAX_PDF_PAGES` | local, api, worker | no | `40` | Longest PDF. |
| `MAX_FIGURES_PER_DOCUMENT` | local, api, worker | no | `30` | Figures analysed per document. |
| `MAX_AUDIO_SIZE_MB` | local, api, worker | no | `10` | Largest recording; also the API's request size limit. |
| `MAX_URLS_PER_REQUEST` | local, api, worker | no | `5` | URLs per submission. |
| `DEBUG` | local, api, worker | no | `false` | Extra logging. |
| `GUARDRAILS_ENABLED` | local, api, worker | no | `true` | Prompt-injection and safety checks. Fail closed. |
| `GUARDRAIL_INJECTION_THRESHOLD` | local, api, worker | no | `0.8` | Score above which a prompt is blocked. |
| `GUARDRAIL_TIMEOUT_SECONDS` | local, api, worker | no | `10` | Timeout per guard call. |
| `PROMPT_GUARD_MODEL` | local, api, worker | no | `meta-llama/llama-prompt-guard-2-86m` | Groq prompt guard model. |
| `SAFETY_GUARD_MODEL` | local, api, worker | no | `openai/gpt-oss-safeguard-20b` | Groq safety model. |
| `PROMPT_GUARD_BACKEND` | local, api, worker | no | `groq` | `groq` or `local` (transformers). |
| `PROMPT_GUARD_LOCAL_MODEL` | local, api, worker | no | `meta-llama/Llama-Prompt-Guard-2-86M` | Model for `PROMPT_GUARD_BACKEND=local`. |
| `HF_TOKEN` | local, api, worker | with `PROMPT_GUARD_BACKEND=local` | | Hugging Face token (read by transformers). Secret. |
| `PROMPT_GUARD_RPM` | local, api, worker | no | `10` | Requests per minute to the prompt guard; 0 = no limit. |
| `SAFETY_GUARD_RPM` | local, api, worker | no | `0` | Requests per minute to the safety model; 0 = no limit. |
| `USER_AGENT` | local, api, worker | no | `Papeer/1.0 (+https://github.com/...)` | Sent with web page and ArXiv requests. |
| `PAPEER_ROLE` | api, worker | no | set to `worker` by the worker | Lets the worker run without `TAVILY_API_KEY`. Do not set by hand. |

## Local app

| Variable | Used by | Required | Default | Purpose |
|---|---|---|---|---|
| `PAPEER_SECURE_COOKIES` | local | no | `false` | Marks the session cookie Secure when served over HTTPS. |

## Cloud platform

Read by `backend/cloud/settings.py:CloudSettings` (api, worker, migrate) unless the
row says otherwise. Every one of these services builds the full settings, so the
required values must be set for all three.

| Variable | Used by | Required | Default | Purpose |
|---|---|---|---|---|
| `PAPEER_ENV` | api, worker, migrate (also `QDRANT_URL` check) | no | `local` | `local`, `staging` or `prod`. Outside `local`, `AUTH_MODE=dev` is refused and `DB_SSL_ROOT_CERT` is required. Tags metrics. |
| `AWS_REGION` | api, worker, migrate | no | `us-east-1` | Region for S3, SQS, RDS IAM tokens and Cognito. |
| `LOG_LEVEL` | api, worker, migrate | no | `INFO` | Python log level. Logs are JSON on stdout. |
| `DB_HOST` | api, worker, migrate | yes | | PostgreSQL host (RDS endpoint). |
| `DB_PORT` | api, worker, migrate | no | `5432` | |
| `DB_NAME` | api, worker, migrate | no | `papeer` | |
| `DB_USER` | api, worker, migrate | no | `papeer_app` | App role for api and worker; the owner for migrate. |
| `DB_PASSWORD` | api, worker, migrate | unless `DB_IAM_AUTH=true` | | Secret. |
| `DB_IAM_AUTH` | api, worker, migrate | no | `false` | Use a short-lived RDS IAM token instead of a password. |
| `DB_SSL_ROOT_CERT` | api, worker, migrate | outside `local` | | Path to the RDS CA bundle; enables `sslmode=verify-full`. |
| `DB_POOL_SIZE` | api, worker, migrate | no | `5` | 1 to 50. |
| `DB_MAX_OVERFLOW` | api, worker, migrate | no | `5` | 0 to 50. |
| `S3_BUCKET` | api, worker, migrate | yes | | Private bucket for uploaded files. |
| `S3_ENDPOINT_URL` | api, worker | no | | Local emulator only. Empty in AWS. |
| `S3_PUBLIC_ENDPOINT_URL` | api | no | | Host the browser uses for pre-signed uploads when it differs from `S3_ENDPOINT_URL` (Compose). |
| `SQS_QUEUE_URL` | api, worker, migrate | yes | | Ingestion queue. |
| `SQS_ENDPOINT_URL` | api, worker | no | | Local emulator only. Empty in AWS. |
| `AUTH_MODE` | api, worker, migrate | no | `cognito` | `cognito` or `dev` (local only; trusts an `X-Dev-User` header). |
| `COGNITO_USER_POOL_ID` | api, worker, migrate | with `AUTH_MODE=cognito` | | e.g. `us-east-1_AbCdEf`. Not secret. |
| `COGNITO_CLIENT_ID` | api, worker, migrate | with `AUTH_MODE=cognito` | | Public app client id (no client secret). |
| `COGNITO_DOMAIN` | api (sent to web) | for sign-in to work | | Managed login host, e.g. `https://papeer.auth.us-east-1.amazoncognito.com`. |
| `CORS_ALLOWED_ORIGINS` | api | no | empty | Exact origins, comma separated; `*` is refused. Empty when web and API share a host. |
| `UPLOAD_URL_TTL_SECONDS` | api, worker | no | `900` | Life of a pre-signed upload URL, 60 to 3600. |
| `MAX_DOCUMENTS_PER_USER` | api | no | `50` | 1 to 500. |
| `MAX_ACTIVE_INGESTIONS_PER_USER` | api | no | `10` | Queued or processing at once, 1 to 100. |
| `PRELOAD_MODELS` | api (read directly) | no | `false` | Load models before the API reports ready. |
| `SQS_MAX_RECEIVE_COUNT` | worker | no | `5` | Must match the queue's redrive policy. |
| `LEASE_SECONDS` | worker | no | `180` | Job lease; at least 3x `HEARTBEAT_SECONDS`. |
| `HEARTBEAT_SECONDS` | worker | no | `45` | Lease and message visibility renewal. |
| `JOB_TIMEOUT_SECONDS` | worker | no | `1800` | A job running longer is stopped and retried. |
| `RETRY_BASE_SECONDS` | worker | no | `30` | First retry delay (exponential with jitter). |
| `RETRY_MAX_SECONDS` | worker | no | `900` | Longest retry delay. |
| `SHUTDOWN_GRACE_SECONDS` | worker | no | `100` | Time to release a job on SIGTERM; below Fargate's 120 s. |
| `MAINTENANCE_INTERVAL_SECONDS` | worker | no | `60` | Recovery sweeps. |
| `WORKER_HEALTH_FILE` | worker | no | empty | File touched while alive; the container health check reads its age. |
| `ECS_AGENT_URI` | worker | no | set by ECS | Used for task scale-in protection during a job. Do not set by hand. |
| `APP_DB_USER` | migrate (read directly) | no | `papeer_app` | App role to create or update. |
| `APP_DB_PASSWORD` | migrate (read directly) | no | | Password for the app role. Without it the role uses IAM auth. Secret. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | api, worker, migrate (boto3) | local emulators only | | Never set in AWS: the ECS task role provides credentials. |

## Web UI

| Variable | Used by | Required | Default | Purpose |
|---|---|---|---|---|
| `PAPEER_API_URL` | web | no | `http://127.0.0.1:8000` | Where Next.js forwards `/api/*`. Fixed when the UI is built (`next build`), and read by `next dev`. In AWS the load balancer sends `/api/*` straight to the API. |

The web UI has no other settings: it asks the API at `/api/config` which mode it
is in and how to sign in.

## Evaluation and tests only

| Variable | Used by | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | `evaluate.py` | Gemini judge model. Secret. |
| `DEEPEVAL_*_TIMEOUT_*`, `DEEPEVAL_RETRY_MAX_ATTEMPTS` | `evaluate.py` | Set by the script itself. |
| `PAPEER_REQUIRE_SERVICES` | `tests/cloud` | `1` fails instead of skipping when the Compose services are down. |
