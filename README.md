# Papeer — production RAG research assistant

Papeer answers questions over session-isolated PDF, ArXiv, text, Markdown, and
web sources. PDF results are returned as their original page-sized parent
document, so tables, figure captions, and surrounding multimodal page context
stay available to the answer model.

## Retrieval pipeline

`query → explicit metadata filters → 3 query variants → legacy dense + BM25 →
RRF candidates + multimodal candidates → global RRF/deduplication →
cross-encoder reranking → parent page context → cited answer`

- Child chunks are contextualized with title and page location while the source
  page stays intact as a parent document.
- All Qdrant reads are filtered by the anonymous browser session. The lexical
  BM25 stage operates only over that same session.
- The legacy hybrid text path always runs for uploaded-document questions.
  Multimodal text/visual search is an additional candidate source; a hit in one
  collection never suppresses the other collection or any query variant.
- Candidate evidence is normalized, globally fused deterministically,
  deduplicated by document/page identity, then reranked once. Captions and
  table text are reranked as text; visual-only evidence retains its fused rank
  without a fabricated description. Text may fill all requested results when
  no useful non-text evidence exists.
- A failure in multimodal retrieval falls back to complete hybrid text
  retrieval, and a text retrieval failure can still return session-filtered
  multimodal evidence. If both are empty, the graph continues through its
  existing abstention and corrective-routing flow.
- Every grounded answer includes stable `[S#]` citations with PDF page numbers
  or web URLs. It abstains when the retrieved sources cannot support a claim.

## Where an answer came from

Each `[S1]`, `[S2]`, ... in an answer, and each source chip under it, opens a
panel beside the chat. It shows the passage the answer used and the original:

- **Uploaded PDF**: the file itself, opened at the cited page. Text and
  Markdown files are shown as plain text.
- **ArXiv paper**: title, authors, date and abstract, links to arXiv, and the
  PDF at the cited page. The API downloads the PDF from arxiv.org once and keeps
  it in the asset store; the browser never contacts arXiv for the preview.
- **Web page**: a link to the page. Papers found by a claim check are listed
  the same way, with a preview when they are on arXiv.

`/api/chat` returns the sources beside the answer (`sources`: id, label, title,
page, type, link, document and ArXiv id, and the passage, up to 1,500
characters). The panel reads:

| Route | Returns |
| --- | --- |
| `GET /api/documents/{id}/versions/{version}/source` | What the document is and where its original can be seen |
| `GET /api/documents/{id}/versions/{version}/file` | The uploaded file, only to its owner |
| `GET /api/arxiv/{arxiv_id}` | The paper's details from the arXiv API |
| `GET /api/arxiv/{arxiv_id}/pdf` | The paper's PDF |

Only new-style ArXiv ids (`2310.06825`, with an optional version) are accepted,
so these routes cannot be used to fetch anything other than arXiv. Papers added
before this change are found again from the title or id they were added with.

## LangGraph safeguards

The graph relevance-grades retrieved context, rewrites once when needed, then
uses Tavily as a bounded web fallback. Source text is explicitly isolated as
untrusted data in the answer prompt, preventing document-embedded instructions
from controlling tool use or the assistant.

## Guardrails

Papeer runs a layered, fail-closed guardrail pipeline built with
[NVIDIA NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails). The rails
live in `guardrails/` (`config.yml`, `rails.co`, and the custom actions in
`actions.py`); `backend/guardrails.py` calls the Groq-hosted safety models and
exposes the rails to the LangGraph graph, which stays the main workflow.

| Point | What runs | On a hit |
| --- | --- | --- |
| Input (`guarded_start` node, at the same time as routing and paper search; before anything else in `/btw`) | Llama Prompt Guard 2 (injection / jailbreak) and `gpt-oss-safeguard-20b` (unsafe content), in parallel | Polite refusal, sent without waiting for the search, whose result is dropped. No web search or answer starts before the verdict |
| Upload (`add_paper`, for files, URLs and ArXiv papers) | Prompt Guard 2 once on every page, and once per page on figure, table and OCR text the pages do not contain, split into overlapping windows that fit its 512-token limit; the result is stored with `guardrail_scanned=true` | Flagged pages and elements are left out of the index; an upload whose every page is flagged is refused; a scan that cannot finish stores nothing |
| Retrieval (inside the retrieval tool, `web_search`, `web_fallback` and claim verification) | Prompt Guard 2 on every Tavily result. Uploads are not scanned again; a figure or table stored before uploads were scanned completely is checked the first time it is found, and the verdict is stored | Chunk dropped and its source logged; the existing relevance grading, rewrite, web fallback and abstention handle what remains |
| Output (`generate_answer`) | `validate_citations()` removes citations that do not match retrieved evidence, then `gpt-oss-safeguard-20b` checks the answer | Answer withheld |

Llama Guard 4 was the original choice for content safety, but Groq
decommissioned `meta-llama/llama-guard-4-12b` on 5 March 2026 and recommends
`openai/gpt-oss-safeguard-20b`, which classifies against the policy in
`backend/guardrails.py`.

Every rail fails closed: a timeout, provider error or unreadable verdict blocks
the request with "please try again". Each call has a timeout and one retry on
429 / 5xx / timeouts. Logs contain verdicts, scores and source names, never the
question, document text or keys (NeMo's own text-bearing INFO logs are muted).

| Setting | Default | Purpose |
| --- | --- | --- |
| `GUARDRAILS_ENABLED` | `true` | One switch for all rails and citation validation; `false` restores the previous behaviour for local debugging |
| `GUARDRAIL_INJECTION_THRESHOLD` | `0.8` | Prompt Guard 2 score at or above which text is treated as an injection |
| `GUARDRAIL_TIMEOUT_SECONDS` | `10` | Per-call timeout for the guardrail models |
| `PROMPT_GUARD_MODEL` | `meta-llama/llama-prompt-guard-2-86m` | Injection / jailbreak classifier |
| `SAFETY_GUARD_MODEL` | `openai/gpt-oss-safeguard-20b` | Content-safety classifier |
| `PROMPT_GUARD_BACKEND` | `local` | `local` runs Prompt Guard 2 in-process with transformers instead of on Groq: no request limit, loaded once when the API and the worker start, about 50 ms a check on a CPU, and all sources of a question scored in one batch (needs `hf auth login` or `HF_TOKEN`, and Meta's licence accepted on Hugging Face). With `groq`, checks wait for `PROMPT_GUARD_RPM`, so a web answer can spend most of its time in the scan and a 15-page paper takes about 4 minutes to become ready. Time it with `uv run python scripts/bench_prompt_guard.py` |
| `PROMPT_GUARD_LOCAL_MODEL` | `meta-llama/Llama-Prompt-Guard-2-86M` | Hugging Face model used by the local backend |
| `PROMPT_GUARD_RPM` | `10` | Prompt Guard requests per minute this process sends to Groq; extra requests wait their turn instead of failing on 429. `0` turns the limit off |
| `SAFETY_GUARD_RPM` | `0` | The same limit for the safety model (off by default) |

Groq requests per question: the main model is called 3 times for an answered
paper question (router, which also writes the query variants; relevance check;
answer) and 5 times when nothing relevant is found (plus the query rewrite and
two more relevance checks). The guard models add one Prompt Guard and two
safety calls; pages uploaded by the user are not re-scanned. On a free tier
with a daily request cap per model this still limits the number of questions a
day, so use a paid tier for real traffic.

On Groq's free tier `gpt-oss-safeguard-20b` is limited to 3 requests and 2,000
tokens per minute, roughly one to two questions a minute with input and
output checks. Use a paid tier for real traffic; otherwise the rails fail
closed and users see "please try again".

Evaluate the rails against the live models with:

```powershell
uv run python eval/run_guardrail_eval.py
```

It runs the 60 labelled cases in `eval/guardrail_cases.jsonl` (research
questions, direct injections, jailbreaks, unsafe requests, poisoned and clean
documents) through the graph's input and retrieval rails, prints the block
rate on harmful cases, the false-block rate on safe cases and the added
latency, and writes `eval/guardrail_results.json`. `--pace` spaces questions
to respect the safety model's rate limit.

## Tracing

With `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` set,
the API sends one [Langfuse](https://langfuse.com) trace per question. Without
the keys nothing is sent. `PAPEER_ENV` becomes the Langfuse environment.

| Trace | Contains |
| --- | --- |
| `answer-question` | Every graph step, model call, retrieval, web search and guardrail verdict |
| `answer-side-question` | The same for `/btw` |
| `transcribe-question` | The transcript; the recording itself is not sent |

Traces carry the Supabase user id, the chat as the session, and the request's
`correlation_id`, which also finds its log lines. Generations of the main model
show the time to the first token; the guard models do not stream. For costs,
give Langfuse Groq's prices once with `uv run python scripts/langfuse_prices.py`
(update the prices in that file when Groq changes them). Unlike the logs, **traces hold
the question, the retrieved passages and the answer**. Email addresses and access
keys are removed before anything is sent. Upload scans and `evaluate.py` are not
traced. The code is in `backend/tracing.py`.

## Checks

Run checks with `uv run pytest -q` and `uv run ruff check backend tests`, and
`npm run typecheck` in `frontend/`.

## Multimodal and voice demo

Papeer is a production-style recruiter demo, not a claim of unlimited-scale
production hosting. It adds a typed multimodal ingestion path alongside the
existing, session-isolated text collection. Existing `papeer_chunks_v2` data is
never deleted or mutated; new elements use `papeer_multimodal_v1` with named
`text_dense` and `visual_dense` vectors.

```mermaid
flowchart TD
  A[PDF / ArXiv / Web] --> B[Docling ingestion]
  B --> C[Text, OCR and tables]
  B --> D[Figures and charts]
  C --> E[BGE text vectors]
  D --> F[SigLIP2 image vectors]
  E --> G[Qdrant text search]
  F --> H[Qdrant visual search]
  G --> I[RRF fusion]
  H --> I
  I --> J[Grounded answer with citations]
```

- PDFs use Docling first for layout, table, and OCR-capable extraction. A
  controlled PyMuPDF fallback preserves text-only operation if Docling is
  unavailable. OCR is routed only for sparse native text, not indiscriminately.
- Each extracted item uses a stable content hash and a `DocumentElement` schema
  containing page, section, table/figure IDs, bounding box, extraction method,
  and optional asset key. Image bytes are kept out of Qdrant.
- Tables retain a Markdown form with headers. Text and visual candidates are
  fused deterministically with reciprocal-rank fusion, deduplicated, and
  globally reranked; multimodal indexing is optional and cannot prevent the
  reliable text document from being indexed.
- Voice questions recorded in the browser use Groq Whisper Turbo by default and Whisper
  Large V3 when the accuracy setting is enabled. Recordings are transcribed,
  shown for edit/confirm, and are not retained.
- Figure analysis is on-demand and uses Groq Llama 4 Scout only after visual
  retrieval. Its prompt requires visible-evidence JSON and explicit uncertainty.
  If it is unavailable, the UI must rely on caption/surrounding text instead.

### How a document is processed

Adding a file, URL or ArXiv paper returns at once with a `job_id`. The slow
part runs in the background, so it never blocks the page or a chat:

```mermaid
flowchart LR
  UI[Next.js] -- Supabase token --> API[FastAPI]
  API -- "document, job and outbox row" --> DB[(Neon PostgreSQL)]
  D[Dispatcher] --> DB
  D -- job id --> Q[(Redis)]
  Q --> W[Celery workers]
  W -- "text first, then tables, figures and scans; 8 pages at a time" --> V[(Qdrant)]
  W -- "progress and result" --> DB
```

PostgreSQL holds the state of every job. Lost or repeated messages, crashed
workers and provider outages are recovered automatically; what cannot be
recovered ends in a dead-letter list. [docs/JOBS.md](docs/JOBS.md) explains the
design and [docs/RUNBOOK.md](docs/RUNBOOK.md) covers deployment and incidents.

### How PDF upload was made faster

The changes below cut repeated work and waiting. Every page is still scanned
for prompt injection before it can be searched.

| What was slow | What changed |
| --- | --- |
| Docling ran layout, table and OCR models on every page | PyMuPDF reads pages that have a text layer; Docling is kept for scans and hard tables |
| The safety scan called Prompt Guard on Groq, at most 10 requests a minute | Prompt Guard runs on the local machine, with no request limit |
| Nothing could be asked until the whole document was done | Pages are published 8 at a time, and since [#2](https://github.com/gnutan181/Papeer-Ai-Research-Paper-Assistant/pull/2) a paper shows Ready once all its text is searchable |
| Each small database query took several round trips to a distant server | Reads and single-statement writes take one ([#2](https://github.com/gnutan181/Papeer-Ai-Research-Paper-Assistant/pull/2)) |
| Models loaded on the first upload, and the next phase could wait 15 s to start | Models load when the worker starts, and the next phase starts at once ([#2](https://github.com/gnutan181/Papeer-Ai-Research-Paper-Assistant/pull/2)) |
| Figures waited for the vision model's rate limit while nothing else ran | Figures are described while text and tables are read ([#4](https://github.com/gnutan181/Papeer-Ai-Research-Paper-Assistant/pull/4)) |

Measured from the logs of three uploads, one at each step, each about 15
pages, on a Windows PC far from the database. These are single runs, not
averages. Changes above without a #2 or #4 were already in place before:

| Time from upload until | Before #2 | After #2 | After #4 |
| --- | --- | --- | --- |
| All text is searchable | about 2 min 20 s | about 1 min 22 s | about 1 min 18 s |
| Figures and tables are finished | 7 min 45 s | 5 min 22 s | 3 min 0 s |

In the last run, the first pages could be searched after about 57 s.

### Put it online

[docs/HOSTING.md](docs/HOSTING.md) runs all of Papeer on one server with
`compose.prod.yaml`, step by step.

### Run locally

You need Node.js 22 or newer, Docker (for Redis), and free Neon and Supabase
projects.

```powershell
Copy-Item .env.example .env
uv sync --group dev
uv run main.py
```

Fill in `.env` before the last command; `.env.example` explains every value.
`uv run main.py` starts Redis, updates the database tables, and runs the API,
the workers (`main`, `vision` for charts and images, `ocr` for scanned
pages and hard tables), dispatcher and web UI. Open http://localhost:3000. Ctrl+C stops all but
Redis (`docker compose stop redis`). Use `--api-port` and `--web-port` to
change the ports.

**Supabase setup:** in Authentication > URL Configuration, set the Site URL to
`http://localhost:3000` and add `http://localhost:3000/` to the redirect URLs
(later also your deployed address). Email sign-in works straight away; Google
and GitHub buttons appear once you enable those providers.

To run the parts separately:

```powershell
docker compose up -d redis
uv run alembic upgrade head
uv run uvicorn backend.api:app --port 8000
uv run celery -A backend.worker worker -Q cpu,io -n main@%h --pool=solo
uv run celery -A backend.worker worker -Q vision -n vision@%h --pool=solo
uv run celery -A backend.worker worker -Q ocr -n ocr@%h --pool=solo
uv run python -m backend.dispatcher
npm --prefix frontend run dev
```

On Linux, use `--concurrency=1` instead of `--pool=solo`; only that pool can
stop a job that runs too long. Do not run `npm run build` while `npm run dev`
is running: both write to `frontend/.next`.

To keep files in Cloudflare R2, create a private bucket and an API token with
Object Read & Write on it, then set `ASSET_STORE=r2`, `R2_ENDPOINT_URL`,
`R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` and `R2_BUCKET_NAME`. Uploads are
stored under `uploads/<user>/` until the user deletes them, so do not add an
expiry rule there.

The application enforces 20 MB files, 40 PDF pages, 30 figures, 10 MB audio,
five URLs, per-user document and job limits, filename/MIME checks,
temporary-file cleanup, strict HTTPS public URL checks, and user filters on
every vector query. It does not log keys, raw recordings, or complete private
document contents.

### Tests

```powershell
docker compose up -d --wait
uv run pytest
uv run pytest -m chaos
```

The database and queue tests use the local containers, never Neon, and are
skipped when the containers are not running. `-m chaos` takes about eight
minutes: it kills real workers and restarts Redis, PostgreSQL and Qdrant in
containers of its own. No test calls a paid API.

### Evaluation and limitations

`tests/test_multimodal.py` covers canonical schemas and IDs, file validation,
OCR routing, table serialization, figure filtering, RRF, deduplication,
diversity, citations, and tenant filters. Provider integration
tests are intentionally not run without credentials or downloaded models, so no
performance, faithfulness, or OCR-accuracy metric is claimed here. Add a small
fixture corpus before reporting Recall@k, MRR/nDCG, latency, citation-validity,
or answer-faithfulness values.

Good demo questions include: “Summarize the method on page 4,” “What does
Table 2 compare?”, “Which chart supports the reported trend?”, and “What is
insufficiently supported by this paper?” Web results are supplementary and are
not represented as uploaded-paper evidence.
