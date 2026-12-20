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
| Input (new `input_guard` node, before the router; also `/btw`) | Llama Prompt Guard 2 (injection / jailbreak) and `gpt-oss-safeguard-20b` (unsafe content), in parallel | Polite refusal; no router, retrieval, Tavily or LLM call runs |
| Upload (`add_paper`, for files, URLs and ArXiv papers) | Prompt Guard 2 once on every page, split into overlapping windows that fit its 512-token limit; chunks are stored with `guardrail_scanned=true` | Flagged pages are left out of the index; an upload whose every page is flagged is refused; a scan that cannot finish stores nothing |
| Retrieval (inside the retrieval tool, `web_search`, `web_fallback` and claim verification) | Prompt Guard 2 on every Tavily result and on any chunk not scanned at upload (figure captions, documents indexed before upload scans) | Chunk dropped and its source logged; the existing relevance grading, rewrite, web fallback and abstention handle what remains |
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
| `PROMPT_GUARD_BACKEND` | `groq` | `local` runs Prompt Guard 2 in-process with transformers instead of on Groq (no request limit; needs `HF_TOKEN` and Meta's licence accepted on Hugging Face) |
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

## Portkey routing

Set `PORTKEY_API_KEY` to send every LLM call (router, retrieval expansion,
grading, rewriting, verification, and generation) through Portkey. Set
`PORTKEY_PROVIDER` to a saved Model Catalog provider such as
`@production-groq`. Production Portkey policies commonly block the inline
value `groq`; when no saved `@slug` is configured Papeer safely uses direct
Groq instead. `PORTKEY_CONFIG` is optional and can select a Portkey
retry/fallback/cache policy.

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

### Run locally

```powershell
Copy-Item .env.example .env
uv sync --group dev
```

Set `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, and `TAVILY_API_KEY` in
`.env`; never commit it. `ASSET_STORE=local` works without object-storage
credentials; uploaded PDFs are then parsed and discarded.

To keep uploaded PDFs (and figure images) in Cloudflare R2, create a private
bucket and an API token with Object Read & Write on it, then set
`ASSET_STORE=r2`, `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`,
`R2_SECRET_ACCESS_KEY` and `R2_BUCKET_NAME`. PDFs are stored under
`documents/`, removed by "Delete my documents", and deleted after 24 hours by
the API's hourly cleanup. Add a one-day R2 lifecycle rule on `documents/` as a
backstop for when the API is not running. The API refuses to serve requests if
the R2 settings are incomplete.
The full variable list and safe defaults are in `.env.example`; `docs/ENVIRONMENT.md` says which service reads each one.

The UI is a Next.js 15 app in `frontend/`. It talks to the FastAPI server in
`backend/api.py`, which runs the graph, ingestion and guardrails. Start both
with one command from the project root (Node.js is required):

```powershell
uv run main.py
```

Ctrl+C stops both. The first run installs the web packages. Use `--api-port`
and `--web-port` to change the ports. To run them separately, use
`uv run uvicorn backend.api:app --port 8000` and, in `frontend/`, `npm run dev`.

Open http://localhost:3000. Next.js forwards `/api/*` to
`PAPEER_API_URL` (default `http://127.0.0.1:8000`), so the browser only ever
talks to one origin and the session cookie stays httpOnly. Set
`PAPEER_SECURE_COOKIES=true` when serving over HTTPS. Do not run `npm run
build` while `npm run dev` is running: both write to `frontend/.next`.

The application enforces 20 MB files, 40 PDF pages, 30 figures, 10 MB audio,
five URLs, local single-flight ingestion, filename/MIME checks, temporary-file
cleanup, strict HTTPS public URL checks, and session filters on every new
multimodal vector query. It does not log keys, raw recordings, or complete
private document contents.

### Cloud version (AWS)

A multi-user version with Cognito sign-in, uploads straight to S3, an SQS
queue and an ingestion worker lives in `backend/cloud/`. Run the whole stack
locally with `docker compose up --build` and open http://localhost:3000.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design,
[docs/RUNBOOK.md](docs/RUNBOOK.md) for AWS setup, deploys and incidents, and
[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for every setting.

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
