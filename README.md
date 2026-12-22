# Docs-QA

[![CI](https://github.com/nkthienai-lucky/docs-qa/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nkthienai-lucky/docs-qa/actions/workflows/ci.yml) [![Docker image](https://github.com/nkthienai-lucky/docs-qa/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/nkthienai-lucky/docs-qa/actions/workflows/docker.yml)

A local document-question-answering project with page-aware citations. It compares dense retrieval (V1), dense + reranking (V2a), hybrid BM25/vector + reranking (V2b), and hybrid without reranking. The web app does not import the eval-only judge adapters.

## At a glance

**Problem.** An answer generated from a long PDF is only useful if the reader
can check it. Docs-QA ingests PDFs, retrieves the passages relevant to a
question and generates an answer that must cite them with `[N]` markers;
each marker resolves to the file, PDF page range and the cited passage. When the
document does not support an answer, it returns one fixed "not enough
information" sentence instead of guessing. Retrieval variants are compared on
a frozen evaluation protocol with a held-out split, and the README reports
their limits as well as their results.

**Architecture**

- FastAPI service (`POST/GET /documents`, `POST /ask`, `/health`, `/ready`)
  and a separate Gradio UI that calls it over HTTP.
- Ingest: PDF validation and size limits, Docling parsing in a separate
  worker process, page-aware chunking, embeddings, and storage in PostgreSQL +
  pgvector (HNSW) with one transaction per document.
- Retrieval: dense (V1), dense + cross-encoder rerank (V2a, the default), and
  BM25 + dense with reciprocal-rank fusion, with or without rerank (V2b).
- Generation: retrieved text goes into delimited, untrusted context blocks;
  an answer without a valid `[N]` citation becomes an abstention.
- Providers: local Ollama, or OpenAI-compatible / Cloudflare APIs in the cloud
  profile. The evaluation package (retrieval metrics, Ragas, paired bootstrap)
  is separate and is not imported by the web app.

**Tech stack:** Python 3.12, uv, FastAPI, Gradio, PostgreSQL 17 + pgvector,
psycopg 3, Docling, sentence-transformers (CPU torch in the image), rank-bm25,
Ragas, pytest, Docker / Docker Compose, GitHub Actions.

**Quick start** (runs the test suite the way CI does; needs Docker and `uv`):

```bash
# Throwaway test database on loopback; the chain stops at the first failure
# and gives up if PostgreSQL is not ready after about a minute.
docker run -d --name docsqa-test-pg -p 127.0.0.1:5432:5432 \
    -e POSTGRES_USER=roadmap -e POSTGRES_PASSWORD=roadmap -e POSTGRES_DB=docsqa_test \
    pgvector/pgvector:pg17 \
  && sh -c 'for i in $(seq 60); do docker exec docsqa-test-pg pg_isready -q -h 127.0.0.1 -U roadmap -d docsqa_test && exit 0; sleep 1; done; echo "PostgreSQL not ready after ~60 s" >&2; exit 1' \
  && uv sync --frozen && uv run pytest -q
docker rm -f docsqa-test-pg   # clean up afterwards, also after a failed start
```

The integration tests connect to `localhost:5432` (fixed in
`tests/test_store.py`). If another PostgreSQL already listens there, the
`docker run` fails because the port is in use: stop that instance first, or
skip the container if it already has pgvector and a `docsqa_test` database
for user `roadmap`. The integration tests drop and recreate their tables in
`docsqa_test`, so never point them at a database you want to keep.

The tests mock Ollama, the provider APIs and the reranker, so no GPU or Ollama
is needed; the PDF parsing tests run real Docling, which downloads its public
layout/table models from the Hugging Face Hub on first use. Tests that need
private fixtures or local-only evaluation outputs are skipped. On Linux,
`uv sync` installs the locked CUDA torch wheels; CI swaps in the CPU wheels of
the same versions (see [`ci.yml`](.github/workflows/ci.yml)). Running the app
itself needs Ollama and its models: see [Local setup](#local-setup).

**Engineering highlights**

- CI on every pull request ([`ci.yml`](.github/workflows/ci.yml)): pre-commit
  hooks (ruff, gitleaks), a gitleaks scan of the full git history, and the
  pytest suite with coverage against a real PostgreSQL 17 + pgvector service
  container. The Docker image is built on PRs that touch it and published to
  GHCR from `main` and version tags ([`docker.yml`](.github/workflows/docker.yml)).
- Consistency by transaction: chunk text, metadata and vectors live in one
  PostgreSQL database ([ADR-0001](docs/adr/0001-postgresql-pgvector-as-the-only-store.md)),
  and the in-memory BM25 index refreshes from a `corpus_version` row bumped
  in the same transaction as each write ([ADR-0005](docs/adr/0005-bm25-refresh-by-corpus-version.md)).
- A checkable grounding contract: fixed abstention sentence and strict `[N]`
  citations ([ADR-0002](docs/adr/0002-fixed-abstention-sentence-and-citation-contract.md),
  [`tests/test_citation_contract.py`](tests/test_citation_contract.py)).
- Defensive defaults: oversized uploads get 413 before the body is read
  ([ADR-0006](docs/adr/0006-reject-oversized-uploads-in-asgi-middleware.md)),
  and Compose publishes ports on loopback only
  ([ADR-0004](docs/adr/0004-loopback-only-port-publishing.md)); both are
  pinned by tests such as [`tests/test_upload_size_middleware.py`](tests/test_upload_size_middleware.py)
  and [`tests/test_security_sweep.py`](tests/test_security_sweep.py).
- Evaluation reported with its limits: the V2a default is recorded as a
  documented choice because the dev split showed no detectable difference
  from V1 ([ADR-0003](docs/adr/0003-v2a-as-runtime-default.md)). All decision
  records: [docs/adr/](docs/adr/README.md).

## Status

- Stage 3 implementation, evaluation, security sweep, and UI are complete for the current local deployment scope.
- Runtime/API/UI default retrieval is **V2a (dense candidates + cross-encoder reranking)**. Note: on the dev split the primary judge showed no detectable difference between V2a and V1 (see [eval/protocol-v2/README.md](eval/protocol-v2/README.md)), so V2a is a documented choice rather than a result the dev data selected on its own. Explicit `config="v1"`, `v2b`, or `v2b_norerank` remains supported for comparison and compatibility.
- The latest recorded evaluation report is [eval/protocol-v2/report-final-rerun-gpu-api/](eval/protocol-v2/report-final-rerun-gpu-api/). It is a full rerun after an interrupted held-out attempt, not a pristine first-pass held-out run; this limitation is recorded in the report and ledger. The recorded numbers predate later pipeline changes (the citation-instruction prompt, out-of-range citation => abstain, the 10x-top-score abstention-retry rule from commit a5c18cd, and the prompt budget) and were not re-run; treat them as a historical baseline, not a measurement of the current pipeline.
- Stage 3 verification: full GPU rerun 80/80 results and API judge 72/72 in-scope samples were recorded for the historical baseline. Rerun `uv run pytest -q` for a fresh pass count.
- Runtime deployment now targets the VPS with Docker Compose: see [VPS operations](docs/deployment-vps.md). The CPU image is built and the private database is healthy; The Gradio UI is a separate service using the same image; per [VPS operations](docs/deployment-vps.md) it is published over HTTPS behind a Gradio login while the API stays loopback-only. Auth, rate limits and quotas for general public use are still open work.

## Architecture

```text
PDF upload -> validate -> Docling parse -> page-aware chunks -> Ollama embeddings -> PostgreSQL/pgvector
                                                                                  |
Question -> dense vector retrieval ----------------------------------------------+
         -> BM25 -> reciprocal-rank fusion -> optional cross-encoder (V2a is the runtime default; CPU is the safe default, CUDA is opt-in after VRAM checks)
         -> grounded prompt (top-5 reranked passages by default (`generation_k`, 1..5)) -> Ollama generator -> answer + source/page/excerpt citations

Evaluation package (separate from API/UI): frozen questions -> config runner -> retrieval/Ragas metrics -> reports
```

The BM25 index (V2b) is held in memory and refreshed only when the corpus changes: every ingest or delete bumps a `corpus_version` row in the same transaction (created by `ensure_schema`), and each V2b query compares that version plus the document/chunk counts with one small query instead of re-reading all chunks.

## Local setup

Requirements: Python 3.12, `uv`, Docker with the pgvector image, and Ollama. The default `DATABASE_URL` is `postgresql://roadmap:roadmap@localhost:5432/docsqa` (local development credentials only); integration tests use `docsqa_test`. Ensure Postgres and Ollama are bound to `127.0.0.1` and are not exposed to an untrusted network.

```bash
uv sync
cp .env.example .env  # set only local values; never commit .env
# PostgreSQL + pgvector on loopback; data persists in the docsqa-pgdata volume.
docker run -d --name docsqa-pg -p 127.0.0.1:5432:5432 \
    -e POSTGRES_USER=roadmap -e POSTGRES_PASSWORD=roadmap -e POSTGRES_DB=docsqa \
    -v docsqa-pgdata:/var/lib/postgresql/data pgvector/pgvector:pg17
until docker exec docsqa-pg pg_isready -q -h 127.0.0.1 -U roadmap -d docsqa; do sleep 1; done
docker exec docsqa-pg createdb -U roadmap docsqa_test   # used by the integration tests
# Ollama must be running before the pulls (`ollama serve` in another terminal if it is not a service).
ollama pull qwen3.5:9b
ollama pull qwen3-embedding:0.6b
uv run pytest -q
uv run docsqa-ui
```

The API can be started with `uv run python -c 'from docsqa.api import serve; serve()'`; by default it binds to `127.0.0.1:8000`, and Gradio defaults to `127.0.0.1:7860`. The explicit container-only wildcard bind and required loopback host publications are described below. Never expose either service publicly without an explicit security review and authenticated deployment design.

## Evaluation protocol

- The active protocol is [`eval/protocol-v2/`](eval/protocol-v2/README.md): 44 questions, 20 held out, 8 out-of-scope; `q02` was removed and replaced by `q45`. `eval/protocol-v2/split.json` freezes the split IDs and SHA-256; `content_sha256` also covers question content and gold evidence. Historical `eval/questions.jsonl`/`eval/split.json` remain in Git but are not the active protocol.
- Run `uv run pytest tests/eval -q` to validate eval code. The evaluation runner is programmatic; see `src/docsqa/eval/runner.py` and `src/docsqa/eval/report.py`.
- Tuning uses dev only, at most three rounds; configurations must share final `top_k` and prompt hash. Held-out must only be run once at the end and requires all four protocol configurations.
- The local judge uses Ollama. The API judge is optional and eval-only. Do not send corpus excerpts to a third-party gateway until the corpus license and gateway retention/privacy terms are explicitly confirmed. Credentials must remain in local environment settings, never logs or result metadata.
- Report only measured values. The reference markers are faithfulness > 0.8 and context recall > 0.7; they are not claims that this project has achieved them. Raw context-bearing checkpoints and per-question CSVs are local-only and are not committed.

## Citation and safety contract

Answers must be grounded in retrieved context and cite `[N]` markers that resolve to source, PDF page range, section, chunk ID, a short plain-text excerpt, and the full cited passage (`text`, the whole chunk, capped at 16,000 characters), which the UI shows when a source is opened. If retrieval is empty or evidence is insufficient, the system abstains with the fixed Vietnamese sentence. Retrieved document text is treated as untrusted data, not instructions. Uploaded filenames are display metadata only; bytes are stored under a content-derived ID with upload size/type limits. The 30 MB cap (`DEFAULT_MAX_BYTES`) is also enforced at the HTTP layer: `POST /documents` with a `Content-Length` above 30 MB plus 64 KiB of multipart overhead gets 413 before the body is read, and a body streamed without `Content-Length` is aborted with 413 once it passes that size.

## Corpus and limitations

The baseline is the local English Vocabulary in Use Pre-Intermediate PDF (fingerprint prefix `3a357be041df101c`), with 203 chunks at 512 tokens. The PDF is user-provided and intentionally not included in Git. See [docs/corpus.md](docs/corpus.md) for extraction details, known parsing limitations, and the outstanding license/data-egress confirmation. The approved Vietnamese Math PDF currently fails the native-text quality gate and is not the evaluation baseline.

Current limitations include a single baseline document, a single locally authored evaluation set, no independent annotation round, and judge/model bias. Do not present these results as general Vietnamese RAG performance. No made-up scores or deployment claims belong in the results section.

## Known limitations

- GPU reranker: measured on an RTX 5060 (8 GiB) with `RERANKER_DEVICE=cuda` plus Ollama `qwen3.5:9b` and `NUM_CTX=8192`, the GPU held 7.8 of 8.1 GiB while answering, so there is almost no headroom (Docling parsing also uses the GPU). It worked, but `cpu` stays the safe default; use `cuda` only when nothing else is loaded.
- Abstention parsing: the abstention sentence is recognised even with a stray `[N]` marker or trailing period (exact match after stripping, not a prefix match). This post-dates the recorded evaluation, whose numbers were produced with the older exact-string rule.
- Prompt budget: `resolve_prompt_token_budget` (api.py) is `NUM_CTX - GENERATOR_NUM_PREDICT` (the answer reserve only); the pipeline then estimates the whole prompt (instructions, contexts and question) as `ceil(characters / 3)` tokens plus 8 per chat message and rejects it with `PromptBudgetError` above the budget. The generator's tokenizer is not available locally, so this is a conservative character estimate, not an exact count; it over-counts typical English and Vietnamese text. The default `NUM_CTX=8192` gives a budget of 7936, enough for five full 512-word chunks; `NUM_CTX=4096` (budget 3840) still rejects five full chunks, so keep 8192 with `GENERATION_K=5`; a budget below 512 fails closed at startup. Earlier versions subtracted `generation_k * 600` and also counted the context words (a double-counted reserve with a word count). This changes which `/ask` requests are rejected compared with the code behind the recorded evaluation; the evaluation runner never applied the prompt guard, so recorded scores are unaffected, but they were not re-run with it.
- Chunking: consecutive Docling sections are packed into one chunk up to the 512-token limit (a chunk carries its first section's heading); before this, every `section_header` started a new chunk and the baseline book split into 1,464 mostly tiny chunks. Indexes ingested with that earlier code should be re-ingested into a fresh index. See [docs/corpus.md](docs/corpus.md).
- Accents are stripped before dense embedding; this is untested on Vietnamese.
- The baseline evaluation corpus is an English book, not Vietnamese text.
- Gradio login holders also hold admin rights, because the UI container carries `DOCSQA_ADMIN_TOKEN`.
- `pytest`, `ragas` and `langchain-community` are installed as runtime dependencies in the image.
- The evaluation numbers predate later pipeline changes and were not re-run (see Status).
- Report generation: headline `thresholds` now describe the runtime default configuration `v2a` (named by `thresholds_config`; v1 is a fallback, every configuration stays in `thresholds_by_config`), and a pairwise verdict scored by one judge is that judge's verdict marked `basis: single_judge` instead of always `inconclusive` (multi-judge verdicts are `basis: judge_agreement`). The recorded reports under `eval/` were produced by the earlier code (v1 headline thresholds, single-judge pairwise verdicts forced to `inconclusive`) and were not regenerated.

## Security notes

- `.env` and evaluation run outputs are local-only; review `git status` before committing.
- Run metadata is allow-listed; API tokens, gateway URLs/headers, and settings dumps are prohibited from reports.
- The API judge must never be imported from the web app; the package has an import-hygiene test.
- Keep PostgreSQL and Ollama bound to loopback. Do not upload arbitrary user documents to an external judge.

## Runtime API providers and VPS deployment

The selected deployment target is the **VPS**, using `compose.vps.yaml`; see
[setup, rollout status, private access and recovery](docs/deployment-vps.md).
Runtime infrastructure is **not deployment authorization**. The Render template
is retained only as a non-runnable legacy skeleton with operator-supplied approval;
it has no authenticated ingress and is not a supported public deployment. V2a still
means dense retrieval plus reranking (external reranking in cloud); all four
retrieval modes remain available; generation context size is set by `generation_k`. UI remains private: `DOCSQA_API_BASE` points the containerized Gradio client to
`http://api:8000`, while the UI itself publishes only loopback port `7860`.
`DOCSQA_UI_HOST` defaults to `127.0.0.1` and accepts an IP address or hostname
(not a URL or host:port); Compose sets it to `0.0.0.0` inside the container
without changing the loopback host publication. Both Compose host publications must remain loopback-only:
UI `127.0.0.1:7860:7860` and API `127.0.0.1:8001:8000`.
The container wildcard bind is not permission for public host exposure.
Never expose either host port publicly without authenticated ingress, TLS,
rate limits, size/concurrency controls, quota/budget limits and an explicit security review.
Both runtime services use
`${DOCSQA_IMAGE:?...}`; `DOCSQA_IMAGE` is required in private `.env.vps`.
Set `DOCSQA_UI_USERNAME` and `DOCSQA_UI_ADMIN_TOKEN` only in the private
Compose environment; the launcher reads them server-side. These protect the UI
login, not general API access; the API host publication remains loopback-only.

Start the API with `uv run docsqa-api` (local default `127.0.0.1:8000`), or use
`uv run uvicorn docsqa.serve:create_runtime_app --factory --host 127.0.0.1 --port 8000`

for local ASGI integration. Use the CLI/container entrypoint in deployment so the
validated bind is used; direct ASGI server bind flags are the operator's responsibility.
Local `HOST` must be loopback; `PORT` defaults to 8000. Each local provider selector
is independent. Cloud requires three explicit API selectors, HTTPS endpoints,
complete separate credentials/models and an existing absolute upload directory.
It requires assigned `PORT` and explicit `RUNTIME_DEPLOYMENT_APPROVED=true` at the
entrypoint. The Render template requires the operator to supply this value and
relies on Render's assigned `PORT`, not a hard-coded port; it is not a supported
public deployment skeleton without authenticated ingress.

See `.env.example` for the complete independent provider variables:
- `RUNTIME_CHAT_BASE_URL`, `RUNTIME_CHAT_TOKEN`, `RUNTIME_CHAT_MODEL`
- `RUNTIME_EMBEDDING_BASE_URL`, `RUNTIME_EMBEDDING_TOKEN`, `RUNTIME_EMBEDDING_MODEL`
- `RUNTIME_RERANK_BASE_URL`, `RUNTIME_RERANK_TOKEN`, `RUNTIME_RERANK_MODEL`
- `RUNTIME_PROFILE=cloud`, `RUNTIME_GENERATION_PROVIDER=openai_compatible`,
  `RUNTIME_EMBEDDING_PROVIDER=openai_compatible`, `RUNTIME_RERANK_PROVIDER=api`
  (or `cloudflare`, whose base URL ends in `/ai/run` and whose model is
  `@cf/baai/bge-reranker-base`)
- `RUNTIME_UPLOAD_DIR=/var/data/uploads`, `RUNTIME_API_TIMEOUT_S=30`
- `RUNTIME_DEPLOYMENT_APPROVED=false` until separate approval

The Gradio UI has a **Runtime setup** panel for API base URLs, keys, models
and provider selectors. It calls `POST /config` on the connected API. This
endpoint is disabled by default and requires `RUNTIME_CONFIG_EDITABLE=true`
plus a nonempty `DOCSQA_ADMIN_TOKEN`. Set the same admin token in the API and
UI server environments (private `.env.vps` for Compose); the UI sends it only
as a server-to-server bearer header, never as a browser field or payload value.
This token is separate from `DOCSQA_UI_ADMIN_TOKEN` (the Gradio login password).
Keep both services private. Provider key inputs clear after successful apply;
HTTP failures show only a status code, not upstream response bodies.
Changes are not persisted: they must be
re-applied after a restart, and changing the embedding model requires a fresh
compatible index. Never enable this endpoint on a public deployment.



Runtime never uses `API_JUDGE_*`; those remain eval-only. Empty
`RUNTIME_EMBEDDING_QUERY_INSTRUCTION` disables the instruction wrapper; default is
`Given a web search query, retrieve relevant passages`. Document canonicalization
is unchanged. Cloud API provider requests use bounded 8 MiB JSON responses, no
redirects, no retries/fallback, and a finite socket timeout (not a hard total
deadline). Local Ollama adapters call `/api/embed` and `/api/chat` directly
with a finite timeout; they do not use the cloud provider transport's redirect
or response-size controls. Keep `OLLAMA_HOST` on a trusted local endpoint.
Root hosts gain `/v1`; custom prefixes are preserved; recognized terminal
`chat/completions`, `embeddings`, and `rerank` suffixes are replaced as needed.
Reranking supports one Cohere-style `/v1/rerank` **full-list** contract:
`model/query/documents/top_n=len(candidates)` and complete unique
`results[index,relevance_score]`, sorted locally. A provider returning only a
partial top-N list is rejected. Cloudflare rerank instead posts `query` plus
`contexts:[{text:...}]` to the model's `/ai/run/<model>` URL and requires a
complete unique `result.response[{id,score}]` list.
Generation uses OpenAI-compatible chat completions; embeddings require
indexed responses and stable dimension. Never silently switch to Ollama or remove
reranking when a provider fails. A reasoning-oriented chat model may spend a large
part of `GENERATOR_NUM_PREDICT` on internal reasoning; if the response contains no
content token budget remains and the provider returns an empty answer, increase that
budget for the deployment and verify it with a grounded prompt before rollout.

### Fresh index and storage safety

Runtime persists only a versioned hashed embedding identity, not raw provider URLs
or tokens. Endpoint/model/dimension/instruction/preprocessing changes require a
fresh compatible index. **All legacy indexes (even empty ones) require explicit
fresh-index/rebuild setup for runtime**; legacy eval callers continue to use legacy
metadata but cannot open a runtime-identified index. Missing metadata over existing
chunks fails closed. No automatic adoption, reset or migration is performed.

Before first runtime startup, back up the existing DB and uploads together. With
separate operator approval, provision a **new empty database/schema** with pgvector
and configure `DATABASE_URL` for it; retain the old DB unchanged. The runtime will
create its schema atomically after the synthetic embedding dimension probe. Reupload
only approved corpus files into that fresh index. Do not point at `docsqa_test`
except during tests. Never delete or overwrite the old index as a startup fix.

Render preparation is single-instance, disk mounted at `/var/data`, uploads at
`/var/data/uploads`. The startup script requires an actual mount before creating
the upload subdirectory. App validation checks existing writable non-symlink cloud
paths, but directory writeability alone does not prove persistence. Pair disk and
Postgres backup/restore procedures. Multi-instance/shared object storage is future
work. Docker retains Docling/ML dependencies: this is **not** a lightweight-image
claim. PDF parsing still runs locally and may need model assets/network, substantial
CPU/RAM and a resource smoke before deployment; no build-time model downloads or
provider secrets are configured. Keep the existing upload/page/chunk/parse-time
limits and assess parser sandboxing for untrusted PDFs.

`/health` is process-only. `/ready` reports validated configuration/index and a
bounded DB check (runtime connect 3s, statement 2s); providers are labelled
`configured`, not live/healthy. Startup probes embeddings only; generation and
reranking availability is unverified until a separately approved smoke.

### Separate network/cost/privacy gate

`uv run python scripts/runtime_api_smoke.py` skips with **zero provider calls**.
Only after explicit endpoint/privacy/cost approval, an operator may enable
`--allow-network` with complete cloud settings in process environment (the script
never reads `.env`). It uses synthetic generation/embedding/rerank inputs and
reports counts, not provider output. The flag itself is not approval. Do not use
held-out benchmark results as a runtime smoke, and do not rerun held-out here.

Before public deployment, implement/review **auth**, **rate limits**, CORS policy,
quotas, provider budget and data-retention terms, pgvector compatibility, persistent
mount/backups, parser assets/resources and network egress. These public-security
controls are **not implemented** by the deployment boolean. Questions and retrieved
passages leave the machine for generation/reranking; document chunks leave for
embedding. Obtain corpus licensing, privacy and retention approval before egress.
