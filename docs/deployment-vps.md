# VPS deployment

The selected target is Docker Compose on the VPS, not Render. The checked-in
Render template is a non-runnable legacy skeleton, not a supported deployment:
`RUNTIME_DEPLOYMENT_APPROVED` must be supplied by the operator and it does not
add authentication. Do not use it to publish the API.

## Current rollout (2026-11-23)

The owner authorized publishing the UI using the same Instabox port-publishing
mechanism as chatbot. Live UI:
https://7860-agq6otltm62zc637i56zq7yvem.instabox.tech

Only UI port 7860 is published; API port 8001 and PostgreSQL are not.
Instabox terminates HTTPS and routes to the loopback-published UI. Gradio
login remains mandatory. Public checks confirmed HTTP 200 for the login page,
HTTP 401 for the **Gradio UI's** unauthenticated `/config` (not the API's
internal `/config`), and successful authenticated access without admin secrets
in browser configuration. This is an operator-only
published service, not an anonymous or multi-tenant product. The URL works
while the sandbox runs; it is not an uptime guarantee. Chatbot publishing
on port 8080 was left unchanged.

On the VPS, inspect or disable publication with:

```sh
instabox-port list
instabox-port unpublish 7860
```

Earlier verified deployment used `DOCSQA_IMAGE=docsqa-vps:production-cpu`.
The current image is documented in the 2026-11-25 rollout section below. Use
`DOCSQA_IMAGE` from the private `.env.vps` as the source of truth; older tags in
this file are historical, not the active rollout.
API, Gradio UI and PostgreSQL are healthy. A synthetic one-page native-text
PDF was parsed in 23.67 seconds, embedded, and answered correctly by V1, V2a
and V2b with page-1 citations. After API restart, deduplicated upload and all
three answers passed again. No held-out evaluation or private corpus was used.

Gradio login and authenticated configuration rebuild were tested; missing
admin credentials were rejected and admin secrets were absent from browser
configuration. Runtime UI changes remain process-local and disappear on restart;
operator changes to private `.env.vps` remain the durable configuration source.
This remains single-process operation, not a public multi-tenant release.
Rate/budget controls, a backup restore drill, large-PDF resource testing and
isolated PostgreSQL integration tests remain outstanding production work.
The API itself has no general user authentication: never expose it publicly.

## Rollout refresh (2026-11-25)

The private VPS runtime was returned to service with a replacement Cloudflare
account for Workers AI embeddings and reranking, while chat generation was moved
to an OpenAI-compatible Cent-AI endpoint. If the embedding endpoint changes
again, recheck the versioned embedding identity before startup instead of
letting a fresh-index mismatch stop the API.

The reasoning-oriented free chat model needed `GENERATOR_NUM_PREDICT=4096`;
the earlier 256-token budget produced empty content on longer grounded prompts
and surfaced as HTTP 502. Credentials remain only in private `.env.vps` and are
not repeated here. A thin image layer `docsqa-vps:product-prompt` added the
multi-chunk citation instruction without rebuilding the 3.24 GB base image.

Production verification: `/health`, `/ready`, the published UI, API, UI,
PostgreSQL and the separate chatbot containers all returned healthy/running
statuses. A 15-case document golden replay on the production `v2a` pipeline
returned grounded answers for all answerable cases and abstained on the single
unanswerable case; `v1`, `v2b` and `v2b_norerank` were also replayed without
HTTP errors. Re-uploading an existing PDF was deduplicated in about 1 ms and did
not change the document count. This is a single-operator smoke/quality check,
not an uptime, cost-rate or public multi-tenant guarantee.

CPU Torch and Torchvision must both use matching CPU wheels. Real ingestion
found a broken non-CPU Torchvision distribution; the active image replaces it
with `0.29.2+cpu` alongside Torch `2.15.0+cpu`. The Dockerfile now checks image
processor import and executes the NMS operator before accepting a new image.
The active layered image retains the original large dependency base; this is
not a dependency-size reduction. Root free space was 3.6 GB; `/data` 14 GB.
Observed post-smoke memory was approximately API 417 MiB, UI 109 MiB, DB 51 MiB;
these are idle snapshots, not peak parser memory.
Pre-change backup: `/data/docsqa/backups/docsqa-before-production-hardening.dump`.

- Both API and UI require `DOCSQA_IMAGE` in private `.env.vps`; there is no
  default image tag. Set it to the validated immutable tag used for the rollout.
  This configuration change does not certify a new rollout. The API publishes only
  `127.0.0.1:8001`; the separate Gradio UI publishes only `127.0.0.1:7860`.
  Both host bindings remain loopback-only; Instabox publishes only the UI.
- `docsqa-db-1` is healthy on the internal Compose network with no published
  database port. Pre-start backup: `/data/docsqa/backups/docsqa-before-cloudflare.dump`.
- Provider credentials belong only in the private `.env.vps` file. Do not put
  credentials, tokens, or token-bearing URLs in this document or command history.
  Rotate any credential that has been exposed outside the private environment.
- `RUNTIME_DEPLOYMENT_APPROVED=true` and `RUNTIME_CONFIG_EDITABLE=true` should
  remain private-operator settings. The UI login is configured server-side with
  `DOCSQA_UI_USERNAME` and `DOCSQA_UI_ADMIN_TOKEN`; neither is sent as a UI
  input or committed to the repository. Runtime setup additionally requires
  `DOCSQA_ADMIN_TOKEN` shared by the API and UI server environments; the UI
  attaches it as a server-to-server bearer header for `POST /config` only.
  It is separate from the UI login password and never becomes a browser field.
- No document upload or provider-cost/privacy approval is implied by this file.
  Existing chatbot services remain outside this Compose project.

## Rollout refresh (2026-11-30)

- Deployed commit `920796e` (`main` after PR #1 and #2) as the thin layer
  `docsqa-vps:920796e`, built `FROM docsqa-vps:product-prompt` with the source
  tarball added to `site-packages` (the same method as the earlier `*-layer`
  directories under `/data/docsqa/app`). Build took seconds and used no extra
  root-disk space (`/` stayed at 3.6 GB free).
- **`/data/docsqa/app` is not a git repository** on the VPS, so `git pull` there
  fails; source reaches the host as tarballs. A full `docker build` of the
  Dockerfile was avoided on purpose: `pyproject.toml`/`uv.lock` changed (four
  directly-used dependencies were declared, all already present in the base
  image), which would rebuild the ~3 GB dependency layer with only 3.6 GB free
  on `/`. Do that only after freeing root-disk space.
- `DOCSQA_IMAGE` in private `.env.vps` now points at `docsqa-vps:920796e`; the
  previous value was backed up (mode 0600) as `.env.vps.before-920796e-*`.
  **Rollback:** set `DOCSQA_IMAGE=docsqa-vps:product-prompt` and rerun the
  `docker compose ... --profile runtime up -d --wait` command.
- Verified after the rollout: API, UI and DB healthy; `/health` and `/ready`
  OK (index identity unchanged, four existing documents intact); one grounded
  question answered with citations and one out-of-scope question abstained;
  no errors in the API log.
- The VPS `compose.vps.yaml` still differs from the repository copy (the UI
  service loads the whole `.env.vps` and the image has a default tag). It was
  not changed in this rollout; align it deliberately, after confirming
  `DOCSQA_ADMIN_TOKEN` is present in `.env.vps`.

## ProxyLLM gateway probe (2026-11-20)

Checked `https://api.proxyllm.eu/v1` against the public API. `/v1/models`
lists `claude-sonnet-5-5` and `claude-opus-5-5` among chat models, but the
pricing/model page describes `claude-sonnet-5-5` as an **alias backed by
GPT 6 Luna**, so the model ID alone does not prove Anthropic Sonnet inference.
The API reference documents `POST /v1/chat/completions` with Bearer auth only.
Direct unauthenticated POST probes returned 404 for both `/v1/embeddings` and
`/v1/rerank`; no Cohere-style rerank or OpenAI-compatible embedding endpoint is
documented. Therefore this gateway **cannot cover all three runtime roles** as
the current application requires without separately verified endpoint support.
Correction: the previous 401 probe did not establish validity of the supplied
key because the probe could have used an empty environment value. No claim
about that key's validity is supported. Treat pasted credentials as exposed
and rotate them. No corpus
text was sent to the gateway.

Consequence: ProxyLLM can be considered only for chat/generation (after a valid
key is configured privately and the model's true identity/data terms are
accepted). Embedding still requires a separate vector endpoint and rerank a
separate full-list endpoint, or adapter changes plus explicit quality/cost
evaluation. See `README.md` for the three-provider requirement.

## Footprint experiments (2026-11-20)

These are isolated packaging spikes, not deployed replacements. No parser,
embedding identity or evaluation baseline was changed.

| Variant | Measured footprint | Verification | Limitation |
| --- | --- | --- | --- |
| Current CPU deployment image | Docker reports 3.23 GB; virtualenv 1,929 MiB | Offline Torch/Docling/API/UI imports | Includes unnecessary UI/evaluation/local-reranker dependencies |
| API-only experiment | Docker reports 346 MB (includes uv and Python, excludes mounted application source) | Offline API import and creation of all 9 routes | No PDF parser; not a working upload deployment |
| Docling retained, UI/eval/local-reranker removed | Virtualenv 1,392 MiB; final image not built/measured | Offline Docling import and creation of all 9 routes | Still carries Torch/OpenCV; parsing quality, memory and model assets not exercised |

The current virtualenv's largest directories include Torch 714 MiB, Gradio
185 MiB, PyArrow 163 MiB and combined OpenCV directories about 152 MiB.
Directory byte totals and Docker image reporting use different accounting;
do not subtract them to claim a final image size or filesystem reclamation.

The retained-parser spike exported frozen requirements with `uv export --prune`
for `gradio`, `ragas`, `sentence-transformers`, `langchain-community` and `pytest`.
It retained Docling/Transformers, removed CUDA/NVIDIA/Triton packages and installed
matching CPU Torch as in the existing Dockerfile. The API-only spike additionally
pruned Docling and Transformers. Both need **explicit python-multipart==0.0.33**
from the existing lock: uploads currently receive it transitively via Gradio.
Simply pruning Gradio without adding multipart makes route creation fail.
Do not promote the experimental requirement files without declaring production
extras/dependency groups and verifying them against the lock.

Recommended order:

1. Package an API+Docling extra separately from UI/eval/local inference. Preserve
   current parsing behavior; build and measure the actual image before switching.
2. For substantial savings, assess API-only serving with separately operated
   Docling ingestion, or an explicitly selected native-text parser. The former
   needs an authenticated ingestion protocol; the latter changes extraction and
   requires page/citation/quality regression tests, explicit index provenance and
   a scan/OCR policy. Neither is implemented by these spikes.
3. Do not rewrite this established Python evaluation project merely to reduce
   image size. Future repositories default to Rust, but model/parser assets must
   still be accounted for independently.

No runtime RSS, peak build disk, parser model cache size, PDF parse latency or
end-to-end provider availability was measured in this experiment. Root storage
is the bottleneck (about 3 GB free during the experiments); avoid additional full
image builds there without capacity checks. Experimental files are local to the
VPS under `/data/docsqa/experiments`; they contain no provider credentials.

## Files and storage

Deployment directory: `/data/docsqa/app`. Private environment:
`/data/docsqa/app/.env.vps` (mode 0600; never print, commit or copy into an image).
A fresh DB password is generated on the server. Do not replace it once the DB
has been initialized without an explicit password rotation procedure.

Persistent bind mounts on the VPS `/data` disk:

| Host | Container | Purpose |
| --- | --- | --- |
| `/data/docsqa/postgres` | `/var/lib/postgresql/data` | PostgreSQL 17 |
| `/data/docsqa/uploads` | `/var/data` | PDF uploads in `uploads/` |
| `/data/docsqa/model-cache` | `/home/docsqa/.cache` | Parser/model cache |

Upload/cache parents are owned by UID/GID 10001. The API runs non-root and its
startup script still requires `/var/data` to be an actual mount. Do not loosen
that check. Parser assets are not downloaded at build time; their resource,
network and license requirements must be verified before accepting documents.

## Complete private configuration

Edit `.env.vps` on the server, not in chat. Set the following nine independent
provider values (chat/embedding use OpenAI-compatible APIs, rerank uses the
full-list Cohere-style contract documented in README):

```text
RUNTIME_CHAT_BASE_URL
RUNTIME_CHAT_TOKEN
RUNTIME_CHAT_MODEL
RUNTIME_EMBEDDING_BASE_URL
RUNTIME_EMBEDDING_TOKEN
RUNTIME_EMBEDDING_MODEL
RUNTIME_RERANK_BASE_URL
RUNTIME_RERANK_TOKEN
RUNTIME_RERANK_MODEL
```

Select the embedding query instruction appropriate for the model via
`RUNTIME_EMBEDDING_QUERY_INSTRUCTION`; empty disables the default wrapper.
Retain the generated `DATABASE_URL` pointing at Compose host `db` and the
matching `POSTGRES_PASSWORD`. Never reuse eval judge credentials implicitly.

Only after approving provider costs/privacy and synthetic startup calls, set
`RUNTIME_DEPLOYMENT_APPROVED=true`. Startup immediately makes an embedding
probe. Actual corpus upload requires separate licensing/data-egress approval.

Run commands from `/data/docsqa/app`:

```sh
docker compose --env-file .env.vps -f compose.vps.yaml up -d --wait db
docker compose --env-file .env.vps -f compose.vps.yaml --profile runtime up -d --wait
curl --fail http://127.0.0.1:8001/health
curl --fail http://127.0.0.1:8001/ready
```

`/health` is process-only; `/ready` validates DB/index configuration, not live
chat/rerank service health. Use the explicit synthetic provider smoke only after
network/cost approval. Do not use held-out evaluation as a deployment smoke.

## Private access

The API and Gradio UI publish **only loopback ports** on the VPS:
`127.0.0.1:8001` for the API and `127.0.0.1:7860` for the UI. Use SSH
port forwarding or an already-authenticated private gateway. For example, from
a trusted workstation, forward the UI port with:

```sh
ssh -N -L 7860:127.0.0.1:7860 -p <ssh-port> <user>@<vps-host>
```

Then open `http://127.0.0.1:7860` locally and sign in with the credentials
configured in the private VPS environment. Do not put a real host, username,
port, or token in tracked documentation. Port 8080 belongs to the existing
chatbot; do not change its containers or proxy. Never change either DocsQA
**host publication** to `0.0.0.0` without authenticated ingress, rate/size/concurrency
controls, TLS, quota/budget limits and a security review. Inside the UI container,
Compose sets `DOCSQA_UI_HOST=0.0.0.0` so Docker forwarding can reach Gradio;
this does not publish it publicly. Outside Compose the validated UI bind defaults
to `127.0.0.1`; use an IP address or hostname, not a URL or host:port.

## Build, updates and rollback

```sh
docker build --progress plain -t docsqa-vps:pending .
# After validation, promote the immutable tag and set DOCSQA_IMAGE to it in
# private .env.vps; both Compose services require this explicit selection.
```

The multi-stage image exports frozen application dependencies and substitutes
only Torch's matching CPU distribution; CUDA/NVIDIA/Triton packages are excluded.
Local GPU development continues to use the original `uv.lock`. Verify Torch,
Docling and API imports after every image build. Retain a previous immutable
image tag before an update. Roll API and UI back to the **same** tag and recreate
both services together, then recheck `/health`, `/ready`, UI login and one API
call. Do not roll back onto an incompatible embedding identity or reset tables
to fix startup.

The VPS root filesystem is small. Monitor `df -h / /data` and `docker system df`
before builds; Docker layers remain on root. Do not globally prune images/cache
or move the Docker daemon because other services share it.

## Backup and recovery

Before ingest/update, stop the API to keep PDFs and database consistent. Back up
Postgres using `pg_dump` (custom format), then archive the uploads tree and record
the image/model configuration. Store encrypted backups off the VPS; `/data` is
not itself a backup. Restore to a separate database and upload directory, check
embedding identity and readiness, then switch configuration. Never run
`docker compose down -v`, delete bind mounts, or reset an existing index as an
automatic repair. VPS lifetime and `/data` retention remain hosting-provider
contracts, not guarantees made by this repository.


The Gradio UI is a separate `ui` service using the same configurable image
(`${DOCSQA_IMAGE:?...}`) as the API. It reaches the API over the private
Compose network at
`http://api:8000`; only the host loopback port `7860` is published. Set both
`DOCSQA_UI_USERNAME` and `DOCSQA_UI_ADMIN_TOKEN` in private `.env.vps`, plus
`DOCSQA_ADMIN_TOKEN` when runtime configuration editing is enabled. The UI
needs that token only for server-to-server `POST /config`. The launcher reads
the login values server-side and passes them to Gradio; they are not
browser fields and are never stored in tracked files. The login variables are
required together.

The login protects the UI only, not general API routes. Runtime configuration
requires both `RUNTIME_CONFIG_EDITABLE=true` and a nonempty `DOCSQA_ADMIN_TOKEN`
in private `.env.vps`, which both services load. The UI sends that token only in
the `/config` Authorization header; it is not returned to the browser. Provider
key inputs clear after successful apply, and HTTP errors display only their
status code, never upstream bodies. Keep the API host publication loopback-only
and access it through the same private tunnel/gateway. Do not enable runtime
configuration editing on a public deployment.
