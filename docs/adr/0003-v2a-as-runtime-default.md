# ADR-0003: V2a (dense + cross-encoder rerank) as the runtime default

- Status: Accepted
- Date: 2026-11-19 (commit `0f04057`, "test: lock v2a runtime defaults", which
  changed `AskRequest.config` from `"v1"` to `"v2a"`)
- Evidence: `src/docsqa/api.py` (`AskRequest.config = "v2a"`, retriever map),
  `src/docsqa/pipeline.py` (`Pipeline.ask(config="v2a")`),
  `tests/test_api.py::test_ask_applies_v2a_default_and_preserves_explicit_v1`,
  `eval/protocol-v2/README.md`, `eval/protocol-v2/report-final-rerun-gpu-api/`

## Context

The project implements four retrieval configurations and evaluates them on a
frozen protocol (`eval/protocol-v2/`, 44 questions, dev / held-out split):

- `v1`: dense vector retrieval (pgvector), top 5;
- `v2a`: 50 dense candidates reranked by a cross-encoder
  (`BAAI/bge-reranker-v2-m3` locally, an API or Cloudflare reranker in cloud),
  top 5;
- `v2b`: BM25 + dense fused with reciprocal-rank fusion, then reranked;
- `v2b_norerank`: the same fusion without reranking.

One of them has to be what `/ask` and the UI use when the caller does not
choose. On the dev split, the primary judge's pairwise comparison of `v2a`
against `v1` reported `no_detectable_difference` on the recorded metrics.

## Options considered

1. `v1` — simplest and cheapest (no reranker model or reranker API call).
2. `v2a` — adds a reranking stage over a wider candidate set.
3. `v2b` — hybrid lexical + dense, the most moving parts.

## Decision

`v2a` is the default for the API, the pipeline and the UI; `v1`, `v2b` and
`v2b_norerank` stay selectable per request for comparison and compatibility.
Because the dev data did not show a difference, this is a **documented choice,
not a result the data selected** (README "Status").

The reason for preferring `v2a` over `v1` is not written down beyond that; the
repository's own records also disagree on timing: the final report says `v2a`
was predeclared from dev tuning before the held-out run, while
`eval/protocol-v2/README.md` says historical documentation disagrees on whether
it was predeclared or chosen after the held-out rerun. `build_report()` now
takes an explicit `default_config` so future reports cannot inherit that
ambiguity.

## Consequences

- Every default request pays for reranking 50 candidates: CPU by default, CUDA
  opt-in (an RTX 5060 8 GiB measurement left almost no VRAM headroom, see
  README "Known limitations"), or a reranker API call in the cloud profile.
- The runtime needs a reranker configured even though `v1` would work without
  one; a reranker failure is not silently replaced by `v1`.
- The evaluation report's headline thresholds follow the runtime default
  (`RUNTIME_DEFAULT_CONFIG`, pinned to `AskRequest`'s default by a test).
- Revisit when a larger or independently annotated evaluation set exists.
