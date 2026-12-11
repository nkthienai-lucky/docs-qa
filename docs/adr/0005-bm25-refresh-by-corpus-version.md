# ADR-0005: Refresh the in-memory BM25 index by a transactional `corpus_version`

- Status: Accepted
- Date: 2026-11-30 (commit `920796e`, PR #2, "perf(bm25): refresh the index
  only when a corpus fingerprint changes")
- Evidence: `src/docsqa/store.py` (`corpus_version` table,
  `_BUMP_CORPUS_VERSION`, `corpus_fingerprint`), `src/docsqa/bm25.py`
  (`BM25Index.from_store`, `refresh_from_store`), `src/docsqa/retrieval.py`
  (`HybridRetriever`), `tests/test_bm25.py`, `tests/test_store.py`,
  `tests/test_retrievers.py`

## Context

The hybrid configurations (`v2b`, `v2b_norerank`) need BM25 over the same
chunks that pgvector holds (ADR-0001). BM25 is computed in process with
`rank_bm25`, so the index lives in memory and must follow uploads and deletes.
Before this change, `HybridRetriever` refreshed the index on **every** `v2b`
query by re-reading every chunk in a `REPEATABLE READ` snapshot (commit
message of `920796e`), i.e. query cost grew with corpus size even when
nothing had changed.

## Options considered

1. Keep the full snapshot read on every query (always correct, O(corpus)).
2. Rebuild on a timer or on an in-process event after ingest — misses writes
   from another process and adds staleness.
3. Keep BM25 in PostgreSQL (full-text search) — a different ranking function
   from the evaluated `rank_bm25` with Vietnamese syllable bigrams.
4. A cheap change marker written by the database transaction itself.

The commit records the problem with option 1 and the design of option 4;
options 2 and 3 are listed for comparison and are not discussed there.

## Decision

Option 4. `ensure_schema()` creates a single-row `corpus_version` table.
`upsert_document()` and `delete_document()` bump it **in the same transaction**
as the chunk writes. `corpus_fingerprint()` returns
`(version, document count, total chunk count)` from one small query; the counts
are a second guard against a writer that bypassed `VectorStore`.
`refresh_from_store()` compares the fingerprint (scoped to the requested
`doc_ids`) and re-reads chunks only when it changed. The fingerprint is read
**before** the snapshot, so a racing write can cause one extra rebuild but
never a missed one. Stores without `corpus_fingerprint` keep the previous
full-snapshot comparison.

## Consequences

- An unchanged corpus costs one tiny query per hybrid request instead of a
  full chunk read.
- Correctness relies on every write going through `VectorStore` (or bumping
  the version); the count guard catches some, not all, out-of-band writes.
- After a change, the next hybrid query pays for a full rebuild and
  re-tokenisation while holding the index lock.
- The index is per process; multiple API replicas would each hold and rebuild
  their own copy (the deployment is single-instance).
