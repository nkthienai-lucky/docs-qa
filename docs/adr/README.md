# Architecture decision records

Short records of decisions that exist in the code, each dated with the commit
that introduced it. Where the original rationale was not written down, the
record says so ("rationale reconstructed from code") instead of inventing one.
New records start from [0000-template.md](0000-template.md).

| ADR | Decision | Date |
| --- | --- | --- |
| [0001](0001-postgresql-pgvector-as-the-only-store.md) | PostgreSQL + pgvector as the only store, no separate vector database | 2026-11-16 |
| [0002](0002-fixed-abstention-sentence-and-citation-contract.md) | Fixed abstention sentence and a strict `[N]` citation contract | 2026-11-16 |
| [0003](0003-v2a-as-runtime-default.md) | V2a (dense + cross-encoder rerank) as the runtime default | 2026-11-19 |
| [0004](0004-loopback-only-port-publishing.md) | Loopback-only host port publishing in Docker Compose | 2026-11-20 |
| [0005](0005-bm25-refresh-by-corpus-version.md) | Refresh the in-memory BM25 index by a transactional `corpus_version` | 2026-11-30 |
| [0006](0006-reject-oversized-uploads-in-asgi-middleware.md) | Reject oversized uploads with 413 in ASGI middleware | 2026-11-30 |
