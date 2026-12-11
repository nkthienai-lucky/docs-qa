# ADR-0001: PostgreSQL + pgvector as the only store, no separate vector database

- Status: Accepted
- Date: 2026-11-16 (commit `445ae80`, "feat: add Ollama embedder and pgvector store")
- Evidence: `src/docsqa/store.py`, `tests/test_store.py` (integration tests
  against a real `docsqa_test` database), `compose.vps.yaml` (`db` service,
  `pgvector/pgvector:pg17`)

## Context

The application stores, per uploaded PDF, a document row, its page-aware
chunks (text, page range, section) and one embedding per chunk. Answers must
cite chunks by ID, and an upload or delete must never leave vectors that point
at missing text, or text without vectors. The project is a single-instance
deployment on one VPS.

The commit that introduced the store does not record why a separate vector
database was not used; the rationale below is reconstructed from code.

## Options considered

1. **PostgreSQL with the pgvector extension** — chunks and their `vector(dim)`
   column in the same table as the text and metadata.
2. **A dedicated vector database** (e.g. Qdrant, Chroma, Weaviate) next to a
   relational or file store for documents and metadata.
3. **An in-process index** (e.g. FAISS) persisted to files.

## Decision

Option 1. `VectorStore.ensure_schema()` creates the `vector` extension and the
`documents`, `chunks` (with `embedding vector(dim)` and an HNSW
`vector_cosine_ops` index), `index_meta` and `corpus_version` tables.
`upsert_document()` writes the document row, deletes the old chunks and inserts
the new chunks with their vectors in **one transaction**; chunks reference
documents with `ON DELETE CASCADE`. Filtered vector search uses
`hnsw.iterative_scan = strict_order` (pgvector >= 0.8.0) so a `doc_ids` filter
does not silently truncate the candidate list.

## Consequences

- Text, metadata and vectors are consistent by construction (one ACID
  transaction), which the citation contract (ADR-0002) relies on.
- One stateful service to run, back up and restore: the README asks for the
  database and the upload directory to be backed up together, and the VPS
  rollouts recorded in `docs/deployment-vps.md` took a single database dump.
- The same transaction can bump `corpus_version` (ADR-0005), which a separate
  vector store could not do atomically.
- The embedding dimension is fixed per index (`vector(dim)`); changing the
  embedding model, endpoint or preprocessing requires a fresh index, enforced
  by the stored embedding identity in `index_meta`.
- BM25 is not done in PostgreSQL; it is a separate in-memory `rank_bm25` index
  (see ADR-0005).
- Scaling beyond one PostgreSQL instance, and very large corpora, were not
  evaluated; the measured baseline is one book of 203 chunks.
