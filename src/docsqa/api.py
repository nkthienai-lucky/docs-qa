from __future__ import annotations

import hmac
import ipaddress
import os
import re
import threading
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, StringConstraints

from .api_rerank import RerankerError
from .cloudflare_rerank import CloudflareRerankError
from .corpus import doc_id_from_bytes
from .embedding import EmbeddingError
from .generation import GeneratorError
from .ingest import IngestError, ingest_pdf
from .pipeline import AnswerResponse, Pipeline
from .settings import Settings
from .store import EmbedderMeta, VectorStore
from .uploads import (
    DEFAULT_MAX_BYTES,
    UploadGuardStore,
    UploadRejected,
    sanitize_filename,
    validate_upload,
)

HOST = "127.0.0.1"
MAX_UPLOAD_BYTES = DEFAULT_MAX_BYTES
MAX_QUESTION_LENGTH = 8000
MAX_DOC_IDS = 100
# Frozen V1 ingestion settings (docs/corpus.md): 512-token chunks with 64
# overlap. The 900s parse budget matches the approved 265-page baseline;
# parse_pdf's 300s default would reject it during cold model startup.
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
PARSE_TIMEOUT_S = 900
_CONFIGURABLE_KEYS = {
    "runtime_generation_provider",
    "runtime_embedding_provider",
    "runtime_rerank_provider",
    "runtime_chat_base_url",
    "runtime_chat_token",
    "runtime_chat_model",
    "runtime_embedding_base_url",
    "runtime_embedding_token",
    "runtime_embedding_model",
    "runtime_rerank_base_url",
    "runtime_rerank_token",
    "runtime_rerank_model",
    "runtime_embedding_query_instruction",
    "runtime_api_timeout_s",
}


class AskRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH
        ),
    ]
    config: Annotated[str, Field(max_length=64)] = "v2a"
    doc_ids: (
        Annotated[
            list[Annotated[str, Field(min_length=1, max_length=128)]],
            Field(max_length=MAX_DOC_IDS),
        ]
        | None
    ) = None


class DocumentOut(BaseModel):
    doc_id: str
    source: str
    chunk_count: int
    skipped: bool


def create_app(
    pipeline: Pipeline, store: VectorStore, data_dir: Path, configurator=None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            with app.state.runtime_lock:
                if getattr(app.state, "owns_store", False):
                    app.state.store.close()

    app = FastAPI(title="docs-qa", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.store = store
    app.state.owns_store = False
    app.state.runtime_lock = threading.RLock()
    ingestion_gate = threading.Lock()

    def serialized(handler):
        @wraps(handler)
        def locked(*args, **kwargs):
            # Cover provider calls and final lookups, not just state snapshots.
            with app.state.runtime_lock:
                return handler(*args, **kwargs)

        return locked

    def single_ingestion(handler):
        @wraps(handler)
        def guarded(*args, **kwargs):
            if not ingestion_gate.acquire(blocking=False):
                raise HTTPException(409, "document ingestion already in progress")
            try:
                return handler(*args, **kwargs)
            finally:
                ingestion_gate.release()

        return guarded

    from fastapi.responses import JSONResponse

    async def provider_error(request, error):
        return JSONResponse(
            status_code=502, content={"detail": "provider request failed"}
        )

    for error_type in (
        GeneratorError,
        EmbeddingError,
        RerankerError,
        CloudflareRerankError,
    ):
        app.add_exception_handler(error_type, provider_error)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        # Pydantic details include input, context and attacker-controlled field names.
        return JSONResponse(status_code=422, content={"detail": "invalid request"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    @serialized
    def ready():
        index_validated = bool(getattr(app.state, "runtime_index_validated", False))
        initialized = (
            bool(getattr(app.state, "runtime_initialized", False)) and index_validated
        )
        database_ready = False
        if initialized:
            try:
                database_ready = app.state.store.check_ready()
            except Exception:  # noqa: BLE001 — readiness must not leak DB diagnostics
                database_ready = False
        state = {
            "config": "validated" if initialized else "unverified",
            "index": "validated" if index_validated else "unverified",
            "database": "ready" if database_ready else "unavailable",
            "providers": "configured" if initialized else "unverified",
        }
        return JSONResponse(
            status_code=200 if initialized and database_ready else 503, content=state
        )

    @app.post("/config")
    @serialized
    def configure_runtime(request: Request, payload: dict[str, Any]) -> dict[str, str]:
        if os.environ.get("RUNTIME_CONFIG_EDITABLE", "").lower() != "true":
            raise HTTPException(403, "runtime configuration is disabled")
        expected = os.environ.get("DOCSQA_ADMIN_TOKEN", "")
        authorization = request.headers.get("Authorization", "")
        scheme, _, credential = authorization.partition(" ")
        if (
            not expected.strip()
            or scheme.lower() != "bearer"
            or not hmac.compare_digest(
                credential.encode("utf-8"), expected.encode("utf-8")
            )
        ):
            raise HTTPException(403, "runtime configuration requires admin credentials")
        client = request.client.host if request.client else ""
        try:
            address = ipaddress.ip_address(client)
            allowed = address.is_loopback or address.is_private
        except ValueError:
            allowed = client == "localhost"
        if not allowed:
            raise HTTPException(403, "runtime configuration requires a private client")
        if configurator is None:
            raise HTTPException(503, "runtime configurator unavailable")
        clean = {}
        for key, value in payload.items():
            if (
                key not in _CONFIGURABLE_KEYS
                or not isinstance(value, str)
                or len(value) > 1024
            ):
                raise HTTPException(400, "invalid runtime configuration")
            clean[key] = value
        try:
            configurator(clean)
        except Exception:  # noqa: BLE001 — provider diagnostics may contain secrets
            raise HTTPException(400, "runtime configuration rejected") from None
        return {"status": "configuration updated"}

    @app.get("/documents")
    @serialized
    def documents() -> list[dict[str, Any]]:
        return [
            {"doc_id": d.doc_id, "source": d.source, "chunk_count": d.chunk_count}
            for d in app.state.store.list_documents()
        ]

    @app.post("/documents", status_code=201, response_model=DocumentOut)
    @single_ingestion
    @serialized
    def upload(file: Annotated[UploadFile, File()]) -> DocumentOut:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        try:
            validate_upload(data, max_bytes=MAX_UPLOAD_BYTES)
        except UploadRejected as error:
            raise HTTPException(error.status_code, str(error)) from error
        doc_id = doc_id_from_bytes(data)
        display_name = sanitize_filename(file.filename, f"{doc_id}.pdf")
        display_name = re.sub(r"[\x00-\x1f\x7f<>:\"|?*]", "_", display_name)[:255]
        if not display_name.lower().endswith(".pdf"):
            display_name += ".pdf"
        data_dir.mkdir(parents=True, exist_ok=True)
        stored = data_dir / f"{doc_id}.pdf"
        stored.write_bytes(data)
        active_store = app.state.store
        embedder = next(iter(app.state.pipeline.retrievers.values())).embedder
        guard = UploadGuardStore(active_store, source=display_name)
        ingest_succeeded = False
        try:
            try:
                result = ingest_pdf(
                    stored,
                    guard,
                    embedder,
                    size=CHUNK_SIZE,
                    overlap=CHUNK_OVERLAP,
                    timeout_s=PARSE_TIMEOUT_S,
                )
            except UploadRejected as error:
                raise HTTPException(error.status_code, str(error)) from error
            except IngestError as error:
                raise HTTPException(422, str(error)) from error
            ingest_succeeded = True
        finally:
            if not ingest_succeeded:
                stored.unlink(missing_ok=True)
        info = {d.doc_id: d for d in active_store.list_documents()}.get(doc_id)
        return DocumentOut(
            doc_id=result.doc_id,
            source=info.source if result.skipped and info else display_name,
            chunk_count=info.chunk_count if info else result.n_chunks,
            skipped=result.skipped,
        )

    @app.post("/ask")
    @serialized
    def ask(request: AskRequest) -> AnswerResponse:
        if request.config not in app.state.pipeline.retrievers:
            raise HTTPException(
                400, f"unknown retrieval configuration: {request.config}"
            )
        return app.state.pipeline.ask(
            request.question, config=request.config, doc_ids=request.doc_ids
        )

    return app


def build_runtime_state(settings):
    from . import runtime
    from .bm25 import BM25Index
    from .pipeline import Pipeline
    from .retrieval import HybridRetriever, RerankRetriever, VectorRetriever

    store = None
    try:
        components = runtime.build_runtime_components(settings)
        embedder = components.embedder
        embedder.embed_documents(["runtime dimension probe"])
        identity = runtime.runtime_index_identity(settings, embedder)
        store = VectorStore(
            settings.database_url,
            EmbedderMeta(embedder.model, embedder.backend, embedder.dim, identity),
            connect_timeout=3,
            statement_timeout_ms=2000,
        )
        store.ensure_schema()
        vector = VectorRetriever(store, embedder, top_k=50)
        bm25 = BM25Index.from_store(store)
        retrievers = {
            "v1": VectorRetriever(store, embedder, top_k=5),
            "v2a": RerankRetriever(vector, components.reranker, candidates=50, top_k=5),
            "v2b": HybridRetriever(
                vector,
                bm25,
                store,
                reranker=components.reranker,
                candidates=50,
                top_k=5,
            ),
            "v2b_norerank": HybridRetriever(
                vector, bm25, store, reranker=None, candidates=50, top_k=5
            ),
        }
        pipeline = Pipeline(
            retrievers,
            components.generator,
            final_k=5,
            generation_k=settings.generation_k,
        )
        return pipeline, store
    except Exception:
        if store is not None:
            try:
                store.close()
            except Exception:  # noqa: BLE001, S110 — cleanup errors must not leak credentials
                pass
        raise


def build_runtime_app(settings: Settings) -> FastAPI:
    from . import runtime

    try:
        pipeline, store = build_runtime_state(settings)
        failed = False
    except Exception:  # noqa: BLE001 — startup failures may contain credentials
        failed = True
    if failed:
        raise runtime.RuntimeConfigurationError(
            "runtime initialization failed; verify configuration and fresh index"
        ) from None

    current_settings = settings.model_copy(deep=True)

    def configurator(clean: dict[str, str]) -> None:
        nonlocal current_settings
        app = extractor["app"]
        with app.state.runtime_lock:
            values = current_settings.model_dump()
            for side in ("chat", "embedding", "rerank"):
                url_key, token_key = f"runtime_{side}_base_url", f"runtime_{side}_token"
                previous = values[url_key]
                previous = previous.get_secret_value() if previous is not None else None
                if (
                    url_key in clean
                    and clean[url_key] != previous
                    and not clean.get(token_key, "").strip()
                ):
                    raise ValueError(
                        "endpoint changes require an explicit replacement credential"
                    )
            values.update(clean)
            updated = Settings(_env_file=None, **values)
            new_pipeline, new_store = build_runtime_state(updated)
            old_store = app.state.store
            app.state.pipeline = new_pipeline
            app.state.store = new_store
            current_settings = updated
            app.state.runtime_initialized = True
            app.state.runtime_index_validated = True
            old_store.close()

    extractor: dict[str, FastAPI] = {}
    app = create_app(
        pipeline, store, Path(settings.runtime_upload_dir), configurator=configurator
    )
    extractor["app"] = app
    app.state.owns_store = True
    app.state.runtime_initialized = True
    app.state.runtime_index_validated = True
    return app


def serve() -> None:
    from .serve import main

    main()
