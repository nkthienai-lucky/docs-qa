from __future__ import annotations

import hmac
import ipaddress
import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, is_dataclass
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
from .ingest import IngestError, IngestResult, ingest_pdf
from .pipeline import AnswerResponse, Pipeline, PromptBudgetError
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
# Multipart framing around the PDF (boundaries, part headers, filename).
MULTIPART_OVERHEAD_BYTES = 64 * 1024
UPLOAD_PATH = "/documents"
MAX_QUESTION_LENGTH = 8000
MAX_DOC_IDS = 100
# Frozen V1 ingestion settings (docs/corpus.md): 512-token chunks with 64
# overlap. The 900s parse budget matches the approved 265-page baseline;
# parse_pdf's 300s default would reject it during cold model startup.
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
PARSE_TIMEOUT_S = 900
# Bounded wait for /config to obtain exclusive access behind in-flight requests.
CONFIG_GATE_TIMEOUT_S = 30.0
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
    timing_ms: dict[str, float] = Field(default_factory=dict)


class RuntimeBusy(Exception):
    """Exclusive runtime access was not obtained in time."""


class RuntimeGate:
    """Allow concurrent readers but give ``/config`` exclusive access.

    Unlike ``runtime_lock``, a reader token spans a whole request: long provider
    and parser calls do not block unrelated requests. Only the gate is held for
    that duration; state snapshots still use the short ``runtime_lock``.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._readers = 0
        self._writer = False
        self._writers_waiting = 0

    @contextmanager
    def reader(self, blocking: bool = True):
        with self._condition:
            # Queue writers ahead of new readers to avoid writer starvation.
            while self._writer or self._writers_waiting:
                if not blocking:
                    raise RuntimeBusy("runtime reconfiguring")
                self._condition.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                if self._readers == 0:
                    self._condition.notify_all()

    @contextmanager
    def writer(self, timeout: float | None = None):
        """Acquire exclusive access; raise ``RuntimeBusy`` after ``timeout`` s."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            self._writers_waiting += 1
            self._condition.notify_all()
            try:
                while self._writer or self._readers:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise RuntimeBusy("runtime busy")
                    self._condition.wait(remaining)
                self._writer = True
            finally:
                self._writers_waiting -= 1
                self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._writer = False
                self._condition.notify_all()


class _BodyTooLarge(Exception):
    """Raised from ``receive`` once a streamed upload body passes the limit."""


class UploadSizeLimitMiddleware:
    """Reject oversized ``POST /documents`` bodies before they are buffered.

    The handler's ``validate_upload`` stays the exact per-file check; this
    ASGI layer stops a client from making the server spool an arbitrarily
    large multipart body first. A declared ``Content-Length`` above the
    limit is answered with 413 without reading the body; a body without one
    (chunked) is counted as it streams and aborted with 413 once it passes
    the limit. ``max_bytes`` is a callable so the module-level
    ``MAX_UPLOAD_BYTES`` setting stays the single source of truth.
    """

    def __init__(self, app, max_bytes, overhead: int = MULTIPART_OVERHEAD_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.overhead = overhead

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path", "").rstrip("/") != UPLOAD_PATH
        ):
            await self.app(scope, receive, send)
            return
        limit = int(self.max_bytes()) + self.overhead
        declared = None
        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await self._reject(send, 400, "invalid Content-Length")
                    return
                if declared < 0:
                    await self._reject(send, 400, "invalid Content-Length")
                    return
        if declared is not None and declared > limit:
            await self._reject(send, 413, self._detail())
            return

        received = 0
        exceeded = False
        response_started = False

        async def limited_receive():
            nonlocal received, exceeded
            if exceeded:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message):
            nonlocal response_started
            if exceeded:
                # The app's own error response for the aborted body is
                # replaced by the 413 below.
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyTooLarge:
            pass
        except Exception:
            if not exceeded:
                raise
        if exceeded and not response_started:
            await self._reject(send, 413, self._detail())

    def _detail(self) -> str:
        return f"upload exceeds the {int(self.max_bytes())}-byte limit"

    @staticmethod
    async def _reject(send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _timing_ms(result: IngestResult) -> dict[str, float]:
    # Duck-typed ingest results may omit timing or supply a plain mapping.
    timing = getattr(result, "timing", None)
    if timing is None:
        return {}
    if is_dataclass(timing):
        raw = asdict(timing)
    elif isinstance(timing, dict):
        raw = timing
    else:
        return {}
    return {
        f"{stage.removesuffix('_s')}_ms": round(seconds * 1000, 3)
        for stage, seconds in raw.items()
        if stage.endswith("_s")
    }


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
    app.add_middleware(UploadSizeLimitMiddleware, max_bytes=lambda: MAX_UPLOAD_BYTES)
    app.state.pipeline = pipeline
    app.state.store = store
    app.state.owns_store = False
    app.state.runtime_lock = threading.RLock()
    runtime_gate = RuntimeGate()
    ingestion_gate = threading.Lock()

    def concurrent_reader(handler):
        @wraps(handler)
        def gated(*args, **kwargs):
            with runtime_gate.reader():
                return handler(*args, **kwargs)

        return gated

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
    async def health() -> dict[str, str]:  # async: never waits for a free worker thread
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        # Never queue behind a pending /config: report not-ready immediately.
        try:
            with runtime_gate.reader(blocking=False):
                return _ready_response()
        except RuntimeBusy:
            return JSONResponse(
                status_code=503,
                content={
                    "config": "reconfiguring",
                    "index": "unverified",
                    "database": "unavailable",
                    "providers": "unverified",
                },
            )

    def _ready_response():
        with app.state.runtime_lock:
            index_validated = bool(getattr(app.state, "runtime_index_validated", False))
            initialized = (
                bool(getattr(app.state, "runtime_initialized", False))
                and index_validated
            )
            active_store = app.state.store
        database_ready = False
        if initialized:
            try:
                database_ready = active_store.check_ready()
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
        if not payload:
            raise HTTPException(400, "invalid runtime configuration")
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
            # Exclude active readers for the whole rebuild, swap and old-store
            # close so no in-flight request observes a half-reconfigured runtime.
            with runtime_gate.writer(timeout=CONFIG_GATE_TIMEOUT_S):
                configurator(clean)
        except RuntimeBusy:
            raise HTTPException(503, "runtime busy, retry later") from None
        except Exception:  # noqa: BLE001 — provider diagnostics may contain secrets
            raise HTTPException(400, "runtime configuration rejected") from None
        return {"status": "configuration updated"}

    @app.get("/documents")
    @concurrent_reader
    def documents() -> list[dict[str, Any]]:
        with app.state.runtime_lock:
            active_store = app.state.store
        return [
            {"doc_id": d.doc_id, "source": d.source, "chunk_count": d.chunk_count}
            for d in active_store.list_documents()
        ]

    @app.post("/documents", status_code=201, response_model=DocumentOut)
    @concurrent_reader
    @single_ingestion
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
                detail = str(error).lower()
                if "timeout" in detail or "timed out" in detail:
                    safe_detail = "PDF parsing timed out"
                elif "page limit" in detail:
                    safe_detail = "PDF exceeds page limit"
                elif "usable text" in detail:
                    safe_detail = "PDF contains no usable text"
                elif "encrypted" in detail:
                    safe_detail = "encrypted PDFs are not supported"
                elif "must be" in detail or "not a pdf" in detail:
                    safe_detail = "input must be a PDF"
                else:
                    safe_detail = "PDF parsing failed"
                raise HTTPException(422, safe_detail) from None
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
            timing_ms=_timing_ms(result),
        )

    @app.post("/ask")
    @concurrent_reader
    def ask(request: AskRequest) -> AnswerResponse:
        with app.state.runtime_lock:
            active_pipeline = app.state.pipeline
        if request.config not in active_pipeline.retrievers:
            raise HTTPException(
                400, f"unknown retrieval configuration: {request.config}"
            )
        try:
            return active_pipeline.ask(
                request.question, config=request.config, doc_ids=request.doc_ids
            )
        except PromptBudgetError:
            raise HTTPException(
                400, "question and contexts exceed the prompt budget"
            ) from None

    return app


# Smallest prompt budget that still fits the instructions (~290 estimated
# tokens), a question and one
# short context; anything below fails closed at startup.
MIN_PROMPT_TOKEN_BUDGET = 512


def resolve_prompt_token_budget(settings) -> int:
    """Return a fail-closed prompt budget for the configured model window.

    The budget is the context window minus the answer reserve only. The
    retrieved contexts are part of the prompt the pipeline measures, so they
    must not be reserved here as well (that counted them twice).
    """
    budget = settings.num_ctx - settings.generator_num_predict
    if budget < MIN_PROMPT_TOKEN_BUDGET:
        raise ValueError(
            "prompt budget requires num_ctx to exceed the generation reserve"
        )
    return budget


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
            prompt_token_budget=resolve_prompt_token_budget(settings),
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
        # Only the snapshot and the final swap need runtime_lock; rebuilding a
        # provider can be slow and must not hold it. The caller's writer gate
        # already excludes readers for the whole duration.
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
        with app.state.runtime_lock:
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
