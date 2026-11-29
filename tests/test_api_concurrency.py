"""Concurrency guarantees for the DocsQA runtime state gate."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_api import PDF_BYTES

from docsqa import api
from docsqa.pipeline import AnswerResponse, RetrievalInfo

# Generous local bound: the fake endpoints do no provider or parser I/O, so 2s
# absorbs test-thread scheduling while still failing a real serializing lock.
PROMPT_BOUND_S = 2.0
INGEST_WAIT_S = 5.0
DOC_ID = api.doc_id_from_bytes(PDF_BYTES)
ADMIN_HEADERS = {"Authorization": "Bearer test-admin"}


class FakeEmbedder:
    model = "fake-embed"
    backend = "fake"
    dim = 4
    query_instruction = "retrieve passages"

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0, 0.0]


class FakeRetriever:
    def __init__(self, embedder: FakeEmbedder) -> None:
        self.embedder = embedder

    def retrieve(self, query, doc_ids=None):
        return []


class FakePipeline:
    def __init__(self) -> None:
        embedder = FakeEmbedder()
        self.retrievers = {
            "v1": FakeRetriever(embedder),
            "v2a": FakeRetriever(embedder),
        }
        self.calls: list[tuple[str, str, list[str] | None]] = []

    def ask(self, question, config="v2a", doc_ids=None) -> AnswerResponse:
        self.calls.append((question, config, doc_ids))
        return AnswerResponse(
            answer="fake answer",
            abstained=False,
            citations=[],
            retrieval=RetrievalInfo(config, [], []),
        )


class FakeStore:
    def __init__(self) -> None:
        self.documents: dict[str, tuple[str, int]] = {}
        self.closed = False

    def list_documents(self):
        return [
            SimpleNamespace(doc_id=doc_id, source=source, chunk_count=chunk_count)
            for doc_id, (source, chunk_count) in self.documents.items()
        ]

    def upsert_document(self, doc_id, source, chunks, vectors) -> int:
        self.documents[doc_id] = (source, len(chunks))
        return len(chunks)

    def check_ready(self) -> bool:
        return True

    def close(self) -> None:
        self.closed = True


def runtime_client(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNTIME_CONFIG_EDITABLE", "true")
    monkeypatch.setenv("DOCSQA_ADMIN_TOKEN", "test-admin")
    built: list[FakeStore] = []

    def build(settings):
        store = FakeStore()
        built.append(store)
        return FakePipeline(), store

    monkeypatch.setattr(api, "build_runtime_state", build)
    app = api.build_runtime_app(
        api.Settings(_env_file=None, runtime_upload_dir=str(tmp_path))
    )
    return TestClient(app, client=("127.0.0.1", 123)), built


def blocked_ingest(entered: threading.Event, release: threading.Event):
    def ingest(*args, **kwargs):
        entered.set()
        assert release.wait(INGEST_WAIT_S)
        return SimpleNamespace(doc_id=DOC_ID, n_chunks=1, skipped=False)

    return ingest


def test_normal_endpoints_return_promptly_during_blocked_ingest(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(api, "ingest_pdf", blocked_ingest(entered, release))
    pipeline, store = FakePipeline(), FakeStore()
    client = TestClient(api.create_app(pipeline, store, tmp_path))
    client.app.state.runtime_initialized = True
    client.app.state.runtime_index_validated = True

    with ThreadPoolExecutor(max_workers=4) as pool:
        try:
            upload = pool.submit(
                lambda: client.post(
                    "/documents", files={"file": ("doc.pdf", PDF_BYTES)}
                )
            )
            assert entered.wait(INGEST_WAIT_S)
            probes = {
                "ready": pool.submit(client.get, "/ready"),
                "documents": pool.submit(client.get, "/documents"),
                "ask": pool.submit(client.post, "/ask", json={"question": "q"}),
            }
            for name, probe in probes.items():
                try:
                    response = probe.result(timeout=PROMPT_BOUND_S)
                except FutureTimeout:
                    pytest.fail(
                        f"{name} did not return within {PROMPT_BOUND_S}s "
                        "while ingest was in flight"
                    )
                assert response.status_code == 200
            release.set()
            assert upload.result(timeout=INGEST_WAIT_S).status_code == 201
            assert not store.closed
        finally:
            release.set()


def test_config_waits_for_blocked_ingest_and_keeps_old_store_open(
    tmp_path, monkeypatch
):
    client, built = runtime_client(tmp_path, monkeypatch)
    old_store = built[0]
    entered, release = threading.Event(), threading.Event()

    def ingest(*args, **kwargs):
        entered.set()
        assert release.wait(INGEST_WAIT_S)
        assert not old_store.closed
        return SimpleNamespace(doc_id=DOC_ID, n_chunks=1, skipped=False)

    monkeypatch.setattr(api, "ingest_pdf", ingest)

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            upload = pool.submit(
                lambda: client.post(
                    "/documents", files={"file": ("doc.pdf", PDF_BYTES)}
                )
            )
            assert entered.wait(INGEST_WAIT_S)
            config = pool.submit(
                client.post,
                "/config",
                json={"runtime_chat_model": "new-model"},
                headers=ADMIN_HEADERS,
            )
            # Config must not rebuild the runtime until the active reader exits.
            with pytest.raises(FutureTimeout):
                config.result(timeout=0.15)
            assert len(built) == 1
            assert not old_store.closed
        finally:
            release.set()
        assert upload.result(timeout=INGEST_WAIT_S).status_code == 201
        assert config.result(timeout=INGEST_WAIT_S).status_code == 200

    assert len(built) == 2
    assert old_store.closed
    assert client.app.state.store is built[-1]


def test_queued_writer_blocks_new_readers():
    gate = api.RuntimeGate()
    first_entered, release_first = threading.Event(), threading.Event()
    release_writer = threading.Event()

    def hold_reader():
        with gate.reader():
            first_entered.set()
            assert release_first.wait(INGEST_WAIT_S)

    def take_writer():
        with gate.writer():
            assert release_writer.wait(INGEST_WAIT_S)

    def try_reader():
        with gate.reader():
            return True

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            first = pool.submit(hold_reader)
            assert first_entered.wait(INGEST_WAIT_S)
            writer = pool.submit(take_writer)

            # A queued writer must be visible before a new reader asks to enter.
            deadline = time.monotonic() + PROMPT_BOUND_S
            while getattr(gate, "_writers_waiting", 0) < 1:
                if time.monotonic() >= deadline:
                    pytest.fail("writer never queued behind the active reader")
                time.sleep(0.01)

            late_reader = pool.submit(try_reader)
            with pytest.raises(FutureTimeout):
                late_reader.result(timeout=0.15)
        finally:
            release_first.set()
            release_writer.set()
        first.result(timeout=INGEST_WAIT_S)
        writer.result(timeout=INGEST_WAIT_S)
        late_reader.result(timeout=INGEST_WAIT_S)


def test_second_upload_is_rejected_while_first_ingest_is_blocked(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(api, "ingest_pdf", blocked_ingest(entered, release))
    client = TestClient(api.create_app(FakePipeline(), FakeStore(), tmp_path))

    def upload():
        return client.post("/documents", files={"file": ("doc.pdf", PDF_BYTES)})

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(upload)
            assert entered.wait(INGEST_WAIT_S)
            assert (
                client.post(
                    "/documents", files={"file": ("second.pdf", PDF_BYTES)}
                ).status_code
                == 409
            )
        finally:
            release.set()
        assert first.result(timeout=INGEST_WAIT_S).status_code == 201

    # Reaching ingest again proves the ingestion gate was released after the
    # first upload finished.
    entered.clear()
    release.clear()
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            later = pool.submit(upload)
            assert entered.wait(INGEST_WAIT_S)
        finally:
            release.set()
        assert later.result(timeout=INGEST_WAIT_S).status_code == 201


def test_writer_timeout_raises_and_unblocks_readers():
    gate = api.RuntimeGate()
    with gate.reader():
        with pytest.raises(api.RuntimeBusy):
            with gate.writer(timeout=0.05):
                pass
        # The abandoned writer must not leave readers queued behind it.
        with gate.reader():
            pass


def test_config_returns_503_when_gate_busy_and_probes_never_block(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(api, "CONFIG_GATE_TIMEOUT_S", 0.1)
    client, built = runtime_client(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(api, "ingest_pdf", blocked_ingest(entered, release))
    with ThreadPoolExecutor(max_workers=4) as pool:
        try:
            upload = pool.submit(
                lambda: client.post(
                    "/documents", files={"file": ("doc.pdf", PDF_BYTES)}
                )
            )
            assert entered.wait(INGEST_WAIT_S)
            config = pool.submit(
                client.post,
                "/config",
                json={"runtime_chat_model": "new-model"},
                headers=ADMIN_HEADERS,
            )
            # While the writer is queued, health and ready must answer promptly.
            health = pool.submit(client.get, "/health")
            ready = pool.submit(client.get, "/ready")
            assert health.result(timeout=PROMPT_BOUND_S).status_code == 200
            ready.result(timeout=PROMPT_BOUND_S)
            assert config.result(timeout=INGEST_WAIT_S).status_code == 503
            assert len(built) == 1
        finally:
            release.set()
        assert upload.result(timeout=INGEST_WAIT_S).status_code == 201


def test_ready_reports_503_immediately_while_config_is_queued(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "CONFIG_GATE_TIMEOUT_S", 5)
    client, _ = runtime_client(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(api, "ingest_pdf", blocked_ingest(entered, release))
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            pool.submit(
                lambda: client.post(
                    "/documents", files={"file": ("doc.pdf", PDF_BYTES)}
                )
            )
            assert entered.wait(INGEST_WAIT_S)
            pool.submit(
                client.post,
                "/config",
                json={"runtime_chat_model": "new-model"},
                headers=ADMIN_HEADERS,
            )
            deadline = time.monotonic() + INGEST_WAIT_S
            while client.app is not None and time.monotonic() < deadline:
                response = pool.submit(client.get, "/ready").result(
                    timeout=PROMPT_BOUND_S
                )
                if response.json()["config"] == "reconfiguring":
                    break
                time.sleep(0.02)
            assert response.status_code == 503
            assert response.json()["config"] == "reconfiguring"
        finally:
            release.set()
