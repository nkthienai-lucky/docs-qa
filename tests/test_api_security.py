import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_api import PDF_BYTES, FakePipeline, FakeStore

from docsqa import api
from docsqa.settings import Settings


@pytest.fixture
def admin(monkeypatch):
    monkeypatch.setenv("RUNTIME_CONFIG_EDITABLE", "true")
    monkeypatch.setenv("DOCSQA_ADMIN_TOKEN", "test-admin")
    return {"Authorization": "Bearer test-admin"}


def client_for(tmp_path, **kwargs):
    return TestClient(
        api.create_app(FakePipeline(), FakeStore(), tmp_path, **kwargs),
        client=("127.0.0.1", 123),
    )


def test_cloudflare_failure_is_sanitized(tmp_path, monkeypatch):
    from docsqa.cloudflare_rerank import CloudflareRerankError

    client = client_for(tmp_path)

    def fail(*args, **kwargs):
        raise CloudflareRerankError("private-provider-secret")

    monkeypatch.setattr(client.app.state.pipeline, "ask", fail)
    response = client.post("/ask", json={"question": "q"})
    assert response.status_code == 502
    assert response.json() == {"detail": "provider request failed"}


@pytest.mark.parametrize(
    "path,payload",
    [
        ("/config", ["private-input-secret"]),
        ("/ask", {"question": {"private-input-secret": "value"}}),
        ("/ask", {"question": "q", "doc_ids": [123, "private-input-secret"]}),
    ],
)
def test_validation_never_echoes_input(tmp_path, path, payload):
    response = client_for(tmp_path).post(path, json=payload)
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid request"}


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": " "},
        {"question": "q" * 8001},
        {"question": "q", "doc_ids": ["id"] * 101},
        {"question": "q", "doc_ids": ["x" * 129]},
        {"question": "q", "doc_ids": [""]},
    ],
)
def test_ask_limits(tmp_path, payload):
    client = client_for(tmp_path)
    assert client.post("/ask", json=payload).status_code == 422
    assert not client.app.state.pipeline.calls


@pytest.mark.parametrize(
    "credential", [None, "Basic test-admin", "Bearer wrong", "Bearer tést"]
)
def test_config_requires_admin(tmp_path, admin, credential):
    calls = []
    client = client_for(tmp_path, configurator=calls.append)
    headers = {} if credential is None else {"Authorization": credential}
    # HTTP headers must be ASCII; exercise non-ASCII using raw bytes.
    if credential == "Bearer tést":
        headers = {b"Authorization": b"Bearer t\xc3\xa9st"}
    assert client.post("/config", json={}, headers=headers).status_code == 403
    assert not calls


def test_config_refuses_unconfigured_admin(tmp_path, admin, monkeypatch):
    monkeypatch.delenv("DOCSQA_ADMIN_TOKEN")
    calls = []
    assert (
        client_for(tmp_path, configurator=calls.append)
        .post("/config", json={}, headers=admin)
        .status_code
        == 403
    )
    assert not calls


def runtime_client(tmp_path, monkeypatch):
    built = []

    def build(settings):
        store = FakeStore()
        store.closed = False
        store.close = lambda: setattr(store, "closed", True)
        store.check_ready = lambda: True
        built.append((settings, store))
        return FakePipeline(), store

    monkeypatch.setattr(api, "build_runtime_state", build)
    settings = Settings(
        _env_file=None,
        runtime_upload_dir=str(tmp_path),
        runtime_chat_base_url="https://old.invalid/v1",
        runtime_chat_token="original-key",
    )
    app = api.build_runtime_app(settings)
    return TestClient(app, client=("127.0.0.1", 123)), built


def test_partial_changes_retain_current_settings_and_failed_changes_do_not(
    tmp_path, monkeypatch, admin
):
    client, built = runtime_client(tmp_path, monkeypatch)
    assert (
        client.post(
            "/config", json={"runtime_chat_model": "new-model"}, headers=admin
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/config", json={"runtime_embedding_provider": "invalid"}, headers=admin
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/config", json={"runtime_api_timeout_s": "20"}, headers=admin
        ).status_code
        == 200
    )
    assert built[-1][0].runtime_chat_model == "new-model"
    assert built[-1][0].runtime_chat_token.get_secret_value() == "original-key"


@pytest.mark.parametrize("side", ["chat", "embedding", "rerank"])
def test_url_changes_require_explicit_replacement_token(
    tmp_path, monkeypatch, admin, side
):
    client, built = runtime_client(tmp_path, monkeypatch)
    url = {f"runtime_{side}_base_url": "https://new.invalid/v1"}
    response = client.post("/config", json=url, headers=admin)
    assert response.status_code == 400
    assert len(built) == 1
    url[f"runtime_{side}_token"] = "replacement-key"
    assert client.post("/config", json=url, headers=admin).status_code == 200
    assert (
        built[-1][0].model_dump()[f"runtime_{side}_token"].get_secret_value()
        == "replacement-key"
    )


@pytest.mark.parametrize("operation", ["ask", "documents", "ready", "upload"])
def test_config_waits_for_entire_operation(tmp_path, monkeypatch, admin, operation):
    client, built = runtime_client(tmp_path, monkeypatch)
    old = built[0][1]
    entered, release, config_started = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def block():
        entered.set()
        assert release.wait(5)
        assert not old.closed

    if operation == "ask":
        original = client.app.state.pipeline.ask

        def ask(*args, **kwargs):
            block()
            return original(*args, **kwargs)

        client.app.state.pipeline.ask = ask
        invoke = lambda: client.post("/ask", json={"question": "q"})
    elif operation == "ready":
        old.check_ready = lambda: block() or True
        invoke = lambda: client.get("/ready")
    elif operation == "documents":
        old.list_documents = lambda: block() or []
        invoke = lambda: client.get("/documents")
    else:

        def ingest(path, guard, embedder, **kwargs):
            block()
            old.documents[api.doc_id_from_bytes(PDF_BYTES)] = ("original.pdf", 7)
            return SimpleNamespace(
                doc_id=api.doc_id_from_bytes(PDF_BYTES), n_chunks=1, skipped=True
            )

        monkeypatch.setattr(api, "ingest_pdf", ingest)
        invoke = lambda: client.post(
            "/documents", files={"file": ("new.pdf", PDF_BYTES)}
        )

    def configure():
        config_started.set()
        return client.post("/config", json={"runtime_chat_model": "new"}, headers=admin)

    with ThreadPoolExecutor(max_workers=2) as pool:
        active = pool.submit(invoke)
        assert entered.wait(5)
        pending = pool.submit(configure)
        assert config_started.wait(5)
        try:
            # The configurator must not even build a replacement during the operation.
            with pytest.raises(TimeoutError):
                pending.result(timeout=0.15)
            assert len(built) == 1
            assert not old.closed
        finally:
            release.set()
        response = active.result(timeout=5)
        assert response.status_code in (200, 201)
        if operation == "upload":
            assert response.json()["source"] == "original.pdf"
            assert response.json()["chunk_count"] == 7
        assert pending.result(timeout=5).status_code == 200
    assert old.closed


def test_single_ingestion_gate_rejects_overlap(tmp_path, monkeypatch):
    client = client_for(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def ingest(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return SimpleNamespace(doc_id="id", n_chunks=1, skipped=False)

    monkeypatch.setattr(api, "ingest_pdf", ingest)

    def upload():
        return client.post("/documents", files={"file": ("doc.pdf", PDF_BYTES)})

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(upload)
        assert entered.wait(5)
        try:
            second = pool.submit(upload)
            assert second.result(timeout=2).status_code == 409
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 201

def test_malformed_json_does_not_echo_secrets(tmp_path):
    response = client_for(tmp_path).post(
        "/config",
        content=b'{"private-input-secret":',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid request"}

def test_config_build_failure_keeps_active_state(tmp_path, monkeypatch, admin):
    client, built = runtime_client(tmp_path, monkeypatch)
    original_pipeline, original_store = (
        client.app.state.pipeline,
        client.app.state.store,
    )

    def fail(settings):
        raise RuntimeError("private-provider-secret")

    with monkeypatch.context() as scoped:
        scoped.setattr(api, "build_runtime_state", fail)
        response = client.post(
            "/config", json={"runtime_chat_model": "failed-model"}, headers=admin
        )
    assert response.status_code == 400
    assert response.json() == {"detail": "runtime configuration rejected"}
    assert client.app.state.pipeline is original_pipeline
    assert client.app.state.store is original_store
    assert not original_store.closed
    assert (
        client.post(
            "/config", json={"runtime_api_timeout_s": "20"}, headers=admin
        ).status_code
        == 200
    )
    assert built[-1][0].runtime_chat_model is None

def test_concurrent_partial_configs_are_cumulative(tmp_path, monkeypatch, admin):
    client, built = runtime_client(tmp_path, monkeypatch)
    barrier = threading.Barrier(2)

    def configure(payload):
        barrier.wait(timeout=5)
        return client.post("/config", json=payload, headers=admin)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(configure, {"runtime_chat_model": "new-model"})
        second = pool.submit(configure, {"runtime_api_timeout_s": "20"})
        assert first.result(timeout=5).status_code == 200
        assert second.result(timeout=5).status_code == 200
    assert built[-1][0].runtime_chat_model == "new-model"
    assert built[-1][0].runtime_api_timeout_s == 20
    assert all(store.closed for _, store in built[:-1])

def test_ingestion_gate_released_after_failure(tmp_path, monkeypatch):
    client = client_for(tmp_path)

    def fail(*args, **kwargs):
        raise api.IngestError("parse failed")

    monkeypatch.setattr(api, "ingest_pdf", fail)
    for _ in range(2):
        response = client.post("/documents", files={"file": ("doc.pdf", PDF_BYTES)})
        assert response.status_code == 422
