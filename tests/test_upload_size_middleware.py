from __future__ import annotations

import asyncio
import json

import pytest

import docsqa.api as api_module
from docsqa.api import MULTIPART_OVERHEAD_BYTES, UploadSizeLimitMiddleware
from tests.test_api import PDF_BYTES, env  # noqa: F401 — fixture reuse


def _run(middleware, scope, messages):
    """Drive an ASGI middleware with scripted request messages."""
    sent = []
    pending = list(messages)

    async def receive():
        if pending:
            return pending.pop(0)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    return sent


def _scope(path="/documents", method="POST", headers=()):
    return {"type": "http", "method": method, "path": path, "headers": list(headers)}


class _ReadingApp:
    """Reads the whole body, then answers 201 (stands in for the handler)."""

    def __init__(self):
        self.called = False
        self.received = 0

    async def __call__(self, scope, receive, send):
        self.called = True
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            self.received += len(message.get("body", b""))
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 201, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


def _status(sent):
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def _body(sent):
    return json.loads(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))


def test_declared_content_length_over_limit_is_rejected_without_reading() -> None:
    app = _ReadingApp()
    middleware = UploadSizeLimitMiddleware(app, max_bytes=lambda: 1000)
    too_big = str(1000 + MULTIPART_OVERHEAD_BYTES + 1).encode()

    sent = _run(middleware, _scope(headers=[(b"content-length", too_big)]), [])

    assert _status(sent) == 413
    assert "1000-byte limit" in _body(sent)["detail"]
    assert not app.called


def test_declared_content_length_at_limit_passes_through() -> None:
    app = _ReadingApp()
    middleware = UploadSizeLimitMiddleware(app, max_bytes=lambda: 1000)
    at_limit = 1000 + MULTIPART_OVERHEAD_BYTES

    sent = _run(
        middleware,
        _scope(headers=[(b"content-length", str(at_limit).encode())]),
        [{"type": "http.request", "body": b"x" * at_limit, "more_body": False}],
    )

    assert _status(sent) == 201
    assert app.received == at_limit


@pytest.mark.parametrize("value", [b"abc", b"-1"])
def test_malformed_content_length_is_rejected(value) -> None:
    app = _ReadingApp()
    middleware = UploadSizeLimitMiddleware(app, max_bytes=lambda: 1000)

    sent = _run(middleware, _scope(headers=[(b"content-length", value)]), [])

    assert _status(sent) == 400
    assert not app.called


def test_streamed_body_without_content_length_is_aborted_past_limit() -> None:
    app = _ReadingApp()
    middleware = UploadSizeLimitMiddleware(app, max_bytes=lambda: 1000, overhead=0)
    chunks = [{"type": "http.request", "body": b"x" * 400, "more_body": True}] * 10

    sent = _run(middleware, _scope(), chunks)

    assert _status(sent) == 413
    # Exactly one response: the app's own reply never reaches the client.
    assert [m["type"] for m in sent].count("http.response.start") == 1
    assert app.received <= 1000


def test_other_routes_and_methods_are_not_limited() -> None:
    for scope in (_scope(path="/ask"), _scope(method="GET")):
        app = _ReadingApp()
        middleware = UploadSizeLimitMiddleware(app, max_bytes=lambda: 10, overhead=0)
        sent = _run(
            middleware,
            {**scope, "headers": [(b"content-length", b"100")]},
            [{"type": "http.request", "body": b"x" * 100, "more_body": False}],
        )
        assert _status(sent) == 201


def test_app_rejects_streamed_oversized_upload_with_413(env, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(api_module, "MAX_UPLOAD_BYTES", 1000)

    def body():
        for _ in range(40):
            yield b"x" * 4096  # ~160 KiB > 1000 + 64 KiB overhead

    response = env.client.post(
        "/documents",
        content=body(),
        headers={"content-type": "multipart/form-data; boundary=zzz"},
    )

    assert response.status_code == 413
    assert env.store.documents == {}
    assert not env.data_dir.exists()


def test_app_rejects_declared_oversized_upload_before_handler(env, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setattr(api_module, "MAX_UPLOAD_BYTES", 1000)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("ingest must not run")

    monkeypatch.setattr(api_module, "ingest_pdf", fail_if_called)
    response = env.client.post(
        "/documents",
        files={"file": ("big.pdf", b"%PDF-1.4" + b"x" * 200_000, "application/pdf")},
    )

    assert response.status_code == 413
    assert not env.data_dir.exists()


def test_normal_upload_still_succeeds(env) -> None:  # noqa: F811
    response = env.client.post(
        "/documents", files={"file": ("a.pdf", PDF_BYTES, "application/pdf")}
    )
    assert response.status_code == 201


def test_default_limit_is_the_upload_setting() -> None:
    app = api_module.create_app(object(), object(), api_module.Path("unused"))
    limits = [
        m for m in app.user_middleware if m.cls is UploadSizeLimitMiddleware
    ]
    assert len(limits) == 1
    assert limits[0].kwargs["max_bytes"]() == api_module.MAX_UPLOAD_BYTES == 30_000_000
