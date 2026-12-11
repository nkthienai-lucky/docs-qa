from __future__ import annotations

import ast
from pathlib import Path

import gradio as gr
import pytest

from docsqa.pipeline import AnswerResponse, Citation, RetrievalInfo
from docsqa.ui import (
    _ApiClient,
    _make_ask_handler,
    _make_citation_selection_handler,
    answer_display_text,
    build_ui,
    launch_ui,
    render_citation,
    serve_ui,
)


class FakeApi:
    def __init__(self, response: AnswerResponse | None = None) -> None:
        self.response = response or AnswerResponse(
            answer="A grounded answer.",
            abstained=False,
            citations=[],
            retrieval=RetrievalInfo("v1", [], []),
        )
        self.asked: list[tuple[str, str, list[str] | None]] = []
        self.list_calls = 0

    def list_documents(self):
        self.list_calls += 1
        return []

    def upload_document(self, filepath):
        return {"doc_id": "doc1", "source": Path(filepath).name}

    def ask(self, question: str, config: str, doc_ids: list[str] | None):
        self.asked.append((question, config, doc_ids))
        return self.response


def test_render_citation_escapes_html_and_markdown_images() -> None:
    citation = Citation(
        source="<doc>.pdf",
        page_start=2,
        page_end=4,
        section="<script>section</script>",
        chunk_id="c<&1",
        excerpt="<script>alert(1)</script> ![x](http://evil)",
    )

    rendered = render_citation(citation)

    assert "<script>alert(1)</script>" in rendered
    assert "![x](http://evil)" in rendered
    assert "<doc>.pdf" in rendered
    assert "<script>section</script>" in rendered
    assert "c<&1" in rendered


def test_render_citation_shows_full_passage_when_opened() -> None:
    full = " ".join(f"word{index}" for index in range(120))
    citation = Citation(
        source="book.pdf",
        page_start=5,
        page_end=6,
        section="Unit 1",
        chunk_id="book:2",
        excerpt=full[:50],
        text=full,
    )

    rendered = render_citation(citation)

    assert full in rendered
    assert "Passage:" in rendered


def test_render_citation_falls_back_to_excerpt_for_older_api() -> None:
    from docsqa.ui import _answer_response

    response = _answer_response(
        {
            "answer": "A [1]",
            "abstained": False,
            "citations": [
                {
                    "source": "book.pdf",
                    "page_start": 1,
                    "page_end": 1,
                    "section": None,
                    "chunk_id": "book:0",
                    "excerpt": "Short preview",
                    "context_index": 1,
                }
            ],
            "retrieval": {"configuration": "v2a", "candidates": [], "scores": []},
        }
    )

    rendered = render_citation(response.citations[0])

    assert "Excerpt: Short preview" in rendered


def test_render_citation_handles_missing_section() -> None:
    citation = Citation(
        source="book.pdf",
        page_start=5,
        page_end=5,
        section=None,
        chunk_id="book:2",
        excerpt="Text",
    )

    rendered = render_citation(citation)

    assert "5" in rendered
    assert "book:2" in rendered
    assert "None" not in rendered


def test_answer_links_and_images_not_auto_rendered() -> None:
    answer = '<a href="https://evil">click</a> ![x](http://evil)'

    rendered = answer_display_text(answer)

    assert rendered == '<a href="https://evil">click</a> ![x](http://evil)'


def test_api_client_maps_existing_routes_and_multipart_upload(tmp_path: Path) -> None:
    calls: list[tuple[str, str, dict]] = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    class Transport:
        def get(self, url):
            calls.append(("GET", url, {}))
            return Response([])

        def post(self, url, **kwargs):
            calls.append(("POST", url, kwargs))
            return Response({"doc_id": "d", "source": "sample.pdf"})

    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    api = _ApiClient("http://api.test/", transport=Transport())

    assert api.list_documents() == []
    assert api.upload_document(pdf)["doc_id"] == "d"
    assert [call[:2] for call in calls] == [
        ("GET", "http://api.test/documents"),
        ("POST", "http://api.test/documents"),
    ]
    upload = calls[1][2]
    assert upload["files"]["file"][0] == "sample.pdf"
    assert upload["files"]["file"][2] == "application/pdf"


def test_default_api_client_uses_timeout_longer_than_upload_parse_budget() -> None:
    api = _ApiClient("http://api.test")

    assert api._transport.timeout == 960


def test_oversized_upload_is_rejected_before_transport_post(tmp_path: Path) -> None:
    class Transport:
        def __init__(self):
            self.posts = 0

        def get(self, url):
            raise AssertionError("GET is not used for upload preflight")

        def post(self, url, **kwargs):
            self.posts += 1
            raise AssertionError("oversized upload must not reach transport")

    transport = Transport()
    api = _ApiClient("http://api.test", transport=transport)
    path = tmp_path / "oversized.pdf"
    path.write_bytes(b"x" * (30_000_001))

    with pytest.raises(ValueError, match="30,000,000-byte limit"):
        api.upload_document(path)

    assert transport.posts == 0


def test_ui_handles_abstention_without_citations() -> None:
    response = AnswerResponse(
        answer="I do not have enough information to answer.",
        abstained=True,
        citations=[],
        retrieval=RetrievalInfo("v1", [], []),
    )
    api = FakeApi(response)
    handler = _make_ask_handler(api)

    answer, citations, status = handler("What is unknown?", "v1", [])

    assert answer == "I do not have enough information to answer."
    assert citations in ("", "No citations available.")
    assert "abstain" in status.lower()
    assert api.asked == [("What is unknown?", "v1", None)]


def test_ui_builds_with_fake_api() -> None:
    api = FakeApi()

    app = build_ui("http://localhost:8000", client=api)

    assert isinstance(app, gr.Blocks)
    ui_path = Path(__file__).parents[1] / "src" / "docsqa" / "ui.py"
    module = ast.parse(ui_path.read_text(encoding="utf-8"))
    imports = {
        alias.name
        for node in ast.walk(module)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imports.update(
        node.module
        for node in ast.walk(module)
        if isinstance(node, ast.ImportFrom) and node.module
    )
    assert not any(name == "docsqa.eval" or name.startswith("docsqa.eval.") for name in imports)


def test_upload_handler_clears_file_input_with_none() -> None:
    path = Path("sample.pdf")
    app = build_ui("http://localhost:8000", client=FakeApi())
    handler = next(fn for fn in app.fns.values() if fn.fn.__name__ == "upload_document")

    result = handler.fn(str(path))

    assert result[0] is None
    assert "Uploaded and indexed" in result[3]


def test_upload_handler_reports_refresh_failure_after_upload() -> None:
    class Api(FakeApi):
        def list_documents(self):
            raise RuntimeError("temporary refresh failure")

    app = build_ui("http://localhost:8000", client=Api())
    handler = next(fn for fn in app.fns.values() if fn.fn.__name__ == "upload_document")

    result = handler.fn("sample.pdf")

    assert "Uploaded sample.pdf" in result[3]
    assert "but the document list did not refresh" in result[3]
    assert "Uploaded and indexed" not in result[3]


def test_document_details_show_status_chunk_count_and_selection() -> None:
    from docsqa.ui import _make_document_selection_handler

    documents = [
        {"doc_id": "doc1", "source": "guide.pdf", "status": "ready", "chunk_count": 12},
        {"doc_id": "doc2", "source": "notes.pdf", "status": "processing", "chunk_count": 0},
    ]
    choices = _make_document_selection_handler(documents)

    labels, selected_detail = choices(["doc2"])

    assert labels == [
        ("guide.pdf (doc1) · ready · 12 chunks", "doc1"),
        ("notes.pdf (doc2) · processing · 0 chunks", "doc2"),
    ]
    assert selected_detail == "notes.pdf (doc2)\nStatus: processing\nChunks: 0"
    assert choices([])[1] == "No documents selected. All indexed documents will be searched."


def test_document_details_default_api_documents_to_indexed_status() -> None:
    from docsqa.ui import _make_document_selection_handler

    choices = _make_document_selection_handler([
        {"doc_id": "doc1", "source": "guide.pdf", "chunk_count": 2},
    ])

    labels, detail = choices(["doc1"])

    assert labels == [("guide.pdf (doc1) · indexed · 2 chunks", "doc1")]
    assert "Status: indexed" in detail


def test_ui_loads_documents_and_separates_status_fields() -> None:
    app = build_ui("http://localhost:8000", client=FakeApi())

    components = {component.get("id"): component for component in app.config["components"]}
    labels = {
        component.get("props", {}).get("label")
        for component in components.values()
    }
    assert "Document list status" in labels
    assert "Upload status" in labels

    load_dependencies = [
        dependency
        for dependency in app.config["dependencies"]
        if any(target[1] == "load" for target in dependency.get("targets", []))
    ]
    assert len(load_dependencies) == 1
    assert len(load_dependencies[0]["outputs"]) == 3


def test_refresh_handlers_declare_success_state_output() -> None:
    app = build_ui("http://localhost:8000", client=FakeApi())

    refresh_dependencies = [
        dependency
        for dependency in app.config["dependencies"]
        if app.fns[dependency["id"]].fn.__name__ == "refresh_documents"
    ]

    assert len(refresh_dependencies) == 2
    assert all(len(dependency["outputs"]) == 3 for dependency in refresh_dependencies)


def test_retrieval_options_explain_modes_and_keep_api_values() -> None:
    app = build_ui("http://localhost:8000", client=FakeApi())

    dropdown = next(
        component
        for component in app.config["components"]
        if component.get("props", {}).get("label") == "Retrieval strategy"
    )

    assert dropdown["props"]["value"] == "v2a"
    assert [tuple(choice) for choice in dropdown["props"]["choices"]] == [
        ("V1 · Dense vector search", "v1"),
        ("V2a · Dense search + reranking", "v2a"),
        ("V2b · Hybrid search + reranking", "v2b"),
        ("V2b · Hybrid search, no reranking", "v2b_norerank"),
    ]


def test_citation_selection_reveals_one_source_detail() -> None:
    citations = [
        Citation(
            source="book.pdf",
            page_start=2,
            page_end=3,
            section="Borrow and lend",
            chunk_id="book:1",
            excerpt="Borrow means take temporarily.",
            context_index=1,
        ),
        Citation(
            source="book.pdf",
            page_start=8,
            page_end=8,
            section="Present perfect",
            chunk_id="book:2",
            excerpt="The present perfect connects past and present.",
            context_index=2,
        ),
    ]

    handler = _make_citation_selection_handler(citations)

    labels, detail = handler(1)

    assert labels == ["[1] book.pdf · pages 2–3 · Borrow and lend", "[2] book.pdf · page 8 · Present perfect"]
    assert "Borrow and lend" in detail
    assert "book:1" in detail
    assert "Present perfect connects" not in detail


def test_serve_ui_reads_auth_from_environment_without_ui_inputs(monkeypatch) -> None:
    captured = {}

    def fake_build_ui(api_base):
        captured["api_base"] = api_base
        return "app"

    def fake_launch_ui(app, **kwargs):
        captured["app"] = app
        captured["kwargs"] = kwargs
        return "launched"

    monkeypatch.setenv("DOCSQA_API_BASE", "http://api:8000")
    monkeypatch.setenv("DOCSQA_UI_USERNAME", "admin")
    monkeypatch.setenv("DOCSQA_UI_ADMIN_TOKEN", "server-only-token")
    monkeypatch.setattr("docsqa.ui.build_ui", fake_build_ui)
    monkeypatch.setattr("docsqa.ui.launch_ui", fake_launch_ui)

    assert serve_ui() == "launched"
    assert captured["api_base"] == "http://api:8000"
    assert captured["kwargs"] == {
        "port": 7860,
        "auth": ("admin", "server-only-token"),
    }


def test_serve_ui_rejects_partial_auth_configuration(monkeypatch) -> None:
    monkeypatch.delenv("DOCSQA_UI_USERNAME", raising=False)
    monkeypatch.setenv("DOCSQA_UI_ADMIN_TOKEN", "server-only-token")

    with pytest.raises(RuntimeError, match="both DOCSQA_UI_USERNAME and DOCSQA_UI_ADMIN_TOKEN"):
        serve_ui()


def test_serve_ui_uses_environment_api_url_and_loopback(monkeypatch) -> None:
    captured = {}

    def fake_build_ui(api_base):
        captured["api_base"] = api_base
        return "app"

    def fake_launch_ui(app, **kwargs):
        captured["app"] = app
        captured["kwargs"] = kwargs
        return "launched"

    monkeypatch.setenv("DOCSQA_API_BASE", "http://127.0.0.1:8123/")
    monkeypatch.setattr("docsqa.ui.build_ui", fake_build_ui)
    monkeypatch.setattr("docsqa.ui.launch_ui", fake_launch_ui)

    assert serve_ui() == "launched"
    assert captured["kwargs"] == {
        "port": 7860,
        "auth": None,
    }

def test_ui_launch_uses_loopback_default() -> None:
    class LaunchCapture:
        def __init__(self) -> None:
            self.kwargs = None

        def launch(self, **kwargs):
            self.kwargs = kwargs
            return kwargs

    app = LaunchCapture()

    assert launch_ui(app, port=7860, inbrowser=False, prevent_thread_lock=True) == {
        "server_name": "127.0.0.1",
        "server_port": 7860,
        "inbrowser": False,
        "prevent_thread_lock": True,
    }
    assert app.kwargs == {
        "server_name": "127.0.0.1",
        "server_port": 7860,
        "inbrowser": False,
        "prevent_thread_lock": True,
    }


def test_launch_ui_passes_server_side_auth(monkeypatch) -> None:
    class LaunchCapture:
        def __init__(self) -> None:
            self.kwargs = None

        def launch(self, **kwargs):
            self.kwargs = kwargs
            return kwargs

    app = LaunchCapture()

    assert launch_ui(app, auth=("admin", "server-only-token")) == {
        "server_name": "127.0.0.1",
        "server_port": 7860,
        "inbrowser": False,
        "prevent_thread_lock": False,
        "auth": ("admin", "server-only-token"),
    }
    assert app.kwargs["auth"] == ("admin", "server-only-token")


def test_api_client_posts_runtime_config_without_echoing_secret(monkeypatch):
    monkeypatch.setenv("DOCSQA_ADMIN_TOKEN", "server-admin-sentinel")
    calls = []
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"status": "configuration updated"}
    class Transport:
        def post(self, url, **kwargs): calls.append((url, kwargs)); return Response()
    client = _ApiClient("http://api.test", transport=Transport())
    assert client.configure({"runtime_chat_token": "sentinel"}) == {"status": "configuration updated"}
    assert calls[0][0] == "http://api.test/config"
    assert calls[0][1]["json"] == {"runtime_chat_token": "sentinel"}
    assert calls[0][1]["headers"] == {"Authorization": "Bearer server-admin-sentinel"}


@pytest.mark.parametrize("host", ["0.0.0.0", "127.0.0.1", "::1", "localhost"])
def test_launch_ui_reads_valid_host(monkeypatch, host):
    monkeypatch.setenv("DOCSQA_UI_HOST", host)

    class App:
        def launch(self, **kwargs):
            return kwargs

    assert launch_ui(App())["server_name"] == host


@pytest.mark.parametrize("host", ["", " ", "http://localhost", "localhost:7860", "bad/host", "bad host", "999.999.999.999", "localhost\n"])
def test_launch_ui_rejects_invalid_host(monkeypatch, host):
    monkeypatch.setenv("DOCSQA_UI_HOST", host)

    class App:
        def launch(self, **kwargs):
            pytest.fail("invalid host must not launch")

    with pytest.raises(ValueError, match="DOCSQA_UI_HOST"):
        launch_ui(App())


def test_transport_forwards_config_auth_without_browser_exposure(monkeypatch):
    import json

    from docsqa.ui import _UrllibTransport

    requests = []
    monkeypatch.setenv("DOCSQA_ADMIN_TOKEN", "server-admin-sentinel")
    monkeypatch.setenv("DOCSQA_UI_ADMIN_TOKEN", "different-login-secret")

    class Response:
        status = 200

        def read(self):
            return b'{"status": "configuration updated"}'

    def urlopen(request, **kwargs):
        requests.append(request)
        return Response()

    monkeypatch.setattr("docsqa.ui.urllib_request.urlopen", urlopen)
    client = _ApiClient("http://api.test", transport=_UrllibTransport())
    client.configure({"runtime_chat_token": "provider-sentinel"})
    client.ask("question", "v1", None)
    assert requests[0].get_header("Authorization") == "Bearer server-admin-sentinel"
    assert requests[1].get_header("Authorization") is None
    assert json.loads(requests[0].data) == {"runtime_chat_token": "provider-sentinel"}
    config = json.dumps(build_ui("http://api.test").config, default=str)
    assert "server-admin-sentinel" not in config
    assert "different-login-secret" not in config


@pytest.mark.parametrize("path", ["urllib", "response"])
def test_http_errors_contain_only_status(monkeypatch, path):
    import io
    from urllib.error import HTTPError

    from docsqa.ui import _UrllibResponse, _UrllibTransport

    if path == "urllib":
        def urlopen(*args, **kwargs):
            raise HTTPError("http://api.test", 403, "secret-reason", {}, io.BytesIO(b"provider-secret"))
        monkeypatch.setattr("docsqa.ui.urllib_request.urlopen", urlopen)
        operation = lambda: _UrllibTransport().get("http://api.test")
    else:
        class Response:
            status = 403
            def read(self):
                pytest.fail("error bodies must not be read")
        operation = _UrllibResponse(Response()).raise_for_status

    with pytest.raises(RuntimeError) as caught:
        operation()
    assert str(caught.value) == "HTTP 403"


@pytest.mark.parametrize("succeeds", [True, False])
def test_runtime_setup_clears_keys_only_after_success(succeeds):
    class Api(FakeApi):
        def configure(self, payload):
            if not succeeds:
                raise RuntimeError("HTTP 403")
            return {"status": "configuration updated"}

    app = build_ui("http://api.test", client=Api())
    handler = next(fn for fn in app.fns.values() if fn.fn.__name__ == "apply_runtime_setup")
    result = handler.fn("ollama", "ollama", "local", "", "chat-secret", "", "", "emb-secret", "", "", "rank-secret", "", "")
    assert len(handler.outputs) == 4
    assert [component.label for component in handler.outputs[1:]] == ["Chat API key", "Embedding API key", "Rerank API key"]
    if succeeds:
        assert result[1:] == ("", "", "")
    else:
        assert all(value == gr.update() for value in result[1:])
    assert "secret" not in str(result)


def test_ask_ui_handler_shows_filename_instead_of_doc_id():
    from docsqa.pipeline import AnswerResponse, Citation, RetrievalInfo
    from docsqa.ui import _make_ask_ui_handler

    citation = Citation("abc123", 1, 1, None, "abc123:0", "text", 1)

    class Client:
        def ask(self, question, config, doc_ids):
            return AnswerResponse("ok [1]", False, [citation], RetrievalInfo("v2a", [], []))

        def list_documents(self):
            return [{"doc_id": "abc123", "source": "report.pdf"}]

    _, _picker, detail, citations, _ = _make_ask_ui_handler(Client())("q", "v2a", None)
    assert citations[0].source == "report.pdf"
    assert "report.pdf" in detail


def test_ask_ui_handler_keeps_doc_id_when_listing_fails():
    from docsqa.pipeline import AnswerResponse, Citation, RetrievalInfo
    from docsqa.ui import _make_ask_ui_handler

    citation = Citation("abc123", 1, 1, None, "abc123:0", "text", 1)

    class Client:
        def ask(self, question, config, doc_ids):
            return AnswerResponse("ok [1]", False, [citation], RetrievalInfo("v2a", [], []))

        def list_documents(self):
            raise RuntimeError("down")

    assert _make_ask_ui_handler(Client())("q", "v2a", None)[3][0].source == "abc123"


def test_multipart_filename_is_escaped(monkeypatch) -> None:
    import io

    from docsqa import ui

    sent: list[bytes] = []

    class Conn:
        def __init__(self, *a, **k): ...
        def putrequest(self, *a): ...
        def putheader(self, *a): ...
        def endheaders(self): ...
        def send(self, data): sent.append(data)
        def getresponse(self): return object()
        def close(self): ...

    monkeypatch.setattr(ui.http.client, "HTTPConnection", Conn)
    ui._UrllibTransport()._post_multipart(
        "http://api.test/documents", 'a"b\r\nX-Evil: 1.pdf', io.BytesIO(b"%PDF"), "application/pdf"
    )
    head = sent[0].decode()
    assert head.count("\r\n") == 4 and "\r\nX-Evil" not in head
    assert 'filename="a%22b%0D%0AX-Evil: 1.pdf"' in head


def test_upload_http_error_surfaces_escaped_api_detail() -> None:
    from docsqa.ui import ApiHttpError

    class Api(FakeApi):
        def upload_document(self, path):
            raise ApiHttpError(422, "PDF exceeds page limit of 300 <b>")

    app = build_ui("http://localhost:8000", client=Api())
    handler = next(fn for fn in app.fns.values() if fn.fn.__name__ == "upload_document")
    message = handler.fn("sample.pdf")[3]
    assert "PDF exceeds page limit of 300 &lt;b&gt;" in message
    assert "<b>" not in message


def test_error_detail_parsing_is_bounded_and_type_checked() -> None:
    from docsqa.ui import _error_detail

    assert _error_detail(b'{"detail": "PDF parsing timed out"}') == "PDF parsing timed out"
    assert _error_detail(b'{"detail": [1]}') == ""
    assert _error_detail(b"not json") == ""
    assert len(_error_detail(b'{"detail": "' + b"x" * 1000 + b'"}')) == 200


def test_duplicate_filenames_get_doc_id_suffix_only_when_needed() -> None:
    from docsqa.ui import _with_filenames

    class Client:
        def list_documents(self):
            return [
                {"doc_id": "aaaaaa111", "source": "same.pdf"},
                {"doc_id": "bbbbbb222", "source": "same.pdf"},
                {"doc_id": "cccccc333", "source": "other.pdf"},
            ]

    def cite(doc):
        return Citation(source=doc, page_start=1, page_end=1, section=None, chunk_id=f"{doc}:1", excerpt="x")

    out = _with_filenames(Client(), [cite("aaaaaa111"), cite("bbbbbb222"), cite("cccccc333"), cite("aaaaaa111")])
    assert [c.source for c in out] == [
        "same.pdf [aaaaaa]", "same.pdf [bbbbbb]", "other.pdf", "same.pdf [aaaaaa]",
    ]


def test_ask_error_shows_api_detail_escaped():
    from docsqa.ui import ApiHttpError, _make_ask_ui_handler

    class Client:
        def ask(self, question, config, doc_ids):
            raise ApiHttpError(400, "prompt <b>too</b> large")

    out = _make_ask_ui_handler(Client())("q", "v2a", None)
    assert "HTTP 400" in out[-1] and "too" in out[-1] and "<b>" not in out[-1]
