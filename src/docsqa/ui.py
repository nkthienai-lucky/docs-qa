from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import secrets
from dataclasses import replace
from html import escape
from pathlib import Path
from typing import Any, Protocol
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import gradio as gr

from .pipeline import AnswerResponse, Citation, RetrievalInfo
from .uploads import DEFAULT_MAX_BYTES

_RETRIEVAL_CONFIGS = [
    ("V1 · Dense vector search", "v1"),
    ("V2a · Dense search + reranking", "v2a"),
    ("V2b · Hybrid search + reranking", "v2b"),
    ("V2b · Hybrid search, no reranking", "v2b_norerank"),
]
_UPLOAD_TIMEOUT_S = 960


def answer_display_text(answer: str) -> str:
    """Return answer text unchanged for a plain-text Gradio component."""
    return answer


def render_answer(answer: str) -> str:
    """Return the answer as plain text without parsing Markdown."""
    return answer_display_text(answer)


def render_citation(citation: Citation) -> str:
    """Render citation metadata and its source passage as plain text.

    The opened citation shows the full cited chunk (``text``); responses from
    an older API without it fall back to the short excerpt.
    """
    section = citation.section if citation.section else "(no section)"
    header = (
        f"Source: {citation.source}\n"
        f"Pages: {citation.page_start}-{citation.page_end}\n"
        f"Section: {section}\n"
        f"Chunk ID: {citation.chunk_id}\n"
    )
    full_text = getattr(citation, "text", "")
    if full_text:
        return header + f"Passage:\n{full_text}"
    return header + f"Excerpt: {citation.excerpt}"


def _citation_label(index: int, citation: Citation) -> str:
    page_label = (
        f"page {citation.page_start}"
        if citation.page_start == citation.page_end
        else f"pages {citation.page_start}–{citation.page_end}"
    )
    section = citation.section or "(no section)"
    return (
        f"[{index}] {citation.source} · {page_label} · {section}"
    )


def _citation_labels(citations: list[Citation]) -> list[str]:
    return [
        _citation_label(getattr(citation, "context_index", index), citation)
        for index, citation in enumerate(citations, 1)
    ]


def _selected_citation_detail(
    citations: list[Citation], selected: str | int | None
) -> str:
    if not citations or selected in (None, ""):
        return "Select a source to inspect its excerpt."

    if isinstance(selected, int):
        matching = [
            index
            for index, citation in enumerate(citations)
            if getattr(citation, "context_index", index + 1) == selected
        ]
        if not matching:
            return "Select a source to inspect its excerpt."
        index = matching[0]
    else:
        labels = _citation_labels(citations)
        try:
            index = labels.index(selected)
        except ValueError:
            return "Select a source to inspect its excerpt."
    if index < 0 or index >= len(citations):
        return "Select a source to inspect its excerpt."
    return render_citation(citations[index])


def _make_citation_selection_handler(citations: list[Citation]):
    """Return a deterministic handler for selecting one citation."""
    labels = _citation_labels(citations)

    def handle_selection(selected: str | int | None) -> tuple[list[str], str]:
        return labels, _selected_citation_detail(citations, selected)

    return handle_selection


def _make_document_selection_handler(items: list[dict[str, Any]]):
    """Return document choices and a readable summary of selected documents."""
    documents = {str(item.get("doc_id", "")): item for item in items}
    choices = []
    for doc_id, item in documents.items():
        source = str(item.get("source", ""))
        status = str(item.get("status", "indexed"))
        chunk_count = item.get("chunk_count", 0)
        label = f"{source} ({doc_id}) · {status} · {chunk_count} chunks"
        choices.append((label, doc_id))

    def handle_selection(selected: list[str] | None) -> tuple[list[tuple[str, str]], str]:
        selected_ids = [doc_id for doc_id in (selected or []) if doc_id in documents]
        if not selected_ids:
            detail = "No documents selected. All indexed documents will be searched."
        else:
            detail = "\n\n".join(
                f"{documents[doc_id].get('source', '')} ({doc_id})\n"
                f"Status: {documents[doc_id].get('status', 'indexed')}\n"
                f"Chunks: {documents[doc_id].get('chunk_count', 0)}"
                for doc_id in selected_ids
            )
        return choices, detail

    return handle_selection


def _with_filenames(client: object, citations: list[Citation]) -> list[Citation]:
    """Show document filenames instead of hash ids; keep ids if lookup fails."""
    lister = getattr(client, "list_documents", None)
    if not citations or lister is None:
        return citations
    try:
        names = {
            str(item.get("doc_id", "")): str(item.get("source", ""))
            for item in lister()
        }
    except (ValueError, RuntimeError, OSError, AttributeError, http.client.HTTPException, urllib_error.URLError):
        return citations
    labelled = [
        (citation, names.get(citation.source) or citation.source)
        for citation in citations
    ]
    docs_per_label: dict[str, set[str]] = {}
    for citation, label in labelled:
        docs_per_label.setdefault(label, set()).add(citation.source)
    return [
        replace(
            citation,
            source=f"{label} [{citation.source[:6]}]"
            if len(docs_per_label[label]) > 1
            else label,
        )
        for citation, label in labelled
    ]


def _make_ask_ui_handler(client: object):
    """Ask handler that also populates the selectable citation inspector."""
    def handle_ask(
        question: str, config: str, doc_ids: list[str] | None
    ) -> tuple[str, Any, str, list[Citation], str]:
        try:
            selected = [value for value in (doc_ids or []) if value]
            response = client.ask(question, config, selected or None)
            citations = _with_filenames(client, response.citations)
            labels = _citation_labels(citations)
            selected_label = labels[0] if labels else None
            detail = _selected_citation_detail(citations, selected_label)
            return (
                answer_display_text(response.answer),
                gr.update(choices=labels, value=selected_label),
                detail,
                citations,
                (
                    "Answer abstained; no supported answer was found."
                    if response.abstained
                    else "Answer ready."
                ),
            )
        except (ValueError, RuntimeError, OSError, http.client.HTTPException, urllib_error.URLError) as error:
            return (
                "",
                gr.update(choices=[], value=None),
                "Select a source to inspect its excerpt.",
                [],
                f"Unable to get an answer: {_safe_error(error)}",
            )

    return handle_ask


def _answer_response(data: dict[str, Any]) -> AnswerResponse:
    citations = [Citation(**item) for item in data.get("citations", [])]
    retrieval_data = data.get("retrieval") or {}
    retrieval = RetrievalInfo(
        configuration=retrieval_data.get("configuration", "v1"),
        candidates=retrieval_data.get("candidates", []),
        scores=retrieval_data.get("scores", []),
    )
    return AnswerResponse(
        answer=str(data.get("answer", "")),
        abstained=bool(data.get("abstained", False)),
        citations=citations,
        retrieval=retrieval,
    )


class _Response(Protocol):
    def raise_for_status(self) -> None: ...

    def json(self) -> Any: ...


class _Transport(Protocol):
    def get(self, url: str) -> _Response: ...

    def post(self, url: str, **kwargs: Any) -> _Response: ...


class ApiHttpError(RuntimeError):
    """HTTP error from the API; ``detail`` is a bounded plain-text API message."""

    def __init__(self, status: int, detail: str = "") -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.detail = detail


def _error_detail(raw: bytes) -> str:
    try:
        detail = json.loads(raw.decode("utf-8")).get("detail")
    except (ValueError, AttributeError, UnicodeDecodeError):
        return ""
    if not isinstance(detail, str):
        return ""
    return "".join(c for c in detail if c.isprintable())[:200]


class _UrllibResponse:
    def __init__(self, response: Any) -> None:
        self._response = response

    def raise_for_status(self) -> None:
        status = getattr(self._response, "status", 200)
        if status >= 400:
            try:
                detail = _error_detail(self._response.read(4096))
            except Exception:  # noqa: BLE001 - detail is best-effort
                detail = ""
            raise ApiHttpError(status, detail)

    def json(self) -> Any:
        return json.loads(self._response.read().decode("utf-8"))


class _UrllibTransport:
    """Standard-library transport that streams bounded multipart uploads."""

    def __init__(self, timeout: float = _UPLOAD_TIMEOUT_S) -> None:
        self.timeout = timeout

    def _send(self, request: urllib_request.Request) -> _UrllibResponse:
        try:
            response = urllib_request.urlopen(request, timeout=self.timeout)
        except urllib_error.HTTPError as error:
            try:
                detail = _error_detail(error.read(4096))
            except Exception:  # noqa: BLE001 - detail is best-effort
                detail = ""
            raise ApiHttpError(error.code, detail) from None
        return _UrllibResponse(response)

    def get(self, url: str) -> _Response:
        return self._send(urllib_request.Request(url))

    def _post_multipart(
        self, url: str, filename: str, file_obj: Any, content_type: str
    ) -> _Response:
        parsed = urllib_parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("API base must be an HTTP or HTTPS URL")
        boundary = "docsqa-" + secrets.token_hex(16)
        safe_name = (
            Path(filename).name.replace("\\", "_").replace('"', "%22")
            .replace("\r", "%0D").replace("\n", "%0A")
        )
        prefix = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode()
        suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
        file_size = file_obj.seek(0, 2)
        file_obj.seek(0)
        content_length = len(prefix) + file_size + len(suffix)
        connection_type = (
            http.client.HTTPSConnection if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connection_type(parsed.hostname, parsed.port, timeout=self.timeout)
        target = urllib_parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
        try:
            connection.putrequest("POST", target)
            connection.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            connection.putheader("Content-Length", str(content_length))
            connection.endheaders()
            connection.send(prefix)
            while chunk := file_obj.read(64 * 1024):
                connection.send(chunk)
            connection.send(suffix)
            return _UrllibResponse(connection.getresponse())
        except Exception:
            connection.close()
            raise

    def post(self, url: str, **kwargs: Any) -> _Response:
        if "json" in kwargs:
            body = json.dumps(kwargs["json"]).encode("utf-8")
            request = urllib_request.Request(
                url, data=body,
                headers={**kwargs.get("headers", {}), "Content-Type": "application/json"},
            )
            return self._send(request)

        filename, file_obj, content_type = kwargs["files"]["file"]
        return self._post_multipart(url, filename, file_obj, content_type)


class _ApiClient:
    """Small injectable client boundary for the existing FastAPI routes."""

    def __init__(self, api_base: str, transport: _Transport | None = None) -> None:
        self.api_base = api_base.rstrip("/")
        self._transport = transport or _UrllibTransport()

    def list_documents(self) -> list[dict[str, Any]]:
        response = self._transport.get(f"{self.api_base}/documents")
        response.raise_for_status()
        return response.json()

    def upload_document(self, filepath: str | Path) -> dict[str, Any]:
        path = Path(filepath)
        size = path.stat().st_size
        if size > DEFAULT_MAX_BYTES:
            raise ValueError(
                f"upload of {size} bytes exceeds the {DEFAULT_MAX_BYTES:,}-byte limit"
            )
        with path.open("rb") as file:
            response = self._transport.post(
                f"{self.api_base}/documents",
                files={"file": (path.name, file, "application/pdf")},
            )
        response.raise_for_status()
        return response.json()

    def configure(self, payload: dict[str, str]) -> dict[str, str]:
        token = os.environ.get("DOCSQA_ADMIN_TOKEN", "")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        response = self._transport.post(
            f"{self.api_base}/config", json=payload, headers=headers
        )
        response.raise_for_status()
        return response.json()

    def ask(
        self, question: str, config: str, doc_ids: list[str] | None
    ) -> AnswerResponse:
        response = self._transport.post(
            f"{self.api_base}/ask",
            json={"question": question, "config": config, "doc_ids": doc_ids},
        )
        response.raise_for_status()
        return _answer_response(response.json())


def _safe_error(error: Exception) -> str:
    detail = getattr(error, "detail", "")
    text = f"{error}: {detail}" if detail else str(error)
    return escape(text, quote=True)


def _make_ask_handler(client: object):
    def handle_ask(
        question: str, config: str, doc_ids: list[str] | None
    ) -> tuple[str, str, str]:
        try:
            selected = [value for value in (doc_ids or []) if value]
            response = client.ask(question, config, selected or None)
            citation_text = "\n\n".join(
                render_citation(citation) for citation in response.citations
            )
            return (
                answer_display_text(response.answer),
                citation_text or "No citations available.",
                (
                    "Answer abstained; no supported answer was found."
                    if response.abstained
                    else "Answer ready."
                ),
            )
        except (ValueError, RuntimeError, OSError, http.client.HTTPException, urllib_error.URLError) as error:
            return "", "No citations available.", f"Unable to get an answer: {_safe_error(error)}"

    return handle_ask


def build_ui(api_base: str, client: object | None = None) -> gr.Blocks:
    """Build a Gradio client for document upload, retrieval, and QA."""
    api = client if client is not None else _ApiClient(api_base)
    css = """
    :root { --body-text-size: 16px; }
    body, textarea, input, button { font-family: "Atkinson Hyperlegible", system-ui, sans-serif; }
    textarea, input { font-size: var(--body-text-size) !important; }
    button:focus-visible, input:focus-visible, textarea:focus-visible {
        outline: 3px solid #1e3a5f !important;
        outline-offset: 2px;
    }
    """

    # Gradio 5.50 deprecates both Blocks(css=...) and Blocks(head=...), while
    # Blocks.launch() in this pinned version accepts neither. Set the instance
    # head directly after construction so no deprecated argument path runs.
    with gr.Blocks(title="Docs QA") as app:
        app.head = f"<style>{css}</style>"
        gr.Markdown("# Docs QA")
        gr.Markdown(
            "Upload a PDF, ask a question, and inspect the exact source used for the answer."
        )

        gr.Markdown("## 1. Add documents")
        with gr.Row():
            upload = gr.File(
                label="PDF file",
                file_types=[".pdf"],
                type="filepath",
            )
            upload_button = gr.Button("Upload and index", variant="secondary")
        upload_status = gr.Textbox(label="Upload status", interactive=False)

        documents = gr.CheckboxGroup(
            label="Limit search to these documents (optional)",
            choices=[],
            info="Each option shows indexing status and chunk count. Leave all unchecked to search every indexed document.",
        )
        selected_documents = gr.Textbox(
            label="Selected document details",
            value="No documents selected. All indexed documents will be searched.",
            lines=3,
            interactive=False,
        )
        with gr.Row():
            refresh_button = gr.Button("Refresh document list", variant="secondary")
            document_status = gr.Textbox(
                label="Document list status", interactive=False
            )
            refresh_state = gr.State(value=False)

        gr.Markdown("## 2. Ask a question")
        question = gr.Textbox(
            label="Question",
            placeholder="Ask a question about the indexed documents",
            lines=3,
        )
        config = gr.Dropdown(
            label="Retrieval strategy",
            choices=_RETRIEVAL_CONFIGS,
            value="v2a",
            info=(
                "Dense search finds semantically similar passages. Hybrid adds keyword search; "
                "reranking reorders candidates for relevance."
            ),
        )
        ask_button = gr.Button("Ask", variant="primary")
        ask_status = gr.Textbox(label="Answer status", interactive=False)

        gr.Markdown("## 3. Runtime setup (local API only)")
        gr.Markdown(
            "Configure API providers for this runtime. Values are sent only to the "
            "connected API; keys are cleared after a successful apply. The API needs "
            "`RUNTIME_CONFIG_EDITABLE=true` and a server-side `DOCSQA_ADMIN_TOKEN`. "
            "Keep both services behind private, authenticated access."
        )
        with gr.Accordion("Provider URLs, keys and models", open=False):
            with gr.Row():
                gen_provider = gr.Dropdown(
                    label="Generation provider",
                    choices=["ollama", "openai_compatible"],
                    value="ollama",
                )
                emb_provider = gr.Dropdown(
                    label="Embedding provider",
                    choices=["ollama", "openai_compatible"],
                    value="ollama",
                )
                rerank_provider = gr.Dropdown(
                    label="Rerank provider",
                    choices=["local", "api", "cloudflare"],
                    value="local",
                )
            with gr.Row():
                chat_url = gr.Textbox(label="Chat base URL", type="password")
                chat_token = gr.Textbox(label="Chat API key", type="password")
                chat_model = gr.Textbox(label="Chat model")
            with gr.Row():
                emb_url = gr.Textbox(label="Embedding base URL", type="password")
                emb_token = gr.Textbox(label="Embedding API key", type="password")
                emb_model = gr.Textbox(label="Embedding model")
            with gr.Row():
                rank_url = gr.Textbox(label="Rerank base URL", type="password")
                rank_token = gr.Textbox(label="Rerank API key", type="password")
                rank_model = gr.Textbox(label="Rerank model")
            query_instruction = gr.Textbox(
                label="Embedding query instruction",
                value="Given a web search query, retrieve relevant passages",
            )
            config_status = gr.Textbox(label="Runtime setup status", interactive=False)
            apply_config = gr.Button("Apply runtime setup", variant="secondary")

        gr.Markdown("## 4. Answer and sources")
        answer = gr.Textbox(label="Answer", lines=6, interactive=False)
        citation_state = gr.State([])
        citation_picker = gr.Radio(
            label="Sources (select one to inspect)",
            choices=[],
            type="value",
            interactive=True,
        )
        citation_detail = gr.Textbox(
            label="Selected source passage",
            value="Select a source to inspect its excerpt.",
            lines=12,
            interactive=False,
        )
        with gr.Accordion("About retrieval strategies", open=False):
            gr.Markdown(
                "- **V1 · Dense vector search:** semantic matching; fastest baseline.\n"
                "- **V2a · Dense + reranking:** reranks semantic candidates.\n"
                "- **V2b · Hybrid + reranking:** combines semantic and keyword search, then reranks.\n"
                "- **V2b · Hybrid, no reranking:** combines semantic and keyword search without the reranking step."
            )

        def refresh_documents() -> tuple[Any, str, bool]:
            try:
                found = api.list_documents()
                choices, _ = _make_document_selection_handler(found)([])
                return gr.update(choices=choices, value=[]), (
                    f"{len(found)} document(s) listed. Status and chunk counts appear beside each document."
                    if found
                    else "No indexed documents yet. Upload a PDF to get started."
                ), True
            except (ValueError, RuntimeError, OSError, http.client.HTTPException, urllib_error.URLError):
                return gr.update(choices=[], value=[]), (
                    "Could not load documents. Check the API connection and try refreshing."
                ), False

        def upload_document(filepath: str | None) -> tuple[str | None, Any, str, str]:
            if not filepath:
                return None, gr.update(), "", "Choose a PDF to upload."
            try:
                result = api.upload_document(filepath)
                group, list_status, list_succeeded = refresh_documents()
                source = escape(
                    str(result.get("source", Path(filepath).name)), quote=True
                )
                if not list_succeeded:
                    return (
                        "",
                        group,
                        list_status,
                        f"Uploaded {source}, but the document list did not refresh.",
                    )
                return None, group, list_status, f"Uploaded and indexed {source}."
            except ApiHttpError as error:
                reason = escape(error.detail, quote=True)
                return None, gr.update(), "", (
                    f"Upload failed: {reason}." if reason else "Upload failed. Check that the PDF is valid and the API is available."
                )
            except (ValueError, RuntimeError, OSError, http.client.HTTPException, urllib_error.URLError):
                return None, gr.update(), "", "Upload failed. Check that the PDF is valid and the API is available."

        def show_selected_document(selected: list[str] | None) -> str:
            try:
                items = api.list_documents()
                _, detail = _make_document_selection_handler(items)(selected)
                return detail
            except (ValueError, RuntimeError, OSError, http.client.HTTPException, urllib_error.URLError):
                return "Could not load selected document details. Refresh the document list and try again."

        def show_selected_citation(
            selected: str | None, citations: list[Citation]
        ) -> str:
            return _selected_citation_detail(citations, selected)

        def apply_runtime_setup(
            gen, emb, rank, c_url, c_token, c_model,
            e_url, e_token, e_model, r_url, r_token, r_model, instruction,
        ) -> tuple[str, Any, Any, Any]:
            payload = {
                "runtime_generation_provider": gen,
                "runtime_embedding_provider": emb,
                "runtime_rerank_provider": rank,
                "runtime_chat_base_url": c_url,
                "runtime_chat_token": c_token,
                "runtime_chat_model": c_model,
                "runtime_embedding_base_url": e_url,
                "runtime_embedding_token": e_token,
                "runtime_embedding_model": e_model,
                "runtime_rerank_base_url": r_url,
                "runtime_rerank_token": r_token,
                "runtime_rerank_model": r_model,
                "runtime_embedding_query_instruction": instruction,
            }
            try:
                api.configure(payload)
                return "Runtime setup applied. Check /ready for index state.", "", "", ""
            except (ValueError, RuntimeError, OSError, http.client.HTTPException, urllib_error.URLError) as error:
                return (
                    f"Runtime setup failed: {_safe_error(error)}",
                    gr.update(), gr.update(), gr.update(),
                )

        refresh_button.click(
            refresh_documents,
            outputs=[documents, document_status, refresh_state],
            show_progress="minimal",
        )
        documents.change(
            show_selected_document,
            inputs=[documents],
            outputs=[selected_documents],
        )
        app.load(
            refresh_documents,
            outputs=[documents, document_status, refresh_state],
            show_progress="minimal",
        )
        upload_button.click(
            upload_document,
            inputs=[upload],
            outputs=[upload, documents, document_status, upload_status],
            show_progress="full",
        )
        apply_config.click(
            apply_runtime_setup,
            inputs=[
                gen_provider, emb_provider, rerank_provider,
                chat_url, chat_token, chat_model,
                emb_url, emb_token, emb_model,
                rank_url, rank_token, rank_model, query_instruction,
            ],
            outputs=[config_status, chat_token, emb_token, rank_token],
            show_progress="full",
        )
        ask_button.click(
            _make_ask_ui_handler(api),
            inputs=[question, config, documents],
            outputs=[
                answer,
                citation_picker,
                citation_detail,
                citation_state,
                ask_status,
            ],
            show_progress="full",
        )
        citation_picker.change(
            show_selected_citation,
            inputs=[citation_picker, citation_state],
            outputs=[citation_detail],
        )

    return app


def serve_ui() -> Any:
    """Launch the UI using the configured local API base URL and auth."""
    api_base = os.environ.get("DOCSQA_API_BASE", "http://127.0.0.1:8000")
    username = os.environ.get("DOCSQA_UI_USERNAME")
    admin_token = os.environ.get("DOCSQA_UI_ADMIN_TOKEN")
    if bool(username) != bool(admin_token):
        raise RuntimeError(
            "both DOCSQA_UI_USERNAME and DOCSQA_UI_ADMIN_TOKEN must be set together"
        )
    auth = (username, admin_token) if username and admin_token else None
    app = build_ui(api_base)
    return launch_ui(app, port=7860, auth=auth)


def launch_ui(
    app: gr.Blocks,
    *,
    port: int = 7860,
    inbrowser: bool = False,
    prevent_thread_lock: bool = False,
    auth: tuple[str, str] | None = None,
) -> Any:
    """Launch with a validated bind host (loopback by default) and optional auth."""
    host = os.environ.get("DOCSQA_UI_HOST", "127.0.0.1")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if (
            len(host) > 253
            or not re.fullmatch(
                r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
                r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*",
                host,
            )
            or re.fullmatch(r"[0-9.]+", host)
        ):
            raise ValueError("DOCSQA_UI_HOST must be an IP address or hostname") from None
    launch_kwargs = {
        "server_name": host,
        "server_port": port,
        "inbrowser": inbrowser,
        "prevent_thread_lock": prevent_thread_lock,
    }
    if auth is not None:
        launch_kwargs["auth"] = auth
    return app.launch(**launch_kwargs)
