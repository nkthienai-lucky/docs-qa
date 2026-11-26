from __future__ import annotations

import ast
from pathlib import Path

from fastapi.testclient import TestClient

import docsqa.ingest as ingest_module
from docsqa.api import create_app
from tests.test_api import PDF_BYTES, FakePipeline, FakeStore, fake_parse_pdf


def test_parser_exception_detail_does_not_reach_client(tmp_path: Path, monkeypatch) -> None:
    def failing_parse(path, max_pages=300, timeout_s=300):
        raise ingest_module.IngestError("RuntimeError: /private/models/cache/bad-model")

    monkeypatch.setattr(ingest_module, "parse_pdf", failing_parse)
    client = TestClient(create_app(FakePipeline(), FakeStore(), tmp_path / "uploads"))

    response = client.post(
        "/documents",
        files={"file": ("bad.pdf", PDF_BYTES, "application/pdf")},
    )

    assert response.status_code == 422
    assert "/private/models/cache" not in response.text
    assert "bad-model" not in response.text
    assert "PDF" in response.text or "parse" in response.text.lower()

    monkeypatch.setattr(ingest_module, "parse_pdf", fake_parse_pdf)


def test_timeout_error_detail_does_not_reach_client(tmp_path: Path, monkeypatch) -> None:
    def failing_parse(path, max_pages=300, timeout_s=300):
        raise ingest_module.IngestError(
            "TimeoutError: upstream /private/model-cache timed out"
        )

    monkeypatch.setattr(ingest_module, "parse_pdf", failing_parse)
    client = TestClient(create_app(FakePipeline(), FakeStore(), tmp_path / "uploads"))

    response = client.post(
        "/documents",
        files={"file": ("bad.pdf", PDF_BYTES, "application/pdf")},
    )

    assert response.status_code == 422
    assert "/private/model-cache" not in response.text
    assert "TimeoutError" not in response.text

    monkeypatch.setattr(ingest_module, "parse_pdf", fake_parse_pdf)


def test_upload_holds_runtime_reader_gate_before_ingestion_gate() -> None:
    source = Path(__file__).resolve().parents[1] / "src/docsqa/api.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    upload = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "upload"
    )
    names = [ast.unparse(decorator) for decorator in upload.decorator_list]

    assert names.index("concurrent_reader") < names.index("single_ingestion")
