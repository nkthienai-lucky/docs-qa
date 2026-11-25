"""Deterministic contract tests for the two-PDF doc-test golden dataset.

The dataset is verified locally: schema, PDF byte fingerprints and gold spans
are checked against text parsed with ``docsqa.parse.parse_pdf``. No model or
external API is called. ``model_check`` records the checks that still require
a real model once data egress is approved.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docsqa.corpus import doc_id_from_bytes, normalize_text
from docsqa.parse import parse_pdf

ROOT = Path(__file__).parents[2]
DATASET = ROOT / "eval" / "doc-test-golden" / "questions.jsonl"
DOCS = ROOT / "docs" / "doc-test"
PDFS = {
    "CV_NguyenKimThien_AIEngineer.pdf": (
        DOCS / "CV_NguyenKimThien_AIEngineer.pdf"
    ),
    "Phỏng vấn Horus AI – Computer Vision câu hỏi và trả lời mẫu.pdf": (
        DOCS / "Phỏng vấn Horus AI – Computer Vision câu hỏi và trả lời mẫu.pdf"
    ),
}
EXPECTED_DOC_IDS = {
    "CV_NguyenKimThien_AIEngineer.pdf": "5544fb5785a81952",
    "Phỏng vấn Horus AI – Computer Vision câu hỏi và trả lời mẫu.pdf": (
        "16b7d71d90d06777"
    ),
}
if not DATASET.is_file() or not all(path.is_file() for path in PDFS.values()):
    pytest.skip("private doc-test fixtures are not available", allow_module_level=True)

CATEGORIES = {"fact", "multi_chunk", "unanswerable", "cross_doc_distractor"}
REQUIRED_FIELDS = {
    "id",
    "source_pdf",
    "doc_id",
    "question",
    "answer",
    "category",
    "gold_pages",
    "gold_spans",
    "evidence_check",
    "model_check",
}


@pytest.fixture(scope="module")
def records() -> list[dict[str, object]]:
    assert DATASET.is_file(), f"missing golden dataset: {DATASET}"
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(
        DATASET.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        assert isinstance(row, dict), f"line {line_number} is not a JSON object"
        rows.append(row)
    return rows


@pytest.fixture(scope="module")
def parsed_pages() -> dict[str, dict[int, str]]:
    by_pdf: dict[str, dict[int, str]] = {}
    for name, path in PDFS.items():
        blocks = parse_pdf(path, timeout_s=900)
        per_page: dict[int, list[str]] = {}
        for block in blocks:
            per_page.setdefault(block.page, []).append(normalize_text(block.text))
        by_pdf[name] = {
            page: " ".join(texts) for page, texts in per_page.items()
        }
    return by_pdf


def test_golden_dataset_file_exists() -> None:
    assert DATASET.is_file(), f"missing golden dataset: {DATASET}"


def test_records_have_required_schema_and_all_categories(
    records: list[dict[str, object]],
) -> None:
    assert len(records) >= 10, f"expected at least 10 cases, got {len(records)}"

    ids: list[str] = []
    categories: set[str] = set()
    for record in records:
        case_id = str(record.get("id", "<missing>"))
        missing = REQUIRED_FIELDS - record.keys()
        assert not missing, f"{case_id} missing fields: {sorted(missing)}"

        for field in ("id", "source_pdf", "doc_id", "question", "answer"):
            assert isinstance(record[field], str) and str(record[field]).strip(), (
                f"{case_id}: {field} must be a non-empty string"
            )
        assert record["source_pdf"] in PDFS, f"{case_id}: unknown source PDF"
        assert record["category"] in CATEGORIES, (
            f"{case_id}: unknown category {record['category']!r}"
        )
        ids.append(str(record["id"]))
        categories.add(str(record["category"]))

        pages = record["gold_pages"]
        spans = record["gold_spans"]
        assert isinstance(pages, list), f"{case_id}: gold_pages must be a list"
        assert all(
            isinstance(page, int) and not isinstance(page, bool) for page in pages
        ), f"{case_id}: gold_pages must contain integers"
        assert isinstance(spans, list), f"{case_id}: gold_spans must be a list"
        assert all(isinstance(span, str) for span in spans), (
            f"{case_id}: gold_spans must contain strings"
        )

        if record["category"] == "unanswerable":
            assert pages == [] and spans == [], (
                f"{case_id}: unanswerable cases must not claim gold evidence"
            )
        else:
            assert any(span.strip() for span in spans), (
                f"{case_id}: answerable cases need a non-empty gold span"
            )
            assert pages, f"{case_id}: answerable cases need a gold page"

        evidence_check = record["evidence_check"]
        assert isinstance(evidence_check, dict), (
            f"{case_id}: evidence_check must be an object"
        )
        assert evidence_check.get("status") in {"verified", "absence_verified"}, (
            f"{case_id}: invalid evidence_check.status"
        )
        assert isinstance(evidence_check.get("method"), str) and evidence_check[
            "method"
        ].strip(), f"{case_id}: evidence_check.method must be non-empty"

        model_check = record["model_check"]
        assert isinstance(model_check, dict), (
            f"{case_id}: model_check must be an object"
        )
        assert model_check.get("required") is True, (
            f"{case_id}: model_check.required must be true"
        )
        assert model_check.get("status") == "pending", (
            f"{case_id}: model_check.status must be pending without a real model"
        )
        criteria = model_check.get("criteria")
        assert isinstance(criteria, list) and criteria and all(
            isinstance(item, str) and item.strip() for item in criteria
        ), f"{case_id}: model_check.criteria must be a non-empty string list"

    assert len(ids) == len(set(ids)), "duplicate case ids"
    assert categories == CATEGORIES, (
        f"expected all four categories, got {sorted(categories)}"
    )


def test_doc_ids_match_pdf_bytes(
    records: list[dict[str, object]],
) -> None:
    for record in records:
        case_id = str(record.get("id", "<missing>"))
        source = str(record["source_pdf"])
        assert EXPECTED_DOC_IDS[source] == doc_id_from_bytes(PDFS[source].read_bytes())
        assert record["doc_id"] == EXPECTED_DOC_IDS[source], (
            f"{case_id}: doc_id does not match PDF bytes for {source}"
        )


def test_gold_spans_are_located_on_declared_pages(
    records: list[dict[str, object]],
    parsed_pages: dict[str, dict[int, str]],
) -> None:
    for record in records:
        case_id = str(record.get("id", "<missing>"))
        source = str(record["source_pdf"])
        pages = record["gold_pages"]
        page_text = " ".join(
            parsed_pages[source].get(page, "") for page in pages  # type: ignore[union-attr]
        )
        for span in record["gold_spans"]:  # type: ignore[union-attr]
            if not span.strip():
                continue
            assert normalize_text(span) in page_text, (
                f"{case_id}: span {span!r} not found on pages {pages} of {source}"
            )
