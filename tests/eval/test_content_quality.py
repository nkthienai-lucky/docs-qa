"""Deterministic pipeline contract checks over locally parsed PDF evidence.

These tests verify parser provenance, retrieval wiring, answer parsing, citation
resolution, and abstention behavior. A fixed generator stands in for a model;
these are not semantic-entailment or answer-quality benchmark scores.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from docsqa.chunking import Chunk, chunk_blocks
from docsqa.corpus import doc_id_from_bytes
from docsqa.generation import ABSTAIN
from docsqa.parse import parse_pdf
from docsqa.pipeline import Pipeline
from docsqa.store import Hit

DOCS = Path(__file__).parents[2] / "docs" / "doc-test"
CV_PDF = DOCS / "CV_NguyenKimThien_AIEngineer.pdf"
HORUS_PDF = DOCS / "Phỏng vấn Horus AI – Computer Vision câu hỏi và trả lời mẫu.pdf"

if not CV_PDF.is_file() or not HORUS_PDF.is_file():
    pytest.skip("private doc-test PDFs are not available", allow_module_level=True)


class FixedRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def retrieve(self, query: str, doc_ids: list[str] | None = None) -> list[Hit]:
        allowed = set(doc_ids) if doc_ids is not None else None
        return [
            Hit(chunk=chunk, score=1.0 - index / 100)
            for index, chunk in enumerate(self.chunks)
            if allowed is None or chunk.doc_id in allowed
        ]


class FixedGenerator:
    """Returns a predetermined response; makes no claim about entailment."""

    def __init__(self, answer: str):
        self.answer = answer
        self.messages: list[dict[str, str]] | None = None

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.answer


def parsed_chunk(pdf: Path, marker: str) -> Chunk:
    blocks = parse_pdf(pdf, timeout_s=900)
    source_blocks = [block for block in blocks if marker in block.text]
    assert source_blocks, f"Parser did not extract expected passage from {pdf.name}"
    doc_id = doc_id_from_bytes(pdf.read_bytes())
    chunks = chunk_blocks(
        source_blocks,
        doc_id=doc_id,
        size=512,
        overlap=0,
        count_tokens=lambda text: len(text.split()),
    )
    return next(chunk for chunk in chunks if marker in chunk.text)


def test_pipeline_ask_resolves_citation_from_parsed_cv_text() -> None:
    evidence = parsed_chunk(CV_PDF, "0.95 mAP50-95")
    generator = FixedGenerator("The license plate model achieved 0.95 mAP50-95. [1]")
    pipeline = Pipeline({"fixture": FixedRetriever([evidence])}, generator, final_k=1)

    response = pipeline.ask("What mAP50-95 did the license plate model achieve?", "fixture")

    assert response.answer == "The license plate model achieved 0.95 mAP50-95. [1]"
    assert response.abstained is False
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.source == doc_id_from_bytes(CV_PDF.read_bytes())
    assert (citation.page_start, citation.page_end) == (1, 1)
    assert citation.chunk_id == evidence.chunk_id
    assert citation.excerpt == (
        "Trained and fine-tuned three core CV models on Vietnamese traffic data: "
        "a 17-class vehicle detector (YOLOv8, 0.4 mAP50-95), a license plate "
        "detection and pose-estimation model (0.95 mAP50-95), and an"
    )
    assert "0.95 mAP50-95" in citation.excerpt
    assert generator.messages is not None
    assert evidence.text in generator.messages[1]["content"]


def test_pipeline_ask_uses_parsed_horus_page_for_citation() -> None:
    evidence = parsed_chunk(HORUS_PDF, "ByteTrack là tracking-by-detection")
    generator = FixedGenerator("ByteTrack ghép track và detection bằng Hungarian dựa trên IoU. [1]")
    pipeline = Pipeline({"fixture": FixedRetriever([evidence])}, generator, final_k=1)

    response = pipeline.ask("Hungarian được dùng như thế nào trong ByteTrack?", "fixture")

    assert response.answer == "ByteTrack ghép track và detection bằng Hungarian dựa trên IoU. [1]"
    assert response.abstained is False
    assert len(response.citations) == 1
    citation = response.citations[0]
    assert citation.source == doc_id_from_bytes(HORUS_PDF.read_bytes())
    assert (citation.page_start, citation.page_end) == (8, 8)
    assert citation.chunk_id == evidence.chunk_id
    assert citation.excerpt == (
        'Trả lời mẫu: "ByteTrack là tracking-by-detection. Mỗi frame, Kalman '
        "Filter dự đoán vị trí mới của từng track, rồi Hungarian ghép track với "
        "detection theo ma trận chi phí dựa trên IoU. Điểm riêng là"
    )
    assert "ByteTrack là tracking-by-detection" in citation.excerpt


def test_pipeline_ask_abstains_on_parsed_evidence_without_supporting_answer() -> None:
    evidence = parsed_chunk(CV_PDF, "0.95 mAP50-95")
    generator = FixedGenerator(ABSTAIN)
    pipeline = Pipeline({"fixture": FixedRetriever([evidence])}, generator, final_k=1)

    response = pipeline.ask("What is the applicant's favorite color?", "fixture")

    assert response.answer == ABSTAIN
    assert response.abstained is True
    assert response.citations == []
    assert response.retrieval.candidates == [evidence.chunk_id]
