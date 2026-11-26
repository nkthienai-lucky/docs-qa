from __future__ import annotations

from docsqa.generation import ABSTAIN
from docsqa.pipeline import AnswerResponse, Citation, Pipeline
from docsqa.store import Hit
from docsqa.ui import _citation_labels, _selected_citation_detail
from tests.test_pipeline import _chunk


class Generator:
    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, messages):
        return self.text


def response(text: str) -> AnswerResponse:
    pipeline = Pipeline({"v1": object()}, Generator(text), final_k=5)
    hits = [Hit(_chunk(index, f"chunk {index}"), 0.9 - index / 10) for index in range(3)]
    return pipeline.ask("q", config="v1", hits=hits)


def test_lone_marker_three_keeps_context_index_three() -> None:
    answer = response("Claim [3]")

    assert [citation.context_index for citation in answer.citations] == [3]
    assert answer.citations[0].chunk_id == "doc:2"


def test_reversed_markers_keep_original_context_numbers() -> None:
    answer = response("Second [2] first [1]")

    assert [citation.context_index for citation in answer.citations] == [2, 1]


def test_unresolved_marker_rejects_answer() -> None:
    answer = response("Supported [1] unsupported [9]")

    assert answer.abstained is True
    assert answer.citations == []


def test_ui_labels_original_marker_number() -> None:
    citation = Citation("doc", 1, 1, None, "doc:0", "Excerpt", context_index=3)

    assert _citation_labels([citation]) == ["[3] doc · page 1 · (no section)"]


def test_abstention_retry_rejects_invalid_marker() -> None:
    class RetryGenerator:
        calls = 0

        def generate(self, messages):
            self.calls += 1
            return ABSTAIN if self.calls == 1 else "Retry [1] [9]"

    pipeline = Pipeline({"v1": object()}, RetryGenerator(), final_k=5)
    hit = Hit(_chunk(0, "a"), 20.0)
    other = Hit(_chunk(1, "b"), 1.0)

    response = pipeline.ask("q", config="v1", hits=[hit, other])

    assert response.abstained is True
    assert response.citations == []


def test_ui_int_selection_uses_original_marker_number() -> None:
    citation = Citation("doc", 1, 1, None, "doc:0", "Excerpt", context_index=3)

    assert "doc:0" in _selected_citation_detail([citation], 3)
    assert "Select a source" in _selected_citation_detail([citation], 1)
