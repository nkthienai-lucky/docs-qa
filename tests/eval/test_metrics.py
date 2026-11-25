from __future__ import annotations

from docsqa.chunking import Chunk
from docsqa.eval.metrics import retrieval_metrics


def chunk(chunk_id: str, page_start: int, page_end: int, text: str) -> Chunk:
    return Chunk(chunk_id, "doc", text, page_start, page_end, None, int(chunk_id))


def test_recall_precision_mrr_on_hand_built_example() -> None:
    retrieved = [
        chunk("0", 1, 1, "not relevant"),
        chunk("1", 3, 4, "contains exact evidence"),
        chunk("2", 8, 8, "other"),
        chunk("3", 9, 9, "another evidence span"),
    ]

    scores = retrieval_metrics(
        retrieved, gold_pages=[4, 9], gold_spans=[], k=3
    )

    assert scores.recall_at_k == 1 / 2
    assert scores.precision_at_k == 1 / 3
    assert scores.reciprocal_rank == 0.5


def test_right_page_without_gold_span_is_not_relevant() -> None:
    retrieved = [chunk("0", 4, 4, "unrelated text printed on the gold page")]

    scores = retrieval_metrics(
        retrieved, gold_pages=[4], gold_spans=["exact evidence"], k=1
    )

    assert scores.precision_at_k == 0.0
    assert scores.reciprocal_rank == 0.0
    assert scores.recall_at_k == 0.0


def test_wrong_page_with_gold_span_is_relevant_and_covers_span() -> None:
    retrieved = [chunk("0", 99, 99, "here is EXACT EVIDENCE in the text")]

    scores = retrieval_metrics(
        retrieved, gold_pages=[4], gold_spans=["exact evidence"], k=1
    )

    assert scores.precision_at_k == 1.0
    assert scores.reciprocal_rank == 1.0
    assert scores.recall_at_k == 1.0


def test_mixed_gold_spans_and_pages_recall_counts_only_covered_spans() -> None:
    retrieved = [
        chunk("0", 4, 4, "right page but no target span"),
        chunk("1", 7, 7, "here is alpha span"),
    ]

    scores = retrieval_metrics(
        retrieved,
        gold_pages=[4, 5, 6],
        gold_spans=["alpha span", "beta span"],
        k=2,
    )

    assert scores.recall_at_k == 1 / 2
    assert scores.precision_at_k == 1 / 2
    assert scores.reciprocal_rank == 0.5
