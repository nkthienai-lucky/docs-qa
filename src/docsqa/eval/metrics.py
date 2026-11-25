from __future__ import annotations

from dataclasses import dataclass

from ..chunking import Chunk


@dataclass(frozen=True)
class RetrievalScores:
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float


def _is_relevant(chunk: Chunk, gold_pages: set[int], gold_spans: list[str]) -> bool:
    spans = [span.casefold() for span in gold_spans if span]
    if spans:
        # Answer spans are the ground truth when available; a correct page alone
        # does not show that the chunk contains the answer.
        text = chunk.text.casefold()
        return any(span in text for span in spans)
    return any(chunk.page_start <= page <= chunk.page_end for page in gold_pages)


def retrieval_metrics(
    retrieved: list[Chunk],
    gold_pages: list[int],
    gold_spans: list[str],
    k: int,
) -> RetrievalScores:
    if k <= 0:
        raise ValueError("k must be positive")
    top = retrieved[:k]
    span_keys = {span.casefold() for span in gold_spans if span}
    gold = set(gold_pages) | {f"span:{span}" for span in span_keys}
    if not gold:
        raise ValueError("at least one gold page or span is required")

    relevant = [_is_relevant(chunk, set(gold_pages), gold_spans) for chunk in top]
    if span_keys:
        covered = {
            span
            for span in span_keys
            if any(span in chunk.text.casefold() for chunk in top)
        }
        coverage_total = len(span_keys)
    else:
        covered = {
            page
            for page in gold_pages
            if any(chunk.page_start <= page <= chunk.page_end for chunk in top)
        }
        coverage_total = len(set(gold_pages))
    recall = len(covered) / coverage_total
    precision = sum(relevant) / k
    first_relevant = next((index for index, value in enumerate(relevant, 1) if value), None)
    return RetrievalScores(
        recall_at_k=recall,
        precision_at_k=precision,
        reciprocal_rank=1 / first_relevant if first_relevant is not None else 0.0,
    )
