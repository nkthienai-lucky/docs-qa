from __future__ import annotations

import math
from dataclasses import dataclass

from .corpus import normalize_text
from .generation import ABSTAIN, build_messages, parse_answer
from .retrieval import Retriever
from .store import Hit

_EXCERPT_MAX = 200
# Hard cap on the full passage a citation carries. Chunks are already bounded
# (512 whitespace tokens, CHUNK_SIZE in api.py), so this only guards against a
# pathological single "token"; five citations stay well under ~100 KB.
CITATION_TEXT_MAX = 16_000
# Conservative token estimate for the prompt guard. The generator's tokenizer
# is not available locally (Ollama/API), so count characters: BPE tokenizers
# average roughly 3.5-4.5 characters per token on English and Vietnamese, so
# ``ceil(chars / 3)`` over-estimates instead of under-estimating.
CHARS_PER_TOKEN = 3
# Chat-template framing per message (role markers, separators).
MESSAGE_OVERHEAD_TOKENS = 8


class PromptBudgetError(ValueError):
    """The question and selected contexts exceed the prompt budget."""


def make_excerpt(text: str, max_chars: int = _EXCERPT_MAX) -> str:
    """First ~max_chars chars of the normalized text, cut at a word boundary."""
    normalized = normalize_text(text)
    if len(normalized) <= max_chars:
        return normalized
    excerpt = normalized[:max_chars]
    # End at a word boundary: back off to the last space inside the window. A
    # window with no space (one very long token) keeps the hard cut rather
    # than shrinking to nothing.
    cut = excerpt.rfind(" ")
    if cut > 0:
        excerpt = excerpt[:cut]
    return excerpt


def estimate_tokens(text: str) -> int:
    """Upper-bound-leaning token estimate: ``ceil(len(text) / CHARS_PER_TOKEN)``."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Estimated prompt tokens for chat ``messages``, including template framing."""
    return sum(
        estimate_tokens(message["content"]) + MESSAGE_OVERHEAD_TOKENS
        for message in messages
    )


def citation_text(text: str, max_chars: int = CITATION_TEXT_MAX) -> str:
    """The full normalized chunk text for the citation inspector, size-bounded."""
    normalized = normalize_text(text)
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars] + " …"


@dataclass(frozen=True)
class Citation:
    source: str
    page_start: int
    page_end: int
    section: str | None
    chunk_id: str
    excerpt: str
    context_index: int = 1
    # Full source passage (the cited chunk), shown when a citation is opened;
    # ``excerpt`` stays the short preview. Empty for older API responses.
    text: str = ""


@dataclass(frozen=True)
class RetrievalInfo:
    configuration: str
    candidates: list[str]
    scores: list[float]


@dataclass(frozen=True)
class AnswerResponse:
    answer: str
    abstained: bool
    citations: list[Citation]
    retrieval: RetrievalInfo


def _citation(hit, context_index: int = 1) -> Citation:
    return Citation(
        source=hit.chunk.doc_id,
        page_start=hit.chunk.page_start,
        page_end=hit.chunk.page_end,
        section=hit.chunk.section,
        chunk_id=hit.chunk.chunk_id,
        excerpt=make_excerpt(hit.chunk.text),
        context_index=context_index,
        text=citation_text(hit.chunk.text),
    )


def _abstain(configuration: str, hits: list[Hit] | None = None) -> AnswerResponse:
    # On a model abstention the hits were still retrieved and shown to the
    # generator, so they stay visible as candidates for debugging and eval.
    hits = hits or []
    return AnswerResponse(
        answer=ABSTAIN,
        abstained=True,
        citations=[],
        retrieval=RetrievalInfo(
            configuration,
            [hit.chunk.chunk_id for hit in hits],
            [hit.score for hit in hits],
        ),
    )


class Pipeline:
    """Grounded QA pipeline: retrieve, then generate, then resolve citations."""

    def __init__(
        self,
        retrievers: dict[str, Retriever],
        generator,
        final_k: int = 5,
        generation_k: int | None = None,
        prompt_token_budget: int | None = None,
    ) -> None:
        if final_k <= 0:
            raise ValueError("final_k must be positive")
        if generation_k is not None and not 0 < generation_k <= final_k:
            raise ValueError("generation_k must be between 1 and final_k")
        if prompt_token_budget is not None and prompt_token_budget <= 0:
            raise ValueError("prompt_token_budget must be positive")
        self.retrievers = retrievers
        self.generator = generator
        self.final_k = final_k
        self.generation_k = generation_k or final_k
        self.prompt_token_budget = prompt_token_budget

    def ask(
        self,
        question: str,
        config: str = "v2a",
        doc_ids: list[str] | None = None,
        hits: list[Hit] | None = None,
    ) -> AnswerResponse:
        if config not in self.retrievers:
            raise KeyError(f"unknown retrieval configuration: {config}")
        normalized_question = normalize_text(question)
        if not normalized_question:
            return _abstain(config)

        if hits is None:
            hits = self.retrievers[config].retrieve(normalized_question, doc_ids)
            if doc_ids is not None:
                allowed = set(doc_ids)
                hits = [hit for hit in hits if hit.chunk.doc_id in allowed]
            hits = hits[: self.final_k]
        else:
            if len(hits) > self.final_k:
                raise ValueError("provided hits cannot exceed final_k")
            if doc_ids is not None:
                allowed = set(doc_ids)
                hits = [hit for hit in hits if hit.chunk.doc_id in allowed]
        if not hits:
            return _abstain(config)

        generation_hits = hits[: self.generation_k]
        messages = build_messages(normalized_question, generation_hits)
        # The budget already excludes the answer reserve; the contexts are
        # counted here, once, as part of the actual prompt.
        if (
            self.prompt_token_budget is not None
            and estimate_prompt_tokens(messages) > self.prompt_token_budget
        ):
            raise PromptBudgetError(
                f"question and contexts exceed the prompt budget of {self.prompt_token_budget}"
            )
        raw = self.generator.generate(messages)
        parsed = parse_answer(raw, n_contexts=len(generation_hits))
        if parsed.abstained:
            if (
                len(generation_hits) > 1
                and (generation_hits[0].score > 0 or generation_hits[1].score > 0)
                and generation_hits[0].score >= 10 * generation_hits[1].score
            ):
                retry_raw = self.generator.generate(
                    build_messages(normalized_question, generation_hits[:1])
                )
                retry_parsed = parse_answer(retry_raw, n_contexts=1)
                if (
                    not retry_parsed.abstained
                    and retry_parsed.cited
                    and not retry_parsed.invalid_cited
                ):
                    return AnswerResponse(
                        answer=retry_parsed.text,
                        abstained=False,
                        citations=[_citation(generation_hits[0], 1)],
                        retrieval=RetrievalInfo(
                            configuration=config,
                            candidates=[hit.chunk.chunk_id for hit in hits],
                            scores=[hit.score for hit in hits],
                        ),
                    )
            return _abstain(config, hits)

        cited_indices = parsed.cited
        if not cited_indices or parsed.invalid_cited:
            return _abstain(config, hits)
        answer = parsed.text
        citations = [
            _citation(generation_hits[index - 1], index) for index in cited_indices
        ]
        return AnswerResponse(
            answer=answer,
            abstained=False,
            citations=citations,
            retrieval=RetrievalInfo(
                configuration=config,
                candidates=[hit.chunk.chunk_id for hit in hits],
                scores=[hit.score for hit in hits],
            ),
        )
