from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .corpus import normalize_text


@dataclass(frozen=True)
class Block:
    text: str
    page: int
    heading: str | None = None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    page_start: int
    page_end: int
    section: str | None
    ordinal: int


TokenCounter = Callable[[str], int]


def _sections(blocks: list[Block]) -> list[tuple[str | None, list[Block]]]:
    sections: list[tuple[str | None, list[Block]]] = []
    current_heading: str | None = None
    current: list[Block] = []
    for block in blocks:
        heading = normalize_text(block.heading) if block.heading else None
        if heading is not None and current:
            sections.append((current_heading, current))
            current = []
        if heading is not None:
            current_heading = heading
        if normalize_text(block.text):
            current.append(Block(normalize_text(block.text), block.page, current_heading))
    if current:
        sections.append((current_heading, current))
    return sections


def _packed_sections(
    blocks: list[Block], size: int, count_tokens: TokenCounter
) -> list[tuple[str | None, list[tuple[str, int]]]]:
    """Pack consecutive whole sections into groups that fit in one chunk.

    Docling tags many short labels ("Exercises", "Language help") as section
    headers; one chunk per header would produce hundreds of tiny chunks. Whole
    sections are packed while the group still fits in ``size``; a group takes
    the heading of its first section. A section larger than ``size`` forms its
    own group and is windowed with overlap by the caller.
    """
    groups: list[tuple[str | None, list[tuple[str, int]]]] = []
    group_section: str | None = None
    group: list[tuple[str, int]] = []
    for section, section_blocks in _sections(blocks):
        tokens = [
            (token, block.page) for block in section_blocks for token in block.text.split()
        ]
        if not tokens:
            continue
        if group:
            combined = " ".join(token for token, _ in [*group, *tokens])
            if count_tokens(combined) <= size:
                group.extend(tokens)
                continue
            groups.append((group_section, group))
        group_section, group = section, tokens
    if group:
        groups.append((group_section, group))
    return groups


def chunk_blocks(
    blocks: list[Block],
    doc_id: str,
    size: int,
    overlap: int,
    count_tokens: TokenCounter,
) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap must be smaller than size")

    chunks: list[Chunk] = []
    for section, token_pages in _packed_sections(blocks, size, count_tokens):
        # The public token counter may be a model tokenizer. The built-in
        # window uses whitespace tokens, and validates the resulting text with
        # the supplied counter before accepting it.
        start = 0
        while start < len(token_pages):
            end = min(len(token_pages), start + size)
            window = token_pages[start:end]
            text = " ".join(token for token, _ in window)
            while count_tokens(text) > size and end > start + 1:
                end -= 1
                window = token_pages[start:end]
                text = " ".join(token for token, _ in window)
            if count_tokens(text) > size:
                start += 1
                continue
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{ordinal}",
                    doc_id=doc_id,
                    text=text,
                    page_start=min(page for _, page in window),
                    page_end=max(page for _, page in window),
                    section=section,
                    ordinal=ordinal,
                )
            )
            if end == len(token_pages):
                break
            start = max(start + 1, end - overlap)
    return chunks
