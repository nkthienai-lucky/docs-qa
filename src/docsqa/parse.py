from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path
from queue import Empty
from typing import Any

from .chunking import Block
from .corpus import normalize_text


class IngestError(ValueError):
    pass


def _item_blocks(item: Any) -> list[tuple[str, int | None, str | None]]:
    label = str(getattr(item, "label", "")).lower()
    raw_text = getattr(item, "text", None)
    if "table" in label:
        cells = getattr(getattr(item, "data", None), "table_cells", []) or []
        ordered = sorted(
            cells, key=lambda cell: (getattr(cell, "start_row", 0), getattr(cell, "start_col", 0))
        )
        entries = []
        for cell in ordered:
            text = normalize_text(str(getattr(cell, "text", "")))
            if not text:
                continue
            cell_pages = [
                getattr(prov, "page_no", 0)
                for prov in (getattr(cell, "prov", None) or [])
            ]
            entries.append((text, cell_pages[0] if cell_pages else None))
        texts = [text for text, _ in entries]
    else:
        entries = []
        texts = [normalize_text(str(raw_text))] if raw_text and str(raw_text).strip() else []
    heading = texts[0] if "section_header" in label or "heading" in label else None
    provenance = getattr(item, "prov", None) or []
    pages = [getattr(prov, "page_no", None) for prov in provenance]
    pages = [page for page in pages if isinstance(page, int)]
    if not pages and not any(page is not None for _, page in entries):
        return []
    spans = [
        getattr(prov, "charspan", None)
        for prov in provenance
        if isinstance(getattr(prov, "page_no", None), int)
    ]
    if len(texts) == 1 and len(pages) > 1 and all(
        span is not None and hasattr(span, "start") and hasattr(span, "end") for span in spans
    ):
        full = str(raw_text)
        return [
            (normalize_text(full[span.start : span.end]), page, heading)
            for span, page in zip(spans, pages)
            if full[span.start : span.end].strip()
        ]
    if "table" in label:
        # A cell without its own provenance inherits the table's first page, or
        # the first cell page when the table item itself carries none.
        fallback = pages[0] if pages else next((p for _, p in entries if p is not None), None)
        return [(text, page if page is not None else fallback, heading) for text, page in entries]
    return [(text, pages[0], heading) for text in texts]


def _blocks_from_items(items: Any) -> list[tuple[str, int | None, str | None]]:
    blocks: list[tuple[str, int | None, str | None]] = []
    for item in items:
        blocks.extend(_item_blocks(item))
    return blocks


def pipeline_options() -> Any:
    import torch
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return PdfPipelineOptions(
        do_ocr=False,
        accelerator_options=AcceleratorOptions(device=device, num_threads=4),
    )


_WORKER_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    RuntimeError,
    OSError,
    ImportError,
    AttributeError,
    TypeError,
    IndexError,
    KeyError,
)


def _worker_errors() -> tuple[type[BaseException], ...]:
    """Exceptions the parser worker reports instead of dying silently.

    Docling and its model download path raise ``IndexError``/``KeyError`` on
    malformed PDFs and ``httpx`` errors when a model fetch fails. ``httpx`` is
    a transitive dependency, so it is only added when importable.
    """
    try:
        import httpx
    except ImportError:
        return _WORKER_ERRORS
    return (*_WORKER_ERRORS, httpx.HTTPError, httpx.InvalidURL)


def _convert_to_blocks(path_str: str) -> tuple[list[tuple[str, int | None, str | None]], int]:
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = pipeline_options()
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    result = converter.convert(Path(path_str))
    document = result.document
    items = [item for item, _level in document.iterate_items()]
    return _blocks_from_items(items), len(getattr(document, "pages", {}))


def _parse_worker(path_str: str, queue: Any) -> None:
    errors = _worker_errors()
    try:
        blocks, page_count = _convert_to_blocks(path_str)
        queue.put(("ok", blocks, page_count))
    except errors as exc:
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _collect_worker_result(process: mp.Process, queue: Any, timeout_s: int) -> Any:
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _stop_worker(process)
            raise IngestError("parse timed out")
        try:
            message = queue.get(timeout=min(0.1, remaining))
        except Empty:
            if not process.is_alive():
                process.join()
                raise IngestError("parser worker exited without text")
            continue
        # The full result is already in hand. Do not discard it because a
        # worker is slow to release model resources after queue.put().
        return message


def _stop_worker(process: mp.Process, grace_s: float = 5.0) -> None:
    """Terminate a still-running worker and reap it so no zombie is left."""
    if process.is_alive():
        process.terminate()
    process.join(grace_s)
    if process.is_alive():
        process.kill()
        process.join()


def parse_pdf(path: Path, max_pages: int = 300, timeout_s: int = 300) -> list[Block]:
    if timeout_s <= 0:
        raise IngestError("parse timed out")
    if not path.exists() or path.suffix.lower() != ".pdf":
        raise IngestError("input must be an existing PDF")
    try:
        data = path.read_bytes()
    except OSError as error:
        raise IngestError(f"cannot read PDF {path.name}: {error}") from error
    if not data.startswith(b"%PDF-"):
        raise IngestError("input is not a PDF")
    if b"/Encrypt" in data[:100_000] or b"/Encrypt" in data[-100_000:]:
        raise IngestError("encrypted PDFs are not supported")

    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_parse_worker, args=(str(path), queue))
    process.start()
    message = _collect_worker_result(process, queue, timeout_s)
    _stop_worker(process)
    if message[0] == "error":
        raise IngestError(message[1])
    _, raw_blocks, page_count = message
    if page_count > max_pages:
        raise IngestError(f"PDF exceeds page limit of {max_pages}")
    blocks = [Block(text, page, heading) for text, page, heading in raw_blocks]
    if not blocks or len(" ".join(block.text for block in blocks)) < 20:
        raise IngestError("PDF contains no usable text")
    return blocks
