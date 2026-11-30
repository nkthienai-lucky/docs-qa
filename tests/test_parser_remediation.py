from __future__ import annotations

import multiprocessing as mp
import time
from types import SimpleNamespace

from docsqa.chunking import Block, chunk_blocks
from docsqa.parse import _blocks_from_items, _collect_worker_result


class Item:
    def __init__(self, text=None, label="text", prov=None, data=None):
        if text is not None:
            self.text = text
        self.label = label
        self.prov = prov or []
        if data is not None:
            self.data = data


class Prov:
    def __init__(self, page_no, charspan=None):
        self.page_no = page_no
        if charspan is not None:
            self.charspan = charspan


class Span:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class Cell:
    def __init__(self, text, start_row, start_col, prov=None):
        self.text = text
        self.start_row = start_row
        self.start_col = start_col
        if prov is not None:
            self.prov = prov


def test_table_cells_are_extracted_with_page_and_row_text() -> None:
    table = Item(
        label="table",
        prov=[Prov(4)],
        data=SimpleNamespace(
            table_cells=[
                Cell("Header", 0, 0),
                Cell("Value", 1, 0),
            ]
        ),
    )

    blocks = _blocks_from_items([table])

    assert [block[0] for block in blocks] == ["Header", "Value"]
    assert {block[1] for block in blocks} == {4}


def test_table_cells_keep_their_own_page_provenance() -> None:
    table = Item(
        label="table",
        prov=[Prov(1)],
        data=SimpleNamespace(
            table_cells=[
                Cell("First", 0, 0, [Prov(2)]),
                Cell("Second", 0, 1, [Prov(3)]),
            ]
        ),
    )

    blocks = _blocks_from_items([table])

    assert [(block[0], block[1]) for block in blocks] == [("First", 2), ("Second", 3)]


def test_section_header_label_is_recognized() -> None:
    heading = Item("Borrow and lend", label="section_header", prov=[Prov(2)])

    blocks = _blocks_from_items([heading])

    assert blocks[0][2] == "Borrow and lend"


def test_multi_page_provenance_keeps_each_page_text() -> None:
    item = Item(
        "A first page sentence. B second page sentence.",
        prov=[
            Prov(7, Span(0, 23)),
            Prov(8, Span(23, 47)),
        ],
    )

    blocks = _blocks_from_items([item])

    assert [(block[0], block[1]) for block in blocks] == [
        ("A first page sentence.", 7),
        ("B second page sentence.", 8),
    ]


def test_table_cell_page_without_item_provenance_does_not_crash() -> None:
    table = Item(
        label="table",
        prov=[],
        data=SimpleNamespace(table_cells=[Cell("Cell text", 0, 0, [Prov(5)])]),
    )

    blocks = _blocks_from_items([table])

    assert [(block[0], block[1]) for block in blocks] == [("Cell text", 5)]


def _delayed_exit(queue) -> None:
    queue.put(("ok", [("text", 1, None)], 1))
    time.sleep(30)


def test_collector_returns_message_without_waiting_for_worker_exit() -> None:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_delayed_exit, args=(queue,))
    process.start()
    started = time.monotonic()

    message = _collect_worker_result(process, queue, timeout_s=3)

    assert message[0] == "ok"
    assert time.monotonic() - started < 2
    process.terminate()
    process.join(timeout=2)


def test_oversized_single_model_token_is_rejected_instead_of_emitted() -> None:
    def tokenizer(text: str) -> int:
        return 100 if text else 0

    chunks = chunk_blocks(
        [Block("verylongtoken", 1)],
        "doc",
        size=10,
        overlap=0,
        count_tokens=tokenizer,
    )

    assert chunks == []


def test_table_without_item_provenance_falls_back_to_cell_page() -> None:
    table = Item(
        label="table",
        prov=[],
        data=SimpleNamespace(
            table_cells=[
                Cell("First", 0, 0, [Prov(5)]),
                Cell("Second", 0, 1),
            ]
        ),
    )

    blocks = _blocks_from_items([table])

    assert [(block[0], block[1]) for block in blocks] == [("First", 5), ("Second", 5)]
