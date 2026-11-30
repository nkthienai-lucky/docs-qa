from docsqa.chunking import Block, chunk_blocks


def count_tokens(text: str) -> int:
    return len(text.split())


def test_chunks_never_exceed_size_and_overlap_is_64() -> None:
    words = [f"w{i}" for i in range(700)]
    chunks = chunk_blocks(
        [Block(" ".join(words), page=1, heading="Unit 1")],
        doc_id="doc",
        size=256,
        overlap=64,
        count_tokens=count_tokens,
    )

    assert all(count_tokens(chunk.text) <= 256 for chunk in chunks)
    assert chunks[0].text.split()[-64:] == chunks[1].text.split()[:64]


def test_chunk_spanning_pages_sets_page_start_lt_page_end() -> None:
    chunks = chunk_blocks(
        [Block("alpha beta", 1, "A"), Block("gamma delta", 2, None)],
        doc_id="doc",
        size=10,
        overlap=0,
        count_tokens=count_tokens,
    )

    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_small_consecutive_sections_are_packed_into_one_chunk() -> None:
    chunks = chunk_blocks(
        [Block("one two", 1, "A"), Block("three four", 2, "B")],
        doc_id="doc",
        size=10,
        overlap=0,
        count_tokens=count_tokens,
    )

    assert [chunk.text for chunk in chunks] == ["one two three four"]
    assert [chunk.section for chunk in chunks] == ["A"]
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_packing_stops_at_section_boundary_before_exceeding_size() -> None:
    chunks = chunk_blocks(
        [
            Block("a1 a2 a3", 1, "A"),
            Block("b1 b2 b3", 1, "B"),
            Block("c1 c2 c3", 2, "C"),
        ],
        doc_id="doc",
        size=7,
        overlap=2,
        count_tokens=count_tokens,
    )

    assert [chunk.text for chunk in chunks] == ["a1 a2 a3 b1 b2 b3", "c1 c2 c3"]
    assert [chunk.section for chunk in chunks] == ["A", "C"]
    assert [chunk.chunk_id for chunk in chunks] == ["doc:0", "doc:1"]


def test_section_larger_than_size_is_windowed_on_its_own() -> None:
    chunks = chunk_blocks(
        [
            Block("x1 x2", 1, "Small"),
            Block(" ".join(f"w{i}" for i in range(12)), 1, "Big"),
            Block("y1 y2", 2, "After"),
        ],
        doc_id="doc",
        size=8,
        overlap=2,
        count_tokens=count_tokens,
    )

    assert chunks[0].text == "x1 x2"
    big = [chunk for chunk in chunks if chunk.section == "Big"]
    assert [chunk.text.split()[0] for chunk in big] == ["w0", "w6"]
    assert big[0].text.split()[-2:] == big[1].text.split()[:2]
    assert chunks[-1].text == "y1 y2"
    assert chunks[-1].section == "After"


def test_many_tiny_headings_do_not_produce_tiny_chunks() -> None:
    blocks = [
        Block("Exercises", page=i, heading="Exercises") if i % 2 else
        Block(" ".join(f"t{i}_{j}" for j in range(30)), page=i, heading=f"Unit {i}")
        for i in range(40)
    ]

    chunks = chunk_blocks(blocks, "doc", size=128, overlap=16, count_tokens=count_tokens)

    assert all(count_tokens(chunk.text) <= 128 for chunk in chunks)
    assert len(chunks) <= 6
    assert all(count_tokens(chunk.text) > 64 for chunk in chunks[:-1])


def test_chunk_ids_stable_across_runs() -> None:
    blocks = [Block("one two three", 1, "A")]

    first = chunk_blocks(blocks, "doc", 10, 0, count_tokens)
    second = chunk_blocks(blocks, "doc", 10, 0, count_tokens)

    assert [chunk.chunk_id for chunk in first] == ["doc:0"]
    assert first == second
