from __future__ import annotations

import unicodedata

from docsqa.bm25 import BM25Index, tokenize_vi
from docsqa.chunking import Chunk


def _chunk(ordinal: int, text: str, doc_id: str = "doc") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}:{ordinal}",
        doc_id=doc_id,
        text=text,
        page_start=1,
        page_end=2,
        section=None,
        ordinal=ordinal,
    )


def test_tokenize_vi_emits_unigrams_and_stripped_bigrams() -> None:
    # For "Câu hỏi": accented unigrams (câu, hỏi), accent-stripped unigrams
    # (cau, hoi) and accent-stripped neighbour bigrams (cau_hoi). NFC-folded
    # NFD input must tokenize identically.
    tokens = tokenize_vi("Câu hỏi")
    tokens_nfd = tokenize_vi(unicodedata.normalize("NFD", "Câu hỏi"))

    assert tokens == tokens_nfd
    for expected in ("câu", "hỏi", "cau", "hoi", "cau_hoi"):
        assert expected in tokens


def test_bm25_finds_rare_identifier_that_vector_misses() -> None:
    # A rare identifier ("TX-9000") appears verbatim in one chunk out of many
    # filler chunks; BM25 must rank that chunk first for the exact query.
    chunks = [
        _chunk(0, "general introduction to maintenance schedules and daily checks"),
        _chunk(1, "error code TX-9000 means the thermal sensor has failed"),
        _chunk(2, "general notes about cleaning and replacing filters"),
        _chunk(3, "another unrelated paragraph about warranty terms"),
        _chunk(4, "more filler text about routine operation of the machine"),
    ]
    index = BM25Index.build(chunks)

    hits = index.search("TX-9000", k=3)

    assert hits[0][0] == "doc:1"
    assert hits[0][1] > 0


def test_bm25_is_diacritic_insensitive_for_query() -> None:
    # Chunk text is accented NFC; the query is typed without diacritics.
    chunks = [_chunk(0, "Câu hỏi về GDP của Việt Nam"), _chunk(1, "irrelevant filler")]
    index = BM25Index.build(chunks)

    hits = index.search("cau hoi ve gdp", k=1)

    assert hits[0][0] == "doc:0"


def test_bm25_filtered_search_never_returns_other_documents() -> None:
    chunks = [
        _chunk(0, "exact rare identifier ZX-441", doc_id="allowed"),
        _chunk(0, "exact rare identifier ZX-441", doc_id="private"),
    ]
    index = BM25Index.build(chunks)

    hits = index.search_filtered("ZX-441", k=10, doc_ids=["allowed"])

    assert hits
    assert [chunk_id for chunk_id, _ in hits] == ["allowed:0"]


def test_bm25_idf_downweights_common_syllables() -> None:
    # "và" appears in every chunk (a stopword-like syllable), "trả" in two.
    # The chunk-specific "lãi suất" must dominate scoring: the query
    # "trả lãi suất" ranks the two money chunks above both filler chunks.
    chunks = [
        _chunk(0, "ngân hàng trả lãi suất cho khách hàng và cung cấp dịch vụ"),
        _chunk(1, "lãi suất tiền gửi do ngân hàng công bố và thay đổi"),
        _chunk(2, "trẻ em học chữ và chơi ở sân trường"),
        _chunk(3, "mọi người đi làm và ăn trưa ở công ty"),
    ]
    index = BM25Index.build(chunks)

    hits = index.search("trả lãi suất", k=4)
    ranked = [chunk_id for chunk_id, _ in hits]

    # Both chunks containing the rare content syllables outrank both chunks
    # that only share the ubiquitous "và".
    assert set(ranked[:2]) == {"doc:0", "doc:1"}


def test_bm25_refreshes_store_snapshot_when_document_set_changes() -> None:
    from docsqa.bm25 import BM25Index
    from docsqa.chunking import Chunk
    from docsqa.store import DocumentInfo

    class Store:
        def __init__(self):
            self.chunks = [Chunk("a:0", "a", "initial needle", 1, 1, None, 0)]

        def all_chunks(self, doc_ids=None):
            return list(self.chunks)

        def list_documents(self):
            grouped = {}
            for chunk in self.chunks:
                grouped[chunk.doc_id] = grouped.get(chunk.doc_id, 0) + 1
            return [DocumentInfo(doc, f"{doc}.pdf", count) for doc, count in grouped.items()]

    store = Store()
    index = BM25Index.from_store(store)
    assert index.search("initial", 5)

    store.chunks.append(Chunk("b:0", "b", "newword needle", 1, 1, None, 0))
    index.refresh_from_store(store)

    assert set(index.chunk_ids) == {"a:0", "b:0"}
    assert len(index.tokenized_corpus) == 2
    assert "newword" in index.tokenized_corpus[1]
    assert index._store_signature == (("a", 1), ("b", 1))


def test_bm25_search_respects_k_and_returns_scores() -> None:
    chunks = [_chunk(i, f"document body number {i} with words") for i in range(6)]
    index = BM25Index.build(chunks)

    hits = index.search("document body", k=3)

    assert len(hits) == 3
    assert all(isinstance(score, float) for _, score in hits)
    # Scores are sorted descending.
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)


def test_empty_store_has_usable_bm25_snapshot():
    from docsqa.bm25 import BM25Index

    class EmptyStore:
        def all_chunks(self, doc_ids=None):
            return []

        def list_documents(self):
            return []

    index = BM25Index.from_store(EmptyStore())
    assert index.chunks == []
    assert index.bm25 is not None
    assert index.search("anything", 5) == []


def test_store_snapshot_is_used_instead_of_separate_reads():
    class Store:
        def bm25_snapshot(self, doc_ids=None):
            assert doc_ids == ["doc"]
            return [_chunk(0, "needle")], (("doc", 1),)

        def all_chunks(self, doc_ids=None):
            raise AssertionError("non-atomic chunk read")

        def list_documents(self):
            raise AssertionError("non-atomic signature read")

    index = BM25Index.from_store(Store(), ["doc"])
    assert index.chunk_ids == ["doc:0"]
    assert index._store_signature == (("doc", 1),)
    index.refresh_from_store(Store(), ["doc"])


def test_snapshot_refresh_handles_same_count_replacement_and_empty_corpus():
    class Store:
        def __init__(self):
            self.chunks = [_chunk(0, "oldword")]

        def bm25_snapshot(self, doc_ids=None):
            return list(self.chunks), (("doc", len(self.chunks)),)

    store = Store()
    index = BM25Index.from_store(store)
    store.chunks = [_chunk(0, "newword")]
    index.refresh_from_store(store)
    assert index.chunks == store.chunks
    assert "newword" in index.tokenized_corpus[0]
    store.chunks = []
    index.refresh_from_store(store)
    assert index.search("newword", 5) == []
    assert index.search_filtered("newword", 5, ["doc"]) == []
    store.chunks = [_chunk(1, "restored")]
    index.refresh_from_store(store)
    assert index.search("restored", 5)[0][0] == "doc:1"


def test_refresh_cannot_publish_during_search():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, RLock

    class ObservedLock:
        def __init__(self):
            self.lock = RLock()
            self.attempted = Event()

        def __enter__(self):
            self.attempted.set()
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()

    class Store:
        def bm25_snapshot(self, doc_ids=None):
            return [_chunk(1, "newword")], (("doc", 1),)

    for filtered in (False, True):
        index = BM25Index.build([_chunk(0, "oldword")])
        lock = ObservedLock()
        index._lock = lock
        entered, release = Event(), Event()
        original = index.bm25.get_scores

        def blocked_scores(tokens, entered=entered, release=release, original=original):
            entered.set()
            assert release.wait(5)
            return original(tokens)

        index.bm25.get_scores = blocked_scores
        with ThreadPoolExecutor(2) as pool:
            search = pool.submit(index.search_filtered, "oldword", 5, ["doc"]) if filtered else pool.submit(index.search, "oldword", 5)
            try:
                assert entered.wait(5)
                lock.attempted.clear()
                refresh = pool.submit(index.refresh_from_store, Store())
                assert lock.attempted.wait(5), "refresh did not acquire BM25 lock"
                assert not refresh.done()
            finally:
                release.set()
            assert search.result(timeout=5)[0][0] == "doc:0"
            refresh.result(timeout=5)
        assert index.chunk_ids == ["doc:1"]
