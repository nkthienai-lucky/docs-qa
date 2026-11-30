from __future__ import annotations

import unicodedata

from docsqa.chunking import Chunk
from docsqa.corpus import normalize_text
from docsqa.generation import ABSTAIN
from docsqa.pipeline import AnswerResponse, Pipeline
from docsqa.retrieval import VectorRetriever
from docsqa.settings import Settings
from docsqa.store import Hit

DIM = 4


class FakeEmbedder:
    """Text-to-vector map the test controls explicitly."""

    model = "fake-embed"
    backend = "fake"
    dim = DIM
    query_instruction = "retrieve passages"

    def __init__(self) -> None:
        self.vectors: dict[str, list[float]] = {}
        self.query_texts: list[str] = []

    def learn(self, text: str, vector: list[float]) -> None:
        self.vectors[text] = vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]

    def embed_query(self, q: str) -> list[float]:
        self.query_texts.append(q)
        return self.vectors[q]


class FakeStore:
    """In-memory store: hits are rows whose stored vector equals the query vector."""

    def __init__(self) -> None:
        self.rows: list[tuple[Chunk, list[float], float]] = []

    def index(self, chunk: Chunk, vector: list[float], score: float) -> None:
        self.rows.append((chunk, vector, score))

    def search_vector(
        self, qvec: list[float], k: int, doc_ids: list[str] | None = None
    ) -> list[Hit]:
        matching = [
            (score, chunk)
            for chunk, vector, score in self.rows
            if vector == qvec and (doc_ids is None or chunk.doc_id in doc_ids)
        ]
        matching.sort(key=lambda row: -row[0])
        return [Hit(chunk, score) for score, chunk in matching[:k]]


class FakeGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.reply


class ScriptedGenerator:
    """Returns replies in order and records every prompt it receives."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.replies[len(self.calls) - 1]


def _chunk(ordinal: int, text: str, page: int = 1, section: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"doc:{ordinal}",
        doc_id="doc",
        text=text,
        page_start=page,
        page_end=page + 1,
        section=section,
        ordinal=ordinal,
    )


def _pipeline(
    store: FakeStore, embedder: FakeEmbedder, generator: FakeGenerator
) -> Pipeline:
    return Pipeline(
        {"v1": VectorRetriever(store, embedder, top_k=10)}, generator, final_k=5
    )


def test_citations_resolve_to_retrieved_chunks_and_excerpts() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    question = "what does the  vocabulary unit cover?"  # double space: must collapse
    qvec = [1.0, 0.0, 0.0, 0.0]
    embedder.learn("what does the vocabulary unit cover?", qvec)
    long_text = " ".join(f"word{index}" for index in range(60))  # > 200 chars
    texts = [
        long_text,
        "second chunk text about grammar",
        "third chunk",
        "fourth chunk",
        "fifth chunk",
        "sixth chunk",
        "seventh chunk",
    ]
    for ordinal, text in enumerate(texts):
        store.index(
            _chunk(ordinal, text, page=ordinal + 3, section="Unit 3" if ordinal == 1 else None),
            qvec,
            score=0.9 - 0.1 * ordinal,
        )
    generator = FakeGenerator("First claim [2]. Second claim [1].")
    pipeline = _pipeline(store, embedder, generator)

    response = pipeline.ask(question, config="v1")

    assert isinstance(response, AnswerResponse)
    assert response.answer == "First claim [2]. Second claim [1]."
    assert response.abstained is False
    # final_k cuts the 7 matching rows to 5, ranked by score.
    assert response.retrieval.configuration == "v1"
    assert response.retrieval.candidates == [f"doc:{index}" for index in range(5)]
    assert response.retrieval.scores == sorted(
        response.retrieval.scores, reverse=True
    )
    # Citations follow the answer's citation order: [2] first, then [1].
    assert [citation.chunk_id for citation in response.citations] == ["doc:1", "doc:0"]
    first, second = response.citations
    assert (first.source, first.page_start, first.page_end, first.section) == (
        "doc",
        4,
        5,
        "Unit 3",
    )
    assert (second.source, second.page_start, second.page_end, second.section) == (
        "doc",
        3,
        4,
        None,
    )
    # Excerpt of a short chunk is the whole normalized text.
    assert first.excerpt == "second chunk text about grammar"
    # Excerpt of a long chunk is a prefix of at most 200 characters, cut
    # between words.
    normalized = normalize_text(long_text)
    assert len(second.excerpt) <= 200
    assert normalized.startswith(second.excerpt)
    assert normalized[len(second.excerpt) : len(second.excerpt) + 1] == " "
    # The opened citation carries the full cited passage, not only the excerpt.
    assert second.text == normalized
    assert first.text == "second chunk text about grammar"
    # The generator saw exactly the 5 final hits and the normalized question.
    messages = generator.calls[0]
    user = messages[-1]["content"]
    assert user.count("<context id=") == 5
    assert "does the vocabulary unit" in user
    assert "the  vocabulary" not in user


def test_generation_k_limits_prompt_but_keeps_retrieval_snapshot() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    question = "what does the vocabulary unit cover?"
    qvec = [1.0, 0.0, 0.0, 0.0]
    embedder.learn(question, qvec)
    for ordinal in range(3):
        store.index(_chunk(ordinal, f"evidence {ordinal}"), qvec, 0.9 - ordinal * 0.1)
    generator = FakeGenerator("Answer [1]")
    pipeline = Pipeline(
        {"v1": VectorRetriever(store, embedder, top_k=10)},
        generator,
        final_k=3,
        generation_k=1,
    )

    response = pipeline.ask(question, config="v1")

    assert response.retrieval.candidates == ["doc:0", "doc:1", "doc:2"]
    assert [citation.chunk_id for citation in response.citations] == ["doc:0"]
    assert generator.calls[0][-1]["content"].count("<context id=") == 1


def test_evidence_at_rank_three_reaches_generator_by_default() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    question = "what does the vocabulary unit cover?"
    qvec = [1.0, 0.0, 0.0, 0.0]
    embedder.learn(question, qvec)
    evidence = "The vocabulary unit covers 500 essential words."
    rows = [
        ("first filler", 0.95),
        ("second filler", 0.90),
        (evidence, 0.85),
        ("fourth filler", 0.80),
        ("fifth filler", 0.75),
    ]
    for ordinal, (text, score) in enumerate(rows):
        store.index(_chunk(ordinal, text), qvec, score)
    generator = FakeGenerator("It covers 500 words [3].")
    pipeline = Pipeline(
        {"v1": VectorRetriever(store, embedder, top_k=10)},
        generator,
        final_k=5,
        generation_k=Settings(_env_file=None).generation_k,
    )

    response = pipeline.ask(question, config="v1")

    user = generator.calls[0][-1]["content"]
    assert user.count("<context id=") >= 3
    assert evidence in user
    assert not response.abstained
    assert [citation.chunk_id for citation in response.citations] == ["doc:2"]


def test_pipeline_default_config_is_v2a() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    question = "what does the vocabulary unit cover?"
    qvec = [1.0, 0.0, 0.0, 0.0]
    embedder.learn(question, qvec)
    store.index(_chunk(0, "Evidence"), qvec, 0.9)
    generator = FakeGenerator("Answer [1]")
    pipeline = Pipeline(
        {
            "v1": VectorRetriever(store, embedder, top_k=5),
            "v2a": VectorRetriever(store, embedder, top_k=5),
        },
        generator,
        final_k=5,
        generation_k=1,
    )

    response = pipeline.ask(question)

    assert response.retrieval.configuration == "v2a"


def test_non_abstain_answer_without_citation_marker_abstains() -> None:
    chunk = _chunk(0, "Evidence")
    generator = FakeGenerator("An unsupported answer")
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask("question", config="v1", hits=[Hit(chunk, 0.9)])

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []


def test_non_abstain_answer_with_only_out_of_range_citation_abstains() -> None:
    chunk = _chunk(0, "Evidence")
    generator = FakeGenerator("An unsupported answer [2]")
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask("question", config="v1", hits=[Hit(chunk, 0.9)])

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []


def test_answer_with_valid_and_out_of_range_citations_abstains() -> None:
    chunk = _chunk(0, "Evidence")
    generator = FakeGenerator("Supported answer [1] [2]")
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask("question", config="v1", hits=[Hit(chunk, 0.9)])

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []


def test_non_abstain_answer_without_citation_abstains_even_with_single_context() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    question = "what does this phrase mean?"
    qvec = [1.0, 0.0, 0.0, 0.0]
    embedder.learn(question, qvec)
    store.index(_chunk(0, "It means to enjoy something."), qvec, 0.9)
    generator = FakeGenerator("It means to enjoy something.")
    pipeline = Pipeline(
        {"v1": VectorRetriever(store, embedder, top_k=5)},
        generator,
        final_k=5,
        generation_k=1,
    )

    response = pipeline.ask(question, config="v1")

    assert response.answer == ABSTAIN
    assert response.abstained is True
    assert response.citations == []


def test_pipeline_rejects_hits_outside_requested_document_filter() -> None:
    allowed = _chunk(0, "allowed evidence")
    foreign = Chunk(
        chunk_id="foreign:0", doc_id="foreign", text="foreign secret", page_start=1,
        page_end=1, section=None, ordinal=0,
    )

    class LeakyRetriever:
        def retrieve(self, query, doc_ids=None):
            return [Hit(foreign, 0.9), Hit(allowed, 0.8)]

    generator = FakeGenerator("Answer [1]")
    pipeline = Pipeline({"v1": LeakyRetriever()}, generator, final_k=5)

    response = pipeline.ask("question", config="v1", doc_ids=["doc"])

    assert response.retrieval.candidates == ["doc:0"]
    assert [citation.source for citation in response.citations] == ["doc"]
    assert "foreign secret" not in generator.calls[0][-1]["content"]


def test_synthetic_product_documents_stay_isolated_end_to_end() -> None:
    product_a = Chunk(
        chunk_id="product-a:0", doc_id="product-a", text="Model A uses a 12V battery.",
        page_start=1, page_end=1, section="Power", ordinal=0,
    )
    product_b = Chunk(
        chunk_id="product-b:0", doc_id="product-b", text="Model B uses a 24V battery.",
        page_start=1, page_end=1, section="Power", ordinal=0,
    )

    class CombinedRetriever:
        def retrieve(self, query, doc_ids=None):
            rows = [Hit(product_a, 0.9), Hit(product_b, 0.8)]
            return rows if doc_ids is None else [h for h in rows if h.chunk.doc_id in doc_ids]

    generator = FakeGenerator("Model A uses a 12V battery [1].")
    pipeline = Pipeline({"v1": CombinedRetriever()}, generator, final_k=5)

    response = pipeline.ask("What battery does Model A use?", "v1", ["product-a"])

    assert not response.abstained
    assert response.retrieval.candidates == ["product-a:0"]
    assert [citation.source for citation in response.citations] == ["product-a"]
    assert "24V" not in generator.calls[0][-1]["content"]


def test_generation_k_must_not_exceed_final_k() -> None:
    generator = FakeGenerator("unused")
    try:
        Pipeline({}, generator, final_k=2, generation_k=3)
    except ValueError as error:
        assert "generation_k" in str(error)
    else:
        raise AssertionError("generation_k greater than final_k should fail")


def test_empty_index_returns_abstention_without_calling_generator() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    embedder.learn("any question at all", [0.0, 1.0, 0.0, 0.0])
    generator = FakeGenerator("should never be produced [1]")
    pipeline = _pipeline(store, embedder, generator)

    response = pipeline.ask("any question at all", config="v1")

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []
    assert response.retrieval.candidates == []
    assert response.retrieval.scores == []
    assert generator.calls == []


def test_empty_or_whitespace_question_returns_abstention() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    generator = FakeGenerator("never [1]")
    pipeline = _pipeline(store, embedder, generator)

    for question in ("", "   ", " \n\t "):
        response = pipeline.ask(question, config="v1")
        assert response.abstained is True
        assert response.answer == ABSTAIN
        assert response.citations == []

    assert generator.calls == []
    assert embedder.query_texts == []  # an empty question is never embedded


def test_diacritic_less_and_nfd_query_hit_same_chunk_as_nfc() -> None:
    store, embedder = FakeStore(), FakeEmbedder()
    vector = [0.5, 0.5, 0.5, 0.5]
    # The canonical embedding form of every query variant below, by hand.
    embedder.learn("cau hoi ve gdp cua viet nam", vector)
    store.index(
        _chunk(0, "Câu hỏi về GDP của Việt Nam", page=12, section="Kinh tế"),
        vector,
        score=0.9,
    )
    generator = FakeGenerator("Đáp án [1]")
    pipeline = _pipeline(store, embedder, generator)

    nfc = "câu hỏi về gdp của việt nam"
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfd != nfc  # the variants really differ
    bare = "cau hoi ve gdp cua viet nam"

    responses = [pipeline.ask(question, config="v1") for question in (nfc, nfd, bare)]

    for response in responses:
        assert response.abstained is False
        assert response.retrieval.candidates == ["doc:0"]
        assert [citation.chunk_id for citation in response.citations] == ["doc:0"]
        assert response.citations[0].page_start == 12
        assert response.citations[0].section == "Kinh tế"
    # The generator sees the faithful NFC, whitespace-normalized question for
    # every variant — the accent-stripped form is used for embedding only.
    # NFD input is folded back to NFC; diacritic-less input is shown as typed
    # (its diacritics cannot be recovered).
    user_contents = [messages[-1]["content"] for messages in generator.calls]
    assert len(user_contents) == 3
    assert nfc in user_contents[0]
    assert nfc in user_contents[1]
    assert nfd not in user_contents[1]  # the NFD variant was folded to NFC
    assert bare in user_contents[2]
    assert all("cau hoi" not in content for content in user_contents[:2])


def test_strong_top_evidence_retries_abstention_and_cites_first_hit() -> None:
    first, second = _chunk(0, "Strong evidence"), _chunk(1, "Weak evidence")
    generator = ScriptedGenerator([ABSTAIN, "Strong answer [1]."])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)
    hits = [Hit(first, 1.0), Hit(second, 0.1)]  # ratio exactly 10

    response = pipeline.ask("question", config="v1", hits=hits)

    assert response.abstained is False
    assert response.answer == "Strong answer [1]."
    assert [citation.chunk_id for citation in response.citations] == ["doc:0"]
    assert response.retrieval.candidates == ["doc:0", "doc:1"]
    assert response.retrieval.scores == [1.0, 0.1]
    assert len(generator.calls) == 2
    assert generator.calls[0][-1]["content"].count("<context id=") == 2
    assert generator.calls[1][-1]["content"].count("<context id=") == 1


def test_strong_evidence_retries_with_only_top_chunk_when_abstaining() -> None:
    first = _chunk(0, "Four corner correspondences solve a homography before OCR.")
    second = _chunk(1, "Unrelated interview preparation notes.")
    generator = ScriptedGenerator([ABSTAIN, "Four correspondences determine the homography [1]."])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask(
        "How does perspective correction work?",
        config="v1",
        hits=[Hit(first, 0.8), Hit(second, 0.01)],
    )

    assert response.abstained is False
    assert response.answer == "Four correspondences determine the homography [1]."
    assert [citation.chunk_id for citation in response.citations] == ["doc:0"]
    assert response.retrieval.candidates == ["doc:0", "doc:1"]
    assert len(generator.calls) == 2
    assert generator.calls[1][-1]["content"].count("<context id=") == 1
    assert "Four corner correspondences" in generator.calls[1][-1]["content"]
    assert "Unrelated interview preparation notes" not in generator.calls[1][-1]["content"]


def test_ratio_below_ten_does_not_retry_abstention() -> None:
    first, second = _chunk(0, "Strong evidence"), _chunk(1, "Weak evidence")
    generator = ScriptedGenerator([ABSTAIN, "Should never be used [1]."])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask(
        "question", config="v1", hits=[Hit(first, 1.0), Hit(second, 0.11)]
    )

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []
    assert len(generator.calls) == 1


def test_retry_that_abstains_returns_abstention_with_original_snapshot() -> None:
    first, second = _chunk(0, "Strong evidence"), _chunk(1, "Weak evidence")
    generator = ScriptedGenerator([ABSTAIN, ABSTAIN])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask(
        "question", config="v1", hits=[Hit(first, 1.0), Hit(second, 0.05)]
    )

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []
    assert response.retrieval.candidates == ["doc:0", "doc:1"]
    assert response.retrieval.scores == [1.0, 0.05]
    assert len(generator.calls) == 2


def test_retry_abstention_with_stray_marker_stays_abstained() -> None:
    first, second = _chunk(0, "Strong evidence"), _chunk(1, "Weak evidence")
    generator = ScriptedGenerator([ABSTAIN, ABSTAIN.rstrip(".") + " [1]."])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask(
        "question", config="v1", hits=[Hit(first, 1.0), Hit(second, 0.05)]
    )

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []
    assert len(generator.calls) == 2


def test_single_generation_hit_does_not_retry_abstention() -> None:
    generator = ScriptedGenerator([ABSTAIN, "Should never be used [1]."])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5, generation_k=1)

    response = pipeline.ask(
        "question",
        config="v1",
        hits=[Hit(_chunk(0, "Only evidence"), 1.0), Hit(_chunk(1, "Other"), 0.01)],
    )

    assert response.abstained is True
    assert len(generator.calls) == 1


def test_answered_first_response_does_not_retry() -> None:
    first, second = _chunk(0, "Strong evidence"), _chunk(1, "Weak evidence")
    generator = ScriptedGenerator(["Answered [1].", ABSTAIN])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask(
        "question", config="v1", hits=[Hit(first, 1.0), Hit(second, 0.05)]
    )

    assert response.abstained is False
    assert response.answer == "Answered [1]."
    assert len(generator.calls) == 1


def test_zero_top_and_second_scores_do_not_retry() -> None:
    first, second = _chunk(0, "Zero-score evidence"), _chunk(1, "Other zero evidence")
    generator = ScriptedGenerator([ABSTAIN, "Should never be used [1]."])
    pipeline = Pipeline({"v1": object()}, generator, final_k=5)

    response = pipeline.ask(
        "question", config="v1", hits=[Hit(first, 0.0), Hit(second, 0.0)]
    )

    assert response.abstained is True
    assert response.answer == ABSTAIN
    assert response.citations == []
    assert response.retrieval.candidates == ["doc:0", "doc:1"]
    assert response.retrieval.scores == [0.0, 0.0]
    assert len(generator.calls) == 1


def test_citation_text_is_bounded() -> None:
    from docsqa.pipeline import CITATION_TEXT_MAX, citation_text

    assert citation_text("a  b") == "a b"
    long = "x" * (CITATION_TEXT_MAX + 500)
    bounded = citation_text(long)
    assert len(bounded) <= CITATION_TEXT_MAX + 2
    assert bounded.startswith("x" * CITATION_TEXT_MAX)
