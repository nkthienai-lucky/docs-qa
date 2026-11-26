from __future__ import annotations

import json
from dataclasses import replace

import pytest

import docsqa.embedding as embedding_module
from docsqa.embedding import EmbeddingError, OllamaEmbedder
from docsqa.pipeline import Pipeline
from docsqa.store import Hit
from tests.test_pipeline import _chunk


class Generator:
    def generate(self, messages):
        return "Grounded answer [1]"


class PipelineWithPrompt:
    def __init__(self, gen):
        self.generator = gen


def pipeline() -> Pipeline:
    return Pipeline({"v1": object()}, Generator(), final_k=5)


def test_supplied_hits_are_filtered_by_doc_ids() -> None:
    allowed = replace(_chunk(0, "a"), doc_id="allowed", chunk_id="allowed:0")
    other = replace(_chunk(1, "b"), doc_id="other", chunk_id="other:1")
    hits = [Hit(allowed, 0.9), Hit(other, 0.8)]

    response = pipeline().ask("q", config="v1", doc_ids=["allowed"], hits=hits)

    assert all(citation.source == "allowed" for citation in response.citations)
    assert response.retrieval.candidates == ["allowed:0"]


def test_malformed_ollama_batch_is_rejected_without_changing_dimension(monkeypatch) -> None:
    payloads = [
        {"embeddings": [[1.0, 0.0], [0.0, 1.0]]},
        {"embeddings": [[1.0, 0.0]]},
        {"embeddings": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        {"embeddings": [[float("nan"), 0.0], [0.0, 1.0]]},
        {"embeddings": [[1.0, 0.0], [0.0, 1.0]]},
        {"embeddings": [[1.0, 0.0], [0.0, 1.0]]},
    ]
    index = 0

    def fake_urlopen(request, timeout=None):
        nonlocal index
        payload = payloads[index]
        index += 1

        class Response:
            def read(self):
                return json.dumps(payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Response()

    monkeypatch.setattr(embedding_module, "urlopen", fake_urlopen)
    embedder = OllamaEmbedder("http://127.0.0.1:11434", "embed", "")

    embedder.embed_documents(["a", "b"])
    assert embedder.dim == 2

    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["c", "d"])
    assert embedder.dim == 2

    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["e", "f"])
    assert embedder.dim == 2

    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["i", "j"])
    assert embedder.dim == 2

    vectors = embedder.embed_documents(["g", "h"])
    assert all(len(vector) == 2 for vector in vectors)
    assert embedder.dim == 2


def test_extreme_ollama_vectors_do_not_overflow_to_zero(monkeypatch) -> None:
    payload = {"embeddings": [[1e308, 1e308], [1e308, 1e308]]}

    def fake_urlopen(request, timeout=None):
        class Response:
            def read(self):
                return json.dumps(payload).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Response()

    monkeypatch.setattr(embedding_module, "urlopen", fake_urlopen)
    embedder = OllamaEmbedder("http://127.0.0.1:11434", "embed", "")

    vectors = embedder.embed_documents(["a", "b"])

    assert all(sum(x * x for x in vector) > 0.99 for vector in vectors)
