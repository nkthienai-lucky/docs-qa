from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from docsqa.api import create_app, resolve_prompt_token_budget
from docsqa.pipeline import Pipeline
from docsqa.settings import Settings
from docsqa.store import Hit
from tests.test_api import FakeStore
from tests.test_pipeline import _chunk


class Generator:
    def generate(self, messages):
        return "Answer [1]"


class Retriever:
    def retrieve(self, question, doc_ids=None):
        return [Hit(_chunk(0, "one"), 0.9)]


def pipeline(budget: int) -> Pipeline:
    return Pipeline({"v1": Retriever()}, Generator(), final_k=5, prompt_token_budget=budget)


def test_prompt_budget_rejects_oversized_question_before_generation() -> None:
    oversized = pipeline(30)
    hit = Hit(_chunk(0, "one"), 0.9)

    with pytest.raises(ValueError, match="prompt budget"):
        oversized.ask("word " * 100, config="v1", hits=[hit])


def test_prompt_budget_keeps_normal_question_working() -> None:
    normal = pipeline(256)
    hit = Hit(_chunk(0, "one"), 0.9)

    response = normal.ask("short question", config="v1", hits=[hit])

    assert response.abstained is False


def test_small_context_window_fails_closed_instead_of_disabling_guard() -> None:
    settings = Settings(
        num_ctx=2048, generator_num_predict=256, generation_k=5
    )

    with pytest.raises(ValueError, match="prompt budget"):
        resolve_prompt_token_budget(settings)


def test_long_valid_question_returns_client_error_not_server_error(tmp_path) -> None:
    client = TestClient(
        create_app(
            pipeline(30), FakeStore(), tmp_path / "uploads"
        )
    )

    response = client.post(
        "/ask",
        json={"question": "word " * 1500, "config": "v1"},
    )

    assert 400 <= response.status_code < 500
    assert "30" not in response.text
    assert "exceed" in response.text.lower()


def _big_hits() -> list[Hit]:
    return [Hit(_chunk(i, " ".join(f"w{i}x{j}" for j in range(512))), 0.9 - i / 100) for i in range(5)]


def test_five_512_word_chunks_fit_budget_for_large_context_window() -> None:
    # Regression for the doubled reserve (generation_k*600 plus counted context
    # words): a 32768-token window must accept five full chunks.
    settings = Settings(_env_file=None, num_ctx=32768)
    assert resolve_prompt_token_budget(settings) == 29512
    p = Pipeline(
        {"v1": Retriever()},
        Generator(),
        final_k=5,
        prompt_token_budget=resolve_prompt_token_budget(settings),
    )
    response = p.ask("short question", config="v1", hits=_big_hits())
    assert response.abstained is False


def test_default_settings_budget_accepts_five_full_chunks() -> None:
    settings = Settings(_env_file=None)
    budget = resolve_prompt_token_budget(settings)
    assert budget == 8192 - 256 - 5 * 600
    p = Pipeline({"v1": Retriever()}, Generator(), final_k=5, prompt_token_budget=budget)
    assert p.ask("short question", config="v1", hits=_big_hits()).abstained is False


def test_small_num_ctx_still_rejects_five_full_chunks() -> None:
    from docsqa.pipeline import PromptBudgetError

    settings = Settings(_env_file=None, num_ctx=4096)
    budget = resolve_prompt_token_budget(settings)
    p = Pipeline({"v1": Retriever()}, Generator(), final_k=5, prompt_token_budget=budget)
    with pytest.raises(PromptBudgetError):
        p.ask("short question", config="v1", hits=_big_hits())
