from pathlib import Path

import pytest

from docsqa.settings import Settings

ROOT = Path(__file__).parents[1]


def test_secret_fields_masked_in_repr_and_dump() -> None:
    settings = Settings(api_judge_token="sk-x")

    assert "sk-x" not in repr(settings)
    assert "sk-x" not in settings.model_dump_json()


def test_env_file_ignored_example_tracked() -> None:
    gitignore = (ROOT / ".gitignore").read_text()
    example = (ROOT / ".env.example").read_text()

    assert ".env" in gitignore
    assert "!.env.example" in gitignore
    assert "ANTHROPIC_AUTH_TOKEN=" in example
    assert "ANTHROPIC_BASE_URL=" in example
    assert "ANTHROPIC_DEFAULT_SONNET_MODEL=" in example
    assert "sk-" not in example


def test_generation_limits_default_to_efficient_positive_values() -> None:
    settings = Settings(_env_file=None)
    assert settings.num_ctx == 8192
    assert settings.generator_num_predict == 256
    assert settings.reranker_device == "cpu"
    assert settings.generation_k == 5


def test_generation_limits_must_be_positive() -> None:
    with pytest.raises(ValueError, match="num_ctx and generator_num_predict"):
        Settings(_env_file=None, num_ctx=0)
    with pytest.raises(ValueError, match="num_ctx and generator_num_predict"):
        Settings(_env_file=None, generator_num_predict=0)


def test_reranker_settings_default_and_validate() -> None:
    settings = Settings(_env_file=None)
    assert settings.reranker_device == "cpu"
    assert settings.reranker_batch_size is None
    assert settings.generation_k == 5
    with pytest.raises(ValueError, match="generation_k"):
        Settings(_env_file=None, generation_k=0)
    with pytest.raises(ValueError, match="generation_k"):
        Settings(_env_file=None, generation_k=6)
    with pytest.raises(ValueError, match="reranker_batch_size"):
        Settings(_env_file=None, reranker_batch_size=0)
    with pytest.raises(ValueError, match="reranker_device"):
        Settings(_env_file=None, reranker_device="bad-device")


def test_env_example_contains_no_secret_values() -> None:
    example = (ROOT / ".env.example").read_text()
    assert "sk-" not in example
    assert "ANTHROPIC_AUTH_TOKEN=" in example
    assert "sk-" not in example


def test_env_example_copied_to_env_loads(tmp_path: Path, monkeypatch) -> None:
    for key in ("NUM_CTX", "RERANKER_BATCH_SIZE", "DATABASE_URL", "OLLAMA_HOST"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text((ROOT / ".env.example").read_text())
    settings = Settings(_env_file=env)
    assert settings.num_ctx == Settings(_env_file=None).num_ctx
    assert settings.reranker_batch_size is None


def test_empty_env_does_not_weaken_validation(monkeypatch) -> None:
    monkeypatch.setenv("NUM_CTX", "0")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
    monkeypatch.setenv("NUM_CTX", "abc")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_empty_query_instruction_env_disables_wrapper(monkeypatch) -> None:
    monkeypatch.setenv("RUNTIME_EMBEDDING_QUERY_INSTRUCTION", "")
    assert Settings(_env_file=None).runtime_embedding_query_instruction == ""


def test_empty_query_instruction_in_env_file_disables_wrapper(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("RUNTIME_EMBEDDING_QUERY_INSTRUCTION", raising=False)
    env = tmp_path / ".env"
    env.write_text("RUNTIME_EMBEDDING_QUERY_INSTRUCTION=\nNUM_CTX=\n")
    settings = Settings(_env_file=env)
    assert settings.runtime_embedding_query_instruction == ""
    assert settings.num_ctx == 8192


def test_query_instruction_precedence_env_over_file(tmp_path: Path, monkeypatch) -> None:
    env = tmp_path / ".env"
    env.write_text("RUNTIME_EMBEDDING_QUERY_INSTRUCTION=from file\n")
    monkeypatch.setenv("RUNTIME_EMBEDDING_QUERY_INSTRUCTION", "from env")
    assert Settings(_env_file=env).runtime_embedding_query_instruction == "from env"
    monkeypatch.delenv("RUNTIME_EMBEDDING_QUERY_INSTRUCTION")
    assert Settings(_env_file=env).runtime_embedding_query_instruction == "from file"
    assert (
        Settings(_env_file=None).runtime_embedding_query_instruction
        == "Given a web search query, retrieve relevant passages"
    )
    assert (
        Settings(_env_file=env, runtime_embedding_query_instruction="init")
        .runtime_embedding_query_instruction
        == "init"
    )
