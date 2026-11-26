from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import pytest

from docsqa.eval import judges as judges_module
from docsqa.eval.dataset import DatasetError, Question, freeze_split, verify_split
from docsqa.eval.judges import JudgeConfig, SampleScores, score_samples
from docsqa.eval.metrics import RetrievalScores
from docsqa.eval.report import build_report
from docsqa.eval.runlog import RunConfig, RunLog
from docsqa.eval.runner import SampleResult, run_configs
from docsqa.settings import Settings


def dataset() -> list[Question]:
    categories = ("fact", "reasoning", "multi_chunk", "rare_keyword", "out_of_scope")
    questions = []
    for index in range(40):
        category = categories[index % len(categories)]
        questions.append(
            Question(
                f"q{index:02}",
                f"Question {index}",
                f"Truth {index}",
                category,
                [] if category == "out_of_scope" else [index + 1],
                [] if category == "out_of_scope" else [f"Span {index}"],
                "2026-11-17",
                "held_out" if index < 15 else "dev",
            )
        )
    return questions


def result(question: Question, config: str = "v1") -> SampleResult:
    return SampleResult(
        question=question,
        config=config,
        answer="Answer",
        abstained=False,
        retrieved_chunk_ids=["doc:0"],
        retrieval_scores=[0.9],
        retrieval=RetrievalScores(1.0, 1.0, 1.0),
        contexts=["Evidence"],
    )


def test_content_hash_detects_question_text_change_without_id_change(tmp_path: Path):
    questions = dataset()
    path = tmp_path / "split.json"
    freeze_split(questions, path)
    changed = [replace(questions[0], text="Changed question")] + questions[1:]

    with pytest.raises(DatasetError, match="content"):
        verify_split(changed, path)


def test_held_out_duplicate_is_rejected_before_retrieval(tmp_path: Path):
    log = RunLog(tmp_path / "runs.jsonl", held_out_ids={"q00"})

    class Pipeline:
        final_k = 2
        generation_k = 2
        retrievers: ClassVar[dict[str, object]] = {
            name: object() for name in ("v1", "v2a", "v2b", "v2b_norerank")
        }

        def ask(self, *args, **kwargs):
            raise AssertionError("retrieval must not run for duplicate held-out rows")

    configs = [
        RunConfig(name, None, 512, 64, 2, 50, 60, "same", "held_out", generation_k=2)
        for name in sorted(Pipeline.retrievers)
    ]
    questions = [dataset()[0], dataset()[0]]

    with pytest.raises(ValueError, match="duplicate"):
        run_configs(questions, Pipeline(), configs, log)


def test_build_report_accepts_declared_default_and_records_provenance():
    dev = [result(q) for q in dataset() if q.split == "dev"]
    report = build_report(
        dev,
        [],
        "primary",
        default_config="v2a",
        default_config_evidence="predeclared dev decision",
        metadata={"git_revision": "abc123", "metric_version": "span-containment-v2"},
    )

    assert report.default_config == "v2a"
    assert report.metadata["default_config_evidence"] == "predeclared dev decision"
    assert report.metadata["metric_version"] == "span-containment-v2"
    assert report.metadata["git_revision"] == "abc123"


def test_nan_counts_exclude_out_of_scope_placeholders():
    questions = dataset()
    in_scope = result(questions[1])
    oos_question = questions[4]
    oos = SampleResult(
        question=replace(oos_question, category="out_of_scope", gold_pages=[], gold_spans=[]),
        config="v1",
        answer="Tôi không có đủ thông tin để trả lời câu hỏi này.",
        abstained=True,
        retrieved_chunk_ids=[],
        retrieval_scores=[],
        retrieval=RetrievalScores(0.0, 0.0, 0.0),
        contexts=[],
    )
    scores = {"judge": [SampleScores(0.8, 0.7, 0.6, 0.5)]}

    report = build_report([in_scope, oos], [], "judge", scores=scores)

    assert report.nan_counts["judge"]["faithfulness"] == 0
    assert report.nan_counts["judge"]["answer_relevancy"] == 0


def test_held_out_runner_verifies_split_when_path_is_supplied(tmp_path: Path):
    from docsqa.eval.dataset import freeze_split
    from docsqa.eval.runner import run_held_out_once

    questions = dataset()
    path = tmp_path / "split.json"
    freeze_split(questions, path)
    questions[0] = replace(questions[0], text="Tampered")

    class Pipeline:
        final_k = 2
        generation_k = 2
        retrievers: ClassVar[dict[str, object]] = {
            name: object() for name in ("v1", "v2a", "v2b", "v2b_norerank")
        }

    configs = [
        RunConfig(name, None, 512, 64, 2, 50, 60, "same", "held_out", generation_k=2)
        for name in sorted(Pipeline.retrievers)
    ]

    with pytest.raises(DatasetError, match="content"):
        run_held_out_once(questions, Pipeline(), configs, RunLog(tmp_path / "runs.jsonl"), split_path=path)


def test_reordered_score_identity_is_rejected():
    questions = dataset()
    rows = [result(questions[1]), result(questions[2])]
    scores = {"judge": [SampleScores(0.8, 0.8, 0.8, 0.8), SampleScores(0.9, 0.9, 0.9, 0.9)]}
    def identity(row):
        return f"{row.question.id}|{row.answer}|{row.contexts[0]}|{row.question.ground_truth}"

    identities = [identity(rows[1]), identity(rows[0])]
    assert set(identities) == {identity(row) for row in rows}

    with pytest.raises(ValueError, match="identity"):
        build_report(rows, [], "judge", scores=scores, score_identities={"judge": identities})


def test_judge_cache_differs_when_api_endpoint_changes(monkeypatch, tmp_path: Path):
    cache_dir = tmp_path / "cache"

    monkeypatch.setattr(judges_module, "_JUDGE_CACHE_DIR", cache_dir)
    monkeypatch.setattr(judges_module, "_score_ragas", lambda *a, **k: [{"faithfulness": 0.9}])
    cfg = JudgeConfig("judge", "api", "model", 0.0)
    base = Settings(
        ollama_host="http://127.0.0.1:11434",
        embed_model="embed",
        api_judge_base_url="http://127.0.0.1:1/v1",
        api_judge_token="token-one",
        api_judge_model="judge-model",
    )
    other = Settings(
        ollama_host=base.ollama_host,
        embed_model=base.embed_model,
        api_judge_base_url="http://127.0.0.1:2/v1",
        api_judge_token="token-two",
        api_judge_model=base.api_judge_model,
    )
    samples = [
        judges_module.Sample("Q", "A", ["C"], "G")
    ]

    first = score_samples(samples, cfg, base)
    second = score_samples(samples, cfg, other)

    assert first == second
    assert len(list(cache_dir.glob("*.json"))) == 2


def test_active_protocol_split_records_content_hash(tmp_path: Path):
    from docsqa.eval import dataset as dataset_module
    from docsqa.eval.dataset import load_questions

    path = Path(__file__).resolve().parents[2] / "eval/protocol-v2/split.json"
    questions = load_questions(
        path.parent / "questions.jsonl"
    )

    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["content_sha256"] == dataset_module._content_hash(questions)


def test_verify_split_rejects_missing_content_hash(tmp_path: Path):
    questions = dataset()
    path = tmp_path / "split.json"
    freeze_split(questions, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("content_sha256")
    path.write_text(json.dumps(payload))

    with pytest.raises(DatasetError, match="content hash"):
        verify_split(questions, path)


def test_production_report_helper_wires_identity_and_declared_default():
    from docsqa.eval.report import build_validated_report

    questions = dataset()
    rows = [result(questions[1]), result(questions[2])]
    identities = {
        "judge": [
            f"{row.question.id}|{row.answer}|{row.contexts[0]}|{row.question.ground_truth}"
            for row in rows
        ]
    }
    scores = {
        "judge": [SampleScores(0.8, 0.8, 0.8, 0.8), SampleScores(0.9, 0.9, 0.9, 0.9)]
    }

    report = build_validated_report(
        rows,
        [],
        "judge",
        scores=scores,
        score_identities=identities,
        metadata={
            "default_config": "v2a",
            "default_config_evidence": "predeclared",
            "git_revision": "abc",
        },
    )

    assert report.default_config == "v2a"
    assert report.metadata["default_config_evidence"] == "predeclared"


def test_label_agreement_uses_sample_ids_not_insertion_order():
    scores = [SampleScores(0.9, None, None, None), SampleScores(0.1, None, None, None)]
    labels = [
        judges_module.HumanLabel("b", False),
        judges_module.HumanLabel("a", True),
    ]

    assert judges_module.agreement_with_labels(scores, labels, score_ids=["a", "b"]) == 1.0
