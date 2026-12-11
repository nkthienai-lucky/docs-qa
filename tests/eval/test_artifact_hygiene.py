from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _tracked_files() -> list[str]:
    output = subprocess.check_output(
        ["git", "--no-pager", "ls-files"], cwd=REPO, text=True
    )
    return output.splitlines()


def test_tracked_eval_files_do_not_embed_corpus_contexts() -> None:
    offenders = []
    for relative in _tracked_files():
        if not relative.startswith("eval/"):
            continue
        path = REPO / relative
        if path.suffix not in {".json", ".jsonl", ".csv"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if path.suffix == ".csv":
            header = text.splitlines()[0] if text else ""
            if "contexts" in header.lower():
                offenders.append(relative)
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                if '"contexts"' in line:
                    offenders.append(relative)
                    break
                continue
            if isinstance(value, dict) and "contexts" in value:
                offenders.append(relative)
                break
    assert offenders == [], offenders


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="per-question.csv is a gitignored local-only artifact; a CI checkout never has it",
)
def test_corpus_excerpt_files_remain_available_locally() -> None:
    assert (REPO / "eval/protocol-v2/report-final-rerun-gpu-api/per-question.csv").exists()
