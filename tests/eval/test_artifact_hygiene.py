from __future__ import annotations

import json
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


# per-question.csv is gitignored and lives only next to the owner's local
# evaluation outputs. A fresh clone or a CI checkout has neither, so the check
# only applies where the local evaluation workspace exists.
LOCAL_EVAL_WORKSPACE = REPO / "eval/protocol-v2/rerun-gpu-2026-11-19"


@pytest.mark.skipif(
    not LOCAL_EVAL_WORKSPACE.is_dir(),
    reason="local-only evaluation outputs are not present in this checkout",
)
def test_corpus_excerpt_files_remain_available_locally() -> None:
    assert (REPO / "eval/protocol-v2/report-final-rerun-gpu-api/per-question.csv").exists()
