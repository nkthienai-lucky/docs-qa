# Evaluation protocol v2

This is a versioned replacement for the contaminated original split. The original `eval/questions.jsonl`, `eval/split.json`, and `eval/runs.jsonl` remain unchanged. q02 was probed before formal scoring and is excluded; a newly authored held-out question q45 replaces it. Dev questions are unchanged.

- Questions: 44 (24 dev, 20 held-out; 18 in-scope items per split are scored by Ragas).
- Frozen split ID SHA-256: `369d4a6e7e6931133ab15ade8b96824f958e6cfc659148c329ec00c32494d616`. The ID hash covers assignments only; `freeze_split()` now also writes `content_sha256` over full question records and gold evidence for newer freezes. The historical split file retains its original ID hash.
- q45 is project-authored and not independently human-validated.
- Primary judge for the completed run: authorized external API judge through the local eval-only adapter; score-only checkpoints contain no credentials.
- Full rerun outputs: `rerun-gpu-2026-11-19/`; API scores: `scores-api/rerun-gpu-2026-11-19/`.
- Latest recorded report: `report-final-rerun-gpu-api/`. The recorded numbers predate later pipeline changes (the citation-instruction prompt, out-of-range citation => abstain, the 10x-top-score abstention-retry rule from commit a5c18cd, and the prompt budget) and were not re-run; treat them as a historical baseline, not a measurement of the current pipeline.
- The first held-out attempt was interrupted. The final result is explicitly a full GPU/API rerun after interruption, not a pristine first-pass held-out benchmark.
- The published runtime default is `v2a` (dense + reranking). Historical documentation disagrees about whether this was predeclared from dev tuning or selected after the held-out rerun; `build_report()` accepts an explicit `default_config` plus evidence so future headline reports cannot inherit that ambiguity. `v1`, `v2b`, and `v2b_norerank` remain comparison configurations.
- Held-out corpus excerpts were used only within the explicitly authorized evaluation scope; credentials were supplied through process environment and never written to repository artifacts. Raw context-bearing checkpoints and per-question CSVs remain local-only and are not committed.
- The `diagnostic-gpu/*-held_out.json` snapshots and the final GPU rerun checkpoints were computed with an earlier retrieval metric, where a chunk on a gold page could count as relevant without containing the gold answer span. `src/docsqa/eval/metrics.py` now requires gold-span containment when spans are present; do not compare those stored per-query retrieval scores directly against new runs without recomputing both sides under the same definition.
