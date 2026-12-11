# ADR-0002: Fixed abstention sentence and a strict `[N]` citation contract

- Status: Accepted
- Date: 2026-11-16 (commit `5fafb32`, "feat: add grounded prompt, generator and
  citation parsing"); tightened on 2026-11-25 (`a5c18cd`), 2026-11-26
  (`f95f28c`) and 2026-11-29 (`37a68eb`)
- Evidence: `src/docsqa/generation.py` (`ABSTAIN`, `build_messages`,
  `parse_answer`, `_is_abstention`), `src/docsqa/pipeline.py`
  (`Pipeline.ask`, `_abstain`, `_citation`), `tests/test_generation.py`,
  `tests/test_citation_contract.py`, `tests/test_pipeline.py`

## Context

The product promise is "answers grounded in the uploaded document, with the
page you can check". A free-form LLM answer cannot be verified by the UI or by
the evaluation code: a refusal can be phrased many ways, and a citation such as
"see the second passage" cannot be resolved to a page. Retrieved document text
is also untrusted input that could contain instructions.

The README states the contract; the reasons for choosing a fixed sentence over
a structured (e.g. JSON) output are not recorded, so that part is
reconstructed from code.

## Options considered

1. Free-form answers; let the reader judge grounding.
2. Structured output (JSON with answer + citation IDs) from the generator.
3. Plain-text answer with `[N]` markers that index the numbered `<context>`
   blocks in the prompt, plus one fixed abstention sentence.

## Decision

Option 3.

- The prompt wraps each retrieved chunk in `<context id="N">`, tells the model
  the blocks are data, not instructions, and strips any `<context` tokens a
  chunk could use to forge or close a block (`sanitize_chunk_text`).
- When the contexts are insufficient the model must answer exactly
  `ABSTAIN = "Tài liệu không có đủ thông tin để trả lời."` Abstention is
  detected by equality after removing stray `[N]` markers and a trailing
  period, not by prefix, so a real answer that starts with the same words is
  kept (`37a68eb`).
- The pipeline abstains itself, with the same sentence, when retrieval is
  empty, when an answer has no `[N]` marker, or when any marker is out of range
  (`a5c18cd`, `f95f28c`). Every accepted marker resolves to a `Citation` with
  source, PDF page range, section, chunk ID, a short excerpt and the full
  chunk text.

## Consequences

- The UI and the evaluation runner can check grounding mechanically
  (`abstained` flag, citation list) without a second model call.
- Abstention behaviour is measurable on out-of-scope questions in the
  evaluation set.
- A correct answer without a marker is discarded as an abstention: precision
  is preferred over recall.
- The fixed sentence is Vietnamese, while the evaluation baseline corpus is an
  English book; the sentence is a protocol token as much as user text.
- The recorded evaluation predates the stricter rules above (see README
  "Status"); their effect on the scores was not re-measured.
