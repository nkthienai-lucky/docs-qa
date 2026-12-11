# ADR-0002: Fixed abstention sentence and a strict `[N]` citation contract

- Status: Accepted
- Date: 2026-11-16 (commit `5fafb32`, "feat: add grounded prompt, generator and
  citation parsing"); changed on 2026-11-25 (`a5c18cd`), 2026-11-26
  (`f95f28c`), 2026-11-29 (`37a68eb`) and 2026-11-30 (`f579d21`)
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
- One guarded exception can turn a model abstention into an answer
  (`a5c18cd`, fixed in `f579d21`). If the model abstains, more than one
  context was sent, at least one of the top two scores is positive and the
  top score is at least 10 times the second, the pipeline asks once more with
  **only the top hit**. The retry reply is accepted only if it is not an
  abstention (`f579d21` added this check after a reply of the abstention
  sentence plus `[1]` was returned as an answer), cites at least one marker
  and has no out-of-range marker; it is returned with a single citation to
  that top hit. Otherwise the original abstention stands.

## Consequences

- The UI and the evaluation runner can check grounding mechanically
  (`abstained` flag, citation list) without a separate judge model.
- Abstention behaviour is measurable on out-of-scope questions in the
  evaluation set.
- A correct answer without a marker is discarded as an abstention, so the
  contract leans towards not answering. The single-context retry relaxes this
  in one case: when retrieval strongly favours one passage, a first-pass
  abstention gets a second chance, at the cost of an extra model call and a
  heuristic (the 10x score ratio) that postdates the recorded evaluation and
  was not measured by it.
- The fixed sentence is Vietnamese, while the evaluation baseline corpus is an
  English book; the sentence is a protocol token as much as user text.
- The recorded evaluation predates the later rules above, including the
  retry (see README "Status"); their effect on the scores was not
  re-measured.
