# Uncertainty-preserving research handoffs

## Objective and approved design

The user approved clearer prompts and an evidence representation that preserves uncertainty while allowing inference from vague questions or documents. Astra's read-only recommendation is to repurpose the existing bootstrap as query-only interpretation and use the existing first coordinator call for evidence assessment. No additional judge or model call is added.

Native question quotes remain authoritative. Interpretations retain ambiguity and alternatives and can be revised. Reader suggestions are separate provisional leads. Existing source observations retain exact provenance. Candidate assessments carry direct/inferred/unspecified basis, unresolved assumptions, rationale and premise fact IDs. Explicit revisions preserve prior assessments; uncertainty must neither disappear silently nor persist solely because of a union operation.

Coverage gaps record unrepresented native spans and numeric mentions without guessing semantics. Inference with grounded premises remains usable; only material unresolved assumptions qualify the selected answer. Ancillary ambiguity does not force abstention.

## Ownership and verification

- Luna bootstrap worker: query-only bootstrap, native readings/coverage helper, provisional leads and bootstrap tests.
- Luna domain worker: candidate assessment metadata, explicit revision/history and domain tests.
- Primary: runner handoffs, aliasing, interruption/fallback/compaction, coherent prompts, selected-answer qualification, integration and verification.
- Astra: read-only design and bounded integrated review.

Preserve native first-query bytes, call count, caching, protected finalization and existing search budgets. No entity/language-specific rules, new dependencies, GPU or retrieval in this implementation task. Raw development artifacts stay ignored under artifacts/private/v12-uncertainty. Before-source hashes isolate this change from the existing dirty worktree.

Targeted checks: input isolation; quoted ambiguous native clues; omission shown as gap; source fact versus proposed role; grounded multi-source inference; conditional support and later explicit revision; unrelated ambiguity; aliases, fallback, interruption and prompt compaction; mocked end-to-end call counts/cost reserve. Then full offline suite and a bounded prompt-only saved-evidence probe if offline gates pass. Report structural verification separately from semantic evidence.

## Status

Implemented query-only native interpretation and uncertainty-preserving evidence handoffs with Astra review. Final offline suite: **881 passed, 1 skipped**; lint, shell syntax and diff checks passed. Two logical query-only OpenRouter Luna probes made four provider attempts for **$0.0047636**, no GPU/retrieval. Both initially failed a duplicated answer-target ID requirement; the generic host-derived target repair now passes saved-response replay offline. Original live failures remain recorded. Malayalam retained both numeric intervals and an ambiguous location reading. No full research rerun or accuracy improvement is claimed. Next: bounded unresolved-case coordinator/worker/final verification before scaling.
