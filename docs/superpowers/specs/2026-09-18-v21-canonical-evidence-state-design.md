# V21 Canonical Evidence State Design

Date: 2026-09-18
Status: approved for implementation by the user after Astra review

## Objective

Make every research-stage handoff use one canonical evidence calculation and
make finalization total: every case must end as a grounded answer, a tentative
answer with explicit assumptions, or typed insufficient evidence. A host
invariant failure must never trigger a paid model retry or produce an untyped
terminal placeholder.

This change repairs runtime consistency. It does not claim that the Arabic or
Malayalam development cases become answerable, and it does not weaken source,
candidate-identity, or citation requirements.

## Preserved architecture

- The first retrieval is always the byte-identical original question in its
  source language. It is never replaced by an English translation.
- Workers remain isolated and return compact evidence packets rather than raw
  reasoning or documents to the lead.
- Source quotations, provenance, uncertainty, candidate roles, rejected
  alternatives, and revision history remain visible.
- Candidate labels are exact references; no fuzzy matching or alias guessing
  is introduced.
- The lead uses high reasoning; research, finalization, and audit use medium
  reasoning. Existing provider context and completion limits remain unchanged.
- No provider or GPU call is part of the implementation acceptance gate.

## Canonical evidence transition

One host-owned transition function is authoritative for support eligibility.
It consumes the current `RequirementEvidence`, canonical fact records, proposed
candidate judgments, proposed support fact IDs, status, conflicts, and optional
assignment identity. It returns a validated next requirement plus an audit of
support it withheld.

The transition merges candidate judgments with the existing scoped revision
rules and calls `candidate_context.eligible_bindings` over complete canonical
fact metadata. It then derives support from those bindings. Missing metadata is
never interpreted as eligibility. Existing support is retained only while it
remains eligible. A worker's accepted fact list and a coordinator's proposed
status are advisory inputs, not authoritative support.

Worker packet merge and coordinator normalization must call this same
transition. Final projection and answer validation consume the resulting
ledger; they must not recalculate a looser form of support.

If a proposed transition violates a host invariant, the previous validated
state survives unchanged, the failure is recorded as an internal transition
failure, and the case proceeds to total finalization. The system does not ask a
model to repair host-derived state.

## Local annotation normalization

One normalization boundary applies before strict construction for extraction,
reflection, packet synthesis, coordinator payloads, cache replay, and
fallbacks. It may perform only lossless or conservative repairs:

- `basis=direct` plus non-empty assumptions becomes `basis=inferred` when a
  non-empty rationale exists.
- When assumptions lack a rationale, the source observation is retained but
  the authoritative candidate judgment is withheld.
- Duplicate IDs and exact duplicate judgments may be removed while preserving
  first occurrence and audit history.

It may not invent quotes, premises, relationships, candidates, IDs, rationale,
or support; rewrite source text; fuzzy-merge candidates; or convert a
cross-candidate direct assertion into an inferred relationship.

Validators return the canonical payload actually consumed and persisted.
`_structured_call` must retain that return value. Safe normalization happens
before deciding to retry. Unsupported quotations, unknown IDs, broken source
spans, and ungrounded relationships remain failures. At most one targeted paid
retry is allowed for an unrecoverable model payload. Host invariant failures
receive zero paid retries.

## Evidence semantics

The state distinguishes:

1. An immutable source observation and its exact quotation.
2. A scoped judgment that the observation supports, rejects, concerns, or is
   uncertain about a candidate.
3. A scoped answer-role binding saying that a candidate supplies the value
   requested by the native question.

An institution, its founder, and a nearby city remain separate candidates.
Facts about one cannot support another without an explicit inferred
relationship with rationale and premises. Rejection and revision are scoped to
the candidate/fact judgment rather than applied to every judgment sharing a
candidate label.

## Compiled answer proposals

Finalization receives host-compiled `AnswerProposal` records instead of an
independent candidate list and unrestricted visible fact IDs. Each proposal
contains:

- a stable proposal reference;
- the candidate that fills the answer-target role;
- admissible citation fact IDs;
- value-witness fact IDs whose exact quotations contain or derive the proposed
  value;
- identity and role premise fact IDs;
- unresolved assumptions; and
- an evidence status ceiling.

Only candidates bound to the answer-target requirement become proposals.
Eligibility in an ancillary requirement affects supporting context but cannot
make a city, founder, journal, or related work an answer candidate.

The final prompt exposes proposal references as the selection interface. Other
evidence remains visible with explicit `citable=false` and an exclusion reason.
The model selects one proposal and supplies wording; the host derives candidate
and citation IDs from the selected proposal. A model cannot promote an
arbitrary visible fact into a citation by copying its ID.

## Total finalization

The system checkpoints the latest valid answer proposal against an evidence
state version before the final model call. Research termination, answer kind,
finalization status, audit status, and grounding status are separate fields.

On final-call or audit failure, the host revalidates the checkpoint against the
latest state:

- A value witness plus conditional identity renders a typed tentative answer
  with the unresolved assumptions.
- A fully eligible proposal renders a grounded answer.
- No valid proposal renders typed insufficient evidence with no candidate or
  citation IDs.

No path emits prose claiming that no final answer was generated as if that
prose were the answer. The public `ResearchAnswer` carries an explicit
`answer_kind` of `answer`, `tentative_answer`, or `insufficient_evidence`.
Canary reporting uses this field directly and separately reports operational
failure.

## Search progress

Search policy changes only after the evidence-state and finalization repairs
pass. A future worker is justified by a named unresolved native clue and an
uncertainty-reduction objective. Progress is a new grounded observation,
resolved relationship, disconfirmed hypothesis, or reduced answer-critical
uncertainty. Additional prose or repeated candidate assertions are not
progress.

## Offline acceptance

The V21 gate performs no provider or GPU calls. It must:

- replay the 41 V20 rejected payloads and recover every safely repairable
  annotation locally while continuing to reject unsupported quotations;
- replay worker packet to ledger to coordinator to final projection to answer
  validation and prove advertised bindings equal validated bindings after every
  transition;
- cover unknown IDs, cross-candidate inference, scoped rejection/revision,
  retained assumptions, and unchanged native constraints;
- inject research exhaustion, malformed final output, unavailable audit, and
  provider failure and receive a typed answer, tentative answer, or abstention
  without a terminal placeholder;
- require every advertised answer proposal to have a requested-value witness
  and explicit answer-target role;
- keep the Russian result conditional, while not requiring the Arabic or
  Malayalam cases to become solved; and
- pass the full offline test suite, strict schema checks, Ruff, and diff checks.

After the offline gate, a separate live decision may reuse saved evidence for
at most one reconciliation, one final call, and one audit per case. No paid run
is authorized by this design.
