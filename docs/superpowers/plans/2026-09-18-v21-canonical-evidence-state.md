# V21 Canonical Evidence State Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate inconsistent evidence handoffs and terminal placeholders by deriving support once from canonical fact metadata and compiling typed answer proposals with total failure recovery.

**Architecture:** A single requirement-state reducer merges judgments and computes eligible support from complete facts. The runner normalizes safe model annotations before retry, projects answer-target-only proposal bundles, and revalidates the last proposal whenever research, finalization, or audit fails.

**Tech Stack:** Python 3.13, frozen dataclasses, msgspec, pytest, existing Luna/OpenRouter adapters and private V20 replay artifacts.

**Spec:** `docs/superpowers/specs/2026-09-18-v21-canonical-evidence-state-design.md`

## Global Constraints

- The original native question remains the byte-identical first query and is never replaced by an English translation.
- Preserve exact source quotations, provenance, uncertainty, candidate roles, rejected alternatives, and revision history.
- Candidate identity uses exact labels and host IDs; never fuzzy-merge or guess aliases.
- Models propose judgments; host code alone derives support, citation eligibility, answer kind, and fallback behavior.
- Missing canonical fact metadata is ineligible, never permissive.
- Safe local normalization may reduce authority but may not invent source content, IDs, rationale, relationships, or support.
- Host invariant failures cause zero paid retries. Unrecoverable model output gets at most one targeted retry.
- Final output is always typed as `answer`, `tentative_answer`, or `insufficient_evidence`; research/finalization/audit status remains separate.
- No provider or GPU call is permitted by this implementation plan.

---

### Task 1: Canonical requirement-state reducer

**Files:**
- Modify: `src/mast_retrieval/subresearch.py`
- Modify: `scripts/run_budgeted_subresearcher_trial.py`
- Create: `tests/test_v21_canonical_evidence_state.py`

**Interfaces:**
- Consumes: `RequirementEvidence`, complete canonical fact mappings, `CandidateDisposition`, proposed status/support/conflicts, and optional assignment identity.
- Produces: `EvidenceStateTransition(requirement, withheld_support_fact_ids, displaced_assessments)` and the `reduce_requirement_evidence` function used by both worker and coordinator paths.

- [ ] **Step 1: Write failing reducer tests**

Create literal fixtures where ID-only eligibility yields five facts and
canonical facts yield one. Assert the wished-for reducer API returns only the
one canonical support fact. Add separate tests for missing fact metadata,
cross-candidate inference, pair-scoped rejection, explicit revision,
contradictions, and retention of previously valid support.

```python
transition = reduce_requirement_evidence(
    current,
    canonical_facts=facts,
    proposed_dispositions=proposed,
    proposed_support_fact_ids=("F1", "F2"),
    proposed_status="partial",
)
assert transition.requirement.support_fact_ids == ("F1",)
assert transition.withheld_support_fact_ids == ("F2",)
```

The production mutation these tests catch is replacing canonical facts with
`{fact_id: {"fact_id": fact_id}}` or deriving support directly from disposition
IDs.

- [ ] **Step 2: Verify the new tests fail for the demonstrated reason**

Run:

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider tests/test_v21_canonical_evidence_state.py
```

Expected: collection or assertion failure because the reducer and transition
record do not exist, followed by the five-versus-one reproduction under the
legacy paths.

- [ ] **Step 3: Implement the canonical reducer**

Add frozen `EvidenceStateTransition` and the exact public signature
`reduce_requirement_evidence(current: RequirementEvidence, *, canonical_facts:
Mapping[str, Mapping[str, Any]], proposed_dispositions:
Sequence[CandidateDisposition], proposed_support_fact_ids: Sequence[str],
proposed_status: NeedStatus, contradictions: Sequence[str] = (), assignment_id:
str | None = None, candidate_rejections: Sequence[str] = ()) ->
EvidenceStateTransition`.

The implementation merges assessments once, calls `eligible_bindings` with
the complete fact mappings, filters proposed and retained support through that
result, applies the existing conservative status/contradiction rules, and
returns withheld IDs for audit. It must never construct synthetic ID-only
facts.

- [ ] **Step 4: Route both handoffs through the reducer**

Change `merge_requirement_evidence` to require canonical facts and delegate
support calculation to the reducer. Change `_normalize_wire_coordinator_plan`
and legacy coordinator handling to pass the pool's canonical fact map through
the same reducer before `_validate_requirement_assessments`. Remove the
candidate-wide rejection coalescing behavior; use the existing pair-scoped
`merge_candidate_assessments` and `eligible_bindings` semantics.

On a host transition exception, retain the previous `RequirementEvidence`,
write a bounded transition diagnostic, and move the case toward finalization;
do not send the invalid host state to `_structured_call` as a model-repair
problem.

- [ ] **Step 5: Verify reducer and existing boundary tests**

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider \
  tests/test_v21_canonical_evidence_state.py \
  tests/test_subresearch.py \
  tests/test_v17_candidate_context.py \
  tests/test_v15_worker_handoffs.py \
  tests/test_v14_compact_coordinator.py
```

Expected: all pass with canonical advertised/validated support equality.

---

### Task 2: Pre-retry local annotation normalization

**Files:**
- Modify: `scripts/run_budgeted_subresearcher_trial.py`
- Create: `tests/test_v21_local_normalization.py`

**Interfaces:**
- Consumes: decoded structured payload and stage-specific canonical facts/ID scopes.
- Produces: canonical normalized payload plus a bounded normalization audit; `_structured_call` stores and returns this payload.

- [ ] **Step 1: Write failing normalization tests**

Cover extraction, reflection, packet synthesis, coordinator payload, cache replay,
and domain fallback. Assert `direct` plus assumptions and a rationale becomes
`inferred` locally without a second provider call. Assert missing rationale
retains the observation but removes its authoritative candidate disposition.
Assert unsupported quotes, unknown IDs, and invented relationships still fail.

Use a counting provider fake and literal payloads; assert that the returned
production payload has `facts[0].basis == "inferred"` and that its public
`calls` counter equals one. Do not assert on internal mock call records.

The production mutation these tests catch is moving normalization after the
retry decision or validating a transformed copy while returning the original.

- [ ] **Step 2: Verify tests fail against current retry behavior**

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider tests/test_v21_local_normalization.py
```

Expected: repairable payloads use two calls or return the pre-normalized object.

- [ ] **Step 3: Make validators return canonical payloads**

Update stage validators to return their normalized object. In `_structured_call`,
assign the result when the validator returns a value:

```python
validated = payload_validator(payload)
if validated is not None:
    payload = validated
```

Apply the shared candidate-disposition normalizer before constructing strict
`CandidateDisposition` records. Record each conservative repair. Classify host
transition failures separately so they bypass paid retries; retain one targeted
retry for irreparable provider payloads.

- [ ] **Step 4: Verify local recovery and retry classification**

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider \
  tests/test_v21_local_normalization.py \
  tests/test_v14_failure_recovery.py \
  tests/test_structured_call_audit_regressions.py \
  tests/test_v9_provider_failure_classification.py
```

Expected: repairable annotations require one call; unsupported content remains
rejected; diagnostics distinguish host invariants from provider payload errors.

---

### Task 3: Compiled answer proposals and total finalization

**Files:**
- Modify: `src/mast_retrieval/final_evidence.py`
- Modify: `src/mast_retrieval/subresearch.py`
- Modify: `scripts/run_budgeted_subresearcher_trial.py`
- Modify: `scripts/run_multilingual_team_canary.py`
- Create: `tests/test_v21_total_finalization.py`

**Interfaces:**
- Produces: host-owned `AnswerProposal` records whose reference is the only model-selectable citation bundle.
- Produces: `ResearchAnswer.answer_kind` with `answer`, `tentative_answer`, or `insufficient_evidence`.
- Consumes: the last proposal checkpoint and latest canonical evidence state for deterministic failure recovery.

- [ ] **Step 1: Write failing proposal and failure-path tests**

Add tests proving:

- only candidates explicitly bound to the answer-target requirement are
  advertised;
- every proposal has value witnesses, role premises, exact admissible citation
  IDs, assumptions, and a stable reference;
- ancillary candidates such as a city cannot become an institution answer;
- visible but ineligible facts carry `citable=false` and an exclusion reason;
- a selected proposal derives citations on the host rather than accepting
  copied arbitrary fact IDs;
- research exhaustion, malformed final output, unavailable audit, and provider
  failure each return a typed result without `_terminal_text`; and
- Russian remains `tentative_answer` when value support is direct but identity
  support is conditional.

The production mutations caught are deriving candidates across all requirements,
accepting model-provided citation IDs, and falling back to terminal prose.

- [ ] **Step 2: Verify tests fail against current projection and placeholder path**

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider tests/test_v21_total_finalization.py
```

Expected: Colorado-Springs-style ancillary candidates are advertised, arbitrary
visible IDs can be proposed, or failure returns a terminal placeholder.

- [ ] **Step 3: Compile answer-target proposal bundles**

Add a frozen proposal contract equivalent to:

```python
@dataclass(frozen=True, slots=True)
class AnswerProposal:
    proposal_id: str
    candidate_handle: str
    admissible_fact_ids: tuple[str, ...]
    value_witness_fact_ids: tuple[str, ...]
    identity_premise_fact_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
    evidence_status: EvidenceStatus
```

Generate proposals only from answer-target-scoped bindings. Include other facts
as contextual rows with explicit exclusion reasons. Update the final response
schema so the model selects `proposal_id` and supplies answer wording; resolve
candidate and citation fields from the proposal on the host before grounding
audit.

- [ ] **Step 4: Implement the total finalizer**

Checkpoint the latest valid proposal with an evidence-state digest. On final or
audit failure, revalidate it against the current canonical state and return:

- `answer` when value and identity are supported;
- `tentative_answer` when the value is witnessed and identity remains
  conditional; or
- `insufficient_evidence` with no citations/candidate when no proposal remains.

Add `answer_kind` to `ResearchAnswer`; retain research stop reason,
finalization status, audit status, and grounding status as separate reporting
fields. Remove terminal-placeholder inference from canary summaries.

- [ ] **Step 5: Verify all finalization paths**

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider \
  tests/test_v21_total_finalization.py \
  tests/test_v18_abstention.py \
  tests/test_v18_final_evidence.py \
  tests/test_v15_answer_grounding.py \
  tests/test_v15_final_audit_flow.py \
  tests/test_panel_terminal_regressions.py \
  tests/test_multilingual_team_canary.py
```

Expected: no tested path emits a terminal placeholder; uncertainty is retained.

---

### Task 4: V20 boundary replay and offline release gate

**Files:**
- Create: `tests/test_v21_v20_boundary_replay.py`
- Create: `reports/experiments/2026-09-18-v21-canonical-evidence-state.md`
- Modify: `experiment.md`

**Interfaces:**
- Consumes: ignored V20 artifacts under `artifacts/private/runs/mast-multilingual-team-canary-v20` when present, plus committed sanitized literal fixtures for structural CI coverage.
- Produces: offline retain/reject decision with no provider/GPU calls.

- [ ] **Step 1: Write the V20 replay tests before any replay-specific adapter**

Load the 41 saved rejected payloads locally. Classify them by failure reason and
feed them through the production normalization/transition/finalization
boundaries. Assert all 29 safe direct-with-assumptions cases normalize locally,
all four unsupported quotations remain rejected, and host support calculations
do not diverge. Add sanitized literal fixtures for the Arabic five-versus-one,
Malayalam zero-canonical-support, final citation, and Russian conditional-value
boundaries so CI does not require private artifacts.

- [ ] **Step 2: Verify the replay test initially finds the old boundaries or missing adapter**

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider tests/test_v21_v20_boundary_replay.py
```

Expected before completion: failure on at least one canonical transition,
normalization, proposal, or total-finalizer assertion.

- [ ] **Step 3: Complete only the minimal adapters needed for real artifact replay**

Use production decoding and transition functions. Keep raw questions, documents,
provider responses, generated answers, and traces under ignored private paths;
commit only sanitized structural fixtures and aggregate counts.

- [ ] **Step 4: Run the focused and full offline gates**

```bash
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider \
  tests/test_v21_canonical_evidence_state.py \
  tests/test_v21_local_normalization.py \
  tests/test_v21_total_finalization.py \
  tests/test_v21_v20_boundary_replay.py
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider
.venv/bin/ruff check --no-cache src/mast_retrieval scripts tests
git diff --check
```

Expected: focused and full suites pass; Ruff and diff checks are clean. No
network, provider, or GPU call occurs.

- [ ] **Step 5: Record the evidence and decision**

Write aggregate replay counts, exact commands, results, limitations, and a
retain/reject decision. Append a concise ledger entry to `experiment.md`.
Do not claim multilingual accuracy. State explicitly whether the offline gate
permits the separate saved-evidence reconciliation test; do not launch it.
