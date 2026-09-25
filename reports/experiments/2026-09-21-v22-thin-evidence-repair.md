# V22 thin evidence repair

Date: 2026-09-21
Decision: retain for bounded live validation after independent answer adjudication

## Trigger

The five-case hard/diverse thin-controller run exposed evidence projection,
candidate comparison, stopping, final-language, document-isolation, and cache
latency defects. The run produced four disagreements with retained baseline
answers, but subsequent review found that the baselines are not independently
verified ground truth. This repair therefore targets demonstrated contract
failures rather than encoding any case answer.

## Changes

- Reader fact spans retain a shared fact ID, document and passage provenance,
  bounded section context, complete quotation and observation text, and
  uncertainty fields through lead/final prompts.
- Research synthesis can return cited candidate assessments with support,
  conflict, missing-link, and rationale fields. Unknown evidence references are
  withheld rather than promoted.
- Lead finalization records a typed stop basis. A `supported` stop requires a
  candidate, known support, no reported conflicts or unresolved gaps, and a
  comparison rationale. The host also checks the selected candidate's latest
  cited assessment and rejects stopping when it retains conflicts, missing
  links, or support belonging only to another candidate. Honest best-effort
  stopping may retain named gaps.
- The terminal lead decision, including its stop basis, selected candidate,
  cited support/conflicts, comparison rationale, and unresolved gaps, reaches
  both the finalizer and the run record.
- Initial reader gaps are carried in a separate typed field, so a long summary
  cannot truncate them before the lead sees them.
- Lead provider failure dispatches candidate-independent recovery while budget
  remains instead of silently finalizing.
- Final output declares English in its strict schema; a non-English declaration
  receives the existing bounded repair.
- Follow-up serverless reading invokes one isolated reader call per complete
  document and merges only compact evidence.
- Thin LLM cache writes persist L1 and a durable pending marker synchronously;
  one daemon publisher performs L2 writes outside the research critical path.
  Publication is generation-aware, so an older in-flight upload cannot replace
  or delete a newer same-key value.
  Synchronous artifact writes remain unchanged for durability-sensitive uses.

## Offline verification

- Focused evidence/controller/live suite: 77 passed.
- Serverless/controller suite: 56 passed.
- Artifact/LLM cache/reader/live suite: 50 passed.
- Independent final review: no critical issues; four important findings, all
  reproduced and fixed with targeted regressions.
- Complete offline suite: 1,163 passed, 1 skipped, 54 expected warning-path
  emissions.
- Ruff on all touched Python files: clean.
- `git diff --check`: clean.

No OpenRouter, GPU, RunPod job, deployment, or other paid workload was used.

## Remaining decision

Independently adjudicate the five cases from the original questions and
canonical sources. Then reuse the frozen set for one bounded live decision test.
Advance only with at least four of five adjudicated answer heads correct, five
usable English outputs, and zero confident unsupported source-to-target joins.
