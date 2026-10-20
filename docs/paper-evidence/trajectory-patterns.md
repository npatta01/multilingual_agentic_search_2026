# Sanitized trajectory patterns and analysis guide

The raw trajectories remain in the checksummed private release rather than
Git. This guide records the useful qualitative patterns and shows how a future
paper-writing worktree can locate representative cases after restoring the
release. It does not duplicate case-level metrics, questions, answers, or
private archive paths.

## Productive patterns

### Persistent multi-wave investigation

A productive trajectory starts with one distinctive open need, carries its
result into the lead's compact brief, and delegates the next unresolved link.
The lead receives compact reports rather than document bodies or researcher
transcripts. The retained context-tuning canary demonstrates six substantive
focused handoffs, 75 findings in the lead packet, explicit remaining
uncertainty, and a supported final answer after compaction activity fell from
52 summary calls to eight.

Evidence: [context-tuning canary](../../reports/experiments/2026-09-26-deep-research-context-tuning-canary.md).

### Narrow recovery

Some cases resolved after a small number of focused assignments because the
lead isolated one missing target instead of repeatedly asking workers to solve
the whole puzzle. The earlier three-case BrowseComp canary also shows a hard
Hindi case recovering its expected exact answer through multiple searches and
two reads.

Evidence: [BrowseComp agent canary](../../reports/experiments/mast-browsecomp-plus-agent-canary-v1/notes.md).

### Failure without state loss

Selected trajectories include provider or search failures followed by useful
research and finalization. The append-only stream preserves the typed failure,
while the lead brief and completed reports retain already established facts.
This is the intended recovery behavior: a failed call is neither evidence nor
a reason to discard earlier supported findings.

## Failure and caution patterns

### Expensive research can remain unresolved

Some selected trajectories used many searches, reads, researcher reports, and
model calls yet still lacked enough evidence for a confident target. Hard
ceilings correctly forced a best-effort answer, but the trajectory remains
important evidence about stopping quality and cost. Search activity must not be
reported as semantic progress.

### Independent runs can diverge

Independent runs of overlapping Global and Indic cases sometimes produced
materially different answers or an unresolved-versus-hypothesis outcome. This
can happen even when both outputs have structurally valid document provenance.
Use these pairs to analyze nondeterminism, stopping, semantic interpretation,
and selection policy. Never treat the model's `supported` field as an external
accuracy label.

### Translation and role ambiguity

At least one overlapping case used the same source document but mapped a
translated role term to different people in independent runs. This separates
retrieval validity from semantic interpretation: finding the correct document
does not prove that the final answer extracted the requested role.

### Operational failure volume

The private release contains 1,895 finalized trajectories from selected and
rejected attempts: 1,196 completed, 693 ending in
`research_failure:APIStatusError`, three call-budget exhaustions, two invalid
lead-tool-call terminations, and one missing-terminal-message termination.
Another 238 interrupted event streams have no finalized trajectory. Reliability
and cost analysis must include these attempts rather than only submission
selections.

## Finding examples after restoring the release

After downloading, verifying, and extracting the two archives, locate finalized
traces with:

```bash
find artifacts/private -name trajectory.json -print
```

Inspect an individual trace's high-level shape without printing questions,
excerpts, or answers:

```bash
jq '{
  case_id: .metadata.case_id,
  terminal_reason: .metadata.terminal_reason,
  event_counts: (.events | group_by(.kind) |
    map({kind: .[0].kind, count: length})),
  elapsed_seconds: ([.events[].elapsed_seconds] | max),
  reported_cost_usd: ([.events[] |
    select(.kind == "model_end") | .reported_cost_usd // 0] | add)
}' path/to/trajectory.json
```

Useful filters include:

- `researcher_report` count greater than one for multi-wave cases;
- `document_read` events for isolated-reader use;
- any non-null `error_type` or `*_failure` event for recovered failures;
- `terminal_reason` other than `completed` for terminal failures;
- high search/read/model-call counts for stopping and efficiency analysis;
- matching case IDs across the Global and Indic final answer streams for
  cross-track consistency analysis.

Review source text only inside the private working directory. Publish only
deidentified aggregates or examples explicitly reviewed for release.
