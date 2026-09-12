# Semantic Recovery and Attribution Implementation Plan

**Goal:** Repair premature stopping, preserve per-requirement evidence state,
and save the full 500-candidate ranking trace for English recovery diagnosis.

**Spec:** `docs/superpowers/specs/2026-09-05-semantic-recovery-attribution-design.md`

## Tasks

1. [x] Add failing contract tests for third-search and second-wave semantic
   continuation.
2. [x] Add failing tests for requirement-ledger initialization, updates, and
   deterministic evidence classification.
3. [x] Implement semantic progress signals and replace accepted-facts-only gates.
4. [x] Carry predecessor requirement state into the fixed-500 starting pool and
   update/checkpoint the ledger after every worker packet.
5. [x] Derive the coordinated final evidence indicator from the ledger while
   leaving answer language to the LLM.
6. [x] Add a failing checkpoint test for all 500 ranked candidates, then implement
   the text-free diagnostic metadata.
7. [x] Run focused and full tests plus privacy checks.
8. [x] Preflight and replay a small set of already-consumed English hard cases;
   record calls, latency, cost, new facts, and remaining requirement gaps.

## Replay decision

The first consumed hard case (`en-149`) was sufficient to reject the current
automatic second-wave policy: wave one recovered four useful facts, while wave
two used four searches and 20 documents without resolving a requirement. See
`reports/experiments/mast-fixed500-semantic-recovery-v3/notes.md`. Freeze a
simpler sequential-assignment and requirement-revision policy before replaying
additional cases.

## Simplification follow-up

9. [x] Replace wave scheduling with one coordinator audit and at most one
   assignment per step.
10. [x] Allow the coordinator to clarify over-specified needs while preserving
    requirement IDs and grounded support.
11. [x] Limit each need to one subresearcher invocation per run.
12. [x] Stop treating candidate restatements and repeated contradictions as
    sufficient reasons for a third worker search.
13. [x] Treat a grounded contradiction as a final reportable result rather than
    assigning a worker to search for the opposite premise.
14. [x] Run the full verification suite and replay `en-149` as the bounded
    decision check before any additional English query.

The retained replay is recorded in
`reports/experiments/mast-fixed500-sequential-recovery-v4/notes.md`.

## Zero-yield follow-up

15. [x] Attempt the frozen unresolved-English run and checkpoint the first
    completed case before stopping the multi-hour local execution.
16. [x] Diagnose the first case from private ranking and extraction traces
    without using provider calls or exposing raw artifacts.
17. [x] Add a question-level stop after two consecutive workers return no
    accepted facts and no fact-linked documents; keep productive budgets
    unchanged.
18. [x] Add focused contract and end-to-end tests plus the frozen-manifest
    field for the stop rule.
19. [x] Run the full verification suite, record the packet-only
    counterfactual, and commit the retained change.

The diagnosis and retain/reject decision are recorded in
`reports/experiments/mast-fixed500-sequential-recovery-v5/notes.md`.
