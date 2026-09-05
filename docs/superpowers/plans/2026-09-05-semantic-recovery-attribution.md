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
