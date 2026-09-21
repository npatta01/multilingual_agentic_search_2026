# Subresearcher Architecture Contract Test Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prove the approved lead-researcher and isolated-subresearcher boundary with a zero-provider synthetic run before attempting live multilingual retrieval.

**Architecture:** The initial untouched source-language query enters retrieval and an isolated reader. The reader returns validated compact evidence to a lead Luna researcher; the lead delegates independent evidence needs to bounded workers and receives packets rather than raw documents or worker traces. This plan tests the boundary and accounting seam; live adapters, guarded hybrid retrieval, and the 24-row pilot remain later work.

**Tech Stack:** Python 3.12+, existing `mast_retrieval.research.loop` and `mast_retrieval.subresearch` contracts, pytest, zero-provider synthetic fixtures.

**Spec:** `docs/subresearcher-architecture.md`

## Global Constraints

- The first query is the original question byte-for-byte in its source language.
- The original question is never translated to English for the first search.
- Raw documents and worker reasoning traces never enter the lead context.
- Every fact must be grounded by an exact quote from the document supplied to the isolated reader.
- Each worker has one parent evidence need; related needs stay together and independent needs may share a wave.
- Local worker ceilings are three searches, five documents per search, and fifteen documents total.
- The synthetic smoke uses an explicit search cap no greater than 40; historical 13-search/65-document defaults remain a separate existing contract, and the 8/13/20/30 checkpoints are measurement/review points rather than automatic unlocks and are not exercised by this smoke test.
- Tests use no credentials, paid provider calls, live corpus reads, final holdout questions, or external writes.

## Current status

- [x] Approved architecture recorded in `docs/subresearcher-architecture.md`.
- [x] Approved visual copied to `docs/assets/subresearcher-architecture-approved.png`.
- [x] Existing pure serial loop inspected in `src/mast_retrieval/research/loop.py`.
- [x] Existing bounded packet and budget validators inspected in `src/mast_retrieval/subresearch.py`.
- [x] Existing contract checks passed: `uv run --frozen pytest tests/research/test_loop.py tests/test_subresearch.py -q` under the repository's uv-managed CPython 3.12.13 environment on 2026-09-16; result `46 passed in 0.56s`.
- [x] Synthetic lead/reader/worker smoke harness implementation completed; direct smoke passed five scenarios with zero provider/GPU calls and `$0` cost.
- [x] Independent readiness test run completed: 202 passed in 1.12s, with 14 expected synthetic retry/fallback warnings.
- [x] Final focused checks completed: 214 passed in 1.08s, including 12 architecture-smoke tests, with 14 expected synthetic retry/fallback warnings; Ruff passed on both new files with cache disabled and `git diff --check` passed.
- [x] Targeted independent review completed after the empty-support guard fix; no unresolved consequential findings within the synthetic scope.
- [ ] Paid 24-row pilot preflight; do not launch as part of this plan.

## Readiness evidence

The independent readiness run executed:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/npatta01/.codex/worktrees/a888/multilingual_agentic_search_2026/src /home/npatta01/.codex/worktrees/51c7/multilingual_agentic_search_2026/.venv/bin/python -m pytest -q -p no:cacheprovider tests/research tests/test_subresearch.py tests/test_budgeted_subresearcher_trial.py tests/test_agentic_documents.py
```

It passed **202 tests in 1.12 seconds** and emitted 14 expected synthetic
retry/fallback warnings. This is repository and contract readiness evidence;
it does not establish end-to-end multilingual answer quality or prove that the
approved team architecture is live.

The live path is currently blocked by missing configured values for
`OPENROUTER_API_KEY`, `HF_TOKEN`, and the `MAST_*` artifact/cache settings (the
variable names are present, but usable values are not configured), together
with no accessible GPU or local full passage/index files. Only remote metadata
is available. There is also no frozen 24-row pilot manifest or live team
adapter yet. No secrets, private data, or external work are introduced by this
plan.

The next bounded step is to bind the live adapters, create and review a frozen
24-row manifest, and configure the private cache/provider/retrieval runtime.
Only after that preflight may a paid calibration be considered; it must report
expected calls, cache behavior, cost, and artifact destinations before launch.

Scope caveat: the current synthetic harness exercises one search and one read
per worker. Full local exhaustion at three searches and fifteen documents,
earned 8/13/20/30 checkpoints, live serialization boundaries, and BM25 fusion
remain future acceptance requirements; they are not verified outcomes of the
202-test readiness run.

The direct synthetic smoke command was:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/smoke_subresearcher_architecture.py
```

It passed five scenarios—`supported`, `partial`, `best_effort`,
`no_yield_independent`, and `budget_denied`—with zero provider calls, zero GPU
calls, and `$0` cost. The final focused command was:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/research tests/test_subresearch.py tests/test_budgeted_subresearcher_trial.py tests/test_agentic_documents.py tests/test_subresearcher_architecture_smoke.py
```

It passed 214 tests in 1.08 seconds, including 12 architecture-smoke tests,
with 14 expected synthetic retry/fallback warnings. Ruff passed on both new
files with cache disabled and `git diff --check` passed. The empty-support
guard now rejects supported or partial packets with no evidence. A final
scoped independent review found no unresolved consequential findings within
the synthetic scope. This is mechanism evidence only and does not establish
production or live multilingual accuracy.

## Task 1: Add the zero-provider architecture smoke

**Files:**
- Create: `scripts/smoke_subresearcher_architecture.py`
- Create: `tests/test_subresearcher_architecture_smoke.py`

**Interfaces:**
- Consumes: the typed loop records and bounded packet validators already in the repository.
- Produces: a deterministic synthetic run that records the query, reader packet, lead input, worker assignments, worker packets, and terminal answer without model or retrieval I/O.

- [ ] **Step 1: Write the failing contract checks**

Cover one non-English case with a source-language question, a single untouched
initial query, an isolated reader that emits one exact-quote fact, a lead that
delegates two independent needs in one wave, and a final answer built from
compact packets. Assert that the lead input contains no raw document text and
that each worker receives only its parent need and relevant anchors.

Add failure checks for a changed first query, an ungrounded quote, a worker
packet citing another worker's fact, a worker assignment containing multiple
unrelated parent needs, and a repeated query after a zero-yield search. Also
cover the allowed changed-strategy second search after a first miss and ensure
that stopping one need does not starve an untouched independent need. Include
an unverified question-supplied anchor that can guide a focused native query
but cannot satisfy an acceptance condition. Keep all fixtures synthetic and
local.

- [ ] **Step 2: Run the focused test and confirm the missing harness fails**

Run:

```bash
uv run --frozen pytest tests/test_subresearcher_architecture_smoke.py -q
```

Expected: the new smoke module or its contract entry points are absent until
the harness is added.

- [ ] **Step 3: Implement the smallest synthetic harness**

Use deterministic fake adapters and existing validators. A two-worker wave may
use the Python standard library only to exercise reservation and isolation;
do not add a reusable concurrency framework. Keep the harness read-only with
respect to benchmark artifacts and make its output a small sanitized JSON
summary suitable for CI. Do not add live retrieval, provider clients, English
translation, or a new evidence model.

- [ ] **Step 4: Run the focused smoke and adjacent contract tests**

Run:

```bash
uv run --frozen pytest tests/test_subresearcher_architecture_smoke.py tests/research/test_loop.py tests/test_subresearch.py -q
```

Expected: all synthetic boundary, provenance, language, local-budget, and
terminal-answer checks pass with zero provider calls.

## Task 2: Review the implementation boundary

**Files:**
- Review: `scripts/smoke_subresearcher_architecture.py`
- Review: `tests/test_subresearcher_architecture_smoke.py`
- Review: `docs/subresearcher-architecture.md`

**Interfaces:**
- Consumes: Task 1's synthetic run and test output.
- Produces: a review note in the task handoff stating which approved pieces
  are proven, which remain proposal, and whether the live pilot is ready for
  preflight.

- [ ] **Step 1: Check the first-query invariant and context boundary**

Confirm the recorded first query matches the original question byte-for-byte,
the case language remains unchanged, and the lead receives only validated
compact evidence. Confirm the smoke never opens private benchmark paths.

- [ ] **Step 2: Run static and formatting checks**

Run:

```bash
uv run --frozen ruff check scripts/smoke_subresearcher_architecture.py tests/test_subresearcher_architecture_smoke.py
git diff --check
```

- [ ] **Step 3: Record readiness honestly**

Mark the synthetic contract as ready only when the focused tests, adjacent
tests, Ruff, and whitespace checks pass. Keep live adapters and the 24-row
pilot marked pending until a separate preflight freezes model, corpus, cache,
cost, and private-artifact inputs.

## Later decision test: 24-row multilingual pilot

This plan does not launch the pilot. A later preflight will use eight underlying
question IDs across three contrasting source languages and the same rows in
three arms:

- **A — native baseline:** untouched native query, the frozen one-search Luna
  reader baseline, no follow-up.
- **B — dense-first recovery:** untouched native query, isolated reader, lead,
  and focused subresearchers.
- **C — guarded hybrid-first recovery:** the same as B, with native-query BM25
  over the same canonical passages, excluding non-positive lexical matches
  before fusion.

The pilot retains a treatment only after at least three independently
adjudicated answer improvements across at least two underlying question IDs,
no unsupported regression from a previously supported answer, complete
language and grounding isolation, and evidence that additional searches stop
earning their cost. The preflight must report expected provider calls, cache
hits and misses, tokens, latency, dollar ceiling, and private artifact path
before any paid run. Review checkpoints at 8, 13, 20, and 30 searches are
measurement points; extra assignments require material opportunity and
successful budget reservation, with 40 as an emergency ceiling. Semantic
questions such as whether a later query is a
translation, whether two needs are independent, and whether evidence closes an
obligation require adjudicated review; deterministic tests cover only their
structural fields and provenance.
