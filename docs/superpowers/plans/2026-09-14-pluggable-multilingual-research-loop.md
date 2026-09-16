# Pluggable Multilingual Research Loop Implementation Plan

Status: Phase 1 serial orchestration loop completed 2026-09-14; parallel waves,
live retrieval/model adapters, and paid execution remain separate increments.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Build a language-isolated, configurable retrieve-read-summarize-follow-up-answer loop with one search task per wave.

**Architecture:** Add one pure orchestration module under `mast_retrieval.research`. It injects search, reader, summary, and answer adapters; enforces identity, depth, provenance, and budget invariants; and reuses the repository's existing evidence and research contracts rather than performing provider or retrieval I/O itself.

**Tech Stack:** Python 3.11+, frozen dataclasses, `typing.Protocol`, pytest, existing MAST research contracts.

**Spec:** `docs/superpowers/specs/2026-09-14-pluggable-multilingual-research-loop-design.md`

## Global Constraints

- Each run contains exactly one `qid`, language, question, and question checksum.
- No adapter can access or return evidence from another language case.
- Result limits are configurable from 1 through 100; ten is only the default.
- The initial native-language query is issued exactly once and unchanged.
- Each follow-up wave contains at most one unique obligation-linked query.
- Hard search, document, and wave limits are validated before execution.
- The final answer adapter runs even when research stops with incomplete coverage.
- This implementation performs no paid calls and does not alter the baseline archives.

---

### Task 1: Define the orchestration contracts

**Files:**
- Create: `src/mast_retrieval/research/loop.py`
- Create: `tests/research/test_loop.py`

**Interfaces:**
- Produces: `LanguageQueryCase`, `ResearchObligation`, `ResearchLoopPolicy`, `SearchTask`, `SearchBatch`, `ReadingBatch`, `EvidenceSummary`, `FollowUp`, `FinalAnswer`, `ResearchRun`.
- Produces: `SearchAdapter`, `ReaderAdapter`, `SummaryAdapter`, and `AnswerAdapter` protocols.

- [x] **Step 1: Write failing construction and validation tests**

Test valid defaults, configurable 1–100 result limits, invalid budgets, question
checksum validation, and same-case identity checks for every record type.

- [x] **Step 2: Run the focused tests and confirm they fail because the module is absent**

Run: `uv run pytest tests/research/test_loop.py -q`

- [x] **Step 3: Implement the frozen records and adapter protocols**

Keep the public interface small. Validate nonempty identifiers, SHA-256 question
identity, unique IDs and queries, obligation links, positive ranks, result-limit
ceilings, and finite nonnegative usage values in record constructors.

- [x] **Step 4: Run the focused tests**

Run: `uv run pytest tests/research/test_loop.py -q`

### Task 2: Implement the wave engine

**Files:**
- Modify: `src/mast_retrieval/research/loop.py`
- Modify: `tests/research/test_loop.py`

**Interfaces:**
- Consumes: the Task 1 records and adapter protocols.
- Produces: `AgenticResearchLoop.run(case, obligations) -> ResearchRun`.

- [x] **Step 1: Write failing end-to-end tests with deterministic fake adapters**

Cover immediate finalization, one follow-up, a second serial follow-up wave,
configurable initial/follow-up depths, and final answering after a hard-budget
stop.

- [x] **Step 2: Run the new tests and confirm the engine is missing**

Run: `uv run pytest tests/research/test_loop.py -q`

- [x] **Step 3: Implement the orchestration loop**

Issue the untouched question in wave zero. Execute search and reader batch
adapters, validate returned case/task identities and depth, call the summary
adapter, enforce append-only evidence and unique-query history, and continue
with at most one task. On sufficiency or a hard limit, record the stop reason
and call the answer adapter once.

- [x] **Step 4: Run the focused tests**

Run: `uv run pytest tests/research/test_loop.py -q`

### Task 3: Prove isolation and failure behavior

**Files:**
- Modify: `tests/research/test_loop.py`

**Interfaces:**
- Consumes: `AgenticResearchLoop.run`.
- Produces: regression coverage for all fail-closed invariants.

- [x] **Step 1: Add adversarial fake-adapter tests**

Return a foreign language, foreign qid, rewritten question checksum, repeated
query, excess result count, duplicate document, unknown obligation link,
rewritten prior fact, and multiple follow-ups in one wave. Assert each fails before
the next adapter is called.

- [x] **Step 2: Run focused tests**

Run: `uv run pytest tests/research/test_loop.py -q`

- [x] **Step 3: Run adjacent contract tests**

Run: `uv run pytest tests/research/test_loop.py tests/test_agentic_documents.py tests/test_subresearch.py -q`

### Task 4: Document the live-adapter handoff

**Files:**
- Modify: `docs/superpowers/specs/2026-09-14-pluggable-multilingual-research-loop-design.md`

**Interfaces:**
- Consumes: the verified pure orchestration interface.
- Produces: a concrete canary contract for later retrieval and provider adapters.

- [x] **Step 1: Record the corrected competition boundary and experiment shape**

State that cross-language retrieval fusion is forbidden, result depth is a
parameter, reader output is summarized into coverage, and Phase 1 follow-ups
run serially.

- [x] **Step 2: Define the paid-canary preflight without launching it**

Use already consumed cases; freeze adapter/model/prompt revisions, expected
search/reader/summary/answer calls, cache hits or misses, cost ceiling, and
private artifact destinations before execution.

- [x] **Step 3: Run final verification**

Run: `uv run pytest tests/research/test_loop.py tests/test_agentic_documents.py tests/test_subresearch.py -q`

Run: `uv run ruff check src/mast_retrieval/research/loop.py tests/research/test_loop.py`

Run: `git diff --check`
