# V22 Thin Evidence Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Repair the generic evidence, candidate comparison, stopping, finalization, document isolation, and L2 latency failures exposed by the five-case thin-controller run.

**Architecture:** Extend the existing thin contracts with fact-group provenance and cited candidate assessments. Keep semantic judgments in Luna while the host validates references and stop/output contracts. Add one-document reader calls and a durable deferred L2 publication path without changing synchronous artifact writes.

**Tech Stack:** Python 3.13, frozen dataclasses, msgspec, pytest, existing RunPod serverless and Hugging Face adapters.

**Spec:** `docs/superpowers/specs/2026-09-21-v22-thin-evidence-repair-design.md`

## Global Constraints

- First retrieval remains the byte-identical native question.
- No language-, entity-, journal-, soundtrack-, book-, institution-, or grant-specific rules.
- No provider, GPU, deployment, or other paid call during implementation verification.
- Preserve existing synchronous cache API for durability-sensitive callers.
- Finalization remains best effort under every typed stop reason.

## Review Focus

- Multiple spans supporting one fact remain grouped across all prompt projections.
- A quote about a related candidate cannot support the selected candidate without an explicit cited comparison.
- A lead cannot label a conflicted or incomplete candidate `supported`.
- Schema-valid output cannot declare a non-English language.
- Deferred remote publication cannot lose the complete local artifact when upload fails or the process exits.

---

### Task 1: Coherent evidence and candidate-assessment contracts

**Files:**
- Modify: `src/mast_retrieval/thin_controller.py`
- Modify: `src/mast_retrieval/thin_live.py`
- Modify: `tests/test_thin_live.py`
- Modify: `tests/test_thin_controller.py`

**Interfaces:**
- Extend `QuoteRecord` with `fact_id` and `section_context` defaults.
- Add `CandidateAssessment` with candidate, support/conflict quote IDs, missing links, and rationale.
- Extend `ResearchReport` with `candidate_assessments` while retaining legacy summary fields during migration.

- [ ] Write failing tests for grouped multi-span facts, full provenance projection, and candidate references.
- [ ] Run the focused tests and confirm failure because the new fields and projection do not exist.
- [ ] Implement the contracts, reader conversion, unresolved-need summary, and lossless prompt projection.
- [ ] Run focused controller/live tests until green.

### Task 2: Explainable lead stopping and English finalization

**Files:**
- Modify: `src/mast_retrieval/thin_live.py`
- Modify: `tests/test_thin_live.py`

**Interfaces:**
- Extend `_LeadPayload` with selected candidate, evidence references, comparison rationale, and typed stop basis.
- Extend `_FinalPayload` with `language: Literal["en"]`.

- [ ] Write failing tests proving conflicted/incomplete supported stops recover, best-effort gaps may stop, unknown references recover, assessments reach the finalizer, and non-English declarations repair.
- [ ] Run each new test and confirm the intended failure.
- [ ] Implement minimal validation and prompt/schema changes without semantic task rules.
- [ ] Run the focused live-adapter tests until green.

### Task 3: One-document isolated serverless reads

**Files:**
- Modify: `src/mast_retrieval/thin_serverless.py`
- Modify: `tests/test_thin_serverless.py`

**Interfaces:**
- `ServerlessDocumentReaderBackend.read_document` invokes its delegate once per selected document and merges validated `ReadEvidence`.

- [ ] Write a failing two-document test that asserts two separate delegate calls with one full document each.
- [ ] Confirm the current batched call fails the test.
- [ ] Implement per-document invocation and evidence merge.
- [ ] Run serverless and controller tests until green.

### Task 4: Durable deferred L2 publication

**Files:**
- Modify: `src/mast_retrieval/artifact_store.py`
- Modify: `src/mast_retrieval/llm_cache.py`
- Modify: `src/mast_retrieval/thin_live.py`
- Modify: `src/mast_retrieval/question_aware_reader.py`
- Modify: `tests/test_artifact_store.py`
- Modify: `tests/test_llm_cache.py`

**Interfaces:**
- Add `ArtifactStore.write_deferred(object_key, payload) -> None` and `flush_pending() -> bool`.
- Add `LLMResponseCache.write_deferred(...) -> None`, falling back to synchronous `write` for compatible test stores.

- [ ] Write failing tests for immediate L1/pending creation, successful drain, failure retention, and typed-cache serialization.
- [ ] Confirm failure because deferred APIs do not exist.
- [ ] Implement a single daemon queue, atomic pending markers, drain/retry behavior, and thin/reader call-site use.
- [ ] Run artifact, LLM cache, reader, and thin tests until green.

### Task 5: Offline regression gate and records

**Files:**
- Modify: `experiment.md`
- Create: `reports/experiments/2026-09-21-v22-thin-evidence-repair.md`

- [ ] Run focused tests for Tasks 1–4.
- [ ] Run the complete offline pytest suite, Ruff, and `git diff --check`.
- [ ] Record exact commands, counts, failures if any, and the retain/reject decision without raw questions or provider responses.
- [ ] Inspect the final diff for unrelated changes and secrets. Do not run or deploy externally.
