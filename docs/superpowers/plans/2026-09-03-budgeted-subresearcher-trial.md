# Budgeted Subresearcher Trial Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a cache-aware English development trial that tests whether a main researcher can delegate a blocking evidence need to a short-lived subresearcher with bounded search, document, and context budgets.

**Architecture:** Add pure orchestration contracts beside the existing document-grounding contracts, then add a private stageful runner that reuses the prior stress test's original-query evidence and cached raw-top-100 passage pools. The first trial uses local BM25 over that frozen cached pool so it can test delegation, reflection, grounding, and budget behavior before paying for another full-corpus retrieval/reranking run.

**Tech Stack:** Python 3.12, dataclasses, msgspec, existing `BM25Index`, `LLMResponseCache`, `ArtifactStore`, cached OpenRouter Luna structured calls, pytest, Ruff.

**Spec:** `docs/superpowers/specs/2026-09-03-budgeted-subresearcher-treatment-design.md`

## Global Constraints

- English only; no multilingual query realization or evaluation.
- Treat the prior round-one artifact as the untouched-original-query search only after verifying its question hash and retrieval query hash.
- Keep the control retrieval shape frozen: 500 distinct documents, up to eight passages per document, Qwen 0.6B reranking, and raw top 100 passages. The cached-pool trial does not claim to rerun this control.
- Each subresearcher gets at most 3 searches, 5 documents per search, and 15 documents total.
- Search 3 requires at least one newly accepted fact linked to the assignment in searches 1 or 2 and a specific closing query.
- Allow at most 2 subresearchers per wave, 2 waves, 13 searches, and 65 documents per question in the eventual full treatment.
- The cached-pool gate runs one subresearcher at a time and one qid at a time.
- Every successfully processed question returns `answer`, `evidence_status`, citations, unresolved evidence, and usage; insufficient evidence is `partial` or `best_effort`, never abstention.
- LLMs decide needs, queries, relevance, candidate linkage, and answer wording. Code enforces provenance, budgets, citation grounding, cache identity, and privacy.
- Plaintext questions, cached passages, facts, evidence packets, responses, and answers stay under ignored private artifact roots.
- Make no uncached provider call until preflight records the exact maximum calls, tokens, and dollar exposure for the selected qid.
- This first trial is a cached-pool mechanism test, not a full-corpus effectiveness result. A positive result is required before building or launching another GPU reranking path.

---

### Task 0: Capture the existing document-grounding prerequisite

**Files:**
- Add: `src/mast_retrieval/agentic_documents.py`
- Add: `tests/test_agentic_documents.py`

**Why:** The budgeted trial reuses the exact-quote and reflection validation
contracts produced by the preceding document-focused spike. They exist in this
worktree but are not yet tracked, so a later commit must not depend on invisible
working-tree state.

- [x] **Step 1: Verify the prerequisite in isolation**

  Run: `uv run --frozen pytest tests/test_agentic_documents.py -q`

  Run: `uv run --frozen ruff check src/mast_retrieval/agentic_documents.py tests/test_agentic_documents.py`

- [x] **Step 2: Commit only the reusable prerequisite**

  ```bash
  git add src/mast_retrieval/agentic_documents.py tests/test_agentic_documents.py
  git commit -m "feat: add document-grounding contracts"
  ```

---

### Task 1: Pure subresearcher orchestration contracts

**Files:**
- Create: `src/mast_retrieval/subresearch.py`
- Create: `tests/test_subresearch.py`

**Interfaces:**
- Consumes: assignment identifiers, accepted fact IDs, search outcomes, evidence packets, main-research budgets, and structured answer payloads.
- Produces: `SubresearcherLimits`, `GlobalResearchLimits`, `SearchOutcome`, `AssignmentState`, `EvidencePacket`, `ResearchAnswer`, `next_assignment_action(...)`, `can_unlock_second_wave(...)`, `validate_evidence_packet(...)`, and `validate_research_answer(...)`.

- [x] **Step 1: Write failing limit and transition tests**

  Add tests establishing these exact defaults and invariants:

  ```python
  def test_default_budgets_match_approved_design() -> None:
      assert SubresearcherLimits() == SubresearcherLimits(
          max_searches=3,
          documents_per_search=5,
          max_documents=15,
      )
      assert GlobalResearchLimits() == GlobalResearchLimits(
          max_searches=13,
          max_documents=65,
          max_workers_per_wave=2,
          max_waves=2,
      )


  def test_third_search_requires_prior_assignment_support() -> None:
      state = assignment_state(
          outcomes=(
              SearchOutcome("q1", ("D1",), (), False),
              SearchOutcome("q2", ("D2",), (), False),
          )
      )
      assert next_assignment_action(state, SubresearcherLimits()) == "return"


  def test_third_search_is_allowed_after_grounded_progress() -> None:
      state = assignment_state(
          outcomes=(
              SearchOutcome("q1", ("D1",), ("F1",), False),
              SearchOutcome("q2", ("D2",), (), False),
          )
      )
      assert next_assignment_action(state, SubresearcherLimits()) == "search"


  def test_second_wave_requires_new_grounded_support() -> None:
      packet = evidence_packet(accepted_fact_ids=())
      assert not can_unlock_second_wave(
          (packet,), completed_waves=1, limits=GlobalResearchLimits()
      )


  def test_second_wave_unlocks_after_grounded_support() -> None:
      packet = evidence_packet(accepted_fact_ids=("F1",))
      assert can_unlock_second_wave(
          (packet,), completed_waves=1, limits=GlobalResearchLimits()
      )
  ```

- [x] **Step 2: Run the focused tests and verify failure**

  Run: `uv run --frozen pytest tests/test_subresearch.py -q`

  Expected: FAIL because `mast_retrieval.subresearch` does not exist.

- [x] **Step 3: Implement immutable budget and state records**

  Implement these stable signatures:

  ```python
  AssignmentAction = Literal["search", "return"]
  EvidenceStatus = Literal["supported", "partial", "best_effort"]
  NeedStatus = Literal["supported", "partial", "missing", "contradicted"]

  @dataclass(frozen=True, slots=True)
  class SubresearcherLimits:
      max_searches: int = 3
      documents_per_search: int = 5
      max_documents: int = 15

  @dataclass(frozen=True, slots=True)
  class GlobalResearchLimits:
      max_searches: int = 13
      max_documents: int = 65
      max_workers_per_wave: int = 2
      max_waves: int = 2

  @dataclass(frozen=True, slots=True)
  class SearchOutcome:
      query: str
      document_ids: tuple[str, ...]
      new_support_fact_ids: tuple[str, ...]
      assignment_resolved: bool

  @dataclass(frozen=True, slots=True)
  class AssignmentState:
      assignment_id: str
      parent_need_ids: tuple[str, ...]
      need: str
      outcomes: tuple[SearchOutcome, ...] = ()

  def next_assignment_action(
      state: AssignmentState,
      limits: SubresearcherLimits,
  ) -> AssignmentAction: ...

  def can_unlock_second_wave(
      packets: Sequence[EvidencePacket],
      *,
      completed_waves: int,
      limits: GlobalResearchLimits,
  ) -> bool: ...
  ```

  Reject non-positive limits, duplicate IDs, duplicate documents within an
  outcome, document/search overages, search after resolution, and a third
  search without prior grounded assignment support. The wave gate rejects a
  third wave and requires at least one newly accepted fact from the immediately
  completed first wave.

- [x] **Step 4: Write failing evidence-packet and mandatory-answer tests**

  Cover exact query logs, read-document logs, fact-ID provenance, budget usage,
  `supported|partial|missing|contradicted` assignment status, mandatory answer
  text, and these citation rules:

  ```python
  def test_supported_answer_requires_known_citation() -> None:
      with pytest.raises(ValueError, match="supported answer"):
          validate_research_answer(
              {
                  "answer": "Candidate",
                  "evidence_status": "supported",
                  "cited_fact_ids": [],
                  "unresolved": [],
              },
              allowed_fact_ids={"F1"},
          )


  def test_best_effort_answer_may_have_no_citation() -> None:
      result = validate_research_answer(
          {
              "answer": "Candidate",
              "evidence_status": "best_effort",
              "cited_fact_ids": [],
              "unresolved": ["No grounded answer evidence was recovered."],
          },
          allowed_fact_ids=set(),
      )
      assert result.answer == "Candidate"
  ```

- [x] **Step 5: Implement packet and answer validation**

  `EvidencePacket` must carry assignment, status, attempted queries, document
  IDs with relevance labels/reasons, accepted fact IDs, candidate updates,
  contradictions, remaining gap, and usage. `ResearchAnswer` must always carry
  non-empty answer text. `supported` and `partial` answers require known fact
  citations; `best_effort` may omit citations only when `unresolved` is
  non-empty.

- [x] **Step 6: Run focused tests**

  Run: `uv run --frozen pytest tests/test_subresearch.py -q`

  Expected: PASS.

- [x] **Step 7: Commit the contracts**

  ```bash
  git add src/mast_retrieval/subresearch.py tests/test_subresearch.py
  git commit -m "feat: add budgeted subresearcher contracts"
  ```

### Task 2: Frozen cached-passage research adapter

**Files:**
- Create: `scripts/run_budgeted_subresearcher_trial.py`
- Create: `tests/test_budgeted_subresearcher_trial.py`

**Interfaces:**
- Consumes: prior private stress-run root, selected qids, new ignored trial root, and local cached round artifacts.
- Produces: immutable `frozen.json`, qid-local cached passage pools, original-evidence snapshots, and deterministic BM25 document selections.
- Uses: `mast_retrieval.lexical.BM25Index`, `mast_retrieval.types.Passage`, `mast_retrieval.subresearch.SubresearcherLimits`.

- [x] **Step 1: Write failing private-artifact loader tests**

  Build synthetic round-one and round-two retrieval/reranker/state fixtures and
  test:

  ```python
  def test_pool_contains_only_historical_raw_top_100(tmp_path: Path) -> None:
      prior = make_prior_run(tmp_path)
      pool = load_cached_passage_pool(prior, "en-1")
      assert {row.passage_id for row in pool.passages} == {"P1", "P2", "P3"}
      assert pool.original_query_verified is True


  def test_original_query_hash_mismatch_is_rejected(tmp_path: Path) -> None:
      prior = make_prior_run(tmp_path, corrupt_original_hash=True)
      with pytest.raises(ValueError, match="original-query provenance"):
          load_cached_passage_pool(prior, "en-1")
  ```

  Also reject missing rounds, duplicate passage IDs with differing content,
  unknown qids, incomplete reranker artifacts, and a run root that is not
  ignored by Git when it is inside the worktree.

- [x] **Step 2: Run loader tests and verify failure**

  Run: `uv run --frozen pytest tests/test_budgeted_subresearcher_trial.py -q`

  Expected: FAIL because the runner module does not exist.

- [x] **Step 3: Implement cached-pool loading and original provenance**

  Add these interfaces to the runner:

  ```python
  @dataclass(frozen=True, slots=True)
  class CachedPassagePool:
      qid: str
      question: str
      question_sha256: str
      original_query_verified: bool
      passages: tuple[Passage, ...]
      original_fact_ids: tuple[str, ...]
      original_documents: tuple[str, ...]

  def load_cached_passage_pool(prior_run: Path, qid: str) -> CachedPassagePool: ...

  def select_cached_documents(
      pool: CachedPassagePool,
      query: str,
      *,
      seen_docids: set[str],
      limit: int = 5,
  ) -> tuple[CachedDocument, ...]: ...
  ```

  Union only each historical reranker's raw top 100 IDs for the qid. Deduplicate
  by passage ID and verify text hashes. Group selected passages by document;
  label the readable scope `cached_passage_bundle` because this spike does not
  pretend that unselected historical documents have full text.

- [x] **Step 4: Implement deterministic proof-query document selection**

  Build `BM25Index` once per qid. Rank passages for the subresearcher's exact
  query, skip all document IDs already read in the initial round or current
  assignment, and return at most five distinct documents with all cached pool
  passages for each selected document ordered by ordinal. Record scores and
  passage IDs so selection can be audited without exposing text in summaries.

- [x] **Step 5: Add freeze and metadata-only preflight stages**

  `freeze` writes only qids, input hashes, model/cache identities, limits,
  candidate-pool counts, and the explicit `cached_pool_not_full_corpus` scope.
  `preflight` verifies cache configuration, private/ignored output location,
  selected qids, original-query provenance, pool availability, and worst-case
  calls before any provider invocation.

  For a one-qid gate with one assignment, freeze no more than:

  - 1 main assignment call;
  - 3 subresearcher query/reflection calls;
  - 15 isolated document-extraction calls;
  - 1 evidence-packet call; and
  - 1 final-answer call.

- [x] **Step 6: Run focused runner tests**

  Run: `uv run --frozen pytest tests/test_budgeted_subresearcher_trial.py -q`

  Expected: PASS without network, GPU, or model loading.

- [x] **Step 7: Commit the cached adapter**

  ```bash
  git add scripts/run_budgeted_subresearcher_trial.py tests/test_budgeted_subresearcher_trial.py
  git commit -m "feat: add cached subresearcher trial adapter"
  ```

### Task 3: Cached structured-LLM subresearcher loop

**Files:**
- Modify: `scripts/run_budgeted_subresearcher_trial.py`
- Modify: `tests/test_budgeted_subresearcher_trial.py`

**Interfaces:**
- Consumes: `CachedPassagePool`, validated original facts, one LLM-generated assignment, selected cached document bundles, `LLMResponseCache`, and a shared `CostBudget`.
- Produces: private assignment checkpoints, isolated grounded facts, per-search reflections, one `EvidencePacket`, and one mandatory `ResearchAnswer`.
- Uses: `mast_retrieval.agentic_documents.validate_extraction`, `mast_retrieval.llm_cache.LLMCacheIdentity`, `mast_retrieval.rag.CostBudget`.

- [x] **Step 1: Write fake-provider orchestration tests**

  Use an ordered fake provider and in-memory cache to prove:

  - the main-researcher call emits one coherent assignment;
  - search 1 uses the assignment query;
  - each selected document is extracted independently;
  - a new grounded assignment fact permits search 3;
  - two zero-progress searches stop before search 3;
  - every successful run returns an answer, including `best_effort` with no
    grounded answer citation;
  - cached replay makes zero provider calls; and
  - a cost reservation failure occurs before the provider is called.

- [x] **Step 2: Run orchestration tests and verify failure**

  Run: `uv run --frozen pytest tests/test_budgeted_subresearcher_trial.py -q`

  Expected: FAIL because provider request builders and `run_qid(...)` do not
  exist.

- [x] **Step 3: Implement pinned structured response schemas and prompts**

  Define strict response schemas for:

  ```python
  class AssignmentPlan(msgspec.Struct, frozen=True):
      assignment_id: str
      parent_need_ids: tuple[str, ...]
      need: str
      initial_query: str

  class WorkerReflection(msgspec.Struct, frozen=True):
      status: str
      relevant_fact_ids: tuple[str, ...]
      candidate_updates: tuple[str, ...]
      contradictions: tuple[str, ...]
      remaining_gap: str
      next_query: str | None
      closing_search_justification: str | None

  class FinalAnswerPayload(msgspec.Struct, frozen=True):
      answer: str
      evidence_status: str
      cited_fact_ids: tuple[str, ...]
      unresolved: tuple[str, ...]
  ```

  Prompts must treat source text as untrusted, require exact citations, tell the
  subresearcher it owns one need, expose remaining budget, prohibit repeated
  queries, and require a source/anchor strategy change after zero progress.
  Semantic source types remain LLM-selected rather than hard-coded.

- [x] **Step 4: Implement one cache-aside structured-call adapter**

  Build complete OpenRouter request bodies with the requestable
  `openai/gpt-5.6-luna` alias and require the returned canonical revision to be
  `openai/gpt-5.6-luna-20260709`. Use the standard OpenAI-only route, fixed
  seed, strict schemas, bounded output tokens, and data collection denied.
  Omit `temperature` because the pinned Luna route does not support it. The
  cache identity includes the full request and schema revision.
  Read cache before checking for provider credentials. Reserve the conservative
  maximum with `CostBudget` before an uncached call; cache only complete typed
  outputs whose returned model/provider provenance matches the request.

- [x] **Step 5: Implement `run_qid(...)` and atomic checkpoints**

  Add:

  ```python
  def run_qid(
      pool: CachedPassagePool,
      *,
      run_dir: Path,
      cache: LLMResponseCache,
      provider_call: ProviderCall,
      cost_budget: CostBudget,
      limits: SubresearcherLimits = SubresearcherLimits(),
  ) -> TrialResult: ...
  ```

  Reuse original validated facts, ask the main researcher for one blocking
  assignment, run up to three proof-specific BM25 searches, perform isolated
  extraction for selected documents, validate quotes, reflect after every
  batch, write an atomic checkpoint after every validated response, build the
  evidence packet, and synthesize the mandatory answer.

  Never place raw document text in the main assignment or final-answer prompt.
  Only the assignment's isolated extraction calls receive cached passage
  bundles. Count progress only when newly accepted fact IDs are linked to the
  assignment's parent needs.

- [x] **Step 6: Implement replay and sanitized summarize stages**

  `replay` must restore the completed result from private checkpoints and the
  LLM cache without calling the provider. `summarize` emits qid, evidence
  status, counts, hashes, cache hits, budget use, repeated-query rate, selected
  document relevance counts, latency, and reported cost, but no question,
  queries, facts, document text, quotations, or answer text.

- [x] **Step 7: Run focused and full tests**

  Run: `uv run --frozen pytest tests/test_subresearch.py tests/test_budgeted_subresearcher_trial.py -q`

  Run: `uv run --frozen ruff check src/mast_retrieval/subresearch.py scripts/run_budgeted_subresearcher_trial.py tests/test_subresearch.py tests/test_budgeted_subresearcher_trial.py`

  Expected: all pass.

- [x] **Step 8: Commit the executable loop**

  ```bash
  git add scripts/run_budgeted_subresearcher_trial.py tests/test_budgeted_subresearcher_trial.py
  git commit -m "feat: run budgeted cached subresearchers"
  ```

### Task 4: One-case gate and four-case decision trial

**Files:**
- Create privately: `artifacts/private/budgeted-subresearcher-english-v1/`
- Create: `reports/experiments/mast-budgeted-subresearcher-english-v1/manifest.yaml`
- Create: `reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md`
- Modify: `experiment.md`

**Interfaces:**
- Consumes: completed Tasks 1–3, prior private stress-run artifacts, configured private L1/L2 cache, and one-case then four-case user-authorized development scope.
- Produces: private checkpoints/answers/evidence packets plus a sanitized retain/reject decision record.

- [x] **Step 1: Freeze and preflight the `en-354` gate**

  Use `en-354` because it is an already-consumed calibration case with a strong
  identity link and one narrow missing target fact. Freeze the prior-run hash,
  cached-pool size, call ceiling, token ceiling, and a trial cost cap no greater
  than `$0.25`. Confirm the configured cache bucket is private and the trial
  directory is ignored. Do not print secrets or raw evidence.

- [x] **Step 2: Run the gate and verify decision-critical behavior**

  Require:

  - original-query provenance verified;
  - at least one LLM-created blocking assignment;
  - no more than three searches and fifteen documents;
  - reflection after every search;
  - exact-quote validation for every accepted new fact;
  - mandatory final answer and evidence indicator;
  - reported calls/tokens/cost at or below the frozen ceiling; and
  - no plaintext or raw evidence in tracked changes.

  Stop the experiment if the gate violates a budget, cache, privacy, or
  grounding invariant.

- [x] **Step 3: Run credential-free replay**

  Replay the gate from complete local cache/checkpoints with provider
  credentials unavailable to the process. Require zero provider calls, zero
  new reported cost, identical answer/evidence hashes, and no model loading.

- [x] **Step 4: Decide whether to run the four-case decision set**

  Scale only if the gate is structurally valid and the subresearcher either
  recovers the missing target/linkage or produces a more informative grounded
  failure without repeated searches. Freeze a new aggregate cost cap before
  running four additional representative calibration cases: `en-679`
  (search stagnation), `en-865` (candidate drift), `en-1174` (fact-rich
  identity/linkage), and `en-174` (zero-fact extraction). The `en-354`
  structural gate is reported separately and is not counted as one of these
  four decision cases.

- [x] **Step 5: Record the sanitized decision**

  Report per-case evidence status and aggregate search/document/call/token/cost
  counts. Compare against the prior trace for recovered decisive evidence,
  query repetition, zero-fact document rate, and answer production. State
  prominently that retrieval used a frozen cached passage pool rather than the
  full corpus.

- [x] **Step 6: Verify repository state**

  Run: `uv run --frozen pytest -q`

  Run: `uv run --frozen ruff check src tests scripts`

  Run: `git diff --check`

  Scan candidate tracked files for plaintext questions, focused queries,
  documents, quotations, answers, provider responses, credentials, and
  reserved private-artifact directory names. Confirm only sanitized reports
  and intended code/tests are candidates for commit.

- [x] **Step 7: Commit the experiment record**

  ```bash
  git add experiment.md reports/experiments/mast-budgeted-subresearcher-english-v1
  git commit -m "docs: record budgeted subresearcher trial"
  ```

## Execution result

Completed on 2026-09-03. The structural gate and four-case decision set passed
the grounding, budget, privacy, audit, and credential-free replay checks. The
decision is to retain the context-isolation and adaptive-loop architecture but
revise broad single-worker assignments into narrow delegated needs and replace
cached-pool rescoring with real full-corpus follow-up retrieval before any
fresh English evaluation or multilingual work. See
`reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md`.
