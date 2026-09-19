# Thin Multi-Agent Controller Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement and deterministically test the pure multi-agent controller that can run one or several generic researchers through repeated waves and always finalize from retained compact evidence.

**Architecture:** Add one pure controller module behind injected lead, researcher, search, reader, and finalizer protocols. The controller owns only case identity, mechanical provenance, context projection, deduplication, budgets, repeated waves, usage, and terminal finalization. Real dense/BM25 retrieval, Luna/OpenRouter calls, caching, private artifact persistence, and the paid three-case canary are a second integration phase after this controller passes.

**Tech Stack:** Python 3.12, frozen dataclasses, `typing.Protocol`, pytest, existing `mast_retrieval.research.queries.SelectedQuery`.

**Spec:** `docs/superpowers/specs/2026-09-19-thin-multi-agent-controller-design.md`

## Global Constraints

- V21 remains frozen; never import `scripts/run_budgeted_subresearcher_trial.py`, `mast_retrieval.subresearch`, `mast_retrieval.agentic_documents`, semantic reducers, candidate graphs, or answer-proposal code.
- Round zero contains exactly one search whose text equals the original source-language question byte-for-byte.
- Generic researcher contexts contain assignments and compact evidence, never the complete original question, raw documents, reader transcripts, or another researcher's private history.
- Only the reader backend receives full source text. Lead and researcher backends receive immutable compact records.
- Support unlimited useful waves within configurable global limits; do not hard-code two rounds.
- The default global ceiling is 40 searches including round zero, with at most three researchers per wave.
- Reaching a ceiling or an expected interruption always transitions to finalization with retained reports.
- Host validation is mechanical: identity, provenance, exact quote containment, deduplication, limits, usage, and context boundaries. Models own semantic judgment.
- This plan performs no provider call, model load, GPU provisioning, private query read, or paid canary.

## Review Focus

- Unicode-equivalent but byte-different original queries must be rejected in round zero; test exact byte-for-byte text equality.
- A lead that continually requests work must stop at the global search ceiling and still receive all retained compact reports for finalization.
- Two workers returning the same query or quote ID must not create duplicate searches or evidence.
- Reader output with correct IDs but a quote absent from its supplied passage must fail before any researcher or lead callback.
- One-researcher and multi-researcher modes must inject the same search and reader backend instances and execute the identical round-zero path.

---

### Task 1: Compact Contracts and the Native Round-Zero Boundary

**Files:**
- Create: `src/mast_retrieval/thin_controller.py`
- Create: `tests/test_thin_controller.py`

**Interfaces:**
- Consumes: `SelectedQuery(qid: str, language: str, text: str, text_sha256: str, ...)` from `mast_retrieval.research.queries`.
- Produces: `CaseIdentity`, `ControllerLimits`, `SourcePassage`, `SearchResult`, `QuoteRecord`, `InitialReport`, `SearchBackend`, `ReaderBackend`, and `ThinResearchController.run_initial()`.

- [ ] **Step 1: Write the failing round-zero test**

Add these small fakes and the test to `tests/test_thin_controller.py`:

```python
class RecordingSearchBackend:
    def __init__(self, *, passage_text: str = "relevant evidence") -> None:
        self.passage_text = passage_text
        self.events: list[SearchEvent] = []

    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult:
        self.events.append(event)
        return SearchResult(
            event=event,
            passages=(SourcePassage("d1", "p1", self.passage_text),),
        )


class RecordingReaderBackend:
    def __init__(self, report: InitialReport) -> None:
        self.report = report
        self.seen_source_text = ""

    def read_initial(self, case: CaseIdentity, result: SearchResult) -> InitialReport:
        self.seen_source_text = "\n".join(item.text for item in result.passages)
        return self.report


def initial_report(case: CaseIdentity, *, quote: str = "relevant evidence") -> InitialReport:
    return InitialReport(
        qid=case.qid,
        case_question_sha256=case.question_sha256,
        quotes=(QuoteRecord("q1", "d1", "p1", quote, "relevant observation"),),
        summary="Compact initial evidence.",
    )


def test_round_zero_uses_exact_original_source_language_query() -> None:
    question = "  संगीतकार का जन्म कहाँ हुआ था?  "
    case = CaseIdentity.from_text(qid="hi-1", language="hindi", question=question)
    search = RecordingSearchBackend()
    reader = RecordingReaderBackend(initial_report(case))
    controller = ThinResearchController(search=search, reader=reader)

    report = controller.run_initial(case)

    assert [event.query for event in search.events] == [question]
    assert search.events[0].original_query is True
    assert search.events[0].wave_index == 0
    assert report.case_question_sha256 == case.question_sha256
```

- [ ] **Step 2: Run the test and confirm the intended failure**

Run:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
  tests/test_thin_controller.py::test_round_zero_uses_exact_original_source_language_query
```

Expected: collection fails because `mast_retrieval.thin_controller` does not exist.

- [ ] **Step 3: Implement the minimal immutable records and protocols**

In `src/mast_retrieval/thin_controller.py`, define:

```python
@dataclass(frozen=True, slots=True)
class CaseIdentity:
    qid: str
    language: str
    question: str
    question_sha256: str

    @classmethod
    def from_text(cls, *, qid: str, language: str, question: str) -> "CaseIdentity":
        return cls(
            qid=qid.strip(),
            language=language.strip(),
            question=question,
            question_sha256=hashlib.sha256(question.encode("utf-8")).hexdigest(),
        )


@dataclass(frozen=True, slots=True)
class ControllerLimits:
    max_total_searches: int = 40
    max_workers_per_wave: int = 3


@dataclass(frozen=True, slots=True)
class SourcePassage:
    document_id: str
    passage_id: str
    text: str


@dataclass(frozen=True, slots=True)
class SearchEvent:
    qid: str
    case_question_sha256: str
    search_query_sha256: str
    query: str
    worker_id: str
    wave_index: int
    original_query: bool


@dataclass(frozen=True, slots=True)
class SearchResult:
    event: SearchEvent
    passages: tuple[SourcePassage, ...]


@dataclass(frozen=True, slots=True)
class QuoteRecord:
    quote_id: str
    document_id: str
    passage_id: str
    exact_quote: str
    observation: str
    uncertainty: str = ""


@dataclass(frozen=True, slots=True)
class InitialReport:
    qid: str
    case_question_sha256: str
    quotes: tuple[QuoteRecord, ...]
    summary: str


class SearchBackend(Protocol):
    def search(self, case: CaseIdentity, event: SearchEvent) -> SearchResult: ...


class ReaderBackend(Protocol):
    def read_initial(
        self, case: CaseIdentity, result: SearchResult
    ) -> InitialReport: ...

    def read_document(
        self,
        case_identity: tuple[str, str],
        result: SearchResult,
        focused_question: str,
    ) -> tuple[QuoteRecord, ...]: ...
```

Implement `ThinResearchController.run_initial()` so it constructs one event
from `case.question`, marks it original, calls search once, validates result
identity, calls the reader, validates every quote against its source passage,
and returns the compact report.

- [ ] **Step 4: Add and pass the reader-boundary test**

Add:

```python
def test_reader_sees_source_text_but_controller_retains_only_compact_report() -> None:
    sentinel = "RAW_DOCUMENT_SENTINEL decisive birthplace is Mbem"
    case = CaseIdentity.from_text(qid="ru-10", language="russian", question="где?")
    search = RecordingSearchBackend(passage_text=sentinel)
    reader = RecordingReaderBackend(
        InitialReport(
            qid=case.qid,
            case_question_sha256=case.question_sha256,
            quotes=(QuoteRecord("q1", "d1", "p1", "birthplace is Mbem", "birthplace"),),
            summary="The quoted birthplace is Mbem.",
        )
    )
    controller = ThinResearchController(search=search, reader=reader)

    report = controller.run_initial(case)

    assert sentinel in reader.seen_source_text
    assert sentinel not in repr(report)
    assert "birthplace is Mbem" in repr(report)
```

Run the test once before adding quote projection and confirm it fails because
the raw passage has not yet been projected to the compact report. Add the
minimal projection required to pass it. Do not expose `SourcePassage` outside
the reader boundary.

- [ ] **Step 5: Run Task 1 tests**

Run:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
  tests/test_thin_controller.py -k "round_zero or reader_sees"
```

Expected: 2 passed.

- [ ] **Step 6: Commit Task 1**

```bash
git add src/mast_retrieval/thin_controller.py tests/test_thin_controller.py
git commit -m "feat: add thin controller boundaries"
```

### Task 2: Generic Researchers, Repeated Waves, and Best-Effort Finalization

**Files:**
- Modify: `src/mast_retrieval/thin_controller.py`
- Modify: `tests/test_thin_controller.py`

**Interfaces:**
- Consumes: Task 1 `CaseIdentity`, `InitialReport`, `QuoteRecord`, `SearchBackend`, and `ReaderBackend`.
- Produces: `ResearchAssignment`, `ResearchReport`, `LeadDecision`, `FinalAnswer`, `ResearcherBackend`, `LeadBackend.decide()`, `FinalizerBackend.finalize()`, `ThinRun`, and the complete `ThinResearchController.run()` wave loop.

- [ ] **Step 1: Write the failing multiple-researcher test**

Add reusable scripted fakes in the test file. `ScriptedLead` returns its
decisions in order and records only the compact initial report and researcher
reports it received. `ScriptedResearcher` records assignments, uses only the
queries configured for each assignment through `WorkerTools`, requests one
focused read for each search result, and returns a `ResearchReport` whose
accounting fields are deliberately empty so the controller must replace them.
`RecordingFinalizer` records its inputs and returns
`FinalAnswer("best available answer", (), "uncertain")`.

Use this exact controller constructor throughout the tests:

```python
ThinResearchController(
    search=search,
    reader=reader,
    lead=lead,
    researcher=researcher,
    finalizer=finalizer,
    limits=limits,
    researchers_per_wave=researchers_per_wave,
)
```

Add one `Harness` dataclass containing `case`, `controller`, `search`, `reader`,
`lead`, `researcher`, and `finalizer`. Define `make_harness()` with these
defaults: `ru-10`, language `russian`, question `где родился музыкант?`, one
source passage containing `birthplace is Mbem`, one compact initial quote,
scripted lead decisions of one research assignment followed by finalize, one
worker query, default `ControllerLimits()`, and three researchers per wave.
Keyword parameters override `lead_decisions`, `lead`, `worker_queries`,
`worker_searches`, `limits`, `search`, `reader`, `researchers_per_wave`,
`fabricated_quote`, `duplicate_quote_id`, and `raw_sentinel` for later tests.

```python
def test_lead_dispatches_multiple_generic_assignments() -> None:
    harness = make_harness(
        lead_decisions=(
            LeadDecision.research(
                assignments=(
                    ResearchAssignment("a", 1, "Find identity evidence", ()),
                    ResearchAssignment("b", 1, "Find date and location evidence", ()),
                ),
                unresolved_gaps=("identity", "date/location"),
            ),
            LeadDecision.finalize(unresolved_gaps=()),
        )
    )

    result = harness.controller.run(harness.case)

    assert harness.researcher.assignment_ids == ["a", "b"]
    assert result.waves == 1
    assert {report.assignment_id for report in result.reports} == {"a", "b"}
    assert harness.case.question not in repr(harness.researcher.received_assignments)
```

Run it and confirm failure because these records and researcher dispatch do not
exist.

- [ ] **Step 2: Add the assignment, report, decision, and final records**

Implement these shapes:

```python
@dataclass(frozen=True, slots=True)
class ResearchAssignment:
    assignment_id: str
    wave_index: int
    objective: str
    context_quotes: tuple[QuoteRecord, ...]


@dataclass(frozen=True, slots=True)
class ResearchReport:
    qid: str
    case_question_sha256: str
    assignment_id: str
    wave_index: int
    quotes: tuple[QuoteRecord, ...]
    candidates: tuple[str, ...]
    contradictions: tuple[str, ...]
    assumptions: tuple[str, ...]
    uncertainty: tuple[str, ...]
    queries_tried: tuple[str, ...]
    document_ids: tuple[str, ...]
    remaining_gap: str
    searches_used: int


@dataclass(frozen=True, slots=True)
class LeadDecision:
    action: Literal["research", "finalize"]
    assignments: tuple[ResearchAssignment, ...]
    unresolved_gaps: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FinalAnswer:
    answer: str
    citation_ids: tuple[str, ...]
    uncertainty: str


@dataclass(frozen=True, slots=True)
class ThinRun:
    qid: str
    question_sha256: str
    initial_report: InitialReport
    reports: tuple[ResearchReport, ...]
    answer: FinalAnswer
    stop_reason: str
    searches: int
    waves: int
```

Add class methods `LeadDecision.research(...)` and
`LeadDecision.finalize(...)`. Add protocols:

```python
class ResearcherBackend(Protocol):
    def research(
        self,
        case_identity: tuple[str, str],
        assignment: ResearchAssignment,
        tools: "WorkerTools",
    ) -> ResearchReport: ...


class LeadBackend(Protocol):
    def decide(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        remaining_searches: int,
    ) -> LeadDecision: ...


class FinalizerBackend(Protocol):
    def finalize(
        self,
        case: CaseIdentity,
        initial: InitialReport,
        reports: tuple[ResearchReport, ...],
        stop_reason: str,
    ) -> FinalAnswer: ...
```

The researcher receives `(qid, question_sha256)` rather than the question.
Define `WorkerTools.search(query: str, purpose: str) -> SearchResult` and
`WorkerTools.read(result: SearchResult, focused_question: str) -> tuple[QuoteRecord, ...]`.
The controller creates one tools instance per assignment so it, rather than the
researcher model, records exact queries, documents, quotes, and search counts.
After the researcher returns, replace `queries_tried`, `document_ids`, and
`searches_used` with these host-recorded values before validation. Dispatch
assignments in declared order for deterministic offline behavior; parallel
execution belongs to the live adapter phase.

- [ ] **Step 3: Write the failing repeated-wave test**

```python
def test_lead_can_open_another_wave_for_a_named_gap() -> None:
    harness = make_harness(
        lead_decisions=(
            research_decision("a", wave=1, objective="Find the candidate"),
            research_decision("b", wave=2, objective="Verify the candidate's date"),
            LeadDecision.finalize(unresolved_gaps=()),
        ),
        worker_queries={"a": ("candidate search",), "b": ("candidate date",)},
    )

    result = harness.controller.run(harness.case)

    assert [report.wave_index for report in result.reports] == [1, 2]
    assert result.waves == 2
    assert result.stop_reason == "lead_finalized"
```

Implement a `while` loop driven by `LeadDecision`. It must not impose a fixed
wave count; only configured budgets and lead finalization stop it.

- [ ] **Step 4: Write the failing ceiling/finalization test**

```python
def test_search_ceiling_still_calls_finalizer_with_best_effort_reports() -> None:
    harness = make_harness(
        limits=ControllerLimits(max_total_searches=3, max_workers_per_wave=1),
        lead=AlwaysResearchLead(),
        worker_searches=1,
    )

    result = harness.controller.run(harness.case)

    assert result.searches == 3
    assert result.stop_reason == "max_total_searches"
    assert harness.finalizer.calls == 1
    assert harness.finalizer.received_reports == result.reports
    assert result.answer.answer
```

Count the mandatory initial search as one. Before dispatching each assignment,
reserve its declared search allowance from the remaining global count. If no
assignment fits, set `max_total_searches` and finalize. Do not throw away
reports from completed assignments.

- [ ] **Step 5: Add interruption finalization**

Add a test whose researcher raises `ExpectedResearchInterruption` after one
report has completed. Assert that the controller preserves the completed
report, uses stop reason `research_interrupted`, and calls the finalizer once.
Implement only this typed expected interruption; unexpected exceptions remain
visible to the caller.

- [ ] **Step 6: Run Task 2 tests**

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
  tests/test_thin_controller.py -k "dispatches or another_wave or ceiling or interrupted"
```

Expected: 4 passed.

- [ ] **Step 7: Commit Task 2**

```bash
git add src/mast_retrieval/thin_controller.py tests/test_thin_controller.py
git commit -m "feat: add repeated research waves"
```

### Task 3: Mechanical Provenance, Deduplication, and the One-vs-Many Control

**Files:**
- Modify: `src/mast_retrieval/thin_controller.py`
- Modify: `tests/test_thin_controller.py`

**Interfaces:**
- Consumes: Task 2 complete pure controller.
- Produces: validation helpers `_validate_case_binding()`, `_validate_report_quotes()`, `_normalized_query_key()`, and configuration `researchers_per_wave` shared by both experimental arms.

- [ ] **Step 1: Add failing provenance tests**

```python
@pytest.mark.parametrize("mutation", ["qid", "question_sha256"])
def test_mismatched_case_identity_fails_closed(mutation: str) -> None:
    harness = make_harness()
    harness.researcher.mutate_report_identity = mutation

    with pytest.raises(ValueError, match="case identity"):
        harness.controller.run(harness.case)


def test_quote_not_contained_in_source_fails_closed() -> None:
    harness = make_harness(fabricated_quote="text absent from every passage")

    with pytest.raises(ValueError, match="quote.*source"):
        harness.controller.run(harness.case)
```

Run them and confirm that the current controller accepts the bad report.
Implement validation against the controller's source registry before appending
a report or exposing it to the lead.

- [ ] **Step 2: Add failing duplicate-query and duplicate-quote tests**

```python
def test_repeated_normalized_query_is_rejected() -> None:
    harness = make_harness(worker_queries={"a": ("  Same   Query ",), "b": ("same query",)})

    with pytest.raises(ValueError, match="repeated search query"):
        harness.controller.run(harness.case)


def test_duplicate_quote_id_is_rejected() -> None:
    harness = make_harness(duplicate_quote_id="quote-1")

    with pytest.raises(ValueError, match="duplicate quote ID"):
        harness.controller.run(harness.case)
```

Implement `_normalized_query_key(value)` as Unicode-preserving whitespace
collapse plus `casefold()`. Maintain run-scoped query and quote-ID sets. Exact
round-zero equality remains byte-for-byte and does not use this normalization.

- [ ] **Step 3: Add the one-vs-many control test**

```python
def test_single_and_multi_modes_share_identical_backends_and_initial_path() -> None:
    search = RecordingSearchBackend()
    reader = RecordingReaderBackend(initial_report_for("q1"))
    single = make_harness(search=search, reader=reader, researchers_per_wave=1)
    multi = make_harness(search=search, reader=reader, researchers_per_wave=3)

    single_result = single.controller.run(single.case)
    multi_result = multi.controller.run(multi.case)

    assert single.controller.search is multi.controller.search is search
    assert single.controller.reader is multi.controller.reader is reader
    assert search.events[0].query == search.events[len(single.search_events)].query
    assert single_result.initial_report == multi_result.initial_report
```

Expose only `researchers_per_wave` as the arm difference. Clamp lead assignments
to that count while preserving their order. Do not add a separate single-agent
controller.

- [ ] **Step 4: Run Task 3 tests and focused regressions**

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
  tests/test_thin_controller.py tests/research/test_loop.py \
  tests/test_subresearcher_architecture_smoke.py
```

Expected: all selected tests pass.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/mast_retrieval/thin_controller.py tests/test_thin_controller.py
git commit -m "test: enforce thin controller provenance"
```

### Task 4: Sanitized Result Projection and Full Offline Gate

**Files:**
- Modify: `src/mast_retrieval/thin_controller.py`
- Modify: `tests/test_thin_controller.py`
- Modify: `experiment.md`

**Interfaces:**
- Consumes: Task 3 `ThinRun`.
- Produces: `sanitized_run_record(run: ThinRun) -> dict[str, object]`, containing hashes, IDs, counts, stop reason, and no raw query, passage, document, provider response, or transcript text.

- [ ] **Step 1: Write the failing sanitization test**

```python
def test_sanitized_run_record_contains_identity_and_usage_but_no_raw_text() -> None:
    harness = make_harness(raw_sentinel="PRIVATE_RAW_SENTINEL")
    run = harness.controller.run(harness.case)

    record = sanitized_run_record(run)
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True)

    assert record["qid"] == harness.case.qid
    assert record["question_sha256"] == harness.case.question_sha256
    assert record["searches"] == run.searches
    assert record["stop_reason"] == run.stop_reason
    assert "PRIVATE_RAW_SENTINEL" not in encoded
    assert harness.case.question not in encoded
```

Run it and confirm failure because `sanitized_run_record` is absent.

- [ ] **Step 2: Implement the sanitized projection**

Return only:

```python
{
    "schema": "mast-thin-controller-run-v1",
    "qid": run.qid,
    "question_sha256": run.question_sha256,
    "assignment_ids": [report.assignment_id for report in run.reports],
    "quote_ids": [quote.quote_id for report in run.reports for quote in report.quotes],
    "document_ids": sorted(
        {docid for report in run.reports for docid in report.document_ids}
    ),
    "searches": run.searches,
    "waves": run.waves,
    "stop_reason": run.stop_reason,
    "answer_citation_ids": list(run.answer.citation_ids),
}
```

Do not serialize report prose, queries, quotes, candidate text, raw documents,
provider responses, or final answer text.

- [ ] **Step 3: Record the implementation decision**

Append one short entry to `experiment.md` stating that the thin controller is
an offline experimental arm, V21 remains frozen, and no retrieval/model quality
claim or paid run has occurred. Link the spec, plan, and focused test file.

- [ ] **Step 4: Run the focused offline gate**

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider \
  tests/test_thin_controller.py \
  tests/research/test_loop.py \
  tests/research/test_raw_retrieval.py \
  tests/test_question_aware_reader.py \
  tests/test_artifact_store.py \
  tests/test_llm_cache.py \
  tests/test_subresearcher_architecture_smoke.py
```

Expected: all selected tests pass with no unexpected warnings.

- [ ] **Step 5: Run static checks on changed Python files**

```bash
uv run --frozen ruff check \
  src/mast_retrieval/thin_controller.py tests/test_thin_controller.py
uv run --frozen mypy src/mast_retrieval/thin_controller.py
git diff --check
```

Expected: all commands exit zero.

- [ ] **Step 6: Run the full regression suite once**

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider
```

Expected: the full suite passes. Record any pre-existing or environment-only
failure by exact test name rather than claiming a green suite.

- [ ] **Step 7: Commit Task 4**

```bash
git add src/mast_retrieval/thin_controller.py tests/test_thin_controller.py experiment.md
git commit -m "docs: record thin controller offline gate"
```

## Phase Boundary

Stop after the full offline gate and independent whole-change review. Report
the controller behavior, line count, verification evidence, and any rulings.

The next plan, created only after this phase passes, connects the pure
protocols to:

- a public OpenRouter transport extracted from `research.runner._openrouter`;
- content-addressed researcher, lead, reader, and finalizer caches;
- a dense-plus-passage-BM25 retrieval adapter over canonical passage IDs;
- `generate_cached_reader()` for isolated Luna reads;
- private Hugging Face/local artifacts and reproducible configuration; and
- the authorized three-case engineering canary followed by the twelve-case
  one-versus-many comparison if the canary passes.

No live work may import V21 semantic state or treat the offline controller gate
as an accuracy result.
