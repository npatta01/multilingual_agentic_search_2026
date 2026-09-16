# Pluggable Multilingual Research Loop Design

## Objective

Add a small, testable orchestration seam for one MAST language-query case. The
loop must read a configurable number of ranked results, summarize evidence
coverage, run zero or more focused follow-up searches with one task per wave,
and always produce a final answer. A run
may never use another language's query, retrieval results, evidence, answer, or
decision signal.

## Existing modules to retain

`mast_retrieval.agentic_documents` remains the source of truth for evidence
obligations, exact-quote extraction, grounded relations, answer validation, and
loop-safety invariants. `mast_retrieval.subresearch` remains the source of truth
for bounded assignment and global research budgets. Retrieval and provider I/O
remain outside the pure orchestration module.

The new module does not replace the existing evidence validators. It adds only
the orchestration records needed to bind case identity, search waves, compact
reader evidence, coverage decisions, and terminal output.

## External interface

The deep module is `mast_retrieval.research.loop.AgenticResearchLoop`. Its
single public operation is:

```python
run(
    case: LanguageQueryCase,
    obligations: tuple[ResearchObligation, ...],
) -> ResearchRun
```

Construction injects four adapters and one policy:

- `SearchAdapter.search_many`: execute the current same-language search task.
- `ReaderAdapter.read_many`: extract grounded evidence from its search batch.
- `SummaryAdapter.summarize`: merge prior evidence, assess every obligation,
  and return either finalization or focused follow-up tasks.
- `AnswerAdapter.answer`: produce the terminal answer from the final evidence
  summary.
- `ResearchLoopPolicy`: set result depth and hard wave/search/document limits.

The obligations are produced once from the current same-language question.
They are immutable during the run, so a summary adapter cannot silently change
the question's required coverage.

Phase 1 keeps batch-shaped adapter methods so the interface can later admit
provider batching, but the orchestrator sends exactly one task in each wave.

## Language isolation

`LanguageQueryCase` binds `qid`, `language`, question text, and its checksum.
Every search task, search batch, reading batch, summary, and final answer carries
the same case identity. The loop rejects any adapter output whose `qid`,
`language`, or question checksum differs. Adapters receive only the current
case and its accumulated evidence; the interface has no collection of other
language cases.

Each returned search batch also carries the exact search-query checksum. This
prevents a shared cache or adapter from attaching another query's results to
the current task. Search and reader results are restored to requested task
order before evidence is summarized, keeping cache identity and summary input
deterministic. Documents inside each batch are canonicalized by rank and
document ID.

Cross-language comparisons may be performed offline for analysis, but they are
not inputs to this loop and cannot influence its stopping or follow-up policy.

## Result depth

Ten results is the default experiment setting, not an invariant. The policy
defines `initial_result_limit` and `followup_result_limit` independently, each
between 1 and 100. Each `SearchTask` freezes its result limit, and a returned
batch may not exceed it.

The reader receives complete returned documents or passages according to the
search adapter's declared representation. It extracts question-aware facts with
source provenance. The summarizer receives compact validated reader outputs,
not raw results from unrelated searches.

Documents remain transient between the search and reader adapters and are not
stored in `ResearchRun`. An evidence quotation must occur exactly in its linked
document content before it can enter the compact summary.

## Research waves

Wave zero contains exactly one untouched native-language query. After its
reader output is merged, the summarizer returns one of:

- `finalize`: coverage is sufficient or further research is not useful;
- `follow_up`: one focused search linked to at least one unresolved obligation.

Each follow-up must have a query and task ID not used earlier in the run. Phase
1 accepts at most one follow-up from each summary. A subsequent summary may
plan another wave until `max_followup_waves`, `max_total_searches`, or
`max_total_documents` is reached. Repeated queries are rejected. When a hard
limit is reached, the loop records the stop reason and still calls the answer
adapter with the best accumulated evidence.

## Evidence merge and summary

Reader outputs contain only source-grounded evidence IDs and their obligation
links. The summary adapter returns the complete accumulated summary on every
wave. Facts and source provenance are append-only; prior evidence cannot be
silently deleted or rewritten. Obligation status may advance from missing to
supported, contradicted, or unobtainable, and the summary records its reason.
Supported and contradicted assessments must cite evidence linked to that same
obligation. Follow-ups must target at least one still-unresolved obligation.

The final answer adapter receives the original same-language question, the
latest compact summary, validated evidence, and the terminal stop reason. The
submission answer remains English as required by the current MAST format.

## Configuration and caching

Every result-affecting policy field, adapter identity, model revision, prompt,
response schema, language, question checksum, search task, and accumulated
summary hash belongs in the corresponding cache identity. The orchestration
module itself performs no provider call and writes no cache; live adapters keep
using the existing cache-aside storage.

Initial experiment defaults:

```text
initial_result_limit = 10
followup_result_limit = 10
max_followup_waves = 2
max_total_searches = 5
max_total_documents = 50
```

These defaults permit one original search and up to two serial follow-up waves.
They are configurable and remain below explicit hard ceilings.

## Failure behavior

Malformed adapter output fails closed before it changes loop state. A search or
reader adapter may return a typed failure for one task; the summary sees the
failure and can retry with a different query or finalize. Partial provider
responses are never accepted. Search batches may contain fewer than the
requested number of results, but their count and reason are recorded.

## Verification

Pure tests use deterministic fake adapters to prove:

- one language case never receives another language's data;
- result depth is configurable and enforced;
- the original query is untouched and occurs exactly once;
- zero, one, and multiple serial follow-up waves work;
- repeated queries, excess results, mismatched identities, and budget overflow
  fail closed;
- final answering occurs after sufficiency or hard-budget termination.

A paid canary is a later adapter-level experiment. It begins with a few already
consumed cases and reports expected calls, cache behavior, and cost before
execution.
