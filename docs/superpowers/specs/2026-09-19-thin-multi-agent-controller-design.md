# Thin Multi-Agent Research Controller

Date: 2026-09-19  
Status: proposed implementation design

## Objective

Build a small experimental controller that tests whether several isolated,
generic Luna researchers recover better evidence than one researcher. Freeze
V21 as a historical reference. Do not reuse its semantic requirement state,
candidate dispositions, reducers, proposal compiler, or grounding audit.

The experiment succeeds only if it can run the same retrieval and reading
backend with either one or several researchers while preserving the exact
native first query, source provenance, clean context boundaries, repeated
research waves, and a best-effort final answer.

## Chosen approach

Use a lead-and-workers controller as a separate experimental path.

- A stronger lead decides what focused research is needed and whether another
  wave would help.
- Generic Luna researchers receive narrowly scoped assignments. They keep
  their search history private and may perform several searches.
- An isolated Luna reader alone sees full document text or document windows.
- Researchers return compact reports with quotes, sources, candidates,
  contradictions, assumptions, uncertainty, searches tried, and remaining
  gaps.
- The lead sees the original question and compact reports. It never sees raw
  documents, search-result histories, or researcher reasoning transcripts.
- Host code validates mechanical facts. Models judge semantic support.

A single-researcher mode uses the same controller and serves as the comparison
control. Continuing V21 is rejected because repeated state-machine repairs did
not demonstrate better evidence discovery. A separate single-agent ReAct
implementation is unnecessary because one-researcher mode supplies the needed
control without another code path.

## Data flow

```text
exact source-language question
        |
        v
host executes mandatory initial hybrid search
        |
        v
isolated reader extracts compact quote-backed observations
        |
        v
lead receives question + compact initial report
        |
        v
lead creates 1..N query-specific researcher assignments
        |
        v
researchers privately search, inspect snippets, and request document reads
        |
        v
isolated reader returns compact quotations and observations
        |
        v
researchers submit compact reports
        |
        v
lead finalizes or creates another focused wave
        |
        v
final answer with citations, assumptions, and uncertainty
```

Round zero always executes the original question byte-for-byte in its source
language. It is the only query in that round. Later searches are new focused
investigations and may use any language when grounded clues justify them; they
must never be presented as translations of the original question.

## Retrieval

The target experiment uses the existing dense and passage-level BM25 lanes over
the same canonical passage IDs, followed by deterministic rank fusion and the
existing reranker boundary. Both one-researcher and multi-researcher arms use
the identical retrieval adapter and limits, so the comparison measures
delegation rather than retrieval.

The retrieval backend retains a deep candidate pool. Each search response gives
the requesting researcher only a manageable shortlist of unseen snippets. Five
snippets is a per-search presentation limit, not a lifetime evidence limit.

If the live hybrid adapter is not ready when the controller is first tested,
the deterministic offline controller tests may use a synthetic adapter. A paid
comparison must use one frozen retrieval configuration in both arms.

## Agent contexts

### Lead

The lead receives:

- the original question, language, and case identity;
- a compact initial evidence report;
- the current compact report from each completed researcher assignment;
- aggregate searches, reads, provider calls, tokens, and remaining limits; and
- the stop reason when a ceiling or expected provider interruption occurs.

The lead does not receive raw passages, full documents, researcher scratchpads,
reader transcripts, or complete search histories.

### Focused researcher

A researcher receives:

- one assignment objective written by the lead;
- relevant compact observations and candidate hints chosen for that assignment;
- previous queries for that assignment, to prevent repetition;
- local search and document-read limits; and
- the report format.

The complete original question is not copied into researcher contexts. The lead
must make each assignment self-contained. Researchers are generic and have no
fixed entity, date, location, or hypothesis roles.

### Isolated reader

The reader receives one selected document or bounded window plus the focused
question supplied by the researcher. It returns only exact quotations,
document/passage identifiers, short observations, and explicit uncertainty.
It keeps no conversational state. Full document text and its transcript do not
enter researcher or lead contexts.

## Compact records

The controller keeps two small record types.

`ResearchAssignment` contains an assignment ID, wave index, objective,
relevant compact context, and local limits.

`ResearchReport` contains:

- assignment and case identity;
- candidate values or hypotheses;
- exact quote records with document and passage IDs;
- short observations linked to quote IDs;
- contradictions and alternative candidates;
- assumptions and uncertainty;
- queries tried and documents requested;
- the remaining gap; and
- usage.

Reports are append-only artifacts for auditing. The lead prompt receives a
bounded current view rather than the entire historical sequence. Host code
records queries, document IDs, and usage from actual tool calls instead of
trusting model-reported accounting.

The records do not contain requirements, acceptance conditions, support
states, candidate dispositions, fact graphs, answer proposals, or semantic
normalization operations.

## Research waves and stopping

The design supports as many waves as remain useful within the global search
ceiling. It does not hard-code exactly two rounds.

After each wave, the lead chooses one of:

1. finalize from current reports;
2. open another discovery wave for named unresolved gaps; or
3. open a verification wave that challenges a leading candidate or uncertain
   inference.

Every new assignment must name a concrete gap and a plausible way that another
search or read could close it. The host rejects repeated normalized queries.
A direction stops after repeated zero-yield attempts, while unrelated gaps may
still receive assignments.

The first experiment uses these configurable ceilings:

- up to 40 searches per case, including the mandatory native search;
- up to 3 concurrent generic researchers per wave;
- a local search/read allowance for each assignment; and
- a provider-call and token allowance that always reserves final synthesis.

The global search ceiling is authoritative. It allows multiple additional
waves but is never a quota. When research reaches a ceiling or an expected
provider interruption, the lead receives the retained reports and must produce
a concise best-effort answer. Research exhaustion is a normal transition to
finalization.

## Final answer

The stronger lead writes one concise English answer from the original question
and current compact reports. It identifies cited quote IDs and states material
assumptions or uncertainty.

The host then performs a lightweight citation scrub:

- every citation refers to a known report quote;
- every quote was validated against its source text;
- cited document IDs belong to the current case; and
- malformed or truncated output receives at most one repair attempt.

The scrub may remove an invalid citation or force uncertainty wording. It does
not decide semantic entailment, candidate identity, or clue satisfaction. If
the final call still fails, the controller renders a minimal best-effort answer
from the lead's latest retained candidate summary rather than returning a
placeholder or throwing away the research.

## Mechanical host responsibilities

Host code enforces only:

- case, language, and question-hash identity;
- exact original-language first query;
- valid document/passages IDs and exact quote containment;
- context boundaries between lead, researcher, and reader;
- deduplication of queries, document reads, and quote records;
- search, document, provider-call, token, latency, and cost accounting;
- cache-aside identity for every non-streaming model call;
- bounded retry classification for malformed, truncated, and transient calls;
- private ignored artifact destinations; and
- terminal best-effort finalization.

Host code does not determine whether evidence proves a candidate, whether two
mentions identify the same entity, whether a date satisfies the question, or
whether an inference is decisive.

## Failure attribution

Private run artifacts must make failures attributable without polluting the
lead context:

- `retrieval_miss`: the decisive document never entered the candidate pool;
- `selection_miss`: the document was retrieved but never selected for reading;
- `reading_miss`: the selected document contained decisive text that the reader
  did not report;
- `reporting_miss`: a researcher had decisive observations but omitted or
  distorted them in its report; or
- `synthesis_miss`: reports contained decisive evidence but the lead answered
  incorrectly.

These labels are analysis outputs after a run. They are not runtime semantic
states that control the answer.

## Implementation boundary

Create a new small controller module and one focused deterministic test file.
Reuse existing retrieval, reader, artifact-store, LLM-cache, cost-accounting,
and OpenRouter request components through narrow adapters. Do not import the
V21 trial script or its semantic evidence modules.

The existing `FullCorpusRawRetriever` can supply dense candidates, but its
audit assumes every query is the original query. The new search adapter must
therefore retain both the immutable case-question hash and the current search
query hash, and it must record worker, wave, purpose, and `original_query`
itself. The existing BM25 index uses the same canonical passage records, but a
production-ready dense-plus-BM25 adapter does not yet exist; that adapter is a
separate retrieval seam rather than controller state.

Extract the existing OpenRouter transport behind one small public provider-call
adapter. The new controller must not import a private function from the old
one-search runner or copy another transport implementation.

If the new controller starts accumulating semantic reducers, candidate graphs,
or version-specific rules, stop implementation and return to this design.

## Verification

The deterministic test must prove:

1. The first search is the exact original source-language question.
2. The reader can see full source text while the researcher and lead receive
   only compact outputs.
3. The lead can dispatch multiple independent researchers.
4. The lead can request another wave for a remaining gap.
5. A search ceiling still produces a best-effort final answer.
6. One-researcher and multi-researcher modes use identical retrieval and reader
   adapters.
7. Invalid case identity, document IDs, and fabricated quotations fail closed.

After offline verification, run a three-case engineering canary on `ar-684`,
`ml-798`, and `ru-10`. If it completes correctly, compare one researcher with
multiple researchers on twelve cases selected before viewing treatment output.

Retain the multi-researcher controller only if it adds at least two supported
correct answers, does not increase confidently unsupported answers, always
finalizes, and stays within the predeclared acceptable cost multiplier. If it
fails that gate, stop controller work and investigate the measured retrieval,
reading, reporting, or synthesis bottleneck.

## Non-goals

- Migrating V21 state or tests into the new controller.
- Proving semantic entailment in host code.
- Optimizing worker count, shortlist size, or search limits before the bounded
  comparison.
- Opening the final holdout.
- Publishing artifacts or changing bucket visibility.
