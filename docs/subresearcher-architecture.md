# Approved multilingual subresearcher architecture

Date: 2026-09-16
Status: architecture approved; implementation and pilot remain separate work

![Approved lead researcher and subresearcher architecture](assets/subresearcher-architecture-approved.png)

The image is the approved visual overview. The text below is the authoritative
contract when the image is ambiguous. In particular, the initial path is:

```text
untouched original query in its source language
    -> retrieval
    -> isolated Luna reader
    -> validated compact evidence packet
    -> lead researcher
```

The initial reader-to-lead handoff is a validated packet. Raw documents and
worker reasoning do not enter the lead researcher's context.

## Decision

Use one lead Luna researcher to coordinate bounded, isolated subresearchers for
one language-query case. The lead owns the complete question, the evidence
ledger, the decision to delegate, and the global budget. A separate final Luna
writer owns the terminal answer. Each subresearcher owns one blocking evidence
need. Multiple workers may run in parallel only when their needs are
independent; related needs stay together in one assignment so facts are not
split across workers.

The lead receives only the information needed to make the next decision:

- the untouched original question and its case identity;
- native question anchors and revisable evidence needs with audited corrections;
- validated atomic facts with exact source quotes and locators;
- candidate updates, explicit same-entity links, contradictions, and rejected
  candidates;
- attempted-query and document IDs for budget and deduplication; and
- compact worker packets plus current usage.

It does not receive raw top-k passages, whole documents, unrelated facts,
worker reasoning traces, or unverified model claims. The final Luna writer gets
the compact ledger and only the decisive source windows needed for accurate
citation.

## Language and retrieval invariants

Round 1 always submits the original question unchanged in its source language.
The system never translates the original question to English in any round.
This query is the only query in the initial round. Later English queries are
newly generated investigations for grounded evidence gaps, never translations
or paraphrases of the original question.

The dense and lexical lanes, when both are enabled by a treatment, receive
that same native query and search the same canonical passage IDs. BM25 is a
guarded pilot arm: zero or negative-score matches are discarded, the lexical
lane may return fewer results, and rank fusion is deduplicated before the
fixed reranker budget. Dense-only remains the comparison arm until the pilot
shows that native-query lexical retrieval adds decisive evidence.

Later queries can be written in English only when a worker or the lead creates a
new focused query for one grounded evidence gap. Such a query carries learned
anchors such as an exact name, title, date, DOI, grant ID, or entity. It is a
new investigation query, never a translation or paraphrase of the original
question.

When no grounded fact has been recovered yet, question-supplied anchors may
seed a focused native-language query. The worker must label those anchors
`unverified`; they guide retrieval but cannot satisfy an obligation until an
exact source quote validates them.

Every retrieval result, read packet, summary, and answer remains bound to one
`qid`, language, and question checksum. Cross-language cases cannot share
queries, documents, evidence, answers, or stopping signals.

## Runtime flow

1. **Case envelope.** Freeze one `qid`, source language, untouched question,
   question checksum, corpus revision, retrieval revisions, prompts, and
   budgets.
2. **Initial search.** Search the untouched native question. A treatment may
   compare dense-only with guarded dense-plus-BM25 passage retrieval, using the
   same passage corpus and fixed reranker boundary.
3. **Isolated initial reading.** Select evidence-rich documents from the
   reranked passages. Read each document or bounded relevant window in an
   isolated Luna call. Validate every fact against an exact quote before it can
   enter the ledger.
4. **Lead reflection.** Preserve the requested output and a verbatim native
   question span separately from candidate hypotheses. The lead merges validated
   packets using case-scoped fact handles, assesses every obligation, and
   identifies the smallest remaining answer-critical gaps. Missing evidence is
   an open gap; new source conflicts require distinct known fact references and
   validation before entering the persistent ledger.
5. **Delegation wave.** Assign one parent need to each subresearcher. Give the
   worker a self-contained need and acceptance condition, relevant grounded
   anchors, prior attempts, source conflicts, and remaining budget. Give the
   worker the unchanged native question as immutable interpretation context,
   clearly separate from supporting evidence. Exclude unrelated obligations
   and other workers’ raw histories. Before dispatch,
   reserve its search, document, provider-call, and cost budget. Run independent
   assignments concurrently when safe; keep dependent work ordered and ensure
   untouched independent needs are not starved by an earlier assignment.
6. **Focused worker loop.** A worker searches, reads bounded documents in
   isolation, validates exact-quote facts, updates its candidate and remaining
   gap, then decides whether another query is justified. It stops immediately
   when its assignment is resolved.
7. **Packet merge.** Return a compact evidence packet to the lead. The packet
   contains facts and citations, candidate changes, contradictions, document
   decisions, attempted queries, remaining gap, and usage. It does not contain
   raw source text beyond the bounded citation windows needed by the lead.
8. **Decision or next wave.** The lead answers when the decisive obligations
   are supported. Otherwise it opens another focused assignment only when the
   preceding work produced material evidence or a specific unresolved source
   gap. Stagnation and budget exhaustion terminate research.
9. **Final answer.** Luna writes a concise English answer from the compact
   ledger and decisive source windows, marking unresolved candidates tentative.
   Expected research-call failures still permit an independent final attempt
   from retained validated evidence and reserved funds. Authentication,
   configuration, and provider/model provenance failures stop. The result
   includes an honest evidence status: `supported`, `partial`, or `best_effort`.
   Preserve the research interruption separately from finalization success.

## Budgets and stopping

The approved treatment gives each assignment up to three searches, five
selected documents per search, and fifteen selected documents total. A
worker's second search may adapt to grounded clues or a changed source
strategy. The intended third-search gate requires material progress against the
assigned acceptance condition and a specific closing or verification query.
The current helper in `subresearch.py` also permits a third search when the
latest outcome sets `new_strategy_proposed`; that is an implementation detail
to audit, not evidence that the intended gate is enforced. These are ceilings,
not quotas.

The existing `subresearch.py` contract retains historical defaults of thirteen
searches and sixty-five selected documents. The new synthetic architecture
smoke uses an explicit cap of at most 40 searches and does not claim that the
historical defaults are the pilot policy. The broader future multilingual loop
uses review checkpoints at 8, 13, 20, and 30 searches. These are measurement
and review points, not automatic unlocks or quotas. Each next assignment needs a
material opportunity and a successful per-wave reservation; 40 is an emergency
ceiling that also requires recent value. A first zero-yield search may justify
one changed-strategy follow-up. Continued zero yield closes that need or
strategy for reassessment, while the lead keeps untouched independent needs
eligible for their own reservations. The implementation must record which
budget policy was used so historical limits and any later 40-round treatment
are not conflated.

## Search ceiling correction — 2026-09-16

User requested more research capacity after confirming the organizer baselines use more than 20 searches. Verified the [official leaderboard](https://mast-benchmark.github.io/#leaderboard) on 2026-09-16: multilingual gpt-oss-20b averages 27.79 search turns and Tongyi-DR-30B 26.04; their English averages are 28.46 and 30.60. These are observed means, not required quotas or proven optimal budgets for our architecture.

Current canary code now allows **40 total searches including the untouched native initial query**, three per focused worker, and up to 39 serial worker assignments so one-search workers cannot prematurely exhaust a separate worker-count cap. The global search budget remains authoritative: this does not allow 39 × 3 searches. Follow-up document capacity is 39 × 5, plus initial exposed documents. Lead finalization and the existing provider dollar cap still terminate early. No paid run was launched and no provider/GPU cost cap was raised.

This supersedes the historical 13-search/four-worker descriptions below or in prior reports. It implements the expanded capacity only, not the full proposed value-based continuation/checkpoint policy or parallel waves. The second advisor scan's bugs remain open; fix and regress them before a live retry.

Useful progress is a new grounded fact or candidate that advances an unresolved
acceptance condition, an explicit same-entity linkage, a contradiction resolved,
or a live candidate eliminated for a documented reason. A merely relevant
document, a rephrased strategy, an unverified question-supplied anchor, or a
model assertion without a validated quote does not earn another wave.

## What exists versus what remains proposed

The repository already implements and tests the following pieces:

- `src/mast_retrieval/research/loop.py` provides typed case, task, search,
  reading, summary, follow-up, answer, and run records;
- the pure loop issues exactly one untouched initial query, enforces case and
  query identity, validates quote provenance, rejects repeated queries and
  excess results, supports serial follow-ups, and always calls the answerer at
  a hard stop;
- `src/mast_retrieval/subresearch.py` provides bounded assignment/global
  limits, compact evidence packets, grounded fact references, adaptive local
  stopping, and requirement-level evidence merging; and
- existing reader/retrieval runners provide cache-aware native-query baseline
  execution and private artifact handling.

The following are approved design work, not claims of a completed end-to-end
multilingual run:

- a live adapter that connects the pure loop to full-corpus retrieval and Luna
  calls;
- an explicit reader-to-lead packet boundary in the production runner;
- concurrent independent subresearcher waves;
- guarded native-query BM25 fusion;
- the 24-row multilingual pilot below.

The approved architecture therefore preserves the frozen raw-query RAG path as
the baseline while testing subresearcher recovery as a bounded treatment.

## Pilot design: 24 multilingual rows

Use eight underlying question IDs across three contrasting source languages,
for 24 language-query rows. Keep the language row as the unit of execution and
do not share evidence across rows.

| Arm | Initial round | Follow-up policy | Purpose |
| --- | --- | --- | --- |
| A — native baseline | Untouched native query; frozen one-search Luna reader baseline | None | Frozen control |
| B — dense-first recovery | Untouched native query; dense retrieval first | Isolated reader, lead, and focused subresearchers | Measure whether delegation closes multilingual gaps |
| C — guarded hybrid-first recovery | Untouched native query; dense plus guarded native BM25 over the same passages | Same as B | Measure whether lexical anchors improve the first evidence pool |

Before the pilot, freeze the corpus and model revisions, prompt and response
schemas, query hashes, result and document limits, provider-call and dollar
ceilings, cache namespace, and private artifact destination. Report expected
calls, cache hits and misses, token bounds, latency estimate, and cost before
any paid run. The pilot must not open the final holdout or use another
language's query, retrieval result, evidence, answer, or decision signal.

Retain the treatment only if it produces at least three independently
adjudicated answer improvements across at least two underlying question IDs,
introduces no unsupported regression from a previously supported answer,
obeys every language, grounding, privacy, and cost invariant, and identifies
where additional searches cease to produce decisive closure. Also report
whether improvements came from delegation, native lexical retrieval, or both;
the three arms must be compared on identical rows and adjudication rules.

## Test acceptance criteria

Pure deterministic tests must prove structural behavior:

- the first search query equals the original question byte-for-byte and retains
  its source-language identity;
- no query other than the byte-identical original can enter round 1;
- dense and BM25 pilot adapters receive the same native query and canonical
  passage identity, while zero-score BM25 rows cannot gain fused rank;
- the isolated reader emits only exact-quote evidence packets tied to the
  searched document and obligation;
- the lead sees compact validated packets and never raw documents or worker
  traces;
- one assignment cannot cite another assignment's facts or silently change its
  parent need;
- independent assignments may be represented as one wave, while related needs
  remain one assignment and the serial loop still preserves deterministic
  ordering;
- follow-up queries are unique, linked to unresolved obligations, and are
  accepted only as new focused queries rather than translations of the original;
- three-search/fifteen-document local limits and global limits fail closed;
- a first zero-yield search may lead to one changed-strategy follow-up, while
  repeated queries and continued zero yield do not unlock extra work merely by
  rephrasing; and
- supported, partial, and best-effort cases all produce a terminal answer with
  the correct citations and stop reason.

Tests cannot determine from text alone whether a later query is a faithful
translation, whether two needs are semantically independent, or whether an
accepted claim entails an obligation. Those properties require adjudicated
fixtures and pilot review. The harness must still expose the exact query,
assignment, and quote fields so an adjudicator can inspect them, and it must
fail closed on structural mismatches such as a changed first query, missing
need linkage, or a quote absent from its supplied source.

The paid pilot is not a unit test. Its preflight must prove reproducible cache
identity, private artifact paths, bounded provider usage, row isolation, and
organizer-facing output validation before material execution begins.

## Synthetic smoke check

The repository includes a zero-provider mechanism check at
`scripts/smoke_subresearcher_architecture.py`. Run it with:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/smoke_subresearcher_architecture.py
```

The current run passed five scenarios: `supported`, `partial`,
`best_effort`, `no_yield_independent`, and `budget_denied`. It made zero
provider calls, zero GPU calls, and cost `$0`. This validates the synthetic
packet boundary, source identity, two-worker reservation/concurrency, and
terminal evidence statuses. It does not test retrieval quality, model
semantics, entailment, full local worker exhaustion, live serialization, BM25
fusion, or multilingual answer accuracy.

The focused verification command was:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/research tests/test_subresearch.py tests/test_budgeted_subresearcher_trial.py tests/test_agentic_documents.py tests/test_subresearcher_architecture_smoke.py
```

It passed 214 tests in 1.08 seconds, including 12 architecture-smoke tests,
with 14 expected synthetic retry/fallback warnings. Ruff passed on the two
new smoke files with cache disabled, and `git diff --check` passed.

## Source records

- [Pluggable multilingual research loop specification](superpowers/specs/2026-09-14-pluggable-multilingual-research-loop-design.md)
- [Budgeted subresearcher treatment design](superpowers/specs/2026-09-03-budgeted-subresearcher-treatment-design.md)
- [Current pure-loop implementation](../src/mast_retrieval/research/loop.py)
- [Subresearcher contracts and limits](../src/mast_retrieval/subresearch.py)
- [Baseline visual and execution record](luna-reader-baseline.md)

## v7 repair policy — 2026-09-16

The approved reader/lead/subresearcher architecture is unchanged. The v7 repair initially assigned equal model allowances. The approved v8 policy supersedes that split: cases share one experiment-level emergency cap, with no fixed per-question dollar cutoff. Before model work starts, admission prices the native retrieval packet and finalization reserve; unfunded cases are explicitly recorded as unstarted. Bootstrap and research protect a bounded final-answer allowance, including one repair. Budget exhaustion during research may still finalize from retained evidence. A terminal placeholder is not reported as a generated answer.

The first search remains the exact original source-language question. Focused queries are 3–24 words. The 40-search limit is a ceiling: deterministic fallback may try an untried need once, but cannot manufacture novelty by appending query suffixes. After consecutive workers add no new source/quote evidence, untried needs remain eligible; exhausted needs cannot receive another fallback assignment. A valid lead can stop as soon as the requested answer is sufficiently established, without proving every ancillary identifying clue. Full clue coverage and answer-target support are recorded separately.

The lead may explicitly link an already validated fact to another requirement; original extraction scope and source spans are preserved and the new support edge is audited. Model context contains compact packet summaries and facts once, while detailed document/query history remains in private artifacts. Partial document reads track passage coverage and do not exhaust unseen passages. See [the Astra repair record](../reports/experiments/2026-09-16-astra-v7-fixes.md) for verification status and remaining limitations.

## Uncertainty-preserving handoffs (v12)

The existing bootstrap interprets only the original native question. Retrieved
facts and reader suggestions do not enter this call. The existing first
coordinator call assesses the reader observations and provisional leads. This
separation adds no model call and leaves the original-language first search
unchanged.

Each interpretation retains an exact native quote, host-derived offsets,
clear/ambiguous/uninterpreted status and alternative readings. Uncovered text
and numeric mentions remain visible as coverage gaps; finding a number alone
does not establish its meaning. Native text is authoritative; interpretations
can be corrected with an audit trail.

Each candidate assessment retains premise fact IDs, direct/inferred/unspecified
basis, unresolved assumptions and a rationale. Source observations retain
provenance and candidate identity. Workers may infer from grounded premises;
uncertainty must survive extraction, compact packets, interruption and final
synthesis. The lead receives compact evidence and assessments, not raw worker
reasoning.

A supporting assumption material to the selected answer makes that answer
tentative. Unrelated candidate uncertainty does not automatically block it.
Explicit reassessment can retire an assumption while preserving prior history.
Active rejections need an explicit correction; host-detected numeric violations
cannot be erased by a model reassessment. History is audit-only, not fresh
support or a permanent veto.

These are generic evidence contracts, with no case names, journal identities,
language-specific exceptions or additional judge calls. Structural tests and
query-only probes do not establish end-to-end answer accuracy.
