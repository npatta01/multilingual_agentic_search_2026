# Semantic Recovery and Retrieval Attribution Design

## Objective

Make the English agentic-recovery experiment track evidence coverage per
question requirement, delegate one bounded need at a time, and preserve enough
retrieval metadata to diagnose misses without committing private passages or
queries.

## Scope

This amendment changes only the English document-focused recovery path. The
untouched original query remains mandatory and unchanged. Each focused search
still reranks exactly 500 passages and reads at most five previously unseen
documents. Existing per-worker and global hard budgets remain unchanged.

## Decisions

### Sequential coordinator

A main-researcher LLM audits every requirement against the exact original
question and grounded evidence before each delegation. It may clarify an
over-specified requirement when an earlier decomposition invented a constraint,
but cannot add or remove requirement IDs, erase grounded support, or cite facts
that are not linked to that requirement.

The coordinator either finalizes or delegates exactly one unresolved need to
one subresearcher. After that worker returns its facts, searches tried,
documents read, contradictions, and remaining gap, the main researcher updates
the ledger and chooses the next unresolved need. A need receives at most one
subresearcher invocation per run. There are no named waves.

A grounded contradiction is a settled negative finding, not a reason to search
for a source that makes the question's premise true. The final answer reports
that conflict with its evidence indicator. A genuinely unresolved disagreement
between credible sources remains `partial` and may be delegated.

Each subresearcher may make up to three focused searches and read at most five
previously unseen documents per search. Its third and final search is available
only when either grounded support was found or its latest reflection records:

- a genuinely new contradiction that needs resolution; or
- a distinct next-query strategy with an explicit justification.

Candidate names, restatements, or repeated contradictions alone do not extend
the search. Hard per-worker limits and the global cap of four subresearchers,
13 total searches including the original, and 65 total documents always win.

The question-level coordinator stops further delegation after two consecutive
subresearchers return no accepted facts and no documents linked to accepted
facts. A productive packet resets this consecutive-zero-yield count. The main
researcher still performs its next audit and produces the required answer with
an evidence indicator; the rule does not convert missing evidence into support
or reduce the ordinary budget for productive questions.

### Requirement evidence ledger

The orchestrator maintains one record per requirement: current status,
supporting fact IDs, contradictions, and assignment IDs that worked on it.
Initial statuses and support IDs are restored from the predecessor run rather
than discarded. Worker packets update only the requirement assigned to that
worker. Missing results never erase existing support. A predecessor support ID
must resolve to a grounded fact that explicitly links to the same requirement;
invalid legacy cross-links are dropped, counted, and conservatively downgrade
the affected requirement.

The final evidence indicator is derived from the ledger, while the LLM remains
responsible for the answer wording and cited fact selection. This prevents a
free-form final self-assessment from silently declaring the entire multi-part
question supported. The final LLM must still choose at least one valid
ledger-supported citation whenever the ledger contains support; the
orchestrator does not invent citations on its behalf.

A worker reflection or packet cannot be `supported` while retaining a gap or
an active contradiction. Invalid provider outputs receive one bounded retry;
the conservative repair path downgrades them instead of allowing an early
stop or caching an inconsistent result.

### Retrieval attribution

Each search checkpoint stores metadata for all 500 reranked candidates:
passage and document IDs, dense and reranker ranks/scores, and whether the
document was already seen or selected for reading. It stores no passage text,
question text, or query text. This trace separates retrieval misses, reranking
misses, document-selection cutoffs, and extraction failures. Resume validation
recomputes the expected top unseen documents and each document's best passage
and score from that trace before trusting a checkpoint.

The expensive-call cache requires a valid local L1 readback. Publishing the
same complete validated object to the private Hugging Face L2 remains
best-effort, so a temporary L2 outage does not invalidate an otherwise
reproducible bounded local experiment.

## Success check

Focused unit tests must prove sequential reassessment, requirement revision,
one invocation per need, the two-worker no-progress stop, conservative
continuation, deterministic final status, and complete private ranking traces.
Then a consumed English hard-case replay will test whether recovery becomes
cheaper without losing grounded evidence.
