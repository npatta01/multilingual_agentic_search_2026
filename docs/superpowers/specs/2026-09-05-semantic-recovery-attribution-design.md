# Semantic Recovery and Retrieval Attribution Design

## Objective

Make the English agentic-recovery experiment distinguish a genuine dead end
from useful semantic progress, track evidence coverage per question
requirement, and preserve enough retrieval metadata to diagnose misses without
committing private passages or queries.

## Scope

This amendment changes only the English document-focused recovery path. The
untouched original query remains mandatory and unchanged. Each focused search
still reranks exactly 500 passages and reads at most five previously unseen
documents. Existing per-worker and global hard budgets remain unchanged.

## Decisions

### Semantic continuation

A worker may use its third and final search when either grounded support was
found or its latest reflection records one of these model-produced signals:

- a candidate update;
- a contradiction that needs resolution; or
- a distinct next-query strategy with an explicit justification.

The coordinator may open wave two under the same evidence-packet signals. A
zero-fact wave therefore stops only when it also produced no useful semantic
change. Hard search and document limits always win.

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

Focused unit tests must prove semantic continuation, conservative ledger
updates, deterministic final status, and complete private ranking traces. Then
a small consumed English hard-case replay will test whether recovery improves
without increasing the fixed budgets.
