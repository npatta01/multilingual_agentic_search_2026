# English Agentic Document Stress-Test Design

## Decision

Run the frozen document-focused agentic search treatment over all 50 pinned
English MAST queries and determine whether it can produce an evidence-supported
answer, where it stops, and why it fails when it cannot answer.

This run deliberately consumes the previously fresh English questions. The
four known development queries remain `en-1212`, `en-354`, `en-58`, and
`en-52`; results over all 50 are an exploratory full-English stress test, not a
future untouched holdout.

The smallest representative gate before scaling is one cached calibration
query followed by one fresh query. The full run starts only after both pass
structural, privacy, cache, citation, cost, and resumability checks.

## Frozen treatment

Each query has these hard safety ceilings (a test may configure smaller values,
but callers cannot raise them):

- maximum searches: 8;
- maximum new documents per search: 5;
- maximum unique documents read: 40;
- first search: the untouched original English query;
- later searches: one compact focused query for the most decision-relevant
  unresolved evidence obligation;
- one fact-only reflection after every search batch;
- one global budget shared by every obligation and subresearcher invocation;
- early stop when every answer-critical obligation meets its acceptance
  condition, or when the remaining gaps cannot be resolved within the pinned
  corpus or remaining budget.

There is no hard per-obligation search allowance. If two consecutive batches
for the same obligation and strategy family yield no accepted evidence, the
next reflection must choose a materially different strategy, select another
obligation, or finalize a partial/best-effort answer. Candidate or entity
verification is one optional strategy, never a core state concept.

One search performs exact dense retrieval over the pinned full corpus, keeps
the top 500 distinct documents with at most eight passages per document,
reranks every candidate passage with the pinned Qwen 0.6B reranker, retains the
raw top 100 passages, and selects up to five unseen documents by their best
reranked passage. Documents are deduplicated across all rounds for that query.

Before the first search, a small LLM call creates one to six provisional,
answer-critical evidence obligations. Each obligation states the need and a
short acceptance condition describing what would be sufficient. Planning
cannot change or replace the original query. Obligations may be clarified or
added after retrieval, but the original question remains immutable and every
revision preserves the superseded obligation and a reason. Each
supersession lineage is acyclic, has exactly one live descendant, and preserves
whether the need is answer-critical. At least one active answer-critical
obligation always remains. Each
selected document is then read in an isolated LLM call. Documents at or below
250,000 characters use all corpus passages. For an oversized document, the
extractor instead receives at most its eight best reranked corpus passages;
the artifact records that bounded scope explicitly. This prevents a single
pathological document from dominating cost or extractor attention while
keeping selection document-focused. The extractor returns only self-contained
evidence grounded by an exact quote and corpus passage ID. Each item links to
one or more obligations, says whether it supports, contradicts, or qualifies
them, and preserves subject, date, or source scope in the claim when relevant.
The generic schema cannot silently accept the legacy requirement schema.
Negative and completeness evidence carries a structured kind and bounded
source scope. Every accepted item also retains its source document, passage
handle, and exact-quote checksum; the source document must be one of the up to
five documents read in that extraction batch.
It may also propose a grounded obligation clarification. Raw document text is
never accumulated in the controller context. Statements whose only claim is
that a document does not mention something are retained in raw extraction
evidence for audit but excluded from controller evidence; a negative or
completeness claim is usable only when the cited source explicitly establishes
the relevant bounded scope.

After every batch, the controller receives only validated evidence, citations,
the immutable original question, versioned obligations, and a compact attempt
ledger containing attempted queries, stable strategy-family IDs, document
decisions, evidence yield, and remaining budget. Rehydration checks sequential
rounds, the untouched first query, and exact accumulated document/evidence
unions before another search is allowed; the immutable state and its exact
configured budget have an explicit validated JSON round trip. Compact evidence
records retain each evidence ID, linked obligation IDs, relation, source
document, passage handle, and quote checksum. It updates
obligation coverage, records contradictions,
selects the highest-value unresolved obligation, and either emits one focused
query with an open-ended strategy description plus a stable strategy-family ID,
or finalizes. Calculations,
comparisons, ordering, or cross-document joins are represented as compact
derived conclusions that cite their input evidence IDs. Entity linkage,
timeline assembly, conflict resolution, set-completeness checking, and direct
source acquisition are optional LLM-selected strategies. Direct source
acquisition is unavailable in this pinned-corpus experiment, so a diagnosed
missing-source gap produces a partial/best-effort answer rather than more dense
searches.

For every terminal state, a final fact-only synthesis call returns a concise
English answer with a `supported`, `partial`, or `best_effort` evidence
indicator. It cites only supplied evidence and derived-conclusion IDs. A
mechanical validator binds status and the exact unresolved-obligation list to
the finalized research state, rejects unknown citations, confirms that every cited
evidence item maps to a real document passage and exact quote, and confirms
that every cited derivation maps to known evidence inputs. An obligation cannot
be settled as supported while linked contradiction evidence remains, or as
refuted while linked support remains. `supported` is valid
only when every current answer-critical obligation is supported or refuted and
no answer-changing contradiction remains unresolved.

## Control and interpretation

The canonical control remains the merged raw-query RAG path: untouched original
query, top 500 documents, at most eight passages per document, Qwen 0.6B
reranking, raw top 100 passages, and one cited answer call. The full control is
costed separately because a top-100 Sol prompt is materially more expensive
than the document treatment's fact-only controller.

The primary stress-test outcomes are:

- `supported`: all answer-critical obligations meet their acceptance conditions;
- `partial`: some answer-critical evidence is supported, but a declared gap or
  contradiction remains;
- `best_effort`: the available evidence does not directly establish the target;
- `budget_exhausted`: a partial/best-effort answer was required after eight searches;
- `operational_failure`: retrieval, model, cache, schema, or artifact failure.

These evidence indicators establish declared coverage and structurally
grounded citations, not gold-answer correctness. If a compatible BrowseComp-Plus
reference answer is available, it may be scored only after the run outputs are
frozen and must never enter retrieval, extraction, reflection, or synthesis.

## Bounds

Worst-case treatment work for 50 queries is 400 search rounds, 2,000 isolated
document-extraction calls, 400 reflection calls, 50 requirement calls, and 50
answer calls. One schema-only repair is allowed per logical LLM call, so the
repair-inclusive provider-attempt ceiling is twice that logical-call count.

Operational amendments made during the full run permit at most 50 extra
provider attempts across the entire experiment for HTTP-success error envelopes
that fail before schema validation. The initial allowances of five and then 25
were exhausted or nearly exhausted when OpenRouter repeatedly returned error
objects with upstream code 429 but HTTP status 200, first from Azure and later
intermittently from OpenAI. The run used 26 of the final 50-attempt allowance.
Calls on the OpenAI route are paced to start at least five seconds apart; a 429
receives one retry after a 60-second backoff. Error envelopes are kept
privately, never cached as successful responses, and schema repair remains a
separate one-attempt path. The amended provider-attempt ceiling is therefore
5,050, not an unbounded retry policy. These transport retries carry no reported
model cost and do not change the $8 treatment cap.

The run started on `openai/flex` and moved to the standard `openai` lane after
the Flex endpoint entered a sustained 429 window. Both lanes serve the same
`openai/gpt-5.6-luna-20260709` model revision. The request adapts Azure's
`max_completion_tokens` field to the OpenAI endpoint's
advertised `max_tokens` field, requires every structured-output parameter,
sorts by price, caps prompt/completion prices at $0.22/$1.32 per million tokens,
disables fallback providers, and continues to deny data collection. Validated
Azure outputs are retained with their original provenance; no call is repeated
merely to homogenize providers.

The run is round-batched and resumable. Most queries are expected to stop well
before the worst case. A full paid run requires a preflight report containing
cache hits/misses, candidate-pair count, projected GPU time/cost, projected LLM
cost, and a hard total cost cap. Scaling pauses if that projection materially
exceeds the user-reviewed amount.

Validated LLM responses are written atomically to L1 and journaled before L2
publication. Private Bucket publication may group up to 25 complete objects in
one operation, but every pending object must be flushed on restart and before a
stage is complete. This changes transfer overhead only; cache identities and
provider requests remain unchanged.

Use Luna through a pinned, no-fallback OpenRouter route for requirements,
extraction, reflection, and treatment answer synthesis. Use the existing Sol
route only for the canonical raw-top-100 control. All non-streaming LLM calls
use the repository's content-addressed L1/L2 cache.

## Persistence and privacy

Private run root:

`artifacts/private/agentic-doc-english-stress-v1/`

Durable private remote root:

`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-agentic-doc-english-stress-v1/`

The private root contains plaintext queries, retrieved passages, full document
text, facts, provider responses, answers, and round checkpoints. It remains
ignored and is synced only to the private bucket. Tracked experiment records
contain aggregate counts, hashes, model/configuration revisions, cost, latency,
stopping distributions, and sanitized failure categories—never plaintext
questions, focused queries, document text, exact answers, or provider payloads.

Successful persistence requires foreground sync, `SHA256SUMS`, a fresh remote
download, and checksum verification. A dstack success state alone is not
completion evidence. Likewise, a locally prepared remote-input bundle is not
launch-ready: every batch must first be synced to its private URI and a second
sync plan must show zero uploads before GPU submission.

## Retain, revise, or increase the budget

Retain the design when most answer-ready queries stop early, citations validate,
and later searches continue to add missing evidence.

Revise query planning, document selection, or reflection when late searches
mostly return duplicate/irrelevant documents, the needed passage was already in
an earlier raw top 100, or the controller blocks on ancillary clues.

Increase the eight-search/forty-document ceiling only when budget-exhausted
queries are still gaining unique, requirement-relevant evidence in searches
seven and eight. A saturated search that adds no useful facts is not evidence
for a larger budget.
