# Budgeted Subresearcher Treatment Design

Date: 2026-09-03

Status: approved for implementation

## Objective

Test whether a main researcher coordinating short-lived, budgeted
subresearchers can recover missing English evidence more effectively than the
first document-focused stress treatment, without accumulating raw documents in
the main researcher's context or allowing uncontrolled search fan-out.

This is an English-only experimental treatment. Multilingual query realization
remains out of scope until the English planning, extraction, coverage, and
stopping policy is frozen and produces positive evidence.

## Decisions already made

- Search the untouched original English question at least once.
- Keep the existing raw-query RAG path as the control: retrieve 500 distinct
  documents, retain up to eight passages per document, rerank with the pinned
  Qwen 0.6B reranker, and retain the raw top 100 passages.
- Use passages to select documents, but keep research document-focused.
- Let LLMs make semantic decisions. Deterministic code enforces budgets,
  grounding, cache identity, privacy, and loop safety.
- Keep raw documents out of the main researcher's context.
- Return an answer for every successfully processed question. Evidence
  insufficiency changes the evidence indicator; it does not produce an
  abstention.
- Use one subresearcher for related unresolved needs and multiple
  subresearchers only when the needs are genuinely independent.
- Give each subresearcher enough autonomy to search, inspect evidence, reflect,
  and adapt, subject to a hard local budget.
- Bind every subresearcher assignment to exactly one parent evidence need.
  Semantic query wording remains an LLM decision; deterministic code rejects
  only structural bundling, repeated queries, and budget violations.
- Rerank exactly the first 500 dense candidate passages for every treatment
  search. Do not expand the same query to 1,000 or 2,000 candidates; when
  material evidence remains missing, reflection must either formulate a new
  focused query or return the best supported answer.

## Out of scope

- Multilingual query generation or evaluation.
- A general evidence graph or knowledge-graph subsystem.
- Unbounded autonomous research.
- Committing plaintext questions, documents, extracted facts, answers, traces,
  or provider responses.
- Promoting the treatment over the control before comparable answer scoring.
- Public deployment or publication.

## Architecture

### 1. Initial evidence round

The system searches the original question unchanged. Dense retrieval first
produces a document-diverse passage pool using the pinned Qwen3 embedding
model. The treatment orders that pool by dense score, retains exactly the first
500 passages, and reranks only those 500 with the pinned Qwen 0.6B reranker. It
then selects at most five distinct documents from the reranked passages and
performs isolated document extraction.

The existing deeper raw-query RAG path remains the comparison control; its
larger reranking pool is not silently changed. The fixed-500 policy is a
treatment decision that reduces latency and makes every agentic search use the
same bounded computation.

Each extraction receives one document or, when the extraction prompt would
exceed its token ceiling, the strongest requirement-relevant passages from
that document. It returns atomic claims, exact quotations, source handles, and
links to the needs they support. A mechanical validator rejects claims whose
quotations cannot be found in the supplied source text.

The main researcher receives validated evidence, not raw documents.

### 2. Main-researcher reflection

The main researcher uses the original question and compact evidence ledger to:

1. propose or update the best answer candidate;
2. determine which requested facts are supported;
3. determine whether the candidate is linked to the clues strongly enough;
4. identify the evidence needs that still materially affect the answer;
5. group related needs into coherent research assignments; and
6. decide whether independent assignments should run concurrently.

The LLM may clarify or replace a vague need as evidence changes its
interpretation. It must preserve a stable parent identifier so that budget and
attempt accounting cannot be reset by superficial rewording.

### 3. Delegation waves

The main researcher may issue at most two subresearcher assignments in one
wave. Assignments may run concurrently when their evidence needs are
independent. Related needs go to one subresearcher so it can reason across
their shared entities and anchors, but one invocation still has exactly one
parent need. Grounded anchors from other needs may appear as context; they do
not become additional search targets.

Each subresearcher invocation has these hard ceilings:

- three searches;
- five selected documents per search;
- fifteen selected documents total; and
- one isolated extraction per selected document, with cache reuse.

Searches are conditional, not a quota:

- Search 1 investigates the assigned evidence need.
- Search 2 uses anchors learned from search 1 or changes the source/query
  strategy when search 1 made no progress.
- Search 3 is allowed only when searches 1 or 2 added validated evidence for
  the assigned need and a specific closing or verification query remains.
- The subresearcher stops immediately when its assignment is resolved.

After a wave returns, the main researcher reflects again. It may answer or
start one additional wave. The first treatment freezes a maximum of two waves
and two subresearchers per wave.

### 4. Global budgets

The full question has a hard ceiling of:

- thirteen searches; and
- sixty-five selected documents.

This comprises one original-query search plus no more than four
subresearcher assignments of up to three searches each. The ceilings are
maximum exposure, not expected use.

The second delegation wave is available only if the first wave returned new
validated evidence relevant to an unresolved material need. A zero-progress
wave cannot unlock more research merely by rephrasing the same needs.

Before a material trial, the run card must also freeze provider-call, token,
latency, and dollar ceilings using the actual selected model routes. If the
cost ceiling is reached, research stops and the main researcher produces the
best answer supported by evidence collected so far.

## Subresearcher contract

### Input

A subresearcher receives only what its assignment needs:

- the original question;
- a stable assignment and parent need identifier;
- the coherent blocking need or related need bundle;
- the current best candidate or candidate set, when one exists;
- validated facts and exact citations relevant to the assignment;
- verified anchors, such as an exact title, author, entity, DOI, grant ID, or
  date;
- known contradictions and rejected candidates;
- query texts already attempted;
- document IDs already read; and
- its local budget plus the remaining global budget.

It does not receive unrelated facts or prior raw documents.

### Internal loop

For each permitted search, the subresearcher:

1. chooses the most useful next query for its assignment;
2. retrieves a document-diverse pool, retains the first 500 dense passages,
   and reranks exactly those passages;
3. chooses at most five unseen documents based on evidence for the assigned
   need;
4. invokes isolated document extraction;
5. updates its candidate, support, contradictions, and remaining gap; and
6. reflects before deciding whether another search is justified.

The LLM chooses queries, source strategies, candidate updates, and evidence
interpretations. Code does not hard-code source types such as CVs,
acknowledgments, award directories, or profiles.

The coordinator prompt requests an atomic query, but code does not impose
lexical rules for what a valid research query must look like. This preserves a
generic LLM-owned semantic policy while the one-parent relationship supplies a
testable structural boundary.

The LLM determines that evidence remains missing only after the selected
documents have been extracted and validated. This is not a reranker-score
threshold. A missing answer-critical obligation may justify another focused
query within budget, but never unlocks a larger candidate tranche for the same
query.

## First fixed-500 gate outcome

The first paid gate on the prior zero-fact English case failed and the
single-worker runner was rejected before an all-English launch. It reranked
exactly 500 passages in each of two searches and read ten unseen documents, but
recovered no facts and returned `best_effort`. The assignment had inherited all
four unresolved requirements, so both queries remained broad multi-clue
rephrasings. Retrieval, isolated extraction, grounding validation, and the
two-zero-progress stop behaved correctly.

The retained correction is to restore this specification's coordinator: up to
two one-parent assignments in wave one, compact evidence-packet merge and main
reflection, and a second wave only after grounded progress. Fixed-500 retrieval
is unchanged. A corrected hard-case gate must recover at least one grounded
relevant fact before the remaining English cases run.

## All-English regression

The first all-English execution is an engineering regression, not an unbiased
accuracy estimate, because all 50 released English questions have already been
used during development. It may reuse a saved retrieval or reranker result only
when query, corpus, model, revision, preprocessing, and candidate-order
provenance match exactly. Reuse is reported as a cache hit; it must not change
the fixed-500 treatment boundary.

Before the material run, execute one representative end-to-end gate and freeze
the 50-query query hashes, corpus and model revisions, maximum searches,
document reads, provider calls, prompt and completion tokens, latency estimate,
dollar cap, cache expectations, and private artifact destination. Results must
separate carried-forward control outcomes, newly executed treatment outcomes,
operational failures, and evidence-status changes.

### Output evidence packet

Every subresearcher returns a structured evidence packet containing:

- assignment ID and assigned need;
- status: `supported`, `partial`, `missing`, or `contradicted`;
- each exact query attempted, its purpose, and a compact outcome;
- every selected document ID and source locator;
- whether each selected document was relevant or irrelevant, with a short
  reason;
- accepted atomic facts with exact quotations and source handles;
- candidate support, candidate rejection, identity/linkage evidence, and
  contradictions;
- the remaining evidence gap;
- a suggested next investigation, if one exists; and
- searches, documents, provider calls, cache hits, tokens, latency, and cost
  consumed.

Raw document bodies are excluded. The full private trace remains in the
artifact store for audit and deterministic replay.

## Shared evidence ledger

The main researcher maintains a compact structured ledger across waves:

- answer candidate or ranked candidate set;
- answer-target evidence;
- identity and linkage evidence;
- contradictions;
- unresolved material needs;
- accepted fact IDs and source handles;
- attempted queries;
- read document IDs;
- rejected candidates; and
- consumed and remaining budgets.

The ledger is not a general graph. It is a bounded coordination record. New
subresearchers receive only ledger entries relevant to their assignments.

Full facts remain in private storage and are addressable by ID. The main
researcher may request specific stored facts when it needs to verify synthesis,
but reflection does not automatically receive the entire accumulated fact
history.

## Final-answer policy

Research stopping and answer production are separate decisions. After the
question is processed without an operational failure, the main researcher
always returns its best answer.

The structured result contains:

- `answer`: the best concise answer;
- `evidence_status`: `supported`, `partial`, or `best_effort`;
- `cited_fact_ids`: grounded citations supporting the answer;
- `unresolved`: material evidence gaps or contradictions; and
- `research_usage`: aggregate searches, documents, calls, tokens, latency,
  cost, and cache hits.

Evidence statuses mean:

- `supported`: the answer fact and necessary candidate linkage are directly
  grounded;
- `partial`: the best candidate has grounded support, but an important clue or
  link remains unresolved; and
- `best_effort`: evidence is sparse or contradictory, but the returned answer
  is the strongest candidate found.

The benchmark-facing answer uses `answer`. Evidence status and unresolved
items remain available for evaluation and error analysis. Claims presented as
supported must cite validated fact IDs. A best-effort answer may have no
supporting citation only when no grounded evidence was recovered; that absence
must be explicit in the private trace.

An operational failure still attempts synthesis from the last valid
checkpoint. Only the absence of any valid checkpoint may prevent answer
production, and that outcome is recorded separately from evidence
insufficiency.

## Deterministic enforcement versus LLM judgment

LLMs decide:

- requirements and their clarification;
- candidate answers and candidate sets;
- material versus ancillary needs;
- assignment grouping;
- focused and recovery queries;
- whether evidence supports, weakens, or contradicts a candidate;
- whether another search has a specific justification; and
- final answer wording and evidence status.

Code enforces:

- untouched original-query use;
- local and global search/document ceilings;
- concurrency and delegation-wave ceilings;
- the progress prerequisite for a third subresearcher search and a second
  delegation wave;
- stable need ancestry for attempt accounting;
- unseen-document selection unless an explicit extraction-repair path is
  invoked;
- exact-quotation containment and known citation IDs;
- deterministic cache identity and complete-output validation;
- extraction token ceilings;
- privacy boundaries; and
- cost and provider-call ceilings.

Progress is reported by the LLM as new fact IDs linked to the assignment.
Code verifies that the IDs are newly accepted and grounded; generic fact count
does not satisfy the progress prerequisite.

## Failure handling

- A zero-fact original round still permits delegation based on explicit
  question anchors; it does not immediately terminate as insufficient.
- A zero-progress first subresearcher search may use search 2 as a genuinely
  different recovery attempt.
- Two consecutive zero-progress searches end that assignment. Search 3 is not
  permitted.
- Invalid or ungrounded facts are rejected and do not count as progress.
- Repeated documents are excluded by default and do not consume an extraction
  call. A future extraction-repair experiment may revisit a document under a
  separately measured policy.
- Provider or GPU failures resume from the last valid checkpoint within the
  frozen retry and cost ceilings.
- Exhausting research budget leads to a mandatory partial or best-effort
  answer, not an evidence abstention.

## First bounded experiment

Use released English questions only as development/calibration evidence. The
first trial should be small enough to diagnose mechanisms before another full
run:

- one prior search-stagnation case;
- one prior candidate-drift case;
- one fact-rich identity/linkage case; and
- the prior zero-fact premature-stop case.

The trial may reuse cached retrieval, reranking, extraction, and reflection
artifacts where their complete cache identity matches. Before any uncached
model work, record expected provider calls, GPU work, token exposure, latency,
cost, and artifact destinations.

Compare the new treatment against the same cases' recorded first-treatment
trace. Record:

- whether an answer was returned;
- evidence status;
- citation closure;
- answer correctness where a reliable label can be established;
- first evidence-loss point: retrieval, document selection, extraction,
  reflection, linkage, or genuine contradiction;
- searches and selected documents;
- repeated-query and repeated-document rates;
- relevant-fact gain per search;
- subresearcher and delegation-wave counts;
- tokens, latency, provider calls, cache hits, and cost; and
- whether each budget extension satisfied its progress prerequisite.

After the policy is frozen, evaluate it on fresh English questions. Do not use
the development cases as unbiased treatment evidence.

## Retain or reject criteria

Retain the budgeted-subresearcher design only if it:

- returns a best answer for every successfully processed case;
- preserves exact citation closure for supported claims;
- recovers at least one previously missing decisive fact or linkage with a
  valid citation;
- reduces repeated no-progress searches or irrelevant document reads;
- obeys every local and global budget; and
- provides enough improvement to justify its incremental calls, latency, and
  cost.

Reject or simplify it if subresearcher delegation merely redistributes the
same broad queries, accumulates generic facts, or increases cost without
recovering decisive evidence.

## Privacy and artifact handling

Plaintext questions, raw documents, facts, evidence packets, generated
answers, provider responses, and traces remain under ignored private artifact
roots and the configured private Hugging Face Bucket. Committed evidence is
limited to sanitized aggregates and reviewed experiment conclusions. Cache
keys and logs must never include credentials or authorization material.
