# Approach history and retained lessons

This is the paper-facing map of the major approaches. Detailed measurements
remain in the linked experiment records.

## 1. Retrieval foundation

The retained retrieval baseline used native-language questions,
`Qwen/Qwen3-Embedding-8B`, 2,048-token passages with 256-token overlap, and
`Qwen/Qwen3-Reranker-0.6B`. Early studies rejected English translation as the
primary query path, 4,096-token passages, a permanent dual-index ensemble,
always-on query planning, and nuggetization as the default answer path.

Evidence:

- [Retrieval baseline](../../reports/experiments/mast-multilingual-qwen-retrieval-baseline-v1/notes.md)
- [Planning evaluation](../../reports/experiments/mast-issue7-planning-eval-expansion-v1/notes.md)
- [Grounded nuggetization](../../reports/experiments/mast-issue14-grounded-nuggetization-v1/notes.md)
- [Experiment ledger](../../experiment.md)

## 2. Single-pass Luna reader baseline

Each case ran one untouched native-language search, reranked 500 candidates,
sent the top 50 passages to a question-aware Luna reader, then used a separate
answer stage. It completed all 1,050 query-language rows and produced the first
full submission candidates. It also exposed the architectural limitation that
one search frequently left material evidence needs unresolved.

Retained lessons:

- preserve the original source-language query;
- use a reader to keep the answer stage from consuming a raw passage dump;
- retain source spans and validation status;
- structural citation validity does not establish answer correctness or clue
  coverage.

Evidence:

- [Visual and method](../luna-reader-baseline.md)
- [Results and limitations](../../reports/experiments/mast-luna-reader-baseline-v1/notes.md)
- [Reviewed artifact snapshot](../../submissions/mast-2026/luna-reader-baseline-v1-artifact-v2/README.md)

## 3. Custom bounded subresearchers

The next experiments added multiple focused workers, repeated retrieval,
isolated document extraction, compact handoffs, evidence obligations, and
explicit budgets. These experiments showed that focused recovery could find
new facts while keeping raw documents out of the lead context. They also
accumulated custom controller rules, fragile state reconstruction, rigid
candidate and numeric structures, and low document yield.

Retained lessons:

- isolate full-document reading;
- return compact evidence with uncertainty;
- delegate narrow needs rather than the whole puzzle;
- make budgets configurable and preserve partial work;
- do not let host rules attempt to decide semantic correctness.

Rejected or demoted elements:

- hard-coded entity, date, location, and numeric-constraint classes;
- a host progress formula as the primary stopping decision;
- automatically reading only the first few ranked documents;
- rebuilding a stateless lead packet on every turn;
- promoting the fixed-500 dense recovery path as the default.

Evidence:

- [Budgeted subresearcher trial](../../reports/experiments/mast-budgeted-subresearcher-english-v1/notes.md)
- [Fixed-500 regression](../../reports/experiments/mast-fixed500-agentic-english-regression-v2/notes.md)
- [Generic evidence contract](../../reports/experiments/mast-generic-evidence-contract-v1/notes.md)
- [English agentic phase closure](../../reports/experiments/mast-english-agentic-phase-closure-v1/notes.md)

## 4. Stable passage-first search and document interfaces

Retrieval and ranking moved fully to passage level: 128 dense passages plus up
to 32 positive BM25 passages are deduplicated, the union is reranked, and only
then grouped by document for presentation. The search response returns up to
ten documents with up to three snippets each. A separate complete-document
operation supports isolated reading.

This backend became the stable evidence interface shared by experimental
research harnesses. It was deployed through RunPod load-balanced serverless
workers and later through image-based Pods for high-concurrency full runs. The
full-run traces do not record an immutable image and corpus-release digest for
every Pod, so identical backend identity across all Pods cannot be claimed.

Evidence:

- [Backend contract](../runbooks/browsecomp-plus-adapter.md)
- [Passage-first canary](../../reports/experiments/mast-serverless-passage-first-canary-v1/notes.md)
- [Serverless five-query canary](../../reports/experiments/mast-serverless-retrieval-canary-v3/notes.md)

## 5. Deep Agents and LangGraph final system

The final architecture replaced the custom orchestration loop with
`deepagents==0.7.18` on LangChain and LangGraph. Deep Agents owns the model/tool
loop, isolated subagents, lead conversation state, summarization, filesystem
offload, and checkpoint-compatible graph execution. Project code remains a
thin layer for configuration, retrieval/document adapters, the isolated
reader, budgets, tracing, final packet construction, and benchmark export.

The final run used a persistent lead thread with `/research/brief.md`, narrow
focused assignments, model-directed document selection, complete-document
reader isolation, multiple waves, and a one-way tool-free English finalizer.

Retained lessons:

- persistent state plus a compact brief is safer than rebuilding context;
- the lead should receive reports, never raw documents or researcher
  transcripts;
- document selection must remain model-directed across the complete ranked
  payload;
- a reader should preserve source meaning and uncertainty without forcing the
  focused researcher to repeat extraction;
- hard ceilings should force best-effort finalization rather than dropping a
  case;
- context compaction must be measured through traces rather than assumed;
- detailed append-only events are essential for diagnosing provider failures,
  retries, latency, costs, and nondeterministic outcomes.

Evidence:

- [Design](../superpowers/specs/2026-09-25-deep-agents-browsecomp-design.md)
- [Executed configuration](../../configs/browsecomp-deep-agent-luna-spike.yaml)
- [Context-tuning canary](../../reports/experiments/2026-09-26-deep-research-context-tuning-canary.md)
- [Full-run record](../../reports/experiments/mast-agentic-deep-research-full-v1/notes.md)
- [Trace release](https://github.com/npatta01/multilingual_agentic_search_2026/releases/tag/mast-agentic-traces-2026-09-26)

## Comparison boundary

The records support comparisons of architecture, coverage indicators, tool
use, latency, tokens, failures, and reported cost. They do not yet support a
claim that one approach has higher answer accuracy across the private holdout.
That comparison requires organizer scores or a separately defined external
evaluation.
