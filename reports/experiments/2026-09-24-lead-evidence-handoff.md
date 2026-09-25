# Lead evidence handoff correction

Status: active PR experiment; offline behavior verified, live answer quality
unverified because the bounded RunPod attempt never reached a query.

## Decision

Keep the existing passage retrieval, Qwen reranker, focused researchers, and
isolated full-document reader. Have each researcher's existing synthesis select
up to eight decisive validated quote IDs for the lead by default. The lead can
now request `inspect_report` for any report with unseen validated quotes or
archived analysis; the next decision receives that report with no new search
or document read. Inspected reports remain visible until the lead records a
current source-linked research note. The finalizer still receives the complete
evidence.
Candidate summaries remain analysis; only quote records count as source evidence.
The default handoff adds no model call; inspection adds a lead call only when
requested and is charged against the existing shared model budget.
The lead model has no persistent conversation thread. Each decision receives
the original question. Before a current note exists, it also receives the
initial brief and compact reports. After the lead returns a valid source-linked
note, subsequent decisions receive that note, its exact supporting quotes,
uncovered/new reports, and a catalog of explicitly covered report IDs. The
initial unresolved needs leave the active packet only when the note marks that
brief reviewed. Empty or ungrounded notes do not archive reports; older
analysis can be reopened even when its quotes are already in the note. Raw
search packets and full documents are not added to lead context. This change
is offline-tested but its answer-quality effect is not established by a live trial.

The private canary trace now records provider-reported prompt/output tokens,
cached prompt reads, cache writes, cache discount when supplied, and total
reported cost per model operation. `cache_usage_reported_calls` distinguishes
missing provider cache detail from a measured zero. App-level exact-response
cache hits remain a separate counter. The previous live traces did not capture
provider cache details, so realized prompt-cache savings are still unknown.
The local gate for this update passed: 905 tests passed and one skipped when
the project virtualenv was on `PATH`. No paid model call or RunPod job was
started for this update.

## Primary-source comparison

| Source | Established mechanism | Relevance and limit |
| --- | --- | --- |
| [Anthropic multi-agent research](https://www.anthropic.com/engineering/multi-agent-research-system) | Specialized subagents investigate independently and condense findings for a lead; citation work uses source documents. | Direct design analogue. It does not establish that our prompt or quote count is optimal. |
| [Anthropic context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | Working context is curated as an agent accumulates data; focused subagents keep separate contexts. | Supports a selective handoff rather than replaying every extract. |
| [Anthropic contextual retrieval](https://www.anthropic.com/engineering/contextual-retrieval) | Dense and lexical retrieval, deduplication, reranking, then selected chunks; reranking and context size must be evaluated together. | Our service already has these stages. Its reported gains are on Anthropic's datasets, not this corpus. |
| [BrowseComp-Plus paper](https://arxiv.org/abs/2508.06600) | A fixed corpus separates retriever quality from agent behavior; stronger dense retrieval reduced follow-up calls in its experiments. | Requires measuring retrieval and agent failures separately. It does not justify replacing our reranker based on the current traces. |

## 2026 architecture check

| Source and date | Mechanism and evidence | Implication for this branch |
| --- | --- | --- |
| [Argus, May 2026](https://arxiv.org/abs/2605.16217) | A Navigator tracks missing evidence and dispatches Searchers; the paper reports gains across eight benchmarks and a bounded Navigator context. This is a research system with jointly trained agents, not a drop-in component. | Our lead/researcher split is directionally similar. The decisive gap to test is whether a selected quote packet preserves the missing evidence needed for the next assignment. Do not implement an evidence graph solely from this paper. |
| [AgentIR, March 2026](https://arxiv.org/abs/2603.04384) | A retriever embeds the agent's reasoning with its query and reports BrowseComp-Plus gains over conventional retrieval. This is a trained retriever comparison. | Our current failures do not isolate retrieval quality. Measure whether relevant passages were retrieved before considering a new retriever. |
| [LangChain context modes, September 2026](https://www.langchain.com/blog/organizing-context-in-a-multi-agent-harness) | Isolated workers keep intermediate context out of the supervisor; forked workers can reuse context when rediscovery is expensive. This is framework guidance, not benchmark proof for our task. | Keep isolated document readers and compact lead handoffs. Pass each focused researcher a sufficient brief and source pointers; copying every raw read into the lead would undo the isolation. |
| [BrowseComp-Plus on ClimbMix, August 2026](https://arxiv.org/abs/2608.20317) | On a much larger corpus, evidence recall fell sharply and agents issued more searches even when answers remained derivable from supplied evidence. This is a different corpus, not a result for ours. | Separate missing retrieval from missed reading, lost handoff, and premature stopping in every trial. Search count alone cannot diagnose the failure. |

The eight-quote default is configurable, not an information ceiling. The
live evaluation must record which validated quotes were retained, selected for
the lead, subsequently inspected, used in the lead's decision, and cited in
the final answer. In
particular, inspect whether a decisive quote was omitted before an incorrect
stop or repeated assignment. Keep the host's provenance and budget checks;
let the model decide research direction and evidence relevance. No new
framework, retriever, or hand-coded fact taxonomy is warranted by these
sources alone.

## Current trace and offline gate

The prior completed `hi-354` run sent 189 worker quotes across six reports; its
largest lead request had 74,231 input tokens. `ar-684` sent 173 worker quotes
across five reports; its largest lead request had 67,610 input tokens. The
interrupted `bn-679` run reached 120,679 input tokens in a lead call. These are
provider-reported token counts from ignored local traces, not estimates.

A zero-network replay of the completed report structures through the new lead
packet builder reduced the JSON user-message size from 270,750 to 109,388
characters for `hi-354` (59.6%) and from 224,111 to 68,272 for `ar-684`
(69.5%). These old reports lacked researcher-selected IDs, so the compatibility
path used their assessment-linked IDs. A live researcher will instead select
IDs in its existing synthesis call. Character reduction is not an accuracy or
token-cost result.

The control tests assert that the lead initially sees only selected validated
quotes, assessments cannot cite hidden quote IDs, and the finalizer still sees
all retained quotes. A subsequent zero-network controller test exercises
`inspect_report`: the lead opens withheld source-linked evidence, cites it, and
the inspection adds no search. Invalid report requests are rejected. The
remaining live question is whether the model chooses useful quotes or requests
inspection when needed on difficult multilingual cases, and whether this
changes search, cost, latency, or answer quality. Do not promote the handoff
on packet size or offline behavior alone.

Verification at the branch revision implementing this change: 901 local tests
passed, one skipped; changed-file Ruff and `git diff --check` passed. A
zero-network test traversed the canonical `build_live_controller` wiring from
search through researcher-selected evidence, lead decision, and final answer.
The endpoint-ready deadline is reduced from 30 to five minutes so a throttled
worker yields an explicit startup failure instead of consuming a case's entire
supervisor window. It does not alter search or reasoning behavior after ready.

## Bounded live attempt, 2026-09-24

The planned order was `ar-684` then `bn-679` on the existing EU-NL-1 HTTP
load-balanced serverless endpoint, with a $1.50 model cap per case, a $3 total
model cap, and a 45-minute stage ceiling. `ar-684` failed the endpoint-ready
stage after 300.137 seconds. The trace records no model operations, search, or
read. `bn-679` did not start. The batch supervisor reported a $1.50 case
charge, but that is a budget reservation for an incomplete case, not measured
provider spend. Any RunPod startup billing must be checked separately. On
exit the endpoint had workersMin=0, workersMax=1, zero workers in every health
state, and zero queued or running jobs. No further capacity retries were made.

This attempt validates the startup fail-fast path and scale-to-zero teardown,
not researcher quote selection or answer quality. The next meaningful live
comparison needs a ready retrieval worker and should inspect selected quote
IDs, omitted relevant evidence, lead decisions, final answer, and provider
tokens on multiple difficult cases before merging this behavior.
