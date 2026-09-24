# Lead evidence handoff correction

Status: active PR experiment; offline behavior verified, live answer quality
unverified because the bounded RunPod attempt never reached a query.

## Decision

Keep the existing passage retrieval, Qwen reranker, focused researchers, and
isolated full-document reader. Have each researcher's existing synthesis select
up to eight decisive validated quote IDs for the lead. The controller retains
all validated quotes, and the finalizer still receives the complete evidence.
Candidate summaries remain analysis; only quote records count as source evidence.
This addresses the observed lead-context growth without an extra model call or
candidate-specific host inference.

## Primary-source comparison

| Source | Established mechanism | Relevance and limit |
| --- | --- | --- |
| [Anthropic multi-agent research](https://www.anthropic.com/engineering/multi-agent-research-system) | Specialized subagents investigate independently and condense findings for a lead; citation work uses source documents. | Direct design analogue. It does not establish that our prompt or quote count is optimal. |
| [Anthropic context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | Working context is curated as an agent accumulates data; focused subagents keep separate contexts. | Supports a selective handoff rather than replaying every extract. |
| [Anthropic contextual retrieval](https://www.anthropic.com/engineering/contextual-retrieval) | Dense and lexical retrieval, deduplication, reranking, then selected chunks; reranking and context size must be evaluated together. | Our service already has these stages. Its reported gains are on Anthropic's datasets, not this corpus. |
| [BrowseComp-Plus paper](https://arxiv.org/abs/2508.06600) | A fixed corpus separates retriever quality from agent behavior; stronger dense retrieval reduced follow-up calls in its experiments. | Requires measuring retrieval and agent failures separately. It does not justify replacing our reranker based on the current traces. |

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

The control tests assert that the lead sees only selected validated quotes,
assessments cannot cite hidden quote IDs, and the finalizer still sees all
retained quotes. The remaining live question is whether the model chooses the
right eight quotes on difficult multilingual cases and whether this changes
search, cost, latency, or answer quality. Do not promote the handoff on packet
size alone.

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
