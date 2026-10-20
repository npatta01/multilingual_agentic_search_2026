# Deep Agents BrowseComp Research Design

**Status:** implemented; this document records the design intent

The authoritative as-built evidence map is
[`docs/paper-evidence/README.md`](../../paper-evidence/README.md). In
particular, the full-run traces preserve structured events, findings, packets,
answers, timing, tokens, costs, and failures, but not the exact complete
message payload and response text for every intermediate model call. Read the
full-run reproduction boundary before treating a design requirement below as
an observed artifact property.

**Date:** 2026-09-25

## Objective

Build a new agentic BrowseComp-Plus research path on top of the retrieval and
document HTTP interfaces already merged into `origin/main`. Replace the custom
thin-controller research loop with the maintained Deep Agents harness while
preserving the competition-specific invariants, detailed private traces, and a
one-way best-effort finalizer.

The experiment succeeds when a clean implementation can run 10–30 previously
consumed queries of varied language and difficulty, reveal its complete
trajectory and cost, and produce an English answer for every case without
reintroducing the failures recorded by the thin-controller experiments.

## Starting point

Implementation starts in a fresh worktree and branch from
`origin/main@5fd85a814105023cf7fb87e697812654081c07c5`. The detached
`codex/thin-controller-cache-diagnostics` worktree is historical evidence. Its
uncommitted controller changes are not a base for the new path.

Retain these `main` capabilities:

- the full-corpus Qwen dense and BM25 passage retrieval service;
- passage-level reranking followed by document grouping;
- the RunPod load-balanced, scale-to-zero HTTP service;
- the public `search` and complete-document interfaces and their strict HTTP
  contracts;
- content-addressed L1/L2 caches and provider-response cache identity;
- the supported research-runner preflight, artifact, and result conventions;
- the existing single-pass Luna submissions as a comparison baseline.

Do not migrate the custom controller's typed candidate, numeric-constraint,
evidence-obligation, conflict, or stopping-rule machinery. Keep historical code
available for replay until the new path is evaluated; removal is a later,
separate decision.

## Lessons carried forward from the thread

| Observed failure or concern | Design response |
| --- | --- |
| The official canary and the tested one-off serverless harness diverged. | One committed runner owns local replay and live execution; every result records its backend and revisions. |
| The original source-language query was sometimes altered or bypassed. | The search adapter rejects any first search that is not byte-for-byte the original question. Later queries remain model-directed. |
| The lead was polluted by passages, documents, reader transcripts, and repeated metadata. | Every focused researcher is an isolated Deep Agents subagent. The lead receives only its report. |
| The lead could lose whether an early doubt was later resolved. | One LangGraph thread persists the lead conversation, while the lead maintains a compact Markdown research brief with resolved findings, uncertainties, attempted paths, and open needs. |
| A rebuilt packet and custom compaction deleted useful state or duplicated it until final prompts overflowed. | Use Deep Agents summarization and filesystem offload; retain the compact research brief as explicit working memory. Do not rebuild a second custom message history. |
| The controller automatically read only the first three results and missed a relevant document at rank seven. | The focused researcher sees the complete ranked search payload and chooses which returned document IDs to read. The host validates only that selected IDs came from search. |
| Early reader implementations emitted invalid schemas, required repairs, and overstated evidence. | Reuse only the later validated two-stage isolated reader: exact-excerpt selection, host resolution, then source-close findings. The focused researcher receives its compact output rather than the full document. |
| Full-document reads and model calls were confused with retrieval deadlines. | HTTP retrieval gets a transport timeout; model inference uses its own provider timeout. No shared document-read deadline cancels reasoning. |
| Hard-coded domain rules accumulated for entities, dates, locations, and numeric constraints. | Prompts tell the model to preserve uncertainty and distinguish support, conflict, and unresolved information. The host enforces identity, provenance, budgets, and schemas only. |
| Search activity was mistaken for progress, producing 30-search loops. | The lead decides semantic progress. The host supplies usage and hard ceilings, then forces best-effort finalization at a ceiling. No custom evidence-progress formula decides correctness. |
| Low output ceilings and low reasoning caused incomplete or malformed work. | Model, reasoning, and output allowances are configuration. Researchers default to medium reasoning, the lead to high, and final generation is not constrained by an artificially small output cap. |
| The finalizer sometimes returned the source language, abstained with an invalid empty value, or overflowed on duplicate metadata. | A separate tool-free finalizer receives one compact packet, must answer in English, and always returns its best supported answer. It cannot ask the lead for more work. |
| Failures lost their transport or validation category at controller exits. | Every model, tool, subagent, compaction, cache, and terminal event is written to the private trace with a typed outcome. |
| Costs were discovered after long runs and cached-token use was invisible. | Capture input, output, reasoning, and cached tokens plus reported and conservatively estimated cost for every call and stage. |
| A zero-call startup failure was displayed as a $6 charge because a conservative reservation was mistaken for spend. | Record provider-reported spend, estimated spend, unknown-cost reserve, and call count as separate fields. Zero dispatched calls report zero model spend. |
| Application-cache replay worked, while provider-reported cached prompt tokens remained zero in the reader trial. | Treat prompt caching as measured optimization rather than an assumption. Preserve the validated application cache and record provider cached-token counts independently. |
| Public Hugging Face cache visibility and write authentication were misconfigured. | Preflight validates bucket identity, public visibility, cache namespace, read behavior, and authenticated write behavior before a live cohort. |
| Component tests passed while the real runnable path was wrong. | Offline tests invoke the same canonical runner and constructed agent used live, with fake model and fake HTTP tools. A wiring assertion records the actual backend classes. |
| RunPod `/ready` passed while `/search` returned `SEARCH_DEPENDENCY_FAILED`. | Live preflight requires one real search and one real document read; readiness alone never opens a paid cohort. |
| Serverless was accidentally restricted to H200 capacity in one volume region. | Preflight records the effective GPU pool and verified cache regions. Preserve the widened compatible GPU pool and multi-region cache rather than relying on a generic stock display. |
| A manually prepared Pod drifted from the serverless image and environment. | Any diagnostic Pod is generated from the endpoint's pinned image and effective environment, then compared after creation. Slow Pod startup is not treated as evidence that serverless failed. |
| One researcher chose not to read an available document, and a host fallback falsely said quotes were retained. | A no-read report must say no document evidence was collected, preserve the unresolved assignment, and cite nothing. The host never invents a positive evidence message. |

## Architecture

```text
original multilingual question
            │
            ▼
  canonical Deep Agents runner
            │
            ▼
   lead researcher (high reasoning)
   persistent thread + compact brief
      │       │       │
      ▼       ▼       ▼
 focused   focused   focused       isolated subagent contexts
 researcher researcher researcher
      │       │       │
      ├──── search(query) ─────────► RunPod retrieval service
      │       complete ranked snippets
      │
      └──── read_document(docid, focused question)
                         │
                         ▼
                 isolated reader tool
                 complete corpus document
                 exact excerpts → source-close findings
      │
      ▼
 compact report: findings, document IDs, uncertainty,
 attempted searches, and remaining gaps
      │
      └────────────────────────────► lead context
                                      │
                           enough evidence or hard ceiling?
                              │ no                 │ yes
                              └── another wave     ▼
                                               final packet
                                                   │
                                                   ▼
                                      one-way tool-free finalizer
                                                   │
                                                   ▼
                                         concise English answer
```

## Harness choice and dependency boundary

Pin the current documented Deep Agents Python release (`deepagents==0.7.18`)
and its resolved LangChain/LangGraph dependencies in `uv.lock`. Construct models
explicitly through the OpenRouter provider integration. The pinned version has
built-in OpenRouter provider profiles, isolated `task` subagents, automatic
summarization, filesystem offload for large tool results, checkpointer support,
and middleware hooks.

Deep Agents owns:

- the model/tool loop;
- isolated synchronous subagents;
- lead conversation state;
- tool-result offload and context summarization inside every agent context;
- LangGraph checkpoint/resume;
- parallel tool and subagent execution supported by the harness.

Project code owns only:

- configuration and prompt loading;
- adapters for the existing HTTP `search` and `get_document` contracts;
- the already validated isolated-reader boundary around `get_document`;
- the first-search invariant and returned-document authorization;
- run preflight and hard budgets;
- private trace and cost normalization;
- final packet construction and one-way answer serialization;
- benchmark input/output formatting.

Do not adopt the DeerFlow application, a hosted LangSmith deployment, or a
second orchestration framework for this experiment.

## Configuration and prompts

All result-affecting settings live in a versioned YAML configuration. Prompts
live in separate Markdown files. Python contains no model-specific role names,
competition questions, or long prompt literals.

Initial configurable values are:

```yaml
models:
  lead:
    provider: openrouter
    reasoning: high
  researcher:
    provider: openrouter
    reasoning: medium
  finalizer:
    provider: openrouter
    reasoning: high

research:
  max_researcher_assignments: 10
  max_parallel_researchers: 2
  max_searches: 120
  max_document_reads: 200
  max_model_calls: 600
  reserve_finalizer_calls: 2
  reserve_finalizer_cost_usd: 1.00
  max_model_cost_usd: 12.00

researcher:
  max_model_turns: 32
  max_searches: 12
  max_document_reads: 30

reader:
  max_parallel_reads: 4
  overflow_window_tokens: 48000
  overflow_window_overlap_tokens: 2048
```

These are safety ceilings, not targets or prepaid allocations. The normal round
has one researcher. The lead uses two in parallel only when the open needs are
independent. A round may contain up to four assignments when configuration and
the remaining global budget permit it, but only two run concurrently by
default. This favors sequential depth over speculative breadth.

A delegation round is not a search round. One focused researcher may make
several search/read decisions inside its isolated task. Twenty delegation
rounds therefore leave room for difficult cases without requiring twenty
researchers or spending the full budget. Exhausting any global ceiling closes
research tools and invokes the reserved finalizer; it never drops the case
without an answer.

One search currently returns up to ten grouped documents. A researcher may read
all ten when the snippets indicate that they are relevant and still has twenty
reads for later searches. Document reads are therefore limited across the whole
assignment rather than artificially limited below one result set.

Document-reader concurrency is separate from focused-researcher concurrency.
One focused researcher can request reads for ten selected documents; up to four
isolated reader calls run concurrently by default and the remainder queue. This
reduces latency without creating extra researchers or exposing raw documents to
the focused researcher's context.

Reader model calls have a separate per-read allowance. They count against the
global cost and model-call ceilings but do not consume the focused researcher's
32-turn or $1.50 agent allowance. The global budget always withholds two
finalizer calls and $1 from research. A researcher that reaches its local
budget returns its partial report; the lead can then stop, refine the
assignment, or delegate the remaining need under the global budget.

Prompts have four responsibilities:

1. **Lead:** understand the complete original question, delegate focused briefs,
   update the research brief, decide whether information is sufficient, and
   produce a compact final packet.
2. **Focused researcher:** receive the original question plus one focused brief,
   use search and isolated-reader tools, distinguish source statements from
   inference, preserve uncertainty, and return a compact report.
3. **Compaction:** preserve the original question, resolved findings, material
   uncertainty, open needs, source identities, and attempted paths.
4. **Finalizer:** answer in English from the supplied packet, use the best
   supported answer even when some constraints remain unresolved, and never
   request more research.

The report format is deliberately small and generic: answer-relevant findings,
supporting document IDs and excerpts when useful, uncertainty or conflict,
queries/documents attempted, and remaining gaps. It has no entity-specific or
numeric-specific classes.

## State and context

Each benchmark case gets an independent LangGraph thread, checkpointer key, and
in-memory `StateBackend`. The lead's conversation remains continuous within the
case. Deep Agents may summarize old messages, but raw state remains available
for replay through the checkpointer.

The lead owns `/research/brief.md` in the virtual backend. It is a compact
working note rather than an authoritative rule engine. After a doubt is
resolved, the brief records the resolved finding and its source; obsolete
hypotheses are marked rejected or superseded. The lead sees researcher reports,
not researcher transcripts or raw documents.

Focused researchers are isolated by default and receive:

- the untouched original question and expected English output requirement;
- a clear focused assignment and why it matters;
- current relevant findings and uncertainty only when the lead includes them;
- `search` and `read_document` tools;
- their own conversation, tool results, filesystem offload, and summarization.

They do not inherit the lead's full conversation. Their final report becomes a
normal tool result in the lead conversation and is also present in the trace.

## Retrieval and document tools

`search(query)` forwards the query to the current RunPod HTTP endpoint and
returns the entire configured payload: ranked passage snippets grouped by
document, with document and passage handles. Retrieval and reranking remain at
passage level; grouping happens only for the returned representation.

The first successful search call in a case must equal the original question
exactly. The adapter rejects a different first query before network dispatch.
Follow-up queries may use whatever language or formulation the researcher finds
useful.

The researcher-facing `read_document(document_id, focused_question)` tool may
be called only for an ID returned by one of that researcher's search calls. It
uses the existing HTTP `get_document` operation internally, but the complete
document remains inside the reader tool.

Reuse the generic reader proven on branch `codex/agentic-on-main`: a selector
sees the focused question and complete document and copies exact excerpts; the
host resolves those copies against the source; a private writer sees only the
resolved excerpts and returns source-close findings with their complete
support. The focused researcher sees those findings, exact support, uncertainty,
and reader status. It does not see the raw document or either reader transcript.

Port the reader commits selectively from that branch; do not merge its older
controller. The reader and its validation records are not present in the
current `origin/main` starting point.

The reader was tested on eight saved document pairs ranging through roughly
115,000 characters. It produced 35 findings with no unsupported strengthening
found by two independent semantic reviews, while missing one useful partial
clue. That evidence supports reuse, not a claim of perfect recall.

When a document fits the configured model input allowance, the selector gets
the complete source in one call. If it exceeds that allowance, the adapter
splits the complete source into deterministic overlapping windows, runs the
same selector on every window within the per-read and global budget, resolves
and deduplicates exact excerpts, and invokes one writer over the selected
support. No source region is silently truncated. If the read budget cannot
cover every window, the tool returns a typed partial-read result with the
covered range; it does not claim the document lacks additional evidence.

Deep Agents' automatic filesystem offload still protects unexpectedly large
search or reader outputs. It is a safety mechanism rather than the normal
document-reading path.

## Finalization

The lead finishes by returning a typed final research packet containing:

- the original question;
- proposed answer or answer candidates;
- answer-relevant findings and their document IDs;
- material conflicts and uncertainty;
- unresolved constraints;
- terminal reason and usage.

The finalizer is a separate model invocation with no tools and no route back to
the lead. It receives only this packet and returns a typed English answer,
explanation, citations, and uncertainty. When evidence is incomplete it still
returns the best supported answer. Host validation may perform one schema-only
repair; it may not launch more research or rewrite factual content.

## Tracing, caching, and cost

Write private per-case artifacts under `artifacts/private/`:

- ordered LangGraph/model/tool/subagent/compaction events;
- exact provider requests and responses, compressed and content-addressed;
- search payloads and documents referenced by stable hashes;
- final lead packet and finalizer result;
- per-call latency, finish reason, input/output/reasoning/cached tokens,
  reported cost, estimated cost, and cache status;
- a trajectory summary with calls and duration by role and tool;
- the pinned configuration, prompt hashes, dependency lock hash, code revision,
  endpoint identity, retrieval image, and corpus release.

Use the existing cache-aside store for non-streaming model calls. A complete,
validated response is a hit; partial and malformed responses are never stored.
Trace content remains private even though the configured Hugging Face cache is
intentionally public.

## Failure behavior

- Search and document transport failures become typed tool errors visible to
  the researcher; the run may continue.
- A failed researcher does not erase reports completed by other researchers.
- Context overflow invokes the harness's offload/summarization behavior and is
  recorded. A repeated overflow ends that researcher cleanly.
- Hard ceilings disable further research and preserve reserved finalization.
- Finalizer transport failure may use the one reserved retry. If both attempts
  fail, the host serializes the lead's proposed best-effort answer rather than
  emitting an empty value or placeholder.
- Every exit path writes a terminal trace and attempts endpoint scale-down
  verification.

## Verification and rollout

### Offline gate

Use the production runner with a deterministic fake chat model and fake HTTP
service to verify:

- exact original first query and no network dispatch on violation;
- zero, one, and multiple research waves;
- multiple researchers in early and late waves;
- one-researcher default, two-researcher concurrency, and configurable
  four-assignment rounds;
- one search returning ten relevant documents, all ten selected for isolated
  reading within the same researcher assignment;
- per-researcher exhaustion that returns a partial report without consuming
  reserved finalization;
- complete search payload visibility and model-selected document reads;
- rejection of document IDs not returned by search;
- validated exact-excerpt reader handoff without raw-document exposure;
- a source exceeding one selector context, with complete deterministic window
  coverage or an explicit partial-read status;
- persistent resolved findings after lead summarization;
- partial researcher failure with successful best-effort finalization;
- a researcher that performs no read and returns no citations or false
  evidence-retention message;
- one inexact reader copy that is rejected while valid sibling excerpts remain
  available and the read is marked partial;
- hard budget termination with reserved finalizer capacity;
- one-way, tool-free English finalization;
- complete traces, cached-token accounting, and typed terminal failures;
- canonical-runner construction of the RunPod HTTP tools.

Replay saved thin-controller search/document fixtures through the new tools and
agent state where possible. Replay is a structural test, not an accuracy claim.

### Live progression

1. **Three-case gate:** one easy early-stop case, one known multi-round hard
   case, and one case that previously exposed document-selection or reader
   failure.
2. Inspect every trajectory, compaction event, selected document, final packet,
   cached-token count, latency, and cost before expanding.
3. **Ten-case cohort:** varied difficulty and languages, including known
   baseline successes, failures, and abstentions.
4. Fix structural bugs and replay affected artifacts offline before another
   paid call.
5. **Thirty-case cohort:** run only if the ten-case cohort has no unexplained
   terminal errors, missing traces, cross-case contamination, or runaway calls.
6. Compare answers with the saved Luna baseline and manually adjudicate a
   stratified sample. Do not call answer agreement an organizer accuracy score.

Each live cohort has an explicit preflight with expected cache misses, maximum
provider calls, maximum spend, artifact destination, endpoint identity, and
teardown command. Preflight must execute `/search` and `/read`, record the
effective serverless GPU pool and cache-volume region, and reject a deployment
that merely reports ready. Confirm the RunPod endpoint has `workersMin=0` and
verify no active worker or pod remains after the cohort.

If a Pod is used for SSH diagnosis, construct it from the same pinned image and
effective environment as serverless and verify parity before interpreting its
behavior. The earlier thread demonstrated a successful serverless canary after
roughly 140 seconds of startup, while the synchronized Pod remained in slow CPU
corpus initialization. The Pod is therefore a diagnostic fallback, not the
default execution path.

## Acceptance criteria

- The committed runner and the tested runner are the same entry point.
- Every case's first search is the exact original source-language question.
- The lead receives no raw document or focused-researcher transcript.
- One researcher is normal; independent needs may use two concurrently, and
  the configured assignment ceiling may be raised to four.
- Hard cases can use up to twenty delegation rounds by default, while global
  search, read, model-call, and cost ceilings remain authoritative.
- The lead retains resolved findings across later waves and compaction.
- Researchers choose documents from the complete returned search payload.
- The validated isolated reader returns exact source support and source-close
  findings; there is no verifier agent or iterative reader-repair loop.
- Every completed case produces a nonempty English best-effort answer.
- The finalizer has no tools and cannot return work to the lead.
- Every call reports latency, tokens, cached tokens, cache status, and cost or a
  typed reason those values are unavailable.
- Actual spend, estimated spend, and unknown-cost reserve cannot be confused in
  artifacts or summaries.
- Offline verification passes before any paid cohort expands.
- Live results and trajectories are reviewed at 3 and 10 cases before 30.
- RunPod is configured for scale-to-zero and teardown is verified after use.

## Documentation evidence

- Deep Agents Python reference, version and `create_deep_agent` contract:
  <https://reference.langchain.com/python/deepagents/deepagents>
- `create_deep_agent` state, checkpointer, store, and subagent parameters:
  <https://reference.langchain.com/python/deepagents/graph/create_deep_agent>
- automatic large-tool-result filesystem offload:
  <https://reference.langchain.com/python/deepagents/middleware/filesystem>
- YAML/JSON-backed harness profiles and prompt/tool configuration:
  <https://docs.langchain.com/oss/python/deepagents/profiles>
- current Deep Agents architecture and middleware behavior:
  <https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md>

## Out of scope

- changing dense retrieval, BM25 weighting, reranker, passage sizes, or corpus;
- replacing the verified RunPod service;
- copying DeerFlow, GPT Researcher, or the archived Open Deep Research graph;
- a general production agent platform, UI, hosted deployment, or long-term user
  memory;
- deleting historical controller code before the comparative experiment;
- opening the competition holdout during development.
