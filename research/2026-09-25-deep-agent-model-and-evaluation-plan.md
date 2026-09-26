# Deep-agent model and evaluation recommendation

Date: 2026-09-25

## Decision

Use a tiered OpenAI model family through OpenRouter:

| Stage | Initial model | Reasoning | Notes |
| --- | --- | --- | --- |
| Dense retrieval | Qwen3-Embedding-8B | n/a | Keep the frozen service. |
| Passage reranking | Qwen3-Reranker-0.6B | n/a | Keep the frozen service. |
| Lead researcher | GPT-6 Sol | high | Coordination and stopping require more capability than bulk reading. |
| Focused researchers | GPT-6 Luna | medium | Most calls; tool use, search refinement, and compact reporting. |
| Reader selector | GPT-6 Luna | medium | Compare against validated GPT-5.6 Luna before promotion. |
| Reader writer | GPT-6 Luna | medium | Source-close compression over host-validated excerpts. |
| Conversation summarization | GPT-6 Luna | medium | Cheap, explicit model separate from the lead. |
| Finalizer | GPT-6 Sol | high | One tool-free call; exact English answer quality matters. |
| Schema repair | Same model as failed stage | unchanged | One retry only; no hidden cross-model behavior change. |

Do not put a judge in the production answer path. Use GPT-6 Astra only as a
paired lead-model challenger on the hardest cached cases. Promote Astra to the
lead only if it materially improves trajectories or answers enough to justify
roughly five times Sol's token price.

Pin canonical model revisions in experiment records. Keep aliases only in
human-readable configuration.

## Current public catalog facts

OpenRouter's 2026-09-25 public model catalog reports:

| Model | Context | Max completion | Input / output per million tokens |
| --- | ---: | ---: | ---: |
| GPT-6 Luna | 1.05M | 128K | $0.10 / $0.50 |
| GPT-6 Sol | 1.05M | 128K | $2 / $10 |
| GPT-6 Astra | 1.05M | 128K | $10 / $50 |
| Claude Sonnet 4.6 | 1M | 128K | $3 / $15 |
| Claude Opus 4.6 | 1M | 128K | $5 / $25 |
| Gemini 3.1 Pro Preview | 1.048M | 65,536 | $2 / $12 |

All listed GPT-6 tiers expose tool calling, structured outputs, and configurable
reasoning in the OpenRouter catalog. GPT-6 is not yet included in the published
Deep Agents evaluation table, so local tool-use and summarization smoke tests
remain required.

## Why this split

- Anthropic reports that model choice, token usage, and tool calls dominate its
  BrowseComp variance, and its production research system uses a stronger lead
  with cheaper subagents.
- Anthropic also recommends scaling agent count and tool calls to query
  complexity rather than always launching a wide team.
- Deep Agents explicitly supports a different model per isolated subagent and a
  separate model for summarization middleware.
- Our validated reader already worked with GPT-5.6 Luna on eight saved pairs,
  including a roughly 115,000-character document. GPT-6 Luna is a promising
  cheaper replacement, but the new revision must reproduce that result before
  replacing the validated reader model.
- Astra in every lead turn can dominate the run cost as the persistent lead
  context grows. Sol is the default; Astra is an evidence-driven upgrade.

## Required evaluation

### Model checks using cached documents and retrieval

1. Replay 12 question/document pairs spanning at least six languages and short,
   medium, and long sources through GPT-5.6 Luna and GPT-6 Luna. Compare exact
   excerpt validity, finding support, missed useful clues, malformed outputs,
   latency, tokens, cached tokens, and cost.
2. Replay 10 known-hard research cases with fixed cached tool responses. Compare
   GPT-6 Sol and GPT-6 Astra as the lead while holding Luna researchers/readers
   constant. Inspect delegation, repeated work, stopping, retained findings,
   final packets, and answers.
3. Replay at least 20 saved final packets through Luna and Sol. Keep Sol if Luna
   loses answer precision, English-output compliance, or uncertainty fidelity.

These component comparisons do not require a live RunPod retrieval worker.

### End-to-end live query gate

Use 30 unique queries total, not 3 + 10 + 30 separate queries:

1. First 3: infrastructure and complete-trajectory gate.
2. First 10: varied difficulty and language families; inspect every trace.
3. Full 30: include at least one query from each of the 21 benchmark languages,
   plus nine known-hard or previously failed cases.

Thirty cases give a 95.8% chance of observing at least one defect whose true
per-query frequency is 10%. Sixty cases raise the analogous coverage to 95.4%
for a 5% defect. With the current deadline, 30 is the minimum practical gate;
use 60 only if the 30-case run is clean and time permits before the 1,050-case
full run.

The 3- and 10-case stages are prefixes of the 30-case cohort. Stop expansion on
an unexplained harness error, missing trace, raw-document leak, invalid support,
wrong output language, repeated no-yield loop, or failure to finalize.

## Full-run cost envelope

The two tracks contain 1,200 submission rows but only 1,050 unique queries;
Bangla, Hindi, and Tamil overlap and their completed case artifacts should be
reused rather than regenerated.

The earlier GPT-5.6 Luna single-pass baseline used about 128.98 million prompt
tokens and 2.19 million completion tokens across the 1,050 cases and cost
$34.57 in model calls plus $15.68 compute. At current GPT-6 Luna prices, the
same token volume would cost about $14 before compute. Agentic research spends
more tokens, while Sol lead calls cost twenty times Luna per token.

Planning envelopes, to be replaced by measured 30-case trace data:

| Configuration | Representative model cost per unique query | 1,050-query model cost | Retrieval compute | Planning total |
| --- | ---: | ---: | ---: | ---: |
| Luna lead, Luna workers, Sol finalizer | $0.07–$0.15 | $75–$160 | $20–$60 | $95–$220 |
| Sol lead and finalizer, Luna workers/readers | $0.20–$0.40 | $210–$420 | $20–$60 | $230–$480 |
| Astra lead, Luna workers/readers | $0.80–$2.00 | $840–$2,100 | $20–$60 | $860–$2,160 |

The recommended quality configuration is the middle row. Do not use Astra as
the default full-run lead without a large measured quality gain. The current
$12 per-query emergency ceiling is not an aggregate run budget: multiplied by
1,050 it would allow $12,600. Before the full run, derive a lower soft per-case
budget and an aggregate hard cap from the 30-case p50, p90, and maximum observed
costs, while retaining reserved finalization.

Run cases concurrently enough to keep one warm RunPod worker productive, reuse
cached search/read/model results, and process each overlapping track query only
once. Record model and infrastructure spend separately.

## Evidence matrix

| Claim | Source | Strength and limitation |
| --- | --- | --- |
| Current model context, pricing, tool and reasoning support | OpenRouter public model catalog, retrieved 2026-09-25 | Direct current catalog; provider behavior still needs a smoke test. |
| Different Deep Agents subagents may use different models | LangChain Deep Agents model and subagent documentation | Official harness contract. |
| Summarization middleware accepts a separate model | LangChain built-in middleware documentation | Official middleware contract. |
| Strong lead plus cheaper workers can improve BrowseComp-like research | Anthropic multi-agent research engineering report, 2025 | Production report from one vendor, not proof for our corpus or model family. |
| Search/fetch is the expected interface for research over private data | OpenAI deep-research API guide | Official interface guidance; our custom harness uses generic tool calling rather than the specialized deep-research model. |

## Sources

- https://openrouter.ai/api/v1/models
- https://docs.langchain.com/oss/python/deepagents/models
- https://docs.langchain.com/oss/python/deepagents/subagents
- https://docs.langchain.com/oss/python/langchain/middleware/built-in
- https://www.anthropic.com/engineering/multi-agent-research-system
- https://developers.openai.com/api/docs/guides/deep-research
