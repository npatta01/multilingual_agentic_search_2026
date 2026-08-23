# Paid one-call semantic planner spike

## Summary

The organizer materials do not explicitly prohibit paid or proprietary LLM
APIs. A six-question paid-model spike showed that one strict structured call can
produce a small set of embedding-oriented searches, but the initial prompt was
too permissive: it over-split every question, produced keyword strings, and
occasionally guessed unstated identities or terminology.

A revised prompt performed substantially better. Four of six questions produced
one search and two produced two searches. All six outputs used grammatical
semantic descriptions, and none guessed a specific hidden person, event, title,
or organization. One output still added an unstated technical pathway term, so
the planner is suitable for retrieval evaluation but not yet fully grounded.

## Method

The private sample contained six pinned English questions: two from each route
in the earlier structural audit. Each question received one non-streaming
planning call with a strict JSON schema containing a concise English audit plan
and a variable-length list of source-language search descriptions with English
debug glosses.

The final run used `google/gemini-3.7-flash` through OpenRouter with parameter
enforcement, provider data collection denied, and zero-data-retention routing.
The originally selected `openai/gpt-5.6-luna` route produced five complete,
schema-valid cached outputs before later attempts hit an upstream rate limit.
Because that route did not complete the six-question sample, it was replaced
with Gemini and excluded from the prompt-v1 versus prompt-v2 comparison.

Complete validated responses were stored in an ignored, content-addressed local
cache and subsequently synchronized to the private Hugging Face Bucket. Replaying
the final prompt produced six local hits and zero provider calls.

## Results

| Measure | Prompt v1 | Prompt v2 |
| --- | ---: | ---: |
| Valid strict-JSON outputs | 6/6 | 6/6 |
| Searches produced | 16 | 8 |
| Mean searches per question | 2.67 | 1.33 |
| Questions producing one search | 0/6 | 4/6 |
| Grammatical semantic-search style | 0/6 | 6/6 |
| Unsupported inferred names or terms | 2/6 | 1/6 |
| Unsupported specific identity guesses | 1/6 | 0/6 |
| Unsupported technical expansions | 1/6 | 1/6 |
| Reported cost | $0.004656 | $0.004449 |

The Gemini prompt comparison cost $0.009105. Five complete Luna exploration
calls cost $0.0030158, bringing all 17 valid calls to $0.0121208.

## Decision

Retain prompt v2 for the first embedding-retrieval ablation. Keep one planning
call, variable search count, strict JSON, source-language searches, and English
debug fields. Reject introduced specific identities deterministically and keep
all exact prompts and responses private.

## Artifacts

Tracked sanitized evidence is in this directory. Exact questions, searches,
debug text, and provider responses remain private. Durable copies are stored in
the private Hugging Face Bucket under `artifacts/llm-cache/` and
`experiments/mast-paid-planner-spike-v1/`.
