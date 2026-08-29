# Issue 13 raw-query RAG baseline

## Result

The minimal single-pass RAG path passed its one-query structural smoke. It used
the untouched organizer query, the existing full-corpus top-100 retrieval, the
saved 0.6B Qwen reranker scores, and the top 20 reranked passages. One
revision-pinned GPT-5.6 Sol response produced a locally valid one-round MAST
JSONL row with citations that mapped only to documents in the sealed evidence
bundle.

This is evidence that the pipeline and organizer handoff work. It is not an
answer-accuracy result and does not establish multilingual quality.

## Minimal architecture

The generator receives deterministic query-local handles such as `DOC_001`
instead of organizer document IDs. A strict response contains a short exact
English answer, a brief explanation, and cited handles. Local validation rejects
empty or oversized fields, duplicate or foreign handles, invalid provider
provenance, and malformed organizer events before mapping valid handles back to
organizer IDs.

The evidence limit defaults to 20 but accepts 1--100 passages. The runner does
not deduplicate or suppress passages. It reconstructs the raw-query arm from all
saved Issue 7 candidate IDs and reranker scores, so increasing the limit does
not require another reranker run.

## Execution and cache

The real evidence prompt contained 93,015 characters. The conservative
preflight upper bound was 46,508 tokens; the diagnostic provider response
reported 21,122 input tokens. The requested model was pinned as
`openai/gpt-5.6-sol-20260709` on the OpenAI route. OpenRouter returned the stable
alias `openai/gpt-5.6-sol`, which is retained separately from the pinned request
identity.

The validated response was stored through the existing typed
`LLMResponseCache` in the private Hugging Face Bucket. A credential-free local
replay made zero OpenRouter calls, made no Hugging Face call, cost $0, and
reproduced output SHA-256
`265ce109f33edaa4066b5e34822f1cac2bfa1612cd2a04e51a1b809ecf6ed776`.

The complete seven-file private run was uploaded to
`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-issue13-raw-rag-v1`.
A fresh download passed every checksum in `SHA256SUMS`.

## Protocol corrections and cost

The first live attempts exposed three provider-contract mistakes before the
canonical run was sealed:

- Sol does not advertise `temperature`; with `require_parameters=true`, that
  field filtered out every endpoint.
- OpenAI's structured-output subset rejects `uniqueItems`; length, count, and
  handle checks now run locally.
- OpenRouter reports the stable model alias even for the revision-pinned
  request; both values are now validated and recorded.

Known reported spend was `$0.0166896`: `$0.0093898` for the response retained
in cache and `$0.0072998` for the sanitized diagnostic response. Two earlier
valid responses were rejected before their usage was retained, so the exact
total is unknown. Bounding both at the preflight maximum yields a conservative
total below `$0.233`, within the frozen `$0.50` cap. The private observation
record preserves this limitation instead of inventing precision.

The committed encrypted HF token was stale, while the machine's authenticated
HF session remained valid. The run used the authenticated session without
changing or exposing credentials. Credential rotation is operational cleanup,
not a validity blocker for this smoke.

## Decision

Retain this minimal generator for the next bounded multilingual smoke. Do not
add nuggets, a support matrix, planner retrieval, or a multi-stage generator
yet. The next experiment should create raw-query retrieval/reranker artifacts
for at most five representative non-English queries, then reuse this exact
generation and validation path.
