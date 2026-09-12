# Focused dense subresearcher English gate

## Result

The one-query calibration gate supports retaining the focused full-corpus
subresearcher design. On `en-174`, one LLM-generated query for one missing need
promoted previously unread evidence into the five selected documents. Three of
the five documents supplied accepted facts, including independent support for
the missing career-album-number and record-label-sequence claim. The main
researcher produced a best-supported identification and preserved an honest
`partial` indicator for unresolved secondary clues.

This is a positive mechanics test, not an accuracy estimate. `en-174` was
already consumed during development, and the active missing need was selected
from a prior evidence packet to isolate focused retrieval and handoff behavior.
No organizer gold answer was used.

## Executed flow

```text
verified prior untouched-original-query search
                    |
                    v
one missing need -> LLM-generated focused query
                    |
                    v
fresh Qwen3-Embedding-8B search of the full passage corpus
                    |
                    v
500 documents / up to 8 passages each -> Qwen 0.6B rerank
                    |
                    v
five unseen documents -> isolated grounded extraction calls
                    |
                    v
fact-only reflection -> structured evidence packet
                    |
                    v
main answer with evidence status
```

The prior control artifact cryptographically verified that the untouched
organizer query had been searched once. The focused treatment did not repeat
that broad query. It executed one fresh dense full-corpus search rather than
BM25 over the prior raw-top-100 pool.

## Findings

- Dense retrieval produced 500 candidate documents and 2,309 candidate
  passages in 20.75 seconds on the local AMD ROCm path.
- Qwen3-Reranker-0.6B scored all 2,309 passages in 192.38 seconds on an RTX
  A6000. The five highest-ranked unseen documents contained 22,199 characters
  total.
- Five isolated extraction calls found nine accepted grounded facts in three
  relevant documents; two documents supplied no accepted fact.
- The assigned target fact was recovered. The packet remained `partial`
  because secondary date-interval, title-variant, awards, and interview clues
  were not all verified.
- The main researcher received the need, exact attempted-query audit, all five
  document decisions, accepted fact IDs, candidate updates and rejections,
  contradictions, remaining gap, suggested next investigation, and usage. It
  did not receive raw documents.
- A cache-only replay used nine cache hits, made zero provider calls, cost
  `$0`, and reproduced the normalized answer-evidence and packet-evidence
  hashes.

## Latency and cost

The LLM assignment call cost `$0.0004506`. The five extractions, reflection,
packet, and final-answer path cost `$0.00865695`, for total LLM spend of
`$0.00910755`. The successful A6000 run cost `$0.0665`; total measured external
spend was `$0.07560755`.

An earlier exhaustive rerank attempt on the integrated Radeon GPU was stopped
at the frozen 20-minute ceiling. The GPU remained fully utilized, but the
output was incomplete and therefore discarded. This produced no provider
spend. The local dense search itself was fast; exhaustive cross-encoder
reranking was the local bottleneck.

## Decision

Retain the architecture:

1. search the untouched original query at least once;
2. let the main researcher identify one currently missing need;
3. let an LLM generate a focused query for that need;
4. execute fresh dense full-corpus retrieval and Qwen reranking;
5. read five documents per search with isolated grounded extraction;
6. reflect on facts only and return the complete structured audit packet;
7. let the main researcher answer with `supported`, `partial`, or
   `best_effort` evidence status.

Do not interpret `partial` as failure when the answer target is independently
supported and only secondary identification clues remain unresolved. The main
researcher should decide whether those clues can change the answer; otherwise
it should answer and expose the uncertainty instead of automatically spending
another search.

Before promotion, run the complete adaptive policy on fresh English questions:
up to three searches and fifteen documents per subresearcher, reflection after
each five-document batch, with additional subresearchers only for genuinely
different unresolved needs. Compare answer correctness and citation validity
against the raw-query RAG control. Do not begin multilingual adaptation until
that English evaluation is positive and the policy is frozen.

## Systems follow-up

The successful GPU output was checksummed before and after private-bucket
transport. The committed SOPS `HF_TOKEN` value was rejected by Hugging Face,
while the host CLI and dstack private credentials remained valid. LLM cache
reads therefore fell back to the valid local cache, as allowed for this bounded
run. Refresh the SOPS token before a batch so L2 cache writes work reliably.

All plaintext queries, document text, extracted facts, provider responses, and
generated answers remain under the ignored private artifact directory.
