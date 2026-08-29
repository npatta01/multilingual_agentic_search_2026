# Issue 14 retrieval attribution

## Result

The embedding model is not the demonstrated failure. Both abstentions were
caused by the original candidate-pool limits before Nuggetizer saw the
evidence.

- For Hindi, the two known relevant documents ranked 275 and 409. They were
  outside the original top 100 but inside a top-500 raw-query retrieval.
- For Swahili, the correct source document ranked 9, but the answer-bearing
  passage was only the sixth-best passage inside that document. The original
  two-passages-per-document cap discarded it.

A diagnostic raw-query pool of the top 500 documents with up to eight passages
per document retained all known evidence. The existing 0.6B Qwen reranker then
placed a direct Hindi answer passage at rank 23 and the exact Swahili answer
passage at rank 93. Both therefore fit in the final top-100 evidence bundle.

## End-to-end control

The unchanged raw RAG generator answered both queries correctly under manual
source inspection and cited the corresponding source document in each case.
It required two provider calls, no repair, and `$0.841207`. A replay used two
L1 hits, made zero provider calls, cost `$0`, and reproduced output SHA-256
`b9dbd553a035194ac7914c59a368ec2d69f330c6ab5e2e307a7bdc4cd56cab16`.

This is positive evidence for the sequence:

```text
raw source-language query
  -> top-500 documents / up to 8 passages per document
  -> Qwen3-Reranker-0.6B
  -> top 100 passages
  -> cited RAG answer
```

It is a two-query attribution result, not a final retrieval-depth selection for
the whole benchmark.

## Nuggetizer boundary

The Nuggetizer-package path produced no answer that can be quality-scored. Its
provider returned a response without usage metadata. The adapter rejected that
response because provenance and the `$2` budget could no longer be validated.
A tracked cached restart advanced further and encountered the same response
class again. Valid calls remained in the private L1/L2 cache; no generated
answer was accepted.

Therefore this experiment does not show that Nuggetizer's claims are bad. It
shows that the current package/provider path is not yet reliable enough for the
comparison. Revisit it after usage/cost provenance is consistently available;
do not repeatedly retry and hide unaccounted provider calls.

## Cost and artifacts

The successful GPU rerank cost `$0.1908`. A configuration-ordering failure
before model load cost `$0.0619`. Together with the raw RAG calls, known spend
was `$1.093907`. The exact Nuggetizer spend is unknown because the rejected
provider response omitted usage metadata.

Private inputs and outputs are stored under
`hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-issue14-retrieval-attribution-v1`.
Retrieval, reranker, raw-control, replay, and incomplete Nuggetizer artifacts
were downloaded again and checksum-verified. No query text, passage text,
provider response, or generated answer is committed here.

## Decision

Retain Qwen3-Embedding-8B and the existing 0.6B reranker. Use the deeper raw
pool as the next bounded multilingual baseline. Do not add planner queries to
explain these two failures: the untouched source-language questions already
recover the evidence at sufficient depth. Revisit Nuggetizer separately after
the provider usage-metadata problem is resolved.
