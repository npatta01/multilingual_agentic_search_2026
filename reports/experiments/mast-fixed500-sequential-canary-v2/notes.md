# Fixed-500 sequential recovery: remote canary v2

Date: 2026-09-05 (America/New_York)

## Decision

Retain the digest-pinned public Runpod PyTorch image and startup-installed pinned
dependencies. Do not build or publish a GHCR image for this experiment: runtime
installation succeeded quickly, while cold transfer and verification of the
private index dominated setup time.

Do not scale the exact v2 coordinator behavior to all English cases. The canary
validated GPU retrieval and one complete recovery, but exposed a premature
fallback on `en-255`: after two domain-invalid coordinator responses, the
conservative fallback finalized with four unresolved requirements, zero new
searches, and unused budget. The corrected behavior passed its bounded replay,
so the corrected design is ready for the remaining English development cases.

The retained correction is generic and limited to the error path: if both LLM
coordination attempts fail validation, delegate the next unresolved,
unresearched requirement when the bounded budget permits. Normal planning
remains LLM-driven. Finalize only when delegation is unavailable.

## Hypothesis and frozen inputs

- Hypothesis: a 48 GB NVIDIA GPU can preserve the fixed-500 document-focused
  recovery behavior while materially reducing reranking latency versus the
  optimized local AMD Transformers path.
- Development cases: `en-798`, `en-255`, and `en-553`.
- Original-query retrieval was carried forward with verified unchanged-query
  hashes; the canary did not replace or skip the original search.
- Input bundle: 52 MB, with full retrieval rows only for the three selected
  cases and provenance-only rows for the other English questions required by
  the regression schema.
- Full-index input hash:
  `01cad2dc2f55f05ecdb8827a1f0f1f56e27b0065ab990f4abd30249a1ba90cd9`.
- Prior state hash:
  `fa62407809690578c2628387c9d8d24682c6aee13f72673f6c3e3e2c10fd61e7`.
- Prior retrieval source hash:
  `b7b97b5c7765121a8c139b6b1687a0e56f54a1ec62ae3feca6ca1b653d33c07f`.

## Runtime

- dstack run: `mast-fixed500-sequential-canary-v2`.
- Backend: Runpod, on-demand NVIDIA A40, 48 GB VRAM, $0.49/hour.
- Image:
  `runpod/pytorch@sha256:3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1`.
- Python 3.12, Transformers 5.15.1, Hugging Face Hub 1.28.0.
- Private output:
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-fixed500-sequential-canary-v2/output`.
- All 116 output files were downloaded and verified against `SHA256SUMS`.

The first `v1` submission stopped before research with OpenRouter HTTP 401
because the dstack secret was stale. Its private preflight artifacts verified,
and its final GPU cost was $0.2332. The named dstack secret was replaced from a
locally verified credential before the isolated v2 retry.

## Results

Aggregate v2 research:

- 3/3 cases completed.
- 9 searches, exactly 500 reranker pairs per search.
- 45 documents read, 5 subresearchers, 78 provider calls.
- 391,278 prompt tokens and 21,841 completion tokens.
- LLM cost: $0.12016631.
- Successful-run GPU cost: $0.3212.
- Total including the failed credential attempt and v2 LLM calls: $0.67456631.

Per case:

| QID | Status | Searches | Docs | Accepted facts | Relevant docs | Wall time | LLM cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| en-798 | partial | 7 | 35 | 2 | 2 | 583.7 s | $0.08159 |
| en-255 | partial | 0 | 0 | 0 | 0 | 19.9 s | $0.00509 |
| en-553 | supported | 2 | 10 | 11 | 6 | 211.2 s | $0.03348 |

`en-553` recovered all five tracked requirements with grounded citations.
`en-798` improved from zero accepted facts in the comparable local sequential
run to two, but correctly remained partial because five requirements were not
fully supported. It used seven searches because two workers produced useful
facts, so the two-consecutive-zero-yield circuit breaker did not apply; the
remaining global budget was then exhausted. `en-255` is a coordinator fallback
failure, not evidence that retrieval could not find the answer.

### Corrected `en-255` replay

The corrected coordinator was replayed locally in the proven ROCm image against
the same fixed index and prior evidence. It delegated two distinct unresolved
requirements, rather than finalizing immediately:

- 6 unique focused searches and exactly 3,000 reranker pairs.
- 30 documents read by 2 subresearchers.
- Each subresearcher reflected after every five-document search and returned
  its attempted queries, documents, outcome, contradictions, and remaining gap.
- Zero new accepted facts; both workers were zero-yield, so the existing
  two-consecutive-zero-yield circuit breaker stopped the case with two of the
  eight global searches unused.
- 42 provider calls, 225,860 prompt tokens, 8,439 completion tokens, and
  $0.06542469 LLM cost.
- 872.4 seconds wall time; 719.0 seconds were fixed-500 search time.

The replay preserved the original-query proof carried from the verified control
search. Its final answer cites two existing validated facts: Frederik Christoffel
Eloff is a son of Sarel Johannes Eloff and was born July 27, 1895. It no longer
claims that he was the oldest child; birth order remains unsupported. This is a
successful control-flow correction but a negative evidence-recovery result for
`en-255`.

## Performance finding

- Latest A40 reranker sample: 500 pairs in 32.92 seconds, 15.19 pairs/second.
- Comparable local AMD sample: 500 pairs in 98.04 seconds, 5.10 pairs/second.
- Reranker throughput improved about 2.98x.
- Fixed-search time averaged 53.98 seconds remotely across nine searches. The
  comparable local `en-798` run averaged 111.95 seconds across seven searches,
  about a 2.07x search-stage improvement.
- End-to-end `en-798` time fell from 994.1 to 583.7 seconds, about 1.70x faster.

The successful dstack run lasted about 39 minutes by metered GPU cost, while
the three case wall times totaled 13.6 minutes. Roughly 25 minutes were cold
startup, chiefly downloading and validating passages plus restoring many
content-addressed embedding batches. Tiny private HF cache writes also added
about 10 seconds per newly cached query or LLM result. A GHCR runtime image
would remove neither bottleneck; a persistent dstack volume or packed verified
index snapshot is the relevant optimization before repeated remote batches.

## Next gate

1. Freeze the corrected English design; targeted tests and the bounded `en-255`
   replay both passed the control-flow and citation gates.
2. Run the remaining English development cases in one warm remote allocation,
   then evaluate the frozen policy on fresh English questions.
3. Continue recording partial/contradicted indicators, calls, latency, GPU
   cost, LLM cost, and valid-citation coverage separately.
