# Local reranker runtime benchmark

## Result

Keep the optimized Transformers path with batch size 4 as the current local
default. On the saved `en-174` focused-search candidate set, it reranked the
intended 500 passages in 96.04 seconds and reproduced all 50 members of the
RTX A6000 reference top 50. This replaces the misleading greater-than-20-minute
observation from an earlier run that exhaustively scored 2,309 passages.

vLLM was faster only after its engine was warm: 79.43 seconds for 500 passages,
a 17.29% reduction. Its 40.75-second startup made a one-shot run 120.19 seconds
overall, versus 97.38 seconds for Transformers including model load. More
importantly, vLLM reproduced only 39 of the reference top 50. It is therefore
not retained as the canonical reranker yet.

## Method

The benchmark reused the exact saved candidate order and A6000 scores from the
private `mast-focused-dense-subresearcher-en174-v1` artifact. It did not rerun
retrieval, call a provider, or record query or passage text in its outputs.

Both local paths used the pinned `Qwen/Qwen3-Reranker-0.6B` revision in FP16,
with a 4,096-token ceiling. Runs were network-isolated and reused the existing
local model cache. One warm-up was excluded from each timed interval.

The Transformers screen compared length-bucketed batch sizes 4, 8, and 16 over
64 passages. Batch 4 was both fastest and lowest-memory, so only that setting
advanced to the 500-passage confirmation. vLLM used its pooling scheduler and
the official Qwen3 classification overrides and reranker template. The template
had to be passed to each `score` call; setting it only on engine construction
produced invalid scores and was rejected during diagnosis.

## Results

| Runtime | Passages | Warm scoring | Startup | Startup + scoring | Throughput | Reference top-20 | Reference top-50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformers, batch 4 | 500 | 96.04 s | 1.34 s | 97.38 s | 5.21/s | 20/20 | 50/50 |
| vLLM 0.24.0 | 500 | 79.43 s | 40.75 s | 120.19 s | 6.29/s | 18/20 | 39/50 |

The Transformers batch-size screen over 64 passages was:

| Batch | Warm scoring | Throughput | Peak GPU memory | Reference top-50 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 11.58 s | 5.53/s | 2.54 GB | 50/50 |
| 8 | 11.89 s | 5.38/s | 3.81 GB | 50/50 |
| 16 | 12.61 s | 5.08/s | 6.35 GB | 50/50 |

## Observations

- The intended reranking workload is at most 500 passages per search, not every
  passage attached to the 500 retrieved documents. That cap alone reduces this
  case from 2,309 comparisons to 500.
- Increasing the Transformers batch size did not improve throughput on this
  integrated AMD GPU. The longer sequences made batch 4 the best tested point.
- The official ROCm vLLM image recognizes `gfx1151`, but its custom ROCm paged
  attention kernel was unavailable for this execution and it fell back to
  Triton. Engine compilation and graph capture dominated one-shot startup.
- The corrected vLLM template restored the exact reference top 10, but ranking
  divergence deeper in the list remained too large for a drop-in replacement.

## Limitations

This is a runtime and score-equivalence gate on one consumed English calibration
candidate distribution, not an answer-quality evaluation. It does not estimate
steady-state multi-query throughput from a permanently resident vLLM service,
and it does not establish why corrected vLLM scores still diverge from the
Transformers reference. Those are only worth investigating if a resident local
reranker becomes operationally useful.

## Decision

Use the optimized local Transformers reranker with length bucketing, batch size
4, and at most 500 passages. At the measured 5.21 passages per second, reranking
adds about 96 seconds to this focused search. Combined with the previously
measured 20.75-second full-corpus dense retrieval, local search plus reranking is
about 117 seconds before document selection and LLM fact extraction.

Do not promote vLLM solely for its 17% warm-speed advantage. Reconsider it only
after establishing score parity and only for a process that remains resident
long enough to amortize startup across multiple searches.

## Implementation follow-up

The retained Transformers path now resolves its runtime by capability rather
than machine vendor. Automatic selection uses PyTorch `cuda` for both NVIDIA
CUDA and AMD ROCm, then Apple MPS, then CPU. Accelerators use FP16 and batch
size 4; CPU uses FP32 and batch size 1. Device and batch size remain CLI
overrides. Length bucketing is implemented inside the reranker and restores
scores to caller order.

ROCm-only AOTriton settings remain in the AMD container environment and are not
set by application code. A network-isolated eight-passage integration smoke on
the Framework host resolved `rocm` / `cuda`, used batch size 4, preserved the
reference top five, and had maximum absolute score difference `0.0003508`.
Hardware-independent tests cover NVIDIA, AMD, Apple MPS, CPU, unavailable
accelerators, loading configuration, and score-order restoration.

## Artifacts

Sanitized configuration and aggregate results are recorded in this directory.
The benchmark runner and per-run JSON remain ignored under
`artifacts/private/local-reranker-runtime-benchmark-v1/`; their checksums are in
the manifest. No plaintext query, passage, fact, provider response, or answer is
committed.
