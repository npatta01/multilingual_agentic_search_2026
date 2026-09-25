# BrowseComp-Plus agent canary v1

## Decision

Retain the stable retrieval and full-document interfaces for experiments with
the pinned BrowseComp-Plus agent. The backend is live-validated, but the agent
prompt and controller remain experimental. Keep final answer formatting in a
separate cheap finalizer because the research model did not reliably obey the
English-output instruction.

## Pinned inputs

- BrowseComp-Plus revision: `046949032b0328319cc9a02663a759ec601d9402`
- MAST branch base: `5fd85a8`
- Retrieval image digest:
  `sha256:0bac91a730cc1bc820acaae7122aaebfbdf0691275607b4f5be456460363e8e9`
- Embedding model revision:
  `Qwen/Qwen3-Embedding-8B@1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`
- Reranker revision:
  `Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473`
- Agent model: `openai/gpt-5.6-luna`, medium reasoning
- Search contract: unchanged original-language first query, five returned
  documents, up to three reranked passages per document, optional complete
  document reads.

Raw questions, source text, provider responses, and full trajectories were
kept outside Git.

## Backend findings

- A 24 GB RTX 4090 could start the embedding and reranker models but failed on
  real reranking with CUDA out-of-memory, including at reranker batch size one.
- An A100 PCIe 80 GB served the unchanged retrieval profile successfully.
- Three native-language retrieval/read checks completed in 7.14-7.83 seconds
  per search. Full-document reads completed in 0.06-0.10 seconds.
- The default service profile returned 128 dense and 32 BM25 passage
  candidates, reranked passages, and grouped the selected passages into five
  documents.
- The 40 GB Canadian network volume now holds the complete corpus and model
  caches in the runtime-expected layout.

## Agent trajectories

| Case | Searches | Reads | Turns | Elapsed | Input tokens | Cached | Output | Reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hi-354` | 16 | 2 | 6 | 133.061 s | 176,984 | 116,270 | 1,070 | 327 |
| `ru-10` | 1 | 3 | 3 | 14.430 s | 8,532 | 3,361 | 385 | 43 |
| `de-58` | 3 | 2 | 6 | 33.788 s | 75,077 | 41,047 | 530 | 101 |

All three runs used the original native-language question as the first search.
All produced the expected exact answer seen in prior investigation. `hi-354`
recovered the previously missed date after broad follow-up search. `ru-10`
resolved after one search and three reads. `de-58` found the funding identifier,
but its explanation was written in German despite an English-output rule.

The first temporary runner executed same-turn tool calls serially. Luna issued
five searches in each of three consecutive `hi-354` turns, so retrieval alone
accounted for most of the 133-second latency. A subsequent run executed
same-turn calls concurrently. The permanent FastMCP tools already offload
blocking adapter calls and pass their concurrency test.

## Cost and teardown

The provider responses recorded token counts but did not return authoritative
dollar cost, so model cost is unknown. Approximate GPU cost was $1.9 at listed
rates across the failed RTX 4090 diagnosis, temporary A40 cache copy, and A100
validation. Cloud Build cost was not available in the run artifacts.

Teardown verification returned an empty Pod list. The existing serverless
endpoint retained `workersMin=0`, `workersMax=1`, and reported zero idle,
initializing, ready, running, throttled, or unhealthy workers.

## Retained fixes

- explicit authenticated serverless and unauthenticated Pod-proxy backend modes;
- pinned snippet-tokenizer revision;
- configurable reranker batch size;
- sanitized dependency-stage failure logs;
- backend readiness polling, typed response validation, immutable document
  identity checks, and retrieval traces outside model-visible tool output.

