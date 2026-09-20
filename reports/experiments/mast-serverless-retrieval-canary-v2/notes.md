# RunPod serverless retrieval canary v2

## Outcome

The optimized load-balanced endpoint passed a real full-corpus search, bounded
read, and continuation smoke. Search returned HTTP 200 with eight documents,
eight stored passages, and no underfill. Both read calls returned HTTP 200 and
valid continuation state. This record contains no query, passage, document,
credential, token, or cursor content.

## Startup

The immutable GCR image was built by Cloud Build in 480 seconds. RunPod reused
the image layers immediately on the selected host. An initial canary exposed a
safe `hub.py:cached_files` failure location: RunPod had prepared both pinned
models under its volume cache, but Transformers was searching its default cache.
Setting `HF_HOME=/runpod-volume/huggingface-cache` with offline Hub and
Transformers mode fixed startup without another image build.

After a GPU was assigned, application readiness took 69 seconds. The complete
request-to-ready interval was about 190 seconds because the regional corpus
volume pins scheduling to `US-IL-1`, where the worker briefly alternated between
initializing and throttled states. Throttled time was not billed.

## Warm latency and decision

The default interactive profile used 64 semantic and 64 lexical document
candidates, 32 rerank candidates, and returned eight documents. External search
latency was 2.199 seconds; service timings were 141 ms retrieval, less than 1 ms
fusion, 1.494 seconds reranking, and 1.635 seconds total. A 128-token bounded
read returned in 727 ms and its continuation in 364 ms.

Retain the endpoint with minimum zero, maximum five (the account quota), and a
180-second idle timeout, approximately 2.6 times the measured application boot.
The remaining startup variability is regional GPU availability, not image pull
or corpus/model initialization.
