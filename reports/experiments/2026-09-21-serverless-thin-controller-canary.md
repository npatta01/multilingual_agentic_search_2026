# Serverless thin-controller canary — 2026-09-21

## Decision

The CA-MTL-3 serverless retrieval path is usable for further bounded agentic
experiments. The thin-controller result is not yet accuracy evidence: the run
ended best-effort after a reader interruption and did not resolve the case.

Retain the CA regional volume and scaled-to-zero endpoint. Require explicit
cache identity at launch and retain typed interruption codes before the next
paid trial.

## Pinned runtime

- Endpoint: `0qwhxnc618yehd`
- Region and volume: CA-MTL-3, `3x6eequvgw`
- Retrieval image digest:
  `sha256:c6dded8416dae537f673c4a6385c6f29439914beecd4ed97963bea35168db4c1`
- Corpus release:
  `sha256:426dda40585d07488bb7369fa03686f53f72179be681209009c3272974f73c1d`
- Retrieval: 128 dense passages plus 32 BM25 passages, passage-level reranking,
  then grouping into 10 documents with at most 3 passages per document.

## Retrieval canary

- HTTP status: 200
- External latency: 4.417 seconds
- Server timing: 4.239 seconds
- Retrieval: 644 ms
- Reranking: 3.594 seconds
- Returned: 10 documents and 19 unique passages
- Underfilled: false

## Agentic canary

- Case: `de-1110`
- Searches: 5
- Reads: 5
- Research waves: 1
- Model calls: 28
- Reported model cost: $0.24722265
- Cache hits: 0
- Stop reason: `research_interrupted`

The first focused researcher completed three searches and synthesized 63
quotes. The second researcher completed its search, then its document-reader
call failed before synthesis. The controller retained completed evidence and
produced a best-effort answer.

The older Luna baseline returned `Time Window` from one passage. The agentic
run found the same passage but did not treat it as sufficient proof of the
album-level runtime, track-23, edition, and composer constraints. It therefore
left the answer unresolved. This is a more conservative evidence decision, not
a demonstrated accuracy gain.

## Root causes found by audit

1. `MAST_HF_BUCKET_VISIBILITY=public` was absent from the controller launch
   environment. `ArtifactStore` silently assumed `private`, rejected the public
   bucket on each cache access, and the caller treated those failures as cache
   misses. This caused zero cache hits and unnecessary live calls.
2. `ExpectedResearchInterruption` retained only a generic message. The safe
   OpenRouter failure category was discarded, so the completed artifact cannot
   distinguish timeout, HTTP failure, invalid usage, or another transport
   failure.
3. Malformed reader usage and empty serverless retrieval results could escape
   the typed best-effort path and abort a run.
4. Existing dstack launchers configured the bucket, prefix, and namespace but
   omitted visibility.

## Repair and verification

- Require bucket ID, visibility, prefix, and namespace explicitly.
- Add public visibility to every dstack launcher using the project bucket.
- Preserve typed reader interruption codes in `ThinRun` and sanitized records.
- Include interrupted reader attempts and reported cost in backend metrics.
- Convert malformed reader usage and empty retrieval into typed interruptions.
- Focused verification: 134 tests passed.

At the end of the trial, the endpoint reported zero workers and `runpodctl pod
list` returned no live pods.
