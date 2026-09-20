# RunPod Serverless Retrieval Service Design

Date: 2026-09-19
Status: proposed

## Objective

Provide a low-latency BrowseComp-Plus search and read service on a RunPod
Serverless load-balanced endpoint. A worker loads one immutable corpus release,
its serving indexes, the query encoder, and the reranker once, then reuses them
across requests. The endpoint may scale to zero and may scale out to several
workers without requiring search and read to reach the same worker.

The design is reusable for another corpus through configuration, but the first
implementation supports only the current BrowseComp-Plus release. It remains a
small serving layer around the retained retrieval code rather than a general
search platform.

## Non-goals

- Build or update embeddings, BM25 indexes, passages, or document stores at
  request time.
- Support live-web retrieval or generic BrowseComp compatibility routes.
- Let requests select arbitrary corpora, artifact paths, models, or code.
- Replace the existing private Hugging Face cache or research artifacts.
- Make lexical fusion part of the retained dense research baseline.
- Add multi-region replication in the first deployment.
- Deploy or incur paid RunPod usage without separate authorization.

## Deployment shape

Use one load-balanced RunPod Serverless deployment per corpus. The first
deployment uses one data-center-bound Network Volume containing an immutable,
validated corpus release. The container image contains application code and
fixed runtime dependencies; the volume contains the document store and serving
artifacts that are too large or corpus-specific to bake into the image.

Initial endpoint settings are configurable deployment defaults:

```yaml
workers_min: 0
workers_max: 8
max_http_concurrency: 2
gpu_execution_slots: 1
scaler: request_count
scaler_target: 1
idle_timeout_seconds: 600
flashboot: true
```

`workers_max` is a capacity and spend ceiling, not a requirement to start eight
workers. Validation begins with one worker and then two. HTTP concurrency lets
health probes, reads, and one waiting search remain responsive; one shared GPU
execution gate initially serializes query encoding, GPU search, and reranking
within each worker. More simultaneous GPU searches come from more workers until
measurement justifies in-worker batching or parallelism.

## Corpus release and worker startup

A corpus release binds the canonical documents, passages, every named retrieval
artifact, model and tokenizer revisions, preprocessing, and release schema to
one digest. Published release artifacts are read-only. Mutable machine-local
caches use a separate ignored path.

Worker startup performs the following once:

1. Load the configured release manifest and validate its digest and provenance.
2. Validate document, passage, and vector identities using the existing full-
   index checks.
3. Load the canonical document and passage mappings.
4. Create the serving retrieval structures. For MAST, prefer a resident exact-
   vector matrix when the selected GPU has sufficient memory; otherwise use a
   validated local mmap/cache. A request must never rebuild global mappings or
   stream all 1,909 vector batches from the Network Volume.
5. Load the pinned query encoder and reranker.
6. Warm the configured models and serving indexes.
7. Mark the worker ready only after every required component passes.

A permanent startup failure leaves the worker unhealthy. The worker never
serves a partially loaded release.

## Public HTTP interface

### `POST /search`

`/search` executes query encoding, the profile's named retrievers, optional
fusion, passage reranking, document grouping, and result materialization in one
request.

```json
{
  "query": "question text",
  "profile": "interactive",
  "options": {
    "candidate_documents": {
      "semantic_primary": 64,
      "lexical_primary": 64
    },
    "passages_per_candidate_document": 2,
    "candidate_passages_for_ranking": 32,
    "result_documents": 8,
    "result_passages_per_document": 1
  }
}
```

Candidate units and stages remain explicit. Retrieval selects candidate
documents and retains passages for those documents; fusion operates according
to the selected profile; reranking consumes a bounded passage pool; the result
groups reranked passages by document. Ties are deterministic by score and then
stable identifier.

For the interactive hybrid profile, each retriever first ranks passages, then
aggregates documents by its best passage while retaining the configured number
of passages per document. RRF fuses the resulting document rankings. The
reranking pool walks fused documents in order, taking one passage from each
document before taking a second, until its passage budget is full. After passage
reranking, each document receives its best reranker score. This prevents one
long document from consuming the pool and fixes whether fusion is document- or
passage-level. The dense baseline keeps its existing staged selection instead
of passing through hybrid fusion.

Each result contains the immutable release identity, document identity and
hash, rank, title when present, and one or more complete stored passages:

```json
{
  "request_id": "req-...",
  "corpus_release": "sha256:...",
  "profile": "interactive",
  "config_fingerprint": "sha256:...",
  "effective_options": {},
  "underfilled": false,
  "results": [
    {
      "document_id": "doc-123",
      "document_hash": "sha256:...",
      "title": "...",
      "rank": 1,
      "passages": [
        {
          "passage_id": "passage-456",
          "text_sha256": "sha256:...",
          "text": "complete indexed passage",
          "start_char": 1200,
          "end_char": 9875
        }
      ]
    }
  ],
  "timings_ms": {}
}
```

The endpoint does not truncate a returned passage. The MAST release uses
2,048-token passages with 256-token overlap; another release may use different
passage boundaries without changing the response schema. `result_documents`
is a maximum. Corpus exhaustion or a response-byte budget may return fewer
whole results with an explicit underfill reason.

### `POST /read`

`/read` retrieves canonical document text; it performs no embedding, search, or
reranking. It reads the original document store rather than concatenating
overlapping indexed passages.

```json
{
  "corpus_release": "sha256:...",
  "document_id": "doc-123",
  "document_hash": "sha256:...",
  "cursor": null,
  "max_tokens": 4096
}
```

```json
{
  "corpus_release": "sha256:...",
  "document_id": "doc-123",
  "document_hash": "sha256:...",
  "content": "...",
  "start_char": 0,
  "end_char": 16384,
  "next_cursor": "opaque-cursor-or-null"
}
```

Offsets are zero-based Unicode code-point offsets over half-open ranges.
`next_cursor: null` means the document is complete. A continuation cursor is
stateless and integrity-protected; it binds the release digest, document ID and
hash, next offset, and cursor schema so any worker can continue the read and a
rollout cannot change the document between calls. `max_tokens` is measured with
the corpus release's configured tokenizer; the response exposes exact character
offsets regardless of tokenizer.

### Health routes

- `GET /live`: `200` while the process and event loop are responsive.
- `GET /ping`: `204` while initializing, `200` only when fully ready, and an
  unhealthy status after permanent failure. This is the RunPod routing probe.
- `GET /ready`: `200` with sanitized release/component metadata when ready;
  otherwise `503` with a machine-readable state.

Health and read routes do not wait for the GPU execution gate.

## Configuration and profiles

Startup configuration defines the corpus release, named retrievers, artifact
locations, adapters, fusion, pinned models, profiles, and hard resource limits.
Requests may override only bounded numeric depths.

The first release provides two profiles:

- `interactive`: the low-latency BrowseComp-Plus tool profile. It uses the
  configured semantic and lexical retrievers, fusion, a small reranking pool,
  and defaults to 64 semantic documents, 64 lexical documents, 32 reranked
  passages, eight result documents, and one complete passage per document.
- `dense_baseline`: a pinned dense-only profile that reproduces the retained
  research stages and excludes lexical fusion. It may be substantially slower.

Configuration resolves as defaults, then profile, then request overrides. Hard
limits validate the resolved request; they do not silently clamp it. Unknown
profiles, retriever names, exceeded ceilings, or impossible stage combinations
are rejected. Every successful response returns the effective options and a
deterministic configuration fingerprint.

Corpus identity, paths, adapters, model IDs, and revisions are never request-
overridable. Query bytes, total reranker tokens, admission wait, result counts,
and response bytes have configured hard caps below RunPod platform limits.

## Failure behavior and diagnostics

Errors use one sanitized envelope with `code`, `message`, `retryable`, and
`request_id`.

- `400`: invalid profile, override, or stage relationship.
- `404`: unknown document in the requested release.
- `409`: release/document mismatch or stale cursor.
- `413`: the request, or one indivisible complete result, exceeds its budget.
- `429`: worker admission capacity is full; include `Retry-After`.
- `503`: worker is not ready or a required dependency failed.
- `504`: internal deadline exceeded before the platform timeout.

Search and read are idempotent. Clients may retry only errors marked retryable,
using bounded backoff. A retriever or reranker failure fails the request; the
service never silently changes retrieval treatment. Failed or partial outputs
are not cached as successes.

Responses and structured logs record request ID, release and configuration
fingerprints, effective stage counts, cache status, underfill reasons, and
per-stage timings. Logs never contain query text, passage text, document text,
credentials, or authorization headers.

## Verification and rollout

Use targeted checks rather than a broad serving framework:

1. A tiny synthetic corpus with a long multi-passage document, tied scores,
   Unicode text, and two releases proves stage counts, deterministic ranking,
   complete passage return, invalid-override rejection, cross-worker cursor
   continuation, cursor tamper rejection, and stale-release rejection.
2. A local worker test proves the release and models load once. A second search
   performs zero model reloads, zero global mapping rebuilds, and zero Network
   Volume vector-batch reads.
3. A local concurrency test proves `/live`, `/ping`, and `/read` remain
   responsive while one search owns the GPU gate.
4. A bounded RunPod test uses one worker and then two, with an external client.
   It measures true cold start, FlashBoot revival, warm p50/p95 latency,
   throughput, GPU memory, underfills, failures, and billed seconds.
5. The initial performance gate for `interactive` is warm `/search` p95 at or
   below five seconds and warm `/read` p95 at or below 250 milliseconds under
   the declared test concurrency. Cold-start measurements determine whether the
   ten-minute idle timeout is retained or changed.

The deployment is retained only if it meets the warm latency gates, preserves
the dense baseline's identities when that profile is selected, and eliminates
per-request index restoration. If the resident MAST configuration does not fit
or cold-start cost dominates the expected traffic, compare a smaller serving
representation or a non-scale-to-zero worker before increasing complexity.
