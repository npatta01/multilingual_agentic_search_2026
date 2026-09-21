# RunPod serverless retrieval canary v1

## Outcome

The load-balanced endpoint completed a real hybrid retrieval, fusion,
reranking, and bounded document-read canary against the immutable full-corpus
release. The search returned HTTP 200 with eight ranked documents and no
underfill. A repeated search returned the same document and passage identities.
The read endpoint returned a bounded first page and a valid continuation page.
No query, passage, document content, credential, token, or cursor is stored in
this record.

## Deployment

- Endpoint: `0qwhxnc618yehd`, type `LOAD_BALANCER`.
- Source: `b84db9965dfbf769f7b769172aa473e01b1893ae`.
- Image: `ghcr.io/npatta01/mast-retrieval-serverless:git-b84db99`, 9.03 GB
  locally, based on the pinned PyTorch CUDA image.
- Release:
  `sha256:426dda40585d07488bb7369fa03686f53f72179be681209009c3272974f73c1d`
  on Network Volume `ibie4u6a4e`.
- GPU: `ADA_48_PRO`; observed `NVIDIA RTX 6000 Ada Generation`.
- Both immutable Hugging Face model revisions were attached through RunPod's
  host model cache.
- Final scaling configuration: minimum 0, maximum 5, request-count target 1,
  600-second idle timeout, FlashBoot enabled. The requested ceiling of 8 was
  rejected because the account-wide worker quota is 5.

## Timing evidence

The first-host trial began at `2026-09-20T11:36:19.206Z`. Image/model staging
reached an idle FlashBoot record around `11:52:00.700Z`, about 15 minutes 41
seconds later. The 9.03 GB image pull dominated this phase. The container began
at `11:52:57.449Z`; application readiness followed roughly 8.5 minutes later.
Treat the approximately 25-minute total as a first-host/cache-miss measurement,
not a normal warm request time.

The first successful search returned externally in 1.906 seconds. Its service
timings were 367 ms retrieval, 1 ms fusion, 1.309 seconds reranking, and 1.677
seconds total. The repeated search returned externally in 2.648 seconds despite
lower service compute: 108 ms retrieval, 1 ms fusion, 1.273 seconds reranking,
and 1.382 seconds total. The external difference is routing/network jitter; the
service timing shows the query-embedding cache benefit.

The first 512-token-bounded read returned in 192 ms with 2,525 characters and
a continuation cursor. The next page returned in 136 ms with 2,086 characters
and another continuation cursor.

## Decision

Retain the endpoint interface and warm-query path. It is fast enough for
interactive retrieval once ready, and the current 10-minute idle timeout should
reuse a warm worker across bursts while still scaling to zero.

Do not call the current first-host path "flash". Two focused follow-ups remain:

1. Replace the 9.03 GB development-oriented PyTorch image with a slimmer CUDA
   runtime image while preserving the pinned environment.
2. Remove duplicate full-vector validation during startup, or persist its
   validated provenance so the 488,083-by-4,096 matrix is not scanned twice.

The model-cache lookup fetched four small files in about 21 seconds and emitted
an anonymous-Hub warning. Loading the cached model weights itself took about 11
seconds. A later image revision may set `HF_HUB_OFFLINE=1` after verifying the
mounted cache layout, but this is not needed for the successful query path.

