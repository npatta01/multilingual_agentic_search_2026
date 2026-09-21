# RunPod passage-first serverless canary v1

## Outcome

The passage-first serverless image deployed successfully and completed one real
previously consumed German benchmark query with HTTP 200. The live response
confirmed the intended default contract: 128 dense passage candidates, up to 32
BM25 passage candidates, 10 result documents, and up to 3 reranked passages per
document. It returned 10 documents and 19 unique passages without underfill.

The response was structurally correct, but it was not answer-ready. The top
document was a plausible soundtrack candidate and contained a track-10 title.
A bounded canonical read showed that its track 23 did not contain the required
word, so the candidate failed an explicit query constraint. None of the top-10
returned passage groups established all constraints. Retain the service as a
retrieval tool for focused researchers; do not treat rank 1 as an answer.

## Timing

- External cold request: 137.129 seconds.
- Service total: 7.368 seconds.
- Retrieval: 659 ms.
- Passage-ID merge: less than 1 ms.
- Qwen reranking: 6.709 seconds.
- One canonical read of the top document: 513 ms.

The larger candidate union increased reranking time substantially relative to
the earlier 32-passage profile. This is acceptable for the initial correctness
test but should be measured across several warm queries before changing depth.

## Deployment and cost control

Cloud Build `ee4c8cba-14e7-4ef6-a307-522fd6d72ea7` published immutable image
`gcr.io/np-public-training/mast-retrieval-serverless@sha256:1dafd148115e511b101423426113d8e459eb1a5c4e9c8725d807ee283ce0fb33`
in 6 minutes 47 seconds. A direct Podman push was canceled after it stalled on
large base-layer transfer; no duplicate build or RunPod request was launched.

The endpoint was initially capped at one worker, but the normal five-worker
ceiling was restored before the cold request. The long request then caused
RunPod to briefly report five workers. The endpoint was immediately recapped at
one with minimum zero. The final idle worker did not disappear after the normal
idle wait, so `workersMax=0` was used as an explicit teardown; health then
reported every worker counter at zero. The endpoint was restored to minimum
zero, maximum five, and a 180-second idle timeout without starting a worker.
Account balance moved by approximately $0.16 during the deployment/canary
interval, but RunPod did not provide a per-request settled charge, so this is an
upper-bound interval observation rather than exact canary cost.

Future deployment canaries must retain `workersMax=1` through the request and
teardown, wait for zero workers, and only then restore the normal ceiling.
Use a temporary zero-worker ceiling when the idle worker does not terminate
promptly.

No plaintext query, passage text, document content, response body, or credential
is retained in this report.
