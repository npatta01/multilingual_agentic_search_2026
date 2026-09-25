# RunPod Serverless Retrieval

This runbook packages one immutable corpus release behind one load-balanced
RunPod Serverless deployment. Use one deployment per corpus; requests can tune
bounded search depths, but cannot select corpus paths or model identities.

The worker exposes `POST /search`, `POST /read`, `GET /live`, `GET /ping`, and
`GET /ready`. RunPod routes traffic only after `/ping` changes from `204`
(initializing) to `200` (ready). A permanent startup failure returns `503`.

## Local contract and synthetic API smoke

The focused tests construct synthetic releases and stub models without
downloading the production weights. They cover the `/ping` transition, one
search, bounded reads with continuation, overload, and deadline behavior:

```bash
uv run --frozen pytest \
  tests/serving/test_config.py \
  tests/serving/test_release.py \
  tests/serving/test_service.py \
  tests/serving/test_app.py \
  tests/serving/test_container.py -q
bash -n scripts/runpod_serverless.sh
```

## Build the immutable release

This reads the existing private corpus and embedding artifacts. It does not run
embedding inference. The destination must not already exist.

```bash
export MAST_VOLUME_ROOT=/absolute/private/path/runpod-volume
uv run --frozen mast-retrieval serve build-release \
  --experiment-config configs/research/luna-baseline-full.toml \
  --serving-config configs/serverless/browsecomp-plus.toml \
  --index-inputs artifacts/private/research-input/index-inputs.json \
  --output-dir "${MAST_VOLUME_ROOT}/releases/browsecomp-plus-v1"
```

Keep the published release read-only. Its expected remote path is
`/runpod-volume/releases/browsecomp-plus-v1`; `/runpod-volume` is the Network
Volume mount. Do not put mutable caches inside the release directory.

## Build the image

Build the x86_64 image from the repository root. The image contains code,
dependencies, model registry, and serving defaults, but no corpus, model
weights, tokens, or cursor secret.

```bash
docker build --platform=linux/amd64 \
  --file containers/Dockerfile.serverless \
  --build-arg MAST_SOURCE_REVISION="$(git rev-parse HEAD)" \
  --tag mast-retrieval-serverless:local .
```

## Local GPU container smoke

The in-process tests above are the cheap synthetic smoke. Run this container
check only when a compatible release and the pinned model weights are available;
it exercises the real image and may download/load the models.

```bash
export MAST_CURSOR_SECRET="$(openssl rand -hex 32)"
docker run --rm --gpus all --name mast-retrieval-smoke \
  --publish 8000:8000 \
  --volume "${MAST_VOLUME_ROOT}:/runpod-volume:ro" \
  --env PORT=8000 \
  --env PORT_HEALTH=8000 \
  --env HEALTH_CHECK_PATH=/ping \
  --env MAST_SERVING_CONFIG=configs/serverless/browsecomp-plus.toml \
  --env MAST_SERVING_RELEASE_DIR=/runpod-volume/releases/browsecomp-plus-v1 \
  --env MAST_CURSOR_SECRET \
  --env MAST_HF_BUCKET_ID=Npatta01/mast-2026-artifacts \
  --env MAST_ARTIFACT_PREFIX=multilingual_agentic_search_2026 \
  --env MAST_ARTIFACT_CACHE_DIR=/tmp/mast-artifacts \
  --env MAST_CACHE_NAMESPACE=mast-2026-v1 \
  --env HF_HOME=/runpod-volume/huggingface-cache \
  --env HF_HUB_OFFLINE=1 \
  --env TRANSFORMERS_OFFLINE=1 \
  --env HF_TOKEN \
  mast-retrieval-serverless:local
```

In another terminal, observe initialization and readiness:

```bash
curl --include http://127.0.0.1:8000/live
curl --include http://127.0.0.1:8000/ping
until [ "$(curl --silent --output /dev/null --write-out '%{http_code}' \
  http://127.0.0.1:8000/ping)" = 200 ]; do sleep 2; done
curl --silent --show-error http://127.0.0.1:8000/ready | jq .
```

Run one search, then read its first document and continue if a cursor is
returned. Responses contain complete stored passages; `/read` pages canonical
document text.

```bash
curl --silent --show-error --fail-with-body \
  --request POST http://127.0.0.1:8000/search \
  --header 'Content-Type: application/json' \
  --data '{"query":"Who discovered the object?","profile":"interactive"}' \
  > /tmp/mast-search.json

jq -n \
  --arg release "$(jq -r '.corpus_release' /tmp/mast-search.json)" \
  --arg document_id "$(jq -r '.results[0].document_id' /tmp/mast-search.json)" \
  --arg document_hash "$(jq -r '.results[0].document_hash' /tmp/mast-search.json)" \
  '{corpus_release:$release,document_id:$document_id,
    document_hash:$document_hash,max_tokens:4096}' \
  > /tmp/mast-read-request.json

curl --silent --show-error --fail-with-body \
  --request POST http://127.0.0.1:8000/read \
  --header 'Content-Type: application/json' \
  --data @/tmp/mast-read-request.json > /tmp/mast-read.json

jq -n \
  --arg release "$(jq -r '.corpus_release' /tmp/mast-read.json)" \
  --arg document_id "$(jq -r '.document_id' /tmp/mast-read.json)" \
  --arg document_hash "$(jq -r '.document_hash' /tmp/mast-read.json)" \
  --arg cursor "$(jq -r '.next_cursor' /tmp/mast-read.json)" \
  '{corpus_release:$release,document_id:$document_id,
    document_hash:$document_hash,cursor:$cursor,max_tokens:4096}' \
  > /tmp/mast-read-next-request.json

test "$(jq -r '.next_cursor' /tmp/mast-read.json)" = null || \
  curl --silent --show-error --fail-with-body \
    --request POST http://127.0.0.1:8000/read \
    --header 'Content-Type: application/json' \
    --data @/tmp/mast-read-next-request.json | jq .
```

Teardown is explicit:

```bash
docker stop mast-retrieval-smoke
```

## Intended RunPod endpoint settings

Use a load-balanced endpoint, not the queue `/run` API. Expose one HTTP port
and set `PORT` and `PORT_HEALTH` to that same port, with
`HEALTH_CHECK_PATH=/ping`. Mount the corpus Network Volume at `/runpod-volume`.

```toml
workers_min = 0
workers_max = 8
max_http_concurrency = 2
gpu_execution_slots = 1
scaler = "request_count"
scaler_target = 1
idle_timeout_seconds = 180
flashboot = true
```

Eight workers is a configured spend/capacity ceiling, not an initial target.
The live account quota on 2026-09-20 limited the deployed endpoint to five.
Validate with one worker, then two. One process owns each worker's models;
health and reads remain responsive while one GPU execution slot serializes
model work. The three-minute idle timeout is about 2.6 times the measured
69-second application boot while still scaling to zero.

At runtime set `MAST_SERVING_CONFIG`, `MAST_SERVING_RELEASE_DIR`, a strong shared
`MAST_CURSOR_SECRET`, and the cache variables from `.env.example`. The live
canary used the intentionally public project bucket without `HF_TOKEN`. Set
`HF_HOME=/runpod-volume/huggingface-cache`, `HF_HUB_OFFLINE=1`, and
`TRANSFORMERS_OFFLINE=1` so Transformers consumes the model files prepared by
RunPod instead of attempting a second Hub lookup. Never place secrets in the
image or release.

### Keep a Pod template in parity with Serverless

Preview the Pod-template settings copied from the endpoint and its template:

```bash
uv run python scripts/sync_runpod_pod_template.py ENDPOINT_ID
```

The preview is read-only. It prints template IDs, the pinned image, and parity
booleans only; environment values and registry credentials are never printed.
It reads endpoint settings through REST v1 and reads its endpoint-bound template
with `runpodctl`, because the live REST v1 response omits that template. Template
create and update requests use REST v1.
With an existing Pod template, pass `--pod-template-id TEMPLATE_ID` to preview
its match status. Add `--apply` to create a private Pod template or update that
existing Pod template after confirming it is not a Serverless template:

```bash
uv run python scripts/sync_runpod_pod_template.py ENDPOINT_ID \
  --pod-template-id POD_TEMPLATE_ID --apply
```

The helper carries the effective endpoint environment and registry-auth
reference in memory for the authenticated RunPod API request, preserves the
source image digest and container settings, and sets the Pod volume mount to
`/runpod-volume`. `--apply` changes only the reusable template; it does not
provision or start a Pod. The helper verifies the saved template before it
reports success.

## External invocation and retries

The load-balanced URL preserves the worker paths:

```bash
export MAST_ENDPOINT_BASE=https://ENDPOINT_ID.api.runpod.ai
curl --silent --show-error --fail-with-body \
  --request POST "${MAST_ENDPOINT_BASE}/search" \
  --header "Authorization: Bearer ${RUNPOD_API_KEY}" \
  --header 'Content-Type: application/json' \
  --data '{"query":"Who discovered the object?","profile":"interactive"}'
```

On scale-to-zero, poll RunPod worker health until a worker is ready before the
real request. Retry only responses marked `retryable`, at most three times with
bounded 5, 10, and 20 second delays. A load-balanced endpoint has no queue or
automatic retry; `429`, `503`, and `504` should not become unbounded client
loops.

Before and after a canary, confirm logs contain request IDs, release/config
fingerprints, stage timings, and counts, but no query, passage, document,
authorization header, token, or cursor-secret content. Confirm the release is
read-only and stop or remove test workers immediately after validation.

Keep `workersMin=0` and `workersMax=1` for the entire cold request and teardown.
After the request, wait until `/health` reports zero workers before restoring
the normal maximum. Restoring the five-worker ceiling before a long cold request
finishes can cause one request to scale out multiple workers. If an idle worker
persists after the expected shutdown window, temporarily set `workersMax=0`,
verify every worker counter is zero, and then restore the normal settings.

## Live canary

The authorized 2026-09-20 initial canary passed on load-balanced endpoint
`0qwhxnc618yehd`. A real default-profile search returned eight documents with
no underfill in 1.906 seconds externally and 1.677 seconds of service compute.
A repeated search used 1.382 seconds of service compute. Bounded read and
continuation calls returned in 192 ms and 136 ms. Full sanitized evidence is in
[`reports/experiments/mast-serverless-retrieval-canary-v1/notes.md`](../../reports/experiments/mast-serverless-retrieval-canary-v1/notes.md).

The first-host/cache-miss startup was approximately 25 minutes. About 15
minutes 41 seconds were spent staging the 9.03 GB image and model files; about
8.5 minutes were then spent loading and validating the service. FlashBoot and
host-cached models help repeated placement, but they do not remove application
RAM/VRAM reconstruction. Do not describe this image as a fast cold start until
the image is slimmed and duplicate vector validation is removed.

The optimized canary then used the pinned RunPod PyTorch base, skipped duplicate
full-index validation, and loaded both pinned models from RunPod's volume cache.
Once a regional GPU was assigned, the container started serving in 69 seconds.
The request-to-ready interval was about 190 seconds because the regional corpus
volume pins the endpoint to `US-IL-1` and capacity was temporarily throttled.
The warm smoke returned eight documents without underfill in 2.199 seconds
externally (1.635 seconds of service compute), followed by bounded read and
continuation calls in 727 ms and 364 ms. The deployed endpoint now scales from
zero to five workers with a 180-second idle timeout. Sanitized evidence is in
[`reports/experiments/mast-serverless-retrieval-canary-v2/notes.md`](../../reports/experiments/mast-serverless-retrieval-canary-v2/notes.md).

A subsequent five-query warm canary returned HTTP 200, eight documents, and no
underfill for every request. External latency ranged from 1.429 to 2.130
seconds, with a 1.798-second mean and 1.778-second median. Mean service compute
was 1.393 seconds; reranking accounted for about 88% of it. Application
readiness on that placement took approximately 99 seconds after worker start.
RunPod did not expose GPU utilization or peak VRAM for the Serverless worker:
its GraphQL `latestTelemetry` field returned null. Keep one GPU execution slot
per worker and defer concurrency tuning until workload evidence requires it.
The endpoint was restored to minimum zero, maximum five, and a 180-second idle
timeout, then verified with all worker counts at zero. See the sanitized
[`five-query canary record`](../../reports/experiments/mast-serverless-retrieval-canary-v3/notes.md).

The passage-first revision then deployed successfully and completed one real
German query. The live response used 128 dense passages, up to 32 BM25 passages,
and returned 10 documents containing 19 passages without underfill. Service time
was 7.368 seconds, including 6.709 seconds of reranking; the 137.129-second
external time included cold start. The top candidate failed one explicit query
constraint after a canonical read, so the result was structurally healthy but
not answer-ready. See the sanitized
[`passage-first canary record`](../../reports/experiments/mast-serverless-passage-first-canary-v1/notes.md).

## Authorization gate

The canary above was explicitly authorized. Any future image push, volume upload,
endpoint creation, or paid canary still requires explicit user
authorization; documenting a deployment does not grant standing permission for
unrelated remote changes.
