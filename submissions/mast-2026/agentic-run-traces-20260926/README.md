# Archived agentic run records — 2026-09-26

The retained Indic and Global research records are preserved as private GitHub
release assets:

- [Release: MAST agentic run traces — 2026-09-26](https://github.com/npatta01/multilingual_agentic_search_2026/releases/tag/mast-agentic-traces-2026-09-26)
- [Global trace archive](https://github.com/npatta01/multilingual_agentic_search_2026/releases/download/mast-agentic-traces-2026-09-26/mast-agentic-global-complete-traces-20260926.tar.zst)
- [Indic trace archive](https://github.com/npatta01/multilingual_agentic_search_2026/releases/download/mast-agentic-traces-2026-09-26/mast-agentic-indic-complete-traces-20260926.tar.zst)

The release targets commit `0a0ac8742645bf512da376fe7938a6ab430b71e5`.

## Contents

The archives preserve complete trajectory JSON, append-only event streams, answers, controller logs, selection manifests, validation artifacts, replay inputs, and partial event logs from optional retries that were interrupted after the submission was frozen. Credentials and secret configuration files are excluded.

Here, “complete trajectory JSON” means a finalized record under the trace-v2
schema. The trace schema does not preserve the exact complete message payload
and response text for every intermediate model call, so these assets are not
verbatim provider transcripts or chain-of-thought records. The detailed audit
and reproduction boundary are linked below.

Global archive:

- 8,370 members
- 1,292,380,160 uncompressed bytes
- 76,868,164 compressed bytes
- SHA-256 `fb529695bc6a011f410a02c7cb6b280ebc506a8f2b6dc138d0a5ceb66df59c74`

Indic archive:

- 4,015 members
- 995,461,120 uncompressed bytes
- 58,264,266 compressed bytes
- SHA-256 `f717116901c7bd9d9733c809436ccd9a12d2d4ef9920477edc3a40fa0f1cdc2d`

## Restore and verify

```bash
gh release download mast-agentic-traces-2026-09-26 \
  --repo npatta01/multilingual_agentic_search_2026
sha256sum -c submissions/mast-2026/agentic-run-traces-20260926/SHA256SUMS
tar -I zstd -xf mast-agentic-global-complete-traces-20260926.tar.zst
tar -I zstd -xf mast-agentic-indic-complete-traces-20260926.tar.zst
```

The organizer-facing frozen artifacts remain under:

- `submissions/mast-2026/agentic-global-r1`
- `submissions/mast-2026/agentic-indic-r2`

The clean-download coverage audit, sanitized selected-run metrics, aggregate
cost/token/latency measurements, and reproduction limits are recorded in
[`reports/experiments/mast-agentic-deep-research-full-v1/`](../../../reports/experiments/mast-agentic-deep-research-full-v1/).
