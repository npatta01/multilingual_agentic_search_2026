# Agentic deep-research full run v1

## Outcome

The Luna deep-research pipeline produced complete, organizer-valid candidates
for both MAST 2026 tracks:

- Global: 750 rows, 50 for each of 15 languages;
- Indic: 450 rows, 50 for each of 9 languages.

Both frozen archives pass the pinned strict organizer validator with zero
errors and zero warnings. They are submission-ready, but neither candidate has
an observed portal receipt yet. Submission remains tracked in issues
[#36](https://github.com/npatta01/multilingual_agentic_search_2026/issues/36)
and
[#37](https://github.com/npatta01/multilingual_agentic_search_2026/issues/37).

## Frozen artifacts

| Track | Repository artifact | Rows | Archive SHA-256 |
|---|---|---:|---|
| Global | `submissions/mast-2026/agentic-global-r1/mast-agentic-global-r1.tar.gz` | 750 | `b752bdd09a39008c9c6e4eb55b52c35a5e452551aad0ed12f0a7721977a7f564` |
| Indic | `submissions/mast-2026/agentic-indic-r2/mast-agentic-indic-r2.tar.gz` | 450 | `0aa4997cd98bf4aaa5f3bbe9d020beebb81458085ae0e88369884f5260e81341` |

The archive, its unpacked JSONL files, selection manifest, validation output,
and `SHA256SUMS` are committed together. Do not regenerate or normalize these
files before submission.

## Run identity

The selected trajectories used one result-affecting configuration after
removing the per-Pod retrieval URL. Twenty-seven full config hashes occur only
because separate Pod URLs were recorded in runtime configuration.

- Primary runtime revision: `c9478fa10ca8544d5dba5af865fcbc7d2fb19328`
  for 1,103 of 1,104 unique selected trajectories.
- One reused selected trajectory records revision
  `5f07e8b238407fc70c8af7debe35ae60e283afc3`.
- Canonical configuration:
  `configs/browsecomp-deep-agent-luna-spike.yaml`.
- Query datasets:
  `mast-benchmark/multilingual-queries-2026@a03771f51db22a0385e1ee36ff2776f11092ec53`
  and
  `mast-benchmark/indic-queries-2026@8136627a451329a860ecde6a67029136c4233f4f`.
  Their archived decrypted 750-row and 450-row inputs have SHA-256 values
  `265dff360d27c7734214ec28da4e206fb55056347986a5615b57f65235e95c4a`
  and
  `44681d6ce474f3640ab7bc0e9853eefcf7882c97d31958ff72678815a59b6fca`.
- Corpus:
  `Tevatron/browsecomp-plus-corpus@b27b02bc3e45511b8b82a13e6f90ce761df726f6`.
- Lead and finalizer: `openai/gpt-6-luna-pro`, high reasoning.
- Focused researcher: `openai/gpt-6-luna`, high reasoning.
- Isolated document reader: `openai/gpt-6-luna`, medium reasoning.
- Maximum completion tokens at every stage: 65,536.
- Retrieval response fingerprint:
  `325b1e8f58d500181dd69cbd5aae1332448e86c6355befce6d41b3508fe0ce1e`.
- Embedding revision:
  `Qwen/Qwen3-Embedding-8B@1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`.
- Reranker revision:
  `Qwen/Qwen3-Reranker-0.6B@e61197ed45024b0ed8a2d74b80b4d909f1255473`.
- Prompt hashes are recorded in `manifest.yaml` and in every completed raw
  trajectory.

The exact OpenRouter aliases are retained, but the provider did not expose an
immutable served-model revision. The exact retrieval image digest and corpus
release digest were not copied into each full-run trajectory. The preceding
backend canary records image and corpus identities, but treating those values
as the identity of every full-run Pod would be an inference. This is the main
remaining infrastructure-provenance limitation.

## Private run package

Complete private inputs and run artifacts are stored in the private release
[`mast-agentic-traces-2026-09-26`](https://github.com/npatta01/multilingual_agentic_search_2026/releases/tag/mast-agentic-traces-2026-09-26).

| Track archive | Members | Uncompressed bytes | SHA-256 |
|---|---:|---:|---|
| `mast-agentic-global-complete-traces-20260926.tar.zst` | 8,370 | 1,292,380,160 | `fb529695bc6a011f410a02c7cb6b280ebc506a8f2b6dc138d0a5ceb66df59c74` |
| `mast-agentic-indic-complete-traces-20260926.tar.zst` | 4,015 | 995,461,120 | `f717116901c7bd9d9733c809436ccd9a12d2d4ef9920477edc3a40fa0f1cdc2d` |

The archives contain the exact query inputs, shard inputs, answer streams, run
logs, append-only event streams, completed trajectory JSON, selection
manifests, rejected and interrupted retries, final organizer exports, and
validation outputs. They exclude credentials and secret configuration.

A clean download on 2026-09-26 matched both committed checksums. After
unpacking, every selected result resolved through its answer row's
`trace_path`: 750 of 750 Global rows and 450 of 450 Indic rows.

## Selected-result metrics

These are trace-derived engineering metrics. `support_status` is the model's
validated output category, not an external correctness judgment.

| Metric | Global | Indic |
|---|---:|---:|
| Selected rows | 750 | 450 |
| Supported / best-effort | 675 / 75 | 407 / 43 |
| Median elapsed seconds | 513.0 | 603.3 |
| P95 elapsed seconds | 1,899.3 | 2,201.5 |
| Mean model calls | 93.48 | 91.19 |
| Mean searches | 20.70 | 19.86 |
| Mean document reads | 9.50 | 9.22 |
| Mean reported model cost | $0.2736 | $0.2666 |
| Selected-row reported model cost | $205.1810 | $119.9872 |

The 1,200 track rows reference 1,104 unique selected trajectories because 96
identical same-language cases reuse one trace across tracks. Deduplicated
selected work contains 102,960 model calls, 22,746 searches, 10,440 document
reads, and $302.0491 in provider-reported model cost.

The private release contains 1,895 finalized trajectory files from selected
and rejected attempts. Their terminal reasons are 1,196 completed, 693
`research_failure:APIStatusError`, three call-budget exhaustions, two invalid
lead-tool-call terminations, and one missing-terminal-message termination.
Those trajectories report $349.5747 in model cost. Another 238 interrupted
event streams lack a finalized trajectory and report $39.6493. Thus the
archived provider-reported spend is $389.2240. This is not a provider invoice:
missing cost metadata and work that produced no archived event remain possible.

Case-level metrics remain in the checksummed private trace release. Git retains
aggregate latency, token, cost, model-call, search, read, support, and trace
coverage measurements in `metrics.json`; revisions are pinned in
`manifest.yaml`, and aggregate terminal reasons are recorded above.

## Selection and cross-track reuse

- Indic selected completed, organizer-exportable rows; supported,
  non-fallback, later-priority runs won ties. Its manifest records 32 rejected
  candidates.
- Global preferred organizer-exportable, non-abstaining, supported,
  non-fallback, later-repair results.
- Ninety-two Global answer rows explicitly record `reused_from_track: indic`.
  Four additional same-language selections resolve to the same raw trace
  through final-selection provenance, for 96 duplicate selections in total.
- The remaining overlapping track cases were independently run. Their outputs
  can differ because the agent and provider are nondeterministic.

## Trace limitations

The raw trajectories preserve tool requests, retrieval metadata, search
queries and document IDs, extracted document findings and source excerpts,
researcher reports, lead packets, final answers, token categories, reported
cost, errors, parent-child run IDs, and timing.

They do not preserve the exact complete message payload sent to every model or
the exact full text returned by every intermediate model call. The
organizer-facing trajectory is a derived action record and begins with a
generic reasoning description. It must not be described in a paper as a
verbatim chain-of-thought or exact provider transcript.

## Reproduction boundary

The package is sufficient to:

- submit the exact frozen candidates;
- audit every selected answer back to its raw trajectory;
- replay analysis over the saved inputs, events, findings, and outputs;
- reproduce organizer validation and the engineering metrics above;
- inspect failures, retries, latency, tool use, token use, and reported cost.

It is not sufficient to reproduce byte-identical model answers. Provider model
aliases, nondeterministic generation, unavailable exact message transcripts,
and missing per-Pod image/release digests prevent that claim. A future run
should record immutable model identifiers when available and bind the serving
image digest and corpus release digest into every case's `run_identity`.
