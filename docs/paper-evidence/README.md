# MAST 2026 paper evidence index

This is the durable entry point for a future paper, working note, external
review, or a new Codex worktree. It maps the executed systems to their exact
code, prompts, configurations, experiment records, submission artifacts, and
private traces. It is an evidence index, not a paper draft.

## Organizer artifacts

These are the exact frozen archives to upload or email. Do not regenerate,
repack, or normalize them.

| Track | Exact artifact | Rows | SHA-256 |
|---|---|---:|---|
| Global | [`mast-agentic-global-r1.tar.gz`](../../submissions/mast-2026/agentic-global-r1/mast-agentic-global-r1.tar.gz) | 750 | `b752bdd09a39008c9c6e4eb55b52c35a5e452551aad0ed12f0a7721977a7f564` |
| Indic | [`mast-agentic-indic-r2.tar.gz`](../../submissions/mast-2026/agentic-indic-r2/mast-agentic-indic-r2.tar.gz) | 450 | `0aa4997cd98bf4aaa5f3bbe9d020beebb81458085ae0e88369884f5260e81341` |

GitHub links for email:

- [Global archive on GitHub](https://github.com/npatta01/multilingual_agentic_search_2026/blob/main/submissions/mast-2026/agentic-global-r1/mast-agentic-global-r1.tar.gz)
- [Indic archive on GitHub](https://github.com/npatta01/multilingual_agentic_search_2026/blob/main/submissions/mast-2026/agentic-indic-r2/mast-agentic-indic-r2.tar.gz)

The repository is private, so recipients need repository access to download
from those links. Otherwise download the files and attach them directly. The
full trace archives are not required for organizer scoring.

The current organizer contract, working-note requirements, evidence coverage,
deadlines, and remaining receipt/author/result gaps are tracked in
[organizer-requirements.md](organizer-requirements.md).

## Final as-built architecture

[![Final MAST Deep Agents architecture](architecture.png)](architecture.svg)

One independent case starts with its untouched source-language question. A
persistent lead researcher delegates narrow open needs to isolated focused
researchers. Each focused researcher sees the complete ranked search payload,
chooses documents, and calls an isolated reader. The reader alone sees the
complete document; it selects exact excerpts, the host resolves them against
the source, and a second reader stage produces source-close findings. The
focused researcher returns a compact report. The lead retains a compact
research brief and can start further waves. A separate tool-free finalizer
receives one final packet and writes the best-supported English answer.

Context boundaries are intentional:

| Information | Lead | Focused researcher | Reader |
|---|:---:|:---:|:---:|
| Original question | Yes | Yes | Focused question |
| Lead conversation and brief | Yes | No | No |
| Search snippets and local history | No | Yes | No |
| Complete raw document | No | No | Yes |
| Source-close findings and excerpts | Through report | Yes | Produces them |
| Researcher transcript | No | Private to researcher | No |

The architectural rationale is in the
[Deep Agents design](../superpowers/specs/2026-09-25-deep-agents-browsecomp-design.md).
The design document records intended behavior; the full-run record below is
authoritative for what was actually captured and executed.

## Exact final system

| Component | Evidence |
|---|---|
| Canonical run configuration | [`configs/browsecomp-deep-agent-luna-spike.yaml`](../../configs/browsecomp-deep-agent-luna-spike.yaml) |
| Lead prompt | [`prompts/browsecomp/lead.md`](../../prompts/browsecomp/lead.md) |
| Focused-researcher prompt | [`prompts/browsecomp/researcher.md`](../../prompts/browsecomp/researcher.md) |
| Reader excerpt-selection prompt | [`prompts/browsecomp/reader-select.md`](../../prompts/browsecomp/reader-select.md) |
| Reader finding-writing prompt | [`prompts/browsecomp/reader-write.md`](../../prompts/browsecomp/reader-write.md) |
| Finalizer prompt | [`prompts/browsecomp/finalizer.md`](../../prompts/browsecomp/finalizer.md) |
| LangChain/Deep Agents harness | [`src/mast_retrieval/deep_research/harness.py`](../../src/mast_retrieval/deep_research/harness.py) |
| Search and document tools | [`src/mast_retrieval/deep_research/tools.py`](../../src/mast_retrieval/deep_research/tools.py) |
| Isolated document reader | [`src/mast_retrieval/deep_research/reader.py`](../../src/mast_retrieval/deep_research/reader.py) |
| Provider adapter | [`src/mast_retrieval/deep_research/provider.py`](../../src/mast_retrieval/deep_research/provider.py) |
| Trace recorder | [`src/mast_retrieval/deep_research/trace.py`](../../src/mast_retrieval/deep_research/trace.py) |
| Benchmark exporter | [`src/mast_retrieval/deep_research/submission.py`](../../src/mast_retrieval/deep_research/submission.py) |
| Canonical runner | [`scripts/run_browsecomp_deep_agent.py`](../../scripts/run_browsecomp_deep_agent.py) |
| Dependency lock | [`uv.lock`](../../uv.lock) |

The executed full-run configuration used:

- `deepagents==0.7.18` with pinned LangChain and LangGraph dependencies;
- Luna Pro, high reasoning, for the lead and finalizer;
- Luna, high reasoning, for focused researchers;
- Luna, medium reasoning, for isolated document reads;
- a 65,536-token completion ceiling at every model stage;
- native first-query retrieval, hybrid dense/BM25 passage retrieval, Qwen
  passage reranking, and document grouping only after reranking;
- up to 10 focused-researcher assignments, 120 searches, 200 document reads,
  and 600 model calls per case as hard ceilings rather than targets.

Exact model aliases, prompt hashes, data revisions, embedding and reranker
revisions, code revisions, artifact hashes, and known provenance limitations
are pinned in the [full-run manifest](../../reports/experiments/mast-agentic-deep-research-full-v1/manifest.yaml).

## Results and engineering measurements

- [Full-run method, selection policy, measurements, and limitations](../../reports/experiments/mast-agentic-deep-research-full-v1/notes.md)
- [Machine-readable aggregate metrics](../../reports/experiments/mast-agentic-deep-research-full-v1/metrics.json)
- [Experiment decision chronology](../../experiment.md)
- [Submission ledger](../../submissions/mast-2026/SUBMISSION_LEDGER.md)
- [Context and compaction tuning canary](../../reports/experiments/2026-09-26-deep-research-context-tuning-canary.md)
- [Sanitized trajectory patterns and analysis guide](trajectory-patterns.md)

The selected Global and Indic rows contain 1,104 unique trajectories after
cross-track reuse. Their aggregate engineering measurements include 102,960
model calls, 22,746 successful searches, 10,440 document reads, and $302.0491
in provider-reported model cost. These are trace-derived engineering metrics,
not external answer-accuracy results.

## Private trace package

The complete private inputs and run artifacts are checksummed GitHub release
assets:

- [Trace release](https://github.com/npatta01/multilingual_agentic_search_2026/releases/tag/mast-agentic-traces-2026-09-26)
- [Trace archive inventory and restore commands](../../submissions/mast-2026/agentic-run-traces-20260926/README.md)

The archives preserve exact replay inputs, append-only events, searches,
selected documents, reader findings and excerpts, researcher reports, lead
packets, final answers, retries, errors, timing, token categories, cache usage,
reported cost, and rejected or interrupted attempts. All 1,200 selected track
rows resolve to a raw trajectory.

They are not verbatim chain-of-thought or complete provider transcripts. The
trace schema does not retain the complete message payload and response text for
every intermediate model call. That limitation must remain explicit in any
paper.

Restore in a fresh worktree with:

```bash
gh release download mast-agentic-traces-2026-09-26 \
  --repo npatta01/multilingual_agentic_search_2026
sha256sum -c submissions/mast-2026/agentic-run-traces-20260926/SHA256SUMS
```

For a future paper-writing task:

1. Read this index and the full-run record before interpreting any trace.
2. Use the committed frozen archives for organizer-facing claims; do not
   regenerate them from raw outputs.
3. Restore and checksum the private trace release before case-level analysis.
4. Keep questions, documents, excerpts, answers, and case-level metrics out of
   Git unless they are separately reviewed for publication.
5. Add organizer receipts and scores to the submission ledger when available.
6. Use the organizer-requirements matrix to prepare one 6–10 page CEUR-WS
   working note for each entered track.

## Earlier approaches and comparisons

The evolution and retained lessons are summarized in
[approach-history.md](approach-history.md). Primary records include:

- [Single-pass Luna reader baseline visual](../luna-reader-baseline.md)
- [Single-pass baseline report](../../reports/experiments/mast-luna-reader-baseline-v1/notes.md)
- [Bounded custom subresearcher report](../../reports/experiments/mast-fixed500-agentic-english-regression-v2/notes.md)
- [Generic evidence-contract report](../../reports/experiments/mast-generic-evidence-contract-v1/notes.md)
- [Passage-first serverless retrieval report](../../reports/experiments/mast-serverless-passage-first-canary-v1/notes.md)
- [Final Deep Agents report](../../reports/experiments/mast-agentic-deep-research-full-v1/notes.md)

The single-pass baseline's reviewed submission snapshot, retrieval traces,
visual, manifests, validation reports, and exact archives are committed under
[`submissions/mast-2026/luna-reader-baseline-v1-artifact-v2/`](../../submissions/mast-2026/luna-reader-baseline-v1-artifact-v2/).
Historical custom-controller raw traces remain at the private artifact and
Hugging Face locations recorded in their manifests; they were not consolidated
into the final Deep Agents trace release.

## Claims and limitations

A future paper can establish that:

- the exact frozen candidate archives pass the pinned organizer structural
  validator;
- the final system executed multilingual multi-wave research with isolated
  document reads and one-way finalization;
- selected answers can be traced to their searches, reads, findings, reports,
  packets, and final output;
- latency, tool use, token categories, cache use, failures, and reported model
  cost can be reanalyzed from the release.

It must not claim that:

- model-reported `supported` status proves answer correctness;
- the organizer-facing reasoning field is verbatim hidden reasoning;
- the run can reproduce byte-identical model answers;
- every full-run Pod is bound to a recorded immutable image and corpus-release
  digest;
- trace-derived provider cost is a complete invoice;
- the final architecture outperformed the baseline without organizer scores or
  another external accuracy evaluation.

The aggregate derivation rules are documented in the full-run record and its
machine-readable `metrics.json`, but the one-off audit program that produced
those aggregates is not committed as a reusable one-command analysis script.
Reanalysis should therefore validate its implementation against the recorded
totals before extending the measurements.

When portal receipts or scores arrive, add them to the submission ledger and
link them here. Keep raw questions, documents, provider transcripts, and
case-level private traces in the checksummed release rather than Git.
