# MAST 2026 Retrieval Pilot Design

**Status:** Approved direction; Task 11 execution blocked by the measured paid cost gate before shard GPU work
**Date:** 2026-08-15  
**Phase:** Experiment  

## Objective

Build a reproducible retrieval and reranking baseline for MAST 2026 that answers four questions:

1. How much retrieval quality changes with 512, 1,024, 2,048, and 4,096-token passages.
2. Which general multilingual embedding model gives the best evidence recall for its cost.
3. How direct cross-lingual retrieval compares with frozen machine translation to English and with the released English oracle diagnostic.
4. Whether a 0.6B or 4B cross-encoder-style reranker materially improves the ordering of a fixed candidate set.

The first experiment uses corpus shard `0000` as a screening environment. Final claims require confirmation on the complete 100K-document corpus.

## Verified dataset facts

The experiment must pin these source revisions:

| Resource | Revision |
| --- | --- |
| `mast-benchmark/100k-corpus-2026` | `8c0eab1689410716fe699083b4ea5898e7cc3673` |
| `Tevatron/browsecomp-plus-corpus` | `b27b02bc3e45511b8b82a13e6f90ce761df726f6` |
| `mast-benchmark/multilingual-queries-2026` | `a03771f51db22a0385e1ee36ff2776f11092ec53` |
| `mast-benchmark/indic-queries-2026` | `8136627a451329a860ecde6a67029136c4233f4f` |
| `texttron/BrowseComp-Plus` qrels | `046949032b0328319cc9a02663a759ec601d9402` |

All seven organizer corpus Parquet files match the Tevatron source files in path, byte size, and LFS SHA-256 object ID at the revisions above.

Shard `0000` contains:

- 14,314 documents with 14,314 unique document IDs.
- All 5,064 published evidence judgments: 5,040 unique documents across 830 queries.
- All 2,407 published gold judgments: 2,398 unique documents across 830 queries.
- For the 50 released MAST source IDs, 320 evidence documents and 142 gold documents, with positive coverage for every query.

This shard is deliberately or structurally positive-enriched. It omits roughly 86,000 full-corpus distractors and therefore cannot yield a benchmark-comparable score. It is useful only for pipeline validation, controlled ablations, and eliminating configurations that are clearly dominated on both recall and cost.

The two query datasets contain 1,200 raw records but 1,050 unique language-by-query records:

- 50 shared underlying query IDs.
- 21 unique languages, including English.
- Bengali, Hindi, and Tamil occur in both query datasets and match exactly; they must be deduplicated.
- The 50 released English queries match their upstream BrowseComp-Plus counterparts. They are an oracle diagnostic, not an allowed runtime substitute for a non-English input.
- There are 1,000 paired non-English-versus-English comparisons: 20 non-English languages multiplied by 50 query IDs.

## Leakage control and experimental split

All related language variants must remain in the same split. Split by underlying numeric query ID, never by individual language-query row.

Create a deterministic 30-development/20-holdout split by sorting the 50 IDs on:

```text
SHA256("mast-2026-pilot-v1:" + decimal_qid)
```

The first 30 sorted IDs are development; the remaining 20 are holdout. Persist the exact lists in the run manifest before any relevance-aware experiment.

Rules:

- Use development IDs for chunk, embedding-model, translation, and reranker selection.
- Do not inspect holdout metrics during shard screening.
- On the full corpus, compare finalists on development IDs, select one final configuration, and evaluate the holdout once.
- Treat query ID as the statistical cluster. Compute confidence intervals by cluster bootstrap over query IDs, preserving all language variants in each resample.
- Do not treat 1,050 language-query rows as independent observations.

## Query conditions

Each condition searches the same document index for a given embedding model and chunk configuration.

| Name | Query text | Role |
| --- | --- | --- |
| `native` | Released query in its supplied language | Primary system condition |
| `mt_en` | Frozen machine translation of the supplied query into English | Translation ablation |
| `oracle_en` | Released English counterpart with the same numeric query ID | Diagnostic upper reference only |

The initial frozen translation baseline should use one revision-pinned multilingual translation model with deterministic decoding. `facebook/nllb-200-3.3B` is the default candidate, subject to a preflight check that every required language and script has an explicit supported language code. Persist source text hash, translated text hash, model revision, language-code mapping, decoding arguments, and library versions. Never silently replace a failed translation with `oracle_en`.

Before any submission-oriented interpretation, snapshot the organizer rule that describes translation-only retrieval as discouraged rather than prohibited. The experiment must not imply that `oracle_en` is a valid submission strategy.

Lexical controls:

- Run BM25 on `oracle_en` and `mt_en` as meaningful English lexical baselines.
- A native-query BM25 run may be retained as an explicitly weak sanity check, but it is not a competitive baseline against an English-only corpus.

## Passage construction

### Chunk sweep

Use four target sizes with up to 12.5% semantic overlap:

| Target tokens | Overlap tokens |
| ---: | ---: |
| 512 | 64 |
| 1,024 | 128 |
| 2,048 | 256 |
| 4,096 | 512 |

Use Qwen3's tokenizer with `semantic-text-splitter==0.32.0` to create one canonical set of passage text spans for the chunk-size sweep and reuse those exact spans across embedding models. This keeps model comparisons from being confounded by different passage boundaries. Call `chunk_indices()` sequentially for each document; do not use the package's parallel batch API, and do not load spaCy.

Chunking behavior:

- Let the pinned library prefer progressively smaller semantic units: paragraph/newline, Unicode sentence, Unicode word, then grapheme/character boundaries.
- Treat configured overlap as a maximum target. Whole semantic units may yield less overlap, including zero at some boundaries; measure and report the realized overlap distribution.
- Preserve deterministic character offsets, `docid`, passage ordinal, and source-text hash.
- Do not invent or extract a title in the initial baseline because the corpus schema exposes only `docid`, `text`, and `url`.
- Do not add URL text to the passage in the initial baseline.
- Assert that every model-formatted passage fits the selected model's actual context window.
- Record and fail on silent token truncation. Do not silently discard passage suffixes.

"No embedding truncation" means retaining the model's full native vector dimensionality. The pilot also avoids vector quantization so the shard comparison is not confounded by compression. Persist float32 vectors for the screening index unless a measured memory constraint requires float16; any precision change must be separately validated on a representative subset.

## Embedding-model screening

### Stage A: chunk-size sweep

Run `Qwen/Qwen3-Embedding-8B` at all four chunk sizes on development IDs.

### Stage B: model sweep

Take the best two non-dominated chunk sizes from Stage A and run:

- `Qwen/Qwen3-Embedding-8B`: broad multilingual reference.
- `microsoft/harrier-oss-v1-0.6b`: efficiency control with declared coverage of all required languages.
- `Octen/Octen-Embedding-8B`: current leaderboard contender whose MAST-specific behavior remains unproven.
- `LingoIITGN/qwen-indic-v1`: Indic-only candidate, evaluated only on supported Indic conditions.

If Octen fails model-loading, instruction, or required-language smoke tests, replace it with a revision-pinned broadly multilingual 8B candidate such as the appropriate F2LLM-v2 model after verifying its exact repository and model card.

For every model:

- Resolve and persist the exact Hub commit before downloading weights.
- Follow the model card's exact query instruction, document prefix, pooling, and normalization requirements.
- Store raw configuration, tokenizer revision, dependency lock, device type, dtype, batch size, and throughput.
- Run a multilingual smoke fixture before embedding the shard.
- Use exact similarity search on the shard to avoid approximate-index confounding. Inner product is valid only when required normalization is applied.

Model selection uses native-query macro evidence recall as the quality axis and measured embedding time, index size, and query latency as efficiency axes. An apparent advantage confined to `oracle_en` cannot select the final multilingual model.

## Candidate generation and document scoring

Relevance judgments are document-level while retrieval operates on passages. Candidate generation must be fair across chunk sizes:

1. Search passages in increasing depth until reaching 200 unique document IDs or exhausting the index.
2. Rank documents initially by their highest passage similarity.
3. Persist candidate-set evidence recall at 100 and 200 unique documents.
4. Send the top 100 unique documents to reranking.
5. Retain at most the two highest-scoring passages for each reranked document.

Do not use a fixed top-200-passage cutoff. Smaller passages create more opportunities for long documents to monopolize such a list.

The dense retrieval document score is the maximum similarity among its passages. The reranked document score is the maximum reranker score among the retained passages. Tie-breaking must be deterministic: score descending, then `docid` ascending.

## Reranking

Run reranking only on the strongest retrieval finalists:

- `Qwen/Qwen3-Reranker-0.6B`
- `Qwen/Qwen3-Reranker-4B`

For each retrieval/query condition, rerank using the same query text used to retrieve:

- `native` retrieval uses the native query for reranking.
- `mt_en` retrieval uses the frozen English translation.
- `oracle_en` remains diagnostic and uses the released English query.

Never rerank a native run with its released oracle English counterpart. Apply the official model-specific prompt and assert the complete formatted query-passage pair fits the actual context limit. No pair may be silently truncated.

With 1,050 queries, 100 documents, and two passages per document, one full condition can require 210,000 pair evaluations. Therefore reranking occurs after retrieval screening, not across the full embedding/chunk factorial.

Reranking cannot improve candidate Recall@100 when it reorders the same 100 documents. Measure its effect with Recall@10/50, nDCG@10, and rank-sensitive per-query deltas.

## Metrics and aggregation

### Primary

- Macro evidence Recall@10, Recall@50, and Recall@100 at document level.
- Aggregate first per query, then per language and organizer resource tier.
- Native-query macro evidence recall is the main system-selection metric.

### Secondary

- Gold Recall/Hit@10/50/100.
- nDCG@10 with binary qrels.
- Candidate ceiling at 100 and 200 unique documents.
- Per-language and per-resource-tier delta from `oracle_en`.
- `native` versus `mt_en` paired delta.
- Cluster-bootstrap 95% confidence intervals by underlying query ID.
- Embedding throughput, index size, query latency distribution, reranking latency, GPU-hours, and dollar cost.
- Search rounds and tool calls; the baseline is a single retrieval round.

MRR may be reported diagnostically but is not a selection metric because many questions require multiple evidence documents.

Gold judgments are stricter than evidence judgments. Report them separately rather than merging label sets.

## Validation strategy

Before any full shard run, create a tiny synthetic fixture that tests:

- Package-defined semantic chunk boundaries, realized overlap, offsets, and no missing text.
- Duplicate passages and multiple passages from one document.
- Adaptive retrieval to a fixed unique-document budget.
- Maximum passage-to-document aggregation and deterministic ties.
- Evidence and gold Recall@K.
- nDCG@10.
- Query-ID clustering and bootstrap resampling.
- Deduplication of Bengali, Hindi, and Tamil track duplicates.
- Prohibition on substituting `oracle_en` into native or MT runs.
- Token-limit assertions after all model-specific formatting.

Then run a 100–500-document representative benchmark that includes short, median, long, and extreme-length pages plus known positives. Measure tokenization, embedding, indexing, retrieval, and reranking separately before extrapolating the paid run.

## Execution phases and stopping rules

1. **Fixture validation:** all metric and candidate-collapse tests pass locally.
2. **Portability smoke test:** load every selected model, embed representative multilingual queries and passages, and verify finite normalized vectors where required.
3. **Performance sample:** benchmark 100–500 representative documents and a reranking batch locally and/or on one GPU.
4. **Shard chunk sweep:** run four Qwen3 chunk configurations on development IDs.
5. **Shard model sweep:** run the remaining embedding models on the best two chunk sizes.
6. **Shard reranker sweep:** rerank only non-dominated retrieval finalists.
7. **Full-corpus development confirmation:** compare finalists with all distractors present.
8. **Final holdout:** select one configuration and evaluate the 20 holdout IDs exactly once.

A configuration is dominated only if it is worse in native evidence recall and no better on measured cost/latency. Do not eliminate a configuration from point estimates alone when bootstrap intervals materially overlap; carry it to the next stage if affordable.

## Compute and cost controls

The local Framework host has sufficient system/unified memory to justify a small ROCm-container benchmark, but local PyTorch/ROCm compatibility and throughput remain unverified. Do not claim local timing until measured.

Runpod plan:

- Use independent single-GPU jobs; none of the selected 0.6B–8B models require model parallelism.
- Prefer 48GB GPUs for the 8B long-passage jobs to allow useful batching; choose exact hardware only after checking live availability and price.
- Parallelize independent model/chunk jobs only after the representative benchmark predicts completion within budget.
- Set automatic termination on every pod.
- Do not expose an inference service; this is a batch experiment.
- Keep the initial paid-run cap at $12. If the measured projection exceeds it, stop and request approval with the timing and cost evidence.
- Shut down and delete paid resources after artifacts have been verified and copied to durable local storage.

## Reproducibility and artifacts

Every run receives an immutable manifest containing:

- Dataset, qrel, model, tokenizer, and translation-model revisions.
- Source file hashes and row counts.
- Development and holdout query ID lists.
- Query-condition hashes without publishing decrypted benchmark text.
- Chunk configuration and passage-manifest hash.
- Model instructions, pooling, normalization, dtype, and dimensions.
- Software lock, container image digest, hardware, random seeds, and command line.
- Timing, GPU-hours, and measured cost.

Large corpora, decrypted queries, embeddings, and indexes remain untracked and private. Commit only code, configuration, aggregate metrics, manifests without plaintext benchmark queries, and sanitized reports. The final report must clearly label shard results as screening results and full-corpus holdout results as the only generalization estimate.

## Deliverables

- Reproducible retrieval/reranking CLI and locked environment.
- Unit and integration fixtures for chunking, aggregation, and metrics.
- Revision-pinned data preparation manifest.
- Aggregate result tables by model, chunk size, query condition, language, and tier.
- Latency/cost table and non-dominated frontier.
- Sanitized Markdown report distinguishing verified facts, inferences, and limitations.

## Explicit non-goals for this pilot

- Query decomposition or multi-round agentic search.
- Fine-tuning embedding or reranking models.
- Publishing decrypted queries, corpus text, or embeddings.
- Treating shard `0000` performance as the official benchmark result.
- Using the released English counterpart at runtime for a non-English query.

## Task 11 execution status (2026-08-15)

The corrected staged execution completed full revision-pinned source
acquisition and validation (100,195 documents), built query metadata from the
actual catalog, and froze the 30/20 split before relevance-aware work. All 21
language catalogs share the same 50 source qids. Development digest:
`e665bd4831f37a2b17159f5ed59c82943d956e1b63c14757731f9249d51408de`;
holdout digest: `900e1554cca53a51f6b157c564f373a8dfab6c30a60dbec741b37202bfbfbb33`.
Holdout text and metrics were not read.

A 200-document actual shard sample was measured on an auto-terminating public
A40 using the pinned Qwen3 revisions. It records all four chunk grids,
measured token strata, positive/distractor balance, realistic reranking
lengths, CUDA peaks, runtime/script provenance, and checksums. The round-3
pod-create command used a public image tag, so a launch-bound OCI digest is not
available; the later registry digest is retained only as a cross-check. The
repaired non-fixture stage runner requires checksum-valid measured workload
artifacts, and the performance CLI writes the private content-addressed
workload record.

The run stopped before shard GPU work because the corrected 41-condition
lower/central/upper planned-job estimate is $37.420758913120075 /
$46.858448641400095 / $58.65556080175012 versus a conservative $11.7276774
post-probe remaining cap. The separately approved next-stage ceiling is $10,
leaving exactly $1.7276774 margin. The estimate weights committed sample token
totals to validated shard/full populations, counts 20 native + 20 MT + one
oracle condition, and uses explicit proxies for unmeasured models and
translation. A repaired CLI/stage structural replay is retained separately
from the real A40 throughput probe. Both paid round-3 probe attempts were
deleted and `runpodctl pod list --all` returned `[]`; after the cost gate, no
later evaluation job was launched. No shard, model, reranker,
full-development, or holdout metrics exist. See
`reports/retrieval-pilot-results.md`, its JSON aggregate, and sanitized
manifests for the evidence and gate arithmetic.
