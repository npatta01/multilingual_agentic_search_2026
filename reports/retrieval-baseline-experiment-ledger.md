# Retrieval Baseline Experiment Ledger

**Closed:** 2026-08-17; chunk decision updated 2026-08-18
**Decision:** use `Qwen/Qwen3-Embedding-8B` with 2,048-token chunks and a
256-token overlap as the single, reversible retrieval baseline. Keep
`tencent/KaLM-Embedding-Gemma3-12B-2511` as the strongest recorded challenger,
not as a second production index.

## Why this is the baseline

Qwen is not a statistically proven winner. It is the best next-step baseline
after combining the user's single-index constraint with the observed evidence:

- It passed the complete native-to-English alignment check: 999/1,000 correct
  English counterparts at rank 1, and 999/999 after excluding the common
  `fi-10` source-pair anomaly.
- On the same shard and qrels, Qwen's 1,024-token native candidate recall was
  close to KaLM's 4,096-token result: evidence Recall@100 was 65.26% versus
  65.52%, while gold Recall@100 was 74.40% versus 76.42%.
- Qwen's completed 1,024/2,048/4,096 controlled sweep ruled out 4,096: it had
  the weakest point estimate on all six native headline metrics, took the most
  embedding time, and lost 1.96 points on gold nDCG@10 and 2.67 points on gold
  Recall@10 versus 2,048, with both unadjusted clustered intervals below zero.
- Qwen 1,024 retains about a 1.7-point evidence early-rank point-estimate lead
  over 2,048, while gold early-rank quality is nearly identical. Every retained
  1,024-versus-2,048 clustered interval includes zero, so neither is
  statistically established as better. The 2,048 choice is the user's accepted
  tie-break: it is close to the 1,973-token median document, halves passage
  count, and remains reversible because all 1,024 artifacts are preserved.
- Qwen is the smaller embedding model (8B versus KaLM's 12B and Harrier's
  27B), has an official Sentence Transformers recipe, and is the simplest of
  these quality candidates to operate. Easier fine-tuning is plausible from
  size and ecosystem support but was not measured.
- The selected model revision is still the current public Hugging Face model
  revision as of closure.

This is a pragmatic baseline choice. The direct model comparison is partly
confounded by chunk size. A closure-time paired source-qid bootstrap found that
every reported Qwen-versus-KaLM interval crossed zero at 30 clusters. This
means the observed differences are not statistically distinguishable at this
sample size; it does not establish equivalence. The next qrel-backed reranker
experiment is therefore the confirmation gate.

A 2026-08-18 frozen-packet review by Claude Fable, Codex GPT-5.6 Sol xhigh,
and Gemini 3.1 Pro High unanimously found no blocker to choosing 2,048/256 and
rejecting 4,096. The panel also required calibrated wording: 4,096 is
cost-dominated and consistently worse, while 2,048 over 1,024 is a user-
preference tie-break under unresolved statistical uncertainty—not a measured
quality win.

## Frozen configuration

| Item | Selection |
|---|---|
| Embedding model | `Qwen/Qwen3-Embedding-8B` |
| Model and tokenizer revision | `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af` |
| Query instruction | Model-card web-search retrieval instruction |
| Pooling | Model-card last non-padding token |
| Normalization | Float32 unit normalization |
| Vector dimension | 4,096; no embedding truncation |
| Passage chunking | 2,048 model tokens, 256-token overlap |
| Chunker | `semantic-text-splitter==0.32.0` with the Hugging Face tokenizer |
| Candidate aggregation | Maximum passage score per document; fixed unique-document depth |
| Retrieval baseline depth | Top 100 unique documents for reranking |
| Query path | Native multilingual query; English is diagnostic only |

The 2,048-token choice is a passage size, not the model context limit. Qwen's
configured model limit remains 40,960 tokens, and the audit disabled query
truncation.

## Experiment population and label provenance

- Corpus: shard `0000` from `mast-benchmark/100k-corpus-2026`, pinned at
  `8c0eab1689410716fe699083b4ea5898e7cc3673`.
- Retrieval screen: 30 development qids, 20 non-English native languages,
  plus one English-oracle diagnostic per qid: 630 rows total.
- Alignment audit: all 50 released qids in 20 non-English languages: 1,000
  native/English pairs per model.
- Qrels: `texttron/BrowseComp-Plus`, pinned at
  `046949032b0328319cc9a02663a759ec601d9402`. This commit matched upstream
  `main`/`HEAD` at closure. These are external experimental qrels, not labels
  supplied by the MAST organizers.
- Evidence qrels: 5,064 rows, SHA-256
  `a6f594975be57339de9e4e9f67f13c044f647feda77c0b84c45a1581e3041bd1`.
- Gold qrels: 2,407 rows, SHA-256
  `b875af4a745712bee7a94f464ed989232f8c77977c31824428470e11dcb28c73`.
- Holdout: unopened. All selection findings are shard-screen development
  findings and are not benchmark-comparable full-corpus results.

## Retrieval results

All values below are native-query means over the same 600 query-language rows.
The three Qwen rows are a controlled within-model chunk comparison. The
4,096-token KaLM and Harrier rows are useful quality-ceiling references, but
their different models prevent a clean model-only causal comparison.

| Model / chunk | Evidence nDCG@10 | Evidence R@10 | Evidence R@100 | Gold nDCG@10 | Gold R@10 | Gold R@100 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 8B / 1,024 | **0.3212** | **0.3396** | **0.6526** | 0.2654 | **0.4312** | 0.7440 |
| **Qwen 8B / 2,048** | 0.3042 | 0.3230 | 0.6463 | **0.2662** | 0.4307 | **0.7487** |
| Qwen 8B / 4,096 | 0.2887 | 0.3040 | 0.6360 | 0.2466 | 0.4040 | 0.7364 |
| KaLM 12B / 4,096 | 0.3516 | 0.3447 | 0.6552 | 0.3220 | 0.4555 | 0.7642 |
| Harrier 27B / 4,096 | 0.3257 | 0.3320 | 0.6342 | **0.3411** | **0.4639** | 0.7438 |

The quality-ceiling comparison found no statistically established
Harrier-versus-KaLM winner. KaLM's native Recall@100 point estimate was about
2.1 percentage points higher on both qrel families, but both source-qid-
clustered intervals included zero. Harrier was stronger on several English-
oracle and early gold metrics. A dual-model union was diagnostically useful,
but it is not selected because the project requires one index and much of its
raw gain came from evaluating more than 100 documents.

### Paired uncertainty added at closure

The same 600 native rows were paired by query key and resampled over the 30
source qids with 20,000 bootstrap samples. Candidate recall was independently
recomputed from saved ranked document IDs and both qrel files. Positive deltas
favor the row named first.

| Comparison | Metric | Delta | 95% source-qid clustered interval |
|---|---|---:|---:|
| KaLM 4,096 − Qwen 1,024 | Evidence nDCG@10 | +3.04 pp | [−5.80, +11.72] |
| KaLM 4,096 − Qwen 1,024 | Evidence R@100 | +0.26 pp | [−9.23, +8.20] |
| KaLM 4,096 − Qwen 1,024 | Gold nDCG@10 | +5.66 pp | [−5.40, +17.83] |
| KaLM 4,096 − Qwen 1,024 | Gold R@100 | +2.03 pp | [−7.49, +10.07] |
| Qwen 2,048 − Qwen 1,024 | Evidence nDCG@10 | −1.70 pp | [−7.18, +2.28] |
| Qwen 2,048 − Qwen 1,024 | Evidence R@100 | −0.63 pp | [−3.56, +2.08] |
| Qwen 2,048 − Qwen 1,024 | Gold nDCG@10 | +0.08 pp | [−4.15, +4.21] |
| Qwen 2,048 − Qwen 1,024 | Gold R@100 | +0.47 pp | [−2.67, +3.45] |
| Qwen 4,096 − Qwen 2,048 | Evidence nDCG@10 | −1.55 pp | [−3.28, +0.33] |
| Qwen 4,096 − Qwen 2,048 | Evidence R@10 | −1.90 pp | [−4.26, +0.28] |
| Qwen 4,096 − Qwen 2,048 | Evidence R@100 | −1.03 pp | [−3.08, +0.77] |
| Qwen 4,096 − Qwen 2,048 | Gold nDCG@10 | −1.96 pp | [−3.22, −0.82] |
| Qwen 4,096 − Qwen 2,048 | Gold R@10 | −2.67 pp | [−4.73, −0.87] |
| Qwen 4,096 − Qwen 2,048 | Gold R@100 | −1.22 pp | [−2.80, +0.09] |

The full six-metric outputs and validation flags are retained in
`qwen-baseline-clustered-comparison.json` and
`qwen-chunk-followup-2026-08-18.json` in the closure artifact directory. The
two 4,096 gold early-rank intervals are unadjusted across several correlated
metrics; they are moderate evidence, not universal proof. The stronger
decision logic is that 4,096 is directionally worse everywhere and costs more.

### Language-specific retrieval notes

The closure package retains all 21 language/condition rows for Qwen and KaLM,
covering evidence/gold nDCG@10, Recall@10, and Recall@100. Results vary by
language rather than showing a uniform model advantage. The largest Qwen risk
is Swahili: KaLM is +13.75 points on evidence Recall@100 and +15.08 points on
gold Recall@100. Qwen is stronger at evidence Recall@100 in languages including
Arabic, German, Spanish, French, Hindi, Punjabi, Telugu, Thai, Urdu, and
Chinese. Each language contains only 30 qids, so these are diagnostic point
estimates, not individually powered selection claims.

The complete table is `qwen-kalm-by-language.csv` in the closure artifact
directory. Swahili is a mandatory slice in the reranker gate.

For the controlled Qwen chunk follow-up, 4,096 trails 2,048 in 19/20 native
languages on both evidence nDCG@10 and evidence Recall@10; it trails in 17/20
on gold nDCG@10. Each row below is a diagnostic point-estimate delta
(`4,096 − 2,048`), not a separately powered language claim. `en` is the
English-oracle diagnostic rather than a runtime query language.

| Language | Δ evidence nDCG@10 | Δ evidence R@10 | Δ evidence R@100 | Δ gold nDCG@10 | Δ gold R@10 | Δ gold R@100 |
|---|---:|---:|---:|---:|---:|---:|
| ar | −1.03 pp | −0.91 pp | −0.64 pp | −3.38 pp | +0.35 pp | +1.30 pp |
| bn | −1.39 pp | −1.94 pp | −1.77 pp | −2.85 pp | −0.11 pp | −2.79 pp |
| cy | −1.31 pp | −0.57 pp | −2.57 pp | −2.05 pp | −0.93 pp | −0.21 pp |
| de | −0.09 pp | +0.24 pp | −1.62 pp | +2.21 pp | +2.87 pp | −2.24 pp |
| en | −1.35 pp | −3.13 pp | +1.02 pp | −2.63 pp | −3.23 pp | −0.76 pp |
| es | −0.83 pp | −0.62 pp | −1.10 pp | −1.61 pp | −3.87 pp | −0.17 pp |
| fi | −1.94 pp | −1.99 pp | −1.14 pp | −2.15 pp | −4.06 pp | +0.37 pp |
| fr | −1.56 pp | −2.42 pp | −0.90 pp | −2.24 pp | −3.97 pp | −2.14 pp |
| gu | −4.27 pp | −4.70 pp | +0.88 pp | −4.81 pp | −8.26 pp | −0.09 pp |
| hi | −1.98 pp | −3.56 pp | −0.84 pp | −3.81 pp | −6.94 pp | −1.22 pp |
| kn | −1.50 pp | −0.82 pp | −1.52 pp | −1.44 pp | −0.83 pp | −0.19 pp |
| ml | +0.18 pp | −1.39 pp | +0.22 pp | −0.73 pp | −2.63 pp | −0.64 pp |
| or | −2.48 pp | −1.36 pp | −1.42 pp | −2.30 pp | −5.22 pp | −1.56 pp |
| pa | −0.47 pp | −0.90 pp | +0.75 pp | +0.45 pp | +0.56 pp | −1.98 pp |
| ru | −2.37 pp | −3.84 pp | −1.47 pp | −1.99 pp | −2.04 pp | −1.78 pp |
| sw | −1.30 pp | −2.61 pp | +0.48 pp | −1.82 pp | −6.76 pp | −3.00 pp |
| ta | −1.29 pp | −1.41 pp | −3.81 pp | −3.24 pp | −2.96 pp | −1.37 pp |
| te | −1.80 pp | −2.71 pp | −0.38 pp | −2.13 pp | −3.89 pp | +0.00 pp |
| th | −1.72 pp | −1.34 pp | −1.73 pp | −1.76 pp | −0.13 pp | −1.04 pp |
| ur | −3.24 pp | −4.21 pp | −0.60 pp | −4.10 pp | −5.31 pp | −4.72 pp |
| zh | −0.61 pp | −0.95 pp | −1.48 pp | +0.60 pp | +0.68 pp | −1.04 pp |

## Multilingual alignment result

| Model | Correct English @1 | Median paired cosine | Median margin over best wrong English |
|---|---:|---:|---:|
| Qwen3-Embedding-8B | 99.9% | 0.8530 | 0.4251 |
| KaLM-Embedding-Gemma3-12B-2511 | 99.9% | 0.8019 | 0.3310 |
| Harrier-OSS-v1-27B | 99.9% | 0.8523 | 0.2761 |

The three models have the same 999/1,000 top-1 score and the same sole miss,
`fi-10`, which each maps to English qid `549`. Qwen's larger margin is a
within-model robustness signal, not a cross-model retrieval score: cosine
scales differ between independently trained embedding spaces. The alignment
test confirms that broad multilingual query alignment is not the current
bottleneck; it does not establish document relevance.

## Runtime, footprint, and cost notes

| Run | Passages | GPU | Peak allocated memory | Passage embedding time | Exact retrieval time | Local artifact bytes |
|---|---:|---|---:|---:|---:|---:|
| Qwen / 1,024 | 120,225 | A40 | 17.36 GB | 24,288 s | 7.47 s | 2,025,792,947 |
| Qwen / 2,048 | 63,228 | A40 | 17.26 GB | 26,126 s | 6.20 s | 1,087,705,505 |
| Qwen / 4,096 | 36,081 | A40 | 32.33 GB | 34,196 s | 5.82 s | 639,722,581 |
| KaLM / 4,096 | 36,081 | A40 | 26.78 GB | 54,595 s | 5.59 s | 597,280,289 |
| Harrier / 4,096 | 36,081 | A100 80GB | about 55 GB | retained result reused corrected passage vectors | 6.79 s | 826,262,849 |

The broader experiment was authorized under a raised $30 ceiling. The Qwen
4,096 follow-up used one A40 at `$0.44/hour`. The provider did not honor the
requested 12-hour termination guard: the result finished at 02:56 EDT, but the
idle pod remained until the next status review. Gross uptime implies about
`$7.82`, roughly `$2.54` above the promised `$5.28` ceiling. The verified
artifacts were copied before manual deletion, and `runpodctl pod list --all`
then returned `[]`. Future paid runs require an independent
completion-triggered teardown monitor in addition to a provider deadline.

## What was ruled out or deferred

- **512-token passages:** not carried forward; the user requested a larger
  passage window and 1,024 performed well in the bounded sweep.
- **Qwen 1,024 as baseline:** retains the strongest evidence-family point
  estimates and remains the reversible fallback, but 2,048 was selected by
  user preference after all 1,024-versus-2,048 clustered intervals included
  zero.
- **Qwen 4,096:** completed and rejected. It was directionally worse on all six
  native headline metrics, had two unadjusted gold early-rank intervals below
  zero versus 2,048, and cost more time and memory despite fewer passages.
- **Harrier 0.6B and Octen 8B:** materially lower shard retrieval quality than
  Qwen 1,024.
- **KaLM as primary:** remains credible and slightly higher on candidate-recall
  point estimates, but it is larger, slower in the observed A40 run, and not
  proven superior. Preserve it as the one challenger if Qwen fails the next
  gate.
- **Permanent model fusion or two indices:** rejected for now because only one
  embedding index can be used. Saved union/RRF analysis remains diagnostic.
- **Translation as the main query path:** not selected. English queries remain
  oracle diagnostics; native multilingual queries are the runtime input.

## Known limitations

- The shard is positive-enriched and omits most full-corpus distractors.
- The two qrel families are useful external experiment labels but are not MAST
  organizer judgments and should remain separate.
- `fi-10` is a likely released query-pair anomaly, not definitively adjudicated;
  report sensitivity with and without it.
- The full model comparison did not hold chunk length constant. The added
  Qwen-versus-KaLM clustered intervals all cross zero, but they are wide and
  do not establish equivalence.
- The Qwen chunk follow-up inspected several correlated metrics without a
  multiplicity adjustment. Two 4,096-versus-2,048 gold early-rank intervals
  exclude zero; treat this as moderate evidence alongside consistent point
  estimates and cost, not proof across all possible retrieval populations.
- The query-alignment audit ranks against 49 English-query distractors, not the
  English document corpus.
- No reranker has been evaluated yet.

## Artifact inventory

The private Hugging Face bucket is the durable store. It contains the full
embedding batches, result JSON, logs, manifests, and checksums for the completed
Qwen, KaLM, and Harrier runs. The closure packet is a small sanitized index over
those immutable experiment prefixes; it does not duplicate the vectors.

| Evidence | Local path | SHA-256 |
|---|---|---|
| Selected Qwen result | `artifacts/private/runs/quick-screen-qwen-2048/result.json` | `80cba39354bd44bfd0e58614aa75af66e751bf4936d7a38f1b8687bfdbc13eaa` |
| Selected Qwen embedding manifest | `artifacts/private/runs/quick-screen-qwen-2048/embeddings/embedding-manifest.json` | `78abce4e589c67e406d313ebe9b01b9924a370c93ce51581f52cd3778e418ed7` |
| Qwen 1,024 result fallback | `artifacts/private/runs/quick-screen-qwen-1024/result.json` | `557177cec8c9f3e396634f5eabcc65bf58d225c3a7f580ee64aa0572fe0990d1` |
| Qwen 4,096 result | `artifacts/private/runs/quick-screen-qwen-4096-final/result.json` | `94095d64e5a38b01bbff4caa0dc8a07ae07b7f23afc8bf2625db0f0494993eff` |
| Qwen 4,096 embedding manifest | `artifacts/private/runs/quick-screen-qwen-4096-final/embeddings/embedding-manifest.json` | `c8207fd8c1dc825a0b335c695fde697d9f2f2cb79dc77957261863260101da56` |
| Qwen chunk follow-up comparison | `artifacts/private/runs/retrieval-baseline-closure-2026-08-17/qwen-chunk-followup-2026-08-18.json` | `ffb4677b997661d35fe3eda7e347f622841c8ea51c61313143641d08b7fe83c1` |
| Qwen chunk advisor synthesis | `reports/advisor-packets/qwen-chunk-followup-advisor-synthesis-2026-08-18.md` | `c166461fa3484c484dcbf8e30f287ca45cb135c8d13f8fd88cee6c28d5f8059b` |
| KaLM result | `artifacts/private/runs/quick-screen-kalm-gemma3-12b-4096-final/result.json` | `c342f120ee032db4fa9b6527f48dea5316c9d64368c01a505687039527542a60` |
| Harrier 27B result | `artifacts/private/runs/quick-screen-harrier-27b-4096-final/result.json` | `d4470b6994d4007a6373eb8e7f4d86374ce9a44a37fd0dea52cf6d9a8201c9a7` |
| Three-model alignment | `artifacts/private/runs/query-alignment-three-model-2026-08-17/query-alignment-all-models.json` | `7a85fd708e87d519f463fa13270ead2cabd8651d3006f88f56825d79e9794071` |
| Alignment report | `reports/query-alignment-three-model.md` | `49ec4ff9533ba6851b14929e6faf89f96d60262bc58f8d59320f8fe1c8d43991` |
| Harrier/KaLM comparison summary | `reports/quick-screen-model-comparison-data/summary.json` | `ad261b85a81d0b0ba2c27b9ed23972fb737a1867704ac48b824a0938a4e2ef12` |
| Prior advisor review | `reports/quick-screen-model-comparison-report/advisor-review.md` | `9e2ae302ec0bf4f0c20d558c7d942a38350a9dcb58cfb39f903edec8775e58c1` |

Remote experiment roots:

- `hf://buckets/Npatta01/multilingual-agentic-search-2026-artifacts/multilingual_agentic_search_2026/experiments/quick-screen-qwen-1024/`
- `hf://buckets/Npatta01/multilingual-agentic-search-2026-artifacts/multilingual_agentic_search_2026/experiments/quick-screen-qwen-2048/`
- `hf://buckets/Npatta01/multilingual-agentic-search-2026-artifacts/multilingual_agentic_search_2026/experiments/quick-screen-qwen-4096-final/`
- `hf://buckets/Npatta01/multilingual-agentic-search-2026-artifacts/multilingual_agentic_search_2026/experiments/quick-screen-kalm-gemma3-12b-4096-final/`
- `hf://buckets/Npatta01/multilingual-agentic-search-2026-artifacts/multilingual_agentic_search_2026/experiments/quick-screen-harrier-27b-4096-final/`
- `hf://buckets/Npatta01/multilingual-agentic-search-2026-artifacts/query-alignment-three-model-2026-08-17/`

Saved artifacts contain aggregate metrics, identifiers, hashes, vectors, and
runtime metadata. No decrypted query text or passage plaintext was uploaded.

## Next experiment

Evaluate one pinned multilingual pointwise cross-encoder on the **saved Qwen
2,048** unique-document candidates. This requires no new passage embedding and
does not reopen the single-index decision. Apply deterministic reranker input
construction and record input token counts, truncation rate, and document-token
coverage so the cross-encoder does not introduce a hidden length confound.

Report native and English-oracle evidence/gold nDCG@10 and Recall@10, retain
retrieval Recall@100 as the candidate-ceiling guardrail, include every language
and `fi-10` sensitivity, and measure latency, GPU-hours, and cost. Swahili must
be reported explicitly.

The first reranker screen is a within-baseline quality test, not another
embedding-model tournament. Use the same 30 development qids, keep candidate
depth in unique documents, and compare reranked metrics with the saved Qwen
2,048 retrieval-only baseline using the same source-qid-clustered uncertainty.
Do not open the final holdout.

**Closure status:** embedding and chunk-size selection are complete; reranking and
full-corpus holdout evaluation have not started.
