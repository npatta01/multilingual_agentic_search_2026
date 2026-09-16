# Luna reader baseline V1

[![MAST Luna reader baseline V1 pipeline](assets/luna-reader-baseline-v1.png)](assets/luna-reader-baseline-v1.svg)

The blue path is the executed baseline. Amber marks fallback or incomplete
evidence. The dashed purple box is the next experimental arm and was not run in
V1.

Each query-language row remains independent. The system searches the untouched
native-language question once. Documents are ranked by their best dense-scoring
indexed passage. The top 500 documents are selected; the retriever keeps up to
eight passages per selected document, globally selects the best 500 retained
passages, reranks those 500, and sends the top 50 complete passages with the
full question to the question-aware Luna reader. The reader and answer stages
each permit one malformed-output repair, so either stage can make up to two
provider calls. Cache hits can avoid new calls. The baseline does not translate
queries, share evidence across languages, or run follow-up retrieval.

The full run completed 1,050 rows across 21 languages. It produced 869 valid
reader records: 755 contained source-anchored facts and 114 reported no relevant
facts. Another 181 reader outputs remained invalid after the permitted repair.
The answer generator therefore received reader-fact bundles in 755 cases and
the raw top-50 packet in 295 cases: 114 valid no-fact records plus 181 invalid
reader records.

Validation here means that structure, provenance, hashes, offsets, and exact
source spans passed the implemented checks. It does not establish answer
correctness. Valid reader audits recorded an unresolved need for 653 cases;
the 181 invalid-reader cases had no valid needs assessment, and absence of a
recorded need does not establish complete evidence. The V2 candidates contain
1,044 cited answers and six uncited best-effort answers.

## Records

- [Method, results, limitations, and decision](../reports/experiments/mast-luna-reader-baseline-v1/notes.md)
- [Pinned experiment manifest](../reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml)
- [Aggregate metrics](../reports/experiments/mast-luna-reader-baseline-v1/metrics.json)
- [Compute cost](../reports/experiments/mast-luna-reader-baseline-v1/compute-cost.json)
- [Submission ledger](../submissions/mast-2026/SUBMISSION_LEDGER.md)
- [Archived historical run configs](../configs/archive/mast-luna-reader-baseline-v1/README.md)
