# Luna reader baseline V1

[![MAST Luna reader baseline V1 pipeline](assets/luna-reader-baseline-v1.png)](assets/luna-reader-baseline-v1.svg)

The blue path is the executed baseline. Amber marks fallback or incomplete
evidence. The dashed purple box is the next experimental arm and was not run in
V1.

Each query-language row remains independent. The system searches the untouched
native-language question once, retrieves 500 documents, reranks 500 indexed
passages, sends the top 50 and the full question to one question-aware Luna
reader, validates its evidence packet, and asks Luna for the final English
answer. It does not translate queries, share evidence across languages, or run
follow-up retrieval.

The full run completed 1,050 rows across 21 languages. The reader produced a
validated evidence packet for 869 cases; 181 cases used the raw top-50 fallback.
Because 653 cases retained an explicit unresolved evidence need, this system is
the single-query baseline rather than evidence that retrieval is solved.

## Records

- [Method, results, limitations, and decision](../reports/experiments/mast-luna-reader-baseline-v1/notes.md)
- [Pinned experiment manifest](../reports/experiments/mast-luna-reader-baseline-v1/manifest.yaml)
- [Aggregate metrics](../reports/experiments/mast-luna-reader-baseline-v1/metrics.json)
- [Compute cost](../reports/experiments/mast-luna-reader-baseline-v1/compute-cost.json)
- [Submission ledger](../submissions/mast-2026/SUBMISSION_LEDGER.md)
- [Archived historical run configs](../configs/archive/mast-luna-reader-baseline-v1/README.md)
