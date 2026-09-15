# Luna reader baseline V1

## Summary

The four-case canary completed the intended one-search pipeline, but manual review found that two cases lacked enough retrieved evidence to resolve the target. The full 1,050-case baseline is running to measure how often a single native query and top-50 reader packet succeed before adding follow-up retrieval.

## Method

Each query-language row is independent. The system searches the untouched native-language question, densely retrieves 500 documents, reranks 500 indexed passages with Qwen3-Reranker-0.6B, sends the top 50 passages and full question to one Luna reader, and sends the validated reader facts to one Luna answer generator. No evidence is shared across languages and no follow-up query is issued.

Every reader fact contains exact source spans with passage hashes and offsets. A malformed reader response gets one repair. If both reader outputs are invalid, the answer generator receives the same raw top-50 packet and the private audit records the fallback and validation codes. The answer stage always returns a best-supported answer.

## Results

The canary completed four of four cases with nine provider calls, 416,017 prompt tokens, 4,480 completion tokens, $0.10930245 in model cost, and $0.0919 in GPU cost. Two cases were fully resolved on manual review. Two reader records explicitly identified a missing target-level evidence need; one of those produced an answer that was verified wrong using independently retrieved evidence from another language's separate run.

## Observations

The reader caught an evidence gap that the answer generator did not respect. This separates retrieval/coverage failure from extraction failure and gives the paper a measurable reason for the planned follow-up-query arm.

Two live validation defects were fixed before the successful canary: OpenRouter's canonical Luna model alias was rejected despite matching the pinned model, and a uniquely matched exact quote used a one-based occurrence label. The final resolver accepts a canonical model alias and ignores the occurrence label only when the exact quote has one unambiguous source location.

## Limitations

The structural `supported` status only proves that cited reader facts have exact source provenance. It does not prove that those facts cover every question constraint or directly support the final target. Manual canary review therefore remains separate from structural validation.

Answer accuracy cannot be measured for the full private test set. Unresolved-needs rate, fallback rate, cost, and qualitative spot checks are the available diagnostics.

## Decision

Retain this configuration as Baseline V1 and complete all query-language rows. Treat unresolved target needs as the trigger signal for a separate pluggable follow-up retrieval arm; do not alter V1 after the canary.

## Artifacts

The successful canary and the seven full partitions are stored under the private Hugging Face Bucket URIs recorded in `manifest.yaml`. Local downloads remain under ignored `artifacts/private/` paths. This directory contains only sanitized aggregate evidence.
