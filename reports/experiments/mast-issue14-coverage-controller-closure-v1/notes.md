# Issue 14 evidence-coverage closure spike

## Result

The evidence-coverage controller passed this deliberately tiny feasibility
check. It marked both answerable English cases `answer_ready` and the
distractor-rich evidence miss `follow_up`. It did not falsely claim that the
missing answer was supported.

Manual inspection checked all nine handle assignments across seven supported
requirements. Each cited passage supported the assigned need. The controller
also represented the two absent evidence needs as missing and did not put an
answer value into a requirement description.

This is enough to retain evidence-coverage checking as a candidate component
for a future holistic retrieval design. It is not enough to promote an agentic
retrieval system.

## Bounded method

The frozen set contained three existing English development cases:

- two cases whose decisive evidence appeared in the supplied top-20 passages;
- one evidence miss whose top-20 contained highly relevant distractors but not
  the requested funding fact.

The controller received the original question and twenty reranked passages
with opaque handles. It produced answer requirements, support status and
handles, one readiness decision, and up to three follow-up drafts. No generated
search was executed. No final answer model or nuggetizer was called.

The run used `openai/gpt-5.6-luna` through the pinned Azure route. Three valid
provider calls cost `$0.02391565`; no schema repair was required. A replay used
three cache hits, made zero provider calls, cost `$0`, and reproduced output
SHA-256
`249d66367f45461225006d9b8ac17264423ec124ec6aae62301b1ab79c374c85`.
The cache preflight and response writes completed against the private Hugging
Face Bucket L2.

One preliminary request was rejected with HTTP 400 because the Azure
structured-output implementation did not accept the redundant `uniqueItems`
JSON-schema keyword. It returned no usage or cost record. Removing that keyword
was a mechanical compatibility correction: the typed domain validator still
enforced unique handles, while the prompt and cases remained unchanged.

## Interpretation

The useful signal is not that the model generated more searches. It is that it
correctly distinguished:

```text
evidence contains what is needed -> answer_ready
evidence is relevant but lacks the requested fact -> follow_up
```

The three follow-up drafts all targeted the actual missing acknowledgment or
funding fact and used a paper title or author names grounded in the supplied
evidence. They were nevertheless keyword-heavy rather than consistently
sentence-form. A later source-language design should treat query realization as
a separate component and test whether its searches recover evidence.

## Limitations

This selected three-case English spike cannot estimate accuracy, false-readiness
rate, retrieval gain, follow-up recovery, multilingual performance, or final
answer quality. The follow-up searches were intentionally not run. A passing
result means only that the controller idea survived a basic sanity check.

## Closure decision

Close this workstream with raw-query retrieval and raw top-100 RAG as the
baseline. Do not promote the one-shot planner or nuggetization from the existing
evidence. Retain the evidence-coverage controller only as an input to a future,
separately scoped holistic experiment with source-language follow-up retrieval,
explicit stopping rules, and end-to-end answer evaluation.

Private questions, passages, provider responses, and controller outputs remain
under `artifacts/private/issue14/closure-coverage-controller-v1` and in the
private cache. They are not committed in this report.
