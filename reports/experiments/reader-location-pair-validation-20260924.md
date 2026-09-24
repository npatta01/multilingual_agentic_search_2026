# Source-location reader validation, 2026-09-24

## Decision

Retain the source-location reader as a promising extraction mechanism, but do
not treat a valid location ID as proof that a finding is supported. Add a
generic claim-to-cited-text check before findings are handed to researchers.

## Inputs and method

- Code revision at start: `732d44e` on `codex/agentic-on-main`.
- Nine saved question–document pairs: two German documents from `de-58`, three
  Hindi-question documents from `hi-1182`, and four from `hi-354`.
- Replayed the original source document and focused question through the packet
  reader. Sources ranged from 2,958 to 137,347 characters. This did not run
  retrieval, lead planning, or final answer generation.
- OpenRouter Luna, up to two calls per pair, maximum output setting 65,536,
  $2 aggregate stop. Raw requests, responses, and pair summaries are in ignored
  `traces/reader-location-pairs-20260924-v1/` and `-v2/`.
- Manually compared every returned finding with its host-resolved cited source
  text. A valid ID alone was counted as structural validity, not semantic
  support.

## First pass

All nine pairs returned structurally valid results: seven in one call, two
after repair. There were 34 accepted findings and no withheld locations.
Reported model cost was $0.0586495. Manual review found attribution problems
in seven of nine pairs. The recurring patterns were:

- Unsupported absence findings, such as saying a clue was absent while citing
  only section headings or unrelated text.
- A real detail existed elsewhere in the document, but the selected IDs did
  not contain that detail. One claim about a family illness cited nearby career
  sentences instead of the illness sentence.
- A repaired response repeated several biographical findings.

The two German funding pairs had directly inspectable support. A structurally
valid reader output is therefore not an adequate success measure.

## Generic prompt correction and four-pair replay

The reader prompt now asks for direct support of every named person, date, and
relationship, disallows absence as a sourced finding, and asks for distinct
findings. The request change invalidated the previous model cache identity.

| Pair | Earlier | Revised | Manual assessment |
| --- | ---: | ---: | --- |
| `hi-1182-45` | 11 findings, 2 calls | 4 findings, 1 call | Duplicate and absence findings removed; cited text covers positive claims. |
| `hi-354-33` | 2 findings | 2 findings | Still missing decisive cited text for the family-illness and internship details. |
| `hi-354-108` | 2 findings | 0 findings | Irrelevant document now rejected. |
| `hi-354-158` | 2 findings | 1 finding | Reduced noise, but its citations still omit some role details in the claim. |

Revised four-pair reported model cost was $0.02375415. Total reported model
cost for both passes was $0.08240365. No RunPod GPU was started. Remote Hugging
Face cache publication failed; complete responses remained in the ignored local
cache and traces.

## Retain/reject

Retain source IDs and host extraction of original text. Retain the revised
prompt as a measured improvement, not as a complete fix. Reject the assumption
that the reader's own selected IDs always substantiate its prose. Next test:
one batched, small-model check per read that sees each finding and its selected
source text, accepts only directly supported findings, and reports unsupported
ones for a focused citation repair or omission. Measure whether that check
catches the two remaining failures without discarding the well-supported
findings. Do not expand to a large query run based on structural validity alone.
