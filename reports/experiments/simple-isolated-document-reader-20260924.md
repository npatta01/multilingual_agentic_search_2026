# Isolated document reader: selected evidence stays with the finding

Status: reader replay and focused-researcher trace review complete.
This changes the agentic reader, not either submitted single-pass RAG system.

## Decision and boundary

Keep one two-stage tool behind the existing reader interface:

1. The selector sees the original multilingual question, focused task, and
   complete source text. It copies relevant, self-contained excerpts, grouping
   passages that need to be understood together.
2. The host resolves each exact copy to the original source. It drops invalid
   copies while retaining valid siblings. An empty selection means no relevant
   evidence; an invalid selection remains a failure.
3. A private writer sees only the selected excerpts, without the question. It
   returns any number of factual findings per evidence group. Each finding
   carries that group's complete selected excerpts unchanged.
4. The focused researcher receives findings and their support, not the full
   source or either reader transcript. It decides relevance, combines documents,
   and pursues unresolved questions.

There are no new repair loops, contextual windows, anchor sets, semantic rules
in Python, or extra verifier calls. The existing model configuration, shared
budget, cache, and exact-source provenance remain in use. Exact copying proves
where text came from; it does not prove that every generated assertion follows
from it. Semantic review remains a separate experimental check.

The core module is 145 lines, including both prompts and output types. Existing
adapter wiring and accounting add about 80 net lines; no dependency or agent
framework was added. Production code contains no benchmark-case-specific rules.

## Failure caught before promotion

The first live trial used this two-stage tool but allowed the writer to select
a smaller citation subset for each finding. Five already-consumed document
pairs produced 31 findings in 10 model calls, costing $0.02610510. All copies
matched the source; an independent review found one unsupported attribution
in the exported handoff. The writer had seen the identity information in a
sibling excerpt, but its chosen citation omitted that excerpt.

The correction removes that unnecessary citation-subset decision. A finding
names its evidence group, and the host attaches the entire selected group.
This preserves distant supporting passages without adding surrounding document
text. A group does not itself establish identity: the writer must still preserve
source qualifications and distinguish unrelated people.

The corrected handoff returned 24 findings in five cached-selection replays
($0.00268040). Review found one possible causal overstatement in the prose.
A generic source-close writing instruction then required separate factual
statements rather than a connected narrative. The final five-pair replay
returned 36 findings; independent review found no definite unsupported
overclaims against their complete exported support. This is a small diagnostic
sample, not a guarantee that future model summaries cannot overstate evidence.

The earlier mistakes survived structural tests because those tests checked
valid IDs and source offsets. They did not check the claim against the support
actually exported. The new gate inspects precisely that handoff, including
useful partial evidence and unsupported strengthening.

## Reproducibility and scope

- Parent code revision: `32ee30e`; implementation and prompts are committed
  with this record in `src/mast_retrieval/document_reader.py` and the existing
  `thin_live.py` adapter.
- Model: `openai/gpt-5.6-luna-20260709`, OpenAI through OpenRouter; medium
  reasoning, configured 65,536 output-token ceiling, no source truncation.
- Five saved pairs from consumed `de-58`, `hi-1182`, and `hi-354` runs; source
  sizes range from 5,890 to 137,591 UTF-8 bytes. These are diagnostic cases,
  not a representative accuracy sample or a newly opened holdout.
- Initial traces: ignored `traces/simple-isolated-reader-20260924-v1/`.
  Group-handoff traces: ignored `traces/simple-isolated-reader-20260924-v2/`.
  Final-prompt traces: ignored `traces/simple-isolated-reader-20260924-v3/`.
  Saved selection calls are reused through validated local cache.
- No GPU, embedding, retrieval service, deployment, or submission changes.
  All question, source, and provider payloads remain in ignored local artifacts.
- Reader diagnostics record stage, source size, call/cache counts, rejected
  excerpts, finding count, prompt/completion/cached tokens, reported cost,
  uncertain cost reservations, and provider latency, including failed attempts
  when the transport supplies elapsed time. Provider request/response traces
  distinguish selection and writing.

## Corrected-tool verification

| Saved pair | Findings | New calls / selection cache hits | Reported cost | New-call seconds |
|---|---:|---:|---:|---:|
| de-58 / 35 | 1 | 1 / 1 | $0.00015880 | 1.22 |
| de-58 / 42 | 4 | 1 / 1 | $0.00030900 | 1.98 |
| hi-1182 / 40 | 12 | 1 / 1 | $0.00087510 | 5.12 |
| hi-1182 / 45 | 8 | 1 / 1 | $0.00069600 | 4.59 |
| hi-354 / 33 | 11 | 1 / 1 | $0.00090355 | 4.95 |

All five retained exact source matches with no repair calls or discarded
excerpts. The table measures the writing calls; selection came from local
cache, so these are not cold full-document timings. Provider-reported cached
prompt tokens were zero; application-cache hits are counted separately.
An offline repeat of the final five pairs made zero provider calls and reused
all ten validated stage outputs; the prompts matched the recorded paid requests.

The frozen checks cover preservation of funding identifiers, marriage-order
qualifiers, supporting-role versus career-start wording, and separation of
different people's education, illness, and caregiving facts. The Hindi cases
still lack several requested facts. Missing question coverage is not treated
as proof that the full source contains no further useful evidence.

Local verification: 141 tests passed across the reader, structured-call boundary,
live adapter, serverless adapter, and canonical runner; Ruff and diff checks
passed. Checks include distant support, a nine-excerpt group, unknown groups,
invalid-copy sibling recovery, empty versus invalid output, no raw fallback,
unchanged source offsets, cache identity/provenance, charged calls, and failed
transport latency. A genuine source excerpt is retained even if it contains
the original query text; provenance, not a query-substring heuristic, governs
that decision.

## Focused-researcher replay

The real researcher chose a document from saved search snippets, called the
real isolated reader with its own focused question, and synthesized a report.
The saved-search adapter does not test live retrieval quality. Each case allowed
one search and one document read, with a shared $0.50 model cap.

| Case | New model calls | Reader cache hits | Reported cost | Provider seconds |
|---|---:|---:|---:|---:|
| hi-354 | 5 | 0 | $0.01753645 | 55.40 |
| de-58 | 4 | 1 | $0.00848090 | 22.21 |

Both completed without reader repair or invalid exported source offsets. The
Hindi selector made one inexact copy among eight selected excerpts. The host
discarded that copy, retained the valid groups, and marked the read partial;
the invalid selector response was not cached. This is a successful recovery of
valid evidence, not a claim that extraction never makes a copying error. The
complete document appeared only in the selector request; the writer and
researcher saw selected evidence. The German writer reused a validated evidence-only result
despite the researcher choosing a new focused question. The Hindi researcher
retained partial candidates and unresolved identification links rather than
inventing the requested answer.

Paid traces are under ignored `traces/simple-reader-focused-20260924-v1/`.
Total reported cost across all reader trials and both focused replays in this
change: **$0.05774530** (29 new model calls). No GPU cost was incurred.

Independent review found no material candidate-level false conclusion in these
two reports. The Hindi researcher did produce a stray schema-like string inside
a prose list and briefly described a partial education clue too strongly;
its detailed assessment correctly kept the candidate unestablished. These are
remaining researcher output-quality issues, not reader source-validation
failures. They are retained in the trace rather than hidden by cleanup rules.

Offline replay then applied the controller's report normalization and actual
report validator. Both reports passed, including lead/candidate citation IDs,
source offsets, tool-use counts, and the Hindi partial-read outcome. German
used five cached calls; Hindi used four cached calls plus its exact saved
selector response, since that partially invalid response was intentionally
excluded from cache. All network calls were disabled. The simulated accounting
charge was $0.01040810; actual new cost was zero. Artifacts are under ignored
`traces/simple-reader-focused-20260924-v1-recorded-replay/`.

This record does not claim a full search-to-final-answer benchmark run, perfect
researcher prose, or reliable stopping across a wider sample. Retain the
isolated-reader correction for bounded evaluation; do not promote it to a full
benchmark on this evidence alone.
