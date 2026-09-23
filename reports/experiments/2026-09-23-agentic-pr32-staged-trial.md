# PR #32 staged agentic trial

Objective: test whether the agentic controller produces supported answers beyond
the submitted Luna single-search baseline, and measure its trajectory, latency,
and cost before considering a full benchmark run.

Code: `codex/agentic-on-main` at `4679493` for these live cases. The quote-context
fix preserves the reader's validated occurrence offsets. Use the pinned
`configs/thin-controller.yaml`; do not tune between cases in a stage.

Inputs: previously consumed, non-holdout private case files under the earlier
worktree's ignored `decrypted-queries/thin-batch-20260923/`. Distinct numeric
question IDs avoid counting language variants of one question independently.

Stages:

1. One case: `hi-354`. Inspect the full search/read/lead/final trace and answer.
2. Five total: add `ar-684`, `ru-10`, `bn-679`, `de-1110`; inspect every case.
3. Twenty total, only if stage two is sound: add `cy-1037`, `en-943`, `es-166`,
   `ml-798`, `hi-1182`, `de-58`, `ar-1212`, `sw-255`, `fr-1264`, `fi-156`,
   `ta-366`, `zh-560`, `pa-464`, `gu-963`, `or-1135`.

Budget and lifecycle: at most $6 model spend per case, $30 aggregate model
spend, one serverless worker, and no automatic paid-case retry. A case gets a
35-minute wall-clock allowance. The temporary endpoint is warmed only during
an active stage and returned to zero workers afterwards. Stop the stage on an
unexplained failure or unsupported confident answer. The full benchmark needs
a separate decision. The batch supervisor preserves partial traces, reserves
the full per-case cap when a charge is unknown, and enforces a stage deadline.

For each case, retain the ignored `events.jsonl`, provider requests/responses,
`trace-summary.json`, and private answer. Review original query equality,
searches, selected document ranks, full-document reads, new evidence by wave,
candidate changes, stop basis, citation support, provider cost, and wall time.
Compare with the initial-only evidence from the same run; the old top-500
baseline is context, not a controlled pair.

The CA-MTL-3 volume region lacked allocatable stock during this trial. A
temporary HTTP load-balanced endpoint `dna8elgxndzu6n` used the same pinned
GCR image and a project EU-NL-1 serverless volume `q0xegdczti` on H100. Its
first container start exposed a missing offline Hugging Face model cache in
that regional volume. We temporarily enabled online loading, populated the
public pinned model cache, obtained a real service response, then restored
offline loading. A subsequent cold start used the cached models successfully.
The original CA endpoint's pool and min=0/max=1 setting were restored. Both
endpoints had zero live workers after the interrupted batch; the temporary EU
endpoint remains min=0/max=0 until the next bounded test.

Frozen-code trial results (private traces are in ignored `artifacts/private/runs/`):

| Case | Outcome | Waves | Searches | Reads | Model calls | Wall time | Measured model cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hi-354 | Answer supported by inspected source quotes; one reader failure | 1 | 5 | 5 | 25 | 479 s, including 223 s startup | $0.1184 |
| ar-684 | Best-effort title with an unresolved linkage; reader failures | 3 | 13 | 11 | 66 | 950 s | $0.5043 |
| ru-10 | Answer supported, but reached wave ceiling unnecessarily | 10 | 16 | 10 | 96 | 821 s | $0.3147 |
| bn-679 | Stopped during diagnosis; no final answer | partial | 31 | at least 16 | 135 completed | 1345 s | about $0.565 completed calls; final bill unknown |
| de-1110 | Not started | — | — | — | — | — | — |

The interrupted Bengali trace reserves another $5.17 for unknown in-flight
provider cost. This is a conservative budget charge, **not** a measured bill.
RunPod posted $0.4004 for the temporary endpoint's 18:00 UTC hourly bucket;
later hourly billing had not posted when inspected. Do not infer total GPU
spend from this partial figure.

The main code defect in this frozen run was the lead handoff: an unsupported
quote ID or a descriptive candidate-label mismatch could reject a model's
`finalize` decision and launch another wave. Offline replay found the first
ru-10 lead response had six valid support IDs and one mistyped ID. All ten
intermediate lead responses requested finalization, while the host continued
research. Reader exact-quote failures also interrupted independent work.
The current change set addresses these generic defects and requires offline
replay plus a new one-case live retest before any wider stage. The four-case
stage was deliberately stopped when the defect became clear; it is not a
five-case validation result.

The follow-up fix was replayed offline against the first `ru-10` lead response.
It now ends the research loop with an explicitly uncertain, uncited handoff
after one failed citation-repair call, rather than launching nine more waves.
Candidate assessments must match the selected candidate's normalized identity
and evidence IDs; an unresolved assessment link blocks a `supported` stop.
The finalizer still receives the retained initial and research evidence.
Reader-output failure is contained to the affected assignment. The batch
supervisor now stops child process groups and verifies zero workers in teardown.
The full local suite passed (879 passed, one skipped) and Ruff passed.

Two live one-case retest attempts with the fixed branch did **not** reach the
query. The EU-NL-1 H100 endpoint requested one worker but RunPod reported zero
allocated workers throughout the bounded wait. A retry on the same pinned image
and cached volume using L40S allocated a worker, but it remained `THROTTLED`
without reaching service readiness. Both were deliberately interrupted before
retrieval or OpenRouter calls. Their supervisor records conservatively reserve
$6 each because no terminal model-cost summary exists; these reserves are
**not measured model spend**. No answer-quality result can be inferred from
these attempts. After each stop, the endpoint returned to min=0/max=1 with
zero workers, and no child process remained. The next paid test should start
with one case only when the endpoint has allocatable capacity.

## Current corrective pass (offline; no paid query yet)

Astra's read-only audit of the staged trajectories found three general failure
paths: lead finalization could be rejected because of inconsistent citation or
candidate-assessment handling and converted into another research wave; a reader
response with one bad span could discard other valid facts; and a failed
document read could disappear when a sibling document succeeded. The batch
supervisor also let children inherit blocked termination signals.

The current branch separates permission to stop from permission to claim a
fully supported answer. A failed supported-stop check gets one bounded repair,
then an uncertain best-effort handoff rather than a generic new wave. Same
candidate assessments are aggregated for support, conflicts, and missing links.
Research still requires a named material gap and concrete objective. Independent
inspection of all eleven saved `ru-10` lead provider responses found that every
one requested `action=finalize` with `stop_basis=supported`. The historical ten
research waves were therefore created by the host rejection path, not by ten
model requests for more research. This confirms the target of the stop-policy
fix; it does not prove that the new code improves answer accuracy.

Independent reader facts now survive exact-source validation; incomplete outputs are marked
partial and never replayed as complete cache hits. In offline saved-response
analysis, Arabic had 153 source-matched facts of 169 and Bengali had 171 of
198. A representative response in each language now retains four validated
facts while withholding two and one invalid facts, respectively.

Document read outcomes, including partial reads and bounded failure codes, are
retained in local reports and traces. The host suppresses repeat attempts on
known nonretryable HTTP 400/413/422 or oversized-source failures. A configured
800,000-byte reader source guard stops oversized model calls before dispatch;
it does not truncate the document or pretend that it was read. Such a document
remains an explicit evidence gap. The document selector's JSON schema permits
only IDs actually returned in the current search. Internal read-status metadata
is excluded from OpenRouter prompts.

The batch supervisor now permits child processes to receive termination
signals; a real subprocess regression verifies graceful interruption. Current
offline verification: full local suite 893 passed, one skipped; focused partial
integration 165 passed. No post-fix live answer-quality claim is made here. The
next decision remains a single bounded live query with the endpoint restored
to zero workers, followed by trajectory inspection before expanding the stage.

The attempted `ffb8bff` one-query `ru-10` retest did not reach the query. Two
local preflights stopped before endpoint allocation: the SOPS RunPod key was
stale (401), and a corrected launcher initially omitted the required artifact
cache settings. With the working local RunPod key and all cache settings loaded
in memory, the final preflight passed. The endpoint then reported zero
allocated workers for over two minutes. The supervisor was interrupted and
gracefully stopped its child. Its conservative accounting charged a $6 unknown
reserve, but the trace contains only run/startup events: no search, read, or
OpenRouter operation. Endpoint health after teardown reported zero workers;
settings remained min=0/max=1, and no batch/canary process remained. This is
another capacity failure, not a post-fix answer-quality observation. Do not
launch a wider stage until a worker is actually allocatable.
