# V21 canonical-evidence live canary

Date: 2026-09-19
Decision: **REVISE before scaling. Retain V21 as the safe operational baseline.**

V21 completed the three-case paid canary without a provider stop, terminal
placeholder, or uncaught finalization failure. It safely abstained on the two
cases whose canonical answer targets were unsupported and returned one audited
tentative answer. This validates the repaired execution and grounding path, but
it does not show that the research strategy can solve the two hard cases.

## Hypothesis and bounds

The live hypothesis was that V21 would preserve the V20 research envelope while
converting safe evidence annotations locally, rejecting unsupported evidence,
and always producing a typed grounded answer or typed abstention.

The authorized bounds were the three pinned cases `ar-684`, `ml-798`, and
`ru-10`; OpenRouter Luna; a shared provider cap of $6; and one RunPod GPU for at
most one hour at no more than $1.60/hour. The run used the private Hugging Face
Bucket cache and output prefix required by the experiment contract.

## Pinned inputs and runtime

- Configuration:
  `configs/dstack/multilingual-team-canary-v21.dstack.yml`
  (`sha256:decb6fe895d6bf7bbe159adf844bd690da9c1f935bca46ad10158e91b74f849d`)
- Container:
  `ghcr.io/npatta01/mast-retrieval-gpu@sha256:bdc13568a66a67c9bb6d75729e4857de7b843faf16a9bbcdad748942609fa9cf`
- Query source:
  `sha256:ebf92d888f6ab1dfa21fd4f56a42f4590b62f4611ed8730f388f1cfca38b6625`
- Retrieval inputs:
  `sha256:2d9663d5908b8fcd77280cf5fd12c2dfa86821295b1b4f6bc5097b518fd5978f`
- Model: `openai/gpt-5.6-luna-20260709`
- Runtime: RunPod A40, CUDA, on demand, $0.49/hour
- dstack termination: exit 0, `all_jobs_done`; the instance was released
- Remote artifact root:
  `hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v21/output`
- Ignored local copy:
  `artifacts/private/runs/mast-multilingual-team-canary-v21`

The in-container preflight passed the final V21 focused and full offline gates:
69 focused tests passed with 6 expected warnings; 1,054 full-suite tests passed,
1 was skipped, and 54 expected warnings were emitted. The downloaded artifact
manifest was checked with `sha256sum -c SHA256SUMS`; every file matched.

## Result

| Case | Result | Rounds | Searches | Provider calls | Model cost | Canonical result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `ar-684` | Insufficient evidence | 2 workers + finalization | 5 | 28 | $0.12017 | Target missing; 2 missing requirements, 1 partial |
| `ml-798` | Insufficient evidence | 2 workers + finalization | 7 | 35 | $0.08358 | Target missing; 4 missing requirements, 1 supported |
| `ru-10` | Tentative: Mbem, Cameroon | Initial evidence + audit | 1 | 2 | $0.00216 | Target and birthplace supported; identity remains conditional |
| **Total** | **Partial** |  | **13** | **65** | **$0.20591** | No execution failure |

The search counts include the original source-language search. The coordinator
issued 4 additional Arabic searches, 6 additional Malayalam searches, and no
additional Russian search. The initial query was never replaced by an English
translation.

GPU cost was $0.2285, so direct model plus GPU spend was approximately
**$0.4344**, well below the authorized bounds. The run recorded 11 case-level
LLM cache hits and 5 embedding-cache hits. Dense retrieval took 240.06 seconds.

## What the rounds established

**Arabic.** The two subresearchers ran one and three searches respectively.
They found a plausible exact study title and related evidence, but the canonical
ledger did not establish the requested study identity across the full clue set.
The final ledger therefore contained no eligible answer-target support. The
host abstention was correct. Four structured payloads were rejected and safely
contained: two unsupported extraction quotations and two candidate-disposition
payloads that referenced fact IDs outside the allowed scope.

The remaining defect is a coordinator consistency gap. Its final narrative said
a tentative title might be possible while its structured answer target remained
missing and carried no support IDs. Finalization correctly trusted the canonical
structure. The next version should prevent a plan rationale, decision, or answer
proposal from disagreeing with the canonical requirement rows.

**Malayalam.** Each of the two subresearchers used three searches. The founding
period was supported, but the answer target, distance, alumni relationship, and
founder-birthplace relationship remained missing. Both workers returned zero
new canonically accepted facts. The retrieved observations were suggestive but
did not establish the required relationships, so abstention was correct. This
is evidence that the search plan needs improvement; it is not a reason to
weaken the grounding rules.

**Russian.** The initial evidence was enough to avoid a worker round. `F001` and
`F002` grounded the birthplace value. The audit explicitly classified both
identity and value support as conditional because several native clues remained
unmatched. The host therefore rendered `Tentative answer: Mbem, Cameroon` and
preserved the unresolved identity assumption. The proposal/audit/final labels
are consistent: the audited value is an answer, and the host downgrades its
presentation to tentative when material assumptions remain.

## V20 comparison

| Metric | V20 | V21 | Change |
| --- | ---: | ---: | ---: |
| Run status | Execution failed | Partial, completed | Terminal failure removed |
| Searches | 15 | 13 | -2 |
| Provider calls | 116 | 65 | -51 (-44.0%) |
| Model cost | $0.34048 | $0.20591 | -$0.13457 (-39.5%) |
| Arabic | Best-effort generated answer after research error | Typed abstention | Safer, more research completed |
| Malayalam | Terminal placeholder after provider error | Typed abstention | Total finalization restored |
| Russian | Tentative answer | Audited tentative answer | Same outcome with explicit grounding |

V21 is a clear operational improvement. The stricter ledger also removed
partial relationships that V20 could mention without canonical support. That is
an intended safety change, not evidence of lower retrieval quality by itself.

## Decision and next experiment

Retain the V21 canonical reducer, uncertainty handoffs, typed abstention, and
audited tentative-answer path. Do not scale this version to a broad paid run.

The smallest next experiment is V22 on the same three cases after one focused
repair: derive every coordinator decision and final proposal from the canonical
requirement state, and reject or normalize any narrative or proposed answer
that cannot compile to eligible answer-target support. Preserve prior partial
support across rounds. Replay the saved V21 artifacts offline first, then run
the same bounded live cases only if the replay proves that the repaired
coordinator cannot advertise a conclusion that its ledger does not support.
