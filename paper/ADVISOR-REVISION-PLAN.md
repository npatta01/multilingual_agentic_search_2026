# Paper clarity review

Objective: make the information easier to follow while preserving useful method
and evidence details. User requested multiple advisor passes.

- Pass 1: independent advice on coverage, hierarchy, visuals and cuts.
- Integrate recommendations only after checking against source evidence.
- Pass 2: review the revised content for usefulness, clarity and evidence loss.
- Final pass: build, verify claims and inspect rendered pages.

Panel: standard subscription-authenticated Sol, Astra, Claude and Gemini;
private sanitized packet, training-use permission disabled. Raw queries, answers
and traces excluded from advisor context. Full provider outputs remain private.
Reviewers are read-only. No submission, publication or push is authorized here.

Status: complete. Next action: final author review; no submission or push performed.

## Pass 1 decisions

Sol, Astra and Gemini returned advice; Claude's provider command failed.
Accepted: results before detailed methods; compact introduction; separate retrieval
contracts from agent/evidence boundaries; audit/reproducibility details in appendix;
retrieval-vs-official blocks and intervals together in the Indic table. Retained
concrete traces and paired language chart. Consolidated repetition rather than
removing scientific limits.

Rejected/modified: no additional architecture matrix duplicating the two figures;
no claim that the English address case exceeds its median (11 < 15.5); no deletion
of the historical compaction caveat, which concerns a distinct uncontrolled change.
The single original English query remains at the author's explicit request.

Second panel reviewed the revised source for evidence loss and remaining
clarity gaps. Primary-agent visual QA is separate; reviewers did not receive PDFs.

## Pass 2 and final verification

- Sol: no further redesign needed; corrected causal wording and explicit reader
  boundary. Implemented “also used more tools,” not “required more tools.”
- Astra: retained mechanisms; clarified metric denominators/bootstrap, base versus
  Indic embedding, concurrency, and partial-report terminology. Applied these fixes.
- Gemini: fixed the ambiguous “same question” heading and caption/figure label
  mismatch. Removed repeated support warning. Did not restore unused track macros:
  the language-tier and overlap facts already remain in the case and appendix.
- Claude: pass 1 command failed; pass 2 was interrupted by the primary agent after
  several minutes while it was the only pending lane. No Claude recommendation
  or approval is claimed, and no substitute provider was used.

Final primary-agent pass: rebuilt both PDFs, verified scores/trace aggregates/
intervals, reran matched-language analysis and exact query quotation check,
inspected all rendered pages, and checked the diff. No new body overflow or
unresolved references. The CEUR title-block warnings remain cosmetic.
Multilingual: 8 pages; Indic: 9. Extracted Multilingual word count fell from
3,719 to 3,239 (includes captions, appendix and references).

## Panel and data-use accounting

User requested multiple advisor passes without a named profile. Repository default
is extended-public; explicit runner profile was standard because the review packet
contains unpublished local material. Same focus and frozen packet for all lanes
within each pass. Pass 1 focus: information coverage, hierarchy and useful visuals.
Pass 2 focus: remaining material clarity gaps and evidence loss after revision.

| Lane/model | Authentication | Pass 1 | Pass 2 | Declared data use |
|---|---|---|---|---|
| GPT-6 Sol, xhigh | ChatGPT subscription | Answered | Answered | none |
| GPT-6 Astra, xhigh | ChatGPT subscription | Answered | Answered | none |
| Claude Opus alias, max | claude.ai Pro subscription | Failed | Interrupted | none |
| Gemini 3.8 Flash High | Antigravity account OAuth | Answered | Answered | none |

Gemini billing tier is not exposed by its CLI and remains unverified. API keys
were forbidden by the runner. Data class: private. Training-use permission: false
for every lane. No public/provider-reuse basis was used or needed. OpenCode lanes
were not invoked; their cleanup is not applicable. Private result files and frozen
packets were removed after synthesis. This record contains only sanitized findings.
