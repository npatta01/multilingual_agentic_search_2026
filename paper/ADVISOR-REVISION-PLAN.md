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

## October 11: 18 annotated PDF comments

Scope: revise the existing two track notes; keep official scores unchanged.

- [x] Remove introductory development-answer aside and leaderboard recheck date;
  replace slot labels with system names and use “Organizer baseline.”
- [x] Redraw retrieval and agent diagrams with connected data flow; simplify
  index differences, original-query policy, support labels, and trajectory reuse.
- [x] Show all award-query constraints and separate search 1 from searches 2–11.
- [x] Recompute first-search failure categories from all selected private traces:
  3 Multilingual + 19 Indic affected rows (19 distinct runs), mapped to HTTP 429 capacity
  admission failures in serving/app.py. No empty-result or deadline error inferred.
- [x] Verify Welsh address: 90 successful responses, 90 distinct query strings,
  no search_failure events, 21 reads. Blocked read-or-dismiss calls excluded.
- [x] Recompute and chart all 15 Multilingual / 9 Indic language distributions,
  median/P90/max and pooled tail counts. No per-language correctness inferred.
- [x] Remove confounded historical compaction paragraph from manuscript; prior
  evidence remains in the repository records.
- [x] Independent read-only Sol advisor first pass: content hierarchy and concrete
  replacements. Follow-up pass reviews revised claims and figures.
- [x] Final rendered-page QA and evidence-check closeout: 8-page Multilingual
  and 9-page Indic PDFs; no body overflow or unresolved citations.

This follow-up uses a built-in Sol advisor, not a fresh external four-model panel.
The earlier panel record above remains the record of those separate passes.

Second follow-up advisor pass caught omitted search-cache hits and cross-track
double-counting of three failed runs. Both are corrected. Successful search
counts now include cache hits, exactly matching submission.py and rounded
official means (20.70 / 19.86). Updated Multilingual P90 is 50, maximum 100,
and 78 runs use at least 50 searches; Indic has 41 runs at 50+. Welsh exceeds
English in 25/50 matched cases (median paired difference 0.5). All changes
were checked from the private traces; only aggregate statistics were added.

## October 12: 22 readability annotations

Objective: simplify the working notes and make methods visible without losing
core retrieval, reader, agent, and context behavior.

- [x] Plain track titles; team NP identified; mean and maximum search counts.
- [x] Remove training aside, baseline-gain claim, redundant source-check caveat,
  run time, internal cache/counting prose, retry/capacity discussion, repeated
  attempt/reproducibility sections, and detailed AI-tool attribution from paper.
- [x] Retain these engineering facts in local validation/evidence records.
- [x] Interleave retrieval figure with short prose; add one-shot reader/fallback
  and compaction diagrams; redraw tool scope with all three researcher tools.
- [x] Simplify original-query sequence, Indic conclusion, and address comparison.
- [x] Analyze when final cited documents first appeared after median14: 73/366
  longer runs gained at least one final-cited source;214 already had all cited
  sources by14;79 ended without citations. No early-stop accuracy claim.
- [x] Close retry-policy investigation and final rendered-page verification.
  Client retries were already enabled; logical failures are not individual HTTP
  attempts. Eight/nine-page PDFs pass evidence checks and rendered inspection.

Read-only advisor follow-up verified retry layers and reviewed the new evidence
claim. The chart explicitly says “cited” rather than “used” to avoid claiming
that a citation changed or correctly supported the answer. No controlled
early-stop accuracy evaluation was run.

## Compact visual styles — October 12

Objective: retain explanatory visuals while giving them more character and
using less page space.

- [x] Render three comparable styles from the same method settings.
- [x] Apply editorial retrieval strips, a role map, and inline context strips.
- [x] Preserve labels, tool boundaries, thresholds, and measured evidence.
- [x] Compact the recorded trace and remove unnecessary forced page breaks.
- [x] Rebuild both PDFs; verify evidence and inspect rendered pages.

The methods use 36.6% less figure height; both notes are now eight pages.
The style comparison is local and reproducible through `draw_figures.py`.
Next action: author visual review of the compact treatment and alternatives.

## Section 4: search value and multilingual recovery — October 12

Objective: answer what searches after 14/40 contributed and how native-language
initial retrieval and later query reformulation worked.

- [x] Audit both tracks at thresholds 14 and 40: later calls, new final-cited
  sources, sources already found, and runs ending without citations.
- [x] Classify follow-up query language locally; retain uncertain labels.
- [x] Compare first-result and follow-up discovery of own final citations and
  matched English-run source anchors, with explicit evidence boundaries.
- [x] Rewrite Section 4 around these findings and retain concise examples.
- [x] Remove repetitive opening caveats, explain the reader fallback, and state
  observed query-language behavior in methods.
- [x] Rebuild, verify aggregates and rendered pages, and record limitations.

Outcome: both tracks show lower new-source yield past 40; native first
queries often miss English-cited anchors that follow-ups recover. Methods
state observed English use without claiming English-only follow-ups. All
new claims are descriptive; no stopped-answer accuracy benefit is claimed.
Both notes are nine pages and pass numerical/source/render checks.

Next evidence decision: a scored 14/40-search stopping comparison, with
provider calls and cost bounded before any new paid evaluation.

## October 14 readability/claim pass

Completed: numerical prose simplification, repetitive prose removal, selected
example scope clarified, finalizer-packet correction, descriptive titles, and
fresh offline trace/search audit. Evidence and remaining unknowns are recorded
in `CLAIM-AUDIT-2026-10-14.md`. No additional figure or paid experiment needed
for the current descriptive claims. Next scientific decision remains whether
to run a matched, scored stopping comparison; no stopping budget is validated.

## October 14 appendix trial

User-approved direction: preserve the paper, favor understanding, one awards
example across languages, with numerical detail in appendices. Original retained
at `5bbf8e0` and `codex/paper-before-appendix-2026-10-14`. Trial complete: main
account ends page 5, both full PDFs ten pages, all eight figures retained.
The intended 20-search limit and observed 120-search configuration are separated.
Useful Welsh late discovery remains, without a causal answer-benefit claim.
Next: author compares the appendix layout against the preserved draft.

## October 15 annotation revision

Objective: address the nine author comments with plain wording and concrete
Welsh/Hindi behavior from the existing awards traces. Keep both track notes
consistent through the shared body; preserve the current figures and layout.

- Verified exact source-language question repeats in follow-ups.
- Verified Hindi retrieved the reference at 27, read it at 51 with a visual-effects
  question, and ended without a verified five-film lineup. Welsh explored
  animation candidates before finding and reading the cinematography slate.
- Simplified the configuration-error, language-effect, citation, and median
  wording; removed the organizer-release and failed-request sentences.
- Completed: regenerated sanitized audit evidence, rebuilt both notes, inspected
  all rendered pages and the revised main-text page at full size, and passed
  the evidence verifier and whitespace check. Both PDFs remain nine pages.
  No new model calls or external writes. Next: author annotation review.

## October 15: give the Indic note its own evidence and narrative

Objective: retain the shared standalone architecture description, but make
Indic's main analysis about its three submissions and nine-language traces.
Move the embedding comparison into the main text. Use the Bengali awards run
and actual Indic Hindi/Kannada versions; remove Multilingual-only examples,
English-anchor recovery, and Welsh/Swahili claims from the Indic PDF. Retain
Indic-only source-discovery, later-search, and effort figures. Preserve the
Multilingual note and the prior annotation edits.

Completed: regenerated selected-trace evidence and three Indic-only figures,
updated checks to verify the rendered track scope, built both PDFs, and inspected
every page. Indic is eight pages; Multilingual is nine. Each has eight figures.
The Bengali/Hindi/Kannada examples resolve to distinct selected Indic trajectories,
not their Multilingual counterparts. Next: author annotation review. No model
calls or external publication.

## October 16: bounded clarity pass after Astra and Opus review

User approved a small clarity pass after saving checkpoint `7969c90`. Keep
structure, eight figures per note, official scores, and distinct track evidence.
Apply checked reporting fixes: search limit in methods; explicit reread labels;
remove pooled fallback percentage; define local recall labels/averaging; specify
one-shot-only embedding swap and qualify its table label; explain separate Hindi
executions; update the complete AI-use disclosure from documented review records.
Retain uncertainty without repeating the stopping-budget caveat in conclusions.

Completed: regenerated only the changed figure assets, rebuilt both PDFs,
passed the evidence verifier and whitespace check, and inspected all 17 rendered
pages, including the revised Indic analysis at full size. Indic remains eight
pages and Multilingual nine, with eight figures each. No new body overflows;
the pre-existing CEUR title-block warnings remain. Checkpoint `7969c90` is
preserved. The author reviewed the before/after comparison and authorized a
commit and PR on October 16. No new experiments or provider calls; venue
submission remains separate.

## October 16: replace awkward wording before submission

Objective: replace abstract shorthand about comparing complete systems with
a concrete explanation of the differences, and simplify similarly awkward
prose in both notes. Preserve the numerical results, evidence boundaries,
figures, and track-specific examples.

Completed: rebuilt both PDFs, passed the evidence verifier and whitespace
check, and inspected all 17 rendered pages plus the revised abstract at full
size. Indic remains eight pages and Multilingual nine, with eight figures
each. Numerical results and figure assets are unchanged; only the existing
CEUR title-block overflow warnings remain. The author requested a PR for these
edits on October 16. The PR workflow includes refreshing issue #42 with the
new revision, abstract wording, and exact PDF hashes. Previous local upload
copies are preserved; no CMT submission is performed by this wording revision.
