# Paper validation — October 10, 2026

Objective: improve PR #40 against current main, preserve shared method and track-specific results, verify claims and render both notes.

Inputs: PR head 9c3d7c7; origin/main c67b78f. Integrated locally on codex/mast-paper-validation. Earlier untracked papers/ and ledger edits preserved.

Current phase: source audit and revision.

Confirmed corrections needed:
- Architecture: researcher receives reader findings, then reports to lead; stop also includes budget boundaries; up to two focused researchers.
- Different candidate depths/models/read units prevent attributing score gains to repeated search alone.
- Search turns are not dollar cost; support flags do not estimate error prevalence or language calibration.
- Diagnostic five-case table lacks attributable source for the claimed exact ranks; remove unsupported numbers.
- Selection/reuse means cross-track differences are not an unbiased rerun reliability estimate.
- Baseline and agentic serving artifacts differ; Indic variant uses a separate embedding index.
- Provider aliases and missing worker digests prevent full replay claims.
- Official snapshot needs a citation and reproducible result chart.

Next: revise, generate deterministic figures, compile, inspect every page, verify score/manifest checks.

## Completed verification

- Official Google Sheet re-read October 10 (both full-coverage tables); NP slots, EM, recall, turns and ranks agree with the saved snapshot. Tables retain the organizer values.
- `python paper/verify_evidence.py` passes: all NP table numbers, headline deltas/ranks, trace mean search counts, coverage, supported counts by language, overlap identities, recorded reuse totals, PDF page bounds and resolved references.
- Architecture checked against baseline notes, `configs/serverless/browsecomp-plus.toml`, final config, host first-query/read-or-dismiss code, and paper-evidence context boundaries.
- Removed five-case exact ranks and the 37/54 rerun statistic: no reproducible supporting derivation was present in the branch/evidence pack. Kept supported qualitative observations and documented selection bias.
- Corrected BrowseComp author Amelia Glaese from primary arXiv metadata. BrowseComp-Plus publication metadata and Qwen report authors match their primary pages. FIRE dates/place match the official conference site.
- Both LuaLaTeX builds succeed at seven pages with resolved citations/references. All fourteen pages visually inspected; chart label overlap corrected and relevant pages rechecked. Remaining class title-block overfull warnings have no visible clipping; no body overflows.
- Figure sources now reproduce referenced PDF assets; no raw benchmark text or answer content added.

## Remaining limits and next action

The audit validates the draft against retained evidence, not a rerun of the benchmark.
The complete private trace release was not restored/recomputed. Its engineering
aggregates retain the original recorded provenance limitations. Per-language
organizer correctness labels are unavailable in the released sheet. Indic slot 2's
embedding-label discrepancy remains open. Confirm author/affiliation, registration,
and AI declaration before submission; this revision does not claim author sign-off.

Changes are local; PR #40 and CMT have not been updated remotely. The pre-existing
ledger edit and older `papers/` drafts remain outside this paper revision.
