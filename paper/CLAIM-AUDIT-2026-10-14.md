# Readability and claim audit — October 14, 2026

Scope: both active papers under `paper/`. This is a source and trace audit,
not a new benchmark evaluation or proof that every generated answer is correct.
No provider inference, paid infrastructure, or new answer generation was used.

## Changes

- Kept the address and awards examples because they explain different behavior:
  finding versus reading a source, and following an earlier clue to a new source.
  Both are explicitly Multilingual examples of the shared architecture, including
  in the Indic note. No extra anecdote or figure was added.
- Shortened numerical narration and repeated explanations. Exact language-audit
  counts and extraction outcomes are retained in the appendix; charts retain
  the detailed search distributions. The main text states the result and limit.
- Removed the direct English-versus-other-language retrieval-rate comparison
  from the main text. English citations select the reference documents, so that
  contrast cannot isolate language effects.
- Corrected the finalizer description. It receives a research packet containing
  the lead brief and collected researcher findings, not the brief alone.
- Replaced the titles with descriptive titles without team or track names,
  following the organizer's current rule. Added a short no-task-training statement.
- Kept the lack of stopped-run evaluation, official language-level judgments,
  and fully checked example answers explicit. Shortened the Indic embedding
  discussion without changing its table or uncertainty intervals.

## Claim-to-evidence checks

| Claim | Evidence and conclusion |
|---|---|
| Official EM, recall, and search means | `evidence/official-leaderboard-2026-10-10.json`, result tables, track macros, retained selected-run metrics. Values reconcile. The organizer spreadsheet was also re-read October 14 during the preceding results check. Aggregate scores do not identify individual correct answers. |
| Search counts after 14 and 40 | Fresh `analyze_search_progress.py` replay from frozen selected traces; `evidence/search-progress.json`; independent frequency reconciliation in `verify_evidence.py`. Counts agree. Final-cited document discovery is retrospective, not marginal answer gain. |
| Multilingual reference discovery | Same fresh replay: 656 returned initial result sets, 168 initial hits, 476 follow-up hits, 12 never found. English citations define references, not gold relevance. Two initial failures are excluded. |
| Most reference recovery occurs early | 476−40=436 by search 14; 476−5=471 by search 40. Explicit verifier checks added. This does not prove later calls were unnecessary. |
| Follow-ups mostly classified English | Frozen 18-language detector settings, private content-hash label cache, fresh replay. 68.1% English and 30.0% ambiguous across all eligible follow-ups; 77.9% English among discovery queries. No manual language-label accuracy evaluation. No translation-effect claim. |
| Selected address paths | Fresh `audit_traces.py` replay; `evidence/trace-audit-2026-10-10.json`; English/Welsh/Swahili tool counts, exported outcomes, and retrieved/read distinction agree. Naming a street is not independently scored correctness. |
| Awards sequence | Fresh trace replay verifies 20 searches, 22 reads, three reports, and first final-cited source at search 17. The Academy's 2012 record was re-read October 14 and confirms the cinematography winner and nominees. This confirms the category/year, not every clue. |
| Reader fallback | Baseline metrics and manifest: 114 no-fact and 181 invalid-output cases; 295/1,050=28.1%; all had 50 retrieved passages. Extraction fallback is not a retrieval error. |
| Finalizer input | `src/mast_retrieval/deep_research/runner.py`, `_fallback_packet`, `_build_lead_packet`, `_finalize`: packet includes research brief and findings. Corrected figure and caption; no search/read tools exposed to finalizer. |
| Model-call means | Full-run metrics: 70,107/750=93.476 and 41,035/450=91.1889. Rounded means 93.48 and 91.19; these are all-role LLM calls, not searches. |
| Reading windows | Reader code multiplies configured 48,000/2,048 token estimates by four characters per token. These are approximate document-reading windows, separate from index passages; not exact tokenizer lengths or model context limits. |
| Parallel research/context settings | `configs/browsecomp-deep-agent.yaml` and selected-trace audit: two researchers, 160k history threshold/16 messages, 100k tool threshold/four results. Separate researcher conversations and lead context behavior are retained. |
| Indic embedding comparison | `retrieval-comparison.json` and `scripts/compare_indic_retrieval.py`: 450 queries, 50 question clusters, 1,000 bootstrap replicates, both recall intervals include zero; mean top-100 overlap 97.83%. Official EM difference is descriptive, without a significance estimate. Unresolved organizer embedding label remains disclosed. |

Public fact sources checked October 14:
- https://www.oscars.org/oscars/ceremonies/2012
- https://huggingface.co/LingoIITGN/qwen-indic-v1

## Claims deliberately not made

The papers do not establish that English reformulation caused recovery, that
all uncited answers are wrong, that extra searches without new citations were
wasted, that a 14/40 cap preserves accuracy, or that repeated search alone caused
the system score difference. Cross-track agreement is not independent replication.
The awards example does not validate all its input clues. Official language/tier
accuracy is unavailable in the released results checked so far.

## Verification

Fresh local replays: `python paper/audit_traces.py` and
`python paper/analyze_search_progress.py`. Aggregate outputs unchanged.
Both LuaLaTeX builds and `python paper/verify_evidence.py` pass. Both PDFs are
nine pages. Rendered pages inspected, including titles, figure labels, captions,
example transitions, and appendix. Existing CEUR title-block warnings remain;
no new body overflow or unresolved reference was found.

Next evidence-bearing experiment: a matched, scored early-stopping comparison
using only state available at each cutoff. This was not run or authorized as a
paid experiment by this editorial task.

## Appendix-trial addendum

Author clarification: intended global limit was 20 searches. Fresh audit of all
1,200 selected metadata records finds a configured global ceiling of 120. The
trial states that mismatch; it does not infer a particular control-flow bug.
`evidence/awards-language-comparison.json` records four selected matched versions:
English 17/20, Swahili 5/14, Welsh 54/55, Hindi 27/79 (first reference discovery /
total successful searches). All read the English-cited reference document; Hindi
does not cite it and exports an inability answer. Hindi's first reading gives
two findings from other categories. Final outputs match the frozen exports.
A late cited document is not proof of improvement over a hypothetical stopped run.
The full trial PDFs are ten pages; prior nine-page versions remain at `5bbf8e0`.

## Execution-table removal

The 93.48 value was independently recounted from selected traces: 70,107
completed model events with distinct run IDs / 750 questions = 93.476. It is
correct as a mean of recorded completed LLM calls. The table and long execution
audit section were removed as low-value paper content; evidence remains in
`evidence/model-call-audit-2026-10-14.json` and the original run metrics.
The paper now keeps only the local analysis definitions needed by its figures.
