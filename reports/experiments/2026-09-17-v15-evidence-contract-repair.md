# V15 evidence contract repair (active, unmerged)

## Decision

Retain the generic handoff repair and bounded final grounding audit for the next
end-to-end experiment. Use **Luna medium reasoning for the small final audit**;
low reasoning missed an identity constraint in the saved-context probe. This is
boundary verification, not a benchmark accuracy result or a completed new GPU run.

## Problem and changes

V14 could discard valid quoted observations because assignment annotations were
invalid, then terminate research when direct-plus-assumptions judgments failed
validation. Candidate-level citation validity also allowed a proposed answer
value that its quotes did not establish.

- Shared candidate normalization preserves conditional inference and assumptions.
  Invalid premise references quarantine the whole judgment; source observations
  remain available. Invalid assignment links are cleared rather than treating
  unrelated facts as support. Quote/provenance checks remain strict.
- Exact identical coordinator rows collapse with an audit. Conflicting rows remain
  invalid. Exhausted local worker protocol failures can return retained evidence
  to a subsequent bounded lead turn. Transport/authentication/provenance/global
  budget failures remain terminal.
- Final proposals contain a value, cited premises, basis, derivation and separate
  assumptions. A bounded Luna audit checks value support and candidate identity
  against exact source quotes plus the native question. The audit can downgrade
  but cannot rewrite the answer or ledger.
- Omitted context remains explicit across compaction; it cannot silently become
  complete support. On audit outage, directly witnessed values remain tentative;
  unreviewed generated transformations produce explicit insufficiency.
- Finalization reserves both proposal and audit attempts. Updated schemas/prompts
  participate in cache identity and frozen-run provenance. Final wording is
  value-only; host code renders qualification.

Astra reviewed the design and final implementation read-only. Two initial final
boundary findings (lost upstream omissions and conflicting prompts) were repaired
and re-reviewed. The completed worker handoff review found no critical regression.

## Verification

- Full suite: **926 passed, 1 skipped**, 51 expected recovery-path warnings.
- Strict provider schema audit: **10 types passed**.
- Ruff on changed production code and affected fixtures: passed. `git diff --check`:
  passed.
- Actual two-worker integration exercises first-worker exhausted reflection,
  another lead delegation, a second worker and finalization, within global limits.
- Tests cover unavailable audits, unsupported proposed values, conditional
  identity, translation/inference, missing compacted evidence, and typed cache
  replay without provider calls.

## Worker checkpoint replay

Six verbatim captured v14 reflection/packet failures replayed. All six normalized
without the prior direct-plus-assumptions failure. Five passed strict validation;
one remained safely rejected because its accepted candidate facts lacked explicit
support judgments. The captured fallback for that packet passed. This rejection
is retained rather than manufacturing support.

Across exact and reconstructed AR/ML handoffs, 63 candidate rows were exercised:
23 direct-plus-assumptions rows normalized, 25 inferred assumption rows retained,
and 11 persisted typed serialization roundtrips validated. These persisted
roundtrips are not claims that production caches fallback responses. Two
reconstructed extraction controls retained quote-anchored observations after
clearing invalid scope links; both forged-quote controls were rejected. Detailed
source/reconstruction provenance: `artifacts/private/v15-repair/worker-replay/`.
Provider/external calls: zero.

## Live saved-evidence probes

Inputs: checksum-verified v14 AR/RU saved native questions and evidence, plus three
synthetic positive controls. No new retrieval, embedding or GPU calls. Cache-aside
uses the configured private Hugging Face bucket and ignored local cache. Five
logical calls per setting; one provider attempt each. Aggregate cap: $0.15.

| Probe | Medium | Low |
|---|---|---|
| Captured unsupported title | Unsupported value | Unsupported value |
| Captured ambiguous identity role | Conditional identity | Incorrectly unqualified |
| Quoted title control | Supported | Supported |
| Faithful translation control | Supported | Supported |
| Grounded inference control | Supported | Supported |

Medium cost: $0.0036285. Low cost: $0.0027187. **Total: $0.0063472**.
The medium calls replayed with five valid cache hits, zero provider calls and
zero additional cost. Exact production audit integration then replayed all five
saved medium responses offline and revalidated their typed cache hits: unsupported
title became insufficiency, role uncertainty stayed qualified, positive controls
remained answers. That offline integration used the final medium setting.

Private evidence: `artifacts/private/v15-repair/{final-suite.txt,live-audit/,
live-audit-low/,production-recorded-replay/}`. The live summaries pin runtime
hashes and the v14 source checksum manifest; final runtime hashes are recorded
in `verification.json`. An additional live production replay was rejected by
automatic approval review as sensitive egress despite standing authorization;
no data was sent by that rejected action. The offline recorded-response
integration completed instead.

## Limits and next experiment

A second Luna judgment is correlated, not an oracle. Existing assumptions remain
conservatively sticky; global compaction can qualify an answer even when removed
evidence was unrelated. Repaired fallbacks remain uncached and can cost repeated
attempts. Medium's success on these five probes does not establish general
accuracy. No full retrieval-to-answer v15 GPU run has been performed.

Next: bounded multilingual end-to-end run with the retained medium audit, report
answer correctness separately from protocol validity and costs, and inspect
whether another lead round uses salvaged observations effectively.
