# V21 canonical evidence state — Task 4 offline release gate

Date: 2026-09-19
Decision: **DONE — retain V21 and permit a separately authorized bounded paid
canary; do not launch one from this gate.**

This report records the final offline replay for the V21 canonical evidence
state repair. It is structural evidence only and makes no multilingual
accuracy claim.

**Hypothesis.** With the pinned V20 envelopes and host-owned scopes, V21 should
locally normalize all 29 safe annotations, reject all 4 unsupported quotations
and both invalid citations, and produce coordinator support identical to a
second canonical reducer replay for all 6 coordinator cases.

## Inputs and artifact discovery

The saved V20 directory was present at
`artifacts/private/runs/mast-multilingual-team-canary-v20`. The discovered
layout was `cases/<qid>/structured-failures/*.json`, with 7 envelopes for
`ar-684` and 34 for `ml-798`, for 41 total. The pinned checksum manifest was
`artifacts/private/runs/mast-multilingual-team-canary-v20/SHA256SUMS`; the
associated run configuration was
`configs/dstack/multilingual-team-canary-v20.dstack.yml`. The checked-out base
revision was `5da27837571940c771736427d67999c88677bcc2`.

Only aggregate counts and sanitized structural fixtures are committed. The
test reads private payloads at runtime when present; no raw question,
document, provider response, answer, or trace was copied into Git.

## Replay results

| Failure category | Count | Result |
| --- | ---: | --- |
| `candidate_direct_has_assumptions` | 29 | All normalize locally; assumptions preserve the observation and downgrade the candidate basis to `inferred`. |
| `extraction_quote_not_supported` | 4 | All remain rejected by production quote validation. |
| `candidate_support_judgment_required` | 6 | All coordinator payloads normalize through the production canonical transition; a second reducer replay matches every advertised support set. |
| Final citations outside eligible ledger | 2 | Both remain rejected by production final answer validation. |
| **Total** | **41** | No provider, OpenRouter, network, or GPU call. |

The committed structural fixtures cover Arabic five-versus-one canonical
support, Malayalam zero canonical support, host-derived final citation, and
Russian conditional-value finalization. The Russian case remains a typed
`tentative_answer` with its identity assumption retained.

## Verification

The required replay test was written before replay-specific work and initially
failed 3 tests / passed 2. Fix-round regressions then exposed three incomplete
test-harness boundaries: production handle-map delegation, host-owned
extraction requirements, and packet scope construction (`3 failed, 7 passed`).
After correcting those boundaries to call production helpers and fail closed,
the focused replay passed `10 tests in 0.22s`.

The final focused gate, after the final audit-outage repair, passed:

```text
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider \
  tests/test_v21_canonical_evidence_state.py \
  tests/test_v21_local_normalization.py \
  tests/test_v21_total_finalization.py \
  tests/test_v21_v20_boundary_replay.py
69 passed, 6 warnings
```

The final full offline suite, including the final audit-outage regressions,
passed:

```text
PYTHONPATH=src:. .venv/bin/pytest -q -p no:cacheprovider
1054 passed, 1 skipped, 54 warnings
```

The V20 checksum manifest was verified before replay with
`sha256sum -c SHA256SUMS` from the pinned artifact directory; exit code was 0.
The replay test performs the same verification when private artifacts are
present. Compile and diff checks passed. The exact repository-wide Ruff
command, run with `--no-cache`, reports `All checks passed!`; this required
only the two authorized line wraps at
`tests/test_v9_question_contract.py:118` and
`tests/test_v9_worker_context.py:45`.

## Cost and release boundary

Incremental cost was **$0.00** with **0 provider calls** and **0 GPU calls**.
The offline gate permits a separate saved-evidence reconciliation test under
fresh authorization and the design's one-reconciliation, one-final-call, and
one-audit bounds. It does not launch or authorize that paid test. V21 is ready
for that bounded paid canary as a separate decision; no canary was launched.
