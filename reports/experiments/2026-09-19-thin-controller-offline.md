# Thin multi-agent controller offline gate

Status: implemented and verified offline; no paid calls, provider calls, or
GPU run.

## Decision

Keep the thin controller as an offline experimental arm while V21 remains
frozen. The controller preserves the native round-zero query, delegates
focused assignments in repeated waves, isolates long-document reads behind the
reader backend, and finalizes with the best evidence available at the search
ceiling or after an interruption.

The committed projection is metadata-only. It records case hashes, assignment
IDs, quote IDs, document IDs, counts, stop reason, and final citation IDs. It
does not record the question, queries, passage/document text, report prose,
provider responses, transcript text, or answer text.

## Verification

The focused offline gate and static checks are recorded in the Task 4 SDD
report at `.superpowers/sdd/2026-09-19-thin-multi-agent-controller/task-4-report.md`.
The full suite was attempted once; any environment-only failures are listed
there by exact test name. These checks establish controller/projection
structure only. They are not a retrieval-quality result and do not authorize a
live run.

References: [thin controller spec](../../docs/superpowers/specs/2026-09-19-thin-multi-agent-controller-design.md), [implementation plan](../../docs/superpowers/plans/2026-09-19-thin-multi-agent-controller.md), and [focused controller tests](../../tests/test_thin_controller.py).
