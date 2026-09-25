# V19 finalization without artificial size caps

## Decision

User requests no application input/output bottleneck at final answering; upstream
compaction is a separate concern. Remove default final64KB/audit32KB byte cuts.
Keep exact evidence/uncertainty and duplicate removal. Explicit bounded mode
remains a diagnostic test facility. Use Luna provider maximum128,000 output tokens
for final answering/audit; cap retries at that physical maximum. OpenRouter
public model metadata verified2026-09-18:1,050,000 context,128,000 output.
No silent truncation at provider context failure. Preserve high lead and medium
other reasoning, original native query first, source rejection/identity rules.

## Bounds

Retest development cases ar-684,ml-798,ru-10 against saved V17 failures. Serial,
up to40 searches/case with early stopping. Provider calls depend on documents and
bounded retries. Cache-aside remains enabled; changed final prompts/output options
miss old entries; exact research hits can reuse prior work. User-approved model
budget up to$2/question: aggregate$6. One RunPod GPU same pinned image/envelope,
max$1.60/hour and60min, no-capacity retry10min. No scaleup from this diagnostic.

## Persistence

Local outputs artifacts/private/runs/mast-multilingual-team-canary-v19.
Remote hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v19/output.
Frozen source/provenance under artifacts/private/v19-launch.
Complete only after downloaded hash verification, actual answers/uncertainty and
source evidence inspected, costs recorded, GPU release verified.

Status: implementation verified (975 passed,1 skipped); submitted once and provisioning. Source snapshot frozen. Next: monitor, download/hash-check, inspect answers, verify GPU release.

Retry status: V19 failed before model calls because the copied config used an
incorrect full-hash bundle folder. Actual folder uses16hash characters. Fixed
V20 URI and explicit manifest-driven download checks;980tests pass,1skip.
V20 submitted once with same limits; source snapshot and artifacts use v20-launch
and mast-multilingual-team-canary-v20. V19 cost$0.0513GPU,$0model;GPUreleased.


## Completed verification and next action

V20 completed all cases: Arabic typed abstention, Malayalam terminal placeholder,
Russian tentative answer with conditional identity audit. 15 total searches,
116 provider calls, $0.340484 model + $0.3147 GPU. Including failed V19 startup:
$0.706484. Verified 182 output hashes, 57 source hashes, original native initial
queries and V17 question identity. GPU fleet empty. Full offline suite before
launch: 980 passed, 1 skipped. Runtime stayed frozen throughout.

Confirmed live blocker: wire normalization derives support from ID-only facts,
while subsequent validation uses canonical uncertainty metadata (five versus one
eligible Arabic facts). Final Malayalam citations also referenced ineligible
ledger facts. Retain cap removal, do not scale; repair and replay these concrete
boundaries before another paid run. Detailed evidence in the V19/V20 report.
