# Multilingual team canary v6 — completed 2026-09-16

## Outcome and decision

The authorized German/Hindi run completed with the40-search ceiling and corrected code. Both cases produced cited answers classified supported by the internal evidence ledger. Both finalized after their initial native-language retrieval; no subresearchers were dispatched. Retain the runtime and early-finalization validation, but do not claim live multi-round recovery or answer accuracy established. The next representative canary should select cases with verified unresolved initial evidence, without forcing unnecessary searches on these solved/claimed-supported cases.

| Case | Searches | Workers | Lead assessments | Provider calls | Cache hits | Model cost | Internal status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| de-58 | 1 | 0 | 1 | 2 | 2 | $0.00126015 | supported |
| hi-354 | 1 | 0 | 1 | 2 | 2 | $0.00148105 | supported |

German output has one fact citation; Hindi has four. Neither case records a reader/lead error or stop reason. These are structural/internal support results, not organizer-judge or gold-label accuracy. No worker dispatch means the packet-only worker path and beyond-four-worker/40-search continuation remain locally tested, not live-tested.

## Live gate and correction

User explicitly authorized the questions/evidence transfer to OpenRouter routed only to OpenAI Luna and the stated model/GPU bounds. The first saved-reader preflight made four HTTP200 calls but the lead omitted the required literal answer-target ID each time. The prompt described the role but did not explicitly state the identifier. Added literal-ID wording and required_requirement_ids to the input contract while preserving strict validation. Affected local tests:31 passed; Ruff passed. The corrected two-case lead gate used two calls and both validated immediately, with cache publication.

No GPU was rented until that gate passed. Preflight spend was $0.005546 + $0.0010364 = $0.0065824. Both remote initial readers and lead bootstraps subsequently hit cache. Query embeddings also hit cache twice, with zero embedding misses.

## Execution and bounds

Run: mast-multilingual-team-canary-v6. One submission only. RunPod RTX A6000,48GB, on-demand, quoted$0.53/hour, configured ceiling$1/hour and60minutes. Model cap$0.65 remote plus$0.08 preflight, unchanged during execution. Native initial query, dense-only retrieval, serial workers,3searches/worker,40total/case, up to39assignments sharing that budget. Full value-based stopping and parallel/hybrid behavior remain out of scope.

Pinned image: ghcr.io/npatta01/mast-retrieval-gpu@sha256:bdc13568a66a67c9bb6d75729e4857de7b843faf16a9bbcdad748942609fa9cf. GPU gate passed: Python3.12, PyTorch2.10.0+cu128, CUDA12.8, transformers5.15.1, tensor operation on CUDA; device capability8.6, driver580.159.03. Retrieval bundle restored9,860,536,320bytes across7shards; input hashes verified.53source/config files matched the local final source manifest.

GPU/dstack cost: $0.1169. Remote model cost: $0.0027412. Total this attempt including preflight: **$0.1262236**. This excludes historical runs. Run state done/all_jobs_done; shared gpu-marketplace fleet had no instances at final check. No duplicate run or GPU remains from this attempt.

## Artifacts and verification

Remote: hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-multilingual-team-canary-v6/output

Local ignored copy: artifacts/private/runs/mast-multilingual-team-canary-v6/

workload_rc=0, sync_rc=0, verification_rc=0. Downloaded all21 manifested output files and verified SHA256SUMS. No plaintext questions, evidence, model responses or answers copied into this report. Full traces and answers remain in the ignored local and configured bucket artifacts.

Before live execution, integrated local suite passed310 tests; targeted post-prompt checks passed31. The earlier three consequential scan bugs plus known returned-latency accounting were fixed. Live evidence here validates only the paths actually exercised. No organizer submission or public publication occurred.
