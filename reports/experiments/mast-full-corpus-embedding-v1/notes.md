# Full-corpus embedding run notes

## Local passage preconstruction

The unchanged canonical chunk command reproduced shard `0000` exactly: 63,228
passages and frozen manifest hash
`91eb860cf289942e347e96e8fe4328094bea63598d55c8da2b1d077e30d4e94c`.
It took 24:07 on one local CPU core and peaked at 2,345,652 KiB RSS.

Shards `0002`–`0006` were then constructed locally with at most four concurrent
shard processes. Each completed Parquet and metadata manifest was sealed with
`SHA256SUMS`, uploaded to the existing private Hugging Face Bucket prefix,
downloaded into a clean ignored directory, and independently revalidated.
Their passage counts were 70,078; 66,096; 71,649; 69,630; and 73,053. No model,
GPU, or LLM/provider call was made during this work.

Fan-out GPU workers now restore the corresponding sealed passage artifact and
require its frozen manifest hash before loading Qwen. They do not download the
corpus source or run passage construction.

## Prelaunch decision

Issue #6 materializes the six missing physical corpus shards and reuses the
accepted shard-0000 cache from Issue #8. Passage construction remains a
one-time per-shard operation. Query-time retrieval reads the stored passage
records and streams their stored vector batches; it does not split or embed the
corpus again.

The bounded sequence is:

1. Run a cheap bounded upload/teardown smoke. The CPU preview had no eligible
   offers, so this uses one compatible 48 GB GPU for at most 10 minutes (about
   $0.17 maximum).
2. Chunk shards 0000 and 0001, verify shard 0000 reproduces its frozen passage
   hash, embed only shard 0001, and upload both private passage artifacts.
3. Independently download and verify stage-1 artifacts. Continue only if the
   projected total remains under the global cap.
4. Launch five independent one-node dstack runs for shards 0002–0006. This
   permits placement across providers and regions; a single five-node preview
   had no eligible multi-node offer.
5. Restore all seven caches into a clean local layout, validate the global
   inventory, and repeat one streaming exact search with an already-used
   development query. Retain four relevant passages per returned document.

The stage-1 hard cap is $7.00. The full Issue #6 cap is $36.00, and the
five-run fan-out allows at most $1.00 per compatible 48 GB GPU-hour. The host watchdog sums
all named-run costs with prior Issue #6 spend and requests explicit teardown on
success, workload failure, malformed control-plane state, deadline, or cap.

No planner, reranker, judge, ANN index, retrieval-quality metric, or final
holdout query is part of this run.

The declined one-node previews showed 11 eligible offers. The two lowest were
distinct A40 regions at $0.44/hour, and an RTX A6000 offer was available at
$0.53/hour. The initial five-node configuration had no eligible allocation, so
the reviewed fan-out uses five independent one-node runs under the same global
watchdog.

## Results

The watchdog smoke completed successfully on run
`mast-issue6-watchdog-smoke-r1` for $0.0109. The independent watcher observed
`done`, requested explicit teardown, and the subsequent control-plane check
showed terminal state `done` with `all_jobs_done`. Both private HF files were
downloaded into a clean local directory and `sha256sum -c` passed.

Shard 0001 and the remaining fan-out are pending.

The first shard-0001 attempt (`mast-issue6-shard0001-r1`) failed before any
download or model load because the pinned image defaulted to `/bin/sh`, which
does not support `set -o pipefail`. It cost $0.0243 and was explicitly stopped.
All Issue #6 configs now declare the proven `/bin/bash -c` entrypoint and Bash
shell, and the configuration test requires both fields. A second cheap smoke is
required before retrying shard 0001.

The Bash-entrypoint regression smoke (`mast-issue6-watchdog-smoke-r2`) then
completed, uploaded its private checksum set, and was independently restored
and verified. It cost $0.0118. Cumulative Issue #6 spend before the shard-0001
retry is $0.0470.

The second shard attempt (`mast-issue6-shard0001-r2`) then failed before data
download or model load because the task configuration named
`/dstack/run/mast` as its working directory without explicitly transporting
the repository there. It cost $0.0258. Every Issue #6 task now maps the current
repository to that path with `if_exists: error`, and the config tests require
that mapping. Cumulative spend before the repository-transport regression
smoke is $0.0728.

The repository-transport regression smoke (`mast-issue6-watchdog-smoke-r3`)
completed successfully for $0.0114. Its dstack record contains a non-null
transported repository code hash, the worker found the required project files,
and the private checksum set restored cleanly. Cumulative spend before the
shard-0001 `r3` attempt is $0.0842.
