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
require its frozen manifest hash before loading Qwen. They restore one small
validated source-provenance manifest but do not download corpus documents or
run passage construction.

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

Shard 0001 passed. The remaining five-shard fan-out is pending.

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

The `r3` attempt then reached the 10-hour task limit after durably publishing
286 of 291 vector batches. It cost $5.3326; no completed batch was recomputed.
A short resume was prepared by reconstructing shard 0001 locally, reproducing
the exact 74,349-passage manifest hash, sealing it, and clean-restoring it from
the private bucket. The local chunk took 20:55.92 and peaked at 2,818,883,584
bytes RSS.

The first short resume (`r4`) never obtained a usable RunPod host and ended with
`waiting_instance_limit_exceeded` for $0.1494. An EU-SE-1 retry (`r5`) then
verified the passage artifact but failed before model load because the embed
CLI also requires the validated corpus source manifest for cache provenance.
It cost $0.0117. A canonical seven-shard provenance manifest was generated from
the already validated local corpus, uploaded privately, clean-restored, and
checksum-matched at
`714f0b94c88235edd66323193df6b3e2ae70bd3431a1fc71bb0d88af2b7c0861`.

The corrected EU-SE-1 A40 run (`mast-issue6-shard0001-r6`) restored the 286
batches before loading Qwen, inferred only the final five, wrote the completion
marker last, and uploaded checksummed result evidence. It completed for
$0.1617. Cumulative Issue #6 spend is $5.7396, below the $7 stage cap. A cold-L1
repeat restored all 291 batches with `cache=hit` and no model load. A CPU
integrity probe then streamed all 291 batches twice with four passages allowed
per document; both passes produced ranking hash
`6fe4a273e6efa9a9b19d7588e45057326f7b442c3b34393d3f5cb2df7b8445d4`
without concatenating the vector matrix. This passes the stage-1 gate. The
probe is an index-integrity check, not a retrieval-quality evaluation or the
final development-query full-index check.

The first five-shard fan-out started five independent GPUs and every worker
restored and verified its sealed passages before loading Qwen. A single empty
`dstack ps` response then caused the original watchdog to classify the control
plane as malformed and explicitly terminate all five healthy workers. This was
not a workload, cache, GPU, or cost-cap failure. The attempt cost $3.3015,
bringing cumulative Issue #6 spend to $9.0411. The private HF cache retained
233 completed vector batches: 49, 47, 45, 46, and 46 for shards 0002 through
0006 respectively.

The watchdog now tolerates two consecutive malformed or missing-run polls,
resets the counter after any valid poll, and stops on the third. At the frozen
30-second polling interval this bounds unobserved control-plane time to 90
seconds. Targeted tests cover recovery, counter reset, and the three-strike
failure boundary. The `r2` fan-out resumes the same cache identities and does
not recompute those 233 batches.

The five `r2` resumes all reached `done` with `all_jobs_done`. Their costs were
$3.0129, $2.7721, $3.2302, $4.2975, and $3.7789 for shards 0002 through 0006.
Every run uploaded checksummed sanitized evidence, and a clean download passed
`sha256sum -c`. The $5.7396 stage total already includes all three watchdog
smokes plus every shard-0001 attempt. Adding the $3.3015 terminated fan-out and
the $17.0916 completed fan-out, Issue #6 used 50.1226 billed GPU-hours and cost
$26.1327, below the $36 cap. The host watchdog stopped polling after 341
records at a reconciled issue cost of $17.6529 because its controller session
ended; it did not stop a worker. Final status and the three cost components
were independently reconciled from the named dstack runs.
Every named GPU resource is terminal. This monitoring gap is retained as an
experiment limitation rather than silently represented as continuous coverage.

## Full-index verification

A clean ignored consumer layout downloaded all seven sealed passage artifacts
and restored all seven embedding identities from the private HF cache. All
seven embed commands returned `cache=hit` before model loading. Passage
`SHA256SUMS` verification passed, and the source-provenance manifest reproduced
hash `714f0b94c88235edd66323193df6b3e2ae70bd3431a1fc71bb0d88af2b7c0861`.
The typed global inventory then validated 100,195 globally unique documents,
488,083 globally unique passages, 1,909 complete vector batches, compatible
model/cache provenance, passage-to-vector row equality, vector checksums, and
unit normalization. It produced sanitized manifest hash
`fbd974b5a6a8f327e565632d91917c977cda357731ced1f3caddc789998a3bb2`.

The final exact-search smoke used the digest-pinned local ROCm PyTorch image on
the Framework host. It selected one English query from the frozen development
split; the 20-query holdout remained unopened, and no plaintext query was
serialized or printed. The first local wrapper attempt embedded the query but
failed before search because its container mount did not preserve host-absolute
inventory paths. The corrected run embedded the query once more, checkpointed
the private vector, and streamed all 1,909 batches twice. Both passes produced
ranking hash
`34027536625424fb621afb122ee8f0342dd506b1ac3b7b8644e782004a315c5f`,
with four passages retained per document, no concatenated vector matrix, and
no corpus inference or rechunking. Search times were 9.8463 and 7.8267 seconds;
peak process RSS was 31,270,367,232 bytes, including the resident query model.
Search-only RSS was not isolated; the bounded-memory evidence is that the loop
held one vector batch at a time (at most 256 rows / 4,194,304 vector bytes) and
never concatenated the corpus matrix. The failed mount-path attempt did not
cache its successfully computed query vector, so the corrected attempt embedded
it again; the corrected run then checkpointed the private vector for reuse.

The sanitized global manifest, result, run summary, and checksum file are in
the private HF experiment
`multilingual_agentic_search_2026/experiments/mast-issue6-full-index-r1`.
A clean remote download passed every recorded checksum. Issue #6 therefore
passes its full-index and clean-consumer gates and unblocks the bounded Issue #7
reranking experiment. This remains an integrity/determinism result, not a
retrieval-quality evaluation.
