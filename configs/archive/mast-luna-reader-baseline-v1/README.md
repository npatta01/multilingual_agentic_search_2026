# Luna reader baseline V1 archived configs

These 24 research configs and 24 dstack task configs record the exact partition,
remainder, and tail jobs used to complete the September 15, 2026 baseline.
They are historical experiment inputs rather than active templates.

The archived dstack files keep valid repo-relative mounts and can reproduce a
specific historical shard when invoked from their current paths. New baseline
runs should use `configs/research/luna-baseline-full.toml`; bounded checks should
use `configs/research/luna-baseline-canary.toml` and its active dstack task.

Do not delete these files while the V1 experiment report cites their frozen run
lineage.
