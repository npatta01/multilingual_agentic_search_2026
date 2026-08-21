#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^000[1-6]$ ]]; then
  echo "usage: run_issue6_embedding_shard.sh SHARD" >&2
  exit 64
fi
shard=$1
result_dir="/dstack/issue6-result/shard-$shard"
mkdir -p "$result_dir"

set +e
(
  set -euo pipefail
  test "${HF_CLI_MODE:-}" = direct
  python scripts/prepare_issue6_shards.py --shard "$shard"
  mast-retrieval chunk --config configs/pilot.toml --shard "$shard" --tokens 2048
  mast-retrieval embed --config configs/pilot.toml --model qwen3_8b \
    --tokens 2048 --shard "$shard" --device cuda --batch-size 256 \
    | tee "$result_dir/embed-output.txt"
  embedding_dir="artifacts/private/embeddings/qwen3_8b/shard-$shard/tokens-2048"
  passage_dir="artifacts/private/passages/shard-$shard"
  test -f "$embedding_dir/embedding-manifest.json"
  cp "$passage_dir/tokens-2048.manifest.json" "$result_dir/passage-manifest.json"
  cp "$embedding_dir/embedding-manifest.json" "$result_dir/embedding-manifest.json"
  hf buckets sync "$passage_dir" \
    "hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/artifacts/mast-full-corpus-v1/passages/shard-$shard"
)
workload_rc=$?
set -e

if [[ -d $result_dir ]]; then
  (
    cd "$result_dir"
    find . -type f ! -name SHA256SUMS -print0 | sort -z \
      | xargs -0 sha256sum > SHA256SUMS
  )
fi
set +e
hf buckets sync "$result_dir" \
  "hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/$DSTACK_RUN_NAME/shard-$shard"
sync_rc=$?
set -e
if (( workload_rc != 0 )); then
  exit "$workload_rc"
fi
exit "$sync_rc"
