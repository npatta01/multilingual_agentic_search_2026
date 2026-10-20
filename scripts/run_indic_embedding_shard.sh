#!/usr/bin/env bash
set -euo pipefail

preflight=false
if [[ ${1:-} == --preflight ]]; then
  preflight=true
  shift
fi
if [[ $# -ne 1 || ! $1 =~ ^000[0-6]$ ]]; then
  echo "usage: run_indic_embedding_shard.sh [--preflight] SHARD" >&2
  exit 64
fi

shard=$1
result_dir="/dstack/indic-embedding-result/shard-$shard"
passage_dir="artifacts/private/passages/shard-$shard"
passage_uri="hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/artifacts/mast-full-corpus-v1/passages/shard-$shard"
source_dir="artifacts/private/sources"
source_uri="hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/artifacts/mast-full-corpus-v1/sources/source-manifest.json"
embedding_dir="artifacts/private/embeddings/qwen_indic_v1/shard-$shard/tokens-2048"

if [[ $preflight == true ]]; then
  test "${HF_CLI_MODE:-}" = direct
  [[ ${MAST_EXPECTED_PASSAGE_HASH:-} =~ ^[0-9a-f]{64}$ ]]
  command -v hf >/dev/null
  command -v python >/dev/null
  command -v mast-retrieval >/dev/null
  python scripts/verify_issue6_passages.py --help >/dev/null
  python - "$shard" "$MAST_EXPECTED_PASSAGE_HASH" "$embedding_dir" <<'PY'
import json
import sys

print(json.dumps({
    "embedding_dir": sys.argv[3],
    "model": "qwen_indic_v1",
    "passage_hash": sys.argv[2],
    "shard": sys.argv[1],
    "status": "ok",
    "tokens": 2048,
}, sort_keys=True))
PY
  exit 0
fi

mkdir -p "$result_dir"
set +e
(
  set -euo pipefail
  test "${HF_CLI_MODE:-}" = direct
  mkdir -p "$passage_dir" "$source_dir"
  hf buckets sync "$passage_uri" "$passage_dir"
  hf buckets cp "$source_uri" "$source_dir/source-manifest.json"
  python scripts/verify_issue6_passages.py --shard "$shard" \
    --expected-manifest-hash "${MAST_EXPECTED_PASSAGE_HASH:?}" \
    | tee "$result_dir/passage-verification.json"
  mast-retrieval embed --config configs/pilot.toml --model qwen_indic_v1 \
    --tokens 2048 --shard "$shard" --device cuda --batch-size 256 \
    | tee "$result_dir/embed-output.txt"
  test -f "$embedding_dir/embedding-manifest.json"
  cp "$passage_dir/tokens-2048.manifest.json" "$result_dir/passage-manifest.json"
  cp "$embedding_dir/embedding-manifest.json" "$result_dir/embedding-manifest.json"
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
