#!/usr/bin/env bash
set -euo pipefail

run_id="mast-research-runner-english-smoke-v1"
qid="en-58"
config_path="configs/research/english-smoke-en58.toml"
input_dir="artifacts/private/research-input"
run_dir="artifacts/private/runs/$run_id"
verify_dir="/tmp/$run_id-verify"
bucket_root="hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026"
input_uri="$bucket_root/experiments/$run_id/input"
output_uri="$bucket_root/experiments/$run_id/output"
source_uri="$bucket_root/artifacts/mast-full-corpus-v1/sources/source-manifest.json"
queries_sha256="29c1e3583fc41f20f5c0d56473bfca8894315d174e18469b88482b0dba01bac5"
index_sha256="2d9663d5908b8fcd77280cf5fd12c2dfa86821295b1b4f6bc5097b518fd5978f"

if [[ ${1:-} == --preflight ]]; then
  [[ $# -eq 1 ]]
  command -v python3 >/dev/null
  command -v hf >/dev/null
  if command -v mast-retrieval >/dev/null; then
    python_command=(python3)
    cli_command=(mast-retrieval)
  else
    command -v uv >/dev/null
    python_command=(uv run python3)
    cli_command=(uv run mast-retrieval)
  fi
  static_pythonpath="${PYTHONPATH:+$PYTHONPATH:}src"
  PYTHONPATH="$static_pythonpath" "${python_command[@]}" - "$config_path" "$qid" <<'PY'
from pathlib import Path
import sys

from mast_retrieval.research.config import load_research_config

config = load_research_config(Path(sys.argv[1]))
assert config.queries.language is None
assert config.queries.qids == (sys.argv[2],)
assert config.answer.allow_live_web is False
assert config.answer.allow_parametric_knowledge is False
PY
  PYTHONPATH="$static_pythonpath" "${cli_command[@]}" research --help >/dev/null
  printf 'research runner smoke preflight passed qid=%s maximum_provider_calls=2 allow_live_web=false allow_parametric_knowledge=false\n' "$qid"
  exit 0
fi

[[ $# -eq 0 ]]
: "${HF_TOKEN:?HF_TOKEN is required}"
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY is required}"
[[ ${HF_CLI_MODE:-} == direct ]]
command -v hf >/dev/null
command -v mast-retrieval >/dev/null
python3 - <<'PY'
import sys

import torch
import transformers

assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__ == "2.10.0+cu128", torch.__version__
assert torch.version.cuda == "12.8", torch.version.cuda
assert transformers.__version__ == "5.15.1", transformers.__version__
assert torch.cuda.is_available()
PY
hf auth whoami >/dev/null

[[ ! -e $run_dir ]]
[[ ! -e $verify_dir ]]
mkdir -p "$run_dir" "$input_dir" artifacts/private/sources

set +e
(
  set -euo pipefail
  hf buckets sync "$input_uri" "$input_dir"
  (
    cd "$input_dir"
    printf '%s  queries.jsonl\n%s  index-inputs.json\n' \
      "$queries_sha256" "$index_sha256" | sha256sum -c -
  )

  mast-retrieval research preflight \
    --config "$config_path" \
    --queries "$input_dir/queries.jsonl" \
    --run-dir "$run_dir"

  hf buckets cp "$source_uri" artifacts/private/sources/source-manifest.json
  for shard in 0000 0001 0002 0003 0004 0005 0006; do
    passage_dir="artifacts/private/passages/shard-$shard"
    passage_uri="$bucket_root/artifacts/mast-full-corpus-v1/passages/shard-$shard"
    mkdir -p "$passage_dir"
    hf buckets sync "$passage_uri" "$passage_dir"
    python3 scripts/verify_issue6_passages.py --shard "$shard" >/dev/null
    mast-retrieval embed --config configs/pilot.toml --model qwen3_8b \
      --tokens 2048 --shard "$shard" --device cuda --batch-size 256
  done

  mast-retrieval research run \
    --config "$config_path" \
    --queries "$input_dir/queries.jsonl" \
    --run-dir "$run_dir"
  cp /opt/mast-retrieval/build-manifest.json "$run_dir/runtime-build-manifest.json"
  cp /opt/mast-retrieval/lockfile.sha256 "$run_dir/runtime-lockfile.sha256"
) >"$run_dir/workload.log" 2>&1
workload_rc=$?
set -e

printf 'workload_rc=%s\n' "$workload_rc" >"$run_dir/status.txt"
(
  cd "$run_dir"
  find . -type f ! -name SHA256SUMS -print0 \
    | sort -z \
    | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS >/dev/null
)

sync_rc=0
hf buckets sync "$run_dir" "$output_uri" || sync_rc=$?
verification_rc=0
if (( sync_rc == 0 )); then
  mkdir -p "$verify_dir"
  hf buckets sync "$output_uri" "$verify_dir" || verification_rc=$?
  if (( verification_rc == 0 )); then
    (cd "$verify_dir" && sha256sum -c "$verify_dir/SHA256SUMS" >/dev/null) \
      || verification_rc=$?
  fi
fi

printf 'MAST_RESEARCH_SMOKE workload_rc=%s sync_rc=%s verification_rc=%s artifact=%s\n' \
  "$workload_rc" "$sync_rc" "$verification_rc" "$output_uri"
(( workload_rc == 0 )) || exit "$workload_rc"
(( sync_rc == 0 )) || exit "$sync_rc"
(( verification_rc == 0 )) || exit "$verification_rc"
