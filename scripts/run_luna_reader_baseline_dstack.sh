#!/usr/bin/env bash
set -euo pipefail

run_id="${MAST_RESEARCH_RUN_ID:?MAST_RESEARCH_RUN_ID is required}"
input_id="${MAST_RESEARCH_INPUT_ID:-mast-luna-native-baseline-input-v1}"
config_path="${MAST_RESEARCH_CONFIG:?MAST_RESEARCH_CONFIG is required}"
expected_query_count="${MAST_EXPECTED_QUERY_COUNT:?MAST_EXPECTED_QUERY_COUNT is required}"
expected_languages="${MAST_EXPECTED_LANGUAGES:?MAST_EXPECTED_LANGUAGES is required}"
input_dir="artifacts/private/research-input"
run_dir="artifacts/private/runs/$run_id"
verify_dir="/tmp/$run_id-verify"
bundle_dir="/tmp/$run_id-bundle"
bucket_root="hf://buckets/${MAST_HF_BUCKET_ID}/${MAST_ARTIFACT_PREFIX}"
input_uri="$bucket_root/experiments/$input_id/input"
output_uri="$bucket_root/experiments/$run_id/output"
resume_existing="${MAST_RESUME_EXISTING:-false}"

if [[ ! $run_id =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
  printf 'run ID must be path-safe\n' >&2
  exit 2
fi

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
  PYTHONPATH="$static_pythonpath" "${python_command[@]}" - \
    "$config_path" "$expected_query_count" "$expected_languages" <<'PY'
from pathlib import Path
import sys

from mast_retrieval.research.config import load_research_config

config = load_research_config(Path(sys.argv[1]))
expected_count = int(sys.argv[2])
expected_languages = tuple(sys.argv[3].split(","))
assert config.mode == "luna_reader_rag"
assert config.models.answer == "openai/gpt-5.6-luna-20260709"
assert config.reranking.answer_passages == 50
assert config.reader is not None
assert config.reader.model == "openai/gpt-5.6-luna-20260709"
assert config.reader.provider == "OpenAI"
assert config.answer.always_return_answer is True
assert config.answer.allow_live_web is False
assert config.answer.allow_parametric_knowledge is False
if config.queries.languages:
    assert config.queries.languages == expected_languages
    assert expected_count == len(expected_languages) * 50
else:
    assert len(config.queries.qids) == expected_count
PY
  PYTHONPATH="$static_pythonpath" "${cli_command[@]}" research --help >/dev/null
  printf 'luna reader baseline preflight passed run_id=%s query_count=%s languages=%s maximum_provider_calls=%s\n' \
    "$run_id" "$expected_query_count" "$expected_languages" \
    "$((expected_query_count * 4))"
  exit 0
fi

[[ $# -eq 0 ]]
: "${HF_TOKEN:?HF_TOKEN is required}"
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY is required}"
: "${MAST_RETRIEVAL_BUNDLE_URI:?MAST_RETRIEVAL_BUNDLE_URI is required}"
: "${MAST_QUERY_SOURCE_SHA256:?MAST_QUERY_SOURCE_SHA256 is required}"
: "${MAST_INDEX_INPUTS_SHA256:?MAST_INDEX_INPUTS_SHA256 is required}"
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

[[ ! -e $verify_dir ]]
[[ ! -e $bundle_dir ]]
[[ $resume_existing == false || $resume_existing == true ]]
[[ ! -e $run_dir ]]
mkdir -p "$input_dir"
if [[ $resume_existing == true ]]; then
  mkdir -p "$run_dir"
  hf buckets sync "$output_uri" "$run_dir"
  (
    cd "$run_dir"
    sha256sum -c SHA256SUMS >/dev/null
  )
else
  mkdir -p "$run_dir"
fi

set +e
(
  set -euo pipefail
  hf buckets sync "$input_uri" "$input_dir"
  (
    cd "$input_dir"
    printf '%s  queries.jsonl\n%s  index-inputs.json\n' \
      "$MAST_QUERY_SOURCE_SHA256" "$MAST_INDEX_INPUTS_SHA256" | sha256sum -c -
  )

  mast-retrieval research preflight \
    --config "$config_path" \
    --queries "$input_dir/queries.jsonl" \
    --run-dir "$run_dir"

  printf 'stage=bundle_download_started\n'
  hf buckets sync "$MAST_RETRIEVAL_BUNDLE_URI" "$bundle_dir"
  printf 'stage=bundle_download_complete\n'
  printf 'stage=bundle_restore_started\n'
  mast-retrieval research bundle-restore \
    --bundle-dir "$bundle_dir" \
    --index-inputs "$input_dir/index-inputs.json"
  printf 'stage=bundle_restore_complete\n'

  python3 scripts/resume_research_batch.py \
    --run-dir "$run_dir" \
    --max-attempts "${MAST_RESUME_MAX_ATTEMPTS:-12}" \
    --max-stagnant-attempts "${MAST_RESUME_MAX_STAGNANT_ATTEMPTS:-3}" \
    --retry-delay-seconds "${MAST_RESUME_RETRY_DELAY_SECONDS:-5}" \
    -- mast-retrieval research run \
      --config "$config_path" \
      --queries "$input_dir/queries.jsonl" \
      --run-dir "$run_dir"

  python3 - "$run_dir" "$expected_query_count" "$expected_languages" <<'PY'
import json
from pathlib import Path
import sys

run_dir = Path(sys.argv[1])
expected_count = int(sys.argv[2])
expected_languages = tuple(sys.argv[3].split(","))
summary = json.loads((run_dir / "summary.json").read_text())
assert summary["status"] == "complete"
assert summary["case_count"] == expected_count
actual = tuple(sorted(path.stem for path in (run_dir / "submission-files").glob("*.jsonl")))
assert actual == tuple(sorted(expected_languages)), (actual, expected_languages)
row_counts = {}
for language in expected_languages:
    path = run_dir / "submission-files" / f"{language}.jsonl"
    row_count = sum(1 for line in path.read_bytes().splitlines() if line.strip())
    assert row_count > 0
    row_counts[language] = row_count
assert sum(row_counts.values()) == expected_count, row_counts
PY

  if [[ ${MAST_VALIDATE_COMPLETE:-false} == true ]]; then
    mkdir -p "$run_dir/validation"
    IFS=',' read -r -a languages <<< "$expected_languages"
    for language in "${languages[@]}"; do
      track=multilingual
      case ",bn,gu,hi,kn,ml,or,pa,ta,te," in
        *",$language,"*) track=indic ;;
      esac
      uv run --no-project \
        --with 'mast-validate @ https://github.com/mast-benchmark/mast-validate/archive/642724aa243f777665af8d9f9b53eff0bed3b9bc.tar.gz' \
        mast-validate "$run_dir/submission-files/$language.jsonl" \
        --track "$track" --language "$language" --strict --no-color \
        --json "$run_dir/validation/$language.json"
    done
  fi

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
    (cd "$verify_dir" && sha256sum -c SHA256SUMS >/dev/null) \
      || verification_rc=$?
  fi
fi

printf 'MAST_LUNA_READER_BASELINE workload_rc=%s sync_rc=%s verification_rc=%s artifact=%s\n' \
  "$workload_rc" "$sync_rc" "$verification_rc" "$output_uri"
(( workload_rc == 0 )) || exit "$workload_rc"
(( sync_rc == 0 )) || exit "$sync_rc"
(( verification_rc == 0 )) || exit "$verification_rc"
