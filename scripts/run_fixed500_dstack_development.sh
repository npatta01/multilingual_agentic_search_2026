#!/usr/bin/env bash
set -euo pipefail

candidate_policy="${MAST_CANDIDATE_POLICY:-dense_only}"
[[ $candidate_policy == dense_only || $candidate_policy == raw_then_dense || $candidate_policy == raw_then_hybrid ]]
if [[ $candidate_policy != dense_only ]]; then
  : "${MAST_DEVELOPMENT_QIDS:?staged candidate policy requires explicit qids}"
  : "${MAST_DEVELOPMENT_RUN_ID:?staged candidate policy requires run id}"
fi
qids=(
  en-865 en-354 en-362 en-618 en-1174
  en-1264 en-943 en-963 en-679 en-1110
  en-371 en-408 en-149 en-156 en-174
)
if [[ -n ${MAST_DEVELOPMENT_QIDS:-} ]]; then
  IFS=, read -r -a qids <<< "$MAST_DEVELOPMENT_QIDS"
fi
[[ ${#qids[@]} -gt 0 ]]
declare -A seen_qids=()
for qid in "${qids[@]}"; do
  [[ $qid =~ ^en-[0-9]+$ ]]
  [[ -z ${seen_qids[$qid]:-} ]]
  seen_qids[$qid]=1
done
input_dir="artifacts/private/fixed500-english-development-input"
run_id="${MAST_DEVELOPMENT_RUN_ID:-mast-fixed500-english-development-v1}"
case "$candidate_policy" in
  dense_only)
    [[ $run_id == mast-fixed500-english-development-v* ]]
    ;;
  raw_then_dense)
    [[ $run_id == mast-candidate-selection-english-raw-then-dense-v* ]]
    ;;
  raw_then_hybrid)
    [[ $run_id == mast-candidate-selection-english-raw-then-hybrid-v* ]]
    ;;
esac
max_cost_usd="${MAST_DEVELOPMENT_MAX_COST_USD:-0.80}"
resume_uri="${MAST_DEVELOPMENT_RESUME_URI:-}"
if [[ $candidate_policy != dense_only ]]; then
  [[ -z $resume_uri ]]
fi
run_dir="artifacts/private/$run_id"
input_uri="hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/mast-fixed500-english-development-v1/input"
output_uri="hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/experiments/$run_id/output"
source_uri="hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/artifacts/mast-full-corpus-v1/sources/source-manifest.json"

runner_args=(
  --index-inputs "$input_dir/index-inputs.json"
  --prior-run "$input_dir/prior-run"
  --run-dir "$run_dir"
  --device cuda
  --max-cost-usd "$max_cost_usd"
  --candidate-policy "$candidate_policy"
)
if [[ $candidate_policy != dense_only ]]; then
  original_top100="$input_dir/original-top100.json"
  runner_args+=(--original-top100 "$original_top100")
fi
for qid in "${qids[@]}"; do
  runner_args+=(--qid "$qid")
done

if [[ ${1:-} == --preflight ]]; then
  [[ $# -eq 1 ]]
  command -v python >/dev/null
  if PYTHONPATH=src python -c 'import semantic_text_splitter' 2>/dev/null; then
    PYTHONPATH=src python scripts/run_fixed500_english_regression.py --help >/dev/null
  else
    command -v uv >/dev/null
    uv run python scripts/run_fixed500_english_regression.py --help >/dev/null
  fi
  printf 'fixed500 development preflight passed qids=%s policy=%s llm_cost_usd<=%s runner_manifest_has_authoritative_search_and_document_ceilings\n' "${#qids[@]}" "$candidate_policy" "$max_cost_usd"
  exit 0
fi
[[ $# -eq 0 ]]
: "${HF_TOKEN:?HF_TOKEN is required}"
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY is required}"
[[ ${HF_CLI_MODE:-} == direct ]]
command -v hf >/dev/null
python -c 'import torch; assert torch.cuda.is_available()'
hf auth whoami >/dev/null

mkdir -p "$input_dir" "$run_dir" artifacts/private/sources
hf buckets sync "$input_uri" "$input_dir"
(cd "$input_dir" && sha256sum -c SHA256SUMS)
if [[ $candidate_policy != dense_only ]]; then
  [[ -f $original_top100 ]]
fi
python scripts/run_fixed500_english_regression.py preflight "${runner_args[@]}"
hf buckets cp "$source_uri" artifacts/private/sources/source-manifest.json

if [[ -n $resume_uri ]]; then
  resume_dir="artifacts/private/resume-$run_id"
  mkdir -p "$resume_dir" "$run_dir/retrieval"
  hf buckets sync "$resume_uri" "$resume_dir"
  (cd "$resume_dir" && sha256sum -c SHA256SUMS)
  [[ -d $resume_dir/retrieval ]]
  cp -a "$resume_dir/retrieval/." "$run_dir/retrieval/"
fi

for shard in 0000 0001 0002 0003 0004 0005 0006; do
  passage_dir="artifacts/private/passages/shard-$shard"
  passage_uri="hf://buckets/Npatta01/mast-2026-artifacts/multilingual_agentic_search_2026/artifacts/mast-full-corpus-v1/passages/shard-$shard"
  mkdir -p "$passage_dir"
  hf buckets sync "$passage_uri" "$passage_dir"
  python scripts/verify_issue6_passages.py --shard "$shard" >/dev/null
  mast-retrieval embed --config configs/pilot.toml --model qwen3_8b \
    --tokens 2048 --shard "$shard" --device cuda --batch-size 256
done

set +e
python scripts/run_fixed500_english_regression.py run "${runner_args[@]}"
workload_rc=$?
set -e

if [[ -d $run_dir ]]; then
  (
    cd "$run_dir"
    find . -type f ! -name SHA256SUMS -print0 | sort -z \
      | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS
  )
fi
set +e
hf buckets sync "$run_dir" "$output_uri"
sync_rc=$?
set -e
(( workload_rc != 0 )) && exit "$workload_rc"
exit "$sync_rc"
