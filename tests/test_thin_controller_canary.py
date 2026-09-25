from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml

from mast_retrieval.thin_live import CANARY_RUN_ID


def test_dstack_wrapper_is_foreground_private_input_and_hash_verifying() -> None:
    wrapper = Path("scripts/run_thin_controller_canary_dstack.sh").read_text()
    assert "--preflight" in wrapper
    assert "hf buckets cp" in wrapper
    assert "hf buckets sync" in wrapper
    assert "sha256sum -c" in wrapper
    assert "OPENROUTER_API_KEY" in wrapper
    assert "HF_TOKEN" in wrapper
    assert "mast-thin-controller-canary-v8" in wrapper
    assert "BM25Index((passage,)).search" in wrapper
    assert "python -m pip install" not in wrapper
    assert "MAST_BM25_ARTIFACT_URI" in wrapper
    assert "MAST_BM25_ARTIFACT_ID" in wrapper
    assert '--bm25-dir "$bm25_dir"' in wrapper
    assert wrapper.index("research bundle-restore") < wrapper.index(
        'hf buckets sync "$bm25_uri"'
    )


def test_dstack_config_pins_compute_envelope_and_qids() -> None:
    path = Path("configs/dstack/thin-controller-canary-v8.dstack.yml")
    config = yaml.safe_load(path.read_text())
    assert config["name"] == CANARY_RUN_ID
    assert config["backends"] == ["runpod"]
    assert config["spot_policy"] == "on-demand"
    assert config["max_price"] == 1.60
    assert config["max_duration"] == "60m"
    assert config["retry"] == {"on_events": ["no-capacity"], "duration": "10m"}
    assert config["env"]["MAST_CANARY_QIDS"] == "ar-684"
    assert config["resources"]["gpu"]["name"] == [
        "A40",
        "A6000",
        "L40",
        "L40S",
        "RTX6000Ada",
        "A100",
    ]
    assert config["env"]["MAST_CANARY_MAX_COST_USD"] == "6.0"


def test_preflight_has_no_provider_or_gpu_calls() -> None:
    script = Path("scripts/run_thin_controller_canary.py").read_text()
    preflight = script.split("def run_live", 1)[0]
    assert "openrouter_call" not in preflight
    assert "torch" not in preflight
    assert "nvidia" not in preflight


def test_sanitized_record_is_json_safe_without_raw_text() -> None:
    from mast_retrieval.thin_controller import (
        FinalAnswer,
        InitialReport,
        ThinRun,
        sanitized_run_record,
    )

    raw = "private native question and source passage"
    run = ThinRun(
        qid="ar-684",
        question_sha256="a" * 64,
        initial_report=InitialReport("ar-684", "a" * 64, (), raw),
        reports=(),
        answer=FinalAnswer(raw, (), "private uncertainty"),
        stop_reason="lead_finalized",
        searches=1,
        waves=0,
    )
    encoded = json.dumps(sanitized_run_record(run), sort_keys=True)
    assert raw not in encoded


def test_retrieval_cache_is_content_addressed_and_ready_gated() -> None:
    wrapper = Path("scripts/run_thin_controller_canary_dstack.sh").read_text()
    assert 'MAST_RETRIEVAL_CACHE_ROOT:-/tmp' in wrapper
    assert 'cache_key="$(printf' in wrapper
    assert 'cache_dir="$cache_namespace/$cache_key"' in wrapper
    assert 'cache_ready="$cache_dir/READY"' in wrapper
    assert 'if [[ "$cache_hit" != true ]]; then' in wrapper
    assert 'if [[ "$cache_enabled" == true ]]; then' in wrapper
    assert 'printf \'%s\\n%s\\n%s\\n%s\\n\' "$cache_key"' in wrapper
    assert wrapper.index('bundle-restore') > wrapper.index(
        'if [[ "$cache_hit" != true ]]; then'
    )
    download = 'hf buckets cp "$bundle_uri/bundle-manifest.json"'
    assert wrapper.index(download) > wrapper.index(
        'if [[ "$cache_hit" != true ]]; then'
    )
    assert 'read_retrieval_bundle_manifest' in wrapper
    assert 'read_bm25_manifest' in wrapper
    assert 'build_full_index_manifest' in wrapper
    warm = wrapper.split('if [[ "$cache_hit" != true ]]; then', 1)[0]
    assert "build_full_index_manifest" not in warm
    assert "sha256_file" not in warm


def test_retrieval_cache_volume_is_optional_and_pinned() -> None:
    config = yaml.safe_load(
        Path("configs/dstack/thin-controller-canary-v8.dstack.yml").read_text()
    )
    volume = yaml.safe_load(
        Path("configs/dstack/mast-project-cache-volume.dstack.yml").read_text()
    )
    assert config["env"]["MAST_RETRIEVAL_CACHE_ROOT"] == "/mast-cache"
    assert config["volumes"] == [{"name": "mast-project-cache", "path": "/mast-cache"}]
    assert volume == {
        "type": "volume",
        "name": "mast-project-cache",
        "backend": "runpod",
        "region": "US-IL-1",
        "volume_id": "ibie4u6a4e",
        "size": "30GB",
    }


def test_warm_cache_canary_has_unique_output_and_tighter_caps() -> None:
    script_path = Path("scripts/run_thin_controller_canary.py")
    spec = importlib.util.spec_from_file_location(
        "run_thin_controller_canary", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    warm_cache_run_id = module.WARM_CACHE_RUN_ID
    config = yaml.safe_load(
        Path("configs/dstack/thin-controller-warm-cache-v1.dstack.yml").read_text()
    )
    assert config["name"] == warm_cache_run_id
    assert config["env"]["MAST_RESEARCH_RUN_ID"] == warm_cache_run_id
    assert config["env"]["MAST_CANARY_MAX_COST_USD"] == "2.0"
    assert config["env"]["MAST_REQUIRE_RETRIEVAL_CACHE_HIT"] == "true"
    assert config["max_duration"] == "20m"
    assert config["max_price"] == 3.50
    assert config["retry"] == {"on_events": ["no-capacity"], "duration": "5m"}
    assert config["resources"]["gpu"]["name"] == [
        "L40S",
        "RTX6000Ada",
        "RTXPRO6000",
        "H100",
    ]
    assert config["volumes"] == [
        {
            "name": ["mast-project-cache", "mast-project-cache-eu-nl1"],
            "path": "/mast-cache",
        }
    ]
    payload = module.preflight_payload(
        run_id=warm_cache_run_id, qids=("ar-684",), max_cost_usd=2.0
    )
    assert payload["run_id"] == warm_cache_run_id
    assert f"/experiments/{warm_cache_run_id}/output" in payload["output_uri"]


def test_required_warm_cache_fails_before_cold_download() -> None:
    wrapper = Path("scripts/run_thin_controller_canary_dstack.sh").read_text()
    gate = 'if [[ "$require_cache_hit" == true && "$cache_hit" != true ]]; then'
    cold = 'if [[ "$cache_hit" != true ]]; then'
    assert gate in wrapper
    assert wrapper.index(gate) < wrapper.index(cold)
