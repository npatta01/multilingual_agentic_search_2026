from __future__ import annotations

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


def test_dstack_config_pins_compute_envelope_and_qids() -> None:
    path = Path("configs/dstack/thin-controller-canary-v8.dstack.yml")
    config = yaml.safe_load(path.read_text())
    assert config["name"] == CANARY_RUN_ID
    assert config["backends"] == ["runpod"]
    assert config["spot_policy"] == "on-demand"
    assert config["max_price"] == 1.60
    assert config["max_duration"] == "60m"
    assert config["retry"] == {"on_events": ["no-capacity"], "duration": "10m"}
    assert config["env"]["MAST_CANARY_QIDS"] == "ar-684,ml-798,ru-10"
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
