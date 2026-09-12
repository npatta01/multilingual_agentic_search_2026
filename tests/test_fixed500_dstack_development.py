from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

DEVELOPMENT_QIDS = {
    "en-865",
    "en-354",
    "en-362",
    "en-618",
    "en-1174",
    "en-1264",
    "en-943",
    "en-963",
    "en-679",
    "en-1110",
    "en-371",
    "en-408",
    "en-149",
    "en-156",
    "en-174",
}


def test_development_wrapper_selects_remaining_cases_and_caps_llm_cost() -> None:
    script = Path("scripts/run_fixed500_dstack_development.sh").read_text()

    assert set(re.findall(r"en-\d+", script)) == DEVELOPMENT_QIDS
    assert 'max_cost_usd="${MAST_DEVELOPMENT_MAX_COST_USD:-0.80}"' in script
    assert '--max-cost-usd "$max_cost_usd"' in script
    assert "runner_manifest_has_authoritative_search_and_document_ceilings" in script
    assert (
        '${MAST_DEVELOPMENT_QIDS:?staged candidate policy requires explicit qids}'
        in script
    )
    run_id_guard = (
        "${MAST_DEVELOPMENT_RUN_ID:?staged candidate policy requires run id}"
    )
    assert run_id_guard in script
    assert "[[ -z $resume_uri ]]" in script
    assert "mast-candidate-selection-english-raw-then-dense-v*" in script
    assert "mast-candidate-selection-english-raw-then-hybrid-v*" in script
    semantic_preflight = "python scripts/run_fixed500_english_regression.py preflight"
    assert script.index(semantic_preflight) < script.index("for shard in 0000")


def test_staged_wrapper_enforces_policy_specific_run_ids() -> None:
    script = "scripts/run_fixed500_dstack_development.sh"
    base = os.environ.copy()
    base["MAST_DEVELOPMENT_QIDS"] = "en-58,en-354,en-174,en-865"
    pairs = (
        (
            "raw_then_dense",
            "mast-candidate-selection-english-raw-then-dense-v1-smoke",
        ),
        (
            "raw_then_hybrid",
            "mast-candidate-selection-english-raw-then-hybrid-v1-smoke",
        ),
    )
    for policy, run_id in pairs:
        environment = {**base, "MAST_CANDIDATE_POLICY": policy}
        accepted = subprocess.run(
            ["bash", script, "--preflight"],
            env={**environment, "MAST_DEVELOPMENT_RUN_ID": run_id},
            capture_output=True,
            text=True,
            check=False,
        )
        assert accepted.returncode == 0, accepted.stderr
        other_id = pairs[1][1] if policy == pairs[0][0] else pairs[0][1]
        rejected = subprocess.run(
            ["bash", script, "--preflight"],
            env={**environment, "MAST_DEVELOPMENT_RUN_ID": other_id},
            capture_output=True,
            text=True,
            check=False,
        )
        assert rejected.returncode != 0


def test_development_config_keeps_total_worst_case_below_two_dollars() -> None:
    path = Path("configs/dstack/fixed500-english-development-v1.dstack.yml")
    config = yaml.safe_load(path.read_text())

    assert config["image"].startswith("runpod/pytorch@sha256:")
    assert config["max_duration"] == "130m"
    assert config["max_price"] == 0.55
    assert config["spot_policy"] == "on-demand"
    assert config["retry"] == {
        "on_events": ["no-capacity"],
        "duration": "30m",
    }
    assert config["env"]["HF_TOKEN"] == "${{ secrets.hf_token }}"
    assert config["env"]["OPENROUTER_API_KEY"] == (
        "${{ secrets.OPENROUTER_API_KEY }}"
    )
    assert config["resources"]["gpu"]["memory"] == "48GB.."
    gpu_ceiling = config["max_price"] * (130 / 60)
    assert gpu_ceiling + 0.80 < 2.0


def test_v2_resumes_verified_retrieval_with_cumulative_cost_below_two_dollars() -> None:
    script = Path("scripts/run_fixed500_dstack_development.sh").read_text()
    path = Path("configs/dstack/fixed500-english-development-v2.dstack.yml")
    config = yaml.safe_load(path.read_text())

    assert 'sha256sum -c SHA256SUMS' in script
    assert 'cp -a "$resume_dir/retrieval/." "$run_dir/retrieval/"' in script
    assert config["env"]["MAST_DEVELOPMENT_MAX_COST_USD"] == "0.55"
    assert config["env"]["MAST_DEVELOPMENT_RESUME_URI"].endswith(
        "/mast-fixed500-english-development-v1/output"
    )
    assert config["max_duration"] == "105m"
    assert config["max_price"] == 0.55
    failed_v1_gpu_cost = 0.448
    v2_gpu_ceiling = config["max_price"] * (105 / 60)
    assert failed_v1_gpu_cost + v2_gpu_ceiling + 0.55 < 2.0


def test_v3_selects_only_remaining_cases_and_resumes_v2() -> None:
    path = Path("configs/dstack/fixed500-english-development-v3.dstack.yml")
    config = yaml.safe_load(path.read_text())

    assert config["env"]["MAST_DEVELOPMENT_QIDS"].split(",") == [
        "en-679",
        "en-1110",
        "en-371",
        "en-408",
        "en-149",
        "en-156",
        "en-174",
    ]
    assert config["env"]["MAST_DEVELOPMENT_MAX_COST_USD"] == "0.55"
    assert config["env"]["MAST_DEVELOPMENT_RESUME_URI"].endswith(
        "/mast-fixed500-english-development-v2/output"
    )
    assert config["max_duration"] == "105m"
