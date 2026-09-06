from __future__ import annotations

import re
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
    assert "--max-cost-usd 0.80" in script
    assert "searches<=105 documents<=525" in script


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
