from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

SCRIPT = Path("scripts/run_research_runner_dstack_smoke.sh")
CONFIG = Path("configs/dstack/research-runner-english-smoke-v2.dstack.yml")
RUN_ID = "mast-research-runner-english-smoke-v2"


def test_wrapper_has_one_case_fail_closed_contract() -> None:
    script = SCRIPT.read_text(encoding="utf-8")

    assert "set -euo pipefail" in script
    assert set(re.findall(r"en-\d+", script)) == {"en-58"}
    assert "29c1e3583fc41f20f5c0d56473bfca8894315d174e18469b88482b0dba01bac5" in script
    assert "2d9663d5908b8fcd77280cf5fd12c2dfa86821295b1b4f6bc5097b518fd5978f" in script
    assert 'hf buckets sync "$bundle_uri" "$bundle_dir"' in script
    assert "research bundle-restore" in script
    assert script.index("research preflight") < script.index(
        'hf buckets sync "$bundle_uri"'
    )
    assert script.index("research bundle-restore") < script.index("research run")
    assert "mast-retrieval embed" not in script
    assert "for shard in" not in script
    assert "bundle_download_started" in script
    assert "bundle_download_complete" in script
    assert "bundle_restore_started" in script
    assert "bundle_restore_complete" in script
    assert "research run" in script
    assert 'sha256sum -c "$verify_dir/SHA256SUMS"' in script
    assert "maximum_provider_calls=2" in script
    assert "allow_live_web=false" in script
    assert "allow_parametric_knowledge=false" in script


def test_wrapper_static_preflight_is_model_free() -> None:
    environment = os.environ.copy()
    environment.pop("VIRTUAL_ENV", None)
    environment["PATH"] = ":".join(
        part for part in environment["PATH"].split(":") if ".venv" not in part
    )
    environment["MAST_RESEARCH_RUN_ID"] = RUN_ID
    result = subprocess.run(
        ["bash", str(SCRIPT), "--preflight"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "qid=en-58" in result.stdout
    assert f"run_id={RUN_ID}" in result.stdout
    assert "input_id=mast-research-runner-english-smoke-v1" in result.stdout
    assert "maximum_provider_calls=2" in result.stdout


def test_wrapper_rejects_path_like_run_id() -> None:
    environment = os.environ.copy()
    environment["MAST_RESEARCH_RUN_ID"] = "../outside"

    result = subprocess.run(
        ["bash", str(SCRIPT), "--preflight"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "run ID must be path-safe" in result.stderr


def test_research_cli_does_not_import_unused_bm25_dependency() -> None:
    probe = r'''
import builtins

original_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name == "bm25s" or name.startswith("bm25s."):
        raise ModuleNotFoundError("blocked unused optional dependency")
    return original_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from mast_retrieval.cli import app
assert app is not None
'''
    result = subprocess.run(
        ["uv", "run", "python3", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_dstack_smoke_is_private_pinned_and_cost_bounded() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    assert config["name"] == RUN_ID
    assert re.fullmatch(
        r"ghcr\.io/npatta01/mast-retrieval-gpu@sha256:[0-9a-f]{64}",
        config["image"],
    )
    assert config["registry_auth"]["password"] == "${{ secrets.ghcr_read_token }}"
    assert config["env"]["HF_TOKEN"] == "${{ secrets.hf_token }}"
    assert config["env"]["OPENROUTER_API_KEY"] == (
        "${{ secrets.OPENROUTER_API_KEY }}"
    )
    assert config["env"]["HF_CLI_MODE"] == "direct"
    assert config["env"]["PYTHONPATH"] == "/dstack/run/mast/src"
    assert config["env"]["MAST_RESEARCH_RUN_ID"] == RUN_ID
    assert config["env"]["MAST_ARTIFACT_CACHE_DIR"] == (
        "/tmp/mast-research-runner-english-smoke-v2-cache"
    )
    assert config["env"]["MAST_RETRIEVAL_BUNDLE_URI"] == (
        "hf://buckets/Npatta01/mast-2026-artifacts/"
        "multilingual_agentic_search_2026/artifacts/retrieval-bundles/"
        "mast-retrieval-bundle-v1-index-2d9663d5908b8fcd"
    )
    assert config["backends"] == ["runpod"]
    assert config["spot_policy"] == "on-demand"
    assert config["max_price"] == 1.0
    assert config["max_duration"] == "45m"
    assert config["resources"]["gpu"]["memory"] == "48GB.."
    assert config["max_price"] * (45 / 60) <= 0.75
    assert "python -m pip install" not in "\n".join(config["commands"])
