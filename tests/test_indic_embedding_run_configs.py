from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import yaml

CONFIG_ROOT = Path("configs/dstack")
RUNNER = Path("scripts/run_indic_embedding_shard.sh")
IMAGE = (
    "runpod/pytorch@sha256:"
    "3e874356857adfa3e8faa3fd913b65bd127f77a0fe2e489513e7775e1c1e16b1"
)
PASSAGE_HASHES = {
    "0000": "91eb860cf289942e347e96e8fe4328094bea63598d55c8da2b1d077e30d4e94c",
    "0001": "ab1a884af5e14a8281fe43049b8e296e8afa89fadb9f7a78f4c900c97607f0d3",
    "0002": "975d8449e2595c024611d2529ec6f797f99e3cfc2a3134b4d66f4d08089ed88d",
    "0003": "7676b3ea2613509af45a0a2846c672a27e8419fdda9268a82417623d6ed251cf",
    "0004": "f13fdbabd2232a2bc537820b7703065afa121d41a0020b78dd23e1e34c7fae79",
    "0005": "ccfa2d01716d66fa5dcd669ed7495457706a4ce16a85e238fdcdc1dca16a10bd",
    "0006": "895ac36342e591db47563798605588b3b344d90ac3352ab79ad73a83127c5c4b",
}
EXPECTED_FILES = [
    "../../src:/dstack/run/mast/src",
    (
        "../../scripts/run_indic_embedding_shard.sh:"
        "/dstack/run/mast/scripts/run_indic_embedding_shard.sh"
    ),
    (
        "../../scripts/verify_issue6_passages.py:"
        "/dstack/run/mast/scripts/verify_issue6_passages.py"
    ),
    "../../configs/models.toml:/dstack/run/mast/configs/models.toml",
    "../../configs/pilot.toml:/dstack/run/mast/configs/pilot.toml",
    "../../pyproject.toml:/dstack/run/mast/pyproject.toml",
    "../../uv.lock:/dstack/run/mast/uv.lock",
    "../../README.md:/dstack/run/mast/README.md",
]


def _config(shard: str) -> dict[str, object]:
    path = CONFIG_ROOT / f"indic-embedding-shard-{shard}.dstack.yml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_seven_indic_embedding_tasks_are_isolated_and_bounded() -> None:
    configs = {shard: _config(shard) for shard in PASSAGE_HASHES}

    assert len({str(config["name"]) for config in configs.values()}) == 7
    assert len(
        {
            str(config["env"]["MAST_ARTIFACT_CACHE_DIR"])
            for config in configs.values()
        }
    ) == 7
    for shard, config in configs.items():
        assert config["type"] == "task"
        assert config["name"] == f"mast-indic-embed-{shard}-v1"
        assert "repos" not in config
        assert config["files"] == EXPECTED_FILES
        assert config["image"] == IMAGE
        assert config["nodes"] == 1
        assert config["resources"]["gpu"] == {
            "vendor": "nvidia",
            "count": 1,
            "memory": "48GB..",
        }
        assert config["max_price"] == 1.0
        assert config["max_duration"] == "10h"
        assert config["retry"] == {
            "on_events": ["no-capacity"],
            "duration": "30m",
        }
        assert config["backends"] == ["runpod", "vastai"]
        assert config["env"]["HF_TOKEN"] == "${{ secrets.hf_token }}"
        assert config["env"]["HF_CLI_MODE"] == "direct"
        assert config["env"]["MAST_ALLOW_PUBLIC_HF_BUCKET"] == "true"
        assert config["env"]["MAST_CACHE_NAMESPACE"] == "mast-2026-v1"
        assert config["env"]["MAST_EXPECTED_PASSAGE_HASH"] == PASSAGE_HASHES[
            shard
        ]
        assert config["env"]["MAST_ARTIFACT_CACHE_DIR"] == (
            f"/dstack/cache/mast-indic-embed-{shard}-v1"
        )
        assert config["commands"] == [
            "set -euo pipefail\n"
            "python -m pip install --no-cache-dir -e . 'transformers==5.15.1'\n"
            "python -c 'import torch; assert torch.cuda.is_available()'\n"
            "hf auth whoami >/dev/null\n"
            f"bash scripts/run_indic_embedding_shard.sh --preflight {shard}\n"
            f"bash scripts/run_indic_embedding_shard.sh {shard}\n"
        ]


def test_runner_preflight_exposes_the_real_nested_embedding_contract() -> None:
    for shard, passage_hash in PASSAGE_HASHES.items():
        env = os.environ | {
            "HF_CLI_MODE": "direct",
            "MAST_EXPECTED_PASSAGE_HASH": passage_hash,
        }
        completed = subprocess.run(
            ["bash", str(RUNNER), "--preflight", shard],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout) == {
            "embedding_dir": (
                f"artifacts/private/embeddings/qwen_indic_v1/"
                f"shard-{shard}/tokens-2048"
            ),
            "model": "qwen_indic_v1",
            "passage_hash": passage_hash,
            "shard": shard,
            "status": "ok",
            "tokens": 2048,
        }


def test_shard_zero_retry_has_distinct_run_and_local_cache_identity() -> None:
    path = CONFIG_ROOT / "indic-embedding-shard-0000-retry-v2.dstack.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert config["name"] == "mast-indic-embed-0000-v2"
    assert config["env"]["MAST_ARTIFACT_CACHE_DIR"].endswith("-0000-v2")
    assert config["env"]["MAST_ALLOW_PUBLIC_HF_BUCKET"] == "true"
    assert config["env"]["MAST_EXPECTED_PASSAGE_HASH"] == PASSAGE_HASHES["0000"]
