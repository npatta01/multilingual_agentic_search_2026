from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

CONFIG_ROOT = Path("configs/dstack")
REPORT_ROOT = Path("reports/experiments/mast-full-corpus-embedding-v1")


def _config(name: str) -> dict:
    return yaml.safe_load((CONFIG_ROOT / name).read_text(encoding="utf-8"))


def test_stage_and_fanout_freeze_bounded_gpu_tasks() -> None:
    stage = _config("issue6-shard-0001.dstack.yml")
    fanout = [
        _config(f"issue6-shard-{shard}.dstack.yml")
        for shard in ("0002", "0003", "0004", "0005", "0006")
    ]

    assert stage["nodes"] == 1
    assert all(config["nodes"] == 1 for config in fanout)
    for config in (stage, *fanout):
        assert config["type"] == "task"
        assert config["entrypoint"] == "/bin/bash -c"
        assert config["shell"] == "bash"
        assert config["repos"] == [
            {
                "local_path": "../..",
                "path": "/dstack/run/mast",
                "if_exists": "error",
            }
        ]
        assert config["resources"]["gpu"]["count"] == 1
        assert config["resources"]["gpu"]["memory"] == "48GB.."
        assert config["resources"]["gpu"]["vendor"] == "nvidia"
        assert config["max_price"] == 1.0
        assert config["max_duration"] == "10h"
        assert config["retry"] == {
            "on_events": ["no-capacity"],
            "duration": "30m",
        }
        assert config["env"]["HF_TOKEN"] == "${{ secrets.hf_token }}"
        serialized = str(config)
        assert re.search(r"hf_[A-Za-z0-9]{20,}", serialized) is None
        assert "run_issue6_embedding_shard.sh" in serialized
    runner = Path("scripts/run_issue6_embedding_shard.sh").read_text(encoding="utf-8")
    assert "mast-retrieval embed" in runner
    assert "hf buckets sync" in runner
    assert "run_issue6_embedding_shard.sh 0001" in stage["commands"][0]
    assert [
        config["commands"][0].split("run_issue6_embedding_shard.sh ", 1)[1].split()[0]
        for config in fanout
    ] == ["0002", "0003", "0004", "0005", "0006"]


def test_bounded_smoke_uploads_checksummed_evidence() -> None:
    smoke = _config("issue6-watchdog-smoke.dstack.yml")

    assert smoke["type"] == "task"
    assert smoke["entrypoint"] == "/bin/bash -c"
    assert smoke["shell"] == "bash"
    assert smoke["working_dir"] == "/dstack/run/mast"
    assert smoke["repos"] == [
        {
            "local_path": "../..",
            "path": "/dstack/run/mast",
            "if_exists": "error",
        }
    ]
    assert smoke["resources"]["gpu"]["count"] == 1
    assert smoke["max_price"] == 1.0
    assert smoke["max_duration"] == "10m"
    commands = smoke["commands"][0]
    assert "test -f pyproject.toml" in commands
    assert "test -f scripts/run_issue6_embedding_shard.sh" in commands
    assert "SHA256SUMS" in commands
    assert "hf buckets sync" in commands


def test_run_manifest_records_exact_sources_and_revised_budget() -> None:
    manifest = yaml.safe_load(
        (REPORT_ROOT / "run-manifest.yaml").read_text(encoding="utf-8")
    )

    assert manifest["experiment"]["status"] == "preflight"
    assert manifest["data"]["document_count"] == 100_195
    assert len(manifest["data"]["shards"]) == 7
    assert manifest["cost"]["stage_1_cap_usd"] == 7.0
    assert manifest["cost"]["global_cap_usd"] == 36.0
    assert manifest["cost"]["fanout_max_concurrent_gpus"] == 5
    assert manifest["cache"]["reused_shard"] == "0000"
    assert manifest["cache"]["expected_new_shards"] == [
        "0001",
        "0002",
        "0003",
        "0004",
        "0005",
        "0006",
    ]


def test_targeted_source_preflight_freezes_all_physical_shards() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/prepare_issue6_shards.py", "--preflight"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result == {
        "corpus_revision": "8c0eab1689410716fe699083b4ea5898e7cc3673",
        "document_count": 100195,
        "shard_count": 7,
        "status": "ok",
    }
