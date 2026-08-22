from __future__ import annotations

import json
import re
import subprocess
import sys
from decimal import Decimal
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
    assert all(
        "run_issue6_embedding_shard.sh --preflight" in config["commands"][0]
        for config in fanout
    )
    runner = Path("scripts/run_issue6_embedding_shard.sh").read_text(encoding="utf-8")
    assert "mast-retrieval embed" in runner
    assert "hf buckets sync" in runner
    assert "sources/source-manifest.json" in runner
    assert 'hf buckets cp "$source_uri"' in runner
    assert "verify_issue6_passages.py" in runner
    assert "MAST_EXPECTED_PASSAGE_HASH" in runner
    assert "mast-retrieval chunk" not in runner
    assert "prepare_issue6_shards.py --shard" not in runner
    assert "run_issue6_embedding_shard.sh 0001" in stage["commands"][0]
    assert [
        config["commands"][0].rsplit("run_issue6_embedding_shard.sh ", 1)[1].split()[0]
        for config in fanout
    ] == ["0002", "0003", "0004", "0005", "0006"]
    expected_passage_hashes = {
        "0002": "975d8449e2595c024611d2529ec6f797f99e3cfc2a3134b4d66f4d08089ed88d",
        "0003": "7676b3ea2613509af45a0a2846c672a27e8419fdda9268a82417623d6ed251cf",
        "0004": "f13fdbabd2232a2bc537820b7703065afa121d41a0020b78dd23e1e34c7fae79",
        "0005": "ccfa2d01716d66fa5dcd669ed7495457706a4ce16a85e238fdcdc1dca16a10bd",
        "0006": "895ac36342e591db47563798605588b3b344d90ac3352ab79ad73a83127c5c4b",
    }
    for shard, config in zip(expected_passage_hashes, fanout, strict=True):
        assert config["env"]["MAST_EXPECTED_PASSAGE_HASH"] == (
            expected_passage_hashes[shard]
        )


def test_fanout_resume_configs_preserve_cache_identity_and_limits() -> None:
    for shard in ("0002", "0003", "0004", "0005", "0006"):
        original = _config(f"issue6-shard-{shard}.dstack.yml")
        resume = _config(f"issue6-shard-{shard}-resume.dstack.yml")

        assert resume["name"] == f"mast-issue6-shard{shard}-r2"
        assert resume["env"]["MAST_EXPECTED_PASSAGE_HASH"] == original["env"][
            "MAST_EXPECTED_PASSAGE_HASH"
        ]
        assert resume["env"]["MAST_ARTIFACT_CACHE_DIR"] == (
            f"/dstack/cache/mast-issue6-{shard}-r2"
        )
        assert resume["nodes"] == 1
        assert resume["max_duration"] == "10h"
        assert resume["max_price"] == 1.0
        assert resume["backends"] == ["runpod", "vastai"]
        assert resume["retry"] == {
            "on_events": ["no-capacity"],
            "duration": "30m",
        }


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


def test_shard_0001_resume_is_short_and_hash_anchored() -> None:
    config = _config("issue6-shard-0001-resume.dstack.yml")

    assert config["name"] == "mast-issue6-shard0001-r4"
    assert config["nodes"] == 1
    assert config["max_duration"] == "1h"
    assert config["max_price"] == 1.0
    assert config["env"]["MAST_EXPECTED_PASSAGE_HASH"] == (
        "ab1a884af5e14a8281fe43049b8e296e8afa89fadb9f7a78f4c900c97607f0d3"
    )
    assert "run_issue6_embedding_shard.sh --preflight 0001" in (
        config["commands"][0]
    )
    assert "run_issue6_embedding_shard.sh 0001" in config["commands"][0]


def test_shard_0001_region_retry_avoids_failed_market() -> None:
    config = _config("issue6-shard-0001-region-retry.dstack.yml")

    assert config["name"] == "mast-issue6-shard0001-r5"
    assert config["backends"] == ["runpod"]
    assert config["regions"] == ["EU-SE-1"]
    assert config["nodes"] == 1
    assert config["max_duration"] == "1h"
    assert config["max_price"] == 1.0
    assert config["env"]["MAST_EXPECTED_PASSAGE_HASH"] == (
        "ab1a884af5e14a8281fe43049b8e296e8afa89fadb9f7a78f4c900c97607f0d3"
    )


def test_shard_0001_provenance_retry_keeps_alternate_market() -> None:
    config = _config("issue6-shard-0001-provenance-retry.dstack.yml")

    assert config["name"] == "mast-issue6-shard0001-r6"
    assert config["backends"] == ["runpod"]
    assert config["regions"] == ["EU-SE-1"]
    assert config["nodes"] == 1
    assert config["max_duration"] == "1h"
    assert config["max_price"] == 1.0
    assert config["env"]["MAST_EXPECTED_PASSAGE_HASH"] == (
        "ab1a884af5e14a8281fe43049b8e296e8afa89fadb9f7a78f4c900c97607f0d3"
    )


def test_run_manifest_records_exact_sources_and_revised_budget() -> None:
    manifest = yaml.safe_load(
        (REPORT_ROOT / "run-manifest.yaml").read_text(encoding="utf-8")
    )

    assert manifest["experiment"]["status"] == "passed"
    assert manifest["data"]["document_count"] == 100_195
    assert len(manifest["data"]["shards"]) == 7
    assert manifest["cost"]["stage_1_cap_usd"] == 7.0
    assert manifest["cost"]["global_cap_usd"] == 36.0
    assert manifest["cost"]["fanout_max_concurrent_gpus"] == 5
    assert manifest["cost"]["actual_usd"] == 26.1327
    assert manifest["cost"]["actual_gpu_hours"] == 50.1226
    assert manifest["gates"]["shard_0001"] == "passed"
    assert manifest["cache"]["reused_shard"] == "0000"
    assert manifest["cache"]["expected_new_shards"] == [
        "0001",
        "0002",
        "0003",
        "0004",
        "0005",
        "0006",
    ]
    assert manifest["execution"]["full_index"]["document_count"] == 100_195
    assert manifest["execution"]["full_index"]["passage_count"] == 488_083
    exact = manifest["execution"]["clean_consumer_exact_search"]
    assert exact["ranking_sha256"] == exact["repeat_ranking_sha256"]
    assert exact["batch_reads_per_pass"] == 1_909
    assert exact["concatenated_vector_matrix"] is False
    assert exact["maximum_vector_batch_rows"] == 256
    assert exact["maximum_vector_batch_bytes"] == 4_194_304
    assert exact["search_only_peak_rss_recorded"] is False
    assert exact["memory_bound_evidence"] == (
        "streaming_single_batch_without_corpus_concatenation"
    )
    assert "process_peak_rss_bytes_including_query_model" in exact
    fanout = manifest["execution"]["fanout"]
    assert fanout["watchdog"]["monitoring_gap_recorded"] is True
    assert manifest["gates"]["fanout"] == "passed_with_monitoring_gap"
    assert manifest["decision"]["issue_7_unblocked"] is True
    assert sum(
        Decimal(str(run["cost_usd"])) for run in fanout["result"]["runs"]
    ) == Decimal(str(fanout["result"]["cost_usd"]))
    assert sum(
        Decimal(str(component))
        for component in manifest["cost"]["components_usd"].values()
    ) == Decimal(str(manifest["cost"]["actual_usd"]))
    assert manifest["cost"]["all_named_runs_reconciled_from_dstack"] is True
    assert Decimal(
        str(fanout["prior_attempt"]["cumulative_issue_cost_usd"])
    ) + Decimal(str(fanout["result"]["cost_usd"])) == Decimal(
        str(manifest["cost"]["actual_usd"])
    )
    assert (
        manifest["execution"]["stage_1"]["embedding_batches"]
        + fanout["result"]["embedding_batches"]
        + manifest["cache"]["reused_shard_embedding_batches"]
        == manifest["execution"]["full_index"]["embedding_batches"]
    )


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
