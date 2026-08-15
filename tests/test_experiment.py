import hashlib
import json
from pathlib import Path

import pytest

from mast_retrieval.experiment import (
    acquire_holdout_lock,
    assert_stage_ready,
    claim_holdout_result,
    read_holdout_lock_record,
    read_selection_artifact,
    require_holdout_lock,
    select_non_dominated,
    validate_final_holdout,
    write_selection_artifact,
    write_stage_record,
)
from mast_retrieval.manifest import canonical_json


def test_shard_screen_requires_fixture_and_performance_success() -> None:
    with pytest.raises(ValueError, match="performance_sample"):
        assert_stage_ready("shard_screen", [{"stage": "fixture", "status": "passed"}])
    assert_stage_ready(
        "shard_screen",
        [
            {"stage": "fixture", "status": "passed"},
            {"stage": "performance_sample", "status": "passed"},
        ],
    )


def test_holdout_lock_is_exclusive_and_stores_selected_run(tmp_path: Path) -> None:
    lock = tmp_path / "holdout.lock"
    acquire_holdout_lock(lock, "run-final-1", selected_config_id="cfg-a")
    assert "run-final-1" in lock.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        acquire_holdout_lock(lock, "run-final-2")


def test_holdout_result_claim_rejects_replay_and_wrong_config(tmp_path: Path) -> None:
    lock = tmp_path / "holdout.lock"
    acquire_holdout_lock(lock, "run-final-1", selected_config_id="cfg-a")
    with pytest.raises(ValueError, match="selected config"):
        claim_holdout_result(
            lock,
            tmp_path / "result",
            selected_run_id="run-final-1",
            selected_config_id="cfg-b",
        )
    claim_holdout_result(
        lock,
        tmp_path / "result",
        selected_run_id="run-final-1",
        selected_config_id="cfg-a",
    )
    with pytest.raises(FileExistsError, match="already claimed"):
        claim_holdout_result(
            lock,
            tmp_path / "result",
            selected_run_id="run-final-1",
            selected_config_id="cfg-a",
        )


def test_holdout_claim_binds_canonical_result_and_selection_identity(
    tmp_path: Path,
) -> None:
    lock = tmp_path / "holdout.lock"
    result = tmp_path / "reports" / "final_holdout"
    acquire_holdout_lock(
        lock,
        "holdout-run",
        selected_config_id="cfg-a",
        result_path=result,
        selection_id="selection-a",
        selected_full_dev_run_id="full-dev-a",
    )
    record = read_holdout_lock_record(lock)
    assert record["result_path"] == str(result.resolve())
    assert record["selection_id"] == "selection-a"
    assert record["selected_full_dev_run_id"] == "full-dev-a"
    with pytest.raises(ValueError, match="canonical result"):
        claim_holdout_result(
            lock,
            tmp_path / "reports" / "alternate",
            selected_run_id="holdout-run",
            selected_config_id="cfg-a",
            selection_id="selection-a",
            selected_full_dev_run_id="full-dev-a",
        )
    with pytest.raises(ValueError, match="selection"):
        claim_holdout_result(
            lock,
            result,
            selected_run_id="holdout-run",
            selected_config_id="cfg-a",
            selection_id="selection-b",
            selected_full_dev_run_id="full-dev-a",
        )


def test_holdout_lock_integrity_rejects_tampering(tmp_path: Path) -> None:
    lock = tmp_path / "holdout.lock"
    acquire_holdout_lock(lock, "holdout-run", selected_config_id="cfg-a")
    payload = json.loads(lock.read_text(encoding="utf-8"))
    payload["selected_config_id"] = "cfg-b"
    lock.write_bytes(canonical_json(payload))
    with pytest.raises(ValueError, match="integrity"):
        read_holdout_lock_record(lock)


def test_holdout_lock_is_required_before_reading_holdout(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="holdout lock"):
        require_holdout_lock(tmp_path / "missing.lock")
    acquire_holdout_lock(tmp_path / "holdout.lock", "run-final-1")
    assert require_holdout_lock(tmp_path / "holdout.lock") == "run-final-1"


def test_holdout_requires_final_stage_and_one_configuration() -> None:
    with pytest.raises(ValueError, match="final_holdout"):
        validate_final_holdout("shard_screen", ["cfg-a"])
    with pytest.raises(ValueError, match="exactly one"):
        validate_final_holdout("final_holdout", ["cfg-a", "cfg-b"])
    validate_final_holdout("final_holdout", ["cfg-a"])


def test_non_dominated_selection_uses_native_recall_cost_latency_and_overlap() -> None:
    runs = [
        {
            "run_id": "cheap",
            "condition": "native",
            "recall": 0.80,
            "ci": (0.70, 0.90),
            "cost_usd": 1.0,
            "latency_ms": 10.0,
        },
        {
            "run_id": "accurate",
            "condition": "native",
            "recall": 0.90,
            "ci": (0.89, 0.91),
            "cost_usd": 2.0,
            "latency_ms": 20.0,
        },
        {
            "run_id": "oracle",
            "condition": "oracle_en",
            "recall": 0.99,
            "ci": (0.98, 1.0),
            "cost_usd": 0.1,
            "latency_ms": 1.0,
        },
    ]
    selected = select_non_dominated(runs)
    assert {run["run_id"] for run in selected} == {"cheap", "accurate"}


def test_selection_uses_query_condition_alias_and_stage_success_flag() -> None:
    assert_stage_ready(
        "shard_screen",
        {
            "fixture": {"success": True},
            "performance_sample": {"success": True},
        },
    )
    runs = [
        {
            "run_id": "native",
            "query_condition": "native",
            "native_dev_recall": 0.8,
            "cost_usd": 1.0,
            "latency_ms": 10.0,
        },
        {
            "run_id": "oracle",
            "query_condition": "oracle_en",
            "native_dev_recall": 1.0,
            "cost_usd": 0.1,
            "latency_ms": 1.0,
        },
    ]
    assert [run["run_id"] for run in select_non_dominated(runs)] == ["native"]


def test_selection_artifact_is_content_addressed_and_config_bound(
    tmp_path: Path,
) -> None:
    runs = [
        {
            "run_id": "native",
            "condition": "native",
            "recall": 0.8,
            "cost_usd": 1.0,
            "latency_ms": 10.0,
        }
    ]
    artifact = write_selection_artifact(
        tmp_path / "selection.json", runs, config_sha256="a" * 64
    )
    with pytest.raises(ValueError, match="config hash"):
        read_selection_artifact(artifact, config_sha256="b" * 64)
    selected = read_selection_artifact(artifact, config_sha256="a" * 64)
    assert selected["selected_config_id"] == "native"


def test_stage_record_rejects_stale_config_chain(tmp_path: Path) -> None:
    path = write_stage_record(
        tmp_path / "stage.json",
        stage="fixture",
        status="passed",
        config_sha256="a" * 64,
        run_id="run-a",
        development_qids=["1"],
        holdout_qids=["2"],
        upstream_manifest_ids=(),
    )
    with pytest.raises(ValueError, match="config hash"):
        assert_stage_ready(
            "shard_screen",
            [
                {"stage": "fixture", "status": "passed", "config_sha256": "b" * 64},
                {
                    "stage": "performance_sample",
                    "status": "passed",
                    "config_sha256": "b" * 64,
                },
            ],
            config_sha256="a" * 64,
        )
    assert path.exists()


def test_stage_record_revalidates_qid_hashes(tmp_path: Path) -> None:
    path = write_stage_record(
        tmp_path / "stage.json",
        stage="fixture",
        status="passed",
        config_sha256="a" * 64,
        run_id="run-a",
        development_qids=["1"],
        holdout_qids=["2"],
        upstream_manifest_ids=(),
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["development_qids"] = ["9"]
    body = dict(payload)
    body.pop("record_id")
    payload["record_id"] = hashlib.sha256(canonical_json(body)).hexdigest()
    path.write_bytes(canonical_json(payload))
    with pytest.raises(ValueError, match="qid hash"):
        from mast_retrieval.experiment import read_stage_record

        read_stage_record(path)


def test_stage_gate_rejects_a_disconnected_upstream_chain() -> None:
    records = [
        {
            "stage": "fixture",
            "status": "passed",
            "run_id": "fixture-a",
            "config_sha256": "a" * 64,
            "upstream_manifest_ids": [],
        },
        {
            "stage": "performance_sample",
            "status": "passed",
            "run_id": "perf-a",
            "config_sha256": "a" * 64,
            "upstream_manifest_ids": ["fixture-other"],
        },
    ]
    with pytest.raises(ValueError, match="upstream chain"):
        assert_stage_ready("shard_screen", records, config_sha256="a" * 64)


def test_stage_gate_rejects_changed_qid_partition() -> None:
    records = [
        {
            "stage": "fixture",
            "status": "passed",
            "run_id": "fixture-a",
            "config_sha256": "a" * 64,
            "development_qids": ["1"],
            "holdout_qids": ["2"],
        },
        {
            "stage": "performance_sample",
            "status": "passed",
            "run_id": "perf-a",
            "config_sha256": "a" * 64,
            "development_qids": ["1"],
            "holdout_qids": ["3"],
        },
    ]
    with pytest.raises(ValueError, match="qid split"):
        assert_stage_ready("shard_screen", records, config_sha256="a" * 64)
