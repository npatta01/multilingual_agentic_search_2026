from pathlib import Path

import pytest

from mast_retrieval.experiment import (
    acquire_holdout_lock,
    assert_stage_ready,
    require_holdout_lock,
    select_non_dominated,
    validate_final_holdout,
)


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
    acquire_holdout_lock(lock, "run-final-1")
    assert "run-final-1" in lock.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        acquire_holdout_lock(lock, "run-final-2")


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
