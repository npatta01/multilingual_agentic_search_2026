"""Stage gates, configuration selection, and one-shot holdout protection."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.manifest import canonical_json

_STAGES = (
    "fixture",
    "performance_sample",
    "shard_screen",
    "full_dev",
    "final_holdout",
)
_SUCCESS = frozenset(
    {"passed", "success", "succeeded", "complete", "completed", "ok"}
)
_SELECTION_SCHEMA = "mast-selection-v1"
_STAGE_RECORD_SCHEMA = "mast-stage-record-v1"
_HOLDOUT_LOCK_SCHEMA = "mast-holdout-lock-v1"


def _value(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _is_successful(record: Any) -> bool:
    return (
        str(_value(record, "status", "")) in _SUCCESS
        or bool(_value(record, "success", False))
        or str(_value(record, "result", "")) in _SUCCESS
    )


def _successful(
    records: Iterable[Any], stage: str, config_sha256: str | None = None
) -> bool:
    return any(
        str(_value(record, "stage", "")) == stage
        and (
            config_sha256 is None
            or str(_value(record, "config_sha256", "")) == config_sha256
        )
        and _is_successful(record)
        for record in records
    )


def assert_stage_ready(
    stage: str,
    completed_runs: Iterable[Any],
    *,
    config_sha256: str | None = None,
) -> None:
    """Reject a stage until all prerequisite evidence is successful."""

    if stage not in _STAGES:
        raise ValueError(f"unknown experiment stage: {stage}")
    if stage != "fixture" and not isinstance(config_sha256, str):
        raise ValueError("config hash is required for non-fixture stages")
    if config_sha256 is not None and (
        len(config_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in config_sha256.lower()
        )
    ):
        raise ValueError("config hash is malformed")
    if isinstance(completed_runs, Mapping):
        records = tuple(
            {"stage": stage_name, **value}
            if isinstance(value, Mapping)
            else {"stage": stage_name, "status": value}
            for stage_name, value in completed_runs.items()
        )
    else:
        records = tuple(completed_runs)
    prerequisites = {
        "fixture": (),
        "performance_sample": ("fixture",),
        "shard_screen": ("fixture", "performance_sample"),
        "full_dev": ("fixture", "performance_sample", "shard_screen"),
        "final_holdout": (
            "fixture",
            "performance_sample",
            "shard_screen",
            "full_dev",
        ),
    }[stage]
    if config_sha256 is not None:
        stale = [
            required
            for required in prerequisites
            if any(
                str(_value(record, "stage", "")) == required
                and str(_value(record, "config_sha256", "")) != config_sha256
                for record in records
            )
        ]
        if stale:
            raise ValueError(
                f"stage record config hash mismatch for {', '.join(stale)}"
            )
        successful_by_stage: dict[str, Any] = {}
        for required in prerequisites:
            successful_by_stage[required] = next(
                (
                    record
                    for record in records
                    if str(_value(record, "stage", "")) == required
                    and str(_value(record, "config_sha256", "")) == config_sha256
                    and _is_successful(record)
                ),
                None,
            )
        for index, required in enumerate(prerequisites):
            current = successful_by_stage.get(required)
            if current is None or index == 0:
                continue
            upstream = _value(current, "upstream_manifest_ids")
            if upstream is None:
                continue
            previous_ids = {
                str(_value(successful_by_stage[item], "run_id", ""))
                for item in prerequisites[:index]
                if successful_by_stage.get(item) is not None
            }
            if not previous_ids.issubset({str(item) for item in upstream}):
                raise ValueError(f"stage record upstream chain mismatch for {required}")
        non_fixture_records = [
            successful_by_stage[required]
            for required in prerequisites
            if required != "fixture" and successful_by_stage.get(required) is not None
        ]
        split_records = [
            successful_by_stage[required]
            for required in prerequisites
            if required != "fixture"
            and successful_by_stage.get(required) is not None
            and _value(successful_by_stage[required], "development_qids") is not None
        ]
        if non_fixture_records:
            if len(split_records) != len(non_fixture_records):
                raise ValueError("stage qid split provenance is incomplete")
            expected_split: tuple[tuple[str, ...], tuple[str, ...]] | None = None
            for record in split_records:
                development = tuple(
                    str(item)
                    for item in _value(record, "development_qids", ())
                )
                holdout = tuple(
                    str(item) for item in _value(record, "holdout_qids", ())
                )
                for values, key in (
                    (development, "development_qids"),
                    (holdout, "holdout_qids"),
                ):
                    hash_value = _value(record, f"{key}_sha256")
                    expected_hash = hashlib.sha256(
                        canonical_json(list(values))
                    ).hexdigest()
                    if hash_value != expected_hash:
                        raise ValueError(f"stage qid split hash mismatch: {key}")
                split = (development, holdout)
                if expected_split is None:
                    expected_split = split
                elif split != expected_split:
                    raise ValueError(
                        "stage qid split mismatch across prerequisite chain"
                    )
    missing = [
        required
        for required in prerequisites
        if not _successful(records, required, config_sha256)
    ]
    if missing:
        raise ValueError(
            f"stage {stage} is gated; successful {', '.join(missing)} run(s) required"
        )


def stage_ready(
    stage: str,
    completed_runs: Iterable[Any],
    *,
    config_sha256: str | None = None,
) -> bool:
    try:
        assert_stage_ready(stage, completed_runs, config_sha256=config_sha256)
    except ValueError:
        return False
    return True


def assert_holdout_allowed(stage: str) -> None:
    if stage != "final_holdout":
        raise ValueError("holdout is locked outside final_holdout stage")


def validate_final_holdout(
    stage: str,
    selected_configurations: Sequence[Any],
    *,
    config_sha256: str | None = None,
    stage_records: Iterable[Any] | None = None,
) -> None:
    """Require exactly one selected full-corpus configuration for holdout."""

    assert_holdout_allowed(stage)
    if len(selected_configurations) != 1:
        raise ValueError("final holdout requires exactly one selected configuration")
    if not isinstance(config_sha256, str):
        raise ValueError("config hash is required for final holdout")
    if stage_records is None:
        raise ValueError("stage records are required for final holdout")
    assert_stage_ready(
        "final_holdout", stage_records, config_sha256=config_sha256
    )


def acquire_holdout_lock(
    path: Path,
    selected_run_id: str,
    *,
    selected_config_id: str | None = None,
    result_path: Path | None = None,
    selection_id: str | None = None,
    selected_full_dev_run_id: str | None = None,
) -> Path:
    """Atomically reserve the holdout and record the selected final run ID.

    ``O_EXCL`` makes simultaneous workers fail closed.  A result path can be
    supplied by callers that use a separate result artifact; an existing
    result is treated as evidence that the one-shot evaluation already ran.
    """

    if not selected_run_id or not isinstance(selected_run_id, str):
        raise ValueError("selected final run ID is required")
    lock = Path(path)
    if result_path is not None and (
        Path(result_path) / "holdout-result.json"
    ).exists():
        raise FileExistsError("holdout result already exists; refusing a second run")
    lock.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": _HOLDOUT_LOCK_SCHEMA,
        "selected_final_run_id": selected_run_id,
        "selected_run_id": selected_run_id,
        "selected_config_id": selected_config_id,
        "selected_full_dev_run_id": selected_full_dev_run_id,
        "selection_id": selection_id,
        "result_path": (
            str(Path(result_path).resolve()) if result_path is not None else None
        ),
    }
    payload["integrity_sha256"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    data = canonical_json(payload)
    try:
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            lock.unlink()
        except OSError:
            pass
        raise
    return lock


def read_holdout_lock(path: Path) -> str:
    return str(read_holdout_lock_record(path)["selected_final_run_id"])


def read_holdout_lock_record(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("holdout lock is unreadable") from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != _HOLDOUT_LOCK_SCHEMA
    ):
        raise ValueError("invalid holdout lock")
    integrity = payload.get("integrity_sha256")
    body = dict(payload)
    body.pop("integrity_sha256", None)
    if not isinstance(integrity, str) or integrity != hashlib.sha256(
        canonical_json(body)
    ).hexdigest():
        raise ValueError("holdout lock integrity check failed")
    run_id = payload.get("selected_final_run_id", payload.get("selected_run_id"))
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("holdout lock has no selected final run ID")
    result = dict(payload)
    result["selected_final_run_id"] = run_id
    return result


def require_holdout_lock(path: Path) -> str:
    """Fail closed when a caller tries to read holdout results too early."""

    if not Path(path).is_file():
        raise PermissionError("holdout lock is required before reading holdout results")
    return read_holdout_lock(path)


def claim_holdout_result(
    lock_path: Path,
    result_dir: Path,
    *,
    selected_run_id: str,
    selected_config_id: str,
    selection_id: str | None = None,
    selected_full_dev_run_id: str | None = None,
) -> Path:
    """Exclusively reserve final-result creation for the locked selection."""

    lock = read_holdout_lock_record(lock_path)
    if lock["selected_final_run_id"] != selected_run_id:
        raise ValueError("selected run does not match holdout lock")
    locked_config = lock.get("selected_config_id")
    if locked_config != selected_config_id:
        raise ValueError("selected config does not match holdout lock")
    result_root = Path(result_dir)
    locked_result = lock.get("result_path")
    if locked_result is not None and str(result_root.resolve()) != locked_result:
        raise ValueError("holdout result must use the canonical result path")
    locked_selection = lock.get("selection_id")
    if locked_selection is not None and locked_selection != selection_id:
        raise ValueError("selection artifact does not match holdout lock")
    locked_full_dev = lock.get("selected_full_dev_run_id")
    if locked_full_dev is not None and locked_full_dev != selected_full_dev_run_id:
        raise ValueError("selected full-dev run does not match holdout lock")
    result_root.mkdir(parents=True, exist_ok=True)
    claim = result_root / ".holdout-result.claim"
    payload = {
        "schema": "mast-holdout-result-claim-v1",
        "selected_final_run_id": selected_run_id,
        "selected_config_id": selected_config_id,
        "selected_full_dev_run_id": selected_full_dev_run_id,
        "selection_id": selection_id,
        "lock_integrity_sha256": lock["integrity_sha256"],
    }
    return _exclusive_json(claim, payload, already_message="already claimed")


def _exclusive_json(
    path: Path, payload: Mapping[str, Any], *, already_message: str
) -> Path:
    data = canonical_json(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(f"holdout result {already_message}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    return path


def finalize_holdout_result(
    claim_path: Path,
    artifacts: Mapping[str, Path],
    *,
    expected_artifacts: Mapping[str, tuple[Path, str]] | None = None,
) -> Path:
    """Atomically publish one immutable result marker after artifact writes."""

    claim = Path(claim_path)
    if not claim.is_file():
        raise ValueError("holdout result claim is required")
    expected = dict(expected_artifacts or {})
    if not set(expected).issubset(artifacts):
        raise ValueError("expected holdout artifact is absent from finalization")
    checksums: dict[str, str] = {}
    for name, artifact in sorted(artifacts.items()):
        value = Path(artifact)
        if not value.is_file():
            raise ValueError(f"holdout artifact is missing: {name}")
        digest = hashlib.sha256(value.read_bytes()).hexdigest()
        if name in expected:
            expected_path, expected_digest = expected[name]
            if value.resolve() != Path(expected_path).resolve():
                raise ValueError(f"holdout artifact path mismatch: {name}")
            if digest != expected_digest:
                raise ValueError(f"holdout artifact checksum mismatch: {name}")
        checksums[str(name)] = digest
    marker = claim.parent / "holdout-result.json"
    payload = {
        "schema": "mast-holdout-result-v1",
        "claim_sha256": hashlib.sha256(claim.read_bytes()).hexdigest(),
        "artifacts": checksums,
    }
    return _exclusive_json(marker, payload, already_message="already finalized")


def _recall(record: Any) -> float:
    for name in (
        "native_dev_recall",
        "native_evidence_recall",
        "evidence_recall",
        "recall",
        "metric",
    ):
        value = _value(record, name)
        if value is not None:
            return float(value)
    raise ValueError("selection run has no native development recall")


def _interval(record: Any, estimate: float) -> tuple[float, float]:
    for name in ("native_dev_recall_ci", "recall_ci", "ci", "interval"):
        value = _value(record, name)
        if value is not None:
            if isinstance(value, Mapping):
                lower = value.get("lower", value.get("low", estimate))
                upper = value.get("upper", value.get("high", estimate))
                return float(lower), float(upper)
            values = tuple(value)
            if len(values) == 2:
                return float(values[0]), float(values[1])
    lower = _value(record, "recall_lower")
    upper = _value(record, "recall_upper")
    if lower is not None and upper is not None:
        return float(lower), float(upper)
    return estimate, estimate


def _cost(record: Any) -> float:
    for name in ("cost_usd", "cost", "measured_cost_usd"):
        value = _value(record, name)
        if value is not None:
            return float(value)
    return float("inf")


def _latency(record: Any) -> float:
    for name in ("latency_ms", "measured_latency_ms", "latency"):
        value = _value(record, name)
        if value is not None:
            return float(value)
    seconds = _value(record, "latency_seconds")
    return float(seconds) * 1000 if seconds is not None else float("inf")


def _overlaps(first: tuple[float, float], second: tuple[float, float]) -> bool:
    return max(first[0], second[0]) <= min(first[1], second[1])


def _run_identifier(record: Any) -> str:
    value = _value(record, "run_id", _value(record, "config_id"))
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise ValueError("selection run must have a bounded run/config identifier")
    if len(value) > 128:
        raise ValueError("selection run identifier is too long")
    return value


def _selection_stage_records(
    stage_records: Iterable[Any],
) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    for value in stage_records:
        if isinstance(value, (str, Path)):
            record = read_stage_record(Path(value))
        elif isinstance(value, Mapping):
            record = dict(value)
        else:
            record = {
                name: getattr(value, name)
                for name in (
                    "schema",
                    "record_id",
                    "stage",
                    "status",
                    "result",
                    "success",
                    "config_sha256",
                    "run_id",
                    "development_qids",
                    "holdout_qids",
                    "development_qids_sha256",
                    "holdout_qids_sha256",
                    "upstream_manifest_ids",
                )
                if hasattr(value, name)
            }
        records.append(record)
    return tuple(records)


def _validate_selection_stage_chain(
    stage_records: Iterable[Any], config_sha256: str
) -> tuple[dict[str, Any], ...]:
    records = _selection_stage_records(stage_records)
    assert_stage_ready("final_holdout", records, config_sha256=config_sha256)
    successful_runs: set[tuple[str, str]] = set()
    for record in records:
        if record.get("schema") != _STAGE_RECORD_SCHEMA:
            raise ValueError("selection stage record is not content-addressed")
        record_id = record.get("record_id")
        body = dict(record)
        body.pop("record_id", None)
        if record_id != hashlib.sha256(canonical_json(body)).hexdigest():
            raise ValueError("selection stage record content hash mismatch")
        if _is_successful(record):
            stage_run = (str(record.get("stage")), str(record.get("run_id")))
            if stage_run in successful_runs:
                raise ValueError(
                    f"duplicate successful {stage_run[0]} stage record for run"
                )
            successful_runs.add(stage_run)
    return records


def _bind_selection_candidates(
    candidates: Sequence[Mapping[str, Any]],
    stage_records: Iterable[Any],
    config_sha256: str,
    *,
    require_artifact_fields: bool,
) -> list[dict[str, Any]]:
    records = _validate_selection_stage_chain(stage_records, config_sha256)
    full_dev = {
        str(record.get("run_id")): record
        for record in records
        if record.get("stage") == "full_dev"
        and str(record.get("config_sha256")) == config_sha256
        and _is_successful(record)
    }
    if not full_dev:
        raise ValueError("selection requires a successful full_dev stage record")
    bound: list[dict[str, Any]] = []
    for candidate in candidates:
        run_id = candidate.get("run_id")
        record = full_dev.get(str(run_id))
        if record is None:
            raise ValueError("selection run has no matching full_dev stage record")
        config_id = candidate.get("config_id")
        record_config_id = record.get("config_id")
        if record_config_id is not None and record_config_id != config_id:
            raise ValueError("selection config ID does not match full_dev stage record")
        expected = {
            "stage_record_id": record["record_id"],
            "development_qids_sha256": record["development_qids_sha256"],
            "holdout_qids_sha256": record["holdout_qids_sha256"],
        }
        if require_artifact_fields:
            for key, value in expected.items():
                if candidate.get(key) != value:
                    raise ValueError(f"selection {key} does not match stage record")
        bound.append({**dict(candidate), **expected})
    return bound


def write_selection_artifact(
    path: Path,
    runs: Sequence[Any],
    *,
    config_sha256: str,
    stage: str = "full_dev",
    stage_records: Iterable[Any],
) -> Path:
    """Persist the deterministic frontier that final holdout must consume."""

    if stage != "full_dev":
        raise ValueError("selection artifacts must come from full_dev")
    if len(config_sha256) != 64:
        raise ValueError("selection config hash is malformed")
    selected = select_non_dominated(runs)
    candidates: list[dict[str, Any]] = []
    for run in selected:
        identifier = _run_identifier(run)
        candidates.append(
            {
                "run_id": str(_value(run, "run_id", identifier)),
                "config_id": str(_value(run, "config_id", identifier)),
                "condition": "native",
                "recall": _recall(run),
                "cost_usd": _cost(run),
                "latency_ms": _latency(run),
            }
        )
    candidates = _bind_selection_candidates(
        candidates,
        stage_records,
        config_sha256,
        require_artifact_fields=False,
    )
    payload: dict[str, Any] = {
        "schema": _SELECTION_SCHEMA,
        "stage": stage,
        "config_sha256": config_sha256,
        "selected": candidates,
    }
    payload["selection_id"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    return _exclusive_json(Path(path), payload, already_message="already exists")


def read_selection_artifact(
    path: Path,
    *,
    config_sha256: str,
    stage_records: Iterable[Any],
) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("selection artifact is unreadable") from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != _SELECTION_SCHEMA:
        raise ValueError("invalid selection artifact")
    if payload.get("stage") != "full_dev":
        raise ValueError("selection artifact must be full_dev")
    if payload.get("config_sha256") != config_sha256:
        raise ValueError("selection config hash mismatch")
    body = dict(payload)
    selection_id = body.pop("selection_id", None)
    expected = hashlib.sha256(canonical_json(body)).hexdigest()
    if selection_id != expected:
        raise ValueError("selection artifact content hash mismatch")
    body["selection_id"] = selection_id
    selected = body.get("selected")
    if not isinstance(selected, list) or not all(
        isinstance(item, Mapping) for item in selected
    ):
        raise ValueError("selection artifact selected records are malformed")
    body["selected"] = _bind_selection_candidates(
        selected,
        stage_records,
        config_sha256,
        require_artifact_fields=True,
    )
    selected = body["selected"]
    if len(selected) == 1:
        body["selected_config_id"] = str(selected[0].get("config_id", ""))
        body["selected_run_id"] = str(selected[0].get("run_id", ""))
    return body


def write_stage_record(
    path: Path,
    *,
    stage: str,
    status: str,
    config_sha256: str,
    run_id: str,
    development_qids: Sequence[str],
    holdout_qids: Sequence[str],
    upstream_manifest_ids: Sequence[str],
) -> Path:
    """Write an immutable stage record with exact split provenance."""

    if not config_sha256 or len(config_sha256) != 64:
        raise ValueError("stage config hash is malformed")
    development = tuple(sorted(str(qid) for qid in development_qids))
    holdout = tuple(sorted(str(qid) for qid in holdout_qids))
    if set(development) & set(holdout):
        raise ValueError("development and holdout qid lists overlap")
    payload: dict[str, Any] = {
        "schema": _STAGE_RECORD_SCHEMA,
        "stage": stage,
        "status": status,
        "config_sha256": config_sha256,
        "run_id": run_id,
        "development_qids": list(development),
        "holdout_qids": list(holdout),
        "development_qids_sha256": hashlib.sha256(
            canonical_json(list(development))
        ).hexdigest(),
        "holdout_qids_sha256": hashlib.sha256(
            canonical_json(list(holdout))
        ).hexdigest(),
        "upstream_manifest_ids": sorted(str(item) for item in upstream_manifest_ids),
    }
    payload["record_id"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    return _exclusive_json(Path(path), payload, already_message="already exists")


def read_stage_record(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("stage record is unreadable") from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != _STAGE_RECORD_SCHEMA
    ):
        raise ValueError("invalid stage record")
    body = dict(payload)
    record_id = body.pop("record_id", None)
    if record_id != hashlib.sha256(canonical_json(body)).hexdigest():
        raise ValueError("stage record content hash mismatch")
    for key in ("development_qids", "holdout_qids"):
        values = body.get(key)
        if not isinstance(values, list) or any(
            not isinstance(item, str) for item in values
        ):
            raise ValueError("stage record qid lists are malformed")
        hash_key = f"{key}_sha256"
        expected_hash = hashlib.sha256(canonical_json(values)).hexdigest()
        if body.get(hash_key) != expected_hash:
            raise ValueError(f"stage record qid hash mismatch: {key}")
    body["record_id"] = record_id
    return body


def _dominates(first: Any, second: Any) -> bool:
    first_recall, second_recall = _recall(first), _recall(second)
    first_ci = _interval(first, first_recall)
    second_ci = _interval(second, second_recall)
    # If quality intervals overlap, the evidence does not justify dropping
    # either candidate even when point estimates differ.
    if _overlaps(first_ci, second_ci):
        return False
    first_cost, second_cost = _cost(first), _cost(second)
    first_latency, second_latency = _latency(first), _latency(second)
    no_worse = (
        first_recall >= second_recall
        and first_cost <= second_cost
        and first_latency <= second_latency
    )
    strict = (
        first_recall > second_recall
        or first_cost < second_cost
        or first_latency < second_latency
    )
    return no_worse and strict


def select_non_dominated(runs: Sequence[Any]) -> tuple[Any, ...]:
    """Return native-development candidates on the measured quality frontier.

    Oracle and MT diagnostic conditions never participate in selection.  Cost
    and latency are minimised; native evidence Recall is maximised.  A
    confidence-interval overlap preserves both candidates for review.
    """

    candidates = tuple(
        run
        for run in runs
        if str(
            _value(run, "condition", _value(run, "query_condition", "native"))
        )
        == "native"
        and str(_value(run, "partition", _value(run, "split", "development")))
        in {"development", "dev", "native_development"}
    )
    if not candidates:
        return ()
    selected: list[Any] = []
    for candidate in candidates:
        if any(
            _dominates(other, candidate)
            for other in candidates
            if other is not candidate
        ):
            continue
        selected.append(candidate)
    return tuple(selected)


# Explicit aliases make the gate easy to discover for CLI and batch callers.
require_stage = assert_stage_ready
lock_holdout = acquire_holdout_lock
stage_gate = assert_stage_ready
ensure_holdout_once = acquire_holdout_lock
