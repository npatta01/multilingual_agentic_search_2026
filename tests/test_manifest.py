from pathlib import Path

import pytest

from mast_retrieval.manifest import (
    RunManifest,
    canonical_json,
    read_manifest,
    write_manifest,
)


def manifest(**overrides: object) -> RunManifest:
    values: dict[str, object] = {
        "stage": "shard_screen",
        "command": "mast-retrieval run-stage --stage shard_screen",
        "git_commit": "a" * 40,
        "git_dirty": False,
        "config_sha256": "b" * 64,
        "dependency_lock_sha256": "c" * 64,
        "source_revisions": {"corpus": "d" * 40},
        "model_revisions": {"encoder": "e" * 40},
        "seeds": {"split": 7},
        "timings": {"elapsed_seconds": 1.25},
        "gpu_hours": 0.0,
        "cost_usd": 0.0,
        "hardware": {"device": "cpu", "host": "test"},
        "container": {"image_digest": "sha256:" + "f" * 64},
        "upstream_hashes": {"passages": "1" * 64},
    }
    values.update(overrides)
    return RunManifest.create(**values)  # type: ignore[arg-type]


def test_canonical_json_is_stable_and_content_addressed(tmp_path: Path) -> None:
    first = manifest()
    second = manifest()
    assert first.run_id == second.run_id
    assert canonical_json(first.payload) == canonical_json(second.payload)

    path = write_manifest(tmp_path / "run-manifest.json", first)
    loaded = read_manifest(path)
    assert loaded.run_id == first.run_id
    assert path.read_bytes() == canonical_json(loaded.to_dict())


def test_resume_rejects_changed_upstream_hash() -> None:
    run = manifest()
    with pytest.raises(ValueError, match="upstream hash mismatch"):
        run.assert_resume_compatible({"passages": "2" * 64})


def test_required_provenance_fields_are_enforced() -> None:
    with pytest.raises(ValueError, match="hardware"):
        manifest(hardware={})
    with pytest.raises(ValueError, match="container"):
        manifest(container={})
    with pytest.raises(ValueError, match="model"):
        manifest(model_revisions={})


def test_recursive_plaintext_field_denylist() -> None:
    with pytest.raises(ValueError, match="plaintext field"):
        manifest(extra={"nested": {"query_text": "secret"}})
    with pytest.raises(ValueError, match="plaintext field"):
        manifest(extra={"nested": {"queries": ["secret"]}})


def test_nested_manifest_values_are_deeply_frozen_and_hash_is_rechecked(
    tmp_path: Path,
) -> None:
    run = manifest(extra={"nested": {"items": [1, 2]}})
    with pytest.raises(TypeError):
        run.extra["nested"]["items"] += (3,)  # type: ignore[index]

    object.__setattr__(run, "run_id", "0" * 64)
    with pytest.raises(ValueError, match="content hash"):
        write_manifest(tmp_path / "stale.json", run)


def test_unresolved_runtime_provenance_is_rejected() -> None:
    with pytest.raises(ValueError, match="unresolved"):
        manifest(model_revisions={"encoder": "unresolved"})
