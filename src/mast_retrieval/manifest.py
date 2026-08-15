"""Immutable, content-addressed run metadata.

Manifests are deliberately metadata-only.  A run can point at private data by
hash, but it cannot accidentally serialize query, passage, corpus, or raw-log
content into a report that may later be copied out of the private artifact
root.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

_SCHEMA = "mast-run-manifest-v1"
_HEX64 = set("0123456789abcdef")
_FORBIDDEN_FIELDS = frozenset(
    {
        "text",
        "plaintext",
        "query",
        "queries",
        "query_text",
        "translated_text",
        "passage",
        "passages",
        "passage_text",
        "corpus",
        "corpus_text",
        "documents",
        "contents",
        "raw_log",
        "raw_logs",
        "logs",
    }
)
_PROVENANCE_MAPS = frozenset({"source_revisions", "model_revisions", "upstream_hashes"})


def _jsonable(value: Any) -> Any:
    """Convert mappings and paths to values accepted by ``json.dumps``."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"manifest value is not JSON serializable: {type(value).__name__}")


def _validate_safe(value: Any, *, path: str = "", parent: str = "") -> None:
    """Reject plaintext-bearing field names recursively.

    Revision dictionaries are keyed by human-friendly source/model names; a
    source named ``corpus`` is metadata and is therefore exempt from the
    generic field-name denylist.
    """

    if isinstance(value, Mapping):
        for key, item in value.items():
            name = str(key)
            normalized = name.casefold().replace("-", "_")
            if parent not in _PROVENANCE_MAPS and (
                normalized in _FORBIDDEN_FIELDS
                or normalized.startswith("plaintext_")
                or normalized.startswith("raw_log")
                or normalized.endswith("_plaintext")
            ):
                location = f"{path}.{name}" if path else name
                raise ValueError(f"plaintext field is not permitted: {location}")
            child_path = f"{path}.{name}" if path else name
            _validate_safe(item, path=child_path, parent=normalized)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _validate_safe(item, path=f"{path}[{index}]", parent=parent)


def canonical_json(value: Any) -> bytes:
    """Return deterministic UTF-8 JSON suitable for hashing and storage."""

    normalized = _jsonable(value)
    _validate_safe(normalized)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    """Hash a canonical JSON value."""

    return hashlib.sha256(canonical_json(value)).hexdigest()


def _validate_digest(value: str, name: str, *, length: int = 64) -> None:
    if not isinstance(value, str) or len(value) != length:
        raise ValueError(f"{name} must be a {length}-character hexadecimal digest")
    if any(character not in _HEX64 for character in value.casefold()):
        raise ValueError(f"{name} must be a {length}-character hexadecimal digest")


def _as_mapping(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return {str(key): _jsonable(item) for key, item in (value or {}).items()}


def _freeze(value: Any) -> Any:
    """Recursively freeze mappings and collection values."""

    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze(item) for key, item in value.items()}
        )
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _reject_unresolved(value: Any, field_name: str) -> None:
    if isinstance(value, Mapping):
        for _key, item in value.items():
            _reject_unresolved(item, field_name)
    elif isinstance(value, (tuple, list, set)):
        for item in value:
            _reject_unresolved(item, field_name)
    elif isinstance(value, str) and "unresolved" in value.casefold():
        raise ValueError(f"{field_name} provenance cannot be unresolved")


@dataclass(frozen=True, slots=True)
class RunManifest:
    """The immutable provenance record for one stage execution."""

    schema: str
    run_id: str
    stage: str
    command: str
    git_commit: str
    git_dirty: bool
    config_sha256: str
    dependency_lock_sha256: str
    source_revisions: Mapping[str, str]
    model_revisions: Mapping[str, str]
    seeds: Mapping[str, int | str]
    timings: Mapping[str, float]
    gpu_hours: float
    cost_usd: float
    hardware: Mapping[str, Any]
    container: Mapping[str, Any]
    upstream_hashes: Mapping[str, str]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "source_revisions",
            "model_revisions",
            "seeds",
            "timings",
            "hardware",
            "container",
            "upstream_hashes",
            "extra",
        ):
            object.__setattr__(self, name, _freeze(getattr(self, name)))

    @classmethod
    def create(
        cls,
        *,
        stage: str,
        command: str,
        git_commit: str,
        git_dirty: bool,
        config_sha256: str,
        dependency_lock_sha256: str,
        source_revisions: Mapping[str, str],
        model_revisions: Mapping[str, str],
        seeds: Mapping[str, int | str],
        timings: Mapping[str, float],
        gpu_hours: float,
        cost_usd: float,
        hardware: Mapping[str, Any],
        container: Mapping[str, Any],
        upstream_hashes: Mapping[str, str],
        extra: Mapping[str, Any] | None = None,
    ) -> RunManifest:
        """Validate metadata and derive the run ID from its canonical payload."""

        if not stage or not isinstance(stage, str):
            raise ValueError("stage is required")
        if not command or not isinstance(command, str):
            raise ValueError("command is required")
        if not isinstance(git_commit, str) or len(git_commit) != 40:
            raise ValueError("git_commit must be a 40-character revision")
        _validate_digest(config_sha256, "config_sha256")
        _validate_digest(dependency_lock_sha256, "dependency_lock_sha256")
        if not source_revisions:
            raise ValueError("source revisions are required")
        if not model_revisions:
            raise ValueError("model revisions are required")
        _reject_unresolved(model_revisions, "model")
        if not hardware:
            raise ValueError("hardware metadata is required")
        if not container:
            raise ValueError("container metadata is required")
        _reject_unresolved(container, "container")
        if type(git_dirty) is not bool:
            raise ValueError("git_dirty must be a boolean")
        if float(gpu_hours) < 0 or float(cost_usd) < 0:
            raise ValueError("gpu_hours and cost_usd must be non-negative")

        payload: dict[str, Any] = {
            "schema": _SCHEMA,
            "stage": stage,
            "command": command,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "config_sha256": config_sha256,
            "dependency_lock_sha256": dependency_lock_sha256,
            "source_revisions": _as_mapping(source_revisions),
            "model_revisions": _as_mapping(model_revisions),
            "seeds": _as_mapping(seeds),
            "timings": _as_mapping(timings),
            "gpu_hours": float(gpu_hours),
            "cost_usd": float(cost_usd),
            "hardware": _as_mapping(hardware),
            "container": _as_mapping(container),
            "upstream_hashes": _as_mapping(upstream_hashes),
            "extra": _as_mapping(extra),
        }
        run_id = sha256_json(payload)
        return cls(
            schema=_SCHEMA,
            run_id=run_id,
            stage=stage,
            command=command,
            git_commit=git_commit,
            git_dirty=git_dirty,
            config_sha256=config_sha256,
            dependency_lock_sha256=dependency_lock_sha256,
            source_revisions=_as_mapping(source_revisions),
            model_revisions=_as_mapping(model_revisions),
            seeds=_as_mapping(seeds),
            timings=_as_mapping(timings),
            gpu_hours=float(gpu_hours),
            cost_usd=float(cost_usd),
            hardware=_as_mapping(hardware),
            container=_as_mapping(container),
            upstream_hashes=_as_mapping(upstream_hashes),
            extra=_as_mapping(extra),
        )

    @property
    def payload(self) -> dict[str, Any]:
        """Return the hash input, excluding the derived run ID."""

        return {
            "schema": self.schema,
            "stage": self.stage,
            "command": self.command,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "config_sha256": self.config_sha256,
            "dependency_lock_sha256": self.dependency_lock_sha256,
            "source_revisions": dict(self.source_revisions),
            "model_revisions": dict(self.model_revisions),
            "seeds": dict(self.seeds),
            "timings": dict(self.timings),
            "gpu_hours": self.gpu_hours,
            "cost_usd": self.cost_usd,
            "hardware": dict(self.hardware),
            "container": dict(self.container),
            "upstream_hashes": dict(self.upstream_hashes),
            "extra": dict(self.extra),
        }

    @property
    def manifest_sha256(self) -> str:
        """Alias used by artifact consumers that call the ID a manifest hash."""

        return self.run_id

    def to_dict(self) -> dict[str, Any]:
        result = dict(self.payload)
        result["run_id"] = self.run_id
        return result

    def assert_resume_compatible(self, upstream_hashes: Mapping[str, str]) -> None:
        expected = dict(self.upstream_hashes)
        actual = {str(key): str(value) for key, value in upstream_hashes.items()}
        if actual != expected:
            raise ValueError("upstream hash mismatch; refusing to resume run")

    def assert_integrity(self) -> None:
        if sha256_json(self.payload) != self.run_id:
            raise ValueError("manifest content hash does not match run_id")


def _manifest_from_dict(payload: Mapping[str, Any]) -> RunManifest:
    required = {
        "schema",
        "run_id",
        "stage",
        "command",
        "git_commit",
        "git_dirty",
        "config_sha256",
        "dependency_lock_sha256",
        "source_revisions",
        "model_revisions",
        "seeds",
        "timings",
        "gpu_hours",
        "cost_usd",
        "hardware",
        "container",
        "upstream_hashes",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"manifest missing fields: {', '.join(sorted(missing))}")
    extra = payload.get("extra", {})
    if not isinstance(extra, Mapping):
        raise ValueError("manifest extra must be an object")
    result = RunManifest.create(
        stage=str(payload["stage"]),
        command=str(payload["command"]),
        git_commit=str(payload["git_commit"]),
        git_dirty=payload["git_dirty"],
        config_sha256=str(payload["config_sha256"]),
        dependency_lock_sha256=str(payload["dependency_lock_sha256"]),
        source_revisions=payload["source_revisions"],
        model_revisions=payload["model_revisions"],
        seeds=payload["seeds"],
        timings=payload["timings"],
        gpu_hours=float(payload["gpu_hours"]),
        cost_usd=float(payload["cost_usd"]),
        hardware=payload["hardware"],
        container=payload["container"],
        upstream_hashes=payload["upstream_hashes"],
        extra=extra,
    )
    if payload["schema"] != result.schema or payload["run_id"] != result.run_id:
        raise ValueError("manifest content hash does not match run_id")
    return result


def write_manifest(path: Path, manifest: RunManifest) -> Path:
    """Write one canonical manifest without permitting mutation in place."""

    manifest.assert_integrity()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical_json(manifest.to_dict())
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError:
        if path.read_bytes() == data:
            return path
        raise ValueError(
            "manifest path already contains different immutable content"
        ) from None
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


def read_manifest(path: Path) -> RunManifest:
    """Load and verify a canonical manifest."""

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("could not read run manifest") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("run manifest must be a JSON object")
    return _manifest_from_dict(payload)


create_manifest = RunManifest.create
create_run_manifest = RunManifest.create
validate_manifest = read_manifest
