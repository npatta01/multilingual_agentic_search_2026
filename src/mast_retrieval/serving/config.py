"""Strict serving configuration and request-level depth resolution."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from mast_retrieval.serving.contracts import SearchOptionsRequest, SearchRequest

_SCHEMA = "mast-serving-v1"


class ConfigError(ValueError):
    def __init__(self, code: str, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True, slots=True)
class RetrieverConfig:
    kind: Literal["semantic", "lexical"]
    k1: float = 1.5
    b: float = 0.75

    def fingerprint(self) -> str:
        return _sha256({"kind": self.kind, "k1": self.k1, "b": self.b})


@dataclass(frozen=True, slots=True)
class StageDepths:
    candidate_documents: Mapping[str, int]
    passages_per_candidate_document: int
    candidate_passages_for_ranking: int
    result_documents: int
    result_passages_per_document: int


@dataclass(frozen=True, slots=True)
class SearchProfile(StageDepths):
    name: str
    fusion: Literal["rrf", "none"]


@dataclass(frozen=True, slots=True)
class ResolvedSearchOptions(StageDepths):
    profile: str
    fusion: Literal["rrf", "none"]

    @classmethod
    def from_profile(cls, profile: SearchProfile) -> ResolvedSearchOptions:
        return cls(
            candidate_documents=profile.candidate_documents,
            passages_per_candidate_document=profile.passages_per_candidate_document,
            candidate_passages_for_ranking=profile.candidate_passages_for_ranking,
            result_documents=profile.result_documents,
            result_passages_per_document=profile.result_passages_per_document,
            profile=profile.name,
            fusion=profile.fusion,
        )

    def with_overrides(self, request: SearchOptionsRequest) -> ResolvedSearchOptions:
        candidates = dict(self.candidate_documents)
        if request.candidate_documents is not None:
            candidates.update(request.candidate_documents)
        return replace(
            self,
            candidate_documents=MappingProxyType(candidates),
            passages_per_candidate_document=(
                request.passages_per_candidate_document
                if request.passages_per_candidate_document is not None
                else self.passages_per_candidate_document
            ),
            candidate_passages_for_ranking=(
                request.candidate_passages_for_ranking
                if request.candidate_passages_for_ranking is not None
                else self.candidate_passages_for_ranking
            ),
            result_documents=(
                request.result_documents
                if request.result_documents is not None
                else self.result_documents
            ),
            result_passages_per_document=(
                request.result_passages_per_document
                if request.result_passages_per_document is not None
                else self.result_passages_per_document
            ),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_documents": dict(self.candidate_documents),
            "passages_per_candidate_document": self.passages_per_candidate_document,
            "candidate_passages_for_ranking": self.candidate_passages_for_ranking,
            "result_documents": self.result_documents,
            "result_passages_per_document": self.result_passages_per_document,
        }

    def fingerprint(self) -> str:
        return _sha256(
            {"profile": self.profile, "fusion": self.fusion, **self.as_dict()}
        )


@dataclass(frozen=True, slots=True)
class ServingLimits:
    max_query_bytes: int
    max_request_bytes: int
    max_candidate_documents_per_retriever: int
    max_passages_per_candidate_document: int
    max_candidate_passages_for_ranking: int
    max_result_documents: int
    max_result_passages_per_document: int
    max_response_bytes: int
    default_read_tokens: int
    max_read_tokens: int
    max_reranker_tokens: int
    admission_timeout_ms: int
    search_deadline_ms: int
    read_deadline_ms: int

    def validate(self, options: ResolvedSearchOptions) -> None:
        values = {
            "passages_per_candidate_document": (
                options.passages_per_candidate_document,
                self.max_passages_per_candidate_document,
            ),
            "candidate_passages_for_ranking": (
                options.candidate_passages_for_ranking,
                self.max_candidate_passages_for_ranking,
            ),
            "result_documents": (
                options.result_documents,
                self.max_result_documents,
            ),
            "result_passages_per_document": (
                options.result_passages_per_document,
                self.max_result_passages_per_document,
            ),
        }
        for name, (value, ceiling) in values.items():
            if type(value) is not int or value <= 0 or value > ceiling:
                raise ConfigError(
                    "LIMIT_EXCEEDED", f"{name} must be between 1 and {ceiling}"
                )
        if not options.candidate_documents:
            raise ConfigError("IMPOSSIBLE_STAGE_DEPTHS", "no retriever is enabled")
        for name, value in options.candidate_documents.items():
            if type(value) is not int or not 1 <= value <= (
                self.max_candidate_documents_per_retriever
            ):
                raise ConfigError(
                    "LIMIT_EXCEEDED",
                    f"candidate_documents.{name} exceeds its limit",
                )
        retrievable = (
            sum(options.candidate_documents.values())
            * options.passages_per_candidate_document
        )
        if options.candidate_passages_for_ranking > retrievable:
            raise ConfigError(
                "IMPOSSIBLE_STAGE_DEPTHS",
                "reranking depth exceeds the retrievable passage budget",
            )
        if options.result_documents > sum(options.candidate_documents.values()):
            raise ConfigError(
                "IMPOSSIBLE_STAGE_DEPTHS",
                "result depth exceeds the candidate document budget",
            )


@dataclass(frozen=True, slots=True)
class DeploymentConfig:
    workers_min: int
    workers_max: int
    max_http_concurrency: int
    gpu_execution_slots: int
    scaler: Literal["request_count"]
    scaler_target: int
    idle_timeout_seconds: int
    flashboot: bool


@dataclass(frozen=True, slots=True)
class ServingConfig:
    schema: str
    corpus_id: str
    corpus_revision: str
    release_dir: Path
    model_registry: Path
    embedding_model: str
    reranker_model: str
    embedding_device: str
    reranker_device: str
    retrievers: Mapping[str, RetrieverConfig]
    profiles: Mapping[str, SearchProfile]
    limits: ServingLimits
    deployment: DeploymentConfig


def load_serving_config(path: Path) -> ServingConfig:
    try:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(
            "INVALID_CONFIG", f"could not read serving config: {exc}"
        ) from exc
    try:
        top = _strict_table(
            raw,
            {
                "schema",
                "corpus_id",
                "corpus_revision",
                "release_dir",
                "model_registry",
                "embedding_model",
                "reranker_model",
                "embedding_device",
                "reranker_device",
                "retrievers",
                "profiles",
                "limits",
                "deployment",
            },
            "config",
        )
        schema = _string(top, "schema", "config")
        if schema != _SCHEMA:
            raise ValueError(f"schema must be {_SCHEMA}")
        retrievers = _parse_retrievers(_table(top, "retrievers", "config"))
        profiles = _parse_profiles(_table(top, "profiles", "config"), retrievers)
        limits = _parse_limits(_table(top, "limits", "config"))
        deployment = _parse_deployment(_table(top, "deployment", "config"))
        for profile in profiles.values():
            limits.validate(ResolvedSearchOptions.from_profile(profile))
        return ServingConfig(
            schema=schema,
            corpus_id=_string(top, "corpus_id", "config"),
            corpus_revision=_string(top, "corpus_revision", "config"),
            release_dir=Path(_string(top, "release_dir", "config")),
            model_registry=Path(_string(top, "model_registry", "config")),
            embedding_model=_string(top, "embedding_model", "config"),
            reranker_model=_string(top, "reranker_model", "config"),
            embedding_device=_string(top, "embedding_device", "config"),
            reranker_device=_string(top, "reranker_device", "config"),
            retrievers=MappingProxyType(retrievers),
            profiles=MappingProxyType(profiles),
            limits=limits,
            deployment=deployment,
        )
    except ConfigError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError("INVALID_CONFIG", str(exc)) from exc


def resolve_search_options(
    config: ServingConfig,
    request: SearchRequest,
) -> ResolvedSearchOptions:
    if len(request.query.encode("utf-8")) > config.limits.max_query_bytes:
        raise ConfigError(
            "REQUEST_TOO_LARGE", "query exceeds the byte limit", status=413
        )
    if not request.query.strip():
        raise ConfigError("INVALID_QUERY", "query must not be empty")
    profile = config.profiles.get(request.profile)
    if profile is None:
        raise ConfigError("UNKNOWN_PROFILE", f"unknown profile: {request.profile}")
    override_names = set(request.options.candidate_documents or ())
    unknown = override_names - config.retrievers.keys()
    if unknown:
        raise ConfigError(
            "UNKNOWN_RETRIEVER", f"unknown retriever: {sorted(unknown)[0]}"
        )
    resolved = ResolvedSearchOptions.from_profile(profile).with_overrides(
        request.options
    )
    config.limits.validate(resolved)
    return resolved


def _parse_retrievers(raw: Mapping[str, Any]) -> dict[str, RetrieverConfig]:
    if not raw:
        raise ValueError("retrievers must not be empty")
    result: dict[str, RetrieverConfig] = {}
    for name, value in raw.items():
        table = _strict_table(value, {"kind", "k1", "b"}, f"retriever {name}")
        kind = _string(table, "kind", f"retriever {name}")
        if kind not in {"semantic", "lexical"}:
            raise ValueError(f"retriever {name} kind is invalid")
        k1 = _number(table.get("k1", 1.5), f"retriever {name}.k1")
        b = _number(table.get("b", 0.75), f"retriever {name}.b")
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError(f"retriever {name} lexical values are invalid")
        result[name] = RetrieverConfig(cast(Any, kind), k1, b)
    return result


def _parse_profiles(
    raw: Mapping[str, Any], retrievers: Mapping[str, RetrieverConfig]
) -> dict[str, SearchProfile]:
    result: dict[str, SearchProfile] = {}
    allowed = {
        "candidate_documents",
        "passages_per_candidate_document",
        "candidate_passages_for_ranking",
        "result_documents",
        "result_passages_per_document",
        "fusion",
    }
    for name, value in raw.items():
        table = _strict_table(value, allowed, f"profile {name}")
        candidates_raw = _table(table, "candidate_documents", f"profile {name}")
        candidates = {
            key: _positive_int(depth, f"profile {name}.{key}")
            for key, depth in candidates_raw.items()
        }
        unknown = candidates.keys() - retrievers.keys()
        if unknown:
            raise ValueError(
                f"profile {name} has unknown retriever {sorted(unknown)[0]}"
            )
        fusion = _string(table, "fusion", f"profile {name}")
        if fusion not in {"rrf", "none"}:
            raise ValueError(f"profile {name} fusion is invalid")
        result[name] = SearchProfile(
            candidate_documents=MappingProxyType(candidates),
            passages_per_candidate_document=_positive_int(
                table.get("passages_per_candidate_document"),
                f"profile {name}.passages_per_candidate_document",
            ),
            candidate_passages_for_ranking=_positive_int(
                table.get("candidate_passages_for_ranking"),
                f"profile {name}.candidate_passages_for_ranking",
            ),
            result_documents=_positive_int(
                table.get("result_documents"), f"profile {name}.result_documents"
            ),
            result_passages_per_document=_positive_int(
                table.get("result_passages_per_document"),
                f"profile {name}.result_passages_per_document",
            ),
            name=name,
            fusion=cast(Any, fusion),
        )
    if not result:
        raise ValueError("profiles must not be empty")
    return result


def _parse_limits(raw: Mapping[str, Any]) -> ServingLimits:
    fields = {
        "max_query_bytes",
        "max_request_bytes",
        "max_candidate_documents_per_retriever",
        "max_passages_per_candidate_document",
        "max_candidate_passages_for_ranking",
        "max_result_documents",
        "max_result_passages_per_document",
        "max_response_bytes",
        "default_read_tokens",
        "max_read_tokens",
        "max_reranker_tokens",
        "admission_timeout_ms",
        "search_deadline_ms",
        "read_deadline_ms",
    }
    table = _strict_table(raw, fields, "limits")
    values = {name: _positive_int(table.get(name), f"limits.{name}") for name in fields}
    if values["default_read_tokens"] > values["max_read_tokens"]:
        raise ValueError("default_read_tokens exceeds max_read_tokens")
    return ServingLimits(**values)


def _parse_deployment(raw: Mapping[str, Any]) -> DeploymentConfig:
    fields = {
        "workers_min",
        "workers_max",
        "max_http_concurrency",
        "gpu_execution_slots",
        "scaler",
        "scaler_target",
        "idle_timeout_seconds",
        "flashboot",
    }
    table = _strict_table(raw, fields, "deployment")
    workers_min = _nonnegative_int(table.get("workers_min"), "workers_min")
    workers_max = _positive_int(table.get("workers_max"), "workers_max")
    if workers_min > workers_max:
        raise ValueError("workers_min exceeds workers_max")
    scaler = _string(table, "scaler", "deployment")
    if scaler != "request_count":
        raise ValueError("deployment scaler must be request_count")
    flashboot = table.get("flashboot")
    if type(flashboot) is not bool:
        raise ValueError("deployment.flashboot must be a boolean")
    return DeploymentConfig(
        workers_min=workers_min,
        workers_max=workers_max,
        max_http_concurrency=_positive_int(
            table.get("max_http_concurrency"), "max_http_concurrency"
        ),
        gpu_execution_slots=_positive_int(
            table.get("gpu_execution_slots"), "gpu_execution_slots"
        ),
        scaler="request_count",
        scaler_target=_positive_int(table.get("scaler_target"), "scaler_target"),
        idle_timeout_seconds=_positive_int(
            table.get("idle_timeout_seconds"), "idle_timeout_seconds"
        ),
        flashboot=flashboot,
    )


def _strict_table(value: Any, allowed: set[str], context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a table")
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"{context} has unknown field {sorted(unknown)[0]}")
    missing = allowed - value.keys()
    optional = {"k1", "b"}
    required_missing = missing - optional
    if required_missing:
        raise ValueError(f"{context} missing field {sorted(required_missing)[0]}")
    return value


def _table(value: Mapping[str, Any], key: str, context: str) -> dict[str, Any]:
    result = value.get(key)
    if not isinstance(result, dict):
        raise TypeError(f"{context}.{key} must be a table")
    return result


def _string(value: Mapping[str, Any], key: str, context: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result.strip():
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return result


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in {int, float} or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
