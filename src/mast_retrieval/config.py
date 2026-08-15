"""Strict TOML configuration loading and experiment invariants."""

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

_HEX_REVISION = re.compile(r"^[0-9a-f]{40}$")
_STAGES = frozenset(
    {"fixture", "performance_sample", "shard_screen", "full_dev", "final_holdout"}
)
_REQUIRED_REVISIONS = frozenset(
    {
        "mast_corpus",
        "tevatron_corpus",
        "multilingual_queries",
        "indic_queries",
        "qrels",
    }
)
_APPROVED_CHUNKS = ((512, 64), (1024, 128), (2048, 256), (4096, 512))
_TOP_LEVEL_FIELDS = frozenset(
    {
        "stage",
        "allow_holdout",
        "artifact_root",
        "split_seed",
        "retrieved_unique_docs",
        "rerank_unique_docs",
        "passages_per_document",
        "chunks",
        "source_revisions",
    }
)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Validated settings shared by every experiment stage."""

    stage: str
    allow_holdout: bool
    artifact_root: Path
    split_seed: str
    retrieved_unique_docs: int
    rerank_unique_docs: int
    passages_per_document: int
    chunks: tuple[tuple[int, int], ...]
    source_revisions: Mapping[str, str]

    @property
    def retrieved_docs(self) -> int:
        """Compatibility shorthand for the retrieval candidate budget."""

        return self.retrieved_unique_docs

    @property
    def candidate_docs(self) -> int:
        """Compatibility shorthand for the reranking candidate budget."""

        return self.rerank_unique_docs


def _expect_type(mapping: Mapping[str, Any], key: str, expected: type[Any]) -> Any:
    value = mapping[key]
    if type(value) is not expected:
        raise ValueError(f"{key} must be a {expected.__name__}")
    return value


def _parse_chunks(value: Any) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, list):
        raise ValueError("chunks must be a list of [tokens, overlap] pairs")

    parsed: list[tuple[int, int]] = []
    seen_sizes: set[int] = set()
    for index, pair in enumerate(value):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(item) is not int for item in pair)
        ):
            raise ValueError(f"chunks[{index}] must be [tokens, overlap] integers")
        tokens, overlap = pair
        if tokens <= 0 or overlap <= 0 or overlap >= tokens:
            raise ValueError(f"chunks[{index}] must have positive ordered values")
        if tokens in seen_sizes:
            raise ValueError(f"duplicate chunk size: {tokens}")
        if overlap * 8 != tokens:
            raise ValueError(f"chunk overlap must be 12.5% of tokens: {tokens}")
        seen_sizes.add(tokens)
        parsed.append((tokens, overlap))
    if not parsed:
        raise ValueError("chunks must not be empty")
    parsed_chunks = tuple(parsed)
    if parsed_chunks != _APPROVED_CHUNKS:
        raise ValueError(
            f"chunks must match the approved chunk grid: {_APPROVED_CHUNKS}"
        )
    return parsed_chunks


def _parse_revisions(value: Any) -> Mapping[str, str]:
    if not isinstance(value, dict):
        raise ValueError("source_revisions must be a table")
    keys = frozenset(value)
    unknown = keys - _REQUIRED_REVISIONS
    missing = _REQUIRED_REVISIONS - keys
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown source revision field(s): {names}")
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"missing source revision field(s): {names}")
    parsed: dict[str, str] = {}
    for name in sorted(_REQUIRED_REVISIONS):
        revision = value[name]
        if type(revision) is not str or not _HEX_REVISION.fullmatch(revision):
            raise ValueError(f"invalid revision hash for {name}")
        parsed[name] = revision
    return MappingProxyType(parsed)


def load_config(path: Path) -> ExperimentConfig:
    """Load and validate one experiment TOML file.

    The parser intentionally rejects unknown fields so a typo cannot silently
    change the experiment being run.
    """

    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"could not read config {path}: {exc}") from exc

    unknown = frozenset(raw) - _TOP_LEVEL_FIELDS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown configuration field(s): {names}")
    missing = _TOP_LEVEL_FIELDS - frozenset(raw)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"missing configuration field(s): {names}")

    stage = _expect_type(raw, "stage", str)
    if stage not in _STAGES:
        allowed = ", ".join(sorted(_STAGES))
        raise ValueError(f"stage must be one of: {allowed}")
    allow_holdout = _expect_type(raw, "allow_holdout", bool)
    if allow_holdout and stage != "final_holdout":
        raise ValueError("holdout is locked outside final_holdout stage")

    artifact_root_value = _expect_type(raw, "artifact_root", str)
    if not artifact_root_value.strip():
        raise ValueError("artifact_root must not be empty")
    split_seed = _expect_type(raw, "split_seed", str)
    if not split_seed.strip():
        raise ValueError("split_seed must not be empty")

    retrieved = _expect_type(raw, "retrieved_unique_docs", int)
    rerank = _expect_type(raw, "rerank_unique_docs", int)
    if retrieved <= 0 or rerank <= 0:
        raise ValueError("retrieved_docs and rerank_docs must be positive")
    if retrieved < rerank:
        raise ValueError("retrieved_docs must be at least rerank_docs")
    passages_per_document = _expect_type(raw, "passages_per_document", int)
    if passages_per_document <= 0:
        raise ValueError("passages_per_document must be positive")

    return ExperimentConfig(
        stage=stage,
        allow_holdout=allow_holdout,
        artifact_root=Path(artifact_root_value),
        split_seed=split_seed,
        retrieved_unique_docs=retrieved,
        rerank_unique_docs=rerank,
        passages_per_document=passages_per_document,
        chunks=_parse_chunks(raw["chunks"]),
        source_revisions=_parse_revisions(raw["source_revisions"]),
    )
