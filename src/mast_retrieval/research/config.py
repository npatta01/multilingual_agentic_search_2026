"""Fail-closed configuration for the supported research runner."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_QID = re.compile(r"^[a-z]{2,3}-[^\s]+$")
_LANGUAGE = re.compile(r"^[a-z]{2,3}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")

_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
_EMBEDDING_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
_RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
_ANSWER_MODEL = "openai/gpt-5.6-sol-20260709"


@dataclass(frozen=True, slots=True)
class QuerySelector:
    """Exactly one deterministic private-query selector."""

    language: str | None
    qids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    original_query_required: bool
    candidate_documents: int
    passages_per_document: int


@dataclass(frozen=True, slots=True)
class ModelConfig:
    embedding: str
    embedding_revision: str
    reranker: str
    reranker_revision: str
    answer: str


@dataclass(frozen=True, slots=True)
class RerankingConfig:
    candidate_passages: int
    answer_passages: int


@dataclass(frozen=True, slots=True)
class AnswerConfig:
    language: str
    require_citations: bool
    always_return_answer: bool
    allow_live_web: bool
    allow_parametric_knowledge: bool


@dataclass(frozen=True, slots=True)
class ArtifactConfig:
    private: bool
    index_inputs: Path


@dataclass(frozen=True, slots=True)
class ResearchConfig:
    schema: str
    mode: str
    queries: QuerySelector
    retrieval: RetrievalConfig
    models: ModelConfig
    reranking: RerankingConfig
    answer: AnswerConfig
    artifacts: ArtifactConfig


def _table(
    raw: Mapping[str, Any],
    name: str,
    *,
    required: frozenset[str],
) -> Mapping[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a table")
    keys = frozenset(value)
    unknown = keys - required
    missing = required - keys
    if unknown:
        raise ValueError(f"unknown {name} field(s): {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"missing {name} field(s): {', '.join(sorted(missing))}")
    return value


def _exact_type(raw: Mapping[str, Any], name: str, expected: type[Any]) -> Any:
    value = raw[name]
    if type(value) is not expected:
        raise ValueError(f"{name} must be a {expected.__name__}")
    return value


def _positive_int(raw: Mapping[str, Any], name: str) -> int:
    value = _exact_type(raw, name, int)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


def _parse_selector(raw: Mapping[str, Any]) -> QuerySelector:
    allowed = frozenset({"language", "qids"})
    unknown = frozenset(raw) - allowed
    if unknown:
        raise ValueError(f"unknown queries field(s): {', '.join(sorted(unknown))}")
    has_language = "language" in raw
    has_qids = "qids" in raw
    if has_language == has_qids:
        raise ValueError("configure exactly one query selector")
    if has_language:
        language = _exact_type(raw, "language", str)
        if not _LANGUAGE.fullmatch(language):
            raise ValueError("query language must be a lowercase language code")
        return QuerySelector(language=language, qids=())

    qids_raw = raw["qids"]
    if not isinstance(qids_raw, list) or not qids_raw:
        raise ValueError("qids must be a non-empty list")
    if any(type(qid) is not str or not _QID.fullmatch(qid) for qid in qids_raw):
        raise ValueError("query IDs must use a language-prefixed qid")
    qids = tuple(qids_raw)
    if len(qids) != len(set(qids)):
        raise ValueError("duplicate query ID")
    return QuerySelector(language=None, qids=qids)


def _require_literal(actual: Any, expected: Any, message: str) -> None:
    if actual != expected:
        raise ValueError(message)


def load_research_config(path: Path) -> ResearchConfig:
    """Load one complete raw-RAG policy and reject unused or unsafe settings."""

    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"could not read research config {path}: {exc}") from exc

    top_fields = frozenset(
        {
            "schema",
            "mode",
            "queries",
            "retrieval",
            "models",
            "reranking",
            "answer",
            "artifacts",
        }
    )
    unknown = frozenset(raw) - top_fields
    missing = top_fields - frozenset(raw)
    if unknown:
        raise ValueError(
            f"unknown configuration field(s): {', '.join(sorted(unknown))}"
        )
    if missing:
        raise ValueError(
            f"missing configuration field(s): {', '.join(sorted(missing))}"
        )

    schema = _exact_type(raw, "schema", str)
    _require_literal(schema, "mast-research-v1", "unsupported research schema")
    mode = _exact_type(raw, "mode", str)
    _require_literal(mode, "raw_rag", "unsupported mode")

    queries_raw = raw["queries"]
    if not isinstance(queries_raw, dict):
        raise ValueError("queries must be a table")
    queries = _parse_selector(queries_raw)

    retrieval_raw = _table(
        raw,
        "retrieval",
        required=frozenset(
            {"original_query_required", "candidate_documents", "passages_per_document"}
        ),
    )
    original_query_required = _exact_type(
        retrieval_raw, "original_query_required", bool
    )
    _require_literal(
        original_query_required,
        True,
        "the untouched original query must be searched",
    )
    retrieval = RetrievalConfig(
        original_query_required=original_query_required,
        candidate_documents=_positive_int(retrieval_raw, "candidate_documents"),
        passages_per_document=_positive_int(retrieval_raw, "passages_per_document"),
    )

    models_raw = _table(
        raw,
        "models",
        required=frozenset(
            {
                "embedding",
                "embedding_revision",
                "reranker",
                "reranker_revision",
                "answer",
            }
        ),
    )
    models = ModelConfig(
        embedding=_exact_type(models_raw, "embedding", str),
        embedding_revision=_exact_type(models_raw, "embedding_revision", str),
        reranker=_exact_type(models_raw, "reranker", str),
        reranker_revision=_exact_type(models_raw, "reranker_revision", str),
        answer=_exact_type(models_raw, "answer", str),
    )
    if not _REVISION.fullmatch(models.embedding_revision):
        raise ValueError("embedding_revision must be a resolved commit")
    if not _REVISION.fullmatch(models.reranker_revision):
        raise ValueError("reranker_revision must be a resolved commit")
    _require_literal(models.embedding, _EMBEDDING_MODEL, "unsupported embedding model")
    _require_literal(
        models.embedding_revision,
        _EMBEDDING_REVISION,
        "unsupported embedding_revision",
    )
    _require_literal(models.reranker, _RERANKER_MODEL, "unsupported reranker model")
    _require_literal(
        models.reranker_revision,
        _RERANKER_REVISION,
        "unsupported reranker_revision",
    )
    _require_literal(models.answer, _ANSWER_MODEL, "pinned answer model is required")

    reranking_raw = _table(
        raw,
        "reranking",
        required=frozenset({"candidate_passages", "answer_passages"}),
    )
    reranking = RerankingConfig(
        candidate_passages=_positive_int(reranking_raw, "candidate_passages"),
        answer_passages=_positive_int(reranking_raw, "answer_passages"),
    )
    if reranking.candidate_passages > (
        retrieval.candidate_documents * retrieval.passages_per_document
    ):
        raise ValueError("candidate_passages exceeds the retained passage pool")
    if reranking.answer_passages > reranking.candidate_passages:
        raise ValueError("answer_passages must not exceed candidate_passages")

    answer_raw = _table(
        raw,
        "answer",
        required=frozenset(
            {
                "language",
                "require_citations",
                "always_return_answer",
                "allow_live_web",
                "allow_parametric_knowledge",
            }
        ),
    )
    answer = AnswerConfig(
        language=_exact_type(answer_raw, "language", str),
        require_citations=_exact_type(answer_raw, "require_citations", bool),
        always_return_answer=_exact_type(answer_raw, "always_return_answer", bool),
        allow_live_web=_exact_type(answer_raw, "allow_live_web", bool),
        allow_parametric_knowledge=_exact_type(
            answer_raw, "allow_parametric_knowledge", bool
        ),
    )
    _require_literal(answer.language, "en", "answer language must be en")
    _require_literal(answer.require_citations, True, "citations must be required")
    _require_literal(answer.always_return_answer, True, "answers must always return")
    _require_literal(answer.allow_live_web, False, "live web must remain disabled")
    _require_literal(
        answer.allow_parametric_knowledge,
        False,
        "parametric knowledge must remain disabled",
    )

    artifacts_raw = _table(
        raw,
        "artifacts",
        required=frozenset({"private", "index_inputs"}),
    )
    private = _exact_type(artifacts_raw, "private", bool)
    _require_literal(private, True, "private artifacts are required")
    index_inputs_text = _exact_type(artifacts_raw, "index_inputs", str)
    if not index_inputs_text.strip():
        raise ValueError("index_inputs must not be empty")

    return ResearchConfig(
        schema=schema,
        mode=mode,
        queries=queries,
        retrieval=retrieval,
        models=models,
        reranking=reranking,
        answer=answer,
        artifacts=ArtifactConfig(
            private=private,
            index_inputs=Path(index_inputs_text),
        ),
    )


__all__ = ["QuerySelector", "ResearchConfig", "load_research_config"]
