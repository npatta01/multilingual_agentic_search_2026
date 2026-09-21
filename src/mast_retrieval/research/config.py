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

_EMBEDDING_REVISIONS = {
    "Qwen/Qwen3-Embedding-8B": "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    "LingoIITGN/qwen-indic-v1": "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d",
}
_RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
_RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
_ANSWER_MODELS = frozenset(
    {
        "openai/gpt-5.6-sol-20260709",
        "openai/gpt-5.6-luna-20260709",
    }
)
_READER_MODEL = "openai/gpt-5.6-luna-20260709"
_READER_PROVIDER = "OpenAI"
_READER_REVISION = _READER_MODEL
_READER_REQUEST_BYTE_BUDGET = 440_000
_READER_MAX_TOKENS = 65_536


@dataclass(frozen=True, slots=True)
class QuerySelector:
    """Exactly one deterministic private-query selector."""

    language: str | None
    qids: tuple[str, ...]
    languages: tuple[str, ...] = ()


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
class ReaderConfig:
    """Pinned single-packet reader request policy."""

    model: str
    revision: str
    provider: str
    request_byte_budget: int
    max_tokens: int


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
    reader: ReaderConfig | None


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
    allowed = frozenset({"language", "languages", "qids"})
    unknown = frozenset(raw) - allowed
    if unknown:
        raise ValueError(f"unknown queries field(s): {', '.join(sorted(unknown))}")
    has_language = "language" in raw
    has_languages = "languages" in raw
    has_qids = "qids" in raw
    if sum((has_language, has_languages, has_qids)) != 1:
        raise ValueError("configure exactly one query selector")
    if has_language:
        language = _exact_type(raw, "language", str)
        if not _LANGUAGE.fullmatch(language):
            raise ValueError("query language must be a lowercase language code")
        return QuerySelector(language=language, qids=())

    if has_languages:
        languages_raw = raw["languages"]
        if not isinstance(languages_raw, list) or not languages_raw:
            raise ValueError("languages must be a non-empty list")
        if any(
            type(language) is not str or not _LANGUAGE.fullmatch(language)
            for language in languages_raw
        ):
            raise ValueError("languages must contain lowercase language codes")
        languages = tuple(languages_raw)
        if len(languages) != len(set(languages)):
            raise ValueError("duplicate query language")
        return QuerySelector(language=None, qids=(), languages=languages)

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

    required_top_fields = frozenset(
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
    top_fields = required_top_fields | {"reader"}
    unknown = frozenset(raw) - top_fields
    missing = required_top_fields - frozenset(raw)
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
    if mode not in {"raw_rag", "luna_reader_rag"}:
        raise ValueError("unsupported mode")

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
    expected_embedding_revision = _EMBEDDING_REVISIONS.get(models.embedding)
    if expected_embedding_revision is None:
        raise ValueError("unsupported embedding model")
    _require_literal(
        models.embedding_revision,
        expected_embedding_revision,
        "unsupported embedding_revision for embedding model",
    )
    _require_literal(models.reranker, _RERANKER_MODEL, "unsupported reranker model")
    _require_literal(
        models.reranker_revision,
        _RERANKER_REVISION,
        "unsupported reranker_revision",
    )
    if models.answer not in _ANSWER_MODELS:
        raise ValueError("pinned answer model is required")

    reader_raw = raw.get("reader")
    if mode == "luna_reader_rag" and reader_raw is None:
        raise ValueError("luna_reader_rag requires a reader table")
    if mode == "raw_rag" and reader_raw is not None:
        raise ValueError("reader configuration is only valid for luna_reader_rag")
    if reader_raw is None:
        reader = None
    else:
        reader_table = _table(
            raw,
            "reader",
            required=frozenset(
                {"model", "revision", "provider", "request_byte_budget", "max_tokens"}
            ),
        )
        reader = ReaderConfig(
            model=_exact_type(reader_table, "model", str),
            revision=_exact_type(reader_table, "revision", str),
            provider=_exact_type(reader_table, "provider", str),
            request_byte_budget=_positive_int(
                reader_table, "request_byte_budget"
            ),
            max_tokens=_positive_int(reader_table, "max_tokens"),
        )
        _require_literal(reader.model, _READER_MODEL, "unsupported reader model")
        _require_literal(
            reader.revision, _READER_REVISION, "unsupported reader revision"
        )
        _require_literal(
            reader.provider, _READER_PROVIDER, "unsupported reader provider"
        )
    if mode == "raw_rag":
        _require_literal(
            models.answer,
            "openai/gpt-5.6-sol-20260709",
            "raw_rag requires the pinned Sol answer model",
        )
    else:
        _require_literal(
            models.answer,
            "openai/gpt-5.6-luna-20260709",
            "luna_reader_rag requires the pinned Luna answer model",
        )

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
    if mode == "luna_reader_rag" and reranking.answer_passages != 50:
        raise ValueError("luna_reader_rag requires exactly 50 answer passages")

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
        reader=reader,
    )


__all__ = [
    "QuerySelector",
    "ReaderConfig",
    "ResearchConfig",
    "load_research_config",
]
