"""Canonical orchestration for preflighted, resumable research runs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import httpx
import msgspec

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.question_aware_reader import (
    ReaderGenerationResult,
    ReaderOutputInvalid,
    ReaderRecord,
    assemble_reader_bundle,
    build_reader_request,
    generate_cached_reader,
    source_packet_sha256,
    validate_evidence_bundle,
    validate_reader_record,
)
from mast_retrieval.rag import (
    ANSWER_RESPONSE_FORMAT,
    MODEL_INPUT_PRICE_USD_PER_MILLION,
    MODEL_OUTPUT_PRICE_USD_PER_MILLION,
    MODEL_PRICING_REVISION,
    OPENROUTER_URL,
    REQUEST_FIXED_INPUT_TOKEN_OVERHEAD,
    SYSTEM_PROMPT,
    CostBudget,
    EvidenceBundle,
    EvidencePassage,
    GenerationResult,
    build_evidence_bundle,
    build_submission_record,
    generate_cached_answer,
    validate_answer,
    validate_submission_record,
)
from mast_retrieval.research.config import ResearchConfig, load_research_config
from mast_retrieval.research.contracts import (
    DocumentAudit,
    EvidenceStatus,
    ResearchCaseResult,
    ResearchPreflight,
    ResearchRunResult,
    ResearchUsage,
    validate_case_result,
)
from mast_retrieval.research.queries import SelectedQuery, load_selected_queries
from mast_retrieval.research.raw_retrieval import (
    FullCorpusRawRetriever,
    RankedEvidence,
)

_PREFLIGHT_SCHEMA = "mast-research-frozen-v1"
_CASE_SCHEMA = "mast-research-case-envelope-v2"
_MAX_GENERATION_TOKENS = 1_500
_MAX_INPUT_TOKENS_PER_PASSAGE = 8_192
_LUNA_MODEL = "openai/gpt-5.6-luna-20260709"
_LUNA_READER_PROVIDER = "OpenAI"
_LUNA_READER_MAX_OUTPUT_TOKENS = 65_536
_LUNA_READER_INPUT_PRICE_USD_PER_MILLION = 0.20
_LUNA_READER_OUTPUT_PRICE_USD_PER_MILLION = 1.20
_LUNA_ANSWER_INPUT_PRICE_USD_PER_MILLION = 0.40
_LUNA_ANSWER_OUTPUT_PRICE_USD_PER_MILLION = 1.80
_LUNA_ANSWER_MAX_OUTPUT_TOKENS = 64_000
_LUNA_PRICING_REVISION = "openai-gpt-5.6-luna-2026-09-12"
_RETRIEVER_LABEL = "Qwen/Qwen3-Embedding-8B + Qwen/Qwen3-Reranker-0.6B"


class Retriever(Protocol):
    def search(self, query: SelectedQuery) -> RankedEvidence: ...


class Answerer(Protocol):
    def __call__(
        self, bundle: EvidenceBundle, budget: CostBudget
    ) -> GenerationResult: ...


class ReaderAdapter(Protocol):
    def __call__(
        self, bundle: EvidenceBundle, budget: CostBudget
    ) -> ReaderGenerationResult: ...


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=lambda item: str(item) if isinstance(item, Path) else None,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_attempt_usage(
    run_dir: Path,
    *,
    status: str,
    budget: CostBudget,
    cases_before: int,
    cases_after: int,
    starting_spent_usd: float,
) -> None:
    attempts_dir = run_dir / "attempts"
    attempt_index = sum(path.is_file() for path in attempts_dir.glob("*.json")) + 1
    payload = {
        "schema": "mast-research-attempt-usage-v1",
        "attempt_index": attempt_index,
        "status": status,
        "provider_calls": budget.provider_calls,
        "reported_cost_usd": budget.spent_usd - starting_spent_usd,
        "cases_before": cases_before,
        "cases_after": cases_after,
    }
    _atomic_bytes(
        attempts_dir / f"attempt-{attempt_index:04d}.json",
        _canonical_json(payload) + b"\n",
    )


def _read_attempt_usage(run_dir: Path) -> dict[str, int | float]:
    attempts: list[Mapping[str, Any]] = []
    for path in sorted((run_dir / "attempts").glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("attempt usage artifact failed validation") from exc
        if (
            not isinstance(value, dict)
            or value.get("schema") != "mast-research-attempt-usage-v1"
            or value.get("status") not in {"complete", "failed"}
            or type(value.get("provider_calls")) is not int
            or value["provider_calls"] < 0
            or not isinstance(value.get("reported_cost_usd"), (int, float))
            or isinstance(value.get("reported_cost_usd"), bool)
            or value["reported_cost_usd"] < 0
        ):
            raise ValueError("attempt usage artifact failed validation")
        attempts.append(value)
    return {
        "attempt_count": len(attempts),
        "failed_attempt_count": sum(row["status"] == "failed" for row in attempts),
        "provider_calls": sum(int(row["provider_calls"]) for row in attempts),
        "reported_cost_usd": sum(
            float(row["reported_cost_usd"]) for row in attempts
        ),
    }


def _reader_request_bytes(
    bundle: EvidenceBundle,
    *,
    model: str,
    revision: str,
    provider: str,
    max_tokens: int,
) -> int:
    request = build_reader_request(
        bundle,
        model=model,
        model_revision=revision,
        provider=provider,
        max_tokens=max_tokens,
        reading_scope="packet",
    )
    return len(_canonical_json(request))


def _reader_request_upper_bound(config: ResearchConfig) -> int:
    """Bound a 50-passage packet before retrieval/model construction."""

    if config.reader is None:
        return 0
    passages = tuple(
        EvidencePassage(
            handle=f"DOC_{index:03d}",
            docid="reader-bound-doc",
            passage_id=f"reader-bound-{index}",
            text="x" * _MAX_INPUT_TOKENS_PER_PASSAGE,
            text_sha256=_sha256_bytes(b"x" * _MAX_INPUT_TOKENS_PER_PASSAGE),
            reranker_score=0.0,
        )
        for index in range(1, 51)
    )
    bundle = EvidenceBundle(
        schema="mast-evidence-bundle-v1",
        qid="en-reader-bound",
        language="en",
        question="reader capacity bound",
        question_sha256=_sha256_bytes(b"reader capacity bound"),
        retrieved_docids=("reader-bound-doc",),
        passages=passages,
    )
    return _reader_request_bytes(
        bundle,
        model=config.reader.model,
        revision=config.reader.revision,
        provider=config.reader.provider,
        max_tokens=config.reader.max_tokens,
    )


def _validate_reader_capacity(config: ResearchConfig) -> None:
    if config.mode != "luna_reader_rag":
        return
    if config.reader is None:
        raise ValueError("luna_reader_rag reader configuration is unavailable")
    required = _reader_request_upper_bound(config)
    if required > config.reader.request_byte_budget:
        raise ValueError(
            "all 50 complete passages cannot fit the configured single-reader "
            f"request ({required} > {config.reader.request_byte_budget} bytes)"
        )


def _validate_reader_audit(
    audit: object,
    *,
    config: ResearchConfig,
    expected_submission_qid: str,
) -> dict[str, Any]:
    if not isinstance(audit, dict) or audit.get("schema") != "mast-reader-audit-v1":
        raise ValueError("reader audit is invalid")
    required = {
        "schema",
        "qid",
        "source_bundle",
        "source_packet_sha256",
        "input_passage_count",
        "request_bytes",
        "request_byte_budget",
        "reader_record",
        "reader_outcome",
        "validation_errors",
        "assembled_bundle",
        "reader_usage",
        "answer_usage",
        "answer_model",
    }
    optional = {"answer_fallback_reason"}
    if (
        frozenset(audit) not in {frozenset(required), frozenset(required | optional)}
        or audit.get("qid") != expected_submission_qid
    ):
        raise ValueError("reader audit is invalid")
    if config.reader is None:
        raise ValueError("reader audit has no reader configuration")
    reader_outcome = audit["reader_outcome"]
    validation_errors = audit["validation_errors"]
    if reader_outcome not in {"validated", "invalid_output_raw_fallback"}:
        raise ValueError("reader audit outcome is invalid")
    if not isinstance(validation_errors, list) or any(
        not isinstance(value, str) or not value for value in validation_errors
    ):
        raise ValueError("reader audit validation errors are invalid")
    if reader_outcome == "validated" and validation_errors:
        raise ValueError("validated reader audit cannot contain validation errors")
    if reader_outcome == "invalid_output_raw_fallback" and not validation_errors:
        raise ValueError("reader fallback audit requires validation errors")
    answer_fallback_reason = audit.get("answer_fallback_reason")
    if answer_fallback_reason is not None and (
        not isinstance(answer_fallback_reason, str) or not answer_fallback_reason
    ):
        raise ValueError("answer fallback reason is invalid")
    source_payload = audit["reader_record"]
    assembled_payload = audit["assembled_bundle"]
    try:
        source_bundle = msgspec.json.decode(
            _canonical_json(audit["source_bundle"]), type=EvidenceBundle
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        msgspec.DecodeError,
        msgspec.ValidationError,
    ):
        source_bundle = None
    # The source bundle is included as a private audit member below. Keep this
    # branch explicit so malformed or incomplete audit records fail closed.
    if source_bundle is None:
        raise ValueError("reader audit source bundle is invalid")
    validate_evidence_bundle(source_bundle)
    if audit["source_packet_sha256"] != source_packet_sha256(source_bundle):
        raise ValueError("reader audit source packet checksum is invalid")
    if (
        audit["input_passage_count"] != len(source_bundle.passages)
        or len(source_bundle.passages) != 50
    ):
        raise ValueError("reader audit must contain exactly 50 input passages")
    request_bytes = audit["request_bytes"]
    if type(request_bytes) is not int or request_bytes <= 0:
        raise ValueError("reader audit request byte count is invalid")
    expected_bytes = _reader_request_bytes(
        source_bundle,
        model=config.reader.model,
        revision=config.reader.revision,
        provider=config.reader.provider,
        max_tokens=config.reader.max_tokens,
    )
    if request_bytes != expected_bytes:
        raise ValueError("reader audit request byte count is invalid")
    if audit["request_byte_budget"] != config.reader.request_byte_budget:
        raise ValueError("reader audit request budget is invalid")
    if reader_outcome == "validated":
        try:
            reader_record = msgspec.json.decode(
                _canonical_json(source_payload), type=ReaderRecord
            )
        except (TypeError, ValueError, msgspec.DecodeError, msgspec.ValidationError):
            raise ValueError("reader audit record is invalid") from None
        validate_reader_record(
            reader_record,
            source_bundle,
            expected_provider=config.reader.provider,
            expected_model=config.reader.model,
            expected_reading_scope="packet",
        )
    elif source_payload is not None:
        raise ValueError("reader fallback audit cannot contain a reader record")
    if assembled_payload is not None:
        try:
            assembled_bundle = msgspec.json.decode(
                _canonical_json(assembled_payload), type=EvidenceBundle
            )
        except (TypeError, ValueError, msgspec.DecodeError, msgspec.ValidationError):
            raise ValueError("reader audit assembled bundle is invalid") from None
        validate_evidence_bundle(assembled_bundle)
        if assembled_bundle.qid != source_bundle.qid:
            raise ValueError("reader audit assembled bundle has wrong qid")
        if (
            reader_outcome == "invalid_output_raw_fallback"
            and assembled_bundle != source_bundle
        ):
            raise ValueError("reader fallback audit must retain the raw source bundle")
    for field in ("reader_usage", "answer_usage"):
        usage = audit[field]
        if not isinstance(usage, dict):
            raise ValueError("reader audit usage is invalid")
        if set(usage) != {
            "provider_calls",
            "cache_hit",
            "prompt_tokens",
            "completion_tokens",
            "latency_ms",
            "cost_usd",
        }:
            raise ValueError("reader audit usage is invalid")
        if type(usage["cache_hit"]) is not bool or any(
            type(usage[name]) is not int or usage[name] < 0
            for name in (
                "provider_calls",
                "prompt_tokens",
                "completion_tokens",
                "latency_ms",
            )
        ):
            raise ValueError("reader audit usage is invalid")
        if type(usage["cost_usd"]) not in (int, float) or usage["cost_usd"] < 0:
            raise ValueError("reader audit usage is invalid")
    if audit["answer_model"] != _LUNA_MODEL:
        raise ValueError("reader audit answer model is invalid")
    return audit


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_run_dir(path: Path) -> Path:
    candidate = Path(path).absolute()
    for component in (candidate, *candidate.parents):
        if component.exists() and component.is_symlink():
            raise ValueError("run directory must not traverse a symlink")
    resolved = candidate.resolve(strict=False)
    ArtifactStore.require_ignored_git_location(resolved)
    return resolved


def _git_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unavailable"
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def _usage_int(usage: Mapping[str, Any], name: str) -> int:
    value = usage.get(name, 0)
    return value if type(value) is int and value >= 0 else 0


def _sum_usage(values: tuple[ResearchUsage, ...]) -> ResearchUsage:
    result = ResearchUsage(
        provider_calls=sum(value.provider_calls for value in values),
        cache_hits=sum(value.cache_hits for value in values),
        prompt_tokens=sum(value.prompt_tokens for value in values),
        completion_tokens=sum(value.completion_tokens for value in values),
        latency_ms=sum(value.latency_ms for value in values),
        cost_usd=sum(value.cost_usd for value in values),
        searches=sum(value.searches for value in values),
        documents=sum(value.documents for value in values),
    )
    result.validate()
    return result


def _openrouter(body: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required for an uncached call")
    started = time.monotonic()
    try:
        response = httpx.post(
            OPENROUTER_URL,
            json=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://mast-benchmark.github.io/",
                "X-Title": "MAST 2026 private research runner",
            },
            timeout=120,
        )
        response.raise_for_status()
        value = response.json()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"OpenRouter answer request failed with HTTP {exc.response.status_code}"
        ) from None
    except (httpx.HTTPError, json.JSONDecodeError):
        raise RuntimeError("OpenRouter answer request failed") from None
    if not isinstance(value, dict):
        raise ValueError("OpenRouter answer response was not a JSON object")
    return value, time.monotonic() - started


class ResearchRunner:
    """Deep module owning configuration, execution, and private artifacts."""

    def __init__(
        self,
        *,
        config: ResearchConfig,
        config_path: Path | None,
        retriever: Retriever | None,
        answerer: Answerer | None,
        cache_identity: str,
        reader: ReaderAdapter | None = None,
    ) -> None:
        self.config = config
        self._config_path = config_path
        self._retriever = retriever
        self._reader = reader
        self._answerer = answerer
        self._cache_identity = cache_identity

    @classmethod
    def from_config(cls, path: Path) -> ResearchRunner:
        """Load the complete policy without constructing model runtimes."""

        config_path = Path(path)
        config = load_research_config(config_path)
        cache_identity = "/".join(
            (
                os.environ.get("MAST_HF_BUCKET_ID", "unconfigured"),
                os.environ.get("MAST_ARTIFACT_PREFIX", ""),
                os.environ.get("MAST_CACHE_NAMESPACE", "mast-2026-v1"),
            )
        )
        return cls(
            config=config,
            config_path=config_path,
            retriever=None,
            reader=None,
            answerer=None,
            cache_identity=cache_identity,
        )

    @classmethod
    def _with_adapters(
        cls,
        *,
        config: ResearchConfig,
        retriever: Retriever,
        answerer: Answerer,
        cache_identity: str,
        reader: ReaderAdapter | None = None,
    ) -> ResearchRunner:
        return cls(
            config=config,
            config_path=None,
            retriever=retriever,
            reader=reader,
            answerer=answerer,
            cache_identity=cache_identity,
        )

    def _index_identity(self) -> str:
        if self._config_path is None:
            return self._cache_identity
        path = self.config.artifacts.index_inputs
        if not path.is_file():
            raise ValueError("private index-input manifest is unavailable")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("private index-input manifest is unreadable") from exc
        shards = raw.get("shards") if isinstance(raw, dict) else None
        if not isinstance(shards, list) or len(shards) != 7:
            raise ValueError("private index-input manifest must contain seven shards")
        return _sha256_file(path)

    def _config_identity(self) -> tuple[str, str | None]:
        semantic = _sha256_bytes(_canonical_json(asdict(self.config)))
        source = (
            _sha256_file(self._config_path)
            if self._config_path is not None and self._config_path.is_file()
            else None
        )
        return semantic, source

    def _identity_payload(
        self, query_source: Path
    ) -> tuple[dict[str, Any], tuple[SelectedQuery, ...]]:
        queries = load_selected_queries(query_source, self.config.queries)
        semantic_config, source_config = self._config_identity()
        module_paths: tuple[Path, ...] = (
            Path(__file__),
            Path(__file__).with_name("raw_retrieval.py"),
            Path(__file__).parents[1] / "rag.py",
        )
        if self.config.mode == "luna_reader_rag":
            module_paths += (Path(__file__).parents[1] / "question_aware_reader.py",)
        payload: dict[str, Any] = {
            "schema": _PREFLIGHT_SCHEMA,
            "config_semantic_sha256": semantic_config,
            "config_file_sha256": source_config,
            "query_source_sha256": _sha256_file(query_source),
            "selected_queries": [
                {"qid": query.qid, "text_sha256": query.text_sha256}
                for query in queries
            ],
            "index_inputs_sha256": self._index_identity(),
            "cache_identity_sha256": _sha256_bytes(
                self._cache_identity.encode("utf-8")
            ),
            "models": asdict(self.config.models),
            "retrieval": asdict(self.config.retrieval),
            "reranking": asdict(self.config.reranking),
            "answer": asdict(self.config.answer),
            "reader": (
                asdict(self.config.reader) if self.config.reader is not None else None
            ),
            "system_prompt_sha256": _sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
            "response_schema_sha256": _sha256_bytes(
                _canonical_json(ANSWER_RESPONSE_FORMAT)
            ),
            "module_sha256": {path.name: _sha256_file(path) for path in module_paths},
            "git_revision": _git_revision(),
            "pricing_revision": MODEL_PRICING_REVISION,
        }
        return payload, queries

    def _maximum_reserved_cost(self, query_count: int) -> float:
        if self.config.mode == "luna_reader_rag":
            if self.config.reader is None:
                raise ValueError("luna_reader_rag reader configuration is unavailable")
            reader_input = _reader_request_upper_bound(self.config)
            reader_one_attempt = (
                reader_input * _LUNA_READER_INPUT_PRICE_USD_PER_MILLION
                + self.config.reader.max_tokens
                * _LUNA_READER_OUTPUT_PRICE_USD_PER_MILLION
            ) / 1_000_000
            answer_input = (
                self.config.reranking.answer_passages * _MAX_INPUT_TOKENS_PER_PASSAGE
                + REQUEST_FIXED_INPUT_TOKEN_OVERHEAD
            )
            answer_one_attempt = (
                answer_input * _LUNA_ANSWER_INPUT_PRICE_USD_PER_MILLION
                + _LUNA_ANSWER_MAX_OUTPUT_TOKENS
                * _LUNA_ANSWER_OUTPUT_PRICE_USD_PER_MILLION
            ) / 1_000_000
            # Reader and AG each have one bounded malformed-output repair.
            return query_count * 2 * (reader_one_attempt + answer_one_attempt)
        maximum_input_tokens = (
            self.config.reranking.answer_passages * _MAX_INPUT_TOKENS_PER_PASSAGE
            + REQUEST_FIXED_INPUT_TOKEN_OVERHEAD
        )
        one_attempt = (
            maximum_input_tokens * MODEL_INPUT_PRICE_USD_PER_MILLION
            + _MAX_GENERATION_TOKENS * MODEL_OUTPUT_PRICE_USD_PER_MILLION
        ) / 1_000_000
        return query_count * 2 * one_attempt

    def preflight(self, *, query_source: Path, run_dir: Path) -> ResearchPreflight:
        """Freeze every result-affecting identity without model inference."""

        resolved_run_dir = _validate_run_dir(run_dir)
        _validate_reader_capacity(self.config)
        payload, queries = self._identity_payload(Path(query_source))
        manifest_sha256 = _sha256_bytes(_canonical_json(payload))
        run_id = f"research-{manifest_sha256[:16]}"
        maximum_cost = self._maximum_reserved_cost(len(queries))
        frozen = {
            **payload,
            "run_id": run_id,
            "frozen_manifest_sha256": manifest_sha256,
            "maximum_provider_calls": len(queries)
            * (4 if self.config.mode == "luna_reader_rag" else 2),
            "maximum_reserved_cost_usd": maximum_cost,
        }
        frozen_bytes = _canonical_json(frozen) + b"\n"
        frozen_path = resolved_run_dir / "frozen.json"
        if frozen_path.exists():
            if frozen_path.read_bytes() != frozen_bytes:
                raise RuntimeError("run directory has a different frozen preflight")
        else:
            _atomic_bytes(frozen_path, frozen_bytes)
        preflight = ResearchPreflight(
            schema="mast-research-preflight-v1",
            run_id=run_id,
            frozen_manifest_sha256=manifest_sha256,
            config_sha256=payload["config_semantic_sha256"],
            query_source_sha256=payload["query_source_sha256"],
            selected_query_sha256=tuple(query.text_sha256 for query in queries),
            query_count=len(queries),
            maximum_reserved_cost_usd=maximum_cost,
        )
        safe_summary = {
            "schema": preflight.schema,
            "status": "preflight_passed",
            "run_id": run_id,
            "frozen_manifest_sha256": manifest_sha256,
            "query_count": len(queries),
            "maximum_provider_calls": len(queries)
            * (4 if self.config.mode == "luna_reader_rag" else 2),
            "maximum_reserved_cost_usd": maximum_cost,
            "generation_model": self.config.models.answer,
            "pricing_revision": (
                _LUNA_PRICING_REVISION
                if self.config.mode == "luna_reader_rag"
                else MODEL_PRICING_REVISION
            ),
        }
        _atomic_bytes(
            resolved_run_dir / "preflight-summary.json",
            _canonical_json(safe_summary) + b"\n",
        )
        return preflight

    def _load_preflight(
        self, *, query_source: Path, run_dir: Path
    ) -> tuple[dict[str, Any], tuple[SelectedQuery, ...]]:
        frozen_path = run_dir / "frozen.json"
        if not frozen_path.is_file():
            raise RuntimeError("a matching preflight is required")
        try:
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("a matching preflight is required") from exc
        payload, queries = self._identity_payload(query_source)
        expected_sha = _sha256_bytes(_canonical_json(payload))
        if (
            not isinstance(frozen, dict)
            or frozen.get("frozen_manifest_sha256") != expected_sha
        ):
            raise RuntimeError("a matching preflight is required")
        return frozen, queries

    def _ensure_adapters(self) -> tuple[Retriever, ReaderAdapter | None, Answerer]:
        if self._retriever is not None and self._answerer is not None:
            return self._retriever, self._reader, self._answerer
        store = ArtifactStore.from_env()
        retriever = FullCorpusRawRetriever(
            config=self.config,
            artifact_store=store,
        )
        cache = LLMResponseCache(store, namespace=store.namespace)

        reader: ReaderAdapter | None = None
        if self.config.mode == "luna_reader_rag":
            reader_config = self.config.reader
            if reader_config is None:
                raise ValueError("luna_reader_rag reader configuration is unavailable")

            def read(
                bundle: EvidenceBundle, budget: CostBudget
            ) -> ReaderGenerationResult:
                request_bytes = _reader_request_bytes(
                    bundle,
                    model=reader_config.model,
                    revision=reader_config.revision,
                    provider=reader_config.provider,
                    max_tokens=reader_config.max_tokens,
                )
                if request_bytes > reader_config.request_byte_budget:
                    raise ValueError(
                        "all 50 complete passages cannot fit the configured "
                        "single-reader request"
                    )
                return generate_cached_reader(
                    bundle,
                    cache=cache,
                    provider_call=_openrouter,
                    budget=budget,
                    model=reader_config.model,
                    model_revision=reader_config.revision,
                    provider=reader_config.provider,
                    max_tokens=reader_config.max_tokens,
                    reading_scope="packet",
                )

            reader = read

        def answerer(bundle: EvidenceBundle, budget: CostBudget) -> GenerationResult:
            options: dict[str, Any] = {
                "cache": cache,
                "provider_call": _openrouter,
                "model": self.config.models.answer,
                "budget": budget,
            }
            if self.config.mode == "luna_reader_rag":
                options.update(
                    max_tokens=_LUNA_ANSWER_MAX_OUTPUT_TOKENS,
                    input_price_usd_per_million=(
                        _LUNA_ANSWER_INPUT_PRICE_USD_PER_MILLION
                    ),
                    output_price_usd_per_million=(
                        _LUNA_ANSWER_OUTPUT_PRICE_USD_PER_MILLION
                    ),
                    reasoning_effort=None,
                    seed=None,
                    allow_abstention=False,
                )
            return generate_cached_answer(bundle, **options)

        self._retriever = retriever
        self._reader = reader
        self._answerer = answerer
        return retriever, reader, answerer

    @staticmethod
    def _case_path(run_dir: Path, qid: str) -> Path:
        return run_dir / "cases" / f"{qid}.json"

    @staticmethod
    def _read_case(
        path: Path,
        *,
        config: ResearchConfig,
    ) -> tuple[ResearchCaseResult, dict[str, Any] | None, dict[str, Any]]:
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            payload = _canonical_json(envelope["result"])
            if envelope.get("schema") != _CASE_SCHEMA or envelope.get(
                "result_sha256"
            ) != _sha256_bytes(payload):
                raise ValueError
            result = msgspec.json.decode(payload, type=ResearchCaseResult)
            validate_case_result(result)
            submission = envelope["submission"]
            if not isinstance(submission, dict):
                raise ValueError
            submission_payload = _canonical_json(submission)
            if envelope.get("submission_sha256") != _sha256_bytes(submission_payload):
                raise ValueError
            validate_submission_record(submission)
            audit = envelope.get("reader_audit")
            if config.mode == "luna_reader_rag":
                audit_payload = _canonical_json(audit)
                if envelope.get("reader_audit_sha256") != _sha256_bytes(audit_payload):
                    raise ValueError
                audit = _validate_reader_audit(
                    audit, config=config, expected_submission_qid=result.qid
                )
            elif audit is not None:
                raise ValueError
            return result, audit, submission
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            msgspec.DecodeError,
            msgspec.ValidationError,
        ):
            raise ValueError("case artifact failed validation") from None

    @staticmethod
    def _write_case(
        path: Path,
        result: ResearchCaseResult,
        *,
        reader_audit: dict[str, Any] | None,
        submission: dict[str, Any],
    ) -> None:
        validate_case_result(result)
        validate_submission_record(submission)
        built = msgspec.to_builtins(result)
        payload = _canonical_json(built)
        submission_payload = _canonical_json(submission)
        envelope = {
            "schema": _CASE_SCHEMA,
            "result_sha256": _sha256_bytes(payload),
            "submission_sha256": _sha256_bytes(submission_payload),
            "result": built,
            "submission": submission,
        }
        if reader_audit is not None:
            audit_payload = _canonical_json(reader_audit)
            envelope["reader_audit_sha256"] = _sha256_bytes(audit_payload)
            envelope["reader_audit"] = reader_audit
        _atomic_bytes(path, _canonical_json(envelope) + b"\n")

    @staticmethod
    def _write_submission_files(
        run_dir: Path,
        submissions: tuple[dict[str, Any], ...],
    ) -> None:
        by_language: dict[str, list[dict[str, Any]]] = {}
        for submission in submissions:
            validate_submission_record(submission)
            language = str(submission["language"])
            by_language.setdefault(language, []).append(submission)
        for language, rows in by_language.items():
            payload = b"".join(_canonical_json(row) + b"\n" for row in rows)
            _atomic_bytes(run_dir / "submission-files" / f"{language}.jsonl", payload)

    def _run_case(
        self,
        *,
        query: SelectedQuery,
        retriever: Retriever,
        reader: ReaderAdapter | None,
        answerer: Answerer,
        budget: CostBudget,
    ) -> tuple[ResearchCaseResult, dict[str, Any] | None, dict[str, Any]]:
        ranked = retriever.search(query)
        if ranked.qid != query.qid or ranked.question_sha256 != query.text_sha256:
            raise ValueError("retrieval result does not match the selected query")
        bundle = build_evidence_bundle(
            qid=query.qid,
            language=query.language,
            question=query.text,
            retrieved_docids=ranked.retrieved_docids,
            reranked_passages=ranked.passages,
            passage_limit=self.config.reranking.answer_passages,
        )
        reader_generation: ReaderGenerationResult | None = None
        reader_failure: ReaderOutputInvalid | None = None
        answer_bundle = bundle
        if self.config.mode == "luna_reader_rag":
            if reader is None:
                raise ValueError("luna_reader_rag reader adapter is unavailable")
            try:
                reader_generation = reader(bundle, budget)
            except ReaderOutputInvalid as exc:
                reader_failure = exc
            else:
                if reader_generation.record.qid != query.qid:
                    raise ValueError("reader result does not match the selected query")

                assembly = assemble_reader_bundle(
                    bundle,
                    reader_generation.record,
                    expected_provider=self.config.reader.provider
                    if self.config.reader is not None
                    else None,
                )
                if assembly.bundle is not None:
                    answer_bundle = assembly.bundle
        generation = answerer(answer_bundle, budget)
        answer = validate_answer(
            answer_bundle,
            generation.record.answer,
            allow_uncited_substantive=generation.fallback_reason is not None,
        )
        usage_record = generation.record.usage
        documents = tuple(dict.fromkeys(row.docid for row in answer_bundle.passages))
        cited = set(answer.cited_handles)
        audits = tuple(
            DocumentAudit(
                docid=docid,
                selection_stage="answer_passage",
                accepted_fact=any(
                    row.docid == docid and row.handle in cited
                    for row in answer_bundle.passages
                ),
            )
            for docid in documents
        )
        insufficient = answer.exact_answer.casefold() == "insufficient evidence"
        reader_needs = (
            tuple(
                dict.fromkeys(
                    need.need
                    for need in reader_generation.record.unresolved_needs
                )
            )
            if reader_generation is not None
            else ()
        )
        if insufficient or generation.fallback_reason is not None or reader_failure:
            evidence_status: EvidenceStatus = "best_effort"
        elif reader_needs or (
            reader_generation is not None
            and reader_generation.record.status == "partial"
        ):
            evidence_status = "partial"
        else:
            evidence_status = "supported"
        usage = ResearchUsage(
            provider_calls=(
                generation.provider_calls
                + (reader_generation.provider_calls if reader_generation else 0)
                + (reader_failure.provider_calls if reader_failure else 0)
            ),
            cache_hits=(
                int(generation.cache_hit)
                + (int(reader_generation.cache_hit) if reader_generation else 0)
            ),
            prompt_tokens=(
                _usage_int(usage_record, "prompt_tokens")
                + (reader_generation.new_prompt_tokens if reader_generation else 0)
                + (reader_failure.prompt_tokens if reader_failure else 0)
            ),
            completion_tokens=(
                _usage_int(usage_record, "completion_tokens")
                + (reader_generation.new_completion_tokens if reader_generation else 0)
                + (reader_failure.completion_tokens if reader_failure else 0)
            ),
            latency_ms=(
                ranked.search_audit.latency_ms
                + max(0, round(generation.record.latency_seconds * 1000))
                + (
                    max(0, round(reader_generation.new_latency_seconds * 1000))
                    if reader_generation
                    else 0
                )
                + (
                    max(0, round(reader_failure.latency_seconds * 1000))
                    if reader_failure
                    else 0
                )
            ),
            cost_usd=(
                generation.new_reported_cost_usd
                + (
                    reader_generation.new_reported_cost_usd
                    if reader_generation
                    else 0.0
                )
                + (reader_failure.reported_cost_usd if reader_failure else 0.0)
            ),
            searches=1,
            documents=len(documents),
        )
        result = ResearchCaseResult(
            qid=query.qid,
            answer=answer.exact_answer,
            citations=answer.cited_handles,
            evidence_status=evidence_status,
            unresolved_needs=(
                ("The supplied corpus evidence was insufficient.",)
                if insufficient
                else reader_needs
            ),
            searches=(ranked.search_audit,),
            documents_read=audits,
            usage=usage,
        )
        validate_case_result(result)
        submission_bundle = msgspec.structs.replace(
            answer_bundle,
            retrieved_docids=bundle.retrieved_docids,
        )
        submission = build_submission_record(
            submission_bundle,
            generation.record,
            retriever=_RETRIEVER_LABEL,
        )
        validate_submission_record(submission)
        audit = None
        if reader_generation is not None or reader_failure is not None:
            reader_config = self.config.reader
            if reader_config is None:
                raise ValueError("reader result has no reader configuration")
            if reader_generation is not None:
                reader_record = msgspec.to_builtins(reader_generation.record)
                reader_outcome = "validated"
                validation_errors: list[str] = []
                reader_calls = reader_generation.provider_calls
                reader_cache_hit = reader_generation.cache_hit
                reader_prompt_tokens = reader_generation.new_prompt_tokens
                reader_completion_tokens = reader_generation.new_completion_tokens
                reader_latency_seconds = reader_generation.new_latency_seconds
                reader_cost_usd = reader_generation.new_reported_cost_usd
            else:
                assert reader_failure is not None
                reader_record = None
                reader_outcome = "invalid_output_raw_fallback"
                validation_errors = list(reader_failure.validation_errors)
                reader_calls = reader_failure.provider_calls
                reader_cache_hit = False
                reader_prompt_tokens = reader_failure.prompt_tokens
                reader_completion_tokens = reader_failure.completion_tokens
                reader_latency_seconds = reader_failure.latency_seconds
                reader_cost_usd = reader_failure.reported_cost_usd
            request_bytes = _reader_request_bytes(
                bundle,
                model=reader_config.model,
                revision=reader_config.revision,
                provider=reader_config.provider,
                max_tokens=reader_config.max_tokens,
            )
            audit = {
                "schema": "mast-reader-audit-v1",
                "qid": query.qid,
                "source_bundle": msgspec.to_builtins(bundle),
                "source_packet_sha256": source_packet_sha256(bundle),
                "input_passage_count": len(bundle.passages),
                "request_bytes": request_bytes,
                "request_byte_budget": reader_config.request_byte_budget,
                "reader_record": reader_record,
                "reader_outcome": reader_outcome,
                "validation_errors": validation_errors,
                "assembled_bundle": msgspec.to_builtins(answer_bundle),
                "reader_usage": {
                    "provider_calls": reader_calls,
                    "cache_hit": reader_cache_hit,
                    "prompt_tokens": reader_prompt_tokens,
                    "completion_tokens": reader_completion_tokens,
                    "latency_ms": max(
                        0,
                        round(reader_latency_seconds * 1000),
                    ),
                    "cost_usd": reader_cost_usd,
                },
                "answer_usage": {
                    "provider_calls": generation.provider_calls,
                    "cache_hit": generation.cache_hit,
                    "prompt_tokens": _usage_int(usage_record, "prompt_tokens"),
                    "completion_tokens": _usage_int(usage_record, "completion_tokens"),
                    "latency_ms": max(
                        0, round(generation.record.latency_seconds * 1000)
                    ),
                    "cost_usd": generation.new_reported_cost_usd,
                },
                "answer_model": generation.record.model_requested,
                "answer_fallback_reason": generation.fallback_reason,
            }
        return result, audit, submission

    def run(self, *, query_source: Path, run_dir: Path) -> ResearchRunResult:
        """Run or resume every selected case under the matching preflight."""

        resolved_run_dir = _validate_run_dir(run_dir)
        frozen, queries = self._load_preflight(
            query_source=Path(query_source), run_dir=resolved_run_dir
        )
        completed: dict[
            str, tuple[ResearchCaseResult, dict[str, Any] | None, dict[str, Any]]
        ] = {}
        for query in queries:
            path = self._case_path(resolved_run_dir, query.qid)
            if path.exists():
                completed[query.qid] = self._read_case(path, config=self.config)
        incomplete = tuple(query for query in queries if query.qid not in completed)
        if incomplete:
            retriever, reader, answerer = self._ensure_adapters()
            prior_attempt_usage = _read_attempt_usage(resolved_run_dir)
            prior_spent_usd = float(prior_attempt_usage["reported_cost_usd"])
            budget = CostBudget(
                float(frozen["maximum_reserved_cost_usd"]),
                spent_usd=prior_spent_usd,
            )
            cases_before = len(completed)
            attempt_status = "failed"
            try:
                for query in incomplete:
                    case, reader_audit, submission = self._run_case(
                        query=query,
                        retriever=retriever,
                        reader=reader,
                        answerer=answerer,
                        budget=budget,
                    )
                    self._write_case(
                        self._case_path(resolved_run_dir, query.qid),
                        case,
                        reader_audit=reader_audit,
                        submission=submission,
                    )
                    completed[query.qid] = (case, reader_audit, submission)
                attempt_status = "complete"
            finally:
                _write_attempt_usage(
                    resolved_run_dir,
                    status=attempt_status,
                    budget=budget,
                    cases_before=cases_before,
                    cases_after=len(completed),
                    starting_spent_usd=prior_spent_usd,
                )
        cases = tuple(completed[query.qid][0] for query in queries)
        submissions = tuple(completed[query.qid][2] for query in queries)
        self._write_submission_files(resolved_run_dir, submissions)
        result = ResearchRunResult(
            schema="mast-research-result-v1",
            run_id=str(frozen["run_id"]),
            cases=cases,
            usage=_sum_usage(tuple(case.usage for case in cases)),
            frozen_manifest_sha256=str(frozen["frozen_manifest_sha256"]),
        )
        _atomic_bytes(
            resolved_run_dir / "result.json",
            msgspec.json.encode(result) + b"\n",
        )
        safe_summary = {
            "schema": result.schema,
            "status": "complete",
            "run_id": result.run_id,
            "frozen_manifest_sha256": result.frozen_manifest_sha256,
            "case_count": len(result.cases),
            "evidence_status_counts": {
                status: sum(case.evidence_status == status for case in result.cases)
                for status in ("supported", "partial", "best_effort")
            },
            "usage": msgspec.to_builtins(result.usage),
            "attempt_usage": _read_attempt_usage(resolved_run_dir),
            "reader_outcome_counts": {
                outcome: sum(
                    audit is not None and audit.get("reader_outcome") == outcome
                    for _, audit, _ in completed.values()
                )
                for outcome in ("validated", "invalid_output_raw_fallback")
            }
            if self.config.mode == "luna_reader_rag"
            else {},
            "answer_fallback_count": sum(
                audit is not None and audit.get("answer_fallback_reason") is not None
                for _, audit, _ in completed.values()
            )
            if self.config.mode == "luna_reader_rag"
            else 0,
        }
        _atomic_bytes(
            resolved_run_dir / "summary.json",
            _canonical_json(safe_summary) + b"\n",
        )
        return result


__all__ = ["ResearchRunner"]
