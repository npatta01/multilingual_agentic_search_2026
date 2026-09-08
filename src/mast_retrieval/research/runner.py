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
from mast_retrieval.rag import (
    ANSWER_RESPONSE_FORMAT,
    GENERATION_MODEL,
    MODEL_INPUT_PRICE_USD_PER_MILLION,
    MODEL_OUTPUT_PRICE_USD_PER_MILLION,
    MODEL_PRICING_REVISION,
    OPENROUTER_URL,
    REQUEST_FIXED_INPUT_TOKEN_OVERHEAD,
    SYSTEM_PROMPT,
    CostBudget,
    EvidenceBundle,
    GenerationResult,
    build_evidence_bundle,
    generate_cached_answer,
    validate_answer,
)
from mast_retrieval.research.config import ResearchConfig, load_research_config
from mast_retrieval.research.contracts import (
    DocumentAudit,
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
_CASE_SCHEMA = "mast-research-case-envelope-v1"
_MAX_GENERATION_TOKENS = 1_500
_MAX_INPUT_TOKENS_PER_PASSAGE = 8_192


class Retriever(Protocol):
    def search(self, query: SelectedQuery) -> RankedEvidence: ...


class Answerer(Protocol):
    def __call__(
        self, bundle: EvidenceBundle, budget: CostBudget
    ) -> GenerationResult: ...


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
    ) -> None:
        self.config = config
        self._config_path = config_path
        self._retriever = retriever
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
    ) -> ResearchRunner:
        return cls(
            config=config,
            config_path=None,
            retriever=retriever,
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
        module_paths = (
            Path(__file__),
            Path(__file__).with_name("raw_retrieval.py"),
            Path(__file__).parents[1] / "rag.py",
        )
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
        payload, queries = self._identity_payload(Path(query_source))
        manifest_sha256 = _sha256_bytes(_canonical_json(payload))
        run_id = f"research-{manifest_sha256[:16]}"
        maximum_cost = self._maximum_reserved_cost(len(queries))
        frozen = {
            **payload,
            "run_id": run_id,
            "frozen_manifest_sha256": manifest_sha256,
            "maximum_provider_calls": len(queries) * 2,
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
            "maximum_provider_calls": len(queries) * 2,
            "maximum_reserved_cost_usd": maximum_cost,
            "generation_model": GENERATION_MODEL,
            "pricing_revision": MODEL_PRICING_REVISION,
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

    def _ensure_adapters(self) -> tuple[Retriever, Answerer]:
        if self._retriever is not None and self._answerer is not None:
            return self._retriever, self._answerer
        store = ArtifactStore.from_env()
        retriever = FullCorpusRawRetriever(
            config=self.config,
            artifact_store=store,
        )
        cache = LLMResponseCache(store, namespace=store.namespace)

        def answerer(bundle: EvidenceBundle, budget: CostBudget) -> GenerationResult:
            return generate_cached_answer(
                bundle,
                cache=cache,
                provider_call=_openrouter,
                model=self.config.models.answer,
                budget=budget,
            )

        self._retriever = retriever
        self._answerer = answerer
        return retriever, answerer

    @staticmethod
    def _case_path(run_dir: Path, qid: str) -> Path:
        return run_dir / "cases" / f"{qid}.json"

    @staticmethod
    def _read_case(path: Path) -> ResearchCaseResult:
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            payload = _canonical_json(envelope["result"])
            if envelope.get("schema") != _CASE_SCHEMA or envelope.get(
                "result_sha256"
            ) != _sha256_bytes(payload):
                raise ValueError
            result = msgspec.json.decode(payload, type=ResearchCaseResult)
            validate_case_result(result)
            return result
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
    def _write_case(path: Path, result: ResearchCaseResult) -> None:
        validate_case_result(result)
        built = msgspec.to_builtins(result)
        payload = _canonical_json(built)
        envelope = {
            "schema": _CASE_SCHEMA,
            "result_sha256": _sha256_bytes(payload),
            "result": built,
        }
        _atomic_bytes(path, _canonical_json(envelope) + b"\n")

    def _run_case(
        self,
        *,
        query: SelectedQuery,
        retriever: Retriever,
        answerer: Answerer,
        budget: CostBudget,
    ) -> ResearchCaseResult:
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
        generation = answerer(bundle, budget)
        answer = validate_answer(bundle, generation.record.answer)
        usage_record = generation.record.usage
        documents = tuple(dict.fromkeys(row.docid for row in bundle.passages))
        cited = set(answer.cited_handles)
        audits = tuple(
            DocumentAudit(
                docid=docid,
                selection_stage="answer_passage",
                accepted_fact=any(
                    row.docid == docid and row.handle in cited
                    for row in bundle.passages
                ),
            )
            for docid in documents
        )
        insufficient = answer.exact_answer.casefold() == "insufficient evidence"
        usage = ResearchUsage(
            provider_calls=generation.provider_calls,
            cache_hits=int(generation.cache_hit),
            prompt_tokens=_usage_int(usage_record, "prompt_tokens"),
            completion_tokens=_usage_int(usage_record, "completion_tokens"),
            latency_ms=ranked.search_audit.latency_ms
            + max(0, round(generation.record.latency_seconds * 1000)),
            cost_usd=generation.new_reported_cost_usd,
            searches=1,
            documents=len(documents),
        )
        result = ResearchCaseResult(
            qid=query.qid,
            answer=answer.exact_answer,
            citations=answer.cited_handles,
            evidence_status="best_effort" if insufficient else "supported",
            unresolved_needs=(
                ("The supplied corpus evidence was insufficient.",)
                if insufficient
                else ()
            ),
            searches=(ranked.search_audit,),
            documents_read=audits,
            usage=usage,
        )
        validate_case_result(result)
        return result

    def run(self, *, query_source: Path, run_dir: Path) -> ResearchRunResult:
        """Run or resume every selected case under the matching preflight."""

        resolved_run_dir = _validate_run_dir(run_dir)
        frozen, queries = self._load_preflight(
            query_source=Path(query_source), run_dir=resolved_run_dir
        )
        completed: dict[str, ResearchCaseResult] = {}
        for query in queries:
            path = self._case_path(resolved_run_dir, query.qid)
            if path.exists():
                completed[query.qid] = self._read_case(path)
        incomplete = tuple(query for query in queries if query.qid not in completed)
        if incomplete:
            retriever, answerer = self._ensure_adapters()
            budget = CostBudget(float(frozen["maximum_reserved_cost_usd"]))
            for query in incomplete:
                case = self._run_case(
                    query=query,
                    retriever=retriever,
                    answerer=answerer,
                    budget=budget,
                )
                self._write_case(self._case_path(resolved_run_dir, query.qid), case)
                completed[query.qid] = case
        cases = tuple(completed[query.qid] for query in queries)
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
        }
        _atomic_bytes(
            resolved_run_dir / "summary.json",
            _canonical_json(safe_summary) + b"\n",
        )
        return result


__all__ = ["ResearchRunner"]
