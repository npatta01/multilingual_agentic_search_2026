#!/usr/bin/env python3
"""Run the bounded Issue #13 raw-query RAG smoke.

Every output from this runner is private. Only a separately reviewed sanitized
experiment record belongs in Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import msgspec

import mast_retrieval.rag as rag_module
from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import (
    ANSWER_RESPONSE_FORMAT,
    GENERATION_MODEL,
    MODEL_INPUT_PRICE_USD_PER_MILLION,
    MODEL_OUTPUT_PRICE_USD_PER_MILLION,
    MODEL_PRICING_REVISION,
    OPENROUTER_URL,
    SYSTEM_PROMPT,
    CostBudget,
    CostCapExceeded,
    EvidenceBundle,
    InvalidProviderResponseError,
    build_evidence_bundle,
    build_generation_request,
    build_submission_record,
    generate_cached_answer,
    safe_max_request_cost_usd,
    validate_submission_record,
)
from mast_retrieval.types import Passage, ScoredPassage

SCHEMA = "mast-issue13-raw-rag-v1"
UPSTREAM_SCHEMA = "mast-issue7-planning-eval-v1"
RETRIEVER_MODEL = "Qwen/Qwen3-Embedding-8B"
RETRIEVER_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
RUNNER_PATH = Path(__file__).resolve()
RAG_MODULE_PATH = Path(rag_module.__file__).resolve()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(_canonical_json(value) + b"\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"private artifact is not a JSON object: {path.name}")
    return value


def _load_queries(path: Path) -> dict[str, str]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = {str(row["qid"]): str(row["query"]) for row in rows}
    if len(result) != len(rows) or any(not value.strip() for value in result.values()):
        raise ValueError("private query file contains invalid or duplicate rows")
    return result


def _passage(value: Mapping[str, Any]) -> Passage:
    required = {
        "passage_id",
        "docid",
        "ordinal",
        "start_char",
        "end_char",
        "text",
        "text_sha256",
    }
    if set(value) != required:
        raise ValueError("upstream passage schema is invalid")
    return Passage(
        passage_id=str(value["passage_id"]),
        docid=str(value["docid"]),
        ordinal=int(value["ordinal"]),
        start_char=int(value["start_char"]),
        end_char=int(value["end_char"]),
        text=str(value["text"]),
        text_sha256=str(value["text_sha256"]),
    )


def _language(qid: str) -> str:
    language, separator, _rest = qid.partition("-")
    if not separator or not language:
        raise ValueError("query ID does not contain a language prefix")
    return language


def load_bundles(
    *,
    queries_path: Path,
    retrieval_path: Path,
    reranker_path: Path,
    qids: Sequence[str],
    passage_limit: int,
) -> tuple[EvidenceBundle, ...]:
    """Load the raw-query arm and order every candidate by saved reranker score."""

    retrieval = _read_json(retrieval_path)
    reranker = _read_json(reranker_path)
    if (
        retrieval.get("schema") != UPSTREAM_SCHEMA
        or retrieval.get("status") != "retrieved"
    ):
        raise ValueError("Issue #7 retrieval artifact is invalid")
    if (
        reranker.get("schema") != UPSTREAM_SCHEMA
        or reranker.get("status") != "reranked"
    ):
        raise ValueError("Issue #7 reranker artifact is invalid")
    if reranker.get("retrieval_sha256") != _sha256_file(retrieval_path):
        raise ValueError("Issue #7 reranker does not match retrieval bytes")
    if reranker.get("model_id") != RERANKER_MODEL:
        raise ValueError("Issue #7 reranker model is not the retained baseline")
    if reranker.get("model_revision") != RERANKER_REVISION:
        raise ValueError("Issue #7 reranker revision is not the retained pin")
    questions = _load_queries(queries_path)
    retrieval_by_qid = {str(row["qid"]): row for row in retrieval.get("items", [])}
    reranker_by_qid = {str(row["qid"]): row for row in reranker.get("items", [])}
    if len(retrieval_by_qid) != len(retrieval.get("items", [])):
        raise ValueError("Issue #7 retrieval contains duplicate qids")
    if len(reranker_by_qid) != len(reranker.get("items", [])):
        raise ValueError("Issue #7 reranker contains duplicate qids")
    bundles: list[EvidenceBundle] = []
    for qid in qids:
        question = questions.get(qid)
        retrieval_item = retrieval_by_qid.get(qid)
        reranker_item = reranker_by_qid.get(qid)
        if question is None or retrieval_item is None or reranker_item is None:
            raise ValueError("requested qid is absent from an upstream artifact")
        if retrieval_item.get("query_sha256") != _sha256_text(question):
            raise ValueError("Issue #7 retrieval query hash mismatch")
        if reranker_item.get("query_sha256") != _sha256_text(question):
            raise ValueError("Issue #7 reranker query hash mismatch")
        lanes = retrieval_item.get("lanes")
        if not isinstance(lanes, list) or not lanes or lanes[0].get("lane_index") != 0:
            raise ValueError("Issue #7 raw-query retrieval lane is missing")
        documents = lanes[0].get("documents")
        if not isinstance(documents, list) or not documents:
            raise ValueError("Issue #7 raw-query document ranking is missing")
        retrieved_docids = tuple(str(row["docid"]) for row in documents)
        candidate_ids = tuple(
            str(value) for value in retrieval_item["baseline_candidates"]
        )
        scores = reranker_item.get("scores")
        passages = retrieval_item.get("passages")
        if not isinstance(scores, dict) or not isinstance(passages, dict):
            raise ValueError("Issue #7 reranker scores or passages are missing")
        if any(value not in scores or value not in passages for value in candidate_ids):
            raise ValueError("Issue #7 raw candidate is absent from scores or passages")
        ordered_ids = sorted(
            candidate_ids, key=lambda value: (-float(scores[value]), value)
        )
        ordered = tuple(
            ScoredPassage(_passage(passages[value]), float(scores[value]))
            for value in ordered_ids
        )
        bundles.append(
            build_evidence_bundle(
                qid=qid,
                language=_language(qid),
                question=question,
                retrieved_docids=retrieved_docids,
                reranked_passages=ordered,
                passage_limit=passage_limit,
            )
        )
    return tuple(bundles)


def _selected_qids(value: str) -> tuple[str, ...]:
    qids = tuple(item.strip() for item in value.split(",") if item.strip())
    if not qids or len(qids) > 5 or len(set(qids)) != len(qids):
        raise ValueError("qids must contain one to five unique comma-separated IDs")
    return qids


def _preflight_identity(
    args: argparse.Namespace, bundles: Sequence[EvidenceBundle]
) -> str:
    value = {
        "schema": SCHEMA,
        "queries_sha256": _sha256_file(args.queries),
        "retrieval_sha256": _sha256_file(args.retrieval),
        "reranker_sha256": _sha256_file(args.reranker),
        "qids_sha256": _sha256_bytes(_canonical_json([row.qid for row in bundles])),
        "bundle_sha256": _sha256_bytes(msgspec.json.encode(tuple(bundles))),
        "passage_limit": args.passage_limit,
        "generation_model": GENERATION_MODEL,
        "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "response_schema_sha256": _sha256_bytes(
            _canonical_json(ANSWER_RESPONSE_FORMAT)
        ),
        "rag_module_sha256": _sha256_file(RAG_MODULE_PATH),
        "runner_sha256": _sha256_file(RUNNER_PATH),
        "cost_cap_usd": args.cost_cap_usd,
    }
    return _sha256_bytes(_canonical_json(value))


def _load_from_args(args: argparse.Namespace) -> tuple[EvidenceBundle, ...]:
    return load_bundles(
        queries_path=args.queries,
        retrieval_path=args.retrieval,
        reranker_path=args.reranker,
        qids=_selected_qids(args.qids),
        passage_limit=args.passage_limit,
    )


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Build sealed evidence and record bounds without opening cache or provider."""

    if not isinstance(args.cost_cap_usd, float) or not 0 < args.cost_cap_usd <= 2:
        raise ValueError("cost_cap_usd must be a float between zero and two")
    ArtifactStore.require_ignored_git_location(args.run_dir)
    if (args.run_dir / "generation-summary.json").exists() or (
        args.run_dir / "generation-failure-summary.json"
    ).exists():
        raise RuntimeError("completed or paid-failed run directory is immutable")
    bundles = _load_from_args(args)
    requests = [build_generation_request(bundle) for bundle in bundles]
    repair_requests = [
        build_generation_request(bundle, repair=True) for bundle in bundles
    ]
    maximum_reserved_cost = sum(
        safe_max_request_cost_usd(request)
        for request in (*requests, *repair_requests)
    )
    if maximum_reserved_cost > args.cost_cap_usd:
        raise ValueError("cost cap is below the conservative provider-call bound")
    prompt_chars = sum(
        len(str(request["messages"][1]["content"])) for request in requests
    )
    private_payload = {
        "schema": SCHEMA,
        "status": "evidence_bundles_ready",
        "items": [msgspec.to_builtins(bundle) for bundle in bundles],
    }
    _atomic_json(args.run_dir / "evidence-bundles.json", private_payload)
    summary = {
        "schema": SCHEMA,
        "status": "preflight_passed",
        "preflight_identity": _preflight_identity(args, bundles),
        "query_count": len(bundles),
        "passage_limit": args.passage_limit,
        "passage_count": sum(len(bundle.passages) for bundle in bundles),
        "retrieved_document_count": sum(
            len(bundle.retrieved_docids) for bundle in bundles
        ),
        "prompt_characters": prompt_chars,
        "conservative_prompt_token_upper_bound": math.ceil(prompt_chars / 2),
        "maximum_provider_calls": len(bundles) * 2,
        "maximum_reserved_cost_usd": maximum_reserved_cost,
        "pricing_revision": MODEL_PRICING_REVISION,
        "input_price_usd_per_million": MODEL_INPUT_PRICE_USD_PER_MILLION,
        "output_price_usd_per_million": MODEL_OUTPUT_PRICE_USD_PER_MILLION,
        "cost_cap_usd": args.cost_cap_usd,
        "generation_model": GENERATION_MODEL,
        "retriever_model": RETRIEVER_MODEL,
        "retriever_revision": RETRIEVER_REVISION,
        "reranker_model": RERANKER_MODEL,
        "reranker_revision": RERANKER_REVISION,
        "queries_sha256": _sha256_file(args.queries),
        "retrieval_sha256": _sha256_file(args.retrieval),
        "reranker_sha256": _sha256_file(args.reranker),
        "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
        "response_schema_sha256": _sha256_bytes(
            _canonical_json(ANSWER_RESPONSE_FORMAT)
        ),
        "rag_module_sha256": _sha256_file(RAG_MODULE_PATH),
        "runner_sha256": _sha256_file(RUNNER_PATH),
    }
    _atomic_json(args.run_dir / "preflight-summary.json", summary)
    return summary


def _cache() -> LLMResponseCache:
    store = ArtifactStore.from_env()
    return LLMResponseCache(store, namespace=store.namespace)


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
                "X-Title": "MAST 2026 private raw-query RAG smoke",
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


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            for row in rows:
                validate_submission_record(row)
                handle.write(_canonical_json(row).decode("utf-8") + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generate(args: argparse.Namespace) -> dict[str, Any]:
    """Generate or replay all preflighted bundles under one strict total cap."""

    ArtifactStore.require_ignored_git_location(args.run_dir)
    bundles = _load_from_args(args)
    summary_path = args.run_dir / "preflight-summary.json"
    if not summary_path.exists():
        raise RuntimeError("a matching no-call preflight is required")
    preflight_summary = _read_json(summary_path)
    if preflight_summary.get("preflight_identity") != _preflight_identity(
        args, bundles
    ):
        raise RuntimeError("generation inputs do not match the no-call preflight")
    generation_summary_path = args.run_dir / "generation-summary.json"
    failure_summary_path = args.run_dir / "generation-failure-summary.json"
    if generation_summary_path.exists() and failure_summary_path.exists():
        raise RuntimeError("run directory contains conflicting generation summaries")
    if failure_summary_path.exists():
        raise RuntimeError("paid failure already exists; use a new run directory")
    replay_only = generation_summary_path.exists()
    existing_generation = (
        _read_json(generation_summary_path) if replay_only else None
    )
    if (
        existing_generation is not None
        and existing_generation.get("preflight_identity")
        != preflight_summary["preflight_identity"]
    ):
        raise RuntimeError("existing generation summary has different provenance")

    def provider_call(body: Mapping[str, Any]) -> tuple[dict[str, Any], float]:
        if replay_only:
            raise RuntimeError(
                "completed run is replay-only and requires a valid cache hit"
            )
        return _openrouter(body)

    cache = _cache()
    outputs: list[dict[str, Any]] = []
    calls = 0
    hits = 0
    repairs = 0
    cost = 0.0
    publication_failures = 0
    budget = CostBudget(args.cost_cap_usd)
    try:
        for bundle in bundles:
            result = generate_cached_answer(
                bundle,
                cache=cache,
                provider_call=provider_call,
                budget=budget,
            )
            calls += result.provider_calls
            hits += int(result.cache_hit)
            repairs += int(result.repair_used)
            cost += result.new_reported_cost_usd
            publication_failures += int(result.l2_published is False)
            outputs.append(
                build_submission_record(
                    bundle,
                    result.record,
                    retriever=f"{RETRIEVER_MODEL} + {RERANKER_MODEL}",
                )
            )
    except (CostCapExceeded, InvalidProviderResponseError) as exc:
        failure = {
            "schema": SCHEMA,
            "status": "generation_failed",
            "preflight_identity": preflight_summary["preflight_identity"],
            "completed_query_count": len(outputs),
            "new_provider_calls": calls + int(getattr(exc, "provider_calls", 0)),
            "known_reported_cost_usd": cost
            + float(getattr(exc, "reported_cost_usd", 0.0)),
            "budget_accounted_cost_usd": budget.spent_usd,
            "cost_cap_usd": args.cost_cap_usd,
            "failure_type": type(exc).__name__,
        }
        _atomic_json(args.run_dir / "generation-failure-summary.json", failure)
        raise
    output_path = args.run_dir / "output.jsonl"
    _write_jsonl(output_path, outputs)
    summary = {
        "schema": SCHEMA,
        "status": "generated_and_validated",
        "preflight_identity": preflight_summary["preflight_identity"],
        "query_count": len(outputs),
        "new_provider_calls": calls,
        "cache_hits": hits,
        "repair_count": repairs,
        "new_reported_cost_usd": cost,
        "budget_accounted_cost_usd": budget.spent_usd,
        "cost_cap_usd": args.cost_cap_usd,
        "l2_publication_failures": publication_failures,
        "output_sha256": _sha256_file(output_path),
        "output_row_count": len(outputs),
    }
    if generation_summary_path.exists():
        existing = existing_generation
        if existing is None:
            raise AssertionError("replay summary disappeared during generation")
        if (
            existing.get("preflight_identity") != summary["preflight_identity"]
            or existing.get("output_sha256") != summary["output_sha256"]
        ):
            raise RuntimeError("existing generation summary has different provenance")
        if calls:
            raise RuntimeError("paid generation already exists for this run directory")
        _atomic_json(args.run_dir / "replay-summary.json", summary)
    else:
        _atomic_json(generation_summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "generate"))
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--reranker", type=Path, required=True)
    parser.add_argument("--qids", required=True)
    parser.add_argument("--passage-limit", type=int, default=20)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cost-cap-usd", type=float, default=0.5)
    args = parser.parse_args()
    result = preflight(args) if args.command == "preflight" else generate(args)
    print(_canonical_json(result).decode("utf-8"))


if __name__ == "__main__":
    main()
