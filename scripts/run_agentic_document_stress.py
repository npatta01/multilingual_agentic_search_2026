#!/usr/bin/env python3
"""Run the bounded English document-focused agentic search experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from mast_retrieval.agentic_documents import (
    AgenticLimits,
    QueryResearchState,
    advance_after_reflection,
    validate_answer,
    validate_extraction,
)
from mast_retrieval.agentic_search import FIXED_RERANK_PASSAGES
from mast_retrieval.subresearch import SubresearcherLimits

SCHEMA = "mast-agentic-doc-english-stress-v2"
CONTRACT_SCHEMA = "generic-evidence-obligation-v1"
QUERY_REVISION = "a03771f51db22a0385e1ee36ff2776f11092ec53"
CORPUS_REVISION = "8c0eab1689410716fe699083b4ea5898e7cc3673"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
EMBEDDING_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
RERANKER_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
TOP_DOCUMENTS = 500
PASSAGES_PER_DOCUMENT = 8
RAW_PASSAGES = 100
CALIBRATION_QIDS = ("en-1212", "en-354", "en-58", "en-52")
GATE_SEED = "mast-agentic-doc-english-stress-v2-fresh-gate"
MAX_INCOMPLETE_ENVELOPE_RETRIES_TOTAL = 50


def bounded_openai_provider_route() -> dict[str, Any]:
    """Pin the same model revision to healthy standard OpenAI capacity."""

    return {
        "only": ["openai"],
        "sort": "price",
        "max_price": {"prompt": 0.22, "completion": 1.32},
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
    }


def adapt_openai_route_request(body: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt Azure's output-token field to the healthy OpenAI endpoint contract."""

    result = dict(body)
    maximum = result.pop("max_completion_tokens", None)
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("request must contain a positive max_completion_tokens")
    result["max_tokens"] = maximum
    result["provider"] = bounded_openai_provider_route()
    return result


def retry_incomplete_provider_envelope(
    *,
    call: Callable[[], tuple[dict[str, Any], float]],
    validate: Callable[[dict[str, Any]], None],
    on_invalid: Callable[[int, dict[str, Any], ValueError], None],
    before_retry: Callable[[int, ValueError], None] | None = None,
) -> tuple[dict[str, Any], float, int]:
    """Retry one incomplete HTTP-success provider envelope exactly once."""

    total_latency = 0.0
    for attempt in (1, 2):
        response, latency = call()
        total_latency += latency
        try:
            validate(response)
        except ValueError as error:
            on_invalid(attempt, response, error)
            if attempt == 2:
                raise
            if before_retry is not None:
                before_retry(attempt, error)
            continue
        return response, total_latency, attempt
    raise AssertionError("unreachable")


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(_canonical_json(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _load_queries(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("private query row must be an object")
        qid = value.get("qid")
        query = value.get("query")
        if (
            not isinstance(qid, str)
            or not qid.startswith("en-")
            or not isinstance(query, str)
            or not query.strip()
        ):
            raise ValueError("private query row is invalid")
        rows.append((qid, query))
    if len(rows) != 50:
        raise ValueError("private query input must contain exactly 50 English rows")
    if len({qid for qid, _query in rows}) != len(rows):
        raise ValueError("private query input contains duplicate qids")
    return rows


def _validate_index(path: Path) -> int:
    value = json.loads(path.read_text(encoding="utf-8"))
    shards = value.get("shards") if isinstance(value, dict) else None
    if not isinstance(shards, list) or len(shards) != 7:
        raise ValueError("full index input must contain exactly seven shards")
    if any(not isinstance(row, dict) for row in shards):
        raise ValueError("full index shard record is invalid")
    identities: list[tuple[str, str]] = []
    for row in shards:
        embedding = row.get("embedding_manifest_path")
        passages = row.get("passage_path")
        if (
            not isinstance(embedding, str)
            or not embedding.strip()
            or not isinstance(passages, str)
            or not passages.strip()
        ):
            raise ValueError("full index shard identity is incomplete")
        identities.append((embedding.strip(), passages.strip()))
    if (
        len(identities) != len(set(identities))
        or len({embedding for embedding, _passages in identities}) != len(identities)
        or len({passages for _embedding, passages in identities}) != len(identities)
    ):
        raise ValueError("full index contains duplicate shard identities")
    return len(shards)


def select_fresh_gate_qid(qids: tuple[str, ...]) -> str:
    """Select a fresh gate qid without observing any query text."""

    eligible = sorted(set(qids) - set(CALIBRATION_QIDS))
    if not eligible:
        raise ValueError("no fresh English qid is available for the gate")
    return min(eligible, key=lambda qid: _sha256_text(f"{GATE_SEED}:{qid}"))


def _summary(frozen: dict[str, Any], *, cache_hit: bool) -> dict[str, Any]:
    ceilings = frozen["ceilings"]
    return {
        "schema": SCHEMA,
        "contract_schema": CONTRACT_SCHEMA,
        "status": "frozen",
        "artifact_cache_hit": cache_hit,
        "query_count": frozen["queries"]["count"],
        "maximum_searches": ceilings["searches"],
        "maximum_document_extractions": ceilings["document_extractions"],
        "maximum_logical_llm_calls": ceilings["logical_llm_calls"],
        "maximum_provider_attempts": ceilings["provider_attempts"],
        "fresh_gate_qid": frozen["gate"]["fresh_qid"],
    }


def freeze(*, queries: Path, index_inputs: Path, run_dir: Path) -> dict[str, Any]:
    """Freeze privacy-safe identities and worst-case work before any paid call."""

    query_rows = _load_queries(queries)
    shard_count = _validate_index(index_inputs)
    limits = SubresearcherLimits()
    query_count = len(query_rows)
    maximum_searches = query_count * limits.max_searches
    maximum_extractions = query_count * limits.max_documents
    maximum_reflections = maximum_searches
    maximum_answers = query_count
    maximum_requirements = query_count
    logical_calls = (
        maximum_requirements
        + maximum_extractions
        + maximum_reflections
        + maximum_answers
    )
    qids = tuple(qid for qid, _query in query_rows)
    frozen = {
        "schema": SCHEMA,
        "status": "frozen_before_fresh_execution",
        "queries": {
            "dataset": "mast-benchmark/multilingual-queries-2026",
            "revision": QUERY_REVISION,
            "language": "en",
            "count": query_count,
            "file_sha256": _sha256_file(queries),
            "qids": list(qids),
            "text_sha256": {qid: _sha256_text(query) for qid, query in query_rows},
        },
        "corpus": {
            "revision": CORPUS_REVISION,
            "index_inputs_sha256": _sha256_file(index_inputs),
            "shard_count": shard_count,
        },
        "retrieval": {
            "embedding_model": EMBEDDING_MODEL,
            "embedding_revision": EMBEDDING_REVISION,
            "top_documents": TOP_DOCUMENTS,
            "passages_per_document": PASSAGES_PER_DOCUMENT,
            "reranker_model": RERANKER_MODEL,
            "reranker_revision": RERANKER_REVISION,
            "reranker_passages_per_search": FIXED_RERANK_PASSAGES,
            "reranker_expansion_allowed": False,
            "raw_passages": RAW_PASSAGES,
        },
        "limits": {
            "max_searches_per_query": limits.max_searches,
            "documents_per_search": limits.documents_per_search,
            "max_documents_per_query": limits.max_documents,
            "original_query_required_in_round_one": True,
            "reflection_after_every_search": True,
            "budget_scope": "one_bounded_subresearcher_per_question",
            "hard_search_limit_per_obligation": limits.max_searches,
            "zero_evidence_batches_before_strategy_change": 2,
        },
        "research_contract": {
            "schema": CONTRACT_SCHEMA,
            "immutable_original_intent": True,
            "versioned_evidence_obligations": True,
            "obligation_acceptance_conditions": True,
            "evidence_relations": ["support", "contradict", "qualify"],
            "evidence_relations_persisted_in_state": True,
            "evidence_provenance_bound_to_selected_documents": True,
            "checkpoint_json_round_trip": True,
            "checkpoint_budget_snapshot": True,
            "hard_safety_ceilings": True,
            "optional_grounded_derivations": True,
            "candidate_specific_core_state": False,
            "raw_documents_in_controller": False,
            "terminal_evidence_statuses": [
                "supported",
                "partial",
                "best_effort",
            ],
            "always_synthesize_terminal_answer": True,
        },
        "ceilings": {
            "searches": maximum_searches,
            "reranker_pairs": maximum_searches * FIXED_RERANK_PASSAGES,
            "requirement_calls": maximum_requirements,
            "document_extractions": maximum_extractions,
            "reflections": maximum_reflections,
            "answers": maximum_answers,
            "logical_llm_calls": logical_calls,
            "provider_attempts": (
                logical_calls * 2 + MAX_INCOMPLETE_ENVELOPE_RETRIES_TOTAL
            ),
            "incomplete_envelope_retries": (MAX_INCOMPLETE_ENVELOPE_RETRIES_TOTAL),
        },
        "gate": {
            "calibration_qid": "en-58",
            "fresh_qid": select_fresh_gate_qid(qids),
            "fresh_selection_uses_query_text": False,
        },
        "privacy": {
            "all_english_queries_consumed_after_full_run": True,
            "previously_fresh_count": 46,
            "plaintext_queries_committed": False,
            "raw_documents_committed": False,
            "provider_responses_committed": False,
        },
    }
    output = run_dir / "frozen.json"
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        if existing != frozen:
            raise RuntimeError("existing frozen experiment is immutable")
        return _summary(frozen, cache_hit=True)
    _atomic_json(output, frozen)
    return _summary(frozen, cache_hit=False)


def contract_smoke() -> dict[str, Any]:
    """Exercise a non-entity comparison through the real pure contract."""

    question = "Which synthetic battery lasts longer, and by how many hours?"
    obligations = (
        {
            "id": "O1",
            "need": "Find battery A duration under Test Z.",
            "acceptance_condition": "One cited Test Z duration for battery A.",
            "critical": True,
            "status": "unresolved",
            "evidence_ids": [],
            "supersedes": None,
            "revision_reason": None,
        },
        {
            "id": "O2",
            "need": "Find battery B duration under Test Z.",
            "acceptance_condition": "One cited Test Z duration for battery B.",
            "critical": True,
            "status": "unresolved",
            "evidence_ids": [],
            "supersedes": None,
            "revision_reason": None,
        },
        {
            "id": "O3",
            "need": "Compare the two Test Z durations.",
            "acceptance_condition": "A subtraction citing both durations.",
            "critical": True,
            "status": "unresolved",
            "evidence_ids": [],
            "supersedes": None,
            "revision_reason": None,
        },
    )
    state = QueryResearchState(
        qid="synthetic-comparison",
        question=question,
        question_sha256=_sha256_text(question),
        obligations=obligations,
    )
    extraction = validate_extraction(
        {
            "facts": [
                {
                    "fact_id": "E1",
                    "claim": "Battery A lasted 18 hours under Test Z.",
                    "exact_quote": "Under Test Z, battery A lasted 18 hours.",
                    "passage_handle": "D1:P1",
                    "obligation_ids": ["O1", "O3"],
                    "relation": "support",
                    "context": "scope: Test Z",
                    "evidence_kind": "positive",
                    "source_scope": None,
                },
                {
                    "fact_id": "E2",
                    "claim": "Battery B lasted 23 hours under Test Z.",
                    "exact_quote": "Under Test Z, battery B lasted 23 hours.",
                    "passage_handle": "D2:P1",
                    "obligation_ids": ["O2", "O3"],
                    "relation": "support",
                    "context": "scope: Test Z",
                    "evidence_kind": "positive",
                    "source_scope": None,
                },
            ],
            "obligation_updates": [],
        },
        obligation_ids={"O1", "O2", "O3"},
        passages={
            "D1:P1": "Under Test Z, battery A lasted 18 hours.",
            "D2:P1": "Under Test Z, battery B lasted 23 hours.",
        },
        passage_docids={"D1:P1": "D1", "D2:P1": "D2"},
    )
    reflection = {
        "obligations": [
            {**obligations[0], "status": "supported", "evidence_ids": ["E1"]},
            {**obligations[1], "status": "supported", "evidence_ids": ["E2"]},
            {
                **obligations[2],
                "status": "supported",
                "evidence_ids": ["E1", "E2"],
            },
        ],
        "derived_conclusions": [
            {
                "id": "C1",
                "conclusion": "Battery B lasted five hours longer.",
                "input_evidence_ids": ["E1", "E2"],
                "operation": "23 hours - 18 hours = 5 hours",
            }
        ],
        "decision": "finalize",
        "evidence_status": "supported",
        "selected_obligation_id": None,
        "strategy": None,
        "strategy_family": None,
        "gap_diagnosis": None,
        "focused_query": None,
    }
    advanced = advance_after_reflection(
        state,
        reflection=reflection,
        new_docids=("D1", "D2", "D3", "D4", "D5"),
        new_evidence=tuple(extraction["facts"]),
        document_decisions=(
            "D1 relevant",
            "D2 relevant",
            "D3 irrelevant",
            "D4 irrelevant",
            "D5 irrelevant",
        ),
        limits=AgenticLimits(),
    )
    answer = validate_answer(
        {
            "answer": "Battery B lasts five hours longer.",
            "explanation": "The two cited Test Z durations differ by five hours.",
            "evidence_status": "supported",
            "cited_evidence_ids": ["E1", "E2"],
            "cited_derivation_ids": ["C1"],
            "unresolved_obligation_ids": [],
        },
        state=advanced,
    )
    return {
        "schema": SCHEMA,
        "contract_schema": CONTRACT_SCHEMA,
        "status": "passed",
        "provider_calls": 0,
        "retrieval_calls": 0,
        "first_query_untouched": advanced.attempts[0]["query"] == question,
        "searches": advanced.search_count,
        "documents": len(advanced.read_docids),
        "evidence_items": len(advanced.evidence_ids),
        "derived_conclusions": len(advanced.derivations),
        "decision": advanced.decision,
        "evidence_status": answer["evidence_status"],
        "candidate_specific_core_state": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "contract-smoke"))
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--index-inputs", type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "contract-smoke":
        result = contract_smoke()
    else:
        if args.queries is None or args.index_inputs is None or args.run_dir is None:
            parser.error("freeze requires --queries, --index-inputs, and --run-dir")
        result = freeze(
            queries=args.queries,
            index_inputs=args.index_inputs,
            run_dir=args.run_dir,
        )
    print(_canonical_json(result).decode("utf-8"))


if __name__ == "__main__":
    main()
