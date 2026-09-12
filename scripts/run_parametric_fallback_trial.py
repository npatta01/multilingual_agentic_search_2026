#!/usr/bin/env python3
"""Evaluate an explicitly ungrounded model-knowledge fallback on saved cases."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any, Literal

import msgspec

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget


def _load_budget_runner() -> Any:
    path = Path(__file__).with_name("run_budgeted_subresearcher_trial.py")
    spec = importlib.util.spec_from_file_location("parametric_budget_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the budgeted subresearcher runner")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BUDGET = _load_budget_runner()
SCHEMA = "mast-parametric-fallback-english-v1"


class ParametricFallbackPayload(msgspec.Struct, frozen=True):
    answer: str
    confidence: Literal["low", "medium", "high"]
    resolved_requirement_ids: tuple[str, ...]
    remaining_uncertainties: tuple[str, ...]
    corpus_supported: bool


_PARAMETRIC_SYSTEM = """You are an optional final resolver for an English
research question after corpus retrieval has stalled. You may use only your
internal model knowledge plus the compact grounded ledger supplied here. Do not
browse, invent citations, or describe model knowledge as corpus evidence.
Return the most likely concise answer to the original question even when some
requirements remain uncertain. Prefer an exact entity, title, date, list, or
value when that is what the question asks. Preserve useful grounded anchors,
but independently reason about missing requirements. Mark confidence honestly,
list only requirement IDs that the proposed answer resolves, and retain any
material uncertainties. corpus_supported must always be false. Return only the
requested JSON schema."""


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _latest_ledger(case_dir: Path) -> dict[str, Any]:
    paths = sorted(case_dir.glob("step-*/requirement-ledger-audit.json"))
    if not paths:
        raise ValueError(f"no final requirement ledger for {case_dir.name}")
    return _read_object(paths[-1])


def _fact_claims(source_run: Path, qid: str, pool: Mapping[str, Any]) -> dict[str, str]:
    claims: dict[str, str] = {}
    raw_original = pool.get("original_facts", [])
    if isinstance(raw_original, list):
        for row in raw_original:
            if isinstance(row, Mapping):
                fact_id, claim = row.get("fact_id"), row.get("claim")
                if isinstance(fact_id, str) and isinstance(claim, str):
                    claims[fact_id] = claim
    case_dir = source_run / "results" / qid
    extraction_paths = case_dir.glob(
        "step-*/worker/search-*/document-*-extraction.json"
    )
    for path in sorted(extraction_paths):
        raw_facts = _read_object(path).get("validated_facts", [])
        if not isinstance(raw_facts, list):
            continue
        for row in raw_facts:
            if isinstance(row, Mapping):
                fact_id, claim = row.get("fact_id"), row.get("claim")
                if isinstance(fact_id, str) and isinstance(claim, str):
                    claims[fact_id] = claim
    return claims


def load_compact_case(source_run: Path, qid: str) -> dict[str, Any]:
    pools = _read_object(source_run / "starting-pools.json").get("pools")
    if not isinstance(pools, list):
        raise ValueError("starting pools are invalid")
    matches = [
        row
        for row in pools
        if isinstance(row, Mapping) and row.get("qid") == qid
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one starting pool for {qid}")
    pool = matches[0]
    question = pool.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"question is invalid for {qid}")

    case_dir = source_run / "results" / qid
    answer = _read_object(case_dir / "answer.json")
    ledger = _latest_ledger(case_dir)
    requirements = ledger.get("requirements")
    if not isinstance(requirements, list) or not requirements:
        raise ValueError(f"requirement ledger is invalid for {qid}")
    support_ids = {
        fact_id
        for row in requirements
        if isinstance(row, Mapping)
        for fact_id in row.get("support_fact_ids", [])
        if isinstance(fact_id, str)
    }
    claims = _fact_claims(source_run, qid, pool)
    return {
        "schema": SCHEMA,
        "qid": qid,
        "question": question,
        "corpus_answer": answer.get("answer"),
        "corpus_evidence_status": answer.get("evidence_status"),
        "requirements": requirements,
        "grounded_claims": [
            {"fact_id": fact_id, "claim": claims[fact_id]}
            for fact_id in sorted(support_ids)
            if fact_id in claims
        ],
    }


def should_invoke_fallback(case: Mapping[str, Any]) -> bool:
    return case.get("corpus_evidence_status") in {"partial", "best_effort"}


def validate_parametric_payload(
    payload: ParametricFallbackPayload,
    requirement_ids: set[str],
) -> ParametricFallbackPayload:
    if payload.corpus_supported:
        raise ValueError("parametric answer must not claim corpus support")
    if not payload.answer.strip():
        raise ValueError("parametric answer is empty")
    resolved = tuple(value.strip() for value in payload.resolved_requirement_ids)
    if any(not value for value in resolved) or len(resolved) != len(set(resolved)):
        raise ValueError("resolved requirements are invalid")
    if not set(resolved) <= requirement_ids:
        raise ValueError("parametric answer cites an unknown requirement")
    uncertainties = tuple(value.strip() for value in payload.remaining_uncertainties)
    if any(not value for value in uncertainties):
        raise ValueError("parametric uncertainties are invalid")
    return ParametricFallbackPayload(
        answer=payload.answer.strip(),
        confidence=payload.confidence,
        resolved_requirement_ids=resolved,
        remaining_uncertainties=uncertainties,
        corpus_supported=False,
    )


def _fallback_prompt(case: Mapping[str, Any]) -> str:
    return json.dumps(
        case,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _safe_summary(
    *, qid: str, case: Mapping[str, Any], result: Any | None
) -> dict[str, Any]:
    if result is None:
        return {
            "schema": SCHEMA,
            "qid": qid,
            "status": "skipped_corpus_supported",
            "provider_calls": 0,
            "cost_usd": 0.0,
        }
    payload = result.payload
    return {
        "schema": SCHEMA,
        "qid": qid,
        "status": "completed",
        "corpus_evidence_status": case["corpus_evidence_status"],
        "fallback_confidence": payload.confidence,
        "resolved_requirement_count": len(payload.resolved_requirement_ids),
        "remaining_uncertainty_count": len(payload.remaining_uncertainties),
        "corpus_supported": False,
        "provider_calls": result.provider_calls,
        "cache_hits": int(result.cache_hit),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_ms": result.latency_ms,
        "cost_usd": result.cost_usd,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    BUDGET.ensure_ignored_path(args.source_run)
    BUDGET.ensure_ignored_path(args.run_dir)
    store = ArtifactStore.from_env()
    BUDGET.verify_private_cache(store)
    cache = LLMResponseCache(store, namespace=store.namespace)
    cost_budget = CostBudget(args.max_cost_usd)
    summaries: list[dict[str, Any]] = []
    for qid in args.qid:
        case = load_compact_case(args.source_run, qid)
        if not should_invoke_fallback(case):
            summaries.append(_safe_summary(qid=qid, case=case, result=None))
            continue
        requirement_ids = {
            str(row["requirement_id"])
            for row in case["requirements"]
            if isinstance(row, Mapping) and isinstance(row.get("requirement_id"), str)
        }
        call = BUDGET._structured_call(
            response_name="parametric_fallback_v1",
            response_type=ParametricFallbackPayload,
            system_prompt=_PARAMETRIC_SYSTEM,
            user_prompt=_fallback_prompt(case),
            max_tokens=1_500,
            cache=cache,
            provider_call=BUDGET._openrouter,
            cost_budget=cost_budget,
            payload_validator=partial(
                validate_parametric_payload, requirement_ids=requirement_ids
            ),
            reasoning_effort="low",
        )
        case_dir = args.run_dir / "results" / qid
        BUDGET._checkpoint(
            case_dir / "parametric-answer.json",
            {
                **msgspec.to_builtins(call.payload),
                "answer_source": "parametric_model_knowledge",
            },
        )
        summary = _safe_summary(qid=qid, case=case, result=call)
        BUDGET._checkpoint(case_dir / "result-summary.json", summary)
        summaries.append(summary)
    aggregate = {
        "schema": SCHEMA,
        "status": "completed",
        "qid_count": len(summaries),
        "completed": sum(row["status"] == "completed" for row in summaries),
        "provider_calls": sum(int(row["provider_calls"]) for row in summaries),
        "cost_usd": sum(float(row["cost_usd"]) for row in summaries),
        "cases": summaries,
    }
    BUDGET._checkpoint(args.run_dir / "summary.json", aggregate)
    return aggregate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run",))
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--qid", action="append", required=True)
    parser.add_argument("--max-cost-usd", type=float, required=True)
    parser.add_argument("--allow-parametric-fallback", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.allow_parametric_fallback:
        raise ValueError("live run requires --allow-parametric-fallback")
    if not args.qid or len(args.qid) != len(set(args.qid)):
        raise ValueError("qids must be a unique non-empty sequence")
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0:
        raise ValueError("max cost must be positive and finite")


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(run(args), sort_keys=True))


if __name__ == "__main__":
    main()
