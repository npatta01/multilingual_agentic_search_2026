#!/usr/bin/env python3
"""Run the private, sequential thin-controller live canary."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from mast_retrieval.artifact_store import ArtifactStore
from mast_retrieval.bm25_artifact import (
    load_bm25_artifact,
    load_canonical_passages,
    read_bm25_manifest,
)
from mast_retrieval.llm_cache import LLMResponseCache
from mast_retrieval.rag import CostBudget
from mast_retrieval.research.config import QuerySelector, load_research_config
from mast_retrieval.research.queries import load_selected_queries
from mast_retrieval.research.raw_retrieval import FullCorpusRawRetriever
from mast_retrieval.thin_controller import CaseIdentity, sanitized_run_record
from mast_retrieval.thin_live import (
    CANARY_QIDS,
    CANARY_RUN_ID,
    CONTROLLER_LIMITS,
    MAX_COST_USD,
    HybridSearchBackend,
    build_live_controller,
    dense_source_from_raw_retriever,
)

PREFLIGHT_SCHEMA = "mast-thin-controller-canary-preflight-v1"
SUMMARY_SCHEMA = "mast-thin-controller-canary-summary-v1"
WARM_CACHE_RUN_ID = "mast-thin-controller-warm-cache-v1"
WARM_CACHE_QIDS = ("ar-684",)
WARM_CACHE_MAX_COST_USD = 2.0


def _run_contract(run_id: str) -> tuple[tuple[str, ...], float]:
    if run_id == CANARY_RUN_ID:
        return CANARY_QIDS, MAX_COST_USD
    if run_id == WARM_CACHE_RUN_ID:
        return WARM_CACHE_QIDS, WARM_CACHE_MAX_COST_USD
    raise ValueError("run_id must use a pinned canary namespace")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _validate_qids(qids: tuple[str, ...]) -> None:
    if (
        not qids
        or len(qids) != len(set(qids))
        or any(qid not in CANARY_QIDS for qid in qids)
    ):
        raise ValueError("qids must be a unique non-empty subset of the pinned canary")


def preflight_payload(
    *,
    run_id: str = CANARY_RUN_ID,
    qids: tuple[str, ...] = CANARY_QIDS,
    max_cost_usd: float = MAX_COST_USD,
    bucket_id: str | None = None,
    artifact_prefix: str | None = None,
) -> dict[str, object]:
    """Describe the exact workload without touching provider, GPU, or HF APIs."""

    allowed_qids, pinned_cost = _run_contract(run_id)
    _validate_qids(tuple(qids))
    if any(qid not in allowed_qids for qid in qids):
        raise ValueError("qids are not allowed for this canary")
    if max_cost_usd != pinned_cost:
        raise ValueError("canary cost cap is pinned")
    bucket = bucket_id or "Npatta01/mast-2026-artifacts"
    prefix = artifact_prefix or "multilingual_agentic_search_2026"
    return {
        "schema": PREFLIGHT_SCHEMA,
        "run_id": run_id,
        "qids": list(qids),
        "model": "openai/gpt-5.6-luna-20260709",
        "budget_usd": max_cost_usd,
        "serial": True,
        "max_total_searches": CONTROLLER_LIMITS.max_total_searches,
        "max_workers_per_wave": CONTROLLER_LIMITS.max_workers_per_wave,
        "max_searches_per_assignment": CONTROLLER_LIMITS.max_searches_per_assignment,
        "max_total_reads": CONTROLLER_LIMITS.max_total_reads,
        "max_reads_per_assignment": CONTROLLER_LIMITS.max_reads_per_assignment,
        "researchers_per_wave": 3,
        "hybrid": {
            "dense": True,
            "passage_bm25": True,
            "rrf_rank_constant": 60,
            "from_round_zero": True,
        },
        "output_uri": (
            f"hf://buckets/{bucket}/{prefix}/experiments/{run_id}/output"
        ),
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode()
        + b"\n"
    )


def run_live(
    *,
    queries_path: Path,
    index_inputs_path: Path,
    bm25_dir: Path,
    run_dir: Path,
    config_path: Path,
    qids: tuple[str, ...] = CANARY_QIDS,
    max_cost_usd: float = MAX_COST_USD,
    run_id: str = CANARY_RUN_ID,
) -> dict[str, object]:
    """Run all three cases with one shared cache and one shared cost guard."""

    allowed_qids, pinned_cost = _run_contract(run_id)
    _validate_qids(tuple(qids))
    if any(qid not in allowed_qids for qid in qids) or max_cost_usd != pinned_cost:
        raise ValueError("run configuration is not pinned")
    ArtifactStore.require_ignored_git_location(run_dir.resolve(strict=False))
    run_dir.mkdir(parents=True, exist_ok=True)
    config = load_research_config(config_path)
    config = replace(
        config,
        artifacts=replace(config.artifacts, index_inputs=index_inputs_path),
    )
    selected = load_selected_queries(
        queries_path,
        QuerySelector(language=None, languages=(), qids=qids),
    )
    if tuple(row.qid for row in selected) != qids:
        raise ValueError("query source did not preserve requested qid order")

    store = ArtifactStore.from_env()
    cache = LLMResponseCache(store, namespace=store.namespace)
    budget = CostBudget(max_cost_usd)
    retriever = FullCorpusRawRetriever(
        config=config,
        index_inputs_path=index_inputs_path,
        artifact_store=store,
    )
    dense_source = dense_source_from_raw_retriever(retriever)
    passages = load_canonical_passages(index_inputs_path)
    bm25_manifest = read_bm25_manifest(bm25_dir / "manifest.json")
    bm25_index = load_bm25_artifact(passages, bm25_dir)
    search_backend = HybridSearchBackend(
        dense_source=dense_source,
        passages=passages,
        bm25_index=bm25_index,
    )
    case_records: list[dict[str, object]] = []
    cache_hits = 0
    for query in selected:
        case = CaseIdentity.from_text(
            qid=query.qid,
            language=query.language,
            question=query.text,
        )
        live = build_live_controller(
            case=case,
            dense_source=dense_source,
            passages=passages,
            cache=cache,
            budget=budget,
            search_backend=search_backend,
        )
        run = live.controller.run(case)
        case_metrics = live.metrics(budget)
        cache_value = case_metrics["cache_hits"]
        if type(cache_value) is int:
            cache_hits += cache_value
        _write_json(
            run_dir / "cases" / f"{query.qid}.json",
            {
                "schema": "mast-thin-controller-private-case-v1",
                "qid": query.qid,
                "question": query.text,
                "run": {
                    "question_sha256": run.question_sha256,
                    "initial_report": {
                        "summary": run.initial_report.summary,
                        "quotes": [
                            asdict(quote) for quote in run.initial_report.quotes
                        ],
                    },
                    "reports": [
                        {
                            "assignment_id": report.assignment_id,
                            "quotes": [asdict(quote) for quote in report.quotes],
                            "candidates": report.candidates,
                        }
                        for report in run.reports
                    ],
                    "answer": {
                        "answer": run.answer.answer,
                        "citation_ids": run.answer.citation_ids,
                        "uncertainty": run.answer.uncertainty,
                    },
                },
            },
        )
        case_records.append(sanitized_run_record(run))

    summary: dict[str, object] = {
        "schema": SUMMARY_SCHEMA,
        "run_id": run_id,
        "qids": list(qids),
        "cases": case_records,
        "usage": {
            "provider_calls": budget.provider_calls,
            "cost_usd": round(budget.spent_usd, 8),
            "cache_hits": cache_hits,
            "budget_usd": max_cost_usd,
        },
        "manifest": {
            "queries_sha256": _sha256_bytes(queries_path.read_bytes()),
            "index_inputs_sha256": _sha256_bytes(index_inputs_path.read_bytes()),
            "config_sha256": _sha256_bytes(config_path.read_bytes()),
            "bm25_artifact_id": bm25_manifest.artifact_id,
            "bm25_passage_order_sha256": bm25_manifest.passage_order_sha256,
        },
    }
    _write_json(run_dir / "sanitized-summary.json", summary)
    files = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    sums = "".join(
        f"{_sha256_bytes(path.read_bytes())}  {path.relative_to(run_dir)}\n"
        for path in files
    )
    (run_dir / "SHA256SUMS").write_text(sums, encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--index-inputs", type=Path)
    parser.add_argument("--bm25-dir", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/research/luna-baseline-canary.toml"),
    )
    parser.add_argument("--run-id", default=CANARY_RUN_ID)
    parser.add_argument("--qids", nargs="+")
    parser.add_argument("--max-cost-usd", type=float)
    args = parser.parse_args()
    default_qids, default_cost = _run_contract(args.run_id)
    qids = tuple(args.qids) if args.qids is not None else default_qids
    max_cost_usd = default_cost if args.max_cost_usd is None else args.max_cost_usd
    if args.preflight:
        if args.queries or args.index_inputs or args.bm25_dir or args.run_dir:
            parser.error("preflight accepts no workload paths")
        print(
            json.dumps(
                preflight_payload(
                    run_id=args.run_id,
                    qids=qids,
                    max_cost_usd=max_cost_usd,
                ),
                sort_keys=True,
            )
        )
        return 0
    if (
        args.queries is None
        or args.index_inputs is None
        or args.bm25_dir is None
        or args.run_dir is None
    ):
        parser.error(
            "live mode requires --queries, --index-inputs, --bm25-dir, and --run-dir"
        )
    summary = run_live(
        queries_path=args.queries,
        index_inputs_path=args.index_inputs,
        bm25_dir=args.bm25_dir,
        run_dir=args.run_dir,
        config_path=args.config,
        qids=qids,
        max_cost_usd=max_cost_usd,
        run_id=args.run_id,
    )
    print(json.dumps(summary["usage"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
