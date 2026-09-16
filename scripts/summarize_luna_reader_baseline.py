#!/usr/bin/env python3
"""Validate and summarize private Luna reader baseline partitions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _nonnegative_number(value: object, *, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{label} must be a nonnegative number")
    return value


def _rate(count: int, total: int) -> float:
    return round(count / total, 6) if total else 0.0


def summarize(
    run_dirs: Sequence[Path],
    *,
    expected_cases: int,
    expected_languages: Sequence[str],
) -> dict[str, Any]:
    """Return aggregate metrics after enforcing Baseline V1 invariants."""

    if not run_dirs:
        raise ValueError("at least one run directory is required")
    expected_language_set = set(expected_languages)
    cases: list[Mapping[str, Any]] = []
    for run_dir in run_dirs:
        case_paths = sorted((Path(run_dir) / "cases").glob("*.json"))
        if not case_paths:
            raise ValueError(f"run contains no cases: {run_dir}")
        for path in case_paths:
            try:
                case = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid case JSON: {path}") from exc
            cases.append(_mapping(case, label=str(path)))
    if len(cases) != expected_cases:
        raise ValueError(f"expected {expected_cases} cases, found {len(cases)}")

    qids: set[str] = set()
    language_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    usage_totals: dict[str, int | float] = {
        "searches": 0,
        "documents": 0,
        "provider_calls": 0,
        "cache_hits": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0,
        "cost_usd": 0.0,
    }
    unresolved_count = 0
    reader_repair_count = 0
    answer_repair_count = 0
    answer_fallback_count = 0
    request_sizes: list[int] = []

    for case in cases:
        submission = _mapping(case.get("submission"), label="submission")
        result = _mapping(case.get("result"), label="result")
        audit = _mapping(case.get("reader_audit"), label="reader_audit")
        source = _mapping(audit.get("source_bundle"), label="source_bundle")
        assembled = _mapping(audit.get("assembled_bundle"), label="assembled_bundle")
        reader_usage = _mapping(audit.get("reader_usage"), label="reader_usage")
        answer_usage = _mapping(audit.get("answer_usage"), label="answer_usage")

        qid = str(submission.get("query_id", ""))
        language = str(submission.get("language", ""))
        if not qid or qid in qids:
            raise ValueError(f"duplicate or empty query ID: {qid!r}")
        qids.add(qid)
        if language not in expected_language_set:
            raise ValueError(f"unexpected language for {qid}: {language!r}")
        if not qid.startswith(f"{language}-"):
            raise ValueError(f"query ID and language disagree for {qid}")
        if (
            result.get("qid") != qid
            or audit.get("qid") != qid
            or source.get("qid") != qid
            or assembled.get("qid") != qid
        ):
            raise ValueError(f"query identity changed within case {qid}")
        if source.get("language") != language or assembled.get("language") != language:
            raise ValueError(f"language changed within case {qid}")
        language_counts[language] += 1

        passages = source.get("passages")
        if not isinstance(passages, list) or len(passages) != 50:
            raise ValueError(f"case {qid} does not contain exactly 50 source passages")
        if audit.get("input_passage_count") != 50:
            raise ValueError(f"case {qid} reader did not receive exactly 50 passages")
        request_bytes = audit.get("request_bytes")
        request_budget = audit.get("request_byte_budget")
        if (
            isinstance(request_bytes, bool)
            or not isinstance(request_bytes, int)
            or request_bytes <= 0
            or isinstance(request_budget, bool)
            or not isinstance(request_budget, int)
            or request_bytes > request_budget
        ):
            raise ValueError(
                f"case {qid} exceeds or has an invalid reader request budget"
            )
        request_sizes.append(request_bytes)

        searches = result.get("searches")
        if not isinstance(searches, list) or len(searches) != 1:
            raise ValueError(f"case {qid} must contain exactly one search")
        search = _mapping(searches[0], label="search")
        if search.get("original_query") is not True:
            raise ValueError(f"case {qid} search is not the original query")
        if search.get("candidate_documents") != 500:
            raise ValueError(f"case {qid} did not retrieve 500 candidate documents")
        if search.get("candidate_passages") != 500:
            raise ValueError(f"case {qid} did not rerank 500 candidate passages")

        outcome = str(audit.get("reader_outcome", ""))
        if outcome not in {"validated", "invalid_output_raw_fallback"}:
            raise ValueError(f"case {qid} has invalid reader outcome: {outcome!r}")
        outcome_counts[outcome] += 1
        reader_record = audit.get("reader_record")
        if outcome == "validated":
            record = _mapping(reader_record, label="reader_record")
            needs = record.get("unresolved_needs")
            if not isinstance(needs, list):
                raise ValueError(f"case {qid} has invalid unresolved needs")
            unresolved_count += bool(needs)
            errors = audit.get("validation_errors")
            if errors != []:
                raise ValueError(f"case {qid} validated reader has errors")
        else:
            if reader_record is not None:
                raise ValueError(
                    f"case {qid} fallback retained an invalid reader record"
                )
            errors = audit.get("validation_errors")
            if not isinstance(errors, list) or not errors:
                raise ValueError(f"case {qid} fallback lacks validation errors")
            if assembled != source:
                raise ValueError(f"case {qid} fallback did not retain the raw packet")

        reader_calls = reader_usage.get("provider_calls")
        answer_calls = answer_usage.get("provider_calls")
        if not isinstance(reader_calls, int) or reader_calls not in {0, 1, 2}:
            raise ValueError(f"case {qid} has invalid reader call count")
        if not isinstance(answer_calls, int) or answer_calls not in {0, 1, 2}:
            raise ValueError(f"case {qid} has invalid answer call count")
        reader_repair_count += reader_calls > 1
        answer_repair_count += answer_calls > 1
        fallback_reason = audit.get("answer_fallback_reason")
        if fallback_reason is not None and (
            not isinstance(fallback_reason, str) or not fallback_reason
        ):
            raise ValueError(f"case {qid} has an invalid answer fallback reason")
        answer_fallback_count += fallback_reason is not None

        evidence_counts[str(result.get("evidence_status", ""))] += 1
        usage = _mapping(result.get("usage"), label="usage")
        for field in usage_totals:
            value = _nonnegative_number(usage.get(field), label=f"usage.{field}")
            usage_totals[field] += value

    if set(language_counts) != expected_language_set:
        missing = sorted(expected_language_set - set(language_counts))
        extra = sorted(set(language_counts) - expected_language_set)
        raise ValueError(
            f"language coverage mismatch: missing={missing}, extra={extra}"
        )

    case_count = len(cases)
    usage_totals["cost_usd"] = round(float(usage_totals["cost_usd"]), 8)
    return {
        "schema": "mast-luna-reader-baseline-metrics-v1",
        "case_count": case_count,
        "language_count": len(language_counts),
        "language_case_counts": dict(sorted(language_counts.items())),
        "evidence_status_counts": dict(sorted(evidence_counts.items())),
        "reader_outcome_counts": dict(sorted(outcome_counts.items())),
        "validated_reader_rate": _rate(outcome_counts["validated"], case_count),
        "raw_fallback_rate": _rate(
            outcome_counts["invalid_output_raw_fallback"], case_count
        ),
        "unresolved_need_case_count": unresolved_count,
        "unresolved_need_rate": _rate(unresolved_count, case_count),
        "reader_repair_case_count": reader_repair_count,
        "reader_repair_rate": _rate(reader_repair_count, case_count),
        "answer_repair_case_count": answer_repair_count,
        "answer_repair_rate": _rate(answer_repair_count, case_count),
        "answer_fallback_case_count": answer_fallback_count,
        "answer_fallback_rate": _rate(answer_fallback_count, case_count),
        "mean_provider_calls": round(
            float(usage_totals["provider_calls"]) / case_count, 6
        ),
        "usage": usage_totals,
        "request_bytes": {
            "minimum": min(request_sizes),
            "maximum": max(request_sizes),
            "mean": round(sum(request_sizes) / case_count, 2),
        },
        "invariants": {
            "all_cases_have_50_passages": True,
            "all_cases_have_one_original_search": True,
            "all_cases_keep_query_language": True,
            "all_requests_within_budget": True,
            "unique_query_ids": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", action="append", type=Path, required=True)
    parser.add_argument("--expected-cases", type=int, required=True)
    parser.add_argument("--expected-languages", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metrics = summarize(
        args.run_dir,
        expected_cases=args.expected_cases,
        expected_languages=tuple(args.expected_languages.split(",")),
    )
    payload = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
