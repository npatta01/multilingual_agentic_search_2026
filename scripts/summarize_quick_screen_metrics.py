#!/usr/bin/env python3
"""Create an auditable comparison of two MAST quick-screen result artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

KEY_METRICS = (
    "evidence_recall_at_10",
    "evidence_ndcg_at_10",
    "gold_recall_at_10",
    "gold_ndcg_at_10",
)
ROW_KEY = ("qid", "language", "condition")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harrier", type=Path, required=True)
    parser.add_argument("--kalm", type=Path, required=True)
    parser.add_argument("--evidence-qrels", type=Path, required=True)
    parser.add_argument("--gold-qrels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260817)
    return parser.parse_args()


def load_result(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return cast(dict[str, Any], json.load(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_qrels(path: Path) -> dict[str, frozenset[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"{path}:{line_number}: expected four qrel fields")
            qid, _, docid, relevance = parts
            if float(relevance) > 0:
                result[qid].add(docid)
    return {qid: frozenset(docids) for qid, docids in result.items()}


def row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return tuple(str(row[field]) for field in ROW_KEY)  # type: ignore[return-value]


def metric_names(result: dict[str, Any]) -> list[str]:
    return sorted(key for key in result["metrics"]["overall"] if key != "query_count")


def assert_close(actual: float, expected: float, context: str) -> None:
    if abs(actual - expected) > 1e-12:
        raise ValueError(f"aggregate mismatch for {context}: {actual} != {expected}")


def validate_result(
    result: dict[str, Any], label: str
) -> dict[tuple[str, str, str], dict[str, Any]]:
    if result.get("schema") != "mast-quick-shard-screen-v1":
        raise ValueError(f"{label}: unexpected schema {result.get('schema')!r}")

    rows = result["metrics"]["rows"]
    keyed = {row_key(row): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"{label}: duplicate (qid, language, condition) keys")
    if result["metrics"]["overall"]["query_count"] != len(rows):
        raise ValueError(f"{label}: overall query count does not match rows")

    metrics = metric_names(result)
    for metric in metrics:
        computed = sum(float(row[metric]) for row in rows) / len(rows)
        assert_close(
            computed,
            float(result["metrics"]["overall"][metric]),
            f"{label}.overall.{metric}",
        )

    for grouping in ("by_condition", "by_language"):
        field = grouping.removeprefix("by_")
        for group, aggregate in result["metrics"][grouping].items():
            group_rows = [row for row in rows if row[field] == group]
            if aggregate["query_count"] != len(group_rows):
                raise ValueError(f"{label}.{grouping}.{group}: query count mismatch")
            for metric in metrics:
                computed = sum(float(row[metric]) for row in group_rows) / len(
                    group_rows
                )
                assert_close(
                    computed,
                    float(aggregate[metric]),
                    f"{label}.{grouping}.{group}.{metric}",
                )

    anomaly_key = ("fi-10", "fi", "native")
    if anomaly_key not in keyed:
        raise ValueError(f"{label}: missing known alignment anomaly {anomaly_key}")
    sensitivity = result["sensitivity_excluding_known_alignment_anomaly_fi_10"][
        "overall"
    ]
    sensitivity_rows = [row for key, row in keyed.items() if key != anomaly_key]
    if sensitivity["query_count"] != len(sensitivity_rows):
        raise ValueError(f"{label}: sensitivity query count mismatch")
    for metric in metrics:
        computed = sum(float(row[metric]) for row in sensitivity_rows) / len(
            sensitivity_rows
        )
        assert_close(
            computed, float(sensitivity[metric]), f"{label}.sensitivity.{metric}"
        )

    return keyed


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def percentile(sorted_values: list[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def cluster_bootstrap(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    samples: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    by_source_qid: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(
        list
    )
    for harrier_row, kalm_row in pairs:
        by_source_qid[str(harrier_row["source_qid"])].append((harrier_row, kalm_row))

    qids = sorted(by_source_qid)
    cluster_means: dict[str, list[float]] = {}
    for metric in KEY_METRICS:
        cluster_means[metric] = [
            sum(
                float(kalm[metric]) - float(harrier[metric])
                for harrier, kalm in by_source_qid[qid]
            )
            / len(by_source_qid[qid])
            for qid in qids
        ]

    rng = random.Random(seed)
    bootstrap: dict[str, list[float]] = {metric: [] for metric in KEY_METRICS}
    for _ in range(samples):
        sampled_indices = [rng.randrange(len(qids)) for _ in qids]
        for metric in KEY_METRICS:
            values = cluster_means[metric]
            bootstrap[metric].append(
                sum(values[index] for index in sampled_indices) / len(sampled_indices)
            )

    result: dict[str, dict[str, float]] = {}
    for metric in KEY_METRICS:
        values = sorted(bootstrap[metric])
        observed = sum(cluster_means[metric]) / len(cluster_means[metric])
        result[metric] = {
            "kalm_minus_harrier": observed,
            "cluster_bootstrap_ci_95_low": percentile(values, 0.025),
            "cluster_bootstrap_ci_95_high": percentile(values, 0.975),
        }
    return result


def candidate_recall(docids: list[str], relevant: frozenset[str], k: int) -> float:
    return len(set(docids[:k]) & relevant) / len(relevant)


def validate_candidates(
    result: dict[str, Any],
    rows: dict[tuple[str, str, str], dict[str, Any]],
    qrels: dict[str, dict[str, frozenset[str]]],
    label: str,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    candidates = {row_key(candidate): candidate for candidate in result["candidates"]}
    if len(candidates) != len(result["candidates"]):
        raise ValueError(f"{label}: duplicate candidate keys")
    if set(candidates) != set(rows):
        raise ValueError(f"{label}: candidate and metric row keysets differ")

    for key, candidate in candidates.items():
        metric_row = rows[key]
        if candidate["text_sha256"] != metric_row["text_sha256"]:
            raise ValueError(f"{label}: candidate query text hash differs for {key}")
        docids = [str(document["docid"]) for document in candidate["documents"]]
        if len(docids) != 200 or len(set(docids)) != len(docids):
            raise ValueError(f"{label}: expected 200 unique documents for {key}")
        source_qid = str(candidate["source_qid"])
        for family in ("evidence", "gold"):
            relevant = qrels[family].get(source_qid)
            if not relevant:
                raise ValueError(
                    f"{label}: no {family} qrels for source qid {source_qid}"
                )
            for k in (1, 10, 50, 100, 200):
                computed = candidate_recall(docids, relevant, k)
                assert_close(
                    computed,
                    float(metric_row[f"{family}_recall_at_{k}"]),
                    f"{label}.{key}.{family}.r@{k}",
                )
    return candidates


def candidate_bootstrap(
    records: list[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, float]:
    by_source_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_source_qid[str(record["source_qid"])].append(record)
    qids = sorted(by_source_qid)
    fields = (
        "harrier",
        "kalm",
        "union",
        "harrier_at_union_depth",
        "kalm_at_union_depth",
        "rrf_60_at_100",
    )
    cluster_means = {
        model: [
            sum(float(row[model]) for row in by_source_qid[qid])
            / len(by_source_qid[qid])
            for qid in qids
        ]
        for model in fields
    }
    rng = random.Random(seed)
    model_deltas: list[float] = []
    union_gains: list[float] = []
    depth_matched_union_gains: list[float] = []
    rrf_gains: list[float] = []
    for _ in range(samples):
        sampled = [rng.randrange(len(qids)) for _ in qids]
        means = {
            model: sum(cluster_means[model][index] for index in sampled) / len(sampled)
            for model in cluster_means
        }
        model_deltas.append(means["kalm"] - means["harrier"])
        union_gains.append(means["union"] - max(means["harrier"], means["kalm"]))
        depth_matched_union_gains.append(
            means["union"]
            - max(means["harrier_at_union_depth"], means["kalm_at_union_depth"])
        )
        rrf_gains.append(means["rrf_60_at_100"] - max(means["harrier"], means["kalm"]))
    model_deltas.sort()
    union_gains.sort()
    depth_matched_union_gains.sort()
    rrf_gains.sort()
    observed = {
        model: sum(cluster_means[model]) / len(cluster_means[model])
        for model in cluster_means
    }
    return {
        "kalm_minus_harrier": observed["kalm"] - observed["harrier"],
        "kalm_minus_harrier_ci_95_low": percentile(model_deltas, 0.025),
        "kalm_minus_harrier_ci_95_high": percentile(model_deltas, 0.975),
        "union_gain_over_best_single": observed["union"]
        - max(observed["harrier"], observed["kalm"]),
        "union_gain_ci_95_low": percentile(union_gains, 0.025),
        "union_gain_ci_95_high": percentile(union_gains, 0.975),
        "union_gain_over_best_depth_matched": observed["union"]
        - max(observed["harrier_at_union_depth"], observed["kalm_at_union_depth"]),
        "union_depth_matched_gain_ci_95_low": percentile(
            depth_matched_union_gains, 0.025
        ),
        "union_depth_matched_gain_ci_95_high": percentile(
            depth_matched_union_gains, 0.975
        ),
        "rrf_60_gain_over_best_top_100": observed["rrf_60_at_100"]
        - max(observed["harrier"], observed["kalm"]),
        "rrf_60_gain_ci_95_low": percentile(rrf_gains, 0.025),
        "rrf_60_gain_ci_95_high": percentile(rrf_gains, 0.975),
    }


def main() -> None:
    args = parse_args()
    harrier = load_result(args.harrier)
    kalm = load_result(args.kalm)
    harrier_rows = validate_result(harrier, "harrier")
    kalm_rows = validate_result(kalm, "kalm")
    qrels = {
        "evidence": load_qrels(args.evidence_qrels),
        "gold": load_qrels(args.gold_qrels),
    }

    if set(harrier_rows) != set(kalm_rows):
        raise ValueError("model result keysets differ")
    if harrier["scope"] != kalm["scope"]:
        raise ValueError("model result scopes differ")
    for key in harrier_rows:
        if harrier_rows[key]["text_sha256"] != kalm_rows[key]["text_sha256"]:
            raise ValueError(f"query text hash differs for {key}")

    harrier_candidates = validate_candidates(harrier, harrier_rows, qrels, "harrier")
    kalm_candidates = validate_candidates(kalm, kalm_rows, qrels, "kalm")

    metrics = metric_names(harrier)
    if metrics != metric_names(kalm):
        raise ValueError("metric sets differ")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    overall_rows = [
        {
            "metric": metric,
            "query_count": harrier["metrics"]["overall"]["query_count"],
            "harrier": harrier["metrics"]["overall"][metric],
            "kalm": kalm["metrics"]["overall"][metric],
            "delta_pp": 100
            * (
                float(kalm["metrics"]["overall"][metric])
                - float(harrier["metrics"]["overall"][metric])
            ),
        }
        for metric in metrics
    ]
    write_csv(
        args.output_dir / "overall.csv",
        ["metric", "query_count", "harrier", "kalm", "delta_pp"],
        overall_rows,
    )

    condition_rows: list[dict[str, Any]] = []
    for condition in sorted(harrier["metrics"]["by_condition"]):
        for metric in metrics:
            condition_rows.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "query_count": harrier["metrics"]["by_condition"][condition][
                        "query_count"
                    ],
                    "harrier": harrier["metrics"]["by_condition"][condition][metric],
                    "kalm": kalm["metrics"]["by_condition"][condition][metric],
                    "delta_pp": 100
                    * (
                        float(kalm["metrics"]["by_condition"][condition][metric])
                        - float(harrier["metrics"]["by_condition"][condition][metric])
                    ),
                }
            )
    write_csv(
        args.output_dir / "by_condition.csv",
        ["condition", "metric", "query_count", "harrier", "kalm", "delta_pp"],
        condition_rows,
    )

    language_rows: list[dict[str, Any]] = []
    for language in sorted(harrier["metrics"]["by_language"]):
        harrier_aggregate = harrier["metrics"]["by_language"][language]
        kalm_aggregate = kalm["metrics"]["by_language"][language]
        row: dict[str, Any] = {
            "language": language,
            "condition": "oracle_en" if language == "en" else "native",
            "query_count": harrier_aggregate["query_count"],
        }
        for metric in metrics:
            row[f"harrier_{metric}"] = harrier_aggregate[metric]
            row[f"kalm_{metric}"] = kalm_aggregate[metric]
            row[f"delta_pp_{metric}"] = 100 * (
                float(kalm_aggregate[metric]) - float(harrier_aggregate[metric])
            )
        language_rows.append(row)
    language_fields = ["language", "condition", "query_count"]
    for metric in metrics:
        language_fields.extend(
            (f"harrier_{metric}", f"kalm_{metric}", f"delta_pp_{metric}")
        )
    write_csv(args.output_dir / "by_language.csv", language_fields, language_rows)

    candidate_ceiling_rows: list[dict[str, Any]] = []
    candidate_language_rows: list[dict[str, Any]] = []
    candidate_records: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(
        list
    )
    for key in sorted(harrier_candidates):
        harrier_candidate = harrier_candidates[key]
        kalm_candidate = kalm_candidates[key]
        harrier_docids = [
            str(document["docid"]) for document in harrier_candidate["documents"]
        ]
        kalm_docids = [
            str(document["docid"]) for document in kalm_candidate["documents"]
        ]
        source_qid = str(harrier_candidate["source_qid"])
        for family in ("evidence", "gold"):
            relevant = qrels[family][source_qid]
            for k in (50, 100, 200):
                harrier_set = set(harrier_docids[:k])
                kalm_set = set(kalm_docids[:k])
                union_set = harrier_set | kalm_set
                intersection = harrier_set & kalm_set
                union_depth = len(union_set)
                rrf_scores: dict[str, float] = defaultdict(float)
                for rank, docid in enumerate(harrier_docids, start=1):
                    rrf_scores[docid] += 1 / (60 + rank)
                for rank, docid in enumerate(kalm_docids, start=1):
                    rrf_scores[docid] += 1 / (60 + rank)
                rrf_top_100 = [
                    docid
                    for docid, _ in sorted(
                        rrf_scores.items(), key=lambda item: (-item[1], item[0])
                    )[:100]
                ]
                candidate_records[
                    (str(harrier_candidate["condition"]), family, k)
                ].append(
                    {
                        "source_qid": source_qid,
                        "language": harrier_candidate["language"],
                        "harrier": len(harrier_set & relevant) / len(relevant),
                        "kalm": len(kalm_set & relevant) / len(relevant),
                        "union": len(union_set & relevant) / len(relevant),
                        "harrier_at_union_depth": candidate_recall(
                            harrier_docids, relevant, union_depth
                        ),
                        "kalm_at_union_depth": candidate_recall(
                            kalm_docids, relevant, union_depth
                        ),
                        "harrier_at_200": candidate_recall(
                            harrier_docids, relevant, 200
                        ),
                        "kalm_at_200": candidate_recall(kalm_docids, relevant, 200),
                        "rrf_60_at_100": candidate_recall(rrf_top_100, relevant, 100),
                        "intersection_count": len(intersection),
                        "union_count": len(union_set),
                        "jaccard": len(intersection) / len(union_set),
                        "shared_fraction_of_k": len(intersection) / k,
                    }
                )

    for (condition, family, k), records in sorted(candidate_records.items()):
        count = len(records)
        basic_fields = (
            "harrier",
            "kalm",
            "union",
            "intersection_count",
            "union_count",
            "jaccard",
            "shared_fraction_of_k",
        )
        means = {
            field: sum(float(record[field]) for record in records) / count
            for field in basic_fields
        }
        ceiling_row: dict[str, Any] = {
            "condition": condition,
            "qrel_family": family,
            "k": k,
            "query_count": count,
            "harrier_recall": means["harrier"],
            "kalm_recall": means["kalm"],
            "delta_pp": 100 * (means["kalm"] - means["harrier"]),
            "union_recall": means["union"],
            "union_gain_over_best_single_pp": 100
            * (means["union"] - max(means["harrier"], means["kalm"])),
            "mean_intersection_count": means["intersection_count"],
            "mean_union_count": means["union_count"],
            "mean_jaccard": means["jaccard"],
            "mean_shared_fraction_of_k": means["shared_fraction_of_k"],
            "harrier_recall_at_union_depth": None,
            "kalm_recall_at_union_depth": None,
            "union_gain_over_best_depth_matched_pp": None,
            "harrier_recall_at_200": None,
            "kalm_recall_at_200": None,
            "rrf_60_recall_at_100": None,
            "rrf_60_gain_over_best_top_100_pp": None,
        }
        if k == 100:
            extended_means = {
                field: sum(float(record[field]) for record in records) / count
                for field in (
                    "harrier_at_union_depth",
                    "kalm_at_union_depth",
                    "harrier_at_200",
                    "kalm_at_200",
                    "rrf_60_at_100",
                )
            }
            ceiling_row.update(
                {
                    "harrier_recall_at_union_depth": extended_means[
                        "harrier_at_union_depth"
                    ],
                    "kalm_recall_at_union_depth": extended_means["kalm_at_union_depth"],
                    "union_gain_over_best_depth_matched_pp": 100
                    * (
                        means["union"]
                        - max(
                            extended_means["harrier_at_union_depth"],
                            extended_means["kalm_at_union_depth"],
                        )
                    ),
                    "harrier_recall_at_200": extended_means["harrier_at_200"],
                    "kalm_recall_at_200": extended_means["kalm_at_200"],
                    "rrf_60_recall_at_100": extended_means["rrf_60_at_100"],
                    "rrf_60_gain_over_best_top_100_pp": 100
                    * (
                        extended_means["rrf_60_at_100"]
                        - max(means["harrier"], means["kalm"])
                    ),
                }
            )
        candidate_ceiling_rows.append(ceiling_row)
        if k == 100:
            by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for record in records:
                by_language[str(record["language"])].append(record)
            for language, language_records in sorted(by_language.items()):
                harrier_mean = sum(
                    float(record["harrier"]) for record in language_records
                ) / len(language_records)
                kalm_mean = sum(
                    float(record["kalm"]) for record in language_records
                ) / len(language_records)
                union_mean = sum(
                    float(record["union"]) for record in language_records
                ) / len(language_records)
                candidate_language_rows.append(
                    {
                        "language": language,
                        "condition": condition,
                        "qrel_family": family,
                        "k": k,
                        "query_count": len(language_records),
                        "harrier_recall": harrier_mean,
                        "kalm_recall": kalm_mean,
                        "delta_pp": 100 * (kalm_mean - harrier_mean),
                        "union_recall": union_mean,
                        "union_gain_over_best_single_pp": 100
                        * (union_mean - max(harrier_mean, kalm_mean)),
                        "mean_jaccard": sum(
                            float(record["jaccard"]) for record in language_records
                        )
                        / len(language_records),
                    }
                )

    write_csv(
        args.output_dir / "candidate_ceiling.csv",
        [
            "condition",
            "qrel_family",
            "k",
            "query_count",
            "harrier_recall",
            "kalm_recall",
            "delta_pp",
            "union_recall",
            "union_gain_over_best_single_pp",
            "mean_intersection_count",
            "mean_union_count",
            "mean_jaccard",
            "mean_shared_fraction_of_k",
            "harrier_recall_at_union_depth",
            "kalm_recall_at_union_depth",
            "union_gain_over_best_depth_matched_pp",
            "harrier_recall_at_200",
            "kalm_recall_at_200",
            "rrf_60_recall_at_100",
            "rrf_60_gain_over_best_top_100_pp",
        ],
        candidate_ceiling_rows,
    )
    write_csv(
        args.output_dir / "candidate_ceiling_by_language.csv",
        [
            "language",
            "condition",
            "qrel_family",
            "k",
            "query_count",
            "harrier_recall",
            "kalm_recall",
            "delta_pp",
            "union_recall",
            "union_gain_over_best_single_pp",
            "mean_jaccard",
        ],
        candidate_language_rows,
    )

    matched_pairs = [
        (harrier_rows[key], kalm_rows[key]) for key in sorted(harrier_rows)
    ]
    native_pairs = [pair for pair in matched_pairs if pair[0]["condition"] == "native"]
    language_wins: dict[str, dict[str, int]] = {}
    for metric in KEY_METRICS:
        deltas = [float(row[f"delta_pp_{metric}"]) for row in language_rows]
        language_wins[metric] = {
            "kalm": sum(delta > 0 for delta in deltas),
            "harrier": sum(delta < 0 for delta in deltas),
            "tie": sum(delta == 0 for delta in deltas),
        }

    harrier_sensitivity = harrier[
        "sensitivity_excluding_known_alignment_anomaly_fi_10"
    ]["overall"]
    kalm_sensitivity = kalm["sensitivity_excluding_known_alignment_anomaly_fi_10"][
        "overall"
    ]
    sensitivity = {
        "excluded_key": ["fi-10", "fi", "native"],
        "query_count": harrier_sensitivity["query_count"],
        "metrics": {
            metric: {
                "harrier": harrier_sensitivity[metric],
                "kalm": kalm_sensitivity[metric],
                "delta_pp": 100
                * (
                    float(kalm_sensitivity[metric]) - float(harrier_sensitivity[metric])
                ),
            }
            for metric in metrics
        },
    }

    summary = {
        "schema": "mast-quick-screen-model-comparison-v1",
        "models": {
            "harrier": harrier["model"],
            "kalm": kalm["model"],
        },
        "scope": harrier["scope"],
        "sources": {
            "harrier": {"path": str(args.harrier), "sha256": sha256(args.harrier)},
            "kalm": {"path": str(args.kalm), "sha256": sha256(args.kalm)},
            "evidence_qrels": {
                "path": str(args.evidence_qrels),
                "sha256": sha256(args.evidence_qrels),
            },
            "gold_qrels": {
                "path": str(args.gold_qrels),
                "sha256": sha256(args.gold_qrels),
            },
        },
        "validation": {
            "exact_keyset_match": True,
            "exact_query_text_hash_match": True,
            "scope_match": True,
            "aggregate_recomputed_from_rows": True,
            "row_count_each": len(matched_pairs),
            "native_row_count_each": len(native_pairs),
            "oracle_en_row_count_each": len(matched_pairs) - len(native_pairs),
            "language_count": len(language_rows),
            "source_qid_count": len({pair[0]["source_qid"] for pair in matched_pairs}),
            "known_anomaly_sensitivity_recomputed": True,
            "candidate_recall_recomputed_from_ranked_docids_and_qrels": True,
        },
        "overall": {
            metric: {
                "harrier": harrier["metrics"]["overall"][metric],
                "kalm": kalm["metrics"]["overall"][metric],
                "delta_pp": 100
                * (
                    float(kalm["metrics"]["overall"][metric])
                    - float(harrier["metrics"]["overall"][metric])
                ),
            }
            for metric in metrics
        },
        "by_condition": {
            condition: {
                "query_count": harrier["metrics"]["by_condition"][condition][
                    "query_count"
                ],
                "metrics": {
                    metric: {
                        "harrier": harrier["metrics"]["by_condition"][condition][
                            metric
                        ],
                        "kalm": kalm["metrics"]["by_condition"][condition][metric],
                        "delta_pp": 100
                        * (
                            float(kalm["metrics"]["by_condition"][condition][metric])
                            - float(
                                harrier["metrics"]["by_condition"][condition][metric]
                            )
                        ),
                    }
                    for metric in metrics
                },
            }
            for condition in sorted(harrier["metrics"]["by_condition"])
        },
        "language_key_metrics": {
            row["language"]: {
                "condition": row["condition"],
                "query_count": row["query_count"],
                "metrics": {
                    metric: {
                        "harrier": row[f"harrier_{metric}"],
                        "kalm": row[f"kalm_{metric}"],
                        "delta_pp": row[f"delta_pp_{metric}"],
                    }
                    for metric in KEY_METRICS
                },
            }
            for row in language_rows
        },
        "language_wins": language_wins,
        "union_top_100_pool_size": {
            "query_count": len(candidate_records[("native", "evidence", 100)])
            + len(candidate_records[("oracle_en", "evidence", 100)]),
            "exact_document_pairs": sum(
                int(record["union_count"])
                for condition in ("native", "oracle_en")
                for record in candidate_records[(condition, "evidence", 100)]
            ),
            "mean_documents_per_query": sum(
                int(record["union_count"])
                for condition in ("native", "oracle_en")
                for record in candidate_records[(condition, "evidence", 100)]
            )
            / (
                len(candidate_records[("native", "evidence", 100)])
                + len(candidate_records[("oracle_en", "evidence", 100)])
            ),
            "min_documents_per_query": min(
                int(record["union_count"])
                for condition in ("native", "oracle_en")
                for record in candidate_records[(condition, "evidence", 100)]
            ),
            "max_documents_per_query": max(
                int(record["union_count"])
                for condition in ("native", "oracle_en")
                for record in candidate_records[(condition, "evidence", 100)]
            ),
        },
        "candidate_ceiling": candidate_ceiling_rows,
        "candidate_ceiling_by_language": candidate_language_rows,
        "candidate_ceiling_cluster_bootstrap": {
            condition: {
                family: candidate_bootstrap(
                    candidate_records[(condition, family, 100)],
                    samples=args.bootstrap_samples,
                    seed=args.seed,
                )
                for family in ("evidence", "gold")
            }
            for condition in ("native", "oracle_en")
        },
        "native_cluster_bootstrap": {
            "unit": "source_qid (30 clusters, each spanning 20 native languages)",
            "samples": args.bootstrap_samples,
            "seed": args.seed,
            "metrics": cluster_bootstrap(
                native_pairs,
                samples=args.bootstrap_samples,
                seed=args.seed,
            ),
        },
        "sensitivity_excluding_known_alignment_anomaly_fi_10": sensitivity,
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
