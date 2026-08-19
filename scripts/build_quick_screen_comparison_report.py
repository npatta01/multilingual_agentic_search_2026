#!/usr/bin/env python3
# ruff: noqa: E501
"""Build the canonical portable-report artifact for the quick-screen comparison."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

METRIC_LABELS = {
    "evidence_ndcg_at_10": "Evidence nDCG@10",
    "evidence_recall_at_1": "Evidence Recall@1",
    "evidence_recall_at_10": "Evidence Recall@10",
    "evidence_recall_at_50": "Evidence Recall@50",
    "evidence_recall_at_100": "Evidence Recall@100",
    "evidence_recall_at_200": "Evidence Recall@200",
    "gold_ndcg_at_10": "Gold nDCG@10",
    "gold_recall_at_1": "Gold Recall@1",
    "gold_recall_at_10": "Gold Recall@10",
    "gold_recall_at_50": "Gold Recall@50",
    "gold_recall_at_100": "Gold Recall@100",
    "gold_recall_at_200": "Gold Recall@200",
}

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "bn": "Bengali",
    "cy": "Welsh",
    "de": "German",
    "en": "English oracle",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "or": "Odia",
    "pa": "Punjabi",
    "ru": "Russian",
    "sw": "Swahili",
    "ta": "Tamil",
    "te": "Telugu",
    "th": "Thai",
    "ur": "Urdu",
    "zh": "Chinese",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict[str, str], field: str) -> float:
    return float(row[field])


def source_manifest(source_id: str, label: str, path: str) -> dict[str, str]:
    return {"id": source_id, "label": label, "path": path}


def source_record(
    source_id: str,
    description: str,
    path: str,
    generated_at: str,
) -> dict[str, Any]:
    if path.endswith(".csv"):
        read_expression = f"read_csv_auto('{path}', HEADER=TRUE)"
    elif path.endswith(".json"):
        read_expression = f"read_json_auto('{path}')"
    else:
        read_expression = f"read_text('{path}')"
    return {
        "id": source_id,
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": f"SELECT * FROM {read_expression}",
            "description": description,
            "executed_at": generated_at,
            "tables_used": [path],
        },
    }


def main() -> None:
    args = parse_args()
    generated_at = (
        datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    summary = json.loads((args.data_dir / "summary.json").read_text(encoding="utf-8"))
    overall = read_csv(args.data_dir / "overall.csv")
    by_condition = read_csv(args.data_dir / "by_condition.csv")
    by_language = read_csv(args.data_dir / "by_language.csv")
    candidate_ceiling = read_csv(args.data_dir / "candidate_ceiling.csv")
    candidate_by_language = read_csv(
        args.data_dir / "candidate_ceiling_by_language.csv"
    )

    overall_rows = [
        {
            "metric": METRIC_LABELS[row["metric"]],
            "query_count": int(row["query_count"]),
            "harrier": as_float(row, "harrier"),
            "kalm": as_float(row, "kalm"),
            "delta_pp": as_float(row, "delta_pp"),
        }
        for row in overall
    ]
    condition_rows = [
        {
            "condition": "Native multilingual"
            if row["condition"] == "native"
            else "English oracle",
            "metric": METRIC_LABELS[row["metric"]],
            "query_count": int(row["query_count"]),
            "harrier": as_float(row, "harrier"),
            "kalm": as_float(row, "kalm"),
            "delta_pp": as_float(row, "delta_pp"),
        }
        for row in by_condition
        if row["metric"]
        in {
            "evidence_recall_at_10",
            "evidence_ndcg_at_10",
            "gold_recall_at_10",
            "gold_ndcg_at_10",
        }
    ]

    candidate_lookup = {
        (row["language"], row["qrel_family"]): row
        for row in candidate_by_language
        if int(row["k"]) == 100
    }
    language_rows: list[dict[str, Any]] = []
    for row in by_language:
        code = row["language"]
        evidence_candidate = candidate_lookup[(code, "evidence")]
        gold_candidate = candidate_lookup[(code, "gold")]
        language_rows.append(
            {
                "language": LANGUAGE_NAMES[code],
                "language_code": code,
                "condition": "Native"
                if row["condition"] == "native"
                else "English oracle",
                "query_count": int(row["query_count"]),
                "evidence_r10_delta_pp": as_float(
                    row, "delta_pp_evidence_recall_at_10"
                ),
                "evidence_ndcg10_delta_pp": as_float(
                    row, "delta_pp_evidence_ndcg_at_10"
                ),
                "gold_r10_delta_pp": as_float(row, "delta_pp_gold_recall_at_10"),
                "gold_ndcg10_delta_pp": as_float(row, "delta_pp_gold_ndcg_at_10"),
                "evidence_r100_delta_pp": as_float(evidence_candidate, "delta_pp"),
                "gold_r100_delta_pp": as_float(gold_candidate, "delta_pp"),
                "union_evidence_gain_pp": as_float(
                    evidence_candidate, "union_gain_over_best_single_pp"
                ),
                "union_gold_gain_pp": as_float(
                    gold_candidate, "union_gain_over_best_single_pp"
                ),
                "candidate_jaccard": as_float(evidence_candidate, "mean_jaccard"),
            }
        )
    language_rows.sort(key=lambda row: row["evidence_r100_delta_pp"], reverse=True)

    candidate_chart_rows: list[dict[str, Any]] = []
    candidate_table_rows: list[dict[str, Any]] = []
    for row in candidate_ceiling:
        if int(row["k"]) != 100:
            continue
        condition = "Native" if row["condition"] == "native" else "English oracle"
        family = row["qrel_family"].capitalize()
        comparison = f"{condition} · {family}"
        candidate_chart_rows.extend(
            [
                {
                    "comparison": comparison,
                    "model": "Harrier",
                    "recall": as_float(row, "harrier_recall"),
                },
                {
                    "comparison": comparison,
                    "model": "KaLM",
                    "recall": as_float(row, "kalm_recall"),
                },
                {
                    "comparison": comparison,
                    "model": "RRF top 100",
                    "recall": as_float(row, "rrf_60_recall_at_100"),
                },
                {
                    "comparison": comparison,
                    "model": "Union",
                    "recall": as_float(row, "union_recall"),
                },
            ]
        )
        candidate_table_rows.append(
            {
                "comparison": comparison,
                "query_count": int(row["query_count"]),
                "harrier_recall": as_float(row, "harrier_recall"),
                "kalm_recall": as_float(row, "kalm_recall"),
                "kalm_minus_harrier_pp": as_float(row, "delta_pp"),
                "union_recall": as_float(row, "union_recall"),
                "union_gain_pp": as_float(row, "union_gain_over_best_single_pp"),
                "mean_union_documents": as_float(row, "mean_union_count"),
                "mean_jaccard": as_float(row, "mean_jaccard"),
                "harrier_at_union_depth": as_float(
                    row, "harrier_recall_at_union_depth"
                ),
                "kalm_at_union_depth": as_float(row, "kalm_recall_at_union_depth"),
                "union_depth_matched_gain_pp": as_float(
                    row, "union_gain_over_best_depth_matched_pp"
                ),
                "harrier_at_200": as_float(row, "harrier_recall_at_200"),
                "kalm_at_200": as_float(row, "kalm_recall_at_200"),
                "rrf_60_at_100": as_float(row, "rrf_60_recall_at_100"),
                "rrf_60_gain_pp": as_float(row, "rrf_60_gain_over_best_top_100_pp"),
            }
        )

    bootstrap_rows: list[dict[str, Any]] = []
    for condition, condition_values in summary[
        "candidate_ceiling_cluster_bootstrap"
    ].items():
        for family, values in condition_values.items():
            comparison = f"{'Native' if condition == 'native' else 'English oracle'} · {family.capitalize()}"
            bootstrap_rows.extend(
                [
                    {
                        "comparison": comparison,
                        "strategy": "KaLM − Harrier · top 100",
                        "gain": values["kalm_minus_harrier"],
                        "ci_low": values["kalm_minus_harrier_ci_95_low"],
                        "ci_high": values["kalm_minus_harrier_ci_95_high"],
                    },
                    {
                        "comparison": comparison,
                        "strategy": "Union of top 100 − best single top 100",
                        "gain": values["union_gain_over_best_single"],
                        "ci_low": values["union_gain_ci_95_low"],
                        "ci_high": values["union_gain_ci_95_high"],
                    },
                    {
                        "comparison": comparison,
                        "strategy": "Union of top 100 − best single at matched depth",
                        "gain": values["union_gain_over_best_depth_matched"],
                        "ci_low": values["union_depth_matched_gain_ci_95_low"],
                        "ci_high": values["union_depth_matched_gain_ci_95_high"],
                    },
                    {
                        "comparison": comparison,
                        "strategy": "RRF top 100 − best single top 100",
                        "gain": values["rrf_60_gain_over_best_top_100"],
                        "ci_low": values["rrf_60_gain_ci_95_low"],
                        "ci_high": values["rrf_60_gain_ci_95_high"],
                    },
                ]
            )

    native_evidence = next(
        row for row in candidate_table_rows if row["comparison"] == "Native · Evidence"
    )
    native_gold = next(
        row for row in candidate_table_rows if row["comparison"] == "Native · Gold"
    )
    headline_rows = [
        {
            "union_evidence_r100": native_evidence["union_recall"],
            "kalm_evidence_r100": native_evidence["kalm_recall"],
            "union_evidence_gain_pp": native_evidence["union_gain_pp"],
            "union_gold_r100": native_gold["union_recall"],
            "kalm_gold_r100": native_gold["kalm_recall"],
            "union_gold_gain_pp": native_gold["union_gain_pp"],
            "union_evidence_depth_matched_gain_pp": native_evidence[
                "union_depth_matched_gain_pp"
            ],
            "union_gold_depth_matched_gain_pp": native_gold[
                "union_depth_matched_gain_pp"
            ],
            "rrf_evidence_r100": native_evidence["rrf_60_at_100"],
            "rrf_evidence_gain_pp": native_evidence["rrf_60_gain_pp"],
            "rrf_gold_r100": native_gold["rrf_60_at_100"],
            "rrf_gold_gain_pp": native_gold["rrf_60_gain_pp"],
            "shared_fraction": 1
            - (native_evidence["mean_union_documents"] - 100) / 100,
            "mean_union_documents": native_evidence["mean_union_documents"],
            "exact_union_document_pairs": summary["union_top_100_pool_size"][
                "exact_document_pairs"
            ],
            "source_qids": summary["validation"]["source_qid_count"],
        }
    ]

    source_paths = {
        "summary_source": "reports/quick-screen-model-comparison-data/summary.json",
        "overall_source": "reports/quick-screen-model-comparison-data/overall.csv",
        "condition_source": "reports/quick-screen-model-comparison-data/by_condition.csv",
        "language_source": "reports/quick-screen-model-comparison-data/by_language.csv",
        "candidate_source": "reports/quick-screen-model-comparison-data/candidate_ceiling.csv",
        "candidate_language_source": "reports/quick-screen-model-comparison-data/candidate_ceiling_by_language.csv",
        "norm_source": "reports/quick-screen-model-comparison-data/embedding-norm-audit.json",
        "advisor_source": "reports/quick-screen-model-comparison-report/advisor-review.md",
    }
    source_labels = {
        "summary_source": "Validated model-comparison summary",
        "overall_source": "Overall metric table",
        "condition_source": "Condition-level metric table",
        "language_source": "Language-level metric table",
        "candidate_source": "Candidate-ceiling and overlap table",
        "candidate_language_source": "Language-level candidate-ceiling table",
        "norm_source": "Embedding norm audit",
        "advisor_source": "Independent advisor review synthesis",
    }
    source_descriptions = {
        source_id: (
            "Synthesized from two frozen-packet, three-lane project-advisor reviews."
            if source_id == "advisor_source"
            else "Computed directly over every saved passage-embedding batch."
            if source_id == "norm_source"
            else "Derived by scripts/summarize_quick_screen_metrics.py from the saved Harrier and KaLM result artifacts."
        )
        for source_id in source_paths
    }

    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "Harrier vs KaLM: Retrieval Screen and Reranker Candidate Decision",
            "description": "One-shard, 30-query multilingual retrieval comparison with overall, language, candidate-ceiling, sensitivity, and advisor-reviewed findings.",
            "generatedAt": generated_at,
            "filters": [],
            "cards": [
                {
                    "id": "union_evidence_card",
                    "description": "Native evidence Recall@100 for the deduplicated union, compared with the better single model.",
                    "dataset": "headline_metrics",
                    "sourceId": "candidate_source",
                    "metrics": [
                        {
                            "label": "Union evidence R@100",
                            "field": "union_evidence_r100",
                            "format": "percent",
                        },
                        {
                            "label": "KaLM alone",
                            "field": "kalm_evidence_r100",
                            "format": "percent",
                        },
                        {
                            "label": "Raw union gain",
                            "field": "union_evidence_gain_pp",
                            "format": "number",
                            "unit": "pp",
                            "signed": True,
                        },
                        {
                            "label": "Matched-depth gain",
                            "field": "union_evidence_depth_matched_gain_pp",
                            "format": "number",
                            "unit": "pp",
                            "signed": True,
                        },
                    ],
                },
                {
                    "id": "union_gold_card",
                    "description": "Native gold Recall@100 for the deduplicated union, compared with the better single model.",
                    "dataset": "headline_metrics",
                    "sourceId": "candidate_source",
                    "metrics": [
                        {
                            "label": "Union gold R@100",
                            "field": "union_gold_r100",
                            "format": "percent",
                        },
                        {
                            "label": "KaLM alone",
                            "field": "kalm_gold_r100",
                            "format": "percent",
                        },
                        {
                            "label": "Raw union gain",
                            "field": "union_gold_gain_pp",
                            "format": "number",
                            "unit": "pp",
                            "signed": True,
                        },
                        {
                            "label": "Matched-depth gain",
                            "field": "union_gold_depth_matched_gain_pp",
                            "format": "number",
                            "unit": "pp",
                            "signed": True,
                        },
                    ],
                },
                {
                    "id": "rrf_card",
                    "description": "Fixed-size RRF top-100 candidate recall, compared with the better single top-100 retriever.",
                    "dataset": "headline_metrics",
                    "sourceId": "candidate_source",
                    "metrics": [
                        {
                            "label": "RRF evidence R@100",
                            "field": "rrf_evidence_r100",
                            "format": "percent",
                        },
                        {
                            "label": "Evidence gain",
                            "field": "rrf_evidence_gain_pp",
                            "format": "number",
                            "unit": "pp",
                            "signed": True,
                        },
                        {
                            "label": "Gold R@100",
                            "field": "rrf_gold_r100",
                            "format": "percent",
                        },
                        {
                            "label": "Gold gain",
                            "field": "rrf_gold_gain_pp",
                            "format": "number",
                            "unit": "pp",
                            "signed": True,
                        },
                    ],
                },
                {
                    "id": "candidate_overlap_card",
                    "description": "Mean overlap between Harrier and KaLM native top-100 document candidates.",
                    "dataset": "headline_metrics",
                    "sourceId": "candidate_source",
                    "metrics": [
                        {
                            "label": "Top-100 shared",
                            "field": "shared_fraction",
                            "format": "percent",
                        },
                        {
                            "label": "Union documents",
                            "field": "mean_union_documents",
                            "format": "number",
                        },
                        {
                            "label": "Exact doc pairs",
                            "field": "exact_union_document_pairs",
                            "format": "number",
                        },
                    ],
                },
            ],
            "charts": [
                {
                    "id": "candidate_recall_chart",
                    "title": "Recall@100 by candidate source",
                    "subtitle": "Singles and RRF contain 100 documents; the union averages about 165. Same 30 source qids.",
                    "type": "bar",
                    "dataset": "candidate_chart",
                    "sourceId": "candidate_source",
                    "valueFormat": "percent",
                    "encodings": {
                        "x": {
                            "field": "comparison",
                            "type": "nominal",
                            "label": "Condition and qrel family",
                        },
                        "y": {
                            "field": "recall",
                            "type": "quantitative",
                            "label": "Recall@100",
                        },
                        "color": {
                            "field": "model",
                            "type": "nominal",
                            "label": "Candidate source",
                        },
                        "tooltip": [
                            {
                                "field": "model",
                                "type": "nominal",
                                "label": "Candidate source",
                            },
                            {
                                "field": "recall",
                                "type": "quantitative",
                                "label": "Recall@100",
                                "format": "percent",
                            },
                        ],
                    },
                },
                {
                    "id": "language_delta_chart",
                    "title": "KaLM minus Harrier evidence Recall@100 by language",
                    "subtitle": "Percentage-point delta; 20 native languages plus the English-oracle diagnostic, 30 qids per cut.",
                    "type": "bar",
                    "dataset": "language_metrics",
                    "sourceId": "summary_source",
                    "valueFormat": "number",
                    "encodings": {
                        "x": {
                            "field": "language_code",
                            "type": "nominal",
                            "label": "Language code",
                        },
                        "y": {
                            "field": "evidence_r100_delta_pp",
                            "type": "quantitative",
                            "label": "KaLM minus Harrier (pp)",
                        },
                        "tooltip": [
                            {
                                "field": "condition",
                                "type": "nominal",
                                "label": "Condition",
                            },
                            {
                                "field": "evidence_r100_delta_pp",
                                "type": "quantitative",
                                "label": "Evidence R@100 delta (pp)",
                            },
                            {
                                "field": "union_evidence_gain_pp",
                                "type": "quantitative",
                                "label": "Union gain (pp)",
                            },
                        ],
                    },
                },
            ],
            "tables": [
                {
                    "id": "candidate_table",
                    "title": "Candidate Recall@100 and overlap",
                    "subtitle": "Deduplicated union compared with both single-model top-100 document lists.",
                    "dataset": "candidate_table",
                    "sourceId": "candidate_source",
                    "defaultSort": {"field": "comparison", "direction": "asc"},
                    "columns": [
                        {
                            "field": "comparison",
                            "label": "Condition · qrels",
                            "type": "text",
                        },
                        {"field": "query_count", "label": "Rows", "format": "number"},
                        {
                            "field": "harrier_recall",
                            "label": "Harrier R@100",
                            "format": "percent",
                        },
                        {
                            "field": "kalm_recall",
                            "label": "KaLM R@100",
                            "format": "percent",
                        },
                        {
                            "field": "kalm_minus_harrier_pp",
                            "label": "KaLM − Harrier (pp)",
                            "format": "number",
                        },
                        {
                            "field": "union_recall",
                            "label": "Union R@100",
                            "format": "percent",
                        },
                        {
                            "field": "union_gain_pp",
                            "label": "Union gain (pp)",
                            "format": "number",
                        },
                        {
                            "field": "mean_union_documents",
                            "label": "Mean union docs",
                            "format": "number",
                        },
                        {
                            "field": "mean_jaccard",
                            "label": "Jaccard",
                            "format": "percent",
                        },
                    ],
                },
                {
                    "id": "depth_table",
                    "title": "Depth-matched and fixed-size fusion checks",
                    "subtitle": "Union-depth singles use each query's actual union size; RRF uses rank constant 60 and exactly 100 documents.",
                    "dataset": "candidate_table",
                    "sourceId": "candidate_source",
                    "defaultSort": {"field": "comparison", "direction": "asc"},
                    "columns": [
                        {
                            "field": "comparison",
                            "label": "Condition · qrels",
                            "type": "text",
                        },
                        {
                            "field": "mean_union_documents",
                            "label": "Union depth",
                            "format": "number",
                        },
                        {
                            "field": "harrier_at_union_depth",
                            "label": "Harrier @ depth",
                            "format": "percent",
                        },
                        {
                            "field": "kalm_at_union_depth",
                            "label": "KaLM @ depth",
                            "format": "percent",
                        },
                        {
                            "field": "union_recall",
                            "label": "Union recall",
                            "format": "percent",
                        },
                        {
                            "field": "union_depth_matched_gain_pp",
                            "label": "Matched gain (pp)",
                            "format": "number",
                        },
                        {
                            "field": "harrier_at_200",
                            "label": "Harrier R@200",
                            "format": "percent",
                        },
                        {
                            "field": "kalm_at_200",
                            "label": "KaLM R@200",
                            "format": "percent",
                        },
                        {
                            "field": "rrf_60_at_100",
                            "label": "RRF R@100",
                            "format": "percent",
                        },
                        {
                            "field": "rrf_60_gain_pp",
                            "label": "RRF gain (pp)",
                            "format": "number",
                        },
                    ],
                },
                {
                    "id": "overall_table",
                    "title": "Overall retrieval metrics",
                    "subtitle": "All 630 matched rows; KaLM-minus-Harrier delta is in percentage points.",
                    "dataset": "overall_metrics",
                    "sourceId": "overall_source",
                    "defaultSort": {"field": "metric", "direction": "asc"},
                    "columns": [
                        {"field": "metric", "label": "Metric", "type": "text"},
                        {"field": "query_count", "label": "Rows", "format": "number"},
                        {"field": "harrier", "label": "Harrier", "format": "percent"},
                        {"field": "kalm", "label": "KaLM", "format": "percent"},
                        {
                            "field": "delta_pp",
                            "label": "KaLM − Harrier (pp)",
                            "format": "number",
                        },
                    ],
                },
                {
                    "id": "condition_table",
                    "title": "Early-ranking metrics by query condition",
                    "subtitle": "Four top-10 metrics shown separately for 600 native and 30 English-oracle rows.",
                    "dataset": "condition_metrics",
                    "sourceId": "condition_source",
                    "defaultSort": {"field": "condition", "direction": "asc"},
                    "columns": [
                        {"field": "condition", "label": "Condition", "type": "text"},
                        {"field": "metric", "label": "Metric", "type": "text"},
                        {"field": "query_count", "label": "Rows", "format": "number"},
                        {"field": "harrier", "label": "Harrier", "format": "percent"},
                        {"field": "kalm", "label": "KaLM", "format": "percent"},
                        {
                            "field": "delta_pp",
                            "label": "KaLM − Harrier (pp)",
                            "format": "number",
                        },
                    ],
                },
                {
                    "id": "language_table",
                    "title": "Language-specific metric deltas",
                    "subtitle": "Positive values favor KaLM; negative values favor Harrier. Each cut has 30 qids.",
                    "dataset": "language_metrics",
                    "sourceId": "candidate_language_source",
                    "defaultSort": {
                        "field": "evidence_r100_delta_pp",
                        "direction": "desc",
                    },
                    "columns": [
                        {"field": "language", "label": "Language", "type": "text"},
                        {"field": "condition", "label": "Condition", "type": "text"},
                        {
                            "field": "evidence_r10_delta_pp",
                            "label": "Evidence R@10 Δ pp",
                            "format": "number",
                        },
                        {
                            "field": "evidence_ndcg10_delta_pp",
                            "label": "Evidence nDCG@10 Δ pp",
                            "format": "number",
                        },
                        {
                            "field": "gold_r10_delta_pp",
                            "label": "Gold R@10 Δ pp",
                            "format": "number",
                        },
                        {
                            "field": "gold_ndcg10_delta_pp",
                            "label": "Gold nDCG@10 Δ pp",
                            "format": "number",
                        },
                        {
                            "field": "evidence_r100_delta_pp",
                            "label": "Evidence R@100 Δ pp",
                            "format": "number",
                        },
                        {
                            "field": "gold_r100_delta_pp",
                            "label": "Gold R@100 Δ pp",
                            "format": "number",
                        },
                        {
                            "field": "union_evidence_gain_pp",
                            "label": "Union evidence gain pp",
                            "format": "number",
                        },
                        {
                            "field": "union_gold_gain_pp",
                            "label": "Union gold gain pp",
                            "format": "number",
                        },
                    ],
                },
                {
                    "id": "bootstrap_table",
                    "title": "Source-qid-clustered Recall@100 uncertainty",
                    "subtitle": "20,000 bootstrap samples over 30 source qids; intervals are descriptive for this screen.",
                    "dataset": "bootstrap_metrics",
                    "sourceId": "summary_source",
                    "defaultSort": {"field": "comparison", "direction": "asc"},
                    "columns": [
                        {
                            "field": "comparison",
                            "label": "Condition · qrels",
                            "type": "text",
                        },
                        {"field": "strategy", "label": "Comparison", "type": "text"},
                        {"field": "gain", "label": "Gain", "format": "percent"},
                        {"field": "ci_low", "label": "95% CI low", "format": "percent"},
                        {
                            "field": "ci_high",
                            "label": "95% CI high",
                            "format": "percent",
                        },
                    ],
                },
            ],
            "sources": [
                source_manifest(source_id, source_labels[source_id], path)
                for source_id, path in source_paths.items()
            ],
            "blocks": [
                {
                    "id": "title",
                    "type": "markdown",
                    "body": "# Harrier vs KaLM: Retrieval Screen and Reranker Candidate Decision",
                },
                {
                    "id": "technical_summary",
                    "type": "markdown",
                    "sourceId": "summary_source",
                    "body": "## Technical summary\n\n**Use the deduplicated Harrier + KaLM top-100 union for the next diagnostic reranker pass, and evaluate a fixed-size RRF top-100 subset from the same scores.** The full native union reaches **73.44% evidence Recall@100** and **82.47% gold Recall@100**. It contains about 165 documents rather than 100, so the raw **7.92** and **6.04 percentage-point** gains are not cost-matched. Against a single model searched to the same per-query depth, the union's point-estimate advantage falls to **2.42** and **1.05 points**, with intervals crossing zero.\n\n**RRF provides the clean 100-candidate comparison.** RRF top 100 improves native evidence and gold candidate recall by **3.23** and **2.60 points** over the better single top-100 retriever; only the evidence interval stays just above zero.\n\n**If only one native retriever can be used, KaLM is a reversible tie-break—not a winner.** It leads by about **2.1 points** at Recall@100 under both local qrel families, but both intervals cross zero. Harrier remains stronger on English-oracle queries and retrieves many unique documents.",
                },
                {
                    "id": "headline_metrics_block",
                    "type": "metric-strip",
                    "cardIds": [
                        "union_evidence_card",
                        "union_gold_card",
                        "rrf_card",
                        "candidate_overlap_card",
                    ],
                },
                {
                    "id": "candidate_finding",
                    "type": "markdown",
                    "sourceId": "candidate_source",
                    "body": "## The union is the best diagnostic pool, but depth explains much of its raw gain\n\nThe two retrievers share only about **35 of their top 100 documents** on native queries. Their deduplicated union averages **165 documents** and contains exactly **103,924 query-document pairs** across this screen. The raw union ceiling is therefore compared with a larger pool. A depth-matched check reduces the native union advantage to **2.42 points on evidence qrels** and **1.05 points on gold qrels**, and those intervals cross zero.\n\nFor a pointwise cross-encoder, scoring the union once still has high experimental value: membership flags let us measure Harrier top 100, KaLM top 100, RRF top 100, and the full union from the same scores. A listwise reranker would not permit this reuse.",
                },
                {
                    "id": "candidate_chart_block",
                    "type": "chart",
                    "chartId": "candidate_recall_chart",
                },
                {
                    "id": "candidate_table_block",
                    "type": "table",
                    "tableId": "candidate_table",
                },
                {"id": "depth_table_block", "type": "table", "tableId": "depth_table"},
                {
                    "id": "overall_finding",
                    "type": "markdown",
                    "sourceId": "overall_source",
                    "body": "## Overall and early-ranking metrics split by label family\n\nAcross all **630 rows**, KaLM leads evidence Recall@10 and nDCG@10, while Harrier leads gold Recall@10 and nDCG@10. This apparent disagreement mostly concerns ordering near the top. At the reranker-input depth of 100, KaLM has the higher native candidate recall on both families, while Harrier remains better for English-oracle queries.",
                },
                {
                    "id": "overall_table_block",
                    "type": "table",
                    "tableId": "overall_table",
                },
                {
                    "id": "condition_table_block",
                    "type": "table",
                    "tableId": "condition_table",
                },
                {
                    "id": "language_finding",
                    "type": "markdown",
                    "sourceId": "candidate_language_source",
                    "body": "## Language effects are heterogeneous\n\nNo model wins every language. Bengali strongly favors KaLM in this sample, while several cuts—including Welsh and the English oracle—favor Harrier. Indic results are mixed, and every language cut contains only **30 qids**, so these values are diagnostics for where to inspect—not stable language rankings.",
                },
                {
                    "id": "language_chart_block",
                    "type": "chart",
                    "chartId": "language_delta_chart",
                },
                {
                    "id": "language_table_block",
                    "type": "table",
                    "tableId": "language_table",
                },
                {
                    "id": "robustness_finding",
                    "type": "markdown",
                    "sourceId": "summary_source",
                    "body": "## Uncertainty rules out a final embedding winner\n\nBootstrap resampling treats the **30 source qids** as the independent units rather than pretending the 600 language-query rows are independent. The KaLM-versus-Harrier Recall@100 intervals cross zero. The raw union-versus-top-100 intervals are positive partly by construction because a union contains both top-100 sets and is larger. The informative depth-matched union intervals cross zero. RRF top 100 has a positive native evidence interval but an inconclusive native gold interval. Excluding the known `fi-10` anomaly leaves the top-line direction unchanged.",
                },
                {
                    "id": "bootstrap_table_block",
                    "type": "table",
                    "tableId": "bootstrap_table",
                },
                {
                    "id": "definitions",
                    "type": "markdown",
                    "body": "## Scope, definitions, and method\n\n- **Recall@K:** fraction of relevant qrel documents present in the first K retrieved documents.\n- **nDCG@10:** rank-discounted relevance among the first 10 documents.\n- **Evidence and gold qrels:** two different local experiment label sets. They are not organizer-provided qrels, and the report does not assume either is uniquely correct.\n- **Population:** corpus shard `0000`; 30 source qids; 20 native non-English query languages plus 30 English-oracle diagnostics; 4096-token chunks with overlap target 512; 36,081 passages.\n- **Union:** deduplicated document IDs from each model's top 100; 124–192 documents per query, mean 164.96 overall.\n- **Depth-matched single:** each model searched to that query's actual union size.\n- **RRF top 100:** reciprocal-rank fusion with rank constant 60, truncated to exactly 100 documents.\n- **Validation:** query keys, text hashes, scope, stored aggregates, ranked candidate recall, depth and fusion calculations, anomaly sensitivity, and passage-vector norms were independently recomputed from saved artifacts. No cross-encoder has been run yet.",
                },
                {
                    "id": "advisor_review",
                    "type": "markdown",
                    "sourceId": "advisor_source",
                    "body": "## Independent advisor review\n\nTwo frozen-packet reviews used Claude Fable, Codex GPT-5.6 Sol at xhigh reasoning, and Gemini 3.1 Pro High. The final panel unanimously supported the **union as the diagnostic reranker pool** and agreed that neither embedding model is a production winner. Two reviewers accepted KaLM as a reversible single-model native tie-break; one preferred no primary because its interval crosses zero.\n\nThe panel's strongest correction was the unequal-depth confound. The report now includes single-model recall at each query's union depth, single-model Recall@200, fixed-size RRF top 100, and clustered uncertainty. This lowers confidence in a permanent dual-retriever architecture while preserving the value of one union-scoring experiment.",
                },
                {
                    "id": "next_step",
                    "type": "markdown",
                    "body": "## Recommended next experiment\n\n1. Freeze each query's deduplicated top-100 union, exact candidate-origin flags, and the RRF-60 top-100 subset.\n2. Before launch, choose one bounded document representation and calculate the exact query-passage pair count; the current **103,924** count is at document grain.\n3. Use one pointwise multilingual cross-encoder to score the full union.\n4. From those scores, evaluate Harrier top 100, KaLM top 100, RRF top 100, and full-union conditions.\n5. Report native and English-oracle outcomes separately on both qrel families, with source-qid-clustered intervals, `fi-10` sensitivity, and language diagnostics.\n6. Promote a single or fused retriever only if post-reranker quality justifies its measured embedding, index, and latency cost.",
                },
                {
                    "id": "limitations",
                    "type": "markdown",
                    "body": "## Limitations and further questions\n\nThis is a one-shard screen with only 30 distinct information needs. The qrel families disagree at early ranks, language estimates are noisy, and no human adjudication establishes which local qrel family best matches the final objective. The raw union advantage partly reflects a 65% larger candidate pool, and the matched-depth advantage is inconclusive. Runtime comparisons are invalid because Harrier's final artifact resumed from corrected cached embeddings.\n\nThe remaining design choices are: one best passage versus multiple passages per document; cross-encoder model and token limit; pointwise versus listwise scoring; and whether the post-reranker gain is large enough to justify carrying two embedding models and indices.",
                },
            ],
        },
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "headline_metrics": headline_rows,
                "candidate_chart": candidate_chart_rows,
                "candidate_table": candidate_table_rows,
                "overall_metrics": overall_rows,
                "condition_metrics": condition_rows,
                "language_metrics": language_rows,
                "bootstrap_metrics": bootstrap_rows,
            },
            "accessIssues": [],
        },
        "sources": [
            source_record(
                source_id,
                f"{source_descriptions[source_id]} {source_labels[source_id]}.",
                path,
                generated_at,
            )
            for source_id, path in source_paths.items()
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
