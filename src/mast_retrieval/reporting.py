"""Aggregate-only experiment reporting.

The reporting boundary accepts private per-query rows but emits only numeric
aggregates and provenance labels.  Query/corpus text and raw execution logs
are intentionally not part of the output schema.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.manifest import canonical_json
from mast_retrieval.metrics import cluster_bootstrap

_CONDITIONS = frozenset({"native", "mt_en", "oracle_en"})
_SCOPES = frozenset({"shard_screen", "full_corpus"})


def _get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _source_qid(value: Any) -> str:
    raw = str(value)
    suffix = raw.rsplit("-", 1)[-1]
    return str(int(suffix)) if suffix.isdecimal() else raw


def _metric(row: Any) -> float:
    for key in ("metric", "value", "recall", "evidence_recall", "score"):
        value = _get(row, key)
        if value is not None:
            result = float(value)
            if not math.isfinite(result):
                raise ValueError("report metrics must be finite")
            return result
    raise ValueError("report row has no metric value")


def _normalized_row(row: Any) -> dict[str, Any]:
    qid = _get(row, "source_qid", _get(row, "qid"))
    if qid is None:
        raise ValueError("report rows must contain qid")
    language = str(_get(row, "language", "all"))
    condition = str(_get(row, "condition", "native"))
    if condition not in _CONDITIONS:
        raise ValueError(f"unknown report condition: {condition}")
    tier = str(_get(row, "resource_tier", _get(row, "tier", "unknown")))
    model = str(_get(row, "model", _get(row, "model_id", "all")))
    chunk_value = _get(row, "chunk_size", _get(row, "chunk_tokens", "all"))
    chunk_size: int | str
    if chunk_value == "all":
        chunk_size = "all"
    else:
        try:
            chunk_size = int(chunk_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("chunk_size must be an integer") from exc
    scope = str(_get(row, "corpus_scope", _get(row, "scope", "shard_screen")))
    if scope not in _SCOPES:
        raise ValueError(f"unknown corpus scope: {scope}")
    return {
        "qid": _source_qid(qid),
        "language": language,
        "condition": condition,
        "resource_tier": tier,
        "model": model,
        "chunk_size": chunk_size,
        "corpus_scope": scope,
        "metric": _metric(row),
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def _group_average(
    rows: Iterable[Mapping[str, Any]], keys: Sequence[str]
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(float(row["metric"]))
    result: list[dict[str, Any]] = []
    for values_key, values in sorted(
        groups.items(), key=lambda item: tuple(str(x) for x in item[0])
    ):
        record = {key: value for key, value in zip(keys, values_key, strict=True)}
        record.update({"metric": _mean(values), "query_count": len(values)})
        result.append(record)
    return result


def _bootstrap_rows(
    rows: Sequence[Mapping[str, Any]], replicates: int, seed: int
) -> dict[str, Any]:
    if not rows:
        return {
            "estimate": math.nan,
            "lower": math.nan,
            "upper": math.nan,
            "replicates": replicates,
            "seed": seed,
            "qid_clusters": 0,
        }
    result = cluster_bootstrap(rows, seed=seed, replicates=replicates)
    return {
        "estimate": result.estimate,
        "lower": result.lower,
        "upper": result.upper,
        "replicates": result.replicates,
        "seed": result.seed,
        "qid_clusters": len(result.qids),
    }


def aggregate_rows(
    rows: Iterable[Any],
    *,
    stage: str,
    bootstrap_replicates: int = 1000,
    bootstrap_seed: int = 0,
    candidate_ceiling: float | None = None,
) -> dict[str, Any]:
    """Build per-query, per-language, and resource-tier aggregates."""

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    normalized = [_normalized_row(row) for row in rows]
    if not normalized:
        raise ValueError("cannot report an empty result")
    query_aggregates = _group_average(
        normalized,
        (
            "qid",
            "language",
            "condition",
            "resource_tier",
            "model",
            "chunk_size",
            "corpus_scope",
        ),
    )
    language_aggregates = _group_average(
        query_aggregates,
        (
            "language",
            "condition",
            "resource_tier",
            "model",
            "chunk_size",
            "corpus_scope",
        ),
    )
    tier_aggregates = _group_average(
        query_aggregates,
        (
            "resource_tier",
            "condition",
            "model",
            "chunk_size",
            "corpus_scope",
        ),
    )
    full_corpus = stage in {"full_dev", "final_holdout"} or any(
        row["corpus_scope"] == "full_corpus" for row in normalized
    )
    if stage == "shard_screen":
        watermark = "shard-0000"
    elif full_corpus:
        watermark = "full-corpus"
    else:
        watermark = stage
    total_rows = len(query_aggregates)
    finite_rows = sum(math.isfinite(float(row["metric"])) for row in query_aggregates)
    report: dict[str, Any] = {
        "schema": "mast-aggregate-report-v1",
        "stage": stage,
        "watermark": watermark,
        "full_corpus": full_corpus,
        "coverage": {
            "query_rows": total_rows,
            "finite_metric_rows": finite_rows,
            "fraction": finite_rows / total_rows if total_rows else 0.0,
        },
        "candidate_ceiling": candidate_ceiling,
        "bootstrap": _bootstrap_rows(
            query_aggregates, bootstrap_replicates, bootstrap_seed
        ),
        "query_aggregates": query_aggregates,
        "language_aggregates": language_aggregates,
        "tier_aggregates": tier_aggregates,
        "limitations": [
            "Shard-screen metrics are watermarked and do not represent "
            "full-corpus performance."
            if not full_corpus
            else "Full-corpus result is reported separately from shard screening.",
            "Intervals resample source-qid clusters so language variants "
            "are not independent.",
        ],
    }
    # Validate the complete output recursively before it can be persisted.
    canonical_json(report)
    return report


def _parquet_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    values = report.get("query_aggregates")
    if not isinstance(values, list):
        return []
    allowed = (
        "qid",
        "language",
        "condition",
        "resource_tier",
        "model",
        "chunk_size",
        "corpus_scope",
        "metric",
        "query_count",
    )
    return [
        {key: row[key] for key in allowed if key in row}
        for row in values
        if isinstance(row, Mapping)
    ]


def write_aggregate_artifacts(
    report: Mapping[str, Any], output_dir: Path
) -> dict[str, Path]:
    """Write sanitized JSON and aggregate Parquet artifacts."""

    payload = dict(report)
    canonical = canonical_json(payload)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "aggregate.json"
    json_path.write_bytes(canonical)
    parquet_path = destination / "aggregate.parquet"
    try:
        import pyarrow as pa  # type: ignore[import-untyped]
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - dependency is pinned.
        raise RuntimeError("pyarrow is required to write aggregate Parquet") from exc
    table = pa.Table.from_pylist(_parquet_rows(payload))
    pq.write_table(table, parquet_path)
    return {"json": json_path, "parquet": parquet_path}


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a short aggregate-only Markdown report."""

    stage = str(report.get("stage", "unknown"))
    watermark = str(report.get("watermark", "unknown"))
    coverage = report.get("coverage", {})
    bootstrap = report.get("bootstrap", {})
    lines = [
        "# Retrieval experiment report",
        "",
        f"- Stage: `{stage}`",
        f"- Data scope: `{watermark}`",
        f"- Query rows: `{coverage.get('query_rows', 0)}`",
        f"- Finite metric coverage: `{coverage.get('fraction', 0.0):.3f}`",
        f"- QID-cluster bootstrap: `{bootstrap.get('lower')}`–"
        f"`{bootstrap.get('upper')}` "
        f"({bootstrap.get('replicates', 0)} replicates)",
        "",
        "## Conditions",
        "",
        "Condition labels retained: `native`, `mt_en`, `oracle_en` "
        "(diagnostic only for the latter two).",
        "",
        "## Language aggregates",
        "",
        "| language | condition | resource_tier | model | chunk_size | metric | "
        "query_count |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in report.get("language_aggregates", []):
        if isinstance(row, Mapping):
            lines.append(
                f"| {row.get('language', '')} | {row.get('condition', '')} | "
                f"{row.get('resource_tier', '')} | {row.get('model', '')} | "
                f"{row.get('chunk_size', '')} | {row.get('metric', '')} | "
                f"{row.get('query_count', 0)} |"
            )
    lines.extend(
        [
            "",
            "## Resource-tier aggregates",
            "",
            "| resource_tier | condition | model | chunk_size | metric | query_count |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in report.get("tier_aggregates", []):
        if isinstance(row, Mapping):
            lines.append(
                f"| {row.get('resource_tier', '')} | {row.get('condition', '')} | "
                f"{row.get('model', '')} | {row.get('chunk_size', '')} | "
                f"{row.get('metric', '')} | {row.get('query_count', 0)} |"
            )
    lines.extend(
        [
            "## Limitations",
            "",
        ]
    )
    for limitation in report.get("limitations", []):
        lines.append(f"- {limitation}")
    return "\n".join(lines) + "\n"


aggregate_report = aggregate_rows
write_report = write_aggregate_artifacts
aggregate_results = aggregate_rows
write_aggregates = write_aggregate_artifacts
render_report = render_markdown
