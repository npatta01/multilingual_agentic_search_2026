"""Aggregate-only experiment reporting.

The reporting boundary accepts private per-query rows but emits only numeric
aggregates and provenance labels.  Query/corpus text and raw execution logs
are intentionally not part of the output schema.
"""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mast_retrieval.manifest import canonical_json
from mast_retrieval.metrics import cluster_bootstrap

_CONDITIONS = frozenset({"native", "mt_en", "oracle_en"})
_SCOPES = frozenset({"shard_screen", "full_corpus"})
_LANGUAGES = frozenset(
    {
        "ar",
        "bn",
        "cy",
        "de",
        "en",
        "es",
        "fi",
        "fr",
        "gu",
        "hi",
        "kn",
        "ml",
        "or",
        "pa",
        "ru",
        "sw",
        "ta",
        "te",
        "th",
        "ur",
        "zh",
    }
)
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")
_STAGES = frozenset(
    {"fixture", "performance_sample", "shard_screen", "full_dev", "final_holdout"}
)
_TIERS = frozenset(
    {"cpu", "gpu", "unknown", "all", "cpu-small", "gpu-small", "gpu-large"}
)
_LIMITATIONS = frozenset(
    {
        "Shard-screen metrics are watermarked and do not represent "
        "full-corpus performance.",
        "Full-corpus result is reported separately from shard screening.",
        "Intervals resample source-qid clusters so language variants "
        "are not independent.",
    }
)
_REPORT_FIELDS = frozenset(
    {
        "schema",
        "stage",
        "watermark",
        "full_corpus",
        "coverage",
        "candidate_ceiling",
        "bootstrap",
        "query_aggregates",
        "language_aggregates",
        "tier_aggregates",
        "limitations",
    }
)
_COVERAGE_FIELDS = frozenset({"query_rows", "finite_metric_rows", "fraction"})
_BOOTSTRAP_FIELDS = frozenset(
    {"estimate", "lower", "upper", "replicates", "seed", "qid_clusters"}
)


def _get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _source_qid(value: Any) -> str:
    raw = str(value)
    pieces = raw.rsplit("-", 1)
    if len(pieces) == 2 and pieces[0] not in _LANGUAGES:
        raise ValueError("qid prefix is not approved")
    suffix = pieces[-1]
    if not suffix.isdecimal():
        raise ValueError("qid must be a numeric source identifier")
    return str(int(suffix))


def _bounded_identifier(value: Any, field: str, *, allow_all: bool = False) -> str:
    result = str(value)
    if allow_all and result == "all":
        return result
    if not _IDENTIFIER.fullmatch(result) or ".." in result:
        raise ValueError(f"{field} is not a safe bounded identifier")
    return result


def _metric(row: Any) -> float:
    for key in ("metric", "value", "recall", "evidence_recall", "score"):
        value = _get(row, key)
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("report metric must be numeric")
            result = float(value)
            if not math.isfinite(result):
                raise ValueError("report metrics must be finite")
            return result
    raise ValueError("report row has no metric value")


def _normalized_row(row: Any, *, stage: str) -> dict[str, Any]:
    qid = _get(row, "source_qid", _get(row, "qid"))
    if qid is None:
        raise ValueError("report rows must contain qid")
    language = str(_get(row, "language", "all"))
    if language != "all" and language not in _LANGUAGES:
        raise ValueError("language is not in the approved language set")
    condition = str(_get(row, "condition", "native"))
    if condition not in _CONDITIONS:
        raise ValueError(f"unknown report condition: {condition}")
    tier = _bounded_identifier(
        _get(row, "resource_tier", _get(row, "tier", "unknown")),
        "resource_tier",
    )
    if tier not in _TIERS:
        raise ValueError("resource_tier is not in the approved tier set")
    model = _bounded_identifier(
        _get(row, "model", _get(row, "model_id", "all")),
        "model",
        allow_all=True,
    )
    chunk_value = _get(row, "chunk_size", _get(row, "chunk_tokens", "all"))
    chunk_size: int | str
    if chunk_value == "all":
        chunk_size = "all"
    else:
        try:
            chunk_size = int(chunk_value)
        except (TypeError, ValueError) as exc:
            raise ValueError("chunk_size must be an integer") from exc
    default_scope = (
        "full_corpus" if stage in {"full_dev", "final_holdout"} else "shard_screen"
    )
    scope = str(_get(row, "corpus_scope", _get(row, "scope", default_scope)))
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

    if (
        isinstance(bootstrap_replicates, bool)
        or not isinstance(bootstrap_replicates, int)
        or bootstrap_replicates <= 0
    ):
        raise ValueError("bootstrap_replicates must be positive")
    if stage not in _STAGES:
        raise ValueError("report stage is not approved")
    normalized = [_normalized_row(row, stage=stage) for row in rows]
    if not normalized:
        raise ValueError("cannot report an empty result")
    expected_full = stage in {"full_dev", "final_holdout"}
    expected_scope = "full_corpus" if expected_full else "shard_screen"
    if any(row["corpus_scope"] != expected_scope for row in normalized):
        raise ValueError("report corpus scope is inconsistent with stage")
    if candidate_ceiling is not None:
        if isinstance(candidate_ceiling, bool) or not isinstance(
            candidate_ceiling, (int, float)
        ):
            raise ValueError("candidate_ceiling must be numeric")
        if not math.isfinite(float(candidate_ceiling)):
            raise ValueError("candidate_ceiling must be finite")
        if float(candidate_ceiling) < 0:
            raise ValueError("candidate_ceiling must be non-negative")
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
    full_corpus = expected_full
    if full_corpus:
        watermark = "full-corpus"
    else:
        watermark = "shard-0000"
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
        {
            key: (
                None
                if key == "chunk_size" and row.get(key) == "all"
                else row[key]
            )
            for key in allowed
            if key in row
        }
        for row in values
        if isinstance(row, Mapping)
    ]


def _validate_report_payload(report: Mapping[str, Any]) -> None:
    if set(report) != _REPORT_FIELDS:
        raise ValueError("report schema contains unknown or missing fields")
    if report.get("schema") != "mast-aggregate-report-v1":
        raise ValueError("report schema is not approved")
    stage = report.get("stage")
    if stage not in _STAGES:
        raise ValueError("report stage is not approved")
    watermark = report.get("watermark")
    expected_full = stage in {"full_dev", "final_holdout"}
    expected_watermark = "full-corpus" if expected_full else "shard-0000"
    if watermark != expected_watermark:
        raise ValueError("report watermark is not approved")
    if not isinstance(report.get("full_corpus"), bool):
        raise ValueError("report full_corpus flag is malformed")
    if report["full_corpus"] != expected_full:
        raise ValueError("report corpus scope is inconsistent with stage")
    coverage = report.get("coverage")
    if not isinstance(coverage, Mapping) or set(coverage) != _COVERAGE_FIELDS:
        raise ValueError("report coverage schema is malformed")
    for key in ("query_rows", "finite_metric_rows"):
        if (
            isinstance(coverage[key], bool)
            or not isinstance(coverage[key], int)
            or coverage[key] < 0
        ):
            raise ValueError("report coverage fields must be non-negative integers")
    if coverage["finite_metric_rows"] > coverage["query_rows"]:
        raise ValueError("report coverage finite count exceeds query count")
    if not isinstance(coverage["fraction"], (int, float)) or isinstance(
        coverage["fraction"], bool
    ) or not math.isfinite(float(coverage["fraction"])) or not 0 <= float(
        coverage["fraction"]
    ) <= 1:
        raise ValueError("report coverage fraction must be numeric")
    query_rows = coverage["query_rows"]
    finite_metric_rows = coverage["finite_metric_rows"]
    coverage_fraction = float(coverage["fraction"])
    if query_rows == 0:
        if finite_metric_rows != 0 or coverage_fraction != 0.0:
            raise ValueError(
                "report coverage fraction must be zero when query_rows is zero"
            )
    elif not math.isclose(
        coverage_fraction,
        finite_metric_rows / query_rows,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("report coverage fraction does not match coverage counts")
    ceiling = report.get("candidate_ceiling")
    if ceiling is not None and (
        isinstance(ceiling, bool)
        or not isinstance(ceiling, (int, float))
        or not math.isfinite(float(ceiling))
        or float(ceiling) < 0
    ):
        raise ValueError("candidate_ceiling must be numeric")
    bootstrap = report.get("bootstrap")
    if not isinstance(bootstrap, Mapping) or set(bootstrap) != _BOOTSTRAP_FIELDS:
        raise ValueError("report bootstrap schema is malformed")
    for key in ("estimate", "lower", "upper"):
        if not isinstance(bootstrap[key], (int, float)) or isinstance(
            bootstrap[key], bool
        ) or not math.isfinite(float(bootstrap[key])):
            raise ValueError("report bootstrap metrics must be numeric")
    if bootstrap["replicates"] <= 0:
        raise ValueError("report bootstrap replicates must be positive")
    for key in ("replicates", "seed", "qid_clusters"):
        if isinstance(bootstrap[key], bool) or not isinstance(bootstrap[key], int):
            raise ValueError("report bootstrap counts must be integers")
    if bootstrap["qid_clusters"] <= 0:
        raise ValueError("report bootstrap qid clusters must be positive")
    expected_fields = {
        "query_aggregates": frozenset(
            {
                "qid",
                "language",
                "condition",
                "resource_tier",
                "model",
                "chunk_size",
                "corpus_scope",
                "metric",
                "query_count",
            }
        ),
        "language_aggregates": frozenset(
            {
                "language",
                "condition",
                "resource_tier",
                "model",
                "chunk_size",
                "corpus_scope",
                "metric",
                "query_count",
            }
        ),
        "tier_aggregates": frozenset(
            {
                "resource_tier",
                "condition",
                "model",
                "chunk_size",
                "corpus_scope",
                "metric",
                "query_count",
            }
        ),
    }
    for collection_name in (
        "query_aggregates",
        "language_aggregates",
        "tier_aggregates",
    ):
        values = report.get(collection_name)
        if not isinstance(values, list):
            raise ValueError("report aggregate table is malformed")
        for row in values:
            if not isinstance(row, Mapping):
                raise ValueError("report aggregate row is malformed")
            if set(row) != expected_fields[collection_name]:
                raise ValueError("report row schema contains unknown or missing fields")
            if collection_name == "query_aggregates":
                _source_qid(row["qid"])
            language = row.get("language", "all")
            if language != "all" and language not in _LANGUAGES:
                raise ValueError("report language is not approved")
            condition = row.get("condition", "native")
            if condition not in _CONDITIONS:
                raise ValueError("report condition is not approved")
            _bounded_identifier(row.get("model", "all"), "report model", allow_all=True)
            tier = _bounded_identifier(
                row.get("resource_tier", "unknown"), "report tier"
            )
            if tier not in _TIERS:
                raise ValueError("report tier is not approved")
            chunk = row.get("chunk_size", "all")
            if chunk != "all" and (
                isinstance(chunk, bool)
                or not isinstance(chunk, int)
                or chunk not in {512, 1024, 2048, 4096}
            ):
                raise ValueError("report chunk size is not approved")
            if row["corpus_scope"] != (
                "full_corpus" if expected_full else "shard_screen"
            ):
                raise ValueError("report corpus scope is inconsistent with stage")
            if isinstance(row["metric"], bool) or not isinstance(
                row["metric"], (int, float)
            ) or not math.isfinite(float(row["metric"])):
                raise ValueError("report metric must be numeric")
            if (
                isinstance(row["query_count"], bool)
                or not isinstance(row["query_count"], int)
                or row["query_count"] < 0
            ):
                raise ValueError("report query_count must be a non-negative integer")
    limitations = report.get("limitations", [])
    if not isinstance(limitations, list) or any(
        not isinstance(item, str) for item in limitations
    ):
        raise ValueError("report limitations are malformed")
    if any(item not in _LIMITATIONS for item in limitations):
        raise ValueError("report limitation is not approved")


def write_aggregate_artifacts(
    report: Mapping[str, Any],
    output_dir: Path,
    *,
    approved_root: Path | None = None,
) -> dict[str, Path]:
    """Write sanitized JSON and aggregate Parquet artifacts."""

    payload = dict(report)
    _validate_report_payload(payload)
    canonical = canonical_json(payload)
    destination = Path(output_dir)
    if approved_root is not None:
        root = Path(approved_root).resolve()
        try:
            destination.resolve().relative_to(root)
        except ValueError as exc:
            raise ValueError(
                "report output must be under the approved private root"
            ) from exc
    destination.mkdir(parents=True, exist_ok=True)
    if any(
        (destination / name).exists()
        for name in ("aggregate.json", "aggregate.parquet")
    ):
        raise FileExistsError("aggregate artifacts already exist and are immutable")
    temporary = destination / ".aggregate.parquet.tmp"
    json_path = destination / "aggregate.json"
    parquet_path = destination / "aggregate.parquet"
    claim = destination / ".aggregate.lock"
    try:
        descriptor = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise FileExistsError("aggregate artifacts already claimed") from exc
    os.close(descriptor)
    try:
        descriptor = os.open(json_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical)
            handle.flush()
            os.fsync(handle.fileno())
        import pyarrow as pa  # type: ignore[import-untyped]
        import pyarrow.parquet as pq  # type: ignore[import-untyped]
        table = pa.Table.from_pylist(_parquet_rows(payload))
        pq.write_table(table, temporary)
        os.link(temporary, parquet_path)
        temporary.unlink()
    except BaseException:
        for partial in (temporary, parquet_path, json_path, claim):
            try:
                partial.unlink()
            except FileNotFoundError:
                pass
        raise
    return {"json": json_path, "parquet": parquet_path}


def write_markdown_artifact(
    path: Path, markdown: str, *, approved_root: Path | None = None
) -> Path:
    destination = Path(path)
    if approved_root is not None:
        try:
            destination.resolve().relative_to(Path(approved_root).resolve())
        except ValueError as exc:
            raise ValueError(
                "report output must be under the approved private root"
            ) from exc
    try:
        with destination.open("x", encoding="utf-8") as handle:
            handle.write(markdown)
    except FileExistsError as exc:
        raise FileExistsError(
            "Markdown report already exists and is immutable"
        ) from exc
    return destination


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a short aggregate-only Markdown report."""

    _validate_report_payload(report)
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
