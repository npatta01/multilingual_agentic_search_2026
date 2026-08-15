"""Document-level qrel metrics and qid-cluster confidence intervals."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mast_retrieval.types import RankedDocument


class MetricResult(float):
    """A numeric macro metric carrying explicit query coverage metadata."""

    def __new__(
        cls,
        value: float,
        *,
        evaluated_queries: int,
        total_queries: int,
        excluded_queries: int,
    ) -> MetricResult:
        result = float.__new__(cls, value)
        result.evaluated_queries = evaluated_queries
        result.total_queries = total_queries
        result.excluded_queries = excluded_queries
        return result

    evaluated_queries: int
    total_queries: int
    excluded_queries: int

    @property
    def coverage(self) -> float:
        """Fraction of supplied queries with at least one positive label."""

        if self.total_queries == 0:
            return 0.0
        return self.evaluated_queries / self.total_queries

    @property
    def value(self) -> float:
        return float(self)

    def __getitem__(self, key: str) -> float | int:
        values: dict[str, float | int] = {
            "value": self.value,
            "metric": self.value,
            "coverage": self.coverage,
            "evaluated_queries": self.evaluated_queries,
            "total_queries": self.total_queries,
            "excluded_queries": self.excluded_queries,
        }
        try:
            return values[key]
        except KeyError as exc:
            raise KeyError(key) from exc


def _positive_docs(labels: Any) -> frozenset[str]:
    if labels is None:
        return frozenset()
    if isinstance(labels, Mapping):
        return frozenset(
            str(docid)
            for docid, relevance in labels.items()
            if float(relevance) > 0
        )
    if isinstance(labels, (str, bytes)):
        return frozenset({str(labels)})
    return frozenset(str(docid) for docid in labels)


def _docids(ranking: Any, k: int) -> tuple[str, ...]:
    if isinstance(ranking, Mapping):
        ranking = ranking.values()
    values: list[str] = []
    for item in ranking:
        if isinstance(item, RankedDocument):
            docid = item.docid
        elif isinstance(item, str):
            docid = item
        elif hasattr(item, "docid"):
            docid = str(item.docid)
        else:
            raise TypeError("rankings must contain RankedDocument records or docids")
        if docid not in values:
            values.append(docid)
        if len(values) >= k:
            break
    return tuple(values)


def _canonical_qid(qid: Any) -> str:
    """Return one source-qid spelling for bare and language-prefixed IDs."""

    if isinstance(qid, bool):
        raise ValueError("qid must not be boolean")
    if isinstance(qid, int):
        return str(qid)
    if isinstance(qid, str):
        value = qid.strip()
        suffix = value.rsplit("-", 1)[-1]
        if suffix.isdecimal():
            return str(int(suffix))
        return value
    return str(qid)


def _qrel_signature(labels: Any) -> tuple[str, tuple[Any, ...]]:
    """Build a deterministic signature for alias-collision validation."""

    if isinstance(labels, Mapping):
        return (
            "mapping",
            tuple(
                sorted(
                    (str(docid), repr(relevance))
                    for docid, relevance in labels.items()
                )
            ),
        )
    if isinstance(labels, (str, bytes)):
        return ("sequence", (str(labels),))
    return ("sequence", tuple(sorted(str(docid) for docid in labels)))


def _canonicalize_qrels(qrels: Mapping[Any, Any]) -> dict[str, Any]:
    """Canonicalize qrel keys while rejecting conflicting aliases."""

    canonical: dict[str, Any] = {}
    signatures: dict[str, tuple[str, tuple[Any, ...]]] = {}
    original_keys: dict[str, Any] = {}
    for qid, labels in qrels.items():
        source_qid = _canonical_qid(qid)
        signature = _qrel_signature(labels)
        previous = signatures.get(source_qid)
        if previous is not None:
            if previous != signature:
                raise ValueError(
                    "ambiguous qid aliases with conflicting qrel content: "
                    f"{original_keys[source_qid]!r} and {qid!r}"
                )
            continue
        canonical[source_qid] = labels
        signatures[source_qid] = signature
        original_keys[source_qid] = qid
    return canonical


def _query_inputs(
    rankings: Any, qrels: Any
) -> tuple[tuple[Any, Any], ...]:
    """Normalize single-query and qid-to-query inputs."""

    if isinstance(rankings, Mapping):
        if not isinstance(qrels, Mapping):
            raise TypeError("qid-to-ranking input requires qid-to-qrels input")
        canonical_qrels = _canonicalize_qrels(qrels)
        qids = list(rankings)
        return tuple(
            (
                qid,
                canonical_qrels.get(_canonical_qid(qid), frozenset()),
            )
            for qid in qids
        )

    return ((None, qrels),)


def _metric_result(values: Sequence[float | None], total_queries: int) -> MetricResult:
    included = [value for value in values if value is not None]
    evaluated = len(included)
    excluded = total_queries - evaluated
    value = sum(included) / evaluated if included else math.nan
    return MetricResult(
        value,
        evaluated_queries=evaluated,
        total_queries=total_queries,
        excluded_queries=excluded,
    )


def recall_at_k(rankings: Any, qrels: Any, k: int) -> MetricResult:
    """Return macro document recall, excluding zero-positive qid rows.

    ``rankings`` may be one ranked-document sequence paired with one qrel set,
    or a mapping from qid to ranked-document sequence paired with qid qrels.
    Relevance is document-level and all positive judgments are counted in the
    denominator.  A caller evaluating the benchmark can assert
    ``result.excluded_queries == 0`` while synthetic diagnostics can inspect the
    explicit coverage instead of silently treating missing labels as zero.
    """

    if isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    inputs = _query_inputs(rankings, qrels)
    ranking_value = rankings
    values: list[float | None] = []
    for qid, labels in inputs:
        current = (
            ranking_value[qid] if isinstance(ranking_value, Mapping) else ranking_value
        )
        positives = _positive_docs(labels)
        if not positives:
            values.append(None)
            continue
        retrieved = _docids(current, k)
        values.append(len(set(retrieved) & positives) / len(positives))
    total = len(inputs)
    return _metric_result(values, total)


def ndcg_at_k(rankings: Any, qrels: Any, k: int) -> MetricResult:
    """Return macro binary-qrel nDCG, excluding zero-positive qid rows."""

    if isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    inputs = _query_inputs(rankings, qrels)
    ranking_value = rankings
    values: list[float | None] = []
    for qid, labels in inputs:
        current = (
            ranking_value[qid] if isinstance(ranking_value, Mapping) else ranking_value
        )
        positives = _positive_docs(labels)
        if not positives:
            values.append(None)
            continue
        retrieved = _docids(current, k)
        dcg = sum(
            1.0 / math.log2(index + 2)
            for index, docid in enumerate(retrieved)
            if docid in positives
        )
        ideal_count = min(len(positives), k)
        idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_count))
        values.append(dcg / idcg if idcg else None)
    return _metric_result(values, len(inputs))


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """A qid-cluster bootstrap estimate and percentile interval."""

    estimate: float
    lower: float
    upper: float
    replicates: int
    seed: int
    qids: tuple[Any, ...]

    @property
    def confidence_interval(self) -> tuple[float, float]:
        return self.lower, self.upper

    @property
    def ci(self) -> tuple[float, float]:
        return self.confidence_interval

    @property
    def interval(self) -> tuple[float, float]:
        return self.confidence_interval

    @property
    def n_replicates(self) -> int:
        return self.replicates

    def __getitem__(self, key: str) -> Any:
        values = {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "ci": self.confidence_interval,
            "replicates": self.replicates,
            "seed": self.seed,
            "qids": self.qids,
        }
        return values[key]


def _normalize_qid(qid: Any) -> Any:
    """Map language-prefixed qids to their shared numeric cluster."""

    return _canonical_qid(qid)


def _row_qid(row: Any) -> Any:
    if isinstance(row, Mapping):
        if "source_qid" in row:
            return _normalize_qid(row["source_qid"])
        if "qid" not in row:
            raise ValueError("bootstrap rows must contain qid")
        return _normalize_qid(row["qid"])
    if hasattr(row, "source_qid"):
        return _normalize_qid(row.source_qid)
    if hasattr(row, "qid"):
        return _normalize_qid(row.qid)
    if isinstance(row, (tuple, list)) and row:
        return row[0]
    raise ValueError("bootstrap rows must expose qid")


def _clusters(rows: Any) -> tuple[dict[Any, list[Any]], list[Any]]:
    grouped: dict[Any, list[Any]] = defaultdict(list)
    if isinstance(rows, Mapping):
        for qid, values in rows.items():
            qid = _normalize_qid(qid)
            if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
                grouped[qid].append(values)
            elif isinstance(values, Mapping) and "qid" in values:
                grouped[qid].append(values)
            else:
                grouped[qid].extend(values)
    else:
        for row in rows:
            grouped[_row_qid(row)].append(row)
    qids = sorted(grouped, key=lambda value: str(value))
    if not qids:
        raise ValueError("bootstrap requires at least one qid cluster")
    return grouped, qids


def _default_metric(rows: Sequence[Any]) -> float:
    values: list[float] = []
    for row in rows:
        if isinstance(row, Mapping):
            for key in ("value", "metric", "score"):
                if key in row:
                    values.append(float(row[key]))
                    break
            else:
                raise ValueError("bootstrap rows need a value, metric, or score")
        elif isinstance(row, (int, float)):
            values.append(float(row))
        elif hasattr(row, "value"):
            values.append(float(row.value))
        else:
            raise ValueError("bootstrap rows need a numeric metric value")
    if not values:
        raise ValueError("bootstrap metric received no rows")
    return sum(values) / len(values)


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot calculate percentile of empty values")
    index = (len(ordered) - 1) * fraction
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def cluster_bootstrap(
    rows: Any,
    metric: Callable[[Sequence[Any]], float] | None = None,
    *,
    seed: int = 0,
    replicates: int = 1000,
) -> BootstrapResult:
    """Bootstrap complete qid clusters, retaining every language row.

    Rows are grouped by ``qid`` before sampling.  Each replicate samples the
    number of qids present in the source with replacement and concatenates every
    language row for each sampled qid.  This prevents the 1,050 language rows
    from being mistaken for independent observations.
    """

    if isinstance(replicates, bool) or replicates <= 0:
        raise ValueError("replicates must be a positive integer")
    if isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    grouped, qids = _clusters(rows)
    scorer = metric or _default_metric
    original = [row for qid in qids for row in grouped[qid]]
    estimate = float(scorer(original))
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(replicates):
        sampled = [qids[rng.randrange(len(qids))] for _ in qids]
        sample_rows = [row for qid in sampled for row in grouped[qid]]
        values.append(float(scorer(sample_rows)))
    return BootstrapResult(
        estimate=estimate,
        lower=_percentile(values, 0.025),
        upper=_percentile(values, 0.975),
        replicates=replicates,
        seed=seed,
        qids=tuple(qids),
    )
