from pathlib import Path

import pytest

from mast_retrieval.reporting import (
    aggregate_rows,
    render_markdown,
    write_aggregate_artifacts,
)


def rows() -> list[dict[str, object]]:
    return [
        {
            "qid": "1",
            "language": "en",
            "condition": "native",
            "resource_tier": "cpu",
            "model": "encoder-a",
            "chunk_size": 512,
            "metric": 1.0,
        },
        {
            "qid": "1",
            "language": "de",
            "condition": "mt_en",
            "resource_tier": "cpu",
            "metric": 0.0,
        },
        {
            "qid": "2",
            "language": "en",
            "condition": "oracle_en",
            "resource_tier": "gpu",
            "metric": 1.0,
        },
    ]


def test_aggregation_is_per_query_then_language_and_tier() -> None:
    report = aggregate_rows(rows(), stage="shard_screen", bootstrap_replicates=32)
    assert report["stage"] == "shard_screen"
    assert report["watermark"] == "shard-0000"
    assert report["full_corpus"] is False
    assert {row["language"] for row in report["language_aggregates"]} == {"en", "de"}
    assert {row["resource_tier"] for row in report["tier_aggregates"]} == {"cpu", "gpu"}
    assert report["bootstrap"]["replicates"] == 32


def test_full_corpus_report_is_distinguished_and_sanitized(tmp_path: Path) -> None:
    report = aggregate_rows(
        [{**rows()[0], "corpus_scope": "full_corpus", "text": "must not persist"}],
        stage="final_holdout",
        bootstrap_replicates=8,
    )
    assert report["full_corpus"] is True
    assert report["watermark"] == "full-corpus"
    assert "text" not in str(report).lower()
    paths = write_aggregate_artifacts(report, tmp_path)
    assert paths["json"].exists() and paths["parquet"].exists()
    markdown = render_markdown(report)
    assert "must not persist" not in markdown
    assert "native" in markdown and "mt_en" in markdown and "oracle_en" in markdown
    assert "language" in markdown and "resource_tier" in markdown
    assert "en" in markdown and "cpu" in markdown
    assert report["query_aggregates"][0]["model"] == "encoder-a"
    assert report["query_aggregates"][0]["chunk_size"] == 512


def test_report_rejects_unsafe_values_and_unapproved_output_location(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="language"):
        aggregate_rows(
            [{"qid": "1", "language": "secret query", "metric": 1.0}],
            stage="shard_screen",
        )
    with pytest.raises(ValueError, match="qid"):
        aggregate_rows(
            [{"qid": "secret-1", "language": "en", "metric": 1.0}],
            stage="shard_screen",
        )
    report = aggregate_rows(rows(), stage="shard_screen", bootstrap_replicates=8)
    approved = tmp_path / "private"
    outside = tmp_path / "outside"
    with pytest.raises(ValueError, match="private root"):
        write_aggregate_artifacts(report, outside, approved_root=approved)
    unsafe = dict(report)
    unsafe["limitations"] = ["secret query text"]
    with pytest.raises(ValueError, match="limitation"):
        write_aggregate_artifacts(unsafe, approved)


def test_reporting_rejects_unknown_top_level_and_row_fields(tmp_path: Path) -> None:
    report = aggregate_rows(rows(), stage="shard_screen", bootstrap_replicates=8)
    unknown_top_level = dict(report)
    unknown_top_level["raw_query_text"] = "secret"
    with pytest.raises(ValueError, match="schema"):
        write_aggregate_artifacts(unknown_top_level, tmp_path / "top-level")
    unknown_row = dict(report)
    unknown_row["query_aggregates"] = [
        {**report["query_aggregates"][0], "raw_query_text": "secret"}
    ]
    with pytest.raises(ValueError, match="schema"):
        write_aggregate_artifacts(unknown_row, tmp_path / "row")


def test_reporting_rejects_text_metrics_and_candidate_ceiling() -> None:
    with pytest.raises(ValueError, match="metric"):
        aggregate_rows(
            [{"qid": "1", "language": "en", "metric": "secret"}],
            stage="shard_screen",
        )
    with pytest.raises(ValueError, match="candidate_ceiling"):
        aggregate_rows(
            [{"qid": "1", "language": "en", "metric": 1.0}],
            stage="shard_screen",
            candidate_ceiling="secret",  # type: ignore[arg-type]
        )


def test_reporting_rejects_full_corpus_scope_on_shard_stage() -> None:
    with pytest.raises(ValueError, match="scope"):
        aggregate_rows(
            [
                {
                    "qid": "1",
                    "language": "en",
                    "metric": 1.0,
                    "corpus_scope": "full_corpus",
                }
            ],
            stage="shard_screen",
        )


def test_non_full_stages_use_only_the_shard_watermark() -> None:
    report = aggregate_rows(
        [{"qid": "1", "language": "en", "metric": 1.0}],
        stage="performance_sample",
    )
    assert report["full_corpus"] is False
    assert report["watermark"] == "shard-0000"


def test_failed_aggregate_write_releases_claim_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = aggregate_rows(rows(), stage="shard_screen", bootstrap_replicates=8)
    output = tmp_path / "retry"
    import pyarrow.parquet as pq

    def fail_write(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected parquet failure")

    monkeypatch.setattr(pq, "write_table", fail_write)
    with pytest.raises(RuntimeError, match="injected"):
        write_aggregate_artifacts(report, output)
    assert not (output / ".aggregate.lock").exists()
    assert not (output / "aggregate.json").exists()
    monkeypatch.undo()
    paths = write_aggregate_artifacts(report, output)
    assert paths["json"].exists() and paths["parquet"].exists()


def test_reporting_rejects_inconsistent_coverage_and_counts(tmp_path: Path) -> None:
    report = aggregate_rows(rows(), stage="shard_screen", bootstrap_replicates=8)
    over_count = dict(report)
    over_count["coverage"] = {
        **report["coverage"],
        "finite_metric_rows": report["coverage"]["query_rows"] + 1,
    }
    with pytest.raises(ValueError, match="coverage"):
        write_aggregate_artifacts(over_count, tmp_path / "over-count")
    bad_fraction = dict(report)
    bad_fraction["coverage"] = {**report["coverage"], "fraction": 1.1}
    with pytest.raises(ValueError, match="fraction"):
        write_aggregate_artifacts(bad_fraction, tmp_path / "fraction")
    bad_replicates = dict(report)
    bad_replicates["bootstrap"] = {**report["bootstrap"], "replicates": 0}
    with pytest.raises(ValueError, match="bootstrap"):
        write_aggregate_artifacts(bad_replicates, tmp_path / "replicates")
    bad_clusters = dict(report)
    bad_clusters["bootstrap"] = {**report["bootstrap"], "qid_clusters": 0}
    with pytest.raises(ValueError, match="bootstrap"):
        write_aggregate_artifacts(bad_clusters, tmp_path / "clusters")


def test_reporting_requires_coverage_fraction_to_match_counts(tmp_path: Path) -> None:
    report = aggregate_rows(rows(), stage="shard_screen", bootstrap_replicates=8)
    mismatched = dict(report)
    mismatched["coverage"] = {
        "query_rows": 3,
        "finite_metric_rows": 1,
        "fraction": 0.5,
    }
    with pytest.raises(ValueError, match="coverage fraction"):
        write_aggregate_artifacts(mismatched, tmp_path / "mismatched")

    nonzero_empty_fraction = dict(report)
    nonzero_empty_fraction["coverage"] = {
        "query_rows": 0,
        "finite_metric_rows": 0,
        "fraction": 0.000_000_000_001,
    }
    with pytest.raises(ValueError, match="coverage fraction"):
        write_aggregate_artifacts(nonzero_empty_fraction, tmp_path / "empty")


def test_reporting_rejects_negative_or_nonfinite_candidate_ceiling() -> None:
    with pytest.raises(ValueError, match="candidate_ceiling"):
        aggregate_rows(
            [{"qid": "1", "language": "en", "metric": 1.0}],
            stage="shard_screen",
            candidate_ceiling=-1,
        )
    with pytest.raises(ValueError, match="candidate_ceiling"):
        aggregate_rows(
            [{"qid": "1", "language": "en", "metric": 1.0}],
            stage="shard_screen",
            candidate_ceiling=float("inf"),
        )
