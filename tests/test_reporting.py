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
