from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
from mast_retrieval.cli import app
from mast_retrieval.experiment import write_selection_artifact, write_stage_record
from mast_retrieval.manifest import canonical_json
from mast_retrieval.workloads import (
    execute_final_holdout,
    validate_workload_result,
    write_measured_workload,
)

APPROVED_CHUNK_GRID = [[512, 64], [1024, 128], [2048, 256], [4096, 512]]


def _config(tmp_path: Path) -> tuple[Path, Path]:
    private_root = tmp_path / "private"
    config = tmp_path / "pilot.toml"
    config.write_text(
        "\n".join(
            (
                'stage = "shard_screen"',
                "allow_holdout = false",
                f'artifact_root = "{private_root}"',
                'split_seed = "seed"',
                "retrieved_unique_docs = 200",
                "rerank_unique_docs = 100",
                "passages_per_document = 2",
                "chunks = [[512, 64], [1024, 128], [2048, 256], [4096, 512]]",
                "",
                "[source_revisions]",
                f'mast_corpus = "{"a" * 40}"',
                f'tevatron_corpus = "{"b" * 40}"',
                f'multilingual_queries = "{"c" * 40}"',
                f'indic_queries = "{"d" * 40}"',
                f'qrels = "{"e" * 40}"',
                "",
            )
        ),
        encoding="utf-8",
    )
    return config, private_root


def _run_fixture(config: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "run-stage",
            "--config",
            str(config),
            "--stage",
            "fixture",
            "--run-id",
            "fixture-contract",
        ],
    )
    assert result.exit_code == 0, result.stdout


def _write_query_manifest(root: Path) -> None:
    languages = [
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
    ]
    qids = list(range(50))
    (root / "sources" / "query-manifest.json").write_bytes(
        canonical_json(
            {
                "schema": "mast-query-manifest-v1",
                "qids": qids,
                "languages": languages,
                "rows": [
                    {"source_qid": qid, "language": language}
                    for language in languages
                    for qid in qids
                ],
            }
        )
        + b"\n"
    )


def _valid_performance_result() -> dict[str, object]:
    return {
        "schema": "mast-performance-sample-v2",
        "sample_size": 100,
        "strata": {
            "length": {"short": 25, "median": 25, "long": 25, "extreme": 25},
            "relevance": {"positive": 50, "distractor": 50},
            "cells": {
                "short_positive": 13,
                "short_distractor": 12,
                "median_positive": 12,
                "median_distractor": 13,
                "long_positive": 13,
                "long_distractor": 12,
                "extreme_positive": 12,
                "extreme_distractor": 13,
            },
        },
        "token_count": {"total": 1000, "p50": 8.0, "p95": 16.0, "maximum": 20.0},
        "chunk_configs": [
            {
                "tokens": tokens,
                "overlap": overlap,
                "passage_count": 100,
                "elapsed_seconds": 1.0,
            }
            for tokens, overlap in APPROVED_CHUNK_GRID
        ],
        "embedding": {
            "chunk_tokens": 512,
            "rows": 100,
            "dimension": 4096,
            "elapsed_seconds": 1.0,
            "passages_per_second": 100.0,
            "tokens_per_second": 1000.0,
        },
        "reranking": {
            "candidate_documents": 100,
            "pairs": 100,
            "elapsed_seconds": 1.0,
            "pairs_per_second": 100.0,
        },
        "peak_memory_bytes": {"rss": 1, "cuda_allocated": 0},
        "projection": {"gpu_hours": None, "cost_usd": None},
    }


def _valid_retrieval_result(stage: str) -> dict[str, object]:
    conditions = ["native"]
    condition_rows: dict[str, int] | None = None
    query_rows = 30
    if stage == "full_dev":
        conditions = ["native", "mt_en", "oracle_en"]
        condition_rows = {"native": 600, "mt_en": 600, "oracle_en": 30}
        query_rows = 1230
    result: dict[str, object] = {
        "schema": f"mast-{stage}-result-v1",
        "corpus_scope": "shard" if stage == "shard_screen" else "full_corpus",
        "candidate_documents": 200,
        "passage_rows": 400,
        "query_conditions": conditions,
        "coverage": {
            "query_rows": query_rows,
            "finite_metric_rows": query_rows,
            "fraction": 1.0,
        },
        "metrics": {
            "recall_at_10": 0.5,
            "recall_at_50": 0.6,
            "recall_at_100": 0.7,
            "ndcg_at_10": 0.4,
        },
    }
    if stage == "shard_screen":
        result["shard_id"] = "0000"
    if condition_rows is not None:
        result["condition_rows"] = condition_rows
    return result


def test_non_fixture_stage_requires_completed_workload_artifact(tmp_path: Path) -> None:
    config, private_root = _config(tmp_path)
    _run_fixture(config)
    (private_root / "sources").mkdir(parents=True)
    (private_root / "sources" / "source-manifest.json").write_text("{}\n")
    (private_root / "sources" / "performance-sample-input.json").write_text(
        "{}\n", encoding="utf-8"
    )
    _write_query_manifest(private_root)
    split = {
        "schema": "mast-qid-partition-v1",
        "seed": "mast-2026-pilot-v1",
        "development": list(range(30)),
        "holdout": list(range(30, 50)),
    }
    (private_root / "qid-partition.json").write_bytes(canonical_json(split) + b"\n")

    result = CliRunner().invoke(
        app,
        [
            "run-stage",
            "--config",
            str(config),
            "--stage",
            "performance_sample",
            "--run-id",
            "performance-contract",
            "--model-revision",
            "a" * 40,
            "--tokenizer-revision",
            "b" * 40,
            "--reranker-revision",
            "d" * 40,
            "--container-digest",
            "sha256:" + "c" * 64,
        ],
    )
    assert result.exit_code != 0
    assert "workload" in str(result.exception).casefold()
    assert not (
        private_root / "runs" / "performance-contract" / "stage-record.json"
    ).exists()


def test_split_provenance_requires_exact_seed_shape_and_catalog_membership(
    tmp_path: Path,
) -> None:
    root = tmp_path / "private"
    root.mkdir()
    path = root / "qid-partition.json"
    path.write_bytes(
        canonical_json(
            {
                "schema": "mast-qid-partition-v1",
                "seed": "wrong-seed",
                "development": list(range(30)),
                "holdout": list(range(30, 50)),
            }
        )
        + b"\n"
    )
    with pytest.raises(ValueError, match="schema or seed"):
        cli_module._load_split_provenance(
            root, required=True, catalog_qids=set(range(50))
        )

    path.write_bytes(
        canonical_json(
            {
                "schema": "mast-qid-partition-v1",
                "seed": "mast-2026-pilot-v1",
                "development": list(range(30)),
                "holdout": list(range(31, 51)),
            }
        )
        + b"\n"
    )
    with pytest.raises(ValueError, match="membership"):
        cli_module._load_split_provenance(
            root, required=True, catalog_qids=set(range(50))
        )


def test_split_provenance_checks_validated_catalog_without_caller_qids(
    tmp_path: Path,
) -> None:
    root = tmp_path / "private"
    (root / "sources").mkdir(parents=True)
    _write_query_manifest(root)
    path = root / "sources" / "qid-partition.json"
    path.write_bytes(
        canonical_json(
            {
                "schema": "mast-qid-partition-v1",
                "seed": "mast-2026-pilot-v1",
                "development": list(range(30)),
                "holdout": list(range(31, 51)),
            }
        )
        + b"\n"
    )
    with pytest.raises(ValueError, match="membership"):
        cli_module._load_split_provenance(root, required=True)


def test_performance_input_binds_doc_text_hashes_and_development_qrels(
    tmp_path: Path,
) -> None:
    root = tmp_path / "private"
    root.mkdir()
    sample = root / "sample.json"
    documents = [
        {
            "docid": f"d{index}",
            "text": f"document {index}",
            "text_sha256": hashlib.sha256(f"document {index}".encode()).hexdigest(),
            "relevance": "positive" if index == 0 else "distractor",
        }
        for index in range(100)
    ]
    sample.write_text(
        json.dumps({"schema": "mast-performance-input-v1", "documents": documents}),
        encoding="utf-8",
    )
    corpus_hashes = {item["docid"]: item["text_sha256"] for item in documents}
    with pytest.raises(ValueError, match="qrel"):
        cli_module._load_performance_input(
            root,
            sample,
            corpus_text_hashes=corpus_hashes,
            development_qrels={"positive": set(), "distractor": set(corpus_hashes)},
        )
    with pytest.raises(ValueError, match="text hash"):
        cli_module._load_performance_input(
            root,
            sample,
            corpus_text_hashes={**corpus_hashes, "d0": "0" * 64},
            development_qrels={
                "positive": {"d0"},
                "distractor": set(corpus_hashes) - {"d0"},
            },
        )


def test_non_fixture_stage_records_completed_workload_and_real_cost(
    tmp_path: Path,
) -> None:
    config, private_root = _config(tmp_path)
    _run_fixture(config)
    (private_root / "sources").mkdir(parents=True)
    source_manifest = private_root / "sources" / "source-manifest.json"
    source_manifest.write_text("{}\n", encoding="utf-8")
    _write_query_manifest(private_root)
    split = {
        "schema": "mast-qid-partition-v1",
        "seed": "mast-2026-pilot-v1",
        "development": list(range(30)),
        "holdout": list(range(30, 50)),
    }
    split_path = private_root / "qid-partition.json"
    split_path.write_bytes(canonical_json(split) + b"\n")
    fixture_record = json.loads(
        (private_root / "runs" / "fixture-contract" / "stage-record.json").read_text()
    )
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    sample_path = private_root / "sources" / "performance-sample-input.json"
    sample_path.write_text("{}\n", encoding="utf-8")
    provenance = {
        "config_sha256": config_hash,
        "source_manifest_sha256": source_hash,
        "qid_partition_sha256": split_hash,
        "model_revision": "a" * 40,
        "tokenizer_revision": "b" * 40,
        "container_digest": "sha256:" + "c" * 64,
        "upstream_manifest_ids": [fixture_record["run_id"]],
        "index_sha256": "not-applicable",
        "candidate_sha256": "not-applicable",
        "sample_manifest_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
        "reranker_revision": "d" * 40,
        "chunk_grid": APPROVED_CHUNK_GRID,
    }
    write_measured_workload(
        root=private_root,
        stage="performance_sample",
        provenance=provenance,
        metrics={
            "schema": "mast-performance_sample-metrics-v1",
            "provenance": provenance,
            "result": _valid_performance_result(),
        },
        work_seconds=2.0,
        gpu_hours=2.0 / 3600.0,
        cost_usd=2.0 / 3600.0 * 0.44,
    )

    result = CliRunner().invoke(
        app,
        [
            "run-stage",
            "--config",
            str(config),
            "--stage",
            "performance_sample",
            "--run-id",
            "performance-contract",
            "--model-revision",
            "a" * 40,
            "--tokenizer-revision",
            "b" * 40,
            "--reranker-revision",
            "d" * 40,
            "--container-digest",
            "sha256:" + "c" * 64,
        ],
    )
    assert result.exit_code == 0, result.stdout
    run_manifest_path = (
        private_root / "runs" / "performance-contract" / "run-manifest.json"
    )
    run_manifest = json.loads(run_manifest_path.read_text())
    assert run_manifest["gpu_hours"] > 0
    assert run_manifest["cost_usd"] > 0
    assert run_manifest["extra"]["workload_sha256"]


def test_performance_command_writes_content_addressed_workload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, private_root = _config(tmp_path)
    _run_fixture(config)
    (private_root / "sources").mkdir(parents=True)
    (private_root / "sources" / "source-manifest.json").write_text("{}\n")
    _write_query_manifest(private_root)
    split = {
        "schema": "mast-qid-partition-v1",
        "seed": "mast-2026-pilot-v1",
        "development": list(range(30)),
        "holdout": list(range(30, 50)),
    }
    (private_root / "qid-partition.json").write_bytes(canonical_json(split) + b"\n")
    sample = private_root / "sample.json"
    sample.write_text(
        json.dumps(
            {
                "schema": "mast-performance-input-v1",
                "documents": [
                    {
                        "docid": f"d{index}",
                        "text": f"private sample {index}",
                        "text_sha256": hashlib.sha256(
                            f"private sample {index}".encode()
                        ).hexdigest(),
                        "relevance": "positive" if index % 2 else "distractor",
                    }
                    for index in range(100)
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class FakeTokenizer:
        def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
            offsets = []
            start = None
            for index, char in enumerate(text + " "):
                if not char.isspace() and start is None:
                    start = index
                elif char.isspace() and start is not None:
                    offsets.append((start, index))
                    start = None
            return {"offset_mapping": offsets}

    class FakeEmbedding:
        dimension = 2
        model_revision = "a" * 40
        tokenizer_revision = "b" * 40

        def embed_passages(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 2), dtype=np.float32)

    class FakeReranker:
        model_revision = "e" * 40
        tokenizer_revision = "f" * 40

        def score_pairs(self, query: str, passages: tuple[object, ...]) -> np.ndarray:
            del query
            return np.ones(len(passages), dtype=np.float32)

    monkeypatch.setattr(cli_module, "_load_qwen_tokenizer", lambda: FakeTokenizer())
    monkeypatch.setattr(
        cli_module,
        "_load_performance_validation",
        lambda _config, _qids: (
            {
                f"d{index}": hashlib.sha256(
                    f"private sample {index}".encode()
                ).hexdigest()
                for index in range(100)
            },
            {
                "positive": {f"d{index}" for index in range(1, 100, 2)},
                "distractor": {f"d{index}" for index in range(0, 100, 2)},
            },
        ),
    )
    monkeypatch.setattr(
        cli_module,
        "load_embedding_model",
        lambda _model: FakeEmbedding(),
    )
    monkeypatch.setattr(
        cli_module.QwenReranker,
        "from_registry",
        classmethod(lambda cls, _model: FakeReranker()),
    )
    result = CliRunner().invoke(
        app,
        [
            "performance",
            "--config",
            str(config),
            "--sample-manifest",
            str(sample),
            "--model",
            "qwen3_8b",
            "--reranker",
            "qwen3_0_6b",
            "--container-digest",
            "sha256:" + "c" * 64,
        ],
    )
    assert result.exit_code == 0, result.stdout
    workload_paths = list(
        (private_root / "runs" / "workloads" / "performance_sample").glob(
            "*/workload-result.json"
        )
    )
    assert len(workload_paths) == 1
    payload = json.loads(workload_paths[0].read_text())
    assert payload["status"] == "completed"
    assert payload["metrics_sha256"]


def test_workload_rejects_nonfinite_metrics_and_missing_provenance(
    tmp_path: Path,
) -> None:
    config, private_root = _config(tmp_path)
    workload_dir = (
        private_root / "runs" / "workloads" / "performance_sample" / ("d" * 64)
    )
    workload_dir.mkdir(parents=True)
    metrics = workload_dir / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "schema": "mast-performance_sample-metrics-v1",
                "provenance": {
                    "config_sha256": "a" * 64,
                    "source_manifest_sha256": "b" * 64,
                    "qid_partition_sha256": "c" * 64,
                    "model_revision": "d" * 40,
                    "tokenizer_revision": "e" * 40,
                    "container_digest": "sha256:" + "f" * 64,
                    "upstream_manifest_ids": ["fixture"],
                    "index_sha256": "not-applicable",
                    "candidate_sha256": "not-applicable",
                },
                "result": {"elapsed_seconds": 1.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    payload = {
        "schema": "mast-stage-workload-v2",
        "stage": "performance_sample",
        "status": "completed",
        "metrics_artifact": "metrics.json",
        "metrics_sha256": hashlib.sha256(metrics.read_bytes()).hexdigest(),
        "provenance": json.loads(metrics.read_text())["provenance"],
        "work_seconds": float("nan"),
        "gpu_hours": 1.0,
        "cost_usd": 0.44,
    }
    workload_id = hashlib.sha256(canonical_json(payload)).hexdigest()
    workload_dir.rename(workload_dir.parent / workload_id)
    workload_dir = workload_dir.parent / workload_id
    payload["workload_id"] = workload_id
    (workload_dir / "workload-result.json").write_bytes(canonical_json(payload) + b"\n")
    with pytest.raises(ValueError, match="finite|provenance"):
        cli_module._load_completed_workload(
            private_root,
            "performance_sample",
            expected_provenance={
                "config_sha256": "a" * 64,
                "source_manifest_sha256": "b" * 64,
                "qid_partition_sha256": "c" * 64,
                "model_revision": "d" * 40,
                "tokenizer_revision": "e" * 40,
                "container_digest": "sha256:" + "f" * 64,
                "upstream_manifest_ids": [],
            },
        )


def test_workload_rejects_empty_or_unrelated_stage_results(tmp_path: Path) -> None:
    provenance = {
        "config_sha256": "a" * 64,
        "source_manifest_sha256": "b" * 64,
        "qid_partition_sha256": "c" * 64,
        "model_revision": "d" * 40,
        "tokenizer_revision": "e" * 40,
        "container_digest": "sha256:" + "f" * 64,
        "upstream_manifest_ids": ["fixture"],
        "index_sha256": "not-applicable",
        "candidate_sha256": "not-applicable",
        "sample_manifest_sha256": "1" * 64,
        "reranker_revision": "d" * 40,
        "chunk_grid": APPROVED_CHUNK_GRID,
    }
    with pytest.raises(ValueError, match="performance_sample result"):
        write_measured_workload(
            root=tmp_path,
            stage="performance_sample",
            provenance=provenance,
            metrics={
                "schema": "mast-performance_sample-metrics-v1",
                "provenance": provenance,
                "result": {"unrelated": True},
            },
            work_seconds=1.0,
            gpu_hours=1.0 / 3600,
            cost_usd=0.44 / 3600,
        )

    shard_provenance = {
        **provenance,
        "sample_manifest_sha256": None,
        "index_sha256": "not-applicable",
        "candidate_sha256": "not-applicable",
        "reranker_revision": "not-applicable",
    }
    shard_provenance.pop("sample_manifest_sha256")
    with pytest.raises(ValueError, match="index_sha256|candidate_sha256"):
        write_measured_workload(
            root=tmp_path,
            stage="shard_screen",
            provenance=shard_provenance,
            metrics={
                "schema": "mast-shard_screen-metrics-v1",
                "provenance": shard_provenance,
                "result": {"unrelated": True},
            },
            work_seconds=1.0,
            gpu_hours=1.0 / 3600,
            cost_usd=0.44 / 3600,
        )


def test_completed_workload_rejects_stale_sample_index_and_candidate_bindings(
    tmp_path: Path,
) -> None:
    common = {
        "config_sha256": "a" * 64,
        "source_manifest_sha256": "b" * 64,
        "qid_partition_sha256": "c" * 64,
        "model_revision": "d" * 40,
        "tokenizer_revision": "e" * 40,
        "container_digest": "sha256:" + "f" * 64,
        "upstream_manifest_ids": ["fixture"],
        "reranker_revision": "d" * 40,
        "chunk_grid": APPROVED_CHUNK_GRID,
    }
    sample_provenance = {
        **common,
        "index_sha256": "not-applicable",
        "candidate_sha256": "not-applicable",
        "sample_manifest_sha256": "1" * 64,
    }
    write_measured_workload(
        root=tmp_path,
        stage="performance_sample",
        provenance=sample_provenance,
        metrics={
            "schema": "mast-performance_sample-metrics-v1",
            "provenance": sample_provenance,
            "result": _valid_performance_result(),
        },
        work_seconds=1,
        gpu_hours=1 / 3600,
        cost_usd=0.44 / 3600,
    )
    with pytest.raises(ValueError, match="sample_manifest_sha256"):
        cli_module._load_completed_workload(
            tmp_path,
            "performance_sample",
            expected_provenance={"sample_manifest_sha256": "2" * 64},
        )

    shard_provenance = {
        **common,
        "index_sha256": "1" * 64,
        "candidate_sha256": "2" * 64,
        "reranker_revision": "not-applicable",
        "chunk_grid": APPROVED_CHUNK_GRID,
    }
    write_measured_workload(
        root=tmp_path,
        stage="shard_screen",
        provenance=shard_provenance,
        metrics={
            "schema": "mast-shard_screen-metrics-v1",
            "provenance": shard_provenance,
            "result": _valid_retrieval_result("shard_screen"),
        },
        work_seconds=1,
        gpu_hours=1 / 3600,
        cost_usd=0.44 / 3600,
    )
    with pytest.raises(ValueError, match="index_sha256"):
        cli_module._load_completed_workload(
            tmp_path,
            "shard_screen",
            expected_provenance={"index_sha256": "3" * 64},
        )
    with pytest.raises(ValueError, match="candidate_sha256"):
        cli_module._load_completed_workload(
            tmp_path,
            "shard_screen",
            expected_provenance={"candidate_sha256": "4" * 64},
        )


def test_performance_schema_rejects_zero_rates_invalid_grid_and_strata() -> None:
    zero_rate = _valid_performance_result()
    zero_rate["embedding"] = {
        **zero_rate["embedding"],  # type: ignore[misc]
        "tokens_per_second": 0.0,
    }
    with pytest.raises(ValueError, match="tokens_per_second|positive"):
        validate_workload_result("performance_sample", zero_rate)

    invalid_grid = _valid_performance_result()
    invalid_grid["chunk_configs"] = [
        {
            "tokens": 512,
            "overlap": 512,
            "passage_count": 100,
            "elapsed_seconds": 1.0,
        }
    ]
    with pytest.raises(ValueError, match="chunk|overlap|grid"):
        validate_workload_result("performance_sample", invalid_grid)

    inconsistent_strata = _valid_performance_result()
    inconsistent_strata["strata"] = {
        **inconsistent_strata["strata"],  # type: ignore[misc]
        "length": {"short": 100},
    }
    with pytest.raises(ValueError, match="strata|length"):
        validate_workload_result("performance_sample", inconsistent_strata)


@pytest.mark.parametrize("stage", ["shard_screen", "full_dev"])
def test_retrieval_schema_rejects_out_of_range_metrics_and_coverage(
    stage: str,
) -> None:
    bad_recall = _valid_retrieval_result(stage)
    bad_recall["metrics"] = {
        **bad_recall["metrics"],  # type: ignore[misc]
        "recall_at_100": 1.01,
    }
    with pytest.raises(ValueError, match="recall_at_100|range"):
        validate_workload_result(stage, bad_recall)

    bad_coverage = _valid_retrieval_result(stage)
    bad_coverage["coverage"] = {
        "query_rows": 30,
        "finite_metric_rows": 31,
        "fraction": -0.1,
    }
    with pytest.raises(ValueError, match="coverage"):
        validate_workload_result(stage, bad_coverage)

    unsupported_condition = _valid_retrieval_result(stage)
    unsupported_condition["query_conditions"] = ["bm25_native"]
    with pytest.raises(ValueError, match="condition"):
        validate_workload_result(stage, unsupported_condition)


def test_completed_full_dev_requires_nonzero_complete_condition_population() -> None:
    zero = _valid_retrieval_result("full_dev")
    zero["coverage"] = {
        "query_rows": 0,
        "finite_metric_rows": 0,
        "fraction": 0.0,
    }
    zero["condition_rows"] = {"native": 0, "mt_en": 0, "oracle_en": 0}
    with pytest.raises(ValueError, match="coverage|population|positive|complete"):
        validate_workload_result("full_dev", zero)

    validate_workload_result("full_dev", _valid_retrieval_result("full_dev"))


def test_run_stage_rejects_stale_canonical_sample_through_cli(tmp_path: Path) -> None:
    config, private_root = _config(tmp_path)
    _run_fixture(config)
    sources = private_root / "sources"
    sources.mkdir(parents=True)
    (sources / "source-manifest.json").write_text("{}\n", encoding="utf-8")
    _write_query_manifest(private_root)
    split = {
        "schema": "mast-qid-partition-v1",
        "seed": "mast-2026-pilot-v1",
        "development": list(range(30)),
        "holdout": list(range(30, 50)),
    }
    (private_root / "qid-partition.json").write_bytes(canonical_json(split) + b"\n")
    sample = sources / "performance-sample-input.json"
    sample.write_text('{"schema":"mast-performance-input-v1"}\n', encoding="utf-8")
    fixture_record = json.loads(
        (private_root / "runs" / "fixture-contract" / "stage-record.json").read_text()
    )
    provenance = {
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(
            (sources / "source-manifest.json").read_bytes()
        ).hexdigest(),
        "qid_partition_sha256": hashlib.sha256(
            (private_root / "qid-partition.json").read_bytes()
        ).hexdigest(),
        "model_revision": "a" * 40,
        "tokenizer_revision": "b" * 40,
        "reranker_revision": "d" * 40,
        "container_digest": "sha256:" + "c" * 64,
        "upstream_manifest_ids": [fixture_record["run_id"]],
        "index_sha256": "not-applicable",
        "candidate_sha256": "not-applicable",
        "sample_manifest_sha256": "f" * 64,
        "chunk_grid": APPROVED_CHUNK_GRID,
    }
    write_measured_workload(
        root=private_root,
        stage="performance_sample",
        provenance=provenance,
        metrics={
            "schema": "mast-performance_sample-metrics-v1",
            "provenance": provenance,
            "result": _valid_performance_result(),
        },
        work_seconds=1.0,
        gpu_hours=1.0 / 3600,
        cost_usd=0.44 / 3600,
    )

    result = CliRunner().invoke(
        app,
        [
            "run-stage",
            "--config",
            str(config),
            "--stage",
            "performance_sample",
            "--run-id",
            "stale-sample",
            "--model-revision",
            "a" * 40,
            "--tokenizer-revision",
            "b" * 40,
            "--reranker-revision",
            "d" * 40,
            "--container-digest",
            "sha256:" + "c" * 64,
        ],
    )
    assert result.exit_code != 0
    assert "sample_manifest_sha256" in str(result.exception)


@pytest.mark.parametrize(
    ("stale_key", "stale_value"),
    [("index_sha256", "1" * 64), ("candidate_sha256", "2" * 64)],
)
def test_run_stage_rejects_stale_index_and_candidates_through_cli(
    tmp_path: Path, stale_key: str, stale_value: str
) -> None:
    config, private_root = _config(tmp_path)
    _run_fixture(config)
    sources = private_root / "sources"
    sources.mkdir(parents=True)
    source_manifest = sources / "source-manifest.json"
    source_manifest.write_text("{}\n", encoding="utf-8")
    _write_query_manifest(private_root)
    split_path = private_root / "qid-partition.json"
    split_path.write_bytes(
        canonical_json(
            {
                "schema": "mast-qid-partition-v1",
                "seed": "mast-2026-pilot-v1",
                "development": list(range(30)),
                "holdout": list(range(30, 50)),
            }
        )
        + b"\n"
    )
    fixture_record = json.loads(
        (private_root / "runs" / "fixture-contract" / "stage-record.json").read_text()
    )
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    write_stage_record(
        private_root / "runs" / "performance-run" / "stage-record.json",
        stage="performance_sample",
        status="passed",
        config_sha256=config_hash,
        run_id="performance-run",
        development_qids=[str(qid) for qid in range(30)],
        holdout_qids=[str(qid) for qid in range(30, 50)],
        upstream_manifest_ids=[fixture_record["run_id"]],
    )
    index = private_root / "index" / "index.manifest.json"
    index.parent.mkdir(parents=True)
    index.write_text("{}\n", encoding="utf-8")
    candidates = private_root / "candidates" / "candidates.json"
    candidates.parent.mkdir(parents=True)
    candidates.write_text("[]\n", encoding="utf-8")
    provenance = {
        "config_sha256": config_hash,
        "source_manifest_sha256": hashlib.sha256(
            source_manifest.read_bytes()
        ).hexdigest(),
        "qid_partition_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "model_revision": "a" * 40,
        "tokenizer_revision": "b" * 40,
        "reranker_revision": "not-applicable",
        "container_digest": "sha256:" + "c" * 64,
        "upstream_manifest_ids": [fixture_record["run_id"], "performance-run"],
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "candidate_sha256": hashlib.sha256(candidates.read_bytes()).hexdigest(),
        "chunk_grid": APPROVED_CHUNK_GRID,
    }
    provenance[stale_key] = stale_value
    workload = write_measured_workload(
        root=private_root,
        stage="shard_screen",
        provenance=provenance,
        metrics={
            "schema": "mast-shard_screen-metrics-v1",
            "provenance": provenance,
            "result": _valid_retrieval_result("shard_screen"),
        },
        work_seconds=1.0,
        gpu_hours=1.0 / 3600,
        cost_usd=0.44 / 3600,
    )
    result = CliRunner().invoke(
        app,
        [
            "run-stage",
            "--config",
            str(config),
            "--stage",
            "shard_screen",
            "--run-id",
            f"stale-{stale_key}",
            "--workload-id",
            str(workload["workload_id"]),
            "--model-revision",
            "a" * 40,
            "--tokenizer-revision",
            "b" * 40,
            "--container-digest",
            "sha256:" + "c" * 64,
        ],
    )
    assert result.exit_code != 0
    assert stale_key in str(result.exception)


def test_final_holdout_executor_locks_before_reader_and_cleans_failed_retry(
    tmp_path: Path,
) -> None:
    root = tmp_path / "private"
    root.mkdir()
    reads = []

    stale_rows = root / "runs" / "final_holdout" / "rows.json"
    stale_rows.parent.mkdir(parents=True)
    stale_rows.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="created fresh"):
        execute_final_holdout(
            root=root,
            config_sha256="a" * 64,
            source_manifest_sha256="b" * 64,
            qid_partition_sha256="c" * 64,
            selected_config_id="config-1",
            selection_id="selection-1",
            selected_full_dev_run_id="full-dev-1",
            model_revision="d" * 40,
            tokenizer_revision="e" * 40,
            container_digest="sha256:" + "f" * 64,
            upstream_manifest_ids=("fixture-1", "full-dev-1"),
            index_sha256="1" * 64,
            candidate_sha256="2" * 64,
            reranker_revision="3" * 40,
            chunk_grid=APPROVED_CHUNK_GRID,
            read_and_execute=lambda: {},
        )
    assert not (root / "holdout.lock").exists()
    stale_rows.unlink()

    def reader() -> dict[str, object]:
        reads.append((root / "holdout.lock").is_file())
        raise RuntimeError("synthetic holdout workload failed")

    with pytest.raises(RuntimeError, match="synthetic holdout"):
        execute_final_holdout(
            root=root,
            config_sha256="a" * 64,
            source_manifest_sha256="b" * 64,
            qid_partition_sha256="c" * 64,
            selected_config_id="config-1",
            selection_id="selection-1",
            selected_full_dev_run_id="full-dev-1",
            model_revision="d" * 40,
            tokenizer_revision="e" * 40,
            container_digest="sha256:" + "f" * 64,
            upstream_manifest_ids=("fixture-1", "full-dev-1"),
            index_sha256="1" * 64,
            candidate_sha256="2" * 64,
            reranker_revision="3" * 40,
            chunk_grid=APPROVED_CHUNK_GRID,
            read_and_execute=reader,
        )
    assert reads == [True]
    assert not (root / "holdout.lock").exists()
    assert not list((root / "runs").glob("**/workload-result.json"))


def test_final_holdout_executor_finalizes_immutable_result_once(tmp_path: Path) -> None:
    root = tmp_path / "private"
    root.mkdir()
    provenance = {
        "config_sha256": "a" * 64,
        "source_manifest_sha256": "b" * 64,
        "qid_partition_sha256": "c" * 64,
        "selected_config_id": "config-1",
        "selection_id": "selection-1",
        "selected_full_dev_run_id": "full-dev-1",
        "model_revision": "d" * 40,
        "tokenizer_revision": "e" * 40,
        "container_digest": "sha256:" + "f" * 64,
        "upstream_manifest_ids": ["fixture-1", "full-dev-1"],
        "index_sha256": "1" * 64,
        "candidate_sha256": "2" * 64,
        "reranker_revision": "3" * 40,
        "chunk_grid": APPROVED_CHUNK_GRID,
    }

    def reader() -> dict[str, object]:
        rows = root / "runs" / "final_holdout" / "rows.json"
        rows.parent.mkdir(parents=True, exist_ok=True)
        rows.write_text('[{"qid":"30","metric":0.5}]\n', encoding="utf-8")
        return {
            "schema": "mast-final_holdout-metrics-v1",
            "provenance": provenance,
            "work_seconds": 2.0,
            "gpu_hours": 2.0 / 3600.0,
            "cost_usd": 2.0 / 3600.0 * 0.44,
            "metrics": {
                "schema": "mast-final_holdout-result-v1",
                "query_conditions": ["native", "mt_en", "oracle_en"],
                "condition_rows": {"native": 1, "mt_en": 1, "oracle_en": 1},
                "coverage": {
                    "query_rows": 3,
                    "finite_metric_rows": 3,
                    "fraction": 1.0,
                },
                "recall_at_10": 0.5,
                "recall_at_50": 0.5,
                "recall_at_100": 0.5,
                "ndcg_at_10": 0.5,
            },
        }

    result = execute_final_holdout(
        root=root,
        config_sha256=provenance["config_sha256"],
        source_manifest_sha256=provenance["source_manifest_sha256"],
        qid_partition_sha256=provenance["qid_partition_sha256"],
        selected_config_id=provenance["selected_config_id"],
        selection_id=provenance["selection_id"],
        selected_full_dev_run_id=provenance["selected_full_dev_run_id"],
        model_revision=provenance["model_revision"],
        tokenizer_revision=provenance["tokenizer_revision"],
        container_digest=provenance["container_digest"],
        upstream_manifest_ids=provenance["upstream_manifest_ids"],
        index_sha256=provenance["index_sha256"],
        candidate_sha256=provenance["candidate_sha256"],
        reranker_revision=provenance["reranker_revision"],
        chunk_grid=APPROVED_CHUNK_GRID,
        read_and_execute=reader,
    )
    assert result["workload_id"]
    assert (root / "holdout.lock").is_file()
    assert Path(result["pending_path"]).is_file()
    assert not (root / "reports" / "final_holdout" / "holdout-result.json").exists()
    with pytest.raises(FileExistsError):
        execute_final_holdout(
            root=root,
            config_sha256=provenance["config_sha256"],
            source_manifest_sha256=provenance["source_manifest_sha256"],
            qid_partition_sha256=provenance["qid_partition_sha256"],
            selected_config_id=provenance["selected_config_id"],
            selection_id=provenance["selection_id"],
            selected_full_dev_run_id=provenance["selected_full_dev_run_id"],
            model_revision=provenance["model_revision"],
            tokenizer_revision=provenance["tokenizer_revision"],
            container_digest=provenance["container_digest"],
            upstream_manifest_ids=provenance["upstream_manifest_ids"],
            index_sha256=provenance["index_sha256"],
            candidate_sha256=provenance["candidate_sha256"],
            reranker_revision=provenance["reranker_revision"],
            chunk_grid=APPROVED_CHUNK_GRID,
            read_and_execute=reader,
        )


def test_final_holdout_run_stage_then_report_publishes_marker_once(
    tmp_path: Path,
) -> None:
    config, private_root = _config(tmp_path)
    config.write_text(
        config.read_text()
        .replace('stage = "shard_screen"', 'stage = "final_holdout"')
        .replace("allow_holdout = false", "allow_holdout = true"),
        encoding="utf-8",
    )
    _run_fixture(config)
    (private_root / "sources").mkdir(parents=True)
    (private_root / "sources" / "source-manifest.json").write_text("{}\n")
    (private_root / "index").mkdir(parents=True)
    (private_root / "index" / "index.manifest.json").write_text("{}\n")
    (private_root / "candidates").mkdir(parents=True)
    (private_root / "candidates" / "candidates.json").write_text("[]\n")
    _write_query_manifest(private_root)
    split = {
        "schema": "mast-qid-partition-v1",
        "seed": "mast-2026-pilot-v1",
        "development": list(range(30)),
        "holdout": list(range(30, 50)),
    }
    (private_root / "qid-partition.json").write_bytes(canonical_json(split) + b"\n")
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    qids = [str(qid) for qid in range(30)], [str(qid) for qid in range(30, 50)]
    stage_records = []
    fixture_record = json.loads(
        (private_root / "runs" / "fixture-contract" / "stage-record.json").read_text()
    )
    upstream: tuple[str, ...] = (str(fixture_record["run_id"]),)
    for stage, run_id in (
        ("performance_sample", "performance-run"),
        ("shard_screen", "shard-run"),
        ("full_dev", "full-dev-run"),
    ):
        record = write_stage_record(
            private_root / "runs" / run_id / "stage-record.json",
            stage=stage,
            status="passed",
            config_sha256=config_hash,
            run_id=run_id,
            development_qids=qids[0],
            holdout_qids=qids[1],
            upstream_manifest_ids=upstream,
        )
        del record
        parsed = json.loads(
            (private_root / "runs" / run_id / "stage-record.json").read_text()
        )
        stage_records.append(parsed)
        upstream = (*upstream, run_id)
    selection = write_selection_artifact(
        private_root / "selection.json",
        [
            {
                "run_id": "full-dev-run",
                "config_id": "config-a",
                "condition": "native",
                "recall": 0.8,
                "cost_usd": 1.0,
                "latency_ms": 10.0,
            }
        ],
        config_sha256=config_hash,
        stage_records=[
            json.loads(
                (
                    private_root / "runs" / "fixture-contract" / "stage-record.json"
                ).read_text()
            ),
            *stage_records,
        ],
    )
    source_hash = hashlib.sha256(
        (private_root / "sources" / "source-manifest.json").read_bytes()
    ).hexdigest()
    partition_hash = hashlib.sha256(
        (private_root / "qid-partition.json").read_bytes()
    ).hexdigest()
    producer = private_root / "producer.py"
    producer.write_text(
        """import json, os
from pathlib import Path
root = Path(os.environ['MAST_HOLDOUT_ROOT'])
rows = root / 'runs' / 'final_holdout' / 'rows.json'
rows.parent.mkdir(parents=True, exist_ok=True)
languages = [
    'ar', 'bn', 'cy', 'de', 'es', 'fi', 'fr', 'gu', 'hi', 'kn',
    'ml', 'or', 'pa', 'ru', 'sw', 'ta', 'te', 'th', 'ur', 'zh'
]
row_metrics = {
    'metric': 0.5, 'recall_at_10': 0.5, 'recall_at_50': 0.5,
    'recall_at_100': 0.5, 'ndcg_at_10': 0.5,
}
payload_rows = []
for qid in range(30, 50):
    for language in languages:
        payload_rows.append({
            'qid': str(qid), 'language': language, 'condition': 'native',
            **row_metrics,
        })
        payload_rows.append({
            'qid': str(qid), 'language': language, 'condition': 'mt_en',
            **row_metrics,
        })
    payload_rows.append({
        'qid': str(qid), 'language': 'en', 'condition': 'oracle_en',
        **row_metrics,
    })
rows.write_text(json.dumps(payload_rows))
claimed_rows = int(os.environ['MAST_TEST_CLAIMED_ROWS'])
condition_rows = (
    {'native': 400, 'mt_en': 400, 'oracle_en': 20}
    if claimed_rows == 820
    else {'native': max(claimed_rows - 420, 1),
          'mt_en': 400, 'oracle_en': 20}
)
provenance = {
    'config_sha256': os.environ['MAST_HOLDOUT_CONFIG_SHA256'],
    'source_manifest_sha256': os.environ['MAST_HOLDOUT_SOURCE_SHA256'],
    'qid_partition_sha256': os.environ['MAST_HOLDOUT_QID_SHA256'],
    'selected_config_id': os.environ['MAST_HOLDOUT_CONFIG_ID'],
    'selection_id': os.environ['MAST_HOLDOUT_SELECTION_ID'],
    'selected_full_dev_run_id': os.environ['MAST_HOLDOUT_FULL_DEV_RUN_ID'],
    'model_revision': os.environ['MAST_HOLDOUT_MODEL_REVISION'],
    'tokenizer_revision': os.environ['MAST_HOLDOUT_TOKENIZER_REVISION'],
    'container_digest': os.environ['MAST_HOLDOUT_CONTAINER_DIGEST'],
    'upstream_manifest_ids': json.loads(os.environ['MAST_HOLDOUT_UPSTREAM_IDS']),
    'index_sha256': os.environ['MAST_HOLDOUT_INDEX_SHA256'],
    'candidate_sha256': os.environ['MAST_HOLDOUT_CANDIDATE_SHA256'],
    'reranker_revision': os.environ['MAST_HOLDOUT_RERANKER_REVISION'],
    'chunk_grid': [[512, 64], [1024, 128], [2048, 256], [4096, 512]],
}
print(json.dumps({'schema': 'mast-final_holdout-metrics-v1', 'provenance': provenance,
                  'work_seconds': 1.0, 'gpu_hours': 1/3600, 'cost_usd': 0.44/3600,
                  'metrics': {'schema': 'mast-final_holdout-result-v1',
                              'query_conditions': ['native', 'mt_en', 'oracle_en'],
                              'condition_rows': condition_rows,
                              'coverage': {
                                  'query_rows': claimed_rows,
                                  'finite_metric_rows': claimed_rows,
                                  'fraction': 1.0 if claimed_rows else 0.0
                              },
                              'recall_at_10': 0.5, 'recall_at_50': 0.5,
                              'recall_at_100': 0.5,
                              'ndcg_at_10': 0.5}}))
""",
        encoding="utf-8",
    )
    model_revision = "a" * 40
    tokenizer_revision = "b" * 40
    reranker_revision = "d" * 40
    container_digest = "sha256:" + "c" * 64
    command = "python producer.py"
    args = [
        "run-stage",
        "--config",
        str(config),
        "--stage",
        "final_holdout",
        "--run-id",
        "final-run",
        "--selection-artifact",
        str(selection),
        "--model-revision",
        model_revision,
        "--tokenizer-revision",
        tokenizer_revision,
        "--reranker-revision",
        reranker_revision,
        "--container-digest",
        container_digest,
        "--holdout-command",
        command,
    ]
    # The producer receives dynamic provenance through the environment set by
    # run-stage; the command itself remains a real subprocess boundary.
    monkeypatch = pytest.MonkeyPatch()
    original_run = cli_module.subprocess.run
    producer_claim = {"rows": "0"}

    def run_with_provenance(*run_args: object, **run_kwargs: object) -> object:
        env = dict(run_kwargs.get("env", {}))
        env.update(
            {
                "MAST_HOLDOUT_CONFIG_SHA256": config_hash,
                "MAST_HOLDOUT_SOURCE_SHA256": source_hash,
                "MAST_HOLDOUT_QID_SHA256": partition_hash,
                "MAST_HOLDOUT_CONFIG_ID": "config-a",
                "MAST_HOLDOUT_FULL_DEV_RUN_ID": "full-dev-run",
                "MAST_HOLDOUT_MODEL_REVISION": model_revision,
                "MAST_HOLDOUT_TOKENIZER_REVISION": tokenizer_revision,
                "MAST_HOLDOUT_RERANKER_REVISION": reranker_revision,
                "MAST_HOLDOUT_CONTAINER_DIGEST": container_digest,
                "MAST_HOLDOUT_INDEX_SHA256": hashlib.sha256(
                    (private_root / "index" / "index.manifest.json").read_bytes()
                ).hexdigest(),
                "MAST_HOLDOUT_CANDIDATE_SHA256": hashlib.sha256(
                    (private_root / "candidates" / "candidates.json").read_bytes()
                ).hexdigest(),
                "MAST_HOLDOUT_UPSTREAM_IDS": json.dumps(
                    sorted(
                        [
                            fixture_record["run_id"],
                            *(record["run_id"] for record in stage_records),
                        ]
                    )
                ),
                "MAST_TEST_CLAIMED_ROWS": producer_claim["rows"],
            }
        )
        run_kwargs["env"] = env
        return original_run(*run_args, **run_kwargs)

    monkeypatch.setattr(cli_module.subprocess, "run", run_with_provenance)
    try:
        zero_claim = CliRunner().invoke(app, args)
        assert zero_claim.exit_code != 0
        assert "population" in str(zero_claim.exception).casefold()
        assert not (
            private_root / "reports" / "final_holdout" / "holdout-result.json"
        ).exists()

        producer_claim["rows"] = "819"
        different_claim = CliRunner().invoke(app, args)
        assert different_claim.exit_code != 0
        assert "population" in str(different_claim.exception).casefold()
        assert not (
            private_root / "reports" / "final_holdout" / "holdout-result.json"
        ).exists()

        producer_claim["rows"] = "820"
        run_result = CliRunner().invoke(app, args)
        assert run_result.exit_code == 0, run_result.stdout
        marker = private_root / "reports" / "final_holdout" / "holdout-result.json"
        assert not marker.exists()
        bound_rows = private_root / "runs" / "final_holdout" / "rows.json"
        original_rows = bound_rows.read_bytes()
        binding_path = (
            private_root / "reports" / "final_holdout" / "holdout-stage-binding.json"
        )
        binding = json.loads(binding_path.read_text(encoding="utf-8"))
        assert binding["producer_rows"] == "runs/final_holdout/rows.json"
        assert (
            binding["producer_rows_sha256"] == hashlib.sha256(original_rows).hexdigest()
        )

        alternate_rows = private_root / "runs" / "final_holdout" / "alternate.json"
        alternate_rows.write_bytes(original_rows)
        substituted = CliRunner().invoke(
            app,
            [
                "report",
                "--config",
                str(config),
                "--stage",
                "final_holdout",
                "--rows",
                str(alternate_rows),
                "--selection-artifact",
                str(selection),
            ],
        )
        assert substituted.exit_code != 0
        assert "producer rows" in str(substituted.exception).casefold()
        assert not marker.exists()

        bound_rows.write_text("[]\n", encoding="utf-8")
        mutated = CliRunner().invoke(
            app,
            [
                "report",
                "--config",
                str(config),
                "--stage",
                "final_holdout",
                "--selection-artifact",
                str(selection),
            ],
        )
        assert mutated.exit_code != 0
        assert "producer rows" in str(mutated.exception).casefold()
        assert not marker.exists()
        bound_rows.write_bytes(original_rows)

        report_result = CliRunner().invoke(
            app,
            [
                "report",
                "--config",
                str(config),
                "--stage",
                "final_holdout",
                "--selection-artifact",
                str(selection),
            ],
        )
        assert report_result.exit_code == 0, report_result.stdout
        assert marker.exists()
        final_marker = json.loads(marker.read_text(encoding="utf-8"))
        assert (
            final_marker["artifacts"]["holdout_stage_binding"]
            == hashlib.sha256(binding_path.read_bytes()).hexdigest()
        )
        assert (
            final_marker["artifacts"]["producer_rows"]
            == hashlib.sha256(original_rows).hexdigest()
        )
        second_report = CliRunner().invoke(
            app,
            [
                "report",
                "--config",
                str(config),
                "--stage",
                "final_holdout",
                "--selection-artifact",
                str(selection),
            ],
        )
        assert second_report.exit_code != 0
        assert "finalized" in str(second_report.exception).casefold()
    finally:
        monkeypatch.undo()
