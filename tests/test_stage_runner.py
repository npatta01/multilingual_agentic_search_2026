from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import mast_retrieval.cli as cli_module
from mast_retrieval.cli import app
from mast_retrieval.manifest import canonical_json
from mast_retrieval.workloads import execute_final_holdout, write_measured_workload


def _config(tmp_path: Path) -> tuple[Path, Path]:
    private_root = tmp_path / "private"
    config = tmp_path / "pilot.toml"
    config.write_text(
        "\n".join(
            (
                'stage = "shard_screen"',
                'allow_holdout = false',
                f'artifact_root = "{private_root}"',
                'split_seed = "seed"',
                'retrieved_unique_docs = 200',
                'rerank_unique_docs = 100',
                'passages_per_document = 2',
                'chunks = [[512, 64], [1024, 128], [2048, 256], [4096, 512]]',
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
        "ar", "bn", "cy", "de", "en", "es", "fi", "fr", "gu", "hi",
        "kn", "ml", "or", "pa", "ru", "sw", "ta", "te", "th", "ur", "zh",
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


def test_non_fixture_stage_requires_completed_workload_artifact(tmp_path: Path) -> None:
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
    corpus_hashes = {
        item["docid"]: item["text_sha256"] for item in documents
    }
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
    }
    write_measured_workload(
        root=private_root,
        stage="performance_sample",
        provenance=provenance,
        metrics={
            "schema": "mast-performance_sample-metrics-v1",
            "provenance": provenance,
            "result": {"elapsed_seconds": 2.0, "sample_size": 100},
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
        private_root
        / "runs"
        / "workloads"
        / "performance_sample"
        / ("d" * 64)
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
    (workload_dir / "workload-result.json").write_bytes(
        canonical_json(payload) + b"\n"
    )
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


def test_final_holdout_executor_locks_before_reader_and_cleans_failed_retry(
    tmp_path: Path,
) -> None:
    root = tmp_path / "private"
    root.mkdir()
    reads = []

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
        "index_sha256": "not-applicable",
        "candidate_sha256": "not-applicable",
    }

    def reader() -> dict[str, object]:
        return {
            "schema": "mast-final_holdout-metrics-v1",
            "provenance": provenance,
            "work_seconds": 2.0,
            "gpu_hours": 2.0 / 3600.0,
            "cost_usd": 2.0 / 3600.0 * 0.44,
            "metrics": {"recall": 0.5},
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
        read_and_execute=reader,
    )
    assert result["workload_id"]
    assert (root / "holdout.lock").is_file()
    assert Path(result["result_path"]).is_file()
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
            read_and_execute=reader,
        )
