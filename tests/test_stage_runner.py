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


def test_non_fixture_stage_requires_completed_workload_artifact(tmp_path: Path) -> None:
    config, private_root = _config(tmp_path)
    _run_fixture(config)
    (private_root / "sources").mkdir(parents=True)
    (private_root / "sources" / "source-manifest.json").write_text("{}\n")
    split = {"development": [1], "holdout": [2]}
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


def test_non_fixture_stage_records_completed_workload_and_real_cost(
    tmp_path: Path,
) -> None:
    config, private_root = _config(tmp_path)
    _run_fixture(config)
    (private_root / "sources").mkdir(parents=True)
    source_manifest = private_root / "sources" / "source-manifest.json"
    source_manifest.write_text("{}\n", encoding="utf-8")
    split = {"development": [1], "holdout": [2]}
    split_path = private_root / "qid-partition.json"
    split_path.write_bytes(canonical_json(split) + b"\n")
    metrics = private_root / "metrics.json"
    metrics.write_text('{"finite":true}\n', encoding="utf-8")
    workload = private_root / "runs" / "workloads" / "performance_sample"
    workload.mkdir(parents=True)
    workload_payload = {
        "schema": "mast-stage-workload-v1",
        "stage": "performance_sample",
        "status": "completed",
        "metrics_artifact": str(metrics),
        "metrics_sha256": hashlib.sha256(metrics.read_bytes()).hexdigest(),
        "work_seconds": 2.0,
        "gpu_hours": 2.0 / 3600.0,
        "cost_usd": 2.0 / 3600.0 * 0.44,
    }
    (workload / "workload-result.json").write_bytes(
        canonical_json(workload_payload) + b"\n"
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
    split = {"development": [1], "holdout": [2]}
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
    workload_path = (
        private_root
        / "runs"
        / "workloads"
        / "performance_sample"
        / "workload-result.json"
    )
    payload = json.loads(workload_path.read_text())
    assert payload["status"] == "completed"
    assert payload["metrics_sha256"]
