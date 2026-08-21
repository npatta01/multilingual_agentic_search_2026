from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


def _script() -> ModuleType:
    path = Path("scripts/run_shard_regression.py")
    spec = importlib.util.spec_from_file_location("run_shard_regression", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_headline_metric_gate_uses_native_regression_tolerance() -> None:
    module = _script()
    baseline = {
        "by_condition": {
            "native": {
                "evidence_ndcg_at_10": 0.30,
                "evidence_recall_at_100": 0.64,
                "gold_ndcg_at_10": 0.26,
                "gold_recall_at_100": 0.74,
            }
        }
    }
    current = {
        "by_condition": {
            "native": {
                "evidence_ndcg_at_10": 0.304,
                "evidence_recall_at_100": 0.636,
                "gold_ndcg_at_10": 0.262,
                "gold_recall_at_100": 0.735,
            }
        }
    }

    accepted = module.compare_headline_metrics(current, baseline, tolerance=0.005)
    rejected = module.compare_headline_metrics(
        {
            "by_condition": {
                "native": {
                    **current["by_condition"]["native"],
                    "gold_recall_at_100": 0.734,
                }
            }
        },
        baseline,
        tolerance=0.005,
    )

    assert accepted["passed"] is True
    assert accepted["maximum_absolute_delta"] == 0.005
    assert rejected["passed"] is False


def test_top10_overlap_aligns_rows_by_qid_and_reports_deviations() -> None:
    module = _script()

    def row(qid: str, docids: list[str]) -> dict[str, object]:
        return {"qid": qid, "documents": [{"docid": docid} for docid in docids]}

    baseline = [
        row("q1", [f"d{i}" for i in range(10)]),
        row("q2", [f"x{i}" for i in range(10)]),
    ]
    current = [
        row("q2", [*[f"x{i}" for i in range(9)], "different"]),
        row("q1", [f"d{i}" for i in reversed(range(10))]),
    ]

    result = module.compare_top10_overlap(current, baseline, threshold=0.95)

    assert result == {
        "passed": False,
        "mean_passed": True,
        "mean_overlap": 0.95,
        "minimum_overlap": 0.9,
        "rows_below_threshold": ["q2"],
        "threshold": 0.95,
    }


def test_top10_deviation_investigation_accepts_only_near_boundary_swaps() -> None:
    module = _script()

    def row(qid: str, prefix: str, swapped: bool) -> dict[str, object]:
        documents = [
            {"docid": f"{prefix}{index}", "score": 1.0 - index * 0.01}
            for index in range(12)
        ]
        documents[9]["score"] = 0.5004
        documents[10]["score"] = 0.5
        documents[11]["score"] = 0.4999
        if swapped:
            documents[9], documents[10] = (
                {"docid": f"{prefix}10", "score": 0.5002},
                {"docid": f"{prefix}9", "score": 0.5},
            )
        return {"qid": qid, "documents": documents}

    baseline = [row("q1", "d", False)]
    current = [row("q1", "d", True)]

    accepted = module.investigate_top10_deviations(
        current,
        baseline,
        threshold=0.95,
        maximum_boundary_margin=0.001,
    )
    current[0]["documents"][9]["score"] = 0.51
    rejected = module.investigate_top10_deviations(
        current,
        baseline,
        threshold=0.95,
        maximum_boundary_margin=0.001,
    )

    assert accepted["passed"] is True
    assert accepted["investigated_rows"] == 1
    assert accepted["maximum_entering_baseline_rank"] == 11
    assert accepted["maximum_leaving_current_rank"] == 11
    assert rejected["passed"] is False


def test_top10_deviation_investigation_rejects_non_boundary_swap() -> None:
    module = _script()
    baseline_documents = [
        {"docid": f"d{index}", "score": 1.0 - index * 0.01}
        for index in range(20)
    ]
    current_documents = [
        *baseline_documents[1:10],
        {"docid": "d19", "score": 0.9001},
        {"docid": "d10", "score": 0.9},
        *baseline_documents[11:19],
        {"docid": "d0", "score": 0.7},
    ]

    result = module.investigate_top10_deviations(
        [{"qid": "q1", "documents": current_documents}],
        [{"qid": "q1", "documents": baseline_documents}],
        threshold=0.95,
        maximum_boundary_margin=0.001,
    )

    assert result["passed"] is False


def test_pinned_control_file_rejects_changed_bytes(tmp_path: Path) -> None:
    module = _script()
    path = tmp_path / "control.json"
    path.write_bytes(b"control")
    expected = hashlib.sha256(b"control").hexdigest()

    assert module.validate_pinned_file(path, expected, "control") == expected

    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="control checksum"):
        module.validate_pinned_file(path, expected, "control")


def test_qrel_controls_are_pinned_by_exact_bytes(tmp_path: Path) -> None:
    module = _script()
    qrels = tmp_path / "qrels"
    qrels.mkdir()
    evidence = qrels / "qrel_evidence.txt"
    gold = qrels / "qrel_golds.txt"
    evidence.write_bytes(b"evidence")
    gold.write_bytes(b"gold")

    result = module.validate_qrel_controls(
        tmp_path,
        expected_evidence_sha256=hashlib.sha256(b"evidence").hexdigest(),
        expected_gold_sha256=hashlib.sha256(b"gold").hexdigest(),
    )

    assert result["evidence_qrels_sha256"] == hashlib.sha256(b"evidence").hexdigest()
    gold.write_bytes(b"changed")
    with pytest.raises(ValueError, match="gold qrels checksum"):
        module.validate_qrel_controls(
            tmp_path,
            expected_evidence_sha256=hashlib.sha256(b"evidence").hexdigest(),
            expected_gold_sha256=hashlib.sha256(b"gold").hexdigest(),
        )


def test_query_adapter_provenance_is_frozen() -> None:
    module = _script()
    adapter = SimpleNamespace(
        model_id="Qwen/Qwen3-Embedding-8B",
        model_revision=module.EXPECTED_MODEL_REVISION,
        tokenizer_revision=module.EXPECTED_MODEL_REVISION,
        query_instruction=(
            "Given a web search query, retrieve relevant passages that answer the query"
        ),
        query_template="Instruct: {instruction}\nQuery:{text}",
        document_prefix="",
        pooling="model_card",
        normalize=True,
        inference_dtype="float16",
        batch_size=4,
        _max_input_tokens=40960,
        _dimension=4096,
    )

    result = module.validate_query_adapter(adapter)

    assert result["verified"] is True
    adapter.query_template = "changed"
    with pytest.raises(ValueError, match="query adapter provenance"):
        module.validate_query_adapter(adapter)


def test_baseline_metrics_must_match_frozen_reference() -> None:
    module = _script()
    metrics = {
        "by_condition": {
            "native": {
                **module.EXPECTED_NATIVE_METRICS,
                "query_count": 600,
            }
        }
    }

    module.validate_baseline_metrics(metrics)
    metrics["by_condition"]["native"]["gold_recall_at_100"] += 0.000001

    with pytest.raises(ValueError, match="frozen reference"):
        module.validate_baseline_metrics(metrics)


def test_cache_proof_requires_cli_hit_and_remote_completion(tmp_path: Path) -> None:
    module = _script()
    embed_log = tmp_path / "embed.log"
    embed_log.write_text(
        "embedded shard=0000 tokens=2048 rows=63228 batches=2 cache=hit "
        "manifest=/private/embedding-manifest.json\n",
        encoding="utf-8",
    )
    root = f"prefix/{module.EXPECTED_CACHE_IDENTITY}"
    cache_list = tmp_path / "cache.json"
    cache_list.write_text(
        json.dumps(
            [
                {"path": f"{root}/batches/{'a' * 64}.npy"},
                {"path": f"{root}/batches/{'b' * 64}.npy"},
                {"path": f"{root}/checkpoints/{'c' * 64}.mpk"},
                {"path": f"{root}/complete.mpk"},
            ]
        ),
        encoding="utf-8",
    )

    proof = module.validate_cache_proof(
        embed_log,
        cache_list,
        cache_identity=module.EXPECTED_CACHE_IDENTITY,
        expected_batch_count=2,
    )

    assert proof["passed"] is True
    embed_log.write_text("cache=miss\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cache hit"):
        module.validate_cache_proof(
            embed_log,
            cache_list,
            cache_identity=module.EXPECTED_CACHE_IDENTITY,
            expected_batch_count=2,
        )


def test_canonical_manifest_provenance_is_frozen() -> None:
    module = _script()
    manifest = SimpleNamespace(
        schema="mast-embedding-manifest-v2",
        model_id="Qwen/Qwen3-Embedding-8B",
        model_revision="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        tokenizer_revision="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
        config_hash="5e117b6aa5df00002ca6509165b5b0219c8938d1bd3c68ec26568ab7bf9d4ff3",
        passage_manifest_hash=module.EXPECTED_PASSAGE_HASH,
        inference_dtype="float16",
        model_batch_size=4,
        dimension=4096,
        dtype="float32",
        total_rows=63228,
        batch_size=256,
        complete=True,
    )

    module.validate_canonical_manifest(
        manifest, module.EXPECTED_CURRENT_MANIFEST_SHA256
    )
    manifest.model_id = "different/model"

    with pytest.raises(ValueError, match="canonical provenance"):
        module.validate_canonical_manifest(
            manifest, module.EXPECTED_CURRENT_MANIFEST_SHA256
        )


def test_candidate_contract_checks_query_and_passage_identity() -> None:
    module = _script()

    def row(second_passage: str) -> dict[str, object]:
        return {
            "qid": "q1",
            "source_qid": "1",
            "language": "de",
            "condition": "native",
            "text_sha256": "a" * 64,
            "documents": [
                {
                    "docid": "d1",
                    "score": 1.0,
                    "passages": [
                        {"passage_id": "p1", "score": 1.0},
                        {"passage_id": second_passage, "score": 0.9},
                    ],
                }
            ],
        }

    baseline = [row("p2")]
    accepted = module.compare_candidate_contract(
        [row("p2")],
        baseline,
        candidate_depth=1,
        maximum_passages=2,
        minimum_passage_jaccard=0.95,
    )
    rejected = module.compare_candidate_contract(
        [row("different")],
        baseline,
        candidate_depth=1,
        maximum_passages=2,
        minimum_passage_jaccard=0.95,
    )

    assert accepted["passed"] is True
    assert accepted["query_metadata_match"] is True
    assert rejected["passed"] is False
    assert rejected["passage_id_jaccard"] < 0.95


def test_vector_sample_indexes_are_frozen_and_without_replacement() -> None:
    module = _script()

    assert module.deterministic_sample_indexes(
        10, 3, "mast-issue8-vector-sample-v1"
    ) == (3, 9, 0)


def test_regression_runner_preflight_exercises_gate_contract() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/run_shard_regression.py", "--preflight"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "cache_proof_required": True,
        "headline_metric_tolerance": 0.005,
        "maximum_top10_boundary_margin": 0.001,
        "maximum_top10_boundary_rank": 12,
        "minimum_passage_jaccard": 0.95,
        "passages_per_document": 2,
        "sample_seed": "mast-issue8-vector-sample-v1",
        "status": "ok",
        "top10_overlap_threshold": 0.95,
    }


def _vector_artifact(root: Path, vectors: np.ndarray) -> Path:
    root.mkdir()
    batches = []
    for batch_index, row_start in enumerate(range(0, len(vectors), 2)):
        path = root / f"batch-{batch_index:06d}.npy"
        values = vectors[row_start : row_start + 2]
        np.save(path, values, allow_pickle=False)
        batches.append(
            {
                "batch_index": batch_index,
                "row_start": row_start,
                "row_end": row_start + len(values),
                "path": path.name,
                "shape": list(values.shape),
                "dtype": str(values.dtype),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = root / "embedding-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "total_rows": len(vectors),
                "dimension": vectors.shape[1],
                "dtype": str(vectors.dtype),
                "batches": batches,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_vector_sample_comparison_checks_tolerance_and_all_checksums(
    tmp_path: Path,
) -> None:
    module = _script()
    vectors = np.asarray(
        [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [0.8, 0.6]],
        dtype=np.float32,
    )
    current = _vector_artifact(tmp_path / "current", vectors)
    legacy = _vector_artifact(tmp_path / "legacy", vectors.copy())

    result = module.compare_vector_samples(
        current,
        legacy,
        indexes=(0, 3),
        minimum_cosine=0.9999,
        maximum_absolute_delta=0.001,
    )

    assert result == {
        "passed": True,
        "sample_count": 2,
        "minimum_cosine": 1.0,
        "maximum_absolute_delta": 0.0,
        "required_minimum_cosine": 0.9999,
        "allowed_maximum_absolute_delta": 0.001,
    }

    (tmp_path / "legacy" / "batch-000001.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        module.compare_vector_samples(
            current,
            legacy,
            indexes=(0,),
            minimum_cosine=0.9999,
            maximum_absolute_delta=0.001,
        )


def test_vector_sample_comparison_accepts_float16_legacy_norm_drift(
    tmp_path: Path,
) -> None:
    module = _script()
    current_vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    legacy_vectors = np.asarray([[1.0005, 0.0], [0.0, 0.9995]], dtype=np.float32)
    current = _vector_artifact(tmp_path / "current", current_vectors)
    legacy = _vector_artifact(tmp_path / "legacy", legacy_vectors)

    result = module.compare_vector_samples(
        current,
        legacy,
        indexes=(0, 1),
        minimum_cosine=0.9999,
        maximum_absolute_delta=0.001,
    )

    assert result["passed"] is True
    assert result["minimum_cosine"] == 1.0
    assert result["maximum_absolute_delta"] <= 0.001
