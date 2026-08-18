from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def _load_audit_module() -> Any:
    path = Path(__file__).parents[1] / "scripts" / "query_similarity_audit.py"
    spec = importlib.util.spec_from_file_location("query_similarity_audit", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_vectors_ranks_the_matching_english_query_without_plaintext() -> None:
    audit = _load_audit_module()
    query_rows = {
        "en": {"1": "ENGLISH SECRET ONE", "2": "ENGLISH SECRET TWO"},
        "fr": {"1": "FRENCH SECRET ONE", "2": "FRENCH SECRET TWO"},
    }
    ordered_keys = [("en", "1"), ("en", "2"), ("fr", "1"), ("fr", "2")]
    vectors = np.asarray(
        [[1.0, 0.0], [0.0, 1.0], [0.8, 0.6], [0.1, 0.99498744]],
        dtype=np.float32,
    )

    result = audit.evaluate_vectors(
        query_rows,
        ordered_keys=ordered_keys,
        vectors=vectors,
        model_name="candidate",
        metadata={"revision": "a" * 40},
    )

    assert result["overall"] == {
        "pairs": 2,
        "top1_rate": 1.0,
        "top5_rate": 1.0,
        "mean_reciprocal_rank": 1.0,
        "median_similarity": pytest.approx(0.8974935, abs=1e-6),
        "p05_similarity": pytest.approx(0.80974935, abs=1e-6),
        "median_margin": pytest.approx(0.5474935, abs=1e-6),
    }
    serialized = json.dumps(result)
    assert "SECRET" not in serialized


def test_evaluate_vectors_rejects_embeddings_that_are_not_normalized() -> None:
    audit = _load_audit_module()
    with pytest.raises(ValueError, match="unit-normalized"):
        audit.evaluate_vectors(
            {"en": {"1": "x"}, "fr": {"1": "y"}},
            ordered_keys=[("en", "1"), ("fr", "1")],
            vectors=np.asarray([[2.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            model_name="candidate",
            metadata={},
        )


def test_cross_model_summary_reports_all_three_models() -> None:
    audit = _load_audit_module()
    results = []
    for model_name in ("qwen3_8b", "kalm_gemma3_12b", "harrier_27b"):
        results.append(
            {
                "model": model_name,
                "pair_diagnostics": [
                    {
                        "language": "fr",
                        "qid": "1",
                        "counterpart_rank": 1,
                        "counterpart_similarity": 0.9,
                        "margin_over_best_wrong": 0.2,
                        "top_wrong_qid": "2",
                    }
                ],
            }
        )

    summary = audit.build_cross_model_summary(results)

    assert summary["model_count"] == 3
    assert summary["all_models_top1"] == 1
    assert "both_models_top1" not in summary


def test_merge_payloads_combines_single_model_outputs() -> None:
    audit = _load_audit_module()
    base = {
        "schema": "mast-query-similarity-audit-v2",
        "query_ids": 1,
        "languages": ["en", "fr"],
        "non_english_pairs": 1,
        "privacy": "No plaintext queries or embeddings are serialized.",
    }
    payloads = []
    for name in ("qwen3_8b", "harrier_27b"):
        payloads.append(
            {
                **base,
                "models": [
                    {
                        "model": name,
                        "pair_diagnostics": [
                            {
                                "language": "fr",
                                "qid": "1",
                                "counterpart_rank": 1,
                                "counterpart_similarity": 0.9,
                                "margin_over_best_wrong": 0.2,
                                "top_wrong_qid": "2",
                            }
                        ],
                    }
                ],
                "cross_model": {},
            }
        )

    merged = audit.merge_payloads(payloads)

    assert [row["model"] for row in merged["models"]] == [
        "harrier_27b",
        "qwen3_8b",
    ]
    assert merged["cross_model"]["model_count"] == 2
