from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

LANGUAGES = ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te")


def _load_script() -> ModuleType:
    path = Path("scripts/compare_indic_retrieval.py")
    spec = importlib.util.spec_from_file_location("compare_indic", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payload(model: str, revision: str, *, disjoint: bool = False) -> dict:
    prefix = "indic" if disjoint else "shared"
    results = []
    for language in LANGUAGES:
        for index in range(50):
            source = str(index + 1)
            results.append(
                {
                    "qid": f"{language}-{source}",
                    "source_qid": source,
                    "language": language,
                    "text_sha256": f"{index:064x}",
                    "docids": [f"{prefix}-{rank}" for rank in range(100)],
                }
            )
    return {
        "schema": "mast-retrieval-candidates-v1",
        "model": {"id": model, "revision": revision},
        "index": {
            "sha256": "a" * 64,
            "model_id": model,
            "model_revision": revision,
        },
        "candidate_depth": 100,
        "runtime_seconds": 12.5,
        "results": results,
    }


def _qrels() -> dict[str, list[str]]:
    return {str(index + 1): ["shared-0"] for index in range(50)}


def test_identical_results_have_full_overlap_and_zero_delta() -> None:
    module = _load_script()
    qwen = _payload("Qwen/Qwen3-Embedding-8B", "1" * 40)
    indic = _payload("LingoIITGN/qwen-indic-v1", "2" * 40)

    report = module.compare_payloads(qwen, indic, _qrels(), _qrels())

    assert report["query_count"] == 450
    assert report["overlap"]["mean_top_100"] == 1.0
    assert report["overlap"]["changed_top_1_rate"] == 0.0
    assert report["metrics"]["evidence"]["recall_at_100"]["delta"] == 0.0
    assert len(report["by_language"]) == 9
    assert "docids" not in repr(report)


def test_disjoint_results_report_changed_rankings_and_recall_loss() -> None:
    module = _load_script()
    qwen = _payload("Qwen/Qwen3-Embedding-8B", "1" * 40)
    indic = _payload("LingoIITGN/qwen-indic-v1", "2" * 40, disjoint=True)

    report = module.compare_payloads(qwen, indic, _qrels(), _qrels())

    assert report["overlap"]["mean_top_100"] == 0.0
    assert report["overlap"]["changed_top_1_rate"] == 1.0
    assert report["overlap"]["changed_top_10_rate"] == 1.0
    assert report["metrics"]["gold"]["recall_at_10"]["delta"] == -1.0


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda q, _i: q["results"].append(dict(q["results"][0])), "duplicate qid"),
        (
            lambda _q, i: i["results"][-1].update(qid="te-999", source_qid="999"),
            "query populations",
        ),
        (lambda _q, i: i.update(candidate_depth=50), "candidate depths"),
        (
            lambda _q, i: i["index"].update(model_revision="f" * 40),
            "model/index provenance",
        ),
        (
            lambda q, _i: q.update(
                results=[r for r in q["results"] if r["language"] != "te"]
            ),
            "nine Indic languages",
        ),
    ],
)
def test_invalid_or_unaligned_inputs_fail_closed(mutation, message: str) -> None:
    module = _load_script()
    qwen = _payload("Qwen/Qwen3-Embedding-8B", "1" * 40)
    indic = _payload("LingoIITGN/qwen-indic-v1", "2" * 40)
    mutation(qwen, indic)

    with pytest.raises(ValueError, match=message):
        module.compare_payloads(qwen, indic, _qrels(), _qrels())
