import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mast_retrieval.research.queries import SelectedQuery


def _module():
    path = Path("scripts/run_full_index_retrieval.py")
    spec = importlib.util.spec_from_file_location("run_full_index_retrieval", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _queries() -> tuple[SelectedQuery, ...]:
    rows = []
    for language in ("bn", "gu", "hi", "kn", "ml", "or", "pa", "ta", "te"):
        for index in range(50):
            text = f"private-{language}-{index}"
            rows.append(
                SelectedQuery(
                    qid=f"{language}-{index}",
                    language=language,
                    text=text,
                    text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                )
            )
    return tuple(rows)


def _rankings(count: int, depth: int = 100) -> tuple[tuple[object, ...], ...]:
    return tuple(
        tuple(SimpleNamespace(docid=f"d-{query_index}-{rank}") for rank in range(depth))
        for query_index in range(count)
    )


def test_candidate_payload_matches_comparison_contract_without_query_text() -> None:
    module = _module()
    queries = _queries()

    payload = module.build_candidate_payload(
        queries=queries,
        rankings=_rankings(len(queries)),
        candidate_depth=100,
        model_id="LingoIITGN/qwen-indic-v1",
        model_revision="d" * 40,
        index_model_id="LingoIITGN/qwen-indic-v1",
        index_model_revision="d" * 40,
        index_sha256="a" * 64,
        runtime_seconds=12.5,
    )

    assert payload["schema"] == "mast-retrieval-candidates-v1"
    assert payload["candidate_depth"] == 100
    assert len(payload["results"]) == 450
    assert payload["results"][0] == {
        "qid": "bn-0",
        "source_qid": "0",
        "language": "bn",
        "text_sha256": hashlib.sha256(b"private-bn-0").hexdigest(),
        "docids": [f"d-0-{rank}" for rank in range(100)],
    }
    assert "private-bn-0" not in json.dumps(payload)


def test_candidate_payload_rejects_model_index_mismatch() -> None:
    module = _module()
    queries = _queries()

    with pytest.raises(ValueError, match="model/index provenance mismatch"):
        module.build_candidate_payload(
            queries=queries,
            rankings=_rankings(len(queries)),
            candidate_depth=100,
            model_id="LingoIITGN/qwen-indic-v1",
            model_revision="d" * 40,
            index_model_id="Qwen/Qwen3-Embedding-8B",
            index_model_revision="1" * 40,
            index_sha256="a" * 64,
            runtime_seconds=12.5,
        )
