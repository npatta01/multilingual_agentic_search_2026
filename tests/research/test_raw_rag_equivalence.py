from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import msgspec
import numpy as np

from mast_retrieval.rag import build_evidence_bundle
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import rank_evidence
from mast_retrieval.types import Passage, ScoredPassage


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def load_historical_runner() -> Any:
    path = Path("scripts/run_issue13_raw_rag.py").resolve()
    spec = importlib.util.spec_from_file_location("equivalence_issue13_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def historical_inputs(tmp_path: Path, runner: Any) -> tuple[Path, Path, Path]:
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        json.dumps({"qid": "de-1", "query": "Welche Person?"}) + "\n",
        encoding="utf-8",
    )
    passages = {
        f"p{index}": {
            "passage_id": f"p{index}",
            "docid": f"d{index}",
            "ordinal": 0,
            "start_char": 0,
            "end_char": len(f"passage {index}"),
            "text": f"passage {index}",
            "text_sha256": digest(f"passage {index}"),
        }
        for index in range(1, 4)
    }
    retrieval = tmp_path / "retrieval.json"
    retrieval.write_text(
        json.dumps(
            {
                "schema": runner.UPSTREAM_SCHEMA,
                "status": "retrieved",
                "items": [
                    {
                        "qid": "de-1",
                        "query_sha256": digest("Welche Person?"),
                        "lanes": [
                            {
                                "lane_index": 0,
                                "documents": [
                                    {"docid": "d1"},
                                    {"docid": "d2"},
                                    {"docid": "d3"},
                                ],
                            }
                        ],
                        "passages": passages,
                        "baseline_candidates": ["p1", "p2", "p3"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    reranker = tmp_path / "reranker.json"
    reranker.write_text(
        json.dumps(
            {
                "schema": runner.UPSTREAM_SCHEMA,
                "status": "reranked",
                "retrieval_sha256": hashlib.sha256(retrieval.read_bytes()).hexdigest(),
                "model_id": runner.RERANKER_MODEL,
                "model_revision": runner.RERANKER_REVISION,
                "items": [
                    {
                        "qid": "de-1",
                        "query_sha256": digest("Welche Person?"),
                        "scores": {"p1": 0.2, "p2": 0.9, "p3": 0.5},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return queries, retrieval, reranker


class FixedReranker:
    def score_pairs(self, query: str, passages: tuple[Passage, ...]) -> np.ndarray:
        assert query == "Welche Person?"
        assert tuple(row.passage_id for row in passages) == ("p1", "p2", "p3")
        return np.asarray((0.2, 0.9, 0.5), dtype=np.float64)


def test_new_raw_rag_bundle_matches_historical_order_and_hash(
    tmp_path: Path,
) -> None:
    runner = load_historical_runner()
    queries, retrieval, reranker = historical_inputs(tmp_path, runner)
    old = runner.load_bundles(
        queries_path=queries,
        retrieval_path=retrieval,
        reranker_path=reranker,
        qids=("de-1",),
        passage_limit=3,
    )[0]
    query = SelectedQuery(
        qid="de-1",
        language="de",
        text="Welche Person?",
        text_sha256=digest("Welche Person?"),
    )
    dense = tuple(
        ScoredPassage(
            passage=Passage(
                passage_id=f"p{index}",
                docid=f"d{index}",
                ordinal=0,
                start_char=0,
                end_char=len(f"passage {index}"),
                text=f"passage {index}",
                text_sha256=digest(f"passage {index}"),
            ),
            score=float(4 - index),
        )
        for index in range(1, 4)
    )
    ranked = rank_evidence(
        query=query,
        dense_candidates=dense,
        reranker=FixedReranker(),
        candidate_documents=3,
        passages_per_document=1,
        candidate_passages=3,
        answer_passages=3,
    )
    new = build_evidence_bundle(
        qid=query.qid,
        language=query.language,
        question=query.text,
        retrieved_docids=ranked.retrieved_docids,
        reranked_passages=ranked.passages,
        passage_limit=3,
    )

    assert new.question_sha256 == old.question_sha256
    assert new.retrieved_docids == old.retrieved_docids
    assert tuple(row.passage_id for row in new.passages) == tuple(
        row.passage_id for row in old.passages
    )
    assert tuple(row.handle for row in new.passages) == tuple(
        row.handle for row in old.passages
    )
    assert (
        hashlib.sha256(msgspec.json.encode(new)).hexdigest()
        == hashlib.sha256(msgspec.json.encode(old)).hexdigest()
    )
