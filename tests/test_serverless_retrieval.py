from __future__ import annotations

import hashlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mast_retrieval.serverless_retrieval import RetrievalSettings, RetrievalWorker
from mast_retrieval.types import Passage, ScoredPassage


def _passage(pid: str, text: str) -> Passage:
    return Passage(
        passage_id=pid,
        docid=f"doc-{pid}",
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


@dataclass
class _Encoder:
    calls: int = 0
    model_id: str = "Qwen/Qwen3-Embedding-8B"
    model_revision: str = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"

    def encode(self, query: str) -> tuple[np.ndarray, bool]:
        self.calls += 1
        return np.asarray([1.0, 0.0], dtype=np.float32), self.calls > 1


class _Search:
    def __init__(self, rows: tuple[Passage, ...], scores: tuple[float, ...]):
        self.passages = rows
        self.scores = scores
        self.calls: list[str] = []

    def search(self, query: str, k: int) -> tuple[ScoredPassage, ...]:
        self.calls.append(query)
        return tuple(
            ScoredPassage(passage, score)
            for passage, score in zip(self.passages[:k], self.scores[:k], strict=True)
        )


def test_worker_fuses_dense_and_bm25_and_bounds_output(monkeypatch) -> None:
    rows = (_passage("p1", "dense answer"), _passage("p2", "lexical answer"))
    encoder = _Encoder()
    bm25 = _Search(rows, (2.0, 1.0))
    worker = RetrievalWorker(
        encoder=encoder,
        dense_shards=((object(), rows),),
        bm25_index=bm25,
        settings=RetrievalSettings(top_k=1, dense_candidates=2, bm25_candidates=2),
    )

    class _Doc:
        passages = (ScoredPassage(rows[0], 0.9),)

    monkeypatch.setattr(
        "mast_retrieval.serverless_retrieval.rank_exact_manifests",
        lambda *_args, **_kwargs: ((_Doc(),),),
    )
    result = worker.search("Quelle réponse?", top_k=1)

    assert result["schema"] == "mast-retrieval-serverless-v1"
    expected_hash = hashlib.sha256("Quelle réponse?".encode()).hexdigest()
    assert result["query_sha256"] == expected_hash
    assert result["passages"][0]["passage_id"] == "p1"  # type: ignore[index]
    assert result["embedding"]["cache_hit"] is False  # type: ignore[index]
    assert bm25.calls == ["Quelle réponse?"]


def test_worker_rejects_unbounded_query_and_top_k() -> None:
    rows = (_passage("p1", "answer"),)
    worker = RetrievalWorker(
        encoder=_Encoder(),
        dense_shards=((object(), rows),),
        bm25_index=_Search(rows, (1.0,)),
        settings=RetrievalSettings(top_k=1, dense_candidates=1, bm25_candidates=1),
    )
    import pytest

    with pytest.raises(ValueError, match="maximum length"):
        worker.search("x" * 4097)
    with pytest.raises(ValueError, match="outside the worker bound"):
        worker.search("ok", top_k=2)


def test_runpod_handler_accepts_plain_input_shape(monkeypatch) -> None:
    path = Path("scripts/runpod_retrieval_handler.py")
    spec = importlib.util.spec_from_file_location("runpod_retrieval_handler", path)
    assert spec is not None and spec.loader is not None
    runpod_retrieval_handler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runpod_retrieval_handler)

    class _Worker:
        def search(self, query: str, *, top_k: int | None = None):
            return {"query": query, "top_k": top_k}

    monkeypatch.setattr(runpod_retrieval_handler, "_WORKER", _Worker())
    assert runpod_retrieval_handler.handler(
        {"id": "job-1", "input": {"query": "質問", "top_k": 2}}
    ) == {"query": "質問", "top_k": 2}
