from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import (
    EmbeddingManifest,
    embed_shards,
    exact_search,
    search_query_record,
)
from mast_retrieval.types import Passage, QueryRecord


def passage(index: int, docid: str) -> Passage:
    text = f"text {index}"
    return Passage(
        passage_id=f"p{index}",
        docid=docid,
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


class FakeEmbedding:
    dimension = 2
    max_input_tokens = 8
    model_id = "fake/model"
    model_revision = "a" * 40
    tokenizer_revision = "b" * 40
    normalize = True

    def __init__(self) -> None:
        self.calls = 0

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.asarray(
            [[float(i), 1.0] for i in range(len(texts))], dtype=np.float32
        )


def test_embed_shards_resumes_atomic_batches_and_rejects_mismatches(tmp_path) -> None:
    passages = tuple(passage(i, f"d{i}") for i in range(5))
    model = FakeEmbedding()
    output = tmp_path / "embeddings"

    with pytest.raises(RuntimeError, match="interrupt"):
        manifest_hash = passage_manifest_hash(passages)
        embed_shards(
            model,
            passages,
            output,
            batch_size=2,
            passage_manifest_hash=manifest_hash,
            stop_after_batches=2,
        )
    assert sorted(path.name for path in output.glob("batch-*.npy")) == [
        "batch-000000.npy",
        "batch-000001.npy",
    ]
    first_calls = model.calls

    manifest = embed_shards(
        model,
        passages,
        output,
        batch_size=2,
        passage_manifest_hash=manifest_hash,
    )
    assert isinstance(manifest, EmbeddingManifest)
    assert len(manifest.batches) == 3
    assert model.calls == first_calls + 1

    with pytest.raises(ValueError, match="model revision"):
        changed = FakeEmbedding()
        changed.model_revision = "c" * 40
        embed_shards(
            changed,
            passages,
            output,
            batch_size=2,
            passage_manifest_hash=manifest_hash,
        )
    with pytest.raises(ValueError, match="passage manifest"):
        embed_shards(
            FakeEmbedding(),
            passages,
            output,
            batch_size=2,
            passage_manifest_hash="different",
        )


def test_exact_search_returns_stable_inner_product_ranking() -> None:
    vectors = np.asarray([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    query = np.asarray([1, 0], dtype=np.float32)
    passages = (passage(0, "d0"), passage(1, "d1"), passage(2, "d2"))

    result = tuple(exact_search(query, vectors, passages, top_k=2))

    assert [item.passage.passage_id for item in result] == ["p0", "p2"]
    assert [item.score for item in result] == [1.0, 1.0]


def test_resume_rejects_changed_passage_with_stale_or_forged_text_hash(
    tmp_path,
) -> None:
    passages = tuple(passage(i, f"d{i}") for i in range(3))
    manifest_hash = passage_manifest_hash(passages)
    output = tmp_path / "embeddings"
    model = FakeEmbedding()
    embed_shards(
        model,
        passages,
        output,
        batch_size=2,
        passage_manifest_hash=manifest_hash,
    )

    stale_hash = replace(passages[0], text="changed text")
    with pytest.raises(ValueError, match="text hash"):
        embed_shards(
            FakeEmbedding(),
            (stale_hash, *passages[1:]),
            output,
            batch_size=2,
            passage_manifest_hash=manifest_hash,
        )

    changed_text = "changed text"
    forged_hash = replace(
        passages[0],
        text=changed_text,
        text_sha256=hashlib.sha256(changed_text.encode()).hexdigest(),
    )
    with pytest.raises(ValueError, match="passage manifest"):
        embed_shards(
            FakeEmbedding(),
            (forged_hash, *passages[1:]),
            output,
            batch_size=2,
            passage_manifest_hash=manifest_hash,
        )


class QueryEmbedding(FakeEmbedding):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[str] = []

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        self.queries.extend(texts)
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_search_query_record_formats_through_embedding_model() -> None:
    query = QueryRecord(
        qid="q1",
        source_qid="s1",
        language="en",
        condition="native",
        text="private query",
        text_sha256=hashlib.sha256(b"private query").hexdigest(),
    )
    model = QueryEmbedding()
    passages = (passage(0, "relevant"), passage(1, "other"))
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    result = tuple(
        search_query_record(
            query,
            model,
            vectors,
            passages,
            top_k=1,
        )
    )

    assert model.queries == ["private query"]
    assert [item.passage.docid for item in result] == ["relevant"]
