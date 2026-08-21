from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mast_retrieval.chunking import passage_manifest_hash
from mast_retrieval.embedding import EmbeddingManifest, embed_shards
from mast_retrieval.quick_screen import (
    rank_exact_documents,
    rank_exact_manifests,
    summarize_rankings,
)
from mast_retrieval.types import Passage, QueryRecord


def _passage(index: int, docid: str) -> Passage:
    text = f"passage {index}"
    return Passage(
        passage_id=f"p{index}",
        docid=docid,
        ordinal=index,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def test_exact_screen_ranks_unique_documents_and_keeps_two_passages() -> None:
    passages = (
        _passage(0, "d1"),
        _passage(1, "d1"),
        _passage(2, "d2"),
        _passage(3, "d3"),
    )
    passage_vectors = np.asarray(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.5, 0.5]],
        dtype=np.float32,
    )
    query_vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    rankings = rank_exact_documents(
        query_vectors,
        passage_vectors,
        passages,
        top_documents=2,
        passages_per_document=2,
        device="cpu",
    )

    assert [[row.docid for row in ranking] for ranking in rankings] == [
        ["d1", "d3"],
        ["d2", "d3"],
    ]
    assert [row.passage.passage_id for row in rankings[0][0].passages] == [
        "p0",
        "p1",
    ]


def test_screen_summary_is_plaintext_free_and_scores_each_query() -> None:
    passages = (_passage(0, "d1"), _passage(1, "d2"), _passage(2, "d3"))
    rankings = rank_exact_documents(
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        np.asarray([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32),
        passages,
        top_documents=3,
        device="cpu",
    )
    queries = (
        QueryRecord("ar-1", "1", "ar", "native", "private first", "h1"),
        QueryRecord("sw-2", "2", "sw", "native", "private second", "h2"),
    )

    result = summarize_rankings(
        queries,
        rankings,
        evidence_qrels={"1": {"d1", "d3"}, "2": {"d2"}},
        gold_qrels={"1": {"d1"}, "2": {"d2"}},
    )

    assert result["overall"]["evidence_recall_at_1"] == 0.75
    assert result["overall"]["gold_recall_at_1"] == 1.0
    assert result["by_language"]["ar"]["query_count"] == 1
    assert "private first" not in repr(result)


class _FixedEmbedding:
    dimension = 2
    max_input_tokens = 8
    model_id = "fake/fixed"
    model_revision = "a" * 40
    tokenizer_revision = "b" * 40
    normalize = False
    batch_size = 2
    device = "cpu"
    inference_dtype = "float32"

    def __init__(self, vectors: dict[str, tuple[float, float]]) -> None:
        self.vectors = vectors

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


def _manifest(
    root: Path,
    passages: tuple[Passage, ...],
    vectors: tuple[tuple[float, float], ...],
) -> EmbeddingManifest:
    return embed_shards(
        _FixedEmbedding(
            {
                passage.text: vector
                for passage, vector in zip(passages, vectors, strict=True)
            }
        ),
        passages,
        root,
        batch_size=2,
        passage_manifest_hash=passage_manifest_hash(passages),
    )


def test_streaming_manifest_search_deduplicates_repeated_shards(
    tmp_path: Path,
) -> None:
    passages = (
        _passage(0, "d1"),
        _passage(1, "d1"),
        _passage(2, "d1"),
        _passage(3, "d2"),
    )
    manifest = _manifest(
        tmp_path / "vectors",
        passages,
        ((1.0, 0.0), (0.8, 0.2), (0.6, 0.4), (0.9, 0.1)),
    )
    query_vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)

    single = rank_exact_manifests(
        query_vectors,
        ((manifest, passages),),
        top_documents=2,
        passages_per_document=3,
        device="cpu",
        query_batch_size=1,
    )
    addresses = []
    for index in range(7):
        address = manifest.path.with_name(f"embedding-address-{index}.json")
        address.write_bytes(manifest.path.read_bytes())
        addresses.append(address)
    stats: dict[str, int | bool] = {}
    repeated = rank_exact_manifests(
        query_vectors,
        tuple((address, passages) for address in addresses),
        top_documents=2,
        passages_per_document=3,
        device="cpu",
        query_batch_size=1,
        stats=stats,
    )

    assert repeated == single
    assert [row.docid for row in repeated[0]] == ["d1", "d2"]
    assert [row.passage.passage_id for row in repeated[0][0].passages] == [
        "p0",
        "p1",
        "p2",
    ]
    assert stats == {
        "batch_reads": 14,
        "concatenated_vector_matrix": False,
        "distinct_manifest_addresses": 7,
        "manifest_reads": 7,
        "maximum_vector_batch_bytes": 16,
        "maximum_vector_batch_rows": 2,
        "streaming": True,
    }


def test_streaming_manifest_search_globally_merges_distinct_shards(
    tmp_path: Path,
) -> None:
    first_passages = (_passage(0, "z-doc"),)
    second_passages = (_passage(1, "a-doc"), _passage(2, "low-doc"))
    first = _manifest(tmp_path / "first", first_passages, ((1.0, 0.0),))
    second = _manifest(
        tmp_path / "second",
        second_passages,
        ((1.0, 0.0), (0.0, 1.0)),
    )

    rankings = rank_exact_manifests(
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        ((first, first_passages), (second, second_passages)),
        top_documents=3,
        passages_per_document=1,
        device="cpu",
    )

    assert [row.docid for row in rankings[0]] == ["a-doc", "z-doc", "low-doc"]


def test_streaming_manifest_search_rejects_incompatible_provenance(
    tmp_path: Path,
) -> None:
    first_passages = (_passage(0, "first"),)
    second_passages = (_passage(1, "second"),)
    first = _manifest(tmp_path / "first", first_passages, ((1.0, 0.0),))
    second = _manifest(tmp_path / "second", second_passages, ((0.0, 1.0),))
    incompatible = replace(second, model_revision="c" * 40)

    with pytest.raises(ValueError, match="incompatible provenance"):
        rank_exact_manifests(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            ((first, first_passages), (incompatible, second_passages)),
            top_documents=2,
            device="cpu",
        )
