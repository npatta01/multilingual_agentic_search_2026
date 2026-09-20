from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

import mast_retrieval.serving.release as release_module
from mast_retrieval.lexical import BM25Index
from mast_retrieval.serving.release import (
    LoadedServingRelease,
    ServingReleaseManifest,
    StoredDocument,
)
from mast_retrieval.serving.retrievers import (
    CachedQueryEncoder,
    FusedDocument,
    ResidentExactRetriever,
    rrf_fuse_documents,
    select_rerank_pool,
)
from mast_retrieval.types import Passage, RankedDocument, ScoredPassage


def _passage(pid: str, docid: str, text: str) -> Passage:
    return Passage(
        passage_id=pid,
        docid=docid,
        ordinal=0,
        start_char=0,
        end_char=len(text),
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def _release(vectors: np.ndarray | None = None) -> LoadedServingRelease:
    passages = (
        _passage("a-1", "doc-a", "alpha one"),
        _passage("a-2", "doc-a", "alpha two"),
        _passage("b-1", "doc-b", "beta"),
        _passage("c-1", "doc-c", "gamma"),
    )
    values = vectors
    if values is None:
        values = np.asarray(
            [[1.0, 0.0], [0.9, 0.4358899], [0.8, 0.6], [0.0, 1.0]],
            dtype=np.float32,
        )
    manifest = ServingReleaseManifest(
        schema="mast-serving-release-v1",
        release_sha256="sha256:" + "a" * 64,
        corpus_id="corpus",
        corpus_revision="b" * 40,
        embedding_model_id="fake/model",
        embedding_model_revision="c" * 40,
        embedding_config_sha256="d" * 64,
        embedding_artifact_batch_size=2,
        reranker_model_id="fake/reranker",
        reranker_model_revision="e" * 40,
        reranker_tokenizer_revision="e" * 40,
        reranker_config_sha256="8" * 64,
        lexical_config_sha256="f" * 64,
        tokenizer_revision="1" * 40,
        passage_manifest_sha256="2" * 64,
        total_documents=3,
        total_passages=4,
        vector_dimension=2,
        files=(),
    )
    documents = {
        docid: StoredDocument(
            docid=docid,
            text=text,
            url=f"https://example.test/{docid}",
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        for docid, text in (
            ("doc-a", "alpha one alpha two"),
            ("doc-b", "beta"),
            ("doc-c", "gamma"),
        )
    }
    return LoadedServingRelease(
        root=Path("/release"),
        manifest=manifest,
        documents=documents,
        passages=passages,
        vectors=values,
        bm25=BM25Index(passages),
    )


class FakeCachingEncoder:
    dimension = 2

    def __init__(self, vector: np.ndarray | None = None) -> None:
        self.vector = vector if vector is not None else np.asarray([1.0, 0.0])
        self.calls = 0
        self.values: dict[str, np.ndarray] = {}

    def encode(self, query: str) -> np.ndarray:
        if query not in self.values:
            self.calls += 1
            self.values[query] = self.vector.astype(np.float32)
        return self.values[query]


def test_resident_search_is_deterministic_and_never_rereads_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = FakeCachingEncoder()
    retriever = ResidentExactRetriever(_release(), encoder, device="cpu")
    monkeypatch.setattr(
        release_module,
        "iter_embedding_batches",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("request reread vector batches")
        ),
    )

    first = retriever.search("alpha", documents=2, passages_per_document=2)
    second = retriever.search("alpha", documents=2, passages_per_document=2)

    assert first == second
    assert encoder.calls == 1
    assert [row.docid for row in first] == ["doc-a", "doc-b"]
    assert [item.passage.passage_id for item in first[0].passages] == [
        "a-1",
        "a-2",
    ]


def test_resident_index_rejects_nonnormalized_vectors() -> None:
    vectors = np.asarray([[2.0, 0.0]] * 4, dtype=np.float32)

    with pytest.raises(ValueError, match="unit-normalized"):
        ResidentExactRetriever(_release(vectors), FakeCachingEncoder(), device="cpu")


def test_resident_index_can_trust_release_vector_validation() -> None:
    vectors = np.asarray([[2.0, 0.0]] * 4, dtype=np.float32)

    retriever = ResidentExactRetriever(
        _release(vectors),
        FakeCachingEncoder(),
        device="cpu",
        validate_vectors=False,
    )

    assert retriever._vectors is vectors


def test_resident_search_rejects_query_dimension_before_matmul() -> None:
    retriever = ResidentExactRetriever(
        _release(), FakeCachingEncoder(np.asarray([1.0, 0.0, 0.0])), device="cpu"
    )

    with pytest.raises(ValueError, match="dimension"):
        retriever.search("alpha", documents=2, passages_per_document=1)


class FakeCache:
    def __init__(self) -> None:
        self.value: np.ndarray | None = None

    def read(self, _identity):  # type: ignore[no-untyped-def]
        return self.value

    def write(self, _identity, vectors):  # type: ignore[no-untyped-def]
        self.value = vectors.copy()
        return True


class FakeModel:
    model_id = "fake/model"
    model_revision = "c" * 40
    tokenizer_revision = "1" * 40
    query_instruction = "retrieve"
    query_template = "Query:{text}"
    normalize = True
    inference_dtype = "float16"
    batch_size = 2
    dimension = 2
    pooling = "last_token"
    max_input_tokens = 2048

    def __init__(self) -> None:
        self.calls = 0

    def embed_queries(self, _queries):  # type: ignore[no-untyped-def]
        self.calls += 1
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


def test_cached_query_encoder_uses_validated_cache_after_first_call() -> None:
    model = FakeModel()
    encoder = CachedQueryEncoder(model, FakeCache())

    first = encoder.encode("alpha")
    second = encoder.encode("alpha")

    np.testing.assert_array_equal(first, np.asarray([1.0, 0.0], dtype=np.float32))
    np.testing.assert_array_equal(second, first)
    assert model.calls == 1
    assert encoder.last_cache_status == "hit"


def test_query_cache_identity_includes_pooling_and_token_limit() -> None:
    identities = []

    class RecordingCache(FakeCache):
        def read(self, identity):  # type: ignore[no-untyped-def]
            identities.append(identity)
            return None

    encoder = CachedQueryEncoder(FakeModel(), RecordingCache())

    encoder.encode("alpha")

    assert identities[0].pooling == "last_token"
    assert identities[0].max_input_tokens == 2048


def _ranked(
    docid: str, rank_score: float, passages: tuple[ScoredPassage, ...]
) -> RankedDocument:
    return RankedDocument(docid=docid, score=rank_score, passages=passages)


def test_rrf_and_pool_are_deterministic_and_document_fair() -> None:
    a = tuple(
        ScoredPassage(_passage(f"a-{index}", "a", f"a {index}"), 10.0 - index)
        for index in range(3)
    )
    b = (ScoredPassage(_passage("b-1", "b", "b"), 5.0),)
    c = (ScoredPassage(_passage("c-1", "c", "c"), 4.0),)
    rankings = {
        "semantic": (
            _ranked("a", 10.0, a),
            _ranked("b", 9.0, b),
            _ranked("c", 8.0, c),
        ),
        "lexical": (_ranked("b", 100.0, b), _ranked("a", 90.0, a)),
    }

    first = rrf_fuse_documents(rankings, rank_constant=60)
    second = rrf_fuse_documents(rankings, rank_constant=60)
    pool = select_rerank_pool(first, limit=4)

    assert first == second
    assert [row.docid for row in first] == ["a", "b", "c"]
    assert [row.docid for row in pool] == ["a", "b", "c", "a"]
    assert [row.passage_id for row in pool] == ["a-0", "b-1", "c-1", "a-1"]
    assert [row.docid for row in select_rerank_pool(first, limit=2)] == ["a", "b"]


def test_pool_deduplicates_same_passage_across_retrievers() -> None:
    passage = _passage("same", "a", "text")
    fused = (
        FusedDocument(
            docid="a",
            score=1.0,
            passages=(ScoredPassage(passage, 2.0), ScoredPassage(passage, 1.0)),
        ),
    )

    assert [item.passage_id for item in select_rerank_pool(fused, limit=2)] == [
        "same"
    ]
