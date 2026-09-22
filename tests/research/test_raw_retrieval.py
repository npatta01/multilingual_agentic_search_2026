import hashlib
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mast_retrieval.research.config import load_research_config
from mast_retrieval.research.queries import SelectedQuery
from mast_retrieval.research.raw_retrieval import (
    FullCorpusRawRetriever,
    rank_evidence,
)
from mast_retrieval.types import Passage, ScoredPassage

QUERY = SelectedQuery(
    qid="en-1",
    language="en",
    text="  untouched query?  ",
    text_sha256=hashlib.sha256(b"  untouched query?  ").hexdigest(),
)


class NoopArtifactStore:
    namespace = "test"

    def read(self, _key: str) -> bytes | None:
        return None

    def read_validated(self, _key: str, _decoder: object) -> object | None:
        return None

    def write(self, _key: str, _payload: bytes) -> bool:
        return True

    def evict_local(self, _key: str) -> None:
        return None


def _index_inputs(path: Path, *, model_id: str, revision: str) -> Path:
    shards = []
    for index in range(7):
        shard = f"{index:04d}"
        identity = {
            "corpus_id": "mast-benchmark/100k-corpus-2026",
            "corpus_revision": "8c0eab1689410716fe699083b4ea5898e7cc3673",
            "shard": f"data/train-{index:05d}-of-00007.parquet",
            "source_sha256": str(index) * 64,
            "passage_manifest_hash": format(index + 1, "x") * 64,
            "chunker": "semantic-text-splitter",
            "chunker_version": "0.32.0",
            "chunk_tokens": 2048,
            "chunk_overlap": 256,
            "model_id": model_id,
            "model_revision": revision,
            "tokenizer_revision": revision,
            "query_instruction": (
                "Given a web search query, retrieve relevant passages that answer "
                "the query"
            ),
            "query_template": "Instruct: {instruction}\nQuery: {text}",
            "document_prefix": "",
            "pooling": "model_card",
            "normalize": True,
            "max_input_tokens": 40960,
            "inference_dtype": "float16",
            "output_dtype": "float32",
            "dimension": 4096,
            "model_batch_size": 4,
            "artifact_batch_size": 256,
        }
        shards.append(
            {
                "shard": shard,
                "source_sha256": identity["source_sha256"],
                "passage_path": f"passages/{shard}.parquet",
                "embedding_manifest_path": f"embeddings/{shard}/manifest.json",
                "cache_identity": identity,
                "passage_uri": f"hf://buckets/test/passages/{shard}",
                "embedding_cache_uri": f"hf://buckets/test/cache/{shard}",
            }
        )
    path.write_text(json.dumps({"shards": shards}), encoding="utf-8")
    return path


def passage(docid: str, ordinal: int, score: float) -> ScoredPassage:
    passage_id = f"{docid}-p{ordinal}"
    return ScoredPassage(
        Passage(
            passage_id=passage_id,
            docid=docid,
            ordinal=ordinal,
            start_char=ordinal * 10,
            end_char=ordinal * 10 + 9,
            text=f"text for {passage_id}",
            text_sha256=(str(ordinal) * 64)[:64],
        ),
        score,
    )


class FixedScores:
    def __init__(self, values: Sequence[float]) -> None:
        self.values = np.asarray(values, dtype=np.float32)
        self.queries: list[str] = []
        self.passage_ids: list[tuple[str, ...]] = []

    def score_pairs(self, query: str, passages: Sequence[Passage]) -> np.ndarray:
        self.queries.append(query)
        self.passage_ids.append(tuple(row.passage_id for row in passages))
        return self.values


class FixedQueryEmbeddings:
    def __init__(self) -> None:
        self.batches: list[tuple[str, ...]] = []

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.batches.append(tuple(texts))
        values = np.zeros((len(texts), 4096), dtype=np.float32)
        values[:, 0] = 1.0
        return values


def candidates() -> tuple[ScoredPassage, ...]:
    return (
        passage("d1", 1, 0.99),
        passage("d2", 1, 0.95),
        passage("d3", 1, 0.90),
        passage("d4", 1, 0.85),
        passage("d1", 2, 0.80),
        passage("d1", 3, 0.75),
        passage("d5", 1, 0.70),
        passage("d6", 1, 0.65),
    )


def test_rank_evidence_enforces_document_and_passage_caps() -> None:
    reranker = FixedScores((0.80, 0.99, 0.70, 0.60))

    result = rank_evidence(
        query=QUERY,
        dense_candidates=candidates(),
        reranker=reranker,
        candidate_documents=3,
        passages_per_document=2,
        candidate_passages=4,
        answer_passages=3,
    )

    assert result.retrieved_docids == ("d1", "d2", "d3")
    assert tuple(row.passage.docid for row in result.passages) == (
        "d2",
        "d1",
        "d3",
    )
    assert reranker.queries == ["  untouched query?  "]
    assert reranker.passage_ids == [("d1-p1", "d2-p1", "d3-p1", "d1-p2")]
    assert result.search_audit.original_query is True
    assert result.search_audit.query_sha256 == QUERY.text_sha256


def test_reranker_ties_preserve_dense_order() -> None:
    reranker = FixedScores((0.5, 0.5, 0.5))

    result = rank_evidence(
        query=QUERY,
        dense_candidates=candidates(),
        reranker=reranker,
        candidate_documents=3,
        passages_per_document=1,
        candidate_passages=3,
        answer_passages=3,
    )

    assert tuple(row.passage.passage_id for row in result.passages) == (
        "d1-p1",
        "d2-p1",
        "d3-p1",
    )


def test_duplicate_passage_ids_fail_before_reranking() -> None:
    duplicate = candidates()[0]

    with pytest.raises(ValueError, match="duplicate passage IDs"):
        rank_evidence(
            query=QUERY,
            dense_candidates=(duplicate, duplicate),
            reranker=FixedScores((0.5,)),
            candidate_documents=1,
            passages_per_document=2,
            candidate_passages=1,
            answer_passages=1,
        )


def test_insufficient_candidate_depth_fails() -> None:
    with pytest.raises(ValueError, match="fewer than 4 passages"):
        rank_evidence(
            query=QUERY,
            dense_candidates=candidates()[:3],
            reranker=FixedScores((0.5, 0.4, 0.3)),
            candidate_documents=3,
            passages_per_document=2,
            candidate_passages=4,
            answer_passages=3,
        )


def test_full_retriever_passes_original_query_to_dense_source() -> None:
    config = load_research_config(Path("configs/research/native-control.toml"))
    config = replace(
        config,
        retrieval=replace(
            config.retrieval,
            candidate_documents=3,
            passages_per_document=1,
        ),
        reranking=replace(
            config.reranking,
            candidate_passages=3,
            answer_passages=2,
        ),
    )
    seen: list[str] = []

    def dense_source(query: str) -> tuple[ScoredPassage, ...]:
        seen.append(query)
        return candidates()

    retriever = FullCorpusRawRetriever._with_adapters(
        config=config,
        dense_source=dense_source,
        reranker=FixedScores((0.1, 0.3, 0.2)),
    )

    result = retriever.search(QUERY)

    assert seen == ["  untouched query?  "]
    assert len(result.passages) == 2


def test_full_retriever_uses_configured_indic_embedding_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mast_retrieval.research.raw_retrieval.resolve_reranker_runtime",
        lambda _device: SimpleNamespace(device="cpu"),
    )
    config = load_research_config(
        Path("configs/research/luna-indic-embedding-full.toml")
    )
    index_inputs = _index_inputs(
        tmp_path / "index-inputs.json",
        model_id="LingoIITGN/qwen-indic-v1",
        revision="df0f8b2c7565e6a630f50ae4e50a480f2fe9004d",
    )

    retriever = FullCorpusRawRetriever(
        config=config,
        index_inputs_path=index_inputs,
        device="cpu",
        artifact_store=NoopArtifactStore(),  # type: ignore[arg-type]
    )
    identity = retriever._embedding_identity("untouched query")

    assert identity.model_id == "LingoIITGN/qwen-indic-v1"
    assert identity.model_revision == "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d"
    assert identity.query_template == "Instruct: {instruction}\nQuery: {text}"


def test_full_retriever_rejects_model_index_mismatch_before_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mast_retrieval.research.raw_retrieval.resolve_reranker_runtime",
        lambda _device: SimpleNamespace(device="cpu"),
    )
    config = load_research_config(
        Path("configs/research/luna-indic-embedding-full.toml")
    )
    index_inputs = _index_inputs(
        tmp_path / "index-inputs.json",
        model_id="Qwen/Qwen3-Embedding-8B",
        revision="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    )

    with pytest.raises(ValueError, match="model/index provenance mismatch"):
        FullCorpusRawRetriever(
            config=config,
            index_inputs_path=index_inputs,
            device="cpu",
            artifact_store=NoopArtifactStore(),  # type: ignore[arg-type]
        )


def test_full_retriever_caches_one_query_matrix_per_requested_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mast_retrieval.research.raw_retrieval.resolve_reranker_runtime",
        lambda _device: SimpleNamespace(device="cpu"),
    )
    config = load_research_config(
        Path("configs/research/luna-indic-embedding-full.toml")
    )
    index_inputs = _index_inputs(
        tmp_path / "index-inputs.json",
        model_id="LingoIITGN/qwen-indic-v1",
        revision="df0f8b2c7565e6a630f50ae4e50a480f2fe9004d",
    )
    retriever = FullCorpusRawRetriever(
        config=config,
        index_inputs_path=index_inputs,
        device="cpu",
        artifact_store=NoopArtifactStore(),  # type: ignore[arg-type]
    )
    adapter = FixedQueryEmbeddings()
    retriever._embedding_model = adapter

    vectors = retriever.query_vectors(("first", "second"))

    assert vectors.shape == (2, 4096)
    assert adapter.batches == [("first", "second")]
    assert retriever.embedding_cache_misses == 1
