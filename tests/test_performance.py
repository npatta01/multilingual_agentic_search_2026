from __future__ import annotations

import hashlib

import numpy as np
import pytest

import mast_retrieval.performance as performance_module
from mast_retrieval.chunking import ChunkSpec
from mast_retrieval.performance import run_performance_sample
from mast_retrieval.types import Document


class Tokenizer:
    def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
        assert kwargs == {
            "return_offsets_mapping": True,
            "add_special_tokens": False,
            "truncation": False,
        }
        offsets: list[tuple[int, int]] = []
        start: int | None = None
        for index, char in enumerate(text + " "):
            if not char.isspace() and start is None:
                start = index
            elif char.isspace() and start is not None:
                offsets.append((start, index))
                start = None
        return {"offset_mapping": offsets}


class Embedding:
    dimension = 4
    max_input_tokens = 128
    normalize = True

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.ones((len(texts), self.dimension), dtype=np.float32)


class Reranker:
    def score_pairs(self, query: str, passages: tuple[object, ...]) -> np.ndarray:
        del query
        return np.arange(len(passages), dtype=np.float32)


def docs() -> tuple[Document, ...]:
    values = (
        "short text",
        " ".join(["median"] * 20),
        " ".join(["long"] * 70),
        " ".join(["extreme"] * 120),
    )
    return tuple(
        Document(
            docid=f"d{index:03d}",
            text=values[index % len(values)],
            url=f"https://example.invalid/{index}",
        )
        for index in range(8)
    )


def test_performance_sample_reports_metadata_only_rates_and_strata() -> None:
    documents = docs()
    result = run_performance_sample(
        documents,
        Tokenizer(),
        Embedding(),
        Reranker(),
        relevance_labels={
            document.docid: ("positive" if index % 2 == 0 else "distractor")
            for index, document in enumerate(documents)
        },
        chunk_specs=(ChunkSpec(4, 1), ChunkSpec(8, 2)),
        target_gpu_rate_usd=0.44,
        projected_gpu_seconds=12.0,
    )

    assert result["schema"] == "mast-performance-sample-v2"
    assert result["sample_size"] == 8
    assert result["strata"]["length"] == {
        "short": 2,
        "median": 2,
        "long": 2,
        "extreme": 2,
    }
    assert result["strata"]["relevance"] == {"positive": 4, "distractor": 4}
    assert result["strata"]["cells"]["short_positive"] == 2
    assert result["chunk_configs"][0]["passage_count"] >= result["sample_size"]
    assert result["chunk_configs"][1]["passage_count"] >= result["sample_size"]
    assert result["token_count"]["total"] > 0
    assert result["embedding"]["passages_per_second"] > 0
    assert result["reranking"]["pairs"] > 0
    assert result["projection"]["gpu_hours"] == 12.0 / 3600
    assert result["projection"]["cost_usd"] == 12.0 / 3600 * 0.44
    serialized = str(result)
    assert "short text" not in serialized
    assert "https://example.invalid" not in serialized
    assert hashlib.sha256(b"short text").hexdigest() not in serialized


def test_performance_sample_rejects_missing_or_unknown_relevance_labels() -> None:
    documents = docs()
    labels = {document.docid: "positive" for document in documents[:-1]}
    with pytest.raises(ValueError, match="relevance labels"):
        run_performance_sample(
            documents,
            Tokenizer(),
            Embedding(),
            Reranker(),
            relevance_labels=labels,
        )
    labels[documents[-1].docid] = "unknown"
    with pytest.raises(ValueError, match="positive.*distractor"):
        run_performance_sample(
            documents,
            Tokenizer(),
            Embedding(),
            Reranker(),
            relevance_labels=labels,
        )


def test_performance_sample_rejects_undeclared_or_malformed_vectors() -> None:
    documents = docs()
    labels = {document.docid: "positive" for document in documents}

    class Undeclared:
        def embed_passages(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32)

    with pytest.raises(ValueError, match="declared embedding dimension"):
        run_performance_sample(
            documents,
            Tokenizer(),
            Undeclared(),
            Reranker(),
            relevance_labels=labels,
        )

    class WrongShape(Embedding):
        def embed_passages(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 3), dtype=np.float32)

    with pytest.raises(ValueError, match="declared embedding dimension"):
        run_performance_sample(
            documents,
            Tokenizer(),
            WrongShape(),
            Reranker(),
            relevance_labels=labels,
        )


def test_peak_rss_is_linux_kib_not_heuristically_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Usage:
        ru_maxrss = 20_000_000

    monkeypatch.setattr(performance_module.resource, "getrusage", lambda _kind: Usage())
    monkeypatch.setattr(performance_module.platform, "system", lambda: "Linux")
    assert performance_module._peak_rss_bytes() == 20_000_000 * 1024
