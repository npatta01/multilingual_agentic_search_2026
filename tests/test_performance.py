from __future__ import annotations

import hashlib

import numpy as np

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
    result = run_performance_sample(
        docs(),
        Tokenizer(),
        Embedding(),
        Reranker(),
        sample_label="synthetic-stratified",
        target_gpu_rate_usd=0.44,
        projected_gpu_seconds=12.0,
    )

    assert result["schema"] == "mast-performance-sample-v1"
    assert result["sample_size"] == 8
    assert result["strata"] == {
        "short": 2,
        "median": 2,
        "long": 2,
        "extreme": 2,
    }
    assert result["passage_count"] >= result["sample_size"]
    assert result["token_count"]["total"] > 0
    assert result["embedding"]["passages_per_second"] > 0
    assert result["reranking"]["pairs"] > 0
    assert result["projection"]["gpu_hours"] == 12.0 / 3600
    assert result["projection"]["cost_usd"] == 12.0 / 3600 * 0.44
    serialized = str(result)
    assert "short text" not in serialized
    assert "https://example.invalid" not in serialized
    assert hashlib.sha256(b"short text").hexdigest() not in serialized
