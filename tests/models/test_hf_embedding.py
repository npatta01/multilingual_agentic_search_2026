from __future__ import annotations

import numpy as np
import pytest

from mast_retrieval.models.hf_embedding import HFEmbeddingModel


class FakeTokenizer:
    model_max_length = 16

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def __call__(self, texts: list[str], **kwargs: object) -> dict[str, np.ndarray]:
        assert kwargs["truncation"] is False
        self.seen.append(texts)
        token_rows = [[len(token) for token in text.split()] for text in texts]
        width = max((len(row) for row in token_rows), default=0)
        ids = np.zeros((len(texts), width), dtype=np.int64)
        mask = np.zeros((len(texts), width), dtype=np.int64)
        for row_index, row in enumerate(token_rows):
            ids[row_index, : len(row)] = row
            mask[row_index, : len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class FakeModel:
    def __init__(self) -> None:
        self.config = type("Config", (), {"hidden_size": 3})()
        self.calls: list[dict[str, object]] = []

    def eval(self) -> FakeModel:
        return self

    def __call__(self, **inputs: object) -> object:
        self.calls.append(inputs)
        ids = np.asarray(inputs["input_ids"])
        rows = []
        for values in ids:
            rows.append([[float(value), float(value + 1), 1.0] for value in values])
        return type("Output", (), {"last_hidden_state": np.asarray(rows)})()


def test_queries_and_passages_use_distinct_model_card_formatting() -> None:
    tokenizer = FakeTokenizer()
    model = HFEmbeddingModel(
        model_id="fake/model",
        revision="a" * 40,
        tokenizer_revision="b" * 40,
        tokenizer=tokenizer,
        model=FakeModel(),
        query_instruction="answer the question",
        document_prefix="passage: ",
        max_input_tokens=16,
        normalize=True,
    )

    query = model.embed_queries(["what is this?"])
    passage = model.embed_passages(["source text"])

    assert tokenizer.seen == [
        ["Instruct: answer the question\nQuery: what is this?"],
        ["passage: source text"],
    ]
    assert query.shape == passage.shape == (1, 3)
    assert query.dtype == passage.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(query, axis=1), [1.0])
    assert np.isfinite(query).all()


def test_post_format_token_limit_is_rejected_without_truncation() -> None:
    model = HFEmbeddingModel(
        model_id="fake/model",
        revision="a" * 40,
        tokenizer=FakeTokenizer(),
        model=FakeModel(),
        query_instruction="one two three four five six seven",
        max_input_tokens=8,
    )

    with pytest.raises(ValueError, match="exceeds max_input_tokens"):
        model.embed_queries(["eight"])


def test_non_finite_model_output_is_rejected() -> None:
    class NonFinite(FakeModel):
        def __call__(self, **inputs: object) -> object:
            output = super().__call__(**inputs)
            output.last_hidden_state[0, 0, 0] = np.nan
            return output

    model = HFEmbeddingModel(
        model_id="fake/model",
        revision="a" * 40,
        tokenizer=FakeTokenizer(),
        model=NonFinite(),
        max_input_tokens=8,
    )

    with pytest.raises(ValueError, match="finite"):
        model.embed_passages(["text"])
