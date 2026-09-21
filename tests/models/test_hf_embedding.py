from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mast_retrieval.models.hf_embedding import (
    HFEmbeddingModel,
    _to_numpy_float32,
    load_embedding_model,
    load_model_registry,
    resolve_embedding_model_spec,
)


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


def test_selected_qwen_registry_pins_evaluated_precision_and_batch_size() -> None:
    spec = load_model_registry()["qwen3_8b"]

    assert spec.dimension == 4096
    assert spec.inference_dtype == "float16"
    assert spec.batch_size == 4


def test_qwen_indic_registry_contract_is_complete() -> None:
    spec = resolve_embedding_model_spec("qwen_indic_v1", load_model_registry())

    assert spec.model_id == "LingoIITGN/qwen-indic-v1"
    assert spec.revision == "df0f8b2c7565e6a630f50ae4e50a480f2fe9004d"
    assert spec.tokenizer_revision == spec.revision
    assert spec.dimension == 4096
    assert spec.inference_dtype == "float16"
    assert spec.batch_size == 4
    assert spec.normalize is True


def test_model_loader_applies_registry_precision_and_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dtype = object()
    captured: dict[str, object] = {}

    def fake_from_pretrained(
        cls: type[HFEmbeddingModel], spec: object, **kwargs: object
    ) -> object:
        del cls
        captured["spec"] = spec
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16=dtype))
    monkeypatch.setattr(
        HFEmbeddingModel, "from_pretrained", classmethod(fake_from_pretrained)
    )

    load_embedding_model("qwen3_8b")

    assert captured["kwargs"] == {
        "dtype": dtype,
        "inference_dtype": "float16",
        "batch_size": 4,
    }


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


def test_pretrained_load_applies_requested_weight_dtype_and_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: dict[str, object] = {}

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(_model_id: str, **_kwargs: object) -> FakeTokenizer:
            return FakeTokenizer()

    class LoadedModel(FakeModel):
        def to(self, device: str) -> LoadedModel:
            loaded["device"] = device
            return self

    class AutoModel:
        @staticmethod
        def from_pretrained(_model_id: str, **kwargs: object) -> LoadedModel:
            loaded["model_kwargs"] = kwargs
            return LoadedModel()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModel=AutoModel, AutoTokenizer=AutoTokenizer),
    )
    dtype = object()
    spec = SimpleNamespace(
        model_id="fake/model",
        revision="a" * 40,
        tokenizer_revision="b" * 40,
        query_instruction="",
        query_template=None,
        document_prefix="",
        pooling="last_token",
        normalize=True,
        max_input_tokens=16,
    )

    model = HFEmbeddingModel.from_pretrained(spec, device="cuda", dtype=dtype)

    assert loaded["model_kwargs"] == {
        "revision": "a" * 40,
        "trust_remote_code": True,
        "torch_dtype": dtype,
    }
    assert loaded["device"] == "cuda"
    assert model.dtype is dtype


def test_bfloat16_torch_output_is_converted_to_float32() -> None:
    class BFloat16Tensor:
        cast_to_float32 = False

        def detach(self) -> BFloat16Tensor:
            return self

        def float(self) -> BFloat16Tensor:
            self.cast_to_float32 = True
            return self

        def cpu(self) -> BFloat16Tensor:
            return self

        def numpy(self) -> np.ndarray:
            if not self.cast_to_float32:
                raise TypeError("Got unsupported ScalarType BFloat16")
            return np.ones((1, 3), dtype=np.float32)

    values = _to_numpy_float32(BFloat16Tensor())

    assert values.dtype == np.float32
    np.testing.assert_allclose(values, [[1.0, 1.0, 1.0]])


def test_bfloat16_embeddings_are_renormalized_after_float32_conversion() -> None:
    torch = pytest.importorskip("torch")

    class BFloat16Model:
        config = SimpleNamespace(hidden_size=3840)

        def eval(self) -> BFloat16Model:
            return self

        def __call__(self, **inputs: object) -> object:
            input_ids = np.asarray(inputs["input_ids"])
            hidden = torch.ones(
                (input_ids.shape[0], input_ids.shape[1], 3840),
                dtype=torch.bfloat16,
            )
            return SimpleNamespace(last_hidden_state=hidden)

    model = HFEmbeddingModel(
        model_id="fake/model",
        revision="a" * 40,
        tokenizer=FakeTokenizer(),
        model=BFloat16Model(),
        max_input_tokens=16,
        dimension=3840,
    )

    result = model.embed_passages(["text"])

    np.testing.assert_allclose(np.linalg.norm(result, axis=1), [1.0], atol=1e-6)
