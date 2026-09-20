from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pytest

import mast_retrieval.models.qwen_reranker as reranker_module
from mast_retrieval.models.qwen_reranker import (
    OFFICIAL_PREFIX,
    OFFICIAL_SUFFIX,
    QwenReranker,
    _lookup_spec,
    load_reranker_registry,
)


class FakeTokenizer:
    model_max_length = 64
    padding_side = "left"
    pad_token_id = 0

    def __init__(self) -> None:
        self.seen: list[list[list[int]]] = []
        self.seen_texts: list[str] = []
        self.encoded_texts: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        self.encoded_texts.append(text)
        return [len(token) for token in text.split()]

    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool,
        truncation: bool,
        return_attention_mask: bool,
        add_special_tokens: bool,
    ) -> dict[str, list[list[int]]]:
        assert padding is False
        assert truncation is False
        assert return_attention_mask is False
        assert add_special_tokens is False
        self.seen_texts.extend(texts)
        rows = [self.encode(text) for text in texts]
        self.seen.append(rows)
        return {"input_ids": rows}

    def pad(
        self,
        encoded: dict[str, list[list[int]]],
        *,
        padding: bool,
        return_tensors: str,
        **_: object,
    ) -> dict[str, np.ndarray]:
        assert padding is True
        assert return_tensors == "np"
        rows = encoded["input_ids"]
        width = max(len(row) for row in rows)
        ids = np.full((len(rows), width), self.pad_token_id, dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for index, row in enumerate(rows):
            ids[index, -len(row) :] = row
            mask[index, -len(row) :] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"no": 1, "yes": 2}[token]


class FakeModel:
    def __init__(self) -> None:
        self.calls = 0
        self.config = type("Config", (), {"max_position_embeddings": 64})()

    def eval(self) -> FakeModel:
        return self

    def __call__(self, **inputs: object) -> object:
        self.calls += 1
        ids = np.asarray(inputs["input_ids"])
        logits = np.zeros((len(ids), ids.shape[1], 3), dtype=np.float32)
        logits[:, -1, 2] = ids[:, -1]
        logits[:, -1, 1] = 0.0
        return type("Output", (), {"logits": logits})()


class SliceOnlyLogits:
    shape = (1, 12, 3)

    def __array__(self, *_: object, **__: object) -> np.ndarray:
        raise AssertionError("the full vocabulary tensor must not move to CPU")

    def __getitem__(self, key: object) -> np.ndarray:
        assert key == (slice(None), -1, [1, 2])
        return np.asarray([[0.0, 2.0]], dtype=np.float32)


class SliceOnlyModel(FakeModel):
    def __call__(self, **inputs: object) -> object:
        self.calls += 1
        assert "input_ids" in inputs
        assert inputs["logits_to_keep"] == 1
        return type("Output", (), {"logits": SliceOnlyLogits()})()


class LengthScoreModel(FakeModel):
    def __init__(self) -> None:
        super().__init__()
        self.batch_widths: list[int] = []

    def __call__(self, **inputs: object) -> object:
        self.calls += 1
        ids = np.asarray(inputs["input_ids"])
        mask = np.asarray(inputs["attention_mask"])
        self.batch_widths.append(int(ids.shape[1]))
        logits = np.zeros((len(ids), ids.shape[1], 3), dtype=np.float32)
        logits[:, -1, 2] = mask.sum(axis=1) / 10.0
        return type("Output", (), {"logits": logits})()


class AvailableDevice:
    def __init__(self, available: bool) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available


class FakeTorchRuntime:
    float16 = "float16"
    float32 = "float32"

    def __init__(
        self,
        *,
        cuda_available: bool,
        mps_available: bool,
        hip_version: str | None = None,
        cuda_version: str | None = None,
    ) -> None:
        self.cuda = AvailableDevice(cuda_available)
        self.backends = type("Backends", (), {"mps": AvailableDevice(mps_available)})()
        self.version = type("Version", (), {"hip": hip_version, "cuda": cuda_version})()


def test_registry_contains_both_immutable_qwen3_reranker_pins() -> None:
    registry = load_reranker_registry()

    assert registry["qwen3_0_6b"].model_id == "Qwen/Qwen3-Reranker-0.6B"
    assert registry["qwen3_4b"].model_id == "Qwen/Qwen3-Reranker-4B"
    assert registry["qwen3_0_6b"].revision == (
        "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    )
    assert registry["qwen3_4b"].revision == ("22e683669bc0f0bd69640a1354a6d0aebcfeede5")
    assert all(len(spec.revision) == 40 for spec in registry.values())


def test_documented_hyphenated_alias_resolves_to_06b_registry_entry() -> None:
    registry = load_reranker_registry()

    assert _lookup_spec(registry, "qwen3-reranker-0.6b") is registry["qwen3_0_6b"]


def test_documented_hyphenated_alias_resolves_to_4b_registry_entry() -> None:
    registry = load_reranker_registry()

    assert _lookup_spec(registry, "qwen3-reranker-4b") is registry["qwen3_4b"]


def test_official_prompt_is_tokenized_without_silent_truncation() -> None:
    tokenizer = FakeTokenizer()
    model = FakeModel()
    reranker = QwenReranker(
        model_id="fake/reranker",
        revision="a" * 40,
        tokenizer=tokenizer,
        model=model,
        max_input_tokens=64,
        batch_size=2,
    )

    scores = reranker.score_pairs("query text", ["passage text"])

    assert scores.shape == (1,)
    assert scores.dtype == np.float32
    assert tokenizer.seen_texts == [
        "<Instruct>: Given a web search query, retrieve relevant passages that "
        "answer the query\n"
        "<Query>: query text\n<Document>: passage text"
    ]
    assert tokenizer.encoded_texts == [
        "<Instruct>: Given a web search query, retrieve relevant passages that "
        "answer the query\n"
        "<Query>: query text\n<Document>: passage text",
        OFFICIAL_PREFIX,
        OFFICIAL_SUFFIX,
    ]
    assert reranker.last_stats.pair_count == 1
    assert reranker.last_stats.input_tokens == (
        len(tokenizer.encode(OFFICIAL_PREFIX, add_special_tokens=False))
        + len(tokenizer.encode(tokenizer.seen_texts[0], add_special_tokens=False))
        + len(tokenizer.encode(OFFICIAL_SUFFIX, add_special_tokens=False)),
    )
    assert reranker.last_stats.pairs_per_second > 0


def test_formatted_input_over_limit_fails_before_model_inference() -> None:
    model = FakeModel()
    reranker = QwenReranker(
        model_id="fake/reranker",
        revision="a" * 40,
        tokenizer=FakeTokenizer(),
        model=model,
        max_input_tokens=8,
    )

    with pytest.raises(ValueError, match="formatted input exceeds max_input_tokens"):
        reranker.score_pairs("query with several words", ["long passage text"])

    assert model.calls == 0


def test_total_token_count_does_not_run_model_inference() -> None:
    model = FakeModel()
    reranker = QwenReranker(
        model_id="fake/reranker",
        revision="a" * 40,
        tokenizer=FakeTokenizer(),
        model=model,
        max_input_tokens=64,
    )

    total = reranker.count_tokens("query", ["first passage", "second passage"])

    assert total > 0
    assert model.calls == 0


def test_only_final_yes_no_logits_are_transferred_from_the_model() -> None:
    model = SliceOnlyModel()
    reranker = QwenReranker(
        model_id="fake/reranker",
        revision="a" * 40,
        tokenizer=FakeTokenizer(),
        model=model,
        max_input_tokens=64,
    )

    scores = reranker.score_pairs("query", ["passage"])

    assert scores == pytest.approx([0.880797])
    assert model.calls == 1


@pytest.mark.parametrize(
    (
        "torch_runtime",
        "expected_device",
        "expected_backend",
        "expected_dtype",
        "expected_batch",
    ),
    [
        (
            FakeTorchRuntime(
                cuda_available=True, mps_available=False, hip_version="7.2"
            ),
            "cuda",
            "rocm",
            "float16",
            4,
        ),
        (
            FakeTorchRuntime(
                cuda_available=True, mps_available=False, cuda_version="12.8"
            ),
            "cuda",
            "cuda",
            "float16",
            4,
        ),
        (
            FakeTorchRuntime(cuda_available=False, mps_available=True),
            "mps",
            "mps",
            "float16",
            4,
        ),
        (
            FakeTorchRuntime(cuda_available=False, mps_available=False),
            "cpu",
            "cpu",
            "float32",
            1,
        ),
    ],
)
def test_auto_runtime_selects_a_portable_backend(
    torch_runtime: FakeTorchRuntime,
    expected_device: str,
    expected_backend: str,
    expected_dtype: str,
    expected_batch: int,
) -> None:
    runtime = reranker_module.resolve_reranker_runtime(
        "auto", torch_module=torch_runtime
    )

    assert runtime.device == expected_device
    assert runtime.backend == expected_backend
    assert runtime.dtype == expected_dtype
    assert runtime.default_batch_size == expected_batch


def test_explicit_unavailable_accelerator_is_rejected() -> None:
    torch_runtime = FakeTorchRuntime(cuda_available=False, mps_available=False)

    with pytest.raises(RuntimeError, match="requested reranker device cuda"):
        reranker_module.resolve_reranker_runtime("cuda", torch_module=torch_runtime)


def test_pretrained_loader_uses_resolved_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_runtime = FakeTorchRuntime(
        cuda_available=True,
        mps_available=False,
        hip_version="7.2",
    )
    torch_module = ModuleType("torch")
    torch_module.float16 = torch_runtime.float16  # type: ignore[attr-defined]
    torch_module.float32 = torch_runtime.float32  # type: ignore[attr-defined]
    torch_module.cuda = torch_runtime.cuda  # type: ignore[attr-defined]
    torch_module.backends = torch_runtime.backends  # type: ignore[attr-defined]
    torch_module.version = torch_runtime.version  # type: ignore[attr-defined]
    loader_kwargs: dict[str, object] = {}

    class LoadedModel(FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.moved_to: list[str] = []

        def to(self, device: str) -> LoadedModel:
            self.moved_to.append(device)
            return self

    loaded_model = LoadedModel()

    class AutoTokenizer:
        @classmethod
        def from_pretrained(cls, *_: object, **__: object) -> FakeTokenizer:
            return FakeTokenizer()

    class AutoModelForCausalLM:
        @classmethod
        def from_pretrained(cls, *_: object, **kwargs: object) -> LoadedModel:
            loader_kwargs.update(kwargs)
            return loaded_model

    transformers_module = ModuleType("transformers")
    transformers_module.AutoTokenizer = AutoTokenizer  # type: ignore[attr-defined]
    transformers_module.AutoModelForCausalLM = AutoModelForCausalLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)

    reranker = QwenReranker.from_pretrained(
        reranker_module.RerankerSpec(
            name="test",
            model_id="fake/reranker",
            revision="a" * 40,
            max_input_tokens=64,
        ),
        device="auto",
    )

    assert reranker.device == "cuda"
    assert reranker.batch_size == 4
    assert reranker.length_bucketed
    assert loaded_model.moved_to == ["cuda"]
    assert loader_kwargs["dtype"] == "float16"
    assert loader_kwargs["attn_implementation"] == "sdpa"


def test_length_bucketing_reduces_padding_and_restores_input_score_order() -> None:
    model = LengthScoreModel()
    reranker = QwenReranker(
        model_id="fake/reranker",
        revision="a" * 40,
        tokenizer=FakeTokenizer(),
        model=model,
        max_input_tokens=64,
        batch_size=2,
        length_bucketed=True,
    )

    scores = reranker.score_pairs(
        "query",
        [
            "short",
            "one two three four five six seven eight",
            "one two three",
            "one two three four five",
        ],
    )

    assert model.batch_widths[0] < model.batch_widths[1]
    assert scores[0] < scores[2] < scores[3] < scores[1]
    assert reranker.last_stats.input_tokens[0] < reranker.last_stats.input_tokens[2]


def test_mutable_revision_is_rejected_before_model_loading() -> None:
    with pytest.raises(ValueError, match="immutable commit"):
        QwenReranker(
            model_id="fake/reranker",
            revision="main",
            tokenizer=FakeTokenizer(),
            model=FakeModel(),
            max_input_tokens=64,
        )
