"""Revision-pinned Qwen3 cross-encoder-style reranking.

The Qwen3 rerankers are causal language models whose relevance score is the
probability of the ``yes`` token at the final position of the official
yes/no prompt.  This module keeps the prompt and tokenizer boundary explicit:
all prefix, pair, and suffix tokens are assembled before the context check,
and no tokenizer truncation is enabled.
"""

from __future__ import annotations

import re
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import numpy as np

from mast_retrieval.models.base import FloatArray

_DEFAULT_REGISTRY = Path("configs/models.toml")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

OFFICIAL_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
OFFICIAL_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
OFFICIAL_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@dataclass(frozen=True, slots=True)
class RerankerSpec:
    """One immutable reranker registry entry."""

    name: str
    model_id: str
    revision: str
    prompt: str = "model_card"
    tokenizer_revision: str | None = None
    max_input_tokens: int = 8192

    def __post_init__(self) -> None:
        _require_commit(self.revision, "reranker revision")
        tokenizer_revision = self.tokenizer_revision or self.revision
        _require_commit(tokenizer_revision, "reranker tokenizer revision")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("reranker name must be a non-empty string")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("reranker model_id must be a non-empty string")
        if self.prompt != "model_card":
            raise ValueError("reranker prompt must be model_card")
        if type(self.max_input_tokens) is not int or self.max_input_tokens <= 0:
            raise ValueError("reranker max_input_tokens must be positive")
        object.__setattr__(self, "tokenizer_revision", tokenizer_revision)


@dataclass(frozen=True, slots=True)
class RerankerStats:
    """Sanitized performance metadata for the most recent score call."""

    pair_count: int
    input_tokens: tuple[int, ...]
    elapsed_seconds: float
    pairs_per_second: float

    @property
    def token_min(self) -> int:
        return min(self.input_tokens, default=0)

    @property
    def token_max(self) -> int:
        return max(self.input_tokens, default=0)

    @property
    def token_mean(self) -> float:
        return (
            sum(self.input_tokens) / len(self.input_tokens)
            if self.input_tokens
            else 0.0
        )

    @property
    def token_p50(self) -> float:
        if not self.input_tokens:
            return 0.0
        ordered = sorted(self.input_tokens)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return float(ordered[middle])
        return (ordered[middle - 1] + ordered[middle]) / 2.0

    def as_dict(self) -> dict[str, Any]:
        """Return only counts, distributions, and throughput (never text)."""

        return {
            "pair_count": self.pair_count,
            "input_token_count": {
                "min": self.token_min,
                "p50": self.token_p50,
                "mean": self.token_mean,
                "max": self.token_max,
            },
            "elapsed_seconds": self.elapsed_seconds,
            "pairs_per_second": self.pairs_per_second,
        }


@dataclass(frozen=True, slots=True)
class RerankerRuntime:
    """Portable PyTorch device and precision selected for reranking."""

    device: str
    backend: str
    dtype: Any
    default_batch_size: int


def resolve_reranker_runtime(
    requested_device: str = "auto", *, torch_module: Any = None
) -> RerankerRuntime:
    """Resolve one portable Transformers runtime without vendor-specific code."""

    if requested_device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("reranker device must be auto, cpu, cuda, or mps")
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[import-not-found,no-redef]
        except ImportError as exc:  # pragma: no cover - optional runtime path.
            raise RuntimeError("torch is required to resolve reranker runtime") from exc

    cuda = getattr(torch_module, "cuda", None)
    cuda_available = bool(
        cuda is not None
        and callable(getattr(cuda, "is_available", None))
        and cuda.is_available()
    )
    mps = getattr(getattr(torch_module, "backends", None), "mps", None)
    mps_available = bool(
        mps is not None
        and callable(getattr(mps, "is_available", None))
        and mps.is_available()
    )

    device = requested_device
    if device == "auto":
        device = "cuda" if cuda_available else "mps" if mps_available else "cpu"
    if device == "cuda" and not cuda_available:
        raise RuntimeError("requested reranker device cuda is unavailable")
    if device == "mps" and not mps_available:
        raise RuntimeError("requested reranker device mps is unavailable")

    if device == "cuda":
        version = getattr(torch_module, "version", None)
        backend = "rocm" if getattr(version, "hip", None) else "cuda"
    else:
        backend = device
    accelerated = device != "cpu"
    return RerankerRuntime(
        device=device,
        backend=backend,
        dtype=torch_module.float16 if accelerated else torch_module.float32,
        default_batch_size=4 if accelerated else 1,
    )


def _require_commit(value: str, label: str) -> None:
    if not isinstance(value, str) or not _COMMIT.fullmatch(value):
        raise ValueError(f"{label} must be an immutable commit hash")


def _string(value: Mapping[str, Any], key: str, name: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result.strip():
        raise ValueError(f"reranker {name} {key} must be a non-empty string")
    return result


def load_reranker_registry(
    path: Path = _DEFAULT_REGISTRY,
) -> dict[str, RerankerSpec]:
    """Load and validate only the reranker entries from the model registry."""

    try:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"could not read model registry {path}: {exc}") from exc
    rerankers = raw.get("rerankers")
    if not isinstance(rerankers, dict) or not rerankers:
        raise ValueError("model registry has no rerankers table")
    result: dict[str, RerankerSpec] = {}
    for name, value in rerankers.items():
        if not isinstance(name, str) or not isinstance(value, dict):
            raise ValueError("reranker registry entries are malformed")
        required = {"model_id", "revision"}
        missing = required - value.keys()
        if missing:
            raise ValueError(f"reranker {name} missing: {', '.join(sorted(missing))}")
        result[name] = RerankerSpec(
            name=name,
            model_id=_string(value, "model_id", name),
            revision=_string(value, "revision", name),
            prompt=value.get("prompt", "model_card"),
            tokenizer_revision=value.get("tokenizer_revision"),
            max_input_tokens=value.get("max_input_tokens", 8192),
        )
    return result


def _lookup_spec(registry: Mapping[str, RerankerSpec], name: str) -> RerankerSpec:
    normalized = name.lower().replace("-", "_").replace(".", "_")
    aliases = {
        "qwen3_reranker_0_6b": "qwen3_0_6b",
        "qwen3_reranker_4b": "qwen3_4b",
        "qwen3_0_6b": "qwen3_0_6b",
        "qwen3_4b": "qwen3_4b",
    }
    key = aliases.get(normalized, name)
    if key not in registry:
        raise ValueError(f"unknown reranker model: {name}")
    return registry[key]


class QwenReranker:
    """Score query/passage pairs with a pinned Qwen3 reranker."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        *,
        tokenizer_revision: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
        instruction: str = OFFICIAL_INSTRUCTION,
        max_input_tokens: int | None = None,
        batch_size: int = 8,
        device: str = "cpu",
        length_bucketed: bool = True,
    ) -> None:
        _require_commit(revision, "reranker revision")
        resolved_tokenizer = tokenizer_revision or revision
        _require_commit(resolved_tokenizer, "reranker tokenizer revision")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("reranker model_id must be a non-empty string")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("reranker instruction must be a non-empty string")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(length_bucketed) is not bool:
            raise ValueError("length_bucketed must be a boolean")
        self.model_id = model_id
        self.model_revision = revision
        self.tokenizer_revision = resolved_tokenizer
        self.instruction = instruction
        self.device = device
        self.batch_size = batch_size
        self.length_bucketed = length_bucketed
        self.tokenizer = tokenizer
        self.model = model
        self._max_input_tokens = max_input_tokens
        if self.tokenizer is not None and hasattr(self.tokenizer, "padding_side"):
            self.tokenizer.padding_side = "left"
        if self.tokenizer is not None and self._max_input_tokens is None:
            self._max_input_tokens = _infer_limit(self.tokenizer)
        if self.model is not None:
            if hasattr(self.model, "to"):
                try:
                    self.model.to(device)
                except (RuntimeError, TypeError):
                    pass
            if hasattr(self.model, "eval"):
                self.model.eval()
            if self._max_input_tokens is None:
                self._max_input_tokens = _infer_limit(self.model)
        if self._max_input_tokens is None:
            self._max_input_tokens = 8192
        if type(self._max_input_tokens) is not int or self._max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")
        self.last_stats = RerankerStats(0, (), 0.0, 0.0)

    @classmethod
    def from_registry(
        cls,
        name: str = "qwen3_0_6b",
        *,
        registry_path: Path = _DEFAULT_REGISTRY,
        **kwargs: Any,
    ) -> QwenReranker:
        """Construct an adapter from an immutable local registry entry."""

        return cls.from_pretrained(
            _lookup_spec(load_reranker_registry(registry_path), name),
            registry_path=registry_path,
            **kwargs,
        )

    @classmethod
    def from_pretrained(
        cls,
        spec: RerankerSpec | str,
        *,
        registry_path: Path = _DEFAULT_REGISTRY,
        **kwargs: Any,
    ) -> QwenReranker:
        """Load tokenizer and model only after validating both commit pins."""

        if isinstance(spec, str):
            spec = _lookup_spec(load_reranker_registry(registry_path), spec)
        _require_commit(spec.revision, "reranker revision")
        _require_commit(
            spec.tokenizer_revision or spec.revision,
            "reranker tokenizer revision",
        )
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover - optional runtime path.
            raise RuntimeError(
                "torch and transformers are required to load Qwen rerankers"
            ) from exc
        requested_device = kwargs.pop("device", "auto")
        runtime = resolve_reranker_runtime(
            requested_device,
            torch_module=torch,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_id,
            revision=spec.tokenizer_revision or spec.revision,
            padding_side="left",
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            dtype=runtime.dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        kwargs.setdefault("max_input_tokens", spec.max_input_tokens)
        kwargs.setdefault("batch_size", runtime.default_batch_size)
        kwargs.setdefault("length_bucketed", True)
        return cls(
            spec.model_id,
            spec.revision,
            tokenizer_revision=spec.tokenizer_revision,
            tokenizer=tokenizer,
            model=model,
            instruction=OFFICIAL_INSTRUCTION,
            device=runtime.device,
            **kwargs,
        )

    @property
    def max_input_tokens(self) -> int:
        return int(self._max_input_tokens)  # type: ignore[arg-type]

    def format_pair(self, query: str, passage: str) -> str:
        """Return the official model-card user message for one pair."""

        return (
            f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {passage}"
        )

    def count_tokens(
        self,
        query: str | Any,
        passages: Sequence[str | Any],
    ) -> int:
        """Count all fully formatted pair tokens without running the model."""

        query_text = getattr(query, "text", query)
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("reranker query must be a non-empty string or QueryRecord")
        passage_texts = tuple(_passage_text(value) for value in passages)
        if any(not text.strip() for text in passage_texts):
            raise ValueError("reranker passages must be non-empty")
        if not passage_texts:
            return 0
        if self.tokenizer is None:
            raise RuntimeError("reranker tokenizer is not loaded")
        _rows, input_tokens = self._prepare_rows(query_text, passage_texts)
        return sum(input_tokens)

    def score_pairs(
        self,
        query: str | Any,
        passages: Sequence[str | Any],
    ) -> FloatArray:
        """Return ``yes`` probabilities in input order.

        ``query`` may be a :class:`QueryRecord`; its existing ``text`` is used
        verbatim, preserving native, cached-MT, and oracle conditions.
        """

        query_text = getattr(query, "text", query)
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("reranker query must be a non-empty string or QueryRecord")
        passage_texts = tuple(_passage_text(value) for value in passages)
        if any(not text.strip() for text in passage_texts):
            raise ValueError("reranker passages must be non-empty")
        if not passage_texts:
            self.last_stats = RerankerStats(0, (), 0.0, 0.0)
            return np.empty((0,), dtype=np.float32)
        if self.tokenizer is None or self.model is None:
            raise RuntimeError("reranker model and tokenizer are not loaded")

        started = time.perf_counter()
        rows, input_tokens = self._prepare_rows(query_text, passage_texts)
        # Every row has been tokenized and checked before the first model
        # invocation, so one over-limit pair cannot cause partial inference.
        order = list(range(len(rows)))
        if self.length_bucketed:
            order.sort(key=lambda index: (input_tokens[index], index))
        scores = [0.0] * len(rows)
        for start in range(0, len(order), self.batch_size):
            batch_indices = order[start : start + self.batch_size]
            batch_scores = self._run_model(
                _pad(self.tokenizer, [rows[index] for index in batch_indices])
            )
            for index, score in zip(batch_indices, batch_scores, strict=True):
                scores[index] = score
        elapsed = max(time.perf_counter() - started, np.finfo(float).tiny)
        self.last_stats = RerankerStats(
            pair_count=len(scores),
            input_tokens=input_tokens,
            elapsed_seconds=elapsed,
            pairs_per_second=len(scores) / elapsed,
        )
        result = np.asarray(scores, dtype=np.float32)
        if result.shape != (len(passage_texts),) or not np.isfinite(result).all():
            raise ValueError("reranker returned invalid scores")
        return result

    def _prepare_batch(
        self, query: str, passages: Sequence[str]
    ) -> tuple[Mapping[str, Any], tuple[int, ...]]:
        rows, lengths = self._prepare_rows(query, passages)
        return _pad(self.tokenizer, rows), lengths

    def _prepare_rows(
        self, query: str, passages: Sequence[str]
    ) -> tuple[list[list[int]], tuple[int, ...]]:
        formatted = [self.format_pair(query, passage) for passage in passages]
        tokenized = self.tokenizer(
            formatted,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            add_special_tokens=False,
        )
        if not isinstance(tokenized, Mapping) or "input_ids" not in tokenized:
            raise ValueError("reranker tokenizer did not return input_ids")
        prefix = _encode(self.tokenizer, OFFICIAL_PREFIX)
        suffix = _encode(self.tokenizer, OFFICIAL_SUFFIX)
        full_rows: list[list[int]] = []
        lengths: list[int] = []
        for row in tokenized["input_ids"]:
            ids = prefix + _as_int_list(row) + suffix
            length = len(ids)
            if length > self.max_input_tokens:
                raise ValueError(
                    "formatted input exceeds max_input_tokens "
                    f"({length} > {self.max_input_tokens}); truncation is disabled"
                )
            full_rows.append(ids)
            lengths.append(length)
        return full_rows, tuple(lengths)

    def _run_model(self, inputs: Mapping[str, Any]) -> list[float]:
        moved = {key: _move_to(value, self.device) for key, value in inputs.items()}
        # Qwen3 only needs the final position for its yes/no relevance score.
        # Avoid materializing vocabulary logits for every preceding token.
        result = _call_without_grad(self.model, moved, logits_to_keep=1)
        logits = (
            result.get("logits")
            if isinstance(result, Mapping)
            else getattr(result, "logits", result)
        )
        if logits is None:
            raise ValueError("reranker model output has no logits")
        shape = getattr(logits, "shape", None)
        if shape is None or len(shape) != 3:
            raise ValueError(
                "reranker model output must contain [batch, tokens, vocab]"
            )
        false_id = _token_id(self.tokenizer, "no")
        true_id = _token_id(self.tokenizer, "yes")
        if max(false_id, true_id) >= shape[2]:
            raise ValueError("reranker yes/no token IDs exceed model vocabulary")
        # Slice on the model device before conversion. Moving the complete
        # [batch, tokens, vocabulary] tensor to CPU can require gigabytes even
        # though reranking needs only these two final-token logits.
        selected = _to_numpy(logits[:, -1, [false_id, true_id]]).astype(
            np.float64, copy=False
        )
        selected -= np.max(selected, axis=1, keepdims=True)
        probabilities = np.exp(selected)
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        scores = probabilities[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError("reranker scores must be finite")
        return [float(value) for value in scores]


def _passage_text(value: str | Any) -> str:
    if isinstance(value, str):
        return value
    passage = getattr(value, "passage", value)
    text = getattr(passage, "text", None)
    if not isinstance(text, str):
        raise TypeError("reranker passages must be strings or Passage records")
    return text


def _infer_limit(value: Any) -> int | None:
    config = getattr(value, "config", value)
    for name in ("max_position_embeddings", "max_seq_len", "max_length"):
        item = getattr(config, name, None)
        if isinstance(item, int) and 0 < item < 10**8:
            return item
    item = getattr(value, "model_max_length", None)
    if isinstance(item, int) and 0 < item < 10**8:
        return item
    return None


def _encode(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return _as_int_list(encoded)


def _as_int_list(row: Any) -> list[int]:
    if hasattr(row, "detach"):
        row = row.detach().cpu().tolist()
    if hasattr(row, "tolist"):
        row = row.tolist()
    return [int(value) for value in row]


def _pad(tokenizer: Any, rows: list[list[int]]) -> Mapping[str, Any]:
    if hasattr(tokenizer, "pad"):
        try:
            import importlib.util

            tensor_kind = "pt" if importlib.util.find_spec("torch") else "np"
        except (ImportError, ModuleNotFoundError):
            tensor_kind = "np"
        return cast(
            Mapping[str, Any],
            tokenizer.pad(
                {"input_ids": rows},
                padding=True,
                return_tensors=tensor_kind,
            ),
        )
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    width = max(len(row) for row in rows)
    ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.int64)
    for index, row in enumerate(rows):
        ids[index, -len(row) :] = row
        mask[index, -len(row) :] = 1
    return MappingProxyType({"input_ids": ids, "attention_mask": mask})


def _token_id(tokenizer: Any, token: str) -> int:
    value = tokenizer.convert_tokens_to_ids(token)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"tokenizer has no valid {token!r} token ID")
    return int(value)


def _move_to(value: Any, device: str) -> Any:
    return value.to(device) if hasattr(value, "to") else value


def _call_without_grad(
    model: Any, inputs: Mapping[str, Any], **model_kwargs: Any
) -> Any:
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None or not any(hasattr(value, "detach") for value in inputs.values()):
        return model(**inputs, **model_kwargs)
    with torch.inference_mode():
        return model(**inputs, **model_kwargs)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


__all__ = [
    "OFFICIAL_INSTRUCTION",
    "OFFICIAL_PREFIX",
    "OFFICIAL_SUFFIX",
    "QwenReranker",
    "RerankerRuntime",
    "RerankerSpec",
    "RerankerStats",
    "load_reranker_registry",
    "resolve_reranker_runtime",
]
