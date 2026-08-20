"""Generic, revision-pinned Hugging Face embedding adapter.

The adapter intentionally imports Transformers and Torch only when a real model
is requested.  Unit tests can therefore provide tiny tokenizer/model doubles,
and metadata-only commands can resolve Hub commits without downloading weights.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from mast_retrieval.models.base import FloatArray, ModelSpec

_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DEFAULT_REGISTRY = Path("configs/models.toml")


def resolve_hub_revision(model_id: str, revision: str) -> str:
    """Resolve a Hub ref to an immutable commit before loading model files."""

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must not be empty")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("model revision must not be empty")
    if _COMMIT.fullmatch(revision):
        return revision
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - runtime dependency is present.
        raise RuntimeError(
            "huggingface_hub is required to resolve model revisions"
        ) from exc
    info = HfApi().model_info(model_id, revision=revision)
    resolved = getattr(info, "sha", None)
    if not isinstance(resolved, str) or not _COMMIT.fullmatch(resolved):
        raise ValueError(f"Hub did not return an immutable commit for {model_id}")
    return resolved


def load_model_registry(path: Path = _DEFAULT_REGISTRY) -> dict[str, ModelSpec]:
    """Load embedding entries from the TOML registry without loading weights."""

    try:
        with Path(path).open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"could not read model registry {path}: {exc}") from exc
    embeddings = raw.get("embeddings")
    if not isinstance(embeddings, dict) or not embeddings:
        raise ValueError("model registry has no embeddings table")
    result: dict[str, ModelSpec] = {}
    for name, value in embeddings.items():
        if not isinstance(name, str) or not isinstance(value, dict):
            raise ValueError("embedding registry entries are malformed")
        required = {"model_id", "revision"}
        missing = required - value.keys()
        if missing:
            raise ValueError(f"embedding {name} missing: {', '.join(sorted(missing))}")
        result[name] = ModelSpec(
            name=name,
            model_id=_string(value, "model_id", name),
            revision=_string(value, "revision", name),
            tokenizer_revision=_optional_string(value, "tokenizer_revision"),
            query_instruction=_optional_string(value, "query_instruction") or "",
            query_template=_optional_string(value, "query_template"),
            document_prefix=_optional_string(value, "document_prefix") or "",
            pooling=_pooling(value.get("pooling", "model_card"), name),
            normalize=_bool(value.get("normalize", True), "normalize", name),
            max_input_tokens=_optional_positive_int(
                value.get("max_input_tokens"), name
            ),
            dimension=_optional_positive_int(value.get("dimension"), name),
            inference_dtype=(
                _optional_string(value, "inference_dtype") or "model-default"
            ),
            batch_size=_optional_positive_int(value.get("batch_size"), name) or 8,
        )
    return result


def _string(value: Mapping[str, Any], field: str, name: str) -> str:
    item = value.get(field)
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"embedding {name} {field} must be a non-empty string")
    return item


def _optional_string(value: Mapping[str, Any], field: str) -> str | None:
    item = value.get(field)
    if item is None:
        return None
    if not isinstance(item, str):
        raise ValueError(f"{field} must be a string")
    return item


def _bool(value: Any, field: str, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"embedding {name} {field} must be a boolean")
    return value


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ValueError(f"embedding {name} max_input_tokens must be positive")
    return value


def _pooling(
    value: Any, name: str
) -> Literal["model_card", "last_token", "mean", "mean_pooling", "cls"]:
    allowed = {"model_card", "last_token", "mean", "mean_pooling", "cls"}
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"embedding {name} pooling must be one of {sorted(allowed)}")
    return cast(
        Literal["model_card", "last_token", "mean", "mean_pooling", "cls"],
        value,
    )


class HFEmbeddingModel:
    """Embed text with a model and tokenizer loaded at immutable revisions."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        *,
        tokenizer_revision: str | None = None,
        tokenizer: Any = None,
        model: Any = None,
        query_instruction: str = "",
        query_template: str | None = None,
        document_prefix: str = "",
        pooling: str = "model_card",
        normalize: bool = True,
        max_input_tokens: int | None = None,
        dimension: int | None = None,
        device: str | None = None,
        dtype: Any = None,
        inference_dtype: str = "model-default",
        batch_size: int = 8,
        model_revision: str | None = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must not be empty")
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("revision must not be empty")
        if type(normalize) is not bool:
            raise ValueError("normalize must be a boolean")
        if pooling not in {"model_card", "last_token", "mean", "mean_pooling", "cls"}:
            raise ValueError(f"unsupported pooling: {pooling}")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.model_id = model_id
        self.model_revision = model_revision or revision
        self.tokenizer_revision = tokenizer_revision or self.model_revision
        self.resolved_revision = self.model_revision
        self.resolved_tokenizer_revision = self.tokenizer_revision
        self.query_instruction = query_instruction
        self.query_template = query_template
        self.document_prefix = document_prefix
        self.pooling = pooling
        self.normalize = normalize
        self.device = device or "cpu"
        self.dtype = dtype
        self.inference_dtype = inference_dtype
        self.batch_size = batch_size
        self.tokenizer = tokenizer
        self.model = model
        self._dimension = dimension
        self._max_input_tokens = max_input_tokens
        if tokenizer is not None:
            self._max_input_tokens = self._max_input_tokens or _infer_token_limit(
                tokenizer
            )
        if model is not None:
            if hasattr(model, "to"):
                try:
                    model.to(self.device)
                except (RuntimeError, TypeError):
                    pass
            if hasattr(model, "eval"):
                model.eval()
            self._dimension = self._dimension or _infer_dimension(model)
            if max_input_tokens is None:
                self._max_input_tokens = self._max_input_tokens or _infer_token_limit(
                    model
                )
        if self._max_input_tokens is None:
            raise ValueError(
                "max_input_tokens must be provided or exposed by model/tokenizer"
            )

    @property
    def dimension(self) -> int:
        if self._dimension is None or self._dimension <= 0:
            raise ValueError("embedding dimension is unknown until model inference")
        return int(self._dimension)

    @property
    def max_input_tokens(self) -> int:
        return int(self._max_input_tokens)  # type: ignore[arg-type]

    @classmethod
    def from_pretrained(
        cls,
        spec: ModelSpec | str,
        *,
        registry_path: Path = _DEFAULT_REGISTRY,
        **kwargs: Any,
    ) -> HFEmbeddingModel:
        """Resolve both commits, then load tokenizer and model by commit hash."""

        if isinstance(spec, str):
            registry = load_model_registry(registry_path)
            try:
                spec = _lookup_spec(registry, spec)
            except KeyError:
                raise ValueError(f"unknown embedding model: {spec}") from None
        model_revision = resolve_hub_revision(spec.model_id, spec.revision)
        tokenizer_ref = spec.tokenizer_revision or spec.revision
        tokenizer_revision = resolve_hub_revision(spec.model_id, tokenizer_ref)
        try:
            from transformers import (  # type: ignore[import-not-found]
                AutoModel,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover - optional runtime dependency.
            raise RuntimeError(
                "transformers is required to load embedding models"
            ) from exc
        load_kwargs = {"trust_remote_code": True}
        tokenizer = AutoTokenizer.from_pretrained(
            spec.model_id, revision=tokenizer_revision, **load_kwargs
        )
        model_load_kwargs = dict(load_kwargs)
        requested_dtype = kwargs.get("dtype")
        if requested_dtype is not None:
            model_load_kwargs["torch_dtype"] = requested_dtype
        model = AutoModel.from_pretrained(
            spec.model_id, revision=model_revision, **model_load_kwargs
        )
        explicit_max = kwargs.pop("max_input_tokens", spec.max_input_tokens)
        instance = cls(
            spec.model_id,
            model_revision,
            tokenizer_revision=tokenizer_revision,
            tokenizer=tokenizer,
            model=model,
            query_instruction=spec.query_instruction,
            query_template=spec.query_template,
            document_prefix=spec.document_prefix,
            pooling=spec.pooling,
            normalize=spec.normalize,
            max_input_tokens=explicit_max,
            **kwargs,
        )
        instance.resolved_revision = model_revision
        instance.resolved_tokenizer_revision = tokenizer_revision
        return instance

    def embed_queries(self, texts: Sequence[str]) -> FloatArray:
        return self._embed(texts, is_query=True)

    def embed_passages(self, texts: Sequence[str]) -> FloatArray:
        return self._embed(texts, is_query=False)

    def _format_query(self, text: str) -> str:
        if self.query_instruction:
            if self.query_template:
                return self.query_template.format(
                    instruction=self.query_instruction,
                    text=text,
                    query=text,
                )
            return f"Instruct: {self.query_instruction}\nQuery: {text}"
        return text

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> FloatArray:
        values = list(texts)
        if any(not isinstance(text, str) for text in values):
            raise TypeError("embedding inputs must be strings")
        formatted = [
            self._format_query(text) if is_query else self.document_prefix + text
            for text in values
        ]
        if not formatted:
            dimension = self.dimension
            return np.empty((0, dimension), dtype=np.float32)
        if self.tokenizer is None or self.model is None:
            raise RuntimeError("model and tokenizer are not loaded")
        output_batches: list[FloatArray] = []
        for start in range(0, len(formatted), self.batch_size):
            batch = formatted[start : start + self.batch_size]
            tokens = self._tokenize(batch)
            self._assert_token_limit(tokens)
            output_batches.append(self._run_model(tokens))
        result = np.concatenate(output_batches, axis=0).astype(np.float32, copy=False)
        if result.ndim != 2 or result.shape[0] != len(values):
            raise ValueError("model returned an invalid embedding shape")
        if self._dimension is None:
            self._dimension = result.shape[1]
        elif result.shape[1] != self._dimension:
            raise ValueError("model returned inconsistent embedding dimension")
        if not np.isfinite(result).all():
            raise ValueError("embedding vectors must contain only finite values")
        return result

    def _tokenize(self, texts: Sequence[str]) -> Mapping[str, Any]:
        kwargs: dict[str, Any] = {
            "padding": True,
            "truncation": False,
            "return_attention_mask": True,
        }
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError:
            torch = None
        if torch is not None:
            kwargs["return_tensors"] = "pt"
        result = self.tokenizer(texts, **kwargs)
        if not isinstance(result, Mapping) or "input_ids" not in result:
            raise ValueError("tokenizer did not return input_ids")
        return result

    def _assert_token_limit(self, tokens: Mapping[str, Any]) -> None:
        mask = tokens.get("attention_mask")
        if mask is None:
            ids = tokens["input_ids"]
            lengths = [len(row) for row in ids]
        else:
            lengths = _row_lengths(mask)
        if lengths and max(lengths) > self.max_input_tokens:
            raise ValueError(
                "formatted input exceeds max_input_tokens "
                f"({max(lengths)} > {self.max_input_tokens}); truncation is disabled"
            )

    def _run_model(self, tokens: Mapping[str, Any]) -> FloatArray:
        inputs = {key: _move_to(value, self.device) for key, value in tokens.items()}
        result = _call_without_grad(self.model, inputs)
        hidden = _last_hidden_state(result)
        pooled = _pool(hidden, inputs.get("attention_mask"), self.pooling)
        result = _to_numpy_float32(pooled)
        if self.normalize:
            # Normalize after conversion so low-precision inference (for
            # example BF16 on CUDA) does not leave quantization error in the
            # float32 vectors consumed by the retrieval scorer.
            result = cast(FloatArray, _normalize(result))
        return result


def _lookup_spec(registry: Mapping[str, ModelSpec], name: str) -> ModelSpec:
    if name in registry:
        return registry[name]
    normalized = name.lower().replace("-", "_")
    for key, spec in registry.items():
        if key.lower().replace("-", "_") == normalized:
            return spec
    aliases = {
        "qwen3_embedding_8b": "qwen3_8b",
        "harrier_embedding_0_6b": "harrier_0_6b",
        "octen_embedding_8b": "octen_8b",
        "qwen_indic_v1": "qwen_indic_v1",
    }
    if normalized in aliases and aliases[normalized] in registry:
        return registry[aliases[normalized]]
    raise KeyError(name)


def resolve_embedding_model_spec(
    name: str, registry: Mapping[str, ModelSpec]
) -> ModelSpec:
    """Resolve a registry key or supported CLI alias to one model spec."""

    return _lookup_spec(registry, name)


def load_embedding_model(
    model_name: str,
    *,
    registry_path: Path = _DEFAULT_REGISTRY,
    **kwargs: Any,
) -> HFEmbeddingModel:
    """Convenience constructor used by the CLI and smoke tests."""

    spec = _lookup_spec(load_model_registry(registry_path), model_name)
    kwargs.setdefault("batch_size", spec.batch_size)
    kwargs.setdefault("inference_dtype", spec.inference_dtype)
    if spec.inference_dtype != "model-default" and "dtype" not in kwargs:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - real model runtime only.
            raise RuntimeError(
                "torch is required for a pinned embedding inference dtype"
            ) from exc
        dtype = getattr(torch, spec.inference_dtype, None)
        if dtype is None:
            raise ValueError(
                f"unsupported embedding inference dtype: {spec.inference_dtype}"
            )
        kwargs["dtype"] = dtype
    return HFEmbeddingModel.from_pretrained(spec, **kwargs)


def _infer_dimension(value: Any) -> int | None:
    config = getattr(value, "config", value)
    for name in ("hidden_size", "embedding_size", "embedding_dim", "dim"):
        item = getattr(config, name, None)
        if isinstance(item, int) and item > 0:
            return item
    return None


def _infer_token_limit(value: Any) -> int | None:
    config = getattr(value, "config", value)
    for name in ("max_position_embeddings", "max_seq_len", "max_length"):
        item = getattr(config, name, None)
        if isinstance(item, int) and 0 < item < 10**8:
            return item
    item = getattr(value, "model_max_length", None)
    if isinstance(item, int) and 0 < item < 10**8:
        return item
    return None


def _row_lengths(mask: Any) -> list[int]:
    if hasattr(mask, "sum"):
        values = mask.sum(dim=-1) if hasattr(mask, "dim") else mask.sum(axis=-1)
        if hasattr(values, "detach"):
            values = values.detach().cpu().tolist()
        return [int(value) for value in np.asarray(values).reshape(-1)]
    return [int(np.asarray(row).sum()) for row in mask]


def _move_to(value: Any, device: str) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    return value


def _call_without_grad(model: Any, inputs: Mapping[str, Any]) -> Any:
    try:
        import torch
    except ImportError:
        torch = None
    if torch is None or not any(hasattr(value, "detach") for value in inputs.values()):
        return model(**inputs)
    with torch.inference_mode():
        return model(**inputs)


def _last_hidden_state(result: Any) -> Any:
    if isinstance(result, Mapping):
        for key in ("last_hidden_state", "hidden_states"):
            if key in result:
                result = result[key]
                break
    elif hasattr(result, "last_hidden_state"):
        result = result.last_hidden_state
    elif isinstance(result, (tuple, list)):
        result = result[0]
    if not hasattr(result, "ndim") or result.ndim != 3:
        raise ValueError("model output must contain [batch, tokens, dimension]")
    return result


def _pool(hidden: Any, attention_mask: Any, pooling: str) -> Any:
    mode = "last_token" if pooling == "model_card" else pooling
    if mode == "cls":
        return hidden[:, 0, :]
    if attention_mask is None:
        if mode in {"mean", "mean_pooling"}:
            return (
                hidden.mean(axis=1)
                if isinstance(hidden, np.ndarray)
                else hidden.mean(dim=1)
            )
        return hidden[:, -1, :]
    if mode in {"mean", "mean_pooling"}:
        mask = _expand_mask(attention_mask, hidden)
        if isinstance(hidden, np.ndarray):
            return (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    lengths = _row_lengths(attention_mask)
    if isinstance(hidden, np.ndarray):
        mask_array = np.asarray(attention_mask)
        left_padded = bool(mask_array.shape[1] and np.all(mask_array[:, -1] == 1))
        indexes = (
            [int(np.flatnonzero(row)[-1]) for row in mask_array]
            if left_padded
            else [max(length - 1, 0) for length in lengths]
        )
        return np.asarray(
            [hidden[index, position, :] for index, position in enumerate(indexes)]
        )
    import torch

    left_padded = bool(attention_mask[:, -1].sum() == attention_mask.shape[0])
    indexes = torch.as_tensor(
        [
            hidden.shape[1] - 1 if left_padded else max(length - 1, 0)
            for length in lengths
        ],
        device=hidden.device,
    )
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), indexes, :]


def _expand_mask(mask: Any, hidden: Any) -> Any:
    if isinstance(hidden, np.ndarray):
        return np.asarray(mask, dtype=hidden.dtype)[..., None]
    return mask.to(dtype=hidden.dtype).unsqueeze(-1)


def _normalize(values: Any) -> Any:
    if isinstance(values, np.ndarray):
        norms = np.linalg.norm(values, axis=-1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError("cannot normalize zero or non-finite embedding vectors")
        return values / norms
    import torch

    norms = torch.linalg.vector_norm(values, dim=-1, keepdim=True)
    if bool(torch.any(norms == 0)) or not bool(torch.isfinite(norms).all()):
        raise ValueError("cannot normalize zero or non-finite embedding vectors")
    return values / norms


def _to_numpy_float32(values: Any) -> FloatArray:
    if hasattr(values, "detach"):
        # NumPy cannot consume torch.bfloat16 tensors directly.  Cast before
        # moving to CPU so BF16 inference remains usable on CUDA workers.
        values = values.detach().float().cpu().numpy()
    return np.asarray(values, dtype=np.float32)


HFEmbeddingAdapter = HFEmbeddingModel
HuggingFaceEmbeddingModel = HFEmbeddingModel

__all__ = [
    "HFEmbeddingAdapter",
    "HFEmbeddingModel",
    "HuggingFaceEmbeddingModel",
    "load_embedding_model",
    "load_model_registry",
    "resolve_hub_revision",
    "resolve_embedding_model_spec",
]
