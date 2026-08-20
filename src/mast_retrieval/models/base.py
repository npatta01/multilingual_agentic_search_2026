"""Small, dependency-light interfaces shared by embedding implementations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float32]


class EmbeddingModel(Protocol):
    """The narrow interface consumed by artifact writing and search."""

    dimension: int
    max_input_tokens: int

    def embed_queries(self, texts: Sequence[str]) -> FloatArray:
        """Embed query texts in stable input order."""

    def embed_passages(self, texts: Sequence[str]) -> FloatArray:
        """Embed passage texts in stable input order."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One embedding entry from the model registry.

    The registry may use a mutable Hub ref such as ``main``.  The adapter
    resolves that ref before loading anything and stores the resulting commit
    hashes on the instantiated model and embedding manifest.
    """

    name: str
    model_id: str
    revision: str
    tokenizer_revision: str | None = None
    query_instruction: str = ""
    query_template: str | None = None
    document_prefix: str = ""
    pooling: Literal["model_card", "last_token", "mean", "mean_pooling", "cls"] = (
        "model_card"
    )
    normalize: bool = True
    max_input_tokens: int | None = None
    dimension: int | None = None
    inference_dtype: str = "model-default"
    batch_size: int = 8
