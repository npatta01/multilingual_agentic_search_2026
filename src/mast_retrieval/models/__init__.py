"""Embedding model protocols and revision-pinned model adapters."""

from mast_retrieval.models.base import EmbeddingModel, FloatArray, ModelSpec
from mast_retrieval.models.hf_embedding import (
    HFEmbeddingAdapter,
    HFEmbeddingModel,
    HuggingFaceEmbeddingModel,
    load_embedding_model,
    load_model_registry,
    resolve_hub_revision,
)

__all__ = [
    "EmbeddingModel",
    "FloatArray",
    "HFEmbeddingAdapter",
    "HFEmbeddingModel",
    "HuggingFaceEmbeddingModel",
    "ModelSpec",
    "load_embedding_model",
    "load_model_registry",
    "resolve_hub_revision",
]
