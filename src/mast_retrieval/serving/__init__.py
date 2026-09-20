"""Small HTTP serving layer for one immutable corpus release."""

from mast_retrieval.serving.config import (
    ServingConfig,
    load_serving_config,
    resolve_search_options,
)
from mast_retrieval.serving.contracts import ReadRequest, SearchRequest
from mast_retrieval.serving.release import build_serving_release, load_serving_release
from mast_retrieval.serving.service import RetrievalService

__all__ = [
    "ReadRequest",
    "RetrievalService",
    "SearchRequest",
    "ServingConfig",
    "build_serving_release",
    "load_serving_config",
    "load_serving_release",
    "resolve_search_options",
]
