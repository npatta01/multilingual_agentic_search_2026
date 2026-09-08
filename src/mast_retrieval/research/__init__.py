"""Supported interface for corpus-grounded research runs."""

from mast_retrieval.research.config import (
    QuerySelector,
    ResearchConfig,
    load_research_config,
)

__all__ = ["QuerySelector", "ResearchConfig", "load_research_config"]
