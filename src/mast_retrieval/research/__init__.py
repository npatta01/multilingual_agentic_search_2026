"""Supported interface for corpus-grounded research runs."""

from mast_retrieval.research.config import (
    QuerySelector,
    ResearchConfig,
    load_research_config,
)
from mast_retrieval.research.contracts import (
    ResearchCaseResult,
    ResearchPreflight,
    ResearchRunResult,
)

__all__ = [
    "QuerySelector",
    "ResearchCaseResult",
    "ResearchConfig",
    "ResearchPreflight",
    "ResearchRunResult",
    "load_research_config",
]
