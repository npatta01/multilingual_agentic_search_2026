"""Supported interface for corpus-grounded research runs."""

from mast_retrieval.research.bundle import (
    RetrievalBundleManifest,
    build_retrieval_bundle,
    build_retrieval_bundle_from_cache_directory,
    restore_retrieval_bundle,
)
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
from mast_retrieval.research.runner import ResearchRunner

__all__ = [
    "QuerySelector",
    "ResearchCaseResult",
    "ResearchConfig",
    "ResearchPreflight",
    "ResearchRunResult",
    "ResearchRunner",
    "RetrievalBundleManifest",
    "build_retrieval_bundle",
    "build_retrieval_bundle_from_cache_directory",
    "load_research_config",
    "restore_retrieval_bundle",
]
