"""OPT-DEV-002 bounded scalar geometry search package."""

from .config import DEFAULT_SEARCH_CONFIG, PATCH_NAME, SearchConfig, SearchVariableSpec
from .search import CandidateEvaluation, SearchExecutionResult, run_bounded_geometry_search

__all__ = [
    "DEFAULT_SEARCH_CONFIG",
    "PATCH_NAME",
    "SearchConfig",
    "SearchVariableSpec",
    "CandidateEvaluation",
    "SearchExecutionResult",
    "run_bounded_geometry_search",
]
