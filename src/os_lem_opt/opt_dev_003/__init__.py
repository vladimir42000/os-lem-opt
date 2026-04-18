"""OPT-DEV-003 bounded geometry plus encoded source-position search package."""

from .config import (
    DEFAULT_SEARCH_CONFIG,
    DEFAULT_SOURCE_SLOT_SPECS,
    DEFAULT_SOURCE_SLOT_ID,
    PATCH_NAME,
    SearchConfig,
    SourcePositionSlotSpec,
)
from .search import CandidateEvaluation, SearchExecutionResult, run_bounded_mixed_search

__all__ = [
    "DEFAULT_SEARCH_CONFIG",
    "DEFAULT_SOURCE_SLOT_SPECS",
    "DEFAULT_SOURCE_SLOT_ID",
    "PATCH_NAME",
    "SearchConfig",
    "SourcePositionSlotSpec",
    "CandidateEvaluation",
    "SearchExecutionResult",
    "run_bounded_mixed_search",
]
