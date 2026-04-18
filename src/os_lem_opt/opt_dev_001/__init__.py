"""OPT-DEV-001 baseline score harness package."""

from .bridge import run_minimal_bridge, MinimalBridgePacket
from .score import ScoreResult, compute_score

__all__ = [
    "run_minimal_bridge",
    "MinimalBridgePacket",
    "ScoreResult",
    "compute_score",
]
