from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from os_lem_opt.opt_dev_004.config import (
    DEFAULT_RESONATOR_SLOT_SPEC,
    DEFAULT_RESONATOR_VARIABLE_SPECS,
    ResonatorSlotSpec,
    ResonatorVariableSpec,
)

PATCH_NAME = "opt-dev-006-real-example-single-resonator-poc"
REAL_EXAMPLE_BASENAME = "AiyTQWT.txt"
DEFAULT_RANDOM_SEED = 20260423
DEFAULT_SEARCH_BUDGET = 24
MAX_SEARCH_BUDGET = 24
FIXED_SOURCE_POSITION_SLOT = "throat_slot"
BASELINE_RESONATOR_ABSENT = True
OPTIONAL_RESONATOR_SLOT_ID = DEFAULT_RESONATOR_SLOT_SPEC.slot_id
PROBLEM_REGION_LOW_HZ = 260.0
PROBLEM_REGION_HIGH_HZ = 340.0
ACCEPTED_NODE_MAPPING = {
    "S1": "rear",
    "S2": "throat",
    "S3": "mouth",
}
ACCEPTED_DOWNSTREAM_SPLIT_RATIO = 87.7 / (87.7 + 30.9)


@dataclass(frozen=True)
class RealExampleNormalizationConfig:
    source_slot_id: str
    node_mapping: dict[str, str]
    optional_resonator_slot_id: str
    downstream_split_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_slot_id": self.source_slot_id,
            "node_mapping": dict(self.node_mapping),
            "baseline_resonator": "absent",
            "optional_resonator_slot_id": self.optional_resonator_slot_id,
            "downstream_split_ratio": float(self.downstream_split_ratio),
            "normalization_convention": "downstream S2->S3 split into horn_seg1 + horn_seg2 by accepted downstream split ratio",
        }


@dataclass(frozen=True)
class RealExamplePOCConfig:
    random_seed: int
    search_budget: int
    source_slot_id: str
    normalization: RealExampleNormalizationConfig
    resonator_slot_spec: ResonatorSlotSpec
    resonator_variable_specs: tuple[ResonatorVariableSpec, ...]

    def __post_init__(self) -> None:
        if self.search_budget < 1 or self.search_budget > MAX_SEARCH_BUDGET:
            raise ValueError(f"search_budget must be between 1 and {MAX_SEARCH_BUDGET}")
        if not (1 <= len(self.resonator_variable_specs) <= 3):
            raise ValueError("resonator parameter set must contain between 1 and 3 parameters")

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_name": PATCH_NAME,
            "random_seed": int(self.random_seed),
            "search_budget": int(self.search_budget),
            "source_slot_id": self.source_slot_id,
            "normalization": self.normalization.as_dict(),
            "resonator_slot": self.resonator_slot_spec.as_dict(),
            "resonator_parameters": [spec.as_dict() for spec in self.resonator_variable_specs],
        }


DEFAULT_NORMALIZATION_CONFIG = RealExampleNormalizationConfig(
    source_slot_id=FIXED_SOURCE_POSITION_SLOT,
    node_mapping=ACCEPTED_NODE_MAPPING,
    optional_resonator_slot_id=OPTIONAL_RESONATOR_SLOT_ID,
    downstream_split_ratio=ACCEPTED_DOWNSTREAM_SPLIT_RATIO,
)

DEFAULT_POC_CONFIG = RealExamplePOCConfig(
    random_seed=DEFAULT_RANDOM_SEED,
    search_budget=DEFAULT_SEARCH_BUDGET,
    source_slot_id=FIXED_SOURCE_POSITION_SLOT,
    normalization=DEFAULT_NORMALIZATION_CONFIG,
    resonator_slot_spec=DEFAULT_RESONATOR_SLOT_SPEC,
    resonator_variable_specs=DEFAULT_RESONATOR_VARIABLE_SPECS,
)
