from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from os_lem_opt.opt_dev_004.config import (
    DEFAULT_RESONATOR_SLOT_SPEC,
    DEFAULT_RESONATOR_VARIABLE_SPECS,
    ResonatorSlotSpec,
    ResonatorVariableSpec,
)

PATCH_NAME = "fix-opt-dev-006-consume-gdn13-cone-excursion-surface-gated-rerun"
REAL_EXAMPLE_BASENAME = "AiyTQWTc.txt"
ACCEPTED_OSLEM_COMMIT_SHORT = "04a826e"
ACCEPTED_GDN13_CASE_ID = "gdn13_offset_tqwt"
ACCEPTED_SPL_OBSERVABLE = "spl_total_diagnostic"
ACCEPTED_IMPEDANCE_OBSERVABLE = "abs(zin_complex_ohm) electrical impedance magnitude Ze"
ACCEPTED_CONE_EXCURSION_CONVENTION = "abs(cone_displacement_m) * 1e3"
ACCEPTED_SPL_REFERENCE = "HornResp SPL column"
ACCEPTED_SOLVER_CALLABLE = "os_lem.api.run_simulation"
ACCEPTED_OWNER = "os-lem"
DEFAULT_RANDOM_SEED = 20260423
DEFAULT_SEARCH_BUDGET = 24
MAX_SEARCH_BUDGET = 24
FIXED_SOURCE_POSITION_SLOT = "throat_slot"
BASELINE_RESONATOR_ABSENT = True
OPTIONAL_RESONATOR_SLOT_ID = DEFAULT_RESONATOR_SLOT_SPEC.slot_id
PROBLEM_REGION_LOW_HZ = 260.0
PROBLEM_REGION_HIGH_HZ = 340.0

# Checkpoint metadata only.  This repair does not normalize a real example in
# OPT; it consumes os-lem-owned model_dict and frequencies_hz from the 04a826e
# packet before running the already accepted single optional resonator surface.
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
            "normalization_convention": "checkpoint metadata only; repaired run consumes os-lem-owned normalized model packet and cone-excursion and performs no OPT-owned normalization",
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
