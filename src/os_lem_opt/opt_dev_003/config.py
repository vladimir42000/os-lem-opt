from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from os_lem_opt.opt_dev_002.config import DEFAULT_VARIABLE_SPECS, SearchVariableSpec

PATCH_NAME = "opt-dev-003-geometry-plus-source-position-search"
DEFAULT_SEARCH_BUDGET = 24
MAX_SEARCH_BUDGET = 36
DEFAULT_RANDOM_SEED = 20260419
DEFAULT_SOURCE_SLOT_ID = "rear_slot"


@dataclass(frozen=True)
class SourcePositionSlotSpec:
    slot_id: str
    driver_node_rear: str
    meaning: str
    preserved_invariants: tuple[str, ...]

    @property
    def mapping_surface(self) -> dict[str, str]:
        return {"driver.node_rear": self.driver_node_rear}

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "meaning": self.meaning,
            "mapping_surface": dict(self.mapping_surface),
            "preserved_invariants": list(self.preserved_invariants),
        }


@dataclass(frozen=True)
class SearchConfig:
    geometry_variable_specs: tuple[SearchVariableSpec, ...]
    source_slot_specs: tuple[SourcePositionSlotSpec, ...]
    baseline_source_slot_id: str
    budget: int
    random_seed: int
    explicit_candidates: tuple[tuple[tuple[float, ...], str], ...] | None = None

    def __post_init__(self) -> None:
        if not (2 <= len(self.source_slot_specs) <= 5):
            raise ValueError("source slot legal set must contain between 2 and 5 slots")
        if self.budget < 0 or self.budget > MAX_SEARCH_BUDGET:
            raise ValueError(f"budget must be between 0 and {MAX_SEARCH_BUDGET}")
        slot_ids = {spec.slot_id for spec in self.source_slot_specs}
        if self.baseline_source_slot_id not in slot_ids:
            raise ValueError("baseline source slot id must be present in source_slot_specs")

    def slot_spec_by_id(self, slot_id: str) -> SourcePositionSlotSpec:
        for spec in self.source_slot_specs:
            if spec.slot_id == slot_id:
                return spec
        raise KeyError(slot_id)

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_name": PATCH_NAME,
            "budget": int(self.budget),
            "random_seed": int(self.random_seed),
            "baseline_source_slot_id": self.baseline_source_slot_id,
            "geometry_variables": [spec.as_dict() for spec in self.geometry_variable_specs],
            "source_position_slots": [spec.as_dict() for spec in self.source_slot_specs],
            "explicit_candidates": [
                {"geometry_normalized_values": list(geometry_values), "source_position_slot": slot_id}
                for geometry_values, slot_id in self.explicit_candidates
            ] if self.explicit_candidates is not None else None,
        }


_COMMON_INVARIANTS = (
    "same fixed template only",
    "same one-driver semantics",
    "same existing node set only",
    "same radiator semantics",
    "same bridge output contract",
    "no new elements or branches",
)

DEFAULT_SOURCE_SLOT_SPECS = (
    SourcePositionSlotSpec(
        slot_id="rear_slot",
        driver_node_rear="rear",
        meaning="baseline rear-node injection at the accepted template rear chamber entrance",
        preserved_invariants=_COMMON_INVARIANTS,
    ),
    SourcePositionSlotSpec(
        slot_id="throat_slot",
        driver_node_rear="throat",
        meaning="encoded legal tap at the accepted fixed-template throat node using the existing node set only",
        preserved_invariants=_COMMON_INVARIANTS,
    ),
    SourcePositionSlotSpec(
        slot_id="bend_slot",
        driver_node_rear="bend",
        meaning="encoded legal tap at the accepted fixed-template bend node using the existing node set only",
        preserved_invariants=_COMMON_INVARIANTS,
    ),
)

DEFAULT_SEARCH_CONFIG = SearchConfig(
    geometry_variable_specs=DEFAULT_VARIABLE_SPECS,
    source_slot_specs=DEFAULT_SOURCE_SLOT_SPECS,
    baseline_source_slot_id=DEFAULT_SOURCE_SLOT_ID,
    budget=DEFAULT_SEARCH_BUDGET,
    random_seed=DEFAULT_RANDOM_SEED,
)
