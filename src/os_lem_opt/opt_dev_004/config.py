from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from os_lem_opt.opt_dev_002.config import SearchVariableSpec
from os_lem_opt.opt_dev_003.config import DEFAULT_SEARCH_CONFIG as DEFAULT_NON_RESONATOR_SEARCH_CONFIG
from os_lem_opt.opt_dev_003.config import SearchConfig as NonResonatorSearchConfig
from os_lem_opt.opt_dev_003.config import SourcePositionSlotSpec

PATCH_NAME = "opt-dev-004-optional-single-resonator-stage"
DEFAULT_ENABLED_SEARCH_BUDGET = 24
MAX_TOTAL_CANDIDATE_EVALUATIONS = 48
DEFAULT_RANDOM_SEED = 20260420
DEFAULT_RESONATOR_SLOT_ID = "bend_resonator_slot"


@dataclass(frozen=True)
class ResonatorVariableSpec:
    name: str
    normalized_min: float
    normalized_max: float
    physical_lower: float
    physical_upper: float
    physical_unit: str
    enabled_baseline_physical: float
    mapping_paths: tuple[str, ...]

    def physical_to_normalized(self, value: float) -> float:
        if self.physical_upper <= self.physical_lower:
            raise ValueError(f"invalid physical bounds for {self.name}")
        span = self.physical_upper - self.physical_lower
        return self.normalized_min + (float(value) - self.physical_lower) * (self.normalized_max - self.normalized_min) / span

    def normalized_to_physical(self, value: float) -> float:
        norm = float(value)
        if norm < self.normalized_min or norm > self.normalized_max:
            raise ValueError(f"normalized value for {self.name} outside bounds: {norm}")
        span = self.normalized_max - self.normalized_min
        if span <= 0.0:
            raise ValueError(f"invalid normalized bounds for {self.name}")
        ratio = (norm - self.normalized_min) / span
        return self.physical_lower + ratio * (self.physical_upper - self.physical_lower)

    def format_physical(self, value: float) -> str:
        return f"{float(value):.2f} {self.physical_unit}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "normalized_min": float(self.normalized_min),
            "normalized_max": float(self.normalized_max),
            "physical_lower": float(self.physical_lower),
            "physical_upper": float(self.physical_upper),
            "physical_unit": self.physical_unit,
            "enabled_baseline_physical": float(self.enabled_baseline_physical),
            "mapping_paths": list(self.mapping_paths),
            "mapping_rule": "linear",
        }


@dataclass(frozen=True)
class ResonatorSlotSpec:
    slot_id: str
    attach_node: str
    waveguide_id: str
    waveguide_node_b: str
    radiator_id: str
    meaning: str
    preserved_invariants: tuple[str, ...]

    @property
    def mapping_surface(self) -> dict[str, str]:
        return {
            "elements[+].id": f"{self.waveguide_id},{self.radiator_id}",
            "elements[+].attach_node": self.attach_node,
            "elements[+].waveguide_node_b": self.waveguide_node_b,
            "observations[id=spl_total].terms[+]": self.radiator_id,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "attach_node": self.attach_node,
            "waveguide_id": self.waveguide_id,
            "waveguide_node_b": self.waveguide_node_b,
            "radiator_id": self.radiator_id,
            "meaning": self.meaning,
            "mapping_surface": dict(self.mapping_surface),
            "preserved_invariants": list(self.preserved_invariants),
        }


@dataclass(frozen=True)
class SearchConfig:
    geometry_variable_specs: tuple[SearchVariableSpec, ...]
    source_slot_specs: tuple[SourcePositionSlotSpec, ...]
    baseline_source_slot_id: str
    disabled_anchor_config: NonResonatorSearchConfig
    resonator_enabled_values: tuple[int, int]
    resonator_slot_spec: ResonatorSlotSpec
    resonator_variable_specs: tuple[ResonatorVariableSpec, ...]
    enabled_budget: int
    random_seed: int
    enabled_explicit_candidates: tuple[tuple[tuple[float, ...], str, tuple[float, ...]], ...] | None = None

    def __post_init__(self) -> None:
        if self.resonator_enabled_values != (0, 1):
            raise ValueError("resonator_enabled legal values must be exactly (0, 1)")
        if not (1 <= len(self.resonator_variable_specs) <= 3):
            raise ValueError("resonator parameter set must contain between 1 and 3 parameters")
        disabled_attempted = int(self.disabled_anchor_config.budget)
        enabled_attempted = int(self.enabled_budget if self.enabled_explicit_candidates is None else len(self.enabled_explicit_candidates))
        if disabled_attempted + enabled_attempted > MAX_TOTAL_CANDIDATE_EVALUATIONS:
            raise ValueError("combined disabled + enabled candidate evaluations exceed MAX_TOTAL_CANDIDATE_EVALUATIONS")

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_name": PATCH_NAME,
            "geometry_variables": [spec.as_dict() for spec in self.geometry_variable_specs],
            "source_position_slots": [spec.as_dict() for spec in self.source_slot_specs],
            "baseline_source_slot_id": self.baseline_source_slot_id,
            "resonator_enabled": {
                "name": "resonator_enabled",
                "legal_values": list(self.resonator_enabled_values),
                "meaning": {"0": "disabled", "1": "enabled"},
            },
            "resonator_slot": self.resonator_slot_spec.as_dict(),
            "resonator_parameters": [spec.as_dict() for spec in self.resonator_variable_specs],
            "disabled_anchor_budget": int(self.disabled_anchor_config.budget),
            "enabled_budget": int(self.enabled_budget),
            "random_seed": int(self.random_seed),
            "enabled_explicit_candidates": [
                {
                    "geometry_normalized_values": list(geometry_values),
                    "source_position_slot": slot_id,
                    "resonator_normalized_values": list(res_values),
                }
                for geometry_values, slot_id, res_values in self.enabled_explicit_candidates
            ] if self.enabled_explicit_candidates is not None else None,
        }


_COMMON_RESONATOR_INVARIANTS = (
    "same fixed template only",
    "same one-driver semantics",
    "same existing template path plus one predeclared optional side branch slot only",
    "same bridge output contract",
    "no second resonator",
    "no arbitrary placement",
)

DEFAULT_RESONATOR_SLOT_SPEC = ResonatorSlotSpec(
    slot_id=DEFAULT_RESONATOR_SLOT_ID,
    attach_node="bend",
    waveguide_id="opt_res_pipe",
    waveguide_node_b="opt_res_mouth",
    radiator_id="opt_res_rad",
    meaning="one optional predeclared side-branch resonator attached at the accepted bend node only",
    preserved_invariants=_COMMON_RESONATOR_INVARIANTS,
)

DEFAULT_RESONATOR_VARIABLE_SPECS = (
    ResonatorVariableSpec(
        name="resonator_length_n",
        normalized_min=0.0,
        normalized_max=1.0,
        physical_lower=10.0,
        physical_upper=60.0,
        physical_unit="cm",
        enabled_baseline_physical=28.0,
        mapping_paths=("elements[id=opt_res_pipe].length",),
    ),
    ResonatorVariableSpec(
        name="resonator_area_n",
        normalized_min=0.0,
        normalized_max=1.0,
        physical_lower=6.0,
        physical_upper=28.0,
        physical_unit="cm2",
        enabled_baseline_physical=12.0,
        mapping_paths=(
            "elements[id=opt_res_pipe].area_start",
            "elements[id=opt_res_pipe].area_end",
            "elements[id=opt_res_rad].area",
        ),
    ),
)

DEFAULT_SEARCH_CONFIG = SearchConfig(
    geometry_variable_specs=DEFAULT_NON_RESONATOR_SEARCH_CONFIG.geometry_variable_specs,
    source_slot_specs=DEFAULT_NON_RESONATOR_SEARCH_CONFIG.source_slot_specs,
    baseline_source_slot_id=DEFAULT_NON_RESONATOR_SEARCH_CONFIG.baseline_source_slot_id,
    disabled_anchor_config=DEFAULT_NON_RESONATOR_SEARCH_CONFIG,
    resonator_enabled_values=(0, 1),
    resonator_slot_spec=DEFAULT_RESONATOR_SLOT_SPEC,
    resonator_variable_specs=DEFAULT_RESONATOR_VARIABLE_SPECS,
    enabled_budget=DEFAULT_ENABLED_SEARCH_BUDGET,
    random_seed=DEFAULT_RANDOM_SEED,
)
