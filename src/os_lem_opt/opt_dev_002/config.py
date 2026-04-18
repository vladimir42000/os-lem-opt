from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PATCH_NAME = "opt-dev-002-bounded-geometry-search"
DEFAULT_SEARCH_BUDGET = 12
DEFAULT_RANDOM_SEED = 20260418


@dataclass(frozen=True)
class SearchVariableSpec:
    name: str
    normalized_min: float
    normalized_max: float
    element_id: str
    field_name: str
    physical_lower: float
    physical_upper: float
    physical_unit: str
    baseline_physical: float

    @property
    def model_field_path(self) -> str:
        return f"elements[id={self.element_id}].{self.field_name}"

    @property
    def baseline_normalized(self) -> float:
        return self.physical_to_normalized(self.baseline_physical)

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
            "element_id": self.element_id,
            "field_name": self.field_name,
            "model_field_path": self.model_field_path,
            "physical_lower": float(self.physical_lower),
            "physical_upper": float(self.physical_upper),
            "physical_unit": self.physical_unit,
            "baseline_physical": float(self.baseline_physical),
            "baseline_normalized": float(self.baseline_normalized),
            "mapping_rule": "linear",
        }


@dataclass(frozen=True)
class SearchConfig:
    variable_specs: tuple[SearchVariableSpec, ...]
    budget: int
    random_seed: int
    explicit_normalized_candidates: tuple[tuple[float, ...], ...] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "patch_name": PATCH_NAME,
            "budget": int(self.budget),
            "random_seed": int(self.random_seed),
            "variables": [spec.as_dict() for spec in self.variable_specs],
            "explicit_normalized_candidates": [list(row) for row in self.explicit_normalized_candidates] if self.explicit_normalized_candidates is not None else None,
        }


DEFAULT_VARIABLE_SPECS = (
    SearchVariableSpec(
        name="throat_chamber_length_n",
        normalized_min=0.0,
        normalized_max=1.0,
        element_id="throat_chamber",
        field_name="length",
        physical_lower=3.0,
        physical_upper=12.0,
        physical_unit="cm",
        baseline_physical=6.0,
    ),
    SearchVariableSpec(
        name="horn_seg1_length_n",
        normalized_min=0.0,
        normalized_max=1.0,
        element_id="horn_seg1",
        field_name="length",
        physical_lower=70.0,
        physical_upper=110.0,
        physical_unit="cm",
        baseline_physical=87.7,
    ),
    SearchVariableSpec(
        name="horn_seg2_length_n",
        normalized_min=0.0,
        normalized_max=1.0,
        element_id="horn_seg2",
        field_name="length",
        physical_lower=20.0,
        physical_upper=45.0,
        physical_unit="cm",
        baseline_physical=30.9,
    ),
)

DEFAULT_SEARCH_CONFIG = SearchConfig(
    variable_specs=DEFAULT_VARIABLE_SPECS,
    budget=DEFAULT_SEARCH_BUDGET,
    random_seed=DEFAULT_RANDOM_SEED,
)
