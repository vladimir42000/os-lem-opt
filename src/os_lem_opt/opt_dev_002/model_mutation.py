from __future__ import annotations

from copy import deepcopy
from typing import Any

from .config import SearchVariableSpec


class ModelFieldMappingError(RuntimeError):
    """Raised when a declared search-variable mapping cannot be applied cleanly."""


def _find_element(model_dict: dict[str, Any], element_id: str) -> dict[str, Any]:
    elements = model_dict.get("elements")
    if not isinstance(elements, list):
        raise ModelFieldMappingError("model_dict['elements'] must be a list")
    for element in elements:
        if isinstance(element, dict) and element.get("id") == element_id:
            return element
    raise ModelFieldMappingError(f"missing element id in baseline model: {element_id}")


def parse_physical_scalar(raw_value: Any, expected_unit: str) -> float:
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    if not isinstance(raw_value, str):
        raise ModelFieldMappingError(f"cannot parse physical scalar from {type(raw_value)!r}")
    parts = raw_value.strip().split()
    if not parts:
        raise ModelFieldMappingError("empty physical scalar string")
    try:
        value = float(parts[0])
    except ValueError as exc:  # pragma: no cover - defensive path
        raise ModelFieldMappingError(f"could not parse numeric value from {raw_value!r}") from exc
    if len(parts) > 1 and expected_unit and parts[1] != expected_unit:
        raise ModelFieldMappingError(f"expected unit {expected_unit!r}, found {parts[1]!r} in {raw_value!r}")
    return value


def read_declared_baseline_value(model_dict: dict[str, Any], spec: SearchVariableSpec) -> float:
    element = _find_element(model_dict, spec.element_id)
    if spec.field_name not in element:
        raise ModelFieldMappingError(f"missing field {spec.field_name!r} on {spec.element_id!r}")
    return parse_physical_scalar(element[spec.field_name], spec.physical_unit)


def validate_baseline_model_fields(model_dict: dict[str, Any], variable_specs: tuple[SearchVariableSpec, ...]) -> None:
    for spec in variable_specs:
        observed = read_declared_baseline_value(model_dict, spec)
        if abs(observed - spec.baseline_physical) > 1.0e-6:
            raise ModelFieldMappingError(
                f"baseline mismatch for {spec.model_field_path}: expected {spec.baseline_physical}, found {observed}"
            )


def apply_normalized_candidate(
    baseline_model: dict[str, Any],
    variable_specs: tuple[SearchVariableSpec, ...],
    normalized_values: tuple[float, ...],
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    if len(variable_specs) != len(normalized_values):
        raise ModelFieldMappingError("normalized value count does not match variable spec count")

    candidate_model = deepcopy(baseline_model)
    normalized_map: dict[str, float] = {}
    physical_map: dict[str, float] = {}

    for spec, norm_value in zip(variable_specs, normalized_values):
        normalized = float(norm_value)
        physical = spec.normalized_to_physical(normalized)
        element = _find_element(candidate_model, spec.element_id)
        element[spec.field_name] = spec.format_physical(physical)
        normalized_map[spec.name] = normalized
        physical_map[spec.name] = physical

    return candidate_model, normalized_map, physical_map
