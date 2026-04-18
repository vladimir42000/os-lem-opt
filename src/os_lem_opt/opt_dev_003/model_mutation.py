from __future__ import annotations

from copy import deepcopy
from typing import Any

from os_lem_opt.opt_dev_002.config import SearchVariableSpec
from os_lem_opt.opt_dev_002.model_mutation import (
    ModelFieldMappingError,
    apply_normalized_candidate,
    validate_baseline_model_fields,
)

from .config import SearchConfig, SourcePositionSlotSpec


class SourceSlotMappingError(RuntimeError):
    """Raised when the discrete source-slot mapping cannot be applied cleanly."""



def _find_driver(model_dict: dict[str, Any]) -> dict[str, Any]:
    driver = model_dict.get("driver")
    if not isinstance(driver, dict):
        raise SourceSlotMappingError("model_dict['driver'] must be a mapping")
    return driver



def validate_baseline_source_slot(model_dict: dict[str, Any], config: SearchConfig) -> None:
    driver = _find_driver(model_dict)
    expected = config.slot_spec_by_id(config.baseline_source_slot_id).driver_node_rear
    observed = driver.get("node_rear")
    if observed != expected:
        raise SourceSlotMappingError(
            f"baseline mismatch for driver.node_rear: expected {expected!r}, found {observed!r}"
        )



def validate_fixed_template_surface(model_dict: dict[str, Any], config: SearchConfig) -> None:
    validate_baseline_model_fields(model_dict, config.geometry_variable_specs)
    validate_baseline_source_slot(model_dict, config)



def apply_source_slot(candidate_model: dict[str, Any], slot_spec: SourcePositionSlotSpec) -> dict[str, str]:
    driver = _find_driver(candidate_model)
    driver["node_rear"] = slot_spec.driver_node_rear
    return dict(slot_spec.mapping_surface)



def apply_mixed_candidate(
    baseline_model: dict[str, Any],
    config: SearchConfig,
    geometry_normalized_values: tuple[float, ...],
    source_slot_id: str,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float], dict[str, str]]:
    candidate_model, normalized_map, physical_map = apply_normalized_candidate(
        baseline_model,
        config.geometry_variable_specs,
        geometry_normalized_values,
    )
    slot_spec = config.slot_spec_by_id(source_slot_id)
    slot_mapping = apply_source_slot(candidate_model, slot_spec)
    return candidate_model, normalized_map, physical_map, slot_mapping
