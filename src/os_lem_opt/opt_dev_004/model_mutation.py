from __future__ import annotations

from copy import deepcopy
from typing import Any

from os_lem_opt.opt_dev_003.model_mutation import (
    SourceSlotMappingError,
    apply_mixed_candidate,
    validate_fixed_template_surface,
)

from .config import ResonatorSlotSpec, ResonatorVariableSpec, SearchConfig


class ResonatorMappingError(RuntimeError):
    """Raised when the bounded optional resonator slot cannot be applied cleanly."""



def _find_observation(model_dict: dict[str, Any], observation_id: str) -> dict[str, Any]:
    observations = model_dict.get("observations")
    if not isinstance(observations, list):
        raise ResonatorMappingError("model_dict['observations'] must be a list")
    for observation in observations:
        if isinstance(observation, dict) and observation.get("id") == observation_id:
            return observation
    raise ResonatorMappingError(f"missing observation id in baseline model: {observation_id}")



def _element_ids(model_dict: dict[str, Any]) -> set[str]:
    elements = model_dict.get("elements")
    if not isinstance(elements, list):
        raise ResonatorMappingError("model_dict['elements'] must be a list")
    ids: set[str] = set()
    for element in elements:
        if isinstance(element, dict) and isinstance(element.get("id"), str):
            ids.add(element["id"])
    return ids



def validate_resonator_slot_surface(model_dict: dict[str, Any], config: SearchConfig) -> None:
    validate_fixed_template_surface(model_dict, config.disabled_anchor_config)
    observation = _find_observation(model_dict, "spl_total")
    terms = observation.get("terms")
    if not isinstance(terms, list):
        raise ResonatorMappingError("observations[id=spl_total].terms must be a list")
    slot_spec = config.resonator_slot_spec
    ids = _element_ids(model_dict)
    if slot_spec.waveguide_id in ids or slot_spec.radiator_id in ids:
        raise ResonatorMappingError("baseline model already contains the predeclared resonator slot ids")



def _apply_resonator_parameters(
    waveguide: dict[str, Any],
    radiator: dict[str, Any],
    variable_specs: tuple[ResonatorVariableSpec, ...],
    normalized_values: tuple[float, ...],
) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    if len(variable_specs) != len(normalized_values):
        raise ResonatorMappingError("resonator normalized value count does not match variable spec count")

    normalized_map: dict[str, float] = {}
    physical_map: dict[str, float] = {}
    mapping_surface: dict[str, str] = {}

    for spec, norm_value in zip(variable_specs, normalized_values):
        normalized = float(norm_value)
        physical = spec.normalized_to_physical(normalized)
        physical_text = spec.format_physical(physical)
        normalized_map[spec.name] = normalized
        physical_map[spec.name] = physical
        for path in spec.mapping_paths:
            mapping_surface[path] = physical_text
            if path.endswith("opt_res_pipe].length"):
                waveguide["length"] = physical_text
            elif path.endswith("opt_res_pipe].area_start"):
                waveguide["area_start"] = physical_text
            elif path.endswith("opt_res_pipe].area_end"):
                waveguide["area_end"] = physical_text
            elif path.endswith("opt_res_rad].area"):
                radiator["area"] = physical_text
            else:  # pragma: no cover - defensive branch
                raise ResonatorMappingError(f"unsupported resonator mapping path: {path}")

    return normalized_map, physical_map, mapping_surface



def _append_resonator_term(spl_total_observation: dict[str, Any], slot_spec: ResonatorSlotSpec) -> None:
    terms = spl_total_observation.setdefault("terms", [])
    if not isinstance(terms, list):
        raise ResonatorMappingError("observations[id=spl_total].terms must be a list")
    terms.append(
        {
            "target": slot_spec.radiator_id,
            "distance": "1 m",
            "radiation_space": "2pi",
        }
    )



def apply_optional_resonator_candidate(
    baseline_model: dict[str, Any],
    config: SearchConfig,
    geometry_normalized_values: tuple[float, ...],
    source_slot_id: str,
    resonator_enabled: int,
    resonator_normalized_values: tuple[float, ...],
) -> tuple[
    dict[str, Any],
    dict[str, float],
    dict[str, float],
    dict[str, str],
    str | None,
    dict[str, float],
    dict[str, float],
    dict[str, str],
]:
    candidate_model, geometry_normalized_map, geometry_physical_map, source_slot_mapping = apply_mixed_candidate(
        baseline_model=baseline_model,
        config=config.disabled_anchor_config,
        geometry_normalized_values=geometry_normalized_values,
        source_slot_id=source_slot_id,
    )
    if int(resonator_enabled) not in config.resonator_enabled_values:
        raise ResonatorMappingError("resonator_enabled must be either 0 or 1")
    if int(resonator_enabled) == 0:
        return (
            candidate_model,
            geometry_normalized_map,
            geometry_physical_map,
            source_slot_mapping,
            None,
            {},
            {},
            {},
        )

    slot_spec = config.resonator_slot_spec
    spl_total_observation = _find_observation(candidate_model, "spl_total")
    waveguide = {
        "id": slot_spec.waveguide_id,
        "type": "waveguide_1d",
        "node_a": slot_spec.attach_node,
        "node_b": slot_spec.waveguide_node_b,
        "length": "0.00 cm",
        "area_start": "0.00 cm2",
        "area_end": "0.00 cm2",
        "profile": "conical",
        "segments": 8,
    }
    radiator = {
        "id": slot_spec.radiator_id,
        "type": "radiator",
        "node": slot_spec.waveguide_node_b,
        "model": "infinite_baffle_piston",
        "area": "0.00 cm2",
    }
    resonator_normalized_map, resonator_physical_map, resonator_mapping = _apply_resonator_parameters(
        waveguide=waveguide,
        radiator=radiator,
        variable_specs=config.resonator_variable_specs,
        normalized_values=resonator_normalized_values,
    )
    candidate_model["elements"].append(waveguide)
    candidate_model["elements"].append(radiator)
    _append_resonator_term(spl_total_observation, slot_spec)
    resonator_mapping = {
        **dict(slot_spec.mapping_surface),
        **resonator_mapping,
    }
    return (
        candidate_model,
        geometry_normalized_map,
        geometry_physical_map,
        source_slot_mapping,
        slot_spec.slot_id,
        resonator_normalized_map,
        resonator_physical_map,
        resonator_mapping,
    )
