from __future__ import annotations

from os_lem_opt.opt_dev_003.config import DEFAULT_SEARCH_CONFIG
from os_lem_opt.opt_dev_003.model_mutation import apply_mixed_candidate, validate_fixed_template_surface



def _baseline_model_fixture() -> dict:
    return {
        "driver": {"id": "drv1", "node_front": "front", "node_rear": "rear"},
        "elements": [
            {"id": "throat_chamber", "length": "6.00 cm", "area_start": "100.00 cm2", "area_end": "100.00 cm2"},
            {"id": "horn_seg1", "length": "87.70 cm", "area_start": "24.00 cm2", "area_end": "439.00 cm2"},
            {"id": "horn_seg2", "length": "30.90 cm", "area_start": "439.00 cm2", "area_end": "736.00 cm2"},
        ],
    }



def test_apply_mixed_candidate_updates_geometry_and_discrete_source_slot() -> None:
    validate_fixed_template_surface(_baseline_model_fixture(), DEFAULT_SEARCH_CONFIG)
    candidate_model, normalized_map, physical_map, slot_mapping = apply_mixed_candidate(
        baseline_model=_baseline_model_fixture(),
        config=DEFAULT_SEARCH_CONFIG,
        geometry_normalized_values=(0.5, 0.25, 1.0),
        source_slot_id="throat_slot",
    )

    assert candidate_model["driver"]["node_rear"] == "throat"
    assert slot_mapping == {"driver.node_rear": "throat"}
    assert normalized_map["throat_chamber_length_n"] == 0.5
    assert physical_map["throat_chamber_length_n"] == 7.5
    assert physical_map["horn_seg1_length_n"] == 80.0
    assert physical_map["horn_seg2_length_n"] == 45.0
