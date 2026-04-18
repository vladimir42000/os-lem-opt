from __future__ import annotations

from os_lem_opt.opt_dev_002.config import DEFAULT_SEARCH_CONFIG
from os_lem_opt.opt_dev_002.model_mutation import apply_normalized_candidate


def _baseline_model_fixture() -> dict:
    return {
        "elements": [
            {"id": "throat_chamber", "length": "6.00 cm", "area_start": "100.00 cm2", "area_end": "100.00 cm2"},
            {"id": "horn_seg1", "length": "87.70 cm", "area_start": "24.00 cm2", "area_end": "439.00 cm2"},
            {"id": "horn_seg2", "length": "30.90 cm", "area_start": "439.00 cm2", "area_end": "736.00 cm2"},
        ]
    }


def test_apply_normalized_candidate_changes_only_declared_length_fields() -> None:
    model = _baseline_model_fixture()
    specs = DEFAULT_SEARCH_CONFIG.variable_specs
    candidate_model, normalized_map, physical_map = apply_normalized_candidate(
        model,
        specs,
        (0.0, 1.0, 0.5),
    )

    elements = {element["id"]: element for element in candidate_model["elements"]}
    assert elements["throat_chamber"]["length"] == "3.00 cm"
    assert elements["horn_seg1"]["length"] == "110.00 cm"
    assert elements["horn_seg2"]["length"] == "32.50 cm"
    assert elements["horn_seg1"]["area_end"] == "439.00 cm2"
    assert normalized_map["throat_chamber_length_n"] == 0.0
    assert physical_map["horn_seg1_length_n"] == 110.0
    assert model["elements"][0]["length"] == "6.00 cm"
