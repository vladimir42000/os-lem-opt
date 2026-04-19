from copy import deepcopy

from os_lem_opt.opt_dev_004.config import DEFAULT_SEARCH_CONFIG
from os_lem_opt.opt_dev_004.model_mutation import apply_optional_resonator_candidate, validate_resonator_slot_surface



def baseline_model() -> dict:
    return {
        "driver": {"node_front": "front", "node_rear": "rear"},
        "elements": [
            {"id": "front_rad", "type": "radiator", "node": "front", "model": "infinite_baffle_piston", "area": "22.00 cm2"},
            {"id": "throat_chamber", "type": "waveguide_1d", "node_a": "rear", "node_b": "throat", "length": "6.00 cm", "area_start": "100.00 cm2", "area_end": "100.00 cm2", "profile": "conical", "segments": 4},
            {"id": "horn_seg1", "type": "waveguide_1d", "node_a": "throat", "node_b": "bend", "length": "87.70 cm", "area_start": "24.00 cm2", "area_end": "439.00 cm2", "profile": "conical", "segments": 36},
            {"id": "horn_seg2", "type": "waveguide_1d", "node_a": "bend", "node_b": "mouth", "length": "30.90 cm", "area_start": "439.00 cm2", "area_end": "736.00 cm2", "profile": "conical", "segments": 12},
            {"id": "mouth_rad", "type": "radiator", "node": "mouth", "model": "infinite_baffle_piston", "area": "736.00 cm2"},
        ],
        "observations": [
            {"id": "spl_total", "type": "spl_sum", "terms": [
                {"target": "front_rad", "distance": "1 m", "radiation_space": "2pi"},
                {"target": "mouth_rad", "distance": "1 m", "radiation_space": "2pi"},
            ]}
        ],
    }


def test_validate_resonator_slot_surface_accepts_clean_baseline():
    validate_resonator_slot_surface(baseline_model(), DEFAULT_SEARCH_CONFIG)


def test_apply_optional_resonator_candidate_disabled_keeps_template_without_resonator_ids():
    model = baseline_model()
    original = deepcopy(model)
    candidate, _, _, _, slot_id, resonator_norm, resonator_phys, resonator_mapping = apply_optional_resonator_candidate(
        baseline_model=model,
        config=DEFAULT_SEARCH_CONFIG,
        geometry_normalized_values=tuple(spec.baseline_normalized for spec in DEFAULT_SEARCH_CONFIG.geometry_variable_specs),
        source_slot_id=DEFAULT_SEARCH_CONFIG.baseline_source_slot_id,
        resonator_enabled=0,
        resonator_normalized_values=(),
    )
    assert slot_id is None
    assert resonator_norm == {}
    assert resonator_phys == {}
    assert resonator_mapping == {}
    assert {element['id'] for element in candidate['elements']} == {element['id'] for element in original['elements']}
    assert len(candidate['observations'][0]['terms']) == 2


def test_apply_optional_resonator_candidate_enabled_adds_single_predeclared_slot_and_term():
    candidate, _, _, _, slot_id, resonator_norm, resonator_phys, resonator_mapping = apply_optional_resonator_candidate(
        baseline_model=baseline_model(),
        config=DEFAULT_SEARCH_CONFIG,
        geometry_normalized_values=tuple(spec.baseline_normalized for spec in DEFAULT_SEARCH_CONFIG.geometry_variable_specs),
        source_slot_id=DEFAULT_SEARCH_CONFIG.baseline_source_slot_id,
        resonator_enabled=1,
        resonator_normalized_values=(0.5, 0.25),
    )
    ids = {element['id'] for element in candidate['elements']}
    assert slot_id == "bend_resonator_slot"
    assert "opt_res_pipe" in ids
    assert "opt_res_rad" in ids
    assert len(candidate['observations'][0]['terms']) == 3
    assert candidate['observations'][0]['terms'][-1]['target'] == "opt_res_rad"
    assert set(resonator_norm) == {"resonator_length_n", "resonator_area_n"}
    assert set(resonator_phys) == {"resonator_length_n", "resonator_area_n"}
    assert "elements[id=opt_res_pipe].length" in resonator_mapping
    assert "elements[id=opt_res_rad].area" in resonator_mapping
