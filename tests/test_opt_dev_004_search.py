import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_004.config import DEFAULT_SEARCH_CONFIG, SearchConfig
from os_lem_opt.opt_dev_004.search import run_optional_single_resonator_search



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



def fake_bridge_runner(model_dict: dict, frequencies_hz: np.ndarray) -> MinimalBridgePacket:
    driver_slot = model_dict['driver']['node_rear']
    element_ids = {element['id'] for element in model_dict['elements']}
    enabled = 'opt_res_pipe' in element_ids
    slot_bonus = {'rear': 0.0, 'throat': 1.0, 'bend': 2.0}[driver_slot]
    enabled_bonus = 8.0 if enabled else 0.0
    spl = np.full(frequencies_hz.shape, 60.0 + slot_bonus + enabled_bonus, dtype=float)
    zin = np.full(frequencies_hz.shape, 8.0 + 0.0j, dtype=complex)
    excursion = np.full(frequencies_hz.shape, 1.0, dtype=float)
    return MinimalBridgePacket(
        status='success',
        warnings=[],
        frequency_hz=np.asarray(frequencies_hz, dtype=float),
        spl_db=spl,
        zin_complex_ohm=zin,
        cone_excursion_mm=excursion,
    )



def test_run_optional_single_resonator_search_reports_required_accounting():
    base = DEFAULT_SEARCH_CONFIG
    config = SearchConfig(
        geometry_variable_specs=base.geometry_variable_specs,
        source_slot_specs=base.source_slot_specs,
        baseline_source_slot_id=base.baseline_source_slot_id,
        disabled_anchor_config=base.disabled_anchor_config.__class__(
            geometry_variable_specs=base.disabled_anchor_config.geometry_variable_specs,
            source_slot_specs=base.disabled_anchor_config.source_slot_specs,
            baseline_source_slot_id=base.disabled_anchor_config.baseline_source_slot_id,
            budget=2,
            random_seed=base.disabled_anchor_config.random_seed,
            explicit_candidates=(
                ((0.0, 0.0, 0.0), 'rear_slot'),
                ((0.0, 0.0, 0.0), 'bend_slot'),
            ),
        ),
        resonator_enabled_values=(0, 1),
        resonator_slot_spec=base.resonator_slot_spec,
        resonator_variable_specs=base.resonator_variable_specs,
        enabled_budget=2,
        random_seed=base.random_seed,
        enabled_explicit_candidates=(
            ((0.0, 0.0, 0.0), 'rear_slot', (0.0, 0.0)),
            ((0.0, 0.0, 0.0), 'bend_slot', (0.0, 0.0)),
        ),
    )
    result = run_optional_single_resonator_search(
        baseline_model=baseline_model(),
        frequencies_hz=np.array([35.0, 40.0, 100.0, 200.0, 1000.0]),
        bridge_runner=fake_bridge_runner,
        config=config,
    )
    assert result.attempted_count == 4
    assert result.resonator_disabled_count == 2
    assert result.resonator_enabled_count == 2
    assert result.best_non_resonator_candidate.source_position_slot == 'bend_slot'
    assert result.best_resonator_enabled_candidate.source_position_slot == 'bend_slot'
    assert result.best_resonator_enabled_candidate.resonator_enabled == 1
    assert result.overall_best_candidate.resonator_enabled == 1
    assert result.slot_evaluation_counts['bend_slot'] == 2
