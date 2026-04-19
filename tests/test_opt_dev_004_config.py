from os_lem_opt.opt_dev_004.config import DEFAULT_SEARCH_CONFIG, MAX_TOTAL_CANDIDATE_EVALUATIONS


def test_default_config_stays_within_budget_and_bounds():
    config = DEFAULT_SEARCH_CONFIG
    assert len(config.geometry_variable_specs) == 3
    assert len(config.source_slot_specs) == 3
    assert config.resonator_enabled_values == (0, 1)
    assert 1 <= len(config.resonator_variable_specs) <= 3
    assert config.disabled_anchor_config.budget + config.enabled_budget <= MAX_TOTAL_CANDIDATE_EVALUATIONS
    assert config.resonator_slot_spec.slot_id == "bend_resonator_slot"
