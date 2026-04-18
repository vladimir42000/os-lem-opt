from __future__ import annotations

from os_lem_opt.opt_dev_003.config import DEFAULT_SEARCH_CONFIG, MAX_SEARCH_BUDGET



def test_default_search_config_surface_is_machine_readable() -> None:
    payload = DEFAULT_SEARCH_CONFIG.as_dict()
    assert payload["budget"] == 24
    assert payload["budget"] <= MAX_SEARCH_BUDGET
    assert payload["random_seed"] == 20260419
    assert len(payload["geometry_variables"]) == 3
    assert len(payload["source_position_slots"]) == 3
    assert payload["baseline_source_slot_id"] == "rear_slot"
    assert payload["source_position_slots"][0]["mapping_surface"] == {"driver.node_rear": "rear"}
