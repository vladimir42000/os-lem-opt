from __future__ import annotations

from os_lem_opt.opt_dev_003.config import DEFAULT_SEARCH_CONFIG



def test_default_search_config_exposes_legal_source_slot_set() -> None:
    payload = DEFAULT_SEARCH_CONFIG.as_dict()
    slot_ids = [slot["slot_id"] for slot in payload["source_position_slots"]]
    assert slot_ids == ["rear_slot", "throat_slot", "bend_slot"]
    assert payload["baseline_source_slot_id"] == "rear_slot"
