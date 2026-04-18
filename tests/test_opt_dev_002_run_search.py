from __future__ import annotations

from os_lem_opt.opt_dev_002.config import DEFAULT_SEARCH_CONFIG


def test_default_search_config_surface_is_machine_readable() -> None:
    payload = DEFAULT_SEARCH_CONFIG.as_dict()
    assert payload["budget"] == 12
    assert payload["random_seed"] == 20260418
    assert len(payload["variables"]) == 3
    assert payload["variables"][0]["mapping_rule"] == "linear"
