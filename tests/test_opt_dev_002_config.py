from __future__ import annotations

from os_lem_opt.opt_dev_002.config import DEFAULT_SEARCH_CONFIG
from os_lem_opt.opt_dev_002.model_mutation import validate_baseline_model_fields


def _baseline_model_fixture() -> dict:
    return {
        "elements": [
            {"id": "throat_chamber", "length": "6.00 cm", "area_start": "100.00 cm2", "area_end": "100.00 cm2"},
            {"id": "horn_seg1", "length": "87.70 cm", "area_start": "24.00 cm2", "area_end": "439.00 cm2"},
            {"id": "horn_seg2", "length": "30.90 cm", "area_start": "439.00 cm2", "area_end": "736.00 cm2"},
        ]
    }


def test_default_search_config_declares_three_explicit_scalar_variables() -> None:
    config = DEFAULT_SEARCH_CONFIG
    assert len(config.variable_specs) == 3
    assert config.budget == 12
    names = [spec.name for spec in config.variable_specs]
    assert names == [
        "throat_chamber_length_n",
        "horn_seg1_length_n",
        "horn_seg2_length_n",
    ]
    assert [spec.model_field_path for spec in config.variable_specs] == [
        "elements[id=throat_chamber].length",
        "elements[id=horn_seg1].length",
        "elements[id=horn_seg2].length",
    ]


def test_default_search_config_matches_declared_baseline_model_fields() -> None:
    validate_baseline_model_fields(_baseline_model_fixture(), DEFAULT_SEARCH_CONFIG.variable_specs)
