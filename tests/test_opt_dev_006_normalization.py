from __future__ import annotations

from os_lem_opt.opt_dev_006.config import ACCEPTED_DOWNSTREAM_SPLIT_RATIO
from os_lem_opt.opt_dev_006.normalization import parse_real_example_text, normalize_real_example_to_model


def _baseline_model() -> dict:
    return {
        "driver": {"id": "drv1", "node_front": "front", "node_rear": "rear"},
        "elements": [
            {"id": "front_rad", "type": "radiator", "node": "front", "area": "22.00 cm2"},
            {"id": "throat_chamber", "type": "waveguide_1d", "node_a": "rear", "node_b": "throat", "length": "6.00 cm", "area_start": "100.00 cm2", "area_end": "100.00 cm2", "profile": "conical", "segments": 4},
            {"id": "horn_seg1", "type": "waveguide_1d", "node_a": "throat", "node_b": "bend", "length": "87.70 cm", "area_start": "24.00 cm2", "area_end": "439.00 cm2", "profile": "conical", "segments": 36},
            {"id": "horn_seg2", "type": "waveguide_1d", "node_a": "bend", "node_b": "mouth", "length": "30.90 cm", "area_start": "439.00 cm2", "area_end": "736.00 cm2", "profile": "conical", "segments": 12},
            {"id": "mouth_rad", "type": "radiator", "node": "mouth", "area": "736.00 cm2"},
        ],
        "observations": [{"id": "spl_total", "type": "spl_sum", "terms": [{"target": "front_rad"}, {"target": "mouth_rad"}]}],
    }


def test_parse_real_example_text_extracts_required_fields() -> None:
    authority = parse_real_example_text("S1=80.0\nS2 = 45.0\nS3=300.0\nL12=18.0\nL23=95.0\n")
    assert authority.s1_cm2 == 80.0
    assert authority.s2_cm2 == 45.0
    assert authority.s3_cm2 == 300.0
    assert authority.l12_cm == 18.0
    assert authority.l23_cm == 95.0


def test_parse_real_example_text_accepts_hornresp_con_rows_without_literal_l12() -> None:
    authority = parse_real_example_text(
        "Title: AiyTQWT\n"
        "Con 80.0 40.0 18.0\n"
        "Con 40.0 280.0 95.0\n"
    )
    assert authority.s1_cm2 == 80.0
    assert authority.s2_cm2 == 40.0
    assert authority.s3_cm2 == 280.0
    assert authority.l12_cm == 18.0
    assert authority.l23_cm == 95.0


def test_normalize_real_example_to_model_applies_frozen_mapping() -> None:
    baseline = _baseline_model()
    authority = parse_real_example_text("S1=80.0\nS2=40.0\nS3=280.0\nL12=18.0\nL23=95.0\n")
    result = normalize_real_example_to_model(baseline, authority)
    model = result.normalized_model
    assert model["driver"]["node_rear"] == "throat"
    throat = next(item for item in model["elements"] if item["id"] == "throat_chamber")
    seg1 = next(item for item in model["elements"] if item["id"] == "horn_seg1")
    seg2 = next(item for item in model["elements"] if item["id"] == "horn_seg2")
    assert throat["length"] == "18.00 cm"
    assert throat["area_start"] == "80.00 cm2"
    assert throat["area_end"] == "40.00 cm2"
    expected_seg1_length = 95.0 * ACCEPTED_DOWNSTREAM_SPLIT_RATIO
    expected_seg2_length = 95.0 - expected_seg1_length
    assert seg1["length"] == f"{expected_seg1_length:.2f} cm"
    assert seg2["length"] == f"{expected_seg2_length:.2f} cm"
    assert result.normalization_summary["normalized_mapping"]["source_slot"] == "throat_slot"


def test_parse_real_example_text_accepts_hornresp_keyed_horn_block_without_literal_l_fields() -> None:
    authority = parse_real_example_text(
        """Comment = AIYIMA Cu taped horn 50 l conical

|HORN PARAMETER VALUES:

S1 = 430.00
S2 = 320.42
Con = 53.20
F12 = 0.00
S2 = 320.42
S3 = 149.00
Con = 106.80
F23 = 0.00
S3 = 0.00
S4 = 0.00
L34 = 0.00
"""
    )
    assert authority.s1_cm2 == 430.0
    assert authority.s2_cm2 == 320.42
    assert authority.s3_cm2 == 149.0
    assert authority.l12_cm == 53.2
    assert authority.l23_cm == 106.8
