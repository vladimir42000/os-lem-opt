from __future__ import annotations

import math

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_002.config import DEFAULT_SEARCH_CONFIG, SearchConfig
from os_lem_opt.opt_dev_002.search import run_bounded_geometry_search


def _baseline_model_fixture() -> dict:
    return {
        "elements": [
            {"id": "throat_chamber", "length": "6.00 cm", "area_start": "100.00 cm2", "area_end": "100.00 cm2"},
            {"id": "horn_seg1", "length": "87.70 cm", "area_start": "24.00 cm2", "area_end": "439.00 cm2"},
            {"id": "horn_seg2", "length": "30.90 cm", "area_start": "439.00 cm2", "area_end": "736.00 cm2"},
        ]
    }


def _read_length(model: dict, element_id: str) -> float:
    for element in model["elements"]:
        if element["id"] == element_id:
            return float(str(element["length"]).split()[0])
    raise KeyError(element_id)


def _fake_bridge_runner(model: dict, frequencies_hz: np.ndarray) -> MinimalBridgePacket:
    throat = _read_length(model, "throat_chamber")
    seg1 = _read_length(model, "horn_seg1")
    seg2 = _read_length(model, "horn_seg2")
    if throat <= 3.5:
        return MinimalBridgePacket(
            status="failure",
            warnings=["synthetic invalid throat length"],
            frequency_hz=frequencies_hz,
            spl_db=np.full_like(frequencies_hz, np.nan, dtype=float),
            zin_complex_ohm=np.full(frequencies_hz.shape, np.nan + 0.0j, dtype=complex),
            cone_excursion_mm=np.full_like(frequencies_hz, np.nan, dtype=float),
        )

    target_error = ((throat - 7.5) ** 2) + ((seg1 - 92.0) ** 2) / 50.0 + ((seg2 - 27.0) ** 2) / 10.0
    lf_gain = 95.0 - target_error
    ripple = 0.25 + target_error / 20.0
    spl_db = np.full_like(frequencies_hz, lf_gain, dtype=float)
    spl_db[1] += ripple
    spl_db[2] -= ripple
    spl_db[3] += ripple / 2.0
    zin = np.full(frequencies_hz.shape, 5.5 + 0.0j, dtype=complex)
    excursion = np.full_like(frequencies_hz, 2.0 + target_error / 30.0, dtype=float)
    return MinimalBridgePacket(
        status="success",
        warnings=[],
        frequency_hz=frequencies_hz,
        spl_db=spl_db,
        zin_complex_ohm=zin,
        cone_excursion_mm=excursion,
    )


def test_bounded_search_reports_attempted_successful_failed_and_best_candidate() -> None:
    config = SearchConfig(
        variable_specs=DEFAULT_SEARCH_CONFIG.variable_specs,
        budget=4,
        random_seed=7,
        explicit_normalized_candidates=(
            (0.0, 0.0, 0.0),
            (0.3, 0.55, 0.28),
            (0.5, 0.55, 0.28),
            (1.0, 1.0, 1.0),
        ),
    )
    frequencies_hz = np.asarray([35.0, 40.0, 50.0, 100.0, 200.0])
    execution = run_bounded_geometry_search(
        baseline_model=_baseline_model_fixture(),
        frequencies_hz=frequencies_hz,
        bridge_runner=_fake_bridge_runner,
        config=config,
    )

    assert execution.attempted_count == 4
    assert execution.successful_count == 3
    assert execution.failed_count == 1
    assert execution.best_candidate.candidate_id == 2
    assert execution.best_candidate.packet_status == "success"
    assert execution.best_candidate.score.score < execution.baseline_candidate.score.score
    assert execution.as_dict()["candidate_counts"] == {"attempted": 4, "successful": 3, "failed": 1}


def test_baseline_candidate_uses_declared_baseline_variable_values() -> None:
    config = SearchConfig(
        variable_specs=DEFAULT_SEARCH_CONFIG.variable_specs,
        budget=0,
        random_seed=1,
        explicit_normalized_candidates=(),
    )
    frequencies_hz = np.asarray([35.0, 40.0, 50.0, 100.0, 200.0])
    execution = run_bounded_geometry_search(
        baseline_model=_baseline_model_fixture(),
        frequencies_hz=frequencies_hz,
        bridge_runner=_fake_bridge_runner,
        config=config,
    )

    baseline_norm = execution.baseline_candidate.normalized_values
    assert math.isclose(baseline_norm["throat_chamber_length_n"], 1.0 / 3.0)
    assert math.isclose(baseline_norm["horn_seg1_length_n"], (87.7 - 70.0) / 40.0)
    assert math.isclose(baseline_norm["horn_seg2_length_n"], (30.9 - 20.0) / 25.0)
