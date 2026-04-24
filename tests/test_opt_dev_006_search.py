from __future__ import annotations

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_006.config import DEFAULT_POC_CONFIG
from os_lem_opt.opt_dev_006.normalization import parse_real_example_text, normalize_real_example_to_model
from os_lem_opt.opt_dev_006.search import run_real_example_single_resonator_poc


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
        "observations": [
            {"id": "spl_total", "type": "spl_sum", "terms": [{"target": "front_rad", "distance": "1 m", "radiation_space": "2pi"}, {"target": "mouth_rad", "distance": "1 m", "radiation_space": "2pi"}]}
        ],
    }


def _fake_bridge(model_dict: dict, frequencies_hz: np.ndarray) -> MinimalBridgePacket:
    has_resonator = any(item.get("id") == "opt_res_pipe" for item in model_dict["elements"])
    spl = np.full(frequencies_hz.shape, 90.0)
    spl += 1.0 * np.exp(-((frequencies_hz - 40.0) / 8.0) ** 2)
    spl -= 0.03 * np.abs(frequencies_hz - 120.0)
    spl -= 6.0 * np.exp(-((frequencies_hz - 300.0) / 28.0) ** 2)
    if has_resonator:
        pipe = next(item for item in model_dict["elements"] if item["id"] == "opt_res_pipe")
        rad = next(item for item in model_dict["elements"] if item["id"] == "opt_res_rad")
        length = float(pipe["length"].split()[0])
        area = float(rad["area"].split()[0])
        merit = max(0.0, 8.0 - 0.25 * abs(length - 28.0) - 0.35 * abs(area - 12.0))
        spl += merit * np.exp(-((frequencies_hz - 300.0) / 25.0) ** 2)
        spl += 0.2 * merit * np.exp(-((frequencies_hz - 42.0) / 7.0) ** 2)
    zin = np.full(frequencies_hz.shape, 6.0 + 0.0j)
    exc = np.full(frequencies_hz.shape, 1.2)
    return MinimalBridgePacket(
        status="success",
        warnings=[],
        frequency_hz=frequencies_hz,
        spl_db=spl,
        zin_complex_ohm=zin,
        cone_excursion_mm=exc,
    )


def test_run_real_example_single_resonator_poc_reports_progress_and_best_candidate() -> None:
    authority = parse_real_example_text("S1=80.0\nS2=40.0\nS3=280.0\nL12=18.0\nL23=95.0\n")
    normalization_result = normalize_real_example_to_model(_baseline_model(), authority)
    frequencies_hz = np.asarray([35.0, 40.0, 45.0, 100.0, 150.0, 200.0, 260.0, 300.0, 340.0])
    execution = run_real_example_single_resonator_poc(
        normalization_result=normalization_result,
        frequencies_hz=frequencies_hz,
        bridge_runner=_fake_bridge,
        config=DEFAULT_POC_CONFIG,
    )
    assert execution.attempted_count == DEFAULT_POC_CONFIG.search_budget
    assert execution.best_candidate.resonator_enabled == 1
    assert execution.best_candidate.score.score <= execution.baseline_candidate.score.score
    assert execution.progress_updates
    assert "problem_region" in execution.as_dict()
