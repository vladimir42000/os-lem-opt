from __future__ import annotations

import math

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_001.score import INVALID_RUN_PENALTY, compute_score



def test_compute_score_matches_frozen_formula() -> None:
    frequency_hz = np.asarray([35.0, 40.0, 50.0, 100.0, 200.0, 210.0])
    spl_db = np.asarray([80.0, 82.0, 84.0, 88.0, 86.0, 81.0])
    zin = np.asarray([6.0 + 0.0j, 5.0 + 0.0j, 4.5 + 0.0j, 4.2 + 0.0j, 4.8 + 0.0j, 5.5 + 0.0j])
    excursion = np.asarray([2.0, 3.0, 4.0, 5.0, 5.5, 2.5])
    packet = MinimalBridgePacket(
        status="success",
        warnings=[],
        frequency_hz=frequency_hz,
        spl_db=spl_db,
        zin_complex_ohm=zin,
        cone_excursion_mm=excursion,
    )

    result = compute_score(packet)

    band = np.asarray([82.0, 84.0, 88.0, 86.0])
    mean = float(np.mean(band))
    ripple = float(np.sqrt(np.mean((band - mean) ** 2)))
    lf_edge = float(np.mean(np.asarray([80.0, 82.0])))
    expected = 8.0 * ripple - 2.5 * lf_edge

    assert math.isclose(result.band_mean_spl_db, mean)
    assert math.isclose(result.band_ripple_rms_db, ripple)
    assert math.isclose(result.lf_edge_db_35_45, lf_edge)
    assert math.isclose(result.max_excursion_mm_40_200, 5.5)
    assert math.isclose(result.min_impedance_ohm_40_200, 4.2)
    assert math.isclose(result.score, expected)



def test_compute_score_applies_penalties_and_invalid_failure_rule() -> None:
    frequency_hz = np.asarray([40.0, 50.0, 100.0, 200.0])
    spl_db = np.asarray([80.0, 81.0, 82.0, 83.0])
    zin = np.asarray([3.5 + 0.0j, 3.8 + 0.0j, 4.1 + 0.0j, 4.2 + 0.0j])
    excursion = np.asarray([5.0, 6.5, 5.5, 6.2])
    packet = MinimalBridgePacket(
        status="success",
        warnings=[],
        frequency_hz=frequency_hz,
        spl_db=spl_db,
        zin_complex_ohm=zin,
        cone_excursion_mm=excursion,
    )
    result = compute_score(packet)
    assert result.p_exc > 0.0
    assert result.p_z > 0.0

    failed_packet = MinimalBridgePacket(
        status="failure",
        warnings=["boom"],
        frequency_hz=frequency_hz,
        spl_db=spl_db,
        zin_complex_ohm=zin,
        cone_excursion_mm=excursion,
    )
    failed = compute_score(failed_packet)
    assert failed.score == INVALID_RUN_PENALTY
    assert math.isnan(failed.band_mean_spl_db)
