from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bridge import MinimalBridgePacket

INVALID_RUN_PENALTY = 1e6
EXC_LIMIT_MM = 6.0
ZMIN_LIMIT_OHM = 4.0
W_RIPPLE = 8.0
W_LF = 2.5
W_EXC = 25.0
W_Z = 12.0


@dataclass(frozen=True)
class ScoreResult:
    score: float
    band_mean_spl_db: float
    band_ripple_rms_db: float
    lf_edge_db_35_45: float
    max_excursion_mm_40_200: float
    min_impedance_ohm_40_200: float
    p_exc: float
    p_z: float

    def as_dict(self) -> dict[str, float]:
        return {
            "score": float(self.score),
            "band_mean_spl_db": float(self.band_mean_spl_db),
            "band_ripple_rms_db": float(self.band_ripple_rms_db),
            "lf_edge_db_35_45": float(self.lf_edge_db_35_45),
            "max_excursion_mm_40_200": float(self.max_excursion_mm_40_200),
            "min_impedance_ohm_40_200": float(self.min_impedance_ohm_40_200),
            "p_exc": float(self.p_exc),
            "p_z": float(self.p_z),
        }



def _mask(frequency_hz: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    return (frequency_hz >= low_hz) & (frequency_hz <= high_hz)



def _invalid_result() -> ScoreResult:
    nan = float("nan")
    return ScoreResult(
        score=float(INVALID_RUN_PENALTY),
        band_mean_spl_db=nan,
        band_ripple_rms_db=nan,
        lf_edge_db_35_45=nan,
        max_excursion_mm_40_200=nan,
        min_impedance_ohm_40_200=nan,
        p_exc=nan,
        p_z=nan,
    )



def compute_score(packet: MinimalBridgePacket) -> ScoreResult:
    if packet.status != "success":
        return _invalid_result()

    band_mask = _mask(packet.frequency_hz, 40.0, 200.0)
    lf_mask = _mask(packet.frequency_hz, 35.0, 45.0)
    if not np.any(band_mask) or not np.any(lf_mask):
        return _invalid_result()

    spl_band = packet.spl_db[band_mask]
    exc_band = packet.cone_excursion_mm[band_mask]
    zmag_band = np.abs(packet.zin_complex_ohm[band_mask])
    lf_edge = float(np.mean(packet.spl_db[lf_mask]))
    spl_mean = float(np.mean(spl_band))
    ripple_rms = float(np.sqrt(np.mean((spl_band - spl_mean) ** 2)))
    exc_max = float(np.max(exc_band))
    zmin = float(np.min(zmag_band))

    p_exc = max(0.0, exc_max - EXC_LIMIT_MM) ** 2
    p_z = max(0.0, ZMIN_LIMIT_OHM - zmin) ** 2
    score = W_RIPPLE * ripple_rms - W_LF * lf_edge + W_EXC * p_exc + W_Z * p_z

    return ScoreResult(
        score=float(score),
        band_mean_spl_db=spl_mean,
        band_ripple_rms_db=ripple_rms,
        lf_edge_db_35_45=lf_edge,
        max_excursion_mm_40_200=exc_max,
        min_impedance_ohm_40_200=zmin,
        p_exc=float(p_exc),
        p_z=float(p_z),
    )
