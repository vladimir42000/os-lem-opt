from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MinimalBridgePacket:
    status: str
    warnings: list[str]
    frequency_hz: np.ndarray
    spl_db: np.ndarray
    zin_complex_ohm: np.ndarray
    cone_excursion_mm: np.ndarray

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "warnings": list(self.warnings),
            "frequency_hz": self.frequency_hz,
            "spl_db": self.spl_db,
            "zin_complex_ohm": self.zin_complex_ohm,
            "cone_excursion_mm": self.cone_excursion_mm,
        }


class BridgeContractError(RuntimeError):
    """Raised when the façade result does not satisfy the locked OPT-DEV-001 packet."""


_EXPECTED_KEYS = (
    "status",
    "warnings",
    "frequency_hz",
    "spl_db",
    "zin_complex_ohm",
    "cone_excursion_mm",
)


def _coerce_warning_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw]
    return [str(raw)]


def _as_1d_real_array(name: str, values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise BridgeContractError(f"{name} must be a 1D real-valued array")
    return array


def _as_1d_complex_array(name: str, values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=complex)
    if array.ndim != 1:
        raise BridgeContractError(f"{name} must be a 1D complex-valued array")
    return array


def _extract_status(result: Any) -> str:
    raw_status = getattr(result, "status", None)
    if raw_status is None:
        return "success"
    return str(raw_status)


def _extract_frequency_hz(result: Any, frequencies_hz: np.ndarray) -> np.ndarray:
    result_frequencies = getattr(result, "frequencies_hz", None)
    if result_frequencies is None:
        return np.asarray(frequencies_hz, dtype=float)
    return _as_1d_real_array("frequency_hz", result_frequencies)


def _validate_lengths(packet: MinimalBridgePacket) -> None:
    lengths = {
        "frequency_hz": packet.frequency_hz.shape[0],
        "spl_db": packet.spl_db.shape[0],
        "zin_complex_ohm": packet.zin_complex_ohm.shape[0],
        "cone_excursion_mm": packet.cone_excursion_mm.shape[0],
    }
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise BridgeContractError(f"bridge packet arrays have inconsistent lengths: {lengths}")



def run_minimal_bridge(model_dict: dict[str, Any], frequencies_hz: np.ndarray) -> MinimalBridgePacket:
    """Run the single allowed external façade call and return the frozen OPT-DEV-001 packet.

    This function intentionally imports only ``os_lem.api.run_simulation`` and does not expose any
    broader kernel surface as the optimizer contract.
    """

    from os_lem.api import run_simulation  # locked interface boundary

    sweep_hz = _as_1d_real_array("frequency_hz", frequencies_hz)

    try:
        result = run_simulation(model_dict, sweep_hz)
    except Exception as exc:  # pragma: no cover - failure path is exercised by integration use
        return MinimalBridgePacket(
            status="failure",
            warnings=[f"bridge exception: {exc}"],
            frequency_hz=sweep_hz,
            spl_db=np.full(sweep_hz.shape, np.nan, dtype=float),
            zin_complex_ohm=np.full(sweep_hz.shape, np.nan + 0.0j, dtype=complex),
            cone_excursion_mm=np.full(sweep_hz.shape, np.nan, dtype=float),
        )

    frequency_hz = _extract_frequency_hz(result, sweep_hz)
    packet = MinimalBridgePacket(
        status=_extract_status(result),
        warnings=_coerce_warning_list(getattr(result, "warnings", None)),
        frequency_hz=frequency_hz,
        spl_db=_as_1d_real_array("spl_db", result.get_series("spl_total")),
        zin_complex_ohm=_as_1d_complex_array("zin_complex_ohm", getattr(result, "zin_complex_ohm")),
        cone_excursion_mm=_as_1d_real_array("cone_excursion_mm", getattr(result, "cone_excursion_mm")),
    )
    _validate_lengths(packet)
    return packet


__all__ = [
    "BridgeContractError",
    "MinimalBridgePacket",
    "_EXPECTED_KEYS",
    "run_minimal_bridge",
]
