from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_001.score import ScoreResult, compute_score
from os_lem_opt.opt_dev_004.model_mutation import ResonatorMappingError

from .config import DEFAULT_POC_CONFIG, PROBLEM_REGION_HIGH_HZ, PROBLEM_REGION_LOW_HZ, RealExamplePOCConfig

BridgeRunner = Callable[[dict[str, Any], np.ndarray], MinimalBridgePacket]


class RealExamplePOCError(RuntimeError):
    """Raised when the bounded OPT-DEV-006 gated PoC cannot be executed cleanly."""


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: int
    resonator_enabled: int
    resonator_slot_id: str | None
    resonator_normalized_values: dict[str, float]
    resonator_physical_values: dict[str, float]
    resonator_mapping_surface: dict[str, str]
    packet_status: str
    warnings: list[str]
    score: ScoreResult
    problem_region_min_db_260_340: float
    problem_region_mean_db_260_340: float

    @property
    def succeeded(self) -> bool:
        return self.packet_status == "success"

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": int(self.candidate_id),
            "resonator_enabled": int(self.resonator_enabled),
            "resonator_slot_id": self.resonator_slot_id,
            "resonator_normalized_values": {key: float(value) for key, value in self.resonator_normalized_values.items()},
            "resonator_physical_values": {key: float(value) for key, value in self.resonator_physical_values.items()},
            "resonator_mapping_surface": dict(self.resonator_mapping_surface),
            "packet_status": self.packet_status,
            "warnings": list(self.warnings),
            "succeeded": bool(self.succeeded),
            "score": self.score.as_dict(),
            "problem_region_min_db_260_340": float(self.problem_region_min_db_260_340),
            "problem_region_mean_db_260_340": float(self.problem_region_mean_db_260_340),
        }


@dataclass(frozen=True)
class RealExamplePOCExecutionResult:
    normalized_model_summary: dict[str, Any]
    config: RealExamplePOCConfig
    baseline_candidate: CandidateEvaluation
    best_candidate: CandidateEvaluation
    baseline_packet: MinimalBridgePacket
    best_packet: MinimalBridgePacket
    candidate_evaluations: tuple[CandidateEvaluation, ...]
    progress_updates: tuple[dict[str, Any], ...]
    attempted_count: int
    successful_count: int
    failed_count: int

    @property
    def score_delta_vs_baseline(self) -> float:
        return float(self.best_candidate.score.score - self.baseline_candidate.score.score)

    @property
    def problem_region_delta_min_db(self) -> float:
        return float(self.best_candidate.problem_region_min_db_260_340 - self.baseline_candidate.problem_region_min_db_260_340)

    @property
    def problem_region_delta_mean_db(self) -> float:
        return float(self.best_candidate.problem_region_mean_db_260_340 - self.baseline_candidate.problem_region_mean_db_260_340)

    @property
    def bounded_problem_region_reading(self) -> str:
        delta = self.problem_region_delta_min_db
        if np.isnan(delta):
            return "problem-region reading unavailable because the 260-340 Hz window could not be evaluated"
        if delta > 0.0:
            return (
                f"best resonator-enabled candidate raised the 260-340 Hz minimum by {delta:.3f} dB versus baseline; "
                "under the repaired kernel-parity-gated OPT-DEV-006 posture this indicates a bounded reduction of the ~300 Hz deep"
            )
        return (
            f"best resonator-enabled candidate changed the 260-340 Hz minimum by {delta:.3f} dB versus baseline; "
            "under the repaired kernel-parity-gated OPT-DEV-006 posture no bounded reduction of the ~300 Hz deep was observed"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "normalization": dict(self.normalized_model_summary),
            "search_config": self.config.as_dict(),
            "baseline": self.baseline_candidate.as_dict(),
            "best_candidate": self.best_candidate.as_dict(),
            "score_delta_vs_baseline": self.score_delta_vs_baseline,
            "candidate_counts": {
                "attempted": int(self.attempted_count),
                "successful": int(self.successful_count),
                "failed": int(self.failed_count),
            },
            "progress_updates": [dict(item) for item in self.progress_updates],
            "problem_region": {
                "window_hz": [PROBLEM_REGION_LOW_HZ, PROBLEM_REGION_HIGH_HZ],
                "baseline_min_db": float(self.baseline_candidate.problem_region_min_db_260_340),
                "best_min_db": float(self.best_candidate.problem_region_min_db_260_340),
                "delta_min_db": self.problem_region_delta_min_db,
                "baseline_mean_db": float(self.baseline_candidate.problem_region_mean_db_260_340),
                "best_mean_db": float(self.best_candidate.problem_region_mean_db_260_340),
                "delta_mean_db": self.problem_region_delta_mean_db,
                "reading": self.bounded_problem_region_reading,
            },
        }


def _problem_region_stats(packet: MinimalBridgePacket) -> tuple[float, float]:
    mask = (packet.frequency_hz >= PROBLEM_REGION_LOW_HZ) & (packet.frequency_hz <= PROBLEM_REGION_HIGH_HZ)
    if packet.status != "success" or not np.any(mask):
        return float("nan"), float("nan")
    values = packet.spl_db[mask]
    return float(np.min(values)), float(np.mean(values))


def _build_candidate_packet(
    candidate_id: int,
    resonator_enabled: int,
    packet: MinimalBridgePacket,
    resonator_slot_id: str | None,
    resonator_normalized_values: dict[str, float],
    resonator_physical_values: dict[str, float],
    resonator_mapping_surface: dict[str, str],
) -> CandidateEvaluation:
    problem_min, problem_mean = _problem_region_stats(packet)
    return CandidateEvaluation(
        candidate_id=candidate_id,
        resonator_enabled=resonator_enabled,
        resonator_slot_id=resonator_slot_id,
        resonator_normalized_values=resonator_normalized_values,
        resonator_physical_values=resonator_physical_values,
        resonator_mapping_surface=resonator_mapping_surface,
        packet_status=packet.status,
        warnings=list(packet.warnings),
        score=compute_score(packet),
        problem_region_min_db_260_340=problem_min,
        problem_region_mean_db_260_340=problem_mean,
    )


def _append_resonator_term(candidate_model: dict[str, Any], radiator_id: str, spl_observable_id: str) -> None:
    observations = candidate_model.get("observations")
    if not isinstance(observations, list):
        raise RealExamplePOCError("model_dict['observations'] must be a list")
    for observation in observations:
        if isinstance(observation, dict) and observation.get("id") == spl_observable_id:
            terms = observation.setdefault("terms", [])
            if not isinstance(terms, list):
                raise RealExamplePOCError(f"observations[id={spl_observable_id}].terms must be a list")
            terms.append({"target": radiator_id, "distance": "1 m", "radiation_space": "2pi"})
            return
    raise RealExamplePOCError(f"missing declared SPL observation {spl_observable_id!r}")


def _apply_resonator_parameters(config: RealExamplePOCConfig, normalized_values: tuple[float, ...]) -> tuple[dict[str, float], dict[str, float], dict[str, str], dict[str, Any], dict[str, Any]]:
    if len(normalized_values) != len(config.resonator_variable_specs):
        raise RealExamplePOCError("resonator normalized value count does not match variable spec count")

    slot_spec = config.resonator_slot_spec
    waveguide = {
        "id": slot_spec.waveguide_id,
        "type": "waveguide_1d",
        "node_a": slot_spec.attach_node,
        "node_b": slot_spec.waveguide_node_b,
        "length": "0.00 cm",
        "area_start": "0.00 cm2",
        "area_end": "0.00 cm2",
        "profile": "conical",
        "segments": 8,
    }
    radiator = {
        "id": slot_spec.radiator_id,
        "type": "radiator",
        "node": slot_spec.waveguide_node_b,
        "model": "infinite_baffle_piston",
        "area": "0.00 cm2",
    }
    normalized_map: dict[str, float] = {}
    physical_map: dict[str, float] = {}
    mapping_surface: dict[str, str] = dict(slot_spec.mapping_surface)
    for spec, norm_value in zip(config.resonator_variable_specs, normalized_values):
        normalized = float(norm_value)
        physical = spec.normalized_to_physical(normalized)
        physical_text = spec.format_physical(physical)
        normalized_map[spec.name] = normalized
        physical_map[spec.name] = physical
        for path in spec.mapping_paths:
            mapping_surface[path] = physical_text
            if path.endswith("opt_res_pipe].length"):
                waveguide["length"] = physical_text
            elif path.endswith("opt_res_pipe].area_start"):
                waveguide["area_start"] = physical_text
            elif path.endswith("opt_res_pipe].area_end"):
                waveguide["area_end"] = physical_text
            elif path.endswith("opt_res_rad].area"):
                radiator["area"] = physical_text
            else:
                raise RealExamplePOCError(f"unsupported resonator mapping path: {path}")
    return normalized_map, physical_map, mapping_surface, waveguide, radiator


def apply_fixed_real_example_resonator_candidate(
    normalized_model: dict[str, Any],
    config: RealExamplePOCConfig,
    resonator_enabled: int,
    resonator_normalized_values: tuple[float, ...],
    spl_observable_id: str = "spl_total",
) -> tuple[dict[str, Any], str | None, dict[str, float], dict[str, float], dict[str, str]]:
    if int(resonator_enabled) not in (0, 1):
        raise RealExamplePOCError("resonator_enabled must be 0 or 1")
    candidate_model = deepcopy(normalized_model)
    if int(resonator_enabled) == 0:
        return candidate_model, None, {}, {}, {}

    elements = candidate_model.get("elements")
    if not isinstance(elements, list):
        raise RealExamplePOCError("normalized kernel model must contain an elements list")
    element_ids = {element.get("id") for element in elements if isinstance(element, dict)}
    slot_spec = config.resonator_slot_spec
    if slot_spec.waveguide_id in element_ids or slot_spec.radiator_id in element_ids:
        raise ResonatorMappingError("kernel-normalized baseline model already contains optional resonator ids")
    normalized_map, physical_map, mapping_surface, waveguide, radiator = _apply_resonator_parameters(config, resonator_normalized_values)
    elements.append(waveguide)
    elements.append(radiator)
    _append_resonator_term(candidate_model, slot_spec.radiator_id, spl_observable_id)
    return candidate_model, slot_spec.slot_id, normalized_map, physical_map, mapping_surface


def _candidate_matrix(config: RealExamplePOCConfig) -> tuple[tuple[float, ...], ...]:
    baseline = tuple(spec.physical_to_normalized(spec.enabled_baseline_physical) for spec in config.resonator_variable_specs)
    if config.search_budget == 1:
        return (baseline,)
    rng = np.random.default_rng(config.random_seed)
    random_rows = rng.uniform(low=0.0, high=1.0, size=(config.search_budget - 1, len(config.resonator_variable_specs)))
    rows = [baseline]
    rows.extend(tuple(float(value) for value in row) for row in random_rows)
    return tuple(rows)


def run_real_example_single_resonator_poc(
    *,
    normalized_model: dict[str, Any],
    normalized_model_summary: dict[str, Any],
    frequencies_hz: np.ndarray,
    bridge_runner: BridgeRunner,
    spl_observable_id: str = "spl_total",
    config: RealExamplePOCConfig = DEFAULT_POC_CONFIG,
) -> RealExamplePOCExecutionResult:
    baseline_packet = bridge_runner(deepcopy(normalized_model), frequencies_hz)
    baseline_candidate = _build_candidate_packet(
        candidate_id=-1,
        resonator_enabled=0,
        packet=baseline_packet,
        resonator_slot_id=None,
        resonator_normalized_values={},
        resonator_physical_values={},
        resonator_mapping_surface={},
    )

    best_candidate = None
    best_packet = None
    candidate_evaluations: list[CandidateEvaluation] = []
    progress_updates: list[dict[str, Any]] = []
    successful_count = 0
    failed_count = 0

    for candidate_id, normalized_values in enumerate(_candidate_matrix(config)):
        candidate_model, slot_id, normalized_map, physical_map, mapping_surface = apply_fixed_real_example_resonator_candidate(
            normalized_model=normalized_model,
            config=config,
            resonator_enabled=1,
            resonator_normalized_values=normalized_values,
            spl_observable_id=spl_observable_id,
        )
        packet = bridge_runner(candidate_model, frequencies_hz)
        evaluation = _build_candidate_packet(
            candidate_id=candidate_id,
            resonator_enabled=1,
            packet=packet,
            resonator_slot_id=slot_id,
            resonator_normalized_values=normalized_map,
            resonator_physical_values=physical_map,
            resonator_mapping_surface=mapping_surface,
        )
        candidate_evaluations.append(evaluation)
        if evaluation.succeeded:
            successful_count += 1
        else:
            failed_count += 1
        if best_candidate is None or evaluation.score.score < best_candidate.score.score:
            best_candidate = evaluation
            best_packet = packet
            progress_updates.append(
                {
                    "candidate_id": candidate_id,
                    "best_so_far_score": float(evaluation.score.score),
                    "best_so_far_resonator_parameters": {key: float(value) for key, value in physical_map.items()},
                    "best_so_far_problem_region_min_db": float(evaluation.problem_region_min_db_260_340),
                }
            )

    if best_candidate is None or best_packet is None:
        raise RealExamplePOCError("search budget produced no resonator-enabled candidates")

    return RealExamplePOCExecutionResult(
        normalized_model_summary=normalized_model_summary,
        config=config,
        baseline_candidate=baseline_candidate,
        best_candidate=best_candidate,
        baseline_packet=baseline_packet,
        best_packet=best_packet,
        candidate_evaluations=tuple(candidate_evaluations),
        progress_updates=tuple(progress_updates),
        attempted_count=len(candidate_evaluations),
        successful_count=successful_count,
        failed_count=failed_count,
    )
