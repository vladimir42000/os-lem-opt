from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_001.score import ScoreResult, compute_score
from os_lem_opt.opt_dev_003.search import CandidateEvaluation as NonResCandidateEvaluation
from os_lem_opt.opt_dev_003.search import SearchExecutionResult as NonResSearchExecutionResult
from os_lem_opt.opt_dev_003.search import run_bounded_mixed_search

from .config import SearchConfig
from .model_mutation import apply_optional_resonator_candidate, validate_resonator_slot_surface


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: int
    geometry_normalized_values: dict[str, float]
    geometry_physical_values: dict[str, float]
    source_position_slot: str
    source_slot_mapping: dict[str, str]
    resonator_enabled: int
    resonator_slot_id: str | None
    resonator_normalized_values: dict[str, float]
    resonator_physical_values: dict[str, float]
    resonator_mapping_surface: dict[str, str]
    packet_status: str
    warning_count: int
    warnings: list[str]
    score: ScoreResult

    @property
    def succeeded(self) -> bool:
        return self.packet_status == "success"

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": int(self.candidate_id),
            "geometry_normalized_values": {key: float(value) for key, value in self.geometry_normalized_values.items()},
            "geometry_physical_values": {key: float(value) for key, value in self.geometry_physical_values.items()},
            "source_position_slot": self.source_position_slot,
            "source_slot_mapping": dict(self.source_slot_mapping),
            "resonator_enabled": int(self.resonator_enabled),
            "resonator_slot_id": self.resonator_slot_id,
            "resonator_normalized_values": {key: float(value) for key, value in self.resonator_normalized_values.items()},
            "resonator_physical_values": {key: float(value) for key, value in self.resonator_physical_values.items()},
            "resonator_mapping_surface": dict(self.resonator_mapping_surface),
            "packet_status": self.packet_status,
            "warning_count": int(self.warning_count),
            "warnings": list(self.warnings),
            "succeeded": bool(self.succeeded),
            "score": self.score.as_dict(),
        }


@dataclass(frozen=True)
class SearchExecutionResult:
    baseline_candidate: CandidateEvaluation
    candidate_evaluations: tuple[CandidateEvaluation, ...]
    best_non_resonator_candidate: CandidateEvaluation
    best_resonator_enabled_candidate: CandidateEvaluation
    overall_best_candidate: CandidateEvaluation
    baseline_packet: MinimalBridgePacket
    best_non_resonator_packet: MinimalBridgePacket
    best_resonator_enabled_packet: MinimalBridgePacket
    overall_best_packet: MinimalBridgePacket
    attempted_count: int
    successful_count: int
    failed_count: int
    resonator_disabled_count: int
    resonator_enabled_count: int
    slot_evaluation_counts: dict[str, int]
    search_config: SearchConfig

    def as_dict(self) -> dict[str, Any]:
        baseline_score = self.baseline_candidate.score.score
        non_res_score = self.best_non_resonator_candidate.score.score
        res_score = self.best_resonator_enabled_candidate.score.score
        overall_score = self.overall_best_candidate.score.score
        return {
            "search_config": self.search_config.as_dict(),
            "baseline": self.baseline_candidate.as_dict(),
            "best_non_resonator": self.best_non_resonator_candidate.as_dict(),
            "best_resonator_enabled": self.best_resonator_enabled_candidate.as_dict(),
            "overall_best_candidate": self.overall_best_candidate.as_dict(),
            "score_delta_non_resonator_vs_baseline": float(non_res_score - baseline_score),
            "score_delta_resonator_enabled_vs_baseline": float(res_score - baseline_score),
            "score_delta_resonator_enabled_vs_non_resonator": float(res_score - non_res_score),
            "score_delta_overall_vs_baseline": float(overall_score - baseline_score),
            "candidate_counts": {
                "attempted": int(self.attempted_count),
                "successful": int(self.successful_count),
                "failed": int(self.failed_count),
                "resonator_disabled": int(self.resonator_disabled_count),
                "resonator_enabled": int(self.resonator_enabled_count),
            },
            "slot_evaluation_counts": {key: int(value) for key, value in sorted(self.slot_evaluation_counts.items())},
            "candidates": [candidate.as_dict() for candidate in self.candidate_evaluations],
        }


BridgeRunner = Callable[[dict[str, Any], np.ndarray], MinimalBridgePacket]



def _convert_non_resonator_candidate(candidate: NonResCandidateEvaluation, candidate_id: int) -> CandidateEvaluation:
    return CandidateEvaluation(
        candidate_id=candidate_id,
        geometry_normalized_values=dict(candidate.normalized_values),
        geometry_physical_values=dict(candidate.physical_values),
        source_position_slot=candidate.source_position_slot,
        source_slot_mapping=dict(candidate.source_slot_mapping),
        resonator_enabled=0,
        resonator_slot_id=None,
        resonator_normalized_values={},
        resonator_physical_values={},
        resonator_mapping_surface={},
        packet_status=candidate.packet_status,
        warning_count=candidate.warning_count,
        warnings=list(candidate.warnings),
        score=candidate.score,
    )



def _enabled_candidate_grid(config: SearchConfig) -> tuple[tuple[tuple[float, ...], str, tuple[float, ...]], ...]:
    if config.enabled_explicit_candidates is not None:
        return tuple(
            (
                tuple(float(value) for value in geometry_values),
                str(slot_id),
                tuple(float(value) for value in resonator_values),
            )
            for geometry_values, slot_id, resonator_values in config.enabled_explicit_candidates
        )
    rng = np.random.default_rng(config.random_seed)
    geometry_matrix = rng.uniform(low=0.0, high=1.0, size=(config.enabled_budget, len(config.geometry_variable_specs)))
    resonator_matrix = rng.uniform(low=0.0, high=1.0, size=(config.enabled_budget, len(config.resonator_variable_specs)))
    slot_ids = tuple(spec.slot_id for spec in config.source_slot_specs)
    slot_indices = rng.integers(low=0, high=len(slot_ids), size=config.enabled_budget)
    return tuple(
        (
            tuple(float(value) for value in geometry_matrix[row_index]),
            slot_ids[int(slot_indices[row_index])],
            tuple(float(value) for value in resonator_matrix[row_index]),
        )
        for row_index in range(config.enabled_budget)
    )



def _evaluate_enabled_candidate(
    candidate_id: int,
    baseline_model: dict[str, Any],
    geometry_normalized_values: tuple[float, ...],
    source_slot_id: str,
    resonator_normalized_values: tuple[float, ...],
    config: SearchConfig,
    frequencies_hz: np.ndarray,
    bridge_runner: BridgeRunner,
) -> tuple[CandidateEvaluation, MinimalBridgePacket]:
    (
        candidate_model,
        geometry_normalized_map,
        geometry_physical_map,
        source_slot_mapping,
        resonator_slot_id,
        resonator_normalized_map,
        resonator_physical_map,
        resonator_mapping_surface,
    ) = apply_optional_resonator_candidate(
        baseline_model=baseline_model,
        config=config,
        geometry_normalized_values=geometry_normalized_values,
        source_slot_id=source_slot_id,
        resonator_enabled=1,
        resonator_normalized_values=resonator_normalized_values,
    )
    packet = bridge_runner(candidate_model, frequencies_hz)
    score = compute_score(packet)
    evaluation = CandidateEvaluation(
        candidate_id=candidate_id,
        geometry_normalized_values=geometry_normalized_map,
        geometry_physical_values=geometry_physical_map,
        source_position_slot=source_slot_id,
        source_slot_mapping=source_slot_mapping,
        resonator_enabled=1,
        resonator_slot_id=resonator_slot_id,
        resonator_normalized_values=resonator_normalized_map,
        resonator_physical_values=resonator_physical_map,
        resonator_mapping_surface=resonator_mapping_surface,
        packet_status=packet.status,
        warning_count=len(packet.warnings),
        warnings=list(packet.warnings),
        score=score,
    )
    return evaluation, packet



def run_optional_single_resonator_search(
    baseline_model: dict[str, Any],
    frequencies_hz: np.ndarray,
    bridge_runner: BridgeRunner,
    config: SearchConfig,
) -> SearchExecutionResult:
    validate_resonator_slot_surface(baseline_model, config)
    non_res_result: NonResSearchExecutionResult = run_bounded_mixed_search(
        baseline_model=baseline_model,
        frequencies_hz=frequencies_hz,
        bridge_runner=bridge_runner,
        config=config.disabled_anchor_config,
    )
    baseline_candidate = _convert_non_resonator_candidate(non_res_result.baseline_candidate, candidate_id=-1)
    best_non_res_candidate = _convert_non_resonator_candidate(non_res_result.best_candidate, candidate_id=-2)
    baseline_packet = non_res_result.baseline_packet
    best_non_res_packet = non_res_result.best_packet

    candidate_evaluations: list[CandidateEvaluation] = [
        _convert_non_resonator_candidate(candidate, candidate_id=index)
        for index, candidate in enumerate(non_res_result.candidate_evaluations)
    ]
    successful_count = non_res_result.successful_count
    failed_count = non_res_result.failed_count
    slot_evaluation_counts = dict(non_res_result.slot_evaluation_counts)

    best_resonator_candidate: CandidateEvaluation | None = None
    best_resonator_packet: MinimalBridgePacket | None = None
    start_id = len(candidate_evaluations)
    for offset, (geometry_values, slot_id, resonator_values) in enumerate(_enabled_candidate_grid(config)):
        evaluation, packet = _evaluate_enabled_candidate(
            candidate_id=start_id + offset,
            baseline_model=baseline_model,
            geometry_normalized_values=geometry_values,
            source_slot_id=slot_id,
            resonator_normalized_values=resonator_values,
            config=config,
            frequencies_hz=frequencies_hz,
            bridge_runner=bridge_runner,
        )
        candidate_evaluations.append(evaluation)
        slot_evaluation_counts[slot_id] = slot_evaluation_counts.get(slot_id, 0) + 1
        if evaluation.succeeded:
            successful_count += 1
        else:
            failed_count += 1
        if best_resonator_candidate is None or evaluation.score.score < best_resonator_candidate.score.score:
            best_resonator_candidate = evaluation
            best_resonator_packet = packet

    if best_resonator_candidate is None or best_resonator_packet is None:
        raise RuntimeError("enabled resonator candidate set must not be empty")

    overall_best_candidate = best_non_res_candidate
    overall_best_packet = best_non_res_packet
    if best_resonator_candidate.score.score < best_non_res_candidate.score.score:
        overall_best_candidate = best_resonator_candidate
        overall_best_packet = best_resonator_packet

    return SearchExecutionResult(
        baseline_candidate=baseline_candidate,
        candidate_evaluations=tuple(candidate_evaluations),
        best_non_resonator_candidate=best_non_res_candidate,
        best_resonator_enabled_candidate=best_resonator_candidate,
        overall_best_candidate=overall_best_candidate,
        baseline_packet=baseline_packet,
        best_non_resonator_packet=best_non_res_packet,
        best_resonator_enabled_packet=best_resonator_packet,
        overall_best_packet=overall_best_packet,
        attempted_count=len(candidate_evaluations),
        successful_count=successful_count,
        failed_count=failed_count,
        resonator_disabled_count=len(non_res_result.candidate_evaluations),
        resonator_enabled_count=len(candidate_evaluations) - len(non_res_result.candidate_evaluations),
        slot_evaluation_counts=slot_evaluation_counts,
        search_config=config,
    )
