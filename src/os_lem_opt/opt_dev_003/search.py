from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_001.score import ScoreResult, compute_score

from .config import SearchConfig
from .model_mutation import apply_mixed_candidate, validate_fixed_template_surface


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: int
    normalized_values: dict[str, float]
    physical_values: dict[str, float]
    source_position_slot: str
    source_slot_mapping: dict[str, str]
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
            "normalized_values": {key: float(value) for key, value in self.normalized_values.items()},
            "physical_values": {key: float(value) for key, value in self.physical_values.items()},
            "source_position_slot": self.source_position_slot,
            "source_slot_mapping": dict(self.source_slot_mapping),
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
    best_candidate: CandidateEvaluation
    baseline_packet: MinimalBridgePacket
    best_packet: MinimalBridgePacket
    attempted_count: int
    successful_count: int
    failed_count: int
    slot_evaluation_counts: dict[str, int]
    search_config: SearchConfig

    def as_dict(self) -> dict[str, Any]:
        baseline_score = self.baseline_candidate.score.score
        best_score = self.best_candidate.score.score
        return {
            "search_config": self.search_config.as_dict(),
            "baseline": self.baseline_candidate.as_dict(),
            "best_candidate": self.best_candidate.as_dict(),
            "score_delta_vs_baseline": float(best_score - baseline_score),
            "candidate_counts": {
                "attempted": int(self.attempted_count),
                "successful": int(self.successful_count),
                "failed": int(self.failed_count),
            },
            "slot_evaluation_counts": {key: int(value) for key, value in sorted(self.slot_evaluation_counts.items())},
            "candidates": [candidate.as_dict() for candidate in self.candidate_evaluations],
        }


BridgeRunner = Callable[[dict[str, Any], np.ndarray], MinimalBridgePacket]



def _candidate_grid(config: SearchConfig) -> tuple[tuple[tuple[float, ...], str], ...]:
    if config.explicit_candidates is not None:
        return tuple((tuple(float(value) for value in geometry_values), str(slot_id)) for geometry_values, slot_id in config.explicit_candidates)
    rng = np.random.default_rng(config.random_seed)
    geometry_matrix = rng.uniform(
        low=0.0,
        high=1.0,
        size=(config.budget, len(config.geometry_variable_specs)),
    )
    slot_ids = tuple(spec.slot_id for spec in config.source_slot_specs)
    slot_indices = rng.integers(low=0, high=len(slot_ids), size=config.budget)
    return tuple(
        (tuple(float(value) for value in geometry_matrix[row_index]), slot_ids[int(slot_indices[row_index])])
        for row_index in range(config.budget)
    )



def _evaluate_candidate(
    candidate_id: int,
    baseline_model: dict[str, Any],
    geometry_normalized_values: tuple[float, ...],
    source_slot_id: str,
    config: SearchConfig,
    frequencies_hz: np.ndarray,
    bridge_runner: BridgeRunner,
) -> tuple[CandidateEvaluation, MinimalBridgePacket]:
    candidate_model, normalized_map, physical_map, slot_mapping = apply_mixed_candidate(
        baseline_model=baseline_model,
        config=config,
        geometry_normalized_values=geometry_normalized_values,
        source_slot_id=source_slot_id,
    )
    packet = bridge_runner(candidate_model, frequencies_hz)
    score = compute_score(packet)
    evaluation = CandidateEvaluation(
        candidate_id=candidate_id,
        normalized_values=normalized_map,
        physical_values=physical_map,
        source_position_slot=source_slot_id,
        source_slot_mapping=slot_mapping,
        packet_status=packet.status,
        warning_count=len(packet.warnings),
        warnings=list(packet.warnings),
        score=score,
    )
    return evaluation, packet



def build_baseline_candidate(
    baseline_model: dict[str, Any],
    frequencies_hz: np.ndarray,
    config: SearchConfig,
    bridge_runner: BridgeRunner,
) -> tuple[CandidateEvaluation, MinimalBridgePacket]:
    baseline_geometry = tuple(spec.baseline_normalized for spec in config.geometry_variable_specs)
    return _evaluate_candidate(
        candidate_id=-1,
        baseline_model=baseline_model,
        geometry_normalized_values=baseline_geometry,
        source_slot_id=config.baseline_source_slot_id,
        config=config,
        frequencies_hz=frequencies_hz,
        bridge_runner=bridge_runner,
    )



def run_bounded_mixed_search(
    baseline_model: dict[str, Any],
    frequencies_hz: np.ndarray,
    bridge_runner: BridgeRunner,
    config: SearchConfig,
) -> SearchExecutionResult:
    validate_fixed_template_surface(baseline_model, config)
    baseline_candidate, baseline_packet = build_baseline_candidate(
        baseline_model=baseline_model,
        frequencies_hz=frequencies_hz,
        config=config,
        bridge_runner=bridge_runner,
    )

    candidate_evaluations: list[CandidateEvaluation] = []
    successful_count = 0
    failed_count = 0
    slot_evaluation_counts = {spec.slot_id: 0 for spec in config.source_slot_specs}
    best_candidate = baseline_candidate
    best_packet = baseline_packet

    for candidate_id, (geometry_values, slot_id) in enumerate(_candidate_grid(config)):
        evaluation, packet = _evaluate_candidate(
            candidate_id=candidate_id,
            baseline_model=baseline_model,
            geometry_normalized_values=geometry_values,
            source_slot_id=slot_id,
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
        if evaluation.score.score < best_candidate.score.score:
            best_candidate = evaluation
            best_packet = packet

    return SearchExecutionResult(
        baseline_candidate=baseline_candidate,
        candidate_evaluations=tuple(candidate_evaluations),
        best_candidate=best_candidate,
        baseline_packet=baseline_packet,
        best_packet=best_packet,
        attempted_count=len(candidate_evaluations),
        successful_count=successful_count,
        failed_count=failed_count,
        slot_evaluation_counts=slot_evaluation_counts,
        search_config=config,
    )
