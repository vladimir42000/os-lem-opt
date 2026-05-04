from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket, _as_1d_complex_array, _as_1d_real_array, _coerce_warning_list, _extract_frequency_hz, _extract_status, _validate_lengths

from .config import DEFAULT_POC_CONFIG, PATCH_NAME, REAL_EXAMPLE_BASENAME
from .kernel_parity import GDN13GatedConeSurfaceResult, consume_gdn13_parity_gate_model_packet_and_cone_surface, verify_required_os_lem_repo
from .plots import write_baseline_outputs, write_best_vs_baseline_comparison, write_progress_outputs
from .search import RealExamplePOCExecutionResult, run_real_example_single_resonator_poc


class OutputContractBlocked(RuntimeError):
    """Safe-block signal for accepted solver output contract failures."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _blocked_invalid_cone_excursion_reason(detail: str) -> str:
    return (
        "accepted os-lem cone-excursion export did not provide a valid cone_excursion_mm "
        f"1D real-valued array; {detail}. OPT did not fabricate cone excursion, "
        "remove the excursion constraint, or accept a resonator interpretation"
    )


def _as_valid_cone_excursion_array(value: Any) -> np.ndarray:
    if value is None:
        raise OutputContractBlocked("blocked_invalid_cone_excursion", _blocked_invalid_cone_excursion_reason("surface is missing"))
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise OutputContractBlocked("blocked_invalid_cone_excursion", _blocked_invalid_cone_excursion_reason(f"surface is {raw.ndim}D, not 1D"))
    if raw.size == 0:
        raise OutputContractBlocked("blocked_invalid_cone_excursion", _blocked_invalid_cone_excursion_reason("surface is empty"))
    if np.iscomplexobj(raw):
        raise OutputContractBlocked("blocked_invalid_cone_excursion", _blocked_invalid_cone_excursion_reason("surface is complex-valued, not real-valued"))
    try:
        array = _as_1d_real_array("cone_excursion_mm", value)
    except Exception as exc:  # BridgeContractError comes from OPT-DEV-001 bridge internals.
        raise OutputContractBlocked("blocked_invalid_cone_excursion", _blocked_invalid_cone_excursion_reason(str(exc))) from exc
    if not np.all(np.isfinite(array)):
        raise OutputContractBlocked("blocked_invalid_cone_excursion", _blocked_invalid_cone_excursion_reason("surface contains NaN or infinite values"))
    return array


def _packet_to_jsonable(packet: MinimalBridgePacket) -> dict[str, Any]:
    return {
        "status": packet.status,
        "warnings": list(packet.warnings),
        "frequency_hz": packet.frequency_hz.tolist(),
        "spl_db": packet.spl_db.tolist(),
        "zin_complex_ohm": [{"real": float(value.real), "imag": float(value.imag)} for value in packet.zin_complex_ohm],
        "cone_excursion_mm": packet.cone_excursion_mm.tolist(),
    }


def _accepted_exported_cone_excursion_for_frequency(
    accepted_cone_excursion_mm: np.ndarray,
    frequency_hz: np.ndarray,
) -> np.ndarray:
    """Return the os-lem-owned exported cone-excursion surface aligned to frequency.

    The accepted cone-excursion export is the only cone-excursion authority for
    this repair. OPT does not reconstruct cone excursion and does not require the
    solver result facade to expose ``result.cone_excursion_mm`` when the accepted
    export has already supplied a valid aligned surface.
    """

    cone = _as_valid_cone_excursion_array(accepted_cone_excursion_mm)
    if cone.shape != frequency_hz.shape:
        raise OutputContractBlocked(
            "blocked_invalid_cone_excursion",
            _blocked_invalid_cone_excursion_reason(
                f"exported surface shape {cone.shape} is not aligned with solver frequency shape {frequency_hz.shape}"
            ),
        )
    return cone


def _run_declared_solver_bridge(
    model_dict: dict[str, Any],
    frequencies_hz: np.ndarray,
    *,
    spl_observable: str,
    accepted_cone_excursion_mm: np.ndarray,
) -> MinimalBridgePacket:
    """Use the accepted solver callable with the accepted cone-excursion export.

    This remains the same minimal packet shape: status, warnings, frequency_hz,
    spl_db, zin_complex_ohm, cone_excursion_mm. It does not call parser/assembly/
    solve internals and does not expose any broader return packet. The
    cone-excursion values come from the accepted os-lem export, not from an
    optimizer-side reconstruction and not from an assumed solver facade field.
    """

    from os_lem.api import run_simulation  # accepted solver callable

    sweep_hz = _as_1d_real_array("frequency_hz", frequencies_hz)
    accepted_cone = _accepted_exported_cone_excursion_for_frequency(accepted_cone_excursion_mm, sweep_hz)
    try:
        result = run_simulation(model_dict, sweep_hz)
    except Exception as exc:  # pragma: no cover - integration failure path
        return MinimalBridgePacket(
            status="failure",
            warnings=[f"bridge exception: {exc}", "cone_excursion_mm supplied by accepted os-lem cone-excursion export"],
            frequency_hz=sweep_hz,
            spl_db=np.full(sweep_hz.shape, np.nan, dtype=float),
            zin_complex_ohm=np.full(sweep_hz.shape, np.nan + 0.0j, dtype=complex),
            cone_excursion_mm=accepted_cone,
        )

    frequency_hz = _extract_frequency_hz(result, sweep_hz)
    cone_for_result = _accepted_exported_cone_excursion_for_frequency(accepted_cone, frequency_hz)
    warnings = _coerce_warning_list(getattr(result, "warnings", None))
    warnings.append("cone_excursion_mm supplied by accepted os-lem cone-excursion export")
    packet = MinimalBridgePacket(
        status=_extract_status(result),
        warnings=warnings,
        frequency_hz=frequency_hz,
        spl_db=_as_1d_real_array("spl_db", result.get_series(spl_observable)),
        zin_complex_ohm=_as_1d_complex_array("zin_complex_ohm", getattr(result, "zin_complex_ohm", None)),
        cone_excursion_mm=cone_for_result,
    )
    _validate_lengths(packet)
    return packet


def _base_summary(
    *,
    repo_info: dict[str, str],
    real_example_file: Path,
    consumption: GDN13GatedConeSurfaceResult,
) -> dict[str, Any]:
    data = consumption.as_dict()
    summary = {
        "patch_name": PATCH_NAME,
        "oslem_consumed_commit": repo_info["head_short"],
        "oslem_head_is_expected_export_commit": repo_info["head_short"] == "04a826e",
        "oslem_branch": repo_info["branch"],
        "real_example_authority_file": str(real_example_file),
        "parity_callable_import_status": consumption.parity_callable_import_status,
        "parity_callable_path_used": consumption.parity_callable_path_used,
        "model_packet_callable_import_status": consumption.model_packet_callable_import_status,
        "model_packet_callable_path_used": consumption.model_packet_callable_path_used,
        "cone_excursion_callable_import_status": consumption.cone_excursion_callable_import_status,
        "cone_excursion_callable_path_used": consumption.cone_excursion_callable_path_used,
        "baseline_parity_gate_status": consumption.baseline_parity_gate_status,
        "model_packet_status": consumption.model_packet_status,
        "cone_excursion_surface_status": consumption.cone_excursion_surface_status,
        "combined_gate_status": consumption.combined_gate_status,
        "case_id": consumption.case_id,
        "kernel_commit_basis": consumption.kernel_commit_basis,
        "contract_name": consumption.contract_name,
        "optimizer_gate_status": consumption.optimizer_gate_status,
        "spl_observable": consumption.spl_observable,
        "spl_reference": consumption.spl_reference,
        "spl_band_hz": data["spl_band_hz"],
        "spl_parity_passed": consumption.spl_parity_passed,
        "spl_mae_db": consumption.spl_mae_db,
        "spl_rms_db": consumption.spl_rms_db,
        "impedance_parity_passed": consumption.impedance_parity_passed,
        "ze_mae_ohm": consumption.ze_mae_ohm,
        "impedance_observable": consumption.impedance_observable,
        "full_band_spl_claim": consumption.full_band_spl_claim,
        "mouth_only_spl_claim": consumption.mouth_only_spl_claim,
        "normalization_owner": consumption.normalization_owner,
        "model_construction_owner": consumption.model_construction_owner,
        "model_dict_present": consumption.model_dict_present,
        "frequencies_hz_present": consumption.frequencies_hz_present,
        "cone_excursion_mm_present": consumption.cone_excursion_mm_present,
        "cone_excursion_mm_1d": consumption.cone_excursion_mm_1d,
        "cone_excursion_mm_real": consumption.cone_excursion_mm_real,
        "cone_excursion_mm_finite": consumption.cone_excursion_mm_finite,
        "cone_excursion_frequency_aligned": consumption.cone_excursion_frequency_aligned,
        "cone_excursion_convention": consumption.cone_excursion_convention,
        "cone_excursion_surface_owner": consumption.cone_excursion_surface_owner,
        "cone_excursion_surface_source": consumption.cone_excursion_surface_source,
        "solver_callable": consumption.solver_callable,
        "resonator_poc_executed": False,
        "resonator_poc_skipped_reason": consumption.resonator_poc_skipped_reason,
        "thresholds": data.get("thresholds"),
        "limitations": data.get("limitations"),
        "artifact_paths": data.get("artifact_paths"),
        "parity_summary_path": consumption.parity_summary_path,
        "returned_parity_fields": data["returned_parity_fields"],
        "returned_model_packet_fields": data["returned_model_packet_fields"],
        "returned_cone_excursion_fields": data["returned_cone_excursion_fields"],
        "model_dict_consumed_from_oslem": data["model_dict_consumed_from_oslem"],
        "frequencies_hz_consumed_from_oslem": data["frequencies_hz_consumed_from_oslem"],
        "cone_excursion_mm_consumed_from_oslem": data["cone_excursion_mm_consumed_from_oslem"],
        "no_optimizer_owned_normalization_parity_model_construction_or_cone_excursion_semantics_introduced": True,
        "no_optimizer_owned_normalization_parity_or_model_construction_semantics_introduced": True,
        "mouth_only_front_only_full_band_spl_not_used_as_gate": True,
        "output_contract_status": "not_reached",
        "output_contract_blocker": None,
    }
    return summary


def _write_summary(output_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "real_example_gdn13_cone_excursion_surface_gated_rerun_summary.json"
    summary["summary_path"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _apply_output_contract_block(summary: dict[str, Any], blocked: OutputContractBlocked) -> None:
    summary["output_contract_status"] = blocked.status
    summary["output_contract_blocker"] = blocked.reason
    summary["resonator_poc_executed"] = False
    summary["resonator_poc_skipped_reason"] = blocked.reason
    summary["combined_gate_status"] = "passed"
    summary["baseline_parity_gate_status"] = "passed"
    summary["model_packet_status"] = "passed"


def execute_real_example_poc_run(os_lem_repo: Path, real_example_file: Path, output_dir: Path) -> dict[str, Any]:
    repo_info = verify_required_os_lem_repo(os_lem_repo)
    output_dir.mkdir(parents=True, exist_ok=True)

    consumption = consume_gdn13_parity_gate_model_packet_and_cone_surface(
        os_lem_repo=os_lem_repo,
        real_example_file=real_example_file,
        output_dir=output_dir / "kernel_gdn13_cone_excursion_surface_gate",
    )

    summary = _base_summary(repo_info=repo_info, real_example_file=real_example_file, consumption=consumption)

    if not consumption.gate_passed:
        return _write_summary(output_dir, summary)

    if consumption.model_dict is None or consumption.frequencies_hz is None:
        summary["resonator_poc_executed"] = False
        summary["resonator_poc_skipped_reason"] = (
            "combined gate was marked passed but os-lem-owned model_dict or frequencies_hz was unavailable; "
            "OPT did not use fallback normalization or model construction"
        )
        return _write_summary(output_dir, summary)

    if consumption.cone_excursion_mm is None:
        summary["resonator_poc_executed"] = False
        summary["resonator_poc_skipped_reason"] = (
            "combined gate was marked passed but os-lem-owned cone_excursion_mm was unavailable; "
            "OPT did not reconstruct cone excursion or remove the excursion constraint"
        )
        return _write_summary(output_dir, summary)

    normalized_model_path = output_dir / "kernel_owned_gdn13_model_dict.json"
    normalized_model_path.write_text(json.dumps(consumption.model_dict, indent=2), encoding="utf-8")
    frequency_path = output_dir / "kernel_owned_gdn13_frequencies_hz.json"
    frequency_path.write_text(json.dumps(consumption.frequencies_hz.tolist(), indent=2), encoding="utf-8")
    cone_excursion_path = output_dir / "kernel_owned_gdn13_cone_excursion_mm.json"
    cone_excursion_path.write_text(json.dumps(consumption.cone_excursion_mm.tolist(), indent=2), encoding="utf-8")

    bridge = lambda model_dict, frequencies_hz: _run_declared_solver_bridge(  # noqa: E731 - bounded local adapter
        model_dict,
        frequencies_hz,
        spl_observable=str(consumption.spl_observable),
        accepted_cone_excursion_mm=consumption.cone_excursion_mm,
    )

    try:
        baseline_output_contract_packet = bridge(consumption.model_dict, consumption.frequencies_hz)
    except OutputContractBlocked as blocked:
        _apply_output_contract_block(summary, blocked)
        return _write_summary(output_dir, summary)

    summary["output_contract_status"] = "passed_using_oslem_exported_cone_excursion_surface"
    summary["output_contract_blocker"] = None
    summary["cone_excursion_surface_used_for_scoring"] = "accepted os-lem cone-excursion export"
    summary["baseline_output_contract_packet"] = _packet_to_jsonable(baseline_output_contract_packet)

    try:
        execution: RealExamplePOCExecutionResult = run_real_example_single_resonator_poc(
            normalized_model=consumption.model_dict,
            normalized_model_summary={
                "source": "os-lem-owned GDN13 normalized model packet and cone-excursion",
                "oslem_consumed_commit": consumption.oslem_consumed_commit,
                "parity_callable_path_used": consumption.parity_callable_path_used,
                "model_packet_callable_path_used": consumption.model_packet_callable_path_used,
                "cone_excursion_callable_path_used": consumption.cone_excursion_callable_path_used,
                "spl_observable": consumption.spl_observable,
                "impedance_observable": consumption.impedance_observable,
                "cone_excursion_convention": consumption.cone_excursion_convention,
                "interpretation_scope": "accepted low-frequency GDN13 parity and cone-excursion contract scope only",
            },
            frequencies_hz=consumption.frequencies_hz,
            bridge_runner=bridge,
            spl_observable_id=str(consumption.spl_observable),
            config=DEFAULT_POC_CONFIG,
        )
    except OutputContractBlocked as blocked:
        _apply_output_contract_block(summary, blocked)
        return _write_summary(output_dir, summary)

    baseline_outputs = write_baseline_outputs(execution.baseline_packet, output_dir)
    comparison_outputs = write_best_vs_baseline_comparison(execution.baseline_packet, execution.best_packet, output_dir)
    progress_outputs = write_progress_outputs(execution.progress_updates, output_dir)

    execution_summary = execution.as_dict()
    summary.update(execution_summary)
    summary.update(
        {
            "baseline_parity_gate_status": "passed",
            "model_packet_status": "passed",
            "combined_gate_status": "passed",
            "spl_parity_passed": True,
            "impedance_parity_passed": True,
            "resonator_poc_executed": True,
            "resonator_poc_skipped_reason": None,
            "kernel_owned_model_dict_json": str(normalized_model_path),
            "kernel_owned_frequencies_hz_json": str(frequency_path),
            "kernel_owned_cone_excursion_mm_json": str(cone_excursion_path),
            "baseline_bridge_packet": _packet_to_jsonable(execution.baseline_packet),
            "best_bridge_packet": _packet_to_jsonable(execution.best_packet),
            "cone_excursion_surface_used_for_scoring": "accepted os-lem cone-excursion export",
            "baseline_outputs": baseline_outputs,
            "comparison_outputs": comparison_outputs,
            "progress_outputs": progress_outputs,
            "resonator_interpretation_scope": "accepted low-frequency GDN13 parity and cone-excursion contract scope only",
        }
    )
    return _write_summary(output_dir, summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the repaired OPT-DEV-006 GDN13-model-packet-and-cone-excursion-gated rerun")
    parser.add_argument("--os-lem-repo", required=True, help="Path to the pinned os-lem checkout at 04a826e")
    parser.add_argument("--real-example-file", required=True, help=f"Path to the real-example authority file ({REAL_EXAMPLE_BASENAME}); recorded for provenance")
    parser.add_argument("--output-dir", required=True, help="Directory where gated rerun outputs will be written")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = execute_real_example_poc_run(
        Path(args.os_lem_repo).expanduser().resolve(),
        Path(args.real_example_file).expanduser().resolve(),
        Path(args.output_dir).expanduser(),
    )
    print(f"parity_callable_import_status={summary['parity_callable_import_status']}")
    print(f"parity_callable_path_used={summary['parity_callable_path_used']}")
    print(f"model_packet_callable_import_status={summary['model_packet_callable_import_status']}")
    print(f"model_packet_callable_path_used={summary['model_packet_callable_path_used']}")
    print(f"cone_excursion_callable_import_status={summary.get('cone_excursion_callable_import_status')}")
    print(f"cone_excursion_callable_path_used={summary.get('cone_excursion_callable_path_used')}")
    print(f"baseline_parity_gate_status={summary['baseline_parity_gate_status']}")
    print(f"model_packet_status={summary['model_packet_status']}")
    print(f"cone_excursion_surface_status={summary.get('cone_excursion_surface_status')}")
    print(f"combined_gate_status={summary['combined_gate_status']}")
    print(f"case_id={summary['case_id']}")
    print(f"optimizer_gate_status={summary['optimizer_gate_status']}")
    print(f"spl_observable={summary['spl_observable']}")
    print(f"impedance_observable={summary['impedance_observable']}")
    print(f"spl_parity_passed={summary['spl_parity_passed']}")
    print(f"impedance_parity_passed={summary['impedance_parity_passed']}")
    print(f"full_band_spl_claim={summary['full_band_spl_claim']}")
    print(f"mouth_only_spl_claim={summary['mouth_only_spl_claim']}")
    print(f"model_dict_present={summary['model_dict_present']}")
    print(f"frequencies_hz_present={summary['frequencies_hz_present']}")
    print(f"cone_excursion_mm_present={summary.get('cone_excursion_mm_present')}")
    print(f"cone_excursion_mm_1d={summary.get('cone_excursion_mm_1d')}")
    print(f"cone_excursion_mm_real={summary.get('cone_excursion_mm_real')}")
    print(f"cone_excursion_mm_finite={summary.get('cone_excursion_mm_finite')}")
    print(f"cone_excursion_frequency_aligned={summary.get('cone_excursion_frequency_aligned')}")
    print(f"solver_callable={summary['solver_callable']}")
    print(f"output_contract_status={summary.get('output_contract_status')}")
    if summary.get("output_contract_blocker"):
        print(f"output_contract_blocker={summary['output_contract_blocker']}")
    print(f"resonator_poc_executed={summary['resonator_poc_executed']}")
    if not summary["resonator_poc_executed"]:
        print(f"resonator_poc_skipped_reason={summary['resonator_poc_skipped_reason']}")
    else:
        print(f"baseline score: {summary['baseline']['score']['score']:.6f}")
        print(f"best resonator-enabled score: {summary['best_candidate']['score']['score']:.6f}")
        print(f"score_delta_vs_baseline={summary['score_delta_vs_baseline']:.6f}")
        print(f"candidate_attempted={summary['candidate_counts']['attempted']}")
        print(f"candidate_successful={summary['candidate_counts']['successful']}")
        print(f"candidate_failed={summary['candidate_counts']['failed']}")
        print("best_resonator_parameters=" + json.dumps(summary['best_candidate']['resonator_physical_values'], sort_keys=True))
        print(f"problem_region_reading={summary['problem_region']['reading']}")
        print("interpretation_scope=accepted low-frequency GDN13 parity and cone-excursion contract scope only")
    print(f"real_example_gated_rerun_summary_json={summary['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
