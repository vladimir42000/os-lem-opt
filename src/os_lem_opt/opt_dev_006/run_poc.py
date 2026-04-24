from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket, run_minimal_bridge
from os_lem_opt.opt_dev_001.io import load_frequency_vector, load_model_yaml
from os_lem_opt.opt_dev_001.run_baseline import _ensure_os_lem_on_syspath, resolve_inputs, verify_pinned_os_lem_repo

from .config import DEFAULT_POC_CONFIG, PATCH_NAME, REAL_EXAMPLE_BASENAME
from .normalization import parse_real_example_file, normalize_real_example_to_model
from .plots import write_baseline_outputs, write_best_vs_baseline_comparison, write_progress_outputs
from .search import RealExamplePOCExecutionResult, run_real_example_single_resonator_poc


def _packet_to_jsonable(packet: MinimalBridgePacket) -> dict[str, Any]:
    return {
        "status": packet.status,
        "warnings": list(packet.warnings),
        "frequency_hz": packet.frequency_hz.tolist(),
        "spl_db": packet.spl_db.tolist(),
        "zin_complex_ohm": [{"real": float(value.real), "imag": float(value.imag)} for value in packet.zin_complex_ohm],
        "cone_excursion_mm": packet.cone_excursion_mm.tolist(),
    }


def execute_real_example_poc_run(os_lem_repo: Path, real_example_file: Path, output_dir: Path) -> dict[str, Any]:
    repo_info = verify_pinned_os_lem_repo(os_lem_repo)
    model_path, freq_path = resolve_inputs(os_lem_repo)
    _ensure_os_lem_on_syspath(os_lem_repo)

    baseline_model = load_model_yaml(model_path)
    frequencies_hz = load_frequency_vector(freq_path)
    authority = parse_real_example_file(real_example_file)
    normalization_result = normalize_real_example_to_model(baseline_model=baseline_model, authority=authority)
    execution: RealExamplePOCExecutionResult = run_real_example_single_resonator_poc(
        normalization_result=normalization_result,
        frequencies_hz=frequencies_hz,
        bridge_runner=run_minimal_bridge,
        config=DEFAULT_POC_CONFIG,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_model_path = output_dir / "normalized_real_example_model.json"
    normalized_model_path.write_text(json.dumps(normalization_result.normalized_model, indent=2), encoding="utf-8")
    baseline_outputs = write_baseline_outputs(execution.baseline_packet, output_dir)
    comparison_outputs = write_best_vs_baseline_comparison(execution.baseline_packet, execution.best_packet, output_dir)
    progress_outputs = write_progress_outputs(execution.progress_updates, output_dir)

    summary = execution.as_dict()
    summary.update(
        {
            "patch_name": PATCH_NAME,
            "pinned_os_lem": repo_info,
            "model_path": str(model_path),
            "frequency_path": str(freq_path),
            "frequency_count": int(frequencies_hz.size),
            "real_example_file": str(real_example_file),
            "normalized_model_json": str(normalized_model_path),
            "baseline_bridge_packet": _packet_to_jsonable(execution.baseline_packet),
            "best_bridge_packet": _packet_to_jsonable(execution.best_packet),
            "baseline_outputs": baseline_outputs,
            "comparison_outputs": comparison_outputs,
            "progress_outputs": progress_outputs,
        }
    )
    summary_path = output_dir / "real_example_poc_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the bounded OPT-DEV-006 real-example single-resonator PoC")
    parser.add_argument("--os-lem-repo", required=True, help="Path to the pinned os-lem checkout at ecec068")
    parser.add_argument("--real-example-file", required=True, help=f"Path to the uploaded real-example authority file ({REAL_EXAMPLE_BASENAME})")
    parser.add_argument("--output-dir", required=True, help="Directory where PoC outputs will be written")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = execute_real_example_poc_run(
        Path(args.os_lem_repo).expanduser().resolve(),
        Path(args.real_example_file).expanduser().resolve(),
        Path(args.output_dir).expanduser(),
    )
    print(f"OPT-DEV-006 baseline score: {summary['baseline']['score']['score']:.6f}")
    print(f"OPT-DEV-006 best resonator-enabled score: {summary['best_candidate']['score']['score']:.6f}")
    print(f"score_delta_vs_baseline={summary['score_delta_vs_baseline']:.6f}")
    print(f"candidate_attempted={summary['candidate_counts']['attempted']}")
    print(f"candidate_successful={summary['candidate_counts']['successful']}")
    print(f"candidate_failed={summary['candidate_counts']['failed']}")
    print(f"best_resonator_enabled={summary['best_candidate']['resonator_enabled']}")
    print("best_resonator_parameters=" + json.dumps(summary['best_candidate']['resonator_physical_values'], sort_keys=True))
    print(f"problem_region_reading={summary['problem_region']['reading']}")
    print(f"real_example_poc_summary_json={Path(args.output_dir).expanduser() / 'real_example_poc_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
