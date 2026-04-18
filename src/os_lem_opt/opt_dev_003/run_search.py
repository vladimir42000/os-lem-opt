from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket, run_minimal_bridge
from os_lem_opt.opt_dev_001.io import load_frequency_vector, load_model_yaml
from os_lem_opt.opt_dev_001.run_baseline import (
    _ensure_os_lem_on_syspath,
    resolve_inputs,
    verify_pinned_os_lem_repo,
)

from .config import DEFAULT_SEARCH_CONFIG, PATCH_NAME
from .plots import write_best_vs_baseline_plots
from .search import SearchExecutionResult, run_bounded_mixed_search



def _packet_to_jsonable(packet: MinimalBridgePacket) -> dict[str, Any]:
    return {
        "status": packet.status,
        "warnings": list(packet.warnings),
        "frequency_hz": packet.frequency_hz.tolist(),
        "spl_db": packet.spl_db.tolist(),
        "zin_complex_ohm": [
            {"real": float(value.real), "imag": float(value.imag)} for value in packet.zin_complex_ohm
        ],
        "cone_excursion_mm": packet.cone_excursion_mm.tolist(),
    }



def execute_bounded_search(os_lem_repo: Path, output_dir: Path) -> dict[str, Any]:
    repo_info = verify_pinned_os_lem_repo(os_lem_repo)
    model_path, freq_path = resolve_inputs(os_lem_repo)
    _ensure_os_lem_on_syspath(os_lem_repo)

    baseline_model = load_model_yaml(model_path)
    frequencies_hz = load_frequency_vector(freq_path)
    execution: SearchExecutionResult = run_bounded_mixed_search(
        baseline_model=baseline_model,
        frequencies_hz=frequencies_hz,
        bridge_runner=run_minimal_bridge,
        config=DEFAULT_SEARCH_CONFIG,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    comparison_plots = write_best_vs_baseline_plots(
        baseline_packet=execution.baseline_packet,
        best_packet=execution.best_packet,
        output_dir=output_dir,
    )

    summary = execution.as_dict()
    summary.update(
        {
            "patch_name": PATCH_NAME,
            "pinned_os_lem": repo_info,
            "model_path": str(model_path),
            "frequency_path": str(freq_path),
            "frequency_count": int(execution.baseline_packet.frequency_hz.size),
            "baseline_bridge_packet": _packet_to_jsonable(execution.baseline_packet),
            "best_bridge_packet": _packet_to_jsonable(execution.best_packet),
            "comparison_plots": comparison_plots,
        }
    )
    summary_path = output_dir / "search_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the bounded OPT-DEV-003 geometry plus source-position search")
    parser.add_argument("--os-lem-repo", required=True, help="Path to the pinned os-lem checkout at ecec068")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where search_summary.json and comparison plots will be written",
    )
    return parser



def main() -> int:
    args = build_parser().parse_args()
    summary = execute_bounded_search(Path(args.os_lem_repo).expanduser().resolve(), Path(args.output_dir).expanduser())
    baseline_score = summary["baseline"]["score"]["score"]
    best_score = summary["best_candidate"]["score"]["score"]
    counts = summary["candidate_counts"]
    print(f"OPT-DEV-003 baseline score: {baseline_score:.6f}")
    print(f"OPT-DEV-003 best score: {best_score:.6f}")
    print(f"OPT-DEV-003 score delta vs baseline: {summary['score_delta_vs_baseline']:.6f}")
    print(f"candidate_attempted={counts['attempted']}")
    print(f"candidate_successful={counts['successful']}")
    print(f"candidate_failed={counts['failed']}")
    print("slot_evaluation_counts=" + json.dumps(summary["slot_evaluation_counts"], sort_keys=True))
    print("best_candidate_normalized=" + json.dumps(summary["best_candidate"]["normalized_values"], sort_keys=True))
    print("best_candidate_physical=" + json.dumps(summary["best_candidate"]["physical_values"], sort_keys=True))
    print(f"best_source_position_slot={summary['best_candidate']['source_position_slot']}")
    print(f"search_summary_json={Path(args.output_dir).expanduser() / 'search_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
