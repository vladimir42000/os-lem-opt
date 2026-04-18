from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .bridge import MinimalBridgePacket, run_minimal_bridge
from .io import PINNED_COMMIT_SHORT, PINNED_FREQ_REL, PINNED_MODEL_REL, load_frequency_vector, load_model_yaml
from .plots import write_baseline_plots
from .score import ScoreResult, compute_score


class BaselineRunError(RuntimeError):
    """Raised when the pinned kernel checkout or OPT-DEV-001 inputs are invalid."""



def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()



def verify_pinned_os_lem_repo(os_lem_repo: Path) -> dict[str, str]:
    short_head = _git(os_lem_repo, "rev-parse", "--short", "HEAD")
    full_head = _git(os_lem_repo, "rev-parse", "HEAD")
    branch = _git(os_lem_repo, "rev-parse", "--abbrev-ref", "HEAD")
    if short_head != PINNED_COMMIT_SHORT:
        raise BaselineRunError(
            f"expected pinned os-lem commit {PINNED_COMMIT_SHORT}, found {short_head} on branch {branch}"
        )
    return {"branch": branch, "head_short": short_head, "head": full_head}



def resolve_inputs(os_lem_repo: Path) -> tuple[Path, Path]:
    model_path = os_lem_repo / PINNED_MODEL_REL
    freq_path = os_lem_repo / PINNED_FREQ_REL
    missing = [str(path) for path in (model_path, freq_path) if not path.is_file()]
    if missing:
        raise BaselineRunError(f"missing pinned OPT-DEV-001 inputs: {missing}")
    return model_path, freq_path



def _ensure_os_lem_on_syspath(os_lem_repo: Path) -> None:
    src_path = os_lem_repo / "src"
    if not src_path.is_dir():
        raise BaselineRunError(f"missing os-lem src directory: {src_path}")
    src_text = str(src_path)
    if src_text not in sys.path:
        sys.path.insert(0, src_text)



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



def execute_baseline_run(os_lem_repo: Path, output_dir: Path) -> dict[str, Any]:
    repo_info = verify_pinned_os_lem_repo(os_lem_repo)
    model_path, freq_path = resolve_inputs(os_lem_repo)
    _ensure_os_lem_on_syspath(os_lem_repo)

    model_dict = load_model_yaml(model_path)
    frequencies_hz = load_frequency_vector(freq_path)
    packet = run_minimal_bridge(model_dict, frequencies_hz)
    score = compute_score(packet)
    plot_paths = write_baseline_plots(packet, output_dir)

    summary = {
        "pinned_os_lem": repo_info,
        "model_path": str(model_path),
        "frequency_path": str(freq_path),
        "frequency_count": int(packet.frequency_hz.size),
        "bridge_packet": _packet_to_jsonable(packet),
        "score": score.as_dict(),
        "plots": plot_paths,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "baseline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the locked OPT-DEV-001 baseline score harness")
    parser.add_argument("--os-lem-repo", required=True, help="Path to the pinned os-lem checkout at ecec068")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where baseline_summary.json and plots will be written",
    )
    return parser



def main() -> int:
    args = build_parser().parse_args()
    summary = execute_baseline_run(Path(args.os_lem_repo).expanduser().resolve(), Path(args.output_dir).expanduser())
    score: ScoreResult = ScoreResult(**summary["score"])
    print(f"OPT-DEV-001 baseline score: {score.score:.6f}")
    print(f"band_mean_spl_db={score.band_mean_spl_db:.6f}")
    print(f"band_ripple_rms_db={score.band_ripple_rms_db:.6f}")
    print(f"lf_edge_db_35_45={score.lf_edge_db_35_45:.6f}")
    print(f"max_excursion_mm_40_200={score.max_excursion_mm_40_200:.6f}")
    print(f"min_impedance_ohm_40_200={score.min_impedance_ohm_40_200:.6f}")
    print(f"baseline_summary_json={Path(args.output_dir).expanduser() / 'baseline_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
