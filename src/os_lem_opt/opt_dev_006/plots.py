from __future__ import annotations

from pathlib import Path
from typing import Any
import csv
import json

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket


def _try_import_pyplot():
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return None
    return plt


def _write_single_series_fallback(x, y, xlabel: str, ylabel: str, title: str, path: Path) -> str:
    csv_path = path.with_suffix('.csv')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['title', title])
        writer.writerow(['xlabel', xlabel])
        writer.writerow(['ylabel', ylabel])
        writer.writerow([xlabel, ylabel])
        for xv, yv in zip(x, y):
            writer.writerow([float(xv), float(yv)])
    return str(csv_path)


def _write_pair_series_fallback(x, baseline_values, best_values, xlabel: str, ylabel: str, title: str, path: Path) -> str:
    csv_path = path.with_suffix('.csv')
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['title', title])
        writer.writerow(['xlabel', xlabel])
        writer.writerow(['ylabel', ylabel])
        writer.writerow([xlabel, 'baseline', 'best_resonator'])
        for xv, bv, rv in zip(x, baseline_values, best_values):
            writer.writerow([float(xv), float(bv), float(rv)])
    return str(csv_path)


def _plot_single_series(x, y, xlabel: str, ylabel: str, title: str, path: Path, log_x: bool = True) -> str:
    plt = _try_import_pyplot()
    if plt is None:
        return _write_single_series_fallback(x, y, xlabel, ylabel, title, path)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    if log_x:
        ax.semilogx(x, y)
    else:
        ax.plot(x, y)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def write_baseline_outputs(packet: MinimalBridgePacket, output_dir: str | Path) -> dict[str, str]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    return {
        'baseline_spl_plot': _plot_single_series(packet.frequency_hz, packet.spl_db, 'Frequency (Hz)', 'SPL (dB)', 'OPT-DEV-006 baseline real-example SPL', outdir / 'baseline_spl.png'),
        'baseline_impedance_plot': _plot_single_series(packet.frequency_hz, np.abs(packet.zin_complex_ohm), 'Frequency (Hz)', '|Zin| (ohm)', 'OPT-DEV-006 baseline real-example impedance magnitude', outdir / 'baseline_impedance_magnitude.png'),
        'baseline_excursion_plot': _plot_single_series(packet.frequency_hz, packet.cone_excursion_mm, 'Frequency (Hz)', 'Excursion (mm)', 'OPT-DEV-006 baseline real-example cone excursion', outdir / 'baseline_excursion.png'),
    }


def write_best_vs_baseline_comparison(baseline_packet: MinimalBridgePacket, best_packet: MinimalBridgePacket, output_dir: str | Path) -> dict[str, str]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    plt = _try_import_pyplot()

    for name, baseline_values, best_values, ylabel, filename in (
        ('SPL', baseline_packet.spl_db, best_packet.spl_db, 'SPL (dB)', 'comparison_spl.png'),
        ('impedance magnitude', np.abs(baseline_packet.zin_complex_ohm), np.abs(best_packet.zin_complex_ohm), '|Zin| (ohm)', 'comparison_impedance_magnitude.png'),
        ('cone excursion', baseline_packet.cone_excursion_mm, best_packet.cone_excursion_mm, 'Excursion (mm)', 'comparison_excursion.png'),
    ):
        path = outdir / filename
        key = filename.replace('.png', '')
        if plt is None:
            outputs[key] = _write_pair_series_fallback(
                baseline_packet.frequency_hz,
                baseline_values,
                best_values,
                'Frequency (Hz)',
                ylabel,
                f'OPT-DEV-006 baseline vs best resonator {name}',
                path,
            )
            continue

        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.semilogx(baseline_packet.frequency_hz, baseline_values, label='baseline')
        ax.semilogx(best_packet.frequency_hz, best_values, label='best_resonator')
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel(ylabel)
        ax.set_title(f'OPT-DEV-006 baseline vs best resonator {name}')
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs[key] = str(path)

    return outputs


def write_progress_outputs(progress_updates: tuple[dict[str, Any], ...], output_dir: str | Path) -> dict[str, str]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / 'intermediate_best_so_far_updates.json'
    json_path.write_text(json.dumps(list(progress_updates), indent=2), encoding='utf-8')

    if not progress_updates:
        return {'intermediate_best_so_far_json': str(json_path)}

    candidate_ids = [int(item['candidate_id']) for item in progress_updates]
    scores = [float(item['best_so_far_score']) for item in progress_updates]
    plt = _try_import_pyplot()
    if plt is None:
        csv_path = outdir / 'intermediate_best_so_far_score.csv'
        with csv_path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['candidate_id', 'best_so_far_score'])
            for cid, score in zip(candidate_ids, scores):
                writer.writerow([cid, score])
        return {
            'intermediate_best_so_far_json': str(json_path),
            'intermediate_best_so_far_plot': str(csv_path),
        }

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(candidate_ids, scores)
    ax.set_xlabel('Candidate id')
    ax.set_ylabel('Best-so-far score')
    ax.set_title('OPT-DEV-006 intermediate best-so-far score')
    plot_path = outdir / 'intermediate_best_so_far_score.png'
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return {
        'intermediate_best_so_far_json': str(json_path),
        'intermediate_best_so_far_plot': str(plot_path),
    }
