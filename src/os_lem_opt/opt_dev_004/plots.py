from __future__ import annotations

from pathlib import Path

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket



def _write_triplet(baseline_packet: MinimalBridgePacket, candidate_packet: MinimalBridgePacket, output_dir: Path, prefix: str, title_prefix: str) -> dict[str, str]:
    import matplotlib.pyplot as plt
    import numpy as np

    outputs: dict[str, str] = {}

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(baseline_packet.frequency_hz, baseline_packet.spl_db, label="baseline")
    ax.semilogx(candidate_packet.frequency_hz, candidate_packet.spl_db, label=prefix)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SPL (dB)")
    ax.set_title(f"{title_prefix} SPL")
    ax.legend()
    path = output_dir / f"{prefix}_vs_baseline_spl.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs["spl_plot"] = str(path)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(baseline_packet.frequency_hz, np.abs(baseline_packet.zin_complex_ohm), label="baseline")
    ax.semilogx(candidate_packet.frequency_hz, np.abs(candidate_packet.zin_complex_ohm), label=prefix)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|Zin| (ohm)")
    ax.set_title(f"{title_prefix} impedance magnitude")
    ax.legend()
    path = output_dir / f"{prefix}_vs_baseline_impedance_magnitude.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs["impedance_plot"] = str(path)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(baseline_packet.frequency_hz, baseline_packet.cone_excursion_mm, label="baseline")
    ax.semilogx(candidate_packet.frequency_hz, candidate_packet.cone_excursion_mm, label=prefix)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Excursion (mm)")
    ax.set_title(f"{title_prefix} excursion")
    ax.legend()
    path = output_dir / f"{prefix}_vs_baseline_excursion.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs["excursion_plot"] = str(path)

    return outputs



def write_comparison_plots(
    baseline_packet: MinimalBridgePacket,
    best_non_resonator_packet: MinimalBridgePacket,
    best_resonator_enabled_packet: MinimalBridgePacket,
    output_dir: str | Path,
) -> dict[str, dict[str, str]]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    return {
        "baseline_vs_best_non_resonator": _write_triplet(
            baseline_packet=baseline_packet,
            candidate_packet=best_non_resonator_packet,
            output_dir=outdir,
            prefix="best_non_resonator",
            title_prefix="OPT-DEV-004 baseline vs best non-resonator",
        ),
        "baseline_vs_best_resonator_enabled": _write_triplet(
            baseline_packet=baseline_packet,
            candidate_packet=best_resonator_enabled_packet,
            output_dir=outdir,
            prefix="best_resonator_enabled",
            title_prefix="OPT-DEV-004 baseline vs best resonator-enabled",
        ),
    }
