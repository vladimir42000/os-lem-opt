from __future__ import annotations

from pathlib import Path

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket



def write_best_vs_baseline_plots(
    baseline_packet: MinimalBridgePacket,
    best_packet: MinimalBridgePacket,
    output_dir: str | Path,
) -> dict[str, str]:
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(baseline_packet.frequency_hz, baseline_packet.spl_db, label="baseline")
    ax.semilogx(best_packet.frequency_hz, best_packet.spl_db, label="best")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SPL (dB)")
    ax.set_title("OPT-DEV-003 baseline vs best SPL")
    ax.legend()
    path = outdir / "best_vs_baseline_spl.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs["spl_plot"] = str(path)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(baseline_packet.frequency_hz, np.abs(baseline_packet.zin_complex_ohm), label="baseline")
    ax.semilogx(best_packet.frequency_hz, np.abs(best_packet.zin_complex_ohm), label="best")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|Zin| (ohm)")
    ax.set_title("OPT-DEV-003 baseline vs best impedance magnitude")
    ax.legend()
    path = outdir / "best_vs_baseline_impedance_magnitude.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs["impedance_plot"] = str(path)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(baseline_packet.frequency_hz, baseline_packet.cone_excursion_mm, label="baseline")
    ax.semilogx(best_packet.frequency_hz, best_packet.cone_excursion_mm, label="best")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Excursion (mm)")
    ax.set_title("OPT-DEV-003 baseline vs best excursion")
    ax.legend()
    path = outdir / "best_vs_baseline_excursion.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs["excursion_plot"] = str(path)

    return outputs
