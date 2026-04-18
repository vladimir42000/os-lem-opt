from __future__ import annotations

from pathlib import Path

from .bridge import MinimalBridgePacket



def write_baseline_plots(packet: MinimalBridgePacket, output_dir: str | Path) -> dict[str, str]:
    import matplotlib.pyplot as plt
    import numpy as np

    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(packet.frequency_hz, packet.spl_db)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SPL (dB)")
    ax.set_title("OPT-DEV-001 baseline SPL")
    spl_path = outdir / "baseline_spl.png"
    fig.tight_layout()
    fig.savefig(spl_path, dpi=150)
    plt.close(fig)
    outputs["spl_plot"] = str(spl_path)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(packet.frequency_hz, np.abs(packet.zin_complex_ohm))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|Zin| (ohm)")
    ax.set_title("OPT-DEV-001 baseline impedance magnitude")
    z_path = outdir / "baseline_impedance_magnitude.png"
    fig.tight_layout()
    fig.savefig(z_path, dpi=150)
    plt.close(fig)
    outputs["impedance_plot"] = str(z_path)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.semilogx(packet.frequency_hz, packet.cone_excursion_mm)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Excursion (mm)")
    ax.set_title("OPT-DEV-001 baseline cone excursion")
    x_path = outdir / "baseline_excursion.png"
    fig.tight_layout()
    fig.savefig(x_path, dpi=150)
    plt.close(fig)
    outputs["excursion_plot"] = str(x_path)

    return outputs
