from __future__ import annotations

from pathlib import Path

import numpy as np

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_006 import plots


def test_write_baseline_outputs_falls_back_without_matplotlib(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(plots, '_try_import_pyplot', lambda: None)
    packet = MinimalBridgePacket(
        status='success',
        warnings=[],
        frequency_hz=np.array([100.0, 200.0]),
        spl_db=np.array([90.0, 91.0]),
        zin_complex_ohm=np.array([6.0 + 0.0j, 7.0 + 0.0j]),
        cone_excursion_mm=np.array([1.0, 1.1]),
    )
    outputs = plots.write_baseline_outputs(packet, tmp_path)
    assert Path(outputs['baseline_spl_plot']).suffix == '.csv'
    assert Path(outputs['baseline_spl_plot']).is_file()
    assert Path(outputs['baseline_impedance_plot']).is_file()
    assert Path(outputs['baseline_excursion_plot']).is_file()
