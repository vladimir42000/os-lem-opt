from __future__ import annotations

import json
from pathlib import Path

from os_lem_opt.opt_dev_006.run_poc import execute_real_example_poc_run


def test_execute_real_example_poc_run_writes_summary(tmp_path, monkeypatch) -> None:
    oslem_repo = tmp_path / "os-lem"
    (oslem_repo / "proof/poc3_blh_benchmark_pass1/source_inputs").mkdir(parents=True)
    (oslem_repo / "src").mkdir(parents=True)
    model_path = oslem_repo / "proof/poc3_blh_benchmark_pass1/model.yaml"
    model_path.write_text(
        """
meta:
  name: baseline

driver:
  id: drv1
  node_front: front
  node_rear: rear

elements:
  - id: front_rad
    type: radiator
    node: front
    area: 22.00 cm2
  - id: throat_chamber
    type: waveguide_1d
    node_a: rear
    node_b: throat
    length: 6.00 cm
    area_start: 100.00 cm2
    area_end: 100.00 cm2
    profile: conical
    segments: 4
  - id: horn_seg1
    type: waveguide_1d
    node_a: throat
    node_b: bend
    length: 87.70 cm
    area_start: 24.00 cm2
    area_end: 439.00 cm2
    profile: conical
    segments: 36
  - id: horn_seg2
    type: waveguide_1d
    node_a: bend
    node_b: mouth
    length: 30.90 cm
    area_start: 439.00 cm2
    area_end: 736.00 cm2
    profile: conical
    segments: 12
  - id: mouth_rad
    type: radiator
    node: mouth
    area: 736.00 cm2
observations:
  - id: spl_total
    type: spl_sum
    terms:
      - target: front_rad
        distance: 1 m
        radiation_space: 2pi
      - target: mouth_rad
        distance: 1 m
        radiation_space: 2pi
""".strip(),
        encoding="utf-8",
    )
    (oslem_repo / "proof/poc3_blh_benchmark_pass1/source_inputs/poc3_hr_all.txt").write_text("35\n40\n45\n100\n150\n200\n260\n300\n340\n", encoding="utf-8")
    real_example_file = tmp_path / "AiyTQWT.txt"
    real_example_file.write_text("S1=80\nS2=40\nS3=280\nL12=18\nL23=95\n", encoding="utf-8")

    monkeypatch.setattr("os_lem_opt.opt_dev_006.run_poc.verify_pinned_os_lem_repo", lambda repo: {"branch": "proof/poc3-blh-benchmark-pass1", "head_short": "ecec068", "head": "ecec068deadbeef"})

    class FakeResult:
        status = "success"
        warnings = []
        zin_complex_ohm = None
        cone_excursion_mm = None
        frequencies_hz = None

        def __init__(self, frequencies_hz, spl):
            import numpy as np
            self.frequencies_hz = frequencies_hz
            self._spl = spl
            self.zin_complex_ohm = np.full(frequencies_hz.shape, 6.0 + 0.0j)
            self.cone_excursion_mm = np.full(frequencies_hz.shape, 1.0)

        def get_series(self, name):
            return self._spl

    def fake_run_minimal_bridge(model_dict, frequencies_hz):
        import numpy as np
        has_resonator = any(item.get("id") == "opt_res_pipe" for item in model_dict["elements"])
        spl = np.full(frequencies_hz.shape, 90.0)
        if has_resonator:
            spl += 0.5
            spl[frequencies_hz == 300.0] += 3.0
        from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
        return MinimalBridgePacket("success", [], frequencies_hz, spl, np.full(frequencies_hz.shape, 6.0 + 0.0j), np.full(frequencies_hz.shape, 1.0))

    monkeypatch.setattr("os_lem_opt.opt_dev_006.run_poc.run_minimal_bridge", fake_run_minimal_bridge)

    summary = execute_real_example_poc_run(oslem_repo, real_example_file, tmp_path / "out")
    assert summary["real_example_file"].endswith("AiyTQWT.txt")
    assert Path(summary["normalized_model_json"]).is_file()
    assert Path(tmp_path / "out/real_example_poc_summary.json").is_file()
    assert "problem_region" in summary
