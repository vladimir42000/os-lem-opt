from __future__ import annotations

import inspect
import sys
import types

import numpy as np

from os_lem_opt.opt_dev_001.bridge import _EXPECTED_KEYS, run_minimal_bridge


class _FakeResult:
    def __init__(self) -> None:
        self.status = "success"
        self.warnings = ["note"]
        self.frequencies_hz = np.asarray([10.0, 20.0, 30.0])
        self.zin_complex_ohm = np.asarray([6.0 + 1.0j, 7.0 + 2.0j, 8.0 + 3.0j])
        self.cone_excursion_mm = np.asarray([1.0, 2.0, 3.0])

    def get_series(self, name: str):
        assert name == "spl_total"
        return np.asarray([80.0, 81.0, 82.0])



def test_bridge_returns_only_frozen_minimal_packet(monkeypatch) -> None:
    fake_api = types.ModuleType("os_lem.api")
    fake_api.run_simulation = lambda model_dict, frequencies_hz: _FakeResult()
    fake_pkg = types.ModuleType("os_lem")
    fake_pkg.api = fake_api
    monkeypatch.setitem(sys.modules, "os_lem", fake_pkg)
    monkeypatch.setitem(sys.modules, "os_lem.api", fake_api)

    packet = run_minimal_bridge({"meta": {"name": "demo"}}, np.asarray([10.0, 20.0, 30.0]))

    assert tuple(packet.as_dict().keys()) == _EXPECTED_KEYS
    assert packet.status == "success"
    assert packet.warnings == ["note"]
    assert packet.frequency_hz.tolist() == [10.0, 20.0, 30.0]
    assert packet.spl_db.tolist() == [80.0, 81.0, 82.0]
    assert packet.cone_excursion_mm.tolist() == [1.0, 2.0, 3.0]



def test_bridge_source_only_imports_os_lem_api() -> None:
    import os_lem_opt.opt_dev_001.bridge as bridge_module

    source = inspect.getsource(bridge_module)
    assert "from os_lem.api import run_simulation" in source
    assert "os_lem.parser" not in source
    assert "os_lem.assembly" not in source
    assert "os_lem.solve" not in source
