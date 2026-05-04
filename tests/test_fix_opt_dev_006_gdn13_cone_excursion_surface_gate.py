from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from os_lem_opt.opt_dev_001.bridge import MinimalBridgePacket
from os_lem_opt.opt_dev_006.kernel_parity import (
    CONE_EXCURSION_CALLABLE_SPEC,
    MODEL_PACKET_CALLABLE_SPEC,
    PARITY_CALLABLE_SPEC,
    GDN13GatedConeSurfaceResult,
    consume_gdn13_parity_gate_model_packet_and_cone_surface,
    evaluate_cone_excursion_surface_mapping,
    evaluate_model_packet_mapping,
    evaluate_parity_gate_mapping,
)
from os_lem_opt.opt_dev_006.run_poc import _run_declared_solver_bridge, execute_real_example_poc_run

PARITY_MODULE_NAME, PARITY_ATTR = PARITY_CALLABLE_SPEC.split(":", 1)
MODEL_MODULE_NAME, MODEL_ATTR = MODEL_PACKET_CALLABLE_SPEC.split(":", 1)
CONE_MODULE_NAME, CONE_ATTR = CONE_EXCURSION_CALLABLE_SPEC.split(":", 1)

FREQUENCIES = [35.0, 40.0, 45.0, 100.0, 150.0, 200.0, 260.0, 300.0, 340.0]


def _kernel_model() -> dict:
    return {
        "driver": {"id": "drv1", "node_front": "front", "node_rear": "throat"},
        "elements": [
            {"id": "front_rad", "type": "radiator", "node": "front", "area": "141.60 cm2"},
            {"id": "throat_chamber", "type": "waveguide_1d", "node_a": "rear", "node_b": "throat", "length": "53.20 cm", "area_start": "430.00 cm2", "area_end": "320.42 cm2", "profile": "conical", "segments": 8},
            {"id": "horn_seg1", "type": "waveguide_1d", "node_a": "throat", "node_b": "bend", "length": "78.99 cm", "area_start": "320.42 cm2", "area_end": "194.97 cm2", "profile": "conical", "segments": 24},
            {"id": "horn_seg2", "type": "waveguide_1d", "node_a": "bend", "node_b": "mouth", "length": "27.81 cm", "area_start": "194.97 cm2", "area_end": "149.00 cm2", "profile": "conical", "segments": 12},
            {"id": "mouth_rad", "type": "radiator", "node": "mouth", "area": "149.00 cm2"},
        ],
        "observations": [
            {"id": "spl_total_diagnostic", "type": "spl_sum", "terms": [{"target": "front_rad", "distance": "1 m", "radiation_space": "2pi"}, {"target": "mouth_rad", "distance": "1 m", "radiation_space": "2pi"}]}
        ],
    }


def _parity_mapping(**overrides) -> dict:
    mapping = {
        "case_id": "gdn13_offset_tqwt",
        "kernel_commit_basis": "04a826e",
        "contract_name": "gdn13_offset_tqwt_low_frequency_parity_gate_for_opt",
        "optimizer_gate_status": "passed",
        "spl_observable": "spl_total_diagnostic",
        "spl_reference": "HornResp SPL column",
        "spl_band_hz": [40.0, 200.0],
        "spl_parity_passed": True,
        "spl_mae_db": 0.442,
        "spl_rms_db": 0.985,
        "impedance_parity_passed": True,
        "ze_mae_ohm": 0.383,
        "full_band_spl_claim": False,
        "mouth_only_spl_claim": False,
    }
    mapping.update(overrides)
    return mapping


def _model_packet_mapping(**overrides) -> dict:
    mapping = {
        "packet_status": "passed",
        "baseline_parity_gate_status": "passed",
        "case_id": "gdn13_offset_tqwt",
        "model_dict": _kernel_model(),
        "frequencies_hz": FREQUENCIES,
        "solver_callable": "os_lem.api.run_simulation",
        "spl_observable": "spl_total_diagnostic",
        "impedance_observable": "abs(zin_complex_ohm) electrical impedance magnitude Ze",
        "spl_parity_passed": True,
        "impedance_parity_passed": True,
        "full_band_spl_claim": False,
        "mouth_only_spl_claim": False,
        "normalization_owner": "os-lem",
        "model_construction_owner": "os-lem",
        "kernel_commit_basis": "04a826e",
    }
    mapping.update(overrides)
    return mapping


def _cone_surface_mapping(**overrides) -> dict:
    mapping = {
        "case_id": "gdn13_offset_tqwt",
        "frequency_hz": FREQUENCIES,
        "cone_excursion_mm": [1.0] * len(FREQUENCIES),
        "cone_excursion_convention": "abs(cone_displacement_m) * 1e3",
        "surface_owner": "os-lem",
        "surface_source": "solver-derived through os-lem observations",
        "kernel_commit_basis": "04a826e",
    }
    mapping.update(overrides)
    return mapping


def _repo_info() -> dict[str, str]:
    return {"branch": "proof/poc3-blh-benchmark-pass1", "head_short": "04a826e", "head": "04a826edeadbeef"}


def _result(parity: dict | None = None, packet: dict | None = None, cone: dict | None = None) -> GDN13GatedConeSurfaceResult:
    import os_lem_opt.opt_dev_006.kernel_parity as kp

    return kp._build_result(  # bounded white-box test of summary fields
        repo_info=_repo_info(),
        parity_callable_import_status="imported",
        parity_callable_path_used=PARITY_CALLABLE_SPEC,
        model_packet_callable_import_status="imported",
        model_packet_callable_path_used=MODEL_PACKET_CALLABLE_SPEC,
        cone_excursion_callable_import_status="imported",
        cone_excursion_callable_path_used=CONE_EXCURSION_CALLABLE_SPEC,
        baseline_parity_gate_status="passed",
        model_packet_status="passed",
        cone_excursion_surface_status="passed",
        combined_gate_status="passed",
        resonator_poc_skipped_reason=None,
        parity_mapping=parity or _parity_mapping(),
        model_packet_mapping=packet or _model_packet_mapping(),
        cone_excursion_mapping=cone or _cone_surface_mapping(),
    )


@pytest.mark.parametrize(
    ("field", "value", "expected_status"),
    [
        ("case_id", "wrong_case", "failed_wrong_case_id"),
        ("spl_observable", "mouth_spl", "failed_invalid_spl_observable"),
        ("spl_parity_passed", False, "failed_spl_parity"),
        ("impedance_parity_passed", False, "failed_impedance_parity"),
        ("full_band_spl_claim", True, "failed_full_band_claim_detected"),
        ("mouth_only_spl_claim", True, "failed_mouth_only_claim_detected"),
    ],
)
def test_parity_gate_blocks_invalid_conditions(field: str, value, expected_status: str) -> None:
    status, reason = evaluate_parity_gate_mapping(_parity_mapping(**{field: value}))
    assert status == expected_status
    assert reason


@pytest.mark.parametrize(
    ("field", "value", "expected_status"),
    [
        ("packet_status", "blocked", "failed_model_packet_not_passed"),
        ("baseline_parity_gate_status", "failed", "failed_baseline_parity_gate_not_passed"),
        ("spl_parity_passed", False, "failed_spl_parity"),
        ("impedance_parity_passed", False, "failed_impedance_parity"),
        ("spl_observable", "front_spl", "failed_invalid_spl_observable"),
        ("impedance_observable", "zin_complex_ohm", "failed_invalid_impedance_observable"),
        ("full_band_spl_claim", True, "failed_full_band_claim_detected"),
        ("mouth_only_spl_claim", True, "failed_mouth_only_claim_detected"),
        ("normalization_owner", "opt", "failed_wrong_normalization_owner"),
        ("model_construction_owner", "opt", "failed_wrong_model_construction_owner"),
    ],
)
def test_model_packet_gate_blocks_invalid_conditions(field: str, value, expected_status: str) -> None:
    status, reason = evaluate_model_packet_mapping(_model_packet_mapping(**{field: value}))
    assert status == expected_status
    assert reason


def test_model_packet_gate_blocks_missing_model_dict_and_frequencies() -> None:
    status, reason = evaluate_model_packet_mapping(_model_packet_mapping(model_dict={}))
    assert status == "blocked_missing_model_dict"
    assert "model_dict" in str(reason)
    status, reason = evaluate_model_packet_mapping(_model_packet_mapping(frequencies_hz=[]))
    assert status == "blocked_missing_frequencies_hz"
    assert "frequencies_hz" in str(reason)


@pytest.mark.parametrize(
    ("override", "expected_status"),
    [
        ({"case_id": "wrong_case"}, "failed_wrong_case_id"),
        ({"cone_excursion_mm": None}, "blocked_missing_cone_excursion_mm"),
        ({"cone_excursion_mm": [[1.0, 2.0]]}, "blocked_invalid_cone_excursion_not_1d"),
        ({"cone_excursion_mm": [1.0 + 1.0j] * len(FREQUENCIES)}, "blocked_invalid_cone_excursion_not_real"),
        ({"cone_excursion_mm": [float("nan")] * len(FREQUENCIES)}, "blocked_invalid_cone_excursion_not_finite"),
        ({"cone_excursion_mm": [1.0, 2.0]}, "blocked_cone_excursion_frequency_mismatch"),
        ({"cone_excursion_convention": "peak-to-peak"}, "failed_invalid_cone_excursion_convention"),
        ({"surface_owner": "opt"}, "failed_non_oslem_cone_excursion_owner"),
    ],
)
def test_cone_excursion_surface_blocks_invalid_conditions(override: dict, expected_status: str) -> None:
    status, reason = evaluate_cone_excursion_surface_mapping(
        _cone_surface_mapping(**override),
        np.asarray(FREQUENCIES, dtype=float),
    )
    assert status == expected_status
    assert reason


def test_consumers_import_accepted_callables_when_available(tmp_path, monkeypatch) -> None:
    parity_module = types.ModuleType(PARITY_MODULE_NAME)
    model_module = types.ModuleType(MODEL_MODULE_NAME)
    cone_module = types.ModuleType(CONE_MODULE_NAME)
    setattr(parity_module, PARITY_ATTR, lambda: _parity_mapping())
    setattr(model_module, MODEL_ATTR, lambda: _model_packet_mapping())
    setattr(cone_module, CONE_ATTR, lambda: _cone_surface_mapping())
    monkeypatch.setitem(sys.modules, PARITY_MODULE_NAME, parity_module)
    monkeypatch.setitem(sys.modules, MODEL_MODULE_NAME, model_module)
    monkeypatch.setitem(sys.modules, CONE_MODULE_NAME, cone_module)
    import os_lem_opt.opt_dev_006.kernel_parity as kp

    monkeypatch.setattr(kp, "verify_required_os_lem_repo", lambda repo: _repo_info())
    monkeypatch.setattr(kp, "ensure_os_lem_on_syspath", lambda repo: None)
    monkeypatch.setattr(kp, "purge_foreign_os_lem_modules", lambda repo: None)

    result = consume_gdn13_parity_gate_model_packet_and_cone_surface(
        os_lem_repo=tmp_path / "os-lem",
        real_example_file=tmp_path / "AiyTQWTc.txt",
        output_dir=tmp_path / "out",
    )
    assert result.parity_callable_import_status == "imported"
    assert result.model_packet_callable_import_status == "imported"
    assert result.cone_excursion_callable_import_status == "imported"
    assert result.parity_callable_path_used == PARITY_CALLABLE_SPEC
    assert result.model_packet_callable_path_used == MODEL_PACKET_CALLABLE_SPEC
    assert result.cone_excursion_callable_path_used == CONE_EXCURSION_CALLABLE_SPEC
    assert result.gate_passed is True
    assert result.model_dict_present is True
    assert result.frequencies_hz_present is True
    assert result.cone_excursion_mm_present is True
    assert result.cone_excursion_frequency_aligned is True


def _fake_bridge(model_dict, frequencies_hz, *, spl_observable: str, accepted_cone_excursion_mm=None):
    has_resonator = any(item.get("id") == "opt_res_pipe" for item in model_dict.get("elements", []))
    if has_resonator:
        obs = next(item for item in model_dict["observations"] if item["id"] == spl_observable)
        assert any(term.get("target") == "opt_res_rad" for term in obs["terms"])
    freq = np.asarray(frequencies_hz, dtype=float)
    spl = np.full(freq.shape, 90.0)
    if has_resonator:
        spl += 1.0
        spl[freq == 300.0] += 2.0
    return MinimalBridgePacket(
        "success",
        [],
        freq,
        spl,
        np.full(freq.shape, 6.0 + 0.0j),
        np.asarray(accepted_cone_excursion_mm, dtype=float) if accepted_cone_excursion_mm is not None else np.full(freq.shape, 1.0),
    )


def _prepare(monkeypatch, tmp_path: Path, consumption: GDN13GatedConeSurfaceResult, bridge_calls: list[int]):
    import os_lem_opt.opt_dev_006.run_poc as run_poc

    oslem_repo = tmp_path / "os-lem"
    oslem_repo.mkdir()
    authority = tmp_path / "AiyTQWTc.txt"
    authority.write_text("approved authority path recorded for provenance", encoding="utf-8")
    monkeypatch.setattr(run_poc, "verify_required_os_lem_repo", lambda repo: _repo_info())
    monkeypatch.setattr(run_poc, "consume_gdn13_parity_gate_model_packet_and_cone_surface", lambda **kwargs: consumption)

    def counted_bridge(model_dict, frequencies_hz, *, spl_observable: str, accepted_cone_excursion_mm):
        bridge_calls.append(1)
        return _fake_bridge(
            model_dict,
            frequencies_hz,
            spl_observable=spl_observable,
            accepted_cone_excursion_mm=accepted_cone_excursion_mm,
        )

    monkeypatch.setattr(run_poc, "_run_declared_solver_bridge", counted_bridge)
    monkeypatch.setattr(run_poc, "write_baseline_outputs", lambda packet, output_dir: {"baseline_spl_plot": "unit-test-skip"})
    monkeypatch.setattr(run_poc, "write_best_vs_baseline_comparison", lambda baseline_packet, best_packet, output_dir: {"comparison_spl": "unit-test-skip"})
    monkeypatch.setattr(run_poc, "write_progress_outputs", lambda progress_updates, output_dir: {"intermediate_best_so_far_json": "unit-test-skip"})
    return oslem_repo, authority



def test_declared_solver_bridge_uses_accepted_exported_cone_surface_when_solver_result_lacks_facade_field(monkeypatch) -> None:
    api_module = types.ModuleType("os_lem.api")

    class FakeResult:
        status = "success"
        warnings = []

        def __init__(self, frequencies_hz):
            self.frequency_hz = frequencies_hz
            self.zin_complex_ohm = np.full(frequencies_hz.shape, 6.0 + 0.0j)

        def get_series(self, name):
            assert name == "spl_total_diagnostic"
            return np.full(self.frequency_hz.shape, 90.0)

    def fake_run_simulation(model_dict, frequencies_hz):
        return FakeResult(np.asarray(frequencies_hz, dtype=float))

    setattr(api_module, "run_simulation", fake_run_simulation)
    monkeypatch.setitem(sys.modules, "os_lem", types.ModuleType("os_lem"))
    monkeypatch.setitem(sys.modules, "os_lem.api", api_module)

    freq = np.asarray(FREQUENCIES, dtype=float)
    exported_cone = np.linspace(0.1, 0.9, len(FREQUENCIES))
    packet = _run_declared_solver_bridge(
        _kernel_model(),
        freq,
        spl_observable="spl_total_diagnostic",
        accepted_cone_excursion_mm=exported_cone,
    )
    assert packet.status == "success"
    assert np.allclose(packet.cone_excursion_mm, exported_cone)
    assert any("accepted os-lem cone-excursion export" in warning for warning in packet.warnings)


def test_declared_solver_bridge_blocks_if_exported_cone_surface_is_invalid(monkeypatch) -> None:
    api_module = types.ModuleType("os_lem.api")
    setattr(api_module, "run_simulation", lambda model_dict, frequencies_hz: None)
    monkeypatch.setitem(sys.modules, "os_lem", types.ModuleType("os_lem"))
    monkeypatch.setitem(sys.modules, "os_lem.api", api_module)

    with pytest.raises(Exception) as excinfo:
        _run_declared_solver_bridge(
            _kernel_model(),
            np.asarray(FREQUENCIES, dtype=float),
            spl_observable="spl_total_diagnostic",
            accepted_cone_excursion_mm=np.asarray([[1.0, 2.0]]),
        )
    assert "cone_excursion_mm" in str(excinfo.value)


def test_combined_gate_blocks_if_cone_surface_fails(tmp_path, monkeypatch) -> None:
    consumption = _result(cone=_cone_surface_mapping(cone_excursion_mm=None))
    object.__setattr__(consumption, "combined_gate_status", "blocked_missing_cone_excursion_mm")
    object.__setattr__(consumption, "cone_excursion_surface_status", "blocked_missing_cone_excursion_mm")
    object.__setattr__(consumption, "resonator_poc_skipped_reason", "cone_excursion_mm missing from os-lem output surface")
    bridge_calls: list[int] = []
    oslem_repo, authority = _prepare(monkeypatch, tmp_path, consumption, bridge_calls)
    summary = execute_real_example_poc_run(oslem_repo, authority, tmp_path / "out")
    assert summary["resonator_poc_executed"] is False
    assert summary["cone_excursion_surface_status"] == "blocked_missing_cone_excursion_mm"
    assert bridge_calls == []
    assert "best_candidate" not in summary


def test_combined_gate_allows_rerun_only_when_all_three_surfaces_pass(tmp_path, monkeypatch) -> None:
    consumption = _result()
    bridge_calls: list[int] = []
    oslem_repo, authority = _prepare(monkeypatch, tmp_path, consumption, bridge_calls)
    summary = execute_real_example_poc_run(oslem_repo, authority, tmp_path / "out")
    assert summary["combined_gate_status"] == "passed"
    assert summary["cone_excursion_surface_status"] == "passed"
    assert summary["resonator_poc_executed"] is True
    assert len(bridge_calls) == 26
    assert summary["candidate_counts"]["attempted"] == 24
    assert summary["model_dict_consumed_from_oslem"] is True
    assert summary["frequencies_hz_consumed_from_oslem"] is True
    assert summary["cone_excursion_mm_consumed_from_oslem"] is True
    assert summary["resonator_interpretation_scope"] == "accepted low-frequency GDN13 parity and cone-excursion contract scope only"


def test_summary_records_returned_contract_fields(tmp_path, monkeypatch) -> None:
    consumption = _result()
    bridge_calls: list[int] = []
    oslem_repo, authority = _prepare(monkeypatch, tmp_path, consumption, bridge_calls)
    outdir = tmp_path / "out"
    summary = execute_real_example_poc_run(oslem_repo, authority, outdir)
    saved = json.loads((outdir / "real_example_gdn13_cone_excursion_surface_gated_rerun_summary.json").read_text(encoding="utf-8"))
    assert summary["case_id"] == "gdn13_offset_tqwt"
    assert saved["spl_observable"] == "spl_total_diagnostic"
    assert saved["impedance_observable"] == "abs(zin_complex_ohm) electrical impedance magnitude Ze"
    assert saved["normalization_owner"] == "os-lem"
    assert saved["model_construction_owner"] == "os-lem"
    assert saved["model_dict_present"] is True
    assert saved["frequencies_hz_present"] is True
    assert saved["cone_excursion_mm_present"] is True
    assert saved["cone_excursion_mm_1d"] is True
    assert saved["cone_excursion_mm_real"] is True
    assert saved["cone_excursion_mm_finite"] is True
    assert saved["cone_excursion_frequency_aligned"] is True
    assert saved["solver_callable"] == "os_lem.api.run_simulation"
    assert saved["output_contract_status"] == "passed_using_oslem_exported_cone_excursion_surface"
    assert saved["cone_excursion_surface_used_for_scoring"] == "accepted os-lem cone-excursion export"
    assert saved["no_optimizer_owned_normalization_parity_model_construction_or_cone_excursion_semantics_introduced"] is True


def test_repaired_run_does_not_introduce_optimizer_owned_parsing_or_cone_reconstruction() -> None:
    root = Path(__file__).resolve().parents[1]
    run_source = (root / "src" / "os_lem_opt" / "opt_dev_006" / "run_poc.py").read_text(encoding="utf-8")
    search_source = (root / "src" / "os_lem_opt" / "opt_dev_006" / "search.py").read_text(encoding="utf-8")
    parity_source = (root / "src" / "os_lem_opt" / "opt_dev_006" / "kernel_parity.py").read_text(encoding="utf-8")
    combined = run_source + "\n" + search_source + "\n" + parity_source
    assert "parse_real_example" not in combined
    assert "normalize_real_example" not in combined
    assert "from .normalization" not in combined
    assert "HornResp parser" not in combined
    assert "Akabak parser" not in combined
    assert "mouth_spl" not in parity_source
    assert "front_spl" not in parity_source
    assert "cone_excursion_mm =" not in search_source
    assert "get_gdn13_cone_excursion_output_surface_for_opt" in parity_source
