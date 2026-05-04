from __future__ import annotations

import importlib
import inspect
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import (
    ACCEPTED_CONE_EXCURSION_CONVENTION,
    ACCEPTED_GDN13_CASE_ID,
    ACCEPTED_IMPEDANCE_OBSERVABLE,
    ACCEPTED_OSLEM_COMMIT_SHORT,
    ACCEPTED_OWNER,
    ACCEPTED_SOLVER_CALLABLE,
    ACCEPTED_SPL_OBSERVABLE,
)

PARITY_CALLABLE_SPEC = (
    "os_lem.gdn13_offset_tqwt_opt_parity_gate:"
    "get_gdn13_offset_tqwt_low_frequency_parity_gate_for_opt"
)
MODEL_PACKET_CALLABLE_SPEC = (
    "os_lem.gdn13_offset_tqwt_opt_model_packet:"
    "get_gdn13_offset_tqwt_normalized_model_packet_for_opt"
)
CONE_EXCURSION_CALLABLE_SPEC = (
    "os_lem.gdn13_cone_excursion_output_surface_for_opt:"
    "get_gdn13_cone_excursion_output_surface_for_opt"
)

REQUIRED_PARITY_FIELDS: tuple[str, ...] = (
    "case_id",
    "kernel_commit_basis",
    "contract_name",
    "optimizer_gate_status",
    "spl_observable",
    "spl_reference",
    "spl_band_hz",
    "spl_parity_passed",
    "spl_mae_db",
    "spl_rms_db",
    "impedance_parity_passed",
    "ze_mae_ohm",
    "full_band_spl_claim",
    "mouth_only_spl_claim",
)

REQUIRED_MODEL_PACKET_FIELDS: tuple[str, ...] = (
    "packet_status",
    "baseline_parity_gate_status",
    "case_id",
    "model_dict",
    "frequencies_hz",
    "solver_callable",
    "spl_observable",
    "impedance_observable",
    "spl_parity_passed",
    "impedance_parity_passed",
    "full_band_spl_claim",
    "mouth_only_spl_claim",
    "normalization_owner",
    "model_construction_owner",
)


class KernelParityConsumptionError(RuntimeError):
    """Raised only for local adapter defects or wrong pinned-kernel checkout."""


@dataclass(frozen=True)
class GDN13GatedConeSurfaceResult:
    oslem_consumed_commit: str
    oslem_branch: str
    oslem_head_is_expected_export_commit: bool
    parity_callable_import_status: str
    parity_callable_path_used: str | None
    model_packet_callable_import_status: str
    model_packet_callable_path_used: str | None
    cone_excursion_callable_import_status: str
    cone_excursion_callable_path_used: str | None
    baseline_parity_gate_status: str
    model_packet_status: Any
    cone_excursion_surface_status: str
    combined_gate_status: str
    case_id: Any
    kernel_commit_basis: Any
    contract_name: Any
    optimizer_gate_status: Any
    spl_observable: Any
    spl_reference: Any
    spl_band_hz: Any
    spl_parity_passed: bool | None
    spl_mae_db: Any
    spl_rms_db: Any
    impedance_parity_passed: bool | None
    ze_mae_ohm: Any
    impedance_observable: Any
    full_band_spl_claim: bool | None
    mouth_only_spl_claim: bool | None
    normalization_owner: Any
    model_construction_owner: Any
    model_dict_present: bool
    frequencies_hz_present: bool
    cone_excursion_mm_present: bool
    cone_excursion_mm_1d: bool
    cone_excursion_mm_real: bool
    cone_excursion_mm_finite: bool
    cone_excursion_frequency_aligned: bool
    cone_excursion_convention: Any
    cone_excursion_surface_owner: Any
    cone_excursion_surface_source: Any
    solver_callable: Any
    resonator_poc_executed: bool
    resonator_poc_skipped_reason: str | None
    returned_parity_fields: dict[str, Any]
    returned_model_packet_fields: dict[str, Any]
    returned_cone_excursion_fields: dict[str, Any]
    thresholds: Any
    limitations: Any
    artifact_paths: Any
    parity_summary_path: str | None
    model_dict: dict[str, Any] | None
    frequencies_hz: np.ndarray | None
    cone_excursion_mm: np.ndarray | None

    @property
    def gate_passed(self) -> bool:
        return self.combined_gate_status == "passed"

    def as_dict(self) -> dict[str, Any]:
        return {
            "oslem_consumed_commit": self.oslem_consumed_commit,
            "oslem_branch": self.oslem_branch,
            "oslem_head_is_expected_export_commit": bool(self.oslem_head_is_expected_export_commit),
            "parity_callable_import_status": self.parity_callable_import_status,
            "parity_callable_path_used": self.parity_callable_path_used,
            "model_packet_callable_import_status": self.model_packet_callable_import_status,
            "model_packet_callable_path_used": self.model_packet_callable_path_used,
            "cone_excursion_callable_import_status": self.cone_excursion_callable_import_status,
            "cone_excursion_callable_path_used": self.cone_excursion_callable_path_used,
            "baseline_parity_gate_status": self.baseline_parity_gate_status,
            "model_packet_status": _jsonable(self.model_packet_status),
            "cone_excursion_surface_status": self.cone_excursion_surface_status,
            "combined_gate_status": self.combined_gate_status,
            "case_id": _jsonable(self.case_id),
            "kernel_commit_basis": _jsonable(self.kernel_commit_basis),
            "contract_name": _jsonable(self.contract_name),
            "optimizer_gate_status": _jsonable(self.optimizer_gate_status),
            "spl_observable": _jsonable(self.spl_observable),
            "spl_reference": _jsonable(self.spl_reference),
            "spl_band_hz": _jsonable(self.spl_band_hz),
            "spl_parity_passed": self.spl_parity_passed,
            "spl_mae_db": _jsonable(self.spl_mae_db),
            "spl_rms_db": _jsonable(self.spl_rms_db),
            "impedance_parity_passed": self.impedance_parity_passed,
            "ze_mae_ohm": _jsonable(self.ze_mae_ohm),
            "impedance_observable": _jsonable(self.impedance_observable),
            "full_band_spl_claim": self.full_band_spl_claim,
            "mouth_only_spl_claim": self.mouth_only_spl_claim,
            "normalization_owner": _jsonable(self.normalization_owner),
            "model_construction_owner": _jsonable(self.model_construction_owner),
            "model_dict_present": bool(self.model_dict_present),
            "frequencies_hz_present": bool(self.frequencies_hz_present),
            "cone_excursion_mm_present": bool(self.cone_excursion_mm_present),
            "cone_excursion_mm_1d": bool(self.cone_excursion_mm_1d),
            "cone_excursion_mm_real": bool(self.cone_excursion_mm_real),
            "cone_excursion_mm_finite": bool(self.cone_excursion_mm_finite),
            "cone_excursion_frequency_aligned": bool(self.cone_excursion_frequency_aligned),
            "cone_excursion_convention": _jsonable(self.cone_excursion_convention),
            "cone_excursion_surface_owner": _jsonable(self.cone_excursion_surface_owner),
            "cone_excursion_surface_source": _jsonable(self.cone_excursion_surface_source),
            "solver_callable": _jsonable(self.solver_callable),
            "resonator_poc_executed": self.resonator_poc_executed,
            "resonator_poc_skipped_reason": self.resonator_poc_skipped_reason,
            "returned_parity_fields": _jsonable(self.returned_parity_fields),
            "returned_model_packet_fields": _jsonable(self.returned_model_packet_fields),
            "returned_cone_excursion_fields": _jsonable(self.returned_cone_excursion_fields),
            "thresholds": _jsonable(self.thresholds),
            "limitations": _jsonable(self.limitations),
            "artifact_paths": _jsonable(self.artifact_paths),
            "parity_summary_path": self.parity_summary_path,
            "no_optimizer_owned_normalization_parity_model_construction_or_cone_excursion_semantics_introduced": True,
            "mouth_only_front_only_full_band_spl_not_used_as_gate": True,
            "model_dict_consumed_from_oslem": bool(self.model_dict_present and self.model_dict is not None),
            "frequencies_hz_consumed_from_oslem": bool(self.frequencies_hz_present and self.frequencies_hz is not None),
            "cone_excursion_mm_consumed_from_oslem": bool(self.cone_excursion_mm_present and self.cone_excursion_mm is not None),
        }


# Compatibility alias for earlier repair tests/imports.
GDN13GatedModelPacketResult = GDN13GatedConeSurfaceResult


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if k != "model_dict"}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "as_dict"):
        try:
            return _jsonable(value.as_dict())
        except Exception:
            pass
    if hasattr(value, "to_dict"):
        try:
            return _jsonable(value.to_dict())
        except Exception:
            pass
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def _git_value(repo: Path, *args: str) -> str:
    completed = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if completed.returncode != 0:
        return "UNKNOWN"
    return completed.stdout.strip() or "UNKNOWN"


def verify_required_os_lem_repo(os_lem_repo: Path) -> dict[str, str]:
    branch = _git_value(os_lem_repo, "rev-parse", "--abbrev-ref", "HEAD")
    head_short = _git_value(os_lem_repo, "rev-parse", "--short", "HEAD")
    head = _git_value(os_lem_repo, "rev-parse", "HEAD")
    if head_short != ACCEPTED_OSLEM_COMMIT_SHORT:
        raise KernelParityConsumptionError(
            f"os-lem checkout must be pinned to {ACCEPTED_OSLEM_COMMIT_SHORT}; observed {head_short} on branch {branch}"
        )
    return {"branch": branch, "head_short": head_short, "head": head}


def ensure_os_lem_on_syspath(os_lem_repo: Path) -> None:
    src_path = os_lem_repo / "src"
    repo_path = os_lem_repo
    for candidate in (str(src_path), str(repo_path)):
        while candidate in sys.path:
            sys.path.remove(candidate)
    sys.path.insert(0, str(repo_path))
    sys.path.insert(0, str(src_path))


def _loaded_os_lem_from_other_checkout(os_lem_repo: Path) -> bool:
    module = sys.modules.get("os_lem")
    origin = getattr(module, "__file__", "") if module is not None else ""
    if not origin:
        return False
    try:
        Path(origin).resolve().relative_to(os_lem_repo.resolve())
        return False
    except ValueError:
        return True


def purge_foreign_os_lem_modules(os_lem_repo: Path) -> None:
    if not _loaded_os_lem_from_other_checkout(os_lem_repo):
        return
    for name in list(sys.modules):
        if name == "os_lem" or name.startswith("os_lem."):
            del sys.modules[name]


def _load_entrypoint(spec: str) -> Callable[..., Any] | None:
    if ":" not in spec:
        return None
    module_name, attr_name = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    value = getattr(module, attr_name, None)
    return value if callable(value) else None


def _invoke_callable(func: Callable[..., Any], *, os_lem_repo: Path, real_example_file: Path, output_dir: Path) -> Any:
    signature = inspect.signature(func)
    accepted = set(signature.parameters)
    var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    possible_kwargs = {
        "os_lem_repo": os_lem_repo,
        "repo_root": os_lem_repo,
        "kernel_repo": os_lem_repo,
        "real_example_file": real_example_file,
        "authority_file": real_example_file,
        "hornresp_file": real_example_file,
        "source_file": real_example_file,
        "input_file": real_example_file,
        "output_dir": output_dir,
        "artifact_dir": output_dir,
    }
    kwargs = {key: value for key, value in possible_kwargs.items() if var_kwargs or key in accepted}
    try:
        return func(**kwargs)
    except TypeError:
        return func()


def _object_to_mapping(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return dict(result)
    if hasattr(result, "as_dict"):
        mapped = result.as_dict()
        if isinstance(mapped, dict):
            return dict(mapped)
    if hasattr(result, "to_dict"):
        mapped = result.to_dict()
        if isinstance(mapped, dict):
            return dict(mapped)
    if hasattr(result, "__dict__"):
        return dict(result.__dict__)
    return {"value": result}


def _find_nested_key(mapping: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    lower_to_key = {str(key).lower(): key for key in mapping}
    for alias in aliases:
        key = lower_to_key.get(alias.lower())
        if key is not None:
            return mapping[key]
    return None


def _coerce_optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "pass", "passed", "yes", "ok", "success"}:
            return True
        if lowered in {"false", "fail", "failed", "no", "error"}:
            return False
    return None


def _array_present(values: Any) -> bool:
    try:
        array = np.asarray(values, dtype=float)
    except Exception:
        return False
    return array.ndim == 1 and array.size > 0


def _extract_frequencies(values: Any) -> np.ndarray | None:
    if not _array_present(values):
        return None
    return np.asarray(values, dtype=float)


def _extract_model_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict) and value:
        return value
    return None


def _extract_cone_excursion(mapping: dict[str, Any]) -> np.ndarray | None:
    value = _find_nested_key(mapping, ("cone_excursion_mm", "cone_excursion_surface_mm", "gdn13_cone_excursion_mm"))
    if value is None:
        return None
    raw = np.asarray(value)
    if raw.ndim != 1 or raw.size == 0 or np.iscomplexobj(raw):
        return None
    try:
        array = np.asarray(value, dtype=float)
    except Exception:
        return None
    if not np.all(np.isfinite(array)):
        return None
    return array


def _cone_excursion_flags(mapping: dict[str, Any], expected_frequency_hz: np.ndarray | None) -> tuple[bool, bool, bool, bool, bool]:
    value = _find_nested_key(mapping, ("cone_excursion_mm", "cone_excursion_surface_mm", "gdn13_cone_excursion_mm"))
    present = value is not None
    if value is None:
        return False, False, False, False, False
    raw = np.asarray(value)
    is_1d = raw.ndim == 1
    is_real = not np.iscomplexobj(raw)
    try:
        array = np.asarray(value, dtype=float)
        is_finite = bool(array.ndim == 1 and array.size > 0 and np.all(np.isfinite(array)))
    except Exception:
        array = np.asarray([], dtype=float)
        is_finite = False
    freq = _extract_frequencies(_find_nested_key(mapping, ("frequency_hz", "frequencies_hz")))
    if freq is None:
        freq = expected_frequency_hz
    aligned = bool(freq is not None and array.ndim == 1 and freq.shape == array.shape)
    return present, is_1d, is_real, is_finite, aligned


def _extract_parity_summary_path(mapping: dict[str, Any]) -> str | None:
    value = _find_nested_key(mapping, ("parity_summary_path", "summary_path", "json_summary_path", "artifact_path"))
    return None if value is None else str(value)


def _extract_optional_artifacts(*mappings: dict[str, Any]) -> Any:
    for mapping in mappings:
        value = _find_nested_key(mapping, ("artifact_paths", "artifacts", "artifact_path", "parity_summary_path", "summary_path"))
        if value is not None:
            return value
    return None


def _missing_fields(mapping: dict[str, Any], fields: tuple[str, ...]) -> list[str]:
    return [field for field in fields if _find_nested_key(mapping, (field,)) is None]


def _contract_value(mapping: dict[str, Any], field: str) -> Any:
    return _find_nested_key(mapping, (field,))


def evaluate_parity_gate_mapping(mapping: dict[str, Any]) -> tuple[str, str | None]:
    missing = _missing_fields(mapping, REQUIRED_PARITY_FIELDS)
    if missing:
        return "blocked_missing_required_parity_field", "missing required parity field: " + ",".join(missing)
    case_id = _contract_value(mapping, "case_id")
    optimizer_gate_status = _contract_value(mapping, "optimizer_gate_status")
    spl_observable = _contract_value(mapping, "spl_observable")
    spl_passed = _coerce_optional_bool(_contract_value(mapping, "spl_parity_passed"))
    impedance_passed = _coerce_optional_bool(_contract_value(mapping, "impedance_parity_passed"))
    full_band_claim = _coerce_optional_bool(_contract_value(mapping, "full_band_spl_claim"))
    mouth_only_claim = _coerce_optional_bool(_contract_value(mapping, "mouth_only_spl_claim"))

    if case_id != ACCEPTED_GDN13_CASE_ID:
        return "failed_wrong_case_id", f"wrong case id: {case_id!r}"
    if optimizer_gate_status != "passed":
        return "failed_optimizer_gate_status", f"optimizer gate status was {optimizer_gate_status!r}"
    if spl_observable != ACCEPTED_SPL_OBSERVABLE:
        return "failed_invalid_spl_observable", f"invalid SPL observable: {spl_observable!r}"
    if spl_passed is not True:
        return "failed_spl_parity", "SPL parity did not pass under os-lem GDN13 low-frequency gate"
    if impedance_passed is not True:
        return "failed_impedance_parity", "impedance parity did not pass under os-lem GDN13 low-frequency gate"
    if full_band_claim is not False:
        return "failed_full_band_claim_detected", "full-band SPL claim was detected or not explicitly false"
    if mouth_only_claim is not False:
        return "failed_mouth_only_claim_detected", "mouth-only SPL claim was detected or not explicitly false"
    return "passed", None


def evaluate_model_packet_mapping(mapping: dict[str, Any]) -> tuple[str, str | None]:
    missing = _missing_fields(mapping, REQUIRED_MODEL_PACKET_FIELDS)
    if missing:
        return "blocked_missing_required_model_packet_field", "missing required model packet field: " + ",".join(missing)
    packet_status = _contract_value(mapping, "packet_status")
    baseline_gate_status = _contract_value(mapping, "baseline_parity_gate_status")
    case_id = _contract_value(mapping, "case_id")
    model_dict = _extract_model_dict(_contract_value(mapping, "model_dict"))
    frequencies_hz = _extract_frequencies(_contract_value(mapping, "frequencies_hz"))
    solver_callable = _contract_value(mapping, "solver_callable")
    spl_observable = _contract_value(mapping, "spl_observable")
    impedance_observable = _contract_value(mapping, "impedance_observable")
    spl_passed = _coerce_optional_bool(_contract_value(mapping, "spl_parity_passed"))
    impedance_passed = _coerce_optional_bool(_contract_value(mapping, "impedance_parity_passed"))
    full_band_claim = _coerce_optional_bool(_contract_value(mapping, "full_band_spl_claim"))
    mouth_only_claim = _coerce_optional_bool(_contract_value(mapping, "mouth_only_spl_claim"))
    normalization_owner = _contract_value(mapping, "normalization_owner")
    model_owner = _contract_value(mapping, "model_construction_owner")

    if packet_status != "passed":
        return "failed_model_packet_not_passed", f"model packet status was {packet_status!r}"
    if baseline_gate_status != "passed":
        return "failed_baseline_parity_gate_not_passed", f"baseline parity gate status was {baseline_gate_status!r}"
    if case_id != ACCEPTED_GDN13_CASE_ID:
        return "failed_wrong_case_id", f"wrong case id: {case_id!r}"
    if model_dict is None:
        return "blocked_missing_model_dict", "model_dict missing or empty in os-lem model packet"
    if frequencies_hz is None:
        return "blocked_missing_frequencies_hz", "frequencies_hz missing or empty in os-lem model packet"
    if solver_callable != ACCEPTED_SOLVER_CALLABLE:
        return "failed_wrong_solver_callable", f"solver_callable was {solver_callable!r}"
    if spl_observable != ACCEPTED_SPL_OBSERVABLE:
        return "failed_invalid_spl_observable", f"invalid SPL observable: {spl_observable!r}"
    if impedance_observable != ACCEPTED_IMPEDANCE_OBSERVABLE:
        return "failed_invalid_impedance_observable", f"invalid impedance observable: {impedance_observable!r}"
    if spl_passed is not True:
        return "failed_spl_parity", "SPL parity did not pass in os-lem model packet"
    if impedance_passed is not True:
        return "failed_impedance_parity", "impedance parity did not pass in os-lem model packet"
    if full_band_claim is not False:
        return "failed_full_band_claim_detected", "full-band SPL claim was detected or not explicitly false"
    if mouth_only_claim is not False:
        return "failed_mouth_only_claim_detected", "mouth-only SPL claim was detected or not explicitly false"
    if normalization_owner != ACCEPTED_OWNER:
        return "failed_wrong_normalization_owner", f"normalization_owner was {normalization_owner!r}"
    if model_owner != ACCEPTED_OWNER:
        return "failed_wrong_model_construction_owner", f"model_construction_owner was {model_owner!r}"
    return "passed", None


def evaluate_cone_excursion_surface_mapping(mapping: dict[str, Any], expected_frequency_hz: np.ndarray | None) -> tuple[str, str | None]:
    case_id = _contract_value(mapping, "case_id")
    if case_id != ACCEPTED_GDN13_CASE_ID:
        return "failed_wrong_case_id", f"wrong case id: {case_id!r}"
    value = _find_nested_key(mapping, ("cone_excursion_mm", "cone_excursion_surface_mm", "gdn13_cone_excursion_mm"))
    if value is None:
        return "blocked_missing_cone_excursion_mm", "cone_excursion_mm missing from os-lem output surface"
    present, is_1d, is_real, is_finite, aligned = _cone_excursion_flags(mapping, expected_frequency_hz)
    if not present:
        return "blocked_missing_cone_excursion_mm", "cone_excursion_mm missing from os-lem output surface"
    if not is_1d:
        return "blocked_invalid_cone_excursion_not_1d", "cone_excursion_mm is not 1D"
    if not is_real:
        return "blocked_invalid_cone_excursion_not_real", "cone_excursion_mm is not real-valued"
    if not is_finite:
        return "blocked_invalid_cone_excursion_not_finite", "cone_excursion_mm contains non-finite values or is empty"
    if not aligned:
        return "blocked_cone_excursion_frequency_mismatch", "cone_excursion_mm length is not aligned with frequency_hz"
    convention = _find_nested_key(mapping, ("cone_excursion_convention", "convention", "surface_convention"))
    if convention != ACCEPTED_CONE_EXCURSION_CONVENTION:
        return "failed_invalid_cone_excursion_convention", f"cone excursion convention was {convention!r}"
    owner = _find_nested_key(mapping, ("normalization_owner", "surface_owner", "owner", "output_owner"))
    if owner is not None and owner != ACCEPTED_OWNER:
        return "failed_non_oslem_cone_excursion_owner", f"cone excursion owner was {owner!r}"
    source = _find_nested_key(mapping, ("surface_source", "derivation_path", "derived_from", "source"))
    if source is not None:
        text = str(source).lower()
        if "opt" in text and "os-lem" not in text:
            return "failed_optimizer_owned_cone_excursion_source", f"cone excursion source was {source!r}"
    return "passed", None


def _build_result(
    *,
    repo_info: dict[str, str],
    parity_callable_import_status: str,
    parity_callable_path_used: str | None,
    model_packet_callable_import_status: str,
    model_packet_callable_path_used: str | None,
    cone_excursion_callable_import_status: str,
    cone_excursion_callable_path_used: str | None,
    baseline_parity_gate_status: str,
    model_packet_status: Any,
    cone_excursion_surface_status: str,
    combined_gate_status: str,
    resonator_poc_skipped_reason: str | None,
    parity_mapping: dict[str, Any] | None = None,
    model_packet_mapping: dict[str, Any] | None = None,
    cone_excursion_mapping: dict[str, Any] | None = None,
) -> GDN13GatedConeSurfaceResult:
    parity = parity_mapping or {}
    packet = model_packet_mapping or {}
    cone = cone_excursion_mapping or {}
    model_dict = _extract_model_dict(_contract_value(packet, "model_dict"))
    frequencies = _extract_frequencies(_contract_value(packet, "frequencies_hz"))
    cone_excursion = _extract_cone_excursion(cone)
    present, is_1d, is_real, is_finite, aligned = _cone_excursion_flags(cone, frequencies)

    def shared(field: str) -> Any:
        value = _contract_value(parity, field)
        return _contract_value(packet, field) if value is None else value

    return GDN13GatedConeSurfaceResult(
        oslem_consumed_commit=repo_info["head_short"],
        oslem_branch=repo_info["branch"],
        oslem_head_is_expected_export_commit=repo_info["head_short"] == ACCEPTED_OSLEM_COMMIT_SHORT,
        parity_callable_import_status=parity_callable_import_status,
        parity_callable_path_used=parity_callable_path_used,
        model_packet_callable_import_status=model_packet_callable_import_status,
        model_packet_callable_path_used=model_packet_callable_path_used,
        cone_excursion_callable_import_status=cone_excursion_callable_import_status,
        cone_excursion_callable_path_used=cone_excursion_callable_path_used,
        baseline_parity_gate_status=baseline_parity_gate_status,
        model_packet_status=model_packet_status,
        cone_excursion_surface_status=cone_excursion_surface_status,
        combined_gate_status=combined_gate_status,
        case_id=shared("case_id"),
        kernel_commit_basis=shared("kernel_commit_basis"),
        contract_name=shared("contract_name"),
        optimizer_gate_status=shared("optimizer_gate_status"),
        spl_observable=shared("spl_observable"),
        spl_reference=shared("spl_reference"),
        spl_band_hz=shared("spl_band_hz"),
        spl_parity_passed=_coerce_optional_bool(shared("spl_parity_passed")),
        spl_mae_db=shared("spl_mae_db"),
        spl_rms_db=shared("spl_rms_db"),
        impedance_parity_passed=_coerce_optional_bool(shared("impedance_parity_passed")),
        ze_mae_ohm=shared("ze_mae_ohm"),
        impedance_observable=_contract_value(packet, "impedance_observable"),
        full_band_spl_claim=_coerce_optional_bool(shared("full_band_spl_claim")),
        mouth_only_spl_claim=_coerce_optional_bool(shared("mouth_only_spl_claim")),
        normalization_owner=_contract_value(packet, "normalization_owner"),
        model_construction_owner=_contract_value(packet, "model_construction_owner"),
        model_dict_present=model_dict is not None,
        frequencies_hz_present=frequencies is not None,
        cone_excursion_mm_present=present,
        cone_excursion_mm_1d=is_1d,
        cone_excursion_mm_real=is_real,
        cone_excursion_mm_finite=is_finite,
        cone_excursion_frequency_aligned=aligned,
        cone_excursion_convention=_find_nested_key(cone, ("cone_excursion_convention", "convention", "surface_convention")),
        cone_excursion_surface_owner=_find_nested_key(cone, ("normalization_owner", "surface_owner", "owner", "output_owner")),
        cone_excursion_surface_source=_find_nested_key(cone, ("surface_source", "derivation_path", "derived_from", "source")),
        solver_callable=_contract_value(packet, "solver_callable"),
        resonator_poc_executed=False,
        resonator_poc_skipped_reason=resonator_poc_skipped_reason,
        returned_parity_fields=_jsonable(parity),
        returned_model_packet_fields=_jsonable(packet),
        returned_cone_excursion_fields=_jsonable(cone),
        thresholds=_extract_optional_artifacts(parity, packet, cone),
        limitations=_find_nested_key(parity, ("limitations", "non_claims", "scope_limitations")) or _find_nested_key(packet, ("limitations", "non_claims", "scope_limitations")) or _find_nested_key(cone, ("limitations", "non_claims", "scope_limitations")),
        artifact_paths=_extract_optional_artifacts(parity, packet, cone),
        parity_summary_path=_extract_parity_summary_path(parity) or _extract_parity_summary_path(packet) or _extract_parity_summary_path(cone),
        model_dict=model_dict,
        frequencies_hz=frequencies,
        cone_excursion_mm=cone_excursion,
    )


def _import_and_call(
    *,
    spec: str,
    os_lem_repo: Path,
    real_example_file: Path,
    output_dir: Path,
) -> tuple[str, str | None, dict[str, Any] | None, str | None]:
    func = _load_entrypoint(spec)
    if func is None:
        return "failed", None, None, f"callable import failure: {spec} was not importable"
    try:
        result = _invoke_callable(func, os_lem_repo=os_lem_repo, real_example_file=real_example_file, output_dir=output_dir)
    except Exception as exc:
        return "imported_but_raised", spec, {"error": repr(exc)}, f"{spec} raised {type(exc).__name__}: {exc}"
    return "imported", spec, _object_to_mapping(result), None


def consume_gdn13_parity_gate_model_packet_and_cone_surface(
    *,
    os_lem_repo: Path,
    real_example_file: Path,
    output_dir: Path,
) -> GDN13GatedConeSurfaceResult:
    repo_info = verify_required_os_lem_repo(os_lem_repo)
    ensure_os_lem_on_syspath(os_lem_repo)
    purge_foreign_os_lem_modules(os_lem_repo)
    output_dir.mkdir(parents=True, exist_ok=True)

    parity_status, parity_path, parity_mapping, parity_import_reason = _import_and_call(
        spec=PARITY_CALLABLE_SPEC,
        os_lem_repo=os_lem_repo,
        real_example_file=real_example_file,
        output_dir=output_dir / "parity_gate",
    )
    if parity_mapping is None:
        return _build_result(
            repo_info=repo_info,
            parity_callable_import_status=parity_status,
            parity_callable_path_used=parity_path,
            model_packet_callable_import_status="not_attempted",
            model_packet_callable_path_used=None,
            cone_excursion_callable_import_status="not_attempted",
            cone_excursion_callable_path_used=None,
            baseline_parity_gate_status="blocked_parity_callable_import_failure",
            model_packet_status=None,
            cone_excursion_surface_status="not_attempted",
            combined_gate_status="blocked_parity_callable_import_failure",
            resonator_poc_skipped_reason=parity_import_reason or "parity callable import failure",
            parity_mapping={"attempted_callable": PARITY_CALLABLE_SPEC},
            model_packet_mapping={},
            cone_excursion_mapping={},
        )
    parity_gate_status, parity_reason = evaluate_parity_gate_mapping(parity_mapping)
    if parity_gate_status != "passed":
        return _build_result(
            repo_info=repo_info,
            parity_callable_import_status=parity_status,
            parity_callable_path_used=parity_path,
            model_packet_callable_import_status="not_attempted",
            model_packet_callable_path_used=None,
            cone_excursion_callable_import_status="not_attempted",
            cone_excursion_callable_path_used=None,
            baseline_parity_gate_status=parity_gate_status,
            model_packet_status=None,
            cone_excursion_surface_status="not_attempted",
            combined_gate_status=parity_gate_status,
            resonator_poc_skipped_reason=parity_reason,
            parity_mapping=parity_mapping,
            model_packet_mapping={},
            cone_excursion_mapping={},
        )

    packet_status, packet_path, packet_mapping, packet_import_reason = _import_and_call(
        spec=MODEL_PACKET_CALLABLE_SPEC,
        os_lem_repo=os_lem_repo,
        real_example_file=real_example_file,
        output_dir=output_dir / "model_packet",
    )
    if packet_mapping is None:
        return _build_result(
            repo_info=repo_info,
            parity_callable_import_status=parity_status,
            parity_callable_path_used=parity_path,
            model_packet_callable_import_status=packet_status,
            model_packet_callable_path_used=packet_path,
            cone_excursion_callable_import_status="not_attempted",
            cone_excursion_callable_path_used=None,
            baseline_parity_gate_status="passed",
            model_packet_status=None,
            cone_excursion_surface_status="not_attempted",
            combined_gate_status="blocked_model_packet_callable_import_failure",
            resonator_poc_skipped_reason=packet_import_reason or "model packet callable import failure",
            parity_mapping=parity_mapping,
            model_packet_mapping={"attempted_callable": MODEL_PACKET_CALLABLE_SPEC},
            cone_excursion_mapping={},
        )
    model_gate_status, model_reason = evaluate_model_packet_mapping(packet_mapping)
    if model_gate_status != "passed":
        return _build_result(
            repo_info=repo_info,
            parity_callable_import_status=parity_status,
            parity_callable_path_used=parity_path,
            model_packet_callable_import_status=packet_status,
            model_packet_callable_path_used=packet_path,
            cone_excursion_callable_import_status="not_attempted",
            cone_excursion_callable_path_used=None,
            baseline_parity_gate_status="passed",
            model_packet_status=_contract_value(packet_mapping, "packet_status"),
            cone_excursion_surface_status="not_attempted",
            combined_gate_status=model_gate_status,
            resonator_poc_skipped_reason=model_reason,
            parity_mapping=parity_mapping,
            model_packet_mapping=packet_mapping,
            cone_excursion_mapping={},
        )

    cone_status, cone_path, cone_mapping, cone_import_reason = _import_and_call(
        spec=CONE_EXCURSION_CALLABLE_SPEC,
        os_lem_repo=os_lem_repo,
        real_example_file=real_example_file,
        output_dir=output_dir / "cone_excursion_surface",
    )
    if cone_mapping is None:
        return _build_result(
            repo_info=repo_info,
            parity_callable_import_status=parity_status,
            parity_callable_path_used=parity_path,
            model_packet_callable_import_status=packet_status,
            model_packet_callable_path_used=packet_path,
            cone_excursion_callable_import_status=cone_status,
            cone_excursion_callable_path_used=cone_path,
            baseline_parity_gate_status="passed",
            model_packet_status=_contract_value(packet_mapping, "packet_status"),
            cone_excursion_surface_status="blocked_cone_excursion_callable_import_failure",
            combined_gate_status="blocked_cone_excursion_callable_import_failure",
            resonator_poc_skipped_reason=cone_import_reason or "cone-excursion callable import failure",
            parity_mapping=parity_mapping,
            model_packet_mapping=packet_mapping,
            cone_excursion_mapping={"attempted_callable": CONE_EXCURSION_CALLABLE_SPEC},
        )
    cone_gate_status, cone_reason = evaluate_cone_excursion_surface_mapping(
        cone_mapping,
        _extract_frequencies(_contract_value(packet_mapping, "frequencies_hz")),
    )
    if cone_gate_status != "passed":
        return _build_result(
            repo_info=repo_info,
            parity_callable_import_status=parity_status,
            parity_callable_path_used=parity_path,
            model_packet_callable_import_status=packet_status,
            model_packet_callable_path_used=packet_path,
            cone_excursion_callable_import_status=cone_status,
            cone_excursion_callable_path_used=cone_path,
            baseline_parity_gate_status="passed",
            model_packet_status=_contract_value(packet_mapping, "packet_status"),
            cone_excursion_surface_status=cone_gate_status,
            combined_gate_status=cone_gate_status,
            resonator_poc_skipped_reason=cone_reason,
            parity_mapping=parity_mapping,
            model_packet_mapping=packet_mapping,
            cone_excursion_mapping=cone_mapping,
        )

    return _build_result(
        repo_info=repo_info,
        parity_callable_import_status=parity_status,
        parity_callable_path_used=parity_path,
        model_packet_callable_import_status=packet_status,
        model_packet_callable_path_used=packet_path,
        cone_excursion_callable_import_status=cone_status,
        cone_excursion_callable_path_used=cone_path,
        baseline_parity_gate_status="passed",
        model_packet_status=_contract_value(packet_mapping, "packet_status"),
        cone_excursion_surface_status="passed",
        combined_gate_status="passed",
        resonator_poc_skipped_reason=None,
        parity_mapping=parity_mapping,
        model_packet_mapping=packet_mapping,
        cone_excursion_mapping=cone_mapping,
    )


# Backward-compatible name used by previous repair scripts/tests.
def consume_gdn13_parity_gate_and_model_packet(
    *,
    os_lem_repo: Path,
    real_example_file: Path,
    output_dir: Path,
) -> GDN13GatedConeSurfaceResult:
    return consume_gdn13_parity_gate_model_packet_and_cone_surface(
        os_lem_repo=os_lem_repo,
        real_example_file=real_example_file,
        output_dir=output_dir,
    )


def consume_kernel_owned_parity_path(
    *,
    os_lem_repo: Path,
    real_example_file: Path,
    frequencies_hz: np.ndarray | None = None,
    output_dir: Path,
) -> GDN13GatedConeSurfaceResult:
    return consume_gdn13_parity_gate_model_packet_and_cone_surface(
        os_lem_repo=os_lem_repo,
        real_example_file=real_example_file,
        output_dir=output_dir,
    )
