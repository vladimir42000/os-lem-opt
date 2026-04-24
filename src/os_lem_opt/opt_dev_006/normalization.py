from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from os_lem_opt.opt_dev_002.model_mutation import parse_physical_scalar

from .config import DEFAULT_NORMALIZATION_CONFIG, RealExampleNormalizationConfig


class RealExampleNormalizationError(RuntimeError):
    """Raised when the one-off normalized real-example packet cannot be built cleanly."""


@dataclass(frozen=True)
class RealExampleAuthority:
    source_path: str
    s1_cm2: float
    s2_cm2: float
    s3_cm2: float
    l12_cm: float
    l23_cm: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "source_path": self.source_path,
            "S1_cm2": float(self.s1_cm2),
            "S2_cm2": float(self.s2_cm2),
            "S3_cm2": float(self.s3_cm2),
            "L12_cm": float(self.l12_cm),
            "L23_cm": float(self.l23_cm),
        }


@dataclass(frozen=True)
class NormalizationResult:
    normalized_model: dict[str, Any]
    authority: RealExampleAuthority
    normalization_summary: dict[str, Any]


_NUMBER_RE = r"([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)"
_KEYED_FIELD_REGEXES = {
    "S1": re.compile(rf"\bS1\b(?:\s*[:=]\s*|\s+){_NUMBER_RE}", re.IGNORECASE),
    "S2": re.compile(rf"\bS2\b(?:\s*[:=]\s*|\s+){_NUMBER_RE}", re.IGNORECASE),
    "S3": re.compile(rf"\bS3\b(?:\s*[:=]\s*|\s+){_NUMBER_RE}", re.IGNORECASE),
    "L12": re.compile(rf"\bL12\b(?:\s*[:=]\s*|\s+){_NUMBER_RE}", re.IGNORECASE),
    "L23": re.compile(rf"\bL23\b(?:\s*[:=]\s*|\s+){_NUMBER_RE}", re.IGNORECASE),
}
_HORN_SECTION_RE = re.compile(r"\|HORN PARAMETER VALUES:(.*?)(?:^\||\Z)", re.IGNORECASE | re.DOTALL | re.MULTILINE)
_HORN_KEYED_LINE_RE = re.compile(rf"^\s*(S1|S2|S3|S4|S5|Con|L12|L23|L34|L45)\s*=\s*{_NUMBER_RE}\s*$", re.IGNORECASE | re.MULTILINE)
_CON_ROW_RE = re.compile(r"^\s*CON\b", re.IGNORECASE)
_NUMERIC_TOKEN_RE = re.compile(_NUMBER_RE)


def _find_element(model_dict: dict[str, Any], element_id: str) -> dict[str, Any]:
    elements = model_dict.get("elements")
    if not isinstance(elements, list):
        raise RealExampleNormalizationError("model_dict['elements'] must be a list")
    for element in elements:
        if isinstance(element, dict) and element.get("id") == element_id:
            return element
    raise RealExampleNormalizationError(f"missing element id in baseline model: {element_id}")


def _find_observation(model_dict: dict[str, Any], observation_id: str) -> dict[str, Any]:
    observations = model_dict.get("observations")
    if not isinstance(observations, list):
        raise RealExampleNormalizationError("model_dict['observations'] must be a list")
    for observation in observations:
        if isinstance(observation, dict) and observation.get("id") == observation_id:
            return observation
    raise RealExampleNormalizationError(f"missing observation id in baseline model: {observation_id}")


def _extract_keyed_scalars(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for key, regex in _KEYED_FIELD_REGEXES.items():
        match = regex.search(text)
        if match is not None:
            values[key] = float(match.group(1))
    return values


def _extract_con_rows(text: str) -> list[tuple[float, float, float]]:
    rows: list[tuple[float, float, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not _CON_ROW_RE.match(line):
            continue
        numeric_tokens = [float(token) for token in _NUMERIC_TOKEN_RE.findall(line)]
        if len(numeric_tokens) == 3:
            rows.append((numeric_tokens[0], numeric_tokens[1], numeric_tokens[2]))
        elif len(numeric_tokens) == 6:
            rows.append((numeric_tokens[0], numeric_tokens[1], numeric_tokens[2]))
            rows.append((numeric_tokens[3], numeric_tokens[4], numeric_tokens[5]))
    return rows





def _extract_horn_parameter_assignments(text: str) -> list[tuple[str, float]]:
    section_match = _HORN_SECTION_RE.search(text)
    section_text = section_match.group(1) if section_match is not None else text
    assignments: list[tuple[str, float]] = []
    for match in _HORN_KEYED_LINE_RE.finditer(section_text):
        assignments.append((match.group(1).upper(), float(match.group(2))))
    return assignments


def _find_assignment_sequence(
    assignments: list[tuple[str, float]],
    expected_keys: tuple[str, ...],
    start_index: int = 0,
) -> tuple[dict[str, float], int] | None:
    values: dict[str, float] = {}
    position = start_index
    for expected_key in expected_keys:
        while position < len(assignments) and assignments[position][0] != expected_key:
            position += 1
        if position >= len(assignments):
            return None
        values[expected_key] = assignments[position][1]
        position += 1
    return values, position


def _build_authority_from_hornresp_keyed_block(text: str, source_path: str) -> RealExampleAuthority | None:
    assignments = _extract_horn_parameter_assignments(text)
    first_segment = _find_assignment_sequence(assignments, ("S1", "S2", "CON"), start_index=0)
    if first_segment is None:
        return None
    first_values, next_index = first_segment
    second_segment = _find_assignment_sequence(assignments, ("S2", "S3", "CON"), start_index=next_index)
    if second_segment is None:
        return None
    second_values, _ = second_segment
    if abs(second_values["S2"] - first_values["S2"]) > 1e-6:
        raise RealExampleNormalizationError(
            "Hornresp keyed horn block is not continuous at S2; cannot apply frozen normalization semantics"
        )
    return RealExampleAuthority(
        source_path=source_path,
        s1_cm2=first_values["S1"],
        s2_cm2=first_values["S2"],
        s3_cm2=second_values["S3"],
        l12_cm=first_values["CON"],
        l23_cm=second_values["CON"],
    )
def _build_authority_from_con_rows(rows: list[tuple[float, float, float]], source_path: str) -> RealExampleAuthority:
    if len(rows) < 2:
        raise RealExampleNormalizationError(
            "could not parse required S1/S2/S3/L12/L23 from real-example authority text; "
            "expected explicit keyed fields or two Hornresp CON rows"
        )
    first = rows[0]
    second = rows[1]
    s1_cm2, s2_cm2, l12_cm = first
    s2_repeat_cm2, s3_cm2, l23_cm = second
    if abs(s2_repeat_cm2 - s2_cm2) > 1e-6:
        raise RealExampleNormalizationError(
            "Hornresp CON authority rows are not continuous at S2; cannot apply frozen normalization semantics"
        )
    return RealExampleAuthority(
        source_path=source_path,
        s1_cm2=s1_cm2,
        s2_cm2=s2_cm2,
        s3_cm2=s3_cm2,
        l12_cm=l12_cm,
        l23_cm=l23_cm,
    )


def parse_real_example_text(text: str, source_path: str = "<memory>") -> RealExampleAuthority:
    keyed_values = _extract_keyed_scalars(text)
    required_keys = ("S1", "S2", "S3", "L12", "L23")
    if all(key in keyed_values for key in required_keys):
        return RealExampleAuthority(
            source_path=source_path,
            s1_cm2=keyed_values["S1"],
            s2_cm2=keyed_values["S2"],
            s3_cm2=keyed_values["S3"],
            l12_cm=keyed_values["L12"],
            l23_cm=keyed_values["L23"],
        )

    con_rows = _extract_con_rows(text)
    if con_rows:
        return _build_authority_from_con_rows(con_rows, source_path=source_path)

    hornresp_keyed_authority = _build_authority_from_hornresp_keyed_block(text, source_path=source_path)
    if hornresp_keyed_authority is not None:
        return hornresp_keyed_authority

    missing = ", ".join(key for key in required_keys if key not in keyed_values)
    raise RealExampleNormalizationError(
        f"could not parse required real-example authority fields ({missing}) from keyed fields and no usable Hornresp CON rows or keyed horn blocks were found"
    )


def parse_real_example_file(path: str | Path) -> RealExampleAuthority:
    real_path = Path(path)
    text = real_path.read_text(encoding="utf-8")
    return parse_real_example_text(text, source_path=str(real_path))


def _format_cm(value: float) -> str:
    return f"{float(value):.2f} cm"


def _format_cm2(value: float) -> str:
    return f"{float(value):.2f} cm2"


def _linear_conical_area(area_start: float, area_end: float, ratio: float) -> float:
    return float(area_start + ratio * (area_end - area_start))


def _read_length_cm(element: dict[str, Any]) -> float:
    return parse_physical_scalar(element["length"], "cm")


def normalize_real_example_to_model(
    baseline_model: dict[str, Any],
    authority: RealExampleAuthority,
    config: RealExampleNormalizationConfig = DEFAULT_NORMALIZATION_CONFIG,
) -> NormalizationResult:
    model = deepcopy(baseline_model)
    driver = model.get("driver")
    if not isinstance(driver, dict):
        raise RealExampleNormalizationError("baseline model missing driver mapping")
    if "node_rear" not in driver:
        raise RealExampleNormalizationError("baseline driver missing node_rear")

    throat_chamber = _find_element(model, "throat_chamber")
    horn_seg1 = _find_element(model, "horn_seg1")
    horn_seg2 = _find_element(model, "horn_seg2")
    mouth_rad = _find_element(model, "mouth_rad")
    spl_total = _find_observation(model, "spl_total")
    if not isinstance(spl_total.get("terms"), list):
        raise RealExampleNormalizationError("observations[id=spl_total].terms must be a list")

    split_ratio = float(config.downstream_split_ratio)
    throat_chamber["length"] = _format_cm(authority.l12_cm)
    throat_chamber["area_start"] = _format_cm2(authority.s1_cm2)
    throat_chamber["area_end"] = _format_cm2(authority.s2_cm2)

    downstream_total_length = authority.l23_cm
    horn_seg1_length = downstream_total_length * split_ratio
    horn_seg2_length = downstream_total_length - horn_seg1_length
    bend_area = _linear_conical_area(authority.s2_cm2, authority.s3_cm2, split_ratio)

    horn_seg1["length"] = _format_cm(horn_seg1_length)
    horn_seg1["area_start"] = _format_cm2(authority.s2_cm2)
    horn_seg1["area_end"] = _format_cm2(bend_area)

    horn_seg2["length"] = _format_cm(horn_seg2_length)
    horn_seg2["area_start"] = _format_cm2(bend_area)
    horn_seg2["area_end"] = _format_cm2(authority.s3_cm2)

    mouth_rad["area"] = _format_cm2(authority.s3_cm2)
    driver["node_rear"] = config.source_slot_id.replace("_slot", "")

    elements = model.get("elements")
    if not isinstance(elements, list):
        raise RealExampleNormalizationError("model_dict['elements'] must be a list")
    forbidden_ids = {"opt_res_pipe", "opt_res_rad"}
    model["elements"] = [element for element in elements if not (isinstance(element, dict) and element.get("id") in forbidden_ids)]
    spl_total["terms"] = [
        term for term in spl_total["terms"]
        if not (isinstance(term, dict) and term.get("target") in forbidden_ids)
    ]

    normalization_summary = {
        "authority": authority.as_dict(),
        "frozen_semantics": config.as_dict(),
        "normalized_mapping": {
            "S1_node": config.node_mapping["S1"],
            "S2_node": config.node_mapping["S2"],
            "S3_node": config.node_mapping["S3"],
            "source_slot": config.source_slot_id,
            "baseline_resonator": "absent",
            "optional_resonator_slot": config.optional_resonator_slot_id,
            "downstream_split_ratio": split_ratio,
        },
        "normalized_geometry": {
            "throat_chamber_length_cm": authority.l12_cm,
            "throat_chamber_area_start_cm2": authority.s1_cm2,
            "throat_chamber_area_end_cm2": authority.s2_cm2,
            "horn_seg1_length_cm": horn_seg1_length,
            "horn_seg1_area_start_cm2": authority.s2_cm2,
            "horn_seg1_area_end_cm2": bend_area,
            "horn_seg2_length_cm": horn_seg2_length,
            "horn_seg2_area_start_cm2": bend_area,
            "horn_seg2_area_end_cm2": authority.s3_cm2,
            "mouth_area_cm2": authority.s3_cm2,
        },
        "accepted_split_reference": {
            "reference_horn_seg1_length_cm": _read_length_cm(_find_element(baseline_model, "horn_seg1")),
            "reference_horn_seg2_length_cm": _read_length_cm(_find_element(baseline_model, "horn_seg2")),
        },
    }
    return NormalizationResult(normalized_model=model, authority=authority, normalization_summary=normalization_summary)
