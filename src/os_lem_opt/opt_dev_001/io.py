from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


PINNED_COMMIT_SHORT = "ecec068"
PINNED_PROOF_DIR = Path("proof") / "poc3_blh_benchmark_pass1"
PINNED_MODEL_REL = PINNED_PROOF_DIR / "model.yaml"
PINNED_FREQ_REL = PINNED_PROOF_DIR / "source_inputs" / "poc3_hr_all.txt"


class PinnedKernelMismatchError(RuntimeError):
    """Raised when the supplied os-lem checkout does not match the locked packet."""



def load_model_yaml(path: str | Path) -> dict[str, Any]:
    model_path = Path(path)
    with model_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"model YAML root must be a mapping: {model_path}")
    return loaded



def load_frequency_vector(path: str | Path) -> np.ndarray:
    rows: list[float] = []
    freq_path = Path(path)
    with freq_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            head = line.split()[0]
            try:
                rows.append(float(head))
            except ValueError:
                continue
    frequencies = np.asarray(rows, dtype=float)
    if frequencies.ndim != 1 or frequencies.size == 0:
        raise ValueError(f"could not parse frequency vector from {freq_path}")
    return frequencies
