from __future__ import annotations

from pathlib import Path

import numpy as np

from os_lem_opt.opt_dev_001.io import load_frequency_vector, load_model_yaml



def test_load_model_yaml_requires_mapping_root(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- not-a-mapping\n", encoding="utf-8")
    try:
        load_model_yaml(path)
    except ValueError as exc:
        assert "mapping" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")



def test_load_frequency_vector_reads_first_numeric_column(tmp_path: Path) -> None:
    path = tmp_path / "freq.txt"
    path.write_text(
        "Freq (hertz) SPL\n\n10.0 80.0\n20.0 81.0\n30.0 82.0\n",
        encoding="utf-8",
    )
    values = load_frequency_vector(path)
    assert np.allclose(values, np.asarray([10.0, 20.0, 30.0]))
