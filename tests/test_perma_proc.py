import os

import numpy as np
import polars as pl

from rockml.proc import perma_proc as pp


def test_read_well_perma():
    # Specifically target the test file data_204_24a_6.csv
    directory = "tests/dummy_data/labels/permeability"
    file_path = "data_204_24a_6.csv"
    full_path = os.path.join(directory, file_path)
    if not os.path.exists(full_path):
        # Skip test if file does not exist
        return
    df = pp.read_well_perma(directory, files=[file_path])
    assert "WELL" in df.columns, "WELL column should be present"
    assert "DEPTH" in df.columns, "DEPTH column should be present"
    assert "kh mD" in df.columns, "kh mD column should be present"
    assert df.height > 0, "DataFrame should not be empty"


def test_shift_perma_depths():
    # Test that shifting works for a known well/depth
    df = pl.DataFrame(
        {
            "WELL": ["204-19-7", "204-20-1", "X"],
            "DEPTH": [2132.0, 2000.0, 1000.0],
            "kh mD": [1.0, 2.0, 3.0],
        }
    )
    shifted = pp._shift_perma_depths(df)
    # Check that depths have shifted as expected
    assert np.isclose(shifted.filter(pl.col("WELL") == "204-19-7")["DEPTH"].item(), 2132.0 + 1.8), (
        "204-19-7 depth should be shifted by 1.8"
    )
    assert np.isclose(shifted.filter(pl.col("WELL") == "204-20-1")["DEPTH"].item(), 2000.0 + 3.0), (
        "204-20-1 depth should be shifted by 3.0"
    )
    assert np.isclose(shifted.filter(pl.col("WELL") == "X")["DEPTH"].item(), 1000.0), (
        "Other wells should not be shifted"
    )


def test_log1p_resistivity_logs():
    df = pl.DataFrame(
        {
            "RDEP": [9, 99, 999],
            "RSHAL": [1, 10, 100],
        }
    )
    logged = pp.log1p_resistivity_logs(df)
    assert np.allclose(logged["RDEP"].to_numpy(), np.log1p([9, 99, 999])), "RDEP should be log1p transformed"
    assert np.allclose(logged["RSHAL"].to_numpy(), np.log1p([1, 10, 100])), "RSHAL should be log1p transformed"
