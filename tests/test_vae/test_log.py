import pandas as pd
import numpy as np

from rockml.proc.vae_proc.log import prepare_logs_df, build_logs_lookup


def test_prepare_logs_df_cleans_and_sorts():
    # make dummy daataframe, bad row sosuld be dropped
    df_in = pd.DataFrame(
        {
            "WELL": ["  A  ", "a ", "B", None],
            "DEPTH": ["1001", "1000", "bad", "1002"],  # includes non-numeric + None well (bad rwo)
            "GR": ["50", "60", "70", "80"],  # numeric strings (bad row)
            "CALI": [10, 11, 12, 13],
            "DENS": [2.3, 2.4, 2.5, 2.6],
            "DENC": [0.1, 0.2, 0.3, 0.4],
            "DTC": [80, 81, 82, 83],
            "DTS": [120, 121, 122, 123],
            "NEUT": [0.2, 0.21, 0.22, 0.23],
            "PEF": [1.5, 1.6, 1.7, 1.8],
            "RDEP": [10, 11, 12, 13],
            "RSHAL": [5, 6, 7, 8],
        }
    )

    df_out = prepare_logs_df(df_in)

    # well name/id normalized: strip + lower
    assert df_out["WELL"].tolist() == ["a", "a"], "Well names should be stripped + lowercased"

    # Numeric coercion for logs (GR was strings)
    assert np.issubdtype(df_out["GR"].dtype, np.number), "GR should be numeric dtype after coercion"


def test_build_logs_lookup_shapes_and_keys():
    df = pd.DataFrame(
        {
            "WELL": ["a", "a", "b"],
            "DEPTH": [1000.0, 1001.0, 2000.0],
            "GR": [50.0, 60.0, 70.0],
            "CALI": [10.0, 11.0, 12.0],
            "DENS": [2.3, 2.4, 2.5],
            "DENC": [0.1, 0.2, 0.3],
            "DTC": [80.0, 81.0, 82.0],
            "DTS": [120.0, 121.0, 122.0],
            "NEUT": [0.2, 0.21, 0.22],
            "PEF": [1.5, 1.6, 1.7],
            "RDEP": [10.0, 11.0, 12.0],
            "RSHAL": [5.0, 6.0, 7.0],
        }
    )

    # declare default log cols
    log_cols = ["CALI", "GR", "DENS", "DENC", "DTC", "DTS", "NEUT", "PEF", "RDEP", "RSHAL"]
    lookup = build_logs_lookup(df, log_cols=log_cols)

    # assert keys exist in looku prduct
    assert "__log_cols__" in lookup
    assert lookup["__log_cols__"] == tuple(log_cols)

    # assert well exist in lookup
    assert "a" in lookup and "b" in lookup

    # shapes
    assert lookup["a"]["depth"].shape == (2,)
    assert lookup["a"]["logs"].shape == (2, len(log_cols))
    assert lookup["b"]["depth"].shape == (1,)
    assert lookup["b"]["logs"].shape == (1, len(log_cols))
    # assert typing as declared in function
    assert lookup["a"]["depth"].dtype == np.float64
    assert lookup["a"]["logs"].dtype == np.float32
