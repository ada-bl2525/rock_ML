import numpy as np
import polars as pl

from rockml.proc import wl_proc as wlp


def test_read_well_logs():
    expected_keys = ["204-19-3A", "204-20-2"]

    wells = wlp._read_well_logs("tests/dummy_data/wirelineLog", files=["204-19-3A_logs.las", "204-20-2_logs.las"])

    assert list(wells.keys()) == expected_keys, f"Expected keys {expected_keys}, but got {list(wells.keys())}"
    assert all(isinstance(df, pl.DataFrame) for df in wells.values()), "All values should be Polars DataFrames"


def test_dts_columns_fix():
    data = {
        "DEPTH": [1000, 1001, 1002],
        "DTS_1": [120, 121, 119],
        "DTS_2": [118, 122, 120],
    }
    df = pl.DataFrame(data)

    fixed_df = wlp._dts_columns_fix(df)

    assert "DTS1" in fixed_df.columns, "DTS1 column should be present after fixing"
    assert "DTS2" in fixed_df.columns, "DTS2 column should be present after fixing"
    assert "DTS_1" not in fixed_df.columns, "DTS_1 column should be renamed"
    assert "DTS_2" not in fixed_df.columns, "DTS_2 column should be renamed"

    expected_dts = [(120 + 118) / 2, (121 + 122) / 2, (119 + 120) / 2]
    assert fixed_df["DTS"].to_list() == expected_dts, "DTS values should be the average of DTS1 and DTS2"


def test_resistivity_columns_AT_fix():
    data = {
        "DEPTH": [1000, 1001, 1002],
        "AT60": [10, 15, 20],
        "AT20": [5, 7, 9],
    }
    df = pl.DataFrame(data)

    fixed_df = wlp._resistivity_columns_fix(df)

    assert "RDEP" in fixed_df.columns, "RDEP column should be present after fixing"
    assert "RSHAL" in fixed_df.columns, "RSHAL column should be present after fixing"
    assert "AT60" not in fixed_df.columns, "AT60 column should be renamed"
    assert "AT20" not in fixed_df.columns, "AT20 column should be renamed"

    assert fixed_df["RDEP"].to_list() == [10, 15, 20], (
        f"RDEP values should match AT60 values but got {fixed_df['RDEP'].to_list()}"
    )
    assert fixed_df["RSHAL"].to_list() == [5, 7, 9], (
        f"RSHAL values should match AT20 values but got {fixed_df['RSHAL'].to_list()}"
    )


def test_resistivity_columns_RLA_fix():
    data = {
        "DEPTH": [1000, 1001, 1002],
        "RLA4": [10, 15, 20],
        "RLA2": [5, 7, 9],
    }
    df = pl.DataFrame(data)

    fixed_df = wlp._resistivity_columns_fix(df)

    assert "RDEP" in fixed_df.columns, "RDEP column should be present after fixing"
    assert "RSHAL" in fixed_df.columns, "RSHAL column should be present after fixing"
    assert "RLA4" not in fixed_df.columns, "RLA4 column should be renamed"
    assert "RLA2" not in fixed_df.columns, "RLA2 column should be renamed"

    assert fixed_df["RDEP"].to_list() == [10, 15, 20], (
        f"RDEP values should match RLA4 values but got {fixed_df['RDEP'].to_list()}"
    )
    assert fixed_df["RSHAL"].to_list() == [5, 7, 9], (
        f"RSHAL values should match RLA2 values but got {fixed_df['RSHAL'].to_list()}"
    )


def test_filter_rows_with_min_logs():
    data = {
        "WELL": ["A", "A", "A", "A"],
        "DEPTH": [1000, 1001, 1002, 1003],
        "GR": [50, 30, 70, 80],
        "DTS": [120, None, None, 119],
        "RDEP": [10, None, 20, None],
    }
    df = pl.DataFrame(data)

    filtered_df = wlp._filter_rows_with_min_logs(df, min_logs=2)

    assert filtered_df.height == 3, f"Expected 3 rows after filtering, but got {filtered_df.height}"
    assert filtered_df["DEPTH"].to_list() == [1000, 1002, 1003], (
        f"Unexpected DEPTH values after filtering: {filtered_df['DEPTH'].to_list()}"
    )


def test_scale_log():
    data = {
        "DEPTH": [1000, 1001, 1002],
        "GR": [50, 150, 250],
    }
    df = pl.DataFrame(data)

    scaled_df = wlp._scale_log(df, "GR", factor=0.5)

    expected_scaled_gr = [25.0, 75.0, 125.0]
    assert scaled_df["GR"].to_list() == expected_scaled_gr, (
        f"Expected scaled GR values {expected_scaled_gr}, but got {scaled_df['GR'].to_list()}"
    )


def test_gamma_ray_normalize():
    data = {
        "WELL": ["A", "A", "A", "B", "B", "B"],
        "DEPTH": [1000, 1001, 1002, 1000, 1001, 1002],
        "GR": [50, 150, 250, 60, 160, 260],
    }
    df = pl.DataFrame(data)

    normalized_df = wlp._gamma_ray_normalize(df)

    mean_gr_well_a = np.mean([50, 150, 250])
    mean_gr_well_b = np.mean([60, 160, 260])
    meant = np.mean([mean_gr_well_a, mean_gr_well_b])
    std_gr_well_a = np.std([50, 150, 250])
    std_gr_well_b = np.std([60, 160, 260])
    sdt = np.mean([std_gr_well_a, std_gr_well_b])

    # CRVNORM = (MEANT- 2*SDT) + (SDT/SDI)*(CURVE-MEANI+2*SDI)
    expected_normalized_gr_a = (meant - 2 * sdt) + (sdt / std_gr_well_a) * (
        pl.Series([50, 150, 250]) - mean_gr_well_a + 2 * std_gr_well_a
    )
    expected_normalized_gr_b = (meant - 2 * sdt) + (sdt / std_gr_well_b) * (
        pl.Series([60, 160, 260]) - mean_gr_well_b + 2 * std_gr_well_b
    )
    expected_normalized_gr = expected_normalized_gr_a.to_list() + expected_normalized_gr_b.to_list()

    assert np.isclose(normalized_df["GR"].to_list(), expected_normalized_gr).all(), (
        f"Expected normalized GR values {expected_normalized_gr}, but got {normalized_df['GR'].to_list()}"
    )


def test_wl_df_processing_pipeline():
    wells = wlp.wl_df_proc("tests/dummy_data/wirelineLog", files=["204-19-3A_logs.las", "204-20-2_logs.las"])

    keep_cols = ["WELL", "DEPTH", "CALI", "GR", "DENS", "DENC", "DTC", "DTS", "NEUT", "PEF", "RDEP", "RSHAL"]

    assert np.all([col in wells.columns for col in keep_cols]), (
        f"Expected columns {keep_cols} to be present in the processed DataFrame"
    )
    assert wells.height > 0, "Processed DataFrame should have more than 0 rows"
    assert wells.select(pl.all().is_null().sum()).to_numpy().sum() == 0, (
        "Processed DataFrame should not have any null values"
    )
    assert wells.select(pl.col("WELL").n_unique()).item() == 2, "Processed DataFrame should contain data from 2 wells"


def test_interpolate_logs():
    wells = wlp.wl_df_proc("tests/dummy_data/wirelineLog", files=["204-19-3A_logs.las"])

    test_depths = {
        "WELL": ["204-19-3A", "204-19-3A", "204-19-3A", "204-19-3A"],
        "DEPTH": [1316.5, 1317.0, 1317.5, 1318.0],
    }

    wells_interp = wlp.interpolate_logs(wells, test_depths)

    assert wells_interp.height == 4, f"Expected 4 rows after interpolation, but got {wells_interp.height}"
    assert wells_interp.select(pl.all().is_null().sum()).to_numpy().sum() == 0, (
        "Interpolated DataFrame should not have any null values"
    )
    assert wells_interp["DEPTH"].to_list() == test_depths["DEPTH"], (
        f"Expected DEPTH values {test_depths['DEPTH']}, but got {wells_interp['DEPTH'].to_list()}"
    )
