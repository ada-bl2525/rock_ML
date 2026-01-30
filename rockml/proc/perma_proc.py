import os

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import mean_squared_error, r2_score

from . import wl_proc as wlp


def read_well_perma(directory: str, files: list[str] = []) -> pl.DataFrame:
    """Read and process permeability data from csv files in the specified directory.

    Parameters
    ----------
    directory : str
        Directory containing the permeability data CSV files.
    files : list[str], optional
        Specific list of files to read, by default []

    Returns
    -------
    pl.DataFrame
        A Polars DataFrame containing the processed permeability data.
    """
    if directory.endswith(".csv") is False:
        if not files:
            dir_list = [f for f in os.listdir(directory) if f.endswith(".csv") and not f.startswith("data_")]
        else:
            dir_list = files
    elif directory.endswith(".csv"):
        dir_list = [os.path.basename(directory)]
        directory = os.path.dirname(directory)

    wells = {}

    for file in dir_list:
        well_pl = pl.scan_csv(os.path.join(directory, file), ignore_errors=True).collect()
        well_name = file.split(".")[0].replace("_", "-").replace("data_", "")
        well_pl = well_pl.select(pl.col("DEPTH", "PERMEABILITY (HORIZONTAL)\nKair\nmd"))
        well_pl = well_pl.with_columns(pl.lit(well_name).alias("WELL"))

        if well_pl.schema.get("PERMEABILITY (HORIZONTAL)\nKair\nmd") == pl.Utf8:
            well_pl = well_pl.with_columns(
                pl.col("PERMEABILITY (HORIZONTAL)\nKair\nmd")
                .str.replace_all(r"[^0-9.\-]", "")
                .cast(pl.Float64)
                .alias("PERMEABILITY (HORIZONTAL)\nKair\nmd"),
            )
        if well_pl.schema.get("DEPTH") == pl.Utf8:
            well_pl = well_pl.with_columns(
                pl.col("DEPTH").str.replace_all(r"[^0-9.\-]", "").cast(pl.Float64).alias("DEPTH"),
            )
        wells[well_name] = well_pl

    wells = pl.concat(wells.values(), how="diagonal")

    wells = wells.select(
        pl.col("WELL"),
        pl.col("DEPTH"),
        pl.col("PERMEABILITY (HORIZONTAL)\nKair\nmd").alias("kh mD"),
    )

    wells = wells.filter(pl.col("kh mD").is_not_null() & pl.col("DEPTH").is_not_null())

    wells = wells.filter(pl.col("DEPTH") < 3500)

    wells = wells.filter(pl.col("kh mD").is_between(0.0001, 5000))

    wells = _shift_perma_depths(wells)

    wells = wells.group_by(["WELL", "DEPTH"]).agg(pl.col("kh mD").mean().alias("kh mD"))

    wells = wells.sort(["WELL", "DEPTH"])

    return wells


def read_well_perma_pd(directory: str, files: list[str] = []) -> pd.DataFrame:
    """Read and process permeability data from csv files in the specified directory.

    Parameters
    ----------
    directory : str
        Directory containing the permeability data CSV files.
    files : list[str], optional
        Specific list of files to read, by default []

    Returns
    -------
    pd.DataFrame
        A Pandas DataFrame containing the processed permeability data.
    """
    perma_pl = read_well_perma(directory, files)
    perma_pd = perma_pl.to_pandas()
    return perma_pd


def prepare_modelling_data(logs: pl.DataFrame, perma: pl.DataFrame, resis_log1p: bool = True) -> pl.DataFrame:
    """Prepare the modelling dataset by merging well log data with permeability data.

    Parameters
    ----------
    logs : pl.DataFrame
        DataFrame containing well log data with 'WELL' and 'DEPTH' columns.
    perma : pl.DataFrame
        DataFrame containing permeability data with 'WELL', 'DEPTH', and 'kh mD' columns.
    resis_log1p : bool, optional
        Whether to apply log1p transformation to resistivity logs, by default True.

    Returns
    -------
    pl.DataFrame
        Merged DataFrame ready for modelling.
    """
    perma_depths = perma.select(pl.col("WELL"), pl.col("DEPTH")).to_dicts()
    perma_logs = wlp.interpolate_logs(logs, perma_depths)

    if resis_log1p:
        perma_logs = log1p_resistivity_logs(perma_logs)

    modelling_data = perma.join(perma_logs.unique(subset=["WELL", "DEPTH"]), on=["WELL", "DEPTH"], how="left")
    modelling_data = modelling_data.sort(["WELL", "DEPTH"])

    return modelling_data


def feature_engineering_for_perma(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        pl.col("GR", "DTC", "DTS", "DENS", "NEUT", "RSHAL", "RDEP", "NEUT", "PEF")
        .rolling_mean(window_size=6)
        .fill_null(strategy="forward")
        .fill_null(strategy="backward"),
    )

    df = df.with_columns(
        (pl.col("RDEP") / pl.col("RSHAL")).alias("RDEP_RSHAL_RATIO"),
        (pl.col("DTC") / pl.col("DTS")).alias("DTC_DTS_RATIO"),
    )

    df = df.select(pl.exclude("DEPTH", "CALI", "DENC", "RDEP", "RSHAL", "DTC", "DTS"))

    return df


def _shift_perma_depths(df: pl.DataFrame) -> pl.DataFrame:
    """Shift depths for specific wells based on predefined rules.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame containing 'WELL' and 'DEPTH' columns.

    Returns
    -------
    pl.DataFrame
        DataFrame with adjusted 'DEPTH' values.
    """
    df = df.with_columns(
        pl.when((pl.col("WELL") == "204-19-7") & pl.col("DEPTH").is_between(2131.00, 2157.68))
        .then(pl.col("DEPTH") + 1.8)
        .when((pl.col("WELL") == "204-19-7") & pl.col("DEPTH").is_between(2158.00, 2180.38))
        .then(pl.col("DEPTH") + 1.6)
        .when((pl.col("WELL") == "204-19-7") & pl.col("DEPTH").is_between(2540.00, 2544.89))
        .then(pl.col("DEPTH") + 3.0)
        .when((pl.col("WELL") == "204-20-1") & pl.col("DEPTH").is_between(1945.00, 2116.00))
        .then(pl.col("DEPTH") + 3.0)
        .when((pl.col("WELL") == "204-20-1Z") & pl.col("DEPTH").is_between(2673.00, 2686.46))
        .then(pl.col("DEPTH") + 5.0)
        .when((pl.col("WELL") == "204-20-2") & pl.col("DEPTH").is_between(1998.00, 2018.55))
        .then(pl.col("DEPTH") + 2.0)
        .when((pl.col("WELL") == "204-20-3") & pl.col("DEPTH").is_between(2401.00, 2425.75))
        .then(pl.col("DEPTH") - 1.2)
        .when((pl.col("WELL") == "204-20-3") & pl.col("DEPTH").is_between(2427.50, 2436.83))
        .then(pl.col("DEPTH") - 2.7)
        .when((pl.col("WELL") == "204-20-3") & pl.col("DEPTH").is_between(2658.00, 2685.79))
        .then(pl.col("DEPTH") + 1.2)
        .when((pl.col("WELL") == "204-20-3") & pl.col("DEPTH").is_between(2958.00, 2978.15))
        .then(pl.col("DEPTH") + 1.6)
        .when((pl.col("WELL") == "204-24a-6") & pl.col("DEPTH").is_between(2211.00, 2230.70))
        .then(pl.col("DEPTH") + 3.5)
        .when((pl.col("WELL") == "204-24a-6") & pl.col("DEPTH").is_between(2416.00, 2429.67))
        .then(pl.col("DEPTH") + 2.0)
        .when((pl.col("WELL") == "204-24a-6") & pl.col("DEPTH").is_between(2429.67, 2438.96))
        .then(pl.col("DEPTH") + 2.43)
        .when((pl.col("WELL") == "204-24a-6") & pl.col("DEPTH").is_between(2440.20, 2462.93))
        .then(pl.col("DEPTH") + 0.8)
        .when((pl.col("WELL") == "204-24a-6") & pl.col("DEPTH").is_between(2485.60, 2493.50))
        .then(pl.col("DEPTH") + 0.4)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2075.00, 2102.00))
        .then(pl.col("DEPTH") + 2.2)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2102.00, 2127.85))
        .then(pl.col("DEPTH") + 2.35)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2128.50, 2145.90))
        .then(pl.col("DEPTH") + 2.0)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2146.00, 2162.60))
        .then(pl.col("DEPTH") + 1.8)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2163.00, 2179.30))
        .then(pl.col("DEPTH") + 1.2)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2180.00, 2188.56))
        .then(pl.col("DEPTH") + 1.0)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2189.00, 2206.92))
        .then(pl.col("DEPTH") + 0.85)
        .when((pl.col("WELL") == "204-24a-7") & pl.col("DEPTH").is_between(2208.50, 2240.65))
        .then(pl.col("DEPTH") + 0.2)
        .otherwise(pl.col("DEPTH"))
        .alias("DEPTH"),
    )

    df = df.sort(["WELL", "DEPTH"])

    return df


def log1p_resistivity_logs(df: pl.DataFrame) -> pl.DataFrame:
    """Apply log1p transformation to resistivity logs in the DataFrame.

    Parameters
    ----------
    logs : pl.DataFrame
        Input DataFrame containing well log data.

    Returns
    -------
    pl.DataFrame
        DataFrame with log1p transformed resistivity logs.
    """

    df = df.with_columns(
        pl.col("RDEP").log1p().alias("RDEP"),
        pl.col("RSHAL").log1p().alias("RSHAL"),
    )

    return df


def report_perma_scores(y_true: np.ndarray, y_pred: np.ndarray, log1p: bool = False) -> pl.DataFrame:
    """Calculate and report regression metrics for permeability predictions.

    Parameters
    ----------
    y_true : np.ndarray
        True permeability values.
    y_pred : np.ndarray
        Predicted permeability values.
    log1p : bool, optional
        Whether the log1p is applied to the values, by default False.
    Returns
    -------
    pl.DataFrame
        DataFrame containing RMSE and R2 scores.
    """

    low_perm = y_true < 10.0
    moderate_perm = (y_true >= 10.0) & (y_true < 100.0)
    high_perm = y_true >= 100.0

    if log1p:
        y_true = np.log1p(y_true)
        y_pred = np.log1p(y_pred)

    rmse = mean_squared_error(y_true, y_pred)
    rmse_low_perm = mean_squared_error(y_true[low_perm], y_pred[low_perm])
    rmse_moderate_perm = mean_squared_error(y_true[moderate_perm], y_pred[moderate_perm])
    rmse_high_perm = mean_squared_error(y_true[high_perm], y_pred[high_perm])

    r2 = r2_score(y_true, y_pred)
    r2_low_perm = r2_score(y_true[low_perm], y_pred[low_perm])
    r2_moderate_perm = r2_score(y_true[moderate_perm], y_pred[moderate_perm])
    r2_high_perm = r2_score(y_true[high_perm], y_pred[high_perm])

    scores = pl.DataFrame(
        {
            "Metric": [
                "RMSE",
                "RMSE Low Perm (<10 mD)",
                "RMSE Moderate Perm (10-100 mD)",
                "RMSE High Perm (>=100 mD)",
                "R2",
                "R2 Low Perm (<10 mD)",
                "R2 Moderate Perm (10-100 mD)",
                "R2 High Perm (>=100 mD)",
            ],
            "Score": [
                rmse,
                rmse_low_perm,
                rmse_moderate_perm,
                rmse_high_perm,
                r2,
                r2_low_perm,
                r2_moderate_perm,
                r2_high_perm,
            ],
        }
    )

    return scores
