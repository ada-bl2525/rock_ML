import os

import lasio
import pandas as pd
import polars as pl


def wl_df_proc(directory: str, files: list[str] = [], min_logs: int = 3) -> pl.DataFrame:
    """Process well log data from LAS files in a directory. Drops rows with insufficient log data
    and standardizes column names.

    By default, only rows with at least 3 non-null log values (excluding WELL and DEPTH) are kept.

    Parameters
    ----------
    directory : str
        Path to the directory containing LAS files.
    files : list[str], optional
        List of specific LAS files to read. If empty, all LAS files in the directory are read.
    min_logs : int, optional
        Minimum number of non-null log values required to keep a row, by default 3 (excluding WELL and DEPTH).

    Returns
    -------
    pl.DataFrame
        Processed well log data as a Polars DataFrame.
    """
    # Read well logs from LAS files
    wells_dict = _read_well_logs(directory, files)

    # Standardize column names for each well
    for well_name, df in wells_dict.items():
        df = _dts_columns_fix(df)
        df = _resistivity_columns_fix(df)
        wells_dict[well_name] = df

    # Concatenate all wells into a single DataFrame
    wells = pl.concat(list(wells_dict.values()), how="diagonal")

    # Filter rows with insufficient log data
    wells = _filter_rows_with_min_logs(wells, min_logs)

    # Normalize gamma ray log
    wells = _gamma_ray_normalize(wells)

    wells = wells.sort(by=["WELL", "DEPTH"])

    # Fill missing values
    # Assuming caliper of 1 (12 inch) where missing
    # Filling with linear interpolation, then forward and backward fill
    # Logs with large missing null values are not filled
    wells = wells.with_columns(
        pl.col("CALI").interpolate().fill_null(12),
        pl.col("GR", "DENS", "DENC", "DTC", "DTS", "NEUT", "PEF", "RDEP", "RSHAL")
        .interpolate()
        .fill_null(strategy="forward")
        .fill_null(strategy="backward"),
    )

    # Reorder columns and sort by WELL and DEPTH
    # DENC is density correction, which is unlikely to be used but kept for now
    keep_cols = ["WELL", "DEPTH", "CALI", "GR", "DENS", "DENC", "DTC", "DTS", "NEUT", "PEF", "RDEP", "RSHAL"]

    # Drop logs as follows:
    # drop_cols = ["DTS1", "DTS2", "SP", "RMED", "RMIC", "RACH", "RPCH", "RT"]
    # Large null percentage: DTS1, DTS2, SP, RMED, RMIC
    # Similarity to other logs, LWD logs (RACH, RPCH), and high percentage of null values: RACH, RPCH, RT
    # Note RT also has large outliers

    wells = wells.select(
        pl.col(keep_cols),
    )
    wells = wells.sort(by=["WELL", "DEPTH"])

    return wells


def wl_df_proc_pd(directory: str, files: list[str] = []) -> pd.DataFrame:
    """Performs the same operations as wl_df_proc but returns a pandas DataFrame.

    Parameters
    ----------
    directory : str
        Path to the directory containing LAS files.
    files : list[str], optional
        List of specific LAS files to read. If empty, all LAS files in the directory are read.

    Returns
    -------
    pd.DataFrame
        Processed well log data as a pandas DataFrame.
    """
    wells = wl_df_proc(directory, files)
    return wells.to_pandas()


def _read_well_logs(directory: str, files: list[str] = []) -> dict[str, pl.DataFrame]:
    """Reads all LAS files in a directory and returns a dictionary of Polars DataFrames.

    Parameters
    ----------
    directory : str
        Path to the directory containing LAS files.
    files : list[str], optional
        List of specific LAS files to read. If empty, all LAS files in the directory are read.

    Returns
    -------
    dict[str, pl.DataFrame]
        A dictionary of Polars DataFrames, each representing a well log.
    """
    if directory.endswith(".las") is False:
        if not files:
            dir_list = [f for f in os.listdir(directory) if f.endswith(".las")]
        else:
            dir_list = files
    elif directory.endswith(".las"):
        dir_list = [os.path.basename(directory)]
        directory = os.path.dirname(directory)

    wells = {}

    for file in dir_list:
        las = lasio.read(os.path.join(directory, file))
        well_name = file.split(".")[0].replace("_logs", "")
        well_pd = las.df().reset_index().rename(columns={"index": "DEPTH"})
        well_pl = pl.from_pandas(well_pd)
        well_pl = well_pl.with_columns(pl.lit(well_name).alias("WELL"))
        wells[well_name] = well_pl

    return wells


def _dts_columns_fix(df: pl.DataFrame) -> pl.DataFrame:
    """Fix dts column names to standard ones, and calculate DTS if missing.

    Assuming isotropic conditions, DTS is calculated as the average of DTS1 and DTS2

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with well log data.

    Returns
    -------
    pl.DataFrame
        DataFrame with standardized dts column names.
    """
    if "DTS_1" in df.columns:
        df = df.rename(mapping={"DTS_1": "DTS1"})
    if "DTS_2" in df.columns:
        df = df.rename(mapping={"DTS_2": "DTS2"})
    if "DTS" not in df.columns and "DTS1" in df.columns and "DTS2" in df.columns:
        df = df.with_columns(((df["DTS1"] + df["DTS2"]) / 2).alias("DTS"))
    return df


def _resistivity_columns_fix(df: pl.DataFrame) -> pl.DataFrame:
    """Fix resistivity column names to standard ones.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with well log data.

    Returns
    -------
    pl.DataFrame
        DataFrame with standardized resistivity column names.
    """
    if "AT60" in df.columns:
        if "RDEP" in df.columns:
            df = df.with_columns(pl.col("RDEP").fill_null(pl.col("AT60")))
        else:
            df = df.with_columns(pl.col("AT60").alias("RDEP"))

    if "AT20" in df.columns:
        if "RSHAL" in df.columns:
            df = df.with_columns(pl.col("RSHAL").fill_null(pl.col("AT20")))
        else:
            df = df.with_columns(pl.col("AT20").alias("RSHAL"))

    if "RLA2" in df.columns:
        if "RSHAL" in df.columns:
            df = df.with_columns(pl.col("RSHAL").fill_null(pl.col("RLA2")))
        else:
            df = df.with_columns(pl.col("RLA2").alias("RSHAL"))

    if "RLA4" in df.columns:
        if "RDEP" in df.columns:
            df = df.with_columns(pl.col("RDEP").fill_null(pl.col("RLA4")))
        else:
            df = df.with_columns(pl.col("RLA4").alias("RDEP"))

    df = df.drop("AT60", "AT20", "RLA2", "RLA4", strict=False)

    return df


def _filter_rows_with_min_logs(df: pl.DataFrame, min_logs: int) -> pl.DataFrame:
    """Filter rows with at least a minimum number of non-null log values.

    Adds 2 to min_logs to account for WELL and DEPTH columns.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with well log data.
    min_logs : int
        Minimum number of non-null log values required to keep a row.

    Returns
    -------
    pl.DataFrame
        Filtered DataFrame with rows having at least min_logs non-null values.
    """
    min_logs = min_logs + 2  # +2 for WELL and DEPTH columns
    df = df.with_columns(pl.sum_horizontal(pl.all().is_not_null()).alias("non_null_count"))
    df = df.filter(pl.col("non_null_count") >= min_logs)
    df = df.drop("non_null_count")
    return df


def compare_columns(df: pl.DataFrame, col1: str, col2: str) -> pl.DataFrame:
    """Compare two columns in a DataFrame and return the difference.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with well log data.
    col1 : str
        Name of the first column to compare.
    col2 : str
        Name of the second column to compare.

    Returns
    -------
    pl.DataFrame
        DataFrame with the well name, depth, the two columns, and their difference.
    """
    diff_col_name = f"diff_{col1}_{col2}"
    df = df.with_columns((pl.col(col1) - pl.col(col2)).alias(diff_col_name))

    return df.select("WELL", "DEPTH", col1, col2, diff_col_name)


def _scale_log(df: pl.DataFrame, col: str, factor: float) -> pl.DataFrame:
    """Scale a log column by a given factor.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with well log data.
    col : str
        Name of the column to scale.
    factor : float
        Scaling factor.

    Returns
    -------
    pl.DataFrame
        DataFrame with the scaled log column.
    """
    df = df.with_columns((pl.col(col) * factor).alias(col))
    return df


def _gamma_ray_normalize(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize the gamma ray (GR) log using regional mean and standard deviation.

    Method based on CRVNORM formula from the reference:
    https://onlinehelp.ihs.com/Energy/Petra/2020/Content/main_lognormalizationoverview.htm

    CRVNORM= (MEANT- 2*SDT) + (SDT/SDI)*(CURVE-MEANI+2*SDI)

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with well log data.

    Returns
    -------
    pl.DataFrame
        DataFrame with the normalized GR log.
    """

    gr_stats = df.group_by("WELL").agg(
        pl.col("GR").mean().alias("MEANI"),
        pl.col("GR").std().alias("SDI"),
    )
    meant = gr_stats.select(pl.col("MEANI").mean()).item()
    sdt = gr_stats.select(pl.col("SDI").mean()).item()

    df = df.join(gr_stats, on="WELL")
    df = df.with_columns(
        # (MEANT- 2 * SDT) + (SDT /     SDI)       * (CURVE        -    MEANI        + 2 *      SDI)    = CRVNORM
        ((meant - 2 * sdt) + (sdt / pl.col("SDI")) * (pl.col("GR") - pl.col("MEANI") + 2 * pl.col("SDI"))).alias("GR")
    )
    df = df.drop("MEANI", "SDI")
    return df


def interpolate_logs(df: pl.DataFrame, depths: list[dict[str, float]]) -> pl.DataFrame:
    """Interpolate missing log values using linear interpolation, followed by forward and backward fill.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame with well log data.
    depths : list[dict[str, float]]
        List of dictionaries with wells, and depths as keys and their values
    Returns
    -------
    pl.DataFrame
        DataFrame with interpolated log values at the specified depths.
    """
    df2 = pl.DataFrame(depths)
    df_out = pl.concat([df, df2], how="diagonal")
    df_out = df_out.sort(by=["WELL", "DEPTH"])

    df_out = df_out.sort(by=["WELL", "DEPTH"])
    df_out = df_out.with_columns(
        pl.col("CALI").interpolate().fill_null(12),
        pl.col("GR", "DENS", "DENC", "DTC", "DTS", "NEUT", "PEF", "RDEP", "RSHAL")
        .interpolate()
        .fill_null(strategy="forward")
        .fill_null(strategy="backward"),
    )

    df_out = df_out.filter(pl.col("DEPTH").is_in(df2["DEPTH"].implode()) & pl.col("WELL").is_in(df2["WELL"].implode()))

    return df_out


def interpolate_logs_pd(df: pd.DataFrame, depths: list[dict[str, float]]) -> pd.DataFrame:
    """Performs the same operations as interpolate_logs but returns a pandas DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with well log data.
    depths : list[dict[str, float]]
        List of dictionaries with wells, and depths as keys and their values
    Returns
    -------
    pd.DataFrame
        DataFrame with interpolated log values at the specified depths.
    """
    df_pl = pl.from_pandas(df)
    df_out = interpolate_logs(df_pl, depths)

    return df_out.to_pandas()
