import builtins
import pandas as pd
import numpy as np
import polars as pl

# make golbal variable for default
LOG_COLS_DEFAULT = ["CALI", "GR", "DENS", "DENC", "DTC", "DTS", "NEUT", "PEF", "RDEP", "RSHAL"]
WELL_COL_DEFAULT = "WELL"
DEPTH_COL_DEFAULT = "DEPTH"


def prepare_logs_df(logs_df, well_col=WELL_COL_DEFAULT, depth_col=DEPTH_COL_DEFAULT, log_cols=LOG_COLS_DEFAULT):
    """
    Function to preprare the logs dataframe, mae sure no na:
    REturrns:
        cleaned_logs_df = pd.DataFrame
    """
    if isinstance(logs_df, pl.DataFrame):
        logs_df = logs_df.to_pandas()

    # make a copy of the logs df so it doesnt change the original
    df = logs_df[[well_col, depth_col] + list(log_cols)].copy()
    df[well_col] = df[well_col].astype(str).str.strip().str.lower()  # mkae the well name/id uniform

    # make sure data is numeric

    df[depth_col] = pd.to_numeric(df[depth_col], errors="coerce")

    for c in log_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # double check if there is na values
    df = df.dropna(subset=[well_col, depth_col]).sort_values([well_col, depth_col])
    return df


def build_logs_lookup(logs_df, well_col=WELL_COL_DEFAULT, depth_col=DEPTH_COL_DEFAULT, log_cols=LOG_COLS_DEFAULT):
    """
    Returns lookup dictionary:
      lookup["__log_cols__"] = tuple(log_cols)
      lookup[well] = {"depth": (N,), "logs": (N,F)}
    """
    # make a lookup dict
    lookup = {"__log_cols__": tuple(log_cols)}
    for well, g in logs_df.groupby(well_col, sort=False):
        lookup[str(well)] = {
            "depth": g[depth_col].to_numpy(np.float64),
            "logs": g[list(log_cols)].to_numpy(np.float32),
        }

    return lookup


def raw_logs_for_patch_window(
    logs_lookup: dict,
    well_id: str,
    d_top: float,
    d_bot: float,
    *,
    mode="midpoint",  # can use "midpoint" or "nearest_to_top" as teh patching value
    fill_value=np.nan,  #  to beused if the lookedup value is nan
):
    """
    This unction extracts raw log features for a given patch window defined by top and bottom depths.
    It uses a logs lookup dictionary to retrieve log data for the specified well.
    Returns:
      feat: (F,) float32 aligned raw log vector for this patch window
      ok: bool
    """
    # make sure the well is stripped and lowercased
    w = str(well_id).strip().lower()

    # look up the columns
    log_cols = logs_lookup.get("__log_cols__", tuple(LOG_COLS_DEFAULT))
    F = len(log_cols)

    # get the info for this well
    info = logs_lookup.get(w, None)
    if info is None:
        return np.full((F,), fill_value, dtype=np.float32), False

    # extract depth and logs
    depth = info["depth"]  # (N,)
    X = info["logs"]  # (N,F)

    lo = float(builtins.min(d_top, d_bot))
    hi = float(builtins.max(d_top, d_bot))

    ###------------THIS PART OF THE CODE WAS ASSISTED BY GEN-AI----------------###
    target = lo if mode == "nearest_to_top" else 0.5 * (lo + hi)

    # pick nearest depth sample (not just searchsorted)
    j = int(np.searchsorted(depth, target))
    if j <= 0:
        idx = 0
    elif j >= len(depth):
        idx = len(depth) - 1
    else:
        idx = j if abs(depth[j] - target) < abs(depth[j - 1] - target) else (j - 1)

    feat = X[idx].astype(np.float32, copy=False)
    ok = bool(np.isfinite(feat).any())
    return feat, ok
