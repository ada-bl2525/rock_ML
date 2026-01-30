import os

import joblib
import numpy as np
import plotly.express as px
import polars as pl

from ..proc import perma_proc as pp
from ..proc import wl_proc as wlp


def predict_perma(
    wireline_path: str,
    perma_path: str,
    model_path: str = "",
    shift: float = 0.0,
    lower_bound: float = 0.0,
    upper_bound: float = 0.0,
):
    """Predict permeability using a pre-trained regression model.

    Parameters
    ----------
    wireline_path : str
        Path to the wireline log file.
    perma_path : str
        Path to the permeability data file.
    model_path : str, optional
        Path to the pre-trained regression model file, by default uses a pre-trained histogram gradient boosting regression model.
    shift : float, optional
        Shift value to adjust predictions, by default 0.0
    lower_bound : float, optional
        Lower bound for shifting depth values, by default 0.0
    upper_bound : float, optional
        Upper bound for shifting depth values, by default 0.0
    Returns
    -------
    tuple
        A tuple containing the results DataFrame and the scores DataFrame.

    Raises
    ------
    ValueError
        If the wireline and permeability data are not from the same well.
    """
    # Set default model path if not provided
    if model_path == "":
        model_path = os.path.join(os.path.dirname(__file__), "perma_hgbr_model.pkl")

    # Reads and processes wireline and permeability data
    logs = wlp.wl_df_proc(wireline_path)
    perma = pp.read_well_perma(perma_path)

    # Check that both datasets are from the same well
    if logs.select(pl.col("WELL")).unique().to_series()[0] != perma.select(pl.col("WELL")).unique().to_series()[0]:
        raise ValueError("Wireline and Permeability data must be from the same well.")

    # Normalize the gamma ray log using regional statistics
    logs = _gamma_ray_normalize_single(logs)

    # Apply depth shift if specified
    if not np.isclose(shift, 0.0):
        perma = perma.with_columns(
            pl.when((pl.col("DEPTH").is_between(lower_bound, upper_bound)))
            .then(pl.col("DEPTH") + shift)
            .otherwise(pl.col("DEPTH"))
            .alias("DEPTH")
        )

        perma = perma.sort("WELL", "DEPTH")

    # Run the permeability prediction data preparation and feature engineering pipeline
    pred_data = pp.prepare_modelling_data(logs, perma)
    pred_data = pp.feature_engineering_for_perma(pred_data)

    # Load the pre-trained model and preprocessing pipeline
    model = joblib.load(model_path)
    proc_pipe_path = os.path.join(os.path.dirname(__file__), "..", "proc", "perma_proc_pipe.pkl")
    proc_pipe = joblib.load(proc_pipe_path)

    # Prepare features and make predictions
    X_pred = pred_data.select(pl.exclude(["WELL", "kh mD"]))
    X_pred = proc_pipe.transform(X_pred)
    y_pred = model.predict(X_pred)

    # Compile results in a polars DataFrame
    results_df = perma.with_columns(pl.lit(y_pred).alias("pred_kh mD"))

    # Prepare visualization results
    vis_results = (
        results_df.select(pl.col("DEPTH", "pred_kh mD"))
        .with_columns(pl.col("pred_kh mD").alias("PERM_FILLED"))
        .select(["DEPTH", "PERM_FILLED"])
    )

    # Prepare output paths
    output_name = logs.select(pl.col("WELL")).unique().to_series()[0] + "_pred_kh.csv"
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
    os.makedirs(base_dir, exist_ok=True)
    output_path_main = os.path.join(base_dir, output_name)
    output_path_viz = os.path.join(base_dir, output_name.replace(".csv", "_viz.csv"))

    # Save results to CSV files
    results_df.write_csv(output_path_main)
    vis_results.write_csv(output_path_viz)

    # Calculate performance scores
    y_test = perma.select(pl.col("kh mD")).to_numpy().flatten()
    y_pred = y_pred.flatten()
    scores = pp.report_perma_scores(y_test, y_pred)

    return results_df, scores


def plot_actual_vs_predicted_perma(
    y_true: np.ndarray, y_pred: np.ndarray, title: str = "Actual vs Predicted Permeability"
):
    """Plot actual vs predicted permeability.

    Parameters
    ----------
    y_true : np.ndarray
        Actual permeability values.
    y_pred : np.ndarray
        Predicted permeability values.
    title : str, optional
        Plot title, by default "Actual vs Predicted Permeability"
    """
    fig = px.scatter(
        x=y_true,
        y=y_pred,
        labels={"x": "Actual Permeability", "y": "Predicted Permeability"},
        title=title,
        width=800,
        height=600,
    )
    fig.add_shape(type="line", x0=0, y0=0, x1=max(y_true), y1=max(y_true), line=dict(color="Red", dash="dash"))
    fig.update_layout(showlegend=False)
    fig.show()


def _gamma_ray_normalize_single(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize the gamma ray (GR) log using stored regional mean and standard deviation.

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
    meant = 68.2  # Regional mean GR value
    sdt = 15.37  # Regional standard deviation of GR value

    df = df.join(gr_stats, on="WELL")
    df = df.with_columns(
        # (MEANT- 2 * SDT) + (SDT /     SDI)       * (CURVE        -    MEANI        + 2 *      SDI)    = CRVNORM
        ((meant - 2 * sdt) + (sdt / pl.col("SDI")) * (pl.col("GR") - pl.col("MEANI") + 2 * pl.col("SDI"))).alias("GR")
    )
    df = df.drop("MEANI", "SDI")
    return df
