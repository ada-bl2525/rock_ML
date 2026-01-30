import matplotlib.pyplot as plt
import pandas as pd
import os
import sys
from ..proc import wl_proc

sys.path.append(os.path.abspath(".."))


def Facies_files(facies_filepath):
    """
    Load facies CSV file into a pandas DataFrame.

    This reads the facies interpretation file (start depth, end depth, facies class).
    If no path is provided, it returns None.

    Parameters
    ----------
    facies_filepath : str
    Path to the facies CSV file.

    Returns
    -------
    pd.DataFrame or None
        Facies DataFrame if filepath is given, otherwise None.
    """
    # If no path is provided or the file does not exist
    if facies_filepath:
        return pd.read_csv(facies_filepath)
    return None


def load_facies_prediction(pred_facies_csv_path, well_name=None):
    """
    Load the facies prediction CSV file into a pandas DataFrame.

    This is mainly used to read the predicted facies results

    Parameters
    ----------
    pred_perm_csv_path : str
        Path to the predicted facies CSV file.

    Returns
    -------
    pd.DataFrame or None
        DataFrame containing prediction results if the path exists, otherwise None.
    """
    # If no path is provided or the file does not exist
    if not pred_facies_csv_path:
        return None

    # Read the prediction CSV
    pred = pd.read_csv(pred_facies_csv_path)
    return pred


def Premeability_files(Premeability_filepath):
    """
    Load permeability CSV file and clean it for plotting.

    This function reads the permeability CSV and then:
    - Replaces comma decimal separators with dot
    - Converts all values to numeric
    - Drops rows that contain NaN values

    Parameters
    ----------
    Premeability_filepath : str
    Path to the permeability CSV file.

    Returns
    -------
    pd.DataFrame or None
        Cleaned permeability DataFrame, or None if no path is provided.
    """
    if not Premeability_filepath:
        return None

    df = pd.read_csv(Premeability_filepath)

    # Replace comma decimals with dot
    df = df.replace(",", ".", regex=True)

    # Convert everything to numeric, invalid values become NaN
    df = df.apply(pd.to_numeric, errors="coerce")

    # Drop rows that contain any NaN
    df = df.dropna()

    return df


def load_perm_prediction(pred_perm_csv_path, well_name=None):
    """
    Load the permeability prediction CSV file into a pandas DataFrame.

    This is mainly used to read the predicted permeability results

    Parameters
    ----------
    pred_perm_csv_path : str
        Path to the predicted permeability CSV file.

    Returns
    -------
    pd.DataFrame or None
        DataFrame containing prediction results if the path exists, otherwise None.
    """
    # If no path is provided or the file does not exist
    if not pred_perm_csv_path:
        return None

    # Read the prediction CSV
    pred = pd.read_csv(pred_perm_csv_path)
    return pred


def DENC_Plot(ax, df):
    """
    Plot density log (DENS)

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and DENS columns.
    """
    # Stops If df is missing or DENS column doesn't exist
    if df is None or "DENS" not in df.columns:
        return
    # Plot density vs depth
    ax.plot(df["DENS"], df["DEPTH"], color="red", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Density (g/cc)")
    ax.set_xlim(1, 3)
    ax.xaxis.label.set_color("red")
    ax.tick_params(axis="x", colors="red")
    ax.spines["top"].set_edgecolor("red")
    ax.set_xticks([1, 2, 3])


def CALI_Plot(ax, df):
    """
    Plot caliper (CALI) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and CALI columns.
    """
    # Stops If df is missing or CALI column doesn't exist
    if df is None or "CALI" not in df.columns:
        return
    # Plot caliper vs depth
    ax.plot(df["CALI"], df["DEPTH"], color="black", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Caliper (in)")
    ax.xaxis.label.set_color("black")
    ax.set_xlim(0, 24)  # The wellbore is 12 in hole section
    ax.set_ylabel("Depth (m)", color="black", size=10, weight="bold")
    ax.tick_params(axis="x", colors="black")
    # Move the top axis to avoid overlaping
    ax.spines["top"].set_position(("axes", 1.08))
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_edgecolor("black")
    ax.set_xticks([0, 12, 24])


def GR_Plot(ax, df):
    """
    Plot gamma ray (GR) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and GR columns.
    """
    # Stops If df is missing or GR column doesn't exist
    if df is None or "GR" not in df.columns:
        return
    # Plot Gamma Ray vs depth
    ax.plot(df["GR"], df["DEPTH"], color="green", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Gamma Ray (API)")
    ax.xaxis.label.set_color("green")
    ax.set_xlim(0, 150)
    ax.set_ylabel("Depth (m)", color="black", size=10, weight="bold")
    ax.tick_params(axis="x", colors="green")
    ax.spines["top"].set_edgecolor("green")
    ax.set_xticks([0, 75, 150])


def NEUT_Plot(ax, df):
    """
    Plot neutron porosity (NEUT) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and NEUT columns.
    """
    # Stops If df is missing or NEUT column doesn't exist
    if df is None or "NEUT" not in df.columns:
        return
    # Plot Neutron Porosity vs depth
    ax.plot(df["NEUT"], df["DEPTH"], color="blue", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Neutron (v/v)")
    ax.xaxis.label.set_color("blue")
    ax.set_xlim(-1, 1)
    ax.tick_params(axis="x", colors="blue")
    ax.spines["top"].set_position(("axes", 1.08))
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_edgecolor("blue")
    ax.set_xticks([-1, 0, 1])


def PEF_Plot(ax, df):
    """
    Plot photoelectric factor (PEF) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and PEF columns.
    """
    # Stops If df is missing or PEF column doesn't exist
    if df is None or "PEF" not in df.columns:
        return
    # Plot photoelectric factor vs depth
    ax.plot(df["PEF"], df["DEPTH"], color="orange", linestyle="--", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Photoelectric Factor (barns/e⁻)")
    ax.set_xlim(0, 30)
    ax.xaxis.label.set_color("orange")
    ax.tick_params(axis="x", colors="orange")
    ax.spines["top"].set_position(("axes", 1.14))
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_edgecolor("orange")
    ax.set_xticks([0, 30])


def DTC_Plot(ax, df):
    """
    Plot compressional slowness (DTC) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and DTC columns.
    """
    # Stops If df is missing or DTC column doesn't exist
    if df is None or "DTC" not in df.columns:
        return
    # Plot compressional slowness vs depth
    ax.plot(df["DTC"], df["DEPTH"], color="gray", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Compressional Slowness (µs/ft)")
    ax.xaxis.label.set_color("gray")
    ax.tick_params(axis="x", colors="gray")
    ax.spines["top"].set_edgecolor("gray")
    ax.set_xticks([0, 200, 400])


def DTS1_Plot(ax, df):
    """
    Plot shear slowness (DTS1 or DTS) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and DTC columns.
    """
    # Stops If df is missing or DTC column doesn't exist
    col = "DTS1" if "DTS1" in df.columns else ("DTS" if "DTS" in df.columns else None)
    if df is None or col is None:
        return
    # Plot shear slowness vs depth
    ax.plot(df[col], df["DEPTH"], color="black", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Shear Slowness (µs/ft)")
    ax.xaxis.label.set_color("black")
    ax.tick_params(axis="x", colors="black")
    ax.spines["top"].set_position(("axes", 1.08))
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_edgecolor("black")
    ax.set_xticks([0, 200, 400])


def RDEP_Plot(ax, df):
    """
    Plot deep resistivity (RDEP) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and RDEP columns.
    """
    # Stops If df is missing or RDEP column doesn't exist
    if df is None or "RDEP" not in df.columns:
        return
    # Plot deep resistivity vs depth
    ax.set_xscale("log")  # Log scalling for deep resisitivity
    ax.plot(df["RDEP"], df["DEPTH"], color="blue", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Deep Resistivity (ohm·m)")
    ax.xaxis.label.set_color("blue")
    ax.tick_params(axis="x", colors="blue")
    ax.spines["top"].set_edgecolor("blue")


def RSHAL_Plot(ax, df):
    """
    Plot shallow resistivity (RSHAL) log

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where the curve will be plotted.
    df : pd.DataFrame
        Wireline dataframe that contains DEPTH and RSHAL columns.
    """
    # Stops If df is missing or RSHAL column doesn't exist
    if df is None or "RSHAL" not in df.columns:
        return
    # Plot shallow resistivity vs depth
    ax.set_xscale("log")  # Log scalling for deep resisitivity
    ax.plot(df["RSHAL"], df["DEPTH"], color="purple", linewidth=0.5)
    # Axis formatting
    ax.set_xlabel("Shallow Resistivity (ohm·m)")
    ax.xaxis.label.set_color("purple")
    ax.tick_params(axis="x", colors="purple")
    ax.spines["top"].set_position(("axes", 1.08))
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_edgecolor("purple")


def Facies_Plot(ax, facies_df):
    """
    Plot facies as color blocks

    This expects the facies_df to include:
    - Start Depth
    - End Depth
    - Facies Class Name

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where facies blocks will be drawn.
    facies_df : pd.DataFrame
        Facies dataframe loaded from the facies CSV.
    """
    # Dictionary for facies colors
    facies_colors = {
        "nc": "lightgray",
        "s": "lightyellow",
        "os": "yellow",
        "bs": "gray",
        "is": "blue",
        "ih": "blue",
        "sh": "green",
    }

    # Early stopping If no facies dataframe
    if facies_df is None:
        return

    # Remove x tick labels because facies is categorical
    ax.set_xticklabels([])
    # Plot facies as horizontal blocks by depth intervals
    for _, row in facies_df.iterrows():
        if (
            "Start Depth" in facies_df.columns
            and "End Depth" in facies_df.columns
            and "Facies Class Name" in facies_df.columns
        ):
            ax.axhspan(row["Start Depth"], row["End Depth"], color=facies_colors.get(row["Facies Class Name"], "black"))

    # Add title
    ax.text(0.2, 1.03, "Facies", horizontalalignment="left", transform=ax.transAxes, clip_on=False)

    # Add legend for facies


def Predi_Facies_Plot(ax, Pred_facies_df):
    """
    Plot predicted facies

    This expects Pred_facies_df to include:
    - DEPTH (numeric)
    - PRED (string)

    Notes
    -----
    - The prediction file is depth wise, not intervals.
    - We draw a small vertical block for each depth using a fixed thickness.


    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where predicted facies blocks will be drawn.
    Pred_facies_df : pd.DataFrame
        Predicted facies dataframe.
    """
    facies_colors = {
        "nc": "lightgray",
        "s": "lightyellow",
        "os": "yellow",
        "bs": "gray",
        "is": "blue",
        "ih": "blue",
        "sh": "green",
        # new prediction
        "ih_is": "blue",
        "os_s": "yellow",
        "bs_nc": "lightgray",
    }

    if Pred_facies_df is None:
        return

    if "depth" not in Pred_facies_df.columns or "facies_name" not in Pred_facies_df.columns:
        return

    ax.set_xticklabels([])

    thickness = 0.5  # meters (visual thickness)

    # filter out NO_DATA facies
    df = Pred_facies_df.query("facies_name != 'NO_DATA'")

    # Precompute tops and bases
    y_top = df["depth"].to_numpy()
    facies = df["facies_name"].to_numpy()
    import numpy as np

    # Loop only over facies types (usually small)
    for facies_name in np.unique(facies):
        mask = facies == facies_name
        color = facies_colors.get(facies_name)

        ax.hlines(
            y=y_top[mask],
            xmin=0,
            xmax=1,
            colors=color,
            linewidth=thickness,
            transform=ax.get_yaxis_transform(),
        )

    ax.text(
        0.5,
        1.03,
        "Facies\nPrediction",
        fontweight="bold",
        horizontalalignment="center",
        transform=ax.transAxes,
        clip_on=False,
    )

    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=facies_colors[k]) for k in facies_colors]
    ax.legend(
        legend_handles,
        facies_colors.keys(),
        loc="upper right",
        bbox_to_anchor=(6, 0),
        fancybox=True,
        shadow=True,
        ncol=4,
    )


def Premeability_Plot(ax, Premeability_df):
    """
    Plot measured permeability (kh) from the permeability CSV.

    This expects the permeability dataframe to include:
    - DEPTH
    - PERMEABILITY (HORIZONTAL)\\nKair\\nmd

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where permeability curve will be plotted.
    Premeability_df : pd.DataFrame
        Cleaned permeability dataframe returned from Premeability_files().
    """
    # Use log scale because permeability ranges are wide
    ax.set_xscale("log")
    # Axis formatting
    ax.set_xlabel("PERMEABILITY\n(md)")
    ax.xaxis.label.set_color("black")
    ax.tick_params(axis="x", colors="black")
    ax.spines["top"].set_edgecolor("black")

    # stops If no dataframe
    if Premeability_df is None:
        return
    col = "PERMEABILITY (HORIZONTAL)\nKair\nmd"
    # Plot permeability vs depth if the columns exist
    if col in Premeability_df.columns and "DEPTH" in Premeability_df.columns:
        ax.plot(Premeability_df[col], Premeability_df["DEPTH"], color="black", linewidth=0.5)


def Predi_Premeability_Plot(ax, Premeability_df):
    """
    Plot predicted permeability from the output CSV.

    This expects the prediction dataframe to contain:
    - PERM_PRED (predicted permeability)
    - DEPTH or DEPTH_LAS_ALIGN_DZ (depth column)

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Matplotlib axis where predicted permeability curve will be plotted.
    Premeability_df : pd.DataFrame
        Prediction dataframe loaded using load_perm_prediction().
    """
    # Use log scale because permeability ranges are wide
    ax.set_xscale("log")
    # Axis formatting
    ax.set_xlabel("PERMEABILITY\nPrediction (md)")
    ax.xaxis.label.set_color("red")
    ax.tick_params(axis="x", colors="red")
    ax.spines["top"].set_position(("axes", 1.08))
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_edgecolor("red")

    # stops If no dataframe
    if Premeability_df is None:
        return

    # Find correct depth column
    if "DEPTH" in Premeability_df.columns:
        depth_col = "DEPTH"
    elif "DEPTH_LAS_ALIGN_DZ" in Premeability_df.columns:
        depth_col = "DEPTH_LAS_ALIGN_DZ"
    else:
        return

    # Find predicted permeability column
    if "PERM_FILLED" in Premeability_df.columns:
        perm_col = "PERM_FILLED"
    elif "PERM_FILLED" not in Premeability_df.columns and "PERM_ORIG" in Premeability_df.columns:
        return
    else:
        return
    # Plot predicted permeability vs depth
    ax.plot(Premeability_df[perm_col], Premeability_df[depth_col], color="red", linewidth=0.6)


def Log_Plot(
    well_name,
    directory="wirelineLog",
    facies_csv_path=None,
    Premeability_csv_path=None,
    pred_perm_csv_path=None,
    pred_facies_csv_path=None,
    depth_interval=None,
    title="",
):
    """
    Plot the full well log panel.

    It will plot:
    - GR + CALI
    - Density + Neutron + PEF
    - DTC + DTS
    - RDEP + RSHAL
    - Facies
    - Facies Prediction
    - Permeability + Permeability Prediction

    Parameters
    ----------
    df : pd.DataFrame
        Main wireline dataframe for a selected well.
    facies_csv_path : str
        Path to facies CSV file.
    Premeability_csv_path : str
        Path to measured permeability CSV file.
    pred_perm_csv_path : str
        Path to predicted permeability CSV file.
    pred_facies_csv_path : str
        Path to predicted permeability CSV file.
    depth_interval : tuple of (float, float)
    title : str
    """
    # Load all required files
    wells_pd = wl_proc.wl_df_proc_pd(directory)
    print(wells_pd)
    # print(well_name)
    df = wells_pd[wells_pd["WELL"] == well_name].copy()
    print(wells_pd["WELL"].unique())
    if df.empty:
        print(f"No data found for well: {well_name}")
        return
    facies_df = Facies_files(facies_csv_path)
    Premeability_df = Premeability_files(Premeability_csv_path)
    Pred_perm_df = load_perm_prediction(pred_perm_csv_path)
    Pred_facies_df = load_facies_prediction(pred_facies_csv_path)

    # I used ChatGPT to assign the depth interval for better visualization

    if depth_interval is not None:
        top, base = depth_interval

        if df is not None and "DEPTH" in df.columns:
            df = df[(df["DEPTH"] >= top) & (df["DEPTH"] <= base)]

        if Premeability_df is not None and "DEPTH" in Premeability_df.columns:
            Premeability_df = Premeability_df[(Premeability_df["DEPTH"] >= top) & (Premeability_df["DEPTH"] <= base)]

        if Pred_perm_df is not None:
            depth_col = "DEPTH" if "DEPTH" in Pred_perm_df.columns else "DEPTH_LAS_ALIGN_DZ"
            Pred_perm_df = Pred_perm_df[(Pred_perm_df[depth_col] >= top) & (Pred_perm_df[depth_col] <= base)]

        if facies_df is not None:
            facies_df = facies_df[(facies_df["End Depth"] >= top) & (facies_df["Start Depth"] <= base)]

        if Pred_facies_df is not None:
            Pred_facies_df = Pred_facies_df[(Pred_facies_df["depth"] >= top) & (Pred_facies_df["depth"] <= base)]

    # Create the subplot layout
    fig, (ax1, ax2, ax3, ax4, ax5, ax6, ax7) = plt.subplots(
        figsize=(18, 18),
        ncols=7,
        sharey=True,
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.5, 0.5, 1]},
    )
    # print(wells_pd["WELL"].unique())
    # print(wells_pd)
    # Main title
    plot_title = title if title else "Well Log"
    plt.suptitle(
        plot_title,
        fontsize=16,
        fontweight="bold",
        y=1.06,
        bbox=dict(edgecolor="black", alpha=0.5),
    )
    # Extra axes for overlays the subplot
    ax11 = ax1.twiny()
    ax21 = ax2.twiny()
    ax22 = ax2.twiny()
    ax31 = ax3.twiny()
    ax41 = ax4.twiny()
    ax71 = ax7.twiny()

    # subplot 1 GR, CALI
    GR_Plot(ax1, df)
    CALI_Plot(ax11, df)

    # subplot 2 Density, Neutron, PEF
    DENC_Plot(ax2, df)
    NEUT_Plot(ax22, df)
    PEF_Plot(ax21, df)

    # subplot 3 DTC, DTS
    DTC_Plot(ax3, df)
    DTS1_Plot(ax31, df)

    # subplot 4 RDEP, RSHAL
    RDEP_Plot(ax4, df)
    RSHAL_Plot(ax41, df)

    # subplot 5 Facies

    Facies_Plot(ax5, facies_df)

    # subplot 6 Facies Prediction
    Predi_Facies_Plot(ax6, Pred_facies_df)

    # subplot 7 permeability (measured, predicted)
    Premeability_Plot(ax7, Premeability_df)
    Predi_Premeability_Plot(ax71, Pred_perm_df)

    # All subplots formating
    for ax in [ax1, ax2, ax3, ax4, ax5, ax6, ax7]:
        ax.invert_yaxis()
        ax.grid(which="major", color="lightgrey", linestyle="-")
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        ax.spines["top"].set_position(("axes", 1.02))

    fig.subplots_adjust(wspace=0.5)
    plt.show()
