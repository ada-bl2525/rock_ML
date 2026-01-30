"""Advanced geological map visualizations.

Includes:
- Facies point map (categorical with legend)
- Facies Voronoi control-area map (clipped to convex hull)
- Permeability (log10 mD) point / IDW grid heatmap / contour map
- Small multiples (2x3) for multiple log properties (means over depth window)
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon as MplPolygon

from scipy.spatial import ConvexHull, Voronoi

try:
    import lasio
except Exception:  # pragma: no cover
    lasio = None

from .spatial import (
    idw_interpolation,
    make_grid,
    normalize_well_name,
    project_lonlat_to_utm,
)

# Facies name mapping for legend display
# Maps facies codes to human-readable names
# String codes (common in geological data)
FACIES_NAME_MAP = {
    # String facies codes
    "ih": "Interbedded Heterolithic",
    "os": "Oil Sand",
    "is": "Interbedded Sand",
    "s": "Sand",
    "sh": "Shale",
    "nc": "Non-reservoir/Cement",
    "cs": "Coarse Sand",
    "ms": "Medium Sand",
    "fs": "Fine Sand",
    "slt": "Silt",
    "cly": "Clay",
    "lst": "Limestone",
    "dol": "Dolomite",
    # Numeric facies codes (fallback)
    0: "Facies 0",
    1: "Facies 1",
    2: "Facies 2",
    3: "Facies 3",
    4: "Facies 4",
    5: "Facies 5",
    6: "Facies 6",
    7: "Facies 7",
    8: "Facies 8",
    9: "Facies 9",
}


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _read_locations(loc_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(loc_csv)
    df.columns = df.columns.str.strip()
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if "well" in cl and "name" in cl:
            col_map[c] = "well_name"
        elif cl in ("lon", "longitude"):
            col_map[c] = "lon"
        elif cl in ("lat", "latitude"):
            col_map[c] = "lat"
    df = df.rename(columns=col_map)
    df["well_name"] = df["well_name"].apply(normalize_well_name)
    df_utm, crs_info = project_lonlat_to_utm(
        df[["well_name", "lon", "lat"]].copy())
    return df_utm


def _read_label_csvs(label_dir: str | Path, pattern: str = "*.csv") -> list[Path]:
    d = Path(label_dir)
    if not d.exists():
        return []
    return sorted(d.glob(pattern))


def _filter_depth_window(df: pd.DataFrame, depth_window: Tuple[float, float], depth_col: str = "depth") -> pd.DataFrame:
    top, base = depth_window
    lo, hi = (top, base) if top <= base else (base, top)
    dd = pd.to_numeric(df[depth_col], errors="coerce")
    return df.loc[np.isfinite(dd) & (dd >= lo) & (dd <= hi)].copy()


def load_facies_modes(
    facies_dir: str | Path,
    depth_window: Tuple[float, float],
    facies_col_candidates: Sequence[str] = (
        "facies class name",
        "facies_class_name",
        "facies",
        "facies_class",
        "faciesclass",
    ),
    depth_col_candidates: Sequence[str] = (
        "start depth",
        "end depth",
        "depth",
        "DEPTH",
        "Depth",
    ),
) -> pd.DataFrame:
    """Compute dominant facies (mode) per well over depth window.

    Returns columns: well_name, facies
    """
    rows: list[dict] = []
    for p in _read_label_csvs(facies_dir):
        well = normalize_well_name(p.stem)
        df = pd.read_csv(p)
        df.columns = df.columns.str.strip()

        # Case-insensitive matching
        df_cols_lower = {c.lower(): c for c in df.columns}
        depth_col = None
        for dc in depth_col_candidates:
            if dc.lower() in df_cols_lower:
                depth_col = df_cols_lower[dc.lower()]
                break

        fac_col = None
        for fc in facies_col_candidates:
            if fc.lower() in df_cols_lower:
                fac_col = df_cols_lower[fc.lower()]
                break

        if depth_col is None or fac_col is None:
            continue

        # If we have Start Depth / End Depth, use midpoint
        # If we have Start Depth / End Depth columns, use midpoint depth for window filtering
       # If we have Start Depth / End Depth columns, use midpoint depth for window filtering
        if "start" in depth_col.lower():
            end_col = next(
                (c for c in df.columns if (
                    "end" in c.lower() and "depth" in c.lower())),
                None,
            )
            if end_col is not None:
                df["_mid_depth"] = (df[depth_col] + df[end_col]) / 2.0
                depth_col = "_mid_depth"

        wdf = _filter_depth_window(df, depth_window, depth_col=depth_col)
        if wdf.empty:
            continue
        # mode (dominant)
        fac = wdf[fac_col].mode(dropna=True)
        if fac.empty:
            continue
        rows.append({"well_name": well, "facies": fac.iloc[0]})

    if not rows:
        return pd.DataFrame(columns=["well_name", "facies"])
    return pd.DataFrame(rows)


def merge_points_with_locations(points_df: pd.DataFrame, locations_utm: pd.DataFrame) -> pd.DataFrame:
    """Merge per-well point attributes with UTM locations. Requires well_name normalized."""
    if points_df.empty:
        return pd.DataFrame(columns=["well_name", "x", "y", "lon", "lat"])
    a = points_df.copy()
    if "well_name" not in a.columns:
        raise ValueError(
            f"points_df must contain 'well_name' column. Got columns: {a.columns.tolist()}")
    a["well_name"] = a["well_name"].apply(normalize_well_name)
    b = locations_utm.copy()
    b["well_name"] = b["well_name"].apply(normalize_well_name)
    out = pd.merge(a, b[["well_name", "x", "y", "lon", "lat"]],
                   on="well_name", how="inner")
    return out


def plot_facies_point_map(
    facies_points: pd.DataFrame,
    out_png: str | Path = "outputs/figures/facies_point_map.png",
    title: str = "Facies Point Map (dominant facies)",
    depth_window: Tuple[float, float] | None = None,
    facies_name_map: dict[int, str] | None = None,
) -> Path:
    """Categorical facies scatter with discrete legend."""
    out_png = _ensure_parent(out_png)
    if facies_points.empty:
        raise ValueError("No facies points to plot (empty DataFrame)")
    required_cols = ["x", "y", "facies"]
    missing = [c for c in required_cols if c not in facies_points.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available: {facies_points.columns.tolist()}")
    df = facies_points.dropna(subset=required_cols).copy()
    if df.empty:
        raise ValueError(
            "No facies points to plot (all rows have NaN in x/y/facies)")

    if facies_name_map is None:
        facies_name_map = FACIES_NAME_MAP

    facies_vals = sorted(df["facies"].unique().tolist(
    ), key=lambda x: (isinstance(x, (int, float)), x))
    cmap = plt.get_cmap("tab20" if len(facies_vals) > 10 else "tab10")
    color_map = {f: cmap(i % cmap.N) for i, f in enumerate(facies_vals)}

    # Build title with depth window if provided
    full_title = title
    if depth_window is not None:
        top, base = depth_window
        full_title = f"{title}\nDepth window: [{top:.1f}, {base:.1f}] m"

    fig, ax = plt.subplots(figsize=(12, 10))
    for f in facies_vals:
        sub = df[df["facies"] == f]
        # Use mapped name if available, otherwise use original facies value
        facies_key = int(f) if isinstance(f, (int, float)) and not isinstance(f, bool) else str(f).lower()
        facies_label = facies_name_map.get(facies_key, str(f).upper())
        ax.scatter(sub["x"], sub["y"], s=180, c=[
                   color_map[f]], edgecolors="black", linewidths=1.5, label=facies_label, zorder=5)

    ax.set_title(full_title, fontweight="bold")
    ax.set_xlabel("Easting (m, UTM)")
    ax.set_ylabel("Northing (m, UTM)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)

    leg = ax.legend(title="Facies", loc="best", frameon=True, framealpha=0.95)
    leg.get_title().set_fontweight("bold")

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _voronoi_finite_polygons_2d(vor: Voronoi, radius: Optional[float] = None):
    """Reconstruct infinite Voronoi regions to finite polygons.

    Adapted from: https://gist.github.com/pv/8036995
    """
    if vor.points.shape[1] != 2:
        raise ValueError("Requires 2D input")

    new_regions = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = np.ptp(vor.points, axis=0).max() * 2

    # map ridge points to ridge vertices
    all_ridges = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices, strict=False):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region_idx in enumerate(vor.point_region):
        vertices = vor.regions[region_idx]
        if all(v >= 0 for v in vertices):
            new_regions.append(vertices)
            continue

        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]

        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0 and v2 >= 0:
                continue

            t = vor.points[p2] - vor.points[p1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])

            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius

            new_vertices.append(far_point.tolist())
            new_region.append(len(new_vertices) - 1)

        # sort region vertices counterclockwise
        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = [v for _, v in sorted(
            zip(angles, new_region, strict=False))]

        new_regions.append(new_region)

    return new_regions, np.asarray(new_vertices)


def plot_facies_voronoi_map(
    facies_points: pd.DataFrame,
    out_png: str | Path = "outputs/figures/facies_voronoi_map.png",
    title: str = "Facies Voronoi Map (control areas)",
    depth_window: Tuple[float, float] | None = None,
    facies_name_map: dict[int, str] | None = None,
) -> Path:
    """Voronoi polygons colored by each well's dominant facies, clipped to convex hull."""
    out_png = _ensure_parent(out_png)
    df = facies_points.dropna(subset=["x", "y", "facies"]).copy()
    if df.shape[0] < 3:
        raise ValueError("Need at least 3 wells to build Voronoi map")

    if facies_name_map is None:
        facies_name_map = FACIES_NAME_MAP

    pts = df[["x", "y"]].values
    vor = Voronoi(pts)
    regions, vertices = _voronoi_finite_polygons_2d(vor)

    # convex hull boundary for clipping (software-like boundary)
    hull = ConvexHull(pts)
    hull_xy = pts[hull.vertices]
    hull_patch = MplPolygon(hull_xy, closed=True, facecolor="none",
                            edgecolor="black", linewidth=1.5, alpha=0.8)

    facies_vals = sorted(df["facies"].unique().tolist(
    ), key=lambda x: (isinstance(x, (int, float)), x))
    cmap = plt.get_cmap("tab20" if len(facies_vals) > 10 else "tab10")
    color_map = {f: cmap(i % cmap.N) for i, f in enumerate(facies_vals)}

    polys = []
    poly_colors = []
    for i, region in enumerate(regions):
        poly = vertices[region]
        polys.append(poly)
        poly_colors.append(color_map[df.iloc[i]["facies"]])

    # Build title with depth window if provided
    full_title = title
    if depth_window is not None:
        top, base = depth_window
        full_title = f"{title}\nDepth window: [{top:.1f}, {base:.1f}] m"

    fig, ax = plt.subplots(figsize=(12, 10))
    coll = PolyCollection(polys, facecolors=poly_colors,
                          edgecolors="white", linewidths=0.8, alpha=0.85, zorder=1)
    ax.add_collection(coll)
    ax.add_patch(hull_patch)
    coll.set_clip_path(hull_patch)

    # overlay well points
    for f in facies_vals:
        sub = df[df["facies"] == f]
        # Use mapped name if available, otherwise use original facies value
        facies_key = int(f) if isinstance(f, (int, float)) and not isinstance(f, bool) else str(f).lower()
        facies_label = facies_name_map.get(facies_key, str(f).upper())
        ax.scatter(sub["x"], sub["y"], s=80, c=[
                   color_map[f]], edgecolors="black", linewidths=1.0, label=facies_label, zorder=5)

    ax.set_title(full_title, fontweight="bold")
    ax.set_xlabel("Easting (m, UTM)")
    ax.set_ylabel("Northing (m, UTM)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)

    leg = ax.legend(title="Facies", loc="best", frameon=True, framealpha=0.95)
    leg.get_title().set_fontweight("bold")

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def load_permeability_log_points(
    perm_dir: str | Path,
    depth_window: Tuple[float, float],
    depth_col_candidates: Sequence[str] = ("depth", "DEPTH", "Depth"),
    perm_col_candidates: Sequence[str] = (
        "permeability (horizontal)",
        "permeability(horizontal)",
        "permeability",
        "perm",
        "PERMEABILITY",
        "k",
        "K",
    ),
) -> pd.DataFrame:
    """Compute mean permeability and log10(mD) per well over depth window.

    Returns columns: well_name, perm_md, log_perm, permeability
    - perm_md: mean permeability in mD (millidarcies)
    - log_perm: log10(perm_md)
    - permeability: alias for perm_md (backward compatibility)

    Units: permeability values are assumed to be in mD (millidarcies).
    Non-positive values are clipped to 1e-6 mD before computing log10.
    """
    rows: list[dict] = []
    n_nonpos_total = 0
    processed_wells: set[str] = set()  # Track processed wells to avoid duplicates
    
    # Process files - prefer data_* files over non-prefixed ones
    all_files = _read_label_csvs(perm_dir)
    # Sort so data_* files come first (they have better format)
    all_files = sorted(all_files, key=lambda x: (0 if x.stem.lower().startswith("data_") else 1, x.stem))
    
    for p in all_files:
        # Remove common prefixes like "data_" from filename
        stem = p.stem
        if stem.lower().startswith("data_"):
            stem = stem[5:]  # Remove "data_" prefix
        well = normalize_well_name(stem)
        
        # Skip if this well was already processed
        if well in processed_wells:
            continue
        df = pd.read_csv(p)
        # Clean column names: strip whitespace and normalize newlines/spaces
        df.columns = [c.strip().replace("\n", " ").replace("  ", " ")
                      for c in df.columns]

        # Case-insensitive matching for depth
        df_cols_lower = {c.lower(): c for c in df.columns}
        depth_col = None
        for dc in depth_col_candidates:
            if dc.lower() in df_cols_lower:
                depth_col = df_cols_lower[dc.lower()]
                break

        # Case-insensitive matching for permeability (prefer HORIZONTAL)
        perm_col = None
        # First try to find HORIZONTAL permeability
        for c in df.columns:
            cl = c.lower()
            if "permeability" in cl and "horizontal" in cl:
                perm_col = c
                break
        # If not found, try other candidates
        if perm_col is None:
            for pc in perm_col_candidates:
                if pc.lower() in df_cols_lower:
                    perm_col = df_cols_lower[pc.lower()]
                    break
                # Also try substring match
                for c in df.columns:
                    if pc.lower() in c.lower():
                        perm_col = c
                        break
                if perm_col:
                    break

        if depth_col is None or perm_col is None:
            continue

        wdf = _filter_depth_window(df, depth_window, depth_col=depth_col)
        if wdf.empty:
            continue

        perm_raw = pd.to_numeric(wdf[perm_col], errors="coerce").values
        perm_raw = perm_raw[np.isfinite(perm_raw)]
        if perm_raw.size == 0:
            continue

        # Handle non-positive values: clip to 1e-6 mD (robust approach)
        n_nonpos = (perm_raw <= 0).sum()
        n_nonpos_total += n_nonpos
        perm = np.clip(perm_raw, a_min=1e-6, a_max=None)

        mean_perm = float(np.mean(perm))
        rows.append({"well_name": well, "perm_md": mean_perm,
                    "log_perm": float(np.log10(mean_perm))})
        processed_wells.add(well)

    if not rows:
        return pd.DataFrame(columns=["well_name", "perm_md", "log_perm", "permeability"])

    result = pd.DataFrame(rows)
    # Add backward compatibility alias
    result["permeability"] = result["perm_md"]

    # Print info about non-positive values if any were found
    if n_nonpos_total > 0:
        print(
            f"Non-positive permeability values fixed (clipped to 1e-6 mD): {n_nonpos_total} samples across {len(rows)} wells")

    return result


def plot_permeability_point_map(
    perm_points: pd.DataFrame,
    out_png: str | Path = "outputs/figures/permeability_point_map.png",
    title: str = "Permeability Point Map (log10 mD)",
    depth_window: Tuple[float, float] | None = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Path:
    out_png = _ensure_parent(out_png)
    if perm_points.empty:
        raise ValueError("No permeability points to plot (empty DataFrame)")
    required_cols = ["x", "y", "log_perm"]
    missing = [c for c in required_cols if c not in perm_points.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available: {perm_points.columns.tolist()}")
    df = perm_points.dropna(subset=required_cols).copy()
    if df.empty:
        raise ValueError(
            "No permeability points to plot (all rows have NaN in x/y/log_perm)")

    vmin = float(df["log_perm"].min()) if vmin is None else vmin
    vmax = float(df["log_perm"].max()) if vmax is None else vmax

    # Build title with depth window if provided
    full_title = title
    if depth_window is not None:
        top, base = depth_window
        full_title = f"{title}\nDepth window: [{top:.1f}, {base:.1f}] m"

    fig, ax = plt.subplots(figsize=(12, 10))
    sc = ax.scatter(
        df["x"],
        df["y"],
        c=df["log_perm"],
        s=200,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        edgecolors="black",
        linewidths=1.8,
        alpha=0.9,
        zorder=5,
    )
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("log10(Permeability [mD])", rotation=270, labelpad=25)

    ax.set_title(full_title, fontweight="bold")
    ax.set_xlabel("Easting (m, UTM)")
    ax.set_ylabel("Northing (m, UTM)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def idw_grid_from_points(
    points_df: pd.DataFrame,
    value_col: str,
    resolution: float = 250.0,
    power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = points_df.dropna(subset=["x", "y", value_col]).copy()
    xi, yi = make_grid(df["x"].values, df["y"].values,
                       resolution=resolution, padding=0.1)
    zi = idw_interpolation(df["x"].values, df["y"].values,
                           df[value_col].values.astype(float), xi, yi, power=power)
    return xi, yi, zi


def plot_permeability_grid_heatmap(
    perm_points: pd.DataFrame,
    out_png: str | Path = "outputs/figures/permeability_grid_heatmap.png",
    title: str = "Permeability Grid Heatmap (IDW, log10 mD)",
    depth_window: Tuple[float, float] | None = None,
    resolution: float = 250.0,
    power: float = 2.0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Path:
    out_png = _ensure_parent(out_png)
    if perm_points.empty:
        raise ValueError("No permeability points to grid (empty DataFrame)")
    required_cols = ["x", "y", "log_perm"]
    missing = [c for c in required_cols if c not in perm_points.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available: {perm_points.columns.tolist()}")
    df = perm_points.dropna(subset=required_cols).copy()
    if df.empty:
        raise ValueError(
            "No permeability points to grid (all rows have NaN in x/y/log_perm)")

    vmin = float(df["log_perm"].min()) if vmin is None else vmin
    vmax = float(df["log_perm"].max()) if vmax is None else vmax

    xi, yi, zi = idw_grid_from_points(
        df, "log_perm", resolution=resolution, power=power)

    # Build title with depth window if provided
    full_title = title
    if depth_window is not None:
        top, base = depth_window
        full_title = f"{title}\nDepth window: [{top:.1f}, {base:.1f}] m"

    fig, ax = plt.subplots(figsize=(12, 10))
    mesh = ax.pcolormesh(xi, yi, zi, cmap="viridis", shading="auto",
                         vmin=vmin, vmax=vmax, alpha=0.9, zorder=1)
    sc = ax.scatter(df["x"], df["y"], c=df["log_perm"], cmap="viridis",
                    vmin=vmin, vmax=vmax, s=120, edgecolors="white", linewidths=2, zorder=5)

    cbar = plt.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("log10(Permeability [mD])", rotation=270, labelpad=25)

    ax.set_title(full_title, fontweight="bold")
    ax.set_xlabel("Easting (m, UTM)")
    ax.set_ylabel("Northing (m, UTM)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2, color="white", linestyle="--")

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_permeability_contour_map(
    perm_points: pd.DataFrame,
    out_png: str | Path = "outputs/figures/permeability_contour_map.png",
    title: str = "Permeability Contour Map (IDW, log10 mD)",
    depth_window: Tuple[float, float] | None = None,
    resolution: float = 250.0,
    power: float = 2.0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Path:
    out_png = _ensure_parent(out_png)
    if perm_points.empty:
        raise ValueError("No permeability points to contour (empty DataFrame)")
    required_cols = ["x", "y", "log_perm"]
    missing = [c for c in required_cols if c not in perm_points.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available: {perm_points.columns.tolist()}")
    df = perm_points.dropna(subset=required_cols).copy()
    if df.empty:
        raise ValueError(
            "No permeability points to contour (all rows have NaN in x/y/log_perm)")

    vmin = float(df["log_perm"].min()) if vmin is None else vmin
    vmax = float(df["log_perm"].max()) if vmax is None else vmax

    xi, yi, zi = idw_grid_from_points(
        df, "log_perm", resolution=resolution, power=power)

    # Build title with depth window if provided
    full_title = title
    if depth_window is not None:
        top, base = depth_window
        full_title = f"{title}\nDepth window: [{top:.1f}, {base:.1f}] m"

    fig, ax = plt.subplots(figsize=(12, 10))
    levels = np.linspace(vmin, vmax, 18)
    cf = ax.contourf(xi, yi, zi, levels=levels, cmap="viridis",
                     vmin=vmin, vmax=vmax, alpha=0.88, zorder=1)
    c = ax.contour(
        xi, yi, zi, levels=levels[::2], colors="black", linewidths=0.8, alpha=0.35, zorder=2)
    ax.clabel(c, inline=True, fontsize=8, fmt="%.2f")

    ax.scatter(df["x"], df["y"], c=df["log_perm"], cmap="viridis", vmin=vmin,
               vmax=vmax, s=120, edgecolors="white", linewidths=2, zorder=5)
    cbar = plt.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label("log10(Permeability [mD])", rotation=270, labelpad=25)

    ax.set_title(full_title, fontweight="bold")
    ax.set_xlabel("Easting (m, UTM)")
    ax.set_ylabel("Northing (m, UTM)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2, color="white", linestyle="--")

    plt.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png


def load_log_means_from_las(
    las_dir: str | Path,
    locations_utm: pd.DataFrame,
    depth_window: Tuple[float, float],
    curves: Sequence[str] = ("GR", "NPOR", "RHOB", "RESD", "DTC", "PEF"),
    decimation: int = 1,
) -> pd.DataFrame:
    """Compute per-well mean of each log curve within a depth window."""
    if lasio is None:
        raise ImportError("lasio is required to read .las files")
    las_dir = Path(las_dir)
    curves_u = [c.upper() for c in curves]

    # map normalized well name -> las path
    las_map = {}
    for p in las_dir.glob("*.las"):
        wn = normalize_well_name(p.stem.replace("_logs", ""))
        las_map[wn] = p

    rows = []
    for _, r in locations_utm.iterrows():
        well = normalize_well_name(r["well_name"])
        p = las_map.get(well)
        if p is None:
            continue
        las = lasio.read(str(p))
        df = las.df().reset_index().rename(columns={"index": "DEPTH"})
        if "DEPTH" not in df.columns:
            continue
        df["DEPTH"] = pd.to_numeric(df["DEPTH"], errors="coerce")
        wdf = _filter_depth_window(df, depth_window, depth_col="DEPTH")
        if wdf.empty:
            continue
        if decimation > 1:
            wdf = wdf.iloc[::decimation].copy()

        # case-insensitive columns
        col_map = {c.upper(): c for c in wdf.columns}
        row = {"well_name": well, "x": float(r["x"]), "y": float(r["y"])}
        ok = False
        for cu in curves_u:
            c = col_map.get(cu)
            if c is None:
                row[cu] = np.nan
                continue
            v = pd.to_numeric(wdf[c], errors="coerce").values
            v = v[np.isfinite(v) & (v > -900)]
            row[cu] = float(np.mean(v)) if v.size else np.nan
            ok = ok or np.isfinite(row[cu])
        if ok:
            rows.append(row)

    return pd.DataFrame(rows)


def plot_small_multiples_logs(
    df_logs: pd.DataFrame,
    out_png: str | Path = "outputs/figures/small_multiples_logs.png",
    props: Sequence[str] = ("GR", "NPOR", "RHOB", "RESD", "DTC", "PEF"),
    title: str = "Small Multiples: Log Means",
    depth_window: Tuple[float, float] | None = None,
) -> Path:
    """Dynamic small multiples scatter maps for available properties only."""
    out_png = _ensure_parent(out_png)
    props = [p.upper() for p in props]
    df = df_logs.dropna(subset=["x", "y"]).copy()
    if df.empty:
        raise ValueError("No log points to plot")

    # Filter to only properties that have valid data
    available_props = []
    for prop in props:
        if prop in df.columns:
            v = df[prop]
            if np.isfinite(v.values).any():
                available_props.append(prop)
    
    if not available_props:
        raise ValueError("No properties have valid data to plot")
    
    n_props = len(available_props)
    
    # Dynamic grid layout based on number of properties
    if n_props == 1:
        nrows, ncols = 1, 1
        figsize = (8, 7)
    elif n_props == 2:
        nrows, ncols = 1, 2
        figsize = (14, 6)
    elif n_props <= 4:
        nrows, ncols = 2, 2
        figsize = (14, 11)
    elif n_props <= 6:
        nrows, ncols = 2, 3
        figsize = (18, 11)
    else:
        nrows = (n_props + 2) // 3
        ncols = 3
        figsize = (18, 5 * nrows)

    # Build title with depth window if provided
    full_title = f"{title} ({n_props} properties)"
    if depth_window is not None:
        top, base = depth_window
        full_title = f"{title}\nDepth window: [{top:.1f}, {base:.1f}] m | {n_props} properties"

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    xlim = (df["x"].min(), df["x"].max())
    ylim = (df["y"].min(), df["y"].max())

    for i, prop in enumerate(available_props):
        ax = axes[i]
        v = df[prop]
        valid = np.isfinite(v.values)
        sc = ax.scatter(
            df.loc[valid, "x"],
            df.loc[valid, "y"],
            c=v.loc[valid],
            s=140,
            cmap="viridis",
            edgecolors="black",
            linewidths=1.0,
            alpha=0.9,
        )
        ax.set_title(prop, fontweight="bold")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=8)

    # Hide unused axes
    for i in range(n_props, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(full_title, fontweight="bold", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_png
