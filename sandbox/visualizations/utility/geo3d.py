"""3D geological visualization utilities (Plotly).

Outputs interactive HTML visualizations:
- 3D well sticks (property vs depth)
- 3D property surface (2.5D horizon over a depth window)
- 3D cross-section (data-driven along an arbitrary line)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree

try:
    import lasio
except Exception as e:  # pragma: no cover
    lasio = None

from .spatial import idw_interpolation, make_grid, normalize_well_name, project_lonlat_to_utm


def _find_repo_root(start: Path | None = None) -> Path:
    """Find repo root by walking upwards until pyproject.toml is found."""
    p = (start or Path.cwd()).resolve()
    for cand in [p] + list(p.parents):
        if (cand / "pyproject.toml").exists():
            return cand
    # fallback: current module's grandparent
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _find_repo_root()


def _resolve_path(p: str | Path) -> Path:
    """Resolve a path robustly from arbitrary working directories."""
    pp = Path(p)
    if pp.exists():
        return pp.resolve()
    pr = (REPO_ROOT / pp)
    if pr.exists():
        return pr.resolve()
    # try common fallbacks for filenames
    if pp.name == "Loc_well.csv":
        for alt in (REPO_ROOT / "data/geo/Loc_well.csv", REPO_ROOT / "notebooks/Loc_well.csv"):
            if alt.exists():
                return alt.resolve()
    raise FileNotFoundError(
        f"Path not found: {p} (cwd={Path.cwd()} repo_root={REPO_ROOT})")


def _ensure_outdir(out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path


def _read_locations_csv(path: str | Path) -> pd.DataFrame:
    path = _resolve_path(path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    # Accept: Well name, Longitude, Latitude OR well_name, lon, lat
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
    return df[["well_name", "lon", "lat"]].copy()


def _infer_depth_col(df: pd.DataFrame) -> str:
    for cand in ("DEPTH", "DEPT", "Depth", "depth"):
        if cand in df.columns:
            return cand
    # lasio.df() usually returns depth as index; we reset it upstream, but keep a fallback:
    if df.index.name and "depth" in str(df.index.name).lower():
        return "__index_depth__"
    raise ValueError(
        f"Cannot infer depth column from columns={df.columns.tolist()}")


def _extract_las_curve_mean_in_window(
    las_path: str | Path,
    property_name: str,
    depth_window: Optional[Tuple[float, float]] = None,
) -> Optional[float]:
    """Return mean property value inside depth_window (inclusive) for one LAS file."""
    if lasio is None:
        raise ImportError("lasio is required to read .las files")
    las = lasio.read(str(las_path))
    try:
        df = las.df().reset_index()
    except Exception:
        # Fallback: las.df() may already have DEPTH column
        df = las.df().copy()
        df = df.reset_index()

    depth_col = _infer_depth_col(df)
    if depth_col == "__index_depth__":
        df["DEPTH"] = df.index.values
        depth_col = "DEPTH"
    # case-insensitive curve match
    col_map = {c.upper(): c for c in df.columns}
    prop_col = col_map.get(str(property_name).upper())
    if prop_col is None:
        return None

    d = pd.to_numeric(df[depth_col], errors="coerce")
    v = pd.to_numeric(df[prop_col], errors="coerce")
    mask = np.isfinite(d.values) & np.isfinite(v.values) & (v.values > -900)

    if depth_window is not None:
        top, base = depth_window
        lo, hi = (top, base) if top <= base else (base, top)
        mask = mask & (d.values >= lo) & (d.values <= hi)

    vv = v.values[mask]
    if vv.size == 0:
        return None
    return float(np.nanmean(vv))


def _extract_las_curve_samples(
    las_path: str | Path,
    property_name: str,
    depth_decimation: int = 10,
) -> Optional[pd.DataFrame]:
    """Return samples (depth, value) from LAS for 3D well sticks."""
    if lasio is None:
        raise ImportError("lasio is required to read .las files")
    las = lasio.read(str(las_path))
    df = las.df().reset_index().rename(columns={"index": "DEPTH"})
    col_map = {c.upper(): c for c in df.columns}
    prop_col = col_map.get(str(property_name).upper())
    if prop_col is None:
        return None
    df = df[["DEPTH", prop_col]].copy()
    df["DEPTH"] = pd.to_numeric(df["DEPTH"], errors="coerce")
    df[prop_col] = pd.to_numeric(df[prop_col], errors="coerce")
    df = df[np.isfinite(df["DEPTH"]) & np.isfinite(df[prop_col])]
    df = df[df[prop_col] > -900]
    if df.empty:
        return None
    if depth_decimation and depth_decimation > 1:
        df = df.iloc[::depth_decimation].copy()
    df = df.rename(columns={prop_col: "value"})
    return df


def _find_las_for_well(las_dir: str | Path, well_name_norm: str) -> Optional[Path]:
    las_dir = _resolve_path(las_dir)
    if not las_dir.exists():
        return None
    for p in las_dir.glob("*.las"):
        stem = normalize_well_name(p.stem.replace("_logs", ""))
        if stem == well_name_norm:
            return p
    # second pass: allow substring match (handles slight naming variants)
    for p in las_dir.glob("*.las"):
        stem = normalize_well_name(p.stem.replace("_logs", ""))
        if stem in well_name_norm or well_name_norm in stem:
            return p
    return None


def plot_3d_well_logs(
    well_locations: str | Path | pd.DataFrame,
    las_dir: str | Path,
    property_name: str = "NPOR",
    out_html: str | Path | None = "outputs/figures/3d_well_logs.html",
    depth_decimation: int = 10,
    show: bool = False,
) -> Path | None:
    """3D well sticks: X/Y = UTM location, Z = -depth, color = property."""
    if isinstance(well_locations, (str, Path)):
        loc = _read_locations_csv(well_locations)
    else:
        loc = well_locations.copy()
        loc["well_name"] = loc["well_name"].apply(normalize_well_name)

    loc_utm, crs_info = project_lonlat_to_utm(
        loc, lon_col="lon", lat_col="lat")

    fig = go.Figure()
    used = 0

    for _, r in loc_utm.iterrows():
        well = r["well_name"]
        las_path = _find_las_for_well(las_dir, well)
        if las_path is None:
            continue
        samples = _extract_las_curve_samples(
            las_path, property_name, depth_decimation=depth_decimation)
        if samples is None or samples.empty:
            continue

        used += 1
        x = np.full(samples.shape[0], r["x"], dtype=float)
        y = np.full(samples.shape[0], r["y"], dtype=float)
        z = -samples["DEPTH"].values.astype(float)  # depth down is negative
        v = samples["value"].values.astype(float)

        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line=dict(color=v, colorscale="Viridis", width=6),
                name=well,
                hovertemplate=(
                    f"<b>Well</b>: {well}<br>"
                    "<b>X</b>: %{x:.0f} m<br>"
                    "<b>Y</b>: %{y:.0f} m<br>"
                    "<b>Z</b>: %{z:.1f} m<br>"
                    f"<b>{property_name}</b>: %{{line.color:.4f}}<extra></extra>"
                ),
                showlegend=False,
            )
        )

        # collar marker
        fig.add_trace(
            go.Scatter3d(
                x=[r["x"]],
                y=[r["y"]],
                z=[0.0],
                mode="markers+text",
                marker=dict(size=5, color="black"),
                text=[well],
                textposition="top center",
                name=f"{well}_collar",
                hovertemplate=f"<b>Well</b>: {well}<extra></extra>",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=f"3D Well Logs (sticks): {property_name} vs Depth<br><sub>UTM {crs_info['utm_zone']}{crs_info['hemisphere'][0].upper()} | Z downwards (negative)</sub>",
        scene=dict(
            xaxis_title="Easting (m, UTM)",
            yaxis_title="Northing (m, UTM)",
            zaxis_title="Depth (m, down)",
            zaxis=dict(autorange="reversed"),  # visually depth down
            aspectmode="data",
        ),
        template="plotly_white",
        margin=dict(l=0, r=0, t=60, b=0),
    )

    if show:
        fig.show()
        return None
    else:
        out_path = _ensure_outdir(out_html)
        fig.write_html(str(out_path), include_plotlyjs="cdn")
        return out_path


def plot_3d_property_surface(
    well_points: pd.DataFrame,
    depth_window: Tuple[float, float],
    property_name: str = "NPOR",
    resolution: float = 250.0,
    power: float = 2.0,
    out_html: str | Path | None = "outputs/figures/3d_property_surface.html",
    show: bool = False,
) -> Path | None:
    """2.5D horizon surface at depth_mid with IDW in XY."""
    required_cols = {"x", "y", "well_name", "value"}
    if not required_cols.issubset(set(well_points.columns)):
        raise ValueError(
            f"well_points must contain columns: {sorted(required_cols)}")

    top, base = depth_window
    depth_mid = float((top + base) / 2.0)

    # Expect well_points has 'value' as mean property in window
    if "value" not in well_points.columns:
        raise ValueError(
            "well_points must contain 'value' (mean property in depth window)")

    pts = well_points.dropna(subset=["x", "y", "value"]).copy()
    if pts.empty:
        raise ValueError(
            "No valid points for surface interpolation (likely the LAS files do not contain this curve "
            f"or the depth_window has no samples). property_name={property_name} depth_window={depth_window}"
        )

    xi, yi = make_grid(pts["x"].values, pts["y"].values,
                       resolution=resolution, padding=0.1)
    zi = idw_interpolation(
        pts["x"].values,
        pts["y"].values,
        pts["value"].values.astype(float),
        xi,
        yi,
        power=power,
        max_distance=None,
    )
    zsurf = np.full_like(zi, -depth_mid, dtype=float)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=xi,
            y=yi,
            z=zsurf,
            surfacecolor=zi,
            colorscale="Viridis",
            colorbar=dict(title=f"{property_name} (a.u.)"),
            opacity=0.95,
            hovertemplate=(
                "<b>X</b>: %{x:.0f} m<br>"
                "<b>Y</b>: %{y:.0f} m<br>"
                "<b>Depth</b>: %{z:.1f} m<br>"
                f"<b>{property_name}</b>: %{{surfacecolor:.4f}}<extra></extra>"
            ),
            name="surface",
            showscale=True,
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=pts["x"],
            y=pts["y"],
            z=np.full(pts.shape[0], -depth_mid),
            mode="markers+text",
            marker=dict(size=6, color=pts["value"], colorscale="Viridis", line=dict(
                width=1, color="white")),
            text=pts["well_name"],
            textposition="top center",
            showlegend=False,
            hovertemplate=(
                "<b>Well</b>: %{text}<br>"
                "<b>Depth</b>: %{z:.1f} m<br>"
                f"<b>{property_name}</b>: %{{marker.color:.4f}}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=f"3D Property Surface (2.5D): {property_name} | Window {top}–{base} m<br><sub>Z = -depth_mid (downwards)</sub>",
        scene=dict(
            xaxis_title="Easting (m, UTM)",
            yaxis_title="Northing (m, UTM)",
            zaxis_title="Depth (m, down)",
            zaxis=dict(autorange="reversed"),
            aspectmode="data",
        ),
        template="plotly_white",
        margin=dict(l=0, r=0, t=60, b=0),
    )

    if show:
        fig.show()
        return None
    else:
        out_path = _ensure_outdir(out_html)
        fig.write_html(str(out_path), include_plotlyjs="cdn")
        return out_path


def plot_3d_cross_section(
    well_samples: pd.DataFrame,
    start_xy: Tuple[float, float],
    end_xy: Tuple[float, float],
    property_name: str = "NPOR",
    max_offset_m: float = 5000.0,
    depth_decimation: int = 10,
    dist_resolution_m: float = 250.0,
    depth_resolution_m: float = 10.0,
    power: float = 2.0,
    out_html: str | Path | None = "outputs/figures/3d_cross_section.html",
    show: bool = False,
) -> Path | None:
    """3D cross-section: project samples to section line and interpolate in (distance, depth)."""
    required = {"x", "y", "DEPTH", "value", "well_name"}
    if not required.issubset(set(well_samples.columns)):
        raise ValueError(
            f"well_samples must contain columns: {sorted(required)}")

    x0, y0 = start_xy
    x1, y1 = end_xy
    dx = x1 - x0
    dy = y1 - y0
    L = float(np.hypot(dx, dy))
    if L <= 0:
        raise ValueError("start_xy and end_xy must be different")
    ux, uy = dx / L, dy / L

    s = well_samples.copy()
    s["DEPTH"] = pd.to_numeric(s["DEPTH"], errors="coerce")
    s["value"] = pd.to_numeric(s["value"], errors="coerce")
    s = s.dropna(subset=["x", "y", "DEPTH", "value"])
    if s.empty:
        raise ValueError("No valid samples for cross-section")

    # project to line: along-distance t and perpendicular offset
    rx = s["x"].values - x0
    ry = s["y"].values - y0
    t = rx * ux + ry * uy
    off = np.abs(-rx * uy + ry * ux)
    s = s.assign(dist=t, offset=off)
    s = s[(s["dist"] >= 0) & (s["dist"] <= L) &
          (s["offset"] <= max_offset_m)].copy()
    if s.empty:
        raise ValueError("No samples within max_offset_m of section line")

    # decimate by depth per well for performance
    if depth_decimation and depth_decimation > 1:
        s = s.sort_values(["well_name", "DEPTH"]).groupby(
            "well_name", as_index=False).nth(slice(None, None, depth_decimation))

    # grid in (distance, depth)
    dist_grid = np.arange(0, L + dist_resolution_m, dist_resolution_m)
    depth_grid = np.arange(s["DEPTH"].min(), s["DEPTH"].max(
    ) + depth_resolution_m, depth_resolution_m)
    DD, ZZ = np.meshgrid(dist_grid, depth_grid)

    # IDW in (dist, depth)
    pts = np.column_stack([s["dist"].values, s["DEPTH"].values])
    grid_pts = np.column_stack([DD.ravel(), ZZ.ravel()])
    tree = cKDTree(pts)
    # k nearest for speed/stability
    k = min(12, len(pts))
    dists, idxs = tree.query(grid_pts, k=k)
    dists = np.maximum(dists, 1e-6)
    w = 1.0 / (dists**power)
    v = s["value"].values[idxs]
    zi = np.sum(w * v, axis=1) / np.sum(w, axis=1)
    V = zi.reshape(DD.shape)

    # Embed section plane in 3D:
    # x = x0 + dist*ux, y = y0 + dist*uy, z = -depth
    X = x0 + DD * ux
    Y = y0 + DD * uy
    Z = -ZZ

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            surfacecolor=V,
            colorscale="Viridis",
            colorbar=dict(title=f"{property_name} (a.u.)"),
            opacity=0.95,
            showscale=True,
            hovertemplate=(
                "<b>Along</b>: %{customdata[0]:.0f} m<br>"
                "<b>Depth</b>: %{customdata[1]:.1f} m<br>"
                f"<b>{property_name}</b>: %{{surfacecolor:.4f}}<extra></extra>"
            ),
            customdata=np.dstack([DD, ZZ]),
        )
    )

    # section line (top)
    fig.add_trace(
        go.Scatter3d(
            x=[x0, x1],
            y=[y0, y1],
            z=[0, 0],
            mode="lines",
            line=dict(color="black", width=6),
            name="Section (surface)",
            hovertemplate="<b>Section line</b><extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=f"3D Cross-Section: {property_name} | max offset {max_offset_m:.0f} m<br><sub>Section direction: NW–SE style (user-defined)</sub>",
        scene=dict(
            xaxis_title="Easting (m, UTM)",
            yaxis_title="Northing (m, UTM)",
            zaxis_title="Depth (m, down)",
            zaxis=dict(autorange="reversed"),
            aspectmode="data",
        ),
        template="plotly_white",
        margin=dict(l=0, r=0, t=60, b=0),
    )

    if show:
        fig.show()
        return None
    else:
        out_path = _ensure_outdir(out_html)
        fig.write_html(str(out_path), include_plotlyjs="cdn")
        return out_path


def build_well_property_points_from_las(
    well_locations: str | Path | pd.DataFrame,
    las_dir: str | Path,
    property_name: str = "NPOR",
    depth_window: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Return UTM well points with mean property in depth_window (or full)."""
    if isinstance(well_locations, (str, Path)):
        loc = _read_locations_csv(well_locations)
    else:
        loc = well_locations.copy()
        loc["well_name"] = loc["well_name"].apply(normalize_well_name)

    loc_utm, _ = project_lonlat_to_utm(loc, lon_col="lon", lat_col="lat")
    # Try requested curve first, then common fallbacks for robustness
    candidates = [property_name]
    for c in ["NEUT", "NPOR", "RHOB", "GR", "DTC"]:
        if str(c).upper() != str(property_name).upper():
            candidates.append(c)

    rows: list[dict] = []
    used_curve: Optional[str] = None
    for _, r in loc_utm.iterrows():
        las_path = _find_las_for_well(las_dir, r["well_name"])
        if las_path is None:
            continue
        m = None
        curve_used = None
        for cand in candidates:
            m = _extract_las_curve_mean_in_window(
                las_path, cand, depth_window=depth_window)
            if m is not None:
                curve_used = str(cand).upper()
                break
        if m is None:
            continue
        used_curve = used_curve or curve_used
        rows.append({"well_name": r["well_name"], "x": r["x"],
                    "y": r["y"], "value": m, "property_name": curve_used})

    # Always return with stable columns
    if not rows:
        return pd.DataFrame(columns=["well_name", "x", "y", "value", "property_name"])
    return pd.DataFrame(rows)


def build_well_samples_from_las(
    well_locations: str | Path | pd.DataFrame,
    las_dir: str | Path,
    property_name: str = "NPOR",
    depth_decimation: int = 10,
) -> pd.DataFrame:
    """Return concatenated sample dataframe with columns: well_name, x, y, DEPTH, value."""
    if isinstance(well_locations, (str, Path)):
        loc = _read_locations_csv(well_locations)
    else:
        loc = well_locations.copy()
        loc["well_name"] = loc["well_name"].apply(normalize_well_name)

    loc_utm, _ = project_lonlat_to_utm(loc, lon_col="lon", lat_col="lat")
    candidates = [property_name]
    for c in ["NEUT", "NPOR", "RHOB", "GR", "DTC"]:
        if str(c).upper() != str(property_name).upper():
            candidates.append(c)

    all_rows = []
    for _, r in loc_utm.iterrows():
        las_path = _find_las_for_well(las_dir, r["well_name"])
        if las_path is None:
            continue
        samples = None
        curve_used = None
        for cand in candidates:
            samples = _extract_las_curve_samples(
                las_path, cand, depth_decimation=depth_decimation)
            if samples is not None and not samples.empty:
                curve_used = str(cand).upper()
                break
        if samples is None:
            continue
        samples = samples.copy()
        samples["well_name"] = r["well_name"]
        samples["x"] = r["x"]
        samples["y"] = r["y"]
        samples["property_name"] = curve_used
        all_rows.append(
            samples[["well_name", "x", "y", "DEPTH", "value", "property_name"]])
    if not all_rows:
        return pd.DataFrame(columns=["well_name", "x", "y", "DEPTH", "value", "property_name"])
    return pd.concat(all_rows, ignore_index=True)
