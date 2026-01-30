"""Spatial processing utilities for well data: normalization, projection, and interpolation."""

import numpy as np
import pandas as pd
from pyproj import Transformer, CRS
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from scipy.spatial.distance import cdist
from typing import Tuple, Optional


def normalize_well_name(name: str) -> str:
    """Normalize well name to a standard format.

    Rules:
    - Convert to lowercase
    - Replace underscores with hyphens
    - Remove spaces
    - Standardize format (e.g., 204-19-3A -> 204-19-3a)

    Parameters
    ----------
    name : str
        Input well name (may contain _, spaces, mixed case)

    Returns
    -------
    str
        Normalized well name
    """
    if pd.isna(name) or name is None:
        return ""
    name = str(name).strip()
    name = name.lower()
    name = name.replace("_", "-")
    name = name.replace(" ", "")
    return name


def load_locations(path: str) -> pd.DataFrame:
    """Load well locations from CSV file.

    Expected columns: Well name (or well_name), Longitude (or lon), Latitude (or lat)

    Parameters
    ----------
    path : str
        Path to CSV file with well locations

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: well_name, lon, lat
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # Normalize column names
    col_mapping = {}
    for col in df.columns:
        col_lower = col.lower()
        if "well" in col_lower and "name" in col_lower:
            col_mapping[col] = "well_name"
        elif "longitude" in col_lower or col_lower == "lon":
            col_mapping[col] = "lon"
        elif "latitude" in col_lower or col_lower == "lat":
            col_mapping[col] = "lat"

    df = df.rename(columns=col_mapping)

    # Normalize well names
    if "well_name" in df.columns:
        df["well_name"] = df["well_name"].apply(normalize_well_name)

    # Ensure required columns exist
    required_cols = ["well_name", "lon", "lat"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found columns: {df.columns.tolist()}")

    return df[required_cols].copy()


def load_well_properties(
    path: str,
    well_col: Optional[str] = None,
    value_col: Optional[str] = None,
    property_name: Optional[str] = None,
) -> pd.DataFrame:
    """Load well properties from CSV file.

    Parameters
    ----------
    path : str
        Path to CSV file with well properties
    well_col : str, optional
        Name of well name column (auto-detected if None)
    value_col : str, optional
        Name of value column (auto-detected if None)
    property_name : str, optional
        Property name to filter/extract (if multiple properties in file)

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: well_name, value (and optionally property_name)
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # Auto-detect columns
    if well_col is None:
        well_cols = [c for c in df.columns if "well" in c.lower() and "name" in c.lower()]
        if well_cols:
            well_col = well_cols[0]
        else:
            raise ValueError(f"Cannot find well name column. Available: {df.columns.tolist()}")

    if value_col is None:
        # Look for common value column names
        value_candidates = ["value", "property_value", "property", "v"]
        for vc in value_candidates:
            if vc in df.columns:
                value_col = vc
                break
        if value_col is None:
            # Try to find numeric columns (excluding well_name, lon, lat, x, y)
            exclude = ["well_name", "lon", "lat", "x", "y", "property_name", "property_unit"]
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            numeric_cols = [c for c in numeric_cols if c.lower() not in [e.lower() for e in exclude]]
            if len(numeric_cols) == 1:
                value_col = numeric_cols[0]
            else:
                raise ValueError(f"Cannot auto-detect value column. Available: {df.columns.tolist()}")

    # Normalize well names
    df = df.copy()
    df["well_name"] = df[well_col].apply(normalize_well_name)

    # Filter by property_name if specified
    if property_name is not None and "property_name" in df.columns:
        df = df[df["property_name"].str.upper() == str(property_name).upper()].copy()

    result = pd.DataFrame({"well_name": df["well_name"], "value": df[value_col]})

    if "property_name" in df.columns:
        result["property_name"] = df["property_name"]

    return result


def merge_points(loc_df: pd.DataFrame, prop_df: pd.DataFrame) -> pd.DataFrame:
    """Merge location and property DataFrames.

    Parameters
    ----------
    loc_df : pd.DataFrame
        DataFrame with well_name, lon, lat
    prop_df : pd.DataFrame
        DataFrame with well_name, value

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with well_name, lon, lat, value
    """
    # Normalize well names in both DataFrames
    loc_df = loc_df.copy()
    prop_df = prop_df.copy()

    loc_df["well_name"] = loc_df["well_name"].apply(normalize_well_name)
    prop_df["well_name"] = prop_df["well_name"].apply(normalize_well_name)

    # Merge
    merged = pd.merge(loc_df, prop_df, on="well_name", how="inner")

    if len(merged) == 0:
        raise ValueError("No matching wells found after merge. Check well name normalization.")

    # Check for missing values
    missing_wells = loc_df[~loc_df["well_name"].isin(prop_df["well_name"])]["well_name"].unique()
    if len(missing_wells) > 0:
        print(f"Warning: {len(missing_wells)} wells in locations but not in properties: {missing_wells[:5]}...")

    missing_props = prop_df[~prop_df["well_name"].isin(loc_df["well_name"])]["well_name"].unique()
    if len(missing_props) > 0:
        print(f"Warning: {len(missing_props)} wells in properties but not in locations: {missing_props[:5]}...")

    # Remove rows with missing values
    initial_len = len(merged)
    merged = merged.dropna(subset=["lon", "lat", "value"])
    if len(merged) < initial_len:
        print(f"Warning: Removed {initial_len - len(merged)} rows with missing values")

    return merged[["well_name", "lon", "lat", "value"]].copy()


def project_lonlat_to_utm(
    df: pd.DataFrame, lon_col: str = "lon", lat_col: str = "lat"
) -> Tuple[pd.DataFrame, dict]:
    """Project longitude/latitude to UTM coordinates (meters).

    Automatically determines UTM zone based on data center.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with lon, lat columns
    lon_col : str
        Name of longitude column
    lat_col : str
        Name of latitude column

    Returns
    -------
    tuple
        (DataFrame with added x, y columns, CRS info dict)
    """
    df = df.copy()

    # Calculate center point
    lon_center = df[lon_col].mean()
    lat_center = df[lat_col].mean()

    # Determine UTM zone
    utm_zone = int(np.floor((lon_center + 180) / 6) + 1)
    hemisphere = "north" if lat_center >= 0 else "south"
    epsg_code = 32600 + utm_zone if hemisphere == "north" else 32700 + utm_zone

    # Create transformers
    crs_wgs84 = CRS.from_epsg(4326)  # WGS84
    crs_utm = CRS.from_epsg(epsg_code)  # UTM

    transformer = Transformer.from_crs(crs_wgs84, crs_utm, always_xy=True)

    # Transform coordinates
    x, y = transformer.transform(df[lon_col].values, df[lat_col].values)

    df["x"] = x
    df["y"] = y

    crs_info = {
        "epsg": epsg_code,
        "utm_zone": utm_zone,
        "hemisphere": hemisphere,
        "crs": str(crs_utm),
    }

    return df, crs_info


def make_grid(
    x: np.ndarray, y: np.ndarray, resolution: float = 100.0, padding: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a regular grid covering the data extent.

    Parameters
    ----------
    x : np.ndarray
        X coordinates (meters)
    y : np.ndarray
        Y coordinates (meters)
    resolution : float
        Grid resolution in meters
    padding : float
        Padding as fraction of extent (0.1 = 10% padding)

    Returns
    -------
    tuple
        (xi, yi) meshgrid arrays
    """
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    x_range = x_max - x_min
    y_range = y_max - y_min

    x_pad = x_range * padding
    y_pad = y_range * padding

    xi = np.arange(x_min - x_pad, x_max + x_pad + resolution, resolution)
    yi = np.arange(y_min - y_pad, y_max + y_pad + resolution, resolution)

    xi, yi = np.meshgrid(xi, yi)

    return xi, yi


def idw_interpolation(
    x: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    xi: np.ndarray,
    yi: np.ndarray,
    power: float = 2.0,
    max_distance: Optional[float] = None,
) -> np.ndarray:
    """Inverse Distance Weighting (IDW) interpolation.

    Parameters
    ----------
    x : np.ndarray
        Known point X coordinates
    y : np.ndarray
        Known point Y coordinates
    v : np.ndarray
        Known point values
    xi : np.ndarray
        Grid X coordinates (2D meshgrid)
    yi : np.ndarray
        Grid Y coordinates (2D meshgrid)
    power : float
        Power parameter for IDW (higher = more local influence)
    max_distance : float, optional
        Maximum distance for interpolation (points beyond this get NaN)

    Returns
    -------
    np.ndarray
        Interpolated values on grid (same shape as xi, yi)
    """
    # Flatten grid
    xi_flat = xi.flatten()
    yi_flat = yi.flatten()

    # Stack known points
    known_points = np.column_stack([x, y])

    # Calculate distances from each grid point to all known points
    grid_points = np.column_stack([xi_flat, yi_flat])
    distances = cdist(grid_points, known_points)

    # Apply max_distance if specified
    if max_distance is not None:
        distances[distances > max_distance] = np.inf

    # Avoid division by zero (points exactly at known locations)
    distances[distances < 1e-10] = 1e-10

    # Calculate weights
    weights = 1.0 / (distances ** power)

    # Handle points with no valid neighbors
    valid_mask = np.isfinite(weights).any(axis=1)
    zi_flat = np.full(len(xi_flat), np.nan)

    # Interpolate
    for i in range(len(xi_flat)):
        if valid_mask[i]:
            w = weights[i]
            w_sum = w.sum()
            if w_sum > 0:
                zi_flat[i] = np.sum(w * v) / w_sum

    # Reshape to grid
    zi = zi_flat.reshape(xi.shape)

    return zi
