"""The clustered-front table, straight from the cluster parquet. No S3 needed."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from gcmflow_viz.data import clusters

COLUMNS = ["date", "label", "cluster", "centroid_lat", "centroid_lon"]


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    """One row per clustered front, with `time` and `doy` (day of year) added."""
    df = clusters._open().read(columns=COLUMNS).to_pandas()
    df["date"] = df["date"].astype(str)
    stamps = {d: pd.to_datetime(d, format="%Y%m%d_%H%M%S")
              for d in df["date"].unique()}
    df["time"] = df["date"].map(stamps)
    df["doy"] = df["time"].dt.dayofyear.astype(np.int16)
    df["cluster"] = df["cluster"].astype(np.int16)
    return df


def times(df: pd.DataFrame) -> list:
    """Every snapshot time in the table, sorted."""
    return sorted(df["time"].unique())


def in_box(df: pd.DataFrame, box) -> pd.DataFrame:
    """Fronts whose centroid is inside box = (lon0, lon1, lat0, lat1), or all."""
    if box is None:
        return df
    lon0, lon1, lat0, lat1 = box
    lon, lat = df["centroid_lon"].to_numpy(), df["centroid_lat"].to_numpy()
    return df[(lon >= lon0) & (lon <= lon1) & (lat >= lat0) & (lat <= lat1)]


def of_cluster(df: pd.DataFrame, choice) -> pd.DataFrame:
    """Rows of one cluster, or all rows for 'all'."""
    return df if choice in (None, "all") else df[df["cluster"] == int(choice)]


def counts(df: pd.DataFrame, all_times) -> pd.DataFrame:
    """Number of fronts: rows are clusters, columns are every snapshot time."""
    table = pd.crosstab(df["cluster"], df["time"])
    return table.reindex(columns=all_times, fill_value=0)


#: Properties offered first: the ones on the Front Groups figure.
MAIN_PROPERTIES = ["flow_type", "turner_angle_mean", "length_km", "gradb2_mean",
                   "frontogenesis_tendency_mean", "divergence_mean"]
_NOT_PROPERTIES = {"label", "y0", "y1", "x0", "x1", "body", "cluster",
                   "top_vote_cluster", "open_ocean", "emb_0", "emb_1", "emb_2"}
#: Plotted as log10, as in the clustering.
LOG_PROPERTIES = ("length_km", "npix")


@lru_cache(maxsize=1)
def properties() -> list[str]:
    """Numeric columns of the parquet, the Front Groups ones first."""
    import pyarrow as pa
    schema = clusters._open().schema_arrow
    numeric = [f.name for f in schema
               if (pa.types.is_floating(f.type) or pa.types.is_integer(f.type))
               and f.name not in _NOT_PROPERTIES]
    main = [p for p in MAIN_PROPERTIES if p in numeric]
    return main + [p for p in numeric if p not in main]


@lru_cache(maxsize=6)
def column(name: str) -> np.ndarray:
    """One property for every front, in the same row order as load()."""
    return clusters._open().read(columns=[name]).column(0).to_numpy()


def property_values(name: str, rows: pd.DataFrame):
    """(values, axis label) of a property for the fronts in `rows`.

    Squared gradients and lengths are shown as log10.
    """
    values = column(name)[rows.index.to_numpy()].astype(float)
    if name in LOG_PROPERTIES or (name.startswith("grad") and "2_" in name):
        with np.errstate(invalid="ignore", divide="ignore"):
            values = np.log10(values)
        values[~np.isfinite(values)] = np.nan
        return values, f"log10({name})"
    return values, name


def provider_date(key: str) -> str:
    """'20120516_060000' -> '2012-05-16T06_00_00' (the tool's date format)."""
    return (f"{key[:4]}-{key[4:6]}-{key[6:8]}"
            f"T{key[9:11]}_{key[11:13]}_{key[13:15]}")
