"""The raw-tile side of the litterbox tiles page.

A provider that feeds the main Tiles page from LLC4320_RAW/CHUNKS at every
clustered date, plus bathymetry, cluster colours and mixed-layer depth.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from gcmflow_viz.data import s3source
from gcmflow_viz.data.s3source import S3Provider

#: Page name -> (chunk folder, rect tile index, (lon0, lon1, lat0, lat1)).
#: Bounds are from the transfer configs in the preprocessing repo.
TILES = {
    "Kerguelen (tile 151)":
        ("kerguelen_tile151", 151, (67.1, 82.0, -57.0, -48.4)),
    "Pacific-Antarctic Ridge (tile 160)":
        ("pacific_antarctic_ridge_tile160", 160, (-158.0, -143.0, -57.0, -48.4)),
    "Greenland (tile 407)":
        ("greenland_tile407", 407, (-52.9, -38.0, 57.0, 63.8)),
}
CHUNK_OF = {idx: chunk for chunk, idx, _ in TILES.values()}

NOT_FRONT, UNCLUSTERED = -99, -2
MLD_DELTA_SIGMA0 = 0.03        # kg/m3 above the 10 m density

def _surface_mask(grid):
    """The grid with its land mask (hFacC) as the surface level only.

    dbof masks land with the surface level. Taken from a mask that still
    has depth, it leaves a stray 'k' label that breaks fields without
    their own, such as W ("dimension 'k' already exists as a scalar").
    """
    if "hFacC" not in grid:
        return grid
    mask = grid["hFacC"]
    if "k" in mask.dims:
        mask = mask.isel(k=0)
    return grid.assign(hFacC=mask.drop_vars("k", errors="ignore"))


def _horizontal_only(grid):
    """The grid without xgcm's vertical-axis attrs.

    These tiles' grid.zarr carries extra vertical variables (drC, PHrefF,
    ...), which leave xgcm a staggered Z axis with no centre and it refuses
    to build. The tile code only uses X and Y.
    """
    fixed = {}
    for name, coord in grid.coords.items():
        if coord.attrs.get("axis") == "Z":
            fixed[name] = coord.copy()
            fixed[name].attrs = {k: v for k, v in coord.attrs.items()
                                 if k not in ("axis", "c_grid_axis_shift")}
    return _surface_mask(grid.assign_coords(fixed) if fixed else grid)


def _patch_chunk_reader():
    """Fix the grid, and keep the last two dates read (~0.5 GB each) so
    density and the colour fields of one date share a single read."""
    if getattr(s3source._chunk_stores, "litterbox", False):
        return
    read = s3source._chunk_stores

    @lru_cache(maxsize=2)
    def chunk_stores(chunk, date):
        ds, grid = read(chunk, date)
        return ds, _horizontal_only(grid)

    chunk_stores.litterbox = True
    s3source._chunk_stores = chunk_stores


_patch_chunk_reader()


def dates() -> list[str]:
    """Every clustered snapshot, as '2012-05-16T06_00_00', sorted."""
    from litterbox import data
    return [data.provider_date(k)
            for k in sorted(data.load()["date"].unique())]


@lru_cache(maxsize=6)
def _chunk_tile(chunk: str, date: str, prop: str):
    return s3source._generate_tile(date, 0, prop, chunk=chunk)


class ChunkTiles(S3Provider):
    """S3 provider whose 3-D tiles come from the raw chunks, on all dates."""

    def __init__(self):
        super().__init__(pipeline="SURF")

    def dates(self):
        return dates()

    def dates_3d(self):
        return dates()

    def dates_with_fronts(self, candidates=None):
        return list(candidates) if candidates is not None else dates()

    def tile(self, date, tile_idx, prop, region=None):
        return _chunk_tile(CHUNK_OF[int(tile_idx)], date, prop)


# -- bathymetry -------------------------------------------------------------

@lru_cache(maxsize=3)
def depth(chunk: str, tile_idx: int) -> np.ndarray:
    """Seabed depth (m, positive) over the tile, on the rect frame."""
    import xarray as xr
    from gcmflow_viz import config
    from gcmflow_viz.pages.tiles.pipeline import remap_to_rect

    fs, _ = s3source._filesystems()
    store = (f"{config.S3_BUCKET}/{config.CHUNK_FOLDER}/{chunk}/"
             f"{config.CHUNK_GRID_STORE}")
    raw = np.squeeze(xr.open_zarr(fs.get_mapper(store))["Depth"].values)
    return remap_to_rect(raw, _lookup(tile_idx))


@lru_cache(maxsize=8)
def _lookup(tile_idx: int):
    """Face-local to rect index maps for a tile."""
    from dbof.tiles import tile_utils as T
    from gcmflow_viz import config
    from gcmflow_viz.data.tile_lookup import build_tile_lookup

    tj, ti = divmod(int(tile_idx), config.N_TILE_I)
    i0, j0 = ti * config.TILE_SIZE, tj * config.TILE_SIZE
    return build_tile_lookup(i0, j0, int(T.rect_ij_to_tile(i0, j0).face_idx))


def mean_ssh(chunk: str, tile_idx: int) -> np.ndarray:
    """Sea surface height (m) averaged over every clustered date.

    Reads only Eta from each date's store. Slow once, then cached on disk.
    Land is NaN.
    """
    import xarray as xr
    from gcmflow_viz import config
    from gcmflow_viz.data import cache
    from gcmflow_viz.pages.tiles.pipeline import remap_to_rect

    def build():
        fs, _ = s3source._filesystems()
        base = f"{config.S3_BUCKET}/{config.CHUNK_FOLDER}/{chunk}"
        total, n = None, 0
        for date in dates():
            stamp = config.date_to_tile_stamp(date)
            try:
                eta = xr.open_zarr(fs.get_mapper(f"{base}/{stamp}.zarr"))["Eta"]
            except Exception:                               # noqa: BLE001
                continue                    # that date was not transferred
            values = np.squeeze(eta.values).astype(float)
            total = values if total is None else total + values
            n += 1
        if not n:
            raise FileNotFoundError(f"no date stores found for {chunk}")
        return total / n

    key = cache.make_key("litterbox-mean-ssh-v1", chunk)
    ssh = remap_to_rect(np.asarray(cache.array(key, build)), _lookup(tile_idx))
    return np.where(depth(chunk, tile_idx) > 0, ssh, np.nan)


#: Drop the Park and Durand (2019) file here: https://doi.org/10.17882/59800
ACC_FRONTS_HINT = "data/*front*.nc"


def acc_fronts() -> dict:
    """Published ACC front positions, as {name: (lon 0..360, lat)}.

    Reads the first NetCDF in the repo's data/ folder with 'front' in its
    name, pairing each Lat* variable with its Lon* partner.

    Raises:
        FileNotFoundError: no such file, or no Lat/Lon pairs in it.
    """
    from pathlib import Path
    import xarray as xr

    folder = Path(__file__).resolve().parents[1] / "data"
    found = sorted(p for p in folder.glob("*.nc") if "front" in p.name.lower())
    if not found:
        raise FileNotFoundError(
            f"no front file: put the Park and Durand NetCDF in {folder} "
            "with 'front' in its name (https://doi.org/10.17882/59800)")
    ds = xr.open_dataset(found[0])
    names = {v.lower(): v for v in ds.variables}
    out = {}
    for low, var in names.items():
        if low.startswith("lat") and "lon" + low[3:] in names:
            lon = np.asarray(ds[names["lon" + low[3:]]].values, float).ravel()
            lat = np.asarray(ds[var].values, float).ravel()
            if lon.size == lat.size and lon.size > 1:
                out[var[3:].strip("_") or "front"] = (lon % 360.0, lat)
    if not out:
        raise FileNotFoundError(
            f"{found[0].name} has no Lat*/Lon* pairs; its variables are "
            f"{sorted(ds.variables)}")
    return out


def clip_line(lon, lat, xs, ys) -> list[np.ndarray]:
    """The pieces of a (lon, lat) line that lie inside the tile."""
    inside = ((lon >= xs[0]) & (lon <= xs[-1])
              & (lat >= ys[0]) & (lat <= ys[-1]))
    pieces, start = [], None
    for n, ok in enumerate(np.append(inside, False)):
        if ok and start is None:
            start = n
        elif not ok and start is not None:
            if n - start > 1:
                pieces.append(np.column_stack([lon[start:n], lat[start:n]]))
            start = None
    return pieces


def contour_paths(z: np.ndarray, levels, xs, ys) -> list[np.ndarray]:
    """Contours of z as (lon, lat) line segments.

    Args:
        z: (J, I) field on the tile.
        levels: contour values.
        xs, ys: longitude of each column and latitude of each row.
    """
    import contourpy
    gen = contourpy.contour_generator(z=np.ma.masked_invalid(z))
    cols, rows = np.arange(len(xs)), np.arange(len(ys))
    out = []
    for level in levels:
        for seg in gen.lines(float(level)):
            if len(seg) > 8:
                out.append(np.column_stack([np.interp(seg[:, 0], cols, xs),
                                            np.interp(seg[:, 1], rows, ys)]))
    return out


# -- fronts and clusters ----------------------------------------------------

def cluster_lut(date: str, size: int) -> np.ndarray:
    """Cluster id for each label value below `size`; UNCLUSTERED if none."""
    from gcmflow_viz import config
    from gcmflow_viz.data import clusters

    lut = np.full(size, UNCLUSTERED, dtype=np.int16)
    rows = clusters._load()[1].get(config.date_to_prefix(date))
    if rows is not None:
        lab = rows["label"].to_numpy()
        ok = lab < size
        lut[lab[ok]] = rows["cluster"].to_numpy()[ok]
    return lut


def cluster_rgba(labels: np.ndarray, lut: np.ndarray, skip: int = 0):
    """(J, I, 4) image with each front pixel in its cluster's colour.

    Unclustered fronts are gray. The front labelled `skip` is left clear,
    so the page's own highlight of the selected front shows through.
    """
    from matplotlib.colors import to_rgba
    from litterbox import colors

    try:                              # one pixel thicker, for display only
        from scipy.ndimage import maximum_filter
        labels = maximum_filter(labels, size=3)
    except ImportError:
        pass
    cluster = lut[labels]
    cluster[labels == 0] = NOT_FRONT
    if skip:
        cluster[labels == skip] = NOT_FRONT
    out = np.zeros(labels.shape + (4,), dtype=float)
    for c in np.unique(cluster):
        if c != NOT_FRONT:
            out[cluster == c] = to_rgba(colors.color(c), 1.0)
    return out


def nearest_label(labels: np.ndarray, j: int, i: int, radius: int = 6) -> int:
    """The front label closest to pixel (j, i), or 0 if none within radius."""
    j0, i0 = max(j - radius, 0), max(i - radius, 0)
    win = labels[j0:j + radius + 1, i0:i + radius + 1]
    jj, ii = np.nonzero(win)
    if jj.size == 0:
        return 0
    best = np.argmin((jj + j0 - j) ** 2 + (ii + i0 - i) ** 2)
    return int(win[jj[best], ii[best]])


# -- mixed layer ------------------------------------------------------------

def mld_stats(provider, tile_idx: int, date: str) -> np.ndarray:
    """Tile mixed-layer depth (m, positive): mean, 10th and 90th percentile.

    Uses the 0.03 kg/m3 threshold, as dbof and the curtains do.
    Cached on disk, so each date is read from S3 once.
    """
    from gcmflow_viz.analysis.mld import mixed_layer_depth_field
    from gcmflow_viz.data import cache
    from gcmflow_viz.pages.tiles import pipeline as TP

    def build():
        ds = provider.tile(date, tile_idx, "density")
        var = ds.attrs.get("tile_var_name") or TP._sole_3d(ds)
        z, _ = mixed_layer_depth_field(TP.field_values(ds, var),
                                       np.asarray(ds["Z"].values),
                                       delta_sigma0=MLD_DELTA_SIGMA0)
        d = -z[np.isfinite(z)]
        if d.size == 0:
            return np.full(3, np.nan)
        return np.array([d.mean(), *np.percentile(d, [10, 90])])

    key = cache.make_key("litterbox-tile-mld-v2", MLD_DELTA_SIGMA0, CHUNK_OF[int(tile_idx)], date)
    return np.asarray(cache.array(key, build))
