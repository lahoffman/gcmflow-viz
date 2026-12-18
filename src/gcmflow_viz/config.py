"""Configuration for the front visualisation web pages.

Everything environment- or deployment-specific lives here so the page
modules stay free of paths and magic numbers.

Environment variables
---------------------
GCMFLOW_DATA : {'synthetic', 's3'}
    Which data provider the pages use.  Defaults to ``'synthetic'`` so the
    app runs with no data at all.  Set to ``'s3'`` once the real stores are
    wired up (see :mod:`gcmflow_viz.data.sources`).
GCMFLOW_S3_ROOT : str
    Root of the global products, e.g. ``s3://dbof/globals_for_cutouts/v2_2_01``.
GCMFLOW_TILE_DIR : str
    Directory holding the pre-generated 3-D tile NetCDFs.
GCMFLOW_CACHE : str
    Directory for the on-disk statistics cache.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------
#: Timestamps offered on the surface page.  The real build has 100; the
#: synthetic provider ships a handful so the selector is exercised.
DATES: list[str] = [
    "2012-02-29T18_00_00",
    "2012-05-16T06_00_00",
    "2012-09-18T11_00_00",
    "2012-11-09T12_00_00",
]

#: The timestamps with full 3-D raw data.  Everything depth-resolved -- the
#: Depth page, Tiles, Evolution, and the depth mode of Bivariate -- is
#: limited to these.  Same four: the V5 build covers exactly these dates.
DATES_3D: list[str] = list(DATES)

DEFAULT_DATE: str = DATES[0]


# --------------------------------------------------------------------------
# Which pages are served
# --------------------------------------------------------------------------
#: Routes ``serve.py`` publishes.  Dropping a name hides the page without
#: touching its module -- the Depth page and the Bivariate depth mode are
#: complete and tested, just not offered for now.  Put "depth" back here
#: (and "Depth" in BIVARIATE_MODES) to bring them back.
ENABLED_PAGES: tuple[str, ...] = (
    "surface",
    "depth",
    "bivariate",
    "tiles",
    "evolution",
)

#: Modes the Bivariate page offers.  ``("Surface", "Depth")`` for both.
BIVARIATE_MODES: tuple[str, ...] = ("Surface",)


# --------------------------------------------------------------------------
# Depth levels
# --------------------------------------------------------------------------
#: Maps the page's label onto the suffix the channel already carries.  The
#: suffixes are not invented here -- they are
#: ``dbof.global_dataset_creation.subset_definitions.DEFAULT_DEPTH_SUFFIXES``.
DEPTH_LEVELS: dict[str, str] = {
    "Surface": "sfc",
    "25 m": "z25m",
    "Mixed layer depth": "mld",
    "Mean over mixed layer": "mld_mean",
}

DEFAULT_DEPTH_LEVEL = "Surface"


# --------------------------------------------------------------------------
# Per-front statistics
# --------------------------------------------------------------------------
#: Colocation column suffixes the front-properties panels can plot.
#:
#: ``run_v5_100_timesteps.yaml`` sets ``percentiles: [25, 75, 90]``, so p95
#: does NOT exist -- p90 does, and median is p50.  The selector is built
#: from the columns actually present, so adding 95 to the config and
#: re-running step 4 makes it appear with no code change.
FRONT_STATS: tuple[str, ...] = ("mean", "median", "p25", "p75", "p90")

DEFAULT_FRONT_STAT = "median"


def date_to_prefix(date: str) -> str:
    """``'2012-05-16T06_00_00'`` -> ``'20120516_060000'`` (store directory)."""
    d, t = date.split("T")
    return f"{d.replace('-', '')}_{t.replace('_', '')}"


def date_to_tile_stamp(date: str) -> str:
    """``'2012-05-16T06_00_00'`` -> ``'20120516T06'`` (tile filename stamp)."""
    d, t = date.split("T")
    return f"{d.replace('-', '')}T{t.split('_')[0]}"


# --------------------------------------------------------------------------
# The LLC4320 rectangular grid
# --------------------------------------------------------------------------
RECT_H = 12960          # 3 * 4320
RECT_W = 17280          # 4 * 4320
TILE_SIZE = 720
N_TILE_I = RECT_W // TILE_SIZE      # 24
N_TILE_J = RECT_H // TILE_SIZE      # 18


# --------------------------------------------------------------------------
# Display pyramid
# --------------------------------------------------------------------------
#: Regular lat/lon raster widths, coarsest first.  The map picks the finest
#: level whose cells are still smaller than a screen pixel at current zoom.
PYRAMID_WIDTHS: tuple[int, ...] = (1440, 2880, 5760, 11520)

#: Latitude range covered by the display pyramid.  LLC4320 stops short of
#: the poles; anything outside this is empty in every level.
PYRAMID_LAT_RANGE: tuple[float, float] = (-80.0, 80.0)


# --------------------------------------------------------------------------
# Provider selection
# --------------------------------------------------------------------------
DATA_MODE = os.environ.get("GCMFLOW_DATA", "synthetic").lower()

S3_ROOT = os.environ.get(
    "GCMFLOW_S3_ROOT", "s3://dbof/globals_for_cutouts/v2_2_03"
)

#: S3 layout, matching GlobalZarrDatasetReader's
#: {bucket}/{folder}/{run_id}/{date_prefix}/{dataset_name}.
def _default_endpoint() -> str:
    """The endpoint the preprocessing repo already uses."""
    try:
        from dbof.global_dataset_creation.data_sources import LLC_DEPTH_SOURCE
        return LLC_DEPTH_SOURCE["s3_endpoint"]
    except Exception:
        return "https://s3-west.nrp-nautilus.io"


S3_ENDPOINT = os.environ.get("GCMFLOW_S3_ENDPOINT") or _default_endpoint()
S3_BUCKET = os.environ.get("GCMFLOW_S3_BUCKET", "dbof")

#: Surface fields: the 100-date run,
#: ``s3://dbof/globals_for_cutouts/v2_2_03/{date}/{subset}.zarr``.
SURFACE_FOLDER = os.environ.get("GCMFLOW_SURFACE_FOLDER",
                                "globals_for_cutouts")
SURFACE_RUN_ID = os.environ.get("GCMFLOW_SURFACE_RUN_ID", "v2_2_03")

# The depth fields are built by run_v5_depth.yaml into their own prefix, so
# they cannot collide with the surface globals -- different channel names
# (depth channels carry a suffix), different store, different folder.
DEPTH_FOLDER = os.environ.get("GCMFLOW_DEPTH_FOLDER",
                              "globals_for_chunks_depth")
DEPTH_RUN_ID = os.environ.get("GCMFLOW_DEPTH_RUN_ID", "V5")

#: The 2-D (rect) grid, read by GlobalGridZarrReader -- XC/YC and hFacC for
#: the whole 12960 x 17280 grid.  Distinct from the per-face grid.zarr in
#: LLC4320_RAW/{SURFACE,DEPTH}, which is what tile_utils reads.
GRID_FOLDER = os.environ.get("GCMFLOW_GRID_FOLDER", "LLC4320_GRID_2D")
GRID_STORE = os.environ.get("GCMFLOW_GRID_STORE", "llc4320_grid.zarr")

#: Pre-generated 3-D tiles, one zarr per (date, region, field):
#: ``s3://{bucket}/{TILE_STORE_FOLDER}/{date_prefix}/{region}/{field}.zarr``.
#: Generating a tile is ~15 s, so the page reads these when they exist.
TILE_STORE_FOLDER = os.environ.get("GCMFLOW_TILE_STORE", "tiles")

#: Whether a tile generated on demand is written back to the store.  With
#: this on, the store fills in as the page is used and the batch builder is
#: a warm-up rather than a prerequisite.
TILE_STORE_WRITE_BACK = (
    os.environ.get("GCMFLOW_TILE_WRITE_BACK", "1") != "0")

#: Fields the batch builder does by default -- the ones the demo needs,
#: not all of TILE_FIELDS_3D.  density is always included: the 3-D geometry
#: is built from it whatever field is being coloured.
TILE_STORE_DEFAULT_FIELDS: tuple[str, ...] = (
    "density", "Ri", "N2", "relative_vorticity", "gradb2", "turner_angle",
)

#: Front products: one fronts.zarr per front-finding build, at
#: ``{folder}/{run_id}/Fronts/{FRONTS_BUILD}/{pipeline}/fronts.zarr``.
FRONTS_SUBFOLDER = os.environ.get("GCMFLOW_FRONTS_SUBFOLDER", "Fronts")
FRONTS_BUILD = os.environ.get("GCMFLOW_FRONTS_BUILD", "V5")

#: Surface: the 100-date build, beside the fields it was found on.
SURFACE_FRONTS_FOLDER = os.environ.get(
    "GCMFLOW_SURFACE_FRONTS_FOLDER", SURFACE_FOLDER)
SURFACE_FRONTS_RUN_ID = os.environ.get(
    "GCMFLOW_SURFACE_FRONTS_RUN_ID", SURFACE_RUN_ID)

#: Depth: the four 3-D dates, beside the depth fields.
DEPTH_FRONTS_FOLDER = os.environ.get(
    "GCMFLOW_DEPTH_FRONTS_FOLDER", DEPTH_FOLDER)
DEPTH_FRONTS_RUN_ID = os.environ.get(
    "GCMFLOW_DEPTH_FRONTS_RUN_ID", DEPTH_RUN_ID)

def _default_clusters() -> str:
    """Newest parquet in the repo's data/ folder, or '' if there is none."""
    data = Path(__file__).resolve().parents[2] / "data"
    found = sorted(data.glob("*.parquet"), key=lambda f: f.stat().st_mtime)
    return str(found[-1]) if found else ""


#: Cluster labels per front: the parquet a clustering run exports (local
#: path or s3:// URL). Defaults to the newest parquet in data/; empty turns
#: clusters off.
CLUSTERS_PATH = os.environ.get("GCMFLOW_CLUSTERS") or _default_clusters()

#: Evolution: global fronts on the chunk timesteps.
CHUNK_FRONTS_FOLDER = os.environ.get(
    "GCMFLOW_CHUNK_FRONTS_FOLDER", "globals_for_chunks")
CHUNK_FRONTS_RUN_ID = os.environ.get(
    "GCMFLOW_CHUNK_FRONTS_RUN_ID", "V5")

#: Raw 3-D and chunk stores, for tile generation.
RAW_DEPTH_FOLDER = os.environ.get("GCMFLOW_RAW_DEPTH_FOLDER",
                                  "LLC4320_RAW/DEPTH")
CHUNK_FOLDER = os.environ.get("GCMFLOW_CHUNK_FOLDER",
                              "LLC4320_RAW/CHUNKS")

#: Per-chunk grid store, written once by the transfer alongside the
#: timestep stores.  Carries the chunk's own XC/YC, so its location is
#: read rather than configured.
CHUNK_GRID_STORE = "grid.zarr"

TILE_DIR = Path(os.environ.get("GCMFLOW_TILE_DIR", "./tiles")).expanduser()

CACHE_DIR = Path(
    os.environ.get("GCMFLOW_CACHE", "~/.cache/gcmflow-viz")
).expanduser()

#: Disk budget for everything under CACHE_DIR -- cached coordinate planes,
#: pyramid levels, and statistics.  Least-recently-used files are evicted
#: once the total goes over.  XC and YC alone are 0.9 GB each.
CACHE_CAP_BYTES = int(float(os.environ.get("GCMFLOW_CACHE_GB", "10")) * 2**30)


# --------------------------------------------------------------------------
# Synthetic-world size
# --------------------------------------------------------------------------
#: Grid used in synthetic mode.  Deliberately far smaller than the real
#: rect grid so the prototype is fast, and deliberately *irregular* in
#: latitude so the pyramid and selection code paths are genuinely exercised.
SYNTH_SHAPE: tuple[int, int] = (540, 720)

#: Tile size in synthetic mode.  The real one is 720; a 3-D synthetic tile
#: at that width would be ~170 MB per field.
SYNTH_TILE_SIZE: int = 180

#: Depth levels in a synthetic 3-D tile.
SYNTH_NZ: int = 40


# --------------------------------------------------------------------------
# Fields
# --------------------------------------------------------------------------
#: Fields the pages know how to normalise into the (zeta/f, sigma/|f|) plane.
#: Resolved against whatever the store actually calls them at start-up --
#: see ``sources.resolve_channels``.
#: Root names, not channel names.
#:
#: The depth suffix is applied afterwards, by the page's ``resolve`` --
#: which checks the store, so a role lands on the selected level when that
#: level exists and on the bare channel when it does not.  Listing
#: ``relative_vorticity_sfc`` here instead was doubly wrong: it made the
#: role resolve to a channel that then had a *second* suffix appended, and
#: it found nothing at all in a store built with, say, only ``_mld``.
KINEMATIC_ROLES = {
    "vorticity": ("relative_vorticity",),
    "strain": ("strain_mag",),
    "coriolis": ("coriolis_f",),
}

#: 3-D tile fields offered on page 2.
#:
#: ``TileProperty`` carries no dimensionality flag, so this cannot be
#: derived from the registry -- the 2-D channels (``mixed_layer_depth``,
#: ``Eta``, ``oceTAUX``, ...) are only rejected at load time, by which
#: point the user has already picked one.  Hence an explicit list.
#:
#: ``test_tile_field_list_matches_the_registry`` asserts every name here
#: still exists in ``TILE_PROPERTIES``.  It cannot assert they are all
#: 3-D -- confirm that against a real tile at Milestone 0 and prune
#: anything that turns out to be surface-only.
TILE_FIELDS_3D: tuple[str, ...] = (
    # stratification and shear
    "Ri", "N2", "vertical_shear", "Fr", "Ro", "Bu", "R_ib",
    # kinematics
    "relative_vorticity", "rossby_number",
    "strain_mag", "strain_n", "strain_s", "divergence", "okubo_weiss",
    # frontogenesis -- the total only.  The geostrophic and ageostrophic
    # parts are surface-only quantities (they need the SSH-derived
    # geostrophic velocity), so they have no meaning on a depth-resolved
    # tile and are not offered here.
    "frontogenesis_tendency",
    # potential vorticity
    "ertel_pv", "ertel_pv_vertical", "ertel_pv_tilt",
    # tracers and derived scalars.  KE is left out: it is built from the
    # mixed-layer depth, so it exists at one level only and has nothing to
    # section through.
    "density", "buoyancy", "turner_angle", "Theta", "Salt",
    "gradb2", "gradrho2", "gradtheta2", "gradsalt2",
    # velocity and buoyancy fluxes.  ug / vg are surface-only for the same
    # reason as the frontogenesis split, so they are left out too.
    "U", "V", "W", "uB", "vB", "wB",
)

#: Surface-only properties a chunk store can produce.
#:
#: These were always in ``dbof.tiles.field_registry`` -- the app simply
#: never offered them, because the only field list it had was the
#: depth-resolved one.  They have no ``Z`` axis, so they can colour a plan
#: view and nothing else: no curtain, no profile, no isopycnal.  Kept in
#: their own list so that limit is structural rather than remembered.
CHUNK_SURFACE_FIELDS: tuple[str, ...] = (
    # surface_wind
    "oceTAUX", "oceTAUY", "wind_stress_curl",
    "ekman_pumping", "u_ekman", "v_ekman", "oceQnet",
    # depth-integrated or mixed-layer quantities: a single number per
    # column, so they are surface-only for the same reason the wind is --
    # there is no profile to section, however much depth went into them.
    "mixed_layer_depth", "ml_heat_content", "KE",
)


def is_surface_only(field: str) -> bool:
    """True for fields that exist at the surface alone."""
    return field in CHUNK_SURFACE_FIELDS


#: Field used for the 3-D geometry.  Always density.
TILE_GEOMETRY_FIELD = "density"


# --------------------------------------------------------------------------
# The preprocessing repo
# --------------------------------------------------------------------------
def ensure_dbof() -> None:
    """Check that ``dbof`` (llc4320-native-grid-preprocessing) is importable."""
    import importlib.util
    import sys

    if importlib.util.find_spec("dbof") is None:
        raise ModuleNotFoundError(
            "`dbof` is not importable from this interpreter:\n"
            f"    {sys.executable}\n"
            "Activate the environment gcmflow-viz is installed in, or "
            "`pip install -e` llc4320-native-grid-preprocessing.")


# --------------------------------------------------------------------------
# Sea ice
# --------------------------------------------------------------------------
#: Cells under sea ice carry values that are not comparable with the open
#: ocean -- gradients under the ice pack are large enough to set the colour
#: limits for the whole map and swamp everything else.  They are dropped
#: from both the display and the statistics.
ICE_CHANNEL = "SIarea"

#: Ice concentration above which a cell counts as ice-covered.  0.15 is the
#: usual sea-ice-extent convention.
ICE_THRESHOLD = float(os.environ.get("GCMFLOW_ICE_THRESHOLD", "0.15"))

#: Channels that describe the ice itself, and so are never ice-masked.
ICE_EXEMPT: frozenset[str] = frozenset({ICE_CHANNEL, "__land__"})


# --------------------------------------------------------------------------
# Evolution
# --------------------------------------------------------------------------
#: Named chunks: one spatial box, saved at many consecutive timesteps.
#: A chunk is the same size as a tile (720 x 720) but comes from
#: ``s3://dbof/LLC4320_RAW/CHUNKS/{chunk}/YYYYMMDD_HHMMSS.zarr`` rather
#: than from the full 3-D store.
#:
#: This is an **allow-list**, not a listing.  The chunks folder also holds
#: partial transfers -- amundsen, bellingshausen, ross, weddell each have
#: a couple of timesteps rather than a window -- and offering those on the
#: page just produces a movie that cannot be built.  Add a name here once
#: its transfer is complete.  An empty tuple means "offer whatever is on
#: S3", which is what the checks use.
EVOLUTION_CHUNKS: tuple[str, ...] = (
    "monterey_bay",
    "southern_ocean_scotia_sea",
)

#: Steps per chunk in synthetic mode.  With real data the window is
#: whatever the chunk folder holds -- run_chunks_monterey_bay.yaml has 17
#: timesteps, a daily sequence plus a 3-hourly day, not 24 hourly ones.
EVOLUTION_N_STEPS: int = 24

#: First timestamp of the synthetic evolution window.
EVOLUTION_START: str = "2012-05-16T00_00_00"

#: Per-front statistics drawn as separate, toggleable lines on the field
#: time series.
EVOLUTION_STAT_LINES: tuple[str, ...] = ("mean", "median", "p25", "p75", "p90")

DEFAULT_EVOLUTION_STAT_LINES: tuple[str, ...] = ("median", "p90")

#: Fixed camera for the 3-D frame.  The scene must not be rotatable during
#: playback -- a moving camera and moving data are impossible to read
#: together -- so every frame is rendered from this azimuth/elevation.
EVOLUTION_CAMERA = {"azimuth": 45.0, "elevation": 28.0, "zoom": 1.05}
