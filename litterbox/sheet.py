"""Front sheet: one front, every property, in one figure to save.

The page is the litterbox Tiles page down to the plan view (tile, date,
front, and the transect and profile points picked on the plan view). Below
that it draws one figure: a row per property, and in each row the plan
view, the curtain along the front's main axis, and the cross-front
transect.
"""

from __future__ import annotations

import asyncio
import traceback

import numpy as np
import panel as pn
import scipy.ndimage as ndi
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm

from gcmflow_viz.figures import curtains, field_styles
from gcmflow_viz.pages.tiles import panels as F
from gcmflow_viz.pages.tiles import pipeline

from litterbox import sheet_figures, tiledata, tiles

RHO0, CP, OMEGA = 1027.5, 3985.0, 7.2921e-5
#: Level dimension -> the coordinate that holds its depths.
DEPTH_OF = {"k": "Z", "k_l": "Zl", "k_u": "Zu", "k_p1": "Zp1",
            "Z": "Z", "Zl": "Zl"}
#: (key, tile properties it needs, label if the tool has no style for it).
ROWS = (
    ("density", ("density",), "density σ₀ (kg m⁻³)"),
    ("Theta", ("Theta",), "temperature (°C)"),
    ("Salt", ("Salt",), "salinity"),
    ("gradb2", ("gradb2",), "|∇b|² (s⁻⁴)"),
    ("N2", ("N2",), "N² (s⁻²)"),
    ("rossby_number", ("rossby_number",), "Rossby number ζ/f"),
    ("ri_inv", ("gradb2", "N2"), "inverse Richardson number |∇b|²/(f²N²)"),
    ("ertel_pv", ("ertel_pv",), "Ertel PV (s⁻³)"),
    ("ertel_pv_vertical", ("ertel_pv_vertical",),
     "Ertel PV, vertical term (s⁻³)"),
    ("ertel_pv_tilt", ("ertel_pv_tilt",), "Ertel PV, horizontal term (s⁻³)"),
    ("frontogenesis_tendency", ("frontogenesis_tendency",),
     "frontogenesis function (s⁻⁵)"),
    ("W", ("W",), "w′ (m s⁻¹, snapshot)"),
    ("wT", ("W", "Theta"), "w′T′ heat flux (W m⁻², up positive, snapshot)"),
)
NAMES = {key: label for key, _, label in ROWS}
#: Colour scales after Siegelman (2020, JPO), figures 2 and 10: Ertel PV
#: and its terms on linear scales that put white at zero, and the inverse
#: Richardson number on a log scale from 1e-4 to 1.
PV_RANGE = {"ertel_pv": (-8e-9, 1e-9), "ertel_pv_vertical": (-8e-9, 1e-9),
            "ertel_pv_tilt": (-0.2e-10, 1e-10)}
RI_RANGE = (1e-4, 1.0)


def _depths(ds, var):
    """Depths (negative m) of a tile variable's levels, if the tile says."""
    for dim in ds[var].dims:
        name = DEPTH_OF.get(dim)
        if name and name in ds.variables and ds[name].size == ds[var].sizes[dim]:
            return np.asarray(ds[name].values, dtype=float)
    return None


def _on_levels(values, z_from, Z):
    """Move a (k, j, i) field onto the levels Z by linear interpolation."""
    if z_from is None:
        if len(values) >= len(Z):
            return values[:len(Z)]
        if len(values) == len(Z) - 1:                # between the levels
            z_from = (Z[1:] + Z[:-1]) / 2
        else:
            raise ValueError(f"{len(values)} levels, expected {len(Z)}")
    if len(z_from) >= len(Z) and np.allclose(z_from[:len(Z)], Z):
        return values[:len(Z)]
    d_from, d = -np.asarray(z_from), -np.asarray(Z)
    hi = np.clip(np.searchsorted(d_from, d), 1, len(d_from) - 1)
    w = np.clip((d - d_from[hi - 1]) / (d_from[hi] - d_from[hi - 1]), 0, 1)
    w = w[:, None, None]
    return values[hi - 1] * (1 - w) + values[hi] * w


def _along(field, path):
    """A (j, i) field along a path, nearest cell; NaN off the crop."""
    return ndi.map_coordinates(field, [path[:, 0], path[:, 1]], order=0,
                               mode="constant", cval=np.nan)


def _smooth(field, sigma=2.0):
    """Gaussian smoothing that ignores NaN."""
    ok = np.isfinite(field)
    top = ndi.gaussian_filter(np.where(ok, field, 0.0), sigma)
    weight = ndi.gaussian_filter(ok.astype(float), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight > 0.05, top / weight, np.nan)


class SheetPage(tiles.TilesPage):

    def __init__(self):
        super().__init__()
        self._crops = {}                 # (tile, date, front, property) -> crop
        self.w_sections.name = "Build the sheet"
        self.w_plandepth = pn.widgets.FloatInput(
            name="Plan view depth [m]", value=0.0, start=0.0, end=970.0,
            step=10.0, width=160)
        self.w_zmax = pn.widgets.IntSlider(
            name="Deepest depth shown [m]", start=100, end=1000, step=50,
            value=1000, width=240)
        self.w_rows = pn.widgets.CheckBoxGroup(
            name="Rows", inline=True, options={v: k for k, v in NAMES.items()},
            value=list(NAMES))
        self._sheet = pn.pane.PNG(sizing_mode="stretch_width")
        self._download = pn.widgets.FileDownload(
            label="Save the figure", button_type="default", width=220,
            disabled=True)

    # -- data ------------------------------------------------------------

    def _crop(self, prop, scene):
        """One tile property over the front's crop.

        Returns:
            (values (k, j, i), tile mean at each level, variable name).
        """
        s = self.state
        front = (s.region, s.date, scene.label)
        for old in [k for k in self._crops if k[:3] != front]:
            del self._crops[old]                    # another front: drop it
        key = (*front, prop)
        if key in self._crops:
            return self._crops[key]
        if prop == "density":
            # The scene's own density, so every row shares its geometry.
            full = scene.sigma0
            out = (full, np.nanmean(full, axis=(1, 2)), scene.field_name)
        else:
            ds = s.provider.tile(s.date, s.tile_index(), prop, s.region)
            var = ds.attrs.get("tile_var_name") or pipeline.sole_field(ds)
            if ds[var].ndim != 3:
                raise ValueError(f"{prop} has no depth axis")
            lookup = pipeline.tile_lookup(ds, synthetic=s.provider.synthetic)
            full = pipeline.remap_to_rect(pipeline.field_values(ds, var),
                                          lookup)
            full = _on_levels(full, _depths(ds, var), scene.Z)
            with np.errstate(invalid="ignore"):
                means = np.nanmean(full, axis=(1, 2))
            out = (np.asarray(full[:, scene.j_slice, scene.i_slice],
                              dtype=np.float32), means, var)
        self._crops[key] = out
        return out

    def _row(self, key, needs, scene):
        """Display values (k, j, i), colour map and label for one row."""
        got = {p: self._crop(p, scene) for p in needs}
        if key == "ri_inv":
            f = 2 * OMEGA * np.sin(np.deg2rad(scene.YC))
            n2 = got["N2"][0]
            with np.errstate(invalid="ignore", divide="ignore"):
                values = got["gradb2"][0] / (f[None] ** 2 * n2)
            values = np.where(n2 > 0, values, np.nan)
            return values, "Blues_r", NAMES[key], LogNorm(*RI_RANGE)
        if key == "W":
            w, w_mean, _ = got["W"]
            return w - w_mean[:, None, None], "RdBu_r", NAMES[key], "centre"
        if key == "wT":
            w, w_mean, _ = got["W"]
            t, t_mean, _ = got["Theta"]
            values = RHO0 * CP * ((w - w_mean[:, None, None])
                                  * (t - t_mean[:, None, None]))
            return values, "RdBu_r", NAMES[key], None
        raw, _, var = got[needs[0]]
        if key in PV_RANGE:
            low, high = PV_RANGE[key]
            return (np.asarray(raw, dtype=float), "RdBu_r", NAMES[key],
                    TwoSlopeNorm(vmin=low, vcenter=0.0, vmax=high))
        style = field_styles.get_style(var)
        values = field_styles.apply_transform(raw, style)
        label = style.title if style.title not in ("", var) else NAMES[key]
        if style.clim is not None:
            rule = tuple(style.clim)
        else:
            rule = "centre" if style.center is not None else None
        return values, field_styles.resolve_cmap(style.cmap), label, rule

    def _geometry(self, scene):
        """Paths, distances and mixed-layer depth shared by every row."""
        s = self.state
        half = int(s.perp_half_width)
        idx = self._resolved_perp_index(scene)
        axis = np.asarray(scene.axis_path, dtype=float)
        cut = curtains.perpendicular_path(axis, scene.metrics["normals"],
                                          idx, half)
        cut_km = curtains.path_metrics(cut, scene.XC, scene.YC)["dist_km"]
        cut_km = cut_km - cut_km[half]
        sigma_cut = curtains.sample_curtain(scene.sigma0, cut)
        with np.errstate(invalid="ignore"):
            top = np.nanmean(sigma_cut[:3], axis=0)
            flip = np.nanmean(top[:half]) > np.nanmean(top[half + 1:])
        if flip:                                    # lighter side first
            cut, cut_km, sigma_cut = cut[::-1], -cut_km[::-1], sigma_cut[:, ::-1]

        depth = -np.asarray(scene.Z, dtype=float)
        mld = -np.asarray(scene.mld_field, dtype=float)
        ll = lambda p: np.column_stack([_along(scene.XC, p),     # noqa: E731
                                        _along(scene.YC, p)])
        k = int(np.argmin(np.abs(depth - float(self.w_plandepth.value))))
        along_km = np.asarray(scene.metrics["dist_km"], dtype=float)
        box = tiles.main.TILE_ZOOM_MARGIN // 2
        jj, ii = np.nonzero(scene.front_mask)
        j0, j1 = max(jj.min() - box, 0), min(jj.max() + box, mld.shape[0] - 1)
        i0, i1 = max(ii.min() - box, 0), min(ii.max() + box, mld.shape[1] - 1)
        corners = np.array([[j0, i0], [j0, i1], [j1, i0], [j1, i1]], float)
        corner_ll = ll(corners)
        return {
            "depth": depth, "zmax": float(min(self.w_zmax.value, depth[-1])),
            "k_plan": k, "plan_depth": depth[k],
            "lon": scene.XC, "lat": scene.YC,
            "plan_xlim": (np.nanmin(corner_ll[:, 0]), np.nanmax(corner_ll[:, 0])),
            "plan_ylim": (np.nanmin(corner_ll[:, 1]), np.nanmax(corner_ll[:, 1])),
            "axis": axis, "cut": cut, "axis_ll": ll(axis), "cut_ll": ll(cut),
            "points_ll": [tuple(ll(np.array([[j, i]], float))[0])
                          for j, i in s.profile_points],
            "along_km": along_km, "across_km": cut_km,
            "mark_km": float(along_km[idx]), "vertex": idx,
            "sigma_along": curtains.sample_curtain(scene.sigma0, axis),
            "sigma_across": sigma_cut,
            "mld_along": _along(mld, axis), "mld_across": _along(mld, cut),
            "levels": np.asarray(scene.levels),
        }

    # -- building --------------------------------------------------------

    def _reflect_dirty(self):
        if self.state.dirty:
            self.w_sections.button_type = "primary"
            self._build_status.object = (
                "⟳ **settings changed**: press *Build the sheet*")
        else:
            self.w_sections.button_type = "default"

    def build_sections(self):
        """Build the sheet for the front on the plan view."""
        if self._density_scene is None:
            self._build_status.object = (
                "**Build the plan view first** (the button above), so there "
                "is a front and a transect to draw.")
            return
        self._token += 1
        token = self._token
        self._sheet.loading = True
        self._build_status.object = "building the sheet…"
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self._build_sheet(token)
        else:
            pn.state.execute(
                lambda: asyncio.ensure_future(self._sheet_async(token)))

    async def _sheet_async(self, token):
        await asyncio.to_thread(self._build_sheet, token)

    def _build_sheet(self, token):
        s = self.state
        scene = self._density_scene
        try:
            g = self._geometry(scene)
            wanted = [r for r in ROWS if r[0] in self.w_rows.value]
            rows, failed = [], []
            for n, (key, needs, label) in enumerate(wanted, start=1):
                if token != self._token:
                    return
                self._build_status.object = (
                    f"building the sheet: {n} of {len(wanted)}, {label}…")
                try:
                    values, cmap, label, clim = self._row(key, needs, scene)
                    views = {
                        "plan": values[g["k_plan"]],
                        "along": curtains.sample_curtain(values, g["axis"]),
                        "across": curtains.sample_curtain(values, g["cut"]),
                    }
                    norm = clim if isinstance(clim, Normalize) else None
                    rows.append({"label": label, "cmap": cmap, "norm": norm,
                                 "clim": None if norm else _limits(
                                     views, clim, g), **views})
                except Exception as exc:                    # noqa: BLE001
                    traceback.print_exc()
                    failed.append(key)
                    rows.append({"label": label,
                                 "error": f"{type(exc).__name__}: {exc}"})
            cluster = int(tiledata.cluster_lut(s.date, scene.label + 1)[
                scene.label])
            name = (f"cluster {cluster}" if cluster >= 0 else "not clustered")
            fig = sheet_figures.figure_sheet(
                rows, g, title=f"{s.region}  ·  {s.date.replace('_', ':')}  ·  "
                f"front {scene.label} ({name})  ·  transect at axis vertex "
                f"{g['vertex']}")
            out = F._outdir() / (f"front_sheet_{s.region}_{s.date}_"
                                 f"front{scene.label}.png")
            fig.savefig(out, dpi=100)
        except Exception as exc:                            # noqa: BLE001
            traceback.print_exc()
            self._build_status.object = (
                f"⚠ **The sheet failed.** {type(exc).__name__}: {exc}")
            self._sheet.loading = False
            return
        if token != self._token:
            return
        self._sheet.object = str(out)
        self._sheet.loading = False
        self._download.file = str(out)
        self._download.filename = out.name
        self._download.disabled = False
        s.dirty = False
        self.w_sections.button_type = "default"
        note = (f" · not drawn: {', '.join(failed)}" if failed else "")
        self._build_status.object = (
            f"sheet for front **{scene.label}**, {len(rows) - len(failed)} "
            f"rows{note} · saved to `{out}`")

    # -- layout ----------------------------------------------------------

    def view(self):
        gap = dict(sizing_mode="stretch_width", margin=(0, 10))
        page = super().view()
        keep = []
        for item in page.objects:
            text = getattr(item, "object", "")
            if isinstance(text, str) and text.startswith("### Sections"):
                break
            keep.append(item)
        keep[0] = pn.pane.Markdown("## Litterbox: front sheet")
        return pn.Column(
            *keep,
            pn.pane.Markdown("### Sections for the selected front"),
            pn.Row(self.w_pickmode, self.w_axis, self.w_clearpts, **gap),
            pn.Row(self.w_perp, self.w_plandepth, self.w_zmax, **gap),
            self.w_rows,
            pn.Row(self.w_sections, self._download, **gap),
            pn.pane.Markdown(
                "<small>Each property is computed over the whole tile the "
                "first time, so the first sheet for a date takes a few "
                "minutes. After that, moving the transect redraws from "
                "memory. Vertical velocity is near zero at the surface, so "
                "set a plan view depth to see it there.</small>"),
            pn.pane.Markdown(
                "<small>**w′ and w′T′ are single snapshots.** The primes "
                "are departures from the tile mean at each depth, as in "
                "Siegelman (2020). A snapshot includes internal waves and "
                "tides, so the up and down bands on one front should not be "
                "interpreted. Means over many fronts can be.</small>"),
            self._build_status,
            self._sheet,
            sizing_mode="stretch_width",
        )


def _limits(views, rule, g):
    """Colour limits for a row, from what its three panels show."""
    if isinstance(rule, tuple):
        return rule
    shown = g["depth"] <= g["zmax"]
    stack = np.concatenate([views["plan"].ravel(),
                            views["along"][shown].ravel(),
                            views["across"][shown].ravel()])
    stack = stack[np.isfinite(stack)]
    if not stack.size:
        return (0.0, 1.0)
    lo, hi = np.percentile(stack, [2, 98])
    if rule == "centre" or (rule is None and lo < 0 < hi
                            and min(-lo, hi) > 0.2 * max(-lo, hi)):
        top = max(abs(lo), abs(hi))
        return (-top, top)
    if hi <= lo:
        hi = lo + 1.0
    return (float(lo), float(hi))


def page():
    return SheetPage().view()
