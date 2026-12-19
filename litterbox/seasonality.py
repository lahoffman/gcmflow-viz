"""Seasonality of the front clusters: where and when each cluster shows up.

Three figures for one region (the globe until a box is drawn):
  1. clusters by snapshot, coloured by number of fronts;
  2. stacked bars per snapshot for up to six clusters;
  3. a map of the fronts coloured by day of year.
"""

from __future__ import annotations

import holoviews as hv
import numpy as np
import panel as pn

from litterbox import colors, data, figures

hv.extension("bokeh")

GLOBE = (-180.0, 180.0, -90.0, 90.0)
#: Front pixels are only drawn for boxes up to this many grid cells a side.
MAX_PIXEL_WINDOW = 2500


def _coastline():
    """Natural Earth coastline as an hv.Path, or None if it is not available."""
    try:
        import cartopy.io.shapereader as shpreader
        path = shpreader.natural_earth(resolution="110m", category="physical",
                                       name="coastline")
        segs = []
        for geom in shpreader.Reader(path).geometries():
            lines = geom.geoms if geom.geom_type == "MultiLineString" else [geom]
            segs += [np.asarray(line.coords)[:, :2] for line in lines]
        return hv.Path(segs).opts(color="black", line_width=0.6)
    except Exception:                                       # noqa: BLE001
        return None


def front_pixels(provider, df, box, choice):
    """Lon, lat and day of year of every front pixel in a box, all snapshots.

    Reads one small labels window per snapshot from fronts.zarr.

    Raises:
        ValueError: the box is too large to draw pixel by pixel.
    """
    from gcmflow_viz.data import clusters
    from gcmflow_viz.data.selection import BBox, bbox_mask

    from gcmflow_viz.pages.characteristics.panels import _column_window

    lon0, lon1, lat0, lat1 = box
    XC, YC = provider.coords(provider.dates()[0])
    mask = np.asarray(bbox_mask(XC, YC, BBox(lon0=lon0, lat0=lat0,
                                             lon1=lon1, lat1=lat1)))
    js = np.nonzero(mask.any(axis=1))[0]
    if js.size == 0:
        raise ValueError("no grid cells in this box")
    j0, j1 = int(js[0]), int(js[-1]) + 1
    # The grid's column axis wraps, so a box on the seam has cells at both
    # ends of the array: take the shortest window, in one or two pieces.
    width = mask.shape[1]
    i0, ni = _column_window(mask.any(axis=0))
    if max(j1 - j0, ni) > MAX_PIXEL_WINDOW:
        raise ValueError(
            f"box spans {j1 - j0} x {ni} grid cells; draw a smaller one "
            f"(up to {MAX_PIXEL_WINDOW} a side) to see front pixels")
    pieces = ([(i0, i0 + ni)] if i0 + ni <= width
              else [(i0, width), (0, i0 + ni - width)])

    def window(arr):
        return np.concatenate([np.asarray(arr[j0:j1, a:b]) for a, b in pieces],
                              axis=1)

    inside = window(mask)
    lon = ((window(XC) + 180.0) % 360.0) - 180.0
    lat = window(YC)
    url = getattr(provider, "fronts_url", None)
    choice = clusters.ANY if choice == "all" else str(choice)

    out = []
    for key, rows in df.groupby("date", sort=True):
        date = data.provider_date(key)
        if hasattr(provider, "labels_window"):
            labels = np.concatenate(
                [provider.labels_window(date, (j0, j1, a, b))
                 for a, b in pieces], axis=1)
        else:
            labels = window(provider.labels(date))
        on = clusters.front_mask(labels, date, choice, url) & inside
        doy = int(rows["doy"].iloc[0])
        out.append((lon[on], lat[on], np.full(int(on.sum()), doy)))
    if not out:
        raise ValueError("no clustered fronts in this box")
    return tuple(np.concatenate(parts) for parts in zip(*out))


class SeasonalityPage:

    def __init__(self):
        self.df = data.load()
        self.times = data.times(self.df)
        ids = colors.ordered(self.df["cluster"].unique())
        largest = self.df["cluster"].value_counts().index[:6].tolist()

        cluster_options = {"all": "all", **{
            f"{c}  ·  {colors.group_of(c)}": str(c) for c in ids}}
        self.w_cluster = pn.widgets.Select(
            name="Cluster (maps)", width=260, options=cluster_options)
        # The same choice again, beside the seasonality map.
        self.w_cluster_map = pn.widgets.Select(
            name="Cluster", width=260, options=cluster_options)
        self.w_cluster_map.link(self.w_cluster, value="value",
                                bidirectional=True)
        self.w_norm = pn.widgets.RadioButtonGroup(
            options=["relative to each cluster's mean", "raw counts"],
            button_type="default")
        props = data.properties()
        self.w_property = pn.widgets.MultiChoice(
            name="Properties (up to six)", width=520, options=props,
            max_items=6, value=props[:1])
        self.w_bars = pn.widgets.MultiChoice(
            name="Clusters in the bar chart (up to six)", width=520,
            options={f"cluster {c}": c for c in ids}, max_items=6,
            value=[c for c in ids if c in largest])
        self.w_pixels = pn.widgets.Checkbox(
            name="Draw the fronts themselves (needs a box; reads S3, slow the first time)")
        self.w_box = [pn.widgets.FloatInput(name=n, value=v, width=95, step=1)
                      for n, v in zip(("lon west", "lon east", "lat south",
                                       "lat north"), GLOBE)]
        self.w_apply = pn.widgets.Button(name="Apply region", width=120,
                                         button_type="primary")
        self.w_reset = pn.widgets.Button(name="Whole globe", width=120)
        self.w_apply.on_click(lambda _: self.update())
        self.w_reset.on_click(lambda _: self._set_box(GLOBE, update=True))

        self._status = pn.pane.Markdown("")
        self._pixel_note = pn.pane.Markdown("")
        self._picker = pn.pane.HoloViews(sizing_mode="stretch_width", height=380)
        self._bounds = hv.streams.BoundsXY(bounds=None)
        self._bounds.add_subscriber(self._on_bounds)
        fig = dict(tight=False, format="png", dpi=110,
                   sizing_mode="stretch_width")
        self._heat = pn.pane.Matplotlib(**fig)
        self._bars_fig = pn.pane.Matplotlib(**fig)
        self._violin_fig = pn.pane.Matplotlib(**fig)
        self._map_fig = pn.pane.Matplotlib(**fig)
        self._coast = _coastline()
        self._provider = None

        self.w_cluster.param.watch(lambda *_: (self.draw_picker(),
                                               self.draw_map()), "value")
        self.w_bars.param.watch(lambda *_: (self.draw_bars(),
                                            self.draw_violins()), "value")
        self.w_norm.param.watch(lambda *_: self.draw_heatmap(), "value")
        self.w_property.param.watch(lambda *_: self.draw_violins(), "value")
        self.w_pixels.param.watch(lambda *_: self.draw_map(), "value")
        self.update()

    # -- region ----------------------------------------------------------

    @property
    def box(self):
        """(lon0, lon1, lat0, lat1), or None for the whole globe."""
        lon0, lon1, lat0, lat1 = (float(w.value) for w in self.w_box)
        box = (min(lon0, lon1), max(lon0, lon1), min(lat0, lat1), max(lat0, lat1))
        return None if box == GLOBE else box

    def _set_box(self, box, update=False):
        for w, v in zip(self.w_box, box):
            w.value = round(float(v), 2)
        if update:
            self.update()

    def _on_bounds(self, bounds=None):
        """A box was dragged on the picker map."""
        if not bounds:
            return
        x0, y0, x1, y1 = bounds
        if x1 - x0 < 0.2 or y1 - y0 < 0.2:
            return                                  # a click, not a box
        self._set_box((x0, x1, y0, y1), update=True)

    def _box_label(self) -> str:
        if self.box is None:
            return "global"
        lon0, lon1, lat0, lat1 = self.box
        return f"lon {lon0:g} to {lon1:g}, lat {lat0:g} to {lat1:g}"

    def _cluster_label(self) -> str:
        c = self.w_cluster.value
        return "all clusters" if c == "all" else f"cluster {c}"

    # -- drawing ---------------------------------------------------------

    def draw_picker(self):
        """Where the chosen cluster's fronts are, with box-select on it."""
        lon0, lon1, lat0, lat1 = self.box or GLOBE
        sel = data.of_cluster(self._region(), self.w_cluster.value)
        # About 360 cells across whatever is shown, so a zoom gains detail.
        nx = 360
        ny = int(np.clip(round(nx * (lat1 - lat0) / (lon1 - lon0)), 20, 360))
        grid, _, _ = np.histogram2d(
            sel["centroid_lat"], sel["centroid_lon"],
            bins=(ny, nx), range=((lat0, lat1), (lon0, lon1)))
        grid[grid == 0] = np.nan
        img = hv.Image(grid[::-1], bounds=(lon0, lat0, lon1, lat1),
                       kdims=["lon", "lat"], vdims=["fronts per cell"])
        img = img.opts(cmap="magma_r", logz=True, colorbar=True,
                       tools=["box_select"], active_tools=["box_select"],
                       responsive=True, height=380,
                       xlim=(lon0, lon1), ylim=(lat0, lat1),
                       title=f"{self._cluster_label()}, {self._box_label()}: "
                             "drag a box to zoom in")
        self._bounds.source = img
        self._picker.object = img if self._coast is None else img * self._coast

    def update(self):
        """Redraw everything for the current region."""
        # Deferred: redrawing the picker from inside its own box-select
        # event can drop the selection tool.
        pn.state.execute(self.draw_picker)
        self.draw_heatmap()
        self.draw_bars()
        self.draw_violins()
        self.draw_map()

    def _region(self):
        return data.in_box(self.df, self.box)

    def draw_heatmap(self):
        region = self._region()
        self._counts = data.counts(region, self.times)
        self._heat.object = figures.figure_heatmap(
            self._counts, normalize=self.w_norm.value != "raw counts",
            title=f"Fronts per cluster and snapshot, {self._box_label()}")
        self._status.object = (f"**{len(region):,}** clustered fronts in "
                               f"region: {self._box_label()}")

    def draw_bars(self):
        self._bars_fig.object = figures.figure_bars(
            self._counts, self.w_bars.value,
            title=f"Fronts per snapshot, {self._box_label()}")

    def draw_violins(self):
        """Each chosen property: all fronts in gray, then each chosen cluster."""
        region = self._region()
        cluster = region["cluster"].to_numpy()
        panels, failed = [], []
        for name in self.w_property.value:
            try:
                values, label = data.property_values(name, region)
            except Exception as exc:                        # noqa: BLE001
                failed.append(f"{name} ({exc})")
                continue
            panels.append((label, [("all", values, "#9e9e9e")] + [
                (f"cluster {c}", values[cluster == int(c)], colors.color(c))
                for c in self.w_bars.value]))
        self._violin_fig.object = figures.figure_violins(
            panels, title=f"Properties by cluster, {self._box_label()}")
        if failed:
            self._status.object = "**Unavailable:** " + "; ".join(failed)

    def draw_map(self):
        sel = data.of_cluster(self._region(), self.w_cluster.value)
        title = f"{self._cluster_label()} by time of year, {self._box_label()}"
        lon, lat, doy, pixels = (sel["centroid_lon"], sel["centroid_lat"],
                                 sel["doy"], False)
        note = ""
        if self.w_pixels.value and self.box is None:
            note = "⚠ Draw a box first: front pixels are only drawn for a region."
        elif self.w_pixels.value:
            try:
                lon, lat, doy = front_pixels(self._get_provider(), sel,
                                             self.box, self.w_cluster.value)
                pixels = True
                note = f"Showing **{len(lon):,}** front pixels."
            except Exception as exc:                        # noqa: BLE001
                import traceback
                traceback.print_exc()
                note = (f"⚠ **Front pixels unavailable**, showing centroids. "
                        f"Reason: {type(exc).__name__}: {exc}")
        self._pixel_note.object = note
        self._map_fig.object = figures.figure_doy_map(
            lon, lat, doy, box=self.box, title=title, pixels=pixels,
            max_points=600_000 if pixels else 150_000)

    def _get_provider(self):
        """The real S3 provider: front pixels only exist in the real store."""
        if self._provider is None:
            from gcmflow_viz.data.s3source import S3Provider
            self._provider = S3Provider(pipeline="SURF")
        return self._provider

    # -- layout ----------------------------------------------------------

    def view(self):
        return pn.Column(
            pn.pane.Markdown("## Litterbox: cluster seasonality"),
            pn.Row(self.w_cluster, *self.w_box,
                   pn.Column(self.w_apply, self.w_reset)),
            self._picker,
            self._status,
            pn.pane.Markdown("### 1. Clusters through time"),
            self.w_norm,
            self._heat,
            pn.pane.Markdown("### 2. Selected clusters: counts and properties"),
            self.w_bars,
            self._bars_fig,
            self.w_property,
            self._violin_fig,
            pn.pane.Markdown("### 3. Seasonality map"),
            pn.Row(self.w_cluster_map, self.w_pixels),
            self._pixel_note,
            self._map_fig,
            sizing_mode="stretch_width",
        )


def page():
    return SeasonalityPage().view()
