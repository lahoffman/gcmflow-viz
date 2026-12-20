"""Tiles: the main Tiles page, fed from the raw tiles at all 100 dates.

Everything about picking a front and building its plan view and sections is
`gcmflow_viz.pages.tiles.app.TilesPage`, unchanged. This adds:
  * the three raw tiles in place of the named regions, on every clustered date;
  * bathymetry contours and cluster colours on the tile map;
  * mixed-layer depth and cluster counts in the tile through the year.
It leaves out the global overview, the isopycnal-depth map and the region map.
"""

from __future__ import annotations

import traceback

import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import param

from gcmflow_viz.pages.common.state import TilesState
from gcmflow_viz.pages.tiles import app as main

from litterbox import colors, data, tile_figures, tiledata

BATHY_LEVELS = (500, 1000, 2000, 3000, 4000)        # m
SSH_STEP = 0.1                                      # m between contours
SSH_COLOR = "#ff00c8"
ACC_COLORS = ("#ffd400", "#00e676", "#40c4ff", "#ff9100", "#e0e0e0")


def _full_depth_scenes():
    """Make the page's curtains span the whole column (to 969 m).

    The main page clips a scene three levels below the deepest mixed layer,
    which hides how far a front reaches.
    """
    build = main.pipeline.build_scene
    if getattr(build, "litterbox", False):
        return

    def build_scene(*args, **kwargs):
        kwargs.setdefault("n_below", 100)
        return build(*args, **kwargs)

    build_scene.litterbox = True
    main.pipeline.build_scene = build_scene


_full_depth_scenes()


class TileState(TilesState):
    """The main page's state, with the raw tiles as its regions."""

    region = param.Selector(objects=list(tiledata.TILES),
                            default=next(iter(tiledata.TILES)),
                            doc="One of the raw tiles.")

    def offered_dates(self):
        return self._provider.dates()

    def usable_dates(self):
        return self.provider.dates()

    def tile_index(self) -> int:
        return tiledata.TILES[self.region][1]


class TilesPage(main.TilesPage):

    def __init__(self):
        # The main page builds its own state, so hand it ours for the
        # length of the constructor.
        original, main.TilesState = main.TilesState, TileState
        try:
            super().__init__(provider=tiledata.ChunkTiles())
        finally:
            main.TilesState = original

        s = self.state
        self.df = data.load()
        self.times = data.times(self.df)
        self._mld = {}                              # tile -> {date: stats}

        self.w_region.name = "Tile"
        self.w_mapfield = pn.widgets.Select.from_param(
            s.param.field, name="Map field", width=185)
        self.w_bathy = pn.widgets.Checkbox(name="Bathymetry", value=True)
        self.w_bycluster = pn.widgets.Checkbox(name="Colour fronts by cluster",
                                               value=True)
        self.w_ssh = pn.widgets.Checkbox(
            name="Mean sea surface height (slow the first time)", value=False)
        self.w_acc = pn.widgets.Checkbox(name="Published ACC fronts",
                                         value=False)
        self._lines_key = pn.pane.HTML("", margin=(0, 10))
        ids = colors.ordered(self.df["cluster"].unique())
        self.w_bars = pn.widgets.MultiChoice(
            name="Clusters in the bar chart (up to six)", width=520,
            options={f"cluster {c}": c for c in ids}, max_items=6,
            value=[c for c in (4, 9, 13) if c in ids])
        self.w_stride = pn.widgets.IntInput(name="Every Nth date", value=4,
                                            start=1, end=20, width=110)
        self.w_mld = pn.widgets.Button(
            name="Compute mixed-layer depth through the year", width=330)
        self._mld_note = pn.pane.Markdown("")
        self._legend = pn.pane.HTML("", margin=(0, 10))
        self._year = pn.pane.Matplotlib(tight=False, format="png", dpi=110,
                                        sizing_mode="stretch_width")

        for w in (self.w_bathy, self.w_bycluster, self.w_ssh, self.w_acc):
            w.param.watch(lambda *_: self.draw_tile(), "value")
        self.w_bars.param.watch(lambda *_: self.draw_year(), "value")
        self.w_mld.on_click(lambda _: self.compute_mld())
        self._status.object = "pick a tile, a date and a field, then press *Load tile*"
        self.draw_year()

    # -- left out of this page -------------------------------------------

    def draw_overview(self):
        pass

    def _build_isodepth(self, scene, token):
        pass

    def _build_regionmap(self, scene, token):
        pass

    # -- tile map --------------------------------------------------------

    def draw_tile(self, force: bool = False):
        """The main page's tile map, then bathymetry and cluster colours.

        Only *Load tile* reads data. Any other call repaints the tile that
        is already loaded, and does nothing if the selection has moved on.
        """
        s = self.state
        if not force:
            wanted = (s.date, s.tile_index(), s.field, s.region)
            if self._tile_cache is None or self._tile_cache[0] != wanted:
                return
        super().draw_tile(force)
        base = self._tilemap.object
        if base is None or self._labels_tile is None:
            return
        try:
            self._tilemap.object = self._decorate(base)
        except Exception as exc:                            # noqa: BLE001
            traceback.print_exc()
            self._status.object = (
                f"{self._status.object} · *bathymetry or cluster colours not "
                f"drawn:* {type(exc).__name__}: {exc}")

    def _decorate(self, base):
        s = self.state
        labels = self._labels_tile
        xs, ys = self._tile_coords
        chunk, tile_idx, _ = tiledata.TILES[s.region]
        extra, key = [], []

        if self.w_bathy.value:
            key.append(("black", "seabed at "
                        + ", ".join(str(v) for v in BATHY_LEVELS) + " m"))
            segs = tiledata.contour_paths(tiledata.depth(chunk, tile_idx),
                                          BATHY_LEVELS, xs, ys)
            if segs:
                # Black on a white halo, so it reads over any colormap.
                extra.append(hv.Path(segs, kdims=["lon", "lat"]).opts(
                    color="white", line_width=3.5, alpha=0.9))
                extra.append(hv.Path(segs, kdims=["lon", "lat"]).opts(
                    color="black", line_width=1.6))

        if self.w_ssh.value:
            ssh = tiledata.mean_ssh(chunk, tile_idx)
            levels = np.arange(np.floor(np.nanmin(ssh) / SSH_STEP) * SSH_STEP,
                               np.nanmax(ssh), SSH_STEP)
            segs = tiledata.contour_paths(ssh, levels, xs, ys)
            if segs:
                extra.append(hv.Path(segs, kdims=["lon", "lat"]).opts(
                    color=SSH_COLOR, line_width=1.4))
                key.append((SSH_COLOR, "mean sea surface height, every "
                            f"{SSH_STEP * 100:.0f} cm"))

        if self.w_acc.value:
            for n, (name, (lon, lat)) in enumerate(
                    sorted(tiledata.acc_fronts().items())):
                pieces = tiledata.clip_line(lon, lat, xs, ys)
                if not pieces:
                    continue
                tone = ACC_COLORS[n % len(ACC_COLORS)]
                extra.append(hv.Path(pieces, kdims=["lon", "lat"]).opts(
                    color="black", line_width=4.5))
                extra.append(hv.Path(pieces, kdims=["lon", "lat"]).opts(
                    color=tone, line_width=2.5))
                key.append((tone, f"{name} (Park and Durand 2019)"))

        self._lines_key.object = "<small>Lines: " + " ".join(
            f'<span style="white-space:nowrap;margin-right:14px">'
            f'<span style="display:inline-block;width:18px;height:4px;'
            f'vertical-align:middle;background:{tone};margin-right:4px">'
            f'</span>{text}</span>' for tone, text in key) + "</small>" \
            if key else ""

        if self.w_bycluster.value and s.show_fronts and labels.any():
            lut = tiledata.cluster_lut(s.date, int(labels.max()) + 1)
            self._legend.object = self._legend_html(labels, lut)
            rgba = tiledata.cluster_rgba(labels, lut, skip=s.front_label)
            extra.append(hv.RGB(
                (xs, ys, rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3]),
                kdims=["lon", "lat"], vdims=["R", "G", "B", "A"]))

        else:
            self._legend.object = ""

        if not extra:
            return base

        xlim, ylim = self._tile_zoom(labels, labels.shape, xs, ys)
        overlay = hv.Overlay([*base, *extra]).opts(hv.opts.Overlay(
            responsive=True, height=600, active_tools=["tap"],
            shared_axes=False, xlim=xlim, ylim=ylim,
            xlabel="longitude", ylabel="latitude",
            title=f"{s.region}, {s.field}, {s.date.replace('_', ':')}"))
        # A new overlay is a new plot, so the click and hover are re-attached.
        hv.streams.Tap(source=overlay).add_subscriber(self._on_tile_tap)
        hv.streams.PointerXY(source=overlay).add_subscriber(self._on_pointer)
        return overlay

    @staticmethod
    def _legend_html(labels, lut) -> str:
        """Colour key: the clusters in this tile, with their front counts."""
        present = lut[np.unique(labels[labels > 0])]
        ids, counts = np.unique(present, return_counts=True)
        n = dict(zip(ids.tolist(), counts.tolist()))
        order = colors.ordered(c for c in n if c >= 0) + [c for c in n if c < 0]
        items = []
        for c in order:
            name = (f"cluster {c}" if c >= 0 else
                    "not clustered" if c == tiledata.UNCLUSTERED else "noise")
            items.append(
                f'<span style="white-space:nowrap;margin-right:14px">'
                f'<span style="display:inline-block;width:12px;height:12px;'
                f'background:{colors.color(c)};margin-right:4px"></span>'
                f'{name} ({n[c]})</span>')
        items.append(
            '<span style="white-space:nowrap"><span style="display:inline-block;'
            'width:12px;height:12px;background:#00e5ff;margin-right:4px">'
            '</span>selected front</span>')
        return "<small>Fronts in this tile: " + " ".join(items) + "</small>"

    def _load_tile_clicked(self):
        super()._load_tile_clicked()
        self.draw_year()

    def _lookup_label(self, x, y):
        """The front at a click or hover, given in degrees."""
        if self._labels_tile is None or x is None or y is None:
            return 0
        xs, ys = self._tile_coords
        nj, ni = self._labels_tile.shape
        i = int(round((float(x) - xs[0]) / (xs[-1] - xs[0]) * (ni - 1)))
        j = int(round((float(y) - ys[0]) / (ys[-1] - ys[0]) * (nj - 1)))
        if not (0 <= j < nj and 0 <= i < ni):
            return 0
        return tiledata.nearest_label(self._labels_tile, j, i)

    # -- the year --------------------------------------------------------

    def _mld_table(self):
        done = self._mld.get(self.state.region, {})
        if not done:
            return None
        rows = {pd.to_datetime(d, format="%Y-%m-%dT%H_%M_%S"): v
                for d, v in sorted(done.items())}
        return pd.DataFrame.from_dict(rows, orient="index",
                                      columns=["mean", "p10", "p90"])

    def draw_year(self):
        """Cluster counts in the tile, and mixed-layer depth where computed."""
        s = self.state
        region = data.in_box(self.df, tiledata.TILES[s.region][2])
        chosen = (list(self.w_bars.value)
                  or region["cluster"].value_counts().index[:6].tolist())
        self._year.object = tile_figures.figure_year(
            data.counts(region, self.times), colors.ordered(chosen),
            mld=self._mld_table(),
            now=pd.to_datetime(s.date, format="%Y-%m-%dT%H_%M_%S"),
            title=f"{s.region}: the year")

    def compute_mld(self):
        """Tile mixed-layer depth on every Nth date. Slow once, then cached."""
        s = self.state
        tile_idx = s.tile_index()
        todo = s.provider.dates()[::max(int(self.w_stride.value), 1)]
        done = self._mld.setdefault(s.region, {})
        for n, date in enumerate(todo, start=1):
            self._mld_note.object = f"Mixed-layer depth: {n} of {len(todo)}…"
            try:
                done[date] = tiledata.mld_stats(s.provider, tile_idx, date)
            except Exception as exc:                        # noqa: BLE001
                traceback.print_exc()
                self._mld_note.object = (
                    f"⚠ Stopped at {date}. {type(exc).__name__}: {exc}")
                break
        else:
            self._mld_note.object = f"Mixed-layer depth on {len(done)} dates."
        self.draw_year()

    # -- layout ----------------------------------------------------------

    def view(self):
        gap = dict(sizing_mode="stretch_width", margin=(0, 10))
        return pn.Column(
            pn.pane.Markdown("## Litterbox: tiles"),
            pn.Row(self.w_region, self.w_date, self.w_mapfield,
                   self.w_loadtile, **gap),
            pn.Row(self.w_fronts, self.w_bycluster, self.w_bathy, self.w_ssh,
                   self.w_acc, **gap),
            self._status,
            self._tilemap,
            self._lines_key,
            self._legend,
            self._hover,

            pn.pane.Markdown("### The year in this tile"),
            self.w_bars,
            pn.Row(self.w_mld, self.w_stride, **gap),
            pn.pane.Markdown(
                "<small>Each date is one read of the whole tile from S3 "
                "(about 0.5 GB), so the first pass is slow. Results are "
                "cached on disk.</small>"),
            self._mld_note,
            self._year,

            pn.layout.Divider(),
            pn.pane.Markdown("### Plan view: pick the transect and profiles"),
            pn.Row(self.w_avail, self.w_label, self.w_plan, **gap),
            self._plan_status,
            self._planview,

            pn.layout.Divider(),
            pn.pane.Markdown("### Sections for the selected front"),
            pn.Row(self.w_pickmode, self.w_axis, self.w_clearpts,
                   self.w_insetdepth, **gap),
            pn.Row(self.w_fields, self.w_offsets, self.w_perp,
                   self.w_sections, **gap),
            self._build_status,
            self._columns,
            sizing_mode="stretch_width",
        )


def page():
    return TilesPage().view()
