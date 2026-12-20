"""Profiles: vertical structure of fronts, from the hiinet curtain stores.

Five panels on shared axes, from the background down to one front:
  (a) background: control transects away from fronts;
  (b) every front in the tile;
  (c) each chosen cluster;
  (d) one front, across its transects;
  (e) that front, transect by transect along its length.
Below them, the mean cross-front curtain of each chosen cluster.

Reads what `python -m hiinet.curtains <tile>` wrote. Needs S3.
"""

from __future__ import annotations

import traceback
from functools import lru_cache

import numpy as np
import panel as pn

from litterbox import colors, profile_figures

FRONT, CONTROL_CLUSTER = 1, -99
FIELD_LABELS = {"sigma0": "sigma0 (kg/m³)", "theta": "temperature (°C)",
                "salt": "salinity", "N2": "N² (s⁻²)"}
CONTRAST, SIDES = "cross-front contrast", "light and dense sides"
SHARP_FRONT = "sharpness at the surface front"
SHARP_TRACK = "sharpness following the front down"
TRACK_AT = "where the followed front is"
STEP_TRACK = "density change across the followed front"
#: What to plot -> the hiinet quantities behind it, with a legend suffix.
QUANTITIES = {
    CONTRAST: [("contrast", "")],
    SIDES: [("light", " light"), ("dense", " dense")],
    SHARP_FRONT: [("share_front", "")],
    SHARP_TRACK: [("share_track", "")],
    TRACK_AT: [("x_track", "")],
    STEP_TRACK: [("step_track", "")],
}
SHARPNESS = (SHARP_FRONT, SHARP_TRACK, TRACK_AT, STEP_TRACK)
BY_CLUSTER, BY_MONTH = "by cluster", "by month"
MONTH_COLORS = ("#313695", "#4575b4", "#74add1", "#abd9e9", "#66bd63",
                "#1a9850", "#fee08b", "#fdae61", "#f46d43", "#d73027",
                "#a50026", "#762a83")
BY_DEPTH, BY_MLD = "depth", "depth / mixed-layer depth"
MLD_GRID = np.linspace(0, 6, 61)
#: Cells averaged on each side of the front (beyond a 3-cell gap).
NEAR, WHOLE = "near the front (10 cells)", "whole side (27 cells)"
WIDTHS = {NEAR: 10, WHOLE: None}


@lru_cache(maxsize=256)
def _date(chunk: str, date: str, width=None):
    """One date's side profiles, composites and curtain geometry."""
    from hiinet import curtains, profiles
    ds = curtains.open_date(chunk, date).load()
    side, comp, _ = profiles.reduce_date(ds, width=width)
    x_km = ds["x"].values * float(np.nanmedian(ds["dx_km"].values))
    return side, comp, x_km


@lru_cache(maxsize=32)
def _front_curtains(chunk: str, date: str, label: int):
    """sigma0 curtains, mixed-layer depth and spacing of one front."""
    from hiinet import curtains
    ds = curtains.open_date(chunk, date)
    rows = np.nonzero((ds["kind"].values == FRONT)
                      & (ds["label"].values == label))[0]
    ds = ds[["sigma0", "mld", "dx_km"]].isel(transect=rows).load()
    return (ds["sigma0"].values, np.nanmean(ds["mld"].values, axis=1),
            ds["x"].values, float(np.nanmedian(ds["dx_km"].values)),
            ds["Z"].values)


def profile_panels(sides, field, what, axis, clusters, front=None,
                   group=BY_CLUSTER, dates=None):
    """The five panels of the profile figure.

    Args:
        sides: list of side-profile Datasets, one per date.
        field: 'sigma0', 'theta', 'salt' or 'N2'.
        what: a key of QUANTITIES.
        axis: BY_DEPTH or BY_MLD.
        clusters: cluster ids for panel (c).
        front: (index into sides, label) for panels (d) and (e), or None.
        group: BY_CLUSTER, or BY_MONTH to split panel (c) by month, pooling
            the chosen clusters (all fronts if none are chosen).
        dates: the date of each entry of sides; needed for BY_MONTH.

    Returns:
        (panels, y, marks) for profile_figures.figure_profiles.
    """
    from hiinet import profiles as P

    Z = sides[0]["Z"].values
    y = MLD_GRID if axis == BY_MLD else -Z

    def values(side, which, rows):
        v = P.quantity(side, field, which)[rows]
        if axis == BY_MLD:
            v = P.on_mld_axis(v, Z, side["mld"].values[rows], MLD_GRID)
        return v

    def lines(pick, color, label, shade=True, over=None):
        """Lines for the transects `pick` selects in each date."""
        out = []
        over = sides if over is None else over
        for which, style in QUANTITIES[what]:
            stack = [values(s, which, pick(s)) for s in over]
            stack = np.concatenate(stack) if stack else np.empty((0, len(y)))
            n = len(stack)
            tone = color if which != "light" else _lighter(color)
            out.append((f"{label}{style} (n={n})", P.spread(stack), tone,
                        shade))
        return out

    fronts = lambda s: s["kind"].values == FRONT                # noqa: E731
    if group == BY_MONTH and dates:
        chosen = lambda s: fronts(s) & (                         # noqa: E731
            np.isin(s["cluster"].values, clusters) if clusters else True)
        grouped = []
        for month in sorted({d[:7] for d in dates}):
            over = [s for s, d in zip(sides, dates) if d[:7] == month]
            grouped += lines(chosen, MONTH_COLORS[int(month[5:7]) - 1],
                             month, shade=False, over=over)
        third = ("(c) by month", grouped)
    else:
        third = ("(c) by cluster", [
            line for c in clusters for line in lines(
                lambda s, c=c: fronts(s) & (s["cluster"].values == c),
                colors.color(c), _name(c))])
    panels = [
        ("(a) background: controls",
         lines(lambda s: s["kind"].values != FRONT, profile_figures.GRAY,
               "controls")),
        ("(b) all fronts", lines(fronts, "black", "fronts")),
        third,
    ]

    one, along = [], []
    if front is not None:
        index, label = front
        side = sides[index]
        rows = np.nonzero(fronts(side) & (side["label"].values == label))[0]
        if rows.size:
            c = int(side["cluster"].values[rows[0]])
            only = [side.isel(transect=rows)]
            one = lines(lambda s: np.ones(s.sizes["transect"], bool),
                        colors.color(c), f"front {label}", over=only)
            for n in range(rows.size):
                tone = profile_figures.ALONG[n % len(profile_figures.ALONG)]
                which = QUANTITIES[what][-1][0]
                v = values(only[0], which, [n])
                along.append((f"transect {n + 1}", (v[0], v[0], v[0]), tone,
                              False))
    panels += [("(d) one front", one), ("(e) along that front", along)]

    marks = [(1.0, "mixed-layer base")] if axis == BY_MLD else []
    return panels, y, marks


def _name(cluster: int) -> str:
    return ("not clustered" if cluster == -2 else "noise" if cluster == -1
            else f"cluster {cluster}")


def _lighter(color: str) -> str:
    from matplotlib.colors import to_hex, to_rgb
    return to_hex(0.5 + 0.5 * np.array(to_rgb(color)))


class ProfilesPage:

    def __init__(self):
        from hiinet import config
        self._sides, self._comps, self._dates, self._x_km = [], [], [], None

        self.w_tile = pn.widgets.Select(name="Tile", width=300,
                                        options=sorted(config.TILE_INDEX))
        self.w_find = pn.widgets.Button(name="Find dates", width=110)
        self.w_dates = pn.widgets.MultiChoice(name="Dates to read", width=620,
                                              options=[], value=[])
        self.w_load = pn.widgets.Button(name="Load", width=110,
                                        button_type="primary")
        self.w_field = pn.widgets.Select(name="Field", width=150,
                                         options=list(FIELD_LABELS))
        self.w_what = pn.widgets.Select(name="Quantity", width=260,
                                        options=list(QUANTITIES))
        self.w_group = pn.widgets.RadioButtonGroup(
            options=[BY_CLUSTER, BY_MONTH], button_type="default")
        self.w_axis = pn.widgets.RadioButtonGroup(options=[BY_DEPTH, BY_MLD],
                                                  button_type="default")
        self.w_clusters = pn.widgets.MultiChoice(
            name="Clusters (up to six)", width=420, options={}, value=[],
            max_items=6)
        self.w_frontdate = pn.widgets.Select(name="One front: date",
                                             width=200, options=[])
        self.w_front = pn.widgets.Select(name="Front label", width=160,
                                         options=[])
        self.w_width = pn.widgets.RadioButtonGroup(
            name="Side average", options=[NEAR, WHOLE], value=NEAR,
            button_type="default")
        self.w_zmax = pn.widgets.IntSlider(name="Curtain depth (m)", start=100,
                                           end=1000, step=50, value=1000,
                                           width=220)
        self.w_percentile = pn.widgets.IntSlider(
            name="Depth reach: control percentile to beat", start=50, end=95,
            step=5, value=90, width=280)
        self.w_draw = pn.widgets.Button(name="Draw", width=110,
                                        button_type="primary")

        self._status = pn.pane.Markdown(
            "Pick a tile and press *Find dates*, choose dates, then *Load*.")
        fig = dict(tight=False, format="png", dpi=110,
                   sizing_mode="stretch_width")
        self._profiles = pn.pane.Matplotlib(**fig)
        self._curtains = pn.pane.Matplotlib(**fig)
        self._reach = pn.pane.Matplotlib(**fig)
        self._followed = pn.pane.Matplotlib(**fig)

        self.w_find.on_click(lambda _: self.find_dates())
        self.w_load.on_click(lambda _: self.load())
        self.w_draw.on_click(lambda _: self.draw())
        self.w_frontdate.param.watch(lambda *_: self._list_fronts(), "value")

    @property
    def chunk(self) -> str:
        return self.w_tile.value

    def _fail(self, what, exc):
        traceback.print_exc()
        self._status.object = f"⚠ **{what} failed.** {type(exc).__name__}: {exc}"

    # -- reading ---------------------------------------------------------

    def find_dates(self):
        """List the dates that have curtains for this tile."""
        from hiinet import curtains
        self._status.object = "Looking for curtain stores…"
        try:
            found = curtains.available_dates(self.chunk)
        except Exception as exc:                            # noqa: BLE001
            self._fail("Listing the curtain stores", exc)
            return
        self.w_dates.options = found
        step = max(len(found) // 12, 1)
        self.w_dates.value = found[::step][:12]
        self._status.object = (
            f"**{len(found)}** dates have curtains for this tile. Up to 12, "
            "evenly spread, are preselected. Press *Load*.")

    def load(self):
        """Read the chosen dates. Each is cached after its first read."""
        dates = sorted(self.w_dates.value)
        if not dates:
            self._status.object = "Choose at least one date."
            return
        sides, comps = [], []
        for n, date in enumerate(dates, start=1):
            self._status.object = f"Reading {n} of {len(dates)}: {date}…"
            try:
                side, comp, self._x_km = _date(
                    self.chunk, date, WIDTHS[self.w_width.value])
            except Exception as exc:                        # noqa: BLE001
                self._fail(f"Reading {date}", exc)
                return
            sides.append(side)
            comps.append(comp)
        self._sides, self._comps, self._dates = sides, comps, dates

        counts = {}
        for side in sides:
            front = side["kind"].values == FRONT
            ids, n = np.unique(side["cluster"].values[front],
                               return_counts=True)
            for c, k in zip(ids.tolist(), n.tolist()):
                counts[c] = counts.get(c, 0) + k
        order = colors.ordered(c for c in counts if c >= 0) + [
            c for c in counts if c < 0]
        self.w_clusters.options = {
            f"{_name(c)} ({counts[c]} transects)": c for c in order}
        self.w_clusters.value = [c for c in (4, 9, 13, 2) if c in counts]
        self.w_frontdate.options = dates
        self._list_fronts()
        total = sum(int((s["kind"].values == FRONT).sum()) for s in sides)
        self._status.object = (f"Loaded **{len(dates)}** dates, **{total}** "
                               "front transects. Press *Draw*.")
        self.draw()

    def _list_fronts(self):
        """Fronts on the chosen date, longest first."""
        if self.w_frontdate.value not in self._dates:
            return
        side = self._sides[self._dates.index(self.w_frontdate.value)]
        front = side["kind"].values == FRONT
        label = side["label"].values[front]
        length = side["length_km"].values[front]
        cluster = side["cluster"].values[front]
        _, first = np.unique(label, return_index=True)
        first = first[np.argsort(-length[first])]
        self.w_front.options = {
            f"{int(label[i])}  ·  {length[i]:.0f} km  ·  {_name(int(cluster[i]))}":
                int(label[i]) for i in first}

    # -- drawing ---------------------------------------------------------

    def draw(self):
        if not self._sides:
            self._status.object = "Nothing loaded yet. Press *Load*."
            return
        field, what, axis = (self.w_field.value, self.w_what.value,
                             self.w_axis.value)
        front = None
        if self.w_front.value and self.w_frontdate.value in self._dates:
            front = (self._dates.index(self.w_frontdate.value),
                     int(self.w_front.value))
        try:
            if what in SHARPNESS:
                field = "sigma0"
            panels, y, marks = profile_panels(
                self._sides, field, what, axis, list(self.w_clusters.value),
                front, group=self.w_group.value, dates=self._dates)
            even = float(self._sides[0].attrs.get("even_share", np.nan))
            xlabel, vmarks = {
                CONTRAST: ("dense minus light, " + FIELD_LABELS[field], (0,)),
                SIDES: (FIELD_LABELS[field], ()),
                SHARP_FRONT: ("share of the transect's density contrast "
                              "within 3 cells of the surface front "
                              f"(even slope = {even:.2f})", (even, 1)),
                SHARP_TRACK: ("share of the density contrast in a 6-cell "
                              "window that follows the front down "
                              f"(even slope = {even:.2f})", (even, 1)),
                TRACK_AT: ("offset of the followed front from its surface "
                           "position (cells, positive toward the dense "
                           "side)", (0,)),
                STEP_TRACK: ("density change across the 6-cell window that "
                             "follows the front down (kg/m³)", (0,)),
            }[what]
            self._profiles.object = profile_figures.figure_profiles(
                panels, y, xlabel=xlabel, vmarks=vmarks,
                ylabel=("depth / mixed-layer depth" if axis == BY_MLD
                        else "depth (m)"),
                marks=marks,
                title=f"{self.chunk}, {len(self._dates)} dates. Lines are "
                      "medians, shading is the 10th to 90th percentile.")
            self._draw_reach()
            self._draw_followed()
            self._draw_curtains(field)
        except Exception as exc:                            # noqa: BLE001
            self._fail("Drawing", exc)

    def _draw_reach(self):
        """Histograms of depth reach, one value per front."""
        import pandas as pd
        from hiinet import depth_reach
        limit = depth_reach.threshold(self._sides, self.w_percentile.value)
        table = pd.concat([depth_reach.per_front(s, limit, d)
                           for s, d in zip(self._sides, self._dates)])
        front = table["kind"] == FRONT
        clusters = list(self.w_clusters.value)
        groups = [("controls", table[~front], profile_figures.GRAY),
                  ("fronts", table[front], "black")]
        if self.w_group.value == BY_MONTH:
            chosen = table[front & (table["cluster"].isin(clusters)
                                    if clusters else True)]
            split = [(m, chosen[chosen["date"].str[:7] == m],
                      MONTH_COLORS[int(m[5:7]) - 1])
                     for m in sorted(set(chosen["date"].str[:7]))]
        else:
            split = [(_name(c), table[front & (table["cluster"] == c)],
                      colors.color(c)) for c in clusters]
        self._reach.object = profile_figures.figure_reach(
            groups, split, Z=self._sides[0]["Z"].values, limit=limit,
            title=f"{self.chunk}, {len(self._dates)} dates. One value per "
                  "front (median of its transects). A level counts when "
                  "the density change across the followed window beats the "
                  f"{self.w_percentile.value}th percentile of controls.")

    def _draw_followed(self):
        """The chosen front's curtains with the followed path drawn on."""
        from hiinet import depth_reach, profiles as P
        date, label = self.w_frontdate.value, self.w_front.value
        if not label or date not in self._dates:
            return
        sigma0, mld, x, dx_km, Z = _front_curtains(self.chunk, date,
                                                   int(label))
        if not len(sigma0):
            return
        limit = depth_reach.threshold(self._sides, self.w_percentile.value)
        sharp = P.sharpness(sigma0, x)
        step = sigma0[:, :, 2 * P.HALF:] - sigma0[:, :, :-2 * P.HALF]
        reach, above = depth_reach.reach(sharp["step_track"], Z, limit)
        self._followed.object = profile_figures.figure_followed(
            sigma0, step / limit[None, :, None], x * dx_km,
            x[P.HALF:-P.HALF] * dx_km, Z,
            path_km=sharp["x_track"] * dx_km, half_km=P.HALF * dx_km,
            reach=reach, above=above, mld=mld, zmax=self.w_zmax.value,
            title=f"Front {label} on {date}: its transects, in order along "
                  "the front.")

    def _draw_curtains(self, field):
        from hiinet import profiles as P
        mean = P.merge_composites(self._comps)
        Z = self._sides[0]["Z"].values
        show = "sigma0" if field == "N2" else field
        panels = []
        for c in [*self.w_clusters.value, CONTROL_CLUSTER]:
            if c in mean:
                name = "controls" if c == CONTROL_CLUSTER else _name(c)
                panels.append((name, mean[c][show], mean[c]["sigma0"]))
        self._curtains.object = profile_figures.figure_composites(
            panels, self._x_km, Z, field_label=FIELD_LABELS[show],
            zmax=self.w_zmax.value,
            title="Mean curtain per cluster. Contours are sigma0.")

    # -- layout ----------------------------------------------------------

    def view(self):
        return pn.Column(
            pn.pane.Markdown("## Litterbox: profiles"),
            pn.Row(self.w_tile, self.w_find),
            pn.Row(self.w_dates, self.w_width, self.w_load),
            self._status,
            pn.Row(self.w_field, self.w_what, self.w_axis, self.w_group),
            pn.Row(self.w_clusters, self.w_frontdate, self.w_front),
            pn.Row(self.w_zmax, self.w_percentile, self.w_draw),
            pn.pane.Markdown("### Profiles"),
            self._profiles,
            pn.pane.Markdown("### Depth reach"),
            self._reach,
            pn.pane.Markdown("### One front: how it is followed down"),
            self._followed,
            pn.pane.Markdown("### Mean curtains"),
            self._curtains,
            sizing_mode="stretch_width",
        )


def page():
    return ProfilesPage().view()
