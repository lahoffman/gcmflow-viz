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
                "salt": "salinity", "N2": "N² (s⁻²)",
                "gradb": "|∇b| (s⁻²)"}
CONTRAST, SIDES = "cross-front contrast", "light and dense sides"
DOWN = "the field, straight down from the surface front"
TILT = "the field, following the front as it tilts"
WD_BX = "front sharpness (Whalen and Drushka, only where found)"
WD_WIDTH = "front width (Whalen and Drushka, only where found)"
GB_TRACK = "|∇b| at the followed front, every depth"
GB_BX = "front sharpness |∇b| (gradb2, only where found)"
GB_WIDTH = "front width (gradb2, only where found)"
GB_AT = "where the followed front is"
GB_RI = "inverse Richardson number at the followed front"
ISO_DT = "temperature contrast along isopycnals, across the front"
#: What to plot -> the hiinet quantities behind it, with a legend suffix.
QUANTITIES = {
    DOWN: [("front", "")],
    TILT: [("track", "")],
    CONTRAST: [("contrast", "")],
    SIDES: [("light", " light"), ("dense", " dense")],
    WD_BX: [("wd_bx", "")],
    WD_WIDTH: [("wd_width", "")],
    GB_TRACK: [("gb_bx_track", "")],
    GB_BX: [("gb_bx", "")],
    GB_WIDTH: [("gb_width", "")],
    GB_AT: [("gb_x_track", "")],
    GB_RI: [("gb_ri_track", "")],
    ISO_DT: [("iso_dT", "")],
}
NEEDS_GRADB2 = (GB_TRACK, GB_BX, GB_WIDTH, GB_AT, GB_RI)
SHARPNESS = (WD_BX, WD_WIDTH, ISO_DT) + NEEDS_GRADB2
TEST_FIXED = "|∇b| above 5e-8 s⁻² (Siegelman 2020)"
TEST_RI = "inverse Richardson number above 0.25 (Ri below 4)"
TEST_SPICE = "temperature contrast along isopycnals beats controls"
TEST_GRADB2 = "gradb2 beats the surface detector's percentile"
NO_GRADB2 = ("Some loaded dates have no gradb2 yet. Run "
             "`python -m hiinet.curtain_fields <tile>` first.")
TEST_WD = "a Whalen and Drushka front is found"
TEST_CONTROLS = "density change beats controls"
FOLLOWING = (
    "**What the dashed lines are.** They are a search window, not a "
    "measurement. Starting at the surface front, at each deeper level the "
    "window shifts at most two cells sideways to wherever the horizontal "
    "buoyancy gradient is largest, so a front that slopes with depth is not "
    "lost. The front itself (cyan) is then measured inside that window at "
    "each depth.")
BY_CLUSTER, BY_MONTH = "by cluster", "by month"
BY_COLUMN = "by Winter Water"
DEPTHS = """**Two depths, each measured against the front's own surface
strength** (the mean |∇b| in its top 20 m), the way a mixed-layer depth is
measured against the surface density. *Core depth* is how far the strong
surface front runs down without a break (|∇b| above half its surface value).
*Depth with gaps* is the deepest level still elevated (above a quarter of the
surface value, within 10 cells of the front), provided the front is elevated
over at least half of the water above it. Points on the dashed line end at
the mixed-layer base. Colours follow the *by cluster / by month / by Winter
Water* switch."""
COLUMN_COLORS = ("#b2182b", "#2166ac", "#8c8c8c")
COLUMNS = """**Water column under the front.** Winter Water is the cold layer
(below 2 °C) found between 100 and 300 m. It is looked for 5 to 25 km from
the front on each side. *Two columns* means it lies under one side only, so
the front separates two water masses. *One column* means it lies under both,
so the front rides on a single water mass."""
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
    depths = None
    if "gradb2" in ds:
        from hiinet import front_depth
        depths = front_depth.table(ds, date)
    return side, comp, x_km, depths


@lru_cache(maxsize=4)
def _front_table(chunk: str):
    """The tile's saved per-front depth table (hiinet.front_depth)."""
    from hiinet import front_depth
    return front_depth.read(chunk, "fronts")


@lru_cache(maxsize=32)
def _front_curtains(chunk: str, date: str, label: int):
    """sigma0 curtains, mixed-layer depth and spacing of one front."""
    from hiinet import curtains
    ds = curtains.open_date(chunk, date)
    rows = np.nonzero((ds["kind"].values == FRONT)
                      & (ds["label"].values == label))[0]
    from hiinet import fronts_gradb2
    gradb2 = limit = None
    if "gradb2" in ds:
        limit = fronts_gradb2.limit_of(ds)
        gradb2 = ds["gradb2"].isel(transect=rows).values
    ds = ds[["sigma0", "theta", "mld", "dx_km", "lat"]].isel(
        transect=rows).load()
    return (ds["sigma0"].values, np.nanmean(ds["mld"].values, axis=1),
            ds["x"].values, float(np.nanmedian(ds["dx_km"].values)),
            ds["Z"].values, gradb2, limit, ds["theta"].values,
            ds["lat"].values)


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


class _Values:
    """Stands in for a DataArray where only .values is read."""

    def __init__(self, values):
        self.values = values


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
            options=[BY_CLUSTER, BY_MONTH, BY_COLUMN], button_type="default")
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
        self.w_test = pn.widgets.Select(
            name="A depth counts as a front when", width=430,
            options=[TEST_FIXED, TEST_RI, TEST_SPICE, TEST_GRADB2,
                     TEST_CONTROLS, TEST_WD],
            value=TEST_FIXED)
        self.w_draw = pn.widgets.Button(name="Draw", width=110,
                                        button_type="primary")

        self._status = pn.pane.Markdown(
            "Pick a tile and press *Find dates*, choose dates, then *Load*.")
        fig = dict(tight=False, format="png", dpi=110,
                   sizing_mode="stretch_width")
        self._profiles = pn.pane.Matplotlib(**fig)
        self._curtains = pn.pane.Matplotlib(**fig)
        self._reach = pn.pane.Matplotlib(**fig)
        self._exceed = pn.pane.Matplotlib(**fig)
        self._season = pn.pane.Matplotlib(**fig)
        self._scatter = pn.pane.Matplotlib(**fig)
        self._depths = []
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
        sides, comps, tables = [], [], []
        for n, date in enumerate(dates, start=1):
            self._status.object = f"Reading {n} of {len(dates)}: {date}…"
            try:
                side, comp, self._x_km, depths = _date(
                    self.chunk, date, WIDTHS[self.w_width.value])
                tables.append(depths)
            except Exception as exc:                        # noqa: BLE001
                self._fail(f"Reading {date}", exc)
                return
            sides.append(side)
            comps.append(comp)
        self._sides, self._comps, self._dates = sides, comps, dates
        self._depths = [t for t in tables if t is not None]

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
        if not self._has_gradb2() and self.w_test.value in (
                TEST_GRADB2, TEST_FIXED, TEST_RI):
            self.w_test.value = TEST_SPICE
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
        needs = what in NEEDS_GRADB2 or field == "gradb"
        if needs and not self._has_gradb2():
            self._status.object = NO_GRADB2
            return
        if field == "gradb" and what in (CONTRAST, SIDES):
            self._status.object = ("|∇b| is only drawn at the front. Choose "
                                   "one of the two *the field* quantities.")
            return
        try:
            if what in SHARPNESS:
                field = "sigma0"
            panels, y, marks = profile_panels(
                self._sides, field, what, axis, list(self.w_clusters.value),
                front, group=self.w_group.value, dates=self._dates)
            xlabel, vmarks = {
                DOWN: (FIELD_LABELS[field] + ", straight down from the "
                       "surface front", ()),
                TILT: (FIELD_LABELS[field] + ", along the path that follows "
                       "the front down", ()),
                CONTRAST: ("dense minus light, " + FIELD_LABELS[field], (0,)),
                SIDES: (FIELD_LABELS[field], ()),
                WD_BX: ("buoyancy gradient across the followed front "
                        "(s⁻²), where one is found", ()),
                WD_WIDTH: ("width of the followed front (km), where one is "
                           "found", ()),
                GB_TRACK: ("horizontal buoyancy gradient |∇b| at the "
                           "followed front (s⁻²), no threshold applied",
                           ()),
                GB_BX: ("|∇b| across the front (s⁻²), where gradb2 passes "
                        "the threshold", ()),
                GB_WIDTH: ("width of the front (km), where gradb2 passes "
                           "the threshold", ()),
                GB_RI: ("inverse Richardson number |∇b|²/(f²N²) at the "
                        "followed front", (0.25,)),
                ISO_DT: ("temperature difference across the front along an "
                         "isopycnal (°C)", (0,)),
                GB_AT: ("offset of the followed front from its surface "
                        "position (cells, positive toward the dense side)",
                        (0,)),
            }[what]
            self._profiles.object = profile_figures.figure_profiles(
                panels, y, xlabel=xlabel, vmarks=vmarks,
                ylabel=("depth / mixed-layer depth" if axis == BY_MLD
                        else "depth (m)"),
                marks=marks,
                title=f"{self.chunk}, {len(self._dates)} dates. Lines are "
                      "medians, shading is the 10th to 90th percentile.")
            self._draw_reach()
            self._draw_scatter()
            self._draw_exceedance()
            self._draw_followed()
            self._draw_curtains(field)
        except Exception as exc:                            # noqa: BLE001
            self._fail("Drawing", exc)

    def _draw_reach(self):
        """Histograms of depth reach, one value per front."""
        import pandas as pd
        from hiinet import depth_reach
        test, limit, rule = self._test()
        table = pd.concat([depth_reach.per_front(s, limit, d, test)
                           for s, d in zip(self._sides, self._dates)])
        Z = self._sides[0]["Z"].values
        found = []
        for name, kind, color in (("controls", False, profile_figures.GRAY),
                                  ("fronts", True, "black")):
            hits = np.concatenate([
                depth_reach.counts(s, test, limit)[
                    (s["kind"].values == FRONT) == kind]
                for s in self._sides])
            found.append((name, hits.mean(axis=0), color))
        front = table["kind"] == FRONT
        clusters = list(self.w_clusters.value)
        groups = [("controls", table[~front], profile_figures.GRAY),
                  ("fronts", table[front], "black")]
        chosen = table[front & (table["cluster"].isin(clusters)
                                if clusters else True)]
        from hiinet import water_column
        kinds = list(zip(water_column.KINDS, COLUMN_COLORS))
        if self.w_group.value == BY_COLUMN and "column" in table:
            split = [(kind.split(" (")[0], chosen[chosen["column"] == kind],
                      color) for kind, color in kinds]
        elif self.w_group.value == BY_MONTH:
            split = [(m, chosen[chosen["date"].str[:7] == m],
                      MONTH_COLORS[int(m[5:7]) - 1])
                     for m in sorted(set(chosen["date"].str[:7]))]
        else:
            split = [(_name(c), table[front & (table["cluster"] == c)],
                      colors.color(c)) for c in clusters]
        self._reach.object = profile_figures.figure_reach(
            groups, split, Z=Z, found=found,
            title=f"{self.chunk}, {len(self._dates)} dates. One value per "
                  f"front (median of its transects). {rule}")
        self._season.object = None if "column" not in table else (
            profile_figures.figure_season(
                chosen, kinds, [(c, _name(c)) for c in clusters],
                title=f"{self.chunk}, {len(self._dates)} dates, "
                      f"{'chosen clusters' if clusters else 'all fronts'}. "
                      f"{rule}"))

    def _draw_scatter(self):
        """Front depth against mixed-layer depth, one point per front."""
        import pandas as pd
        from hiinet import front_depth, water_column
        try:
            fronts = _front_table(self.chunk)
            source = (f"{fronts['date'].nunique()} dates, measured along "
                      "the whole length of each front")
        except Exception:                                   # noqa: BLE001
            if not self._depths:
                self._scatter.object = None
                return
            fronts = front_depth.per_front(pd.concat(self._depths))
            source = (f"{len(self._depths)} loaded dates, from five sections "
                      "per front (run hiinet.front_depth for the full "
                      "version)")
        clusters = list(self.w_clusters.value)
        if clusters:
            fronts = fronts[fronts["cluster"].isin(clusters)]
        how = self.w_group.value
        if how == BY_COLUMN:
            groups = [(kind.split(" (")[0], fronts[fronts["column"] == kind],
                       color) for kind, color in zip(water_column.KINDS,
                                                     COLUMN_COLORS)]
        elif how == BY_MONTH:
            month = fronts["date"].str[:7]
            groups = [(m, fronts[month == m], MONTH_COLORS[int(m[5:7]) - 1])
                      for m in sorted(set(month))]
        else:
            groups = [(_name(c), fronts[fronts["cluster"] == c],
                       colors.color(c)) for c in sorted(set(fronts["cluster"]))]
        self._scatter.object = profile_figures.figure_depth_scatter(
            groups, floor=-float(self._sides[0]["Z"].values[-1]),
            title=f"{self.chunk}, {source}. {len(fronts)} fronts, one "
                  "point each (mean along the front).")

    def _draw_exceedance(self):
        """How often |∇b| at the front exceeds each value, in two layers."""
        from hiinet import connected
        if not self._has_gradb2():
            self._exceed.object = None
            return
        clusters = list(self.w_clusters.value)

        def curves(pick):
            both = []
            for name in ("exc_within", "exc_below"):
                total = sum(s[name].values[pick(s)].sum(axis=0)
                            for s in self._sides)
                both.append((connected.exceedance(total), int(total.sum())))
            return both

        front = lambda s: s["kind"].values == FRONT              # noqa: E731
        first = [("controls", profile_figures.GRAY,
                  curves(lambda s: ~front(s))),
                 ("fronts", "black", curves(front))]
        second = [(_name(c), colors.color(c), curves(
            lambda s, c=c: front(s) & (s["cluster"].values == c)))
            for c in clusters]
        self._exceed.object = profile_figures.figure_exceedance(
            first, second, connected.EDGES, mark=connected.BX_MIN,
            title=f"{self.chunk}, {len(self._dates)} dates. Points within "
                  "3 cells of the followed front, at every depth in each "
                  "layer.")

    def _has_gradb2(self) -> bool:
        return all("gb_bx" in side for side in self._sides)

    def _test(self):
        """(test, threshold, one-sentence rule) for the depth reach."""
        from hiinet import connected, depth_reach, fronts_gradb2
        choice = self.w_test.value
        if choice in (TEST_GRADB2, TEST_FIXED, TEST_RI) and not self._has_gradb2():
            raise ValueError(NO_GRADB2)
        if choice == TEST_FIXED:
            return depth_reach.FIXED, None, (
                "A level counts when |∇b| in the followed window exceeds "
                f"{connected.BX_MIN:g} s⁻².")
        if choice == TEST_RI:
            return depth_reach.RI, None, (
                "A level counts when the inverse Richardson number in the "
                f"followed window exceeds {connected.RI_MIN}.")
        if choice == TEST_SPICE:
            return (depth_reach.SPICE,
                    depth_reach.threshold(self._sides, self.w_percentile.value,
                                          "iso_dT"),
                    "A level counts when the temperature contrast across "
                    "the front along an isopycnal beats the "
                    f"{self.w_percentile.value}th percentile of controls.")
        if choice == TEST_GRADB2:
            return depth_reach.GRADB2, None, (
                "A level counts when gradb2 in the followed window exceeds "
                f"the tile's {fronts_gradb2.PERCENTILE:.0f}th percentile at "
                "that depth.")
        if self.w_test.value == TEST_WD:
            return depth_reach.WD, None, (
                "A level counts when the followed window holds a front by "
                "the Whalen and Drushka definition.")
        return (depth_reach.CONTROLS,
                depth_reach.threshold(self._sides, self.w_percentile.value),
                "A level counts when the density change across the followed "
                f"window beats the {self.w_percentile.value}th percentile "
                "of controls.")

    def _draw_followed(self):
        """The chosen front's curtains with the followed path drawn on."""
        from hiinet import connected, depth_reach, fronts_wd, profiles as P
        date, label = self.w_frontdate.value, self.w_front.value
        if not label or date not in self._dates:
            return
        sigma0, mld, x, dx_km, Z, gradb2, gb_limit, theta, lat = \
            _front_curtains(self.chunk, date, int(label))
        if not len(sigma0):
            return
        test, limit, _ = self._test()
        sharp = P.sharpness(sigma0, x)
        path = sharp["x_track"] * dx_km
        if test in (depth_reach.GRADB2, depth_reach.FIXED, depth_reach.RI):
            from hiinet import fronts_gradb2
            spacing = np.full(len(sigma0), dx_km)
            follow = fronts_gradb2.follow(gradb2, x)
            levels = len(Z)
            if test == depth_reach.GRADB2:
                tested, bar = gradb2, gb_limit
                label_ratio = ("gradb2 divided by the tile's "
                               f"{fronts_gradb2.PERCENTILE:.0f}th percentile "
                               "at this depth\n(red = counts as part of a "
                               "front)")
            elif test == depth_reach.FIXED:
                tested = gradb2
                bar = np.full(levels, connected.BX_MIN ** 2)
                label_ratio = ("gradb2 divided by (5e-8 s⁻²)²\n"
                               "(red = counts as part of a front)")
            else:
                tested = connected.inverse_richardson(sigma0, gradb2, Z, lat)
                bar = np.full(levels, connected.RI_MIN)
                label_ratio = ("inverse Richardson number divided by 0.25\n"
                               "(red = counts as part of a front)")
            gb = fronts_gradb2.fronts(tested, x, bar, spacing, at=follow)
            above = np.isfinite(gb["width"])
            path = gb["x_track"] * dx_km
            left = (gb["first"] - 0.5) * dx_km
            right = (gb["last"] + 0.5) * dx_km
            ratio, at = tested / bar[None, :, None], x * dx_km
        elif test == depth_reach.SPICE:
            from hiinet import fronts_gradb2
            if gradb2 is not None:
                follow = fronts_gradb2.follow(gradb2, x)
            else:
                follow = (np.nan_to_num(sharp["x_track"]) - x[0]).astype(int)
            contrast = connected.isopycnal_contrast(sigma0, theta, follow,
                                                    P.HALF)
            above = np.nan_to_num(contrast, nan=-np.inf) >= limit[None, :]
            path = x[follow] * dx_km
            left, right = path - P.HALF * dx_km, path + P.HALF * dx_km
            anomaly = theta - np.nanmean(theta, axis=2, keepdims=True)
            ratio, at = 1 + anomaly, x * dx_km
            label_ratio = ("temperature anomaly from the transect mean at "
                           "each depth (°C, plus 1)\n(red = warm side, "
                           "gray = cold side)")
        elif test == depth_reach.WD:
            spacing = np.full(len(sigma0), dx_km)
            found = fronts_wd.fronts(sigma0, spacing,
                                     sharp["x_track"] - x[0], P.HALF)
            above = np.isfinite(found["bx"])
            left = (found["first"] + x[0]) * dx_km
            right = (found["last"] + x[0]) * dx_km
            slope = np.diff(sigma0, axis=2) / (dx_km * 1e3)
            ratio, at = slope / fronts_wd.GRADIENT, (x[:-1] + 0.5) * dx_km
            label_ratio = ("density gradient between neighbouring points,\n"
                           "divided by the Whalen and Drushka minimum "
                           "(red = can be part of a front)")
        else:
            above = depth_reach.counts(
                {"sigma0_step_track": _Values(sharp["step_track"])}, test,
                limit)
            left, right = path - P.HALF * dx_km, path + P.HALF * dx_km
            step = sigma0[:, :, 2 * P.HALF:] - sigma0[:, :, :-2 * P.HALF]
            ratio, at = step / limit[None, :, None], x[P.HALF:-P.HALF] * dx_km
            label_ratio = ("density change across a 6-cell window centred "
                           "here,\ndivided by what controls show at this "
                           "depth (red = a front)")
        self._followed.object = profile_figures.figure_followed(
            sigma0, ratio, x * dx_km, at, Z, path_km=path,
            half_km=P.HALF * dx_km, left_km=left, right_km=right,
            reach=depth_reach.reach_of(above, Z), above=above, mld=mld,
            zmax=self.w_zmax.value, ratio_label=label_ratio,
            title=f"Front {label} on {date}: its transects, in order along "
                  "the front.")

    def _draw_curtains(self, field):
        from hiinet import profiles as P
        mean = P.merge_composites(self._comps)
        Z = self._sides[0]["Z"].values
        show = "sigma0" if field in ("N2", "gradb") else field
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
            pn.Row(self.w_zmax, self.w_draw),
            pn.Row(self.w_test, self.w_percentile),
            pn.pane.Markdown("### Profiles"),
            self._profiles,
            pn.pane.Markdown("### Front depth against mixed-layer depth"),
            pn.pane.Markdown(DEPTHS),
            self._scatter,
            pn.pane.Markdown("### Depth reach"),
            self._reach,
            pn.pane.Markdown("### Depth reach through the year, by the "
                             "water column underneath"),
            pn.pane.Markdown(COLUMNS),
            self._season,
            pn.pane.Markdown("### How often |∇b| at the front exceeds a "
                             "value"),
            self._exceed,
            pn.pane.Markdown("### One front: how it is followed down"),
            pn.pane.Markdown(FOLLOWING),
            self._followed,
            pn.pane.Markdown("### Mean curtains"),
            self._curtains,
            sizing_mode="stretch_width",
        )


def page():
    return ProfilesPage().view()
