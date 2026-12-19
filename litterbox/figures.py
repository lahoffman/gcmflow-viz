"""The three seasonality figures. Plain matplotlib, no web code."""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from litterbox import colors

MONTH_STARTS = [1, 32, 61, 92, 122, 153, 183, 214, 245, 275, 306, 336]
MONTHS = "JFMAMJJASOND"


def _snapshot_axis(ax, times):
    """One equal-width column per snapshot, labelled at each new month."""
    import pandas as pd

    stamps = pd.DatetimeIndex(times)
    first = [i for i in range(len(stamps))
             if i == 0 or stamps[i].month != stamps[i - 1].month]
    ax.set_xticks([i + 0.5 for i in first])
    ax.set_xticklabels([stamps[i].strftime("%b\n%Y") for i in first],
                       fontsize=8, ha="left")
    ax.set_xlim(0, len(stamps))
    ax.set_xlabel(f"snapshot ({len(stamps)}, in time order)")


def _thermal():
    """cmocean's thermal, or inferno when cmocean is not installed."""
    try:
        import cmocean
        return cmocean.cm.thermal
    except Exception:                                       # noqa: BLE001
        return "inferno"


def figure_heatmap(counts, *, normalize=True, title="",
                   figsize=(12, 7.5)) -> Figure:
    """Clusters (rows) by snapshot (columns), coloured by number of fronts.

    Args:
        counts: DataFrame from data.counts; empty cells are left blank.
        normalize: colour each row relative to that cluster's own mean, so a
            cluster's seasonal cycle shows whatever its size. False gives
            raw counts on a log scale.
    """
    fig = Figure(figsize=figsize, dpi=110, constrained_layout=True)
    ax = fig.subplots()
    order = colors.ordered(counts.index)
    if not order or counts.to_numpy().sum() == 0:
        ax.text(0.5, 0.5, "no clustered fronts here", ha="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return fig

    values = np.array(counts.loc[order], dtype=float)
    totals = values.sum(axis=1)
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            shown = values / values.mean(axis=1, keepdims=True)
        shown[values == 0] = np.nan
        mesh = ax.pcolormesh(np.arange(values.shape[1] + 1),
                             np.arange(len(order) + 1), shown,
                             cmap=_thermal(), vmin=0.5, vmax=1.5)
        fig.colorbar(mesh, ax=ax, pad=0.01, extend="both",
                     label="fronts per snapshot / that cluster's mean")
    else:
        shown = np.where(values == 0, np.nan, values)
        mesh = ax.pcolormesh(np.arange(values.shape[1] + 1),
                             np.arange(len(order) + 1), shown, cmap="viridis",
                             norm=LogNorm(vmin=1, vmax=max(np.nanmax(shown), 2)))
        fig.colorbar(mesh, ax=ax, label="fronts per snapshot", pad=0.01)

    ax.set_yticks(np.arange(len(order)) + 0.5)
    ax.set_yticklabels([f"{c}  (n={int(n):,})" for c, n in zip(order, totals)],
                       fontsize=8)
    for tick, c in zip(ax.get_yticklabels(), order):
        tick.set_color(colors.color(c))
        tick.set_fontweight("bold")
    # A line and a label wherever the group changes.
    groups = [colors.group_of(c) for c in order]
    for row, name in enumerate(groups):
        if row == 0 or name != groups[row - 1]:
            ax.axhline(row, color="black", lw=1.5)
            ax.annotate(name, (1.0, row + 0.5), xycoords=("axes fraction", "data"),
                        xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6.5, color="white",
                        bbox=dict(fc="black", ec="none", alpha=0.55, pad=1))
    ax.invert_yaxis()
    ax.set_ylabel("cluster")
    ax.set_title(title, fontsize=10)
    _snapshot_axis(ax, counts.columns)
    return fig


def figure_bars(counts, chosen, *, title="", figsize=(12, 4.2)) -> Figure:
    """One stacked bar per snapshot, one colour per chosen cluster."""
    fig = Figure(figsize=figsize, dpi=110, constrained_layout=True)
    ax = fig.subplots()
    chosen = [int(c) for c in chosen if int(c) in counts.index]
    if not chosen:
        ax.text(0.5, 0.5, "pick up to six clusters present in this region",
                ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return fig

    x = np.arange(len(counts.columns)) + 0.5
    bottom = np.zeros(len(x))
    for c in chosen:
        y = counts.loc[c].to_numpy(dtype=float)
        ax.bar(x, y, width=0.85, bottom=bottom, color=colors.color(c),
               label=f"cluster {c}", linewidth=0)
        bottom += y
    ax.set_ylabel("fronts per snapshot")
    ax.set_title(title, fontsize=10)
    ax.legend(ncols=6, fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    _snapshot_axis(ax, counts.columns)
    return fig


def seasons_cmap():
    """A year-long colour wheel: each season one hue family, December meets January.

    Blue in mid-January, green in mid-April, yellow to red in mid-July,
    purple in mid-October, and back to blue.
    """
    from matplotlib.colors import LinearSegmentedColormap

    anchors = [(15, "#2b6cb0"), (60, "#2a9d8f"), (105, "#3aa655"),
               (150, "#b5c334"), (196, "#f2b705"), (240, "#e8590c"),
               (288, "#b0306a"), (330, "#6a3fa0")]
    first, last = anchors[0], anchors[-1]
    # Close the loop: the colour at day 1 and day 366 is the same blend.
    wrap = _blend(last[1], first[1], (366 - last[0]) / (366 - last[0] + first[0]))
    stops = [(0.0, wrap)] + [(d / 366, c) for d, c in anchors] + [(1.0, wrap)]
    return LinearSegmentedColormap.from_list("seasons", stops, N=366)


def _blend(c0: str, c1: str, t: float):
    from matplotlib.colors import to_rgb
    a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    return tuple(a + (b - a) * t)


def figure_violins(panels, *, title="", row_height=3.4) -> Figure:
    """One row of violins per property: all fronts in gray, then each cluster.

    Args:
        panels: list of (label, groups), one per property. `groups` is a list
            of (name, values, colour); the first is usually "all".
    """
    n = max(len(panels), 1)
    fig = Figure(figsize=(12, row_height * n), dpi=110, constrained_layout=True)
    axes = np.atleast_1d(fig.subplots(n, 1))
    if not panels:
        axes[0].text(0.5, 0.5, "pick one or more properties", ha="center",
                     transform=axes[0].transAxes)
        axes[0].set_axis_off()
        return fig
    for ax, (label, groups) in zip(axes, panels):
        _violin_axis(ax, groups, label)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def _violin_axis(ax, groups, label):
    """Draw one property's violins on `ax`."""
    groups = [(n, np.asarray(v, dtype=float), c) for n, v, c in groups]
    groups = [(n, v[np.isfinite(v)], c) for n, v, c in groups]
    groups = [g for g in groups if g[1].size > 1]
    if not groups:
        ax.text(0.5, 0.5, "no values to show", ha="center",
                transform=ax.transAxes)
        ax.set_axis_off()
        return

    # Frame on the bulk of the first group, so a few outliers do not flatten
    # every violin; the shapes are drawn from at most 20,000 values each.
    lo, hi = np.percentile(groups[0][1], [0.5, 99.5])
    pad = 0.05 * (hi - lo or 1.0)
    rng = np.random.default_rng(0)
    drawn = []
    for _, v, _ in groups:
        v = v[(v >= lo - pad) & (v <= hi + pad)]
        if v.size > 20_000:
            v = rng.choice(v, 20_000, replace=False)
        drawn.append(v if v.size > 1 else np.array([lo, hi]))
    parts = ax.violinplot(drawn, showextrema=False, widths=0.85)
    for body, (_, _, c) in zip(parts["bodies"], groups):
        body.set_facecolor(c)
        body.set_edgecolor(c)
        body.set_alpha(0.75)
    for x, (_, v, _) in enumerate(groups, start=1):
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        ax.vlines(x, q25, q75, color="black", lw=3)
        ax.scatter([x], [q50], color="white", s=14, zorder=3, edgecolor="black",
                   linewidths=0.6)
    # The median of the first group ("all") as a reference line.
    ax.axhline(np.median(groups[0][1]), color="#888888", lw=0.8, ls="--")
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([f"{n}\n(n={v.size:,})" for n, v, _ in groups],
                       fontsize=8)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_ylabel(label)


def figure_doy_map(lon, lat, doy, *, box=None, title="", pixels=False,
                   max_points=150_000, figsize=(12, 6.2)) -> Figure:
    """Fronts on a map, coloured by day of year.

    Args:
        lon, lat, doy: one entry per front centroid (or per front pixel).
        box: (lon0, lon1, lat0, lat1) to frame, or None for the globe.
        pixels: the points are front pixels, so draw them small and square.
    """
    lon, lat, doy = (np.asarray(a) for a in (lon, lat, doy))
    note = ""
    if lon.size > max_points:
        keep = np.random.default_rng(0).choice(lon.size, max_points,
                                               replace=False)
        note = f"  (showing {max_points:,} of {lon.size:,})"
        lon, lat, doy = lon[keep], lat[keep], doy[keep]
    # Shuffle so no season is systematically drawn on top.
    order = np.random.default_rng(1).permutation(lon.size)
    lon, lat, doy = lon[order], lat[order], doy[order]

    extent = (-180, 180, -90, 90) if box is None else tuple(box)
    span = extent[1] - extent[0]
    size = 1.0 if pixels else float(np.clip(4000.0 / max(span, 1) ** 1.5, 0.5, 14))

    fig = Figure(figsize=figsize, dpi=110, constrained_layout=True)
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import cartopy.io.shapereader as shpreader
        res = "110m" if span > 60 else "50m"
        # Fetch the map data now, so a missing download fails here and the
        # plain axes below take over, instead of failing when it is drawn.
        for name in ("land", "coastline"):
            shpreader.natural_earth(resolution=res, category="physical",
                                    name=name)
        ax = fig.add_subplot(projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND.with_scale(res), facecolor="#dddddd",
                       zorder=1)
        ax.coastlines(resolution=res, linewidth=0.4, zorder=2)
        grid = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        grid.top_labels = grid.right_labels = False
        kwargs = dict(transform=ccrs.PlateCarree())
    except Exception:                                       # noqa: BLE001
        fig.clear()
        ax = fig.subplots()
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_facecolor("#f4f4f4")
        kwargs = {}

    pts = ax.scatter(lon, lat, c=doy, s=size, cmap=seasons_cmap(), vmin=1,
                     vmax=366, linewidths=0, marker="s" if pixels else "o",
                     zorder=3, rasterized=True, **kwargs)
    bar = fig.colorbar(pts, ax=ax, pad=0.01, shrink=0.85, label="month")
    bar.set_ticks([d + 15 for d in MONTH_STARTS])
    bar.set_ticklabels(list(MONTHS))
    ax.set_title(title + note, fontsize=10)
    return fig
