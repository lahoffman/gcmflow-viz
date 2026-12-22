"""One big figure for one front: a row per property, three views per row."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib import patheffects
from matplotlib.colors import TwoSlopeNorm

FONT = 14
MLD_COLOR, CUT_COLOR, AXIS_COLOR = "white", "#ff00c8", "black"
_HALO = [patheffects.withStroke(linewidth=4, foreground="black")]
_WHITE_HALO = [patheffects.withStroke(linewidth=4, foreground="white")]


def _scale(row):
    """Colour scaling for a row: its own norm, or plain limits."""
    if row.get("norm") is not None:
        return {"norm": row["norm"]}
    return {"vmin": row["clim"][0], "vmax": row["clim"][1]}


def _plan(ax, row, g):
    mesh = ax.pcolormesh(g["lon"], g["lat"], row["plan"], cmap=row["cmap"],
                         shading="nearest", rasterized=True, **_scale(row))
    ax.plot(*g["axis_ll"].T, color=AXIS_COLOR, lw=2.2,
            path_effects=_WHITE_HALO)
    ax.plot(*g["cut_ll"].T, color=CUT_COLOR, lw=2.6, path_effects=_HALO)
    ax.plot(*g["cut_ll"][0], marker="o", ms=9, color=CUT_COLOR,
            mec="black")
    for n, (lon, lat) in enumerate(g["points_ll"], start=1):
        ax.plot(lon, lat, marker="o", ms=11, color="white", mec="black")
        ax.annotate(str(n), (lon, lat), ha="center", va="center",
                    fontsize=FONT - 5)
    ax.set_aspect(1 / np.cos(np.deg2rad(np.nanmean(g["lat"]))))
    ax.set_xlim(*g["plan_xlim"])
    ax.set_ylim(*g["plan_ylim"])
    return mesh


def _section(ax, x, depth, field, sigma0, mld, row, g, mark):
    mesh = ax.pcolormesh(x, depth, field, cmap=row["cmap"],
                         shading="nearest", rasterized=True, **_scale(row))
    if len(g["levels"]):
        ax.contour(x, depth, sigma0, levels=g["levels"], colors="black",
                   linewidths=0.9)
    ax.plot(x, mld, color=MLD_COLOR, lw=2.4, ls="--", path_effects=_HALO)
    ax.axvline(mark, color=CUT_COLOR, lw=2.0, path_effects=_HALO)
    ax.set_ylim(g["zmax"], 0)
    ax.set_xlim(np.nanmin(x), np.nanmax(x))
    return mesh


def figure_sheet(rows, g, *, title="") -> Figure:
    """The front sheet.

    Args:
        rows: one dict per property with label, cmap, clim (or norm, a
            matplotlib norm that replaces clim) and the three
            views: plan (J, I), along (K, L), across (K, M); or `error`,
            a message to show in place of the row.
        g: geometry shared by every row: depth (K, positive m), zmax,
            lon / lat (J, I), plan_xlim, plan_ylim, plan_depth,
            axis_ll (L, 2), cut_ll (M, 2, lighter end first), points_ll,
            along_km (L), across_km (M), mark_km, sigma_along (K, L),
            sigma_across (K, M), mld_along (L), mld_across (M), levels.
    """
    n = len(rows)
    fig = Figure(figsize=(26, 4.6 * n + 2.0))
    grid = fig.add_gridspec(
        n, 4, width_ratios=(1.0, 1.7, 1.25, 0.045), hspace=0.32, wspace=0.2,
        left=0.055, right=0.94, top=1 - 1.7 / (4.6 * n + 2.0),
        bottom=0.9 / (4.6 * n + 2.0))
    heads = (f"(a) plan view at {g['plan_depth']:.0f} m",
             "(b) along the front (main axis)",
             "(c) across the front, lighter side on the left")
    for r, row in enumerate(rows):
        axes = [fig.add_subplot(grid[r, c]) for c in range(3)]
        cax = fig.add_subplot(grid[r, 3])
        for ax in axes:
            ax.tick_params(labelsize=FONT - 1)
        if r == 0:
            for ax, head in zip(axes, heads):
                ax.set_title(head, fontsize=FONT + 2, loc="left", pad=10)
        if row.get("error"):
            for ax in axes:
                ax.set_axis_off()
            cax.set_axis_off()
            axes[1].text(0.0, 0.5, f"{row['label']}\nnot drawn: "
                         f"{row['error']}", fontsize=FONT,
                         transform=axes[1].transAxes, va="center")
            continue
        _plan(axes[0], row, g)
        _section(axes[1], g["along_km"], g["depth"], row["along"],
                 g["sigma_along"], g["mld_along"], row, g, g["mark_km"])
        mesh = _section(axes[2], g["across_km"], g["depth"], row["across"],
                        g["sigma_across"], g["mld_across"], row, g, 0.0)
        axes[0].set_ylabel("latitude", fontsize=FONT)
        axes[1].set_ylabel("depth (m)", fontsize=FONT)
        axes[2].set_ylabel("depth (m)", fontsize=FONT)
        bar = fig.colorbar(mesh, cax=cax, extend="both")
        bar.set_label(row["label"], fontsize=FONT + 1)
        bar.ax.tick_params(labelsize=FONT - 1)
        if row.get("norm") is None:
            bar.formatter.set_powerlimits((-3, 4))
        elif isinstance(row["norm"], TwoSlopeNorm):
            bar.ax.set_yscale("linear")              # even steps in value
        bar.ax.yaxis.get_offset_text().set_fontsize(FONT - 1)
        if r == n - 1:
            axes[0].set_xlabel("longitude", fontsize=FONT)
            axes[1].set_xlabel("distance along the front (km)",
                               fontsize=FONT)
            axes[2].set_xlabel("distance across the front (km)",
                               fontsize=FONT)
    fig.suptitle(
        title + "\nwhite dashed in (b), (c): mixed-layer depth (0.03 kg m⁻³)   ·   "
        "black lines in (b), (c): isopycnals   ·   pink: the cross-front "
        "transect (dot = lighter end)   ·   black line in (a): the front\n"
        "primes are departures from the tile mean at each depth; w′ and "
        "w′T′ are one snapshot and include internal waves",
        fontsize=FONT + 3, x=0.055, ha="left",
        y=1 - 0.2 / (4.6 * n + 2.0))
    return fig
