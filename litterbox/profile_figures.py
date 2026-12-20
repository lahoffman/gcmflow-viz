"""Matplotlib figures for the profiles page."""

import numpy as np
from matplotlib.figure import Figure

from litterbox import colors

GRAY = "#757575"
ALONG = ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725")


def _band(ax, y, stats, color, label=None, shade=True, **line):
    p50, p10, p90 = stats
    if shade:
        ax.fill_betweenx(y, p10, p90, color=color, alpha=0.15, lw=0)
    ax.plot(p50, y, color=color, lw=1.6, label=label, **line)


def figure_profiles(panels, y, *, xlabel, ylabel, marks=(), vmarks=(0,),
                    title="", figsize=(15, 5.5)) -> Figure:
    """Five profile panels sharing both axes.

    Args:
        panels: list of (panel title, [(label, (p50, p10, p90), colour,
            shade), ...]).
        y: the vertical coordinate of every profile.
        marks: (y value, label) horizontal reference lines.
        vmarks: x values of vertical reference lines.
    """
    fig = Figure(figsize=figsize, constrained_layout=True)
    axes = fig.subplots(1, len(panels), sharex=True, sharey=True)
    for ax, (name, lines) in zip(np.atleast_1d(axes), panels):
        for label, stats, color, shade in lines:
            _band(ax, y, stats, color, label, shade)
        for value, _ in marks:
            ax.axhline(value, color="black", lw=0.8, ls=":")
        for value in vmarks:
            ax.axvline(value, color="black", lw=0.5)
        ax.set_title(name, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        if lines:
            ax.legend(frameon=False, fontsize=7, loc="lower right")
        else:
            ax.text(0.5, 0.5, "nothing selected", transform=ax.transAxes,
                    ha="center", color=GRAY)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel(ylabel)
    first.invert_yaxis()
    fig.supxlabel(xlabel, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig


def _steps(ax, groups, column, bins):
    """Step histograms (fraction of fronts); the last bin holds the rest."""
    for name, table, color in groups:
        v = table[column].to_numpy(float)
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        inside = np.clip(v, bins[0], bins[-1] - 1e-9)
        share = np.histogram(inside, bins)[0] / v.size
        ax.stairs(share, bins, color=color, lw=1.6,
                  label=f"{name} (n={v.size}, median {np.median(v):.3g})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7)


def figure_reach(groups, split, *, Z, limit, title="") -> Figure:
    """Depth-reach histograms and the threshold they rest on.

    Args:
        groups: [(name, per-front table, colour)] for panels (a) and (c).
        split: the same for panel (b), by cluster or by month.
        Z: (k) depths, negative down.
        limit: (k) sharpness a transect must beat at each level.
    """
    fig = Figure(figsize=(15, 4.2), constrained_layout=True)
    a, b, c, d = fig.subplots(1, 4, width_ratios=(3, 3, 3, 1.4))
    ratio = np.linspace(0, 6, 25)
    metres = np.concatenate([[0.0], -np.asarray(Z, float)]) + 1e-6
    _steps(a, groups, "reach_over_mld", ratio)
    _steps(b, split or groups[1:], "reach_over_mld", ratio)
    _steps(c, groups, "reach", metres)
    for ax in (a, b):
        ax.axvline(1, color="black", lw=0.8, ls=":")
        ax.set_xlabel("depth reach / mixed-layer depth (6 = 6 or more)")
    a.set_ylabel("fraction of fronts")
    a.set_title("(a) fronts and controls", fontsize=10, loc="left")
    b.set_title("(b) split", fontsize=10, loc="left")
    c.set_title("(c) in metres", fontsize=10, loc="left")
    c.set_xlabel("depth reach (m)")
    d.plot(limit, -np.asarray(Z, float), color="black", lw=1.2)
    d.invert_yaxis()
    d.set_title("(d) threshold", fontsize=10, loc="left")
    d.set_xlabel("density change\nto beat (kg/m³)")
    d.set_ylabel("depth (m)")
    d.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    return fig


def figure_followed(sigma0, ratio, x_km, centre_km, Z, *, path_km, half_km,
                    reach, above, mld, zmax=None, title="") -> Figure:
    """One front's transects with the followed window drawn on each.

    Top row: density, with isopycnals. Bottom row: what is being followed,
    the density change across a window centred at each point, divided by
    what controls show at that depth (above 1 counts as a front).

    Args:
        sigma0: (transect, k, x) curtains, lighter side first.
        ratio: (transect, k, x') window density change over the threshold.
        path_km: (transect, k) centre of the followed window.
        half_km: half the window width.
        reach: (transect) depth reach (m).
        above: (transect, k) True where the followed window beats the
            threshold.
        mld: (transect) mixed-layer depth (m).
    """
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    n = len(sigma0)
    fig = Figure(figsize=(3.4 * n + 1.2, 8.2), constrained_layout=True)
    axes = fig.subplots(2, n, sharex=True, sharey=True, squeeze=False)
    depth = -np.asarray(Z, float)
    lo, hi = np.nanpercentile(sigma0, [1, 99])
    levels = np.unique(np.round(np.linspace(lo, hi, 12), 2))
    IN, OUT = "#00e5ff", "white"
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=3)
    meshes = [None, None]
    for t in range(n):
        top, low = axes[0, t], axes[1, t]
        meshes[0] = top.pcolormesh(x_km, depth, sigma0[t], vmin=lo, vmax=hi,
                                   cmap="viridis", shading="nearest")
        top.contour(x_km, depth, sigma0[t], levels=levels, colors="black",
                    linewidths=0.6)
        meshes[1] = low.pcolormesh(centre_km, depth, ratio[t], norm=norm,
                                   cmap="RdGy_r", shading="nearest")
        counted = above[t] & (depth <= reach[t])
        for ax in (top, low):
            for edge in (-half_km, half_km):
                ax.plot(path_km[t] + edge, depth, color=OUT, lw=1, ls="--")
                ax.plot(np.where(counted, path_km[t] + edge, np.nan), depth,
                        color=IN, lw=2.2)
            ax.axvline(0, color="white", lw=0.8, ls=":")
            ax.axhline(mld[t], color="#ff9f1c", lw=1.2)
            ax.axhline(reach[t], color=IN, lw=1.2, ls="-.")
        top.set_title(f"transect {t + 1}: reach {reach[t]:.0f} m, mixed "
                      f"layer {mld[t]:.0f} m", fontsize=9, loc="left")
    axes[0, 0].set_ylabel("depth (m)")
    axes[1, 0].set_ylabel("depth (m)")
    axes[0, 0].set_ylim(zmax or depth.max(), 0)
    fig.colorbar(meshes[0], ax=list(axes[0]), shrink=0.9,
                 label="density, sigma0 (kg/m³), with isopycnals")
    fig.colorbar(meshes[1], ax=list(axes[1]), shrink=0.9, extend="max",
                 label="density change across a 6-cell window centred "
                       "here,\ndivided by what controls show at this depth "
                       "(red = a front)")
    fig.legend(handles=[
        Line2D([], [], color=IN, lw=2.2, label="followed window where it "
               "counts as a front"),
        Line2D([], [], color="gray", lw=1, ls="--", label="followed window "
               "where it does not"),
        Line2D([], [], color=IN, lw=1.2, ls="-.", label="depth reach"),
        Line2D([], [], color="#ff9f1c", lw=1.2, label="mixed-layer depth"),
        Line2D([], [], color="gray", lw=0.8, ls=":", label="surface front"),
    ], loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("cross-front distance (km),\nlighter side on the left",
                      fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig


def figure_composites(panels, x_km, Z, *, field_label, title="",
                      zmax=None) -> Figure:
    """Mean curtain per group: a field in colour, sigma0 as contours.

    Args:
        panels: list of (panel title, field (k, x), sigma0 (k, x)).
        x_km: cross-front distance of each column.
        Z: depth of each level, negative down.
        zmax: deepest depth to draw (positive m), or None for all.
    """
    fig = Figure(figsize=(4.2 * max(len(panels), 1), 4.6),
                 constrained_layout=True)
    if not panels:
        return fig
    axes = np.atleast_1d(fig.subplots(1, len(panels), sharex=True,
                                      sharey=True))
    stack = np.concatenate([np.ravel(f) for _, f, _ in panels])
    lo, hi = np.nanpercentile(stack, [2, 98])
    depth = -np.asarray(Z)
    mesh = None
    for ax, (name, field, sigma0) in zip(axes, panels):
        mesh = ax.pcolormesh(x_km, depth, field, vmin=lo, vmax=hi,
                             cmap="viridis", shading="nearest")
        levels = np.round(np.linspace(np.nanmin(sigma0), np.nanmax(sigma0),
                                      10), 2)
        cs = ax.contour(x_km, depth, sigma0, levels=np.unique(levels),
                        colors="black", linewidths=0.7)
        ax.clabel(cs, fontsize=6, fmt="%.2f")
        ax.axvline(0, color="white", lw=0.8)
        ax.set_title(name, fontsize=10, loc="left")
    axes[0].set_ylabel("depth (m)")
    axes[0].set_ylim(zmax or depth.max(), 0)
    fig.supxlabel("cross-front distance (km), lighter side on the left",
                  fontsize=10)
    fig.colorbar(mesh, ax=list(axes), label=field_label, shrink=0.9)
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig
