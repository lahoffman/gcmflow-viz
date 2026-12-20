"""Matplotlib figure for the tiles page: the year at a glance."""

import matplotlib.dates as mdates
import numpy as np
from matplotlib.figure import Figure

from litterbox import colors


def figure_year(counts, chosen, *, mld=None, now=None, title="",
                figsize=(12, 5.2)) -> Figure:
    """Mixed-layer depth (top) and stacked cluster counts (bottom) by date.

    Args:
        counts: DataFrame, rows are clusters, columns are snapshot times.
        chosen: clusters to stack.
        mld: DataFrame indexed by time with mean, p10, p90 (m), or None.
        now: time of the snapshot on the map, marked on both panels.
    """
    fig = Figure(figsize=figsize, constrained_layout=True)
    top, bottom = fig.subplots(2, 1, sharex=True,
                               gridspec_kw={"height_ratios": [1, 1.4]})
    times = list(counts.columns)

    if mld is not None and len(mld):
        top.fill_between(mld.index, mld["p10"], mld["p90"], color="#9e9e9e",
                         alpha=0.35, lw=0, label="10th to 90th percentile")
        top.plot(mld.index, mld["mean"], color="black", marker="o", ms=3,
                 lw=1.2, label="tile mean")
        top.invert_yaxis()
        top.legend(frameon=False, fontsize=8, loc="lower left")
    else:
        top.text(0.5, 0.5, "mixed-layer depth not computed yet",
                 transform=top.transAxes, ha="center", va="center",
                 color="#757575")
    top.set_ylabel("mixed-layer depth (m)")
    top.set_title(title, loc="left", fontsize=10)

    width = 2.6                                     # days
    base = np.zeros(len(times))
    for c in chosen:
        if c not in counts.index:
            continue
        n = counts.loc[c].to_numpy(dtype=float)
        bottom.bar(times, n, width=width, bottom=base, color=colors.color(c),
                   label=f"cluster {c}")
        base += n
    bottom.set_ylabel("fronts in tile")
    if chosen:
        bottom.legend(frameon=False, fontsize=8, ncols=6, loc="lower left",
                      bbox_to_anchor=(0, 1.0))

    for ax in (top, bottom):
        if now is not None:
            ax.axvline(now, color="#d32f2f", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
    bottom.xaxis.set_major_locator(mdates.MonthLocator())
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    return fig
