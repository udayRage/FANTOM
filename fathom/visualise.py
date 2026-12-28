"""Figures for partitions, patterns and parameter studies. They need matplotlib, and :func:`patternMap` plotly.

One series is always drawn in blue; further series take the next colours in a fixed order that colour-blind readers can
tell apart, and they are named in the figure.
"""

import numpy as np

from fathom.data.neighbours import _POINT

COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
INK, MUTED, GRID, AXIS, FAINT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#d4d4d4"


def _axes(size, count=1, **more):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, count, figsize=size, layout="constrained", facecolor="white", **more)
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_axisbelow(True)
    return figure, axes


def _title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=11)


def _shorten(text, length=60):
    return text if len(text) <= length else text[:length - 1] + "…"


def _join(labels, length=84):
    """The names of a pattern. If they are too long, each one is cut, but its end (the term) stays visible."""
    if len(" + ".join(labels)) > length:
        room = max(12, length // len(labels) - 3)
        labels = [x if len(x) <= room else x[:room - 9] + "…" + x[-8:] for x in labels]
    return " + ".join(labels)


def plotPartition(partition, low: float, high: float, unit: str = "", title: str = "Membership functions"):
    """The degree of every term between two values."""
    figure, ax = _axes((7, 2.8))
    x = np.linspace(low, high, 1000)
    for term, degree, colour in zip(partition.terms, partition.degrees(x).T, COLOURS):
        ax.plot(x, degree, color=colour, linewidth=2)
        middle = x[degree >= degree.max() - 1e-9].mean()
        ax.text(middle, 1.04, term, color=INK, ha="center")
    ax.set(ylim=(0, 1.15), xlim=(low, high))
    ax.set_xlabel(unit, color=MUTED)
    ax.set_ylabel("degree", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _title(ax, title)
    return figure


def plotPatterns(patterns, count: int = 10, minLength: int = 2, title: str = "Strongest patterns", rename=str):
    """Horizontal bars of the support (or coverage). ``rename`` may shorten a label."""
    top = patterns.top(count, minLength)[::-1]
    if not top:
        raise ValueError(f"there is no pattern with at least {minLength} labels")
    figure, ax = _axes((9.5, 0.9 + 0.34 * len(top)))
    values = [p.support for p in top]
    ax.barh(range(len(top)), values, color=COLOURS[0], height=0.62)            # by place, as short names may coincide
    ax.set_yticks(range(len(top)), [_join([rename(x) for x in p.labels]) for p in top])
    for place, value in enumerate(values):
        ax.text(value, place, f" {value:.4g}", va="center", color=MUTED, fontsize=9)
    ax.set_xlim(0, max(values) * 1.12)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)
    _title(ax, f"{title} ({patterns.measures[0]})")
    return figure


def plotSweep(name: str, values, results, title: str = ""):
    """The number of patterns and the runtime for several values of a parameter, side by side."""
    figure, axes = _axes((8, 2.9), 2)
    for ax, what, numbers in ((axes[0], "patterns", [len(r) for r in results]),
                              (axes[1], "runtime (ms)", [1000 * r.runtime for r in results])):
        ax.plot(values, numbers, color=COLOURS[0], linewidth=2, marker="o", markersize=6)
        if what == "patterns" and min(numbers) > 0 and max(numbers) > 50 * min(numbers):
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, max(numbers) * 1.1 or 1)
        ax.set_xlabel(name, color=MUTED)
        ax.locator_params(axis="x", nbins=5)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        _title(ax, what)
    if title:
        figure.suptitle(title, x=0.01, ha="left", color=INK)
    return figure


def plotTimeline(database, patterns, unit: str = "time", title: str = "When the patterns occur", rename=str):
    """The degree of each pattern (a tuple of labels) over the time, one row of the figure per pattern."""
    patterns = list(patterns)
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(patterns), 1, figsize=(8, 0.7 + 0.95 * len(patterns)), sharex=True, squeeze=False,
                                layout="constrained", facecolor="white")
    for ax, labels in zip(axes[:, 0], patterns):
        ax.vlines(database.stamps, 0, database.degreesOf(labels), color=COLOURS[0], linewidth=0.8)
        ax.set(ylim=(0, 1), yticks=[0, 1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.set_title(_shorten(" + ".join(map(rename, labels)), 100), loc="left", fontsize=9, color=INK)
    axes[-1, 0].set_xlabel(unit, color=MUTED)
    figure.suptitle(f"{title} (degree from 0 to 1)", x=0.01, ha="left", color=INK, fontsize=11)
    return figure


def _points(labels):
    return [(float(p[1]), float(p[2])) for p in map(_POINT.search, labels) if p]


def plotMap(items, patterns, title: str = "Where the patterns occur", window=None):
    """The points of up to three patterns among all points ``items``. ``window`` is (west, east, south, north)."""
    patterns = [tuple(p) for p in patterns]
    if len(patterns) > 3:
        raise ValueError("a map shows at most three patterns, so that they can be told apart")
    figure, ax = _axes((6.4, 5.6))
    everything = np.array(_points(items)).reshape(-1, 2)
    ax.scatter(*everything.T, s=8, color=FAINT, label="all points")
    for number, (labels, colour, marker) in enumerate(zip(patterns, COLOURS, "osD"), 1):
        points = np.array(_points(labels)).reshape(-1, 2)
        ax.scatter(*points.T, s=60, color=colour, marker=marker, edgecolor="white", linewidth=1.2, zorder=3,
                   label=f"pattern {number} ({len(points)} points)")
    if window:
        ax.set(xlim=window[:2], ylim=window[2:])
    middle = np.mean(ax.get_ylim())
    ax.set_aspect(1 / np.cos(np.radians(middle)))
    ax.set_xlabel("longitude", color=MUTED)
    ax.set_ylabel("latitude", color=MUTED)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    _title(ax, title)
    return figure


def patternMap(patterns, count: int = 10, minLength: int = 2, zoom: int = 4, markerSize: int = 12):
    """An interactive plotly map of the ``count`` patterns with the largest support, one colour per pattern."""
    import plotly.express as px
    rows = {"longitude": [], "latitude": [], "label": [], "pattern": []}
    for rank, pattern in enumerate(patterns.top(count, minLength), 1):
        for label in pattern.labels:
            for longitude, latitude in _points([label]):
                for name, value in zip(rows, (longitude, latitude, label, f"{rank}: {pattern.support:g}")):
                    rows[name].append(value)
    if not rows["label"]:
        raise ValueError("no pattern contains a point")
    figure = px.scatter_map(rows, lat="latitude", lon="longitude", color="pattern", hover_name="label", zoom=zoom)
    return figure.update_traces(marker_size=markerSize)
