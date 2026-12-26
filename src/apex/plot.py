"""Save a picture of one run: what the car did, second by second."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from apex.evaluation import LIMITS
from apex.runner import Run, columns

ACTUAL, WANTED = "#257de0", "#f47230"
INK, MUTED, GRID, SHADE = "#191919", "#666666", "#e7e7e7", "#f1f1f1"


def save_plot(run: Run, path: Path) -> Path:
    data = columns(run.rows)
    time = data["time"]
    figure = Figure(figsize=(10, 8.5), layout="constrained", facecolor="white")
    axes = figure.subplots(4, 1, sharex=True)
    result = "passed" if run.passed else f"failed ({run.outcome})"
    figure.suptitle(f"{run.scenario.name} | driver: {run.driver} | seed {run.seed} | {result}",
                    x=0.01, ha="left", color=INK, fontsize=13)

    line = {"linewidth": 2, "solid_capstyle": "round"}
    axes[0].plot(time, data["chosen_speed"] * 3.6, color=WANTED, label="target", **line)
    axes[0].plot(time, data["speed"] * 3.6, color=ACTUAL, label="actual", **line)
    axes[0].legend(loc="lower right", ncols=2, frameon=False, labelcolor=MUTED, fontsize=9)
    axes[1].plot(time, data["lateral_error"], color=ACTUAL, **line)
    axes[2].plot(time, np.degrees(data["steering"]), color=ACTUAL, **line)
    axes[3].plot(time, data["acceleration"], color=ACTUAL, **line)

    limit = LIMITS["max_lateral_error_m"]
    axes[1].axhline(limit, color=MUTED, linewidth=1, linestyle="--")
    axes[1].axhline(-limit, color=MUTED, linewidth=1, linestyle="--")
    axes[1].annotate("limit: car touches the line", (time[-1], limit), xytext=(0, 3),
                     textcoords="offset points", ha="right", color=MUTED, fontsize=8)
    reach = max(1.35 * limit, 1.1 * np.abs(data["lateral_error"]).max())
    axes[1].set_ylim(-reach, reach)

    titles = ("Speed (km/h)", "Distance from lane centre (m, positive = left)",
              "Steering at the front wheels (degrees, positive = left)", "Acceleration (m/s²)")
    for axis, title in zip(axes, titles):
        axis.set_title(title, loc="left", color=INK, fontsize=10)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        axis.spines[:].set_visible(False)
    axes[-1].set_xlabel("Time (s)", color=MUTED)
    axes[-1].set_xlim(time[0], time[-1])
    _shade_road_features(run, data, axes)
    figure.savefig(path, dpi=130)
    return path


def _shade_road_features(run: Run, data: dict, axes) -> None:
    """Mark when the car was in a bend or on a slope."""
    start = 0.0
    for segment in run.scenario.road:
        end = start + segment.length
        inside = data["time"][(data["progress"] >= start) & (data["progress"] < end)]
        start = end
        if segment.radius:
            label = f"{segment.turn} bend, {segment.radius:.0f} m radius"
        elif segment.grade:
            label = f"{abs(segment.grade):.0%} {'uphill' if segment.grade > 0 else 'downhill'}"
        else:
            continue
        if not len(inside):
            continue
        for axis in axes:
            axis.axvspan(inside[0], inside[-1], color=SHADE, linewidth=0, zorder=0)
        axes[0].annotate(label, ((inside[0] + inside[-1]) / 2, 1), xytext=(0, 3),
                         xycoords=("data", "axes fraction"), textcoords="offset points",
                         ha="center", color=MUTED, fontsize=8)
