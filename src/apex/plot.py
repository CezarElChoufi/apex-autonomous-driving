"""Save a picture of one run: what the car did, second by second."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from apex.evaluation import AT_LEAST, LINE_TOUCH
from apex.interfaces import LANE_WIDTH
from apex.runner import Run, columns

ACTUAL, WANTED = "#257de0", "#f47230"
INK, MUTED, GRID, SHADE = "#191919", "#666666", "#e7e7e7", "#f1f1f1"
LINE = {"linewidth": 2, "solid_capstyle": "round"}
DASHED = {"color": MUTED, "linewidth": 1, "linestyle": "--"}


def save_plot(run: Run, path: Path) -> Path:
    data = columns(run.rows)
    panels = [_speed, _lanes if data["lane_count"].max() > 1 else _centre, _steering,
              _acceleration]
    if np.isfinite(data["lead_gap"]).any():
        panels.insert(1, _gap)
    figure = Figure(figsize=(10, 2.15 * len(panels)), layout="constrained", facecolor="white")
    axes = figure.subplots(len(panels), 1, sharex=True)
    result = "passed" if run.passed else f"failed ({run.outcome})"
    sensors = run.sensors if run.tracking else f"{run.sensors}, no tracking"
    figure.suptitle(f"{run.scenario.name} | driver: {run.driver} | sensors: {sensors} | "
                    f"seed {run.seed} | {result}",
                    x=0.01, ha="left", color=INK, fontsize=13)
    for panel, axis in zip(panels, axes):
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        axis.spines[:].set_visible(False)
        axis.set_title(panel(axis, data), loc="left", color=INK, fontsize=10)
    axes[-1].set_xlabel("Time (s)", color=MUTED)
    axes[-1].set_xlim(data["time"][0], data["time"][-1])
    _shade_road_features(run, data, axes)
    figure.savefig(path, dpi=130)
    return path


def _speed(axis, data) -> str:
    axis.plot(data["time"], data["chosen_speed"] * 3.6, color=WANTED, label="target", **LINE)
    axis.plot(data["time"], data["speed"] * 3.6, color=ACTUAL, label="actual", **LINE)
    axis.legend(loc="lower right", bbox_to_anchor=(1.0, 0.97), ncols=2, frameon=False,
                labelcolor=MUTED, fontsize=9)
    return "Speed (km/h)"


def _gap(axis, data) -> str:
    if np.isfinite(data["seen_gap"]).any():
        axis.plot(data["time"], data["seen_gap"], color=WANTED, label="as our driver sees it",
                  **LINE)
        axis.plot(data["time"], data["lead_gap"], color=ACTUAL, label="true", **LINE)
        axis.legend(loc="lower right", bbox_to_anchor=(1.0, 0.97), ncols=2, frameon=False,
                    labelcolor=MUTED, fontsize=9)
    else:
        axis.plot(data["time"], data["lead_gap"], color=ACTUAL, **LINE)
    axis.axhline(AT_LEAST["min_gap_m"], **DASHED)
    axis.set_ylim(0, 1.1 * np.nanmax([data["lead_gap"], data["seen_gap"]]))
    return "Gap to the car ahead (m; dashed = minimum allowed)"


def _centre(axis, data) -> str:
    axis.plot(data["time"], data["lateral_error"], color=ACTUAL, **LINE)
    for limit in (LINE_TOUCH, -LINE_TOUCH):
        axis.axhline(limit, **DASHED)
    reach = max(1.35 * LINE_TOUCH, 1.1 * np.abs(data["lateral_error"]).max())
    axis.set_ylim(-reach, reach)
    return "Distance from lane centre (m, positive = left; dashed = car touches the line)"


def _lanes(axis, data) -> str:
    axis.plot(data["time"], data["across"], color=ACTUAL, **LINE)
    count = int(data["lane_count"].max())
    for line in range(1, count):
        axis.axhline(-(line - 0.5) * LANE_WIDTH, **DASHED)
    names = {0: "left lane", count - 1: "right lane"}
    axis.set_yticks([-lane * LANE_WIDTH for lane in range(count)],
                    [names.get(lane, "middle lane" if count == 3 else f"lane {lane}")
                     for lane in range(count)])
    axis.set_ylim(-(count - 0.5) * LANE_WIDTH, 0.5 * LANE_WIDTH)
    return "Position across the road (dashed = line between lanes)"


def _steering(axis, data) -> str:
    axis.plot(data["time"], np.degrees(data["steering"]), color=ACTUAL, **LINE)
    return "Steering at the front wheels (degrees, positive = left)"


def _acceleration(axis, data) -> str:
    axis.plot(data["time"], data["acceleration"], color=ACTUAL, **LINE)
    return "Acceleration (m/s², negative = braking)"


def _shade_road_features(run: Run, data: dict, axes) -> None:
    """Mark when the car was in a bend or on a slope."""
    start = 0.0
    for segment in getattr(run.scenario, "road", ()):  # 3D roads are not made of these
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
