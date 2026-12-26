"""Show a parking attempt: a live view from above, and a picture for the report."""

from __future__ import annotations

import math
from pathlib import Path as FilePath

import numpy as np
from matplotlib.figure import Figure

from apex.car import LENGTH, Pose, outline
from apex.parking import lot as lots
from apex.parking.evaluation import AT_LEAST
from apex.parking.lot import ParkingScenario
from apex.plot import ACTUAL, GRID, INK, MUTED, WANTED
from apex.topview import ASPHALT, LINE, OTHERS, TopView

WALL = (120, 112, 104)
FORWARDS, BACKWARDS = (90, 200, 120), (240, 120, 90)


class ParkingWindow(TopView):
    def __init__(self, scenario: ParkingScenario, seed: int):
        super().__init__(f"parking: {scenario.name}", scale=34.0,
                         middle=(0.0, scenario.aisle / 2 - 1.0))
        self.lot = lots.build(scenario, seed)

    def show(self, row: dict, driver) -> None:
        """Draw one step, then wait so that it runs at normal speed."""
        self.check_closed()
        self.screen.fill(ASPHALT)
        for a, b in self.lot.lines:
            self.line(a, b, LINE, 3)
        for obstacle in self.lot.obstacles:
            if obstacle.length > LENGTH:
                self.shape(obstacle.corners(), WALL)
            else:
                self.car(obstacle, OTHERS)
        self.shape(outline(self.lot.goal).corners(), LINE, 2)
        if driver.plans:
            path = driver.plans[-1]
            points = list(zip(path.x, path.y))
            for i in range(len(points) - 1):
                self.line(points[i], points[i + 1],
                          FORWARDS if path.direction[i + 1] > 0 else BACKWARDS, 3)
        self.our_car(Pose(row["x"], row["y"], row["heading"]), row["steering"])
        self.believed(outline(Pose(row["believed_x"], row["believed_y"], row["believed_heading"])))
        self.finish(((f"{row['time']:.1f} s", 20),
                     (f"speed {row['speed'] * 3.6:+.1f} km/h", 120),
                     (f"steering {math.degrees(row['steering']):+.0f} deg", 340),
                     (f"nearest object {row['clearance'] * 100:.0f} cm", 560),
                     (row["reason"], 850)))


def save_plot(result, path: FilePath) -> FilePath:
    """The manoeuvre from above, with the clearance and speed over time."""
    figure = Figure(figsize=(10, 9), layout="constrained", facecolor="white")
    above, clearance, speed = figure.subplots(3, 1, height_ratios=(3.2, 1, 1))
    verdict = "passed" if result.passed else f"failed ({result.outcome})"
    figure.suptitle(f"{result.scenario.name} | driver: {result.driver} | sensors: "
                    f"{result.sensors} | seed {result.seed} | {verdict}",
                    x=0.01, ha="left", color=INK, fontsize=13)

    def draw(rectangle, **style):
        above.fill(*rectangle.corners().T, **style)

    for a, b in result.lot.lines:
        above.plot(*zip(a, b), color=MUTED, linewidth=1)
    for obstacle in result.lot.obstacles:
        draw(obstacle, facecolor="#d9dde2", edgecolor="#9aa2ab", linewidth=0.8)
    x, y = (np.array([row[name] for row in result.rows]) for name in ("x", "y"))
    for row in result.rows[::20]:
        draw(outline(Pose(row["x"], row["y"], row["heading"])), facecolor="none",
             edgecolor=ACTUAL, linewidth=0.5, alpha=0.35)
    if result.plans:
        above.plot(result.plans[0].x, result.plans[0].y, color=WANTED, linewidth=4, alpha=0.6,
                   label="planned path of the rear axle")
    above.plot(x, y, color=ACTUAL, linewidth=1.5, label="driven")
    last = result.rows[-1]
    draw(outline(Pose(last["x"], last["y"], last["heading"])), facecolor="none",
         edgecolor=INK, linewidth=1.8, label="final position")
    above.set_aspect("equal")
    above.set_xlim(min(-9.0, x.min() - 2), max(9.0, x.max() + 5))
    above.set_ylim(-6.5, result.scenario.aisle + 1.5)
    above.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none",
                 labelcolor=MUTED, fontsize=9)
    above.set_title("Seen from above (m)", loc="left", color=INK, fontsize=10)

    time = [row["time"] for row in result.rows]
    clearance.plot(time, [row["clearance"] * 100 for row in result.rows], color=ACTUAL,
                   linewidth=2)
    clearance.axhline(AT_LEAST["min_clearance_m"] * 100, color=MUTED, linewidth=1, linestyle="--")
    clearance.set_ylim(0, 150)
    clearance.set_title("Distance to the nearest object (cm; dashed = minimum allowed)",
                        loc="left", color=INK, fontsize=10)
    speed.plot(time, [row["speed"] * 3.6 for row in result.rows], color=ACTUAL, linewidth=2)
    speed.set_title("Speed (km/h, negative = reversing)", loc="left", color=INK, fontsize=10)
    speed.set_xlabel("Time (s)", color=MUTED)
    for axis in (above, clearance, speed):
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        axis.spines[:].set_visible(False)
    for axis in (clearance, speed):
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_xlim(0, time[-1])
    figure.savefig(path, dpi=130)
    return path
