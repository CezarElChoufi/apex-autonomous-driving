"""Show a drive through a junction: a live view from above, and a picture for the report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from apex.car import CENTRE_AHEAD, LENGTH, WIDTH, Pose, Rectangle
from apex.junction.evaluation import AT_LEAST
from apex.junction.roads import JunctionScenario, zones
from apex.junction.scene import scene
from apex.plot import ACTUAL, GRID, INK, MUTED, WANTED
from apex.topview import ASPHALT, LINE, OTHERS, TopView

GRASS, BUILDING, ROUTE = (74, 98, 70), (128, 116, 104), (90, 200, 120)


class JunctionWindow(TopView):
    def __init__(self, scenario: JunctionScenario):
        super().__init__(f"junction: {scenario.name}", scale=10.0, middle=(0.0, 0.0))
        shapes = scene(scenario)
        self.screen.fill(GRASS)
        for lane in shapes.lanes:
            self.shape(lane, ASPHALT)
        for line in shapes.centre_lines:
            self.line(*line, LINE, 2)
        for line in shapes.give_way_lines:
            self.line(*line, LINE, 4)
        for building in shapes.buildings:
            self.shape(building.corners(), BUILDING)
        route = zones(scenario)[0].points
        for a, b in zip(route[::4], route[2::4]):
            self.line(a, b, ROUTE, 2)
        self.background = self.screen.copy()

    def show(self, row: dict, others, vehicles) -> None:
        """Draw one step, then wait so that it runs at normal speed."""
        self.check_closed()
        self.screen.blit(self.background, (0, 0))
        for _, x, y, heading in others:
            self.car(Rectangle(x, y, heading, LENGTH, WIDTH), OTHERS)
        heading = row["heading"]
        rear_axle = Pose(row["x"], row["y"], heading).ahead(-CENTRE_AHEAD)
        self.our_car(Pose(*rear_axle, heading), row["steering"])
        for vehicle in vehicles:
            self.believed(Rectangle(vehicle.x, vehicle.y, vehicle.heading, LENGTH, WIDTH))
        clearance = row["clearance"]
        nearest = "-" if np.isnan(clearance) else f"{clearance:.1f} m"
        self.finish(((f"{row['time']:.1f} s", 20),
                     (f"speed {row['speed'] * 3.6:.0f} km/h", 120),
                     (f"target {row['chosen_speed'] * 3.6:.0f} km/h", 320),
                     (f"nearest car {nearest}", 540), (row["reason"], 820)))


def save_plot(result, path: Path) -> Path:
    """The way driven from above, with speed and distance to the nearest car over time."""
    figure = Figure(figsize=(10, 9.5), layout="constrained", facecolor="white")
    above, speed, clearance = figure.subplots(3, 1, height_ratios=(3.2, 1, 1))
    verdict = "passed" if result.passed else f"failed ({result.outcome})"
    figure.suptitle(f"{result.scenario.name} | driver: {result.driver} | sensors: "
                    f"{result.sensors} | seed {result.seed} | {verdict}",
                    x=0.01, ha="left", color=INK, fontsize=13)

    shapes = scene(result.scenario)
    for lane in shapes.lanes:
        above.fill(*lane.T, color="#eceef1", linewidth=0)
    for building in shapes.buildings:
        above.fill(*building.corners().T, color="#d3cdc6", linewidth=0)
    for line in (*shapes.centre_lines, *shapes.give_way_lines):
        above.plot(*line.T, color="#9aa2ab", linewidth=1)
    data = {name: np.array([row[name] for row in result.rows])
            for name in ("time", "x", "y", "speed", "chosen_speed", "clearance")}
    above.plot(data["x"], data["y"], color=ACTUAL, linewidth=2.5, label="driven")
    closest = _closest(data["clearance"])
    if closest is not None:
        ours = result.rows[closest]
        _outline(above, ours["x"], ours["y"], ours["heading"], ACTUAL, "our car, when closest")
        for i, (_, x, y, heading) in enumerate(result.traffic[closest]):
            _outline(above, x, y, heading, MUTED, "other cars at that moment" if i == 0 else None)
    above.set_aspect("equal")
    above.set_xlim(-48, 48)
    above.set_ylim(-34, 34)
    above.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none",
                 labelcolor=MUTED, fontsize=9)
    above.set_title("Seen from above (m)", loc="left", color=INK, fontsize=10)

    speed.plot(data["time"], data["chosen_speed"] * 3.6, color=WANTED, linewidth=2, label="target")
    speed.plot(data["time"], data["speed"] * 3.6, color=ACTUAL, linewidth=2, label="actual")
    speed.legend(loc="lower right", bbox_to_anchor=(1.0, 0.97), ncols=2, frameon=False,
                 labelcolor=MUTED, fontsize=9)
    speed.set_title("Speed (km/h)", loc="left", color=INK, fontsize=10)
    clearance.plot(data["time"], data["clearance"], color=ACTUAL, linewidth=2)
    clearance.axhline(AT_LEAST["min_clearance_m"], color=MUTED, linewidth=1, linestyle="--")
    clearance.set_ylim(0, 15)
    clearance.set_title("Distance to the nearest car (m; dashed = minimum allowed)",
                        loc="left", color=INK, fontsize=10)
    clearance.set_xlabel("Time (s)", color=MUTED)
    for axis in (above, speed, clearance):
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
        axis.spines[:].set_visible(False)
    for axis in (speed, clearance):
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_xlim(0, data["time"][-1])
    figure.savefig(path, dpi=130)
    return path


def _closest(clearance: np.ndarray) -> int | None:
    """The moment when another car was closest to ours."""
    return int(np.nanargmin(clearance)) if np.isfinite(clearance).any() else None


def _outline(axis, x: float, y: float, heading: float, color: str, label: str | None) -> None:
    corners = Rectangle(x, y, heading, LENGTH, WIDTH).corners()
    axis.fill(*corners.T, facecolor="none", edgecolor=color, linewidth=1.8, label=label)
