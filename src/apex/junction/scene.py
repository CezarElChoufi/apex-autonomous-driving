"""What a junction looks like from above: the shapes to draw in a window, plot or web page."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from apex.car import LENGTH, Rectangle
from apex.junction.roads import (APPROACH, ARMS, CROSSING_EDGE, ENTRY, LANE, ROUNDABOUT_RADIUS,
                                 JunctionScenario)


@dataclass(frozen=True)
class Scene:
    lanes: tuple[np.ndarray, ...]  # outlines of the asphalt
    island: float | None  # radius of a roundabout's middle
    centre_lines: tuple[np.ndarray, ...]  # each from one point to another
    give_way_lines: tuple[np.ndarray, ...]
    buildings: tuple[Rectangle, ...]


def scene(scenario: JunctionScenario) -> Scene:
    roundabout = scenario.layout == "roundabout"
    # Wherever a route goes there has to be road.
    lanes = [_strip(scenario.route(origin, destination).points, LANE / 2 + 0.3)
             for origin in ARMS for destination in ARMS if origin != destination]
    edge = ROUNDABOUT_RADIUS + ENTRY if roundabout else CROSSING_EDGE
    give_way = ARMS if roundabout else ("south",) if _we_wait(scenario) else ()
    return Scene(
        tuple(lanes), ROUNDABOUT_RADIUS - LANE / 2 if roundabout else None,
        tuple(np.array([_out(arm, edge), _out(arm, APPROACH)]) for arm in ARMS),
        tuple(_give_way_line(scenario, arm) for arm in give_way),
        scenario.building_shapes())


def _we_wait(scenario: JunctionScenario) -> bool:
    """On a crossing, only a side road has a line. On the main road we just turn off."""
    return all(stream.origin != "north" for stream in scenario.streams)


def _out(arm: str, distance: float) -> tuple[float, float]:
    return distance * math.cos(ARMS[arm]), distance * math.sin(ARMS[arm])


def _give_way_line(scenario: JunctionScenario, arm: str) -> np.ndarray:
    """A line across the lane where cars from this arm must wait."""
    destination = next(other for other in ARMS if other != arm)
    route = scenario.route(arm, destination)
    x, y, heading = route.at(route.line + LENGTH / 2)
    across = np.array([-math.sin(heading), math.cos(heading)]) * LANE / 2
    return np.array([[x, y] + across, [x, y] - across])


def _strip(points: np.ndarray, half_width: float) -> np.ndarray:
    """The outline of a band around a line of points."""
    steps = np.gradient(points, axis=0)
    steps /= np.linalg.norm(steps, axis=1)[:, None]
    beside = np.column_stack([-steps[:, 1], steps[:, 0]]) * half_width
    return np.vstack([points + beside, (points - beside)[::-1]])
