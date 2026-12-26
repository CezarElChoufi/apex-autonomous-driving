"""The car as a parking system sees it: exact size, tight turns, forwards and backwards.

Positions refer to the middle of the rear axle, because at low speed that point always
moves exactly where the car points. The sizes are those of a typical mid-size car.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LENGTH = 4.7
WIDTH = 1.9
WHEELBASE = 2.8
REAR_OVERHANG = 0.95  # from the rear axle to the rear bumper
CENTRE_AHEAD = LENGTH / 2 - REAR_OVERHANG  # from the rear axle to the middle of the car


@dataclass(frozen=True)
class Pose:
    x: float  # rear axle
    y: float
    heading: float

    def ahead(self, distance: float) -> tuple[float, float]:
        return (self.x + distance * math.cos(self.heading),
                self.y + distance * math.sin(self.heading))


@dataclass(frozen=True)
class Rectangle:
    """A parked car, wall or our own outline."""

    x: float  # centre
    y: float
    heading: float
    length: float
    width: float

    def corners(self, margin: float = 0.0) -> np.ndarray:
        cos, sin = math.cos(self.heading), math.sin(self.heading)
        along, across = self.length / 2 + margin, self.width / 2 + margin
        return np.array([(self.x + cos * a - sin * b, self.y + sin * a + cos * b)
                         for a, b in ((along, across), (along, -across),
                                      (-along, -across), (-along, across))])


def outline(pose: Pose) -> Rectangle:
    return Rectangle(*pose.ahead(CENTRE_AHEAD), pose.heading, LENGTH, WIDTH)


def gap(a: Rectangle, b: Rectangle) -> float:
    """Distance between two rectangles; 0 if they touch or overlap."""
    first, second = a.corners(), b.corners()
    if _overlap(first, second):
        return 0.0
    return min(_corner_to_edges(first, second), _corner_to_edges(second, first))


def _overlap(first: np.ndarray, second: np.ndarray) -> bool:
    """Two rectangles are apart exactly if some side separates them."""
    for corners in (first, second):
        for side in (corners[1] - corners[0], corners[2] - corners[1]):
            a, b = first @ side, second @ side
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


def _corner_to_edges(points: np.ndarray, corners: np.ndarray) -> float:
    starts, steps = corners, np.roll(corners, -1, axis=0) - corners
    offsets = points[:, None, :] - starts[None, :, :]
    share = np.clip(np.sum(offsets * steps, axis=2) / np.sum(steps**2, axis=1), 0.0, 1.0)
    return float(np.min(np.linalg.norm(offsets - share[:, :, None] * steps, axis=2)))


def wrap(angle: float) -> float:
    """The same direction, between -180 and 180 degrees."""
    return (angle + math.pi) % (2 * math.pi) - math.pi
