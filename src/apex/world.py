"""The world model: turns observations into "who is ahead of and behind me, per lane".

The driver only gets positions relative to the car. Here we work out which lane each
vehicle occupies by projecting it onto the lane centre lines, which also works in bends.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from apex.interfaces import CAR_LENGTH, CAR_WIDTH, LANE_WIDTH, Observation

# A vehicle counts as "in" a lane once its body is about 0.3 m over the line. A car
# that is changing lanes therefore counts in both, which is the cautious choice.
IN_LANE = LANE_WIDTH / 2 + CAR_WIDTH / 2 - 0.3
# A vehicle drifting towards a lane counts as in it this many seconds early...
FORESIGHT = 1.5
# ...but only the part of the drift that measurement noise does not explain. Without this,
# noise makes cars in the next lane seem to move in, and we brake for nothing.
SURE = 1.0  # standard deviations; more means later reactions to real cut-ins


@dataclass(frozen=True)
class Neighbour:
    id: int
    position: float  # m along the lane from our centre to its centre; negative is behind
    gap: float  # m between bumpers; negative when the cars overlap side by side
    speed: float
    acceleration: float


@dataclass(frozen=True)
class LaneView:
    vehicles: tuple[Neighbour, ...]  # everybody in this lane, from front to back
    remaining: float  # m until the lane ends
    occupied_by_us: bool

    @property
    def lead(self) -> Neighbour | None:
        """The nearest vehicle ahead."""
        return next((v for v in reversed(self.vehicles) if v.position >= 0), None)

    @property
    def follower(self) -> Neighbour | None:
        """The nearest vehicle behind."""
        return next((v for v in self.vehicles if v.position < 0), None)


def view_lanes(observation: Observation) -> tuple[LaneView, ...]:
    """Sort the observed vehicles into lanes."""
    return tuple(_view(observation, lane) for lane in observation.lanes)


def _view(observation: Observation, lane) -> LaneView:
    vehicles = observation.vehicles
    positions = np.array([(0.0, 0.0), *((v.x, v.y) for v in vehicles)])
    velocities = np.array([(0.0, 0.0), *((v.vx, v.vy) for v in vehicles)])
    beside, along, direction = project(lane.points, positions)
    away = positions - beside
    offset = np.linalg.norm(away, axis=1)
    drift = np.sum(velocities * away, axis=1) / np.maximum(offset, 0.01)  # away from the lane
    noise = SURE * np.array([0.0, *(v.vy_uncertainty for v in vehicles)])
    approach = np.maximum(0.0, -drift - noise)
    speed = np.sum(velocities * direction, axis=1)
    neighbours = [
        Neighbour(vehicle.id, float(along[i] - along[0]),
                  abs(float(along[i] - along[0])) - CAR_LENGTH, float(speed[i]),
                  vehicle.acceleration)
        for i, vehicle in enumerate(vehicles, start=1)
        if offset[i] - approach[i] * FORESIGHT <= IN_LANE]
    neighbours.sort(key=lambda neighbour: -neighbour.position)
    return LaneView(tuple(neighbours), lane.remaining, bool(offset[0] < IN_LANE))


def project(line: np.ndarray, positions: np.ndarray):
    """For each position: nearest point on the line, distance along it, and its direction."""
    nearest, index = nearest_on(line, positions)
    steps = np.diff(line, axis=0)
    lengths = np.hypot(steps[:, 0], steps[:, 1])
    piece = np.minimum(index.astype(int), len(steps) - 1)
    travelled = np.concatenate([[0.0], np.cumsum(lengths)])
    return (nearest, travelled[piece] + (index - piece) * lengths[piece],
            steps[piece] / lengths[piece][:, None])


def nearest_on(line: np.ndarray, positions: np.ndarray,
               in_order: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """For each position: nearest point on the line, and its index (2.5 is halfway 2 to 3).

    `in_order` is a shortcut for positions that run along the line with the same spacing:
    each is then compared with a few pieces of the line instead of all of them.
    """
    starts, steps = line[:-1], np.diff(line, axis=0)
    rows = np.arange(len(positions))
    if in_order:
        middle = len(positions) // 2
        shift = int(np.argmin(np.sum((starts - positions[middle]) ** 2, axis=1))) - middle
        pieces = np.clip(rows[:, None] + shift + np.arange(-4, 5), 0, len(starts) - 1)
        starts, steps = starts[pieces], steps[pieces]
    else:
        pieces = np.broadcast_to(np.arange(len(starts)), (len(positions), len(starts)))
        starts, steps = np.broadcast_to(starts, (*pieces.shape, 2)), np.broadcast_to(
            steps, (*pieces.shape, 2))
    offsets = positions[:, None, :] - starts
    fraction = np.clip(np.einsum("nki,nki->nk", offsets, steps)
                       / np.einsum("nki,nki->nk", steps, steps), 0.0, 1.0)
    away = offsets - fraction[:, :, None] * steps
    best = np.argmin(np.einsum("nki,nki->nk", away, away), axis=1)
    fraction = fraction[rows, best]
    return (starts[rows, best] + fraction[:, None] * steps[rows, best],
            pieces[rows, best] + fraction)
