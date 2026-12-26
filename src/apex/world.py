"""The world model: turns raw observations into "who is ahead of and behind me, per lane".

The driver only gets positions relative to the car. Here we work out which lane each
vehicle occupies by projecting it onto the lane centre lines, which also works in bends.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from apex.interfaces import CAR_LENGTH, CAR_WIDTH, LANE_WIDTH, STEP, Observation

# A vehicle counts as "in" a lane once its body is about 0.3 m over the line. A car
# that is changing lanes therefore counts in both, which is the cautious choice.
IN_LANE = LANE_WIDTH / 2 + CAR_WIDTH / 2 - 0.3
# A vehicle drifting towards a lane counts as in it this many seconds early.
FORESIGHT = 1.5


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


class WorldModel:
    SMOOTHING = 0.3  # share of each new acceleration estimate that is used

    def __init__(self):
        self.last_speed: dict[int, float] = {}
        self.acceleration: dict[int, float] = {}
        self.last_offset: dict[tuple[int, int], float] = {}  # by lane and vehicle

    def update(self, observation: Observation) -> tuple[LaneView, ...]:
        """Call once per step: accelerations are estimated from successive speeds."""
        for vehicle in observation.vehicles:
            previous = self.last_speed.get(vehicle.id, vehicle.speed)
            estimate = (vehicle.speed - previous) / STEP
            old = self.acceleration.get(vehicle.id, 0.0)
            self.acceleration[vehicle.id] = old + self.SMOOTHING * (estimate - old)
        self.last_speed = {vehicle.id: vehicle.speed for vehicle in observation.vehicles}
        return tuple(self._view(observation, i) for i in range(len(observation.lanes)))

    def _view(self, observation: Observation, index: int) -> LaneView:
        lane = observation.lanes[index]
        positions = np.array([(0.0, 0.0), *((v.x, v.y) for v in observation.vehicles)])
        along, sideways = project(lane.points, positions)
        neighbours = []
        for vehicle, distance, offset in zip(
                observation.vehicles, along[1:] - along[0], sideways[1:]):
            key = (index, vehicle.id)
            drift = (offset - self.last_offset.get(key, offset)) / STEP
            self.last_offset[key] = offset
            if min(offset, offset + drift * FORESIGHT) > IN_LANE:
                continue
            neighbours.append(Neighbour(vehicle.id, float(distance),
                                        abs(float(distance)) - CAR_LENGTH, vehicle.speed,
                                        self.acceleration[vehicle.id]))
        neighbours.sort(key=lambda neighbour: -neighbour.position)
        return LaneView(tuple(neighbours), lane.remaining, bool(sideways[0] < IN_LANE))


def project(points: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each position: distance along the line, and distance away from it."""
    starts, steps = points[:-1], np.diff(points, axis=0)
    lengths = np.hypot(steps[:, 0], steps[:, 1])
    travelled = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    offsets = positions[:, None, :] - starts[None, :, :]
    fraction = np.clip(np.sum(offsets * steps, axis=2) / lengths**2, 0.0, 1.0)
    distance = np.linalg.norm(offsets - fraction[:, :, None] * steps, axis=2)
    nearest = np.argmin(distance, axis=1)
    rows = np.arange(len(positions))
    return (travelled[nearest] + fraction[rows, nearest] * lengths[nearest],
            distance[rows, nearest])
