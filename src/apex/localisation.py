"""Where are we on the map? Combines late, noisy position readings with our own motion."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from apex.car import Pose, wrap
from apex.interfaces import STEP
from apex.kinematics import KinematicCar
from apex.perception import Odometry
from apex.sensors import OwnMotion


@dataclass(frozen=True)
class PoseSensors:
    """Error sizes (standard deviations). Assumptions, like those in `apex.sensors`."""

    delay: int  # steps
    position_error: float  # m, new in every reading
    position_drift: float  # m, changing slowly
    heading_error: float  # rad
    heading_drift: float
    speed_error: float  # m/s
    yaw_rate_error: float  # rad/s


class Localisation:
    """Where are we? Combines late, noisy position readings with our own motion."""

    TRUST = 0.08  # share of each reading's disagreement that is corrected
    DRIFT_TIME = 5.0  # s

    def __init__(self, sensors: PoseSensors, start: Pose, seed: int):
        self.sensors = sensors
        self.random = np.random.default_rng([seed, 2])
        self.odometry = Odometry(wheelbase=0.0, reverses=True)
        self.drift = self.random.normal(0.0, self._drift_sizes())
        self.waiting: deque = deque(maxlen=sensors.delay + 1)
        first = self._reading(start)
        self.odometry.position, self.odometry.heading = first[:2], first[2]

    def _drift_sizes(self) -> np.ndarray:
        s = self.sensors
        return np.array([s.position_drift, s.position_drift, s.heading_drift])

    def _reading(self, pose: Pose) -> np.ndarray:
        s, random = self.sensors, self.random
        keep = math.exp(-STEP / self.DRIFT_TIME)
        self.drift = keep * self.drift + random.normal(0.0, self._drift_sizes()) * math.sqrt(
            1 - keep**2)
        noise = random.normal(0.0, [s.position_error, s.position_error, s.heading_error])
        return np.array([pose.x, pose.y, pose.heading]) + self.drift + noise

    def update(self, car: KinematicCar) -> tuple[Pose, float]:
        s, random = self.sensors, self.random
        self.odometry.update(OwnMotion(car.speed + random.normal(0.0, s.speed_error),
                                       car.acceleration + random.normal(0.0, 0.05),
                                       car.yaw_rate + random.normal(0.0, s.yaw_rate_error)))
        self.waiting.append(self._reading(car.pose))
        # Compare the late reading with where we thought we were at that time.
        position, heading, _ = self.odometry.at(len(self.waiting) - 1)
        reading = self.waiting[0]
        self.odometry.position = self.odometry.position + self.TRUST * (reading[:2] - position)
        self.odometry.heading += self.TRUST * wrap(reading[2] - heading)
        return Pose(*map(float, self.odometry.position), self.odometry.heading), self.odometry.speed
