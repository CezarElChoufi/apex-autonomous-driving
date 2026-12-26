"""A simple exact car model, used for parking and at junctions."""

from __future__ import annotations

import math

from apex.car import CENTRE_AHEAD, WHEELBASE, Pose
from apex.interfaces import STEP, Command
from apex.simulator import Actuators


class KinematicCar:
    """Kinematic bicycle measured at the rear axle, with delayed actuators.

    The wheels roll without slipping, which is realistic at the moderate cornering of
    town driving, but not at the limit.
    """

    def __init__(self, pose: Pose, speed: float = 0.0):
        self.pose = pose
        self.speed = speed
        self.yaw_rate = 0.0
        self.acceleration = 0.0
        self.actuators = Actuators()

    @property
    def middle(self) -> tuple[float, float]:
        return self.pose.ahead(CENTRE_AHEAD)

    @property
    def sideways_speed(self) -> float:
        """Of the middle of the car, which swings out while turning."""
        return self.yaw_rate * CENTRE_AHEAD

    def step(self, command: Command) -> None:
        self.actuators.update(command, reversing=self.speed < 0)
        before = self.speed
        self.speed += self.actuators.acceleration * STEP
        if before * self.speed < 0:  # brakes stop the car, they do not push it back
            self.speed = self.actuators.acceleration = 0.0
        self.acceleration = (self.speed - before) / STEP
        self.yaw_rate = before * math.tan(self.actuators.steering) / WHEELBASE
        middle = self.pose.heading + self.yaw_rate * STEP / 2
        self.pose = Pose(self.pose.x + before * STEP * math.cos(middle),
                         self.pose.y + before * STEP * math.sin(middle),
                         self.pose.heading + self.yaw_rate * STEP)
