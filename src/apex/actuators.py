"""How our car's engine, brakes and steering respond. Shared by every simulator."""

from __future__ import annotations

import math

import numpy as np

from apex.interfaces import STEP, Command


class Actuators:
    """Engine, brakes and steering that take time to follow a command.

    The numbers are plausible assumptions for a passenger car, not measurements.
    """

    MAX_ACCELERATION = 3.0
    MAX_BRAKING = 8.0
    ACCELERATION_LAG = 0.3  # s to close about 63% of the gap to the command
    MAX_STEERING = 0.6  # rad at the front wheels
    STEERING_RATE = 0.7  # rad/s

    def __init__(self):
        self.acceleration = 0.0
        self.steering = 0.0

    def update(self, command: Command, reversing: bool = False) -> None:
        if not (math.isfinite(command.acceleration) and math.isfinite(command.steering)):
            raise ValueError(f"The driver sent an invalid command: {command}")
        # When reversing, braking means accelerating forwards.
        limits = ((-self.MAX_ACCELERATION, self.MAX_BRAKING) if reversing
                  else (-self.MAX_BRAKING, self.MAX_ACCELERATION))
        wanted = float(np.clip(command.acceleration, *limits))
        blend = 1.0 - math.exp(-STEP / self.ACCELERATION_LAG)
        self.acceleration += blend * (wanted - self.acceleration)

        wanted = float(np.clip(command.steering, -self.MAX_STEERING, self.MAX_STEERING))
        largest_change = self.STEERING_RATE * STEP
        self.steering += float(np.clip(wanted - self.steering, -largest_change, largest_change))
