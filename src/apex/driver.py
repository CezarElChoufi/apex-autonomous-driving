"""The baseline driver: our own steering and speed control.

Two separate controllers share the work, as in many real driver-assistance systems:

* Steering uses "pure pursuit". Pick a point on the lane centre a short distance
  ahead and steer along the circular arc that passes through it.
* Speed uses a "PI controller". Accelerate in proportion to the speed error (P),
  and slowly add a correction for error that persists, such as on a hill (I).

Before a bend, the driver also works out the highest comfortable speed from the
bend's radius and starts braking early enough to reach it.
"""

from __future__ import annotations

import math

import numpy as np

from apex.interfaces import STEP, Command, Decision, Observation


class PurePursuitSteering:
    LOOKAHEAD_TIME = 0.8  # s of travel; longer is smoother but cuts corners
    MIN_LOOKAHEAD = 6.0  # m

    def __init__(self, wheelbase: float):
        self.wheelbase = wheelbase

    def steer(self, observation: Observation) -> float:
        # The geometry is exact when measured from the rear axle, half a wheelbase back.
        points = np.array(observation.lane_ahead) + [self.wheelbase / 2, 0.0]
        distances = np.hypot(points[:, 0], points[:, 1])
        lookahead = max(self.MIN_LOOKAHEAD, self.LOOKAHEAD_TIME * observation.speed)
        lookahead = float(np.clip(lookahead, distances[0], distances[-1]))
        ahead = max(1, int(np.argmax(distances >= lookahead)))
        fraction = (lookahead - distances[ahead - 1]) / (distances[ahead] - distances[ahead - 1])
        x, y = points[ahead - 1] + fraction * (points[ahead] - points[ahead - 1])
        # An arc through the origin and (x, y) has curvature 2y / distance^2.
        curvature = 2.0 * y / (x**2 + y**2)
        return math.atan(self.wheelbase * curvature)


class SpeedController:
    PROPORTIONAL = 1.2  # m/s^2 per m/s of error
    INTEGRAL = 0.15  # m/s^2 per m/s of error, per second
    MAX_ACCELERATION = 2.0  # comfort limits
    MAX_BRAKING = 3.0

    def __init__(self):
        self.accumulated = 0.0

    def accelerate(self, speed: float, wanted_speed: float) -> float:
        error = wanted_speed - speed
        demand = self.PROPORTIONAL * error + self.INTEGRAL * (self.accumulated + error * STEP)
        limited = float(np.clip(demand, -self.MAX_BRAKING, self.MAX_ACCELERATION))
        # "Anti-windup": at a limit, extra effort is impossible, so stop accumulating.
        # Otherwise the stored error would push the car past the target afterwards.
        if limited == demand:
            self.accumulated += error * STEP
        return limited


def bend_speed_limit(lane_ahead, comfortable_cornering: float, comfortable_braking: float) -> float:
    """Highest speed now that still allows slowing comfortably for every bend in view."""
    points = np.array(lane_ahead)
    before, here, after = points[:-2], points[1:-1], points[2:]
    a = np.linalg.norm(here - before, axis=1)
    b = np.linalg.norm(after - here, axis=1)
    c = np.linalg.norm(after - before, axis=1)
    first, second = here - before, after - before
    doubled_area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    curvature = 2.0 * doubled_area / (a * b * c)  # of the circle through three points
    # Cornering acceleration is speed^2 * curvature. Braking follows v^2 = v0^2 + 2ad.
    bend_speed_squared = comfortable_cornering / np.maximum(curvature, 1e-6)
    distance = np.concatenate([[0.0], np.cumsum(a)[:-1]])  # to the first of the three points
    return float(np.sqrt(np.min(bend_speed_squared + 2.0 * comfortable_braking * distance)))


class BaselineDriver:
    COMFORTABLE_CORNERING = 2.5  # m/s^2
    PLANNED_BRAKING = 1.5  # m/s^2, below the controller's limit to leave a margin

    def __init__(self, wheelbase: float):
        self.steering = PurePursuitSteering(wheelbase)
        self.speed = SpeedController()

    def decide(self, observation: Observation) -> Decision:
        bend_limit = bend_speed_limit(
            observation.lane_ahead, self.COMFORTABLE_CORNERING, self.PLANNED_BRAKING)
        chosen_speed = min(observation.target_speed, bend_limit)
        reason = "slowing for bend" if bend_limit < observation.target_speed else "cruising"
        command = Command(
            acceleration=self.speed.accelerate(observation.speed, chosen_speed),
            steering=self.steering.steer(observation),
        )
        return Decision(command, chosen_speed, reason)


class NoDriver:
    """Never steers, brakes or accelerates. It exists to prove that the tests can fail."""

    def __init__(self, wheelbase: float):
        pass

    def decide(self, observation: Observation) -> Decision:
        return Decision(Command(0.0, 0.0), observation.target_speed, "nobody is driving")


DRIVERS = {"baseline": BaselineDriver, "none": NoDriver}
