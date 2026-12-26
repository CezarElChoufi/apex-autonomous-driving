"""Basic car control: our own steering and speed controllers, and the simplest driver.

Two separate controllers share the work, as in many real driver-assistance systems:

* Steering uses "pure pursuit". Pick a point on the wanted path a short distance ahead
  and steer along the circular arc that passes through it.
* Speed uses a "PI controller". Accelerate in proportion to the speed error (P),
  and slowly add a correction for error that persists, such as on a hill (I).

`BaselineDriver` (Milestone 1) uses these to follow its lane and slow down for bends. It
does not look at other cars. `apex.planner` builds the traffic-aware driver on top.
"""

from __future__ import annotations

import math

import numpy as np

from apex.interfaces import STEP, Command, Decision, Observation


BEND_SPAN = 4  # path points between those used to measure a bend


def part_ahead(points: np.ndarray) -> np.ndarray:
    """The part of a path that starts at the car."""
    return points[int(np.argmin(np.hypot(points[:, 0], points[:, 1]))):]


class PurePursuitSteering:
    LOOKAHEAD_TIME = 0.8  # s of travel; longer is smoother but cuts corners
    MIN_LOOKAHEAD = 6.0  # m

    def __init__(self, wheelbase: float, min_lookahead: float = MIN_LOOKAHEAD,
                 lookahead_time: float = LOOKAHEAD_TIME):
        self.wheelbase = wheelbase
        self.min_lookahead = min_lookahead
        self.lookahead_time = lookahead_time

    def steer(self, path: np.ndarray, speed: float) -> float:
        """`path` holds the points to drive through, starting beside the car."""
        # The geometry is exact when measured from the rear axle, half a wheelbase back.
        points = path + [self.wheelbase / 2, 0.0]
        distances = np.hypot(points[:, 0], points[:, 1])
        lookahead = max(self.min_lookahead, self.lookahead_time * speed)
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

    def accelerate(self, speed: float, wanted_speed: float, at_most: float = math.inf) -> float:
        """`at_most` caps the acceleration, for example to keep a distance."""
        error = wanted_speed - speed
        demand = self.PROPORTIONAL * error + self.INTEGRAL * (self.accumulated + error * STEP)
        limited = min(float(np.clip(demand, -self.MAX_BRAKING, self.MAX_ACCELERATION)), at_most)
        # "Anti-windup": at a limit, extra effort is impossible, so stop accumulating.
        # Otherwise the stored error would push the car past the target afterwards.
        if limited == demand:
            self.accumulated += error * STEP
        return limited


def bend_speed_limit(path: np.ndarray, comfortable_cornering: float,
                     comfortable_braking: float) -> float:
    """Highest speed now that still allows slowing comfortably for every bend in view."""
    # Compare points well apart, so that small errors in the path do not look like bends.
    before, here, after = path[:-2 * BEND_SPAN], path[BEND_SPAN:-BEND_SPAN], path[2 * BEND_SPAN:]
    a = np.linalg.norm(here - before, axis=1)
    b = np.linalg.norm(after - here, axis=1)
    c = np.linalg.norm(after - before, axis=1)
    first, second = here - before, after - before
    doubled_area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    curvature = 2.0 * doubled_area / (a * b * c)  # of the circle through three points
    # Cornering acceleration is speed^2 * curvature. Braking follows v^2 = v0^2 + 2ad.
    bend_speed_squared = comfortable_cornering / np.maximum(curvature, 1e-6)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    distance = np.maximum(0.0, path[0, 0] + np.concatenate([[0.0], np.cumsum(steps)]))[:len(a)]
    return float(np.sqrt(np.min(bend_speed_squared + 2.0 * comfortable_braking * distance)))


class BaselineDriver:
    COMFORTABLE_CORNERING = 2.5  # m/s^2
    PLANNED_BRAKING = 1.5  # m/s^2, below the controller's limit to leave a margin

    def __init__(self, wheelbase: float):
        self.steering = PurePursuitSteering(wheelbase)
        self.speed = SpeedController()

    def steering_speed_limit(self, path: np.ndarray) -> float:
        return bend_speed_limit(path, self.COMFORTABLE_CORNERING, self.PLANNED_BRAKING)

    def decide(self, observation: Observation) -> Decision:
        path = part_ahead(observation.lanes[observation.lane_index].points)
        bend_limit = self.steering_speed_limit(path)
        chosen_speed = min(observation.target_speed, bend_limit)
        reason = "slowing for bend" if bend_limit < observation.target_speed else "cruising"
        command = Command(
            acceleration=self.speed.accelerate(observation.speed, chosen_speed),
            steering=self.steering.steer(path, observation.speed),
        )
        return Decision(command, chosen_speed, reason)


class NoDriver:
    """Never steers, brakes or accelerates. It exists to prove that the tests can fail."""

    def __init__(self, wheelbase: float):
        pass

    def decide(self, observation: Observation) -> Decision:
        return Decision(Command(0.0, 0.0), observation.target_speed, "nobody is driving")
