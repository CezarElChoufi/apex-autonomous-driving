"""Follow a planned parking path precisely, forwards and backwards, and correct if needed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from apex.interfaces import STEP, Command
from apex.parking.car import CENTRE_AHEAD, WHEELBASE, Pose, Rectangle, wrap
from apex.parking.planner import HybridAStar, Path, plan_directly
from apex.simulator import Actuators


@dataclass(frozen=True)
class ParkingDecision:
    command: Command
    reason: str


class Section:
    """A part of the path driven in one direction, with a speed for every point.

    The planned path jumps from one steering angle to another. A real steering wheel needs
    time for that, so we round the jumps off over a short distance and then calculate how
    slowly to drive for the wheel to keep up.
    """

    ROUNDING = 0.4  # m over which a jump in steering is spread
    TOP_SPEED = {1: 1.5, -1: 1.0}  # m/s, forwards and backwards
    CREEP = 0.1  # m/s, never slower than this while on the way
    BRAKING = 0.4  # m/s^2, gentle
    STEERING_SHARE = 0.7  # of the steering's top speed; the rest is for corrections

    def __init__(self, path: Path, first: int, end: int, steering_rate: float):
        x, y = path.x[first:end], path.y[first:end]
        keep = np.concatenate([[True], np.hypot(np.diff(x), np.diff(y)) > 1e-6])
        self.x, self.y = x[keep], y[keep]
        self.heading = path.heading[first:end][keep]
        self.direction = int(path.direction[first])
        steps = np.hypot(np.diff(self.x), np.diff(self.y))
        self.travelled = np.concatenate([[0.0], np.cumsum(steps)])
        self.length = float(self.travelled[-1])

        even = np.arange(0.0, self.length + 0.02, 0.02)
        curvature = np.interp(even, self.travelled, path.curvature[first:end][keep])
        half = round(self.ROUNDING / 0.02 / 2)
        padded = np.pad(curvature, half, mode="edge")
        rounded = np.convolve(padded, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")
        turning = np.abs(np.gradient(np.arctan(WHEELBASE * rounded), 0.02))
        speed = np.minimum(self.TOP_SPEED[self.direction],
                           self.STEERING_SHARE * steering_rate / np.maximum(turning, 1e-6))
        # Slow down in time for every slow point, and for the stop at the end.
        speed[-1] = 0.0
        for k in range(len(speed) - 2, -1, -1):
            speed[k] = min(speed[k], math.sqrt(speed[k + 1] ** 2 + 2 * self.BRAKING * 0.02))
        self.even, self.rounded, self.speed = even, rounded, speed
        self.slowing = np.gradient(speed**2 / 2, 0.02)  # acceleration that follows the plan

    def curvature_at(self, distance: float) -> float:
        return float(np.interp(distance, self.even, self.rounded))

    def speed_at(self, distance: float) -> tuple[float, float]:
        """(speed, acceleration) planned at a point. Only braking is anticipated."""
        speed = float(np.interp(distance, self.even, self.speed))
        slowing = min(0.0, float(np.interp(distance, self.even, self.slowing)))
        return max(self.CREEP, speed), slowing if speed > self.CREEP else 0.0


class PathFollower:
    """Drives one path. It stops at every point where the direction changes.

    Steering is the path's own curvature plus corrections for being beside the path and
    for pointing the wrong way. The heading correction has to change its sign when
    reversing, because then the rear of the car leads.
    """

    BESIDE_GAIN = 0.6  # 1/m^2
    HEADING_GAIN = 1.5  # 1/m
    SPEED_GAIN = 2.0
    PEDAL_DELAY = 0.3  # s before the car does what the pedals ask, so act that much earlier
    READY = 0.04  # rad; the wheels must point the right way before a section starts
    ARRIVED = 0.02  # m before the end of a section that count as there

    def __init__(self, path: Path, steering: float, steering_step: float):
        ends = np.flatnonzero(np.diff(path.direction)) + 1
        self.sections = [Section(path, a, b, steering_step / STEP)
                         for a, b in zip([0, *ends], [*ends, len(path.x)])]
        self.current = 0
        self.done = 0.0  # distance covered in the current section
        self.moving = False
        self.steering = steering  # our estimate of where the front wheels are
        self.steering_step = steering_step  # rad that the wheels can turn per step

    @property
    def finished(self) -> bool:
        return self.current >= len(self.sections)

    @property
    def direction(self) -> int:
        return self.sections[self.current].direction

    def drive(self, pose: Pose, speed: float, speed_limit: float) -> Command:
        section = self.sections[self.current]
        # Look for the nearest point close to the last one, never all over the path.
        near = np.flatnonzero(np.abs(section.travelled - self.done) < 1.0)
        distance = np.hypot(section.x[near] - pose.x, section.y[near] - pose.y)
        here = near[int(np.argmin(distance))]
        heading = section.heading[here]
        dx, dy = pose.x - section.x[here], pose.y - section.y[here]
        along = section.direction * (math.cos(heading) * dx + math.sin(heading) * dy)
        self.done = float(section.travelled[here]) + along
        beside = -math.sin(heading) * dx + math.cos(heading) * dy
        turned = wrap(pose.heading - heading - along * section.direction
                      * section.curvature_at(self.done))

        curvature = (section.curvature_at(self.done + abs(speed) * STEP)
                     - self.BESIDE_GAIN * beside
                     - section.direction * self.HEADING_GAIN * turned)
        steering = math.atan(WHEELBASE * curvature)
        self.steering += float(np.clip(steering - self.steering,
                                       -self.steering_step, self.steering_step))
        remaining = section.length - self.done
        wanted = slowing = 0.0
        if remaining > self.ARRIVED:
            self.moving = self.moving or abs(steering - self.steering) < self.READY
            if self.moving:
                wanted, slowing = section.speed_at(self.done + abs(speed) * self.PEDAL_DELAY)
                wanted = min(wanted, speed_limit)
                # A car that is already slower than planned must not brake to a halt early.
                slowing *= min(1.0, abs(speed) / wanted)
        elif abs(speed) < 0.03:
            self.current += 1
            self.done, self.moving = 0.0, False
        return Command(section.direction * slowing
                       + self.SPEED_GAIN * (section.direction * wanted - speed), steering)


class ProximityGuard:
    """The safety layer. It uses only the short-range sensors that measure the nearest gap.

    Those see what is really there, even if our position or our map of the parked cars is
    wrong. It works alone and last, so a mistake in planning cannot switch it off.
    """

    STOP = 0.07  # m; closer than this, stop for good and leave it to a person
    REACTION = 0.35  # s until the brakes really work
    BRAKING = 4.0  # m/s^2 that we count on; the brakes can do more
    SLOWEST = 0.1  # m/s
    FIRMNESS = 20.0  # m/s^2 of braking per m/s above the limit

    def speed_limit(self, nearest: float) -> float:
        """The speed from which we can still stop in time. 0 means stop now.

        Stopping takes speed * reaction + speed^2 / (2 * braking), solved here for speed.
        """
        room = nearest - self.STOP
        if room < 0:
            return 0.0
        return max(self.SLOWEST, self.BRAKING * (
            math.sqrt(self.REACTION**2 + 2 * room / self.BRAKING) - self.REACTION))

    def check(self, command: Command, speed: float, limit: float) -> Command:
        """Brake firmly if we are too fast, whatever the plan says."""
        excess = abs(speed) - limit
        if excess <= 0:
            return command if limit > 0 else Command(0.0, command.steering)
        braking = min(self.FIRMNESS * excess, Actuators.MAX_BRAKING)
        wanted = -math.copysign(braking, speed)
        # Keep the plan's command if it already brakes harder than that.
        harder = min if speed > 0 else max
        return Command(harder(wanted, command.acceleration), command.steering)


class ParkingDriver:
    """Plans, drives, checks the result and corrects it if it is not good enough."""

    # How to search, in this order until a way is found: (m of clearance, careful search).
    SEARCHES = ((0.35, False), (0.25, False), (0.25, True), (0.18, True))
    GOOD_ENOUGH = (0.12, 0.18, math.radians(2.0))  # sideways, lengthways, heading
    MAX_PLANS = 3

    def __init__(self, goal: Pose, obstacles: tuple[Rectangle, ...], steering_step: float,
                 avoid: bool = True):
        self.goal = goal
        self.steering_step = steering_step
        self.obstacles = obstacles
        self.avoid = avoid
        self.follower: PathFollower | None = None
        self.plans: list[Path] = []
        self.guard = ProximityGuard()
        self.done = False
        self.failed = ""  # why we gave up, if we did

    def decide(self, pose: Pose, speed: float, nearest: float) -> ParkingDecision:
        """`nearest` is the smallest gap around the car that the short-range sensors see."""
        stand_still = Command(-PathFollower.SPEED_GAIN * speed,
                              self.follower.steering if self.follower else 0.0)
        if self.done or self.failed:
            return ParkingDecision(stand_still, self.failed or "parked")
        speed_limit = self.guard.speed_limit(nearest)
        if speed_limit == 0.0 and self.avoid:
            self.failed = "stopped for safety"
            return ParkingDecision(self.guard.check(stand_still, speed, 0.0), self.failed)
        if self.follower is None or self.follower.finished:
            if self.follower and (self._good_enough(pose) or len(self.plans) >= self.MAX_PLANS):
                self.done = True
                return ParkingDecision(stand_still, "parked")
            path = self._plan(pose)
            if path is None:
                # A correction may be impossible; then the first attempt has to do.
                self.done = bool(self.plans)
                self.failed = "" if self.done else "no way in"
                return ParkingDecision(stand_still, self.failed or "parked")
            steering = self.follower.steering if self.follower else 0.0
            self.follower = PathFollower(path, steering, self.steering_step)
            self.plans.append(path)
            return ParkingDecision(stand_still, "planning" if len(self.plans) == 1
                                   else "correcting")
        direction = self.follower.direction
        if self.avoid:
            command = self.guard.check(self.follower.drive(pose, speed, speed_limit), speed,
                                       speed_limit)
        else:
            command = self.follower.drive(pose, speed, math.inf)
        return ParkingDecision(command, "driving forwards" if direction > 0 else "reversing")

    def _plan(self, pose: Pose) -> Path | None:
        if not self.avoid:
            return plan_directly(pose, self.goal)
        plans = (HybridAStar(self.obstacles, margin, careful).plan(pose, self.goal)
                 for margin, careful in self.SEARCHES)
        return next((plan for plan in plans if plan), None)

    def _good_enough(self, pose: Pose) -> bool:
        x, y = pose.ahead(CENTRE_AHEAD)
        goal_x, goal_y = self.goal.ahead(CENTRE_AHEAD)
        cos, sin = math.cos(self.goal.heading), math.sin(self.goal.heading)
        sideways = abs(-sin * (x - goal_x) + cos * (y - goal_y))
        lengthways = abs(cos * (x - goal_x) + sin * (y - goal_y))
        turned = abs(wrap(pose.heading - self.goal.heading))
        return all(error <= limit for error, limit in zip((sideways, lengthways, turned),
                                                          self.GOOD_ENOUGH))
