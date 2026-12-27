"""Virtual sensors: turn the simulator's perfect knowledge into realistic, flawed readings.

What goes wrong here is what goes wrong with real radar and cameras: every reading is a
little off, some cars are missed, some detections are not cars at all, cars hide behind
other cars, lane markings disappear for a moment, and everything arrives late.

The error sizes are assumptions chosen for this project. They are not taken from a
datasheet, and these are simulated sensors, not recordings of real ones.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from apex.interfaces import (CAR_LENGTH, CAR_WIDTH, STEP, DetectedVehicle, Lane, Observation,
                             VehicleState)


@dataclass(frozen=True)
class SensorQuality:
    """Error sizes are standard deviations: about two thirds of errors are smaller."""

    delay: int  # steps between measuring and delivering
    distance_error: float  # m
    angle_error: float  # rad; sideways error grows with distance
    closing_error: float  # m/s
    reflection_drift: float  # m; echoes come from a slowly wandering spot on the body
    missed_near: float  # chance to miss a car within 50 m
    missed_far: float  # chance to miss a car 150 m away
    false_alarms: float  # average number of detections per frame that are not cars
    lane_offset_error: float  # m, new in every frame
    lane_offset_drift: float  # m, changing slowly over seconds
    lane_heading_error: float  # rad
    lane_curvature_error: float  # 1/m
    lane_loss_rate: float  # times per second that the lane markings disappear
    lane_loss_time: float  # s until they are back
    speed_error: float  # m/s, our own speedometer
    acceleration_error: float  # m/s^2, our own motion sensor
    yaw_rate_error: float  # rad/s, our own rotation sensor


SENSORS = {
    "ideal": None,  # the driver sees everything exactly, as in Milestone 2
    "normal": SensorQuality(
        delay=2, distance_error=0.4, angle_error=math.radians(0.3), closing_error=0.15,
        reflection_drift=0.4, missed_near=0.05, missed_far=0.3, false_alarms=0.1,
        lane_offset_error=0.05, lane_offset_drift=0.08, lane_heading_error=math.radians(0.15),
        lane_curvature_error=3e-5, lane_loss_rate=0.03, lane_loss_time=0.5,
        speed_error=0.1, acceleration_error=0.1, yaw_rate_error=0.005),
    "poor": SensorQuality(  # think of heavy rain
        delay=4, distance_error=1.0, angle_error=math.radians(0.8), closing_error=0.3,
        reflection_drift=0.8, missed_near=0.25, missed_far=0.7, false_alarms=0.5,
        lane_offset_error=0.12, lane_offset_drift=0.15, lane_heading_error=math.radians(0.4),
        lane_curvature_error=1e-4, lane_loss_rate=0.15, lane_loss_time=1.0,
        speed_error=0.2, acceleration_error=0.1, yaw_rate_error=0.01),
}


@dataclass(frozen=True)
class Detection:
    """One reading. It does not say which car it is, or whether it is one.

    Each reading states its own accuracy, so that the tracker can combine good and bad
    sensors. A camera cannot measure `closing`, which it expresses by a huge error.
    """

    distance: float
    angle: float  # positive to the left
    closing: float  # m/s at which the distance changes; negative when it shrinks
    distance_error: float  # standard deviations
    angle_error: float
    closing_error: float
    sure: bool = True  # if not, it can confirm a car we know, but not reveal a new one


@dataclass(frozen=True)
class SensorFrame:
    number: int  # step at which it was measured
    detections: tuple[Detection, ...]
    lanes: tuple[Lane, ...] | None  # None while the markings are lost


@dataclass(frozen=True)
class OwnMotion:
    """Our own speedometer and motion sensor. These arrive without delay."""

    speed: float
    acceleration: float
    yaw_rate: float


class SensorSuite:
    TRACKING = {}  # settings of the tracker that suit these sensors; empty means the usual ones
    DRIFT_TIME = 5.0  # s over which the slow lane error changes
    REFLECTION_TIME = 2.0  # s over which the reflecting spot on a car changes
    CLUTTER_AREA = ((-100.0, 150.0), (-12.0, 12.0))  # m, where false alarms appear

    def __init__(self, quality: SensorQuality, seed: int):
        self.quality = quality
        self.random = np.random.default_rng([seed, 1])  # separate from the scenario's draws
        self.waiting: deque[SensorFrame] = deque(maxlen=quality.delay + 1)
        self.step = 0
        self.drift = self.random.normal(0.0, quality.lane_offset_drift)
        self.reflection: dict[int, float] = {}  # by car
        self.lanes_return_at = 0

    def measure(self, truth: Observation, state: VehicleState) -> tuple[SensorFrame, OwnMotion]:
        self.waiting.append(SensorFrame(
            self.step, self._detect(truth, state), self._see_lanes(truth.lanes)))
        self.step += 1
        noise = self.random.normal
        motion = OwnMotion(state.speed + noise(0.0, self.quality.speed_error),
                           state.acceleration + noise(0.0, self.quality.acceleration_error),
                           state.yaw_rate + noise(0.0, self.quality.yaw_rate_error))
        return self.waiting[0], motion

    def _wander(self, value: float | None, size: float, seconds: float) -> float:
        """An error that changes slowly, so that averaging a few readings cannot remove it."""
        if value is None:
            return self.random.normal(0.0, size)
        keep = math.exp(-STEP / seconds)
        return keep * value + self.random.normal(0.0, size * math.sqrt(1 - keep**2))

    def _detect(self, truth: Observation, state: VehicleState) -> tuple[Detection, ...]:
        quality, random = self.quality, self.random
        errors = (quality.distance_error, quality.angle_error,
                  math.hypot(quality.closing_error, quality.speed_error))
        detections = []
        for vehicle in truth.vehicles:
            self.reflection[vehicle.id] = self._wander(
                self.reflection.get(vehicle.id), quality.reflection_drift, self.REFLECTION_TIME)
        for vehicle in visible(truth.vehicles):
            # The echo comes from somewhere along the car's body, not from its centre.
            pointing = math.atan2(vehicle.vy, max(vehicle.vx, 1.0))
            x = vehicle.x + self.reflection[vehicle.id] * math.cos(pointing)
            y = vehicle.y + self.reflection[vehicle.id] * math.sin(pointing)
            distance, angle = math.hypot(x, y), math.atan2(y, x)
            share = min(1.0, max(0.0, (distance - 50.0) / 100.0))
            missed = quality.missed_near + share * (quality.missed_far - quality.missed_near)
            if random.random() < missed:
                continue
            direction = (math.cos(angle), math.sin(angle))
            closing = ((vehicle.vx - state.speed) * direction[0]
                       + (vehicle.vy - state.sideways_speed) * direction[1])
            detections.append(Detection(
                max(0.5, distance + random.normal(0.0, quality.distance_error)),
                angle + random.normal(0.0, quality.angle_error),
                closing + random.normal(0.0, quality.closing_error), *errors))
        for _ in range(random.poisson(quality.false_alarms)):
            x, y = (random.uniform(*limits) for limits in self.CLUTTER_AREA)
            detections.append(Detection(math.hypot(x, y), math.atan2(y, x),
                                        random.uniform(-15.0, 15.0), *errors))
        random.shuffle(detections)  # the order carries no information either
        return tuple(detections)

    def _see_lanes(self, lanes: tuple[Lane, ...]) -> tuple[Lane, ...] | None:
        quality, random = self.quality, self.random
        self.drift = self._wander(self.drift, quality.lane_offset_drift, self.DRIFT_TIME)
        may_vanish = 0 < self.step >= self.lanes_return_at
        if random.random() < quality.lane_loss_rate * STEP and may_vanish:
            self.lanes_return_at = self.step + round(quality.lane_loss_time / STEP)
        # A camera fits one smooth curve, so all points of a frame are wrong together.
        offset = self.drift + random.normal(0.0, quality.lane_offset_error)
        heading = random.normal(0.0, quality.lane_heading_error)
        curvature = random.normal(0.0, quality.lane_curvature_error)
        end_error = random.normal(0.0, 1.0)
        if self.step < self.lanes_return_at:
            return None
        seen = []
        for lane in lanes:
            beside = int(np.argmin(np.hypot(*lane.points.T)))
            steps = np.linalg.norm(np.diff(lane.points, axis=0), axis=1)
            distance = np.concatenate([[0.0], np.cumsum(steps)])
            distance = distance - distance[beside]
            error = offset + heading * distance + curvature * distance**2 / 2
            seen.append(Lane(lane.points + _normals(lane.points) * error[:, None],
                             lane.remaining + end_error))
        return tuple(seen)


def visible(vehicles: tuple[DetectedVehicle, ...]) -> list[DetectedVehicle]:
    """The vehicles that are not hidden behind a nearer one."""
    in_view, blocked = [], []  # blocked: directions already covered, as (from, to)
    for vehicle in sorted(vehicles, key=lambda v: math.hypot(v.x, v.y)):
        distance, angle = math.hypot(vehicle.x, vehicle.y), math.atan2(vehicle.y, vehicle.x)
        if any(low < _nearest_turn(angle, (low + high) / 2) < high for low, high in blocked):
            continue
        in_view.append(vehicle)
        seen_from = angle - math.atan2(vehicle.vy, max(vehicle.vx, 1.0))
        half = (abs(math.sin(seen_from)) * CAR_LENGTH + abs(math.cos(seen_from)) * CAR_WIDTH) / 2
        covered = math.atan2(half, distance)
        blocked.append((angle - covered, angle + covered))
    return in_view


def _nearest_turn(angle: float, reference: float) -> float:
    """The same direction, written within half a turn of the reference."""
    return reference + (angle - reference + math.pi) % (2 * math.pi) - math.pi


def _normals(points: np.ndarray) -> np.ndarray:
    """Unit vectors pointing to the left of a line at each of its points."""
    direction = np.gradient(points, axis=0)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    return np.column_stack([-direction[:, 1], direction[:, 0]])
