"""The lightweight simulator backend, built on HighwayEnv.

HighwayEnv supplies the lane shapes, our car's basic motion (a "kinematic bicycle":
the car goes where its wheels point, without tyre slip) and collision detection. This
file adds what a controller has to cope with in practice: actuators that respond with
a delay, air and rolling resistance, hills, and other road users.

HighwayEnv's y axis points right and its angles are clockwise. The conversion to the
project's axes (y to the left) happens only in this file.
"""

from __future__ import annotations

import math

import numpy as np
from highway_env.vehicle.kinematics import Vehicle

from apex.interfaces import (CAR_LENGTH, LANE_WIDTH, STEP, Command, DetectedVehicle, Lane,
                             Observation, TrafficState, VehicleState)
from apex.road import RoadPath
from apex.scenario import Scenario
from apex.traffic import BODY_OVERLAP, create_traffic

START_PROGRESS = 5.0
VIEW_AHEAD = 150.0
VIEW_BEHIND = 100.0
POINT_SPACING = 2.0  # wider spacing cuts across bends and skews the steering
GRAVITY = 9.81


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


def resistance(speed: float, grade: float) -> float:
    """Deceleration from rolling, air drag and slope. Typical textbook car values."""
    rolling = 0.1 if speed > 0 else 0.0
    return rolling + 0.0003 * speed**2 + GRAVITY * math.sin(math.atan(grade))


class HighwaySimulator:
    """Our car on a road with other road users. Implements the `Simulator` interface."""

    wheelbase = Vehicle.LENGTH  # HighwayEnv puts the axles at the bumpers

    def reset(self, scenario: Scenario, seed: int) -> Observation:
        random = np.random.default_rng(seed)
        start = scenario.start
        speed = random.uniform(*start.speed)
        right = start.lane * LANE_WIDTH + random.uniform(-start.offset, start.offset)
        turn = math.radians(random.uniform(-start.heading, start.heading))

        self.scenario = scenario
        self.path = RoadPath(scenario.road)
        self.road = self.path.build_road()
        self.car = Vehicle(self.road, self.path.position(START_PROGRESS, right),
                           self.path.heading(START_PROGRESS) + turn, speed)
        self.others = create_traffic(scenario, self.road, self.path, START_PROGRESS, random)
        self.road.vehicles = [self.car, *self.others]
        self.actuators = Actuators()
        self.steps = 0
        self.progress, self.right = START_PROGRESS, right
        self.braking_caused = 0.0

        self.stations = np.arange(START_PROGRESS - VIEW_BEHIND - POINT_SPACING,
                                  self.path.length + VIEW_AHEAD + 50.0, POINT_SPACING)
        self.lane_points = [self.path.lane_points(lane, self.stations)
                            for lane in range(scenario.road[0].lanes)]
        self.lane_ends = [self.path.lane_end(lane) for lane in range(scenario.road[0].lanes)]
        return self._observe()

    def step(self, command: Command) -> Observation:
        self._plan_traffic()
        self.actuators.update(command)
        acceleration = self.actuators.acceleration - resistance(
            self.car.speed, self.path.segment_at(self.progress).grade)
        # Brakes and hills may stop the car but never push it backwards.
        acceleration = max(acceleration, -self.car.speed / STEP)
        self.car.act({"acceleration": acceleration, "steering": -self.actuators.steering})
        self.road.step(STEP)
        self.steps += 1
        self.progress, self.right = self.path.locate(self.car.position, near=self.progress)
        return self._observe()

    def _plan_traffic(self) -> None:
        """Let every other car react to whoever is ahead of it, including us."""
        self.braking_caused = 0.0
        if not self.others:
            return
        progress = np.array([self.progress, *(car.progress for car in self.others)])
        right = np.array([self.right, *(car.right for car in self.others)])
        vehicles = [self.car, *self.others]
        accelerations = [self.car.action["acceleration"], *(c.acceleration for c in self.others)]
        for i, car in enumerate(self.others, start=1):
            leader = _nearest_ahead(i, progress, right)
            gap = math.inf if leader is None else progress[leader] - progress[i] - CAR_LENGTH
            car.plan(self.steps * STEP, float(gap), float(vehicles[leader or 0].speed),
                     float(accelerations[leader or 0]))
            if leader == 0:
                self.braking_caused = max(self.braking_caused, -car.acceleration)

    @property
    def lane_count(self) -> int:
        return self.path.segment_at(self.progress).lanes

    @property
    def lane(self) -> int:
        return int(np.clip(round(self.right / LANE_WIDTH), 0, self.lane_count - 1))

    @property
    def outcome(self) -> str | None:
        if self.car.crashed:
            return "collision"
        if not -0.5 <= self.right / LANE_WIDTH <= self.lane_count - 0.5:
            return "left the road"
        if self.progress >= self.path.length:
            return "completed"
        if self.steps * STEP >= self.scenario.time_limit:
            return "time limit"
        return None

    @property
    def state(self) -> VehicleState:
        slip = math.atan(math.tan(self.actuators.steering) / 2)
        yaw_rate = self.car.speed * math.sin(slip) / (self.wheelbase / 2)
        lead_gap = lead_speed = math.nan
        if self.others:
            leader = _nearest_ahead(
                0, np.array([self.progress, *(car.progress for car in self.others)]),
                np.array([self.right, *(car.right for car in self.others)]))
            if leader is not None:
                car = self.others[leader - 1]
                lead_gap, lead_speed = car.progress - self.progress - CAR_LENGTH, car.speed
        return VehicleState(
            time=self.steps * STEP,
            x=float(self.car.position[0]),
            y=-float(self.car.position[1]),
            heading=-float(self.car.heading),
            speed=float(self.car.speed),
            acceleration=float(self.car.action["acceleration"]),
            steering=self.actuators.steering,
            lateral_acceleration=float(self.car.speed) * yaw_rate,
            yaw_rate=float(yaw_rate),
            sideways_speed=float(self.car.speed) * math.sin(slip),
            progress=self.progress,
            across=-self.right,
            lane=self.lane,
            lane_count=self.lane_count,
            lateral_error=self.lane * LANE_WIDTH - self.right,
            traffic_count=len(self.others),
            lead_gap=float(lead_gap),
            lead_speed=float(lead_speed),
            braking_caused=float(self.braking_caused),
        )

    @property
    def traffic(self) -> tuple[TrafficState, ...]:
        return tuple(TrafficState(car.id, float(car.position[0]), -float(car.position[1]),
                                  -float(car.heading), float(car.speed)) for car in self.others)

    def _observe(self) -> Observation:
        first, last = np.searchsorted(
            self.stations, [self.progress - VIEW_BEHIND, self.progress + VIEW_AHEAD])
        lanes = tuple(
            Lane(self._to_car_axes(self.lane_points[lane][first:last]),
                 self.lane_ends[lane] - self.progress)
            for lane in range(self.lane_count))
        vehicles = []
        if self.others:
            relative = self._to_car_axes(np.array([car.position for car in self.others]))
            for car, (x, y) in zip(self.others, relative):
                if -VIEW_BEHIND <= x <= VIEW_AHEAD:
                    turned = self.car.heading - car.heading
                    vehicles.append(DetectedVehicle(
                        car.id, float(x), float(y), float(car.speed * math.cos(turned)),
                        float(car.speed * math.sin(turned)), float(car.acceleration)))
        return Observation(speed=float(self.car.speed), target_speed=self.scenario.target_speed,
                           lanes=lanes, lane_index=self.lane, vehicles=tuple(vehicles))

    def _to_car_axes(self, positions: np.ndarray) -> np.ndarray:
        cos, sin = math.cos(self.car.heading), math.sin(self.car.heading)
        dx, dy = (positions - self.car.position).T
        return np.column_stack([cos * dx + sin * dy, sin * dx - cos * dy])


def _nearest_ahead(own: int, progress: np.ndarray, right: np.ndarray) -> int | None:
    """Index of the closest car ahead whose body is in the way sideways, if any."""
    ahead = (progress > progress[own]) & (np.abs(right - right[own]) < BODY_OVERLAP)
    if not ahead.any():
        return None
    return int(np.argmin(np.where(ahead, progress, np.inf)))
