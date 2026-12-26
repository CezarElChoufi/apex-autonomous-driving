"""The lightweight simulator backend, built on HighwayEnv.

HighwayEnv supplies the lane shapes and the vehicle motion (a "kinematic bicycle":
the car goes where its wheels point, without tyre slip). This file adds what a
controller has to cope with in practice: actuators that respond with a delay,
air and rolling resistance, and hills.

HighwayEnv's y axis points right and its angles are clockwise. The conversion to
the project's axes (y to the left) happens only in this file.
"""

from __future__ import annotations

import math

import numpy as np
from highway_env.road.lane import CircularLane, LineType, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.kinematics import Vehicle

from apex.interfaces import STEP, Command, Observation, VehicleState
from apex.scenario import RoadSegment, Scenario

LANE_WIDTH = 4.0
START_PROGRESS = 5.0
VIEW_DISTANCE = 120.0
VIEW_SPACING = 2.0  # wider spacing cuts across bends and skews the steering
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

    def update(self, command: Command) -> None:
        if not (math.isfinite(command.acceleration) and math.isfinite(command.steering)):
            raise ValueError(f"The driver sent an invalid command: {command}")
        wanted = float(np.clip(command.acceleration, -self.MAX_BRAKING, self.MAX_ACCELERATION))
        blend = 1.0 - math.exp(-STEP / self.ACCELERATION_LAG)
        self.acceleration += blend * (wanted - self.acceleration)

        wanted = float(np.clip(command.steering, -self.MAX_STEERING, self.MAX_STEERING))
        largest_change = self.STEERING_RATE * STEP
        self.steering += float(np.clip(wanted - self.steering, -largest_change, largest_change))


def resistance(speed: float, grade: float) -> float:
    """Deceleration from rolling, air drag and slope. Typical textbook car values."""
    rolling = 0.1 if speed > 0 else 0.0
    return rolling + 0.0003 * speed**2 + GRAVITY * math.sin(math.atan(grade))


class RoadPath:
    """Joins the scenario's segments into one lane measured by distance travelled."""

    def __init__(self, segments: tuple[RoadSegment, ...]):
        self.segments = segments
        self.lanes = []
        self.starts = []
        self.length = 0.0
        position, heading = np.zeros(2), 0.0
        for segment in segments:
            lane = self._make_lane(segment, position, heading)
            self.lanes.append(lane)
            self.starts.append(self.length)
            self.length += segment.length
            position, heading = lane.position(segment.length, 0), lane.heading_at(segment.length)

    @staticmethod
    def _make_lane(segment: RoadSegment, start: np.ndarray, heading: float):
        style = {"width": LANE_WIDTH, "line_types": (LineType.CONTINUOUS,) * 2}
        if segment.radius is None:
            direction = np.array([math.cos(heading), math.sin(heading)])
            return StraightLane(start, start + segment.length * direction, **style)
        side = 1 if segment.turn == "right" else -1
        to_centre = side * np.array([-math.sin(heading), math.cos(heading)])
        start_angle = heading - side * math.pi / 2
        return CircularLane(
            start + segment.radius * to_centre, segment.radius, start_angle,
            start_angle + side * segment.length / segment.radius,
            clockwise=side == 1, **style,
        )

    def index_at(self, progress: float) -> int:
        """Which segment a distance falls in. Past either end, the nearest one."""
        return max(0, int(np.searchsorted(self.starts, progress, side="right")) - 1)

    def position(self, progress: float) -> np.ndarray:
        i = self.index_at(progress)
        return self.lanes[i].position(progress - self.starts[i], 0)

    def heading(self, progress: float) -> float:
        i = self.index_at(progress)
        return self.lanes[i].heading_at(progress - self.starts[i])

    def grade(self, progress: float) -> float:
        return self.segments[self.index_at(progress)].grade

    def locate(self, position: np.ndarray, near: float) -> tuple[float, float]:
        """Return (progress, offset to the right), searching forwards from `near`."""
        i = self.index_at(near)
        while True:
            along, right = self.lanes[i].local_coordinates(position)
            if along <= self.lanes[i].length or i == len(self.lanes) - 1:
                return self.starts[i] + float(along), float(right)
            i += 1

    def build_road(self) -> Road:
        network = RoadNetwork()
        for i, lane in enumerate(self.lanes):
            network.add_lane(str(i), str(i + 1), lane)
        return Road(network=network, np_random=np.random.RandomState(0))


class HighwaySimulator:
    """One car on one lane. Implements the `Simulator` interface."""

    wheelbase = Vehicle.LENGTH  # HighwayEnv puts the axles at the bumpers

    def reset(self, scenario: Scenario, seed: int) -> Observation:
        random = np.random.default_rng(seed)
        start = scenario.start
        speed = random.uniform(*start.speed)
        right = random.uniform(-start.offset, start.offset)
        turn = math.radians(random.uniform(-start.heading, start.heading))

        self.scenario = scenario
        self.path = RoadPath(scenario.road)
        self.road = self.path.build_road()
        self.car = Vehicle(self.road, self.path.lanes[0].position(START_PROGRESS, right),
                           self.path.heading(START_PROGRESS) + turn, speed)
        self.road.vehicles.append(self.car)
        self.actuators = Actuators()
        self.steps = 0
        self.progress, self.right = START_PROGRESS, right
        return self._observe()

    def step(self, command: Command) -> Observation:
        self.actuators.update(command)
        acceleration = self.actuators.acceleration - resistance(
            self.car.speed, self.path.grade(self.progress))
        # Brakes and hills may stop the car but never push it backwards.
        acceleration = max(acceleration, -self.car.speed / STEP)
        self.car.act({"acceleration": acceleration, "steering": -self.actuators.steering})
        self.road.step(STEP)
        self.steps += 1
        self.progress, self.right = self.path.locate(self.car.position, near=self.progress)
        return self._observe()

    @property
    def outcome(self) -> str | None:
        if abs(self.right) > LANE_WIDTH / 2:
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
        return VehicleState(
            time=self.steps * STEP,
            x=float(self.car.position[0]),
            y=-float(self.car.position[1]),
            heading=-float(self.car.heading),
            speed=float(self.car.speed),
            acceleration=float(self.car.action["acceleration"]),
            steering=self.actuators.steering,
            lateral_acceleration=float(self.car.speed) * yaw_rate,
            progress=self.progress,
            lateral_error=-self.right,
        )

    def _observe(self) -> Observation:
        cos, sin = math.cos(self.car.heading), math.sin(self.car.heading)
        points = []
        for distance in np.arange(0.0, VIEW_DISTANCE + 0.1, VIEW_SPACING):
            dx, dy = self.path.position(self.progress + distance) - self.car.position
            points.append((float(cos * dx + sin * dy), float(sin * dx - cos * dy)))
        return Observation(speed=float(self.car.speed), target_speed=self.scenario.target_speed,
                           lane_ahead=tuple(points))
