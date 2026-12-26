"""The contract between the driving software and any simulator.

    Observation --> Driver --> Decision (contains a Command) --> Simulator
                                                  VehicleState <-- (evaluation only)

The driver receives an Observation and nothing else. The simulator's exact
VehicleState goes only to the telemetry and the evaluator, so a driver cannot use
information that a real car would not have.

With realistic sensing, two more steps sit between the simulator and the driver:

    exact Observation --> SensorSuite --> SensorFrame --> Perception --> Observation
     (simulator only)    (adds errors)                    (estimates)   (for the driver)

Units are metres, seconds and radians. Axes follow the automotive standard
ISO 8855: x points forward, y points left, and positive angles turn left. Lanes are
numbered from the left, starting at 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from apex.scenario import Scenario

STEP = 0.05  # seconds between decisions (20 per second)
CAR_LENGTH = 5.0
CAR_WIDTH = 2.0
LANE_WIDTH = 4.0


@dataclass(frozen=True)
class Lane:
    """The centre line of one lane near the car."""

    points: np.ndarray  # (n, 2) positions relative to the car, from behind it to ahead
    remaining: float = math.inf  # distance until the lane ends; infinite if it does not


@dataclass(frozen=True)
class DetectedVehicle:
    """Another road user, as a tracking system would report it."""

    id: int  # stays the same for the same vehicle
    x: float  # position of its centre relative to our car
    y: float
    vx: float  # its speed over the ground, along our axes
    vy: float
    acceleration: float  # along its direction of travel; negative when braking
    vy_uncertainty: float = 0.0  # standard deviation of vy, as judged by the tracker


@dataclass(frozen=True)
class Observation:
    """What the driver can see: exact with ideal sensors, otherwise an estimate."""

    speed: float
    target_speed: float  # cruise speed requested for this road
    lanes: tuple[Lane, ...]  # from left to right
    lane_index: int  # the lane our car is in
    vehicles: tuple[DetectedVehicle, ...] = ()


@dataclass(frozen=True)
class Command:
    """What the driver asks the car to do."""

    acceleration: float  # m/s^2, negative brakes
    steering: float  # front-wheel angle


@dataclass(frozen=True)
class Decision:
    """A command, plus the reasoning behind it for telemetry and display."""

    command: Command
    chosen_speed: float
    reason: str
    seen_gap: float = math.nan  # to the car ahead, as far as the driver knows


@dataclass(frozen=True)
class VehicleState:
    """The simulator's ground truth. Never give this to a driver."""

    time: float
    x: float
    y: float
    heading: float
    speed: float
    acceleration: float
    steering: float
    lateral_acceleration: float
    yaw_rate: float  # how fast the car rotates
    sideways_speed: float  # of the car's centre, along its own y axis
    progress: float  # distance travelled along the road
    across: float  # distance from the leftmost lane's centre, positive to the left
    lane: int
    lane_count: int
    lateral_error: float  # distance from the nearest lane centre, positive to the left
    traffic_count: int
    lead_gap: float  # to the nearest car in our path; not-a-number if there is none
    lead_speed: float
    braking_caused: float  # hardest braking of any car that is reacting to us


@dataclass(frozen=True)
class TrafficState:
    """One other road user, recorded for replay: either the truth or what was seen."""

    id: int
    x: float
    y: float
    heading: float
    speed: float


class Driver(Protocol):
    def decide(self, observation: Observation) -> Decision: ...


class Simulator(Protocol):
    wheelbase: float

    @property
    def state(self) -> VehicleState: ...

    @property
    def traffic(self) -> tuple[TrafficState, ...]: ...

    @property
    def outcome(self) -> str | None:
        """None while running, then "completed", "collision", "left the road" or "time limit"."""

    def reset(self, scenario: Scenario, seed: int) -> Observation: ...

    def step(self, command: Command) -> Observation: ...
