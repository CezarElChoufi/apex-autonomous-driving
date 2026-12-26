"""The contract between the driving software and any simulator.

    Observation --> Driver --> Decision (contains a Command) --> Simulator
                                                  VehicleState <-- (evaluation only)

The driver receives an Observation and nothing else. The simulator's exact
VehicleState goes only to the telemetry and the evaluator, so a driver cannot use
information that a real car would not have.

Units are metres, seconds and radians. Axes follow the automotive standard
ISO 8855: x points forward, y points left, and positive angles turn left.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from apex.scenario import Scenario

STEP = 0.05  # seconds between decisions (20 per second)


@dataclass(frozen=True)
class Observation:
    """What the driver can see.

    For now the simulator fills this in exactly, without noise. Milestone 3 replaces
    these ideal values with noisy sensor and camera estimates.
    """

    speed: float
    target_speed: float  # cruise speed requested for this road
    lane_ahead: tuple[tuple[float, float], ...]  # lane-centre points, relative to the car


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
    progress: float  # distance travelled along the lane
    lateral_error: float  # distance from the lane centre, positive to the left


class Driver(Protocol):
    def decide(self, observation: Observation) -> Decision: ...


class Simulator(Protocol):
    wheelbase: float

    @property
    def state(self) -> VehicleState: ...

    @property
    def outcome(self) -> str | None:
        """None while running, then "completed", "left the road" or "time limit"."""

    def reset(self, scenario: Scenario, seed: int) -> Observation: ...

    def step(self, command: Command) -> Observation: ...
