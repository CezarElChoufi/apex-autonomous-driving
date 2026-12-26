"""The drive itself: sense, decide, record, act, repeat. Works with any simulator."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from apex.driver import BaselineDriver, NoDriver
from apex.evaluation import PerceptionScore
from apex.interfaces import DetectedVehicle, Simulator, TrafficState, VehicleState
from apex.perception import Perception, RawPerception
from apex.planner import TrafficDriver, make_follower
from apex.sensors import SENSORS, SensorSuite, visible

DRIVERS = {
    "traffic": TrafficDriver,  # the current driver
    "follower": make_follower,  # the same, but it never changes lanes
    "baseline": BaselineDriver,  # Milestone 1: does not see other cars
    "none": NoDriver,
}


@dataclass(frozen=True)
class Drive:
    """Everything that was recorded, before it is scored."""

    outcome: str
    rows: list[dict]  # one per step: vehicle state, command and reasoning
    traffic: list[tuple[TrafficState, ...]]  # the other cars, one tuple per step
    seen: list[tuple[TrafficState, ...]]  # where the driver believed they were
    perception: dict[str, float]  # how well the driver's picture matched reality
    loop_ms_p95: float


def drive(simulator: Simulator, scenario, seed: int, driver_name: str, sensors: str,
          tracking: bool, window=None, make_suite=SensorSuite) -> Drive:
    """`make_suite` builds the sensors; the camera brings its own."""
    truth = simulator.reset(scenario, seed)
    driver = DRIVERS[driver_name](simulator.wheelbase)
    quality = SENSORS[sensors]
    if quality:
        suite = make_suite(quality, seed)
        perception = (Perception if tracking else RawPerception)(
            quality, simulator.wheelbase, **suite.TRACKING)
    score = PerceptionScore()
    rows, traffic, seen, loop_ms = [], [], [], []
    while True:
        started = time.perf_counter()
        observation, state = truth, simulator.state
        if quality:
            frame, motion = suite.measure(truth, state)
            observation = perception.update(frame, motion, truth.target_speed)
        decision = driver.decide(observation)
        rows.append(asdict(state) | {
            "commanded_acceleration": decision.command.acceleration,
            "commanded_steering": decision.command.steering,
            "chosen_speed": decision.chosen_speed,
            "reason": decision.reason,
            "seen_gap": decision.seen_gap,
        })
        traffic.append(simulator.traffic)
        if quality:
            seen.append(tuple(_on_the_road(car, state) for car in observation.vehicles))
            score.add(truth.vehicles, visible(truth.vehicles), observation.vehicles)
        else:
            seen.append(())
        if simulator.outcome:
            break
        truth = simulator.step(decision.command)
        loop_ms.append((time.perf_counter() - started) * 1000)
        if window:
            window.show(rows[-1], traffic[-1], seen[-1])
    return Drive(simulator.outcome, rows, traffic, seen, score.metrics(),
                 float(np.percentile(loop_ms, 95)))


def _on_the_road(car: DetectedVehicle, own: VehicleState) -> TrafficState:
    """Convert a position relative to our car into a position on the map, for display."""
    cos, sin = math.cos(own.heading), math.sin(own.heading)
    return TrafficState(car.id, own.x + cos * car.x - sin * car.y,
                        own.y + sin * car.x + cos * car.y,
                        own.heading + math.atan2(car.vy, max(car.vx, 1.0)),
                        math.hypot(car.vx, car.vy))
