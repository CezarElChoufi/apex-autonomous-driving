"""The simulated car in the lot, what it senses, and a complete parking attempt."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path as FilePath

import numpy as np

from apex.interfaces import STEP, Command
from apex.parking import lot as lots
from apex.parking.car import WHEELBASE, Pose, Rectangle, gap, outline, wrap
from apex.parking.driving import ParkingDriver
from apex.parking.evaluation import evaluate
from apex.parking.lot import Lot, ParkingScenario
from apex.parking.planner import Path
from apex.perception import Odometry
from apex.sensors import OwnMotion
from apex.simulator import Actuators

DRIVERS = {
    "planner": True,  # ours: plans around obstacles
    "direct": False,  # for comparison: the shortest manoeuvre, blind to obstacles
}


@dataclass(frozen=True)
class ParkingSensors:
    """Error sizes (standard deviations). Assumptions, like those in `apex.sensors`."""

    delay: int  # steps
    position_error: float  # m, new in every reading
    position_drift: float  # m, changing slowly
    heading_error: float  # rad
    heading_drift: float
    obstacle_error: float  # m; where the parked cars seem to be, fixed during a run
    speed_error: float  # m/s
    yaw_rate_error: float  # rad/s
    proximity_error: float  # m, of the short-range sensors


SENSORS = {
    "ideal": None,
    "normal": ParkingSensors(2, 0.03, 0.03, math.radians(0.3), math.radians(0.2), 0.04,
                             0.03, 0.005, 0.01),
    "poor": ParkingSensors(4, 0.08, 0.07, math.radians(0.8), math.radians(0.5), 0.09,
                           0.06, 0.01, 0.02),
}


class ParkingCar:
    """Kinematic bicycle measured at the rear axle, with delayed actuators."""

    def __init__(self, pose: Pose):
        self.pose = pose
        self.speed = 0.0
        self.yaw_rate = 0.0
        self.acceleration = 0.0
        self.actuators = Actuators()

    def step(self, command: Command) -> None:
        self.actuators.update(command, reversing=self.speed < 0)
        before = self.speed
        self.speed += self.actuators.acceleration * STEP
        if before * self.speed < 0:  # brakes stop the car, they do not push it back
            self.speed = self.actuators.acceleration = 0.0
        self.acceleration = (self.speed - before) / STEP
        self.yaw_rate = before * math.tan(self.actuators.steering) / WHEELBASE
        middle = self.pose.heading + self.yaw_rate * STEP / 2
        self.pose = Pose(self.pose.x + before * STEP * math.cos(middle),
                         self.pose.y + before * STEP * math.sin(middle),
                         self.pose.heading + self.yaw_rate * STEP)


class Localisation:
    """Where are we? Combines late, noisy position readings with our own motion."""

    TRUST = 0.08  # share of each reading's disagreement that is corrected
    DRIFT_TIME = 5.0  # s

    def __init__(self, sensors: ParkingSensors, start: Pose, seed: int):
        self.sensors = sensors
        self.random = np.random.default_rng([seed, 2])
        self.odometry = Odometry(wheelbase=0.0, reverses=True)
        self.drift = self.random.normal(0.0, self._drift_sizes())
        self.waiting: deque = deque(maxlen=sensors.delay + 1)
        first = self._reading(start)
        self.odometry.position, self.odometry.heading = first[:2], first[2]

    def _drift_sizes(self) -> np.ndarray:
        s = self.sensors
        return np.array([s.position_drift, s.position_drift, s.heading_drift])

    def _reading(self, pose: Pose) -> np.ndarray:
        s, random = self.sensors, self.random
        keep = math.exp(-STEP / self.DRIFT_TIME)
        self.drift = keep * self.drift + random.normal(0.0, self._drift_sizes()) * math.sqrt(
            1 - keep**2)
        noise = random.normal(0.0, [s.position_error, s.position_error, s.heading_error])
        return np.array([pose.x, pose.y, pose.heading]) + self.drift + noise

    def update(self, car: ParkingCar) -> tuple[Pose, float]:
        s, random = self.sensors, self.random
        self.odometry.update(OwnMotion(car.speed + random.normal(0.0, s.speed_error),
                                       car.acceleration + random.normal(0.0, 0.05),
                                       car.yaw_rate + random.normal(0.0, s.yaw_rate_error)))
        self.waiting.append(self._reading(car.pose))
        # Compare the late reading with where we thought we were at that time.
        position, heading, _ = self.odometry.at(len(self.waiting) - 1)
        reading = self.waiting[0]
        self.odometry.position = self.odometry.position + self.TRUST * (reading[:2] - position)
        self.odometry.heading += self.TRUST * wrap(reading[2] - heading)
        return Pose(*map(float, self.odometry.position), self.odometry.heading), self.odometry.speed

    def proximity(self, clearance: float) -> float:
        return max(0.0, clearance + self.random.normal(0.0, self.sensors.proximity_error))

    def see(self, obstacles: tuple[Rectangle, ...]) -> tuple[Rectangle, ...]:
        """The parked cars, each a little out of place."""
        error = self.sensors.obstacle_error
        return tuple(replace(o, x=o.x + self.random.normal(0.0, error),
                             y=o.y + self.random.normal(0.0, error)) for o in obstacles)


@dataclass(frozen=True)
class Attempt:
    scenario: ParkingScenario
    seed: int
    driver: str
    sensors: str
    lot: Lot
    outcome: str
    rows: list[dict]
    plans: list[Path]
    planning_seconds: float
    metrics: dict[str, float]
    checks: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def attempt(scenario: ParkingScenario, seed: int, driver_name: str = "planner",
            sensors: str = "normal", window=None) -> Attempt:
    """One complete attempt: sense, decide, move, repeat until parked or stopped."""
    lot = lots.build(scenario, seed)
    car, quality = ParkingCar(lot.start), SENSORS[sensors]
    localisation = Localisation(quality, lot.start, seed) if quality else None
    seen = localisation.see(lot.obstacles) if localisation else lot.obstacles
    driver = ParkingDriver(lot.goal, seen, Actuators.STEERING_RATE * STEP,
                           avoid=DRIVERS[driver_name])
    rows, planning, still = [], 0.0, 0
    outcome = None
    while outcome is None:
        now = len(rows) * STEP
        believed, speed = localisation.update(car) if localisation else (car.pose, car.speed)
        body = outline(car.pose)
        clearance = min(gap(body, o) for o in lot.obstacles
                        if math.hypot(o.x - body.x, o.y - body.y) < o.length / 2 + 5.0)
        nearest = localisation.proximity(clearance) if localisation else clearance
        started, plans = time.perf_counter(), len(driver.plans)
        decision = driver.decide(believed, speed, nearest)
        if len(driver.plans) > plans:
            planning += time.perf_counter() - started
        rows.append({
            "time": now, "x": car.pose.x, "y": car.pose.y, "heading": car.pose.heading,
            "speed": car.speed, "steering": car.actuators.steering, "clearance": clearance,
            "believed_x": believed.x, "believed_y": believed.y,
            "believed_heading": believed.heading, "plan": len(driver.plans),
            "reason": decision.reason})
        if window:
            window.show(rows[-1], driver)
        still = still + 1 if abs(car.speed) < 0.02 else 0
        if clearance <= 0.0:
            outcome = "collision"
        elif driver.failed and abs(car.speed) < 0.02:
            outcome = driver.failed
        elif driver.done and still >= round(0.5 / STEP):
            outcome = "parked"
        elif now >= scenario.time_limit:
            outcome = "time limit"
        else:
            car.step(decision.command)
    metrics, checks = evaluate(
        car.pose, lot.goal, outcome, min(row["clearance"] for row in rows),
        sum(path.direction_changes for path in driver.plans) + max(0, len(driver.plans) - 1),
        rows[-1]["time"])
    return Attempt(scenario, seed, driver_name, sensors, lot, outcome, rows, driver.plans,
                   planning, metrics, checks)


def attempt_case(case: tuple) -> dict:
    """Run one case and return only its summary. Used to spread cases over processes."""
    result = attempt(*case)
    return {"scenario": result.scenario.name, "seed": result.seed, "driver": result.driver,
            "sensors": result.sensors, "passed": result.passed, "outcome": result.outcome,
            "failed_checks": " ".join(name for name, ok in result.checks.items() if not ok),
            "plans": len(result.plans), "planning_seconds": round(result.planning_seconds, 3),
            **result.metrics}


def save(result: Attempt, folder: FilePath) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "telemetry.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(result.rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()}
                         for row in result.rows)
    summary = {"scenario": result.scenario.to_dict(), "seed": result.seed,
               "driver": result.driver, "sensors": result.sensors, "outcome": result.outcome,
               "passed": result.passed, "metrics": result.metrics, "checks": result.checks,
               "plans": len(result.plans), "planning_seconds": result.planning_seconds}
    (folder / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
