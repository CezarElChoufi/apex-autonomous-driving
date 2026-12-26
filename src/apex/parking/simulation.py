"""The simulated car in the lot, what it senses, and a complete parking attempt."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path as FilePath

from apex.actuators import Actuators
from apex.interfaces import STEP
from apex.kinematics import KinematicCar
from apex.localisation import Localisation, PoseSensors
from apex.parking import lot as lots
from apex.car import Rectangle, gap, outline
from apex.parking.driving import ParkingDriver
from apex.parking.evaluation import evaluate
from apex.parking.lot import Lot, ParkingScenario
from apex.parking.planner import Path

DRIVERS = {
    "planner": True,  # ours: plans around obstacles
    "direct": False,  # for comparison: the shortest manoeuvre, blind to obstacles
}


@dataclass(frozen=True)
class ParkingSensors(PoseSensors):
    obstacle_error: float  # m; where the parked cars seem to be, fixed during a run
    proximity_error: float  # m, of the short-range sensors


SENSORS = {
    "ideal": None,
    "normal": ParkingSensors(
        delay=2, position_error=0.03, position_drift=0.03, heading_error=math.radians(0.3),
        heading_drift=math.radians(0.2), speed_error=0.03, yaw_rate_error=0.005,
        obstacle_error=0.04, proximity_error=0.01),
    "poor": ParkingSensors(
        delay=4, position_error=0.08, position_drift=0.07, heading_error=math.radians(0.8),
        heading_drift=math.radians(0.5), speed_error=0.06, yaw_rate_error=0.01,
        obstacle_error=0.09, proximity_error=0.02),
}


class ParkingSenses(Localisation):
    """Position estimate plus what the car sees of its surroundings."""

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
    car, quality = KinematicCar(lot.start), SENSORS[sensors]
    localisation = ParkingSenses(quality, lot.start, seed) if quality else None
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


def save(result: Attempt, results: FilePath) -> FilePath:
    """Write the recording. Running the same case again replaces it."""
    folder = results / (f"park_{result.scenario.name}_{result.driver}_{result.sensors}"
                        f"_seed{result.seed}")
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
    return folder
