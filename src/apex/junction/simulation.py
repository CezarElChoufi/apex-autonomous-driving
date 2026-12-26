"""One complete passage through a junction: sense, decide, move, repeat."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from apex.car import CENTRE_AHEAD, LENGTH, Pose, Rectangle, gap, outline
from apex.interfaces import STEP, DetectedVehicle, Observation
from apex.junction.driving import DRIVERS, MapVehicle, blocks
from apex.junction.evaluation import evaluate
from apex.junction.roads import APPROACH, JunctionScenario, Route, conflicts, zones
from apex.junction.traffic import Traffic
from apex.kinematics import KinematicCar
from apex.localisation import Localisation, PoseSensors
from apex.perception import Surroundings, Tracker
from apex.sensors import SENSORS, SensorSuite

FINISH = 50.0  # m after the middle of the junction
OFF_THE_ROAD = 2.5  # m from the middle of our lane
RANGE = 140.0  # m that the sensors reach

# Position on the map is less exact on the road than in a car park.
POSITION = {
    "ideal": None,
    "normal": PoseSensors(
        delay=2, position_error=0.05, position_drift=0.08, heading_error=math.radians(0.15),
        heading_drift=math.radians(0.15), speed_error=0.05, yaw_rate_error=0.005),
    "poor": PoseSensors(
        delay=4, position_error=0.12, position_drift=0.15, heading_error=math.radians(0.4),
        heading_drift=math.radians(0.3), speed_error=0.1, yaw_rate_error=0.01),
}


class Senses:
    """What our driver knows: where we are, how fast we go, and who is around."""

    def __init__(self, sensors: str, start: Pose, seed: int, buildings: tuple[Rectangle, ...]):
        self.buildings = buildings
        self.position = Localisation(POSITION[sensors], start, seed) if POSITION[sensors] else None
        quality = SENSORS[sensors]
        if quality:
            self.suite = SensorSuite(quality, seed)
            # The tracker works from the middle of the car, this far ahead of the rear axle.
            self.surroundings = Surroundings(2 * CENTRE_AHEAD, Tracker(quality.reflection_drift))
            self.step, self.last_frame = -1, -1

    def update(self, car: KinematicCar, cars) -> tuple[Pose, float, list[MapVehicle]]:
        truth = self._in_view(car, cars)
        if self.position is None:
            return car.pose, car.speed, self._on_map(car.pose, truth)
        pose, speed = self.position.update(car)
        self.step += 1
        frame, motion = self.suite.measure(Observation(car.speed, 0.0, (), 0, truth), car)
        self.surroundings.move(motion)
        age = self.step - frame.number
        if frame.number > self.last_frame:
            self.last_frame = frame.number
            self.surroundings.measure(frame.detections, age)
        return pose, speed, self._on_map(pose, self.surroundings.vehicles(age))

    def _in_view(self, car: KinematicCar, cars) -> tuple[DetectedVehicle, ...]:
        """The truth about every car within range that no building hides, in our own axes."""
        x, y = car.middle
        bodies = [(other, other.body) for other in cars]
        bodies = [(o, b) for o, b in bodies if math.hypot(b.x - x, b.y - y) < RANGE]
        if not bodies:
            return ()
        places = np.array([(b.x, b.y) for _, b in bodies])
        hidden = np.zeros(len(bodies), bool)
        for building in self.buildings:
            hidden |= blocks(building, (x, y), places)
        cos, sin = math.cos(car.pose.heading), math.sin(car.pose.heading)
        seen = []
        for (other, body), unseen in zip(bodies, hidden):
            if unseen:
                continue
            dx, dy, turned = body.x - x, body.y - y, body.heading - car.pose.heading
            seen.append(DetectedVehicle(
                other.id, cos * dx + sin * dy, -sin * dx + cos * dy,
                other.speed * math.cos(turned), other.speed * math.sin(turned),
                other.acceleration))
        return tuple(seen)

    @staticmethod
    def _on_map(pose: Pose, vehicles) -> list[MapVehicle]:
        x, y = pose.ahead(CENTRE_AHEAD)
        cos, sin = math.cos(pose.heading), math.sin(pose.heading)
        return [MapVehicle(v.id, x + cos * v.x - sin * v.y, y + sin * v.x + cos * v.y,
                           cos * v.vx - sin * v.vy, sin * v.vx + cos * v.vy, v.acceleration)
                for v in vehicles]


@dataclass(frozen=True)
class Passage:
    scenario: JunctionScenario
    seed: int
    driver: str
    sensors: str
    route: Route
    outcome: str
    rows: list[dict]
    traffic: list[list[tuple[int, float, float, float]]]  # per step: id, x, y, heading
    seen: list[list[tuple[int, float, float, float]]]  # where our driver believed they were
    metrics: dict[str, float]
    checks: dict[str, bool]
    loop_ms_p95: float

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def drive_through(scenario: JunctionScenario, seed: int, driver_name: str = "careful",
                  sensors: str = "normal", window=None) -> Passage:
    random = np.random.default_rng([seed, 4])
    route, give_way, priority = zones(scenario)
    buildings = scenario.building_shapes()

    progress = APPROACH - random.uniform(*scenario.start_distance)
    x, y, heading = route.at(progress)
    car = KinematicCar(Pose(x - CENTRE_AHEAD * math.cos(heading),
                            y - CENTRE_AHEAD * math.sin(heading), heading),
                       float(random.uniform(*scenario.start_speed)))
    traffic = Traffic(scenario, seed)
    senses = Senses(sensors, car.pose, seed, buildings)
    driver = DRIVERS[driver_name](route, give_way, priority, scenario.speed_limit, buildings)
    finish = route.length - APPROACH + FINISH
    rows, others, seen, loop_ms, our_log = [], [], [], [], []
    outcome = None
    while outcome is None:
        started = time.perf_counter()
        pose, speed, vehicles = senses.update(car, traffic.cars)
        decision = driver.decide(*pose.ahead(CENTRE_AHEAD), pose.heading, speed, vehicles)
        loop_ms.append((time.perf_counter() - started) * 1000)

        body, now = outline(car.pose), len(rows) * STEP
        (progress,), (beside,) = route.locate(np.array([car.middle]))
        our_log.append((now, float(progress)))
        bodies = [(other.id, other.body) for other in traffic.cars]
        clearance = min((gap(body, b) for _, b in bodies
                         if math.hypot(b.x - body.x, b.y - body.y) < 25.0), default=math.nan)
        rows.append({
            "time": now, "x": body.x, "y": body.y, "heading": car.pose.heading,
            "speed": car.speed, "acceleration": car.acceleration,
            "steering": car.actuators.steering,
            "lateral_acceleration": car.speed * car.yaw_rate, "progress": float(progress),
            "path_error": float(beside), "clearance": clearance,
            "braking_caused": traffic.braking_caused, "chosen_speed": decision.chosen_speed,
            "reason": decision.reason})
        others.append([(id, b.x, b.y, b.heading) for id, b in bodies])
        seen.append([(v.id, v.x, v.y, v.heading) for v in vehicles] if sensors != "ideal" else [])
        if window:
            window.show(rows[-1], others[-1], vehicles)
        if clearance == 0.0:
            outcome = "collision"
        elif beside > OFF_THE_ROAD:
            outcome = "left the road"
        elif progress >= finish:
            outcome = "completed"
        elif now >= scenario.time_limit:
            outcome = "time limit"
        else:
            car.step(decision.command)
            traffic.step(body, car.speed)
    metrics, checks = evaluate(rows, outcome, _time_apart(route, our_log, traffic.log))
    return Passage(scenario, seed, driver_name, sensors, route, outcome, rows, others, seen,
                   metrics, checks, float(np.percentile(loop_ms, 95)))


def _time_apart(route: Route, ours: list[tuple[float, float]], log: dict) -> float | None:
    """The shortest time between us and another car using the same crossing point."""
    def interval(track, zone) -> tuple[float, float]:
        times, places = np.array(track).T
        entered = times[places >= zone[0] - LENGTH / 2]
        left = times[places >= zone[1] + LENGTH / 2]
        return (float(entered[0]) if len(entered) else math.inf,
                float(left[0]) if len(left) else math.inf)

    shortest = math.inf
    known: dict[str, list] = {}
    for other, track in log.values():
        for zone in known.setdefault(other.name, conflicts(route, other)):
            if zone.merging:
                continue
            our_entry, our_exit = interval(ours, zone.ours)
            their_entry, their_exit = interval(track, zone.theirs)
            apart = max(their_entry - our_exit, our_entry - their_exit)
            if math.isfinite(apart):
                shortest = min(shortest, apart)
    return shortest if math.isfinite(shortest) else None


def drive_through_case(case: tuple) -> dict:
    """Run one case and return only its summary. Used to spread cases over processes."""
    result = drive_through(*case)
    return {"scenario": result.scenario.name, "seed": result.seed, "driver": result.driver,
            "sensors": result.sensors, "passed": result.passed, "outcome": result.outcome,
            "failed_checks": " ".join(name for name, ok in result.checks.items() if not ok),
            "loop_ms_p95": result.loop_ms_p95, **result.metrics}


def save(result: Passage, results: Path) -> Path:
    """Write the recording. Running the same case again replaces it."""
    folder = results / (f"junction_{result.scenario.name}_{result.driver}_{result.sensors}"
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
               "loop_ms_p95": result.loop_ms_p95}
    (folder / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return folder
