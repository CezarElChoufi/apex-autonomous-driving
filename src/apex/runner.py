"""Run a scenario, record it, and save or reload the recording."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from apex.driver import BaselineDriver, NoDriver
from apex.evaluation import evaluate
from apex.interfaces import STEP, TrafficState
from apex.planner import TrafficDriver, make_follower
from apex.scenario import Scenario
from apex.simulator import HighwaySimulator

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "results"

DRIVERS = {
    "traffic": TrafficDriver,  # the current driver
    "follower": make_follower,  # the same, but it never changes lanes
    "baseline": BaselineDriver,  # Milestone 1: does not see other cars
    "none": NoDriver,
}


@dataclass(frozen=True)
class Run:
    scenario: Scenario
    seed: int
    driver: str
    outcome: str
    rows: list[dict]  # one per step: vehicle state, command and reasoning
    metrics: dict[str, float]
    checks: dict[str, bool]
    limits: dict[str, float]
    traffic: list[tuple[TrafficState, ...]]  # the other cars, one tuple per step
    loop_ms_p95: float | None = None

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def execute(scenario: Scenario, seed: int, driver_name: str = "traffic", window=None) -> Run:
    """Drive the scenario once: observe, decide, record, act, repeat."""
    simulator = HighwaySimulator()
    observation = simulator.reset(scenario, seed)
    driver = DRIVERS[driver_name](simulator.wheelbase)
    rows, traffic, loop_ms = [], [], []
    while True:
        started = time.perf_counter()
        decision = driver.decide(observation)
        rows.append(asdict(simulator.state) | {
            "commanded_acceleration": decision.command.acceleration,
            "commanded_steering": decision.command.steering,
            "chosen_speed": decision.chosen_speed,
            "reason": decision.reason,
        })
        traffic.append(simulator.traffic)
        if simulator.outcome:
            break
        observation = simulator.step(decision.command)
        loop_ms.append((time.perf_counter() - started) * 1000)
        if window:
            window.show(rows[-1], traffic[-1])

    outcome = simulator.outcome
    metrics, checks, limits = evaluate(
        columns(rows), outcome, scenario.target_speed, scenario.limits)
    return Run(scenario, seed, driver_name, outcome, rows, metrics, checks, limits, traffic,
               float(np.percentile(loop_ms, 95)))


def execute_case(case: tuple[Scenario, int, str]) -> dict:
    """Run one case and return only its summary. Used to spread cases over processes."""
    run = execute(*case)
    return {"scenario": run.scenario.name, "seed": run.seed, "driver": run.driver,
            "passed": run.passed, "outcome": run.outcome,
            "failed_checks": " ".join(name for name, ok in run.checks.items() if not ok),
            "fingerprint": fingerprint(run), "loop_ms_p95": run.loop_ms_p95, **run.metrics}


def columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def telemetry_csv(rows: list[dict]) -> str:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return text.getvalue()


def traffic_csv(traffic: list[tuple[TrafficState, ...]]) -> str:
    lines = ["step,id,x,y,heading,speed"]
    for step, cars in enumerate(traffic):
        lines += [f"{step},{car.id},{car.x:.6f},{car.y:.6f},{car.heading:.6f},{car.speed:.6f}"
                  for car in cars]
    return "\n".join(lines) + "\n"


def fingerprint(run: Run) -> str:
    """A short code that changes if any recorded value changes."""
    recording = telemetry_csv(run.rows) + traffic_csv(run.traffic)
    return hashlib.sha256(recording.encode()).hexdigest()[:12]


def timeline(run: Run) -> list[tuple[float, str]]:
    """When the driver's reasoning changed: a readable log of the run."""
    events = [(run.rows[0]["time"], run.rows[0]["reason"])]
    for row in run.rows[1:]:
        if row["reason"] != events[-1][1]:
            events.append((row["time"], row["reason"]))
    return events + [(run.rows[-1]["time"], run.outcome)]


def save(run: Run, folder: Path | None = None) -> Path:
    """Write the recording. Running the same case again replaces it."""
    folder = folder or RESULTS / f"{run.scenario.name}_{run.driver}_seed{run.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "telemetry.csv").write_bytes(telemetry_csv(run.rows).encode())
    (folder / "traffic.csv").write_bytes(traffic_csv(run.traffic).encode())
    summary = {
        "scenario": run.scenario.to_dict(),
        "seed": run.seed,
        "driver": run.driver,
        "outcome": run.outcome,
        "passed": run.passed,
        "metrics": run.metrics,
        "limits": run.limits,
        "checks": run.checks,
        "timeline": timeline(run),
        "fingerprint": fingerprint(run),
        "step_s": STEP,
        "loop_ms_p95": run.loop_ms_p95,
        "code_version": _git_version(),
        "python": platform.python_version(),
        "highway_env": version("highway-env"),
    }
    (folder / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return folder


def load(folder: Path) -> Run:
    """Read a saved run back exactly as it was recorded."""
    folder = Path(folder)
    try:
        summary = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        with (folder / "telemetry.csv").open(newline="", encoding="utf-8") as file:
            rows = [{k: _parse(k, v) for k, v in row.items()} for row in csv.DictReader(file)]
        traffic = [[] for _ in rows]
        with (folder / "traffic.csv").open(newline="", encoding="utf-8") as file:
            for car in csv.DictReader(file):
                traffic[int(car["step"])].append(TrafficState(
                    int(car["id"]), *(float(car[k]) for k in ("x", "y", "heading", "speed"))))
    except FileNotFoundError as error:
        raise ValueError(f"{folder} is not a saved run ({Path(error.filename).name} is missing)"
                         ) from error
    return Run(Scenario.from_dict(summary["scenario"]), summary["seed"], summary["driver"],
               summary["outcome"], rows, summary["metrics"], summary["checks"],
               summary["limits"], [tuple(cars) for cars in traffic], summary["loop_ms_p95"])


def _parse(name: str, text: str):
    if name == "reason":
        return text
    return int(text) if name in ("lane", "lane_count", "traffic_count") else float(text)


def _git_version() -> str:
    try:
        result = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=PROJECT,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
