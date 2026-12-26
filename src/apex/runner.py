"""Run a scenario, record it, and save or reload the recording."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import re
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from apex.evaluation import evaluate
from apex.interfaces import STEP, TrafficState
from apex.loop import DRIVERS, Drive, drive
from apex.scenario import Scenario
from apex.simulator import HighwaySimulator

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "results"
DATA = PROJECT / "data"


@dataclass(frozen=True)
class Run:
    scenario: Scenario
    seed: int
    driver: str
    sensors: str  # a name from SENSORS
    tracking: bool  # False: the driver gets raw detections
    outcome: str
    rows: list[dict]  # one per step: vehicle state, command and reasoning
    metrics: dict[str, float]
    checks: dict[str, bool]
    limits: dict[str, float]
    perception: dict[str, float]  # how well the driver's picture matched reality
    traffic: list[tuple[TrafficState, ...]]  # the other cars, one tuple per step
    seen: list[tuple[TrafficState, ...]]  # where the driver believed they were
    loop_ms_p95: float | None = None

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    @property
    def simulator(self) -> str:
        return f"highway-env {version('highway-env')}"


def execute(scenario: Scenario, seed: int, driver_name: str = "traffic",
            sensors: str = "normal", tracking: bool = True, window=None) -> Run:
    """Drive the scenario once: sense, decide, record, act, repeat."""
    return score(drive(HighwaySimulator(), scenario, seed, driver_name, sensors, tracking, window),
                 scenario, seed, driver_name, sensors, tracking)


def score(result: Drive, scenario, seed: int, driver_name: str, sensors: str, tracking: bool,
          kind: type = Run, **more) -> Run:
    """Judge a finished drive and put everything about it together."""
    metrics, checks, limits = evaluate(
        columns(result.rows), result.outcome, scenario.target_speed, scenario.limits)
    return kind(scenario, seed, driver_name, sensors, tracking, result.outcome, result.rows,
                metrics, checks, limits, result.perception, result.traffic, result.seen,
                result.loop_ms_p95, **more)


def execute_case(case: tuple) -> dict:
    """Run one case and return only its summary. Used to spread cases over processes."""
    return summarise(execute(*case))


def summarise(run: Run) -> dict:
    return {"scenario": run.scenario.name, "seed": run.seed, "driver": run.driver,
            "sensors": run.sensors, "tracking": run.tracking,
            "passed": run.passed, "outcome": run.outcome,
            "failed_checks": " ".join(name for name, ok in run.checks.items() if not ok),
            "fingerprint": fingerprint(run), "loop_ms_p95": run.loop_ms_p95, **run.metrics,
            **run.perception}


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
    """A short code that changes if any recorded value changes by about a millimetre.

    Different processors round the last digit differently (about 1e-12 m), so comparing
    every digit would report differences between computers that mean nothing.
    """
    recording = telemetry_csv(run.rows) + traffic_csv(run.traffic) + traffic_csv(run.seen)
    coarse = re.sub(r"-?\d+\.\d{6}", lambda number: f"{float(number[0]):.3f}", recording)
    return hashlib.sha256(coarse.replace("-0.000", "0.000").encode()).hexdigest()[:12]


def timeline(run: Run) -> list[tuple[float, str]]:
    """When the driver's reasoning changed: a readable log of the run."""
    events = [(run.rows[0]["time"], run.rows[0]["reason"])]
    for row in run.rows[1:]:
        if row["reason"] != events[-1][1]:
            events.append((row["time"], row["reason"]))
    return events + [(run.rows[-1]["time"], run.outcome)]


def folder_name(run: Run) -> str:
    sensors = run.sensors if run.tracking else f"{run.sensors}-raw"
    return f"{run.scenario.name}_{run.driver}_{sensors}_seed{run.seed}"


def save(run: Run, folder: Path | None = None) -> Path:
    """Write the recording. Running the same case again replaces it."""
    folder = folder or RESULTS / folder_name(run)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "telemetry.csv").write_bytes(telemetry_csv(run.rows).encode())
    (folder / "traffic.csv").write_bytes(traffic_csv(run.traffic).encode())
    (folder / "seen.csv").write_bytes(traffic_csv(run.seen).encode())
    summary = {
        "scenario": run.scenario.to_dict(),
        "seed": run.seed,
        "driver": run.driver,
        "sensors": run.sensors,
        "tracking": run.tracking,
        "outcome": run.outcome,
        "passed": run.passed,
        "metrics": run.metrics,
        "limits": run.limits,
        "checks": run.checks,
        "perception": run.perception,
        "timeline": timeline(run),
        "fingerprint": fingerprint(run),
        "step_s": STEP,
        "loop_ms_p95": run.loop_ms_p95,
        "code_version": _git_version(),
        "python": platform.python_version(),
        "simulator": run.simulator,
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
        traffic, seen = (_load_cars(folder / name, len(rows))
                         for name in ("traffic.csv", "seen.csv"))
    except FileNotFoundError as error:
        raise ValueError(f"{folder} is not a saved run ({Path(error.filename).name} is missing)"
                         ) from error
    if "road" not in summary["scenario"]:
        raise ValueError(f"{folder} cannot be replayed here. Watch it in the dashboard: "
                         "python -m apex dashboard")
    return Run(Scenario.from_dict(summary["scenario"]), summary["seed"], summary["driver"],
               summary["sensors"], summary["tracking"], summary["outcome"], rows,
               summary["metrics"], summary["checks"], summary["limits"], summary["perception"],
               traffic, seen, summary["loop_ms_p95"])


def _load_cars(path: Path, steps: int) -> list[tuple[TrafficState, ...]]:
    cars = [[] for _ in range(steps)]
    with path.open(newline="", encoding="utf-8") as file:
        for car in csv.DictReader(file):
            cars[int(car["step"])].append(TrafficState(
                int(car["id"]), *(float(car[k]) for k in ("x", "y", "heading", "speed"))))
    return [tuple(step) for step in cars]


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
