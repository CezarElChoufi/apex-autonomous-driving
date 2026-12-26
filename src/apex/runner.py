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

from apex.driver import DRIVERS
from apex.evaluation import LIMITS, evaluate
from apex.interfaces import STEP
from apex.scenario import Scenario
from apex.simulator import HighwaySimulator

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "results"


@dataclass(frozen=True)
class Run:
    scenario: Scenario
    seed: int
    driver: str
    outcome: str
    rows: list[dict]  # one per step: vehicle state, command and reasoning
    metrics: dict[str, float]
    checks: dict[str, bool]
    loop_ms_p95: float | None = None

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def execute(scenario: Scenario, seed: int, driver_name: str = "baseline", window=None) -> Run:
    """Drive the scenario once: observe, decide, record, act, repeat."""
    simulator = HighwaySimulator()
    observation = simulator.reset(scenario, seed)
    driver = DRIVERS[driver_name](simulator.wheelbase)
    rows, loop_ms = [], []
    while True:
        started = time.perf_counter()
        decision = driver.decide(observation)
        rows.append(asdict(simulator.state) | {
            "commanded_acceleration": decision.command.acceleration,
            "commanded_steering": decision.command.steering,
            "chosen_speed": decision.chosen_speed,
            "reason": decision.reason,
        })
        if simulator.outcome:
            break
        observation = simulator.step(decision.command)
        loop_ms.append((time.perf_counter() - started) * 1000)
        if window:
            window.show(rows[-1])

    outcome = simulator.outcome
    metrics, checks = evaluate(columns(rows), outcome, scenario.target_speed)
    return Run(scenario, seed, driver_name, outcome, rows, metrics, checks,
               float(np.percentile(loop_ms, 95)))


def columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def telemetry_csv(rows: list[dict]) -> str:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return text.getvalue()


def fingerprint(rows: list[dict]) -> str:
    """A short code that changes if any recorded value changes."""
    return hashlib.sha256(telemetry_csv(rows).encode()).hexdigest()[:12]


def save(run: Run, folder: Path | None = None) -> Path:
    """Write telemetry.csv and run.json. Running the same case again replaces them."""
    folder = folder or RESULTS / f"{run.scenario.name}_{run.driver}_seed{run.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "telemetry.csv").write_bytes(telemetry_csv(run.rows).encode())
    summary = {
        "scenario": run.scenario.to_dict(),
        "seed": run.seed,
        "driver": run.driver,
        "outcome": run.outcome,
        "passed": run.passed,
        "metrics": run.metrics,
        "limits": LIMITS,
        "checks": run.checks,
        "fingerprint": fingerprint(run.rows),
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
            rows = [{k: v if k == "reason" else float(v) for k, v in row.items()}
                    for row in csv.DictReader(file)]
    except FileNotFoundError as error:
        raise ValueError(f"{folder} is not a saved run ({Path(error.filename).name} is missing)"
                         ) from error
    return Run(Scenario.from_dict(summary["scenario"]), summary["seed"], summary["driver"],
               summary["outcome"], rows, summary["metrics"], summary["checks"],
               summary["loop_ms_p95"])


def _git_version() -> str:
    try:
        result = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=PROJECT,
                                capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
