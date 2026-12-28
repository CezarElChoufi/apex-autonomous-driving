"""Starts drives in MetaDrive's own environment and brings the results back."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from apex import runner
from apex.carfinder import best_model
from apex.interfaces import TrafficState
from apex.loop import Drive
from apex.runner import PROJECT, Run
from apex.window import WindowClosed
from apex.world3d.scenarios import World3DScenario

ENVIRONMENT = PROJECT / ".venv-metadrive"
SETUP = r"""MetaDrive is not set up yet, or not completely. In the project folder, run once:
  py -3.13 -m venv .venv-metadrive
  .\.venv-metadrive\Scripts\python.exe -m pip install -r requirements-metadrive.txt"""


@dataclass(frozen=True)
class Run3D(Run):
    scene: dict = field(default_factory=dict)  # the road seen from above
    graphics: str | None = None  # the graphics card that drew the window
    simulator: str = ""


def python() -> Path:
    """The Python of MetaDrive's environment."""
    own = os.environ.get("APEX_METADRIVE_PYTHON")
    places = [Path(own)] if own else [
        ENVIRONMENT / "Scripts" / "python.exe", ENVIRONMENT / "bin" / "python"]
    for place in places:
        if place.is_file():
            return place
    raise ValueError(SETUP)


def surroundings() -> dict[str, str]:
    """Environment variables with which MetaDrive's Python finds this project's code."""
    return os.environ | {"PYTHONPATH": str(PROJECT / "src"), "PYTHONUTF8": "1"}


def make_pictures(folder: Path, first_road: int, pictures: int) -> int:
    """Make labelled camera pictures for training. Shows the progress while it works."""
    return subprocess.run([python(), "-m", "apex.world3d.pictures", folder, str(first_road),
                           str(pictures)], cwd=PROJECT, env=surroundings()).returncode


def make_showreel(video: Path) -> int:
    """Make the short upright video that `configs/showreel.toml` describes."""
    return subprocess.run([python(), "-m", "apex.world3d.showreel",
                           PROJECT / "configs" / "showreel.toml", best_model(), video],
                          cwd=PROJECT, env=surroundings()).returncode


def execute(scenario: World3DScenario, seed: int, driver_name: str = "traffic",
            sensors: str = "normal", tracking: bool = True, window: bool = False,
            video: Path | None = None, title: str = "APEX Autonomous") -> Run3D:
    request = {"scenario": scenario.to_dict(), "seed": seed, "driver": driver_name,
               "sensors": sensors, "tracking": tracking, "window": window,
               "video": str(video) if video else None, "title": title,
               "model": str(best_model())}
    interpreter = python()
    with tempfile.TemporaryDirectory() as folder:
        question, reply = Path(folder) / "request.json", Path(folder) / "answer.json"
        question.write_text(json.dumps(request), encoding="utf-8")
        done = subprocess.run(
            [interpreter, "-m", "apex.world3d.worker", question, reply], cwd=PROJECT,
            env=surroundings(), capture_output=True, text=True, encoding="utf-8",
            errors="replace")
        if not reply.is_file():
            if window and done.returncode == 0:
                raise WindowClosed
            if "ModuleNotFoundError" in done.stderr:
                raise ValueError(SETUP)
            last_words = "\n".join((done.stdout + done.stderr).strip().splitlines()[-15:])
            raise ValueError(f"MetaDrive stopped with code {done.returncode}:\n{last_words}")
        answer = json.loads(reply.read_text(encoding="utf-8"))
    traffic, seen = ([tuple(TrafficState(*car) for car in cars) for cars in answer[name]]
                     for name in ("traffic", "seen"))
    result = Drive(answer["outcome"], answer["rows"], traffic, seen, answer["perception"],
                   answer["loop_ms_p95"])
    return runner.score(result, scenario, seed, driver_name, sensors, tracking, kind=Run3D,
                        scene=answer["scene"], graphics=answer["graphics"],
                        simulator=answer["simulator"])


def what_decides() -> list[Path]:
    """The files that decide how a drive goes: software, scenarios with limits, and network."""
    return [*sorted((PROJECT / "src" / "apex").rglob("*.py")),
            *sorted((PROJECT / "configs" / "world3d").glob("*.toml")), best_model()]


def execute_case(case: tuple) -> dict:
    """Run one case and return only its summary."""
    return runner.summarise(execute(*case))


def save(run: Run3D, results: Path) -> Path:
    return runner.save(run, results / f"3d_{runner.folder_name(run)}")
