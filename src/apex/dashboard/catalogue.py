"""Everything that can be run, described in words that need no knowledge of the code."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from apex import plot, recording, runner
from apex.junction import display as junction_display
from apex.junction import roads
from apex.junction import simulation as junction
from apex.parking import display as parking_display
from apex.parking import lot as lots
from apex.parking import simulation as parking
from apex.scenario import load_scenario, scenario_names
from apex.world3d import launch
from apex.world3d import scenarios as worlds

SENSORS = {
    "normal": "Normal: realistic noise and delay",
    "poor": "Poor: about twice as bad",
    "ideal": "Ideal: the exact truth",
}


@dataclass(frozen=True)
class Kind:
    label: str
    names: Callable[[], list[str]]
    load: Callable
    drivers: dict[str, str]  # the first one is ours, the others are for comparison
    sensors: dict[str, str]
    run: Callable  # (case) -> the complete result
    summarise: Callable  # (case) -> only its summary, for evaluations
    save: Callable  # (result, results folder) -> the folder of this run
    plot: Callable
    tracking: bool = False  # whether tracking can be switched off, with "-raw" sensors
    needs: Callable = lambda: None  # raises an error if something is not installed
    has_window: bool = False  # whether `run` can show it live, given window=True

    def case(self, scenario: str, seed: int, driver: str, sensors: str) -> tuple:
        """Check the choices and return what `run` and `summarise` take."""
        if driver not in self.drivers:
            raise ValueError(f"Unknown driver {driver!r}")
        if sensors not in self.sensors:
            raise ValueError(f"Unknown sensors {sensors!r}")
        self.needs()
        loaded = self.load(scenario)
        if not self.tracking:
            return loaded, seed, driver, sensors
        return loaded, seed, driver, sensors.removesuffix("-raw"), not sensors.endswith("-raw")


ROAD_DRIVERS = {
    "traffic": "Ours: follows, changes lanes and merges",
    "follower": "Ours, but never changes lanes",
    "baseline": "Early version: does not see other cars",
    "none": "Nobody: no steering and no braking",
}
ROAD_SENSORS = SENSORS | {
    "normal-raw": "Normal, but without our tracking",
    "poor-raw": "Poor, and without our tracking",
}
CAMERA = {"camera": "Our own camera and network, for everything ahead"}
KINDS = {
    "road": Kind(
        "Road and motorway", scenario_names, load_scenario, ROAD_DRIVERS, ROAD_SENSORS,
        lambda case: runner.execute(*case), runner.execute_case,
        lambda run, results: runner.save(run, results / runner.folder_name(run)), plot.save_plot,
        tracking=True),
    "junction": Kind(
        "Junctions and roundabouts", roads.names, roads.load,
        {"careful": "Ours: looks for a safe gap",
         "timid": "Waits until the road is empty",
         "reckless": "Never gives way"},
        SENSORS, lambda case: junction.drive_through(*case), junction.drive_through_case,
        junction.save, junction_display.save_plot),
    "parking": Kind(
        "Parking", lots.names, lots.load,
        {"planner": "Ours: plans a way around the other cars",
         "direct": "Shortest way in, ignoring the other cars"},
        SENSORS, lambda case: parking.attempt(*case), parking.attempt_case,
        parking.save, parking_display.save_plot),
    "world3d": Kind(
        "3D world (MetaDrive)", worlds.names, worlds.load, ROAD_DRIVERS, ROAD_SENSORS | CAMERA,
        lambda case, window=False: launch.execute(*case, window), launch.execute_case,
        launch.save, plot.save_plot, tracking=True, needs=launch.python, has_window=True),
}


def describe() -> list[dict]:
    """The choices, for the web page."""
    def options(choices: dict[str, str]) -> list[dict]:
        return [{"id": id, "label": label} for id, label in choices.items()]

    return [{"id": id, "label": kind.label, "drivers": options(kind.drivers),
             "sensors": options(kind.sensors), "window": kind.has_window,
             "scenarios": options({name: kind.load(name).description for name in kind.names()})}
            for id, kind in KINDS.items()]


def find(kind: str) -> Kind:
    if kind not in KINDS:
        raise ValueError(f"Unknown kind of test {kind!r}")
    return KINDS[kind]


# These run in other processes, so they take and return only simple things.

def run_and_save(results: Path, kind: str, scenario: str, seed: int, driver: str,
                 sensors: str, window: bool = False) -> str:
    """Do one run, save everything about it, and return the name of its folder."""
    entry = KINDS[kind]
    case = entry.case(scenario, seed, driver, sensors)
    result = entry.run(case, window=True) if window and entry.has_window else entry.run(case)
    folder: Path = entry.save(result, results)
    entry.plot(result, folder / "plot.png")
    recording.save(result, folder)
    return folder.name


def summarise(kind: str, scenario: str, seed: int, driver: str, sensors: str) -> dict:
    entry = KINDS[kind]
    record = entry.summarise(entry.case(scenario, seed, driver, sensors))
    return record | {"sensors": sensors}
