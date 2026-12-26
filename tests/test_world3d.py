"""The 3D world. Tests that need MetaDrive itself are skipped where it is not installed."""

import json
import sys

import numpy as np
import pytest

from apex import __main__ as cli
from apex import recording, runner
from apex.dashboard import catalogue
from apex.interfaces import STEP
from apex.world3d import launch, scenarios
from apex.world3d.pedals import Pedals


def installed() -> bool:
    try:
        return bool(launch.python())
    except ValueError:
        return False


needs_metadrive = pytest.mark.skipif(not installed(), reason="MetaDrive is not set up")


# --- Without MetaDrive ------------------------------------------------------------------

@pytest.mark.parametrize("engine, brakes", [(1.7, 8.0), (2.8, 13.0), (3.6, 25.0)])
def test_pedals_learn_the_strength_of_an_unknown_car(engine, brakes):
    pedals, speed, measured, errors = Pedals(), 10.0, 0.0, []
    for step in range(200):
        wanted = 1.0 if step < 100 else -1.5
        position = pedals.press(wanted, measured, speed)
        assert -1.0 <= position <= 1.0 and position * wanted > 0
        measured = position * (engine if position > 0 else brakes)
        speed = max(5.0, speed + measured * STEP)
        errors.append(abs(measured - wanted))
    assert max(errors[20:100] + errors[120:]) < 0.05


def test_sliding_tyres_do_not_teach_the_pedals_anything():
    pedals = Pedals()
    for _ in range(50):
        pedals.press(-8.0, -9.0, 15.0)  # full braking, and the tyres are at their limit
    assert pedals.brakes == Pedals.TYPICAL_BRAKES


def test_scenarios_load_and_mistakes_are_explained():
    for name in scenarios.names():
        scenario = scenarios.load(name)
        assert scenarios.World3DScenario.from_dict(
            json.loads(json.dumps(scenario.to_dict()))) == scenario
    with pytest.raises(ValueError, match="Available: bends"):
        scenarios.load("moon")
    data = scenarios.load("bends").to_dict()
    with pytest.raises(ValueError, match="blocks may only contain"):
        scenarios.World3DScenario.from_dict(data | {"blocks": "SXS"})
    with pytest.raises(ValueError, match="traffic must be"):
        scenarios.World3DScenario.from_dict(data | {"traffic": 2.0})


def test_missing_metadrive_is_explained(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("APEX_METADRIVE_PYTHON", str(tmp_path / "nothing"))
    monkeypatch.setattr("sys.argv", ["apex", "drive3d", "bends"])
    assert cli.main() == 2
    assert "pip install -r requirements-metadrive.txt" in capsys.readouterr().err
    with pytest.raises(ValueError, match="not set up yet"):
        catalogue.KINDS["world3d"].case("bends", 0, "traffic", "normal")


def test_an_unfinished_installation_is_explained(monkeypatch):
    monkeypatch.setenv("APEX_METADRIVE_PYTHON", sys.executable)  # a Python without MetaDrive
    with pytest.raises(ValueError, match="not set up yet, or not completely"):
        launch.execute(scenarios.load("bends"), 0)


# --- With MetaDrive ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def run():
    return launch.execute(scenarios.load("ramps"), 1, "traffic", "normal")


@needs_metadrive
def test_our_driver_drives_in_3d(run):
    assert run.outcome == "completed" and run.passed, run.checks
    data = runner.columns(run.rows)
    assert data["traffic_count"].max() >= 8
    assert run.perception["cars_seen"] > 0.9
    # The record has to agree with itself: distance on the road, positions and speed.
    travelled = np.hypot(np.diff(data["x"]), np.diff(data["y"])).sum()
    assert travelled == pytest.approx(data["speed"].sum() * STEP, rel=0.02)
    assert data["progress"][-1] - data["progress"][0] == pytest.approx(travelled, rel=0.03)
    # Positive steering is to the left, in MetaDrive as in the rest of the project.
    turning = np.abs(data["yaw_rate"]) > 0.05
    if turning.any():
        assert np.mean(np.sign(data["steering"]) == np.sign(data["yaw_rate"]), where=turning) > 0.8


@needs_metadrive
def test_problems_inside_metadrive_are_passed_on():
    with pytest.raises(ValueError, match="stopped with code 1:(.|\n)*KeyError: 'nobody'"):
        launch.execute(scenarios.load("bends"), 0, "nobody")


@needs_metadrive
def test_a_road_that_passes_close_to_itself_is_not_confused():
    """On this road our car once seemed to jump to another stretch, 12 m beside it."""
    run = launch.execute(scenarios.load("traffic"), 103, "traffic", "ideal")
    assert run.outcome == "completed"
    assert np.abs(np.diff(runner.columns(run.rows)["progress"])).max() < 2.0


@needs_metadrive
def test_the_same_seed_gives_the_same_drive(run):
    again = launch.execute(scenarios.load("ramps"), 1, "traffic", "normal")
    assert runner.fingerprint(again) == runner.fingerprint(run)


@needs_metadrive
def test_our_first_driver_still_crashes_into_cars_it_cannot_see():
    blind = [launch.execute(scenarios.load("busy"), seed, "baseline", "ideal") for seed in (0, 1)]
    assert "collision" in [run.outcome for run in blind]


@needs_metadrive
def test_3d_runs_reach_the_dashboard(run, tmp_path):
    folder = launch.save(run, tmp_path)
    assert folder.name == "3d_ramps_traffic_normal_seed1"
    recording.save(run, folder)
    summary, playback = (json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                         for name in ("summary", "playback"))
    assert summary["kind"] == "world3d"
    assert summary["command"].startswith("python -m apex drive3d ramps --seed 1")
    assert len(playback["x"]) == len(run.rows) == len(playback["others"])
    assert playback["scene"]["areas"] and playback["view"]["follow"]
    saved = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert saved["simulator"].startswith("metadrive-simulator")
    with pytest.raises(ValueError, match="Watch it in the dashboard"):
        runner.load(folder)


@needs_metadrive
def test_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "results")

    def call(*arguments):
        monkeypatch.setattr("sys.argv", ["apex", *arguments])
        return cli.main(), capsys.readouterr().out

    code, text = call("drive3d", "bends", "--seed", "1")
    assert code == 0 and "=== RESULT: PASS ===" in text
    assert (tmp_path / "results/3d_bends_traffic_normal_seed1/plot.png").stat().st_size > 10_000
    code, text = call("evaluate3d", "bends", "--seeds", "1", "--first-seed", "1", "--workers", "1")
    assert code == 0 and "1 of 1 drives passed" in text
    assert "drive3d" in call("list")[1]
