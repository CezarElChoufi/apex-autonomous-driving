"""Whole runs: driving quality, repeatability, recording and the command line."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pytest

from apex import __main__ as cli
from apex import runner
from apex.runner import execute, execute_case, fingerprint, load, save
from apex.scenario import load_scenario, scenario_names

NO_TRAFFIC = [name for name in scenario_names()
              if not (load_scenario(name).traffic or load_scenario(name).random_traffic)]
NEEDS_LANE_CHANGES = ["overtake", "merge"]
PAST_THE_LANE_END = [1007, 1048, 1062]  # merge seeds that once ran out of lane

# Every run that the tests below look at: (scenario, seed, driver, sensors, tracking).
CASES = [
    *((name, 0, "traffic", sensors, True) for name in scenario_names()
      for sensors in ("ideal", "normal")),
    *((name, 0, "none", "ideal", True) for name in scenario_names()),
    *((name, 0, "baseline", "ideal", True) for name in [*NO_TRAFFIC, "slow_lead"]),
    *((name, 0, "follower", "ideal", True) for name in NEEDS_LANE_CHANGES),
    *(("merge", seed, "traffic", "ideal", True) for seed in PAST_THE_LANE_END),
    *(("packed merge", seed, "traffic", "ideal", True) for seed in range(3)),
    *(("overtake", 1, "traffic", "normal", tracking) for tracking in (True, False)),
    ("highway", 5, "traffic", "poor", True),
]


def scenario_called(name):
    if name != "packed merge":
        return load_scenario(name)
    merge = load_scenario("merge")
    return replace(merge, time_limit=120.0,
                   random_traffic=replace(merge.random_traffic, spacing=(8.0, 20.0)))


@pytest.fixture(scope="module")
def result():
    """Compute all cases at once, spread over the processor's cores, and look them up."""
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        records = pool.map(execute_case, [(scenario_called(name), *rest)
                                          for name, *rest in CASES])
        found = dict(zip(CASES, records))
    return lambda name, seed, driver="traffic", sensors="ideal", tracking=True: found[
        name, seed, driver, sensors, tracking]


@pytest.mark.parametrize("sensors", ["ideal", "normal"])
@pytest.mark.parametrize("name", scenario_names())
def test_traffic_driver_passes(result, name, sensors):
    record = result(name, 0, sensors=sensors)
    assert record["passed"], record


@pytest.mark.parametrize("name", NO_TRAFFIC)
def test_baseline_driver_still_passes_on_empty_roads(result, name):
    assert result(name, 0, "baseline")["passed"]


@pytest.mark.parametrize("name", scenario_names())
def test_the_checks_fail_when_nobody_drives(result, name):
    assert not result(name, 0, "none")["passed"]


def test_a_driver_that_cannot_see_cars_collides(result):
    assert result("slow_lead", 0, "baseline")["outcome"] == "collision"


@pytest.mark.parametrize("name", NEEDS_LANE_CHANGES)
def test_these_scenarios_need_lane_changes(result, name):
    assert result(name, 0, "follower")["outcome"] == "time limit"


@pytest.mark.parametrize("seed", PAST_THE_LANE_END)
def test_merges_that_once_ran_past_the_end_of_the_lane(result, seed):
    assert result("merge", seed)["passed"]


@pytest.mark.parametrize("seed", range(3))
def test_merging_into_packed_traffic_never_leaves_the_road(result, seed):
    assert result("packed merge", seed)["outcome"] == "completed"


def test_passing_a_car_with_poor_sensors_causes_no_phantom_braking(result):
    # Noise once made cars in the next lane seem to move into ours in this run.
    assert result("highway", 5, sensors="poor")["max_braking_mps2"] < 5.0


def test_tracking_beats_raw_readings(result):
    tracked, raw = (result("overtake", 1, sensors="normal", tracking=tracking)
                    for tracking in (True, False))
    assert tracked["cars_seen"] > raw["cars_seen"]
    assert tracked["real_cars"] > raw["real_cars"]
    assert tracked["position_error_m"] < raw["position_error_m"]


def test_same_seed_repeats_exactly_even_in_another_process(result):
    here = fingerprint(execute(load_scenario("cut_in"), 0))
    assert here == result("cut_in", 0, sensors="normal")["fingerprint"]
    assert here != fingerprint(execute(load_scenario("cut_in"), 1))


def test_fingerprint_ignores_rounding_but_not_real_changes():
    run = execute(load_scenario("straight"), 0)
    original = fingerprint(run)
    run.rows[50]["steering"] = -1e-13
    rounding = fingerprint(run)
    run.rows[50]["steering"] = 1e-13
    assert fingerprint(run) == rounding
    run.rows[50]["x"] += 1e-12
    assert fingerprint(run) == rounding
    run.rows[50]["x"] += 0.01
    assert fingerprint(run) != rounding != original


def test_saved_run_loads_back_identically(tmp_path):
    run = execute(load_scenario("cut_in"), seed=1)
    loaded = load(save(run, tmp_path / "run"))
    assert fingerprint(loaded) == fingerprint(run)
    for field in ("scenario", "sensors", "tracking", "checks", "limits", "outcome", "perception"):
        assert getattr(loaded, field) == getattr(run, field), field
    assert any(loaded.seen)
    assert json.loads((tmp_path / "run" / "run.json").read_text())["passed"] is True


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    def command(*arguments):
        monkeypatch.setattr("sys.argv", ["apex", *arguments])
        return cli.main(), capsys.readouterr()

    code, text = command("run", "cut_in", "--seed", "3")
    assert code == 0 and "moving left" in text.out and "RESULT: PASS" in text.out
    assert "cars_seen" in text.out
    assert (tmp_path / "cut_in_traffic_normal_seed3" / "plot.png").stat().st_size > 10_000

    code, text = command("evaluate", "straight", "slow_lead", "--seeds", "1", "--workers", "2",
                         "--driver", "baseline")
    assert code == 1 and "1 of 2 runs passed" in text.out
    assert ("python -m apex run slow_lead --seed 100 --driver baseline --sensors normal --window"
            in text.out)

    code, text = command("run", "moon")
    assert code == 2 and "Unknown scenario" in text.err
    code, text = command("replay", str(tmp_path / "nothing"))
    assert code == 2 and "not a saved run" in text.err
