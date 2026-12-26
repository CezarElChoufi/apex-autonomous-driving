"""Whole runs: driving quality, repeatability, recording and the command line."""

import json
from dataclasses import replace

import pytest

from apex import __main__ as cli
from apex import runner
from apex.runner import execute, fingerprint, load, save, timeline
from apex.scenario import load_scenario, scenario_names

NO_TRAFFIC = [name for name in scenario_names()
              if not (load_scenario(name).traffic or load_scenario(name).random_traffic)]


@pytest.mark.parametrize("name", scenario_names())
def test_traffic_driver_passes(name):
    run = execute(load_scenario(name), seed=0)
    assert run.passed, (run.outcome, run.metrics, timeline(run))


@pytest.mark.parametrize("name", NO_TRAFFIC)
def test_baseline_driver_still_passes_on_empty_roads(name):
    assert execute(load_scenario(name), seed=0, driver_name="baseline").passed


@pytest.mark.parametrize("name", scenario_names())
def test_the_checks_fail_when_nobody_drives(name):
    assert not execute(load_scenario(name), seed=0, driver_name="none").passed


def test_a_driver_that_cannot_see_cars_collides():
    assert execute(load_scenario("slow_lead"), 0, "baseline").outcome == "collision"


@pytest.mark.parametrize("name", ["overtake", "merge"])
def test_these_scenarios_need_lane_changes(name):
    assert execute(load_scenario(name), 0, "follower").outcome == "time limit"


@pytest.mark.parametrize("seed", [1007, 1048, 1062])
def test_merges_that_once_ran_past_the_end_of_the_lane(seed):
    assert execute(load_scenario("merge"), seed).passed


@pytest.mark.parametrize("seed", range(3))
def test_merging_into_dense_traffic_never_leaves_the_road(seed):
    merge = load_scenario("merge")
    dense = replace(merge, time_limit=120.0,
                    random_traffic=replace(merge.random_traffic, spacing=(8.0, 20.0)))
    assert execute(dense, seed).outcome == "completed"


@pytest.mark.parametrize("name", ["curves", "merge"])
def test_same_seed_repeats_exactly_and_other_seeds_differ(name):
    scenario = load_scenario(name)
    first, again, other = (fingerprint(execute(scenario, seed)) for seed in (3, 3, 4))
    assert first == again != other


def test_saved_run_loads_back_identically(tmp_path):
    run = execute(load_scenario("overtake"), seed=1)
    loaded = load(save(run, tmp_path / "run"))
    assert fingerprint(loaded) == fingerprint(run)
    assert (loaded.scenario, loaded.checks, loaded.limits, loaded.outcome) == (
        run.scenario, run.checks, run.limits, run.outcome)
    assert json.loads((tmp_path / "run" / "run.json").read_text())["passed"] is True


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    def command(*arguments):
        monkeypatch.setattr("sys.argv", ["apex", *arguments])
        return cli.main(), capsys.readouterr()

    code, text = command("run", "overtake", "--seed", "2")
    assert code == 0 and "moving left" in text.out and "RESULT: PASS" in text.out
    assert (tmp_path / "overtake_traffic_seed2" / "plot.png").stat().st_size > 10_000

    code, text = command("evaluate", "slow_lead", "hill", "--seeds", "2", "--workers", "2")
    assert code == 0 and "4 of 4 runs passed" in text.out
    code, text = command("evaluate", "slow_lead", "--seeds", "1", "--driver", "baseline",
                         "--workers", "1")
    assert code == 1 and "0 of 1 runs passed" in text.out
    assert "python -m apex run slow_lead --seed 100 --driver baseline --window" in text.out

    code, text = command("run", "moon")
    assert code == 2 and "Unknown scenario" in text.err
    code, text = command("replay", str(tmp_path / "nothing"))
    assert code == 2 and "not a saved run" in text.err
