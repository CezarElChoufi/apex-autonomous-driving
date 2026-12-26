"""Whole runs: driving quality, repeatability, recording and the command line."""

import json

import pytest

from apex import __main__ as cli
from apex import runner
from apex.runner import execute, fingerprint, load, save
from apex.scenario import load_scenario, scenario_names


@pytest.mark.parametrize("name", scenario_names())
def test_baseline_driver_passes(name):
    run = execute(load_scenario(name), seed=0)
    assert run.passed, (run.outcome, run.metrics)


@pytest.mark.parametrize("name", scenario_names())
def test_the_checks_fail_when_nobody_drives(name):
    assert not execute(load_scenario(name), seed=0, driver_name="none").passed


def test_same_seed_repeats_exactly_and_other_seeds_differ():
    scenario = load_scenario("curves")
    first, again, other = (fingerprint(execute(scenario, seed).rows) for seed in (3, 3, 4))
    assert first == again != other


def test_saved_run_loads_back_identically(tmp_path):
    run = execute(load_scenario("straight"), seed=1)
    loaded = load(save(run, tmp_path / "run"))
    assert fingerprint(loaded.rows) == fingerprint(run.rows)
    assert (loaded.scenario, loaded.checks, loaded.outcome) == (
        run.scenario, run.checks, run.outcome)
    assert json.loads((tmp_path / "run" / "run.json").read_text())["passed"] is True


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RESULTS", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path)

    def command(*arguments):
        monkeypatch.setattr("sys.argv", ["apex", *arguments])
        return cli.main(), capsys.readouterr()

    code, text = command("run", "straight", "--seed", "2")
    assert code == 0 and "RESULT: PASS" in text.out
    assert (tmp_path / "straight_baseline_seed2" / "plot.png").stat().st_size > 10_000

    code, text = command("evaluate", "--seeds", "1")
    assert code == 0 and "3 of 3 runs passed" in text.out
    code, text = command("evaluate", "--seeds", "1", "--driver", "none")
    assert code == 1 and "0 of 3 runs passed" in text.out

    code, text = command("run", "moon")
    assert code == 2 and "Unknown scenario" in text.err
    code, text = command("replay", str(tmp_path / "nothing"))
    assert code == 2 and "not a saved run" in text.err
