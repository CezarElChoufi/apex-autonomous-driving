"""Command line. Run `python -m apex --help` for the list of commands."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from apex.driver import DRIVERS
from apex.evaluation import LIMITS
from apex.plot import save_plot
from apex.runner import PROJECT, RESULTS, Run, execute, fingerprint, load, save
from apex.scenario import load_scenario, scenario_names
from apex.window import Window, WindowClosed

FIRST_HELD_OUT_SEED = 100  # seeds 0-9 are for tuning; judge the result on others


def show_path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(PROJECT) if path.is_relative_to(PROJECT) else path)


def print_checks(run: Run) -> None:
    print(f"[{'PASS' if run.checks['completed'] else 'FAIL'}] finished the road "
          f"(outcome: {run.outcome} after {run.metrics['duration_s']:.1f} s)")
    for name, limit in LIMITS.items():
        print(f"[{'PASS' if run.checks[name] else 'FAIL'}] {name:<32}"
              f"{run.metrics[name]:>7.3f}  (limit {limit:g})")


def command_list(args) -> int:
    for name in scenario_names():
        print(f"{name:<10} {load_scenario(name).description}")
    return 0


def command_run(args) -> int:
    scenario = load_scenario(args.scenario)
    print(f"=== APEX RUN: {scenario.name}, seed {args.seed}, driver {args.driver} ===")
    window = Window(scenario) if args.window else None
    try:
        run = execute(scenario, args.seed, args.driver, window)
    finally:
        if window:
            window.close()
    folder = save(run)
    save_plot(run, folder / "plot.png")
    print_checks(run)
    print(f"Loop time: {run.loop_ms_p95:.2f} ms for 95% of steps (budget 50 ms)")
    print(f"Fingerprint: {fingerprint(run.rows)}")
    print(f"Saved to {show_path(folder)}")
    print(f"=== RESULT: {'PASS' if run.passed else 'FAIL'} ===")
    return 0 if run.passed else 1


def command_replay(args) -> int:
    run = load(args.folder)
    print(f"Replaying {run.scenario.name}, seed {run.seed}, driver {run.driver}. "
          "Nothing is being computed: this is the recording.")
    window = Window(run.scenario)
    try:
        for row in run.rows:
            window.show(row)
    finally:
        window.close()
    return 0


def command_evaluate(args) -> int:
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    print(f"=== APEX EVALUATION: driver {args.driver}, seeds {seeds[0]}-{seeds[-1]} ===")
    print("Each number is the worst result over all seeds.")
    print(f"{'scenario':<10}{'passed':>8}{'max off-':>10}{'settled':>9}{'speed':>11}"
          f"{'final speed':>13}{'cornering':>11}{'loop':>9}")
    print(f"{'':<10}{'':>8}{'centre m':>10}{'RMS m':>9}{'over m/s':>11}"
          f"{'error m/s':>13}{'m/s2':>11}{'95% ms':>9}")
    records, failures = [], []
    for name in scenario_names():
        scenario = load_scenario(name)
        runs = [execute(scenario, seed, args.driver) for seed in seeds]
        worst = {key: max(run.metrics[key] for run in runs) for key in LIMITS}
        print(f"{name:<10}{f'{sum(run.passed for run in runs)}/{len(runs)}':>8}"
              f"{worst['max_lateral_error_m']:>10.2f}"
              f"{worst['settled_rms_lateral_error_m']:>9.3f}"
              f"{worst['speed_overshoot_mps']:>11.2f}{worst['final_speed_error_mps']:>13.2f}"
              f"{worst['max_lateral_acceleration_mps2']:>11.2f}"
              f"{max(run.loop_ms_p95 for run in runs):>9.2f}", flush=True)
        failures += [run for run in runs if not run.passed]
        records += [{"scenario": name, "seed": run.seed, "driver": run.driver,
                     "passed": run.passed, "outcome": run.outcome,
                     **{key: round(value, 6) for key, value in run.metrics.items()},
                     "fingerprint": fingerprint(run.rows)} for run in runs]
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / f"evaluation_{args.driver}.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for run in failures[:5]:
        failed = ", ".join(name for name, ok in run.checks.items() if not ok)
        print(f"Failed: {run.scenario.name} seed {run.seed} ({run.outcome}): {failed}")
    if len(failures) > 5:
        print(f"...and {len(failures) - 5} more, listed in the results file")
    print(f"Saved to {show_path(output)}")
    print(f"=== RESULT: {len(records) - len(failures)} of {len(records)} runs passed ===")
    return 0 if not failures else 1


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m apex", description="APEX Autonomous")
    commands = parser.add_subparsers(required=True, metavar="command")

    command = commands.add_parser("list", help="list the driving scenarios")
    command.set_defaults(action=command_list)

    command = commands.add_parser("run", help="drive one scenario and record it")
    command.add_argument("scenario")
    command.add_argument("--seed", type=int, default=0, help="which random start to use")
    command.add_argument("--driver", choices=DRIVERS, default="baseline")
    command.add_argument("--window", action="store_true", help="watch it live")
    command.set_defaults(action=command_run)

    command = commands.add_parser("replay", help="watch a recorded run again")
    command.add_argument("folder", type=Path, help="for example results/curves_baseline_seed0")
    command.set_defaults(action=command_replay)

    command = commands.add_parser("evaluate", help="test a driver on every scenario")
    command.add_argument("--driver", choices=DRIVERS, default="baseline")
    command.add_argument("--seeds", type=positive, default=20, help="random starts per scenario")
    command.add_argument("--first-seed", type=int, default=FIRST_HELD_OUT_SEED)
    command.set_defaults(action=command_evaluate)

    args = parser.parse_args()
    try:
        return args.action(args)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except WindowClosed:
        print("The window was closed before the end.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
