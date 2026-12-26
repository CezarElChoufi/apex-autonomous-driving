"""Command line. Run `python -m apex --help` for the list of commands."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from apex.evaluation import AT_LEAST
from apex.runner import (DRIVERS, PROJECT, RESULTS, Run, execute, execute_case, fingerprint,
                         load, save, timeline)
from apex.plot import save_plot
from apex.scenario import load_scenario, scenario_names
from apex.window import Window, WindowClosed

FIRST_HELD_OUT_SEED = 100  # seeds 0-9 are for tuning; judge the result on others

# Evaluation table: column title, metric, and whether the worst case is its max or min.
TABLE = (("min gap", "min_gap_m", min), ("min TTC", "min_time_to_collision_s", min),
         ("braking", "max_braking_mps2", max), ("caused", "braking_caused_mps2", max),
         ("cornering", "max_lateral_acceleration_mps2", max),
         ("off-centre", "max_lateral_error_m", max))


def show_path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(PROJECT) if path.is_relative_to(PROJECT) else path)


def print_checks(run: Run) -> None:
    print(f"[{'PASS' if run.checks['completed'] else 'FAIL'}] finished the road "
          f"(outcome: {run.outcome} after {run.metrics['duration_s']:.1f} s)")
    for name, limit in run.limits.items():
        bound = "at least" if name in AT_LEAST else "at most"
        print(f"[{'PASS' if run.checks[name] else 'FAIL'}] {name:<32}"
              f"{run.metrics[name]:>7.3f}  ({bound} {limit:g})")


def command_list(args) -> int:
    for name in scenario_names():
        print(f"{name:<15} {load_scenario(name).description}")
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
    print("What the driver did:")
    for time, event in timeline(run):
        print(f"  {time:5.1f} s  {event}")
    print_checks(run)
    print(f"Loop time: {run.loop_ms_p95:.2f} ms for 95% of steps (budget 50 ms)")
    print(f"Fingerprint: {fingerprint(run)}")
    print(f"Saved to {show_path(folder)}")
    print(f"=== RESULT: {'PASS' if run.passed else 'FAIL'} ===")
    return 0 if run.passed else 1


def command_replay(args) -> int:
    run = load(args.folder)
    print(f"Replaying {run.scenario.name}, seed {run.seed}, driver {run.driver}. "
          "Nothing is being computed: this is the recording.")
    window = Window(run.scenario)
    try:
        for row, traffic in zip(run.rows, run.traffic):
            window.show(row, traffic)
    finally:
        window.close()
    return 0


def command_evaluate(args) -> int:
    names = args.scenario or scenario_names()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    print(f"=== APEX EVALUATION: driver {args.driver}, seeds {seeds[0]}-{seeds[-1]} ===")
    print("Each number is the worst result over all seeds. '-' means it does not apply.")
    print(f"{'scenario':<15}{'passed':>9}{'crashes':>9}"
          + "".join(f"{title:>11}" for title, _, _ in TABLE))
    print(f"{'':<33}{'m':>11}{'s':>11}{'m/s2':>11}{'m/s2':>11}{'m/s2':>11}{'m':>11}")
    cases = [(load_scenario(name), seed, args.driver) for name in names for seed in seeds]
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(execute_case, cases, chunksize=2):
            records.append(record)
            if len(records) % len(seeds) == 0:
                print_scenario_row(records[-len(seeds):])

    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / f"evaluation_{args.driver}.csv"
    fields = list(dict.fromkeys(key for record in records for key in record))
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(records)
    failures = [record for record in records if not record["passed"]]
    for record in failures[:5]:
        print(f"Failed: {record['failed_checks']} ({record['outcome']})\n"
              f"  watch it: python -m apex run {record['scenario']} --seed {record['seed']} "
              f"--driver {record['driver']} --window")
    if len(failures) > 5:
        print(f"...and {len(failures) - 5} more, listed in the results file")
    print(f"Saved to {show_path(output)}")
    print(f"=== RESULT: {len(records) - len(failures)} of {len(records)} runs passed ===")
    return 0 if not failures else 1


def print_scenario_row(records: list[dict]) -> None:
    cells = []
    for _, metric, worst in TABLE:
        values = [record[metric] for record in records if metric in record]
        cells.append(f"{worst(values):>11.2f}" if values else f"{'-':>11}")
    passed = f"{sum(record['passed'] for record in records)}/{len(records)}"
    crashes = sum(record["outcome"] == "collision" for record in records)
    print(f"{records[0]['scenario']:<15}{passed:>9}{crashes:>9}" + "".join(cells), flush=True)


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
    command.add_argument("--driver", choices=DRIVERS, default="traffic")
    command.add_argument("--window", action="store_true", help="watch it live")
    command.set_defaults(action=command_run)

    command = commands.add_parser("replay", help="watch a recorded run again")
    command.add_argument("folder", type=Path, help="for example results/merge_traffic_seed0")
    command.set_defaults(action=command_replay)

    command = commands.add_parser("evaluate", help="test a driver on many random starts")
    command.add_argument("scenario", nargs="*", help="which scenarios (default: all)")
    command.add_argument("--driver", choices=DRIVERS, default="traffic")
    command.add_argument("--seeds", type=positive, default=20, help="random starts per scenario")
    command.add_argument("--first-seed", type=int, default=FIRST_HELD_OUT_SEED)
    command.add_argument("--workers", type=positive, default=max(1, (os.cpu_count() or 2) // 2),
                         help="how many runs to compute at the same time")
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
