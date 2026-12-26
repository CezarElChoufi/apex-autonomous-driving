"""The parking commands: `python -m apex park` and `python -m apex evaluate-parking`."""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from apex.parking import lot as lots
from apex.parking.display import ParkingWindow, save_plot
from apex.parking.evaluation import AT_LEAST, AT_MOST
from apex.parking.simulation import DRIVERS, SENSORS, attempt, attempt_case, save

TABLE = (("sideways", "sideways_error_m", max), ("lengthways", "lengthways_error_m", max),
         ("heading", "heading_error_deg", max), ("nearest", "min_clearance_m", min),
         ("changes", "direction_changes", max), ("planning", "planning_seconds", max))


def add_commands(commands, results: Path, first_held_out_seed: int) -> None:
    command = commands.add_parser("park", help="park the car in one scenario")
    command.add_argument("scenario", nargs="?", default="reverse_bay",
                         help=f"one of: {', '.join(lots.names())}")
    command.add_argument("--seed", type=int, default=0, help="which random start to use")
    command.add_argument("--window", action="store_true", help="watch it live")
    _add_options(command)
    command.set_defaults(action=lambda args: _park(args, results))

    command = commands.add_parser("evaluate-parking", help="test parking on many random starts")
    command.add_argument("scenario", nargs="*", help="which scenarios (default: all)")
    command.add_argument("--seeds", type=int, default=20, help="random starts per scenario")
    command.add_argument("--first-seed", type=int, default=first_held_out_seed)
    command.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    _add_options(command)
    command.set_defaults(action=lambda args: _evaluate(args, results))


def _add_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--driver", choices=DRIVERS, default="planner",
                         help="'direct' ignores obstacles, for comparison")
    command.add_argument("--sensors", choices=SENSORS, default="normal")


def _park(args, results: Path) -> int:
    scenario = lots.load(args.scenario)
    print(f"=== APEX PARKING: {scenario.name}, seed {args.seed}, driver {args.driver}, "
          f"{args.sensors} sensors ===")
    window = ParkingWindow(scenario, args.seed) if args.window else None
    try:
        result = attempt(scenario, args.seed, args.driver, args.sensors, window)
    finally:
        if window:
            window.close()
    folder = results / f"park_{scenario.name}_{args.driver}_{args.sensors}_seed{args.seed}"
    save(result, folder)
    save_plot(result, folder / "plot.png")
    print(f"[{'PASS' if result.checks['parked'] else 'FAIL'}] outcome: {result.outcome} after "
          f"{result.metrics['duration_s']:.1f} s, planning took {result.planning_seconds:.1f} s")
    for name, limit in (AT_MOST | AT_LEAST).items():
        bound = "at most" if name in AT_MOST else "at least"
        print(f"[{'PASS' if result.checks[name] else 'FAIL'}] {name:<22}"
              f"{result.metrics[name]:>7.2f}  ({bound} {limit:g})")
    print(f"Saved to {folder.relative_to(results.parent)}")
    print(f"=== RESULT: {'PASS' if result.passed else 'FAIL'} ===")
    return 0 if result.passed else 1


def _evaluate(args, results: Path) -> int:
    names = args.scenario or lots.names()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    print(f"=== APEX PARKING EVALUATION: driver {args.driver}, {args.sensors} sensors, "
          f"seeds {seeds[0]}-{seeds[-1]} ===")
    print("Each number is the worst result over all seeds where the car was parked.")
    print(f"{'scenario':<14}{'passed':>8}{'crashes':>9}{'gave up':>9}"
          + "".join(f"{title:>12}" for title, _, _ in TABLE))
    print(f"{'':<40}{'m':>12}{'m':>12}{'deg':>12}{'m':>12}{'':>12}{'s':>12}")
    cases = [(lots.load(name), seed, args.driver, args.sensors)
             for name in names for seed in seeds]
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(attempt_case, cases):
            records.append(record)
            if len(records) % len(seeds) == 0:
                _print_row(records[-len(seeds):])
    results.mkdir(exist_ok=True)
    output = results / f"parking_{args.driver}_{args.sensors}.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    failures = [record for record in records if not record["passed"]]
    for record in failures[:5]:
        print(f"Failed: {record['outcome']}; {record['failed_checks'].replace(' ', ', ')}\n"
              f"  watch it: python -m apex park {record['scenario']} --seed {record['seed']} "
              f"--driver {record['driver']} --sensors {record['sensors']} --window")
    if len(failures) > 5:
        print(f"...and {len(failures) - 5} more, listed in the results file")
    print(f"=== RESULT: {len(records) - len(failures)} of {len(records)} attempts passed ===")
    return 0 if not failures else 1


def _print_row(records: list[dict]) -> None:
    outcomes = Counter(record["outcome"] for record in records)
    parked = [record for record in records if record["outcome"] == "parked"]
    cells = [f"{worst(record[metric] for record in parked):>12.2f}" if parked else f"{'-':>12}"
             for _, metric, worst in TABLE]
    passed = f"{sum(record['passed'] for record in records)}/{len(records)}"
    gave_up = len(records) - outcomes["parked"] - outcomes["collision"]
    print(f"{records[0]['scenario']:<14}{passed:>8}{outcomes['collision']:>9}{gave_up:>9}"
          + "".join(cells), flush=True)
