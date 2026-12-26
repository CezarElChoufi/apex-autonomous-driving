"""The junction commands: `python -m apex junction` and `python -m apex evaluate-junctions`."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from apex import recording
from apex.batch import print_failures, run_cases, write_csv
from apex.junction import roads
from apex.junction.display import JunctionWindow, save_plot
from apex.junction.driving import DRIVERS
from apex.junction.evaluation import AT_LEAST, AT_MOST
from apex.junction.simulation import drive_through, drive_through_case, save
from apex.sensors import SENSORS

TABLE = (("time apart", "min_time_apart_s", min), ("nearest", "min_clearance_m", min),
         ("caused", "braking_caused_mps2", max), ("braking", "max_braking_mps2", max),
         ("off-centre", "max_path_error_m", max), ("waiting", "waiting_s", max))


def add_commands(commands, results: Path, first_seed: int) -> None:
    command = commands.add_parser("junction", help="drive through one junction")
    command.add_argument("scenario", nargs="?", default="crossing",
                         help=f"one of: {', '.join(roads.names())}")
    command.add_argument("--seed", type=int, default=0, help="which random traffic to use")
    command.add_argument("--window", action="store_true", help="watch it live")
    _add_options(command)
    command.set_defaults(action=lambda args: _drive(args, results))

    command = commands.add_parser("evaluate-junctions", help="test junctions in random traffic")
    command.add_argument("scenario", nargs="*", help="which scenarios (default: all)")
    command.add_argument("--seeds", type=int, default=20, help="random traffic per scenario")
    command.add_argument("--first-seed", type=int, default=first_seed)
    command.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    _add_options(command)
    command.set_defaults(action=lambda args: _evaluate(args, results))


def _add_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--driver", choices=DRIVERS, default="careful",
                         help="'reckless' never gives way and 'timid' waits for an empty road; "
                              "both are for comparison")
    command.add_argument("--sensors", choices=SENSORS, default="normal")


def _drive(args, results: Path) -> int:
    scenario = roads.load(args.scenario)
    print(f"=== APEX JUNCTION: {scenario.name}, seed {args.seed}, driver {args.driver}, "
          f"{args.sensors} sensors ===")
    window = JunctionWindow(scenario) if args.window else None
    try:
        result = drive_through(scenario, args.seed, args.driver, args.sensors, window)
    finally:
        if window:
            window.close()
    folder = save(result, results)
    save_plot(result, folder / "plot.png")
    recording.save(result, folder)
    print(f"[{'PASS' if result.checks['completed'] else 'FAIL'}] outcome: {result.outcome} after "
          f"{result.metrics['duration_s']:.1f} s, of which {result.metrics['waiting_s']:.1f} s "
          "waiting")
    for name, limit in (AT_MOST | AT_LEAST).items():
        if name not in result.metrics:
            print(f"[    ] {name:<30} does not apply here")
            continue
        bound = "at most" if name in AT_MOST else "at least"
        print(f"[{'PASS' if result.checks[name] else 'FAIL'}] {name:<30}"
              f"{result.metrics[name]:>7.2f}  ({bound} {limit:g})")
    print(f"Loop time: {result.loop_ms_p95:.2f} ms for 95% of steps (budget 50 ms)")
    print(f"Saved to {folder.relative_to(results.parent)}")
    print(f"=== RESULT: {'PASS' if result.passed else 'FAIL'} ===")
    return 0 if result.passed else 1


def _evaluate(args, results: Path) -> int:
    names = args.scenario or roads.names()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    print(f"=== APEX JUNCTION EVALUATION: driver {args.driver}, {args.sensors} sensors, "
          f"seeds {seeds[0]}-{seeds[-1]} ===")
    print("Each number is the worst result over all seeds. '-' means it does not apply.")
    print(f"{'scenario':<17}{'passed':>7}{'crashes':>9}{'too long':>10}"
          + "".join(f"{title:>12}" for title, _, _ in TABLE))
    print(f"{'':<43}{'s':>12}{'m':>12}{'m/s2':>12}{'m/s2':>12}{'m':>12}{'s':>12}")
    cases = [(roads.load(name), seed, args.driver, args.sensors)
             for name in names for seed in seeds]
    records = run_cases(drive_through_case, cases, args.workers, len(seeds), _print_row)
    write_csv(records, results / f"junctions_{args.driver}_{args.sensors}.csv")
    failed = print_failures(records, lambda r: (
        f"junction {r['scenario']} --seed {r['seed']} --driver {r['driver']} "
        f"--sensors {r['sensors']}"))
    print(f"=== RESULT: {len(records) - failed} of {len(records)} drives passed ===")
    return 0 if not failed else 1


def _print_row(records: list[dict]) -> None:
    outcomes = Counter(record["outcome"] for record in records)
    cells = []
    for _, metric, worst in TABLE:
        values = [record[metric] for record in records if metric in record]
        cells.append(f"{worst(values):>12.2f}" if values else f"{'-':>12}")
    passed = f"{sum(record['passed'] for record in records)}/{len(records)}"
    print(f"{records[0]['scenario']:<17}{passed:>7}{outcomes['collision']:>9}"
          f"{outcomes['time limit']:>10}" + "".join(cells), flush=True)
