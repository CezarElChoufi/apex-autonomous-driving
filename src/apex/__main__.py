"""Command line. Run `python -m apex --help` for the list of commands."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from apex import recorded, recording
from apex.batch import print_failures, run_cases, write_csv
from apex.evaluation import AT_LEAST, SEEN_AT_LEAST, SEEN_AT_MOST
from apex.junction import cli as junction
from apex.junction import roads
from apex.runner import (DATA, DRIVERS, PROJECT, RESULTS, Run, execute, execute_case, fingerprint,
                         load, save, timeline)
from apex.learning import cli as learning
from apex.parking import cli as parking
from apex.parking import lot as lots
from apex.plot import save_plot
from apex.scenario import load_scenario, scenario_names
from apex.sensors import SENSORS
from apex.window import Window, WindowClosed
from apex.world3d import cli as world3d
from apex.world3d import scenarios as worlds

FIRST_HELD_OUT_SEED = 100  # seeds 0-9 are for tuning; judge the result on others
FIRST_UNSEEN_SEED = 200  # for the rest, where some up to 119 were looked at too

LONGEST_LOG = 25  # lines of the driver's reasoning to print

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
    print("Driving (python -m apex run <name>):")
    for name in scenario_names():
        print(f"  {name:<15} {load_scenario(name).description}")
    print("Junctions (python -m apex junction <name>):")
    for name in roads.names():
        print(f"  {name:<15} {roads.load(name).description}")
    print("3D world (python -m apex drive3d <name>):")
    for name in worlds.names():
        print(f"  {name:<15} {worlds.load(name).description}")
    print("Parking (python -m apex park <name>):")
    for name in lots.names():
        print(f"  {name:<15} {lots.load(name).description}")
    return 0


def command_run(args) -> int:
    scenario = load_scenario(args.scenario)
    print(f"=== APEX RUN: {scenario.name}, seed {args.seed}, driver {args.driver}, "
          f"{describe_sensing(args)} ===")
    window = Window(scenario) if args.window else None
    try:
        run = execute(scenario, args.seed, args.driver, args.sensors, not args.raw, window)
    finally:
        if window:
            window.close()
    folder = save(run)
    save_plot(run, folder / "plot.png")
    recording.save(run, folder)
    print("What the driver did:")
    events = timeline(run)
    for time, event in events if len(events) <= LONGEST_LOG else events[:LONGEST_LOG]:
        print(f"  {time:5.1f} s  {event}")
    if len(events) > LONGEST_LOG:
        print(f"  ...and {len(events) - LONGEST_LOG} more changes of mind, all in run.json")
    print_checks(run)
    if run.perception:
        print("How well it saw the other cars:")
        print_perception(run.perception)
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
        for row, traffic, seen in zip(run.rows, run.traffic, run.seen):
            window.show(row, traffic, seen)
    finally:
        window.close()
    return 0


def command_evaluate(args) -> int:
    names = args.scenario or scenario_names()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    print(f"=== APEX EVALUATION: driver {args.driver}, {describe_sensing(args)}, "
          f"seeds {seeds[0]}-{seeds[-1]} ===")
    print("Each number is the worst result over all seeds. '-' means it does not apply.")
    print(f"{'scenario':<15}{'passed':>9}{'crashes':>9}"
          + "".join(f"{title:>11}" for title, _, _ in TABLE))
    print(f"{'':<33}{'m':>11}{'s':>11}{'m/s2':>11}{'m/s2':>11}{'m/s2':>11}{'m':>11}")
    cases = [(load_scenario(name), seed, args.driver, args.sensors, not args.raw)
             for name in names for seed in seeds]
    records = run_cases(execute_case, cases, args.workers, len(seeds), print_scenario_row)

    seen = {metric: [record[metric] for record in records if metric in record]
            for metric in (*SEEN_AT_LEAST, *SEEN_AT_MOST)}
    if seen["cars_seen"]:
        print("How well it saw the other cars, on average:")
        print_perception({metric: sum(values) / len(values) for metric, values in seen.items()})

    sensing = f"{args.sensors}{'-raw' if args.raw else ''}"
    output = RESULTS / f"evaluation_{args.driver}_{sensing}.csv"
    write_csv(records, output)
    failed = print_failures(records, lambda r: (
        f"run {r['scenario']} --seed {r['seed']} --driver {r['driver']} "
        f"--sensors {r['sensors']}{'' if r['tracking'] else ' --raw'}"))
    print(f"Saved to {show_path(output)}")
    print(f"=== RESULT: {len(records) - failed} of {len(records)} runs passed ===")
    return 0 if not failed else 1


def command_vision(args) -> int:
    drive = recorded.RecordedDrive(DATA / "drives" / args.drive)
    print(f"=== APEX VISION: recorded drive {args.drive}, {len(drive) * recorded.STEP:.0f} s ===")

    def progress(done: int, total: int) -> None:
        if done % 20 == 0 or done == total:
            print(f"\rLooking for cars: image {done} of {total}", end="", flush=True)

    boxes, milliseconds = recorded.detect_all(drive, DATA / "yolox_s.onnx", progress)
    if milliseconds:
        print(f"\nThe network needs {milliseconds:.0f} ms per image on this computer.")
    tracked = recorded.track(drive, boxes)
    metrics = recorded.summarise(recorded.compare(drive, boxes, tracked))
    checks = recorded.meets(metrics)
    print(f"Compared with the car's radar, {metrics['comparisons']} times, for moving cars "
          "up to 60 m ahead:")
    show = {"cars_found": "{:.1%}", "cars_tracked": "{:.1%}", "distance_error": "{:.1%}",
            "tracked_distance_error": "{:.1%}", "tracked_speed_error_mps": "{:.2f}"}
    for name, style in show.items():
        if name in checks:
            bound, limit = recorded.TARGETS[name]
            print(f"[{'PASS' if checks[name] else 'FAIL'}] {name:<26}"
                  f"{style.format(metrics[name]):>7}  (target: {bound} {limit:g})")
        else:
            print(f"[    ] {name:<26}{style.format(metrics[name]):>7}")
    RESULTS.mkdir(exist_ok=True)
    output = RESULTS / f"vision_{args.drive}.json"
    output.write_text(json.dumps(metrics | {"checks": checks}, indent=2), encoding="utf-8")
    print(f"Saved to {show_path(output)}")
    if args.video:
        path = RESULTS / f"vision_{args.drive}.mp4"
        recorded.write_video(drive, boxes, tracked, path)
        print(f"Video saved to {show_path(path)}")
    print(f"=== RESULT: {'PASS' if all(checks.values()) else 'FAIL'} ===")
    return 0 if all(checks.values()) else 1


def command_dashboard(args) -> int:
    from apex.dashboard.server import serve  # the other commands start faster without it
    return serve(args.port, not args.no_browser)


def describe_sensing(args) -> str:
    return f"{args.sensors} sensors{' without tracking' if args.raw else ''}"


def print_perception(values: dict[str, float]) -> None:
    for metric, target in SEEN_AT_LEAST.items():
        print(f"[{'PASS' if values[metric] >= target else 'FAIL'}] {metric:<32}"
              f"{values[metric]:>7.1%}  (target: at least {target:.0%})")
    for metric, target in SEEN_AT_MOST.items():
        print(f"[{'PASS' if values[metric] <= target else 'FAIL'}] {metric:<32}"
              f"{values[metric]:>7.3f}  (target: at most {target:g})")


def print_scenario_row(records: list[dict]) -> None:
    cells = []
    for _, metric, worst in TABLE:
        values = [record[metric] for record in records if metric in record]
        cells.append(f"{worst(values):>11.2f}" if values else f"{'-':>11}")
    passed = f"{sum(record['passed'] for record in records)}/{len(records)}"
    crashes = sum(record["outcome"] == "collision" for record in records)
    print(f"{records[0]['scenario']:<15}{passed:>9}{crashes:>9}" + "".join(cells), flush=True)


def add_driving_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--driver", choices=DRIVERS, default="traffic")
    command.add_argument("--sensors", choices=SENSORS, default="normal",
                         help="how good the virtual sensors are")
    command.add_argument("--raw", action="store_true",
                         help="skip tracking: give the driver unprocessed readings")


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
    add_driving_options(command)
    command.add_argument("--window", action="store_true", help="watch it live")
    command.set_defaults(action=command_run)

    command = commands.add_parser("replay", help="watch a recorded run again")
    command.add_argument("folder", type=Path, help="for example results/merge_traffic_normal_seed0")
    command.set_defaults(action=command_replay)

    command = commands.add_parser("evaluate", help="test a driver on many random starts")
    command.add_argument("scenario", nargs="*", help="which scenarios (default: all)")
    add_driving_options(command)
    command.add_argument("--seeds", type=positive, default=20, help="random starts per scenario")
    command.add_argument("--first-seed", type=int, default=FIRST_HELD_OUT_SEED)
    command.add_argument("--workers", type=positive, default=max(1, (os.cpu_count() or 2) // 2),
                         help="how many runs to compute at the same time")
    command.set_defaults(action=command_evaluate)

    junction.add_commands(commands, RESULTS, FIRST_UNSEEN_SEED)
    parking.add_commands(commands, RESULTS, FIRST_UNSEEN_SEED)
    world3d.add_commands(commands, RESULTS, FIRST_UNSEEN_SEED)
    learning.add_commands(commands)

    command = commands.add_parser("vision", help="find cars in real recorded footage")
    command.add_argument("drive", nargs="?", default="dev",
                         help="dev (default), test1, test2 or test3")
    command.add_argument("--video", action="store_true", help="also save an annotated video")
    command.set_defaults(action=command_vision)

    command = commands.add_parser("dashboard", help="run, watch and compare in the browser")
    command.add_argument("--port", type=positive, default=8000)
    command.add_argument("--no-browser", action="store_true", help="do not open the browser")
    command.set_defaults(action=command_dashboard)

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
