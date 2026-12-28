"""The 3D commands: `python -m apex drive3d` and `python -m apex evaluate3d`."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from apex import recording
from apex.batch import Diary, print_failures, run_cases, run_with_diary, write_csv
from apex.carfinder import best_model
from apex.evaluation import AT_LEAST
from apex.loop import DRIVERS
from apex.plot import save_plot
from apex.sensors import SENSORS
from apex.world3d import launch, scenarios

TITLES = {"traffic": "APEX Autonomous", "baseline": "First version: does not see other cars",
          "follower": "APEX Autonomous, without lane changes"}  # shown in videos
TABLE = (("min gap", "min_gap_m", min), ("min TTC", "min_time_to_collision_s", min),
         ("braking", "max_braking_mps2", max), ("caused", "braking_caused_mps2", max),
         ("cornering", "max_lateral_acceleration_mps2", max),
         ("speed", "average_speed_mps", min))


def add_commands(commands, results: Path, first_seed: int) -> None:
    command = commands.add_parser("drive3d", help="drive in the 3D simulator MetaDrive")
    command.add_argument("scenario", nargs="?", default="traffic",
                         help=f"one of: {', '.join(scenarios.names())}")
    command.add_argument("--seed", type=int, default=0, help="which random road and traffic")
    command.add_argument("--window", action="store_true", help="watch it live in 3D")
    command.add_argument("--video", action="store_true",
                         help="make a video of the drive; this takes a few minutes")
    _add_options(command)
    command.set_defaults(action=lambda args: _drive(args, results))

    command = commands.add_parser("evaluate3d", help="test the driver on many 3D roads")
    command.add_argument("scenario", nargs="*", help="which scenarios (default: all)")
    command.add_argument("--seeds", type=int, default=20, help="random roads per scenario")
    command.add_argument("--first-seed", type=int, default=first_seed)
    command.add_argument("--workers", type=int, help="drives at the same time; with the camera always one")
    _add_options(command)
    command.set_defaults(action=lambda args: _evaluate(args, results))


    command = commands.add_parser("showreel", help="make a short upright video for social media")
    command.set_defaults(action=lambda args: _showreel(results))


def _showreel(results: Path) -> int:
    video = results / "videos" / "showreel.mp4"
    print("=== APEX: making the upright video. This takes several minutes ===", flush=True)
    code = launch.make_showreel(video)
    if code == 0:
        print(f"Video saved to {video.relative_to(results.parent)}")
    print(f"=== RESULT: {'DONE' if code == 0 else 'NO VIDEO'} ===")
    return code


def _add_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--driver", choices=DRIVERS, default="traffic")
    command.add_argument("--sensors", choices=(*SENSORS, "camera"), default="normal",
                         help="'camera' sees the cars ahead through our own network")
    command.add_argument("--raw", action="store_true",
                         help="skip tracking: give the driver unprocessed readings")


def _drive(args, results: Path) -> int:
    scenario = scenarios.load(args.scenario)
    launch.python()  # complain before anything starts if MetaDrive is missing
    print(f"=== APEX 3D: {scenario.name}, seed {args.seed}, driver {args.driver}, "
          f"{args.sensors} sensors{' without tracking' if args.raw else ''} ===")
    print("Starting MetaDrive. This takes a few seconds...", flush=True)
    if args.sensors == "camera":
        print(f"Seeing with our network models/{best_model().name}")
    video = None
    if args.video:
        video = results / "videos" / (f"{scenario.name}_{args.driver}_{args.sensors}"
                                      f"_seed{args.seed}.mp4")
        print("Making the video. This takes a few minutes...", flush=True)
    run = launch.execute(scenario, args.seed, args.driver, args.sensors, not args.raw,
                         args.window and not video, video, TITLES.get(args.driver, args.driver))
    folder = launch.save(run, results)
    save_plot(run, folder / "plot.png")
    recording.save(run, folder)
    print(f"[{'PASS' if run.checks['completed'] else 'FAIL'}] outcome: {run.outcome} after "
          f"{run.metrics['duration_s']:.1f} s")
    for name, limit in run.limits.items():
        bound = "at least" if name in AT_LEAST else "at most"
        print(f"[{'PASS' if run.checks[name] else 'FAIL'}] {name:<32}"
              f"{run.metrics[name]:>7.2f}  ({bound} {limit:g})")
    drawn = f", drawn by {run.graphics}" if run.graphics else ""
    print(f"Loop time: {run.loop_ms_p95:.1f} ms for 95% of steps (budget 50 ms){drawn}")
    if video:
        print(f"Video saved to {video.relative_to(results.parent)}")
    print(f"Saved to {folder.relative_to(results.parent)}")
    print(f"=== RESULT: {'PASS' if run.passed else 'FAIL'} ===")
    return 0 if run.passed else 1


def _evaluate(args, results: Path) -> int:
    names = args.scenario or scenarios.names()
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    launch.python()
    sensing = f"{args.sensors}{'-raw' if args.raw else ''}"
    print(f"=== APEX 3D EVALUATION: driver {args.driver}, {sensing} sensors, "
          f"seeds {seeds[0]}-{seeds[-1]} ===")
    cases = {f"{name} {seed}": (scenarios.load(name), seed, args.driver, args.sensors, not args.raw)
             for name in names for seed in seeds}
    records = None
    if args.sensors == "camera":
        # Every drive needs the graphics card and much memory, so one at a time.
        print(f"Seeing with our network models/{best_model().name}. You can stop with Ctrl+C and "
              "start the same command again later: it continues.", flush=True)
        diary = Diary(results / f"world3d_{args.driver}_{sensing}.jsonl", launch.what_decides())
        try:
            records = run_with_diary(launch.execute_case, cases, diary)
        except KeyboardInterrupt:
            print("Stopped. The finished drives are saved. Start the same command to continue.")
            return 1
    print("Each number is the worst result over all seeds. '-' means it does not apply.")
    print(f"{'scenario':<12}{'passed':>8}{'crashes':>9}{'off road':>10}"
          + "".join(f"{title:>11}" for title, _, _ in TABLE))
    print(f"{'':<39}{'m':>11}{'s':>11}{'m/s2':>11}{'m/s2':>11}{'m/s2':>11}{'m/s':>11}")
    if records:
        for start in range(0, len(records), len(seeds)):
            _print_row(records[start:start + len(seeds)])
    else:
        workers = args.workers or max(1, (os.cpu_count() or 2) // 2)
        records = run_cases(launch.execute_case, list(cases.values()), workers, len(seeds),
                            _print_row)
    write_csv(records, results / f"world3d_{args.driver}_{sensing}.csv")
    failed = print_failures(records, lambda r: (
        f"drive3d {r['scenario']} --seed {r['seed']} --driver {r['driver']} "
        f"--sensors {r['sensors']}{'' if r['tracking'] else ' --raw'}"))
    print(f"=== RESULT: {len(records) - failed} of {len(records)} drives passed ===")
    return 0 if not failed else 1


def _print_row(records: list[dict]) -> None:
    outcomes = Counter(record["outcome"] for record in records)
    cells = []
    for _, metric, worst in TABLE:
        values = [record[metric] for record in records if metric in record]
        cells.append(f"{worst(values):>11.2f}" if values else f"{'-':>11}")
    passed = f"{sum(record['passed'] for record in records)}/{len(records)}"
    print(f"{records[0]['scenario']:<12}{passed:>8}{outcomes['collision']:>9}"
          f"{outcomes['left the road']:>10}" + "".join(cells), flush=True)
