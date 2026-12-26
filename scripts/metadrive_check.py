"""Does the 3D simulator MetaDrive run well enough on this computer?

Run it with the environment made for MetaDrive, not with the project's own one:

    .venv-metadrive\\Scripts\\python.exe scripts\\metadrive_check.py

It opens a window in which a car drives by itself for a short while. That car is steered by
MetaDrive's own simple driver, not by ours: this only measures the computer.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
STEP = 0.05  # s of simulated time per step, as in the rest of the project

# Set before the first test on the laptop. Our driver thinks 20 times per second, so it has
# 50 ms per step. It has needed up to 16 ms there, so 30 ms remain for the simulator with a
# few milliseconds to spare.
LIMIT_MS = 30.0
LONGEST = 40.0  # s to spend on one case; a slow computer measures fewer steps

WINDOW = {"use_render": True, "window_size": (1200, 675)}
CASES = {
    "no picture": {},
    "3D window": WINDOW,
    "3D window, simpler": WINDOW | {"window_size": (800, 450), "show_terrain": False,
                                    "show_skybox": False, "shadow_range": 20},
}


def measure(case: str, steps: int) -> dict:
    """Drive one case and time every step. Runs in a process of its own."""
    import logging

    import numpy as np
    from panda3d.core import Filename, loadPrcFileData
    loadPrcFileData("", "sync-video 0")  # do not wait for the screen

    from metadrive import MetaDriveEnv
    from metadrive.policy.idm_policy import IDMPolicy

    env = MetaDriveEnv({
        "map": "SCSCS", "num_scenarios": 1, "start_seed": 5, "traffic_density": 0.12,
        "random_traffic": False, "agent_policy": IDMPolicy, "log_level": logging.ERROR,
        "physics_world_step_size": STEP / 2, "decision_repeat": 2, **CASES[case]})
    try:
        env.reset()
        if env.config["use_render"]:
            env.engine.force_fps.disable()  # it would slow the window down to real time
        graphics = None
        if env.engine.win is not None and env.config["use_render"]:
            gsg = env.engine.win.getGsg()
            graphics = f"{gsg.getDriverRenderer()}, OpenGL {gsg.getDriverVersion()}"
        warm_up, times, cars = min(40, steps // 4), [], []
        pictured, until = False, time.perf_counter() + LONGEST
        for step in range(warm_up + steps):
            started = time.perf_counter()
            _, _, terminated, truncated, _ = env.step([0.0, 0.0])
            if step >= warm_up:
                times.append((time.perf_counter() - started) * 1000)
                cars.append(len(env.engine.traffic_manager.vehicles))
            late = time.perf_counter() > until
            if case == "3D window" and not pictured and (late or step == warm_up + steps // 2):
                RESULTS.mkdir(exist_ok=True)
                picture = Filename.fromOsSpecific(str(RESULTS / "metadrive_check.png"))
                pictured = env.engine.win.saveScreenshot(picture)
            if late and len(times) >= 5:
                break
            if terminated or truncated:
                env.reset()
        return {"median": float(np.median(times)), "slow": float(np.percentile(times, 95)),
                "cars": float(np.mean(cars)), "graphics": graphics}
    finally:
        env.close()


def run(case: str, steps: int) -> dict | None:
    """Measure in a new process, because a graphics driver can take the whole process down."""
    done = subprocess.run([sys.executable, __file__, "--case", case, "--steps", str(steps)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line.removeprefix("RESULT "))
    print(f"[FAIL] {case}: it stopped with code {done.returncode}. Its last words:")
    for line in (done.stdout + done.stderr).strip().splitlines()[-12:]:
        print(f"         {line}")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Check MetaDrive on this computer")
    parser.add_argument("--steps", type=int, default=600, help="measured steps per case")
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        print("RESULT " + json.dumps(measure(args.case, args.steps)), flush=True)
        return 0

    try:
        metadrive = version("metadrive-simulator")
    except PackageNotFoundError:
        print("MetaDrive is not installed here. Start this script with\n"
              r"  .venv-metadrive\Scripts\python.exe scripts\metadrive_check.py")
        return 2
    print(f"=== METADRIVE CHECK: version {metadrive}, Python {sys.version.split()[0]} ===")
    from metadrive.pull_asset import ROOT_DIR, pull_asset
    if not (ROOT_DIR / "assets" / "version.txt").exists():
        print("Downloading the 3D models. This happens only once (134 MB)...", flush=True)
        pull_asset(False)

    print(f"Each case drives up to {args.steps} steps. A window opens twice and closes by itself.")
    print(f"{'case':<20}{'typical step':>14}{'slow steps':>13}{'other cars':>12}")
    results = {}
    for case in CASES:
        result = results[case] = run(case, args.steps)
        if result:
            print(f"{case:<20}{result['median']:>11.1f} ms{result['slow']:>10.1f} ms"
                  f"{result['cars']:>12.0f}", flush=True)
    window, simpler = results["3D window"], results["3D window, simpler"]
    if window:
        print(f"Graphics: {window['graphics']}")
        print(f"Picture saved to {Path('results') / 'metadrive_check.png'}")
    print(f"Limit: 95% of steps within {LIMIT_MS:.0f} ms.")
    if window and window["slow"] <= LIMIT_MS:
        verdict = "RUNS WELL"
    elif simpler and simpler["slow"] <= LIMIT_MS:
        verdict = "RUNS WELL WITH SIMPLER GRAPHICS"
    else:
        verdict = "TOO SLOW" if window or simpler else "DOES NOT WORK"
    print(f"=== RESULT: {verdict} ===")
    return 0 if verdict.startswith("RUNS") else 1


if __name__ == "__main__":
    sys.exit(main())
