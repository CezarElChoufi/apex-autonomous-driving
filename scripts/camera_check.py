"""Can our car drive with its own camera on this computer, and how fast?

Run it with MetaDrive's environment:

    .venv-metadrive\\Scripts\\python.exe scripts\\camera_check.py

It measures three things: the time for one step with window, camera, network and driver; how
fast training pictures can be made; and whether our network sees as well in pictures drawn by
this graphics card as it does on the computer where it was developed. For that, both draw the
same 75 moments of the same road. The numbers say nothing about the network in general: this
is a queue on one road, and `python -m apex test-camera` tests it on several.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from apex.carfinder import INCLUDED, CarFinder, annotate, best_model  # noqa: E402

PICTURE = PROJECT / "results" / "camera_check.png"
SEED = 3003  # a road that the network was not trained on
PICTURES, EVERY = 75, 4  # steps between two pictures
# Share of the cars that the included network finds in these pictures on the computer where it
# was developed, and how much less is still accepted.
EXPECTED = {(0, 30): 0.98, (30, 50): 0.67, (50, 80): 0.81}
TOLERANCE = 0.10
REAL_TIME, HALF_SPEED = 50.0, 100.0  # ms per step; set before the first test on the laptop
LONGEST = 60.0  # s to spend on measuring the time
DISTANCES = ((0, 30), (30, 50), (50, 80))  # m


def drive_with_camera(steps: int) -> dict:
    import numpy as np
    from panda3d.core import loadPrcFileData

    from apex.loop import DRIVERS
    from apex.world3d.camera import CameraSimulator
    from apex.world3d.scenarios import load
    loadPrcFileData("", "sync-video 0")
    simulator, finder = CameraSimulator(window=True), CarFinder(best_model())
    observation = simulator.reset(load("busy"), SEED)
    driver = DRIVERS["traffic"](simulator.wheelbase)
    times, network, until = [], [], time.perf_counter() + LONGEST
    for step in range(steps + 20):
        started = time.perf_counter()
        picture = simulator.picture()
        before = time.perf_counter()
        finder.find(picture)
        network.append((time.perf_counter() - before) * 1000)
        # This only measures time, so the driver still gets the exact positions here.
        observation = simulator.step(driver.decide(observation).command)
        times.append((time.perf_counter() - started) * 1000)
        if simulator.outcome or time.perf_counter() > until and len(times) > 25:
            break
    simulator.close()
    return {"typical": float(np.median(times[20:])), "slow": float(np.percentile(times[20:], 95)),
            "network": float(np.median(network[20:])), "steps": len(times) - 20}


def look_at_pictures(_: int) -> dict:
    import cv2
    import numpy as np

    from apex.loop import DRIVERS
    from apex.world3d.camera import CameraSimulator
    from apex.world3d.scenarios import load
    simulator, finder = CameraSimulator(labels=True), CarFinder(best_model())
    observation = simulator.reset(load("busy"), SEED)
    driver = DRIVERS["traffic"](simulator.wheelbase)
    screens = [s for s in simulator.env.engine.graphicsEngine.getWindows() if s.isActive()]
    times, best = [], (-1, None)
    seen, errors = {limits: [0, 0] for limits in DISTANCES}, []
    while len(times) < PICTURES and not simulator.outcome:
        for step in range(EVERY):
            for screen in screens:  # draw only what will be looked at
                screen.setActive(step == EVERY - 1)
            started = time.perf_counter()
            observation = simulator.step(driver.decide(observation).command)
        picture, truth = simulator.picture(), simulator.visible_cars()
        times.append((time.perf_counter() - started) * 1000)
        cars = finder.find(picture)
        for car in truth:
            if car["pixels"] < 12 or abs(math.atan2(car["y"], car["x"])) > math.radians(43):
                continue
            near = [c for c in cars if abs(c.x - car["x"]) < max(3.0, 0.25 * car["x"])
                    and abs(c.y - car["y"]) < max(1.5, 0.03 * car["x"])]
            for limits in DISTANCES:
                if limits[0] <= car["x"] < limits[1]:
                    seen[limits][0] += bool(near)
                    seen[limits][1] += 1
            if near:
                errors.append(min(abs(c.x - car["x"]) for c in near) / car["x"])
        useful = sum(car["pixels"] > 60 for car in truth)
        if useful > best[0]:
            best = (useful, annotate(picture, cars))
    simulator.close()
    PICTURE.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(PICTURE), best[1])
    return {"ms": float(np.median(times)), "pictures": len(times),
            "seen": [[*limits, *counts] for limits, counts in seen.items()],
            "error": float(np.median(errors)) if errors else math.nan}


def run(part: str, amount: int) -> dict | None:
    """In a new process, because only one MetaDrive can run in each."""
    done = subprocess.run([sys.executable, __file__, "--part", part, "--amount", str(amount)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line.removeprefix("RESULT "))
    print(f"[FAIL] {part}: it stopped with code {done.returncode}. Its last words:")
    for line in (done.stdout + done.stderr).strip().splitlines()[-12:]:
        print(f"         {line}")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Check driving by camera on this computer")
    parser.add_argument("--part", choices=("drive", "pictures"), help=argparse.SUPPRESS)
    parser.add_argument("--amount", type=int, default=400, help="steps to measure")
    args = parser.parse_args()
    if args.part:
        work = {"drive": drive_with_camera, "pictures": look_at_pictures}[args.part]
        print("RESULT " + json.dumps(work(args.amount)), flush=True)
        return 0

    print("=== CAMERA CHECK: this takes up to three minutes. A window opens once. ===", flush=True)
    drive = run("drive", args.amount)
    if drive:
        print(f"One step with window, camera, network and driver: typically "
              f"{drive['typical']:.0f} ms, slow ones {drive['slow']:.0f} ms", flush=True)
        print(f"  of which our network: {drive['network']:.0f} ms")
    look, as_good = run("pictures", args.amount), True
    if look:
        print(f"One training picture with its labels: {look['ms']:.0f} ms, so 10,000 take "
              f"about {look['ms'] / 6:.0f} minutes")
        included = best_model() == INCLUDED
        print(f"Our network{'' if included else ' trained here'}, on {look['pictures']} pictures "
              "of a queue on a new road:")
        for near, far, found, there in look["seen"]:
            expected = EXPECTED[near, far]
            as_good &= found / there >= expected - TOLERANCE
            print(f"  cars {near}-{far} m away: found {found} of {there} ({found / there:.0%}), "
                  f"on the other computer {expected:.0%}")
        print(f"  distance typically off by {look['error']:.1%}")
        print(f"Picture saved to {PICTURE.relative_to(PROJECT)}")
        print(f"  Pictures: {'AS GOOD AS EXPECTED' if as_good else 'WORSE THAN EXPECTED'}")
    if not drive or not look:
        verdict = "DOES NOT WORK"
    elif drive["slow"] <= REAL_TIME:
        verdict = "REAL TIME"
    elif drive["slow"] <= HALF_SPEED:
        verdict = "WORKS, SLOWER THAN REAL TIME"
    else:
        verdict = "TOO SLOW TO WATCH LIVE"
    print(f"=== RESULT: {verdict} ===")
    return 0 if drive and look else 1


if __name__ == "__main__":
    sys.exit(main())
