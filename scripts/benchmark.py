"""Measure how fast this machine runs the simulator.

Our driving software will run in a loop: observe, decide, act, 20 times per
simulated second. Each turn therefore has a budget of 50 ms to keep up with real
time, and the simulator uses part of it. This script measures how much is left.

    python scripts/benchmark.py     # about 45 seconds; results go to results/benchmark.json
"""

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401  (importing it registers "highway-v0")
import numpy as np
import psutil

STEPS_PER_SECOND = 20
BUDGET_MS = 1000 / STEPS_PER_SECOND
WARMUP_STEPS = 20
MB = 1024**2
NO_INPUT = np.zeros(2, dtype=np.float32)

# (label, number of other cars, draw each frame?)
CASES = [
    ("light traffic", 5, False),
    ("medium traffic", 20, False),
    ("heavy traffic", 50, False),
    ("medium traffic + drawing", 20, True),
]


def measure(cars: int, draw: bool, seconds: float) -> dict:
    """Step the simulator for `seconds` and time each step. Resets are not timed."""
    config = {
        "action": {"type": "ContinuousAction"},
        "simulation_frequency": STEPS_PER_SECOND,
        "policy_frequency": STEPS_PER_SECOND,
        "vehicles_count": cars,
    }
    # Gymnasium's checker is off: it prints developer warnings and would distort the timing.
    env = gym.make("highway-v0", config=config, render_mode="rgb_array" if draw else None,
                   disable_env_checker=True)
    process = psutil.Process()
    seed = 0
    env.reset(seed=seed)
    step_ms = []

    def step():
        nonlocal seed
        start = time.perf_counter()
        _, _, terminated, truncated, _ = env.step(NO_INPUT)
        if draw:
            env.render()
        elapsed = (time.perf_counter() - start) * 1000
        if terminated or truncated:
            seed += 1
            env.reset(seed=seed)
        return elapsed

    for _ in range(WARMUP_STEPS):
        step()
    psutil.cpu_percent()  # the first call starts the measurement
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        step_ms.append(step())
    cpu_percent = psutil.cpu_percent()
    memory_mb = process.memory_info().rss / MB
    env.close()

    p95 = float(np.percentile(step_ms, 95))
    return {
        "cars": cars,
        "drawing": draw,
        "steps": len(step_ms),
        "median_ms": round(float(np.median(step_ms)), 2),
        "p95_ms": round(p95, 2),
        "times_real_time": round(BUDGET_MS / float(np.mean(step_ms)), 1),
        "keeps_up": p95 < BUDGET_MS,
        "whole_cpu_percent": cpu_percent,
        "process_memory_mb": round(memory_mb),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="APEX simulator benchmark")
    parser.add_argument("--seconds", type=float, default=10, help="measuring time per case")
    args = parser.parse_args()

    battery = psutil.sensors_battery()
    power = "unknown" if battery is None else "plugged in" if battery.power_plugged else "battery"
    memory = psutil.virtual_memory()
    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system": f"{platform.system()} {platform.release()}",
        "logical_cpus": psutil.cpu_count(),
        "power": power,
        "ram_free_gb": round(memory.available / 1024**3, 1),
        "python": platform.python_version(),
        "highway_env": version("highway-env"),
        "budget_ms": BUDGET_MS,
        "cases": {},
    }

    print("=== APEX BENCHMARK ===")
    print(f"Power: {power} | Free RAM: {report['ram_free_gb']} GB | "
          f"Budget: {BUDGET_MS:.0f} ms per step | {args.seconds:g} s per case")
    print(f"{'case':<26}{'median':>9}{'95%':>9}{'speed':>9}{'CPU':>7}{'RAM':>9}  keeps up?")
    for label, cars, draw in CASES:
        result = measure(cars, draw, args.seconds)
        report["cases"][label] = result
        print(f"{label:<26}{result['median_ms']:>6.1f} ms{result['p95_ms']:>6.1f} ms"
              f"{result['times_real_time']:>8.1f}x{result['whole_cpu_percent']:>6.0f}%"
              f"{result['process_memory_mb']:>6} MB  {'yes' if result['keeps_up'] else 'NO'}",
              flush=True)

    output = Path(__file__).resolve().parent.parent / "results" / "benchmark.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved to results/{output.name}")
    print("=== END ===")


if __name__ == "__main__":
    main()
