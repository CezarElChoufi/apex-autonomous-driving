"""Smoke test: does the simulator install, run, repeat and draw on this machine?

Nobody drives in this test. Our car holds its steering straight and its speed
constant, so it may hit slower traffic. That is expected: avoiding that is the
job of the controller we write in Milestone 1.

    python scripts/smoke_test.py              # opens a window for up to 10 seconds
    python scripts/smoke_test.py --no-window  # same checks without a window
"""

import argparse
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401  (importing it registers "highway-v0")
import numpy as np
import pygame

SEED = 7
SIMULATED_SECONDS = 10
STEPS_PER_SECOND = 20
RESULTS = Path(__file__).resolve().parent.parent / "results"

CONFIG = {
    "action": {"type": "ContinuousAction"},  # raw [acceleration, steering]
    "simulation_frequency": STEPS_PER_SECOND,
    "policy_frequency": STEPS_PER_SECOND,
    "vehicles_count": 15,
    "duration": SIMULATED_SECONDS,
    "real_time_rendering": True,  # window only: play at normal speed
    "screen_width": 1200,
    "screen_height": 200,
}
NO_INPUT = np.zeros(2, dtype=np.float32)


def run(seed: int, render_mode: str | None = None, screenshot: Path | None = None):
    """Run one episode with no driver input. Return every observation and the outcome."""
    # Gymnasium's own checker only prints developer warnings here, so it is off.
    env = gym.make("highway-v0", config=CONFIG, render_mode=render_mode,
                   disable_env_checker=True)
    try:
        observation, _ = env.reset(seed=seed)
        history = [observation]
        done = False
        while not done:
            observation, _, terminated, truncated, info = env.step(NO_INPUT)
            history.append(observation)
            done = terminated or truncated
            if render_mode == "human":  # env.step() has already drawn this frame
                viewer = env.unwrapped.viewer
                if viewer is None:
                    sys.exit("The window was closed early. Run the test again and let it "
                             "close by itself.")
                if screenshot and len(history) == STEPS_PER_SECOND:
                    pygame.image.save(viewer.screen, str(screenshot))
        return np.array(history), info
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="APEX simulator smoke test")
    parser.add_argument("--no-window", action="store_true", help="do not open a window")
    args = parser.parse_args()

    print("=== APEX SMOKE TEST ===")
    print(f"Python {platform.python_version()} | highway-env {version('highway-env')} "
          f"| gymnasium {version('gymnasium')} | numpy {version('numpy')}")

    first, _ = run(SEED)
    second, _ = run(SEED)
    other, _ = run(SEED + 1)
    checks = {
        "simulation runs and returns valid numbers": len(first) > 1 and np.isfinite(first).all(),
        "same seed gives an identical run": np.array_equal(first, second),
        "different seed gives different traffic": not np.array_equal(first[0], other[0]),
    }

    if not args.no_window:
        print("Opening the simulation window...")
        RESULTS.mkdir(exist_ok=True)
        screenshot = RESULTS / "smoke_test.png"
        screenshot.unlink(missing_ok=True)
        shown, info = run(SEED, render_mode="human", screenshot=screenshot)
        checks["window opens and draws the road"] = screenshot.exists()
        checks["drawing does not change the simulation"] = np.array_equal(first, shown)
        ending = "hit another car" if info["crashed"] else "reached the time limit"
        print(f"Our car {ending} after {(len(shown) - 1) / STEPS_PER_SECOND:.1f} simulated seconds "
              "(nobody was driving).")

    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    ok = all(checks.values())
    print(f"=== RESULT: {'PASS' if ok else 'FAIL'} ===")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
