"""Turn one recorded run into metrics and pass/fail checks.

The limits below were chosen before the controller was first run. They are
engineering targets for this project, not an industry or safety standard.
"""

from __future__ import annotations

import numpy as np

SETTLING_TIME = 5.0  # s allowed to recover from the random start
FINAL_WINDOW = 5.0  # s at the end of the run used to judge cruise speed

LIMITS = {
    # A 2 m wide car in a 4 m lane touches the line 1 m from the centre.
    "max_lateral_error_m": 1.0,
    "settled_rms_lateral_error_m": 0.20,
    "speed_overshoot_mps": 1.0,
    "final_speed_error_mps": 0.5,
    # Above roughly this value passengers find cornering uncomfortable.
    "max_lateral_acceleration_mps2": 3.5,
}


def evaluate(telemetry: dict[str, np.ndarray], outcome: str, target_speed: float):
    """Return (metrics, checks) for one run."""
    time, speed = telemetry["time"], telemetry["speed"]
    error = np.abs(telemetry["lateral_error"])
    settled = error[time >= min(SETTLING_TIME, time[-1])]
    final_speed = speed[time >= time[-1] - FINAL_WINDOW]
    metrics = {
        "duration_s": float(time[-1]),
        "max_lateral_error_m": float(error.max()),
        "settled_rms_lateral_error_m": float(np.sqrt(np.mean(settled**2))),
        "speed_overshoot_mps": float(max(0.0, speed.max() - target_speed)),
        "final_speed_error_mps": float(np.mean(np.abs(final_speed - target_speed))),
        "max_lateral_acceleration_mps2": float(np.abs(telemetry["lateral_acceleration"]).max()),
    }
    checks = {"completed": outcome == "completed"}
    checks |= {name: metrics[name] <= limit for name, limit in LIMITS.items()}
    return metrics, checks
