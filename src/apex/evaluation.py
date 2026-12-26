"""Turn one recorded run into metrics and pass/fail checks.

The limits were chosen before the driver they judge was first run. They are
engineering targets for this project, not an industry or safety standard. A scenario
file may set its own value in a [limits] section, for example to allow hard braking
where the scenario is an emergency.
"""

from __future__ import annotations

import numpy as np

from apex.interfaces import STEP

SETTLING_TIME = 5.0  # s allowed to recover from the random start
FINAL_WINDOW = 5.0  # s at the end of the run used to judge cruise speed

# A 2 m wide car in a 4 m lane touches the line 1 m from the lane centre.
LINE_TOUCH = 1.0

AT_MOST = {
    # Roads with one lane: stay in it.
    "max_lateral_error_m": LINE_TOUCH,
    "settled_rms_lateral_error_m": 0.20,
    # Roads with several lanes: cross lines briskly, do not drive between lanes.
    "longest_line_crossing_s": 3.0,
    "speed_overshoot_mps": 1.0,
    # Roads without traffic: reach the cruise speed.
    "final_speed_error_mps": 0.5,
    # Comfort. Above roughly these values passengers start to complain.
    "max_lateral_acceleration_mps2": 3.5,
    "max_braking_mps2": 3.5,
    # Courtesy: the hardest braking our car forces on a car behind it.
    "braking_caused_mps2": 4.0,
}
AT_LEAST = {
    "min_gap_m": 2.0,  # bumper to bumper
    "min_time_to_collision_s": 1.5,  # if neither car changed speed
}


def evaluate(telemetry: dict[str, np.ndarray], outcome: str, target_speed: float,
             own_limits: dict[str, float] | None = None):
    """Return (metrics, checks, limits). Metrics that do not apply are left out."""
    time, speed = telemetry["time"], telemetry["speed"]
    error = np.abs(telemetry["lateral_error"])
    metrics = {
        "duration_s": float(time[-1]),
        "average_speed_mps": float(np.mean(speed)),
        "speed_overshoot_mps": float(max(0.0, speed.max() - target_speed)),
        "max_lateral_acceleration_mps2": float(np.abs(telemetry["lateral_acceleration"]).max()),
        "max_braking_mps2": float(max(0.0, -telemetry["acceleration"].min())),
    }
    if telemetry["lane_count"].max() == 1:
        settled = error[time >= min(SETTLING_TIME, time[-1])]
        metrics["max_lateral_error_m"] = float(error.max())
        metrics["settled_rms_lateral_error_m"] = float(np.sqrt(np.mean(settled**2)))
    else:
        metrics["longest_line_crossing_s"] = _longest_streak(error > LINE_TOUCH) * STEP

    if telemetry["traffic_count"].max() == 0:
        final_speed = speed[time >= time[-1] - FINAL_WINDOW]
        metrics["final_speed_error_mps"] = float(np.mean(np.abs(final_speed - target_speed)))
    else:
        metrics["braking_caused_mps2"] = float(telemetry["braking_caused"].max())
        gap, closing = telemetry["lead_gap"], speed - telemetry["lead_speed"]
        if np.isfinite(gap).any():
            metrics["min_gap_m"] = float(np.nanmin(gap))
        approaching = closing > 0.1  # False where there is no car ahead
        if approaching.any():
            metrics["min_time_to_collision_s"] = float(
                np.min(np.maximum(gap[approaching], 0.0) / closing[approaching]))

    limits = {name: value for name, value in (AT_MOST | AT_LEAST | (own_limits or {})).items()
              if name in metrics}
    checks = {"completed": outcome == "completed"}
    for name, limit in limits.items():
        checks[name] = metrics[name] <= limit if name in AT_MOST else metrics[name] >= limit
    return metrics, checks, limits


def _longest_streak(flags: np.ndarray) -> int:
    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest
