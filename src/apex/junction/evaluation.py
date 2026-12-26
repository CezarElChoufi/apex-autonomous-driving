"""Score one passage through a junction. The limits were chosen before the first attempt."""

from __future__ import annotations

import numpy as np

AT_MOST = {
    "max_path_error_m": 0.8,  # a 1.9 m wide car in a 3.5 m lane touches the line here
    "braking_caused_mps2": 3.0,  # the hardest braking of a car that had priority over us
    "max_lateral_acceleration_mps2": 3.5,
    "max_braking_mps2": 5.0,
}
AT_LEAST = {
    "min_clearance_m": 0.8,  # to any other car, at any moment
    # Time between one car leaving a spot and the other arriving there. Traffic engineers
    # call this the post-encroachment time; below about 1 s counts as a near miss.
    "min_time_apart_s": 1.0,
}


def evaluate(rows: list[dict], outcome: str, time_apart: float | None):
    """Return (metrics, checks). Metrics that do not apply are left out."""
    data = {name: np.array([row[name] for row in rows]) for name in (
        "time", "speed", "path_error", "braking_caused", "lateral_acceleration", "acceleration",
        "clearance")}
    metrics = {
        "duration_s": float(data["time"][-1]),
        "waiting_s": float(np.count_nonzero(data["speed"] < 0.3) * data["time"][1]),
        "max_path_error_m": float(np.abs(data["path_error"]).max()),
        "braking_caused_mps2": float(data["braking_caused"].max()),
        "max_lateral_acceleration_mps2": float(np.abs(data["lateral_acceleration"]).max()),
        "max_braking_mps2": float(max(0.0, -data["acceleration"].min())),
    }
    if np.isfinite(data["clearance"]).any():
        metrics["min_clearance_m"] = float(np.nanmin(data["clearance"]))
    if time_apart is not None:
        metrics["min_time_apart_s"] = time_apart
    checks = {"completed": outcome == "completed"}
    checks |= {name: metrics[name] <= limit for name, limit in AT_MOST.items()}
    checks |= {name: metrics[name] >= limit for name, limit in AT_LEAST.items()
               if name in metrics}
    return metrics, checks
