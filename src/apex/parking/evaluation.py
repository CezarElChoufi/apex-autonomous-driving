"""Score one parking attempt. The limits were chosen before the first attempt."""

from __future__ import annotations

import math

from apex.parking.car import CENTRE_AHEAD, Pose, wrap

AT_MOST = {
    "sideways_error_m": 0.15,
    "lengthways_error_m": 0.25,
    "heading_error_deg": 2.5,
    "direction_changes": 6,
}
AT_LEAST = {"min_clearance_m": 0.15}  # to anything, at any moment


def evaluate(final: Pose, goal: Pose, outcome: str, min_clearance: float,
             direction_changes: int, seconds: float):
    """Return (metrics, checks). Errors are measured at the middle of the car."""
    x, y = final.ahead(CENTRE_AHEAD)
    goal_x, goal_y = goal.ahead(CENTRE_AHEAD)
    cos, sin = math.cos(goal.heading), math.sin(goal.heading)
    metrics = {
        "duration_s": seconds,
        "sideways_error_m": abs(-sin * (x - goal_x) + cos * (y - goal_y)),
        "lengthways_error_m": abs(cos * (x - goal_x) + sin * (y - goal_y)),
        "heading_error_deg": abs(math.degrees(wrap(final.heading - goal.heading))),
        "direction_changes": direction_changes,
        "min_clearance_m": min_clearance,
    }
    checks = {"parked": outcome == "parked"}
    checks |= {name: metrics[name] <= limit for name, limit in AT_MOST.items()}
    checks |= {name: metrics[name] >= limit for name, limit in AT_LEAST.items()}
    return metrics, checks
