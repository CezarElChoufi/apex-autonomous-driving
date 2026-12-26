"""One format for every kind of run, so that the dashboard can show them all the same way.

Next to the detailed files of each run it writes two more: `summary.json` (what was run and
how it scored) and `playback.json` (what to draw, step by step, and the graphs).
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from apex import evaluation as road_limits
from apex.car import CENTRE_AHEAD, LENGTH, WIDTH, Pose, outline
from apex.interfaces import CAR_LENGTH, CAR_WIDTH, LANE_WIDTH, STEP
from apex.junction import evaluation as junction_limits
from apex.junction.scene import scene as junction_scene
from apex.junction.simulation import Passage
from apex.parking import evaluation as parking_limits
from apex.parking.simulation import Attempt
from apex.road import RoadPath
from apex.runner import Run
from apex.world3d.launch import Run3D

# What each metric is called on screen, its unit, a factor to convert it, and the decimals.
METRICS = {
    "completed": ("Reached the end", "", 1, 0),
    "parked": ("Parked in the bay", "", 1, 0),
    "duration_s": ("Duration", "s", 1, 1),
    "waiting_s": ("Time spent waiting", "s", 1, 1),
    "average_speed_mps": ("Average speed", "km/h", 3.6, 1),
    "speed_overshoot_mps": ("Faster than the cruise speed by", "km/h", 3.6, 1),
    "final_speed_error_mps": ("Off the cruise speed at the end by", "km/h", 3.6, 1),
    "max_lateral_acceleration_mps2": ("Hardest cornering", "m/s²", 1, 2),
    "max_braking_mps2": ("Hardest braking", "m/s²", 1, 2),
    "braking_caused_mps2": ("Hardest braking we caused", "m/s²", 1, 2),
    "max_lateral_error_m": ("Furthest from the lane centre", "m", 1, 2),
    "settled_rms_lateral_error_m": ("Typically off the lane centre by", "m", 1, 2),
    "longest_line_crossing_s": ("Longest time across a line", "s", 1, 1),
    "min_gap_m": ("Smallest gap to the car ahead", "m", 1, 1),
    "min_time_to_collision_s": ("Shortest time to collision", "s", 1, 1),
    "max_path_error_m": ("Furthest from the middle of our lane", "m", 1, 2),
    "min_clearance_m": ("Closest to anything else", "m", 1, 2),
    "min_time_apart_s": ("Shortest time apart at a crossing point", "s", 1, 1),
    "sideways_error_m": ("Sideways error in the bay", "m", 1, 2),
    "lengthways_error_m": ("Lengthways error in the bay", "m", 1, 2),
    "heading_error_deg": ("Crooked by", "°", 1, 1),
    "direction_changes": ("Changes of direction", "", 1, 0),
    "cars_seen": ("Cars in sight that it knew about", "%", 100, 1),
    "real_cars": ("Reported cars that were real", "%", 100, 1),
    "position_error_m": ("Position error of other cars", "m", 1, 2),
    "speed_error_mps": ("Speed error of other cars", "km/h", 3.6, 1),
}


def save(result: Run | Run3D | Passage | Attempt, folder: Path) -> None:
    make = {Run: _road, Run3D: _road, Passage: _junction, Attempt: _parking}[type(result)]
    summary, playback = make(result)
    summary["id"] = folder.name
    summary["created"] = datetime.now().astimezone().isoformat(timespec="seconds")
    for name, data in (("playback", playback), ("summary", summary)):
        (folder / f"{name}.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def _summary(result, kind: str, command: str, measures: list[dict], sensors: str) -> dict:
    return {"kind": kind, "scenario": result.scenario.name,
            "description": result.scenario.description, "seed": result.seed,
            "driver": result.driver, "sensors": sensors, "outcome": result.outcome,
            "passed": result.passed, "measures": measures,
            "command": f"python -m apex {command} {result.scenario.name} --seed {result.seed} "
                       f"--driver {result.driver} --sensors {sensors.replace('-raw', ' --raw')}"}


def _measures(metrics: dict, checks: dict, at_most: dict, at_least: dict) -> list[dict]:
    """Every check first, then the metrics that have no limit."""
    rows = []
    for name in (*checks, *(name for name in metrics if name not in checks)):
        label, unit, factor, decimals = METRICS[name]
        limit = at_most.get(name, at_least.get(name)) if name in checks else None
        rows.append({
            "name": name, "label": label, "unit": unit, "decimals": decimals,
            "value": metrics[name] * factor if name in metrics else None,
            "limit": None if limit is None else limit * factor,
            "bound": "at most" if name in at_most else "at least",
            "passed": checks.get(name)})
    return rows


def _column(rows: list[dict], name: str, factor: float = 1.0) -> list[float | None]:
    return [None if math.isnan(row[name]) else round(row[name] * factor, 3) for row in rows]


def _points(array) -> list[list[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in array]


def _places(cars) -> list[list[float]]:
    """(id, x, y, heading) of each car, rounded to what can be seen on a screen."""
    return [[int(id), round(x, 2), round(y, 2), round(heading, 3)] for id, x, y, heading in cars]


def _graph(id: str, title: str, unit: str, *series, limit: float | None = None) -> dict:
    """The first series is the one that really happened; the others explain it."""
    return {"id": id, "title": title, "unit": unit, "limit": limit,
            "series": [{"name": name, "values": values} for name, values in series]}


def _speed(rows, wanted: bool = True) -> dict:
    series = [("actual", _column(rows, "speed", 3.6))]
    if wanted:
        series.append(("target", _column(rows, "chosen_speed", 3.6)))
    return _graph("speed", "Speed", "km/h", *series)


def _steering(rows) -> dict:
    return _graph("steering", "Steering at the front wheels, positive is left", "°",
                  ("actual", _column(rows, "steering", 180 / math.pi)))


def _acceleration(rows) -> dict:
    return _graph("acceleration", "Acceleration, negative is braking", "m/s²",
                  ("actual", _column(rows, "acceleration")))


def _playback(rows, scene: dict, others: list, seen: list, graphs: list, metres: float,
              size=(LENGTH, WIDTH), follow: bool = False, middle=(0.0, 0.0)) -> dict:
    """`metres` is how much of the world to show from left to right."""
    return {"step": STEP, "size": list(size), "scene": scene,
            "view": {"metres": metres, "follow": follow, "middle": list(middle)},
            "x": _column(rows, "x"), "y": _column(rows, "y"), "heading": _column(rows, "heading"),
            "steering": _column(rows, "steering"), "speed": _column(rows, "speed"),
            "reason": [row["reason"] for row in rows], "others": others, "seen": seen,
            "graphs": graphs}


# --- Road ---------------------------------------------------------------------------------

def _road(run: Run) -> tuple[dict, dict]:
    sensors = run.sensors if run.tracking else f"{run.sensors}-raw"
    at_most = {k: v for k, v in run.limits.items() if k not in road_limits.AT_LEAST}
    at_least = {k: v for k, v in run.limits.items() if k in road_limits.AT_LEAST}
    measures = _measures(run.metrics | run.perception, run.checks, at_most, at_least)
    rows = run.rows
    graphs = [_speed(rows)]
    if any(not math.isnan(row["lead_gap"]) for row in rows):
        series = [("true", _column(rows, "lead_gap"))]
        if any(not math.isnan(row["seen_gap"]) for row in rows):
            series.append(("seen by our car", _column(rows, "seen_gap")))
        graphs.append(_graph("gap", "Gap to the car ahead", "m", *series,
                             limit=run.limits.get("min_gap_m")))
    if max(row["lane_count"] for row in rows) > 1:
        graphs.append(_graph("across", "Distance from the left lane, to the right", "m",
                             ("actual", _column(rows, "across", -1.0))))
    else:
        graphs.append(_graph("centre", "Distance from the lane centre, positive is left", "m",
                             ("actual", _column(rows, "lateral_error"))))
    graphs += [_steering(rows), _acceleration(rows)]
    others, seen = ([_places((c.id, c.x, c.y, c.heading) for c in cars) for cars in log]
                    for log in (run.traffic, run.seen))
    in_3d = isinstance(run, Run3D)
    return (_summary(run, *(("world3d", "drive3d") if in_3d else ("road", "run")), measures,
                     sensors),
            _playback(rows, run.scene if in_3d else _road_scene(run), others, seen, graphs,
                      metres=150.0, size=(CAR_LENGTH, CAR_WIDTH), follow=True))


def _road_scene(run: Run) -> dict:
    path = RoadPath(run.scenario.road)
    areas, lines = [], []
    for start, segment in zip(path.starts, path.segments):
        steps = max(2, round(segment.length / (5.0 if segment.radius else 100.0)) + 1)
        # Slightly short of the end, where the next segment begins.
        stations = start + np.linspace(0.0, segment.length - 1e-6, steps)

        def edge(lanes: float) -> np.ndarray:
            points = np.array([path.position(s, (lanes - 0.5) * LANE_WIDTH) for s in stations])
            return points * [1, -1]  # from HighwayEnv's axes to ours

        left, right = edge(0), edge(segment.lanes)
        areas.append({"kind": "asphalt", "points": _points(np.vstack([left, right[::-1]]))})
        lines += [{"kind": "edge", "points": _points(side)} for side in (left, right)]
        lines += [{"kind": "divider", "points": _points(edge(lane))}
                  for lane in range(1, segment.lanes)]
    return {"ground": "grass", "areas": areas, "lines": lines}


# --- Junction -----------------------------------------------------------------------------

def _junction(result: Passage) -> tuple[dict, dict]:
    measures = _measures(result.metrics, result.checks, junction_limits.AT_MOST,
                         junction_limits.AT_LEAST)
    rows = result.rows
    graphs = [_speed(rows),
              _graph("clearance", "Distance to the nearest car", "m",
                     ("actual", [None if v is None or v > 25 else v
                                 for v in _column(rows, "clearance")]),
                     limit=junction_limits.AT_LEAST["min_clearance_m"]),
              _acceleration(rows), _steering(rows)]
    shapes = junction_scene(result.scenario)
    areas = [{"kind": "asphalt", "points": _points(lane)} for lane in shapes.lanes]
    areas += [{"kind": "building", "points": _points(b.corners())} for b in shapes.buildings]
    lines = [{"kind": "edge", "points": _points(line)} for line in shapes.centre_lines]
    lines += [{"kind": "stop", "points": _points(line)} for line in shapes.give_way_lines]
    lines.append({"kind": "route", "points": _points(result.route.points[::2])})
    scene = {"ground": "grass", "areas": areas, "lines": lines}
    return (_summary(result, "junction", "junction", measures, result.sensors),
            _playback(rows, scene, [_places(cars) for cars in result.traffic],
                      [_places(cars) for cars in result.seen], graphs, metres=110.0))


# --- Parking ------------------------------------------------------------------------------

def _parking(result: Attempt) -> tuple[dict, dict]:
    measures = _measures(result.metrics, result.checks, parking_limits.AT_MOST,
                         parking_limits.AT_LEAST)
    rows, seen = [], []
    for row in result.rows:
        believed = outline(Pose(row["believed_x"], row["believed_y"], row["believed_heading"]))
        x, y = Pose(row["x"], row["y"], row["heading"]).ahead(CENTRE_AHEAD)
        rows.append(row | {"x": x, "y": y})
        seen.append(_places([(0, believed.x, believed.y, believed.heading)]))
    graphs = [_speed(rows, wanted=False),
              _graph("clearance", "Distance to the nearest object", "cm",
                     ("actual", [None if v is None or v > 200 else v
                                 for v in _column(rows, "clearance", 100)]),
                     limit=parking_limits.AT_LEAST["min_clearance_m"] * 100),
              _steering(rows)]
    areas = [{"kind": "car" if obstacle.length == LENGTH else "building",
              "points": _points(obstacle.corners())} for obstacle in result.lot.obstacles]
    lines = [{"kind": "edge", "points": _points(line)} for line in result.lot.lines]
    goal = outline(result.lot.goal).corners()
    lines.append({"kind": "goal", "points": _points([*goal, goal[0]])})
    for number, plan in enumerate(result.plans, start=1):
        for direction, points in _stretches(plan):
            lines.append({"kind": "forwards" if direction > 0 else "backwards",
                          "points": _points(points), "plan": number})
    playback = _playback(rows, {"ground": "asphalt", "areas": areas, "lines": lines},
                         [[] for _ in rows], seen, graphs, metres=34.0,
                         middle=(0.0, result.scenario.aisle / 2 - 1.0))
    playback["plan"] = [row["plan"] for row in rows]
    return _summary(result, "parking", "park", measures, result.sensors), playback


def _stretches(plan) -> list[tuple[int, list]]:
    """Split a planned path where the car changes direction."""
    stretches = []
    points = list(zip(plan.x, plan.y))
    for i in range(1, len(points)):
        if not stretches or stretches[-1][0] != plan.direction[i]:
            stretches.append((int(plan.direction[i]), [points[i - 1]]))
        stretches[-1][1].append(points[i])
    return stretches
