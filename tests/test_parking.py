"""Automatic parking: geometry, planning, control, the safety layer and whole attempts."""

import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from apex.actuators import Actuators
from apex import __main__ as cli
from apex.interfaces import STEP, Command
from apex.kinematics import KinematicCar
from apex.parking import lot as lots
from apex.car import (CENTRE_AHEAD, LENGTH, WHEELBASE, WIDTH, Pose, Rectangle, gap,
                              outline, wrap)
from apex.parking.curves import all_curves, drive
from apex.parking.display import ParkingWindow
from apex.parking.driving import ParkingDriver, PathFollower, ProximityGuard
from apex.parking.evaluation import evaluate
from apex.parking.planner import HybridAStar, Path, plan_directly
from apex.parking.simulation import attempt_case
from apex.window import WindowClosed

STEERING_STEP = Actuators.STEERING_RATE * STEP


# Geometry

@pytest.mark.parametrize("other, expected", [
    (Rectangle(10.0, 0.0, 0.0, 4.0, 2.0), 6.0),
    (Rectangle(0.0, 5.0, 0.0, 4.0, 2.0), 3.0),
    (Rectangle(7.0, 6.0, 0.0, 4.0, 2.0), 5.0),  # corner to corner: 3-4-5 triangle
    (Rectangle(0.0, 3.0, math.pi / 2, 4.0, 2.0), 0.0),
    (Rectangle(0.5, 0.2, 0.3, 1.0, 0.5), 0.0),  # completely inside
])
def test_gap_between_rectangles(other, expected):
    ours = Rectangle(0.0, 0.0, 0.0, 4.0, 2.0)
    assert gap(ours, other) == pytest.approx(expected)
    assert gap(other, ours) == pytest.approx(expected)


def test_shortest_manoeuvres_always_exist_and_arrive():
    random = np.random.default_rng(0)
    for _ in range(300):
        x, y, heading = random.uniform([-5, -5, -math.pi], [5, 5, math.pi])
        curves = list(all_curves(x, y, heading))
        assert curves
        for pieces in curves:
            end = drive(pieces)
            assert (end[0], end[1]) == (pytest.approx(x, abs=1e-6), pytest.approx(y, abs=1e-6))
            assert wrap(end[2] - heading) == pytest.approx(0.0, abs=1e-6)
        shortest = min(sum(abs(length) for _, length in pieces) for pieces in curves)
        assert shortest >= math.hypot(x, y) - 1e-9


def test_shortest_manoeuvre_straight_back_is_straight_back():
    assert (("S", -3.0),) in [tuple((k, round(v, 9)) for k, v in curve)
                              for curve in all_curves(-3.0, 0.0, 0.0)]


@pytest.mark.parametrize("name", lots.names())
def test_every_lot_starts_and_ends_in_free_space(name):
    for seed in range(20):
        lot = lots.build(lots.load(name), seed)
        for pose in (lot.start, lot.goal):
            assert min(gap(outline(pose), o) for o in lot.obstacles) > 0.1, (seed, pose)


# Planning

def exact_clearance(path, obstacles):
    return min(gap(outline(Pose(x, y, h)), o)
               for x, y, h in zip(path.x[::3], path.y[::3], path.heading[::3])
               for o in obstacles)


@pytest.mark.parametrize("name", ["reverse_bay", "parallel"])
def test_planned_path_is_drivable_and_clear(name):
    lot = lots.build(lots.load(name), 0)
    planner = HybridAStar(lot.obstacles, margin=0.25)
    path = planner.plan(lot.start, lot.goal)
    for end, pose in ((0, lot.start), (-1, lot.goal)):
        assert (path.x[end], path.y[end]) == (pytest.approx(pose.x), pytest.approx(pose.y))
        assert wrap(path.heading[end] - pose.heading) == pytest.approx(0.0, abs=1e-6)
    assert np.hypot(np.diff(path.x), np.diff(path.y)).max() < 0.06  # no jumps
    assert np.abs(path.curvature).max() <= planner.max_curvature + 1e-9
    assert exact_clearance(path, lot.obstacles) > planner.allowed - 0.06
    # Heading must change exactly as the steering says, also when reversing.
    signed = np.hypot(np.diff(path.x), np.diff(path.y)) * path.direction[1:]
    turned = np.array([wrap(d) for d in np.diff(path.heading)])
    middle = (path.curvature[1:] == path.curvature[:-1]) & (path.direction[1:]
                                                            == path.direction[:-1])
    assert np.abs(turned - signed * path.curvature[1:])[middle].max() < 1e-3


def test_planner_admits_when_there_is_no_way():
    walls = tuple(Rectangle(x, y, heading, 12.0, 0.5) for x, y, heading in (
        (0.0, 3.0, 0.0), (0.0, -3.0, 0.0), (5.0, 0.0, math.pi / 2), (-5.0, 0.0, math.pi / 2)))
    planner = HybridAStar(walls, 0.2)
    planner.MAX_EXPLORED = 1500  # enough here, and quicker
    assert planner.plan(Pose(-1.0, 0.0, 0.0), Pose(20.0, 0.0, 0.0)) is None


# Control

def arc(direction, length=8.0, curvature=0.1):
    """A path that curves to the left, driven forwards or backwards."""
    distance = np.arange(0.0, length, 0.05) * direction
    heading = curvature * distance
    return Path(np.sin(heading) / curvature, (1 - np.cos(heading)) / curvature, heading,
                np.full(len(distance), curvature), np.full(len(distance), direction))


@pytest.mark.parametrize("direction", [1, -1])
def test_follower_returns_to_the_path_and_stops_at_its_end(direction):
    path = arc(direction)
    car = KinematicCar(Pose(0.0, 0.25, 0.05))  # beside the path and pointing the wrong way
    follower = PathFollower(path, 0.0, STEERING_STEP)
    for _ in range(1000):
        if follower.finished:
            break
        car.step(follower.drive(car.pose, car.speed, math.inf))
    assert follower.finished and abs(car.speed) < 0.05
    assert math.hypot(car.pose.x - path.x[-1], car.pose.y - path.y[-1]) < 0.06
    assert abs(wrap(car.pose.heading - path.heading[-1])) < 0.02


def test_speed_leaves_time_to_turn_the_wheels():
    lot = lots.build(lots.load("reverse_bay"), 0)
    path = plan_directly(lot.start, lot.goal)
    for section in PathFollower(path, 0.0, STEERING_STEP).sections:
        steering = np.arctan(WHEELBASE * section.rounded)
        needed = np.abs(np.gradient(steering, 0.02)) * section.speed
        assert needed.max() <= Actuators.STEERING_RATE


def test_guard_slows_down_and_then_stops():
    guard = ProximityGuard()
    limits = [guard.speed_limit(nearest) for nearest in (1.0, 0.4, 0.2, 0.1)]
    assert limits == sorted(limits, reverse=True) and limits[-1] > 0
    assert guard.speed_limit(0.05) == 0.0


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("speed", [0.3, 1.0, 1.5])
def test_guard_stops_in_time_even_if_the_plan_drives_on(direction, speed):
    guard, car, wall = ProximityGuard(), KinematicCar(Pose(0.0, 0.0, 0.0)), 3.0
    car.speed = direction * speed
    for _ in range(400):
        nearest = wall - abs(car.pose.x)
        assert nearest > 0
        car.step(guard.check(Command(direction * 2.0, 0.0), car.speed,
                             guard.speed_limit(nearest)))
        assert car.speed * direction >= 0  # braking never turns into driving back
    assert abs(car.speed) < 0.02


def test_guard_overrules_the_plan():
    lot = lots.build(lots.load("reverse_bay"), 0)
    driver = ParkingDriver(lot.goal, lot.obstacles, STEERING_STEP)
    driver.decide(lot.start, 0.0, nearest=1.0)
    assert driver.decide(lot.start, 0.5, nearest=1.0).reason.startswith("driving")
    decision = driver.decide(lot.start, 0.5, nearest=0.03)
    assert decision.reason == "stopped for safety"
    assert decision.command.acceleration == -Actuators.MAX_BRAKING
    assert driver.decide(lot.start, 0.0, nearest=1.0).reason == "stopped for safety"


def test_scoring_measures_errors_in_the_bays_own_directions():
    goal = Pose(0.0, 0.0, math.pi / 2)
    metrics, checks = evaluate(Pose(0.1, -0.2, math.pi / 2), goal, "parked", 0.5, 1, 10.0)
    assert metrics["sideways_error_m"] == pytest.approx(0.1)
    assert metrics["lengthways_error_m"] == pytest.approx(0.2)
    assert all(checks.values())
    assert not evaluate(goal, goal, "parked", 0.1, 1, 10.0)[1]["min_clearance_m"]


# Whole attempts

CASES = [
    *((name, 0, "planner", "normal") for name in lots.names()),
    *((name, 0, "direct", "ideal") for name in ("reverse_bay", "parallel")),
    *((name, 1, "planner", "poor") for name in ("tight_aisle", "forward_bay")),
    ("angled_bay", 0, "planner", "normal"),  # a second time, to compare
]


@pytest.fixture(scope="module")
def results():
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        return list(pool.map(attempt_case, [(lots.load(name), *rest) for name, *rest in CASES]))


def test_every_scenario_is_parked_within_the_limits(results):
    for record in results[:len(lots.names())]:
        assert record["passed"], record


def test_ignoring_obstacles_ends_in_a_collision(results):
    assert [r["outcome"] for r in results if r["driver"] == "direct"] == ["collision"] * 2


def test_with_poor_sensors_it_would_rather_stop_than_crash(results):
    for record in (r for r in results if r["sensors"] == "poor"):
        assert record["outcome"] in ("parked", "stopped for safety", "no way in"), record


def test_same_seed_parks_exactly_the_same_way(results):
    first, again = (dict(r) for r in results if r["scenario"] == "angled_bay")
    for record in (first, again):
        del record["planning_seconds"]
    assert first == again


def test_command_line(tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    monkeypatch.setattr(cli, "RESULTS", results)

    def command(*arguments):
        monkeypatch.setattr("sys.argv", ["apex", *arguments])
        return cli.main(), capsys.readouterr()

    code, text = command("park", "angled_bay")
    assert code == 0 and "RESULT: PASS" in text.out
    folder = results / "park_angled_bay_planner_normal_seed0"
    assert (folder / "plot.png").stat().st_size > 10_000 and (folder / "run.json").is_file()
    code, text = command("evaluate-parking", "reverse_bay", "--seeds", "2", "--driver", "direct",
                         "--workers", "1")
    assert code == 1 and "0 of 2 attempts passed" in text.out
    assert "python -m apex park reverse_bay --seed 200 --driver direct" in text.out
    code, text = command("park", "moon")
    assert code == 2 and "Unknown parking scenario" in text.err


def test_window_draws_the_car_and_can_be_closed(monkeypatch):
    import pygame
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.quit()
    scenario = lots.load("reverse_bay")
    window = ParkingWindow(scenario, 0)
    lot = lots.build(scenario, 0)
    row = {"time": 0.0, "x": lot.start.x, "y": lot.start.y, "heading": lot.start.heading,
           "speed": 0.0, "steering": 0.0, "clearance": 1.0, "believed_x": lot.start.x,
           "believed_y": lot.start.y, "believed_heading": lot.start.heading, "reason": "test"}
    driver = ParkingDriver(lot.goal, lot.obstacles, STEERING_STEP)
    window.show(row, driver)
    middle = window.pixel(*lot.start.ahead(CENTRE_AHEAD - 0.5))
    assert window.screen.get_at((int(middle[0]), int(middle[1])))[:3] == (240, 196, 40)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    with pytest.raises(WindowClosed):
        window.show(row, driver)
    window.close()


def test_a_bay_smaller_than_the_car_is_rejected():
    data = lots.load("reverse_bay").to_dict()
    with pytest.raises(ValueError, match="larger than the car"):
        lots.ParkingScenario.from_dict(data | {"bay_width": WIDTH})
    with pytest.raises(ValueError, match="larger than the car"):
        lots.ParkingScenario.from_dict(data | {"bay_length": LENGTH})
