"""Junctions: the geometry, the other cars, judging gaps, and complete drives."""

import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pygame
import pytest

from apex import __main__ as cli
from apex.car import LENGTH, WIDTH, Rectangle, gap
from apex.interfaces import STEP
from apex.junction import roads
from apex.junction.display import JunctionWindow
from apex.junction.driving import DRIVERS, GapJudge, JunctionDriver, MapVehicle, blocks
from apex.junction.evaluation import evaluate
from apex.junction.roads import APPROACH, ARMS, LANE, conflicts, zones
from apex.junction.simulation import _time_apart, drive_through, drive_through_case
from apex.junction.traffic import Traffic
from apex.topview import OURS
from apex.window import WindowClosed

CROSSING, ROUNDABOUT = roads.load("crossing"), roads.load("roundabout")


def vehicle(route, progress, speed, id=1):
    x, y, heading = route.at(progress)
    return MapVehicle(id, x, y, speed * math.cos(heading), speed * math.sin(heading), 0.0)


# --- Geometry ---------------------------------------------------------------------------

@pytest.mark.parametrize("scenario", [CROSSING, ROUNDABOUT], ids=lambda s: s.name)
def test_every_route_keeps_right_and_has_no_kinks(scenario):
    for origin in ARMS:
        for destination in ARMS:
            if origin == destination:
                continue
            route = scenario.route(origin, destination)
            for distance, arm, way in ((5.0, origin, -1), (route.length - 5.0, destination, 1)):
                x, y, heading = route.at(distance)
                driving = np.array([math.cos(heading), math.sin(heading)])
                outwards = np.array([math.cos(ARMS[arm]), math.sin(ARMS[arm])])
                assert driving @ outwards == pytest.approx(way, abs=1e-6)
                to_the_right = driving[1] * x - driving[0] * y
                assert to_the_right == pytest.approx(LANE / 2, abs=1e-6)
            # The tightest bend must be possible for our car (about 5 m of radius).
            assert np.abs(route.curvature).max() < 1 / 5.0


def test_location_on_a_route_is_found_again():
    route = CROSSING.route("south", "west")
    for distance in (3.2, 160.0, 171.3, 300.0):
        x, y, heading = route.at(distance)
        aside = np.array([[x - 0.6 * math.sin(heading), y + 0.6 * math.cos(heading)]])
        (along,), (beside,) = route.locate(aside)
        assert along == pytest.approx(distance, abs=0.1)
        assert beside == pytest.approx(0.6, abs=0.02)


def test_conflicts_tell_crossing_from_merging():
    def with_ours(to, origin, destination):
        return conflicts(CROSSING.route("south", to), CROSSING.route(origin, destination))

    (crossing,) = with_ours("north", "west", "east")
    assert not crossing.merging
    # Straight across: the zone is as wide as the other car's lane plus some room.
    assert crossing.ours[1] - crossing.ours[0] < 6.0
    (merging,) = with_ours("east", "west", "east")
    assert merging.merging and merging.ours[1] > APPROACH + 50.0
    assert with_ours("east", "east", "west") == []  # the oncoming lane is not in our way


def test_inside_a_roundabout_we_have_priority():
    _, give_way, priority = zones(ROUNDABOUT)
    assert {zone.route.origin for zone in give_way} == {"west", "north"}  # east turns off before
    assert {zone.route.origin for zone in priority} == {"east"}
    assert min(zone.ours[0] for zone in priority) > max(zone.ours[0] for zone in give_way)
    assert zones(CROSSING)[2] == []  # on the crossing the main road always goes first


def test_a_building_blocks_the_view():
    wall = Rectangle(5.0, 0.0, 0.3, 2.0, 2.0)
    points = np.array([[10.0, 0.0], [3.0, 0.0], [10.0, 9.0], [-10.0, 0.0]])
    assert blocks(wall, (0.0, 0.0), points).tolist() == [True, False, False, False]


# --- Judging gaps -----------------------------------------------------------------------

@pytest.mark.parametrize("name, longest", [("crossing", 7.5), ("right_turn", 7.0),
                                           ("roundabout", 6.0)])
def test_demanded_gap_is_safe_but_not_absurd(name, longest):
    """From standstill it must want a few seconds, and not much more than people do."""
    route, give_way, _ = zones(roads.load(name))
    judge = GapJudge(route, 13.9)
    waiting_at = give_way[0].ours[0] - 1.0 - LENGTH / 2
    table = judge.timetable(waiting_at, 0.0)
    zone = next(zone for zone in give_way if zone.route.name == "west-east")
    speed = 6.0 if name == "roundabout" else 12.0
    enough = [seconds for seconds in np.arange(0.5, 15.0, 0.1) if judge.is_clear(
        zone, zone.theirs[0] - LENGTH / 2 - speed * seconds, speed, table, moving=False)]
    assert 3.5 < enough[0] < longest
    assert np.allclose(np.diff(enough), 0.1)  # any longer gap is fine as well


def test_a_car_that_has_passed_is_no_reason_to_wait():
    route, give_way, _ = zones(CROSSING)
    judge, zone = GapJudge(route, 13.9), give_way[0]
    table = judge.timetable(zone.ours[0] - 5.0, 0.0)
    assert judge.is_clear(zone, zone.theirs[1] + LENGTH, 10.0, table, moving=False)
    assert not judge.is_clear(zone, zone.theirs[0], 0.0, table, moving=False)  # it stands there


def decide_at_the_line(scenario, vehicles, name="careful", steps=20):
    """What the driver wants after standing at the junction for a second."""
    route, give_way, priority = zones(scenario)
    driver = DRIVERS[name](route, give_way, priority, scenario.speed_limit,
                           scenario.building_shapes())
    x, y, heading = route.at(give_way[0].ours[0] - JunctionDriver.STOP_MARGIN - LENGTH / 2)
    for _ in range(steps):
        decision = driver.decide(x, y, heading, 0.0, vehicles)
    return decision


def test_driver_goes_when_the_road_is_free_and_waits_when_not():
    west = CROSSING.route("west", "east")
    assert decide_at_the_line(CROSSING, []).command.acceleration > 0
    soon = decide_at_the_line(CROSSING, [vehicle(west, APPROACH - 40.0, 12.0)])
    assert soon.reason == "waiting for a gap" and soon.chosen_speed == 0
    much_later = decide_at_the_line(CROSSING, [vehicle(west, APPROACH - 120.0, 12.0)])
    assert much_later.command.acceleration > 0


def test_one_glance_is_not_enough():
    assert decide_at_the_line(CROSSING, [], steps=1).chosen_speed == 0
    assert decide_at_the_line(CROSSING, [], steps=20).chosen_speed > 0


def test_nobody_in_sight_is_not_enough_when_buildings_block_the_view():
    """It creeps forwards to see more. Only a car in sight makes it stand still."""
    blind = roads.load("blind_crossing")
    assert decide_at_the_line(replace(blind, buildings=None), []).chosen_speed > 5.0
    decision = decide_at_the_line(blind, [])
    assert decision.reason == "looking round the corner" and 0 < decision.chosen_speed <= 1.0
    coming = vehicle(blind.route("west", "east"), APPROACH - 40.0, 12.0)
    assert decide_at_the_line(blind, [coming]).chosen_speed == 0


@pytest.mark.parametrize("name", roads.names())
def test_can_see_enough_from_where_it_waits(name):
    """Otherwise it would wait there for ever, even on an empty road."""
    scenario = roads.load(name)
    route, give_way, priority = zones(scenario)
    buildings = scenario.building_shapes()
    driver = JunctionDriver(route, give_way, priority, scenario.speed_limit, buildings)
    margin = driver.PEEK_MARGIN if buildings else driver.STOP_MARGIN
    for off in (-0.3, 0.3):  # our position is not known exactly
        progress = min(zone.ours[0] for zone in give_way) - margin - LENGTH / 2 + off
        eye, table = route.at(progress)[:2], driver.judge.timetable(progress, 0.0)
        assert all(driver._is_seen(zone, table, eye, []) for zone in give_way)


def test_does_not_insist_on_priority_in_the_roundabout():
    route, give_way, priority = zones(ROUNDABOUT)
    entering = next(zone for zone in priority if zone.route.name == "east-west")
    x, y, heading = route.at(entering.ours[0] - LENGTH / 2 - 9.0)

    def drive_on(speed):
        driver = JunctionDriver(route, give_way, priority, 13.9, ())
        driver.going = True
        other = vehicle(entering.route, entering.route.line - 8.0, speed)
        return driver.decide(x, y, heading, 6.0, [other]).chosen_speed

    assert drive_on(2.0) > 4.0  # it can easily stop, so we go first as the rules say
    assert drive_on(12.0) < 7.0 and drive_on(12.0) < drive_on(2.0)  # it cannot: let it go


# --- The other cars ---------------------------------------------------------------------

@pytest.mark.parametrize("name", ["crossing", "left_across", "roundabout"])
def test_other_cars_never_hit_each_other(name):
    scenario = roads.load(name)
    for seed in range(3):
        traffic = Traffic(scenario, seed)
        for step in range(800):
            traffic.step(None, 0.0)
            if step % 4:
                continue
            bodies = [car.body for car in traffic.cars]
            same_road = [(a, b) for i, a in enumerate(bodies) for b in bodies[i + 1:]
                         if math.hypot(a.x - b.x, a.y - b.y) < 6.0]
            # On the crossing, streams from opposite sides pass each other in their own lanes.
            assert all(gap(a, b) > 0.1 for a, b in same_road)


def test_our_driving_does_not_change_who_arrives_when():
    alone, together = Traffic(ROUNDABOUT, 3), Traffic(ROUNDABOUT, 3)
    in_the_way = Rectangle(ROUNDABOUT.route("west", "east").at(150.0)[0], -LANE / 2, 0.0,
                           LENGTH, WIDTH)
    assert [a[0] for a in alone.arrivals] == [a[0] for a in together.arrivals]
    worst = 0.0
    for _ in range(300):
        alone.step(None, 0.0)
        together.step(in_the_way, 0.0)
        worst = max(worst, together.braking_caused)
        assert all(gap(car.body, in_the_way) > 0 for car in together.cars)
    assert [a[0] for a in alone.arrivals] == [a[0] for a in together.arrivals]
    assert worst > 1.0  # they had to brake for the car standing in their lane


# --- Scoring ----------------------------------------------------------------------------

def test_time_apart_is_measured_at_the_crossing_point():
    ours, theirs = CROSSING.route("south", "north"), CROSSING.route("west", "east")
    (zone,) = conflicts(ours, theirs)

    def track(route_zone, enters_at, speed=10.0):
        start = route_zone[0] - LENGTH / 2
        return [(t, start + speed * (t - enters_at)) for t in np.arange(0.0, 20.0, STEP)]

    our_track = track(zone.ours, 5.0)
    we_leave = 5.0 + (zone.ours[1] - zone.ours[0] + LENGTH) / 10.0
    log = {1: (theirs, track(zone.theirs, we_leave + 1.5))}
    assert _time_apart(ours, our_track, log) == pytest.approx(1.5, abs=2 * STEP)
    assert _time_apart(ours, our_track, {}) is None


def test_scoring_checks_every_limit():
    row = {"time": 0.0, "speed": 5.0, "path_error": 0.1, "braking_caused": 0.0,
           "lateral_acceleration": 0.0, "acceleration": 0.0, "clearance": 4.0}
    rows = [row, row | {"time": STEP}]
    metrics, checks = evaluate(rows, "completed", 2.0)
    assert all(checks.values()) and metrics["min_clearance_m"] == 4.0
    for change, check in (({"path_error": 0.9}, "max_path_error_m"),
                          ({"braking_caused": 4.0}, "braking_caused_mps2"),
                          ({"acceleration": -6.0}, "max_braking_mps2"),
                          ({"lateral_acceleration": -4.0}, "max_lateral_acceleration_mps2"),
                          ({"clearance": 0.5}, "min_clearance_m")):
        _, checks = evaluate([row, rows[1] | change], "completed", None)
        assert [name for name, ok in checks.items() if not ok] == [check]
    assert not evaluate(rows, "time limit", None)[1]["completed"]
    assert not evaluate(rows, "completed", 0.4)[1]["min_time_apart_s"]


# --- Complete drives (tuning seeds only) ------------------------------------------------

@pytest.fixture(scope="module")
def results():
    cases = [(roads.load(name), seed, "careful", "normal")
             for name in roads.names() for seed in (0, 3)]
    # These went wrong at some point during development.
    cases += [(roads.load("left_turn"), 4, "careful", sensors) for sensors in ("normal", "poor")]
    cases += [(roads.load("left_across"), 3, "careful", "poor"),
              (roads.load("roundabout"), 10, "careful", "poor"),
              (roads.load("roundabout_left"), 2, "careful", "poor")]
    cases += [(roads.load("left_across"), seed, "reckless", "ideal") for seed in range(5)]
    cases += [(CROSSING, 1, driver, "ideal") for driver in ("careful", "timid")]
    cases += [(ROUNDABOUT, 0, "careful", "normal")]  # the first one again
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        return list(pool.map(drive_through_case, cases))


def select(results, driver, *sensors):
    return [r for r in results if r["driver"] == driver and r["sensors"] in sensors]


def test_drives_through_every_junction_within_the_limits(results):
    drives = [r for r in select(results, "careful", "normal") if r["seed"] in (0, 3)]
    assert len({r["scenario"] for r in drives}) == 7
    assert [(r["scenario"], r["failed_checks"]) for r in drives if not r["passed"]] == []


def test_earlier_near_misses_stay_fixed(results):
    drives = [r for r in select(results, "careful", "normal", "poor") if r["seed"] in (2, 4, 10)
              or r["sensors"] == "poor"]
    assert len(drives) == 5
    for r in drives:
        assert r["outcome"] != "collision"
        assert r["min_clearance_m"] > 0.6 and r.get("min_time_apart_s", 9.0) >= 1.0


def test_never_giving_way_ends_badly(results):
    drives = select(results, "reckless", "ideal")
    assert any(r["outcome"] == "collision" for r in drives)
    assert sum(r["passed"] for r in drives) < len(drives)


def test_careful_waits_less_than_timid(results):
    careful, timid = (r for r in results if r["scenario"] == "crossing" and r["seed"] == 1)
    assert careful["driver"] == "careful" and careful["passed"]
    assert careful["waiting_s"] < timid["waiting_s"]


def test_same_seed_drives_exactly_the_same_way(results):
    first, again = (r for r in results if r["scenario"] == "roundabout" and r["seed"] == 0)
    assert {**first, "loop_ms_p95": 0} == {**again, "loop_ms_p95": 0}


# --- Commands and window ----------------------------------------------------------------

def test_command_line(tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    monkeypatch.setattr(cli, "RESULTS", results)

    def call(*arguments):
        monkeypatch.setattr("sys.argv", ["apex", *arguments])
        code = cli.main()
        return code, capsys.readouterr()

    code, printed = call("junction", "right_turn", "--sensors", "ideal")
    assert code == 0 and "=== RESULT: PASS ===" in printed.out
    folder = results / "junction_right_turn_careful_ideal_seed0"
    assert (folder / "plot.png").stat().st_size > 10_000
    assert (folder / "run.json").is_file() and (folder / "telemetry.csv").is_file()

    code, printed = call("evaluate-junctions", "left_across", "--seeds", "2", "--first-seed", "2",
                         "--driver", "reckless", "--workers", "1")
    assert code == 1 and "watch it: python -m apex junction left_across --seed" in printed.out
    with (results / "junctions_reckless_normal.csv").open(encoding="utf-8") as file:
        assert [row["seed"] for row in csv.DictReader(file)] == ["2", "3"]

    code, printed = call("junction", "motorway")
    assert code == 2 and "Available: blind_crossing" in printed.err
    assert "roundabout_left" in call("list")[1].out


def test_window_draws_our_car_and_can_be_closed(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    window = JunctionWindow(roads.load("blind_crossing"))
    window.clock = SimpleNamespace(tick=lambda rate: None)
    shown = []

    def show(row, others, vehicles, original=window.show):
        original(row, others, vehicles)
        shown.append(row["time"])
        if len(shown) == 200:
            pixel = window.pixel(row["x"] - 0.4 * math.cos(row["heading"]),
                                 row["y"] - 0.4 * math.sin(row["heading"]))
            assert window.screen.get_at([round(v) for v in pixel])[:3] == OURS
            pygame.event.post(pygame.event.Event(pygame.QUIT))

    window.show = show
    try:
        with pytest.raises(WindowClosed):
            drive_through(roads.load("blind_crossing"), 0, "careful", "ideal", window)
    finally:
        window.close()
    assert len(shown) == 200


def test_mistakes_in_a_scenario_are_reported():
    data = roads.load("crossing").to_dict()
    with pytest.raises(ValueError, match="layout"):
        roads.JunctionScenario(**data | {"layout": "bridge"})
    with pytest.raises(ValueError, match="unknown direction"):
        roads.JunctionScenario(**data | {"to": "up", "streams": ()})
    with pytest.raises(ValueError, match="come from"):
        roads.JunctionScenario(**data | {"to": "south", "streams": ()})
