"""Lane decisions, distance keeping and the safety layer."""

import math

import numpy as np
import pytest

from apex.interfaces import STEP, DetectedVehicle, Lane, Observation
from apex.planner import (DistanceKeeper, GapFinder, LaneChange, SafetyLayer, TrafficDriver,
                          make_follower)
from apex.world import LaneView, Neighbour

WHEELBASE = 5.0


def observe(*vehicles, lane=1, speed=20.0, target=25.0, right_lane_ends=math.inf):
    """A straight two-lane road. Vehicles are given as (lane, distance ahead, speed)."""
    distance = np.arange(-100.0, 151.0, 2.0)
    lines = tuple(Lane(np.column_stack([distance, np.full_like(distance, 4.0 * (lane - i))]), end)
                  for i, end in enumerate((math.inf, right_lane_ends)))
    detected = tuple(DetectedVehicle(i, x, 4.0 * (lane - vehicle_lane), v, 0.0, 0.0)
                     for i, (vehicle_lane, x, v) in enumerate(vehicles))
    return Observation(speed, target, lines, lane, detected)


def decide(*vehicles, driver=None, **options):
    return (driver or awake_driver()).decide(observe(*vehicles, **options))


def awake_driver():
    """A driver that has already had time to look around."""
    driver = TrafficDriver(WHEELBASE)
    driver.since_change = 10.0
    return driver


def car(gap, speed, acceleration=0.0):
    """A car ahead, or behind if the gap is negative."""
    return Neighbour(1, gap + math.copysign(5.0, gap), abs(gap), speed, acceleration)


def test_lane_change_path_starts_and_ends_smoothly():
    change = LaneChange(start=1, goal=0, distance=80.0)
    position = change.lane_position(np.linspace(0.0, 80.0, 801))
    assert (position[0], position[400], position[-1]) == (1.0, pytest.approx(0.5), 0.0)
    slope = np.gradient(position, 0.1)
    assert abs(slope[0]) < 1e-4 and abs(slope[-1]) < 1e-4


def test_distance_keeper_is_content_at_the_wanted_gap():
    keeper = DistanceKeeper()
    assert keeper.acceleration(20.0, car(34.0, 20.0)) == pytest.approx(0.0)
    assert keeper.acceleration(20.0, car(20.0, 20.0)) < 0
    assert keeper.acceleration(20.0, car(60.0, 20.0)) > 0


def test_needed_braking_follows_the_stopping_formula():
    safety = SafetyLayer()
    room = 50.0 - safety.MARGIN - safety.REACTION_TIME * 10.0
    steady = car(50.0, 10.0)
    assert safety.needed_braking(20.0, steady) == pytest.approx(10.0**2 / (2 * room))
    braking = car(50.0, 10.0, -5.0)
    assert safety.needed_braking(20.0, braking) > safety.needed_braking(20.0, steady)
    assert safety.needed_braking(10.0, car(5.0, 20.0)) == 0.0


def test_safety_layer_keeps_falling_back_while_cars_overlap():
    safety = SafetyLayer()
    alongside = Neighbour(1, 4.0, -1.0, 20.0, 0.0)  # moving into us at the same speed
    assert safety.limit(20.0, [alongside]) == -safety.MAX_BRAKING
    assert safety.limit(16.0, [alongside]) is None  # already falling back


def lane_with(*cars):
    """A lane with cars given as (distance ahead of us, speed), front to back."""
    return LaneView(tuple(Neighbour(i, x, abs(x) - 5.0, v, 0.0)
                          for i, (x, v) in enumerate(cars)), math.inf, False)


def test_gap_finder_matches_the_speed_of_a_gap_beside_us():
    gap = lane_with((25.0, 20.0), (-25.0, 20.0))
    assert GapFinder().acceleration(20.0, 25.0, gap) == pytest.approx(0.0)
    assert GapFinder().acceleration(17.0, 25.0, gap) > 0
    assert GapFinder().acceleration(23.0, 25.0, gap) < 0


def test_gap_finder_skips_gaps_that_are_too_small():
    # No room between the first two cars, plenty behind the second.
    lane = lane_with((12.0, 20.0), (-8.0, 20.0), (-70.0, 20.0))
    assert GapFinder().acceleration(20.0, 20.0, lane) < 0
    assert GapFinder().acceleration(20.0, 20.0, lane_with()) >= 0


def test_safety_layer_brakes_for_a_stopped_car_even_in_the_middle_of_a_plan():
    driver = make_follower(WHEELBASE)
    assert decide((1, 100.0, 20.0), driver=driver).reason != "emergency brake"
    decision = decide((1, 40.0, 0.0), driver=driver)
    assert decision.reason == "emergency brake"
    assert decision.command.acceleration < -DistanceKeeper.MAX_BRAKING


def test_overtakes_a_slow_car_when_the_left_lane_is_free():
    decision = decide((1, 60.0, 12.0))
    assert decision.reason == "moving left"
    assert decision.command.steering > 0


def test_looks_around_before_the_first_lane_change():
    driver = TrafficDriver(WHEELBASE)
    assert decide((1, 60.0, 12.0), driver=driver).reason != "moving left"
    for _ in range(round(driver.PAUSE / STEP)):
        decision = decide((1, 60.0, 12.0), driver=driver)
    assert decision.reason == "moving left"


def test_does_not_overtake_for_a_tiny_gain():
    assert decide((1, 40.0, 24.0)).reason != "moving left"


@pytest.mark.parametrize("left_lane_car", [
    (0, 0.0, 20.0),  # beside us
    (0, -25.0, 24.0),  # close behind
    (0, -80.0, 38.0),  # further back, but approaching fast
    (0, 15.0, 15.0),  # just ahead and slower
])
def test_does_not_pull_out_into_danger(left_lane_car):
    assert decide((1, 60.0, 12.0), left_lane_car).reason != "moving left"


def test_returns_to_the_right_lane_only_when_it_is_clear():
    assert decide(lane=0, speed=25.0).reason == "moving right"
    assert decide((1, 100.0, 15.0), lane=0, speed=25.0).reason != "moving right"
    assert decide(lane=0, speed=25.0, right_lane_ends=300.0).reason != "moving right"


def test_gives_up_a_lane_change_when_somebody_appears_alongside():
    driver = awake_driver()
    for _ in range(round(1.0 / STEP)):
        assert decide((1, 60.0, 12.0), driver=driver).reason == "moving left"
    assert decide((1, 60.0, 12.0), (0, 0.0, 20.0), driver=driver).reason == "moving right"
    assert driver.lane == 1


def test_stops_before_the_lane_ends_if_there_is_no_gap():
    beside = [(0, x, 20.0) for x in (-24.0, -12.0, 0.0, 12.0, 24.0)]
    decision = decide(*beside, speed=20.0, right_lane_ends=60.0)
    assert decision.reason == "looking for a gap"
    assert decision.command.acceleration <= -2.0


def test_never_starts_a_change_it_cannot_finish_before_the_lane_ends():
    assert decide(speed=20.0, right_lane_ends=200.0).reason == "moving left"
    driver = awake_driver()
    decision = decide(driver=driver, speed=20.0, right_lane_ends=50.0)
    assert decision.reason == "looking for a gap" and decision.command.acceleration <= -2.0
    driver = awake_driver()
    decide(driver=driver, speed=20.0, right_lane_ends=75.0)
    assert driver.change.distance <= 65.0


def test_does_not_brake_for_the_car_it_is_about_to_clear():
    driver = awake_driver()
    assert decide((1, 60.0, 12.0), driver=driver).command.acceleration > 0
    assert decide((1, 60.0, 12.0), driver=make_follower(WHEELBASE)).command.acceleration < 0
