"""The other cars, and our driver's picture of them."""

import math

import numpy as np
import pytest

from apex.interfaces import STEP, DetectedVehicle, Lane, Observation
from apex.road import RoadPath
from apex.scenario import RoadSegment
from apex.traffic import TrafficCar
from apex.world import WorldModel

STRAIGHT = (RoadSegment(length=2000.0, lanes=2),)


def make_car(progress=0.0, speed=20.0, lane=0, events=(), segments=STRAIGHT):
    path = RoadPath(segments)
    events = [{"speed": None, "rate": 2.0, "lane": None, "duration": 3.0} | e for e in events]
    return TrafficCar(path.build_road(), path, 1, lane, progress, speed, events)


def drive(cars, seconds):
    """Move cars that follow each other in list order, first one in front."""
    smallest_gap = math.inf
    for i in range(round(seconds / STEP)):
        for front, car in zip([None, *cars], cars):
            gap = front.progress - car.progress - 5.0 if front else math.inf
            car.plan(i * STEP, gap, front.speed if front else 0.0,
                     front.acceleration if front else 0.0)
            smallest_gap = min(smallest_gap, gap)
        for car in cars:
            car.step(STEP)
    return smallest_gap


def test_scripted_braking_uses_the_given_rate():
    car = make_car(events=[{"time": 1.0, "speed": 0.0, "rate": 5.0}])
    drive([car], 3.0)
    assert car.speed == pytest.approx(10.0, abs=0.3)
    drive([car], 5.0)
    assert car.speed == 0.0


def test_scripted_lane_change_ends_in_the_new_lane():
    car = make_car(lane=0, events=[{"time": 0.0, "lane": 1}])
    drive([car], 4.0)
    assert car.right == pytest.approx(4.0)
    assert car.heading == pytest.approx(0.0)


def test_traffic_stays_in_its_lane_in_a_bend():
    bend = (RoadSegment(length=200.0, radius=100.0, turn="right", lanes=2),)
    car = make_car(lane=1, segments=bend)
    for _ in range(100):
        drive([car], STEP)
        # The right-hand lane of a right bend has a 4 m smaller radius.
        assert np.linalg.norm(car.position - car.path.centres[0].center) == pytest.approx(96.0)
    assert car.progress == pytest.approx(100.0 * 100 / 96, rel=0.01)


@pytest.mark.parametrize("rate", [2.0, 5.0, 8.0])
def test_traffic_does_not_hit_a_braking_car(rate):
    front = make_car(progress=30.0, events=[{"time": 1.0, "speed": 0.0, "rate": rate}])
    assert drive([front, make_car()], 20.0) > 0.5


def test_traffic_reacts_gently_when_somebody_moves_in_ahead():
    car = make_car(speed=25.0)
    car.plan(0.0, gap=35.0, leader_speed=20.0, leader_acceleration=0.0)
    assert car.acceleration == pytest.approx(-2.0)


# The world model

def lanes(count=2, radius=None):
    """Lane centre lines seen from a car in the leftmost lane."""
    distance = np.arange(-100.0, 151.0, 2.0)
    result = []
    for lane in range(count):
        if radius is None:
            points = np.column_stack([distance, np.full_like(distance, -4.0 * lane)])
        else:  # left bend
            angle, r = distance / radius, radius + 4.0 * lane
            points = np.column_stack([r * np.sin(angle), radius - r * np.cos(angle)])
        result.append(Lane(points))
    return tuple(result)


def see(world, *vehicles, lane_lines=None):
    return world.update(Observation(20.0, 25.0, lane_lines or lanes(), 0, tuple(vehicles)))


def test_vehicles_are_sorted_into_lanes_with_bumper_gaps():
    left, right = see(WorldModel(), DetectedVehicle(1, 40.0, 0.0, 15.0),
                      DetectedVehicle(2, 60.0, 0.0, 15.0), DetectedVehicle(3, -30.0, -4.0, 25.0))
    assert (left.lead.id, left.lead.gap, left.follower) == (1, pytest.approx(35.0), None)
    assert (right.lead, right.follower.id, right.follower.gap) == (None, 3, pytest.approx(25.0))
    assert left.occupied_by_us and not right.occupied_by_us


def test_car_alongside_has_a_negative_gap():
    assert see(WorldModel(), DetectedVehicle(1, 2.0, -4.0, 20.0))[1].lead.gap < 0


def test_lane_assignment_works_in_a_bend():
    # 60 m along the right-hand lane of a left bend: far to the left in the car's view.
    angle = 60.0 / 100.0
    vehicle = DetectedVehicle(1, 104.0 * math.sin(angle), 100.0 - 104.0 * math.cos(angle), 20.0)
    assert vehicle.y > 10.0
    left, right = see(WorldModel(), vehicle, lane_lines=lanes(radius=100.0))
    assert left.lead is None
    assert right.lead.gap == pytest.approx(60.0 * 1.04 - 5.0, abs=0.5)


def test_car_drifting_towards_our_lane_is_noticed_before_it_crosses():
    world = WorldModel()
    see(world, DetectedVehicle(1, 30.0, -4.0, 20.0))
    left, _ = see(world, DetectedVehicle(1, 30.0, -3.9, 20.0))  # 2 m/s sideways
    assert left.lead is not None
    still = WorldModel()
    see(still, DetectedVehicle(1, 30.0, -3.9, 20.0))
    assert see(still, DetectedVehicle(1, 30.0, -3.9, 20.0))[0].lead is None


def test_braking_of_other_cars_is_estimated():
    world = WorldModel()
    for i in range(40):
        left, _ = see(world, DetectedVehicle(1, 40.0, 0.0, 20.0 - 4.0 * STEP * i))
    assert left.lead.acceleration == pytest.approx(-4.0, abs=0.1)
