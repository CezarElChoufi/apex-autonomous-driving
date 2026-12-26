"""The road, the actuators and the axis conventions."""

import math

import numpy as np
import pytest

from apex.interfaces import STEP, Command
from apex.scenario import RoadSegment, Scenario, load_scenario, scenario_names
from apex.simulator import Actuators, HighwaySimulator, RoadPath


def make_scenario(*road, speed=10.0, target=10.0, time_limit=60.0):
    return Scenario.from_dict({
        "name": "test", "description": "", "target_speed": target, "time_limit": time_limit,
        "start": {"speed": [speed, speed]}, "road": list(road),
    })


@pytest.mark.parametrize("name", scenario_names())
def test_road_segments_join_smoothly(name):
    path = RoadPath(load_scenario(name).road)
    for joint in path.starts[1:]:
        before, after = path.position(joint - 1e-6), path.position(joint + 1e-6)
        assert np.linalg.norm(after - before) < 1e-4
        assert math.isclose(math.cos(path.heading(joint - 1e-6) - path.heading(joint + 1e-6)),
                            1.0, abs_tol=1e-6)


def test_locate_recovers_distance_and_offset_on_every_segment():
    path = RoadPath(load_scenario("curves").road)
    for progress in np.arange(1.0, path.length, 7.0):
        i = path.index_at(progress)
        position = path.lanes[i].position(progress - path.starts[i], 0.5)
        assert path.locate(position, near=max(0.0, progress - 2.0)) == pytest.approx(
            (progress, 0.5), abs=1e-6)


@pytest.mark.parametrize("turn, sign", [("left", 1), ("right", -1)])
def test_left_is_positive(turn, sign):
    simulator = HighwaySimulator()
    observation = simulator.reset(
        make_scenario({"length": 100.0, "radius": 50.0, "turn": turn}), seed=0)
    assert np.sign(observation.lane_ahead[5][1]) == sign
    for _ in range(20):
        simulator.step(Command(acceleration=0.0, steering=sign * 0.1))
    assert np.sign(simulator.state.heading) == sign
    assert np.sign(simulator.state.y) == sign
    assert np.sign(simulator.state.lateral_acceleration) == sign


def test_drifting_left_gives_a_positive_lateral_error():
    simulator = HighwaySimulator()
    simulator.reset(make_scenario({"length": 100.0}), seed=0)
    for _ in range(20):
        simulator.step(Command(acceleration=0.0, steering=0.02))
    assert simulator.state.lateral_error > 0


def test_steering_wheel_cannot_jump():
    actuators = Actuators()
    actuators.update(Command(acceleration=0.0, steering=1.0))
    assert actuators.steering == pytest.approx(Actuators.STEERING_RATE * STEP)


def test_full_braking_stops_the_car_without_reversing():
    simulator = HighwaySimulator()
    simulator.reset(make_scenario({"length": 200.0}), seed=0)
    for _ in range(100):
        simulator.step(Command(acceleration=-10.0, steering=0.0))
    assert simulator.state.speed == pytest.approx(0.0, abs=1e-9)


def test_invalid_command_is_rejected():
    simulator = HighwaySimulator()
    simulator.reset(make_scenario({"length": 100.0}), seed=0)
    with pytest.raises(ValueError, match="invalid command"):
        simulator.step(Command(acceleration=math.nan, steering=0.0))


@pytest.mark.parametrize("segment", [
    {"length": 0.0}, {"length": 10.0, "radius": 50.0},
    {"length": 10.0, "radius": 50.0, "turn": "up"},
    {"length": 400.0, "radius": 50.0, "turn": "left"},
])
def test_impossible_roads_are_rejected(segment):
    with pytest.raises(ValueError):
        RoadSegment(**segment)


def test_unknown_scenario_lists_the_real_ones():
    with pytest.raises(ValueError, match="straight"):
        load_scenario("moon")
