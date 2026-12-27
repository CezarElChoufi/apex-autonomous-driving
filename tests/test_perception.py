"""The virtual sensors, the tracker and the lane map."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from apex.driver import bend_speed_limit
from apex.evaluation import PerceptionScore
from apex.interfaces import STEP, Command, DetectedVehicle, Lane
from apex.perception import LaneMap, Odometry, Perception, Surroundings, Tracker
from apex.scenario import load_scenario
from apex.sensors import SENSORS, Detection, OwnMotion, SensorSuite, visible
from apex.simulator import HighwaySimulator

NORMAL = SENSORS["normal"]
FLAWLESS = replace(
    NORMAL, distance_error=1e-3, angle_error=1e-5, closing_error=1e-3, reflection_drift=0.0,
    missed_near=0.0, missed_far=0.0, false_alarms=0.0, lane_offset_error=0.0,
    lane_offset_drift=0.0, lane_heading_error=0.0, lane_curvature_error=0.0,
    lane_loss_rate=0.0, speed_error=1e-3, acceleration_error=1e-3,
    yaw_rate_error=1e-5)


def vehicle(id, x, y, speed=20.0):
    return DetectedVehicle(id, x, y, speed, 0.0, 0.0)


# Sensors

def drive_with_sensors(quality, steps=200, seed=0, name="highway"):
    """Coast through a scenario and return the truth and the sensor frames for each step."""
    simulator, suite = HighwaySimulator(), SensorSuite(quality, seed)
    truth = simulator.reset(load_scenario(name), 0)
    history = []
    for _ in range(steps):
        history.append((truth, simulator.state, *suite.measure(truth, simulator.state)))
        truth = simulator.step(Command(0.3, 0.0))
    return history


def test_readings_arrive_late():
    assert [frame.number for _, _, frame, _ in drive_with_sensors(NORMAL, 6)] == [0, 0, 0, 1, 2, 3]


def test_sensor_noise_repeats_for_the_same_seed_only():
    first, again, other = ([frame.detections for _, _, frame, _ in drive_with_sensors(
        NORMAL, 20, seed)] for seed in (1, 1, 2))
    assert first == again != other


def test_lane_markings_are_sometimes_lost_but_never_in_the_first_frame():
    often = replace(NORMAL, lane_loss_rate=5.0)
    frames = [frame for _, _, frame, _ in drive_with_sensors(often)]
    assert frames[0].lanes is not None
    assert any(frame.lanes is None for frame in frames)


def test_a_car_hidden_behind_another_is_not_visible():
    near, hidden, beside = vehicle(1, 20.0, 0.0), vehicle(2, 50.0, 0.3), vehicle(3, 50.0, 8.0)
    assert [car.id for car in visible((hidden, beside, near))] == [1, 3]


# Tracking

STILL = (np.zeros(2), 0.0, np.zeros(2))  # position, heading and velocity of our car


def echo(x, y, vx=0.0, vy=0.0, quality=NORMAL):
    distance = math.hypot(x, y)
    return Detection(distance, math.atan2(y, x), (x * vx + y * vy) / distance,
                     quality.distance_error, quality.angle_error, quality.closing_error)


def test_tracker_learns_speed_and_braking():
    tracker, x, speed = Tracker(NORMAL.reflection_drift), 30.0, 20.0
    for _ in range(60):
        tracker.update((echo(x, 3.0, speed),), *STILL)
        x += speed * STEP
        speed -= 4.0 * STEP
    _, state, _ = tracker.predicted(0.0)
    assert state[0, 2] == pytest.approx(speed, abs=0.5)
    assert state[0, 4] == pytest.approx(-4.0, abs=0.7)


def test_tracker_keeps_the_same_identity_through_missed_readings():
    tracker, seen = Tracker(NORMAL.reflection_drift), []
    for i in range(80):
        detections = () if 30 <= i < 40 else (echo(30.0 + i, 0.0, 20.0),)
        tracker.update(detections, *STILL)
        ids, state, _ = tracker.predicted(0.0)
        if i >= 10:
            seen.append((*ids, round(state[0, 0] - 30.0 - i, 1)))
    assert {entry[0] for entry in seen} == {1}
    assert max(abs(error) for _, error in seen) < 0.5


def test_unsure_readings_keep_a_known_car_but_never_reveal_a_new_one():
    tracker = Tracker(NORMAL.reflection_drift)
    for step in range(60):
        readings = (echo(20.0, 0.0), replace(echo(40.0, 4.0), sure=False))
        if step >= 10:
            readings = tuple(replace(reading, sure=False) for reading in readings)
        tracker.update(readings, np.zeros(2), 0.0, np.zeros(2))
    ids, state, _ = tracker.predicted(0.0)
    assert len(ids) == 1 and abs(state[0, 0] - 20.0) < 1.0


@pytest.mark.parametrize(("swerve", "faint", "lost"), (
    (3.0, False, True), (3.0, True, True), (30.0, False, True), (30.0, True, False)))
def test_the_car_of_the_first_camera_crash_is_not_lost(swerve, faint, lost):
    """Four seconds recorded on that road (ramps, 304).

    A car swerves right in front of us and stops the movement there. The network, trained at
    that time without such pictures, is unsure about it for two seconds.
    """
    steps = json.loads((Path(__file__).parent / "recorded" / "ramps_304.json").read_text())
    around = Surroundings(2.6, Tracker(NORMAL.reflection_drift, jerk=10.0, jerk_across=swerve,
                                       confirm_after=5))
    unknown = 0
    for i, step in enumerate(steps):
        around.move(OwnMotion(*step["own"]))
        around.measure(tuple(
            Detection(math.hypot(x, y), math.atan2(y, x), 0.0,
                      max(0.4, 1.5 * doubt * math.hypot(x, y)), 0.008, 12.0, sure=score >= 0.5)
            for x, y, doubt, score in step["answers"] if faint or score >= 0.5))
        x, y = step["car"]
        unknown += i > 10 and all(
            math.hypot(car.x - x, car.y - y) > 3.0 for car in around.vehicles())
    assert (unknown > 20) == lost and (lost or unknown == 0), f"lost for {unknown * STEP:.2f} s"


def test_single_false_alarms_are_not_believed():
    tracker, random = Tracker(NORMAL.reflection_drift), np.random.default_rng(0)
    for _ in range(200):
        alarm = echo(random.uniform(10, 140), random.uniform(-12, 12), random.uniform(-15, 15))
        tracker.update((alarm,) if random.random() < 0.1 else (), *STILL)
        assert not len(tracker.predicted(0.0)[0])


def test_two_cars_side_by_side_stay_two_cars():
    tracker = Tracker(NORMAL.reflection_drift)
    for i in range(40):
        tracker.update((echo(20.0 + i, 2.0, 20.0), echo(20.0 + i, -2.0, 20.0)), *STILL)
    ids, state, _ = tracker.predicted(0.0)
    assert len(ids) == 2
    assert sorted(state[:, 1]) == pytest.approx([-2.0, 2.0], abs=0.1)


def test_tracker_is_less_sure_with_worse_sensors():
    uncertainty = []
    for quality in (NORMAL, SENSORS["poor"]):
        tracker = Tracker(quality.reflection_drift)
        for i in range(40):
            tracker.update((echo(30.0 + i, 0.0, 20.0, quality=quality),), *STILL)
        uncertainty.append(tracker.predicted(0.0)[2][0, 1, 1])
    assert uncertainty[1] > uncertainty[0]


def test_odometry_drives_a_full_circle_back_to_the_start():
    odometry, seconds = Odometry(wheelbase=5.0), 20.0
    motion = OwnMotion(speed=10.0, acceleration=0.0, yaw_rate=2 * math.pi / seconds)
    for _ in range(round(seconds / STEP) + 1):
        odometry.update(motion)
    assert np.linalg.norm(odometry.position) < 0.1


@pytest.mark.parametrize("name", ["highway", "curves"])
def test_flawless_readings_give_a_nearly_exact_picture(name):
    """Catches mistakes in delays, axes and turning, which noise would otherwise hide."""
    perception = Perception(FLAWLESS, HighwaySimulator.wheelbase)
    for i, (truth, _, frame, motion) in enumerate(drive_with_sensors(FLAWLESS, 150, name=name)):
        seen = perception.update(frame, motion, truth.target_speed)
        if i < 20:
            continue
        assert seen.speed == pytest.approx(truth.speed, abs=0.02)
        for car in seen.vehicles:
            if not -90.0 < car.x < 140.0:
                continue  # leaving the sensors' range, where the truth is cut off first
            real = min(truth.vehicles, key=lambda v: math.hypot(v.x - car.x, v.y - car.y))
            assert math.hypot(real.x - car.x, real.y - car.y) < 0.05
        beside = seen.lanes[seen.lane_index].points
        exact = truth.lanes[truth.lane_index].points
        assert np.min(np.hypot(*beside.T)) == pytest.approx(np.min(np.hypot(*exact.T)), abs=0.05)


# Lanes

def noisy_lane(random, start):
    """A straight lane, seen with a small sideways, heading and curvature error."""
    x = np.arange(-100.0, 151.0, 2.0) + start
    ahead = x - start
    error = (random.normal(0, 0.12) + random.normal(0, 0.007) * ahead
             + random.normal(0, 1e-4) * ahead**2 / 2)
    return Lane(np.column_stack([ahead, error]))


def test_lane_map_averages_noise_without_inventing_bends():
    lane_map, random = LaneMap(), np.random.default_rng(0)
    near_errors = []
    for step in range(200):
        position = np.array([step * 1.0, 0.0])
        lane_map.update((noisy_lane(random, position[0]),), position, 0.0)
        line = lane_map.lines[0]
        near_errors.append(line[np.argmin(np.abs(line[:, 0] - position[0])), 1])
        ahead = line[line[:, 0] >= position[0]] - position
        assert bend_speed_limit(ahead, 2.5, 1.5) > 25.0
    assert np.std(near_errors[20:]) < 0.06


# The score itself

def test_perception_score_counts_misses_and_phantoms():
    score = PerceptionScore()
    truth = (vehicle(1, 20.0, 0.0), vehicle(2, 40.0, 0.0))
    seen = (vehicle(7, 20.5, 0.0, 21.0), vehicle(8, 70.0, 0.0))
    for _ in range(score.WARM_UP + 10):
        score.add(truth, list(truth), seen)
    assert score.metrics() == {"cars_seen": 0.5, "real_cars": 0.5,
                               "position_error_m": pytest.approx(0.5),
                               "speed_error_mps": pytest.approx(1.0)}
