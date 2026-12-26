"""The controllers, tested alone and without a simulator where possible."""

import math

import numpy as np
import pytest

from apex.driver import (BaselineDriver, PurePursuitSteering, SpeedController,
                         bend_speed_limit)
from apex.interfaces import STEP, Lane, Observation

WHEELBASE = 5.0


def arc(radius, side=1, start=0.0):
    """Lane points that run straight for `start` metres and then follow an arc."""
    points = []
    for distance in range(0, 121, 2):
        along = max(0.0, distance - start) / radius
        points.append((min(distance, start) + radius * math.sin(along),
                       side * radius * (1 - math.cos(along))))
    return np.array(points)


def straight(offset=0.0):
    return np.array([(float(d), offset) for d in range(0, 121, 2)])


def steer(path, speed=15.0):
    return PurePursuitSteering(WHEELBASE).steer(path, speed)


def test_no_steering_when_centred_on_a_straight_road():
    assert steer(straight()) == pytest.approx(0.0)


def test_steers_towards_the_lane_centre():
    assert steer(straight(offset=0.5)) > 0  # centre is to the left, so turn left
    assert steer(straight(offset=-0.5)) < 0


@pytest.mark.parametrize("side", [1, -1])
def test_steering_in_a_steady_bend_matches_the_exact_geometry(side):
    # In a steady bend the rear axle, not the car's centre, points along the lane.
    assert steer(arc(80.0, side) - [WHEELBASE / 2, 0.0]) == pytest.approx(side * math.atan(WHEELBASE / 80.0), rel=0.01)


@pytest.mark.parametrize("speed", [0.0, 5.0, 40.0, 300.0])
def test_steering_is_finite_at_any_speed(speed):
    assert math.isfinite(steer(arc(80.0), speed))


def test_speed_commands_respect_comfort_limits():
    assert SpeedController().accelerate(0.0, 50.0) == SpeedController.MAX_ACCELERATION
    assert SpeedController().accelerate(50.0, 0.0) == -SpeedController.MAX_BRAKING


def hold_speed_on_a_hill(controller, seconds=60.0, slope_deceleration=0.6):
    speed = 20.0
    for _ in range(int(seconds / STEP)):
        speed += (controller.accelerate(speed, 20.0) - slope_deceleration) * STEP
    return speed


def test_integral_term_removes_the_speed_loss_on_a_hill(monkeypatch):
    assert hold_speed_on_a_hill(SpeedController()) == pytest.approx(20.0, abs=0.01)
    monkeypatch.setattr(SpeedController, "INTEGRAL", 0.0)
    # P alone settles where 1.2 * error equals the 0.6 m/s^2 slope: 0.5 m/s too slow.
    assert hold_speed_on_a_hill(SpeedController()) == pytest.approx(19.5, abs=0.01)


def test_long_acceleration_does_not_wind_up():
    controller, speed, fastest = SpeedController(), 0.0, 0.0
    for _ in range(2000):
        speed += controller.accelerate(speed, 25.0) * STEP
        fastest = max(fastest, speed)
    assert fastest < 25.3


def test_bend_speed_follows_the_cornering_formula():
    assert bend_speed_limit(arc(50.0), 2.5, 1.5) == pytest.approx(math.sqrt(2.5 * 50.0), rel=0.02)
    assert bend_speed_limit(straight(), 2.5, 1.5) > 100


def test_a_distant_bend_allows_more_speed_than_a_near_one():
    near, far = (bend_speed_limit(arc(50.0, start=s), 2.5, 1.5) for s in (20.0, 80.0))
    assert math.sqrt(2.5 * 50.0) < near < far


def test_driver_explains_why_it_slows_down():
    driver = BaselineDriver(WHEELBASE)
    assert driver.decide(Observation(22.0, 22.0, (Lane(straight()),), 0)).reason == "cruising"
    decision = driver.decide(Observation(22.0, 22.0, (Lane(arc(50.0, start=20.0)),), 0))
    assert decision.reason == "slowing for bend"
    assert decision.command.acceleration < 0
