"""Lets our car see with its own camera instead of simulated sensors.

Every car that is wholly in the picture comes from the camera and our network. Cars beside and
behind us still come from the simulated sensors, like the corner radars of a real car. So do
cars that the edge of the picture cuts off: the network finds only half of those, and a car
next to our front bumper is one of them. Changing lanes without seeing it means a crash.
"""

from __future__ import annotations

import math

import cv2

from apex.carfinder import SURE, VIEW, CarFinder, FoundCar, annotate
from apex.interfaces import Observation, VehicleState
from apex.sensors import Detection, SensorQuality, SensorSuite
from apex.world3d.backend import Window3D
from apex.world3d.camera import CameraSimulator

EDGE = math.radians(VIEW / 2)  # of the picture, to either side
HALF_A_CAR = 2.4  # m
SAME_CAR = 3.0  # m; two readings closer than this are of one car, as lanes are 4 m apart

# The network states how wrong its distance may be. On roads it does not know it is too sure
# of itself, so its doubt is increased by this factor.
MORE_DOUBT = 1.5
LEAST_ERROR = 0.4  # m
ANGLE_ERROR = 0.008  # rad, about two pixels
FAINT = 0.15  # score from which an answer may confirm a car that we already know
NO_IDEA = 12.0  # m/s; one picture says nothing about how fast a car moves


class CameraSuite(SensorSuite):
    # The errors of a camera change slowly: a car seems 2% too near for a whole second. If the
    # tracker believed every change at once, it would see cars brake that do not. It also
    # needs a few more pictures before it believes in a new car. And in the 3D world, cars
    # swerve into a lane and stop there abruptly. A tracker that does not expect this lets
    # them glide on in its mind, and then refuses the right answers. Set on roads 3100-3199.
    TRACKING = {"jerk": 10.0, "jerk_across": 30.0, "confirm_after": 5}

    def __init__(self, quality: SensorQuality, seed: int, simulator: CameraSimulator,
                 finder: CarFinder):
        super().__init__(quality, seed)
        self.simulator, self.finder = simulator, finder
        self.found: list[FoundCar] = []  # in the latest picture

    def _detect(self, truth: Observation, state: VehicleState) -> tuple[Detection, ...]:
        around = [reading for reading in super()._detect(truth, state)
                  if not wholly_in_picture(reading)]
        answers = self.finder.find(self.simulator.picture())
        self.found = [car for car in answers if car.score >= SURE]
        ahead = [as_reading(car) for car in answers]
        return (*around, *(reading for reading in ahead
                           if all(_apart(reading, other) > SAME_CAR for other in around)))


def wholly_in_picture(reading: Detection) -> bool:
    turned = abs(math.remainder(reading.angle, 2 * math.pi))
    return turned + math.atan2(HALF_A_CAR, reading.distance) < EDGE


def _apart(one: Detection, other: Detection) -> float:
    """Distance between two readings, by the law of cosines."""
    return math.sqrt(max(0.0, one.distance**2 + other.distance**2 - 2 * one.distance
                         * other.distance * math.cos(one.angle - other.angle)))


def as_reading(car: FoundCar) -> Detection:
    distance = math.hypot(car.x, car.y)
    error = max(LEAST_ERROR, MORE_DOUBT * car.doubt * distance)
    return Detection(distance, math.atan2(car.y, car.x), 0.0, error, ANGLE_ERROR, NO_IDEA,
                     sure=car.score >= SURE)


class CameraWindow(Window3D):
    """The 3D window, and a second one with what the camera and our network see."""

    TITLE = "APEX Autonomous - what our car sees"

    def __init__(self, simulator: CameraSimulator, eyes: list[CameraSuite]):
        super().__init__(simulator)
        self.eyes = eyes

    def show(self, row: dict, traffic, seen) -> None:
        cv2.imshow(self.TITLE, annotate(self.simulator.picture(), self.eyes[-1].found))
        cv2.waitKey(1)
        super().show(row, traffic, seen)
