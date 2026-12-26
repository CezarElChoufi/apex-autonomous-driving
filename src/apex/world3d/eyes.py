"""Lets our car see with its own camera instead of simulated sensors.

Everything in front of the car comes from the camera picture and our network. Cars beside
and behind us are outside the picture; they still come from the simulated sensors, like the
corner radars of a real car.
"""

from __future__ import annotations

import math

import cv2

from apex.carfinder import CarFinder, FoundCar, annotate
from apex.interfaces import Observation, VehicleState
from apex.sensors import Detection, SensorQuality, SensorSuite
from apex.world3d.backend import Window3D
from apex.world3d.camera import CameraSimulator

IN_PICTURE = math.radians(42)  # to either side; slightly less than the camera's view

# The network states how wrong its distance may be. On roads it does not know it is too sure
# of itself, so its doubt is increased by this factor.
MORE_DOUBT = 1.5
LEAST_ERROR = 0.4  # m
ANGLE_ERROR = 0.008  # rad, about two pixels
NO_IDEA = 12.0  # m/s; one picture says nothing about how fast a car moves


class CameraSuite(SensorSuite):
    # The errors of a camera change slowly: a car seems 2% too near for a whole second. If the
    # tracker believed every change at once, it would see cars brake that do not. It also
    # needs a few more pictures before it believes in a new car. Set on roads 3100-3199.
    TRACKING = {"jerk": 10.0, "confirm_after": 5}

    def __init__(self, quality: SensorQuality, seed: int, simulator: CameraSimulator,
                 finder: CarFinder):
        super().__init__(quality, seed)
        self.simulator, self.finder = simulator, finder
        self.found: list[FoundCar] = []  # in the latest picture

    def _detect(self, truth: Observation, state: VehicleState) -> tuple[Detection, ...]:
        around = [reading for reading in super()._detect(truth, state)
                  if abs(math.remainder(reading.angle, 2 * math.pi)) > IN_PICTURE]
        self.found = self.finder.find(self.simulator.picture())
        return (*around, *(as_reading(car) for car in self.found))


def as_reading(car: FoundCar) -> Detection:
    distance = math.hypot(car.x, car.y)
    error = max(LEAST_ERROR, MORE_DOUBT * car.doubt * distance)
    return Detection(distance, math.atan2(car.y, car.x), 0.0, error, ANGLE_ERROR, NO_IDEA)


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
