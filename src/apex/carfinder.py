"""Our own neural network: finds the cars in a camera picture and estimates their distance.

The network looks at the whole picture once and answers for every patch of 4 by 4 pixels:
is this the middle of a car, how far away is it, which way does it point, and how sure am I?
It runs with OpenCV, so using it needs no training software.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# The camera that the network was trained for.
WIDTH, HEIGHT = 512, 256  # pixels
VIEW = 90.0  # degrees from left to right
FOCAL = WIDTH / 2 / math.tan(math.radians(VIEW / 2))  # pixels
FORWARDS, UP = 0.6, 0.85  # m from the middle of our car to the camera

MODELS = Path(__file__).resolve().parents[2] / "models"
INCLUDED = MODELS / "cars.onnx"  # comes with the project
TRAINED_HERE = MODELS / "own.onnx"  # made by `python -m apex train-camera`, used if it exists

PATCH = 4  # pixels
SURE = 0.5  # score from which an answer counts
ANSWERS = 7  # per patch: car or not, exact place (2), distance, doubt, heading (2)
USUAL_DISTANCE = 30.0  # m; the network answers relative to this
SAME_CAR = 2.5  # m; two answers closer than this are about one car


@dataclass(frozen=True)
class FoundCar:
    x: float  # m ahead of the middle of our car
    y: float  # m to its left
    heading: float  # relative to ours
    doubt: float  # expected error of the distance, as a share of it
    score: float  # how sure the network is that there is a car, 0 to 1


def best_model() -> Path:
    return TRAINED_HERE if TRAINED_HERE.is_file() else INCLUDED


class CarFinder:
    def __init__(self, model: Path, least_score: float = SURE):
        self.network = cv2.dnn.readNet(str(model))
        self.least_score = least_score

    def find(self, picture: np.ndarray) -> list[FoundCar]:
        """Look at one picture (blue, green, red) of WIDTH by HEIGHT pixels."""
        self.network.setInput(picture.astype(np.float32).transpose(2, 0, 1)[None] / 255 - 0.5)
        return self.understand(self.network.forward()[0])

    def understand(self, answer: np.ndarray) -> list[FoundCar]:
        """Turn the network's numbers into cars."""
        heat, right, down, distance, doubt, sine, cosine = answer
        score = 1 / (1 + np.exp(-heat))
        # The middle of a car is a patch that scores higher than all its neighbours.
        peaks = (score >= self.least_score) & (score >= cv2.dilate(score, np.ones((3, 3))))
        cars = []
        for row, column in zip(*np.nonzero(peaks)):
            at = (row, column)
            depth = USUAL_DISTANCE * math.exp(float(np.clip(distance[at], -4, 2)))
            across = (WIDTH / 2 - (column + float(right[at])) * PATCH) / FOCAL * depth
            cars.append(FoundCar(depth + FORWARDS, across,
                                 math.atan2(float(sine[at]), float(cosine[at])),
                                 math.exp(float(np.clip(doubt[at], -6, 2))), float(score[at])))
        kept: list[FoundCar] = []
        for car in sorted(cars, key=lambda car: -car.score):
            if all(math.hypot(car.x - k.x, car.y - k.y) > SAME_CAR for k in kept):
                kept.append(car)
        return kept


def annotate(picture: np.ndarray, cars: list[FoundCar], scale: int = 2) -> np.ndarray:
    """The picture with a frame and the estimated distance for every car found."""
    drawn = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for car in cars:
        depth = max(car.x - FORWARDS, 1.0)
        middle = WIDTH / 2 - FOCAL * car.y / depth
        half = FOCAL * (1.0 + 2.3 * abs(math.sin(car.heading))) / depth
        top, bottom = (HEIGHT / 2 + FOCAL * (UP - height) / depth for height in (1.1, -0.5))
        corner = (round(scale * (middle - half)), round(scale * top))
        cv2.rectangle(drawn, corner, (round(scale * (middle + half)), round(scale * bottom)),
                      (20, 130, 255), 2)
        cv2.putText(drawn, f"{car.x:.0f} m", (corner[0], corner[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 130, 255), 1, cv2.LINE_AA)
    return drawn
