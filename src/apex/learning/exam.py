"""Tests a car finder on pictures of roads it was not trained on."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from apex.carfinder import FOCAL, FORWARDS, HEIGHT, VIEW, WIDTH, FoundCar
from apex.interfaces import CAR_LENGTH
from apex.learning.pictures import open_up
from apex.vision import CarDetector

DISTANCES = ((0, 15), (15, 30), (30, 50), (50, 80), (80, 120))  # m
IN_OUR_WAY = "in our way"  # cars close ahead, the most dangerous ones; also counted above
WAY_LENGTH, WAY_HALF_WIDTH = 17.0, 1.5  # m
CAMERA_HEIGHT = 1.44  # m above the road
SMALLEST = 12  # visible pixels of a car that has to be found
EDGE = math.radians(VIEW / 2 - 3)  # beyond this angle a car is cut off by the picture's edge


@dataclass
class Marks:
    """How well cars at one distance were found."""

    there: int = 0
    found: int = 0  # something was reported in the right direction
    placed: int = 0  # and at about the right distance, so that it helps to drive
    distance_errors: list[float] = field(default_factory=list)  # as a share, with sign
    sideways_errors: list[float] = field(default_factory=list)  # m
    surprise: list[float] = field(default_factory=list)  # error divided by the stated doubt


def in_direction(found: FoundCar, car: dict) -> bool:
    turned = math.atan2(found.y, found.x) - math.atan2(car["y"], car["x"])
    return abs(turned) < max(0.03, 1.2 / max(car["x"], 1.0))


def at_distance(found: FoundCar, car: dict) -> bool:
    return abs(found.x - car["x"]) < max(3.0, 0.25 * car["x"])


def test(look, pictures: list[np.ndarray], cars: list[list[dict]]) -> tuple[dict, float, float]:
    """`look` turns a picture into a list of FoundCar. The pictures are compressed.

    Returns marks per distance, wrong answers per picture, and ms per picture.
    """
    marks = {limits: Marks() for limits in (*DISTANCES, IN_OUR_WAY)}
    wrong, times = 0, []
    for compressed, there in zip(pictures, cars):
        picture = open_up(compressed)
        started = time.perf_counter()
        answers = look(picture)
        times.append((time.perf_counter() - started) * 1000)
        free = set(range(len(answers)))
        for car in sorted(there, key=lambda car: car["x"]):
            matching = [i for i in free if in_direction(answers[i], car)]
            best = min(matching, key=lambda i: abs(answers[i].x - car["x"]), default=None)
            free.discard(best)
            if car["pixels"] < SMALLEST or abs(math.atan2(car["y"], car["x"])) > EDGE:
                continue  # hardly visible: finding it is welcome but not expected
            for limits, mark in marks.items():
                if (car["x"] < WAY_LENGTH and abs(car["y"]) < WAY_HALF_WIDTH
                        if limits == IN_OUR_WAY else limits[0] <= car["x"] < limits[1]):
                    mark.there += 1
                    if best is not None:
                        off = (answers[best].x - car["x"]) / car["x"]
                        mark.found += 1
                        mark.placed += at_distance(answers[best], car)
                        mark.distance_errors.append(off)
                        mark.sideways_errors.append(answers[best].y - car["y"])
                        mark.surprise.append(abs(off) / answers[best].doubt)
        wrong += len(free)
    return marks, wrong / len(pictures), float(np.median(times))


def ready_made(detector: CarDetector):
    """YOLOX-S as a car finder.

    It only draws boxes. As in Milestone 3b, the distance follows from where the bottom of the
    box touches the road, which works on a flat road like this one.
    """
    def look(picture: np.ndarray) -> list[FoundCar]:
        found = []
        for box in detector.detect(picture):
            below_horizon = box.top + box.height - HEIGHT / 2
            if below_horizon < 1.0:
                continue
            depth = CAMERA_HEIGHT * FOCAL / below_horizon + CAR_LENGTH / 2  # we see its rear
            across = (WIDTH / 2 - box.left - box.width / 2) / FOCAL * depth
            found.append(FoundCar(depth + FORWARDS, across, 0.0, 0.1, box.score))
        return found
    return look


def print_marks(name: str, result: tuple[dict, float, float]) -> None:
    marks, wrong, milliseconds = result
    print(f"{name}: {wrong:.2f} wrong answers per picture, {milliseconds:.0f} ms per picture")
    print(f"  {'distance':<12}{'found':>16}{'well placed':>13}{'distance off by':>18}"
          f"{'sideways off by':>18}")
    for limits, mark in marks.items():
        if not mark.there:
            continue
        cells = f"{mark.found}/{mark.there} = {mark.found / mark.there:.0%}"
        name = limits if limits == IN_OUR_WAY else f"{limits[0]}-{limits[1]} m"
        line = f"  {name:<12}{cells:>16}{mark.placed / mark.there:>13.0%}"
        if mark.found:
            line += (f"{np.median(np.abs(mark.distance_errors)):>18.1%}"
                     f"{np.median(np.abs(mark.sideways_errors)):>16.2f} m")
        print(line)


def share_placed(result: tuple[dict, float, float]) -> float:
    marks = result[0].values()
    return sum(mark.placed for mark in marks) / max(1, sum(mark.there for mark in marks))
