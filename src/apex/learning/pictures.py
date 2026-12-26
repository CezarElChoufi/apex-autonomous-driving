"""Loads the pictures made by `apex.world3d.pictures` and prepares them for training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from apex.carfinder import (ANSWERS, FOCAL, FORWARDS, HEIGHT, PATCH, UP, USUAL_DISTANCE,
                            WIDTH)

ROWS, COLUMNS = HEIGHT // PATCH, WIDTH // PATCH
SMALLEST = 8  # visible pixels; asking for less only teaches guessing
NEAREST, FARTHEST = 2.0, 140.0  # m from the camera
OUTSIDE = 60.0  # pixels that the middle of a half visible car may lie outside the picture
MARKED = 0.2  # m; the network marks a point this much above the middle of our own car


def load(folder: Path) -> tuple[list[np.ndarray], list[list[dict]]]:
    """All pictures of a folder, and for each the cars that can be seen in it.

    The pictures stay compressed, because thousands of them would fill the memory. `open_up`
    turns one into pixels.
    """
    pictures, cars = [], []
    for labels in sorted(folder.glob("*.json")):
        for record in json.loads(labels.read_text(encoding="utf-8")):
            file = folder / record["picture"]
            if file.is_file():
                pictures.append(np.frombuffer(file.read_bytes(), np.uint8))
                cars.append(record["cars"])
    if not pictures:
        raise ValueError(f"There are no training pictures in {folder}")
    return pictures, cars


def open_up(compressed: np.ndarray) -> np.ndarray:
    return cv2.imdecode(compressed, cv2.IMREAD_COLOR)


def wanted_answer(cars: list[dict], mirrored: bool) -> np.ndarray:
    """What the network should say about a picture, plus one layer that marks the cars."""
    answer = np.zeros((ANSWERS + 1, ROWS, COLUMNS), np.float32)
    for car in sorted(cars, key=lambda car: -car["x"]):  # near cars last: they hide the others
        depth = car["x"] - FORWARDS
        if car["pixels"] < SMALLEST or not NEAREST < depth < FARTHEST:
            continue
        across = WIDTH / 2 - FOCAL * car["y"] / depth
        down = HEIGHT / 2 + FOCAL * (UP - MARKED) / depth
        heading = car["heading"]
        if mirrored:
            across, heading = WIDTH - across, -heading
        if not -OUTSIDE < across < WIDTH + OUTSIDE:
            continue
        column = int(np.clip(across / PATCH, 0, COLUMNS - 1))
        row = int(np.clip(down / PATCH, 0, ROWS - 1))
        _draw_blob(answer[0], row, column, size=max(0.7, 1.9 * FOCAL / depth / PATCH / 5))
        answer[1:, row, column] = (
            across / PATCH - column, down / PATCH - row, math.log(depth / USUAL_DISTANCE), 0.0,
            math.sin(heading), math.cos(heading), 1.0)
    return answer


def _draw_blob(layer: np.ndarray, row: int, column: int, size: float) -> None:
    """1 at the middle of the car, fading around it: a near miss is not completely wrong."""
    rows = np.arange(max(0, row - 8), min(ROWS, row + 9))
    columns = np.arange(max(0, column - 12), min(COLUMNS, column + 13))
    blob = np.exp(-((rows[:, None] - row) ** 2 / (2 * max(0.7, 0.7 * size) ** 2)
                    + (columns[None, :] - column) ** 2 / (2 * size**2)))
    part = layer[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    np.maximum(part, blob, out=part)


def change(picture: np.ndarray, mirrored: bool, random: np.random.Generator) -> np.ndarray:
    """Vary light, colour and sharpness, so that the network does not rely on them."""
    x = picture.astype(np.float32)
    if mirrored:
        x = x[:, ::-1]
    x = 255 * (x / 255) ** random.uniform(0.65, 1.5)  # darker or brighter
    x = (x - 128) * random.uniform(0.75, 1.3) + 128 * random.uniform(0.75, 1.25)
    x = x * random.uniform(0.9, 1.1, 3)
    if random.random() < 0.3:
        x = cv2.GaussianBlur(x, (3, 3), random.uniform(0.3, 1.0))
    return np.clip(x + random.normal(0, random.uniform(0, 6), x.shape), 0, 255)
