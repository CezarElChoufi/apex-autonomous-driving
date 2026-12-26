"""Computer vision: find cars in a camera image and work out where they are.

Finding cars is done by YOLOX-S, a compact neural network that others trained on the
public COCO images. Turning its boxes into positions on the road is our own work.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # the network's class numbers


@dataclass(frozen=True)
class Box:
    """A detected vehicle in the image, in pixels from the top left corner."""

    left: float
    top: float
    width: float
    height: float
    score: float  # the network's confidence, 0 to 1
    kind: str


class CarDetector:
    INPUT_SIZE = 640
    MIN_SCORE = 0.25  # low on purpose: the tracker removes what does not last
    MAX_OVERLAP = 0.5  # boxes overlapping more than this are the same car

    def __init__(self, model: Path):
        self.network = cv2.dnn.readNet(str(model))
        cells, strides = [], []
        for stride in (8, 16, 32):  # the network looks at the image on three grids
            count = self.INPUT_SIZE // stride
            y, x = np.mgrid[:count, :count]
            cells.append(np.stack([x, y], axis=-1).reshape(-1, 2))
            strides.append(np.full((count * count, 1), stride))
        self.cells, self.strides = np.concatenate(cells), np.concatenate(strides)

    def detect(self, image: np.ndarray) -> list[Box]:
        """Find vehicles in an image as OpenCV loads it (blue, green, red)."""
        picture, scale = self._prepare(image)
        self.network.setInput(picture)
        output = self.network.forward(self.network.getUnconnectedOutLayersNames())[0][0]
        centres = (output[:, 0:2] + self.cells) * self.strides
        sizes = np.exp(output[:, 2:4]) * self.strides
        scores = output[:, 4:5] * output[:, 5:]
        kinds = scores.argmax(axis=1)
        best = scores.max(axis=1)
        keep = np.isin(kinds, list(VEHICLES)) & (best >= self.MIN_SCORE)
        corners = np.hstack([centres - sizes / 2, sizes])[keep] / scale
        best, kinds = best[keep], kinds[keep]
        chosen = cv2.dnn.NMSBoxes(corners.tolist(), best.tolist(), self.MIN_SCORE,
                                  self.MAX_OVERLAP)
        return [Box(*map(float, corners[i]), float(best[i]), VEHICLES[int(kinds[i])])
                for i in chosen]

    def _prepare(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Shrink to the network's square input, padding with grey."""
        height, width = image.shape[:2]
        scale = min(self.INPUT_SIZE / height, self.INPUT_SIZE / width)
        small = cv2.resize(image, (int(width * scale), int(height * scale)))
        square = np.full((self.INPUT_SIZE, self.INPUT_SIZE, 3), 114, np.uint8)
        square[:small.shape[0], :small.shape[1]] = small
        colours = square[:, :, ::-1].astype(np.float32)  # to red, green, blue
        return np.ascontiguousarray(colours.transpose(2, 0, 1)[None]), scale


@dataclass(frozen=True)
class Camera:
    """How the camera sees the road."""

    width: int  # image size in pixels
    height: int
    focal_length: float  # pixels
    ahead_x: float  # the pixel towards which the car is driving (the "vanishing point")
    ahead_y: float

    # The size of a typical car seen from behind, mirrors included. Chosen on the
    # development drive, not on the drives used for testing.
    CAR_SIZE = math.sqrt(2.0 * 1.57)  # m: square root of width times height
    BONNET = 0.6  # share of the image width; anything wider is our own car
    EDGE = 3  # px; boxes touching the border show only part of a car

    def locate(self, box: Box) -> tuple[float, float] | None:
        """(distance, angle) of a car, or None if the box cannot be used.

        The further away a car is, the smaller it looks. Width alone misleads for cars
        beside us, because then the box also contains the car's side. Combining it with
        the height, which looks the same from every direction, reduces that error.
        """
        right, bottom = box.left + box.width, box.top + box.height
        if box.width > self.BONNET * self.width:
            return None
        if (box.left < self.EDGE or right > self.width - self.EDGE
                or bottom > self.height - self.EDGE):
            return None
        distance = self.focal_length * self.CAR_SIZE / math.sqrt(box.width * box.height)
        return distance, self.angle(box.left + box.width / 2)

    def angle(self, x: float) -> float:
        """Direction of a pixel column, positive to the left of our driving direction."""
        return math.atan((self.ahead_x - x) / self.focal_length)

    def column(self, angle: float) -> float:
        """The reverse of `angle`: where a direction appears in the image."""
        return self.ahead_x - self.focal_length * math.tan(angle)
