"""Makes a video of a drive: the car from behind, what its camera sees, and a map.

Every frame is one step of the simulation. So the video plays at normal speed, however long
the computer needs to draw it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from apex.carfinder import WIDTH, annotate
from apex.interfaces import CAR_LENGTH, CAR_WIDTH, LANE_WIDTH, STEP
from apex.world3d.backend import LANES, Window3D
from apex.world3d.camera import CameraSimulator

SIZE = (1280, 720)
MAP_SIZE = (180, 320)
AHEAD, BEHIND = 80.0, 25.0  # m shown on the map
MARGIN = 20
FONT = cv2.FONT_HERSHEY_DUPLEX
WHITE, DARK, ORANGE = (240, 240, 240), (32, 27, 24), (20, 130, 255)  # blue, green, red
ASPHALT, OURS, OTHERS = (72, 66, 62), (40, 40, 215), (190, 185, 180)  # ours is red, as in 3D


class VideoMaker(Window3D):
    def __init__(self, simulator: CameraSimulator, eyes: list, file: Path, title: str):
        """`eyes` is empty when the car drives with simulated sensors."""
        super().__init__(simulator)
        self.eyes, self.title = eyes, title
        file.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio_ffmpeg.write_frames(
            str(file), SIZE, pix_fmt_in="bgr24", fps=round(1 / STEP), codec="libx264",
            macro_block_size=1, output_params=["-crf", "20", "-preset", "medium"])
        self.writer.send(None)

    def show(self, row: dict, traffic, seen) -> None:
        frame = self.simulator.film_picture().copy()
        if self.eyes:
            eye = annotate(self.simulator.picture(), self.eyes[-1].found, scale=1)
            self._inset(frame, eye, SIZE[0] - WIDTH - MARGIN, 52,
                        "Our car's camera and neural network")
        self._inset(frame, road_map(Road.of(self.simulator), row, traffic, seen, MAP_SIZE),
                    SIZE[0] - MAP_SIZE[0] - MARGIN, SIZE[1] - MAP_SIZE[1] - MARGIN, "Map")
        self._write(frame, self.title, (MARGIN, 40), 0.8)
        self._write(frame, f"{row['speed'] * 3.6:.0f} km/h   {row['reason']}", (MARGIN, 76), 0.7)
        self._write(frame, "Simulation. Orange: where our car believes the others are",
                    (MARGIN, SIZE[1] - 22), 0.55)
        self.writer.send(np.ascontiguousarray(frame))
        self._draw_boxes(self.simulator.env.engine, seen)  # they appear in the next frame

    def close(self) -> None:
        self.writer.close()

    @staticmethod
    def _write(frame: np.ndarray, words: str, place: tuple[int, int], size: float) -> None:
        for right, down in ((-1, 0), (1, 0), (0, -1), (0, 1), (2, 2)):  # a dark outline
            cv2.putText(frame, words, (place[0] + right, place[1] + down), FONT, size, DARK, 1,
                        cv2.LINE_AA)
        cv2.putText(frame, words, place, FONT, size, WHITE, 1, cv2.LINE_AA)

    def _inset(self, frame, picture, left: int, top: int, words: str) -> None:
        high, wide = picture.shape[:2]
        cv2.rectangle(frame, (left - 3, top - 3), (left + wide + 2, top + high + 2), WHITE, -1)
        frame[top:top + high, left:left + wide] = picture
        self._write(frame, words, (left, top - 12), 0.55)


@dataclass(frozen=True)
class Road:
    """The centre of the left lane as points, for the map."""

    stations: np.ndarray
    left_lane: np.ndarray
    to_the_right: np.ndarray

    @classmethod
    def of(cls, simulator: CameraSimulator) -> Road:
        return cls(simulator.stations, simulator.left_lane, simulator.to_the_right)


def road_map(road: Road, row: dict, traffic, seen, size: tuple[int, int], thickness: int = 2,
             sizes: dict | None = None, ahead: float = AHEAD, behind: float = BEHIND
             ) -> np.ndarray:
    """The road from above. Our car points upwards.

    `sizes` holds the length, width and height of the real cars, if they are to be drawn as
    large as they are.
    """
    wide, high = size
    scale = high / (ahead + behind)
    picture = np.full((high, wide, 3), (70, 98, 74), np.uint8)
    cos, sin = math.cos(row["heading"]), math.sin(row["heading"])

    def pixels(points) -> np.ndarray:
        offset = np.asarray(points, float) - (row["x"], row["y"])
        forwards, left = offset @ (cos, sin), offset @ (-sin, cos)
        return np.round(np.column_stack([
            wide / 2 - left * scale, (ahead - forwards) * scale]) * 8).astype(np.int32)

    def car(x: float, y: float, heading: float, colour, thickness: int,
            size=(CAR_LENGTH, CAR_WIDTH)) -> None:
        c, s = math.cos(heading), math.sin(heading)
        a, b = size[0] / 2, size[1] / 2
        corners = pixels([(x + c * p - s * q, y + s * p + c * q)
                          for p, q in ((a, b), (a, -b), (-a, -b), (-a, b))])
        if thickness < 0:
            cv2.fillPoly(picture, [corners], colour, cv2.LINE_AA, 3)
        else:
            cv2.polylines(picture, [corners], True, colour, thickness, cv2.LINE_AA, 3)

    near = np.abs(road.stations - row["progress"]) < 2 * AHEAD
    left_lane, right = road.left_lane[near], road.to_the_right[near]
    edges = [left_lane + (k - 0.5) * LANE_WIDTH * right for k in range(LANES + 1)]
    cv2.fillPoly(picture, [pixels(np.vstack([edges[0], edges[-1][::-1]]))], ASPHALT,
                 cv2.LINE_AA, 3)
    for edge in edges:
        cv2.polylines(picture, [pixels(edge)], False, (150, 150, 150), 1, cv2.LINE_AA, 3)
    for other in traffic:
        car(other.x, other.y, other.heading, OTHERS, -1,
            sizes.get(other.id, (CAR_LENGTH, CAR_WIDTH)) if sizes else (CAR_LENGTH, CAR_WIDTH))
    for other in seen:
        car(other.x, other.y, other.heading, ORANGE, thickness)
    car(row["x"], row["y"], row["heading"], OURS, -1)
    return picture
