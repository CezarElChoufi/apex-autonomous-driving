"""Test perception on a real recorded drive, with the car's own radar as the reference.

The recording is one minute of public driving data from comma.ai (comma2k19, MIT
licence): video, radar, speed and motion sensors of a real car. The readings go through
the same odometry and tracker as in the simulation.

The "dev" drive was used to develop and tune this. The "test" drives were not looked at
until everything was finished.

This is a replay. Nothing we compute changes what happened, and nothing is controlled.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import astuple, dataclass
from pathlib import Path

import cv2
import numpy as np

from apex.interfaces import STEP, DetectedVehicle
from apex.perception import Surroundings, Tracker
from apex.sensors import Detection, OwnMotion
from apex.vision import Box, Camera, CarDetector

FRAME_SIZE = (1164, 874)
FOCAL_LENGTH = 910.0  # px, published with the data
WHEELBASE = 2.66  # m, Toyota RAV4
RADAR_AHEAD_OF_CAMERA = 1.5  # m; the radar sits in the car's front, the camera behind it

# How far camera readings can be trusted, chosen on the development drive only.
CAMERA_DISTANCE_SHARE = 0.08  # of the distance
CAMERA_ANGLE_ERROR = math.radians(0.4)
CAMERA_CLOSING_ERROR = 100.0  # m/s: a single image says nothing about speed
CAMERA_JERK = 3.0  # boxes flicker in size, so be slower to believe a change of speed

# Targets, chosen before any accuracy was measured.
TARGETS = {
    "cars_found": ("at least", 0.90),
    "distance_error": ("at most", 0.10),
    "tracked_speed_error_mps": ("at most", 1.5),
}


@dataclass(frozen=True)
class Reference:
    """A moving car according to the radar, measured from the camera."""

    id: int
    distance: float
    angle: float
    speed: float  # over the ground


class RecordedDrive:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.video = self.folder / "video.hevc"
        if not self.video.is_file():
            raise ValueError("The recorded drive is missing. "
                             "Run this first: python scripts/download_data.py")
        self.times = self._load("frame_times")
        speed = np.interp(self.times, self._load("speed_t"), self._load("speed_value")[:, 0])
        # The gyro's third axis points down, so turning left is negative there.
        yaw = np.interp(self.times, self._load("gyro_t"), -self._load("gyro_value")[:, 2])
        acceleration = np.gradient(speed, self.times)
        self.motion = [OwnMotion(*map(float, values)) for values in zip(speed, acceleration, yaw)]
        self.camera = self._calibrate()
        self.radar = self._radar_by_frame()

    def _load(self, name: str) -> np.ndarray:
        return np.load(self.folder / f"{name}.npy", allow_pickle=False)

    def __len__(self) -> int:
        return len(self.times)

    def frames(self):
        capture = cv2.VideoCapture(str(self.video))
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    return
                yield image
        finally:
            capture.release()

    def _calibrate(self) -> Camera:
        """Find the driving direction in the image from the camera's recorded motion."""
        forward = []
        for (w, x, y, z), velocity in zip(self._load("frame_orientations"),
                                          self._load("frame_velocities")):
            to_camera = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
                [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
                [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]])
            forward.append(to_camera @ velocity)
        ahead, right, down = np.median(np.array(forward), axis=0)
        return Camera(*FRAME_SIZE, FOCAL_LENGTH, FRAME_SIZE[0] / 2 + FOCAL_LENGTH * right / ahead,
                      FRAME_SIZE[1] / 2 + FOCAL_LENGTH * down / ahead)

    def _radar_by_frame(self) -> list[list[tuple[int, float, float, float]]]:
        """Per video frame: the newest (id, forward, left, relative speed) of each echo."""
        arrival, values = self._load("radar_t"), self._load("radar_value")
        frames = []
        for now in self.times:
            newest = {}
            for forward, left, relative, _, _, address, _ in values[
                    (arrival > now - STEP) & (arrival <= now)]:
                newest[int(address)] = (int(address), float(forward), float(left), float(relative))
            frames.append(list(newest.values()))
        return frames

    def references(self, frame: int) -> list[Reference]:
        """Cars that drive in our direction and are not hidden behind a nearer one."""
        MIN_SPEED, MAX_ANGLE = 3.0, 0.5
        cars = []
        for id, forward, left, relative in sorted(self.radar[frame], key=lambda echo: echo[1]):
            forward += RADAR_AHEAD_OF_CAMERA
            distance, angle = math.hypot(forward, left), math.atan2(left, forward)
            hidden = any(abs(angle - other.angle) < 1.0 / other.distance + 0.3 / distance
                         and other.distance < distance - 3.0 for other in cars)
            twice = any(abs(distance - other.distance) < 3.0
                        and abs(angle - other.angle) * distance < 1.5 for other in cars)
            car = Reference(id, distance, angle, self.motion[frame].speed + relative)
            if twice:
                continue  # the radar often reports the same car under two numbers
            if car.speed >= MIN_SPEED and abs(angle) <= MAX_ANGLE and not hidden:
                cars.append(car)
        return cars


def detect_all(drive: RecordedDrive, model: Path, progress=lambda done, total: None
               ) -> tuple[list[list[Box]], float | None]:
    """Run the network on every frame. The boxes are saved, so this is slow only once."""
    saved = drive.folder / "boxes.csv"
    if saved.is_file():
        frames: list[list[Box]] = [[] for _ in range(len(drive))]
        with saved.open(newline="", encoding="utf-8") as file:
            for frame, *numbers, kind in csv.reader(file):
                frames[int(frame)].append(Box(*map(float, numbers), kind))
        return frames, None
    detector = CarDetector(model)
    frames, seconds = [], []
    for image in drive.frames():
        started = time.perf_counter()
        frames.append(detector.detect(image))
        seconds.append(time.perf_counter() - started)
        progress(len(frames), len(drive))
    part = saved.with_suffix(".part")
    with part.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        for i, boxes in enumerate(frames):
            writer.writerows([i, *(round(v, 3) for v in astuple(box)[:5]), box.kind]
                             for box in boxes)
    part.replace(saved)
    return frames, float(np.median(seconds)) * 1000


def camera_detections(camera: Camera, boxes: list[Box]) -> tuple[Detection, ...]:
    """Turn boxes into the same kind of readings that the simulated sensors produce."""
    places = [camera.locate(box) for box in boxes]
    return tuple(Detection(distance, angle, 0.0, CAMERA_DISTANCE_SHARE * distance,
                           CAMERA_ANGLE_ERROR, CAMERA_CLOSING_ERROR)
                 for distance, angle in filter(None, places))


def track(drive: RecordedDrive, boxes: list[list[Box]]) -> list[tuple[DetectedVehicle, ...]]:
    """Follow the cars through the drive using the camera, our speed and our rotation."""
    surroundings = Surroundings(WHEELBASE, Tracker(reflection_drift=0.0, jerk=CAMERA_JERK))
    tracked = []
    for motion, frame_boxes in zip(drive.motion, boxes):
        surroundings.move(motion)
        surroundings.measure(camera_detections(drive.camera, frame_boxes))
        tracked.append(surroundings.vehicles())
    return tracked


@dataclass
class Comparison:
    """One radar car in one frame, and what the camera made of it."""

    frame: int
    car: Reference
    found: bool
    seen_distance: float | None  # from this single image
    tracked_distance: float | None  # after tracking
    tracked_speed: float | None


def compare(drive: RecordedDrive, boxes: list[list[Box]],
            tracked: list[tuple[DetectedVehicle, ...]]) -> list[Comparison]:
    comparisons = []
    for frame in range(len(drive)):
        for car in drive.references(frame):
            column = drive.camera.column(car.angle)
            margin = 0.012 * drive.camera.focal_length
            on_it = [box for box in boxes[frame]
                     if box.left - margin < column < box.left + box.width + margin
                     and box.width <= drive.camera.BONNET * drive.camera.width]
            places = [place for place in map(drive.camera.locate, on_it) if place]
            plausible = [d for d, _ in places if 0.5 < d / car.distance < 2.0]
            seen = min(plausible, key=lambda d: abs(d - car.distance), default=None)
            near = [(abs(math.hypot(v.x, v.y) - car.distance), v) for v in tracked[frame]
                    if abs(math.atan2(v.y, v.x) - car.angle) < 0.012 + 1.0 / car.distance
                    and 0.5 < math.hypot(v.x, v.y) / car.distance < 2.0]
            _, vehicle = min(near, key=lambda item: item[0], default=(None, None))
            comparisons.append(Comparison(
                frame, car, bool(on_it), seen,
                math.hypot(vehicle.x, vehicle.y) if vehicle else None,
                math.hypot(vehicle.vx, vehicle.vy) if vehicle else None))
    return comparisons


def summarise(comparisons: list[Comparison]) -> dict[str, float]:
    near = [c for c in comparisons if c.car.distance <= 60.0]
    close = [c for c in comparisons if c.car.distance <= 40.0 and c.tracked_speed is not None]

    def distance_errors(name):
        return [abs(getattr(c, name) / c.car.distance - 1) for c in near
                if getattr(c, name) is not None]

    speed = np.array([c.tracked_speed - c.car.speed for c in close])
    return {
        "cars_found": float(np.mean([c.found for c in near])),
        "cars_tracked": float(np.mean([c.tracked_distance is not None for c in near])),
        "distance_error": float(np.median(distance_errors("seen_distance"))),
        "tracked_distance_error": float(np.median(distance_errors("tracked_distance"))),
        "tracked_speed_error_mps": float(np.sqrt(np.mean(speed**2))),
        "comparisons": len(near),
    }


def meets(metrics: dict[str, float]) -> dict[str, bool]:
    return {name: metrics[name] >= limit if bound == "at least" else metrics[name] <= limit
            for name, (bound, limit) in TARGETS.items()}


# Drawing (OpenCV colours are blue, green, red)
CAMERA_COLOR, RADAR_COLOR, TEXT_COLOR = (40, 140, 255), (90, 90, 255), (240, 238, 236)


def write_video(drive: RecordedDrive, boxes: list[list[Box]],
                tracked: list[tuple[DetectedVehicle, ...]], path: Path) -> None:
    """Save the drive with our boxes and distances, and the radar's readings for comparison."""
    camera, top, bottom = drive.camera, 200, 620  # leave out most of the sky and the bonnet
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), round(1 / STEP),
                            (camera.width, bottom - top + 40))
    if not video.isOpened():
        raise ValueError(f"Could not write {path}")
    for frame, image in enumerate(drive.frames()):
        picture = np.full((bottom - top + 40, camera.width, 3), (32, 27, 24), np.uint8)
        picture[:bottom - top] = image[top:bottom]

        def text(words, x, y, color, size=0.5):
            corner = (round(x), round(y))
            (width, height), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, 1)
            cv2.rectangle(picture, (corner[0] - 2, corner[1] - height - 2),
                          (corner[0] + width + 2, corner[1] + 3), (32, 27, 24), -1)
            cv2.putText(picture, words, corner, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1,
                        cv2.LINE_AA)

        cars = [(math.hypot(v.x, v.y), math.atan2(v.y, v.x), v) for v in tracked[frame]]
        placed = [(camera.locate(box), box) for box in boxes[frame]]
        labelled = set()
        # Smallest boxes first, so that nearer cars are drawn on top.
        for place, box in sorted((p for p in placed if p[0]), key=lambda p: -p[0][0]):
            left, upper = round(box.left), round(box.top - top)
            lower = round(box.top + box.height - top)
            cv2.rectangle(picture, (left, upper), (round(box.left + box.width), lower),
                          CAMERA_COLOR, 2)
            match = min(cars, key=lambda car: abs(car[0] - place[0]) + 200 * abs(
                car[1] - place[1]), default=None)
            if (match and match[2].id not in labelled and abs(match[1] - place[1]) < 0.03
                    and abs(match[0] - place[0]) < 10):
                labelled.add(match[2].id)
                text(f"{match[0]:.0f} m", left, upper - 6, CAMERA_COLOR)
        for car in drive.references(frame):
            x = camera.column(car.angle)
            y = camera.ahead_y - top + 75
            text(f"{car.distance:.0f} m", x - 14, y, RADAR_COLOR)
        speed = drive.motion[frame].speed * 3.6
        base = bottom - top + 26
        text(f"{frame * STEP:5.1f} s   own speed {speed:.0f} km/h", 16, base, TEXT_COLOR, 0.55)
        text("our camera estimate", 470, base, CAMERA_COLOR, 0.55)
        text("the car's real radar, for comparison", 720, base, RADAR_COLOR, 0.55)
        video.write(picture)
    video.release()
