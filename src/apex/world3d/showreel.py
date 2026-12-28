"""Makes a short upright video for social media from scenes of several drives.

    python -m apex.world3d.showreel CONFIG NETWORK VIDEO

Most people see it on a phone: large words, and nothing covers the road. The scenes and all
words come from `configs/showreel.toml`. Every scene is really driven by camera. If a drive
ends before its scene does, no video is made, because the words would then be untrue.
Runs in MetaDrive's environment.
"""

from __future__ import annotations

import math
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from apex.carfinder import FOCAL, FORWARDS, HEIGHT, UP, WIDTH, CarFinder, FoundCar
from apex.interfaces import CAR_LENGTH, CAR_WIDTH, STEP, TrafficState
from apex.loop import drive
from apex.world3d.camera import CameraSimulator, FilmCamera
from apex.world3d.eyes import FAINT, CameraSuite
from apex.world3d.scenarios import load
from apex.world3d.video import DARK, FONT, ORANGE, WHITE, Road, road_map

SIZE = (1080, 1350)
FILM = (1080, 720)
FILM_VIEW = 65.0  # degrees from left to right
CAPTION_HIGH, LABELS_HIGH = 170, 58
SHADE_HIGH = 230
EYE = (720, 360)
MAP = (SIZE[0] - EYE[0] - 12, EYE[1])
GREY = (170, 165, 160)
FARTHEST = 50.0  # m; frames around cars farther away would only be specks
BLEND = 8  # frames from one scene to the next
ENDING = 4.0  # s
ACTIONS = {"cruising": "cruising", "following": "keeping its distance",
           "slowing for bend": "slowing for the bend", "moving left": "changing lanes",
           "moving right": "changing lanes", "emergency brake": "braking hard"}
SAME_CAR = 5.0  # m


class SceneIsOver(Exception):
    pass


@dataclass
class Moment:
    """One picture and everything that belongs to the same moment."""

    film: np.ndarray
    eye: np.ndarray
    place: tuple[float, float, float]  # of the film camera
    direction: float
    found: list[FoundCar]
    row: dict
    traffic: tuple[TrafficState, ...]
    seen: tuple[TrafficState, ...]
    sizes: dict[int, tuple[float, float, float]]  # length, width and height of the real cars
    road: Road


class Scene:
    """Watches a drive as a window would, and passes on the moments that are to be shown."""

    def __init__(self, simulator: CameraSimulator, eyes: list, begin: float, end: float, use):
        self.simulator, self.eyes = simulator, eyes
        self.begin, self.end, self.use = begin, end, use
        self.pictures = None

    def show(self, row: dict, traffic, seen) -> None:
        simulator = self.simulator
        if row["time"] > self.end:
            raise SceneIsOver
        if self.pictures and row["time"] >= self.begin:
            cars = simulator.env.engine.traffic_manager.vehicles
            sizes = {simulator.numbers[car.id]: (car.LENGTH, car.WIDTH, car.HEIGHT)
                     for car in cars if car.id in simulator.numbers}
            self.use(Moment(*self.pictures, self.eyes[-1].found, row, traffic, seen, sizes,
                            Road.of(simulator)))
        # The simulator is already one step further. These pictures belong to the next call.
        self.pictures = None
        if row["time"] + 2 * STEP >= self.begin:
            camera = simulator.env.engine.get_sensor("film").get_cam()
            self.pictures = (simulator.film_picture().copy(), simulator.picture().copy(),
                             tuple(camera.getPos(simulator.env.engine.render)),
                             simulator.film_direction)


# Drawing

def compose(moment: Moment, caption: list[str]) -> np.ndarray:
    frame = np.full((SIZE[1], SIZE[0], 3), DARK, np.uint8)
    size = min(1.75, *(fitting(line, SIZE[0] - 60, 1.75) for line in caption))
    for i, line in enumerate(caption):
        write(frame, line, (30, 70 + 66 * i), size)

    film = moment.film.copy()
    # Darker towards the top, so that the words can be read in front of white clouds too.
    shade = np.linspace(0.35, 1.0, SHADE_HIGH)[:, None, None]
    film[:SHADE_HIGH] = (film[:SHADE_HIGH] * shade).astype(np.uint8)
    _frames(film, moment)
    write(film, f"{moment.row['speed'] * 3.6:.0f} km/h", (30, 80), 2.2)
    write(film, ACTIONS.get(moment.row["reason"], moment.row["reason"]), (30, 136), 1.4)
    top = CAPTION_HIGH
    frame[top:top + FILM[1]] = film

    top += FILM[1] + LABELS_HIGH
    write(frame, "What its camera sees", (16, top - 18), 1.15)
    write(frame, "Map", (EYE[0] + 28, top - 18), 1.15)
    frame[top:top + EYE[1], :EYE[0]] = _eye(moment)
    frame[top:top + MAP[1], -MAP[0]:] = road_map(
        moment.road, moment.row, moment.traffic, moment.seen, MAP, 3, moment.sizes,
        ahead=52.0, behind=18.0)
    words = "Simulation only.  Orange: where the car thinks the others are"
    write(frame, words, (16, SIZE[1] - 14), fitting(words, SIZE[0] - 32, 1.0), GREY)
    return frame


def fitting(words: str, wide: int, most: float) -> float:
    """The largest size of the letters, up to `most`, at which the words fit."""
    return min(most, most * wide / cv2.getTextSize(words, FONT, most, 2)[0][0])


def write(frame: np.ndarray, words: str, place: tuple[int, int], size: float,
          colour=WHITE) -> None:
    words = words.replace("0", "O")  # the zero of this font is crossed out, like a "no" sign
    cv2.putText(frame, words, place, FONT, size, DARK, 7, cv2.LINE_AA)
    cv2.putText(frame, words, place, FONT, size, colour, 2, cv2.LINE_AA)


def _eye(moment: Moment) -> np.ndarray:
    """The car's own picture with the answers of the network. Near cars get their label first."""
    scale = EYE[0] / WIDTH
    drawn = cv2.resize(moment.eye, EYE, interpolation=cv2.INTER_CUBIC)
    taken: list[tuple[int, int]] = []
    for car in sorted(moment.found, key=lambda car: car.x):
        depth = max(car.x - FORWARDS, 1.0)
        middle = WIDTH / 2 - FOCAL * car.y / depth
        half = FOCAL * (1.0 + 2.3 * abs(math.sin(car.heading))) / depth
        top, bottom = (HEIGHT / 2 + FOCAL * (UP - height) / depth for height in (1.1, -0.5))
        left, right = round(scale * (middle - half)), round(scale * (middle + half))
        cv2.rectangle(drawn, (left, round(scale * top)), (right, round(scale * bottom)),
                      ORANGE, 3, cv2.LINE_AA)
        words = f"{car.x:.0f} m"
        wide = cv2.getTextSize(words, FONT, 1.1, 2)[0][0]
        left = int(np.clip(left, 4, EYE[0] - wide - 4))
        if all(left > end + 8 or left + wide < begin - 8 for begin, end in taken):
            taken.append((left, left + wide))
            write(drawn, words, (left, round(scale * top) - 12), 1.1, ORANGE)
    return drawn


def _frames(film: np.ndarray, moment: Moment) -> None:
    """Draw where our car believes the others are.

    The network does not say how large a car is. The size of a frame is that of the real car
    nearest to it; it is only for show and our car does not know it.
    """
    own = moment.row
    for car in sorted(moment.seen, key=lambda c: -math.hypot(c.x - own["x"], c.y - own["y"])):
        distance = math.hypot(car.x - own["x"], car.y - own["y"])
        if distance > FARTHEST:
            continue
        thickness = 4 if distance < 14 else 3 if distance < 24 else 2
        real = min(moment.traffic, key=lambda c: math.hypot(c.x - car.x, c.y - car.y),
                   default=None)
        long, wide, high = CAR_LENGTH, CAR_WIDTH, 1.5
        if real and math.hypot(real.x - car.x, real.y - car.y) < SAME_CAR:
            long, wide, high = moment.sizes.get(real.id, (long, wide, high))
        cos, sin = math.cos(car.heading), math.sin(car.heading)
        corners = [np.array([car.x + cos * a - sin * b, car.y + sin * a + cos * b, z])
                   for z in (0.05, high) for a, b in (
                       (long / 2, wide / 2), (long / 2, -wide / 2),
                       (-long / 2, -wide / 2), (-long / 2, wide / 2))]
        for i in range(4):
            for start, stop in ((i, (i + 1) % 4), (i + 4, (i + 1) % 4 + 4), (i, i + 4)):
                _line(film, moment, corners[start], corners[stop], thickness)


def _line(film: np.ndarray, moment: Moment, start: np.ndarray, stop: np.ndarray,
          thickness: int) -> None:
    start, stop = _from_camera(moment, start), _from_camera(moment, stop)
    if start[0] > stop[0]:
        start, stop = stop, start
    if stop[0] < 1.0:
        return  # behind the camera
    if start[0] < 1.0:
        start = start + (stop - start) * (1.0 - start[0]) / (stop[0] - start[0])
    focal = FILM[0] / 2 / math.tan(math.radians(FILM_VIEW / 2))
    pixels = [(round(8 * float(np.clip(FILM[0] / 2 - focal * p[1] / p[0], -4000, 4000))),
               round(8 * float(np.clip(FILM[1] / 2 - focal * p[2] / p[0], -4000, 4000))))
              for p in (start, stop)]
    cv2.line(film, *pixels, ORANGE, thickness, cv2.LINE_AA, 3)


def _from_camera(moment: Moment, point: np.ndarray) -> np.ndarray:
    """(depth, left, up) as seen from the film camera."""
    x, y, z = point - moment.place
    cos, sin = math.cos(moment.direction), math.sin(moment.direction)
    ahead, left = cos * x + sin * y, -sin * x + cos * y
    down = math.radians(FilmCamera.DOWN)
    return np.array([math.cos(down) * ahead + math.sin(down) * z, left,
                     -math.sin(down) * ahead + math.cos(down) * z])


def ending(last: np.ndarray, lines: list[dict]) -> np.ndarray:
    """The results, on top of the darkened last picture."""
    frame = (cv2.GaussianBlur(last, (0, 0), 18) * 0.22).astype(np.uint8)
    step = 330
    top = (SIZE[1] - step * len(lines)) // 2 + 15
    for i, line in enumerate(lines):
        for words, size, colour, down in ((line["big"], 6.0, ORANGE, 190),
                                          (line["small"], 1.7, WHITE, 262)):
            size = fitting(words, SIZE[0] - 80, size)
            wide = cv2.getTextSize(words, FONT, size, 2)[0][0]
            write(frame, words, ((SIZE[0] - wide) // 2, top + step * i + down), size, colour)
    write(frame, "Simulation only", (30, SIZE[1] - 30), 1.2, GREY)
    return frame


class Reel:
    """The video file. Scenes blend into each other."""

    def __init__(self, file: Path):
        file.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio_ffmpeg.write_frames(
            str(file), SIZE, pix_fmt_in="bgr24", fps=round(1 / STEP), codec="libx264",
            macro_block_size=1, output_params=["-crf", "18", "-preset", "slow"])
        self.writer.send(None)
        self.last, self.before, self.count = None, None, 0

    def cut(self) -> None:
        self.before, self.count = self.last, 0

    def add(self, frame: np.ndarray) -> None:
        self.last = frame
        self.count += 1
        if self.before is not None and self.count < BLEND:
            share = self.count / BLEND
            frame = cv2.addWeighted(frame, share, self.before, 1 - share, 0)
        self.writer.send(np.ascontiguousarray(frame))

    def close(self) -> None:
        self.writer.close()


def main(config_file: str, network: str, video: str) -> None:
    config = tomllib.loads(Path(config_file).read_text(encoding="utf-8"))
    simulator = CameraSimulator(film=FILM)
    reel = Reel(Path(video))
    for number, scene in enumerate(config["scenes"], 1):
        print(f"Scene {number} of {len(config['scenes'])}: {scene['scenario']}, "
              f"seed {scene['seed']}", flush=True)
        eyes: list[CameraSuite] = []

        def camera_suite(quality, seed):
            eyes.append(CameraSuite(quality, seed, simulator,
                                    CarFinder(Path(network), least_score=FAINT)))
            return eyes[-1]

        def use(moment: Moment) -> None:
            reel.add(compose(moment, scene["caption"]))

        reel.cut()
        try:
            result = drive(simulator, load(scene["scenario"]), scene["seed"], "traffic", "normal",
                           True, Scene(simulator, eyes, scene["from"], scene["to"], use),
                           camera_suite)
        except SceneIsOver:
            continue
        reel.close()
        Path(video).unlink()
        sys.exit(f"No video: this drive ended after {result.rows[-1]['time']:.1f} s with "
                 f"'{result.outcome}', before the scene was over.")
    last = ending(reel.last, config["ending"])
    reel.cut()
    for _ in range(round(ENDING / STEP)):
        reel.add(last)
    reel.close()
    simulator.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
