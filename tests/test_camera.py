"""Our own network: what goes in, what comes out, and driving with it."""

import json
import math
import os
import subprocess
import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest

from apex import runner
from apex.batch import Diary, run_with_diary
from apex.carfinder import (ANSWERS, FORWARDS, HEIGHT, INCLUDED, WIDTH, CarFinder, FoundCar,
                            annotate)
from apex.learning import exam
from apex.learning.pictures import change, load, open_up, wanted_answer
from apex.world3d import launch, scenarios

CARS = [{"x": 12.0, "y": 3.5, "heading": 0.1, "pixels": 900},
        {"x": 34.0, "y": -4.2, "heading": -0.4, "pixels": 200},
        {"x": 85.0, "y": 8.0, "heading": 3.0, "pixels": 25}]


@pytest.fixture(scope="module")
def finder():
    return CarFinder(INCLUDED)


def spoken(wanted: np.ndarray) -> np.ndarray:
    """The perfect answer, in the form in which the network gives it."""
    answer = wanted[:ANSWERS].copy()
    chance = np.clip(wanted[0], 1e-3, 0.99)
    answer[0] = np.log(chance / (1 - chance))
    return answer


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_perfect_answer_is_understood_perfectly(finder, mirrored):
    """Labels go through the training format and back. Any mistake in between shows here."""
    found = finder.understand(spoken(wanted_answer(CARS, mirrored)))
    assert len(found) == len(CARS)
    sign = -1 if mirrored else 1
    for car, answer in zip(CARS, sorted(found, key=lambda car: car.x)):
        assert answer.x == pytest.approx(car["x"], rel=0.001)
        assert answer.y == pytest.approx(sign * car["y"], abs=0.01)
        assert math.remainder(answer.heading - sign * car["heading"], 2 * math.pi) == (
            pytest.approx(0.0, abs=0.01))


def test_cars_that_can_hardly_be_seen_are_not_taught():
    hidden = [CARS[0] | {"pixels": 3}, CARS[0] | {"x": 200.0}, CARS[0] | {"x": 5.0, "y": 30.0}]
    assert wanted_answer(hidden, False)[7].sum() == 0
    half_visible = CARS[0] | {"x": 5.0, "y": 4.8}  # its middle is just outside the picture
    assert wanted_answer([half_visible], False)[7].sum() == 1


def test_changed_pictures_are_still_pictures():
    random = np.random.default_rng(0)
    picture = random.integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
    for mirrored in (False, True):
        changed = change(picture, mirrored, random)
        assert changed.shape == picture.shape
        assert 0 <= changed.min() and changed.max() <= 255


def test_exam_gives_full_marks_only_for_right_answers():
    pictures = [cv2.imencode(".jpg", np.zeros((HEIGHT, WIDTH, 3), np.uint8))[1]] * 3
    right = [FoundCar(car["x"], car["y"], car["heading"], 0.05, 0.9) for car in CARS]
    marks, wrong, _ = exam.test(lambda picture: right, pictures, [CARS] * 3)
    assert wrong == 0 and all(mark.found == mark.placed == mark.there
                                  for mark in marks.values())
    assert exam.share_placed((marks, wrong, 0.0)) == 1.0

    aside = [replace(car, y=car.y + 0.6 * car.x) for car in right]
    marks, wrong, _ = exam.test(lambda picture: aside, pictures, [CARS] * 3)
    assert wrong == 3 and exam.share_placed((marks, wrong, 0.0)) == 0.0
    marks, wrong, _ = exam.test(lambda picture: [], pictures, [CARS] * 3)
    assert wrong == 0 and exam.share_placed((marks, wrong, 0.0)) == 0.0


def test_pictures_are_loaded_with_their_cars(tmp_path):
    cv2.imwrite(str(tmp_path / "7_0010.jpg"), np.full((HEIGHT, WIDTH, 3), 90, np.uint8))
    (tmp_path / "7.json").write_text(json.dumps([{"picture": "7_0010.jpg", "cars": CARS}]),
                                     encoding="utf-8")
    pictures, cars = load(tmp_path)
    assert len(pictures) == 1 and cars == [CARS]
    assert open_up(pictures[0]).shape == (HEIGHT, WIDTH, 3)
    with pytest.raises(ValueError, match="no training pictures"):
        load(tmp_path / "empty")


def test_the_network_reads_a_picture(finder):
    picture = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
    found = finder.find(picture)
    assert all(car.x > FORWARDS and 0 < car.score <= 1 for car in found)
    drawn = annotate(picture, [FoundCar(20.0, 2.0, 0.0, 0.05, 0.9)])
    assert drawn.shape == (2 * HEIGHT, 2 * WIDTH, 3) and (drawn != 128).any()


def test_training_makes_a_network_that_can_be_used(tmp_path):
    pytest.importorskip("torch", reason="PyTorch is only needed for training")
    pytest.importorskip("onnx", reason="PyTorch is only needed for training")
    from apex.learning.training import train
    random = np.random.default_rng(0)
    records = []
    for number in range(16):
        name = f"1_{number:04d}.jpg"
        cv2.imwrite(str(tmp_path / name), random.integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8))
        records.append({"picture": name, "cars": CARS})
    (tmp_path / "1.json").write_text(json.dumps(records), encoding="utf-8")
    train(tmp_path, tmp_path / "new.onnx", rounds=1, minutes=1.0)
    CarFinder(tmp_path / "new.onnx").find(random.integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8))


def _can_draw() -> bool:
    try:
        launch.python()
    except ValueError:
        return False
    return sys.platform == "win32" or bool(os.environ.get("DISPLAY"))


@pytest.mark.skipif(not _can_draw(), reason="needs MetaDrive and a screen")
def test_the_car_drives_by_camera():
    scenario = replace(scenarios.load("traffic"), time_limit=6.5)
    run = launch.execute(scenario, 3100, "traffic", "camera")
    assert run.outcome == "time limit" and run.sensors == "camera"
    data = runner.columns(run.rows)
    # It overtakes the car in front, and is in the middle of the new lane at the end.
    assert data["lane"][0] == 2 and data["lane"][-1] == 1
    assert abs(data["lateral_error"][-1]) < 0.3 and data["speed"][-1] > 5.0
    ahead = [len(cars) for cars in run.seen[40:]]
    assert max(ahead) >= 1  # it knows about other cars


def _fake_drive(case: tuple) -> dict:
    name, file = case
    with open(file, "a") as log:
        log.write(name)
    if name == "c" and open(file).read() == "abc":
        raise RuntimeError("the computer went to sleep")
    return {"passed": name != "b", "name": name, "gap": float("inf"), "speed": 0.1 + 0.2}


def test_a_long_evaluation_continues_after_a_break(tmp_path):
    log, software = tmp_path / "log.txt", tmp_path / "software.py"
    software.write_text("version 1")
    cases = {name: (name, str(log)) for name in "abcd"}

    def evaluate() -> list[dict]:
        diary = Diary(tmp_path / "diary.jsonl", [software])
        return run_with_diary(_fake_drive, cases, diary)

    with pytest.raises(RuntimeError):
        evaluate()
    with (tmp_path / "diary.jsonl").open("a") as file:
        file.write('\n{"version": "half a li')
    log.write_text("")
    records = evaluate()
    assert log.read_text() == "cd"  # a and b were not driven again, although b had failed
    assert [r["name"] for r in records] == list("abcd")
    assert [r["passed"] for r in records] == [True, False, True, True]
    assert records[0] == _fake_drive(("a", str(tmp_path / "other")))

    software.write_text("version 2")
    log.write_text("again: ")
    evaluate()
    assert log.read_text() == "again: abcd"  # results of other software do not count


INSIDE_METADRIVE = """
import math, numpy as np
from apex.interfaces import Command, TrafficState
from apex.world3d.backend import Window3D
from apex.world3d.camera import CameraSimulator
from apex.world3d.scenarios import load
simulator = CameraSimulator(labels=True)
simulator.reset(load("traffic"), 3100)
engine, draw = simulator.env.engine, simulator.env.engine.graphicsEngine.renderFrame

# The orange frames are for people. Would our car's own camera see one right in front of it?
before = simulator.picture().astype(int).copy()
x, y = simulator.car.position
h = simulator.heading
ahead = TrafficState(1, x + 12 * math.cos(h), y + 12 * math.sin(h), h, 0.0)
Window3D(simulator)._draw_boxes(engine, (ahead,))
draw()
print("FRAMES", np.abs(simulator.picture().astype(int) - before).max())

# Brake hard: the car dips, the camera must not.
for _ in range(6):
    simulator.step(Command(-5.0, 0.0))
camera = engine.get_sensor("picture").get_cam()
print("TILT", abs(math.degrees(simulator.car.pitch)), abs(camera.getP(engine.render)))

# On this road some cars are behind a hill at the start. They must not count as visible.
simulator.reset(load("busy"), 3003)
engine, draw = simulator.env.engine, simulator.env.engine.graphicsEngine.renderFrame
draw()
large = lambda: {car["id"] for car in simulator.visible_cars() if car["pixels"] >= 30}
labelled = large()
engine.get_sensor("labels").get_cam().node().clearTagState("land")  # as MetaDrive does it
draw()
through_hills = large()
print("HILLS", len(labelled), len(through_hills), labelled < through_hills)
simulator.close()
"""


@pytest.mark.skipif(not _can_draw(), reason="needs MetaDrive and a screen")
def test_the_cameras_are_honest():
    """Level, blind to our orange frames, and without labels for cars behind a hill."""
    done = subprocess.run([launch.python(), "-c", INSIDE_METADRIVE], env=launch.surroundings(),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    results = dict(line.split(" ", 1) for line in done.stdout.splitlines()
                   if line.startswith(("FRAMES", "TILT", "HILLS")))
    assert int(results["FRAMES"]) == 0, done.stderr[-2000:]
    car, camera = map(float, results["TILT"].split())
    assert car > 0.5 > 0.25 > camera
    labelled, through_hills, fewer = results["HILLS"].split()
    assert fewer == "True" and int(labelled) >= 3, results["HILLS"]


WHO_SEES_WHAT = """
from dataclasses import replace
from types import SimpleNamespace
from apex.carfinder import FoundCar
from apex.interfaces import DetectedVehicle
from apex.sensors import SENSORS
from apex.world3d.eyes import CameraSuite

class Camera:
    def __init__(self, cars): self.cars = cars
    def picture(self): return None
    def find(self, picture): return [FoundCar(x, y, 0.0, 0.02, 0.9) for x, y in self.cars]

perfect = replace(SENSORS["normal"], missed_near=0.0, missed_far=0.0, false_alarms=0.0)
state = SimpleNamespace(speed=10.0, sideways_speed=0.0)
corner, ahead = (5.5, 4.0), (30.0, 0.0)
for name, car, found in (("corner_not_found", corner, False), ("corner_found", corner, True),
                         ("ahead_not_found", ahead, False), ("ahead_found", ahead, True),
                         ("beside", (0.0, 4.0), False)):
    camera = Camera([car] if found else [])
    suite = CameraSuite(perfect, 1, camera, camera)
    truth = SimpleNamespace(vehicles=(DetectedVehicle(1, *car, 10.0, 0.0, 0.0),))
    times = {len(suite._detect(truth, state)) for _ in range(100)}
    print("SEES", name, *sorted(times))
"""


def _has_metadrive() -> bool:
    try:
        return bool(launch.python())
    except ValueError:
        return False


@pytest.mark.skipif(not _has_metadrive(), reason="needs MetaDrive")
def test_no_car_is_invisible_to_all_sensors_and_none_is_seen_twice():
    done = subprocess.run([launch.python(), "-c", WHO_SEES_WHAT], env=launch.surroundings(),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    sees = dict(line.split(" ", 2)[1:] for line in done.stdout.splitlines()
                if line.startswith("SEES"))
    assert sees == {
        "corner_not_found": "1",  # next to our front bumper, cut off by the picture's edge
        "corner_found": "1",
        "ahead_not_found": "0",  # the camera must find it alone; the other sensors do not help
        "ahead_found": "1",
        "beside": "1",
    }, done.stderr[-2000:]


@pytest.mark.skipif(not _can_draw(), reason="needs MetaDrive and a screen")
def test_staged_pictures_show_a_car_right_in_front(tmp_path):
    """Our careful driver never gets that close, so the network would not learn it."""
    assert launch.make_pictures(tmp_path, 1500, 8) == 0
    records = json.loads((tmp_path / "1500.json").read_text())
    assert len(records) == 8 and all((tmp_path / r["picture"]).is_file() for r in records)
    staged = [r for r in records if "close" in r["picture"]]
    normal = [r for r in records if "close" not in r["picture"]]

    def in_front(record: dict) -> set[int]:
        return {car["id"] for car in record["cars"]
                if car["x"] < 22.0 and abs(car["y"]) < 2.5 and car["pixels"] > 100}

    assert staged and all(in_front(record) for record in staged)
    # Afterwards the car is back in its place.
    assert not any(in_front(record) for record in normal)


SHOWREEL = """
import sys, tomllib
from dataclasses import replace
from pathlib import Path
from apex.carfinder import INCLUDED
from apex.world3d import scenarios, showreel
config, video, limit = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
real = scenarios.load
showreel.load = lambda name: replace(real(name), time_limit=limit)
showreel.main(str(config), str(INCLUDED), str(video))
"""


@pytest.mark.skipif(not _can_draw(), reason="needs MetaDrive and a screen")
@pytest.mark.parametrize(("time_limit", "works"), ((5.0, True), (0.5, False)))
def test_showreel_is_made_only_if_the_scene_happens(tmp_path, time_limit, works):
    """A drive that ends early, for example with a crash, must not get a caption like this."""
    config, video = tmp_path / "reel.toml", tmp_path / "reel.mp4"
    config.write_text("""
        scenes = [{scenario = "traffic", seed = 3100, from = 0.4, to = 0.8, caption = ["Look"]}]
        ending = [{big = "0", small = "collisions"}]
    """, encoding="utf-8")
    done = subprocess.run([launch.python(), "-c", SHOWREEL, config, video, str(time_limit)],
                          env=launch.surroundings(), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    assert video.is_file() == works, done.stderr[-2000:]
    if works:
        film = cv2.VideoCapture(str(video))
        assert (film.get(cv2.CAP_PROP_FRAME_WIDTH), film.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (
            1080, 1350)
        assert film.get(cv2.CAP_PROP_FRAME_COUNT) == 9 + 80  # the scene and the ending
    else:
        assert "before the scene was over" in done.stderr
