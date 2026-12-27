"""Makes labelled camera pictures to train and test our network.

    python -m apex.world3d.pictures FOLDER FIRST_ROAD PICTURES [EVERY]

Our own driver drives along random roads. The camera takes a picture twice per second, and
the simulator writes down which cars can be seen in it and exactly where they are. Nobody
has to label anything by hand. Runs in MetaDrive's environment.

Our driver keeps its distance. So its pictures hardly ever show a car close in front of us,
and a network trained only on them does not recognise the most dangerous situation. That is
why every picture is followed by a staged one: another car is put right in front of us for
that one moment.
"""

from __future__ import annotations

import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from apex.loop import drive
from apex.world3d.camera import CameraSimulator
from apex.world3d.scenarios import load

ROADS = ("busy", "traffic", "ramps")  # taking turns
EVERY = 10  # steps between two pictures: half a second
STAGED_GAP = (0.5, 13.0)  # m between the two cars in a staged picture
STAGED_ASIDE = 2.2  # m from our middle, at most


class Enough(Exception):
    """All pictures are made."""


class Photographer:
    """Watches a drive as a window would, and takes a picture now and then."""

    def __init__(self, simulator: CameraSimulator, folder: Path, road: int, wanted: int,
                 every: int):
        self.simulator, self.folder, self.road = simulator, folder, road
        self.wanted, self.every = wanted, every
        self.steps, self.records, self.screens = 0, [], None
        self.random = np.random.default_rng([road, 11])

    def show(self, row, traffic, seen) -> None:
        engine = self.simulator.env.engine
        if self.screens is None:
            self.screens = [s for s in engine.graphicsEngine.getWindows() if s.isActive()]
        if self.steps and self.steps % self.every == 0:
            motion = {key: row[key] for key in ("speed", "acceleration", "yaw_rate")}
            self._save(f"{self.road}_{self.steps:04d}", motion)
            if self.every == EVERY:  # not when every step of a drive is recorded
                with self._car_in_front() as staged:
                    if staged:
                        self._save(f"{self.road}_{self.steps:04d}_close", motion)
        self.steps += 1
        for screen in self.screens:  # draw only what will be saved
            screen.setActive(self.steps % self.every == 0)


    def _save(self, name: str, motion: dict) -> None:
        cv2.imwrite(str(self.folder / f"{name}.jpg"), self.simulator.picture(),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.records.append({"picture": f"{name}.jpg", "cars": self.simulator.visible_cars(),
                             "motion": motion})
        if len(self.records) >= self.wanted:
            raise Enough

    @contextmanager
    def _car_in_front(self):
        """Put some car close in front of us, only while the picture is taken."""
        simulator, random = self.simulator, self.random
        own, known = simulator.car, {car["id"]: car for car in simulator.others}
        cars = [car for car in simulator.env.engine.traffic_manager.vehicles
                if car is not own and simulator.numbers.get(car.id) in known]
        if not cars:
            yield False
            return
        car = cars[random.integers(len(cars))]
        truth = known[simulator.numbers[car.id]]
        ahead = (own.LENGTH + car.LENGTH) / 2 + random.uniform(*STAGED_GAP)
        aside = random.uniform(-STAGED_ASIDE, STAGED_ASIDE)
        # Mostly along the road, sometimes in the middle of a lane change.
        turned = math.radians(random.normal(0.0, 3.0 if random.random() < 0.6 else 15.0))
        heading = simulator.heading
        x = own.position[0] + ahead * math.cos(heading) - aside * math.sin(heading)
        y = own.position[1] + ahead * math.sin(heading) + aside * math.cos(heading)
        if any(math.hypot(other["x"] - x, other["y"] - y) < (other["length"] + car.LENGTH) / 2 + 0.5
               for other in known.values() if other is not truth):
            yield False  # there is a car already
            return
        place, before = car.origin.getTransform(), dict(truth)
        try:
            car.set_position((x, y))
            car.set_heading_theta(heading + turned)
            truth.update(x=float(x), y=float(y), heading=float(heading + turned))
            simulator.env.engine.graphicsEngine.renderFrame()
            yield True
        finally:
            car.origin.setTransform(place)
            truth.update(before)


def main(folder: str, first_road: str, pictures: str, every: str = str(EVERY)) -> None:
    target, road, wanted = Path(folder), int(first_road), int(pictures)
    target.mkdir(parents=True, exist_ok=True)
    made, started = 0, time.perf_counter()
    simulator = CameraSimulator(labels=True)
    while made < wanted:
        labels = target / f"{road}.json"
        if labels.is_file():  # made earlier; so an interrupted run can simply be started again
            made += len(json.loads(labels.read_text(encoding="utf-8")))
            road += 1
            continue
        photographer = Photographer(simulator, target, road, wanted - made, int(every))
        try:
            drive(simulator, load(ROADS[road % len(ROADS)]), road, "traffic", "normal", True,
                  photographer)
        except Enough:
            pass
        labels.write_text(json.dumps(photographer.records), encoding="utf-8")
        made += len(photographer.records)
        road += 1
        minutes = (time.perf_counter() - started) / 60
        print(f"{made} of {wanted} pictures after {minutes:.0f} min", flush=True)
    simulator.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
