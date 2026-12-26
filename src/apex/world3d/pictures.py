"""Makes labelled camera pictures to train and test our network.

    python -m apex.world3d.pictures FOLDER FIRST_ROAD PICTURES [EVERY]

Our own driver drives along random roads. The camera takes a picture twice per second, and
the simulator writes down which cars can be seen in it and exactly where they are. Nobody
has to label anything by hand. Runs in MetaDrive's environment.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

from apex.loop import drive
from apex.world3d.camera import CameraSimulator
from apex.world3d.scenarios import load

ROADS = ("busy", "traffic", "ramps")  # taking turns
EVERY = 10  # steps between two pictures: half a second


class Enough(Exception):
    """All pictures are made."""


class Photographer:
    """Watches a drive as a window would, and takes a picture now and then."""

    def __init__(self, simulator: CameraSimulator, folder: Path, road: int, wanted: int,
                 every: int):
        self.simulator, self.folder, self.road = simulator, folder, road
        self.wanted, self.every = wanted, every
        self.steps, self.records, self.screens = 0, [], None

    def show(self, row, traffic, seen) -> None:
        engine = self.simulator.env.engine
        if self.screens is None:
            self.screens = [s for s in engine.graphicsEngine.getWindows() if s.isActive()]
        if self.steps and self.steps % self.every == 0:
            name = f"{self.road}_{self.steps:04d}.jpg"
            cv2.imwrite(str(self.folder / name), self.simulator.picture(),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            motion = {key: row[key] for key in ("speed", "acceleration", "yaw_rate")}
            self.records.append(
                {"picture": name, "cars": self.simulator.visible_cars(), "motion": motion})
            if len(self.records) >= self.wanted:
                raise Enough
        self.steps += 1
        for screen in self.screens:  # draw only what will be saved
            screen.setActive(self.steps % self.every == 0)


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
