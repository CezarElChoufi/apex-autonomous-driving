"""Puts a camera on our car in MetaDrive. Runs only in MetaDrive's own environment.

For training there is a second, invisible camera that sees every car in a colour of its own.
It tells which cars can really be seen, and is never used for driving.
"""

from __future__ import annotations

import math

import numpy as np
from metadrive.component.sensors.instance_camera import InstanceCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.obs.observation_base import DummyObservation

from apex.carfinder import FOCAL, FORWARDS, HEIGHT, UP, VIEW, WIDTH
from apex.interfaces import Observation
from apex.world3d.backend import MetaDriveSimulator

SMALLEST = 6  # pixels of a car that count as visible


class CameraSimulator(MetaDriveSimulator):
    def __init__(self, window: bool = False, labels: bool = False):
        super().__init__(window)
        self.cameras = {"picture": (RGBCamera, WIDTH, HEIGHT)}
        if labels:
            self.cameras["labels"] = (InstanceCamera, WIDTH, HEIGHT)

    def _adjust(self, settings: dict) -> dict:
        car = settings["vehicle_config"] | {"image_source": "picture"}
        return settings | {"image_observation": True, "sensors": self.cameras,
                           "agent_observation": DummyObservation, "vehicle_config": car}

    def reset(self, scenario, seed: int) -> Observation:
        observation = super().reset(scenario, seed)
        upright = 2 * math.degrees(math.atan(HEIGHT / 2 / FOCAL))
        for name in self.cameras:
            camera = self.env.engine.get_sensor(name)
            camera.get_lens().setFov(VIEW, upright)
            camera.track(self.car.origin, (0.0, FORWARDS, UP), (0.0, 0.0, 0.0))
        self.env.engine.graphicsEngine.renderFrame()
        return observation

    def picture(self) -> np.ndarray:
        """What the camera sees now: blue, green and red, from 0 to 255."""
        return self.env.engine.get_sensor("picture").get_rgb_array_cpu()

    def visible_cars(self) -> list[dict]:
        """The truth about every car that can be seen in the picture, for training and tests."""
        colours = self.env.engine.get_sensor("labels").get_rgb_array_cpu().astype(int)
        known = {car["id"]: car for car in self.others}
        cos, sin = math.cos(self.heading), math.sin(self.heading)
        found = []
        for car in self.env.engine.traffic_manager.vehicles:
            truth = known.get(self.numbers.get(car.id))
            if car is self.car or truth is None:
                continue
            colour = np.round(np.array(self.env.engine.id_c[car.id][::-1]) * 255)
            pixels = int((np.abs(colours - colour).max(axis=-1) <= 2).sum())
            if pixels >= SMALLEST:
                dx, dy = truth["x"] - self.car.position[0], truth["y"] - self.car.position[1]
                found.append({"x": float(cos * dx + sin * dy), "y": float(cos * dy - sin * dx),
                              "heading": truth["heading"] - self.heading, "pixels": pixels})
        return found
