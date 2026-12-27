"""Puts a camera on our car in MetaDrive. Runs only in MetaDrive's own environment.

The car's nose dips when it brakes and rises when it speeds up. For a car 40 m ahead, half a
degree of tilt changes the estimated distance by a quarter. So the picture is stabilised, as
in a phone: a motion sensor, with a small error, measures the tilt and the camera makes up for
it.

For training there is a second, invisible camera that sees every car in a colour of its own.
It tells which cars can really be seen, and is never used for driving. MetaDrive raises the
hills only while drawing, with a small program on the graphics card, and its label camera
leaves that out. Cars behind a hill would then count as visible, so we put the hills back.
"""

from __future__ import annotations

import math
from pathlib import Path

import metadrive
import numpy as np
from metadrive.component.sensors.instance_camera import InstanceCamera
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.constants import CameraTagStateKey, CamMask
from metadrive.obs.observation_base import DummyObservation
from panda3d.core import RenderState, Shader, ShaderAttrib

from apex.carfinder import FOCAL, FORWARDS, HEIGHT, UP, VIEW, WIDTH
from apex.interfaces import STEP, Command, Observation
from apex.world3d.backend import MetaDriveSimulator

SMALLEST = 6  # pixels of a car that count as visible
TILT_ERROR = 0.06  # degrees, of the motion sensor; it changes slowly
TILT_TIME = 2.0  # s over which that error changes
JUST_BEFORE_DRAWING = 45  # in the order of MetaDrive's tasks; drawing is number 50
RAISE_HILLS = Path(metadrive.__file__).parent / "shaders" / "terrain.vert.glsl"
ALL_BLACK = "#version 330\nout vec4 color;\nvoid main() { color = vec4(0, 0, 0, 1); }\n"


class FilmCamera(RGBCamera):
    """Films from behind our car, for videos. Like the window, it shows the orange frames."""

    CAM_MASK = CamMask.MainCam
    BEHIND, ABOVE, DOWN = 9.5, 3.6, -8.0  # m, m, degrees
    SMOOTH = 0.12  # share of a turn that it follows per step


class CameraSimulator(MetaDriveSimulator):
    def __init__(self, window: bool = False, labels: bool = False,
                 film: tuple[int, int] | None = None):
        """`film` is the size of the video picture, if there is to be one."""
        super().__init__(window)
        self.cameras = {"picture": (RGBCamera, WIDTH, HEIGHT)}
        if labels:
            self.cameras["labels"] = (InstanceCamera, WIDTH, HEIGHT)
        self.film = film

    def _adjust(self, settings: dict) -> dict:
        car = settings["vehicle_config"] | {"image_source": "picture"}
        sensors = self.cameras | ({"film": (FilmCamera, *self.film)} if self.film else {})
        return settings | {"image_observation": True, "sensors": sensors,
                           "agent_observation": DummyObservation, "vehicle_config": car}

    def reset(self, scenario, seed: int) -> Observation:
        observation = super().reset(scenario, seed)
        if "llvmpipe" in self.env.engine.win.getGsg().getDriverRenderer():
            # Without a graphics card, the sun's shadows come out wrong: everything is dark.
            self.env.engine.render.set_shader_inputs(use_pssm=False)
        upright = 2 * math.degrees(math.atan(HEIGHT / 2 / FOCAL))
        for name in self.cameras:
            camera = self.env.engine.get_sensor(name)
            camera.get_lens().setFov(VIEW, upright)
            camera.track(self.car.origin, (0.0, FORWARDS, UP), (0.0, 0.0, 0.0))
        if "labels" in self.cameras:
            self._put_hills_in_front_of_cars()
        self.random = np.random.default_rng([seed, 7])
        self.tilt_error = self.random.normal(0.0, TILT_ERROR)
        if self.film:
            self.env.engine.get_sensor("film").get_cam().reparentTo(self.env.engine.render)
            self.film_direction = self.heading
        self.env.engine.taskMgr.add(self._stabilise, "stabilise", sort=JUST_BEFORE_DRAWING)
        self.env.engine.taskMgr.step()
        return observation

    def _put_hills_in_front_of_cars(self) -> None:
        """Draw the land in the label camera with its real height, and black."""
        program = Shader.make(Shader.SL_GLSL, RAISE_HILLS.read_text(encoding="utf-8"), ALL_BLACK)
        # The label camera switches all such programs off with priority 1.
        black = RenderState.make(ShaderAttrib.make(program), 2)
        self.env.engine.terrain.mesh_terrain.setTag(CameraTagStateKey.ID, "land")
        labels = self.env.engine.get_sensor("labels").get_cam().node()
        labels.setTagState("land", black)

    def step(self, command: Command) -> Observation:
        keep = math.exp(-STEP / TILT_TIME)
        self.tilt_error = keep * self.tilt_error + self.random.normal(
            0.0, TILT_ERROR * math.sqrt(1 - keep**2))
        return super().step(command)

    def _stabilise(self, task):
        """Hold the cameras level, apart from the error of the motion sensor."""
        world = self.env.engine.render
        direction = self.car.origin.getH(world)
        for name in self.cameras:
            self.env.engine.get_sensor(name).get_cam().setHpr(world, direction, self.tilt_error, 0)
        if self.film:
            self._follow()
        return task.cont

    def _follow(self) -> None:
        """Move the film camera along behind our car, turning a little later than the car."""
        turn = math.remainder(float(self.car.heading_theta) - self.film_direction, 2 * math.pi)
        self.film_direction += FilmCamera.SMOOTH * turn
        x, y = self.car.position
        camera = self.env.engine.get_sensor("film").get_cam()
        camera.setPos(x - FilmCamera.BEHIND * math.cos(self.film_direction),
                      y - FilmCamera.BEHIND * math.sin(self.film_direction), FilmCamera.ABOVE)
        # In Panda3D, direction 0 is to the north; here it is to the east.
        camera.setHpr(math.degrees(self.film_direction) - 90.0, FilmCamera.DOWN, 0.0)

    def film_picture(self) -> np.ndarray:
        return self.env.engine.get_sensor("film").get_rgb_array_cpu()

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
                              "heading": truth["heading"] - self.heading, "pixels": pixels,
                              "id": truth["id"], "speed": truth["speed"]})
        return found
