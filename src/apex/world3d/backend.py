"""MetaDrive as a simulator for our driver. Runs only in MetaDrive's own environment.

MetaDrive supplies the roads, the vehicle physics, the other cars with their drivers, and
the picture. It uses the same axes as this project: x forward, y to the left. Its built-in
driving policies steer the other cars but never ours.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
from direct.gui.OnscreenText import OnscreenText
from metadrive import MetaDriveEnv
from metadrive.component.road_network import Road
from metadrive.constants import CamMask
from metadrive.policy.idm_policy import IDMPolicy
from panda3d.core import LineSegs, TextNode, loadPrcFileData

from apex.actuators import Actuators
from apex.interfaces import (CAR_LENGTH, CAR_WIDTH, LANE_WIDTH, STEP, Command, DetectedVehicle,
                             Lane, Observation, TrafficState, VehicleState)
from apex.world3d.pedals import Pedals
from apex.world3d.scenarios import World3DScenario

LANES = 3
WINDOW = (1200, 675)  # pixels
VIEW_AHEAD, VIEW_BEHIND = 150.0, 100.0
POINT_SPACING = 2.0
FINISH = 15.0  # m before the end of the road
FREE_AT_START = 25.0  # m around our car
PLACES = 15.0  # m between the places where a car may start
NEARBY = 10.0  # m along the road that no car can drive in one step
# MetaDrive's drivers stab the brakes for a single step when they first notice a car. What
# counts for the driver behind us is how hard they brake on average over half a second.
BRAKING_STEPS = 10
IN_THE_WAY = CAR_WIDTH - 0.2  # m sideways between two cars that would touch


class MetaDriveSimulator:
    """Implements the `Simulator` interface of `apex.interfaces`."""

    def __init__(self, window: bool = False):
        self.window = window
        self.env = None

    def reset(self, scenario: World3DScenario, seed: int) -> Observation:
        self.close()
        self.scenario = scenario
        random = np.random.default_rng([seed, 6])
        lane, speed = int(random.integers(LANES)), float(random.uniform(*scenario.start_speed))
        loadPrcFileData("", "sync-video 0")
        settings = {
            "map_config": {"type": "block_sequence", "config": scenario.blocks,
                           "lane_width": LANE_WIDTH, "lane_num": LANES},
            "num_scenarios": 1, "start_seed": seed,
            "traffic_density": 0.0,  # `_add_traffic` does it: MetaDrive would add hardly any here
            "physics_world_step_size": STEP / 2, "decision_repeat": 2, "horizon": None,
            "log_level": logging.ERROR, "use_render": self.window, "window_size": WINDOW,
            "show_logo": False, "show_interface": False, "show_fps": False,
            "vehicle_config": {
                "spawn_lane_index": (">", ">>", lane), "spawn_velocity": [speed, 0.0],
                "spawn_velocity_car_frame": True, "show_navi_mark": False,
                # Our car has its own sensors; MetaDrive's would only cost time.
                "lidar": {"num_lasers": 0, "distance": 0, "num_others": 0}}}
        self.env = MetaDriveEnv(self._adjust(settings))
        self.env.reset(seed=seed)
        if self.window:
            self.env.engine.force_fps.disable()  # `Window3D` keeps the time
        self.car = self.env.agent
        self.wheelbase = float(self.car.FRONT_WHEELBASE + self.car.REAR_WHEELBASE)
        self._survey_the_road()
        self._add_traffic(random)

        self.actuators, self.pedals = Actuators(), Pedals()
        self.steps, self.numbers = 0, {}
        self.places: dict[str, float] = {}  # progress of every car, by its name in MetaDrive
        self.progress, self.right = 0.0, 0.0
        self.speeds: dict[str, list[float]] = {}  # of every other car, in its latest steps
        self.acceleration = self.yaw_rate = 0.0
        self.speed, self.heading = self._forward_speed(), float(self.car.heading_theta)
        self._look()
        return self._observe()

    def step(self, command: Command) -> Observation:
        self.actuators.update(command)
        pedal = self.pedals.press(self.actuators.acceleration, self.acceleration, self.speed)
        steering = self.actuators.steering / math.radians(self.car.max_steering)
        self.env.step([steering, pedal])
        self.steps += 1
        speed, heading = self._forward_speed(), float(self.car.heading_theta)
        self.acceleration = (speed - self.speed) / STEP
        self.yaw_rate = _wrap(heading - self.heading) / STEP
        self.speed, self.heading = speed, heading
        self._look()
        return self._observe()

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    # Preparing

    def _adjust(self, settings: dict) -> dict:
        """Lets a simulator with more equipment, such as a camera, add its settings."""
        return settings

    def _add_traffic(self, random: np.random.Generator) -> None:
        """Put cars on every road that leads our way, ramps included.

        MetaDrive's own driver steers them. It keeps its distance and overtakes, but it
        does not slow down for bends, so the scenario must not make them too fast.
        """
        manager = self.env.engine.traffic_manager
        for start, ends in self.env.current_map.road_network.graph.items():
            for end, lanes in ends.items():
                if Road(start, end).is_negative_road():
                    continue  # the other side of the road
                for lane in lanes:
                    for along in np.arange(PLACES / 2, lane.length - PLACES / 2, PLACES):
                        chosen, speed = random.random(), random.uniform(
                            *self.scenario.traffic_speed)
                        if chosen >= self.scenario.traffic or math.dist(
                                lane.position(along, 0.0), self.car.position) < FREE_AT_START:
                            continue
                        car = manager.spawn_object(manager.random_vehicle_type(), vehicle_config={
                            "spawn_lane_index": lane.index, "spawn_longitude": float(along),
                            "spawn_velocity": [float(speed), 0.0],
                            "spawn_velocity_car_frame": True, "show_navi_mark": False})
                        policy = manager.add_policy(
                            car.id, IDMPolicy, car, int(random.integers(2**31)))
                        policy.NORMAL_SPEED = policy.target_speed = float(speed) * 3.6  # km/h
                        manager._traffic_vehicles.append(car)

    def _survey_the_road(self) -> None:
        """The centre of our lanes along the whole route, as points beside each other."""
        graph, route = self.env.current_map.road_network.graph, self.car.navigation.checkpoints
        left, headings = [], []
        for start, end in zip(route, route[1:]):
            lane = graph[start][end][0]  # the leftmost lane
            for along in np.linspace(0.0, lane.length, max(2, round(lane.length)), False):
                left.append(lane.position(along, 0.0))
                headings.append(lane.heading_theta_at(along))
        left.append(lane.position(lane.length, 0.0))
        headings.append(lane.heading_theta_at(lane.length))
        points, headings = np.array(left, float), np.unwrap(np.array(headings, float))
        travelled = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
        self.length = float(travelled[-1])
        # Even spacing, and straight on before the start and after the end.
        stations = np.arange(-VIEW_BEHIND, self.length + VIEW_AHEAD + 50.0, POINT_SPACING)
        self.stations = stations
        inside = np.clip(stations, 0.0, self.length)
        self.headings = np.interp(inside, travelled, headings)
        beyond = (stations - inside)[:, None]
        forwards = np.column_stack([np.cos(self.headings), np.sin(self.headings)])
        self.to_the_right = np.column_stack([forwards[:, 1], -forwards[:, 0]])
        self.left_lane = np.column_stack([np.interp(inside, travelled, points[:, i])
                                          for i in (0, 1)]) + beyond * forwards
        self.forwards = forwards

    # Measuring

    def _forward_speed(self) -> float:
        return max(0.0, float(np.dot(self.car.velocity, self.car.heading)))

    def _locate(self, positions: np.ndarray, headings: np.ndarray, before: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
        """(progress, metres to the right of the leftmost lane) of each position.

        The road may bend back and pass close to itself. So it only looks near the progress
        `before`, or for a new car (nan) where the road runs in the car's direction.
        """
        offsets = positions[:, None, :] - self.left_lane[None, :, :]
        distance = np.einsum("nki,nki->nk", offsets, offsets)
        elsewhere = np.abs(self.stations[None, :] - before[:, None]) > NEARBY
        other_way = np.cos(self.headings[None, :] - headings[:, None]) < 0.5
        distance[np.where(np.isnan(before)[:, None], other_way, elsewhere)] = np.inf
        nearest = np.argmin(distance, axis=1)
        offset = offsets[np.arange(len(positions)), nearest]
        return (self.stations[nearest] + np.einsum("ni,ni->n", offset, self.forwards[nearest]),
                np.einsum("ni,ni->n", offset, self.to_the_right[nearest]))

    def _look(self) -> None:
        """Take the true state of all cars from MetaDrive."""
        others = [c for c in self.env.engine.traffic_manager.vehicles if c is not self.car]
        self.others, speeds = [], {}
        cars = [self.car, *others]
        positions = np.array([car.position for car in cars], float)
        progress, right = self._locate(
            positions, np.array([car.heading_theta for car in cars]),
            np.array([self.places.get(car.id, math.nan) for car in cars]))
        self.places = {car.id: float(place) for car, place in zip(cars, progress)}
        self.progress, self.right = float(progress[0]), float(right[0])
        for i, car in enumerate(others, start=1):
            number = self.numbers.setdefault(car.id, len(self.numbers) + 1)
            speed = float(np.linalg.norm(car.velocity))
            past = self.speeds.get(car.id) or [speed]
            speeds[car.id] = [*past, speed][-BRAKING_STEPS:]
            self.others.append({
                "id": number, "x": float(positions[i, 0]), "y": float(positions[i, 1]),
                "heading": float(car.heading_theta), "speed": speed,
                "acceleration": (speed - past[-1]) / STEP,
                "lasting": (speed - past[0]) / (len(past) * STEP),
                "progress": float(progress[i]), "right": float(right[i]),
                "length": float(car.LENGTH)})
        self.speeds = speeds

    @property
    def lane(self) -> int:
        return int(np.clip(round(self.right / LANE_WIDTH), 0, LANES - 1))

    @property
    def outcome(self) -> str | None:
        if self.car.crash_vehicle or self.car.crash_object or self.car.crash_building:
            return "collision"
        if not -0.5 <= self.right / LANE_WIDTH <= LANES - 0.5:
            return "left the road"
        if self.progress >= self.length - FINISH:
            return "completed"
        if self.steps * STEP >= self.scenario.time_limit:
            return "time limit"
        return None

    def _nearest(self, side: int, progress: float, right: float, but: int | None = None):
        """The closest car ahead (side 1) or behind (side -1) that is in the way."""
        found = [car for car in self.others if car["id"] != but
                 and side * (car["progress"] - progress) > 0
                 and abs(car["right"] - right) < IN_THE_WAY]
        return min(found, key=lambda car: abs(car["progress"] - progress), default=None)

    @property
    def state(self) -> VehicleState:
        lead_gap = lead_speed = math.nan
        lead = self._nearest(1, self.progress, self.right)
        if lead:
            lead_gap = lead["progress"] - self.progress - (lead["length"] + self.car.LENGTH) / 2
            lead_speed = lead["speed"]
        # Braking of the car behind is our fault only if it is close enough to react to us.
        follower = self._nearest(-1, self.progress, self.right)
        reacts = follower and self.progress - follower["progress"] < IDMPolicy.MAX_LONG_DIST
        caused = max(0.0, -follower["lasting"]) if reacts else 0.0
        velocity, heading = np.array(self.car.velocity, float), self.heading
        return VehicleState(
            time=self.steps * STEP, x=float(self.car.position[0]), y=float(self.car.position[1]),
            heading=heading, speed=self.speed, acceleration=self.acceleration,
            steering=self.actuators.steering,
            lateral_acceleration=self.speed * self.yaw_rate, yaw_rate=self.yaw_rate,
            sideways_speed=float(velocity @ (-math.sin(heading), math.cos(heading))),
            progress=self.progress, across=-self.right, lane=self.lane, lane_count=LANES,
            lateral_error=self.lane * LANE_WIDTH - self.right, traffic_count=len(self.others),
            lead_gap=float(lead_gap), lead_speed=float(lead_speed), braking_caused=float(caused))

    @property
    def traffic(self) -> tuple[TrafficState, ...]:
        return tuple(TrafficState(c["id"], c["x"], c["y"], c["heading"], c["speed"])
                     for c in self.others)

    def _observe(self) -> Observation:
        first, last = np.searchsorted(
            self.stations, [self.progress - VIEW_BEHIND, self.progress + VIEW_AHEAD])
        lanes = tuple(Lane(self._to_car_axes(
            self.left_lane[first:last] + k * LANE_WIDTH * self.to_the_right[first:last]))
            for k in range(LANES))
        vehicles = []
        for car in self.others:
            (x, y), = self._to_car_axes(np.array([[car["x"], car["y"]]]))
            if -VIEW_BEHIND <= x <= VIEW_AHEAD and abs(y) < VIEW_AHEAD:
                turned = car["heading"] - self.heading
                vehicles.append(DetectedVehicle(
                    car["id"], float(x), float(y), car["speed"] * math.cos(turned),
                    car["speed"] * math.sin(turned), car["acceleration"]))
        return Observation(self.speed, self.scenario.target_speed, lanes, self.lane,
                           tuple(vehicles))

    def _to_car_axes(self, positions: np.ndarray) -> np.ndarray:
        cos, sin = math.cos(self.heading), math.sin(self.heading)
        return (positions - np.array(self.car.position, float)) @ np.array([[cos, -sin],
                                                                           [sin, cos]])

    @property
    def scene(self) -> dict:
        """The road seen from above, for the dashboard."""
        inside = (self.stations >= -20.0) & (self.stations <= self.length + 20.0)

        def line(lanes: float) -> list[list[float]]:
            points = self.left_lane + (lanes - 0.5) * LANE_WIDTH * self.to_the_right
            return np.round(points[inside], 2).tolist()

        return {"ground": "grass",
                "areas": [{"kind": "asphalt", "points": line(0) + line(LANES)[::-1]}],
                "lines": [{"kind": "edge", "points": line(side)} for side in (0, LANES)]
                + [{"kind": "divider", "points": line(lane)} for lane in range(1, LANES)]}

    @property
    def graphics(self) -> str | None:
        window = self.env.engine.win if self.window else None
        return window.getGsg().getDriverRenderer() if window else None


class Window3D:
    """Adds our driver's view to MetaDrive's window and keeps it at normal speed."""

    BELIEVED = (1.0, 0.35, 0.0, 1.0)
    HEIGHT = 1.5  # m

    def __init__(self, simulator: MetaDriveSimulator):
        self.simulator = simulator
        self.words = self.boxes = None
        self.next_step = None

    def show(self, row: dict, traffic, seen) -> None:
        engine = self.simulator.env.engine
        if self.words is None:
            self.words = OnscreenText(
                parent=engine.a2dTopLeft, pos=(0.05, -0.1), scale=0.055, align=TextNode.ALeft,
                fg=(1, 1, 1, 1), bg=(0.08, 0.09, 0.11, 0.75), mayChange=True)
        gap = "-" if math.isnan(row["lead_gap"]) else f"{row['lead_gap']:.0f} m"
        self.words.setText(
            f" {row['reason']} \n {row['speed'] * 3.6:.0f} km/h, target "
            f"{row['chosen_speed'] * 3.6:.0f} km/h \n gap ahead {gap} \n {row['time']:.1f} s \n"
            " orange: where our car \n believes the others are ")
        self._draw_boxes(engine, seen)
        now = time.perf_counter()
        self.next_step = max(now, (self.next_step or now) + STEP)
        time.sleep(self.next_step - now)

    def _draw_boxes(self, engine, cars: tuple[TrafficState, ...]) -> None:
        if self.boxes is not None:
            self.boxes.removeNode()
        lines = LineSegs()
        lines.setThickness(2.5)
        lines.setColor(*self.BELIEVED)
        for car in cars:
            cos, sin = math.cos(car.heading), math.sin(car.heading)
            corners = [(car.x + cos * a - sin * b, car.y + sin * a + cos * b) for a, b in (
                (CAR_LENGTH / 2, CAR_WIDTH / 2), (CAR_LENGTH / 2, -CAR_WIDTH / 2),
                (-CAR_LENGTH / 2, -CAR_WIDTH / 2), (-CAR_LENGTH / 2, CAR_WIDTH / 2))]
            for height in (0.1, self.HEIGHT):
                lines.moveTo(*corners[-1], height)
                for corner in corners:
                    lines.drawTo(*corner, height)
            for corner in corners:
                lines.moveTo(*corner, 0.1)
                lines.drawTo(*corner, self.HEIGHT)
        self.boxes = engine.render.attachNewNode(lines.create())
        self.boxes.setLightOff()  # plain colour
        self.boxes.setShaderOff(1)
        # Only for people. If our car's own camera saw them, its network would be cheating.
        self.boxes.hide(CamMask.AllOn)
        self.boxes.show(CamMask.MainCam)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi
