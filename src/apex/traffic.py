"""The other road users.

Each car follows its lane exactly, keeps its distance from the car ahead, and may have
scripted events such as sudden braking. Distance keeping uses the published
"Intelligent Driver Model" (Treiber, Hennecke and Helbing, 2000), a standard way to
simulate traffic. These cars are part of the test environment, not of our driver.
"""

from __future__ import annotations

import math

import numpy as np
from highway_env.road.road import Road
from highway_env.vehicle.kinematics import Vehicle

from apex.interfaces import CAR_LENGTH, LANE_WIDTH, STEP
from apex.road import RoadPath
from apex.scenario import Scenario

BODY_OVERLAP = 2.3  # cars closer than this sideways are in each other's way


class TrafficCar(Vehicle):
    STANDSTILL_GAP = 2.0
    TIME_GAP = 1.2  # s
    ACCELERATION = 1.5
    COMFORTABLE_BRAKING = 2.0
    MAX_BRAKING = 8.0

    def __init__(self, road: Road, path: RoadPath, id: int, lane: int, progress: float,
                 speed: float, events: list[dict]):
        super().__init__(road, path.position(progress, lane * LANE_WIDTH),
                         path.heading(progress), speed)
        self.path = path
        self.id = id
        self.progress = progress
        self.right = lane * LANE_WIDTH
        self.wanted_speed = speed
        self.rate = self.COMFORTABLE_BRAKING
        self.events = sorted(events, key=lambda event: event["time"])
        self.lane_change = None  # while changing: elapsed, origin, goal and duration
        self.acceleration = 0.0
        self.check_collisions = False  # only collisions with our car matter

    def plan(self, time: float, gap: float, leader_speed: float,
             leader_acceleration: float) -> None:
        """Choose this step's acceleration. `gap` is infinite with nobody ahead."""
        while self.events and time >= self.events[0]["time"]:
            event = self.events.pop(0)
            if event["speed"] is not None:
                self.wanted_speed, self.rate = event["speed"], event["rate"]
            else:
                self.lane_change = {"elapsed": 0.0, "origin": self.right,
                                    "goal": event["lane"] * LANE_WIDTH,
                                    "duration": event["duration"]}
        free = float(np.clip((self.wanted_speed - self.speed) / STEP, -self.rate, self.rate))
        closing = self.speed * (self.speed - leader_speed)
        desired = self.STANDSTILL_GAP + max(0.0, self.TIME_GAP * self.speed + closing / (
            2 * math.sqrt(self.ACCELERATION * self.COMFORTABLE_BRAKING)))
        follow = self.ACCELERATION * (1 - (desired / max(gap, 0.1)) ** 2)
        if leader_acceleration > -1.0:
            # The plain model slams on the brakes whenever a car moves in ahead of it.
            # People brake gently unless the situation needs more.
            needed = max(0.0, self.speed - leader_speed) ** 2 / (2 * max(gap - 2.0, 0.1))
            follow = max(follow, -max(self.COMFORTABLE_BRAKING, 2 * needed))
        self.acceleration = max(min(free, follow), -self.MAX_BRAKING, -self.speed / STEP)

    def act(self, action=None) -> None:
        """Nothing to do: `plan` has already chosen the acceleration."""

    def step(self, dt: float) -> None:
        self.progress += self.speed * dt / self.path.stretch(self.progress, self.right)
        self.speed = max(0.0, self.speed + self.acceleration * dt)
        drift = 0.0
        if self.lane_change:
            change, before = self.lane_change, self.right
            change["elapsed"] += dt
            fraction = min(1.0, change["elapsed"] / change["duration"])
            self.right = change["origin"] + (change["goal"] - change["origin"]) * (
                1 - math.cos(math.pi * fraction)) / 2
            drift = math.atan2(self.right - before, max(self.speed * dt, 0.01))
            if fraction == 1.0:
                self.lane_change = None
        self.position = self.path.position(self.progress, self.right)
        self.heading = self.path.heading(self.progress) + drift


def create_traffic(scenario: Scenario, road: Road, path: RoadPath, own_progress: float,
                   random: np.random.Generator) -> list[TrafficCar]:
    """Place the scripted cars, then fill in random ones, drawing each value from its range."""
    def draw(limits):
        return float(random.uniform(*limits))

    cars = []
    for setup in scenario.traffic:
        gap = draw(setup.gap)
        events = [{"time": draw(event.time),
                   "speed": None if event.speed is None else draw(event.speed),
                   "rate": draw(event.rate), "lane": event.lane, "duration": event.duration}
                  for event in setup.events]
        cars.append(TrafficCar(road, path, len(cars) + 1, setup.lane,
                               own_progress + gap + math.copysign(CAR_LENGTH, gap),
                               draw(setup.speed), events))
    if scenario.random_traffic:
        setup = scenario.random_traffic
        for lane in setup.lanes:
            relative = setup.start + float(random.uniform(0.0, setup.spacing[1]))
            while relative < setup.end:
                in_our_way = lane == scenario.start.lane and abs(relative) < 40.0
                if not in_our_way:
                    cars.append(TrafficCar(road, path, len(cars) + 1, lane,
                                           own_progress + relative, draw(setup.speed), []))
                relative += CAR_LENGTH + draw(setup.spacing)
    return cars
