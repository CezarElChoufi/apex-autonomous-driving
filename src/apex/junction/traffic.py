"""The other cars at a junction. They have priority over us, and they follow the rules.

Each car keeps its distance from whoever is ahead on its own route, slows down for bends,
and at a roundabout gives way to cars that are already inside, including ours. They are
part of the test environment, not of our driver.
"""

from __future__ import annotations

import math

import numpy as np

from apex.car import LENGTH, WIDTH, Pose, Rectangle
from apex.interfaces import STEP
from apex.junction.roads import (ARMS, COMFORTABLE_CORNERING, MERGE_ANGLE, ROUNDABOUT_RADIUS,
                                 JunctionScenario, Route)

LOOK_AHEAD = 60.0  # m
WARM_UP = 15.0  # s of traffic before our car appears
SHORTEST_HEADWAY = 1.8  # s


class JunctionCar:
    TIME_GAP = 1.2  # s
    STANDSTILL_GAP = 2.0
    ACCELERATION = 1.8
    COMFORTABLE_BRAKING = 2.0
    MAX_BRAKING = 8.0
    ENTRY_GAP = (1.5, 3.0)  # s; at a roundabout, room to leave to cars passing our entry

    def __init__(self, id: int, route: Route, speed: float):
        self.id = id
        self.route = route
        self.wanted = speed
        self.progress = 0.0
        self.speed = speed
        self.acceleration = 0.0
        self.behind_us = False  # whether our car is what it is reacting to

    @property
    def body(self) -> Rectangle:
        x, y, heading = self.route.at(self.progress)
        return Rectangle(x, y, heading, LENGTH, WIDTH)

    def plan(self, others: list[Rectangle], speeds: np.ndarray, ours: int | None,
             roundabout: bool) -> None:
        """Choose this step's acceleration. `ours` is our car's place among the others."""
        cap = min(self.wanted, self._bend_speed())
        free = float(np.clip((cap - self.speed) / STEP, -self.COMFORTABLE_BRAKING,
                             self.ACCELERATION))
        gap, leader, leader_speed = self._leader(others, speeds)
        if roundabout and self._must_wait(others, speeds):
            to_line = self.route.line - self.progress
            if to_line < gap:
                gap, leader, leader_speed = max(0.1, to_line + self.STANDSTILL_GAP), None, 0.0
        closing = self.speed * (self.speed - leader_speed)
        desired = self.STANDSTILL_GAP + max(0.0, self.TIME_GAP * self.speed + closing / (
            2 * math.sqrt(self.ACCELERATION * self.COMFORTABLE_BRAKING)))
        follow = self.ACCELERATION * (1 - (desired / max(gap, 0.1)) ** 2)
        needed = max(0.0, self.speed - leader_speed) ** 2 / (2 * max(gap - 1.0, 0.1))
        follow = max(follow, -max(self.COMFORTABLE_BRAKING, 2 * needed))
        self.behind_us = leader is not None and leader == ours and follow < free
        self.acceleration = max(min(free, follow), -self.MAX_BRAKING, -self.speed / STEP)

    def step(self) -> None:
        self.progress += self.speed * STEP
        self.speed = max(0.0, self.speed + self.acceleration * STEP)

    def _bend_speed(self) -> float:
        """The speed that still allows slowing down gently for the bends ahead."""
        first = int(np.searchsorted(self.route.travelled, self.progress))
        ahead = slice(first, first + round(LOOK_AHEAD / 0.5))
        distance = np.maximum(0.0, self.route.travelled[ahead] - self.progress)
        speeds = self.route.comfortable_speed[ahead]
        return float(np.sqrt(np.min(speeds**2 + 2 * 1.5 * distance))) if len(speeds) else math.inf

    def _leader(self, others: list[Rectangle], speeds: np.ndarray):
        """(gap, index, speed along our route) of the nearest car standing in our way."""
        if not others:
            return math.inf, None, 0.0
        positions = np.array([(o.x, o.y) for o in others])
        along, beside = self.route.locate(positions)
        ahead = along - self.progress
        best = (math.inf, None, 0.0)
        for i in np.flatnonzero((ahead > 0.5) & (ahead < LOOK_AHEAD) & (beside < 4.0)):
            _, _, heading = self.route.at(float(along[i]))
            turned = others[i].heading - heading
            across = WIDTH / 2 * abs(math.cos(turned)) + LENGTH / 2 * abs(math.sin(turned))
            if beside[i] < WIDTH / 2 + across - 0.1:
                half = LENGTH / 2 * abs(math.cos(turned)) + WIDTH / 2 * abs(math.sin(turned))
                gap = float(ahead[i]) - LENGTH / 2 - half
                if gap < best[0]:
                    best = (gap, int(i), max(0.0, float(speeds[i]) * math.cos(turned)))
        return best

    def _must_wait(self, others: list[Rectangle], speeds: np.ndarray) -> bool:
        """At a roundabout: is somebody inside about to pass our entry?"""
        to_line = self.route.line - self.progress
        if not -0.5 < to_line < 30.0:
            return False
        if to_line > 0 and self.speed**2 / (2 * max(to_line, 0.1)) > 4.0:
            return False  # too late to stop
        entry = ARMS[self.route.origin] + MERGE_ANGLE
        us = (to_line + 8.0) / max(self.speed, 3.0)  # when we would join the circle
        for other, speed in zip(others, speeds):
            if abs(math.hypot(other.x, other.y) - ROUNDABOUT_RADIUS) > 2.5:
                continue
            to_entry = (entry - math.atan2(other.y, other.x)) % (2 * math.pi) * ROUNDABOUT_RADIUS
            them = to_entry / max(speed, 2.0)
            if to_entry < 6.0 or us - self.ENTRY_GAP[0] < them < us + self.ENTRY_GAP[1]:
                return True
        return False


class Traffic:
    def __init__(self, scenario: JunctionScenario, seed: int):
        random = np.random.default_rng([seed, 5])
        self.roundabout = scenario.layout == "roundabout"
        self.cars: list[JunctionCar] = []
        self.braking_caused = 0.0
        self.time = -WARM_UP
        # Decide beforehand who arrives when, so that our behaviour cannot change it.
        self.arrivals = []
        for stream in scenario.streams:
            when = -WARM_UP + random.uniform(0.0, stream.headway)
            while when < scenario.time_limit:
                route = scenario.route(stream.origin, str(random.choice(stream.destinations)))
                self.arrivals.append((when, route, float(random.uniform(*stream.speed))))
                # Cars arrive at random: often close together, now and then with a long gap.
                when += SHORTEST_HEADWAY + random.exponential(stream.headway - SHORTEST_HEADWAY)
        self.arrivals.sort(key=lambda arrival: arrival[0])
        self.next_id = 1
        self.log: dict[int, tuple[Route, list[tuple[float, float]]]] = {}
        while self.time < 0:
            self.step(None, 0.0)
        self.time = 0.0
        self.log.clear()

    def step(self, our_body: Rectangle | None, our_speed: float) -> None:
        while self.arrivals and self.arrivals[0][0] <= self.time:
            _, route, speed = self.arrivals.pop(0)
            ahead = [c.progress for c in self.cars if c.route.origin == route.origin]
            if not ahead or min(ahead) > LENGTH + 4.0:  # otherwise the road is full
                self.cars.append(JunctionCar(self.next_id, route, speed))
                self.next_id += 1
        bodies = [car.body for car in self.cars]
        speeds = [car.speed for car in self.cars]
        if our_body:
            bodies.append(our_body)
            speeds.append(our_speed)
        for i, car in enumerate(self.cars):
            others = bodies[:i] + bodies[i + 1:]
            car.plan(others, np.array(speeds[:i] + speeds[i + 1:]),
                     len(others) - 1 if our_body else None, self.roundabout)
        self.braking_caused = max((-car.acceleration for car in self.cars if car.behind_us),
                                  default=0.0)
        for car in self.cars:
            car.step()
        self.cars = [car for car in self.cars if car.progress < car.route.length - 1.0]
        self.time += STEP
        for car in self.cars:
            self.log.setdefault(car.id, (car.route, []))[1].append((self.time, car.progress))
