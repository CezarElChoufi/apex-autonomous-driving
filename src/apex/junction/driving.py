"""Our driver at junctions: go only when nobody with priority can get into our way.

Each step it asks: if we drove on now, would we share a conflict zone with anybody at the
same time? It does not know where the others are going, so it considers every way they
might take. Where the view is blocked, it assumes that a car is coming just out of sight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from apex.car import LENGTH, WHEELBASE, WIDTH, Rectangle, wrap
from apex.driver import PurePursuitSteering, SpeedController, bend_speed_limit
from apex.interfaces import STEP, Command
from apex.junction.roads import COMFORTABLE_CORNERING, Conflict, Route
from apex.planner import DistanceKeeper, SafetyLayer
from apex.world import Neighbour


@dataclass(frozen=True)
class MapVehicle:
    """A tracked car, placed on the map."""

    id: int
    x: float
    y: float
    vx: float
    vy: float
    acceleration: float

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def heading(self) -> float:
        return math.atan2(self.vy, self.vx)


@dataclass(frozen=True)
class JunctionDecision:
    command: Command
    chosen_speed: float
    reason: str


class GapJudge:
    """Can we pass a conflict zone before, after or in front of everybody else?"""

    ACCELERATION = 1.8  # m/s^2 that we count on for ourselves; we can do a bit more
    THEIR_ACCELERATION = 1.0  # m/s^2 by which others might speed up...
    PULLING_AWAY = 2.0  # ...or this much, if they are slower than
    SLOW = 6.0  # m/s
    BEFORE = 1.2  # s to have cleared the zone before somebody arrives
    AFTER = 0.8  # s to wait after somebody has left it
    ALREADY_MOVING = 0.6  # share of those margins that is enough once we are going
    GENTLE = 1.0  # m/s^2 that merging may ask of the car behind us
    MERGE_GAP = (5.0, 0.6)  # m, plus seconds of their speed, to the car behind us

    def __init__(self, route: Route, speed_limit: float):
        self.route = route
        self.speed_limit = speed_limit
        self.quickest: dict[str, np.ndarray] = {}

    def timetable(self, progress: float, speed: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(distance along the route, time, speed) if we drove on from here."""
        first = int(np.searchsorted(self.route.travelled, progress))
        where = np.concatenate([[progress], self.route.travelled[first:first + 240]])
        steps = np.diff(where)
        limit = np.minimum(self.speed_limit, np.concatenate(
            [[math.inf], self.route.comfortable_speed[first:first + 240]]))
        speeds = [max(speed, 0.1)]
        for step, cap in zip(steps, limit[1:]):
            speeds.append(min(math.sqrt(speeds[-1] ** 2 + 2 * self.ACCELERATION * step),
                              max(cap, 0.5)))
        speeds = np.array(speeds)
        times = np.concatenate([[0.0], np.cumsum(2 * steps / (speeds[1:] + speeds[:-1]))])
        return where, times, speeds

    def is_clear(self, conflict: Conflict, their_progress: float, their_speed: float,
                 table, moving: bool) -> bool:
        """Would we and a car at `their_progress` on its route stay out of each other's way?"""
        where, times, speeds = table
        margin = self.ALREADY_MOVING if moving else 1.0
        half = LENGTH / 2
        enter = float(np.interp(conflict.ours[0] - half, where, times))
        leave = float(np.interp(conflict.ours[1] + half, where, times))
        if their_progress - half > conflict.theirs[1]:
            return True  # already gone
        arrive = self._earliest(conflict.route, their_progress, conflict.theirs[0] - half,
                                their_speed)
        gone = (conflict.theirs[1] + half - their_progress) / max(0.8 * their_speed, 0.1)
        if conflict.merging:
            # They only need to be past the point where the lanes join; then we follow them.
            joined = conflict.theirs[0] + LENGTH + 2.0 + 0.5 * their_speed - their_progress
            gone = joined / max(0.8 * their_speed, 0.1)
        if gone + margin * self.AFTER < enter:
            return True  # we arrive after they have left
        if not conflict.merging:
            return leave + margin * self.BEFORE < arrive  # we have left before they arrive
        # We join ahead of them. Will they have room without braking hard?
        if enter + margin * self.BEFORE > arrive:
            return False
        our_place = float(np.interp(arrive, times, where)) - conflict.ours[0]
        our_speed = float(np.interp(arrive, times, speeds))
        gap = our_place - half  # from the joining point to our rear bumper
        closing = max(0.0, their_speed - our_speed)
        room = gap - self.MERGE_GAP[0]
        return (room > margin * self.MERGE_GAP[1] * their_speed
                and closing**2 / (2 * max(room, 0.1)) < self.GENTLE / margin)

    def _earliest(self, route: Route, start: float, end: float, speed: float) -> float:
        """The soonest a car can get from one point of its route to another."""
        distance = end - start
        if distance <= 0:
            return 0.0
        if route.name not in self.quickest:
            self.quickest[route.name] = route.quickest_times(self.speed_limit)
        times = np.interp([start, end], route.travelled, self.quickest[route.name])
        return max(float(times[1] - times[0]), self._speeding_up(distance, speed))

    def _speeding_up(self, distance: float, speed: float) -> float:
        """Time to cover a distance if it speeds up a little, ignoring bends."""
        top = max(speed, self.speed_limit)
        a = self.PULLING_AWAY if speed < self.SLOW else self.THEIR_ACCELERATION
        reaching_top = (top**2 - speed**2) / (2 * a)
        if distance <= reaching_top:
            return (math.sqrt(speed**2 + 2 * a * distance) - speed) / a
        return (top - speed) / a + (distance - reaching_top) / top


class JunctionDriver:
    STOP_MARGIN = 2.0  # m between our nose and the first conflict zone while waiting
    PEEK_MARGIN = 1.2  # the same, once we creep forwards to look past a building...
    PEEK_SPEED = 1.0  # ...at this speed, in m/s
    STOP_BRAKING = 2.0  # m/s^2 for a planned stop
    HARDEST_STOP = 5.0  # m/s^2 for a stop when something changes on the way in
    ON_ROUTE = 3.0  # m beside a route within which a moving car counts as using it
    ON_ROUTE_SLOW = 1.9  # the same for a slow car, whose direction is hard to tell
    SAME_WAY = math.radians(50)
    BE_SURE = 0.3  # s for which a gap must look safe before we set off
    ENTERED = 0.4  # m past the edge of a zone before we call it entered: our position is
    # only known roughly, and at the edge itself there is still room for others to pass
    HOLD = 1.0  # m; standing this close to the stopping point, do not creep closer
    VIEW = 130.0  # m that the sensors see
    IN_FRONT = 1.7  # m beside our route within which a car is in our lane
    WILL_NOT_STOP = 3.0  # m/s^2; a car that would have to brake harder than this at its line

    def __init__(self, route: Route, give_way: list[Conflict], priority: list[Conflict],
                 speed_limit: float, buildings: tuple[Rectangle, ...]):
        """`give_way`: zones where others go first. `priority`: zones where we do."""
        self.route = route
        self.conflicts = sorted(give_way, key=lambda conflict: conflict.ours[0])
        self.priority = sorted(priority, key=lambda conflict: conflict.ours[0])
        self.speed_limit = speed_limit
        self.buildings = buildings
        self.judge = GapJudge(route, speed_limit)
        self.steering = PurePursuitSteering(WHEELBASE, 3.0, 0.6)  # short, for tight turns
        self.speed = SpeedController()
        self.keeper = DistanceKeeper()
        self.safety = SafetyLayer()
        self.going = False
        self.peeking = False
        self.clear_for = 0.0  # s

    def decide(self, x: float, y: float, heading: float, speed: float,
               vehicles: list[MapVehicle]) -> JunctionDecision:
        """`x`, `y` is where the middle of our car seems to be on the map."""
        (progress,), _ = self.route.locate(np.array([[x, y]]))
        progress = float(progress)
        path = self._path_ahead(progress, x, y, heading)
        bend = bend_speed_limit(path, COMFORTABLE_CORNERING, 1.5)
        chosen, reason = min((self.speed_limit, "driving"), (bend, "slowing for bend"))

        stop_at = self._must_stop_at(progress, speed, (x, y), vehicles)
        self.going = stop_at is None
        at_most = math.inf
        if stop_at is not None:
            room = max(0.0, stop_at - progress)
            standing = speed < 0.3 and room < self.HOLD and not self.peeking
            stopping = 0.0 if standing else math.sqrt(2 * self.STOP_BRAKING * room)
            if stopping < chosen:
                chosen, reason = stopping, "giving way" if speed > 0.3 else "waiting for a gap"
            if self.peeking and room < self.HOLD:
                chosen, reason = min(chosen, self.PEEK_SPEED), "looking round the corner"
            needed = speed**2 / (2 * max(room, 0.2))
            if speed > 0.5 and needed > self.STOP_BRAKING * 1.2:
                at_most = -min(self.HARDEST_STOP, 1.1 * needed)

        lead = self._car_in_front(progress, vehicles)
        # A car beyond the place where we are going to stop anyway needs no extra braking.
        if lead and (stop_at is None or progress + lead.position < stop_at + LENGTH):
            follow = self.keeper.acceleration(speed, lead)
            emergency = self.safety.limit(speed, [lead])
            limit = follow if emergency is None else min(follow, emergency)
            if limit < at_most and limit < 0.5:
                reason = "following" if emergency is None else "emergency brake"
            at_most = min(at_most, limit)
        if chosen < 0.15 and speed < 0.2:
            acceleration = -2.0 * speed  # stand still: just hold the brake
        else:
            acceleration = self.speed.accelerate(speed, chosen, at_most)
        return JunctionDecision(Command(acceleration, self.steering.steer(path, speed)), chosen,
                                reason)

    def _path_ahead(self, progress: float, x: float, y: float, heading: float) -> np.ndarray:
        """The next part of our route, seen from the middle of our car."""
        first = max(0, int(np.searchsorted(self.route.travelled, progress)) - 1)
        offsets = self.route.points[first:first + 160] - [x, y]
        cos, sin = math.cos(heading), math.sin(heading)
        return np.column_stack([offsets @ [cos, sin], offsets @ [-sin, cos]])

    def _must_stop_at(self, progress: float, speed: float, eye, vehicles) -> float | None:
        """Where to stop (as a distance along our route), or None if we can drive on."""
        self.peeking = False
        table = self.judge.timetable(progress, speed)
        placed = [(vehicle, self._ways(vehicle)) for vehicle in vehicles]
        reasons = (self._give_way(progress, speed, table, placed, eye, vehicles),
                   self._someone_breaks_the_rules(progress, table, placed))
        return min((stop_at for stop_at in reasons if stop_at is not None), default=None)

    def _give_way(self, progress: float, speed: float, table, placed, eye, vehicles
                  ) -> float | None:
        nose = progress + LENGTH / 2
        ahead = [c for c in self.conflicts if c.ours[0] + self.ENTERED > nose]
        if not ahead or ahead[0].ours[0] - nose > 60.0:
            return None
        # Once we are inside, a blocked view is no reason to stop there. A real car is.
        inside = any(c.ours[0] + self.ENTERED <= nose and progress - LENGTH / 2 < c.ours[1]
                     for c in self.conflicts)
        busy = [c for c in ahead if not self._is_clear(c, table, placed)]
        blocked = busy or [c for c in ahead
                           if not inside and not self._is_seen(c, table, eye, vehicles)]
        self.peeking = bool(blocked) and not busy and bool(self.buildings)
        margin = self.PEEK_MARGIN if self.peeking else self.STOP_MARGIN
        self.clear_for = 0.0 if blocked else self.clear_for + STEP
        if not blocked:
            if self.going or self.clear_for >= self.BE_SURE:
                return None
            blocked = ahead  # looks good, but a single glance is not enough
        # Better wait before the first zone than in the middle of the junction. If it is too
        # late for that, stop before the blocked zone itself, if that is still possible.
        for conflict in (ahead[0], blocked[0]):
            before_zone = conflict.ours[0] + self.ENTERED - nose  # always positive for zones ahead
            if speed**2 / (2 * max(before_zone, 0.02)) < self.HARDEST_STOP:
                return conflict.ours[0] - margin - LENGTH / 2
        return None

    def _someone_breaks_the_rules(self, progress: float, table, placed) -> float | None:
        """We have priority, but a car is not going to stop for us. Never insist on it."""
        for conflict in self.priority:
            room = conflict.ours[0] - self.STOP_MARGIN - LENGTH / 2 - progress
            if room < 0 or room > 40.0:
                continue
            for vehicle, ways in placed:
                place = ways.get(conflict.route.name)
                if place is None or place > conflict.theirs[0] + LENGTH:
                    continue
                to_line = conflict.route.line - place
                too_fast = vehicle.speed**2 / (2 * max(to_line, 0.1)) > self.WILL_NOT_STOP
                if (to_line < 0 or too_fast) and vehicle.speed > 0.5 and not self.judge.is_clear(
                        conflict, place, vehicle.speed, table, True):
                    return progress + room
        return None

    def _ways(self, vehicle: MapVehicle) -> dict[str, float]:
        """Every route this car may be on, with its distance along it."""
        ways = {}
        for conflict in (*self.conflicts, *self.priority):
            route = conflict.route
            if route.name in ways:
                continue
            (along,), (beside,) = route.locate(np.array([[vehicle.x, vehicle.y]]))
            slow = vehicle.speed < 1.0
            if beside > (self.ON_ROUTE_SLOW if slow else self.ON_ROUTE):
                continue
            turned = abs(wrap(vehicle.heading - route.at(float(along))[2]))
            if slow or turned < self.SAME_WAY:
                ways[route.name] = float(along)
        return ways

    def _is_clear(self, conflict: Conflict, table, placed) -> bool:
        return all(self.judge.is_clear(conflict, ways[conflict.route.name], vehicle.speed, table,
                                       self.going)
                   for vehicle, ways in placed if conflict.route.name in ways)

    def _is_seen(self, conflict: Conflict, table, eye, vehicles) -> bool:
        """Would we get away in time even if a car came out of where we cannot see?"""
        back = np.arange(0.0, self.VIEW, 3.0)
        along = conflict.theirs[0] - back
        along = along[along > 0]
        route = conflict.route
        points = np.column_stack([np.interp(along, route.travelled, route.points[:, i])
                                  for i in (0, 1)])
        hidden = np.zeros(len(points), bool)
        for building in self.buildings:
            hidden |= blocks(building, eye, points)
        for vehicle in vehicles:
            shape = Rectangle(vehicle.x, vehicle.y, vehicle.heading, LENGTH, WIDTH)
            near = np.hypot(points[:, 0] - vehicle.x, points[:, 1] - vehicle.y) < 6.0
            hidden |= blocks(shape, eye, points) & ~near
        if not hidden.any():
            return True
        nearest = float(along[np.argmax(hidden)])
        return self.judge.is_clear(conflict, nearest, self.speed_limit, table, self.going)

    def _car_in_front(self, progress: float, vehicles) -> Neighbour | None:
        best = None
        for vehicle in vehicles:
            (along,), (beside,) = self.route.locate(np.array([[vehicle.x, vehicle.y]]))
            if not 0.5 < along - progress < 80.0:
                continue
            turned = wrap(vehicle.heading - self.route.at(float(along))[2])
            if vehicle.speed < 1.0:
                turned = 0.0
            reach = self.IN_FRONT + (LENGTH - WIDTH) / 2 * abs(math.sin(turned))
            if beside > reach:
                continue
            # A car that is only crossing our lane will be gone; the gap rules handle it.
            if abs(turned) > math.radians(50) and along - progress > LENGTH:
                continue
            gap = float(along) - progress - LENGTH
            if best is None or gap < best.gap:
                best = Neighbour(vehicle.id, float(along) - progress, gap,
                                 max(0.0, vehicle.speed * math.cos(turned)),
                                 vehicle.acceleration)
        return best


class RecklessDriver(JunctionDriver):
    """For comparison: follows its lane and the car ahead, but gives way to nobody."""

    def _must_stop_at(self, progress, speed, eye, vehicles):
        return None


class TimidDriver(JunctionDriver):
    """For comparison: goes only when no car with priority is anywhere in sight."""

    def _is_clear(self, conflict, table, placed):
        return self.going or not any(
            conflict.route.name in ways and ways[conflict.route.name] < conflict.theirs[1]
            for _, ways in placed)


def blocks(shape: Rectangle, eye, points: np.ndarray) -> np.ndarray:
    """For each point: does the shape stand between it and the eye?"""
    cos, sin = math.cos(shape.heading), math.sin(shape.heading)
    turn = np.array([[cos, -sin], [sin, cos]])
    start = (np.asarray(eye) - [shape.x, shape.y]) @ turn
    way = (points - [shape.x, shape.y]) @ turn - start
    half = np.array([shape.length / 2, shape.width / 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (-half - start) / way, (half - start) / way
    first = np.nanmax(np.minimum(a, b), axis=1)
    last = np.nanmin(np.maximum(a, b), axis=1)
    return (first < last) & (last > 0) & (first < 1)


DRIVERS = {"careful": JunctionDriver, "reckless": RecklessDriver, "timid": TimidDriver}
