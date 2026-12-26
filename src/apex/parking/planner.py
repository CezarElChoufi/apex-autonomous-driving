"""Find a drivable path into the bay that keeps clear of everything.

The method is Hybrid A* (Dolgov, Thrun, Montemerlo and Diebel, 2008). It explores short
arcs that the car can really drive, forwards and backwards, always continuing from the
most promising place. Whenever possible it tries to finish with an exact shortest
manoeuvre from `apex.parking.curves`.

The search starts in the bay and works its way out to where the car is now. Getting out of
a tight space is easier to find than getting in, because the last part then lies in open
space. The path found is simply driven the other way round.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import cv2
import numpy as np

from apex.parking.car import CENTRE_AHEAD, LENGTH, WHEELBASE, WIDTH, Pose, Rectangle, wrap
from apex.parking.curves import advance, all_curves


@dataclass(frozen=True)
class Path:
    """Closely spaced points. `curvature` is what the steering must produce at each."""

    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray
    direction: np.ndarray  # 1 forwards, -1 backwards

    @property
    def direction_changes(self) -> int:
        return int(np.count_nonzero(np.diff(self.direction)))

    @property
    def length(self) -> float:
        return float(np.sum(np.hypot(np.diff(self.x), np.diff(self.y))))


class DistanceMap:
    """For every spot in the lot: how far away is the nearest obstacle?

    Looking up a precomputed map is far quicker than checking rectangles against each
    other thousands of times. We look at closely spaced points along the car's outline.
    """

    CELL = 0.05  # m
    SPACING = 0.2  # m between outline points; corners of other cars must not fit between

    def __init__(self, obstacles: tuple[Rectangle, ...], around: tuple[Pose, ...]):
        reach = 16.0
        xs, ys = [pose.x for pose in around], [pose.y for pose in around]
        self.left, self.bottom = min(xs) - reach, min(ys) - reach
        shape = (int((max(ys) + reach - self.bottom) / self.CELL),
                 int((max(xs) + reach - self.left) / self.CELL))
        free = np.full(shape, 255, np.uint8)
        for obstacle in obstacles:
            corners = (obstacle.corners() - [self.left, self.bottom]) / self.CELL
            cv2.fillPoly(free, [np.round(corners).astype(np.int32)], 0)
        free[[0, -1], :] = free[:, [0, -1]] = 0  # do not leave the map
        self.distance = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * self.CELL
        along = np.linspace(-LENGTH / 2, LENGTH / 2, math.ceil(LENGTH / self.SPACING) + 1)
        across = np.linspace(-WIDTH / 2, WIDTH / 2, math.ceil(WIDTH / self.SPACING) + 1)[1:-1]
        self.outline = np.array(
            [(CENTRE_AHEAD + a, side * WIDTH / 2) for a in along for side in (-1, 1)]
            + [(CENTRE_AHEAD + side * LENGTH / 2, b) for b in across for side in (-1, 1)])

    def at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        column = np.clip(((x - self.left) / self.CELL).astype(int), 0, self.distance.shape[1] - 1)
        row = np.clip(((y - self.bottom) / self.CELL).astype(int), 0, self.distance.shape[0] - 1)
        return self.distance[row, column]

    def clearance(self, x, y, heading) -> np.ndarray:
        """Free space around the car at each pose; 0 when it touches something."""
        cos, sin = np.cos(heading)[..., None], np.sin(heading)[..., None]
        along, across = self.outline.T
        return self.at(np.asarray(x)[..., None] + cos * along - sin * across,
                       np.asarray(y)[..., None] + sin * along + cos * across).min(axis=-1)


class HybridAStar:
    STEERING = 0.52  # rad; less than full lock, to leave room for corrections
    STEP = 0.7  # m per explored arc
    SMALL_STEP = 0.25  # m; also tried in tight places, for shuffling back and forth
    TIGHT = 0.6  # m of clearance that counts as tight
    CELL = 0.3  # m; places closer than this, with a similar heading, count as the same
    TURN = math.radians(5)
    FINER = 3  # times finer in tight places, if `careful`: small steps then lead somewhere new
    MAX_EXPLORED = 12_000  # then give up: seconds, not minutes
    POLISH = 1_000  # places to explore after the first solution, looking for a better one

    # What makes a path unattractive, in metres of extra driving.
    REVERSING = 0.3  # per metre
    CHANGE_DIRECTION = 2.5
    STEER = 0.15  # per metre at full steering
    TURN_WHEEL = 0.3  # for each change from one arc to another

    def __init__(self, obstacles: tuple[Rectangle, ...], margin: float, careful: bool = False):
        self.obstacles = obstacles
        self.margin = margin  # m of clearance to keep
        self.careful = careful  # much slower, but finds ways that need tiny movements
        self.max_curvature = math.tan(self.STEERING) / WHEELBASE
        self.explored = 0
        self.arcs = [(curvature * self.max_curvature, direction, step)
                     for step in (self.STEP, self.SMALL_STEP) for direction in (1, -1)
                     for curvature in (-1.0, -0.5, 0.0, 0.5, 1.0)]
        self.long_arcs = len(self.arcs) // 2
        # Where each arc leads, seen from the car: three points along it, the last its end.
        self.moves = np.array([[advance(0.0, 0.0, 0.0, curvature, direction * step * part)
                                for part in (1 / 3, 2 / 3, 1.0)]
                               for curvature, direction, step in self.arcs])

    def plan(self, start: Pose, goal: Pose) -> Path | None:
        """The best path found, or None if there is none."""
        way_out = self._search(goal, start)
        if way_out is None:
            return None
        return Path(way_out.x[::-1], way_out.y[::-1], way_out.heading[::-1],
                    way_out.curvature[::-1], -way_out.direction[::-1])

    def _search(self, start: Pose, goal: Pose) -> Path | None:
        self.map = DistanceMap(self.obstacles, (start, goal))
        # If we already stand closer than the margin, only ask not to get closer still.
        margin = min([self.margin, *(self._clearance(pose) - 0.02 for pose in (start, goal))])
        if margin <= 0:
            return None
        self.allowed = margin
        guide = self._distances_to(goal)
        self.explored = 0

        first = (start.x, start.y, start.heading)
        first_cell = self._cell(first, self._clearance(start))
        costs = {first_cell: 0.0}
        came_from: dict[tuple, tuple] = {}
        queue = [(guide(start.x, start.y), 0, 0.0, first, None, first_cell)]
        number = 0
        best_cost, best, limit = math.inf, None, self.MAX_EXPLORED
        while queue and self.explored < limit:
            at_least, _, cost, pose, arc, cell = heapq.heappop(queue)
            if at_least >= best_cost:
                break  # nothing that is left can beat the solution we have
            if cost > costs[cell] + 1e-9:
                continue  # a better way here has been found since
            self.explored += 1
            left_to_go = guide(pose[0], pose[1])
            if self.explored % max(1, int(left_to_go / 3)) == 0:
                finish_cost, finish = self._finish(pose, goal, arc)
                if cost + finish_cost < best_cost:
                    if best is None:
                        limit = min(limit, self.explored + self.POLISH)
                    best_cost, best = cost + finish_cost, (pose, finish)
            for arc_number, end, room in self._reachable(pose, tight=cell[0]):
                curvature, direction, step = self.arcs[arc_number]
                new_cost = cost + step * self._cost_per_metre(curvature, direction)
                if arc is not None:
                    if self.arcs[arc][1] != direction:
                        new_cost += self.CHANGE_DIRECTION
                    if self.arcs[arc][0] != curvature:
                        new_cost += self.TURN_WHEEL
                new_cell = self._cell(end, room)
                if new_cost < costs.get(new_cell, math.inf) - 1e-9:
                    costs[new_cell] = new_cost
                    came_from[end] = (pose, arc_number)
                    number += 1
                    heapq.heappush(queue, (new_cost + guide(end[0], end[1]), number, new_cost,
                                           end, arc_number, new_cell))
        return self._assemble(came_from, *best) if best else None

    def _clearance(self, pose: Pose) -> float:
        return float(self.map.clearance(pose.x, pose.y, pose.heading))

    def _cell(self, pose: tuple[float, float, float], room: float) -> tuple:
        """The box of similar poses that this one belongs to, and whether it is tight there."""
        x, y, heading = pose
        tight = room < self.TIGHT
        fine = self.FINER if tight and self.careful else 1
        around = round(2 * math.pi / self.TURN) * fine
        return (tight, round(x / self.CELL * fine), round(y / self.CELL * fine),
                round((heading % (2 * math.pi)) / (2 * math.pi) * around) % around)

    def _cost_per_metre(self, curvature: float, direction: int) -> float:
        # Driving forwards on the way out means reversing on the way in.
        return (1.0 + self.REVERSING * (direction > 0)
                + self.STEER * abs(curvature) / self.max_curvature)

    def _reachable(self, pose: tuple[float, float, float], tight: bool):
        """The arcs that can be driven from here, where they end, and the room there."""
        x, y, heading = pose
        cos, sin = math.cos(heading), math.sin(heading)
        moves = self.moves if tight else self.moves[:self.long_arcs]
        px = x + cos * moves[:, :, 0] - sin * moves[:, :, 1]
        py = y + sin * moves[:, :, 0] + cos * moves[:, :, 1]
        turned = heading + moves[:, :, 2]
        room = self.map.clearance(px, py, turned)
        for i in np.flatnonzero((room >= self.allowed).all(axis=1)):
            yield (int(i), (float(px[i, -1]), float(py[i, -1]), float(turned[i, -1])),
                   float(room[i, -1]))

    def _distances_to(self, goal: Pose):
        """Driving distance to the goal around obstacles, ignoring the turning circle."""
        cell = 0.5
        height, width = self.map.distance.shape
        rows, columns = int(height * self.map.CELL / cell), int(width * self.map.CELL / cell)
        x = self.map.left + (np.arange(columns) + 0.5) * cell
        y = self.map.bottom + (np.arange(rows) + 0.5) * cell
        blocked = self.map.at(*np.meshgrid(x, y)) < WIDTH / 2 * 0.8
        distance = np.full((rows, columns), np.inf)

        def index(px, py):
            return (min(rows - 1, max(0, int((py - self.map.bottom) / cell))),
                    min(columns - 1, max(0, int((px - self.map.left) / cell))))

        origin = index(goal.x, goal.y)
        distance[origin] = 0.0
        queue = [(0.0, origin)]
        while queue:
            here, (row, column) = heapq.heappop(queue)
            if here > distance[row, column]:
                continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    r, c = row + dr, column + dc
                    if (dr or dc) and 0 <= r < rows and 0 <= c < columns and not blocked[r, c]:
                        there = here + cell * math.hypot(dr, dc)
                        if there < distance[r, c]:
                            distance[r, c] = there
                            heapq.heappush(queue, (there, (r, c)))
        farthest = distance[np.isfinite(distance)].max()
        distance[~np.isfinite(distance)] = farthest + 10.0
        # Moving on a grid overestimates distances by up to 8%. The search needs a value that
        # is never too high, or it would stop before finding the best path.
        return lambda px, py: 0.92 * float(distance[index(px, py)])

    def _finish(self, pose, goal: Pose, arc: int | None):
        """(cost, manoeuvre) of the cheapest free curve to the goal; infinite cost if none."""
        x, y, heading = pose
        cos, sin = math.cos(heading), math.sin(heading)
        dx, dy = goal.x - x, goal.y - y
        k = self.max_curvature
        options = []
        for pieces in all_curves((cos * dx + sin * dy) * k, (-sin * dx + cos * dy) * k,
                                 wrap(goal.heading - heading)):
            turns = {"L": k, "S": 0.0, "R": -k}
            driven = [(turns[kind], length / k) for kind, length in pieces]
            directions = ([] if arc is None else [self.arcs[arc][1]]) + [
                1 if length > 0 else -1 for _, length in driven]
            changes = sum(a != b for a, b in zip(directions, directions[1:]))
            cost = (changes * self.CHANGE_DIRECTION + len(driven) * self.TURN_WHEEL
                    + sum(abs(length) * self._cost_per_metre(c, 1 if length > 0 else -1)
                          for c, length in driven))
            options.append((cost, driven))
        for cost, driven in sorted(options, key=lambda option: option[0])[:8]:
            points = _sample(pose, driven, 0.15)
            if (self.map.clearance(points[:, 0], points[:, 1], points[:, 2]) >= self.allowed).all():
                return cost, driven
        return math.inf, None

    def _assemble(self, came_from, pose, finish) -> Path:
        arcs = []
        while pose in came_from:
            pose, number = came_from[pose]
            curvature, direction, step = self.arcs[number]
            arcs.append((curvature, direction * step))
        points = _sample(pose, arcs[::-1] + finish, 0.05)
        return Path(*points[:, :4].T, points[:, 4].astype(int))


def _sample(start, driven, spacing: float) -> np.ndarray:
    """Points along a series of (curvature, signed length) pieces."""
    rows = []
    x, y, heading = start
    for curvature, length in driven:
        count = max(1, math.ceil(abs(length) / spacing))
        direction = 1 if length > 0 else -1
        for i in range(count + 1):
            rows.append((*advance(x, y, heading, curvature, length * i / count), curvature,
                         direction))
        x, y, heading = rows[-1][:3]
    return np.array(rows)


def plan_directly(start: Pose, goal: Pose) -> Path | None:
    """The shortest manoeuvre in an empty world. Ignores obstacles; for comparison only."""
    planner = HybridAStar((), margin=0.0)
    planner.map, planner.allowed = DistanceMap((), (start, goal)), -math.inf
    _, finish = planner._finish((start.x, start.y, start.heading), goal, None)
    return planner._assemble({}, (start.x, start.y, start.heading), finish) if finish else None
