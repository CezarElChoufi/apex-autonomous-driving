"""Junction layouts: every way a car can drive through, and where those ways conflict.

The junction is centred at the origin with arms to the north, east, south and west. Cars
drive on the right, so traffic in a roundabout runs anticlockwise.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from apex.car import LENGTH, WIDTH, Rectangle, wrap
from apex.scenario import Range, as_range

FOLDER = Path(__file__).resolve().parents[3] / "configs" / "junctions"
LANE = 3.5  # m
APPROACH = 170.0  # m of road modelled in every direction
SPACING = 0.5  # m between route points
CROSSING_EDGE = 9.5  # m from the middle to where turns begin
ROUNDABOUT_RADIUS = 14.0  # m, to the middle of the lane inside
ENTRY = 11.0  # m before the circle at which cars begin to turn in
MERGE_ANGLE = math.radians(35)  # around the circle, between an arm and where its cars join
COMFORTABLE_CORNERING = 2.5  # m/s^2
ARMS = {"east": 0.0, "north": math.pi / 2, "west": math.pi, "south": -math.pi / 2}


@dataclass(frozen=True)
class Route:
    """One way through the junction, as closely spaced points."""

    origin: str
    destination: str
    points: np.ndarray
    line: float  # where the middle of a car without priority is when it waits

    @property
    def name(self) -> str:
        return f"{self.origin}-{self.destination}"

    @cached_property
    def travelled(self) -> np.ndarray:
        steps = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)])

    @property
    def length(self) -> float:
        return float(self.travelled[-1])

    @cached_property
    def headings(self) -> np.ndarray:
        steps = np.gradient(self.points, axis=0)
        return np.unwrap(np.arctan2(steps[:, 1], steps[:, 0]))

    @cached_property
    def _directions(self) -> np.ndarray:
        return np.column_stack([np.cos(self.headings), np.sin(self.headings)])

    @cached_property
    def curvature(self) -> np.ndarray:
        return np.gradient(self.headings, self.travelled)

    @cached_property
    def comfortable_speed(self) -> np.ndarray:
        """Highest comfortable cornering speed at each point."""
        return np.sqrt(COMFORTABLE_CORNERING / np.maximum(np.abs(self.curvature), 1e-4))

    def quickest_times(self, speed_limit: float) -> np.ndarray:
        """Time to reach each point for a brisk driver who still has to slow down for bends."""
        speed = np.minimum(1.1 * speed_limit, 1.2 * self.comfortable_speed)
        steps = np.diff(self.travelled)
        for order, rate in ((range(len(speed) - 2, -1, -1), 3.0), (range(1, len(speed)), 2.0)):
            for i in order:  # first braking for what comes, then speeding up again
                j, step = (i + 1, steps[i]) if rate == 3.0 else (i - 1, steps[i - 1])
                speed[i] = min(speed[i], math.sqrt(speed[j] ** 2 + 2 * rate * step))
        return np.concatenate([[0.0], np.cumsum(2 * steps / (speed[1:] + speed[:-1]))])

    def at(self, distance: float) -> tuple[float, float, float]:
        """(x, y, heading) after a distance along the route."""
        return (float(np.interp(distance, self.travelled, self.points[:, 0])),
                float(np.interp(distance, self.travelled, self.points[:, 1])),
                float(np.interp(distance, self.travelled, self.headings)))

    def locate(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance along the route, distance beside it) of each position."""
        offsets = positions[:, None, :] - self.points[None, :, :]
        nearest = np.argmin(np.einsum("nki,nki->nk", offsets, offsets), axis=1)
        offset, direction = offsets[np.arange(len(positions)), nearest], self._directions[nearest]
        along = np.einsum("ni,ni->n", offset, direction)
        across = offset[:, 0] * direction[:, 1] - offset[:, 1] * direction[:, 0]
        # Past either end of the route, being further along also counts as being beside it.
        beyond = np.maximum(0.0, np.abs(along) - SPACING)
        return (self.travelled[nearest] + np.clip(along, -SPACING, SPACING),
                np.hypot(across, beyond))


@dataclass(frozen=True)
class Conflict:
    """A stretch where our route and another one come too close to be used at once."""

    route: Route  # the other one
    ours: tuple[float, float]  # from, to: distances along our route
    theirs: tuple[float, float]
    merging: bool  # both use the same lane for a while, rather than just crossing


@dataclass(frozen=True)
class Stream:
    origin: str
    destinations: tuple[str, ...]
    headway: float  # s between cars, on average
    speed: Range


@dataclass(frozen=True)
class JunctionScenario:
    name: str
    description: str
    layout: str  # "crossing" or "roundabout"
    to: str
    speed_limit: float
    time_limit: float
    start_distance: Range
    start_speed: Range
    streams: tuple[Stream, ...]
    buildings: float | None = None  # m from the road; None means a free view

    def __post_init__(self):
        if self.layout not in ("crossing", "roundabout"):
            raise ValueError(f'layout must be "crossing" or "roundabout", not {self.layout!r}')
        for arm in (self.to, *(a for s in self.streams for a in (s.origin, *s.destinations))):
            if arm not in ARMS:
                raise ValueError(f"unknown direction {arm!r}")
        if self.to == "south" or any(s.origin == "south" for s in self.streams):
            raise ValueError("the south arm is the one we come from")

    @classmethod
    def from_dict(cls, data: dict) -> JunctionScenario:
        data = dict(data)
        start = data.pop("start")
        streams = tuple(Stream(s["from"], tuple(s["to"]), float(s["headway"]),
                               as_range(s["speed"])) for s in data.pop("stream", ()))
        return cls(**data, start_distance=as_range(start["distance"]),
                   start_speed=as_range(start["speed"]), streams=streams)

    def to_dict(self) -> dict:
        return asdict(self)

    def route(self, origin: str, destination: str) -> Route:
        return _crossing(origin, destination) if self.layout == "crossing" else _roundabout(
            origin, destination)

    def building_shapes(self) -> tuple[Rectangle, ...]:
        if self.buildings is None:
            return ()
        size, middle = 60.0, LANE + self.buildings + 30.0
        return tuple(Rectangle(sx * middle, sy * middle, 0.0, size, size)
                     for sx in (-1, 1) for sy in (-1, 1))


def names() -> list[str]:
    return sorted(path.stem for path in FOLDER.glob("*.toml"))


def load(name: str) -> JunctionScenario:
    path = FOLDER / f"{name}.toml"
    if not path.is_file():
        raise ValueError(f"Unknown junction {name!r}. Available: {', '.join(names())}")
    with path.open("rb") as file:
        data = tomllib.load(file)
    try:
        return JunctionScenario.from_dict(data | {"name": name})
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Problem in {path.name}: {error}") from error


def _lane_point(arm: str, distance: float, inwards: bool) -> np.ndarray:
    """A point in the middle of an arm's lane, at a distance from the junction's middle."""
    angle = ARMS[arm]
    out = np.array([math.cos(angle), math.sin(angle)])
    right = np.array([out[1], -out[0]])  # when driving outwards
    return out * distance + (-right if inwards else right) * LANE / 2


def _curve(start, start_heading, end, end_heading, reach: float) -> np.ndarray:
    """A smooth curve between two poses (a cubic Bezier curve)."""
    a = start + reach * np.array([math.cos(start_heading), math.sin(start_heading)])
    b = end - reach * np.array([math.cos(end_heading), math.sin(end_heading)])
    t = np.linspace(0.0, 1.0, 60)[:, None]
    return ((1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * end)


def _route(origin: str, destination: str, pieces: list[np.ndarray], line: float) -> Route:
    """Join the pieces and space the points evenly."""
    points = np.vstack(pieces)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6])
    points = points[keep]
    travelled = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    even = np.linspace(0.0, travelled[-1], round(travelled[-1] / SPACING) + 1)
    return Route(origin, destination, np.column_stack(
        [np.interp(even, travelled, points[:, i]) for i in (0, 1)]), line)


def _crossing(origin: str, destination: str) -> Route:
    edge = CROSSING_EDGE
    heading_in, heading_out = ARMS[origin] + math.pi, ARMS[destination]
    start, end = _lane_point(origin, edge, True), _lane_point(destination, edge, False)
    turn = wrap(heading_out - heading_in)
    # For a quarter circle, this reach makes the curve practically a perfect arc.
    radius = edge - LANE / 2 if turn < 0 else edge + LANE / 2
    middle = (np.vstack([start, end]) if abs(turn) < 0.1
              else _curve(start, heading_in, end, heading_out, 0.5523 * radius))
    return _route(origin, destination, [
        _lane_point(origin, APPROACH, True)[None], middle,
        _lane_point(destination, APPROACH, False)[None]], APPROACH - LANE - 0.5 - LENGTH / 2)


def _roundabout(origin: str, destination: str) -> Route:
    radius, far = ROUNDABOUT_RADIUS, ROUNDABOUT_RADIUS + ENTRY
    join, leave = ARMS[origin] + MERGE_ANGLE, ARMS[destination] - MERGE_ANGLE
    around = (leave - join) % (2 * math.pi)
    angles = join + np.linspace(0.0, around, max(2, round(around * radius)))
    circle = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    way_in = _curve(_lane_point(origin, far, True), ARMS[origin] + math.pi, circle[0],
                    join + math.pi / 2, 6.0)
    way_out = _curve(circle[-1], leave + math.pi / 2, _lane_point(destination, far, False),
                     ARMS[destination], 6.0)
    return _route(origin, destination, [
        _lane_point(origin, APPROACH, True)[None], way_in, circle, way_out,
        _lane_point(destination, APPROACH, False)[None]], APPROACH - far + 5.0)


def zones(scenario: JunctionScenario) -> tuple[Route, list[Conflict], list[Conflict]]:
    """Our route, the conflict zones where others have priority, and those where we have."""
    ours = scenario.route("south", scenario.to)
    theirs = [zone for stream in scenario.streams for destination in stream.destinations
              for zone in conflicts(ours, scenario.route(stream.origin, destination))]
    if scenario.layout == "crossing" or not theirs:
        return ours, theirs, []
    # In a roundabout, once we are inside, cars at the other entries have to give way to us.
    entry = min(zone.ours[0] for zone in theirs)
    return (ours, [zone for zone in theirs if zone.ours[0] < entry + 5.0],
            [zone for zone in theirs if zone.ours[0] >= entry + 5.0])


TOO_CLOSE = WIDTH + 0.5  # m between the middles of two routes


def conflicts(ours: Route, other: Route) -> list[Conflict]:
    """Every stretch where cars on the two routes could touch."""
    distance = np.linalg.norm(ours.points[:, None, :] - other.points[None, :, :], axis=2)
    close = distance < TOO_CLOSE
    indices = np.flatnonzero(close.any(axis=1))
    if not len(indices):
        return []
    found = []
    for group in np.split(indices, np.flatnonzero(np.diff(indices) > 4) + 1):
        theirs = np.flatnonzero(close[group].any(axis=0))
        last_ours, last_theirs = group[-1], theirs[-1]
        beside = np.argmin(distance[group], axis=1)
        angles = np.abs((ours.headings[group] - other.headings[beside] + math.pi)
                        % (2 * math.pi) - math.pi)
        merging = bool(np.count_nonzero(angles < math.radians(15)) * SPACING > 4.0)
        found.append(Conflict(
            other, (float(ours.travelled[group[0]]), float(ours.travelled[last_ours])),
            (float(other.travelled[theirs[0]]), float(other.travelled[last_theirs])), merging))
    return found
