"""Scenario files: the road, the goal, the traffic and the random starting conditions.

Many values may be written as a range, such as `speed = [12.0, 16.0]`. Each seed then
draws its own value from that range, always the same one for the same seed.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCENARIO_FOLDER = Path(__file__).resolve().parents[2] / "configs" / "scenarios"

Range = tuple[float, float]


def as_range(value: float | list | tuple) -> Range:
    low, high = value if isinstance(value, (list, tuple)) else (value, value)
    if low > high:
        raise ValueError(f"the range [{low}, {high}] is the wrong way round")
    return float(low), float(high)


@dataclass(frozen=True)
class RoadSegment:
    length: float
    radius: float | None = None  # of the leftmost lane; None means straight
    turn: str | None = None  # "left" or "right" for curved segments
    grade: float = 0.0  # rise over run, positive uphill
    lanes: int = 1

    def __post_init__(self):
        if self.length <= 0:
            raise ValueError("road length must be positive")
        if self.lanes < 1:
            raise ValueError("a road needs at least one lane")
        if (self.radius is None) != (self.turn is None):
            raise ValueError("a curve needs both radius and turn")
        if self.radius is not None:
            if self.turn not in ("left", "right"):
                raise ValueError(f'turn must be "left" or "right", not {self.turn!r}')
            if self.radius <= 0 or self.length >= 3.0 * self.radius:
                raise ValueError("a curve must turn less than about 170 degrees; split it in two")


@dataclass(frozen=True)
class Start:
    speed: Range
    offset: float = 0.0  # metres either side of the lane centre
    heading: float = 0.0  # degrees either way
    lane: int = 0  # counted from the left


@dataclass(frozen=True)
class TrafficEvent:
    """Something a scripted car does at a set time: change speed, or change lane."""

    time: Range
    speed: Range | None = None
    rate: Range = (2.0, 2.0)  # m/s^2 used for the speed change
    lane: int | None = None
    duration: float = 4.0  # s taken by the lane change

    def __post_init__(self):
        if (self.speed is None) == (self.lane is None):
            raise ValueError("a traffic event needs either speed or lane")


@dataclass(frozen=True)
class TrafficCarSetup:
    lane: int
    gap: Range  # m between bumpers; negative means behind our car
    speed: Range
    events: tuple[TrafficEvent, ...] = ()


@dataclass(frozen=True)
class RandomTraffic:
    lanes: tuple[int, ...]
    spacing: Range  # m between bumpers
    speed: Range
    start: float  # m relative to our car ("from" in the scenario file)
    end: float  # ("to" in the scenario file)


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    target_speed: float
    time_limit: float
    start: Start
    road: tuple[RoadSegment, ...]
    traffic: tuple[TrafficCarSetup, ...] = ()
    random_traffic: RandomTraffic | None = None
    limits: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        counts = [segment.lanes for segment in self.road]
        if any(after > before for before, after in zip(counts, counts[1:])):
            raise ValueError("lanes may end along the road, but not begin")
        used = [self.start.lane, *(car.lane for car in self.traffic)]
        used += self.random_traffic.lanes if self.random_traffic else ()
        used += [event.lane for car in self.traffic for event in car.events
                 if event.lane is not None]
        if not all(0 <= lane < counts[0] for lane in used):
            raise ValueError(f"lanes must be between 0 and {counts[0] - 1}")

    @classmethod
    def from_dict(cls, data: dict) -> Scenario:
        start = data["start"] | {"speed": as_range(data["start"]["speed"])}
        random_traffic = data.get("random_traffic")
        return cls(**(data | {
            "start": Start(**start),
            "road": tuple(RoadSegment(**segment) for segment in data["road"]),
            "traffic": tuple(_traffic_car(car) for car in data.get("traffic", ())),
            "random_traffic": _random_traffic(random_traffic) if random_traffic else None,
        }))

    def to_dict(self) -> dict:
        return asdict(self)


def _traffic_car(data: dict) -> TrafficCarSetup:
    events = []
    for event in data.get("events", ()):
        ranges = {key: as_range(event[key]) for key in ("time", "speed", "rate")
                  if event.get(key) is not None}
        events.append(TrafficEvent(**(event | ranges)))
    return TrafficCarSetup(lane=data["lane"], gap=as_range(data["gap"]),
                           speed=as_range(data["speed"]), events=tuple(events))


def _random_traffic(data: dict) -> RandomTraffic:
    return RandomTraffic(
        lanes=tuple(data["lanes"]), spacing=as_range(data["spacing"]),
        speed=as_range(data["speed"]),
        start=data.get("from", data.get("start")), end=data.get("to", data.get("end")),
    )


def scenario_names() -> list[str]:
    return sorted(path.stem for path in SCENARIO_FOLDER.glob("*.toml"))


def load_scenario(name: str) -> Scenario:
    path = SCENARIO_FOLDER / f"{name}.toml"
    if not path.is_file():
        raise ValueError(f"Unknown scenario {name!r}. Available: {', '.join(scenario_names())}")
    with path.open("rb") as file:
        data = tomllib.load(file)
    try:
        return Scenario.from_dict(data | {"name": name})
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Problem in {path.name}: {error}") from error
