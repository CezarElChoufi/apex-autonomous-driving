"""Scenario files: the road, the goal and the random starting conditions."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

SCENARIO_FOLDER = Path(__file__).resolve().parents[2] / "configs" / "scenarios"


@dataclass(frozen=True)
class RoadSegment:
    length: float
    radius: float | None = None  # None means straight
    turn: str | None = None  # "left" or "right" for curved segments
    grade: float = 0.0  # rise over run, positive uphill

    def __post_init__(self):
        if self.length <= 0:
            raise ValueError("road length must be positive")
        if (self.radius is None) != (self.turn is None):
            raise ValueError("a curve needs both radius and turn")
        if self.radius is not None:
            if self.turn not in ("left", "right"):
                raise ValueError(f'turn must be "left" or "right", not {self.turn!r}')
            if self.radius <= 0 or self.length >= 3.0 * self.radius:
                raise ValueError("a curve must turn less than about 170 degrees; split it in two")


@dataclass(frozen=True)
class StartRange:
    speed: tuple[float, float]
    offset: float = 0.0  # metres either side of the lane centre
    heading: float = 0.0  # degrees either way


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    target_speed: float
    time_limit: float
    start: StartRange
    road: tuple[RoadSegment, ...]

    @classmethod
    def from_dict(cls, data: dict) -> Scenario:
        start = dict(data["start"])
        start["speed"] = tuple(start["speed"])
        return cls(**(data | {
            "start": StartRange(**start),
            "road": tuple(RoadSegment(**segment) for segment in data["road"]),
        }))

    def to_dict(self) -> dict:
        return asdict(self)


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
