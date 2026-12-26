"""Parking scenarios: reads the files in configs/parking and builds the place.

The aisle runs along the x axis. Bays (or the kerb) lie below it, at negative y, and the
free one is centred at x = 0. Opposite is another row of parked cars.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from apex.parking.car import CENTRE_AHEAD, LENGTH, WIDTH, Pose, Rectangle
from apex.scenario import Range, as_range

FOLDER = Path(__file__).resolve().parents[3] / "configs" / "parking"
NEIGHBOURS = 4  # parked cars on each side of the free bay
MAX_MISPLACED = 0.15  # m; the neighbours are not parked perfectly either
MAX_CROOKED = math.radians(2.0)


@dataclass(frozen=True)
class Start:
    along: Range  # m relative to the free bay, of the car's middle
    across: Range  # m from the edge of the bays
    heading: Range  # degrees


@dataclass(frozen=True)
class ParkingScenario:
    name: str
    description: str
    layout: str  # "bays" or "kerb"
    enter: str  # "forward" or "reverse"
    aisle: float
    bay_width: float
    bay_length: float
    time_limit: float
    start: Start
    angle: float = 90.0  # degrees between the bays and the aisle

    def __post_init__(self):
        if self.layout not in ("bays", "kerb"):
            raise ValueError(f'layout must be "bays" or "kerb", not {self.layout!r}')
        if self.enter not in ("forward", "reverse"):
            raise ValueError(f'enter must be "forward" or "reverse", not {self.enter!r}')
        if self.bay_width <= WIDTH or self.bay_length <= LENGTH:
            raise ValueError(f"the bay must be larger than the car ({LENGTH} x {WIDTH} m)")

    @classmethod
    def from_dict(cls, data: dict) -> ParkingScenario:
        start = Start(**{key: as_range(value) for key, value in data["start"].items()})
        return cls(**(data | {"start": start}))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Lot:
    start: Pose
    goal: Pose
    obstacles: tuple[Rectangle, ...]
    lines: tuple[tuple[tuple[float, float], tuple[float, float]], ...]  # painted, for display


def names() -> list[str]:
    return sorted(path.stem for path in FOLDER.glob("*.toml"))


def load(name: str) -> ParkingScenario:
    path = FOLDER / f"{name}.toml"
    if not path.is_file():
        raise ValueError(f"Unknown parking scenario {name!r}. Available: {', '.join(names())}")
    with path.open("rb") as file:
        data = tomllib.load(file)
    try:
        return ParkingScenario.from_dict(data | {"name": name})
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Problem in {path.name}: {error}") from error


def build(scenario: ParkingScenario, seed: int) -> Lot:
    random = np.random.default_rng(seed)
    start = scenario.start
    heading = math.radians(random.uniform(*start.heading))
    start_pose = _pose_of_middle(random.uniform(*start.along), random.uniform(*start.across),
                                 heading)

    def parked(x: float, y: float, direction: float) -> Rectangle:
        """A neighbour, slightly out of place, facing either way."""
        x, y = (value + random.uniform(-MAX_MISPLACED, MAX_MISPLACED) for value in (x, y))
        turned = math.pi if random.random() < 0.5 else 0.0
        return Rectangle(x, y, direction + turned + random.uniform(-MAX_CROOKED, MAX_CROOKED),
                         LENGTH, WIDTH)

    obstacles, lines = [], []
    sides = [i for i in range(-NEIGHBOURS, NEIGHBOURS + 1) if i != 0]
    if scenario.layout == "bays":
        into = -math.radians(scenario.angle)  # direction from the aisle into the bay
        spacing = scenario.bay_width / math.sin(math.radians(scenario.angle))
        middle = scenario.bay_length / 2
        # Where the bay's centre line starts, chosen so that no corner sticks into the aisle.
        depth = middle * abs(math.sin(into)) + scenario.bay_width / 2 * abs(math.cos(into))
        goal_heading = into if scenario.enter == "forward" else into + math.pi
        goal = _pose_of_middle(0.0, -depth, goal_heading)
        obstacles += [parked(i * spacing, -depth, into) for i in sides]
        far = scenario.aisle + LENGTH / 2 + 0.3
        obstacles += [parked(i * 2.6, far, math.pi / 2) for i in range(-6, 7)]
        reach = scenario.bay_length / 2 * np.array([math.cos(into), math.sin(into)])
        for i in range(-NEIGHBOURS, NEIGHBOURS + 2):
            centre = np.array([(i - 0.5) * spacing, -depth])
            lines.append((tuple(centre - reach), tuple(centre + reach)))
        back = -2 * depth - 0.6
    else:
        goal = _pose_of_middle(0.0, -scenario.bay_width / 2, 0.0)
        for i in sides:
            gap = scenario.bay_length / 2 + LENGTH / 2 + (abs(i) - 1) * (LENGTH + 1.0)
            # The two next to the gap must not make it shorter than the scenario says.
            slack = MAX_MISPLACED if abs(i) == 1 else 0.0
            obstacles.append(parked(math.copysign(gap + slack, i), -scenario.bay_width / 2, 0.0))
        half = scenario.bay_length / 2
        lines += [((x, 0.0), (x, -scenario.bay_width)) for x in (-half, half)]
        back = -scenario.bay_width - 0.15 - 0.3
        obstacles.append(Rectangle(0.0, scenario.aisle + 0.3, 0.0, 50.0, 0.6))
    obstacles.append(Rectangle(0.0, back, 0.0, 50.0, 0.6))  # wall or kerb behind the bays
    return Lot(start_pose, goal, tuple(obstacles), tuple(lines))


def _pose_of_middle(x: float, y: float, heading: float) -> Pose:
    """The rear-axle pose of a car whose middle is at (x, y)."""
    return Pose(x - CENTRE_AHEAD * math.cos(heading), y - CENTRE_AHEAD * math.sin(heading),
                heading)
