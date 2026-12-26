"""3D scenarios: reads the files in configs/world3d."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from apex.scenario import Range, as_range

FOLDER = Path(__file__).resolve().parents[3] / "configs" / "world3d"


@dataclass(frozen=True)
class World3DScenario:
    name: str
    description: str
    # The kinds of road, one letter each: S straight, C curve, r on-ramp, R off-ramp.
    # MetaDrive chooses their lengths and radii from the random seed.
    blocks: str
    traffic: float  # share of the possible places that have a car at the start
    traffic_speed: Range  # m/s
    target_speed: float
    time_limit: float
    start_speed: Range
    limits: dict[str, float] = field(default_factory=dict)  # replaces the usual limits

    def __post_init__(self):
        if not self.blocks or set(self.blocks) - set("SCrR"):
            raise ValueError(f"blocks may only contain S, C, r and R, not {self.blocks!r}")
        if not 0 <= self.traffic <= 0.5:
            raise ValueError("traffic must be between 0 and 0.5")

    @classmethod
    def from_dict(cls, data: dict) -> World3DScenario:
        ranges = {name: as_range(data[name]) for name in ("start_speed", "traffic_speed")}
        return cls(**(data | ranges))

    def to_dict(self) -> dict:
        return asdict(self)


def names() -> list[str]:
    return sorted(path.stem for path in FOLDER.glob("*.toml"))


def load(name: str) -> World3DScenario:
    path = FOLDER / f"{name}.toml"
    if not path.is_file():
        raise ValueError(f"Unknown 3D scenario {name!r}. Available: {', '.join(names())}")
    with path.open("rb") as file:
        data = tomllib.load(file)
    try:
        return World3DScenario.from_dict(data | {"name": name})
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Problem in {path.name}: {error}") from error
