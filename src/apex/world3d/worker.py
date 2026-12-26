"""Does one drive in MetaDrive: `python -m apex.world3d.worker REQUEST ANSWER`.

Both are JSON files. This runs in MetaDrive's environment and is started by `launch`.
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

from apex.loop import drive
from apex.world3d.backend import MetaDriveSimulator, Window3D
from apex.world3d.scenarios import World3DScenario


def main(request_file: str, answer_file: str) -> None:
    request = json.loads(Path(request_file).read_text(encoding="utf-8"))
    simulator = MetaDriveSimulator(request["window"])
    window = Window3D(simulator) if request["window"] else None
    try:
        result = drive(simulator, World3DScenario.from_dict(request["scenario"]),
                       request["seed"], request["driver"], request["sensors"],
                       request["tracking"], window)
        answer = {"outcome": result.outcome, "rows": result.rows,
                  "traffic": _cars(result.traffic), "seen": _cars(result.seen),
                  "perception": result.perception, "loop_ms_p95": result.loop_ms_p95,
                  "scene": simulator.scene, "graphics": simulator.graphics,
                  "simulator": f"metadrive-simulator {version('metadrive-simulator')}"}
    finally:
        simulator.close()
    Path(answer_file).write_text(json.dumps(answer), encoding="utf-8")


def _cars(steps) -> list:
    return [[[c.id, c.x, c.y, c.heading, c.speed] for c in cars] for cars in steps]


if __name__ == "__main__":
    main(*sys.argv[1:])
