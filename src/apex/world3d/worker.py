"""Does one drive in MetaDrive: `python -m apex.world3d.worker REQUEST ANSWER`.

Both are JSON files. This runs in MetaDrive's environment and is started by `launch`.
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

from apex.carfinder import CarFinder
from apex.loop import drive
from apex.sensors import SensorSuite
from apex.world3d.backend import MetaDriveSimulator, Window3D
from apex.world3d.camera import CameraSimulator
from apex.world3d.eyes import FAINT, CameraSuite, CameraWindow
from apex.world3d.scenarios import World3DScenario

CAMERA = "camera"  # instead of a quality of simulated sensors


def main(request_file: str, answer_file: str) -> None:
    request = json.loads(Path(request_file).read_text(encoding="utf-8"))
    by_camera, video = request["sensors"] == CAMERA, request["video"]
    if video:
        from apex.world3d.video import SIZE, VideoMaker  # needs one more package
    if by_camera or video:
        simulator = CameraSimulator(request["window"], film=SIZE if video else None)
    else:
        simulator = MetaDriveSimulator(request["window"])
    eyes: list[CameraSuite] = []  # filled when the drive starts
    window = None
    if video:
        window = VideoMaker(simulator, eyes, Path(video), request["title"])
    elif request["window"]:
        window = CameraWindow(simulator, eyes) if by_camera else Window3D(simulator)

    def camera_suite(quality, seed):
        eyes.append(CameraSuite(quality, seed, simulator, CarFinder(Path(request["model"]), least_score=FAINT)))
        return eyes[-1]

    try:
        # With the camera, simulated sensors remain for our own motion, the lanes, and the
        # cars beside and behind us.
        result = drive(simulator, World3DScenario.from_dict(request["scenario"]),
                       request["seed"], request["driver"],
                       "normal" if by_camera else request["sensors"], request["tracking"],
                       window, camera_suite if by_camera else SensorSuite)
        answer = {"outcome": result.outcome, "rows": result.rows,
                  "traffic": _cars(result.traffic), "seen": _cars(result.seen),
                  "perception": result.perception, "loop_ms_p95": result.loop_ms_p95,
                  "scene": simulator.scene, "graphics": simulator.graphics,
                  "simulator": f"metadrive-simulator {version('metadrive-simulator')}"}
    finally:
        if video:
            window.close()
        simulator.close()
    Path(answer_file).write_text(json.dumps(answer), encoding="utf-8")


def _cars(steps) -> list:
    return [[[c.id, c.x, c.y, c.heading, c.speed] for c in cars] for cars in steps]


if __name__ == "__main__":
    main(*sys.argv[1:])
