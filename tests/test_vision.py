"""Camera geometry and the recorded-drive pipeline, tested on made-up data.

The real footage is not needed here, so these tests also run without the download.
"""

import http.server
import importlib.util
import io
import math
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

from apex import __main__ as cli
from apex import recorded
from apex.interfaces import STEP
from apex.recorded import RecordedDrive, camera_detections, compare, meets, summarise, track
from apex.vision import Box, Camera, CarDetector

CAMERA = Camera(1164, 874, 910.0, 582.0, 437.0)
MODEL = Path(__file__).resolve().parents[1] / "data" / "yolox_s.onnx"


def box_of_car(distance, angle=0.0, camera=CAMERA):
    """How a typical car at this place looks to the camera."""
    width = 2.0 * camera.focal_length / distance
    height = 1.57 * camera.focal_length / distance
    return Box(camera.column(angle) - width / 2, camera.ahead_y, width, height, 0.9, "car")


@pytest.mark.parametrize("distance", [10.0, 40.0, 90.0])
@pytest.mark.parametrize("angle", [-0.2, 0.0, 0.2])
def test_camera_recovers_distance_and_direction(distance, angle):
    assert CAMERA.locate(box_of_car(distance, angle)) == pytest.approx((distance, angle))


def test_left_is_positive_in_the_image_too():
    assert CAMERA.angle(100.0) > 0 > CAMERA.angle(1000.0)


def test_boxes_that_cannot_be_trusted_are_ignored():
    bonnet = Box(0.0, 600.0, 1160.0, 270.0, 0.5, "car")
    cut_off = Box(0.0, 400.0, 100.0, 80.0, 0.9, "car")
    assert CAMERA.locate(bonnet) is None
    assert CAMERA.locate(cut_off) is None


@pytest.mark.skipif(not MODEL.is_file(), reason="needs scripts/download_data.py")
def test_detector_finds_nothing_in_an_empty_picture():
    assert CarDetector(MODEL).detect(np.full((874, 1164, 3), 114, np.uint8)) == []


# A made-up recording: we drive at 20 m/s behind a car that slowly pulls away.

STEPS, OWN_SPEED, LEAD_SPEED = 200, 20.0, 22.0


@pytest.fixture
def drive(tmp_path):
    times = 100.0 + np.arange(STEPS) * STEP
    looking = np.tile([1.0, 0.0, 0.0, 0.0], (STEPS, 1))  # camera axes equal world axes
    radar_times, radar = [], []
    for i, now in enumerate(times):
        ahead = 30.0 + (LEAD_SPEED - OWN_SPEED) * i * STEP - recorded.RADAR_AHEAD_OF_CAMERA
        for id, forward, left, relative in [
                (1, ahead, 0.0, LEAD_SPEED - OWN_SPEED),
                (2, ahead + 0.5, 0.2, LEAD_SPEED - OWN_SPEED),  # the same car again
                (3, ahead + 40.0, 0.1, 0.0),  # hidden behind it
                (4, 50.0, 6.0, -OWN_SPEED)]:  # parked
            radar_times.append(now - 0.01)
            radar.append([forward, left, relative, np.nan, np.nan, id, 0.0])
    files = {
        "frame_times": times, "frame_orientations": looking,
        "frame_velocities": np.tile([OWN_SPEED, 0.4, -1.2], (STEPS, 1)),
        "speed_t": times, "speed_value": np.full((STEPS, 1), OWN_SPEED),
        "gyro_t": times, "gyro_value": np.zeros((STEPS, 3)),
        "radar_t": np.array(radar_times), "radar_value": np.array(radar),
    }
    for name, values in files.items():
        np.save(tmp_path / f"{name}.npy", values)
    (tmp_path / "video.hevc").touch()
    return RecordedDrive(tmp_path)


def test_driving_direction_is_found_from_the_cars_motion(drive):
    # Moving slightly right and up in camera axes puts the target right of and above centre.
    assert drive.camera.ahead_x == pytest.approx(582.0 + 910.0 * 0.4 / OWN_SPEED)
    assert drive.camera.ahead_y == pytest.approx(437.0 - 910.0 * 1.2 / OWN_SPEED)


def test_reference_keeps_only_moving_visible_cars_once(drive):
    (car,) = drive.references(0)
    assert car.id == 1
    assert (car.distance, car.speed) == (pytest.approx(30.0), pytest.approx(LEAD_SPEED))


def perfect_boxes(drive):
    return [[box_of_car(drive.references(i)[0].distance, camera=drive.camera)]
            for i in range(len(drive))]


def test_speed_can_be_learned_from_images_alone(drive):
    boxes = perfect_boxes(drive)
    (detection,) = camera_detections(drive.camera, boxes[0])
    assert detection.closing_error > 50.0  # a single image must not claim to know speed
    tracked = track(drive, boxes)
    (car,) = tracked[-1]
    assert math.hypot(car.vx, car.vy) == pytest.approx(LEAD_SPEED, abs=0.3)
    metrics = summarise(compare(drive, boxes, tracked))
    assert metrics["cars_found"] == 1.0
    assert metrics["distance_error"] < 0.001
    assert all(meets(metrics).values())


def test_missed_cars_and_wrong_distances_are_noticed(drive):
    boxes = perfect_boxes(drive)
    boxes = [[Box(b.left, b.top, b.width * 1.3, b.height * 1.3, b.score, b.kind)] if i % 4 else []
             for i, (b,) in enumerate(boxes)]
    metrics = summarise(compare(drive, boxes, track(drive, boxes)))
    assert metrics["cars_found"] == pytest.approx(0.75)
    assert metrics["distance_error"] == pytest.approx(1 - 1 / 1.3, abs=0.01)
    checks = meets(metrics)
    assert not checks["cars_found"] and not checks["distance_error"]


def test_missing_download_is_explained(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "DATA", tmp_path)
    monkeypatch.setattr("sys.argv", ["apex", "vision"])
    assert cli.main() == 2
    assert "download_data.py" in capsys.readouterr().err


def test_download_reads_single_files_out_of_a_remote_archive():
    path = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
    spec = importlib.util.spec_from_file_location("download_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wanted = bytes(range(256)) * 40
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("big", np.random.default_rng(0).bytes(300_000))
        archive.writestr("wanted", wanted)
    content, sent = buffer.getvalue(), []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(content)}")
            self.end_headers()
            self.wfile.write(content[first:last + 1])
            sent.append(last + 1 - first)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        remote = module.RemoteFile(f"http://127.0.0.1:{server.server_port}/archive.zip")
        archive = zipfile.ZipFile(io.BufferedReader(remote, 4096))
        assert archive.read("wanted") == wanted
    finally:
        server.shutdown()
    assert sum(sent) < len(content) / 4  # most of the archive was never transferred
