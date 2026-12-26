"""Download the detection model and recorded drives used by `python -m apex vision`.

    python scripts/download_data.py          # model and development drive, about 75 MB
    python scripts/download_data.py --test   # also the three test drives, about 120 MB more

Sources (nothing is redistributed by this project):
* YOLOX-S network from the OpenCV Model Zoo, Apache License 2.0.
* comma2k19 driving data from comma.ai, MIT License (Schafer et al., 2018). Its archives
  are about 9 GB each. This script reads only the needed parts of one of them.
"""

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
MODEL_URL = ("https://huggingface.co/opencv/object_detection_yolox/resolve/"
             "78c368f74ce73ee28fc7a1be418a598c71b58b52/object_detection_yolox_2022nov.onnx")
MODEL_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
ARCHIVE_URL = ("https://huggingface.co/datasets/commaai/comma2k19/resolve/main/"
               "raw_data/Chunk_1.zip")

CAR = "b0c9d2329ad1606b"
DRIVES = {  # our name: recording and minute
    "dev": ("2018-08-02--08-34-47", 40),
    # Chosen by date alone, before seeing them: the middle minute of three other days.
    "test1": ("2018-07-29--11-17-20", None),
    "test2": ("2018-08-14--20-41-07", None),
    "test3": ("2018-08-17--12-07-08", None),
}
FILES = {  # name in the archive: our name
    "video.hevc": "video.hevc",
    "global_pose/frame_times": "frame_times.npy",
    "global_pose/frame_orientations": "frame_orientations.npy",
    "global_pose/frame_velocities": "frame_velocities.npy",
    "processed_log/CAN/speed/t": "speed_t.npy",
    "processed_log/CAN/speed/value": "speed_value.npy",
    "processed_log/CAN/radar/t": "radar_t.npy",
    "processed_log/CAN/radar/value": "radar_value.npy",
    "processed_log/IMU/gyro/t": "gyro_t.npy",
    "processed_log/IMU/gyro/value": "gyro_value.npy",
}


class RemoteFile(io.RawIOBase):
    """A file on a web server that can be read in pieces, as if it were on disk."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        with self._request(0, 0) as answer:
            self.size = int(answer.headers["Content-Range"].split("/")[1])

    def _request(self, first: int, last: int):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        return urllib.request.urlopen(request, timeout=60)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position,
                         io.SEEK_END: self.size}[whence] + offset
        return self.position

    def readinto(self, buffer):
        last = min(self.size, self.position + len(buffer)) - 1
        if last < self.position:
            return 0
        with self._request(self.position, last) as answer:
            data = answer.read()
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def copy(source, target: Path, size: int, title: str) -> None:
    """Copy with a progress display. An interrupted download leaves no broken file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    done = 0
    with part.open("wb") as file:
        while block := source.read(1 << 20):
            file.write(block)
            done += len(block)
            if size > 1 << 20:
                print(f"\r{title}: {done / 1e6:.0f} of {size / 1e6:.0f} MB", end="", flush=True)
    if size > 1 << 20:
        print()
    part.replace(target)


def download_model() -> None:
    target = DATA / "yolox_s.onnx"
    if target.is_file():
        print("Detection model: already here")
        return
    with urllib.request.urlopen(MODEL_URL, timeout=60) as answer:
        copy(answer, target, int(answer.headers["Content-Length"]), "Detection model")
    if hashlib.sha256(target.read_bytes()).hexdigest() != MODEL_SHA256:
        target.unlink()
        sys.exit("The model file is not the expected one. Please run this again.")


def download_drives(names: list[str]) -> None:
    missing = [name for name in names
               if not all((DATA / "drives" / name / file).is_file() for file in FILES.values())]
    for name in set(names) - set(missing):
        print(f"Drive {name}: already here")
    if not missing:
        return
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(ARCHIVE_URL), 1 << 20))
    for name in missing:
        recording, minute = DRIVES[name]
        folder = f"Chunk_1/{CAR}|{recording}/"
        if minute is None:
            minutes = sorted(int(path[len(folder):].split("/")[0]) for path in archive.namelist()
                             if path.startswith(folder) and path.endswith("/video.hevc"))
            minute = minutes[len(minutes) // 2]
        print(f"Drive {name}: recorded {recording}, minute {minute}")
        for source, target in FILES.items():
            entry = archive.getinfo(f"{folder}{minute}/{source}")
            with archive.open(entry) as file:
                copy(file, DATA / "drives" / name / target, entry.file_size, f"  {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the model and recorded drives")
    parser.add_argument("--test", action="store_true", help="also download the test drives")
    args = parser.parse_args()
    download_model()
    download_drives(list(DRIVES) if args.test else ["dev"])
    print(f"Done. Everything is in {DATA}")


if __name__ == "__main__":
    main()
