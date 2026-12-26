"""The commands for our own network: make-pictures, train-camera and test-camera."""

from __future__ import annotations

from pathlib import Path

from apex.carfinder import INCLUDED, TRAINED_HERE, CarFinder
from apex.runner import DATA
from apex.world3d import launch

PICTURES = DATA / "camera"
TRAINING, TESTING = PICTURES / "training", PICTURES / "testing"
# Training, testing, and the drives that are judged all use different roads.
FIRST_TRAINING_ROAD, FIRST_TESTING_ROAD = 1000, 3000


def add_commands(commands) -> None:
    command = commands.add_parser("make-pictures", help="make training pictures in the 3D world")
    command.add_argument("--training", type=int, default=8000)
    command.add_argument("--testing", type=int, default=600)
    command.set_defaults(action=_make)

    command = commands.add_parser("train-camera", help="train our network on the pictures")
    command.add_argument("--rounds", type=int, default=20, help="times to see every picture")
    command.add_argument("--minutes", type=float, default=240.0, help="stop after this time")
    command.set_defaults(action=_train)

    command = commands.add_parser("test-camera", help="test our network on roads it never saw")
    command.add_argument("--compare", action="store_true",
                         help="also test the ready-made network YOLOX-S")
    command.set_defaults(action=_test)


def _make(args) -> int:
    print("=== APEX: making pictures ===")
    print("If you stop this with Ctrl+C, the same command goes on where it stopped.", flush=True)
    for folder, road, count in ((TESTING, FIRST_TESTING_ROAD, args.testing),
                                (TRAINING, FIRST_TRAINING_ROAD, args.training)):
        print(f"{folder.name.capitalize()} pictures:", flush=True)
        code = launch.make_pictures(folder, road, count)
        if code:
            return code
    print("=== RESULT: all pictures are made ===")
    return 0


def _train(args) -> int:
    try:
        from apex.learning.training import train
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise ValueError("Training needs PyTorch. Install it once with:\n"
                         "  python -m pip install -r requirements-training.txt") from error
    print("=== APEX: training our network ===", flush=True)
    train(TRAINING, TRAINED_HERE, args.rounds, args.minutes)
    print(f"Saved to {TRAINED_HERE.relative_to(launch.PROJECT)}. The car uses it from now on. "
          "To go back to the included network, delete this file.")
    print("=== RESULT: trained. Now run: python -m apex test-camera ===")
    return 0


def _test(args) -> int:
    from apex.learning.exam import print_marks, ready_made, test
    from apex.learning.pictures import load
    pictures, cars = load(TESTING)
    print(f"=== APEX: testing on {len(pictures)} pictures of roads it never saw ===")
    if TRAINED_HERE.is_file():
        print_marks("Trained on this computer", test(CarFinder(TRAINED_HERE).find, pictures, cars))
    print_marks("Included network", test(CarFinder(INCLUDED).find, pictures, cars))
    if args.compare:
        yolox: Path = DATA / "yolox_s.onnx"
        if not yolox.is_file():
            raise ValueError("The ready-made network is missing. Get it with:\n"
                             "  python scripts\\download_data.py")
        from apex.vision import CarDetector
        print_marks("Ready-made network", test(ready_made(CarDetector(yolox)), pictures, cars))
    return 0
